#!/usr/bin/env python3
"""Canonical 125M Llama-style BF16 PyTorch reference benchmark & deterministic fixture generator.

Model: Llama-style Decoder (124,668,672 parameters = 124.67M)
  - vocab_size  = 32000
  - d_model     = 768
  - n_layers    = 12
  - n_heads     = 12
  - n_kv_heads  = 4   (GQA 3:1)
  - head_dim    = 64
  - d_ff        = 2048 (SwiGLU: w_gate, w_up, w_down)
  - max_seq_len = 1024
  - rope_theta  = 10000.0
  - norm_eps    = 1e-5 (RMSNorm, pre-norm + final norm)
  - dropout     = 0.0
  - tied_head   = False (untied lm_head [768, 32000])

Exact parameter breakdown:
  embed.weight              : 32000 * 768             =  24,576,000
  12 x (attn_norm + ffn_norm): 12 * 2 * 768           =      18,432
  12 x attn (wq, wk, wv, wo): 12 * (589824*2+196608*2)=  18,874,368
  12 x ffn (gate, up, down) : 12 * (3 * 1572864)      =  56,623,104
  norm.weight               : 768                     =         768
  lm_head.weight            : 32000 * 768             =  24,576,000
  -----------------------------------------------------------------
  Total                                               = 124,668,672

Weight layout in `llama125m_init.safetensors` uses `[in, out]` for linear layers
(`x @ W`), except `lm_head.weight` is `[vocab_size, d_model]` (`x @ lm_head.T`)
matching NSL's `@fused_lm_ce` and `coder7b` convention.

Usage:
  # Generate deterministic fixtures only:
  python benchmarks/bench_pytorch_ref.py --generate-fixtures

  # Run both eager and torch.compile(mode="max-autotune") in isolated subprocesses:
  flock /tmp/forge3d_gpu0.lock python benchmarks/bench_pytorch_ref.py --mode both
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
TMP_WORK = REPO_ROOT / ".cache" / "tmp"
INDUCTOR_CACHE = REPO_ROOT / ".cache" / "torchinductor"
TRITON_CACHE = REPO_ROOT / ".cache" / "triton"
HEAVY_LOCK = REPO_ROOT / ".heavy_job.lock"
GPU_LOCK = Path("/tmp/forge3d_gpu0.lock")

TMP_WORK.mkdir(parents=True, exist_ok=True)
INDUCTOR_CACHE.mkdir(parents=True, exist_ok=True)
TRITON_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP_WORK))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(INDUCTOR_CACHE))
os.environ.setdefault("TRITON_CACHE_DIR", str(TRITON_CACHE))
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
os.environ.setdefault("MAX_JOBS", "2")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.nn.attention import SDPBackend, sdpa_kernel

FIXTURES_DIR = BENCH_DIR / "fixtures"
INIT_SAFETENSORS = FIXTURES_DIR / "llama125m_init.safetensors"
TOKENS_BIN = FIXTURES_DIR / "tokens_seq1024.bin"
TRAIN_CONFIG_JSON = FIXTURES_DIR / "train_config.json"
LOSSES_JSON = BENCH_DIR / "pytorch_baseline_losses.json"
RESULTS_JSON = BENCH_DIR / "pytorch_baseline_results.json"

# Blackwell RTX PRO 4500 BF16 dense GEMM roofline measured on host (TFLOPS)
BF16_ROOFLINE_TFLOPS = 168.0


@dataclass(frozen=True)
class Llama125MConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64
    d_ff: int = 2048
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tied_head: bool = False

    # Training schedule & batch geometry
    micro_batch: int = 8
    seq_len: int = 1024
    grad_accum: int = 1
    steps: int = 200
    warmup_steps: int = 20
    lr: float = 1e-4
    min_lr: float = 1e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42

    def exact_param_count(self) -> int:
        dq = self.n_heads * self.head_dim
        dkv = self.n_kv_heads * self.head_dim
        embed = self.vocab_size * self.d_model
        per_layer = (
            2 * self.d_model
            + self.d_model * dq
            + 2 * self.d_model * dkv
            + dq * self.d_model
            + 3 * self.d_model * self.d_ff
        )
        head = 0 if self.tied_head else self.d_model * self.vocab_size
        return embed + self.n_layers * per_layer + self.d_model + head

    def matmul_params(self) -> int:
        dq = self.n_heads * self.head_dim
        dkv = self.n_kv_heads * self.head_dim
        per_layer = (
            self.d_model * dq
            + 2 * self.d_model * dkv
            + dq * self.d_model
            + 3 * self.d_model * self.d_ff
        )
        return self.n_layers * per_layer + self.d_model * self.vocab_size

    def flops_per_token(self) -> float:
        # 6 * matmul_params + causal SDPA (6 * n_layers * n_heads * head_dim * seq_len)
        attn = 6.0 * self.n_layers * self.n_heads * self.head_dim * self.seq_len
        return 6.0 * self.matmul_params() + attn


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def generate_fixtures(cfg: Llama125MConfig, soak_steps: int = 512) -> dict[str, Any]:
    """Generate deterministic SafeTensors init weights, uint16 token stream, and train_config.json."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Initial weights (deterministic seed=42, f32 master weights, [in, out] layout)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    dq = cfg.n_heads * cfg.head_dim
    dkv = cfg.n_kv_heads * cfg.head_dim
    depth_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)

    tensors: dict[str, torch.Tensor] = {}
    tensors["embed.weight"] = torch.randn((cfg.vocab_size, cfg.d_model), generator=gen, dtype=torch.float32) * 0.02
    for i in range(cfg.n_layers):
        p = f"blocks.{i}"
        tensors[f"{p}.attn_norm.weight"] = torch.ones((cfg.d_model,), dtype=torch.float32)
        tensors[f"{p}.attn.wq"] = torch.randn((cfg.d_model, dq), generator=gen, dtype=torch.float32) * math.sqrt(2.0 / (cfg.d_model + dq))
        tensors[f"{p}.attn.wk"] = torch.randn((cfg.d_model, dkv), generator=gen, dtype=torch.float32) * math.sqrt(2.0 / (cfg.d_model + dkv))
        tensors[f"{p}.attn.wv"] = torch.randn((cfg.d_model, dkv), generator=gen, dtype=torch.float32) * math.sqrt(2.0 / (cfg.d_model + dkv))
        tensors[f"{p}.attn.wo"] = torch.randn((dq, cfg.d_model), generator=gen, dtype=torch.float32) * (math.sqrt(2.0 / (dq + cfg.d_model)) * depth_scale)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones((cfg.d_model,), dtype=torch.float32)
        tensors[f"{p}.ffn.w_gate"] = torch.randn((cfg.d_model, cfg.d_ff), generator=gen, dtype=torch.float32) * math.sqrt(2.0 / (cfg.d_model + cfg.d_ff))
        tensors[f"{p}.ffn.w_up"] = torch.randn((cfg.d_model, cfg.d_ff), generator=gen, dtype=torch.float32) * math.sqrt(2.0 / (cfg.d_model + cfg.d_ff))
        tensors[f"{p}.ffn.w_down"] = torch.randn((cfg.d_ff, cfg.d_model), generator=gen, dtype=torch.float32) * (math.sqrt(2.0 / (cfg.d_ff + cfg.d_model)) * depth_scale)
    tensors["norm.weight"] = torch.ones((cfg.d_model,), dtype=torch.float32)
    tensors["lm_head.weight"] = torch.randn((cfg.vocab_size, cfg.d_model), generator=gen, dtype=torch.float32) * 0.02

    total_params = sum(t.numel() for t in tensors.values())
    assert total_params == cfg.exact_param_count(), f"{total_params} != {cfg.exact_param_count()}"

    save_file(tensors, str(INIT_SAFETENSORS))

    # Smooth Zipf + bigram Markov synthetic token stream (no abrupt motif regime switches)
    tokens_per_step = cfg.micro_batch * cfg.seq_len * cfg.grad_accum
    n_tokens = soak_steps * tokens_per_step + 64
    rng = np.random.Generator(np.random.PCG64(cfg.seed + 1000))
    # Build deterministic transition table for top-1024 frequent tokens + smooth Zipf tail
    next_tok = rng.integers(0, 2048, size=(2048, 4), dtype=np.uint16)
    tokens = np.empty(n_tokens, dtype=np.uint16)
    cur = int(rng.integers(0, 2048))
    u = rng.random(n_tokens)
    u_zipf = rng.random(n_tokens)
    c_pick = rng.integers(0, 4, size=n_tokens)
    for idx in range(n_tokens):
        if u[idx] < 0.55 and cur < 2048:
            cur = int(next_tok[cur, c_pick[idx]])
        else:
            cur = int(min(cfg.vocab_size - 1, int((u_zipf[idx] ** 2.4) * cfg.vocab_size)))
        tokens[idx] = cur
    tokens.tofile(TOKENS_BIN)

    # 3. Write exact config JSON
    cfg_dict = asdict(cfg)
    cfg_dict["exact_param_count"] = total_params
    cfg_dict["matmul_params"] = cfg.matmul_params()
    cfg_dict["flops_per_token"] = cfg.flops_per_token()
    cfg_dict["tokens_per_step"] = tokens_per_step
    cfg_dict["token_dtype"] = "uint16"
    cfg_dict["soak_tokens_count"] = n_tokens
    cfg_dict["weight_layout"] = "[in, out] (row-major x @ W)"
    cfg_dict["tensor_shapes"] = {k: list(v.shape) for k, v in tensors.items()}
    cfg_dict["fixtures"] = {
        "init_safetensors": str(INIT_SAFETENSORS.relative_to(BENCH_DIR.parent)),
        "init_safetensors_sha256": sha256_file(INIT_SAFETENSORS),
        "tokens_bin": str(TOKENS_BIN.relative_to(BENCH_DIR.parent)),
        "tokens_bin_sha256": sha256_file(TOKENS_BIN),
    }
    TRAIN_CONFIG_JSON.write_text(json.dumps(cfg_dict, indent=2) + "\n")
    return cfg_dict


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return out.to(x.dtype) * weight.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Llama125M(torch.nn.Module):
    def __init__(self, cfg: Llama125MConfig, weights: dict[str, torch.Tensor], device: str = "cuda"):
        super().__init__()
        self.cfg = cfg
        self.params = torch.nn.ParameterDict()
        for name, t in weights.items():
            self.params[name.replace(".", "/")] = torch.nn.Parameter(t.to(device=device, dtype=torch.float32))

        inv_freq = torch.exp(
            torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) * (-math.log(cfg.rope_theta) / cfg.head_dim)
        )
        freqs = torch.arange(cfg.max_seq_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
        table = torch.cat([freqs, freqs], dim=1)
        self.register_buffer("cos", table.cos().to(device=device, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("sin", table.sin().to(device=device, dtype=torch.bfloat16), persistent=False)

    def p(self, name: str) -> torch.Tensor:
        return self.params[name.replace(".", "/")]

    def forward(self, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        b, s = ids.shape
        x = F.embedding(ids, self.p("embed.weight"))
        cos = self.cos[:s][None, None, :, :]
        sin = self.sin[:s][None, None, :, :]

        for i in range(c.n_layers):
            pfx = f"blocks.{i}"
            h = rmsnorm(x, self.p(f"{pfx}.attn_norm.weight"), c.norm_eps)
            q = (h @ self.p(f"{pfx}.attn.wq")).view(b, s, c.n_heads, c.head_dim).transpose(1, 2)
            k = (h @ self.p(f"{pfx}.attn.wk")).view(b, s, c.n_kv_heads, c.head_dim).transpose(1, 2)
            v = (h @ self.p(f"{pfx}.attn.wv")).view(b, s, c.n_kv_heads, c.head_dim).transpose(1, 2)

            q = q * cos.to(q.dtype) + rotate_half(q) * sin.to(q.dtype)
            k = k * cos.to(k.dtype) + rotate_half(k) * sin.to(k.dtype)

            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

            attn = attn.transpose(1, 2).reshape(b, s, c.n_heads * c.head_dim)
            x = x + (attn @ self.p(f"{pfx}.attn.wo"))

            h = rmsnorm(x, self.p(f"{pfx}.ffn_norm.weight"), c.norm_eps)
            ff = (F.silu(h @ self.p(f"{pfx}.ffn.w_gate")) * (h @ self.p(f"{pfx}.ffn.w_up"))) @ self.p(
                f"{pfx}.ffn.w_down"
            )
            x = x + ff

        x = rmsnorm(x, self.p("norm.weight"), c.norm_eps)
        logits = x @ self.p("lm_head.weight").t()
        return F.cross_entropy(logits.view(-1, c.vocab_size).float(), labels.view(-1), ignore_index=-100)


def warmup_cosine(base: float, step: int, warmup: int, total: int, min_lr: float) -> float:
    if step < warmup:
        return base * (step / warmup) if warmup > 0 else base
    if total <= warmup:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    if progress >= 1.0:
        return min_lr
    return min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


class DriverMemoryMonitor:
    """Polls nvidia-smi for the current process's GPU driver memory (MiB) every 100ms."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.peak_mib: int = 0
        self.latest_mib: int = 0
        self.samples: list[tuple[float, int]] = []
        self._stop = False
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "DriverMemoryMonitor":
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

        def reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop:
                    break
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    if int(parts[0]) == self.pid:
                        mib = int(parts[1])
                        self.latest_mib = mib
                        if mib > self.peak_mib:
                            self.peak_mib = mib
                        self.samples.append((time.monotonic(), mib))

        self._thread = threading.Thread(target=reader, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop = True
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        if self._thread is not None:
            self._thread.join(timeout=2)


def run_single_arm(arm: str, steps: int, warmup: int) -> dict[str, Any]:
    os.environ["TMPDIR"] = str(TMP_WORK)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(INDUCTOR_CACHE)
    os.environ["TRITON_CACHE_DIR"] = str(TRITON_CACHE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "2"
    os.environ["MAX_JOBS"] = "2"

    cfg = Llama125MConfig(steps=steps, warmup_steps=warmup)
    if not INIT_SAFETENSORS.exists() or not TOKENS_BIN.exists():
        generate_fixtures(cfg)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    weights = load_file(str(INIT_SAFETENSORS))
    tokens = np.fromfile(TOKENS_BIN, dtype=np.uint16)
    tokens_per_step = cfg.micro_batch * cfg.seq_len * cfg.grad_accum
    assert tokens.size >= steps * tokens_per_step, "insufficient tokens in fixture"

    model = Llama125M(cfg, weights, device="cuda")
    model.train()
    params = list(model.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=True,
    )

    def fwd_loss(ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(ids, labels)

    if arm == "compile":
        step_fn = torch.compile(fwd_loss, mode="max-autotune")
    elif arm == "eager":
        step_fn = fwd_loss
    else:
        raise ValueError(f"unknown arm: {arm}")

    # Pre-allocated static CUDA input buffers (avoids pageable H2D sync jitter & helps CUDA graphs)
    ids_buf = torch.empty((cfg.micro_batch, cfg.seq_len), dtype=torch.long, device="cuda")
    labels_buf = torch.full((cfg.micro_batch, cfg.seq_len), -100, dtype=torch.long, device="cuda")

    losses: list[float] = []
    stamps: list[float] = []
    attn_kernels: list[str] = []
    alloc_at_100: int | None = None
    reserved_at_100: int | None = None
    alloc_at_200: int | None = None
    reserved_at_200: int | None = None
    driver_at_100: int | None = None
    driver_at_200: int | None = None

    with DriverMemoryMonitor(os.getpid()) as drv_mon:
        torch.cuda.reset_peak_memory_stats()
        for step in range(steps):
            start_idx = step * tokens_per_step
            rows = tokens[start_idx : start_idx + tokens_per_step].reshape(cfg.micro_batch, cfg.seq_len).astype(np.int64)
            ids_cpu = torch.from_numpy(rows)
            ids_buf.copy_(ids_cpu, non_blocking=False)
            labels_buf[:, :-1].copy_(ids_buf[:, 1:])
            labels_buf[:, -1] = -100

            if arm == "compile":
                torch.compiler.cudagraph_mark_step_begin()
            loss = step_fn(ids_buf, labels_buf)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, foreach=True)
            lr = warmup_cosine(cfg.lr, step, cfg.warmup_steps, steps, cfg.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)

            # Sync once per step via loss.item()
            loss_val = float(loss.item())
            losses.append(loss_val)
            stamps.append(time.monotonic())

            if step == 99:
                torch.cuda.synchronize()
                alloc_at_100 = int(torch.cuda.memory_allocated())
                reserved_at_100 = int(torch.cuda.memory_reserved())
                driver_at_100 = drv_mon.latest_mib
            elif step == 199 or step == steps - 1:
                torch.cuda.synchronize()
                alloc_at_200 = int(torch.cuda.memory_allocated())
                reserved_at_200 = int(torch.cuda.memory_reserved())
                driver_at_200 = drv_mon.latest_mib

            # Verify FlashAttention kernel ran right after warmup
            if step == warmup:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                    with_stack=False,
                ) as prof:
                    if arm == "compile":
                        torch.compiler.cudagraph_mark_step_begin()
                    p_loss = step_fn(ids_buf, labels_buf)
                    p_loss.backward()
                    torch.cuda.synchronize()
                opt.zero_grad(set_to_none=True)
                names = {e.name for e in (prof.events() or [])}
                attn_kernels = sorted(n for n in names if "flash" in n.lower() or "fmha" in n.lower())
                if not attn_kernels:
                    raise RuntimeError(f"FlashAttention kernel not detected in {arm}; events sample={sorted(names)[:20]}")
                # Reset timestamp after profiler probe so warmup end stamp is clean
                stamps[-1] = time.monotonic()

        torch.cuda.synchronize()
        time.sleep(0.25)
        alloc_peak = int(torch.cuda.max_memory_allocated())
        reserved_peak = int(torch.cuda.max_memory_reserved())
        driver_peak_mib = drv_mon.peak_mib

    steady_gaps = [b - a for a, b in zip(stamps[warmup:-1], stamps[warmup + 1 :])]
    wall_steady = stamps[-1] - stamps[warmup]
    measured_steps = len(steady_gaps)
    tok_s = (measured_steps * tokens_per_step) / wall_steady
    mfu_pct = (tok_s * cfg.flops_per_token() / (BF16_ROOFLINE_TFLOPS * 1e12)) * 100.0

    leak_alloc_delta = (alloc_at_200 - alloc_at_100) if (alloc_at_100 is not None and alloc_at_200 is not None) else None
    leak_reserved_delta = (reserved_at_200 - reserved_at_100) if (reserved_at_100 is not None and reserved_at_200 is not None) else None
    leak_driver_delta_mib = (driver_at_200 - driver_at_100) if (driver_at_100 is not None and driver_at_200 is not None) else None

    return {
        "arm": f"pytorch_bf16_{arm}",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "exact_param_count": cfg.exact_param_count(),
        "micro_batch": cfg.micro_batch,
        "seq_len": cfg.seq_len,
        "tokens_per_step": tokens_per_step,
        "steps": steps,
        "warmup_steps": warmup,
        "measured_steps": measured_steps,
        "tok_s": tok_s,
        "mfu_pct": mfu_pct,
        "step_s_median": statistics.median(steady_gaps),
        "step_s_mean": statistics.fmean(steady_gaps),
        "step_s_cv": statistics.pstdev(steady_gaps) / statistics.fmean(steady_gaps),
        "alloc_peak_bytes": alloc_peak,
        "alloc_peak_gib": alloc_peak / (1024**3),
        "reserved_peak_bytes": reserved_peak,
        "reserved_peak_gib": reserved_peak / (1024**3),
        "driver_peak_mib": driver_peak_mib,
        "driver_peak_gib": driver_peak_mib / 1024.0,
        "leak_100step_alloc_delta_bytes": leak_alloc_delta,
        "leak_100step_reserved_delta_bytes": leak_reserved_delta,
        "leak_100step_driver_delta_mib": leak_driver_delta_mib,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "all_losses_finite": all(math.isfinite(x) for x in losses),
        "attn_kernels": attn_kernels,
        "losses": losses,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate-fixtures", action="store_true", help="Only generate fixtures and exit")
    ap.add_argument("--mode", choices=["eager", "compile", "both"], default="both")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--single-arm-out", type=Path, help="Internal: run one arm in-process and write JSON")
    ap.add_argument("--no-flock", action="store_true", help="Caller already holds /tmp/forge3d_gpu0.lock")
    ap.add_argument("--no-heavy-lock", action="store_true", help="Caller already holds .heavy_job.lock")
    args = ap.parse_args()

    cfg = Llama125MConfig(steps=args.steps, warmup_steps=args.warmup)
    if args.generate_fixtures:
        info = generate_fixtures(cfg)
        print(f"Generated fixtures: params={info['exact_param_count']:,}, sha256={info['fixtures']['init_safetensors_sha256'][:12]}")
        return 0

    if args.single_arm_out is not None:
        assert args.mode in ("eager", "compile")
        res = run_single_arm(args.mode, args.steps, args.warmup)
        args.single_arm_out.parent.mkdir(parents=True, exist_ok=True)
        args.single_arm_out.write_text(json.dumps(res, indent=2) + "\n")
        return 0

    # Ensure fixtures exist
    if not INIT_SAFETENSORS.exists() or not TOKENS_BIN.exists() or not TRAIN_CONFIG_JSON.exists():
        generate_fixtures(cfg)

    arms = ["eager", "compile"] if args.mode == "both" else [args.mode]
    all_results: dict[str, Any] = {}
    all_losses: dict[str, Any] = {
        "model": "llama125m",
        "exact_param_count": cfg.exact_param_count(),
        "steps": args.steps,
        "micro_batch": cfg.micro_batch,
        "seq_len": cfg.seq_len,
        "fixtures": json.loads(TRAIN_CONFIG_JSON.read_text())["fixtures"],
        "arms": {},
    }

    subprocess.run(["free", "-h"], check=False)
    subprocess.run(["df", "-h", "/tmp"], check=False)

    heavy_f = HEAVY_LOCK.open("w") if not args.no_heavy_lock else None
    gpu_f = GPU_LOCK.open("w") if not args.no_flock else None
    try:
        if heavy_f is not None:
            fcntl.flock(heavy_f.fileno(), fcntl.LOCK_EX)
        if gpu_f is not None:
            fcntl.flock(gpu_f.fileno(), fcntl.LOCK_EX)

        for arm in arms:
            tmp_json = BENCH_DIR / f".tmp_{arm}_result.json"
            tmp_json.unlink(missing_ok=True)
            env = os.environ.copy()
            env["TMPDIR"] = str(TMP_WORK)
            env["TORCHINDUCTOR_CACHE_DIR"] = str(INDUCTOR_CACHE)
            env["TRITON_CACHE_DIR"] = str(TRITON_CACHE)
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "2"
            env["MAX_JOBS"] = "2"
            cmd = [
                sys.executable,
                __file__,
                "--mode",
                arm,
                "--steps",
                str(args.steps),
                "--warmup",
                str(args.warmup),
                "--single-arm-out",
                str(tmp_json),
                "--no-flock",
                "--no-heavy-lock",
            ]
            print(f"[bench_pytorch_ref] running {arm} ({args.steps} steps)...", flush=True)
            r = subprocess.run(cmd, env=env, check=False)
            if r.returncode != 0 or not tmp_json.exists():
                raise SystemExit(f"arm {arm} failed (rc={r.returncode})")
            res = json.loads(tmp_json.read_text())
            tmp_json.unlink(missing_ok=True)
            losses = res.pop("losses")
            all_results[arm] = res
            all_losses["arms"][arm] = losses
            print(
                f"[bench_pytorch_ref] {arm:8s}: {res['tok_s']:9,.1f} tok/s | "
                f"MFU {res['mfu_pct']:5.1f}% | alloc {res['alloc_peak_gib']:.3f} GiB | "
                f"driver {res['driver_peak_mib']} MiB | leak_100={res['leak_100step_alloc_delta_bytes']} B | "
                f"loss {res['loss_first']:.4f} -> {res['loss_last']:.4f}",
                flush=True,
            )
    finally:
        if gpu_f is not None:
            fcntl.flock(gpu_f.fileno(), fcntl.LOCK_UN)
            gpu_f.close()
        if heavy_f is not None:
            fcntl.flock(heavy_f.fileno(), fcntl.LOCK_UN)
            heavy_f.close()

    LOSSES_JSON.write_text(json.dumps(all_losses, indent=2) + "\n")
    RESULTS_JSON.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"[bench_pytorch_ref] wrote {LOSSES_JSON} and {RESULTS_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
