"""PyTorch twin of the NSLCoder decoder family, plus shared refcheck helpers.

The model mirrors `models/coder*/model.nsl` and
`stdlib/nsl/nn/{decoder,rope,norms}.nsl` operation for operation. NSL writes a
linear layer as `x @ W` with `W` shaped `[in, out]`; the twin keeps that layout,
so a checkpoint's tensors load without transposes and a gradient or an update
can be compared tensor against tensor.

Supports the modern v3 coder family (`rl`, `50m`, `500m`, `1b`, `7b`) with:
  * Unified Tokenizer v3 (`VOCAB_SIZE = 32768`, EOS = `32752`)
  * Per-head QK-Norm (RMSNorm on `[B, S, H, D]` before `.transpose(1, 2)`)
  * Single shared model-level RoPE table (`cos`, `sin`)
  * Untied `lm_head` at 7B (`tied_head=False`)
  * Document-isolated packed attention (`segment_ids`, `position_ids`)
  * `warmup_cosine` and `warmup_stable_decay` (WSD) schedulers
  * `no_decay` role exemptions (`["vector"]`, etc.)
  * `first_moment_dtype="bf16"` in `AdamWRef`
  * Mixed-route `MuonRef` (quintic Newton-Schulz + AdamW routing)
  * `gemm_dtype` (`"bf16"`, `"fp8"`, `"mxfp8"`) NSL header passthrough
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
DEFAULT_EOS_ID = 32752  # Tokenizer v3 `<|endoftext|>`
VALID_ROLES = ("vector", "embedding", "head", "hidden")
NSLM_DTYPES: dict[str, type[np.floating]] = {"f32": np.float32, "f64": np.float64}


@dataclass(frozen=True)
class Cfg:
    """Architecture constants; the defaults are Coder-50M v3's."""

    vocab: int = 32768
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    d_ff: int = 1408
    max_seq: int = 4096
    theta: float = 500000.0
    dropout: float = 0.0
    eps: float = 1e-5
    qk_norm: bool = True
    tied_head: bool = True
    model_class: str = "NSLCoder"


SIZES: dict[str, tuple[str, Cfg]] = {
    "rl": (
        "coder-rl",
        Cfg(
            vocab=32768,
            d_model=384,
            n_layers=8,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            d_ff=1024,
            max_seq=2048,
            theta=500000.0,
            qk_norm=True,
            tied_head=True,
            model_class="NSLCoderRL",
        ),
    ),
    "50m": (
        "coder50m",
        Cfg(
            vocab=32768,
            d_model=512,
            n_layers=12,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            d_ff=1408,
            max_seq=4096,
            theta=500000.0,
            qk_norm=True,
            tied_head=True,
        ),
    ),
    "500m": (
        "coder500m",
        Cfg(
            vocab=32768,
            d_model=1024,
            n_layers=32,
            n_heads=16,
            n_kv_heads=4,
            head_dim=64,
            d_ff=3840,
            max_seq=4096,
            theta=500000.0,
            qk_norm=True,
            tied_head=True,
        ),
    ),
    "1b": (
        "coder1b",
        Cfg(
            vocab=32768,
            d_model=1536,
            n_layers=28,
            n_heads=24,
            n_kv_heads=4,
            head_dim=64,
            d_ff=6144,
            max_seq=4096,
            theta=1000000.0,
            qk_norm=True,
            tied_head=True,
        ),
    ),
    "7b": (
        "coder7b",
        Cfg(
            vocab=32768,
            d_model=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=8,
            head_dim=128,
            d_ff=14336,
            max_seq=8192,
            theta=1000000.0,
            qk_norm=True,
            tied_head=False,
        ),
    ),
}


def read_nslm(path: str | Path) -> dict[str, np.ndarray]:
    """Read an `.nslm` file (`model_save` or `checkpoint_save`) into name -> f32 array.

    Names are canonicalised to `model_save`'s form: `blocks[0].attn.wq`. A training
    checkpoint names tensors through the model variable (`m.blocks.0.attn.wq`).
    """
    data = Path(path).read_bytes()
    if data[:4] != b"NSLM":
        raise ValueError(f"{path}: not an NSLM file")
    (header_len,) = struct.unpack_from("<Q", data, 8)
    header = json.loads(data[16 : 16 + header_len])
    total = 16 + header_len
    data_start = total + (
        (64 - (total % 64)) % 64
    )  # the writer 64-aligns the data section
    out: dict[str, np.ndarray] = {}
    for p in header["params"]:
        dtype_name = p["dtype"]
        if dtype_name == "bf16":
            count = p["nbytes"] // 2
            raw_u16 = np.frombuffer(
                data, dtype=np.uint16, count=count, offset=data_start + p["offset"]
            )
            arr = (raw_u16.astype(np.uint32) << 16).view(np.float32)
        else:
            dtype = NSLM_DTYPES[dtype_name]
            count = p["nbytes"] // np.dtype(dtype).itemsize
            arr = np.frombuffer(
                data, dtype=dtype, count=count, offset=data_start + p["offset"]
            ).astype(np.float32)
        name = re.sub(r"\.(\d+)(?=\.|$)", r"[\1]", p["name"])
        out[name.removeprefix("m.")] = arr.reshape(p["shape"])
    return out


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def param_role(name: str, tensor: torch.Tensor) -> str:
    """Classify a parameter into NSL's `VALID_ROLES` (`optim_config.rs`)."""
    if tensor.ndim != 2:
        return "vector"
    if name == "embed":
        return "embedding"
    if name == "lm_head":
        return "head"
    return "hidden"


def is_no_decay(name: str, tensor: torch.Tensor, no_decay_roles: list[str]) -> bool:
    """True if `no_decay` exempts `(name, tensor)` from weight decay."""
    if not no_decay_roles:
        return False
    role = param_role(name, tensor)
    if "vector" in no_decay_roles and tensor.ndim != 2:
        return True
    return role in no_decay_roles


class RefModel(torch.nn.Module):
    """NSLCoder / NSLCoderRL twin. With `weights`, every parameter comes from `.nslm`."""

    def __init__(
        self,
        cfg: Cfg,
        weights: dict[str, np.ndarray] | None = None,
        device: str = "cuda",
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device
        gen = torch.Generator().manual_seed(0)
        self.params = torch.nn.ParameterDict()
        c = cfg
        dq, dkv = c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim
        depth = 1.0 / math.sqrt(2 * c.n_layers)

        def add(name: str, shape: list[int], std: float | None) -> None:
            if weights is not None:
                arr = np.array(weights[name])
                if list(arr.shape) != shape and list(arr.T.shape) == shape and name == "lm_head":
                    arr = arr.T.copy()
                t = torch.from_numpy(arr).reshape(shape)
            elif std is None:
                t = torch.ones(shape)
            else:
                t = torch.randn(shape, generator=gen) * std
            self.params[name.replace(".", "/")] = torch.nn.Parameter(t.to(device))

        add("embed", [c.vocab, c.d_model], 0.02)
        for i in range(c.n_layers):
            b = f"blocks[{i}]"
            add(f"{b}.attn_norm.weight", [c.d_model], None)
            add(f"{b}.attn.wq", [c.d_model, dq], math.sqrt(2 / (c.d_model + dq)))
            add(f"{b}.attn.wk", [c.d_model, dkv], math.sqrt(2 / (c.d_model + dkv)))
            add(f"{b}.attn.wv", [c.d_model, dkv], math.sqrt(2 / (c.d_model + dkv)))
            add(
                f"{b}.attn.wo", [dq, c.d_model], math.sqrt(2 / (c.d_model + dq)) * depth
            )
            if c.qk_norm:
                add(f"{b}.attn.q_norm.weight", [c.head_dim], None)
                add(f"{b}.attn.k_norm.weight", [c.head_dim], None)
            add(f"{b}.ffn_norm.weight", [c.d_model], None)
            add(
                f"{b}.ffn.w_gate",
                [c.d_model, c.d_ff],
                math.sqrt(2 / (c.d_model + c.d_ff)),
            )
            add(
                f"{b}.ffn.w_up",
                [c.d_model, c.d_ff],
                math.sqrt(2 / (c.d_model + c.d_ff)),
            )
            add(
                f"{b}.ffn.w_down",
                [c.d_ff, c.d_model],
                math.sqrt(2 / (c.d_model + c.d_ff)) * depth,
            )
        add("norm.weight", [c.d_model], None)
        if not c.tied_head:
            add("lm_head", [c.d_model, c.vocab], math.sqrt(2 / (c.d_model + c.vocab)))

        self._build_rope_tables(c.max_seq, device)

    def _build_rope_tables(self, length: int, device: str) -> None:
        c = self.cfg
        inv_freq = torch.exp(
            torch.arange(0, c.head_dim, 2, dtype=torch.float32)
            * (-math.log(c.theta) / c.head_dim)
        )
        freqs = (
            torch.arange(length, dtype=torch.float32)[:, None] * inv_freq[None, :]
        )
        table = torch.cat([freqs, freqs], dim=1)
        # Plain attributes rather than buffers: the model is built on its device
        # and never moved, and a checker can see the type of an assignment.
        self.cos: torch.Tensor = table.cos().to(device)
        self.sin: torch.Tensor = table.sin().to(device)

    def p(self, name: str) -> torch.Tensor:
        return self.params[name.replace(".", "/")]

    def named(self) -> dict[str, torch.Tensor]:
        """Parameters under their `.nslm` names."""
        return {k.replace("/", "."): v for k, v in self.params.items()}

    def hidden(
        self,
        ids: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.cfg
        batch, seq = ids.shape
        x = self.p("embed")[ids]

        # Single shared RoPE gather for all layers (mirrors `model.rope.cos_sin*`).
        if position_ids is not None:
            needed = int(position_ids.max().item()) + 1
            if needed > self.cos.shape[0]:
                self._build_rope_tables(needed, str(ids.device))
            cos = self.cos[position_ids][:, None, :, :]
            sin = self.sin[position_ids][:, None, :, :]
        else:
            if seq > self.cos.shape[0]:
                self._build_rope_tables(seq, str(ids.device))
            cos = self.cos[:seq][None, None, :, :]
            sin = self.sin[:seq][None, None, :, :]

        attn_mask: torch.Tensor | None = None
        if segment_ids is not None:
            same_doc = segment_ids[:, :, None] == segment_ids[:, None, :]
            causal = torch.tril(
                torch.ones(seq, seq, dtype=torch.bool, device=ids.device)
            )[None, :, :]
            attn_mask = (same_doc & causal)[:, None, :, :]

        groups = c.n_heads // c.n_kv_heads
        for i in range(c.n_layers):
            b = f"blocks[{i}]"
            h = rmsnorm(x, self.p(f"{b}.attn_norm.weight"), c.eps)
            q = (h @ self.p(f"{b}.attn.wq")).view(batch, seq, c.n_heads, c.head_dim)
            k = (h @ self.p(f"{b}.attn.wk")).view(batch, seq, c.n_kv_heads, c.head_dim)
            v = (h @ self.p(f"{b}.attn.wv")).view(batch, seq, c.n_kv_heads, c.head_dim)
            # Per-head QK-Norm on contiguous `[B, S, H, D]` BEFORE `.transpose(1, 2)`.
            if c.qk_norm:
                q = rmsnorm(q, self.p(f"{b}.attn.q_norm.weight"), c.eps)
                k = rmsnorm(k, self.p(f"{b}.attn.k_norm.weight"), c.eps)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
            if attn_mask is not None:
                a = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=False
                )
            else:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(batch, seq, c.n_heads * c.head_dim) @ self.p(
                f"{b}.attn.wo"
            )
            x = x + F.dropout(a, c.dropout, self.training)
            h = rmsnorm(x, self.p(f"{b}.ffn_norm.weight"), c.eps)
            gate = F.silu(h @ self.p(f"{b}.ffn.w_gate"))
            f = (gate * (h @ self.p(f"{b}.ffn.w_up"))) @ self.p(f"{b}.ffn.w_down")
            x = x + F.dropout(f, c.dropout, self.training)
        return rmsnorm(x, self.p("norm.weight"), c.eps)

    def loss(
        self,
        ids: torch.Tensor,
        labels: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.hidden(ids, segment_ids=segment_ids, position_ids=position_ids)
        logits = h @ self.p("embed").t() if self.cfg.tied_head else h @ self.p("lm_head")
        return F.cross_entropy(
            logits.view(-1, self.cfg.vocab), labels.view(-1), ignore_index=-100
        )


def grad_of(p: torch.Tensor) -> np.ndarray:
    """A parameter's gradient as f64, refusing a parameter backward never reached."""
    if p.grad is None:
        raise ValueError("parameter received no gradient")
    return p.grad.detach().cpu().numpy().astype(np.float64)


def batch_from_stream(
    tokens: np.ndarray, index: int, batch: int, seq: int, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch `index` as NSL's `DataLoader(shuffle=false, drop_last=true)` builds it.

    Rows are consecutive non-overlapping `seq`-token windows of the stream; the labels
    are the inputs shifted by one inside the window, with the last position ignored.
    """
    rows = [
        tokens[(index * batch + b) * seq : (index * batch + b + 1) * seq].astype(
            np.int64
        )
        for b in range(batch)
    ]
    ids = torch.from_numpy(np.stack(rows)).to(device)
    labels = torch.full_like(ids, -100)
    labels[:, :-1] = ids[:, 1:]
    return ids, labels


def packed_batch_from_stream(
    tokens: np.ndarray,
    index: int,
    batch: int,
    seq: int,
    eos_id: int = DEFAULT_EOS_ID,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed batch `index` mirroring `crates/nsl-runtime/src/packing.rs::pack_rows`.

    Returns `(input_ids, labels, segment_ids, position_ids)`:
      * `labels` are shifted by 1 within each row, with `-100` at the final position
        AND at every position where `input_ids[b, i] == eos_id`.
      * `segment_ids` start at 0 per row and increment after each `eos_id`.
      * `position_ids` count `i - doc_start`, resetting to 0 at every new document.
    """
    rows = [
        tokens[(index * batch + b) * seq : (index * batch + b + 1) * seq].astype(
            np.int64
        )
        for b in range(batch)
    ]
    ids_np = np.stack(rows)
    labels_np = np.full_like(ids_np, -100)
    if seq > 1:
        labels_np[:, :-1] = ids_np[:, 1:]
    labels_np[ids_np == eos_id] = -100

    seg_np = np.zeros_like(ids_np, dtype=np.int64)
    pos_np = np.zeros_like(ids_np, dtype=np.int64)
    for b in range(batch):
        cur_doc = 0
        doc_start = 0
        for i in range(seq):
            if i > 0 and ids_np[b, i - 1] == eos_id:
                cur_doc += 1
                doc_start = i
            seg_np[b, i] = cur_doc
            pos_np[b, i] = i - doc_start

    return (
        torch.from_numpy(ids_np).to(device),
        torch.from_numpy(labels_np).to(device),
        torch.from_numpy(seg_np).to(device),
        torch.from_numpy(pos_np).to(device),
    )


def autocast(mode: str | None) -> contextlib.AbstractContextManager[object]:
    """The PyTorch twin's mixed-precision context: `torch.autocast` to bf16 for
    `mode == "bf16"` (what NSL's `precision="bf16"` is held to), else none."""
    if mode == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def relative_errors(
    got: dict[str, np.ndarray], ref: dict[str, np.ndarray]
) -> dict[str, float]:
    """Per tensor, ||got - ref|| / ||ref|| (f64). Non-finite elements on either
    side produce `nan` rather than cancelling (e.g. inf - inf) or hiding."""
    out: dict[str, float] = {}
    for name, r in ref.items():
        g = got[name]
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(r))):
            out[name] = float("nan")
        else:
            out[name] = float(
                np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-300)
            )
    return out


@dataclass(frozen=True)
class Spread:
    """Median and worst of a set of per-tensor relative errors."""

    median: float
    worst: float

    @staticmethod
    def of(errors: dict[str, float]) -> Spread:
        values = list(errors.values())
        # Python's built-in `max()` silently drops `nan` after any finite element
        # because `nan > best` is False. Propagate `nan` explicitly and refuse
        # empty error sets.
        if not values or any(math.isnan(v) for v in values):
            return Spread(float("nan"), float("nan"))
        return Spread(float(np.median(values)), max(values))


def bf16_criterion(nsl: list[Spread], autocast_: list[Spread]) -> tuple[bool, str]:
    """The pass criterion for bf16 activation storage (design 6.2), fixed before
    any run: for EVERY batch, NSL's median and worst per-tensor error against
    PyTorch f32 are no larger than the LARGEST corresponding value PyTorch
    autocast shows against PyTorch f32 over the batches."""
    if not nsl or not autocast_ or len(nsl) != len(autocast_):
        return (
            False,
            (
                f"FAIL bf16 criterion: mismatched or empty batch counts "
                f"(nsl={len(nsl)}, autocast={len(autocast_)})"
            ),
        )
    if not all(
        math.isfinite(s.median) and math.isfinite(s.worst) for s in autocast_
    ):
        return (
            False,
            (
                "FAIL bf16 criterion: non-finite autocast reference spread "
                f"({', '.join(f'{s.median:.2e}/{s.worst:.2e}' for s in autocast_)})"
            ),
        )
    med = max(s.median for s in autocast_)
    worst = max(s.worst for s in autocast_)
    # Explicitly require finite values on NSL too so neither NaN nor Inf passes.
    bad = [
        i
        for i, s in enumerate(nsl)
        if not (
            math.isfinite(s.median)
            and math.isfinite(s.worst)
            and s.median <= med
            and s.worst <= worst
        )
    ]
    verdict = (
        f"bf16 criterion: NSL median/worst per batch "
        f"{', '.join(f'{s.median:.2e}/{s.worst:.2e}' for s in nsl)} against autocast's "
        f"largest {med:.2e}/{worst:.2e}"
    )
    if bad:
        return False, f"FAIL {verdict} (batches {bad} exceed it)"
    return True, f"ok {verdict}"


def warmup_cosine(
    base: float, step: float, warmup: float, total: float, min_lr: float
) -> float:
    """`stdlib/nsl/optim/schedulers.nsl::warmup_cosine`."""
    if step < warmup:
        return base * (step / warmup) if warmup > 0 else base
    if total <= warmup:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    if progress >= 1.0:
        return min_lr
    return min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def warmup_stable_decay(
    base: float,
    step: float,
    warmup: float,
    total: float,
    decay: float,
    min_lr: float,
) -> float:
    """`stdlib/nsl/optim/schedulers.nsl::warmup_stable_decay` (WSD).

    Linear warmup `[0, warmup)`, constant `base` over `[warmup, total - decay)`,
    cosine cooldown to `min_lr` over `[total - decay, total)`, flat `min_lr`
    thereafter.
    """
    if step < warmup:
        return base * (step / warmup) if warmup > 0 else base
    stable_end = total - decay
    if step < stable_end:
        return base
    if decay <= 0.0 or step >= total:
        return min_lr
    progress = (step - stable_end) / decay
    if progress >= 1.0:
        return min_lr
    return min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def eval_schedule(
    kind: str,
    base: float,
    step: float,
    warmup: float,
    total: float,
    decay: float,
    min_lr: float,
) -> float:
    """Evaluate a named NSL learning-rate schedule (`none`, `cosine`, `wsd`)."""
    if kind == "none":
        return base
    if kind == "cosine":
        return warmup_cosine(base, step, warmup, total, min_lr)
    if kind == "wsd":
        return warmup_stable_decay(base, step, warmup, total, decay, min_lr)
    raise ValueError(f"unknown schedule kind: {kind!r}")


# --- reference optimizers (AdamW with bf16 first moment & no_decay; Muon) ---


class AdamWRef:
    """Exact PyTorch mirror of NSL's AdamW (decoupled WD, `no_decay`, `first_moment_dtype`)."""

    def __init__(
        self,
        named_params: dict[str, torch.Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        no_decay: list[str] | None = None,
        first_moment_dtype: str = "f32",
    ) -> None:
        self.named_params = named_params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.no_decay = list(no_decay or [])
        self.first_moment_dtype = first_moment_dtype
        self.t = 0
        m_dtype = torch.bfloat16 if first_moment_dtype == "bf16" else torch.float32
        self.m = {
            name: torch.zeros_like(p, dtype=m_dtype) for name, p in named_params.items()
        }
        self.v = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in named_params.items()
        }

    def zero_grad(self) -> None:
        for p in self.named_params.values():
            p.grad = None

    @torch.no_grad()
    def step(self, lr: float | None = None) -> None:
        step_lr = self.lr if lr is None else lr
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for name, p in self.named_params.items():
            if p.grad is None:
                continue
            g = p.grad.float()
            m_f32 = self.m[name].float()
            v_f32 = self.v[name]
            m_f32 = self.beta1 * m_f32 + (1.0 - self.beta1) * g
            v_f32 = self.beta2 * v_f32 + (1.0 - self.beta2) * (g * g)
            if self.first_moment_dtype == "bf16":
                self.m[name] = m_f32.to(torch.bfloat16)
                m_used = self.m[name].float()
            else:
                self.m[name] = m_f32
                m_used = m_f32
            self.v[name] = v_f32
            m_hat = m_used / bc1
            v_hat = v_f32 / bc2
            wd = 0.0 if is_no_decay(name, p, self.no_decay) else self.weight_decay
            upd = step_lr * m_hat / (torch.sqrt(v_hat) + self.eps)
            if wd > 0.0:
                p.mul_(1.0 - step_lr * wd).sub_(upd)
            else:
                p.sub_(upd)


def muon_orthogonalize(g: torch.Tensor, ns_steps: int = 5) -> torch.Tensor:
    """Exact PyTorch mirror of `stdlib/nsl/optim/muon.nsl::muon_orthogonalize`."""
    rows, cols = g.shape
    x = g.float()
    transposed = rows > cols
    if transposed:
        x = x.transpose(0, 1)
    norm = torch.sqrt(torch.sum(x * x)) + 1e-7
    x = x / norm
    for _ in range(ns_steps):
        a = x @ x.transpose(0, 1)
        b = -4.7750 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    if transposed:
        x = x.transpose(0, 1)
    return x


class MuonRef:
    """Exact PyTorch mirror of `stdlib/nsl/optim/muon.nsl::muon_step`.

    Rank-2 hidden weight matrices take the Newton-Schulz orthogonalized momentum
    arm; embeddings, the LM head, and non-rank-2 tensors take the AdamW arm at
    `adamw_lr` (scaled proportionally with the scheduled `lr`).
    """

    def __init__(
        self,
        named_params: dict[str, torch.Tensor],
        lr: float = 0.02,
        adamw_lr: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        no_decay: list[str] | None = None,
    ) -> None:
        self.named_params = named_params
        self.base_lr = lr
        self.adamw_ratio = (adamw_lr / lr) if (adamw_lr is not None and lr > 0) else 1.0
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.no_decay = list(no_decay or [])
        self.t = 0
        self.m = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in named_params.items()
        }
        self.v = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in named_params.items()
        }

    def zero_grad(self) -> None:
        for p in self.named_params.values():
            p.grad = None

    @staticmethod
    def uses_adamw_route(name: str, p: torch.Tensor) -> bool:
        return p.ndim != 2 or param_role(name, p) in ("embedding", "head")

    @torch.no_grad()
    def step(self, lr: float | None = None) -> None:
        step_lr = self.base_lr if lr is None else lr
        step_adamw_lr = step_lr * self.adamw_ratio
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for name, p in self.named_params.items():
            if p.grad is None:
                continue
            g = p.grad.float()
            wd = 0.0 if is_no_decay(name, p, self.no_decay) else self.weight_decay
            if self.uses_adamw_route(name, p):
                self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
                self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
                m_hat = self.m[name] / bc1
                v_hat = self.v[name] / bc2
                upd = step_adamw_lr * m_hat / (torch.sqrt(v_hat) + self.eps)
                if wd > 0.0:
                    p.mul_(1.0 - step_adamw_lr * wd).sub_(upd)
                else:
                    p.sub_(upd)
            else:
                self.m[name] = self.momentum * self.m[name] + g
                upd_dir = (g + self.momentum * self.m[name]) if self.nesterov else self.m[name]
                ortho = muon_orthogonalize(upd_dir, self.ns_steps)
                rows, cols = p.shape
                scale = math.sqrt(max(1.0, rows / cols))
                if wd > 0.0:
                    p.mul_(1.0 - step_lr * wd).sub_((step_lr * scale) * ortho)
                else:
                    p.sub_((step_lr * scale) * ortho)


# --- driving the NSL side --------------------------------------------------------------

TRAIN_PROGRAM = """from model import {model_class}
from nsl.nn.losses import cross_entropy

let m = {model_class}()
{load}m.to(cuda)
{save_init}let tokens = load_mmap("tokens.bin", 3)
let loader = DataLoader(tokens, batch_size={batch}, seq_len={seq}, shuffle=false, drop_last=true{loader_args})

@fused_lm_ce(enabled=true, vocab_size={vocab}, hidden_size={d_model}, batch_size={batch}, seq_len={seq})
train(model=m, epochs=1{train_args}):
    optimizer: {optimizer}
{scheduler}    step(batch):
        let logits = {forward_call}
        let flat_logits = logits.reshape([{rows}, {vocab}])
        let flat_labels = batch.labels.reshape([{rows}])
        let loss = cross_entropy(flat_logits, flat_labels)
    callbacks:
        on_step(step, loss):
            print(loss)

model_save(m, "after.nslm")
print("REFCHECK_DONE")
"""


def build_train_program(
    cfg: Cfg,
    *,
    batch: int,
    seq: int,
    optimizer: str,
    scheduler: str = "",
    train_args: str = "",
    load: str = "",
    save_init: str = 'model_save(m, "init.nslm")\n',
    packing: bool = False,
    pack_separator: int = DEFAULT_EOS_ID,
) -> str:
    """Format `TRAIN_PROGRAM` for unpacked or packed training."""
    loader_args = (
        f", packing=true, pack_separator={pack_separator}" if packing else ""
    )
    forward_call = (
        "m.forward_train_packed(batch.input_ids, batch.segment_ids, batch.position_ids, true)"
        if packing
        else "m.forward_train(batch.input_ids, true)"
    )
    return TRAIN_PROGRAM.format(
        model_class=cfg.model_class,
        load=load,
        save_init=save_init,
        batch=batch,
        seq=seq,
        loader_args=loader_args,
        rows=batch * seq,
        vocab=cfg.vocab,
        d_model=cfg.d_model,
        train_args=train_args,
        optimizer=optimizer,
        scheduler=scheduler,
        forward_call=forward_call,
    )


def format_no_decay(roles: list[str]) -> str:
    if not roles:
        return ""
    joined = ", ".join(f'"{r}"' for r in roles)
    return f", no_decay=[{joined}]"


def write_model(size: str, workdir: Path) -> Cfg:
    """Copy the size's `model.nsl` into `workdir` with dropout forced to 0.

    The two frameworks cannot share a dropout mask, so every check here runs without
    one; the copy also keeps the run off the model directory's toolchain pin.
    Supports both modern `DecoderBlock(...)` (7 args) and legacy `TransformerBlock(...)`.
    """
    directory, cfg = SIZES[size]
    model_dir = REPO / "models" / directory
    src = (model_dir / "model.nsl").read_text()
    src = re.sub(
        r"^const DROPOUT = [0-9.]+", "const DROPOUT = 0.0", src, flags=re.MULTILINE
    )
    matched = False
    for block_name in ("DecoderBlock", "TransformerBlock"):
        block = re.search(rf"{block_name}\((\d+(?:, [0-9.]+)*)\)", src)
        if block is not None:
            args = block.group(1).split(", ")
            if len(args) > 5:
                args[5] = "0.0"  # dropout_p
            src = src.replace(block.group(0), f"{block_name}({', '.join(args)})")
            matched = True
            break
    if not matched:
        raise ValueError(
            f"{directory}/model.nsl: no DecoderBlock(...) or TransformerBlock(...) literal list"
        )
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "model.nsl").write_text(src)
    cfg_path = model_dir / "config.nsl"
    if cfg_path.exists():
        (workdir / "config.nsl").write_text(cfg_path.read_text())
    return cfg


def run_nsl(nsl: str, workdir: Path, program: str, flags: list[str]) -> list[float]:
    """Run `program` from `workdir`; return the losses `on_step` printed."""
    (workdir / "prog.nsl").write_text(program)
    env = dict(os.environ)
    env.setdefault("NSL_STDLIB_PATH", str(REPO / "stdlib"))
    done = subprocess.run(
        [nsl, "run", *flags, "prog.nsl"],
        check=False,  # the output is inspected below: a failed run prints why
        cwd=workdir,
        capture_output=True,
        text=True,
        env=env,
    )
    if "REFCHECK_DONE" not in done.stdout:
        raise RuntimeError(
            f"nsl run failed (exit {done.returncode}):\n{(done.stdout + done.stderr)[-3000:]}"
        )
    return [
        float(line[8:-2])
        for line in done.stdout.splitlines()
        if line.startswith("tensor([")
    ]
