#!/usr/bin/env python3
"""Gate 4: Filtered compute-sanitizer (16 GiB RSS watchdog) + 500-step NSL soak test.

SAFETY RULES ENFORCED BY THIS HARNESS:
  1. Never run racecheck/initcheck/synccheck unfiltered on multi-layer Transformer
     training or cuBLAS. Both racecheck and synccheck are strictly filtered with
     `--kernel-name "regex:^(nsl_|flash_attn|csha_)"` and run on a tiny 1-layer
     unit-test NSL binary (`seq=64, batch=2, d_model=128`).
  2. Every compute-sanitizer subprocess is wrapped in a hard 16 GiB host-RAM RSS
     watchdog polling `/proc/<pid>/status` VmRSS across the process tree every 0.5s
     and SIGKILLing immediately on breach.
  3. All GPU 0 commands are serialized via `flock /tmp/forge3d_gpu0.lock` (acquired
     at script startup or via `--no-flock` if the caller already holds the lock).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
VERIF_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = REPO / "benchmarks" / "fixtures"
SAN_BIN = Path("/opt/cuda/bin/compute-sanitizer")
LOCK_PATH = Path("/tmp/forge3d_gpu0.lock")
HEAVY_LOCK = REPO / ".heavy_job.lock"
TMP_WORK = REPO / ".cache" / "tmp"
RSS_LIMIT_KB = 16 * 1024 * 1024  # 16 GiB hard limit
CUSTOM_KERNEL_REGEX = "regex=^(nsl_|flash_attn|csha_)"

TINY_UNIT_NSL = """\
# Tiny 1-layer BF16 transformer step for filtered compute-sanitizer checks.
from nsl.nn.norms import RMSNorm
from nsl.nn.rope import RotaryEmbedding
from nsl.nn.losses import cross_entropy

model TinySanitizerBlock:
    param embed: Tensor = randn([1024, 128]) * full([1], 0.02)
    param rope_emb: RotaryEmbedding = RotaryEmbedding(64, 128, 10000.0)
    param attn_norm: RMSNorm = RMSNorm(128)
    param wq: Tensor = randn([128, 128]) * full([1], 0.05)
    param wk: Tensor = randn([128, 64]) * full([1], 0.05)
    param wv: Tensor = randn([128, 64]) * full([1], 0.05)
    param wo: Tensor = randn([128, 128]) * full([1], 0.05)
    param ffn_norm: RMSNorm = RMSNorm(128)
    param wg: Tensor = randn([128, 256]) * full([1], 0.05)
    param wu: Tensor = randn([128, 256]) * full([1], 0.05)
    param wd: Tensor = randn([256, 128]) * full([1], 0.05)
    @param_role("head")
    param lm_head: Tensor = randn([1024, 128]) * full([1], 0.02)

    fn forward_train(self, ids: Tensor) -> Tensor:
        let s = ids.shape
        let b = s[0]
        let seq = s[1]
        let x = embedding_lookup(self.embed, ids.reshape([b * seq])).reshape([b, seq, 128])
        let h = self.attn_norm.forward(x)
        let q = (h @ self.wq).reshape([b, seq, 2, 64]).transpose(1, 2)
        let k = (h @ self.wk).reshape([b, seq, 1, 64]).transpose(1, 2)
        let v = (h @ self.wv).reshape([b, seq, 1, 64]).transpose(1, 2)
        let qr = self.rope_emb.forward(q, seq)
        let kr = self.rope_emb.forward(k, seq)
        let a = scaled_dot_product_attention(qr, kr, v, 0.125, true)
        x = x + (a.transpose(1, 2).reshape([b, seq, 128]) @ self.wo)
        let fh = self.ffn_norm.forward(x)
        x = x + ((silu(fh @ self.wg) * (fh @ self.wu)) @ self.wd)
        return x @ self.lm_head.transpose(0, 1)

let m = TinySanitizerBlock()
m.to(cuda)
let tokens = load_mmap("{tokens}", 3)
let loader = DataLoader(tokens, batch_size=2, seq_len=64, shuffle=false, drop_last=true)

@fused_lm_ce(enabled=true, vocab_size=1024, hidden_size=128, batch_size=2, seq_len=64)
train(model: m, epochs: 1, grad_accumulation: 1, schedule_unit: "optimizer_step", grad_clip: 1.0, precision: bf16):
    optimizer: AdamW(lr: 0.0003, weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8)
    scheduler: warmup_cosine(warmup_steps: 1, total_steps: 2, min_lr: 0.00003)
    step(batch):
        let logits = m.forward_train(batch.input_ids)
        let loss = cross_entropy(logits.reshape([128, 1024]), batch.labels.reshape([128]))
        return loss
    callbacks:
        on_step(step, loss):
            print(loss)

print("TINY_SAN_COMPLETE")
"""


def get_tree_rss_kb(root_pid: int) -> int:
    pids = {root_pid}
    entries: list[tuple[int, int]] = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                raw = Path(f"/proc/{entry}/stat").read_text()
                rparen = raw.rfind(")")
                rest = raw[rparen + 2 :].split()
                entries.append((int(entry), int(rest[1])))
            except OSError:
                pass
    changed = True
    while changed:
        changed = False
        for pid, ppid in entries:
            if ppid in pids and pid not in pids:
                pids.add(pid)
                changed = True
    total_kb = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total_kb += int(line.split()[1])
                    break
        except OSError:
            pass
    return total_kb


def run_with_rss_watchdog(
    cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float = 300.0
) -> dict[str, Any]:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    peak_kb = 0
    killed_reason: str | None = None
    stop = False

    def watchdog() -> None:
        nonlocal peak_kb, killed_reason
        start = time.monotonic()
        while not stop:
            rss = get_tree_rss_kb(proc.pid)
            if rss > peak_kb:
                peak_kb = rss
            if rss > RSS_LIMIT_KB:
                killed_reason = f"host RSS watchdog tripped ({rss / (1024**2):.2f} GiB > 16.0 GiB)"
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                return
            if time.monotonic() - start > timeout_s:
                killed_reason = f"timeout after {timeout_s}s"
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                return
            time.sleep(0.5)

    th = threading.Thread(target=watchdog, daemon=True)
    th.start()
    out, err = proc.communicate()
    stop = True
    th.join(timeout=2)
    return {
        "rc": proc.returncode,
        "peak_rss_kb": peak_kb,
        "killed_reason": killed_reason,
        "stdout": out,
        "stderr": err,
    }


def check_sanitizer_errors(output: str) -> int:
    m = re.search(r"ERROR SUMMARY:\s*(\d+)\s+error", output)
    if m:
        return int(m.group(1))
    m2 = re.search(r"RACECHECK SUMMARY:\s*\d+\s+hazards displayed\s*\((\d+)\s+error", output)
    if m2:
        return int(m2.group(1))
    return -1


def parse_leak_summary(output: str) -> tuple[int | None, int | None]:
    m = re.search(r"LEAK SUMMARY:\s*(\d+)\s+bytes leaked in\s*(\d+)\s+allocation", output)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def run_sanitizer_suite(nsl_bin: Path, work_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    import numpy as np

    san_dir = work_dir / "sanitizer_unit"
    san_dir.mkdir(parents=True, exist_ok=True)
    tok_path = san_dir / "tiny_tokens.bin"
    rng = np.random.Generator(np.random.PCG64(7))
    rng.integers(0, 1024, size=2 * 64 * 2 + 8, dtype=np.uint16).tofile(tok_path)

    src = san_dir / "tiny_unit.nsl"
    src.write_text(TINY_UNIT_NSL.format(tokens=tok_path))
    exe = san_dir / "tiny_unit"

    b = subprocess.run(
        [
            str(nsl_bin),
            "build",
            "--source-ad",
            "--checkpoint-blocks",
            "--checkpoint-selective",
            "--fuse-rmsnorm-backward",
            str(src),
            "-o",
            str(exe),
        ],
        cwd=san_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    if b.returncode != 0:
        return {"passed": False, "build_error": (b.stderr + b.stdout)[-2000:]}

    results: dict[str, Any] = {}
    all_ok = True
    tools = [
        ("memcheck", ["--tool", "memcheck"]),
        ("leakcheck", ["--tool", "memcheck", "--leak-check=full"]),
        ("racecheck", ["--tool", "racecheck", "--kernel-name", CUSTOM_KERNEL_REGEX]),
        ("synccheck", ["--tool", "synccheck", "--kernel-name", CUSTOM_KERNEL_REGEX]),
    ]
    for name, flags in tools:
        if not SAN_BIN.exists():
            results[name] = {"skipped": True, "reason": f"{SAN_BIN} not found"}
            all_ok = False
            continue
        cmd = [str(SAN_BIN), *flags, str(exe)]
        print(f"[gate4] running compute-sanitizer {name}...", flush=True)
        r = run_with_rss_watchdog(cmd, san_dir, env, timeout_s=300.0)
        combined = r["stdout"] + "\n" + r["stderr"]
        err_cnt = check_sanitizer_errors(combined)
        leaked_bytes, leaked_allocs = parse_leak_summary(combined) if name == "leakcheck" else (None, None)
        leak_ok = True if name != "leakcheck" else (leaked_bytes == 0 and leaked_allocs == 0)
        ok = (
            r["rc"] == 0
            and r["killed_reason"] is None
            and err_cnt == 0
            and leak_ok
            and "TINY_SAN_COMPLETE" in r["stdout"]
        )
        if not ok:
            all_ok = False
        results[name] = {
            "ok": ok,
            "rc": r["rc"],
            "error_count": err_cnt,
            "leaked_bytes": leaked_bytes,
            "leaked_allocs": leaked_allocs,
            "peak_rss_gib": round(r["peak_rss_kb"] / (1024**2), 3),
            "killed_reason": r["killed_reason"],
            "stdout_tail": r["stdout"][-2000:],
            "stderr_tail": r["stderr"][-1000:],
        }
        extra = f" leaked={leaked_bytes}B/{leaked_allocs}allocs" if name == "leakcheck" else ""
        print(
            f"[gate4] {name}: ok={ok} errors={err_cnt}{extra} peak_rss={results[name]['peak_rss_gib']:.3f} GiB",
            flush=True,
        )
    return {"passed": all_ok, "tools": results}


def run_soak_500(nsl_program: Path, nsl_bin: Path, work_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    """Run 500-step 125M BF16 soak harness and check VRAM/RSS leak stability."""
    soak_dir = work_dir / "soak_500"
    soak_dir.mkdir(parents=True, exist_ok=True)
    exe = soak_dir / "soak_prog"
    src_text = nsl_program.read_text()
    m_accum = re.search(r"grad_accumulation\s*[:=]\s*(\d+)", src_text)
    grad_accum = int(m_accum.group(1)) if m_accum else 1
    build_flags = [
        "--source-ad",
        "--checkpoint-blocks",
        "--checkpoint-selective",
        "--fuse-rmsnorm-backward",
    ]
    if grad_accum >= 2:
        build_flags.append("--fuse-wgrad-accum")
    b = subprocess.run(
        [
            str(nsl_bin),
            "build",
            *build_flags,
            str(nsl_program),
            "-o",
            str(exe),
        ],
        cwd=nsl_program.parent,
        env=env,
        capture_output=True,
        text=True,
    )
    if b.returncode != 0:
        return {"passed": False, "build_error": (b.stderr + b.stdout)[-2000:]}

    # Monitor driver VRAM + host RSS while running 500 steps
    proc = subprocess.Popen(
        [str(exe)],
        cwd=nsl_program.parent,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    samples: list[tuple[float, int, int]] = []  # (elapsed_s, driver_mib, host_rss_kb)
    stop = False

    def monitor() -> None:
        t0 = time.monotonic()
        while not stop:
            rss_kb = get_tree_rss_kb(proc.pid)
            drv_mib = 0
            try:
                nv = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                for line in nv.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == proc.pid:
                        drv_mib = int(parts[1])
            except Exception:
                pass
            samples.append((time.monotonic() - t0, drv_mib, rss_kb))
            time.sleep(1.0)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    out, err = proc.communicate(timeout=1800)
    stop = True
    th.join(timeout=2)

    losses: list[float] = []
    for line in out.splitlines():
        m = re.fullmatch(r"\s*(?:tensor\(\[)?\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(?:\]\))?\s*", line)
        if m:
            losses.append(float(m.group(1)))

    # Steady window: second half vs mid-point
    valid_drv = [s[1] for s in samples if s[1] > 0]
    drv_mid = valid_drv[len(valid_drv) // 3] if valid_drv else 0
    drv_end = valid_drv[-1] if valid_drv else 0
    drv_peak = max(valid_drv) if valid_drv else 0
    rss_mid = samples[len(samples) // 3][2] if samples else 0
    rss_end = samples[-1][2] if samples else 0

    all_finite = len(losses) >= 500 and all(math.isfinite(x) for x in losses)
    vram_delta_mib = drv_end - drv_mid
    rss_delta_mib = (rss_end - rss_mid) / 1024.0
    passed = proc.returncode == 0 and all_finite and vram_delta_mib <= 16 and rss_delta_mib <= 128.0

    return {
        "passed": passed,
        "rc": proc.returncode,
        "loss_count": len(losses),
        "all_finite": all_finite,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "driver_peak_mib": drv_peak,
        "driver_steady_delta_mib": vram_delta_mib,
        "host_rss_steady_delta_mib": round(rss_delta_mib, 2),
        "stderr_tail": err[-1200:],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nsl", type=Path, default=REPO / "target" / "release" / "nsl")
    ap.add_argument("--soak-nsl", type=Path, help="Path to 500-step 125M Llama BF16 NSL script")
    ap.add_argument("--skip-soak", action="store_true", help="Run sanitizer unit suite only")
    ap.add_argument("--no-flock", action="store_true")
    ap.add_argument("--no-heavy-lock", action="store_true")
    args = ap.parse_args()

    if not args.nsl.exists():
        raise SystemExit(f"nsl binary not found at {args.nsl}")

    subprocess.run(["free", "-h"], check=False)
    subprocess.run(["df", "-h", "/tmp"], check=False)
    TMP_WORK.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(TMP_WORK)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(REPO / ".cache" / "torchinductor")
    env["TRITON_CACHE_DIR"] = str(REPO / ".cache" / "triton")
    env["CARGO_BUILD_JOBS"] = "2"
    env.setdefault("NSL_STDLIB_PATH", str(REPO / "stdlib"))

    work_dir = VERIF_DIR / ".gate4_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    heavy_f = HEAVY_LOCK.open("w") if not args.no_heavy_lock else None
    lock_f = LOCK_PATH.open("w") if not args.no_flock else None
    try:
        if heavy_f is not None:
            fcntl.flock(heavy_f.fileno(), fcntl.LOCK_EX)
        if lock_f is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)

        san_res = run_sanitizer_suite(args.nsl.resolve(), work_dir, env)
        report["sanitizer"] = san_res

        if not args.skip_soak:
            if args.soak_nsl is None or not args.soak_nsl.exists():
                raise SystemExit("--soak-nsl <path> required unless --skip-soak is passed")
            soak_res = run_soak_500(args.soak_nsl.resolve(), args.nsl.resolve(), work_dir, env)
            report["soak_500"] = soak_res
            passed = san_res["passed"] and soak_res["passed"]
        else:
            passed = san_res["passed"]

        report["passed"] = passed
        out_json = VERIF_DIR / "gate4_report.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[gate4] passed={passed} -> {out_json}")
        return 0 if passed else 1
    finally:
        if lock_f is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        if heavy_f is not None:
            fcntl.flock(heavy_f.fileno(), fcntl.LOCK_UN)
            heavy_f.close()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
