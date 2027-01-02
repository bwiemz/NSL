#!/usr/bin/env python3
"""Gate 5: PyTorch 125M Llama BF16 Parity, Memory & Speed Verification.

Compares NSL 200-step training runs on the canonical 125M Llama fixtures
(`benchmarks/fixtures/llama125m_init.safetensors`, `tokens_seq1024.bin`,
`train_config.json`) against `benchmarks/pytorch_baseline_losses.json` and
`baseline_metrics.json`:
  1. Loss parity across all 200 steps:
       max relative error <= 0.5% (0.005) or max absolute diff <= 0.005 nats.
  2. Peak VRAM (allocator & driver) strictly < PyTorch baseline.
  3. Steady throughput (tok/s) vs PyTorch eager (>= 2.0x) and compiled.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
VERIF_DIR = Path(__file__).resolve().parent
BENCH_DIR = REPO / "benchmarks"
BASELINE_JSON = REPO / "baseline_metrics.json"
PT_LOSSES_JSON = BENCH_DIR / "pytorch_baseline_losses.json"
TRAIN_CONFIG_JSON = BENCH_DIR / "fixtures" / "train_config.json"
LOCK_PATH = Path("/tmp/forge3d_gpu0.lock")
HEAVY_LOCK = REPO / ".heavy_job.lock"
TMP_WORK = REPO / ".cache" / "tmp"


def poll_driver_peak(proc: subprocess.Popen[str]) -> tuple[list[int], threading.Thread, threading.Event]:
    samples: list[int] = []
    stop = threading.Event()

    def worker() -> None:
        nv = subprocess.Popen(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert nv.stdout is not None
            for line in nv.stdout:
                if stop.is_set():
                    break
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    if int(parts[0]) == proc.pid:
                        samples.append(int(parts[1]))
        finally:
            nv.terminate()
            nv.wait(timeout=5)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    return samples, th, stop


def run_nsl_200(
    nsl_bin: Path,
    program: Path,
    exe: Path,
    env: dict[str, str],
    steps: int,
    warmup: int,
    tokens_per_step: int,
    grad_accum: int,
    hold_locks: bool,
    no_heavy_lock: bool,
    no_flock: bool,
) -> dict[str, Any]:
    build_flags = [
        "--source-ad",
        "--checkpoint-blocks",
        "--checkpoint-selective",
        "--fuse-rmsnorm-backward",
    ]
    if grad_accum >= 2:
        build_flags.append("--fuse-wgrad-accum")

    heavy_f = HEAVY_LOCK.open("w") if (hold_locks and not no_heavy_lock) else None
    lock_f = LOCK_PATH.open("w") if (hold_locks and not no_flock) else None
    try:
        if heavy_f is not None:
            fcntl.flock(heavy_f.fileno(), fcntl.LOCK_EX)

        b = subprocess.run(
            [str(nsl_bin), "build", *build_flags, str(program), "-o", str(exe)],
            cwd=program.parent,
            env=env,
            capture_output=True,
            text=True,
        )
        if b.returncode != 0:
            raise SystemExit(f"nsl build failed for {program}:\n{(b.stderr + b.stdout)[-3000:]}")

        if lock_f is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)

        proc = subprocess.Popen(
            [str(exe)],
            cwd=program.parent,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        drv_samples, drv_th, drv_stop = poll_driver_peak(proc)
        stamps: list[float] = []
        losses: list[float] = []
        raw_stdout: list[str] = []
        in_epilogue = False
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\n")
            raw_stdout.append(s)
            if s.strip() == "PEAK_BYTES":
                in_epilogue = True
                continue
            if in_epilogue or len(losses) >= steps:
                continue
            m = re.fullmatch(r"\s*(?:tensor\(\[)?\s*([^\]\s]+)\s*(?:\]\))?\s*", s)
            if m:
                try:
                    val = float(m.group(1))
                except ValueError:
                    continue
                losses.append(val)
                stamps.append(time.monotonic())

        rc = proc.wait()
        err = proc.stderr.read() if proc.stderr else ""
        time.sleep(0.25)
        drv_stop.set()
        drv_th.join(timeout=3)
    finally:
        if lock_f is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        if heavy_f is not None:
            fcntl.flock(heavy_f.fileno(), fcntl.LOCK_UN)
            heavy_f.close()

    if rc != 0:
        raise SystemExit(f"nsl parity binary failed (rc={rc}):\n{err[-2000:]}")
    if len(losses) < steps:
        raise SystemExit(f"expected {steps} losses, got {len(losses)}")
    if not all(math.isfinite(x) for x in losses):
        raise SystemExit("non-finite NSL loss detected")

    steady_gaps = [b - a for a, b in zip(stamps[warmup:-1], stamps[warmup + 1 :])]
    wall_steady = stamps[-1] - stamps[warmup]
    nsl_tok_s = (len(steady_gaps) * tokens_per_step) / wall_steady

    driver_peak_mib = max(drv_samples) if drv_samples else None
    alloc_peak_bytes = None
    for idx, line in enumerate(raw_stdout):
        if line.strip() == "PEAK_BYTES" and idx + 1 < len(raw_stdout):
            alloc_peak_bytes = int(float(raw_stdout[idx + 1]))
            break

    reserved_peak_gb = None
    m_res = re.search(r"Peak reserved:\s+([0-9.]+)\s*(GB|MB|GiB|MiB)", err)
    if m_res:
        val = float(m_res.group(1))
        unit = m_res.group(2)
        if unit in ("MB", "MiB"):
            val /= 1024.0
        reserved_peak_gb = round(val, 3)

    return {
        "program": str(program.relative_to(REPO)) if program.is_relative_to(REPO) else str(program),
        "steps": steps,
        "warmup": warmup,
        "nsl_tok_s": nsl_tok_s,
        "step_s_median": statistics.median(steady_gaps),
        "nsl_alloc_peak_bytes": alloc_peak_bytes,
        "nsl_alloc_peak_gib": round(alloc_peak_bytes / (1024**3), 4) if alloc_peak_bytes else None,
        "nsl_reserved_peak_gb": reserved_peak_gb,
        "nsl_driver_peak_mib": driver_peak_mib,
        "nsl_driver_peak_gib": round(driver_peak_mib / 1024.0, 4) if driver_peak_mib else None,
        "losses": losses,
    }


def compare_against_pt(
    nsl_run: dict[str, Any],
    pt_res: dict[str, Any],
    pt_losses: list[float],
    ref_arm: str,
    speedup_target: float,
) -> dict[str, Any]:
    steps = nsl_run["steps"]
    losses = nsl_run["losses"]
    if steps <= 0 or len(losses) < steps or len(pt_losses) < steps:
        raise ValueError(
            f"{ref_arm}: insufficient losses for {steps} steps "
            f"(nsl={len(losses)}, pt={len(pt_losses)})"
        )
    nsl_slice = losses[:steps]
    pt_slice = pt_losses[:steps]
    # Check finiteness on BOTH arms before calling Python's `max()`, which
    # silently drops NaN whenever index 0 is finite.
    all_finite = all(math.isfinite(x) for x in nsl_slice) and all(
        math.isfinite(x) for x in pt_slice
    )
    if not all_finite:
        max_abs_diff = float("nan")
        max_rel_diff = float("nan")
        loss_parity_ok = False
    else:
        abs_diffs = [abs(a - b) for a, b in zip(nsl_slice, pt_slice)]
        rel_diffs = [abs(a - b) / max(abs(b), 1e-8) for a, b in zip(nsl_slice, pt_slice)]
        max_abs_diff = max(abs_diffs)
        max_rel_diff = max(rel_diffs)
        loss_parity_ok = (
            math.isfinite(max_abs_diff)
            and math.isfinite(max_rel_diff)
            and (max_abs_diff <= 0.005 or max_rel_diff <= 0.005)
        )

    speedup = nsl_run["nsl_tok_s"] / pt_res["tok_s"]
    speed_ok = math.isfinite(speedup) and speedup >= speedup_target

    vram_ok = True
    if nsl_run["nsl_driver_peak_mib"] is not None:
        vram_ok = vram_ok and (nsl_run["nsl_driver_peak_mib"] < pt_res["driver_peak_mib"])
    if nsl_run["nsl_alloc_peak_bytes"] is not None:
        vram_ok = vram_ok and (nsl_run["nsl_alloc_peak_bytes"] < pt_res["alloc_peak_bytes"])

    return {
        "ref_arm": ref_arm,
        "nsl_tok_s": nsl_run["nsl_tok_s"],
        "pytorch_tok_s": pt_res["tok_s"],
        "speedup_vs_pytorch": speedup,
        "speedup_target": speedup_target,
        "speed_ok": speed_ok,
        "max_abs_loss_diff": max_abs_diff,
        "max_rel_loss_diff": max_rel_diff,
        "loss_parity_ok": loss_parity_ok,
        "nsl_alloc_peak_bytes": nsl_run["nsl_alloc_peak_bytes"],
        "pytorch_alloc_peak_bytes": pt_res["alloc_peak_bytes"],
        "nsl_driver_peak_mib": nsl_run["nsl_driver_peak_mib"],
        "pytorch_driver_peak_mib": pt_res["driver_peak_mib"],
        "vram_ok": vram_ok,
        "nsl_loss_first": losses[0],
        "nsl_loss_last": losses[-1],
        "pt_loss_first": pt_losses[0],
        "pt_loss_last": pt_losses[-1],
        "passed": loss_parity_ok and vram_ok and speed_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nsl", type=Path, default=REPO / "target" / "release" / "nsl")
    ap.add_argument("--program", type=Path, required=True, help="Primary NSL 125M 200-step training script")
    ap.add_argument("--bf16-program", type=Path, help="Optional pure-BF16 NSL 125M 200-step script to measure too")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--ref-arm", choices=["eager", "compile", "both"], default="both")
    ap.add_argument("--speedup-target", type=float, default=2.0)
    ap.add_argument("--require-compile-speedup", action="store_true")
    ap.add_argument("--no-flock", action="store_true")
    ap.add_argument("--no-heavy-lock", action="store_true")
    args = ap.parse_args()

    if not args.nsl.exists():
        raise SystemExit(f"missing nsl binary: {args.nsl}")
    if not BASELINE_JSON.exists() or not PT_LOSSES_JSON.exists():
        raise SystemExit("missing baseline_metrics.json or pytorch_baseline_losses.json")

    baseline = json.loads(BASELINE_JSON.read_text())
    pt_losses_doc = json.loads(PT_LOSSES_JSON.read_text())
    train_cfg = json.loads(TRAIN_CONFIG_JSON.read_text())
    steps = int(train_cfg["steps"])
    tokens_per_step = int(train_cfg["tokens_per_step"])
    grad_accum = int(train_cfg.get("grad_accum", 1))

    subprocess.run(["free", "-h"], check=False)
    subprocess.run(["df", "-h", "/tmp"], check=False)
    TMP_WORK.mkdir(parents=True, exist_ok=True)

    work_dir = VERIF_DIR / ".gate5_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(TMP_WORK)
    env["CARGO_BUILD_JOBS"] = "2"
    env.setdefault("NSL_STDLIB_PATH", str(REPO / "stdlib"))
    env["NSL_MEMSTATS"] = "1"

    try:
        primary = run_nsl_200(
            args.nsl.resolve(),
            args.program.resolve(),
            work_dir / "nsl_125m_parity",
            env,
            steps,
            args.warmup,
            tokens_per_step,
            grad_accum,
            True,
            args.no_heavy_lock,
            args.no_flock,
        )

        pure_bf16_summary: dict[str, Any] | None = None
        if args.bf16_program is not None and args.bf16_program.exists():
            pure_run = run_nsl_200(
                args.nsl.resolve(),
                args.bf16_program.resolve(),
                work_dir / "nsl_125m_parity_bf16",
                env,
                steps,
                args.warmup,
                tokens_per_step,
                grad_accum,
                True,
                args.no_heavy_lock,
                args.no_flock,
            )
            pure_bf16_summary = {
                k: v for k, v in pure_run.items() if k != "losses"
            }
            pure_bf16_summary["vs_eager"] = compare_against_pt(
                pure_run, baseline["pytorch"]["eager"], pt_losses_doc["arms"]["eager"], "eager", args.speedup_target
            )
            pure_bf16_summary["vs_compile"] = compare_against_pt(
                pure_run, baseline["pytorch"]["compile"], pt_losses_doc["arms"]["compile"], "compile", args.speedup_target
            )

        arms = ["eager", "compile"] if args.ref_arm == "both" else [args.ref_arm]
        comparisons: dict[str, Any] = {}
        for arm in arms:
            comparisons[arm] = compare_against_pt(
                primary,
                baseline["pytorch"][arm],
                pt_losses_doc["arms"][arm],
                arm,
                args.speedup_target,
            )

        if args.ref_arm == "both":
            eager_ok = comparisons["eager"]["passed"]
            compile_c = comparisons["compile"]
            compile_ok = compile_c["loss_parity_ok"] and compile_c["vram_ok"] and (
                compile_c["speed_ok"] if args.require_compile_speedup else True
            )
            passed = eager_ok and compile_ok
        else:
            passed = comparisons[args.ref_arm]["passed"]

        report = {
            "passed": passed,
            "primary_program": primary["program"],
            "primary_metrics": {k: v for k, v in primary.items() if k != "losses"},
            "comparisons": comparisons,
            "pure_bf16_arm": pure_bf16_summary,
        }
        out_json = VERIF_DIR / "gate5_report.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0 if passed else 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
