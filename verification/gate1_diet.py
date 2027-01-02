#!/usr/bin/env python3
"""Gate 1: Compiler & Runtime Diet Verification against Step 0 baseline_metrics.json.

Measures:
  - crates/ Rust file count, total lines, and non-blank/non-comment SLOC
  - Clean release+cuda build wall time & peak RSS (staged in target-gate1-probe/, deleted after)
  - target/ artifact size, unstripped & stripped `nsl` binary size, `libnsl_runtime.a` size
  - `cargo check -p nsl-semantic` cold & warm time
  - `nsl check` wall time on small & model `.nsl` files
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
BASELINE_JSON = REPO / "baseline_metrics.json"
REPORT_JSON = Path(__file__).resolve().parent / "gate1_report.json"
PROBE_TARGET = REPO / "target-gate1-probe"
TMP_WORK = REPO / ".cache" / "tmp"
HEAVY_LOCK = REPO / ".heavy_job.lock"


def count_rust_sloc(crates_dir: Path) -> dict[str, Any]:
    total_files = 0
    total_lines = 0
    code_lines = 0
    per_crate: dict[str, dict[str, int]] = {}
    for crate_dir in sorted(p for p in crates_dir.iterdir() if p.is_dir()):
        cf = cl = ccl = 0
        for rs in crate_dir.rglob("*.rs"):
            cf += 1
            lines = rs.read_text(errors="replace").splitlines()
            cl += len(lines)
            ccl += sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("//"))
        per_crate[crate_dir.name] = {
            "files": cf,
            "total_lines": cl,
            "code_lines": ccl,
        }
        total_files += cf
        total_lines += cl
        code_lines += ccl
    return {
        "total_files": total_files,
        "total_lines": total_lines,
        "code_lines": code_lines,
        "per_crate": per_crate,
    }


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for fn in files:
            fp = Path(root) / fn
            try:
                total += fp.lstat().st_size
            except OSError:
                pass
    return total


def measure_tree_rss_run(cmd: list[str], env: dict[str, str], cwd: Path) -> tuple[int, float, int, int]:
    peak_tree_kb = 0
    stop = False
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env)

    def poll() -> None:
        nonlocal peak_tree_kb
        while not stop:
            try:
                pids = {proc.pid}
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
                if total_kb > peak_tree_kb:
                    peak_tree_kb = total_kb
            except Exception:
                pass
            time.sleep(0.2)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    rc = proc.wait()
    wall = time.monotonic() - t0
    stop = True
    th.join(timeout=2)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return rc, wall, int(ru.ru_maxrss), peak_tree_kb


def pct_delta(new: float, old: float) -> float:
    if old == 0:
        return 0.0
    return ((new - old) / old) * 100.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-clean-build", action="store_true", help="Skip clean cargo release+cuda probe")
    ap.add_argument("--no-heavy-lock", action="store_true", help="Caller already holds .heavy_job.lock")
    args = ap.parse_args()

    if not BASELINE_JSON.exists():
        raise SystemExit(f"missing {BASELINE_JSON}")
    baseline = json.loads(BASELINE_JSON.read_text())
    sloc = count_rust_sloc(REPO / "crates")

    report: dict[str, Any] = {
        "sloc": sloc,
        "build": None,
        "checks": {},
        "passed": True,
    }

    base_sloc = baseline["compiler"]["sloc"]
    print("=== Gate 1: NSL Diet & Build Metrics ===")
    print(
        f"SLOC (code lines): {sloc['code_lines']:,} vs baseline {base_sloc['code_lines']:,} "
        f"({pct_delta(sloc['code_lines'], base_sloc['code_lines']):+.1f}%)"
    )
    print(
        f"Rust files       : {sloc['total_files']:,} vs baseline {base_sloc['total_files']:,} "
        f"({pct_delta(sloc['total_files'], base_sloc['total_files']):+.1f}%)"
    )

    if not args.skip_clean_build:
        subprocess.run(["free", "-h"], check=False)
        subprocess.run(["df", "-h", "/tmp"], check=False)
        TMP_WORK.mkdir(parents=True, exist_ok=True)
        if PROBE_TARGET.exists():
            shutil.rmtree(PROBE_TARGET)
        env = os.environ.copy()
        env["TMPDIR"] = str(TMP_WORK)
        env["CARGO_BUILD_JOBS"] = "2"
        env["CARGO_TARGET_DIR"] = str(PROBE_TARGET)
        env.setdefault("CUDARC_CUDA_VERSION", "13040")
        env["NSL_STDLIB_PATH"] = str(REPO / "stdlib")
        lock_f = HEAVY_LOCK.open("w") if not args.no_heavy_lock else None
        try:
            if lock_f is not None:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            rc, wall_s, max_child_kb, peak_tree_kb = measure_tree_rss_run(
                ["cargo", "build", "--release", "--features", "cuda", "-j2"], env, REPO
            )
            if rc != 0:
                report["passed"] = False
                raise SystemExit(f"clean release+cuda build failed with rc={rc}")

            nsl_bin = PROBE_TARGET / "release" / "nsl"
            nsl_stripped = PROBE_TARGET / "release" / "nsl.stripped"
            shutil.copy2(nsl_bin, nsl_stripped)
            subprocess.run(["strip", str(nsl_stripped)], check=True)
            rt_a = PROBE_TARGET / "release" / "libnsl_runtime.a"

            t0 = time.monotonic()
            r_c1 = subprocess.run(["cargo", "check", "-p", "nsl-semantic", "-j2"], cwd=REPO, env=env, capture_output=True)
            sem_cold = time.monotonic() - t0
            t0 = time.monotonic()
            r_c2 = subprocess.run(["cargo", "check", "-p", "nsl-semantic", "-j2"], cwd=REPO, env=env, capture_output=True)
            sem_warm = time.monotonic() - t0

            hello_times = []
            for _ in range(3):
                t0 = time.monotonic()
                rh = subprocess.run([str(nsl_bin), "check", "examples/hello.nsl"], cwd=REPO, env=env, capture_output=True)
                hello_times.append(time.monotonic() - t0)
                if rh.returncode != 0:
                    report["passed"] = False

            coder_times = []
            for _ in range(3):
                t0 = time.monotonic()
                rc_m = subprocess.run(
                    [str(nsl_bin), "check", "models/coder50m/model.nsl"], cwd=REPO, env=env, capture_output=True
                )
                coder_times.append(time.monotonic() - t0)
                if rc_m.returncode != 0:
                    report["passed"] = False

            build_hello_times = []
            hello_exe = PROBE_TARGET / "hello_probe_bin"
            for _ in range(3):
                t0 = time.monotonic()
                rb = subprocess.run(
                    [str(nsl_bin), "build", "examples/hello.nsl", "-o", str(hello_exe)],
                    cwd=REPO,
                    env=env,
                    capture_output=True,
                )
                build_hello_times.append(time.monotonic() - t0)
                if rb.returncode != 0:
                    report["passed"] = False

            test_fw_times = []
            for _ in range(3):
                t0 = time.monotonic()
                rt = subprocess.run(
                    [str(nsl_bin), "test", "examples/m15_test_framework.nsl"],
                    cwd=REPO,
                    env=env,
                    capture_output=True,
                )
                test_fw_times.append(time.monotonic() - t0)
                if rt.returncode != 0:
                    report["passed"] = False

            stdlib_bytes = dir_bytes(REPO / "stdlib")
            nsl_stripped_bytes = nsl_stripped.stat().st_size
            rt_a_bytes = rt_a.stat().st_size if rt_a.exists() else 0

            build_metrics = {
                "clean_release_cuda_wall_s": round(wall_s, 3),
                "clean_release_cuda_max_child_rss_kb": max_child_kb,
                "clean_release_cuda_peak_tree_rss_kb": peak_tree_kb,
                "clean_target_bytes": dir_bytes(PROBE_TARGET),
                "nsl_unstripped_bytes": nsl_bin.stat().st_size,
                "nsl_stripped_bytes": nsl_stripped_bytes,
                "libnsl_runtime_a_bytes": rt_a_bytes if rt_a.exists() else None,
                "stdlib_bytes": stdlib_bytes,
                "toolchain_footprint_bytes": nsl_stripped_bytes + rt_a_bytes + stdlib_bytes,
                "cargo_check_semantic_cold_s": round(sem_cold, 3) if r_c1.returncode == 0 else None,
                "cargo_check_semantic_warm_s": round(sem_warm, 3) if r_c2.returncode == 0 else None,
                "nsl_check_hello_median_s": round(statistics.median(hello_times), 4),
                "nsl_check_coder50m_model_median_s": round(statistics.median(coder_times), 4),
                "nsl_build_hello_median_s": round(statistics.median(build_hello_times), 4),
                "nsl_test_example_median_s": round(statistics.median(test_fw_times), 4),
            }
            report["build"] = build_metrics

            base_b = baseline["compiler"]
            for label, cur, ref in [
                ("Clean build time (s)", build_metrics["clean_release_cuda_wall_s"], base_b["clean_release_cuda_wall_s"]),
                ("Clean target/ (MiB)", build_metrics["clean_target_bytes"] / (1024**2), base_b["clean_target_bytes"] / (1024**2)),
                ("Stripped nsl (MiB)", build_metrics["nsl_stripped_bytes"] / (1024**2), base_b["nsl_stripped_bytes"] / (1024**2)),
                ("cargo check semantic (s)", build_metrics["cargo_check_semantic_cold_s"] or 0.0, base_b["cargo_check_semantic_cold_s"]),
            ]:
                print(f"{label:26s}: {cur:8.2f} vs baseline {ref:8.2f} ({pct_delta(cur, ref):+.1f}%)")
            print(
                f"{'Toolchain footprint (MiB)':26s}: {build_metrics['toolchain_footprint_bytes'] / (1024**2):8.2f} "
                f"(nsl={nsl_stripped_bytes / (1024**2):.2f}, rt={rt_a_bytes / (1024**2):.2f}, stdlib={stdlib_bytes / (1024**2):.2f})"
            )
            print(
                f"{'nsl check/build/test (ms)':26s}: "
                f"check={build_metrics['nsl_check_hello_median_s']*1000:.1f}ms "
                f"build={build_metrics['nsl_build_hello_median_s']*1000:.1f}ms "
                f"test={build_metrics['nsl_test_example_median_s']*1000:.1f}ms"
            )
        finally:
            if lock_f is not None:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                lock_f.close()
            if PROBE_TARGET.exists():
                shutil.rmtree(PROBE_TARGET, ignore_errors=True)

    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {REPORT_JSON}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
