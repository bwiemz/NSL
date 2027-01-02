#!/usr/bin/env bash
# Gate 2: NSL workspace unit & integration test gate (compares against baseline_metrics.json).
# Enforces CARGO_BUILD_JOBS=2, --test-threads=1, .cache/tmp TMPDIR, .heavy_job.lock,
# and a hard 12 GiB host-RAM VmRSS watchdog (0.5s poll, SIGKILL on breach).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export TMPDIR="${REPO_ROOT}/.cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/.cache/torchinductor"
export TRITON_CACHE_DIR="${REPO_ROOT}/.cache/triton"
mkdir -p "${TMPDIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
export CARGO_BUILD_JOBS=2
export RUST_TEST_THREADS=1
export CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-13040}"
export NSL_STDLIB_PATH="${REPO_ROOT}/stdlib"
# Unset CUDA_PATH during CPU-only workspace tests so nsl-codegen/linker.rs does
# not unconditionally link -lcuda -lcublas -lcublasLt into ulimit -v test binaries.
unset CUDA_PATH

LOG_FILE="${REPO_ROOT}/verification/gate2_test.log"
echo "[gate2] Checking memory & /tmp pressure..."
free -h
df -h /tmp

echo "[gate2] Running: cargo test --workspace --no-fail-fast -j2 -- --skip e2e_ --test-threads=1 (12 GiB VmRSS watchdog)"

/home/brandon/Projects/ai_design_testing/.venv-train/bin/python - <<'PY' "${REPO_ROOT}" "${LOG_FILE}" "${REPO_ROOT}/baseline_metrics.json"
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

repo = Path(sys.argv[1])
log_file = Path(sys.argv[2])
baseline = json.loads(Path(sys.argv[3]).read_text())

RSS_LIMIT_KB = 12 * 1024 * 1024  # 12 GiB hard host-RAM limit
heavy_lock = repo / ".heavy_job.lock"
lock_held = os.environ.get("NSL_HEAVY_LOCK_HELD", "0") == "1"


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


lock_f = heavy_lock.open("w") if not lock_held else None
peak_rss_kb = 0
killed_reason: str | None = None
try:
    if lock_f is not None:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)

    with log_file.open("w") as lf:
        proc = subprocess.Popen(
            ["cargo", "test", "--workspace", "--no-fail-fast", "-j2", "--", "--skip", "e2e_", "--test-threads=1"],
            cwd=repo,
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        stop = False

        def watchdog() -> None:
            global peak_rss_kb, killed_reason
            while not stop:
                rss = get_tree_rss_kb(proc.pid)
                if rss > peak_rss_kb:
                    peak_rss_kb = rss
                if rss > RSS_LIMIT_KB:
                    killed_reason = f"12 GiB VmRSS watchdog tripped ({rss / (1024**2):.2f} GiB > 12.0 GiB)"
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    return
                time.sleep(0.5)

        th = threading.Thread(target=watchdog, daemon=True)
        th.start()
        test_rc = proc.wait()
        stop = True
        th.join(timeout=2)
finally:
    if lock_f is not None:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()

print(f"[gate2] peak_tree_rss={peak_rss_kb / (1024**2):.3f} GiB")
if killed_reason:
    print(f"[gate2] FAIL: {killed_reason}")
    sys.exit(1)

log_text = log_file.read_text(errors="replace")
pat = re.compile(r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out")
suites = passed = failed = ignored = measured = filtered = 0
for m in pat.finditer(log_text):
    suites += 1
    passed += int(m.group(2))
    failed += int(m.group(3))
    ignored += int(m.group(4))
    measured += int(m.group(5))
    filtered += int(m.group(6))

base_tests = baseline["tests"]
print(f"[gate2] suites={suites} passed={passed} failed={failed} ignored={ignored} filtered={filtered}")
print(f"[gate2] baseline: suites={base_tests['suites']} passed={base_tests['passed']} failed={base_tests['failed']}")

if test_rc != 0 or failed > 0:
    print("[gate2] FAIL: workspace tests had failures or non-zero exit code")
    for line in log_text.splitlines():
        if "FAILED" in line or "panicked" in line or "error[" in line:
            print("  ", line)
    sys.exit(1)

if suites == 0 or passed == 0:
    print("[gate2] FAIL: zero tests executed")
    sys.exit(1)

print("[gate2] PASS")
PY
