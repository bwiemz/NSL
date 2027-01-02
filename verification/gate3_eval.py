#!/usr/bin/env python3
"""Gate 3 Runner: Executes the 10 blind NSL tasks defined in gate3_ai_eval_spec.json."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
VERIF_DIR = Path(__file__).resolve().parent
SPEC_JSON = VERIF_DIR / "gate3_ai_eval_spec.json"


def run_task(nsl_bin: Path, task: dict[str, Any], work_dir: Path, env: dict[str, str]) -> tuple[bool, str]:
    src = REPO / task["file"]
    mode = task["mode"]
    cwd = src.parent

    if mode == "check_negative":
        r = subprocess.run(
            [str(nsl_bin), "check", "--format=json", str(src)], cwd=cwd, env=env, capture_output=True, text=True
        )
        if r.returncode == 0:
            return False, "check_negative unexpectedly succeeded (rc=0)"
        diag_lines = [ln for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip().startswith("{")]
        if not diag_lines:
            return False, f"check_negative --format=json emitted no JSON diagnostics (rc={r.returncode})"
        try:
            for ln in diag_lines:
                json.loads(ln)
        except json.JSONDecodeError as e:
            return False, f"check_negative invalid JSON diagnostic: {e}"
        return True, f"check_negative rc={r.returncode} json_diags={len(diag_lines)}"

    if mode == "check_and_run":
        rc1 = subprocess.run([str(nsl_bin), "check", str(src)], cwd=cwd, env=env, capture_output=True, text=True)
        if rc1.returncode != 0:
            return False, f"check failed: {(rc1.stderr + rc1.stdout)[-500:]}"
        rc2 = subprocess.run([str(nsl_bin), "run", str(src)], cwd=cwd, env=env, capture_output=True, text=True)
        ok = rc2.returncode == 0 and task["expect_stdout"] in rc2.stdout
        return ok, f"run rc={rc2.returncode} out={rc2.stdout.strip()[-200:]}"

    if mode == "check_linear_and_run":
        rc1 = subprocess.run(
            [str(nsl_bin), "check", "--linear-types", str(src)], cwd=cwd, env=env, capture_output=True, text=True
        )
        if rc1.returncode != 0:
            return False, f"check --linear-types failed: {(rc1.stderr + rc1.stdout)[-500:]}"
        rc2 = subprocess.run([str(nsl_bin), "run", str(src)], cwd=cwd, env=env, capture_output=True, text=True)
        ok = rc2.returncode == 0 and task["expect_stdout"] in rc2.stdout
        return ok, f"run rc={rc2.returncode} out={rc2.stdout.strip()[-200:]}"

    if mode == "cli_suite":
        rc_c = subprocess.run(
            [str(nsl_bin), "check", "--format=json", str(src)], cwd=cwd, env=env, capture_output=True, text=True
        )
        if rc_c.returncode != 0:
            return False, f"nsl check --format=json failed: {(rc_c.stderr + rc_c.stdout)[-500:]}"
        rc_t = subprocess.run([str(nsl_bin), "test", str(src)], cwd=cwd, env=env, capture_output=True, text=True)
        if rc_t.returncode != 0:
            return False, f"nsl test failed: {(rc_t.stderr + rc_t.stdout)[-500:]}"
        rc_t0 = subprocess.run(
            [str(nsl_bin), "test", "--filter", "__nonexistent_xyz__", str(src)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        if rc_t0.returncode != 2:
            return False, f"nsl test 0-match expected exit 2, got {rc_t0.returncode}"
        rc_f = subprocess.run([str(nsl_bin), "fmt", "--check", str(src)], cwd=cwd, env=env, capture_output=True, text=True)
        if rc_f.returncode != 0:
            return False, f"nsl fmt --check failed: {(rc_f.stderr + rc_f.stdout)[-500:]}"
        exe = work_dir / "task09_bin"
        rc_b = subprocess.run([str(nsl_bin), "build", str(src), "-o", str(exe)], cwd=cwd, env=env, capture_output=True, text=True)
        if rc_b.returncode != 0:
            return False, f"nsl build failed: {(rc_b.stderr + rc_b.stdout)[-500:]}"
        rc_r = subprocess.run([str(exe)], cwd=cwd, env=env, capture_output=True, text=True)
        ok = rc_r.returncode == 0 and task["expect_stdout"] in rc_r.stdout
        return ok, f"cli_suite rc={rc_r.returncode}"

    return False, f"unknown mode {mode}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nsl", type=Path, default=REPO / "target" / "release" / "nsl")
    args = ap.parse_args()

    nsl_bin = args.nsl.resolve()
    if not nsl_bin.exists():
        raise SystemExit(f"nsl binary not found: {nsl_bin}")

    spec = json.loads(SPEC_JSON.read_text())
    tmp_work = REPO / ".cache" / "tmp"
    tmp_work.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_work)
    env["CARGO_BUILD_JOBS"] = "2"
    env.setdefault("NSL_STDLIB_PATH", str(REPO / "stdlib"))

    work_dir = VERIF_DIR / ".gate3_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    results = []
    passed = 0
    try:
        for t in spec["tasks"]:
            ok, msg = run_task(nsl_bin, t, work_dir, env)
            if ok:
                passed += 1
            results.append({"id": t["id"], "passed": ok, "detail": msg})
            print(f"[gate3] {t['id']:28s} {'PASS' if ok else 'FAIL'}  ({msg})")
    finally:
        # Clean generated temp artifacts in blind_tasks/
        for artifact in ("task03_model.nslm", "task10_weights.safetensors"):
            p = VERIF_DIR / "blind_tasks" / artifact
            if p.exists():
                p.unlink()
        shutil.rmtree(work_dir, ignore_errors=True)

    total = len(spec["tasks"])
    print(f"[gate3] {passed}/{total} passed")
    report_path = VERIF_DIR / "gate3_report.json"
    report_path.write_text(json.dumps({"passed": passed, "total": total, "results": results}, indent=2) + "\n")
    return 0 if passed >= spec["pass_criteria"]["min_pass_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
