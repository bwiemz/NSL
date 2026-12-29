#!/usr/bin/env python3
"""Sandboxed compiler-in-the-loop reward runner for NSL-Coder-RL.

Evaluates candidate NSL completions against the real `nsl` compiler (`nsl check`
and `nsl run`) inside an isolated temporary directory with strict timeout and
minimal environment.

Anti-reward-hacking ladder (fixes the historical reward.nsl bug where trivial
compiling programs scored 0.85 without solving the task):
    0.00  empty output or syntax/parse error
    0.10  parses cleanly, fails type/shape checking
    0.25  passes `nsl check` on candidate + test harness (strict < 0.30 cap)
    0.30  executes without crashing, fails test assertions or times out
    1.00  passes `nsl check` AND passes every runtime assertion in `test_harness`
          (verified by a randomized per-run pass sentinel printed only after all
          assertions succeed — candidates cannot hardcode or forge the sentinel)

Usage:
    python3 models/coder-rl/reward_runner.py --check-references --nsl target/debug/nsl
    python3 models/coder-rl/reward_runner.py --task-id t1_add_ints --code-file cand.nsl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = Path(__file__).resolve().parent / "tasks.json"
DEFAULT_STDLIB = REPO_ROOT / "stdlib"

REWARD_EMPTY_OR_SYNTAX = 0.0
REWARD_TYPE_ERROR = 0.10
REWARD_CHECK_PASS = 0.25
REWARD_RUNTIME_FAIL = 0.30
REWARD_TESTS_PASS = 1.00


@dataclass(frozen=True)
class RewardResult:
    task_id: str
    reward: float
    stage: str
    passed: bool
    check_ok: bool
    run_ok: bool
    stderr: str = ""


def load_tasks(path: Path = DEFAULT_TASKS) -> list[dict]:
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path}: expected non-empty JSON task list")
    return tasks


def find_nsl_binary(explicit: str | Path | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p.resolve()
        raise FileNotFoundError(f"nsl binary not found at {p}")
    for candidate in (
        REPO_ROOT / "target/release/nsl",
        REPO_ROOT / "target/debug/nsl",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "no built `nsl` binary under target/{release,debug}/nsl; pass --nsl PATH"
    )


def strip_code_fences(text: str) -> str:
    """Extract NSL source from markdown fences or <|code_start|>/<|code_end|> tags."""
    s = text.strip()
    if "<|code_start|>" in s:
        s = s.split("<|code_start|>", 1)[1]
    if "<|code_end|>" in s:
        s = s.split("<|code_end|>", 1)[0]
    if "<|endoftext|>" in s:
        s = s.split("<|endoftext|>", 1)[0]
    if "<|im_end|>" in s:
        s = s.split("<|im_end|>", 1)[0]
    s = s.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _sandbox_env(stdlib: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "NSL_STDLIB_PATH": str(stdlib.resolve()),
    }
    for key in ("HOME", "TMPDIR", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _looks_like_syntax_error(stderr: str) -> bool:
    low = stderr.lower()
    return any(
        needle in low
        for needle in (
            "parse error",
            "syntax error",
            "unexpected token",
            "expected ",
            "unterminated",
            "invalid indentation",
        )
    )


def score_candidate(
    task: dict,
    candidate_code: str,
    nsl_bin: Path,
    stdlib: Path = DEFAULT_STDLIB,
    timeout_s: float = 15.0,
) -> RewardResult:
    """Compile and execute `candidate_code` against `task['test_harness']`."""
    task_id = task["id"]
    cleaned = strip_code_fences(candidate_code)
    if not cleaned:
        return RewardResult(task_id, REWARD_EMPTY_OR_SYNTAX, "empty", False, False, False)

    # Randomized per-run pass sentinel so a candidate cannot forge completion
    # by printing a hardcoded string before failing or skipping assertions.
    sentinel = f"__NSL_RL_PASS_{secrets.token_hex(8)}__"
    program = (
        f"{cleaned}\n\n"
        f"# --- Verification Harness ({task_id}) ---\n"
        f"{task['test_harness'].rstrip()}\n"
        f'print("{sentinel}")\n'
    )
    env = _sandbox_env(stdlib)

    with tempfile.TemporaryDirectory(prefix="nsl_rl_eval_") as tmp:
        prog_path = Path(tmp) / "candidate.nsl"
        prog_path.write_text(program, encoding="utf-8")

        # Stage 1: static type & shape check (`nsl check`)
        try:
            chk = subprocess.run(
                [str(nsl_bin), "check", str(prog_path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return RewardResult(task_id, REWARD_EMPTY_OR_SYNTAX, "check_timeout", False, False, False)

        if chk.returncode != 0:
            err = (chk.stderr or chk.stdout).strip()
            if _looks_like_syntax_error(err):
                return RewardResult(task_id, REWARD_EMPTY_OR_SYNTAX, "syntax_error", False, False, False, err[:500])
            return RewardResult(task_id, REWARD_TYPE_ERROR, "type_or_shape_error", False, False, False, err[:500])

        # Stage 2: compile & execute (`nsl run`)
        try:
            run = subprocess.run(
                [str(nsl_bin), "run", str(prog_path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return RewardResult(task_id, REWARD_CHECK_PASS, "run_timeout", False, True, False)

        if run.returncode != 0:
            err = (run.stderr or run.stdout).strip()
            # Compile/codegen failure vs runtime assertion failure:
            stage = "assertion_or_runtime_fail" if "assertion" in err.lower() or "assert" in err.lower() else "build_or_runtime_fail"
            reward = REWARD_RUNTIME_FAIL if stage == "assertion_or_runtime_fail" else REWARD_CHECK_PASS
            return RewardResult(task_id, reward, stage, False, True, False, err[:500])

        if sentinel in run.stdout:
            return RewardResult(task_id, REWARD_TESTS_PASS, "tests_passed", True, True, True)

        return RewardResult(task_id, REWARD_RUNTIME_FAIL, "missing_sentinel", False, True, True)


def group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """GRPO group-relative advantage normalization: (r_i - mean) / (std + eps).

    Returns all zeros when every completion in the group received the same
    reward so degenerate groups contribute zero gradient.
    """
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in rewards]
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--nsl", type=Path, default=None)
    ap.add_argument("--stdlib", type=Path, default=DEFAULT_STDLIB)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--check-references", action="store_true", help="verify all reference solutions pass")
    ap.add_argument("--task-id", type=str, default=None)
    ap.add_argument("--code-file", type=Path, default=None)
    args = ap.parse_args()

    nsl_bin = find_nsl_binary(args.nsl)
    tasks = load_tasks(args.tasks)

    if args.check_references:
        passed = 0
        failed = []
        for task in tasks:
            res = score_candidate(task, task["reference_solution"], nsl_bin, args.stdlib, args.timeout)
            if res.passed and res.reward == REWARD_TESTS_PASS:
                passed += 1
            else:
                failed.append(res)
                print(f"FAIL {res.task_id}: stage={res.stage} reward={res.reward} err={res.stderr}", file=sys.stderr)
        print(f"Verified {passed}/{len(tasks)} reference solutions via {nsl_bin}")
        return 0 if not failed else 1

    if args.task_id and args.code_file:
        by_id = {t["id"]: t for t in tasks}
        if args.task_id not in by_id:
            print(f"Unknown task id: {args.task_id}", file=sys.stderr)
            return 2
        res = score_candidate(
            by_id[args.task_id],
            args.code_file.read_text(encoding="utf-8"),
            nsl_bin,
            args.stdlib,
            args.timeout,
        )
        print(json.dumps(res.__dict__, indent=2))
        return 0 if res.passed else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
