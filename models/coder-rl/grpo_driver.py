#!/usr/bin/env python3
"""End-to-end RFT / GRPO driver for NSL-Coder-RL.

Orchestrates compiler-in-the-loop reinforcement learning rounds:
  1. Loads tasks from `tasks.json` and Tokenizer v3 (`nsl_code_v3_v32768.json`).
  2. Collects K candidate completions per task (from an external command/sampler
     or built-in smoke mode) and scores each via `reward_runner.score_candidate`.
  3. Computes GRPO group-normalized advantages via `reward_runner.group_advantages`
     and packs binary rollout buffers (`input_ids.bin` u16, `labels.bin` i32 with
     `-100` on prompt/pad tokens, `advantages.bin` f32, `old_logprobs.bin` f32).
  4. Invokes `nsl run --source-ad train_grpo.nsl` to take one GRPO round and
     promotes `checkpoints/policy_out.nslm -> checkpoints/policy_in.nslm`.

In `--mode rft` (Rejection Sampling Fine-Tuning), only completions with
`reward == 1.0` are packed with uniform advantage `1.0` for supervised updates.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from reward_runner import (
    DEFAULT_STDLIB,
    DEFAULT_TASKS,
    REPO_ROOT,
    RewardResult,
    find_nsl_binary,
    group_advantages,
    load_tasks,
    score_candidate,
)

CODER_RL_DIR = Path(__file__).resolve().parent
TOKENIZER_V3 = REPO_ROOT / "models/tokenizers/nsl_code_v3_v32768.json"
PAD_ID = 32753
EOS_ID = 32752
IGNORE_INDEX = -100


def pack_rollout_tensors(
    out_dir: Path,
    prompt_token_lists: list[list[int]],
    completion_token_lists: list[list[int]],
    advantages: list[float],
    old_logprobs_lists: list[list[float]] | None = None,
    seq_len: int = 256,
) -> dict[str, int]:
    """Pack prompt + completion sequences into flat binary buffers for `train_grpo.nsl`.

    Prompt and padding positions carry `labels = -100` and `advantage = 0.0` so
    policy gradient and KL penalties apply strictly to generated completion tokens.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(prompt_token_lists)
    if not (len(completion_token_lists) == n and len(advantages) == n):
        raise ValueError("prompt, completion, and advantage lists must match in length")

    ids_buf = bytearray()
    labels_buf = bytearray()
    adv_buf = bytearray()
    old_lp_buf = bytearray()
    supervised_tokens = 0

    for i in range(n):
        prompt = prompt_token_lists[i]
        comp = completion_token_lists[i]
        adv = float(advantages[i])
        old_lps = old_logprobs_lists[i] if old_logprobs_lists is not None else [0.0] * len(comp)

        full = (prompt + comp + [EOS_ID])[: seq_len + 1]
        prompt_len = min(len(prompt), seq_len)

        row_ids = [PAD_ID] * seq_len
        row_labels = [IGNORE_INDEX] * seq_len
        row_adv = [0.0] * seq_len
        row_old_lp = [0.0] * seq_len

        for t in range(min(len(full) - 1, seq_len)):
            row_ids[t] = full[t] & 0xFFFF
            target_pos = t + 1
            if target_pos >= prompt_len:
                row_labels[t] = full[target_pos]
                row_adv[t] = adv
                comp_idx = target_pos - prompt_len
                row_old_lp[t] = float(old_lps[comp_idx]) if comp_idx < len(old_lps) else 0.0
                supervised_tokens += 1

        ids_buf.extend(struct.pack(f"<{seq_len}H", *row_ids))
        labels_buf.extend(struct.pack(f"<{seq_len}i", *row_labels))
        adv_buf.extend(struct.pack(f"<{seq_len}f", *row_adv))
        old_lp_buf.extend(struct.pack(f"<{seq_len}f", *row_old_lp))

    (out_dir / "input_ids.bin").write_bytes(ids_buf)
    (out_dir / "labels.bin").write_bytes(labels_buf)
    (out_dir / "advantages.bin").write_bytes(adv_buf)
    (out_dir / "old_logprobs.bin").write_bytes(old_lp_buf)

    return {
        "n_rollouts": n,
        "seq_len": seq_len,
        "supervised_tokens": supervised_tokens,
    }


def simple_byte_fallback_encode(text: str) -> list[int]:
    """Fallback ASCII/UTF-8 encoder when HF `tokenizers` is not installed in Python."""
    return [b for b in text.encode("utf-8")]


def make_encoder(tokenizer_path: Path):
    try:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(tokenizer_path))
        return lambda text: tok.encode(text, add_special_tokens=False).ids
    except ImportError:
        return simple_byte_fallback_encode


def seed_grpo_checkpoints(
    ckpt_dir: Path,
    init_checkpoint: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Ensure `policy_in.nslm` and `ref_policy.nslm` are seeded before GRPO rounds.

    Precedence:
      - If `init_checkpoint` is given, validate it exists (raises FileNotFoundError
        if missing) and copy it into both `policy_in.nslm` and `ref_policy.nslm`.
      - Otherwise, when `policy_in.nslm` or `ref_policy.nslm` is absent, fall back
        deterministically to `sft_final.nslm` -> `sft_state.nslm` (and for
        `ref_policy.nslm`, finally `policy_in.nslm` if already present).
    """
    policy_in = ckpt_dir / "policy_in.nslm"
    ref_policy = ckpt_dir / "ref_policy.nslm"

    if init_checkpoint is not None:
        if not init_checkpoint.is_file():
            raise FileNotFoundError(f"--init-checkpoint not found: {init_checkpoint}")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        src_resolved = init_checkpoint.resolve()
        for dst in (policy_in, ref_policy):
            if not (dst.exists() and dst.resolve() == src_resolved):
                shutil.copy2(init_checkpoint, dst)
        return policy_in, ref_policy

    fallback = next(
        (p for p in (ckpt_dir / "sft_final.nslm", ckpt_dir / "sft_state.nslm") if p.is_file()),
        None,
    )
    if not policy_in.is_file() and fallback is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fallback, policy_in)
    if not ref_policy.is_file():
        ref_src = fallback if fallback is not None else (policy_in if policy_in.is_file() else None)
        if ref_src is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ref_src, ref_policy)

    return (
        policy_in if policy_in.is_file() else None,
        ref_policy if ref_policy.is_file() else None,
    )


def evaluate_group(
    task: dict,
    completions: list[str],
    nsl_bin: Path,
    stdlib: Path,
    timeout_s: float,
) -> tuple[list[RewardResult], list[float]]:
    results = [
        score_candidate(task, comp, nsl_bin, stdlib, timeout_s) for comp in completions
    ]
    advs = group_advantages([r.reward for r in results])
    return results, advs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--nsl", type=Path, default=None)
    ap.add_argument("--stdlib", type=Path, default=DEFAULT_STDLIB)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER_V3)
    ap.add_argument("--rollout-dir", type=Path, default=CODER_RL_DIR / "rollouts")
    ap.add_argument("--mode", choices=["grpo", "rft"], default="grpo")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--candidates-jsonl", type=Path, default=None,
                    help="JSONL of {task_id, completions: [str], old_logprobs?: [[float]]}")
    ap.add_argument("--init-checkpoint", type=Path, default=None,
                    help="Explicit initial .nslm checkpoint to seed policy_in.nslm and ref_policy.nslm")
    ap.add_argument("--dry-run", action="store_true",
                    help="score & pack rollouts without invoking `nsl run train_grpo.nsl`")
    args = ap.parse_args()

    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        print(f"error: --init-checkpoint not found: {args.init_checkpoint}", file=sys.stderr)
        return 1

    if not args.dry_run:
        seeded_policy, seeded_ref = seed_grpo_checkpoints(
            CODER_RL_DIR / "checkpoints", args.init_checkpoint
        )
        print(
            f"[ckpt] policy_in={seeded_policy or 'none (random)'} "
            f"ref_policy={seeded_ref or 'none (random)'}",
            flush=True,
        )

    nsl_bin = find_nsl_binary(args.nsl)
    tasks = load_tasks(args.tasks)
    by_id = {t["id"]: t for t in tasks}
    encode = make_encoder(args.tokenizer)

    if args.candidates_jsonl:
        records = [
            json.loads(line)
            for line in args.candidates_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        # Built-in smoke pair per task: reference solution vs trivial wrong stub
        records = [
            {
                "task_id": t["id"],
                "completions": [t["reference_solution"], "let _noop = 0\n"],
            }
            for t in tasks[:4]
        ]

    for round_idx in range(args.rounds):
        prompts: list[list[int]] = []
        comps: list[list[int]] = []
        advs: list[float] = []
        old_lps: list[list[float]] = []
        n_total = 0
        n_passed = 0
        n_checked = 0

        for rec in records:
            task = by_id[rec["task_id"]]
            completions = rec["completions"]
            rec_lps = rec.get("old_logprobs")
            results, group_advs = evaluate_group(
                task, completions, nsl_bin, args.stdlib, args.timeout
            )
            prompt_ids = encode(task["prompt"] + "\n")
            for idx, (comp, res, adv) in enumerate(zip(completions, results, group_advs)):
                n_total += 1
                n_checked += int(res.check_ok)
                n_passed += int(res.passed)
                if args.mode == "rft":
                    if not res.passed:
                        continue
                    adv = 1.0
                comp_ids = encode(comp)
                prompts.append(prompt_ids)
                comps.append(comp_ids)
                advs.append(adv)
                if rec_lps is not None:
                    old_lps.append(rec_lps[idx])
                else:
                    old_lps.append([0.0] * len(comp_ids))

        stats = pack_rollout_tensors(
            args.rollout_dir,
            prompts,
            comps,
            advs,
            old_lps,
            seq_len=args.seq_len,
        )
        print(
            f"[round {round_idx}] mode={args.mode} pass={n_passed}/{n_total} "
            f"check={n_checked}/{n_total} packed={stats['n_rollouts']} "
            f"supervised_toks={stats['supervised_tokens']}",
            flush=True,
        )

        if not args.dry_run and stats["n_rollouts"] > 0:
            proc = subprocess.run(
                [str(nsl_bin), "run", "--source-ad", "train_grpo.nsl"],
                cwd=CODER_RL_DIR,
                env={**dict(NSL_STDLIB_PATH=str(args.stdlib.resolve())), **dict(__import__("os").environ)},
            )
            if proc.returncode != 0:
                return proc.returncode
            out_ckpt = CODER_RL_DIR / "checkpoints/policy_out.nslm"
            in_ckpt = CODER_RL_DIR / "checkpoints/policy_in.nslm"
            if out_ckpt.exists():
                shutil.copy2(out_ckpt, in_ckpt)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
