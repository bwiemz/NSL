#!/usr/bin/env python3
"""Unit and live-compiler integration tests for models/coder-rl/."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODER_RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODER_RL_DIR))

import grpo_driver
import reward_runner


class TestCoderRLHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = reward_runner.load_tasks()
        cls.nsl_bin = reward_runner.find_nsl_binary()

    def test_task_bank_has_50_well_formed_tasks_across_5_tiers(self) -> None:
        self.assertEqual(len(self.tasks), 50)
        ids = [t["id"] for t in self.tasks]
        self.assertEqual(len(ids), len(set(ids)), "duplicate task ids")
        tiers = {t["tier"] for t in self.tasks}
        self.assertEqual(tiers, {1, 2, 3, 4, 5})
        for t in self.tasks:
            for key in ("id", "tier", "category", "prompt", "reference_solution", "test_harness"):
                self.assertTrue(t.get(key), f"task {t.get('id')} missing {key}")

    def test_strip_code_fences_and_v3_special_tags(self) -> None:
        raw = "<|code_start|>\n```nsl\nfn f(x: int) -> int:\n    return x\n```\n<|code_end|><|endoftext|>"
        self.assertEqual(
            reward_runner.strip_code_fences(raw),
            "fn f(x: int) -> int:\n    return x",
        )

    def test_group_advantages_zero_mean_unit_std_and_tie_handling(self) -> None:
        advs = reward_runner.group_advantages([0.0, 0.25, 0.30, 1.0])
        self.assertAlmostEqual(sum(advs), 0.0, places=5)
        self.assertGreater(advs[3], 1.0)
        self.assertLess(advs[0], 0.0)
        self.assertEqual(reward_runner.group_advantages([0.25, 0.25, 0.25]), [0.0, 0.0, 0.0])

    def test_anti_reward_hacking_ladder_live_compiler(self) -> None:
        task = next(t for t in self.tasks if t["id"] == "t1_add_ints")

        # 1. Empty -> 0.0
        r_empty = reward_runner.score_candidate(task, "", self.nsl_bin)
        self.assertEqual(r_empty.reward, 0.0)
        self.assertFalse(r_empty.passed)

        # 2. Syntax error -> 0.0
        r_syn = reward_runner.score_candidate(task, "fn add_ints(a: int -> ???", self.nsl_bin)
        self.assertEqual(r_syn.reward, 0.0)
        self.assertFalse(r_syn.passed)

        # 3. Compiles cleanly but returns wrong value (reward-hack attempt) -> <= 0.30, NEVER 1.0!
        hack = "fn add_ints(a: int, b: int) -> int:\n    return 0\n"
        r_hack = reward_runner.score_candidate(task, hack, self.nsl_bin)
        self.assertTrue(r_hack.check_ok)
        self.assertFalse(r_hack.passed)
        self.assertLessEqual(r_hack.reward, 0.30)

        # 4. Attempt to forge a sentinel string without passing assertions -> still <= 0.30!
        forge = 'fn add_ints(a: int, b: int) -> int:\n    print("__NSL_RL_PASS_")\n    return 0\n'
        r_forge = reward_runner.score_candidate(task, forge, self.nsl_bin)
        self.assertFalse(r_forge.passed)
        self.assertLessEqual(r_forge.reward, 0.30)

        # 5. Reference solution -> 1.0
        r_ok = reward_runner.score_candidate(task, task["reference_solution"], self.nsl_bin)
        self.assertTrue(r_ok.passed, f"reference failed: {r_ok}")
        self.assertEqual(r_ok.reward, 1.0)

    def test_pack_rollout_tensors_masks_prompt_and_pad_positions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stats = grpo_driver.pack_rollout_tensors(
                out,
                prompt_token_lists=[[10, 20, 30]],
                completion_token_lists=[[40, 50]],
                advantages=[1.5],
                old_logprobs_lists=[[-0.5, -0.25]],
                seq_len=8,
            )
            self.assertEqual(stats["n_rollouts"], 1)
            self.assertEqual(stats["supervised_tokens"], 3)  # 40, 50, EOS
            labels = struct.unpack("<8i", (out / "labels.bin").read_bytes())
            advs = struct.unpack("<8f", (out / "advantages.bin").read_bytes())
            # Positions 0, 1 predict prompt tokens 20, 30 -> ignored (-100, adv=0.0)
            self.assertEqual(labels[0], -100)
            self.assertEqual(labels[1], -100)
            self.assertEqual(advs[0], 0.0)
            self.assertEqual(advs[1], 0.0)
            # Positions 2, 3, 4 predict completion 40, 50, EOS -> supervised
            self.assertEqual(labels[2], 40)
            self.assertEqual(labels[3], 50)
            self.assertEqual(labels[4], grpo_driver.EOS_ID)
            self.assertAlmostEqual(advs[2], 1.5, places=5)
            # Positions 5..7 are padding -> ignored
            self.assertEqual(labels[5:], (-100, -100, -100))

    def test_train_grpo_loads_f32_rollout_buffers_and_runs_source_ad(self) -> None:
        # 1. Verify train_grpo.nsl uses dtype=1 (f32) for f32 rollout buffers,
        #    casts i32->f64 labels to f32, and passes `nsl check`.
        train_grpo = CODER_RL_DIR / "train_grpo.nsl"
        src = train_grpo.read_text(encoding="utf-8")
        self.assertIn('load_mmap("rollouts/advantages.bin", 1)', src)
        self.assertIn('load_mmap("rollouts/old_logprobs.bin", 1)', src)
        self.assertNotIn('load_mmap("rollouts/advantages.bin", 0)', src)
        self.assertNotIn('load_mmap("rollouts/old_logprobs.bin", 0)', src)
        self.assertIn('load_mmap("rollouts/labels.bin", 2).to(f32)', src)

        env = {**os.environ, "NSL_STDLIB_PATH": str(reward_runner.DEFAULT_STDLIB.resolve())}
        chk = subprocess.run(
            [str(self.nsl_bin), "check", str(train_grpo)],
            cwd=CODER_RL_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(chk.returncode, 0, f"nsl check train_grpo.nsl failed:\n{chk.stderr}")

        # 2. Live end-to-end verification: pack real rollout tensors via grpo_driver
        #    and verify load_mmap(..., 1) reads exact shapes & f32 values (no half-size
        #    f64 reinterpretation) and completes a 2-epoch --source-ad GRPO update.
        with tempfile.TemporaryDirectory(prefix="nsl_grpo_repro_") as tmp:
            tmp_dir = Path(tmp)
            rollouts_dir = tmp_dir / "rollouts"
            grpo_driver.pack_rollout_tensors(
                rollouts_dir,
                prompt_token_lists=[[10, 20, 30], [11, 21, 31]],
                completion_token_lists=[[40, 50], [41, 51]],
                advantages=[1.5, -0.75],
                old_logprobs_lists=[[-0.5, -0.25], [-1.25, -0.75]],
                seq_len=8,
            )

            prog = tmp_dir / "grpo_smoke.nsl"
            prog.write_text(
                """\
from nsl.nn.losses import token_log_probs

model TinyGRPO:
    param embed: Tensor = randn([32768, 8]) * full([1], 0.02)
    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let s = input_ids.shape
        let flat = input_ids.reshape([s[0] * s[1]])
        let x = embedding_lookup(self.embed, flat).reshape([s[0], s[1], 8])
        return x @ self.embed.transpose(0, 1)

@no_grad
fn ref_token_log_probs(ref_m: TinyGRPO, input_ids: Tensor, flat_labels: Tensor) -> Tensor:
    let logits = ref_m.forward_train(input_ids, false)
    let ls = logits.shape
    return token_log_probs(logits.reshape([ls[0] * ls[1], ls[2]]), flat_labels)

let policy = TinyGRPO()
let ref_policy = TinyGRPO()

let ids_raw = load_mmap("rollouts/input_ids.bin", 3)
let labels_raw = load_mmap("rollouts/labels.bin", 2).to(f32)
let adv_raw = load_mmap("rollouts/advantages.bin", 1)
let old_lp_raw = load_mmap("rollouts/old_logprobs.bin", 1)

assert_eq(ids_raw.shape[0], 16)
assert_eq(labels_raw.shape[0], 16)
assert_eq(adv_raw.shape[0], 16)
assert_eq(old_lp_raw.shape[0], 16)

let total_elems = ids_raw.shape[0]
let seq_len = 8
let n_rollouts = total_elems // seq_len
let ids_2d = ids_raw.reshape([n_rollouts, seq_len])
let labels_2d = labels_raw.reshape([n_rollouts, seq_len])
let adv_2d = adv_raw.reshape([n_rollouts, seq_len])
let old_lp_2d = old_lp_raw.reshape([n_rollouts, seq_len])

let flat_labels = labels_2d.reshape([total_elems])
let flat_adv = adv_2d.reshape([total_elems])
let flat_old_lp = old_lp_2d.reshape([total_elems])
let valid_mask = clamp(flat_labels + 1.0, 0.0, 1.0)
let num_valid = clamp(sum(valid_mask), 1.0, 1.0e38)

# Verify exact f32 decoding (reading f32 as f64 would corrupt sums and crash reshape).
# Row 0 has 3 supervised positions * 1.5 = 4.5; Row 1 has 3 * -0.75 = -2.25 => sum = 2.25.
assert_close(sum(flat_adv).reshape([1]), full([1], 2.25), 0.0001)
# old_logprobs: (-0.5 - 0.25) + (-1.25 - 0.75) = -2.75.
assert_close(sum(flat_old_lp).reshape([1]), full([1], -2.75), 0.0001)
assert_close(num_valid.reshape([1]), full([1], 6.0), 0.0001)

let ref_lp_flat = ref_token_log_probs(ref_policy, ids_2d, flat_labels)

train(
    model=policy,
    epochs=2,
    grad_accumulation=1,
    schedule_unit="optimizer_step",
    grad_clip=1.0
):
    optimizer: AdamW(lr=0.00005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8, no_decay=["vector"])
    step(batch):
        let logits = policy.forward_train(ids_2d, true)
        let ls = logits.shape
        let cur_lp = token_log_probs(logits.reshape([ls[0] * ls[1], ls[2]]), flat_labels)

        let log_ratio = clamp(cur_lp - flat_old_lp, -20.0, 20.0)
        let ratio = exp(log_ratio)
        let clipped_ratio = clamp(ratio, 0.8, 1.2)
        let surr1 = ratio * flat_adv
        let surr2 = clipped_ratio * flat_adv
        let min_surr = 0.5 * (surr1 + surr2 - abs(surr1 - surr2))
        let pg_loss = neg(sum(min_surr * valid_mask) / num_valid)

        let kl_delta = clamp(ref_lp_flat - cur_lp, -20.0, 20.0)
        let kl_per_tok = exp(kl_delta) - kl_delta - 1.0
        let kl_loss = sum(kl_per_tok * valid_mask) / num_valid

        let loss = pg_loss + 0.04 * kl_loss
    callbacks:
        on_step(step, loss):
            print(step)
            print(loss)

print("GRPO_F32_OK")
""",
                encoding="utf-8",
            )
            run = subprocess.run(
                [str(self.nsl_bin), "run", "--source-ad", str(prog)],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                run.returncode,
                0,
                f"GRPO source-AD smoke failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("GRPO_F32_OK", run.stdout)

    def test_grpo_driver_seed_checkpoints_sft_fallback_and_init_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nsl_grpo_ckpt_seed_") as tmp:
            root = Path(tmp)
            ckpt_dir = root / "checkpoints"

            # 1. Empty dir -> returns (None, None) without creating fake files.
            self.assertEqual(grpo_driver.seed_grpo_checkpoints(ckpt_dir), (None, None))

            # 2. Both sft_final and sft_state present -> sft_final wins for both policy_in & ref_policy.
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "sft_final.nslm").write_bytes(b"SFT_FINAL")
            (ckpt_dir / "sft_state.nslm").write_bytes(b"SFT_STATE")
            pol, ref = grpo_driver.seed_grpo_checkpoints(ckpt_dir)
            self.assertEqual(pol, ckpt_dir / "policy_in.nslm")
            self.assertEqual(ref, ckpt_dir / "ref_policy.nslm")
            self.assertEqual(pol.read_bytes(), b"SFT_FINAL")
            self.assertEqual(ref.read_bytes(), b"SFT_FINAL")

            # 3. Subsequent rounds preserve updated policy_in and existing ref_policy.
            pol.write_bytes(b"RL_ROUND_1")
            pol2, ref2 = grpo_driver.seed_grpo_checkpoints(ckpt_dir)
            self.assertEqual(pol2.read_bytes(), b"RL_ROUND_1")
            self.assertEqual(ref2.read_bytes(), b"SFT_FINAL")

            # 4. When only sft_state exists (no sft_final), both seed from sft_state.
            for name in ("policy_in.nslm", "ref_policy.nslm", "sft_final.nslm"):
                (ckpt_dir / name).unlink()
            pol3, ref3 = grpo_driver.seed_grpo_checkpoints(ckpt_dir)
            self.assertEqual(pol3.read_bytes(), b"SFT_STATE")
            self.assertEqual(ref3.read_bytes(), b"SFT_STATE")

            # 5. When only policy_in exists (no sft_*), ref_policy seeds from policy_in.
            (ckpt_dir / "sft_state.nslm").unlink()
            (ckpt_dir / "ref_policy.nslm").unlink()
            (ckpt_dir / "policy_in.nslm").write_bytes(b"ONLY_POLICY")
            pol4, ref4 = grpo_driver.seed_grpo_checkpoints(ckpt_dir)
            self.assertEqual(pol4.read_bytes(), b"ONLY_POLICY")
            self.assertEqual(ref4.read_bytes(), b"ONLY_POLICY")

            # 6. Explicit --init-checkpoint overrides both policy_in and ref_policy (even if same file).
            custom = root / "custom_init.nslm"
            custom.write_bytes(b"CUSTOM_INIT")
            pol5, ref5 = grpo_driver.seed_grpo_checkpoints(ckpt_dir, init_checkpoint=custom)
            self.assertEqual(pol5.read_bytes(), b"CUSTOM_INIT")
            self.assertEqual(ref5.read_bytes(), b"CUSTOM_INIT")
            pol6, ref6 = grpo_driver.seed_grpo_checkpoints(ckpt_dir, init_checkpoint=pol5)
            self.assertEqual(pol6.read_bytes(), b"CUSTOM_INIT")
            self.assertEqual(ref6.read_bytes(), b"CUSTOM_INIT")

            # 7. Missing explicit --init-checkpoint fails fast both in helper and CLI.
            missing = root / "missing.nslm"
            with self.assertRaises(FileNotFoundError):
                grpo_driver.seed_grpo_checkpoints(ckpt_dir, init_checkpoint=missing)
            cli = subprocess.run(
                [
                    sys.executable,
                    str(CODER_RL_DIR / "grpo_driver.py"),
                    "--nsl",
                    str(self.nsl_bin),
                    "--dry-run",
                    "--init-checkpoint",
                    str(missing),
                ],
                cwd=CODER_RL_DIR,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(cli.returncode, 0)
            self.assertIn("--init-checkpoint not found", cli.stderr)

        # 8. Static check that train_grpo.nsl also carries SFT fallback chains.
        src = (CODER_RL_DIR / "train_grpo.nsl").read_text(encoding="utf-8")
        self.assertIn('file_exists("checkpoints/sft_final.nslm")', src)
        self.assertIn('file_exists("checkpoints/sft_state.nslm")', src)

    def test_all_50_reference_solutions_pass_live_compiler(self) -> None:
        failures = []
        for task in self.tasks:
            res = reward_runner.score_candidate(task, task["reference_solution"], self.nsl_bin)
            if not (res.passed and res.reward == 1.0):
                failures.append(f"{res.task_id}: stage={res.stage} reward={res.reward} err={res.stderr}")
        self.assertEqual(failures, [], "Reference solution failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
