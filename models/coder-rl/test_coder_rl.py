#!/usr/bin/env python3
"""Unit and live-compiler integration tests for models/coder-rl/."""

from __future__ import annotations

import struct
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

    def test_all_50_reference_solutions_pass_live_compiler(self) -> None:
        failures = []
        for task in self.tasks:
            res = reward_runner.score_candidate(task, task["reference_solution"], self.nsl_bin)
            if not (res.passed and res.reward == 1.0):
                failures.append(f"{res.task_id}: stage={res.stage} reward={res.reward} err={res.stderr}")
        self.assertEqual(failures, [], "Reference solution failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
