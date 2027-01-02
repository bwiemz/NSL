"""Tests for the corpus tools that can run without the 45 GB local corpus.

    python3 -m unittest discover -s tools/hfcorpus -p 'test_*.py'

Needs numpy. The decontamination test that reads parquet files is skipped
when pyarrow is not installed; everything else runs on synthetic streams and
committed tokenizer/manifest files.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decontaminate
import extract
import make_mix
import manifest
import pretokenize
import train_tokenizer
import verify

EOS = 7


def stream(documents: list[list[int]]) -> np.ndarray:
    """Documents joined into one u16 stream, each followed by EOS."""
    out: list[int] = []
    for doc in documents:
        out.extend(doc)
        out.append(EOS)
    return np.asarray(out, dtype="<u2")


def random_documents(rng: random.Random, count: int, low: int, high: int) -> list[list[int]]:
    # Token ids from 100 up, so no document contains EOS.
    return [
        [rng.randrange(100, 32000) for _ in range(rng.randrange(low, high))]
        for _ in range(count)
    ]


class IterDocuments(unittest.TestCase):
    def test_spans_exclude_the_separator(self) -> None:
        s = np.asarray([1, 2, EOS, 3, EOS, EOS, 4, 5], dtype="<u2")
        self.assertEqual(
            list(verify.iter_documents(s, EOS)),
            [(0, 2), (3, 4), (5, 5), (6, 8)],
        )

    def test_a_chunk_boundary_does_not_split_a_document(self) -> None:
        s = np.asarray([1, 2, 3, EOS, 4, 5, 6, 7 + 1, EOS], dtype="<u2")
        whole = list(verify.iter_documents(s, EOS))
        self.assertEqual(whole, [(0, 3), (4, 8)])
        for chunk in (1, 2, 3, 4, 5):
            self.assertEqual(list(verify.iter_documents(s, EOS, chunk=chunk)), whole)


class TrainValDisjointness(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(0)
        self.train_docs = random_documents(rng, 400, 40, 200)
        self.other_docs = random_documents(rng, 50, 40, 200)

    def test_a_validation_set_copied_from_the_middle_of_train_is_found(self) -> None:
        train = stream(self.train_docs)
        copied = self.train_docs[150:190]
        val = stream(copied)
        n = min(1 << 20, train.size, val.size)
        self.assertFalse(np.array_equal(train[:n], val[:n]))
        self.assertFalse(np.array_equal(train[-n:], val[-n:]))

        val_docs, shared = verify.shared_documents(train, val, EOS)
        self.assertEqual(val_docs, 40)
        self.assertEqual(shared, 40)

    def test_a_partly_leaked_validation_set_reports_the_leaked_count(self) -> None:
        train = stream(self.train_docs)
        val = stream(self.other_docs[:30] + self.train_docs[10:13])
        self.assertEqual(verify.shared_documents(train, val, EOS), (33, 3))

    def test_disjoint_sets_share_nothing(self) -> None:
        train = stream(self.train_docs)
        val = stream(self.other_docs)
        self.assertEqual(verify.shared_documents(train, val, EOS), (50, 0))

    def test_short_documents_are_not_counted(self) -> None:
        short = [[101, 102, 103]]
        train = stream(self.train_docs + short)
        val = stream(short * 5)
        self.assertEqual(verify.shared_documents(train, val, EOS), (0, 0))
        exact = [list(range(200, 200 + verify.MIN_DOC_TOKENS))]
        self.assertEqual(
            verify.shared_documents(stream(self.train_docs + exact), stream(exact), EOS),
            (1, 1),
        )

    def test_a_document_cut_at_the_edge_of_val_is_a_different_document(self) -> None:
        train = stream(self.train_docs)
        first = self.train_docs[20]
        val = stream([first[5:]] + self.train_docs[21:25])
        val_docs, shared = verify.shared_documents(train, val, EOS)
        self.assertEqual(shared, 4)
        self.assertEqual(val_docs, 5 if len(first) - 5 >= verify.MIN_DOC_TOKENS else 4)


class MixPlacement(unittest.TestCase):
    """Base corpus: 2000 documents of 2 tokens, then 2000 of 200 tokens (each
    counting its separator). The first half of the documents holds
    2000 * 2 / (2000 * 2 + 2000 * 200) = 1/101 of the tokens."""

    def setUp(self) -> None:
        lengths = [2] * 2000 + [200] * 2000
        ends = np.cumsum(lengths)
        starts = ends - np.asarray(lengths)
        self.base_docs = np.stack([starts, ends], axis=1)
        self.base_tokens = int(ends[-1])

    def share_in_short_half(self, placement: str) -> float:
        rng = random.Random(1337)
        keys = [
            make_mix.injection_key(rng, self.base_docs, self.base_tokens, placement)
            for _ in range(20000)
        ]
        self.assertTrue(all(0 <= k < len(self.base_docs) for k in keys))
        return sum(k < 2000 for k in keys) / len(keys)

    def test_v3_default_placement_is_token(self) -> None:
        self.assertEqual(make_mix.DEFAULT_PLACEMENT, "token")

    def test_document_placement_follows_the_document_index(self) -> None:
        self.assertAlmostEqual(self.share_in_short_half("document"), 0.5, delta=0.02)

    def test_token_placement_follows_the_token_share(self) -> None:
        self.assertAlmostEqual(self.share_in_short_half("token"), 1 / 101, delta=0.004)

    def test_document_placement_is_one_uniform_draw(self) -> None:
        a, b = random.Random(5), random.Random(5)
        for _ in range(100):
            self.assertEqual(
                make_mix.injection_key(a, self.base_docs, self.base_tokens, "document"),
                b.uniform(0, len(self.base_docs)),
            )

    def test_an_unknown_placement_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            make_mix.injection_key(random.Random(0), self.base_docs, self.base_tokens, "bytes")

    def test_curriculum_presets_base_and_anneal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Without math_train.bin
            base_p, adds, out_p = make_mix.resolve_preset("base", tdir)
            self.assertEqual(base_p, tdir / "web_train.bin")
            self.assertEqual(out_p, tdir / "pretrain_train.bin")
            shares = [float(s.rpartition(":")[2]) for s in adds]
            self.assertAlmostEqual(sum(shares), 0.65, places=6)

            ann_p, ann_adds, ann_out = make_mix.resolve_preset("anneal", tdir)
            self.assertEqual(ann_p, tdir / "stack_train.bin")
            self.assertEqual(ann_out, tdir / "anneal_train.bin")
            self.assertAlmostEqual(
                sum(float(s.rpartition(":")[2]) for s in ann_adds), 0.50, places=6
            )

            # With math_train.bin present
            (tdir / "math_train.bin").write_bytes(b"")
            _, adds_m, _ = make_mix.resolve_preset("base", tdir)
            self.assertTrue(any("math_train.bin:" in s for s in adds_m))
            self.assertAlmostEqual(
                sum(float(s.rpartition(":")[2]) for s in adds_m), 0.65, places=6
            )


LONG_A = "    result = sorted(numbers, key=lambda value: (value % 7, -value))"
LONG_B = "    return [left + right for left, right in zip(first_values, second_values)]"
MID_A = "    total = sum(x * x for x in xs)"
MID_B = "    best = max(scores, default=None)"


class DecontaminationCoverage(unittest.TestCase):
    def lines_of(self, *texts: str) -> set[str]:
        out: set[str] = set()
        for text in texts:
            for raw in text.splitlines():
                norm = decontaminate.normalize(raw)
                if len(norm) >= decontaminate.MIN_LINE_CHARS:
                    out.add(norm)
        return out

    def test_the_fixture_lines_are_on_the_intended_side_of_each_threshold(self) -> None:
        n = decontaminate.normalize
        self.assertGreaterEqual(len(n(LONG_A)), decontaminate.STRONG_LINE_CHARS)
        self.assertGreaterEqual(len(n(LONG_B)), decontaminate.STRONG_LINE_CHARS)
        for mid in (MID_A, MID_B):
            self.assertGreaterEqual(len(n(mid)), decontaminate.MIN_LINE_CHARS)
            self.assertLess(len(n(mid)), decontaminate.STRONG_LINE_CHARS)

    def test_problems_made_of_short_lines_are_counted_as_undetectable(self) -> None:
        short_solution = "    if n < 2:\n        return n\n    return f(n - 1) + f(n - 2)"
        problems = [
            ("bench", "def a(numbers):\n" + LONG_A, LONG_A),
            ("bench", "def b(xs, scores):\n" + MID_A + "\n" + MID_B, MID_A + "\n" + MID_B),
            ("bench", "def c(xs):\n" + MID_A, MID_A),
            ("bench", "def f(n):\n" + short_solution, short_solution),
            ("other", LONG_B + "\n    return 0", "    return 0"),
        ]
        lines = self.lines_of(*(whole for _, whole, _ in problems))
        got = decontaminate.coverage(problems, lines)
        self.assertEqual(
            got,
            {
                "bench": {"problems": 4, "undetectable_problems": 2, "undetectable_solutions": 2},
                "other": {"problems": 1, "undetectable_problems": 0, "undetectable_solutions": 1},
            },
        )

    def test_the_count_agrees_with_what_the_scan_does_to_a_verbatim_copy(self) -> None:
        short_solution = "    if n < 2:\n        return n\n    return f(n - 1) + f(n - 2)"
        lines = self.lines_of("def f(n):\n" + short_solution, LONG_A)
        self.assertFalse(decontaminate.doc_is_contaminated(short_solution, lines)[0])
        self.assertTrue(decontaminate.doc_is_contaminated("x = 1\n" + LONG_A, lines)[0])

    def test_benchmark_problems_reads_the_same_files_as_benchmark_lines(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            he = root / "data/hf/humaneval/openai_humaneval"
            he.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "task_id": ["HumanEval/0", "HumanEval/1"],
                        "prompt": ["def a(numbers):", "def f(n):"],
                        "canonical_solution": [LONG_A, "    return n"],
                        "test": ["assert a([3, 1]) == [1, 3]", "assert f(1) == 1"],
                    }
                ),
                he / "test-00000-of-00001.parquet",
            )
            full = root / "data/hf/mbpp/full"
            full.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "task_id": [1, 2],
                        "text": ["Write a function to add two lists element by element.", "Add."],
                        "code": [LONG_B, "    return a + b"],
                        "test_list": [["assert add([1], [2]) == [3]"], ["assert add(1, 2) == 3"]],
                    }
                ),
                full / "train-00000-of-00001.parquet",
            )
            sanitized = root / "data/hf/mbpp/sanitized"
            sanitized.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "task_id": [2],
                        "prompt": ["Add."],
                        "code": ["    return a + b"],
                        "test_list": [["assert add(1, 2) == 3"]],
                    }
                ),
                sanitized / "test-00000-of-00001.parquet",
            )

            saved = decontaminate.REPO
            decontaminate.REPO = root
            try:
                counts, lines = decontaminate.benchmark_lines()
                problems = list(decontaminate.benchmark_problems())
            finally:
                decontaminate.REPO = saved

        self.assertEqual(
            [p[0] for p in problems],
            ["humaneval", "humaneval", "mbpp", "mbpp", "mbpp"],
        )
        self.assertEqual(problems[0][2], LONG_A)
        self.assertIn("assert a([3, 1]) == [1, 3]", problems[0][1])
        self.assertEqual(problems[2][2], LONG_B)
        self.assertIn("assert add([1], [2]) == [3]", problems[2][1])
        for line in lines:
            self.assertTrue(
                any(
                    line in {decontaminate.normalize(r) for r in whole.splitlines()}
                    for _, whole, _ in problems
                ),
                line,
            )
        self.assertEqual(sum(counts.values()), len(lines))
        got = decontaminate.coverage(problems, lines)
        self.assertEqual(
            got,
            {
                "humaneval": {
                    "problems": 2,
                    "undetectable_problems": 1,
                    "undetectable_solutions": 1,
                },
                "mbpp": {
                    "problems": 3,
                    "undetectable_problems": 2,
                    "undetectable_solutions": 2,
                },
            },
        )
        json.dumps(got)


class SpecialTokenHygiene(unittest.TestCase):
    def test_v3_special_tokens_spec_is_16_contiguous_tail_ids(self) -> None:
        sp = json.loads(extract.SPECIAL_TOKENS_V3.read_text(encoding="utf-8"))
        surfaces = sp["surfaces"]
        self.assertEqual(len(surfaces), 16)
        self.assertEqual(sp["vocab_size"], 32768)
        for idx, s in enumerate(surfaces):
            self.assertEqual(sp["ids"][s], 32752 + idx)

    def test_sanitize_neutralizes_every_v3_special_including_close_think(self) -> None:
        surfaces = extract.load_special_surfaces(3)
        self.assertEqual(len(surfaces), 16)
        for s in surfaces:
            sample = f"before {s} after\x00tail"
            cleaned = extract.sanitize(sample)
            self.assertNotIn("\x00", cleaned)
            self.assertNotIn(s, cleaned, f"surface {s!r} was not neutralized")
            self.assertIn("before ", cleaned)
            self.assertIn(" aftertail", cleaned)

    def test_render_distill_wraps_think_tags_and_neutralizes_forged_surfaces(self) -> None:
        forged_eos = extract.load_special_surfaces(3)[0]
        messages = [
            {"role": "user", "content": f"explain {forged_eos}"},
            {
                "role": "assistant",
                "reasoning_content": f"check {extract.THINK_END} safety",
                "content": "done",
            },
        ]
        rendered = extract.render_distill(json.dumps(messages), None, use_think_tags=True)
        self.assertIsNotNone(rendered)
        assert rendered is not None
        self.assertNotIn(forged_eos, rendered)
        self.assertIn(extract.THINK_START, rendered)
        self.assertIn(extract.THINK_END, rendered)
        # Only one real closing think tag (the forged one inside reasoning was neutralized).
        self.assertEqual(rendered.count(extract.THINK_END), 1)


class FimTransforms(unittest.TestCase):
    SAMPLE_CODE = (
        "fn add(a: int, b: int) -> int:\n"
        "    let total = a + b\n"
        "    return total\n"
    )

    def test_psm_and_spm_roundtrip_and_determinism(self) -> None:
        rng1 = random.Random(42)
        rng2 = random.Random(42)
        modes: set[str] = set()
        for _ in range(100):
            out1, mode1 = extract.apply_fim(self.SAMPLE_CODE, rng1, fim_rate=1.0, spm_ratio=0.5)
            out2, mode2 = extract.apply_fim(self.SAMPLE_CODE, rng2, fim_rate=1.0, spm_ratio=0.5)
            self.assertEqual(out1, out2)
            self.assertEqual(mode1, mode2)
            self.assertIn(mode1, ("psm", "spm"))
            assert mode1 is not None
            modes.add(mode1)
            reconstructed, _ = extract.invert_fim(out1)
            self.assertEqual(reconstructed, self.SAMPLE_CODE)
            self.assertTrue(out1.startswith(extract.FIM_PREFIX))
            self.assertIn(extract.FIM_SUFFIX, out1)
            self.assertIn(extract.FIM_MIDDLE, out1)
        self.assertEqual(modes, {"psm", "spm"})

    def test_repo_level_fim_preserves_headers_and_roundtrips(self) -> None:
        repo_doc = (
            f"{extract.REPO_NAME}nsl/demo\n"
            f"{extract.FILE_SEP}src/a.nsl\n"
            "fn alpha(x: int) -> int:\n    return x + 1\n"
            f"{extract.FILE_SEP}src/b.nsl\n"
            "fn beta(y: int) -> int:\n    return alpha(y) * 2\n"
        )
        rng = random.Random(1337)
        for _ in range(80):
            fim_doc, mode = extract.apply_fim(repo_doc, rng, fim_rate=1.0, spm_ratio=0.5)
            self.assertIn(mode, ("psm", "spm"))
            # Headers must never be sliced across FIM markers.
            self.assertEqual(fim_doc.count(extract.REPO_NAME), 1)
            self.assertEqual(fim_doc.count(extract.FILE_SEP), 2)
            reconstructed, _ = extract.invert_fim(fim_doc)
            self.assertEqual(reconstructed, repo_doc)

    def test_fim_rate_zero_and_short_docs_unchanged(self) -> None:
        rng = random.Random(0)
        out, mode = extract.apply_fim(self.SAMPLE_CODE, rng, fim_rate=0.0)
        self.assertEqual(out, self.SAMPLE_CODE)
        self.assertIsNone(mode)
        short = "x = 1\n"
        out_s, mode_s = extract.apply_fim(short, rng, fim_rate=1.0)
        self.assertEqual(out_s, short)
        self.assertIsNone(mode_s)


class DecontaminationPolicyAndShardWriter(unittest.TestCase):
    def test_default_drop_contaminated_enabled_for_stack_and_distill(self) -> None:
        self.assertTrue(extract.default_drop_contaminated("stack", "train"))
        self.assertTrue(extract.default_drop_contaminated("stack", "val"))
        self.assertTrue(extract.default_drop_contaminated("distill", "train"))
        self.assertTrue(extract.default_drop_contaminated("distill", "val"))
        self.assertFalse(extract.default_drop_contaminated("fineweb", "train"))
        self.assertEqual(extract.default_fim_rate("stack", "train"), 0.5)
        self.assertEqual(extract.default_fim_rate("stack", "val"), 0.0)
        self.assertEqual(extract.default_fim_rate("fineweb", "train"), 0.0)
        self.assertEqual(extract.default_fim_rate("distill", "train"), 0.0)

    def test_shard_writer_drops_contaminated_before_fim(self) -> None:
        bench_lines = {decontaminate.normalize(LONG_A)}
        clean_doc = "fn clean(x: int) -> int:\n    return x * 2 + 1\n"
        dirty_doc = "def leaked(numbers):\n" + LONG_A + "\n    return result\n"
        with tempfile.TemporaryDirectory() as tmp:
            w = extract.ShardWriter(
                Path(tmp),
                "stack",
                target_bytes=1_000_000,
                contamination_lines=bench_lines,
                fim_rate=1.0,
                fim_spm_ratio=0.5,
                fim_seed=99,
            )
            w.add(dirty_doc)
            w.add(clean_doc)
            w.finish()
            self.assertEqual(w.contaminated_dropped, 1)
            self.assertEqual(w.total_docs, 1)
            self.assertEqual(w.fim_psm_docs + w.fim_spm_docs, 1)
            written = (Path(tmp) / "stack-00000.txt").read_text(encoding="utf-8")
            reconstructed, _ = extract.invert_fim(written)
            self.assertEqual(reconstructed, clean_doc)


class SftAssistantLabelMasking(unittest.TestCase):
    def test_masks_system_user_tool_and_supervises_assistant_only(self) -> None:
        # Synthetic vocabulary mapping covering ChatML turns + think + tool_call/result.
        im_start = 32754
        im_end = 32755
        tool_call = 32756
        tool_result = 32757
        think_s = 32764
        think_e = 32765
        eos = 32752
        id_to_text = {
            1: "system",
            2: "user",
            3: "assistant",
            4: "tool",
            5: "\n",
            10: "be helpful",
            11: "solve x",
            12: "thinking",
            13: "call_fn",
            14: "42",
            15: "answer is 42",
            im_start: pretokenize.IM_START_SURFACE,
            im_end: pretokenize.IM_END_SURFACE,
            tool_call: "<|tool_call|>",
            tool_result: pretokenize.TOOL_RESULT_SURFACE,
            think_s: "<|think|>",
            think_e: "</think>",
            eos: pretokenize.EOS_SURFACE,
        }

        # Multi-turn trace: system -> user -> assistant(think+tool_call) -> tool(result) -> assistant(final) -> eos
        seq = [
            im_start, 1, 5, 10, im_end, 5,                                     # system (masked)
            im_start, 2, 5, 11, im_end, 5,                                     # user (masked)
            im_start, 3, 5, think_s, 12, think_e, tool_call, 13, im_end, 5,    # assistant #1 (next-token supervised from '\n' through predicting im_end)
            im_start, 4, 5, tool_result, 14, im_end, 5,                        # tool (masked)
            im_start, 3, 5, 15, im_end, 5,                                     # assistant #2 (next-token supervised from '\n' through predicting im_end)
            eos,                                                                # doc sep (masked)
        ]
        # Pre-shifted by +1: labels[t] == seq[t + 1] at supervised positions, -100 elsewhere.
        expected = [
            -100, -100, -100, -100, -100, -100,
            -100, -100, -100, -100, -100, -100,
            -100, -100, think_s, 12, think_e, tool_call, 13, im_end, -100, -100,
            -100, -100, -100, -100, -100, -100, -100,
            -100, -100, 15, im_end, -100, -100,
            -100,
        ]
        toks = np.asarray(seq, dtype="<u2")
        got = pretokenize.build_sft_labels(
            toks,
            id_to_text,
            im_start_id=im_start,
            im_end_id=im_end,
            tool_result_id=tool_result,
        )
        self.assertEqual(got.dtype, np.dtype("<i4"))
        self.assertEqual(got.tolist(), expected)
        # Verify every supervised position predicts the NEXT token (not copying current token).
        for idx, lbl in enumerate(got.tolist()):
            if lbl != -100:
                self.assertEqual(lbl, seq[idx + 1], f"position {idx} must predict seq[{idx + 1}]")
        self.assertEqual(got[-1], -100)

        ok, _ = verify.verify_sft_labels(toks, got)
        self.assertTrue(ok)

        # Inline tool_result inside an assistant turn must mask tool_result itself
        # (so the token immediately before tool_result gets -100) and all remaining tokens.
        inline_seq = [im_start, 3, 5, 15, tool_result, 14, im_end]
        inline_toks = np.asarray(inline_seq, dtype="<u2")
        inline_got = pretokenize.build_sft_labels(
            inline_toks,
            id_to_text,
            im_start_id=im_start,
            im_end_id=im_end,
            tool_result_id=tool_result,
        )
        self.assertEqual(inline_got.tolist(), [-100, -100, 15, -100, -100, -100, -100])
        ok_inline, _ = verify.verify_sft_labels(inline_toks, inline_got)
        self.assertTrue(ok_inline)

        # Negative verify_sft_labels checks.
        bad_len, _ = verify.verify_sft_labels(toks, got[:-1])
        self.assertFalse(bad_len)
        bad_all_masked, _ = verify.verify_sft_labels(toks, np.full_like(got, -100))
        self.assertFalse(bad_all_masked)
        bad_mismatch = got.copy()
        bad_mismatch[15] = 999
        ok_mis, _ = verify.verify_sft_labels(toks, bad_mismatch)
        self.assertFalse(ok_mis)
        # Unshifted labels (old copy-current-token bug: labels[t] == tokens[t]) must be rejected!
        unshifted = np.asarray(
            [
                -100, -100, -100, -100, -100, -100,
                -100, -100, -100, -100, -100, -100,
                -100, -100, -100, think_s, 12, think_e, tool_call, 13, im_end, -100,
                -100, -100, -100, -100, -100, -100, -100,
                -100, -100, -100, 15, im_end, -100,
                -100,
            ],
            dtype="<i4",
        )
        ok_unshifted, _ = verify.verify_sft_labels(toks, unshifted)
        self.assertFalse(ok_unshifted)
        # Non-masked final position (no next token exists at n - 1) must be rejected!
        bad_last = got.copy()
        bad_last[-1] = eos
        ok_last, _ = verify.verify_sft_labels(toks, bad_last)
        self.assertFalse(ok_last)


class TokenizerV3AndManifest(unittest.TestCase):
    def test_pretokenize_default_tokenizer_points_to_committed_v3(self) -> None:
        self.assertEqual(
            pretokenize.DEFAULT_TOKENIZER,
            pretokenize.REPO / "models/tokenizers/nsl_code_v3_v32768.json",
        )

    def test_hygiene_checker_rejects_defects(self) -> None:
        specials = extract.load_special_surfaces(3)[:2]
        eos_surf, pad_surf = specials[0], specials[1]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            # 1. Compound special merge + multi-digit + oversized token
            bad_tok = {
                "added_tokens": [
                    {"id": 4, "content": eos_surf, "special": True},
                    {"id": 5, "content": pad_surf, "special": True},
                ],
                "model": {
                    "vocab": {
                        "a": 0,
                        "123": 1,
                        "a" * 20: 2,
                        f"{eos_surf}a": 3,
                    },
                    "merges": [],
                },
            }
            p.write_text(json.dumps(bad_tok), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                train_tokenizer.verify_tokenizer_hygiene(
                    p, specials, vocab_size=6, max_token_bytes=16, single_digit=True
                )
            msg = str(ctx.exception)
            self.assertIn("compound special", msg)
            self.assertIn("max_token_bytes=16", msg)
            self.assertIn("multi-digit", msg)

    def test_committed_v3_tokenizer_and_manifests_pass_all_checks(self) -> None:
        v3_tok = train_tokenizer.REPO / "models/tokenizers/nsl_code_v3_v32768.json"
        if not v3_tok.exists():
            self.skipTest("v3 tokenizer not yet generated")
        sp = json.loads(train_tokenizer.SPECIAL_TOKENS_V3.read_text(encoding="utf-8"))
        stats = train_tokenizer.verify_tokenizer_hygiene(
            v3_tok,
            sp["surfaces"],
            vocab_size=32768,
            max_token_bytes=16,
            single_digit=True,
        )
        self.assertEqual(stats["vocab_size"], 32768)
        self.assertEqual(stats["learned_vocab_size"], 32752)
        self.assertEqual(stats["special_token_count"], 16)
        self.assertEqual(stats["special_id_range"], [32752, 32767])
        self.assertLessEqual(stats["max_non_special_token_bytes"], 16)
        self.assertEqual(stats["compound_special_merges"], 0)
        self.assertEqual(stats["multi_digit_tokens"], 0)

        self.assertEqual(manifest.check(hash_bins=False, version=3), 0)
        self.assertEqual(manifest.check(hash_bins=False, version=2), 0)

        # Anti-vacuity: committed v3 manifest is currently `schema-only` (`bins: {}`),
        # so `--hash-bins` and `--require-populated` MUST FAIL instead of silently passing.
        man3 = json.loads(manifest.MANIFEST_V3.read_text(encoding="utf-8"))
        self.assertEqual(man3.get("manifest_status"), "schema-only")
        self.assertEqual(man3.get("bins"), {})
        self.assertNotEqual(manifest.check(hash_bins=True, version=3), 0)
        self.assertNotEqual(
            manifest.check(hash_bins=False, version=3, require_populated=True), 0
        )

    def _make_populated_v3_fixture(self, root: Path) -> tuple[Path, Path, dict]:
        """Build a valid synthetic populated v3 manifest + matching on-disk bins."""
        mix_dir = root / "v3_bins"
        mix_dir.mkdir(parents=True, exist_ok=True)
        man = manifest.build_v3_committed_dict(manifest_status="populated")

        bins: dict[str, dict] = {}
        for idx, bname in enumerate(manifest.BINS_V3):
            payload = np.asarray([100 + idx, 200 + idx, 32752], dtype="<u2").tobytes()
            bp = mix_dir / bname
            bp.write_bytes(payload)
            entry: dict = {
                "sha256": manifest.sha256_file(bp),
                "tokens": 3,
                "max_token_id": 32752,
            }
            if bname == "sft_train.bin":
                lbl_payload = np.asarray([-100, 32752, -100], dtype="<i4").tobytes()
                lp = mix_dir / "sft_train_labels.bin"
                lp.write_bytes(lbl_payload)
                entry["sft_labels"] = {
                    "output": "data/tokens/v3/sft_train_labels.bin",
                    "dtype": "i32",
                    "ignore_index": -100,
                    "tokens": 3,
                    "supervised_tokens": 1,
                    "masked_tokens": 2,
                    "sha256": manifest.sha256_file(lp),
                }
            bins[bname] = entry
        man["bins"] = bins

        for idx, (sname, src) in enumerate(man["sources"].items()):
            if src["repo"].startswith("local:"):
                continue
            src["revision"] = f"{idx:040x}"
            src["files"] = [f"{sname}/part-0000{idx}.parquet"]

        man["decontamination"] = {
            "method": decontaminate.METHOD,
            "drop_contaminated_default_for": ["stack", "distill"],
            "required_clean_splits": list(manifest.REQUIRED_CLEAN_SPLITS_V3),
            "benchmarks": {"humaneval": 1981, "mbpp": 5288},
            "benchmark_line_count": 7269,
            "status": "verified",
            "sets": {
                split: {"documents": 250, "contaminated_documents": 0}
                for split in manifest.REQUIRED_CLEAN_SPLITS_V3
            },
        }
        mpath = root / "CORPUS_MANIFEST_v3.json"
        mpath.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        return mpath, mix_dir, man

    def test_v3_manifest_check_hash_bins_enforces_populated_bins_labels_sources_and_decon(self) -> None:
        v3_tok = train_tokenizer.REPO / "models/tokenizers/nsl_code_v3_v32768.json"
        if not v3_tok.exists():
            self.skipTest("v3 tokenizer not yet generated")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mpath, mix_dir, base_man = self._make_populated_v3_fixture(root)

            # 1. Fully populated valid v3 manifest passes both --hash-bins and --require-populated.
            self.assertEqual(
                manifest.check(
                    hash_bins=True,
                    version=3,
                    manifest_override=mpath,
                    mix_dir_override=mix_dir,
                ),
                0,
            )
            self.assertEqual(
                manifest.check(
                    hash_bins=False,
                    version=3,
                    require_populated=True,
                    manifest_override=mpath,
                    mix_dir_override=mix_dir,
                ),
                0,
            )

            def write_mutated(mutator) -> int:
                m = json.loads(json.dumps(base_man))
                mutator(m)
                p = root / "mutated.json"
                p.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
                return manifest.check(
                    hash_bins=True,
                    version=3,
                    manifest_override=p,
                    mix_dir_override=mix_dir,
                )

            # 2. Empty bins must fail.
            self.assertNotEqual(write_mutated(lambda m: m.update({"bins": {}})), 0)
            # 3. Missing required BINS_V3 entry must fail.
            self.assertNotEqual(
                write_mutated(lambda m: m["bins"].pop("anneal_train.bin")), 0
            )
            # 4. Missing or mismatched sft_labels.sha256 must fail.
            self.assertNotEqual(
                write_mutated(lambda m: m["bins"]["sft_train.bin"].pop("sft_labels")), 0
            )
            self.assertNotEqual(
                write_mutated(
                    lambda m: m["bins"]["sft_train.bin"]["sft_labels"].update(
                        {"sha256": "0" * 64}
                    )
                ),
                0,
            )
            # 5. Missing HF source revision or overlapping stack/stack-val files must fail.
            self.assertNotEqual(
                write_mutated(lambda m: m["sources"]["stack"].pop("revision")), 0
            )
            self.assertNotEqual(
                write_mutated(
                    lambda m: m["sources"]["stack-val"].update(
                        {"files": list(m["sources"]["stack"]["files"])}
                    )
                ),
                0,
            )
            # 6. Contaminated or missing decontamination split must fail.
            self.assertNotEqual(
                write_mutated(
                    lambda m: m["decontamination"]["sets"]["stack-train"].update(
                        {"contaminated_documents": 1}
                    )
                ),
                0,
            )
            self.assertNotEqual(
                write_mutated(
                    lambda m: m["decontamination"]["sets"].pop("val-sft")
                ),
                0,
            )
            # 7. schema-only status must fail under --hash-bins.
            self.assertNotEqual(
                write_mutated(lambda m: m.update({"manifest_status": "schema-only"})),
                0,
            )

    def test_v3_build_preserves_decontamination_policy_fields_and_populated_status(self) -> None:
        v3_tok = train_tokenizer.REPO / "models/tokenizers/nsl_code_v3_v32768.json"
        if not v3_tok.exists():
            self.skipTest("v3 tokenizer not yet generated")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mix_dir = root / "data/tokens/v3"
            mix_dir.mkdir(parents=True)
            out_manifest = root / "CORPUS_MANIFEST_v3.json"
            decon_path = root / "data/text/decontamination.json"
            decon_path.parent.mkdir(parents=True)

            for idx, bname in enumerate(manifest.BINS_V3):
                bp = mix_dir / bname
                bp.write_bytes(np.asarray([100 + idx, 32752], dtype="<u2").tobytes())
                mf: dict = {
                    "sha256": manifest.sha256_file(bp),
                    "tokens": 2,
                    "max_token_id": 32752,
                }
                if bname == "sft_train.bin":
                    lp = mix_dir / "sft_train_labels.bin"
                    lp.write_bytes(np.asarray([32752, -100], dtype="<i4").tobytes())
                    mf["sft_labels"] = {
                        "output": str(lp),
                        "dtype": "i32",
                        "ignore_index": -100,
                        "tokens": 2,
                        "supervised_tokens": 1,
                        "masked_tokens": 1,
                        "sha256": manifest.sha256_file(lp),
                    }
                (mix_dir / f"{Path(bname).stem}.manifest.json").write_text(
                    json.dumps(mf), encoding="utf-8"
                )

            decon_path.write_text(
                json.dumps(
                    {
                        "method": decontaminate.METHOD,
                        "benchmarks": {"humaneval": 1981, "mbpp": 5288},
                        "benchmark_line_count": 7269,
                        "sets": {
                            split: {"documents": 100, "contaminated_documents": 0}
                            for split in manifest.REQUIRED_CLEAN_SPLITS_V3
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Exercise manifest.build(version=3, committed_only=False) end-to-end.
            rc = manifest.build(
                version=3,
                committed_only=False,
                out_path_override=out_manifest,
                mix_dir_override=mix_dir,
                decon_path_override=decon_path,
            )
            self.assertEqual(rc, 0)
            built = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(built["manifest_status"], "populated")
            self.assertEqual(set(built["bins"].keys()), set(manifest.BINS_V3))
            self.assertEqual(
                built["decontamination"]["drop_contaminated_default_for"],
                ["stack", "distill"],
            )
            self.assertEqual(
                built["decontamination"]["required_clean_splits"],
                manifest.REQUIRED_CLEAN_SPLITS_V3,
            )
            self.assertEqual(built["decontamination"]["status"], "verified")

            # Contaminated required split must be refused by build(version=3).
            dirty_decon = json.loads(decon_path.read_text(encoding="utf-8"))
            dirty_decon["sets"]["stack-train"]["contaminated_documents"] = 2
            dirty_path = root / "data/text/decontamination_dirty.json"
            dirty_path.write_text(json.dumps(dirty_decon), encoding="utf-8")
            self.assertNotEqual(
                manifest.build(
                    version=3,
                    committed_only=False,
                    out_path_override=root / "CORPUS_MANIFEST_v3_dirty.json",
                    mix_dir_override=mix_dir,
                    decon_path_override=dirty_path,
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
