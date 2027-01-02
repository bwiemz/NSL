#!/usr/bin/env python3
"""Unit tests for numerical comparison NaN/Inf rejection across refcheck, gate5, and matrix_bench.

    VENV/bin/python tools/refcheck/test_refcheck.py

Tests that require `torch` (via `tools/refcheck/ref.py`) fail clearly if run
outside a PyTorch environment, matching `tools/perfcheck/test_perfcheck.py`.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "verification"))
sys.path.insert(0, str(REPO / "models" / "benchmarks"))


def import_refcheck() -> tuple[Any, Any, Any]:
    try:
        import grad_check  # pyright: ignore[reportMissingImports]
        import optimizer_check  # pyright: ignore[reportMissingImports]
        import ref  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise AssertionError(
            f"tools/refcheck modules did not import ({e}); run these tests with the "
            "interpreter of the venv that holds torch"
        ) from e
    return ref, grad_check, optimizer_check


class RefcheckNanRejection(unittest.TestCase):
    def test_spread_of_rejects_nan_in_any_position(self) -> None:
        ref, _, _ = import_refcheck()
        # Python's built-in `max([1e-4, nan])` returns `1e-4`; Spread.of must not.
        for errors in (
            {"a": float("nan"), "b": 1e-4},
            {"a": 1e-4, "b": float("nan")},
            {"a": 1e-4, "b": 2e-4, "c": float("nan")},
            {"a": float("nan")},
            {},
        ):
            sp = ref.Spread.of(errors)
            self.assertTrue(math.isnan(sp.median), f"median not nan for {errors}: {sp}")
            self.assertTrue(math.isnan(sp.worst), f"worst not nan for {errors}: {sp}")
            self.assertFalse(sp.worst <= 5e-3, f"nan spread passed tolerance: {errors}")

        # +inf must never pass a finite tolerance either.
        sp_inf = ref.Spread.of({"a": 1e-4, "b": float("inf")})
        self.assertTrue(math.isinf(sp_inf.worst))
        self.assertFalse(sp_inf.worst <= 5e-3)

        # Finite values preserve exact median and max.
        sp_ok = ref.Spread.of({"a": 1e-4, "b": 3e-4, "c": 2e-4})
        self.assertAlmostEqual(sp_ok.median, 2e-4)
        self.assertAlmostEqual(sp_ok.worst, 3e-4)

    def test_relative_errors_marks_non_finite_inputs_as_nan(self) -> None:
        ref, _, _ = import_refcheck()
        r = {"w": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
        g_nan = {"w": np.array([1.0, 2.0]), "b": np.array([3.0, np.nan])}
        errs_nan = ref.relative_errors(g_nan, r)
        self.assertEqual(errs_nan["w"], 0.0)
        self.assertTrue(math.isnan(errs_nan["b"]))
        self.assertTrue(math.isnan(ref.Spread.of(errs_nan).worst))

        # Both sides +inf must still produce NaN, not cancel or hide.
        r_inf = {"w": np.array([1.0, np.inf])}
        g_inf = {"w": np.array([1.0, np.inf])}
        errs_inf = ref.relative_errors(g_inf, r_inf)
        self.assertTrue(math.isnan(errs_inf["w"]))

    def test_bf16_criterion_rejects_nan_and_inf_on_either_side(self) -> None:
        ref, _, _ = import_refcheck()
        S = ref.Spread
        # Passing finite case
        ok, _ = ref.bf16_criterion([S(1e-3, 5e-3), S(2e-3, 6e-3)], [S(2e-3, 7e-3), S(1e-3, 6e-3)])
        self.assertTrue(ok)
        # NaN in NSL (median or worst)
        for bad_nsl in (
            [S(1e-3, 5e-3), S(float("nan"), 1e-3)],
            [S(1e-3, 5e-3), S(1e-3, float("nan"))],
            [S(1e-3, float("inf")), S(1e-3, 5e-3)],
        ):
            ok, _ = ref.bf16_criterion(bad_nsl, [S(2e-3, 7e-3), S(2e-3, 7e-3)])
            self.assertFalse(ok, f"bf16_criterion accepted {bad_nsl}")
        # NaN or +inf in autocast reference (batch 0 or batch 1)
        for bad_ac in (
            [S(2e-3, 7e-3), S(float("nan"), 7e-3)],
            [S(2e-3, 7e-3), S(2e-3, float("nan"))],
            [S(2e-3, float("inf")), S(2e-3, 7e-3)],
        ):
            ok, _ = ref.bf16_criterion([S(1e-3, 5e-3), S(1e-3, 5e-3)], bad_ac)
            self.assertFalse(ok, f"bf16_criterion accepted non-finite autocast {bad_ac}")
        # Empty / mismatched batch counts
        self.assertFalse(ref.bf16_criterion([], [])[0])
        self.assertFalse(ref.bf16_criterion([S(1e-3, 5e-3)], [S(2e-3, 7e-3), S(2e-3, 7e-3)])[0])

    def test_grad_check_find_moved_non_params_catches_nan_and_inf(self) -> None:
        _, gc, _ = import_refcheck()
        init = {"w": np.array([1.0, 2.0]), "rope": np.array([0.5, 1.0])}
        g_ref = {"w": np.array([0.1, 0.2])}
        # Unchanged non-param passes
        self.assertEqual(
            gc.find_moved_non_params(init, {"w": np.array([0.9, 1.8]), "rope": np.array([0.5, 1.0])}, g_ref),
            [],
        )
        # Non-param corrupted to NaN or Inf must be flagged as moved
        self.assertEqual(
            gc.find_moved_non_params(init, {"w": np.array([0.9, 1.8]), "rope": np.array([0.5, np.nan])}, g_ref),
            ["rope"],
        )
        self.assertEqual(
            gc.find_moved_non_params(init, {"w": np.array([0.9, 1.8]), "rope": np.array([0.5, np.inf])}, g_ref),
            ["rope"],
        )

    def test_optimizer_applied_lr_ok_rejects_nan_and_inf(self) -> None:
        _, _, oc = import_refcheck()
        ok, worst = oc.applied_lr_ok([1e-3, 1.005e-3], [1e-3, 1e-3], 1e-3, residual=1e-4)
        self.assertTrue(ok)
        self.assertAlmostEqual(worst, 0.005)
        # All-NaN previously left `worst = 0.0 < 0.02` -> True!
        for got, want, res in (
            ([float("nan"), float("nan")], [1e-3, 1e-3], 1e-4),
            ([1e-3, float("nan")], [1e-3, 1e-3], 1e-4),
            ([1e-3, float("inf")], [1e-3, 1e-3], 1e-4),
            ([1e-3, 1e-3], [1e-3, 1e-3], float("nan")),
            ([1e-3, 1e-3], [1e-3, 1e-3], float("inf")),
            ([], [], 0.0),
        ):
            ok, worst = oc.applied_lr_ok(got, want, 1e-3, residual=res)
            self.assertFalse(ok, f"applied_lr_ok accepted got={got} res={res}")
            self.assertTrue(math.isnan(worst))


class Gate5AndMatrixBenchNanRejection(unittest.TestCase):
    def test_gate5_compare_against_pt_rejects_nan_and_inf(self) -> None:
        import gate5_pytorch_parity as g5  # pyright: ignore[reportMissingImports]

        base_nsl = {
            "steps": 3,
            "nsl_tok_s": 50_000.0,
            "nsl_driver_peak_mib": 1000,
            "nsl_alloc_peak_bytes": 1_000_000,
            "losses": [10.0, 9.9, 9.8],
        }
        base_pt = {
            "tok_s": 20_000.0,
            "driver_peak_mib": 2000,
            "alloc_peak_bytes": 2_000_000,
        }
        pt_losses = [10.0, 9.9, 9.8]

        ok_res = g5.compare_against_pt(base_nsl, base_pt, pt_losses, "eager", 2.0)
        self.assertTrue(ok_res["loss_parity_ok"])
        self.assertTrue(ok_res["passed"])

        # NaN or Inf after finite step 0 in either NSL or PyTorch losses must fail.
        for nsl_l, pt_l in (
            ([10.0, float("nan"), 9.8], [10.0, 9.9, 9.8]),
            ([float("nan"), 9.9, 9.8], [10.0, 9.9, 9.8]),
            ([10.0, 9.9, float("inf")], [10.0, 9.9, 9.8]),
            ([10.0, 9.9, 9.8], [10.0, float("nan"), 9.8]),
            ([10.0, 9.9, 9.8], [10.0, 9.9, float("-inf")]),
        ):
            run = dict(base_nsl, losses=nsl_l)
            res = g5.compare_against_pt(run, base_pt, pt_l, "eager", 2.0)
            self.assertFalse(res["loss_parity_ok"], f"accepted nsl={nsl_l} pt={pt_l}")
            self.assertFalse(res["passed"], f"passed nsl={nsl_l} pt={pt_l}")
            self.assertTrue(math.isnan(res["max_abs_loss_diff"]))
            self.assertTrue(math.isnan(res["max_rel_loss_diff"]))

        # Truncated reference losses must raise rather than silently compare fewer steps.
        with self.assertRaises(ValueError):
            g5.compare_against_pt(base_nsl, base_pt, [10.0], "eager", 2.0)

    def test_matrix_bench_loss_divergence_rejects_nan_and_inf(self) -> None:
        import matrix_bench as mb  # pyright: ignore[reportMissingImports]

        ok = mb.loss_divergence([10.0, 9.9], [10.0, 9.9])
        assert ok is not None
        self.assertTrue(ok["all_finite"])
        self.assertEqual(ok["max_rel"], 0.0)
        self.assertTrue(ok["bit_identical"])

        for a, b, bad_idx in (
            ([10.0, float("nan")], [10.0, 9.9], 1),
            ([float("nan"), 9.9], [10.0, 9.9], 0),
            ([10.0, 9.9], [10.0, float("inf")], 1),
        ):
            res = mb.loss_divergence(a, b)
            assert res is not None
            self.assertFalse(res["all_finite"], f"accepted {a} vs {b}")
            self.assertFalse(res["bit_identical"])
            self.assertTrue(math.isnan(res["max_rel"]))
            self.assertEqual(res["at_step"], bad_idx)


if __name__ == "__main__":
    unittest.main()
