"""Tests for the uniform-random codebook size planning calculator and `plan` CLI."""

from __future__ import annotations

import io
import itertools
import json
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout

from sid_doctor.calculator import (
    HONESTY_CAVEAT,
    MODEL_ASSUMPTION,
    estimate_codebook,
    plan_codebook,
    recommend_codebook_size,
)
from sid_doctor.cli import main


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestCalculatorMath(unittest.TestCase):
    def test_exact_small_cases_against_brute_force(self) -> None:
        """Enumerate all M^N uniform assignments and compare exact expectations."""
        cases = [
            (2, 1, 2),  # M=2, N=2 -> 4 assignments
            (3, 1, 2),  # M=2, N=3 -> 8 assignments
            (3, 1, 3),  # M=3, N=3 -> 27 assignments
            (4, 2, 2),  # M=4, N=4 -> 256 assignments
            (5, 1, 3),  # M=3, N=5 -> 243 assignments
        ]
        for n_items, levels, k in cases:
            m = k**levels
            total_assignments = m**n_items
            sum_occupied = 0
            sum_colliding = 0
            item0_shares = 0

            for assign in itertools.product(range(m), repeat=n_items):
                occupied = len(set(assign))
                sum_occupied += occupied
                sum_colliding += n_items - occupied
                if assign.count(assign[0]) > 1:
                    item0_shares += 1

            exact_occupied = sum_occupied / total_assignments
            exact_colliding = sum_colliding / total_assignments
            exact_rate = exact_colliding / n_items
            exact_share = item0_shares / total_assignments

            est = estimate_codebook(n_items, levels, k)
            self.assertEqual(est.capacity, m)
            self.assertAlmostEqual(est.items_per_code, n_items / m, places=12)
            self.assertAlmostEqual(est.expected_occupied, exact_occupied, places=12)
            self.assertAlmostEqual(est.expected_colliding_items, exact_colliding, places=12)
            self.assertAlmostEqual(est.expected_collision_rate, exact_rate, places=12)
            self.assertAlmostEqual(est.prob_item_shares_code, exact_share, places=12)
            self.assertAlmostEqual(est.expected_coverage, exact_occupied / m, places=12)
            self.assertAlmostEqual(
                est.expected_unconstrained_invalid_rate, 1.0 - exact_occupied / m, places=12
            )

    def test_edge_case_n_equals_1(self) -> None:
        est = estimate_codebook(n_items=1, levels=3, codebook_size=16)
        self.assertEqual(est.capacity, 4096)
        self.assertAlmostEqual(est.expected_occupied, 1.0, places=12)
        self.assertEqual(est.expected_colliding_items, 0.0)
        self.assertEqual(est.expected_collision_rate, 0.0)
        self.assertEqual(est.prob_item_shares_code, 0.0)
        self.assertAlmostEqual(est.expected_coverage, 1.0 / 4096, places=12)
        self.assertEqual(est.min_item_bits, 0.0)
        self.assertAlmostEqual(est.base_bits, 12.0, places=12)

    def test_edge_case_k_equals_1(self) -> None:
        est = estimate_codebook(n_items=10, levels=4, codebook_size=1)
        self.assertEqual(est.capacity, 1)
        self.assertEqual(est.items_per_code, 10.0)
        self.assertEqual(est.expected_occupied, 1.0)
        self.assertEqual(est.expected_colliding_items, 9.0)
        self.assertAlmostEqual(est.expected_collision_rate, 0.9, places=12)
        self.assertEqual(est.prob_item_shares_code, 1.0)
        self.assertEqual(est.expected_coverage, 1.0)
        self.assertEqual(est.expected_unconstrained_invalid_rate, 0.0)

        est_single = estimate_codebook(n_items=1, levels=3, codebook_size=1)
        self.assertEqual(est_single.expected_colliding_items, 0.0)
        self.assertEqual(est_single.prob_item_shares_code, 0.0)

    def test_large_scale_and_huge_capacity_stability(self) -> None:
        """No overflow, NaN, or catastrophic cancellation at large N or huge K^L."""
        # Large realistic catalog
        est_large = estimate_codebook(n_items=10_000_000, levels=4, codebook_size=512)
        self.assertEqual(est_large.capacity, 512**4)
        self.assertTrue(math.isfinite(est_large.expected_collision_rate))
        self.assertGreater(est_large.expected_collision_rate, 0.0)
        self.assertLess(est_large.expected_collision_rate, 1.0)
        self.assertAlmostEqual(
            est_large.expected_occupied + est_large.expected_colliding_items,
            10_000_000.0,
            places=5,
        )

        # Very sparse regime: N*(N-1)/(2*M) = 1000*999 / (2 * 10^12) = 4.995e-7
        est_sparse = estimate_codebook(n_items=1_000, levels=4, codebook_size=1_000)
        self.assertAlmostEqual(
            est_sparse.expected_colliding_items, 4.995e-7, places=11
        )
        self.assertAlmostEqual(
            est_sparse.expected_collision_rate, 4.995e-10, places=14
        )

        # Capacity exceeding float64 max (~1.8e308): 100^200 = 10^400
        est_huge = estimate_codebook(n_items=1_000, levels=200, codebook_size=100)
        self.assertEqual(est_huge.capacity, 100**200)
        self.assertTrue(math.isfinite(est_huge.expected_collision_rate))
        self.assertEqual(est_huge.expected_collision_rate, 0.0)
        self.assertEqual(est_huge.expected_occupied, 1000.0)
        self.assertEqual(est_huge.prob_item_shares_code, 0.0)

    def test_monotonicity_in_codebook_size(self) -> None:
        ks = [2, 4, 8, 12, 16, 24, 32, 64, 128]
        rates = [estimate_codebook(5_000, 3, k).expected_collision_rate for k in ks]
        for prev, curr in zip(rates, rates[1:]):
            self.assertGreater(prev, curr)

    def test_recommend_meets_target_and_k_minus_1_does_not(self) -> None:
        for n_items, levels, target in [
            (300, 3, 0.05),
            (3_000, 3, 0.05),
            (100_000, 3, 0.05),
            (100_000, 4, 0.01),
            (50, 2, 0.10),
        ]:
            k = recommend_codebook_size(n_items, levels, target, min_k=2, max_k=100_000)
            self.assertIsNotNone(k)
            assert k is not None
            est_k = estimate_codebook(n_items, levels, k)
            self.assertLessEqual(est_k.expected_collision_rate, target)
            if k > 2:
                est_prev = estimate_codebook(n_items, levels, k - 1)
                self.assertGreater(est_prev.expected_collision_rate, target)

    def test_recommend_returns_none_when_out_of_bounds(self) -> None:
        res = recommend_codebook_size(1_000_000, levels=2, max_collision_rate=0.001, max_k=100)
        self.assertIsNone(res)

    def test_plan_codebook_comparison_table(self) -> None:
        plan = plan_codebook(
            n_items=3_000,
            levels=3,
            codebook_size=24,
            target_collision_rate=0.05,
        )
        self.assertEqual(plan.recommended_codebook_size, 31)
        self.assertEqual(plan.requested_codebook_size, 24)
        self.assertIsNotNone(plan.recommended_estimate)
        self.assertIsNotNone(plan.requested_estimate)
        ks = [e.codebook_size for e in plan.comparison]
        self.assertEqual(ks, sorted(set(ks)))
        self.assertIn(24, ks)
        self.assertIn(31, ks)
        self.assertEqual(plan.model_assumption, MODEL_ASSUMPTION)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            estimate_codebook(0, 3, 16)
        with self.assertRaises(ValueError):
            estimate_codebook(100, 0, 16)
        with self.assertRaises(ValueError):
            estimate_codebook(100, 3, 0)
        with self.assertRaises(ValueError):
            recommend_codebook_size(100, 3, 0.0)
        with self.assertRaises(ValueError):
            recommend_codebook_size(100, 3, 1.0)
        with self.assertRaises(ValueError):
            recommend_codebook_size(100, 3, float("nan"))


class TestPlanCLI(unittest.TestCase):
    def test_plan_human_output(self) -> None:
        code, out, err = _run_cli(
            ["plan", "--items", "3000", "--levels", "3", "--codebook-size", "24"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Codebook Size Planner (Uniform-Random Reference)", out)
        self.assertIn("K = 31", out)
        self.assertIn("Requested K = 24", out)
        self.assertIn("Honesty Caveat", out)
        self.assertIn("reference baseline", out.lower())
        self.assertNotIn("lower bound", out.lower())
        self.assertNotIn("floor", out.lower())
        self.assertIn("sid-doctor check", out)

    def test_caveat_frames_model_as_reference_not_lower_bound(self) -> None:
        for text in (MODEL_ASSUMPTION, HONESTY_CAVEAT):
            lower = text.lower()
            self.assertIn("reference", lower)
            self.assertIn("baseline", lower)
            self.assertNotIn("lower bound", lower)
            self.assertNotIn("floor", lower)
        self.assertIn("less", HONESTY_CAVEAT.lower())
        self.assertIn("more", HONESTY_CAVEAT.lower())

    def test_plan_json_output(self) -> None:
        code, out, err = _run_cli(
            [
                "plan",
                "--items",
                "100000",
                "--levels",
                "3",
                "--target-collision-rate",
                "0.05",
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["n_items"], 100000)
        self.assertEqual(data["levels"], 3)
        self.assertEqual(data["recommended_codebook_size"], 99)
        self.assertIn("uniform-random", data["model_assumption"].lower())
        self.assertIn("caveat", data)
        self.assertIsInstance(data["comparison"], list)
        self.assertGreaterEqual(len(data["comparison"]), 3)

    def test_plan_invalid_inputs_return_nonzero(self) -> None:
        bad_invocations = [
            ["plan", "--items", "0"],
            ["plan", "--items", "-10"],
            ["plan", "--items", "100", "--levels", "0"],
            ["plan", "--items", "100", "--codebook-size", "0"],
            ["plan", "--items", "100", "--target-collision-rate", "0"],
            ["plan", "--items", "100", "--target-collision-rate", "1"],
            ["plan", "--items", "100", "--target-collision-rate", "1.5"],
        ]
        for argv in bad_invocations:
            code, _, err = _run_cli(argv)
            self.assertEqual(code, 1, msg=f"Expected exit code 1 for {argv}")
            self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
