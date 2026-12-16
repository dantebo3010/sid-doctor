"""Tests for diagnostics math on hand-computed cases, health score, and findings."""

from __future__ import annotations

import math
import unittest

from sid_doctor.diagnostics import compute_health_score, diagnose
from sid_doctor.tokenizer import TokenizationResult


class TestDiagnosticsMath(unittest.TestCase):
    def test_hand_computed_small_case(self) -> None:
        # 4 items, levels=2, codebook_size=4 (ID space = 16).
        # Base codes: (0,0), (0,0), (0,1), (1,0) -> 3 unique, 1 collision.
        result = TokenizationResult(
            item_ids=["i0", "i1", "i2", "i3"],
            base_codes=[(0, 0), (0, 0), (0, 1), (1, 0)],
            full_codes=[(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)],
            codebooks=[],
            level_mse=[2.0, 1.0],
            initial_mse=4.0,
            levels=2,
            codebook_size=4,
            source="hand-computed",
        )
        report = diagnose(result, n_samples=200, temperature=0.7, seed=42)

        self.assertEqual(report.unique_base_codes, 3)
        self.assertEqual(report.unique_full_codes, 4)
        self.assertEqual(report.collision_count, 1)
        self.assertAlmostEqual(report.collision_rate, 0.25)
        self.assertAlmostEqual(report.colliding_item_rate, 0.50)
        self.assertEqual(report.max_bucket_size, 2)

        # Level 0 uses {0, 1} out of 4 -> 2 dead; Level 1 uses {0, 1} out of 4 -> 2 dead.
        self.assertEqual(report.dead_codes_per_level, [2, 2])
        self.assertEqual(report.dead_code_rate_per_level, [0.5, 0.5])
        self.assertEqual(report.codebook_utilization_per_level, [0.5, 0.5])
        self.assertAlmostEqual(report.mean_codebook_utilization, 0.5)

        # Level-0 buckets: {0: 3, 1: 1} -> max=3, median=2.0 -> imbalance=1.5
        self.assertAlmostEqual(report.prefix_imbalance, 1.5)
        expected_entropy = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(report.prefix_entropy, expected_entropy, places=9)
        self.assertAlmostEqual(report.prefix_entropy_max, 2.0)

        # Reconstruction MSE & catalog coverage
        self.assertEqual(report.reconstruction_error_per_level, [2.0, 1.0])
        self.assertAlmostEqual(report.final_relative_mse, 0.25)
        self.assertEqual(report.id_space_size, 16)
        self.assertAlmostEqual(report.catalog_coverage, 3.0 / 16.0)

        # Trie-constrained decoding must be strictly 0% invalid.
        self.assertEqual(report.trie_constrained_invalid_rate, 0.0)
        self.assertGreater(report.unconstrained_uniform_invalid_rate, 0.5)

        # Findings mention dead codes and collisions in plain English.
        joined = "\n".join(report.findings)
        self.assertIn("50.0% dead codes", joined)
        self.assertIn("25.0%", joined)

    def test_perfect_catalog_scores_100(self) -> None:
        # All 4 codes of 2^2 space used once, zero MSE, zero imbalance.
        result = TokenizationResult(
            item_ids=["a", "b", "c", "d"],
            base_codes=[(0, 0), (0, 1), (1, 0), (1, 1)],
            full_codes=[(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0)],
            codebooks=[],
            level_mse=[0.5, 0.0],
            initial_mse=1.0,
            levels=2,
            codebook_size=2,
            source="perfect",
        )
        report = diagnose(result, n_samples=100, temperature=1.0, seed=0)

        self.assertEqual(report.collision_rate, 0.0)
        self.assertEqual(report.dead_codes_per_level, [0, 0])
        self.assertAlmostEqual(report.prefix_imbalance, 1.0)
        self.assertAlmostEqual(report.prefix_entropy, 1.0)
        self.assertAlmostEqual(report.catalog_coverage, 1.0)
        self.assertEqual(report.unconstrained_uniform_invalid_rate, 0.0)
        self.assertEqual(report.trie_constrained_invalid_rate, 0.0)
        self.assertEqual(report.health_score, 100.0)
        self.assertEqual(report.health_grade, "A")

    def test_health_score_formula_and_bounds(self) -> None:
        score, grade, breakdown = compute_health_score(
            collision_rate=0.25,          # 0.25 * 60 = 15.0
            mean_dead_code_rate=0.50,     # 0.50 * 35 = 17.5
            prefix_imbalance=3.5,         # (3.5 - 1.5) * 4 = 8.0
            final_relative_mse=0.5,       # 0.5 * 20 = 10.0
            unconstrained_uniform_invalid_rate=0.8,  # 0.8 * 10 = 8.0
        )
        # Total penalty = 58.5 -> score = 41.5 (Grade D)
        self.assertAlmostEqual(score, 41.5)
        self.assertEqual(grade, "D")
        self.assertEqual(breakdown["collision_penalty"], 15.0)
        self.assertEqual(breakdown["dead_codes_penalty"], 17.5)
        self.assertEqual(breakdown["imbalance_penalty"], 8.0)
        self.assertEqual(breakdown["recon_mse_penalty"], 10.0)
        self.assertEqual(breakdown["invalid_id_penalty"], 8.0)

        # Extreme values clamp cleanly to 0.0 (Grade F)
        worst, worst_grade, _ = compute_health_score(1.0, 1.0, 100.0, 10.0, 1.0)
        self.assertEqual(worst, 0.0)
        self.assertEqual(worst_grade, "F")

    def test_diagnose_determinism(self) -> None:
        result = TokenizationResult(
            item_ids=["a", "b", "c"],
            base_codes=[(0, 1), (0, 2), (2, 1)],
            full_codes=[(0, 1, 0), (0, 2, 0), (2, 1, 0)],
            codebooks=[],
            level_mse=[1.0, 0.4],
            initial_mse=2.0,
            levels=2,
            codebook_size=4,
            source="det",
        )
        r1 = diagnose(result, n_samples=150, temperature=0.7, seed=55)
        r2 = diagnose(result, n_samples=150, temperature=0.7, seed=55)
        self.assertEqual(r1.to_dict(), r2.to_dict())


if __name__ == "__main__":
    unittest.main()
