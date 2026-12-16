"""Tests for the residual k-means (RK-Means) semantic ID tokenizer."""

from __future__ import annotations

import math
import unittest
from collections import Counter

from sid_doctor.data import Dataset, generate_synthetic_embeddings
from sid_doctor.tokenizer import RKMeansTokenizer


class TestRKMeansTokenizer(unittest.TestCase):
    def test_full_codes_always_unique_even_for_identical_vectors(self) -> None:
        ds = Dataset(
            item_ids=[f"doc_{i}" for i in range(10)],
            vectors=[[1.0, 2.0, 3.0] for _ in range(10)],
            source="test",
        )
        tok = RKMeansTokenizer(levels=3, codebook_size=4, max_iter=10, seed=7)
        res = tok.fit_transform(ds)

        # All base codes collide on identical inputs, but collision suffixes guarantee uniqueness.
        self.assertEqual(len(set(res.base_codes)), 1)
        self.assertEqual(len(set(res.full_codes)), 10)
        suffixes = [code[-1] for code in res.full_codes]
        self.assertEqual(suffixes, list(range(10)))

    def test_determinism_across_runs(self) -> None:
        ds = generate_synthetic_embeddings(n_items=80, dim=10, n_clusters=5, seed=99)
        r1 = RKMeansTokenizer(levels=3, codebook_size=8, max_iter=15, seed=42).fit_transform(ds)
        r2 = RKMeansTokenizer(levels=3, codebook_size=8, max_iter=15, seed=42).fit_transform(ds)

        self.assertEqual(r1.base_codes, r2.base_codes)
        self.assertEqual(r1.full_codes, r2.full_codes)
        self.assertEqual(r1.level_mse, r2.level_mse)
        self.assertEqual(r1.codebooks, r2.codebooks)

    def test_reconstruction_mse_decreases_across_levels(self) -> None:
        ds = generate_synthetic_embeddings(n_items=120, dim=12, n_clusters=6, seed=11)
        res = RKMeansTokenizer(levels=4, codebook_size=8, max_iter=20, seed=11).fit_transform(ds)

        self.assertGreaterEqual(res.initial_mse, res.level_mse[0])
        for i in range(len(res.level_mse) - 1):
            self.assertGreaterEqual(res.level_mse[i] + 1e-9, res.level_mse[i + 1])

    def test_dead_codes_when_codebook_exceeds_distinct_points(self) -> None:
        ds = Dataset(
            item_ids=["a", "b", "c", "d"],
            vectors=[[0.0, 0.0], [0.0, 0.0], [10.0, 10.0], [10.0, 10.0]],
            source="test",
        )
        res = RKMeansTokenizer(levels=2, codebook_size=5, max_iter=10, seed=3).fit_transform(ds)
        used_l0 = {code[0] for code in res.base_codes}
        self.assertLessEqual(len(used_l0), 2)
        self.assertEqual(len(set(res.full_codes)), 4)

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            RKMeansTokenizer(levels=0)
        with self.assertRaises(ValueError):
            RKMeansTokenizer(codebook_size=1)
        with self.assertRaises(ValueError):
            RKMeansTokenizer(max_iter=0)

    def test_default_path_unchanged(self) -> None:
        ds = generate_synthetic_embeddings(n_items=60, dim=8, n_clusters=4, skew=1.2, seed=17)
        tok_default = RKMeansTokenizer(levels=3, codebook_size=6, max_iter=15, seed=42)
        tok_explicit = RKMeansTokenizer(
            levels=3, codebook_size=6, max_iter=15, seed=42, balanced=False
        )
        self.assertFalse(tok_default.balanced)
        r_def = tok_default.fit_transform(ds)
        r_exp = tok_explicit.fit_transform(ds)
        self.assertFalse(r_def.balanced)
        self.assertFalse(r_exp.balanced)
        self.assertEqual(r_def.base_codes, r_exp.base_codes)
        self.assertEqual(r_def.full_codes, r_exp.full_codes)
        self.assertEqual(r_def.level_mse, r_exp.level_mse)
        self.assertEqual(r_def.codebooks, r_exp.codebooks)

    def test_balanced_capacity_bound_per_level_and_every_item_assigned(self) -> None:
        cases = [
            (30, 5, 3),  # n divisible by k (cap = 6)
            (25, 4, 3),  # n not divisible by k (cap = 7)
            (10, 3, 2),  # small n not divisible by k (cap = 4)
        ]
        for n_items, k, levels in cases:
            with self.subTest(n_items=n_items, k=k, levels=levels):
                ds = generate_synthetic_embeddings(
                    n_items=n_items, dim=6, n_clusters=3, skew=1.5, seed=21
                )
                res = RKMeansTokenizer(
                    levels=levels, codebook_size=k, max_iter=15, seed=42, balanced=True
                ).fit_transform(ds)

                cap = math.ceil(n_items / k)
                self.assertTrue(res.balanced)
                self.assertEqual(len(res.base_codes), n_items)
                self.assertEqual(len(res.full_codes), n_items)
                self.assertEqual(len(set(res.full_codes)), n_items)

                for lvl in range(levels):
                    tokens = [code[lvl] for code in res.base_codes]
                    self.assertTrue(all(0 <= tok < k for tok in tokens))
                    counts = Counter(tokens)
                    self.assertEqual(sum(counts.values()), n_items)
                    self.assertLessEqual(max(counts.values()), cap)

    def test_balanced_k_ge_n_edge(self) -> None:
        for n_items, k in [(5, 5), (4, 7)]:
            with self.subTest(n_items=n_items, k=k):
                # Identical vectors stress deterministic tie-breaking when k >= n.
                ds = Dataset(
                    item_ids=[f"item_{i}" for i in range(n_items)],
                    vectors=[[1.0, -2.0, 0.5] for _ in range(n_items)],
                    source="test",
                )
                res = RKMeansTokenizer(
                    levels=2, codebook_size=k, max_iter=10, seed=7, balanced=True
                ).fit_transform(ds)

                self.assertEqual(len(res.base_codes), n_items)
                for lvl in range(2):
                    counts = Counter(code[lvl] for code in res.base_codes)
                    self.assertEqual(sum(counts.values()), n_items)
                    self.assertLessEqual(max(counts.values()), 1)
                    self.assertEqual(len(counts), n_items)

    def test_balanced_determinism_across_runs(self) -> None:
        ds = generate_synthetic_embeddings(n_items=45, dim=8, n_clusters=4, skew=1.2, seed=33)
        r1 = RKMeansTokenizer(
            levels=3, codebook_size=7, max_iter=15, seed=42, balanced=True
        ).fit_transform(ds)
        r2 = RKMeansTokenizer(
            levels=3, codebook_size=7, max_iter=15, seed=42, balanced=True
        ).fit_transform(ds)

        self.assertEqual(r1.base_codes, r2.base_codes)
        self.assertEqual(r1.full_codes, r2.full_codes)
        self.assertEqual(r1.level_mse, r2.level_mse)
        self.assertEqual(r1.codebooks, r2.codebooks)

    def test_balanced_differs_from_unbalanced_on_skewed_clusters(self) -> None:
        # 20 items tightly clustered near origin, 4 items far away; k=4 -> cap=6.
        vectors = [[0.01 * i, -0.01 * i] for i in range(20)] + [
            [100.0, 100.0],
            [100.1, 100.0],
            [100.0, 100.1],
            [100.1, 100.1],
        ]
        ds = Dataset(
            item_ids=[f"x_{i}" for i in range(len(vectors))],
            vectors=vectors,
            source="skewed",
        )
        r_unbal = RKMeansTokenizer(
            levels=2, codebook_size=4, max_iter=15, seed=42, balanced=False
        ).fit_transform(ds)
        r_bal = RKMeansTokenizer(
            levels=2, codebook_size=4, max_iter=15, seed=42, balanced=True
        ).fit_transform(ds)

        unbal_l0_max = max(Counter(code[0] for code in r_unbal.base_codes).values())
        bal_l0_max = max(Counter(code[0] for code in r_bal.base_codes).values())
        self.assertGreater(unbal_l0_max, 6)
        self.assertLessEqual(bal_l0_max, 6)
        self.assertNotEqual(r_unbal.base_codes, r_bal.base_codes)


if __name__ == "__main__":
    unittest.main()
