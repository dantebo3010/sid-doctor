"""Tests for the residual k-means (RK-Means) semantic ID tokenizer."""

from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
