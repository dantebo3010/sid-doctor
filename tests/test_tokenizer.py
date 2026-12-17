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


def _ref_kmeans_pp_init(
    vectors: list[list[float]], k: int, rng
) -> list[list[float]]:
    from sid_doctor.tokenizer import _sq_dist

    n = len(vectors)
    centroids = [list(vectors[rng.randrange(n)])]
    min_dists = [_sq_dist(v, centroids[0]) for v in vectors]
    for _ in range(1, k):
        total_dist = sum(min_dists)
        if total_dist <= 0.0:
            chosen = list(vectors[rng.randrange(n)])
        else:
            threshold = rng.random() * total_dist
            cumulative = 0.0
            chosen_idx = n - 1
            for idx, d in enumerate(min_dists):
                cumulative += d
                if cumulative >= threshold:
                    chosen_idx = idx
                    break
            chosen = list(vectors[chosen_idx])
        centroids.append(chosen)
        for idx, vec in enumerate(vectors):
            d = _sq_dist(vec, chosen)
            if d < min_dists[idx]:
                min_dists[idx] = d
    return centroids


def _ref_fit_kmeans_level(
    residuals: list[list[float]],
    k: int,
    max_iter: int,
    rng,
    balanced: bool = False,
) -> tuple[list[int], list[list[float]]]:
    from sid_doctor.tokenizer import _sq_dist

    n = len(residuals)
    dim = len(residuals[0])
    centroids = _ref_kmeans_pp_init(residuals, k, rng)
    assignments = [-1] * n
    cap = (n + k - 1) // k

    for _ in range(max_iter):
        if balanced:
            pairs = [
                (_sq_dist(vec, centroids[c_idx]), i, c_idx)
                for i, vec in enumerate(residuals)
                for c_idx in range(k)
            ]
            pairs.sort()
            new_assignments = [-1] * n
            counts_b = [0] * k
            assigned = 0
            for _, i, c_idx in pairs:
                if new_assignments[i] == -1 and counts_b[c_idx] < cap:
                    new_assignments[i] = c_idx
                    counts_b[c_idx] += 1
                    assigned += 1
                    if assigned == n:
                        break
            if new_assignments == assignments:
                break
            assignments = new_assignments
        else:
            changed = False
            for i, vec in enumerate(residuals):
                best_c = 0
                best_d = _sq_dist(vec, centroids[0])
                for c_idx in range(1, k):
                    d = _sq_dist(vec, centroids[c_idx])
                    if d < best_d:
                        best_d = d
                        best_c = c_idx
                if assignments[i] != best_c:
                    assignments[i] = best_c
                    changed = True
            if not changed:
                break

        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for vec, c_idx in zip(residuals, assignments):
            counts[c_idx] += 1
            acc = sums[c_idx]
            for d in range(dim):
                acc[d] += vec[d]
        for c_idx in range(k):
            count = counts[c_idx]
            if count > 0:
                inv = 1.0 / count
                centroids[c_idx] = [val * inv for val in sums[c_idx]]

    return assignments, centroids


class TestTokenizerExactEquivalence(unittest.TestCase):
    """Verify optimized k-means/PQ/balanced paths match naive _sq_dist bit-for-bit."""

    def _run_ref_rkmeans(
        self, ds: Dataset, levels: int, k: int, max_iter: int, seed: int, balanced: bool
    ):
        import random
        from sid_doctor.tokenizer import _append_collision_suffix, _mean_sq_norm

        rng = random.Random(seed)
        residuals = [list(v) for v in ds.vectors]
        dim = ds.dim
        initial_mse = _mean_sq_norm(residuals)
        tokens: list[list[int]] = [[] for _ in range(ds.n_items)]
        codebooks: list[list[list[float]]] = []
        level_mse: list[float] = []
        for _ in range(levels):
            assignments, centroids = _ref_fit_kmeans_level(
                residuals, k, max_iter, rng, balanced=balanced
            )
            codebooks.append(centroids)
            for i, c_idx in enumerate(assignments):
                tokens[i].append(c_idx)
                centroid = centroids[c_idx]
                res = residuals[i]
                for d in range(dim):
                    res[d] -= centroid[d]
            level_mse.append(_mean_sq_norm(residuals))
        base_codes = [tuple(t) for t in tokens]
        full_codes = _append_collision_suffix(base_codes)
        return base_codes, full_codes, codebooks, level_mse, initial_mse

    def test_rkmeans_unbalanced_and_balanced_match_naive_reference(self) -> None:
        cases = [
            ("unbal_dim16", generate_synthetic_embeddings(80, 16, 6, 0.4, 1.2, 42), 3, 8, 20, 42, False),
            ("unbal_dim1", generate_synthetic_embeddings(60, 1, 4, 0.3, 0.0, 7), 2, 6, 15, 7, False),
            ("bal_div", generate_synthetic_embeddings(48, 12, 5, 0.5, 1.4, 11), 3, 6, 15, 11, True),
            ("bal_nondiv", generate_synthetic_embeddings(50, 12, 5, 0.5, 1.0, 19), 3, 7, 15, 19, True),
        ]
        for name, ds, levels, k, max_iter, seed, balanced in cases:
            with self.subTest(case=name):
                res = RKMeansTokenizer(
                    levels=levels, codebook_size=k, max_iter=max_iter, seed=seed, balanced=balanced
                ).fit_transform(ds)
                ref = self._run_ref_rkmeans(ds, levels, k, max_iter, seed, balanced)
                self.assertEqual(res.base_codes, ref[0])
                self.assertEqual(res.full_codes, ref[1])
                self.assertEqual(res.codebooks, ref[2])
                self.assertEqual(res.level_mse, ref[3])
                self.assertEqual(res.initial_mse, ref[4])

    def test_pq_matches_naive_reference(self) -> None:
        import random
        from sid_doctor.tokenizer import (
            ProductQuantizationTokenizer,
            _append_collision_suffix,
            _mean_sq_norm,
            subspace_slices,
        )

        for dim, levels in [(24, 3), (25, 3)]:
            with self.subTest(dim=dim, levels=levels):
                ds = generate_synthetic_embeddings(70, dim, 6, 0.45, 0.5, 29)
                res = ProductQuantizationTokenizer(
                    levels=levels, codebook_size=8, max_iter=20, seed=29
                ).fit_transform(ds)

                rng = random.Random(29)
                residuals = [list(v) for v in ds.vectors]
                initial_mse = _mean_sq_norm(residuals)
                tokens: list[list[int]] = [[] for _ in range(ds.n_items)]
                codebooks: list[list[list[float]]] = []
                level_mse: list[float] = []
                for start, end in subspace_slices(dim, levels):
                    sub_vecs = [v[start:end] for v in ds.vectors]
                    assignments, centroids = _ref_fit_kmeans_level(sub_vecs, 8, 20, rng)
                    codebooks.append(centroids)
                    for i, c_idx in enumerate(assignments):
                        tokens[i].append(c_idx)
                        res_i = residuals[i]
                        for off, val in enumerate(centroids[c_idx]):
                            res_i[start + off] -= val
                    level_mse.append(_mean_sq_norm(residuals))
                base_codes = [tuple(t) for t in tokens]
                full_codes = _append_collision_suffix(base_codes)

                self.assertEqual(res.base_codes, base_codes)
                self.assertEqual(res.full_codes, full_codes)
                self.assertEqual(res.codebooks, codebooks)
                self.assertEqual(res.level_mse, level_mse)
                self.assertEqual(res.initial_mse, initial_mse)

    def test_exact_tie_breaking_and_extreme_scale_fallbacks(self) -> None:
        equidistant = Dataset(
            item_ids=[f"p{i}" for i in range(16)],
            vectors=[
                [float(a), float(b), float(c)]
                for a in (-1, 1)
                for b in (-1, 1)
                for c in (-1, 1)
            ]
            * 2,
            source="ties",
        )
        tiny = Dataset(
            item_ids=[f"t{i}" for i in range(20)],
            vectors=[[(i % 5) * 1e-160, ((i // 5) - 2) * 1e-160] for i in range(20)],
            source="tiny",
        )
        huge = Dataset(
            item_ids=[f"h{i}" for i in range(20)],
            vectors=[[(i % 5) * 1e155, ((i // 5) - 2) * 1e155] for i in range(20)],
            source="huge",
        )
        for name, ds in [("ties", equidistant), ("tiny", tiny), ("huge", huge)]:
            for balanced in (False, True):
                with self.subTest(case=name, balanced=balanced):
                    res = RKMeansTokenizer(
                        levels=2, codebook_size=4, max_iter=10, seed=42, balanced=balanced
                    ).fit_transform(ds)
                    ref = self._run_ref_rkmeans(ds, 2, 4, 10, 42, balanced)
                    self.assertEqual(res.base_codes, ref[0])
                    self.assertEqual(res.full_codes, ref[1])
                    self.assertEqual(res.codebooks, ref[2])
                    self.assertEqual(repr(res.level_mse), repr(ref[3]))
                    self.assertEqual(repr(res.initial_mse), repr(ref[4]))


if __name__ == "__main__":
    unittest.main()
