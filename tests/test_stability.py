"""Offline unit tests for ARI, PQ, RandomCodeTokenizer, and E1 aggregation."""

from __future__ import annotations

import json
import unittest

from sid_doctor.data import Dataset, generate_synthetic_embeddings
from sid_doctor.stability import (
    adjusted_rand_index,
    evaluate_e1_hypothesis,
    run_e1_experiment,
)
from sid_doctor.tokenizer import (
    ProductQuantizationTokenizer,
    RandomCodeTokenizer,
    subspace_slices,
)


class TestAdjustedRandIndex(unittest.TestCase):
    def test_identical_partitions_equal_one(self) -> None:
        labels = ["a", "a", "b", "b", "c", "c", "c"]
        self.assertAlmostEqual(adjusted_rand_index(labels, labels), 1.0, places=12)

    def test_permutation_invariance(self) -> None:
        labels_a = [0, 0, 1, 1, 2, 2, 2, 3]
        relabel_map = {0: 99, 1: 42, 2: 7, 3: 13}
        labels_b = [relabel_map[x] for x in labels_a]
        self.assertAlmostEqual(adjusted_rand_index(labels_a, labels_b), 1.0, places=12)

        other = [0, 1, 1, 1, 2, 2, 0, 3]
        other_relabeled = [f"c_{x}" for x in other]
        self.assertAlmostEqual(
            adjusted_rand_index(labels_a, other),
            adjusted_rand_index(labels_b, other_relabeled),
            places=12,
        )

    def test_symmetry_and_known_analytical_value(self) -> None:
        # 6 items: A = {0,1,2}, {3,4,5}; B = {0,1}, {2,3}, {4,5}
        # Contingency: [[2,1,0],[0,1,2]] -> sum_comb_c = 1+0+0+0+0+1 = 2
        # sum_comb_a = 3 + 3 = 6; sum_comb_b = 1 + 1 + 1 = 3; total = 15
        # E = 18/15 = 1.2; max = 4.5; ARI = (2 - 1.2) / (4.5 - 1.2) = 0.8 / 3.3 = 8/33
        a = [0, 0, 0, 1, 1, 1]
        b = [0, 0, 1, 1, 2, 2]
        expected = 8.0 / 33.0
        self.assertAlmostEqual(adjusted_rand_index(a, b), expected, places=12)
        self.assertAlmostEqual(adjusted_rand_index(b, a), expected, places=12)

    def test_trivial_edge_cases(self) -> None:
        # Both all-one-cluster -> 1.0
        self.assertAlmostEqual(adjusted_rand_index([0, 0, 0, 0], [5, 5, 5, 5]), 1.0, places=12)
        # Both all-singletons -> 1.0
        self.assertAlmostEqual(adjusted_rand_index([0, 1, 2, 3], [9, 8, 7, 6]), 1.0, places=12)
        # One all-one-cluster vs one all-singletons -> 0.0
        self.assertAlmostEqual(adjusted_rand_index([0, 0, 0, 0], [0, 1, 2, 3]), 0.0, places=12)
        # Single element -> 1.0
        self.assertAlmostEqual(adjusted_rand_index([0], [1]), 1.0, places=12)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            adjusted_rand_index([], [])
        with self.assertRaises(ValueError):
            adjusted_rand_index([0, 1], [0])


class TestProductQuantizationTokenizer(unittest.TestCase):
    def test_subspace_slices_64_dims_3_subspaces(self) -> None:
        slices = subspace_slices(64, 3)
        self.assertEqual(slices, [(0, 22), (22, 43), (43, 64)])
        self.assertEqual([e - s for s, e in slices], [22, 21, 21])
        self.assertEqual(subspace_slices(12, 3), [(0, 4), (4, 8), (8, 12)])

    def test_subspace_slices_invalid(self) -> None:
        with self.assertRaises(ValueError):
            subspace_slices(64, 0)
        with self.assertRaises(ValueError):
            subspace_slices(2, 3)

    def test_determinism_uniqueness_and_exact_mse(self) -> None:
        ds = generate_synthetic_embeddings(n_items=60, dim=10, n_clusters=4, seed=17)
        pq1 = ProductQuantizationTokenizer(levels=3, codebook_size=6, max_iter=15, seed=5)
        pq2 = ProductQuantizationTokenizer(levels=3, codebook_size=6, max_iter=15, seed=5)
        r1 = pq1.fit_transform(ds)
        r2 = pq2.fit_transform(ds)

        self.assertEqual(r1.base_codes, r2.base_codes)
        self.assertEqual(r1.full_codes, r2.full_codes)
        self.assertEqual(r1.level_mse, r2.level_mse)
        self.assertEqual(len(set(r1.full_codes)), ds.n_items)

        # Verify final level_mse matches exact concatenated sub-centroid reconstruction MSE.
        slices = subspace_slices(ds.dim, 3)
        sq_err_total = 0.0
        for vec, code in zip(ds.vectors, r1.base_codes):
            recon: list[float] = []
            for m, (start, end) in enumerate(slices):
                sub_c = r1.codebooks[m][code[m]]
                self.assertEqual(len(sub_c), end - start)
                recon.extend(sub_c)
            sq_err_total += sum((x - y) ** 2 for x, y in zip(vec, recon))
        expected_mse = sq_err_total / ds.n_items
        self.assertAlmostEqual(r1.level_mse[-1], expected_mse, places=10)
        self.assertLessEqual(r1.level_mse[-1], r1.initial_mse)

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            ProductQuantizationTokenizer(levels=0)
        with self.assertRaises(ValueError):
            ProductQuantizationTokenizer(codebook_size=1)
        with self.assertRaises(ValueError):
            ProductQuantizationTokenizer(max_iter=0)


class TestRandomCodeTokenizer(unittest.TestCase):
    def test_determinism_seed_sensitivity_and_mse_undefined(self) -> None:
        ds = Dataset(
            item_ids=[f"item_{i}" for i in range(40)],
            vectors=[[float(i), 0.0, 1.0] for i in range(40)],
            source="test",
        )
        r1 = RandomCodeTokenizer(levels=3, codebook_size=8, seed=1).fit_transform(ds)
        r2 = RandomCodeTokenizer(levels=3, codebook_size=8, seed=1).fit_transform(ds)
        r3 = RandomCodeTokenizer(levels=3, codebook_size=8, seed=2).fit_transform(ds)

        self.assertEqual(r1.base_codes, r2.base_codes)
        self.assertNotEqual(r1.base_codes, r3.base_codes)
        self.assertEqual(len(set(r1.full_codes)), 40)
        self.assertEqual(r1.level_mse, [])
        self.assertEqual(r1.codebooks, [])
        for code in r1.base_codes:
            self.assertEqual(len(code), 3)
            for tok in code:
                self.assertGreaterEqual(tok, 0)
                self.assertLess(tok, 8)

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            RandomCodeTokenizer(levels=0)
        with self.assertRaises(ValueError):
            RandomCodeTokenizer(codebook_size=1)


class TestE1ExperimentAggregation(unittest.TestCase):
    def test_run_e1_experiment_structure_and_json_roundtrip(self) -> None:
        ds = generate_synthetic_embeddings(n_items=60, dim=10, n_clusters=4, seed=123)
        res = run_e1_experiment(
            ds,
            levels=3,
            codebook_size=6,
            max_iter=10,
            seeds=[0, 1, 2],
            provenance={"dataset_name": "synthetic-test"},
        )

        # Ensure full JSON serializability and null MSE for random.
        encoded = json.dumps(res)
        decoded = json.loads(encoded)

        self.assertEqual(decoded["experiment"], "E1")
        self.assertEqual(decoded["config"]["seeds"], [0, 1, 2])
        self.assertEqual(decoded["config"]["pq_subspace_dims"], [4, 3, 3])
        self.assertIn(decoded["hypothesis"]["status"], ("supported", "falsified"))

        for tok_name in ("rkmeans", "pq", "random"):
            tok = decoded["tokenizers"][tok_name]
            self.assertEqual(len(tok["runs"]), 3)
            for prefix_key in ("prefix_1", "prefix_2", "full_base"):
                self.assertEqual(tok["stability_ari"][prefix_key]["n_pairs"], 3)
            for run in tok["runs"]:
                self.assertAlmostEqual(
                    run["uniqueness"] + run["pre_suffix_collision_rate"],
                    1.0,
                    places=12,
                )

        self.assertIsNotNone(decoded["tokenizers"]["rkmeans"]["metrics_summary"]["final_reconstruction_mse"])
        self.assertIsNotNone(decoded["tokenizers"]["pq"]["metrics_summary"]["final_reconstruction_mse"])
        self.assertIsNone(decoded["tokenizers"]["random"]["metrics_summary"]["final_reconstruction_mse"])
        for run in decoded["tokenizers"]["random"]["runs"]:
            self.assertIsNone(run["final_reconstruction_mse"])

    def test_evaluate_e1_hypothesis_supported_and_falsified(self) -> None:
        supported_input = {
            "metrics_summary": {"uniqueness": {"range": 0.012}},
            "stability_ari": {
                "prefix_1": {"summary": {"mean": 0.65}},
                "full_base": {"summary": {"mean": 0.30}},
            },
        }
        v_sup = evaluate_e1_hypothesis(supported_input)
        self.assertEqual(v_sup["status"], "supported")
        self.assertTrue(v_sup["supported"])
        self.assertTrue(v_sup["uniqueness_stable"])
        self.assertTrue(v_sup["ari_drops_at_least_threshold"])

        falsified_drop = {
            "metrics_summary": {"uniqueness": {"range": 0.01}},
            "stability_ari": {
                "prefix_1": {"summary": {"mean": 0.35}},
                "full_base": {"summary": {"mean": 0.20}},
            },
        }
        v_fal1 = evaluate_e1_hypothesis(falsified_drop)
        self.assertEqual(v_fal1["status"], "falsified")
        self.assertFalse(v_fal1["ari_drops_at_least_threshold"])

        falsified_range = {
            "metrics_summary": {"uniqueness": {"range": 0.06}},
            "stability_ari": {
                "prefix_1": {"summary": {"mean": 0.80}},
                "full_base": {"summary": {"mean": 0.20}},
            },
        }
        v_fal2 = evaluate_e1_hypothesis(falsified_range)
        self.assertEqual(v_fal2["status"], "falsified")
        self.assertFalse(v_fal2["uniqueness_stable"])


if __name__ == "__main__":
    unittest.main()
