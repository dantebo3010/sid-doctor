"""Offline unit tests for ARI, PQ, RandomCodeTokenizer, and E1 aggregation."""

from __future__ import annotations

import json
import unittest

from sid_doctor.data import Dataset, generate_synthetic_embeddings
from sid_doctor.stability import (
    adjusted_rand_index,
    compute_same_seed_ari,
    e2_group_seeds,
    evaluate_e1_hypothesis,
    evaluate_e2_hypothesis,
    run_e1_experiment,
    run_e2_experiment,
    select_best_restart,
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


class TestE2Experiment(unittest.TestCase):
    def test_e2_group_seeds_default_and_validation(self) -> None:
        groups = e2_group_seeds()
        self.assertEqual(
            groups,
            [
                [0, 1, 2, 3],
                [100, 101, 102, 103],
                [200, 201, 202, 203],
                [300, 301, 302, 303],
                [400, 401, 402, 403],
            ],
        )
        with self.assertRaises(ValueError):
            e2_group_seeds(n_groups=1)
        with self.assertRaises(ValueError):
            e2_group_seeds(restarts_per_group=0)
        with self.assertRaises(ValueError):
            e2_group_seeds(restarts_per_group=5, group_seed_stride=4)

    def test_select_best_restart_and_tie_breaking(self) -> None:
        restarts = [
            {"seed": 102, "final_reconstruction_mse": 0.650},
            {"seed": 100, "final_reconstruction_mse": 0.655},
            {"seed": 103, "final_reconstruction_mse": 0.642},
            {"seed": 101, "final_reconstruction_mse": 0.642},
        ]
        chosen = select_best_restart(restarts)
        self.assertEqual(chosen["seed"], 101)
        self.assertAlmostEqual(chosen["final_reconstruction_mse"], 0.642, places=12)

        with self.assertRaises(ValueError):
            select_best_restart([])
        with self.assertRaises(ValueError):
            select_best_restart([{"seed": 0, "final_reconstruction_mse": None}])

    def test_compute_same_seed_ari(self) -> None:
        a = {0: [(0, 1), (0, 2), (1, 1), (1, 2)], 100: [(0, 0), (1, 1), (0, 1), (1, 0)]}
        b = {0: [(5, 1), (5, 2), (9, 1), (9, 2)], 100: [(0, 0), (1, 1), (0, 1), (1, 0)]}
        res = compute_same_seed_ari(a, b, prefix_len=1)
        self.assertEqual(res["n_seeds"], 2)
        self.assertAlmostEqual(res["summary"]["mean"], 1.0, places=12)

        with self.assertRaises(ValueError):
            compute_same_seed_ari({0: [(0,)]}, {1: [(0,)]}, prefix_len=1)

    def test_evaluate_e2_hypothesis_verdicts(self) -> None:
        def _cond(mse: float, p1_ari: float) -> dict:
            return {
                "metrics_summary": {"final_reconstruction_mse": {"mean": mse}},
                "stability_ari": {"prefix_1": {"summary": {"mean": p1_ari}}},
            }

        # Supported: MSE strictly lower AND prefix_1 ARI gain >= 0.10
        v_sup = evaluate_e2_hypothesis(_cond(0.655, 0.20), _cond(0.648, 0.31))
        self.assertEqual(v_sup["status"], "supported")
        self.assertTrue(v_sup["supported"])
        self.assertTrue(v_sup["mse_improved"])
        self.assertTrue(v_sup["ari_gain_meets_threshold"])

        # Falsified (partition ambiguity): MSE improves, ARI gain < 0.10
        v_amb = evaluate_e2_hypothesis(_cond(0.655, 0.20), _cond(0.648, 0.25))
        self.assertEqual(v_amb["status"], "falsified")
        self.assertFalse(v_amb["supported"])
        self.assertTrue(v_amb["mse_improved"])
        self.assertFalse(v_amb["ari_gain_meets_threshold"])
        self.assertIn("partition ambiguity", v_amb["interpretation"])

        # Falsified (no MSE improvement): MSE equal or higher even with large ARI gain
        v_no_mse = evaluate_e2_hypothesis(_cond(0.650, 0.20), _cond(0.650, 0.45))
        self.assertEqual(v_no_mse["status"], "falsified")
        self.assertFalse(v_no_mse["mse_improved"])
        self.assertTrue(v_no_mse["ari_gain_meets_threshold"])

    def test_run_e2_experiment_synthetic_end_to_end(self) -> None:
        ds = generate_synthetic_embeddings(n_items=40, dim=8, n_clusters=4, seed=7)
        res = run_e2_experiment(
            ds,
            levels=3,
            codebook_size=4,
            n_groups=3,
            restarts_per_group=2,
            group_seed_stride=100,
            base_max_iter=4,
            long_max_iter=8,
            provenance={"dataset_name": "synthetic-e2-test"},
        )
        decoded = json.loads(json.dumps(res))
        self.assertEqual(decoded["experiment"], "E2")
        self.assertEqual(decoded["config"]["total_base_runs"], 6)
        self.assertEqual(decoded["config"]["total_long_runs"], 3)
        self.assertEqual(decoded["config"]["first_seeds"], [0, 100, 200])
        self.assertEqual(len(decoded["groups"]), 3)

        for g_idx, grp in enumerate(decoded["groups"]):
            self.assertEqual(grp["group"], g_idx)
            self.assertEqual(len(grp["restarts"]), 2)
            expected_best = select_best_restart(grp["restarts"])
            self.assertEqual(grp["selected_best4_seed"], expected_best["seed"])
            self.assertEqual(
                decoded["conditions"]["best4"]["runs"][g_idx]["seed"],
                expected_best["seed"],
            )
            self.assertEqual(
                decoded["conditions"]["first"]["runs"][g_idx]["seed"],
                grp["first_seed"],
            )
            self.assertEqual(
                decoded["conditions"]["long"]["runs"][g_idx]["seed"],
                grp["first_seed"],
            )
            self.assertEqual(decoded["conditions"]["long"]["runs"][g_idx]["max_iter"], 8)

        for cond_name in ("first", "best4", "long"):
            cond = decoded["conditions"][cond_name]
            self.assertEqual(len(cond["runs"]), 3)
            for p_key in ("prefix_1", "prefix_2", "full_base"):
                self.assertEqual(cond["stability_ari"][p_key]["n_pairs"], 3)

        ss = decoded["same_seed_first_vs_long"]
        self.assertEqual(ss["prefix_1"]["n_seeds"], 3)
        self.assertEqual(ss["full_base"]["n_seeds"], 3)
        self.assertIn(decoded["hypothesis"]["status"], ("supported", "falsified"))


if __name__ == "__main__":
    unittest.main()
