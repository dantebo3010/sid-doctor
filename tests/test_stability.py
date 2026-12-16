"""Offline unit tests for ARI, PQ, RandomCodeTokenizer, and E1 aggregation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from sid_doctor.data import MAX_DIM, MAX_ITEMS, Dataset, generate_synthetic_embeddings
from sid_doctor.stability import (
    E1_RKMEANS_PREFIX1_ARI,
    E4_PREFIX1_ARI_MAX_THRESHOLD,
    E4_PREFIX1_ARI_MIN_THRESHOLD,
    E4_UNIQUENESS_RANGE_THRESHOLD,
    adjusted_rand_index,
    compute_same_seed_ari,
    e2_group_seeds,
    evaluate_e1_hypothesis,
    evaluate_e2_hypothesis,
    evaluate_e4_hypothesis,
    run_e1_experiment,
    run_e2_experiment,
    run_e4_experiment,
    select_best_restart,
    validate_dense_embeddings,
    validate_e4_metadata,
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


def _load_run_e4_module():
    script_path = Path(__file__).resolve().parent.parent / "experiments" / "run_e4.py"
    spec = importlib.util.spec_from_file_location("run_e4_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_float32_npy(vectors: list[list[float]]) -> bytes:
    n_items = len(vectors)
    dim = len(vectors[0])
    shape = (n_items, dim)
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin-1")
    prefix_len = 10
    pad_len = (64 - ((prefix_len + len(header_bytes) + 1) % 64)) % 64
    header_padded = header_bytes + (b" " * pad_len) + b"\n"
    flat = [val for vec in vectors for val in vec]
    payload = struct.pack(f"<{n_items * dim}f", *flat)
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + payload


def _l2_normalize_dataset(ds: Dataset) -> Dataset:
    normed: list[list[float]] = []
    for vec in ds.vectors:
        norm = math.sqrt(sum(v * v for v in vec))
        normed.append([v / norm for v in vec])
    return Dataset(item_ids=list(ds.item_ids), vectors=normed, source=ds.source)


def _sample_e4_metadata(
    *,
    n_items: int,
    dim: int,
    npy_sha256: str = "a" * 64,
    npy_bytes: int = 1234,
) -> dict:
    return {
        "schema_version": 1,
        "experiment": "E4",
        "created_utc": "2026-01-01T00:00:00+00:00",
        "embed_runtime_ms": 12.34,
        "model": {
            "repo": "sentence-transformers/all-MiniLM-L6-v2",
            "license": "Apache-2.0",
            "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "pooling": "mean_tokens",
            "l2_normalized": True,
            "max_seq_length": 256,
            "embedding_dim": dim,
        },
        "artifacts": {
            "model_onnx": {
                "filename": "model.onnx",
                "observed_bytes": 90_405_214,
                "expected_bytes": 90_405_214,
                "size_matches_expected": True,
                "sha256": "b" * 64,
            },
            "tokenizer_json": {
                "filename": "tokenizer.json",
                "observed_bytes": 466_000,
                "sha256": "c" * 64,
            },
            "embeddings_npy": {
                "filename": "emb.npy",
                "observed_bytes": npy_bytes,
                "sha256": npy_sha256,
                "dtype": "float32",
                "shape": [n_items, dim],
            },
        },
        "dataset": {
            "dataset_name": "CLINC150",
            "split": "val",
            "sha256": "d" * 64,
            "observed_bytes": 2495390,
            "n_items": n_items,
            "n_intents": 150,
        },
        "item_order_note": "Rows 0..N-1 match parse_clinc150_split order.",
    }


class TestE4Experiment(unittest.TestCase):
    def test_caps_and_pq_subspaces_for_minilm_384d(self) -> None:
        self.assertGreaterEqual(MAX_ITEMS, 3000)
        self.assertGreaterEqual(MAX_DIM, 384)
        slices = subspace_slices(384, 3)
        self.assertEqual(slices, [(0, 128), (128, 256), (256, 384)])
        self.assertEqual([e - s for s, e in slices], [128, 128, 128])

    def test_validate_dense_embeddings_pass_and_failures(self) -> None:
        ds = _l2_normalize_dataset(
            generate_synthetic_embeddings(n_items=12, dim=6, n_clusters=3, seed=11)
        )
        summary = validate_dense_embeddings(ds, expected_n_items=12, expected_dim=6)
        self.assertTrue(summary["all_finite"])
        self.assertTrue(summary["l2_normalized"])
        self.assertAlmostEqual(summary["min_l2_norm"], 1.0, places=6)
        self.assertAlmostEqual(summary["max_l2_norm"], 1.0, places=6)
        self.assertLessEqual(summary["max_abs_norm_error"], 1e-6)

        with self.assertRaises(ValueError):
            validate_dense_embeddings(ds, expected_n_items=10)
        with self.assertRaises(ValueError):
            validate_dense_embeddings(ds, expected_dim=8)
        with self.assertRaises(ValueError):
            validate_dense_embeddings(ds, norm_tolerance=-0.1)
        with self.assertRaises(ValueError):
            validate_dense_embeddings(ds, norm_tolerance=float("nan"))

        bad_norm = Dataset(item_ids=["a"], vectors=[[2.0, 0.0]], source="test")
        with self.assertRaises(ValueError):
            validate_dense_embeddings(bad_norm, norm_tolerance=1e-3)

        bad_nan = Dataset(item_ids=["a"], vectors=[[float("nan"), 1.0]], source="test")
        with self.assertRaises(ValueError):
            validate_dense_embeddings(bad_nan, norm_tolerance=1e-3)

    def test_validate_e4_metadata_pass_and_failures(self) -> None:
        meta = _sample_e4_metadata(n_items=20, dim=12, npy_sha256="e" * 64, npy_bytes=1088)
        checks = validate_e4_metadata(
            meta,
            actual_shape=(20, 12),
            actual_npy_sha256="e" * 64,
            actual_npy_bytes=1088,
        )
        self.assertEqual(
            checks,
            {"shape_verified": True, "sha256_verified": True, "bytes_verified": True},
        )

        # Shape mismatch
        with self.assertRaises(ValueError):
            validate_e4_metadata(meta, actual_shape=(21, 12))
        # SHA-256 mismatch
        with self.assertRaises(ValueError):
            validate_e4_metadata(meta, actual_shape=(20, 12), actual_npy_sha256="f" * 64)
        # Byte size mismatch
        with self.assertRaises(ValueError):
            validate_e4_metadata(meta, actual_shape=(20, 12), actual_npy_bytes=999)

        # l2_normalized must be True
        bad_norm = json.loads(json.dumps(meta))
        bad_norm["model"]["l2_normalized"] = False
        with self.assertRaises(ValueError):
            validate_e4_metadata(bad_norm, actual_shape=(20, 12))

        # Non-positive shape rejected
        bad_shape = json.loads(json.dumps(meta))
        bad_shape["artifacts"]["embeddings_npy"]["shape"] = [0, 12]
        with self.assertRaises(ValueError):
            validate_e4_metadata(bad_shape, actual_shape=(0, 12))

    def test_evaluate_e4_hypothesis_boundaries_and_verdicts(self) -> None:
        def _rk(uniq_range: float, p1_ari: float, full_ari: float = 0.05) -> dict:
            return {
                "metrics_summary": {"uniqueness": {"range": uniq_range}},
                "stability_ari": {
                    "prefix_1": {"summary": {"mean": p1_ari}},
                    "full_base": {"summary": {"mean": full_ari}},
                },
            }

        # Supported at exact inclusive ARI bounds and strictly below uniqueness range bound
        v_low = evaluate_e4_hypothesis(_rk(0.01, E4_PREFIX1_ARI_MIN_THRESHOLD))
        self.assertEqual(v_low["status"], "supported")
        self.assertTrue(v_low["supported"])
        self.assertAlmostEqual(
            v_low["prefix1_ari_delta_vs_e1"],
            E4_PREFIX1_ARI_MIN_THRESHOLD - E1_RKMEANS_PREFIX1_ARI,
            places=12,
        )

        v_high = evaluate_e4_hypothesis(_rk(0.0499, E4_PREFIX1_ARI_MAX_THRESHOLD))
        self.assertEqual(v_high["status"], "supported")
        self.assertTrue(v_high["supported"])

        # Falsified: uniqueness range == 0.05 (must be strictly < 0.05)
        v_range = evaluate_e4_hypothesis(_rk(E4_UNIQUENESS_RANGE_THRESHOLD, 0.45))
        self.assertEqual(v_range["status"], "falsified")
        self.assertFalse(v_range["uniqueness_stable"])

        # Falsified: prefix-1 ARI below min threshold
        v_below = evaluate_e4_hypothesis(_rk(0.01, 0.2910))
        self.assertEqual(v_below["status"], "falsified")
        self.assertFalse(v_below["prefix1_ari_at_least_min"])

        # Falsified: prefix-1 ARI above max threshold
        v_above = evaluate_e4_hypothesis(_rk(0.01, 0.7001))
        self.assertEqual(v_above["status"], "falsified")
        self.assertFalse(v_above["prefix1_ari_at_most_max"])

    def test_run_e4_experiment_synthetic_end_to_end(self) -> None:
        ds = _l2_normalize_dataset(
            generate_synthetic_embeddings(n_items=36, dim=12, n_clusters=4, seed=21)
        )
        res = run_e4_experiment(
            ds,
            levels=3,
            codebook_size=4,
            max_iter=8,
            seeds=[0, 1, 2],
            provenance={"model": {"repo": "synthetic"}},
            hashes={"embeddings_npy": {"sha256": "0" * 64}},
            embed_runtime_ms=100.5,
        )
        decoded = json.loads(json.dumps(res))
        self.assertEqual(decoded["experiment"], "E4")
        self.assertEqual(decoded["config"]["pq_subspace_dims"], [4, 4, 4])
        self.assertEqual(decoded["runtimes_ms"]["embed_ms"], 100.5)
        self.assertIn(decoded["hypothesis"]["status"], ("supported", "falsified"))
        self.assertGreaterEqual(len(decoded["limitations"]), 4)
        self.assertIsNone(decoded["tokenizers"]["random"]["metrics_summary"]["final_reconstruction_mse"])
        for tok_name in ("rkmeans", "pq", "random"):
            self.assertEqual(decoded["tokenizers"][tok_name]["stability_ari"]["prefix_1"]["n_pairs"], 3)

    def test_run_e4_script_stability_stage_and_offline_cache_checks(self) -> None:
        run_e4 = _load_run_e4_module()
        ds = _l2_normalize_dataset(
            generate_synthetic_embeddings(n_items=24, dim=12, n_clusters=3, seed=5)
        )
        npy_bytes = _make_float32_npy(ds.vectors)
        npy_sha256 = hashlib.sha256(npy_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npy_path = tmp_dir / "clinc150_val_minilm_l6_v2.npy"
            meta_path = tmp_dir / "clinc150_val_minilm_l6_v2.meta.json"
            npy_path.write_bytes(npy_bytes)
            meta = _sample_e4_metadata(
                n_items=24,
                dim=12,
                npy_sha256=npy_sha256,
                npy_bytes=len(npy_bytes),
            )
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            result = run_e4.run_stability_stage(
                embeddings_path=npy_path,
                metadata_path=meta_path,
                levels=3,
                codebook_size=4,
                max_iter=6,
                seeds=[0, 1, 2],
            )
            decoded = json.loads(json.dumps(result))
            self.assertEqual(decoded["experiment"], "E4")
            self.assertEqual(decoded["hashes"]["embeddings_npy"]["sha256"], npy_sha256)
            self.assertTrue(decoded["embedding_validation"]["sha256_verified"])
            self.assertTrue(decoded["embedding_validation"]["bytes_verified"])
            self.assertTrue(decoded["embedding_validation"]["shape_verified"])

            # Tampering with .npy must fail SHA-256 verification.
            tampered_path = tmp_dir / "tampered.npy"
            tampered_path.write_bytes(npy_bytes[:-4] + struct.pack("<f", 0.0))
            with self.assertRaises(ValueError):
                run_e4.run_stability_stage(
                    embeddings_path=tampered_path,
                    metadata_path=meta_path,
                    levels=3,
                    codebook_size=4,
                    max_iter=6,
                    seeds=[0, 1],
                )

            # Offline cache helper: missing file raises FileNotFoundError; wrong byte size raises ValueError.
            with self.assertRaises(FileNotFoundError):
                run_e4._ensure_cached_file(
                    dest_path=tmp_dir / "missing.onnx",
                    url="https://example.invalid/model.onnx",
                    offline=True,
                    expected_bytes=10,
                )
            cached_file = tmp_dir / "dummy.bin"
            cached_file.write_bytes(b"12345")
            ok_info = run_e4._ensure_cached_file(
                dest_path=cached_file,
                url="https://example.invalid/dummy.bin",
                offline=True,
                expected_bytes=5,
            )
            self.assertTrue(ok_info["size_matches_expected"])
            with self.assertRaises(ValueError):
                run_e4._ensure_cached_file(
                    dest_path=cached_file,
                    url="https://example.invalid/dummy.bin",
                    offline=True,
                    expected_bytes=6,
                )

    def test_run_e4_prepare_tokenizer_supports_v1_and_v0_apis(self) -> None:
        run_e4 = _load_run_e4_module()

        class FakePadding:
            def __init__(
                self,
                direction="right",
                pad_id=0,
                pad_type_id=0,
                pad_token="[PAD]",
                length=None,
                pad_to_multiple_of=None,
            ):
                self.direction = direction
                self.pad_id = pad_id
                self.pad_type_id = pad_type_id
                self.pad_token = pad_token
                self.length = length
                self.pad_to_multiple_of = pad_to_multiple_of

        class FakeTruncation:
            def __init__(self, max_length, strategy="longest_first", direction="right"):
                self.max_length = max_length
                self.strategy = strategy
                self.direction = direction

        class FakeCompiled:
            def __init__(self, tok):
                self.tok = tok

            def token_to_id(self, token):
                return 7 if token == "[PAD]" else None

        class FakeTokenizerV1:
            initial_padding = FakePadding(pad_id=0, pad_type_id=0, pad_token="[PAD]", length=128)

            def __init__(self):
                self.padding = self.initial_padding
                self.truncation = FakeTruncation(max_length=128)

            @classmethod
            def from_file(cls, path):
                return cls()

            def compile(self):
                return FakeCompiled(self)

        class FakeTokenizersModV1:
            __version__ = "1.0.0"
            Padding = FakePadding
            Truncation = FakeTruncation
            Tokenizer = FakeTokenizerV1

        compiled = run_e4._prepare_tokenizer(FakeTokenizersModV1, "tokenizer.json", max_seq_length=256)
        self.assertIsInstance(compiled, FakeCompiled)
        self.assertEqual(compiled.tok.truncation.max_length, 256)
        self.assertEqual(compiled.tok.truncation.direction, "right")
        self.assertEqual(compiled.tok.padding.direction, "right")
        self.assertEqual(compiled.tok.padding.pad_id, 0)
        self.assertIsNone(compiled.tok.padding.length)

        # v1.0+ when initial padding is None falls back to compile().token_to_id("[PAD]").
        FakeTokenizerV1.initial_padding = None
        compiled_none = run_e4._prepare_tokenizer(FakeTokenizersModV1, "tokenizer.json", max_seq_length=256)
        self.assertEqual(compiled_none.tok.padding.pad_id, 7)

        class FakeTokenizerV0:
            def __init__(self):
                self.padding = {"pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"}
                self.trunc_kwargs = None
                self.pad_kwargs = None

            @classmethod
            def from_file(cls, path):
                return cls()

            def enable_truncation(self, **kwargs):
                self.trunc_kwargs = kwargs

            def enable_padding(self, **kwargs):
                self.pad_kwargs = kwargs

        class FakeTokenizersModV0:
            __version__ = "0.21.0"
            Tokenizer = FakeTokenizerV0

        tok_v0 = run_e4._prepare_tokenizer(FakeTokenizersModV0, "tokenizer.json", max_seq_length=256)
        self.assertEqual(tok_v0.trunc_kwargs, {"max_length": 256})
        self.assertEqual(
            tok_v0.pad_kwargs,
            {"direction": "right", "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
        )


if __name__ == "__main__":
    unittest.main()
