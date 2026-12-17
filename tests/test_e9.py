"""Synthetic unit and integration tests for preregistered experiment E9 (experiments/run_e9.py).

Strictly offline and synthetic: no real cached dataset files, no network access,
and no real hybrid embeddings or UCI Online Retail II outcomes computed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from sid_doctor.data import Dataset

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _load_module(name: str, rel_path: str):
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    script_path = Path(__file__).resolve().parent.parent / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_run_e9_module():
    return _load_module("run_e9_script", "experiments/run_e9.py")


def _load_run_e8_module():
    return _load_module("run_e8_script", "experiments/run_e8.py")


def _load_run_e7_module():
    return _load_module("run_e7_script", "experiments/run_e7.py")


class TestE9ProtocolAbortsAndVerdicts(unittest.TestCase):
    def test_preregistered_constants_match_e9_protocol(self) -> None:
        run_e9 = _load_run_e9_module()
        self.assertEqual(run_e9.E9_ZIP_EXPECTED_BYTES, 45_622_418)
        self.assertEqual(
            run_e9.E9_ZIP_EXPECTED_SHA256,
            "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
        )
        self.assertEqual(run_e9.E9_XLSX_EXPECTED_BYTES, 45_622_278)
        self.assertEqual(
            run_e9.E9_XLSX_EXPECTED_SHA256,
            "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980",
        )
        self.assertEqual(run_e9.E9_EXPECTED_N_CATALOG, 4230)
        self.assertEqual(run_e9.E9_EXPECTED_N_ELIGIBLE, 1437)
        self.assertEqual(run_e9.E9_EXPECTED_N_QUERIES, 500)
        self.assertEqual(run_e9.E9_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE, 33930)
        self.assertEqual(
            run_e9.E9_EXPECTED_CATALOG_FINGERPRINT_SHA256,
            "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8",
        )
        self.assertEqual(
            run_e9.E9_EXPECTED_COLLAB_FINGERPRINT_SHA256,
            "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320",
        )
        self.assertEqual(run_e9.E9_TEXT_DIM, 384)
        self.assertEqual(run_e9.E9_COLLAB_DIM, 128)
        self.assertEqual(run_e9.E9_HYBRID_DIM, 512)
        self.assertEqual(run_e9.E9_BLOCK_ENERGY_WEIGHT, 0.5)
        self.assertAlmostEqual(run_e9.E9_BLOCK_SCALE, math.sqrt(0.5), places=15)
        self.assertEqual(run_e9.E9_NORM_TOLERANCE, 0.001)
        self.assertEqual(run_e9.E9_LEVELS, 3)
        self.assertEqual(run_e9.E9_CODEBOOK_SIZES, (12, 24))
        self.assertEqual(run_e9.E9_SEEDS, (0, 1, 2))
        self.assertEqual(run_e9.E9_MAX_ITER, 20)
        self.assertEqual(run_e9.E9_BEAM_WIDTH, 16)
        self.assertEqual(run_e9.E9_NUM_RESULTS, 10)
        self.assertEqual(run_e9.E9_KS, (5, 10))
        self.assertEqual(run_e9.E9_PRIMARY_K, 10)
        self.assertEqual(run_e9.E9_REF_E7_EXACT_HIT10, 0.202)
        self.assertEqual(run_e9.E9_REF_E8_EXACT_HIT10, 0.198)
        self.assertEqual(run_e9.E9_REF_E8_RK24_HIT10, 0.12333745175205219)
        self.assertEqual(run_e9.E9_REF_E7_RK24_HIT10, 0.06423583268583268)
        self.assertEqual(run_e9.E9_BEST_SINGLE_EXACT_HIT10, 0.202)
        self.assertEqual(run_e9.E9_BEST_SINGLE_RK24_HIT10, 0.12333745175205219)

    def test_e7_e8_alignment_and_fingerprint_mismatch_aborts(self) -> None:
        run_e9 = _load_run_e9_module()
        run_e8 = _load_run_e8_module()
        run_e7 = _load_run_e7_module()

        codes = ["10001", "10002", "10003"]
        descs = ["RED MUG", "BLUE CUP", "GREEN PLATE"]
        invoices = [("10001", "10002"), ("10002", "10003"), ("10001", "10003")]

        expected_cat_fp = run_e7.compute_catalog_fingerprint(
            codes,
            descs,
            model_onnx_sha256=run_e9.E9_MODEL_ONNX_EXPECTED_SHA256,
            tokenizer_json_sha256=run_e9.E9_TOKENIZER_JSON_EXPECTED_SHA256,
            max_seq_length=run_e9.E9_MAX_SEQ_LENGTH,
        )
        expected_collab_fp = run_e8.compute_collab_fingerprint(
            codes,
            invoices,
            embedding_dim=128,
        )

        # Exact match passes
        got_cat_fp, got_collab_fp = run_e9.verify_e7_e8_alignment(
            catalog_stock_codes=codes,
            catalog_descriptions=descs,
            train_catalog_invoices=invoices,
            n_eligible_test_invoices=10,
            n_queries_selected=5,
            expected_n_catalog=3,
            expected_n_eligible=10,
            expected_n_queries=5,
            expected_train_invoices_in_incidence=3,
            expected_catalog_fingerprint_sha256=expected_cat_fp,
            expected_collab_fingerprint_sha256=expected_collab_fp,
        )
        self.assertEqual(got_cat_fp, expected_cat_fp)
        self.assertEqual(got_collab_fp, expected_collab_fp)

        # n_catalog mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e9.verify_e7_e8_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                train_catalog_invoices=invoices,
                n_eligible_test_invoices=10,
                n_queries_selected=5,
                expected_n_catalog=4,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_train_invoices_in_incidence=3,
                expected_catalog_fingerprint_sha256=expected_cat_fp,
                expected_collab_fingerprint_sha256=expected_collab_fp,
            )

        # n_eligible mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e9.verify_e7_e8_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                train_catalog_invoices=invoices,
                n_eligible_test_invoices=9,
                n_queries_selected=5,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_train_invoices_in_incidence=3,
                expected_catalog_fingerprint_sha256=expected_cat_fp,
                expected_collab_fingerprint_sha256=expected_collab_fp,
            )

        # n_queries mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e9.verify_e7_e8_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                train_catalog_invoices=invoices,
                n_eligible_test_invoices=10,
                n_queries_selected=4,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_train_invoices_in_incidence=3,
                expected_catalog_fingerprint_sha256=expected_cat_fp,
                expected_collab_fingerprint_sha256=expected_collab_fp,
            )

        # train_invoices_in_incidence mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e9.verify_e7_e8_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                train_catalog_invoices=invoices,
                n_eligible_test_invoices=10,
                n_queries_selected=5,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_train_invoices_in_incidence=2,
                expected_catalog_fingerprint_sha256=expected_cat_fp,
                expected_collab_fingerprint_sha256=expected_collab_fp,
            )

        # catalog_fingerprint_sha256 mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e9.verify_e7_e8_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=["RED MUG", "BLUE CUP", "DIFFERENT"],
                train_catalog_invoices=invoices,
                n_eligible_test_invoices=10,
                n_queries_selected=5,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_train_invoices_in_incidence=3,
                expected_catalog_fingerprint_sha256=expected_cat_fp,
                expected_collab_fingerprint_sha256=expected_collab_fp,
            )

        # collab_fingerprint_sha256 mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e9.verify_e7_e8_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                train_catalog_invoices=[("10001", "10002"), ("10002", "10003"), ("10001",)],
                n_eligible_test_invoices=10,
                n_queries_selected=5,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_train_invoices_in_incidence=3,
                expected_catalog_fingerprint_sha256=expected_cat_fp,
                expected_collab_fingerprint_sha256=expected_collab_fp,
            )

    def test_reference_baseline_verification_and_aborts(self) -> None:
        run_e9 = _load_run_e9_module()
        repo_root = Path(__file__).resolve().parent.parent
        e7_json = repo_root / "experiments" / "results" / "e7_online_retail_ii.json"
        e8_json = repo_root / "experiments" / "results" / "e8_online_retail_ii_collab.json"

        baselines, ref_hashes = run_e9.load_reused_e7_e8_baselines(
            e7_results_path=e7_json,
            e8_results_path=e8_json,
        )
        self.assertEqual(baselines["e7_text"]["source_label"], "reused_from_e7")
        self.assertTrue(baselines["e7_text"]["reused_from_e7"])
        self.assertEqual(baselines["e8_collab"]["source_label"], "reused_from_e8")
        self.assertTrue(baselines["e8_collab"]["reused_from_e8"])
        self.assertEqual(
            baselines["e7_text"]["exact_cosine"]["per_k"]["10"]["item_hit"],
            0.202,
        )
        self.assertEqual(
            baselines["e8_collab"]["collab_exact_cosine"]["per_k"]["10"]["item_hit"],
            0.198,
        )
        self.assertEqual(
            baselines["e8_collab"]["collab_rkmeans_constrained"]["aggregates"]["24"]["per_k"][
                "10"
            ]["item_hit"]["mean"],
            0.12333745175205219,
        )
        self.assertEqual(
            baselines["e7_text"]["rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"][
                "item_hit"
            ]["mean"],
            0.06423583268583268,
        )
        self.assertEqual(len(ref_hashes["e7_reference_json"]["sha256"]), 64)
        self.assertEqual(len(ref_hashes["e8_reference_json"]["sha256"]), 64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Missing E7 or E8 reference file aborts (Rule 5)
            with self.assertRaisesRegex(FileNotFoundError, "Rule 5"):
                run_e9.load_reused_e7_e8_baselines(
                    e7_results_path=tmp_dir / "missing_e7.json",
                    e8_results_path=e8_json,
                )
            with self.assertRaisesRegex(FileNotFoundError, "Rule 5"):
                run_e9.load_reused_e7_e8_baselines(
                    e7_results_path=e7_json,
                    e8_results_path=tmp_dir / "missing_e8.json",
                )

            # Mutated baseline constants abort (Rule 5)
            e7_data = json.loads(e7_json.read_text(encoding="utf-8"))
            e8_data = json.loads(e8_json.read_text(encoding="utf-8"))

            bad_e7_exact = json.loads(json.dumps(e7_data))
            bad_e7_exact["methods"]["exact_cosine"]["per_k"]["10"]["item_hit"] = 0.203
            p = tmp_dir / "bad_e7_exact.json"
            p.write_text(json.dumps(bad_e7_exact), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Rule 5"):
                run_e9.load_reused_e7_e8_baselines(e7_results_path=p, e8_results_path=e8_json)

            bad_e7_rk24 = json.loads(json.dumps(e7_data))
            bad_e7_rk24["methods"]["rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"][
                "item_hit"
            ]["mean"] = 0.07
            p = tmp_dir / "bad_e7_rk24.json"
            p.write_text(json.dumps(bad_e7_rk24), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Rule 5"):
                run_e9.load_reused_e7_e8_baselines(e7_results_path=p, e8_results_path=e8_json)

            bad_e8_exact = json.loads(json.dumps(e8_data))
            bad_e8_exact["methods"]["collab_exact_cosine"]["per_k"]["10"]["item_hit"] = 0.199
            p = tmp_dir / "bad_e8_exact.json"
            p.write_text(json.dumps(bad_e8_exact), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Rule 5"):
                run_e9.load_reused_e7_e8_baselines(e7_results_path=e7_json, e8_results_path=p)

            bad_e8_rk24 = json.loads(json.dumps(e8_data))
            bad_e8_rk24["methods"]["collab_rkmeans_constrained"]["aggregates"]["24"]["per_k"][
                "10"
            ]["item_hit"]["mean"] = 0.13
            p = tmp_dir / "bad_e8_rk24.json"
            p.write_text(json.dumps(bad_e8_rk24), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Rule 5"):
                run_e9.load_reused_e7_e8_baselines(e7_results_path=e7_json, e8_results_path=p)

    def test_source_integrity_abort_on_corrupted_zip_cli(self) -> None:
        run_e9 = _load_run_e9_module()
        repo_root = Path(__file__).resolve().parent.parent
        e7_json = repo_root / "experiments" / "results" / "e7_online_retail_ii.json"
        e8_json = repo_root / "experiments" / "results" / "e8_online_retail_ii_collab.json"
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "bad.zip"
            bad_zip.write_bytes(b"corrupted-zip-bytes")
            out_path = Path(tmp) / "e9_out.json"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = run_e9.main(
                    [
                        "--zip-path",
                        str(bad_zip),
                        "--e7-results",
                        str(e7_json),
                        "--e8-results",
                        str(e8_json),
                        "--offline",
                        "--output",
                        str(out_path),
                        "--quiet",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("Rule 1", stderr_buf.getvalue())
            self.assertFalse(out_path.exists())

    def test_hypothesis_verdict_strict_inequalities_and_equality_falsifies(self) -> None:
        run_e9 = _load_run_e9_module()
        ref_exact = 0.202
        ref_rk24 = 0.12333745175205219

        # Both strictly greater -> SUPPORTED
        sup = run_e9.evaluate_e9_hypothesis(h_hybrid_exact=0.25, h_hybrid_rk24=0.15)
        self.assertEqual(sup["verdict"], "SUPPORTED")
        self.assertTrue(sup["beats_best_single_exact"])
        self.assertTrue(sup["beats_best_single_rk24"])
        self.assertAlmostEqual(sup["delta_exact_vs_best_single"], 0.048, places=12)
        self.assertAlmostEqual(
            sup["delta_rk24_vs_best_single"], 0.15 - ref_rk24, places=12
        )
        self.assertAlmostEqual(
            sup["descriptive_retention_ratio_vs_hybrid_exact"], 0.60, places=12
        )

        # Exact equal -> FALSIFIED
        eq_exact = run_e9.evaluate_e9_hypothesis(
            h_hybrid_exact=ref_exact, h_hybrid_rk24=0.15
        )
        self.assertEqual(eq_exact["verdict"], "FALSIFIED")
        self.assertFalse(eq_exact["beats_best_single_exact"])
        self.assertTrue(eq_exact["beats_best_single_rk24"])

        # RK24 equal -> FALSIFIED
        eq_rk24 = run_e9.evaluate_e9_hypothesis(
            h_hybrid_exact=0.25, h_hybrid_rk24=ref_rk24
        )
        self.assertEqual(eq_rk24["verdict"], "FALSIFIED")
        self.assertTrue(eq_rk24["beats_best_single_exact"])
        self.assertFalse(eq_rk24["beats_best_single_rk24"])

        # Both equal -> FALSIFIED
        eq_both = run_e9.evaluate_e9_hypothesis(
            h_hybrid_exact=ref_exact, h_hybrid_rk24=ref_rk24
        )
        self.assertEqual(eq_both["verdict"], "FALSIFIED")
        self.assertFalse(eq_both["beats_best_single_exact"])
        self.assertFalse(eq_both["beats_best_single_rk24"])

        # Only exact beats -> FALSIFIED
        only_exact = run_e9.evaluate_e9_hypothesis(
            h_hybrid_exact=0.24, h_hybrid_rk24=0.10
        )
        self.assertEqual(only_exact["verdict"], "FALSIFIED")
        self.assertTrue(only_exact["beats_best_single_exact"])
        self.assertFalse(only_exact["beats_best_single_rk24"])

        # Only rk24 beats -> FALSIFIED
        only_rk24 = run_e9.evaluate_e9_hypothesis(
            h_hybrid_exact=0.19, h_hybrid_rk24=0.15
        )
        self.assertEqual(only_rk24["verdict"], "FALSIFIED")
        self.assertFalse(only_rk24["beats_best_single_exact"])
        self.assertTrue(only_rk24["beats_best_single_rk24"])

        # Both lower -> FALSIFIED
        low = run_e9.evaluate_e9_hypothesis(h_hybrid_exact=0.10, h_hybrid_rk24=0.05)
        self.assertEqual(low["verdict"], "FALSIFIED")


class TestE9HybridMathAbortsAndEndToEnd(unittest.TestCase):
    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_blockwise_l2_sqrt05_equal_energy_and_text_first_order(self) -> None:
        import numpy as np

        run_e9 = _load_run_e9_module()
        # Deliberately unnormalized blocks with vastly different magnitudes
        t_raw = np.array(
            [
                [30.0, 40.0, 0.0],  # norm 50 -> [0.6, 0.8, 0.0]
                [0.0, 0.0, -5.0],   # norm 5  -> [0.0, 0.0, -1.0]
            ],
            dtype=np.float32,
        )
        c_raw = np.array(
            [
                [0.0, 0.002],       # norm 0.002 -> [0.0, 1.0]
                [3.0, 4.0],         # norm 5     -> [0.6, 0.8]
            ],
            dtype=np.float32,
        )
        item_ids = ["10001", "10002"]

        h_f32, diag = run_e9.construct_equal_energy_hybrid_vectors(
            t_raw,
            c_raw,
            text_item_ids=item_ids,
            collab_item_ids=item_ids,
            expected_n_items=2,
            expected_text_dim=3,
            expected_collab_dim=2,
        )
        self.assertEqual(h_f32.dtype, np.float32)
        self.assertEqual(h_f32.shape, (2, 5))
        self.assertTrue(diag["all_finite"])
        self.assertTrue(diag["l2_normalized"])
        self.assertLessEqual(diag["max_abs_norm_error"], 1e-6)
        self.assertAlmostEqual(diag["text_block_mean_energy"], 0.5, places=6)
        self.assertAlmostEqual(diag["collab_block_mean_energy"], 0.5, places=6)
        self.assertLessEqual(diag["max_abs_block_energy_error"], 1e-6)

        s = math.sqrt(0.5)
        expected = np.array(
            [
                [0.6 * s, 0.8 * s, 0.0, 0.0, 1.0 * s],
                [0.0, 0.0, -1.0 * s, 0.6 * s, 0.8 * s],
            ],
            dtype=np.float32,
        )
        # Verify exact text-first then collaborative concatenation order
        self.assertTrue(np.allclose(h_f32, expected, atol=1e-6))
        # Verify each block has squared L2 norm == 0.5 and total L2 norm == 1.0
        for row in h_f32.astype(np.float64):
            self.assertAlmostEqual(float(np.sum(row[:3] ** 2)), 0.5, places=6)
            self.assertAlmostEqual(float(np.sum(row[3:] ** 2)), 0.5, places=6)
            self.assertAlmostEqual(float(np.linalg.norm(row)), 1.0, places=6)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_hybrid_shape_order_zero_norm_and_non_finite_aborts(self) -> None:
        import numpy as np

        run_e9 = _load_run_e9_module()
        t_ok = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        c_ok = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        # Shape mismatch (wrong text dim)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok, c_ok, expected_n_items=2, expected_text_dim=4, expected_collab_dim=2
            )

        # Shape mismatch (wrong collab dim)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok, c_ok, expected_n_items=2, expected_text_dim=3, expected_collab_dim=5
            )

        # Shape mismatch (wrong row count)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok, c_ok[:1], expected_text_dim=3, expected_collab_dim=2
            )

        # Non-2D input
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                np.array([1.0, 0.0, 0.0]), c_ok, expected_text_dim=3, expected_collab_dim=2
            )

        # Catalog item order mismatch
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok,
                c_ok,
                text_item_ids=["10001", "10002"],
                collab_item_ids=["10002", "10001"],
                expected_n_items=2,
                expected_text_dim=3,
                expected_collab_dim=2,
            )

        # Zero-norm row in text block
        t_zero = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_zero, c_ok, expected_n_items=2, expected_text_dim=3, expected_collab_dim=2
            )

        # Zero-norm row in collab block
        c_zero = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok, c_zero, expected_n_items=2, expected_text_dim=3, expected_collab_dim=2
            )

        # Non-finite (NaN / Inf) in text block
        t_nan = np.array([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_nan, c_ok, expected_n_items=2, expected_text_dim=3, expected_collab_dim=2
            )

        t_inf = np.array([[float("inf"), 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_inf, c_ok, expected_n_items=2, expected_text_dim=3, expected_collab_dim=2
            )

        # Non-finite (NaN / Inf) in collab block
        c_nan = np.array([[1.0, 0.0], [float("nan"), 1.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok, c_nan, expected_n_items=2, expected_text_dim=3, expected_collab_dim=2
            )

        c_inf = np.array([[1.0, 0.0], [float("-inf"), 1.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e9.construct_equal_energy_hybrid_vectors(
                t_ok, c_inf, expected_n_items=2, expected_text_dim=3, expected_collab_dim=2
            )

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_zero_norm_and_non_finite_query_aborts(self) -> None:
        import numpy as np

        run_e9 = _load_run_e9_module()
        run_e7 = _load_run_e7_module()
        # Opposite hybrid vectors sum to exact zero -> must abort (Rule 4)
        ds = Dataset(
            item_ids=["10001", "10002", "10003"],
            vectors=[
                (1.0, 0.0, 0.0, 0.0),
                (-1.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
            ],
            source="synthetic",
            has_explicit_ids=True,
        )
        q_cancel = run_e7.BasketQuery(
            invoice_id="Q1", target="10003", context=("10001", "10002")
        )
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e9.run_e9_core(
                catalog_dataset=ds,
                queries=[q_cancel],
                levels=2,
                codebook_sizes=(2,),
                seeds=(0,),
                max_iter=3,
                beam_width=4,
                num_results=2,
                ks=(5, 10),
            )

        # Empty context -> must abort (Rule 4)
        q_empty = run_e7.BasketQuery(invoice_id="Q2", target="10003", context=())
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e9.run_e9_core(
                catalog_dataset=ds,
                queries=[q_empty],
                levels=2,
                codebook_sizes=(2,),
                seeds=(0,),
                max_iter=3,
                beam_width=4,
                num_results=2,
                ks=(5, 10),
            )

        # Non-finite vector in context -> must abort (Rule 4)
        mat_nan = np.array(
            [[float("nan"), 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e9.run_e8.build_e8_query_vectors(
                [q_cancel], {"10001": 0, "10002": 1, "10003": 2}, mat_nan
            )

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_end_to_end_synthetic_hybrid_cache_cce_and_aggregate_only_json(self) -> None:
        import numpy as np

        run_e9 = _load_run_e9_module()
        run_e7 = _load_run_e7_module()

        rng = np.random.default_rng(42)
        n_items = 36
        text_dim = 12
        collab_dim = 4
        stock_codes = [f"900{i:04d}A" for i in range(n_items)]

        # 4 synthetic clusters with coherent text and collaborative blocks
        t_centers = rng.normal(size=(4, text_dim))
        c_centers = rng.normal(size=(4, collab_dim))
        t_vecs = []
        c_vecs = []
        for i in range(n_items):
            cl = i // 9
            t_vecs.append(tuple((t_centers[cl] + 0.15 * rng.normal(size=text_dim)).tolist()))
            c_vecs.append(tuple((c_centers[cl] + 0.15 * rng.normal(size=collab_dim)).tolist()))

        text_ds = Dataset(
            item_ids=stock_codes, vectors=t_vecs, source="syn_text", has_explicit_ids=True
        )
        collab_ds = Dataset(
            item_ids=stock_codes, vectors=c_vecs, source="syn_collab", has_explicit_ids=True
        )

        queries = []
        for q_idx in range(12):
            base = (q_idx % 4) * 9
            basket = stock_codes[base : base + 4]
            queries.append(
                run_e7.BasketQuery(
                    invoice_id=f"SYNINV{q_idx:03d}",
                    target=basket[0],
                    context=tuple(basket[1:]),
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            h_ds1, info1 = run_e9.build_or_load_hybrid_vectors(
                text_dataset=text_ds,
                collab_dataset=collab_ds,
                catalog_fingerprint_sha256="cat_fp_syn",
                collab_fingerprint_sha256="col_fp_syn",
                text_npy_sha256="t_sha_syn",
                collab_npy_sha256="c_sha_syn",
                vector_cache_dir=cache_dir,
                expected_n_items=n_items,
                text_dim=text_dim,
                collab_dim=collab_dim,
            )
            self.assertFalse(info1["reused_cache"])
            self.assertEqual(info1["shape"], [n_items, text_dim + collab_dim])
            self.assertEqual(info1["dtype"], "float32")
            self.assertTrue(info1["all_finite"])
            self.assertTrue(info1["l2_normalized"])
            self.assertAlmostEqual(
                info1["block_energy_diagnostics"]["text_block_mean_energy"], 0.5, places=5
            )
            self.assertAlmostEqual(
                info1["block_energy_diagnostics"]["collab_block_mean_energy"], 0.5, places=5
            )

            # Second call reuses the float32 cache and returns identical vectors
            h_ds2, info2 = run_e9.build_or_load_hybrid_vectors(
                text_dataset=text_ds,
                collab_dataset=collab_ds,
                catalog_fingerprint_sha256="cat_fp_syn",
                collab_fingerprint_sha256="col_fp_syn",
                text_npy_sha256="t_sha_syn",
                collab_npy_sha256="c_sha_syn",
                vector_cache_dir=cache_dir,
                expected_n_items=n_items,
                text_dim=text_dim,
                collab_dim=collab_dim,
            )
            self.assertTrue(info2["reused_cache"])
            self.assertEqual(info1["sha256"], info2["sha256"])
            self.assertEqual(h_ds1.vectors, h_ds2.vectors)

            core = run_e9.run_e9_core(
                catalog_dataset=h_ds2,
                queries=queries,
                levels=3,
                codebook_sizes=(2, 4),
                seeds=(0, 1),
                max_iter=5,
                beam_width=10,
                num_results=10,
                ks=(5, 10),
                primary_k=10,
            )

            repo_root = Path(__file__).resolve().parent.parent
            reused_baselines, ref_hashes = run_e9.load_reused_e7_e8_baselines(
                e7_results_path=repo_root
                / "experiments"
                / "results"
                / "e7_online_retail_ii.json",
                e8_results_path=repo_root
                / "experiments"
                / "results"
                / "e8_online_retail_ii_collab.json",
            )

            # Verify per-query context-excluded CCE metrics are well-formed
            for cb_key in ("2", "4"):
                agg = core["methods"]["hybrid_rkmeans_constrained"]["aggregates"][cb_key]
                for k_key in ("5", "10"):
                    m = agg["per_k"][k_key]
                    self.assertGreaterEqual(m["item_hit"]["mean"], 0.0)
                    self.assertLessEqual(m["item_hit"]["mean"], 1.0)
                    self.assertGreaterEqual(m["sid_hit"]["mean"], m["item_hit"]["mean"] - 1e-12)
                    self.assertEqual(m["duplicate_prediction_rate"]["mean"], 0.0)

            payload = {
                "schema_version": 1,
                "experiment": "E9",
                "status": "completed",
                "hashes": {
                    **ref_hashes,
                    "hybrid_vectors_npy": info2,
                },
                "methods": core["methods"],
                "reused_single_signal_baselines": reused_baselines,
                "hypothesis": core["hypothesis"],
                "runtimes_ms": core["stage_runtimes_ms"],
                "bug_fix_log": [],
                "limitations": run_e9.E9_LIMITATIONS,
            }
            encoded = json.dumps(payload)
            decoded = json.loads(encoded)
            self.assertIn(decoded["hypothesis"]["verdict"], ("SUPPORTED", "FALSIFIED"))
            self.assertEqual(decoded["bug_fix_log"], [])
            self.assertNotIn("SYNINV000", encoded)
            self.assertNotIn("9000000A", encoded)


if __name__ == "__main__":
    unittest.main()
