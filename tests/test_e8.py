"""Synthetic unit and integration tests for preregistered experiment E8 (experiments/run_e8.py).

Strictly offline and synthetic: no real cached dataset files, no network access,
and no real collaborative statistics computed.
"""

from __future__ import annotations

import contextlib
import datetime
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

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


def _load_run_e8_module():
    return _load_module("run_e8_script", "experiments/run_e8.py")


def _load_run_e7_module():
    return _load_module("run_e7_script", "experiments/run_e7.py")


def _load_make_e8_svg_module():
    return _load_module("make_e8_svg_script", "experiments/make_e8_svg.py")


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _col_letter(idx: int) -> str:
    out = ""
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def _build_synthetic_xlsx_bytes(
    sheets: list[tuple[str, list[list[tuple[str, str] | None]]]],
) -> io.BytesIO:
    """Build a minimal valid in-memory .xlsx archive using stdlib zipfile + XML."""
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def _intern(s: str) -> int:
        if s not in ss_index:
            ss_index[s] = len(shared_strings)
            shared_strings.append(s)
        return ss_index[s]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        sheet_entries = []
        rel_entries = []
        for s_idx, (sheet_name, rows) in enumerate(sheets, start=1):
            rid = f"rId{s_idx}"
            target = f"worksheets/sheet{s_idx}.xml"
            sheet_entries.append(
                f'<sheet name="{_xml_escape(sheet_name)}" sheetId="{s_idx}" r:id="{rid}"/>'
            )
            rel_entries.append(
                f'<Relationship Id="{rid}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="{target}"/>'
            )
            row_xml_parts: list[str] = []
            for r_idx, row in enumerate(rows, start=1):
                cell_parts: list[str] = []
                for c_idx, cell in enumerate(row):
                    if cell is None:
                        continue
                    mode, val = cell
                    ref = f"{_col_letter(c_idx)}{r_idx}"
                    if mode == "s":
                        si = _intern(val)
                        cell_parts.append(f'<c r="{ref}" t="s"><v>{si}</v></c>')
                    elif mode == "inlineStr":
                        cell_parts.append(
                            f'<c r="{ref}" t="inlineStr"><is><t>{_xml_escape(val)}</t></is></c>'
                        )
                    else:
                        cell_parts.append(f'<c r="{ref}"><v>{_xml_escape(val)}</v></c>')
                row_xml_parts.append(f'<row r="{r_idx}">{"".join(cell_parts)}</row>')

            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
                "</worksheet>"
            )
            zf.writestr(f"xl/{target}", sheet_xml.encode("utf-8"))

        wb_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(sheet_entries)}</sheets>'
            "</workbook>"
        )
        zf.writestr("xl/workbook.xml", wb_xml.encode("utf-8"))

        rels_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rel_entries)}'
            "</Relationships>"
        )
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml.encode("utf-8"))

        si_xml = "".join(f"<si><t>{_xml_escape(s)}</t></si>" for s in shared_strings)
        ss_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            f'count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">'
            f"{si_xml}</sst>"
        )
        zf.writestr("xl/sharedStrings.xml", ss_xml.encode("utf-8"))

    buf.seek(0)
    return buf


def _excel_serial(dt: datetime.datetime) -> str:
    delta = dt - datetime.datetime(1899, 12, 30, 0, 0, 0)
    return f"{delta.days + delta.seconds / 86400.0:.8f}"


class TestE8ProtocolAbortsAndVerdicts(unittest.TestCase):
    def test_preregistered_constants_match_e8_protocol(self) -> None:
        run_e8 = _load_run_e8_module()
        self.assertEqual(run_e8.E8_ZIP_EXPECTED_BYTES, 45_622_418)
        self.assertEqual(
            run_e8.E8_ZIP_EXPECTED_SHA256,
            "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
        )
        self.assertEqual(run_e8.E8_XLSX_EXPECTED_BYTES, 45_622_278)
        self.assertEqual(
            run_e8.E8_XLSX_EXPECTED_SHA256,
            "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980",
        )
        self.assertEqual(run_e8.E8_EXPECTED_N_CATALOG, 4230)
        self.assertEqual(run_e8.E8_EXPECTED_N_ELIGIBLE, 1437)
        self.assertEqual(run_e8.E8_EXPECTED_N_QUERIES, 500)
        self.assertEqual(
            run_e8.E8_EXPECTED_CATALOG_FINGERPRINT_SHA256,
            "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8",
        )
        self.assertEqual(run_e8.E8_EMBEDDING_DIM, 128)
        self.assertEqual(run_e8.E8_NORM_TOLERANCE, 0.001)
        self.assertEqual(run_e8.E8_LEVELS, 3)
        self.assertEqual(run_e8.E8_CODEBOOK_SIZES, (12, 24))
        self.assertEqual(run_e8.E8_SEEDS, (0, 1, 2))
        self.assertEqual(run_e8.E8_MAX_ITER, 20)
        self.assertEqual(run_e8.E8_BEAM_WIDTH, 16)
        self.assertEqual(run_e8.E8_NUM_RESULTS, 10)
        self.assertEqual(run_e8.E8_KS, (5, 10))
        self.assertEqual(run_e8.E8_PRIMARY_K, 10)
        self.assertEqual(run_e8.E8_REF_E7_EXACT_HIT10, 0.202)
        self.assertEqual(run_e8.E8_REF_E7_RK24_HIT10, 0.06423583268583268)

    def test_e7_alignment_mismatch_aborts(self) -> None:
        run_e8 = _load_run_e8_module()
        run_e7 = _load_run_e7_module()
        codes = ["10001", "10002", "10003"]
        descs = ["RED MUG", "BLUE CUP", "GREEN PLATE"]
        expected_fp = run_e7.compute_catalog_fingerprint(
            codes,
            descs,
            model_onnx_sha256=run_e8.E8_FINGERPRINT_MODEL_ONNX_SHA256,
            tokenizer_json_sha256=run_e8.E8_FINGERPRINT_TOKENIZER_JSON_SHA256,
            max_seq_length=run_e8.E8_FINGERPRINT_MAX_SEQ_LENGTH,
        )

        # Exact match passes
        got_fp = run_e8.verify_e7_alignment(
            catalog_stock_codes=codes,
            catalog_descriptions=descs,
            n_eligible_test_invoices=10,
            n_queries_selected=5,
            expected_n_catalog=3,
            expected_n_eligible=10,
            expected_n_queries=5,
            expected_catalog_fingerprint_sha256=expected_fp,
        )
        self.assertEqual(got_fp, expected_fp)

        # n_catalog mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e8.verify_e7_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                n_eligible_test_invoices=10,
                n_queries_selected=5,
                expected_n_catalog=4,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_catalog_fingerprint_sha256=expected_fp,
            )

        # n_eligible mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e8.verify_e7_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                n_eligible_test_invoices=9,
                n_queries_selected=5,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_catalog_fingerprint_sha256=expected_fp,
            )

        # n_queries mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e8.verify_e7_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=descs,
                n_eligible_test_invoices=10,
                n_queries_selected=4,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_catalog_fingerprint_sha256=expected_fp,
            )

        # fingerprint mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 2"):
            run_e8.verify_e7_alignment(
                catalog_stock_codes=codes,
                catalog_descriptions=["RED MUG", "BLUE CUP", "DIFFERENT DESC"],
                n_eligible_test_invoices=10,
                n_queries_selected=5,
                expected_n_catalog=3,
                expected_n_eligible=10,
                expected_n_queries=5,
                expected_catalog_fingerprint_sha256=expected_fp,
            )

    def test_source_integrity_abort_on_corrupted_zip_cli(self) -> None:
        run_e8 = _load_run_e8_module()
        repo_root = Path(__file__).resolve().parent.parent
        e7_json = repo_root / "experiments" / "results" / "e7_online_retail_ii.json"
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "bad.zip"
            bad_zip.write_bytes(b"corrupted-zip-bytes")
            out_path = Path(tmp) / "e8_out.json"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = run_e8.main(
                    [
                        "--zip-path",
                        str(bad_zip),
                        "--e7-results",
                        str(e7_json),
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
        run_e8 = _load_run_e8_module()
        ref_exact = 0.202
        ref_rk24 = 0.06423583268583268

        # Both strictly greater -> SUPPORTED
        sup = run_e8.evaluate_e8_hypothesis(
            h_collab_exact=0.25, h_collab_rk24=0.10
        )
        self.assertEqual(sup["verdict"], "SUPPORTED")
        self.assertTrue(sup["beats_e7_exact"])
        self.assertTrue(sup["beats_e7_rk24"])
        self.assertAlmostEqual(
            sup["descriptive_retention_ratio_vs_collab_exact"], 0.40, places=12
        )

        # Exact equal -> FALSIFIED
        eq_exact = run_e8.evaluate_e8_hypothesis(
            h_collab_exact=ref_exact, h_collab_rk24=0.10
        )
        self.assertEqual(eq_exact["verdict"], "FALSIFIED")
        self.assertFalse(eq_exact["beats_e7_exact"])
        self.assertTrue(eq_exact["beats_e7_rk24"])

        # RK24 equal -> FALSIFIED
        eq_rk24 = run_e8.evaluate_e8_hypothesis(
            h_collab_exact=0.30, h_collab_rk24=ref_rk24
        )
        self.assertEqual(eq_rk24["verdict"], "FALSIFIED")
        self.assertTrue(eq_rk24["beats_e7_exact"])
        self.assertFalse(eq_rk24["beats_e7_rk24"])

        # Both equal -> FALSIFIED
        eq_both = run_e8.evaluate_e8_hypothesis(
            h_collab_exact=ref_exact, h_collab_rk24=ref_rk24
        )
        self.assertEqual(eq_both["verdict"], "FALSIFIED")

        # Both lower -> FALSIFIED
        low = run_e8.evaluate_e8_hypothesis(
            h_collab_exact=0.10, h_collab_rk24=0.02
        )
        self.assertEqual(low["verdict"], "FALSIFIED")

    def test_e8_parser_matches_e7_parser_and_extracts_train_incidence(self) -> None:
        run_e8 = _load_run_e8_module()
        run_e7 = _load_run_e7_module()
        train_dt = _excel_serial(datetime.datetime(2011, 5, 10, 12, 0, 0))
        test_dt = _excel_serial(datetime.datetime(2011, 10, 15, 9, 0, 0))

        header = [
            ("s", "Invoice"),
            ("s", "StockCode"),
            ("s", "Description"),
            ("s", "Quantity"),
            ("s", "InvoiceDate"),
            ("s", "Price"),
        ]
        rows = [header]
        # 5 train invoices with catalog items 10001, 10002, 10003 (+ rare 20001 in inv 1)
        for i in range(1, 6):
            inv = ("s", f"50000{i}")
            rows.append([inv, ("s", "10001"), ("s", "CUP"), ("n", "1"), ("n", train_dt), ("n", "1.0")])
            rows.append([inv, ("s", "10002"), ("s", "MUG"), ("n", "2"), ("n", train_dt), ("n", "2.0")])
            rows.append([inv, ("s", "10003"), ("s", "BOWL"), ("n", "1"), ("n", train_dt), ("n", "3.0")])
        rows.append([("s", "500001"), ("s", "20001"), ("s", "RARE"), ("n", "1"), ("n", train_dt), ("n", "1.0")])
        # Train invoice containing ONLY non-catalog item 20001 (must not enter incidence X)
        rows.append([("s", "500099"), ("s", "20001"), ("s", "RARE"), ("n", "1"), ("n", train_dt), ("n", "1.0")])
        # Eligible test invoice
        rows.append([("s", "600001"), ("s", "10001"), ("s", "CUP"), ("n", "1"), ("n", test_dt), ("n", "1.0")])
        rows.append([("s", "600001"), ("s", "10002"), ("s", "MUG"), ("n", "1"), ("n", test_dt), ("n", "2.0")])
        rows.append([("s", "600001"), ("s", "10003"), ("s", "BOWL"), ("n", "1"), ("n", test_dt), ("n", "3.0")])

        xlsx_bytes = _build_synthetic_xlsx_bytes([("Sheet1", rows)]).getvalue()
        prep_e7 = run_e7.parse_and_prepare_xlsx_stream(io.BytesIO(xlsx_bytes))
        prep_e8 = run_e8.parse_and_prepare_e8_xlsx_stream(io.BytesIO(xlsx_bytes))

        self.assertEqual(prep_e8.catalog_stock_codes, prep_e7.catalog_stock_codes)
        self.assertEqual(prep_e8.catalog_descriptions, prep_e7.catalog_descriptions)
        self.assertEqual(prep_e8.train_invoice_counts, prep_e7.train_invoice_counts)
        self.assertEqual(prep_e8.test_eligible_invoices, prep_e7.test_eligible_invoices)
        # 5 train invoices enter incidence (500099 has 0 catalog items, excluded)
        self.assertEqual(len(prep_e8.train_catalog_invoices), 5)
        self.assertEqual(prep_e8.cleaning_stats["train_invoices_in_incidence"], 5)
        self.assertEqual(prep_e8.cleaning_stats["train_distinct_invoices"], 6)

    def test_load_reused_e7_baselines_labels_reused_from_e7(self) -> None:
        run_e8 = _load_run_e8_module()
        repo_root = Path(__file__).resolve().parent.parent
        e7_json = repo_root / "experiments" / "results" / "e7_online_retail_ii.json"
        baselines, meta = run_e8.load_reused_e7_baselines(e7_json)
        self.assertTrue(baselines["reused_from_e7"])
        self.assertEqual(baselines["source_label"], "reused_from_e7")
        self.assertEqual(baselines["exact_cosine"]["source_label"], "reused_from_e7")
        self.assertEqual(baselines["train_popularity"]["source_label"], "reused_from_e7")
        self.assertEqual(baselines["rkmeans_constrained"]["source_label"], "reused_from_e7")
        self.assertEqual(baselines["exact_cosine"]["per_k"]["10"]["item_hit"], 0.202)
        self.assertEqual(
            baselines["rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]["item_hit"]["mean"],
            0.06423583268583268,
        )
        self.assertTrue(meta["reused_from_e7"])
        self.assertEqual(len(meta["sha256"]), 64)


class TestE8CollaborativeMathAndEndToEnd(unittest.TestCase):
    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_incidence_weighting_and_blocked_gram_equivalence(self) -> None:
        import numpy as np

        run_e8 = _load_run_e8_module()
        catalog = ["10001", "10002", "10003", "10004"]
        # Includes duplicate item in invoice, non-catalog item "99999", and empty-catalog invoice
        invoices = [
            ("10001", "10002", "10002", "99999"),  # m_j = 2 -> 1/sqrt(2)
            ("10001", "10002", "10003", "10004"),  # m_j = 4 -> 1/2
            ("10003",),  # m_j = 1 -> 1.0
            ("99999",),  # m_j = 0 -> excluded
        ]
        x_mat = run_e8.build_weighted_incidence_matrix(catalog, invoices)
        self.assertEqual(x_mat.dtype, np.float64)
        self.assertEqual(x_mat.shape, (4, 3))
        self.assertAlmostEqual(x_mat[0, 0], 1.0 / math.sqrt(2.0), places=15)
        self.assertAlmostEqual(x_mat[1, 0], 1.0 / math.sqrt(2.0), places=15)
        self.assertEqual(x_mat[2, 0], 0.0)
        self.assertAlmostEqual(x_mat[0, 1], 0.5, places=15)
        self.assertAlmostEqual(x_mat[2, 2], 1.0, places=15)

        g_direct = x_mat @ x_mat.T
        g_blocked, n_used = run_e8.build_collaborative_gram_matrix(
            catalog, invoices, block_size=1
        )
        self.assertEqual(n_used, 3)
        self.assertTrue(np.allclose(g_blocked, g_direct, atol=1e-15, rtol=0.0))
        self.assertTrue(np.array_equal(g_blocked, g_blocked.T))
        # Trace of G equals number of invoices with m_j >= 1
        self.assertAlmostEqual(float(np.trace(g_blocked)), 3.0, places=14)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_hand_checkable_gram_eigendecomposition_and_vectors(self) -> None:
        import numpy as np

        run_e8 = _load_run_e8_module()
        # Block 1 ({A, B}): 4x{A,B}, 2x{A}, 2x{B} => G1 = [[4, 2], [2, 4]] -> eigvals 6, 2
        # Block 2 ({C, D}): 2x{C,D}, 1x{C}, 1x{D} => G2 = [[2, 1], [1, 2]] -> eigvals 3, 1
        # All 4 eigenvalues {6, 3, 2, 1} are strictly distinct; trace(G) = 12.
        catalog = ["10001", "10002", "10003", "10004"]
        invoices = (
            [("10001", "10002")] * 4
            + [("10001",)] * 2
            + [("10002",)] * 2
            + [("10003", "10004")] * 2
            + [("10003",)]
            + [("10004",)]
        )
        g_mat, n_used = run_e8.build_collaborative_gram_matrix(catalog, invoices)
        self.assertEqual(n_used, 12)
        expected_g = np.array(
            [
                [4.0, 2.0, 0.0, 0.0],
                [2.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 1.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        self.assertTrue(np.allclose(g_mat, expected_g, atol=1e-14))

        e_f32, eig_summary, norm_diag = run_e8.compute_collaborative_vectors_from_gram(
            g_mat, embedding_dim=3
        )
        self.assertEqual(e_f32.dtype, np.float32)
        self.assertEqual(e_f32.shape, (4, 3))
        self.assertTrue(norm_diag["all_finite"])
        self.assertTrue(norm_diag["l2_normalized"])
        self.assertLessEqual(norm_diag["max_abs_norm_error"], 1e-6)

        # Analytical unit vectors for top d=3 eigenpairs (6, 3, 2):
        # Row 0: [sqrt(3)/2, 0,  1/2]
        # Row 1: [sqrt(3)/2, 0, -1/2]
        # Row 2: [0, 1, 0]
        # Row 3: [0, 1, 0]
        expected_vecs = np.array(
            [
                [math.sqrt(3.0) / 2.0, 0.0, 0.5],
                [math.sqrt(3.0) / 2.0, 0.0, -0.5],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        self.assertTrue(np.allclose(e_f32, expected_vecs, atol=1e-6))

        self.assertAlmostEqual(eig_summary["top_eigenvalue"], 6.0, places=12)
        self.assertAlmostEqual(eig_summary["last_selected_eigenvalue"], 2.0, places=12)
        self.assertAlmostEqual(eig_summary["clipped_top_eigenvalue_sum"], 11.0, places=12)
        self.assertAlmostEqual(eig_summary["total_gram_trace"], 12.0, places=12)
        self.assertAlmostEqual(eig_summary["captured_trace_fraction"], 11.0 / 12.0, places=12)
        self.assertEqual(eig_summary["n_negative_eigenvalues_clipped"], 0)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_sign_canonicalization_and_tie_breaking(self) -> None:
        import numpy as np

        run_e8 = _load_run_e8_module()
        vecs = np.array(
            [
                [-0.8, 0.8, -0.5, 0.5],
                [0.2, -0.2, 0.5, -0.5],
                [0.1, 0.1, 0.1, 0.1],
            ],
            dtype=np.float64,
        )
        canon = run_e8.canonicalize_eigenvector_signs(vecs)
        # Col 0: unique max abs at row 0 (-0.8) -> flipped
        self.assertTrue(np.allclose(canon[:, 0], [0.8, -0.2, -0.1]))
        # Col 1: unique max abs at row 0 (+0.8) -> unchanged
        self.assertTrue(np.allclose(canon[:, 1], [0.8, -0.2, 0.1]))
        # Col 2: exact tie at rows 0 and 1 (|-0.5| == |+0.5|) -> smallest index 0 made positive
        self.assertTrue(np.allclose(canon[:, 2], [0.5, -0.5, -0.1]))
        # Col 3: exact tie at rows 0 and 1 (|+0.5| == |-0.5|) -> smallest index 0 already positive
        self.assertTrue(np.allclose(canon[:, 3], [0.5, -0.5, 0.1]))

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_negative_eigenvalue_clipping(self) -> None:
        import numpy as np

        run_e8 = _load_run_e8_module()
        # Construct symmetric 3x3 matrix with eigenvalues (4.0, 1.0, -0.25)
        # using an orthogonal basis where every row has positive projection on positive modes.
        q_mat = np.array(
            [
                [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
                [1.0 / math.sqrt(3.0), -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
                [1.0 / math.sqrt(3.0), 0.0, -2.0 / math.sqrt(6.0)],
            ],
            dtype=np.float64,
        )
        g_neg = q_mat @ np.diag([4.0, 1.0, -0.25]) @ q_mat.T
        g_neg = 0.5 * (g_neg + g_neg.T)

        e_f32, eig_summary, norm_diag = run_e8.compute_collaborative_vectors_from_gram(
            g_neg, embedding_dim=3
        )
        self.assertTrue(norm_diag["all_finite"])
        self.assertEqual(eig_summary["n_negative_eigenvalues_clipped"], 1)
        self.assertAlmostEqual(eig_summary["last_selected_eigenvalue"], -0.25, places=12)
        self.assertAlmostEqual(eig_summary["clipped_top_eigenvalue_sum"], 5.0, places=12)
        # Clipped 3rd column must be exactly 0.0
        self.assertTrue(np.allclose(e_f32[:, 2], 0.0, atol=1e-7))

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_zero_norm_and_non_finite_row_aborts(self) -> None:
        import numpy as np

        run_e8 = _load_run_e8_module()

        # Zero-norm row directly in E_raw
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e8.validate_and_normalize_raw_vectors(
                np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
            )

        # NaN row in E_raw
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e8.validate_and_normalize_raw_vectors(
                np.array([[1.0, 0.0], [float("nan"), 1.0]], dtype=np.float64)
            )

        # Inf row in E_raw
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e8.validate_and_normalize_raw_vectors(
                np.array([[1.0, 0.0], [float("inf"), 1.0]], dtype=np.float64)
            )

        # Isolated item with zero Gram row triggers Rule 3 via eigendecomposition
        g_zero_row = np.array(
            [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
        )
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e8.compute_collaborative_vectors_from_gram(g_zero_row, embedding_dim=2)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_zero_norm_and_non_finite_query_aborts(self) -> None:
        import numpy as np

        run_e8 = _load_run_e8_module()
        run_e7 = _load_run_e7_module()
        item_to_idx = {"10001": 0, "10002": 1, "10003": 2}
        # Opposite context vectors sum to exact zero -> must abort (Rule 4)
        mat = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        q_cancel = run_e7.BasketQuery(
            invoice_id="Q1", target="10003", context=("10001", "10002")
        )
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e8.build_e8_query_vectors([q_cancel], item_to_idx, mat)

        # Non-finite vector in context -> must abort (Rule 4)
        mat_nan = np.array([[float("nan"), 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e8.build_e8_query_vectors([q_cancel], item_to_idx, mat_nan)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_end_to_end_synthetic_cache_cce_and_aggregate_only_json(self) -> None:
        run_e8 = _load_run_e8_module()
        run_e7 = _load_run_e7_module()

        # Build 36 catalog items in 4 co-occurring clusters of 9 items
        n_items = 36
        stock_codes = [f"{10000 + i}" for i in range(n_items)]
        train_invoices: list[tuple[str, ...]] = []
        for cluster in range(4):
            base = cluster * 9
            cluster_items = stock_codes[base : base + 9]
            # Strong within-cluster co-occurrence plus individual item support
            for offset in range(9):
                basket = tuple(
                    sorted(cluster_items[(offset + j) % 9] for j in range(4))
                )
                train_invoices.append(basket)
                train_invoices.append(basket)
                train_invoices.append((cluster_items[offset],))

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
            ds1, info1, eig1, _rt1 = run_e8.compute_or_load_collaborative_vectors(
                catalog_stock_codes=stock_codes,
                train_catalog_invoices=train_invoices,
                vector_cache_dir=cache_dir,
                embedding_dim=8,
            )
            self.assertFalse(info1["reused_cache"])
            self.assertEqual(info1["shape"], [n_items, 8])
            self.assertEqual(info1["dtype"], "float32")
            self.assertTrue(info1["all_finite"])
            self.assertTrue(info1["l2_normalized"])

            # Second call reuses the float32 cache and returns identical vectors & eig summary
            ds2, info2, eig2, _rt2 = run_e8.compute_or_load_collaborative_vectors(
                catalog_stock_codes=stock_codes,
                train_catalog_invoices=train_invoices,
                vector_cache_dir=cache_dir,
                embedding_dim=8,
            )
            self.assertTrue(info2["reused_cache"])
            self.assertEqual(info1["npy_sha256"], info2["npy_sha256"])
            self.assertEqual(eig1, eig2)
            self.assertEqual(ds1.vectors, ds2.vectors)

            core = run_e8.run_e8_core(
                catalog_dataset=ds2,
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
            e7_json = repo_root / "experiments" / "results" / "e7_online_retail_ii.json"
            reused_e7, e7_meta = run_e8.load_reused_e7_baselines(e7_json)

            # Assemble aggregate-only output shape and verify no IDs/per-query rows leak
            payload = {
                "schema_version": 1,
                "experiment": "E8",
                "status": "completed",
                "hashes": {
                    "e7_reference_json": e7_meta,
                    "collab_vectors_npy": info2,
                },
                "collaborative_vectors": {
                    "eigenvalue_summary": eig2,
                },
                "methods": core["methods"],
                "reused_e7_baselines": reused_e7,
                "hypothesis": core["hypothesis"],
                "runtimes_ms": core["stage_runtimes_ms"],
                "bug_fix_log": [],
                "limitations": run_e8.E8_LIMITATIONS,
            }
            encoded = json.dumps(payload)
            decoded = json.loads(encoded)

            self.assertIn(decoded["hypothesis"]["verdict"], ("SUPPORTED", "FALSIFIED"))
            self.assertEqual(decoded["reused_e7_baselines"]["source_label"], "reused_from_e7")
            self.assertEqual(decoded["bug_fix_log"], [])
            # No invoice IDs or stock codes leaked
            self.assertNotIn("SYNINV000", encoded)
            self.assertNotIn("10000", encoded)
            self.assertNotIn("per_query", encoded)

            for cb_key in ("2", "4"):
                runs = decoded["methods"]["collab_rkmeans_constrained"][
                    "per_k_codebook_runs"
                ][cb_key]
                self.assertEqual(len(runs), 2)
                for run in runs:
                    for cutoff in ("5", "10"):
                        self.assertEqual(
                            run["per_k"][cutoff]["duplicate_prediction_rate"], 0.0
                        )


class TestE8VisualAndDocsConsistency(unittest.TestCase):
    def test_make_e8_svg_regenerates_valid_xml_from_json(self) -> None:
        make_e8_svg = _load_make_e8_svg_module()
        repo_root = Path(__file__).resolve().parent.parent
        json_path = repo_root / "experiments" / "results" / "e8_online_retail_ii_collab.json"
        committed_svg_path = repo_root / "examples" / "e8-collab-retail.svg"
        self.assertTrue(json_path.exists())
        self.assertTrue(committed_svg_path.exists())

        data = json.loads(json_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "e8_a.svg"
            out_b = Path(tmp) / "e8_b.svg"
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc_a = make_e8_svg.main(["--input", str(json_path), "--output", str(out_a)])
                rc_b = make_e8_svg.main(["--input", str(json_path), "--output", str(out_b)])
            self.assertEqual(rc_a, 0)
            self.assertEqual(rc_b, 0)

            svg_a = out_a.read_text(encoding="utf-8")
            svg_b = out_b.read_text(encoding="utf-8")
            self.assertEqual(svg_a, svg_b)
            self.assertEqual(svg_a, committed_svg_path.read_text(encoding="utf-8"))

            root = ET.fromstring(svg_a)
            ns = "{http://www.w3.org/2000/svg}"
            self.assertEqual(root.tag, f"{ns}svg")
            self.assertEqual(root.attrib.get("role"), "img")
            self.assertEqual(root.attrib.get("aria-labelledby"), "e8-title e8-desc")
            title_el = root.find(f"{ns}title")
            desc_el = root.find(f"{ns}desc")
            self.assertIsNotNone(title_el)
            self.assertIsNotNone(desc_el)
            self.assertTrue(bool(title_el.text and title_el.text.strip()))
            self.assertTrue(bool(desc_el.text and desc_el.text.strip()))

            lower_svg = svg_a.lower()
            self.assertNotIn("<script", lower_svg)
            self.assertNotIn("<image", lower_svg)
            self.assertNotIn("https://", lower_svg)
            self.assertNotIn("@import", lower_svg)

            hyp = data["hypothesis"]
            e8_rk = data["methods"]["collab_rkmeans_constrained"]["aggregates"]
            e8_k24_10 = e8_rk["24"]["per_k"]["10"]
            e8_k12_10 = e8_rk["12"]["per_k"]["10"]
            e7_rk = data["reused_e7_baselines"]["rkmeans_constrained"]["aggregates"]
            e7_k24_10 = e7_rk["24"]["per_k"]["10"]
            e7_k12_10 = e7_rk["12"]["per_k"]["10"]
            e7_pop_10 = data["reused_e7_baselines"]["train_popularity"]["per_k"]["10"]

            expected_svg_snippets = [
                str(hyp["verdict"]).upper(),
                f"{hyp['H_collab_exact']:.4f}",
                f"{hyp['H_e7_exact']:.4f}",
                f"{hyp['H_collab_rk24']:.4f}",
                f"{hyp['H_e7_rk24']:.4f}",
                f"{e7_pop_10['item_hit']:.4f}",
                f"{e8_k24_10['item_hit']['mean']:.4f} ± {e8_k24_10['item_hit']['std']:.4f}",
                f"{e8_k12_10['item_hit']['mean']:.4f} ± {e8_k12_10['item_hit']['std']:.4f}",
                f"{e7_k24_10['item_hit']['mean']:.4f} ± {e7_k24_10['item_hit']['std']:.4f}",
                f"{e7_k12_10['item_hit']['mean']:.4f} ± {e7_k12_10['item_hit']['std']:.4f}",
                f"SID: {e8_k24_10['sid_hit']['mean']:.4f}",
                f"SID: {e8_k12_10['sid_hit']['mean']:.4f}",
                f"SID: {e7_k24_10['sid_hit']['mean']:.4f}",
                f"SID: {e7_k12_10['sid_hit']['mean']:.4f}",
                f"{hyp['descriptive_retention_ratio_vs_collab_exact'] * 100:.1f}%",
                "Zero-parameter scorer (not seq2seq)",
                "unmatched dim",
                "1 UK wholesale corpus",
                f"{data['cleaning_and_split']['n_queries_selected']} queries",
                "UCI Online Retail II (CC BY 4.0)",
                "Zhang et al.",
                "arXiv:2605.25330v2",
            ]
            for snippet in expected_svg_snippets:
                with self.subTest(svg_snippet=snippet):
                    self.assertIn(snippet, svg_a)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc_missing = make_e8_svg.main(
                    ["--input", str(Path(tmp) / "missing.json"), "--output", str(out_a)]
                )
            self.assertEqual(rc_missing, 1)

    def test_docs_e8_numbers_match_results_json(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        data = json.loads(
            (repo_root / "experiments" / "results" / "e8_online_retail_ii_collab.json").read_text(
                encoding="utf-8"
            )
        )
        readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
        exp_readme_text = (repo_root / "experiments" / "README.md").read_text(encoding="utf-8")

        hyp = data["hypothesis"]
        cs = data["cleaning_and_split"]
        eig = data["collaborative_vectors"]["eigenvalue_summary"]
        e8_exact_10 = data["methods"]["collab_exact_cosine"]["per_k"]["10"]
        e8_exact_5 = data["methods"]["collab_exact_cosine"]["per_k"]["5"]
        e8_rk = data["methods"]["collab_rkmeans_constrained"]["aggregates"]
        e8_k24_10 = e8_rk["24"]["per_k"]["10"]
        e8_k12_10 = e8_rk["12"]["per_k"]["10"]
        e8_k24_5 = e8_rk["24"]["per_k"]["5"]
        e8_k12_5 = e8_rk["12"]["per_k"]["5"]
        e8_k24_diag = e8_rk["24"]["diagnostics"]
        e8_k12_diag = e8_rk["12"]["diagnostics"]
        e7_exact_10 = data["reused_e7_baselines"]["exact_cosine"]["per_k"]["10"]
        e7_rk = data["reused_e7_baselines"]["rkmeans_constrained"]["aggregates"]
        e7_k24_10 = e7_rk["24"]["per_k"]["10"]

        readme_snippets = [
            str(hyp["verdict"]).upper(),
            f"{hyp['H_collab_exact']:.4f}",
            f"{hyp['H_e7_exact']:.4f}",
            f"{hyp['H_collab_rk24']:.4f}",
            f"{hyp['H_e7_rk24']:.4f}",
            f"{e8_k12_10['item_hit']['mean']:.4f}",
            f"{e8_k12_10['sid_hit']['mean']:.4f}",
            f"{e8_k24_10['sid_hit']['mean']:.4f}",
            f"{hyp['descriptive_retention_ratio_vs_collab_exact'] * 100:.1f}%",
            "experiments/E8_PROTOCOL.md",
            "experiments/results/e8_online_retail_ii_collab.json",
            "examples/e8-collab-retail.svg",
        ]
        for snippet in readme_snippets:
            with self.subTest(readme_snippet=snippet):
                self.assertIn(snippet, readme_text)

        exp_snippets = [
            "## Preregistered Experiment E8",
            str(hyp["verdict"]).upper(),
            f"{cs['train_invoices_in_incidence']:,}",
            f"N_catalog = {cs['n_catalog']:,}",
            f"{eig['top_eigenvalue']:.4f}",
            f"{eig['last_selected_eigenvalue']:.4f}",
            f"{eig['captured_trace_fraction']:.4f}",
            f"`{e8_exact_10['item_hit']:.4f}`",
            f"`{e8_exact_10['item_ndcg']:.4f}`",
            f"`{e8_exact_5['item_hit']:.4f}`",
            f"`{e8_exact_5['item_ndcg']:.4f}`",
            f"`{e7_exact_10['item_hit']:.4f}`",
            f"`{e8_k24_10['item_hit']['mean']:.4f} ± {e8_k24_10['item_hit']['std']:.4f}`",
            f"`{e8_k24_10['sid_hit']['mean']:.4f} ± {e8_k24_10['sid_hit']['std']:.4f}`",
            f"`{e8_k12_10['item_hit']['mean']:.4f} ± {e8_k12_10['item_hit']['std']:.4f}`",
            f"`{e8_k12_10['sid_hit']['mean']:.4f} ± {e8_k12_10['sid_hit']['std']:.4f}`",
            f"`{e8_k24_5['item_hit']['mean']:.4f} ± {e8_k24_5['item_hit']['std']:.4f}`",
            f"`{e8_k12_5['item_hit']['mean']:.4f} ± {e8_k12_5['item_hit']['std']:.4f}`",
            f"`{e7_k24_10['item_hit']['mean']:.4f} ± {e7_k24_10['item_hit']['std']:.4f}`",
            f"`{e8_k24_diag['pre_suffix_collision_rate']['mean']:.4f} ± {e8_k24_diag['pre_suffix_collision_rate']['std']:.4f}`",
            f"`{e8_k12_diag['pre_suffix_collision_rate']['mean']:.4f} ± {e8_k12_diag['pre_suffix_collision_rate']['std']:.4f}`",
            "reused_from_e7",
            "Zhang et al.",
            "arXiv:2605.25330v2",
            "10.24432/C5CG6D",
            "CC BY 4.0",
        ]
        for snippet in exp_snippets:
            with self.subTest(exp_readme_snippet=snippet):
                self.assertIn(snippet, exp_readme_text)

        html_text = (repo_root / "docs" / "index.html").read_text(encoding="utf-8")
        html_snippets = [
            'id="sec-e8"',
            'href="#sec-e8"',
            str(hyp["verdict"]).upper(),
            f"{hyp['H_collab_exact']:.4f}",
            f"{hyp['H_e7_exact']:.4f}",
            f"{hyp['H_collab_rk24']:.4f}",
            f"{hyp['H_e7_rk24']:.4f}",
            f"{e8_exact_10['item_ndcg']:.4f}",
            f"{e8_k24_10['sid_hit']['mean']:.4f}",
            f"{e8_k24_10['item_ndcg']['mean']:.4f}",
            f"{e8_k24_10['hit_inflation_ratio']['mean']:.4f}",
            f"{e8_k24_diag['pre_suffix_collision_rate']['mean']:.4f}",
            f"{e8_k12_10['item_hit']['mean']:.4f}",
            f"{e8_k12_10['sid_hit']['mean']:.4f}",
            f"{e8_k12_10['item_ndcg']['mean']:.4f}",
            f"{e8_k12_10['hit_inflation_ratio']['mean']:.4f}",
            f"{e8_k12_diag['pre_suffix_collision_rate']['mean']:.4f}",
            f"{hyp['descriptive_retention_ratio_vs_collab_exact'] * 100:.1f}%",
            f"N={cs['n_catalog']:,}",
            f"{cs['n_eligible_test_invoices']:,}",
            f"{cs['train_invoices_in_incidence']:,}",
            "reused_from_e7",
            "descriptive only",
            "experiments/E8_PROTOCOL.md",
            "experiments/results/e8_online_retail_ii_collab.json",
            "examples/e8-collab-retail.svg",
            "experiments/README.md#preregistered-experiment-e8",
            "10.24432/C5CG6D",
            "arXiv:2605.25330v2",
        ]
        for snippet in html_snippets:
            with self.subTest(html_snippet=snippet):
                self.assertIn(snippet, html_text)
        self.assertTrue((repo_root / "examples" / "e8-collab-retail.svg").is_file())


if __name__ == "__main__":
    unittest.main()
