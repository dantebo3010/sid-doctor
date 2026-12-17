"""Synthetic unit and integration tests for preregistered experiment E10 (experiments/run_e10.py).

Strictly offline and synthetic: no real cached dataset files, no network access,
and no real UCI Online Retail II training or outcomes computed.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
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

from sid_doctor.data import Dataset
from sid_doctor.trie import PrefixTrie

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


def _load_run_e10_module():
    return _load_module("run_e10_script", "experiments/run_e10.py")


def _load_make_e10_svg_module():
    return _load_module("make_e10_svg_script", "experiments/make_e10_svg.py")


def _load_run_e8_module():
    return _load_module("run_e8_script", "experiments/run_e8.py")


def _load_run_e7_module():
    return _load_module("run_e7_script", "experiments/run_e7.py")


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


class TestE10ProtocolConstantsAbortsAndVerdicts(unittest.TestCase):
    def test_preregistered_constants_match_e10_protocol(self) -> None:
        run_e10 = _load_run_e10_module()
        self.assertEqual(run_e10.E10_ZIP_EXPECTED_BYTES, 45_622_418)
        self.assertEqual(
            run_e10.E10_ZIP_EXPECTED_SHA256,
            "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
        )
        self.assertEqual(run_e10.E10_XLSX_EXPECTED_BYTES, 45_622_278)
        self.assertEqual(
            run_e10.E10_XLSX_EXPECTED_SHA256,
            "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980",
        )
        self.assertEqual(run_e10.E10_EXPECTED_N_CATALOG, 4230)
        self.assertEqual(run_e10.E10_EXPECTED_N_ELIGIBLE, 1437)
        self.assertEqual(run_e10.E10_EXPECTED_N_QUERIES, 500)
        self.assertEqual(run_e10.E10_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE, 33930)
        self.assertEqual(
            run_e10.E10_EXPECTED_CATALOG_FINGERPRINT_SHA256,
            "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8",
        )
        self.assertEqual(
            run_e10.E10_EXPECTED_COLLAB_FINGERPRINT_SHA256,
            "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320",
        )
        self.assertEqual(run_e10.E10_COLLAB_EXPECTED_BYTES, 2_165_888)
        self.assertEqual(
            run_e10.E10_COLLAB_EXPECTED_SHA256,
            "f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e",
        )
        self.assertEqual(run_e10.E10_EMBEDDING_DIM, 128)
        self.assertEqual(run_e10.E10_NORM_TOLERANCE, 0.001)
        self.assertEqual(run_e10.E10_MAX_TRAIN_PAIRS, 8000)
        self.assertEqual(run_e10.E10_MIN_BASKET_ITEMS, 3)
        self.assertEqual(run_e10.E10_MAX_BASKET_ITEMS, 10)
        self.assertEqual(run_e10.E10_LEVELS, 3)
        self.assertEqual(run_e10.E10_CODEBOOK_SIZE, 24)
        self.assertEqual(run_e10.E10_SEEDS, (0, 1, 2))
        self.assertEqual(run_e10.E10_MAX_ITER, 20)
        self.assertFalse(run_e10.E10_BALANCED)
        self.assertEqual(
            run_e10.E10_EXPECTED_UNIQUE_CATALOG_SIDS,
            {0: 1840, 1: 1790, 2: 1643},
        )
        self.assertEqual(run_e10.E10_HEAD1_DIM, 128)
        self.assertEqual(run_e10.E10_HEAD2_DIM, 152)
        self.assertEqual(run_e10.E10_HEAD3_DIM, 176)
        self.assertEqual(run_e10.E10_TOTAL_PARAMS, 11016)
        self.assertEqual(run_e10.E10_L2_LAMBDA, 1e-4)
        self.assertEqual(run_e10.E10_LEARNING_RATE, 0.5)
        self.assertEqual(run_e10.E10_EPOCHS, 300)
        self.assertEqual(run_e10.E10_NUM_RESULTS, 10)
        self.assertEqual(run_e10.E10_KS, (5, 10))
        self.assertEqual(run_e10.E10_PRIMARY_K, 10)
        self.assertEqual(run_e10.E10_E8_RESULTS_EXPECTED_BYTES, 41_710)
        self.assertEqual(
            run_e10.E10_E8_RESULTS_EXPECTED_SHA256,
            "2914fab925709398eff93b3039a0407a7560db9a2aa03db6d23f0a623cbff02b",
        )
        self.assertEqual(run_e10.E10_REF_E8_RK24_HIT10, 0.12333745175205219)
        self.assertEqual(
            run_e10.DEFAULT_OUTPUT,
            Path("experiments") / "results" / "e10_online_retail_ii_linear_sid.json",
        )

    def test_e8_alignment_and_fingerprint_mismatch_aborts(self) -> None:
        run_e10 = _load_run_e10_module()
        run_e8 = _load_run_e8_module()
        run_e7 = _load_run_e7_module()

        codes = ["10001", "10002", "10003"]
        descs = ["RED MUG", "BLUE CUP", "GREEN PLATE"]
        invoices = [("10001", "10002"), ("10002", "10003"), ("10001", "10003")]

        expected_cat_fp = run_e7.compute_catalog_fingerprint(
            codes,
            descs,
            model_onnx_sha256=run_e10.E10_FINGERPRINT_MODEL_ONNX_SHA256,
            tokenizer_json_sha256=run_e10.E10_FINGERPRINT_TOKENIZER_JSON_SHA256,
            max_seq_length=run_e10.E10_FINGERPRINT_MAX_SEQ_LENGTH,
        )
        expected_collab_fp = run_e8.compute_collab_fingerprint(
            codes,
            invoices,
            embedding_dim=128,
        )

        # Exact match passes
        got_cat_fp, got_collab_fp = run_e10.verify_e8_alignment(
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

        # Each mismatch aborts with Rule 2
        for bad_kwargs in (
            {"expected_n_catalog": 4},
            {"expected_n_eligible": 9},
            {"expected_n_queries": 4},
            {"expected_train_invoices_in_incidence": 2},
            {"catalog_descriptions": ["RED MUG", "BLUE CUP", "CHANGED"]},
            {
                "train_catalog_invoices": [
                    ("10001", "10002"),
                    ("10002", "10003"),
                    ("10001",),
                ]
            },
        ):
            kwargs = {
                "catalog_stock_codes": codes,
                "catalog_descriptions": descs,
                "train_catalog_invoices": invoices,
                "n_eligible_test_invoices": 10,
                "n_queries_selected": 5,
                "expected_n_catalog": 3,
                "expected_n_eligible": 10,
                "expected_n_queries": 5,
                "expected_train_invoices_in_incidence": 3,
                "expected_catalog_fingerprint_sha256": expected_cat_fp,
                "expected_collab_fingerprint_sha256": expected_collab_fp,
                **bad_kwargs,
            }
            with self.assertRaisesRegex(ValueError, "Rule 2"):
                run_e10.verify_e8_alignment(**kwargs)

    def test_reference_e8_baseline_verification_and_aborts(self) -> None:
        run_e10 = _load_run_e10_module()
        repo_root = Path(__file__).resolve().parent.parent
        e8_json = repo_root / "experiments" / "results" / "e8_online_retail_ii_collab.json"

        baseline, meta = run_e10.load_reused_e8_baseline(e8_results_path=e8_json)
        self.assertEqual(baseline["source_label"], "reused_from_e8")
        self.assertTrue(baseline["reused_from_e8"])
        self.assertEqual(meta["observed_bytes"], 41_710)
        self.assertEqual(
            meta["sha256"],
            "2914fab925709398eff93b3039a0407a7560db9a2aa03db6d23f0a623cbff02b",
        )
        self.assertEqual(
            baseline["collab_rkmeans_constrained_k24"]["aggregates"]["per_k"]["10"][
                "item_hit"
            ]["mean"],
            0.12333745175205219,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Missing E8 file aborts (Rule 6)
            with self.assertRaisesRegex(FileNotFoundError, "Rule 6"):
                run_e10.load_reused_e8_baseline(
                    e8_results_path=tmp_dir / "missing_e8.json"
                )

            # Byte size mismatch aborts (Rule 6)
            with self.assertRaisesRegex(ValueError, "Rule 6"):
                run_e10.load_reused_e8_baseline(
                    e8_results_path=e8_json,
                    expected_bytes=41_711,
                )

            # SHA-256 mismatch aborts (Rule 6)
            with self.assertRaisesRegex(ValueError, "Rule 6"):
                run_e10.load_reused_e8_baseline(
                    e8_results_path=e8_json,
                    expected_sha256="0" * 64,
                )

            # Mutated item_hit@10 aborts (Rule 6)
            e8_data = json.loads(e8_json.read_text(encoding="utf-8"))
            e8_data["methods"]["collab_rkmeans_constrained"]["aggregates"]["24"]["per_k"][
                "10"
            ]["item_hit"]["mean"] = 0.15
            bad_path = tmp_dir / "bad_e8.json"
            bad_path.write_text(json.dumps(e8_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Rule 6"):
                run_e10.load_reused_e8_baseline(
                    e8_results_path=bad_path,
                    expected_bytes=None,
                    expected_sha256=None,
                )

    def test_source_integrity_abort_on_corrupted_zip_cli(self) -> None:
        run_e10 = _load_run_e10_module()
        repo_root = Path(__file__).resolve().parent.parent
        e8_json = repo_root / "experiments" / "results" / "e8_online_retail_ii_collab.json"
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "bad.zip"
            bad_zip.write_bytes(b"corrupted-zip-bytes")
            out_path = Path(tmp) / "e10_out.json"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = run_e10.main(
                    [
                        "--zip-path",
                        str(bad_zip),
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

    def test_hypothesis_verdict_strict_inequality_and_equality_falsifies(self) -> None:
        run_e10 = _load_run_e10_module()
        ref = 0.12333745175205219

        # Strictly greater -> SUPPORTED
        sup = run_e10.evaluate_e10_hypothesis(h_trained_rk24=ref + 1e-6)
        self.assertEqual(sup["verdict"], "SUPPORTED")
        self.assertTrue(sup["beats_e8_rk24"])
        self.assertAlmostEqual(sup["delta"], 1e-6, places=15)

        # Exact equality -> FALSIFIED
        eq = run_e10.evaluate_e10_hypothesis(h_trained_rk24=ref)
        self.assertEqual(eq["verdict"], "FALSIFIED")
        self.assertFalse(eq["beats_e8_rk24"])
        self.assertEqual(eq["delta"], 0.0)

        # Strictly lower -> FALSIFIED
        low = run_e10.evaluate_e10_hypothesis(h_trained_rk24=0.10)
        self.assertEqual(low["verdict"], "FALSIFIED")
        self.assertFalse(low["beats_e8_rk24"])
        self.assertAlmostEqual(low["delta"], 0.10 - ref, places=15)

    def test_parse_and_train_pair_selection_filter_hash_cap_and_zero_leakage(self) -> None:
        run_e10 = _load_run_e10_module()
        run_e8 = _load_run_e8_module()

        header = [
            ("s", "Invoice"),
            ("s", "StockCode"),
            ("s", "Description"),
            ("s", "Quantity"),
            ("s", "InvoiceDate"),
            ("s", "Price"),
            ("s", "Customer ID"),
        ]
        train_dt = _excel_serial(datetime.datetime(2011, 5, 1, 10, 0, 0))
        test_dt = _excel_serial(datetime.datetime(2011, 11, 1, 10, 0, 0))

        # 12 catalog items: 10001..10012 (each appears in >= 2 train invoices with min_train_invoices=2)
        rows = [header]
        # 5 eligible train invoices (sizes 3, 4, 3, 5, 3) + 1 too small (size 2) + 1 too large (size 11)
        train_baskets = {
            "TR_SMALL": ["10001", "10002"],
            "TR_ELIG_1": ["10001", "10002", "10003"],
            "TR_ELIG_2": ["10002", "10003", "10004", "10005"],
            "TR_ELIG_3": ["10004", "10005", "10006"],
            "TR_ELIG_4": ["10006", "10007", "10008", "10009", "10010"],
            "TR_ELIG_5": ["10008", "10011", "10012"],
            "TR_BIG": [f"100{i:02d}" for i in range(1, 12)],  # 11 items -> excluded
        }
        # Extra occurrences so 10011 and 10012 also meet min_train_invoices=2
        train_baskets["TR_EXTRA"] = ["10007", "10011", "10012"]

        for inv_id, items in train_baskets.items():
            for sc in items:
                rows.append(
                    [
                        ("s", inv_id),
                        ("s", sc),
                        ("s", f"ITEM {sc}"),
                        ("n", "2"),
                        ("n", train_dt),
                        ("n", "3.5"),
                        ("n", "12345"),
                    ]
                )

        # Held-out test invoice (must NEVER appear in train_eligible_invoices or train_pairs)
        for sc in ["10001", "10003", "10005"]:
            rows.append(
                [
                    ("s", "TEST_INV_1"),
                    ("s", sc),
                    ("s", f"ITEM {sc}"),
                    ("n", "1"),
                    ("n", test_dt),
                    ("n", "3.5"),
                    ("n", "99999"),
                ]
            )

        xlsx_bytes = _build_synthetic_xlsx_bytes([("Sheet1", rows)]).getvalue()

        prep_e10 = run_e10.parse_and_prepare_e10_xlsx_stream(
            io.BytesIO(xlsx_bytes),
            min_train_invoices=2,
            min_basket_items=3,
            max_basket_items=10,
        )
        prep_e8 = run_e8.parse_and_prepare_e8_xlsx_stream(
            io.BytesIO(xlsx_bytes),
            min_train_invoices=2,
            min_basket_items=3,
            max_basket_items=10,
        )

        # Exact parity with run_e8 parsing
        self.assertEqual(prep_e10.catalog_stock_codes, prep_e8.catalog_stock_codes)
        self.assertEqual(prep_e10.catalog_descriptions, prep_e8.catalog_descriptions)
        self.assertEqual(prep_e10.train_catalog_invoices, prep_e8.train_catalog_invoices)
        self.assertEqual(prep_e10.test_eligible_invoices, prep_e8.test_eligible_invoices)

        # Train size filter 3..10 & zero test leakage
        self.assertNotIn("TR_SMALL", prep_e10.train_eligible_invoices)
        self.assertNotIn("TR_BIG", prep_e10.train_eligible_invoices)
        self.assertNotIn("TEST_INV_1", prep_e10.train_eligible_invoices)
        self.assertIn("TEST_INV_1", prep_e10.test_eligible_invoices)
        self.assertEqual(len(prep_e10.train_eligible_invoices), 6)

        # Deterministic SHA-256 ordering, cap, and ':target' hash rule
        pairs, _dist = run_e10.select_train_pairs(
            prep_e10.train_eligible_invoices,
            max_train_pairs=3,
        )
        self.assertEqual(len(pairs), 3)
        expected_order = sorted(
            prep_e10.train_eligible_invoices.keys(),
            key=lambda inv: (hashlib.sha256(inv.encode("utf-8")).hexdigest(), inv),
        )[:3]
        self.assertEqual([p.invoice_id for p in pairs], expected_order)
        for p in pairs:
            items = sorted(prep_e10.train_eligible_invoices[p.invoice_id])
            expected_idx = (
                int(hashlib.sha256(f"{p.invoice_id}:target".encode("utf-8")).hexdigest(), 16)
                % len(items)
            )
            self.assertEqual(p.target, items[expected_idx])
            self.assertEqual(list(p.context), [x for x in items if x != p.target])
            self.assertNotIn(p.target, p.context)

        # Empty train pairs aborts (Rule 4)
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e10.select_train_pairs({})


class TestE10ModelTrainingDecodingAndIntegration(unittest.TestCase):
    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_head_feature_construction_shapes_and_one_hot_prefixes(self) -> None:
        import numpy as np

        run_e10 = _load_run_e10_module()
        rng = np.random.default_rng(7)
        x_raw = rng.normal(size=(5, 128)).astype(np.float64)
        x_ctx = x_raw / np.linalg.norm(x_raw, axis=1, keepdims=True)
        target_sids = [
            (0, 5, 23),
            (12, 0, 1),
            (23, 23, 23),
            (3, 14, 7),
            (19, 2, 11),
        ]

        (z1, z2, z3), (y1, y2, y3) = run_e10.build_head_features(
            x_ctx, target_sids, codebook_size=24
        )
        self.assertEqual(z1.shape, (5, 128))
        self.assertEqual(z2.shape, (5, 152))
        self.assertEqual(z3.shape, (5, 176))
        self.assertEqual(z1.dtype, np.float64)
        self.assertEqual(z2.dtype, np.float64)
        self.assertEqual(z3.dtype, np.float64)

        self.assertTrue(np.array_equal(y1, [0, 12, 23, 3, 19]))
        self.assertTrue(np.array_equal(y2, [5, 0, 23, 14, 2]))
        self.assertTrue(np.array_equal(y3, [23, 1, 23, 7, 11]))

        for i, (c0, c1, _c2) in enumerate(target_sids):
            self.assertTrue(np.array_equal(z2[i, :128], x_ctx[i]))
            self.assertEqual(float(np.sum(z2[i, 128:])), 1.0)
            self.assertEqual(float(z2[i, 128 + c0]), 1.0)

            self.assertTrue(np.array_equal(z3[i, :128], x_ctx[i]))
            self.assertEqual(float(np.sum(z3[i, 128:152])), 1.0)
            self.assertEqual(float(z3[i, 128 + c0]), 1.0)
            self.assertEqual(float(np.sum(z3[i, 152:176])), 1.0)
            self.assertEqual(float(z3[i, 152 + c1]), 1.0)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_finite_difference_gradients_and_unregularized_bias(self) -> None:
        import numpy as np

        run_e10 = _load_run_e10_module()
        rng = np.random.default_rng(123)
        n, d_in, k = 12, 7, 5
        z_mat = rng.normal(size=(n, d_in)).astype(np.float64)
        y_vec = rng.integers(0, k, size=(n,), dtype=np.int64)
        w_mat = rng.normal(scale=0.3, size=(d_in, k)).astype(np.float64)
        b_vec = rng.normal(scale=0.5, size=(k,)).astype(np.float64)
        lam = 1e-4

        _loss, grad_w, grad_b = run_e10.linear_softmax_loss_and_grad(
            z_mat, y_vec, w_mat, b_vec, l2_lambda=lam
        )

        eps = 1e-6
        num_grad_w = np.zeros_like(w_mat)
        for r in range(d_in):
            for c in range(k):
                w_plus = w_mat.copy()
                w_plus[r, c] += eps
                w_minus = w_mat.copy()
                w_minus[r, c] -= eps
                l_plus = run_e10.linear_softmax_loss(
                    z_mat, y_vec, w_plus, b_vec, l2_lambda=lam
                )
                l_minus = run_e10.linear_softmax_loss(
                    z_mat, y_vec, w_minus, b_vec, l2_lambda=lam
                )
                num_grad_w[r, c] = (l_plus - l_minus) / (2.0 * eps)

        num_grad_b = np.zeros_like(b_vec)
        for c in range(k):
            b_plus = b_vec.copy()
            b_plus[c] += eps
            b_minus = b_vec.copy()
            b_minus[c] -= eps
            l_plus = run_e10.linear_softmax_loss(
                z_mat, y_vec, w_mat, b_plus, l2_lambda=lam
            )
            l_minus = run_e10.linear_softmax_loss(
                z_mat, y_vec, w_mat, b_minus, l2_lambda=lam
            )
            num_grad_b[c] = (l_plus - l_minus) / (2.0 * eps)

        self.assertTrue(np.allclose(grad_w, num_grad_w, atol=1e-7, rtol=1e-6))
        self.assertTrue(np.allclose(grad_b, num_grad_b, atol=1e-7, rtol=1e-6))

        # Verify bias is unregularized: changing lambda changes grad_w (when W != 0) but not grad_b
        _l2, grad_w_big_lam, grad_b_big_lam = run_e10.linear_softmax_loss_and_grad(
            z_mat, y_vec, w_mat, b_vec, l2_lambda=10.0
        )
        self.assertTrue(np.allclose(grad_b, grad_b_big_lam, atol=1e-15))
        self.assertFalse(np.allclose(grad_w, grad_w_big_lam))

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_deterministic_full_batch_gd_loss_decrease_from_zero_init(self) -> None:
        import numpy as np

        run_e10 = _load_run_e10_module()
        # Linearly separable 4-class synthetic problem with K=6
        k = 6
        d = 8
        x_rows = []
        sids = []
        for cls in range(4):
            base = np.zeros(d, dtype=np.float64)
            base[cls] = 1.0
            for _ in range(10):
                x_rows.append(base)
                sids.append((cls, (cls + 1) % k, (cls + 2) % k))
        x_ctx = np.asarray(x_rows, dtype=np.float64)

        heads_a, diag_a = run_e10.train_autoregressive_sid_model(
            x_ctx, sids, codebook_size=k, l2_lambda=1e-4, learning_rate=0.5, epochs=50
        )
        heads_b, diag_b = run_e10.train_autoregressive_sid_model(
            x_ctx, sids, codebook_size=k, l2_lambda=1e-4, learning_rate=0.5, epochs=50
        )

        # Epoch-0 loss from zero init must equal log(K) per head
        for h_key in ("head_1", "head_2", "head_3"):
            self.assertAlmostEqual(
                diag_a["train_loss_start"][h_key], math.log(k), places=12
            )
            self.assertLess(
                diag_a["train_loss_end"][h_key],
                diag_a["train_loss_start"][h_key] * 0.25,
            )
        self.assertAlmostEqual(
            diag_a["train_loss_start"]["total"], 3.0 * math.log(k), places=12
        )

        # Bit-for-bit determinism across runs
        self.assertEqual(diag_a, diag_b)
        for ha, hb in zip(heads_a, heads_b):
            self.assertTrue(np.array_equal(ha["W"], hb["W"]))
            self.assertTrue(np.array_equal(ha["b"], hb["b"]))

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_exact_trie_valid_decoding_matches_naive_and_breaks_ties_lexicographically(
        self,
    ) -> None:
        import numpy as np

        run_e10 = _load_run_e10_module()
        rng = np.random.default_rng(42)
        d, k = 10, 6
        # 20 distinct trie-valid catalog SIDs
        valid_sids = sorted(
            {
                (int(a), int(b), int(c))
                for a, b, c in rng.integers(0, k, size=(40, 3)).tolist()
            }
        )[:20]
        self.assertEqual(len(valid_sids), 20)
        trie = PrefixTrie(valid_sids)

        q_mat = rng.normal(size=(7, d)).astype(np.float64)
        q_mat /= np.linalg.norm(q_mat, axis=1, keepdims=True)

        heads = [
            {
                "W": rng.normal(scale=0.5, size=(d, k)).astype(np.float64),
                "b": rng.normal(scale=0.2, size=(k,)).astype(np.float64),
            },
            {
                "W": rng.normal(scale=0.5, size=(d + k, k)).astype(np.float64),
                "b": rng.normal(scale=0.2, size=(k,)).astype(np.float64),
            },
            {
                "W": rng.normal(scale=0.5, size=(d + 2 * k, k)).astype(np.float64),
                "b": rng.normal(scale=0.2, size=(k,)).astype(np.float64),
            },
        ]

        fast_preds = run_e10.decode_exact_trie_valid_sids(
            q_mat, heads, trie, codebook_size=k, num_results=10, query_batch_size=3
        )

        # Naive per-SID exact log-probability summation
        for q_idx in range(q_mat.shape[0]):
            q = q_mat[q_idx]
            scored: list[tuple[float, tuple[int, int, int]]] = []
            for sid in valid_sids:
                c0, c1, c2 = sid
                z1 = q[None, :]
                oh0 = np.zeros(k, dtype=np.float64)
                oh0[c0] = 1.0
                oh1 = np.zeros(k, dtype=np.float64)
                oh1[c1] = 1.0
                z2 = np.concatenate([q, oh0])[None, :]
                z3 = np.concatenate([q, oh0, oh1])[None, :]

                lp1 = run_e10.log_softmax_f64(z1 @ heads[0]["W"] + heads[0]["b"], axis=1)[
                    0, c0
                ]
                lp2 = run_e10.log_softmax_f64(z2 @ heads[1]["W"] + heads[1]["b"], axis=1)[
                    0, c1
                ]
                lp3 = run_e10.log_softmax_f64(z3 @ heads[2]["W"] + heads[2]["b"], axis=1)[
                    0, c2
                ]
                scored.append((float(lp1 + lp2 + lp3), sid))

            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            naive_top10 = tuple(sid for _sc, sid in scored[:10])
            self.assertEqual(fast_preds[q_idx], naive_top10)
            self.assertEqual(len(set(fast_preds[q_idx])), 10)
            for sid in fast_preds[q_idx]:
                self.assertTrue(trie.contains(sid))

        # Exact tie-breaking test: zero weights & biases => all SIDs have identical score -3*log(k)
        zero_heads = [
            {"W": np.zeros((d, k), dtype=np.float64), "b": np.zeros((k,), dtype=np.float64)},
            {
                "W": np.zeros((d + k, k), dtype=np.float64),
                "b": np.zeros((k,), dtype=np.float64),
            },
            {
                "W": np.zeros((d + 2 * k, k), dtype=np.float64),
                "b": np.zeros((k,), dtype=np.float64),
            },
        ]
        tie_preds = run_e10.decode_exact_trie_valid_sids(
            q_mat[:2], zero_heads, trie, codebook_size=k, num_results=10
        )
        for preds in tie_preds:
            self.assertEqual(preds, tuple(valid_sids[:10]))

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_numerical_decoder_and_vector_aborts(self) -> None:
        import numpy as np

        run_e10 = _load_run_e10_module()
        run_e7 = _load_run_e7_module()
        run_e8 = _load_run_e8_module()

        # Rule 4: zero-norm / non-finite context vector aborts
        catalog_mat = np.array([[1.0, 0.0], [-1.0, 0.0], [float("nan"), 0.0]], dtype=np.float64)
        item_to_idx = {"10001": 0, "10002": 1, "10003": 2}
        zero_norm_q = [run_e7.BasketQuery("INV1", "10003", ("10001", "10002"))]
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e8.build_e8_query_vectors(zero_norm_q, item_to_idx, catalog_mat)

        nan_q = [run_e7.BasketQuery("INV2", "10001", ("10003",))]
        with self.assertRaisesRegex(ValueError, "Rule 4"):
            run_e8.build_e8_query_vectors(nan_q, item_to_idx, catalog_mat)

        # Rule 5: non-finite weights abort during training/loss/decoding
        z_ok = np.ones((4, 3), dtype=np.float64)
        y_ok = np.array([0, 1, 0, 1], dtype=np.int64)
        w_nan = np.full((3, 2), float("nan"), dtype=np.float64)
        b_ok = np.zeros((2,), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "Rule 5"):
            run_e10.linear_softmax_loss_and_grad(z_ok, y_ok, w_nan, b_ok)

        # Rule 7: fewer than num_results distinct trie-valid SIDs aborts
        small_trie = PrefixTrie([(0, 0, 0), (0, 0, 1), (0, 1, 0)])
        heads = [
            {"W": np.zeros((4, 3), dtype=np.float64), "b": np.zeros((3,), dtype=np.float64)},
            {"W": np.zeros((7, 3), dtype=np.float64), "b": np.zeros((3,), dtype=np.float64)},
            {"W": np.zeros((10, 3), dtype=np.float64), "b": np.zeros((3,), dtype=np.float64)},
        ]
        q_ok = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        with self.assertRaisesRegex(RuntimeError, "Rule 7"):
            run_e10.decode_exact_trie_valid_sids(
                q_ok, heads, small_trie, codebook_size=3, num_results=10
            )

        # Rule 3: corrupted collaborative cache metadata aborts
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            npy_path = cache_dir / run_e10.E10_COLLAB_NPY_FILENAME
            meta_path = cache_dir / run_e10.E10_COLLAB_META_FILENAME
            arr = np.eye(3, dtype=np.float32)
            np.save(npy_path, arr)
            meta_path.write_text(
                json.dumps({"collab_fingerprint_sha256": "wrong"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Rule 3"):
                run_e10.load_or_recompute_e8_collab_vectors(
                    catalog_stock_codes=["10001", "10002", "10003"],
                    train_catalog_invoices=[("10001", "10002")],
                    collab_fingerprint_sha256="expected_fp",
                    vector_cache_dir=cache_dir,
                    expected_bytes=None,
                    expected_sha256=None,
                    collab_dim=3,
                )

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_end_to_end_synthetic_core_cce_and_tokenizer_alignment_abort(self) -> None:
        import numpy as np

        run_e10 = _load_run_e10_module()
        run_e7 = _load_run_e7_module()

        rng = np.random.default_rng(2026)
        n_items = 60
        dim = 16
        # Create 6 well-separated clusters so RK-Means + linear model have clear structure
        centers = rng.normal(size=(6, dim)).astype(np.float64)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        vecs = np.zeros((n_items, dim), dtype=np.float64)
        for i in range(n_items):
            v = centers[i % 6] + 0.15 * rng.normal(size=(dim,))
            vecs[i] = v / np.linalg.norm(v)
        vecs_f32 = vecs.astype(np.float32)
        stock_codes = [f"{10000 + i}" for i in range(n_items)]
        dataset = Dataset(
            item_ids=stock_codes,
            vectors=[row.tolist() for row in vecs_f32],
            source="synthetic:e10",
            has_explicit_ids=True,
        )

        # Synthetic train pairs and held-out queries from same-cluster baskets
        train_pairs = []
        for idx in range(36):
            c = idx % 6
            cluster_items = [stock_codes[j] for j in range(n_items) if j % 6 == c]
            target = cluster_items[idx % len(cluster_items)]
            ctx = tuple(x for x in cluster_items[:4] if x != target)[:3]
            train_pairs.append(run_e7.BasketQuery(f"TR_{idx}", target, ctx))

        queries = []
        for idx in range(18):
            c = idx % 6
            cluster_items = [stock_codes[j] for j in range(n_items) if j % 6 == c]
            target = cluster_items[(idx + 1) % len(cluster_items)]
            ctx = tuple(x for x in cluster_items[2:6] if x != target)[:3]
            queries.append(run_e7.BasketQuery(f"TE_{idx}", target, ctx))

        res = run_e10.run_e10_core(
            catalog_dataset=dataset,
            train_pairs=train_pairs,
            queries=queries,
            levels=3,
            codebook_size=6,
            seeds=(0, 1),
            max_iter=10,
            l2_lambda=1e-4,
            learning_rate=0.5,
            epochs=40,
            num_results=10,
            ks=(5, 10),
            primary_k=10,
            h_e8_rk24=0.12333745175205219,
            expected_unique_sids_by_seed=None,
        )

        method = res["methods"]["linear_autoregressive_sid"]
        self.assertEqual(len(method["per_seed_runs"]), 2)
        for run in method["per_seed_runs"]:
            self.assertEqual(run["n_train_pairs"], 36)
            self.assertLess(
                run["training"]["train_loss_end"]["total"],
                run["training"]["train_loss_start"]["total"],
            )
            for k_str in ("5", "10"):
                self.assertEqual(run["per_k"][k_str]["duplicate_prediction_rate"], 0.0)
                self.assertGreaterEqual(run["per_k"][k_str]["item_hit"], 0.0)
                self.assertLessEqual(run["per_k"][k_str]["item_hit"], 1.0)
                self.assertGreaterEqual(
                    run["per_k"][k_str]["sid_hit"] + 1e-12,
                    run["per_k"][k_str]["item_hit"],
                )

        hyp = res["hypothesis"]
        self.assertIn(hyp["verdict"], ("SUPPORTED", "FALSIFIED"))
        self.assertAlmostEqual(
            hyp["H_trained_rk24"],
            method["aggregates"]["per_k"]["10"]["item_hit"]["mean"],
            places=15,
        )

        # Verify aggregate-only output contains no raw StockCodes or InvoiceNos
        serialized = json.dumps(res)
        self.assertNotIn("10000", serialized)
        self.assertNotIn("TR_0", serialized)
        self.assertNotIn("TE_0", serialized)

        # Rule 3: Tokenizer unique_catalog_sids mismatch aborts
        with self.assertRaisesRegex(ValueError, "Rule 3"):
            run_e10.run_e10_core(
                catalog_dataset=dataset,
                train_pairs=train_pairs,
                queries=queries,
                levels=3,
                codebook_size=6,
                seeds=(0,),
                max_iter=10,
                epochs=5,
                num_results=10,
                ks=(5, 10),
                expected_unique_sids_by_seed={0: 999999},
            )


class TestE10VisualAndDocsConsistency(unittest.TestCase):
    def test_make_e10_svg_regenerates_valid_xml_from_json(self) -> None:
        make_e10_svg = _load_make_e10_svg_module()
        repo_root = Path(__file__).resolve().parent.parent
        json_path = repo_root / "experiments" / "results" / "e10_online_retail_ii_linear_sid.json"
        committed_svg_path = repo_root / "examples" / "e10-linear-sid-retail.svg"
        self.assertTrue(json_path.exists())
        self.assertTrue(committed_svg_path.exists())

        data = json.loads(json_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "e10_a.svg"
            out_b = Path(tmp) / "e10_b.svg"
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc_a = make_e10_svg.main(["--input", str(json_path), "--output", str(out_a)])
                rc_b = make_e10_svg.main(["--input", str(json_path), "--output", str(out_b)])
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
            self.assertEqual(root.attrib.get("aria-labelledby"), "e10-title e10-desc")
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
            cs = data["cleaning_and_split"]
            e10_method = data["methods"]["linear_autoregressive_sid"]
            e10_agg = e10_method["aggregates"]
            e10_10 = e10_agg["per_k"]["10"]
            e10_5 = e10_agg["per_k"]["5"]
            reused_e8 = data["reused_e8_baseline"]
            e8_exact_10 = reused_e8["collab_exact_cosine"]["per_k"]["10"]
            e8_k24_10 = reused_e8["collab_rkmeans_constrained_k24"]["aggregates"]["per_k"]["10"]
            e8_k24_5 = reused_e8["collab_rkmeans_constrained_k24"]["aggregates"]["per_k"]["5"]

            expected_svg_snippets = [
                str(hyp["verdict"]).upper(),
                f"{hyp['H_trained_rk24']:.4f}",
                f"{hyp['H_e8_rk24']:.4f}",
                f"{hyp['delta']:+.4f}",
                f"{e8_exact_10['item_hit']:.4f}",
                f"{e10_10['item_hit']['mean']:.4f} ± {e10_10['item_hit']['std']:.4f}",
                f"{e8_k24_10['item_hit']['mean']:.4f} ± {e8_k24_10['item_hit']['std']:.4f}",
                f"SID: {e10_10['sid_hit']['mean']:.4f}",
                f"SID: {e8_k24_10['sid_hit']['mean']:.4f}",
                f"{e10_5['item_hit']['mean']:.4f}",
                f"{e8_k24_5['item_hit']['mean']:.4f}",
                f"{e10_10['hit_inflation_ratio']['mean']:.2f}×",
                f"{e8_k24_10['hit_inflation_ratio']['mean']:.2f}×",
                f"{e10_10['invalid_prediction_rate']['mean'] * 100:.2f}%",
                f"{e8_k24_10['invalid_prediction_rate']['mean'] * 100:.2f}%",
                f"{cs['n_train_pairs']:,} train pairs",
                f"{cs['n_queries_selected']} queries",
                "not transformer/seq2seq",
                "300 full-batch GD epochs",
                "1 UK wholesale corpus",
                "UCI Online Retail II (CC BY 4.0)",
                "Zhang et al.",
                "arXiv:2605.25330v2",
            ]
            for run in e10_method["per_seed_runs"]:
                expected_svg_snippets.append(f"{run['per_k']['10']['item_hit']:.4f}")
                expected_svg_snippets.append(f"SID: {run['per_k']['10']['sid_hit']:.4f}")
            for snippet in expected_svg_snippets:
                with self.subTest(svg_snippet=snippet):
                    self.assertIn(snippet, svg_a)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc_missing = make_e10_svg.main(
                    ["--input", str(Path(tmp) / "missing.json"), "--output", str(out_a)]
                )
            self.assertEqual(rc_missing, 1)

    def test_docs_e10_numbers_match_results_json(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        data = json.loads(
            (
                repo_root / "experiments" / "results" / "e10_online_retail_ii_linear_sid.json"
            ).read_text(encoding="utf-8")
        )
        readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
        exp_readme_text = (repo_root / "experiments" / "README.md").read_text(encoding="utf-8")
        html_text = (repo_root / "docs" / "index.html").read_text(encoding="utf-8")

        hyp = data["hypothesis"]
        cs = data["cleaning_and_split"]
        cfg = data["config"]
        e10_method = data["methods"]["linear_autoregressive_sid"]
        e10_agg = e10_method["aggregates"]
        e10_10 = e10_agg["per_k"]["10"]
        e10_5 = e10_agg["per_k"]["5"]
        e10_diag = e10_agg["diagnostics"]
        e10_train = e10_agg["training"]
        reused_e8 = data["reused_e8_baseline"]
        e8_exact_10 = reused_e8["collab_exact_cosine"]["per_k"]["10"]
        e8_exact_5 = reused_e8["collab_exact_cosine"]["per_k"]["5"]
        e8_k24_10 = reused_e8["collab_rkmeans_constrained_k24"]["aggregates"]["per_k"]["10"]
        e8_k24_5 = reused_e8["collab_rkmeans_constrained_k24"]["aggregates"]["per_k"]["5"]

        readme_snippets = [
            "Experiments E1–E10",
            str(hyp["verdict"]).upper(),
            f"{hyp['H_trained_rk24']:.4f}",
            f"{hyp['H_e8_rk24']:.4f}",
            f"{hyp['delta']:+.4f}",
            f"{e10_10['sid_hit']['mean']:.4f}",
            f"{e10_10['hit_inflation_ratio']['mean']:.4f}×",
            f"{e8_k24_10['hit_inflation_ratio']['mean']:.4f}×",
            f"{e10_10['invalid_prediction_rate']['mean'] * 100:.2f}%",
            f"`{cs['n_train_pairs']:,}` train pairs",
            f"`{cfg['model']['epochs']}` full-batch GD epochs",
            "experiments/E10_PROTOCOL.md",
            "experiments/results/e10_online_retail_ii_linear_sid.json",
            "examples/e10-linear-sid-retail.svg",
            "#sec-e10",
        ]
        for snippet in readme_snippets:
            with self.subTest(readme_snippet=snippet):
                self.assertIn(snippet, readme_text)

        exp_snippets = [
            "## Preregistered Experiment E10",
            str(hyp["verdict"]).upper(),
            f"{cs['train_invoices_in_incidence']:,}",
            f"N_catalog = {cs['n_catalog']:,}",
            f"n_train_pairs = {cs['n_train_pairs']:,}",
            f"{hyp['H_trained_rk24']}",
            f"{hyp['H_e8_rk24']}",
            f"`{e10_10['item_hit']['mean']:.4f} ± {e10_10['item_hit']['std']:.4f}`",
            f"`{e10_10['sid_hit']['mean']:.4f} ± {e10_10['sid_hit']['std']:.4f}`",
            f"`{e10_10['item_ndcg']['mean']:.4f} ± {e10_10['item_ndcg']['std']:.4f}`",
            f"`{e10_10['sid_ndcg']['mean']:.4f} ± {e10_10['sid_ndcg']['std']:.4f}`",
            f"`{e10_10['hit_inflation_ratio']['mean']:.4f} ± {e10_10['hit_inflation_ratio']['std']:.4f}`",
            f"`{e10_10['ndcg_inflation_ratio']['mean']:.4f} ± {e10_10['ndcg_inflation_ratio']['std']:.4f}`",
            f"`{e10_5['item_hit']['mean']:.4f} ± {e10_5['item_hit']['std']:.4f}`",
            f"`{e10_5['sid_hit']['mean']:.4f} ± {e10_5['sid_hit']['std']:.4f}`",
            f"`{e8_k24_10['item_hit']['mean']:.4f} ± {e8_k24_10['item_hit']['std']:.4f}`",
            f"`{e8_k24_5['item_hit']['mean']:.4f} ± {e8_k24_5['item_hit']['std']:.4f}`",
            f"`{e8_exact_10['item_hit']:.4f}`",
            f"`{e8_exact_5['item_hit']:.4f}`",
            f"`{e10_diag['pre_suffix_collision_rate']['mean']:.4f} ± {e10_diag['pre_suffix_collision_rate']['std']:.4f}`",
            f"{e10_train['train_loss_start_total']['mean']:.4f} -> {e10_train['train_loss_end_total']['mean']:.4f}",
            "Interpretation (not a measured finding)",
            "reused_from_e8",
            "Zhang et al.",
            "arXiv:2605.25330v2",
            "10.24432/C5CG6D",
            "CC BY 4.0",
        ]
        for run in e10_method["per_seed_runs"]:
            exp_snippets.append(f"`{run['per_k']['10']['item_hit']:.4f}`")
            exp_snippets.append(f"`{run['per_k']['10']['sid_hit']:.4f}`")
        for snippet in exp_snippets:
            with self.subTest(exp_readme_snippet=snippet):
                self.assertIn(snippet, exp_readme_text)

        html_snippets = [
            'id="sec-e10"',
            'href="#sec-e10"',
            "15. E10: Trained Linear SID Model",
            "16. Codebook Size Planner",
            "17. Paste &amp; Audit SIDs",
            str(hyp["verdict"]).upper(),
            f"{hyp['H_trained_rk24']:.4f}",
            f"{hyp['H_e8_rk24']:.4f}",
            f"{hyp['delta']:+.4f}",
            f"{e10_10['sid_hit']['mean']:.4f}",
            f"{e10_10['item_ndcg']['mean']:.4f}",
            f"{e10_10['hit_inflation_ratio']['mean']:.4f}",
            f"{e10_10['invalid_prediction_rate']['mean']:.4f}",
            f"{e8_k24_10['sid_hit']['mean']:.4f}",
            f"{e8_k24_10['item_ndcg']['mean']:.4f}",
            f"{e8_k24_10['hit_inflation_ratio']['mean']:.4f}",
            f"{e8_k24_10['invalid_prediction_rate']['mean']:.4f}",
            f"{e8_exact_10['item_hit']:.4f}",
            f"{e10_5['item_hit']['mean']:.4f}",
            f"{e8_k24_5['item_hit']['mean']:.4f}",
            f"N={cs['n_catalog']:,}",
            f"{cs['n_train_pairs']:,}",
            f"{cs['n_eligible_test_invoices']:,}",
            f"{cs['train_invoices_in_incidence']:,}",
            "Interpretation (not a measured finding)",
            "reused_from_e8",
            "descriptive only",
            "experiments/E10_PROTOCOL.md",
            "experiments/results/e10_online_retail_ii_linear_sid.json",
            "examples/e10-linear-sid-retail.svg",
            "experiments/README.md#preregistered-experiment-e10",
            "10.24432/C5CG6D",
            "arXiv:2605.25330v2",
        ]
        for snippet in html_snippets:
            with self.subTest(html_snippet=snippet):
                self.assertIn(snippet, html_text)
        self.assertTrue((repo_root / "examples" / "e10-linear-sid-retail.svg").is_file())


if __name__ == "__main__":
    unittest.main()
