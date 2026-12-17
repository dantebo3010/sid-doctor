"""Synthetic unit and smoke tests for preregistered experiment E7 (experiments/run_e7.py).

Strictly offline and synthetic: no real dataset files, no network access, no real ONNX model.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import math
import random
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from sid_doctor.data import Dataset
from sid_doctor.evaluate import EvaluationQuery, evaluate_predictions
from sid_doctor.sidfiles import SidCatalog

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _load_run_e7_module():
    script_path = Path(__file__).resolve().parent.parent / "experiments" / "run_e7.py"
    spec = importlib.util.spec_from_file_location("run_e7_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_make_e7_svg_module():
    script_path = Path(__file__).resolve().parent.parent / "experiments" / "make_e7_svg.py"
    spec = importlib.util.spec_from_file_location("make_e7_svg_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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
    """Build a minimal valid in-memory .xlsx archive using stdlib zipfile + XML.

    Each cell is None (omitted) or (mode, value) where mode in {"s", "inlineStr", "n", "str"}.
    """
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
                    elif mode == "str":
                        cell_parts.append(
                            f'<c r="{ref}" t="str"><v>{_xml_escape(val)}</v></c>'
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


def _pure_python_residual_centroid_score_fn(q, codebooks):
    """Pure-Python reference implementation of ||r_l||_2^2 - ||r_l - C_l[c]||_2^2."""
    dim = len(q)
    k_size = len(codebooks[0])

    def _score(prefix):
        lvl = len(prefix)
        r = list(q)
        for j, tok in enumerate(prefix):
            cj = codebooks[j][tok]
            for d in range(dim):
                r[d] -= cj[d]
        r_norm_sq = sum(x * x for x in r)
        out = {}
        for c in range(k_size):
            cb = codebooks[lvl][c]
            sq = sum((r[d] - cb[d]) ** 2 for d in range(dim))
            out[c] = r_norm_sq - sq
        return out

    return _score


class TestE7ProtocolAndParsing(unittest.TestCase):
    def test_preregistered_constants_match_protocol(self) -> None:
        run_e7 = _load_run_e7_module()
        self.assertEqual(run_e7.E7_ZIP_EXPECTED_BYTES, 45_622_418)
        self.assertEqual(
            run_e7.E7_ZIP_EXPECTED_SHA256,
            "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
        )
        self.assertEqual(run_e7.E7_XLSX_EXPECTED_BYTES, 45_622_278)
        self.assertEqual(run_e7.E7_MODEL_ONNX_EXPECTED_BYTES, 90_405_214)
        self.assertEqual(
            run_e7.E7_MODEL_ONNX_EXPECTED_SHA256,
            "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        )
        self.assertEqual(run_e7.E7_TOKENIZER_EXPECTED_BYTES, 466_247)
        self.assertEqual(
            run_e7.E7_TOKENIZER_EXPECTED_SHA256,
            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        )
        self.assertEqual(run_e7.E7_SPLIT_BOUNDARY, datetime.datetime(2011, 10, 1, 0, 0, 0))
        self.assertEqual(run_e7.E7_MIN_TRAIN_INVOICES, 5)
        self.assertEqual(run_e7.E7_MIN_CATALOG_ITEMS, 500)
        self.assertEqual(run_e7.E7_MIN_ELIGIBLE_QUERIES, 100)
        self.assertEqual(run_e7.E7_MAX_QUERIES, 500)
        self.assertEqual(run_e7.E7_MIN_BASKET_ITEMS, 3)
        self.assertEqual(run_e7.E7_MAX_BASKET_ITEMS, 10)
        self.assertEqual(run_e7.E7_LEVELS, 3)
        self.assertEqual(run_e7.E7_CODEBOOK_SIZES, (12, 24))
        self.assertEqual(run_e7.E7_SEEDS, (0, 1, 2))
        self.assertEqual(run_e7.E7_MAX_ITER, 20)
        self.assertEqual(run_e7.E7_BEAM_WIDTH, 16)
        self.assertEqual(run_e7.E7_NUM_RESULTS, 10)
        self.assertEqual(run_e7.E7_KS, (5, 10))
        self.assertEqual(run_e7.E7_PRIMARY_K, 10)
        self.assertEqual(run_e7.E7_MIN_EXACT_RETENTION, 0.50)

    def test_xlsx_streaming_cleaning_split_and_modal_description(self) -> None:
        run_e7 = _load_run_e7_module()
        train_dt = _excel_serial(datetime.datetime(2011, 5, 10, 12, 30, 0))
        test_dt = _excel_serial(datetime.datetime(2011, 10, 15, 9, 0, 0))

        # Sheet 1 uses Invoice/Price aliases; Sheet 2 uses InvoiceNo/UnitPrice aliases
        header1 = [
            ("s", "Invoice"),
            ("s", "StockCode"),
            ("s", "Description"),
            ("s", "Quantity"),
            ("s", "InvoiceDate"),
            ("s", "Price"),
            ("s", "Customer ID"),
        ]
        rows1 = [header1]
        # 5 distinct train invoices for stock codes 10001 (numeric .0), 10002 (inlineStr), 10003A
        for i in range(1, 6):
            inv = ("n", f"{500000 + i}.0")
            # Tie in modal description for 10001: "BETA CUP" x2, "ALPHA CUP" x2 -> pick "ALPHA CUP"
            desc1 = "BETA   CUP" if i in (1, 2) else ("ALPHA CUP" if i in (3, 4) else "   ")
            rows1.append([inv, ("n", "10001.0"), ("s", desc1), ("n", "2"), ("n", train_dt), ("n", "1.5"), ("n", "12345")])
            rows1.append([inv, ("inlineStr", "10002"), ("inlineStr", "RED MUG"), ("n", "1"), ("n", train_dt), ("n", "2.0"), None])
            rows1.append([inv, ("s", "10003a"), ("s", "BLUE PLATE"), ("n", "3"), ("s", "2011-06-01 10:00:00"), ("n", "3.0"), None])

        # Stock code with only 4 train invoices (excluded by >= 5)
        for i in range(1, 5):
            rows1.append([("s", f"51000{i}"), ("s", "20001"), ("s", "RARE ITEM"), ("n", "1"), ("n", train_dt), ("n", "1.0"), None])

        # Stock code with 5 train invoices but all blank descriptions (excluded)
        for i in range(1, 6):
            rows1.append([("s", f"52000{i}"), ("s", "20002"), None, ("n", "1"), ("n", train_dt), ("n", "1.0"), None])

        # Dropped rows (one per rule)
        rows1.append([("s", "590001"), ("s", "10001"), ("s", "X"), ("n", "1"), ("s", "not-a-date"), ("n", "1.0"), None])  # invalid date
        rows1.append([("s", "C590002"), ("s", "10001"), ("s", "X"), ("n", "1"), ("n", train_dt), ("n", "1.0"), None])  # cancellation
        rows1.append([("s", "590003"), ("s", "10001"), ("s", "X"), ("n", "0"), ("n", train_dt), ("n", "1.0"), None])  # qty <= 0
        rows1.append([("s", "590004"), ("s", "10001"), ("s", "X"), ("n", "1"), ("n", train_dt), ("n", "-0.5"), None])  # price <= 0
        rows1.append([("s", "590005"), ("s", "POST"), ("s", "POSTAGE"), ("n", "1"), ("n", train_dt), ("n", "1.0"), None])  # invalid stock code

        # Cross-boundary invoice "500001" appearing in test too
        header2 = [
            ("s", " InvoiceNo "),
            ("s", "StockCode"),
            ("s", "Description"),
            ("s", "Quantity"),
            ("s", "InvoiceDate"),
            ("s", "UnitPrice"),
        ]
        rows2 = [
            header2,
            # Cross-boundary invoice 500001 (must be excluded from test eligibility)
            [("n", "500001.0"), ("s", "10001"), ("s", "TEST DESC"), ("n", "1"), ("n", test_dt), ("n", "1.5")],
            [("n", "500001.0"), ("s", "10002"), ("s", "TEST DESC"), ("n", "1"), ("n", test_dt), ("n", "2.0")],
            [("n", "500001.0"), ("s", "10003A"), ("s", "TEST DESC"), ("n", "1"), ("n", test_dt), ("n", "3.0")],
            # Valid test invoice 600001 with 3 catalog items (plus duplicate row & non-catalog item)
            [("s", "600001"), ("s", "10001"), ("s", "OTHER"), ("n", "1"), ("n", test_dt), ("n", "1.5")],
            [("s", "600001"), ("s", "10001"), ("s", "OTHER"), ("n", "2"), ("n", test_dt), ("n", "1.5")],
            [("s", "600001"), ("s", "10002"), ("s", "OTHER"), ("n", "1"), ("n", test_dt), ("n", "2.0")],
            [("s", "600001"), ("s", "10003A"), ("s", "OTHER"), ("n", "1"), ("n", test_dt), ("n", "3.0")],
            [("s", "600001"), ("s", "20001"), ("s", "RARE"), ("n", "1"), ("n", test_dt), ("n", "1.0")],
            # Too small test invoice 600002 (only 2 catalog items)
            [("s", "600002"), ("s", "10001"), ("s", "OTHER"), ("n", "1"), ("n", test_dt), ("n", "1.5")],
            [("s", "600002"), ("s", "10002"), ("s", "OTHER"), ("n", "1"), ("n", test_dt), ("n", "2.0")],
        ]

        xlsx_io = _build_synthetic_xlsx_bytes([("SheetA", rows1), ("SheetB", rows2)])
        prepared = run_e7.parse_and_prepare_xlsx_stream(xlsx_io)

        self.assertEqual(prepared.catalog_stock_codes, ["10001", "10002", "10003A"])
        # Modal description tie-broken lexicographically, and test descriptions never leak
        self.assertEqual(prepared.catalog_descriptions, ["ALPHA CUP", "RED MUG", "BLUE PLATE"])
        self.assertEqual(prepared.train_invoice_counts, {"10001": 5, "10002": 5, "10003A": 5})

        stats = prepared.cleaning_stats
        self.assertEqual(stats["dropped_rows_sequential"]["invalid_date"], 1)
        self.assertEqual(stats["dropped_rows_sequential"]["cancellation_invoice"], 1)
        self.assertEqual(stats["dropped_rows_sequential"]["non_positive_quantity"], 1)
        self.assertEqual(stats["dropped_rows_sequential"]["non_positive_price"], 1)
        self.assertEqual(stats["dropped_rows_sequential"]["invalid_stock_code"], 1)
        self.assertEqual(stats["cross_boundary_invoices_excluded"], 1)
        self.assertEqual(list(prepared.test_eligible_invoices.keys()), ["600001"])
        self.assertEqual(prepared.test_eligible_invoices["600001"], ["10001", "10002", "10003A"])

    def test_missing_required_column_raises_parse_error(self) -> None:
        run_e7 = _load_run_e7_module()
        bad_header = [("s", "Invoice"), ("s", "StockCode"), ("s", "Quantity")]
        xlsx_io = _build_synthetic_xlsx_bytes([("BadSheet", [bad_header])])
        with self.assertRaises(ValueError):
            run_e7.parse_and_prepare_xlsx_stream(xlsx_io)

    def test_query_selection_and_target_split_determinism(self) -> None:
        run_e7 = _load_run_e7_module()
        eligible = {
            f"INV{i:03d}": ["10001", "10002", "10003", "10004"]
            for i in range(10)
        }
        q1, dist1 = run_e7.select_basket_queries(eligible, max_queries=5)
        q2, dist2 = run_e7.select_basket_queries(eligible, max_queries=5)
        self.assertEqual(q1, q2)
        self.assertEqual(dist1, {"3": 5})
        self.assertEqual(dist1, dist2)

        # Verify exact SHA-256 ordering and target index formula
        expected_ids = sorted(
            eligible.keys(),
            key=lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest(),
        )[:5]
        self.assertEqual([q.invoice_id for q in q1], expected_ids)
        for q in q1:
            items = ["10001", "10002", "10003", "10004"]
            t_idx = int(hashlib.sha256(f"{q.invoice_id}:target".encode("utf-8")).hexdigest(), 16) % 4
            self.assertEqual(q.target, items[t_idx])
            self.assertNotIn(q.target, q.context)
            self.assertEqual(len(q.context), 3)


class TestE7MathAndEquivalence(unittest.TestCase):
    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_numpy_scorer_matches_pure_python_reference(self) -> None:
        import numpy as np

        run_e7 = _load_run_e7_module()
        rng = random.Random(42)
        dim = 16
        k_size = 5
        levels = 3
        q = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        codebooks = [
            [[rng.uniform(-0.5, 0.5) for _ in range(dim)] for _ in range(k_size)]
            for _ in range(levels)
        ]

        ref_fn = _pure_python_residual_centroid_score_fn(q, codebooks)
        np_codebooks = [np.asarray(cb, dtype=np.float64) for cb in codebooks]
        np_fn = run_e7.make_numpy_residual_centroid_score_fn(
            np.asarray(q, dtype=np.float64), np_codebooks
        )

        # Check level 0, level 1, and level 2 prefixes
        for prefix in [(), (0,), (3,), (0, 2), (4, 1)]:
            ref_scores = ref_fn(prefix)
            np_scores = np_fn(prefix)
            self.assertEqual(set(ref_scores.keys()), set(np_scores.keys()))
            for tok in range(k_size):
                self.assertAlmostEqual(np_scores[tok], ref_scores[tok], places=12)

    def test_context_excluded_cce_matches_sid_doctor_evaluate_predictions(self) -> None:
        """Prove fast per-query context-excluded CCE equals sid_doctor.evaluate.evaluate_predictions
        on C_excl(q_i), including a SID emptied by context exclusion counting as invalid."""
        run_e7 = _load_run_e7_module()
        # Global catalog of 8 items with deliberate collisions and context-only SIDs
        item_ids = ["10001", "10002", "10003", "10004", "10005", "10006", "10007", "10008"]
        codes = [
            (0, 0, 0),  # 10001 (unique -> will be emptied when 10001 is in context!)
            (0, 0, 1),  # 10002 \
            (0, 0, 1),  # 10003  > 3-way collision group
            (0, 0, 1),  # 10004 /
            (0, 1, 0),  # 10005 \ 2-way collision group
            (0, 1, 0),  # 10006 /
            (1, 0, 0),  # 10007 (unique)
            (1, 0, 1),  # 10008 (unique)
        ]
        item_to_sid = dict(zip(item_ids, codes))
        global_group_sizes = Counter(codes)

        queries = [
            # Q1: context has 10001 (emptying (0,0,0)!) and 10002 (shrinking (0,0,1) from 3 to 2)
            # target is 10003 in (0,0,1)
            run_e7.BasketQuery(invoice_id="Q1", target="10003", context=("10001", "10002")),
            # Q2: context has 10005 and 10006 (emptying (0,1,0) completely!)
            # target is 10007 in (1,0,0)
            run_e7.BasketQuery(invoice_id="Q2", target="10007", context=("10005", "10006")),
            # Q3: includes a duplicate prediction and a never-in-catalog SID (9,9,9)
            run_e7.BasketQuery(invoice_id="Q3", target="10008", context=("10001", "10007")),
        ]
        preds_per_query = [
            # Q1 predicts emptied SID (0,0,0) at rank 1, then colliding (0,1,0), then target SID (0,0,1)
            ((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1), (0, 0, 0)),
            # Q2 predicts emptied SID (0,1,0) at rank 1, then (0,0,1) [size 3], then target (1,0,0) at rank 3
            ((0, 1, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1), (0, 0, 0)),
            # Q3 predicts invalid (9,9,9), duplicate (0,0,1), then target (1,0,1) at rank 6 (miss at k=5, hit at k=10)
            ((9, 9, 9), (0, 0, 1), (0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1)),
        ]

        ks = (5, 10)
        fast_res = run_e7.evaluate_context_excluded_cce(
            item_to_sid=item_to_sid,
            global_group_sizes=global_group_sizes,
            queries=queries,
            predictions_per_query=preds_per_query,
            ks=ks,
        )

        # Reference: explicitly construct C_excl(q_i) and call sid_doctor.evaluate.evaluate_predictions
        ref_reports = []
        for q, preds in zip(queries, preds_per_query):
            ctx_set = set(q.context)
            excl_ids = [iid for iid in item_ids if iid not in ctx_set]
            excl_codes = [item_to_sid[iid] for iid in excl_ids]
            c_excl = SidCatalog(
                item_ids=excl_ids,
                codes=excl_codes,
                source=f"excl:{q.invoice_id}",
            )
            ev_q = EvaluationQuery(query_id=q.invoice_id, target=q.target, predictions=preds)
            ref_reports.append(evaluate_predictions(c_excl, [ev_q], ks=ks))

        n_q = len(queries)
        ref_colliding = sum(r.colliding_target_queries for r in ref_reports)
        self.assertEqual(fast_res["colliding_target_queries"], ref_colliding)
        self.assertAlmostEqual(
            fast_res["colliding_target_query_rate"], ref_colliding / n_q, places=12
        )

        # Confirm that emptied SIDs were actually counted as invalid!
        self.assertGreater(fast_res["per_k"]["5"]["invalid_predictions"], 0)
        self.assertGreater(fast_res["per_k"]["10"]["invalid_predictions"], 0)

        for k_idx, k in enumerate(ks):
            k_key = str(k)
            ref_sid_hit = sum(r.per_k[k_idx].sid_hit for r in ref_reports) / n_q
            ref_sid_ndcg = sum(r.per_k[k_idx].sid_ndcg for r in ref_reports) / n_q
            ref_item_hit = sum(r.per_k[k_idx].item_hit for r in ref_reports) / n_q
            ref_item_ndcg = sum(r.per_k[k_idx].item_ndcg for r in ref_reports) / n_q
            ref_tp = sum(r.per_k[k_idx].total_predictions for r in ref_reports)
            ref_ti = sum(r.per_k[k_idx].invalid_predictions for r in ref_reports)
            ref_td = sum(r.per_k[k_idx].duplicate_predictions for r in ref_reports)

            got = fast_res["per_k"][k_key]
            self.assertAlmostEqual(got["sid_hit"], ref_sid_hit, places=12)
            self.assertAlmostEqual(got["sid_ndcg"], ref_sid_ndcg, places=12)
            self.assertAlmostEqual(got["item_hit"], ref_item_hit, places=12)
            self.assertAlmostEqual(got["item_ndcg"], ref_item_ndcg, places=12)
            self.assertEqual(got["total_predictions"], ref_tp)
            self.assertEqual(got["invalid_predictions"], ref_ti)
            self.assertEqual(got["duplicate_predictions"], ref_td)
            self.assertAlmostEqual(got["invalid_prediction_rate"], ref_ti / ref_tp, places=12)
            self.assertAlmostEqual(got["duplicate_prediction_rate"], ref_td / ref_tp, places=12)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_exact_cosine_and_popularity_tie_breaking_and_context_exclusion(self) -> None:
        import numpy as np

        run_e7 = _load_run_e7_module()
        # Sorted stock codes; items 10002, 10003, 10004 have identical vectors (ties!)
        stock_codes = ["10001", "10002", "10003", "10004", "10005"]
        item_to_idx = {sc: i for i, sc in enumerate(stock_codes)}
        mat = np.array(
            [
                [1.0, 0.0],  # 10001 (will be in context)
                [0.0, 1.0],  # 10002
                [0.0, 1.0],  # 10003
                [0.0, 1.0],  # 10004
                [-1.0, 0.0],  # 10005
            ],
            dtype=np.float64,
        )
        # Query vector [0.0, 1.0] -> ties among 10002, 10003, 10004 -> must pick 10002 at rank 1
        q_mat = np.array([[0.0, 1.0]], dtype=np.float64)
        q = run_e7.BasketQuery(invoice_id="T1", target="10002", context=("10001",))

        exact_metrics, _ = run_e7.run_exact_cosine_baseline(
            [q], stock_codes, item_to_idx, mat, q_mat, num_results=3, ks=(1, 3)
        )
        self.assertEqual(exact_metrics["1"]["item_hit"], 1.0)

        # Popularity tie-break: 10001 has highest count (excluded as context),
        # 10002 and 10003 tie at count 10 -> 10002 must rank 1st.
        counts = {"10001": 50, "10002": 10, "10003": 10, "10004": 5, "10005": 1}
        pop_metrics, _ = run_e7.run_train_popularity_baseline(
            [q], stock_codes, counts, num_results=3, ks=(1, 3)
        )
        self.assertEqual(pop_metrics["1"]["item_hit"], 1.0)


class TestE7VerdictsAbortsAndSmoke(unittest.TestCase):
    def test_hypothesis_verdicts(self) -> None:
        run_e7 = _load_run_e7_module()
        sup = run_e7.evaluate_e7_hypothesis(h_rk24=0.25, h_pop=0.10, h_exact=0.40)
        self.assertEqual(sup["verdict"], "SUPPORTED")
        self.assertFalse(sup["degenerate_exact_baseline"])

        fail_pop = run_e7.evaluate_e7_hypothesis(h_rk24=0.10, h_pop=0.10, h_exact=0.15)
        self.assertEqual(fail_pop["verdict"], "FALSIFIED")
        self.assertFalse(fail_pop["beats_popularity"])

        fail_ret = run_e7.evaluate_e7_hypothesis(h_rk24=0.15, h_pop=0.05, h_exact=0.40)
        self.assertEqual(fail_ret["verdict"], "FALSIFIED")
        self.assertFalse(fail_ret["retains_half_exact"])

        degen = run_e7.evaluate_e7_hypothesis(h_rk24=0.0, h_pop=0.0, h_exact=0.0)
        self.assertEqual(degen["verdict"], "FALSIFIED")
        self.assertEqual(degen["verdict_detail"], "FALSIFIED (degenerate)")
        self.assertTrue(degen["degenerate_exact_baseline"])

    def test_integrity_abort_on_corrupted_zip_cli(self) -> None:
        run_e7 = _load_run_e7_module()
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "bad.zip"
            bad_zip.write_bytes(b"not-a-valid-45mb-zip")
            out_path = Path(tmp) / "out.json"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = run_e7.main(
                    [
                        "--zip-path",
                        str(bad_zip),
                        "--model-cache-dir",
                        tmp,
                        "--offline",
                        "--output",
                        str(out_path),
                        "--quiet",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("Rule 1", stderr_buf.getvalue())
            self.assertFalse(out_path.exists())

    @unittest.skipUnless(_HAS_NUMPY, "numpy is not installed")
    def test_synthetic_end_to_end_core_smoke(self) -> None:
        run_e7 = _load_run_e7_module()
        rng = random.Random(123)
        n_items = 40
        dim = 16
        stock_codes = [f"{10000 + i}" for i in range(n_items)]
        # 4 clusters of 10 items so cosine retrieval has clear signal
        centers = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(4)]
        vectors = []
        for i in range(n_items):
            c = centers[i // 10]
            v = [c[d] + 0.1 * rng.gauss(0, 1) for d in range(dim)]
            norm = math.sqrt(sum(x * x for x in v))
            vectors.append([x / norm for x in v])

        dataset = Dataset(item_ids=stock_codes, vectors=vectors, source="synthetic:e7")
        train_counts = {sc: 5 + (i % 7) for i, sc in enumerate(stock_codes)}

        queries = []
        for q_idx in range(12):
            cluster_start = (q_idx % 4) * 10
            basket = stock_codes[cluster_start : cluster_start + 4]
            queries.append(
                run_e7.BasketQuery(
                    invoice_id=f"SYN{q_idx:03d}",
                    target=basket[0],
                    context=tuple(basket[1:]),
                )
            )

        res = run_e7.run_e7_core(
            catalog_dataset=dataset,
            train_invoice_counts=train_counts,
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
        encoded = json.dumps(res)
        decoded = json.loads(encoded)
        self.assertIn(decoded["hypothesis"]["verdict"], ("SUPPORTED", "FALSIFIED"))
        # No invoice IDs or stock codes leaked into JSON output
        self.assertNotIn("SYN000", encoded)
        self.assertNotIn("10000", encoded)
        for cb_key in ("2", "4"):
            for run in decoded["methods"]["rkmeans_constrained"]["per_k_codebook_runs"][cb_key]:
                for cutoff in ("5", "10"):
                    self.assertEqual(run["per_k"][cutoff]["duplicate_prediction_rate"], 0.0)

    def test_make_e7_svg_regenerates_valid_xml_from_json(self) -> None:
        make_e7_svg = _load_make_e7_svg_module()
        repo_root = Path(__file__).resolve().parent.parent
        json_path = repo_root / "experiments" / "results" / "e7_online_retail_ii.json"
        committed_svg_path = repo_root / "examples" / "e7-retail-basket.svg"
        self.assertTrue(json_path.exists())
        self.assertTrue(committed_svg_path.exists())

        data = json.loads(json_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "e7_a.svg"
            out_b = Path(tmp) / "e7_b.svg"
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc_a = make_e7_svg.main(["--input", str(json_path), "--output", str(out_a)])
                rc_b = make_e7_svg.main(["--input", str(json_path), "--output", str(out_b)])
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
            self.assertEqual(root.attrib.get("aria-labelledby"), "e7-title e7-desc")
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
            rk = data["methods"]["rkmeans_constrained"]["aggregates"]
            k24_10 = rk["24"]["per_k"]["10"]
            k12_10 = rk["12"]["per_k"]["10"]

            expected_svg_snippets = [
                str(hyp["verdict"]).upper(),
                f"{hyp['H_exact']:.4f}",
                f"{hyp['H_pop']:.4f}",
                f"{k24_10['item_hit']['mean']:.4f} ± {k24_10['item_hit']['std']:.4f}",
                f"{k12_10['item_hit']['mean']:.4f} ± {k12_10['item_hit']['std']:.4f}",
                f"SID hit: {k24_10['sid_hit']['mean']:.4f}",
                f"SID hit: {k12_10['sid_hit']['mean']:.4f}",
                f"{hyp['retention_ratio_vs_exact'] * 100:.1f}%",
                "Zero-parameter scorer (not seq2seq)",
                "description-only embeddings",
                "one wholesale retailer",
                f"{data['cleaning_and_split']['n_queries_selected']} queries",
                "UCI Online Retail II (CC BY 4.0)",
            ]
            for snippet in expected_svg_snippets:
                with self.subTest(svg_snippet=snippet):
                    self.assertIn(snippet, svg_a)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc_missing = make_e7_svg.main(
                    ["--input", str(Path(tmp) / "missing.json"), "--output", str(out_a)]
                )
            self.assertEqual(rc_missing, 1)

    def test_docs_e7_numbers_match_results_json(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        data = json.loads(
            (repo_root / "experiments" / "results" / "e7_online_retail_ii.json").read_text(
                encoding="utf-8"
            )
        )
        readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
        exp_readme_text = (repo_root / "experiments" / "README.md").read_text(encoding="utf-8")

        hyp = data["hypothesis"]
        cs = data["cleaning_and_split"]
        exact_10 = data["methods"]["exact_cosine"]["per_k"]["10"]
        pop_10 = data["methods"]["train_popularity"]["per_k"]["10"]
        rk = data["methods"]["rkmeans_constrained"]["aggregates"]
        k24_10 = rk["24"]["per_k"]["10"]
        k12_10 = rk["12"]["per_k"]["10"]
        k24_diag = rk["24"]["diagnostics"]
        k12_diag = rk["12"]["diagnostics"]

        readme_snippets = [
            str(hyp["verdict"]).upper(),
            f"{hyp['H_exact']:.4f}",
            f"{hyp['H_rk24']:.4f}",
            f"{hyp['H_pop']:.4f}",
            f"{k12_10['item_hit']['mean']:.4f}",
            f"{k12_10['sid_hit']['mean']:.4f}",
            f"{k24_10['sid_hit']['mean']:.4f}",
            f"{hyp['retention_ratio_vs_exact'] * 100:.1f}%",
            f"N={cs['n_catalog']:,}",
            f"`{cs['n_queries_selected']}` held-out test queries",
            "experiments/E7_PROTOCOL.md",
            "experiments/results/e7_online_retail_ii.json",
            "examples/e7-retail-basket.svg",
        ]
        for snippet in readme_snippets:
            with self.subTest(readme_snippet=snippet):
                self.assertIn(snippet, readme_text)

        exp_snippets = [
            "## Preregistered Experiment E7",
            str(hyp["verdict"]).upper(),
            f"{cs['total_raw_rows']:,}",
            f"{cs['total_retained_rows']:,}",
            f"N_catalog = {cs['n_catalog']:,}",
            f"{cs['n_eligible_test_invoices']:,}",
            f"`{exact_10['item_hit']:.4f}`",
            f"`{exact_10['item_ndcg']:.4f}`",
            f"`{pop_10['item_hit']:.4f}`",
            f"`{pop_10['item_ndcg']:.4f}`",
            f"`{k24_10['item_hit']['mean']:.4f} ± {k24_10['item_hit']['std']:.4f}`",
            f"`{k24_10['sid_hit']['mean']:.4f} ± {k24_10['sid_hit']['std']:.4f}`",
            f"`{k12_10['item_hit']['mean']:.4f} ± {k12_10['item_hit']['std']:.4f}`",
            f"`{k12_10['sid_hit']['mean']:.4f} ± {k12_10['sid_hit']['std']:.4f}`",
            f"`{k24_diag['pre_suffix_collision_rate']['mean']:.4f} ± {k24_diag['pre_suffix_collision_rate']['std']:.4f}`",
            f"`{k12_diag['pre_suffix_collision_rate']['mean']:.4f} ± {k12_diag['pre_suffix_collision_rate']['std']:.4f}`",
            "Zhang et al.",
            "10.24432/C5CG6D",
            "CC BY 4.0",
        ]
        for snippet in exp_snippets:
            with self.subTest(exp_readme_snippet=snippet):
                self.assertIn(snippet, exp_readme_text)

        html_text = (repo_root / "docs" / "index.html").read_text(encoding="utf-8")
        html_snippets = [
            'id="sec-e7"',
            str(hyp["verdict"]).upper(),
            f"{hyp['H_exact']:.4f}",
            f"{hyp['H_rk24']:.4f}",
            f"{hyp['H_pop']:.4f}",
            f"{k12_10['item_hit']['mean']:.4f}",
            f"{k12_10['sid_hit']['mean']:.4f}",
            f"{k24_10['sid_hit']['mean']:.4f}",
            f"{k24_10['item_ndcg']['mean']:.4f}",
            f"{k12_10['item_ndcg']['mean']:.4f}",
            f"{k24_10['hit_inflation_ratio']['mean']:.4f}",
            f"{k12_10['hit_inflation_ratio']['mean']:.4f}",
            f"{k24_diag['pre_suffix_collision_rate']['mean']:.4f}",
            f"{k12_diag['pre_suffix_collision_rate']['mean']:.4f}",
            f"{hyp['retention_ratio_vs_exact'] * 100:.1f}%",
            f"N={cs['n_catalog']:,}",
            "experiments/E7_PROTOCOL.md",
            "experiments/results/e7_online_retail_ii.json",
            "examples/e7-retail-basket.svg",
            "10.24432/C5CG6D",
        ]
        for snippet in html_snippets:
            with self.subTest(html_snippet=snippet):
                self.assertIn(snippet, html_text)
        self.assertTrue((repo_root / "examples" / "e7-retail-basket.svg").is_file())


if __name__ == "__main__":
    unittest.main()
