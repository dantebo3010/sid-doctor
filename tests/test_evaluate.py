"""Unit tests for Collision-Corrected Evaluation (sid_doctor.evaluate & CLI)."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sid_doctor import cli
from sid_doctor import evaluate as eval_mod
from sid_doctor import sidfiles
from sid_doctor.evaluate import (
    CCE_CITATION,
    EVALUATE_HONESTY_CAVEAT,
    EvaluationQuery,
    evaluate_files,
    evaluate_predictions,
    load_predictions,
    parse_ks_arg,
)
from sid_doctor.sidfiles import SidCatalog


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class TestEvaluateMath(unittest.TestCase):
    def test_paper_worked_example(self) -> None:
        # Zhang et al., arXiv:2605.25330v2 worked example:
        # K=5, target at SID rank r=4, three singleton groups before it (p=4),
        # target group size g=3, m=min(3, max(0, 5-4+1))=2.
        # ItemHit@5 = 2/3, ItemNDCG@5 = (1/log2(5) + 1/log2(6))/3 ~= 0.273,
        # SID Hit@5 = 1.0, SID NDCG@5 = 1/log2(5) ~= 0.431.
        catalog = SidCatalog(
            item_ids=["s1", "s2", "s3", "t1", "t2", "t3", "s4"],
            codes=[
                (0, 0),  # singleton
                (0, 1),  # singleton
                (0, 2),  # singleton
                (1, 0),  # target collision group (g=3)
                (1, 0),
                (1, 0),
                (2, 0),  # singleton
            ],
            source="test:paper",
        )
        queries = [
            EvaluationQuery(
                query_id="q_paper",
                target="t1",
                predictions=((0, 0), (0, 1), (0, 2), (1, 0), (2, 0)),
            )
        ]
        rep = evaluate_predictions(catalog, queries, ks=[5])
        self.assertEqual(rep.n_queries, 1)
        self.assertEqual(rep.colliding_target_queries, 1)
        self.assertAlmostEqual(rep.colliding_target_query_rate, 1.0)
        m = rep.per_k[0]
        self.assertEqual(m.k, 5)
        self.assertAlmostEqual(m.sid_hit, 1.0)
        expected_sid_ndcg = 1.0 / math.log2(5)
        self.assertAlmostEqual(m.sid_ndcg, expected_sid_ndcg, places=12)
        self.assertAlmostEqual(m.sid_ndcg, 0.431, places=3)

        self.assertAlmostEqual(m.item_hit, 2.0 / 3.0, places=12)
        expected_item_ndcg = (1.0 / math.log2(5) + 1.0 / math.log2(6)) / 3.0
        self.assertAlmostEqual(m.item_ndcg, expected_item_ndcg, places=12)
        self.assertAlmostEqual(m.item_ndcg, 0.273, places=3)

        self.assertAlmostEqual(m.hit_inflation_ratio, 1.5, places=12)
        self.assertAlmostEqual(
            m.ndcg_inflation_ratio, expected_sid_ndcg / expected_item_ndcg, places=12
        )
        self.assertEqual(m.total_predictions, 5)
        self.assertEqual(m.invalid_predictions, 0)
        self.assertEqual(m.duplicate_predictions, 0)

    def test_g1_reduces_to_standard_metrics(self) -> None:
        catalog = SidCatalog(
            item_ids=["a", "b", "c", "d", "e"],
            codes=[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
            source="test:unique",
        )
        queries = [
            EvaluationQuery("q1", "a", ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4))),
            EvaluationQuery("q2", "c", ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4))),
            EvaluationQuery("q3", "e", ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4))),
        ]
        rep = evaluate_predictions(catalog, queries, ks=[1, 3, 5])
        self.assertEqual(rep.colliding_target_queries, 0)
        self.assertEqual(rep.colliding_target_query_rate, 0.0)
        for m in rep.per_k:
            self.assertAlmostEqual(m.item_hit, m.sid_hit, places=12)
            self.assertAlmostEqual(m.item_ndcg, m.sid_ndcg, places=12)
            self.assertAlmostEqual(m.hit_inflation_ratio, 1.0, places=12)
            self.assertAlmostEqual(m.ndcg_inflation_ratio, 1.0, places=12)

        # Verify exact standard values at K=3 (q1 at rank 1, q2 at rank 3, q3 absent)
        m3 = rep.per_k[1]
        self.assertEqual(m3.k, 3)
        self.assertAlmostEqual(m3.item_hit, 2.0 / 3.0, places=12)
        expected_ndcg3 = (1.0 / math.log2(2) + 1.0 / math.log2(4) + 0.0) / 3.0
        self.assertAlmostEqual(m3.item_ndcg, expected_ndcg3, places=12)

    def test_target_absent_and_empty_predictions(self) -> None:
        catalog = SidCatalog(
            item_ids=["a", "b"],
            codes=[(0, 1), (0, 2)],
            source="test:absent",
        )
        queries = [
            EvaluationQuery("q_miss", "b", ((0, 1),)),
            EvaluationQuery("q_empty", "a", ()),
        ]
        rep = evaluate_predictions(catalog, queries, ks=[5])
        m = rep.per_k[0]
        self.assertEqual(m.sid_hit, 0.0)
        self.assertEqual(m.sid_ndcg, 0.0)
        self.assertEqual(m.item_hit, 0.0)
        self.assertEqual(m.item_ndcg, 0.0)
        self.assertIsNone(m.hit_inflation_ratio)
        self.assertIsNone(m.ndcg_inflation_ratio)
        self.assertEqual(m.total_predictions, 1)

        # All queries empty -> total_predictions == 0, no division by zero
        rep_empty = evaluate_predictions(
            catalog, [EvaluationQuery("q_empty", "a", ())], ks=[5]
        )
        me = rep_empty.per_k[0]
        self.assertEqual(me.total_predictions, 0)
        self.assertEqual(me.invalid_prediction_rate, 0.0)
        self.assertEqual(me.duplicate_prediction_rate, 0.0)
        self.assertIsNone(me.hit_inflation_ratio)
        self.assertIsNone(me.ndcg_inflation_ratio)

    def test_p_greater_than_k_pushes_m_to_zero(self) -> None:
        # Big collision group of size 5 at rank 1 pushes target at rank 2 to p=6 > K=5 => m=0.
        catalog = SidCatalog(
            item_ids=["big1", "big2", "big3", "big4", "big5", "tgt"],
            codes=[(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 1)],
            source="test:big_prefix",
        )
        queries = [EvaluationQuery("q1", "tgt", ((0, 0), (1, 1)))]
        rep = evaluate_predictions(catalog, queries, ks=[5, 6])

        m5 = rep.per_k[0]
        self.assertEqual(m5.k, 5)
        self.assertAlmostEqual(m5.sid_hit, 1.0)
        self.assertAlmostEqual(m5.sid_ndcg, 1.0 / math.log2(3), places=12)
        self.assertEqual(m5.item_hit, 0.0)
        self.assertEqual(m5.item_ndcg, 0.0)
        self.assertIsNone(m5.hit_inflation_ratio)
        self.assertIsNone(m5.ndcg_inflation_ratio)

        # At K=6, p=6 <= 6 so m=1 and item_ndcg = 1/log2(6+1) = 1/log2(7).
        m6 = rep.per_k[1]
        self.assertEqual(m6.k, 6)
        self.assertAlmostEqual(m6.item_hit, 1.0)
        self.assertAlmostEqual(m6.item_ndcg, 1.0 / math.log2(7), places=12)

    def test_invalid_sids_occupy_rank_but_contribute_zero_items(self) -> None:
        catalog = SidCatalog(
            item_ids=["t", "other"],
            codes=[(1, 2), (2, 3)],
            source="test:invalid",
        )
        # Invalid SID (9, 9) at rank 1, target (1, 2) at rank 2, invalid (8, 8) at rank 3.
        queries = [EvaluationQuery("q1", "t", ((9, 9), (1, 2), (8, 8)))]
        rep = evaluate_predictions(catalog, queries, ks=[5])
        m = rep.per_k[0]
        # SID rank r=2 -> SID NDCG = 1/log2(3)
        self.assertAlmostEqual(m.sid_hit, 1.0)
        self.assertAlmostEqual(m.sid_ndcg, 1.0 / math.log2(3), places=12)
        # Preceding invalid SID contributes 0 expanded items -> p=1 -> ItemNDCG = 1/log2(2) = 1.0
        self.assertAlmostEqual(m.item_hit, 1.0)
        self.assertAlmostEqual(m.item_ndcg, 1.0, places=12)
        self.assertEqual(m.total_predictions, 3)
        self.assertEqual(m.invalid_predictions, 2)
        self.assertAlmostEqual(m.invalid_prediction_rate, 2.0 / 3.0, places=12)
        self.assertEqual(m.duplicate_predictions, 0)

    def test_duplicates_within_first_k_and_no_pull_from_k_plus_1(self) -> None:
        catalog = SidCatalog(
            item_ids=["a1", "a2", "tgt"],
            codes=[(0, 0), (0, 0), (1, 1)],
            source="test:dups",
        )
        # q1: [(0,0), (0,0), (1,1)] -> target at original rank r=3, distinct before r is {(0,0)} (size 2) => p=3.
        # q2: 5 duplicates of (0,0) followed by target at rank 6 -> at K=5 target must NOT be pulled in!
        queries = [
            EvaluationQuery("q1", "tgt", ((0, 0), (0, 0), (1, 1))),
            EvaluationQuery(
                "q2", "tgt", ((0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 1))
            ),
        ]
        rep = evaluate_predictions(catalog, queries, ks=[5, 6])

        m5 = rep.per_k[0]
        self.assertEqual(m5.k, 5)
        # q1 hits at r=3, p=3; q2 misses at K=5.
        self.assertAlmostEqual(m5.sid_hit, 0.5)
        self.assertAlmostEqual(m5.item_hit, 0.5)
        self.assertAlmostEqual(m5.sid_ndcg, (1.0 / math.log2(4) + 0.0) / 2.0, places=12)
        self.assertAlmostEqual(m5.item_ndcg, (1.0 / math.log2(4) + 0.0) / 2.0, places=12)
        self.assertEqual(m5.total_predictions, 8)  # 3 + 5
        self.assertEqual(m5.duplicate_predictions, 5)  # 1 + 4
        self.assertAlmostEqual(m5.duplicate_prediction_rate, 5.0 / 8.0, places=12)

        m6 = rep.per_k[1]
        self.assertEqual(m6.k, 6)
        # At K=6, q2 hits at original rank r=6, distinct preceding is {(0,0)} (size 2) => p=3.
        self.assertAlmostEqual(m6.sid_hit, 1.0)
        self.assertAlmostEqual(m6.item_hit, 1.0)
        expected_sid_ndcg6 = (1.0 / math.log2(4) + 1.0 / math.log2(7)) / 2.0
        expected_item_ndcg6 = (1.0 / math.log2(4) + 1.0 / math.log2(4)) / 2.0
        self.assertAlmostEqual(m6.sid_ndcg, expected_sid_ndcg6, places=12)
        self.assertAlmostEqual(m6.item_ndcg, expected_item_ndcg6, places=12)

    def test_duplicate_target_uses_first_occurrence(self) -> None:
        catalog = SidCatalog(
            item_ids=["t"],
            codes=[(0, 1)],
            source="test:dup_tgt",
        )
        queries = [EvaluationQuery("q1", "t", ((0, 1), (0, 1), (0, 1)))]
        rep = evaluate_predictions(catalog, queries, ks=[5])
        m = rep.per_k[0]
        self.assertAlmostEqual(m.sid_ndcg, 1.0, places=12)
        self.assertAlmostEqual(m.item_ndcg, 1.0, places=12)
        self.assertEqual(m.duplicate_predictions, 2)


class TestEvaluateValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = SidCatalog(
            item_ids=["item-1", "item-2"],
            codes=[(0, 1, 2), (1, 0, 0)],
            source="test:cat",
        )

    def test_parse_ks_arg(self) -> None:
        self.assertEqual(parse_ks_arg("10,5,1"), [1, 5, 10])
        self.assertEqual(parse_ks_arg(" 5 "), [5])
        for bad in ("", "0", "-5", "5,5", "5,,10", "abc", "5.5"):
            with self.assertRaises(ValueError):
                parse_ks_arg(bad)

    def test_blank_lines_skipped_and_csv_catalog_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cat_csv = tmp_path / "catalog.csv"
            cat_csv.write_text(
                "id,l0,l1,l2\nitem-1,0,1,2\nitem-2,1,0,0\n", encoding="utf-8"
            )
            preds = tmp_path / "preds.ndjson"
            preds.write_text(
                '\n{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}\n\n',
                encoding="utf-8",
            )
            rep = evaluate_files(cat_csv, preds, ks=[5])
            self.assertEqual(rep.n_queries, 1)
            self.assertAlmostEqual(rep.per_k[0].item_hit, 1.0)
            self.assertEqual(rep.predictions_source, "ndjson:preds.ndjson")

            preds_upper = tmp_path / "PREDS.NDJSON"
            preds_upper.write_text(
                '{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}\n',
                encoding="utf-8",
            )
            rep_upper = evaluate_files(cat_csv, preds_upper, ks=[5])
            self.assertEqual(rep_upper.predictions_source, "ndjson:PREDS.NDJSON")

            preds_jsonl = tmp_path / "preds.jsonl"
            preds_jsonl.write_text(
                '{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}\n',
                encoding="utf-8",
            )
            rep_jsonl = evaluate_files(cat_csv, preds_jsonl, ks=[5])
            self.assertEqual(rep_jsonl.predictions_source, "jsonl:preds.jsonl")

    def test_validation_errors_with_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing file
            with self.assertRaises(FileNotFoundError):
                load_predictions(tmp_path / "missing.jsonl", self.catalog)

            # Directory path
            with self.assertRaises(ValueError):
                load_predictions(tmp_path, self.catalog)

            # Unsupported file extensions rejected
            for bad_name in ("preds.json", "preds.csv", "preds.txt", "preds"):
                bad_ext = _write_jsonl(
                    tmp_path / bad_name,
                    [{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}],
                )
                with self.assertRaisesRegex(
                    ValueError, r"Unsupported predictions file extension.*\.jsonl, \.ndjson"
                ):
                    load_predictions(bad_ext, self.catalog)

            # Empty / blank-only file
            empty = tmp_path / "empty.jsonl"
            empty.write_text("\n   \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "contains no queries"):
                load_predictions(empty, self.catalog)

            # Malformed JSON on line 2
            bad_json = tmp_path / "bad.jsonl"
            bad_json.write_text(
                '{"query_id": "q1", "target": "item-1", "predictions": []}\n{bad\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_predictions(bad_json, self.catalog)

            # Non-object JSON line
            non_obj = tmp_path / "non_obj.jsonl"
            non_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                load_predictions(non_obj, self.catalog)

            # Duplicate query_id
            dup_qid = _write_jsonl(
                tmp_path / "dup_qid.jsonl",
                [
                    {"query_id": "q1", "target": "item-1", "predictions": []},
                    {"query_id": "q1", "target": "item-2", "predictions": []},
                ],
            )
            with self.assertRaisesRegex(ValueError, "Duplicate query_id.*line 2.*line 1"):
                load_predictions(dup_qid, self.catalog)

            # Empty query_id
            empty_qid = _write_jsonl(
                tmp_path / "empty_qid.jsonl",
                [{"query_id": "   ", "target": "item-1", "predictions": []}],
            )
            with self.assertRaisesRegex(ValueError, "query_id.*line 1"):
                load_predictions(empty_qid, self.catalog)

            # Target not in catalog
            missing_tgt = _write_jsonl(
                tmp_path / "missing_tgt.jsonl",
                [{"query_id": "q1", "target": "ghost-item", "predictions": []}],
            )
            with self.assertRaisesRegex(ValueError, "ghost-item.*line 1"):
                load_predictions(missing_tgt, self.catalog)

            # Wrong prediction SID length
            wrong_len = _write_jsonl(
                tmp_path / "wrong_len.jsonl",
                [{"query_id": "q1", "target": "item-1", "predictions": [[0, 1]]}],
            )
            with self.assertRaisesRegex(ValueError, "length mismatch.*line 1"):
                load_predictions(wrong_len, self.catalog)

            # Negative token
            neg_tok = _write_jsonl(
                tmp_path / "neg.jsonl",
                [{"query_id": "q1", "target": "item-1", "predictions": [[0, -1, 2]]}],
            )
            with self.assertRaisesRegex(ValueError, "Negative token.*line 1"):
                load_predictions(neg_tok, self.catalog)

            # Boolean token rejected
            bool_tok = _write_jsonl(
                tmp_path / "bool.jsonl",
                [{"query_id": "q1", "target": "item-1", "predictions": [[True, 1, 2]]}],
            )
            with self.assertRaisesRegex(ValueError, "Boolean token.*line 1"):
                load_predictions(bool_tok, self.catalog)

            # Float token rejected
            float_tok = _write_jsonl(
                tmp_path / "float.jsonl",
                [{"query_id": "q1", "target": "item-1", "predictions": [[0.5, 1, 2]]}],
            )
            with self.assertRaisesRegex(ValueError, "Non-integer token.*line 1"):
                load_predictions(float_tok, self.catalog)

            # String token rejected
            str_tok = _write_jsonl(
                tmp_path / "str.jsonl",
                [{"query_id": "q1", "target": "item-1", "predictions": [["0", 1, 2]]}],
            )
            with self.assertRaisesRegex(ValueError, "Non-integer token.*line 1"):
                load_predictions(str_tok, self.catalog)

            # Non-list predictions
            bad_preds = _write_jsonl(
                tmp_path / "bad_preds.jsonl",
                [{"query_id": "q1", "target": "item-1", "predictions": "nope"}],
            )
            with self.assertRaisesRegex(ValueError, "must be a list.*line 1"):
                load_predictions(bad_preds, self.catalog)

            # Cap on predictions per query
            many_preds = _write_jsonl(
                tmp_path / "many_preds.jsonl",
                [
                    {
                        "query_id": "q1",
                        "target": "item-1",
                        "predictions": [[0, 1, 2], [1, 0, 0], [0, 1, 2]],
                    }
                ],
            )
            with mock.patch.object(eval_mod, "MAX_PREDICTIONS_PER_QUERY", 2):
                with self.assertRaisesRegex(ValueError, "MAX_PREDICTIONS_PER_QUERY"):
                    load_predictions(many_preds, self.catalog)

            # Cap on queries
            two_queries = _write_jsonl(
                tmp_path / "two_q.jsonl",
                [
                    {"query_id": "q1", "target": "item-1", "predictions": []},
                    {"query_id": "q2", "target": "item-2", "predictions": []},
                ],
            )
            with mock.patch.object(eval_mod, "MAX_EVAL_QUERIES", 1):
                with self.assertRaisesRegex(ValueError, "MAX_EVAL_QUERIES"):
                    load_predictions(two_queries, self.catalog)


class TestEvaluateCliAndExample(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_cli_json_markdown_and_terminal_on_example(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        sids_path = repo_root / "examples" / "sids_before.jsonl"
        preds_path = repo_root / "examples" / "predictions_cce.jsonl"

        # Terminal output
        rc, stdout, stderr = self._run_cli(
            [
                "evaluate",
                "--sids",
                str(sids_path),
                "--predictions",
                str(preds_path),
                "--k",
                "5,10",
            ]
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn("Collision-Corrected Evaluation (CCE)", stdout)
        self.assertIn("arXiv:2605.25330v2", stdout)
        self.assertIn("0.5333", stdout)

        # JSON output
        rc, stdout, stderr = self._run_cli(
            [
                "evaluate",
                "--sids",
                str(sids_path),
                "--predictions",
                str(preds_path),
                "--k",
                "5,10",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(payload["n_queries"], 5)
        self.assertEqual(payload["colliding_target_queries"], 2)
        self.assertEqual(payload["ks"], [5, 10])
        self.assertEqual(payload["citation"], CCE_CITATION)
        self.assertEqual(payload["honesty_caveat"], EVALUATE_HONESTY_CAVEAT)
        self.assertEqual(len(payload["per_k"]), 2)
        k5 = payload["per_k"][0]
        self.assertEqual(k5["k"], 5)
        self.assertAlmostEqual(k5["sid_hit"], 0.8, places=6)
        self.assertAlmostEqual(k5["item_hit"], 8.0 / 15.0, places=6)
        self.assertAlmostEqual(k5["hit_inflation_ratio"], 1.5, places=6)
        self.assertEqual(k5["total_predictions"], 25)
        self.assertEqual(k5["invalid_predictions"], 1)
        self.assertEqual(k5["duplicate_predictions"], 1)

        # Markdown report to file and to stdout ('-')
        with tempfile.TemporaryDirectory() as tmp:
            report_file = Path(tmp) / "nested" / "eval.md"
            rc, stdout, stderr = self._run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(sids_path),
                    "--predictions",
                    str(preds_path),
                    "--report",
                    str(report_file),
                ]
            )
            self.assertEqual(rc, 0, stderr)
            self.assertTrue(report_file.exists())
            md = report_file.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Collision-Corrected Evaluation (CCE)", md)
            self.assertIn("| K | SID Hit@K | ItemHit@K |", md)
            self.assertIn("arXiv:2605.25330v2", md)

        rc, stdout, stderr = self._run_cli(
            [
                "evaluate",
                "--sids",
                str(sids_path),
                "--predictions",
                str(preds_path),
                "--report",
                "-",
            ]
        )
        self.assertEqual(rc, 0, stderr)
        self.assertTrue(stdout.startswith("# sid-doctor Collision-Corrected Evaluation (CCE)"))

    def test_cli_null_inflation_ratio_in_json_and_na_in_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sids = _write_jsonl(
                tmp_path / "sids.jsonl",
                [{"id": "i1", "sid": [0, 0]}, {"id": "i2", "sid": [1, 1]}],
            )
            preds = _write_jsonl(
                tmp_path / "preds.jsonl",
                [{"query_id": "q1", "target": "i2", "predictions": [[0, 0]]}],
            )
            rc, stdout, stderr = self._run_cli(
                ["evaluate", "--sids", str(sids), "--predictions", str(preds), "--k", "5", "--json"]
            )
            self.assertEqual(rc, 0, stderr)
            payload = json.loads(stdout)
            self.assertIsNone(payload["per_k"][0]["hit_inflation_ratio"])
            self.assertIsNone(payload["per_k"][0]["ndcg_inflation_ratio"])

            rc, stdout, stderr = self._run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(sids),
                    "--predictions",
                    str(preds),
                    "--k",
                    "5",
                    "--report",
                    "-",
                ]
            )
            self.assertEqual(rc, 0, stderr)
            self.assertIn("| n/a |", stdout)

    def test_cli_error_exit_code(self) -> None:
        rc, _, stderr = self._run_cli(
            ["evaluate", "--sids", "nope.jsonl", "--predictions", "nope2.jsonl"]
        )
        self.assertEqual(rc, 1)
        self.assertTrue(stderr.startswith("error:"))


class TestEvaluateGzipPredictions(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = SidCatalog(
            item_ids=["item-1", "item-2"],
            codes=[(0, 1, 2), (1, 0, 0)],
            source="test:cat",
        )

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_gzipped_vs_plain_identical_metrics_on_example(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        sids_path = repo_root / "examples" / "sids_before.jsonl"
        preds_path = repo_root / "examples" / "predictions_cce.jsonl"
        raw_bytes = preds_path.read_bytes()

        plain_rep = evaluate_files(sids_path, preds_path, ks=[5, 10])
        self.assertEqual(plain_rep.predictions_source, "jsonl:predictions_cce.jsonl")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for name, expected_source in (
                ("predictions_cce.jsonl.gz", "jsonl.gz:predictions_cce.jsonl.gz"),
                ("predictions_cce.ndjson.gz", "ndjson.gz:predictions_cce.ndjson.gz"),
                ("PREDS.NDJSON.GZ", "ndjson.gz:PREDS.NDJSON.GZ"),
            ):
                gz_path = tmp_path / name
                gz_path.write_bytes(gzip.compress(raw_bytes))
                gz_rep = evaluate_files(sids_path, gz_path, ks=[5, 10])

                self.assertEqual(gz_rep.predictions_source, expected_source)
                self.assertEqual(gz_rep.catalog_source, plain_rep.catalog_source)
                self.assertEqual(gz_rep.n_catalog_items, plain_rep.n_catalog_items)
                self.assertEqual(gz_rep.levels, plain_rep.levels)
                self.assertEqual(gz_rep.unique_catalog_sids, plain_rep.unique_catalog_sids)
                self.assertEqual(gz_rep.n_queries, plain_rep.n_queries)
                self.assertEqual(
                    gz_rep.colliding_target_queries, plain_rep.colliding_target_queries
                )
                self.assertEqual(gz_rep.ks, plain_rep.ks)
                self.assertEqual(gz_rep.per_k, plain_rep.per_k)

    def test_reject_corrupt_truncated_empty_and_non_utf8_gzip(self) -> None:
        valid_bytes = gzip.compress(
            b'{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Non-gzip payload
            p_plain = tmp_path / "not_gzip.jsonl.gz"
            p_plain.write_bytes(b"not a gzip stream")
            with self.assertRaisesRegex(
                ValueError, r"Invalid, corrupt, or truncated gzip predictions file"
            ):
                load_predictions(p_plain, self.catalog)

            # Truncated gzip (cut mid-header and missing trailer)
            for cut in (4, len(valid_bytes) - 4):
                p_trunc = tmp_path / f"trunc_{cut}.jsonl.gz"
                p_trunc.write_bytes(valid_bytes[:cut])
                with self.assertRaisesRegex(
                    ValueError, r"Invalid, corrupt, or truncated gzip predictions file"
                ):
                    load_predictions(p_trunc, self.catalog)

            # 0-byte file
            p_zero = tmp_path / "zero.jsonl.gz"
            p_zero.write_bytes(b"")
            with self.assertRaisesRegex(
                ValueError, r"Invalid, corrupt, or truncated gzip predictions file.*empty"
            ):
                load_predictions(p_zero, self.catalog)

            # Valid gzip containing invalid UTF-8
            p_utf8 = tmp_path / "bad_utf8.jsonl.gz"
            p_utf8.write_bytes(gzip.compress(b"\xff\xfe\xfd"))
            with self.assertRaisesRegex(
                ValueError, r"Gzipped predictions file 'bad_utf8\.jsonl\.gz' is not valid UTF-8"
            ):
                load_predictions(p_utf8, self.catalog)

            # Valid gzip containing no queries
            p_empty = tmp_path / "empty.jsonl.gz"
            p_empty.write_bytes(gzip.compress(b"\n   \n"))
            with self.assertRaisesRegex(ValueError, "contains no queries"):
                load_predictions(p_empty, self.catalog)

    def test_gzip_oversize_cap_and_query_caps(self) -> None:
        payload = (
            b'{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}\n'
            b'{"query_id": "q2", "target": "item-2", "predictions": [[1, 0, 0], [0, 1, 2]]}\n'
        )
        payload_len = len(payload)
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "preds.jsonl.gz"
            gz_path.write_bytes(gzip.compress(payload))

            # Exact cap passes
            with mock.patch.object(sidfiles, "MAX_GZIP_DECOMPRESSED_BYTES", payload_len):
                queries = load_predictions(gz_path, self.catalog)
                self.assertEqual(len(queries), 2)

            # One byte below decompressed size fails cleanly
            with mock.patch.object(sidfiles, "MAX_GZIP_DECOMPRESSED_BYTES", payload_len - 1):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"Decompressed size of gzipped predictions file 'preds\.jsonl\.gz' "
                    rf"exceeds safety cap MAX_GZIP_DECOMPRESSED_BYTES={payload_len - 1}",
                ):
                    load_predictions(gz_path, self.catalog)

            # Existing query and per-query prediction caps remain enforced
            with mock.patch.object(eval_mod, "MAX_EVAL_QUERIES", 1):
                with self.assertRaisesRegex(ValueError, "MAX_EVAL_QUERIES"):
                    load_predictions(gz_path, self.catalog)

            with mock.patch.object(eval_mod, "MAX_PREDICTIONS_PER_QUERY", 1):
                with self.assertRaisesRegex(ValueError, "MAX_PREDICTIONS_PER_QUERY"):
                    load_predictions(gz_path, self.catalog)

    def test_reject_unsupported_gzip_extensions(self) -> None:
        payload = gzip.compress(
            b'{"query_id": "q1", "target": "item-1", "predictions": [[0, 1, 2]]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for bad_name in ("preds.json.gz", "preds.txt.gz", "preds.csv.gz", "preds.gz"):
                bad_path = tmp_path / bad_name
                bad_path.write_bytes(payload)
                with self.assertRaisesRegex(
                    ValueError,
                    r"Unsupported gzipped predictions file extension.*\.jsonl\.gz, \.ndjson\.gz",
                ):
                    load_predictions(bad_path, self.catalog)

    def test_cli_evaluate_with_gzipped_predictions(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        sids_path = repo_root / "examples" / "sids_before.jsonl"
        preds_path = repo_root / "examples" / "predictions_cce.jsonl"

        rc_plain, out_plain, err_plain = self._run_cli(
            [
                "evaluate",
                "--sids",
                str(sids_path),
                "--predictions",
                str(preds_path),
                "--k",
                "5,10",
                "--json",
            ]
        )
        self.assertEqual(rc_plain, 0, err_plain)
        plain_payload = json.loads(out_plain)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gz_preds = tmp_path / "predictions_cce.jsonl.gz"
            gz_preds.write_bytes(gzip.compress(preds_path.read_bytes()))

            # JSON mode matches plain metrics and reports honest gzipped predictions_source
            rc_gz, out_gz, err_gz = self._run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(sids_path),
                    "--predictions",
                    str(gz_preds),
                    "--k",
                    "5,10",
                    "--json",
                ]
            )
            self.assertEqual(rc_gz, 0, err_gz)
            gz_payload = json.loads(out_gz)
            self.assertEqual(
                gz_payload["predictions_source"], "jsonl.gz:predictions_cce.jsonl.gz"
            )
            self.assertEqual(gz_payload["per_k"], plain_payload["per_k"])
            self.assertEqual(gz_payload["n_queries"], plain_payload["n_queries"])

            # Terminal mode includes gzipped predictions_source
            rc_term, out_term, err_term = self._run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(sids_path),
                    "--predictions",
                    str(gz_preds),
                    "--k",
                    "5,10",
                ]
            )
            self.assertEqual(rc_term, 0, err_term)
            self.assertIn("jsonl.gz:predictions_cce.jsonl.gz", out_term)
            self.assertIn("0.5333", out_term)

            # Quality gates still work identically (exit code 3 on failure)
            rc_gate, _, _ = self._run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(sids_path),
                    "--predictions",
                    str(gz_preds),
                    "--k",
                    "5",
                    "--min-item-hit",
                    "0.90",
                ]
            )
            self.assertEqual(rc_gate, 3)

            # Unsupported .json.gz fails cleanly with exit code 1
            bad_gz = tmp_path / "preds.json.gz"
            bad_gz.write_bytes(gzip.compress(preds_path.read_bytes()))
            rc_bad, _, err_bad = self._run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(sids_path),
                    "--predictions",
                    str(bad_gz),
                ]
            )
            self.assertEqual(rc_bad, 1)
            self.assertIn("Unsupported gzipped predictions file extension", err_bad)


class TestEvaluateOptimizedEquivalence(unittest.TestCase):
    def test_single_pass_multi_k_matches_per_k_reference_bit_for_bit(self) -> None:
        from collections import Counter
        import random

        rng = random.Random(2026)
        n_items = 200
        # Deliberately skewed small codes to create large collision groups (up to ~10+)
        codes = [(rng.randrange(5), rng.randrange(5), rng.randrange(4)) for _ in range(n_items)]
        item_ids = [f"item_{i}" for i in range(n_items)]
        catalog = SidCatalog(item_ids=item_ids, codes=codes, source="test:equiv")
        item_to_sid = dict(zip(item_ids, codes))
        group_sizes = dict(Counter(codes))

        invalid_a = (99, 99, 99)
        invalid_b = (88, 88, 88)
        queries: list[EvaluationQuery] = []
        for qi in range(150):
            target = item_ids[rng.randrange(n_items)]
            target_sid = item_to_sid[target]
            mode = qi % 6
            if mode == 0:
                preds: tuple[tuple[int, ...], ...] = ()
            elif mode == 1:
                # Duplicate invalid SIDs + target
                preds = (invalid_a, invalid_a, target_sid, invalid_b)
            elif mode == 2:
                # Short list where m still grows at larger K
                preds = (codes[rng.randrange(n_items)], target_sid)
            else:
                k_len = rng.randrange(1, 25)
                plist = [codes[rng.randrange(n_items)] for _ in range(k_len)]
                if rng.random() < 0.75:
                    plist[rng.randrange(k_len)] = target_sid
                if rng.random() < 0.25:
                    plist[rng.randrange(k_len)] = invalid_a
                if k_len >= 2 and rng.random() < 0.35:
                    pos = rng.randrange(k_len - 1)
                    plist[pos + 1] = plist[pos]
                preds = tuple(plist)
            queries.append(EvaluationQuery(query_id=f"q_{qi}", target=target, predictions=preds))

        # Include a K above _INV_LOG2_TABLE_CAP to exercise fallback math.log2 path too
        ks = [1, 3, 5, 10, 20, eval_mod._INV_LOG2_TABLE_CAP + 50]
        rep = evaluate_predictions(catalog, queries, ks=ks)

        for k_idx, k in enumerate(ks):
            s_hit = s_ndcg = i_hit = i_ndcg = 0.0
            t_preds = t_inv = t_dup = 0
            for q in queries:
                sh, sn, ih, in_, np_, ni, nd = eval_mod._evaluate_query_at_k(
                    item_to_sid[q.target], q.predictions, group_sizes, k
                )
                s_hit += sh
                s_ndcg += sn
                i_hit += ih
                i_ndcg += in_
                t_preds += np_
                t_inv += ni
                t_dup += nd
            m = rep.per_k[k_idx]
            self.assertEqual(m.k, k)
            self.assertEqual(m.sid_hit, s_hit / len(queries))
            self.assertEqual(m.sid_ndcg, s_ndcg / len(queries))
            self.assertEqual(m.item_hit, i_hit / len(queries))
            self.assertEqual(m.item_ndcg, i_ndcg / len(queries))
            self.assertEqual(m.total_predictions, t_preds)
            self.assertEqual(m.invalid_predictions, t_inv)
            self.assertEqual(m.duplicate_predictions, t_dup)

    def test_loader_and_in_memory_validation_edge_cases(self) -> None:
        catalog = SidCatalog(
            item_ids=["item-1", "item-2"],
            codes=[(0, 1, 2), (1, 0, 0)],
            source="test:edge",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Trailing data after valid JSON object -> Extra data error with line number
            trailing = tmp_path / "trailing.jsonl"
            trailing.write_text(
                '{"query_id": "q1", "target": "item-1", "predictions": []} trailing\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"Invalid JSON.*line 1.*Extra data"):
                load_predictions(trailing, catalog)

            # UTF-8 BOM on line 1 -> rejected with line 1 JSON error
            bom = tmp_path / "bom.jsonl"
            bom.write_text(
                '\ufeff{"query_id": "q1", "target": "item-1", "predictions": []}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"Invalid JSON.*line 1"):
                load_predictions(bom, catalog)

            # Invalid token at non-zero prediction index reports exact prediction[2], level 1
            bad_idx = _write_jsonl(
                tmp_path / "bad_idx.jsonl",
                [
                    {
                        "query_id": "q1",
                        "target": "item-1",
                        "predictions": [[0, 1, 2], [1, 0, 0], [0, True, 2]],
                    }
                ],
            )
            with self.assertRaisesRegex(
                ValueError, r"Boolean token True.*prediction\[2\], level 1"
            ):
                load_predictions(bad_idx, catalog)

            # Non-list prediction at non-zero index reports prediction[1]
            bad_type = _write_jsonl(
                tmp_path / "bad_type.jsonl",
                [
                    {
                        "query_id": "q1",
                        "target": "item-1",
                        "predictions": [[0, 1, 2], "not-a-list"],
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, r"got str.*prediction\[1\]"):
                load_predictions(bad_type, catalog)

        # In-memory evaluate_predictions rejects bool/negative/non-int tokens with exact indices
        with self.assertRaisesRegex(
            ValueError, r"Invalid token True in prediction\[1\] level 2 for query 'q1'"
        ):
            evaluate_predictions(
                catalog,
                [EvaluationQuery("q1", "item-1", ((0, 1, 2), (1, 0, True)))],
                ks=[5],
            )
        with self.assertRaisesRegex(
            ValueError, r"Invalid token -3 in prediction\[0\] level 1 for query 'q1'"
        ):
            evaluate_predictions(
                catalog,
                [EvaluationQuery("q1", "item-1", ((0, -3, 2),))],
                ks=[5],
            )

        # int/str subclasses remain accepted in evaluate_predictions
        class MyInt(int):
            pass

        class MyStr(str):
            pass

        rep = evaluate_predictions(
            catalog,
            [EvaluationQuery(MyStr("q_sub"), "item-1", ((MyInt(0), MyInt(1), MyInt(2)),))],
            ks=[5],
        )
        self.assertAlmostEqual(rep.per_k[0].item_hit, 1.0)


if __name__ == "__main__":
    unittest.main()
