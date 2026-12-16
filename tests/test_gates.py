"""Tests for opt-in CI quality gates (`src/sid_doctor/gates.py` and CLI)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from sid_doctor import (
    GATE_FAILURE_EXIT_CODE,
    CutoffMetrics,
    PrefixAri,
    build_audit_gates,
    build_compare_gates,
    build_diagnostic_gates,
    build_evaluate_gates,
    evaluate_gates,
    validate_ari_threshold,
    validate_health_score_threshold,
    validate_rate_threshold,
    validate_report_dict,
)
from sid_doctor.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
SIDS_BEFORE = REPO_ROOT / "examples" / "sids_before.jsonl"
SIDS_AFTER = REPO_ROOT / "examples" / "sids_after.jsonl"
PREDICTIONS_CCE = REPO_ROOT / "examples" / "predictions_cce.jsonl"


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestGateValidationAndEvaluation(unittest.TestCase):
    def test_validate_rate_threshold_valid_and_invalid(self) -> None:
        self.assertIsNone(validate_rate_threshold(None, "--max-collision-rate"))
        self.assertEqual(validate_rate_threshold(0.0, "--max-collision-rate"), 0.0)
        self.assertEqual(validate_rate_threshold(-0.0, "--max-collision-rate"), 0.0)
        self.assertEqual(validate_rate_threshold(1.0, "--max-collision-rate"), 1.0)
        self.assertEqual(validate_rate_threshold(0.25, "--max-collision-rate"), 0.25)

        for bad in (-0.001, 1.001, float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                validate_rate_threshold(bad, "--max-collision-rate")  # type: ignore[arg-type]

    def test_validate_health_score_threshold_valid_and_invalid(self) -> None:
        self.assertIsNone(validate_health_score_threshold(None))
        self.assertEqual(validate_health_score_threshold(0.0), 0.0)
        self.assertEqual(validate_health_score_threshold(-0.0), 0.0)
        self.assertEqual(validate_health_score_threshold(100.0), 100.0)
        self.assertEqual(validate_health_score_threshold(72.5), 72.5)

        for bad in (-0.1, 100.1, float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                validate_health_score_threshold(bad)  # type: ignore[arg-type]

    def test_validate_ari_threshold_valid_and_invalid(self) -> None:
        self.assertIsNone(validate_ari_threshold(None, "--min-prefix1-ari"))
        self.assertEqual(validate_ari_threshold(-1.0, "--min-prefix1-ari"), -1.0)
        self.assertEqual(validate_ari_threshold(-0.25, "--min-prefix1-ari"), -0.25)
        self.assertEqual(validate_ari_threshold(-0.0, "--min-prefix1-ari"), 0.0)
        self.assertEqual(validate_ari_threshold(0.0, "--min-prefix1-ari"), 0.0)
        self.assertEqual(validate_ari_threshold(1.0, "--min-prefix1-ari"), 1.0)

        for bad in (-1.001, 1.001, float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                validate_ari_threshold(bad, "--min-prefix1-ari")  # type: ignore[arg-type]

    def test_compare_gate_evaluation_mapping_nested_and_missing_prefix1(self) -> None:
        # Mapping evaluation works cleanly
        specs = build_compare_gates(min_prefix1_ari=0.5, min_full_code_ari=-0.2)
        ev_map = evaluate_gates({"prefix1_ari": 0.5, "full_code_ari": -0.2}, specs)
        self.assertTrue(ev_map.passed)
        self.assertEqual(ev_map.failed_count, 0)

        # Nested prefix_ari lookup on CompareReport-shaped object
        cmp_obj = SimpleNamespace(
            prefix_ari=[PrefixAri(prefix_len=2, ari=0.9), PrefixAri(prefix_len=1, ari=0.4)],
            full_code_ari=-0.3,
        )
        ev_fail = evaluate_gates(cmp_obj, specs)
        self.assertFalse(ev_fail.passed)
        self.assertEqual(ev_fail.failed_count, 2)
        self.assertEqual([r.actual for r in ev_fail.results], [0.4, -0.3])

        # Missing prefix_len=1 raises clean ValueError (never silent pass or IndexError)
        missing_p1 = SimpleNamespace(prefix_ari=[], full_code_ari=0.8)
        with self.assertRaises(ValueError):
            evaluate_gates(missing_p1, build_compare_gates(min_prefix1_ari=0.5))

        # Non-finite metric raises clean ValueError (never silent pass on NaN)
        nan_metric = SimpleNamespace(
            prefix_ari=[PrefixAri(prefix_len=1, ari=float("nan"))],
            full_code_ari=0.8,
        )
        with self.assertRaises(ValueError):
            evaluate_gates(nan_metric, build_compare_gates(min_prefix1_ari=0.5))

    def test_inclusive_pass_boundaries_and_all_failures_reported(self) -> None:
        dummy_report = SimpleNamespace(
            collision_rate=0.25,
            mean_codebook_utilization=0.75,
            exact_uniform_unconstrained_invalid_rate=0.80,
            health_score=70.0,
        )

        # Exact boundary equality passes inclusively for both <= and >=
        audit_specs = build_audit_gates(
            max_collision_rate=0.25,
            min_codebook_utilization=0.75,
            max_uniform_invalid_rate=0.80,
        )
        ev_pass = evaluate_gates(dummy_report, audit_specs)
        self.assertTrue(ev_pass.passed)
        self.assertEqual(ev_pass.failed_count, 0)
        self.assertEqual(ev_pass.total_count, 3)
        self.assertTrue(all(r.passed for r in ev_pass.results))

        diag_specs = build_diagnostic_gates(
            max_collision_rate=0.25,
            min_health_score=70.0,
            min_codebook_utilization=0.75,
        )
        ev_diag_pass = evaluate_gates(dummy_report, diag_specs)
        self.assertTrue(ev_diag_pass.passed)
        self.assertEqual(ev_diag_pass.failed_count, 0)

        # Strict failure: all 3 failing gates evaluated and reported
        strict_specs = build_audit_gates(
            max_collision_rate=0.249999,
            min_codebook_utilization=0.750001,
            max_uniform_invalid_rate=0.799999,
        )
        ev_fail = evaluate_gates(dummy_report, strict_specs)
        self.assertFalse(ev_fail.passed)
        self.assertEqual(ev_fail.failed_count, 3)
        self.assertEqual(ev_fail.total_count, 3)
        self.assertEqual(
            [r.flag for r in ev_fail.results],
            [
                "--max-collision-rate",
                "--min-codebook-utilization",
                "--max-uniform-invalid-rate",
            ],
        )
        self.assertTrue(all(not r.passed for r in ev_fail.results))


class TestAuditCLIGates(unittest.TestCase):
    def test_audit_defaults_unchanged_without_gates(self) -> None:
        code, out, err = _run_cli(["audit", str(SIDS_BEFORE), "--codebook-size", "4"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertNotIn("Quality Gates", out)

        code_j, out_j, err_j = _run_cli(
            ["audit", str(SIDS_BEFORE), "--codebook-size", "4", "--json"]
        )
        self.assertEqual(code_j, 0)
        self.assertEqual(err_j, "")
        data = json.loads(out_j)
        self.assertNotIn("gates", data)

    def test_audit_pass_and_inclusive_boundary(self) -> None:
        # sids_before.jsonl with K=4 has exact collision_rate=0.25,
        # mean_codebook_utilization=10/12 (0.8333333333333334),
        # exact_uniform_unconstrained_invalid_rate=55/64 (0.859375).
        code, out, err = _run_cli(
            [
                "audit",
                str(SIDS_BEFORE),
                "--codebook-size",
                "4",
                "--max-collision-rate",
                "0.25",
                "--min-codebook-utilization",
                "0.8",
                "--max-uniform-invalid-rate",
                "0.859375",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Quality Gates (PASS: 3/3 passed)", out)
        self.assertIn("PASS  --max-collision-rate", out)
        self.assertIn("PASS  --min-codebook-utilization", out)
        self.assertIn("PASS  --max-uniform-invalid-rate", out)

    def test_audit_multiple_failures_all_reported_and_artifacts_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "audit.md"
            svg_path = Path(tmp) / "audit.svg"
            code, out, err = _run_cli(
                [
                    "audit",
                    str(SIDS_BEFORE),
                    "--codebook-size",
                    "4",
                    "--max-collision-rate",
                    "0.10",
                    "--min-codebook-utilization",
                    "0.90",
                    "--max-uniform-invalid-rate",
                    "0.80",
                    "--report",
                    str(md_path),
                    "--svg",
                    str(svg_path),
                ]
            )
            self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
            self.assertEqual(err, "")
            self.assertIn("Quality Gates (FAIL: 3/3 failed)", out)
            self.assertIn("FAIL  --max-collision-rate", out)
            self.assertIn("FAIL  --min-codebook-utilization", out)
            self.assertIn("FAIL  --max-uniform-invalid-rate", out)
            # Artifacts are still written on gate failure
            self.assertTrue(md_path.exists())
            self.assertIn("# sid-doctor Semantic ID Audit", md_path.read_text(encoding="utf-8"))
            self.assertTrue(svg_path.exists())
            self.assertIn("<svg", svg_path.read_text(encoding="utf-8"))

    def test_audit_json_parseable_on_failure(self) -> None:
        code, out, err = _run_cli(
            [
                "audit",
                str(SIDS_BEFORE),
                "--codebook-size",
                "4",
                "--max-collision-rate",
                "0.10",
                "--min-codebook-utilization",
                "0.70",
                "--json",
            ]
        )
        self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["collision_rate"], 0.25)
        self.assertIn("gates", data)
        self.assertFalse(data["gates"]["passed"])
        self.assertEqual(data["gates"]["failed_count"], 1)
        self.assertEqual(data["gates"]["total_count"], 2)
        results = data["gates"]["results"]
        self.assertEqual(len(results), 2)
        self.assertFalse(results[0]["passed"])
        self.assertEqual(results[0]["flag"], "--max-collision-rate")
        self.assertTrue(results[1]["passed"])
        self.assertEqual(results[1]["flag"], "--min-codebook-utilization")

    def test_audit_report_stdout_sends_gates_to_stderr(self) -> None:
        code, out, err = _run_cli(
            [
                "audit",
                str(SIDS_BEFORE),
                "--codebook-size",
                "4",
                "--max-collision-rate",
                "0.10",
                "--report",
                "-",
            ]
        )
        self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
        self.assertIn("# sid-doctor Semantic ID Audit", out)
        self.assertNotIn("Quality Gates", out)
        self.assertIn("Quality Gates (FAIL: 1/1 failed)", err)

    def test_audit_invalid_thresholds_fail_before_file_io(self) -> None:
        for flag, bad_val in [
            ("--max-collision-rate", "-0.1"),
            ("--max-collision-rate", "1.5"),
            ("--min-codebook-utilization", "nan"),
            ("--max-uniform-invalid-rate", "inf"),
        ]:
            code, out, err = _run_cli(
                ["audit", "/nonexistent/does_not_exist.jsonl", flag, bad_val]
            )
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn(flag, err)
            self.assertIn("[0, 1]", err)


class TestEmbeddingCLIGates(unittest.TestCase):
    def test_demo_defaults_unchanged_without_gates(self) -> None:
        code, out, err = _run_cli(["demo", "--seed", "42"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertNotIn("Quality Gates", out)

        code_j, out_j, err_j = _run_cli(["demo", "--seed", "42", "--json"])
        self.assertEqual(code_j, 0)
        self.assertEqual(err_j, "")
        data = json.loads(out_j)
        self.assertNotIn("gates", data)

    def test_demo_inclusive_boundary_pass(self) -> None:
        # demo --seed 42 produces health_score=81.7, mean_codebook_utilization=1.0
        code, out, err = _run_cli(
            [
                "demo",
                "--seed",
                "42",
                "--min-health-score",
                "81.7",
                "--min-codebook-utilization",
                "1.0",
                "--max-collision-rate",
                "0.2",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Quality Gates (PASS: 3/3 passed)", out)

    def test_demo_multiple_failures_json_parseable_and_diff_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "demo.md"
            code, out, err = _run_cli(
                [
                    "demo",
                    "--seed",
                    "42",
                    "--max-collision-rate",
                    "0.05",
                    "--min-health-score",
                    "90.0",
                    "--min-codebook-utilization",
                    "0.95",
                    "--report",
                    str(md_path),
                    "--json",
                ]
            )
            self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
            self.assertEqual(err, "")
            self.assertTrue(md_path.exists())
            data = json.loads(out)
            self.assertIn("gates", data)
            self.assertFalse(data["gates"]["passed"])
            self.assertEqual(data["gates"]["failed_count"], 2)
            self.assertEqual(data["gates"]["total_count"], 3)
            # Additive "gates" field remains compatible with `sid-doctor diff`
            loaded = validate_report_dict(data, source_label="demo_gated.json")
            self.assertEqual(loaded.n_items, 300)

    def test_check_gate_pass_and_fail_offline(self) -> None:
        code_pass, out_pass, err_pass = _run_cli(
            [
                "check",
                "--items",
                "40",
                "--dim",
                "8",
                "--clusters",
                "4",
                "--levels",
                "2",
                "--codebook-size",
                "6",
                "--samples",
                "100",
                "--seed",
                "42",
                "--min-health-score",
                "0",
                "--max-collision-rate",
                "1",
            ]
        )
        self.assertEqual(code_pass, 0)
        self.assertEqual(err_pass, "")
        self.assertIn("Quality Gates (PASS: 2/2 passed)", out_pass)

        code_fail, out_fail, err_fail = _run_cli(
            [
                "check",
                "--items",
                "40",
                "--dim",
                "8",
                "--clusters",
                "4",
                "--levels",
                "2",
                "--codebook-size",
                "6",
                "--samples",
                "100",
                "--seed",
                "42",
                "--min-health-score",
                "100",
                "--max-collision-rate",
                "0",
            ]
        )
        self.assertEqual(code_fail, GATE_FAILURE_EXIT_CODE)
        self.assertEqual(err_fail, "")
        self.assertIn("Quality Gates (FAIL:", out_fail)
        self.assertIn("FAIL  --min-health-score", out_fail)

    def test_embedding_invalid_thresholds_fail_before_heavy_work(self) -> None:
        for argv, expected_range in [
            (["demo", "--min-health-score", "-1"], "[0, 100]"),
            (["demo", "--min-health-score", "100.5"], "[0, 100]"),
            (["demo", "--min-health-score", "nan"], "[0, 100]"),
            (["check", "--input", "/nonexistent/emb.json", "--max-collision-rate", "2"], "[0, 1]"),
            (["clinc150", "--offline", "--input", "/nonexistent/c.json", "--min-codebook-utilization", "-0.5"], "[0, 1]"),
            (["banking77", "--offline", "--input", "/nonexistent/b.csv", "--min-health-score", "inf"], "[0, 100]"),
        ]:
            code, out, err = _run_cli(argv)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn(expected_range, err)


class TestCompareCLIGates(unittest.TestCase):
    def test_compare_defaults_unchanged_without_gates(self) -> None:
        code, out, err = _run_cli(["compare", str(SIDS_BEFORE), str(SIDS_AFTER)])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertNotIn("Quality Gates", out)

        code_j, out_j, err_j = _run_cli(
            ["compare", str(SIDS_BEFORE), str(SIDS_AFTER), "--json"]
        )
        self.assertEqual(code_j, 0)
        self.assertEqual(err_j, "")
        data = json.loads(out_j)
        self.assertNotIn("gates", data)

    def test_compare_pass_inclusive_boundary_and_negative_threshold(self) -> None:
        # Retrieve exact full_code_ari from examples/sids_before.jsonl vs sids_after.jsonl
        code_j, out_j, _ = _run_cli(
            ["compare", str(SIDS_BEFORE), str(SIDS_AFTER), "--json"]
        )
        self.assertEqual(code_j, 0)
        exact_full_ari = json.loads(out_j)["full_code_ari"]

        # Exact inclusive boundary passes for both gates
        code, out, err = _run_cli(
            [
                "compare",
                str(SIDS_BEFORE),
                str(SIDS_AFTER),
                "--min-prefix1-ari",
                "1.0",
                "--min-full-code-ari",
                repr(exact_full_ari),
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Quality Gates (PASS: 2/2 passed)", out)
        self.assertIn("PASS  --min-prefix1-ari", out)
        self.assertIn("PASS  --min-full-code-ari", out)
        # ARI is not a percent - must not render '%' on gate lines
        gate_section = out.split("Quality Gates", 1)[1]
        self.assertNotIn("%", gate_section)

        # Negative ARI thresholds in [-1, 1] are accepted
        code_neg, out_neg, err_neg = _run_cli(
            [
                "compare",
                str(SIDS_BEFORE),
                str(SIDS_AFTER),
                "--min-prefix1-ari",
                "-0.5",
                "--min-full-code-ari",
                "-1.0",
            ]
        )
        self.assertEqual(code_neg, 0)
        self.assertEqual(err_neg, "")
        self.assertIn("Quality Gates (PASS: 2/2 passed)", out_neg)

    def test_compare_both_gates_fail_and_report_written(self) -> None:
        # Construct two tiny catalogs with low/negative ARI so both gates fail
        with tempfile.TemporaryDirectory() as tmp:
            before_p = Path(tmp) / "before.jsonl"
            after_p = Path(tmp) / "after.jsonl"
            md_path = Path(tmp) / "compare.md"
            before_p.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "a", "sid": [0, 0]}),
                        json.dumps({"id": "b", "sid": [0, 0]}),
                        json.dumps({"id": "c", "sid": [1, 1]}),
                        json.dumps({"id": "d", "sid": [1, 1]}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            after_p.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "a", "sid": [0, 0]}),
                        json.dumps({"id": "b", "sid": [1, 1]}),
                        json.dumps({"id": "c", "sid": [0, 0]}),
                        json.dumps({"id": "d", "sid": [1, 1]}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            code, out, err = _run_cli(
                [
                    "compare",
                    str(before_p),
                    str(after_p),
                    "--min-prefix1-ari",
                    "0.2",
                    "--min-full-code-ari",
                    "0.2",
                    "--report",
                    str(md_path),
                ]
            )
            self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
            self.assertEqual(err, "")
            self.assertIn("Quality Gates (FAIL: 2/2 failed)", out)
            self.assertIn("FAIL  --min-prefix1-ari", out)
            self.assertIn("FAIL  --min-full-code-ari", out)
            gate_section = out.split("Quality Gates", 1)[1]
            self.assertNotIn("%", gate_section)
            self.assertTrue(md_path.exists())
            self.assertIn(
                "# sid-doctor Semantic ID Comparison",
                md_path.read_text(encoding="utf-8"),
            )

    def test_compare_json_parseable_on_failure_and_report_stdout_stderr(self) -> None:
        code, out, err = _run_cli(
            [
                "compare",
                str(SIDS_BEFORE),
                str(SIDS_AFTER),
                "--min-prefix1-ari",
                "0.80",
                "--min-full-code-ari",
                "0.80",
                "--json",
            ]
        )
        self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertIn("gates", data)
        self.assertFalse(data["gates"]["passed"])
        self.assertEqual(data["gates"]["failed_count"], 1)
        self.assertEqual(data["gates"]["total_count"], 2)
        results = data["gates"]["results"]
        self.assertTrue(results[0]["passed"])
        self.assertEqual(results[0]["flag"], "--min-prefix1-ari")
        self.assertEqual(results[0]["metric"], "prefix1_ari")
        self.assertFalse(results[1]["passed"])
        self.assertEqual(results[1]["flag"], "--min-full-code-ari")
        self.assertEqual(results[1]["metric"], "full_code_ari")

        # --report - keeps Markdown on stdout and sends gate lines to stderr
        code_r, out_r, err_r = _run_cli(
            [
                "compare",
                str(SIDS_BEFORE),
                str(SIDS_AFTER),
                "--min-full-code-ari",
                "0.80",
                "--report",
                "-",
            ]
        )
        self.assertEqual(code_r, GATE_FAILURE_EXIT_CODE)
        self.assertIn("# sid-doctor Semantic ID Comparison", out_r)
        self.assertNotIn("Quality Gates", out_r)
        self.assertIn("Quality Gates (FAIL: 1/1 failed)", err_r)

    def test_compare_invalid_thresholds_fail_before_file_io(self) -> None:
        for flag, argv in [
            (
                "--min-prefix1-ari",
                ["compare", "/nonexistent/before.jsonl", "/nonexistent/after.jsonl", "--min-prefix1-ari", "1.5"],
            ),
            (
                "--min-prefix1-ari",
                ["compare", "/nonexistent/before.jsonl", "/nonexistent/after.jsonl", "--min-prefix1-ari", "-1.5"],
            ),
            (
                "--min-prefix1-ari",
                ["compare", "/nonexistent/before.jsonl", "/nonexistent/after.jsonl", "--min-prefix1-ari", "nan"],
            ),
            (
                "--min-full-code-ari",
                ["compare", "/nonexistent/before.jsonl", "/nonexistent/after.jsonl", "--min-full-code-ari", "inf"],
            ),
            (
                "--min-full-code-ari",
                ["compare", "/nonexistent/before.jsonl", "/nonexistent/after.jsonl", "--min-full-code-ari=-inf"],
            ),
        ]:
            code, out, err = _run_cli(argv)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn(flag, err)
            self.assertIn("[-1, 1]", err)


class TestEvaluateGatesUnitAndCLI(unittest.TestCase):
    def test_build_evaluate_gates_and_mapping_and_per_k_lookup(self) -> None:
        # No thresholds and no gate_k -> empty list
        self.assertEqual(build_evaluate_gates(ks=[5, 10]), [])

        # gate_k without any threshold raises ValueError
        with self.assertRaises(ValueError):
            build_evaluate_gates(ks=[5, 10], gate_k=5)

        # gate_k not in ks raises ValueError
        with self.assertRaises(ValueError):
            build_evaluate_gates(ks=[5, 10], gate_k=3, min_item_hit=0.5)

        # Default target K is max(ks)
        specs_default = build_evaluate_gates(
            ks=[10, 5],
            min_item_hit=0.8,
            min_item_ndcg=0.5,
            max_invalid_prediction_rate=0.05,
        )
        self.assertEqual(
            [s.metric for s in specs_default],
            ["item_hit@10", "item_ndcg@10", "invalid_prediction_rate@10"],
        )

        # Mapping evaluation works directly with cutoff-qualified metric names
        ev_map = evaluate_gates(
            {
                "item_hit@10": 0.8,
                "item_ndcg@10": 0.5,
                "invalid_prediction_rate@10": 0.05,
            },
            specs_default,
        )
        self.assertTrue(ev_map.passed)
        self.assertEqual(ev_map.failed_count, 0)

        # EvaluationReport-shaped object lookup via per_k
        dummy_eval = SimpleNamespace(
            per_k=[
                CutoffMetrics(
                    k=5,
                    sid_hit=0.8,
                    sid_ndcg=0.6,
                    item_hit=0.5,
                    item_ndcg=0.4,
                    hit_inflation_ratio=1.6,
                    ndcg_inflation_ratio=1.5,
                    total_predictions=25,
                    invalid_predictions=1,
                    invalid_prediction_rate=0.04,
                    duplicate_predictions=0,
                    duplicate_prediction_rate=0.0,
                ),
            ]
        )
        specs_k5 = build_evaluate_gates(
            gate_k=5,
            min_item_hit=0.5,
            min_item_ndcg=0.4,
            max_invalid_prediction_rate=0.04,
        )
        ev_k5 = evaluate_gates(dummy_eval, specs_k5)
        self.assertTrue(ev_k5.passed)
        self.assertEqual(ev_k5.total_count, 3)

        # Missing k in per_k raises clean ValueError
        with self.assertRaises(ValueError):
            evaluate_gates(dummy_eval, specs_default)

    def test_evaluate_defaults_unchanged_without_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "eval.md"
            code, out, err = _run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(SIDS_BEFORE),
                    "--predictions",
                    str(PREDICTIONS_CCE),
                    "--report",
                    str(md_path),
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertNotIn("Quality Gates", out)
            self.assertNotIn("Quality Gates", md_path.read_text(encoding="utf-8"))

        code_j, out_j, err_j = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--json",
            ]
        )
        self.assertEqual(code_j, 0)
        self.assertEqual(err_j, "")
        data = json.loads(out_j)
        self.assertNotIn("gates", data)

    def test_evaluate_pass_and_inclusive_boundary_and_default_largest_k(self) -> None:
        # On examples/sids_before.jsonl + examples/predictions_cce.jsonl:
        # K=10 (largest default K) has item_hit=1.0, item_ndcg=0.5838249536947517,
        # invalid_prediction_rate=1/26 (0.038461538461538464).
        code_j, out_j, _ = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--json",
            ]
        )
        self.assertEqual(code_j, 0)
        per_k = {m["k"]: m for m in json.loads(out_j)["per_k"]}
        m10 = per_k[10]

        code, out, err = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--min-item-hit",
                repr(m10["item_hit"]),
                "--min-item-ndcg",
                repr(m10["item_ndcg"]),
                "--max-invalid-prediction-rate",
                repr(m10["invalid_prediction_rate"]),
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Quality Gates (PASS: 3/3 passed)", out)
        self.assertIn("[item_hit@10]", out)
        self.assertIn("[item_ndcg@10]", out)
        self.assertIn("[invalid_prediction_rate@10]", out)

    def test_evaluate_gate_k_changes_outcome_on_example(self) -> None:
        # --min-item-hit 0.80 passes at default K=10 (item_hit@10 = 1.0)
        # and fails at --gate-k 5 (item_hit@5 = 0.5333333333333333).
        code_pass, out_pass, err_pass = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--min-item-hit",
                "0.80",
                "--json",
            ]
        )
        self.assertEqual(code_pass, 0)
        self.assertEqual(err_pass, "")
        data_pass = json.loads(out_pass)
        self.assertTrue(data_pass["gates"]["passed"])
        self.assertEqual(data_pass["gates"]["results"][0]["metric"], "item_hit@10")

        code_fail, out_fail, err_fail = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--gate-k",
                "5",
                "--min-item-hit",
                "0.80",
                "--json",
            ]
        )
        self.assertEqual(code_fail, GATE_FAILURE_EXIT_CODE)
        self.assertEqual(err_fail, "")
        data_fail = json.loads(out_fail)
        self.assertFalse(data_fail["gates"]["passed"])
        self.assertEqual(data_fail["gates"]["failed_count"], 1)
        self.assertEqual(data_fail["gates"]["total_count"], 1)
        self.assertEqual(data_fail["gates"]["results"][0]["metric"], "item_hit@5")
        self.assertAlmostEqual(
            data_fail["gates"]["results"][0]["actual"], 8.0 / 15.0, places=12
        )

    def test_evaluate_all_failures_reported_and_markdown_report_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "eval_fail.md"
            code, out, err = _run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(SIDS_BEFORE),
                    "--predictions",
                    str(PREDICTIONS_CCE),
                    "--gate-k",
                    "5",
                    "--min-item-hit",
                    "0.80",
                    "--min-item-ndcg",
                    "0.50",
                    "--max-invalid-prediction-rate",
                    "0.02",
                    "--report",
                    str(md_path),
                ]
            )
            self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
            self.assertEqual(err, "")
            self.assertIn("Quality Gates (FAIL: 3/3 failed)", out)
            self.assertIn("FAIL  --min-item-hit", out)
            self.assertIn("FAIL  --min-item-ndcg", out)
            self.assertIn("FAIL  --max-invalid-prediction-rate", out)
            self.assertTrue(md_path.exists())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Collision-Corrected Evaluation (CCE)", md_text)
            self.assertIn("## Quality Gates", md_text)
            self.assertIn("`item_hit@5`", md_text)
            self.assertIn("`item_ndcg@5`", md_text)
            self.assertIn("`invalid_prediction_rate@5`", md_text)

    def test_evaluate_json_shape_and_report_stdout_stderr(self) -> None:
        code, out, err = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--gate-k",
                "5",
                "--min-item-hit",
                "0.80",
                "--max-invalid-prediction-rate",
                "0.04",
                "--json",
            ]
        )
        self.assertEqual(code, GATE_FAILURE_EXIT_CODE)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertIn("gates", data)
        gates = data["gates"]
        self.assertFalse(gates["passed"])
        self.assertEqual(gates["failed_count"], 1)
        self.assertEqual(gates["total_count"], 2)
        self.assertEqual(gates["results"][0]["metric"], "item_hit@5")
        self.assertEqual(gates["results"][0]["flag"], "--min-item-hit")
        self.assertEqual(gates["results"][0]["operator"], ">=")
        self.assertFalse(gates["results"][0]["passed"])
        # Inclusive boundary: actual == 0.04 <= 0.04 passes
        self.assertEqual(gates["results"][1]["metric"], "invalid_prediction_rate@5")
        self.assertEqual(gates["results"][1]["flag"], "--max-invalid-prediction-rate")
        self.assertEqual(gates["results"][1]["operator"], "<=")
        self.assertTrue(gates["results"][1]["passed"])

        # --report - outputs Markdown (with Quality Gates) on stdout and summary on stderr
        code_r, out_r, err_r = _run_cli(
            [
                "evaluate",
                "--sids",
                str(SIDS_BEFORE),
                "--predictions",
                str(PREDICTIONS_CCE),
                "--gate-k",
                "5",
                "--min-item-hit",
                "0.80",
                "--report",
                "-",
            ]
        )
        self.assertEqual(code_r, GATE_FAILURE_EXIT_CODE)
        self.assertIn("# sid-doctor Collision-Corrected Evaluation (CCE)", out_r)
        self.assertIn("## Quality Gates", out_r)
        self.assertIn("Quality Gates (FAIL: 1/1 failed)", err_r)

    def test_evaluate_gate_k_and_threshold_errors_before_file_io(self) -> None:
        # --gate-k not in --k fails before reading nonexistent files
        code_k, out_k, err_k = _run_cli(
            [
                "evaluate",
                "--sids",
                "/nonexistent/sids.jsonl",
                "--predictions",
                "/nonexistent/preds.jsonl",
                "--k",
                "5,10",
                "--gate-k",
                "3",
                "--min-item-hit",
                "0.5",
            ]
        )
        self.assertEqual(code_k, 1)
        self.assertEqual(out_k, "")
        self.assertIn("--gate-k=3", err_k)

        # --gate-k without any threshold fails before reading nonexistent files
        code_not, out_not, err_not = _run_cli(
            [
                "evaluate",
                "--sids",
                "/nonexistent/sids.jsonl",
                "--predictions",
                "/nonexistent/preds.jsonl",
                "--gate-k",
                "5",
            ]
        )
        self.assertEqual(code_not, 1)
        self.assertEqual(out_not, "")
        self.assertIn("--gate-k", err_not)

        # Invalid thresholds (NaN, >1, <0, inf) fail before reading nonexistent files
        for flag, bad_val in [
            ("--min-item-hit", "nan"),
            ("--min-item-hit", "1.1"),
            ("--min-item-ndcg", "-0.01"),
            ("--max-invalid-prediction-rate", "inf"),
        ]:
            code_bad, out_bad, err_bad = _run_cli(
                [
                    "evaluate",
                    "--sids",
                    "/nonexistent/sids.jsonl",
                    "--predictions",
                    "/nonexistent/preds.jsonl",
                    flag,
                    bad_val,
                ]
            )
            self.assertEqual(code_bad, 1)
            self.assertEqual(out_bad, "")
            self.assertIn(flag, err_bad)
            self.assertIn("[0, 1]", err_bad)


if __name__ == "__main__":
    unittest.main()
