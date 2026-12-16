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
    build_audit_gates,
    build_diagnostic_gates,
    evaluate_gates,
    validate_health_score_threshold,
    validate_rate_threshold,
    validate_report_dict,
)
from sid_doctor.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
SIDS_BEFORE = REPO_ROOT / "examples" / "sids_before.jsonl"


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


if __name__ == "__main__":
    unittest.main()
