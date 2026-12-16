"""Unit and CLI tests for `sid-doctor diff` and DiagnosticReport diffing."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from sid_doctor import (
    DIFF_HONESTY_CAVEAT,
    PER_LEVEL_METRICS,
    SAMPLING_NOTE,
    SCALAR_METRICS,
    DiffReport,
    diff_report_files,
    diff_reports,
    load_diagnostic_report,
    validate_report_dict,
)
from sid_doctor.cli import main
from sid_doctor.report import (
    format_diff_json,
    format_diff_markdown,
    format_diff_terminal,
)


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


def _sample_report_dict(**overrides: Any) -> dict[str, Any]:
    """Build a valid DiagnosticReport-shaped dictionary with optional overrides."""
    base: dict[str, Any] = {
        "source": "synthetic",
        "n_items": 300,
        "levels": 3,
        "codebook_size": 16,
        "id_space_size": 4096,
        "unique_base_codes": 280,
        "unique_full_codes": 300,
        "collision_count": 20,
        "collision_rate": 0.0667,
        "colliding_item_rate": 0.12,
        "max_bucket_size": 3,
        "dead_codes_per_level": [1, 2, 0],
        "dead_code_rate_per_level": [0.0625, 0.125, 0.0],
        "codebook_utilization_per_level": [0.9375, 0.875, 1.0],
        "mean_codebook_utilization": 0.9375,
        "prefix_imbalance": 1.8,
        "prefix_entropy": 3.6,
        "prefix_entropy_max": 4.0,
        "prefix_entropy_normalized": 0.9,
        "initial_mse": 1.25,
        "reconstruction_error_per_level": [0.8, 0.5, 0.3],
        "final_relative_mse": 0.24,
        "catalog_coverage": 0.068359375,
        "decoding_samples": 1000,
        "decoding_temperature": 1.0,
        "unconstrained_uniform_invalid_rate": 0.93,
        "unconstrained_temp_invalid_rate": 0.42,
        "trie_constrained_invalid_rate": 0.0,
        "health_score": 78.5,
        "health_grade": "B",
        "score_breakdown": {
            "collision_penalty": 4.0,
            "dead_codes_penalty": 2.2,
            "imbalance_penalty": 1.2,
            "recon_mse_penalty": 4.8,
            "invalid_id_penalty": 9.3,
        },
        "findings": ["Sample finding."],
        "runtime_ms": 12.5,
        "metadata": {"dataset": "synthetic"},
        "balanced": False,
    }
    base.update(overrides)
    return base


class TestDiffValidation(unittest.TestCase):
    def test_malformed_json_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "malformed.json"
            bad_path.write_text('{"source": "synthetic", ', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                load_diagnostic_report(bad_path)

    def test_missing_file_and_directory_and_bad_utf8_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaisesRegex(ValueError, "not found"):
                load_diagnostic_report(tmp_dir / "does_not_exist.json")
            with self.assertRaisesRegex(ValueError, "directory"):
                load_diagnostic_report(tmp_dir)
            raw_path = tmp_dir / "binary.json"
            raw_path.write_bytes(b"\xff\xfe\x00\x01")
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                load_diagnostic_report(raw_path)

    def test_non_object_top_level_raises(self) -> None:
        for bad in ([], [1, 2], "hello", 42, True, None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "top-level JSON object"):
                    validate_report_dict(bad, source_label="bad.json")

    def test_missing_required_fields_raise(self) -> None:
        required_samples = [
            "source",
            "n_items",
            "levels",
            "codebook_size",
            "collision_rate",
            "dead_codes_per_level",
            "codebook_utilization_per_level",
            "reconstruction_error_per_level",
            "decoding_samples",
            "decoding_temperature",
            "health_score",
            "health_grade",
            "score_breakdown",
            "findings",
        ]
        for field in required_samples:
            with self.subTest(field=field):
                payload = _sample_report_dict()
                del payload[field]
                with self.assertRaisesRegex(ValueError, f"missing required field '{field}'"):
                    validate_report_dict(payload, source_label="missing.json")

    def test_boolean_where_number_expected_raises(self) -> None:
        cases: list[tuple[str, dict[str, Any]]] = [
            ("int_field", {"n_items": True}),
            ("float_field", {"collision_rate": False}),
            ("int_list_item", {"dead_codes_per_level": [1, True, 0]}),
            ("float_list_item", {"codebook_utilization_per_level": [0.9, False, 1.0]}),
            ("score_breakdown_val", {"score_breakdown": {"collision_penalty": True}}),
            ("optional_runtime_ms", {"runtime_ms": False}),
        ]
        for name, override in cases:
            with self.subTest(case=name):
                payload = _sample_report_dict(**override)
                with self.assertRaisesRegex(ValueError, "not boolean"):
                    validate_report_dict(payload, source_label=f"{name}.json")

    def test_non_finite_numbers_raise(self) -> None:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(field="collision_rate", val=bad_val):
                payload = _sample_report_dict(collision_rate=bad_val)
                with self.assertRaisesRegex(ValueError, "finite number"):
                    validate_report_dict(payload)
            with self.subTest(field="reconstruction_error_per_level", val=bad_val):
                payload = _sample_report_dict(reconstruction_error_per_level=[0.5, bad_val, 0.2])
                with self.assertRaisesRegex(ValueError, "finite number"):
                    validate_report_dict(payload)
            with self.subTest(field="score_breakdown", val=bad_val):
                payload = _sample_report_dict(score_breakdown={"collision_penalty": bad_val})
                with self.assertRaisesRegex(ValueError, "finite number"):
                    validate_report_dict(payload)
            with self.subTest(field="runtime_ms", val=bad_val):
                payload = _sample_report_dict(runtime_ms=bad_val)
                with self.assertRaisesRegex(ValueError, "finite number"):
                    validate_report_dict(payload)

        # Also verify non-standard NaN/Infinity tokens loaded from a JSON file fail cleanly
        with tempfile.TemporaryDirectory() as tmp:
            nan_path = Path(tmp) / "nan.json"
            text = json.dumps(_sample_report_dict()).replace("78.5", "NaN")
            nan_path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite number"):
                load_diagnostic_report(nan_path)

    def test_wrong_field_types_raise(self) -> None:
        cases: list[tuple[str, dict[str, Any]]] = [
            ("source_int", {"source": 123}),
            ("n_items_float", {"n_items": 300.5}),
            ("n_items_str", {"n_items": "300"}),
            ("collision_rate_str", {"collision_rate": "0.05"}),
            ("dead_codes_not_list", {"dead_codes_per_level": "1,2,0"}),
            ("util_not_list", {"codebook_utilization_per_level": 0.9}),
            ("findings_not_list", {"findings": "single string"}),
            ("findings_non_str_elem", {"findings": ["ok", 42]}),
            ("score_breakdown_not_dict", {"score_breakdown": [1.0, 2.0]}),
            ("score_breakdown_non_str_key", {"score_breakdown": {1: 2.0}}),
            ("balanced_int", {"balanced": 1}),
            ("balanced_str", {"balanced": "true"}),
            ("tokenizer_int", {"tokenizer": 123}),
            ("tokenizer_bool", {"tokenizer": True}),
            ("tokenizer_empty", {"tokenizer": "   "}),
            ("metadata_list", {"metadata": ["not", "an", "object"]}),
        ]
        for name, override in cases:
            with self.subTest(case=name):
                payload = _sample_report_dict(**override)
                with self.assertRaises(ValueError):
                    validate_report_dict(payload, source_label=f"{name}.json")


class TestDiffComputation(unittest.TestCase):
    def test_exact_scalar_deltas_all_metrics(self) -> None:
        before_raw = _sample_report_dict()
        after_raw = _sample_report_dict(
            n_items=300,
            levels=3,
            codebook_size=16,
            id_space_size=4096,
            unique_base_codes=292,
            unique_full_codes=300,
            collision_count=8,
            collision_rate=0.0267,
            colliding_item_rate=0.05,
            max_bucket_size=2,
            mean_codebook_utilization=0.9792,
            prefix_imbalance=1.35,
            prefix_entropy_normalized=0.96,
            initial_mse=1.25,
            final_relative_mse=0.19,
            catalog_coverage=0.0712890625,
            unconstrained_uniform_invalid_rate=0.91,
            unconstrained_temp_invalid_rate=0.35,
            trie_constrained_invalid_rate=0.0,
            health_score=86.2,
            health_grade="A",
        )
        before = validate_report_dict(before_raw, source_label="before.json")
        after = validate_report_dict(after_raw, source_label="after.json")
        diff = diff_reports(before, after, runtime_ms=3.456)

        self.assertIsInstance(diff, DiffReport)
        self.assertEqual(diff.warnings, [])
        self.assertEqual(diff.honesty_caveat, DIFF_HONESTY_CAVEAT)
        self.assertEqual(diff.sampling_note, SAMPLING_NOTE)
        self.assertEqual(diff.runtime_ms, 3.46)

        by_metric = {item.metric: item for item in diff.scalar_deltas}
        self.assertEqual(tuple(by_metric.keys()), SCALAR_METRICS)

        for metric in SCALAR_METRICS:
            item = by_metric[metric]
            expected_before = getattr(before, metric)
            expected_after = getattr(after, metric)
            self.assertEqual(item.before, expected_before)
            self.assertEqual(item.after, expected_after)
            self.assertEqual(item.delta, expected_after - expected_before)

        # Spot-check exact signed integer and float deltas
        self.assertIsInstance(by_metric["collision_count"].delta, int)
        self.assertEqual(by_metric["collision_count"].delta, -12)
        self.assertEqual(by_metric["unique_base_codes"].delta, 12)
        self.assertEqual(by_metric["max_bucket_size"].delta, -1)
        self.assertAlmostEqual(by_metric["collision_rate"].delta, -0.04, places=12)
        self.assertAlmostEqual(by_metric["health_score"].delta, 7.7, places=12)

    def test_identical_reports_all_zero_deltas_and_no_warnings(self) -> None:
        raw = _sample_report_dict()
        before = validate_report_dict(raw, source_label="a.json")
        after = validate_report_dict(copy.deepcopy(raw), source_label="b.json")
        diff = diff_reports(before, after)

        self.assertEqual(diff.warnings, [])
        self.assertTrue(all(d.delta == 0 for d in diff.scalar_deltas))
        self.assertTrue(all(pl.comparable for pl in diff.per_level_diffs))
        for pl in diff.per_level_diffs:
            assert pl.deltas is not None
            self.assertTrue(all(v == 0 for v in pl.deltas))
        self.assertTrue(all(d.delta == 0 for d in diff.score_breakdown_diff.deltas))
        self.assertEqual(diff.score_breakdown_diff.only_in_before, [])
        self.assertEqual(diff.score_breakdown_diff.only_in_after, [])

    def test_per_level_match_and_length_mismatch_not_comparable(self) -> None:
        before = validate_report_dict(
            _sample_report_dict(
                levels=3,
                dead_codes_per_level=[2, 1, 0],
                codebook_utilization_per_level=[0.875, 0.9375, 1.0],
                reconstruction_error_per_level=[0.80, 0.50, 0.30],
            ),
            source_label="before.json",
        )
        after_same = validate_report_dict(
            _sample_report_dict(
                levels=3,
                dead_codes_per_level=[0, 2, 1],
                codebook_utilization_per_level=[1.0, 0.875, 0.9375],
                reconstruction_error_per_level=[0.75, 0.45, 0.25],
            ),
            source_label="after_same.json",
        )
        diff_same = diff_reports(before, after_same)
        pl_map = {pl.metric: pl for pl in diff_same.per_level_diffs}
        self.assertEqual(tuple(pl_map.keys()), PER_LEVEL_METRICS)

        self.assertTrue(pl_map["dead_codes_per_level"].comparable)
        self.assertIsNone(pl_map["dead_codes_per_level"].reason)
        self.assertEqual(pl_map["dead_codes_per_level"].deltas, [-2, 1, 1])

        self.assertTrue(pl_map["codebook_utilization_per_level"].comparable)
        assert pl_map["codebook_utilization_per_level"].deltas is not None
        for got, exp in zip(
            pl_map["codebook_utilization_per_level"].deltas, [0.125, -0.0625, -0.0625]
        ):
            self.assertAlmostEqual(got, exp, places=12)

        self.assertTrue(pl_map["reconstruction_error_per_level"].comparable)
        assert pl_map["reconstruction_error_per_level"].deltas is not None
        for got, exp in zip(
            pl_map["reconstruction_error_per_level"].deltas, [-0.05, -0.05, -0.05]
        ):
            self.assertAlmostEqual(got, exp, places=12)

        # Length mismatch -> not comparable
        after_diff_len = validate_report_dict(
            _sample_report_dict(
                levels=4,
                dead_codes_per_level=[0, 1, 0, 2],
                dead_code_rate_per_level=[0.0, 0.0625, 0.0, 0.125],
                codebook_utilization_per_level=[1.0, 0.9375, 1.0, 0.875],
                reconstruction_error_per_level=[0.75, 0.45, 0.25, 0.15],
            ),
            source_label="after_4l.json",
        )
        diff_mismatch = diff_reports(before, after_diff_len)
        for pl in diff_mismatch.per_level_diffs:
            self.assertFalse(pl.comparable)
            self.assertIsNone(pl.deltas)
            self.assertIsNotNone(pl.reason)
            assert pl.reason is not None
            self.assertIn("before has 3 level(s)", pl.reason)
            self.assertIn("after has 4 level(s)", pl.reason)

        term = format_diff_terminal(diff_mismatch)
        md = format_diff_markdown(diff_mismatch)
        self.assertIn("Not comparable", term)
        self.assertIn("_Not comparable", md)

    def test_score_breakdown_deltas_common_and_asymmetric_keys(self) -> None:
        before = validate_report_dict(
            _sample_report_dict(
                score_breakdown={
                    "collision_penalty": 6.0,
                    "dead_codes_penalty": 3.5,
                    "legacy_penalty": 1.5,
                }
            ),
            source_label="b.json",
        )
        after = validate_report_dict(
            _sample_report_dict(
                score_breakdown={
                    "collision_penalty": 2.5,
                    "dead_codes_penalty": 4.0,
                    "new_penalty": 0.75,
                }
            ),
            source_label="a.json",
        )
        diff = diff_reports(before, after)
        sb = diff.score_breakdown_diff
        self.assertEqual([d.metric for d in sb.deltas], ["collision_penalty", "dead_codes_penalty"])
        self.assertAlmostEqual(sb.deltas[0].delta, -3.5, places=12)
        self.assertAlmostEqual(sb.deltas[1].delta, 0.5, places=12)
        self.assertEqual(sb.only_in_before, ["legacy_penalty"])
        self.assertEqual(sb.only_in_after, ["new_penalty"])

        # Disjoint keys render cleanly in terminal and markdown
        disjoint_after = validate_report_dict(
            _sample_report_dict(score_breakdown={"other_penalty": 1.0}),
            source_label="disjoint.json",
        )
        disjoint_diff = diff_reports(before, disjoint_after)
        self.assertEqual(disjoint_diff.score_breakdown_diff.deltas, [])
        self.assertIn("No common score_breakdown penalty keys", format_diff_terminal(disjoint_diff))
        self.assertIn("No common `score_breakdown` penalty keys", format_diff_markdown(disjoint_diff))

    def test_config_change_warnings(self) -> None:
        base = validate_report_dict(_sample_report_dict(), source_label="base.json")
        cases: list[tuple[str, dict[str, Any], str]] = [
            ("source", {"source": "clinc150:test"}, "source differs"),
            ("n_items", {"n_items": 500}, "n_items differs"),
            ("levels", {"levels": 4}, "levels differs"),
            ("codebook_size", {"codebook_size": 32}, "codebook_size differs"),
            ("balanced", {"balanced": True}, "balanced differs"),
            ("decoding_samples", {"decoding_samples": 2000}, "decoding_samples differs"),
            ("decoding_temperature", {"decoding_temperature": 0.5}, "decoding_temperature differs"),
        ]
        for name, override, expected_substr in cases:
            with self.subTest(config=name):
                other = validate_report_dict(_sample_report_dict(**override), source_label=f"{name}.json")
                diff = diff_reports(base, other)
                self.assertEqual(len(diff.warnings), 1)
                self.assertIn(expected_substr, diff.warnings[0])

        # All seven differences at once emit all seven warnings
        all_changed = validate_report_dict(
            _sample_report_dict(
                source="other",
                n_items=500,
                levels=4,
                codebook_size=32,
                balanced=True,
                decoding_samples=2000,
                decoding_temperature=0.5,
            ),
            source_label="all.json",
        )
        diff_all = diff_reports(base, all_changed)
        self.assertEqual(len(diff_all.warnings), 7)

    def test_older_report_without_balanced_metadata_runtime_ms(self) -> None:
        older_before_raw = _sample_report_dict()
        for opt_key in ("balanced", "metadata", "runtime_ms"):
            older_before_raw.pop(opt_key)
        older_after_raw = copy.deepcopy(older_before_raw)
        older_after_raw["health_score"] = 80.5

        older_before = validate_report_dict(older_before_raw, source_label="old_before.json")
        older_after = validate_report_dict(older_after_raw, source_label="old_after.json")
        self.assertIsNone(older_before.balanced)
        self.assertIsNone(older_before.metadata)
        self.assertIsNone(older_before.runtime_ms)

        diff_both_old = diff_reports(older_before, older_after)
        self.assertEqual(diff_both_old.warnings, [])
        self.assertIsNone(diff_both_old.before.balanced)
        self.assertIsNone(diff_both_old.before.runtime_ms)
        self.assertIn("assignment=unspecified", format_diff_terminal(diff_both_old))
        self.assertIn("assignment: unspecified", format_diff_markdown(diff_both_old))

        # Older report vs newer report with balanced=False triggers balanced warning
        newer_after = validate_report_dict(_sample_report_dict(balanced=False), source_label="new_after.json")
        diff_mixed = diff_reports(older_before, newer_after)
        self.assertEqual(len(diff_mixed.warnings), 1)
        self.assertIn("balanced differs", diff_mixed.warnings[0])
        self.assertIn("unspecified (older report)", diff_mixed.warnings[0])

    def test_tokenizer_diff_warning_and_older_report_compat(self) -> None:
        rk = validate_report_dict(_sample_report_dict(tokenizer="rkmeans"), source_label="rk.json")
        pq = validate_report_dict(_sample_report_dict(tokenizer="pq"), source_label="pq.json")
        diff_rk_pq = diff_reports(rk, pq)
        self.assertEqual(len(diff_rk_pq.warnings), 1)
        self.assertIn("tokenizer differs", diff_rk_pq.warnings[0])
        self.assertIn("before='rkmeans'", diff_rk_pq.warnings[0])
        self.assertIn("after='pq'", diff_rk_pq.warnings[0])
        self.assertEqual(diff_rk_pq.before.tokenizer, "rkmeans")
        self.assertEqual(diff_rk_pq.after.tokenizer, "pq")

        term = format_diff_terminal(diff_rk_pq)
        md = format_diff_markdown(diff_rk_pq)
        self.assertIn("tokenizer=rkmeans", term)
        self.assertIn("tokenizer=pq", term)
        self.assertIn("tokenizer: rkmeans", md)
        self.assertIn("tokenizer: pq", md)

        # Older report missing tokenizer still diffs cleanly
        older_raw = _sample_report_dict()
        older_raw.pop("tokenizer", None)
        older = validate_report_dict(older_raw, source_label="old.json")
        self.assertIsNone(older.tokenizer)
        diff_old_vs_old = diff_reports(older, validate_report_dict(copy.deepcopy(older_raw), source_label="old2.json"))
        self.assertEqual(diff_old_vs_old.warnings, [])
        self.assertIn("tokenizer=unspecified", format_diff_terminal(diff_old_vs_old))

        diff_old_vs_pq = diff_reports(older, pq)
        self.assertEqual(len(diff_old_vs_pq.warnings), 1)
        self.assertIn("tokenizer differs", diff_old_vs_pq.warnings[0])
        self.assertIn("unspecified (older report)", diff_old_vs_pq.warnings[0])


class TestDiffCLI(unittest.TestCase):
    def _write_demo_json(self, path: Path, extra_args: list[str]) -> None:
        code, out, err = _run_cli(["demo", "--json", *extra_args])
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(err, "")
        path.write_text(out, encoding="utf-8")

    def test_cli_diff_terminal_json_and_report_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            before_path = tmp_dir / "before.json"
            after_path = tmp_dir / "after.json"
            md_path = tmp_dir / "diff.md"

            self._write_demo_json(before_path, ["--seed", "42"])
            self._write_demo_json(after_path, ["--seed", "42", "--balanced"])

            # Direct file helper
            rep = diff_report_files(before_path, after_path)
            self.assertTrue(any("balanced differs" in w for w in rep.warnings))
            self.assertEqual(json.loads(format_diff_json(rep))["warnings"], rep.warnings)

            # 1) Terminal output
            code, out, err = _run_cli(["diff", str(before_path), str(after_path)])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("Diagnostic Report Diff (after - before)", out)
            self.assertIn("Config-Change Warnings", out)
            self.assertIn("Scalar Metric Deltas (after - before)", out)
            self.assertIn("Per-Level Deltas (after - before)", out)
            self.assertIn("Score Breakdown Deltas", out)
            self.assertIn(DIFF_HONESTY_CAVEAT, out)
            self.assertIn(SAMPLING_NOTE, out)

            # 2) --json output
            code, out, err = _run_cli(["diff", str(before_path), str(after_path), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["before"]["balanced"], False)
            self.assertEqual(data["after"]["balanced"], True)
            self.assertEqual(len(data["scalar_deltas"]), len(SCALAR_METRICS))
            self.assertEqual(len(data["per_level_diffs"]), len(PER_LEVEL_METRICS))
            self.assertEqual(data["honesty_caveat"], DIFF_HONESTY_CAVEAT)
            self.assertEqual(data["sampling_note"], SAMPLING_NOTE)

            # 3) --report PATH writes Markdown file
            code, out, err = _run_cli(
                ["diff", str(before_path), str(after_path), "--report", str(md_path)]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertTrue(md_path.exists())
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Diagnostic Report Diff", md)
            self.assertIn("## Config-Change Warnings", md)
            self.assertIn("## Scalar Metric Deltas (`after - before`)", md)
            self.assertIn("## Per-Level Deltas (`after - before`)", md)
            self.assertIn("## Score Breakdown Deltas (Heuristic Penalties)", md)
            self.assertIn(DIFF_HONESTY_CAVEAT, md)

            # 4) --report - emits Markdown to stdout
            code, out, err = _run_cli(["diff", str(before_path), str(after_path), "--report", "-"])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("# sid-doctor Diagnostic Report Diff", out)

    def test_cli_diff_pq_vs_rkmeans_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rk_path = tmp_dir / "rk.json"
            pq_path = tmp_dir / "pq.json"
            self._write_demo_json(rk_path, ["--seed", "42"])
            self._write_demo_json(pq_path, ["--seed", "42", "--tokenizer", "pq"])

            code, out, err = _run_cli(["diff", str(rk_path), str(pq_path), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["before"]["tokenizer"], "rkmeans")
            self.assertEqual(data["after"]["tokenizer"], "pq")
            self.assertTrue(any("tokenizer differs" in w for w in data["warnings"]))

    def test_cli_diff_bad_input_clean_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_path = tmp_dir / "valid.json"
            valid_path.write_text(json.dumps(_sample_report_dict()), encoding="utf-8")

            malformed_path = tmp_dir / "malformed.json"
            malformed_path.write_text("{bad json", encoding="utf-8")

            missing_field_path = tmp_dir / "missing_field.json"
            missing_data = _sample_report_dict()
            del missing_data["health_score"]
            missing_field_path.write_text(json.dumps(missing_data), encoding="utf-8")

            bool_num_path = tmp_dir / "bool_num.json"
            bool_num_path.write_text(
                json.dumps(_sample_report_dict(collision_count=True)), encoding="utf-8"
            )

            non_finite_path = tmp_dir / "nan.json"
            non_finite_path.write_text(
                json.dumps(_sample_report_dict()).replace("78.5", "Infinity"), encoding="utf-8"
            )

            bad_cases: list[tuple[str, Path, str]] = [
                ("missing_file", tmp_dir / "nope.json", "not found"),
                ("malformed_json", malformed_path, "Invalid JSON"),
                ("missing_field", missing_field_path, "missing required field 'health_score'"),
                ("bool_where_number", bool_num_path, "not boolean"),
                ("non_finite", non_finite_path, "finite number"),
            ]
            for name, bad_path, expected_err in bad_cases:
                with self.subTest(case=name):
                    code, out, err = _run_cli(["diff", str(valid_path), str(bad_path)])
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertTrue(err.startswith("error: "))
                    self.assertIn(expected_err, err)


if __name__ == "__main__":
    unittest.main()
