"""Fast unit tests for benchmarks/rkmeans_scaling.py config and JSON output shape."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

_SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "rkmeans_scaling.py"
)
_AUDIT_SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "audit_scaling.py"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_benchmark_module():
    return _load_module("rkmeans_scaling", _SCRIPT_PATH)


def _load_audit_benchmark_module():
    return _load_module("audit_scaling", _AUDIT_SCRIPT_PATH)


class TestRKMeansScalingBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_benchmark_module()

    def test_default_configs_include_required_dimensions_and_sizes(self) -> None:
        configs = self.mod.build_configs()
        pairs = {(c.n, c.dim, c.levels, c.codebook_size) for c in configs}
        self.assertIn((1000, 64, 3, 24), pairs)
        self.assertIn((1000, 384, 3, 24), pairs)
        self.assertIn((3000, 64, 3, 24), pairs)
        self.assertIn((3000, 384, 3, 24), pairs)

    def test_tiny_cli_run_writes_expected_json_shape_and_prints_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "out" / "scaling.json"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = self.mod.main(
                    [
                        "--ns",
                        "20",
                        "--dims",
                        "8",
                        "--levels",
                        "2",
                        "--codebook-size",
                        "4",
                        "--max-iter",
                        "3",
                        "--seed",
                        "7",
                        "--output",
                        str(out_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            payload = json.loads(out_path.read_text(encoding="utf-8"))

            self.assertEqual(payload["benchmark"], "rkmeans_scaling")
            self.assertEqual(len(payload["results"]), 1)
            row = payload["results"][0]
            expected_keys = {
                "n",
                "dim",
                "L",
                "K",
                "seed",
                "max_iter",
                "wall_seconds",
                "python_version",
                "platform",
            }
            self.assertTrue(expected_keys.issubset(row.keys()))
            self.assertEqual(row["n"], 20)
            self.assertEqual(row["dim"], 8)
            self.assertEqual(row["L"], 2)
            self.assertEqual(row["K"], 4)
            self.assertEqual(row["seed"], 7)
            self.assertEqual(row["max_iter"], 3)
            self.assertGreaterEqual(row["wall_seconds"], 0.0)
            self.assertIn("wall_s", stdout.getvalue())

    def test_invalid_ns_returns_error_exit_code(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            rc = self.mod.main(["--ns", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("Error:", stderr.getvalue())


class TestAuditScalingBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_audit_benchmark_module()

    def test_default_configs_cover_scaling_sizes(self) -> None:
        configs = self.mod.build_configs()
        self.assertEqual([c.n for c in configs], [10_000, 100_000, 500_000, 1_000_000])
        for cfg in configs:
            self.assertEqual(cfg.levels, 3)
            self.assertEqual(cfg.codebook_size, 128)
            self.assertLess(cfg.active_codebook_size, cfg.codebook_size)
            self.assertGreaterEqual(cfg.repeats, 3)

    def test_synthetic_csv_generator_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "a.csv"
            p2 = Path(tmpdir) / "b.csv"
            s1 = self.mod.write_synthetic_sid_csv(
                p1,
                n_items=50,
                levels=3,
                active_codebook_size=12,
                skew_exponent=1.35,
                seed=99,
            )
            s2 = self.mod.write_synthetic_sid_csv(
                p2,
                n_items=50,
                levels=3,
                active_codebook_size=12,
                skew_exponent=1.35,
                seed=99,
            )
            self.assertEqual(s1, s2)
            self.assertEqual(p1.read_text(encoding="utf-8"), p2.read_text(encoding="utf-8"))

    def test_tiny_cli_run_writes_expected_json_shape_and_prints_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "out" / "audit_scaling.json"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = self.mod.main(
                    [
                        "--ns",
                        "50",
                        "--levels",
                        "3",
                        "--codebook-size",
                        "16",
                        "--active-codebook-size",
                        "12",
                        "--skew-exponent",
                        "1.35",
                        "--repeats",
                        "2",
                        "--seed",
                        "7",
                        "--output",
                        str(out_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            payload = json.loads(out_path.read_text(encoding="utf-8"))

            self.assertEqual(payload["benchmark"], "audit_scaling")
            self.assertEqual(len(payload["results"]), 1)
            row = payload["results"][0]
            expected_keys = {
                "n",
                "L",
                "K",
                "active_K",
                "skew_exponent",
                "seed",
                "repeats",
                "csv_size_bytes",
                "load_median_seconds",
                "audit_median_seconds",
                "total_median_seconds",
                "load_seconds_runs",
                "audit_seconds_runs",
                "audit_items_per_second",
                "collision_rate",
                "max_bucket_size",
                "python_version",
                "platform",
            }
            self.assertTrue(expected_keys.issubset(row.keys()))
            self.assertEqual(row["n"], 50)
            self.assertEqual(row["L"], 3)
            self.assertEqual(row["K"], 16)
            self.assertEqual(row["active_K"], 12)
            self.assertEqual(row["repeats"], 2)
            self.assertEqual(len(row["load_seconds_runs"]), 2)
            self.assertEqual(len(row["audit_seconds_runs"]), 2)
            self.assertGreaterEqual(row["load_median_seconds"], 0.0)
            self.assertGreaterEqual(row["audit_median_seconds"], 0.0)
            self.assertIn("audit_med_s", stdout.getvalue())

    def test_invalid_cli_args_return_error_exit_code(self) -> None:
        for bad_argv in (
            ["--ns", "0"],
            ["--repeats", "0"],
            ["--codebook-size", "8", "--active-codebook-size", "9"],
            ["--skew-exponent", "0"],
        ):
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc = self.mod.main(bad_argv)
            self.assertEqual(rc, 2)
            self.assertIn("Error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
