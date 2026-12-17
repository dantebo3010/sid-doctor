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


class TestPerformanceAndTryItDocsConsistency(unittest.TestCase):
    """Pin README/examples consistency with post-optimization benchmarks and real-data try-it."""

    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent
        self.readme = (self.repo_root / "README.md").read_text(encoding="utf-8")
        self.benchmarks_readme = (
            self.repo_root / "benchmarks" / "README.md"
        ).read_text(encoding="utf-8")
        self.examples_readme = (
            self.repo_root / "examples" / "README.md"
        ).read_text(encoding="utf-8")

    def test_readme_does_not_claim_stale_pre_optimization_rkmeans_timings(self) -> None:
        for stale in ("5.27 s", "24.64 s", "25.09 s", "118.76 s", "dim=384 is slow"):
            self.assertNotIn(stale, self.readme)

    def test_readme_matches_post_optimization_rkmeans_fit_timings_and_caps(self) -> None:
        for expected in (
            "0.6450",
            "3.0150",
            "2.5287",
            "11.6306",
        ):
            self.assertIn(expected, self.benchmarks_readme)
            self.assertIn(f"{expected} s", self.readme)
        for cap in ("MAX_ITEMS=50,000", "MAX_DIM=512", "MAX_SID_ITEMS=2,000,000"):
            self.assertIn(cap, self.readme)

    def test_real_data_neural_try_it_documented_in_readme_and_examples(self) -> None:
        for required in (
            "experiments/run_e4.py --stage embed",
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "clinc150_val_minilm_l6_v2.npy",
            "--export-sids",
            "--show-collisions 5",
            "74.67%",
            "45.2/100",
        ):
            self.assertIn(required, self.readme)
            self.assertIn(required, self.examples_readme)


if __name__ == "__main__":
    unittest.main()
