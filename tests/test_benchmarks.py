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


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("rkmeans_scaling", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


if __name__ == "__main__":
    unittest.main()
