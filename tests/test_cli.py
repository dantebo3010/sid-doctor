"""Tests for the sid-doctor CLI (demo, check, --json, --report, file import)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor.cli import main


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestCLI(unittest.TestCase):
    def test_demo_terminal_output(self) -> None:
        code, out, err = _run_cli(["demo", "--seed", "42"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("sid-doctor", out)
        self.assertIn("Health Score:", out)
        self.assertIn("Trie-constrained", out)
        self.assertIn("0.00% invalid", out)
        self.assertIn("[", out)  # ASCII bars present

    def test_demo_json_output(self) -> None:
        code, out, err = _run_cli(["demo", "--seed", "42", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["source"], "synthetic")
        self.assertEqual(data["n_items"], 300)
        self.assertEqual(data["unique_full_codes"], 300)
        self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)
        self.assertIn("health_score", data)
        self.assertIn("findings", data)

    def test_demo_markdown_report_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.md"
            code, out, err = _run_cli(["demo", "--seed", "42", "--report", str(report_path)])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertTrue(report_path.exists())
            md = report_path.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Report Card", md)
            self.assertIn("## Summary Metrics", md)
            self.assertIn("## Per-Level Breakdown", md)
            self.assertIn("Trie-constrained invalid-ID rate | 0.00%", md)
            self.assertIn("Markdown report card written to:", out)

    def test_check_with_json_embeddings_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = Path(tmp) / "embeddings.json"
            payload = [
                {"id": f"doc_{i}", "embedding": [float(i % 4), float((i * 3) % 5), float(i) * 0.1]}
                for i in range(24)
            ]
            emb_path.write_text(json.dumps(payload), encoding="utf-8")

            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(emb_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "6",
                    "--samples",
                    "100",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["source"], "json:embeddings.json")
            self.assertEqual(data["n_items"], 24)
            self.assertEqual(data["unique_full_codes"], 24)
            self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)

    def test_check_with_csv_embeddings_file_and_stdout_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "catalog.csv"
            lines = ["id,x,y,z"] + [
                f"item_{i},{i % 3:.1f},{(i * 2) % 4:.1f},{i * 0.25:.2f}"
                for i in range(18)
            ]
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(csv_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "5",
                    "--report",
                    "-",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("# sid-doctor Report Card", out)
            self.assertIn("`csv:catalog.csv`", out)

    def test_check_missing_file_returns_nonzero(self) -> None:
        code, _, err = _run_cli(["check", "--input", "/nonexistent/path/embeddings.json"])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
