"""Tests for the sid-doctor CLI (demo, check, --json, --report, file import)."""

from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from sid_doctor import cli
from sid_doctor.cli import main


def _make_npy_float32(rows: list[list[float]]) -> bytes:
    n_items = len(rows)
    dim = len(rows[0])
    flat = [v for row in rows for v in row]
    payload = struct.pack(f"<{n_items * dim}f", *flat)
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n_items}, {dim}), }}".encode("latin-1")
    pad_len = (64 - ((10 + len(header) + 1) % 64)) % 64
    header_padded = header + (b" " * pad_len) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + payload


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

    def test_check_npy_end_to_end(self) -> None:
        rows = [
            [float(i % 4), float((i * 3) % 5), float(i) * 0.1, float((i % 2) - 0.5)]
            for i in range(24)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / "vectors.npy"
            npy_path.write_bytes(_make_npy_float32(rows))

            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(npy_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "100",
                    "--seed",
                    "42",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["source"], "npy:vectors.npy")
            self.assertEqual(data["n_items"], 24)
            self.assertEqual(data["levels"], 2)
            self.assertEqual(data["codebook_size"], 4)
            self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)

    def test_check_bad_npy_returns_clean_cli_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.npy"
            header = b"{'descr': '|O', 'fortran_order': False, 'shape': (2, 2), }\n"
            bad_path.write_bytes(
                b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + b"\x00" * 16
            )
            code, out, err = _run_cli(["check", "--input", str(bad_path)])
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("error:", err)
            self.assertIn("Object/pickle", err)
            self.assertNotIn("Traceback", err)

    def test_export_sids_then_audit_round_trip(self) -> None:
        rows = [
            [float(i % 4), float((i // 4) % 3), float(i) * 0.05, float(i % 2)]
            for i in range(32)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / "emb.npy"
            sids_path = Path(tmp) / "sids.jsonl"
            npy_path.write_bytes(_make_npy_float32(rows))

            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(npy_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--seed",
                    "42",
                    "--export-sids",
                    str(sids_path),
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            check_data = json.loads(out)
            self.assertTrue(sids_path.exists())

            # Verify JSONL schema: base codes (length L=2, no disambiguation suffix)
            lines = [json.loads(line) for line in sids_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 32)
            self.assertEqual(lines[0]["id"], "item_00000")
            self.assertEqual(len(lines[0]["sid"]), 2)

            # Audit exported SIDs with matching codebook size K=4
            acode, aout, aerr = _run_cli(
                ["audit", str(sids_path), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(acode, 0)
            self.assertEqual(aerr, "")
            audit_data = json.loads(aout)
            self.assertEqual(audit_data["n_items"], check_data["n_items"])
            self.assertEqual(audit_data["levels"], check_data["levels"])
            self.assertEqual(audit_data["unique_base_codes"], check_data["unique_base_codes"])
            self.assertEqual(audit_data["collision_count"], check_data["collision_count"])
            self.assertAlmostEqual(
                audit_data["collision_rate"], check_data["collision_rate"], places=9
            )
            # With 32 items and 4^2 = 16 ID space, collisions must be visible (> 0)
            self.assertGreater(audit_data["collision_count"], 0)

    def test_export_two_seeds_then_compare_round_trip(self) -> None:
        rows = [
            [float(i % 5), float((i * 2) % 7), float(i) * 0.1, float((i * 3) % 4)]
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / "emb.npy"
            s1_path = Path(tmp) / "sids_seed1.jsonl"
            s2_path = Path(tmp) / "sids_seed2.jsonl"
            npy_path.write_bytes(_make_npy_float32(rows))

            for seed, out_path in [(1, s1_path), (2, s2_path)]:
                code, out, err = _run_cli(
                    [
                        "check",
                        "--input",
                        str(npy_path),
                        "--levels",
                        "3",
                        "--codebook-size",
                        "4",
                        "--seed",
                        str(seed),
                        "--export-sids",
                        str(out_path),
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(err, "")
                self.assertIn("Semantic IDs (base codes, pre-suffix) written to:", out)
                self.assertTrue(out_path.exists())

            ccode, cout, cerr = _run_cli(
                ["compare", str(s1_path), str(s2_path), "--json"]
            )
            self.assertEqual(ccode, 0)
            self.assertEqual(cerr, "")
            cmp_data = json.loads(cout)
            self.assertEqual(cmp_data["common_items"], 40)
            self.assertEqual(cmp_data["only_in_before"], 0)
            self.assertEqual(cmp_data["only_in_after"], 0)
            self.assertEqual(len(cmp_data["prefix_ari"]), 3)
            self.assertIn("full_code_ari", cmp_data)

    def test_demo_export_sids_then_audit_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sids_path = Path(tmp) / "demo_sids.jsonl"
            code, out, err = _run_cli(
                ["demo", "--seed", "42", "--export-sids", str(sids_path), "--json"]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            demo_data = json.loads(out)

            acode, aout, aerr = _run_cli(
                ["audit", str(sids_path), "--codebook-size", "12", "--json"]
            )
            self.assertEqual(acode, 0)
            self.assertEqual(aerr, "")
            audit_data = json.loads(aout)
            self.assertEqual(audit_data["n_items"], 300)
            self.assertEqual(audit_data["levels"], 3)
            self.assertEqual(audit_data["collision_count"], demo_data["collision_count"])
            self.assertEqual(audit_data["unique_base_codes"], demo_data["unique_base_codes"])

    def test_demo_export_sids_ndjson_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sids_path = Path(tmp) / "demo_sids.ndjson"
            code, out, err = _run_cli(
                ["demo", "--seed", "42", "--export-sids", str(sids_path), "--json"]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            demo_data = json.loads(out)

            acode, aout, aerr = _run_cli(
                ["audit", str(sids_path), "--codebook-size", "12", "--json"]
            )
            self.assertEqual(acode, 0)
            self.assertEqual(aerr, "")
            audit_data = json.loads(aout)
            self.assertEqual(audit_data["n_items"], 300)
            self.assertEqual(audit_data["collision_count"], demo_data["collision_count"])

    def test_export_sids_rejects_bad_extensions_before_running_pipeline(self) -> None:
        bad_names = ("sids.json", "sids.csv", "sids.tsv", "sids")
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(
                    cli,
                    "_run_pipeline",
                    side_effect=AssertionError("_run_pipeline should not run"),
                ),
                mock.patch.object(
                    cli,
                    "_run_clinc150_pipeline",
                    side_effect=AssertionError("_run_clinc150_pipeline should not run"),
                ),
            ):
                for cmd in ("demo", "check", "clinc150"):
                    for name in bad_names:
                        target = Path(tmp) / cmd / name
                        with self.subTest(cmd=cmd, name=name):
                            code, out, err = _run_cli(
                                [cmd, "--export-sids", str(target)]
                            )
                            self.assertEqual(code, 1)
                            self.assertEqual(out, "")
                            self.assertIn("error:", err)
                            self.assertIn(".jsonl", err)
                            self.assertIn(".ndjson", err)
                            self.assertFalse(target.exists())
                            self.assertFalse(target.parent.exists())


if __name__ == "__main__":
    unittest.main()
