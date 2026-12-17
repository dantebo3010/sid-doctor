"""Tests for the sid-doctor CLI (demo, check, --json, --report, file import)."""

from __future__ import annotations

import gzip
import io
import json
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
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


def _make_npy_int32(rows: list[tuple[int, ...]]) -> bytes:
    n_items = len(rows)
    levels = len(rows[0])
    flat = [v for row in rows for v in row]
    payload = struct.pack(f"<{n_items * levels}i", *flat)
    header = f"{{'descr': '<i4', 'fortran_order': False, 'shape': ({n_items}, {levels}), }}".encode("latin-1")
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

    def test_check_with_jsonl_and_tsv_embeddings_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "catalog.jsonl"
            jsonl_lines = [
                json.dumps(
                    {
                        "id": f"doc_{i}",
                        "embedding": [float(i % 4), float((i * 3) % 5), float(i) * 0.1],
                    }
                )
                for i in range(16)
            ]
            jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(jsonl_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "100",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["source"], "jsonl:catalog.jsonl")
            self.assertEqual(data["n_items"], 16)
            self.assertEqual(data["unique_full_codes"], 16)
            self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)

            # Positional JSONL + --ids + --export-sids
            pos_jsonl = Path(tmp) / "pos.ndjson"
            pos_jsonl.write_text(
                "\n".join(
                    json.dumps([float(i % 4), float((i * 2) % 3), float(i) * 0.1])
                    for i in range(8)
                )
                + "\n",
                encoding="utf-8",
            )
            ids_path = Path(tmp) / "ids.txt"
            expected_ids = [f"sku-{i:02d}" for i in range(8)]
            ids_path.write_text("\n".join(expected_ids) + "\n", encoding="utf-8")
            sids_out = Path(tmp) / "sids.jsonl"

            code_p, _, err_p = _run_cli(
                [
                    "check",
                    "--input",
                    str(pos_jsonl),
                    "--ids",
                    str(ids_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--export-sids",
                    str(sids_out),
                ]
            )
            self.assertEqual(code_p, 0)
            self.assertEqual(err_p, "")
            exported = [
                json.loads(line)["id"]
                for line in sids_out.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(exported, expected_ids)

            # TSV with header and IDs
            tsv_path = Path(tmp) / "catalog.tsv"
            tsv_lines = ["id\tx\ty\tz"] + [
                f"item_{i}\t{i % 3:.1f}\t{(i * 2) % 4:.1f}\t{i * 0.25:.2f}"
                for i in range(12)
            ]
            tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
            code_t, out_t, err_t = _run_cli(
                [
                    "check",
                    "--input",
                    str(tsv_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--json",
                ]
            )
            self.assertEqual(code_t, 0)
            self.assertEqual(err_t, "")
            self.assertEqual(json.loads(out_t)["source"], "tsv:catalog.tsv")

            # Explicit-ID JSONL conflicts with --ids cleanly
            code_c, out_c, err_c = _run_cli(
                ["check", "--input", str(jsonl_path), "--ids", str(ids_path)]
            )
            self.assertEqual(code_c, 1)
            self.assertEqual(out_c, "")
            self.assertIn("already contains explicit item IDs", err_c)
            self.assertNotIn("Traceback", err_c)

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

    def test_check_npy_with_ids_txt_and_json_round_trip_audit_and_compare(self) -> None:
        rows = [
            [float(i % 4), float((i // 4) % 3), float(i) * 0.05, float(i % 2)]
            for i in range(24)
        ]
        real_ids = [f"sku-{1000 + i}" for i in range(24)]
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / "emb.npy"
            ids_txt = Path(tmp) / "ids.txt"
            ids_json = Path(tmp) / "ids.json"
            sids_a = Path(tmp) / "sids_a.jsonl"
            sids_b = Path(tmp) / "sids_b.jsonl"

            npy_path.write_bytes(_make_npy_float32(rows))
            ids_txt.write_text("\n".join(real_ids) + "\n", encoding="utf-8")

            # Run A: .npy + plain-text --ids + --export-sids
            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(npy_path),
                    "--ids",
                    str(ids_txt),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--seed",
                    "42",
                    "--export-sids",
                    str(sids_a),
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            check_data = json.loads(out)

            exported_a = [
                json.loads(line)
                for line in sids_a.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([r["id"] for r in exported_a], real_ids)

            # Audit exported SIDs with real IDs
            acode, aout, aerr = _run_cli(
                ["audit", str(sids_a), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(acode, 0)
            self.assertEqual(aerr, "")
            audit_data = json.loads(aout)
            self.assertEqual(audit_data["n_items"], 24)
            self.assertEqual(audit_data["collision_count"], check_data["collision_count"])

            # Run B: subset with reversed row order + JSON --ids to prove compare aligns on real IDs
            npy_sub = Path(tmp) / "emb_sub.npy"
            sub_rows = list(reversed(rows[:20]))
            sub_ids = list(reversed(real_ids[:20]))
            npy_sub.write_bytes(_make_npy_float32(sub_rows))
            ids_json.write_text(json.dumps(sub_ids), encoding="utf-8")

            code_b, _, err_b = _run_cli(
                [
                    "check",
                    "--input",
                    str(npy_sub),
                    "--ids",
                    str(ids_json),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--seed",
                    "43",
                    "--export-sids",
                    str(sids_b),
                ]
            )
            self.assertEqual(code_b, 0)
            self.assertEqual(err_b, "")

            # Compare aligns by real SKU IDs: 20 common, 4 only in before, 0 only in after
            ccode, cout, cerr = _run_cli(
                ["compare", str(sids_a), str(sids_b), "--json"]
            )
            self.assertEqual(ccode, 0)
            self.assertEqual(cerr, "")
            cmp_data = json.loads(cout)
            self.assertEqual(cmp_data["common_items"], 20)
            self.assertEqual(cmp_data["only_in_before"], 4)
            self.assertEqual(cmp_data["only_in_after"], 0)

    def test_check_ids_errors_fail_fast_before_tokenizer(self) -> None:
        rows = [[float(i), float(i + 1)] for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / "emb.npy"
            npy_path.write_bytes(_make_npy_float32(rows))

            bad_dup = Path(tmp) / "dup.txt"
            bad_dup.write_text("a\nb\na\nd\n", encoding="utf-8")

            bad_empty = Path(tmp) / "empty.txt"
            bad_empty.write_text("a\n\nc\nd\n", encoding="utf-8")

            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text(json.dumps(["a", 2, "c", "d"]), encoding="utf-8")

            bad_mismatch = Path(tmp) / "short.txt"
            bad_mismatch.write_text("a\nb\nc\n", encoding="utf-8")

            good_ids = Path(tmp) / "good.txt"
            good_ids.write_text("u1\nu2\nu3\nu4\n", encoding="utf-8")

            csv_with_ids = Path(tmp) / "with_ids.csv"
            csv_with_ids.write_text(
                "id,x,y\nd1,0,1\nd2,1,2\nd3,2,3\nd4,3,4\n", encoding="utf-8"
            )

            with mock.patch.object(
                cli.RKMeansTokenizer,
                "fit_transform",
                side_effect=AssertionError("RKMeansTokenizer.fit_transform should not run"),
            ):
                cases = [
                    ("duplicate", ["--input", str(npy_path), "--ids", str(bad_dup)], "Duplicate"),
                    ("empty", ["--input", str(npy_path), "--ids", str(bad_empty)], "Empty"),
                    ("non_string_json", ["--input", str(npy_path), "--ids", str(bad_json)], "Non-string"),
                    ("mismatch", ["--input", str(npy_path), "--ids", str(bad_mismatch)], "mismatch"),
                    ("conflict", ["--input", str(csv_with_ids), "--ids", str(good_ids)], "already contains explicit item IDs"),
                ]
                for label, extra_args, expected_substr in cases:
                    with self.subTest(case=label):
                        code, out, err = _run_cli(["check", *extra_args])
                        self.assertEqual(code, 1)
                        self.assertEqual(out, "")
                        self.assertIn("error:", err)
                        self.assertIn(expected_substr, err)
                        self.assertNotIn("Traceback", err)

    def test_demo_and_check_balanced_cli_flag(self) -> None:
        code_def, out_def, err_def = _run_cli(["demo", "--seed", "42", "--json"])
        self.assertEqual(code_def, 0)
        self.assertEqual(err_def, "")
        data_def = json.loads(out_def)
        self.assertFalse(data_def["balanced"])

        code_bal, out_bal, err_bal = _run_cli(["demo", "--seed", "42", "--balanced", "--json"])
        self.assertEqual(code_bal, 0)
        self.assertEqual(err_bal, "")
        data_bal = json.loads(out_bal)
        self.assertTrue(data_bal["balanced"])
        self.assertAlmostEqual(data_bal["prefix_imbalance"], 1.0)

        code_term, out_term, err_term = _run_cli(["demo", "--seed", "42", "--balanced"])
        self.assertEqual(code_term, 0)
        self.assertEqual(err_term, "")
        self.assertIn("Assignment: balanced", out_term)

        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "balanced_report.md"
            sids_path = Path(tmp) / "balanced_sids.jsonl"
            code_chk, out_chk, err_chk = _run_cli(
                [
                    "check",
                    "--items",
                    "25",
                    "--dim",
                    "6",
                    "--clusters",
                    "3",
                    "--skew",
                    "1.5",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--seed",
                    "42",
                    "--balanced",
                    "--report",
                    str(md_path),
                    "--export-sids",
                    str(sids_path),
                    "--json",
                ]
            )
            self.assertEqual(code_chk, 0)
            self.assertEqual(err_chk, "")
            chk_data = json.loads(out_chk)
            self.assertTrue(chk_data["balanced"])
            self.assertIn("balanced (greedy, cap ceil(n/k))", md_path.read_text(encoding="utf-8"))

            rows = [
                json.loads(line)["sid"]
                for line in sids_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 25)
            for lvl in range(2):
                counts: dict[int, int] = {}
                for sid in rows:
                    counts[sid[lvl]] = counts.get(sid[lvl], 0) + 1
                self.assertLessEqual(max(counts.values()), 7)  # ceil(25 / 4) == 7

    def test_demo_svg_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "nested" / "demo.svg"
            code, out, err = _run_cli(["demo", "--seed", "42", "--svg", str(svg_path)])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertTrue(svg_path.exists())
            self.assertIn(f"SVG visual written to: {svg_path}", out)

            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn("sid-doctor | synthetic (300 Items)", svg_text)
            self.assertIn("L=3 · K=12 (space 1,728)", svg_text)
            self.assertIn("81.7/100 (Grade B)", svg_text)
            self.assertIn("10.67% (32/300, max 3)", svg_text)
            self.assertIn("0.00% invalid", svg_text)
            self.assertNotIn("on real text vectors", svg_text)
            self.assertNotIn("data_full.json", svg_text)
            self.assertNotIn("balanced (greedy)", svg_text)

            bal_svg_path = Path(tmp) / "demo_balanced.svg"
            code_b, _, err_b = _run_cli(
                ["demo", "--seed", "42", "--balanced", "--svg", str(bal_svg_path)]
            )
            self.assertEqual(code_b, 0)
            self.assertEqual(err_b, "")
            bal_svg = bal_svg_path.read_text(encoding="utf-8")
            self.assertEqual(ET.fromstring(bal_svg).tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn("balanced (greedy)", bal_svg)

    def test_check_svg_output_with_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = Path(tmp) / "catalog&1.json"
            payload = [
                {"id": f"doc_{i}", "embedding": [float(i % 4), float((i * 3) % 5), float(i) * 0.1]}
                for i in range(16)
            ]
            emb_path.write_text(json.dumps(payload), encoding="utf-8")
            svg_path = Path(tmp) / "charts" / "check.svg"

            code, out, err = _run_cli(
                [
                    "check",
                    "--input",
                    str(emb_path),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "100",
                    "--seed",
                    "42",
                    "--svg",
                    str(svg_path),
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertTrue(svg_path.exists())

            data = json.loads(out)
            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn("json:catalog&amp;1.json (16 Items)", svg_text)
            self.assertIn(f"{data['health_score']:.1f}/100 (Grade {data['health_grade']})", svg_text)
            self.assertIn(f"{data['collision_rate'] * 100:.2f}%", svg_text)
            self.assertIn("0.00% invalid", svg_text)
            self.assertNotIn("on real text vectors", svg_text)
            self.assertNotIn("data_full.json", svg_text)

    def test_demo_and_check_without_svg_write_nothing_extra(self) -> None:
        with mock.patch.object(
            cli,
            "format_svg",
            side_effect=AssertionError("format_svg should not be called when --svg is absent"),
        ):
            code_d, out_d, err_d = _run_cli(["demo", "--seed", "42"])
            self.assertEqual(code_d, 0)
            self.assertEqual(err_d, "")
            self.assertNotIn("SVG visual written to:", out_d)

            code_c, out_c, err_c = _run_cli(
                [
                    "check",
                    "--items",
                    "16",
                    "--dim",
                    "4",
                    "--clusters",
                    "2",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(code_c, 0)
            self.assertEqual(err_c, "")
            self.assertNotIn("SVG visual written to:", out_c)

    def test_audit_npy_smoke_and_error(self) -> None:
        codes = [(0, 1, 2), (0, 1, 2), (1, 2, 3), (2, 0, 1)]
        flat = [tok for row in codes for tok in row]
        header = b"{'descr': '<i4', 'fortran_order': False, 'shape': (4, 3), }\n"
        raw = (
            b"\x93NUMPY\x01\x00"
            + struct.pack("<H", len(header))
            + header
            + struct.pack(f"<{len(flat)}i", *flat)
        )
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / "codes.npy"
            npy_path.write_bytes(raw)

            code, out, err = _run_cli(
                ["audit", str(npy_path), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["source"], "npy:codes.npy")
            self.assertEqual(data["n_items"], 4)
            self.assertEqual(data["levels"], 3)
            self.assertEqual(data["unique_base_codes"], 3)
            self.assertAlmostEqual(data["collision_rate"], 0.25)

            bad_path = Path(tmp) / "float_codes.npy"
            bad_path.write_bytes(_make_npy_float32([[0.0, 1.0], [2.0, 3.0]]))
            bcode, bout, berr = _run_cli(["audit", str(bad_path)])
            self.assertEqual(bcode, 1)
            self.assertEqual(bout, "")
            self.assertIn("error:", berr)
            self.assertIn("Floating-point", berr)
            self.assertNotIn("Traceback", berr)

    def test_compare_reordered_npy_with_sidecars_aligns_correctly(self) -> None:
        before_codes = [(0, 1), (0, 2), (1, 0), (1, 1)]
        before_ids = ["sku-a", "sku-b", "sku-c", "sku-d"]
        # Reordered rows; only sku-c changes at level 1 ((1, 0) -> (1, 2)).
        after_codes = [(1, 1), (0, 2), (0, 1), (1, 2)]
        after_ids = ["sku-d", "sku-b", "sku-a", "sku-c"]

        with tempfile.TemporaryDirectory() as tmp:
            p_before = Path(tmp) / "before.npy"
            p_after = Path(tmp) / "after.npy"
            p_before.write_bytes(_make_npy_int32(before_codes))
            p_after.write_bytes(_make_npy_int32(after_codes))

            p_before_ids = Path(tmp) / "before_ids.txt"
            p_before_ids.write_text("\n".join(before_ids) + "\n", encoding="utf-8")
            p_after_ids = Path(tmp) / "after_ids.json"
            p_after_ids.write_text(json.dumps(after_ids), encoding="utf-8")

            # Without sidecars, positional alignment misaligns reordered rows.
            c0, out0, err0 = _run_cli(["compare", str(p_before), str(p_after), "--json"])
            self.assertEqual(c0, 0)
            self.assertEqual(err0, "")
            rep0 = json.loads(out0)
            self.assertEqual(rep0["common_items"], 4)
            self.assertEqual(rep0["exact_full_code_matches"], 1)
            self.assertAlmostEqual(rep0["exact_full_code_match_rate"], 0.25)
            self.assertEqual(rep0["exact_prefix1_matches"], 2)
            self.assertAlmostEqual(rep0["exact_prefix1_match_rate"], 0.5)

            # With sidecars, real IDs align accurately across row orders.
            c1, out1, err1 = _run_cli(
                [
                    "compare",
                    str(p_before),
                    str(p_after),
                    "--before-ids",
                    str(p_before_ids),
                    "--after-ids",
                    str(p_after_ids),
                    "--json",
                ]
            )
            self.assertEqual(c1, 0)
            self.assertEqual(err1, "")
            rep1 = json.loads(out1)
            self.assertEqual(rep1["common_items"], 4)
            self.assertEqual(rep1["only_in_before"], 0)
            self.assertEqual(rep1["only_in_after"], 0)
            self.assertEqual(rep1["exact_full_code_matches"], 3)
            self.assertAlmostEqual(rep1["exact_full_code_match_rate"], 0.75)
            self.assertEqual(rep1["exact_prefix1_matches"], 4)
            self.assertAlmostEqual(rep1["exact_prefix1_match_rate"], 1.0)
            self.assertAlmostEqual(rep1["prefix_ari"][0]["ari"], 1.0)
            self.assertAlmostEqual(rep1["full_code_ari"], 1.0)

    def test_audit_repair_and_evaluate_cli_with_npy_sidecar(self) -> None:
        from sid_doctor.sidfiles import load_sids

        codes = [(0, 1), (0, 1), (1, 0)]
        ids = ["sku-z", "sku-a", "sku-m"]
        with tempfile.TemporaryDirectory() as tmp:
            p_npy = Path(tmp) / "codes.npy"
            p_npy.write_bytes(_make_npy_int32(codes))
            p_ids = Path(tmp) / "ids.txt"
            p_ids.write_text("\n".join(ids) + "\n", encoding="utf-8")

            # audit --ids succeeds on positional .npy
            ca, outa, erra = _run_cli(
                ["audit", str(p_npy), "--ids", str(p_ids), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(ca, 0)
            self.assertEqual(erra, "")
            audit_data = json.loads(outa)
            self.assertEqual(audit_data["n_items"], 3)
            self.assertEqual(audit_data["unique_base_codes"], 2)

            # repair --ids emits JSONL with real sidecar IDs sorted lexicographically
            p_repaired = Path(tmp) / "repaired.jsonl"
            cr, outr, errr = _run_cli(
                ["repair", str(p_npy), "--ids", str(p_ids), "--out", str(p_repaired), "--json"]
            )
            self.assertEqual(cr, 0)
            self.assertEqual(errr, "")
            rep_data = json.loads(outr)
            self.assertEqual(rep_data["post_repair_uniqueness"], 1.0)
            repaired_cat = load_sids(p_repaired)
            self.assertEqual(repaired_cat.item_ids, ["sku-a", "sku-m", "sku-z"])
            self.assertEqual(repaired_cat.codes, [(0, 1, 0), (1, 0, 0), (0, 1, 1)])

            # audit --ids rejects explicit-ID JSONL cleanly
            cbad, outbad, errbad = _run_cli(
                ["audit", str(p_repaired), "--ids", str(p_ids)]
            )
            self.assertEqual(cbad, 1)
            self.assertEqual(outbad, "")
            self.assertIn("already contains explicit item IDs", errbad)
            self.assertNotIn("Traceback", errbad)

            # evaluate --sids <npy> --ids <sidecar> resolves real target item IDs
            p_preds = Path(tmp) / "preds.jsonl"
            p_preds.write_text(
                json.dumps(
                    {"query_id": "q1", "target": "sku-z", "predictions": [[0, 1], [1, 0]]}
                )
                + "\n",
                encoding="utf-8",
            )
            ce, oute, erre = _run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(p_npy),
                    "--ids",
                    str(p_ids),
                    "--predictions",
                    str(p_preds),
                    "--k",
                    "2",
                    "--json",
                ]
            )
            self.assertEqual(ce, 0)
            self.assertEqual(erre, "")
            eval_data = json.loads(oute)
            self.assertEqual(eval_data["n_queries"], 1)
            self.assertEqual(eval_data["colliding_target_queries"], 1)
            self.assertAlmostEqual(eval_data["per_k"][0]["sid_hit"], 1.0)
            self.assertAlmostEqual(eval_data["per_k"][0]["item_hit"], 1.0)

    def test_npz_cli_smoke_check_and_all_sid_commands(self) -> None:
        from sid_doctor.sidfiles import load_sids

        def _make_u_npy(strings: list[str], width: int = 8) -> bytes:
            payload = b"".join(s.ljust(width, "\x00").encode("utf-32-le") for s in strings)
            hdr = f"{{'descr': '<U{width}', 'fortran_order': False, 'shape': ({len(strings)},), }}".encode("latin-1")
            pad = (64 - ((10 + len(hdr) + 1) % 64)) % 64
            hdr_padded = hdr + (b" " * pad) + b"\n"
            return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_padded)) + hdr_padded + payload

        with tempfile.TemporaryDirectory() as tmp:
            # 1) check --input emb.npz (with ids.npy) + --export-sids + --ids conflict
            emb_rows = [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.9, 0.1, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.9, 0.1],
            ]
            emb_ids = [f"prod-{i}" for i in range(6)]
            p_emb_npz = Path(tmp) / "emb.npz"
            with zipfile.ZipFile(p_emb_npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("embeddings.npy", _make_npy_float32(emb_rows))
                zf.writestr("ids.npy", _make_u_npy(emb_ids))

            p_exported = Path(tmp) / "exported.jsonl"
            cc, outc, errc = _run_cli(
                [
                    "check",
                    "--input",
                    str(p_emb_npz),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "3",
                    "--samples",
                    "20",
                    "--export-sids",
                    str(p_exported),
                    "--json",
                ]
            )
            self.assertEqual(cc, 0, msg=errc)
            self.assertEqual(errc, "")
            check_data = json.loads(outc)
            self.assertEqual(check_data["n_items"], 6)
            self.assertEqual(load_sids(p_exported).item_ids, emb_ids)

            p_sidecar = Path(tmp) / "sidecar.txt"
            p_sidecar.write_text("\n".join(emb_ids) + "\n", encoding="utf-8")
            cconf, _, errconf = _run_cli(
                ["check", "--input", str(p_emb_npz), "--ids", str(p_sidecar)]
            )
            self.assertEqual(cconf, 1)
            self.assertIn("already contains explicit item IDs", errconf)
            self.assertNotIn("Traceback", errconf)

            # 2) SID commands: audit, compare, repair, trie, evaluate on .npz
            p_before = Path(tmp) / "before.npz"
            p_after = Path(tmp) / "after.npz"
            with zipfile.ZipFile(p_before, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("codes.npy", _make_npy_int32([(0, 1), (0, 1), (1, 0)]))
                zf.writestr("ids.npy", _make_u_npy(["sku-a", "sku-b", "sku-c"]))
            with zipfile.ZipFile(p_after, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("codes.npy", _make_npy_int32([(0, 1), (1, 1), (1, 0)]))
                zf.writestr("ids.npy", _make_u_npy(["sku-a", "sku-b", "sku-c"]))

            ca, outa, erra = _run_cli(["audit", str(p_before), "--codebook-size", "4", "--json"])
            self.assertEqual(ca, 0, msg=erra)
            self.assertEqual(json.loads(outa)["unique_base_codes"], 2)

            cm, outm, errm = _run_cli(["compare", str(p_before), str(p_after), "--json"])
            self.assertEqual(cm, 0, msg=errm)
            self.assertEqual(json.loads(outm)["common_items"], 3)

            p_rep = Path(tmp) / "repaired.jsonl"
            cr, outr, errr = _run_cli(
                ["repair", str(p_before), "--out", str(p_rep), "--json"]
            )
            self.assertEqual(cr, 0, msg=errr)
            self.assertEqual(json.loads(outr)["post_repair_uniqueness"], 1.0)
            self.assertEqual(load_sids(p_rep).item_ids, ["sku-a", "sku-b", "sku-c"])

            p_trie = Path(tmp) / "trie.json"
            ct, outt, errt = _run_cli(["trie", str(p_before), "--out", str(p_trie), "--json"])
            self.assertEqual(ct, 0, msg=errt)
            self.assertEqual(json.loads(outt)["n_unique_codes"], 2)

            p_preds = Path(tmp) / "preds.jsonl"
            p_preds.write_text(
                json.dumps(
                    {"query_id": "q1", "target": "sku-b", "predictions": [[0, 1], [1, 0]]}
                )
                + "\n",
                encoding="utf-8",
            )
            ce, oute, erre = _run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(p_before),
                    "--predictions",
                    str(p_preds),
                    "--k",
                    "2",
                    "--json",
                ]
            )
            self.assertEqual(ce, 0, msg=erre)
            self.assertEqual(json.loads(oute)["colliding_target_queries"], 1)

            # Corrupt .npz exits 1 cleanly without traceback
            p_bad = Path(tmp) / "bad.npz"
            p_bad.write_bytes(b"corrupt")
            cb, _, errb = _run_cli(["audit", str(p_bad)])
            self.assertEqual(cb, 1)
            self.assertIn("Invalid or corrupt .npz", errb)
            self.assertNotIn("Traceback", errb)

    def test_gzip_sids_cli_audit_and_all_sid_commands(self) -> None:
        from sid_doctor.sidfiles import load_sids

        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        before_raw = (examples_dir / "sids_before.jsonl").read_bytes()
        after_raw = (examples_dir / "sids_after.jsonl").read_bytes()

        with tempfile.TemporaryDirectory() as tmp:
            p_before_gz = Path(tmp) / "sids_before.jsonl.gz"
            p_after_gz = Path(tmp) / "sids_after.jsonl.gz"
            p_before_gz.write_bytes(gzip.compress(before_raw))
            p_after_gz.write_bytes(gzip.compress(after_raw))

            # audit on gzipped example matches uncompressed example metrics exactly
            c_plain, out_plain, err_plain = _run_cli(
                ["audit", str(examples_dir / "sids_before.jsonl"), "--codebook-size", "4", "--json"]
            )
            c_gz, out_gz, err_gz = _run_cli(
                ["audit", str(p_before_gz), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(c_plain, 0, msg=err_plain)
            self.assertEqual(c_gz, 0, msg=err_gz)
            self.assertEqual(err_gz, "")
            d_plain = json.loads(out_plain)
            d_gz = json.loads(out_gz)
            self.assertEqual(d_gz["source"], "jsonl.gz:sids_before.jsonl.gz")
            d_plain.pop("source")
            d_gz.pop("source")
            d_plain.pop("runtime_ms")
            d_gz.pop("runtime_ms")
            self.assertEqual(d_gz, d_plain)

            # compare, repair, trie, lookup, evaluate all accept gzipped SID catalogs
            cm, outm, errm = _run_cli(["compare", str(p_before_gz), str(p_after_gz), "--json"])
            self.assertEqual(cm, 0, msg=errm)
            self.assertEqual(json.loads(outm)["common_items"], 11)

            p_rep = Path(tmp) / "repaired.jsonl"
            cr, outr, errr = _run_cli(["repair", str(p_before_gz), "--out", str(p_rep), "--json"])
            self.assertEqual(cr, 0, msg=errr)
            self.assertEqual(json.loads(outr)["post_repair_uniqueness"], 1.0)
            self.assertEqual(load_sids(p_rep).n_items, 12)

            p_trie = Path(tmp) / "trie.json"
            ct, outt, errt = _run_cli(["trie", str(p_before_gz), "--out", str(p_trie), "--json"])
            self.assertEqual(ct, 0, msg=errt)
            self.assertEqual(json.loads(outt)["n_unique_codes"], 9)

            cl, outl, errl = _run_cli(["lookup", str(p_before_gz), "--prefix", "0,0", "--json"])
            self.assertEqual(cl, 0, msg=errl)
            self.assertEqual(json.loads(outl)["total_matches"], 3)

            ce, oute, erre = _run_cli(
                [
                    "evaluate",
                    "--sids",
                    str(p_before_gz),
                    "--predictions",
                    str(examples_dir / "predictions_cce.jsonl"),
                    "--k",
                    "5",
                    "--json",
                ]
            )
            self.assertEqual(ce, 0, msg=erre)
            self.assertEqual(json.loads(oute)["catalog_source"], "jsonl.gz:sids_before.jsonl.gz")

            # Corrupt .jsonl.gz and unsupported .npy.gz exit 1 cleanly without traceback
            p_corrupt = Path(tmp) / "corrupt.jsonl.gz"
            p_corrupt.write_bytes(b"not gzip")
            cb, _, errb = _run_cli(["audit", str(p_corrupt)])
            self.assertEqual(cb, 1)
            self.assertIn("Invalid, corrupt, or truncated gzip", errb)
            self.assertNotIn("Traceback", errb)

            p_npy_gz = Path(tmp) / "codes.npy.gz"
            p_npy_gz.write_bytes(gzip.compress(b"dummy"))
            cu, _, erru = _run_cli(["audit", str(p_npy_gz)])
            self.assertEqual(cu, 1)
            self.assertIn(".npy.gz", erru)
            self.assertNotIn("Traceback", erru)

    def test_tsv_and_tsv_gz_cli_audit(self) -> None:
        csv_body = "id,l0,l1,l2\na,0,0,1\nb,0,0,1\nc,0,1,2\nd,1,0,0\n"
        tsv_body = csv_body.replace(",", "\t")

        with tempfile.TemporaryDirectory() as tmp:
            p_csv = Path(tmp) / "sids.csv"
            p_tsv = Path(tmp) / "sids.tsv"
            p_tsv_gz = Path(tmp) / "sids.tsv.gz"
            p_csv.write_text(csv_body, encoding="utf-8")
            p_tsv.write_text(tsv_body, encoding="utf-8")
            p_tsv_gz.write_bytes(gzip.compress(tsv_body.encode("utf-8")))

            c_csv, out_csv, err_csv = _run_cli(
                ["audit", str(p_csv), "--codebook-size", "4", "--json"]
            )
            c_tsv, out_tsv, err_tsv = _run_cli(
                ["audit", str(p_tsv), "--codebook-size", "4", "--json"]
            )
            c_gz, out_gz, err_gz = _run_cli(
                ["audit", str(p_tsv_gz), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(c_csv, 0, msg=err_csv)
            self.assertEqual(c_tsv, 0, msg=err_tsv)
            self.assertEqual(c_gz, 0, msg=err_gz)
            self.assertEqual(err_tsv, "")
            self.assertEqual(err_gz, "")

            d_csv = json.loads(out_csv)
            d_tsv = json.loads(out_tsv)
            d_gz = json.loads(out_gz)
            self.assertEqual(d_tsv["source"], "tsv:sids.tsv")
            self.assertEqual(d_gz["source"], "tsv.gz:sids.tsv.gz")
            for d in (d_csv, d_tsv, d_gz):
                d.pop("source")
                d.pop("runtime_ms")
            self.assertEqual(d_tsv, d_csv)
            self.assertEqual(d_gz, d_csv)

            # Corrupt .tsv.gz exits 1 cleanly without traceback
            p_corrupt = Path(tmp) / "corrupt.tsv.gz"
            p_corrupt.write_bytes(b"not gzip")
            cb, _, errb = _run_cli(["audit", str(p_corrupt)])
            self.assertEqual(cb, 1)
            self.assertIn("Invalid, corrupt, or truncated gzip", errb)
            self.assertNotIn("Traceback", errb)

    def test_tokenizer_pq_demo_check_reports_and_export_audit(self) -> None:
        # Default demo is rkmeans and matches explicit --tokenizer rkmeans
        c_def, out_def, err_def = _run_cli(["demo", "--seed", "42", "--json"])
        c_rk, out_rk, err_rk = _run_cli(
            ["demo", "--seed", "42", "--tokenizer", "rkmeans", "--json"]
        )
        self.assertEqual(c_def, 0)
        self.assertEqual(c_rk, 0)
        self.assertEqual(err_def, "")
        self.assertEqual(err_rk, "")
        d_def = json.loads(out_def)
        d_rk = json.loads(out_rk)
        self.assertEqual(d_def["tokenizer"], "rkmeans")
        self.assertEqual(d_rk["tokenizer"], "rkmeans")
        self.assertEqual(d_def["health_score"], d_rk["health_score"])
        self.assertEqual(d_def["collision_count"], d_rk["collision_count"])

        # PQ demo produces pq-labeled JSON, terminal, Markdown, SVG
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "pq.md"
            svg_path = Path(tmp) / "pq.svg"
            c_pq, out_pq, err_pq = _run_cli(
                [
                    "demo",
                    "--seed",
                    "42",
                    "--tokenizer",
                    "pq",
                    "--report",
                    str(md_path),
                    "--svg",
                    str(svg_path),
                    "--json",
                ]
            )
            self.assertEqual(c_pq, 0)
            self.assertEqual(err_pq, "")
            d_pq = json.loads(out_pq)
            self.assertEqual(d_pq["tokenizer"], "pq")
            self.assertFalse(d_pq["balanced"])
            self.assertEqual(d_pq["trie_constrained_invalid_rate"], 0.0)
            self.assertTrue(any("independent contiguous subspaces" in f for f in d_pq["findings"]))

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("- **Tokenizer:** `pq`", md_text)
            self.assertIn("Product Quantization", md_text)

            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertEqual(ET.fromstring(svg_text).tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn("tokenizer=pq", svg_text)
            self.assertIn("Product Quantization (PQ; independent subspaces)", svg_text)
            self.assertNotIn("Residual K-Means", svg_text)

            # Terminal output identifies pq
            c_term, out_term, err_term = _run_cli(["demo", "--seed", "42", "--tokenizer", "pq"])
            self.assertEqual(c_term, 0)
            self.assertEqual(err_term, "")
            self.assertIn("Tokenizer: pq", out_term)

            # check --tokenizer pq + --export-sids -> audits cleanly
            sids_path = Path(tmp) / "pq_sids.jsonl"
            c_chk, out_chk, err_chk = _run_cli(
                [
                    "check",
                    "--items",
                    "24",
                    "--dim",
                    "9",
                    "--clusters",
                    "4",
                    "--levels",
                    "3",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "50",
                    "--seed",
                    "7",
                    "--tokenizer",
                    "pq",
                    "--export-sids",
                    str(sids_path),
                    "--json",
                ]
            )
            self.assertEqual(c_chk, 0)
            self.assertEqual(err_chk, "")
            d_chk = json.loads(out_chk)
            self.assertEqual(d_chk["tokenizer"], "pq")
            self.assertTrue(sids_path.exists())

            c_aud, out_aud, err_aud = _run_cli(
                ["audit", str(sids_path), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(c_aud, 0, msg=err_aud)
            self.assertEqual(err_aud, "")
            d_aud = json.loads(out_aud)
            self.assertEqual(d_aud["n_items"], 24)
            self.assertEqual(d_aud["levels"], 3)
            self.assertEqual(d_aud["unique_base_codes"], d_chk["unique_base_codes"])
            self.assertAlmostEqual(d_aud["collision_rate"], d_chk["collision_rate"])

    def test_balanced_with_pq_rejected_before_io(self) -> None:
        cases = [
            ("demo", ["demo", "--tokenizer", "pq", "--balanced"]),
            (
                "check_nonexistent_input",
                [
                    "check",
                    "--input",
                    "/nonexistent/path/embeddings.npy",
                    "--tokenizer",
                    "pq",
                    "--balanced",
                ],
            ),
            (
                "clinc150_nonexistent_input",
                [
                    "clinc150",
                    "--offline",
                    "--input",
                    "/nonexistent/path/data_full.json",
                    "--tokenizer",
                    "pq",
                    "--balanced",
                ],
            ),
            (
                "banking77_nonexistent_input",
                [
                    "banking77",
                    "--offline",
                    "--input",
                    "/nonexistent/path/test.csv",
                    "--tokenizer",
                    "pq",
                    "--balanced",
                ],
            ),
        ]
        for label, argv in cases:
            with self.subTest(case=label):
                code, out, err = _run_cli(argv)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("--balanced is only supported with --tokenizer rkmeans", err)
                self.assertNotIn("not found", err.lower())
                self.assertNotIn("Traceback", err)

    def test_cli_check_and_encode_with_gzipped_embeddings(self) -> None:
        rows = [
            {"id": f"item-{i:02d}", "embedding": [float(i % 4), float(i // 4), float((i * 3) % 5), 0.5]}
            for i in range(16)
        ]
        jsonl_text = "\n".join(json.dumps(r) for r in rows) + "\n"
        tsv_positional = "\n".join(
            "\t".join(str(v) for v in r["embedding"]) for r in rows[:6]
        ) + "\n"
        ids_text = "\n".join(f"new-{i:02d}" for i in range(6)) + "\n"

        with tempfile.TemporaryDirectory() as tmp:
            p_plain = Path(tmp) / "emb.jsonl"
            p_gz = Path(tmp) / "emb.jsonl.gz"
            p_cb = Path(tmp) / "codebooks.json"
            p_plain.write_text(jsonl_text, encoding="utf-8")
            p_gz.write_bytes(gzip.compress(jsonl_text.encode("utf-8")))

            # check parity between plain .jsonl and .jsonl.gz + codebook export
            c1, out1, err1 = _run_cli(
                [
                    "check",
                    "--input",
                    str(p_plain),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "50",
                    "--seed",
                    "11",
                    "--json",
                ]
            )
            c2, out2, err2 = _run_cli(
                [
                    "check",
                    "--input",
                    str(p_gz),
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "50",
                    "--seed",
                    "11",
                    "--export-codebooks",
                    str(p_cb),
                    "--json",
                ]
            )
            self.assertEqual(c1, 0, msg=err1)
            self.assertEqual(c2, 0, msg=err2)
            d1 = json.loads(out1)
            d2 = json.loads(out2)
            self.assertEqual(d1["source"], "jsonl:emb.jsonl")
            self.assertEqual(d2["source"], "jsonl.gz:emb.jsonl.gz")
            self.assertEqual(d2["n_items"], d1["n_items"])
            self.assertEqual(d2["levels"], d1["levels"])
            self.assertEqual(d2["unique_base_codes"], d1["unique_base_codes"])
            self.assertAlmostEqual(d2["collision_rate"], d1["collision_rate"])
            self.assertAlmostEqual(d2["initial_mse"], d1["initial_mse"])
            self.assertTrue(p_cb.exists())

            # encode with positional .tsv.gz + --ids sidecar
            p_tsv_gz = Path(tmp) / "new.tsv.gz"
            p_ids = Path(tmp) / "new_ids.txt"
            p_out = Path(tmp) / "encoded.jsonl"
            p_tsv_gz.write_bytes(gzip.compress(tsv_positional.encode("utf-8")))
            p_ids.write_text(ids_text, encoding="utf-8")

            ce, oute, erre = _run_cli(
                [
                    "encode",
                    str(p_tsv_gz),
                    "--codebooks",
                    str(p_cb),
                    "--ids",
                    str(p_ids),
                    "--out",
                    str(p_out),
                    "--json",
                ]
            )
            self.assertEqual(ce, 0, msg=erre)
            self.assertEqual(erre, "")
            de = json.loads(oute)
            self.assertEqual(de["embeddings_source"], "tsv.gz:new.tsv.gz")
            self.assertEqual(de["n_items"], 6)
            self.assertEqual(de["levels"], 2)
            written = [json.loads(line) for line in p_out.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["id"] for r in written], [f"new-{i:02d}" for i in range(6)])

            # Unsupported .npy.gz and corrupt .json.gz fail cleanly with exit 1
            p_npy_gz = Path(tmp) / "bad.npy.gz"
            p_npy_gz.write_bytes(gzip.compress(b"dummy"))
            cb1, ob1, eb1 = _run_cli(["check", "--input", str(p_npy_gz)])
            self.assertEqual(cb1, 1)
            self.assertEqual(ob1, "")
            self.assertIn("Unsupported gzipped embeddings file extension", eb1)
            self.assertNotIn("Traceback", eb1)

            p_corrupt = Path(tmp) / "bad.json.gz"
            p_corrupt.write_bytes(b"corrupt-bytes")
            cb2, ob2, eb2 = _run_cli(["check", "--input", str(p_corrupt)])
            self.assertEqual(cb2, 1)
            self.assertEqual(ob2, "")
            self.assertIn("Invalid, corrupt, or truncated gzip embeddings file", eb2)
            self.assertNotIn("Traceback", eb2)


if __name__ == "__main__":
    unittest.main()
