"""Offline unit tests for exact prefix lookup (Python API, formatters, and CLI)."""

from __future__ import annotations

import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor import (
    DEFAULT_LOOKUP_LIMIT,
    LOOKUP_HONESTY_CAVEAT,
    MAX_LOOKUP_LIMIT,
    LookupMatch,
    LookupReport,
    SidCatalog,
    load_sids,
    lookup_file,
    lookup_prefix,
    parse_prefix_arg,
    validate_lookup_limit,
    validate_prefix,
    validate_prefix_len,
)
from sid_doctor.cli import main
from sid_doctor.report import format_lookup_json, format_lookup_terminal

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SIDS = REPO_ROOT / "examples" / "sids_before.jsonl"


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


def _write_npy_int32_2d(path: Path, rows: list[list[int]]) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    header = (
        f"{{'descr': '<i4', 'fortran_order': False, "
        f"'shape': ({n_rows}, {n_cols}), }}"
    ).encode("latin1")
    preamble_len = 10
    pad_len = (64 - ((preamble_len + len(header) + 1) % 64)) % 64
    header_padded = header + (b" " * pad_len) + b"\n"
    with path.open("wb") as fh:
        fh.write(b"\x93NUMPY")
        fh.write(bytes([1, 0]))
        fh.write(struct.pack("<H", len(header_padded)))
        fh.write(header_padded)
        for row in rows:
            for val in row:
                fh.write(struct.pack("<i", val))


class TestLookupValidation(unittest.TestCase):
    def test_validate_lookup_limit(self) -> None:
        self.assertEqual(validate_lookup_limit(1), 1)
        self.assertEqual(validate_lookup_limit(DEFAULT_LOOKUP_LIMIT), 100)
        self.assertEqual(validate_lookup_limit(MAX_LOOKUP_LIMIT), 10_000)

        for bad in (0, -1, MAX_LOOKUP_LIMIT + 1, True, False, 1.5, "10", None):
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    validate_lookup_limit(bad)  # type: ignore[arg-type]

        for bad_max in (0, -5, True, False, 10.0):
            with self.subTest(max_limit=bad_max):
                with self.assertRaises(ValueError):
                    validate_lookup_limit(1, max_limit=bad_max)  # type: ignore[arg-type]

    def test_validate_prefix_len(self) -> None:
        self.assertEqual(validate_prefix_len(1), 1)
        self.assertEqual(validate_prefix_len(3, levels=3), 3)

        for bad in (0, -2, True, False, 2.0, "2", None):
            with self.subTest(prefix_len=bad):
                with self.assertRaises(ValueError):
                    validate_prefix_len(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            validate_prefix_len(4, levels=3)

        for bad_levels in (0, -1, True, False):
            with self.subTest(levels=bad_levels):
                with self.assertRaises(ValueError):
                    validate_prefix_len(1, levels=bad_levels)  # type: ignore[arg-type]

    def test_parse_prefix_arg(self) -> None:
        self.assertEqual(parse_prefix_arg("0"), (0,))
        self.assertEqual(parse_prefix_arg("0,1"), (0, 1))
        self.assertEqual(parse_prefix_arg(" 10 , 0 , 255 "), (10, 0, 255))

        for bad in ("", "   ", "0,", ",1", "0,,1", "-1", "0,-2", "+1", "0,1.5", "0,abc", "٠"):
            with self.subTest(raw=bad):
                with self.assertRaises(ValueError):
                    parse_prefix_arg(bad)

        with self.assertRaises(ValueError):
            parse_prefix_arg(123)  # type: ignore[arg-type]

    def test_validate_prefix(self) -> None:
        self.assertEqual(validate_prefix([0, 1]), (0, 1))
        self.assertEqual(validate_prefix((2, 0, 3), levels=3), (2, 0, 3))

        for bad in ("0,1", b"01", [], (), [True], [False], [0, -1], [0, 1.5], ["0"], 42):
            with self.subTest(prefix=bad):
                with self.assertRaises(ValueError):
                    validate_prefix(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            validate_prefix([0, 1, 2, 3], levels=3)

        with self.assertRaises(ValueError):
            validate_prefix([0], levels=True)  # type: ignore[arg-type]


class TestLookupPrefix(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_sids(EXAMPLE_SIDS)

    def test_prefix_mode_on_example_catalog(self) -> None:
        rep = lookup_prefix(self.catalog, prefix=[0, 0])
        self.assertIsInstance(rep, LookupReport)
        self.assertEqual(rep.source, "jsonl:sids_before.jsonl")
        self.assertEqual(rep.n_items, 12)
        self.assertEqual(rep.levels, 3)
        self.assertEqual(rep.mode, "prefix")
        self.assertEqual(rep.prefix, [0, 0])
        self.assertEqual(rep.prefix_len, 2)
        self.assertIsNone(rep.query_item_id)
        self.assertIsNone(rep.query_item_code)
        self.assertEqual(rep.total_matches, 3)
        self.assertEqual(rep.shown, 3)
        self.assertEqual(rep.omitted, 0)
        self.assertEqual(rep.limit, DEFAULT_LOOKUP_LIMIT)
        self.assertEqual(rep.unique_full_codes, 2)
        self.assertAlmostEqual(rep.catalog_share, 3 / 12)
        self.assertEqual(rep.item_id_sort_order, "lexicographical")
        self.assertEqual(
            rep.matches,
            [
                LookupMatch(item_id="item-01", code=[0, 0, 1]),
                LookupMatch(item_id="item-02", code=[0, 0, 1]),
                LookupMatch(item_id="item-03", code=[0, 0, 2]),
            ],
        )
        self.assertEqual(rep.honesty_caveat, LOOKUP_HONESTY_CAVEAT)
        self.assertIn("no semantic similarity", rep.honesty_caveat)
        self.assertIn("Product Quantization (PQ)", rep.honesty_caveat)
        self.assertIn("cannot determine which tokenizer", rep.honesty_caveat)

    def test_prefix_mode_depth_1_full_depth_and_zero_matches(self) -> None:
        rep1 = lookup_prefix(self.catalog, prefix=[0])
        self.assertEqual(rep1.total_matches, 6)
        self.assertEqual(rep1.unique_full_codes, 3)
        self.assertAlmostEqual(rep1.catalog_share, 0.5)

        rep_full = lookup_prefix(self.catalog, prefix=[0, 1, 0])
        self.assertEqual(rep_full.total_matches, 3)
        self.assertEqual(rep_full.unique_full_codes, 1)
        self.assertEqual([m.item_id for m in rep_full.matches], ["item-04", "item-05", "item-06"])

        rep_zero = lookup_prefix(self.catalog, prefix=[9, 9])
        self.assertEqual(rep_zero.total_matches, 0)
        self.assertEqual(rep_zero.shown, 0)
        self.assertEqual(rep_zero.omitted, 0)
        self.assertEqual(rep_zero.unique_full_codes, 0)
        self.assertEqual(rep_zero.catalog_share, 0.0)
        self.assertEqual(rep_zero.matches, [])

    def test_item_mode_default_and_explicit_prefix_len(self) -> None:
        rep = lookup_prefix(self.catalog, item_id="item-01")
        self.assertEqual(rep.mode, "item")
        self.assertEqual(rep.query_item_id, "item-01")
        self.assertEqual(rep.query_item_code, [0, 0, 1])
        self.assertEqual(rep.prefix, [0, 0])
        self.assertEqual(rep.prefix_len, 2)
        self.assertEqual(rep.total_matches, 3)
        self.assertEqual(rep.unique_full_codes, 2)

        rep_k1 = lookup_prefix(self.catalog, item_id="item-01", prefix_len=1)
        self.assertEqual(rep_k1.prefix, [0])
        self.assertEqual(rep_k1.prefix_len, 1)
        self.assertEqual(rep_k1.total_matches, 6)

        rep_k3 = lookup_prefix(self.catalog, item_id="item-01", prefix_len=3)
        self.assertEqual(rep_k3.prefix, [0, 0, 1])
        self.assertEqual(rep_k3.prefix_len, 3)
        self.assertEqual(rep_k3.total_matches, 2)
        self.assertEqual(rep_k3.unique_full_codes, 1)

    def test_single_level_catalog_default_prefix_len_is_one(self) -> None:
        cat = SidCatalog(
            item_ids=["b", "a", "c"],
            codes=[(5,), (5,), (7,)],
            source="mem:single",
        )
        rep = lookup_prefix(cat, item_id="b")
        self.assertEqual(rep.levels, 1)
        self.assertEqual(rep.prefix_len, 1)
        self.assertEqual(rep.prefix, [5])
        self.assertEqual(rep.total_matches, 2)
        self.assertEqual([m.item_id for m in rep.matches], ["a", "b"])

    def test_lexicographical_sort_and_limit_truncation(self) -> None:
        cat = SidCatalog(
            item_ids=["item-2", "item-10", "item-1", "item-20"],
            codes=[(1, 2), (1, 3), (1, 2), (1, 4)],
            source="mem:sort",
        )
        rep = lookup_prefix(cat, prefix=[1], limit=2)
        self.assertEqual(rep.total_matches, 4)
        self.assertEqual(rep.shown, 2)
        self.assertEqual(rep.omitted, 2)
        self.assertEqual(rep.limit, 2)
        self.assertEqual(rep.unique_full_codes, 3)
        self.assertAlmostEqual(rep.catalog_share, 1.0)
        self.assertEqual([m.item_id for m in rep.matches], ["item-1", "item-10"])
        self.assertEqual([m.code for m in rep.matches], [[1, 2], [1, 3]])

    def test_strict_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            lookup_prefix("not-a-catalog", prefix=[0])  # type: ignore[arg-type]

        empty = SidCatalog(item_ids=[], codes=[], source="mem:empty")
        with self.assertRaises(ValueError):
            lookup_prefix(empty, prefix=[0])

        mismatched = SidCatalog(item_ids=["a"], codes=[(0,), (1,)], source="mem:bad")
        with self.assertRaises(ValueError):
            lookup_prefix(mismatched, prefix=[0])

        jagged = SidCatalog(item_ids=["a", "b"], codes=[(0, 1), (0,)], source="mem:jagged")
        with self.assertRaises(ValueError):
            lookup_prefix(jagged, prefix=[0])

        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog)
        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog, prefix=[0], item_id="item-01")
        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog, prefix=[0], prefix_len=1)
        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog, item_id="missing-item")
        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog, item_id="   ")
        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog, item_id="item-01", prefix_len=4)
        with self.assertRaises(ValueError):
            lookup_prefix(self.catalog, prefix=[0, 0, 1, 2])

        for bad_rt in (True, False, -0.1, math.nan, math.inf, "0.5"):
            with self.subTest(runtime_ms=bad_rt):
                with self.assertRaises(ValueError):
                    lookup_prefix(self.catalog, prefix=[0], runtime_ms=bad_rt)  # type: ignore[arg-type]


class TestLookupFileAndCli(unittest.TestCase):
    def test_pre_io_validation_in_lookup_file_and_cli(self) -> None:
        missing = "/nonexistent/path/does_not_exist_lookup.jsonl"

        with self.assertRaisesRegex(ValueError, "limit"):
            lookup_file(missing, prefix=[0], limit=0)
        with self.assertRaisesRegex(ValueError, "limit"):
            lookup_file(missing, prefix=[0], limit=MAX_LOOKUP_LIMIT + 1)
        with self.assertRaisesRegex(ValueError, "prefix_len"):
            lookup_file(missing, prefix=[0], prefix_len=1)
        with self.assertRaisesRegex(ValueError, "Negative"):
            lookup_file(missing, prefix=[0, -1])
        with self.assertRaisesRegex(ValueError, "item_id"):
            lookup_file(missing, item_id="   ")
        with self.assertRaisesRegex(ValueError, "prefix_len"):
            lookup_file(missing, item_id="item-01", prefix_len=0)

        cli_cases = [
            (["lookup", missing, "--prefix", "0", "--limit", "0"], "limit"),
            (["lookup", missing, "--prefix", "0", "--limit", "10001"], "limit"),
            (["lookup", missing, "--prefix", "0,abc"], "Invalid token"),
            (["lookup", missing, "--prefix", "0,-1"], "Negative token"),
            (["lookup", missing, "--prefix", ""], "non-empty"),
            (["lookup", missing, "--prefix", "0", "--prefix-len", "1"], "--prefix-len"),
            (["lookup", missing, "--item", "item-01", "--prefix-len", "0"], "prefix_len"),
            (["lookup", missing, "--item", "   "], "item_id"),
        ]
        for argv, expected_substr in cli_cases:
            with self.subTest(argv=argv):
                code, out, err = _run_cli(argv)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn(expected_substr, err)
                self.assertNotIn("not found", err.lower())

    def test_cli_prefix_and_item_terminal_and_json(self) -> None:
        code, out, err = _run_cli(
            ["lookup", str(EXAMPLE_SIDS), "--prefix", "0,0", "--limit", "2"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Semantic ID Prefix Lookup", out)
        self.assertIn("3 / 12 (25.00% of catalog)", out)
        self.assertIn("2 shown, 1 omitted", out)
        self.assertIn("item-01", out)
        self.assertIn("item-02", out)
        self.assertNotIn("item-03", out)
        self.assertIn("1 more matching item(s) omitted", out)
        self.assertIn("Product Quantization (PQ)", out)

        code_z, out_z, err_z = _run_cli(
            ["lookup", str(EXAMPLE_SIDS), "--prefix", "9,9"]
        )
        self.assertEqual(code_z, 0)
        self.assertEqual(err_z, "")
        self.assertIn("(no items match this prefix)", out_z)

        code_j, out_j, err_j = _run_cli(
            ["lookup", str(EXAMPLE_SIDS), "--item", "item-04", "--json"]
        )
        self.assertEqual(code_j, 0)
        self.assertEqual(err_j, "")
        payload = json.loads(out_j)
        self.assertEqual(payload["source"], "jsonl:sids_before.jsonl")
        self.assertEqual(payload["n_items"], 12)
        self.assertEqual(payload["levels"], 3)
        self.assertEqual(payload["mode"], "item")
        self.assertEqual(payload["prefix"], [0, 1])
        self.assertEqual(payload["prefix_len"], 2)
        self.assertEqual(payload["query_item_id"], "item-04")
        self.assertEqual(payload["query_item_code"], [0, 1, 0])
        self.assertEqual(payload["total_matches"], 3)
        self.assertEqual(payload["shown"], 3)
        self.assertEqual(payload["omitted"], 0)
        self.assertEqual(payload["unique_full_codes"], 1)
        self.assertAlmostEqual(payload["catalog_share"], 0.25)
        self.assertEqual(
            [m["item_id"] for m in payload["matches"]],
            ["item-04", "item-05", "item-06"],
        )

    def test_ids_sidecar_with_npy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npy_path = tmp_dir / "codes.npy"
            ids_path = tmp_dir / "ids.txt"
            _write_npy_int32_2d(npy_path, [[0, 1, 2], [0, 1, 5], [2, 0, 0]])
            ids_path.write_text("sku-b\nsku-a\nsku-c\n", encoding="utf-8")

            code, out, err = _run_cli(
                [
                    "lookup",
                    str(npy_path),
                    "--ids",
                    str(ids_path),
                    "--item",
                    "sku-b",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            payload = json.loads(out)
            self.assertEqual(payload["query_item_id"], "sku-b")
            self.assertEqual(payload["query_item_code"], [0, 1, 2])
            self.assertEqual(payload["prefix"], [0, 1])
            self.assertEqual([m["item_id"] for m in payload["matches"]], ["sku-a", "sku-b"])

            # Explicit IDs in JSONL + --ids must be rejected cleanly with exit 1
            code_bad, _, err_bad = _run_cli(
                [
                    "lookup",
                    str(EXAMPLE_SIDS),
                    "--ids",
                    str(ids_path),
                    "--prefix",
                    "0,0",
                ]
            )
            self.assertEqual(code_bad, 1)
            self.assertIn("error:", err_bad)

    def test_cli_mutual_exclusivity_and_terminal_json_only(self) -> None:
        for argv in (
            ["lookup", str(EXAMPLE_SIDS)],
            ["lookup", str(EXAMPLE_SIDS), "--prefix", "0,0", "--item", "item-01"],
            ["lookup", str(EXAMPLE_SIDS), "--prefix", "0,0", "--report", "-"],
            ["lookup", str(EXAMPLE_SIDS), "--prefix", "0,0", "--svg", "out.svg"],
        ):
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        main(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_formatters_direct(self) -> None:
        rep = lookup_file(EXAMPLE_SIDS, item_id="item-01", prefix_len=2)
        term = format_lookup_terminal(rep)
        self.assertIn("Query item", term)
        self.assertIn("item-01  code=[0, 0, 1]", term)
        parsed = json.loads(format_lookup_json(rep))
        self.assertEqual(parsed["query_item_id"], "item-01")
        self.assertEqual(parsed["total_matches"], 3)


if __name__ == "__main__":
    unittest.main()
