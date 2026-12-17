"""Unit tests for portable prefix-trie JSON export, strict loading, and `sid-doctor trie` CLI."""

from __future__ import annotations

import copy
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor import (
    MAX_SID_ITEMS,
    MAX_TRIE_LEVELS,
    TRIE_FORMAT,
    TRIE_FORMAT_VERSION,
    PrefixTrie,
    export_trie_file,
    export_trie_json,
    load_trie,
    serialize_trie,
    trie_from_dict,
    trie_to_dict,
    validate_trie_output_path,
)
from sid_doctor.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SIDS = REPO_ROOT / "examples" / "sids_before.jsonl"


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestTrieExportRoundTrip(unittest.TestCase):
    def test_round_trip_contains_and_valid_next_tokens_for_all_prefixes(self) -> None:
        codes = [
            (0, 0, 1),
            (0, 0, 10),
            (0, 0, 2),
            (0, 12, 0),
            (2, 1, 9),
            (10, 0, 0),
            (10, 5, 100),
        ]
        orig = PrefixTrie(codes)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "trie.json"
            export_trie_json(orig, out_path, n_items=10)
            loaded = load_trie(out_path)

        self.assertEqual(loaded.size, orig.size)
        self.assertEqual(loaded.root.count, orig.size)

        # Verify contains() for all valid codes, proper prefixes, and unseen codes.
        code_set = set(codes)
        for code in code_set:
            self.assertTrue(loaded.contains(code))
            for prefix_len in range(len(code)):
                self.assertFalse(loaded.contains(code[:prefix_len]))
            self.assertFalse(loaded.contains((*code, 0)))

        for unseen in [(0, 0, 3), (1, 0, 0), (10, 5, 99), (99, 99, 99)]:
            self.assertFalse(loaded.contains(unseen))

        # Verify valid_next_tokens() for root, every valid prefix, and unseen prefixes.
        prefixes: set[tuple[int, ...]] = {()}
        for code in code_set:
            for length in range(1, len(code) + 1):
                prefixes.add(code[:length])
        for prefix in prefixes:
            self.assertEqual(
                loaded.valid_next_tokens(prefix),
                orig.valid_next_tokens(prefix),
            )
        for unseen_prefix in [(1,), (0, 99), (10, 5, 100, 0)]:
            self.assertEqual(loaded.valid_next_tokens(unseen_prefix), [])

        # Constrained sampling on the loaded trie remains 0% invalid.
        rng = random.Random(42)
        for _ in range(100):
            sample = loaded.sample_constrained(rng)
            self.assertTrue(orig.contains(sample))

    def test_numeric_token_key_ordering_in_json(self) -> None:
        trie = PrefixTrie([(10, 0), (2, 0), (0, 0), (1, 0)])
        raw = serialize_trie(trie)
        parsed = json.loads(raw)
        self.assertEqual(list(parsed["root"].keys()), ["0", "1", "2", "10"])

    def test_collisions_collapse_to_unique_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "sids_trie.json"
            report = export_trie_file(EXAMPLE_SIDS, out_path)
            loaded = load_trie(out_path)

        self.assertEqual(report.format, TRIE_FORMAT)
        self.assertEqual(report.version, TRIE_FORMAT_VERSION)
        self.assertEqual(report.n_items, 12)
        self.assertEqual(report.n_unique_codes, 9)
        self.assertEqual(report.collisions_collapsed, 3)
        self.assertEqual(report.levels, 3)
        self.assertEqual(report.n_nodes, 20)
        self.assertEqual(loaded.size, 9)

    def test_deterministic_bytes_regardless_of_input_row_order(self) -> None:
        rows = [
            {"id": "i1", "sid": [10, 2, 1]},
            {"id": "i2", "sid": [0, 1, 2]},
            {"id": "i3", "sid": [0, 1, 2]},
            {"id": "i4", "sid": [2, 10, 0]},
            {"id": "i5", "sid": [0, 0, 5]},
            {"id": "i6", "sid": [10, 2, 1]},
        ]
        rng = random.Random(999)
        shuffled = list(rows)
        rng.shuffle(shuffled)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in1 = tmp / "in1.jsonl"
            in2 = tmp / "in2.jsonl"
            out1 = tmp / "out1.json"
            out2 = tmp / "out2.json"

            in1.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            in2.write_text("\n".join(json.dumps(r) for r in shuffled) + "\n", encoding="utf-8")

            export_trie_file(in1, out1)
            export_trie_file(in2, out2)

            self.assertEqual(out1.read_bytes(), out2.read_bytes())


class TestTrieValidationAndErrors(unittest.TestCase):
    def _valid_artifact(self) -> dict:
        trie = PrefixTrie([(0, 1), (0, 2), (1, 0)])
        return trie_to_dict(trie, n_items=5)

    def test_empty_and_invalid_prefix_trie_export_rejected(self) -> None:
        with self.assertRaises(ValueError):
            trie_to_dict(PrefixTrie())

        # Ragged lengths
        ragged = PrefixTrie([(0, 1), (0, 1, 2)])
        with self.assertRaises(ValueError):
            trie_to_dict(ragged)

        ragged2 = PrefixTrie([(0, 1), (1, 2, 3)])
        with self.assertRaises(ValueError):
            trie_to_dict(ragged2)

        # Negative and boolean tokens
        neg = PrefixTrie([(-1, 0)])
        with self.assertRaises(ValueError):
            trie_to_dict(neg)

        bool_tok = PrefixTrie([(True, 0)])
        with self.assertRaises(ValueError):
            trie_to_dict(bool_tok)

        # Invalid n_items
        valid_trie = PrefixTrie([(0, 1), (0, 2)])
        with self.assertRaises(ValueError):
            trie_to_dict(valid_trie, n_items=1)
        with self.assertRaises(ValueError):
            trie_to_dict(valid_trie, n_items=True)
        with self.assertRaises(ValueError):
            trie_to_dict(valid_trie, n_items=MAX_SID_ITEMS + 1)

    def test_malformed_artifact_rejection_cases(self) -> None:
        base = self._valid_artifact()

        # Non-mapping root
        with self.assertRaises(ValueError):
            trie_from_dict([])  # type: ignore[arg-type]

        # Format / version errors
        for field_name, bad_val in [
            ("format", "other.format"),
            ("format", 123),
            ("version", 2),
            ("version", 0),
            ("version", True),
            ("version", "1"),
            ("version", 1.0),
            ("levels", 0),
            ("levels", -1),
            ("levels", True),
            ("levels", 2.0),
            ("levels", MAX_TRIE_LEVELS + 1),
            ("n_unique_codes", 0),
            ("n_unique_codes", -3),
            ("n_unique_codes", True),
            ("n_unique_codes", MAX_SID_ITEMS + 1),
            ("n_items", 2),  # < n_unique_codes (3)
            ("n_items", True),
            ("n_items", MAX_SID_ITEMS + 1),
            ("n_nodes", 0),
            ("n_nodes", 99),  # mismatch
            ("n_nodes", True),
            ("root", {}),
            ("root", []),
        ]:
            bad = copy.deepcopy(base)
            bad[field_name] = bad_val
            with self.subTest(field=field_name, value=bad_val):
                with self.assertRaises(ValueError):
                    trie_from_dict(bad)

        # Missing / extra top-level keys
        missing_key = copy.deepcopy(base)
        del missing_key["levels"]
        with self.assertRaises(ValueError):
            trie_from_dict(missing_key)

        extra_key = copy.deepcopy(base)
        extra_key["extra"] = 1
        with self.assertRaises(ValueError):
            trie_from_dict(extra_key)

        # Count mismatch (valid bounds but wrong leaf count / node count)
        wrong_unique = copy.deepcopy(base)
        wrong_unique["n_unique_codes"] = 2
        with self.assertRaises(ValueError):
            trie_from_dict(wrong_unique)

        wrong_nodes = copy.deepcopy(base)
        wrong_nodes["n_nodes"] = base["n_nodes"] - 1
        with self.assertRaises(ValueError):
            trie_from_dict(wrong_nodes)

        # Bad token keys (negative, non-int, leading zero, whitespace, non-string)
        for bad_key in ["-1", "1.5", "abc", "", " 1 ", "+1", "00", "01", 0, True]:
            bad = copy.deepcopy(base)
            bad["root"] = {bad_key: {"0": {}}}
            bad["n_unique_codes"] = 1
            bad["n_items"] = 1
            bad["n_nodes"] = 3
            with self.subTest(bad_key=bad_key):
                with self.assertRaises(ValueError):
                    trie_from_dict(bad)

        # Non-object child
        bad_child = copy.deepcopy(base)
        bad_child["root"]["0"] = [1, 2]
        with self.assertRaises(ValueError):
            trie_from_dict(bad_child)

        # Inconsistent depth: premature leaf
        shallow = copy.deepcopy(base)
        shallow["root"]["1"] = {}
        with self.assertRaises(ValueError):
            trie_from_dict(shallow)

        # Inconsistent depth: deeper than levels
        deep = copy.deepcopy(base)
        deep["root"]["1"]["0"] = {"0": {}}
        deep["n_nodes"] = base["n_nodes"] + 1
        with self.assertRaises(ValueError):
            trie_from_dict(deep)

    def test_load_trie_rejects_duplicate_keys_non_finite_empty_and_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Duplicate JSON key
            dup_path = tmp / "dup.json"
            dup_path.write_text(
                '{"format":"sid-doctor.trie","version":1,"levels":1,'
                '"n_items":1,"n_unique_codes":1,"n_nodes":2,'
                '"root":{"0":{},"0":{}}}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_trie(dup_path)

            # Non-finite JSON constant (NaN)
            nan_path = tmp / "nan.json"
            nan_path.write_text(
                '{"format":"sid-doctor.trie","version":1,"levels":NaN,'
                '"n_items":1,"n_unique_codes":1,"n_nodes":2,"root":{"0":{}}}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_trie(nan_path)

            # Empty file
            empty_path = tmp / "empty.json"
            empty_path.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trie(empty_path)

            # Invalid JSON syntax
            bad_json = tmp / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trie(bad_json)

            # Missing file
            with self.assertRaises(FileNotFoundError):
                load_trie(tmp / "missing.json")

            # Directory path
            with self.assertRaises(ValueError):
                load_trie(tmp)


class TestTrieCli(unittest.TestCase):
    def test_cli_summary_and_json_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "dir" / "sids_trie.json"

            # Terminal summary mode (also verifies parent directory creation)
            code, stdout, stderr = _run_cli(
                ["trie", str(EXAMPLE_SIDS), "--out", str(out_path)]
            )
            self.assertEqual(code, 0, msg=stderr)
            self.assertEqual(stderr, "")
            self.assertTrue(out_path.exists())
            self.assertIn("Portable Prefix-Trie Export", stdout)
            self.assertIn("Input items                 : 12", stdout)
            self.assertIn("Unique codes in trie        : 9", stdout)
            self.assertIn("Collisions collapsed        : 3", stdout)
            self.assertIn("Levels (uniform depth)      : 3", stdout)
            self.assertIn("Total trie nodes (w/ root)  : 20", stdout)
            self.assertIn("sid-doctor repair", stdout)

            # --json mode prints concise summary (not the whole trie)
            code_j, stdout_j, stderr_j = _run_cli(
                ["trie", str(EXAMPLE_SIDS), "--out", str(out_path), "--force", "--json"]
            )
            self.assertEqual(code_j, 0, msg=stderr_j)
            self.assertEqual(stderr_j, "")
            summary = json.loads(stdout_j)
            self.assertEqual(summary["format"], TRIE_FORMAT)
            self.assertEqual(summary["version"], TRIE_FORMAT_VERSION)
            self.assertEqual(summary["n_items"], 12)
            self.assertEqual(summary["n_unique_codes"], 9)
            self.assertEqual(summary["collisions_collapsed"], 3)
            self.assertEqual(summary["levels"], 3)
            self.assertEqual(summary["n_nodes"], 20)
            self.assertNotIn("root", summary)

            # Loaded artifact round-trips
            loaded = load_trie(out_path)
            self.assertEqual(loaded.size, 9)
            self.assertTrue(loaded.contains((0, 0, 1)))
            self.assertEqual(loaded.valid_next_tokens((0, 0)), [1, 2])

    def test_cli_refuses_overwrite_without_force_and_allows_with_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "existing.json"
            out_path.write_text('{"sentinel": true}\n', encoding="utf-8")

            code, stdout, stderr = _run_cli(
                ["trie", str(EXAMPLE_SIDS), "--out", str(out_path)]
            )
            self.assertEqual(code, 1)
            self.assertEqual(stdout, "")
            self.assertIn("--force", stderr)
            self.assertEqual(out_path.read_text(encoding="utf-8"), '{"sentinel": true}\n')

            code2, _, stderr2 = _run_cli(
                ["trie", str(EXAMPLE_SIDS), "--out", str(out_path), "--force"]
            )
            self.assertEqual(code2, 0, msg=stderr2)
            self.assertEqual(load_trie(out_path).size, 9)

    def test_cli_refuses_non_json_extension_before_reading_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_input = Path(tmpdir) / "does_not_exist.jsonl"
            for bad_out in ["trie.jsonl", "trie.txt", "trie_no_ext"]:
                out_path = Path(tmpdir) / bad_out
                with self.subTest(bad_out=bad_out):
                    code, stdout, stderr = _run_cli(
                        ["trie", str(missing_input), "--out", str(out_path)]
                    )
                    self.assertEqual(code, 1)
                    self.assertEqual(stdout, "")
                    self.assertIn(".json", stderr)

    def test_cli_refuses_overwriting_input_json_even_with_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "sids.json"
            in_path.write_text(
                json.dumps([{"id": "a", "sid": [0, 1]}, {"id": "b", "sid": [1, 0]}]),
                encoding="utf-8",
            )
            code, _, stderr = _run_cli(
                ["trie", str(in_path), "--out", str(in_path), "--force"]
            )
            self.assertEqual(code, 1)
            self.assertIn("input file", stderr)

    def test_cli_missing_out_is_argparse_exit_2(self) -> None:
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["trie", str(EXAMPLE_SIDS)])
        self.assertEqual(ctx.exception.code, 2)

    def test_cli_unique_input_reports_zero_collisions_collapsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "unique.csv"
            out_path = tmp / "unique_trie.json"
            in_path.write_text("id,l0,l1\na,0,1\nb,0,2\nc,1,0\n", encoding="utf-8")

            code, stdout, stderr = _run_cli(
                ["trie", str(in_path), "--out", str(out_path)]
            )
            self.assertEqual(code, 0, msg=stderr)
            self.assertIn("0 (all input codes unique)", stdout)

    def test_validate_trie_output_path_rejects_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir) / "dir.json"
            dir_path.mkdir()
            with self.assertRaises(ValueError):
                validate_trie_output_path(dir_path, force=True)

    def test_serialize_trie_matches_json_dumps_trie_to_dict_byte_for_byte(self) -> None:
        cases = [
            [(0,), (10,), (2,), (5000,)],
            [(0, 1), (0, 10), (0, 2), (4096, 5000)],
            [(0, 0, 1), (0, 0, 10), (0, 12, 0), (10, 5, 100), (4096, 0, 9999)],
            [(0, 1, 2, 3, 4), (0, 1, 2, 3, 10), (2, 0, 0, 0, 0)],
        ]
        for codes in cases:
            with self.subTest(levels=len(codes[0])):
                trie = PrefixTrie(codes)
                expected = (
                    json.dumps(trie_to_dict(trie, n_items=len(codes) + 2), indent=2, allow_nan=False)
                    + "\n"
                )
                actual = serialize_trie(trie, n_items=len(codes) + 2)
                self.assertEqual(actual, expected)

                # Round-trip through load_trie (including tokens >= 4096)
                with tempfile.TemporaryDirectory() as tmpdir:
                    p = Path(tmpdir) / "rt.json"
                    p.write_text(actual, encoding="utf-8")
                    loaded = load_trie(p)
                self.assertEqual(loaded.size, trie.size)
                self.assertEqual(serialize_trie(loaded, n_items=len(codes) + 2), expected)

    def test_prefix_trie_subclass_uses_overridden_insert(self) -> None:
        seen: list[tuple[int, ...]] = []

        class TrackingTrie(PrefixTrie):
            def insert(self, code: tuple[int, ...]) -> None:
                seen.append(code)
                super().insert(code)

        t = TrackingTrie([(0, 1), (2, 3)])
        self.assertEqual(seen, [(0, 1), (2, 3)])
        self.assertEqual(t.size, 2)
        self.assertEqual(serialize_trie(t), serialize_trie(PrefixTrie([(0, 1), (2, 3)])))

    def test_insert_anomalies_rejected_by_serialize_trie(self) -> None:
        trie_prefix = PrefixTrie([(0, 1), (0, 2)])
        trie_prefix.insert((0, 1, 2))
        with self.assertRaisesRegex(ValueError, "inconsistent code lengths"):
            serialize_trie(trie_prefix)

        trie_branch = PrefixTrie([(0, 1)])
        trie_branch.insert((1, 2, 3))
        with self.assertRaisesRegex(ValueError, "inconsistent code lengths"):
            serialize_trie(trie_branch)

        trie_neg = PrefixTrie([(0, 1)])
        trie_neg.insert((-1, 1))
        with self.assertRaisesRegex(ValueError, "Negative token"):
            serialize_trie(trie_neg)

        for bad_tok in (True, "0", 1.5):
            with self.subTest(bad_tok=bad_tok):
                trie_bad = PrefixTrie([(0, 1)])
                trie_bad.insert((bad_tok, 1))  # type: ignore[arg-type]
                with self.assertRaisesRegex(ValueError, "Non-integer token"):
                    serialize_trie(trie_bad)

    def test_empty_and_nonempty_generator_codes_in_serialize_trie(self) -> None:
        empty_trie = PrefixTrie(c for c in ())
        self.assertEqual(empty_trie.size, 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            serialize_trie(empty_trie)

        gen_trie = PrefixTrie(c for c in [(0, 1), (1, 0)])
        self.assertEqual(serialize_trie(gen_trie), serialize_trie(PrefixTrie([(0, 1), (1, 0)])))


if __name__ == "__main__":
    unittest.main()
