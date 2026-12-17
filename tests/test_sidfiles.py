"""Unit tests for pre-computed SID file parsing (sidfiles.py)."""

from __future__ import annotations

import gzip
import json
import struct
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

from sid_doctor import sidfiles
from sid_doctor.audit import audit_sids
from sid_doctor.sidfiles import (
    SidCatalog,
    apply_sid_item_ids,
    export_sids_jsonl,
    load_sids,
    parse_code,
    validate_export_sids_path,
    write_sids_jsonl,
)


def _make_npy_bytes(
    *,
    descr: object,
    shape: tuple[int, ...],
    payload: bytes,
    version: tuple[int, int] = (1, 0),
    fortran_order: bool = False,
) -> bytes:
    """Build a valid .npy byte stream using only the Python standard library."""
    header_dict = (
        f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, 'shape': {shape!r}, }}"
    )
    encoding = "utf-8" if version[0] >= 3 else "latin-1"
    header_bytes = header_dict.encode(encoding)
    prefix_len = 10 if version == (1, 0) else 12
    pad_len = (64 - ((prefix_len + len(header_bytes) + 1) % 64)) % 64
    header_padded = header_bytes + (b" " * pad_len) + b"\n"

    magic = b"\x93NUMPY" + bytes(version)
    if version == (1, 0):
        len_bytes = struct.pack("<H", len(header_padded))
    else:
        len_bytes = struct.pack("<I", len(header_padded))
    return magic + len_bytes + header_padded + payload


class TestParseCode(unittest.TestCase):
    def test_list_of_ints_and_digit_strings(self) -> None:
        self.assertEqual(parse_code([0, 12, 3], context="test"), (0, 12, 3))
        self.assertEqual(parse_code(["0", "12", " 3 "], context="test"), (0, 12, 3))
        self.assertEqual(parse_code([7], context="test"), (7,))

    def test_delimited_strings(self) -> None:
        self.assertEqual(parse_code("1-2-3", context="test"), (1, 2, 3))
        self.assertEqual(parse_code("1_2_3", context="test"), (1, 2, 3))
        self.assertEqual(parse_code("1/2/3", context="test"), (1, 2, 3))
        self.assertEqual(parse_code("1:2:3", context="test"), (1, 2, 3))
        self.assertEqual(parse_code("1 2 3", context="test"), (1, 2, 3))
        self.assertEqual(parse_code("1\t2  3", context="test"), (1, 2, 3))
        self.assertEqual(parse_code("42", context="test"), (42,))

    def test_rejects_booleans_negatives_and_non_ints(self) -> None:
        bad_inputs = [
            [],
            "",
            "   ",
            [True, 1],
            [0, False],
            [-1, 2],
            [1, 2.5],
            ["1", "abc"],
            ["1", "-2"],
            ["1", "2.5"],
            "-1-2",
            "1--2",
            "1 -2 3",
            "1:-2:3",
            "1-2_3",
            "1/a/3",
            123,
            None,
        ]
        for raw in bad_inputs:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_code(raw, context="test")


class TestLoadSidsFormats(unittest.TestCase):
    def _write(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_json_list_of_objects_all_key_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(
                tmp,
                "objs.json",
                json.dumps(
                    [
                        {"id": "a", "sid": [0, 1]},
                        {"item_id": "b", "semantic_id": "2-3"},
                        {"id": 100, "code": "4:5"},
                        {"item_id": "d", "codes": ["6", "7"]},
                    ]
                ),
            )
            cat = load_sids(p)
            self.assertEqual(cat.item_ids, ["a", "b", "100", "d"])
            self.assertEqual(cat.codes, [(0, 1), (2, 3), (4, 5), (6, 7)])
            self.assertEqual(cat.levels, 2)
            self.assertEqual(cat.source, "json:objs.json")

    def test_json_object_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(
                tmp,
                "map.json",
                json.dumps({"x": [1, 2, 3], "y": "4/5/6"}),
            )
            cat = load_sids(p)
            self.assertEqual(cat.item_ids, ["x", "y"])
            self.assertEqual(cat.codes, [(1, 2, 3), (4, 5, 6)])

    def test_json_list_of_codes_assigns_string_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(
                tmp,
                "list.json",
                json.dumps([[0, 1], "2_3", ["4", "5"]]),
            )
            cat = load_sids(p)
            self.assertEqual(cat.item_ids, ["0", "1", "2"])
            self.assertEqual(cat.codes, [(0, 1), (2, 3), (4, 5)])

    def test_jsonl_and_ndjson_skip_blank_lines(self) -> None:
        content = (
            '\n{"id": "i1", "sid": [0, 1, 2]}\n'
            '   \n'
            '{"item_id": "i2", "code": "3 4 5"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            for ext in (".jsonl", ".ndjson"):
                with self.subTest(ext=ext):
                    p = self._write(tmp, f"sids{ext}", content)
                    cat = load_sids(p)
                    self.assertEqual(cat.item_ids, ["i1", "i2"])
                    self.assertEqual(cat.codes, [(0, 1, 2), (3, 4, 5)])
                    self.assertEqual(cat.source, f"jsonl:sids{ext}")

    def test_csv_single_code_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for id_col, code_col in (
                ("id", "sid"),
                ("item_id", "semantic_id"),
                ("ID", "code"),
                ("id", "codes"),
            ):
                with self.subTest(id_col=id_col, code_col=code_col):
                    p = self._write(
                        tmp,
                        f"{id_col}_{code_col}.csv",
                        f"{id_col},{code_col}\nitem-1,1-2-3\nitem-2,4-5-6\n",
                    )
                    cat = load_sids(p)
                    self.assertEqual(cat.item_ids, ["item-1", "item-2"])
                    self.assertEqual(cat.codes, [(1, 2, 3), (4, 5, 6)])

    def test_csv_per_level_integer_columns_in_file_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(
                tmp,
                "levels.csv",
                "c0,item_id,c1,c2\n1,a,2,3\n4,b,5,6\n",
            )
            cat = load_sids(p)
            self.assertEqual(cat.item_ids, ["a", "b"])
            self.assertEqual(cat.codes, [(1, 2, 3), (4, 5, 6)])
            self.assertEqual(cat.source, "csv:levels.csv")


class TestLoadSidsErrors(unittest.TestCase):
    def _write(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_missing_file_and_unknown_extension(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_sids("/nonexistent/does_not_exist.json")

        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, "sids.txt", "a,1-2\n")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p)
            self.assertIn(".txt", str(ctx.exception))

    def test_empty_files(self) -> None:
        cases = [
            ("empty.json", ""),
            ("empty_list.json", "[]"),
            ("empty_obj.json", "{}"),
            ("empty.jsonl", "\n   \n"),
            ("empty.csv", ""),
            ("header_only.csv", "id,sid\n"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in cases:
                with self.subTest(name=name):
                    p = self._write(tmp, name, body)
                    with self.assertRaises(ValueError):
                        load_sids(p)

    def test_duplicate_ids_and_empty_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_dup_json = self._write(
                tmp,
                "dup.json",
                json.dumps([{"id": "x", "sid": [0, 1]}, {"id": "x", "sid": [1, 2]}]),
            )
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_dup_json)
            self.assertIn("Duplicate item ID", str(ctx.exception))

            p_dup_csv = self._write(tmp, "dup.csv", "id,l0,l1\na,0,1\na,1,2\n")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_dup_csv)
            self.assertIn("Duplicate item ID", str(ctx.exception))

            p_empty_id = self._write(
                tmp,
                "empty_id.jsonl",
                '{"id": "  ", "sid": [0, 1]}\n',
            )
            with self.assertRaises(ValueError):
                load_sids(p_empty_id)

    def test_ragged_codes_and_bad_csv_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_ragged = self._write(
                tmp,
                "ragged.jsonl",
                '{"id": "a", "sid": [0, 1]}\n{"id": "b", "sid": [0, 1, 2]}\n',
            )
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_ragged)
            self.assertIn("Ragged", str(ctx.exception))
            self.assertIn("line 2", str(ctx.exception))

            p_ragged_csv = self._write(tmp, "ragged.csv", "id,l0,l1\na,0,1\nb,0\n")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_ragged_csv)
            self.assertIn("row 3", str(ctx.exception))

            p_no_id_header = self._write(tmp, "noid.csv", "c0,c1\n0,1\n")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_no_id_header)
            self.assertIn("header", str(ctx.exception).lower())

    def test_max_sid_items_safety_cap_is_separate_from_embedding_cap(self) -> None:
        import sid_doctor
        from sid_doctor import data

        self.assertEqual(sidfiles.MAX_SID_ITEMS, 2_000_000)
        self.assertEqual(sid_doctor.MAX_SID_ITEMS, 2_000_000)
        self.assertEqual(data.MAX_ITEMS, 50_000)

        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(
                tmp,
                "four.json",
                json.dumps([[0], [1], [2], [3]]),
            )
            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p)
                self.assertIn("MAX_SID_ITEMS=3", str(ctx.exception))

    def test_sid_file_larger_than_embedding_cap_is_allowed(self) -> None:
        from sid_doctor import data

        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(
                tmp,
                "five.json",
                json.dumps([[0, 1], [0, 2], [1, 0], [1, 1], [2, 0]]),
            )
            with mock.patch.object(data, "MAX_ITEMS", 2):
                cat = load_sids(p)
            self.assertEqual(cat.n_items, 5)


class TestExportSidsJsonl(unittest.TestCase):
    def test_allows_jsonl_and_ndjson_case_insensitive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("out.jsonl", "out.ndjson", "out.JSONL", "out.NDJSON"):
                with self.subTest(name=name):
                    target = Path(tmp) / name
                    written = export_sids_jsonl(["a", "b"], [(0, 1), (2, 3)], target)
                    self.assertEqual(written, target)
                    cat = load_sids(target)
                    self.assertEqual(cat.item_ids, ["a", "b"])
                    self.assertEqual(cat.codes, [(0, 1), (2, 3)])

    def test_rejects_misleading_and_missing_extensions(self) -> None:
        bad_names = (
            "sids.json",
            "sids.csv",
            "sids.tsv",
            "sids.txt",
            "sids",
            ".jsonl",
            "sids.jsonl.json",
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name in bad_names:
                with self.subTest(name=name):
                    target = Path(tmp) / "nested" / name
                    with self.assertRaises(ValueError) as ctx:
                        validate_export_sids_path(target)
                    self.assertIn(".jsonl", str(ctx.exception))
                    self.assertIn(".ndjson", str(ctx.exception))

                    with self.assertRaises(ValueError):
                        export_sids_jsonl(["a"], [(0, 1)], target)
                    self.assertFalse(target.exists())
                    self.assertFalse(target.parent.exists())


class TestLoadSidsNpy(unittest.TestCase):
    def test_valid_integer_dtypes_and_endianness(self) -> None:
        codes = [(0, 1, 2), (3, 4, 5), (0, 1, 2)]
        flat = [tok for row in codes for tok in row]
        cases: list[tuple[str, str, tuple[int, int]]] = [
            ("<i8", "<9q", (1, 0)),
            ("<i4", "<9i", (1, 0)),
            ("<i2", "<9h", (1, 0)),
            ("|i1", "<9b", (1, 0)),
            ("|u1", "<9B", (1, 0)),
            ("<u2", "<9H", (2, 0)),
            ("<u4", "<9I", (2, 0)),
            ("<u8", "<9Q", (3, 0)),
            (">i4", ">9i", (2, 0)),
            (">i8", ">9q", (3, 0)),
            (">u2", ">9H", (1, 0)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for descr, pack_fmt, version in cases:
                with self.subTest(descr=descr, version=version):
                    p = Path(tmp) / f"codes_{descr.strip('<>|')}.npy"
                    p.write_bytes(
                        _make_npy_bytes(
                            descr=descr,
                            shape=(3, 3),
                            payload=struct.pack(pack_fmt, *flat),
                            version=version,
                        )
                    )
                    cat = load_sids(p)
                    self.assertEqual(cat.item_ids, ["0", "1", "2"])
                    self.assertEqual(cat.codes, codes)
                    self.assertEqual(cat.levels, 3)
                    self.assertEqual(cat.source, f"npy:{p.name}")

    def test_audit_equivalence_with_jsonl(self) -> None:
        codes = [
            (0, 1, 2),
            (0, 1, 2),
            (0, 1, 3),
            (1, 0, 0),
            (1, 0, 0),
            (1, 0, 0),
            (2, 3, 1),
        ]
        flat = [tok for row in codes for tok in row]
        with tempfile.TemporaryDirectory() as tmp:
            p_npy = Path(tmp) / "sids.npy"
            p_npy.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(len(codes), 3),
                    payload=struct.pack(f"<{len(flat)}i", *flat),
                )
            )
            p_jsonl = Path(tmp) / "sids.jsonl"
            p_jsonl.write_text(
                "\n".join(
                    json.dumps({"id": str(i), "sid": list(code)})
                    for i, code in enumerate(codes)
                )
                + "\n",
                encoding="utf-8",
            )
            rep_npy = audit_sids(load_sids(p_npy), codebook_sizes=[4, 4, 4])
            rep_jsonl = audit_sids(load_sids(p_jsonl), codebook_sizes=[4, 4, 4])

            self.assertEqual(rep_npy.n_items, rep_jsonl.n_items)
            self.assertEqual(rep_npy.levels, rep_jsonl.levels)
            self.assertEqual(rep_npy.unique_base_codes, rep_jsonl.unique_base_codes)
            self.assertEqual(rep_npy.collision_rate, rep_jsonl.collision_rate)
            self.assertEqual(rep_npy.colliding_item_rate, rep_jsonl.colliding_item_rate)
            self.assertEqual(rep_npy.max_bucket_size, rep_jsonl.max_bucket_size)
            self.assertEqual(rep_npy.bucket_size_histogram, rep_jsonl.bucket_size_histogram)
            self.assertEqual(rep_npy.per_level, rep_jsonl.per_level)
            self.assertEqual(rep_npy.per_prefix, rep_jsonl.per_prefix)
            self.assertEqual(rep_npy.catalog_coverage, rep_jsonl.catalog_coverage)
            self.assertEqual(
                rep_npy.exact_uniform_unconstrained_invalid_rate,
                rep_jsonl.exact_uniform_unconstrained_invalid_rate,
            )

    def test_rejects_invalid_npy_sids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases: list[tuple[str, bytes, str]] = [
                (
                    "negative_i4.npy",
                    _make_npy_bytes(
                        descr="<i4",
                        shape=(2, 2),
                        payload=struct.pack("<4i", 0, 1, 2, -1),
                    ),
                    "Negative token -1",
                ),
                (
                    "negative_be_i8.npy",
                    _make_npy_bytes(
                        descr=">i8",
                        shape=(1, 2),
                        payload=struct.pack(">2q", -5, 0),
                    ),
                    "Negative token -5",
                ),
                (
                    "float32.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(2, 2),
                        payload=struct.pack("<4f", 0.0, 1.0, 2.0, 3.0),
                    ),
                    "Floating-point",
                ),
                (
                    "float64.npy",
                    _make_npy_bytes(
                        descr="<f8",
                        shape=(1, 2),
                        payload=struct.pack("<2d", 0.0, 1.0),
                    ),
                    "Floating-point",
                ),
                (
                    "float16.npy",
                    _make_npy_bytes(
                        descr="<f2",
                        shape=(1, 2),
                        payload=struct.pack("<2e", 0.0, 1.0),
                    ),
                    "Floating-point",
                ),
                (
                    "bool.npy",
                    _make_npy_bytes(
                        descr="|b1",
                        shape=(2, 2),
                        payload=b"\x00\x01\x01\x00",
                    ),
                    "Boolean",
                ),
                (
                    "object.npy",
                    _make_npy_bytes(descr="|O", shape=(2, 2), payload=b"\x00" * 16),
                    "Object/pickle",
                ),
                (
                    "complex.npy",
                    _make_npy_bytes(descr="<c8", shape=(1, 2), payload=b"\x00" * 16),
                    "Complex",
                ),
                (
                    "string.npy",
                    _make_npy_bytes(descr="<U2", shape=(1, 2), payload=b"\x00" * 16),
                    "Non-numeric",
                ),
                (
                    "structured.npy",
                    _make_npy_bytes(
                        descr=[("a", "<i4"), ("b", "<i4")],
                        shape=(1, 2),
                        payload=b"\x00" * 16,
                    ),
                    "Structured",
                ),
                (
                    "fortran.npy",
                    _make_npy_bytes(
                        descr="<i4",
                        shape=(2, 2),
                        payload=struct.pack("<4i", 0, 1, 2, 3),
                        fortran_order=True,
                    ),
                    "Fortran-order",
                ),
                (
                    "one_d.npy",
                    _make_npy_bytes(
                        descr="<i4",
                        shape=(4,),
                        payload=struct.pack("<4i", 0, 1, 2, 3),
                    ),
                    "2-D",
                ),
                (
                    "three_d.npy",
                    _make_npy_bytes(
                        descr="<i4",
                        shape=(1, 2, 2),
                        payload=struct.pack("<4i", 0, 1, 2, 3),
                    ),
                    "2-D",
                ),
                (
                    "empty_rows.npy",
                    _make_npy_bytes(descr="<i4", shape=(0, 3), payload=b""),
                    "at least one item",
                ),
                (
                    "zero_levels.npy",
                    _make_npy_bytes(descr="<i4", shape=(2, 0), payload=b""),
                    "levels >= 1",
                ),
                (
                    "truncated.npy",
                    _make_npy_bytes(
                        descr="<i4",
                        shape=(2, 2),
                        payload=struct.pack("<3i", 0, 1, 2),
                    ),
                    "Truncated",
                ),
                (
                    "trailing.npy",
                    _make_npy_bytes(
                        descr="<i4",
                        shape=(2, 2),
                        payload=struct.pack("<4i", 0, 1, 2, 3) + b"\x00",
                    ),
                    "Trailing",
                ),
            ]
            for name, raw, expected_substr in cases:
                with self.subTest(case=name):
                    p = Path(tmp) / name
                    p.write_bytes(raw)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    self.assertIn(expected_substr, str(ctx.exception))

    def test_npy_uses_max_sid_items_and_not_embedding_cap(self) -> None:
        from sid_doctor import data

        with tempfile.TemporaryDirectory() as tmp:
            # 5 rows exceeds patched data.MAX_ITEMS=2, so it must still load.
            p = Path(tmp) / "five.npy"
            p.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(5, 2),
                    payload=struct.pack("<10i", 0, 1, 0, 2, 1, 0, 1, 1, 2, 0),
                )
            )
            with mock.patch.object(data, "MAX_ITEMS", 2):
                cat = load_sids(p)
            self.assertEqual(cat.n_items, 5)
            self.assertEqual(cat.item_ids, ["0", "1", "2", "3", "4"])

            # Exceeding patched MAX_SID_ITEMS=3 must be rejected before reading payload.
            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p)
                self.assertIn("MAX_SID_ITEMS=3", str(ctx.exception))


class TestSidItemIdSidecar(unittest.TestCase):
    def test_has_explicit_ids_by_format_and_backward_compat_default(self) -> None:
        direct = SidCatalog(item_ids=["a"], codes=[(0, 1)], source="test:direct")
        self.assertFalse(direct.has_explicit_ids)

        with tempfile.TemporaryDirectory() as tmp:
            p_npy = Path(tmp) / "codes.npy"
            p_npy.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(2, 2),
                    payload=struct.pack("<4i", 0, 1, 2, 3),
                )
            )
            p_list = Path(tmp) / "list.json"
            p_list.write_text(json.dumps([[0, 1], [2, 3]]), encoding="utf-8")
            p_objs = Path(tmp) / "objs.json"
            p_objs.write_text(
                json.dumps([{"id": "a", "sid": [0, 1]}, {"id": "b", "sid": [2, 3]}]),
                encoding="utf-8",
            )
            p_map = Path(tmp) / "map.json"
            p_map.write_text(json.dumps({"a": [0, 1], "b": [2, 3]}), encoding="utf-8")
            p_jsonl = Path(tmp) / "items.jsonl"
            p_jsonl.write_text(
                '{"id": "a", "sid": [0, 1]}\n{"id": "b", "sid": [2, 3]}\n',
                encoding="utf-8",
            )
            p_csv = Path(tmp) / "items.csv"
            p_csv.write_text("id,l0,l1\na,0,1\nb,2,3\n", encoding="utf-8")

            self.assertFalse(load_sids(p_npy).has_explicit_ids)
            self.assertFalse(load_sids(p_list).has_explicit_ids)
            self.assertTrue(load_sids(p_objs).has_explicit_ids)
            self.assertTrue(load_sids(p_map).has_explicit_ids)
            self.assertTrue(load_sids(p_jsonl).has_explicit_ids)
            self.assertTrue(load_sids(p_csv).has_explicit_ids)

    def test_positional_npy_and_json_list_with_sidecar(self) -> None:
        import sid_doctor

        self.assertIs(sid_doctor.apply_sid_item_ids, apply_sid_item_ids)

        with tempfile.TemporaryDirectory() as tmp:
            p_npy = Path(tmp) / "codes.npy"
            p_npy.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(3, 2),
                    payload=struct.pack("<6i", 0, 1, 2, 3, 0, 1),
                )
            )
            p_txt = Path(tmp) / "ids.txt"
            p_txt.write_text("sku-a\nsku-b\nsku-c\n", encoding="utf-8")
            p_json_ids = Path(tmp) / "ids.json"
            p_json_ids.write_text(
                json.dumps(["sku-a", "sku-b", "sku-c"]), encoding="utf-8"
            )

            cat_txt = load_sids(p_npy, ids_path=p_txt)
            self.assertEqual(cat_txt.item_ids, ["sku-a", "sku-b", "sku-c"])
            self.assertEqual(cat_txt.codes, [(0, 1), (2, 3), (0, 1)])
            self.assertTrue(cat_txt.has_explicit_ids)
            self.assertEqual(cat_txt.source, "npy:codes.npy")

            cat_json = load_sids(p_npy, ids_path=p_json_ids)
            self.assertEqual(cat_json.item_ids, ["sku-a", "sku-b", "sku-c"])
            self.assertTrue(cat_json.has_explicit_ids)

            cat_applied = apply_sid_item_ids(load_sids(p_npy), ["sku-a", "sku-b", "sku-c"])
            self.assertEqual(cat_applied, cat_txt)

            # JSON list-of-codes + sidecar
            p_list = Path(tmp) / "codes.json"
            p_list.write_text(json.dumps([[0, 1], "2-3", ["4", "5"]]), encoding="utf-8")
            cat_list = load_sids(p_list, ids_path=p_txt)
            self.assertEqual(cat_list.item_ids, ["sku-a", "sku-b", "sku-c"])
            self.assertEqual(cat_list.codes, [(0, 1), (2, 3), (4, 5)])
            self.assertTrue(cat_list.has_explicit_ids)

    def test_explicit_id_files_and_already_labeled_catalog_reject_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_ids = Path(tmp) / "ids.txt"
            p_ids.write_text("x\ny\n", encoding="utf-8")

            p_objs = Path(tmp) / "objs.json"
            p_objs.write_text(
                json.dumps([{"id": "a", "sid": [0, 1]}, {"id": "b", "sid": [2, 3]}]),
                encoding="utf-8",
            )
            p_map = Path(tmp) / "map.json"
            p_map.write_text(json.dumps({"a": [0, 1], "b": [2, 3]}), encoding="utf-8")
            p_jsonl = Path(tmp) / "items.jsonl"
            p_jsonl.write_text(
                '{"id": "a", "sid": [0, 1]}\n{"id": "b", "sid": [2, 3]}\n',
                encoding="utf-8",
            )
            p_csv = Path(tmp) / "items.csv"
            p_csv.write_text("id,l0,l1\na,0,1\nb,2,3\n", encoding="utf-8")

            for p in (p_objs, p_map, p_jsonl, p_csv):
                with self.subTest(file=p.name):
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p, ids_path=p_ids)
                    self.assertIn("already contains explicit item IDs", str(ctx.exception))

                    with self.assertRaises(ValueError) as ctx2:
                        apply_sid_item_ids(load_sids(p), ["x", "y"])
                    self.assertIn("already contains explicit item IDs", str(ctx2.exception))

            # Applying sidecar twice is also rejected.
            p_list = Path(tmp) / "list.json"
            p_list.write_text(json.dumps([[0, 1], [2, 3]]), encoding="utf-8")
            labeled = load_sids(p_list, ids_path=p_ids)
            with self.assertRaises(ValueError) as ctx:
                apply_sid_item_ids(labeled, ["p", "q"])
            self.assertIn("already contains explicit item IDs", str(ctx.exception))

    def test_sidecar_rejects_mismatch_duplicates_empty_and_non_string(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_npy = Path(tmp) / "codes.npy"
            p_npy.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(3, 2),
                    payload=struct.pack("<6i", 0, 1, 2, 3, 4, 5),
                )
            )
            cat = load_sids(p_npy)

            p_short = Path(tmp) / "short.txt"
            p_short.write_text("a\nb\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_npy, ids_path=p_short)
            self.assertIn("mismatch", str(ctx.exception))

            p_long = Path(tmp) / "long.txt"
            p_long.write_text("a\nb\nc\nd\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_npy, ids_path=p_long)
            self.assertIn("mismatch", str(ctx.exception))

            p_dup = Path(tmp) / "dup.txt"
            p_dup.write_text("a\nb\na\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_npy, ids_path=p_dup)
            self.assertIn("Duplicate", str(ctx.exception))

            p_ws = Path(tmp) / "ws.txt"
            p_ws.write_text("a\n   \nc\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_npy, ids_path=p_ws)
            self.assertIn("Empty or whitespace-only", str(ctx.exception))

            p_non_str = Path(tmp) / "non_str.json"
            p_non_str.write_text(json.dumps(["a", 123, "c"]), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_npy, ids_path=p_non_str)
            self.assertIn("Non-string", str(ctx.exception))

            # Direct apply_sid_item_ids validation
            with self.assertRaises(ValueError) as ctx:
                apply_sid_item_ids(cat, ["a", "b"])
            self.assertIn("mismatch", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx:
                apply_sid_item_ids(cat, ["a", "b", "a"])
            self.assertIn("Duplicate", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx:
                apply_sid_item_ids(cat, ["a", "  ", "c"])
            self.assertIn("Empty or whitespace-only", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx:
                apply_sid_item_ids(cat, ["a", 123, "c"])  # type: ignore[list-item]
            self.assertIn("Non-string", str(ctx.exception))

            with self.assertRaises(ValueError):
                apply_sid_item_ids(cat, "abc")

    def test_sidecar_uses_max_sid_items_and_not_embedding_cap(self) -> None:
        from sid_doctor import data

        with tempfile.TemporaryDirectory() as tmp:
            p_npy5 = Path(tmp) / "five.npy"
            p_npy5.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(5, 2),
                    payload=struct.pack("<10i", 0, 1, 0, 2, 1, 0, 1, 1, 2, 0),
                )
            )
            ids5 = [f"item-{i}" for i in range(5)]
            p_txt5 = Path(tmp) / "ids5.txt"
            p_txt5.write_text("\n".join(ids5) + "\n", encoding="utf-8")
            p_json5 = Path(tmp) / "ids5.json"
            p_json5.write_text(json.dumps(ids5), encoding="utf-8")

            # Exceeding embedding data.MAX_ITEMS=2 must NOT cap SID sidecars.
            with mock.patch.object(data, "MAX_ITEMS", 2):
                self.assertEqual(load_sids(p_npy5, ids_path=p_txt5).item_ids, ids5)
                self.assertEqual(load_sids(p_npy5, ids_path=p_json5).item_ids, ids5)
                # Default embedding load_item_ids still enforces data.MAX_ITEMS.
                with self.assertRaises(ValueError) as ctx:
                    data.load_item_ids(p_txt5)
                self.assertIn("MAX_ITEMS=2", str(ctx.exception))

            # SID sidecar enforces MAX_SID_ITEMS independently of data.MAX_ITEMS.
            p_npy3 = Path(tmp) / "three.npy"
            p_npy3.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(3, 2),
                    payload=struct.pack("<6i", 0, 1, 0, 2, 1, 0),
                )
            )
            p_txt4 = Path(tmp) / "ids4.txt"
            p_txt4.write_text("a\nb\nc\nd\n", encoding="utf-8")
            p_json4 = Path(tmp) / "ids4.json"
            p_json4.write_text(json.dumps(["a", "b", "c", "d"]), encoding="utf-8")

            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_npy3, ids_path=p_txt4)
                self.assertIn("MAX_SID_ITEMS=3", str(ctx.exception))

                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_npy3, ids_path=p_json4)
                self.assertIn("MAX_SID_ITEMS=3", str(ctx.exception))


def _write_npz(
    path: Path,
    members: list[tuple[str, bytes]],
    *,
    compression: int = zipfile.ZIP_STORED,
) -> Path:
    with zipfile.ZipFile(path, "w", compression=compression) as zf:
        for name, raw in members:
            zf.writestr(name, raw)
    return path


def _make_unicode_npy(strings: list[str], *, width: int) -> bytes:
    payload = b"".join(s.ljust(width, "\x00").encode("utf-32-le") for s in strings)
    return _make_npy_bytes(descr=f"<U{width}", shape=(len(strings),), payload=payload)


def _make_bytes_npy(items: list[bytes], *, width: int) -> bytes:
    payload = b"".join(b.ljust(width, b"\x00") for b in items)
    return _make_npy_bytes(descr=f"|S{width}", shape=(len(items),), payload=payload)


class TestNpzSids(unittest.TestCase):
    def test_load_sids_npz_happy_paths_and_sidecar_interaction(self) -> None:
        codes_raw = _make_npy_bytes(
            descr="<i4",
            shape=(3, 2),
            payload=struct.pack("<6i", 0, 1, 2, 3, 0, 1),
        )
        emb_raw = _make_npy_bytes(
            descr="<f4",
            shape=(3, 2),
            payload=struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Primary codes.npy (STORED, positional)
            p_codes = _write_npz(Path(tmp) / "codes.npz", [("codes.npy", codes_raw)])
            cat = load_sids(p_codes)
            self.assertEqual(cat.source, "npz:codes.npz")
            self.assertFalse(cat.has_explicit_ids)
            self.assertEqual(cat.item_ids, ["0", "1", "2"])
            self.assertEqual(cat.codes, [(0, 1), (2, 3), (0, 1)])

            # Positional .npz accepts --ids sidecar
            p_ids_txt = Path(tmp) / "ids.txt"
            p_ids_txt.write_text("sku-a\nsku-b\nsku-c\n", encoding="utf-8")
            cat_side = load_sids(p_codes, ids_path=p_ids_txt)
            self.assertTrue(cat_side.has_explicit_ids)
            self.assertEqual(cat_side.item_ids, ["sku-a", "sku-b", "sku-c"])

            # Single-member fallback (DEFLATED)
            p_single = _write_npz(
                Path(tmp) / "single.npz",
                [("arr_0.npy", codes_raw)],
                compression=zipfile.ZIP_DEFLATED,
            )
            cat_single = load_sids(p_single)
            self.assertFalse(cat_single.has_explicit_ids)
            self.assertEqual(cat_single.codes, [(0, 1), (2, 3), (0, 1)])

            # Single non-ids member fallback with optional ids.npy (arr_0.npy + ids.npy)
            p_single_ids = _write_npz(
                Path(tmp) / "single_with_ids.npz",
                [
                    ("arr_0.npy", codes_raw),
                    ("ids.npy", _make_unicode_npy(["item-a", "item-b", "item-c"], width=8)),
                ],
                compression=zipfile.ZIP_DEFLATED,
            )
            cat_single_ids = load_sids(p_single_ids)
            self.assertTrue(cat_single_ids.has_explicit_ids)
            self.assertEqual(cat_single_ids.item_ids, ["item-a", "item-b", "item-c"])
            self.assertEqual(cat_single_ids.codes, [(0, 1), (2, 3), (0, 1)])
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_single_ids, ids_path=p_ids_txt)
            self.assertIn("already contains explicit item IDs", str(ctx.exception))

            # codes.npy + Unicode ids.npy + extra embeddings.npy
            p_with_ids = _write_npz(
                Path(tmp) / "with_ids.npz",
                [
                    ("codes.npy", codes_raw),
                    ("ids.npy", _make_unicode_npy(["item-a", "item-b", "item-c"], width=8)),
                    ("embeddings.npy", emb_raw),
                ],
                compression=zipfile.ZIP_DEFLATED,
            )
            cat_ids = load_sids(p_with_ids)
            self.assertTrue(cat_ids.has_explicit_ids)
            self.assertEqual(cat_ids.item_ids, ["item-a", "item-b", "item-c"])
            self.assertEqual(cat_ids.codes, [(0, 1), (2, 3), (0, 1)])

            # Explicit ids.npy inside .npz rejects --ids sidecar conflict
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_with_ids, ids_path=p_ids_txt)
            self.assertIn("already contains explicit item IDs", str(ctx.exception))

            # codes.npy + |S bytes ids.npy
            p_bytes_ids = _write_npz(
                Path(tmp) / "bytes_ids.npz",
                [
                    ("codes.npy", codes_raw),
                    ("ids.npy", _make_bytes_npy([b"x1", b"x2", b"x3"], width=4)),
                ],
            )
            self.assertEqual(load_sids(p_bytes_ids).item_ids, ["x1", "x2", "x3"])

    def test_reject_invalid_npz_sids_and_caps(self) -> None:
        from sid_doctor import data

        codes_raw = _make_npy_bytes(
            descr="<i4",
            shape=(5, 2),
            payload=struct.pack("<10i", 0, 1, 0, 2, 1, 0, 1, 1, 2, 0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                (
                    "float_codes.npz",
                    [("codes.npy", _make_npy_bytes(descr="<f4", shape=(2, 2), payload=struct.pack("<4f", 0.0, 1.0, 2.0, 3.0)))],
                    "Floating-point",
                ),
                (
                    "obj_codes.npz",
                    [("codes.npy", _make_npy_bytes(descr="|O", shape=(2, 2), payload=b"\x00" * 16))],
                    "Object/pickle",
                ),
                (
                    "neg_codes.npz",
                    [("codes.npy", _make_npy_bytes(descr="<i4", shape=(1, 2), payload=struct.pack("<2i", 0, -1)))],
                    "Negative token",
                ),
                (
                    "ambiguous.npz",
                    [("a.npy", codes_raw), ("b.npy", codes_raw)],
                    "Ambiguous",
                ),
                (
                    "ambiguous_with_ids.npz",
                    [
                        ("a.npy", codes_raw),
                        ("b.npy", codes_raw),
                        ("ids.npy", _make_unicode_npy(["a", "b", "c", "d", "e"], width=4)),
                    ],
                    "Ambiguous",
                ),
                (
                    "only_ids.npz",
                    [("ids.npy", _make_unicode_npy(["a", "b"], width=4))],
                    "contains only 'ids.npy'",
                ),
                (
                    "unsafe_name.npz",
                    [("../codes.npy", codes_raw)],
                    "parent-directory",
                ),
                (
                    "dup.npz",
                    [("codes.npy", codes_raw), ("codes.npy", codes_raw)],
                    "Duplicate member",
                ),
                (
                    "mismatch_ids.npz",
                    [("codes.npy", codes_raw), ("ids.npy", _make_unicode_npy(["a", "b"], width=4))],
                    "mismatch",
                ),
            ]
            for filename, members, expected_substr in cases:
                with self.subTest(case=filename):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        p = _write_npz(Path(tmp) / filename, members)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    self.assertIn(expected_substr, str(ctx.exception))

            # Corrupt zip
            p_corrupt = Path(tmp) / "corrupt.npz"
            p_corrupt.write_bytes(b"not a zip")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_corrupt)
            self.assertIn("Invalid or corrupt .npz", str(ctx.exception))

            # Uses MAX_SID_ITEMS (not embedding data.MAX_ITEMS) for both codes.npy and ids.npy
            p_five = _write_npz(
                Path(tmp) / "five.npz",
                [
                    ("codes.npy", codes_raw),
                    ("ids.npy", _make_unicode_npy([f"id-{i}" for i in range(5)], width=6)),
                ],
            )
            with mock.patch.object(data, "MAX_ITEMS", 2):
                cat = load_sids(p_five)
            self.assertEqual(cat.n_items, 5)
            self.assertEqual(cat.item_ids, ["id-0", "id-1", "id-2", "id-3", "id-4"])

            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_five)
                self.assertIn("MAX_SID_ITEMS=3", str(ctx.exception))


class TestGzipSids(unittest.TestCase):
    def _write_gz(self, path: Path, text: str) -> Path:
        path.write_bytes(gzip.compress(text.encode("utf-8")))
        return path

    def test_roundtrip_all_supported_gzip_formats_match_uncompressed(self) -> None:
        cases = [
            (
                "objs.json",
                "objs.json.gz",
                json.dumps(
                    [
                        {"id": "a", "sid": [0, 1, 2]},
                        {"item_id": "b", "semantic_id": "0-1-2"},
                        {"id": "c", "code": "2:3:4"},
                    ]
                ),
                "json.gz:objs.json.gz",
                True,
            ),
            (
                "map.json",
                "map.json.gz",
                json.dumps({"x": [1, 2], "y": "3/4"}),
                "json.gz:map.json.gz",
                True,
            ),
            (
                "list.json",
                "list.json.gz",
                json.dumps([[0, 1], "2_3", ["4", "5"]]),
                "json.gz:list.json.gz",
                False,
            ),
            (
                "items.jsonl",
                "items.jsonl.gz",
                '\n{"id": "i1", "sid": [0, 1, 2]}\n   \n{"item_id": "i2", "code": "3 4 5"}\n',
                "jsonl.gz:items.jsonl.gz",
                True,
            ),
            (
                "items.ndjson",
                "items.ndjson.gz",
                '{"id": "i1", "sid": [0, 1]}\n{"id": "i2", "sid": [2, 3]}\n',
                "jsonl.gz:items.ndjson.gz",
                True,
            ),
            (
                "single.csv",
                "single.csv.gz",
                "id,sid\nitem-1,1-2-3\nitem-2,4-5-6\n",
                "csv.gz:single.csv.gz",
                True,
            ),
            (
                "levels.csv",
                "levels.csv.gz",
                "c0,item_id,c1,c2\r\n1,a,2,3\r\n4,b,5,6\r\n",
                "csv.gz:levels.csv.gz",
                True,
            ),
            (
                "single.tsv",
                "single.tsv.gz",
                "id\tsid\nitem-1\t1-2-3\nitem-2\t4-5-6\n",
                "tsv.gz:single.tsv.gz",
                True,
            ),
            (
                "levels.tsv",
                "levels.tsv.gz",
                "c0\titem_id\tc1\tc2\r\n1\ta\t2\t3\r\n4\tb\t5\t6\r\n",
                "tsv.gz:levels.tsv.gz",
                True,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for plain_name, gz_name, content, expected_source, expected_explicit in cases:
                with self.subTest(gz_name=gz_name):
                    p_plain = Path(tmp) / plain_name
                    p_plain.write_text(content, encoding="utf-8")
                    p_gz = self._write_gz(Path(tmp) / gz_name, content)

                    cat_plain = load_sids(p_plain)
                    cat_gz = load_sids(p_gz)

                    self.assertEqual(cat_gz.item_ids, cat_plain.item_ids)
                    self.assertEqual(cat_gz.codes, cat_plain.codes)
                    self.assertEqual(cat_gz.levels, cat_plain.levels)
                    self.assertEqual(cat_gz.n_items, cat_plain.n_items)
                    self.assertEqual(cat_gz.has_explicit_ids, expected_explicit)
                    self.assertEqual(cat_gz.has_explicit_ids, cat_plain.has_explicit_ids)
                    self.assertEqual(cat_gz.source, expected_source)

            # Case-insensitive extension dispatch
            p_upper = self._write_gz(
                Path(tmp) / "UPPER.JSONL.GZ",
                '{"id": "u1", "sid": [0, 1]}\n',
            )
            cat_upper = load_sids(p_upper)
            self.assertEqual(cat_upper.item_ids, ["u1"])
            self.assertEqual(cat_upper.source, "jsonl.gz:UPPER.JSONL.GZ")

    def test_gzip_sidecar_and_explicit_id_behavior_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_ids = Path(tmp) / "ids.txt"
            p_ids.write_text("sku-a\nsku-b\n", encoding="utf-8")

            # Positional list-of-codes .json.gz accepts ids_path
            p_list_gz = self._write_gz(
                Path(tmp) / "list.json.gz",
                json.dumps([[0, 1], [2, 3]]),
            )
            cat = load_sids(p_list_gz, ids_path=p_ids)
            self.assertTrue(cat.has_explicit_ids)
            self.assertEqual(cat.item_ids, ["sku-a", "sku-b"])
            self.assertEqual(cat.source, "json.gz:list.json.gz")

            # Explicit-ID gzipped formats reject ids_path
            explicit_files = [
                self._write_gz(
                    Path(tmp) / "objs.json.gz",
                    json.dumps([{"id": "a", "sid": [0, 1]}, {"id": "b", "sid": [2, 3]}]),
                ),
                self._write_gz(
                    Path(tmp) / "map.json.gz",
                    json.dumps({"a": [0, 1], "b": [2, 3]}),
                ),
                self._write_gz(
                    Path(tmp) / "sids.jsonl.gz",
                    '{"id": "a", "sid": [0, 1]}\n{"id": "b", "sid": [2, 3]}\n',
                ),
                self._write_gz(
                    Path(tmp) / "sids.ndjson.gz",
                    '{"id": "a", "sid": [0, 1]}\n{"id": "b", "sid": [2, 3]}\n',
                ),
                self._write_gz(
                    Path(tmp) / "sids.csv.gz",
                    "id,sid\na,0-1\nb,2-3\n",
                ),
                self._write_gz(
                    Path(tmp) / "sids.tsv.gz",
                    "id\tsid\na\t0-1\nb\t2-3\n",
                ),
            ]
            for p_gz in explicit_files:
                with self.subTest(file=p_gz.name):
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p_gz, ids_path=p_ids)
                    self.assertIn("already contains explicit item IDs", str(ctx.exception))

    def test_reject_corrupt_truncated_empty_and_non_utf8_gzip(self) -> None:
        valid_bytes = gzip.compress(b'{"id": "a", "sid": [0, 1]}\n')
        with tempfile.TemporaryDirectory() as tmp:
            # Non-gzip payload
            p_plain = Path(tmp) / "not_gzip.jsonl.gz"
            p_plain.write_bytes(b'{"id": "a", "sid": [0, 1]}\n')
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_plain)
            self.assertIn("Invalid, corrupt, or truncated gzip", str(ctx.exception))

            # Truncated gzip (missing trailer and cut mid-header)
            for name, payload in (
                ("trunc_trailer.jsonl.gz", valid_bytes[:-6]),
                ("trunc_header.jsonl.gz", valid_bytes[:8]),
                ("empty_bytes.jsonl.gz", b""),
            ):
                with self.subTest(case=name):
                    p = Path(tmp) / name
                    p.write_bytes(payload)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    self.assertIn("Invalid, corrupt, or truncated gzip", str(ctx.exception))

            # Corrupted CRC/body byte
            corrupted = bytearray(valid_bytes)
            corrupted[-1] ^= 0xFF
            p_crc = Path(tmp) / "bad_crc.jsonl.gz"
            p_crc.write_bytes(bytes(corrupted))
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_crc)
            self.assertIn("Invalid, corrupt, or truncated gzip", str(ctx.exception))

            # Valid gzip containing invalid UTF-8
            p_utf8 = Path(tmp) / "bad_utf8.jsonl.gz"
            p_utf8.write_bytes(gzip.compress(b"\xff\xfe\xfd"))
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_utf8)
            self.assertIn("not valid UTF-8", str(ctx.exception))

            # Valid gzip of empty content reuses parser empty-file ValueError
            p_empty_content = Path(tmp) / "empty.json.gz"
            p_empty_content.write_bytes(gzip.compress(b""))
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_empty_content)
            self.assertIn("is empty", str(ctx.exception))

    def test_gzip_decompressed_size_cap_and_max_sid_items(self) -> None:
        import sid_doctor

        self.assertEqual(sidfiles.MAX_GZIP_DECOMPRESSED_BYTES, 256 * 1024 * 1024)
        self.assertEqual(sid_doctor.MAX_GZIP_DECOMPRESSED_BYTES, 256 * 1024 * 1024)

        payload = (
            '{"id": "a", "sid": [0, 1]}\n'
            '{"id": "b", "sid": [0, 2]}\n'
            '{"id": "c", "sid": [1, 0]}\n'
        )
        payload_len = len(payload.encode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            p_gz = self._write_gz(Path(tmp) / "capped.jsonl.gz", payload)

            # Exact cap passes
            with mock.patch.object(sidfiles, "MAX_GZIP_DECOMPRESSED_BYTES", payload_len):
                cat = load_sids(p_gz)
                self.assertEqual(cat.n_items, 3)

            # Cap - 1 fails with clean named-cap error
            with mock.patch.object(sidfiles, "MAX_GZIP_DECOMPRESSED_BYTES", payload_len - 1):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_gz)
                self.assertIn(f"MAX_GZIP_DECOMPRESSED_BYTES={payload_len - 1}", str(ctx.exception))

            # MAX_SID_ITEMS also enforced on gzipped inputs
            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 2):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_gz)
                self.assertIn("MAX_SID_ITEMS=2", str(ctx.exception))

    def test_reject_unsupported_double_gz_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, expected_ext in (
                ("codes.npy.gz", ".npy.gz"),
                ("sids.txt.gz", ".txt.gz"),
                ("archive.npz.gz", ".npz.gz"),
                ("bundle.tar.gz", ".tar.gz"),
                ("raw.gz", ".gz"),
            ):
                with self.subTest(name=name):
                    p = Path(tmp) / name
                    p.write_bytes(gzip.compress(b"dummy"))
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    msg = str(ctx.exception)
                    self.assertIn(expected_ext, msg)
                    self.assertIn("Unsupported gzipped SID file extension", msg)
                    self.assertIn(".json.gz", msg)


class TestTsvSids(unittest.TestCase):
    def _write(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_tsv_vs_csv_parity_single_code_and_per_level(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Single code column variants
            for id_col, code_col in (
                ("id", "sid"),
                ("item_id", "semantic_id"),
                ("ID", "code"),
                ("id", "codes"),
            ):
                with self.subTest(mode="single", id_col=id_col, code_col=code_col):
                    p_csv = self._write(
                        tmp,
                        f"{id_col}_{code_col}.csv",
                        f"{id_col},{code_col}\nitem-1,1-2-3\n\nitem-2,4:5:6\n",
                    )
                    p_tsv = self._write(
                        tmp,
                        f"{id_col}_{code_col}.tsv",
                        f"{id_col}\t{code_col}\nitem-1\t1-2-3\n\nitem-2\t4:5:6\n",
                    )
                    cat_csv = load_sids(p_csv)
                    cat_tsv = load_sids(p_tsv)
                    self.assertEqual(cat_tsv.item_ids, cat_csv.item_ids)
                    self.assertEqual(cat_tsv.codes, cat_csv.codes)
                    self.assertEqual(cat_tsv.levels, cat_csv.levels)
                    self.assertEqual(cat_tsv.has_explicit_ids, True)
                    self.assertEqual(cat_tsv.source, f"tsv:{p_tsv.name}")

            # Per-level integer columns in file order (with id column in the middle)
            p_csv_lvl = self._write(
                tmp,
                "levels.csv",
                "c0,item_id,c1,c2\n1,a,2,3\n4,b,5,6\n",
            )
            p_tsv_lvl = self._write(
                tmp,
                "levels.tsv",
                "c0\titem_id\tc1\tc2\n1\ta\t2\t3\n4\tb\t5\t6\n",
            )
            cat_csv_lvl = load_sids(p_csv_lvl)
            cat_tsv_lvl = load_sids(p_tsv_lvl)
            self.assertEqual(cat_tsv_lvl.item_ids, cat_csv_lvl.item_ids)
            self.assertEqual(cat_tsv_lvl.codes, cat_csv_lvl.codes)
            self.assertEqual(cat_tsv_lvl.has_explicit_ids, True)
            self.assertEqual(cat_tsv_lvl.source, "tsv:levels.tsv")

            # Explicit-ID TSV rejects external sidecar
            p_ids = self._write(tmp, "ids.txt", "x\ny\n")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_tsv_lvl, ids_path=p_ids)
            self.assertIn("already contains explicit item IDs", str(ctx.exception))

    def test_tsv_gz_parity_and_corrupt_gzip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tsv_single = "id\tsid\nitem-1\t0-1-2\nitem-2\t0-1-2\nitem-3\t1-2-3\n"
            tsv_levels = "item_id\tl0\tl1\tl2\nitem-1\t0\t1\t2\nitem-2\t0\t1\t2\nitem-3\t1\t2\t3\n"

            for name, content in (("single", tsv_single), ("levels", tsv_levels)):
                with self.subTest(name=name):
                    p_tsv = self._write(tmp, f"{name}.tsv", content)
                    p_gz = Path(tmp) / f"{name}.tsv.gz"
                    p_gz.write_bytes(gzip.compress(content.encode("utf-8")))

                    cat_tsv = load_sids(p_tsv)
                    cat_gz = load_sids(p_gz)
                    self.assertEqual(cat_gz.item_ids, cat_tsv.item_ids)
                    self.assertEqual(cat_gz.codes, cat_tsv.codes)
                    self.assertEqual(cat_gz.has_explicit_ids, True)
                    self.assertEqual(cat_gz.source, f"tsv.gz:{name}.tsv.gz")

            # Corrupt / truncated / non-gzip .tsv.gz rejected cleanly
            valid_gz = gzip.compress(tsv_single.encode("utf-8"))
            for bad_name, raw_bytes in (
                ("not_gzip.tsv.gz", tsv_single.encode("utf-8")),
                ("truncated.tsv.gz", valid_gz[:-6]),
                ("empty_bytes.tsv.gz", b""),
            ):
                with self.subTest(bad=bad_name):
                    p_bad = Path(tmp) / bad_name
                    p_bad.write_bytes(raw_bytes)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p_bad)
                    self.assertIn("Invalid, corrupt, or truncated gzip", str(ctx.exception))

            # Oversized decompressed .tsv.gz rejected by bounded gzip cap
            p_cap = Path(tmp) / "capped.tsv.gz"
            p_cap.write_bytes(valid_gz)
            with mock.patch.object(
                sidfiles,
                "MAX_GZIP_DECOMPRESSED_BYTES",
                len(tsv_single.encode("utf-8")) - 1,
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_cap)
                self.assertIn("MAX_GZIP_DECOMPRESSED_BYTES", str(ctx.exception))

    def test_tsv_bad_headers_empty_and_ragged(self) -> None:
        cases = [
            ("empty.tsv", "", "TSV file 'empty.tsv' is empty"),
            ("header_only.tsv", "id\tsid\n", "only a header row"),
            ("no_id.tsv", "c0\tc1\n0\t1\n", "requires a header row with an 'id' or 'item_id'"),
            ("dup_id_cols.tsv", "id\titem_id\tc0\na\ta\t0\n", "multiple ID columns"),
            ("id_only.tsv", "id\na\n", "no semantic ID columns"),
            ("ragged.tsv", "id\tl0\tl1\na\t0\t1\nb\t0\n", "Ragged TSV row"),
            # Comma-delimited content in a .tsv file fails header validation cleanly
            ("commas_in_tsv.tsv", "id,sid\na,0-1\n", "requires a header row"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, body, expected_substr in cases:
                with self.subTest(name=name):
                    p = self._write(tmp, name, body)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    self.assertIn(expected_substr, str(ctx.exception))


class TestDelimitedStreamingValidation(unittest.TestCase):
    def _write(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_blank_lines_whitespace_rows_and_padded_tokens(self) -> None:
        csv_body = (
            "\n"
            "   \n"
            " , , , \n"
            " id , l0 , l1 , l2 \n"
            "\n"
            " a , 0 , 12 , 3 \n"
            " , , , \n"
            "b, 4 ,5, 6\n"
            "\n"
        )
        tsv_body = csv_body.replace(",", "\t")
        with tempfile.TemporaryDirectory() as tmp:
            p_csv = self._write(tmp, "padded.csv", csv_body)
            p_tsv = self._write(tmp, "padded.tsv", tsv_body)
            p_gz = Path(tmp) / "padded.csv.gz"
            p_gz.write_bytes(gzip.compress(csv_body.encode("utf-8")))

            for path in (p_csv, p_tsv, p_gz):
                with self.subTest(path=path.name):
                    cat = load_sids(path)
                    self.assertEqual(cat.item_ids, ["a", "b"])
                    self.assertEqual(cat.codes, [(0, 12, 3), (4, 5, 6)])
                    self.assertTrue(cat.has_explicit_ids)

    def test_exact_error_messages_and_row_contexts(self) -> None:
        cases = [
            (
                "neg_token.csv",
                "id,l0,l1\n\na,0,-3\n",
                "Negative token '-3' is not allowed (row 3, item 'a', column 'l1').",
            ),
            (
                "non_int_token.csv",
                "id,l0,l1\na,0,abc\n",
                "Non-integer token 'abc' in semantic ID (row 2, item 'a', column 'l1').",
            ),
            (
                "plus_token.csv",
                "id,l0,l1\na,0,+2\n",
                "Non-integer token '+2' in semantic ID (row 2, item 'a', column 'l1').",
            ),
            (
                "unicode_digit.csv",
                "id,l0,l1\na,0,²\n",
                "Non-integer token '²' in semantic ID (row 2, item 'a', column 'l1').",
            ),
            (
                "empty_token.csv",
                "id,l0,l1\na,0,  \n",
                "Empty token in semantic ID (row 2, item 'a', column 'l1').",
            ),
            (
                "empty_item_id.csv",
                "id,l0,l1\n ,0,1\n",
                "Empty item ID (row 2).",
            ),
            (
                "ragged_after_blank.csv",
                "\nid,l0,l1\n\na,0,1\nb,0\n",
                "Ragged CSV row in 'ragged_after_blank.csv' at row 5: got 2 columns, expected 3.",
            ),
            (
                "dup_multi_col.csv",
                "id,l0,l1\na,0,1\n\nb,2,3\na,4,5\n",
                "Duplicate item ID 'a' at row 5 (first seen at row 2).",
            ),
            (
                "dup_single_code.csv",
                "id,sid\na,0-1\n\na,2-3\n",
                "Duplicate item ID 'a' at row 4 (first seen at row 2).",
            ),
            (
                "ragged_single_code.csv",
                "id,sid\na,0-1-2\n\nb,3-4\n",
                "Ragged semantic ID for item 'b' at row 4: got 2 levels, expected 3.",
            ),
            (
                "bad_header_after_blank.csv",
                "\n\nc0,c1\n0,1\n",
                "CSV file 'bad_header_after_blank.csv' (line 3) requires a header row",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, body, expected_msg in cases:
                with self.subTest(case=name):
                    p = self._write(tmp, name, body)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    self.assertIn(expected_msg, str(ctx.exception))

    def test_csv_max_sid_items_cap_and_large_token_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_cap = self._write(
                tmp,
                "four.csv",
                "id,l0,l1\na,0,1\nb,0,2\nc,1,0\nd,1,1\n",
            )
            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p_cap)
                self.assertEqual(
                    str(ctx.exception),
                    "SID file 'csv:four.csv' has 4 items, exceeding safety cap MAX_SID_ITEMS=3.",
                )

            # Exceed the 4096-entry token cache, then ensure validation still rejects bad tokens.
            rows = ["id,l0"] + [f"i{i},{i}" for i in range(4200)]
            p_vocab = self._write(tmp, "vocab.csv", "\n".join(rows) + "\n")
            cat = load_sids(p_vocab)
            self.assertEqual(cat.n_items, 4200)
            self.assertEqual(cat.codes[-1], (4199,))

            rows.append("bad_row,-1")
            p_bad = self._write(tmp, "vocab_bad.csv", "\n".join(rows) + "\n")
            with self.assertRaises(ValueError) as ctx:
                load_sids(p_bad)
            self.assertIn(
                "Negative token '-1' is not allowed (row 4202, item 'bad_row', column 'l0').",
                str(ctx.exception),
            )


class TestJsonlStreamingValidation(unittest.TestCase):
    def _write(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_key_aliases_precedence_numeric_ids_and_gzip_parity(self) -> None:
        body = (
            "\n"
            '{"id": "a", "item_id": "ignored", "sid": [0, 1, 2], "code": "9-9-9"}\n'
            "   \n"
            '{"item_id": " b ", "semantic_id": "3-4-5"}\n'
            '{"id": 42, "code": ["6", "7", "8"]}\n'
            '{"item_id": "d", "codes": [9, 10, 11]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p_jsonl = self._write(tmp, "aliases.jsonl", body)
            p_ndjson = self._write(tmp, "aliases.ndjson", body)
            p_gz = Path(tmp) / "aliases.jsonl.gz"
            p_gz.write_bytes(gzip.compress(body.encode("utf-8")))

            for path in (p_jsonl, p_ndjson, p_gz):
                with self.subTest(path=path.name):
                    cat = load_sids(path)
                    self.assertEqual(cat.item_ids, ["a", " b ", "42", "d"])
                    self.assertEqual(
                        cat.codes,
                        [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)],
                    )
                    self.assertTrue(cat.has_explicit_ids)

    def test_exact_error_messages_and_line_contexts(self) -> None:
        cases = [
            (
                "invalid_json.jsonl",
                '\n{"id": "a", "sid": [0, 1]}\n{bad json}\n',
                "Invalid JSON in 'invalid_json.jsonl' at line 3:",
            ),
            (
                "trailing_data.jsonl",
                '{"id": "a", "sid": [0, 1]} {"id": "b", "sid": [2, 3]}\n',
                "Invalid JSON in 'trailing_data.jsonl' at line 1: Extra data.",
            ),
            (
                "utf8_bom.jsonl",
                '\ufeff{"id": "a", "sid": [0, 1]}\n',
                "Invalid JSON in 'utf8_bom.jsonl' at line 1: Unexpected UTF-8 BOM",
            ),
            (
                "non_object.jsonl",
                '\n[0, 1, 2]\n',
                "Expected JSON object with item ID and semantic ID, got list (line 2).",
            ),
            (
                "missing_id_key.jsonl",
                '\n{"sid": [0, 1]}\n',
                "Missing item ID key (expected one of ('id', 'item_id')) (line 2).",
            ),
            (
                "missing_code_key.jsonl",
                '\n{"id": "a"}\n',
                "Missing semantic ID key (expected one of ('sid', 'semantic_id', 'code', 'codes')) (line 2).",
            ),
            (
                "bool_id.jsonl",
                '{"id": true, "sid": [0, 1]}\n',
                "Invalid item ID True (line 1).",
            ),
            (
                "null_id.jsonl",
                '{"id": null, "sid": [0, 1]}\n',
                "Invalid item ID None (line 1).",
            ),
            (
                "empty_id.jsonl",
                '\n{"id": "   ", "sid": [0, 1]}\n',
                "Empty item ID (line 2).",
            ),
            (
                "empty_code_list.jsonl",
                '{"id": "a", "sid": []}\n',
                "Semantic ID must have at least 1 level (line 1, item 'a').",
            ),
            (
                "bool_token.jsonl",
                '\n{"id": "a", "sid": [0, true, 2]}\n',
                "Boolean token True is not a valid integer (line 2, item 'a', level 1).",
            ),
            (
                "neg_token.jsonl",
                '\n{"id": "a", "sid": [0, -3, 2]}\n',
                "Negative token -3 is not allowed (line 2, item 'a', level 1).",
            ),
            (
                "float_token.jsonl",
                '{"id": "a", "sid": [0, 1.5]}\n',
                "Non-integer token 1.5 (type float) in semantic ID (line 1, item 'a', level 1).",
            ),
            (
                "bad_code_type.jsonl",
                '{"id": "a", "sid": 123}\n',
                "Semantic ID must be a list of integers or a delimited string, got int (line 1, item 'a').",
            ),
            (
                "dup_after_blank.jsonl",
                '{"id": "a", "sid": [0, 1]}\n\n{"id": "b", "sid": [2, 3]}\n{"id": "a", "sid": [4, 5]}\n',
                "Duplicate item ID 'a' at line 4 (first seen at line 1).",
            ),
            (
                "ragged_after_blank.jsonl",
                '{"id": "a", "sid": [0, 1, 2]}\n\n{"id": "b", "sid": [3, 4]}\n',
                "Ragged semantic ID for item 'b' at line 3: got 2 levels, expected 3.",
            ),
            (
                "dup_before_ragged_precedence.jsonl",
                '{"id": "a", "sid": [0, 1]}\n{"id": "a", "sid": [0, 1, 2]}\n',
                "Duplicate item ID 'a' at line 2 (first seen at line 1).",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, body, expected_msg in cases:
                with self.subTest(case=name):
                    p = self._write(tmp, name, body)
                    with self.assertRaises(ValueError) as ctx:
                        load_sids(p)
                    self.assertIn(expected_msg, str(ctx.exception))

    def test_jsonl_max_sid_items_cap_takes_precedence(self) -> None:
        body = (
            '{"id": "a", "sid": [0, 1]}\n'
            '{"id": "b", "sid": [0, 2]}\n'
            '{"id": "c", "sid": [1, 0, 9]}\n'
            '{"id": "d", "sid": [1, 1]}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, "four.jsonl", body)
            with mock.patch.object(sidfiles, "MAX_SID_ITEMS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_sids(p)
                self.assertEqual(
                    str(ctx.exception),
                    "SID file 'jsonl:four.jsonl' has 4 items, exceeding safety cap MAX_SID_ITEMS=3.",
                )

    def test_write_sids_jsonl_byte_equivalence_edge_cases_and_chunking(self) -> None:
        class CustomStr(str):
            def __str__(self) -> str:
                return f"custom:{super().__str__()}"

        # Edge cases: L=1..5, special JSON escapes, non-ASCII, non-str IDs,
        # str subclass, non-tuple code, empty code, and bool tokens.
        edge_ids: list[object] = [
            "plain",
            'quote"and\\slash\nnewline\t\x00',
            "café-🚀",
            12345,
            CustomStr("sub"),
            "len1",
            "len2",
            "len3",
            "len4",
            "len5",
            "list_code",
            "bool_code",
            "empty_code",
        ]
        edge_codes: list[object] = [
            (0, 1, 2, 0),
            (10, 20, 30, 1),
            (5, 6, 7, 2),
            (1, 2, 3, 4),
            (8, 9, 10, 11),
            (42,),
            (0, 999999999999),
            (1, 2, 3),
            (0, 1, 2, 3),
            (0, 1, 2, 3, 4),
            [7, 8, 9],
            (0, True, False, 1),
            (),
        ]
        expected_edge = (
            "\n".join(
                json.dumps({"id": str(item_id), "sid": list(code)})
                for item_id, code in zip(edge_ids, edge_codes)
            )
            + "\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            p_edge = Path(tmp) / "edge.jsonl"
            write_sids_jsonl(edge_ids, edge_codes, p_edge)  # type: ignore[arg-type]
            self.assertEqual(p_edge.read_bytes(), expected_edge)

            # Multi-chunk flush (> 16,384 rows) + remainder flush
            n_rows = 17_000
            chunk_ids = [f"item_{i}" for i in range(n_rows)]
            chunk_codes = [(i % 128, (i // 128) % 128, i % 16, i % 4) for i in range(n_rows)]
            p_chunk = Path(tmp) / "chunk.jsonl"
            write_sids_jsonl(chunk_ids, chunk_codes, p_chunk)
            expected_chunk = (
                "\n".join(
                    json.dumps({"id": item_id, "sid": list(code)})
                    for item_id, code in zip(chunk_ids, chunk_codes)
                )
                + "\n"
            ).encode("utf-8")
            self.assertEqual(p_chunk.read_bytes(), expected_chunk)


if __name__ == "__main__":
    unittest.main()
