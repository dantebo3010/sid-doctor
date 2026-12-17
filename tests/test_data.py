"""Tests for synthetic embedding generation and JSON/JSONL/CSV/TSV/NPY/NPZ import."""

from __future__ import annotations

import gzip
import json
import math
import struct
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

from sid_doctor import data
from sid_doctor.data import (
    MAX_CLUSTERS,
    MAX_DIM,
    MAX_ITEMS,
    apply_item_ids,
    generate_synthetic_embeddings,
    load_embeddings,
    load_item_ids,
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
    header_dict = f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, 'shape': {shape!r}, }}"
    encoding = "utf-8" if version[0] >= 3 else "latin-1"
    header_bytes = header_dict.encode(encoding)
    prefix_len = 10 if version == (1, 0) else 12
    # Pad with spaces and trailing newline to 64-byte alignment per NEP 1.
    pad_len = (64 - ((prefix_len + len(header_bytes) + 1) % 64)) % 64
    header_padded = header_bytes + (b" " * pad_len) + b"\n"

    magic = b"\x93NUMPY" + bytes(version)
    if version == (1, 0):
        len_bytes = struct.pack("<H", len(header_padded))
    else:
        len_bytes = struct.pack("<I", len(header_padded))
    return magic + len_bytes + header_padded + payload


class TestSyntheticData(unittest.TestCase):
    def test_determinism_same_seed(self) -> None:
        d1 = generate_synthetic_embeddings(n_items=40, dim=8, n_clusters=4, skew=0.7, seed=123)
        d2 = generate_synthetic_embeddings(n_items=40, dim=8, n_clusters=4, skew=0.7, seed=123)
        self.assertEqual(d1.item_ids, d2.item_ids)
        self.assertEqual(d1.vectors, d2.vectors)
        self.assertEqual(d1.source, "synthetic")

    def test_different_seeds_produce_different_vectors(self) -> None:
        d1 = generate_synthetic_embeddings(n_items=20, dim=6, n_clusters=3, seed=1)
        d2 = generate_synthetic_embeddings(n_items=20, dim=6, n_clusters=3, seed=2)
        self.assertNotEqual(d1.vectors, d2.vectors)

    def test_safety_caps_enforced(self) -> None:
        with self.assertRaises(ValueError):
            generate_synthetic_embeddings(n_items=MAX_ITEMS + 1)
        with self.assertRaises(ValueError):
            generate_synthetic_embeddings(dim=MAX_DIM + 1)
        with self.assertRaises(ValueError):
            generate_synthetic_embeddings(n_clusters=MAX_CLUSTERS + 1)
        with self.assertRaises(ValueError):
            generate_synthetic_embeddings(n_items=0)
        with self.assertRaises(ValueError):
            generate_synthetic_embeddings(cluster_std=0.0)


class TestFileImport(unittest.TestCase):
    def test_load_json_list_of_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "docs.json"
            p.write_text(
                json.dumps(
                    [
                        {"id": "doc-a", "embedding": [1.0, 2.0, 3.0]},
                        {"id": "doc-b", "embedding": [4.0, 5.0, 6.0]},
                    ]
                ),
                encoding="utf-8",
            )
            ds = load_embeddings(p)
            self.assertEqual(ds.item_ids, ["doc-a", "doc-b"])
            self.assertEqual(ds.vectors, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            self.assertEqual(ds.source, "json:docs.json")

    def test_load_json_dict_and_list_of_lists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "map.json"
            p1.write_text(json.dumps({"x": [0.5, -0.5], "y": [1.5, 2.5]}), encoding="utf-8")
            ds1 = load_embeddings(p1)
            self.assertEqual(ds1.item_ids, ["x", "y"])
            self.assertEqual(ds1.dim, 2)

            p2 = Path(tmp) / "matrix.json"
            p2.write_text(json.dumps([[0.1, 0.2], [0.3, 0.4]]), encoding="utf-8")
            ds2 = load_embeddings(p2)
            self.assertEqual(ds2.item_ids, ["item_00000", "item_00001"])
            self.assertEqual(ds2.n_items, 2)

    def test_load_csv_with_header_and_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "items.csv"
            p.write_text(
                "id,d0,d1,d2\n"
                "item_a,1.0,0.0,-1.0\n"
                "item_b,0.5,0.5,0.5\n",
                encoding="utf-8",
            )
            ds = load_embeddings(p)
            self.assertEqual(ds.item_ids, ["item_a", "item_b"])
            self.assertEqual(ds.vectors, [[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]])
            self.assertEqual(ds.source, "csv:items.csv")

    def test_load_csv_numeric_only_no_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.csv"
            p.write_text("1.0,2.0\n3.0,4.0\n5.0,6.0\n", encoding="utf-8")
            ds = load_embeddings(p)
            self.assertEqual(ds.n_items, 3)
            self.assertEqual(ds.dim, 2)
            self.assertEqual(ds.item_ids[0], "item_00000")

    def test_load_errors_for_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "data.txt"
            bad_ext.write_text("1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_embeddings(bad_ext)

            ragged = Path(tmp) / "ragged.json"
            ragged.write_text(json.dumps([[1.0, 2.0], [3.0]]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_embeddings(ragged)

            with self.assertRaises(FileNotFoundError):
                load_embeddings(Path(tmp) / "missing.json")


class TestJsonlAndTsvImport(unittest.TestCase):
    def test_load_jsonl_bare_vectors_and_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vecs.jsonl"
            p.write_text(
                "\n"
                "[1.0, 2.0, 3.0]\n"
                "   \n"
                "[4.0, 5.0, 6.0]\n"
                "\t\n",
                encoding="utf-8",
            )
            ds = load_embeddings(p)
            self.assertEqual(ds.source, "jsonl:vecs.jsonl")
            self.assertFalse(ds.has_explicit_ids)
            self.assertEqual(ds.item_ids, ["item_00000", "item_00001"])
            self.assertEqual(ds.vectors, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_load_jsonl_objects_with_ids_and_alt_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "objs.jsonl"
            p.write_text(
                json.dumps({"id": "doc-a", "embedding": [1.0, 2.0]}) + "\n"
                + json.dumps({"id": "doc-b", "vector": [3.0, 4.0]}) + "\n"
                + json.dumps({"id": "doc-c", "values": [5.0, 6.0]}) + "\n",
                encoding="utf-8",
            )
            ds = load_embeddings(p)
            self.assertEqual(ds.source, "jsonl:objs.jsonl")
            self.assertTrue(ds.has_explicit_ids)
            self.assertEqual(ds.item_ids, ["doc-a", "doc-b", "doc-c"])
            self.assertEqual(ds.vectors, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def test_load_ndjson_extension_and_objects_without_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "items.ndjson"
            p.write_text(
                json.dumps({"embedding": [0.5, -0.5]}) + "\n"
                + json.dumps({"embedding": [1.5, 2.5]}) + "\n",
                encoding="utf-8",
            )
            ds = load_embeddings(p)
            self.assertEqual(ds.source, "jsonl:items.ndjson")
            self.assertFalse(ds.has_explicit_ids)
            self.assertEqual(ds.item_ids, ["item_00000", "item_00001"])
            self.assertEqual(ds.vectors, [[0.5, -0.5], [1.5, 2.5]])

    def test_load_jsonl_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases: list[tuple[str, str, str]] = [
                ("empty.jsonl", "", "empty"),
                ("blank_only.jsonl", "\n   \n\t\n", "empty"),
                ("malformed.jsonl", "[1.0, 2.0]\n{not valid json\n", "line 2"),
                (
                    "mixed_obj_ids.jsonl",
                    json.dumps({"id": "a", "embedding": [1.0, 2.0]}) + "\n"
                    + json.dumps({"embedding": [3.0, 4.0]}) + "\n",
                    "Mixed records",
                ),
                (
                    "mixed_bare_and_id.jsonl",
                    "[1.0, 2.0]\n" + json.dumps({"id": "b", "embedding": [3.0, 4.0]}) + "\n",
                    "Mixed records",
                ),
                ("nan.jsonl", "[1.0, NaN]\n[2.0, 3.0]\n", "non-finite"),
                ("inf.jsonl", "[1.0, Infinity]\n[2.0, 3.0]\n", "non-finite"),
                ("bool.jsonl", "[1.0, true]\n[2.0, 3.0]\n", "Boolean"),
                ("ragged.jsonl", "[1.0, 2.0]\n[3.0]\n", "dimension"),
                (
                    "dup_id.jsonl",
                    json.dumps({"id": "a", "embedding": [1.0, 2.0]}) + "\n"
                    + json.dumps({"id": "a", "embedding": [3.0, 4.0]}) + "\n",
                    "Duplicate",
                ),
                (
                    "empty_id.jsonl",
                    json.dumps({"id": "  ", "embedding": [1.0, 2.0]}) + "\n",
                    "Empty",
                ),
            ]
            for name, content, expected_substr in cases:
                with self.subTest(case=name):
                    p = Path(tmp) / name
                    p.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn(expected_substr, str(ctx.exception))

    def test_load_tsv_variants_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Numeric-only, no header
            p_num = Path(tmp) / "raw.tsv"
            p_num.write_text("1.0\t2.0\n3.0\t4.0\n5.0\t6.0\n", encoding="utf-8")
            ds_num = load_embeddings(p_num)
            self.assertEqual(ds_num.source, "tsv:raw.tsv")
            self.assertFalse(ds_num.has_explicit_ids)
            self.assertEqual(ds_num.item_ids, ["item_00000", "item_00001", "item_00002"])
            self.assertEqual(ds_num.vectors, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

            # Header + ID column
            p_hdr = Path(tmp) / "items.tsv"
            p_hdr.write_text(
                "id\td0\td1\td2\n"
                "item_a\t1.0\t0.0\t-1.0\n"
                "item_b\t0.5\t0.5\t0.5\n",
                encoding="utf-8",
            )
            ds_hdr = load_embeddings(p_hdr)
            self.assertEqual(ds_hdr.source, "tsv:items.tsv")
            self.assertTrue(ds_hdr.has_explicit_ids)
            self.assertEqual(ds_hdr.item_ids, ["item_a", "item_b"])
            self.assertEqual(ds_hdr.vectors, [[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]])

            # Headerless with string IDs
            p_noidhdr = Path(tmp) / "nohdr_id.tsv"
            p_noidhdr.write_text("doc-1\t1.0\t2.0\ndoc-2\t3.0\t4.0\n", encoding="utf-8")
            ds_noidhdr = load_embeddings(p_noidhdr)
            self.assertTrue(ds_noidhdr.has_explicit_ids)
            self.assertEqual(ds_noidhdr.item_ids, ["doc-1", "doc-2"])

            # Errors: empty, non-finite, inconsistent dims, duplicate IDs
            for name, content, expected_substr in [
                ("empty.tsv", "\n\t\n", "empty"),
                ("nan.tsv", "1.0\tnan\n2.0\t3.0\n", "non-finite"),
                ("ragged.tsv", "1.0\t2.0\n3.0\n", "dimension"),
                ("dup.tsv", "id\td0\td1\na\t1.0\t2.0\na\t3.0\t4.0\n", "Duplicate"),
            ]:
                with self.subTest(case=name):
                    p = Path(tmp) / name
                    p.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn(expected_substr, str(ctx.exception))

    def test_apply_item_ids_with_jsonl_and_tsv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Positional JSONL accepts --ids
            p_pos_jsonl = Path(tmp) / "pos.jsonl"
            p_pos_jsonl.write_text("[1.0, 2.0]\n[3.0, 4.0]\n", encoding="utf-8")
            ds_pos = load_embeddings(p_pos_jsonl)
            self.assertFalse(ds_pos.has_explicit_ids)
            ds_labeled = apply_item_ids(ds_pos, ["sku-1", "sku-2"])
            self.assertEqual(ds_labeled.item_ids, ["sku-1", "sku-2"])
            self.assertTrue(ds_labeled.has_explicit_ids)

            # Positional TSV accepts --ids
            p_pos_tsv = Path(tmp) / "pos.tsv"
            p_pos_tsv.write_text("1.0\t2.0\n3.0\t4.0\n", encoding="utf-8")
            ds_tsv = load_embeddings(p_pos_tsv)
            self.assertFalse(ds_tsv.has_explicit_ids)
            self.assertEqual(
                apply_item_ids(ds_tsv, ["sku-1", "sku-2"]).item_ids,
                ["sku-1", "sku-2"],
            )

            # Explicit-ID JSONL and TSV reject --ids conflict
            p_id_jsonl = Path(tmp) / "id.jsonl"
            p_id_jsonl.write_text(
                json.dumps({"id": "doc-1", "embedding": [1.0, 2.0]}) + "\n"
                + json.dumps({"id": "doc-2", "embedding": [3.0, 4.0]}) + "\n",
                encoding="utf-8",
            )
            p_id_tsv = Path(tmp) / "id.tsv"
            p_id_tsv.write_text("id\td0\td1\ndoc-1\t1.0\t2.0\ndoc-2\t3.0\t4.0\n", encoding="utf-8")

            for p_conflict in (p_id_jsonl, p_id_tsv):
                with self.subTest(conflict=p_conflict.name):
                    ds_c = load_embeddings(p_conflict)
                    self.assertTrue(ds_c.has_explicit_ids)
                    with self.assertRaises(ValueError) as ctx:
                        apply_item_ids(ds_c, ["sku-1", "sku-2"])
                    self.assertIn("already contains explicit item IDs", str(ctx.exception))


class TestNpyImport(unittest.TestCase):
    def test_load_float32_le_v1(self) -> None:
        rows = [[1.0, -2.5, 0.25], [3.5, 0.0, 4.75]]
        flat = [v for row in rows for v in row]
        raw = _make_npy_bytes(
            descr="<f4",
            shape=(2, 3),
            payload=struct.pack("<6f", *flat),
            version=(1, 0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "emb.npy"
            p.write_bytes(raw)
            ds = load_embeddings(p)
            self.assertEqual(ds.source, "npy:emb.npy")
            self.assertEqual(ds.item_ids, ["item_00000", "item_00001"])
            self.assertEqual(ds.n_items, 2)
            self.assertEqual(ds.dim, 3)
            for r_got, r_exp in zip(ds.vectors, rows):
                for got, exp in zip(r_got, r_exp):
                    self.assertAlmostEqual(got, exp, places=6)

    def test_load_float64_and_big_endian_v2_v3(self) -> None:
        rows = [[1.25, -3.5], [0.125, 9.75]]
        flat = [v for row in rows for v in row]
        with tempfile.TemporaryDirectory() as tmp:
            # float64 LE with header v2.0
            p64 = Path(tmp) / "f64.npy"
            p64.write_bytes(
                _make_npy_bytes(
                    descr="<f8",
                    shape=(2, 2),
                    payload=struct.pack("<4d", *flat),
                    version=(2, 0),
                )
            )
            ds64 = load_embeddings(p64)
            self.assertEqual(ds64.vectors, rows)

            # float32 big-endian with header v2.0
            pbe = Path(tmp) / "be.npy"
            pbe.write_bytes(
                _make_npy_bytes(
                    descr=">f4",
                    shape=(2, 2),
                    payload=struct.pack(">4f", *flat),
                    version=(2, 0),
                )
            )
            dsbe = load_embeddings(pbe)
            self.assertEqual(dsbe.vectors, rows)

            # float64 big-endian with header v3.0
            pv3 = Path(tmp) / "v3.npy"
            pv3.write_bytes(
                _make_npy_bytes(
                    descr=">f8",
                    shape=(2, 2),
                    payload=struct.pack(">4d", *flat),
                    version=(3, 0),
                )
            )
            dsv3 = load_embeddings(pv3)
            self.assertEqual(dsv3.vectors, rows)

    def test_load_integer_and_float16_dtypes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # signed int32 LE
            pi4 = Path(tmp) / "i4.npy"
            pi4.write_bytes(
                _make_npy_bytes(
                    descr="<i4",
                    shape=(2, 2),
                    payload=struct.pack("<4i", -10, 0, 5, 42),
                )
            )
            dsi4 = load_embeddings(pi4)
            self.assertEqual(dsi4.vectors, [[-10.0, 0.0], [5.0, 42.0]])

            # unsigned int8 (|u1)
            pu1 = Path(tmp) / "u1.npy"
            pu1.write_bytes(
                _make_npy_bytes(
                    descr="|u1",
                    shape=(2, 2),
                    payload=struct.pack("<4B", 0, 1, 128, 255),
                )
            )
            dsu1 = load_embeddings(pu1)
            self.assertEqual(dsu1.vectors, [[0.0, 1.0], [128.0, 255.0]])

            # float16 LE (<f2)
            pf2 = Path(tmp) / "f2.npy"
            pf2.write_bytes(
                _make_npy_bytes(
                    descr="<f2",
                    shape=(1, 2),
                    payload=struct.pack("<2e", 1.5, -2.0),
                )
            )
            dsf2 = load_embeddings(pf2)
            self.assertEqual(dsf2.vectors, [[1.5, -2.0]])

    def test_magic_byte_detection_without_npy_extension(self) -> None:
        raw = _make_npy_bytes(
            descr="<f4",
            shape=(2, 2),
            payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "embeddings.bin"
            p.write_bytes(raw)
            ds = load_embeddings(p)
            self.assertEqual(ds.source, "npy:embeddings.bin")
            self.assertEqual(ds.vectors, [[1.0, 2.0], [3.0, 4.0]])

    def test_reject_unsafe_and_malformed_npy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases: list[tuple[str, bytes, str]] = [
                (
                    "object.npy",
                    _make_npy_bytes(descr="|O", shape=(2, 2), payload=b"\x00" * 16),
                    "Object/pickle",
                ),
                (
                    "fortran.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(2, 2),
                        payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
                        fortran_order=True,
                    ),
                    "Fortran-order",
                ),
                (
                    "complex.npy",
                    _make_npy_bytes(descr="<c8", shape=(1, 2), payload=b"\x00" * 16),
                    "Complex",
                ),
                (
                    "structured.npy",
                    _make_npy_bytes(
                        descr=[("a", "<f4"), ("b", "<f4")],
                        shape=(1, 2),
                        payload=b"\x00" * 16,
                    ),
                    "Structured",
                ),
                (
                    "one_d.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(4,),
                        payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
                    ),
                    "2-D",
                ),
                (
                    "three_d.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(1, 2, 2),
                        payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
                    ),
                    "2-D",
                ),
                (
                    "truncated.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(2, 2),
                        payload=struct.pack("<3f", 1.0, 2.0, 3.0),
                    ),
                    "Truncated",
                ),
                (
                    "trailing.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(2, 2),
                        payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0) + b"\x00",
                    ),
                    "Trailing",
                ),
                (
                    "nan.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(1, 2),
                        payload=struct.pack("<2f", 1.0, math.nan),
                    ),
                    "non-finite",
                ),
                (
                    "inf.npy",
                    _make_npy_bytes(
                        descr="<f8",
                        shape=(1, 2),
                        payload=struct.pack("<2d", 1.0, math.inf),
                    ),
                    "non-finite",
                ),
                (
                    "cap_items.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(MAX_ITEMS + 1, 2),
                        payload=b"",
                    ),
                    "MAX_ITEMS",
                ),
                (
                    "cap_dim.npy",
                    _make_npy_bytes(
                        descr="<f4",
                        shape=(2, MAX_DIM + 1),
                        payload=b"",
                    ),
                    "MAX_DIM",
                ),
                (
                    "bad_magic.npy",
                    b"NOT_A_NUMPY_FILE_AT_ALL",
                    "magic",
                ),
                (
                    "bad_version.npy",
                    b"\x93NUMPY\x04\x00\x00\x00\x00\x00",
                    "version",
                ),
            ]

            for filename, raw, expected_substr in cases:
                with self.subTest(case=filename):
                    p = Path(tmp) / filename
                    p.write_bytes(raw)
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn(expected_substr, str(ctx.exception))


class TestItemIds(unittest.TestCase):
    def test_load_txt_one_per_line_and_whitespace_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ids.txt"
            # Mix LF and CRLF; preserve leading/trailing spaces & tabs; UTF-8 characters.
            p.write_bytes("sku-001\r\n sku-002 \n\tsku-003\ncafé-4\n".encode("utf-8"))
            ids = load_item_ids(p)
            self.assertEqual(ids, ["sku-001", " sku-002 ", "\tsku-003", "café-4"])

            # File without trailing newline also loads cleanly.
            p_no_nl = Path(tmp) / "ids_no_nl.txt"
            p_no_nl.write_text("a\nb\nc", encoding="utf-8")
            self.assertEqual(load_item_ids(p_no_nl), ["a", "b", "c"])

    def test_load_json_list_of_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ids.json"
            p.write_text(json.dumps(["doc-1", " doc-2 ", "商品-3"]), encoding="utf-8")
            self.assertEqual(load_item_ids(p), ["doc-1", " doc-2 ", "商品-3"])

    def test_load_txt_rejects_empty_duplicate_non_utf8_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ("empty.txt", b"", "no IDs"),
                ("blank_mid.txt", b"a\n\nb\n", "Empty or whitespace-only"),
                ("blank_end.txt", b"a\nb\n\n", "Empty or whitespace-only"),
                ("ws_only.txt", b"a\n   \nb\n", "Empty or whitespace-only"),
                ("dup.txt", b"a\nb\na\n", "Duplicate"),
                ("bad_utf8.txt", b"a\n\xff\xfe\n", "UTF-8"),
            ]
            for name, raw, expected_substr in cases:
                with self.subTest(case=name):
                    p = Path(tmp) / name
                    p.write_bytes(raw)
                    with self.assertRaises(ValueError) as ctx:
                        load_item_ids(p)
                    self.assertIn(expected_substr, str(ctx.exception))

            # Exceeding MAX_ITEMS cap
            p_cap = Path(tmp) / "over_cap.txt"
            p_cap.write_text(
                "\n".join(f"id_{i}" for i in range(MAX_ITEMS + 1)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_item_ids(p_cap)
            self.assertIn("MAX_ITEMS", str(ctx.exception))

            with self.assertRaises(FileNotFoundError):
                load_item_ids(Path(tmp) / "missing.txt")

    def test_load_json_rejects_non_string_empty_duplicate_and_bad_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ("empty_list.json", "[]", "no IDs"),
                ("dict.json", '{"a": "b"}', "JSON list"),
                ("int_entry.json", '["a", 123]', "Non-string"),
                ("bool_entry.json", '["a", true]', "Non-string"),
                ("null_entry.json", '["a", null]', "Non-string"),
                ("obj_entry.json", '["a", {"id": "b"}]', "Non-string"),
                ("empty_str.json", '["a", ""]', "Empty or whitespace-only"),
                ("ws_str.json", '["a", "   "]', "Empty or whitespace-only"),
                ("dup.json", '["a", "b", "a"]', "Duplicate"),
                ("malformed.json", '["a", ', "Invalid JSON"),
            ]
            for name, raw, expected_substr in cases:
                with self.subTest(case=name):
                    p = Path(tmp) / name
                    p.write_text(raw, encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        load_item_ids(p)
                    self.assertIn(expected_substr, str(ctx.exception))

    def test_apply_item_ids_positional_vs_conflict_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Positional matrix JSON accepts external IDs.
            p_mat = Path(tmp) / "matrix.json"
            p_mat.write_text(json.dumps([[1.0, 2.0], [3.0, 4.0]]), encoding="utf-8")
            ds_mat = load_embeddings(p_mat)
            self.assertFalse(ds_mat.has_explicit_ids)
            ds_labeled = apply_item_ids(ds_mat, ["sku-1", "sku-2"])
            self.assertEqual(ds_labeled.item_ids, ["sku-1", "sku-2"])
            self.assertTrue(ds_labeled.has_explicit_ids)

            # Count mismatch rejected.
            with self.assertRaises(ValueError) as ctx:
                apply_item_ids(ds_mat, ["sku-1"])
            self.assertIn("mismatch", str(ctx.exception))

            # Positional numeric-only CSV accepts external IDs.
            p_num_csv = Path(tmp) / "num.csv"
            p_num_csv.write_text("1.0,2.0\n3.0,4.0\n", encoding="utf-8")
            ds_num_csv = load_embeddings(p_num_csv)
            self.assertFalse(ds_num_csv.has_explicit_ids)
            self.assertEqual(
                apply_item_ids(ds_num_csv, ["sku-1", "sku-2"]).item_ids,
                ["sku-1", "sku-2"],
            )

            # List-of-objects JSON without 'id' key is positional and accepts external IDs.
            p_no_id_obj = Path(tmp) / "no_id.json"
            p_no_id_obj.write_text(
                json.dumps([{"embedding": [1.0, 2.0]}, {"embedding": [3.0, 4.0]}]),
                encoding="utf-8",
            )
            ds_no_id = load_embeddings(p_no_id_obj)
            self.assertFalse(ds_no_id.has_explicit_ids)
            self.assertEqual(
                apply_item_ids(ds_no_id, ["sku-1", "sku-2"]).item_ids,
                ["sku-1", "sku-2"],
            )

            # Inputs with explicit IDs reject --ids conflict.
            p_obj = Path(tmp) / "obj.json"
            p_obj.write_text(
                json.dumps(
                    [
                        {"id": "doc-a", "embedding": [1.0, 2.0]},
                        {"id": "doc-b", "embedding": [3.0, 4.0]},
                    ]
                ),
                encoding="utf-8",
            )
            p_map = Path(tmp) / "map.json"
            p_map.write_text(json.dumps({"doc-a": [1.0, 2.0], "doc-b": [3.0, 4.0]}), encoding="utf-8")
            p_csv = Path(tmp) / "id.csv"
            p_csv.write_text("id,d0,d1\ndoc-a,1.0,2.0\ndoc-b,3.0,4.0\n", encoding="utf-8")

            for p_conflict in (p_obj, p_map, p_csv):
                with self.subTest(conflict=p_conflict.name):
                    ds_c = load_embeddings(p_conflict)
                    self.assertTrue(ds_c.has_explicit_ids)
                    with self.assertRaises(ValueError) as ctx:
                        apply_item_ids(ds_c, ["sku-1", "sku-2"])
                    self.assertIn("already contains explicit item IDs", str(ctx.exception))


def _make_unicode_npy_bytes(strings: list[str], *, width: int, endian: str = "<") -> bytes:
    codec = "utf-32-le" if endian == "<" else "utf-32-be"
    payload = b"".join(s.ljust(width, "\x00").encode(codec) for s in strings)
    return _make_npy_bytes(descr=f"{endian}U{width}", shape=(len(strings),), payload=payload)


def _make_bytes_npy_bytes(items: list[bytes], *, width: int) -> bytes:
    payload = b"".join(b.ljust(width, b"\x00") for b in items)
    return _make_npy_bytes(descr=f"|S{width}", shape=(len(items),), payload=payload)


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


class TestNpzImport(unittest.TestCase):
    def test_load_embeddings_npz_happy_paths(self) -> None:
        emb_raw = _make_npy_bytes(
            descr="<f4",
            shape=(3, 2),
            payload=struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        )
        codes_raw = _make_npy_bytes(
            descr="<i4",
            shape=(3, 2),
            payload=struct.pack("<6i", 0, 1, 1, 0, 2, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            # STORED primary embeddings.npy (positional)
            p_stored = _write_npz(
                Path(tmp) / "emb_stored.npz",
                [("embeddings.npy", emb_raw)],
                compression=zipfile.ZIP_STORED,
            )
            ds = load_embeddings(p_stored)
            self.assertEqual(ds.source, "npz:emb_stored.npz")
            self.assertFalse(ds.has_explicit_ids)
            self.assertEqual(ds.item_ids, ["item_00000", "item_00001", "item_00002"])
            self.assertEqual(ds.vectors, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            # Positional .npz accepts apply_item_ids
            labeled = apply_item_ids(ds, ["sku-a", "sku-b", "sku-c"])
            self.assertEqual(labeled.item_ids, ["sku-a", "sku-b", "sku-c"])
            self.assertTrue(labeled.has_explicit_ids)

            # DEFLATED single-member fallback (arr_0.npy)
            p_single = _write_npz(
                Path(tmp) / "single.npz",
                [("arr_0.npy", emb_raw)],
                compression=zipfile.ZIP_DEFLATED,
            )
            ds_single = load_embeddings(p_single)
            self.assertEqual(ds_single.source, "npz:single.npz")
            self.assertFalse(ds_single.has_explicit_ids)
            self.assertEqual(ds_single.vectors, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

            # Single non-ids member fallback with optional ids.npy (arr_0.npy + ids.npy)
            ids_u_le = _make_unicode_npy_bytes(["doc-1", "café", "doc-3"], width=6, endian="<")
            p_single_ids = _write_npz(
                Path(tmp) / "single_with_ids.npz",
                [("arr_0.npy", emb_raw), ("ids.npy", ids_u_le)],
                compression=zipfile.ZIP_DEFLATED,
            )
            ds_single_ids = load_embeddings(p_single_ids)
            self.assertEqual(ds_single_ids.source, "npz:single_with_ids.npz")
            self.assertTrue(ds_single_ids.has_explicit_ids)
            self.assertEqual(ds_single_ids.item_ids, ["doc-1", "café", "doc-3"])
            self.assertEqual(ds_single_ids.vectors, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            with self.assertRaises(ValueError) as ctx:
                apply_item_ids(ds_single_ids, ["x", "y", "z"])
            self.assertIn("already contains explicit item IDs", str(ctx.exception))

            # embeddings.npy + Unicode <U ids.npy (+ extra .npy member codes.npy)
            p_u = _write_npz(
                Path(tmp) / "with_u_ids.npz",
                [("embeddings.npy", emb_raw), ("ids.npy", ids_u_le), ("codes.npy", codes_raw)],
                compression=zipfile.ZIP_DEFLATED,
            )
            ds_u = load_embeddings(p_u)
            self.assertTrue(ds_u.has_explicit_ids)
            self.assertEqual(ds_u.item_ids, ["doc-1", "café", "doc-3"])
            # Explicit ids.npy inside .npz rejects apply_item_ids conflict
            with self.assertRaises(ValueError) as ctx:
                apply_item_ids(ds_u, ["x", "y", "z"])
            self.assertIn("already contains explicit item IDs", str(ctx.exception))

            # Big-endian Unicode >U ids.npy and fixed-width UTF-8 bytes |S ids.npy
            ids_u_be = _make_unicode_npy_bytes(["a", "b", "c"], width=4, endian=">")
            p_be = _write_npz(
                Path(tmp) / "with_be_u.npz",
                [("embeddings.npy", emb_raw), ("ids.npy", ids_u_be)],
            )
            self.assertEqual(load_embeddings(p_be).item_ids, ["a", "b", "c"])

            ids_s = _make_bytes_npy_bytes([b"sku-1", "café".encode("utf-8"), b"sku-3"], width=8)
            p_s = _write_npz(
                Path(tmp) / "with_s_ids.npz",
                [("embeddings.npy", emb_raw), ("ids.npy", ids_s)],
            )
            self.assertEqual(load_embeddings(p_s).item_ids, ["sku-1", "café", "sku-3"])

    def test_reject_missing_ambiguous_and_extra_non_npy_members(self) -> None:
        emb_raw = _make_npy_bytes(
            descr="<f4", shape=(2, 2), payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        )
        ids_raw = _make_unicode_npy_bytes(["a", "b"], width=4)
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ("empty.npz", [], "Empty .npz"),
                ("only_ids.npz", [("ids.npy", ids_raw)], "contains only 'ids.npy'"),
                ("ambiguous.npz", [("a.npy", emb_raw), ("b.npy", emb_raw)], "Ambiguous"),
                (
                    "ambiguous_with_ids.npz",
                    [("a.npy", emb_raw), ("b.npy", emb_raw), ("ids.npy", ids_raw)],
                    "Ambiguous",
                ),
                ("extra_txt.npz", [("embeddings.npy", emb_raw), ("readme.txt", b"hi")], "non-.npy"),
                ("dot_npy.npz", [(".npy", emb_raw)], "non-.npy"),
            ]
            for filename, members, expected_substr in cases:
                with self.subTest(case=filename):
                    p = _write_npz(Path(tmp) / filename, members)
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn(expected_substr, str(ctx.exception))

    def test_reject_unsafe_names_duplicates_compression_and_encryption(self) -> None:
        emb_raw = _make_npy_bytes(
            descr="<f4", shape=(2, 2), payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            unsafe_cases = [
                ("abs.npz", "/embeddings.npy", "absolute"),
                ("parent.npz", "../embeddings.npy", "parent-directory"),
                ("nested_parent.npz", "a/../embeddings.npy", "parent-directory"),
                ("backslash.npz", r"dir\embeddings.npy", "backslash"),
                ("nested.npz", "sub/embeddings.npy", "nested"),
                ("drive.npz", "C:embeddings.npy", "drive-qualified"),
                ("dir_entry.npz", "dir/", "directory"),
            ]
            for filename, member_name, expected_substr in unsafe_cases:
                with self.subTest(case=filename):
                    p = _write_npz(Path(tmp) / filename, [(member_name, emb_raw)])
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn(expected_substr, str(ctx.exception))

            # Duplicate member name
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                p_dup = _write_npz(
                    Path(tmp) / "dup.npz",
                    [("embeddings.npy", emb_raw), ("embeddings.npy", emb_raw)],
                )
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_dup)
            self.assertIn("Duplicate member", str(ctx.exception))

            # Unsupported compression method (e.g., BZIP2 = 12)
            p_comp = Path(tmp) / "bzip2.npz"
            with zipfile.ZipFile(p_comp, "w", compression=zipfile.ZIP_BZIP2) as zf:
                zf.writestr("embeddings.npy", emb_raw)
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_comp)
            self.assertIn("Unsupported compression", str(ctx.exception))

            # Encrypted flag set on ZipInfo
            p_enc = _write_npz(Path(tmp) / "enc.npz", [("embeddings.npy", emb_raw)])
            with mock.patch.object(
                zipfile.ZipFile,
                "infolist",
                autospec=True,
                side_effect=lambda self_zf: [
                    setattr(info, "flag_bits", info.flag_bits | 0x1) or info
                    for info in zipfile.ZipFile.infolist.__wrapped__(self_zf)  # type: ignore[attr-defined]
                ]
                if hasattr(zipfile.ZipFile.infolist, "__wrapped__")
                else [
                    type(
                        "FakeInfo",
                        (),
                        {
                            "filename": "embeddings.npy",
                            "is_dir": lambda self_: False,
                            "flag_bits": 0x1,
                            "compress_type": zipfile.ZIP_STORED,
                            "file_size": len(emb_raw),
                        },
                    )()
                ],
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_embeddings(p_enc)
                self.assertIn("Encrypted member", str(ctx.exception))

    def test_reject_member_count_and_size_caps_including_bounded_read(self) -> None:
        emb_raw = _make_npy_bytes(
            descr="<f4", shape=(2, 2), payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Excessive member count
            p_many = _write_npz(
                Path(tmp) / "many.npz",
                [("embeddings.npy", emb_raw)] + [(f"extra_{i}.npy", emb_raw) for i in range(4)],
            )
            with mock.patch.object(data, "MAX_NPZ_MEMBERS", 3):
                with self.assertRaises(ValueError) as ctx:
                    load_embeddings(p_many)
                self.assertIn("MAX_NPZ_MEMBERS=3", str(ctx.exception))

            # Declared individual size cap
            p_one = _write_npz(Path(tmp) / "one.npz", [("embeddings.npy", emb_raw)])
            with mock.patch.object(data, "MAX_NPZ_MEMBER_BYTES", len(emb_raw) - 1):
                with self.assertRaises(ValueError) as ctx:
                    load_embeddings(p_one)
                self.assertIn("MAX_NPZ_MEMBER_BYTES", str(ctx.exception))

            # Declared total size cap
            ids_raw = _make_unicode_npy_bytes(["a", "b"], width=4)
            p_two = _write_npz(
                Path(tmp) / "two.npz",
                [("embeddings.npy", emb_raw), ("ids.npy", ids_raw)],
            )
            with mock.patch.object(
                data, "MAX_NPZ_TOTAL_BYTES", len(emb_raw) + len(ids_raw) - 1
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_embeddings(p_two)
                self.assertIn("MAX_NPZ_TOTAL_BYTES", str(ctx.exception))

            # Bounded read guards against spoofed info.file_size (zip bomb)
            p_bomb = _write_npz(
                Path(tmp) / "bomb.npz",
                [("embeddings.npy", b"\x00" * 4096)],
                compression=zipfile.ZIP_DEFLATED,
            )
            with zipfile.ZipFile(p_bomb, "r") as zf:
                info = zf.infolist()[0]
                with self.assertRaises(ValueError) as ctx:
                    data._read_zip_member_bounded(
                        zf, info, max_bytes=128, archive_name="bomb.npz"
                    )
                self.assertIn("exceeds uncompressed size cap", str(ctx.exception))

            # MAX_ITEMS and MAX_DIM enforced inside .npz
            p_cap = _write_npz(
                Path(tmp) / "cap_items.npz",
                [("embeddings.npy", _make_npy_bytes(descr="<f4", shape=(MAX_ITEMS + 1, 2), payload=b""))],
            )
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_cap)
            self.assertIn("MAX_ITEMS", str(ctx.exception))

    def test_reject_object_pickle_corrupt_zip_and_bad_ids_npy(self) -> None:
        emb_raw = _make_npy_bytes(
            descr="<f4", shape=(2, 2), payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                (
                    "obj_emb.npz",
                    [("embeddings.npy", _make_npy_bytes(descr="|O", shape=(2, 2), payload=b"\x00" * 16))],
                    "Object/pickle",
                ),
                (
                    "obj_ids.npz",
                    [
                        ("embeddings.npy", emb_raw),
                        ("ids.npy", _make_npy_bytes(descr="|O", shape=(2,), payload=b"\x00" * 16)),
                    ],
                    "Object/pickle",
                ),
                (
                    "int_ids.npz",
                    [
                        ("embeddings.npy", emb_raw),
                        ("ids.npy", _make_npy_bytes(descr="<i4", shape=(2,), payload=struct.pack("<2i", 1, 2))),
                    ],
                    "Unsupported .npy dtype",
                ),
                (
                    "2d_ids.npz",
                    [
                        ("embeddings.npy", emb_raw),
                        ("ids.npy", _make_npy_bytes(descr="<U2", shape=(2, 1), payload="ab".encode("utf-32-le") * 2)),
                    ],
                    "1-D",
                ),
                (
                    "mismatch_ids.npz",
                    [("embeddings.npy", emb_raw), ("ids.npy", _make_unicode_npy_bytes(["a"], width=4))],
                    "mismatch",
                ),
                (
                    "dup_ids.npz",
                    [("embeddings.npy", emb_raw), ("ids.npy", _make_unicode_npy_bytes(["a", "a"], width=4))],
                    "Duplicate",
                ),
                (
                    "empty_id.npz",
                    [("embeddings.npy", emb_raw), ("ids.npy", _make_unicode_npy_bytes(["a", "   "], width=4))],
                    "Empty or whitespace-only",
                ),
                (
                    "nul_id.npz",
                    [("embeddings.npy", emb_raw), ("ids.npy", _make_unicode_npy_bytes(["a\x00b", "c"], width=4))],
                    "embedded NUL",
                ),
                (
                    "bad_utf8_ids.npz",
                    [("embeddings.npy", emb_raw), ("ids.npy", _make_bytes_npy_bytes([b"ok", b"\xff\xfe"], width=4))],
                    "UTF-8",
                ),
                (
                    "truncated_npy_in_zip.npz",
                    [("embeddings.npy", emb_raw[:-4])],
                    "Truncated .npy",
                ),
            ]
            for filename, members, expected_substr in cases:
                with self.subTest(case=filename):
                    p = _write_npz(Path(tmp) / filename, members)
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn(expected_substr, str(ctx.exception))

            # Corrupt / truncated zip file
            p_bad = Path(tmp) / "corrupt.npz"
            p_bad.write_bytes(b"PK\x03\x04not_a_valid_zip")
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_bad)
            self.assertIn("Invalid or corrupt .npz", str(ctx.exception))


class TestGzipEmbeddingImport(unittest.TestCase):
    def test_gzip_vs_plain_parity_all_supported_formats(self) -> None:
        cases: list[tuple[str, str, str, bool]] = [
            (
                "objs.json",
                json.dumps(
                    [
                        {"id": "doc-a", "embedding": [1.0, 2.0, 3.0]},
                        {"id": "doc-b", "embedding": [4.0, 5.0, 6.0]},
                    ]
                ),
                "json.gz:objs.json.gz",
                True,
            ),
            (
                "matrix.json",
                json.dumps([[0.1, 0.2], [0.3, 0.4]]),
                "json.gz:matrix.json.gz",
                False,
            ),
            (
                "objs.jsonl",
                json.dumps({"id": "doc-a", "embedding": [1.0, 2.0]}) + "\n"
                + json.dumps({"id": "doc-b", "vector": [3.0, 4.0]}) + "\n",
                "jsonl.gz:objs.jsonl.gz",
                True,
            ),
            (
                "vecs.ndjson",
                "\n[0.5, -0.5]\n[1.5, 2.5]\n",
                "jsonl.gz:vecs.ndjson.gz",
                False,
            ),
            (
                "items.csv",
                "id,d0,d1\nitem_a,1.0,-1.0\nitem_b,0.5,0.5\n",
                "csv.gz:items.csv.gz",
                True,
            ),
            (
                "raw.csv",
                "1.0,2.0\n3.0,4.0\n",
                "csv.gz:raw.csv.gz",
                False,
            ),
            (
                "items.tsv",
                "id\td0\td1\nitem_a\t1.0\t-1.0\nitem_b\t0.5\t0.5\n",
                "tsv.gz:items.tsv.gz",
                True,
            ),
            (
                "raw.tsv",
                "1.0\t2.0\n3.0\t4.0\n",
                "tsv.gz:raw.tsv.gz",
                False,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for plain_name, content, expected_source, expected_explicit in cases:
                with self.subTest(case=plain_name):
                    p_plain = Path(tmp) / plain_name
                    p_gz = Path(tmp) / f"{plain_name}.gz"
                    p_plain.write_text(content, encoding="utf-8")
                    p_gz.write_bytes(gzip.compress(content.encode("utf-8")))

                    ds_plain = load_embeddings(p_plain)
                    ds_gz = load_embeddings(p_gz)

                    self.assertEqual(ds_gz.item_ids, ds_plain.item_ids)
                    self.assertEqual(ds_gz.vectors, ds_plain.vectors)
                    self.assertEqual(ds_gz.has_explicit_ids, ds_plain.has_explicit_ids)
                    self.assertEqual(ds_gz.has_explicit_ids, expected_explicit)
                    self.assertEqual(ds_gz.source, expected_source)

                    if expected_explicit:
                        with self.assertRaises(ValueError):
                            apply_item_ids(ds_gz, ["x1", "x2"])
                    else:
                        ds_with_ids = apply_item_ids(ds_gz, ["sku-1", "sku-2"])
                        self.assertEqual(ds_with_ids.item_ids, ["sku-1", "sku-2"])
                        self.assertTrue(ds_with_ids.has_explicit_ids)
                        self.assertEqual(ds_with_ids.source, expected_source)

    def test_reject_corrupt_truncated_empty_dir_and_non_utf8_gzip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Corrupt bytes
            p_corrupt = Path(tmp) / "corrupt.json.gz"
            p_corrupt.write_bytes(b"not-a-gzip-stream")
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_corrupt)
            self.assertIn("Invalid, corrupt, or truncated gzip embeddings file", str(ctx.exception))

            # Truncated gzip stream
            valid_gz = gzip.compress(b'[{"id": "a", "embedding": [1.0, 2.0]}]')
            p_trunc = Path(tmp) / "trunc.json.gz"
            p_trunc.write_bytes(valid_gz[:-6])
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_trunc)
            self.assertIn("Invalid, corrupt, or truncated gzip embeddings file", str(ctx.exception))

            # 0-byte file
            p_zero = Path(tmp) / "empty.jsonl.gz"
            p_zero.write_bytes(b"")
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_zero)
            self.assertIn("0 bytes", str(ctx.exception))

            # Non-UTF-8 decompressed payload
            p_bad_utf8 = Path(tmp) / "bad_utf8.csv.gz"
            p_bad_utf8.write_bytes(gzip.compress(b"id,d0\n\xff\xfe,1.0\n"))
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_bad_utf8)
            self.assertIn("not valid UTF-8", str(ctx.exception))

            # Directory named *.json.gz
            p_dir = Path(tmp) / "dir.json.gz"
            p_dir.mkdir()
            with self.assertRaises(ValueError) as ctx:
                load_embeddings(p_dir)
            self.assertIn("directory", str(ctx.exception))

    def test_gzip_decompressed_size_cap(self) -> None:
        self.assertEqual(data.MAX_GZIP_DECOMPRESSED_BYTES, 256 * 1024 * 1024)
        payload = b"id,d0,d1\na,1.0,2.0\nb,3.0,4.0\n"
        payload_len = len(payload)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "capped.csv.gz"
            p.write_bytes(gzip.compress(payload))

            with mock.patch.object(data, "MAX_GZIP_DECOMPRESSED_BYTES", payload_len):
                ds = load_embeddings(p)
                self.assertEqual(ds.n_items, 2)
                self.assertEqual(ds.source, "csv.gz:capped.csv.gz")

            with mock.patch.object(data, "MAX_GZIP_DECOMPRESSED_BYTES", payload_len - 1):
                with self.assertRaises(ValueError) as ctx:
                    load_embeddings(p)
                self.assertIn(
                    f"MAX_GZIP_DECOMPRESSED_BYTES={payload_len - 1}",
                    str(ctx.exception),
                )

    def test_reject_unsupported_gz_double_extensions(self) -> None:
        npy_bytes = _make_npy_bytes(
            descr="<f4", shape=(2, 2), payload=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, raw in (
                ("vecs.npy.gz", gzip.compress(npy_bytes)),
                ("raw_magic.npy.gz", npy_bytes),
                ("vecs.npz.gz", gzip.compress(b"dummy")),
                ("vecs.txt.gz", gzip.compress(b"1.0,2.0\n")),
                ("vecs.gz", gzip.compress(b"[[1.0, 2.0]]")),
            ):
                with self.subTest(name=name):
                    p = Path(tmp) / name
                    p.write_bytes(raw)
                    with self.assertRaises(ValueError) as ctx:
                        load_embeddings(p)
                    self.assertIn("Unsupported gzipped embeddings file extension", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
