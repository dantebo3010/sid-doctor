"""Tests for synthetic embedding generation and JSON/JSONL/CSV/TSV/NPY import."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
