"""Tests for synthetic embedding generation and JSON/CSV import."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sid_doctor.data import (
    MAX_CLUSTERS,
    MAX_DIM,
    MAX_ITEMS,
    generate_synthetic_embeddings,
    load_embeddings,
)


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


if __name__ == "__main__":
    unittest.main()
