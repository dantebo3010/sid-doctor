"""Unit and CLI tests for versioned codebook export, strict loading, and encoding."""

from __future__ import annotations

import copy
import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from sid_doctor import (
    CODEBOOKS_FORMAT,
    CODEBOOKS_FORMAT_VERSION,
    CODEBOOKS_HONESTY_CAVEAT,
    MAX_CODEBOOK_DIM,
    MAX_CODEBOOK_LEVELS,
    MAX_CODEBOOK_SIZE,
    CodebookModel,
    Dataset,
    ProductQuantizationTokenizer,
    RKMeansTokenizer,
    RandomCodeTokenizer,
    TokenizationResult,
    codebooks_from_dict,
    codebooks_from_result,
    codebooks_to_dict,
    encode,
    export_codebooks_json,
    generate_synthetic_embeddings,
    load_codebooks,
    load_sids,
    serialize_codebooks,
    subspace_slices,
    validate_codebooks_output_path,
)
from sid_doctor import cli
from sid_doctor.cli import main


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


def _write_npy_f64_2d(path: Path, rows: list[list[float]]) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    header_dict = (
        f"{{'descr': '<f8', 'fortran_order': False, 'shape': ({n_rows}, {n_cols}), }}"
    )
    header_bytes = header_dict.encode("latin1")
    preamble_len = 10
    pad_len = (64 - ((preamble_len + len(header_bytes) + 1) % 64)) % 64
    header = header_bytes + (b" " * pad_len) + b"\n"
    payload = b"".join(struct.pack(f"<{n_cols}d", *row) for row in rows)
    path.write_bytes(
        b"\x93NUMPY" + bytes([1, 0]) + struct.pack("<H", len(header)) + header + payload
    )


class TestCodebooksRoundTripAndEncoding(unittest.TestCase):
    def test_rkmeans_round_trip_and_training_reproduction(self) -> None:
        ds = generate_synthetic_embeddings(
            n_items=300, dim=16, n_clusters=8, cluster_std=0.45, skew=0.9, seed=42
        )
        tok = RKMeansTokenizer(levels=3, codebook_size=12, max_iter=20, seed=42)
        res = tok.fit_transform(ds)

        with tempfile.TemporaryDirectory() as tmp:
            cb_path = Path(tmp) / "rkmeans.json"
            export_codebooks_json(res, cb_path)
            raw = json.loads(cb_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["format"], CODEBOOKS_FORMAT)
            self.assertEqual(raw["version"], CODEBOOKS_FORMAT_VERSION)
            self.assertEqual(raw["tokenizer"], "rkmeans")
            self.assertEqual(raw["levels"], 3)
            self.assertEqual(raw["codebook_size"], 12)
            self.assertEqual(raw["dim"], 16)
            self.assertIs(raw["balanced"], False)

            loaded = load_codebooks(cb_path)

        self.assertEqual(loaded.tokenizer, "rkmeans")
        self.assertEqual(loaded.levels, 3)
        self.assertEqual(loaded.codebook_size, 12)
        self.assertEqual(loaded.dim, 16)
        self.assertFalse(loaded.balanced)
        self.assertEqual(loaded.codebooks, res.codebooks)

        encoded = encode(loaded, ds)
        self.assertEqual(encoded.item_ids, res.item_ids)
        self.assertEqual(encoded.levels, 3)
        # Base codes only (length L, no collision suffix), reproducing fitted base codes.
        self.assertEqual(encoded.codes, res.base_codes)

    def test_pq_round_trip_subspace_widths_and_training_reproduction(self) -> None:
        ds = generate_synthetic_embeddings(
            n_items=120, dim=16, n_clusters=6, cluster_std=0.4, skew=0.0, seed=11
        )
        tok = ProductQuantizationTokenizer(levels=3, codebook_size=8, max_iter=20, seed=11)
        res = tok.fit_transform(ds)
        expected_widths = [end - start for start, end in subspace_slices(16, 3)]
        self.assertEqual(expected_widths, [6, 5, 5])

        with tempfile.TemporaryDirectory() as tmp:
            cb_path = Path(tmp) / "pq.json"
            export_codebooks_json(res, cb_path)
            raw = json.loads(cb_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["format"], CODEBOOKS_FORMAT)
            self.assertEqual(raw["version"], CODEBOOKS_FORMAT_VERSION)
            self.assertEqual(raw["tokenizer"], "pq")
            self.assertNotIn("balanced", raw)
            actual_widths = [len(lvl[0]) for lvl in raw["codebooks"]]
            self.assertEqual(actual_widths, [6, 5, 5])

            loaded = load_codebooks(cb_path)

        self.assertEqual(loaded.tokenizer, "pq")
        self.assertFalse(loaded.balanced)
        self.assertEqual(loaded.dim, 16)
        self.assertEqual(loaded.codebooks, res.codebooks)

        encoded = encode(loaded, ds)
        self.assertEqual(encoded.item_ids, res.item_ids)
        self.assertEqual(encoded.levels, 3)
        self.assertEqual(encoded.codes, res.base_codes)

    def test_balanced_rkmeans_exports_flag_and_does_not_claim_reproduction(self) -> None:
        ds = generate_synthetic_embeddings(
            n_items=300, dim=16, n_clusters=8, cluster_std=0.45, skew=0.9, seed=42
        )
        tok = RKMeansTokenizer(
            levels=3, codebook_size=12, max_iter=20, seed=42, balanced=True
        )
        res = tok.fit_transform(ds)

        with tempfile.TemporaryDirectory() as tmp:
            cb_path = Path(tmp) / "rkmeans_bal.json"
            export_codebooks_json(res, cb_path)
            loaded = load_codebooks(cb_path)

        self.assertTrue(loaded.balanced)
        encoded = encode(loaded, ds)
        self.assertEqual(encoded.n_items, ds.n_items)
        self.assertEqual(encoded.levels, 3)
        # Nearest-centroid encode does not enforce training capacity constraints (ceil(n/k))
        # and legitimately differs from capacity-constrained training assignments.
        self.assertNotEqual(encoded.codes, res.base_codes)

    def test_non_converged_max_iter_one_training_encode_differs_and_caveat_documented(
        self,
    ) -> None:
        ds = generate_synthetic_embeddings(
            n_items=60, dim=16, n_clusters=6, cluster_std=0.45, skew=0.9, seed=42
        )
        for tok in (
            RKMeansTokenizer(levels=3, codebook_size=8, max_iter=1, seed=42),
            ProductQuantizationTokenizer(levels=3, codebook_size=8, max_iter=1, seed=42),
        ):
            with self.subTest(tokenizer=type(tok).__name__):
                res = tok.fit_transform(ds)
                encoded = encode(codebooks_from_result(res), ds)
                self.assertEqual(encoded.n_items, ds.n_items)
                # Lloyd iterations stopped at max_iter=1 after updating centroids, so
                # nearest-centroid encoding with final codebooks differs from fitted base codes.
                self.assertNotEqual(encoded.codes, res.base_codes)

        self.assertIn("max_iter", CODEBOOKS_HONESTY_CAVEAT)
        self.assertIn("balanced", CODEBOOKS_HONESTY_CAVEAT.lower())

    def test_deterministic_tie_breaking_lowest_centroid_index(self) -> None:
        # RK-Means tie-breaking: equidistant centroids 0 (-1, 0) and 1 (+1, 0),
        # plus identical centroids at indices 1 and 2.
        rk_model = CodebookModel(
            tokenizer="rkmeans",
            levels=2,
            codebook_size=3,
            dim=2,
            balanced=False,
            codebooks=[
                [[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
                [[0.0, -2.0], [0.0, 2.0], [0.0, 2.0]],
            ],
        )
        ds = Dataset(
            item_ids=["tie_0_1", "tie_1_2"],
            vectors=[
                [0.0, 0.0],   # L0: equidistant to 0 and 1 -> picks 0 -> res=(1, 0); L1: equidistant to 0 and 1 -> picks 0
                [2.0, 3.0],   # L0: closest to 1 and 2 (tie) -> picks 1 -> res=(1, 3); L1: closest to 1 and 2 (tie) -> picks 1
            ],
            source="test",
            has_explicit_ids=True,
        )
        encoded_rk = encode(rk_model, ds)
        self.assertEqual(encoded_rk.codes, [(0, 0), (1, 1)])

        # PQ tie-breaking with uneven subspace widths (dim=5, levels=3 -> [2, 2, 1]).
        pq_model = CodebookModel(
            tokenizer="pq",
            levels=3,
            codebook_size=3,
            dim=5,
            balanced=False,
            codebooks=[
                [[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [2.0, 0.0], [2.0, 0.0]],
                [[-5.0], [5.0], [5.0]],
            ],
        )
        ds_pq = Dataset(
            item_ids=["a", "b"],
            vectors=[
                [0.0, 0.0, 1.0, 0.0, 0.0],   # L0 tie 0/1 -> 0; L1 tie 0/1 -> 0; L2 tie 0/1 -> 0
                [3.0, 0.0, 4.0, 0.0, 6.0],   # L0 tie 1/2 -> 1; L1 tie 1/2 -> 1; L2 tie 1/2 -> 1
            ],
            source="test",
            has_explicit_ids=True,
        )
        encoded_pq = encode(pq_model, ds_pq)
        self.assertEqual(encoded_pq.codes, [(0, 0, 0), (1, 1, 1)])

    def test_rkmeans_sequential_residual_encoding_hand_computed(self) -> None:
        model = CodebookModel(
            tokenizer="rkmeans",
            levels=2,
            codebook_size=2,
            dim=2,
            balanced=False,
            codebooks=[
                [[0.0, 0.0], [10.0, 0.0]],
                [[0.0, 0.0], [0.0, 3.0]],
            ],
        )
        ds = Dataset(
            item_ids=["x0", "x1"],
            vectors=[[9.5, 2.8], [0.2, 0.1]],
            source="test",
            has_explicit_ids=True,
        )
        # x0: L0->1 (10,0), residual=(-0.5, 2.8), L1->1 (0,3) => (1, 1)
        # x1: L0->0 (0,0), residual=(0.2, 0.1), L1->0 (0,0) => (0, 0)
        encoded = encode(model, ds)
        self.assertEqual(encoded.codes, [(1, 1), (0, 0)])

    def test_random_tokenizer_and_empty_codebooks_rejected(self) -> None:
        ds = generate_synthetic_embeddings(n_items=20, dim=4, n_clusters=2, seed=1)
        rand_res = RandomCodeTokenizer(levels=2, codebook_size=4, seed=1).fit_transform(ds)
        with self.assertRaises(ValueError):
            codebooks_from_result(rand_res)
        with self.assertRaises(ValueError):
            codebooks_to_dict(rand_res)

        empty_rk = TokenizationResult(
            item_ids=["a"],
            base_codes=[(0, 0)],
            full_codes=[(0, 0, 0)],
            codebooks=[],
            level_mse=[],
            initial_mse=0.0,
            levels=2,
            codebook_size=2,
            source="test",
            tokenizer="rkmeans",
        )
        with self.assertRaises(ValueError):
            codebooks_from_result(empty_rk)

    def test_dim_mismatch_rejected(self) -> None:
        ds_train = generate_synthetic_embeddings(n_items=24, dim=8, n_clusters=3, seed=5)
        res = RKMeansTokenizer(levels=2, codebook_size=4, seed=5).fit_transform(ds_train)
        model = codebooks_from_result(res)

        ds_wrong = generate_synthetic_embeddings(n_items=10, dim=6, n_clusters=2, seed=5)
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            encode(model, ds_wrong)


class TestCodebooksValidationAndErrors(unittest.TestCase):
    def _valid_rkmeans_dict(self) -> dict:
        ds = generate_synthetic_embeddings(n_items=20, dim=6, n_clusters=2, seed=3)
        res = RKMeansTokenizer(levels=2, codebook_size=3, seed=3).fit_transform(ds)
        return codebooks_to_dict(res)

    def _valid_pq_dict(self) -> dict:
        ds = generate_synthetic_embeddings(n_items=20, dim=5, n_clusters=2, seed=3)
        res = ProductQuantizationTokenizer(levels=3, codebook_size=2, seed=3).fit_transform(ds)
        return codebooks_to_dict(res)

    def test_format_and_version_rejection(self) -> None:
        base = self._valid_rkmeans_dict()
        for mut in [
            {"format": "wrong"},
            {"format": 123},
            {"version": 2},
            {"version": 0},
            {"version": True},
            {"version": 1.0},
            {"version": "1"},
        ]:
            bad = copy.deepcopy(base)
            bad.update(mut)
            with self.subTest(mut=mut):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad)

    def test_tokenizer_balanced_missing_and_extra_keys_rejected(self) -> None:
        rk = self._valid_rkmeans_dict()
        for mut in [
            {"tokenizer": "random"},
            {"tokenizer": "vq"},
            {"balanced": 0},
            {"balanced": 1},
            {"balanced": "false"},
            {"extra_field": 1},
        ]:
            bad = copy.deepcopy(rk)
            bad.update(mut)
            with self.subTest(mut=mut):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad)

        # Missing required key
        for missing_key in ("format", "version", "tokenizer", "levels", "codebook_size", "dim", "balanced", "codebooks"):
            bad = copy.deepcopy(rk)
            del bad[missing_key]
            with self.subTest(missing_key=missing_key):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad)

        # PQ rejects "balanced" field (inapplicable)
        pq = self._valid_pq_dict()
        for bal_val in (False, True):
            bad_pq = copy.deepcopy(pq)
            bad_pq["balanced"] = bal_val
            with self.subTest(pq_balanced=bal_val):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad_pq)

        # Direct CodebookModel with pq + balanced=True rejected on serialize/encode
        bad_model = CodebookModel(
            tokenizer="pq",
            levels=2,
            codebook_size=2,
            dim=4,
            balanced=True,
            codebooks=[[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]]],
        )
        with self.assertRaises(ValueError):
            codebooks_to_dict(bad_model)

    def test_booleans_where_ints_or_floats_expected_rejected(self) -> None:
        base = self._valid_rkmeans_dict()
        for field in ("levels", "codebook_size", "dim"):
            bad = copy.deepcopy(base)
            bad[field] = True
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad)

        bad_coord = copy.deepcopy(base)
        bad_coord["codebooks"][0][0][0] = True
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_coord)

        bad_coord2 = copy.deepcopy(base)
        bad_coord2["codebooks"][0][0][0] = False
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_coord2)

    def test_non_finite_values_and_json_constants_rejected(self) -> None:
        base = self._valid_rkmeans_dict()
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad = copy.deepcopy(base)
            bad["codebooks"][0][0][0] = bad_val
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad)

        # Raw JSON with NaN / Infinity / -Infinity constants
        with tempfile.TemporaryDirectory() as tmp:
            for const in ("NaN", "Infinity", "-Infinity"):
                raw_text = serialize_codebooks(codebooks_from_dict(base))
                # Replace first numeric coordinate in codebooks
                idx = raw_text.index('"codebooks"')
                prefix = raw_text[:idx]
                suffix = raw_text[idx:]
                # Replace the first decimal number in suffix
                import re

                patched = prefix + re.sub(r"-?\d+\.\d+", const, suffix, count=1)
                p = Path(tmp) / f"bad_{const}.json"
                p.write_text(patched, encoding="utf-8")
                with self.subTest(const=const):
                    with self.assertRaisesRegex(ValueError, "Non-finite"):
                        load_codebooks(p)

    def test_duplicate_json_keys_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dup.json"
            p.write_text(
                '{"format": "sid-doctor.codebooks", "version": 1, "version": 1}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate JSON object key"):
                load_codebooks(p)

    def test_shape_and_caps_rejection(self) -> None:
        rk = self._valid_rkmeans_dict()

        # Wrong level count
        bad_levels = copy.deepcopy(rk)
        bad_levels["codebooks"].pop()
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_levels)

        # Wrong K at level 1
        bad_k = copy.deepcopy(rk)
        bad_k["codebooks"][1].pop()
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_k)

        # Wrong centroid width for RK-Means
        bad_w = copy.deepcopy(rk)
        bad_w["codebooks"][0][0].pop()
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_w)

        # Wrong centroid width for PQ uneven subspace (dim=5, levels=3 -> [2, 2, 1])
        pq = self._valid_pq_dict()
        bad_pq_w = copy.deepcopy(pq)
        bad_pq_w["codebooks"][2][0].append(0.0)  # level 2 expects width 1, not 2
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_pq_w)

        # Caps
        for field, val in [
            ("levels", 0),
            ("levels", MAX_CODEBOOK_LEVELS + 1),
            ("codebook_size", 1),
            ("codebook_size", MAX_CODEBOOK_SIZE + 1),
            ("dim", 0),
            ("dim", MAX_CODEBOOK_DIM + 1),
        ]:
            bad = copy.deepcopy(rk)
            bad[field] = val
            with self.subTest(field=field, val=val):
                with self.assertRaises(ValueError):
                    codebooks_from_dict(bad)

        # PQ with dim < levels
        bad_pq_dim = copy.deepcopy(pq)
        bad_pq_dim["dim"] = 2
        bad_pq_dim["levels"] = 3
        with self.assertRaises(ValueError):
            codebooks_from_dict(bad_pq_dim)

    def test_load_missing_dir_empty_and_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_codebooks(tmp_p / "missing.json")
            with self.assertRaises(ValueError):
                load_codebooks(tmp_p)
            empty = tmp_p / "empty.json"
            empty.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_codebooks(empty)
            bad_json = tmp_p / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_codebooks(bad_json)
            arr_root = tmp_p / "arr.json"
            arr_root.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_codebooks(arr_root)


class TestCodebooksAndEncodeCLI(unittest.TestCase):
    def test_demo_export_codebooks_and_encode_end_to_end_feeding_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cb_path = tmp_p / "demo_cb.json"
            train_sids = tmp_p / "train_sids.jsonl"

            code, out, err = _run_cli(
                [
                    "demo",
                    "--seed",
                    "42",
                    "--export-codebooks",
                    str(cb_path),
                    "--export-sids",
                    str(train_sids),
                ]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertEqual(err, "")
            self.assertTrue(cb_path.exists())
            self.assertIn("Codebooks (sid-doctor.codebooks v1) written to:", out)

            # Generate a new batch of 40 items in the same 16-dim space
            new_ds = generate_synthetic_embeddings(
                n_items=40, dim=16, n_clusters=8, cluster_std=0.45, skew=0.9, seed=99
            )
            new_emb_path = tmp_p / "new_items.jsonl"
            new_lines = [
                json.dumps({"id": f"new_{i:03d}", "embedding": vec})
                for i, vec in enumerate(new_ds.vectors)
            ]
            new_emb_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            encoded_sids = tmp_p / "new_sids.jsonl"
            code_e, out_e, err_e = _run_cli(
                [
                    "encode",
                    str(new_emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(encoded_sids),
                    "--json",
                ]
            )
            self.assertEqual(code_e, 0, msg=err_e)
            self.assertEqual(err_e, "")
            summary = json.loads(out_e)
            self.assertEqual(summary["n_items"], 40)
            self.assertEqual(summary["tokenizer"], "rkmeans")
            self.assertFalse(summary["balanced"])
            self.assertEqual(summary["levels"], 3)
            self.assertEqual(summary["codebook_size"], 12)
            self.assertEqual(summary["dim"], 16)
            self.assertEqual(summary["code_type"], "base_codes_only")
            self.assertEqual(summary["collision_scope"], "batch_only")
            self.assertEqual(
                summary["batch_unique_codes"] + summary["batch_collision_count"], 40
            )
            self.assertIn("batch", summary["honesty_caveat"].lower())
            self.assertIn("max_iter", summary["honesty_caveat"])

            # Also verify terminal output labels collisions as batch-only
            encoded_sids_2 = tmp_p / "new_sids_2.ndjson"
            code_t, out_t, err_t = _run_cli(
                [
                    "encode",
                    str(new_emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(encoded_sids_2),
                ]
            )
            self.assertEqual(code_t, 0, msg=err_t)
            self.assertIn("batch-only", out_t)
            self.assertIn("not catalog-wide", out_t)
            self.assertIn("base codes only", out_t)

            # Feed encoded SIDs directly into `sid-doctor audit`, `repair`, and `trie`
            code_a, out_a, err_a = _run_cli(
                ["audit", str(encoded_sids), "--codebook-size", "12", "--json"]
            )
            self.assertEqual(code_a, 0, msg=err_a)
            audit_data = json.loads(out_a)
            self.assertEqual(audit_data["n_items"], 40)
            self.assertEqual(audit_data["levels"], 3)
            self.assertEqual(
                audit_data["collision_count"], summary["batch_collision_count"]
            )

            repaired_path = tmp_p / "repaired.jsonl"
            code_r, _, err_r = _run_cli(
                ["repair", str(encoded_sids), "--out", str(repaired_path)]
            )
            self.assertEqual(code_r, 0, msg=err_r)

            trie_path = tmp_p / "trie.json"
            code_tr, _, err_tr = _run_cli(
                ["trie", str(encoded_sids), "--out", str(trie_path)]
            )
            self.assertEqual(code_tr, 0, msg=err_tr)

    def test_cli_check_pq_export_and_encode_reproduces_training_sids(self) -> None:
        ds = generate_synthetic_embeddings(n_items=36, dim=10, n_clusters=4, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            emb_path = tmp_p / "emb.json"
            emb_path.write_text(
                json.dumps(
                    [
                        {"id": item_id, "embedding": vec}
                        for item_id, vec in zip(ds.item_ids, ds.vectors)
                    ]
                ),
                encoding="utf-8",
            )
            cb_path = tmp_p / "pq_cb.json"
            train_sids = tmp_p / "train.jsonl"
            reencoded_sids = tmp_p / "reencoded.jsonl"

            code_c, _, err_c = _run_cli(
                [
                    "check",
                    "--input",
                    str(emb_path),
                    "--tokenizer",
                    "pq",
                    "--levels",
                    "3",
                    "--codebook-size",
                    "4",
                    "--seed",
                    "7",
                    "--export-sids",
                    str(train_sids),
                    "--export-codebooks",
                    str(cb_path),
                    "--json",
                ]
            )
            self.assertEqual(code_c, 0, msg=err_c)

            code_e, _, err_e = _run_cli(
                [
                    "encode",
                    str(emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(reencoded_sids),
                    "--json",
                ]
            )
            self.assertEqual(code_e, 0, msg=err_e)

            cat_train = load_sids(train_sids)
            cat_enc = load_sids(reencoded_sids)
            self.assertEqual(cat_enc.item_ids, cat_train.item_ids)
            self.assertEqual(cat_enc.codes, cat_train.codes)

    def test_cli_encode_positional_npy_with_ids_and_explicit_ids_conflict(self) -> None:
        ds = generate_synthetic_embeddings(n_items=16, dim=6, n_clusters=2, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cb_path = tmp_p / "cb.json"
            res = RKMeansTokenizer(levels=2, codebook_size=3, seed=2).fit_transform(ds)
            export_codebooks_json(res, cb_path)

            npy_path = tmp_p / "new.npy"
            _write_npy_f64_2d(npy_path, ds.vectors[:5])
            ids_path = tmp_p / "ids.txt"
            expected_ids = ["sku_a", "sku_b", "sku_c", "sku_d", "sku_e"]
            ids_path.write_text("\n".join(expected_ids) + "\n", encoding="utf-8")

            out_sids = tmp_p / "out.jsonl"
            code, _, err = _run_cli(
                [
                    "encode",
                    str(npy_path),
                    "--ids",
                    str(ids_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(out_sids),
                ]
            )
            self.assertEqual(code, 0, msg=err)
            cat = load_sids(out_sids)
            self.assertEqual(cat.item_ids, expected_ids)

            # Explicit-ID JSON + --ids must fail cleanly
            explicit_json = tmp_p / "explicit.json"
            explicit_json.write_text(
                json.dumps(
                    [
                        {"id": f"e{i}", "embedding": vec}
                        for i, vec in enumerate(ds.vectors[:5])
                    ]
                ),
                encoding="utf-8",
            )
            code_bad, out_bad, err_bad = _run_cli(
                [
                    "encode",
                    str(explicit_json),
                    "--ids",
                    str(ids_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(tmp_p / "out2.jsonl"),
                ]
            )
            self.assertEqual(code_bad, 1)
            self.assertEqual(out_bad, "")
            self.assertIn("already contains explicit item IDs", err_bad)
            self.assertNotIn("Traceback", err_bad)

    def test_export_codebooks_extension_and_overwrite_refused_before_pipeline(self) -> None:
        bad_names = ("cb.jsonl", "cb.txt", "cb")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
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
                mock.patch.object(
                    cli,
                    "_run_banking77_pipeline",
                    side_effect=AssertionError("_run_banking77_pipeline should not run"),
                ),
            ):
                for cmd in ("demo", "check", "clinc150", "banking77"):
                    for name in bad_names:
                        target = tmp_p / cmd / name
                        with self.subTest(cmd=cmd, name=name):
                            code, out, err = _run_cli(
                                [cmd, "--export-codebooks", str(target)]
                            )
                            self.assertEqual(code, 1)
                            self.assertEqual(out, "")
                            self.assertIn("error:", err)
                            self.assertIn(".json", err)
                            self.assertFalse(target.exists())

                # Existing file refused without --force before pipeline runs
                existing = tmp_p / "existing.json"
                existing.write_text("{}", encoding="utf-8")
                code_ex, out_ex, err_ex = _run_cli(
                    ["demo", "--export-codebooks", str(existing)]
                )
                self.assertEqual(code_ex, 1)
                self.assertEqual(out_ex, "")
                self.assertIn("--force", err_ex)

                # Refuses to overwrite --input even with --force
                code_same, _, err_same = _run_cli(
                    [
                        "check",
                        "--input",
                        str(existing),
                        "--export-codebooks",
                        str(existing),
                        "--force",
                    ]
                )
                self.assertEqual(code_same, 1)
                self.assertIn("Refusing to overwrite input file", err_same)

            # With --force, existing non-input file can be overwritten
            code_ok, _, err_ok = _run_cli(
                ["demo", "--export-codebooks", str(existing), "--force", "--json"]
            )
            self.assertEqual(code_ok, 0, msg=err_ok)
            self.assertEqual(load_codebooks(existing).tokenizer, "rkmeans")

    def test_encode_out_extension_and_overwrite_refusals(self) -> None:
        ds = generate_synthetic_embeddings(n_items=12, dim=4, n_clusters=2, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cb_path = tmp_p / "cb.json"
            export_codebooks_json(
                RKMeansTokenizer(levels=2, codebook_size=3, seed=1).fit_transform(ds),
                cb_path,
            )
            emb_path = tmp_p / "emb.jsonl"
            emb_path.write_text(
                "\n".join(
                    json.dumps({"id": i, "embedding": v})
                    for i, v in zip(ds.item_ids, ds.vectors)
                )
                + "\n",
                encoding="utf-8",
            )

            # Bad extension
            for bad_name in ("out.json", "out.csv", "out"):
                code, _, err = _run_cli(
                    [
                        "encode",
                        str(emb_path),
                        "--codebooks",
                        str(cb_path),
                        "--out",
                        str(tmp_p / bad_name),
                    ]
                )
                self.assertEqual(code, 1)
                self.assertIn(".jsonl", err)

            # Refuses to overwrite existing --out without --force
            out_path = tmp_p / "out.jsonl"
            out_path.write_text("existing\n", encoding="utf-8")
            code_ex, _, err_ex = _run_cli(
                [
                    "encode",
                    str(emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(code_ex, 1)
            self.assertIn("--force", err_ex)

            # Refuses to overwrite input file even with --force
            code_in, _, err_in = _run_cli(
                [
                    "encode",
                    str(emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(emb_path),
                    "--force",
                ]
            )
            self.assertEqual(code_in, 1)
            self.assertIn("Refusing to overwrite input file", err_in)

            # Allows overwriting non-input file with --force
            code_ok, _, err_ok = _run_cli(
                [
                    "encode",
                    str(emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(out_path),
                    "--force",
                ]
            )
            self.assertEqual(code_ok, 0, msg=err_ok)
            self.assertEqual(load_sids(out_path).n_items, 12)

    def test_cli_encode_dim_mismatch_clean_error(self) -> None:
        ds_train = generate_synthetic_embeddings(n_items=12, dim=6, n_clusters=2, seed=1)
        ds_new = generate_synthetic_embeddings(n_items=5, dim=4, n_clusters=2, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cb_path = tmp_p / "cb.json"
            export_codebooks_json(
                RKMeansTokenizer(levels=2, codebook_size=3, seed=1).fit_transform(ds_train),
                cb_path,
            )
            emb_path = tmp_p / "wrong_dim.json"
            emb_path.write_text(
                json.dumps([{"id": i, "embedding": v} for i, v in zip(ds_new.item_ids, ds_new.vectors)]),
                encoding="utf-8",
            )
            code, out, err = _run_cli(
                [
                    "encode",
                    str(emb_path),
                    "--codebooks",
                    str(cb_path),
                    "--out",
                    str(tmp_p / "out.jsonl"),
                ]
            )
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("dimension mismatch", err)
            self.assertNotIn("Traceback", err)

    def test_validate_codebooks_output_path_rejects_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_json = Path(tmp) / "dir.json"
            dir_json.mkdir()
            with self.assertRaises(ValueError):
                validate_codebooks_output_path(dir_json, force=True)


if __name__ == "__main__":
    unittest.main()
