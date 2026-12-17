"""Unit tests for deterministic collision-suffix repair and `sid-doctor repair` CLI."""

from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor.audit import audit_sids
from sid_doctor.cli import main
from sid_doctor.repair import repair_sids
from sid_doctor.sidfiles import SidCatalog, load_sids


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestRepairCore(unittest.TestCase):
    def test_determinism_under_shuffled_input(self) -> None:
        rows = [
            ("item-01", (0, 0, 1)),
            ("item-02", (0, 0, 1)),
            ("item-03", (0, 0, 2)),
            ("item-04", (0, 1, 0)),
            ("item-05", (0, 1, 0)),
            ("item-06", (0, 1, 0)),
            ("item-07", (1, 0, 2)),
            ("item-08", (1, 0, 2)),
        ]
        rng = random.Random(12345)
        shuffled = list(rows)
        rng.shuffle(shuffled)

        cat_orig = SidCatalog(
            item_ids=[r[0] for r in rows],
            codes=[r[1] for r in rows],
            source="test:orig",
        )
        cat_shuf = SidCatalog(
            item_ids=[r[0] for r in shuffled],
            codes=[r[1] for r in shuffled],
            source="test:shuf",
        )

        rep_cat_orig, rep_orig = repair_sids(cat_orig)
        rep_cat_shuf, rep_shuf = repair_sids(cat_shuf)

        self.assertEqual(rep_cat_orig.item_ids, rep_cat_shuf.item_ids)
        self.assertEqual(rep_cat_orig.codes, rep_cat_shuf.codes)
        # Verify item-id rank within each colliding bucket
        code_map = dict(zip(rep_cat_orig.item_ids, rep_cat_orig.codes))
        self.assertEqual(code_map["item-01"], (0, 0, 1, 0))
        self.assertEqual(code_map["item-02"], (0, 0, 1, 1))
        self.assertEqual(code_map["item-04"], (0, 1, 0, 0))
        self.assertEqual(code_map["item-05"], (0, 1, 0, 1))
        self.assertEqual(code_map["item-06"], (0, 1, 0, 2))
        self.assertEqual(rep_orig.post_repair_uniqueness, 1.0)
        self.assertEqual(rep_shuf.post_repair_uniqueness, 1.0)

    def test_already_unique_input_all_suffixes_zero_vocab_one(self) -> None:
        cat = SidCatalog(
            item_ids=["b", "a", "c"],
            codes=[(1, 2), (0, 0), (2, 1)],
            source="test:unique",
        )
        repaired, report = repair_sids(cat)
        self.assertEqual(repaired.item_ids, ["a", "b", "c"])
        self.assertEqual(repaired.codes, [(0, 0, 0), (1, 2, 0), (2, 1, 0)])
        self.assertTrue(all(code[-1] == 0 for code in repaired.codes))
        self.assertEqual(report.n_items, 3)
        self.assertEqual(report.levels_before, 2)
        self.assertEqual(report.levels_after, 3)
        self.assertEqual(report.unique_base_codes, 3)
        self.assertEqual(report.pre_repair_collision_count, 0)
        self.assertEqual(report.pre_repair_collision_rate, 0.0)
        self.assertEqual(report.colliding_buckets, 0)
        self.assertEqual(report.max_bucket_size, 1)
        self.assertEqual(report.suffix_vocab_size, 1)
        self.assertEqual(report.items_needing_nonzero_suffix, 0)
        self.assertEqual(report.colliding_items, 0)
        self.assertEqual(report.colliding_item_fraction, 0.0)
        self.assertEqual(report.extra_tokens_total, 3)
        self.assertEqual(report.post_repair_uniqueness, 1.0)

    def test_suffix_vocab_equals_max_bucket(self) -> None:
        cat = SidCatalog(
            item_ids=["i4", "i1", "i3", "i2", "i5"],
            codes=[(0, 0), (0, 0), (0, 0), (0, 0), (1, 1)],
            source="test:bucket4",
        )
        repaired, report = repair_sids(cat)
        self.assertEqual(report.max_bucket_size, 4)
        self.assertEqual(report.suffix_vocab_size, 4)
        self.assertEqual(
            {code[-1] for code in repaired.codes},
            {0, 1, 2, 3},
        )

    def test_empty_catalog_raises(self) -> None:
        cat = SidCatalog(item_ids=[], codes=[], source="test:empty")
        with self.assertRaises(ValueError):
            repair_sids(cat)

    def test_repair_sids_equivalence_reference_and_edge_cases(self) -> None:
        def reference_repair(cat: SidCatalog) -> tuple[list[str], list[tuple[int, ...]], dict[str, object]]:
            ordered = sorted(zip(cat.item_ids, cat.codes), key=lambda pair: pair[0])
            seen: dict[tuple[int, ...], int] = {}
            rep_ids: list[str] = []
            rep_codes: list[tuple[int, ...]] = []
            nonzero = 0
            for item_id, base_code in ordered:
                suffix = seen.get(base_code, 0)
                seen[base_code] = suffix + 1
                if suffix > 0:
                    nonzero += 1
                rep_ids.append(item_id)
                rep_codes.append((*base_code, suffix))
            n = cat.n_items
            uniq = len(seen)
            max_bkt = max(seen.values())
            coll_items = sum(c for c in seen.values() if c >= 2)
            return (
                rep_ids,
                rep_codes,
                {
                    "n_items": n,
                    "levels_before": cat.levels,
                    "levels_after": cat.levels + 1,
                    "unique_base_codes": uniq,
                    "pre_repair_collision_count": n - uniq,
                    "pre_repair_collision_rate": (n - uniq) / n,
                    "colliding_buckets": sum(1 for c in seen.values() if c >= 2),
                    "max_bucket_size": max_bkt,
                    "suffix_vocab_size": max_bkt,
                    "items_needing_nonzero_suffix": nonzero,
                    "colliding_items": coll_items,
                    "colliding_item_fraction": coll_items / n,
                    "extra_tokens_total": n,
                    "unique_repaired_codes": len(set(rep_codes)),
                    "post_repair_uniqueness": len(set(rep_codes)) / n,
                },
            )

        rng = random.Random(42)
        skew_ids = [f"item_{i}" for i in range(400)]
        skew_codes = [
            (
                int(6 * (rng.random() ** 1.35)),
                int(6 * (rng.random() ** 1.35)),
                int(6 * (rng.random() ** 1.35)),
            )
            for _ in range(400)
        ]
        shuf_idx = list(range(400))
        random.Random(43).shuffle(shuf_idx)

        cases = [
            (
                "skewed_shuffled_L3",
                SidCatalog(
                    item_ids=[skew_ids[i] for i in shuf_idx],
                    codes=[skew_codes[i] for i in shuf_idx],
                    source="test:skew",
                    has_explicit_ids=True,
                ),
            ),
            (
                "single_item",
                SidCatalog(item_ids=["only"], codes=[(7,)], source="test:one"),
            ),
            (
                "bucket_over_64_suffix_cache",
                SidCatalog(
                    item_ids=[f"k{i:03d}" for i in reversed(range(75))],
                    codes=[(1, 2, 3)] * 75,
                    source="test:bigbucket",
                ),
            ),
            (
                "duplicate_ids_timsort_stability",
                SidCatalog(
                    item_ids=["dup", "a", "dup", "dup"],
                    codes=[(2, 0), (1, 0), (0, 0), (2, 0)],
                    source="test:dupids",
                ),
            ),
            (
                "L5_codes",
                SidCatalog(
                    item_ids=["z", "m", "a", "b"],
                    codes=[(0, 1, 2, 3, 4), (0, 1, 2, 3, 4), (9, 8, 7, 6, 5), (0, 1, 2, 3, 4)],
                    source="test:L5",
                ),
            ),
        ]

        for name, cat in cases:
            with self.subTest(case=name):
                repaired, report = repair_sids(cat, output_path="out.jsonl")
                ref_ids, ref_codes, ref_metrics = reference_repair(cat)
                self.assertEqual(repaired.item_ids, ref_ids)
                self.assertEqual(repaired.codes, ref_codes)
                self.assertEqual(repaired.source, "jsonl:out.jsonl")
                self.assertEqual(repaired.has_explicit_ids, cat.has_explicit_ids)
                rep_dict = report.to_dict()
                for key, expected_val in ref_metrics.items():
                    self.assertEqual(rep_dict[key], expected_val, msg=f"field {key}")


class TestRepairCli(unittest.TestCase):
    def test_cli_json_report_exact_values_and_audit_zero_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "input.jsonl"
            out_path = tmp / "repaired.jsonl"
            # 6 items, L=2:
            # (0,0) x 3 (c, a, b) -> sorted a:0, b:1, c:2
            # (0,2) x 2 (e, d)    -> sorted d:0, e:1
            # (2,1) x 1 (f)       -> sorted f:0
            records = [
                {"id": "c", "sid": [0, 0]},
                {"id": "e", "sid": [0, 2]},
                {"id": "a", "sid": [0, 0]},
                {"id": "f", "sid": [2, 1]},
                {"id": "d", "sid": [0, 2]},
                {"id": "b", "sid": [0, 0]},
            ]
            in_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )

            rc, out, err = _run_cli(
                ["repair", str(in_path), "--out", str(out_path), "--json"]
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(err, "")

            payload = json.loads(out)
            self.assertEqual(payload["source"], "jsonl:input.jsonl")
            self.assertEqual(payload["output_path"], str(out_path))
            self.assertEqual(payload["n_items"], 6)
            self.assertEqual(payload["levels_before"], 2)
            self.assertEqual(payload["levels_after"], 3)
            self.assertEqual(payload["unique_base_codes"], 3)
            self.assertEqual(payload["pre_repair_collision_count"], 3)
            self.assertAlmostEqual(payload["pre_repair_collision_rate"], 3 / 6)
            self.assertEqual(payload["colliding_buckets"], 2)
            self.assertEqual(payload["max_bucket_size"], 3)
            self.assertEqual(payload["suffix_vocab_size"], 3)
            self.assertEqual(payload["items_needing_nonzero_suffix"], 3)
            self.assertEqual(payload["colliding_items"], 5)
            self.assertAlmostEqual(payload["colliding_item_fraction"], 5 / 6)
            self.assertEqual(payload["extra_tokens_total"], 6)
            self.assertEqual(payload["unique_repaired_codes"], 6)
            self.assertEqual(payload["post_repair_uniqueness"], 1.0)
            self.assertIn("semantically arbitrary", payload["ordering_note"])
            self.assertIn("unique IDs only", payload["honesty_caveat"])

            # Verify output JSONL via load_sids + audit_sids (zero collisions)
            repaired_cat = load_sids(out_path)
            self.assertEqual(repaired_cat.n_items, 6)
            self.assertEqual(repaired_cat.levels, 3)
            self.assertEqual(repaired_cat.item_ids, ["a", "b", "c", "d", "e", "f"])
            self.assertEqual(
                repaired_cat.codes,
                [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 2, 0), (0, 2, 1), (2, 1, 0)],
            )

            audit_rep = audit_sids(repaired_cat, codebook_sizes=[4, 4, 3])
            self.assertEqual(audit_rep.collision_count, 0)
            self.assertEqual(audit_rep.collision_rate, 0.0)
            self.assertEqual(audit_rep.unique_base_codes, 6)
            self.assertEqual(audit_rep.max_bucket_size, 1)

            # Also verify CLI `audit` succeeds on the repaired JSONL
            rc_aud, out_aud, err_aud = _run_cli(
                ["audit", str(out_path), "--codebook-sizes", "4,4,3", "--json"]
            )
            self.assertEqual(rc_aud, 0, msg=err_aud)
            aud_payload = json.loads(out_aud)
            self.assertEqual(aud_payload["collision_count"], 0)
            self.assertEqual(aud_payload["collision_rate"], 0.0)

    def test_cli_determinism_byte_identical_under_shuffled_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            records = [
                {"id": "item-10", "sid": [1, 2]},
                {"id": "item-02", "sid": [1, 2]},
                {"id": "item-01", "sid": [0, 0]},
                {"id": "item-05", "sid": [1, 2]},
            ]
            in_a = tmp / "a.jsonl"
            in_b = tmp / "b.jsonl"
            out_a = tmp / "out_a.jsonl"
            out_b = tmp / "out_b.jsonl"
            in_a.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            in_b.write_text(
                "\n".join(json.dumps(r) for r in reversed(records)) + "\n",
                encoding="utf-8",
            )

            rc_a, _, err_a = _run_cli(["repair", str(in_a), "--out", str(out_a)])
            rc_b, _, err_b = _run_cli(["repair", str(in_b), "--out", str(out_b)])
            self.assertEqual(rc_a, 0, msg=err_a)
            self.assertEqual(rc_b, 0, msg=err_b)
            self.assertEqual(
                out_a.read_text(encoding="utf-8"),
                out_b.read_text(encoding="utf-8"),
            )

    def test_refusal_overwrite_input_even_with_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "sids.jsonl"
            original = '{"id": "a", "sid": [0, 1]}\n'
            in_path.write_text(original, encoding="utf-8")

            for extra in ([], ["--force"]):
                rc, _, err = _run_cli(
                    ["repair", str(in_path), "--out", str(in_path), *extra]
                )
                self.assertEqual(rc, 1)
                self.assertIn("Refusing to overwrite input file", err)
                self.assertEqual(in_path.read_text(encoding="utf-8"), original)

    def test_refusal_existing_output_without_force_and_allowed_with_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "in.jsonl"
            out_path = tmp / "out.jsonl"
            in_path.write_text(
                '{"id": "a", "sid": [0, 1]}\n{"id": "b", "sid": [0, 1]}\n',
                encoding="utf-8",
            )
            out_path.write_text("existing-content\n", encoding="utf-8")

            rc, _, err = _run_cli(["repair", str(in_path), "--out", str(out_path)])
            self.assertEqual(rc, 1)
            self.assertIn("already exists", err)
            self.assertEqual(out_path.read_text(encoding="utf-8"), "existing-content\n")

            rc2, _, err2 = _run_cli(
                ["repair", str(in_path), "--out", str(out_path), "--force"]
            )
            self.assertEqual(rc2, 0, msg=err2)
            repaired = load_sids(out_path)
            self.assertEqual(repaired.codes, [(0, 1, 0), (0, 1, 1)])

    def test_refusal_bad_extension_before_loading_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_input = tmp / "does_not_exist.jsonl"
            for bad_name in ("out.json", "out.csv", "out.txt", "out"):
                bad_out = tmp / bad_name
                rc, _, err = _run_cli(
                    ["repair", str(missing_input), "--out", str(bad_out)]
                )
                self.assertEqual(rc, 1)
                self.assertIn(".jsonl or .ndjson", err)
                self.assertFalse(bad_out.exists())

    def test_ndjson_output_and_markdown_report_and_csv_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_csv = tmp / "in.csv"
            out_ndjson = tmp / "repaired.ndjson"
            md_path = tmp / "repair.md"
            in_csv.write_text(
                "id,l0,l1\nx,0,1\ny,0,1\nz,1,0\n",
                encoding="utf-8",
            )

            rc, out, err = _run_cli(
                [
                    "repair",
                    str(in_csv),
                    "--out",
                    str(out_ndjson),
                    "--report",
                    str(md_path),
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertIn("Deterministic Collision-Suffix Repair", out)
            self.assertIn("unique IDs only", out)
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Collision-Suffix Repair Report", md_text)
            self.assertIn("Post-repair uniqueness", md_text)
            self.assertIn("semantically arbitrary", md_text)

            repaired = load_sids(out_ndjson)
            self.assertEqual(repaired.item_ids, ["x", "y", "z"])
            self.assertEqual(repaired.codes, [(0, 1, 0), (0, 1, 1), (1, 0, 0)])


if __name__ == "__main__":
    unittest.main()
