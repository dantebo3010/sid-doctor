"""Unit tests for pre-computed SID audit, compare, and CLI commands."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor.audit import audit_sids, compare_sids, compute_pair_retention
from sid_doctor.cli import main
from sid_doctor.report import (
    format_audit_json,
    format_audit_markdown,
    format_audit_terminal,
    format_compare_json,
    format_compare_markdown,
    format_compare_terminal,
)
from sid_doctor.sidfiles import SidCatalog


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestAuditMath(unittest.TestCase):
    def test_hand_checkable_audit_given_vs_inferred_codebook(self) -> None:
        # 6 items, 2 levels:
        # (0,0) x 3, (0,2) x 2, (2,1) x 1
        cat = SidCatalog(
            item_ids=["a", "b", "c", "d", "e", "f"],
            codes=[(0, 0), (0, 0), (0, 0), (0, 2), (0, 2), (2, 1)],
            source="test:tiny",
        )

        # User-specified K = [4, 4]
        rep = audit_sids(cat, codebook_sizes=[4, 4])
        self.assertEqual(rep.n_items, 6)
        self.assertEqual(rep.levels, 2)
        self.assertEqual(rep.codebook_sizes, [4, 4])
        self.assertEqual(rep.codebook_size_source, "user")
        self.assertFalse(rep.codebook_inferred)
        self.assertEqual(rep.unique_base_codes, 3)
        self.assertEqual(rep.collision_count, 3)
        self.assertAlmostEqual(rep.collision_rate, 3 / 6)
        self.assertEqual(rep.colliding_items, 5)
        self.assertAlmostEqual(rep.colliding_item_rate, 5 / 6)
        self.assertEqual(rep.max_bucket_size, 3)
        self.assertEqual(rep.bucket_size_histogram, {1: 1, 2: 1, 3: 1})
        self.assertEqual(rep.items_needing_suffix, 5)
        self.assertEqual(rep.min_suffix_alphabet_size, 3)

        # Level 0: tokens {0: 5, 2: 1} -> used=2, dead=2, util=0.5
        l0 = rep.per_level[0]
        self.assertEqual(l0.used_codes, 2)
        self.assertEqual(l0.dead_codes, 2)
        self.assertAlmostEqual(l0.utilization, 0.5)
        expected_h0 = -(5 / 6) * math.log2(5 / 6) - (1 / 6) * math.log2(1 / 6)
        self.assertAlmostEqual(l0.entropy_bits, expected_h0, places=9)
        self.assertAlmostEqual(l0.max_entropy_bits, 2.0, places=9)
        self.assertAlmostEqual(l0.normalized_entropy, expected_h0 / 2.0, places=9)

        # Level 1: tokens {0: 3, 2: 2, 1: 1} -> used=3, dead=1, util=0.75
        l1 = rep.per_level[1]
        self.assertEqual(l1.used_codes, 3)
        self.assertEqual(l1.dead_codes, 1)
        self.assertAlmostEqual(l1.utilization, 0.75)
        self.assertAlmostEqual(rep.mean_codebook_utilization, (0.5 + 0.75) / 2.0)

        # Per-prefix:
        # Prefix 1: { (0,): 5, (2,): 1 } -> median=3.0, max=5, imbalance=5/3
        # Prefix 2: { (0,0): 3, (0,2): 2, (2,1): 1 } -> median=2.0, max=3, imbalance=1.5
        self.assertEqual(rep.per_prefix[0].unique_prefixes, 2)
        self.assertEqual(rep.per_prefix[0].max_bucket, 5)
        self.assertAlmostEqual(rep.per_prefix[0].median_bucket, 3.0)
        self.assertAlmostEqual(rep.per_prefix[0].imbalance, 5 / 3)
        self.assertEqual(rep.per_prefix[1].unique_prefixes, 3)
        self.assertEqual(rep.per_prefix[1].max_bucket, 3)
        self.assertAlmostEqual(rep.per_prefix[1].median_bucket, 2.0)
        self.assertAlmostEqual(rep.per_prefix[1].imbalance, 1.5)

        # Exact ID-space & coverage
        self.assertEqual(rep.id_space_size, 16)
        self.assertAlmostEqual(rep.catalog_coverage, 3 / 16)
        self.assertAlmostEqual(rep.exact_uniform_unconstrained_invalid_rate, 13 / 16)
        self.assertEqual(rep.trie_constrained_invalid_rate, 0.0)
        self.assertEqual(rep.metrics_mode, "exact")

        # Inferred codebook sizes: max(L0)+1 = 3, max(L1)+1 = 3
        inf_rep = audit_sids(cat)
        self.assertTrue(inf_rep.codebook_inferred)
        self.assertEqual(inf_rep.codebook_size_source, "inferred")
        self.assertEqual(inf_rep.codebook_sizes, [3, 3])
        self.assertEqual(inf_rep.id_space_size, 9)
        self.assertEqual(inf_rep.per_level[0].dead_codes, 1)  # token 1 unused
        self.assertEqual(inf_rep.per_level[1].dead_codes, 0)  # 0,1,2 all used
        self.assertTrue(any("INFERRED" in f for f in inf_rep.findings))
        term_out = format_audit_terminal(inf_rep)
        md_out = format_audit_markdown(inf_rep)
        self.assertIn("INFERRED", term_out)
        self.assertIn("INFERRED", md_out)
        self.assertIn("Prefix length 1:", term_out)
        self.assertIn("Prefix length 2:", term_out)
        self.assertNotIn("Prefix 1..", term_out)
        self.assertIn("| 1 | 2 |", md_out)
        self.assertNotIn("| 1..", md_out)

    def test_zero_collisions_needs_no_suffix(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b", "c"],
            codes=[(0,), (1,), (2,)],
            source="test:unique",
        )
        rep = audit_sids(cat, codebook_sizes=[3])
        self.assertEqual(rep.collision_count, 0)
        self.assertEqual(rep.collision_rate, 0.0)
        self.assertEqual(rep.colliding_items, 0)
        self.assertEqual(rep.items_needing_suffix, 0)
        self.assertEqual(rep.min_suffix_alphabet_size, 0)

    def test_token_ge_codebook_size_errors(self) -> None:
        cat = SidCatalog(
            item_ids=["item-a"],
            codes=[(0, 5)],
            source="test:oob",
        )
        with self.assertRaises(ValueError) as ctx:
            audit_sids(cat, codebook_sizes=[4, 5])
        self.assertIn("item-a", str(ctx.exception))
        self.assertIn("level 1", str(ctx.exception))

        with self.assertRaises(ValueError):
            audit_sids(cat, codebook_sizes=[4])

    def test_k_equals_1_no_division_by_zero(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b"],
            codes=[(0, 0), (0, 0)],
            source="test:k1",
        )
        rep = audit_sids(cat, codebook_sizes=[1, 1])
        for lvl in rep.per_level:
            self.assertEqual(lvl.codebook_size, 1)
            self.assertEqual(lvl.entropy_bits, 0.0)
            self.assertEqual(lvl.max_entropy_bits, 0.0)
            self.assertEqual(lvl.normalized_entropy, 0.0)
        self.assertEqual(rep.id_space_size, 1)
        self.assertEqual(rep.catalog_coverage, 1.0)
        self.assertEqual(rep.exact_uniform_unconstrained_invalid_rate, 0.0)

    def test_huge_id_space_json_valid_and_no_float_overflow(self) -> None:
        levels = 100
        cat = SidCatalog(
            item_ids=["a", "b"],
            codes=[tuple([0] * levels), tuple([1] * levels)],
            source="test:huge",
        )
        rep = audit_sids(cat, codebook_sizes=[10_000] * levels)
        expected_space = 10_000**levels
        self.assertEqual(rep.id_space_size, expected_space)
        self.assertEqual(rep.id_space_size_str, str(expected_space))
        self.assertEqual(rep.catalog_coverage, 0.0)
        self.assertEqual(rep.exact_uniform_unconstrained_invalid_rate, 1.0)

        json_text = format_audit_json(rep)
        parsed = json.loads(json_text)
        self.assertEqual(parsed["id_space_size"], expected_space)
        self.assertEqual(parsed["id_space_size_str"], str(expected_space))

        term_text = format_audit_terminal(rep)
        self.assertIn("e+400", term_text)


class TestCompareMath(unittest.TestCase):
    def test_identical_files_ari_1_and_exact_100(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b", "c", "d"],
            codes=[(0, 0), (0, 0), (1, 2), (1, 3)],
            source="test:same",
        )
        rep = compare_sids(cat, cat)
        self.assertEqual(rep.common_items, 4)
        self.assertEqual(rep.only_in_before, 0)
        self.assertEqual(rep.only_in_after, 0)
        self.assertAlmostEqual(rep.full_code_ari, 1.0)
        for p in rep.prefix_ari:
            self.assertAlmostEqual(p.ari, 1.0)
        self.assertAlmostEqual(rep.exact_full_code_match_rate, 1.0)
        self.assertAlmostEqual(rep.exact_prefix1_match_rate, 1.0)

    def test_relabeled_identical_partition_ari_1_exact_0(self) -> None:
        before = SidCatalog(
            item_ids=["a", "b", "c", "d"],
            codes=[(0, 0), (0, 0), (1, 2), (1, 2)],
            source="test:before",
        )
        after = SidCatalog(
            item_ids=["a", "b", "c", "d"],
            codes=[(9, 8), (9, 8), (7, 6), (7, 6)],
            source="test:after",
        )
        rep = compare_sids(before, after)
        self.assertAlmostEqual(rep.full_code_ari, 1.0)
        self.assertAlmostEqual(rep.prefix_ari[0].ari, 1.0)
        self.assertEqual(rep.exact_full_code_matches, 0)
        self.assertEqual(rep.exact_full_code_match_rate, 0.0)
        self.assertEqual(rep.exact_prefix1_matches, 0)
        self.assertEqual(rep.exact_prefix1_match_rate, 0.0)

    def test_added_removed_items_and_zero_common_error(self) -> None:
        before = SidCatalog(
            item_ids=["a", "b", "c"],
            codes=[(0, 1), (0, 1), (1, 0)],
            source="test:before",
        )
        after = SidCatalog(
            item_ids=["b", "c", "d", "e"],
            codes=[(0, 1), (1, 0), (2, 0), (2, 0)],
            source="test:after",
        )
        rep = compare_sids(before, after)
        self.assertEqual(rep.only_in_before, 1)
        self.assertEqual(rep.only_in_after, 2)
        self.assertEqual(rep.common_items, 2)
        self.assertEqual(rep.before.n_items, 3)
        self.assertEqual(rep.after.n_items, 4)

        disjoint = SidCatalog(
            item_ids=["x", "y"],
            codes=[(0, 0), (1, 1)],
            source="test:disjoint",
        )
        with self.assertRaises(ValueError) as ctx:
            compare_sids(before, disjoint)
        self.assertIn("Zero common item IDs", str(ctx.exception))

    def test_pair_retention_hand_checkable_and_null_case(self) -> None:
        # 5 items:
        # before: {0,1,2} together (3 pairs), {3,4} together (1 pair) -> 4 pairs
        # after:  {0,1} together (1 pair), {2,3,4} together (3 pairs) -> 4 pairs
        # both:   (0,1) and (3,4) -> 2 pairs
        pr = compute_pair_retention([0, 0, 0, 1, 1], [5, 5, 6, 6, 6])
        self.assertEqual(pr.pairs_before, 4)
        self.assertEqual(pr.pairs_after, 4)
        self.assertEqual(pr.pairs_both, 2)
        self.assertAlmostEqual(pr.precision, 0.5)
        self.assertAlmostEqual(pr.recall, 0.5)
        self.assertAlmostEqual(pr.f1, 0.5)

        # No-pairs case: all singletons in both -> precision/recall/f1 are None (null in JSON, n/a in text)
        cat_a = SidCatalog(
            item_ids=["a", "b", "c"],
            codes=[(0,), (1,), (2,)],
            source="test:s1",
        )
        cat_b = SidCatalog(
            item_ids=["a", "b", "c"],
            codes=[(2,), (0,), (1,)],
            source="test:s2",
        )
        rep = compare_sids(cat_a, cat_b)
        self.assertEqual(rep.pair_retention_full.pairs_before, 0)
        self.assertEqual(rep.pair_retention_full.pairs_after, 0)
        self.assertIsNone(rep.pair_retention_full.precision)
        self.assertIsNone(rep.pair_retention_full.recall)
        self.assertIsNone(rep.pair_retention_full.f1)

        parsed = json.loads(format_compare_json(rep))
        self.assertIsNone(parsed["pair_retention_full"]["precision"])
        self.assertIsNone(parsed["pair_retention_full"]["recall"])
        self.assertIsNone(parsed["pair_retention_full"]["f1"])
        self.assertIn("P=n/a, R=n/a, F1=n/a", format_compare_terminal(rep))
        self.assertIn("| n/a | n/a | n/a |", format_compare_markdown(rep))

    def test_different_levels_supported(self) -> None:
        before = SidCatalog(
            item_ids=["a", "b", "c", "d"],
            codes=[(0, 0), (0, 0), (1, 1), (1, 2)],
            source="test:L2",
        )
        after = SidCatalog(
            item_ids=["a", "b", "c", "d"],
            codes=[(0, 0, 1), (0, 0, 1), (1, 1, 0), (1, 2, 0)],
            source="test:L3",
        )
        rep = compare_sids(before, after)
        self.assertEqual(rep.before.levels, 2)
        self.assertEqual(rep.after.levels, 3)
        self.assertEqual([p.prefix_len for p in rep.prefix_ari], [1, 2])
        self.assertAlmostEqual(rep.full_code_ari, 1.0)
        self.assertEqual(rep.exact_full_code_matches, 0)
        self.assertIn("before L=2, after L=3", format_compare_terminal(rep))


class TestCLIAuditAndCompare(unittest.TestCase):
    def test_cli_audit_text_json_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sid_file = Path(tmp) / "sids.csv"
            sid_file.write_text(
                "id,l0,l1\na,0,0\nb,0,0\nc,1,2\nd,1,3\n",
                encoding="utf-8",
            )
            rep_file = Path(tmp) / "audit.md"

            code, out, err = _run_cli(
                ["audit", str(sid_file), "--codebook-sizes", "4,4", "--report", str(rep_file)]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("Semantic ID Audit (Exact, No Sampling)", out)
            self.assertIn("[user-specified]", out)
            self.assertTrue(rep_file.exists())
            md = rep_file.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Semantic ID Audit", md)
            self.assertIn("0.00% (by construction", md)

            code, out_json, err = _run_cli(
                ["audit", str(sid_file), "--codebook-size", "4", "--json"]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out_json)
            self.assertEqual(data["n_items"], 4)
            self.assertEqual(data["codebook_sizes"], [4, 4])
            self.assertEqual(data["metrics_mode"], "exact")
            self.assertEqual(data["collision_count"], 1)

            # Stdout markdown report via `--report -`
            code, out_md, err = _run_cli(["audit", str(sid_file), "--report", "-"])
            self.assertEqual(code, 0)
            self.assertIn("# sid-doctor Semantic ID Audit", out_md)
            self.assertIn("INFERRED", out_md)

            # Out-of-range token returns exit code 1
            code, _, err = _run_cli(["audit", str(sid_file), "--codebook-size", "2"])
            self.assertEqual(code, 1)
            self.assertIn("error:", err)

    def test_cli_compare_text_json_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f1 = Path(tmp) / "before.jsonl"
            f2 = Path(tmp) / "after.jsonl"
            f1.write_text(
                '{"id":"1","sid":[0,0]}\n{"id":"2","sid":[0,0]}\n{"id":"3","sid":[1,1]}\n',
                encoding="utf-8",
            )
            f2.write_text(
                '{"id":"1","sid":[2,2]}\n{"id":"2","sid":[2,2]}\n{"id":"3","sid":[3,3]}\n',
                encoding="utf-8",
            )
            rep_file = Path(tmp) / "compare.md"

            code, out, err = _run_cli(
                ["compare", str(f1), str(f2), "--report", str(rep_file)]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("Semantic ID Comparison", out)
            self.assertIn("Prefix length 1 ARI", out)
            self.assertNotIn("Prefix 1..", out)
            self.assertIn("+1.0000", out)
            self.assertTrue(rep_file.exists())
            md_compare = rep_file.read_text(encoding="utf-8")
            self.assertIn("# sid-doctor Semantic ID Comparison", md_compare)
            self.assertIn("| Prefix length 1 |", md_compare)
            self.assertNotIn("Prefix 1..", md_compare)

            code, out_json, err = _run_cli(["compare", str(f1), str(f2), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out_json)
            self.assertEqual(data["common_items"], 3)
            self.assertAlmostEqual(data["full_code_ari"], 1.0)
            self.assertEqual(data["exact_full_code_match_rate"], 0.0)

            code, out_md, err = _run_cli(["compare", str(f1), str(f2), "--report", "-"])
            self.assertEqual(code, 0)
            self.assertIn("# sid-doctor Semantic ID Comparison", out_md)

            # Error on missing file returns exit code 1
            code, _, err = _run_cli(["compare", str(f1), str(Path(tmp) / "missing.jsonl")])
            self.assertEqual(code, 1)
            self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
