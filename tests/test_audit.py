"""Unit tests for pre-computed SID audit, compare, and CLI commands."""

from __future__ import annotations

import io
import json
import math
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from sid_doctor import cli
from sid_doctor.audit import (
    DEFAULT_MAX_COLLISION_ITEM_IDS,
    MAX_COLLISION_BUCKETS,
    MAX_COLLISION_ITEM_IDS,
    CollisionBucket,
    CollisionInspection,
    audit_sids,
    compare_sids,
    compute_pair_retention,
    inspect_collisions,
    validate_show_collisions,
)
from sid_doctor.cli import main
from sid_doctor.report import (
    format_audit_json,
    format_audit_markdown,
    format_audit_svg,
    format_audit_terminal,
    format_compare_json,
    format_compare_markdown,
    format_compare_terminal,
)
from sid_doctor.sidfiles import SidCatalog


_SVG_AUDIT_RUNTIME_RE = re.compile(r"Exact CPU-only audit \(\d+\.\d ms\)")


def _normalize_audit_svg_runtime(svg: str) -> str:
    normalized, count = _SVG_AUDIT_RUNTIME_RE.subn("Exact CPU-only audit (<RUNTIME> ms)", svg)
    if count != 1:
        raise AssertionError(f"Expected exactly 1 audit runtime timing string in SVG, found {count}")
    return normalized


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

    def test_audit_svg_exact_metrics_given_vs_inferred_and_no_health_score(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b", "c", "d", "e", "f"],
            codes=[(0, 0), (0, 0), (0, 0), (0, 2), (0, 2), (2, 1)],
            source="test:tiny",
        )

        # User-specified K = [4, 4]
        rep_given = audit_sids(cat, codebook_sizes=[4, 4], runtime_ms=1.2)
        svg_given = format_audit_svg(rep_given)
        root_given = ET.fromstring(svg_given)
        self.assertEqual(root_given.tag, "{http://www.w3.org/2000/svg}svg")

        # Exact metric strings from known fixture
        self.assertIn("sid-doctor | Audit: test:tiny (6 Items)", svg_given)
        self.assertIn("L=2 · K=[4,4] (user-specified) · space 16", svg_given)
        self.assertIn("50.00% (3/6)", svg_given)  # collision rate
        self.assertIn("18.7500% of 16", svg_given)  # catalog coverage = 3/16
        self.assertIn("81.2500% invalid", svg_given)  # exact uniform invalid = 13/16
        self.assertIn("0.00% (by construction)", svg_given)
        self.assertIn("3/6 · max 3", svg_given)
        self.assertIn("5 (83.33%, min K_s=3)", svg_given)
        self.assertIn("Mean 62.50% · Dead 3/8", svg_given)
        self.assertIn("L0 (K=4)", svg_given)
        self.assertIn("50.0% (dead 2)", svg_given)
        self.assertIn("L1 (K=4)", svg_given)
        self.assertIn("75.0% (dead 1)", svg_given)
        self.assertIn("user-specified (exact K)", svg_given)

        # Deliberately no 0-100 health score or letter grade
        self.assertNotIn("HEALTH SCORE", svg_given)
        self.assertNotIn("/100", svg_given)
        for grade in ("Grade A", "Grade B", "Grade C", "Grade D", "Grade F"):
            self.assertNotIn(grade, svg_given)
        self.assertIn("No 0-100 score or grade (no embeddings)", svg_given)

        # No inferred-codebook caveat when codebook sizes were given
        self.assertNotIn("INFERRED", svg_given)

        # Inferred codebook sizes: K = [3, 3]
        rep_inf = audit_sids(cat, runtime_ms=1.2)
        svg_inf = format_audit_svg(rep_inf)
        root_inf = ET.fromstring(svg_inf)
        self.assertEqual(root_inf.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("L=2 · K=[3,3] (INFERRED) · space 9", svg_inf)
        self.assertIn("INFERRED K = max(token)+1: dead codes above observed max are invisible", svg_inf)
        self.assertIn("inferred: max(token)+1", svg_inf)
        self.assertIn("33.3333% of 9", svg_inf)
        self.assertIn("66.6667% invalid", svg_inf)

    def test_audit_svg_escapes_hostile_source_name(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b"],
            codes=[(0, 1), (1, 0)],
            source='csv:bad&<script>"\'file.csv',
        )
        rep = audit_sids(cat, codebook_sizes=[2, 2])
        svg = format_audit_svg(rep)
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertNotIn("<script>", svg)
        self.assertIn("bad&amp;&lt;script&gt;&quot;&#x27;file.csv", svg)

    def test_audit_svg_many_levels_and_huge_id_space(self) -> None:
        levels = 12
        cat = SidCatalog(
            item_ids=["a", "b"],
            codes=[tuple([0] * levels), tuple([1] * levels)],
            source="test:deep",
        )
        rep = audit_sids(cat, codebook_sizes=[100] * levels)
        svg = format_audit_svg(rep)
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("+5 more level(s)", svg)

    def test_cli_audit_svg_writes_file_creates_parent_dirs_and_combinations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sid_file = Path(tmp) / "sids.jsonl"
            sid_file.write_text(
                '{"id":"a","sid":[0,0]}\n'
                '{"id":"b","sid":[0,0]}\n'
                '{"id":"c","sid":[1,2]}\n'
                '{"id":"d","sid":[1,3]}\n',
                encoding="utf-8",
            )
            svg_file = Path(tmp) / "nested" / "dir" / "audit.svg"

            # Terminal mode + --svg
            code, out, err = _run_cli(
                ["audit", str(sid_file), "--codebook-size", "4", "--svg", str(svg_file)]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertTrue(svg_file.exists())
            self.assertIn(f"SVG visual written to: {svg_file}", out)
            svg_text = svg_file.read_text(encoding="utf-8")
            self.assertEqual(ET.fromstring(svg_text).tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn("25.00% (1/4)", svg_text)
            self.assertIn("0.00% (by construction)", svg_text)
            self.assertNotIn("INFERRED", svg_text)

            # --svg + --json keeps stdout pure JSON while writing SVG
            svg_json = Path(tmp) / "json_combo" / "audit.svg"
            code_j, out_j, err_j = _run_cli(
                ["audit", str(sid_file), "--json", "--svg", str(svg_json)]
            )
            self.assertEqual(code_j, 0)
            self.assertEqual(err_j, "")
            self.assertTrue(svg_json.exists())
            parsed = json.loads(out_j)
            self.assertEqual(parsed["n_items"], 4)
            self.assertTrue(parsed["codebook_inferred"])
            self.assertIn("INFERRED", svg_json.read_text(encoding="utf-8"))

            # --svg + --report - writes SVG and prints Markdown to stdout
            svg_md = Path(tmp) / "md_combo" / "audit.svg"
            code_m, out_m, err_m = _run_cli(
                ["audit", str(sid_file), "--codebook-size", "4", "--report", "-", "--svg", str(svg_md)]
            )
            self.assertEqual(code_m, 0)
            self.assertEqual(err_m, "")
            self.assertTrue(svg_md.exists())
            self.assertIn("# sid-doctor Semantic ID Audit", out_m)
            self.assertNotIn("SVG visual written to:", out_m)

            # Unwritable path (pointing --svg at an existing directory) returns clean CLI error
            code_e, out_e, err_e = _run_cli(
                ["audit", str(sid_file), "--codebook-size", "4", "--svg", str(tmp)]
            )
            self.assertEqual(code_e, 1)
            self.assertEqual(out_e, "")
            self.assertIn("error:", err_e)
            self.assertNotIn("Traceback", err_e)

    def test_cli_audit_without_svg_leaves_default_output_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sid_file = Path(tmp) / "sids.csv"
            sid_file.write_text("id,l0,l1\na,0,0\nb,1,1\n", encoding="utf-8")
            with mock.patch.object(
                cli,
                "format_audit_svg",
                side_effect=AssertionError("format_audit_svg should not be called when --svg is absent"),
            ):
                code, out, err = _run_cli(["audit", str(sid_file), "--codebook-size", "2"])
                self.assertEqual(code, 0)
                self.assertEqual(err, "")
                self.assertIn("Semantic ID Audit (Exact, No Sampling)", out)
                self.assertNotIn("SVG visual written to:", out)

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


class TestCollisionInspection(unittest.TestCase):
    def test_ordering_ties_and_item_id_sorting(self) -> None:
        # Unordered input with tied bucket sizes:
        # (1, 0) x 3, (0, 2) x 3 -> tie broken by code ascending: [0, 2] before [1, 0]
        # (0, 1) x 2, (0, 0) x 2 -> tie broken by code ascending: [0, 0] before [0, 1]
        # (2, 2) x 1 -> singleton, excluded
        cat = SidCatalog(
            item_ids=[
                "z", "a", "m",          # (1, 0) x 3
                "id-10", "id-2", "id-1", # (0, 2) x 3 (plain string sort: id-1, id-10, id-2)
                "b2", "b1",              # (0, 1) x 2
                "c2", "c1",              # (0, 0) x 2
                "solo",                  # (2, 2) x 1
            ],
            codes=[
                (1, 0), (1, 0), (1, 0),
                (0, 2), (0, 2), (0, 2),
                (0, 1), (0, 1),
                (0, 0), (0, 0),
                (2, 2),
            ],
            source="test:ties",
        )

        ci = inspect_collisions(cat, limit=3)
        self.assertIsInstance(ci, CollisionInspection)
        self.assertEqual(ci.requested_buckets, 3)
        self.assertEqual(ci.total_colliding_buckets, 4)
        self.assertEqual(ci.shown_buckets, 3)
        self.assertEqual(ci.omitted_buckets, 1)
        self.assertEqual(ci.max_item_ids_per_bucket, DEFAULT_MAX_COLLISION_ITEM_IDS)
        self.assertEqual(ci.item_id_sort_order, "lexicographical")
        self.assertEqual(
            ci.buckets,
            [
                CollisionBucket(
                    code=[0, 2],
                    size=3,
                    item_ids=["id-1", "id-10", "id-2"],
                    omitted_item_ids=0,
                ),
                CollisionBucket(
                    code=[1, 0],
                    size=3,
                    item_ids=["a", "m", "z"],
                    omitted_item_ids=0,
                ),
                CollisionBucket(
                    code=[0, 0],
                    size=2,
                    item_ids=["c1", "c2"],
                    omitted_item_ids=0,
                ),
            ],
        )

    def test_per_bucket_item_id_cap_and_omitted_count(self) -> None:
        # Bucket of 105 items exceeds DEFAULT_MAX_COLLISION_ITEM_IDS (100)
        n = DEFAULT_MAX_COLLISION_ITEM_IDS + 5
        ids = [f"item-{i:03d}" for i in range(n - 1, -1, -1)]
        cat = SidCatalog(
            item_ids=ids,
            codes=[(0, 0)] * n,
            source="test:huge-bucket",
        )

        rep = audit_sids(cat, codebook_sizes=[2, 2], show_collisions=5)
        ci = rep.collision_inspection
        self.assertIsNotNone(ci)
        assert ci is not None
        self.assertEqual(ci.total_colliding_buckets, 1)
        self.assertEqual(ci.shown_buckets, 1)
        self.assertEqual(ci.omitted_buckets, 0)
        self.assertEqual(ci.max_item_ids_per_bucket, DEFAULT_MAX_COLLISION_ITEM_IDS)
        b = ci.buckets[0]
        self.assertEqual(b.code, [0, 0])
        self.assertEqual(b.size, n)
        self.assertEqual(len(b.item_ids), DEFAULT_MAX_COLLISION_ITEM_IDS)
        self.assertEqual(b.item_ids[0], "item-000")
        self.assertEqual(b.item_ids[-1], f"item-{DEFAULT_MAX_COLLISION_ITEM_IDS - 1:03d}")
        self.assertEqual(b.omitted_item_ids, 5)

        term = format_audit_terminal(rep)
        md = format_audit_markdown(rep)
        self.assertIn("(+5 omitted)", term)
        self.assertIn("(+5 omitted)", md)
        self.assertIn("| `[0, 0]` | 105 |", md)
        self.assertIn("| 5 |", md)

        # Custom smaller cap in Python API
        rep_small = audit_sids(
            cat,
            codebook_sizes=[2, 2],
            show_collisions=1,
            max_item_ids_per_bucket=3,
        )
        assert rep_small.collision_inspection is not None
        b_small = rep_small.collision_inspection.buckets[0]
        self.assertEqual(b_small.item_ids, ["item-000", "item-001", "item-002"])
        self.assertEqual(b_small.omitted_item_ids, n - 3)

    def test_no_collisions_case(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b", "c"],
            codes=[(0, 0), (0, 1), (1, 0)],
            source="test:clean",
        )
        rep = audit_sids(cat, codebook_sizes=[2, 2], show_collisions=5)
        ci = rep.collision_inspection
        self.assertIsNotNone(ci)
        assert ci is not None
        self.assertEqual(ci.requested_buckets, 5)
        self.assertEqual(ci.total_colliding_buckets, 0)
        self.assertEqual(ci.shown_buckets, 0)
        self.assertEqual(ci.omitted_buckets, 0)
        self.assertEqual(ci.buckets, [])

        parsed = json.loads(format_audit_json(rep))
        self.assertIn("collision_inspection", parsed)
        self.assertEqual(parsed["collision_inspection"]["total_colliding_buckets"], 0)
        self.assertEqual(parsed["collision_inspection"]["buckets"], [])

        term = format_audit_terminal(rep)
        md = format_audit_markdown(rep)
        self.assertIn("No colliding buckets (0 total; 0 shown, 0 omitted).", term)
        self.assertIn("No colliding buckets (`0` total; `0` shown, `0` omitted", md)

    def test_default_output_unchanged_and_no_new_json_key(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b", "c"],
            codes=[(0, 0), (0, 0), (1, 1)],
            source="test:default",
        )
        rep_default = audit_sids(cat, codebook_sizes=[2, 2])
        self.assertIsNone(rep_default.collision_inspection)
        d = rep_default.to_dict()
        self.assertNotIn("collision_inspection", d)
        parsed = json.loads(format_audit_json(rep_default))
        self.assertNotIn("collision_inspection", parsed)
        self.assertNotIn("Colliding Buckets", format_audit_terminal(rep_default))
        self.assertNotIn("## Colliding Buckets", format_audit_markdown(rep_default))

        # SVG is byte-for-byte identical with or without collision_inspection
        rep_with = audit_sids(cat, codebook_sizes=[2, 2], show_collisions=5)
        self.assertEqual(format_audit_svg(rep_default), format_audit_svg(rep_with))

    def test_invalid_show_collisions_and_item_cap_validation(self) -> None:
        cat = SidCatalog(
            item_ids=["a", "b"],
            codes=[(0, 0), (0, 0)],
            source="test:val",
        )
        for bad_n in (0, -1, -100, MAX_COLLISION_BUCKETS + 1, True, False, 1.5, "2"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_n!r}"):
                validate_show_collisions(bad_n)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_n!r}"):
                audit_sids(cat, show_collisions=bad_n)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_n!r}"):
                inspect_collisions(cat, limit=bad_n)  # type: ignore[arg-type]

        for bad_cap in (0, -5, MAX_COLLISION_ITEM_IDS + 1, True, False, 2.5):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for cap {bad_cap!r}"):
                audit_sids(cat, show_collisions=1, max_item_ids_per_bucket=bad_cap)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"Expected ValueError for cap {bad_cap!r}"):
                inspect_collisions(cat, limit=1, max_item_ids_per_bucket=bad_cap)  # type: ignore[arg-type]

        # Boundary valid values
        self.assertEqual(validate_show_collisions(1), 1)
        self.assertEqual(validate_show_collisions(MAX_COLLISION_BUCKETS), MAX_COLLISION_BUCKETS)

    def test_markdown_escaping_for_special_item_ids(self) -> None:
        cat = SidCatalog(
            item_ids=["a|b", "c`d"],
            codes=[(0, 0), (0, 0)],
            source="test:md-escape",
        )
        rep = audit_sids(cat, codebook_sizes=[2, 2], show_collisions=5)
        md = format_audit_markdown(rep)
        self.assertIn(r"`a\|b`", md)
        self.assertIn("``c`d``", md)

    def test_cli_show_collisions_validation_before_io(self) -> None:
        missing = "/tmp/nonexistent_sid_doctor_collision_test_file.jsonl"
        for bad in ("0", "-3", str(MAX_COLLISION_BUCKETS + 1)):
            with mock.patch.object(
                cli,
                "load_sids",
                side_effect=AssertionError("load_sids must not be called for invalid --show-collisions"),
            ):
                code, out, err = _run_cli(["audit", missing, "--show-collisions", bad])
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("error:", err)
                self.assertIn("show_collisions", err)

    def test_cli_show_collisions_terminal_json_markdown_and_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sid_file = Path(tmp) / "sids.jsonl"
            sid_file.write_text(
                '{"id":"item-01","sid":[0,0,1]}\n'
                '{"id":"item-02","sid":[0,0,1]}\n'
                '{"id":"item-04","sid":[0,1,0]}\n'
                '{"id":"item-05","sid":[0,1,0]}\n'
                '{"id":"item-06","sid":[0,1,0]}\n'
                '{"id":"item-07","sid":[1,0,2]}\n',
                encoding="utf-8",
            )
            md_file = Path(tmp) / "audit.md"
            svg_default = Path(tmp) / "default.svg"
            svg_with = Path(tmp) / "with.svg"

            # Default run has no collision_inspection key
            code_def, out_def, err_def = _run_cli(
                ["audit", str(sid_file), "--codebook-size", "4", "--json", "--svg", str(svg_default)]
            )
            self.assertEqual(code_def, 0)
            self.assertEqual(err_def, "")
            self.assertNotIn("collision_inspection", json.loads(out_def))

            # --show-collisions 1 with --json + --report + --svg
            code, out_json, err = _run_cli(
                [
                    "audit",
                    str(sid_file),
                    "--codebook-size",
                    "4",
                    "--show-collisions",
                    "1",
                    "--json",
                    "--report",
                    str(md_file),
                    "--svg",
                    str(svg_with),
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            data = json.loads(out_json)
            ci = data["collision_inspection"]
            self.assertEqual(ci["requested_buckets"], 1)
            self.assertEqual(ci["total_colliding_buckets"], 2)
            self.assertEqual(ci["shown_buckets"], 1)
            self.assertEqual(ci["omitted_buckets"], 1)
            self.assertEqual(len(ci["buckets"]), 1)
            self.assertEqual(ci["buckets"][0]["code"], [0, 1, 0])
            self.assertEqual(ci["buckets"][0]["size"], 3)
            self.assertEqual(ci["buckets"][0]["item_ids"], ["item-04", "item-05", "item-06"])
            self.assertEqual(ci["buckets"][0]["omitted_item_ids"], 0)

            md_text = md_file.read_text(encoding="utf-8")
            self.assertIn("## Colliding Buckets", md_text)
            self.assertIn("Showing 1 of 2 colliding buckets (1 omitted", md_text)
            self.assertIn("`item-04`, `item-05`, `item-06`", md_text)
            self.assertEqual(
                _normalize_audit_svg_runtime(svg_default.read_text(encoding="utf-8")),
                _normalize_audit_svg_runtime(svg_with.read_text(encoding="utf-8")),
            )

            # Terminal mode
            code_t, out_t, err_t = _run_cli(
                ["audit", str(sid_file), "--codebook-size", "4", "--show-collisions", "2"]
            )
            self.assertEqual(code_t, 0)
            self.assertEqual(err_t, "")
            self.assertIn("Colliding Buckets (exact, top 2 requested", out_t)
            self.assertIn("[0, 1, 0] (size=3): item-04, item-05, item-06", out_t)
            self.assertIn("[0, 0, 1] (size=2): item-01, item-02", out_t)

            # Combined with quality gates: failing gate still exits 3 and emits collision_inspection
            code_g, out_g, err_g = _run_cli(
                [
                    "audit",
                    str(sid_file),
                    "--codebook-size",
                    "4",
                    "--show-collisions",
                    "2",
                    "--max-collision-rate",
                    "0.10",
                    "--json",
                ]
            )
            self.assertEqual(code_g, 3)
            self.assertEqual(err_g, "")
            data_g = json.loads(out_g)
            self.assertIn("collision_inspection", data_g)
            self.assertIn("gates", data_g)
            self.assertFalse(data_g["gates"]["passed"])


class TestAuditOptimizationEquivalence(unittest.TestCase):
    """Verify optimized audit_sids matches naive reference computation bit-for-bit."""

    @staticmethod
    def _naive_audit_dict(
        catalog: SidCatalog,
        *,
        codebook_sizes: list[int] | None = None,
    ) -> dict[str, object]:
        import statistics
        from collections import Counter
        from sid_doctor.audit import _safe_ratio

        n_items = catalog.n_items
        levels = catalog.levels
        if codebook_sizes is None:
            resolved = [
                max(code[lvl] for code in catalog.codes) + 1 for lvl in range(levels)
            ]
            inferred = True
        else:
            resolved = list(codebook_sizes)
            inferred = False

        base_counts = Counter(catalog.codes)
        unique_base = len(base_counts)
        collision_count = n_items - unique_base
        colliding_items = sum(c for c in base_counts.values() if c >= 2)
        max_bucket = max(base_counts.values())
        hist = dict(sorted(Counter(base_counts.values()).items()))

        per_level = []
        for lvl in range(levels):
            k = resolved[lvl]
            counts = Counter(code[lvl] for code in catalog.codes)
            used = len(counts)
            entropy = 0.0
            for count in counts.values():
                p = count / n_items
                if p > 0.0:
                    entropy -= p * math.log2(p)
            max_e = math.log2(k) if k > 1 else 0.0
            per_level.append(
                {
                    "level": lvl,
                    "codebook_size": k,
                    "used_codes": used,
                    "dead_codes": k - used,
                    "utilization": used / k,
                    "entropy_bits": entropy,
                    "max_entropy_bits": max_e,
                    "normalized_entropy": entropy / max_e if max_e > 0.0 else 0.0,
                }
            )

        per_prefix = []
        for p_len in range(1, levels + 1):
            p_counts = Counter(code[:p_len] for code in catalog.codes)
            b_sizes = list(p_counts.values())
            max_b = max(b_sizes)
            med_b = float(statistics.median(b_sizes))
            per_prefix.append(
                {
                    "prefix_len": p_len,
                    "unique_prefixes": len(p_counts),
                    "max_bucket": max_b,
                    "median_bucket": med_b,
                    "imbalance": max_b / med_b if med_b > 0.0 else 1.0,
                }
            )

        id_space = math.prod(resolved)
        cov = _safe_ratio(unique_base, id_space)
        return {
            "codebook_sizes": resolved,
            "codebook_inferred": inferred,
            "unique_base_codes": unique_base,
            "collision_count": collision_count,
            "collision_rate": collision_count / n_items,
            "colliding_items": colliding_items,
            "colliding_item_rate": colliding_items / n_items,
            "max_bucket_size": max_bucket,
            "bucket_size_histogram": {str(k): v for k, v in hist.items()},
            "items_needing_suffix": colliding_items,
            "min_suffix_alphabet_size": max_bucket if max_bucket >= 2 else 0,
            "per_level": per_level,
            "mean_codebook_utilization": sum(x["utilization"] for x in per_level) / levels,
            "per_prefix": per_prefix,
            "id_space_size": id_space,
            "catalog_coverage": cov,
            "exact_uniform_unconstrained_invalid_rate": 1.0 - cov,
        }

    def test_exact_equivalence_across_levels_medians_and_skew(self) -> None:
        import random
        from sid_doctor.gates import build_audit_gates, evaluate_gates

        rng = random.Random(42)
        cases: list[tuple[str, SidCatalog, list[int] | None]] = [
            # Single item, L=1
            ("single_l1", SidCatalog(["a"], [(0,)], "t:single_l1"), [4]),
            # Single colliding bucket (unique_base_codes=1, odd)
            ("one_bucket_l2", SidCatalog(["a", "b", "c"], [(1, 2)] * 3, "t:one_bkt"), [4, 4]),
            # Even unique_base_codes with middle elements in different histogram buckets: sizes [1, 3] -> median 2.0
            ("even_split_median", SidCatalog(["a", "b", "c", "d"], [(0, 0), (1, 1), (1, 1), (1, 1)], "t:even_split"), [2, 2]),
            # Even unique_base_codes with middle elements in same histogram bucket: sizes [1, 2, 2, 5] -> median 2.0
            (
                "even_same_median",
                SidCatalog(
                    [f"i{i}" for i in range(10)],
                    [(0, 0), (0, 1), (0, 1), (1, 0), (1, 0), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
                    "t:even_same",
                ),
                None,
            ),
            # Zero collisions, L=3
            ("zero_coll_l3", SidCatalog([f"u{i}" for i in range(5)], [(i, i % 3, i % 2) for i in range(5)], "t:zero"), [6, 4, 3]),
            # Skewed L=3 synthetic (audit_scaling distribution)
            (
                "skewed_l3_explicit",
                SidCatalog(
                    [f"item_{i}" for i in range(1_500)],
                    [tuple(int(12 * (rng.random() ** 1.35)) for _ in range(3)) for _ in range(1_500)],
                    "t:skew3",
                ),
                [16, 16, 16],
            ),
            # Skewed L=4 inferred codebook sizes
            (
                "skewed_l4_inferred",
                SidCatalog(
                    [f"item_{i}" for i in range(800)],
                    [tuple(int(8 * (rng.random() ** 1.35)) for _ in range(4)) for _ in range(800)],
                    "t:skew4",
                ),
                None,
            ),
        ]

        specs = build_audit_gates(
            max_collision_rate=0.25,
            min_codebook_utilization=0.5,
            max_uniform_invalid_rate=0.95,
        )
        for name, cat, k_sizes in cases:
            with self.subTest(case=name):
                rep = audit_sids(cat, codebook_sizes=k_sizes, show_collisions=5)
                expected = self._naive_audit_dict(cat, codebook_sizes=k_sizes)
                actual = rep.to_dict()
                for key, exp_val in expected.items():
                    self.assertEqual(actual[key], exp_val, msg=f"Mismatch in {key} for {name}")
                # Gates evaluated against report match gates evaluated against naive dict
                self.assertEqual(
                    evaluate_gates(rep, specs),
                    evaluate_gates(expected, specs),
                )
                # Collision inspection matches standalone inspect_collisions
                self.assertEqual(
                    rep.collision_inspection,
                    inspect_collisions(cat, limit=5),
                )

    def test_first_oob_item_and_level_error_preserved(self) -> None:
        cat = SidCatalog(
            item_ids=["ok", "first-bad", "second-bad"],
            codes=[(0, 1, 2), (1, 5, 6), (9, 0, 0)],
            source="test:oob-order",
        )
        with self.assertRaises(ValueError) as ctx:
            audit_sids(cat, codebook_sizes=[4, 4, 4])
        self.assertIn("Token 5 at level 1 for item 'first-bad' is >= codebook size 4.", str(ctx.exception))


class TestCompareOptimizationEquivalence(unittest.TestCase):
    """Verify optimized compare_sids, compute_pair_retention, and adjusted_rand_index match naive references."""

    @staticmethod
    def _naive_ari(labels_a: list[object], labels_b: list[object]) -> float:
        from collections import Counter

        n = len(labels_a)
        if n == 1:
            return 1.0
        comb2 = lambda c: c * (c - 1) // 2
        sum_c = sum(comb2(c) for c in Counter(zip(labels_a, labels_b)).values())
        sum_a = sum(comb2(c) for c in Counter(labels_a).values())
        sum_b = sum(comb2(c) for c in Counter(labels_b).values())
        total = comb2(n)
        expected = (sum_a * sum_b) / total
        denom = 0.5 * (sum_a + sum_b) - expected
        return 1.0 if denom == 0.0 else (sum_c - expected) / denom

    @staticmethod
    def _naive_pair_retention(
        labels_before: list[object],
        labels_after: list[object],
    ) -> dict[str, object]:
        from collections import Counter

        comb2 = lambda c: c * (c - 1) // 2
        pb = sum(comb2(c) for c in Counter(labels_before).values())
        pa = sum(comb2(c) for c in Counter(labels_after).values())
        pboth = sum(comb2(c) for c in Counter(zip(labels_before, labels_after)).values())
        prec = (pboth / pa) if pa > 0 else None
        rec = (pboth / pb) if pb > 0 else None
        if prec is None or rec is None:
            f1 = None
        elif prec + rec == 0.0:
            f1 = 0.0
        else:
            f1 = (2.0 * prec * rec) / (prec + rec)
        return {
            "pairs_before": pb,
            "pairs_after": pa,
            "pairs_both": pboth,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    @classmethod
    def _naive_compare_dict(cls, before: SidCatalog, after: SidCatalog) -> dict[str, object]:
        b_map = dict(zip(before.item_ids, before.codes))
        a_map = dict(zip(after.item_ids, after.codes))
        common_ids = [i for i in before.item_ids if i in a_map]
        b_common = [b_map[i] for i in common_ids]
        a_common = [a_map[i] for i in common_ids]
        n_common = len(common_ids)
        min_levels = min(before.levels, after.levels)

        def summarize(cat: SidCatalog) -> dict[str, object]:
            u = len(set(cat.codes))
            c = cat.n_items - u
            return {
                "source": cat.source,
                "n_items": cat.n_items,
                "levels": cat.levels,
                "unique_base_codes": u,
                "collision_count": c,
                "collision_rate": c / cat.n_items,
            }

        exact_full = sum(1 for b, a in zip(b_common, a_common) if b == a)
        exact_p1 = sum(1 for b, a in zip(b_common, a_common) if b[0] == a[0])
        return {
            "before": summarize(before),
            "after": summarize(after),
            "only_in_before": len(b_map) - n_common,
            "only_in_after": len(a_map) - n_common,
            "common_items": n_common,
            "prefix_ari": [
                {
                    "prefix_len": p_len,
                    "ari": cls._naive_ari(
                        [c[:p_len] for c in b_common],
                        [c[:p_len] for c in a_common],
                    ),
                }
                for p_len in range(1, min_levels + 1)
            ],
            "full_code_ari": cls._naive_ari(b_common, a_common),
            "exact_full_code_matches": exact_full,
            "exact_full_code_match_rate": exact_full / n_common,
            "exact_prefix1_matches": exact_p1,
            "exact_prefix1_match_rate": exact_p1 / n_common,
            "pair_retention_prefix1": cls._naive_pair_retention(
                [c[:1] for c in b_common],
                [c[:1] for c in a_common],
            ),
            "pair_retention_full": cls._naive_pair_retention(b_common, a_common),
        }

    def test_exact_equivalence_across_churn_alignment_levels_and_edge_cases(self) -> None:
        import random
        from sid_doctor.gates import build_compare_gates, evaluate_gates
        from sid_doctor.stability import adjusted_rand_index

        rng = random.Random(42)

        def rand_code(levels: int, k: int = 12) -> tuple[int, ...]:
            return tuple(int(k * (rng.random() ** 1.35)) for _ in range(levels))

        # Skewed L=3 with realistic churn (~2% dropped, ~2% added, mixed level churn, shuffled)
        b3_ids = [f"item_{i}" for i in range(600)]
        b3_codes = [rand_code(3) for _ in range(600)]
        a3_pairs: list[tuple[str, tuple[int, ...]]] = []
        for item_id, code in zip(b3_ids, b3_codes):
            if rng.random() < 0.05:
                continue
            r = rng.random()
            if r < 0.45:
                nc = code
            elif r < 0.70:
                nc = (code[0], code[1], int(12 * (rng.random() ** 1.35)))
            elif r < 0.85:
                nc = (code[0], int(12 * (rng.random() ** 1.35)), int(12 * (rng.random() ** 1.35)))
            else:
                nc = rand_code(3)
            a3_pairs.append((item_id, nc))
        for j in range(30):
            a3_pairs.append((f"item_new_{j}", rand_code(3)))
        rng.shuffle(a3_pairs)

        # Shuffled with only_in_before == 0 and only_in_after > 0
        a3_superset = list(zip(b3_ids, [rand_code(3) for _ in range(600)])) + [
            (f"extra_{j}", rand_code(3)) for j in range(25)
        ]
        rng.shuffle(a3_superset)

        cases: list[tuple[str, SidCatalog, SidCatalog]] = [
            (
                "single_common_item",
                SidCatalog(["a", "b"], [(0, 1), (1, 0)], "t:b1"),
                SidCatalog(["c", "a"], [(2, 3), (0, 1)], "t:a1"),
            ),
            (
                "l1_aligned",
                SidCatalog(["a", "b", "c", "d"], [(0,), (0,), (1,), (2,)], "t:b_l1"),
                SidCatalog(["a", "b", "c", "d"], [(3,), (3,), (4,), (4,)], "t:a_l1"),
            ),
            (
                "l1_shuffled_churn",
                SidCatalog(["a", "b", "c", "d"], [(0,), (0,), (1,), (2,)], "t:b_l1c"),
                SidCatalog(["d", "b", "e", "a"], [(4,), (3,), (9,), (3,)], "t:a_l1c"),
            ),
            (
                "all_singletons",
                SidCatalog(["a", "b", "c", "d"], [(0, 0), (0, 1), (1, 0), (1, 1)], "t:bs"),
                SidCatalog(["a", "b", "c", "d"], [(1, 1), (1, 0), (0, 1), (0, 0)], "t:as"),
            ),
            (
                "one_cluster_vs_singletons",
                SidCatalog(["a", "b", "c", "d"], [(0, 0)] * 4, "t:b1c"),
                SidCatalog(["a", "b", "c", "d"], [(0, 0), (0, 1), (1, 0), (1, 1)], "t:a1c"),
            ),
            (
                "mismatched_l1_vs_l3",
                SidCatalog(["a", "b", "c", "d"], [(0,), (0,), (1,), (1,)], "t:bl1"),
                SidCatalog(["d", "b", "c", "a"], [(1, 0, 2), (0, 1, 0), (1, 0, 2), (0, 1, 1)], "t:al3"),
            ),
            (
                "mismatched_l2_vs_l3",
                SidCatalog(["a", "b", "c", "d", "e"], [(0, 0), (0, 0), (0, 1), (1, 0), (1, 0)], "t:bl2"),
                SidCatalog(["a", "b", "c", "d", "e"], [(0, 0, 1), (0, 0, 2), (0, 1, 0), (1, 0, 0), (1, 0, 0)], "t:al3b"),
            ),
            (
                "mismatched_l3_vs_l2",
                SidCatalog(["a", "b", "c", "d", "e"], [(0, 0, 1), (0, 0, 2), (0, 1, 0), (1, 0, 0), (1, 0, 0)], "t:bl3"),
                SidCatalog(["e", "c", "a", "d", "b"], [(1, 0), (0, 1), (0, 0), (1, 0), (0, 0)], "t:al2"),
            ),
            (
                "skewed_l3_churned_shuffled",
                SidCatalog(b3_ids, b3_codes, "t:b3"),
                SidCatalog([p[0] for p in a3_pairs], [p[1] for p in a3_pairs], "t:a3"),
            ),
            (
                "skewed_l3_aligned",
                SidCatalog(b3_ids, b3_codes, "t:b3_al"),
                SidCatalog(list(b3_ids), [rand_code(3) for _ in range(600)], "t:a3_al"),
            ),
            (
                "skewed_l3_superset_shuffled",
                SidCatalog(b3_ids, b3_codes, "t:b3_sup"),
                SidCatalog([p[0] for p in a3_superset], [p[1] for p in a3_superset], "t:a3_sup"),
            ),
            (
                "skewed_l4_aligned",
                SidCatalog([f"i{i}" for i in range(400)], [rand_code(4, 8) for _ in range(400)], "t:b4"),
                SidCatalog([f"i{i}" for i in range(400)], [rand_code(4, 8) for _ in range(400)], "t:a4"),
            ),
        ]

        specs = build_compare_gates(min_prefix1_ari=0.5, min_full_code_ari=0.2)
        for name, before_cat, after_cat in cases:
            with self.subTest(case=name):
                rep = compare_sids(before_cat, after_cat)
                expected = self._naive_compare_dict(before_cat, after_cat)
                actual = rep.to_dict()
                for key, exp_val in expected.items():
                    self.assertEqual(actual[key], exp_val, msg=f"Mismatch in {key} for {name}")
                self.assertEqual(
                    evaluate_gates(rep, specs),
                    evaluate_gates(
                        {
                            "prefix1_ari": expected["prefix_ari"][0]["ari"],
                            "full_code_ari": expected["full_code_ari"],
                        },
                        specs,
                    ),
                )

        # Standalone adjusted_rand_index and compute_pair_retention match naive references
        self.assertEqual(
            adjusted_rand_index(b3_codes, b3_codes),
            self._naive_ari(b3_codes, b3_codes),
        )
        other_codes = [rand_code(3) for _ in range(600)]
        self.assertEqual(
            adjusted_rand_index(b3_codes, other_codes),
            self._naive_ari(b3_codes, other_codes),
        )
        pr = compute_pair_retention(b3_codes, other_codes)
        self.assertEqual(
            {
                "pairs_before": pr.pairs_before,
                "pairs_after": pr.pairs_after,
                "pairs_both": pr.pairs_both,
                "precision": pr.precision,
                "recall": pr.recall,
                "f1": pr.f1,
            },
            self._naive_pair_retention(b3_codes, other_codes),
        )


if __name__ == "__main__":
    unittest.main()
