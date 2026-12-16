"""Tests for the browser-local SID auditor (docs/sid-audit.js) via Node."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from sid_doctor.audit import audit_sids
from sid_doctor.sidfiles import load_sids

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_PATH = REPO_ROOT / "docs" / "sid-audit.js"
HTML_PATH = REPO_ROOT / "docs" / "index.html"
SIDS_BEFORE_PATH = REPO_ROOT / "examples" / "sids_before.jsonl"


def _run_js_audit(text: str, optional_k: object = None) -> dict:
    script = (
        "const fs = require('fs');"
        "const mod = require(process.argv[1]);"
        "const payload = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "try {"
        "  const report = mod.auditPastedText(payload.text, payload.k);"
        "  process.stdout.write(JSON.stringify({ ok: true, report }));"
        "} catch (err) {"
        "  process.stdout.write(JSON.stringify({ ok: false, error: err && err.message ? err.message : String(err) }));"
        "}"
    )
    proc = subprocess.run(
        ["node", "-e", script, str(JS_PATH)],
        input=json.dumps({"text": text, "k": optional_k}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


class TestBrowserAuditStatic(unittest.TestCase):
    def test_no_innerhtml_in_sid_audit_js(self) -> None:
        js_src = JS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", js_src)

    def test_html_loads_local_script_without_cdn(self) -> None:
        html_src = HTML_PATH.read_text(encoding="utf-8")
        self.assertIn('<script src="sid-audit.js"></script>', html_src)
        self.assertNotIn("https://cdn", html_src)
        self.assertNotIn("fonts.googleapis.com", html_src)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TestBrowserAuditNode(unittest.TestCase):
    def _assert_matches_python_report(self, js_rep: dict, py_rep) -> None:
        self.assertEqual(js_rep["n_items"], py_rep.n_items)
        self.assertEqual(js_rep["levels"], py_rep.levels)
        self.assertEqual(js_rep["codebook_sizes"], py_rep.codebook_sizes)
        self.assertEqual(js_rep["codebook_size_source"], py_rep.codebook_size_source)
        self.assertEqual(js_rep["codebook_inferred"], py_rep.codebook_inferred)
        self.assertEqual(js_rep["unique_base_codes"], py_rep.unique_base_codes)
        self.assertEqual(js_rep["collision_count"], py_rep.collision_count)
        self.assertAlmostEqual(js_rep["collision_rate"], py_rep.collision_rate, places=12)
        self.assertEqual(js_rep["colliding_items"], py_rep.colliding_items)
        self.assertAlmostEqual(
            js_rep["colliding_item_rate"], py_rep.colliding_item_rate, places=12
        )
        self.assertEqual(js_rep["max_bucket_size"], py_rep.max_bucket_size)
        self.assertEqual(js_rep["items_needing_suffix"], py_rep.items_needing_suffix)
        self.assertEqual(
            js_rep["min_suffix_alphabet_size"], py_rep.min_suffix_alphabet_size
        )
        expected_colliding_buckets = sum(
            v for k, v in py_rep.bucket_size_histogram.items() if k >= 2
        )
        self.assertEqual(js_rep["colliding_buckets"], expected_colliding_buckets)
        self.assertEqual(js_rep["id_space_size_str"], py_rep.id_space_size_str)
        self.assertAlmostEqual(
            js_rep["catalog_coverage"], py_rep.catalog_coverage, places=12
        )
        self.assertAlmostEqual(
            js_rep["exact_uniform_unconstrained_invalid_rate"],
            py_rep.exact_uniform_unconstrained_invalid_rate,
            places=12,
        )
        self.assertEqual(
            js_rep["trie_constrained_invalid_rate"],
            py_rep.trie_constrained_invalid_rate,
        )
        self.assertIn("by construction", js_rep["trie_constrained_label"])
        self.assertAlmostEqual(
            js_rep["mean_codebook_utilization"],
            py_rep.mean_codebook_utilization,
            places=12,
        )
        self.assertEqual(len(js_rep["per_level"]), len(py_rep.per_level))
        for j_lvl, p_lvl in zip(js_rep["per_level"], py_rep.per_level):
            self.assertEqual(j_lvl["level"], p_lvl.level)
            self.assertEqual(j_lvl["codebook_size"], p_lvl.codebook_size)
            self.assertEqual(j_lvl["used_codes"], p_lvl.used_codes)
            self.assertEqual(j_lvl["dead_codes"], p_lvl.dead_codes)
            self.assertAlmostEqual(j_lvl["utilization"], p_lvl.utilization, places=12)
            self.assertAlmostEqual(j_lvl["entropy_bits"], p_lvl.entropy_bits, places=12)
            self.assertAlmostEqual(
                j_lvl["max_entropy_bits"], p_lvl.max_entropy_bits, places=12
            )
            self.assertAlmostEqual(
                j_lvl["normalized_entropy"], p_lvl.normalized_entropy, places=12
            )
        self.assertNotIn("health_score", js_rep)
        self.assertNotIn("grade", js_rep)

    def test_examples_sids_before_explicit_k_matches_audit_py(self) -> None:
        catalog = load_sids(SIDS_BEFORE_PATH)
        py_rep = audit_sids(catalog, codebook_sizes=[4, 4, 4])

        # Plain comma/whitespace text representation of the 12 codes
        plain_text = "\n".join(", ".join(str(t) for t in code) for code in catalog.codes)
        res_plain = _run_js_audit(plain_text, "4")
        self.assertTrue(res_plain["ok"], res_plain)
        rep_plain = res_plain["report"]
        self.assertEqual(rep_plain["format"], "plain")
        self.assertAlmostEqual(rep_plain["collision_rate"], 0.25, places=12)
        self.assertEqual(rep_plain["unique_base_codes"], 9)
        self.assertEqual(rep_plain["colliding_buckets"], 2)
        self.assertEqual(rep_plain["max_bucket_size"], 3)
        self.assertAlmostEqual(rep_plain["catalog_coverage"], 9 / 64, places=12)
        self.assertAlmostEqual(
            rep_plain["exact_uniform_unconstrained_invalid_rate"], 55 / 64, places=12
        )
        self._assert_matches_python_report(rep_plain, py_rep)

        # Raw JSONL from examples/sids_before.jsonl
        jsonl_text = SIDS_BEFORE_PATH.read_text(encoding="utf-8")
        res_jsonl = _run_js_audit(jsonl_text, 4)
        self.assertTrue(res_jsonl["ok"], res_jsonl)
        rep_jsonl = res_jsonl["report"]
        self.assertEqual(rep_jsonl["format"], "jsonl")
        self._assert_matches_python_report(rep_jsonl, py_rep)

    def test_examples_sids_before_inferred_k_matches_audit_py(self) -> None:
        catalog = load_sids(SIDS_BEFORE_PATH)
        py_rep = audit_sids(catalog)
        plain_text = "\n".join(" ".join(str(t) for t in code) for code in catalog.codes)

        res = _run_js_audit(plain_text, "")
        self.assertTrue(res["ok"], res)
        rep = res["report"]
        self.assertTrue(rep["codebook_inferred"])
        self.assertEqual(rep["codebook_size_source"], "inferred")
        self.assertEqual(rep["codebook_sizes"], [3, 3, 4])
        self.assertEqual(rep["id_space_size_str"], "36")
        self.assertAlmostEqual(rep["catalog_coverage"], 9 / 36, places=12)
        self.assertAlmostEqual(
            rep["exact_uniform_unconstrained_invalid_rate"], 27 / 36, places=12
        )
        self._assert_matches_python_report(rep, py_rep)

    def test_validation_errors_have_line_numbers(self) -> None:
        cases = [
            ("", "", "No semantic IDs"),
            ("   \n\n\t  ", "", "No semantic IDs"),
            ("0, 1, 2\n0, 1", "", "Line 2"),
            ("0, 1, 2\n\n0, -1, 2", "", "Line 3"),
            ("0, 1.5, 2", "", "Line 1"),
            ("0, abc, 2", "", "Line 1"),
            ("0,,2", "", "Line 1"),
            ("0, 1,", "", "Line 1"),
            ('{"id": "a", "sid": [0, 1]}\nnot-json', "", "Line 2"),
            ('{"id": "a", "sid": [0, 1]}\n{"id": "a", "sid": [0, 2]}', "", "Line 2"),
            ('{"id": "a", "sid": [0, -1]}', "", "Line 1"),
            ('{"id": "a", "sid": [0, true]}', "", "Line 1"),
        ]
        for text, k, expected_substr in cases:
            with self.subTest(text=text):
                res = _run_js_audit(text, k)
                self.assertFalse(res["ok"], f"Expected failure for {text!r}")
                self.assertIn(expected_substr, res["error"])

    def test_token_ge_k_and_invalid_k_errors(self) -> None:
        res_oob = _run_js_audit("0, 1, 2\n0, 3, 1", "3")
        self.assertFalse(res_oob["ok"])
        self.assertIn("Line 2", res_oob["error"])
        self.assertIn("level 1", res_oob["error"])
        self.assertIn("token 3", res_oob["error"])
        self.assertIn("K=3", res_oob["error"])

        for bad_k in ["0", "-2", "2.5", "abc", "1000001"]:
            with self.subTest(bad_k=bad_k):
                res = _run_js_audit("0, 0", bad_k)
                self.assertFalse(res["ok"])
                self.assertIn("Codebook size K", res["error"])

    def test_k_equals_1_and_large_id_space(self) -> None:
        res_k1 = _run_js_audit("0, 0\n0, 0", "1")
        self.assertTrue(res_k1["ok"], res_k1)
        rep = res_k1["report"]
        self.assertEqual(rep["id_space_size_str"], "1")
        self.assertEqual(rep["catalog_coverage"], 1.0)
        self.assertEqual(rep["exact_uniform_unconstrained_invalid_rate"], 0.0)
        for lvl in rep["per_level"]:
            self.assertEqual(lvl["normalized_entropy"], 0.0)

        # Huge K^L = 100000^10 = 10^50
        row = ", ".join(["0"] * 10)
        res_big = _run_js_audit(row, "100000")
        self.assertTrue(res_big["ok"], res_big)
        self.assertEqual(res_big["report"]["id_space_size_str"], "1" + "0" * 50)
        self.assertAlmostEqual(res_big["report"]["catalog_coverage"], 1e-50, places=55)
        self.assertEqual(
            res_big["report"]["exact_uniform_unconstrained_invalid_rate"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
