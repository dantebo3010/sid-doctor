"""Offline unit tests for CLINC150 loader, hashed TF-IDF, cache/input, and reports.

Uses only tiny invented fixtures — no network calls and no real dataset utterances.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor.cli import main
from sid_doctor.clinc150 import (
    DEFAULT_CACHE_FILENAME,
    fetch_clinc150_bytes,
    hashed_tfidf_embeddings,
    load_clinc150_catalog,
    parse_clinc150_split,
    tokenize_text,
)


def _tiny_fixture_bytes() -> bytes:
    payload = {
        "val": [
            ["alpha beta gamma", "intent_a"],
            ["alpha delta epsilon", "intent_a"],
            ["zeta eta theta", "intent_b"],
            ["zeta iota kappa", "intent_b"],
            ["lambda mu nu", "intent_c"],
            ["lambda xi omicron", "intent_c"],
            ["pi rho sigma", "intent_d"],
            ["pi tau upsilon", "intent_d"],
            ["phi chi psi", "intent_e"],
            ["phi omega alpha", "intent_e"],
            ["beta zeta lambda", "intent_f"],
            ["gamma theta nu", "intent_f"],
        ],
        "test": [
            ["alpha pi", "intent_a"],
            ["zeta phi", "intent_b"],
        ],
    }
    return json.dumps(payload).encode("utf-8")


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestClinc150Parser(unittest.TestCase):
    def test_parse_valid_split_and_intent_count(self) -> None:
        raw = _tiny_fixture_bytes()
        item_ids, utterances, n_intents = parse_clinc150_split(raw, split="val")
        self.assertEqual(len(item_ids), 12)
        self.assertEqual(len(utterances), 12)
        self.assertEqual(n_intents, 6)
        self.assertEqual(item_ids[0], "clinc150_val_00000")
        self.assertEqual(item_ids[-1], "clinc150_val_00011")

    def test_parse_missing_split_lists_available(self) -> None:
        raw = _tiny_fixture_bytes()
        with self.assertRaises(ValueError) as ctx:
            parse_clinc150_split(raw, split="nonexistent")
        self.assertIn("Available splits: test, val", str(ctx.exception))

    def test_parse_malformed_json_and_rows(self) -> None:
        with self.assertRaises(ValueError):
            parse_clinc150_split(b"{not-json", split="val")
        with self.assertRaises(ValueError):
            parse_clinc150_split(json.dumps({"val": [["only_one"]]}).encode("utf-8"), split="val")
        with self.assertRaises(ValueError):
            parse_clinc150_split(json.dumps({"val": []}).encode("utf-8"), split="val")


class TestHashedTfIdf(unittest.TestCase):
    def test_determinism_and_l2_normalization(self) -> None:
        texts = [
            "alpha beta gamma",
            "alpha delta epsilon",
            "zeta eta theta",
            "lambda mu nu",
        ]
        v1 = hashed_tfidf_embeddings(texts, dim=16, include_bigrams=True)
        v2 = hashed_tfidf_embeddings(texts, dim=16, include_bigrams=True)
        self.assertEqual(v1, v2)
        self.assertEqual(len(v1), 4)
        for vec in v1:
            self.assertEqual(len(vec), 16)
            norm = math.sqrt(sum(x * x for x in vec))
            self.assertAlmostEqual(norm, 1.0, places=9)

    def test_unigrams_vs_bigrams(self) -> None:
        tokens_uni = tokenize_text("Alpha Beta Gamma", include_bigrams=False)
        tokens_bi = tokenize_text("Alpha Beta Gamma", include_bigrams=True)
        self.assertEqual(tokens_uni, ["ug:alpha", "ug:beta", "ug:gamma"])
        self.assertEqual(
            tokens_bi,
            ["ug:alpha", "ug:beta", "ug:gamma", "bg:alpha_beta", "bg:beta_gamma"],
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            hashed_tfidf_embeddings([], dim=16)
        with self.assertRaises(ValueError):
            hashed_tfidf_embeddings(["hello"], dim=0)


class TestClinc150CacheAndOffline(unittest.TestCase):
    def test_local_input_computes_sha256_and_size(self) -> None:
        raw = _tiny_fixture_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "custom.json"
            local.write_bytes(raw)
            got_raw, sha256, source, observed, matches = fetch_clinc150_bytes(
                input_path=local,
                offline=True,
            )
            self.assertEqual(got_raw, raw)
            self.assertEqual(sha256, expected_sha)
            self.assertEqual(source, "local:custom.json")
            self.assertEqual(observed, len(raw))
            self.assertFalse(matches)

    def test_missing_input_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            fetch_clinc150_bytes(input_path="/nonexistent/clinc150.json", offline=True)

    def test_offline_without_cache_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx:
                fetch_clinc150_bytes(cache_dir=tmp, offline=True)
            self.assertIn("--offline", str(ctx.exception))
            self.assertIn("--input", str(ctx.exception))

    def test_cache_hit_works_offline_and_warns_on_size_mismatch(self) -> None:
        raw = _tiny_fixture_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / DEFAULT_CACHE_FILENAME
            cache_file.write_bytes(raw)
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                got_raw, sha256, source, observed, matches = fetch_clinc150_bytes(
                    cache_dir=tmp,
                    offline=True,
                )
            self.assertEqual(got_raw, raw)
            self.assertEqual(sha256, hashlib.sha256(raw).hexdigest())
            self.assertTrue(source.startswith("cache:"))
            self.assertEqual(observed, len(raw))
            self.assertFalse(matches)
            self.assertIn("warning:", stderr_buf.getvalue())


class TestClinc150CLIAndReports(unittest.TestCase):
    def test_cli_clinc150_offline_report_svg_and_json(self) -> None:
        raw = _tiny_fixture_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "fixture.json"
            fixture.write_bytes(raw)
            md_path = tmp_path / "clinc_report.md"
            svg_path = tmp_path / "clinc_health.svg"

            code, out, err = _run_cli(
                [
                    "clinc150",
                    "--input",
                    str(fixture),
                    "--offline",
                    "--split",
                    "val",
                    "--dim",
                    "16",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "100",
                    "--seed",
                    "42",
                    "--report",
                    str(md_path),
                    "--svg",
                    str(svg_path),
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=f"stderr was: {err}")
            self.assertEqual(err, "")

            data = json.loads(out)
            self.assertEqual(data["source"], "clinc150:val")
            self.assertEqual(data["n_items"], 12)
            self.assertEqual(data["unique_full_codes"], 12)
            self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)
            self.assertFalse(data["balanced"])
            self.assertIn("metadata", data)
            self.assertFalse(data["metadata"]["config"]["balanced"])
            self.assertEqual(data["metadata"]["sha256"], expected_sha)
            self.assertEqual(data["metadata"]["n_intents"], 6)
            self.assertIn("NOT neural embeddings", data["metadata"]["embedding_method"])

            # Markdown report contains provenance & SHA-256, never raw utterances
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("## Dataset Provenance & Configuration", md)
            self.assertIn(expected_sha, md)
            self.assertIn("CC BY 3.0", md)
            self.assertIn("NOT neural embeddings", md)
            self.assertNotIn("alpha beta gamma", md)

            # SVG visual is well-formed and contains measured score + SHA prefix
            svg = svg_path.read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg "))
            self.assertIn("</svg>", svg)
            self.assertIn(f"{data['health_score']:.1f}/100", svg)
            self.assertIn(expected_sha[:16], svg)

    def test_load_clinc150_catalog_unsupervised_provenance(self) -> None:
        raw = _tiny_fixture_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fixture.json"
            fixture.write_bytes(raw)
            cat = load_clinc150_catalog(
                split="test",
                dim=12,
                include_bigrams=False,
                input_path=fixture,
                offline=True,
            )
            self.assertEqual(cat.dataset.n_items, 2)
            self.assertEqual(cat.dataset.dim, 12)
            self.assertEqual(cat.provenance.n_intents, 2)
            self.assertEqual(cat.provenance.ngrams, "word unigrams")
            self.assertIn("unsupervised", cat.provenance.tokenizer_supervision)

    def test_clinc150_export_sids_round_trip(self) -> None:
        raw = _tiny_fixture_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fixture.json"
            sids_path = Path(tmp) / "clinc_sids.jsonl"
            fixture.write_bytes(raw)

            code, out, err = _run_cli(
                [
                    "clinc150",
                    "--input",
                    str(fixture),
                    "--offline",
                    "--dim",
                    "16",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "3",
                    "--samples",
                    "50",
                    "--seed",
                    "42",
                    "--export-sids",
                    str(sids_path),
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=f"stderr was: {err}")
            self.assertEqual(err, "")
            check_data = json.loads(out)
            self.assertTrue(sids_path.exists())

            acode, aout, aerr = _run_cli(
                ["audit", str(sids_path), "--codebook-size", "3", "--json"]
            )
            self.assertEqual(acode, 0, msg=f"stderr was: {aerr}")
            self.assertEqual(aerr, "")
            audit_data = json.loads(aout)
            self.assertEqual(audit_data["n_items"], 12)
            self.assertEqual(audit_data["levels"], 2)
            self.assertEqual(audit_data["collision_count"], check_data["collision_count"])
            self.assertEqual(audit_data["unique_base_codes"], check_data["unique_base_codes"])

    def test_clinc150_balanced_cli_flag(self) -> None:
        raw = _tiny_fixture_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "fixture.json"
            fixture.write_bytes(raw)
            md_path = tmp_path / "clinc_bal.md"
            svg_path = tmp_path / "clinc_bal.svg"

            code, out, err = _run_cli(
                [
                    "clinc150",
                    "--input",
                    str(fixture),
                    "--offline",
                    "--dim",
                    "16",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "50",
                    "--seed",
                    "42",
                    "--balanced",
                    "--report",
                    str(md_path),
                    "--svg",
                    str(svg_path),
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=f"stderr was: {err}")
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertTrue(data["balanced"])
            self.assertTrue(data["metadata"]["config"]["balanced"])
            self.assertAlmostEqual(data["prefix_imbalance"], 1.0)  # 12 / 4 == 3 exact
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("balanced (greedy, cap ceil(n/k))", md)
            self.assertIn("`balanced=True`", md)
            svg = svg_path.read_text(encoding="utf-8")
            self.assertIn("balanced (greedy)", svg)

    def test_cli_clinc150_tokenizer_pq_offline(self) -> None:
        raw = _tiny_fixture_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tiny.json"
            fixture.write_bytes(raw)
            code, out, err = _run_cli(
                [
                    "clinc150",
                    "--offline",
                    "--input",
                    str(fixture),
                    "--dim",
                    "16",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--max-iter",
                    "10",
                    "--samples",
                    "50",
                    "--seed",
                    "42",
                    "--tokenizer",
                    "pq",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertEqual(err, "")
            data = json.loads(out)
            self.assertEqual(data["tokenizer"], "pq")
            self.assertEqual(data["metadata"]["config"]["tokenizer"], "pq")
            self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
