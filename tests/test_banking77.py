"""Offline unit tests for BANKING77 CSV loading, byte-size checks, and E3 logic.

Uses only tiny synthetic CSV fixtures in temporary directories — no network calls
and no bundled dataset text.
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from sid_doctor.banking77 import (
    DEFAULT_CACHE_FILENAME,
    fetch_banking77_bytes,
    load_banking77_catalog,
    parse_banking77_csv,
)
from sid_doctor.cli import main
from sid_doctor.stability import evaluate_e3_hypothesis, run_e3_experiment


def _tiny_csv_bytes() -> bytes:
    lines = [
        "text,category",
        '"alpha beta, gamma",cat_a',
        '"alpha beta, gamma",cat_a',  # intentional duplicate row: must NOT deduplicate
        "delta epsilon zeta,cat_b",
        "delta eta theta,cat_b",
        "iota kappa lambda,cat_c",
        "iota mu nu,cat_c",
        "xi omicron pi,cat_d",
        "xi rho sigma,cat_d",
        "tau upsilon phi,cat_e",
        "tau chi psi,cat_e",
        "omega alpha delta,cat_f",
        "beta zeta lambda,cat_f",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


class TestBanking77CsvParser(unittest.TestCase):
    def test_parses_header_preserves_duplicates_and_counts_labels(self) -> None:
        raw = _tiny_csv_bytes()
        item_ids, texts, n_labels, header, text_col, label_col = parse_banking77_csv(raw)
        self.assertEqual(header, ["text", "category"])
        self.assertEqual(text_col, "text")
        self.assertEqual(label_col, "category")
        self.assertEqual(len(item_ids), 12)
        self.assertEqual(len(texts), 12)
        self.assertEqual(texts[0], "alpha beta, gamma")
        self.assertEqual(texts[1], "alpha beta, gamma")
        self.assertEqual(n_labels, 6)
        self.assertEqual(item_ids[0], "banking77_test_00000")
        self.assertEqual(item_ids[-1], "banking77_test_00011")

    def test_handles_reversed_columns_alt_names_and_utf8_bom(self) -> None:
        raw = "\ufeffintent,utterance\ncat_x,one two three\ncat_y,four five six\n".encode("utf-8")
        item_ids, texts, n_labels, header, text_col, label_col = parse_banking77_csv(raw)
        self.assertEqual(header, ["intent", "utterance"])
        self.assertEqual(text_col, "utterance")
        self.assertEqual(label_col, "intent")
        self.assertEqual(texts, ["one two three", "four five six"])
        self.assertEqual(n_labels, 2)
        self.assertEqual(len(item_ids), 2)

    def test_malformed_csv_raises_clear_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_banking77_csv(b"")
        with self.assertRaises(ValueError):
            parse_banking77_csv(b"only_one_col\nvalue\n")
        with self.assertRaises(ValueError):
            parse_banking77_csv(b"col_a,col_b\nfoo,bar\n")
        with self.assertRaises(ValueError):
            parse_banking77_csv(b"text,category\n")
        with self.assertRaises(ValueError):
            parse_banking77_csv(b"text,category\nonly_text_no_comma\n")
        with self.assertRaises(ValueError):
            parse_banking77_csv(b"text,category\n   ,cat_a\n")


class TestBanking77CacheAndOffline(unittest.TestCase):
    def test_local_input_records_sha256_and_size(self) -> None:
        raw = _tiny_csv_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "tiny.csv"
            local.write_bytes(raw)
            got_raw, sha256, source, observed, matches = fetch_banking77_bytes(
                input_path=local,
                offline=True,
            )
            self.assertEqual(got_raw, raw)
            self.assertEqual(sha256, expected_sha)
            self.assertEqual(source, "local:tiny.csv")
            self.assertEqual(observed, len(raw))
            self.assertFalse(matches)

    def test_missing_input_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            fetch_banking77_bytes(input_path="/nonexistent/test.csv", offline=True)

    def test_offline_without_cache_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx:
                fetch_banking77_bytes(cache_dir=tmp, offline=True)
            self.assertIn("--offline", str(ctx.exception))
            self.assertIn("--input", str(ctx.exception))

    def test_cache_size_mismatch_stops_with_clear_error(self) -> None:
        raw = _tiny_csv_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / DEFAULT_CACHE_FILENAME
            cache_file.write_bytes(raw)
            with self.assertRaises(ValueError) as ctx:
                fetch_banking77_bytes(cache_dir=tmp, offline=True)
            self.assertIn("size mismatch", str(ctx.exception))
            self.assertIn("239961", str(ctx.exception))

    def test_cache_exact_size_match_succeeds_offline(self) -> None:
        raw = _tiny_csv_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / DEFAULT_CACHE_FILENAME
            cache_file.write_bytes(raw)
            got_raw, sha256, source, observed, matches = fetch_banking77_bytes(
                cache_dir=tmp,
                offline=True,
                expected_bytes=len(raw),
            )
            self.assertEqual(got_raw, raw)
            self.assertEqual(sha256, hashlib.sha256(raw).hexdigest())
            self.assertTrue(source.startswith("cache:"))
            self.assertEqual(observed, len(raw))
            self.assertTrue(matches)


class TestE3HypothesisAndRunner(unittest.TestCase):
    def test_evaluate_e3_hypothesis_verdicts_and_boundaries(self) -> None:
        def _rk(uniq_range: float, p1_ari: float, full_ari: float = 0.10) -> dict:
            return {
                "metrics_summary": {"uniqueness": {"range": uniq_range}},
                "stability_ari": {
                    "prefix_1": {"summary": {"mean": p1_ari}},
                    "full_base": {"summary": {"mean": full_ari}},
                },
            }

        # Supported: range < 0.05 AND prefix1_ari <= 0.30 (including exact 0.30 boundary)
        v_sup = evaluate_e3_hypothesis(_rk(0.018, 0.30))
        self.assertEqual(v_sup["status"], "supported")
        self.assertTrue(v_sup["supported"])
        self.assertTrue(v_sup["uniqueness_stable"])
        self.assertTrue(v_sup["prefix1_ari_within_threshold"])

        # Falsified: range == 0.05 (strict < 0.05 required)
        v_rng = evaluate_e3_hypothesis(_rk(0.05, 0.15))
        self.assertEqual(v_rng["status"], "falsified")
        self.assertFalse(v_rng["uniqueness_stable"])
        self.assertTrue(v_rng["prefix1_ari_within_threshold"])

        # Falsified: prefix1_ari > 0.30
        v_ari = evaluate_e3_hypothesis(_rk(0.01, 0.31))
        self.assertEqual(v_ari["status"], "falsified")
        self.assertTrue(v_ari["uniqueness_stable"])
        self.assertFalse(v_ari["prefix1_ari_within_threshold"])

    def test_load_catalog_and_run_e3_end_to_end_offline(self) -> None:
        raw = _tiny_csv_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tiny_test.csv"
            fixture.write_bytes(raw)
            catalog = load_banking77_catalog(
                dim=12,
                include_bigrams=True,
                input_path=fixture,
                offline=True,
            )
            self.assertEqual(catalog.dataset.n_items, 12)
            self.assertEqual(catalog.dataset.dim, 12)
            self.assertEqual(catalog.provenance.n_labels, 6)
            self.assertEqual(catalog.provenance.sha256, expected_sha)
            self.assertFalse(catalog.provenance.deduplicated)
            self.assertEqual(catalog.provenance.csv_header, ["text", "category"])

            res = run_e3_experiment(
                catalog.dataset,
                levels=3,
                codebook_size=4,
                max_iter=8,
                seeds=[0, 1, 2],
                provenance=catalog.provenance.to_dict(),
            )
            decoded = json.loads(json.dumps(res))
            self.assertEqual(decoded["experiment"], "E3")
            self.assertEqual(decoded["config"]["n_items"], 12)
            self.assertEqual(decoded["config"]["seeds"], [0, 1, 2])
            self.assertIn(decoded["hypothesis"]["status"], ("supported", "falsified"))
            self.assertIsNone(
                decoded["tokenizers"]["random"]["metrics_summary"]["final_reconstruction_mse"]
            )
            for tok_name in ("rkmeans", "pq", "random"):
                tok = decoded["tokenizers"][tok_name]
                self.assertEqual(len(tok["runs"]), 3)
                for p_key in ("prefix_1", "prefix_2", "full_base"):
                    self.assertEqual(tok["stability_ari"][p_key]["n_pairs"], 3)
                for run in tok["runs"]:
                    self.assertAlmostEqual(
                        run["uniqueness"] + run["pre_suffix_collision_rate"],
                        1.0,
                        places=12,
                    )


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = main(args)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestBanking77CLIAndReports(unittest.TestCase):
    def test_cli_banking77_offline_json_report_svg_and_provenance(self) -> None:
        raw = _tiny_csv_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "tiny_test.csv"
            fixture.write_bytes(raw)
            md_path = tmp_path / "banking77_report.md"
            svg_path = tmp_path / "banking77_health.svg"

            code, out, err = _run_cli(
                [
                    "banking77",
                    "--input",
                    str(fixture),
                    "--offline",
                    "--dim",
                    "16",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--max-iter",
                    "10",
                    "--samples",
                    "100",
                    "--temperature",
                    "0.8",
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
            self.assertEqual(data["source"], "banking77:test")
            self.assertEqual(data["n_items"], 12)
            self.assertEqual(data["unique_full_codes"], 12)
            self.assertEqual(data["trie_constrained_invalid_rate"], 0.0)
            self.assertFalse(data["balanced"])

            meta = data["metadata"]
            self.assertIn("BANKING77", meta["dataset_name"])
            self.assertIn("CC-BY-4.0", meta["license_name"])
            self.assertEqual(meta["split"], "test")
            self.assertEqual(meta["sha256"], expected_sha)
            self.assertEqual(meta["observed_bytes"], len(raw))
            self.assertEqual(meta["expected_bytes"], 239961)
            self.assertFalse(meta["size_matches_expected"])
            self.assertEqual(meta["csv_header"], ["text", "category"])
            self.assertEqual(meta["text_column"], "text")
            self.assertEqual(meta["label_column"], "category")
            self.assertFalse(meta["deduplicated"])
            self.assertEqual(meta["n_items"], 12)
            self.assertEqual(meta["n_labels"], 6)
            self.assertEqual(meta["embedding_dim"], 16)
            self.assertEqual(meta["ngrams"], "word unigrams + bigrams")
            self.assertIn("NOT neural embeddings", meta["embedding_method"])
            self.assertIn("unsupervised", meta["tokenizer_supervision"])
            self.assertEqual(meta["input_source"], "local:tiny_test.csv")
            self.assertEqual(
                meta["config"],
                {
                    "split": "test",
                    "dim": 16,
                    "bigrams": True,
                    "levels": 2,
                    "codebook_size": 4,
                    "max_iter": 10,
                    "tokenizer": "rkmeans",
                    "balanced": False,
                    "samples": 100,
                    "temperature": 0.8,
                    "seed": 42,
                },
            )
            self.assertNotIn("clinc150", out.lower())
            self.assertNotIn("data_full.json", out)

            md = md_path.read_text(encoding="utf-8")
            self.assertIn("## Dataset Provenance & Configuration", md)
            self.assertIn("BANKING77", md)
            self.assertIn("CC-BY-4.0", md)
            self.assertIn(expected_sha, md)
            self.assertIn("banking_data/test.csv", md)
            self.assertIn("6 labels", md)
            self.assertIn("NOT neural embeddings", md)
            self.assertNotIn("alpha beta, gamma", md)
            self.assertNotIn("clinc150", md.lower())
            self.assertNotIn("data_full.json", md)

            svg = svg_path.read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg "))
            self.assertIn("</svg>", svg)
            ET.fromstring(svg)
            self.assertIn("BANKING77 (test)", svg)
            self.assertIn("6 Labels", svg)
            self.assertIn(f"{data['health_score']:.1f}/100", svg)
            self.assertIn(f"test.csv sha256:{expected_sha[:16]}...", svg)
            self.assertIn("on real text vectors", svg)
            self.assertNotIn("clinc150", svg.lower())
            self.assertNotIn("data_full.json", svg)

    def test_cli_banking77_terminal_output_and_unigrams_only(self) -> None:
        raw = _tiny_csv_bytes()
        expected_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tiny_test.csv"
            fixture.write_bytes(raw)
            code, out, err = _run_cli(
                [
                    "banking77",
                    "--input",
                    str(fixture),
                    "--offline",
                    "--dim",
                    "12",
                    "--unigrams-only",
                    "--levels",
                    "2",
                    "--codebook-size",
                    "4",
                    "--samples",
                    "50",
                    "--seed",
                    "7",
                ]
            )
            self.assertEqual(code, 0, msg=f"stderr was: {err}")
            self.assertEqual(err, "")
            self.assertIn("Source: banking77:test", out)
            self.assertIn("BANKING77", out)
            self.assertIn("6 labels", out)
            self.assertIn("word unigrams", out)
            self.assertNotIn("bigrams", out)
            self.assertIn("NOT neural embeddings", out)
            self.assertIn("CC-BY-4.0", out)
            self.assertIn(expected_sha, out)
            self.assertNotIn("clinc150", out.lower())
            self.assertNotIn("data_full.json", out)

    def test_cli_banking77_offline_missing_cache_and_missing_input_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = _run_cli(
                ["banking77", "--cache-dir", tmp, "--offline"]
            )
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertTrue(err.startswith("error:"))
            self.assertIn("--offline", err)
            self.assertIn("--input", err)

            code_in, out_in, err_in = _run_cli(
                ["banking77", "--input", str(Path(tmp) / "missing.csv"), "--offline"]
            )
            self.assertEqual(code_in, 1)
            self.assertEqual(out_in, "")
            self.assertTrue(err_in.startswith("error:"))
            self.assertIn("not found", err_in)

    def test_cli_banking77_export_sids_round_trip(self) -> None:
        raw = _tiny_csv_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tiny_test.csv"
            sids_path = Path(tmp) / "banking77_sids.jsonl"
            fixture.write_bytes(raw)

            code, out, err = _run_cli(
                [
                    "banking77",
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

    def test_cli_banking77_balanced_flag(self) -> None:
        raw = _tiny_csv_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "tiny_test.csv"
            fixture.write_bytes(raw)
            md_path = tmp_path / "banking77_bal.md"
            svg_path = tmp_path / "banking77_bal.svg"

            code, out, err = _run_cli(
                [
                    "banking77",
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
            self.assertAlmostEqual(data["prefix_imbalance"], 1.0)
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("balanced (greedy, cap ceil(n/k))", md)
            self.assertIn("`balanced=True`", md)
            svg = svg_path.read_text(encoding="utf-8")
            self.assertIn("balanced (greedy)", svg)

    def test_cli_banking77_tokenizer_pq_offline(self) -> None:
        raw = _tiny_csv_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tiny_test.csv"
            fixture.write_bytes(raw)
            code, out, err = _run_cli(
                [
                    "banking77",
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
