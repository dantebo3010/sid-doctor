"""Offline unit and smoke tests for preregistered experiment E6 (experiments/run_e6.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from sid_doctor.tokenizer import _sq_dist


def _load_run_e6_module():
    script_path = Path(__file__).resolve().parent.parent / "experiments" / "run_e6.py"
    spec = importlib.util.spec_from_file_location("run_e6_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_make_e6_svg_module():
    script_path = Path(__file__).resolve().parent.parent / "experiments" / "make_e6_svg.py"
    spec = importlib.util.spec_from_file_location("make_e6_svg_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestE6Experiment(unittest.TestCase):
    def test_preregistered_constants_match_protocol(self) -> None:
        run_e6 = _load_run_e6_module()
        self.assertEqual(run_e6.E6_EXPECTED_BYTES, 2_495_390)
        self.assertEqual(
            run_e6.E6_EXPECTED_SHA256,
            "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
        )
        self.assertEqual(run_e6.E6_EXPECTED_TRAIN_COUNT, 15_000)
        self.assertEqual(run_e6.E6_EXPECTED_TEST_COUNT, 4_500)
        self.assertEqual(run_e6.E6_EXPECTED_INTENT_COUNT, 150)
        self.assertEqual(run_e6.E6_DIM, 64)
        self.assertEqual(run_e6.E6_LEVELS, 3)
        self.assertEqual(run_e6.E6_CODEBOOK_SIZES, (2, 3, 4, 6, 8))
        self.assertEqual(run_e6.E6_SEEDS, (0, 1, 2, 3, 4))
        self.assertEqual(run_e6.E6_MAX_ITER, 20)
        self.assertEqual(run_e6.E6_BEAM_WIDTH, 16)
        self.assertEqual(run_e6.E6_NUM_RESULTS, 10)
        self.assertEqual(run_e6.E6_KS, (1, 5, 10))
        self.assertEqual(run_e6.E6_PRIMARY_K, 10)
        self.assertEqual(run_e6.E6_WALL_CLOCK_CAP_SECONDS, 1200.0)

    def test_telescoping_score_matches_exact_sq_dist_reduction(self) -> None:
        run_e6 = _load_run_e6_module()
        q = [0.5, -0.25, 0.75, 0.1]
        codebooks = [
            [[0.1, 0.2, 0.3, 0.4], [-0.2, 0.1, 0.0, -0.1]],
            [[0.3, -0.1, 0.2, 0.0], [0.0, 0.4, -0.2, 0.1]],
            [[-0.1, 0.0, 0.1, 0.2], [0.2, -0.3, 0.1, -0.2]],
        ]
        score_fn = run_e6.make_residual_centroid_score_fn(q, codebooks)
        q_norm_sq = sum(x * x for x in q)

        for c0 in range(2):
            s0 = score_fn(())[c0]
            for c1 in range(2):
                s1 = score_fn((c0,))[c1]
                for c2 in range(2):
                    s2 = score_fn((c0, c1))[c2]
                    reconstructed = [
                        codebooks[0][c0][d] + codebooks[1][c1][d] + codebooks[2][c2][d]
                        for d in range(4)
                    ]
                    expected = q_norm_sq - _sq_dist(q, reconstructed)
                    self.assertAlmostEqual(s0 + s1 + s2, expected, places=12)

    def test_spearman_rank_correlation(self) -> None:
        run_e6 = _load_run_e6_module()
        self.assertAlmostEqual(
            run_e6.spearman_rank_correlation([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            run_e6.spearman_rank_correlation([1.0, 2.0, 3.0, 4.0, 5.0], [50.0, 40.0, 30.0, 20.0, 10.0]),
            -1.0,
            places=12,
        )
        self.assertIsNone(
            run_e6.spearman_rank_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
        )
        # Tied ranks
        rho_ties = run_e6.spearman_rank_correlation([1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        self.assertIsNotNone(rho_ties)
        self.assertAlmostEqual(rho_ties, 0.9486832980505138, places=10)

    def test_build_embeddings_oov_and_zero_leakage(self) -> None:
        run_e6 = _load_run_e6_module()
        train_rows = [
            ("alpha beta", "a"),
            ("alpha gamma", "a"),
            ("delta epsilon", "b"),
            ("delta zeta", "b"),
        ]
        test_rows_1 = [("alpha beta", "a"), ("unseen_oov_word", "b")]
        test_rows_2 = [("completely different unseen_oov_word", "a"), ("alpha", "b")]

        cat1, qids1, targets1, vecs1, stats1 = run_e6.build_e6_embeddings(
            train_rows, test_rows_1, ["a", "b"], dim=16
        )
        cat2, _, _, _, _ = run_e6.build_e6_embeddings(
            train_rows, test_rows_2, ["a", "b"], dim=16
        )
        # Catalog prototypes must be identical regardless of test split contents.
        self.assertEqual(cat1.item_ids, ["intent:a", "intent:b"])
        self.assertEqual(cat1.vectors, cat2.vectors)
        self.assertEqual(qids1, ["clinc150_test_00000", "clinc150_test_00001"])
        self.assertEqual(targets1, ["intent:a", "intent:b"])
        # All-OOV test utterance maps to zero vector.
        self.assertEqual(vecs1[1], [0.0] * 16)
        self.assertEqual(stats1["zero_in_vocab_test_queries"], 1)
        # Unit-norm catalog prototypes.
        for vec in cat1.vectors:
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in vec)), 1.0, places=10)

    def test_integrity_abort_on_corrupted_input_cli(self) -> None:
        run_e6 = _load_run_e6_module()
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text('{"train": [], "test": []}', encoding="utf-8")
            out_path = Path(tmp) / "out.json"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = run_e6.main(
                    ["--input", str(bad_path), "--offline", "--output", str(out_path), "--quiet"]
                )
            self.assertEqual(rc, 1)
            self.assertIn("Stopping Rule 1", stderr_buf.getvalue())
            self.assertFalse(out_path.exists())

    def test_tiny_synthetic_end_to_end_smoke(self) -> None:
        run_e6 = _load_run_e6_module()
        intents = [f"i{i:02d}" for i in range(12)]
        train_rows = []
        test_rows = []
        for idx, intent in enumerate(intents):
            for j in range(4):
                train_rows.append((f"topic{idx} word{idx} common{j}", intent))
            for j in range(2):
                test_rows.append((f"topic{idx} word{idx} extra{j}", intent))

        catalog_ds, qids, targets, qvecs, embed_stats = run_e6.build_e6_embeddings(
            train_rows, test_rows, sorted(intents), dim=16
        )
        res = run_e6.run_e6_experiment(
            catalog_ds,
            qids,
            targets,
            qvecs,
            levels=3,
            codebook_sizes=(2, 3),
            seeds=(0, 1),
            max_iter=5,
            beam_width=8,
            num_results=5,
            ks=(1, 5),
            primary_k=5,
            embed_stats=embed_stats,
        )
        decoded = json.loads(json.dumps(res))
        self.assertEqual(decoded["experiment"], "E6")
        self.assertEqual(decoded["status"], "completed")
        self.assertIn(decoded["hypothesis"]["status"], ("supported", "falsified"))
        self.assertEqual(set(decoded["aggregates"].keys()), set(run_e6.E6_METHODS))
        for method in ("rkmeans_constrained", "random_constrained"):
            for k_str in ("2", "3"):
                for run in decoded["runs"][method][k_str]:
                    for cutoff in ("1", "5"):
                        self.assertEqual(run["per_k"][cutoff]["invalid_prediction_rate"], 0.0)
                        self.assertEqual(run["per_k"][cutoff]["duplicate_prediction_rate"], 0.0)

    def test_make_e6_svg_regenerates_valid_xml_from_json(self) -> None:
        make_e6_svg = _load_make_e6_svg_module()
        repo_root = Path(__file__).resolve().parent.parent
        json_path = repo_root / "experiments" / "results" / "e6_clinc150_proxy.json"
        committed_svg_path = repo_root / "examples" / "e6-cce-inflation.svg"
        self.assertTrue(json_path.exists())
        self.assertTrue(committed_svg_path.exists())

        data = json.loads(json_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "e6_a.svg"
            out_b = Path(tmp) / "e6_b.svg"
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc_a = make_e6_svg.main(["--input", str(json_path), "--output", str(out_a)])
                rc_b = make_e6_svg.main(["--input", str(json_path), "--output", str(out_b)])
            self.assertEqual(rc_a, 0)
            self.assertEqual(rc_b, 0)

            svg_a = out_a.read_text(encoding="utf-8")
            svg_b = out_b.read_text(encoding="utf-8")
            self.assertEqual(svg_a, svg_b)
            self.assertEqual(svg_a, committed_svg_path.read_text(encoding="utf-8"))

            root = ET.fromstring(svg_a)
            ns = "{http://www.w3.org/2000/svg}"
            self.assertEqual(root.tag, f"{ns}svg")
            self.assertEqual(root.attrib.get("role"), "img")
            self.assertEqual(root.attrib.get("aria-labelledby"), "e6-title e6-desc")
            title_el = root.find(f"{ns}title")
            desc_el = root.find(f"{ns}desc")
            self.assertIsNotNone(title_el)
            self.assertIsNotNone(desc_el)
            self.assertTrue(bool(title_el.text and title_el.text.strip()))
            self.assertTrue(bool(desc_el.text and desc_el.text.strip()))

            # No external scripts, images, or remote font/URL references
            lower_svg = svg_a.lower()
            self.assertNotIn("<script", lower_svg)
            self.assertNotIn("<image", lower_svg)
            self.assertNotIn("https://", lower_svg)
            self.assertNotIn("@import", lower_svg)

            # Verify values derived from JSON appear in the generated SVG
            primary_k = str(data["hypothesis"]["primary_k"])
            agg = data["aggregates"]["rkmeans_constrained"]
            for k_val in data["config"]["codebook_sizes"]:
                k_str = str(k_val)
                coll = agg[k_str]["catalog_diagnostics"]["pre_suffix_collision_rate"]
                infl = agg[k_str]["per_k"][primary_k]["ndcg_inflation_ratio"]
                self.assertIn(f"K={k_val}", svg_a)
                self.assertIn(f"{coll['mean']:.4f} ± {coll['std']:.4f}", svg_a)
                self.assertIn(f"{infl['mean']:.4f} ± {infl['std']:.4f}", svg_a)

            rho = data["spearman"]["rkmeans_constrained"]["spearman_rho"]
            self.assertIn(f"{rho:.4f}", svg_a)
            self.assertIn("CLINC150 proxy", svg_a)
            self.assertIn("hashed TF-IDF", svg_a)
            self.assertIn("zero-parameter centroid scorer (not seq2seq)", svg_a)
            self.assertIn(f"N={data['config']['n_catalog_items']} intent prototypes", svg_a)
            self.assertIn(f"{data['config']['n_queries']} held-out test queries", svg_a)
            self.assertIn(f"preregistered {str(data['hypothesis']['status']).upper()}", svg_a)

            # Missing input returns exit code 1 cleanly
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc_missing = make_e6_svg.main(
                    ["--input", str(Path(tmp) / "missing.json"), "--output", str(out_a)]
                )
            self.assertEqual(rc_missing, 1)

    def test_readme_e6_hook_matches_results_json(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        readme_lines = (repo_root / "README.md").read_text(encoding="utf-8").splitlines()
        top_section = "\n".join(readme_lines[:60])
        data = json.loads(
            (repo_root / "experiments" / "results" / "e6_clinc150_proxy.json").read_text(
                encoding="utf-8"
            )
        )
        hyp = data["hypothesis"]
        c2 = hyp["conjunct_2_monotonic_inflation_tracking"]
        c3 = hyp["conjunct_3_substantial_inflation_gap"]

        k2_coll = c2["pre_suffix_collision_rate_means"][0]
        k8_coll = c2["pre_suffix_collision_rate_means"][-1]
        k2_infl = c3["mean_ndcg_inflation_ratio_at_low_k"]
        k8_infl = c3["mean_ndcg_inflation_ratio_at_high_k"]
        rho = c2["spearman_rho"]

        expected_snippets = [
            hyp["status"].upper(),
            f"{k2_infl:.4f}",
            f"{k2_coll:.4f}",
            f"K={c3['low_capacity_k']}",
            f"{k8_infl:.4f}",
            f"{k8_coll:.4f}",
            f"K={c3['high_capacity_k']}",
            f"Spearman `{rho:.1f}`",
            f"N={data['config']['n_catalog_items']}",
            "CLINC150 proxy",
            "hashed TF-IDF",
            "Zhang et al.",
            "experiments/E6_PROTOCOL.md",
            "experiments/results/e6_clinc150_proxy.json",
            "examples/e6-cce-inflation.svg",
            "https://deep1blue.github.io/sid-doctor/#sec-e6",
        ]
        for snippet in expected_snippets:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, top_section)


if __name__ == "__main__":
    unittest.main()
