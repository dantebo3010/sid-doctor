"""Offline unit tests for preregistered experiment E5 (experiments/run_e5.py)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from sid_doctor.data import generate_synthetic_embeddings


def _load_run_e5_module():
    script_path = Path(__file__).resolve().parent.parent / "experiments" / "run_e5.py"
    spec = importlib.util.spec_from_file_location("run_e5_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_float32_npy(vectors: list[list[float]]) -> bytes:
    n_items = len(vectors)
    dim = len(vectors[0])
    shape = (n_items, dim)
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin-1")
    prefix_len = 10
    pad_len = (64 - ((prefix_len + len(header_bytes) + 1) % 64)) % 64
    header_padded = header_bytes + (b" " * pad_len) + b"\n"
    flat = [val for vec in vectors for val in vec]
    payload = struct.pack(f"<{n_items * dim}f", *flat)
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + payload


def _l2_normalize_vectors(vectors: list[list[float]]) -> list[list[float]]:
    normed: list[list[float]] = []
    for vec in vectors:
        norm = math.sqrt(sum(v * v for v in vec))
        normed.append([v / norm for v in vec])
    return normed


def _make_fake_e4_json(
    *,
    n_items: int,
    dim: int,
    codebook_size: int = 24,
    levels: int = 3,
    npy_sha256: str = "a" * 64,
    npy_bytes: int = 1024,
    seeds: list[int] | None = None,
) -> dict:
    seed_list = [0, 1, 2, 3, 4] if seeds is None else seeds
    runs = []
    for idx, s in enumerate(seed_list):
        uniq = 0.20 + 0.02 * idx
        runs.append(
            {
                "n_items": n_items,
                "unique_base_codes": int(round(uniq * n_items)),
                "uniqueness": uniq,
                "pre_suffix_collision_rate": 1.0 - uniq,
                "mean_codebook_utilization": 1.0,
                "level0_normalized_entropy": 0.95,
                "final_reconstruction_mse": 0.58 - 0.001 * idx,
                "runtime_ms": 100.0 + idx,
                "seed": s,
            }
        )

    p1_pairs = []
    full_pairs = []
    for i, sa in enumerate(seed_list):
        for sb in seed_list[i + 1 :]:
            p1_pairs.append({"seed_a": sa, "seed_b": sb, "ari": 0.50 + 0.01 * (sa + sb)})
            full_pairs.append({"seed_a": sa, "seed_b": sb, "ari": 0.35 + 0.01 * (sa + sb)})

    return {
        "experiment": "E4",
        "config": {
            "source": "clinc150:val:all-MiniLM-L6-v2",
            "n_items": n_items,
            "dim": dim,
            "levels": levels,
            "codebook_size": codebook_size,
            "max_iter": 20,
            "seeds": seed_list,
        },
        "provenance": {
            "dataset": {"dataset_name": "CLINC150", "split": "val", "n_items": n_items},
            "model": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "embedding_dim": dim},
            "item_order_note": "Rows 0..N-1 match split order.",
        },
        "hashes": {
            "embeddings_npy": {
                "filename": "clinc150_val_minilm_l6_v2.npy",
                "sha256": npy_sha256,
                "observed_bytes": npy_bytes,
            }
        },
        "tokenizers": {
            "rkmeans": {
                "runs": runs,
                "stability_ari": {
                    "prefix_1": {"prefix_len": 1, "n_pairs": len(p1_pairs), "pairs": p1_pairs},
                    "full_base": {"prefix_len": levels, "n_pairs": len(full_pairs), "pairs": full_pairs},
                },
            }
        },
    }


class TestE5Experiment(unittest.TestCase):
    def test_preregistered_config_code_space_sizes(self) -> None:
        run_e5 = _load_run_e5_module()
        self.assertEqual(run_e5.E5_BASELINE_CONFIG.codebook_size, 24)
        self.assertEqual(run_e5.E5_BASELINE_CONFIG.levels, 3)
        self.assertEqual(run_e5.E5_BASELINE_CONFIG.id_space_size, 13_824)

        by_name = {cfg.name: cfg for cfg in run_e5.E5_NEW_CONFIGS}
        self.assertEqual(set(by_name.keys()), {"k48_l3", "k24_l4"})
        self.assertEqual(by_name["k48_l3"].codebook_size, 48)
        self.assertEqual(by_name["k48_l3"].levels, 3)
        self.assertEqual(by_name["k48_l3"].id_space_size, 110_592)

        self.assertEqual(by_name["k24_l4"].codebook_size, 24)
        self.assertEqual(by_name["k24_l4"].levels, 4)
        self.assertEqual(by_name["k24_l4"].id_space_size, 331_776)

        with self.assertRaises(ValueError):
            run_e5.CapacityConfig(name="", codebook_size=24, levels=3)
        with self.assertRaises(ValueError):
            run_e5.CapacityConfig(name="bad_k", codebook_size=1, levels=3)
        with self.assertRaises(ValueError):
            run_e5.CapacityConfig(name="bad_l", codebook_size=24, levels=0)

    def test_evaluate_e5_hypothesis_supported_and_falsified(self) -> None:
        run_e5 = _load_run_e5_module()

        baseline = {
            "codebook_size": 24,
            "levels": 3,
            "id_space_size": 13_824,
            "seeds": [0, 1, 2],
            "metrics_summary": {"uniqueness": {"mean": 0.25}},
        }

        def _cfg_res(k: int, l: int, mean_u: float) -> dict:
            return {
                "codebook_size": k,
                "levels": l,
                "id_space_size": k**l,
                "metrics_summary": {"uniqueness": {"mean": mean_u}},
            }

        # Supported: both configs >= 0.25 + 0.20 = 0.45 (including exact boundary equality)
        v_sup = run_e5.evaluate_e5_hypothesis(
            baseline,
            {
                "k48_l3": _cfg_res(48, 3, 0.45),
                "k24_l4": _cfg_res(24, 4, 0.62),
            },
        )
        self.assertEqual(v_sup["status"], "supported")
        self.assertTrue(v_sup["supported"])
        self.assertAlmostEqual(v_sup["required_mean_uniqueness"], 0.45, places=12)
        self.assertTrue(v_sup["conditions"]["k48_l3_mean_uniqueness_ge_threshold"])
        self.assertTrue(v_sup["conditions"]["k24_l4_mean_uniqueness_ge_threshold"])

        # Falsified: one config meets threshold, the other falls short
        v_one_fail = run_e5.evaluate_e5_hypothesis(
            baseline,
            {
                "k48_l3": _cfg_res(48, 3, 0.4499),
                "k24_l4": _cfg_res(24, 4, 0.60),
            },
        )
        self.assertEqual(v_one_fail["status"], "falsified")
        self.assertFalse(v_one_fail["supported"])
        self.assertFalse(v_one_fail["per_config"]["k48_l3"]["meets_threshold"])
        self.assertTrue(v_one_fail["per_config"]["k24_l4"]["meets_threshold"])

        # Falsified: both configs fall short
        v_both_fail = run_e5.evaluate_e5_hypothesis(
            baseline,
            {
                "k48_l3": _cfg_res(48, 3, 0.30),
                "k24_l4": _cfg_res(24, 4, 0.40),
            },
        )
        self.assertEqual(v_both_fail["status"], "falsified")
        self.assertFalse(v_both_fail["supported"])
        self.assertFalse(v_both_fail["conditions"]["k48_l3_mean_uniqueness_ge_threshold"])
        self.assertFalse(v_both_fail["conditions"]["k24_l4_mean_uniqueness_ge_threshold"])

    def test_extract_e4_baseline_seeds_0_to_2_and_validation(self) -> None:
        run_e5 = _load_run_e5_module()
        fake_e4 = _make_fake_e4_json(n_items=3000, dim=384, seeds=[0, 1, 2, 3, 4])

        baseline = run_e5.extract_e4_baseline(fake_e4, seeds=(0, 1, 2))
        self.assertTrue(baseline["reused"])
        self.assertEqual(baseline["seeds"], [0, 1, 2])
        self.assertEqual([r["seed"] for r in baseline["runs"]], [0, 1, 2])
        self.assertEqual(baseline["id_space_size"], 13_824)
        # Mean uniqueness over seeds 0,1,2 is mean(0.20, 0.22, 0.24) = 0.22 (excluding seeds 3,4)
        self.assertAlmostEqual(baseline["metrics_summary"]["uniqueness"]["mean"], 0.22, places=12)
        self.assertEqual(baseline["stability_ari"]["prefix_1"]["n_pairs"], 3)
        self.assertEqual(baseline["stability_ari"]["full_base"]["n_pairs"], 3)
        self.assertEqual(
            [(p["seed_a"], p["seed_b"]) for p in baseline["stability_ari"]["prefix_1"]["pairs"]],
            [(0, 1), (0, 2), (1, 2)],
        )

        # Verify extraction against the real committed E4 JSON as well.
        real_e4_path = Path(__file__).resolve().parent.parent / "experiments" / "results" / "e4_clinc150_minilm.json"
        if real_e4_path.exists():
            real_e4 = json.loads(real_e4_path.read_text(encoding="utf-8"))
            real_base = run_e5.extract_e4_baseline(real_e4, seeds=(0, 1, 2), source_path=real_e4_path)
            self.assertEqual([r["seed"] for r in real_base["runs"]], [0, 1, 2])
            expected_mean = sum(
                r["uniqueness"]
                for r in real_e4["tokenizers"]["rkmeans"]["runs"]
                if r["seed"] in (0, 1, 2)
            ) / 3.0
            self.assertAlmostEqual(
                real_base["metrics_summary"]["uniqueness"]["mean"],
                expected_mean,
                places=12,
            )
            self.assertEqual(real_base["stability_ari"]["prefix_1"]["n_pairs"], 3)
            self.assertEqual(real_base["stability_ari"]["full_base"]["n_pairs"], 3)

        # Missing required seed fails cleanly.
        missing_seed_e4 = _make_fake_e4_json(n_items=100, dim=12, seeds=[0, 1, 3])
        with self.assertRaises(ValueError):
            run_e5.extract_e4_baseline(missing_seed_e4, seeds=(0, 1, 2))

        # Mismatched baseline K/L fails cleanly.
        wrong_k_e4 = _make_fake_e4_json(n_items=100, dim=12, codebook_size=16, levels=3)
        with self.assertRaises(ValueError):
            run_e5.extract_e4_baseline(wrong_k_e4, seeds=(0, 1, 2))

    def test_tiny_synthetic_end_to_end_without_cache(self) -> None:
        run_e5 = _load_run_e5_module()
        ds = generate_synthetic_embeddings(n_items=30, dim=8, n_clusters=3, seed=9)
        vectors = _l2_normalize_vectors(ds.vectors)

        tiny_base_cfg = run_e5.CapacityConfig(name="k3_l2", codebook_size=3, levels=2)
        tiny_new_cfgs = (
            run_e5.CapacityConfig(name="k6_l2", codebook_size=6, levels=2),
            run_e5.CapacityConfig(name="k3_l3", codebook_size=3, levels=3),
        )
        fake_e4 = _make_fake_e4_json(n_items=30, dim=8, codebook_size=3, levels=2)
        baseline = run_e5.extract_e4_baseline(
            fake_e4,
            seeds=(0, 1, 2),
            baseline_config=tiny_base_cfg,
        )

        progress_lines: list[str] = []
        result = run_e5.run_e5_experiment(
            vectors,
            baseline_result=baseline,
            new_configs=tiny_new_cfgs,
            baseline_config=tiny_base_cfg,
            max_iter=5,
            seeds=(0, 1, 2),
            source="synthetic:tiny",
            provenance={"dataset": {"dataset_name": "synthetic"}},
            hashes={"embeddings_npy": {"sha256": "0" * 64}},
            progress_cb=progress_lines.append,
        )

        decoded = json.loads(json.dumps(result))
        self.assertEqual(decoded["experiment"], "E5")
        self.assertEqual(decoded["config"]["tokenizer"], "rkmeans")
        self.assertEqual(decoded["config"]["n_items"], 30)
        self.assertEqual(decoded["config"]["dim"], 8)
        self.assertEqual(decoded["config"]["seeds"], [0, 1, 2])
        self.assertIn(decoded["hypothesis"]["status"], ("supported", "falsified"))
        self.assertEqual(len(progress_lines), 6)  # 2 new configs x 3 seeds
        self.assertGreaterEqual(len(decoded["limitations"]), 6)

        self.assertTrue(decoded["configs"]["k3_l2"]["reused"])
        for cfg_name, expected_levels in (("k6_l2", 2), ("k3_l3", 3)):
            cfg_block = decoded["configs"][cfg_name]
            self.assertFalse(cfg_block["reused"])
            self.assertEqual(len(cfg_block["runs"]), 3)
            for run in cfg_block["runs"]:
                for key in (
                    "uniqueness",
                    "pre_suffix_collision_rate",
                    "mean_codebook_utilization",
                    "level0_normalized_entropy",
                    "final_reconstruction_mse",
                    "unique_base_codes",
                    "runtime_ms",
                    "seed",
                ):
                    self.assertIn(key, run)
                self.assertAlmostEqual(
                    run["uniqueness"] + run["pre_suffix_collision_rate"],
                    1.0,
                    places=12,
                )
            self.assertEqual(cfg_block["stability_ari"]["prefix_1"]["n_pairs"], 3)
            self.assertEqual(cfg_block["stability_ari"]["full_base"]["n_pairs"], 3)
            self.assertEqual(cfg_block["stability_ari"]["full_base"]["prefix_len"], expected_levels)

    def test_run_e5_from_cache_hash_verification_and_missing_cache_errors(self) -> None:
        run_e5 = _load_run_e5_module()
        ds = generate_synthetic_embeddings(n_items=24, dim=8, n_clusters=3, seed=13)
        vectors = _l2_normalize_vectors(ds.vectors)
        npy_bytes = _make_float32_npy(vectors)
        npy_sha256 = hashlib.sha256(npy_bytes).hexdigest()

        tiny_base_cfg = run_e5.CapacityConfig(name="k3_l2", codebook_size=3, levels=2)
        tiny_new_cfgs = (
            run_e5.CapacityConfig(name="k6_l2", codebook_size=6, levels=2),
            run_e5.CapacityConfig(name="k3_l3", codebook_size=3, levels=3),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npy_path = tmp_dir / "clinc150_val_minilm_l6_v2.npy"
            e4_path = tmp_dir / "e4_clinc150_minilm.json"
            npy_path.write_bytes(npy_bytes)
            e4_data = _make_fake_e4_json(
                n_items=24,
                dim=8,
                codebook_size=3,
                levels=2,
                npy_sha256=npy_sha256,
                npy_bytes=len(npy_bytes),
            )
            e4_path.write_text(json.dumps(e4_data, indent=2), encoding="utf-8")

            res = run_e5.run_e5_from_cache(
                embeddings_path=npy_path,
                e4_results_path=e4_path,
                max_iter=4,
                seeds=(0, 1, 2),
                new_configs=tiny_new_cfgs,
                baseline_config=tiny_base_cfg,
            )
            self.assertEqual(res["experiment"], "E5")
            self.assertTrue(res["hashes"]["embeddings_npy"]["sha256_matches_e4"])
            self.assertEqual(res["hashes"]["embeddings_npy"]["sha256"], npy_sha256)
            self.assertTrue(res["embedding_validation"]["sha256_verified"])
            self.assertTrue(res["configs"]["k3_l2"]["reused"])

            # Tampered embeddings file must fail SHA-256 verification.
            tampered_path = tmp_dir / "tampered.npy"
            tampered_path.write_bytes(npy_bytes[:-4] + struct.pack("<f", 0.0))
            with self.assertRaises(ValueError):
                run_e5.run_e5_from_cache(
                    embeddings_path=tampered_path,
                    e4_results_path=e4_path,
                    max_iter=4,
                    seeds=(0, 1, 2),
                    new_configs=tiny_new_cfgs,
                    baseline_config=tiny_base_cfg,
                )

            # Missing cache file must fail with clear offline error telling user to run E4 first.
            missing_npy = tmp_dir / "missing.npy"
            with self.assertRaises(FileNotFoundError) as ctx:
                run_e5.run_e5_from_cache(
                    embeddings_path=missing_npy,
                    e4_results_path=e4_path,
                )
            self.assertIn("E4", str(ctx.exception))

            # CLI returns non-zero exit code when cache is missing.
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                exit_code = run_e5.main(
                    [
                        "--embeddings",
                        str(missing_npy),
                        "--e4-results",
                        str(e4_path),
                        "--output",
                        str(tmp_dir / "out.json"),
                        "--quiet",
                    ]
                )
            self.assertEqual(exit_code, 1)
            self.assertIn("E4", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
