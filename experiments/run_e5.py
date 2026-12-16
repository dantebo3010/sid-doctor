#!/usr/bin/env python3
"""Run preregistered experiment E5: RK-Means capacity sweep on E4 dense neural embeddings.

Offline, stdlib-only experiment reusing the exact cached all-MiniLM-L6-v2 embeddings
from E4 (.cache/e4_minilm/clinc150_val_minilm_l6_v2.npy, verified by SHA-256 against
experiments/results/e4_clinc150_minilm.json) and reusing E4's K=24, L=3 RK-Means
baseline for seeds 0, 1, 2.

New RK-Means fits (max_iter=20, seeds 0, 1, 2):
  - k48_l3: K=48, L=3 (id_space_size=110,592)
  - k24_l4: K=24, L=4 (id_space_size=331,776)

Usage:
    PYTHONPATH=src python3 experiments/run_e5.py
    PYTHONPATH=src python3 experiments/run_e5.py --output experiments/results/e5_clinc150_minilm_capacity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from sid_doctor.data import Dataset, load_embeddings
from sid_doctor.stability import (
    E4_DEFAULT_NORM_TOLERANCE,
    compute_pairwise_ari,
    compute_run_metrics,
    summarize_values,
    validate_dense_embeddings,
)
from sid_doctor.tokenizer import RKMeansTokenizer


class CapacityConfig:
    """Immutable RK-Means capacity configuration (codebook size K, levels L)."""

    __slots__ = ("name", "codebook_size", "levels")

    def __init__(self, name: str, codebook_size: int, levels: int) -> None:
        if not name or not name.strip():
            raise ValueError("CapacityConfig.name must be a non-empty string.")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}.")
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "codebook_size", int(codebook_size))
        object.__setattr__(self, "levels", int(levels))

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError("CapacityConfig is immutable.")

    @property
    def id_space_size(self) -> int:
        return self.codebook_size**self.levels

    def to_dict(self, *, reused: bool) -> dict[str, Any]:
        return {
            "name": self.name,
            "codebook_size": self.codebook_size,
            "levels": self.levels,
            "id_space_size": self.id_space_size,
            "reused": reused,
        }


DEFAULT_EMBEDDINGS_PATH = Path(".cache") / "e4_minilm" / "clinc150_val_minilm_l6_v2.npy"
DEFAULT_E4_RESULTS_PATH = Path("experiments") / "results" / "e4_clinc150_minilm.json"
DEFAULT_OUTPUT = Path("experiments") / "results" / "e5_clinc150_minilm_capacity.json"

E5_MAX_ITER = 20
E5_SEEDS: tuple[int, ...] = (0, 1, 2)
E5_UNIQUENESS_GAIN_THRESHOLD = 0.20

E5_BASELINE_CONFIG = CapacityConfig(name="k24_l3", codebook_size=24, levels=3)
E5_NEW_CONFIGS: tuple[CapacityConfig, ...] = (
    CapacityConfig(name="k48_l3", codebook_size=48, levels=3),
    CapacityConfig(name="k24_l4", codebook_size=24, levels=4),
)

E5_LIMITATIONS: list[str] = [
    "Single corpus only: CLINC150 val split (3,000 short utterances).",
    "Single dense neural embedding model only: sentence-transformers/all-MiniLM-L6-v2 (384-dim).",
    "Small seed count: 3 seeds (0, 1, 2), yielding 3 pairwise ARI comparisons per configuration.",
    "No downstream retrieval model is trained and no Recall@K, NDCG@K, or MRR@K claim is made.",
    "Replication and resource-evidence check only; cross-seed assignment churn is not claimed as a novel theme.",
    "Baseline K=24, L=3 (seeds 0, 1, 2) is reused from experiments/results/e4_clinc150_minilm.json rather than rerun.",
]

_METRIC_SUMMARY_KEYS = (
    "uniqueness",
    "pre_suffix_collision_rate",
    "mean_codebook_utilization",
    "level0_normalized_entropy",
)

_RUN_METRIC_KEYS = (
    "n_items",
    "unique_base_codes",
    "uniqueness",
    "pre_suffix_collision_rate",
    "mean_codebook_utilization",
    "level0_normalized_entropy",
    "final_reconstruction_mse",
    "runtime_ms",
    "seed",
)


def _sha256_file(path: Path, chunk_size: int = 1_048_576) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _summarize_runs_metrics(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("Cannot summarize metrics for an empty runs sequence.")
    summary: dict[str, Any] = {
        key: summarize_values([float(run[key]) for run in runs])
        for key in _METRIC_SUMMARY_KEYS
    }
    mse_values = [
        float(run["final_reconstruction_mse"])
        for run in runs
        if run.get("final_reconstruction_mse") is not None
    ]
    summary["final_reconstruction_mse"] = summarize_values(mse_values) if mse_values else None
    return summary


def _extract_ari_subset(
    stability_block: dict[str, Any],
    *,
    key: str,
    seeds: Sequence[int],
    expected_prefix_len: int,
) -> dict[str, Any]:
    entry = stability_block.get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("pairs"), list):
        raise ValueError(f"E4 rkmeans stability_ari missing '{key}.pairs'.")

    seed_set = set(seeds)
    expected_pairs = len(seed_set) * (len(seed_set) - 1) // 2
    filtered = [
        {
            "seed_a": int(pair["seed_a"]),
            "seed_b": int(pair["seed_b"]),
            "ari": float(pair["ari"]),
        }
        for pair in entry["pairs"]
        if int(pair["seed_a"]) in seed_set and int(pair["seed_b"]) in seed_set
    ]
    filtered.sort(key=lambda p: (p["seed_a"], p["seed_b"]))
    if len(filtered) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} pairwise ARI entries for '{key}' on seeds {sorted(seed_set)}, "
            f"found {len(filtered)} in E4 results."
        )

    prefix_len = int(entry.get("prefix_len", expected_prefix_len))
    return {
        "prefix_len": prefix_len,
        "n_pairs": len(filtered),
        "summary": summarize_values([p["ari"] for p in filtered]),
        "pairs": filtered,
    }


def extract_e4_baseline(
    e4_results: dict[str, Any],
    *,
    seeds: Sequence[int] = E5_SEEDS,
    baseline_config: CapacityConfig = E5_BASELINE_CONFIG,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract reused RK-Means baseline runs and 3-seed summaries from E4 results JSON."""
    seed_list = list(seeds)
    if len(seed_list) < 2 or len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Baseline extraction requires >= 2 distinct seeds, got {seed_list}.")

    e4_cfg = e4_results.get("config")
    if isinstance(e4_cfg, dict):
        if (
            "codebook_size" in e4_cfg
            and int(e4_cfg["codebook_size"]) != baseline_config.codebook_size
        ):
            raise ValueError(
                f"E4 baseline codebook_size mismatch: expected {baseline_config.codebook_size}, "
                f"found {e4_cfg['codebook_size']}."
            )
        if "levels" in e4_cfg and int(e4_cfg["levels"]) != baseline_config.levels:
            raise ValueError(
                f"E4 baseline levels mismatch: expected {baseline_config.levels}, "
                f"found {e4_cfg['levels']}."
            )

    tokenizers = e4_results.get("tokenizers")
    if not isinstance(tokenizers, dict) or not isinstance(tokenizers.get("rkmeans"), dict):
        raise ValueError("E4 results JSON missing 'tokenizers.rkmeans' object.")

    rkmeans = tokenizers["rkmeans"]
    raw_runs = rkmeans.get("runs")
    if not isinstance(raw_runs, list):
        raise ValueError("E4 results JSON missing 'tokenizers.rkmeans.runs' list.")

    runs_by_seed: dict[int, dict[str, Any]] = {}
    for run in raw_runs:
        if not isinstance(run, dict) or "seed" not in run:
            raise ValueError("Malformed run entry in E4 'tokenizers.rkmeans.runs'.")
        s = int(run["seed"])
        if s in runs_by_seed:
            raise ValueError(f"Duplicate seed {s} in E4 'tokenizers.rkmeans.runs'.")
        runs_by_seed[s] = run

    missing = [s for s in seed_list if s not in runs_by_seed]
    if missing:
        raise ValueError(
            f"E4 results JSON missing required RK-Means baseline seeds: {missing}."
        )

    selected_runs: list[dict[str, Any]] = []
    for s in seed_list:
        src_run = runs_by_seed[s]
        for req_key in _RUN_METRIC_KEYS:
            if req_key not in src_run:
                raise ValueError(f"E4 baseline run for seed={s} missing required field '{req_key}'.")
        selected_runs.append({key: src_run[key] for key in _RUN_METRIC_KEYS})

    stability_block = rkmeans.get("stability_ari")
    if not isinstance(stability_block, dict):
        raise ValueError("E4 results JSON missing 'tokenizers.rkmeans.stability_ari'.")

    stability_ari = {
        "prefix_1": _extract_ari_subset(
            stability_block,
            key="prefix_1",
            seeds=seed_list,
            expected_prefix_len=1,
        ),
        "full_base": _extract_ari_subset(
            stability_block,
            key="full_base",
            seeds=seed_list,
            expected_prefix_len=baseline_config.levels,
        ),
    }

    max_iter = int(e4_cfg["max_iter"]) if isinstance(e4_cfg, dict) and "max_iter" in e4_cfg else E5_MAX_ITER
    total_runtime_ms = round(sum(float(run["runtime_ms"]) for run in selected_runs), 2)

    return {
        "codebook_size": baseline_config.codebook_size,
        "levels": baseline_config.levels,
        "id_space_size": baseline_config.id_space_size,
        "max_iter": max_iter,
        "seeds": seed_list,
        "reused": True,
        "reused_from": str(source_path) if source_path is not None else str(DEFAULT_E4_RESULTS_PATH),
        "runs": selected_runs,
        "metrics_summary": _summarize_runs_metrics(selected_runs),
        "stability_ari": stability_ari,
        "total_runtime_ms": total_runtime_ms,
    }


def evaluate_e5_hypothesis(
    baseline_config_result: dict[str, Any],
    new_config_results: dict[str, dict[str, Any]],
    *,
    baseline_name: str = E5_BASELINE_CONFIG.name,
    uniqueness_gain_threshold: float = E5_UNIQUENESS_GAIN_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate the preregistered E5 capacity hypothesis.

    Preregistered hypothesis:
      Both larger configs achieve mean uniqueness >= baseline same-seed mean + 0.20.
    Falsified if either config fails to meet the threshold.
    """
    if not new_config_results:
        raise ValueError("new_config_results must be non-empty.")

    baseline_mean = float(baseline_config_result["metrics_summary"]["uniqueness"]["mean"])
    required_mean = baseline_mean + uniqueness_gain_threshold

    per_config: dict[str, dict[str, Any]] = {}
    conditions: dict[str, bool] = {}
    for cfg_name, cfg_res in new_config_results.items():
        cfg_mean = float(cfg_res["metrics_summary"]["uniqueness"]["mean"])
        delta = cfg_mean - baseline_mean
        meets = cfg_mean >= required_mean
        per_config[cfg_name] = {
            "codebook_size": int(cfg_res["codebook_size"]),
            "levels": int(cfg_res["levels"]),
            "id_space_size": int(cfg_res["id_space_size"]),
            "mean_uniqueness": cfg_mean,
            "delta_vs_baseline": delta,
            "meets_threshold": meets,
        }
        conditions[f"{cfg_name}_mean_uniqueness_ge_threshold"] = meets

    supported = all(conditions.values())
    return {
        "status": "supported" if supported else "falsified",
        "supported": supported,
        "baseline_config": baseline_name,
        "baseline_seeds": list(baseline_config_result.get("seeds", [])),
        "baseline_mean_uniqueness": baseline_mean,
        "uniqueness_gain_threshold": uniqueness_gain_threshold,
        "required_mean_uniqueness": required_mean,
        "per_config": per_config,
        "conditions": conditions,
    }


def run_capacity_config(
    dataset: Dataset,
    capacity_config: CapacityConfig,
    *,
    max_iter: int = E5_MAX_ITER,
    seeds: Sequence[int] = E5_SEEDS,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run RK-Means across seeds for a single capacity config and compute metrics + pairwise ARI."""
    seed_list = list(seeds)
    if len(seed_list) < 2:
        raise ValueError("Capacity sweep requires at least 2 seeds for pairwise ARI.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Seeds must be distinct, got {seed_list}.")

    per_seed_runs: list[dict[str, Any]] = []
    codes_by_seed: dict[int, list[tuple[int, ...]]] = {}

    for idx, seed in enumerate(seed_list, start=1):
        t0 = time.perf_counter()
        tok_result = RKMeansTokenizer(
            levels=capacity_config.levels,
            codebook_size=capacity_config.codebook_size,
            max_iter=max_iter,
            seed=seed,
        ).fit_transform(dataset)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        run_metrics = compute_run_metrics(tok_result, runtime_ms=elapsed_ms)
        run_metrics["seed"] = seed
        per_seed_runs.append(run_metrics)
        codes_by_seed[seed] = tok_result.base_codes

        if progress_cb is not None:
            mse = run_metrics["final_reconstruction_mse"]
            mse_str = f"{mse:.6f}" if mse is not None else "null"
            progress_cb(
                f"[{capacity_config.name} K={capacity_config.codebook_size} L={capacity_config.levels} "
                f"{idx}/{len(seed_list)}] seed={seed} uniq={run_metrics['uniqueness']:.4f} "
                f"mse={mse_str} elapsed={elapsed_ms / 1000.0:.1f}s"
            )

    stability_ari = {
        "prefix_1": compute_pairwise_ari(codes_by_seed, prefix_len=1),
        "full_base": compute_pairwise_ari(codes_by_seed, prefix_len=capacity_config.levels),
    }

    return {
        "codebook_size": capacity_config.codebook_size,
        "levels": capacity_config.levels,
        "id_space_size": capacity_config.id_space_size,
        "max_iter": max_iter,
        "seeds": seed_list,
        "reused": False,
        "runs": per_seed_runs,
        "metrics_summary": _summarize_runs_metrics(per_seed_runs),
        "stability_ari": stability_ari,
        "total_runtime_ms": round(sum(float(run["runtime_ms"]) for run in per_seed_runs), 2),
    }


def _coerce_dataset(
    dataset_or_vectors: Dataset | Sequence[Sequence[float]],
    *,
    source: str,
) -> Dataset:
    if isinstance(dataset_or_vectors, Dataset):
        return dataset_or_vectors
    vectors = [[float(v) for v in row] for row in dataset_or_vectors]
    if not vectors:
        raise ValueError("vectors must be non-empty.")
    item_ids = [f"item_{i:05d}" for i in range(len(vectors))]
    return Dataset(item_ids=item_ids, vectors=vectors, source=source, has_explicit_ids=False)


def run_e5_experiment(
    dataset_or_vectors: Dataset | Sequence[Sequence[float]],
    *,
    baseline_result: dict[str, Any],
    new_configs: Sequence[CapacityConfig] = E5_NEW_CONFIGS,
    baseline_config: CapacityConfig = E5_BASELINE_CONFIG,
    max_iter: int = E5_MAX_ITER,
    seeds: Sequence[int] = E5_SEEDS,
    source: str = "synthetic",
    provenance: dict[str, Any] | None = None,
    hashes: dict[str, Any] | None = None,
    embedding_validation: dict[str, Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run E5 new capacity configs on a Dataset or raw vectors and evaluate against baseline."""
    dataset = _coerce_dataset(dataset_or_vectors, source=source)
    seed_list = list(seeds)
    if not new_configs:
        raise ValueError("new_configs must contain at least one CapacityConfig.")

    t_start = time.perf_counter()
    new_results: dict[str, dict[str, Any]] = {}
    for cfg in new_configs:
        new_results[cfg.name] = run_capacity_config(
            dataset,
            cfg,
            max_iter=max_iter,
            seeds=seed_list,
            progress_cb=progress_cb,
        )
    new_fits_runtime_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    configs_output: dict[str, dict[str, Any]] = {
        baseline_config.name: baseline_result,
        **new_results,
    }
    hypothesis = evaluate_e5_hypothesis(
        baseline_result,
        new_results,
        baseline_name=baseline_config.name,
        uniqueness_gain_threshold=E5_UNIQUENESS_GAIN_THRESHOLD,
    )

    by_config_ms = {name: cfg["total_runtime_ms"] for name, cfg in new_results.items()}
    runtimes_ms: dict[str, Any] = {
        "new_fits_ms": new_fits_runtime_ms,
        "by_new_config_ms": by_config_ms,
        "reused_baseline_e4_ms": baseline_result.get("total_runtime_ms"),
    }

    return {
        "experiment": "E5",
        "question": (
            "Does increasing RK-Means code-space capacity (wider K=48 L=3 or deeper K=24 L=4) "
            "substantially raise uniqueness on dense neural embeddings (all-MiniLM-L6-v2 on "
            "CLINC150 val) relative to E4's K=24 L=3 baseline, and how does it affect cross-seed ARI?"
        ),
        "config": {
            "source": dataset.source,
            "n_items": dataset.n_items,
            "dim": dataset.dim,
            "tokenizer": "rkmeans",
            "max_iter": max_iter,
            "seeds": seed_list,
            "baseline_config": baseline_config.name,
            "new_configs": [cfg.name for cfg in new_configs],
            "capacity_configs": [
                baseline_config.to_dict(reused=True),
                *[cfg.to_dict(reused=False) for cfg in new_configs],
            ],
        },
        "provenance": provenance,
        "hashes": hashes,
        "embedding_validation": embedding_validation,
        "hypothesis": hypothesis,
        "configs": configs_output,
        "runtimes_ms": runtimes_ms,
        "total_runtime_ms": new_fits_runtime_ms,
        "limitations": list(E5_LIMITATIONS),
    }


def run_e5_from_cache(
    *,
    embeddings_path: str | Path = DEFAULT_EMBEDDINGS_PATH,
    e4_results_path: str | Path = DEFAULT_E4_RESULTS_PATH,
    max_iter: int = E5_MAX_ITER,
    seeds: Sequence[int] = E5_SEEDS,
    new_configs: Sequence[CapacityConfig] = E5_NEW_CONFIGS,
    baseline_config: CapacityConfig = E5_BASELINE_CONFIG,
    norm_tolerance: float = E4_DEFAULT_NORM_TOLERANCE,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Offline E5 runner: verify cached E4 embeddings against E4 JSON, reuse baseline, fit new configs."""
    npy_path = Path(embeddings_path)
    e4_path = Path(e4_results_path)

    if not e4_path.exists():
        raise FileNotFoundError(
            f"E4 results JSON not found: {e4_path}. "
            "Run E4 first (e.g., `PYTHONPATH=src python3 experiments/run_e4.py --stage stability --offline`)."
        )
    if not npy_path.exists():
        raise FileNotFoundError(
            f"Cached E4 embeddings .npy not found: {npy_path}. "
            "E5 is strictly offline and never downloads models or datasets. "
            "Run E4 first (e.g., `PYTHONPATH=src .venv/bin/python experiments/run_e4.py --stage embed`) "
            "to generate the cached embeddings."
        )

    e4_sha256, e4_bytes = _sha256_file(e4_path)
    try:
        e4_results = json.loads(e4_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse E4 results JSON '{e4_path}': {exc}") from exc

    e4_hashes = e4_results.get("hashes")
    if not isinstance(e4_hashes, dict) or not isinstance(e4_hashes.get("embeddings_npy"), dict):
        raise ValueError("E4 results JSON missing 'hashes.embeddings_npy'.")

    expected_npy_hash = e4_hashes["embeddings_npy"].get("sha256")
    if not isinstance(expected_npy_hash, str) or not expected_npy_hash.strip():
        raise ValueError("E4 results JSON missing 'hashes.embeddings_npy.sha256'.")
    expected_npy_bytes = e4_hashes["embeddings_npy"].get("observed_bytes")

    actual_npy_sha256, actual_npy_bytes = _sha256_file(npy_path)
    if actual_npy_sha256 != expected_npy_hash:
        raise ValueError(
            f"SHA-256 mismatch for cached embeddings '{npy_path}': "
            f"expected {expected_npy_hash} (from {e4_path}), observed {actual_npy_sha256}."
        )
    if expected_npy_bytes is not None and actual_npy_bytes != int(expected_npy_bytes):
        raise ValueError(
            f"Byte size mismatch for cached embeddings '{npy_path}': "
            f"expected {expected_npy_bytes} (from {e4_path}), observed {actual_npy_bytes}."
        )

    raw_dataset = load_embeddings(npy_path)
    e4_cfg = e4_results.get("config", {})
    expected_n_items = int(e4_cfg["n_items"]) if "n_items" in e4_cfg else None
    expected_dim = int(e4_cfg["dim"]) if "dim" in e4_cfg else None
    vec_checks = validate_dense_embeddings(
        raw_dataset,
        expected_n_items=expected_n_items,
        expected_dim=expected_dim,
        norm_tolerance=norm_tolerance,
    )

    e4_provenance = e4_results.get("provenance") if isinstance(e4_results.get("provenance"), dict) else {}
    split = str(e4_provenance.get("dataset", {}).get("split", "val"))
    source = str(e4_cfg.get("source", f"clinc150:{split}:all-MiniLM-L6-v2"))
    item_ids = [f"clinc150_{split}_{i:05d}" for i in range(raw_dataset.n_items)]
    dataset = Dataset(
        item_ids=item_ids,
        vectors=raw_dataset.vectors,
        source=source,
        has_explicit_ids=True,
    )

    baseline_result = extract_e4_baseline(
        e4_results,
        seeds=seeds,
        baseline_config=baseline_config,
        source_path=e4_path,
    )

    provenance = {
        "reused_from_e4_results": str(e4_path),
        **e4_provenance,
    }
    hashes = {
        **e4_hashes,
        "embeddings_npy": {
            "filename": npy_path.name,
            "sha256": actual_npy_sha256,
            "observed_bytes": actual_npy_bytes,
            "sha256_matches_e4": True,
        },
        "e4_results_json": {
            "filename": e4_path.name,
            "sha256": e4_sha256,
            "observed_bytes": e4_bytes,
        },
    }
    embedding_validation = {
        **vec_checks,
        "sha256_verified": True,
        "bytes_verified": expected_npy_bytes is not None,
    }

    return run_e5_experiment(
        dataset,
        baseline_result=baseline_result,
        new_configs=new_configs,
        baseline_config=baseline_config,
        max_iter=max_iter,
        seeds=seeds,
        source=source,
        provenance=provenance,
        hashes=hashes,
        embedding_validation=embedding_validation,
        progress_cb=progress_cb,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e5.py",
        description=(
            "Run preregistered E5 RK-Means capacity sweep (K=48 L=3, K=24 L=4 vs reused "
            "E4 baseline K=24 L=3) on cached all-MiniLM-L6-v2 CLINC150 val embeddings."
        ),
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(DEFAULT_EMBEDDINGS_PATH),
        help=f"Path to cached E4 embeddings .npy (default: {DEFAULT_EMBEDDINGS_PATH}).",
    )
    parser.add_argument(
        "--e4-results",
        type=str,
        default=str(DEFAULT_E4_RESULTS_PATH),
        help=f"Path to E4 results JSON for hash verification and baseline reuse (default: {DEFAULT_E4_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write raw E5 JSON results (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--norm-tolerance",
        type=float,
        default=E4_DEFAULT_NORM_TOLERANCE,
        help=f"Allowed |L2_norm - 1.0| tolerance for cached embeddings (default: {E4_DEFAULT_NORM_TOLERANCE}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-fit progress lines.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    cfg = result["config"]
    hyp = result["hypothesis"]
    print(
        f"E5 complete | source={cfg['source']} | N={cfg['n_items']} | dim={cfg['dim']} | "
        f"tokenizer={cfg['tokenizer']} | max_iter={cfg['max_iter']} | seeds={cfg['seeds']} | "
        f"new_fits_runtime={result['total_runtime_ms'] / 1000.0:.1f} s",
        flush=True,
    )
    print(
        f"Hypothesis verdict: {hyp['status'].upper()} "
        f"(baseline {hyp['baseline_config']} mean uniq={hyp['baseline_mean_uniqueness']:.4f}, "
        f"required >= {hyp['required_mean_uniqueness']:.4f})",
        flush=True,
    )
    for name, cdata in result["configs"].items():
        ms = cdata["metrics_summary"]
        ari = cdata["stability_ari"]
        mse = ms["final_reconstruction_mse"]
        mse_str = f"{mse['mean']:.4f}" if mse is not None else "null"
        tag = "reused" if cdata.get("reused") else "new"
        print(
            f"  [{name:6s} K={cdata['codebook_size']:2d} L={cdata['levels']} M={cdata['id_space_size']:6d} {tag:6s}] "
            f"uniq={ms['uniqueness']['mean']:.4f} | "
            f"coll={ms['pre_suffix_collision_rate']['mean']:.4f} | "
            f"util={ms['mean_codebook_utilization']['mean']:.4f} | "
            f"H0={ms['level0_normalized_entropy']['mean']:.4f} | "
            f"MSE={mse_str} | "
            f"ARI(P1/Full)="
            f"{ari['prefix_1']['summary']['mean']:.4f}/"
            f"{ari['full_base']['summary']['mean']:.4f}",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    progress_cb = None if args.quiet else (lambda msg: print(msg, flush=True))

    try:
        result = run_e5_from_cache(
            embeddings_path=args.embeddings,
            e4_results_path=args.e4_results,
            norm_tolerance=args.norm_tolerance,
            progress_cb=progress_cb,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _print_summary(result)
        print(f"Saved raw results JSON to: {out_path}", flush=True)
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
