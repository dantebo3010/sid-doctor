"""Seed-stability analysis (ARI) and preregistered experiment E1 runner."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from typing import Any, Hashable, Sequence

from .data import Dataset
from .diagnostics import diagnose
from .tokenizer import (
    ProductQuantizationTokenizer,
    RKMeansTokenizer,
    RandomCodeTokenizer,
    TokenizationResult,
    subspace_slices,
)


def _comb2(n: int) -> int:
    return n * (n - 1) // 2


def adjusted_rand_index(
    labels_a: Sequence[Hashable],
    labels_b: Sequence[Hashable],
) -> float:
    """Compute the Hubert-Arabie Adjusted Rand Index via a sparse contingency table.

    O(n) time and O(number of non-zero contingency cells) space using stdlib only.
    Returns 1.0 for identical partitions (including trivial all-singleton or
    all-one-cluster partitions) and is invariant to label permutations.
    """
    n = len(labels_a)
    if n != len(labels_b):
        raise ValueError(
            f"labels_a and labels_b must have equal length, got {n} and {len(labels_b)}."
        )
    if n == 0:
        raise ValueError("Cannot compute Adjusted Rand Index on empty label sequences.")
    if n == 1:
        return 1.0

    contingency = Counter(zip(labels_a, labels_b))
    row_sums = Counter(labels_a)
    col_sums = Counter(labels_b)

    sum_comb_c = sum(_comb2(c) for c in contingency.values())
    sum_comb_a = sum(_comb2(c) for c in row_sums.values())
    sum_comb_b = sum(_comb2(c) for c in col_sums.values())
    total_pairs = _comb2(n)

    expected_index = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected_index
    if denom == 0.0:
        return 1.0
    return (sum_comb_c - expected_index) / denom


def summarize_values(values: Sequence[float]) -> dict[str, float]:
    """Compute mean, sample std, min, max, and range for a non-empty float sequence."""
    if not values:
        raise ValueError("Cannot summarize an empty sequence.")
    lo = min(values)
    hi = max(values)
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) >= 2 else 0.0,
        "min": lo,
        "max": hi,
        "range": hi - lo,
    }


def compute_run_metrics(
    result: TokenizationResult,
    *,
    runtime_ms: float,
) -> dict[str, Any]:
    """Extract E1 per-run diagnostic metrics from a TokenizationResult."""
    report = diagnose(result, n_samples=1, seed=0, runtime_ms=runtime_ms)
    final_mse: float | None = result.level_mse[-1] if result.level_mse else None
    return {
        "n_items": report.n_items,
        "unique_base_codes": report.unique_base_codes,
        "uniqueness": report.unique_base_codes / report.n_items,
        "pre_suffix_collision_rate": report.collision_rate,
        "mean_codebook_utilization": report.mean_codebook_utilization,
        "level0_normalized_entropy": report.prefix_entropy_normalized,
        "final_reconstruction_mse": final_mse,
        "runtime_ms": round(runtime_ms, 2),
    }


def compute_pairwise_ari(
    codes_by_seed: dict[int, list[tuple[int, ...]]],
    *,
    prefix_len: int,
) -> dict[str, Any]:
    """Compute pairwise ARI across sorted seed pairs for a given code prefix length."""
    ordered_seeds = sorted(codes_by_seed)
    if len(ordered_seeds) < 2:
        raise ValueError("At least 2 seeds are required to compute pairwise ARI.")

    labels_by_seed = {
        seed: [code[:prefix_len] for code in codes_by_seed[seed]]
        for seed in ordered_seeds
    }

    pairs: list[dict[str, Any]] = []
    values: list[float] = []
    for i, seed_a in enumerate(ordered_seeds):
        for seed_b in ordered_seeds[i + 1 :]:
            ari = adjusted_rand_index(labels_by_seed[seed_a], labels_by_seed[seed_b])
            pairs.append({"seed_a": seed_a, "seed_b": seed_b, "ari": ari})
            values.append(ari)

    return {
        "prefix_len": prefix_len,
        "n_pairs": len(pairs),
        "summary": summarize_values(values),
        "pairs": pairs,
    }


def evaluate_e1_hypothesis(
    rkmeans_result: dict[str, Any],
    *,
    uniqueness_range_threshold: float = 0.05,
    ari_drop_threshold: float = 0.20,
) -> dict[str, Any]:
    """Evaluate the preregistered E1 hypothesis on RK-Means results.

    Preregistered hypothesis:
      1. RK-Means uniqueness range across seeds < 0.05, AND
      2. RK-Means mean full-code ARI is at least 0.20 below mean prefix-1 ARI.
    """
    uniqueness_range = float(rkmeans_result["metrics_summary"]["uniqueness"]["range"])
    mean_prefix1_ari = float(rkmeans_result["stability_ari"]["prefix_1"]["summary"]["mean"])
    mean_full_ari = float(rkmeans_result["stability_ari"]["full_base"]["summary"]["mean"])
    ari_drop = mean_prefix1_ari - mean_full_ari

    uniqueness_stable = uniqueness_range < uniqueness_range_threshold
    ari_drops_enough = ari_drop >= ari_drop_threshold
    supported = uniqueness_stable and ari_drops_enough

    return {
        "status": "supported" if supported else "falsified",
        "supported": supported,
        "rkmeans_uniqueness_range": uniqueness_range,
        "uniqueness_range_threshold": uniqueness_range_threshold,
        "uniqueness_stable": uniqueness_stable,
        "rkmeans_mean_prefix1_ari": mean_prefix1_ari,
        "rkmeans_mean_full_code_ari": mean_full_ari,
        "ari_drop_prefix1_to_full": ari_drop,
        "ari_drop_threshold": ari_drop_threshold,
        "ari_drops_at_least_threshold": ari_drops_enough,
    }


def _aggregate_tokenizer_runs(
    per_seed_runs: list[dict[str, Any]],
    codes_by_seed: dict[int, list[tuple[int, ...]]],
    *,
    levels: int,
) -> dict[str, Any]:
    metric_keys = [
        "uniqueness",
        "pre_suffix_collision_rate",
        "mean_codebook_utilization",
        "level0_normalized_entropy",
    ]
    metrics_summary: dict[str, Any] = {
        key: summarize_values([float(run[key]) for run in per_seed_runs])
        for key in metric_keys
    }

    mse_values = [
        run["final_reconstruction_mse"]
        for run in per_seed_runs
        if run["final_reconstruction_mse"] is not None
    ]
    metrics_summary["final_reconstruction_mse"] = (
        summarize_values([float(v) for v in mse_values]) if mse_values else None
    )

    stability_ari: dict[str, Any] = {
        "prefix_1": compute_pairwise_ari(codes_by_seed, prefix_len=1),
    }
    if levels >= 2:
        stability_ari["prefix_2"] = compute_pairwise_ari(codes_by_seed, prefix_len=2)
    stability_ari["full_base"] = compute_pairwise_ari(codes_by_seed, prefix_len=levels)

    return {
        "runs": per_seed_runs,
        "metrics_summary": metrics_summary,
        "stability_ari": stability_ari,
        "total_runtime_ms": round(sum(float(run["runtime_ms"]) for run in per_seed_runs), 2),
    }


def run_e1_experiment(
    dataset: Dataset,
    *,
    levels: int = 3,
    codebook_size: int = 24,
    max_iter: int = 20,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run preregistered experiment E1 across RK-Means, PQ, and Random tokenizers."""
    seed_list = list(seeds)
    if len(seed_list) < 2:
        raise ValueError("E1 requires at least 2 seeds.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Seeds must be distinct, got {seed_list}.")

    t_start = time.perf_counter()
    pq_slices = subspace_slices(dataset.dim, levels)

    tokenizer_factories = {
        "rkmeans": lambda s: RKMeansTokenizer(
            levels=levels,
            codebook_size=codebook_size,
            max_iter=max_iter,
            seed=s,
        ),
        "pq": lambda s: ProductQuantizationTokenizer(
            levels=levels,
            codebook_size=codebook_size,
            max_iter=max_iter,
            seed=s,
        ),
        "random": lambda s: RandomCodeTokenizer(
            levels=levels,
            codebook_size=codebook_size,
            seed=s,
        ),
    }

    results_by_tokenizer: dict[str, Any] = {}
    for name, factory in tokenizer_factories.items():
        per_seed_runs: list[dict[str, Any]] = []
        codes_by_seed: dict[int, list[tuple[int, ...]]] = {}
        for seed in seed_list:
            t0 = time.perf_counter()
            tok_result = factory(seed).fit_transform(dataset)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            run_metrics = compute_run_metrics(tok_result, runtime_ms=elapsed_ms)
            run_metrics["seed"] = seed
            per_seed_runs.append(run_metrics)
            codes_by_seed[seed] = tok_result.base_codes

        results_by_tokenizer[name] = _aggregate_tokenizer_runs(
            per_seed_runs,
            codes_by_seed,
            levels=levels,
        )

    total_runtime_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    hypothesis = evaluate_e1_hypothesis(results_by_tokenizer["rkmeans"])

    return {
        "experiment": "E1",
        "question": (
            "Are aggregate SID diagnostics stable across tokenizer seeds "
            "while item assignments churn?"
        ),
        "config": {
            "source": dataset.source,
            "n_items": dataset.n_items,
            "dim": dataset.dim,
            "levels": levels,
            "codebook_size": codebook_size,
            "id_space_size": codebook_size**levels,
            "max_iter": max_iter,
            "seeds": seed_list,
            "tokenizers": list(tokenizer_factories.keys()),
            "pq_subspace_slices": [list(sl) for sl in pq_slices],
            "pq_subspace_dims": [end - start for start, end in pq_slices],
        },
        "provenance": provenance,
        "hypothesis": hypothesis,
        "tokenizers": results_by_tokenizer,
        "total_runtime_ms": total_runtime_ms,
    }
