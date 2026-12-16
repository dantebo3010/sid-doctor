"""Seed-stability analysis (ARI) and preregistered experiments E1, E2 & E3 runners."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from typing import Any, Callable, Hashable, Sequence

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


def _run_tokenizer_seed_sweep(
    dataset: Dataset,
    *,
    levels: int,
    codebook_size: int,
    max_iter: int,
    seeds: Sequence[int],
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], list[int], list[tuple[int, int]], float]:
    """Run RK-Means, PQ, and Random tokenizers across seeds and aggregate metrics + ARI."""
    seed_list = list(seeds)
    if len(seed_list) < 2:
        raise ValueError("Seed-stability sweep requires at least 2 seeds.")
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
        for idx, seed in enumerate(seed_list, start=1):
            t0 = time.perf_counter()
            tok_result = factory(seed).fit_transform(dataset)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            run_metrics = compute_run_metrics(tok_result, runtime_ms=elapsed_ms)
            run_metrics["seed"] = seed
            per_seed_runs.append(run_metrics)
            codes_by_seed[seed] = tok_result.base_codes

            if progress_cb is not None:
                mse = run_metrics["final_reconstruction_mse"]
                mse_str = f"{mse:.6f}" if mse is not None else "null"
                progress_cb(
                    f"[{name:7s} {idx}/{len(seed_list)}] seed={seed} "
                    f"uniq={run_metrics['uniqueness']:.4f} mse={mse_str} "
                    f"({elapsed_ms / 1000.0:.1f}s)"
                )

        results_by_tokenizer[name] = _aggregate_tokenizer_runs(
            per_seed_runs,
            codes_by_seed,
            levels=levels,
        )

    total_runtime_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return results_by_tokenizer, seed_list, pq_slices, total_runtime_ms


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
    results_by_tokenizer, seed_list, pq_slices, total_runtime_ms = (
        _run_tokenizer_seed_sweep(
            dataset,
            levels=levels,
            codebook_size=codebook_size,
            max_iter=max_iter,
            seeds=seeds,
        )
    )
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
            "tokenizers": list(results_by_tokenizer.keys()),
            "pq_subspace_slices": [list(sl) for sl in pq_slices],
            "pq_subspace_dims": [end - start for start, end in pq_slices],
        },
        "provenance": provenance,
        "hypothesis": hypothesis,
        "tokenizers": results_by_tokenizer,
        "total_runtime_ms": total_runtime_ms,
    }


def evaluate_e3_hypothesis(
    rkmeans_result: dict[str, Any],
    *,
    uniqueness_range_threshold: float = 0.05,
    prefix1_ari_max_threshold: float = 0.30,
) -> dict[str, Any]:
    """Evaluate the preregistered E3 replication hypothesis on RK-Means results.

    Primary hypothesis:
      1. RK-Means uniqueness range across seeds < 0.05, AND
      2. RK-Means mean prefix-1 ARI <= 0.30.
    Falsified if either fails.
    """
    uniqueness_range = float(rkmeans_result["metrics_summary"]["uniqueness"]["range"])
    mean_prefix1_ari = float(rkmeans_result["stability_ari"]["prefix_1"]["summary"]["mean"])
    mean_full_ari = float(rkmeans_result["stability_ari"]["full_base"]["summary"]["mean"])

    uniqueness_stable = uniqueness_range < uniqueness_range_threshold
    prefix1_ari_low = mean_prefix1_ari <= prefix1_ari_max_threshold
    supported = uniqueness_stable and prefix1_ari_low

    return {
        "status": "supported" if supported else "falsified",
        "supported": supported,
        "rkmeans_uniqueness_range": uniqueness_range,
        "uniqueness_range_threshold": uniqueness_range_threshold,
        "uniqueness_stable": uniqueness_stable,
        "rkmeans_mean_prefix1_ari": mean_prefix1_ari,
        "prefix1_ari_max_threshold": prefix1_ari_max_threshold,
        "prefix1_ari_within_threshold": prefix1_ari_low,
        "rkmeans_mean_full_code_ari": mean_full_ari,
    }


def run_e3_experiment(
    dataset: Dataset,
    *,
    levels: int = 3,
    codebook_size: int = 24,
    max_iter: int = 20,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    provenance: dict[str, Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run preregistered experiment E3 (BANKING77 replication of E1)."""
    results_by_tokenizer, seed_list, pq_slices, total_runtime_ms = (
        _run_tokenizer_seed_sweep(
            dataset,
            levels=levels,
            codebook_size=codebook_size,
            max_iter=max_iter,
            seeds=seeds,
            progress_cb=progress_cb,
        )
    )
    hypothesis = evaluate_e3_hypothesis(results_by_tokenizer["rkmeans"])

    return {
        "experiment": "E3",
        "question": (
            "Does E1's pattern (tight aggregate diagnostics, churning item assignments) "
            "replicate on a second public corpus, single-domain instead of 150 intents?"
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
            "tokenizers": list(results_by_tokenizer.keys()),
            "pq_subspace_slices": [list(sl) for sl in pq_slices],
            "pq_subspace_dims": [end - start for start, end in pq_slices],
        },
        "provenance": provenance,
        "hypothesis": hypothesis,
        "tokenizers": results_by_tokenizer,
        "total_runtime_ms": total_runtime_ms,
    }


def e2_group_seeds(
    *,
    n_groups: int = 5,
    restarts_per_group: int = 4,
    group_seed_stride: int = 100,
) -> list[list[int]]:
    """Build deterministic disjoint seed groups for E2: group g uses g*stride + 0..R-1."""
    if n_groups < 2:
        raise ValueError(f"E2 requires n_groups >= 2, got {n_groups}.")
    if restarts_per_group < 1:
        raise ValueError(f"E2 requires restarts_per_group >= 1, got {restarts_per_group}.")
    if group_seed_stride < restarts_per_group:
        raise ValueError(
            f"group_seed_stride ({group_seed_stride}) must be >= restarts_per_group "
            f"({restarts_per_group}) to guarantee distinct seeds across groups."
        )
    return [
        [g * group_seed_stride + r for r in range(restarts_per_group)]
        for g in range(n_groups)
    ]


def select_best_restart(restarts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the restart with lowest final_reconstruction_mse (ties broken by lowest seed)."""
    if not restarts:
        raise ValueError("Cannot select best restart from an empty sequence.")
    for run in restarts:
        if run.get("final_reconstruction_mse") is None:
            raise ValueError(
                f"Restart seed={run.get('seed')} has undefined final_reconstruction_mse."
            )
    return min(
        restarts,
        key=lambda run: (float(run["final_reconstruction_mse"]), int(run["seed"])),
    )


def compute_same_seed_ari(
    codes_a_by_seed: dict[int, list[tuple[int, ...]]],
    codes_b_by_seed: dict[int, list[tuple[int, ...]]],
    *,
    prefix_len: int,
) -> dict[str, Any]:
    """Compute per-seed ARI comparing two conditions evaluated on the same seeds."""
    seeds_a = sorted(codes_a_by_seed)
    seeds_b = sorted(codes_b_by_seed)
    if not seeds_a:
        raise ValueError("At least 1 seed is required to compute same-seed ARI.")
    if seeds_a != seeds_b:
        raise ValueError(f"Seed sets must match for same-seed ARI: {seeds_a} vs {seeds_b}.")

    per_seed: list[dict[str, Any]] = []
    values: list[float] = []
    for seed in seeds_a:
        labels_a = [code[:prefix_len] for code in codes_a_by_seed[seed]]
        labels_b = [code[:prefix_len] for code in codes_b_by_seed[seed]]
        ari = adjusted_rand_index(labels_a, labels_b)
        per_seed.append({"seed": seed, "ari": ari})
        values.append(ari)

    return {
        "prefix_len": prefix_len,
        "n_seeds": len(seeds_a),
        "summary": summarize_values(values),
        "per_seed": per_seed,
    }


def evaluate_e2_hypothesis(
    first_condition: dict[str, Any],
    best4_condition: dict[str, Any],
    *,
    prefix1_ari_gain_threshold: float = 0.10,
) -> dict[str, Any]:
    """Evaluate the preregistered E2 hypothesis comparing BEST4 vs FIRST.

    Primary hypothesis:
      1. BEST4 mean final MSE < FIRST mean final MSE, AND
      2. BEST4 mean prefix_1 ARI exceeds FIRST mean prefix_1 ARI by >= 0.10.
    Falsified if either fails.
    """
    first_mean_mse = float(
        first_condition["metrics_summary"]["final_reconstruction_mse"]["mean"]
    )
    best4_mean_mse = float(
        best4_condition["metrics_summary"]["final_reconstruction_mse"]["mean"]
    )
    mse_delta = best4_mean_mse - first_mean_mse
    mse_improved = best4_mean_mse < first_mean_mse

    first_mean_p1 = float(first_condition["stability_ari"]["prefix_1"]["summary"]["mean"])
    best4_mean_p1 = float(best4_condition["stability_ari"]["prefix_1"]["summary"]["mean"])
    p1_ari_gain = best4_mean_p1 - first_mean_p1
    ari_gain_meets_threshold = p1_ari_gain >= prefix1_ari_gain_threshold

    supported = mse_improved and ari_gain_meets_threshold
    if supported:
        interpretation = (
            "supported: BEST4 lowered mean final MSE and raised mean prefix_1 ARI "
            f"by >= {prefix1_ari_gain_threshold:.2f}, supporting under-convergence / "
            "bad local minima as a primary driver."
        )
    elif mse_improved:
        interpretation = (
            "falsified: BEST4 lowered mean final MSE, but mean prefix_1 ARI gain was "
            f"< {prefix1_ari_gain_threshold:.2f}, supporting partition ambiguity over "
            "bad local minima as the main story on these vectors."
        )
    else:
        interpretation = (
            "falsified: BEST4 did not lower mean final MSE relative to FIRST."
        )

    return {
        "status": "supported" if supported else "falsified",
        "supported": supported,
        "first_mean_final_mse": first_mean_mse,
        "best4_mean_final_mse": best4_mean_mse,
        "mse_delta_best4_minus_first": mse_delta,
        "mse_improved": mse_improved,
        "first_mean_prefix1_ari": first_mean_p1,
        "best4_mean_prefix1_ari": best4_mean_p1,
        "prefix1_ari_gain_best4_minus_first": p1_ari_gain,
        "prefix1_ari_gain_threshold": prefix1_ari_gain_threshold,
        "ari_gain_meets_threshold": ari_gain_meets_threshold,
        "interpretation": interpretation,
    }


def run_e2_experiment(
    dataset: Dataset,
    *,
    levels: int = 3,
    codebook_size: int = 24,
    n_groups: int = 5,
    restarts_per_group: int = 4,
    group_seed_stride: int = 100,
    base_max_iter: int = 20,
    long_max_iter: int = 100,
    provenance: dict[str, Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run preregistered experiment E2 (FIRST vs BEST4 vs LONG) on RK-Means."""
    group_seeds = e2_group_seeds(
        n_groups=n_groups,
        restarts_per_group=restarts_per_group,
        group_seed_stride=group_seed_stride,
    )
    t_start = time.perf_counter()

    groups_output: list[dict[str, Any]] = []
    first_runs: list[dict[str, Any]] = []
    first_codes: dict[int, list[tuple[int, ...]]] = {}
    best4_runs: list[dict[str, Any]] = []
    best4_codes: dict[int, list[tuple[int, ...]]] = {}

    base_total_ms = 0.0
    total_base = n_groups * restarts_per_group
    done_base = 0
    for g, seeds in enumerate(group_seeds):
        restarts: list[dict[str, Any]] = []
        codes_in_group: dict[int, list[tuple[int, ...]]] = {}
        for r_idx, seed in enumerate(seeds):
            t0 = time.perf_counter()
            tok_result = RKMeansTokenizer(
                levels=levels,
                codebook_size=codebook_size,
                max_iter=base_max_iter,
                seed=seed,
            ).fit_transform(dataset)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            base_total_ms += elapsed_ms
            done_base += 1

            run_metrics = compute_run_metrics(tok_result, runtime_ms=elapsed_ms)
            run_metrics["group"] = g
            run_metrics["restart_index"] = r_idx
            run_metrics["seed"] = seed
            run_metrics["max_iter"] = base_max_iter
            restarts.append(run_metrics)
            codes_in_group[seed] = tok_result.base_codes

            if progress_cb is not None:
                progress_cb(
                    f"[base {done_base:2d}/{total_base}] g={g} r={r_idx} seed={seed:3d} "
                    f"max_iter={base_max_iter} mse={run_metrics['final_reconstruction_mse']:.6f} "
                    f"uniq={run_metrics['uniqueness']:.4f} ({elapsed_ms / 1000.0:.1f}s)"
                )

        first_run = restarts[0]
        best_run = select_best_restart(restarts)

        first_runs.append(dict(first_run))
        first_codes[int(first_run["seed"])] = codes_in_group[int(first_run["seed"])]

        best4_runs.append(dict(best_run))
        best4_codes[int(best_run["seed"])] = codes_in_group[int(best_run["seed"])]

        groups_output.append(
            {
                "group": g,
                "seeds": seeds,
                "first_seed": int(first_run["seed"]),
                "selected_best4_seed": int(best_run["seed"]),
                "selected_best4_mse": float(best_run["final_reconstruction_mse"]),
                "restarts": restarts,
            }
        )

    long_runs: list[dict[str, Any]] = []
    long_codes: dict[int, list[tuple[int, ...]]] = {}
    long_total_ms = 0.0
    first_seeds = [seeds[0] for seeds in group_seeds]
    for g, seed in enumerate(first_seeds):
        t0 = time.perf_counter()
        tok_result = RKMeansTokenizer(
            levels=levels,
            codebook_size=codebook_size,
            max_iter=long_max_iter,
            seed=seed,
        ).fit_transform(dataset)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        long_total_ms += elapsed_ms

        run_metrics = compute_run_metrics(tok_result, runtime_ms=elapsed_ms)
        run_metrics["group"] = g
        run_metrics["restart_index"] = 0
        run_metrics["seed"] = seed
        run_metrics["max_iter"] = long_max_iter
        long_runs.append(run_metrics)
        long_codes[seed] = tok_result.base_codes

        if progress_cb is not None:
            progress_cb(
                f"[long {g + 1:2d}/{n_groups}] g={g} seed={seed:3d} "
                f"max_iter={long_max_iter} mse={run_metrics['final_reconstruction_mse']:.6f} "
                f"uniq={run_metrics['uniqueness']:.4f} ({elapsed_ms / 1000.0:.1f}s)"
            )

    conditions = {
        "first": _aggregate_tokenizer_runs(first_runs, first_codes, levels=levels),
        "best4": _aggregate_tokenizer_runs(best4_runs, best4_codes, levels=levels),
        "long": _aggregate_tokenizer_runs(long_runs, long_codes, levels=levels),
    }

    same_seed_first_vs_long: dict[str, Any] = {
        "prefix_1": compute_same_seed_ari(first_codes, long_codes, prefix_len=1),
    }
    if levels >= 2:
        same_seed_first_vs_long["prefix_2"] = compute_same_seed_ari(
            first_codes, long_codes, prefix_len=2
        )
    same_seed_first_vs_long["full_base"] = compute_same_seed_ari(
        first_codes, long_codes, prefix_len=levels
    )

    hypothesis = evaluate_e2_hypothesis(conditions["first"], conditions["best4"])
    total_runtime_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return {
        "experiment": "E2",
        "question": (
            "Is E1's low cross-seed ARI mainly under-convergence / bad local minima, "
            "or many near-equal partitions?"
        ),
        "config": {
            "source": dataset.source,
            "n_items": dataset.n_items,
            "dim": dataset.dim,
            "tokenizer": "rkmeans",
            "levels": levels,
            "codebook_size": codebook_size,
            "id_space_size": codebook_size**levels,
            "n_groups": n_groups,
            "restarts_per_group": restarts_per_group,
            "group_seed_stride": group_seed_stride,
            "base_max_iter": base_max_iter,
            "long_max_iter": long_max_iter,
            "group_seeds": group_seeds,
            "first_seeds": first_seeds,
            "total_base_runs": total_base,
            "total_long_runs": n_groups,
            "total_runs": total_base + n_groups,
        },
        "provenance": provenance,
        "hypothesis": hypothesis,
        "groups": groups_output,
        "conditions": conditions,
        "same_seed_first_vs_long": same_seed_first_vs_long,
        "runtime_breakdown_ms": {
            "base_runs_ms": round(base_total_ms, 2),
            "long_runs_ms": round(long_total_ms, 2),
            "total_ms": total_runtime_ms,
        },
        "total_runtime_ms": total_runtime_ms,
    }
