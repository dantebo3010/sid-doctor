#!/usr/bin/env python3
"""Run preregistered experiment E6: CCE metric inflation vs. catalog collision rate on CLINC150.

Implements the exact preregistered protocol in experiments/E6_PROTOCOL.md using
stdlib-only code and existing sid_doctor primitives (no library modifications).

Usage:
    PYTHONPATH=src python3 experiments/run_e6.py --offline
    PYTHONPATH=src python3 experiments/run_e6.py --offline --output experiments/results/e6_clinc150_proxy.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from sid_doctor.clinc150 import (
    CLINC150_AUTHORS_REPO,
    CLINC150_BLOB_SHA,
    CLINC150_EXPECTED_BYTES,
    CLINC150_LICENSE,
    CLINC150_LICENSE_URL,
    CLINC150_MASTER_REV,
    CLINC150_PAPER,
    CLINC150_UCI_CITATION,
    CLINC150_URL,
    DEFAULT_CACHE_DIR,
    _stable_hash_bucket_and_sign,
    fetch_clinc150_bytes,
    tokenize_text,
)
from sid_doctor.data import Dataset
from sid_doctor.decode import constrained_beam_search, unconstrained_beam_search
from sid_doctor.evaluate import EvaluationQuery, evaluate_predictions
from sid_doctor.sidfiles import SidCatalog
from sid_doctor.stability import summarize_values
from sid_doctor.tokenizer import RKMeansTokenizer, RandomCodeTokenizer
from sid_doctor.trie import PrefixTrie

DEFAULT_OUTPUT = Path("experiments") / "results" / "e6_clinc150_proxy.json"

E6_EXPECTED_BYTES = CLINC150_EXPECTED_BYTES
E6_EXPECTED_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
E6_EXPECTED_TRAIN_COUNT = 15_000
E6_EXPECTED_TEST_COUNT = 4_500
E6_EXPECTED_INTENT_COUNT = 150

E6_DIM = 64
E6_LEVELS = 3
E6_CODEBOOK_SIZES: tuple[int, ...] = (2, 3, 4, 6, 8)
E6_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
E6_MAX_ITER = 20
E6_BEAM_WIDTH = 16
E6_NUM_RESULTS = 10
E6_KS: tuple[int, ...] = (1, 5, 10)
E6_PRIMARY_K = 10
E6_WALL_CLOCK_CAP_SECONDS = 1200.0

E6_MIN_ITEM_HIT_AT_K8 = 0.25
E6_MIN_MARGIN_OVER_MAJORITY_AT_K8 = 0.15
E6_MIN_SPEARMAN_RHO = 0.90
E6_MIN_INFLATION_GAP_K2_MINUS_K8 = 1.50

E6_METHODS: tuple[str, ...] = (
    "rkmeans_constrained",
    "rkmeans_unconstrained",
    "random_constrained",
    "majority_bucket",
)

E6_LIMITATIONS: list[str] = [
    "Hashed TF-IDF, not neural embeddings: 64-dim signed hashed TF-IDF bag-of-n-grams vectors are sparse and lexically brittle compared to dense pretrained neural embeddings.",
    "Not a trained seq2seq retriever: the predictor is a zero-parameter telescoping residual-centroid scorer paired with stdlib beam search over RK-Means codebooks, not a learned generative recommender.",
    "Small, supervised proxy catalog (N = 150): catalog items are 150 CLINC150 intent centroids constructed from train intent labels, orders of magnitude smaller than production recommendation catalogs.",
    "Single corpus and single embedding geometry: only CLINC150 (dim = 64, L = 3) is evaluated here.",
    "No downstream retrieval quality claim: E6 measures CCE metric-inflation mechanics on a controlled proxy task and makes no claim about downstream Recall@K, NDCG@K, or MRR@K of any real model or tokenizer.",
    "No novelty claim: collision-driven SID-vs-item metric inflation is already established by Zhang et al. (arXiv:2605.25330v2, CIKM 2026); E6 is strictly a CPU-small replication and instrumentation check.",
]

E6_PROTOCOL_RESOLUTIONS: list[str] = [
    "random_constrained empirical centroids are computed sequentially across levels l=0..L-1 (at level l, each token centroid is the mean of current train-catalog residuals assigned that token, or [0.0]*dim if unused, then subtracted before level l+1), matching RK-Means residual subtraction.",
    "Spearman rank correlation uses standard average-rank tie handling and Pearson correlation of rank vectors; undefined (zero-variance) rank vectors return null and fail the >= 0.90 conjunct.",
    "Per-(method, K) aggregates over seeds report mean, sample std (ddof=1), min, max, and range; inflation ratio summaries are null if any seed at that (method, K) has an undefined (null) ratio.",
]


class WallClockCapExceeded(RuntimeError):
    """Raised when experiment wall-clock time exceeds the preregistered stopping cap."""


def parse_clinc150_train_test_strict(
    raw_bytes: bytes,
    *,
    expected_train: int = E6_EXPECTED_TRAIN_COUNT,
    expected_test: int = E6_EXPECTED_TEST_COUNT,
    expected_intents: int = E6_EXPECTED_INTENT_COUNT,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """Parse CLINC150 train and test splits strictly (val and oos_* untouched)."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse CLINC150 JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("CLINC150 JSON root must be an object mapping split names to lists.")

    for split_name in ("train", "test"):
        if split_name not in payload or not isinstance(payload[split_name], list):
            raise ValueError(f"Missing or malformed '{split_name}' split in CLINC150 JSON.")

    def _parse_rows(split_name: str) -> tuple[list[tuple[str, str]], set[str]]:
        rows_out: list[tuple[str, str]] = []
        intents: set[str] = set()
        for idx, row in enumerate(payload[split_name]):
            if (
                not isinstance(row, list)
                or len(row) < 2
                or not isinstance(row[0], str)
                or not isinstance(row[1], str)
            ):
                raise ValueError(
                    f"Malformed entry at split '{split_name}' index {idx}: "
                    f"expected [utterance, intent] strings."
                )
            rows_out.append((row[0], row[1]))
            intents.add(row[1])
        return rows_out, intents

    train_rows, train_intents = _parse_rows("train")
    test_rows, test_intents = _parse_rows("test")

    if len(train_rows) != expected_train:
        raise ValueError(
            f"Pre-run integrity abort: train split has {len(train_rows)} rows, "
            f"expected {expected_train}."
        )
    if len(test_rows) != expected_test:
        raise ValueError(
            f"Pre-run integrity abort: test split has {len(test_rows)} rows, "
            f"expected {expected_test}."
        )
    if len(train_intents) != expected_intents:
        raise ValueError(
            f"Pre-run integrity abort: train split has {len(train_intents)} intents, "
            f"expected {expected_intents}."
        )
    if len(test_intents) != expected_intents:
        raise ValueError(
            f"Pre-run integrity abort: test split has {len(test_intents)} intents, "
            f"expected {expected_intents}."
        )
    if train_intents != test_intents:
        raise ValueError(
            "Pre-run integrity abort: train and test intent label sets do not match."
        )

    return train_rows, test_rows, sorted(train_intents)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm_sq = sum(x * x for x in vec)
    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [x * inv_norm for x in vec]
    return vec


def build_e6_embeddings(
    train_rows: Sequence[tuple[str, str]],
    test_rows: Sequence[tuple[str, str]],
    sorted_intents: Sequence[str],
    *,
    dim: int = E6_DIM,
    include_bigrams: bool = True,
) -> tuple[Dataset, list[str], list[str], list[list[float]], dict[str, Any]]:
    """Build train-fitted IDF, N intent-prototype catalog vectors, and held-out test vectors.

    Zero test utterances, test term frequencies, or test labels are accessed during
    IDF fitting or catalog prototype construction.
    """
    n_train = len(train_rows)
    if n_train == 0:
        raise ValueError("train_rows must be non-empty.")

    train_term_counts: list[Counter[str]] = []
    doc_freq: Counter[str] = Counter()
    for utterance, _intent in train_rows:
        counts = Counter(tokenize_text(utterance, include_bigrams=include_bigrams))
        train_term_counts.append(counts)
        for term in counts:
            doc_freq[term] += 1

    idf_train: dict[str, float] = {
        term: math.log((1.0 + n_train) / (1.0 + df)) + 1.0
        for term, df in doc_freq.items()
    }
    feature_map: dict[str, tuple[int, float]] = {
        term: _stable_hash_bucket_and_sign(term, dim) for term in doc_freq
    }

    intent_sums: dict[str, list[float]] = {intent: [0.0] * dim for intent in sorted_intents}
    intent_counts: dict[str, int] = {intent: 0 for intent in sorted_intents}

    for (_utterance, intent), counts in zip(train_rows, train_term_counts):
        vec = [0.0] * dim
        for term, tf in counts.items():
            bucket, sign = feature_map[term]
            vec[bucket] += sign * float(tf) * idf_train[term]
        vec = _l2_normalize(vec)

        acc = intent_sums[intent]
        for d in range(dim):
            acc[d] += vec[d]
        intent_counts[intent] += 1

    catalog_item_ids: list[str] = []
    catalog_vectors: list[list[float]] = []
    for intent in sorted_intents:
        count = intent_counts[intent]
        if count <= 0:
            raise ValueError(f"Intent '{intent}' has zero train utterances.")
        inv_c = 1.0 / count
        mean_vec = [val * inv_c for val in intent_sums[intent]]
        catalog_item_ids.append(f"intent:{intent}")
        catalog_vectors.append(_l2_normalize(mean_vec))

    catalog_dataset = Dataset(
        item_ids=catalog_item_ids,
        vectors=catalog_vectors,
        source="clinc150:train_intent_prototypes",
    )

    test_query_ids: list[str] = []
    test_targets: list[str] = []
    test_vectors: list[list[float]] = []
    zero_in_vocab_test_queries = 0

    for idx, (utterance, intent) in enumerate(test_rows):
        counts = Counter(tokenize_text(utterance, include_bigrams=include_bigrams))
        vec = [0.0] * dim
        has_in_vocab = False
        for term, tf in counts.items():
            idf_val = idf_train.get(term)
            if idf_val is None:
                continue
            has_in_vocab = True
            bucket, sign = feature_map[term]
            vec[bucket] += sign * float(tf) * idf_val
        if has_in_vocab:
            vec = _l2_normalize(vec)
        else:
            zero_in_vocab_test_queries += 1

        test_query_ids.append(f"clinc150_test_{idx:05d}")
        test_targets.append(f"intent:{intent}")
        test_vectors.append(vec)

    embed_stats = {
        "train_vocab_size": len(idf_train),
        "n_train_utterances": n_train,
        "n_catalog_intents": len(sorted_intents),
        "n_test_queries": len(test_rows),
        "zero_in_vocab_test_queries": zero_in_vocab_test_queries,
    }
    return catalog_dataset, test_query_ids, test_targets, test_vectors, embed_stats


def build_empirical_random_codebooks(
    vectors: Sequence[Sequence[float]],
    base_codes: Sequence[tuple[int, ...]],
    *,
    levels: int,
    codebook_size: int,
) -> list[list[list[float]]]:
    """Build empirical per-level residual centroids from train catalog prototypes."""
    if not vectors:
        raise ValueError("Cannot build empirical codebooks from empty vectors.")
    dim = len(vectors[0])
    residuals = [list(vec) for vec in vectors]
    codebooks: list[list[list[float]]] = []

    for lvl in range(levels):
        sums = [[0.0] * dim for _ in range(codebook_size)]
        counts = [0] * codebook_size
        for vec, code in zip(residuals, base_codes):
            c_idx = code[lvl]
            counts[c_idx] += 1
            acc = sums[c_idx]
            for d in range(dim):
                acc[d] += vec[d]

        centroids: list[list[float]] = []
        for c_idx in range(codebook_size):
            cnt = counts[c_idx]
            if cnt > 0:
                inv = 1.0 / cnt
                centroids.append([val * inv for val in sums[c_idx]])
            else:
                centroids.append([0.0] * dim)
        codebooks.append(centroids)

        for i, code in enumerate(base_codes):
            centroid = centroids[code[lvl]]
            res = residuals[i]
            for d in range(dim):
                res[d] -= centroid[d]

    return codebooks


def make_residual_centroid_score_fn(
    query_vec: Sequence[float],
    codebooks: Sequence[Sequence[Sequence[float]]],
) -> Callable[[tuple[int, ...]], dict[int, float]]:
    """Telescoping residual-centroid step scorer: ||r_l||_2^2 - ||r_l - C_l[c]||_2^2."""
    dim = len(query_vec)
    q_norm_sq = sum(x * x for x in query_vec)
    k_size = len(codebooks[0])

    def _score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
        lvl = len(prefix)
        if lvl == 0:
            r_l = query_vec
            r_norm_sq = q_norm_sq
        else:
            r_l = list(query_vec)
            for j, tok in enumerate(prefix):
                centroid_j = codebooks[j][tok]
                for d in range(dim):
                    r_l[d] -= centroid_j[d]
            r_norm_sq = sum(x * x for x in r_l)

        level_cb = codebooks[lvl]
        scores: dict[int, float] = {}
        for c in range(k_size):
            centroid = level_cb[c]
            sq_dist = 0.0
            for x, y in zip(r_l, centroid):
                diff = x - y
                sq_dist += diff * diff
            scores[c] = r_norm_sq - sq_dist
        return scores

    return _score_fn


def rank_majority_bucket_sids(
    base_codes: Sequence[tuple[int, ...]],
    *,
    num_results: int = E6_NUM_RESULTS,
) -> tuple[tuple[int, ...], ...]:
    """Rank unique catalog SIDs by descending train collision-group size, ties lexicographically."""
    group_sizes = Counter(base_codes)
    ordered = sorted(group_sizes.keys(), key=lambda sid: (-group_sizes[sid], sid))
    return tuple(ordered[:num_results])


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(
    xs: Sequence[float],
    ys: Sequence[float],
) -> float | None:
    """Compute Spearman rank correlation with average-rank tie handling (stdlib only)."""
    if len(xs) != len(ys):
        raise ValueError(f"xs and ys must have equal length, got {len(xs)} and {len(ys)}.")
    if len(xs) < 2:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = statistics.fmean(rx)
    mean_y = statistics.fmean(ry)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    den_x = sum((a - mean_x) ** 2 for a in rx)
    den_y = sum((b - mean_y) ** 2 for b in ry)
    denom = math.sqrt(den_x * den_y)
    if denom == 0.0:
        return None
    return num / denom


def _summarize_optional_values(values: Sequence[float | None]) -> dict[str, Any]:
    defined = [float(v) for v in values if v is not None]
    all_defined = len(defined) == len(values) and len(values) > 0
    return {
        "n_total": len(values),
        "n_defined": len(defined),
        "all_defined": all_defined,
        "summary": summarize_values(defined) if all_defined else None,
    }


def _aggregate_method_capacity_runs(
    runs: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int],
) -> dict[str, Any]:
    catalog_keys = (
        "unique_catalog_sids",
        "pre_suffix_collision_rate",
        "colliding_target_query_rate",
        "max_collision_group_size",
        "mean_collision_group_size",
    )
    catalog_summary = {
        key: summarize_values([float(r["catalog_diagnostics"][key]) for r in runs])
        for key in catalog_keys
    }

    per_k_summary: dict[str, Any] = {}
    for k in ks:
        k_key = str(k)
        always_defined_keys = (
            "sid_hit",
            "item_hit",
            "sid_ndcg",
            "item_ndcg",
            "invalid_prediction_rate",
            "duplicate_prediction_rate",
        )
        block: dict[str, Any] = {
            m: summarize_values([float(r["per_k"][k_key][m]) for r in runs])
            for m in always_defined_keys
        }
        for opt_m in ("hit_inflation_ratio", "ndcg_inflation_ratio"):
            opt_res = _summarize_optional_values([r["per_k"][k_key][opt_m] for r in runs])
            block[opt_m] = opt_res["summary"]
            block[f"{opt_m}_all_defined"] = opt_res["all_defined"]
            block[f"{opt_m}_n_defined"] = opt_res["n_defined"]
        per_k_summary[k_key] = block

    runtime_keys = ("tokenize_ms", "decode_ms", "evaluate_ms")
    runtime_summary = {
        key: summarize_values([float(r["runtime_ms"][key]) for r in runs])
        for key in runtime_keys
    }

    return {
        "n_seeds": len(runs),
        "catalog_diagnostics": catalog_summary,
        "per_k": per_k_summary,
        "runtime_ms": runtime_summary,
    }


def compute_method_spearman(
    method_agg_by_k: dict[str, dict[str, Any]],
    *,
    codebook_sizes: Sequence[int],
    primary_k: int = E6_PRIMARY_K,
) -> dict[str, Any]:
    """Compute Spearman rho between per-K mean pre_suffix_collision_rate and mean ndcg_inflation_ratio@K_eval."""
    k_eval_key = str(primary_k)
    collision_means: list[float] = []
    inflation_means: list[float | None] = []
    all_seeds_defined = True

    for cap_k in codebook_sizes:
        agg = method_agg_by_k[str(cap_k)]
        collision_means.append(agg["catalog_diagnostics"]["pre_suffix_collision_rate"]["mean"])
        per_k_block = agg["per_k"][k_eval_key]
        if not per_k_block["ndcg_inflation_ratio_all_defined"]:
            all_seeds_defined = False
        ratio_summary = per_k_block["ndcg_inflation_ratio"]
        inflation_means.append(ratio_summary["mean"] if ratio_summary is not None else None)

    if all_seeds_defined and all(v is not None for v in inflation_means):
        rho = spearman_rank_correlation(
            collision_means,
            [float(v) for v in inflation_means],
        )
    else:
        rho = None

    return {
        "codebook_sizes": list(codebook_sizes),
        "primary_k": primary_k,
        "pre_suffix_collision_rate_means": collision_means,
        "ndcg_inflation_ratio_means": inflation_means,
        "all_seeds_defined": all_seeds_defined,
        "spearman_rho": rho,
    }


def evaluate_e6_hypothesis(
    aggregates: dict[str, dict[str, dict[str, Any]]],
    spearman_by_method: dict[str, dict[str, Any]],
    *,
    codebook_sizes: Sequence[int] = E6_CODEBOOK_SIZES,
    primary_k: int = E6_PRIMARY_K,
) -> dict[str, Any]:
    """Evaluate the exact 3-conjunct preregistered E6 hypothesis on rkmeans_constrained."""
    k_eval_key = str(primary_k)
    low_cap_key = str(min(codebook_sizes))
    high_cap_key = str(max(codebook_sizes))

    rk_high = aggregates["rkmeans_constrained"][high_cap_key]["per_k"][k_eval_key]
    maj_high = aggregates["majority_bucket"][high_cap_key]["per_k"][k_eval_key]

    rk_item_hit_k8 = float(rk_high["item_hit"]["mean"])
    maj_item_hit_k8 = float(maj_high["item_hit"]["mean"])
    margin_k8 = rk_item_hit_k8 - maj_item_hit_k8
    c1_abs = rk_item_hit_k8 >= E6_MIN_ITEM_HIT_AT_K8
    c1_margin = margin_k8 >= E6_MIN_MARGIN_OVER_MAJORITY_AT_K8
    conjunct_1_pass = c1_abs and c1_margin

    rk_spearman = spearman_by_method["rkmeans_constrained"]
    all_defined = bool(rk_spearman["all_seeds_defined"])
    rho = rk_spearman["spearman_rho"]
    c2_rho = rho is not None and rho >= E6_MIN_SPEARMAN_RHO
    conjunct_2_pass = all_defined and c2_rho

    rk_low_ratio_block = aggregates["rkmeans_constrained"][low_cap_key]["per_k"][k_eval_key][
        "ndcg_inflation_ratio"
    ]
    rk_high_ratio_block = rk_high["ndcg_inflation_ratio"]
    ratio_k2 = float(rk_low_ratio_block["mean"]) if rk_low_ratio_block is not None else None
    ratio_k8 = float(rk_high_ratio_block["mean"]) if rk_high_ratio_block is not None else None
    inflation_gap = (
        (ratio_k2 - ratio_k8)
        if (ratio_k2 is not None and ratio_k8 is not None)
        else None
    )
    conjunct_3_pass = (
        inflation_gap is not None
        and inflation_gap >= E6_MIN_INFLATION_GAP_K2_MINUS_K8
    )

    supported = conjunct_1_pass and conjunct_2_pass and conjunct_3_pass
    return {
        "status": "supported" if supported else "falsified",
        "supported": supported,
        "primary_method": "rkmeans_constrained",
        "primary_k": primary_k,
        "conjunct_1_non_trivial_retrieval": {
            "passed": conjunct_1_pass,
            "capacity_k": int(high_cap_key),
            "rkmeans_constrained_mean_item_hit_at_10": rk_item_hit_k8,
            "min_item_hit_threshold": E6_MIN_ITEM_HIT_AT_K8,
            "meets_min_item_hit": c1_abs,
            "majority_bucket_mean_item_hit_at_10": maj_item_hit_k8,
            "margin_over_majority_bucket": margin_k8,
            "min_margin_threshold": E6_MIN_MARGIN_OVER_MAJORITY_AT_K8,
            "meets_min_margin": c1_margin,
        },
        "conjunct_2_monotonic_inflation_tracking": {
            "passed": conjunct_2_pass,
            "all_seeds_and_capacities_defined": all_defined,
            "spearman_rho": rho,
            "min_spearman_rho_threshold": E6_MIN_SPEARMAN_RHO,
            "meets_min_spearman_rho": c2_rho,
            "pre_suffix_collision_rate_means": rk_spearman["pre_suffix_collision_rate_means"],
            "ndcg_inflation_ratio_means": rk_spearman["ndcg_inflation_ratio_means"],
        },
        "conjunct_3_substantial_inflation_gap": {
            "passed": conjunct_3_pass,
            "low_capacity_k": int(low_cap_key),
            "high_capacity_k": int(high_cap_key),
            "mean_ndcg_inflation_ratio_at_low_k": ratio_k2,
            "mean_ndcg_inflation_ratio_at_high_k": ratio_k8,
            "inflation_gap": inflation_gap,
            "min_inflation_gap_threshold": E6_MIN_INFLATION_GAP_K2_MINUS_K8,
        },
    }


def _evaluate_method_run(
    *,
    method: str,
    catalog: SidCatalog,
    group_sizes: Counter[tuple[int, ...]],
    test_query_ids: Sequence[str],
    test_targets: Sequence[str],
    predictions_per_query: Sequence[tuple[tuple[int, ...], ...]],
    ks: Sequence[int],
    cap_k: int,
    seed: int,
    tokenize_ms: float,
    decode_ms: float,
) -> dict[str, Any]:
    t_eval = time.perf_counter()
    queries = [
        EvaluationQuery(query_id=qid, target=target, predictions=preds)
        for qid, target, preds in zip(test_query_ids, test_targets, predictions_per_query)
    ]
    report = evaluate_predictions(
        catalog,
        queries,
        ks=ks,
        predictions_source=f"e6:{method}:K={cap_k}:seed={seed}",
    )
    eval_ms = (time.perf_counter() - t_eval) * 1000.0

    # Stopping rule 2: Decoder-invariant abort for constrained methods.
    if method in ("rkmeans_constrained", "random_constrained"):
        for cm in report.per_k:
            if cm.invalid_prediction_rate > 0.0 or cm.duplicate_prediction_rate > 0.0:
                raise RuntimeError(
                    f"Decoder-invariant abort (Stopping Rule 2): {method} "
                    f"(K={cap_k}, seed={seed}, cutoff={cm.k}) reported "
                    f"invalid_prediction_rate={cm.invalid_prediction_rate}, "
                    f"duplicate_prediction_rate={cm.duplicate_prediction_rate}."
                )

    n_catalog = catalog.n_items
    unique_sids = report.unique_catalog_sids
    catalog_diag = {
        "n_catalog_items": n_catalog,
        "unique_catalog_sids": unique_sids,
        "pre_suffix_collision_rate": (n_catalog - unique_sids) / n_catalog,
        "colliding_target_query_rate": report.colliding_target_query_rate,
        "max_collision_group_size": max(group_sizes.values()),
        "mean_collision_group_size": n_catalog / unique_sids,
    }

    per_k_out: dict[str, Any] = {}
    for cm in report.per_k:
        per_k_out[str(cm.k)] = {
            "sid_hit": cm.sid_hit,
            "item_hit": cm.item_hit,
            "hit_inflation_ratio": cm.hit_inflation_ratio,
            "sid_ndcg": cm.sid_ndcg,
            "item_ndcg": cm.item_ndcg,
            "ndcg_inflation_ratio": cm.ndcg_inflation_ratio,
            "invalid_prediction_rate": cm.invalid_prediction_rate,
            "duplicate_prediction_rate": cm.duplicate_prediction_rate,
            "total_predictions": cm.total_predictions,
            "invalid_predictions": cm.invalid_predictions,
            "duplicate_predictions": cm.duplicate_predictions,
        }

    return {
        "method": method,
        "codebook_size": cap_k,
        "seed": seed,
        "catalog_diagnostics": catalog_diag,
        "per_k": per_k_out,
        "runtime_ms": {
            "tokenize_ms": round(tokenize_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "evaluate_ms": round(eval_ms, 2),
        },
    }


def run_e6_experiment(
    catalog_dataset: Dataset,
    test_query_ids: Sequence[str],
    test_targets: Sequence[str],
    test_vectors: Sequence[Sequence[float]],
    *,
    levels: int = E6_LEVELS,
    codebook_sizes: Sequence[int] = E6_CODEBOOK_SIZES,
    seeds: Sequence[int] = E6_SEEDS,
    max_iter: int = E6_MAX_ITER,
    beam_width: int = E6_BEAM_WIDTH,
    num_results: int = E6_NUM_RESULTS,
    ks: Sequence[int] = E6_KS,
    primary_k: int = E6_PRIMARY_K,
    wall_clock_cap_seconds: float = E6_WALL_CLOCK_CAP_SECONDS,
    embed_runtime_ms: float = 0.0,
    embed_stats: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the full preregistered E6 sweep across capacities, seeds, and all 4 methods."""
    t_total = time.perf_counter()

    def _check_cap(stage: str) -> None:
        elapsed = time.perf_counter() - t_total + (embed_runtime_ms / 1000.0)
        if elapsed > wall_clock_cap_seconds:
            raise WallClockCapExceeded(
                f"TIMED_OUT: wall-clock {elapsed:.2f} s exceeded cap "
                f"{wall_clock_cap_seconds:.1f} s during {stage}."
            )

    runs_by_method: dict[str, dict[str, list[dict[str, Any]]]] = {
        method: {str(cap_k): [] for cap_k in codebook_sizes}
        for method in E6_METHODS
    }

    stage_totals_ms = {
        "embed_ms": embed_runtime_ms,
        "tokenize_ms": 0.0,
        "decode_ms": 0.0,
        "evaluate_ms": 0.0,
    }

    n_queries = len(test_vectors)

    for cap_k in codebook_sizes:
        k_key = str(cap_k)
        for seed in seeds:
            _check_cap(f"K={cap_k}, seed={seed} start")

            # 1. Fit RK-Means once per (K, seed) for rkmeans_constrained, rkmeans_unconstrained, majority_bucket.
            t_tok = time.perf_counter()
            rk_tok = RKMeansTokenizer(
                levels=levels,
                codebook_size=cap_k,
                max_iter=max_iter,
                seed=seed,
                balanced=False,
            )
            rk_res = rk_tok.fit_transform(catalog_dataset)
            rk_catalog = SidCatalog(
                item_ids=list(rk_res.item_ids),
                codes=list(rk_res.base_codes),
                source=f"clinc150:train_intent_prototypes:rkmeans:K={cap_k}:seed={seed}",
                has_explicit_ids=True,
            )
            rk_trie = PrefixTrie(rk_res.base_codes)
            rk_group_sizes = Counter(rk_res.base_codes)
            rk_tok_ms = (time.perf_counter() - t_tok) * 1000.0
            stage_totals_ms["tokenize_ms"] += rk_tok_ms

            # 1a. rkmeans_constrained
            t_dec = time.perf_counter()
            rk_c_preds: list[tuple[tuple[int, ...], ...]] = []
            for q_vec in test_vectors:
                score_fn = make_residual_centroid_score_fn(q_vec, rk_res.codebooks)
                beams = constrained_beam_search(
                    rk_trie,
                    score_fn,
                    beam_width=beam_width,
                    num_results=num_results,
                )
                rk_c_preds.append(tuple(b.code for b in beams))
            rk_c_dec_ms = (time.perf_counter() - t_dec) * 1000.0
            stage_totals_ms["decode_ms"] += rk_c_dec_ms

            rk_c_run = _evaluate_method_run(
                method="rkmeans_constrained",
                catalog=rk_catalog,
                group_sizes=rk_group_sizes,
                test_query_ids=test_query_ids,
                test_targets=test_targets,
                predictions_per_query=rk_c_preds,
                ks=ks,
                cap_k=cap_k,
                seed=seed,
                tokenize_ms=rk_tok_ms,
                decode_ms=rk_c_dec_ms,
            )
            stage_totals_ms["evaluate_ms"] += rk_c_run["runtime_ms"]["evaluate_ms"]
            runs_by_method["rkmeans_constrained"][k_key].append(rk_c_run)

            _check_cap(f"K={cap_k}, seed={seed} after rkmeans_constrained")

            # 1b. rkmeans_unconstrained
            t_dec = time.perf_counter()
            rk_u_preds: list[tuple[tuple[int, ...], ...]] = []
            for q_vec in test_vectors:
                score_fn = make_residual_centroid_score_fn(q_vec, rk_res.codebooks)
                beams = unconstrained_beam_search(
                    levels,
                    cap_k,
                    score_fn,
                    beam_width=beam_width,
                    num_results=num_results,
                )
                rk_u_preds.append(tuple(b.code for b in beams))
            rk_u_dec_ms = (time.perf_counter() - t_dec) * 1000.0
            stage_totals_ms["decode_ms"] += rk_u_dec_ms

            rk_u_run = _evaluate_method_run(
                method="rkmeans_unconstrained",
                catalog=rk_catalog,
                group_sizes=rk_group_sizes,
                test_query_ids=test_query_ids,
                test_targets=test_targets,
                predictions_per_query=rk_u_preds,
                ks=ks,
                cap_k=cap_k,
                seed=seed,
                tokenize_ms=0.0,
                decode_ms=rk_u_dec_ms,
            )
            stage_totals_ms["evaluate_ms"] += rk_u_run["runtime_ms"]["evaluate_ms"]
            runs_by_method["rkmeans_unconstrained"][k_key].append(rk_u_run)

            # 1c. majority_bucket (on fitted RKMeansTokenizer catalog)
            t_dec = time.perf_counter()
            maj_top = rank_majority_bucket_sids(rk_res.base_codes, num_results=num_results)
            maj_preds = [maj_top] * n_queries
            maj_dec_ms = (time.perf_counter() - t_dec) * 1000.0
            stage_totals_ms["decode_ms"] += maj_dec_ms

            maj_run = _evaluate_method_run(
                method="majority_bucket",
                catalog=rk_catalog,
                group_sizes=rk_group_sizes,
                test_query_ids=test_query_ids,
                test_targets=test_targets,
                predictions_per_query=maj_preds,
                ks=ks,
                cap_k=cap_k,
                seed=seed,
                tokenize_ms=0.0,
                decode_ms=maj_dec_ms,
            )
            stage_totals_ms["evaluate_ms"] += maj_run["runtime_ms"]["evaluate_ms"]
            runs_by_method["majority_bucket"][k_key].append(maj_run)

            _check_cap(f"K={cap_k}, seed={seed} after rkmeans_unconstrained & majority_bucket")

            # 2. random_constrained
            t_tok = time.perf_counter()
            rnd_tok = RandomCodeTokenizer(
                levels=levels,
                codebook_size=cap_k,
                seed=seed,
            )
            rnd_res = rnd_tok.fit_transform(catalog_dataset)
            rnd_codebooks = build_empirical_random_codebooks(
                catalog_dataset.vectors,
                rnd_res.base_codes,
                levels=levels,
                codebook_size=cap_k,
            )
            rnd_catalog = SidCatalog(
                item_ids=list(rnd_res.item_ids),
                codes=list(rnd_res.base_codes),
                source=f"clinc150:train_intent_prototypes:random:K={cap_k}:seed={seed}",
                has_explicit_ids=True,
            )
            rnd_trie = PrefixTrie(rnd_res.base_codes)
            rnd_group_sizes = Counter(rnd_res.base_codes)
            rnd_tok_ms = (time.perf_counter() - t_tok) * 1000.0
            stage_totals_ms["tokenize_ms"] += rnd_tok_ms

            t_dec = time.perf_counter()
            rnd_preds: list[tuple[tuple[int, ...], ...]] = []
            for q_vec in test_vectors:
                score_fn = make_residual_centroid_score_fn(q_vec, rnd_codebooks)
                beams = constrained_beam_search(
                    rnd_trie,
                    score_fn,
                    beam_width=beam_width,
                    num_results=num_results,
                )
                rnd_preds.append(tuple(b.code for b in beams))
            rnd_dec_ms = (time.perf_counter() - t_dec) * 1000.0
            stage_totals_ms["decode_ms"] += rnd_dec_ms

            rnd_run = _evaluate_method_run(
                method="random_constrained",
                catalog=rnd_catalog,
                group_sizes=rnd_group_sizes,
                test_query_ids=test_query_ids,
                test_targets=test_targets,
                predictions_per_query=rnd_preds,
                ks=ks,
                cap_k=cap_k,
                seed=seed,
                tokenize_ms=rnd_tok_ms,
                decode_ms=rnd_dec_ms,
            )
            stage_totals_ms["evaluate_ms"] += rnd_run["runtime_ms"]["evaluate_ms"]
            runs_by_method["random_constrained"][k_key].append(rnd_run)

            if progress_cb is not None:
                c_at_10 = rk_c_run["per_k"][str(primary_k)]
                ratio_s = (
                    f"{c_at_10['ndcg_inflation_ratio']:.4f}"
                    if c_at_10["ndcg_inflation_ratio"] is not None
                    else "null"
                )
                elapsed_s = time.perf_counter() - t_total + (embed_runtime_ms / 1000.0)
                progress_cb(
                    f"[E6 K={cap_k} seed={seed}] "
                    f"coll={rk_c_run['catalog_diagnostics']['pre_suffix_collision_rate']:.4f} | "
                    f"rk_c item_hit@{primary_k}={c_at_10['item_hit']:.4f} "
                    f"ndcg_infl@{primary_k}={ratio_s} | elapsed={elapsed_s:.1f}s"
                )

    aggregates: dict[str, dict[str, dict[str, Any]]] = {}
    spearman_by_method: dict[str, dict[str, Any]] = {}
    for method in E6_METHODS:
        aggregates[method] = {
            str(cap_k): _aggregate_method_capacity_runs(
                runs_by_method[method][str(cap_k)],
                ks=ks,
            )
            for cap_k in codebook_sizes
        }
        spearman_by_method[method] = compute_method_spearman(
            aggregates[method],
            codebook_sizes=codebook_sizes,
            primary_k=primary_k,
        )

    hypothesis = evaluate_e6_hypothesis(
        aggregates,
        spearman_by_method,
        codebook_sizes=codebook_sizes,
        primary_k=primary_k,
    )

    total_runtime_ms = (time.perf_counter() - t_total) * 1000.0 + embed_runtime_ms

    return {
        "experiment": "E6",
        "protocol_doc": "experiments/E6_PROTOCOL.md",
        "status": "completed",
        "config": {
            "dataset": "CLINC150",
            "catalog_split": "train (intent prototypes, N=150)",
            "query_split": "test (held-out utterances)",
            "unused_splits": ["val", "oos_train", "oos_val", "oos_test"],
            "n_catalog_items": catalog_dataset.n_items,
            "n_queries": n_queries,
            "dim": catalog_dataset.dim,
            "levels": levels,
            "codebook_sizes": list(codebook_sizes),
            "seeds": list(seeds),
            "max_iter": max_iter,
            "beam_width": beam_width,
            "num_results": num_results,
            "ks": list(ks),
            "primary_k": primary_k,
            "methods": list(E6_METHODS),
            "wall_clock_cap_seconds": wall_clock_cap_seconds,
        },
        "provenance": provenance or {},
        "embedding_stats": embed_stats or {},
        "protocol_resolutions": list(E6_PROTOCOL_RESOLUTIONS),
        "hypothesis": hypothesis,
        "spearman": spearman_by_method,
        "aggregates": aggregates,
        "runs": runs_by_method,
        "stage_runtime_ms": {k: round(v, 2) for k, v in stage_totals_ms.items()},
        "total_runtime_ms": round(total_runtime_ms, 2),
        "limitations": list(E6_LIMITATIONS),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e6.py",
        description=(
            "Run preregistered E6 CCE metric-inflation experiment on CLINC150 "
            "(strictly matching experiments/E6_PROTOCOL.md)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(DEFAULT_CACHE_DIR),
        help=f"CLINC150 cache directory (default: {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Optional local path to CLINC150 data_full.json.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached or --input data_full.json without network requests.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write raw JSON results (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-(K, seed) progress lines.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    cfg = result["config"]
    hyp = result["hypothesis"]
    print(
        f"E6 complete | N_catalog={cfg['n_catalog_items']} | "
        f"N_queries={cfg['n_queries']} | dim={cfg['dim']} | L={cfg['levels']} | "
        f"K={cfg['codebook_sizes']} | seeds={cfg['seeds']} | "
        f"runtime={result['total_runtime_ms'] / 1000.0:.2f} s"
    )
    print(f"Hypothesis verdict: {hyp['status'].upper()}")
    c1 = hyp["conjunct_1_non_trivial_retrieval"]
    c2 = hyp["conjunct_2_monotonic_inflation_tracking"]
    c3 = hyp["conjunct_3_substantial_inflation_gap"]
    print(
        f"  Conjunct 1 (K=8 item_hit@10 >= 0.25 & >= maj + 0.15): {c1['passed']} "
        f"(rk_c={c1['rkmeans_constrained_mean_item_hit_at_10']:.4f}, "
        f"maj={c1['majority_bucket_mean_item_hit_at_10']:.4f}, "
        f"margin={c1['margin_over_majority_bucket']:.4f})"
    )
    rho_str = f"{c2['spearman_rho']:.4f}" if c2["spearman_rho"] is not None else "null"
    print(
        f"  Conjunct 2 (all defined & Spearman rho >= 0.90): {c2['passed']} "
        f"(all_defined={c2['all_seeds_and_capacities_defined']}, rho={rho_str})"
    )
    gap_str = f"{c3['inflation_gap']:.4f}" if c3["inflation_gap"] is not None else "null"
    print(
        f"  Conjunct 3 (ratio(K=2) - ratio(K=8) >= 1.50): {c3['passed']} "
        f"(K=2={c3['mean_ndcg_inflation_ratio_at_low_k']}, "
        f"K=8={c3['mean_ndcg_inflation_ratio_at_high_k']}, gap={gap_str})"
    )
    for method in E6_METHODS:
        print(f"  Method: {method} (Spearman rho={result['spearman'][method]['spearman_rho']})")
        for cap_k in cfg["codebook_sizes"]:
            agg = result["aggregates"][method][str(cap_k)]
            coll = agg["catalog_diagnostics"]["pre_suffix_collision_rate"]["mean"]
            p10 = agg["per_k"][str(cfg["primary_k"])]
            infl = p10["ndcg_inflation_ratio"]
            infl_str = f"{infl['mean']:.4f}" if infl is not None else "null"
            print(
                f"    K={cap_k} | coll={coll:.4f} | "
                f"sid_hit@10={p10['sid_hit']['mean']:.4f} | "
                f"item_hit@10={p10['item_hit']['mean']:.4f} | "
                f"sid_ndcg@10={p10['sid_ndcg']['mean']:.4f} | "
                f"item_ndcg@10={p10['item_ndcg']['mean']:.4f} | "
                f"ndcg_infl@10={infl_str} | "
                f"inv@10={p10['invalid_prediction_rate']['mean']:.4f}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        raw, sha256, input_source, observed_bytes, size_matches = fetch_clinc150_bytes(
            cache_dir=args.cache_dir,
            input_path=args.input,
            offline=args.offline,
            expected_bytes=E6_EXPECTED_BYTES,
        )

        # Stopping rule 1: Pre-run integrity abort on byte count or SHA-256 mismatch.
        if not size_matches or observed_bytes != E6_EXPECTED_BYTES:
            raise ValueError(
                f"Pre-run integrity abort (Stopping Rule 1): byte count mismatch "
                f"(observed={observed_bytes}, expected={E6_EXPECTED_BYTES})."
            )
        if sha256 != E6_EXPECTED_SHA256:
            raise ValueError(
                f"Pre-run integrity abort (Stopping Rule 1): SHA-256 mismatch "
                f"(observed={sha256}, expected={E6_EXPECTED_SHA256})."
            )

        train_rows, test_rows, sorted_intents = parse_clinc150_train_test_strict(raw)

        t_embed = time.perf_counter()
        catalog_dataset, test_query_ids, test_targets, test_vectors, embed_stats = (
            build_e6_embeddings(
                train_rows,
                test_rows,
                sorted_intents,
                dim=E6_DIM,
                include_bigrams=True,
            )
        )
        embed_runtime_ms = (time.perf_counter() - t_embed) * 1000.0

        provenance = {
            "dataset_name": CLINC150_PAPER,
            "authors_repo": CLINC150_AUTHORS_REPO,
            "license_name": CLINC150_LICENSE,
            "license_url": CLINC150_LICENSE_URL,
            "download_url": CLINC150_URL,
            "master_revision": CLINC150_MASTER_REV,
            "github_blob_sha": CLINC150_BLOB_SHA,
            "uci_citation": CLINC150_UCI_CITATION,
            "expected_bytes": E6_EXPECTED_BYTES,
            "observed_bytes": observed_bytes,
            "size_matches_expected": size_matches,
            "expected_sha256": E6_EXPECTED_SHA256,
            "sha256": sha256,
            "sha256_matches_expected": sha256 == E6_EXPECTED_SHA256,
            "input_source": input_source,
            "embedding_method": (
                "hashed TF-IDF (real text, NOT neural embeddings; blake2b signed hashing, "
                "train-only smooth corpus IDF, L2-normalized, word unigrams + bigrams, dim=64)"
            ),
            "catalog_construction": (
                "150 CLINC150 train intent prototypes (mean of 100 L2-normalized train "
                "utterance vectors per intent, re-normalized to unit L2 norm; supervised by train intent labels)"
            ),
            "leakage_invariant": (
                "val, oos_train, oos_val, oos_test untouched; zero test utterances, "
                "test term frequencies, or test labels accessed during IDF, prototype, "
                "codebook, trie, or majority-bucket construction"
            ),
        }

        progress_cb = None if args.quiet else (lambda msg: print(msg, flush=True))
        result = run_e6_experiment(
            catalog_dataset,
            test_query_ids,
            test_targets,
            test_vectors,
            embed_runtime_ms=embed_runtime_ms,
            embed_stats=embed_stats,
            provenance=provenance,
            progress_cb=progress_cb,
        )

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _print_summary(result)
        print(f"Saved raw results JSON to: {out_path}")
        return 0
    except WallClockCapExceeded as exc:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        timeout_payload = {
            "experiment": "E6",
            "protocol_doc": "experiments/E6_PROTOCOL.md",
            "status": "TIMED_OUT",
            "error": str(exc),
        }
        out_path.write_text(json.dumps(timeout_payload, indent=2) + "\n", encoding="utf-8")
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
