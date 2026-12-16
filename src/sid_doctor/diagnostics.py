"""Core semantic ID diagnostics, health score, and plain-English findings."""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from .tokenizer import TokenizationResult
from .trie import (
    PrefixTrie,
    sample_unconstrained_temperature,
    sample_unconstrained_uniform,
)


@dataclass(frozen=True)
class DiagnosticReport:
    """Complete diagnostic report for a tokenized semantic ID catalog."""

    source: str
    n_items: int
    levels: int
    codebook_size: int
    id_space_size: int
    unique_base_codes: int
    unique_full_codes: int

    # Collision metrics (before suffix)
    collision_count: int
    collision_rate: float
    colliding_item_rate: float
    max_bucket_size: int

    # Codebook utilization metrics
    dead_codes_per_level: list[int]
    dead_code_rate_per_level: list[float]
    codebook_utilization_per_level: list[float]
    mean_codebook_utilization: float

    # Prefix distribution metrics (level 0)
    prefix_imbalance: float
    prefix_entropy: float
    prefix_entropy_max: float
    prefix_entropy_normalized: float

    # Reconstruction error metrics
    initial_mse: float
    reconstruction_error_per_level: list[float]
    final_relative_mse: float

    # Coverage & decoding validity metrics
    catalog_coverage: float
    decoding_samples: int
    decoding_temperature: float
    unconstrained_uniform_invalid_rate: float
    unconstrained_temp_invalid_rate: float
    trie_constrained_invalid_rate: float

    # Health score & human-readable findings
    health_score: float
    health_grade: str
    score_breakdown: dict[str, float]
    findings: list[str]
    runtime_ms: float = 0.0
    metadata: dict[str, Any] | None = None
    balanced: bool = False
    tokenizer: str = "rkmeans"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data.get("metadata") is None:
            data.pop("metadata", None)
        return data


def _grade_for_score(score: float) -> str:
    if score >= 85.0:
        return "A"
    if score >= 70.0:
        return "B"
    if score >= 55.0:
        return "C"
    if score >= 40.0:
        return "D"
    return "F"


def compute_health_score(
    collision_rate: float,
    mean_dead_code_rate: float,
    prefix_imbalance: float,
    final_relative_mse: float,
    unconstrained_uniform_invalid_rate: float,
) -> tuple[float, str, dict[str, float]]:
    """Compute transparent 0-100 heuristic health score and penalty breakdown.

    Starts at 100 and subtracts five bounded penalties:
      - collision_penalty:   up to 30 pts -> min(30, collision_rate * 60)
      - dead_codes_penalty:  up to 25 pts -> min(25, mean_dead_code_rate * 35)
      - imbalance_penalty:   up to 20 pts -> min(20, max(0, prefix_imbalance - 1.5) * 4)
      - recon_mse_penalty:   up to 15 pts -> min(15, final_relative_mse * 20)
      - invalid_id_penalty:  up to 10 pts -> min(10, unconstrained_uniform_invalid_rate * 10)
    """
    collision_penalty = min(30.0, max(0.0, collision_rate) * 60.0)
    dead_codes_penalty = min(25.0, max(0.0, mean_dead_code_rate) * 35.0)
    imbalance_penalty = min(20.0, max(0.0, prefix_imbalance - 1.5) * 4.0)
    recon_mse_penalty = min(15.0, max(0.0, final_relative_mse) * 20.0)
    invalid_id_penalty = min(10.0, max(0.0, unconstrained_uniform_invalid_rate) * 10.0)

    total_penalty = (
        collision_penalty
        + dead_codes_penalty
        + imbalance_penalty
        + recon_mse_penalty
        + invalid_id_penalty
    )
    score = round(max(0.0, min(100.0, 100.0 - total_penalty)), 1)
    breakdown = {
        "collision_penalty": round(collision_penalty, 2),
        "dead_codes_penalty": round(dead_codes_penalty, 2),
        "imbalance_penalty": round(imbalance_penalty, 2),
        "recon_mse_penalty": round(recon_mse_penalty, 2),
        "invalid_id_penalty": round(invalid_id_penalty, 2),
    }
    return score, _grade_for_score(score), breakdown


def _generate_findings(
    n_items: int,
    levels: int,
    codebook_size: int,
    collision_count: int,
    collision_rate: float,
    max_bucket_size: int,
    dead_codes_per_level: list[int],
    dead_code_rate_per_level: list[float],
    prefix_imbalance: float,
    prefix_entropy: float,
    prefix_entropy_max: float,
    initial_mse: float,
    reconstruction_error_per_level: list[float],
    final_relative_mse: float,
    catalog_coverage: float,
    unconstrained_uniform_invalid_rate: float,
    unconstrained_temp_invalid_rate: float,
    trie_constrained_invalid_rate: float,
    temperature: float,
    tokenizer: str = "rkmeans",
) -> list[str]:
    findings: list[str] = []

    # Per-level dead code findings
    for lvl, (dead, rate) in enumerate(
        zip(dead_codes_per_level, dead_code_rate_per_level)
    ):
        if rate >= 0.20:
            findings.append(
                f"Level {lvl} has {rate * 100:.1f}% dead codes "
                f"({dead}/{codebook_size} unused codebook entries)."
            )
        elif dead > 0:
            findings.append(
                f"Level {lvl} has {dead}/{codebook_size} dead codes "
                f"({rate * 100:.1f}% unused)."
            )

    # Collision findings
    if collision_rate >= 0.10:
        findings.append(
            f"High pre-suffix collision rate: {collision_rate * 100:.1f}% "
            f"({collision_count}/{n_items} duplicate base IDs; max bucket size {max_bucket_size})."
        )
    elif collision_count > 0:
        findings.append(
            f"Pre-suffix collision rate is {collision_rate * 100:.1f}% "
            f"({collision_count}/{n_items} duplicate base IDs; max bucket size {max_bucket_size})."
        )
    else:
        findings.append("Zero pre-suffix collisions: every item received a unique base semantic ID.")

    # Prefix imbalance & entropy
    if prefix_imbalance >= 2.0:
        findings.append(
            f"Level-0 prefixes are imbalanced (max/median = {prefix_imbalance:.2f}x; "
            f"entropy {prefix_entropy:.2f}/{prefix_entropy_max:.2f} bits)."
        )
    else:
        findings.append(
            f"Level-0 prefixes are well-balanced (max/median = {prefix_imbalance:.2f}x; "
            f"entropy {prefix_entropy:.2f}/{prefix_entropy_max:.2f} bits)."
        )

    # Reconstruction error
    if initial_mse > 0.0 and reconstruction_error_per_level:
        reduction = (1.0 - final_relative_mse) * 100.0
        findings.append(
            f"Reconstruction MSE dropped {reduction:.1f}% across {levels} levels "
            f"({initial_mse:.4f} -> {reconstruction_error_per_level[-1]:.4f})."
        )

    # Decoding validity
    findings.append(
        f"Unconstrained decoding yields {unconstrained_uniform_invalid_rate * 100:.1f}% invalid IDs "
        f"(uniform) and {unconstrained_temp_invalid_rate * 100:.1f}% invalid IDs "
        f"(temp={temperature:g}); trie-constrained decoding yields "
        f"{trie_constrained_invalid_rate * 100:.1f}% invalid IDs "
        f"(catalog covers {catalog_coverage * 100:.2f}% of ID space)."
    )

    if tokenizer == "pq":
        findings.append(
            "Tokenizer is Product Quantization (pq): codes come from independent contiguous "
            "subspaces rather than coarse-to-fine residual prefixes, so level-0 imbalance/entropy "
            "and per-level MSE reflect subspace 0 / cumulative subspace quantization rather than "
            "a coarse-to-fine hierarchy (diagnostics only; no downstream quality claim)."
        )

    return findings


def diagnose(
    result: TokenizationResult,
    n_samples: int = 500,
    temperature: float = 0.7,
    seed: int = 42,
    runtime_ms: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> DiagnosticReport:
    """Compute full diagnostics for a TokenizationResult."""
    if result.n_items == 0:
        raise ValueError("Cannot diagnose an empty TokenizationResult.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    n_items = result.n_items
    levels = result.levels
    k = result.codebook_size
    id_space_size = k**levels

    # 1. Collisions before suffix
    base_counts = Counter(result.base_codes)
    unique_base_codes = len(base_counts)
    unique_full_codes = len(set(result.full_codes))
    collision_count = n_items - unique_base_codes
    collision_rate = collision_count / n_items
    colliding_items = sum(c for c in base_counts.values() if c > 1)
    colliding_item_rate = colliding_items / n_items
    max_bucket_size = max(base_counts.values())

    # 2. Dead codes & codebook utilization per level
    dead_codes_per_level: list[int] = []
    dead_code_rate_per_level: list[float] = []
    codebook_utilization_per_level: list[float] = []
    level_counters: list[Counter[int]] = []

    for lvl in range(levels):
        counts = Counter(code[lvl] for code in result.base_codes)
        level_counters.append(counts)
        used = len(counts)
        dead = k - used
        dead_codes_per_level.append(dead)
        dead_code_rate_per_level.append(dead / k)
        codebook_utilization_per_level.append(used / k)

    mean_codebook_utilization = sum(codebook_utilization_per_level) / levels
    mean_dead_code_rate = sum(dead_code_rate_per_level) / levels

    # 3. Prefix imbalance & entropy (level 0)
    prefix_counts = level_counters[0]
    active_bucket_sizes = list(prefix_counts.values())
    median_bucket = statistics.median(active_bucket_sizes)
    prefix_imbalance = max(active_bucket_sizes) / median_bucket if median_bucket > 0 else 1.0

    prefix_entropy = 0.0
    for count in active_bucket_sizes:
        p = count / n_items
        if p > 0.0:
            prefix_entropy -= p * math.log2(p)
    prefix_entropy_max = math.log2(k) if k > 1 else 0.0
    prefix_entropy_normalized = (
        prefix_entropy / prefix_entropy_max if prefix_entropy_max > 0.0 else 0.0
    )

    # 4. Reconstruction error
    recon_per_level = list(result.level_mse)
    final_relative_mse = (
        recon_per_level[-1] / result.initial_mse
        if result.initial_mse > 0.0 and recon_per_level
        else 0.0
    )

    # 5. Catalog coverage
    catalog_coverage = unique_base_codes / id_space_size

    # 6. Decoding validity: unconstrained (uniform & temperature) vs trie-constrained
    trie = PrefixTrie(result.base_codes)
    rng = random.Random(seed)

    # Empirical log-frequency logits per level (smoothed so unused codes have low mass).
    level_logits: list[list[float]] = []
    for counts in level_counters:
        level_logits.append([math.log(counts.get(tok, 0) + 0.1) for tok in range(k)])

    uniform_invalid = 0
    for _ in range(n_samples):
        seq = sample_unconstrained_uniform(levels, k, rng)
        if not trie.contains(seq):
            uniform_invalid += 1

    temp_invalid = 0
    for _ in range(n_samples):
        seq = sample_unconstrained_temperature(level_logits, temperature, rng)
        if not trie.contains(seq):
            temp_invalid += 1

    constrained_invalid = 0
    for _ in range(n_samples):
        seq = trie.sample_constrained(rng, temperature=temperature, level_logits=level_logits)
        if not trie.contains(seq):
            constrained_invalid += 1

    unconstrained_uniform_invalid_rate = uniform_invalid / n_samples
    unconstrained_temp_invalid_rate = temp_invalid / n_samples
    trie_constrained_invalid_rate = constrained_invalid / n_samples

    # 7. Health score & plain-English findings
    health_score, health_grade, score_breakdown = compute_health_score(
        collision_rate=collision_rate,
        mean_dead_code_rate=mean_dead_code_rate,
        prefix_imbalance=prefix_imbalance,
        final_relative_mse=final_relative_mse,
        unconstrained_uniform_invalid_rate=unconstrained_uniform_invalid_rate,
    )

    findings = _generate_findings(
        n_items=n_items,
        levels=levels,
        codebook_size=k,
        collision_count=collision_count,
        collision_rate=collision_rate,
        max_bucket_size=max_bucket_size,
        dead_codes_per_level=dead_codes_per_level,
        dead_code_rate_per_level=dead_code_rate_per_level,
        prefix_imbalance=prefix_imbalance,
        prefix_entropy=prefix_entropy,
        prefix_entropy_max=prefix_entropy_max,
        initial_mse=result.initial_mse,
        reconstruction_error_per_level=recon_per_level,
        final_relative_mse=final_relative_mse,
        catalog_coverage=catalog_coverage,
        unconstrained_uniform_invalid_rate=unconstrained_uniform_invalid_rate,
        unconstrained_temp_invalid_rate=unconstrained_temp_invalid_rate,
        trie_constrained_invalid_rate=trie_constrained_invalid_rate,
        temperature=temperature,
        tokenizer=result.tokenizer,
    )

    return DiagnosticReport(
        source=result.source,
        n_items=n_items,
        levels=levels,
        codebook_size=k,
        id_space_size=id_space_size,
        unique_base_codes=unique_base_codes,
        unique_full_codes=unique_full_codes,
        collision_count=collision_count,
        collision_rate=collision_rate,
        colliding_item_rate=colliding_item_rate,
        max_bucket_size=max_bucket_size,
        dead_codes_per_level=dead_codes_per_level,
        dead_code_rate_per_level=dead_code_rate_per_level,
        codebook_utilization_per_level=codebook_utilization_per_level,
        mean_codebook_utilization=mean_codebook_utilization,
        prefix_imbalance=prefix_imbalance,
        prefix_entropy=prefix_entropy,
        prefix_entropy_max=prefix_entropy_max,
        prefix_entropy_normalized=prefix_entropy_normalized,
        initial_mse=result.initial_mse,
        reconstruction_error_per_level=recon_per_level,
        final_relative_mse=final_relative_mse,
        catalog_coverage=catalog_coverage,
        decoding_samples=n_samples,
        decoding_temperature=temperature,
        unconstrained_uniform_invalid_rate=unconstrained_uniform_invalid_rate,
        unconstrained_temp_invalid_rate=unconstrained_temp_invalid_rate,
        trie_constrained_invalid_rate=trie_constrained_invalid_rate,
        health_score=health_score,
        health_grade=health_grade,
        score_breakdown=score_breakdown,
        findings=findings,
        runtime_ms=round(runtime_ms, 2),
        metadata=metadata,
        balanced=result.balanced,
        tokenizer=result.tokenizer,
    )
