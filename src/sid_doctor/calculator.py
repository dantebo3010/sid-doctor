"""Uniform-random codebook size planning calculator for Semantic IDs.

This module implements the exact balls-into-bins (uniform-random occupancy)
model for an ``L``-level Semantic ID space with codebook size ``K`` per level
(total capacity ``M = K ** L``) and ``N`` catalog items.

Definitions
-----------
Under the uniform-random occupancy model, each of the ``N`` items is assigned
independently and uniformly at random to one of ``M = K ** L`` base codes:

- **Expected occupied codes** ``E[U]``:
  ``M * (1 - (1 - 1 / M) ** N)``.
- **Expected colliding items**:
  Items *beyond the first* in each occupied code, i.e. ``N - E[U]``. This
  matches ``sid-doctor``'s pre-suffix collision count (the number of items
  requiring a non-zero disambiguation suffix).
- **Expected collision rate**:
  ``(N - E[U]) / N``.
- **Probability a given item shares its code**:
  ``1 - (1 - 1 / M) ** (N - 1)``, the probability that at least one of the
  other ``N - 1`` items lands in the same base code.
- **Expected catalog coverage**:
  ``E[U] / M``, and **expected unconstrained uniform invalid-ID rate**
  ``1 - E[U] / M``.

Honesty Caveat
--------------
This is a **uniform-random reference baseline**, *not* a bound or a prediction
for real semantic tokenizers (RK-Means, RQ-VAE). Real collisions can be
**higher or lower** than uniform random: a balanced/constrained tokenizer can
collide *less* when capacity permits, while clustered unconstrained embeddings
often collide *more* (e.g., on this repo's CLINC150 ``val`` run at
``N=3,000, L=3, K=24``, actual RK-Means pre-suffix collisions are 17.53% vs.
10.10% uniform reference). Run ``sid-doctor check --input <embeddings>`` on
real embeddings to measure actual collisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_MIN_K = 2
DEFAULT_MAX_K = 1_000_000

MODEL_ASSUMPTION = (
    "uniform-random occupancy (balls-into-bins reference baseline; "
    "not a bound or prediction)"
)

HONESTY_CAVEAT = (
    "Uniform-random reference baseline only (not a bound or prediction) — "
    "real tokenizers can collide less (when balanced/constrained and "
    "capacity permits) or more (clustered unconstrained embeddings, e.g. "
    "CLINC150 val at N=3,000, L=3, K=24: 17.53% actual RK-Means vs. "
    "10.10% uniform reference). Run `sid-doctor check --input <embeddings>` "
    "on real embeddings to measure actual collisions."
)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value!r}")
    return value


def _validate_rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in (0, 1), got {value!r}")
    rate = float(value)
    if not math.isfinite(rate) or not (0.0 < rate < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return rate


def _expected_colliding_small_load(n_items: int, capacity: int) -> float:
    """Compute N - E[U] accurately when N / M <= 1e-3 via alternating binomial series.

    Uses the exact identity:
        N - E[U] = M * ((1 - 1/M)^N - (1 - N/M))
                 = sum_{j=2}^{N} (-1)^j * C(N, j) / M^(j - 1)

    For N / M <= 1e-3 the terms decay by at least 10^-3 per step, so truncating
    once |term| <= 1e-18 * |total| yields full float64 accuracy without
    catastrophic cancellation.
    """
    # j = 2 term: N * (N - 1) / (2 * M)
    # Compute safely even if M > float max (~1.8e308) using int/int division.
    term = (n_items * (n_items - 1)) / (2 * capacity)
    total = term
    if term == 0.0:
        return 0.0

    max_j = min(n_items, 20)
    for j in range(3, max_j + 1):
        # Ratio from j-1 to j: -(N - (j - 1)) / (j * M)
        term = -term * ((n_items - j + 1) / (j * capacity))
        total += term
        if abs(term) <= abs(total) * 1e-18:
            break
    return max(0.0, total)


def _log1p_neg_inv(capacity: int) -> float:
    """Compute ln(1 - 1 / capacity) stably for capacity >= 2."""
    inv = 1 / capacity
    if inv == 0.0:
        return 0.0
    if inv < 1e-8:
        # Avoid any rounding loss when 1/M is tiny: ln(1 - u) = -u - u^2/2 - ...
        return -inv * (1.0 + 0.5 * inv)
    return math.log1p(-inv)


@dataclass(frozen=True)
class CodebookEstimate:
    """Uniform-random occupancy metrics for a single ``(n_items, levels, K)`` configuration."""

    n_items: int
    levels: int
    codebook_size: int
    capacity: int
    items_per_code: float
    expected_occupied: float
    expected_colliding_items: float
    expected_collision_rate: float
    prob_item_shares_code: float
    expected_coverage: float
    expected_unconstrained_invalid_rate: float
    base_bits: float
    min_item_bits: float
    headroom_bits: float

    def to_dict(self) -> dict[str, object]:
        return {
            "n_items": self.n_items,
            "levels": self.levels,
            "codebook_size": self.codebook_size,
            "capacity": self.capacity,
            "items_per_code": self.items_per_code,
            "expected_occupied": self.expected_occupied,
            "expected_colliding_items": self.expected_colliding_items,
            "expected_collision_rate": self.expected_collision_rate,
            "prob_item_shares_code": self.prob_item_shares_code,
            "expected_coverage": self.expected_coverage,
            "expected_unconstrained_invalid_rate": self.expected_unconstrained_invalid_rate,
            "base_bits": self.base_bits,
            "min_item_bits": self.min_item_bits,
            "headroom_bits": self.headroom_bits,
        }


@dataclass(frozen=True)
class PlanResult:
    """Complete codebook size plan with recommendation, comparison table, and caveat."""

    n_items: int
    levels: int
    target_collision_rate: float
    requested_codebook_size: int | None
    recommended_codebook_size: int | None
    recommended_estimate: CodebookEstimate | None
    requested_estimate: CodebookEstimate | None
    comparison: list[CodebookEstimate]
    min_k: int
    max_k: int
    model_assumption: str = MODEL_ASSUMPTION
    caveat: str = HONESTY_CAVEAT

    def to_dict(self) -> dict[str, object]:
        return {
            "model_assumption": self.model_assumption,
            "caveat": self.caveat,
            "n_items": self.n_items,
            "levels": self.levels,
            "target_collision_rate": self.target_collision_rate,
            "search_bounds": {"min_k": self.min_k, "max_k": self.max_k},
            "requested_codebook_size": self.requested_codebook_size,
            "recommended_codebook_size": self.recommended_codebook_size,
            "recommended": (
                self.recommended_estimate.to_dict()
                if self.recommended_estimate is not None
                else None
            ),
            "requested": (
                self.requested_estimate.to_dict()
                if self.requested_estimate is not None
                else None
            ),
            "comparison": [est.to_dict() for est in self.comparison],
        }


def estimate_codebook(
    n_items: int,
    levels: int = 3,
    codebook_size: int = 16,
) -> CodebookEstimate:
    """Compute exact, numerically stable uniform-random occupancy metrics.

    Parameters
    ----------
    n_items:
        Catalog size ``N >= 1``.
    levels:
        Number of hierarchical SID levels ``L >= 1``.
    codebook_size:
        Codebook size ``K >= 1`` per level (total capacity ``M = K ** L``).

    Returns
    -------
    CodebookEstimate
        Exact expectations under the uniform-random occupancy model.
        ``expected_colliding_items`` is defined as items beyond the first in
        each occupied code, i.e. ``N - E[occupied]``.
    """
    n = _validate_positive_int("n_items", n_items)
    lvl = _validate_positive_int("levels", levels)
    k = _validate_positive_int("codebook_size", codebook_size)

    capacity = k**lvl
    items_per_code = n / capacity
    base_bits = lvl * math.log2(k)
    min_item_bits = math.log2(n)
    headroom_bits = base_bits - min_item_bits

    if capacity == 1:
        expected_occupied = 1.0
        expected_colliding = float(n - 1)
        expected_collision_rate = (n - 1) / n
        prob_shares = 1.0 if n > 1 else 0.0
        expected_coverage = 1.0
        expected_invalid = 0.0
    elif n == 1:
        expected_occupied = 1.0
        expected_colliding = 0.0
        expected_collision_rate = 0.0
        prob_shares = 0.0
        expected_coverage = 1 / capacity
        expected_invalid = 1.0 - expected_coverage
    else:
        log_q = _log1p_neg_inv(capacity)
        # x = N * ln(1 - 1/M) <= 0
        x = n * log_q if log_q != 0.0 else -items_per_code
        expected_coverage = -math.expm1(x)
        expected_invalid = math.exp(x)

        if items_per_code <= 1e-3:
            expected_colliding = _expected_colliding_small_load(n, capacity)
            expected_occupied = max(0.0, n - expected_colliding)
        else:
            expected_occupied = min(float(n), float(capacity) * expected_coverage)
            expected_colliding = max(0.0, n - expected_occupied)

        expected_collision_rate = expected_colliding / n

        x_share = (n - 1) * log_q if log_q != 0.0 else -((n - 1) / capacity)
        prob_shares = -math.expm1(x_share)

    return CodebookEstimate(
        n_items=n,
        levels=lvl,
        codebook_size=k,
        capacity=capacity,
        items_per_code=items_per_code,
        expected_occupied=expected_occupied,
        expected_colliding_items=expected_colliding,
        expected_collision_rate=expected_collision_rate,
        prob_item_shares_code=prob_shares,
        expected_coverage=expected_coverage,
        expected_unconstrained_invalid_rate=expected_invalid,
        base_bits=base_bits,
        min_item_bits=min_item_bits,
        headroom_bits=headroom_bits,
    )


def recommend_codebook_size(
    n_items: int,
    levels: int = 3,
    max_collision_rate: float = 0.05,
    *,
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
) -> int | None:
    """Return the smallest ``K`` in ``[min_k, max_k]`` meeting ``max_collision_rate``.

    Uses binary search, exploiting strict monotonicity of the uniform-random
    expected collision rate in ``K``. Returns ``None`` if even ``max_k`` has
    expected collision rate strictly greater than ``max_collision_rate``.
    """
    n = _validate_positive_int("n_items", n_items)
    lvl = _validate_positive_int("levels", levels)
    target = _validate_rate("max_collision_rate", max_collision_rate)
    lo = _validate_positive_int("min_k", min_k)
    hi = _validate_positive_int("max_k", max_k)
    if hi < lo:
        raise ValueError(f"max_k ({hi}) must be >= min_k ({lo})")

    if estimate_codebook(n, lvl, hi).expected_collision_rate > target:
        return None
    if estimate_codebook(n, lvl, lo).expected_collision_rate <= target:
        return lo

    while lo < hi:
        mid = (lo + hi) // 2
        if estimate_codebook(n, lvl, mid).expected_collision_rate <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _candidate_ks(
    anchor: int,
    *,
    recommended: int | None,
    requested: int | None,
    min_k: int,
    max_k: int,
) -> list[int]:
    """Build a compact, sorted list of candidate K values around the anchor."""
    raw: set[int] = set()
    for mult in (0.5, 0.75, 1.0, 1.5, 2.0):
        cand = max(min_k, min(max_k, int(round(anchor * mult))))
        raw.add(cand)

    p2_hi = _next_power_of_two(anchor)
    p2_lo = max(min_k, p2_hi // 2)
    for cand in (p2_lo, p2_hi):
        if min_k <= cand <= max_k:
            raw.add(cand)

    if recommended is not None:
        raw.add(recommended)
    if requested is not None:
        raw.add(requested)

    ordered = sorted(raw)
    # Keep table concise (at most 7 rows) while always preserving recommended & requested.
    if len(ordered) > 7:
        pinned = {k for k in (recommended, requested) if k is not None}
        others = [k for k in ordered if k not in pinned]
        # Pick evenly spaced indices from others
        keep_n = 7 - len(pinned)
        if keep_n <= 0:
            ordered = sorted(pinned)
        else:
            step = (len(others) - 1) / max(1, keep_n - 1) if keep_n > 1 else 1.0
            picked = {others[int(round(i * step))] for i in range(keep_n)}
            ordered = sorted(pinned | picked)
    return ordered


def plan_codebook(
    n_items: int,
    levels: int = 3,
    *,
    codebook_size: int | None = None,
    target_collision_rate: float = 0.05,
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
) -> PlanResult:
    """Plan codebook size ``K`` under the uniform-random occupancy baseline.

    Computes the smallest ``K`` meeting ``target_collision_rate`` under the
    uniform-random reference model, optionally evaluates a user-specified
    ``codebook_size``, and builds a concise comparison table across nearby
    candidate ``K`` values.
    """
    n = _validate_positive_int("n_items", n_items)
    lvl = _validate_positive_int("levels", levels)
    target = _validate_rate("target_collision_rate", target_collision_rate)
    lo = _validate_positive_int("min_k", min_k)
    hi = _validate_positive_int("max_k", max_k)
    if hi < lo:
        raise ValueError(f"max_k ({hi}) must be >= min_k ({lo})")

    requested_est: CodebookEstimate | None = None
    if codebook_size is not None:
        req_k = _validate_positive_int("codebook_size", codebook_size)
        requested_est = estimate_codebook(n, lvl, req_k)
    else:
        req_k = None

    rec_k = recommend_codebook_size(
        n,
        lvl,
        target,
        min_k=lo,
        max_k=hi,
    )
    rec_est = estimate_codebook(n, lvl, rec_k) if rec_k is not None else None

    anchor = rec_k if rec_k is not None else (req_k if req_k is not None else hi)
    candidates = _candidate_ks(
        anchor,
        recommended=rec_k,
        requested=req_k,
        min_k=lo,
        max_k=hi,
    )
    comparison = [estimate_codebook(n, lvl, k) for k in candidates]

    return PlanResult(
        n_items=n,
        levels=lvl,
        target_collision_rate=target,
        requested_codebook_size=req_k,
        recommended_codebook_size=rec_k,
        recommended_estimate=rec_est,
        requested_estimate=requested_est,
        comparison=comparison,
        min_k=lo,
        max_k=hi,
    )
