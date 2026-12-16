"""Opt-in CI quality gates for sid-doctor diagnostics and audits."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

GATE_FAILURE_EXIT_CODE = 3

GATES_HONESTY_CAVEAT = (
    "Quality-gate thresholds are user-chosen policy, not universal standards. "
    "The 0-100 health_score is a heuristic summary, and passing gates "
    "guarantees nothing about downstream retrieval quality (Recall/NDCG/MRR)."
)


@dataclass(frozen=True)
class GateSpec:
    """One user-supplied threshold gate to evaluate against a report metric."""

    flag: str
    metric: str
    operator: str  # "<=" for max gates, ">=" for min gates
    threshold: float
    unit: str  # "rate" or "score"


@dataclass(frozen=True)
class GateResult:
    """Evaluation outcome for a single quality gate."""

    metric: str
    flag: str
    operator: str
    threshold: float
    actual: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateEvaluation:
    """Aggregate evaluation outcome across all user-supplied quality gates."""

    passed: bool
    failed_count: int
    total_count: int
    results: list[GateResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failed_count": self.failed_count,
            "total_count": self.total_count,
            "results": [r.to_dict() for r in self.results],
        }


def validate_rate_threshold(value: float | None, flag: str) -> float | None:
    """Validate an optional rate threshold is finite and in [0, 1]."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{flag} must be a finite number in [0, 1], got {value!r}."
        )
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(
            f"{flag} must be a finite number in [0, 1], got {value!r}."
        )
    return 0.0 if fval == 0.0 else fval


def validate_health_score_threshold(
    value: float | None,
    flag: str = "--min-health-score",
) -> float | None:
    """Validate an optional health score threshold is finite and in [0, 100]."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{flag} must be a finite number in [0, 100], got {value!r}."
        )
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 100.0:
        raise ValueError(
            f"{flag} must be a finite number in [0, 100], got {value!r}."
        )
    return 0.0 if fval == 0.0 else fval


def build_audit_gates(
    *,
    max_collision_rate: float | None = None,
    min_codebook_utilization: float | None = None,
    max_uniform_invalid_rate: float | None = None,
) -> list[GateSpec]:
    """Validate and construct quality gate specs for `sid-doctor audit`."""
    specs: list[GateSpec] = []
    max_coll = validate_rate_threshold(max_collision_rate, "--max-collision-rate")
    if max_coll is not None:
        specs.append(
            GateSpec(
                flag="--max-collision-rate",
                metric="collision_rate",
                operator="<=",
                threshold=max_coll,
                unit="rate",
            )
        )
    min_util = validate_rate_threshold(
        min_codebook_utilization, "--min-codebook-utilization"
    )
    if min_util is not None:
        specs.append(
            GateSpec(
                flag="--min-codebook-utilization",
                metric="mean_codebook_utilization",
                operator=">=",
                threshold=min_util,
                unit="rate",
            )
        )
    max_inv = validate_rate_threshold(
        max_uniform_invalid_rate, "--max-uniform-invalid-rate"
    )
    if max_inv is not None:
        specs.append(
            GateSpec(
                flag="--max-uniform-invalid-rate",
                metric="exact_uniform_unconstrained_invalid_rate",
                operator="<=",
                threshold=max_inv,
                unit="rate",
            )
        )
    return specs


def build_diagnostic_gates(
    *,
    max_collision_rate: float | None = None,
    min_health_score: float | None = None,
    min_codebook_utilization: float | None = None,
) -> list[GateSpec]:
    """Validate and construct quality gate specs for embedding diagnostics."""
    specs: list[GateSpec] = []
    max_coll = validate_rate_threshold(max_collision_rate, "--max-collision-rate")
    if max_coll is not None:
        specs.append(
            GateSpec(
                flag="--max-collision-rate",
                metric="collision_rate",
                operator="<=",
                threshold=max_coll,
                unit="rate",
            )
        )
    min_score = validate_health_score_threshold(
        min_health_score, "--min-health-score"
    )
    if min_score is not None:
        specs.append(
            GateSpec(
                flag="--min-health-score",
                metric="health_score",
                operator=">=",
                threshold=min_score,
                unit="score",
            )
        )
    min_util = validate_rate_threshold(
        min_codebook_utilization, "--min-codebook-utilization"
    )
    if min_util is not None:
        specs.append(
            GateSpec(
                flag="--min-codebook-utilization",
                metric="mean_codebook_utilization",
                operator=">=",
                threshold=min_util,
                unit="rate",
            )
        )
    return specs


def evaluate_gates(report: Any, specs: Sequence[GateSpec]) -> GateEvaluation:
    """Evaluate all supplied gates against report metrics (inclusive-pass boundary).

    A max gate (`<=`) fails only when actual > threshold.
    A min gate (`>=`) fails only when actual < threshold.
    Every supplied gate is evaluated so all failures are reported.
    """
    results: list[GateResult] = []
    for spec in specs:
        actual = float(getattr(report, spec.metric))
        if spec.operator == "<=":
            passed = not (actual > spec.threshold)
        elif spec.operator == ">=":
            passed = not (actual < spec.threshold)
        else:
            raise ValueError(f"Unsupported gate operator: {spec.operator!r}")
        results.append(
            GateResult(
                metric=spec.metric,
                flag=spec.flag,
                operator=spec.operator,
                threshold=spec.threshold,
                actual=actual,
                passed=passed,
            )
        )

    failed_count = sum(1 for r in results if not r.passed)
    return GateEvaluation(
        passed=(failed_count == 0),
        failed_count=failed_count,
        total_count=len(results),
        results=results,
    )
