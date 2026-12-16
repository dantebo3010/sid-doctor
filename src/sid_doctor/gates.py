"""Opt-in CI quality gates for sid-doctor diagnostics, audits, comparisons, and evaluations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Sequence

GATE_FAILURE_EXIT_CODE = 3

GATES_HONESTY_CAVEAT = (
    "Quality-gate thresholds are user-chosen policy, not universal standards. "
    "The 0-100 health_score is a heuristic summary, ARI is label-permutation "
    "invariant on common items only, stable assignments do not guarantee "
    "downstream retrieval quality (Recall/NDCG/MRR), churn does not by "
    "itself prove a worse tokenizer, and evaluation metrics describe only "
    "the supplied catalog and prediction files."
)


@dataclass(frozen=True)
class GateSpec:
    """One user-supplied threshold gate to evaluate against a report metric."""

    flag: str
    metric: str
    operator: str  # "<=" for max gates, ">=" for min gates
    threshold: float
    unit: str  # "rate", "score", or "ari"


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


def validate_ari_threshold(value: float | None, flag: str) -> float | None:
    """Validate an optional ARI threshold is finite and in [-1, 1]."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{flag} must be a finite number in [-1, 1], got {value!r}."
        )
    fval = float(value)
    if not math.isfinite(fval) or fval < -1.0 or fval > 1.0:
        raise ValueError(
            f"{flag} must be a finite number in [-1, 1], got {value!r}."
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


def build_compare_gates(
    *,
    min_prefix1_ari: float | None = None,
    min_full_code_ari: float | None = None,
) -> list[GateSpec]:
    """Validate and construct churn gate specs for `sid-doctor compare`."""
    specs: list[GateSpec] = []
    min_p1 = validate_ari_threshold(min_prefix1_ari, "--min-prefix1-ari")
    if min_p1 is not None:
        specs.append(
            GateSpec(
                flag="--min-prefix1-ari",
                metric="prefix1_ari",
                operator=">=",
                threshold=min_p1,
                unit="ari",
            )
        )
    min_full = validate_ari_threshold(min_full_code_ari, "--min-full-code-ari")
    if min_full is not None:
        specs.append(
            GateSpec(
                flag="--min-full-code-ari",
                metric="full_code_ari",
                operator=">=",
                threshold=min_full,
                unit="ari",
            )
        )
    return specs


def build_evaluate_gates(
    *,
    ks: Sequence[int] | None = None,
    gate_k: int | None = None,
    min_item_hit: float | None = None,
    min_item_ndcg: float | None = None,
    max_invalid_prediction_rate: float | None = None,
) -> list[GateSpec]:
    """Validate and construct quality gate specs for `sid-doctor evaluate`.

    Gates apply at a single cutoff K: ``gate_k`` when supplied, otherwise
    ``max(ks)``. Metric names include the cutoff (e.g. ``item_hit@10``) so
    gate results are unambiguous in JSON, terminal, and Markdown outputs.
    """
    min_hit = validate_rate_threshold(min_item_hit, "--min-item-hit")
    min_ndcg = validate_rate_threshold(min_item_ndcg, "--min-item-ndcg")
    max_inv = validate_rate_threshold(
        max_invalid_prediction_rate, "--max-invalid-prediction-rate"
    )

    has_threshold = any(v is not None for v in (min_hit, min_ndcg, max_inv))
    if not has_threshold:
        if gate_k is not None:
            raise ValueError(
                "--gate-k requires at least one evaluate gate threshold "
                "(--min-item-hit, --min-item-ndcg, or --max-invalid-prediction-rate)."
            )
        return []

    if gate_k is not None:
        if isinstance(gate_k, bool) or not isinstance(gate_k, int) or gate_k < 1:
            raise ValueError(
                f"--gate-k must be an integer >= 1, got {gate_k!r}."
            )

    if ks is not None:
        if not ks:
            raise ValueError("ks must be a non-empty sequence of positive integers.")
        valid_ks: list[int] = []
        for k in ks:
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError(f"Cutoff K must be an integer >= 1, got {k!r}.")
            valid_ks.append(k)
        if gate_k is not None:
            if gate_k not in valid_ks:
                ks_str = ", ".join(str(k) for k in sorted(set(valid_ks)))
                raise ValueError(
                    f"--gate-k={gate_k} must be one of the requested --k cutoffs ({ks_str})."
                )
            target_k = gate_k
        else:
            target_k = max(valid_ks)
    else:
        if gate_k is None:
            raise ValueError(
                "Either ks or gate_k must be provided when evaluate gate thresholds are set."
            )
        target_k = gate_k

    specs: list[GateSpec] = []
    if min_hit is not None:
        specs.append(
            GateSpec(
                flag="--min-item-hit",
                metric=f"item_hit@{target_k}",
                operator=">=",
                threshold=min_hit,
                unit="rate",
            )
        )
    if min_ndcg is not None:
        specs.append(
            GateSpec(
                flag="--min-item-ndcg",
                metric=f"item_ndcg@{target_k}",
                operator=">=",
                threshold=min_ndcg,
                unit="rate",
            )
        )
    if max_inv is not None:
        specs.append(
            GateSpec(
                flag="--max-invalid-prediction-rate",
                metric=f"invalid_prediction_rate@{target_k}",
                operator="<=",
                threshold=max_inv,
                unit="rate",
            )
        )
    return specs


def _read_metric(report: Any, metric: str) -> float:
    """Resolve a scalar metric from a mapping, report attribute, CompareReport, or EvaluationReport."""
    if isinstance(report, Mapping):
        if metric not in report:
            raise ValueError(f"Metric {metric!r} is missing from report metrics.")
        raw = report[metric]
    elif hasattr(report, metric):
        raw = getattr(report, metric)
    elif metric == "prefix1_ari" and hasattr(report, "prefix_ari"):
        matches = [
            entry.ari
            for entry in report.prefix_ari
            if getattr(entry, "prefix_len", None) == 1
        ]
        if len(matches) != 1:
            raise ValueError(
                "CompareReport must contain exactly one prefix_len=1 entry in prefix_ari "
                f"to evaluate {metric!r}, found {len(matches)}."
            )
        raw = matches[0]
    elif hasattr(report, "per_k") and "@" in metric:
        base_metric, k_str = metric.rsplit("@", 1)
        if (
            base_metric not in {"item_hit", "item_ndcg", "invalid_prediction_rate"}
            or not (k_str.isascii() and k_str.isdigit())
        ):
            raise ValueError(
                f"Metric {metric!r} is not available on {type(report).__name__}."
            )
        target_k = int(k_str)
        matches = [
            entry
            for entry in report.per_k
            if getattr(entry, "k", None) == target_k
        ]
        if len(matches) != 1:
            raise ValueError(
                f"EvaluationReport must contain exactly one k={target_k} entry in per_k "
                f"to evaluate {metric!r}, found {len(matches)}."
            )
        raw = getattr(matches[0], base_metric)
    else:
        raise ValueError(
            f"Metric {metric!r} is not available on {type(report).__name__}."
        )

    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"Metric {metric!r} has non-numeric or undefined value: {raw!r}."
        )
    actual = float(raw)
    if not math.isfinite(actual):
        raise ValueError(
            f"Metric {metric!r} has non-finite value: {raw!r}."
        )
    return actual


def evaluate_gates(report: Any, specs: Sequence[GateSpec]) -> GateEvaluation:
    """Evaluate all supplied gates against report metrics (inclusive-pass boundary).

    Accepts a report object (AuditReport, DiagnosticReport, CompareReport, namespace)
    or a metric mapping.
    A max gate (`<=`) fails only when actual > threshold.
    A min gate (`>=`) fails only when actual < threshold.
    Every supplied gate is evaluated so all failures are reported.
    """
    results: list[GateResult] = []
    for spec in specs:
        actual = _read_metric(report, spec.metric)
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
