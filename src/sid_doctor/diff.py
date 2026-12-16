"""Diff two saved --json DiagnosticReport files with strict validation."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCALAR_METRICS: tuple[str, ...] = (
    "n_items",
    "levels",
    "codebook_size",
    "id_space_size",
    "unique_base_codes",
    "collision_count",
    "collision_rate",
    "colliding_item_rate",
    "max_bucket_size",
    "mean_codebook_utilization",
    "prefix_imbalance",
    "prefix_entropy_normalized",
    "initial_mse",
    "final_relative_mse",
    "catalog_coverage",
    "unconstrained_uniform_invalid_rate",
    "unconstrained_temp_invalid_rate",
    "trie_constrained_invalid_rate",
    "health_score",
)

INT_SCALAR_METRICS: frozenset[str] = frozenset(
    {
        "n_items",
        "levels",
        "codebook_size",
        "id_space_size",
        "unique_base_codes",
        "collision_count",
        "max_bucket_size",
    }
)

PER_LEVEL_METRICS: tuple[str, ...] = (
    "dead_codes_per_level",
    "codebook_utilization_per_level",
    "reconstruction_error_per_level",
)

DIFF_HONESTY_CAVEAT = (
    "This diff reports exact numeric deltas (after - before) only; it does not "
    "issue a better/worse verdict and makes no downstream retrieval quality "
    "(Recall/NDCG/MRR) claim. health_score is the existing sid-doctor heuristic "
    "summary only."
)

SAMPLING_NOTE = (
    "Sampled invalid-ID rates (unconstrained_uniform_invalid_rate, "
    "unconstrained_temp_invalid_rate, trie_constrained_invalid_rate) depend on "
    "decoding_samples, decoding_temperature, and RNG seed."
)


@dataclass(frozen=True)
class LoadedDiagnosticReport:
    """Validated DiagnosticReport loaded from a --json file."""

    path: str
    source: str
    n_items: int
    levels: int
    codebook_size: int
    id_space_size: int
    unique_base_codes: int
    unique_full_codes: int
    collision_count: int
    collision_rate: float
    colliding_item_rate: float
    max_bucket_size: int
    dead_codes_per_level: list[int]
    dead_code_rate_per_level: list[float]
    codebook_utilization_per_level: list[float]
    mean_codebook_utilization: float
    prefix_imbalance: float
    prefix_entropy: float
    prefix_entropy_max: float
    prefix_entropy_normalized: float
    initial_mse: float
    reconstruction_error_per_level: list[float]
    final_relative_mse: float
    catalog_coverage: float
    decoding_samples: int
    decoding_temperature: float
    unconstrained_uniform_invalid_rate: float
    unconstrained_temp_invalid_rate: float
    trie_constrained_invalid_rate: float
    health_score: float
    health_grade: str
    score_breakdown: dict[str, float]
    findings: list[str]
    runtime_ms: float | None = None
    metadata: dict[str, Any] | None = None
    balanced: bool | None = None
    tokenizer: str | None = None


@dataclass(frozen=True)
class ReportMetadataSummary:
    """Compact configuration summary for one side of a DiagnosticReport diff."""

    path: str
    source: str
    n_items: int
    levels: int
    codebook_size: int
    balanced: bool | None
    decoding_samples: int
    decoding_temperature: float
    health_grade: str
    runtime_ms: float | None
    tokenizer: str | None = None


@dataclass(frozen=True)
class ScalarDelta:
    """Exact after - before delta for a single scalar metric or penalty."""

    metric: str
    before: int | float
    after: int | float
    delta: int | float


@dataclass(frozen=True)
class PerLevelDiff:
    """Elementwise diff for a per-level metric list (when lengths match)."""

    metric: str
    comparable: bool
    before: list[int] | list[float]
    after: list[int] | list[float]
    deltas: list[int] | list[float] | None
    reason: str | None = None


@dataclass(frozen=True)
class ScoreBreakdownDiff:
    """Key-aligned diff of heuristic score_breakdown penalties."""

    deltas: list[ScalarDelta]
    only_in_before: list[str]
    only_in_after: list[str]


@dataclass(frozen=True)
class DiffReport:
    """Complete diff between two saved --json DiagnosticReport files."""

    before: ReportMetadataSummary
    after: ReportMetadataSummary
    warnings: list[str]
    scalar_deltas: list[ScalarDelta]
    per_level_diffs: list[PerLevelDiff]
    score_breakdown_diff: ScoreBreakdownDiff
    honesty_caveat: str
    sampling_note: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_present(data: dict[str, Any], field: str, label: str) -> Any:
    if field not in data:
        raise ValueError(
            f"Invalid report '{label}': missing required field '{field}'."
        )
    return data[field]


def _validate_int(val: Any, field: str, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be an integer "
            f"(not boolean), got {type(val).__name__}."
        )
    return val


def _validate_number(val: Any, field: str, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a finite number "
            f"(not boolean), got {type(val).__name__}."
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a finite number, "
            f"got {val!r}."
        )
    return fval


def _validate_str(val: Any, field: str, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a string, "
            f"got {type(val).__name__}."
        )
    return val


def _validate_int_list(val: Any, field: str, label: str) -> list[int]:
    if not isinstance(val, list):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a list of integers, "
            f"got {type(val).__name__}."
        )
    return [_validate_int(item, f"{field}[{idx}]", label) for idx, item in enumerate(val)]


def _validate_number_list(val: Any, field: str, label: str) -> list[float]:
    if not isinstance(val, list):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a list of finite numbers, "
            f"got {type(val).__name__}."
        )
    return [
        _validate_number(item, f"{field}[{idx}]", label) for idx, item in enumerate(val)
    ]


def _validate_str_list(val: Any, field: str, label: str) -> list[str]:
    if not isinstance(val, list):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a list of strings, "
            f"got {type(val).__name__}."
        )
    return [_validate_str(item, f"{field}[{idx}]", label) for idx, item in enumerate(val)]


def _validate_score_breakdown(val: Any, field: str, label: str) -> dict[str, float]:
    if not isinstance(val, dict):
        raise ValueError(
            f"Invalid report '{label}': field '{field}' must be a JSON object mapping "
            f"penalty names to finite numbers, got {type(val).__name__}."
        )
    out: dict[str, float] = {}
    for k, v in val.items():
        if not isinstance(k, str):
            raise ValueError(
                f"Invalid report '{label}': field '{field}' keys must be strings, "
                f"got {type(k).__name__}."
            )
        out[k] = _validate_number(v, f"{field}.{k}", label)
    return out


def validate_report_dict(
    raw: Any,
    *,
    source_label: str = "<input>",
) -> LoadedDiagnosticReport:
    """Validate a parsed JSON object against the DiagnosticReport schema."""
    if not isinstance(raw, dict):
        raise ValueError(
            f"Invalid report '{source_label}': expected a top-level JSON object, "
            f"got {type(raw).__name__}."
        )

    source = _validate_str(_require_present(raw, "source", source_label), "source", source_label)
    n_items = _validate_int(_require_present(raw, "n_items", source_label), "n_items", source_label)
    levels = _validate_int(_require_present(raw, "levels", source_label), "levels", source_label)
    codebook_size = _validate_int(
        _require_present(raw, "codebook_size", source_label), "codebook_size", source_label
    )
    id_space_size = _validate_int(
        _require_present(raw, "id_space_size", source_label), "id_space_size", source_label
    )
    unique_base_codes = _validate_int(
        _require_present(raw, "unique_base_codes", source_label),
        "unique_base_codes",
        source_label,
    )
    unique_full_codes = _validate_int(
        _require_present(raw, "unique_full_codes", source_label),
        "unique_full_codes",
        source_label,
    )
    collision_count = _validate_int(
        _require_present(raw, "collision_count", source_label), "collision_count", source_label
    )
    collision_rate = _validate_number(
        _require_present(raw, "collision_rate", source_label), "collision_rate", source_label
    )
    colliding_item_rate = _validate_number(
        _require_present(raw, "colliding_item_rate", source_label),
        "colliding_item_rate",
        source_label,
    )
    max_bucket_size = _validate_int(
        _require_present(raw, "max_bucket_size", source_label), "max_bucket_size", source_label
    )

    dead_codes_per_level = _validate_int_list(
        _require_present(raw, "dead_codes_per_level", source_label),
        "dead_codes_per_level",
        source_label,
    )
    dead_code_rate_per_level = _validate_number_list(
        _require_present(raw, "dead_code_rate_per_level", source_label),
        "dead_code_rate_per_level",
        source_label,
    )
    codebook_utilization_per_level = _validate_number_list(
        _require_present(raw, "codebook_utilization_per_level", source_label),
        "codebook_utilization_per_level",
        source_label,
    )
    mean_codebook_utilization = _validate_number(
        _require_present(raw, "mean_codebook_utilization", source_label),
        "mean_codebook_utilization",
        source_label,
    )

    prefix_imbalance = _validate_number(
        _require_present(raw, "prefix_imbalance", source_label),
        "prefix_imbalance",
        source_label,
    )
    prefix_entropy = _validate_number(
        _require_present(raw, "prefix_entropy", source_label), "prefix_entropy", source_label
    )
    prefix_entropy_max = _validate_number(
        _require_present(raw, "prefix_entropy_max", source_label),
        "prefix_entropy_max",
        source_label,
    )
    prefix_entropy_normalized = _validate_number(
        _require_present(raw, "prefix_entropy_normalized", source_label),
        "prefix_entropy_normalized",
        source_label,
    )

    initial_mse = _validate_number(
        _require_present(raw, "initial_mse", source_label), "initial_mse", source_label
    )
    reconstruction_error_per_level = _validate_number_list(
        _require_present(raw, "reconstruction_error_per_level", source_label),
        "reconstruction_error_per_level",
        source_label,
    )
    final_relative_mse = _validate_number(
        _require_present(raw, "final_relative_mse", source_label),
        "final_relative_mse",
        source_label,
    )

    catalog_coverage = _validate_number(
        _require_present(raw, "catalog_coverage", source_label),
        "catalog_coverage",
        source_label,
    )
    decoding_samples = _validate_int(
        _require_present(raw, "decoding_samples", source_label),
        "decoding_samples",
        source_label,
    )
    decoding_temperature = _validate_number(
        _require_present(raw, "decoding_temperature", source_label),
        "decoding_temperature",
        source_label,
    )
    unconstrained_uniform_invalid_rate = _validate_number(
        _require_present(raw, "unconstrained_uniform_invalid_rate", source_label),
        "unconstrained_uniform_invalid_rate",
        source_label,
    )
    unconstrained_temp_invalid_rate = _validate_number(
        _require_present(raw, "unconstrained_temp_invalid_rate", source_label),
        "unconstrained_temp_invalid_rate",
        source_label,
    )
    trie_constrained_invalid_rate = _validate_number(
        _require_present(raw, "trie_constrained_invalid_rate", source_label),
        "trie_constrained_invalid_rate",
        source_label,
    )

    health_score = _validate_number(
        _require_present(raw, "health_score", source_label), "health_score", source_label
    )
    health_grade = _validate_str(
        _require_present(raw, "health_grade", source_label), "health_grade", source_label
    )
    score_breakdown = _validate_score_breakdown(
        _require_present(raw, "score_breakdown", source_label),
        "score_breakdown",
        source_label,
    )
    findings = _validate_str_list(
        _require_present(raw, "findings", source_label), "findings", source_label
    )

    # Optional fields (handled gracefully if absent in older reports)
    runtime_ms: float | None = None
    if "runtime_ms" in raw and raw["runtime_ms"] is not None:
        runtime_ms = _validate_number(raw["runtime_ms"], "runtime_ms", source_label)

    balanced: bool | None = None
    if "balanced" in raw and raw["balanced"] is not None:
        if not isinstance(raw["balanced"], bool):
            raise ValueError(
                f"Invalid report '{source_label}': field 'balanced' must be a boolean, "
                f"got {type(raw['balanced']).__name__}."
            )
        balanced = raw["balanced"]

    tokenizer: str | None = None
    if "tokenizer" in raw and raw["tokenizer"] is not None:
        tokenizer = _validate_str(raw["tokenizer"], "tokenizer", source_label)
        if not tokenizer.strip():
            raise ValueError(
                f"Invalid report '{source_label}': field 'tokenizer' must be a non-empty string."
            )

    metadata: dict[str, Any] | None = None
    if "metadata" in raw and raw["metadata"] is not None:
        if not isinstance(raw["metadata"], dict):
            raise ValueError(
                f"Invalid report '{source_label}': field 'metadata' must be a JSON object, "
                f"got {type(raw['metadata']).__name__}."
            )
        metadata = raw["metadata"]

    return LoadedDiagnosticReport(
        path=source_label,
        source=source,
        n_items=n_items,
        levels=levels,
        codebook_size=codebook_size,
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
        initial_mse=initial_mse,
        reconstruction_error_per_level=reconstruction_error_per_level,
        final_relative_mse=final_relative_mse,
        catalog_coverage=catalog_coverage,
        decoding_samples=decoding_samples,
        decoding_temperature=decoding_temperature,
        unconstrained_uniform_invalid_rate=unconstrained_uniform_invalid_rate,
        unconstrained_temp_invalid_rate=unconstrained_temp_invalid_rate,
        trie_constrained_invalid_rate=trie_constrained_invalid_rate,
        health_score=health_score,
        health_grade=health_grade,
        score_breakdown=score_breakdown,
        findings=findings,
        runtime_ms=runtime_ms,
        metadata=metadata,
        balanced=balanced,
        tokenizer=tokenizer,
    )


def load_diagnostic_report(path: str | Path) -> LoadedDiagnosticReport:
    """Load and strictly validate a saved --json DiagnosticReport file."""
    p = Path(path)
    label = str(p)
    if not p.exists():
        raise ValueError(f"Report file not found: '{label}'.")
    if p.is_dir():
        raise ValueError(f"Report path is a directory, expected a JSON file: '{label}'.")

    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Invalid report '{label}': file is not valid UTF-8 ({exc})."
        ) from exc

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in '{label}' (line {exc.lineno}, column {exc.colno}): {exc.msg}."
        ) from exc

    return validate_report_dict(raw, source_label=label)


def _format_balanced_value(val: bool | None) -> str:
    if val is None:
        return "unspecified (older report)"
    return "True" if val else "False"


def _format_tokenizer_value(val: str | None) -> str:
    if val is None:
        return "unspecified (older report)"
    return repr(val)


def _build_config_warnings(
    before: LoadedDiagnosticReport,
    after: LoadedDiagnosticReport,
) -> list[str]:
    warnings: list[str] = []
    if before.source != after.source:
        warnings.append(
            f"source differs (before={before.source!r}, after={after.source!r}); "
            "deltas may not be apples-to-apples."
        )
    if before.tokenizer != after.tokenizer:
        warnings.append(
            f"tokenizer differs (before={_format_tokenizer_value(before.tokenizer)}, "
            f"after={_format_tokenizer_value(after.tokenizer)}); "
            "deltas may not be apples-to-apples."
        )
    if before.n_items != after.n_items:
        warnings.append(
            f"n_items differs (before={before.n_items}, after={after.n_items}); "
            "deltas may not be apples-to-apples."
        )
    if before.levels != after.levels:
        warnings.append(
            f"levels differs (before={before.levels}, after={after.levels}); "
            "deltas may not be apples-to-apples."
        )
    if before.codebook_size != after.codebook_size:
        warnings.append(
            f"codebook_size differs (before={before.codebook_size}, after={after.codebook_size}); "
            "deltas may not be apples-to-apples."
        )
    if before.balanced != after.balanced:
        warnings.append(
            f"balanced differs (before={_format_balanced_value(before.balanced)}, "
            f"after={_format_balanced_value(after.balanced)}); "
            "deltas may not be apples-to-apples."
        )
    if before.decoding_samples != after.decoding_samples:
        warnings.append(
            f"decoding_samples differs (before={before.decoding_samples}, "
            f"after={after.decoding_samples}); sampled invalid-ID rate deltas "
            "may not be apples-to-apples."
        )
    if before.decoding_temperature != after.decoding_temperature:
        warnings.append(
            f"decoding_temperature differs (before={before.decoding_temperature:g}, "
            f"after={after.decoding_temperature:g}); sampled invalid-ID rate deltas "
            "may not be apples-to-apples."
        )
    return warnings


def diff_reports(
    before: LoadedDiagnosticReport,
    after: LoadedDiagnosticReport,
    *,
    runtime_ms: float = 0.0,
) -> DiffReport:
    """Compute exact after - before deltas between two validated DiagnosticReports."""
    scalar_deltas: list[ScalarDelta] = []
    for metric in SCALAR_METRICS:
        b_val = getattr(before, metric)
        a_val = getattr(after, metric)
        scalar_deltas.append(
            ScalarDelta(
                metric=metric,
                before=b_val,
                after=a_val,
                delta=a_val - b_val,
            )
        )

    per_level_diffs: list[PerLevelDiff] = []
    for metric in PER_LEVEL_METRICS:
        b_list = list(getattr(before, metric))
        a_list = list(getattr(after, metric))
        if len(b_list) == len(a_list):
            per_level_diffs.append(
                PerLevelDiff(
                    metric=metric,
                    comparable=True,
                    before=b_list,
                    after=a_list,
                    deltas=[a - b for b, a in zip(b_list, a_list)],
                    reason=None,
                )
            )
        else:
            per_level_diffs.append(
                PerLevelDiff(
                    metric=metric,
                    comparable=False,
                    before=b_list,
                    after=a_list,
                    deltas=None,
                    reason=(
                        f"length mismatch: before has {len(b_list)} level(s), "
                        f"after has {len(a_list)} level(s)"
                    ),
                )
            )

    sb_deltas: list[ScalarDelta] = []
    only_in_before: list[str] = []
    for key, b_val in before.score_breakdown.items():
        if key in after.score_breakdown:
            a_val = after.score_breakdown[key]
            sb_deltas.append(
                ScalarDelta(
                    metric=key,
                    before=b_val,
                    after=a_val,
                    delta=a_val - b_val,
                )
            )
        else:
            only_in_before.append(key)
    only_in_after = [
        key for key in after.score_breakdown if key not in before.score_breakdown
    ]

    before_summary = ReportMetadataSummary(
        path=before.path,
        source=before.source,
        n_items=before.n_items,
        levels=before.levels,
        codebook_size=before.codebook_size,
        balanced=before.balanced,
        decoding_samples=before.decoding_samples,
        decoding_temperature=before.decoding_temperature,
        health_grade=before.health_grade,
        runtime_ms=before.runtime_ms,
        tokenizer=before.tokenizer,
    )
    after_summary = ReportMetadataSummary(
        path=after.path,
        source=after.source,
        n_items=after.n_items,
        levels=after.levels,
        codebook_size=after.codebook_size,
        balanced=after.balanced,
        decoding_samples=after.decoding_samples,
        decoding_temperature=after.decoding_temperature,
        health_grade=after.health_grade,
        runtime_ms=after.runtime_ms,
        tokenizer=after.tokenizer,
    )

    return DiffReport(
        before=before_summary,
        after=after_summary,
        warnings=_build_config_warnings(before, after),
        scalar_deltas=scalar_deltas,
        per_level_diffs=per_level_diffs,
        score_breakdown_diff=ScoreBreakdownDiff(
            deltas=sb_deltas,
            only_in_before=only_in_before,
            only_in_after=only_in_after,
        ),
        honesty_caveat=DIFF_HONESTY_CAVEAT,
        sampling_note=SAMPLING_NOTE,
        runtime_ms=round(runtime_ms, 2),
    )


def diff_report_files(
    before_path: str | Path,
    after_path: str | Path,
) -> DiffReport:
    """Load, validate, and diff two saved --json DiagnosticReport files."""
    t0 = time.perf_counter()
    before = load_diagnostic_report(before_path)
    after = load_diagnostic_report(after_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return diff_reports(before, after, runtime_ms=elapsed_ms)
