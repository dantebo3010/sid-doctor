"""Collision-Corrected Evaluation (CCE) for semantic-ID retrieval predictions.

Clean-room implementation of Zhang et al., "Faithful Evaluation of Semantic-ID
Tokenizers for Generative Recommendation", arXiv:2605.25330v2, CIKM 2026.
"""

from __future__ import annotations

import io
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence, TextIO

from .sidfiles import (
    JSONL_EXTENSIONS,
    SidCatalog,
    _read_gzip_text_bounded,
    load_sids,
)

MAX_EVAL_QUERIES = 500_000
MAX_PREDICTIONS_PER_QUERY = 1_000
DEFAULT_KS: tuple[int, ...] = (5, 10)
PREDICTION_GZIP_EXTENSIONS = (".jsonl.gz", ".ndjson.gz")
PREDICTION_EXTENSIONS = (*JSONL_EXTENSIONS, *PREDICTION_GZIP_EXTENSIONS)

CCE_CITATION = (
    "Zhang et al., 'Faithful Evaluation of Semantic-ID Tokenizers for "
    "Generative Recommendation', arXiv:2605.25330v2, CIKM 2026 "
    "(Collision-Corrected Evaluation, CCE)."
)

EVALUATE_HONESTY_CAVEAT = (
    "Clean-room implementation of Zhang et al.'s Collision-Corrected Evaluation "
    "(CCE) for single-target queries. Fractional item credit assumes the target "
    "item is uniformly likely within its unordered collision group. Metrics "
    "describe only the supplied catalog and prediction files; no claim is made "
    "about any model, dataset, or downstream quality beyond those inputs."
)

EVALUATE_SEMANTICS_NOTE = (
    "For each K, only the first K predictions are evaluated (duplicates are not "
    "replaced by rank K+1). SID-level rank r is the 1-based position of the "
    "target SID's first occurrence in that first-K list; item expansion offset p "
    "sums collision-group sizes of distinct preceding predictions. Invalid SIDs "
    "(absent from the catalog) occupy a SID rank but contribute 0 expanded items. "
    "Invalid and duplicate rates use total prediction slots evaluated across all "
    "queries within the first K as denominator."
)


@dataclass(frozen=True)
class EvaluationQuery:
    """One validated single-target evaluation query and its ranked SID predictions."""

    query_id: str
    target: str
    predictions: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class CutoffMetrics:
    """Mean SID-level and collision-corrected item-level metrics at cutoff K."""

    k: int
    sid_hit: float
    sid_ndcg: float
    item_hit: float
    item_ndcg: float
    hit_inflation_ratio: float | None
    ndcg_inflation_ratio: float | None
    total_predictions: int
    invalid_predictions: int
    invalid_prediction_rate: float
    duplicate_predictions: int
    duplicate_prediction_rate: float


@dataclass(frozen=True)
class EvaluationReport:
    """Collision-corrected evaluation report across one or more cutoffs K."""

    catalog_source: str
    predictions_source: str
    n_catalog_items: int
    levels: int
    unique_catalog_sids: int
    n_queries: int
    colliding_target_queries: int
    colliding_target_query_rate: float
    ks: list[int]
    per_k: list[CutoffMetrics]
    citation: str
    honesty_caveat: str
    semantics_note: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_ks_arg(raw: str) -> list[int]:
    """Parse a comma-separated --k argument into sorted unique positive integers."""
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(p == "" for p in parts):
        raise ValueError(
            f"Invalid --k value {raw!r}: expected comma-separated positive integers (e.g. 5,10)."
        )
    ks: list[int] = []
    seen: set[int] = set()
    for part in parts:
        if not (part.isascii() and part.isdigit()):
            raise ValueError(
                f"Invalid integer {part!r} in --k {raw!r}: expected positive integers >= 1."
            )
        val = int(part)
        if val < 1:
            raise ValueError(
                f"Cutoff K must be >= 1, got {val} in --k {raw!r}."
            )
        if val in seen:
            raise ValueError(
                f"Duplicate cutoff K={val} in --k {raw!r}."
            )
        seen.add(val)
        ks.append(val)
    return sorted(ks)


def _validate_ks(ks: Sequence[int]) -> list[int]:
    if not ks:
        raise ValueError("At least one cutoff K >= 1 must be provided.")
    validated: list[int] = []
    seen: set[int] = set()
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Cutoff K must be an integer >= 1, got {k!r}.")
        if k in seen:
            raise ValueError(f"Duplicate cutoff K={k}.")
        seen.add(k)
        validated.append(k)
    return sorted(validated)


def _parse_prediction_sid(
    raw: Any,
    *,
    expected_levels: int,
    context: str,
) -> tuple[int, ...]:
    if not isinstance(raw, list):
        raise ValueError(
            f"Each prediction must be a list of non-negative integers, "
            f"got {type(raw).__name__} ({context})."
        )
    if len(raw) != expected_levels:
        raise ValueError(
            f"Prediction SID length mismatch: got {len(raw)} tokens, "
            f"expected {expected_levels} to match catalog ({context})."
        )
    tokens: list[int] = []
    for lvl, tok in enumerate(raw):
        if isinstance(tok, bool):
            raise ValueError(
                f"Boolean token {tok!r} is not a valid integer ({context}, level {lvl})."
            )
        if not isinstance(tok, int):
            raise ValueError(
                f"Non-integer token {tok!r} (type {type(tok).__name__}) in prediction SID "
                f"({context}, level {lvl})."
            )
        if tok < 0:
            raise ValueError(
                f"Negative token {tok} is not allowed in prediction SID "
                f"({context}, level {lvl})."
            )
        tokens.append(tok)
    return tuple(tokens)


def _resolve_predictions_format(file_path: Path) -> tuple[str, bool]:
    """Validate predictions file extension and return ``(format_label, is_gzip)``."""
    suffix = file_path.suffix.lower()
    if suffix == ".gz":
        suffixes = [s.lower() for s in file_path.suffixes]
        double_ext = "".join(suffixes[-2:]) if len(suffixes) >= 2 else ".gz"
        if double_ext in PREDICTION_GZIP_EXTENSIONS:
            return double_ext.lstrip("."), True
        raise ValueError(
            f"Unsupported gzipped predictions file extension '{double_ext}' for '{file_path.name}'. "
            f"Supported gzipped extensions: {', '.join(PREDICTION_GZIP_EXTENSIONS)} "
            f"(all supported extensions: {', '.join(PREDICTION_EXTENSIONS)})."
        )
    if suffix in JSONL_EXTENSIONS:
        return suffix.lstrip("."), False
    ext_desc = f"'{suffix}'" if suffix else "no extension"
    raise ValueError(
        f"Unsupported predictions file extension {ext_desc} for '{file_path.name}'. "
        f"Supported extensions: {', '.join(PREDICTION_EXTENSIONS)}."
    )


def _parse_predictions_stream(
    stream: TextIO,
    *,
    filename: str,
    catalog: SidCatalog,
) -> list[EvaluationQuery]:
    catalog_item_set = set(catalog.item_ids)
    expected_levels = catalog.levels
    queries: list[EvaluationQuery] = []
    seen_query_ids: dict[str, int] = {}

    for line_no, raw_line in enumerate(stream, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        if len(queries) >= MAX_EVAL_QUERIES:
            raise ValueError(
                f"Predictions file '{filename}' exceeds safety cap "
                f"MAX_EVAL_QUERIES={MAX_EVAL_QUERIES} (at line {line_no})."
            )

        ctx = f"line {line_no}"
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in '{filename}' at {ctx}: {exc.msg}."
            ) from exc

        if not isinstance(obj, dict):
            raise ValueError(
                f"Expected JSON object in '{filename}' at {ctx}, "
                f"got {type(obj).__name__}."
            )

        if "query_id" not in obj:
            raise ValueError(
                f"Missing required field 'query_id' in '{filename}' at {ctx}."
            )
        raw_qid = obj["query_id"]
        if not isinstance(raw_qid, str) or not raw_qid.strip():
            raise ValueError(
                f"Field 'query_id' must be a non-empty string in '{filename}' "
                f"at {ctx}, got {raw_qid!r}."
            )
        if raw_qid in seen_query_ids:
            raise ValueError(
                f"Duplicate query_id {raw_qid!r} in '{filename}' at {ctx} "
                f"(first seen at line {seen_query_ids[raw_qid]})."
            )
        seen_query_ids[raw_qid] = line_no

        if "target" not in obj:
            raise ValueError(
                f"Missing required field 'target' in '{filename}' at {ctx}."
            )
        raw_target = obj["target"]
        if not isinstance(raw_target, str) or not raw_target.strip():
            raise ValueError(
                f"Field 'target' must be a non-empty string in '{filename}' "
                f"at {ctx}, got {raw_target!r}."
            )
        if raw_target not in catalog_item_set:
            raise ValueError(
                f"Target item {raw_target!r} not found in catalog '{catalog.source}' "
                f"('{filename}' at {ctx}, query_id={raw_qid!r})."
            )

        if "predictions" not in obj:
            raise ValueError(
                f"Missing required field 'predictions' in '{filename}' at {ctx}."
            )
        raw_preds = obj["predictions"]
        if not isinstance(raw_preds, list):
            raise ValueError(
                f"Field 'predictions' must be a list in '{filename}' at {ctx}, "
                f"got {type(raw_preds).__name__}."
            )
        if len(raw_preds) > MAX_PREDICTIONS_PER_QUERY:
            raise ValueError(
                f"Query {raw_qid!r} in '{filename}' at {ctx} has "
                f"{len(raw_preds)} predictions, exceeding safety cap "
                f"MAX_PREDICTIONS_PER_QUERY={MAX_PREDICTIONS_PER_QUERY}."
            )

        parsed_preds = tuple(
            _parse_prediction_sid(
                pred,
                expected_levels=expected_levels,
                context=f"'{filename}' {ctx}, query_id={raw_qid!r}, prediction[{idx}]",
            )
            for idx, pred in enumerate(raw_preds)
        )
        queries.append(
            EvaluationQuery(
                query_id=raw_qid,
                target=raw_target,
                predictions=parsed_preds,
            )
        )

    if not queries:
        raise ValueError(f"Predictions file '{filename}' contains no queries.")

    return queries


def load_predictions(
    path: str | Path,
    catalog: SidCatalog,
) -> list[EvaluationQuery]:
    """Load and validate a JSONL/NDJSON predictions file against a SidCatalog.

    Supported extensions: ``.jsonl``, ``.ndjson``, ``.jsonl.gz``, and
    ``.ndjson.gz`` (gzipped files are decompressed in memory via stdlib ``gzip``
    with bounded chunked reads capped at ``MAX_GZIP_DECOMPRESSED_BYTES``).

    Each non-blank line must be a JSON object:
        {"query_id": "...", "target": "<item id>", "predictions": [[int, ...], ...]}

    Blank lines are skipped. Empty prediction lists ``[]`` are allowed (yielding
    0.0 for all metrics at every K).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {file_path}")
    if file_path.is_dir():
        raise ValueError(f"Predictions path is a directory, not a file: {file_path}")
    _, is_gzip = _resolve_predictions_format(file_path)

    if is_gzip:
        raw_text = _read_gzip_text_bounded(
            file_path,
            file_label="predictions file",
        )
        return _parse_predictions_stream(
            io.StringIO(raw_text, newline=None),
            filename=file_path.name,
            catalog=catalog,
        )

    try:
        with file_path.open("r", encoding="utf-8") as f:
            return _parse_predictions_stream(
                f,
                filename=file_path.name,
                catalog=catalog,
            )
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Predictions file '{file_path.name}' is not valid UTF-8: {exc.reason}."
        ) from exc


def _evaluate_query_at_k(
    target_sid: tuple[int, ...],
    predictions: Sequence[tuple[int, ...]],
    group_sizes: dict[tuple[int, ...], int],
    k: int,
) -> tuple[float, float, float, float, int, int, int]:
    """Evaluate one query at cutoff K.

    Returns (sid_hit, sid_ndcg, item_hit, item_ndcg, n_preds, n_invalid, n_dups).
    """
    top_k = predictions[:k]
    n_preds = len(top_k)
    n_invalid = 0
    n_dups = 0
    seen: set[tuple[int, ...]] = set()
    target_rank: int | None = None
    preceding_items = 0

    for rank_1based, sid in enumerate(top_k, start=1):
        g_sid = group_sizes.get(sid, 0)
        if g_sid == 0:
            n_invalid += 1
        if sid in seen:
            n_dups += 1
            continue
        seen.add(sid)
        if target_rank is None:
            if sid == target_sid:
                target_rank = rank_1based
            else:
                preceding_items += g_sid

    if target_rank is None:
        return 0.0, 0.0, 0.0, 0.0, n_preds, n_invalid, n_dups

    sid_hit = 1.0
    sid_ndcg = 1.0 / math.log2(target_rank + 1)

    p = 1 + preceding_items
    g = group_sizes[target_sid]
    m = min(g, max(0, k - p + 1))
    if m == 0:
        item_hit = 0.0
        item_ndcg = 0.0
    else:
        item_hit = m / g
        item_ndcg = sum(1.0 / math.log2(p + e) for e in range(1, m + 1)) / g

    return sid_hit, sid_ndcg, item_hit, item_ndcg, n_preds, n_invalid, n_dups


def _safe_inflation_ratio(sid_val: float, item_val: float) -> float | None:
    if item_val <= 0.0:
        return None
    return sid_val / item_val


def evaluate_predictions(
    catalog: SidCatalog,
    queries: Sequence[EvaluationQuery],
    *,
    ks: Sequence[int] = DEFAULT_KS,
    predictions_source: str = "<memory>",
    runtime_ms: float = 0.0,
) -> EvaluationReport:
    """Compute collision-corrected and SID-level evaluation metrics across cutoffs K."""
    if catalog.n_items == 0:
        raise ValueError("Cannot evaluate against an empty SidCatalog.")
    if not queries:
        raise ValueError("Cannot evaluate zero queries.")
    if len(queries) > MAX_EVAL_QUERIES:
        raise ValueError(
            f"Query count {len(queries)} exceeds safety cap MAX_EVAL_QUERIES={MAX_EVAL_QUERIES}."
        )

    validated_ks = _validate_ks(ks)
    item_to_sid = dict(zip(catalog.item_ids, catalog.codes))
    group_sizes: dict[tuple[int, ...], int] = dict(Counter(catalog.codes))
    expected_levels = catalog.levels

    seen_qids: set[str] = set()
    colliding_target_queries = 0
    for idx, q in enumerate(queries):
        if not isinstance(q.query_id, str) or not q.query_id.strip():
            raise ValueError(f"Query at index {idx} has an invalid query_id: {q.query_id!r}.")
        if q.query_id in seen_qids:
            raise ValueError(f"Duplicate query_id {q.query_id!r} at index {idx}.")
        seen_qids.add(q.query_id)

        if q.target not in item_to_sid:
            raise ValueError(
                f"Target item {q.target!r} for query {q.query_id!r} not found in catalog '{catalog.source}'."
            )
        if len(q.predictions) > MAX_PREDICTIONS_PER_QUERY:
            raise ValueError(
                f"Query {q.query_id!r} has {len(q.predictions)} predictions, exceeding "
                f"MAX_PREDICTIONS_PER_QUERY={MAX_PREDICTIONS_PER_QUERY}."
            )
        for p_idx, pred in enumerate(q.predictions):
            if len(pred) != expected_levels:
                raise ValueError(
                    f"Prediction[{p_idx}] for query {q.query_id!r} has length {len(pred)}, "
                    f"expected {expected_levels}."
                )
            for lvl, tok in enumerate(pred):
                if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
                    raise ValueError(
                        f"Invalid token {tok!r} in prediction[{p_idx}] level {lvl} for query {q.query_id!r}."
                    )

        if group_sizes[item_to_sid[q.target]] > 1:
            colliding_target_queries += 1

    n_queries = len(queries)
    per_k: list[CutoffMetrics] = []
    for k in validated_ks:
        sum_sid_hit = 0.0
        sum_sid_ndcg = 0.0
        sum_item_hit = 0.0
        sum_item_ndcg = 0.0
        total_preds = 0
        total_invalid = 0
        total_dups = 0

        for q in queries:
            target_sid = item_to_sid[q.target]
            s_hit, s_ndcg, i_hit, i_ndcg, n_p, n_inv, n_dup = _evaluate_query_at_k(
                target_sid, q.predictions, group_sizes, k
            )
            sum_sid_hit += s_hit
            sum_sid_ndcg += s_ndcg
            sum_item_hit += i_hit
            sum_item_ndcg += i_ndcg
            total_preds += n_p
            total_invalid += n_inv
            total_dups += n_dup

        mean_sid_hit = sum_sid_hit / n_queries
        mean_sid_ndcg = sum_sid_ndcg / n_queries
        mean_item_hit = sum_item_hit / n_queries
        mean_item_ndcg = sum_item_ndcg / n_queries

        per_k.append(
            CutoffMetrics(
                k=k,
                sid_hit=mean_sid_hit,
                sid_ndcg=mean_sid_ndcg,
                item_hit=mean_item_hit,
                item_ndcg=mean_item_ndcg,
                hit_inflation_ratio=_safe_inflation_ratio(mean_sid_hit, mean_item_hit),
                ndcg_inflation_ratio=_safe_inflation_ratio(mean_sid_ndcg, mean_item_ndcg),
                total_predictions=total_preds,
                invalid_predictions=total_invalid,
                invalid_prediction_rate=(
                    total_invalid / total_preds if total_preds > 0 else 0.0
                ),
                duplicate_predictions=total_dups,
                duplicate_prediction_rate=(
                    total_dups / total_preds if total_preds > 0 else 0.0
                ),
            )
        )

    return EvaluationReport(
        catalog_source=catalog.source,
        predictions_source=predictions_source,
        n_catalog_items=catalog.n_items,
        levels=catalog.levels,
        unique_catalog_sids=len(group_sizes),
        n_queries=n_queries,
        colliding_target_queries=colliding_target_queries,
        colliding_target_query_rate=colliding_target_queries / n_queries,
        ks=validated_ks,
        per_k=per_k,
        citation=CCE_CITATION,
        honesty_caveat=EVALUATE_HONESTY_CAVEAT,
        semantics_note=EVALUATE_SEMANTICS_NOTE,
        runtime_ms=round(runtime_ms, 2),
    )


def evaluate_files(
    sids_path: str | Path,
    predictions_path: str | Path,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    ids_path: str | Path | None = None,
) -> EvaluationReport:
    """Load a SID catalog and JSONL/NDJSON (or .jsonl.gz/.ndjson.gz) predictions file and compute CCE metrics."""
    t0 = time.perf_counter()
    catalog = load_sids(sids_path, ids_path=ids_path)
    pred_path = Path(predictions_path)
    queries = load_predictions(pred_path, catalog)
    pred_fmt, _ = _resolve_predictions_format(pred_path)
    report = evaluate_predictions(
        catalog,
        queries,
        ks=ks,
        predictions_source=f"{pred_fmt}:{pred_path.name}",
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return EvaluationReport(
        catalog_source=report.catalog_source,
        predictions_source=report.predictions_source,
        n_catalog_items=report.n_catalog_items,
        levels=report.levels,
        unique_catalog_sids=report.unique_catalog_sids,
        n_queries=report.n_queries,
        colliding_target_queries=report.colliding_target_queries,
        colliding_target_query_rate=report.colliding_target_query_rate,
        ks=report.ks,
        per_k=report.per_k,
        citation=report.citation,
        honesty_caveat=report.honesty_caveat,
        semantics_note=report.semantics_note,
        runtime_ms=elapsed_ms,
    )
