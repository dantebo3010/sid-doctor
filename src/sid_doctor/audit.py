"""Exact audit and comparison diagnostics for pre-computed semantic IDs."""

from __future__ import annotations

import heapq
import itertools
import math
import operator
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Hashable, Sequence

from .sidfiles import SidCatalog

MAX_COLLISION_BUCKETS = 1_000
DEFAULT_MAX_COLLISION_ITEM_IDS = 100
MAX_COLLISION_ITEM_IDS = 1_000
COLLISION_INSPECTION_NOTE = (
    "Exact collision listing from the input SID file only (no semantic similarity "
    "or downstream quality claim). Item IDs come directly from your local input and "
    "are emitted only when collision inspection is explicitly requested."
)


def _comb2(n: int) -> int:
    return n * (n - 1) // 2


def _safe_ratio(numerator: int, denominator: int) -> float:
    """Compute numerator / denominator cleanly even when denominator > 1e308."""
    if numerator == 0:
        return 0.0
    if denominator.bit_length() <= 1000 and numerator.bit_length() <= 1000:
        return numerator / denominator
    log_ratio = math.log(numerator) - math.log(denominator)
    if log_ratio < -745.0:
        return 0.0
    return math.exp(log_ratio)


@dataclass(frozen=True)
class LevelAudit:
    """Exact per-level codebook usage and token entropy."""

    level: int
    codebook_size: int
    used_codes: int
    dead_codes: int
    utilization: float
    entropy_bits: float
    max_entropy_bits: float
    normalized_entropy: float


@dataclass(frozen=True)
class PrefixAudit:
    """Exact per-prefix-length bucket distribution (median over observed buckets)."""

    prefix_len: int
    unique_prefixes: int
    max_bucket: int
    median_bucket: float
    imbalance: float


@dataclass(frozen=True)
class CollisionBucket:
    """One colliding base-code bucket (size >= 2) with bounded, sorted item IDs."""

    code: list[int]
    size: int
    item_ids: list[str]
    omitted_item_ids: int


@dataclass(frozen=True)
class CollisionInspection:
    """Opt-in exact listing of the largest colliding base-code buckets."""

    requested_buckets: int
    total_colliding_buckets: int
    shown_buckets: int
    omitted_buckets: int
    max_item_ids_per_bucket: int
    item_id_sort_order: str
    buckets: list[CollisionBucket]
    note: str


def validate_show_collisions(
    show_collisions: int,
    *,
    max_buckets: int = MAX_COLLISION_BUCKETS,
) -> int:
    """Validate the opt-in --show-collisions N bucket count."""
    if isinstance(show_collisions, bool) or not isinstance(show_collisions, int):
        raise ValueError(
            f"show_collisions must be a positive integer in [1, {max_buckets}], "
            f"got {show_collisions!r}."
        )
    if show_collisions < 1 or show_collisions > max_buckets:
        raise ValueError(
            f"show_collisions must be an integer in [1, {max_buckets}], "
            f"got {show_collisions}."
        )
    return show_collisions


def _validate_max_item_ids_per_bucket(max_item_ids: int) -> int:
    if isinstance(max_item_ids, bool) or not isinstance(max_item_ids, int):
        raise ValueError(
            f"max_item_ids_per_bucket must be a positive integer in "
            f"[1, {MAX_COLLISION_ITEM_IDS}], got {max_item_ids!r}."
        )
    if max_item_ids < 1 or max_item_ids > MAX_COLLISION_ITEM_IDS:
        raise ValueError(
            f"max_item_ids_per_bucket must be an integer in "
            f"[1, {MAX_COLLISION_ITEM_IDS}], got {max_item_ids}."
        )
    return max_item_ids


def _inspect_collisions_with_counts(
    catalog: SidCatalog,
    base_counts: Counter[tuple[int, ...]],
    *,
    limit: int,
    max_item_ids_per_bucket: int,
) -> CollisionInspection:
    colliding_codes = [code for code, count in base_counts.items() if count >= 2]
    total_colliding_buckets = len(colliding_codes)
    if total_colliding_buckets == 0:
        return CollisionInspection(
            requested_buckets=limit,
            total_colliding_buckets=0,
            shown_buckets=0,
            omitted_buckets=0,
            max_item_ids_per_bucket=max_item_ids_per_bucket,
            item_id_sort_order="lexicographical",
            buckets=[],
            note=COLLISION_INSPECTION_NOTE,
        )

    top_codes = heapq.nsmallest(
        limit,
        colliding_codes,
        key=lambda c: (-base_counts[c], c),
    )
    selected: dict[tuple[int, ...], list[str]] = {code: [] for code in top_codes}
    for item_id, code in zip(catalog.item_ids, catalog.codes):
        bucket_ids = selected.get(code)
        if bucket_ids is not None:
            bucket_ids.append(item_id)

    buckets: list[CollisionBucket] = []
    for code in top_codes:
        sorted_ids = sorted(selected[code])
        size = len(sorted_ids)
        shown_ids = sorted_ids[:max_item_ids_per_bucket]
        buckets.append(
            CollisionBucket(
                code=list(code),
                size=size,
                item_ids=shown_ids,
                omitted_item_ids=size - len(shown_ids),
            )
        )

    return CollisionInspection(
        requested_buckets=limit,
        total_colliding_buckets=total_colliding_buckets,
        shown_buckets=len(buckets),
        omitted_buckets=total_colliding_buckets - len(buckets),
        max_item_ids_per_bucket=max_item_ids_per_bucket,
        item_id_sort_order="lexicographical",
        buckets=buckets,
        note=COLLISION_INSPECTION_NOTE,
    )


def inspect_collisions(
    catalog: SidCatalog,
    *,
    limit: int,
    max_item_ids_per_bucket: int = DEFAULT_MAX_COLLISION_ITEM_IDS,
) -> CollisionInspection:
    """Return the largest colliding base-code buckets (size >= 2) from a SidCatalog."""
    validated_limit = validate_show_collisions(limit)
    validated_cap = _validate_max_item_ids_per_bucket(max_item_ids_per_bucket)
    if catalog.n_items == 0:
        raise ValueError("Cannot inspect collisions on an empty SidCatalog.")
    base_counts = Counter(catalog.codes)
    return _inspect_collisions_with_counts(
        catalog,
        base_counts,
        limit=validated_limit,
        max_item_ids_per_bucket=validated_cap,
    )


@dataclass(frozen=True)
class AuditReport:
    """Exact diagnostic report for a pre-computed semantic ID catalog (no sampling)."""

    source: str
    n_items: int
    levels: int
    codebook_sizes: list[int]
    codebook_size_source: str  # "user" or "inferred"
    codebook_inferred: bool

    # Exact collision & suffix metrics
    unique_base_codes: int
    collision_count: int
    collision_rate: float
    colliding_items: int
    colliding_item_rate: float
    max_bucket_size: int
    bucket_size_histogram: dict[int, int]
    items_needing_suffix: int
    min_suffix_alphabet_size: int

    # Per-level & per-prefix breakdowns
    per_level: list[LevelAudit]
    mean_codebook_utilization: float
    per_prefix: list[PrefixAudit]

    # Exact ID-space & coverage metrics (no sampling)
    id_space_size: int
    id_space_size_str: str
    catalog_coverage: float
    exact_uniform_unconstrained_invalid_rate: float
    trie_constrained_invalid_rate: float
    metrics_mode: str
    findings: list[str]
    runtime_ms: float = 0.0
    collision_inspection: CollisionInspection | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bucket_size_histogram"] = {
            str(k): v for k, v in self.bucket_size_histogram.items()
        }
        if self.collision_inspection is None:
            data.pop("collision_inspection", None)
        return data


def _median_from_histogram(hist: dict[int, int], total: int) -> float:
    """Compute exact median from a non-empty ascending {value: frequency} histogram."""
    mid = total // 2
    if total % 2 == 1:
        acc = 0
        for val, freq in hist.items():
            acc += freq
            if acc > mid:
                return float(val)
    else:
        lo_target = mid - 1
        lo_val: int | None = None
        acc = 0
        for val, freq in hist.items():
            acc += freq
            if lo_val is None and acc > lo_target:
                lo_val = val
            if acc > mid:
                assert lo_val is not None
                return (lo_val + val) / 2
    raise ValueError("Cannot compute median of an empty histogram.")


def _validate_codebook_size_args(
    levels: int,
    codebook_sizes: Sequence[int] | None,
) -> list[int] | None:
    if codebook_sizes is None:
        return None
    sizes = list(codebook_sizes)
    if len(sizes) != levels:
        raise ValueError(
            f"Expected {levels} codebook size(s) to match {levels} SID level(s), "
            f"got {len(sizes)}: {sizes}."
        )
    for lvl, k in enumerate(sizes):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(
                f"Codebook size for level {lvl} must be an integer >= 1, got {k!r}."
            )
    return sizes


def _resolve_codebook_sizes(
    catalog: SidCatalog,
    validated_sizes: list[int] | None,
    level_counters: Sequence[Counter[int]],
) -> tuple[list[int], str, bool]:
    if validated_sizes is None:
        inferred = [max(counts) + 1 for counts in level_counters]
        return inferred, "inferred", True

    if any(
        max(counts) >= validated_sizes[lvl]
        for lvl, counts in enumerate(level_counters)
    ):
        for item_id, code in zip(catalog.item_ids, catalog.codes):
            for lvl, tok in enumerate(code):
                if tok >= validated_sizes[lvl]:
                    raise ValueError(
                        f"Token {tok} at level {lvl} for item {item_id!r} "
                        f"is >= codebook size {validated_sizes[lvl]}."
                    )

    return validated_sizes, "user", False


def _generate_audit_findings(
    *,
    n_items: int,
    levels: int,
    codebook_sizes: list[int],
    codebook_inferred: bool,
    collision_count: int,
    collision_rate: float,
    colliding_items: int,
    colliding_item_rate: float,
    max_bucket_size: int,
    min_suffix_alphabet_size: int,
    per_level: list[LevelAudit],
    per_prefix: list[PrefixAudit],
    catalog_coverage: float,
    exact_uniform_unconstrained_invalid_rate: float,
) -> list[str]:
    findings: list[str] = []

    if codebook_inferred:
        findings.append(
            "Codebook sizes were INFERRED per level as max(token)+1 "
            f"({codebook_sizes}); dead codes above the observed max are invisible. "
            "Pass --codebook-size or --codebook-sizes for exact utilization and ID-space size."
        )

    if collision_rate >= 0.10:
        findings.append(
            f"High pre-suffix collision rate: {collision_rate * 100:.2f}% "
            f"({collision_count}/{n_items} duplicate base IDs; "
            f"{colliding_items}/{n_items} [{colliding_item_rate * 100:.2f}%] items in colliding buckets; "
            f"max bucket {max_bucket_size}, min suffix alphabet {min_suffix_alphabet_size})."
        )
    elif collision_count > 0:
        findings.append(
            f"Pre-suffix collision rate is {collision_rate * 100:.2f}% "
            f"({collision_count}/{n_items} duplicate base IDs; "
            f"{colliding_items}/{n_items} [{colliding_item_rate * 100:.2f}%] items in colliding buckets; "
            f"max bucket {max_bucket_size}, min suffix alphabet {min_suffix_alphabet_size})."
        )
    else:
        findings.append(
            "Zero pre-suffix collisions: every item has a unique base semantic ID (no suffix needed)."
        )

    for lvl_audit in per_level:
        dead_rate = lvl_audit.dead_codes / lvl_audit.codebook_size
        inferred_tag = " (among observed range; INFERRED K)" if codebook_inferred else ""
        if dead_rate >= 0.20:
            findings.append(
                f"Level {lvl_audit.level} has {dead_rate * 100:.1f}% dead codes "
                f"({lvl_audit.dead_codes}/{lvl_audit.codebook_size} unused){inferred_tag}."
            )
        elif lvl_audit.dead_codes > 0:
            findings.append(
                f"Level {lvl_audit.level} has {lvl_audit.dead_codes}/{lvl_audit.codebook_size} "
                f"dead codes ({dead_rate * 100:.1f}% unused){inferred_tag}."
            )

    if per_prefix:
        l0 = per_prefix[0]
        if l0.imbalance >= 2.0:
            findings.append(
                f"Prefix-1 (level 0) buckets are imbalanced: max/median = {l0.imbalance:.2f}x "
                f"(max {l0.max_bucket}, median {l0.median_bucket:g} across {l0.unique_prefixes} observed prefixes)."
            )
        else:
            findings.append(
                f"Prefix-1 (level 0) buckets are balanced: max/median = {l0.imbalance:.2f}x "
                f"(max {l0.max_bucket}, median {l0.median_bucket:g} across {l0.unique_prefixes} observed prefixes)."
            )

    findings.append(
        f"Exact catalog coverage is {catalog_coverage * 100:.4f}% "
        f"(exact uniform unconstrained invalid rate: "
        f"{exact_uniform_unconstrained_invalid_rate * 100:.4f}%; "
        f"trie-constrained invalid rate is 0.00% by construction)."
    )

    return findings


def audit_sids(
    catalog: SidCatalog,
    *,
    codebook_sizes: Sequence[int] | None = None,
    show_collisions: int | None = None,
    max_item_ids_per_bucket: int = DEFAULT_MAX_COLLISION_ITEM_IDS,
    runtime_ms: float = 0.0,
) -> AuditReport:
    """Compute exact (non-sampled) audit metrics for a pre-computed SidCatalog."""
    validated_show: int | None = None
    if show_collisions is not None:
        validated_show = validate_show_collisions(show_collisions)
    validated_cap = _validate_max_item_ids_per_bucket(max_item_ids_per_bucket)
    if catalog.n_items == 0:
        raise ValueError("Cannot audit an empty SidCatalog.")

    n_items = catalog.n_items
    levels = catalog.levels
    codes = catalog.codes
    validated_sizes = _validate_codebook_size_args(levels, codebook_sizes)

    # Compute per-level token counts in C via map(itemgetter(lvl), codes) so
    # codebook size inference/bounds checks, per-level entropy, and prefix-1
    # metrics share one pass per level without Python generator overhead.
    level_counters = [
        Counter(map(operator.itemgetter(lvl), codes)) for lvl in range(levels)
    ]
    resolved_sizes, size_source, inferred = _resolve_codebook_sizes(
        catalog, validated_sizes, level_counters
    )

    # 1. Exact collision & suffix metrics
    base_counts = Counter(codes)
    unique_base_codes = len(base_counts)
    collision_count = n_items - unique_base_codes
    collision_rate = collision_count / n_items
    bucket_size_histogram = dict(sorted(Counter(base_counts.values()).items()))
    colliding_items = n_items - bucket_size_histogram.get(1, 0)
    colliding_item_rate = colliding_items / n_items
    max_bucket_size = next(reversed(bucket_size_histogram))
    items_needing_suffix = colliding_items
    min_suffix_alphabet_size = max_bucket_size if max_bucket_size >= 2 else 0

    # 2. Per-level codebook usage & token entropy
    per_level: list[LevelAudit] = []
    for lvl, counts in enumerate(level_counters):
        k = resolved_sizes[lvl]
        used = len(counts)
        dead = k - used
        util = used / k
        entropy = 0.0
        for count in counts.values():
            p = count / n_items
            if p > 0.0:
                entropy -= p * math.log2(p)
        max_entropy = math.log2(k) if k > 1 else 0.0
        norm_entropy = entropy / max_entropy if max_entropy > 0.0 else 0.0
        per_level.append(
            LevelAudit(
                level=lvl,
                codebook_size=k,
                used_codes=used,
                dead_codes=dead,
                utilization=util,
                entropy_bits=entropy,
                max_entropy_bits=max_entropy,
                normalized_entropy=norm_entropy,
            )
        )
    mean_util = sum(lvl.utilization for lvl in per_level) / levels

    # 3. Per-prefix-length metrics (1..L)
    per_prefix: list[PrefixAudit] = []
    for p_len in range(1, levels + 1):
        if p_len == levels:
            unique_p = unique_base_codes
            max_b = max_bucket_size
            med_b = _median_from_histogram(bucket_size_histogram, unique_base_codes)
        elif p_len == 1:
            bucket_sizes = list(level_counters[0].values())
            unique_p = len(bucket_sizes)
            max_b = max(bucket_sizes)
            med_b = float(statistics.median(bucket_sizes))
        else:
            prefix_counts = Counter(map(operator.itemgetter(*range(p_len)), codes))
            bucket_sizes = list(prefix_counts.values())
            unique_p = len(bucket_sizes)
            max_b = max(bucket_sizes)
            med_b = float(statistics.median(bucket_sizes))
        imbalance = max_b / med_b if med_b > 0.0 else 1.0
        per_prefix.append(
            PrefixAudit(
                prefix_len=p_len,
                unique_prefixes=unique_p,
                max_bucket=max_b,
                median_bucket=med_b,
                imbalance=imbalance,
            )
        )

    # 4. Exact ID-space size, coverage, and uniform unconstrained invalid rate
    id_space_size = math.prod(resolved_sizes)
    catalog_coverage = _safe_ratio(unique_base_codes, id_space_size)
    exact_uniform_invalid = 1.0 - catalog_coverage

    findings = _generate_audit_findings(
        n_items=n_items,
        levels=levels,
        codebook_sizes=resolved_sizes,
        codebook_inferred=inferred,
        collision_count=collision_count,
        collision_rate=collision_rate,
        colliding_items=colliding_items,
        colliding_item_rate=colliding_item_rate,
        max_bucket_size=max_bucket_size,
        min_suffix_alphabet_size=min_suffix_alphabet_size,
        per_level=per_level,
        per_prefix=per_prefix,
        catalog_coverage=catalog_coverage,
        exact_uniform_unconstrained_invalid_rate=exact_uniform_invalid,
    )

    collision_inspection: CollisionInspection | None = None
    if validated_show is not None:
        collision_inspection = _inspect_collisions_with_counts(
            catalog,
            base_counts,
            limit=validated_show,
            max_item_ids_per_bucket=validated_cap,
        )

    return AuditReport(
        source=catalog.source,
        n_items=n_items,
        levels=levels,
        codebook_sizes=resolved_sizes,
        codebook_size_source=size_source,
        codebook_inferred=inferred,
        unique_base_codes=unique_base_codes,
        collision_count=collision_count,
        collision_rate=collision_rate,
        colliding_items=colliding_items,
        colliding_item_rate=colliding_item_rate,
        max_bucket_size=max_bucket_size,
        bucket_size_histogram=bucket_size_histogram,
        items_needing_suffix=items_needing_suffix,
        min_suffix_alphabet_size=min_suffix_alphabet_size,
        per_level=per_level,
        mean_codebook_utilization=mean_util,
        per_prefix=per_prefix,
        id_space_size=id_space_size,
        id_space_size_str=str(id_space_size),
        catalog_coverage=catalog_coverage,
        exact_uniform_unconstrained_invalid_rate=exact_uniform_invalid,
        trie_constrained_invalid_rate=0.0,
        metrics_mode="exact",
        findings=findings,
        runtime_ms=round(runtime_ms, 2),
        collision_inspection=collision_inspection,
    )


@dataclass(frozen=True)
class FileSummary:
    """Short audit summary of one full SID file in a comparison."""

    source: str
    n_items: int
    levels: int
    unique_base_codes: int
    collision_count: int
    collision_rate: float


@dataclass(frozen=True)
class PrefixAri:
    """Adjusted Rand Index at a given prefix length."""

    prefix_len: int
    ari: float


@dataclass(frozen=True)
class PairRetention:
    """Co-membership pair retention computed in O(n) from contingency counts."""

    pairs_before: int
    pairs_after: int
    pairs_both: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class CompareReport:
    """Comparison report between two pre-computed SID assignments."""

    before: FileSummary
    after: FileSummary
    only_in_before: int
    only_in_after: int
    common_items: int
    prefix_ari: list[PrefixAri]
    full_code_ari: float
    exact_full_code_matches: int
    exact_full_code_match_rate: float
    exact_prefix1_matches: int
    exact_prefix1_match_rate: float
    pair_retention_prefix1: PairRetention
    pair_retention_full: PairRetention
    interpretation: str
    exact_match_caveat: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summarize_catalog(catalog: SidCatalog) -> FileSummary:
    unique = len(set(catalog.codes))
    n = catalog.n_items
    collisions = n - unique
    return FileSummary(
        source=catalog.source,
        n_items=n,
        levels=catalog.levels,
        unique_base_codes=unique,
        collision_count=collisions,
        collision_rate=collisions / n,
    )


def _sum_comb2_counts(counts: Counter[Any], n: int) -> int:
    if len(counts) == n:
        return 0
    return sum(c * (c - 1) for c in counts.values() if c > 1) // 2


def _ari_from_pair_counts(
    pairs_a: int,
    pairs_b: int,
    pairs_both: int,
    n: int,
) -> float:
    if n == 1:
        return 1.0
    total_pairs = _comb2(n)
    expected_index = (pairs_a * pairs_b) / total_pairs
    max_index = 0.5 * (pairs_a + pairs_b)
    denom = max_index - expected_index
    if denom == 0.0:
        return 1.0
    return (pairs_both - expected_index) / denom


def _pair_retention_from_counts(
    pairs_before: int,
    pairs_after: int,
    pairs_both: int,
) -> PairRetention:
    precision = (pairs_both / pairs_after) if pairs_after > 0 else None
    recall = (pairs_both / pairs_before) if pairs_before > 0 else None
    if precision is None or recall is None:
        f1: float | None = None
    elif precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = (2.0 * precision * recall) / (precision + recall)
    return PairRetention(
        pairs_before=pairs_before,
        pairs_after=pairs_after,
        pairs_both=pairs_both,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _partition_pair_counts(
    labels_a: Sequence[Hashable],
    labels_b: Sequence[Hashable],
    n: int,
) -> tuple[int, int, int, int, int]:
    row_sums = Counter(labels_a)
    col_sums = Counter(labels_b)
    pairs_a = _sum_comb2_counts(row_sums, n)
    pairs_b = _sum_comb2_counts(col_sums, n)
    if pairs_a == 0 or pairs_b == 0:
        pairs_both = 0
    else:
        contingency = Counter(zip(labels_a, labels_b))
        pairs_both = _sum_comb2_counts(contingency, n)
    return pairs_a, pairs_b, pairs_both, len(row_sums), len(col_sums)


def compute_pair_retention(
    labels_before: Sequence[Hashable],
    labels_after: Sequence[Hashable],
) -> PairRetention:
    """Compute co-membership pair retention in O(n) from contingency counts."""
    n = len(labels_before)
    if n != len(labels_after):
        raise ValueError(
            f"Label sequences must have equal length, got {n} and {len(labels_after)}."
        )
    pairs_before, pairs_after, pairs_both, _, _ = _partition_pair_counts(
        labels_before, labels_after, n
    )
    return _pair_retention_from_counts(pairs_before, pairs_after, pairs_both)


def compare_sids(
    before: SidCatalog,
    after: SidCatalog,
    *,
    runtime_ms: float = 0.0,
) -> CompareReport:
    """Compare two pre-computed SidCatalogs on their common item IDs."""
    if before.item_ids == after.item_ids:
        before_common = before.codes
        after_common = after.codes
        n_common = len(before_common)
        only_in_before = 0
        only_in_after = 0
    else:
        after_map = dict(zip(after.item_ids, after.codes))
        raw_after = list(map(after_map.get, before.item_ids))
        after_common = list(filter(None, raw_after))
        n_common = len(after_common)
        if n_common == len(before.item_ids):
            before_common = before.codes
        else:
            before_common = list(itertools.compress(before.codes, raw_after))
        only_in_before = len(before.item_ids) - n_common
        only_in_after = len(after_map) - n_common

    if n_common == 0:
        raise ValueError(
            f"Zero common item IDs between '{before.source}' ({before.n_items} items) "
            f"and '{after.source}' ({after.n_items} items)."
        )

    before_levels = before.levels
    after_levels = after.levels
    min_levels = min(before_levels, after_levels)

    # Prefix length 1 (level 0): shared between prefix_ari[0], pair_retention_prefix1,
    # and exact_prefix1_matches without allocating 1-element prefix tuples.
    b_p1 = list(map(operator.itemgetter(0), before_common))
    a_p1 = list(map(operator.itemgetter(0), after_common))
    p1_a, p1_b, p1_both, unique_b_p1, unique_a_p1 = _partition_pair_counts(
        b_p1, a_p1, n_common
    )
    prefix_ari = [
        PrefixAri(
            prefix_len=1,
            ari=_ari_from_pair_counts(p1_a, p1_b, p1_both, n_common),
        )
    ]
    pair_ret_p1 = _pair_retention_from_counts(p1_a, p1_b, p1_both)
    exact_prefix1_matches = sum(map(operator.eq, b_p1, a_p1))
    del b_p1, a_p1

    # Intermediate prefixes (2 .. min_levels - 1)
    for p_len in range(2, min_levels):
        getter = operator.itemgetter(*range(p_len))
        b_p = list(map(getter, before_common))
        a_p = list(map(getter, after_common))
        pa, pb, pboth, _, _ = _partition_pair_counts(b_p, a_p, n_common)
        prefix_ari.append(
            PrefixAri(
                prefix_len=p_len,
                ari=_ari_from_pair_counts(pa, pb, pboth, n_common),
            )
        )
        del b_p, a_p

    # Full-code ARI & pair retention (reused for prefix_ari[-1] when levels match)
    if before_levels == after_levels:
        if min_levels == 1:
            full_code_ari = prefix_ari[0].ari
            pair_ret_full = pair_ret_p1
            exact_full_matches = exact_prefix1_matches
            unique_b_common = unique_b_p1
            unique_a_common = unique_a_p1
        else:
            full_a, full_b, full_both, unique_b_common, unique_a_common = (
                _partition_pair_counts(before_common, after_common, n_common)
            )
            full_code_ari = _ari_from_pair_counts(full_a, full_b, full_both, n_common)
            prefix_ari.append(PrefixAri(prefix_len=min_levels, ari=full_code_ari))
            pair_ret_full = _pair_retention_from_counts(full_a, full_b, full_both)
            exact_full_matches = sum(map(operator.eq, before_common, after_common))
    else:
        if min_levels >= 2:
            getter = operator.itemgetter(*range(min_levels))
            b_p = (
                before_common
                if before_levels == min_levels
                else list(map(getter, before_common))
            )
            a_p = (
                after_common
                if after_levels == min_levels
                else list(map(getter, after_common))
            )
            pa, pb, pboth, _, _ = _partition_pair_counts(b_p, a_p, n_common)
            prefix_ari.append(
                PrefixAri(
                    prefix_len=min_levels,
                    ari=_ari_from_pair_counts(pa, pb, pboth, n_common),
                )
            )
            del b_p, a_p
        full_a, full_b, full_both, unique_b_common, unique_a_common = (
            _partition_pair_counts(before_common, after_common, n_common)
        )
        full_code_ari = _ari_from_pair_counts(full_a, full_b, full_both, n_common)
        pair_ret_full = _pair_retention_from_counts(full_a, full_b, full_both)
        exact_full_matches = sum(map(operator.eq, before_common, after_common))

    if only_in_before == 0:
        n_b = before.n_items
        coll_b = n_b - unique_b_common
        before_summary = FileSummary(
            source=before.source,
            n_items=n_b,
            levels=before_levels,
            unique_base_codes=unique_b_common,
            collision_count=coll_b,
            collision_rate=coll_b / n_b,
        )
    else:
        before_summary = _summarize_catalog(before)

    if only_in_after == 0:
        n_a = after.n_items
        coll_a = n_a - unique_a_common
        after_summary = FileSummary(
            source=after.source,
            n_items=n_a,
            levels=after_levels,
            unique_base_codes=unique_a_common,
            collision_count=coll_a,
            collision_rate=coll_a / n_a,
        )
    else:
        after_summary = _summarize_catalog(after)

    return CompareReport(
        before=before_summary,
        after=after_summary,
        only_in_before=only_in_before,
        only_in_after=only_in_after,
        common_items=n_common,
        prefix_ari=prefix_ari,
        full_code_ari=full_code_ari,
        exact_full_code_matches=exact_full_matches,
        exact_full_code_match_rate=exact_full_matches / n_common,
        exact_prefix1_matches=exact_prefix1_matches,
        exact_prefix1_match_rate=exact_prefix1_matches / n_common,
        pair_retention_prefix1=pair_ret_p1,
        pair_retention_full=pair_ret_full,
        interpretation=(
            "ARI 1.0 = identical item partition; ~0.0 = chance-level agreement "
            "(negative = less agreement than chance)."
        ),
        exact_match_caveat=(
            "Code labels are arbitrary: a relabeled identical partition has 0.0% "
            "exact match and ARI 1.0. Use ARI (not exact match) to measure partition stability."
        ),
        runtime_ms=round(runtime_ms, 2),
    )
