"""Deterministic collision-suffix repair for pre-computed semantic IDs."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .sidfiles import SidCatalog, load_sids, validate_jsonl_path, write_sids_jsonl

ORDERING_NOTE = (
    "Within each base-code bucket, suffix tokens (0, 1, 2, ...) are assigned "
    "by sorting item IDs lexicographically. This ordering is deterministic and "
    "invariant to input row order, but semantically arbitrary."
)

HONESTY_CAVEAT = (
    "Suffix repair guarantees unique IDs only (post-repair uniqueness = 1.0). "
    "It does not fix semantic crowding, the appended suffix token is "
    "semantically arbitrary and hard to predict from a query, and no "
    "downstream retrieval quality (Recall/NDCG/MRR) is claimed."
)


@dataclass(frozen=True)
class RepairReport:
    """Exact cost report for deterministic collision-suffix repair."""

    source: str
    output_path: str
    n_items: int
    levels_before: int
    levels_after: int
    unique_base_codes: int
    pre_repair_collision_count: int
    pre_repair_collision_rate: float
    colliding_buckets: int
    max_bucket_size: int
    suffix_vocab_size: int
    items_needing_nonzero_suffix: int
    colliding_items: int
    colliding_item_fraction: float
    extra_tokens_total: int
    unique_repaired_codes: int
    post_repair_uniqueness: float
    ordering_note: str
    honesty_caveat: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_repair_output_path(
    input_path: str | Path,
    output_path: str | Path,
    *,
    force: bool = False,
) -> Path:
    """Validate --out extension and overwrite rules before loading input."""
    out_p = validate_jsonl_path(output_path, flag="--out")
    in_p = Path(input_path)

    same_target = False
    try:
        if in_p.exists() and out_p.exists() and os.path.samefile(in_p, out_p):
            same_target = True
    except OSError:
        pass
    if same_target or in_p.resolve() == out_p.resolve():
        raise ValueError(
            f"Refusing to overwrite input file '{in_p}' with --out '{out_p}'."
        )

    if out_p.exists():
        if out_p.is_dir():
            raise ValueError(f"Output path is a directory: '{out_p}'.")
        if not force:
            raise ValueError(
                f"Output file already exists: '{out_p}'. Pass --force to overwrite."
            )

    return out_p


def repair_sids(
    catalog: SidCatalog,
    *,
    output_path: str = "",
    runtime_ms: float = 0.0,
) -> tuple[SidCatalog, RepairReport]:
    """Append one deterministic 0-based suffix token per item to guarantee uniqueness.

    Items are ordered deterministically by item ID so both the suffix assigned
    within each base-code bucket and the emitted row order are independent of
    input row order. Every item receives a consistent length ``L + 1`` code.
    """
    if catalog.n_items == 0:
        raise ValueError("Cannot repair an empty SidCatalog.")

    ordered_pairs = sorted(
        zip(catalog.item_ids, catalog.codes),
        key=lambda pair: pair[0],
    )

    seen_counts: dict[tuple[int, ...], int] = {}
    repaired_ids: list[str] = []
    repaired_codes: list[tuple[int, ...]] = []
    items_needing_nonzero_suffix = 0

    for item_id, base_code in ordered_pairs:
        suffix = seen_counts.get(base_code, 0)
        seen_counts[base_code] = suffix + 1
        if suffix > 0:
            items_needing_nonzero_suffix += 1
        repaired_ids.append(item_id)
        repaired_codes.append((*base_code, suffix))

    n_items = catalog.n_items
    levels_before = catalog.levels
    levels_after = levels_before + 1
    unique_base_codes = len(seen_counts)
    pre_repair_collision_count = n_items - unique_base_codes
    pre_repair_collision_rate = pre_repair_collision_count / n_items
    colliding_buckets = sum(1 for c in seen_counts.values() if c >= 2)
    max_bucket_size = max(seen_counts.values())
    suffix_vocab_size = max_bucket_size
    colliding_items = sum(c for c in seen_counts.values() if c >= 2)
    colliding_item_fraction = colliding_items / n_items
    extra_tokens_total = n_items

    unique_repaired_codes = len(set(repaired_codes))
    post_repair_uniqueness = unique_repaired_codes / n_items
    if unique_repaired_codes != n_items or post_repair_uniqueness != 1.0:
        raise RuntimeError(
            f"Post-repair uniqueness verification failed: "
            f"{unique_repaired_codes}/{n_items} unique codes."
        )

    out_source = f"jsonl:{Path(output_path).name}" if output_path else catalog.source
    repaired_catalog = SidCatalog(
        item_ids=repaired_ids,
        codes=repaired_codes,
        source=out_source,
        has_explicit_ids=catalog.has_explicit_ids,
    )
    report = RepairReport(
        source=catalog.source,
        output_path=output_path,
        n_items=n_items,
        levels_before=levels_before,
        levels_after=levels_after,
        unique_base_codes=unique_base_codes,
        pre_repair_collision_count=pre_repair_collision_count,
        pre_repair_collision_rate=pre_repair_collision_rate,
        colliding_buckets=colliding_buckets,
        max_bucket_size=max_bucket_size,
        suffix_vocab_size=suffix_vocab_size,
        items_needing_nonzero_suffix=items_needing_nonzero_suffix,
        colliding_items=colliding_items,
        colliding_item_fraction=colliding_item_fraction,
        extra_tokens_total=extra_tokens_total,
        unique_repaired_codes=unique_repaired_codes,
        post_repair_uniqueness=post_repair_uniqueness,
        ordering_note=ORDERING_NOTE,
        honesty_caveat=HONESTY_CAVEAT,
        runtime_ms=round(runtime_ms, 2),
    )
    return repaired_catalog, report


def repair_sid_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    force: bool = False,
    ids_path: str | Path | None = None,
) -> RepairReport:
    """Validate paths, load SIDs, append deterministic suffixes, and write JSONL."""
    t0 = time.perf_counter()
    out_p = validate_repair_output_path(input_path, output_path, force=force)
    catalog = load_sids(input_path, ids_path=ids_path)
    repaired_catalog, report = repair_sids(catalog, output_path=str(out_p))
    write_sids_jsonl(
        repaired_catalog.item_ids,
        repaired_catalog.codes,
        out_p,
        flag="--out",
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return replace(report, runtime_ms=elapsed_ms)
