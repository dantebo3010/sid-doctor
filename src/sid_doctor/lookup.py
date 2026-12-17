"""Exact prefix lookup for pre-computed semantic ID catalogs."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from .sidfiles import SidCatalog, load_sids

DEFAULT_LOOKUP_LIMIT = 100
MAX_LOOKUP_LIMIT = 10_000
LOOKUP_HONESTY_CAVEAT = (
    "Exact prefix lookup from the input SID file only (no semantic similarity "
    "or downstream retrieval quality claim). Prefix sharing reflects discrete "
    "code structure only; for Product Quantization (PQ) codes, prefixes come "
    "from independent subspaces rather than coarse-to-fine hierarchies, and "
    "lookup cannot determine which tokenizer produced the file. Item IDs come "
    "directly from your local input."
)


@dataclass(frozen=True)
class LookupMatch:
    """One catalog item matching a queried semantic ID prefix."""

    item_id: str
    code: list[int]


@dataclass(frozen=True)
class LookupReport:
    """Exact prefix lookup result computed strictly from a SidCatalog."""

    source: str
    n_items: int
    levels: int
    mode: str  # "prefix" or "item"
    prefix: list[int]
    prefix_len: int
    query_item_id: str | None
    query_item_code: list[int] | None
    total_matches: int
    shown: int
    omitted: int
    limit: int
    unique_full_codes: int
    catalog_share: float
    item_id_sort_order: str
    matches: list[LookupMatch]
    honesty_caveat: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_lookup_limit(
    limit: int,
    *,
    max_limit: int = MAX_LOOKUP_LIMIT,
) -> int:
    """Validate the maximum number of matched items to return."""
    if isinstance(max_limit, bool) or not isinstance(max_limit, int) or max_limit < 1:
        raise ValueError(
            f"max_limit must be a positive integer, got {max_limit!r}."
        )
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(
            f"limit must be a positive integer in [1, {max_limit}], got {limit!r}."
        )
    if limit < 1 or limit > max_limit:
        raise ValueError(
            f"limit must be an integer in [1, {max_limit}], got {limit}."
        )
    return limit


def validate_prefix_len(
    prefix_len: int,
    *,
    levels: int | None = None,
) -> int:
    """Validate --prefix-len / prefix_len as a positive integer (and <= levels if given)."""
    if levels is not None and (
        isinstance(levels, bool) or not isinstance(levels, int) or levels < 1
    ):
        raise ValueError(f"levels must be a positive integer, got {levels!r}.")
    if isinstance(prefix_len, bool) or not isinstance(prefix_len, int):
        raise ValueError(
            f"prefix_len must be a positive integer, got {prefix_len!r}."
        )
    if prefix_len < 1:
        raise ValueError(f"prefix_len must be >= 1, got {prefix_len}.")
    if levels is not None and prefix_len > levels:
        raise ValueError(
            f"prefix_len must be in [1, {levels}], got {prefix_len}."
        )
    return prefix_len


def parse_prefix_arg(raw: str) -> tuple[int, ...]:
    """Parse a CLI --prefix comma-separated non-negative integer string."""
    if not isinstance(raw, str):
        raise ValueError(
            f"--prefix must be a comma-separated string of non-negative integers, got {raw!r}."
        )
    text = raw.strip()
    if not text:
        raise ValueError(
            "--prefix must be a non-empty comma-separated list of non-negative integers (e.g. 0,1)."
        )
    tokens: list[int] = []
    for idx, part in enumerate(text.split(",")):
        token = part.strip()
        if not token:
            raise ValueError(
                f"Empty token at position {idx} in --prefix {raw!r}; expected comma-separated non-negative integers."
            )
        if token.startswith("-"):
            rest = token[1:]
            if rest.isascii() and rest.isdigit():
                raise ValueError(
                    f"Negative token {token!r} is not allowed in --prefix {raw!r}."
                )
            raise ValueError(
                f"Invalid token {token!r} in --prefix {raw!r}; expected non-negative integer."
            )
        if not (token.isascii() and token.isdigit()):
            raise ValueError(
                f"Invalid token {token!r} in --prefix {raw!r}; expected non-negative integer."
            )
        tokens.append(int(token))
    return tuple(tokens)


def validate_prefix(
    prefix: Sequence[int],
    *,
    levels: int | None = None,
) -> tuple[int, ...]:
    """Validate a sequence of non-negative integer prefix tokens."""
    if levels is not None and (
        isinstance(levels, bool) or not isinstance(levels, int) or levels < 1
    ):
        raise ValueError(f"levels must be a positive integer, got {levels!r}.")
    if isinstance(prefix, (str, bytes)) or not isinstance(prefix, Sequence):
        raise ValueError(
            f"prefix must be a non-empty sequence of non-negative integers, got {type(prefix).__name__}."
        )
    if len(prefix) == 0:
        raise ValueError("prefix must be non-empty (at least 1 token).")
    tokens: list[int] = []
    for idx, tok in enumerate(prefix):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(
                f"prefix token at index {idx} must be a non-negative integer, got {tok!r}."
            )
        if tok < 0:
            raise ValueError(
                f"Negative prefix token {tok} at index {idx} is not allowed."
            )
        tokens.append(tok)
    if levels is not None and len(tokens) > levels:
        raise ValueError(
            f"prefix length {len(tokens)} exceeds catalog levels ({levels})."
        )
    return tuple(tokens)


def lookup_prefix(
    catalog: SidCatalog,
    *,
    prefix: Sequence[int] | None = None,
    item_id: str | None = None,
    prefix_len: int | None = None,
    limit: int = DEFAULT_LOOKUP_LIMIT,
    runtime_ms: float = 0.0,
) -> LookupReport:
    """Look up all items in a SidCatalog matching a prefix or an item's prefix."""
    if not isinstance(catalog, SidCatalog):
        raise ValueError(
            f"catalog must be a SidCatalog, got {type(catalog).__name__}."
        )
    if catalog.n_items == 0 or catalog.levels < 1:
        raise ValueError("Cannot run prefix lookup on an empty SidCatalog.")
    if len(catalog.item_ids) != len(catalog.codes):
        raise ValueError(
            f"Malformed SidCatalog: item_ids length ({len(catalog.item_ids)}) "
            f"does not match codes length ({len(catalog.codes)})."
        )
    if any(len(code) != catalog.levels for code in catalog.codes):
        raise ValueError(
            f"Malformed SidCatalog: all codes must have uniform length {catalog.levels}."
        )

    validated_limit = validate_lookup_limit(limit)
    if (
        isinstance(runtime_ms, bool)
        or not isinstance(runtime_ms, (int, float))
        or not math.isfinite(runtime_ms)
        or runtime_ms < 0.0
    ):
        raise ValueError(
            f"runtime_ms must be a finite non-negative number, got {runtime_ms!r}."
        )

    has_prefix = prefix is not None
    has_item = item_id is not None
    if has_prefix and has_item:
        raise ValueError("Specify exactly one of prefix or item_id, not both.")
    if not has_prefix and not has_item:
        raise ValueError("Specify exactly one of prefix or item_id.")

    if has_prefix:
        if prefix_len is not None:
            raise ValueError("prefix_len is only valid with item_id, not prefix.")
        assert prefix is not None
        resolved_prefix = validate_prefix(prefix, levels=catalog.levels)
        resolved_prefix_len = len(resolved_prefix)
        mode = "prefix"
        query_item_id: str | None = None
        query_item_code: list[int] | None = None
    else:
        assert item_id is not None
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(
                f"item_id must be a non-empty string, got {item_id!r}."
            )
        if prefix_len is None:
            resolved_prefix_len = catalog.levels - 1 if catalog.levels >= 2 else 1
        else:
            resolved_prefix_len = validate_prefix_len(
                prefix_len, levels=catalog.levels
            )

        matched_code: tuple[int, ...] | None = None
        for cid, code in zip(catalog.item_ids, catalog.codes):
            if cid == item_id:
                matched_code = code
                break
        if matched_code is None:
            raise ValueError(
                f"Item ID {item_id!r} not found in catalog '{catalog.source}'."
            )
        resolved_prefix = matched_code[:resolved_prefix_len]
        mode = "item"
        query_item_id = item_id
        query_item_code = list(matched_code)

    matched: list[tuple[str, tuple[int, ...]]] = [
        (cid, code)
        for cid, code in zip(catalog.item_ids, catalog.codes)
        if code[:resolved_prefix_len] == resolved_prefix
    ]
    matched.sort(key=lambda pair: pair[0])

    total_matches = len(matched)
    unique_full_codes = len({code for _, code in matched})
    catalog_share = total_matches / catalog.n_items
    shown_pairs = matched[:validated_limit]
    shown = len(shown_pairs)
    omitted = total_matches - shown
    matches = [
        LookupMatch(item_id=cid, code=list(code)) for cid, code in shown_pairs
    ]

    return LookupReport(
        source=catalog.source,
        n_items=catalog.n_items,
        levels=catalog.levels,
        mode=mode,
        prefix=list(resolved_prefix),
        prefix_len=resolved_prefix_len,
        query_item_id=query_item_id,
        query_item_code=query_item_code,
        total_matches=total_matches,
        shown=shown,
        omitted=omitted,
        limit=validated_limit,
        unique_full_codes=unique_full_codes,
        catalog_share=catalog_share,
        item_id_sort_order="lexicographical",
        matches=matches,
        honesty_caveat=LOOKUP_HONESTY_CAVEAT,
        runtime_ms=float(runtime_ms),
    )


def lookup_file(
    sid_path: str | Path,
    *,
    prefix: Sequence[int] | None = None,
    item_id: str | None = None,
    prefix_len: int | None = None,
    ids_path: str | Path | None = None,
    limit: int = DEFAULT_LOOKUP_LIMIT,
) -> LookupReport:
    """Load a SID file and run exact prefix lookup, validating arguments before IO."""
    validated_limit = validate_lookup_limit(limit)

    has_prefix = prefix is not None
    has_item = item_id is not None
    if has_prefix and has_item:
        raise ValueError("Specify exactly one of prefix or item_id, not both.")
    if not has_prefix and not has_item:
        raise ValueError("Specify exactly one of prefix or item_id.")

    if has_prefix:
        if prefix_len is not None:
            raise ValueError("prefix_len is only valid with item_id, not prefix.")
        assert prefix is not None
        validated_prefix: tuple[int, ...] | None = validate_prefix(prefix)
        validated_prefix_len: int | None = None
    else:
        assert item_id is not None
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(
                f"item_id must be a non-empty string, got {item_id!r}."
            )
        validated_prefix = None
        validated_prefix_len = (
            validate_prefix_len(prefix_len) if prefix_len is not None else None
        )

    t0 = time.perf_counter()
    catalog = load_sids(sid_path, ids_path=ids_path)
    report = lookup_prefix(
        catalog,
        prefix=validated_prefix,
        item_id=item_id,
        prefix_len=validated_prefix_len,
        limit=validated_limit,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return replace(report, runtime_ms=elapsed_ms)
