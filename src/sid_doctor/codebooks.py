"""Versioned codebook export, strict loading, and encoding of new embeddings."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .data import MAX_DIM, MAX_ITEMS, Dataset, apply_item_ids, load_embeddings, load_item_ids
from .sidfiles import SidCatalog, validate_jsonl_path, write_sids_jsonl
from .tokenizer import TokenizationResult, subspace_slices
from .trie import MAX_TRIE_LEVELS

CODEBOOKS_FORMAT = "sid-doctor.codebooks"
CODEBOOKS_FORMAT_VERSION = 1
SUPPORTED_CODEBOOK_TOKENIZERS: tuple[str, ...] = ("rkmeans", "pq")

MAX_CODEBOOK_LEVELS = MAX_TRIE_LEVELS
MAX_CODEBOOK_DIM = MAX_DIM
MAX_CODEBOOK_SIZE = MAX_ITEMS
MAX_CODEBOOK_VALUES = 10_000_000

CODEBOOKS_HONESTY_CAVEAT = (
    "Encoded semantic IDs are base codes only (length L, no collision-"
    "disambiguation suffix) because suffixes depend on the full catalog; "
    "merge with any existing catalog and run `sid-doctor audit` / "
    "`sid-doctor repair` after merging. Collision counts reported here are "
    "within the encoded batch only and do not measure collisions against an "
    "existing catalog. New embeddings must come from the same embedding model "
    "and preprocessing pipeline used to fit the codebooks (only vector "
    "dimension is verified). For balanced RK-Means, nearest-centroid encoding "
    "does not enforce training-time capacity constraints (ceil(n/k)) and may "
    "differ from training assignments. For unbalanced RK-Means and PQ, if "
    "Lloyd iterations stopped at max_iter before assignments stabilized, "
    "centroids were updated after the final training assignments, so "
    "nearest-centroid encoding of training embeddings may also differ from "
    "fitted training base codes. No downstream retrieval quality "
    "(Recall/NDCG/MRR) is claimed; codebooks and embeddings are processed in "
    "memory."
)

_RKMEANS_ARTIFACT_KEYS = frozenset(
    {
        "format",
        "version",
        "tokenizer",
        "levels",
        "codebook_size",
        "dim",
        "balanced",
        "codebooks",
    }
)
_PQ_ARTIFACT_KEYS = frozenset(
    {
        "format",
        "version",
        "tokenizer",
        "levels",
        "codebook_size",
        "dim",
        "codebooks",
    }
)


@dataclass(frozen=True)
class CodebookModel:
    """Validated RK-Means or Product Quantization codebook artifact."""

    tokenizer: str
    levels: int
    codebook_size: int
    dim: int
    codebooks: list[list[list[float]]]
    balanced: bool = False
    source: str = ""


@dataclass(frozen=True)
class EncodeReport:
    """Summary report for encoding embeddings with exported codebooks."""

    codebooks_source: str
    embeddings_source: str
    output_path: str
    tokenizer: str
    balanced: bool
    dim: int
    levels: int
    codebook_size: int
    n_items: int
    batch_unique_codes: int
    batch_collision_count: int
    batch_collision_rate: float
    code_type: str
    collision_scope: str
    honesty_caveat: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sq_dist(a: list[float], b: list[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        d = x - y
        total += d * d
    return total


def _require_strict_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Field {field_name!r} must be an integer, got {type(value).__name__} ({value!r})."
        )
    return value


def _require_strict_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"Field {field_name!r} must be a boolean, got {type(value).__name__} ({value!r})."
        )
    return value


def _require_finite_number(value: Any, *, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Centroid coordinate must be a finite number, got "
            f"{type(value).__name__} ({value!r}) ({context})."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(
            f"Non-finite centroid coordinate {value!r} is not allowed ({context})."
        )
    return fval


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(
                f"Duplicate JSON object key {key!r} in codebooks artifact."
            )
        obj[key] = value
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(
        f"Non-finite JSON constant {token!r} is not allowed in codebooks artifact."
    )


def _expected_centroid_widths(tokenizer: str, dim: int, levels: int) -> list[int]:
    if tokenizer == "rkmeans":
        return [dim] * levels
    if tokenizer == "pq":
        return [end - start for start, end in subspace_slices(dim, levels)]
    raise ValueError(
        f"Unsupported codebook tokenizer {tokenizer!r}; expected one of: "
        f"{', '.join(SUPPORTED_CODEBOOK_TOKENIZERS)}."
    )


def _validate_codebooks_structure(
    *,
    tokenizer: Any,
    levels: Any,
    codebook_size: Any,
    dim: Any,
    balanced: Any,
    codebooks: Any,
) -> tuple[str, int, int, int, bool, list[list[list[float]]]]:
    if not isinstance(tokenizer, str) or tokenizer not in SUPPORTED_CODEBOOK_TOKENIZERS:
        raise ValueError(
            f"Unsupported codebook tokenizer {tokenizer!r}; expected one of: "
            f"{', '.join(SUPPORTED_CODEBOOK_TOKENIZERS)}."
        )

    v_levels = _require_strict_int(levels, field_name="levels")
    if v_levels < 1 or v_levels > MAX_CODEBOOK_LEVELS:
        raise ValueError(
            f"Field 'levels' must be in [1, {MAX_CODEBOOK_LEVELS}], got {v_levels}."
        )

    v_k = _require_strict_int(codebook_size, field_name="codebook_size")
    if v_k < 2 or v_k > MAX_CODEBOOK_SIZE:
        raise ValueError(
            f"Field 'codebook_size' must be in [2, {MAX_CODEBOOK_SIZE}], got {v_k}."
        )

    v_dim = _require_strict_int(dim, field_name="dim")
    if v_dim < 1 or v_dim > MAX_CODEBOOK_DIM:
        raise ValueError(
            f"Field 'dim' must be in [1, {MAX_CODEBOOK_DIM}], got {v_dim}."
        )

    v_balanced = _require_strict_bool(balanced, field_name="balanced")
    if tokenizer == "pq" and v_balanced:
        raise ValueError(
            "PQ codebooks cannot have balanced=True "
            "(ProductQuantizationTokenizer does not support balanced assignment)."
        )

    expected_widths = _expected_centroid_widths(tokenizer, v_dim, v_levels)
    total_values = sum(w * v_k for w in expected_widths)
    if total_values > MAX_CODEBOOK_VALUES:
        raise ValueError(
            f"Codebooks total float count ({total_values}) exceeds safety cap "
            f"MAX_CODEBOOK_VALUES={MAX_CODEBOOK_VALUES}."
        )

    if not isinstance(codebooks, list):
        raise ValueError(
            f"Field 'codebooks' must be a list of levels, got {type(codebooks).__name__}."
        )
    if len(codebooks) != v_levels:
        raise ValueError(
            f"Codebooks level count mismatch: expected {v_levels}, got {len(codebooks)}."
        )

    validated_codebooks: list[list[list[float]]] = []
    for lvl, (raw_level, expected_width) in enumerate(zip(codebooks, expected_widths)):
        if not isinstance(raw_level, list):
            raise ValueError(
                f"Codebook at level {lvl} must be a list of centroids, "
                f"got {type(raw_level).__name__}."
            )
        if len(raw_level) != v_k:
            raise ValueError(
                f"Codebook at level {lvl} has {len(raw_level)} centroids, "
                f"expected codebook_size={v_k}."
            )
        validated_level: list[list[float]] = []
        for c_idx, raw_centroid in enumerate(raw_level):
            if not isinstance(raw_centroid, list):
                raise ValueError(
                    f"Centroid {c_idx} at level {lvl} must be a list of floats, "
                    f"got {type(raw_centroid).__name__}."
                )
            if len(raw_centroid) != expected_width:
                raise ValueError(
                    f"Centroid {c_idx} at level {lvl} has width {len(raw_centroid)}, "
                    f"expected {expected_width} for tokenizer={tokenizer!r}, dim={v_dim}, levels={v_levels}."
                )
            validated_level.append(
                [
                    _require_finite_number(
                        val, context=f"level {lvl}, centroid {c_idx}, dim {d_idx}"
                    )
                    for d_idx, val in enumerate(raw_centroid)
                ]
            )
        validated_codebooks.append(validated_level)

    return tokenizer, v_levels, v_k, v_dim, v_balanced, validated_codebooks


def codebooks_from_result(result: TokenizationResult) -> CodebookModel:
    """Extract and validate a portable CodebookModel from a TokenizationResult."""
    if not isinstance(result, TokenizationResult):
        raise ValueError(
            f"Expected TokenizationResult instance, got {type(result).__name__}."
        )
    if result.tokenizer not in SUPPORTED_CODEBOOK_TOKENIZERS:
        raise ValueError(
            f"Cannot export codebooks for tokenizer {result.tokenizer!r}; "
            f"only {', '.join(SUPPORTED_CODEBOOK_TOKENIZERS)} produce codebooks."
        )
    if not result.codebooks:
        raise ValueError("Cannot export empty codebooks from TokenizationResult.")

    if not isinstance(result.codebooks, list) or not all(
        isinstance(lvl, list) and lvl and isinstance(lvl[0], list)
        for lvl in result.codebooks
    ):
        raise ValueError(
            "TokenizationResult.codebooks must be a non-empty list of non-empty centroid lists."
        )

    if result.tokenizer == "rkmeans":
        dim = len(result.codebooks[0][0])
    else:
        dim = sum(len(lvl[0]) for lvl in result.codebooks)

    tokenizer, levels, codebook_size, v_dim, balanced, validated_cbs = (
        _validate_codebooks_structure(
            tokenizer=result.tokenizer,
            levels=result.levels,
            codebook_size=result.codebook_size,
            dim=dim,
            balanced=result.balanced,
            codebooks=result.codebooks,
        )
    )
    return CodebookModel(
        tokenizer=tokenizer,
        levels=levels,
        codebook_size=codebook_size,
        dim=v_dim,
        codebooks=validated_cbs,
        balanced=balanced,
        source=result.source,
    )


def codebooks_to_dict(model: CodebookModel | TokenizationResult) -> dict[str, Any]:
    """Serialize a CodebookModel or TokenizationResult to a versioned, deterministic dict."""
    if isinstance(model, TokenizationResult):
        validated = codebooks_from_result(model)
    elif isinstance(model, CodebookModel):
        tokenizer, levels, codebook_size, v_dim, balanced, validated_cbs = (
            _validate_codebooks_structure(
                tokenizer=model.tokenizer,
                levels=model.levels,
                codebook_size=model.codebook_size,
                dim=model.dim,
                balanced=model.balanced,
                codebooks=model.codebooks,
            )
        )
        validated = CodebookModel(
            tokenizer=tokenizer,
            levels=levels,
            codebook_size=codebook_size,
            dim=v_dim,
            codebooks=validated_cbs,
            balanced=balanced,
            source=model.source,
        )
    else:
        raise ValueError(
            f"Expected CodebookModel or TokenizationResult, got {type(model).__name__}."
        )

    payload: dict[str, Any] = {
        "format": CODEBOOKS_FORMAT,
        "version": CODEBOOKS_FORMAT_VERSION,
        "tokenizer": validated.tokenizer,
        "levels": validated.levels,
        "codebook_size": validated.codebook_size,
        "dim": validated.dim,
    }
    if validated.tokenizer == "rkmeans":
        payload["balanced"] = validated.balanced
    payload["codebooks"] = validated.codebooks
    return payload


def serialize_codebooks(model: CodebookModel | TokenizationResult) -> str:
    """Serialize codebooks to a deterministic, formatted JSON string."""
    payload = codebooks_to_dict(model)
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def codebooks_from_dict(
    data: Mapping[str, Any],
    *,
    source: str = "",
) -> CodebookModel:
    """Strictly validate a versioned codebooks mapping and construct a CodebookModel."""
    if not isinstance(data, Mapping):
        raise ValueError(
            f"Codebooks artifact root must be a JSON object, got {type(data).__name__}."
        )

    if "format" not in data:
        raise ValueError("Codebooks artifact missing required field: 'format'.")
    fmt = data["format"]
    if not isinstance(fmt, str) or fmt != CODEBOOKS_FORMAT:
        raise ValueError(
            f"Unsupported codebooks artifact format {fmt!r} (expected {CODEBOOKS_FORMAT!r})."
        )

    if "version" not in data:
        raise ValueError("Codebooks artifact missing required field: 'version'.")
    version = _require_strict_int(data["version"], field_name="version")
    if version != CODEBOOKS_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported codebooks artifact version {version} "
            f"(expected {CODEBOOKS_FORMAT_VERSION})."
        )

    if "tokenizer" not in data:
        raise ValueError("Codebooks artifact missing required field: 'tokenizer'.")
    tokenizer = data["tokenizer"]
    if not isinstance(tokenizer, str) or tokenizer not in SUPPORTED_CODEBOOK_TOKENIZERS:
        raise ValueError(
            f"Unsupported codebook tokenizer {tokenizer!r}; expected one of: "
            f"{', '.join(SUPPORTED_CODEBOOK_TOKENIZERS)}."
        )

    expected_keys = (
        _RKMEANS_ARTIFACT_KEYS if tokenizer == "rkmeans" else _PQ_ARTIFACT_KEYS
    )
    keys = set(data.keys())
    missing = sorted(expected_keys - keys)
    if missing:
        raise ValueError(
            f"Codebooks artifact missing required fields: {', '.join(missing)}."
        )
    extra = sorted(keys - expected_keys)
    if extra:
        raise ValueError(
            f"Codebooks artifact contains unknown fields: {', '.join(extra)}."
        )

    raw_balanced = data["balanced"] if tokenizer == "rkmeans" else False
    v_tok, v_levels, v_k, v_dim, v_balanced, v_cbs = _validate_codebooks_structure(
        tokenizer=tokenizer,
        levels=data["levels"],
        codebook_size=data["codebook_size"],
        dim=data["dim"],
        balanced=raw_balanced,
        codebooks=data["codebooks"],
    )
    return CodebookModel(
        tokenizer=v_tok,
        levels=v_levels,
        codebook_size=v_k,
        dim=v_dim,
        codebooks=v_cbs,
        balanced=v_balanced,
        source=source,
    )


def load_codebooks(path: str | Path) -> CodebookModel:
    """Load and strictly validate a versioned codebooks JSON artifact."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Codebooks file not found: {file_path}")
    if file_path.is_dir():
        raise ValueError(f"Codebooks path is a directory: '{file_path}'.")

    raw_text = file_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Codebooks JSON file '{file_path.name}' is empty.")

    try:
        payload = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in '{file_path.name}' (line {exc.lineno}, col {exc.colno}): {exc.msg}."
        ) from exc

    return codebooks_from_dict(payload, source=f"json:{file_path.name}")


def _paths_collide(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return a.resolve() == b.resolve()


def validate_codebooks_output_path(
    output_path: str | Path,
    *,
    input_path: str | Path | None = None,
    force: bool = False,
    flag: str = "--export-codebooks",
) -> Path:
    """Validate codebooks JSON output extension and overwrite rules before heavy work."""
    out_p = Path(output_path)
    suffix = out_p.suffix.lower()
    if suffix != ".json":
        ext_desc = f"'{suffix}'" if suffix else "no extension"
        raise ValueError(
            f"{flag} writes a versioned codebooks JSON artifact and requires a .json extension "
            f"(got {ext_desc} for '{out_p.name}')."
        )

    if input_path is not None:
        in_p = Path(input_path)
        if _paths_collide(in_p, out_p):
            raise ValueError(
                f"Refusing to overwrite input file '{in_p}' with {flag} '{out_p}'."
            )

    if out_p.exists():
        if out_p.is_dir():
            raise ValueError(f"Output path is a directory: '{out_p}'.")
        if not force:
            raise ValueError(
                f"Output file already exists: '{out_p}'. Pass --force to overwrite."
            )

    return out_p


def export_codebooks_json(
    model: CodebookModel | TokenizationResult,
    output_path: str | Path,
    *,
    input_path: str | Path | None = None,
    force: bool = False,
    flag: str = "--export-codebooks",
) -> Path:
    """Validate output path, serialize codebooks deterministically, and write JSON."""
    out_p = validate_codebooks_output_path(
        output_path,
        input_path=input_path,
        force=force,
        flag=flag,
    )
    serialized = serialize_codebooks(model)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(serialized, encoding="utf-8")
    return out_p


def validate_encode_output_path(
    output_path: str | Path,
    *,
    input_paths: Sequence[str | Path] = (),
    force: bool = False,
    flag: str = "--out",
) -> Path:
    """Validate encode JSONL output extension and overwrite rules before loading inputs."""
    out_p = validate_jsonl_path(output_path, flag=flag)
    for raw_in in input_paths:
        in_p = Path(raw_in)
        if _paths_collide(in_p, out_p):
            raise ValueError(
                f"Refusing to overwrite input file '{in_p}' with {flag} '{out_p}'."
            )

    if out_p.exists():
        if out_p.is_dir():
            raise ValueError(f"Output path is a directory: '{out_p}'.")
        if not force:
            raise ValueError(
                f"Output file already exists: '{out_p}'. Pass --force to overwrite."
            )

    return out_p


def encode(codebooks: CodebookModel, dataset: Dataset) -> SidCatalog:
    """Assign base semantic IDs (no collision suffix) to embeddings using fitted codebooks.

    Base codes only are emitted because collision-disambiguation suffixes depend
    on the full catalog; merge newly encoded items with the existing catalog and
    run `sid-doctor audit` / `sid-doctor repair` after merging.

    - RK-Means: sequential residual nearest centroid across levels.
    - PQ: independent subspace nearest centroid using `subspace_slices(dim, levels)`.
    - Deterministic tie-breaking: lowest centroid index on equal squared distance.

    Note: For balanced RK-Means (`balanced=True`), nearest-centroid encoding does
    not enforce training-time capacity constraints (`ceil(n/k)`) and may differ
    from training assignments. Likewise, for unbalanced RK-Means and PQ fits that
    stop at `max_iter` before Lloyd assignments stabilize, centroids are updated
    after the final training assignments, so nearest-centroid encoding of
    training embeddings may differ from fitted training base codes.
    """
    if not isinstance(codebooks, CodebookModel):
        raise ValueError(
            f"Expected CodebookModel instance, got {type(codebooks).__name__}."
        )
    if not isinstance(dataset, Dataset):
        raise ValueError(
            f"Expected Dataset instance, got {type(dataset).__name__}."
        )

    tokenizer, levels, k, expected_dim, _, validated_cbs = _validate_codebooks_structure(
        tokenizer=codebooks.tokenizer,
        levels=codebooks.levels,
        codebook_size=codebooks.codebook_size,
        dim=codebooks.dim,
        balanced=codebooks.balanced,
        codebooks=codebooks.codebooks,
    )

    if not dataset.vectors:
        raise ValueError("Cannot encode an empty Dataset.")
    if len(dataset.item_ids) != len(dataset.vectors):
        raise ValueError(
            f"Dataset item_ids length ({len(dataset.item_ids)}) does not match "
            f"vectors length ({len(dataset.vectors)})."
        )
    if dataset.dim != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: dataset has dim={dataset.dim}, "
            f"but codebooks expect dim={expected_dim}."
        )

    for idx, vec in enumerate(dataset.vectors):
        if len(vec) != expected_dim:
            raise ValueError(
                f"Vector at index {idx} has dimension {len(vec)}, expected {expected_dim}."
            )
        for val in vec:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(
                    f"Vector at index {idx} contains non-finite or non-numeric value: {val!r}."
                )

    base_codes: list[tuple[int, ...]] = []
    if tokenizer == "rkmeans":
        for vec in dataset.vectors:
            residual = [float(v) for v in vec]
            tokens: list[int] = []
            for level_cb in validated_cbs:
                best_c = 0
                best_d = _sq_dist(residual, level_cb[0])
                for c_idx in range(1, k):
                    d = _sq_dist(residual, level_cb[c_idx])
                    if d < best_d:
                        best_d = d
                        best_c = c_idx
                tokens.append(best_c)
                centroid = level_cb[best_c]
                for d_idx in range(expected_dim):
                    residual[d_idx] -= centroid[d_idx]
            base_codes.append(tuple(tokens))
    else:
        slices = subspace_slices(expected_dim, levels)
        for vec in dataset.vectors:
            tokens = []
            for (start, end), level_cb in zip(slices, validated_cbs):
                sub = [float(v) for v in vec[start:end]]
                best_c = 0
                best_d = _sq_dist(sub, level_cb[0])
                for c_idx in range(1, k):
                    d = _sq_dist(sub, level_cb[c_idx])
                    if d < best_d:
                        best_d = d
                        best_c = c_idx
                tokens.append(best_c)
            base_codes.append(tuple(tokens))

    return SidCatalog(
        item_ids=list(dataset.item_ids),
        codes=base_codes,
        source=dataset.source,
        has_explicit_ids=dataset.has_explicit_ids,
    )


def encode_file(
    embeddings_path: str | Path,
    codebooks_path: str | Path,
    output_path: str | Path,
    *,
    ids_path: str | Path | None = None,
    force: bool = False,
) -> EncodeReport:
    """Validate paths, load codebooks + embeddings, encode base SIDs, and write JSONL."""
    t0 = time.perf_counter()
    input_paths: list[str | Path] = [embeddings_path, codebooks_path]
    if ids_path is not None:
        input_paths.append(ids_path)
    out_p = validate_encode_output_path(
        output_path,
        input_paths=input_paths,
        force=force,
        flag="--out",
    )

    model = load_codebooks(codebooks_path)
    external_ids = load_item_ids(ids_path) if ids_path is not None else None
    dataset = load_embeddings(embeddings_path)
    if external_ids is not None:
        dataset = apply_item_ids(dataset, external_ids)

    catalog = encode(model, dataset)
    write_sids_jsonl(catalog.item_ids, catalog.codes, out_p, flag="--out")

    n_items = catalog.n_items
    batch_unique_codes = len(set(catalog.codes))
    batch_collision_count = n_items - batch_unique_codes
    batch_collision_rate = batch_collision_count / n_items
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return EncodeReport(
        codebooks_source=model.source or f"json:{Path(codebooks_path).name}",
        embeddings_source=dataset.source,
        output_path=str(out_p),
        tokenizer=model.tokenizer,
        balanced=model.balanced,
        dim=model.dim,
        levels=model.levels,
        codebook_size=model.codebook_size,
        n_items=n_items,
        batch_unique_codes=batch_unique_codes,
        batch_collision_count=batch_collision_count,
        batch_collision_rate=batch_collision_rate,
        code_type="base_codes_only",
        collision_scope="batch_only",
        honesty_caveat=CODEBOOKS_HONESTY_CAVEAT,
        runtime_ms=elapsed_ms,
    )
