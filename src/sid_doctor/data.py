"""Synthetic embedding generation and JSON/JSONL/CSV/TSV/NPY embedding import."""

from __future__ import annotations

import ast
import csv
import json
import math
import random
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

MAX_ITEMS = 50_000
MAX_DIM = 512
MAX_CLUSTERS = 1_000

_NPY_MAGIC = b"\x93NUMPY"
_MAX_NPY_HEADER_BYTES = 1_048_576  # 1 MiB safety cap on .npy header
_NPY_DTYPES: dict[str, tuple[str, int]] = {
    "f2": ("e", 2),
    "f4": ("f", 4),
    "f8": ("d", 8),
    "i1": ("b", 1),
    "i2": ("h", 2),
    "i4": ("i", 4),
    "i8": ("q", 8),
    "u1": ("B", 1),
    "u2": ("H", 2),
    "u4": ("I", 4),
    "u8": ("Q", 8),
}


@dataclass(frozen=True)
class Dataset:
    """A catalog of item/document embeddings."""

    item_ids: list[str]
    vectors: list[list[float]]
    source: str
    has_explicit_ids: bool = False

    @property
    def n_items(self) -> int:
        return len(self.vectors)

    @property
    def dim(self) -> int:
        return len(self.vectors[0]) if self.vectors else 0


def _validate_vectors(vectors: list[list[float]], item_ids: list[str]) -> None:
    if not vectors:
        raise ValueError("Dataset must contain at least one embedding vector.")
    if len(vectors) > MAX_ITEMS:
        raise ValueError(
            f"Dataset has {len(vectors)} items, exceeding safety cap MAX_ITEMS={MAX_ITEMS}."
        )
    if len(item_ids) != len(vectors):
        raise ValueError("Number of item IDs must match number of vectors.")

    dim = len(vectors[0])
    if dim == 0:
        raise ValueError("Embedding vectors must have dimension >= 1.")
    if dim > MAX_DIM:
        raise ValueError(
            f"Embedding dimension {dim} exceeds safety cap MAX_DIM={MAX_DIM}."
        )

    seen_ids: dict[str, int] = {}
    for idx, item_id in enumerate(item_ids):
        if not item_id or not item_id.strip():
            raise ValueError(f"Empty or whitespace-only item ID at index {idx}.")
        if item_id in seen_ids:
            raise ValueError(
                f"Duplicate item ID {item_id!r} at index {idx} "
                f"(first seen at index {seen_ids[item_id]})."
            )
        seen_ids[item_id] = idx

    for idx, vec in enumerate(vectors):
        if len(vec) != dim:
            raise ValueError(
                f"Vector at index {idx} has dimension {len(vec)}, expected {dim}."
            )
        for val in vec:
            if not math.isfinite(val):
                raise ValueError(
                    f"Vector at index {idx} contains non-finite value: {val!r}."
                )


def generate_synthetic_embeddings(
    n_items: int = 300,
    dim: int = 16,
    n_clusters: int = 10,
    cluster_std: float = 0.45,
    skew: float = 0.0,
    seed: int = 42,
) -> Dataset:
    """Generate deterministic clustered Gaussian-like embeddings using stdlib random.

    Args:
        n_items: Number of items/documents to generate (1..MAX_ITEMS).
        dim: Embedding dimensionality (1..MAX_DIM).
        n_clusters: Number of latent topic clusters (1..MAX_CLUSTERS).
        cluster_std: Standard deviation around each cluster center (> 0).
        skew: Zipf-like cluster popularity skew (>= 0; 0.0 = uniform).
        seed: Random seed for full determinism.
    """
    if n_items < 1 or n_items > MAX_ITEMS:
        raise ValueError(f"n_items must be between 1 and {MAX_ITEMS}, got {n_items}.")
    if dim < 1 or dim > MAX_DIM:
        raise ValueError(f"dim must be between 1 and {MAX_DIM}, got {dim}.")
    if n_clusters < 1 or n_clusters > MAX_CLUSTERS:
        raise ValueError(
            f"n_clusters must be between 1 and {MAX_CLUSTERS}, got {n_clusters}."
        )
    if cluster_std <= 0.0:
        raise ValueError(f"cluster_std must be > 0, got {cluster_std}.")
    if skew < 0.0:
        raise ValueError(f"skew must be >= 0, got {skew}.")

    rng = random.Random(seed)

    # Generate cluster centers and optional Zipf-like cluster weights.
    centers = [
        [rng.uniform(-2.0, 2.0) for _ in range(dim)]
        for _ in range(n_clusters)
    ]
    weights = [1.0 / ((rank + 1) ** skew) for rank in range(n_clusters)]
    cluster_indices = list(range(n_clusters))

    item_ids: list[str] = []
    vectors: list[list[float]] = []
    for i in range(n_items):
        c_idx = rng.choices(cluster_indices, weights=weights, k=1)[0]
        center = centers[c_idx]
        vec = [center[d] + rng.gauss(0.0, cluster_std) for d in range(dim)]
        item_ids.append(f"item_{i:05d}")
        vectors.append(vec)

    _validate_vectors(vectors, item_ids)
    return Dataset(item_ids=item_ids, vectors=vectors, source="synthetic")


def _coerce_float_list(raw: Any, index: int) -> list[float]:
    if not isinstance(raw, list):
        raise ValueError(f"Expected list of numbers for vector at index {index}.")
    result: list[float] = []
    for x in raw:
        if isinstance(x, bool):
            raise ValueError(
                f"Boolean value {x!r} is not a valid number in vector at index {index}."
            )
        try:
            result.append(float(x))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric value in vector at index {index}.") from exc
    return result


def _load_json(path: Path) -> Dataset:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    item_ids: list[str] = []
    vectors: list[list[float]] = []
    has_explicit_ids = False

    if isinstance(payload, dict):
        # Support {"doc-1": [0.1, ...], ...}
        has_explicit_ids = True
        for idx, (key, val) in enumerate(payload.items()):
            item_ids.append(str(key))
            vectors.append(_coerce_float_list(val, idx))
    elif isinstance(payload, list):
        if not payload:
            raise ValueError("JSON file contains an empty list.")
        first = payload[0]
        if isinstance(first, dict):
            # Support [{"id": "doc-1", "embedding": [...]}, ...]
            for idx, row in enumerate(payload):
                if not isinstance(row, dict):
                    raise ValueError(f"Row {idx} is not a JSON object.")
                vec_raw = (
                    row.get("embedding")
                    if "embedding" in row
                    else row.get("vector", row.get("values"))
                )
                if vec_raw is None:
                    raise ValueError(
                        f"Row {idx} missing 'embedding', 'vector', or 'values' key."
                    )
                if "id" in row:
                    has_explicit_ids = True
                item_id = str(row.get("id", f"item_{idx:05d}"))
                item_ids.append(item_id)
                vectors.append(_coerce_float_list(vec_raw, idx))
        elif isinstance(first, list):
            # Support [[0.1, ...], [0.2, ...]]
            for idx, row in enumerate(payload):
                item_ids.append(f"item_{idx:05d}")
                vectors.append(_coerce_float_list(row, idx))
        else:
            raise ValueError("Unsupported JSON structure for embeddings.")
    else:
        raise ValueError("JSON root must be a list or object mapping IDs to vectors.")

    _validate_vectors(vectors, item_ids)
    return Dataset(
        item_ids=item_ids,
        vectors=vectors,
        source=f"json:{path.name}",
        has_explicit_ids=has_explicit_ids,
    )


def _load_jsonl(path: Path) -> Dataset:
    item_ids: list[str] = []
    vectors: list[list[float]] = []
    has_explicit_ids: bool | None = None

    try:
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                if len(vectors) >= MAX_ITEMS:
                    raise ValueError(
                        f"Dataset exceeds safety cap MAX_ITEMS={MAX_ITEMS}."
                    )
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON on line {line_no} of '{path.name}': {exc.msg}."
                    ) from exc

                idx = len(vectors)
                if isinstance(record, list):
                    rec_has_id = False
                    item_id = f"item_{idx:05d}"
                    vec = _coerce_float_list(record, idx)
                elif isinstance(record, dict):
                    vec_raw = (
                        record.get("embedding")
                        if "embedding" in record
                        else (
                            record.get("vector")
                            if "vector" in record
                            else record.get("values")
                        )
                    )
                    if vec_raw is None:
                        raise ValueError(
                            f"Line {line_no} missing 'embedding', 'vector', or 'values' key."
                        )
                    rec_has_id = "id" in record
                    if rec_has_id:
                        raw_id = record["id"]
                        if raw_id is None or isinstance(raw_id, bool):
                            raise ValueError(
                                f"Invalid item ID {raw_id!r} on line {line_no}."
                            )
                        item_id = str(raw_id)
                        if not item_id.strip():
                            raise ValueError(
                                f"Empty or whitespace-only item ID on line {line_no}."
                            )
                    else:
                        item_id = f"item_{idx:05d}"
                    vec = _coerce_float_list(vec_raw, idx)
                else:
                    raise ValueError(
                        f"Line {line_no} must be a JSON list of numbers or JSON object, "
                        f"got {type(record).__name__}."
                    )

                if has_explicit_ids is None:
                    has_explicit_ids = rec_has_id
                elif rec_has_id != has_explicit_ids:
                    raise ValueError(
                        f"Mixed records with and without explicit 'id' in '{path.name}' "
                        f"(first mismatch at line {line_no})."
                    )

                item_ids.append(item_id)
                vectors.append(vec)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"JSONL file '{path.name}' is not valid UTF-8: {exc}"
        ) from exc

    if not vectors:
        raise ValueError(f"JSONL file '{path.name}' is empty.")

    _validate_vectors(vectors, item_ids)
    return Dataset(
        item_ids=item_ids,
        vectors=vectors,
        source=f"jsonl:{path.name}",
        has_explicit_ids=bool(has_explicit_ids),
    )


def _is_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _load_delimited(
    path: Path,
    *,
    delimiter: str,
    label: str,
    source_prefix: str,
) -> Dataset:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = [
            row
            for row in csv.reader(f, delimiter=delimiter)
            if any(cell.strip() for cell in row)
        ]

    if not rows:
        raise ValueError(f"{label} file is empty.")

    # Detect header row: if none of the cells from column 1 onward parse as floats, skip it.
    first_row = [c.strip() for c in rows[0]]
    has_header = False
    if len(first_row) == 1:
        has_header = not _is_float(first_row[0])
    else:
        has_header = not all(_is_float(c) for c in first_row[1:])

    data_rows = rows[1:] if has_header else rows
    if not data_rows:
        raise ValueError(f"{label} file contains only a header and no data rows.")

    # Detect whether column 0 is an item ID (non-numeric in any row, or header named id/item_id/doc_id).
    first_col_is_id = False
    if has_header and first_row[0].lower() in {"id", "item_id", "doc_id", "document_id", "name"}:
        first_col_is_id = True
    elif any(not _is_float(r[0].strip()) for r in data_rows):
        first_col_is_id = True

    item_ids: list[str] = []
    vectors: list[list[float]] = []
    for idx, raw_row in enumerate(data_rows):
        cells = [c.strip() for c in raw_row]
        if first_col_is_id:
            if len(cells) < 2:
                raise ValueError(f"{label} row {idx} has an ID column but no embedding values.")
            item_ids.append(cells[0])
            num_cells = cells[1:]
        else:
            item_ids.append(f"item_{idx:05d}")
            num_cells = cells
        try:
            vec = [float(c) for c in num_cells]
        except ValueError as exc:
            raise ValueError(f"Non-numeric value in {label} row {idx}.") from exc
        vectors.append(vec)

    _validate_vectors(vectors, item_ids)
    return Dataset(
        item_ids=item_ids,
        vectors=vectors,
        source=f"{source_prefix}:{path.name}",
        has_explicit_ids=first_col_is_id,
    )


def _load_csv(path: Path) -> Dataset:
    return _load_delimited(path, delimiter=",", label="CSV", source_prefix="csv")


def _load_tsv(path: Path) -> Dataset:
    return _load_delimited(path, delimiter="\t", label="TSV", source_prefix="tsv")


def _parse_npy_dtype(descr: Any) -> tuple[str, str, int, bool]:
    """Validate a NumPy dtype descriptor and return (endian, struct_fmt, itemsize, is_float)."""
    if isinstance(descr, list):
        raise ValueError(
            "Structured .npy dtypes are not supported; expected a 2-D numeric array."
        )
    if not isinstance(descr, str) or len(descr) < 2:
        raise ValueError(f"Invalid .npy dtype descriptor: {descr!r}.")

    if descr[0] in ("<", ">", "|", "="):
        byteorder = descr[0]
        type_code = descr[1:]
    else:
        byteorder = "="
        type_code = descr

    if not type_code:
        raise ValueError(f"Invalid .npy dtype descriptor: {descr!r}.")

    kind = type_code[0]
    if kind == "O":
        raise ValueError(
            f"Object/pickle .npy arrays (dtype {descr!r}) are rejected for safety."
        )
    if kind == "c":
        raise ValueError(
            f"Complex .npy dtype {descr!r} is not supported; expected real numeric values."
        )
    if kind == "b":
        raise ValueError(
            f"Boolean .npy dtype {descr!r} is not supported; expected numeric values."
        )
    if kind in ("S", "U", "V", "M", "m", "a"):
        raise ValueError(
            f"Non-numeric .npy dtype {descr!r} is not supported."
        )

    spec = _NPY_DTYPES.get(type_code)
    if spec is None:
        raise ValueError(
            f"Unsupported .npy dtype {descr!r}. Supported dtypes: "
            "float16/32/64 and signed/unsigned 8/16/32/64-bit integers."
        )

    fmt_char, itemsize = spec
    if itemsize == 1:
        endian = "<"
    elif byteorder == "|":
        raise ValueError(
            f"Invalid byte order '|' for multi-byte .npy dtype {descr!r}."
        )
    elif byteorder == "=":
        endian = "<" if sys.byteorder == "little" else ">"
    else:
        endian = byteorder

    return endian, fmt_char, itemsize, (kind == "f")


@dataclass(frozen=True)
class _NpyArray2D:
    """Validated 2-D C-contiguous .npy header metadata and raw payload bytes."""

    n_rows: int
    n_cols: int
    endian: str
    fmt_char: str
    itemsize: int
    is_float: bool
    descr: str
    payload: bytes


def _read_npy_2d(
    path: Path,
    *,
    allow_float: bool = True,
    max_rows: int | None = None,
    max_rows_error: str | None = None,
    max_cols: int | None = None,
    max_cols_error: str | None = None,
    shape_hint: str = "(n_items, dim)",
    col_label: str = "dimension",
) -> _NpyArray2D:
    """Safely parse a 2-D C-contiguous NumPy .npy array using only the stdlib."""
    file_size = path.stat().st_size
    if file_size < len(_NPY_MAGIC) + 2:
        raise ValueError(f"Truncated .npy file '{path.name}': file is too small.")

    with path.open("rb") as f:
        magic = f.read(len(_NPY_MAGIC))
        if magic != _NPY_MAGIC:
            raise ValueError(
                f"Invalid .npy file '{path.name}': missing NumPy magic header."
            )

        version_bytes = f.read(2)
        if len(version_bytes) != 2:
            raise ValueError(f"Truncated .npy file '{path.name}': missing version bytes.")
        major, minor = version_bytes[0], version_bytes[1]

        if (major, minor) == (1, 0):
            len_bytes = f.read(2)
            if len(len_bytes) != 2:
                raise ValueError(f"Truncated .npy file '{path.name}': missing header length.")
            (header_len,) = struct.unpack("<H", len_bytes)
            prefix_len = 10
            header_encoding = "latin-1"
        elif (major, minor) in ((2, 0), (3, 0)):
            len_bytes = f.read(4)
            if len(len_bytes) != 4:
                raise ValueError(f"Truncated .npy file '{path.name}': missing header length.")
            (header_len,) = struct.unpack("<I", len_bytes)
            prefix_len = 12
            header_encoding = "utf-8" if major == 3 else "latin-1"
        else:
            raise ValueError(
                f"Unsupported .npy format version {major}.{minor} in '{path.name}'; "
                "supported versions are 1.0, 2.0, and 3.0."
            )

        if header_len == 0 or header_len > _MAX_NPY_HEADER_BYTES:
            raise ValueError(
                f"Invalid .npy header length {header_len} in '{path.name}' "
                f"(must be 1..{_MAX_NPY_HEADER_BYTES})."
            )
        if prefix_len + header_len > file_size:
            raise ValueError(
                f"Truncated .npy file '{path.name}': header length {header_len} exceeds file size."
            )

        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"Truncated .npy file '{path.name}': incomplete header.")

        try:
            header_text = header_raw.decode(header_encoding).strip()
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Invalid {header_encoding} encoding in .npy header of '{path.name}'."
            ) from exc

        if not (header_text.startswith("{") and header_text.endswith("}")):
            raise ValueError(
                f"Malformed .npy header in '{path.name}': expected a Python dict literal."
            )

        try:
            header = ast.literal_eval(header_text)
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError) as exc:
            raise ValueError(
                f"Malformed .npy header dict in '{path.name}': {exc}"
            ) from exc

        if not isinstance(header, dict):
            raise ValueError(
                f"Malformed .npy header in '{path.name}': expected dict, got {type(header).__name__}."
            )

        expected_keys = {"descr", "fortran_order", "shape"}
        if set(header.keys()) != expected_keys:
            raise ValueError(
                f"Malformed .npy header in '{path.name}': expected keys "
                f"{sorted(expected_keys)}, got {sorted(map(str, header.keys()))}."
            )

        fortran_order = header["fortran_order"]
        if not isinstance(fortran_order, bool):
            raise ValueError(
                f"Malformed .npy header in '{path.name}': fortran_order must be a bool."
            )
        if fortran_order:
            raise ValueError(
                f"Fortran-order (column-major) .npy array in '{path.name}' is not supported; "
                "save a C-contiguous array (e.g., np.ascontiguousarray(arr))."
            )

        endian, fmt_char, itemsize, is_float = _parse_npy_dtype(header["descr"])
        if not allow_float and is_float:
            raise ValueError(
                f"Floating-point .npy dtype {header['descr']!r} is not supported for semantic IDs; "
                "expected a 2-D integer array (signed/unsigned 8/16/32/64-bit)."
            )

        shape = header["shape"]
        if not isinstance(shape, tuple) or any(
            isinstance(dim_v, bool) or not isinstance(dim_v, int) for dim_v in shape
        ):
            raise ValueError(
                f"Malformed .npy header in '{path.name}': shape must be a tuple of integers."
            )
        if len(shape) != 2:
            raise ValueError(
                f"Expected a 2-D .npy array of shape {shape_hint} in '{path.name}', "
                f"got {len(shape)}-D shape {shape}."
            )

        n_rows, n_cols = shape
        if n_rows < 1:
            raise ValueError(
                f".npy array in '{path.name}' must contain at least one item, got shape {shape}."
            )
        if n_cols < 1:
            raise ValueError(
                f".npy array in '{path.name}' must have {col_label} >= 1, got shape {shape}."
            )
        if max_rows is not None and n_rows > max_rows:
            raise ValueError(
                max_rows_error.format(n_rows=n_rows, max_rows=max_rows)
                if max_rows_error is not None
                else f".npy array in '{path.name}' has {n_rows} items, exceeding safety cap {max_rows}."
            )
        if max_cols is not None and n_cols > max_cols:
            raise ValueError(
                max_cols_error.format(n_cols=n_cols, max_cols=max_cols)
                if max_cols_error is not None
                else f".npy array in '{path.name}' has {col_label} {n_cols}, exceeding safety cap {max_cols}."
            )

        expected_payload = n_rows * n_cols * itemsize
        actual_payload = file_size - (prefix_len + header_len)
        if actual_payload < expected_payload:
            raise ValueError(
                f"Truncated .npy file '{path.name}': expected {expected_payload} payload bytes "
                f"for shape {shape} and dtype {header['descr']!r}, got {actual_payload}."
            )
        if actual_payload > expected_payload:
            raise ValueError(
                f"Trailing data in .npy file '{path.name}': expected {expected_payload} payload bytes "
                f"for shape {shape} and dtype {header['descr']!r}, got {actual_payload}."
            )

        payload = f.read(expected_payload)
        if len(payload) != expected_payload:
            raise ValueError(
                f"Truncated .npy file '{path.name}': expected {expected_payload} payload bytes, "
                f"read {len(payload)}."
            )

    return _NpyArray2D(
        n_rows=n_rows,
        n_cols=n_cols,
        endian=endian,
        fmt_char=fmt_char,
        itemsize=itemsize,
        is_float=is_float,
        descr=header["descr"],
        payload=payload,
    )


def _load_npy(path: Path) -> Dataset:
    """Load a 2-D C-contiguous numeric NumPy .npy array using only the stdlib."""
    arr = _read_npy_2d(
        path,
        allow_float=True,
        max_rows=MAX_ITEMS,
        max_rows_error="Dataset has {n_rows} items, exceeding safety cap MAX_ITEMS={max_rows}.",
        max_cols=MAX_DIM,
        max_cols_error="Embedding dimension {n_cols} exceeds safety cap MAX_DIM={max_cols}.",
        shape_hint="(n_items, dim)",
        col_label="dimension",
    )

    row_struct = struct.Struct(f"{arr.endian}{arr.n_cols}{arr.fmt_char}")
    row_bytes = arr.n_cols * arr.itemsize
    if arr.is_float:
        vectors = [
            list(row_struct.unpack_from(arr.payload, i * row_bytes))
            for i in range(arr.n_rows)
        ]
    else:
        vectors = [
            [float(v) for v in row_struct.unpack_from(arr.payload, i * row_bytes)]
            for i in range(arr.n_rows)
        ]

    item_ids = [f"item_{i:05d}" for i in range(arr.n_rows)]
    _validate_vectors(vectors, item_ids)
    return Dataset(item_ids=item_ids, vectors=vectors, source=f"npy:{path.name}")


def load_embeddings(path: str | Path) -> Dataset:
    """Load embeddings from a JSON, JSONL/NDJSON, CSV, TSV, or NumPy .npy file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        return _load_npy(file_path)

    with file_path.open("rb") as f:
        magic = f.read(len(_NPY_MAGIC))
    if magic == _NPY_MAGIC:
        return _load_npy(file_path)

    if suffix == ".json":
        return _load_json(file_path)
    if suffix in (".jsonl", ".ndjson"):
        return _load_jsonl(file_path)
    if suffix == ".csv":
        return _load_csv(file_path)
    if suffix == ".tsv":
        return _load_tsv(file_path)
    raise ValueError(
        f"Unsupported file format '{suffix}'. "
        "Please provide a .json, .jsonl, .ndjson, .csv, .tsv, or .npy file."
    )


def load_item_ids(
    path: str | Path,
    *,
    max_items: int | None = None,
    cap_name: str = "MAX_ITEMS",
) -> list[str]:
    """Load and validate item IDs from a UTF-8 plain-text or JSON list file.

    Supported formats:
    - ``.json``: JSON list of non-empty strings (e.g. ``["sku-1", "sku-2"]``).
      Non-string entries (ints, floats, booleans, null, objects, lists) are rejected.
    - Any other extension (e.g. ``.txt``, ``.ids``): plain text with one ID per
      line. Only line endings (``\\r\\n``, ``\\n``, ``\\r``) are stripped;
      leading/trailing spaces or tabs on non-empty IDs are preserved.

    Empty or whitespace-only IDs, duplicate IDs, non-UTF-8 files, and files
    exceeding ``max_items`` (defaults to ``MAX_ITEMS``) are rejected with
    ``ValueError``.
    """
    cap = MAX_ITEMS if max_items is None else max_items
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(f"max_items must be an integer >= 1, got {cap!r}.")

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Item IDs file not found: {file_path}")
    if file_path.is_dir():
        raise ValueError(f"Item IDs path is a directory, not a file: {file_path}")

    item_ids: list[str] = []
    seen: dict[str, str] = {}

    if file_path.suffix.lower() == ".json":
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Item IDs file '{file_path.name}' is not valid UTF-8: {exc}"
            ) from exc

        if not raw_text.strip():
            raise ValueError(f"Item IDs file '{file_path.name}' is empty.")
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in item IDs file '{file_path.name}' "
                f"(line {exc.lineno}, col {exc.colno}): {exc.msg}."
            ) from exc

        if not isinstance(payload, list):
            raise ValueError(
                f"JSON item IDs file '{file_path.name}' must contain a JSON list of strings, "
                f"got {type(payload).__name__}."
            )
        if not payload:
            raise ValueError(f"Item IDs file '{file_path.name}' contains no IDs.")
        if len(payload) > cap:
            raise ValueError(
                f"Item IDs file '{file_path.name}' has {len(payload)} IDs, "
                f"exceeding safety cap {cap_name}={cap}."
            )

        for idx, raw in enumerate(payload):
            if not isinstance(raw, str):
                raise ValueError(
                    f"Non-string item ID at index {idx} in '{file_path.name}': "
                    f"expected str, got {type(raw).__name__} ({raw!r})."
                )
            if not raw or not raw.strip():
                raise ValueError(
                    f"Empty or whitespace-only item ID at index {idx} in '{file_path.name}'."
                )
            if raw in seen:
                raise ValueError(
                    f"Duplicate item ID {raw!r} at index {idx} in '{file_path.name}' "
                    f"(first seen at {seen[raw]})."
                )
            seen[raw] = f"index {idx}"
            item_ids.append(raw)
        return item_ids

    try:
        with file_path.open("r", encoding="utf-8", newline=None) as f:
            for line_no, raw_line in enumerate(f, start=1):
                if len(item_ids) >= cap:
                    raise ValueError(
                        f"Item IDs file '{file_path.name}' exceeds safety cap {cap_name}={cap}."
                    )
                item_id = raw_line.rstrip("\r\n")
                if not item_id or not item_id.strip():
                    raise ValueError(
                        f"Empty or whitespace-only item ID at line {line_no} in '{file_path.name}'."
                    )
                if item_id in seen:
                    raise ValueError(
                        f"Duplicate item ID {item_id!r} at line {line_no} in '{file_path.name}' "
                        f"(first seen at {seen[item_id]})."
                    )
                seen[item_id] = f"line {line_no}"
                item_ids.append(item_id)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Item IDs file '{file_path.name}' is not valid UTF-8: {exc}"
        ) from exc

    if not item_ids:
        raise ValueError(f"Item IDs file '{file_path.name}' contains no IDs.")

    return item_ids


def apply_item_ids(dataset: Dataset, item_ids: Sequence[str]) -> Dataset:
    """Attach external item IDs to a positional Dataset.

    Rejects datasets that already carry explicit IDs (to avoid silent row-order
    misalignment) as well as count mismatches, empty/whitespace-only IDs, and
    duplicate IDs.
    """
    if dataset.has_explicit_ids:
        raise ValueError(
            f"Input '{dataset.source}' already contains explicit item IDs; "
            "cannot combine with --ids (omit --ids to use the input's IDs, "
            "or use a positional input such as .npy, matrix JSON, positional JSONL, or numeric-only CSV/TSV)."
        )
    if len(item_ids) != dataset.n_items:
        raise ValueError(
            f"Item ID count mismatch: --ids provides {len(item_ids)} IDs, "
            f"but input '{dataset.source}' has {dataset.n_items} vectors."
        )

    validated: list[str] = []
    seen: dict[str, int] = {}
    for idx, item_id in enumerate(item_ids):
        if not isinstance(item_id, str):
            raise ValueError(
                f"Non-string item ID at index {idx}: expected str, got {type(item_id).__name__}."
            )
        if not item_id or not item_id.strip():
            raise ValueError(f"Empty or whitespace-only item ID at index {idx}.")
        if item_id in seen:
            raise ValueError(
                f"Duplicate item ID {item_id!r} at index {idx} (first seen at index {seen[item_id]})."
            )
        seen[item_id] = idx
        validated.append(item_id)

    return Dataset(
        item_ids=validated,
        vectors=dataset.vectors,
        source=dataset.source,
        has_explicit_ids=True,
    )
