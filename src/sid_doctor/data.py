"""Synthetic embedding generation and JSON/CSV embedding import."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_ITEMS = 50_000
MAX_DIM = 512
MAX_CLUSTERS = 1_000


@dataclass(frozen=True)
class Dataset:
    """A catalog of item/document embeddings."""

    item_ids: list[str]
    vectors: list[list[float]]
    source: str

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
    try:
        return [float(x) for x in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value in vector at index {index}.") from exc


def _load_json(path: Path) -> Dataset:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    item_ids: list[str] = []
    vectors: list[list[float]] = []

    if isinstance(payload, dict):
        # Support {"doc-1": [0.1, ...], ...}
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
    return Dataset(item_ids=item_ids, vectors=vectors, source=f"json:{path.name}")


def _is_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _load_csv(path: Path) -> Dataset:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.reader(f) if any(cell.strip() for cell in row)]

    if not rows:
        raise ValueError("CSV file is empty.")

    # Detect header row: if none of the cells from column 1 onward parse as floats, skip it.
    first_row = [c.strip() for c in rows[0]]
    has_header = False
    if len(first_row) == 1:
        has_header = not _is_float(first_row[0])
    else:
        has_header = not all(_is_float(c) for c in first_row[1:])

    data_rows = rows[1:] if has_header else rows
    if not data_rows:
        raise ValueError("CSV file contains only a header and no data rows.")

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
                raise ValueError(f"CSV row {idx} has an ID column but no embedding values.")
            item_ids.append(cells[0])
            num_cells = cells[1:]
        else:
            item_ids.append(f"item_{idx:05d}")
            num_cells = cells
        try:
            vec = [float(c) for c in num_cells]
        except ValueError as exc:
            raise ValueError(f"Non-numeric value in CSV row {idx}.") from exc
        vectors.append(vec)

    _validate_vectors(vectors, item_ids)
    return Dataset(item_ids=item_ids, vectors=vectors, source=f"csv:{path.name}")


def load_embeddings(path: str | Path) -> Dataset:
    """Load embeddings from a JSON or CSV file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        return _load_json(file_path)
    if suffix == ".csv":
        return _load_csv(file_path)
    raise ValueError(
        f"Unsupported file format '{suffix}'. Please provide a .json or .csv file."
    )
