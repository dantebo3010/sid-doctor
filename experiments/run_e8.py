#!/usr/bin/env python3
"""Run preregistered experiment E8: Train-Only Collaborative Embeddings vs.
Description-Only Embeddings Under RK-Means SID Quantization (UCI Online Retail II).

Implements the exact preregistered protocol in experiments/E8_PROTOCOL.md.
Reuses cleaning, splitting, query selection, exact cosine, residual-centroid
beam scoring, and per-query context-excluded CCE code paths from experiments/run_e7.py.
Requires optional numpy (available in .venv) for collaborative matrix construction
and numeric operations, while core tokenization, trie, decoding, and CCE primitives
come from src/sid_doctor/.

Usage:
    PYTHONPATH=src .venv/bin/python experiments/run_e8.py --offline
    PYTHONPATH=src .venv/bin/python experiments/run_e8.py --offline --output experiments/results/e8_online_retail_ii_collab.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import io
import json
import math
import sys
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from sid_doctor.data import Dataset, load_embeddings
from sid_doctor.decode import constrained_beam_search
from sid_doctor.stability import validate_dense_embeddings
from sid_doctor.tokenizer import RKMeansTokenizer
from sid_doctor.trie import PrefixTrie


def _load_run_e7() -> Any:
    """Import sibling experiments/run_e7.py regardless of sys.path."""
    existing = sys.modules.get("run_e7") or sys.modules.get("run_e7_script")
    if existing is not None:
        return existing
    e7_path = Path(__file__).resolve().parent / "run_e7.py"
    spec = importlib.util.spec_from_file_location("run_e7", e7_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load sibling module: {e7_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e7"] = module
    spec.loader.exec_module(module)
    return module


run_e7 = _load_run_e7()

# ---------------------------------------------------------------------------
# Preregistered Constants (experiments/E8_PROTOCOL.md)
# ---------------------------------------------------------------------------

E8_DATASET_NAME = run_e7.E7_DATASET_NAME
E8_DATASET_CITATION = run_e7.E7_DATASET_CITATION
E8_DATASET_LICENSE = run_e7.E7_DATASET_LICENSE
E8_DATASET_URL = run_e7.E7_DATASET_URL

E8_ZIP_EXPECTED_BYTES = 45_622_418
E8_ZIP_EXPECTED_SHA256 = (
    "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
)
E8_XLSX_FILENAME = run_e7.E7_XLSX_FILENAME
E8_XLSX_EXPECTED_BYTES = 45_622_278
E8_XLSX_EXPECTED_SHA256 = (
    "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
)

# Exact E7 Alignment Targets (Section 3, Abort Rule 2)
E8_EXPECTED_N_CATALOG = 4230
E8_EXPECTED_N_ELIGIBLE = 1437
E8_EXPECTED_N_QUERIES = 500
E8_EXPECTED_CATALOG_FINGERPRINT_SHA256 = (
    "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"
)
# E7 constants used solely to reproduce catalog_fingerprint_sha256 without loading ONNX
E8_FINGERPRINT_MODEL_ONNX_SHA256 = (
    "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
)
E8_FINGERPRINT_TOKENIZER_JSON_SHA256 = (
    "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
)
E8_FINGERPRINT_MAX_SEQ_LENGTH = 256

# Collaborative vector construction (Section 4)
E8_EMBEDDING_DIM = 128
E8_NORM_TOLERANCE = 0.001
E8_GRAM_BLOCK_SIZE = 2048

# Cleaning, split, query, RK-Means, and evaluation hyperparameters (identical to E7)
E8_SPLIT_BOUNDARY = run_e7.E7_SPLIT_BOUNDARY
E8_MIN_TRAIN_INVOICES = run_e7.E7_MIN_TRAIN_INVOICES
E8_MAX_QUERIES = run_e7.E7_MAX_QUERIES
E8_MIN_BASKET_ITEMS = run_e7.E7_MIN_BASKET_ITEMS
E8_MAX_BASKET_ITEMS = run_e7.E7_MAX_BASKET_ITEMS

E8_LEVELS = run_e7.E7_LEVELS
E8_CODEBOOK_SIZES: tuple[int, ...] = run_e7.E7_CODEBOOK_SIZES
E8_SEEDS: tuple[int, ...] = run_e7.E7_SEEDS
E8_MAX_ITER = run_e7.E7_MAX_ITER
E8_BEAM_WIDTH = run_e7.E7_BEAM_WIDTH
E8_NUM_RESULTS = run_e7.E7_NUM_RESULTS
E8_KS: tuple[int, ...] = run_e7.E7_KS
E8_PRIMARY_K = run_e7.E7_PRIMARY_K

# Primary Hypothesis E7 Reference Thresholds (Section 7)
E8_REF_E7_EXACT_HIT10 = 0.202
E8_REF_E7_RK24_HIT10 = 0.06423583268583268

DEFAULT_ZIP_PATH = run_e7.DEFAULT_ZIP_PATH
DEFAULT_VECTOR_CACHE_DIR = Path(".cache") / "online_retail_ii"
DEFAULT_E7_RESULTS_PATH = Path("experiments") / "results" / "e7_online_retail_ii.json"
DEFAULT_OUTPUT = Path("experiments") / "results" / "e8_online_retail_ii_collab.json"

E8_LIMITATIONS: list[str] = [
    "Zero-parameter scorer, not a trained seq2seq or generative recommender: the SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.",
    "Single UK wholesale corpus: UCI Online Retail II reflects one UK online wholesale/gift retailer (2009-2011); results do not generalize across domains, catalogs, or interaction regimes.",
    "Basket proxy with hashed target: holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction.",
    "Small evaluation scale (500 queries, 3 seeds): evaluation is capped at 500 held-out test invoices and 3 RK-Means seeds, limiting statistical precision for small differences.",
    "One untuned collaborative recipe: the collaborative vectors use a single fixed normalized incidence-matrix eigendecomposition recipe (128-dim, 1/sqrt(m_j) weighting) with no tuning or hyperparameter search after seeing outcomes.",
    "Unmatched vector dimension vs. E7 (128 vs. 384): collaborative vectors have 128 dimensions whereas E7's all-MiniLM-L6-v2 description vectors have 384 dimensions; E8 compares two complete pipelines rather than isolating collaborative vs. text signal at matched dimensionality.",
    "CCE uniform-within-collision-group assumption: fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.",
    "No novelty & no general downstream claim: CCE is due to Zhang et al. (arXiv:2605.25330v2, CIKM 2026); E8 makes no novelty claim and no general downstream recommendation quality claim.",
]


def _import_numpy() -> Any:
    """Lazily import numpy with a clear venv error message if unavailable."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Missing required optional dependency for E8: numpy. "
            "Run with `PYTHONPATH=src .venv/bin/python experiments/run_e8.py ...`."
        ) from exc
    return np


# ---------------------------------------------------------------------------
# Source Integrity Verification (Abort Rule 1)
# ---------------------------------------------------------------------------


def verify_e8_source_integrity(
    *,
    zip_path: Path,
) -> tuple[dict[str, Any], bytes]:
    """Verify zip and contained xlsx byte sizes and SHA-256 hashes (Abort Rule 1).

    Returns (hashes_dict, xlsx_bytes). Does not require or touch any ONNX text model.
    """
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset zip not found: {zip_path}. Place UCI Online Retail II zip at {zip_path}."
        )

    zip_sha256, zip_bytes = run_e7.sha256_file(zip_path)
    if zip_bytes != E8_ZIP_EXPECTED_BYTES:
        raise ValueError(
            f"Source integrity abort (Rule 1): zip size mismatch for {zip_path}: "
            f"observed {zip_bytes} bytes, expected {E8_ZIP_EXPECTED_BYTES} bytes."
        )
    if zip_sha256 != E8_ZIP_EXPECTED_SHA256:
        raise ValueError(
            f"Source integrity abort (Rule 1): zip SHA-256 mismatch for {zip_path}: "
            f"observed {zip_sha256}, expected {E8_ZIP_EXPECTED_SHA256}."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        xlsx_member = run_e7._find_xlsx_member(zf)
        xlsx_info = zf.getinfo(xlsx_member)
        if xlsx_info.file_size != E8_XLSX_EXPECTED_BYTES:
            raise ValueError(
                f"Source integrity abort (Rule 1): {E8_XLSX_FILENAME} uncompressed size mismatch: "
                f"observed {xlsx_info.file_size} bytes, expected {E8_XLSX_EXPECTED_BYTES} bytes."
            )
        xlsx_bytes = zf.read(xlsx_member)

    if len(xlsx_bytes) != E8_XLSX_EXPECTED_BYTES:
        raise ValueError(
            f"Source integrity abort (Rule 1): decompressed {E8_XLSX_FILENAME} size "
            f"{len(xlsx_bytes)} != expected {E8_XLSX_EXPECTED_BYTES}."
        )
    xlsx_sha256 = hashlib.sha256(xlsx_bytes).hexdigest()
    if xlsx_sha256 != E8_XLSX_EXPECTED_SHA256:
        raise ValueError(
            f"Source integrity abort (Rule 1): {E8_XLSX_FILENAME} SHA-256 mismatch: "
            f"observed {xlsx_sha256}, expected {E8_XLSX_EXPECTED_SHA256}."
        )

    hashes = {
        "online_retail_ii_zip": {
            "expected_bytes": E8_ZIP_EXPECTED_BYTES,
            "observed_bytes": zip_bytes,
            "sha256": zip_sha256,
            "verified": True,
        },
        "online_retail_ii_xlsx": {
            "member_name": xlsx_member,
            "expected_bytes": E8_XLSX_EXPECTED_BYTES,
            "observed_bytes": len(xlsx_bytes),
            "sha256": xlsx_sha256,
            "verified": True,
        },
    }
    return hashes, xlsx_bytes


# ---------------------------------------------------------------------------
# Workbook Parsing & E7 Alignment Verification (Abort Rule 2)
# ---------------------------------------------------------------------------


@dataclass
class PreparedE8RetailData:
    """Cleaned, split, and cataloged UCI Online Retail II data with train incidence."""

    catalog_stock_codes: list[str]
    catalog_descriptions: list[str]
    train_invoice_counts: dict[str, int]
    train_catalog_invoices: list[tuple[str, ...]]
    test_eligible_invoices: dict[str, list[str]]
    cleaning_stats: dict[str, Any]


def parse_and_prepare_e8_xlsx_stream(
    xlsx_bytes_io: io.BytesIO,
    *,
    split_boundary: datetime.datetime = E8_SPLIT_BOUNDARY,
    min_train_invoices: int = E8_MIN_TRAIN_INVOICES,
    min_basket_items: int = E8_MIN_BASKET_ITEMS,
    max_basket_items: int = E8_MAX_BASKET_ITEMS,
    progress_cb: Callable[[str], None] | None = None,
) -> PreparedE8RetailData:
    """Stream-parse an Online Retail II workbook using run_e7 cleaning/splitting helpers,
    retaining distinct train invoices containing >= 1 catalog item for incidence matrix X."""
    raw_rows_per_sheet: dict[str, int] = {}
    sheet_schemas: list[dict[str, Any]] = []

    dropped_sequential = {
        "invalid_date": 0,
        "cancellation_invoice": 0,
        "non_positive_quantity": 0,
        "non_positive_price": 0,
        "invalid_stock_code": 0,
    }
    total_raw_rows = 0
    total_retained_rows = 0
    train_retained_rows = 0
    test_retained_rows = 0

    train_invoice_items: dict[str, set[str]] = {}
    test_invoice_items: dict[str, set[str]] = {}
    train_desc_counts: dict[str, Counter[str]] = {}

    with zipfile.ZipFile(xlsx_bytes_io, "r") as xlsx_zf:
        shared_strings = run_e7._load_shared_strings(xlsx_zf)
        sheets = run_e7._get_workbook_sheets(xlsx_zf)

        for sheet_name, sheet_member in sheets:
            if progress_cb is not None:
                progress_cb(f"[parse] streaming worksheet '{sheet_name}' ({sheet_member}) ...")
            row_iter = run_e7.iter_xlsx_sheet_rows(xlsx_zf, sheet_member, shared_strings)
            try:
                header_row = next(row_iter)
            except StopIteration as exc:
                raise ValueError(f"Worksheet '{sheet_name}' is empty (no header row).") from exc

            col_map, matched_headers = run_e7._map_header_columns(header_row, sheet_name)
            sheet_schemas.append(
                {
                    "sheet_name": sheet_name,
                    "has_customer_id_col": "customer_id" in col_map,
                    "matched_columns": sorted(matched_headers.keys()),
                }
            )

            idx_inv = col_map["invoice_id"]
            idx_sc = col_map["stock_code"]
            idx_desc = col_map["description"]
            idx_qty = col_map["quantity"]
            idx_date = col_map["invoice_date"]
            idx_price = col_map["unit_price"]

            sheet_raw = 0
            for row in row_iter:
                sheet_raw += 1
                total_raw_rows += 1

                # 1. Valid timestamp
                inv_dt = run_e7._parse_invoice_date(row.get(idx_date))
                if inv_dt is None:
                    dropped_sequential["invalid_date"] += 1
                    continue

                # 2. Non-cancellation invoice
                inv_id = run_e7._normalize_id_cell(row.get(idx_inv))
                if not inv_id or inv_id[0] in ("C", "c"):
                    dropped_sequential["cancellation_invoice"] += 1
                    continue

                # 3. Positive quantity
                qty = run_e7._parse_finite_float(row.get(idx_qty))
                if qty is None or qty <= 0.0:
                    dropped_sequential["non_positive_quantity"] += 1
                    continue

                # 4. Positive price
                price = run_e7._parse_finite_float(row.get(idx_price))
                if price is None or price <= 0.0:
                    dropped_sequential["non_positive_price"] += 1
                    continue

                # 5. Valid StockCode
                stock_code = run_e7._normalize_id_cell(row.get(idx_sc)).upper()
                if not (
                    stock_code
                    and stock_code[0].isdigit()
                    and stock_code.isascii()
                    and stock_code.isalnum()
                ):
                    dropped_sequential["invalid_stock_code"] += 1
                    continue

                total_retained_rows += 1
                if inv_dt < split_boundary:
                    train_retained_rows += 1
                    inv_set = train_invoice_items.get(inv_id)
                    if inv_set is None:
                        train_invoice_items[inv_id] = {stock_code}
                    else:
                        inv_set.add(stock_code)

                    desc = run_e7._normalize_description(row.get(idx_desc))
                    if desc:
                        dc = train_desc_counts.get(stock_code)
                        if dc is None:
                            train_desc_counts[stock_code] = Counter({desc: 1})
                        else:
                            dc[desc] += 1
                else:
                    test_retained_rows += 1
                    inv_set = test_invoice_items.get(inv_id)
                    if inv_set is None:
                        test_invoice_items[inv_id] = {stock_code}
                    else:
                        inv_set.add(stock_code)

            raw_rows_per_sheet[sheet_name] = sheet_raw

    n_train_distinct_pairs = sum(len(s) for s in train_invoice_items.values())
    n_test_distinct_pairs = sum(len(s) for s in test_invoice_items.values())
    cross_boundary = set(train_invoice_items.keys()) & set(test_invoice_items.keys())

    # Train-only catalog construction (identical to E7)
    train_invoice_counts_all: Counter[str] = Counter()
    for sc_set in train_invoice_items.values():
        for sc in sc_set:
            train_invoice_counts_all[sc] += 1

    kept_stock_codes: list[str] = []
    for sc, cnt in train_invoice_counts_all.items():
        if cnt >= min_train_invoices and sc in train_desc_counts and train_desc_counts[sc]:
            kept_stock_codes.append(sc)
    kept_stock_codes.sort()

    catalog_descriptions: list[str] = []
    catalog_train_counts: dict[str, int] = {}
    for sc in kept_stock_codes:
        dc = train_desc_counts[sc]
        modal_desc = min(dc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        catalog_descriptions.append(modal_desc)
        catalog_train_counts[sc] = int(train_invoice_counts_all[sc])

    catalog_set = set(kept_stock_codes)

    # Distinct cleaned train invoices containing >= 1 catalog item (deterministic order)
    train_catalog_invoices: list[tuple[str, ...]] = []
    for inv_id in sorted(train_invoice_items.keys()):
        in_cat = tuple(sorted(sc for sc in train_invoice_items[inv_id] if sc in catalog_set))
        if in_cat:
            train_catalog_invoices.append(in_cat)

    # Eligible test invoices (excluding cross-boundary invoices)
    test_eligible_invoices: dict[str, list[str]] = {}
    for inv_id, sc_set in test_invoice_items.items():
        if inv_id in cross_boundary:
            continue
        in_cat = sorted(sc for sc in sc_set if sc in catalog_set)
        if min_basket_items <= len(in_cat) <= max_basket_items:
            test_eligible_invoices[inv_id] = in_cat

    cleaning_stats = {
        "sheets": sheet_schemas,
        "raw_rows_per_sheet": raw_rows_per_sheet,
        "total_raw_rows": total_raw_rows,
        "dropped_rows_sequential": dropped_sequential,
        "total_dropped_rows": sum(dropped_sequential.values()),
        "total_retained_rows": total_retained_rows,
        "train_retained_rows": train_retained_rows,
        "test_retained_rows": test_retained_rows,
        "train_distinct_invoices": len(train_invoice_items),
        "train_invoices_in_incidence": len(train_catalog_invoices),
        "test_distinct_invoices": len(test_invoice_items),
        "train_distinct_invoice_item_pairs": n_train_distinct_pairs,
        "test_distinct_invoice_item_pairs": n_test_distinct_pairs,
        "cross_boundary_invoices_excluded": len(cross_boundary),
        "n_catalog": len(kept_stock_codes),
        "n_eligible_test_invoices": len(test_eligible_invoices),
    }

    return PreparedE8RetailData(
        catalog_stock_codes=kept_stock_codes,
        catalog_descriptions=catalog_descriptions,
        train_invoice_counts=catalog_train_counts,
        train_catalog_invoices=train_catalog_invoices,
        test_eligible_invoices=test_eligible_invoices,
        cleaning_stats=cleaning_stats,
    )


def verify_e7_alignment(
    *,
    catalog_stock_codes: Sequence[str],
    catalog_descriptions: Sequence[str],
    n_eligible_test_invoices: int,
    n_queries_selected: int,
    expected_n_catalog: int = E8_EXPECTED_N_CATALOG,
    expected_n_eligible: int = E8_EXPECTED_N_ELIGIBLE,
    expected_n_queries: int = E8_EXPECTED_N_QUERIES,
    expected_catalog_fingerprint_sha256: str = E8_EXPECTED_CATALOG_FINGERPRINT_SHA256,
) -> str:
    """Verify exact alignment with E7 catalog/query counts and fingerprint (Abort Rule 2)."""
    n_catalog = len(catalog_stock_codes)
    if n_catalog != expected_n_catalog:
        raise ValueError(
            f"E7 alignment abort (Rule 2): n_catalog={n_catalog}, "
            f"expected {expected_n_catalog}."
        )
    if n_eligible_test_invoices != expected_n_eligible:
        raise ValueError(
            f"E7 alignment abort (Rule 2): n_eligible_test_invoices={n_eligible_test_invoices}, "
            f"expected {expected_n_eligible}."
        )
    if n_queries_selected != expected_n_queries:
        raise ValueError(
            f"E7 alignment abort (Rule 2): n_queries_selected={n_queries_selected}, "
            f"expected {expected_n_queries}."
        )

    fingerprint = run_e7.compute_catalog_fingerprint(
        catalog_stock_codes,
        catalog_descriptions,
        model_onnx_sha256=E8_FINGERPRINT_MODEL_ONNX_SHA256,
        tokenizer_json_sha256=E8_FINGERPRINT_TOKENIZER_JSON_SHA256,
        max_seq_length=E8_FINGERPRINT_MAX_SEQ_LENGTH,
    )
    if fingerprint != expected_catalog_fingerprint_sha256:
        raise ValueError(
            f"E7 alignment abort (Rule 2): catalog_fingerprint_sha256={fingerprint}, "
            f"expected {expected_catalog_fingerprint_sha256}."
        )
    return fingerprint


# ---------------------------------------------------------------------------
# Train-Only Collaborative Item Vectors (Section 4, Abort Rule 3)
# ---------------------------------------------------------------------------


def compute_collab_fingerprint(
    catalog_stock_codes: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    *,
    embedding_dim: int,
) -> str:
    """Compute a SHA-256 fingerprint of catalog items + train incidence without storing raw IDs."""
    digest = hashlib.sha256()
    header = json.dumps(
        {
            "n_catalog": len(catalog_stock_codes),
            "n_train_invoices": len(train_catalog_invoices),
            "embedding_dim": embedding_dim,
            "weighting": "1/sqrt(m_j)",
            "recipe": "gram_eigh_sign_canon_sqrt_eig_l2_f32",
        },
        sort_keys=True,
    )
    digest.update(header.encode("utf-8"))
    digest.update(b"\n")
    for sc in catalog_stock_codes:
        b = sc.encode("utf-8")
        digest.update(f"{len(b)}:".encode("ascii"))
        digest.update(b)
        digest.update(b"\n")
    digest.update(b"--invoices--\n")
    for inv_items in train_catalog_invoices:
        digest.update(f"{len(inv_items)}:".encode("ascii"))
        for sc in inv_items:
            b = sc.encode("utf-8")
            digest.update(f"{len(b)}:".encode("ascii"))
            digest.update(b)
            digest.update(b",")
        digest.update(b"\n")
    return digest.hexdigest()


def build_weighted_incidence_matrix(
    catalog_stock_codes: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
) -> Any:
    """Build float64 incidence matrix X of shape (N_catalog, M_invoices) with X[i, j] = 1/sqrt(m_j).

    Intended for small/medium inputs and direct unit testing; for large invoice counts,
    build_collaborative_gram_matrix computes G = X @ X.T in column blocks identically.
    """
    np = _import_numpy()
    n_catalog = len(catalog_stock_codes)
    item_to_idx = {sc: idx for idx, sc in enumerate(catalog_stock_codes)}
    valid_invoices: list[list[int]] = []
    for inv in train_catalog_invoices:
        indices = sorted({item_to_idx[sc] for sc in inv if sc in item_to_idx})
        if indices:
            valid_invoices.append(indices)

    n_inv = len(valid_invoices)
    x_mat = np.zeros((n_catalog, n_inv), dtype=np.float64)
    for j, indices in enumerate(valid_invoices):
        w = 1.0 / math.sqrt(len(indices))
        x_mat[indices, j] = w
    return x_mat


def build_collaborative_gram_matrix(
    catalog_stock_codes: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    *,
    block_size: int = E8_GRAM_BLOCK_SIZE,
) -> tuple[Any, int]:
    """Compute float64 Gram matrix G = X @ X.T where X[i, j] = 1/sqrt(m_j).

    Processes invoice columns in blocks of size `block_size` to avoid allocating
    a >1 GB dense X matrix while remaining mathematically identical to X @ X.T.
    Returns (G, n_invoices_used).
    """
    np = _import_numpy()
    n_catalog = len(catalog_stock_codes)
    item_to_idx = {sc: idx for idx, sc in enumerate(catalog_stock_codes)}

    valid_invoices: list[list[int]] = []
    for inv in train_catalog_invoices:
        indices = sorted({item_to_idx[sc] for sc in inv if sc in item_to_idx})
        if indices:
            valid_invoices.append(indices)

    n_inv = len(valid_invoices)
    g_mat = np.zeros((n_catalog, n_catalog), dtype=np.float64)
    if n_inv == 0:
        return g_mat, 0

    eff_block = max(1, min(block_size, n_inv))
    for start in range(0, n_inv, eff_block):
        batch = valid_invoices[start : start + eff_block]
        x_block = np.zeros((n_catalog, len(batch)), dtype=np.float64)
        for col, indices in enumerate(batch):
            x_block[indices, col] = 1.0 / math.sqrt(len(indices))
        g_mat += x_block @ x_block.T

    # Enforce exact floating-point symmetry
    g_mat = 0.5 * (g_mat + g_mat.T)
    return g_mat, n_inv


def canonicalize_eigenvector_signs(eigvecs: Any) -> Any:
    """Canonicalize column signs: largest-abs entry (ties -> smallest row index) made positive."""
    np = _import_numpy()
    vecs = np.array(eigvecs, dtype=np.float64, copy=True)
    if vecs.ndim != 2:
        raise ValueError(f"Expected 2D eigenvector matrix, got shape {vecs.shape}.")
    for r in range(vecs.shape[1]):
        col = vecs[:, r]
        p = int(np.argmax(np.abs(col)))
        if col[p] < 0.0:
            vecs[:, r] = -col
    return vecs


def validate_and_normalize_raw_vectors(
    e_raw: Any,
    *,
    norm_tolerance: float = E8_NORM_TOLERANCE,
) -> tuple[Any, dict[str, Any]]:
    """Validate E_raw (abort on zero-norm or non-finite rows), L2-normalize in float64,
    cast to float32, and verify finiteness and norm tolerance (Abort Rule 3)."""
    np = _import_numpy()
    arr = np.asarray(e_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"Collaborative vector abort (Rule 3): expected non-empty 2D E_raw, got {arr.shape}."
        )

    if not bool(np.isfinite(arr).all()):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(
            f"Collaborative vector abort (Rule 3): E_raw contains {n_bad} non-finite value(s) "
            "before normalization."
        )

    row_norms = np.linalg.norm(arr, axis=1)
    if not bool(np.isfinite(row_norms).all()):
        raise ValueError(
            "Collaborative vector abort (Rule 3): non-finite row L2 norm in E_raw."
        )
    zero_rows = np.where(row_norms == 0.0)[0]
    if zero_rows.size > 0:
        raise ValueError(
            f"Collaborative vector abort (Rule 3): {int(zero_rows.size)} row(s) of E_raw "
            "have zero L2 norm before normalization."
        )

    e_unit_f64 = arr / row_norms[:, None]
    e_unit_f32 = np.ascontiguousarray(e_unit_f64, dtype=np.float32)

    if not bool(np.isfinite(e_unit_f32).all()):
        raise ValueError(
            "Collaborative vector abort (Rule 3): float32 normalized vectors contain non-finite values."
        )

    f32_norms = np.linalg.norm(e_unit_f32.astype(np.float64), axis=1)
    max_abs_norm_error = float(np.max(np.abs(f32_norms - 1.0)))
    if not math.isfinite(max_abs_norm_error) or max_abs_norm_error > norm_tolerance:
        raise ValueError(
            f"Collaborative vector abort (Rule 3): float32 vectors fail unit-norm tolerance "
            f"(max_abs_norm_error={max_abs_norm_error} > {norm_tolerance})."
        )

    norm_diag = {
        "all_finite": True,
        "l2_normalized": True,
        "max_abs_norm_error": max_abs_norm_error,
        "min_l2_norm": float(np.min(f32_norms)),
        "max_l2_norm": float(np.max(f32_norms)),
    }
    return e_unit_f32, norm_diag


def compute_collaborative_vectors_from_gram(
    gram_matrix: Any,
    *,
    embedding_dim: int = E8_EMBEDDING_DIM,
    norm_tolerance: float = E8_NORM_TOLERANCE,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Compute float32 collaborative item vectors from symmetric float64 Gram matrix G.

    Steps (Section 4):
      1. total_gram_trace = trace(G) in float64.
      2. Symmetric eigendecomposition in float64, ordered descending.
      3. Top `embedding_dim` eigenpairs; clip negative eigenvalues at 0.0.
      4. Sign canonicalization per eigenvector (largest-abs, ties -> smallest index, positive).
      5. Scale by sqrt(lambda_r_clipped): E_raw[:, r] = u_r * sqrt(lambda_r_clipped).
      6. Abort if any row of E_raw is zero-norm or non-finite; L2-normalize in float64; cast float32.
    """
    np = _import_numpy()
    g = np.asarray(gram_matrix, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"Gram matrix must be square 2D, got shape {g.shape}.")
    n_items = g.shape[0]
    if embedding_dim < 1 or embedding_dim > n_items:
        raise ValueError(
            f"Invalid embedding_dim={embedding_dim} for n_items={n_items}."
        )
    if not bool(np.isfinite(g).all()):
        raise ValueError(
            "Collaborative vector abort (Rule 3): Gram matrix contains non-finite values."
        )

    total_gram_trace = float(np.trace(g))
    eigvals_asc, eigvecs_asc = np.linalg.eigh(g)
    eigvals_desc = eigvals_asc[::-1]
    eigvecs_desc = eigvecs_asc[:, ::-1]

    top_eigvals_raw = eigvals_desc[:embedding_dim]
    top_eigvecs = eigvecs_desc[:, :embedding_dim]

    n_neg_clipped = int(np.sum(top_eigvals_raw < 0.0))
    top_eigvals_clipped = np.maximum(top_eigvals_raw, 0.0)
    canon_eigvecs = canonicalize_eigenvector_signs(top_eigvecs)

    e_raw = canon_eigvecs * np.sqrt(top_eigvals_clipped)[None, :]
    e_f32, norm_diag = validate_and_normalize_raw_vectors(
        e_raw,
        norm_tolerance=norm_tolerance,
    )

    clipped_sum = float(np.sum(top_eigvals_clipped, dtype=np.float64))
    captured_trace_fraction = (
        clipped_sum / total_gram_trace if total_gram_trace > 0.0 else 0.0
    )
    eigenvalue_summary = {
        "embedding_dim": embedding_dim,
        "top_eigenvalue": float(top_eigvals_raw[0]),
        "last_selected_eigenvalue": float(top_eigvals_raw[-1]),
        "clipped_top_eigenvalue_sum": clipped_sum,
        "total_gram_trace": total_gram_trace,
        "captured_trace_fraction": captured_trace_fraction,
        "n_negative_eigenvalues_clipped": n_neg_clipped,
    }
    return e_f32, eigenvalue_summary, norm_diag


def compute_or_load_collaborative_vectors(
    *,
    catalog_stock_codes: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    vector_cache_dir: Path,
    embedding_dim: int = E8_EMBEDDING_DIM,
    norm_tolerance: float = E8_NORM_TOLERANCE,
    gram_block_size: int = E8_GRAM_BLOCK_SIZE,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Dataset, dict[str, Any], dict[str, Any], float]:
    """Compute or load cached float32 collaborative item vectors, then load offline via sid_doctor."""
    t0 = time.perf_counter()
    n_items = len(catalog_stock_codes)
    collab_fp = compute_collab_fingerprint(
        catalog_stock_codes,
        train_catalog_invoices,
        embedding_dim=embedding_dim,
    )

    npy_path = vector_cache_dir / f"e8_catalog_collab_svd{embedding_dim}.npy"
    meta_path = vector_cache_dir / f"e8_catalog_collab_svd{embedding_dim}.meta.json"

    reused_cache = False
    eigenvalue_summary: dict[str, Any] | None = None

    if npy_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            npy_sha, npy_bytes = run_e7.sha256_file(npy_path)
            if (
                meta.get("collab_fingerprint_sha256") == collab_fp
                and meta.get("n_catalog") == n_items
                and meta.get("embedding_dim") == embedding_dim
                and meta.get("dtype") == "float32"
                and meta.get("npy_sha256") == npy_sha
                and meta.get("npy_bytes") == npy_bytes
                and isinstance(meta.get("eigenvalue_summary"), dict)
            ):
                reused_cache = True
                eigenvalue_summary = meta["eigenvalue_summary"]
                if progress_cb is not None:
                    progress_cb(f"[collab] reusing cached collaborative vectors ({npy_path})")
        except (OSError, json.JSONDecodeError, ValueError):
            reused_cache = False

    if not reused_cache:
        np = _import_numpy()
        if progress_cb is not None:
            progress_cb(
                f"[collab] building float64 Gram matrix ({n_items}x{n_items}) "
                f"from {len(train_catalog_invoices)} train invoices ..."
            )
        g_mat, n_inv_used = build_collaborative_gram_matrix(
            catalog_stock_codes,
            train_catalog_invoices,
            block_size=gram_block_size,
        )
        if progress_cb is not None:
            progress_cb(
                f"[collab] running symmetric eigendecomposition (top d={embedding_dim}) ..."
            )
        e_f32, eigenvalue_summary, _norm_diag = compute_collaborative_vectors_from_gram(
            g_mat,
            embedding_dim=embedding_dim,
            norm_tolerance=norm_tolerance,
        )
        del g_mat

        vector_cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = npy_path.with_name(npy_path.name + ".tmp")
        with tmp_npy.open("wb") as f:
            np.save(f, e_f32)
        tmp_npy.replace(npy_path)
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)

        sidecar = {
            "schema_version": 1,
            "experiment": "E8",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "collab_fingerprint_sha256": collab_fp,
            "n_catalog": n_items,
            "n_train_invoices_in_incidence": n_inv_used,
            "embedding_dim": embedding_dim,
            "dtype": "float32",
            "npy_filename": npy_path.name,
            "npy_bytes": npy_bytes,
            "npy_sha256": npy_sha,
            "eigenvalue_summary": eigenvalue_summary,
        }
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
        tmp_meta.replace(meta_path)
    else:
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)

    # Single-source downstream load via stdlib sid_doctor.data.load_embeddings
    raw_ds = load_embeddings(npy_path)
    vec_checks = validate_dense_embeddings(
        raw_ds,
        expected_n_items=n_items,
        expected_dim=embedding_dim,
        norm_tolerance=norm_tolerance,
    )
    if not vec_checks["all_finite"] or not vec_checks["l2_normalized"]:
        raise ValueError(
            "Collaborative vector abort (Rule 3): cached float32 vectors failed "
            f"validation ({vec_checks})."
        )

    dataset = Dataset(
        item_ids=list(catalog_stock_codes),
        vectors=raw_ds.vectors,
        source=f"online_retail_ii:train_collab_svd{embedding_dim}",
        has_explicit_ids=True,
    )

    collab_runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assert eigenvalue_summary is not None
    vector_info = {
        "reused_cache": reused_cache,
        "collab_fingerprint_sha256": collab_fp,
        "npy_filename": npy_path.name,
        "npy_bytes": npy_bytes,
        "npy_sha256": npy_sha,
        "shape": [raw_ds.n_items, raw_ds.dim],
        "dtype": "float32",
        "max_abs_norm_error": vec_checks["max_abs_norm_error"],
        "min_l2_norm": vec_checks["min_l2_norm"],
        "max_l2_norm": vec_checks["max_l2_norm"],
        "all_finite": vec_checks["all_finite"],
        "l2_normalized": vec_checks["l2_normalized"],
    }
    return dataset, vector_info, eigenvalue_summary, collab_runtime_ms


# ---------------------------------------------------------------------------
# Query Vectors (Abort Rule 4), E7 Baseline Reuse & Hypothesis Verdict
# ---------------------------------------------------------------------------


def build_e8_query_vectors(
    queries: Sequence[Any],
    item_to_idx: dict[str, int],
    catalog_matrix: Any,
) -> Any:
    """Compute mean of context collaborative vectors (accumulated in float64) and L2-normalize.

    Abort Rule 4: raises ValueError immediately if any query has zero-norm or non-finite mean.
    """
    np = _import_numpy()
    mat_f64 = np.asarray(catalog_matrix, dtype=np.float64)
    dim = mat_f64.shape[1]
    q_mat = np.zeros((len(queries), dim), dtype=np.float64)
    for i, q in enumerate(queries):
        ctx_indices = [item_to_idx[sc] for sc in q.context]
        if not ctx_indices:
            raise ValueError(
                f"Query vector abort (Rule 4): query index {i} has empty context."
            )
        mean_vec = mat_f64[ctx_indices].mean(axis=0, dtype=np.float64)
        if not bool(np.isfinite(mean_vec).all()):
            raise ValueError(
                f"Query vector abort (Rule 4): query index {i} produced a non-finite mean vector."
            )
        norm = float(np.linalg.norm(mean_vec))
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError(
                f"Query vector abort (Rule 4): query index {i} produced a zero-norm "
                f"(or non-finite) mean vector (norm={norm})."
            )
        q_mat[i] = mean_vec / norm
    return q_mat


def load_reused_e7_baselines(
    e7_results_path: Path = DEFAULT_E7_RESULTS_PATH,
    *,
    expected_e7_exact_hit10: float = E8_REF_E7_EXACT_HIT10,
    expected_e7_rk24_hit10: float = E8_REF_E7_RK24_HIT10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load E7 reference baselines from E7 JSON without rerunning them, labeled reused_from_e7."""
    if not e7_results_path.exists():
        raise FileNotFoundError(
            f"E7 reference results JSON not found: {e7_results_path}."
        )
    e7_sha256, e7_bytes = run_e7.sha256_file(e7_results_path)
    e7_data = json.loads(e7_results_path.read_text(encoding="utf-8"))

    methods = e7_data["methods"]
    exact_hit10 = float(methods["exact_cosine"]["per_k"]["10"]["item_hit"])
    rk24_hit10 = float(
        methods["rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]["item_hit"]["mean"]
    )
    if not math.isclose(exact_hit10, expected_e7_exact_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"E7 reference mismatch: exact_cosine item_hit@10={exact_hit10}, "
            f"expected {expected_e7_exact_hit10}."
        )
    if not math.isclose(rk24_hit10, expected_e7_rk24_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"E7 reference mismatch: rkmeans K=24 mean item_hit@10={rk24_hit10}, "
            f"expected {expected_e7_rk24_hit10}."
        )

    reused_baselines = {
        "source_label": "reused_from_e7",
        "reused_from_e7": True,
        "exact_cosine": {
            "source_label": "reused_from_e7",
            "per_k": methods["exact_cosine"]["per_k"],
        },
        "train_popularity": {
            "source_label": "reused_from_e7",
            "per_k": methods["train_popularity"]["per_k"],
        },
        "rkmeans_constrained": {
            "source_label": "reused_from_e7",
            "aggregates": methods["rkmeans_constrained"]["aggregates"],
        },
    }
    e7_ref_meta = {
        "filename": e7_results_path.name,
        "observed_bytes": e7_bytes,
        "sha256": e7_sha256,
        "reused_from_e7": True,
    }
    return reused_baselines, e7_ref_meta


def evaluate_e8_hypothesis(
    *,
    h_collab_exact: float,
    h_collab_rk24: float,
    h_e7_exact: float = E8_REF_E7_EXACT_HIT10,
    h_e7_rk24: float = E8_REF_E7_RK24_HIT10,
) -> dict[str, Any]:
    """Evaluate preregistered E8 primary hypothesis (Section 7).

    SUPPORTED iff BOTH strict inequalities hold:
      H_collab_exact > 0.202 AND H_collab_rk24 > 0.06423583268583268.
    FALSIFIED if either fails (including equality).
    """
    beats_e7_exact = h_collab_exact > h_e7_exact
    beats_e7_rk24 = h_collab_rk24 > h_e7_rk24
    verdict = "SUPPORTED" if (beats_e7_exact and beats_e7_rk24) else "FALSIFIED"
    retention_vs_collab_exact = (
        h_collab_rk24 / h_collab_exact if h_collab_exact > 0.0 else None
    )
    return {
        "verdict": verdict,
        "H_collab_exact": h_collab_exact,
        "H_collab_rk24": h_collab_rk24,
        "H_e7_exact": h_e7_exact,
        "H_e7_rk24": h_e7_rk24,
        "beats_e7_exact": beats_e7_exact,
        "beats_e7_rk24": beats_e7_rk24,
        "delta_exact_vs_e7": h_collab_exact - h_e7_exact,
        "delta_rk24_vs_e7": h_collab_rk24 - h_e7_rk24,
        "descriptive_retention_ratio_vs_collab_exact": retention_vs_collab_exact,
    }


# ---------------------------------------------------------------------------
# End-to-End Experiment Runner
# ---------------------------------------------------------------------------


def run_e8_core(
    *,
    catalog_dataset: Dataset,
    queries: Sequence[Any],
    levels: int = E8_LEVELS,
    codebook_sizes: Sequence[int] = E8_CODEBOOK_SIZES,
    seeds: Sequence[int] = E8_SEEDS,
    max_iter: int = E8_MAX_ITER,
    beam_width: int = E8_BEAM_WIDTH,
    num_results: int = E8_NUM_RESULTS,
    ks: Sequence[int] = E8_KS,
    primary_k: int = E8_PRIMARY_K,
    h_e7_exact: float = E8_REF_E7_EXACT_HIT10,
    h_e7_rk24: float = E8_REF_E7_RK24_HIT10,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run E8 collaborative methods (collab_exact_cosine and collab_rkmeans_constrained)."""
    np = _import_numpy()

    stock_codes = catalog_dataset.item_ids
    item_to_idx = {sc: idx for idx, sc in enumerate(stock_codes)}
    # Single-source float32 values promoted losslessly to float64 for dot products & query means
    catalog_matrix = np.asarray(catalog_dataset.vectors, dtype=np.float32).astype(
        np.float64
    )
    query_matrix = build_e8_query_vectors(queries, item_to_idx, catalog_matrix)

    if progress_cb is not None:
        progress_cb(
            f"[exact] running collab_exact_cosine on {len(queries)} queries ..."
        )
    exact_metrics, exact_ms = run_e7.run_exact_cosine_baseline(
        queries,
        stock_codes,
        item_to_idx,
        catalog_matrix,
        query_matrix,
        num_results=num_results,
        ks=ks,
    )

    rkmeans_runs: dict[str, list[dict[str, Any]]] = {}
    rkmeans_aggregates: dict[str, dict[str, Any]] = {}
    total_tokenize_ms = 0.0
    total_decode_ms = 0.0
    total_eval_ms = 0.0

    for k_cb in codebook_sizes:
        k_key = str(k_cb)
        runs_for_k: list[dict[str, Any]] = []
        for seed in seeds:
            if progress_cb is not None:
                progress_cb(
                    f"[rkmeans] fitting collab K={k_cb}, L={levels}, seed={seed} ..."
                )
            t_tok = time.perf_counter()
            tok = RKMeansTokenizer(
                levels=levels,
                codebook_size=k_cb,
                max_iter=max_iter,
                seed=seed,
                balanced=False,
            )
            tok_res = tok.fit_transform(catalog_dataset)
            tok_ms = round((time.perf_counter() - t_tok) * 1000.0, 2)
            total_tokenize_ms += tok_ms

            base_codes = tok_res.base_codes
            item_to_sid = dict(zip(stock_codes, base_codes))
            global_group_sizes = Counter(base_codes)
            unique_sids = len(global_group_sizes)
            n_cat = len(stock_codes)
            group_size_vals = list(global_group_sizes.values())
            pre_suffix_collision_rate = (n_cat - unique_sids) / n_cat
            max_group_size = max(group_size_vals)
            mean_group_size = n_cat / unique_sids

            trie = PrefixTrie(base_codes)
            codebook_arrays = [
                np.asarray(cb, dtype=np.float64) for cb in tok_res.codebooks
            ]

            t_dec = time.perf_counter()
            preds_per_query: list[tuple[tuple[int, ...], ...]] = []
            for q_idx in range(len(queries)):
                score_fn = run_e7.make_numpy_residual_centroid_score_fn(
                    query_matrix[q_idx], codebook_arrays
                )
                beam_results = constrained_beam_search(
                    trie,
                    score_fn,
                    beam_width=beam_width,
                    num_results=num_results,
                )
                preds_per_query.append(tuple(br.code for br in beam_results))
            dec_ms = round((time.perf_counter() - t_dec) * 1000.0, 2)
            total_decode_ms += dec_ms

            t_ev = time.perf_counter()
            cce_res = run_e7.evaluate_context_excluded_cce(
                item_to_sid=item_to_sid,
                global_group_sizes=global_group_sizes,
                queries=queries,
                predictions_per_query=preds_per_query,
                ks=ks,
            )
            ev_ms = round((time.perf_counter() - t_ev) * 1000.0, 2)
            total_eval_ms += ev_ms

            # Abort Rule 5: Decoder bug abort
            for cutoff_k in ks:
                dup_rate = cce_res["per_k"][str(cutoff_k)]["duplicate_prediction_rate"]
                if dup_rate > 0.0:
                    raise RuntimeError(
                        f"Decoder bug abort (Rule 5): constrained_beam_search produced "
                        f"duplicate_prediction_rate={dup_rate} > 0.0 at K={k_cb}, seed={seed}, "
                        f"cutoff={cutoff_k}."
                    )

            run_record = {
                "codebook_size": k_cb,
                "seed": seed,
                "final_reconstruction_mse": (
                    tok_res.level_mse[-1] if tok_res.level_mse else None
                ),
                "diagnostics": {
                    "unique_catalog_sids": unique_sids,
                    "pre_suffix_collision_rate": pre_suffix_collision_rate,
                    "max_collision_group_size": max_group_size,
                    "mean_collision_group_size": mean_group_size,
                    "colliding_target_queries": cce_res["colliding_target_queries"],
                    "colliding_target_query_rate": cce_res["colliding_target_query_rate"],
                },
                "per_k": cce_res["per_k"],
                "runtimes_ms": {
                    "tokenize": tok_ms,
                    "decode": dec_ms,
                    "evaluate": ev_ms,
                },
            }
            runs_for_k.append(run_record)

        rkmeans_runs[k_key] = runs_for_k
        rkmeans_aggregates[k_key] = run_e7._aggregate_seed_runs(runs_for_k, ks=ks)

    primary_k_key = str(primary_k)
    h_collab_exact = float(exact_metrics[primary_k_key]["item_hit"])
    target_cb_key = str(max(codebook_sizes))
    h_collab_rk24 = float(
        rkmeans_aggregates[target_cb_key]["per_k"][primary_k_key]["item_hit"]["mean"]
    )
    hypothesis = evaluate_e8_hypothesis(
        h_collab_exact=h_collab_exact,
        h_collab_rk24=h_collab_rk24,
        h_e7_exact=h_e7_exact,
        h_e7_rk24=h_e7_rk24,
    )

    return {
        "methods": {
            "collab_exact_cosine": {
                "per_k": exact_metrics,
                "runtime_ms": exact_ms,
            },
            "collab_rkmeans_constrained": {
                "per_k_codebook_runs": rkmeans_runs,
                "aggregates": rkmeans_aggregates,
            },
        },
        "hypothesis": hypothesis,
        "stage_runtimes_ms": {
            "exact_cosine": exact_ms,
            "tokenize": round(total_tokenize_ms, 2),
            "decode": round(total_decode_ms, 2),
            "evaluate": round(total_eval_ms, 2),
        },
    }


def run_e8_experiment(
    *,
    zip_path: Path = DEFAULT_ZIP_PATH,
    vector_cache_dir: Path = DEFAULT_VECTOR_CACHE_DIR,
    e7_results_path: Path = DEFAULT_E7_RESULTS_PATH,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute full preregistered experiment E8 end-to-end."""
    t_total = time.perf_counter()

    # Load and validate reused E7 reference baselines first (fail fast if missing)
    reused_e7_baselines, e7_ref_meta = load_reused_e7_baselines(e7_results_path)

    # Abort Rule 1: Source integrity verification before modeling
    if progress_cb is not None:
        progress_cb("[verify] verifying dataset zip and xlsx sizes and SHA-256 hashes ...")
    hashes, xlsx_bytes = verify_e8_source_integrity(zip_path=zip_path)
    hashes["e7_reference_json"] = e7_ref_meta

    # Parse & clean xlsx using E7 helpers
    t_parse = time.perf_counter()
    prepared = parse_and_prepare_e8_xlsx_stream(
        io.BytesIO(xlsx_bytes),
        split_boundary=E8_SPLIT_BOUNDARY,
        min_train_invoices=E8_MIN_TRAIN_INVOICES,
        min_basket_items=E8_MIN_BASKET_ITEMS,
        max_basket_items=E8_MAX_BASKET_ITEMS,
        progress_cb=progress_cb,
    )
    del xlsx_bytes
    parse_clean_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)

    queries, ctx_size_dist = run_e7.select_basket_queries(
        prepared.test_eligible_invoices,
        max_queries=E8_MAX_QUERIES,
    )

    # Abort Rule 2: Exact E7 alignment verification before any modeling
    if progress_cb is not None:
        progress_cb("[verify] verifying exact E7 catalog/query counts and fingerprint ...")
    catalog_fingerprint_sha256 = verify_e7_alignment(
        catalog_stock_codes=prepared.catalog_stock_codes,
        catalog_descriptions=prepared.catalog_descriptions,
        n_eligible_test_invoices=len(prepared.test_eligible_invoices),
        n_queries_selected=len(queries),
    )
    hashes["catalog_fingerprint_sha256"] = catalog_fingerprint_sha256

    # Compute or load cached float32 collaborative vectors (Abort Rule 3)
    catalog_dataset, vector_info, eigenvalue_summary, collab_ms = (
        compute_or_load_collaborative_vectors(
            catalog_stock_codes=prepared.catalog_stock_codes,
            train_catalog_invoices=prepared.train_catalog_invoices,
            vector_cache_dir=vector_cache_dir,
            embedding_dim=E8_EMBEDDING_DIM,
            norm_tolerance=E8_NORM_TOLERANCE,
            gram_block_size=E8_GRAM_BLOCK_SIZE,
            progress_cb=progress_cb,
        )
    )
    hashes["collab_vectors_npy"] = {
        "filename": vector_info["npy_filename"],
        "observed_bytes": vector_info["npy_bytes"],
        "sha256": vector_info["npy_sha256"],
        "shape": vector_info["shape"],
        "dtype": vector_info["dtype"],
        "max_abs_norm_error": vector_info["max_abs_norm_error"],
        "collab_fingerprint_sha256": vector_info["collab_fingerprint_sha256"],
        "reused_cache": vector_info["reused_cache"],
    }

    # Run collaborative exact cosine + RK-Means constrained beam search (Abort Rules 4 & 5)
    core = run_e8_core(
        catalog_dataset=catalog_dataset,
        queries=queries,
        levels=E8_LEVELS,
        codebook_sizes=E8_CODEBOOK_SIZES,
        seeds=E8_SEEDS,
        max_iter=E8_MAX_ITER,
        beam_width=E8_BEAM_WIDTH,
        num_results=E8_NUM_RESULTS,
        ks=E8_KS,
        primary_k=E8_PRIMARY_K,
        h_e7_exact=E8_REF_E7_EXACT_HIT10,
        h_e7_rk24=E8_REF_E7_RK24_HIT10,
        progress_cb=progress_cb,
    )

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    cleaning_and_split = {
        **prepared.cleaning_stats,
        "n_queries_selected": len(queries),
        "context_size_distribution": ctx_size_dist,
        "e7_alignment_verified": True,
    }

    provenance = {
        "dataset_name": E8_DATASET_NAME,
        "citation": E8_DATASET_CITATION,
        "license": E8_DATASET_LICENSE,
        "download_url": E8_DATASET_URL,
        "collaborative_method": (
            "train-only binary incidence weighted 1/sqrt(m_j), float64 Gram eigh top-128, "
            "clip<0, sign-canonicalized, sqrt-eigenvalue scaled, L2-normalized float32"
        ),
        "e7_reference_results": {
            "path": str(e7_results_path),
            "sha256": e7_ref_meta["sha256"],
            "source_label": "reused_from_e7",
            "reused_from_e7": True,
        },
    }

    config = {
        "split_boundary": E8_SPLIT_BOUNDARY.isoformat(sep=" "),
        "min_train_invoices": E8_MIN_TRAIN_INVOICES,
        "max_queries": E8_MAX_QUERIES,
        "min_basket_items": E8_MIN_BASKET_ITEMS,
        "max_basket_items": E8_MAX_BASKET_ITEMS,
        "expected_n_catalog": E8_EXPECTED_N_CATALOG,
        "expected_n_eligible": E8_EXPECTED_N_ELIGIBLE,
        "expected_n_queries": E8_EXPECTED_N_QUERIES,
        "expected_catalog_fingerprint_sha256": E8_EXPECTED_CATALOG_FINGERPRINT_SHA256,
        "embedding_dim": E8_EMBEDDING_DIM,
        "incidence_weighting": "1/sqrt(m_j)",
        "norm_tolerance": E8_NORM_TOLERANCE,
        "levels": E8_LEVELS,
        "codebook_sizes": list(E8_CODEBOOK_SIZES),
        "seeds": list(E8_SEEDS),
        "max_iter": E8_MAX_ITER,
        "balanced": False,
        "beam_width": E8_BEAM_WIDTH,
        "num_results": E8_NUM_RESULTS,
        "ks": list(E8_KS),
        "primary_k": E8_PRIMARY_K,
        "hypothesis_thresholds": {
            "H_e7_exact": E8_REF_E7_EXACT_HIT10,
            "H_e7_rk24": E8_REF_E7_RK24_HIT10,
            "operator": "strict_greater_both",
        },
    }

    return {
        "schema_version": 1,
        "experiment": "E8",
        "status": "completed",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provenance": provenance,
        "hashes": hashes,
        "config": config,
        "cleaning_and_split": cleaning_and_split,
        "collaborative_vectors": {
            "eigenvalue_summary": eigenvalue_summary,
            "validation": {
                "all_finite": vector_info["all_finite"],
                "l2_normalized": vector_info["l2_normalized"],
                "max_abs_norm_error": vector_info["max_abs_norm_error"],
                "min_l2_norm": vector_info["min_l2_norm"],
                "max_l2_norm": vector_info["max_l2_norm"],
            },
        },
        "methods": core["methods"],
        "reused_e7_baselines": reused_e7_baselines,
        "hypothesis": core["hypothesis"],
        "runtimes_ms": {
            "parse_and_clean": parse_clean_ms,
            "collab_vectors": collab_ms,
            **core["stage_runtimes_ms"],
            "total": total_ms,
        },
        "bug_fix_log": [],
        "limitations": E8_LIMITATIONS,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e8.py",
        description=(
            "Run preregistered experiment E8 (UCI Online Retail II train-only "
            "collaborative embeddings vs. E7 description embeddings under RK-Means SID)."
        ),
    )
    parser.add_argument(
        "--zip-path",
        type=str,
        default=str(DEFAULT_ZIP_PATH),
        help=f"Path to cached UCI Online Retail II zip (default: {DEFAULT_ZIP_PATH}).",
    )
    parser.add_argument(
        "--vector-cache-dir",
        type=str,
        default=str(DEFAULT_VECTOR_CACHE_DIR),
        help=f"Directory for cached collaborative .npy + metadata (default: {DEFAULT_VECTOR_CACHE_DIR}).",
    )
    parser.add_argument(
        "--e7-results",
        type=str,
        default=str(DEFAULT_E7_RESULTS_PATH),
        help=f"Path to E7 reference results JSON (default: {DEFAULT_E7_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Offline mode (E8 never makes network calls; flag accepted for CLI consistency).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write aggregate-only JSON results (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress lines.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    cs = result["cleaning_and_split"]
    hyp = result["hypothesis"]
    methods = result["methods"]
    rt = result["runtimes_ms"]
    eig = result["collaborative_vectors"]["eigenvalue_summary"]
    k12 = methods["collab_rkmeans_constrained"]["aggregates"]["12"]["per_k"]["10"]
    k24 = methods["collab_rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]

    print(
        f"E8 complete | N_catalog={cs['n_catalog']} | N_queries={cs['n_queries_selected']} | "
        f"verdict={hyp['verdict']} | runtime={rt['total'] / 1000.0:.1f} s"
    )
    print(
        f"  collab_vectors   lambda_0={eig['top_eigenvalue']:.4f} | "
        f"lambda_127={eig['last_selected_eigenvalue']:.4f} | "
        f"trace_captured={eig['captured_trace_fraction'] * 100:.2f}%"
    )
    print(
        f"  collab_exact     item_hit@10={hyp['H_collab_exact']:.4f} "
        f"(vs E7 reused_from_e7 {hyp['H_e7_exact']:.4f})"
    )
    print(
        f"  collab_rk K=12   item_hit@10={k12['item_hit']['mean']:.4f} "
        f"(sid_hit@10={k12['sid_hit']['mean']:.4f}, inv@10={k12['invalid_prediction_rate']['mean']:.4f})"
    )
    print(
        f"  collab_rk K=24   item_hit@10={hyp['H_collab_rk24']:.4f} "
        f"(vs E7 reused_from_e7 {hyp['H_e7_rk24']:.4f}, "
        f"sid_hit@10={k24['sid_hit']['mean']:.4f}, inv@10={k24['invalid_prediction_rate']['mean']:.4f})"
    )
    print(
        f"  Hypothesis: exact>{hyp['H_e7_exact']:.4f} ({hyp['beats_e7_exact']}), "
        f"rk24>{hyp['H_e7_rk24']:.6f} ({hyp['beats_e7_rk24']}) => {hyp['verdict']}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    progress_cb = None if args.quiet else (lambda msg: print(msg, flush=True))

    try:
        result = run_e8_experiment(
            zip_path=Path(args.zip_path),
            vector_cache_dir=Path(args.vector_cache_dir),
            e7_results_path=Path(args.e7_results),
            progress_cb=progress_cb,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _print_summary(result)
        print(f"Saved aggregate-only results JSON to: {out_path}")
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
