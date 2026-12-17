#!/usr/bin/env python3
"""Run preregistered experiment E10: Small Trained Linear Autoregressive SID Model
vs. E8 Zero-Parameter Residual-Centroid Scorer (UCI Online Retail II).

Implements the exact preregistered protocol in experiments/E10_PROTOCOL.md.
Reuses cleaning, splitting, catalog, query selection, collaborative-vector,
and per-query context-excluded CCE code paths from experiments/run_e7.py and
experiments/run_e8.py. Uses numpy only inside .venv for linear softmax head
training and exact trie-valid scoring, while core tokenization, trie, and
validation primitives come from src/sid_doctor/.

Usage:
    .venv/bin/python experiments/run_e10.py
    PYTHONPATH=src .venv/bin/python experiments/run_e10.py --offline --output experiments/results/e10_online_retail_ii_linear_sid.json
"""

from __future__ import annotations

import argparse
import datetime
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

_REPO_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from sid_doctor.data import Dataset, load_embeddings
from sid_doctor.stability import validate_dense_embeddings
from sid_doctor.tokenizer import RKMeansTokenizer
from sid_doctor.trie import PrefixTrie


def _load_sibling(module_name: str, alt_name: str, filename: str) -> Any:
    """Import a sibling script in experiments/ regardless of sys.path."""
    existing = sys.modules.get(module_name) or sys.modules.get(alt_name)
    if existing is not None:
        return existing
    script_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load sibling module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


run_e7 = _load_sibling("run_e7", "run_e7_script", "run_e7.py")
run_e8 = _load_sibling("run_e8", "run_e8_script", "run_e8.py")

# ---------------------------------------------------------------------------
# Preregistered Constants (experiments/E10_PROTOCOL.md)
# ---------------------------------------------------------------------------

E10_DATASET_NAME = run_e7.E7_DATASET_NAME
E10_DATASET_CITATION = run_e7.E7_DATASET_CITATION
E10_DATASET_LICENSE = run_e7.E7_DATASET_LICENSE
E10_DATASET_URL = run_e7.E7_DATASET_URL

# Source integrity targets (Section 2, Abort Rule 1)
E10_ZIP_EXPECTED_BYTES = 45_622_418
E10_ZIP_EXPECTED_SHA256 = (
    "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
)
E10_XLSX_FILENAME = run_e7.E7_XLSX_FILENAME
E10_XLSX_EXPECTED_BYTES = 45_622_278
E10_XLSX_EXPECTED_SHA256 = (
    "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
)

# Exact E8 alignment targets (Section 3, Abort Rule 2)
E10_EXPECTED_N_CATALOG = 4230
E10_EXPECTED_N_ELIGIBLE = 1437
E10_EXPECTED_N_QUERIES = 500
E10_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE = 33930
E10_EXPECTED_CATALOG_FINGERPRINT_SHA256 = (
    "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"
)
E10_FINGERPRINT_MODEL_ONNX_SHA256 = (
    "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
)
E10_FINGERPRINT_TOKENIZER_JSON_SHA256 = (
    "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
)
E10_FINGERPRINT_MAX_SEQ_LENGTH = 256
E10_EXPECTED_COLLAB_FINGERPRINT_SHA256 = (
    "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"
)

# Cached E8 collaborative vector metadata (Section 4, Abort Rule 3)
E10_COLLAB_NPY_FILENAME = "e8_catalog_collab_svd128.npy"
E10_COLLAB_META_FILENAME = "e8_catalog_collab_svd128.meta.json"
E10_COLLAB_EXPECTED_BYTES = 2_165_888
E10_COLLAB_EXPECTED_SHA256 = (
    "f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e"
)
E10_EMBEDDING_DIM = 128
E10_NORM_TOLERANCE = 0.001

# Cleaning, split, query, and training-pair constants (Section 3 & 4)
E10_SPLIT_BOUNDARY = run_e7.E7_SPLIT_BOUNDARY
E10_MIN_TRAIN_INVOICES = run_e7.E7_MIN_TRAIN_INVOICES
E10_MAX_QUERIES = run_e7.E7_MAX_QUERIES
E10_MIN_BASKET_ITEMS = run_e7.E7_MIN_BASKET_ITEMS
E10_MAX_BASKET_ITEMS = run_e7.E7_MAX_BASKET_ITEMS
E10_MAX_TRAIN_PAIRS = 8000

# RK-Means tokenizer constants (Section 4, Abort Rule 3)
E10_LEVELS = 3
E10_CODEBOOK_SIZE = 24
E10_SEEDS: tuple[int, ...] = (0, 1, 2)
E10_MAX_ITER = 20
E10_BALANCED = False
E10_EXPECTED_UNIQUE_CATALOG_SIDS: dict[int, int] = {
    0: 1840,
    1: 1790,
    2: 1643,
}

# Linear autoregressive SID model & GD hyperparameters (Section 5)
E10_HEAD1_DIM = E10_EMBEDDING_DIM  # 128
E10_HEAD2_DIM = E10_EMBEDDING_DIM + E10_CODEBOOK_SIZE  # 152
E10_HEAD3_DIM = E10_EMBEDDING_DIM + 2 * E10_CODEBOOK_SIZE  # 176
E10_TOTAL_PARAMS = (
    (E10_HEAD1_DIM + 1) * E10_CODEBOOK_SIZE
    + (E10_HEAD2_DIM + 1) * E10_CODEBOOK_SIZE
    + (E10_HEAD3_DIM + 1) * E10_CODEBOOK_SIZE
)  # 11,016
E10_L2_LAMBDA = 1e-4
E10_LEARNING_RATE = 0.5
E10_EPOCHS = 300

# Decoding & evaluation constants (Section 5 & 7)
E10_NUM_RESULTS = 10
E10_KS: tuple[int, ...] = (5, 10)
E10_PRIMARY_K = 10

# Committed E8 reference baseline constants (Section 5 & 8, Abort Rule 6)
E10_E8_RESULTS_EXPECTED_BYTES = 41_710
E10_E8_RESULTS_EXPECTED_SHA256 = (
    "2914fab925709398eff93b3039a0407a7560db9a2aa03db6d23f0a623cbff02b"
)
E10_REF_E8_RK24_HIT10 = 0.12333745175205219

DEFAULT_ZIP_PATH = run_e7.DEFAULT_ZIP_PATH
DEFAULT_VECTOR_CACHE_DIR = Path(".cache") / "online_retail_ii"
DEFAULT_E8_RESULTS_PATH = (
    Path("experiments") / "results" / "e8_online_retail_ii_collab.json"
)
DEFAULT_OUTPUT = Path("experiments") / "results" / "e10_online_retail_ii_linear_sid.json"

E10_LIMITATIONS: list[str] = [
    "Linear model, not a seq2seq neural network or transformer: the trained predictor consists of three small teacher-forced linear softmax heads over mean-pooled collaborative context vectors and one-hot prefix tokens, not a nonlinear seq2seq encoder-decoder or transformer generative recommender.",
    "Single UK wholesale corpus: UCI Online Retail II reflects one UK online wholesale/gift retailer (2009-2011); results do not generalize across domains, catalogs, or interaction regimes.",
    "Single fixed recipe without tuning: E10 tests one untuned model and optimization recipe (lr=0.5, lambda=1e-4, 300 full-batch GD epochs, <= 8,000 train pairs, zero init, 128-dim E8 collaborative vectors); neither positive nor negative results imply optimality for linear or nonlinear SID models.",
    "Basket proxy with hashed target & small evaluation scale (500 queries, 3 seeds): holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction, and 500 queries with 3 tokenizer seeds limit statistical precision for small differences.",
    "CCE uniform-within-collision-group assumption: fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.",
    "No novelty & no general downstream claim: CCE is due to Zhang et al. (arXiv:2605.25330v2, CIKM 2026); E10 makes no novelty claim and no general downstream recommendation quality claim.",
]


def _import_numpy() -> Any:
    """Lazily import numpy with a clear venv error message if unavailable."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Missing required optional dependency for E10: numpy. "
            "Run with `.venv/bin/python experiments/run_e10.py ...`."
        ) from exc
    return np


# ---------------------------------------------------------------------------
# Workbook Parsing & Cleaning (Reuses run_e7 Helpers, Retains Train Invoices)
# ---------------------------------------------------------------------------


@dataclass
class PreparedE10RetailData:
    """Cleaned, split, and cataloged UCI Online Retail II data for E10."""

    catalog_stock_codes: list[str]
    catalog_descriptions: list[str]
    train_invoice_counts: dict[str, int]
    train_catalog_invoices: list[tuple[str, ...]]
    train_eligible_invoices: dict[str, list[str]]
    test_eligible_invoices: dict[str, list[str]]
    cleaning_stats: dict[str, Any]


def parse_and_prepare_e10_xlsx_stream(
    xlsx_bytes_io: io.BytesIO,
    *,
    split_boundary: datetime.datetime = E10_SPLIT_BOUNDARY,
    min_train_invoices: int = E10_MIN_TRAIN_INVOICES,
    min_basket_items: int = E10_MIN_BASKET_ITEMS,
    max_basket_items: int = E10_MAX_BASKET_ITEMS,
    progress_cb: Callable[[str], None] | None = None,
) -> PreparedE10RetailData:
    """Stream-parse an Online Retail II workbook using run_e7 cleaning/splitting helpers.

    Retains both train_catalog_invoices (for E8 incidence fingerprint/recompute)
    and train_eligible_invoices (train-split invoices with 3..10 catalog items
    for E10 training pair construction).
    """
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
                progress_cb(
                    f"[parse] streaming worksheet '{sheet_name}' ({sheet_member}) ..."
                )
            row_iter = run_e7.iter_xlsx_sheet_rows(xlsx_zf, sheet_member, shared_strings)
            try:
                header_row = next(row_iter)
            except StopIteration as exc:
                raise ValueError(
                    f"Worksheet '{sheet_name}' is empty (no header row)."
                ) from exc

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

    # Train-only catalog construction (identical to E7/E8)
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

    # Train invoices in incidence (deterministic order) + train-eligible invoices (3..10 catalog items)
    train_catalog_invoices: list[tuple[str, ...]] = []
    train_eligible_invoices: dict[str, list[str]] = {}
    for inv_id in sorted(train_invoice_items.keys()):
        in_cat = sorted(sc for sc in train_invoice_items[inv_id] if sc in catalog_set)
        if in_cat:
            train_catalog_invoices.append(tuple(in_cat))
            if min_basket_items <= len(in_cat) <= max_basket_items:
                train_eligible_invoices[inv_id] = in_cat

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
        "n_eligible_train_invoices": len(train_eligible_invoices),
        "test_distinct_invoices": len(test_invoice_items),
        "train_distinct_invoice_item_pairs": n_train_distinct_pairs,
        "test_distinct_invoice_item_pairs": n_test_distinct_pairs,
        "cross_boundary_invoices_excluded": len(cross_boundary),
        "n_catalog": len(kept_stock_codes),
        "n_eligible_test_invoices": len(test_eligible_invoices),
    }

    return PreparedE10RetailData(
        catalog_stock_codes=kept_stock_codes,
        catalog_descriptions=catalog_descriptions,
        train_invoice_counts=catalog_train_counts,
        train_catalog_invoices=train_catalog_invoices,
        train_eligible_invoices=train_eligible_invoices,
        test_eligible_invoices=test_eligible_invoices,
        cleaning_stats=cleaning_stats,
    )


# ---------------------------------------------------------------------------
# E8 Alignment & Reference Baseline Verification (Abort Rules 2 & 6)
# ---------------------------------------------------------------------------


def verify_e8_alignment(
    *,
    catalog_stock_codes: Sequence[str],
    catalog_descriptions: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    n_eligible_test_invoices: int,
    n_queries_selected: int,
    expected_n_catalog: int = E10_EXPECTED_N_CATALOG,
    expected_n_eligible: int = E10_EXPECTED_N_ELIGIBLE,
    expected_n_queries: int = E10_EXPECTED_N_QUERIES,
    expected_train_invoices_in_incidence: int = E10_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE,
    expected_catalog_fingerprint_sha256: str = E10_EXPECTED_CATALOG_FINGERPRINT_SHA256,
    expected_collab_fingerprint_sha256: str = E10_EXPECTED_COLLAB_FINGERPRINT_SHA256,
    collab_embedding_dim: int = E10_EMBEDDING_DIM,
) -> tuple[str, str]:
    """Verify exact alignment with committed E8 counts and fingerprints (Abort Rule 2)."""
    n_catalog = len(catalog_stock_codes)
    if n_catalog != expected_n_catalog:
        raise ValueError(
            f"E8 alignment abort (Rule 2): n_catalog={n_catalog}, "
            f"expected {expected_n_catalog}."
        )
    if n_eligible_test_invoices != expected_n_eligible:
        raise ValueError(
            f"E8 alignment abort (Rule 2): n_eligible_test_invoices={n_eligible_test_invoices}, "
            f"expected {expected_n_eligible}."
        )
    if n_queries_selected != expected_n_queries:
        raise ValueError(
            f"E8 alignment abort (Rule 2): n_queries_selected={n_queries_selected}, "
            f"expected {expected_n_queries}."
        )
    n_train_incidence = len(train_catalog_invoices)
    if n_train_incidence != expected_train_invoices_in_incidence:
        raise ValueError(
            f"E8 alignment abort (Rule 2): "
            f"train_invoices_in_incidence={n_train_incidence}, "
            f"expected {expected_train_invoices_in_incidence}."
        )

    catalog_fp = run_e7.compute_catalog_fingerprint(
        catalog_stock_codes,
        catalog_descriptions,
        model_onnx_sha256=E10_FINGERPRINT_MODEL_ONNX_SHA256,
        tokenizer_json_sha256=E10_FINGERPRINT_TOKENIZER_JSON_SHA256,
        max_seq_length=E10_FINGERPRINT_MAX_SEQ_LENGTH,
    )
    if catalog_fp != expected_catalog_fingerprint_sha256:
        raise ValueError(
            f"E8 alignment abort (Rule 2): catalog_fingerprint_sha256={catalog_fp}, "
            f"expected {expected_catalog_fingerprint_sha256}."
        )

    collab_fp = run_e8.compute_collab_fingerprint(
        catalog_stock_codes,
        train_catalog_invoices,
        embedding_dim=collab_embedding_dim,
    )
    if collab_fp != expected_collab_fingerprint_sha256:
        raise ValueError(
            f"E8 alignment abort (Rule 2): collab_fingerprint_sha256={collab_fp}, "
            f"expected {expected_collab_fingerprint_sha256}."
        )

    return catalog_fp, collab_fp


def load_reused_e8_baseline(
    *,
    e8_results_path: Path = DEFAULT_E8_RESULTS_PATH,
    expected_bytes: int | None = E10_E8_RESULTS_EXPECTED_BYTES,
    expected_sha256: str | None = E10_E8_RESULTS_EXPECTED_SHA256,
    expected_e8_rk24_hit10: float = E10_REF_E8_RK24_HIT10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and verify committed E8 baseline without rerunning it (Abort Rule 6)."""
    if not e8_results_path.exists():
        raise FileNotFoundError(
            f"Reference baseline integrity abort (Rule 6): E8 reference JSON not found: "
            f"{e8_results_path}."
        )

    e8_sha256, e8_bytes = run_e7.sha256_file(e8_results_path)
    if expected_bytes is not None and e8_bytes != expected_bytes:
        raise ValueError(
            f"Reference baseline integrity abort (Rule 6): E8 reference JSON size mismatch "
            f"(observed {e8_bytes} bytes, expected {expected_bytes} bytes)."
        )
    if expected_sha256 is not None and e8_sha256 != expected_sha256:
        raise ValueError(
            f"Reference baseline integrity abort (Rule 6): E8 reference JSON SHA-256 mismatch "
            f"(observed {e8_sha256}, expected {expected_sha256})."
        )

    e8_data = json.loads(e8_results_path.read_text(encoding="utf-8"))
    e8_methods = e8_data["methods"]
    rk24_agg = e8_methods["collab_rkmeans_constrained"]["aggregates"]["24"]
    e8_rk24_hit10 = float(rk24_agg["per_k"]["10"]["item_hit"]["mean"])

    if not math.isclose(e8_rk24_hit10, expected_e8_rk24_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Reference baseline integrity abort (Rule 6): E8 K=24 mean CCE item_hit@10="
            f"{e8_rk24_hit10}, expected {expected_e8_rk24_hit10}."
        )

    reused_baseline = {
        "source_label": "reused_from_e8",
        "reused_from_e8": True,
        "collab_exact_cosine": {
            "source_label": "reused_from_e8",
            "per_k": e8_methods["collab_exact_cosine"]["per_k"],
        },
        "collab_rkmeans_constrained_k24": {
            "source_label": "reused_from_e8",
            "aggregates": rk24_agg,
            "per_seed_item_hit_at_10": {
                str(run["seed"]): float(run["per_k"]["10"]["item_hit"])
                for run in e8_methods["collab_rkmeans_constrained"]["per_k_codebook_runs"]["24"]
            },
        },
    }
    e8_ref_meta = {
        "filename": e8_results_path.name,
        "path": str(e8_results_path),
        "expected_bytes": expected_bytes,
        "observed_bytes": e8_bytes,
        "sha256": e8_sha256,
        "source_label": "reused_from_e8",
        "reused_from_e8": True,
    }
    return reused_baseline, e8_ref_meta


# ---------------------------------------------------------------------------
# E8 Collaborative Vectors Load / Recompute (Section 4, Abort Rule 3)
# ---------------------------------------------------------------------------


def load_or_recompute_e8_collab_vectors(
    *,
    catalog_stock_codes: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    collab_fingerprint_sha256: str,
    vector_cache_dir: Path,
    expected_bytes: int | None = E10_COLLAB_EXPECTED_BYTES,
    expected_sha256: str | None = E10_COLLAB_EXPECTED_SHA256,
    collab_dim: int = E10_EMBEDDING_DIM,
    norm_tolerance: float = E10_NORM_TOLERANCE,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Dataset, dict[str, Any]]:
    """Reuse verified cached E8 collaborative .npy or recompute via run_e8 (Abort Rule 3)."""
    n_items = len(catalog_stock_codes)
    npy_path = vector_cache_dir / E10_COLLAB_NPY_FILENAME
    meta_path = vector_cache_dir / E10_COLLAB_META_FILENAME

    reused_cache = False
    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)
        sha_ok = expected_sha256 is None or npy_sha == expected_sha256
        bytes_ok = expected_bytes is None or npy_bytes == expected_bytes
        if (
            meta.get("collab_fingerprint_sha256") == collab_fingerprint_sha256
            and meta.get("n_catalog") == n_items
            and meta.get("embedding_dim") == collab_dim
            and meta.get("dtype") == "float32"
            and meta.get("npy_sha256") == npy_sha
            and meta.get("npy_bytes") == npy_bytes
            and sha_ok
            and bytes_ok
        ):
            reused_cache = True
            if progress_cb is not None:
                progress_cb(f"[collab] reusing verified E8 collaborative cache ({npy_path})")
        else:
            raise ValueError(
                f"Collaborative vector abort (Rule 3): existing E8 collab cache {npy_path} "
                f"failed metadata/hash verification (bytes={npy_bytes}, sha256={npy_sha})."
            )

    if reused_cache:
        raw_ds = load_embeddings(npy_path)
        vec_checks = validate_dense_embeddings(
            raw_ds,
            expected_n_items=n_items,
            expected_dim=collab_dim,
            norm_tolerance=norm_tolerance,
        )
        if not vec_checks["all_finite"] or not vec_checks["l2_normalized"]:
            raise ValueError(
                f"Collaborative vector abort (Rule 3): cached E8 collab vectors failed "
                f"validation ({vec_checks})."
            )
        ds = Dataset(
            item_ids=list(catalog_stock_codes),
            vectors=raw_ds.vectors,
            source=f"online_retail_ii:e8_collab_{collab_dim}",
            has_explicit_ids=True,
        )
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)
        info = {
            "filename": npy_path.name,
            "observed_bytes": npy_bytes,
            "sha256": npy_sha,
            "shape": [raw_ds.n_items, raw_ds.dim],
            "dtype": "float32",
            "collab_fingerprint_sha256": collab_fingerprint_sha256,
            "all_finite": vec_checks["all_finite"],
            "l2_normalized": vec_checks["l2_normalized"],
            "max_abs_norm_error": vec_checks["max_abs_norm_error"],
            "min_l2_norm": vec_checks["min_l2_norm"],
            "max_l2_norm": vec_checks["max_l2_norm"],
            "reused_cache": True,
        }
        return ds, info

    if progress_cb is not None:
        progress_cb(
            "[collab] E8 collab cache absent; recomputing via run_e8.compute_or_load_collaborative_vectors ..."
        )
    ds, vec_info, _eig_summary, _rt_ms = run_e8.compute_or_load_collaborative_vectors(
        catalog_stock_codes=catalog_stock_codes,
        train_catalog_invoices=train_catalog_invoices,
        vector_cache_dir=vector_cache_dir,
        embedding_dim=collab_dim,
        norm_tolerance=norm_tolerance,
        progress_cb=progress_cb,
    )
    if vec_info["collab_fingerprint_sha256"] != collab_fingerprint_sha256:
        raise ValueError(
            "E8 alignment abort (Rule 2): recomputed E8 collab_fingerprint_sha256 mismatch."
        )
    if vec_info["shape"] != [n_items, collab_dim] or vec_info["dtype"] != "float32":
        raise ValueError(
            f"Collaborative vector abort (Rule 3): recomputed shape/dtype mismatch "
            f"(shape={vec_info['shape']}, dtype={vec_info['dtype']})."
        )
    if not vec_info["all_finite"] or not vec_info["l2_normalized"]:
        raise ValueError(
            f"Collaborative vector abort (Rule 3): recomputed vectors failed norm/finiteness "
            f"check (max_abs_norm_error={vec_info['max_abs_norm_error']})."
        )
    info = {
        "filename": vec_info["npy_filename"],
        "observed_bytes": vec_info["npy_bytes"],
        "sha256": vec_info["npy_sha256"],
        "shape": vec_info["shape"],
        "dtype": vec_info["dtype"],
        "collab_fingerprint_sha256": vec_info["collab_fingerprint_sha256"],
        "all_finite": vec_info["all_finite"],
        "l2_normalized": vec_info["l2_normalized"],
        "max_abs_norm_error": vec_info["max_abs_norm_error"],
        "min_l2_norm": vec_info["min_l2_norm"],
        "max_l2_norm": vec_info["max_l2_norm"],
        "reused_cache": False,
    }
    return ds, info


# ---------------------------------------------------------------------------
# Training Pair Selection (Section 4, Abort Rule 4)
# ---------------------------------------------------------------------------


def select_train_pairs(
    train_eligible_invoices: dict[str, list[str]],
    *,
    max_train_pairs: int = E10_MAX_TRAIN_PAIRS,
) -> tuple[list[Any], dict[str, int]]:
    """Select up to max_train_pairs deterministic (context, target) train pairs (Abort Rule 4).

    Reuses run_e7.select_basket_queries for identical SHA-256 invoice ordering and
    ':target' hash selection.
    """
    train_pairs, ctx_size_dist = run_e7.select_basket_queries(
        train_eligible_invoices,
        max_queries=max_train_pairs,
    )
    if len(train_pairs) == 0:
        raise ValueError(
            "Training-pair abort (Rule 4): n_train_pairs == 0 (no eligible train invoices)."
        )
    return train_pairs, ctx_size_dist


# ---------------------------------------------------------------------------
# Linear Autoregressive SID Model & Full-Batch GD (Section 5, Abort Rule 5)
# ---------------------------------------------------------------------------


def log_softmax_f64(logits: Any, *, axis: int = -1) -> Any:
    """Numerically stable max-shifted log-softmax in float64."""
    np = _import_numpy()
    arr = np.asarray(logits, dtype=np.float64)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(
            "Training numerical abort (Rule 5): non-finite logits passed to log_softmax."
        )
    max_vals = np.max(arr, axis=axis, keepdims=True)
    shifted = arr - max_vals
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    out = shifted - lse
    if not bool(np.isfinite(out).all()):
        raise ValueError(
            "Training numerical abort (Rule 5): non-finite log-probabilities from log_softmax."
        )
    return out


def build_head_features(
    x_ctx: Any,
    target_sids: Sequence[tuple[int, ...]],
    *,
    codebook_size: int = E10_CODEBOOK_SIZE,
) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
    """Build float64 feature matrices (Z_1, Z_2, Z_3) and target arrays (y_1, y_2, y_3).

    - Z_1: x_ctx, shape (N, D)
    - Z_2: concat(x_ctx, one_hot(c_0, K)), shape (N, D + K)
    - Z_3: concat(x_ctx, one_hot(c_0, K), one_hot(c_1, K)), shape (N, D + 2*K)
    """
    np = _import_numpy()
    x_f64 = np.asarray(x_ctx, dtype=np.float64)
    if x_f64.ndim != 2 or x_f64.shape[0] == 0:
        raise ValueError(
            f"Training-pair abort (Rule 4): invalid x_ctx shape {x_f64.shape}."
        )
    if not bool(np.isfinite(x_f64).all()):
        raise ValueError(
            "Training-pair abort (Rule 4): x_ctx contains non-finite values."
        )

    n_pairs, dim = x_f64.shape
    if len(target_sids) != n_pairs:
        raise ValueError(
            f"Training-pair abort (Rule 4): len(target_sids)={len(target_sids)} != N={n_pairs}."
        )

    sids_arr = np.asarray(target_sids, dtype=np.int64)
    if sids_arr.ndim != 2 or sids_arr.shape != (n_pairs, 3):
        raise ValueError(
            f"Expected target_sids of shape ({n_pairs}, 3), got {sids_arr.shape}."
        )
    if bool(np.any(sids_arr < 0)) or bool(np.any(sids_arr >= codebook_size)):
        raise ValueError(
            f"Target SID token out of bounds [0, {codebook_size - 1}]."
        )

    y_1 = sids_arr[:, 0]
    y_2 = sids_arr[:, 1]
    y_3 = sids_arr[:, 2]

    row_idx = np.arange(n_pairs)
    z_1 = x_f64

    z_2 = np.zeros((n_pairs, dim + codebook_size), dtype=np.float64)
    z_2[:, :dim] = x_f64
    z_2[row_idx, dim + y_1] = 1.0

    z_3 = np.zeros((n_pairs, dim + 2 * codebook_size), dtype=np.float64)
    z_3[:, :dim] = x_f64
    z_3[row_idx, dim + y_1] = 1.0
    z_3[row_idx, dim + codebook_size + y_2] = 1.0

    return (z_1, z_2, z_3), (y_1, y_2, y_3)


def linear_softmax_loss_and_grad(
    z_mat: Any,
    y_vec: Any,
    w_mat: Any,
    b_vec: Any,
    *,
    l2_lambda: float = E10_L2_LAMBDA,
) -> tuple[float, Any, Any]:
    """Compute exact float64 cross-entropy + L2(W) loss and gradients (bias unregularized)."""
    np = _import_numpy()
    n = z_mat.shape[0]
    if n == 0:
        raise ValueError("Training-pair abort (Rule 4): empty batch in loss/grad.")

    logits = z_mat @ w_mat + b_vec
    log_p = log_softmax_f64(logits, axis=1)
    row_idx = np.arange(n)

    ce_loss = float(-np.mean(log_p[row_idx, y_vec]))
    l2_penalty = float(0.5 * l2_lambda * np.sum(w_mat * w_mat))
    loss = ce_loss + l2_penalty
    if not math.isfinite(loss):
        raise ValueError(
            f"Training numerical abort (Rule 5): non-finite loss ({loss})."
        )

    probs = np.exp(log_p)
    probs[row_idx, y_vec] -= 1.0
    probs /= float(n)

    grad_w = (z_mat.T @ probs) + (l2_lambda * w_mat)
    grad_b = np.sum(probs, axis=0)
    if not bool(np.isfinite(grad_w).all()) or not bool(np.isfinite(grad_b).all()):
        raise ValueError(
            "Training numerical abort (Rule 5): non-finite gradient encountered."
        )
    return loss, grad_w, grad_b


def linear_softmax_loss(
    z_mat: Any,
    y_vec: Any,
    w_mat: Any,
    b_vec: Any,
    *,
    l2_lambda: float = E10_L2_LAMBDA,
) -> float:
    """Evaluate exact float64 cross-entropy + L2(W) loss without gradient computation."""
    np = _import_numpy()
    n = z_mat.shape[0]
    logits = z_mat @ w_mat + b_vec
    log_p = log_softmax_f64(logits, axis=1)
    ce_loss = float(-np.mean(log_p[np.arange(n), y_vec]))
    l2_penalty = float(0.5 * l2_lambda * np.sum(w_mat * w_mat))
    loss = ce_loss + l2_penalty
    if not math.isfinite(loss):
        raise ValueError(
            f"Training numerical abort (Rule 5): non-finite loss ({loss})."
        )
    return loss


def train_linear_softmax_head(
    z_mat: Any,
    y_vec: Any,
    *,
    codebook_size: int = E10_CODEBOOK_SIZE,
    l2_lambda: float = E10_L2_LAMBDA,
    learning_rate: float = E10_LEARNING_RATE,
    epochs: int = E10_EPOCHS,
) -> dict[str, Any]:
    """Train one linear softmax head with deterministic full-batch GD from zero init."""
    np = _import_numpy()
    if epochs < 0:
        raise ValueError(f"epochs must be >= 0, got {epochs}.")

    d_in = int(z_mat.shape[1])
    w_mat = np.zeros((d_in, codebook_size), dtype=np.float64)
    b_vec = np.zeros((codebook_size,), dtype=np.float64)

    loss_start: float | None = None
    for epoch in range(epochs):
        loss, grad_w, grad_b = linear_softmax_loss_and_grad(
            z_mat, y_vec, w_mat, b_vec, l2_lambda=l2_lambda
        )
        if epoch == 0:
            loss_start = loss
        w_mat -= learning_rate * grad_w
        b_vec -= learning_rate * grad_b
        if not bool(np.isfinite(w_mat).all()) or not bool(np.isfinite(b_vec).all()):
            raise ValueError(
                f"Training numerical abort (Rule 5): non-finite weight/bias at epoch {epoch + 1}."
            )

    loss_end = linear_softmax_loss(z_mat, y_vec, w_mat, b_vec, l2_lambda=l2_lambda)
    if loss_start is None:
        loss_start = loss_end

    return {
        "W": w_mat,
        "b": b_vec,
        "loss_start": float(loss_start),
        "loss_end": float(loss_end),
    }


def train_autoregressive_sid_model(
    x_ctx: Any,
    target_sids: Sequence[tuple[int, ...]],
    *,
    codebook_size: int = E10_CODEBOOK_SIZE,
    l2_lambda: float = E10_L2_LAMBDA,
    learning_rate: float = E10_LEARNING_RATE,
    epochs: int = E10_EPOCHS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train all 3 linear softmax heads independently and return (heads, diagnostics)."""
    (z_1, z_2, z_3), (y_1, y_2, y_3) = build_head_features(
        x_ctx, target_sids, codebook_size=codebook_size
    )

    head_1 = train_linear_softmax_head(
        z_1,
        y_1,
        codebook_size=codebook_size,
        l2_lambda=l2_lambda,
        learning_rate=learning_rate,
        epochs=epochs,
    )
    head_2 = train_linear_softmax_head(
        z_2,
        y_2,
        codebook_size=codebook_size,
        l2_lambda=l2_lambda,
        learning_rate=learning_rate,
        epochs=epochs,
    )
    head_3 = train_linear_softmax_head(
        z_3,
        y_3,
        codebook_size=codebook_size,
        l2_lambda=l2_lambda,
        learning_rate=learning_rate,
        epochs=epochs,
    )

    heads = [head_1, head_2, head_3]
    diagnostics = {
        "train_loss_start": {
            "head_1": head_1["loss_start"],
            "head_2": head_2["loss_start"],
            "head_3": head_3["loss_start"],
            "total": head_1["loss_start"] + head_2["loss_start"] + head_3["loss_start"],
        },
        "train_loss_end": {
            "head_1": head_1["loss_end"],
            "head_2": head_2["loss_end"],
            "head_3": head_3["loss_end"],
            "total": head_1["loss_end"] + head_2["loss_end"] + head_3["loss_end"],
        },
    }
    return heads, diagnostics


# ---------------------------------------------------------------------------
# Exact Decoding Over All Trie-Valid Catalog SIDs (Section 5, Abort Rules 5 & 7)
# ---------------------------------------------------------------------------


def enumerate_trie_sids(
    trie: PrefixTrie,
    *,
    levels: int = E10_LEVELS,
) -> list[tuple[int, ...]]:
    """Enumerate all distinct terminal SIDs in PrefixTrie in ascending lexicographical order."""
    sids: list[tuple[int, ...]] = []

    def _dfs(prefix: tuple[int, ...]) -> None:
        if len(prefix) == levels:
            if trie.contains(prefix):
                sids.append(prefix)
            return
        for tok in trie.valid_next_tokens(prefix):
            _dfs(prefix + (tok,))

    _dfs(())
    if len(sids) != trie.size:
        raise RuntimeError(
            f"Decoder bug abort (Rule 7): enumerated {len(sids)} SIDs != trie.size={trie.size}."
        )
    return sids


def decode_exact_trie_valid_sids(
    query_matrix: Any,
    heads: Sequence[dict[str, Any]],
    trie: PrefixTrie,
    *,
    codebook_size: int = E10_CODEBOOK_SIZE,
    num_results: int = E10_NUM_RESULTS,
    query_batch_size: int = 128,
) -> list[tuple[tuple[int, ...], ...]]:
    """Score every distinct trie-valid catalog SID exactly in float64 and emit top-num_results.

    Exploits head linearity:
      score(c_0, c_1, c_2 | q) = log P_1(c_0 | q) + log P_2(c_1 | q, c_0) + log P_3(c_2 | q, c_0, c_1).
    Ties are broken deterministically by ascending lexicographical SID tuple (c_0, c_1, c_2).
    """
    np = _import_numpy()
    if len(heads) != 3:
        raise ValueError(f"Expected 3 autoregressive heads, got {len(heads)}.")

    valid_sids = enumerate_trie_sids(trie, levels=3)
    n_valid = len(valid_sids)
    if n_valid < num_results:
        raise RuntimeError(
            f"Decoder bug abort (Rule 7): only {n_valid} distinct trie-valid SIDs, "
            f"fewer than num_results={num_results}."
        )

    q_mat = np.asarray(query_matrix, dtype=np.float64)
    if q_mat.ndim != 2 or not bool(np.isfinite(q_mat).all()):
        raise ValueError(
            "Training numerical abort (Rule 5): query_matrix is invalid or non-finite."
        )
    n_queries, dim = q_mat.shape

    w1 = np.asarray(heads[0]["W"], dtype=np.float64)
    b1 = np.asarray(heads[0]["b"], dtype=np.float64)
    w2 = np.asarray(heads[1]["W"], dtype=np.float64)
    b2 = np.asarray(heads[1]["b"], dtype=np.float64)
    w3 = np.asarray(heads[2]["W"], dtype=np.float64)
    b3 = np.asarray(heads[2]["b"], dtype=np.float64)

    for arr in (w1, b1, w2, b2, w3, b3):
        if not bool(np.isfinite(arr).all()):
            raise ValueError(
                "Training numerical abort (Rule 5): non-finite head weight or bias before decoding."
            )

    w2_x = w2[:dim, :]
    w2_c0 = w2[dim : dim + codebook_size, :]
    w3_x = w3[:dim, :]
    w3_c0 = w3[dim : dim + codebook_size, :]
    w3_c1 = w3[dim + codebook_size : dim + 2 * codebook_size, :]

    # Index valid SIDs and unique (c_0, c_1) prefixes
    c0_arr = np.asarray([s[0] for s in valid_sids], dtype=np.int64)
    c1_arr = np.asarray([s[1] for s in valid_sids], dtype=np.int64)
    c2_arr = np.asarray([s[2] for s in valid_sids], dtype=np.int64)

    prefix_to_idx: dict[tuple[int, int], int] = {}
    unique_prefixes: list[tuple[int, int]] = []
    sid_prefix_idx = np.empty(n_valid, dtype=np.int64)
    for m, (c0, c1, _c2) in enumerate(valid_sids):
        key = (c0, c1)
        p_idx = prefix_to_idx.get(key)
        if p_idx is None:
            p_idx = len(unique_prefixes)
            prefix_to_idx[key] = p_idx
            unique_prefixes.append(key)
        sid_prefix_idx[m] = p_idx

    p_c0 = np.asarray([p[0] for p in unique_prefixes], dtype=np.int64)
    p_c1 = np.asarray([p[1] for p in unique_prefixes], dtype=np.int64)
    # Prefix contribution for head 3: shape (P, K)
    prefix_bias_3 = w3_c0[p_c0] + w3_c1[p_c1]

    preds_per_query: list[tuple[tuple[int, ...], ...]] = []
    for start in range(0, n_queries, query_batch_size):
        end = min(start + query_batch_size, n_queries)
        q_batch = q_mat[start:end]  # (B, D)

        # Head 1: (B, K)
        u1 = q_batch @ w1 + b1
        log_p1 = log_softmax_f64(u1, axis=1)

        # Head 2: (B, K, K) where axis 1 is c_0, axis 2 is c_1
        base2 = q_batch @ w2_x + b2  # (B, K)
        u2 = base2[:, None, :] + w2_c0[None, :, :]
        log_p2 = log_softmax_f64(u2, axis=2)

        # Head 3: (B, P, K) where axis 1 is unique (c_0, c_1) prefix, axis 2 is c_2
        base3 = q_batch @ w3_x + b3  # (B, K)
        u3 = base3[:, None, :] + prefix_bias_3[None, :, :]
        log_p3 = log_softmax_f64(u3, axis=2)

        # Exact autoregressive log-probability for every valid catalog SID: (B, M)
        scores = (
            log_p1[:, c0_arr]
            + log_p2[:, c0_arr, c1_arr]
            + log_p3[:, sid_prefix_idx, c2_arr]
        )
        if not bool(np.isfinite(scores).all()):
            raise ValueError(
                "Training numerical abort (Rule 5): non-finite decoded SID score."
            )

        # valid_sids is sorted ascending lexicographically, so stable argsort on -scores
        # breaks exact ties by ascending lexicographical SID tuple (c_0, c_1, c_2).
        for row_idx in range(scores.shape[0]):
            order = np.argsort(-scores[row_idx], kind="stable")[:num_results]
            top_sids = tuple(valid_sids[int(idx)] for idx in order)
            if len(top_sids) != num_results:
                raise RuntimeError(
                    f"Decoder bug abort (Rule 7): emitted {len(top_sids)} != {num_results} SIDs."
                )
            if len(set(top_sids)) != num_results:
                raise RuntimeError(
                    "Decoder bug abort (Rule 7): duplicate SID emitted by exact decoder."
                )
            for sid in top_sids:
                if not trie.contains(sid):
                    raise RuntimeError(
                        f"Decoder bug abort (Rule 7): emitted non-trie-valid SID {sid}."
                    )
            preds_per_query.append(top_sids)

    return preds_per_query


# ---------------------------------------------------------------------------
# Primary Hypothesis Verdict (Section 8)
# ---------------------------------------------------------------------------


def evaluate_e10_hypothesis(
    *,
    h_trained_rk24: float,
    h_e8_rk24: float = E10_REF_E8_RK24_HIT10,
) -> dict[str, Any]:
    """Evaluate preregistered E10 primary hypothesis (Section 8).

    SUPPORTED iff H_trained_rk24 > 0.12333745175205219 (strict inequality).
    FALSIFIED otherwise (including equality).
    """
    beats_e8_rk24 = h_trained_rk24 > h_e8_rk24
    verdict = "SUPPORTED" if beats_e8_rk24 else "FALSIFIED"
    return {
        "verdict": verdict,
        "H_trained_rk24": h_trained_rk24,
        "H_e8_rk24": h_e8_rk24,
        "delta": h_trained_rk24 - h_e8_rk24,
        "beats_e8_rk24": beats_e8_rk24,
    }


# ---------------------------------------------------------------------------
# End-to-End Core & Experiment Runner
# ---------------------------------------------------------------------------


def run_e10_core(
    *,
    catalog_dataset: Dataset,
    train_pairs: Sequence[Any],
    queries: Sequence[Any],
    levels: int = E10_LEVELS,
    codebook_size: int = E10_CODEBOOK_SIZE,
    seeds: Sequence[int] = E10_SEEDS,
    max_iter: int = E10_MAX_ITER,
    l2_lambda: float = E10_L2_LAMBDA,
    learning_rate: float = E10_LEARNING_RATE,
    epochs: int = E10_EPOCHS,
    num_results: int = E10_NUM_RESULTS,
    ks: Sequence[int] = E10_KS,
    primary_k: int = E10_PRIMARY_K,
    h_e8_rk24: float = E10_REF_E8_RK24_HIT10,
    expected_unique_sids_by_seed: dict[int, int] | None = E10_EXPECTED_UNIQUE_CATALOG_SIDS,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run E10 linear autoregressive SID training, exact decoding, and CCE evaluation."""
    np = _import_numpy()

    if len(train_pairs) == 0:
        raise ValueError("Training-pair abort (Rule 4): n_train_pairs == 0.")

    stock_codes = catalog_dataset.item_ids
    item_to_idx = {sc: idx for idx, sc in enumerate(stock_codes)}
    # Single-source float32 values promoted losslessly to float64
    catalog_matrix = np.asarray(catalog_dataset.vectors, dtype=np.float32).astype(
        np.float64
    )

    # Abort Rule 4: build float64 L2-normalized context vectors for train pairs & test queries
    t_pairs = time.perf_counter()
    train_x_ctx = run_e8.build_e8_query_vectors(train_pairs, item_to_idx, catalog_matrix)
    train_pair_vec_ms = round((time.perf_counter() - t_pairs) * 1000.0, 2)
    test_query_matrix = run_e8.build_e8_query_vectors(queries, item_to_idx, catalog_matrix)

    seed_runs: list[dict[str, Any]] = []
    total_tokenize_ms = 0.0
    total_train_ms = 0.0
    total_decode_ms = 0.0
    total_eval_ms = 0.0

    for seed in seeds:
        if progress_cb is not None:
            progress_cb(
                f"[rkmeans] fitting collab K={codebook_size}, L={levels}, seed={seed} ..."
            )
        t_tok = time.perf_counter()
        tok = RKMeansTokenizer(
            levels=levels,
            codebook_size=codebook_size,
            max_iter=max_iter,
            seed=seed,
            balanced=E10_BALANCED,
        )
        tok_res = tok.fit_transform(catalog_dataset)
        tok_ms = round((time.perf_counter() - t_tok) * 1000.0, 2)
        total_tokenize_ms += tok_ms

        base_codes = tok_res.base_codes
        item_to_sid = dict(zip(stock_codes, base_codes))
        global_group_sizes = Counter(base_codes)
        unique_sids = len(global_group_sizes)

        # Abort Rule 3: E8 tokenizer alignment check
        if (
            expected_unique_sids_by_seed is not None
            and seed in expected_unique_sids_by_seed
            and unique_sids != expected_unique_sids_by_seed[seed]
        ):
            raise ValueError(
                f"Tokenizer alignment abort (Rule 3): seed={seed} produced "
                f"unique_catalog_sids={unique_sids}, expected "
                f"{expected_unique_sids_by_seed[seed]}."
            )

        n_cat = len(stock_codes)
        group_size_vals = list(global_group_sizes.values())
        pre_suffix_collision_rate = (n_cat - unique_sids) / n_cat
        max_group_size = max(group_size_vals)
        mean_group_size = n_cat / unique_sids

        trie = PrefixTrie(base_codes)
        train_target_sids = [item_to_sid[pair.target] for pair in train_pairs]

        if progress_cb is not None:
            progress_cb(
                f"[train] seed={seed}: training 3 linear softmax heads on "
                f"{len(train_pairs)} train pairs ({epochs} epochs, lr={learning_rate}, "
                f"lambda={l2_lambda}) ..."
            )
        t_tr = time.perf_counter()
        heads, train_diag = train_autoregressive_sid_model(
            train_x_ctx,
            train_target_sids,
            codebook_size=codebook_size,
            l2_lambda=l2_lambda,
            learning_rate=learning_rate,
            epochs=epochs,
        )
        train_ms = round((time.perf_counter() - t_tr) * 1000.0, 2)
        total_train_ms += train_ms

        if progress_cb is not None:
            progress_cb(
                f"[decode] seed={seed}: exact scoring over {unique_sids} trie-valid SIDs "
                f"for {len(queries)} queries ..."
            )
        t_dec = time.perf_counter()
        preds_per_query = decode_exact_trie_valid_sids(
            test_query_matrix,
            heads,
            trie,
            codebook_size=codebook_size,
            num_results=num_results,
        )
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

        # Abort Rule 7: Decoder bug abort
        for cutoff_k in ks:
            dup_rate = cce_res["per_k"][str(cutoff_k)]["duplicate_prediction_rate"]
            if dup_rate > 0.0:
                raise RuntimeError(
                    f"Decoder bug abort (Rule 7): exact decoder produced "
                    f"duplicate_prediction_rate={dup_rate} > 0.0 at seed={seed}, "
                    f"cutoff={cutoff_k}."
                )

        run_record = {
            "codebook_size": codebook_size,
            "seed": seed,
            "n_train_pairs": len(train_pairs),
            "final_reconstruction_mse": (
                tok_res.level_mse[-1] if tok_res.level_mse else None
            ),
            "training": {
                "n_train_pairs": len(train_pairs),
                "train_loss_start": train_diag["train_loss_start"],
                "train_loss_end": train_diag["train_loss_end"],
            },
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
                "train": train_ms,
                "decode": dec_ms,
                "evaluate": ev_ms,
            },
        }
        seed_runs.append(run_record)

    aggregates = run_e7._aggregate_seed_runs(seed_runs, ks=ks)
    aggregates["training"] = {
        "train_loss_start_total": run_e7.summarize_values(
            [float(r["training"]["train_loss_start"]["total"]) for r in seed_runs]
        ),
        "train_loss_end_total": run_e7.summarize_values(
            [float(r["training"]["train_loss_end"]["total"]) for r in seed_runs]
        ),
    }

    primary_k_key = str(primary_k)
    h_trained_rk24 = float(aggregates["per_k"][primary_k_key]["item_hit"]["mean"])
    hypothesis = evaluate_e10_hypothesis(
        h_trained_rk24=h_trained_rk24,
        h_e8_rk24=h_e8_rk24,
    )

    return {
        "methods": {
            "linear_autoregressive_sid": {
                "per_seed_runs": seed_runs,
                "aggregates": aggregates,
            }
        },
        "hypothesis": hypothesis,
        "stage_runtimes_ms": {
            "train_pair_vectors": train_pair_vec_ms,
            "tokenize": round(total_tokenize_ms, 2),
            "train": round(total_train_ms, 2),
            "decode": round(total_decode_ms, 2),
            "evaluate": round(total_eval_ms, 2),
        },
    }


def run_e10_experiment(
    *,
    zip_path: Path = DEFAULT_ZIP_PATH,
    vector_cache_dir: Path = DEFAULT_VECTOR_CACHE_DIR,
    e8_results_path: Path = DEFAULT_E8_RESULTS_PATH,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute full preregistered experiment E10 end-to-end."""
    t_total = time.perf_counter()

    # Abort Rule 6: Load and verify committed E8 reference baseline first
    if progress_cb is not None:
        progress_cb("[verify] loading and verifying committed E8 reference baseline ...")
    reused_e8_baseline, e8_ref_meta = load_reused_e8_baseline(
        e8_results_path=e8_results_path,
    )

    # Abort Rule 1: Source integrity verification before modeling
    if progress_cb is not None:
        progress_cb("[verify] verifying dataset zip and xlsx sizes and SHA-256 hashes ...")
    hashes, xlsx_bytes = run_e8.verify_e8_source_integrity(zip_path=zip_path)
    hashes["e8_reference_json"] = e8_ref_meta

    # Parse & clean xlsx using E7 helpers
    t_parse = time.perf_counter()
    prepared = parse_and_prepare_e10_xlsx_stream(
        io.BytesIO(xlsx_bytes),
        split_boundary=E10_SPLIT_BOUNDARY,
        min_train_invoices=E10_MIN_TRAIN_INVOICES,
        min_basket_items=E10_MIN_BASKET_ITEMS,
        max_basket_items=E10_MAX_BASKET_ITEMS,
        progress_cb=progress_cb,
    )
    del xlsx_bytes
    parse_clean_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)

    queries, test_ctx_size_dist = run_e7.select_basket_queries(
        prepared.test_eligible_invoices,
        max_queries=E10_MAX_QUERIES,
    )

    # Abort Rule 2: Exact E8 alignment verification before any modeling
    if progress_cb is not None:
        progress_cb(
            "[verify] verifying exact E8 catalog, incidence, query counts & fingerprints ..."
        )
    catalog_fp, collab_fp = verify_e8_alignment(
        catalog_stock_codes=prepared.catalog_stock_codes,
        catalog_descriptions=prepared.catalog_descriptions,
        train_catalog_invoices=prepared.train_catalog_invoices,
        n_eligible_test_invoices=len(prepared.test_eligible_invoices),
        n_queries_selected=len(queries),
    )
    hashes["catalog_fingerprint_sha256"] = catalog_fp
    hashes["collab_fingerprint_sha256"] = collab_fp

    # Load or recompute E8 collaborative vectors (Abort Rule 3)
    t_collab = time.perf_counter()
    collab_ds, collab_info = load_or_recompute_e8_collab_vectors(
        catalog_stock_codes=prepared.catalog_stock_codes,
        train_catalog_invoices=prepared.train_catalog_invoices,
        collab_fingerprint_sha256=collab_fp,
        vector_cache_dir=vector_cache_dir,
        progress_cb=progress_cb,
    )
    collab_vectors_ms = round((time.perf_counter() - t_collab) * 1000.0, 2)
    hashes["source_e8_collab_npy"] = collab_info

    # Training pair construction (Abort Rule 4)
    t_train_pairs = time.perf_counter()
    train_pairs, train_ctx_size_dist = select_train_pairs(
        prepared.train_eligible_invoices,
        max_train_pairs=E10_MAX_TRAIN_PAIRS,
    )
    train_pair_select_ms = round((time.perf_counter() - t_train_pairs) * 1000.0, 2)

    # Core tokenization, model training, exact decoding & CCE evaluation
    core = run_e10_core(
        catalog_dataset=collab_ds,
        train_pairs=train_pairs,
        queries=queries,
        levels=E10_LEVELS,
        codebook_size=E10_CODEBOOK_SIZE,
        seeds=E10_SEEDS,
        max_iter=E10_MAX_ITER,
        l2_lambda=E10_L2_LAMBDA,
        learning_rate=E10_LEARNING_RATE,
        epochs=E10_EPOCHS,
        num_results=E10_NUM_RESULTS,
        ks=E10_KS,
        primary_k=E10_PRIMARY_K,
        h_e8_rk24=E10_REF_E8_RK24_HIT10,
        expected_unique_sids_by_seed=E10_EXPECTED_UNIQUE_CATALOG_SIDS,
        progress_cb=progress_cb,
    )

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    train_pair_construction_ms = round(
        train_pair_select_ms + core["stage_runtimes_ms"]["train_pair_vectors"], 2
    )

    cleaning_and_split = {
        **prepared.cleaning_stats,
        "n_queries_selected": len(queries),
        "test_context_size_distribution": test_ctx_size_dist,
        "n_train_pairs": len(train_pairs),
        "train_context_size_distribution": train_ctx_size_dist,
        "e8_alignment_verified": True,
    }

    provenance = {
        "dataset_name": E10_DATASET_NAME,
        "citation": E10_DATASET_CITATION,
        "license": E10_DATASET_LICENSE,
        "download_url": E10_DATASET_URL,
        "item_vectors": (
            "E8 train-only 128-dim collaborative vectors (reused verified .npy cache "
            "or recomputed via run_e8.compute_or_load_collaborative_vectors)"
        ),
        "model_architecture": (
            "Three independent float64 linear softmax heads: "
            "P_1(c_0 | x_ctx) [128->24], P_2(c_1 | x_ctx, one_hot(c_0)) [152->24], "
            "P_3(c_2 | x_ctx, one_hot(c_0), one_hot(c_1)) [176->24]; "
            "11,016 total parameters (10,944 regularized weights + 72 unregularized biases)"
        ),
        "e8_reference_results": e8_ref_meta,
    }

    config = {
        "split_boundary": E10_SPLIT_BOUNDARY.isoformat(sep=" "),
        "min_train_invoices": E10_MIN_TRAIN_INVOICES,
        "max_queries": E10_MAX_QUERIES,
        "min_basket_items": E10_MIN_BASKET_ITEMS,
        "max_basket_items": E10_MAX_BASKET_ITEMS,
        "max_train_pairs": E10_MAX_TRAIN_PAIRS,
        "expected_n_catalog": E10_EXPECTED_N_CATALOG,
        "expected_n_eligible": E10_EXPECTED_N_ELIGIBLE,
        "expected_n_queries": E10_EXPECTED_N_QUERIES,
        "expected_train_invoices_in_incidence": E10_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE,
        "expected_catalog_fingerprint_sha256": E10_EXPECTED_CATALOG_FINGERPRINT_SHA256,
        "expected_collab_fingerprint_sha256": E10_EXPECTED_COLLAB_FINGERPRINT_SHA256,
        "embedding_dim": E10_EMBEDDING_DIM,
        "norm_tolerance": E10_NORM_TOLERANCE,
        "levels": E10_LEVELS,
        "codebook_size": E10_CODEBOOK_SIZE,
        "seeds": list(E10_SEEDS),
        "max_iter": E10_MAX_ITER,
        "balanced": E10_BALANCED,
        "expected_unique_catalog_sids": {
            str(k): v for k, v in E10_EXPECTED_UNIQUE_CATALOG_SIDS.items()
        },
        "model": {
            "head_input_dims": [E10_HEAD1_DIM, E10_HEAD2_DIM, E10_HEAD3_DIM],
            "head_output_dim": E10_CODEBOOK_SIZE,
            "total_params_per_seed": E10_TOTAL_PARAMS,
            "dtype": "float64",
            "init": "zeros",
            "optimizer": "full_batch_gd",
            "learning_rate": E10_LEARNING_RATE,
            "l2_lambda": E10_L2_LAMBDA,
            "bias_regularized": False,
            "epochs": E10_EPOCHS,
            "decoding": "exact_all_trie_valid_catalog_sids",
        },
        "num_results": E10_NUM_RESULTS,
        "ks": list(E10_KS),
        "primary_k": E10_PRIMARY_K,
        "hypothesis_threshold": {
            "H_e8_rk24": E10_REF_E8_RK24_HIT10,
            "H_e8_rk24_source": "reused_from_e8",
            "operator": "strict_greater",
        },
    }

    return {
        "schema_version": 1,
        "experiment": "E10",
        "status": "completed",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provenance": provenance,
        "hashes": hashes,
        "config": config,
        "cleaning_and_split": cleaning_and_split,
        "methods": core["methods"],
        "reused_e8_baseline": reused_e8_baseline,
        "hypothesis": core["hypothesis"],
        "runtimes_ms": {
            "parse_and_clean": parse_clean_ms,
            "collab_vectors": collab_vectors_ms,
            "train_pair_construction": train_pair_construction_ms,
            "tokenize": core["stage_runtimes_ms"]["tokenize"],
            "train": core["stage_runtimes_ms"]["train"],
            "decode": core["stage_runtimes_ms"]["decode"],
            "evaluate": core["stage_runtimes_ms"]["evaluate"],
            "total": total_ms,
        },
        "bug_fix_log": [],
        "limitations": E10_LIMITATIONS,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e10.py",
        description=(
            "Run preregistered experiment E10 (UCI Online Retail II small trained "
            "linear autoregressive SID model vs. E8 zero-parameter beam scorer)."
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
        help=f"Directory for cached E8 .npy + metadata (default: {DEFAULT_VECTOR_CACHE_DIR}).",
    )
    parser.add_argument(
        "--e8-results",
        type=str,
        default=str(DEFAULT_E8_RESULTS_PATH),
        help=f"Path to E8 reference results JSON (default: {DEFAULT_E8_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Offline mode (E10 never makes network calls; flag accepted for CLI consistency).",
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
    agg = result["methods"]["linear_autoregressive_sid"]["aggregates"]
    k10 = agg["per_k"]["10"]
    k5 = agg["per_k"]["5"]
    rt = result["runtimes_ms"]

    print(
        f"E10 complete: n_catalog={cs['n_catalog']}, "
        f"n_train_pairs={cs['n_train_pairs']} (eligible={cs['n_eligible_train_invoices']}), "
        f"n_queries={cs['n_queries_selected']}, "
        f"total_runtime={rt['total'] / 1000.0:.2f}s"
    )
    print(
        f"  linear_autoregressive_sid K=24 @10: "
        f"item_hit@10={k10['item_hit']['mean']:.6f} +/- {k10['item_hit']['std']:.6f}, "
        f"item_ndcg@10={k10['item_ndcg']['mean']:.6f}, "
        f"sid_hit@10={k10['sid_hit']['mean']:.6f}, "
        f"invalid@10={k10['invalid_prediction_rate']['mean']:.6f}"
    )
    print(
        f"  linear_autoregressive_sid K=24 @5:  "
        f"item_hit@5={k5['item_hit']['mean']:.6f} +/- {k5['item_hit']['std']:.6f}, "
        f"sid_hit@5={k5['sid_hit']['mean']:.6f}"
    )
    print(
        f"  train_loss_total (mean across seeds): "
        f"start={agg['training']['train_loss_start_total']['mean']:.6f} -> "
        f"end={agg['training']['train_loss_end_total']['mean']:.6f}"
    )
    print(
        f"  PRIMARY HYPOTHESIS VERDICT: {hyp['verdict']} "
        f"(H_trained_rk24={hyp['H_trained_rk24']:.6f} vs E8 H_e8_rk24={hyp['H_e8_rk24']:.6f}, "
        f"delta={hyp['delta']:+.6f})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    progress_cb = (
        None if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
    )

    try:
        result = run_e10_experiment(
            zip_path=Path(args.zip_path),
            vector_cache_dir=Path(args.vector_cache_dir),
            e8_results_path=Path(args.e8_results),
            progress_cb=progress_cb,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"E10 ERROR: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    tmp_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp_out.replace(out_path)

    if not args.quiet:
        _print_summary(result)
        print(f"Wrote aggregate results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
