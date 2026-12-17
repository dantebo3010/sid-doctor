#!/usr/bin/env python3
"""Run preregistered experiment E9: Equal-Energy Hybrid Text + Collaborative
Embeddings Under RK-Means SID Quantization (UCI Online Retail II).

Implements the exact preregistered protocol in experiments/E9_PROTOCOL.md.
Reuses cleaning, splitting, query selection, exact cosine, residual-centroid
beam scoring, and per-query context-excluded CCE code paths from
experiments/run_e7.py and experiments/run_e8.py.
Requires optional numpy (available in .venv) for hybrid vector construction
and numeric operations, while core tokenization, trie, decoding, and CCE
primitives come from src/sid_doctor/.

Usage:
    PYTHONPATH=src .venv/bin/python experiments/run_e9.py --offline
    PYTHONPATH=src .venv/bin/python experiments/run_e9.py --offline --output experiments/results/e9_online_retail_ii_hybrid.json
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
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from sid_doctor.data import Dataset, load_embeddings
from sid_doctor.decode import constrained_beam_search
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
# Preregistered Constants (experiments/E9_PROTOCOL.md)
# ---------------------------------------------------------------------------

E9_DATASET_NAME = run_e7.E7_DATASET_NAME
E9_DATASET_CITATION = run_e7.E7_DATASET_CITATION
E9_DATASET_LICENSE = run_e7.E7_DATASET_LICENSE
E9_DATASET_URL = run_e7.E7_DATASET_URL

# Source integrity targets (Section 2, Abort Rule 1)
E9_ZIP_EXPECTED_BYTES = 45_622_418
E9_ZIP_EXPECTED_SHA256 = (
    "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
)
E9_XLSX_FILENAME = run_e7.E7_XLSX_FILENAME
E9_XLSX_EXPECTED_BYTES = 45_622_278
E9_XLSX_EXPECTED_SHA256 = (
    "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
)
E9_MODEL_ONNX_EXPECTED_BYTES = 90_405_214
E9_MODEL_ONNX_EXPECTED_SHA256 = (
    "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
)
E9_TOKENIZER_JSON_EXPECTED_BYTES = 466_247
E9_TOKENIZER_JSON_EXPECTED_SHA256 = (
    "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
)
E9_MAX_SEQ_LENGTH = 256

# Exact E7/E8 Alignment Targets (Section 3, Abort Rule 2)
E9_EXPECTED_N_CATALOG = 4230
E9_EXPECTED_N_ELIGIBLE = 1437
E9_EXPECTED_N_QUERIES = 500
E9_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE = 33930
E9_EXPECTED_CATALOG_FINGERPRINT_SHA256 = (
    "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"
)
E9_EXPECTED_COLLAB_FINGERPRINT_SHA256 = (
    "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"
)

# Source cached block metadata (Section 4)
E9_TEXT_NPY_FILENAME = "e7_catalog_minilm_l6_v2.npy"
E9_TEXT_META_FILENAME = "e7_catalog_minilm_l6_v2.meta.json"
E9_TEXT_EXPECTED_BYTES = 6_497_408
E9_TEXT_EXPECTED_SHA256 = (
    "62ad66dc0f9b4fc174eef814450b5a387ef55185e5ba309cd2d06e90e72e4389"
)

E9_COLLAB_NPY_FILENAME = "e8_catalog_collab_svd128.npy"
E9_COLLAB_META_FILENAME = "e8_catalog_collab_svd128.meta.json"
E9_COLLAB_EXPECTED_BYTES = 2_165_888
E9_COLLAB_EXPECTED_SHA256 = (
    "f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e"
)

# Hybrid vector construction constants (Section 4)
E9_TEXT_DIM = 384
E9_COLLAB_DIM = 128
E9_HYBRID_DIM = E9_TEXT_DIM + E9_COLLAB_DIM  # 512
E9_BLOCK_ENERGY_WEIGHT = 0.5
E9_BLOCK_SCALE = math.sqrt(E9_BLOCK_ENERGY_WEIGHT)
E9_NORM_TOLERANCE = 0.001
E9_HYBRID_NPY_FILENAME = "e9_catalog_hybrid_minilm384_collab128.npy"
E9_HYBRID_META_FILENAME = "e9_catalog_hybrid_minilm384_collab128.meta.json"

# Cleaning, split, query, RK-Means, and evaluation hyperparameters (identical to E7/E8)
E9_SPLIT_BOUNDARY = run_e7.E7_SPLIT_BOUNDARY
E9_MIN_TRAIN_INVOICES = run_e7.E7_MIN_TRAIN_INVOICES
E9_MAX_QUERIES = run_e7.E7_MAX_QUERIES
E9_MIN_BASKET_ITEMS = run_e7.E7_MIN_BASKET_ITEMS
E9_MAX_BASKET_ITEMS = run_e7.E7_MAX_BASKET_ITEMS

E9_LEVELS = run_e7.E7_LEVELS
E9_CODEBOOK_SIZES: tuple[int, ...] = run_e7.E7_CODEBOOK_SIZES
E9_SEEDS: tuple[int, ...] = run_e7.E7_SEEDS
E9_MAX_ITER = run_e7.E7_MAX_ITER
E9_BEAM_WIDTH = run_e7.E7_BEAM_WIDTH
E9_NUM_RESULTS = run_e7.E7_NUM_RESULTS
E9_KS: tuple[int, ...] = run_e7.E7_KS
E9_PRIMARY_K = run_e7.E7_PRIMARY_K

# Committed single-signal reference baseline constants (Section 5 & Section 7, Abort Rule 5)
E9_REF_E7_EXACT_HIT10 = 0.202
E9_REF_E8_EXACT_HIT10 = 0.198
E9_REF_E8_RK24_HIT10 = 0.12333745175205219
E9_REF_E7_RK24_HIT10 = 0.06423583268583268

# Best committed single-signal thresholds for Primary Hypothesis (Section 7)
E9_BEST_SINGLE_EXACT_HIT10 = E9_REF_E7_EXACT_HIT10
E9_BEST_SINGLE_RK24_HIT10 = E9_REF_E8_RK24_HIT10

DEFAULT_ZIP_PATH = run_e7.DEFAULT_ZIP_PATH
DEFAULT_MODEL_CACHE_DIR = run_e7.DEFAULT_MODEL_CACHE_DIR
DEFAULT_VECTOR_CACHE_DIR = Path(".cache") / "online_retail_ii"
DEFAULT_E7_RESULTS_PATH = Path("experiments") / "results" / "e7_online_retail_ii.json"
DEFAULT_E8_RESULTS_PATH = (
    Path("experiments") / "results" / "e8_online_retail_ii_collab.json"
)
DEFAULT_OUTPUT = Path("experiments") / "results" / "e9_online_retail_ii_hybrid.json"

E9_LIMITATIONS: list[str] = [
    "Zero-parameter scorer, not a trained seq2seq or generative recommender: the SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.",
    "Single UK wholesale corpus: UCI Online Retail II reflects one UK online wholesale/gift retailer (2009-2011); results do not generalize across domains, catalogs, or interaction regimes.",
    "Basket proxy with hashed target & small evaluation scale (500 queries, 3 seeds): holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction, and 500 queries with 3 RK-Means seeds limit statistical precision for small differences.",
    "Single fixed equal-energy recipe: E9 tests only one untuned equal-energy (sqrt(0.5) / sqrt(0.5)) concatenation recipe with no learned weights, projection, whitening, or hyperparameter search.",
    "Differing block dimensions (384 vs. 128; 512 total): the text block has 384 dimensions while the collaborative block has 128 dimensions, and the concatenated hybrid vector has 512 dimensions (compared to 384 in E7 and 128 in E8). Equal L2 energy does not equalize per-coordinate variance or subspace geometry between blocks.",
    "CCE uniform-within-collision-group assumption: fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.",
    "No novelty & no general downstream claim: CCE is due to Zhang et al. (arXiv:2605.25330v2, CIKM 2026); E9 makes no novelty claim and no general downstream recommendation quality claim.",
]


def _import_numpy() -> Any:
    """Lazily import numpy with a clear venv error message if unavailable."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Missing required optional dependency for E9: numpy. "
            "Run with `PYTHONPATH=src .venv/bin/python experiments/run_e9.py ...`."
        ) from exc
    return np


# ---------------------------------------------------------------------------
# E7/E8 Alignment Verification (Abort Rule 2)
# ---------------------------------------------------------------------------


def verify_e7_e8_alignment(
    *,
    catalog_stock_codes: Sequence[str],
    catalog_descriptions: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    n_eligible_test_invoices: int,
    n_queries_selected: int,
    expected_n_catalog: int = E9_EXPECTED_N_CATALOG,
    expected_n_eligible: int = E9_EXPECTED_N_ELIGIBLE,
    expected_n_queries: int = E9_EXPECTED_N_QUERIES,
    expected_train_invoices_in_incidence: int = E9_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE,
    expected_catalog_fingerprint_sha256: str = E9_EXPECTED_CATALOG_FINGERPRINT_SHA256,
    expected_collab_fingerprint_sha256: str = E9_EXPECTED_COLLAB_FINGERPRINT_SHA256,
    collab_embedding_dim: int = E9_COLLAB_DIM,
) -> tuple[str, str]:
    """Verify exact alignment with committed E7 and E8 counts and fingerprints (Abort Rule 2).

    Returns (catalog_fingerprint_sha256, collab_fingerprint_sha256).
    """
    n_catalog = len(catalog_stock_codes)
    if n_catalog != expected_n_catalog:
        raise ValueError(
            f"E7/E8 alignment abort (Rule 2): n_catalog={n_catalog}, "
            f"expected {expected_n_catalog}."
        )
    if n_eligible_test_invoices != expected_n_eligible:
        raise ValueError(
            f"E7/E8 alignment abort (Rule 2): n_eligible_test_invoices={n_eligible_test_invoices}, "
            f"expected {expected_n_eligible}."
        )
    if n_queries_selected != expected_n_queries:
        raise ValueError(
            f"E7/E8 alignment abort (Rule 2): n_queries_selected={n_queries_selected}, "
            f"expected {expected_n_queries}."
        )
    n_train_incidence = len(train_catalog_invoices)
    if n_train_incidence != expected_train_invoices_in_incidence:
        raise ValueError(
            f"E7/E8 alignment abort (Rule 2): "
            f"train_invoices_in_incidence={n_train_incidence}, "
            f"expected {expected_train_invoices_in_incidence}."
        )

    catalog_fp = run_e7.compute_catalog_fingerprint(
        catalog_stock_codes,
        catalog_descriptions,
        model_onnx_sha256=E9_MODEL_ONNX_EXPECTED_SHA256,
        tokenizer_json_sha256=E9_TOKENIZER_JSON_EXPECTED_SHA256,
        max_seq_length=E9_MAX_SEQ_LENGTH,
    )
    if catalog_fp != expected_catalog_fingerprint_sha256:
        raise ValueError(
            f"E7/E8 alignment abort (Rule 2): catalog_fingerprint_sha256={catalog_fp}, "
            f"expected {expected_catalog_fingerprint_sha256}."
        )

    collab_fp = run_e8.compute_collab_fingerprint(
        catalog_stock_codes,
        train_catalog_invoices,
        embedding_dim=collab_embedding_dim,
    )
    if collab_fp != expected_collab_fingerprint_sha256:
        raise ValueError(
            f"E7/E8 alignment abort (Rule 2): collab_fingerprint_sha256={collab_fp}, "
            f"expected {expected_collab_fingerprint_sha256}."
        )

    return catalog_fp, collab_fp


# ---------------------------------------------------------------------------
# Reference Baseline Verification (Section 5, Abort Rule 5)
# ---------------------------------------------------------------------------


def load_reused_e7_e8_baselines(
    *,
    e7_results_path: Path = DEFAULT_E7_RESULTS_PATH,
    e8_results_path: Path = DEFAULT_E8_RESULTS_PATH,
    expected_e7_exact_hit10: float = E9_REF_E7_EXACT_HIT10,
    expected_e8_exact_hit10: float = E9_REF_E8_EXACT_HIT10,
    expected_e8_rk24_hit10: float = E9_REF_E8_RK24_HIT10,
    expected_e7_rk24_hit10: float = E9_REF_E7_RK24_HIT10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and verify committed E7 and E8 reference baselines without rerunning them (Rule 5).

    Returns (reused_baselines_dict, ref_hashes_dict).
    """
    if not e7_results_path.exists():
        raise FileNotFoundError(
            f"Reference baseline integrity abort (Rule 5): E7 reference JSON not found: "
            f"{e7_results_path}."
        )
    if not e8_results_path.exists():
        raise FileNotFoundError(
            f"Reference baseline integrity abort (Rule 5): E8 reference JSON not found: "
            f"{e8_results_path}."
        )

    e7_sha256, e7_bytes = run_e7.sha256_file(e7_results_path)
    e8_sha256, e8_bytes = run_e7.sha256_file(e8_results_path)

    e7_data = json.loads(e7_results_path.read_text(encoding="utf-8"))
    e8_data = json.loads(e8_results_path.read_text(encoding="utf-8"))

    e7_methods = e7_data["methods"]
    e8_methods = e8_data["methods"]

    e7_exact_hit10 = float(e7_methods["exact_cosine"]["per_k"]["10"]["item_hit"])
    e7_rk24_hit10 = float(
        e7_methods["rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]["item_hit"]["mean"]
    )
    e8_exact_hit10 = float(e8_methods["collab_exact_cosine"]["per_k"]["10"]["item_hit"])
    e8_rk24_hit10 = float(
        e8_methods["collab_rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]["item_hit"]["mean"]
    )

    if not math.isclose(e7_exact_hit10, expected_e7_exact_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Reference baseline integrity abort (Rule 5): E7 exact_cosine item_hit@10="
            f"{e7_exact_hit10}, expected {expected_e7_exact_hit10}."
        )
    if not math.isclose(e8_exact_hit10, expected_e8_exact_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Reference baseline integrity abort (Rule 5): E8 collab_exact_cosine item_hit@10="
            f"{e8_exact_hit10}, expected {expected_e8_exact_hit10}."
        )
    if not math.isclose(e8_rk24_hit10, expected_e8_rk24_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Reference baseline integrity abort (Rule 5): E8 collab_rkmeans K=24 mean "
            f"item_hit@10={e8_rk24_hit10}, expected {expected_e8_rk24_hit10}."
        )
    if not math.isclose(e7_rk24_hit10, expected_e7_rk24_hit10, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Reference baseline integrity abort (Rule 5): E7 rkmeans K=24 mean "
            f"item_hit@10={e7_rk24_hit10}, expected {expected_e7_rk24_hit10}."
        )

    reused_baselines = {
        "e7_text": {
            "source_label": "reused_from_e7",
            "reused_from_e7": True,
            "exact_cosine": {
                "source_label": "reused_from_e7",
                "per_k": e7_methods["exact_cosine"]["per_k"],
            },
            "train_popularity": {
                "source_label": "reused_from_e7",
                "per_k": e7_methods["train_popularity"]["per_k"],
            },
            "rkmeans_constrained": {
                "source_label": "reused_from_e7",
                "aggregates": e7_methods["rkmeans_constrained"]["aggregates"],
            },
        },
        "e8_collab": {
            "source_label": "reused_from_e8",
            "reused_from_e8": True,
            "collab_exact_cosine": {
                "source_label": "reused_from_e8",
                "per_k": e8_methods["collab_exact_cosine"]["per_k"],
            },
            "collab_rkmeans_constrained": {
                "source_label": "reused_from_e8",
                "aggregates": e8_methods["collab_rkmeans_constrained"]["aggregates"],
            },
        },
    }

    ref_hashes = {
        "e7_reference_json": {
            "filename": e7_results_path.name,
            "path": str(e7_results_path),
            "observed_bytes": e7_bytes,
            "sha256": e7_sha256,
            "source_label": "reused_from_e7",
            "reused_from_e7": True,
        },
        "e8_reference_json": {
            "filename": e8_results_path.name,
            "path": str(e8_results_path),
            "observed_bytes": e8_bytes,
            "sha256": e8_sha256,
            "source_label": "reused_from_e8",
            "reused_from_e8": True,
        },
    }
    return reused_baselines, ref_hashes


# ---------------------------------------------------------------------------
# Equal-Energy Hybrid Vector Construction (Section 4, Abort Rule 3)
# ---------------------------------------------------------------------------


def compute_hybrid_fingerprint(
    *,
    catalog_fingerprint_sha256: str,
    collab_fingerprint_sha256: str,
    text_npy_sha256: str,
    collab_npy_sha256: str,
    n_catalog: int,
    text_dim: int = E9_TEXT_DIM,
    collab_dim: int = E9_COLLAB_DIM,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for the E9 hybrid vector artifact."""
    payload = json.dumps(
        {
            "experiment": "E9",
            "recipe": "block_l2_f64_sqrt0.5_concat_text_first_f32",
            "catalog_fingerprint_sha256": catalog_fingerprint_sha256,
            "collab_fingerprint_sha256": collab_fingerprint_sha256,
            "text_npy_sha256": text_npy_sha256,
            "collab_npy_sha256": collab_npy_sha256,
            "n_catalog": n_catalog,
            "text_dim": text_dim,
            "collab_dim": collab_dim,
            "hybrid_dim": text_dim + collab_dim,
            "block_energy_weight": E9_BLOCK_ENERGY_WEIGHT,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def construct_equal_energy_hybrid_vectors(
    text_vectors: Any,
    collab_vectors: Any,
    *,
    text_item_ids: Sequence[str] | None = None,
    collab_item_ids: Sequence[str] | None = None,
    expected_n_items: int | None = None,
    expected_text_dim: int = E9_TEXT_DIM,
    expected_collab_dim: int = E9_COLLAB_DIM,
    norm_tolerance: float = E9_NORM_TOLERANCE,
) -> tuple[Any, dict[str, Any]]:
    """Construct equal-energy hybrid vectors H = concat(sqrt(0.5)*T_hat, sqrt(0.5)*C_hat).

    Implements Section 4 & Abort Rule 3:
      1. Validate 2D shapes, item count, block dimensions, and catalog item order.
      2. Promote both blocks to float64 and abort on any non-finite value.
      3. Compute per-row L2 norms in float64 and abort on any zero or non-finite norm.
      4. L2-normalize each block separately in float64.
      5. Scale each normalized block by sqrt(0.5) in float64.
      6. Concatenate text block first, then collaborative block.
      7. Cast to contiguous float32 and verify finiteness and unit-norm tolerance.
    """
    np = _import_numpy()

    t_raw = np.asarray(text_vectors)
    c_raw = np.asarray(collab_vectors)

    if t_raw.ndim != 2 or c_raw.ndim != 2:
        raise ValueError(
            f"Hybrid vector abort (Rule 3): expected 2D arrays for T and C, "
            f"got T.ndim={t_raw.ndim} (shape={t_raw.shape}), "
            f"C.ndim={c_raw.ndim} (shape={c_raw.shape})."
        )

    if expected_n_items is not None:
        if t_raw.shape != (expected_n_items, expected_text_dim):
            raise ValueError(
                f"Hybrid vector abort (Rule 3): text block shape {t_raw.shape} != "
                f"expected ({expected_n_items}, {expected_text_dim})."
            )
        if c_raw.shape != (expected_n_items, expected_collab_dim):
            raise ValueError(
                f"Hybrid vector abort (Rule 3): collab block shape {c_raw.shape} != "
                f"expected ({expected_n_items}, {expected_collab_dim})."
            )
    else:
        if t_raw.shape[0] == 0 or c_raw.shape[0] == 0:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): empty block (T.shape={t_raw.shape}, "
                f"C.shape={c_raw.shape})."
            )
        if t_raw.shape[0] != c_raw.shape[0]:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): row count mismatch between T "
                f"({t_raw.shape[0]}) and C ({c_raw.shape[0]})."
            )
        if t_raw.shape[1] != expected_text_dim:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): text block dim {t_raw.shape[1]} != "
                f"expected {expected_text_dim}."
            )
        if c_raw.shape[1] != expected_collab_dim:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): collab block dim {c_raw.shape[1]} != "
                f"expected {expected_collab_dim}."
            )

    if text_item_ids is not None or collab_item_ids is not None:
        if text_item_ids is None or collab_item_ids is None:
            raise ValueError(
                "Hybrid vector abort (Rule 3): both text_item_ids and collab_item_ids "
                "must be provided when verifying catalog order."
            )
        if len(text_item_ids) != t_raw.shape[0] or len(collab_item_ids) != c_raw.shape[0]:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): item_id count mismatch "
                f"(len(text_item_ids)={len(text_item_ids)}, len(collab_item_ids)={len(collab_item_ids)}, "
                f"n_rows={t_raw.shape[0]})."
            )
        if list(text_item_ids) != list(collab_item_ids):
            raise ValueError(
                "Hybrid vector abort (Rule 3): catalog item order mismatch between "
                "text block and collaborative block."
            )

    t_f64 = np.asarray(t_raw, dtype=np.float64)
    c_f64 = np.asarray(c_raw, dtype=np.float64)

    if not bool(np.isfinite(t_f64).all()):
        n_bad = int(np.sum(~np.isfinite(t_f64)))
        raise ValueError(
            f"Hybrid vector abort (Rule 3): text block T contains {n_bad} "
            "non-finite value(s) before block normalization."
        )
    if not bool(np.isfinite(c_f64).all()):
        n_bad = int(np.sum(~np.isfinite(c_f64)))
        raise ValueError(
            f"Hybrid vector abort (Rule 3): collab block C contains {n_bad} "
            "non-finite value(s) before block normalization."
        )

    t_norms = np.linalg.norm(t_f64, axis=1)
    if not bool(np.isfinite(t_norms).all()):
        raise ValueError(
            "Hybrid vector abort (Rule 3): non-finite row L2 norm in text block T."
        )
    t_zero = np.where(t_norms == 0.0)[0]
    if t_zero.size > 0:
        raise ValueError(
            f"Hybrid vector abort (Rule 3): {int(t_zero.size)} row(s) of text block T "
            "have zero L2 norm before block normalization."
        )

    c_norms = np.linalg.norm(c_f64, axis=1)
    if not bool(np.isfinite(c_norms).all()):
        raise ValueError(
            "Hybrid vector abort (Rule 3): non-finite row L2 norm in collab block C."
        )
    c_zero = np.where(c_norms == 0.0)[0]
    if c_zero.size > 0:
        raise ValueError(
            f"Hybrid vector abort (Rule 3): {int(c_zero.size)} row(s) of collab block C "
            "have zero L2 norm before block normalization."
        )

    # Separate block L2 normalization in float64
    t_hat = t_f64 / t_norms[:, None]
    c_hat = c_f64 / c_norms[:, None]

    # Equal-energy scaling (sqrt(0.5)) and text-first concatenation in float64
    scale = math.sqrt(E9_BLOCK_ENERGY_WEIGHT)
    t_scaled = scale * t_hat
    c_scaled = scale * c_hat
    h_f64 = np.concatenate([t_scaled, c_scaled], axis=1)

    h_f32 = np.ascontiguousarray(h_f64, dtype=np.float32)
    if not bool(np.isfinite(h_f32).all()):
        raise ValueError(
            "Hybrid vector abort (Rule 3): float32 hybrid vectors contain non-finite values."
        )

    h_f32_as_f64 = h_f32.astype(np.float64)
    f32_norms = np.linalg.norm(h_f32_as_f64, axis=1)
    max_abs_norm_error = float(np.max(np.abs(f32_norms - 1.0)))
    if not math.isfinite(max_abs_norm_error) or max_abs_norm_error > norm_tolerance:
        raise ValueError(
            f"Hybrid vector abort (Rule 3): float32 hybrid vectors fail unit-norm tolerance "
            f"(max_abs_norm_error={max_abs_norm_error} > {norm_tolerance})."
        )

    text_energies = np.sum(h_f32_as_f64[:, :expected_text_dim] ** 2, axis=1)
    collab_energies = np.sum(h_f32_as_f64[:, expected_text_dim:] ** 2, axis=1)
    max_block_energy_err = float(
        max(
            np.max(np.abs(text_energies - E9_BLOCK_ENERGY_WEIGHT)),
            np.max(np.abs(collab_energies - E9_BLOCK_ENERGY_WEIGHT)),
        )
    )

    diagnostics = {
        "all_finite": True,
        "l2_normalized": True,
        "max_abs_norm_error": max_abs_norm_error,
        "min_l2_norm": float(np.min(f32_norms)),
        "max_l2_norm": float(np.max(f32_norms)),
        "text_block_mean_energy": float(np.mean(text_energies)),
        "collab_block_mean_energy": float(np.mean(collab_energies)),
        "max_abs_block_energy_error": max_block_energy_err,
    }
    return h_f32, diagnostics


def load_or_recompute_e7_text_block(
    *,
    catalog_stock_codes: Sequence[str],
    catalog_descriptions: Sequence[str],
    catalog_fingerprint_sha256: str,
    vector_cache_dir: Path,
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR,
    expected_bytes: int | None = E9_TEXT_EXPECTED_BYTES,
    expected_sha256: str | None = E9_TEXT_EXPECTED_SHA256,
    text_dim: int = E9_TEXT_DIM,
    norm_tolerance: float = E9_NORM_TOLERANCE,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Dataset, dict[str, Any]]:
    """Reuse verified cached E7 text block .npy or recompute via run_e7.embed_or_load_catalog."""
    n_items = len(catalog_stock_codes)
    npy_path = vector_cache_dir / E9_TEXT_NPY_FILENAME
    meta_path = vector_cache_dir / E9_TEXT_META_FILENAME

    reused_cache = False
    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)
        sha_ok = expected_sha256 is None or npy_sha == expected_sha256
        bytes_ok = expected_bytes is None or npy_bytes == expected_bytes
        if (
            meta.get("catalog_fingerprint_sha256") == catalog_fingerprint_sha256
            and meta.get("n_catalog") == n_items
            and meta.get("embedding_dim") == text_dim
            and meta.get("dtype") == "float32"
            and meta.get("npy_sha256") == npy_sha
            and meta.get("npy_bytes") == npy_bytes
            and sha_ok
            and bytes_ok
        ):
            reused_cache = True
            if progress_cb is not None:
                progress_cb(f"[blocks] reusing verified E7 text block ({npy_path})")
        else:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): existing E7 text cache {npy_path} failed "
                f"metadata/hash verification (bytes={npy_bytes}, sha256={npy_sha})."
            )

    if reused_cache:
        raw_ds = load_embeddings(npy_path)
        vec_checks = validate_dense_embeddings(
            raw_ds,
            expected_n_items=n_items,
            expected_dim=text_dim,
            norm_tolerance=norm_tolerance,
        )
        if not vec_checks["all_finite"] or not vec_checks["l2_normalized"]:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): cached E7 text vectors failed validation "
                f"({vec_checks})."
            )
        ds = Dataset(
            item_ids=list(catalog_stock_codes),
            vectors=raw_ds.vectors,
            source=f"online_retail_ii:e7_text_{text_dim}",
            has_explicit_ids=True,
        )
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)
        info = {
            "filename": npy_path.name,
            "observed_bytes": npy_bytes,
            "sha256": npy_sha,
            "shape": [raw_ds.n_items, raw_ds.dim],
            "dtype": "float32",
            "catalog_fingerprint_sha256": catalog_fingerprint_sha256,
            "max_abs_norm_error": vec_checks["max_abs_norm_error"],
            "reused_cache": True,
        }
        return ds, info

    # Cache absent: verify pinned ONNX artifacts (Abort Rule 1) and recompute via run_e7
    model_path = model_cache_dir / "model.onnx"
    tokenizer_path = model_cache_dir / "tokenizer.json"
    if not model_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Source integrity abort (Rule 1): E7 text cache absent and pinned ONNX artifacts "
            f"missing in {model_cache_dir}."
        )
    model_sha, model_bytes = run_e7.sha256_file(model_path)
    if (
        model_bytes != E9_MODEL_ONNX_EXPECTED_BYTES
        or model_sha != E9_MODEL_ONNX_EXPECTED_SHA256
    ):
        raise ValueError(
            f"Source integrity abort (Rule 1): model.onnx verification failed "
            f"(bytes={model_bytes}, sha256={model_sha})."
        )
    tok_sha, tok_bytes = run_e7.sha256_file(tokenizer_path)
    if (
        tok_bytes != E9_TOKENIZER_JSON_EXPECTED_BYTES
        or tok_sha != E9_TOKENIZER_JSON_EXPECTED_SHA256
    ):
        raise ValueError(
            f"Source integrity abort (Rule 1): tokenizer.json verification failed "
            f"(bytes={tok_bytes}, sha256={tok_sha})."
        )

    if progress_cb is not None:
        progress_cb(
            "[blocks] E7 text cache absent; recomputing via run_e7.embed_or_load_catalog ..."
        )
    ds, emb_info, _rt_ms = run_e7.embed_or_load_catalog(
        catalog_stock_codes=catalog_stock_codes,
        catalog_descriptions=catalog_descriptions,
        model_cache_dir=model_cache_dir,
        embedding_cache_dir=vector_cache_dir,
        model_onnx_sha256=model_sha,
        tokenizer_json_sha256=tok_sha,
        max_seq_length=E9_MAX_SEQ_LENGTH,
        norm_tolerance=norm_tolerance,
        progress_cb=progress_cb,
    )
    if emb_info["catalog_fingerprint_sha256"] != catalog_fingerprint_sha256:
        raise ValueError(
            "E7/E8 alignment abort (Rule 2): recomputed E7 catalog_fingerprint_sha256 mismatch."
        )
    info = {
        "filename": emb_info["npy_filename"],
        "observed_bytes": emb_info["npy_bytes"],
        "sha256": emb_info["npy_sha256"],
        "shape": emb_info["shape"],
        "dtype": emb_info["dtype"],
        "catalog_fingerprint_sha256": emb_info["catalog_fingerprint_sha256"],
        "max_abs_norm_error": emb_info["max_abs_norm_error"],
        "reused_cache": False,
    }
    return ds, info


def load_or_recompute_e8_collab_block(
    *,
    catalog_stock_codes: Sequence[str],
    train_catalog_invoices: Sequence[Sequence[str]],
    collab_fingerprint_sha256: str,
    vector_cache_dir: Path,
    expected_bytes: int | None = E9_COLLAB_EXPECTED_BYTES,
    expected_sha256: str | None = E9_COLLAB_EXPECTED_SHA256,
    collab_dim: int = E9_COLLAB_DIM,
    norm_tolerance: float = E9_NORM_TOLERANCE,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Dataset, dict[str, Any]]:
    """Reuse verified cached E8 collab block .npy or recompute via run_e8."""
    n_items = len(catalog_stock_codes)
    npy_path = vector_cache_dir / E9_COLLAB_NPY_FILENAME
    meta_path = vector_cache_dir / E9_COLLAB_META_FILENAME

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
                progress_cb(f"[blocks] reusing verified E8 collab block ({npy_path})")
        else:
            raise ValueError(
                f"Hybrid vector abort (Rule 3): existing E8 collab cache {npy_path} failed "
                f"metadata/hash verification (bytes={npy_bytes}, sha256={npy_sha})."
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
                f"Hybrid vector abort (Rule 3): cached E8 collab vectors failed validation "
                f"({vec_checks})."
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
            "max_abs_norm_error": vec_checks["max_abs_norm_error"],
            "reused_cache": True,
        }
        return ds, info

    if progress_cb is not None:
        progress_cb(
            "[blocks] E8 collab cache absent; recomputing via run_e8.compute_or_load_collaborative_vectors ..."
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
            "E7/E8 alignment abort (Rule 2): recomputed E8 collab_fingerprint_sha256 mismatch."
        )
    info = {
        "filename": vec_info["npy_filename"],
        "observed_bytes": vec_info["npy_bytes"],
        "sha256": vec_info["npy_sha256"],
        "shape": vec_info["shape"],
        "dtype": vec_info["dtype"],
        "collab_fingerprint_sha256": vec_info["collab_fingerprint_sha256"],
        "max_abs_norm_error": vec_info["max_abs_norm_error"],
        "reused_cache": False,
    }
    return ds, info


def build_or_load_hybrid_vectors(
    *,
    text_dataset: Dataset,
    collab_dataset: Dataset,
    catalog_fingerprint_sha256: str,
    collab_fingerprint_sha256: str,
    text_npy_sha256: str,
    collab_npy_sha256: str,
    vector_cache_dir: Path,
    expected_n_items: int | None = None,
    text_dim: int = E9_TEXT_DIM,
    collab_dim: int = E9_COLLAB_DIM,
    norm_tolerance: float = E9_NORM_TOLERANCE,
    npy_filename: str = E9_HYBRID_NPY_FILENAME,
    meta_filename: str = E9_HYBRID_META_FILENAME,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Dataset, dict[str, Any]]:
    """Construct or load cached float32 hybrid vectors, then load offline via sid_doctor."""
    n_items = len(text_dataset.item_ids)
    hybrid_dim = text_dim + collab_dim
    hybrid_fp = compute_hybrid_fingerprint(
        catalog_fingerprint_sha256=catalog_fingerprint_sha256,
        collab_fingerprint_sha256=collab_fingerprint_sha256,
        text_npy_sha256=text_npy_sha256,
        collab_npy_sha256=collab_npy_sha256,
        n_catalog=n_items,
        text_dim=text_dim,
        collab_dim=collab_dim,
    )

    npy_path = vector_cache_dir / npy_filename
    meta_path = vector_cache_dir / meta_filename

    reused_cache = False
    block_diag: dict[str, Any] | None = None

    if npy_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            npy_sha, npy_bytes = run_e7.sha256_file(npy_path)
            if (
                meta.get("hybrid_fingerprint_sha256") == hybrid_fp
                and meta.get("n_catalog") == n_items
                and meta.get("text_dim") == text_dim
                and meta.get("collab_dim") == collab_dim
                and meta.get("hybrid_dim") == hybrid_dim
                and meta.get("dtype") == "float32"
                and meta.get("npy_sha256") == npy_sha
                and meta.get("npy_bytes") == npy_bytes
                and isinstance(meta.get("block_energy_diagnostics"), dict)
            ):
                reused_cache = True
                block_diag = meta["block_energy_diagnostics"]
                if progress_cb is not None:
                    progress_cb(f"[hybrid] reusing cached hybrid vectors ({npy_path})")
        except (OSError, json.JSONDecodeError, ValueError):
            reused_cache = False

    if not reused_cache:
        np = _import_numpy()
        if progress_cb is not None:
            progress_cb(
                f"[hybrid] constructing equal-energy hybrid vectors "
                f"({n_items}x{text_dim} + {n_items}x{collab_dim} -> {n_items}x{hybrid_dim}) ..."
            )
        h_f32, diag = construct_equal_energy_hybrid_vectors(
            text_dataset.vectors,
            collab_dataset.vectors,
            text_item_ids=text_dataset.item_ids,
            collab_item_ids=collab_dataset.item_ids,
            expected_n_items=expected_n_items,
            expected_text_dim=text_dim,
            expected_collab_dim=collab_dim,
            norm_tolerance=norm_tolerance,
        )
        block_diag = {
            "text_block_mean_energy": diag["text_block_mean_energy"],
            "collab_block_mean_energy": diag["collab_block_mean_energy"],
            "max_abs_block_energy_error": diag["max_abs_block_energy_error"],
        }

        vector_cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = npy_path.with_name(npy_path.name + ".tmp")
        with tmp_npy.open("wb") as f:
            np.save(f, h_f32)
        tmp_npy.replace(npy_path)
        npy_sha, npy_bytes = run_e7.sha256_file(npy_path)

        sidecar = {
            "schema_version": 1,
            "experiment": "E9",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "hybrid_fingerprint_sha256": hybrid_fp,
            "catalog_fingerprint_sha256": catalog_fingerprint_sha256,
            "collab_fingerprint_sha256": collab_fingerprint_sha256,
            "text_npy_sha256": text_npy_sha256,
            "collab_npy_sha256": collab_npy_sha256,
            "n_catalog": n_items,
            "text_dim": text_dim,
            "collab_dim": collab_dim,
            "hybrid_dim": hybrid_dim,
            "block_energy_weight": E9_BLOCK_ENERGY_WEIGHT,
            "block_order": ["text", "collab"],
            "dtype": "float32",
            "npy_filename": npy_path.name,
            "npy_bytes": npy_bytes,
            "npy_sha256": npy_sha,
            "block_energy_diagnostics": block_diag,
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
        expected_dim=hybrid_dim,
        norm_tolerance=norm_tolerance,
    )
    if not vec_checks["all_finite"] or not vec_checks["l2_normalized"]:
        raise ValueError(
            "Hybrid vector abort (Rule 3): cached float32 hybrid vectors failed "
            f"validation ({vec_checks})."
        )

    dataset = Dataset(
        item_ids=list(text_dataset.item_ids),
        vectors=raw_ds.vectors,
        source=f"online_retail_ii:hybrid_text{text_dim}_collab{collab_dim}",
        has_explicit_ids=True,
    )
    assert block_diag is not None
    info = {
        "reused_cache": reused_cache,
        "hybrid_fingerprint_sha256": hybrid_fp,
        "filename": npy_path.name,
        "observed_bytes": npy_bytes,
        "sha256": npy_sha,
        "shape": [raw_ds.n_items, raw_ds.dim],
        "dtype": "float32",
        "all_finite": vec_checks["all_finite"],
        "l2_normalized": vec_checks["l2_normalized"],
        "max_abs_norm_error": vec_checks["max_abs_norm_error"],
        "min_l2_norm": vec_checks["min_l2_norm"],
        "max_l2_norm": vec_checks["max_l2_norm"],
        "block_energy_diagnostics": block_diag,
    }
    return dataset, info


# ---------------------------------------------------------------------------
# Primary Hypothesis Verdict (Section 7)
# ---------------------------------------------------------------------------


def evaluate_e9_hypothesis(
    *,
    h_hybrid_exact: float,
    h_hybrid_rk24: float,
    h_best_single_exact: float = E9_BEST_SINGLE_EXACT_HIT10,
    h_best_single_rk24: float = E9_BEST_SINGLE_RK24_HIT10,
) -> dict[str, Any]:
    """Evaluate preregistered E9 primary hypothesis (Section 7).

    SUPPORTED iff BOTH strict inequalities hold:
      H_hybrid_exact > 0.202 AND H_hybrid_rk24 > 0.12333745175205219.
    FALSIFIED if either fails (including equality).
    """
    beats_best_single_exact = h_hybrid_exact > h_best_single_exact
    beats_best_single_rk24 = h_hybrid_rk24 > h_best_single_rk24
    verdict = (
        "SUPPORTED" if (beats_best_single_exact and beats_best_single_rk24) else "FALSIFIED"
    )
    retention_vs_hybrid_exact = (
        h_hybrid_rk24 / h_hybrid_exact if h_hybrid_exact > 0.0 else None
    )
    return {
        "verdict": verdict,
        "H_hybrid_exact": h_hybrid_exact,
        "H_hybrid_rk24": h_hybrid_rk24,
        "H_best_single_exact": h_best_single_exact,
        "H_best_single_rk24": h_best_single_rk24,
        "beats_best_single_exact": beats_best_single_exact,
        "beats_best_single_rk24": beats_best_single_rk24,
        "delta_exact_vs_best_single": h_hybrid_exact - h_best_single_exact,
        "delta_rk24_vs_best_single": h_hybrid_rk24 - h_best_single_rk24,
        "descriptive_retention_ratio_vs_hybrid_exact": retention_vs_hybrid_exact,
    }


# ---------------------------------------------------------------------------
# End-to-End Core & Experiment Runner
# ---------------------------------------------------------------------------


def run_e9_core(
    *,
    catalog_dataset: Dataset,
    queries: Sequence[Any],
    levels: int = E9_LEVELS,
    codebook_sizes: Sequence[int] = E9_CODEBOOK_SIZES,
    seeds: Sequence[int] = E9_SEEDS,
    max_iter: int = E9_MAX_ITER,
    beam_width: int = E9_BEAM_WIDTH,
    num_results: int = E9_NUM_RESULTS,
    ks: Sequence[int] = E9_KS,
    primary_k: int = E9_PRIMARY_K,
    h_best_single_exact: float = E9_BEST_SINGLE_EXACT_HIT10,
    h_best_single_rk24: float = E9_BEST_SINGLE_RK24_HIT10,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run E9 hybrid methods (hybrid_exact_cosine and hybrid_rkmeans_constrained)."""
    np = _import_numpy()

    stock_codes = catalog_dataset.item_ids
    item_to_idx = {sc: idx for idx, sc in enumerate(stock_codes)}
    # Single-source float32 values promoted losslessly to float64 for dot products & query means
    catalog_matrix = np.asarray(catalog_dataset.vectors, dtype=np.float32).astype(
        np.float64
    )
    # Reuse E8 query builder (accumulates mean in float64, L2-normalizes, aborts on Rule 4)
    query_matrix = run_e8.build_e8_query_vectors(queries, item_to_idx, catalog_matrix)

    if progress_cb is not None:
        progress_cb(f"[exact] running hybrid_exact_cosine on {len(queries)} queries ...")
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
                    f"[rkmeans] fitting hybrid K={k_cb}, L={levels}, seed={seed} ..."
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

            # Abort Rule 6: Decoder bug abort
            for cutoff_k in ks:
                dup_rate = cce_res["per_k"][str(cutoff_k)]["duplicate_prediction_rate"]
                if dup_rate > 0.0:
                    raise RuntimeError(
                        f"Decoder bug abort (Rule 6): constrained_beam_search produced "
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
    h_hybrid_exact = float(exact_metrics[primary_k_key]["item_hit"])
    target_cb_key = str(max(codebook_sizes))
    h_hybrid_rk24 = float(
        rkmeans_aggregates[target_cb_key]["per_k"][primary_k_key]["item_hit"]["mean"]
    )
    hypothesis = evaluate_e9_hypothesis(
        h_hybrid_exact=h_hybrid_exact,
        h_hybrid_rk24=h_hybrid_rk24,
        h_best_single_exact=h_best_single_exact,
        h_best_single_rk24=h_best_single_rk24,
    )

    return {
        "methods": {
            "hybrid_exact_cosine": {
                "per_k": exact_metrics,
                "runtime_ms": exact_ms,
            },
            "hybrid_rkmeans_constrained": {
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


def run_e9_experiment(
    *,
    zip_path: Path = DEFAULT_ZIP_PATH,
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR,
    vector_cache_dir: Path = DEFAULT_VECTOR_CACHE_DIR,
    e7_results_path: Path = DEFAULT_E7_RESULTS_PATH,
    e8_results_path: Path = DEFAULT_E8_RESULTS_PATH,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute full preregistered experiment E9 end-to-end."""
    t_total = time.perf_counter()

    # Abort Rule 5: Load and verify committed E7/E8 reference baselines first
    if progress_cb is not None:
        progress_cb("[verify] loading and verifying committed E7/E8 reference baselines ...")
    reused_baselines, ref_hashes = load_reused_e7_e8_baselines(
        e7_results_path=e7_results_path,
        e8_results_path=e8_results_path,
    )

    # Abort Rule 1: Source integrity verification before modeling
    if progress_cb is not None:
        progress_cb("[verify] verifying dataset zip and xlsx sizes and SHA-256 hashes ...")
    hashes, xlsx_bytes = run_e8.verify_e8_source_integrity(zip_path=zip_path)
    hashes.update(ref_hashes)

    # Parse & clean xlsx using E7/E8 helpers
    t_parse = time.perf_counter()
    prepared = run_e8.parse_and_prepare_e8_xlsx_stream(
        io.BytesIO(xlsx_bytes),
        split_boundary=E9_SPLIT_BOUNDARY,
        min_train_invoices=E9_MIN_TRAIN_INVOICES,
        min_basket_items=E9_MIN_BASKET_ITEMS,
        max_basket_items=E9_MAX_BASKET_ITEMS,
        progress_cb=progress_cb,
    )
    del xlsx_bytes
    parse_clean_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)

    queries, ctx_size_dist = run_e7.select_basket_queries(
        prepared.test_eligible_invoices,
        max_queries=E9_MAX_QUERIES,
    )

    # Abort Rule 2: Exact E7/E8 alignment verification before any modeling
    if progress_cb is not None:
        progress_cb("[verify] verifying exact E7/E8 catalog, incidence, query counts & fingerprints ...")
    catalog_fp, collab_fp = verify_e7_e8_alignment(
        catalog_stock_codes=prepared.catalog_stock_codes,
        catalog_descriptions=prepared.catalog_descriptions,
        train_catalog_invoices=prepared.train_catalog_invoices,
        n_eligible_test_invoices=len(prepared.test_eligible_invoices),
        n_queries_selected=len(queries),
    )
    hashes["catalog_fingerprint_sha256"] = catalog_fp
    hashes["collab_fingerprint_sha256"] = collab_fp

    # Load or recompute E7 text & E8 collab blocks, then construct/load E9 hybrid vectors (Rule 3)
    t_hybrid = time.perf_counter()
    text_ds, text_info = load_or_recompute_e7_text_block(
        catalog_stock_codes=prepared.catalog_stock_codes,
        catalog_descriptions=prepared.catalog_descriptions,
        catalog_fingerprint_sha256=catalog_fp,
        vector_cache_dir=vector_cache_dir,
        model_cache_dir=model_cache_dir,
        progress_cb=progress_cb,
    )
    collab_ds, collab_info = load_or_recompute_e8_collab_block(
        catalog_stock_codes=prepared.catalog_stock_codes,
        train_catalog_invoices=prepared.train_catalog_invoices,
        collab_fingerprint_sha256=collab_fp,
        vector_cache_dir=vector_cache_dir,
        progress_cb=progress_cb,
    )
    hybrid_ds, hybrid_info = build_or_load_hybrid_vectors(
        text_dataset=text_ds,
        collab_dataset=collab_ds,
        catalog_fingerprint_sha256=catalog_fp,
        collab_fingerprint_sha256=collab_fp,
        text_npy_sha256=text_info["sha256"],
        collab_npy_sha256=collab_info["sha256"],
        vector_cache_dir=vector_cache_dir,
        expected_n_items=E9_EXPECTED_N_CATALOG,
        text_dim=E9_TEXT_DIM,
        collab_dim=E9_COLLAB_DIM,
        norm_tolerance=E9_NORM_TOLERANCE,
        progress_cb=progress_cb,
    )
    hybrid_vectors_ms = round((time.perf_counter() - t_hybrid) * 1000.0, 2)

    hashes["source_e7_text_npy"] = text_info
    hashes["source_e8_collab_npy"] = collab_info
    hashes["hybrid_vectors_npy"] = {
        "filename": hybrid_info["filename"],
        "observed_bytes": hybrid_info["observed_bytes"],
        "sha256": hybrid_info["sha256"],
        "shape": hybrid_info["shape"],
        "dtype": hybrid_info["dtype"],
        "max_abs_norm_error": hybrid_info["max_abs_norm_error"],
        "hybrid_fingerprint_sha256": hybrid_info["hybrid_fingerprint_sha256"],
        "reused_cache": hybrid_info["reused_cache"],
    }

    # Run hybrid exact cosine + RK-Means constrained beam search (Abort Rules 4 & 6)
    core = run_e9_core(
        catalog_dataset=hybrid_ds,
        queries=queries,
        levels=E9_LEVELS,
        codebook_sizes=E9_CODEBOOK_SIZES,
        seeds=E9_SEEDS,
        max_iter=E9_MAX_ITER,
        beam_width=E9_BEAM_WIDTH,
        num_results=E9_NUM_RESULTS,
        ks=E9_KS,
        primary_k=E9_PRIMARY_K,
        h_best_single_exact=E9_BEST_SINGLE_EXACT_HIT10,
        h_best_single_rk24=E9_BEST_SINGLE_RK24_HIT10,
        progress_cb=progress_cb,
    )

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    cleaning_and_split = {
        **prepared.cleaning_stats,
        "n_queries_selected": len(queries),
        "context_size_distribution": ctx_size_dist,
        "e7_e8_alignment_verified": True,
    }

    provenance = {
        "dataset_name": E9_DATASET_NAME,
        "citation": E9_DATASET_CITATION,
        "license": E9_DATASET_LICENSE,
        "download_url": E9_DATASET_URL,
        "text_model_repo": run_e7.E7_MODEL_REPO,
        "text_model_license": run_e7.E7_MODEL_LICENSE,
        "text_model_revision": run_e7.E7_MODEL_REVISION,
        "hybrid_method": (
            "separate float64 blockwise L2 normalization of E7 MiniLM text (384-dim) and "
            "E8 train-only collaborative (128-dim), equal-energy sqrt(0.5) scaling per block, "
            "text-first concatenation (512-dim), cast to contiguous float32"
        ),
        "e7_reference_results": ref_hashes["e7_reference_json"],
        "e8_reference_results": ref_hashes["e8_reference_json"],
    }

    config = {
        "split_boundary": E9_SPLIT_BOUNDARY.isoformat(sep=" "),
        "min_train_invoices": E9_MIN_TRAIN_INVOICES,
        "max_queries": E9_MAX_QUERIES,
        "min_basket_items": E9_MIN_BASKET_ITEMS,
        "max_basket_items": E9_MAX_BASKET_ITEMS,
        "expected_n_catalog": E9_EXPECTED_N_CATALOG,
        "expected_n_eligible": E9_EXPECTED_N_ELIGIBLE,
        "expected_n_queries": E9_EXPECTED_N_QUERIES,
        "expected_train_invoices_in_incidence": E9_EXPECTED_TRAIN_INVOICES_IN_INCIDENCE,
        "expected_catalog_fingerprint_sha256": E9_EXPECTED_CATALOG_FINGERPRINT_SHA256,
        "expected_collab_fingerprint_sha256": E9_EXPECTED_COLLAB_FINGERPRINT_SHA256,
        "text_dim": E9_TEXT_DIM,
        "collab_dim": E9_COLLAB_DIM,
        "hybrid_dim": E9_HYBRID_DIM,
        "block_order": ["text", "collab"],
        "block_energy_weight": E9_BLOCK_ENERGY_WEIGHT,
        "block_scale": E9_BLOCK_SCALE,
        "norm_tolerance": E9_NORM_TOLERANCE,
        "levels": E9_LEVELS,
        "codebook_sizes": list(E9_CODEBOOK_SIZES),
        "seeds": list(E9_SEEDS),
        "max_iter": E9_MAX_ITER,
        "balanced": False,
        "beam_width": E9_BEAM_WIDTH,
        "num_results": E9_NUM_RESULTS,
        "ks": list(E9_KS),
        "primary_k": E9_PRIMARY_K,
        "hypothesis_thresholds": {
            "H_best_single_exact": E9_BEST_SINGLE_EXACT_HIT10,
            "H_best_single_exact_source": "reused_from_e7",
            "H_best_single_rk24": E9_BEST_SINGLE_RK24_HIT10,
            "H_best_single_rk24_source": "reused_from_e8",
            "operator": "strict_greater_both",
        },
    }

    return {
        "schema_version": 1,
        "experiment": "E9",
        "status": "completed",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provenance": provenance,
        "hashes": hashes,
        "config": config,
        "cleaning_and_split": cleaning_and_split,
        "hybrid_vectors": {
            "block_energy_diagnostics": hybrid_info["block_energy_diagnostics"],
            "validation": {
                "all_finite": hybrid_info["all_finite"],
                "l2_normalized": hybrid_info["l2_normalized"],
                "max_abs_norm_error": hybrid_info["max_abs_norm_error"],
                "min_l2_norm": hybrid_info["min_l2_norm"],
                "max_l2_norm": hybrid_info["max_l2_norm"],
            },
        },
        "methods": core["methods"],
        "reused_single_signal_baselines": reused_baselines,
        "hypothesis": core["hypothesis"],
        "runtimes_ms": {
            "parse_and_clean": parse_clean_ms,
            "block_load_and_hybrid_vectors": hybrid_vectors_ms,
            **core["stage_runtimes_ms"],
            "total": total_ms,
        },
        "bug_fix_log": [],
        "limitations": E9_LIMITATIONS,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e9.py",
        description=(
            "Run preregistered experiment E9 (UCI Online Retail II equal-energy "
            "hybrid text + collaborative embeddings under RK-Means SID)."
        ),
    )
    parser.add_argument(
        "--zip-path",
        type=str,
        default=str(DEFAULT_ZIP_PATH),
        help=f"Path to cached UCI Online Retail II zip (default: {DEFAULT_ZIP_PATH}).",
    )
    parser.add_argument(
        "--model-cache-dir",
        type=str,
        default=str(DEFAULT_MODEL_CACHE_DIR),
        help=(
            "Directory containing pinned ONNX model.onnx & tokenizer.json if E7 text "
            f"cache must be recomputed (default: {DEFAULT_MODEL_CACHE_DIR})."
        ),
    )
    parser.add_argument(
        "--vector-cache-dir",
        type=str,
        default=str(DEFAULT_VECTOR_CACHE_DIR),
        help=f"Directory for cached E7/E8/E9 .npy + metadata (default: {DEFAULT_VECTOR_CACHE_DIR}).",
    )
    parser.add_argument(
        "--e7-results",
        type=str,
        default=str(DEFAULT_E7_RESULTS_PATH),
        help=f"Path to E7 reference results JSON (default: {DEFAULT_E7_RESULTS_PATH}).",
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
        help="Offline mode (E9 never makes network calls; flag accepted for CLI consistency).",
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
    k12 = methods["hybrid_rkmeans_constrained"]["aggregates"]["12"]["per_k"]["10"]
    k24 = methods["hybrid_rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]

    print(
        f"E9 complete: n_catalog={cs['n_catalog']}, "
        f"train_incidence_invoices={cs['train_invoices_in_incidence']}, "
        f"n_queries={cs['n_queries_selected']}, "
        f"total_runtime={rt['total'] / 1000.0:.2f}s"
    )
    print(
        f"  hybrid_exact_cosine: item_hit@10={methods['hybrid_exact_cosine']['per_k']['10']['item_hit']:.6f}, "
        f"item_ndcg@10={methods['hybrid_exact_cosine']['per_k']['10']['item_ndcg']:.6f}"
    )
    print(
        f"  hybrid_rkmeans K=12: item_hit@10={k12['item_hit']['mean']:.6f} +/- {k12['item_hit']['std']:.6f}, "
        f"sid_hit@10={k12['sid_hit']['mean']:.6f}, "
        f"invalid@10={k12['invalid_prediction_rate']['mean']:.6f}"
    )
    print(
        f"  hybrid_rkmeans K=24: item_hit@10={k24['item_hit']['mean']:.6f} +/- {k24['item_hit']['std']:.6f}, "
        f"sid_hit@10={k24['sid_hit']['mean']:.6f}, "
        f"invalid@10={k24['invalid_prediction_rate']['mean']:.6f}"
    )
    print(
        f"  PRIMARY HYPOTHESIS VERDICT: {hyp['verdict']} "
        f"(H_hybrid_exact={hyp['H_hybrid_exact']:.6f} > {hyp['H_best_single_exact']:.6f}: "
        f"{hyp['beats_best_single_exact']}; "
        f"H_hybrid_rk24={hyp['H_hybrid_rk24']:.6f} > {hyp['H_best_single_rk24']:.6f}: "
        f"{hyp['beats_best_single_rk24']})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    progress_cb = None if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))

    try:
        result = run_e9_experiment(
            zip_path=Path(args.zip_path),
            model_cache_dir=Path(args.model_cache_dir),
            vector_cache_dir=Path(args.vector_cache_dir),
            e7_results_path=Path(args.e7_results),
            e8_results_path=Path(args.e8_results),
            progress_cb=progress_cb,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"E9 ERROR: {exc}", file=sys.stderr)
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
