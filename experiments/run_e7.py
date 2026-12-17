#!/usr/bin/env python3
"""Run preregistered experiment E7: Real Retail Basket Description-Embedding Retrieval
Under RK-Means SID Quantization (UCI Online Retail II).

Implements the exact preregistered protocol in experiments/E7_PROTOCOL.md.
Requires optional inference/numeric dependencies (numpy, onnxruntime, tokenizers)
available in .venv, while core tokenization, trie, decoding, and CCE primitives
come from src/sid_doctor/.

Usage:
    PYTHONPATH=src .venv/bin/python experiments/run_e7.py --offline
    PYTHONPATH=src .venv/bin/python experiments/run_e7.py --offline --output experiments/results/e7_online_retail_ii.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
import posixpath
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from sid_doctor.data import Dataset, load_embeddings
from sid_doctor.decode import constrained_beam_search
from sid_doctor.stability import summarize_values, validate_dense_embeddings
from sid_doctor.tokenizer import RKMeansTokenizer
from sid_doctor.trie import PrefixTrie

# ---------------------------------------------------------------------------
# Preregistered Constants (experiments/E7_PROTOCOL.md)
# ---------------------------------------------------------------------------

E7_DATASET_NAME = "UCI Online Retail II"
E7_DATASET_CITATION = (
    "Chen, D. (2012), Online Retail II, UCI Machine Learning Repository, "
    "DOI 10.24432/C5CG6D"
)
E7_DATASET_LICENSE = "CC BY 4.0"
E7_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
)
E7_ZIP_EXPECTED_BYTES = 45_622_418
E7_ZIP_EXPECTED_SHA256 = (
    "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
)
E7_XLSX_FILENAME = "online_retail_II.xlsx"
E7_XLSX_EXPECTED_BYTES = 45_622_278

E7_MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
E7_MODEL_LICENSE = "Apache-2.0"
E7_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
E7_MODEL_EMBEDDING_DIM = 384
E7_MODEL_MAX_SEQ_LENGTH = 256
E7_MODEL_ONNX_EXPECTED_BYTES = 90_405_214
E7_MODEL_ONNX_EXPECTED_SHA256 = (
    "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
)
E7_TOKENIZER_EXPECTED_BYTES = 466_247
E7_TOKENIZER_EXPECTED_SHA256 = (
    "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
)
E7_NORM_TOLERANCE = 0.001

E7_SPLIT_BOUNDARY = datetime.datetime(2011, 10, 1, 0, 0, 0)
E7_MIN_TRAIN_INVOICES = 5
E7_MIN_CATALOG_ITEMS = 500
E7_MIN_ELIGIBLE_QUERIES = 100
E7_MAX_QUERIES = 500
E7_MIN_BASKET_ITEMS = 3
E7_MAX_BASKET_ITEMS = 10

E7_LEVELS = 3
E7_CODEBOOK_SIZES: tuple[int, ...] = (12, 24)
E7_SEEDS: tuple[int, ...] = (0, 1, 2)
E7_MAX_ITER = 20
E7_BEAM_WIDTH = 16
E7_NUM_RESULTS = 10
E7_KS: tuple[int, ...] = (5, 10)
E7_PRIMARY_K = 10
E7_MIN_EXACT_RETENTION = 0.50

DEFAULT_ZIP_PATH = Path(".cache") / "online_retail_ii" / "online_retail_ii.zip"
DEFAULT_MODEL_CACHE_DIR = Path(".cache") / "e4_minilm"
DEFAULT_EMBED_CACHE_DIR = Path(".cache") / "online_retail_ii"
DEFAULT_OUTPUT = Path("experiments") / "results" / "e7_online_retail_ii.json"

HEADER_ALIASES: dict[str, frozenset[str]] = {
    "invoice_id": frozenset({"invoice", "invoiceno"}),
    "stock_code": frozenset({"stockcode"}),
    "description": frozenset({"description"}),
    "quantity": frozenset({"quantity"}),
    "invoice_date": frozenset({"invoicedate"}),
    "unit_price": frozenset({"price", "unitprice"}),
    "customer_id": frozenset({"customer id", "customerid"}),
}
REQUIRED_COLUMNS: tuple[str, ...] = (
    "invoice_id",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
)

E7_LIMITATIONS: list[str] = [
    "Zero-parameter scorer, not a trained seq2seq model: the SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.",
    "Description-only embeddings: items are represented solely by modal train text descriptions via all-MiniLM-L6-v2 (no collaborative filtering, co-occurrence training, price, quantity, or customer history).",
    "Single wholesale gift retailer corpus: UCI Online Retail II reflects one UK online wholesale/gift retailer (2009-2011); results do not generalize across domains or catalogs.",
    "Hash-selected basket target: holding out one deterministically hashed item from a basket measures basket-completion similarity, not chronological next-item prediction.",
    "Small query cap (<= 500 queries): evaluation is capped at 500 held-out test invoices, limiting statistical precision for small differences.",
    "CCE uniform-credit assumption: fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.",
    "No novelty & no general downstream claim: CCE is due to Zhang et al. (arXiv:2605.25330v2, CIKM 2026); E7 makes no novelty claim and no general downstream recommendation quality claim.",
]

_EXCEL_EPOCH = datetime.datetime(1899, 12, 30, 0, 0, 0)
_MAX_EXCEL_SERIAL = 2_958_465.0  # Up to year 9999


# ---------------------------------------------------------------------------
# Hashing & Integrity Verification
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_size: int = 1_048_576) -> tuple[str, int]:
    """Compute (hex_sha256, byte_size) of a file via streaming reads."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def verify_source_integrity(
    *,
    zip_path: Path,
    model_cache_dir: Path,
) -> dict[str, Any]:
    """Verify zip, contained xlsx, and pinned ONNX artifact sizes/hashes (Abort Rule 1)."""
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset zip not found: {zip_path}. Place UCI Online Retail II zip at {zip_path}."
        )

    zip_sha256, zip_bytes = sha256_file(zip_path)
    if zip_bytes != E7_ZIP_EXPECTED_BYTES:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): zip size mismatch for {zip_path}: "
            f"observed {zip_bytes} bytes, expected {E7_ZIP_EXPECTED_BYTES} bytes."
        )
    if zip_sha256 != E7_ZIP_EXPECTED_SHA256:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): zip SHA-256 mismatch for {zip_path}: "
            f"observed {zip_sha256}, expected {E7_ZIP_EXPECTED_SHA256}."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        xlsx_member = _find_xlsx_member(zf)
        xlsx_info = zf.getinfo(xlsx_member)
        if xlsx_info.file_size != E7_XLSX_EXPECTED_BYTES:
            raise ValueError(
                f"Pre-run integrity abort (Rule 1): {E7_XLSX_FILENAME} uncompressed size mismatch: "
                f"observed {xlsx_info.file_size} bytes, expected {E7_XLSX_EXPECTED_BYTES} bytes."
            )

    model_onnx_path = model_cache_dir / "model.onnx"
    tokenizer_json_path = model_cache_dir / "tokenizer.json"

    if not model_onnx_path.exists():
        raise FileNotFoundError(
            f"Pinned ONNX model not found: {model_onnx_path}. "
            "Ensure E4 model cache is present in .cache/e4_minilm/."
        )
    if not tokenizer_json_path.exists():
        raise FileNotFoundError(
            f"Pinned tokenizer.json not found: {tokenizer_json_path}. "
            "Ensure E4 model cache is present in .cache/e4_minilm/."
        )

    model_sha256, model_bytes = sha256_file(model_onnx_path)
    if model_bytes != E7_MODEL_ONNX_EXPECTED_BYTES:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): model.onnx size mismatch: "
            f"observed {model_bytes} bytes, expected {E7_MODEL_ONNX_EXPECTED_BYTES} bytes."
        )
    if model_sha256 != E7_MODEL_ONNX_EXPECTED_SHA256:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): model.onnx SHA-256 mismatch: "
            f"observed {model_sha256}, expected {E7_MODEL_ONNX_EXPECTED_SHA256}."
        )

    tok_sha256, tok_bytes = sha256_file(tokenizer_json_path)
    if tok_bytes != E7_TOKENIZER_EXPECTED_BYTES:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): tokenizer.json size mismatch: "
            f"observed {tok_bytes} bytes, expected {E7_TOKENIZER_EXPECTED_BYTES} bytes."
        )
    if tok_sha256 != E7_TOKENIZER_EXPECTED_SHA256:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): tokenizer.json SHA-256 mismatch: "
            f"observed {tok_sha256}, expected {E7_TOKENIZER_EXPECTED_SHA256}."
        )

    return {
        "online_retail_ii_zip": {
            "expected_bytes": E7_ZIP_EXPECTED_BYTES,
            "observed_bytes": zip_bytes,
            "sha256": zip_sha256,
            "verified": True,
        },
        "online_retail_ii_xlsx": {
            "member_name": xlsx_member,
            "expected_bytes": E7_XLSX_EXPECTED_BYTES,
            "observed_bytes": xlsx_info.file_size,
            "verified": True,
        },
        "model_onnx": {
            "expected_bytes": E7_MODEL_ONNX_EXPECTED_BYTES,
            "observed_bytes": model_bytes,
            "sha256": model_sha256,
            "verified": True,
        },
        "tokenizer_json": {
            "expected_bytes": E7_TOKENIZER_EXPECTED_BYTES,
            "observed_bytes": tok_bytes,
            "sha256": tok_sha256,
            "verified": True,
        },
    }


def _find_xlsx_member(zf: zipfile.ZipFile) -> str:
    """Locate online_retail_II.xlsx inside the dataset zip archive."""
    names = zf.namelist()
    if E7_XLSX_FILENAME in names:
        return E7_XLSX_FILENAME
    matches = [n for n in names if n.endswith("/" + E7_XLSX_FILENAME) or n == E7_XLSX_FILENAME]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"Expected '{E7_XLSX_FILENAME}' inside zip archive; found members: {names}."
    )


# ---------------------------------------------------------------------------
# Stdlib-only Streaming XLSX Parser
# ---------------------------------------------------------------------------


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _col_ref_to_index(cell_ref: str) -> int:
    """Convert Excel cell reference (e.g. 'A1', 'AA12') to 0-based column index."""
    idx = 0
    found = False
    for ch in cell_ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
            found = True
        elif "a" <= ch <= "z":
            idx = idx * 26 + (ord(ch) - ord("a") + 1)
            found = True
        else:
            break
    if not found:
        raise ValueError(f"Invalid Excel cell reference: {cell_ref!r}")
    return idx - 1


def _extract_inline_or_si_text(elem: ET.Element) -> str:
    """Extract text from an <si> or <is> element (handles plain <t> and rich-text <r><t>)."""
    parts: list[str] = []
    for child in elem:
        ltag = _local_tag(child.tag)
        if ltag == "t":
            if child.text:
                parts.append(child.text)
        elif ltag == "r":
            for sub in child:
                if _local_tag(sub.tag) == "t" and sub.text:
                    parts.append(sub.text)
    return "".join(parts)


def _load_shared_strings(xlsx_zf: zipfile.ZipFile) -> list[str]:
    """Stream-parse xl/sharedStrings.xml into a list of strings (if present)."""
    target = None
    for name in xlsx_zf.namelist():
        if name.lower() == "xl/sharedstrings.xml":
            target = name
            break
    if target is None:
        return []

    strings: list[str] = []
    with xlsx_zf.open(target, "r") as stream:
        for _event, elem in ET.iterparse(stream, events=("end",)):
            if _local_tag(elem.tag) == "si":
                strings.append(_extract_inline_or_si_text(elem))
                elem.clear()
    return strings


def _get_workbook_sheets(xlsx_zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Return list of (sheet_name, zip_member_path) in workbook order."""
    rels_map: dict[str, str] = {}
    with xlsx_zf.open("xl/_rels/workbook.xml.rels", "r") as stream:
        rels_tree = ET.parse(stream)
        for rel in rels_tree.getroot():
            if _local_tag(rel.tag) == "Relationship":
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target")
                if rid and target:
                    rels_map[rid] = target

    sheets: list[tuple[str, str]] = []
    with xlsx_zf.open("xl/workbook.xml", "r") as stream:
        wb_tree = ET.parse(stream)
        for elem in wb_tree.getroot().iter():
            if _local_tag(elem.tag) == "sheet":
                name = elem.attrib.get("name", "")
                rid = None
                for k, v in elem.attrib.items():
                    if _local_tag(k) == "id":
                        rid = v
                        break
                if not rid or rid not in rels_map:
                    raise ValueError(
                        f"Worksheet '{name}' references unknown relationship ID {rid!r}."
                    )
                raw_target = rels_map[rid]
                if raw_target.startswith("/"):
                    member_path = raw_target.lstrip("/")
                else:
                    member_path = posixpath.normpath(posixpath.join("xl", raw_target))
                sheets.append((name, member_path))

    if not sheets:
        raise ValueError("Workbook contains no worksheets.")
    return sheets


# Cell representation: (cell_type, raw_value_str)
# cell_type is one of: "s" (string/shared/inline/str), "n" (numeric), "b", "e"
CellValue = tuple[str, str]


def iter_xlsx_sheet_rows(
    xlsx_zf: zipfile.ZipFile,
    sheet_member: str,
    shared_strings: Sequence[str],
) -> Iterator[dict[int, CellValue]]:
    """Stream rows from one worksheet XML as {col_index: (cell_type, value_str)}."""
    with xlsx_zf.open(sheet_member, "r") as stream:
        for _event, elem in ET.iterparse(stream, events=("end",)):
            if _local_tag(elem.tag) != "row":
                continue

            row_cells: dict[int, CellValue] = {}
            next_col = 0
            for cell in elem:
                if _local_tag(cell.tag) != "c":
                    continue
                ref = cell.attrib.get("r")
                if ref:
                    col_idx = _col_ref_to_index(ref)
                else:
                    col_idx = next_col
                next_col = col_idx + 1

                ctype = cell.attrib.get("t", "n")
                if ctype == "inlineStr":
                    val_str = ""
                    for child in cell:
                        if _local_tag(child.tag) == "is":
                            val_str = _extract_inline_or_si_text(child)
                            break
                    row_cells[col_idx] = ("s", val_str)
                else:
                    v_text: str | None = None
                    for child in cell:
                        if _local_tag(child.tag) == "v":
                            v_text = child.text
                            break
                    if v_text is None:
                        continue
                    if ctype == "s":
                        try:
                            s_idx = int(v_text)
                            row_cells[col_idx] = ("s", shared_strings[s_idx])
                        except (ValueError, IndexError) as exc:
                            raise ValueError(
                                f"Invalid shared string index {v_text!r} in {sheet_member}."
                            ) from exc
                    elif ctype == "str":
                        row_cells[col_idx] = ("s", v_text)
                    elif ctype in ("n", "b", "e"):
                        row_cells[col_idx] = (ctype, v_text)
                    else:
                        row_cells[col_idx] = ("s", v_text)

            elem.clear()
            if row_cells:
                yield row_cells


# ---------------------------------------------------------------------------
# Row Cleaning, Temporal Split & Train-Only Catalog Construction
# ---------------------------------------------------------------------------


def _map_header_columns(
    header_row: dict[int, CellValue],
    sheet_name: str,
) -> tuple[dict[str, int], dict[str, str]]:
    """Map semantic column names to 0-based column indices using fixed aliases."""
    col_map: dict[str, int] = {}
    matched_headers: dict[str, str] = {}
    for col_idx, (_ctype, raw_val) in sorted(header_row.items()):
        normalized = raw_val.strip().lower()
        for semantic_name, aliases in HEADER_ALIASES.items():
            if normalized in aliases and semantic_name not in col_map:
                col_map[semantic_name] = col_idx
                matched_headers[semantic_name] = raw_val.strip()
                break

    missing = [req for req in REQUIRED_COLUMNS if req not in col_map]
    if missing:
        raise ValueError(
            f"Worksheet '{sheet_name}' is missing required header columns: {missing}."
        )
    return col_map, matched_headers


def _normalize_id_cell(cell: CellValue | None) -> str:
    """Normalize Invoice ID or StockCode cell deterministically."""
    if cell is None:
        return ""
    ctype, raw = cell
    if ctype == "n":
        try:
            fval = float(raw)
        except ValueError:
            return raw.strip()
        if math.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return raw.strip()
    if ctype == "e":
        return ""
    return raw.strip()


def _parse_invoice_date(cell: CellValue | None) -> datetime.datetime | None:
    """Parse InvoiceDate from Excel 1900 serial number or timestamp string."""
    if cell is None:
        return None
    ctype, raw = cell
    if ctype == "e":
        return None
    if ctype == "n":
        try:
            serial = float(raw)
        except ValueError:
            return None
        if not math.isfinite(serial) or serial < 0.0 or serial > _MAX_EXCEL_SERIAL:
            return None
        try:
            return _EXCEL_EPOCH + datetime.timedelta(days=serial)
        except OverflowError:
            return None

    s = raw.strip()
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(s)
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
    ):
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _parse_finite_float(cell: CellValue | None) -> float | None:
    if cell is None:
        return None
    ctype, raw = cell
    if ctype == "e":
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _normalize_description(cell: CellValue | None) -> str:
    if cell is None:
        return ""
    ctype, raw = cell
    if ctype == "e":
        return ""
    return " ".join(raw.split())


@dataclass
class PreparedRetailData:
    """Cleaned, split, and cataloged UCI Online Retail II data (in memory only)."""

    catalog_stock_codes: list[str]
    catalog_descriptions: list[str]
    train_invoice_counts: dict[str, int]
    test_eligible_invoices: dict[str, list[str]]
    cleaning_stats: dict[str, Any]


def parse_and_prepare_xlsx_stream(
    xlsx_bytes_io: io.BytesIO,
    *,
    split_boundary: datetime.datetime = E7_SPLIT_BOUNDARY,
    min_train_invoices: int = E7_MIN_TRAIN_INVOICES,
    min_basket_items: int = E7_MIN_BASKET_ITEMS,
    max_basket_items: int = E7_MAX_BASKET_ITEMS,
    progress_cb: Callable[[str], None] | None = None,
) -> PreparedRetailData:
    """Stream-parse an Online Retail II workbook, clean rows, split temporally, and build catalog."""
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
        shared_strings = _load_shared_strings(xlsx_zf)
        sheets = _get_workbook_sheets(xlsx_zf)

        for sheet_name, sheet_member in sheets:
            if progress_cb is not None:
                progress_cb(f"[parse] streaming worksheet '{sheet_name}' ({sheet_member}) ...")
            row_iter = iter_xlsx_sheet_rows(xlsx_zf, sheet_member, shared_strings)
            try:
                header_row = next(row_iter)
            except StopIteration as exc:
                raise ValueError(f"Worksheet '{sheet_name}' is empty (no header row).") from exc

            col_map, matched_headers = _map_header_columns(header_row, sheet_name)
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
                inv_dt = _parse_invoice_date(row.get(idx_date))
                if inv_dt is None:
                    dropped_sequential["invalid_date"] += 1
                    continue

                # 2. Non-cancellation invoice
                inv_id = _normalize_id_cell(row.get(idx_inv))
                if not inv_id or inv_id[0] in ("C", "c"):
                    dropped_sequential["cancellation_invoice"] += 1
                    continue

                # 3. Positive quantity
                qty = _parse_finite_float(row.get(idx_qty))
                if qty is None or qty <= 0.0:
                    dropped_sequential["non_positive_quantity"] += 1
                    continue

                # 4. Positive price
                price = _parse_finite_float(row.get(idx_price))
                if price is None or price <= 0.0:
                    dropped_sequential["non_positive_price"] += 1
                    continue

                # 5. Valid StockCode
                stock_code = _normalize_id_cell(row.get(idx_sc)).upper()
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

                    desc = _normalize_description(row.get(idx_desc))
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

    # Distinct (invoice_id, stock_code) pairs per split
    n_train_distinct_pairs = sum(len(s) for s in train_invoice_items.values())
    n_test_distinct_pairs = sum(len(s) for s in test_invoice_items.values())

    # Cross-boundary invoice guard
    cross_boundary = set(train_invoice_items.keys()) & set(test_invoice_items.keys())

    # Train-only catalog construction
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
        # Modal train description; tie-break by lexicographically smallest string
        modal_desc = min(dc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        catalog_descriptions.append(modal_desc)
        catalog_train_counts[sc] = int(train_invoice_counts_all[sc])

    catalog_set = set(kept_stock_codes)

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
        "test_distinct_invoices": len(test_invoice_items),
        "train_distinct_invoice_item_pairs": n_train_distinct_pairs,
        "test_distinct_invoice_item_pairs": n_test_distinct_pairs,
        "cross_boundary_invoices_excluded": len(cross_boundary),
        "n_catalog": len(kept_stock_codes),
        "n_eligible_test_invoices": len(test_eligible_invoices),
    }

    return PreparedRetailData(
        catalog_stock_codes=kept_stock_codes,
        catalog_descriptions=catalog_descriptions,
        train_invoice_counts=catalog_train_counts,
        test_eligible_invoices=test_eligible_invoices,
        cleaning_stats=cleaning_stats,
    )


# ---------------------------------------------------------------------------
# Held-Out Basket Query Construction (Section 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasketQuery:
    """One held-out retail basket query."""

    invoice_id: str
    target: str
    context: tuple[str, ...]


def select_basket_queries(
    eligible_invoices: dict[str, list[str]],
    *,
    max_queries: int = E7_MAX_QUERIES,
) -> tuple[list[BasketQuery], dict[str, int]]:
    """Deterministically subsample eligible test invoices and split target/context."""
    ordered_ids = sorted(
        eligible_invoices.keys(),
        key=lambda inv_id: (hashlib.sha256(inv_id.encode("utf-8")).hexdigest(), inv_id),
    )
    selected_ids = ordered_ids[:max_queries]

    queries: list[BasketQuery] = []
    ctx_size_dist: Counter[int] = Counter()
    for inv_id in selected_ids:
        items = sorted(eligible_invoices[inv_id])
        n_items = len(items)
        target_hash = hashlib.sha256(f"{inv_id}:target".encode("utf-8")).hexdigest()
        target_idx = int(target_hash, 16) % n_items
        target = items[target_idx]
        context = tuple(item for item in items if item != target)
        queries.append(BasketQuery(invoice_id=inv_id, target=target, context=context))
        ctx_size_dist[len(context)] += 1

    dist_dict = {str(k): int(ctx_size_dist[k]) for k in sorted(ctx_size_dist)}
    return queries, dist_dict


# ---------------------------------------------------------------------------
# Description Embedding (Mirrors E4 ONNX Inference Exactly)
# ---------------------------------------------------------------------------


def compute_catalog_fingerprint(
    stock_codes: Sequence[str],
    descriptions: Sequence[str],
    *,
    model_onnx_sha256: str,
    tokenizer_json_sha256: str,
    max_seq_length: int,
) -> str:
    """Compute a SHA-256 fingerprint of the catalog items and model without storing raw text."""
    digest = hashlib.sha256()
    header = json.dumps(
        {
            "n_items": len(stock_codes),
            "model_onnx_sha256": model_onnx_sha256,
            "tokenizer_json_sha256": tokenizer_json_sha256,
            "max_seq_length": max_seq_length,
        },
        sort_keys=True,
    )
    digest.update(header.encode("utf-8"))
    digest.update(b"\n")
    for sc, desc in zip(stock_codes, descriptions):
        sc_b = sc.encode("utf-8")
        desc_b = desc.encode("utf-8")
        digest.update(f"{len(sc_b)}:".encode("ascii"))
        digest.update(sc_b)
        digest.update(f":{len(desc_b)}:".encode("ascii"))
        digest.update(desc_b)
        digest.update(b"\n")
    return digest.hexdigest()


def _import_optional_deps() -> tuple[Any, Any, Any]:
    """Import numpy, onnxruntime, tokenizers with clear offline/venv error message."""
    missing: list[str] = []
    np_mod = None
    ort_mod = None
    tok_mod = None
    try:
        import numpy as np_mod  # type: ignore[no-redef]
    except ImportError:
        missing.append("numpy")
    try:
        import onnxruntime as ort_mod  # type: ignore[no-redef]
    except ImportError:
        missing.append("onnxruntime")
    try:
        import tokenizers as tok_mod  # type: ignore[no-redef]
    except ImportError:
        missing.append("tokenizers")

    if missing:
        raise RuntimeError(
            f"Missing required optional dependencies for E7: {', '.join(missing)}. "
            "Run with `.venv/bin/python experiments/run_e7.py ...`."
        )
    return np_mod, ort_mod, tok_mod


# Mirrored verbatim from experiments/run_e4.py (_extract_pad_config & _prepare_tokenizer)
# so E7 uses identical tokenizer preparation across tokenizers 0.x and 1.0+ APIs.
def _extract_pad_config(tokenizer: Any) -> tuple[int, int, str]:
    """Extract (pad_id, pad_type_id, pad_token) across tokenizers 0.x (dict) and 1.x (Padding)."""
    pad_cfg = getattr(tokenizer, "padding", None)
    if isinstance(pad_cfg, dict):
        return (
            int(pad_cfg.get("pad_id", 0)),
            int(pad_cfg.get("pad_type_id", 0)),
            str(pad_cfg.get("pad_token", "[PAD]")),
        )
    if pad_cfg is not None:
        return (
            int(getattr(pad_cfg, "pad_id", 0)),
            int(getattr(pad_cfg, "pad_type_id", 0)),
            str(getattr(pad_cfg, "pad_token", "[PAD]")),
        )

    resolved_pad: int | None = None
    if hasattr(tokenizer, "token_to_id"):
        resolved_pad = tokenizer.token_to_id("[PAD]")
    elif hasattr(tokenizer, "compile"):
        resolved_pad = tokenizer.compile().token_to_id("[PAD]")
    pad_id = int(resolved_pad) if resolved_pad is not None else 0
    return pad_id, 0, "[PAD]"


def _prepare_tokenizer(
    tokenizers_mod: Any,
    tokenizer_json_path: Path | str,
    *,
    max_seq_length: int,
) -> Any:
    """Load and configure tokenizer for both tokenizers 1.0+ (compile) and 0.x (enable_*) APIs."""
    tokenizer = tokenizers_mod.Tokenizer.from_file(str(tokenizer_json_path))
    pad_id, pad_type_id, pad_token = _extract_pad_config(tokenizer)

    if (
        hasattr(tokenizer, "compile")
        and hasattr(tokenizers_mod, "Truncation")
        and hasattr(tokenizers_mod, "Padding")
    ):
        tokenizer.truncation = tokenizers_mod.Truncation(
            max_length=max_seq_length,
            strategy="longest_first",
            direction="right",
        )
        tokenizer.padding = tokenizers_mod.Padding(
            direction="right",
            pad_id=pad_id,
            pad_type_id=pad_type_id,
            pad_token=pad_token,
            length=None,
            pad_to_multiple_of=None,
        )
        return tokenizer.compile()

    if hasattr(tokenizer, "enable_truncation") and hasattr(tokenizer, "enable_padding"):
        tokenizer.enable_truncation(max_length=max_seq_length)
        tokenizer.enable_padding(
            direction="right",
            pad_id=pad_id,
            pad_type_id=pad_type_id,
            pad_token=pad_token,
        )
        return tokenizer

    version = getattr(tokenizers_mod, "__version__", "unknown")
    raise RuntimeError(
        f"Unsupported tokenizers API (version={version}): expected either "
        "1.0+ (Tokenizer.compile/Truncation/Padding) or 0.x (enable_truncation/enable_padding)."
    )


def embed_or_load_catalog(
    *,
    stock_codes: Sequence[str],
    descriptions: Sequence[str],
    model_cache_dir: Path,
    embed_cache_dir: Path,
    model_onnx_sha256: str,
    tokenizer_json_sha256: str,
    batch_size: int = 64,
    max_seq_length: int = E7_MODEL_MAX_SEQ_LENGTH,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Dataset, dict[str, Any], float]:
    """Load cached catalog embeddings if fingerprint matches, otherwise compute via E4 ONNX model."""
    t0 = time.perf_counter()
    n_items = len(stock_codes)
    fingerprint = compute_catalog_fingerprint(
        stock_codes,
        descriptions,
        model_onnx_sha256=model_onnx_sha256,
        tokenizer_json_sha256=tokenizer_json_sha256,
        max_seq_length=max_seq_length,
    )

    npy_path = embed_cache_dir / "e7_catalog_minilm_l6_v2.npy"
    meta_path = embed_cache_dir / "e7_catalog_minilm_l6_v2.meta.json"

    reused_cache = False
    if npy_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            npy_sha, npy_bytes = sha256_file(npy_path)
            if (
                meta.get("catalog_fingerprint_sha256") == fingerprint
                and meta.get("n_catalog") == n_items
                and meta.get("embedding_dim") == E7_MODEL_EMBEDDING_DIM
                and meta.get("npy_sha256") == npy_sha
                and meta.get("npy_bytes") == npy_bytes
            ):
                reused_cache = True
                if progress_cb is not None:
                    progress_cb(f"[embed] reusing cached catalog embeddings ({npy_path})")
        except (OSError, json.JSONDecodeError, ValueError):
            reused_cache = False

    if not reused_cache:
        np, ort, tokenizers_mod = _import_optional_deps()
        model_onnx_path = model_cache_dir / "model.onnx"
        tokenizer_json_path = model_cache_dir / "tokenizer.json"

        tokenizer = _prepare_tokenizer(
            tokenizers_mod,
            tokenizer_json_path,
            max_seq_length=max_seq_length,
        )
        session = ort.InferenceSession(
            str(model_onnx_path),
            providers=["CPUExecutionProvider"],
        )
        input_names = [inp.name for inp in session.get_inputs()]
        output_names = [out.name for out in session.get_outputs()]

        batches: list[Any] = []
        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            encodings = tokenizer.encode_batch(
                list(descriptions[start:end]), add_special_tokens=True
            )
            input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.asarray(
                [enc.attention_mask for enc in encodings], dtype=np.int64
            )
            ort_inputs: dict[str, Any] = {}
            if "input_ids" in input_names:
                ort_inputs["input_ids"] = input_ids
            if "attention_mask" in input_names:
                ort_inputs["attention_mask"] = attention_mask
            if "token_type_ids" in input_names:
                ort_inputs["token_type_ids"] = np.asarray(
                    [enc.type_ids for enc in encodings], dtype=np.int64
                )

            outputs = session.run(None, ort_inputs)
            token_embeddings = None
            for preferred_name in ("last_hidden_state", "token_embeddings"):
                if preferred_name in output_names:
                    candidate = outputs[output_names.index(preferred_name)]
                    if hasattr(candidate, "ndim") and candidate.ndim == 3:
                        token_embeddings = candidate
                        break
            if token_embeddings is None:
                for out in outputs:
                    if hasattr(out, "ndim") and out.ndim == 3:
                        token_embeddings = out
                        break
            if token_embeddings is None:
                raise RuntimeError("ONNX session did not return a 3-D token embedding tensor.")

            mask = attention_mask[:, :, None].astype(np.float32)
            summed = (token_embeddings.astype(np.float32) * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts

            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
            batches.append(normalized.astype(np.float32, copy=False))

            if progress_cb is not None and (
                end == n_items or (start // batch_size) % 10 == 0
            ):
                progress_cb(f"[embed] {end}/{n_items} catalog descriptions encoded")

        embeddings = np.ascontiguousarray(np.vstack(batches), dtype=np.float32)
        if embeddings.shape != (n_items, E7_MODEL_EMBEDDING_DIM):
            raise RuntimeError(
                f"Unexpected embeddings shape {embeddings.shape}; "
                f"expected {(n_items, E7_MODEL_EMBEDDING_DIM)}."
            )
        if not bool(np.isfinite(embeddings).all()):
            raise RuntimeError("Computed embeddings contain non-finite values.")

        embed_cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = npy_path.with_name(npy_path.name + ".tmp")
        with tmp_npy.open("wb") as f:
            np.save(f, embeddings)
        tmp_npy.replace(npy_path)
        npy_sha, npy_bytes = sha256_file(npy_path)

        sidecar = {
            "schema_version": 1,
            "experiment": "E7",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "catalog_fingerprint_sha256": fingerprint,
            "n_catalog": n_items,
            "embedding_dim": E7_MODEL_EMBEDDING_DIM,
            "dtype": str(embeddings.dtype),
            "npy_filename": npy_path.name,
            "npy_bytes": npy_bytes,
            "npy_sha256": npy_sha,
            "model_repo": E7_MODEL_REPO,
            "model_revision": E7_MODEL_REVISION,
            "model_onnx_sha256": model_onnx_sha256,
            "tokenizer_json_sha256": tokenizer_json_sha256,
            "max_seq_length": max_seq_length,
            "pooling": "mean_tokens",
            "l2_normalized": True,
        }
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
        tmp_meta.replace(meta_path)
    else:
        npy_sha, npy_bytes = sha256_file(npy_path)

    # Load offline via stdlib sid_doctor.data.load_embeddings and validate
    raw_ds = load_embeddings(npy_path)
    vec_checks = validate_dense_embeddings(
        raw_ds,
        expected_n_items=n_items,
        expected_dim=E7_MODEL_EMBEDDING_DIM,
        norm_tolerance=E7_NORM_TOLERANCE,
    )
    dataset = Dataset(
        item_ids=list(stock_codes),
        vectors=raw_ds.vectors,
        source="online_retail_ii:catalog_modal_descriptions:all-MiniLM-L6-v2",
        has_explicit_ids=True,
    )

    embed_runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    embed_info = {
        "reused_cache": reused_cache,
        "catalog_fingerprint_sha256": fingerprint,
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
    return dataset, embed_info, embed_runtime_ms


# ---------------------------------------------------------------------------
# Query Vectors, Baselines, Scorer & Per-Query Context-Excluded CCE
# ---------------------------------------------------------------------------


def build_query_vectors(
    queries: Sequence[BasketQuery],
    item_to_idx: dict[str, int],
    catalog_matrix: Any,
) -> Any:
    """Compute mean of context catalog embeddings and L2-normalize (float64)."""
    import numpy as np

    dim = catalog_matrix.shape[1]
    q_mat = np.zeros((len(queries), dim), dtype=np.float64)
    for i, q in enumerate(queries):
        ctx_indices = [item_to_idx[sc] for sc in q.context]
        mean_vec = catalog_matrix[ctx_indices].mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0.0:
            q_mat[i] = mean_vec / norm
    return q_mat


def evaluate_item_predictions(
    targets: Sequence[str],
    predicted_items_per_query: Sequence[Sequence[str]],
    *,
    ks: Sequence[int] = E7_KS,
) -> dict[str, dict[str, float]]:
    """Evaluate single-target item predictions with standard item_hit@k and item_ndcg@k."""
    n = len(targets)
    if n == 0:
        raise ValueError("Cannot evaluate zero queries.")
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        hit_sum = 0.0
        ndcg_sum = 0.0
        for target, preds in zip(targets, predicted_items_per_query):
            top_k = preds[:k]
            for rank_1based, item_id in enumerate(top_k, start=1):
                if item_id == target:
                    hit_sum += 1.0
                    ndcg_sum += 1.0 / math.log2(rank_1based + 1)
                    break
        out[str(k)] = {
            "item_hit": hit_sum / n,
            "item_ndcg": ndcg_sum / n,
        }
    return out


def run_exact_cosine_baseline(
    queries: Sequence[BasketQuery],
    catalog_stock_codes: Sequence[str],
    item_to_idx: dict[str, int],
    catalog_matrix: Any,
    query_matrix: Any,
    *,
    num_results: int = E7_NUM_RESULTS,
    ks: Sequence[int] = E7_KS,
) -> tuple[dict[str, dict[str, float]], float]:
    """Exact float64 cosine similarity dot(q, e_i) excluding context; ties by ascending StockCode."""
    import numpy as np

    t0 = time.perf_counter()
    # catalog_stock_codes is sorted ascending lexicographically, so stable argsort on -sims
    # breaks exact ties by ascending catalog index == ascending StockCode.
    all_sims = query_matrix @ catalog_matrix.T  # (N_queries, N_catalog), float64
    preds_per_query: list[list[str]] = []
    targets: list[str] = []

    for i, q in enumerate(queries):
        sims = all_sims[i].copy()
        for sc in q.context:
            sims[item_to_idx[sc]] = -np.inf
        order = np.argsort(-sims, kind="stable")[:num_results]
        preds_per_query.append([catalog_stock_codes[int(idx)] for idx in order])
        targets.append(q.target)

    metrics = evaluate_item_predictions(targets, preds_per_query, ks=ks)
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return metrics, runtime_ms


def run_train_popularity_baseline(
    queries: Sequence[BasketQuery],
    catalog_stock_codes: Sequence[str],
    train_invoice_counts: dict[str, int],
    *,
    num_results: int = E7_NUM_RESULTS,
    ks: Sequence[int] = E7_KS,
) -> tuple[dict[str, dict[str, float]], float]:
    """Global train_invoice_count descending (ties ascending StockCode), filtering context."""
    t0 = time.perf_counter()
    global_ranking = sorted(
        catalog_stock_codes,
        key=lambda sc: (-train_invoice_counts[sc], sc),
    )

    preds_per_query: list[list[str]] = []
    targets: list[str] = []
    for q in queries:
        ctx_set = set(q.context)
        top_items: list[str] = []
        for sc in global_ranking:
            if sc not in ctx_set:
                top_items.append(sc)
                if len(top_items) == num_results:
                    break
        preds_per_query.append(top_items)
        targets.append(q.target)

    metrics = evaluate_item_predictions(targets, preds_per_query, ks=ks)
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return metrics, runtime_ms


def make_numpy_residual_centroid_score_fn(
    query_vec: Any,
    codebook_arrays: Sequence[Any],
) -> Callable[[tuple[int, ...]], dict[int, float]]:
    """Telescoping residual-centroid step scorer using numpy float64.

    At level l with prefix (c_0, ..., c_{l-1}):
      r_l = q - sum_{j=0}^{l-1} C_j[c_j]
      score_fn(prefix)[c] = ||r_l||_2^2 - ||r_l - C_l[c]||_2^2
    """
    import numpy as np

    q = np.asarray(query_vec, dtype=np.float64)
    q_norm_sq = float(np.dot(q, q))
    k_size = int(codebook_arrays[0].shape[0])

    def _score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
        lvl = len(prefix)
        if lvl == 0:
            r_l = q
            r_norm_sq = q_norm_sq
        else:
            r_l = q.copy()
            for j, tok in enumerate(prefix):
                r_l -= codebook_arrays[j][tok]
            r_norm_sq = float(np.dot(r_l, r_l))

        diffs = codebook_arrays[lvl] - r_l
        sq_dists = np.einsum("ij,ij->i", diffs, diffs)
        scores = r_norm_sq - sq_dists
        return {c: float(scores[c]) for c in range(k_size)}

    return _score_fn


def evaluate_context_excluded_cce(
    *,
    item_to_sid: dict[str, tuple[int, ...]],
    global_group_sizes: Counter[tuple[int, ...]],
    queries: Sequence[BasketQuery],
    predictions_per_query: Sequence[Sequence[tuple[int, ...]]],
    ks: Sequence[int] = E7_KS,
) -> dict[str, Any]:
    """Exact per-query context-excluded CCE equivalent to sid_doctor.evaluate.evaluate_predictions.

    For each query q_i, effective collision-group sizes are:
      g_excl(sid) = global_group_sizes[sid] - count(c in context(q_i) with sid(c) == sid).
    A predicted SID with g_excl(sid) == 0 counts as invalid (occupies a SID rank, expands to 0 items).
    """
    n_queries = len(queries)
    if n_queries == 0:
        raise ValueError("Cannot evaluate zero queries.")
    if len(predictions_per_query) != n_queries:
        raise ValueError("predictions_per_query length must match queries length.")

    validated_ks = sorted(ks)
    sum_sid_hit = {k: 0.0 for k in validated_ks}
    sum_sid_ndcg = {k: 0.0 for k in validated_ks}
    sum_item_hit = {k: 0.0 for k in validated_ks}
    sum_item_ndcg = {k: 0.0 for k in validated_ks}
    total_preds = {k: 0 for k in validated_ks}
    total_invalid = {k: 0 for k in validated_ks}
    total_dups = {k: 0 for k in validated_ks}
    colliding_target_queries = 0

    for q, preds in zip(queries, predictions_per_query):
        target_sid = item_to_sid[q.target]
        ctx_sid_counts = Counter(item_to_sid[c] for c in q.context)
        target_g = global_group_sizes[target_sid] - ctx_sid_counts.get(target_sid, 0)
        if target_g < 1:
            raise ValueError(
                f"Target item has effective group size {target_g} < 1 (target in context?)."
            )
        if target_g > 1:
            colliding_target_queries += 1

        for k in validated_ks:
            top_k = preds[:k]
            n_p = len(top_k)
            n_inv = 0
            n_dup = 0
            seen: set[tuple[int, ...]] = set()
            target_rank: int | None = None
            preceding_items = 0

            for rank_1based, sid in enumerate(top_k, start=1):
                g_sid = global_group_sizes.get(sid, 0) - ctx_sid_counts.get(sid, 0)
                if g_sid <= 0:
                    g_sid = 0
                    n_inv += 1
                if sid in seen:
                    n_dup += 1
                    continue
                seen.add(sid)
                if target_rank is None:
                    if sid == target_sid:
                        target_rank = rank_1based
                    else:
                        preceding_items += g_sid

            total_preds[k] += n_p
            total_invalid[k] += n_inv
            total_dups[k] += n_dup

            if target_rank is not None:
                sum_sid_hit[k] += 1.0
                sum_sid_ndcg[k] += 1.0 / math.log2(target_rank + 1)
                p = 1 + preceding_items
                m = min(target_g, max(0, k - p + 1))
                if m > 0:
                    sum_item_hit[k] += m / target_g
                    sum_item_ndcg[k] += (
                        sum(1.0 / math.log2(p + e) for e in range(1, m + 1)) / target_g
                    )

    per_k: dict[str, dict[str, Any]] = {}
    for k in validated_ks:
        mean_sid_hit = sum_sid_hit[k] / n_queries
        mean_sid_ndcg = sum_sid_ndcg[k] / n_queries
        mean_item_hit = sum_item_hit[k] / n_queries
        mean_item_ndcg = sum_item_ndcg[k] / n_queries
        tp = total_preds[k]
        ti = total_invalid[k]
        td = total_dups[k]
        per_k[str(k)] = {
            "sid_hit": mean_sid_hit,
            "sid_ndcg": mean_sid_ndcg,
            "item_hit": mean_item_hit,
            "item_ndcg": mean_item_ndcg,
            "hit_inflation_ratio": (
                mean_sid_hit / mean_item_hit if mean_item_hit > 0.0 else None
            ),
            "ndcg_inflation_ratio": (
                mean_sid_ndcg / mean_item_ndcg if mean_item_ndcg > 0.0 else None
            ),
            "total_predictions": tp,
            "invalid_predictions": ti,
            "invalid_prediction_rate": (ti / tp if tp > 0 else 0.0),
            "duplicate_predictions": td,
            "duplicate_prediction_rate": (td / tp if tp > 0 else 0.0),
        }

    return {
        "n_queries": n_queries,
        "colliding_target_queries": colliding_target_queries,
        "colliding_target_query_rate": colliding_target_queries / n_queries,
        "per_k": per_k,
    }


def _aggregate_seed_runs(
    runs: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int] = E7_KS,
) -> dict[str, Any]:
    """Compute mean/std/min/max/range across seeds for catalog diagnostics and per-K metrics."""
    diag_keys = (
        "unique_catalog_sids",
        "pre_suffix_collision_rate",
        "max_collision_group_size",
        "mean_collision_group_size",
        "colliding_target_query_rate",
    )
    diagnostics_summary = {
        key: summarize_values([float(r["diagnostics"][key]) for r in runs])
        for key in diag_keys
    }

    per_k_summary: dict[str, Any] = {}
    for k in ks:
        k_key = str(k)
        always_keys = (
            "sid_hit",
            "sid_ndcg",
            "item_hit",
            "item_ndcg",
            "invalid_prediction_rate",
            "duplicate_prediction_rate",
        )
        block: dict[str, Any] = {
            m: summarize_values([float(r["per_k"][k_key][m]) for r in runs])
            for m in always_keys
        }
        for opt_m in ("hit_inflation_ratio", "ndcg_inflation_ratio"):
            vals = [r["per_k"][k_key][opt_m] for r in runs]
            if all(v is not None for v in vals):
                block[opt_m] = summarize_values([float(v) for v in vals])
            else:
                block[opt_m] = None
        per_k_summary[k_key] = block

    return {
        "n_seeds": len(runs),
        "diagnostics": diagnostics_summary,
        "per_k": per_k_summary,
    }


def evaluate_e7_hypothesis(
    *,
    h_rk24: float,
    h_pop: float,
    h_exact: float,
    min_exact_retention: float = E7_MIN_EXACT_RETENTION,
) -> dict[str, Any]:
    """Evaluate the preregistered E7 primary hypothesis and falsification/degeneracy rules."""
    degenerate_exact = h_exact == 0.0
    beats_popularity = h_rk24 > h_pop
    retention_ratio = (h_rk24 / h_exact) if h_exact > 0.0 else None
    retains_half_exact = (not degenerate_exact) and (
        h_rk24 >= min_exact_retention * h_exact
    )

    if degenerate_exact:
        verdict = "FALSIFIED"
        verdict_detail = "FALSIFIED (degenerate)"
    elif beats_popularity and retains_half_exact:
        verdict = "SUPPORTED"
        verdict_detail = "SUPPORTED"
    else:
        verdict = "FALSIFIED"
        verdict_detail = "FALSIFIED"

    return {
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "degenerate_exact_baseline": degenerate_exact,
        "H_rk24": h_rk24,
        "H_pop": h_pop,
        "H_exact": h_exact,
        "beats_popularity": beats_popularity,
        "min_exact_retention_threshold": min_exact_retention,
        "retention_ratio_vs_exact": retention_ratio,
        "retains_half_exact": retains_half_exact,
    }


# ---------------------------------------------------------------------------
# End-to-End Experiment Runner
# ---------------------------------------------------------------------------


def run_e7_core(
    *,
    catalog_dataset: Dataset,
    train_invoice_counts: dict[str, int],
    queries: Sequence[BasketQuery],
    levels: int = E7_LEVELS,
    codebook_sizes: Sequence[int] = E7_CODEBOOK_SIZES,
    seeds: Sequence[int] = E7_SEEDS,
    max_iter: int = E7_MAX_ITER,
    beam_width: int = E7_BEAM_WIDTH,
    num_results: int = E7_NUM_RESULTS,
    ks: Sequence[int] = E7_KS,
    primary_k: int = E7_PRIMARY_K,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run all three E7 methods (exact_cosine, train_popularity, rkmeans_constrained) and evaluate."""
    import numpy as np

    stock_codes = catalog_dataset.item_ids
    item_to_idx = {sc: idx for idx, sc in enumerate(stock_codes)}
    catalog_matrix = np.asarray(catalog_dataset.vectors, dtype=np.float64)
    query_matrix = build_query_vectors(queries, item_to_idx, catalog_matrix)

    if progress_cb is not None:
        progress_cb(
            f"[baselines] running exact_cosine and train_popularity on {len(queries)} queries ..."
        )
    exact_metrics, exact_ms = run_exact_cosine_baseline(
        queries,
        stock_codes,
        item_to_idx,
        catalog_matrix,
        query_matrix,
        num_results=num_results,
        ks=ks,
    )
    pop_metrics, pop_ms = run_train_popularity_baseline(
        queries,
        stock_codes,
        train_invoice_counts,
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
                progress_cb(f"[rkmeans] fitting K={k_cb}, L={levels}, seed={seed} ...")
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
                score_fn = make_numpy_residual_centroid_score_fn(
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
            cce_res = evaluate_context_excluded_cce(
                item_to_sid=item_to_sid,
                global_group_sizes=global_group_sizes,
                queries=queries,
                predictions_per_query=preds_per_query,
                ks=ks,
            )
            ev_ms = round((time.perf_counter() - t_ev) * 1000.0, 2)
            total_eval_ms += ev_ms

            # Abort Rule 3: Decoder bug abort
            for cutoff_k in ks:
                dup_rate = cce_res["per_k"][str(cutoff_k)]["duplicate_prediction_rate"]
                if dup_rate > 0.0:
                    raise RuntimeError(
                        f"Decoder bug abort (Rule 3): constrained_beam_search produced "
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
        rkmeans_aggregates[k_key] = _aggregate_seed_runs(runs_for_k, ks=ks)

    primary_k_key = str(primary_k)
    h_pop = float(pop_metrics[primary_k_key]["item_hit"])
    h_exact = float(exact_metrics[primary_k_key]["item_hit"])
    target_cb_key = str(max(codebook_sizes))
    h_rk24 = float(
        rkmeans_aggregates[target_cb_key]["per_k"][primary_k_key]["item_hit"]["mean"]
    )
    hypothesis = evaluate_e7_hypothesis(h_rk24=h_rk24, h_pop=h_pop, h_exact=h_exact)

    return {
        "methods": {
            "exact_cosine": {
                "per_k": exact_metrics,
                "runtime_ms": exact_ms,
            },
            "train_popularity": {
                "per_k": pop_metrics,
                "runtime_ms": pop_ms,
            },
            "rkmeans_constrained": {
                "per_k_codebook_runs": rkmeans_runs,
                "aggregates": rkmeans_aggregates,
            },
        },
        "hypothesis": hypothesis,
        "stage_runtimes_ms": {
            "baselines": round(exact_ms + pop_ms, 2),
            "tokenize": round(total_tokenize_ms, 2),
            "decode": round(total_decode_ms, 2),
            "evaluate": round(total_eval_ms, 2),
        },
    }


def run_e7_experiment(
    *,
    zip_path: Path = DEFAULT_ZIP_PATH,
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR,
    embed_cache_dir: Path = DEFAULT_EMBED_CACHE_DIR,
    batch_size: int = 64,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute full preregistered experiment E7 end-to-end."""
    t_total = time.perf_counter()

    # Abort Rule 1: Source & model integrity verification before modeling
    if progress_cb is not None:
        progress_cb("[verify] verifying dataset zip, xlsx size, and pinned ONNX artifacts ...")
    hashes = verify_source_integrity(
        zip_path=zip_path,
        model_cache_dir=model_cache_dir,
    )

    # Parse & clean xlsx
    t_parse = time.perf_counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        xlsx_member = hashes["online_retail_ii_xlsx"]["member_name"]
        xlsx_bytes = zf.read(xlsx_member)
    if len(xlsx_bytes) != E7_XLSX_EXPECTED_BYTES:
        raise ValueError(
            f"Pre-run integrity abort (Rule 1): decompressed {E7_XLSX_FILENAME} size "
            f"{len(xlsx_bytes)} != expected {E7_XLSX_EXPECTED_BYTES}."
        )
    xlsx_sha256 = hashlib.sha256(xlsx_bytes).hexdigest()
    hashes["online_retail_ii_xlsx"]["sha256"] = xlsx_sha256

    prepared = parse_and_prepare_xlsx_stream(
        io.BytesIO(xlsx_bytes),
        split_boundary=E7_SPLIT_BOUNDARY,
        min_train_invoices=E7_MIN_TRAIN_INVOICES,
        min_basket_items=E7_MIN_BASKET_ITEMS,
        max_basket_items=E7_MAX_BASKET_ITEMS,
        progress_cb=progress_cb,
    )
    del xlsx_bytes
    parse_clean_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)

    n_catalog = len(prepared.catalog_stock_codes)
    n_eligible = len(prepared.test_eligible_invoices)

    base_config = {
        "split_boundary": E7_SPLIT_BOUNDARY.isoformat(sep=" "),
        "min_train_invoices": E7_MIN_TRAIN_INVOICES,
        "min_catalog_items": E7_MIN_CATALOG_ITEMS,
        "min_eligible_queries": E7_MIN_ELIGIBLE_QUERIES,
        "max_queries": E7_MAX_QUERIES,
        "min_basket_items": E7_MIN_BASKET_ITEMS,
        "max_basket_items": E7_MAX_BASKET_ITEMS,
        "levels": E7_LEVELS,
        "codebook_sizes": list(E7_CODEBOOK_SIZES),
        "seeds": list(E7_SEEDS),
        "max_iter": E7_MAX_ITER,
        "balanced": False,
        "beam_width": E7_BEAM_WIDTH,
        "num_results": E7_NUM_RESULTS,
        "ks": list(E7_KS),
        "primary_k": E7_PRIMARY_K,
        "min_exact_retention": E7_MIN_EXACT_RETENTION,
        "embedding_model": E7_MODEL_REPO,
        "embedding_model_revision": E7_MODEL_REVISION,
        "embedding_dim": E7_MODEL_EMBEDDING_DIM,
        "max_seq_length": E7_MODEL_MAX_SEQ_LENGTH,
        "norm_tolerance": E7_NORM_TOLERANCE,
    }

    provenance = {
        "dataset_name": E7_DATASET_NAME,
        "citation": E7_DATASET_CITATION,
        "license": E7_DATASET_LICENSE,
        "download_url": E7_DATASET_URL,
        "model_repo": E7_MODEL_REPO,
        "model_license": E7_MODEL_LICENSE,
        "model_revision": E7_MODEL_REVISION,
    }

    # Abort Rule 2: Infeasibility abort
    if n_catalog < E7_MIN_CATALOG_ITEMS or n_eligible < E7_MIN_ELIGIBLE_QUERIES:
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        reasons: list[str] = []
        if n_catalog < E7_MIN_CATALOG_ITEMS:
            reasons.append(f"N_catalog={n_catalog} < {E7_MIN_CATALOG_ITEMS}")
        if n_eligible < E7_MIN_ELIGIBLE_QUERIES:
            reasons.append(
                f"n_eligible_test_invoices={n_eligible} < {E7_MIN_ELIGIBLE_QUERIES}"
            )
        return {
            "schema_version": 1,
            "experiment": "E7",
            "status": "INFEASIBLE",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "infeasibility_reasons": reasons,
            "provenance": provenance,
            "hashes": hashes,
            "config": base_config,
            "cleaning_and_split": prepared.cleaning_stats,
            "runtimes_ms": {
                "parse_and_clean": parse_clean_ms,
                "total": total_ms,
            },
            "limitations": E7_LIMITATIONS,
        }

    queries, ctx_size_dist = select_basket_queries(
        prepared.test_eligible_invoices,
        max_queries=E7_MAX_QUERIES,
    )

    # Embed or load cached catalog descriptions
    catalog_dataset, embed_info, embed_ms = embed_or_load_catalog(
        stock_codes=prepared.catalog_stock_codes,
        descriptions=prepared.catalog_descriptions,
        model_cache_dir=model_cache_dir,
        embed_cache_dir=embed_cache_dir,
        model_onnx_sha256=hashes["model_onnx"]["sha256"],
        tokenizer_json_sha256=hashes["tokenizer_json"]["sha256"],
        batch_size=batch_size,
        max_seq_length=E7_MODEL_MAX_SEQ_LENGTH,
        progress_cb=progress_cb,
    )
    hashes["catalog_embeddings_npy"] = {
        "filename": embed_info["npy_filename"],
        "observed_bytes": embed_info["npy_bytes"],
        "sha256": embed_info["npy_sha256"],
        "shape": embed_info["shape"],
        "dtype": embed_info["dtype"],
        "max_abs_norm_error": embed_info["max_abs_norm_error"],
        "catalog_fingerprint_sha256": embed_info["catalog_fingerprint_sha256"],
        "reused_cache": embed_info["reused_cache"],
    }

    core = run_e7_core(
        catalog_dataset=catalog_dataset,
        train_invoice_counts=prepared.train_invoice_counts,
        queries=queries,
        levels=E7_LEVELS,
        codebook_sizes=E7_CODEBOOK_SIZES,
        seeds=E7_SEEDS,
        max_iter=E7_MAX_ITER,
        beam_width=E7_BEAM_WIDTH,
        num_results=E7_NUM_RESULTS,
        ks=E7_KS,
        primary_k=E7_PRIMARY_K,
        progress_cb=progress_cb,
    )

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    cleaning_and_split = {
        **prepared.cleaning_stats,
        "n_queries_selected": len(queries),
        "context_size_distribution": ctx_size_dist,
    }

    return {
        "schema_version": 1,
        "experiment": "E7",
        "status": "completed",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provenance": provenance,
        "hashes": hashes,
        "config": base_config,
        "cleaning_and_split": cleaning_and_split,
        "embedding_validation": {
            "all_finite": embed_info["all_finite"],
            "l2_normalized": embed_info["l2_normalized"],
            "max_abs_norm_error": embed_info["max_abs_norm_error"],
            "min_l2_norm": embed_info["min_l2_norm"],
            "max_l2_norm": embed_info["max_l2_norm"],
        },
        "methods": core["methods"],
        "hypothesis": core["hypothesis"],
        "runtimes_ms": {
            "parse_and_clean": parse_clean_ms,
            "embed": embed_ms,
            **core["stage_runtimes_ms"],
            "total": total_ms,
        },
        "limitations": E7_LIMITATIONS,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e7.py",
        description=(
            "Run preregistered experiment E7 (UCI Online Retail II basket "
            "description-embedding retrieval under RK-Means SID quantization)."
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
        help=f"Path to cached E4 MiniLM ONNX model/tokenizer (default: {DEFAULT_MODEL_CACHE_DIR}).",
    )
    parser.add_argument(
        "--embed-cache-dir",
        type=str,
        default=str(DEFAULT_EMBED_CACHE_DIR),
        help=f"Directory for cached catalog .npy + metadata (default: {DEFAULT_EMBED_CACHE_DIR}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="ONNX inference batch size (default: 64).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Offline mode (E7 never makes network calls; flag accepted for CLI consistency).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write raw JSON results (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress lines.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    if result["status"] == "INFEASIBLE":
        print(
            f"E7 INFEASIBLE | reasons={result['infeasibility_reasons']} | "
            f"runtime={result['runtimes_ms']['total'] / 1000.0:.1f} s"
        )
        return

    cs = result["cleaning_and_split"]
    hyp = result["hypothesis"]
    methods = result["methods"]
    rt = result["runtimes_ms"]
    k12 = methods["rkmeans_constrained"]["aggregates"]["12"]["per_k"]["10"]
    k24 = methods["rkmeans_constrained"]["aggregates"]["24"]["per_k"]["10"]

    print(
        f"E7 complete | N_catalog={cs['n_catalog']} | N_queries={cs['n_queries_selected']} | "
        f"verdict={hyp['verdict_detail']} | runtime={rt['total'] / 1000.0:.1f} s"
    )
    print(
        f"  exact_cosine     item_hit@10={hyp['H_exact']:.4f} | "
        f"item_ndcg@10={methods['exact_cosine']['per_k']['10']['item_ndcg']:.4f}"
    )
    print(
        f"  train_popularity item_hit@10={hyp['H_pop']:.4f} | "
        f"item_ndcg@10={methods['train_popularity']['per_k']['10']['item_ndcg']:.4f}"
    )
    print(
        f"  rkmeans K=12     item_hit@10={k12['item_hit']['mean']:.4f} "
        f"(sid_hit@10={k12['sid_hit']['mean']:.4f}, inv@10={k12['invalid_prediction_rate']['mean']:.4f})"
    )
    print(
        f"  rkmeans K=24     item_hit@10={k24['item_hit']['mean']:.4f} "
        f"(sid_hit@10={k24['sid_hit']['mean']:.4f}, inv@10={k24['invalid_prediction_rate']['mean']:.4f})"
    )
    ret_str = (
        f"{hyp['retention_ratio_vs_exact']:.4f}"
        if hyp["retention_ratio_vs_exact"] is not None
        else "null"
    )
    print(
        f"  Hypothesis: H_rk24 > H_pop ({hyp['beats_popularity']}), "
        f"H_rk24/H_exact={ret_str} >= 0.50 ({hyp['retains_half_exact']})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    progress_cb = None if args.quiet else (lambda msg: print(msg, flush=True))

    try:
        result = run_e7_experiment(
            zip_path=Path(args.zip_path),
            model_cache_dir=Path(args.model_cache_dir),
            embed_cache_dir=Path(args.embed_cache_dir),
            batch_size=args.batch_size,
            progress_cb=progress_cb,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _print_summary(result)
        print(f"Saved raw results JSON to: {out_path}")
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
