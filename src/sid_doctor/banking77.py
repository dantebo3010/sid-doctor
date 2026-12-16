"""BANKING77 public dataset loader reusing deterministic hashed TF-IDF embeddings.

Stdlib-only, CPU-only, reproducible fetch with local cache and --offline/--input
support. Never bundles or redistributes dataset text.
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .clinc150 import hashed_tfidf_embeddings
from .data import MAX_ITEMS, Dataset

BANKING77_PAPER = (
    'BANKING77, Casanueva et al. (2020), "Efficient Intent Detection with Dual '
    'Sentence Encoders", arXiv:2003.04807'
)
BANKING77_AUTHORS_REPO = "https://github.com/PolyAI-LDN/task-specific-datasets"
BANKING77_LICENSE = "Creative Commons Attribution 4.0 International (CC-BY-4.0)"
BANKING77_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
BANKING77_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)
BANKING77_MASTER_REV = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BANKING77_BLOB_SHA = "799687a8367359432985b8b13d85a2baf73f92dd"
BANKING77_EXPECTED_BYTES = 239961
DEFAULT_CACHE_DIR = Path(".cache") / "banking77"
DEFAULT_CACHE_FILENAME = "test.csv"

_TEXT_COL_CANDIDATES = ("text", "utterance", "query", "sentence", "message")
_LABEL_COL_CANDIDATES = ("category", "label", "intent", "class")


@dataclass(frozen=True)
class Banking77Provenance:
    """Exact provenance and configuration recorded at runtime for a BANKING77 run."""

    dataset_name: str
    authors_repo: str
    license_name: str
    license_url: str
    download_url: str
    master_revision: str
    github_blob_sha: str
    expected_bytes: int
    observed_bytes: int
    size_matches_expected: bool
    sha256: str
    split: str
    csv_header: list[str]
    text_column: str
    label_column: str
    deduplicated: bool
    n_items: int
    n_labels: int
    embedding_method: str
    embedding_dim: int
    ngrams: str
    tokenizer_supervision: str
    input_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Banking77Catalog:
    """Loaded BANKING77 embeddings paired with runtime-verified provenance."""

    dataset: Dataset
    provenance: Banking77Provenance


def fetch_banking77_bytes(
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    input_path: str | Path | None = None,
    offline: bool = False,
    url: str = BANKING77_URL,
    timeout: int = 30,
    expected_bytes: int = BANKING77_EXPECTED_BYTES,
) -> tuple[bytes, str, str, int, bool]:
    """Load raw BANKING77 CSV bytes from --input, local cache, or upstream URL.

    Verifies exact byte size (239,961 bytes) for downloaded and cached copies,
    stopping with a clear ValueError on mismatch.

    Returns:
        (raw_bytes, sha256_hex, input_source_label, observed_bytes, size_matches_expected)
    """
    if input_path is not None:
        local_path = Path(input_path)
        if not local_path.exists():
            raise FileNotFoundError(
                f"BANKING77 local input file not found: {local_path}"
            )
        raw = local_path.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        observed = len(raw)
        matches = observed == expected_bytes
        return raw, sha256, f"local:{local_path.name}", observed, matches

    cache_file = Path(cache_dir) / DEFAULT_CACHE_FILENAME
    if cache_file.exists():
        raw = cache_file.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        observed = len(raw)
        matches = observed == expected_bytes
        if not matches:
            raise ValueError(
                f"Cached BANKING77 file {cache_file} size mismatch: got {observed} bytes, "
                f"expected {expected_bytes} bytes (SHA-256: {sha256}). "
                f"Remove the stale cache file to re-fetch or pass --input PATH."
            )
        return raw, sha256, f"cache:{cache_file}", observed, matches

    if offline:
        raise FileNotFoundError(
            f"Offline mode requested (--offline), but cached dataset not found at "
            f"{cache_file}. Provide --input PATH to a local test.csv copy "
            f"or run without --offline to download from {url}."
        )

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "sid-doctor/0.1 (BANKING77 E3 experiment)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download BANKING77 from {url}: {exc}. "
            f"You can download test.csv manually and pass --input PATH --offline."
        ) from exc

    observed = len(raw)
    sha256 = hashlib.sha256(raw).hexdigest()
    matches = observed == expected_bytes
    if not matches:
        raise ValueError(
            f"Downloaded BANKING77 size mismatch: got {observed} bytes, "
            f"expected {expected_bytes} bytes (SHA-256: {sha256}). "
            f"Refusing to cache unexpected payload."
        )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(".csv.tmp")
    tmp_file.write_bytes(raw)
    tmp_file.replace(cache_file)
    return raw, sha256, f"download:{cache_file}", observed, matches


def _resolve_csv_columns(header: list[str]) -> tuple[int, str, int, str]:
    """Inspect CSV header names to locate the text and label columns."""
    normalized = [col.strip().lower() for col in header]
    text_matches = [
        (idx, header[idx].strip())
        for idx, name in enumerate(normalized)
        if name in _TEXT_COL_CANDIDATES
    ]
    label_matches = [
        (idx, header[idx].strip())
        for idx, name in enumerate(normalized)
        if name in _LABEL_COL_CANDIDATES
    ]
    if len(text_matches) != 1 or len(label_matches) != 1:
        raise ValueError(
            f"Could not uniquely identify text and label columns from CSV header {header!r}. "
            f"Expected one text column in {_TEXT_COL_CANDIDATES} and one label column in "
            f"{_LABEL_COL_CANDIDATES}."
        )
    text_idx, text_name = text_matches[0]
    label_idx, label_name = label_matches[0]
    if text_idx == label_idx:
        raise ValueError(f"Text and label columns resolved to the same index in header {header!r}.")
    return text_idx, text_name, label_idx, label_name


def parse_banking77_csv(
    raw_bytes: bytes,
    *,
    split: str = "test",
) -> tuple[list[str], list[str], int, list[str], str, str]:
    """Parse BANKING77 CSV bytes using stdlib csv without deduplicating rows.

    Inspects the CSV header to locate text and label columns. Labels are used
    strictly for counting distinct labels in provenance, never for supervision.
    """
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Failed to decode BANKING77 CSV as UTF-8: {exc}") from exc

    reader = csv.reader(io.StringIO(decoded, newline=""))
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise ValueError("BANKING77 CSV is empty (missing header row).") from exc

    header = [col.strip() for col in raw_header]
    if len(header) < 2:
        raise ValueError(f"BANKING77 CSV header must have at least 2 columns, got {header!r}.")

    text_idx, text_col, label_idx, label_col = _resolve_csv_columns(header)
    min_cols = max(text_idx, label_idx) + 1

    item_ids: list[str] = []
    texts: list[str] = []
    labels: set[str] = set()

    for row_num, row in enumerate(reader, start=2):
        if len(row) < min_cols:
            raise ValueError(
                f"Malformed CSV row at line {row_num}: expected at least {min_cols} columns, "
                f"got {len(row)}."
            )
        text = row[text_idx]
        label = row[label_idx].strip()
        if not text.strip() or not label:
            raise ValueError(
                f"Empty text or label in BANKING77 CSV at line {row_num}."
            )
        idx = len(item_ids)
        item_ids.append(f"banking77_{split}_{idx:05d}")
        texts.append(text)
        labels.add(label)

    if not texts:
        raise ValueError("BANKING77 CSV contains a header but no data rows.")
    if len(texts) > MAX_ITEMS:
        raise ValueError(
            f"BANKING77 CSV has {len(texts)} items, exceeding safety cap MAX_ITEMS={MAX_ITEMS}."
        )

    return item_ids, texts, len(labels), header, text_col, label_col


def load_banking77_catalog(
    *,
    split: str = "test",
    dim: int = 64,
    include_bigrams: bool = True,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    input_path: str | Path | None = None,
    offline: bool = False,
    url: str = BANKING77_URL,
    timeout: int = 30,
) -> Banking77Catalog:
    """Fetch/load BANKING77 test CSV, compute hashed TF-IDF vectors, and record provenance."""
    raw, sha256, input_source, observed_bytes, size_matches = fetch_banking77_bytes(
        cache_dir=cache_dir,
        input_path=input_path,
        offline=offline,
        url=url,
        timeout=timeout,
    )
    item_ids, texts, n_labels, header, text_col, label_col = parse_banking77_csv(
        raw,
        split=split,
    )
    vectors = hashed_tfidf_embeddings(
        texts,
        dim=dim,
        include_bigrams=include_bigrams,
    )

    ngrams_desc = "word unigrams + bigrams" if include_bigrams else "word unigrams"
    embedding_method = (
        f"hashed TF-IDF (real text, NOT neural embeddings; blake2b signed hashing, "
        f"corpus IDF, L2-normalized, {ngrams_desc}, dim={dim})"
    )

    dataset = Dataset(
        item_ids=item_ids,
        vectors=vectors,
        source=f"banking77:{split}",
    )
    provenance = Banking77Provenance(
        dataset_name=BANKING77_PAPER,
        authors_repo=BANKING77_AUTHORS_REPO,
        license_name=BANKING77_LICENSE,
        license_url=BANKING77_LICENSE_URL,
        download_url=url,
        master_revision=BANKING77_MASTER_REV,
        github_blob_sha=BANKING77_BLOB_SHA,
        expected_bytes=BANKING77_EXPECTED_BYTES,
        observed_bytes=observed_bytes,
        size_matches_expected=size_matches,
        sha256=sha256,
        split=split,
        csv_header=header,
        text_column=text_col,
        label_column=label_col,
        deduplicated=False,
        n_items=len(texts),
        n_labels=n_labels,
        embedding_method=embedding_method,
        embedding_dim=dim,
        ngrams=ngrams_desc,
        tokenizer_supervision="unsupervised (labels used only for provenance/counts)",
        input_source=input_source,
    )
    return Banking77Catalog(dataset=dataset, provenance=provenance)
