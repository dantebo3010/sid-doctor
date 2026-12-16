"""CLINC150 public dataset loader and deterministic hashed TF-IDF embeddings.

Stdlib-only, CPU-only, reproducible fetch with local cache and --offline/--input
support. Never bundles or redistributes dataset text.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .data import MAX_DIM, MAX_ITEMS, Dataset

CLINC150_PAPER = (
    "CLINC150, Larson et al. (2019), An Evaluation Dataset for Intent "
    "Classification and Out-of-Scope Prediction"
)
CLINC150_AUTHORS_REPO = "https://github.com/clinc/oos-eval/"
CLINC150_LICENSE = "Creative Commons Attribution 3.0 Unported (CC BY 3.0)"
CLINC150_LICENSE_URL = "https://github.com/clinc/oos-eval/blob/master/LICENSE"
CLINC150_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
CLINC150_MASTER_REV = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
CLINC150_BLOB_SHA = "7a7b26c5f2dfbbf213f3e67d2dd0727e1af545aa"
CLINC150_EXPECTED_BYTES = 2495390
CLINC150_UCI_CITATION = (
    "CLINC150 [Dataset]. (2020). UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5MP58"
)
DEFAULT_CACHE_DIR = Path(".cache") / "clinc150"
DEFAULT_CACHE_FILENAME = "data_full.json"

_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class Clinc150Provenance:
    """Exact provenance and configuration recorded at runtime for a CLINC150 run."""

    dataset_name: str
    authors_repo: str
    license_name: str
    license_url: str
    download_url: str
    master_revision: str
    github_blob_sha: str
    uci_citation: str
    expected_bytes: int
    observed_bytes: int
    size_matches_expected: bool
    sha256: str
    split: str
    n_items: int
    n_intents: int
    embedding_method: str
    embedding_dim: int
    ngrams: str
    tokenizer_supervision: str
    input_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Clinc150Catalog:
    """Loaded CLINC150 embeddings paired with runtime-verified provenance."""

    dataset: Dataset
    provenance: Clinc150Provenance


def fetch_clinc150_bytes(
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    input_path: str | Path | None = None,
    offline: bool = False,
    url: str = CLINC150_URL,
    timeout: int = 30,
    expected_bytes: int = CLINC150_EXPECTED_BYTES,
) -> tuple[bytes, str, str, int, bool]:
    """Load raw CLINC150 JSON bytes from --input, local cache, or upstream URL.

    Returns:
        (raw_bytes, sha256_hex, input_source_label, observed_bytes, size_matches_expected)
    """
    if input_path is not None:
        local_path = Path(input_path)
        if not local_path.exists():
            raise FileNotFoundError(
                f"CLINC150 local input file not found: {local_path}"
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
            print(
                f"warning: cached CLINC150 file {cache_file} has {observed} bytes "
                f"(expected {expected_bytes} bytes).",
                file=sys.stderr,
            )
        return raw, sha256, f"cache:{cache_file}", observed, matches

    if offline:
        raise FileNotFoundError(
            f"Offline mode requested (--offline), but cached dataset not found at "
            f"{cache_file}. Provide --input PATH to a local data_full.json copy "
            f"or run without --offline to download from {url}."
        )

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "sid-doctor/0.1 (CLINC150 diagnostic demo)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download CLINC150 from {url}: {exc}. "
            f"You can download data_full.json manually and pass --input PATH --offline."
        ) from exc

    observed = len(raw)
    sha256 = hashlib.sha256(raw).hexdigest()
    matches = observed == expected_bytes
    if not matches:
        raise ValueError(
            f"Downloaded CLINC150 size mismatch: got {observed} bytes, "
            f"expected {expected_bytes} bytes (SHA-256: {sha256}). "
            f"Refusing to cache unexpected payload; pass --input PATH if using a local variant."
        )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(".json.tmp")
    tmp_file.write_bytes(raw)
    tmp_file.replace(cache_file)
    return raw, sha256, f"download:{cache_file}", observed, matches


def parse_clinc150_split(
    raw_bytes: bytes,
    split: str = "val",
) -> tuple[list[str], list[str], int]:
    """Parse a named split from CLINC150 data_full.json bytes.

    Intent labels are inspected only to count distinct intents for provenance;
    they are never used for supervised training or embedding construction.
    """
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse CLINC150 JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("CLINC150 JSON root must be an object mapping split names to lists.")

    if split not in payload:
        available = ", ".join(sorted(str(k) for k in payload.keys()))
        raise ValueError(
            f"Split '{split}' not found in CLINC150 JSON. Available splits: {available}."
        )

    rows = payload[split]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Split '{split}' must be a non-empty list of [utterance, intent] pairs.")
    if len(rows) > MAX_ITEMS:
        raise ValueError(
            f"Split '{split}' has {len(rows)} items, exceeding safety cap MAX_ITEMS={MAX_ITEMS}."
        )

    item_ids: list[str] = []
    utterances: list[str] = []
    intents: set[str] = set()

    for idx, row in enumerate(rows):
        if (
            not isinstance(row, list)
            or len(row) < 2
            or not isinstance(row[0], str)
            or not isinstance(row[1], str)
        ):
            raise ValueError(
                f"Malformed entry at split '{split}' index {idx}: expected [utterance, intent] strings."
            )
        item_ids.append(f"clinc150_{split}_{idx:05d}")
        utterances.append(row[0])
        intents.add(row[1])

    return item_ids, utterances, len(intents)


def tokenize_text(text: str, *, include_bigrams: bool = True) -> list[str]:
    """Deterministic lowercase word unigram (and optional bigram) tokenization."""
    words = _TOKEN_RE.findall(text.lower())
    features = [f"ug:{w}" for w in words]
    if include_bigrams and len(words) >= 2:
        for i in range(len(words) - 1):
            features.append(f"bg:{words[i]}_{words[i + 1]}")
    return features


def _stable_hash_bucket_and_sign(feature: str, dim: int) -> tuple[int, float]:
    """Map a feature string to a deterministic (bucket, sign) via blake2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    bucket = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


def hashed_tfidf_embeddings(
    texts: Sequence[str],
    *,
    dim: int = 64,
    include_bigrams: bool = True,
) -> list[list[float]]:
    """Build deterministic, L2-normalized, signed hashed TF-IDF vectors.

    Note: These are real-text hashed TF-IDF bag-of-n-grams vectors, NOT neural embeddings.
    Uses hashlib.blake2b (stable across Python runs/platforms), never Python's hash().
    """
    if not texts:
        raise ValueError("Cannot compute hashed TF-IDF embeddings for an empty corpus.")
    if dim < 1 or dim > MAX_DIM:
        raise ValueError(f"dim must be between 1 and {MAX_DIM}, got {dim}.")

    n_docs = len(texts)
    doc_term_counts: list[Counter[str]] = []
    doc_freq: Counter[str] = Counter()

    for text in texts:
        tokens = tokenize_text(text, include_bigrams=include_bigrams)
        counts = Counter(tokens)
        doc_term_counts.append(counts)
        for term in counts:
            doc_freq[term] += 1

    # Smooth IDF computed strictly from the chosen corpus.
    idf: dict[str, float] = {
        term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        for term, df in doc_freq.items()
    }

    # Cache (bucket, sign) per unique feature string for speed and clarity.
    feature_map: dict[str, tuple[int, float]] = {
        term: _stable_hash_bucket_and_sign(term, dim) for term in doc_freq
    }

    vectors: list[list[float]] = []
    for counts in doc_term_counts:
        vec = [0.0] * dim
        for term, tf in counts.items():
            bucket, sign = feature_map[term]
            vec[bucket] += sign * float(tf) * idf[term]

        norm_sq = sum(x * x for x in vec)
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            vec = [x * inv_norm for x in vec]
        vectors.append(vec)

    return vectors


def load_clinc150_catalog(
    *,
    split: str = "val",
    dim: int = 64,
    include_bigrams: bool = True,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    input_path: str | Path | None = None,
    offline: bool = False,
    url: str = CLINC150_URL,
    timeout: int = 30,
) -> Clinc150Catalog:
    """Fetch/load CLINC150, parse split, compute hashed TF-IDF vectors, and record provenance."""
    raw, sha256, input_source, observed_bytes, size_matches = fetch_clinc150_bytes(
        cache_dir=cache_dir,
        input_path=input_path,
        offline=offline,
        url=url,
        timeout=timeout,
    )
    item_ids, utterances, n_intents = parse_clinc150_split(raw, split=split)
    vectors = hashed_tfidf_embeddings(
        utterances,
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
        source=f"clinc150:{split}",
    )
    provenance = Clinc150Provenance(
        dataset_name=CLINC150_PAPER,
        authors_repo=CLINC150_AUTHORS_REPO,
        license_name=CLINC150_LICENSE,
        license_url=CLINC150_LICENSE_URL,
        download_url=url,
        master_revision=CLINC150_MASTER_REV,
        github_blob_sha=CLINC150_BLOB_SHA,
        uci_citation=CLINC150_UCI_CITATION,
        expected_bytes=CLINC150_EXPECTED_BYTES,
        observed_bytes=observed_bytes,
        size_matches_expected=size_matches,
        sha256=sha256,
        split=split,
        n_items=len(utterances),
        n_intents=n_intents,
        embedding_method=embedding_method,
        embedding_dim=dim,
        ngrams=ngrams_desc,
        tokenizer_supervision="unsupervised (intent labels used only for provenance/counts)",
        input_source=input_source,
    )
    return Clinc150Catalog(dataset=dataset, provenance=provenance)
