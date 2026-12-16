#!/usr/bin/env python3
"""Run preregistered experiment E4: dense neural embeddings (all-MiniLM-L6-v2) on CLINC150 val.

Stages:
  embed      Optional ONNX inference stage (requires onnxruntime, tokenizers, numpy).
             Downloads only the pinned model.onnx and tokenizer.json into .cache/e4_minilm/
             if missing (respecting --offline), computes 384-dim mean-pooled L2-normalized
             embeddings for CLINC150 val, and writes .npy + JSON metadata sidecar.
  stability  Stdlib-only stage. Loads cached .npy + sidecar via sid_doctor.data.load_embeddings,
             validates hashes/shape/finiteness/L2-norm tolerance, runs RK-Means, PQ, and Random
             across seeds 0..4, evaluates the preregistered hypothesis, and writes raw JSON.
  all        Runs embed then stability.

Usage:
    # 1. Embed stage (inside optional venv with onnxruntime, tokenizers, numpy):
    PYTHONPATH=src .venv/bin/python experiments/run_e4.py --stage embed

    # 2. Stability stage (stdlib-only, offline):
    PYTHONPATH=src python3 experiments/run_e4.py --stage stability --offline
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from sid_doctor.clinc150 import (
    CLINC150_AUTHORS_REPO,
    CLINC150_BLOB_SHA,
    CLINC150_EXPECTED_BYTES,
    CLINC150_LICENSE,
    CLINC150_LICENSE_URL,
    CLINC150_MASTER_REV,
    CLINC150_PAPER,
    CLINC150_UCI_CITATION,
    CLINC150_URL,
    DEFAULT_CACHE_DIR as CLINC150_DEFAULT_CACHE_DIR,
    fetch_clinc150_bytes,
    parse_clinc150_split,
)
from sid_doctor.data import Dataset, load_embeddings
from sid_doctor.stability import (
    E4_DEFAULT_NORM_TOLERANCE,
    run_e4_experiment,
    validate_dense_embeddings,
    validate_e4_metadata,
)

MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_LICENSE = "Apache-2.0"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_EMBEDDING_DIM = 384
MODEL_MAX_SEQ_LENGTH = 256
MODEL_ONNX_RELPATH = "onnx/model.onnx"
MODEL_ONNX_EXPECTED_BYTES = 90_405_214
TOKENIZER_RELPATH = "tokenizer.json"

MODEL_ONNX_URL = (
    f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_ONNX_RELPATH}"
)
TOKENIZER_URL = (
    f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{TOKENIZER_RELPATH}"
)

DEFAULT_E4_CACHE_DIR = Path(".cache") / "e4_minilm"
DEFAULT_OUTPUT = Path("experiments") / "results" / "e4_clinc150_minilm.json"


def _parse_seeds(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("seeds must be a non-empty comma-separated list of integers.")
    return [int(p) for p in parts]


def _default_embeddings_paths(e4_cache_dir: Path, split: str) -> tuple[Path, Path]:
    stem = f"clinc150_{split}_minilm_l6_v2"
    return e4_cache_dir / f"{stem}.npy", e4_cache_dir / f"{stem}.meta.json"


def _sha256_file(path: Path, chunk_size: int = 1_048_576) -> tuple[str, int]:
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


def _ensure_cached_file(
    *,
    dest_path: Path,
    url: str,
    offline: bool,
    expected_bytes: int | None = None,
    timeout: int = 120,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Load or download a single pinned artifact into cache, verifying SHA-256 and size."""
    if dest_path.exists():
        sha256, observed = _sha256_file(dest_path)
        size_matches = None if expected_bytes is None else (observed == expected_bytes)
        if expected_bytes is not None and not size_matches:
            raise ValueError(
                f"Cached artifact size mismatch for {dest_path}: observed {observed} bytes, "
                f"expected {expected_bytes} bytes (SHA-256: {sha256})."
            )
        info: dict[str, Any] = {
            "url": url,
            "filename": dest_path.name,
            "observed_bytes": observed,
            "sha256": sha256,
            "source": f"cache:{dest_path}",
        }
        if expected_bytes is not None:
            info["expected_bytes"] = expected_bytes
            info["size_matches_expected"] = size_matches
        return info

    if offline:
        raise FileNotFoundError(
            f"Offline mode requested (--offline), but required artifact is missing: {dest_path}. "
            f"Run without --offline to download from {url}, or place the file at {dest_path}."
        )

    if progress_cb is not None:
        progress_cb(f"Downloading {dest_path.name} from {url} ...")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "sid-doctor/0.1 (E4 pinned artifact fetch)"},
    )
    digest = hashlib.sha256()
    observed = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1_048_576)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                observed += len(chunk)
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Failed to download {dest_path.name} from {url}: {exc}."
        ) from exc
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    sha256 = digest.hexdigest()
    size_matches = None if expected_bytes is None else (observed == expected_bytes)
    if expected_bytes is not None and not size_matches:
        if tmp_path.exists():
            tmp_path.unlink()
        raise ValueError(
            f"Downloaded artifact size mismatch for {dest_path.name}: got {observed} bytes, "
            f"expected {expected_bytes} bytes (SHA-256: {sha256}). Refusing to cache."
        )

    tmp_path.replace(dest_path)
    info = {
        "url": url,
        "filename": dest_path.name,
        "observed_bytes": observed,
        "sha256": sha256,
        "source": f"download:{dest_path}",
    }
    if expected_bytes is not None:
        info["expected_bytes"] = expected_bytes
        info["size_matches_expected"] = size_matches
    return info


def _import_embed_deps() -> tuple[Any, Any, Any]:
    """Lazily import optional inference dependencies (numpy, onnxruntime, tokenizers)."""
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
        pkg_list = ", ".join(missing)
        raise RuntimeError(
            f"The E4 embed stage requires optional inference dependencies that are not installed "
            f"in this Python environment: {pkg_list}. "
            "Install them in a gitignored virtual environment (e.g., "
            "`python3 -m venv .venv && .venv/bin/pip install onnxruntime tokenizers numpy`) "
            "and re-run with `--stage embed`. The `--stage stability` stage remains stdlib-only."
        )
    return np_mod, ort_mod, tok_mod


def _extract_pad_config(
    tokenizer: Any,
) -> tuple[int, int, str]:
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


def run_embed_stage(
    *,
    split: str = "val",
    clinc_cache_dir: str | Path = CLINC150_DEFAULT_CACHE_DIR,
    e4_cache_dir: str | Path = DEFAULT_E4_CACHE_DIR,
    input_path: str | Path | None = None,
    embeddings_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    offline: bool = False,
    batch_size: int = 64,
    max_seq_length: int = MODEL_MAX_SEQ_LENGTH,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run optional ONNX embedding stage and save .npy + JSON metadata sidecar."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if max_seq_length < 1:
        raise ValueError(f"max_seq_length must be >= 1, got {max_seq_length}.")

    np, ort, tokenizers_mod = _import_embed_deps()

    t_start = time.perf_counter()
    e4_dir = Path(e4_cache_dir)
    default_npy, default_meta = _default_embeddings_paths(e4_dir, split)
    npy_out = Path(embeddings_path) if embeddings_path is not None else default_npy
    meta_out = Path(metadata_path) if metadata_path is not None else default_meta

    raw_clinc, clinc_sha256, clinc_source, clinc_bytes, clinc_size_matches = fetch_clinc150_bytes(
        cache_dir=clinc_cache_dir,
        input_path=input_path,
        offline=offline,
    )
    item_ids, utterances, n_intents = parse_clinc150_split(raw_clinc, split=split)

    model_onnx_path = e4_dir / "model.onnx"
    tokenizer_json_path = e4_dir / "tokenizer.json"

    model_art = _ensure_cached_file(
        dest_path=model_onnx_path,
        url=MODEL_ONNX_URL,
        offline=offline,
        expected_bytes=MODEL_ONNX_EXPECTED_BYTES,
        progress_cb=progress_cb,
    )
    tokenizer_art = _ensure_cached_file(
        dest_path=tokenizer_json_path,
        url=TOKENIZER_URL,
        offline=offline,
        expected_bytes=None,
        progress_cb=progress_cb,
    )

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
    supported_inputs = {"input_ids", "attention_mask", "token_type_ids"}
    unknown_inputs = [name for name in input_names if name not in supported_inputs]
    if unknown_inputs:
        raise RuntimeError(
            f"ONNX model declares unsupported input names: {unknown_inputs}. "
            f"Expected subset of {sorted(supported_inputs)}."
        )
    if "input_ids" not in input_names or "attention_mask" not in input_names:
        raise RuntimeError(
            f"ONNX model must accept 'input_ids' and 'attention_mask'; got {input_names}."
        )

    n_items = len(utterances)
    batches: list[Any] = []
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        encodings = tokenizer.encode_batch(utterances[start:end], add_special_tokens=True)

        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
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
            shapes = [getattr(o, "shape", None) for o in outputs]
            raise RuntimeError(
                f"Expected a 3-D token embedding tensor from ONNX session, got shapes {shapes}."
            )
        if token_embeddings.shape[:2] != attention_mask.shape or token_embeddings.shape[2] != MODEL_EMBEDDING_DIM:
            raise RuntimeError(
                f"Unexpected ONNX token_embeddings shape {token_embeddings.shape}; "
                f"expected {(attention_mask.shape[0], attention_mask.shape[1], MODEL_EMBEDDING_DIM)}."
            )

        mask = attention_mask[:, :, None].astype(np.float32)
        summed = (token_embeddings.astype(np.float32) * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
        batches.append(normalized.astype(np.float32, copy=False))

        if progress_cb is not None and (end == n_items or (start // batch_size) % 10 == 0):
            progress_cb(f"[embed] {end}/{n_items} items encoded")

    embeddings = np.ascontiguousarray(np.vstack(batches), dtype=np.float32)
    if embeddings.shape != (n_items, MODEL_EMBEDDING_DIM):
        raise RuntimeError(
            f"Unexpected embeddings shape {embeddings.shape}; expected {(n_items, MODEL_EMBEDDING_DIM)}."
        )
    if not bool(np.isfinite(embeddings).all()):
        raise RuntimeError("Computed embeddings contain non-finite values.")

    npy_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = npy_out.with_name(npy_out.name + ".tmp")
    with tmp_npy.open("wb") as f:
        np.save(f, embeddings)
    tmp_npy.replace(npy_out)
    npy_sha256, npy_bytes = _sha256_file(npy_out)

    embed_runtime_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "E4",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "embed_runtime_ms": embed_runtime_ms,
        "dependencies": {
            "python": sys.version.split()[0],
            "numpy": getattr(np, "__version__", None),
            "onnxruntime": getattr(ort, "__version__", None),
            "tokenizers": getattr(tokenizers_mod, "__version__", None),
        },
        "model": {
            "repo": MODEL_REPO,
            "license": MODEL_LICENSE,
            "revision": MODEL_REVISION,
            "architecture": "Transformer + mean-token pooling + L2 normalize",
            "pooling": "mean_tokens",
            "l2_normalized": True,
            "max_seq_length": max_seq_length,
            "embedding_dim": int(embeddings.shape[1]),
            "onnx_input_names": input_names,
            "onnx_output_names": output_names,
            "onnx_providers": list(session.get_providers()),
        },
        "artifacts": {
            "model_onnx": model_art,
            "tokenizer_json": tokenizer_art,
            "embeddings_npy": {
                "filename": npy_out.name,
                "observed_bytes": npy_bytes,
                "sha256": npy_sha256,
                "dtype": str(embeddings.dtype),
                "shape": [int(embeddings.shape[0]), int(embeddings.shape[1])],
            },
        },
        "dataset": {
            "dataset_name": CLINC150_PAPER,
            "authors_repo": CLINC150_AUTHORS_REPO,
            "license_name": CLINC150_LICENSE,
            "license_url": CLINC150_LICENSE_URL,
            "download_url": CLINC150_URL,
            "master_revision": CLINC150_MASTER_REV,
            "github_blob_sha": CLINC150_BLOB_SHA,
            "uci_citation": CLINC150_UCI_CITATION,
            "expected_bytes": CLINC150_EXPECTED_BYTES,
            "observed_bytes": clinc_bytes,
            "size_matches_expected": clinc_size_matches,
            "sha256": clinc_sha256,
            "split": split,
            "n_items": len(item_ids),
            "n_intents": n_intents,
            "tokenizer_supervision": "unsupervised (intent labels used only for provenance/counts)",
            "input_source": clinc_source,
        },
        "item_order_note": (
            f"Rows 0..{len(item_ids) - 1} correspond 1-to-1 to parse_clinc150_split(raw, split='{split}') "
            f"order (clinc150_{split}_00000..clinc150_{split}_{len(item_ids) - 1:05d}) without "
            "deduplication or shuffling, identical to E1."
        ),
    }

    meta_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_out.with_name(meta_out.name + ".tmp")
    tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_out)
    return metadata


def run_stability_stage(
    *,
    embeddings_path: str | Path,
    metadata_path: str | Path,
    levels: int = 3,
    codebook_size: int = 24,
    max_iter: int = 20,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    norm_tolerance: float = E4_DEFAULT_NORM_TOLERANCE,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run stdlib-only E4 stability stage from cached .npy embeddings and JSON sidecar."""
    npy_path = Path(embeddings_path)
    meta_path = Path(metadata_path)
    if not npy_path.exists():
        raise FileNotFoundError(
            f"Cached embeddings .npy not found: {npy_path}. "
            "Run `--stage embed` first or pass `--embeddings PATH --metadata PATH`."
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Embeddings metadata sidecar not found: {meta_path}. "
            "Run `--stage embed` first or pass `--metadata PATH`."
        )

    npy_sha256, npy_bytes = _sha256_file(npy_path)
    meta_sha256, meta_bytes = _sha256_file(meta_path)

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse metadata sidecar '{meta_path}': {exc}") from exc

    raw_dataset = load_embeddings(npy_path)
    meta_checks = validate_e4_metadata(
        metadata,
        actual_shape=(raw_dataset.n_items, raw_dataset.dim),
        actual_npy_sha256=npy_sha256,
        actual_npy_bytes=npy_bytes,
    )
    vec_checks = validate_dense_embeddings(
        raw_dataset,
        expected_n_items=metadata["dataset"]["n_items"],
        expected_dim=metadata["model"]["embedding_dim"],
        norm_tolerance=norm_tolerance,
    )

    split = metadata["dataset"]["split"]
    item_ids = [f"clinc150_{split}_{i:05d}" for i in range(raw_dataset.n_items)]
    dataset = Dataset(
        item_ids=item_ids,
        vectors=raw_dataset.vectors,
        source=f"clinc150:{split}:all-MiniLM-L6-v2",
        has_explicit_ids=True,
    )

    embedding_validation = {
        **vec_checks,
        **meta_checks,
        "dtype": metadata["artifacts"]["embeddings_npy"].get("dtype"),
    }
    hashes = {
        "clinc150_data_full_json": {
            "sha256": metadata["dataset"]["sha256"],
            "observed_bytes": metadata["dataset"].get("observed_bytes"),
        },
        "model_onnx": {
            "sha256": metadata["artifacts"]["model_onnx"]["sha256"],
            "observed_bytes": metadata["artifacts"]["model_onnx"]["observed_bytes"],
            "expected_bytes": metadata["artifacts"]["model_onnx"].get("expected_bytes"),
            "size_matches_expected": metadata["artifacts"]["model_onnx"].get(
                "size_matches_expected"
            ),
        },
        "tokenizer_json": {
            "sha256": metadata["artifacts"]["tokenizer_json"]["sha256"],
            "observed_bytes": metadata["artifacts"]["tokenizer_json"]["observed_bytes"],
        },
        "embeddings_npy": {
            "filename": npy_path.name,
            "sha256": npy_sha256,
            "observed_bytes": npy_bytes,
        },
        "metadata_json": {
            "filename": meta_path.name,
            "sha256": meta_sha256,
            "observed_bytes": meta_bytes,
        },
    }
    provenance = {
        "dataset": metadata["dataset"],
        "model": metadata["model"],
        "item_order_note": metadata["item_order_note"],
        "embeddings_created_utc": metadata.get("created_utc"),
    }
    if metadata.get("dependencies") is not None:
        provenance["embed_dependencies"] = metadata["dependencies"]

    return run_e4_experiment(
        dataset,
        levels=levels,
        codebook_size=codebook_size,
        max_iter=max_iter,
        seeds=seeds,
        provenance=provenance,
        hashes=hashes,
        embedding_validation=embedding_validation,
        embed_runtime_ms=metadata.get("embed_runtime_ms"),
        progress_cb=progress_cb,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e4.py",
        description=(
            "Run preregistered E4 dense-neural (all-MiniLM-L6-v2) seed-stability "
            "experiment on CLINC150 val."
        ),
    )
    parser.add_argument(
        "--stage",
        choices=("embed", "stability", "all"),
        default="stability",
        help=(
            "Execution stage: 'embed' (optional ONNX inference), "
            "'stability' (stdlib-only from cached .npy + sidecar, default), or 'all'."
        ),
    )
    parser.add_argument("--split", type=str, default="val", help="CLINC150 split (default: val).")
    parser.add_argument("--levels", type=int, default=3, help="Number of levels L (default: 3).")
    parser.add_argument(
        "--codebook-size",
        type=int,
        default=24,
        help="Codebook size K per level (default: 24).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=20,
        help="Max Lloyd iterations per level/subspace (default: 20).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated tokenizer seeds (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(CLINC150_DEFAULT_CACHE_DIR),
        help=f"CLINC150 cache directory (default: {CLINC150_DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--e4-cache-dir",
        type=str,
        default=str(DEFAULT_E4_CACHE_DIR),
        help=f"E4 model and embeddings cache directory (default: {DEFAULT_E4_CACHE_DIR}).",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=None,
        help="Optional explicit path to cached embeddings .npy file.",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Optional explicit path to embeddings JSON metadata sidecar.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Optional local path to CLINC150 data_full.json (used in embed stage).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached/local files without any network requests.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for ONNX inference in embed stage (default: 64).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=MODEL_MAX_SEQ_LENGTH,
        help=f"Tokenizer truncation length in embed stage (default: {MODEL_MAX_SEQ_LENGTH}).",
    )
    parser.add_argument(
        "--norm-tolerance",
        type=float,
        default=E4_DEFAULT_NORM_TOLERANCE,
        help=f"Allowed |L2_norm - 1.0| tolerance in stability stage (default: {E4_DEFAULT_NORM_TOLERANCE}).",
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
        help="Suppress per-run progress lines.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    cfg = result["config"]
    hyp = result["hypothesis"]
    print(
        f"E4 complete | source={cfg['source']} | N={cfg['n_items']} | "
        f"dim={cfg['dim']} | L={cfg['levels']} | K={cfg['codebook_size']} | "
        f"seeds={cfg['seeds']} | stability_runtime={result['total_runtime_ms'] / 1000.0:.1f} s"
    )
    print(f"Hypothesis verdict: {hyp['status'].upper()}")
    print(
        f"  RK-Means uniqueness range: {hyp['rkmeans_uniqueness_range']:.6f} "
        f"(< {hyp['uniqueness_range_threshold']:.2f}: {hyp['uniqueness_stable']})"
    )
    print(
        f"  RK-Means mean prefix-1 ARI: {hyp['rkmeans_mean_prefix1_ari']:.4f} "
        f"(>= {hyp['prefix1_ari_min_threshold']:.4f}: {hyp['prefix1_ari_at_least_min']}, "
        f"<= {hyp['prefix1_ari_max_threshold']:.2f}: {hyp['prefix1_ari_at_most_max']}; "
        f"E1 baseline={hyp['e1_baseline_prefix1_ari']:.4f})"
    )
    for tok_name, tok_data in result["tokenizers"].items():
        ms = tok_data["metrics_summary"]
        ari = tok_data["stability_ari"]
        mse = ms["final_reconstruction_mse"]
        mse_str = f"{mse['mean']:.4f}" if mse is not None else "null"
        p2_str = (
            f"{ari['prefix_2']['summary']['mean']:.4f}" if "prefix_2" in ari else "n/a"
        )
        print(
            f"  [{tok_name:7s}] uniq={ms['uniqueness']['mean']:.4f} "
            f"(range {ms['uniqueness']['range']:.4f}) | "
            f"coll={ms['pre_suffix_collision_rate']['mean']:.4f} | "
            f"util={ms['mean_codebook_utilization']['mean']:.4f} | "
            f"H0={ms['level0_normalized_entropy']['mean']:.4f} | "
            f"MSE={mse_str} | "
            f"ARI(P1/P2/Full)="
            f"{ari['prefix_1']['summary']['mean']:.4f}/"
            f"{p2_str}/"
            f"{ari['full_base']['summary']['mean']:.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    progress_cb = None if args.quiet else (lambda msg: print(msg, flush=True))

    e4_dir = Path(args.e4_cache_dir)
    default_npy, default_meta = _default_embeddings_paths(e4_dir, args.split)
    npy_path = Path(args.embeddings) if args.embeddings is not None else default_npy
    meta_path = Path(args.metadata) if args.metadata is not None else default_meta

    try:
        if args.stage in ("embed", "all"):
            meta = run_embed_stage(
                split=args.split,
                clinc_cache_dir=args.cache_dir,
                e4_cache_dir=e4_dir,
                input_path=args.input,
                embeddings_path=npy_path,
                metadata_path=meta_path,
                offline=args.offline,
                batch_size=args.batch_size,
                max_seq_length=args.max_seq_length,
                progress_cb=progress_cb,
            )
            npy_info = meta["artifacts"]["embeddings_npy"]
            print(
                f"E4 embed complete | shape={npy_info['shape']} | "
                f"bytes={npy_info['observed_bytes']} | sha256={npy_info['sha256']} | "
                f"runtime={meta['embed_runtime_ms'] / 1000.0:.1f} s"
            )
            print(f"Saved embeddings to: {npy_path}")
            print(f"Saved metadata sidecar to: {meta_path}")

        if args.stage in ("stability", "all"):
            seeds = _parse_seeds(args.seeds)
            result = run_stability_stage(
                embeddings_path=npy_path,
                metadata_path=meta_path,
                levels=args.levels,
                codebook_size=args.codebook_size,
                max_iter=args.max_iter,
                seeds=seeds,
                norm_tolerance=args.norm_tolerance,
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
