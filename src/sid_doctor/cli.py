"""Command-line interface for sid-doctor."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from . import __version__
from .audit import (
    DEFAULT_MAX_COLLISION_ITEM_IDS,
    MAX_COLLISION_BUCKETS,
    audit_sids,
    compare_sids,
    validate_show_collisions,
)
from .banking77 import (
    DEFAULT_CACHE_DIR as BANKING77_DEFAULT_CACHE_DIR,
    load_banking77_catalog,
)
from .calculator import plan_codebook
from .clinc150 import DEFAULT_CACHE_DIR, load_clinc150_catalog
from .codebooks import (
    encode_file,
    export_codebooks_json,
    validate_codebooks_output_path,
)
from .data import apply_item_ids, generate_synthetic_embeddings, load_embeddings, load_item_ids
from .diagnostics import DiagnosticReport, diagnose
from .diff import diff_report_files
from .evaluate import evaluate_files, parse_ks_arg
from .gates import (
    GATE_FAILURE_EXIT_CODE,
    GateEvaluation,
    build_audit_gates,
    build_compare_gates,
    build_diagnostic_gates,
    build_evaluate_gates,
    evaluate_gates,
)
from .lookup import (
    DEFAULT_LOOKUP_LIMIT,
    MAX_LOOKUP_LIMIT,
    lookup_file,
    parse_prefix_arg,
    validate_lookup_limit,
    validate_prefix_len,
)
from .repair import repair_sid_file
from .report import (
    format_audit_json,
    format_audit_markdown,
    format_audit_svg,
    format_audit_terminal,
    format_compare_json,
    format_compare_markdown,
    format_compare_terminal,
    format_diff_json,
    format_diff_markdown,
    format_diff_terminal,
    format_encode_json,
    format_encode_terminal,
    format_evaluate_json,
    format_evaluate_markdown,
    format_evaluate_terminal,
    format_gates_terminal,
    format_json,
    format_lookup_json,
    format_lookup_terminal,
    format_markdown,
    format_plan_json,
    format_plan_terminal,
    format_repair_json,
    format_repair_markdown,
    format_repair_terminal,
    format_svg,
    format_terminal,
    format_trie_json,
    format_trie_terminal,
)
from .sidfiles import export_sids_jsonl, load_sids, validate_export_sids_path
from .tokenizer import ProductQuantizationTokenizer, RKMeansTokenizer, TokenizationResult
from .trie import export_trie_file

CLI_TOKENIZERS: tuple[str, ...] = ("rkmeans", "pq")


def _validate_tokenizer_args(tokenizer: str, balanced: bool) -> None:
    if tokenizer not in CLI_TOKENIZERS:
        raise ValueError(
            f"Unsupported tokenizer {tokenizer!r}; expected one of: {', '.join(CLI_TOKENIZERS)}."
        )
    if balanced and tokenizer == "pq":
        raise ValueError(
            "--balanced is only supported with --tokenizer rkmeans "
            "(ProductQuantizationTokenizer does not support balanced assignment)."
        )


def _build_tokenizer(
    *,
    tokenizer: str,
    levels: int,
    codebook_size: int,
    max_iter: int,
    seed: int,
    balanced: bool,
) -> RKMeansTokenizer | ProductQuantizationTokenizer:
    _validate_tokenizer_args(tokenizer, balanced)
    if tokenizer == "pq":
        return ProductQuantizationTokenizer(
            levels=levels,
            codebook_size=codebook_size,
            max_iter=max_iter,
            seed=seed,
        )
    return RKMeansTokenizer(
        levels=levels,
        codebook_size=codebook_size,
        max_iter=max_iter,
        seed=seed,
        balanced=balanced,
    )


def _run_pipeline(
    *,
    input_path: str | None,
    items: int,
    dim: int,
    clusters: int,
    cluster_std: float,
    skew: float,
    levels: int,
    codebook_size: int,
    max_iter: int,
    samples: int,
    temperature: float,
    seed: int,
    external_ids: Sequence[str] | None = None,
    balanced: bool = False,
    tokenizer: str = "rkmeans",
) -> tuple[DiagnosticReport, TokenizationResult]:
    _validate_tokenizer_args(tokenizer, balanced)
    t0 = time.perf_counter()
    if input_path is not None:
        dataset = load_embeddings(input_path)
    else:
        dataset = generate_synthetic_embeddings(
            n_items=items,
            dim=dim,
            n_clusters=clusters,
            cluster_std=cluster_std,
            skew=skew,
            seed=seed,
        )
    if external_ids is not None:
        dataset = apply_item_ids(dataset, external_ids)

    tok = _build_tokenizer(
        tokenizer=tokenizer,
        levels=levels,
        codebook_size=codebook_size,
        max_iter=max_iter,
        seed=seed,
        balanced=balanced,
    )
    tok_result = tok.fit_transform(dataset)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    report = diagnose(
        tok_result,
        n_samples=samples,
        temperature=temperature,
        seed=seed,
        runtime_ms=elapsed_ms,
    )
    return report, tok_result


def _run_clinc150_pipeline(
    *,
    split: str,
    dim: int,
    include_bigrams: bool,
    levels: int,
    codebook_size: int,
    max_iter: int,
    samples: int,
    temperature: float,
    seed: int,
    cache_dir: str,
    input_path: str | None,
    offline: bool,
    balanced: bool = False,
    tokenizer: str = "rkmeans",
) -> tuple[DiagnosticReport, TokenizationResult]:
    _validate_tokenizer_args(tokenizer, balanced)
    t0 = time.perf_counter()
    catalog = load_clinc150_catalog(
        split=split,
        dim=dim,
        include_bigrams=include_bigrams,
        cache_dir=cache_dir,
        input_path=input_path,
        offline=offline,
    )
    tok = _build_tokenizer(
        tokenizer=tokenizer,
        levels=levels,
        codebook_size=codebook_size,
        max_iter=max_iter,
        seed=seed,
        balanced=balanced,
    )
    tok_result = tok.fit_transform(catalog.dataset)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metadata = catalog.provenance.to_dict()
    metadata["config"] = {
        "split": split,
        "dim": dim,
        "bigrams": include_bigrams,
        "levels": levels,
        "codebook_size": codebook_size,
        "max_iter": max_iter,
        "tokenizer": tokenizer,
        "balanced": balanced,
        "samples": samples,
        "temperature": temperature,
        "seed": seed,
    }

    report = diagnose(
        tok_result,
        n_samples=samples,
        temperature=temperature,
        seed=seed,
        runtime_ms=elapsed_ms,
        metadata=metadata,
    )
    return report, tok_result


def _run_banking77_pipeline(
    *,
    dim: int,
    include_bigrams: bool,
    levels: int,
    codebook_size: int,
    max_iter: int,
    samples: int,
    temperature: float,
    seed: int,
    cache_dir: str,
    input_path: str | None,
    offline: bool,
    balanced: bool = False,
    tokenizer: str = "rkmeans",
) -> tuple[DiagnosticReport, TokenizationResult]:
    _validate_tokenizer_args(tokenizer, balanced)
    t0 = time.perf_counter()
    split = "test"
    catalog = load_banking77_catalog(
        split=split,
        dim=dim,
        include_bigrams=include_bigrams,
        cache_dir=cache_dir,
        input_path=input_path,
        offline=offline,
    )
    tok = _build_tokenizer(
        tokenizer=tokenizer,
        levels=levels,
        codebook_size=codebook_size,
        max_iter=max_iter,
        seed=seed,
        balanced=balanced,
    )
    tok_result = tok.fit_transform(catalog.dataset)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metadata = catalog.provenance.to_dict()
    metadata["config"] = {
        "split": split,
        "dim": dim,
        "bigrams": include_bigrams,
        "levels": levels,
        "codebook_size": codebook_size,
        "max_iter": max_iter,
        "tokenizer": tokenizer,
        "balanced": balanced,
        "samples": samples,
        "temperature": temperature,
        "seed": seed,
    }

    report = diagnose(
        tok_result,
        n_samples=samples,
        temperature=temperature,
        seed=seed,
        runtime_ms=elapsed_ms,
        metadata=metadata,
    )
    return report, tok_result


def _emit_text_report(
    terminal_text: str,
    markdown_text: str,
    json_text: str,
    *,
    as_json: bool,
    report_path: str | None,
    svg_text: str | None = None,
    svg_path: str | None = None,
    gate_evaluation: GateEvaluation | None = None,
) -> None:
    if svg_path is not None and svg_text is not None:
        svg_out = Path(svg_path)
        svg_out.parent.mkdir(parents=True, exist_ok=True)
        svg_out.write_text(svg_text, encoding="utf-8")

    if report_path is not None:
        if report_path == "-":
            print(markdown_text)
            if as_json:
                print(json_text)
            elif gate_evaluation is not None:
                print(format_gates_terminal(gate_evaluation), file=sys.stderr)
            return
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown_text, encoding="utf-8")

    if as_json:
        print(json_text)
    else:
        print(terminal_text)
        if report_path is not None:
            print(f"\nMarkdown report written to: {report_path}")
        if svg_path is not None:
            print(f"SVG visual written to: {svg_path}")
        if gate_evaluation is not None:
            print("")
            print(format_gates_terminal(gate_evaluation))


def _parse_codebook_sizes_arg(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(p == "" for p in parts):
        raise ValueError(
            f"Invalid --codebook-sizes value {raw!r}: expected comma-separated positive integers (e.g. 256,256,256)."
        )
    sizes: list[int] = []
    for p in parts:
        try:
            val = int(p)
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer {p!r} in --codebook-sizes {raw!r}."
            ) from exc
        if val < 1:
            raise ValueError(
                f"Codebook size must be >= 1, got {val} in --codebook-sizes {raw!r}."
            )
        sizes.append(val)
    return sizes


def _emit_output(
    report: DiagnosticReport,
    *,
    as_json: bool,
    report_path: str | None,
    svg_path: str | None = None,
    export_sids_path: str | None = None,
    export_codebooks_path: str | None = None,
    input_path: str | None = None,
    force: bool = False,
    tok_result: TokenizationResult | None = None,
    gate_evaluation: GateEvaluation | None = None,
) -> None:
    if export_sids_path is not None and tok_result is not None:
        export_sids_jsonl(tok_result.item_ids, tok_result.base_codes, export_sids_path)

    if export_codebooks_path is not None and tok_result is not None:
        export_codebooks_json(
            tok_result,
            export_codebooks_path,
            input_path=input_path,
            force=force,
            flag="--export-codebooks",
        )

    if svg_path is not None:
        svg = format_svg(report)
        svg_out = Path(svg_path)
        svg_out.parent.mkdir(parents=True, exist_ok=True)
        svg_out.write_text(svg, encoding="utf-8")

    json_text = format_json(report, gate_evaluation=gate_evaluation)

    if report_path is not None:
        md = format_markdown(report)
        if report_path == "-":
            print(md)
            if as_json:
                print(json_text)
            elif gate_evaluation is not None:
                print(format_gates_terminal(gate_evaluation), file=sys.stderr)
            return
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")

    if as_json:
        print(json_text)
    else:
        print(format_terminal(report))
        if report_path is not None:
            print(f"\nMarkdown report card written to: {report_path}")
        if svg_path is not None:
            print(f"SVG visual written to: {svg_path}")
        if export_sids_path is not None:
            print(f"Semantic IDs (base codes, pre-suffix) written to: {export_sids_path}")
        if export_codebooks_path is not None:
            print(f"Codebooks (sid-doctor.codebooks v1) written to: {export_codebooks_path}")
        if gate_evaluation is not None:
            print("")
            print(format_gates_terminal(gate_evaluation))


def _add_export_codebooks_args(subparser: argparse.ArgumentParser) -> None:
    """Attach --export-codebooks and --force flags to a fitting command."""
    subparser.add_argument(
        "--export-codebooks",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Write fitted codebooks as a versioned JSON artifact "
            "(sid-doctor.codebooks v1, .json only; refuses to overwrite an "
            "existing file unless --force is passed) for `sid-doctor encode`."
        ),
    )
    subparser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Overwrite an existing --export-codebooks file "
            "(still refuses to overwrite the input file)."
        ),
    )


def _add_tokenizer_arg(subparser: argparse.ArgumentParser) -> None:
    """Attach opt-in --tokenizer flag to an embedding diagnostic command."""
    subparser.add_argument(
        "--tokenizer",
        choices=CLI_TOKENIZERS,
        default="rkmeans",
        help=(
            "Semantic ID tokenizer: 'rkmeans' (default; coarse-to-fine Residual K-Means) "
            "or 'pq' (Product Quantization over independent contiguous subspaces, NOT "
            "coarse-to-fine residual prefixes; incompatible with --balanced; "
            "diagnostics only, no downstream quality claim)."
        ),
    )


def _add_diagnostic_gate_args(subparser: argparse.ArgumentParser) -> None:
    """Attach opt-in CI quality-gate flags to an embedding diagnostic command."""
    subparser.add_argument(
        "--max-collision-rate",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if pre-suffix collision_rate > FLOAT "
            "(finite number in [0, 1]; inclusive pass)."
        ),
    )
    subparser.add_argument(
        "--min-health-score",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if heuristic health_score < FLOAT "
            "(finite number in [0, 100]; inclusive pass)."
        ),
    )
    subparser.add_argument(
        "--min-codebook-utilization",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if mean_codebook_utilization < FLOAT "
            "(finite number in [0, 1]; inclusive pass)."
        ),
    )


def _add_audit_gate_args(subparser: argparse.ArgumentParser) -> None:
    """Attach opt-in CI quality-gate flags to `sid-doctor audit`."""
    subparser.add_argument(
        "--max-collision-rate",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if pre-suffix collision_rate > FLOAT "
            "(finite number in [0, 1]; inclusive pass)."
        ),
    )
    subparser.add_argument(
        "--min-codebook-utilization",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if mean_codebook_utilization < FLOAT "
            "(finite number in [0, 1]; inclusive pass)."
        ),
    )
    subparser.add_argument(
        "--max-uniform-invalid-rate",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if exact uniform unconstrained invalid rate "
            "(1 - coverage) > FLOAT (finite number in [0, 1]; inclusive pass)."
        ),
    )


def _add_compare_gate_args(subparser: argparse.ArgumentParser) -> None:
    """Attach opt-in CI churn-gate flags to `sid-doctor compare`."""
    subparser.add_argument(
        "--min-prefix1-ari",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI churn gate: fail (exit 3) if prefix-1 ARI (on common items) "
            "< FLOAT (finite number in [-1, 1]; inclusive pass; label-permutation "
            "invariant; user-chosen policy)."
        ),
    )
    subparser.add_argument(
        "--min-full-code-ari",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI churn gate: fail (exit 3) if full-code ARI (on common items) "
            "< FLOAT (finite number in [-1, 1]; inclusive pass; label-permutation "
            "invariant; user-chosen policy)."
        ),
    )


def _add_evaluate_gate_args(subparser: argparse.ArgumentParser) -> None:
    """Attach opt-in CI quality-gate flags to `sid-doctor evaluate`."""
    subparser.add_argument(
        "--min-item-hit",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if collision-corrected item_hit at "
            "the gated cutoff K < FLOAT (finite number in [0, 1]; inclusive pass; "
            "user-chosen policy)."
        ),
    )
    subparser.add_argument(
        "--min-item-ndcg",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if collision-corrected item_ndcg at "
            "the gated cutoff K < FLOAT (finite number in [0, 1]; inclusive pass; "
            "user-chosen policy)."
        ),
    )
    subparser.add_argument(
        "--max-invalid-prediction-rate",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Opt-in CI gate: fail (exit 3) if invalid_prediction_rate at the "
            "gated cutoff K > FLOAT (finite number in [0, 1]; inclusive pass; "
            "user-chosen policy)."
        ),
    )
    subparser.add_argument(
        "--gate-k",
        type=int,
        default=None,
        metavar="INT",
        help=(
            "Cutoff K at which evaluate gates apply (must be one of the requested "
            "--k values; defaults to the largest requested --k; requires at least "
            "one evaluate gate threshold)."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sid-doctor",
        description="Your semantic IDs are sick. Find out in 30 seconds.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # `sid-doctor demo`
    demo = subparsers.add_parser(
        "demo",
        help="Run a fast CPU-only synthetic semantic ID health check.",
    )
    demo.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    _add_tokenizer_arg(demo)
    demo.add_argument(
        "--balanced",
        action="store_true",
        help=(
            "Use greedy capacity-constrained assignment (caps cluster size at "
            "ceil(n/k) per RK-Means level; RK-Means only, incompatible with "
            "--tokenizer pq; default: off)."
        ),
    )
    demo.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")
    demo.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a shareable Markdown report card to PATH (use '-' for stdout).",
    )
    demo.add_argument(
        "--svg",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a data-driven SVG diagnostic visual to PATH.",
    )
    demo.add_argument(
        "--export-sids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Write base semantic IDs (pre-suffix, length L, no disambiguation suffix) "
            "as JSONL to PATH (.jsonl or .ndjson) for sid-doctor audit/compare."
        ),
    )
    _add_export_codebooks_args(demo)
    _add_diagnostic_gate_args(demo)

    # `sid-doctor check`
    check = subparsers.add_parser(
        "check",
        help="Diagnose semantic IDs from a JSON/JSONL/CSV/TSV (plain or .gz)/NPY/NPZ embeddings file or synthetic data.",
    )
    check.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to .json, .jsonl/.ndjson, .csv, .tsv, their gzipped text forms "
            "(.json.gz, .jsonl.gz/.ndjson.gz, .csv.gz, .tsv.gz), 2-D C-contiguous "
            "numeric .npy, or .npz (embeddings.npy or single .npy member, plus optional "
            "1-D fixed-width string ids.npy) embeddings file (omit to use synthetic data; "
            "positional rows get IDs item_00000, ... unless --ids is set)."
        ),
    )
    check.add_argument(
        "--ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs file (plain text: one ID per line; or .json: "
            "JSON list of strings) for positional inputs (.npy, .npz without ids.npy, "
            "matrix JSON, positional JSONL/NDJSON, numeric-only CSV/TSV). Rejects inputs "
            "that already carry explicit IDs."
        ),
    )
    check.add_argument(
        "--items", type=int, default=300, help="Synthetic item count (default: 300)."
    )
    check.add_argument(
        "--dim", type=int, default=16, help="Synthetic embedding dimension (default: 16)."
    )
    check.add_argument(
        "--clusters", type=int, default=10, help="Synthetic cluster count (default: 10)."
    )
    check.add_argument(
        "--cluster-std",
        type=float,
        default=0.45,
        help="Synthetic cluster std dev (default: 0.45).",
    )
    check.add_argument(
        "--skew",
        type=float,
        default=0.0,
        help="Zipf-like cluster popularity skew >= 0 (default: 0.0).",
    )
    check.add_argument(
        "--levels",
        type=int,
        default=3,
        help="Number of quantization levels / PQ subspaces (default: 3).",
    )
    check.add_argument(
        "--codebook-size",
        type=int,
        default=12,
        help="Codebook size K per level (default: 12).",
    )
    check.add_argument(
        "--max-iter",
        type=int,
        default=20,
        help="Max Lloyd iterations per level (default: 20).",
    )
    _add_tokenizer_arg(check)
    check.add_argument(
        "--balanced",
        action="store_true",
        help=(
            "Use greedy capacity-constrained assignment (caps cluster size at "
            "ceil(n/k) per RK-Means level; RK-Means only, incompatible with "
            "--tokenizer pq; default: off)."
        ),
    )
    check.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Decoding samples for invalid-ID rate check (default: 500).",
    )
    check.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for unconstrained/trie decoding (default: 0.7).",
    )
    check.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    check.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")
    check.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a shareable Markdown report card to PATH (use '-' for stdout).",
    )
    check.add_argument(
        "--svg",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a data-driven SVG diagnostic visual to PATH.",
    )
    check.add_argument(
        "--export-sids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Write base semantic IDs (pre-suffix, length L, no disambiguation suffix) "
            "as JSONL to PATH (.jsonl or .ndjson) for sid-doctor audit/compare."
        ),
    )
    _add_export_codebooks_args(check)
    _add_diagnostic_gate_args(check)

    # `sid-doctor clinc150`
    clinc = subparsers.add_parser(
        "clinc150",
        help="Run a real public dataset demo on CLINC150 using deterministic hashed TF-IDF.",
    )
    clinc.add_argument(
        "--split",
        type=str,
        default="val",
        help="CLINC150 JSON split to diagnose (default: val, 3,000 in-scope utterances).",
    )
    clinc.add_argument(
        "--dim",
        type=int,
        default=64,
        help="Hashed TF-IDF vector dimension (default: 64).",
    )
    clinc.add_argument(
        "--unigrams-only",
        action="store_true",
        help="Use word unigrams only instead of unigrams + bigrams.",
    )
    clinc.add_argument(
        "--levels",
        type=int,
        default=3,
        help="Number of quantization levels / PQ subspaces (default: 3).",
    )
    clinc.add_argument(
        "--codebook-size",
        type=int,
        default=24,
        help="Codebook size K per level (default: 24; 24^3 = 13,824 ID space).",
    )
    clinc.add_argument(
        "--max-iter",
        type=int,
        default=20,
        help="Max Lloyd iterations per level (default: 20).",
    )
    _add_tokenizer_arg(clinc)
    clinc.add_argument(
        "--balanced",
        action="store_true",
        help=(
            "Use greedy capacity-constrained assignment (caps cluster size at "
            "ceil(n/k) per RK-Means level; RK-Means only, incompatible with "
            "--tokenizer pq; default: off)."
        ),
    )
    clinc.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Decoding samples for invalid-ID rate check (default: 500).",
    )
    clinc.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for unconstrained/trie decoding (default: 0.7).",
    )
    clinc.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    clinc.add_argument(
        "--cache-dir",
        type=str,
        default=str(DEFAULT_CACHE_DIR),
        metavar="DIR",
        help=f"Cache directory for downloaded data_full.json (default: {DEFAULT_CACHE_DIR}).",
    )
    clinc.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        metavar="PATH",
        help="Use a local copy of CLINC150 data_full.json instead of downloading.",
    )
    clinc.add_argument(
        "--offline",
        action="store_true",
        help="Never make network requests; require --input or an existing cached file.",
    )
    clinc.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")
    clinc.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a shareable Markdown report card to PATH (use '-' for stdout).",
    )
    clinc.add_argument(
        "--svg",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a data-driven SVG diagnostic visual to PATH.",
    )
    clinc.add_argument(
        "--export-sids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Write base semantic IDs (pre-suffix, length L, no disambiguation suffix) "
            "as JSONL to PATH (.jsonl or .ndjson) for sid-doctor audit/compare."
        ),
    )
    _add_export_codebooks_args(clinc)
    _add_diagnostic_gate_args(clinc)

    # `sid-doctor banking77`
    banking = subparsers.add_parser(
        "banking77",
        help=(
            "Run a real public dataset demo on BANKING77 (test split, CC-BY-4.0) "
            "using deterministic hashed TF-IDF."
        ),
    )
    banking.add_argument(
        "--dim",
        type=int,
        default=64,
        help="Hashed TF-IDF vector dimension (default: 64).",
    )
    banking.add_argument(
        "--unigrams-only",
        action="store_true",
        help="Use word unigrams only instead of unigrams + bigrams.",
    )
    banking.add_argument(
        "--levels",
        type=int,
        default=3,
        help="Number of quantization levels / PQ subspaces (default: 3).",
    )
    banking.add_argument(
        "--codebook-size",
        type=int,
        default=24,
        help="Codebook size K per level (default: 24; 24^3 = 13,824 ID space).",
    )
    banking.add_argument(
        "--max-iter",
        type=int,
        default=20,
        help="Max Lloyd iterations per level (default: 20).",
    )
    _add_tokenizer_arg(banking)
    banking.add_argument(
        "--balanced",
        action="store_true",
        help=(
            "Use greedy capacity-constrained assignment (caps cluster size at "
            "ceil(n/k) per RK-Means level; RK-Means only, incompatible with "
            "--tokenizer pq; default: off)."
        ),
    )
    banking.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Decoding samples for invalid-ID rate check (default: 500).",
    )
    banking.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for unconstrained/trie decoding (default: 0.7).",
    )
    banking.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    banking.add_argument(
        "--cache-dir",
        type=str,
        default=str(BANKING77_DEFAULT_CACHE_DIR),
        metavar="DIR",
        help=(
            f"Cache directory for downloaded test.csv "
            f"(default: {BANKING77_DEFAULT_CACHE_DIR})."
        ),
    )
    banking.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        metavar="PATH",
        help="Use a local copy of BANKING77 test.csv instead of downloading.",
    )
    banking.add_argument(
        "--offline",
        action="store_true",
        help="Never make network requests; require --input or an existing cached file.",
    )
    banking.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")
    banking.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a shareable Markdown report card to PATH (use '-' for stdout).",
    )
    banking.add_argument(
        "--svg",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a data-driven SVG diagnostic visual to PATH.",
    )
    banking.add_argument(
        "--export-sids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Write base semantic IDs (pre-suffix, length L, no disambiguation suffix) "
            "as JSONL to PATH (.jsonl or .ndjson) for sid-doctor audit/compare."
        ),
    )
    _add_export_codebooks_args(banking)
    _add_diagnostic_gate_args(banking)

    # `sid-doctor plan`
    plan = subparsers.add_parser(
        "plan",
        help=(
            "Estimate codebook size K under a uniform-random occupancy "
            "reference baseline (not a bound; real tokenizers can collide "
            "more or less)."
        ),
    )
    plan.add_argument(
        "--items",
        type=int,
        required=True,
        help="Catalog item count N (positive integer).",
    )
    plan.add_argument(
        "--levels",
        type=int,
        default=3,
        help="Number of hierarchical SID levels L (default: 3).",
    )
    plan.add_argument(
        "--codebook-size",
        type=int,
        default=None,
        help="Optional codebook size K to evaluate alongside the recommendation.",
    )
    plan.add_argument(
        "--target-collision-rate",
        type=float,
        default=0.05,
        help="Target maximum expected collision rate in (0, 1) (default: 0.05).",
    )
    plan.add_argument(
        "--json",
        action="store_true",
        help="Output planning results as machine-readable JSON.",
    )

    # `sid-doctor audit`
    audit = subparsers.add_parser(
        "audit",
        help="Audit pre-computed semantic IDs (.json, .jsonl/.ndjson, .csv, .tsv, their .gz text forms, .npy, .npz) without embeddings.",
    )
    audit.add_argument(
        "file",
        type=str,
        help="Path to semantic ID file (.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, 2-D integer .npy, or .npz with codes.npy).",
    )
    audit.add_argument(
        "--ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (plain text: one ID per line; or .json: "
            "JSON list of strings; capped at MAX_SID_ITEMS) for positional SID inputs "
            "(.npy, .npz without ids.npy, or JSON list of codes). Rejects inputs that "
            "already carry explicit IDs."
        ),
    )
    cb_group = audit.add_mutually_exclusive_group()
    cb_group.add_argument(
        "--codebook-size",
        type=int,
        default=None,
        metavar="K",
        help="Uniform codebook size K for all levels (optional; inferred as max(token)+1 if omitted).",
    )
    cb_group.add_argument(
        "--codebook-sizes",
        type=str,
        default=None,
        metavar="K0,K1,...",
        help="Comma-separated per-level codebook sizes (e.g. 256,256,256).",
    )
    audit.add_argument(
        "--json",
        action="store_true",
        help="Output exact audit metrics as machine-readable JSON.",
    )
    audit.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a Markdown audit report to PATH (use '-' for stdout).",
    )
    audit.add_argument(
        "--svg",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a self-contained SVG audit visual to PATH.",
    )
    audit.add_argument(
        "--show-collisions",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Opt-in listing of the N largest colliding base-code buckets "
            f"(size >= 2; integer in [1, {MAX_COLLISION_BUCKETS}]). Emits sorted "
            f"item IDs from your local input (capped at {DEFAULT_MAX_COLLISION_ITEM_IDS} "
            "IDs/bucket) in terminal, --json, and --report Markdown output (SVG unchanged)."
        ),
    )
    _add_audit_gate_args(audit)

    # `sid-doctor compare`
    compare = subparsers.add_parser(
        "compare",
        help="Compare two pre-computed semantic ID assignments (e.g. before/after a retrain).",
    )
    compare.add_argument(
        "before",
        type=str,
        help=(
            "Path to baseline ('before') semantic ID file "
            "(.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, .npy, or .npz; "
            "positional inputs align by row order unless --before-ids is set)."
        ),
    )
    compare.add_argument(
        "after",
        type=str,
        help=(
            "Path to candidate ('after') semantic ID file "
            "(.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, .npy, or .npz; "
            "positional inputs align by row order unless --after-ids is set)."
        ),
    )
    compare.add_argument(
        "--before-ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (one ID per line, or .json list of strings) "
            "for a positional 'before' SID file (.npy, .npz without ids.npy, or JSON list "
            "of codes). Row order must match the 'before' code rows."
        ),
    )
    compare.add_argument(
        "--after-ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (one ID per line, or .json list of strings) "
            "for a positional 'after' SID file (.npy, .npz without ids.npy, or JSON list "
            "of codes). Row order must match the 'after' code rows."
        ),
    )
    compare.add_argument(
        "--json",
        action="store_true",
        help="Output comparison metrics as machine-readable JSON.",
    )
    compare.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a Markdown comparison report to PATH (use '-' for stdout).",
    )
    _add_compare_gate_args(compare)

    # `sid-doctor repair`
    repair = subparsers.add_parser(
        "repair",
        help=(
            "Append one deterministic collision-disambiguation suffix token per item "
            "(guarantees unique IDs only; does not fix semantic crowding)."
        ),
        description=(
            "Deterministically repair base semantic ID collisions by appending one "
            "0-based within-bucket suffix token (ordered by item ID, length L -> L+1). "
            "Guarantees unique IDs only; does not fix semantic crowding, the suffix "
            "token is semantically arbitrary and hard to predict from a query, and no "
            "downstream retrieval quality is claimed."
        ),
    )
    repair.add_argument(
        "file",
        type=str,
        help="Path to input semantic ID file (.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, 2-D integer .npy, or .npz with codes.npy).",
    )
    repair.add_argument(
        "--ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (plain text: one ID per line; or .json: "
            "JSON list of strings) for positional SID inputs (.npy, .npz without ids.npy, "
            "or JSON list of codes). Row order must match the code rows; rejects inputs "
            "that already carry explicit IDs."
        ),
    )
    repair.add_argument(
        "--out",
        type=str,
        required=True,
        metavar="PATH",
        help=(
            "Output JSONL path (.jsonl or .ndjson; refuses to overwrite input or "
            "existing file unless --force is passed)."
        ),
    )
    repair.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing --out file (still refuses to overwrite the input file).",
    )
    repair.add_argument(
        "--json",
        action="store_true",
        help="Output exact repair cost report as machine-readable JSON.",
    )
    repair.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a Markdown repair cost report card to PATH (use '-' for stdout).",
    )

    # `sid-doctor diff`
    diff = subparsers.add_parser(
        "diff",
        help="Diff two saved --json DiagnosticReport files (exact after - before deltas).",
    )
    diff.add_argument(
        "before",
        type=str,
        help="Path to baseline ('before') --json DiagnosticReport file.",
    )
    diff.add_argument(
        "after",
        type=str,
        help="Path to candidate ('after') --json DiagnosticReport file.",
    )
    diff.add_argument(
        "--json",
        action="store_true",
        help="Output diff report as machine-readable JSON.",
    )
    diff.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a Markdown diff report to PATH (use '-' for stdout).",
    )

    # `sid-doctor evaluate`
    evaluate = subparsers.add_parser(
        "evaluate",
        help=(
            "Collision-Corrected Evaluation (CCE; Zhang et al., arXiv:2605.25330v2) "
            "for single-target semantic-ID retrieval predictions."
        ),
        description=(
            "Clean-room implementation of Collision-Corrected Evaluation (CCE; "
            "Zhang et al., 'Faithful Evaluation of Semantic-ID Tokenizers for "
            "Generative Recommendation', arXiv:2605.25330v2, CIKM 2026) for "
            "single-target queries. Compares SID-level Hit@K/NDCG@K against "
            "item-level collision-corrected ItemHit@K/ItemNDCG@K assuming the "
            "target is uniformly likely within its unordered collision group."
        ),
    )
    evaluate.add_argument(
        "--sids",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to catalog semantic ID file (.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, 2-D integer .npy, or .npz with codes.npy).",
    )
    evaluate.add_argument(
        "--ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (plain text: one ID per line; or .json: "
            "JSON list of strings) for a positional --sids catalog (.npy, .npz without "
            "ids.npy, or JSON list of codes). Row order must match the --sids code rows; "
            "rejects catalogs with explicit IDs."
        ),
    )
    evaluate.add_argument(
        "--predictions",
        type=str,
        required=True,
        metavar="PATH",
        help=(
            "Path to JSONL/NDJSON predictions file (.jsonl, .ndjson, .jsonl.gz, or "
            ".ndjson.gz): one object per line with query_id, target (catalog item ID), "
            "and predictions (list of int SIDs)."
        ),
    )
    evaluate.add_argument(
        "--k",
        type=str,
        default="5,10",
        metavar="K1,K2,...",
        help="Comma-separated positive integer cutoffs K (default: 5,10).",
    )
    evaluate.add_argument(
        "--json",
        action="store_true",
        help="Output evaluation report as machine-readable JSON.",
    )
    evaluate.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a Markdown evaluation report to PATH (use '-' for stdout).",
    )
    _add_evaluate_gate_args(evaluate)

    # `sid-doctor trie`
    trie_cmd = subparsers.add_parser(
        "trie",
        help=(
            "Export a versioned, deterministic JSON prefix trie of unique semantic IDs "
            "for constrained decoding."
        ),
        description=(
            "Build and export a versioned, deterministic JSON prefix trie of unique "
            "semantic ID codes for portable constrained decoding across languages. "
            "Colliding items collapse to one code (run `sid-doctor repair` first if "
            "unique per-item IDs are needed)."
        ),
    )
    trie_cmd.add_argument(
        "file",
        type=str,
        help="Path to input semantic ID file (.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, 2-D integer .npy, or .npz with codes.npy).",
    )
    trie_cmd.add_argument(
        "--out",
        type=str,
        required=True,
        metavar="PATH",
        help=(
            "Output JSON path (.json; refuses to overwrite input or existing file "
            "unless --force is passed)."
        ),
    )
    trie_cmd.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing --out file (still refuses to overwrite the input file).",
    )
    trie_cmd.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable export summary (not the trie body) as JSON to stdout.",
    )

    # `sid-doctor encode`
    encode_cmd = subparsers.add_parser(
        "encode",
        help=(
            "Encode new item embeddings into base semantic IDs (no collision suffix) "
            "using exported RK-Means or PQ codebooks."
        ),
        description=(
            "Assign base semantic IDs (length L, no collision-disambiguation suffix) "
            "to new item embeddings using a versioned sid-doctor.codebooks JSON artifact. "
            "Collision counts reported are batch-only; merge with an existing catalog and "
            "run `sid-doctor audit` / `sid-doctor repair` after merging."
        ),
    )
    encode_cmd.add_argument(
        "file",
        type=str,
        help=(
            "Path to embeddings file (.json, .jsonl/.ndjson, .csv, .tsv, .json.gz, "
            ".jsonl.gz/.ndjson.gz, .csv.gz, .tsv.gz, 2-D C-contiguous numeric .npy, "
            "or .npz with embeddings.npy)."
        ),
    )
    encode_cmd.add_argument(
        "--codebooks",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to versioned codebooks JSON artifact (sid-doctor.codebooks v1).",
    )
    encode_cmd.add_argument(
        "--out",
        type=str,
        required=True,
        metavar="PATH",
        help=(
            "Output JSONL path (.jsonl or .ndjson; writes base SIDs in the same format "
            "as --export-sids; refuses to overwrite inputs or existing file unless --force)."
        ),
    )
    encode_cmd.add_argument(
        "--ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (plain text: one ID per line; or .json: "
            "JSON list of strings) for positional embedding inputs (.npy, .npz without "
            "ids.npy, matrix JSON, positional JSONL/NDJSON, numeric-only CSV/TSV). "
            "Rejects inputs that already carry explicit IDs."
        ),
    )
    encode_cmd.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing --out file (still refuses to overwrite input files).",
    )
    encode_cmd.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable encode summary as JSON to stdout.",
    )

    # `sid-doctor lookup`
    lookup_cmd = subparsers.add_parser(
        "lookup",
        help=(
            "Exact prefix lookup in a pre-computed semantic ID file by --prefix "
            "or by --item."
        ),
        description=(
            "Look up all catalog items matching an exact semantic ID prefix "
            "(via --prefix) or sharing an item's prefix (via --item). Reports "
            "exact counts, unique full codes, catalog share, and matched items "
            "sorted lexicographically by item_id. Prefix sharing reflects discrete "
            "code structure only (no semantic similarity or downstream quality claim)."
        ),
    )
    lookup_cmd.add_argument(
        "file",
        type=str,
        help="Path to semantic ID file (.json, .jsonl, .ndjson, .csv, .tsv, .json.gz, .jsonl.gz, .ndjson.gz, .csv.gz, .tsv.gz, 2-D integer .npy, or .npz with codes.npy).",
    )
    lookup_target = lookup_cmd.add_mutually_exclusive_group(required=True)
    lookup_target.add_argument(
        "--prefix",
        type=str,
        default=None,
        metavar="C0,C1,...",
        help=(
            "Comma-separated non-negative integer prefix tokens (length 1..levels, "
            "e.g. 0,1)."
        ),
    )
    lookup_target.add_argument(
        "--item",
        type=str,
        default=None,
        metavar="ITEM_ID",
        help="Catalog item ID whose prefix is queried (must exist in the SID file).",
    )
    lookup_cmd.add_argument(
        "--prefix-len",
        type=int,
        default=None,
        metavar="K",
        help=(
            "Prefix length K in [1, levels] for --item mode "
            "(default: levels - 1 if levels >= 2 else 1; only valid with --item)."
        ),
    )
    lookup_cmd.add_argument(
        "--ids",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to UTF-8 item IDs sidecar (plain text: one ID per line; or .json: "
            "JSON list of strings) for positional SID inputs (.npy, .npz without "
            "ids.npy, or list-of-codes .json). Rejects inputs that already carry explicit IDs."
        ),
    )
    lookup_cmd.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LOOKUP_LIMIT,
        metavar="N",
        help=(
            f"Maximum number of matched items to display (1..{MAX_LOOKUP_LIMIT}, "
            f"default: {DEFAULT_LOOKUP_LIMIT})."
        ),
    )
    lookup_cmd.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable lookup result as JSON to stdout.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            _validate_tokenizer_args(args.tokenizer, args.balanced)
            gate_specs = build_diagnostic_gates(
                max_collision_rate=args.max_collision_rate,
                min_health_score=args.min_health_score,
                min_codebook_utilization=args.min_codebook_utilization,
            )
            if args.export_sids is not None:
                validate_export_sids_path(args.export_sids)
            if args.export_codebooks is not None:
                validate_codebooks_output_path(
                    args.export_codebooks,
                    force=args.force,
                    flag="--export-codebooks",
                )
            report, tok_result = _run_pipeline(
                input_path=None,
                items=300,
                dim=16,
                clusters=8,
                cluster_std=0.45,
                skew=0.9,
                levels=3,
                codebook_size=12,
                max_iter=20,
                samples=500,
                temperature=0.7,
                seed=args.seed,
                balanced=args.balanced,
                tokenizer=args.tokenizer,
            )
            gate_eval = evaluate_gates(report, gate_specs) if gate_specs else None
            _emit_output(
                report,
                as_json=args.json,
                report_path=args.report,
                svg_path=args.svg,
                export_sids_path=args.export_sids,
                export_codebooks_path=args.export_codebooks,
                force=args.force,
                tok_result=tok_result,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "check":
            _validate_tokenizer_args(args.tokenizer, args.balanced)
            gate_specs = build_diagnostic_gates(
                max_collision_rate=args.max_collision_rate,
                min_health_score=args.min_health_score,
                min_codebook_utilization=args.min_codebook_utilization,
            )
            if args.export_sids is not None:
                validate_export_sids_path(args.export_sids)
            if args.export_codebooks is not None:
                validate_codebooks_output_path(
                    args.export_codebooks,
                    input_path=args.input,
                    force=args.force,
                    flag="--export-codebooks",
                )
            external_ids = load_item_ids(args.ids) if args.ids is not None else None
            if (
                external_ids is not None
                and args.input is None
                and len(external_ids) != args.items
            ):
                raise ValueError(
                    f"Item ID count mismatch: --ids provides {len(external_ids)} IDs, "
                    f"but synthetic dataset has --items={args.items}."
                )
            report, tok_result = _run_pipeline(
                input_path=args.input,
                items=args.items,
                dim=args.dim,
                clusters=args.clusters,
                cluster_std=args.cluster_std,
                skew=args.skew,
                levels=args.levels,
                codebook_size=args.codebook_size,
                max_iter=args.max_iter,
                samples=args.samples,
                temperature=args.temperature,
                seed=args.seed,
                external_ids=external_ids,
                balanced=args.balanced,
                tokenizer=args.tokenizer,
            )
            gate_eval = evaluate_gates(report, gate_specs) if gate_specs else None
            _emit_output(
                report,
                as_json=args.json,
                report_path=args.report,
                svg_path=args.svg,
                export_sids_path=args.export_sids,
                export_codebooks_path=args.export_codebooks,
                input_path=args.input,
                force=args.force,
                tok_result=tok_result,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "clinc150":
            _validate_tokenizer_args(args.tokenizer, args.balanced)
            gate_specs = build_diagnostic_gates(
                max_collision_rate=args.max_collision_rate,
                min_health_score=args.min_health_score,
                min_codebook_utilization=args.min_codebook_utilization,
            )
            if args.export_sids is not None:
                validate_export_sids_path(args.export_sids)
            if args.export_codebooks is not None:
                validate_codebooks_output_path(
                    args.export_codebooks,
                    input_path=args.input,
                    force=args.force,
                    flag="--export-codebooks",
                )
            report, tok_result = _run_clinc150_pipeline(
                split=args.split,
                dim=args.dim,
                include_bigrams=not args.unigrams_only,
                levels=args.levels,
                codebook_size=args.codebook_size,
                max_iter=args.max_iter,
                samples=args.samples,
                temperature=args.temperature,
                seed=args.seed,
                cache_dir=args.cache_dir,
                input_path=args.input,
                offline=args.offline,
                balanced=args.balanced,
                tokenizer=args.tokenizer,
            )
            gate_eval = evaluate_gates(report, gate_specs) if gate_specs else None
            _emit_output(
                report,
                as_json=args.json,
                report_path=args.report,
                svg_path=args.svg,
                export_sids_path=args.export_sids,
                export_codebooks_path=args.export_codebooks,
                input_path=args.input,
                force=args.force,
                tok_result=tok_result,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "banking77":
            _validate_tokenizer_args(args.tokenizer, args.balanced)
            gate_specs = build_diagnostic_gates(
                max_collision_rate=args.max_collision_rate,
                min_health_score=args.min_health_score,
                min_codebook_utilization=args.min_codebook_utilization,
            )
            if args.export_sids is not None:
                validate_export_sids_path(args.export_sids)
            if args.export_codebooks is not None:
                validate_codebooks_output_path(
                    args.export_codebooks,
                    input_path=args.input,
                    force=args.force,
                    flag="--export-codebooks",
                )
            report, tok_result = _run_banking77_pipeline(
                dim=args.dim,
                include_bigrams=not args.unigrams_only,
                levels=args.levels,
                codebook_size=args.codebook_size,
                max_iter=args.max_iter,
                samples=args.samples,
                temperature=args.temperature,
                seed=args.seed,
                cache_dir=args.cache_dir,
                input_path=args.input,
                offline=args.offline,
                balanced=args.balanced,
                tokenizer=args.tokenizer,
            )
            gate_eval = evaluate_gates(report, gate_specs) if gate_specs else None
            _emit_output(
                report,
                as_json=args.json,
                report_path=args.report,
                svg_path=args.svg,
                export_sids_path=args.export_sids,
                export_codebooks_path=args.export_codebooks,
                input_path=args.input,
                force=args.force,
                tok_result=tok_result,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "plan":
            plan_res = plan_codebook(
                n_items=args.items,
                levels=args.levels,
                codebook_size=args.codebook_size,
                target_collision_rate=args.target_collision_rate,
            )
            if args.json:
                print(format_plan_json(plan_res))
            else:
                print(format_plan_terminal(plan_res))
            return 0

        if args.command == "audit":
            gate_specs = build_audit_gates(
                max_collision_rate=args.max_collision_rate,
                min_codebook_utilization=args.min_codebook_utilization,
                max_uniform_invalid_rate=args.max_uniform_invalid_rate,
            )
            if args.show_collisions is not None:
                validate_show_collisions(args.show_collisions)
            t0 = time.perf_counter()
            catalog = load_sids(args.file, ids_path=args.ids)
            cb_sizes: list[int] | None = None
            if args.codebook_size is not None:
                if args.codebook_size < 1:
                    raise ValueError(
                        f"--codebook-size must be >= 1, got {args.codebook_size}."
                    )
                cb_sizes = [args.codebook_size] * catalog.levels
            elif args.codebook_sizes is not None:
                cb_sizes = _parse_codebook_sizes_arg(args.codebook_sizes)
            audit_rep = audit_sids(
                catalog,
                codebook_sizes=cb_sizes,
                show_collisions=args.show_collisions,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            audit_rep = replace(audit_rep, runtime_ms=elapsed_ms)
            gate_eval = evaluate_gates(audit_rep, gate_specs) if gate_specs else None
            _emit_text_report(
                format_audit_terminal(audit_rep),
                format_audit_markdown(audit_rep),
                format_audit_json(audit_rep, gate_evaluation=gate_eval),
                as_json=args.json,
                report_path=args.report,
                svg_text=format_audit_svg(audit_rep) if args.svg is not None else None,
                svg_path=args.svg,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "compare":
            gate_specs = build_compare_gates(
                min_prefix1_ari=args.min_prefix1_ari,
                min_full_code_ari=args.min_full_code_ari,
            )
            t0 = time.perf_counter()
            before_cat = load_sids(args.before, ids_path=args.before_ids)
            after_cat = load_sids(args.after, ids_path=args.after_ids)
            cmp_rep = compare_sids(before_cat, after_cat)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cmp_rep = replace(cmp_rep, runtime_ms=elapsed_ms)
            gate_eval = evaluate_gates(cmp_rep, gate_specs) if gate_specs else None
            _emit_text_report(
                format_compare_terminal(cmp_rep),
                format_compare_markdown(cmp_rep),
                format_compare_json(cmp_rep, gate_evaluation=gate_eval),
                as_json=args.json,
                report_path=args.report,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "repair":
            rep_report = repair_sid_file(
                args.file,
                args.out,
                force=args.force,
                ids_path=args.ids,
            )
            _emit_text_report(
                format_repair_terminal(rep_report),
                format_repair_markdown(rep_report),
                format_repair_json(rep_report),
                as_json=args.json,
                report_path=args.report,
            )
            return 0

        if args.command == "diff":
            diff_rep = diff_report_files(args.before, args.after)
            _emit_text_report(
                format_diff_terminal(diff_rep),
                format_diff_markdown(diff_rep),
                format_diff_json(diff_rep),
                as_json=args.json,
                report_path=args.report,
            )
            return 0

        if args.command == "evaluate":
            ks = parse_ks_arg(args.k)
            gate_specs = build_evaluate_gates(
                ks=ks,
                gate_k=args.gate_k,
                min_item_hit=args.min_item_hit,
                min_item_ndcg=args.min_item_ndcg,
                max_invalid_prediction_rate=args.max_invalid_prediction_rate,
            )
            eval_rep = evaluate_files(
                args.sids,
                args.predictions,
                ks=ks,
                ids_path=args.ids,
            )
            gate_eval = evaluate_gates(eval_rep, gate_specs) if gate_specs else None
            _emit_text_report(
                format_evaluate_terminal(eval_rep),
                format_evaluate_markdown(eval_rep, gate_evaluation=gate_eval),
                format_evaluate_json(eval_rep, gate_evaluation=gate_eval),
                as_json=args.json,
                report_path=args.report,
                gate_evaluation=gate_eval,
            )
            return 0 if (gate_eval is None or gate_eval.passed) else GATE_FAILURE_EXIT_CODE

        if args.command == "trie":
            trie_report = export_trie_file(
                args.file,
                args.out,
                force=args.force,
            )
            if args.json:
                print(format_trie_json(trie_report))
            else:
                print(format_trie_terminal(trie_report))
            return 0

        if args.command == "encode":
            encode_report = encode_file(
                args.file,
                args.codebooks,
                args.out,
                ids_path=args.ids,
                force=args.force,
            )
            if args.json:
                print(format_encode_json(encode_report))
            else:
                print(format_encode_terminal(encode_report))
            return 0

        if args.command == "lookup":
            validate_lookup_limit(args.limit)
            parsed_prefix: tuple[int, ...] | None = None
            if args.prefix is not None:
                if args.prefix_len is not None:
                    raise ValueError("--prefix-len is only valid with --item, not --prefix.")
                parsed_prefix = parse_prefix_arg(args.prefix)
            else:
                if args.prefix_len is not None:
                    validate_prefix_len(args.prefix_len)
            lookup_rep = lookup_file(
                args.file,
                prefix=parsed_prefix,
                item_id=args.item,
                prefix_len=args.prefix_len,
                ids_path=args.ids,
                limit=args.limit,
            )
            if args.json:
                print(format_lookup_json(lookup_rep))
            else:
                print(format_lookup_terminal(lookup_rep))
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
