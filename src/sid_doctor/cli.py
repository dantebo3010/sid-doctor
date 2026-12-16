"""Command-line interface for sid-doctor."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from . import __version__
from .data import generate_synthetic_embeddings, load_embeddings
from .diagnostics import DiagnosticReport, diagnose
from .report import format_json, format_markdown, format_terminal
from .tokenizer import RKMeansTokenizer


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
) -> DiagnosticReport:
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

    tokenizer = RKMeansTokenizer(
        levels=levels,
        codebook_size=codebook_size,
        max_iter=max_iter,
        seed=seed,
    )
    tok_result = tokenizer.fit_transform(dataset)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return diagnose(
        tok_result,
        n_samples=samples,
        temperature=temperature,
        seed=seed,
        runtime_ms=elapsed_ms,
    )


def _emit_output(
    report: DiagnosticReport,
    *,
    as_json: bool,
    report_path: str | None,
) -> None:
    if report_path is not None:
        md = format_markdown(report)
        if report_path == "-":
            print(md)
            if as_json:
                print(format_json(report))
            return
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")

    if as_json:
        print(format_json(report))
    else:
        print(format_terminal(report))
        if report_path is not None:
            print(f"\nMarkdown report card written to: {report_path}")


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
    demo.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")
    demo.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write a shareable Markdown report card to PATH (use '-' for stdout).",
    )

    # `sid-doctor check`
    check = subparsers.add_parser(
        "check",
        help="Diagnose semantic IDs from a JSON/CSV embeddings file or synthetic data.",
    )
    check.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to .json or .csv embeddings file (omit to use synthetic data).",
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
        "--levels", type=int, default=3, help="Number of RK-Means levels (default: 3)."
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            report = _run_pipeline(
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
            )
            _emit_output(report, as_json=args.json, report_path=args.report)
            return 0

        if args.command == "check":
            report = _run_pipeline(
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
            )
            _emit_output(report, as_json=args.json, report_path=args.report)
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
