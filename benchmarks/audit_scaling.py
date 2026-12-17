#!/usr/bin/env python3
"""Measured CPU scaling benchmark for sid-doctor's semantic-ID audit pipeline.

Generates deterministic synthetic semantic-ID catalogs into a temporary CSV file
(never committed), then measures ``sid_doctor.sidfiles.load_sids`` and
``sid_doctor.audit.audit_sids`` wall-clock time separately across repeats and
reports medians (stdlib only; no external dependencies).

Usage:
    PYTHONPATH=src python3 benchmarks/audit_scaling.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# Allow running either with PYTHONPATH=src or directly from the repository root.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from sid_doctor.audit import audit_sids
from sid_doctor.sidfiles import load_sids

DEFAULT_NS = (10_000, 100_000, 500_000, 1_000_000)
DEFAULT_LEVELS = 3
DEFAULT_CODEBOOK_SIZE = 128
DEFAULT_ACTIVE_CODEBOOK_SIZE = 120
DEFAULT_SKEW_EXPONENT = 1.35
DEFAULT_REPEATS = 3
DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path("benchmarks") / "results" / "audit_scaling.json"


@dataclass(frozen=True)
class AuditBenchmarkConfig:
    """Single semantic-ID audit scaling benchmark configuration."""

    n: int
    levels: int = DEFAULT_LEVELS
    codebook_size: int = DEFAULT_CODEBOOK_SIZE
    active_codebook_size: int = DEFAULT_ACTIVE_CODEBOOK_SIZE
    skew_exponent: float = DEFAULT_SKEW_EXPONENT
    repeats: int = DEFAULT_REPEATS
    seed: int = DEFAULT_SEED


def build_configs(
    ns: Sequence[int] = DEFAULT_NS,
    levels: int = DEFAULT_LEVELS,
    codebook_size: int = DEFAULT_CODEBOOK_SIZE,
    active_codebook_size: int = DEFAULT_ACTIVE_CODEBOOK_SIZE,
    skew_exponent: float = DEFAULT_SKEW_EXPONENT,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> list[AuditBenchmarkConfig]:
    """Build the ordered list of audit benchmark configurations."""
    return [
        AuditBenchmarkConfig(
            n=n,
            levels=levels,
            codebook_size=codebook_size,
            active_codebook_size=active_codebook_size,
            skew_exponent=skew_exponent,
            repeats=repeats,
            seed=seed,
        )
        for n in ns
    ]


def write_synthetic_sid_csv(
    path: Path,
    *,
    n_items: int,
    levels: int,
    active_codebook_size: int,
    skew_exponent: float,
    seed: int,
) -> int:
    """Write a deterministic skewed synthetic SID catalog as CSV and return byte size.

    Each level token is drawn independently via ``int(active_k * (u ** skew_exponent))``
    with ``u ~ Uniform(0, 1)``. Choosing ``active_codebook_size < codebook_size``
    exercises dead-code detection while ``skew_exponent > 1`` creates head-heavy
    prefix imbalance and multi-item collision buckets.
    """
    rng = random.Random(seed)
    header = "id," + ",".join(f"l{lvl}" for lvl in range(levels)) + "\n"
    level_range = range(levels)

    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(header)
        for idx in range(n_items):
            tokens = ",".join(
                str(int(active_codebook_size * (rng.random() ** skew_exponent)))
                for _ in level_range
            )
            handle.write(f"item_{idx},{tokens}\n")

    return path.stat().st_size


def run_single_config(cfg: AuditBenchmarkConfig) -> dict[str, Any]:
    """Generate a temporary synthetic CSV catalog and time load + audit over repeats."""
    codebook_sizes = [cfg.codebook_size] * cfg.levels
    load_runs: list[float] = []
    audit_runs: list[float] = []
    report_summary: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="sid_doctor_audit_bench_") as tmpdir:
        csv_path = Path(tmpdir) / f"synthetic_sids_{cfg.n}.csv"
        csv_size_bytes = write_synthetic_sid_csv(
            csv_path,
            n_items=cfg.n,
            levels=cfg.levels,
            active_codebook_size=cfg.active_codebook_size,
            skew_exponent=cfg.skew_exponent,
            seed=cfg.seed,
        )

        for _ in range(cfg.repeats):
            gc.collect()

            t0 = time.perf_counter()
            catalog = load_sids(csv_path)
            load_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            report = audit_sids(catalog, codebook_sizes=codebook_sizes)
            audit_s = time.perf_counter() - t1

            load_runs.append(load_s)
            audit_runs.append(audit_s)

            if not report_summary:
                report_summary = {
                    "unique_base_codes": report.unique_base_codes,
                    "collision_count": report.collision_count,
                    "collision_rate": round(report.collision_rate, 6),
                    "colliding_item_rate": round(report.colliding_item_rate, 6),
                    "max_bucket_size": report.max_bucket_size,
                    "mean_codebook_utilization": round(
                        report.mean_codebook_utilization, 6
                    ),
                    "level0_imbalance": round(report.per_prefix[0].imbalance, 4),
                }

            del report
            del catalog

        gc.collect()

    load_median = statistics.median(load_runs)
    audit_median = statistics.median(audit_runs)
    total_runs = [l + a for l, a in zip(load_runs, audit_runs)]
    total_median = statistics.median(total_runs)

    return {
        "n": cfg.n,
        "L": cfg.levels,
        "K": cfg.codebook_size,
        "active_K": cfg.active_codebook_size,
        "skew_exponent": cfg.skew_exponent,
        "seed": cfg.seed,
        "repeats": cfg.repeats,
        "csv_size_bytes": csv_size_bytes,
        "load_median_seconds": round(load_median, 4),
        "load_min_seconds": round(min(load_runs), 4),
        "load_max_seconds": round(max(load_runs), 4),
        "load_seconds_runs": [round(x, 4) for x in load_runs],
        "audit_median_seconds": round(audit_median, 4),
        "audit_min_seconds": round(min(audit_runs), 4),
        "audit_max_seconds": round(max(audit_runs), 4),
        "audit_seconds_runs": [round(x, 4) for x in audit_runs],
        "total_median_seconds": round(total_median, 4),
        "audit_items_per_second": round(
            cfg.n / audit_median if audit_median > 0.0 else 0.0, 1
        ),
        **report_summary,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def run_benchmark(configs: Sequence[AuditBenchmarkConfig]) -> dict[str, Any]:
    """Run all audit scaling benchmark configurations and return a JSON payload."""
    results = [run_single_config(cfg) for cfg in configs]
    return {
        "benchmark": "audit_scaling",
        "code_paths": {
            "load": "sid_doctor.sidfiles.load_sids (CSV)",
            "audit": "sid_doctor.audit.audit_sids",
        },
        "timing_scope": (
            "Separate wall-clock timings for CSV load_sids and in-memory audit_sids "
            "(excludes temporary synthetic CSV generation); median over repeats"
        ),
        "data_generator": {
            "function": "benchmarks.audit_scaling.write_synthetic_sid_csv",
            "format": "csv",
            "distribution": "int(active_K * (u ** skew_exponent)), u ~ Uniform(0, 1)",
            "synthetic": True,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "results": results,
        "skipped": [],
    }


def format_table(results: Sequence[dict[str, Any]]) -> str:
    """Format audit scaling result rows as a plain-text table."""
    header = (
        f"{'n':>9}  {'L':>2}  {'K':>3}  {'rep':>3}  "
        f"{'coll_rate':>9}  {'max_bkt':>7}  "
        f"{'load_med_s':>10}  {'audit_med_s':>11}  {'audit_it/s':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for row in results:
        lines.append(
            f"{row['n']:>9,}  {row['L']:>2}  {row['K']:>3}  {row['repeats']:>3}  "
            f"{row['collision_rate']:>9.4f}  {row['max_bucket_size']:>7}  "
            f"{row['load_median_seconds']:>10.4f}  "
            f"{row['audit_median_seconds']:>11.4f}  "
            f"{row['audit_items_per_second']:>10,.1f}"
        )
    return "\n".join(lines)


def _parse_int_list(raw: str, name: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must be a non-empty comma-separated list of integers.")
    values = [int(p) for p in parts]
    if any(v < 1 for v in values):
        raise ValueError(f"All values in {name} must be >= 1.")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audit_scaling.py",
        description=(
            "Time sid-doctor's CSV load_sids and audit_sids on deterministic "
            "synthetic semantic-ID catalogs across catalog sizes."
        ),
    )
    parser.add_argument(
        "--ns",
        type=str,
        default=",".join(str(x) for x in DEFAULT_NS),
        help="Comma-separated item counts n (default: 10000,100000,500000,1000000).",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=DEFAULT_LEVELS,
        help=f"Number of SID levels L (default: {DEFAULT_LEVELS}).",
    )
    parser.add_argument(
        "--codebook-size",
        type=int,
        default=DEFAULT_CODEBOOK_SIZE,
        help=f"Declared codebook size K per level (default: {DEFAULT_CODEBOOK_SIZE}).",
    )
    parser.add_argument(
        "--active-codebook-size",
        type=int,
        default=DEFAULT_ACTIVE_CODEBOOK_SIZE,
        help=(
            "Active token range per level <= K to exercise dead-code detection "
            f"(default: {DEFAULT_ACTIVE_CODEBOOK_SIZE})."
        ),
    )
    parser.add_argument(
        "--skew-exponent",
        type=float,
        default=DEFAULT_SKEW_EXPONENT,
        help=(
            "Power-law skew exponent > 0 for synthetic token sampling "
            f"(default: {DEFAULT_SKEW_EXPONENT})."
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Timed repeats per size for median calculation (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic RNG seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write JSON results (default: {DEFAULT_OUTPUT}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        ns = _parse_int_list(args.ns, "ns")
        if args.levels < 1:
            raise ValueError("levels must be >= 1.")
        if args.codebook_size < 1:
            raise ValueError("codebook-size must be >= 1.")
        if args.active_codebook_size < 1 or args.active_codebook_size > args.codebook_size:
            raise ValueError("active-codebook-size must be in [1, codebook-size].")
        if args.skew_exponent <= 0.0:
            raise ValueError("skew-exponent must be > 0.")
        if args.repeats < 1:
            raise ValueError("repeats must be >= 1.")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    configs = build_configs(
        ns=ns,
        levels=args.levels,
        codebook_size=args.codebook_size,
        active_codebook_size=args.active_codebook_size,
        skew_exponent=args.skew_exponent,
        repeats=args.repeats,
        seed=args.seed,
    )

    payload = run_benchmark(configs)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("Semantic-ID Audit Scaling Benchmark (CPU-only, pure Python, synthetic CSV)")
    print(f"Platform: {payload['environment']['platform']}")
    print(f"Python:   {payload['environment']['python_version']}")
    print()
    print(format_table(payload["results"]))
    print()
    print(f"Wrote JSON results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
