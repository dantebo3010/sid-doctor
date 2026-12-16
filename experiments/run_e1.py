#!/usr/bin/env python3
"""Run preregistered experiment E1: aggregate SID diagnostic stability vs. assignment churn.

Usage:
    PYTHONPATH=src python3 experiments/run_e1.py --offline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from sid_doctor.clinc150 import DEFAULT_CACHE_DIR, load_clinc150_catalog
from sid_doctor.stability import run_e1_experiment

DEFAULT_OUTPUT = Path("experiments") / "results" / "e1_clinc150_val.json"


def _parse_seeds(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("seeds must be a non-empty comma-separated list of integers.")
    return [int(p) for p in parts]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e1.py",
        description="Run preregistered E1 seed-stability experiment on CLINC150 val.",
    )
    parser.add_argument("--split", type=str, default="val", help="CLINC150 split (default: val).")
    parser.add_argument("--dim", type=int, default=64, help="Hashed TF-IDF dim (default: 64).")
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
        default=str(DEFAULT_CACHE_DIR),
        help=f"CLINC150 cache directory (default: {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Optional local path to CLINC150 data_full.json.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached or --input data_full.json without network requests.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write raw JSON results (default: {DEFAULT_OUTPUT}).",
    )
    return parser


def _print_summary(result: dict) -> None:
    cfg = result["config"]
    hyp = result["hypothesis"]
    print(
        f"E1 complete | source={cfg['source']} | N={cfg['n_items']} | "
        f"dim={cfg['dim']} | L={cfg['levels']} | K={cfg['codebook_size']} | "
        f"seeds={cfg['seeds']} | runtime={result['total_runtime_ms']:.1f} ms"
    )
    print(f"Hypothesis verdict: {hyp['status'].upper()}")
    print(
        f"  RK-Means uniqueness range: {hyp['rkmeans_uniqueness_range']:.6f} "
        f"(< {hyp['uniqueness_range_threshold']:.2f}: {hyp['uniqueness_stable']})"
    )
    print(
        f"  RK-Means ARI drop (P1 -> full): {hyp['rkmeans_mean_prefix1_ari']:.4f} -> "
        f"{hyp['rkmeans_mean_full_code_ari']:.4f} "
        f"(drop={hyp['ari_drop_prefix1_to_full']:.4f}, "
        f">= {hyp['ari_drop_threshold']:.2f}: {hyp['ari_drops_at_least_threshold']})"
    )
    for tok_name, tok_data in result["tokenizers"].items():
        ms = tok_data["metrics_summary"]
        ari = tok_data["stability_ari"]
        mse = ms["final_reconstruction_mse"]
        mse_str = f"{mse['mean']:.4f}" if mse is not None else "null"
        print(
            f"  [{tok_name:7s}] uniq={ms['uniqueness']['mean']:.4f} "
            f"(range {ms['uniqueness']['range']:.4f}) | "
            f"coll={ms['pre_suffix_collision_rate']['mean']:.4f} | "
            f"util={ms['mean_codebook_utilization']['mean']:.4f} | "
            f"H0={ms['level0_normalized_entropy']['mean']:.4f} | "
            f"MSE={mse_str} | "
            f"ARI(P1/P2/Full)="
            f"{ari['prefix_1']['summary']['mean']:.4f}/"
            f"{ari['prefix_2']['summary']['mean']:.4f}/"
            f"{ari['full_base']['summary']['mean']:.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = _parse_seeds(args.seeds)
        catalog = load_clinc150_catalog(
            split=args.split,
            dim=args.dim,
            include_bigrams=True,
            cache_dir=args.cache_dir,
            input_path=args.input,
            offline=args.offline,
        )
        result = run_e1_experiment(
            catalog.dataset,
            levels=args.levels,
            codebook_size=args.codebook_size,
            max_iter=args.max_iter,
            seeds=seeds,
            provenance=catalog.provenance.to_dict(),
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
