#!/usr/bin/env python3
"""Run preregistered experiment E2: under-convergence / bad minima vs. partition ambiguity.

Usage:
    PYTHONPATH=src python3 experiments/run_e2.py --offline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from sid_doctor.clinc150 import DEFAULT_CACHE_DIR, load_clinc150_catalog
from sid_doctor.stability import run_e2_experiment

DEFAULT_OUTPUT = Path("experiments") / "results" / "e2_clinc150_val.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e2.py",
        description=(
            "Run preregistered E2 experiment (FIRST vs BEST4 vs LONG) "
            "on CLINC150 val using RK-Means."
        ),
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
        "--groups",
        type=int,
        default=5,
        help="Number of independent restart groups (default: 5).",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=4,
        help="Restarts per group (default: 4).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=100,
        help="Seed stride between groups (default: 100).",
    )
    parser.add_argument(
        "--base-max-iter",
        type=int,
        default=20,
        help="Max Lloyd iterations for FIRST and BEST4 restarts (default: 20).",
    )
    parser.add_argument(
        "--long-max-iter",
        type=int,
        default=100,
        help="Max Lloyd iterations for LONG condition (default: 100).",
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
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-run progress lines.",
    )
    return parser


def _print_summary(result: dict) -> None:
    cfg = result["config"]
    hyp = result["hypothesis"]
    print(
        f"E2 complete | source={cfg['source']} | N={cfg['n_items']} | "
        f"dim={cfg['dim']} | RK-Means L={cfg['levels']} K={cfg['codebook_size']} | "
        f"groups={cfg['n_groups']}x{cfg['restarts_per_group']} "
        f"(base_iter={cfg['base_max_iter']}, long_iter={cfg['long_max_iter']}) | "
        f"runtime={result['total_runtime_ms'] / 1000.0:.1f} s"
    )
    print(f"Hypothesis verdict: {hyp['status'].upper()}")
    print(
        f"  MSE (BEST4 vs FIRST): {hyp['best4_mean_final_mse']:.6f} vs "
        f"{hyp['first_mean_final_mse']:.6f} "
        f"(delta={hyp['mse_delta_best4_minus_first']:+.6f}, improved={hyp['mse_improved']})"
    )
    print(
        f"  Prefix-1 ARI (BEST4 vs FIRST): {hyp['best4_mean_prefix1_ari']:.4f} vs "
        f"{hyp['first_mean_prefix1_ari']:.4f} "
        f"(gain={hyp['prefix1_ari_gain_best4_minus_first']:+.4f}, "
        f">= {hyp['prefix1_ari_gain_threshold']:.2f}: {hyp['ari_gain_meets_threshold']})"
    )
    print(f"  Interpretation: {hyp['interpretation']}")

    selected = [
        f"g{g['group']}:{g['selected_best4_seed']}({g['selected_best4_mse']:.5f})"
        for g in result["groups"]
    ]
    print("  Selected BEST4 seeds: " + ", ".join(selected))

    for cond_name in ("first", "best4", "long"):
        cond = result["conditions"][cond_name]
        ms = cond["metrics_summary"]
        ari = cond["stability_ari"]
        mse = ms["final_reconstruction_mse"]
        uniq = ms["uniqueness"]
        print(
            f"  [{cond_name.upper():5s}] MSE={mse['mean']:.6f}±{mse['std']:.6f} | "
            f"uniq={uniq['mean']:.4f}±{uniq['std']:.4f} | "
            f"ARI(P1/P2/Full)="
            f"{ari['prefix_1']['summary']['mean']:.4f}/"
            f"{ari['prefix_2']['summary']['mean']:.4f}/"
            f"{ari['full_base']['summary']['mean']:.4f}"
        )

    ss = result["same_seed_first_vs_long"]
    print(
        f"  [SAME-SEED FIRST vs LONG] "
        f"P1 ARI={ss['prefix_1']['summary']['mean']:.4f}±{ss['prefix_1']['summary']['std']:.4f} | "
        f"Full ARI={ss['full_base']['summary']['mean']:.4f}±{ss['full_base']['summary']['std']:.4f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        catalog = load_clinc150_catalog(
            split=args.split,
            dim=args.dim,
            include_bigrams=True,
            cache_dir=args.cache_dir,
            input_path=args.input,
            offline=args.offline,
        )
        progress_cb = None if args.quiet else (lambda msg: print(msg, flush=True))
        result = run_e2_experiment(
            catalog.dataset,
            levels=args.levels,
            codebook_size=args.codebook_size,
            n_groups=args.groups,
            restarts_per_group=args.restarts,
            group_seed_stride=args.stride,
            base_max_iter=args.base_max_iter,
            long_max_iter=args.long_max_iter,
            provenance=catalog.provenance.to_dict(),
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
