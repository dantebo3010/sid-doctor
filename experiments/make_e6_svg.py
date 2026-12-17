#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E6 JSON output.

Usage:
    python3 experiments/make_e6_svg.py \
        --input experiments/results/e6_clinc150_proxy.json \
        --output examples/e6-cce-inflation.svg
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e6_clinc150_proxy.json"
DEFAULT_OUTPUT = Path("examples") / "e6-cce-inflation.svg"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def render_e6_svg(data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from an E6 results JSON dict.

    Plots rkmeans_constrained catalog pre-suffix collision rate (0.00-1.00)
    versus ndcg_inflation_ratio@K_eval (0-based linear axis) across all
    codebook sizes K in the JSON, with +/-1 seed std error bars and exact
    numeric summary table.
    """
    cfg = data["config"]
    hyp = data["hypothesis"]
    prov = data.get("provenance") or {}

    primary_method = str(hyp.get("primary_method", "rkmeans_constrained"))
    primary_k = int(hyp.get("primary_k", cfg.get("primary_k", 10)))
    primary_k_str = str(primary_k)

    levels = int(cfg["levels"])
    codebook_sizes = [int(k) for k in cfg["codebook_sizes"]]
    seeds = list(cfg["seeds"])
    n_seeds = len(seeds)
    n_catalog = int(cfg["n_catalog_items"])
    n_queries = int(cfg["n_queries"])
    dim = int(cfg["dim"])

    agg_method = data["aggregates"][primary_method]
    spearman_info = data["spearman"][primary_method]
    spearman_rho = spearman_info.get("spearman_rho")

    c1 = hyp["conjunct_1_non_trivial_retrieval"]
    c2 = hyp["conjunct_2_monotonic_inflation_tracking"]
    c3 = hyp["conjunct_3_substantial_inflation_gap"]

    supported = bool(hyp["supported"])
    status_label = str(hyp["status"]).upper()
    badge_fg = "#059669" if supported else "#b45309"
    badge_bg = "#ecfdf5" if supported else "#fffbeb"

    points: list[dict[str, Any]] = []
    n_defined_total = 0
    max_invalid_mean = 0.0
    max_y_extent = 1.0
    for k_val in codebook_sizes:
        k_str = str(k_val)
        entry = agg_method[k_str]
        coll = entry["catalog_diagnostics"]["pre_suffix_collision_rate"]
        pk = entry["per_k"][primary_k_str]
        infl = pk["ndcg_inflation_ratio"]
        sid_ndcg = pk["sid_ndcg"]
        item_ndcg = pk["item_ndcg"]
        inv = pk["invalid_prediction_rate"]

        n_defined_total += int(pk.get("ndcg_inflation_ratio_n_defined", 0))
        max_invalid_mean = max(max_invalid_mean, float(inv["mean"]))

        infl_mean = float(infl["mean"])
        infl_std = float(infl["std"])
        max_y_extent = max(max_y_extent, infl_mean + infl_std, float(infl.get("max", infl_mean)))

        points.append(
            {
                "k": k_val,
                "space": k_val**levels,
                "coll_mean": float(coll["mean"]),
                "coll_std": float(coll["std"]),
                "infl_mean": infl_mean,
                "infl_std": infl_std,
                "sid_ndcg_mean": float(sid_ndcg["mean"]),
                "item_ndcg_mean": float(item_ndcg["mean"]),
            }
        )

    total_seed_k = len(codebook_sizes) * n_seeds
    y_max = max(10.0, float(math.ceil(max_y_extent / 2.0) * 2))

    # Plot coordinate system (left panel)
    plot_left = 74.0
    plot_right = 428.0
    plot_w = plot_right - plot_left
    plot_top = 152.0
    plot_bottom = 356.0
    plot_h = plot_bottom - plot_top

    def x_px(rate: float) -> float:
        return plot_left + _clamp01(rate) * plot_w

    def y_px(ratio: float) -> float:
        clamped = max(0.0, min(y_max, ratio))
        return plot_bottom - (clamped / y_max) * plot_h

    esc = html.escape
    k_list_str = ",".join(str(k) for k in codebook_sizes)
    title = "sid-doctor E6 | CCE Inflation vs. Catalog Collisions (CLINC150)"
    subtitle = (
        f"{primary_method} (L={levels}, K∈{{{k_list_str}}}) · "
        f"N={n_catalog} prototypes, {n_queries:,} test queries · "
        f"dim={dim} hashed TF-IDF"
    )

    rho_str = f"{float(spearman_rho):.4f}" if spearman_rho is not None else "n/a"
    rho_thresh = float(c2["min_spearman_rho_threshold"])
    infl_gap = float(c3["inflation_gap"])
    infl_gap_thresh = float(c3["min_inflation_gap_threshold"])
    low_k = int(c3["low_capacity_k"])
    high_k = int(c3["high_capacity_k"])

    # Build gridlines and axes for scatter/line plot
    plot_svg_lines: list[str] = []

    # Y-axis gridlines (5 intervals from 0 to y_max)
    y_step = y_max / 5.0
    for idx in range(6):
        val = idx * y_step
        yp = y_px(val)
        plot_svg_lines.append(
            f'    <line x1="{plot_left:.1f}" y1="{yp:.1f}" x2="{plot_right:.1f}" y2="{yp:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        plot_svg_lines.append(
            f'    <text x="{plot_left - 8:.1f}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="10">{val:.0f}×</text>'
        )

    # X-axis gridlines (0.00 to 1.00)
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        xp = x_px(tick)
        plot_svg_lines.append(
            f'    <line x1="{xp:.1f}" y1="{plot_top:.1f}" x2="{xp:.1f}" y2="{plot_bottom:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        plot_svg_lines.append(
            f'    <text x="{xp:.1f}" y="{plot_bottom + 15:.1f}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{tick:.2f}</text>'
        )

    # Axes spines
    plot_svg_lines.append(
        f'    <line x1="{plot_left:.1f}" y1="{plot_bottom:.1f}" x2="{plot_right:.1f}" y2="{plot_bottom:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2"/>'
    )
    plot_svg_lines.append(
        f'    <line x1="{plot_left:.1f}" y1="{plot_top:.1f}" x2="{plot_left:.1f}" y2="{plot_bottom:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2"/>'
    )

    # 1.0x reference line (no inflation)
    y_ref = y_px(1.0)
    plot_svg_lines.append(
        f'    <line x1="{plot_left:.1f}" y1="{y_ref:.1f}" x2="{plot_right:.1f}" y2="{y_ref:.1f}" '
        f'stroke="#0f766e" stroke-width="1.1" stroke-dasharray="5,4"/>'
    )
    plot_svg_lines.append(
        f'    <text x="{plot_right - 4:.1f}" y="{y_ref - 4:.1f}" text-anchor="end" '
        f'fill="#0f766e" font-size="9.5" font-weight="600">1.0× (no inflation)</text>'
    )

    # Polyline connecting K points in codebook_sizes order
    poly_coords = " ".join(f"{x_px(p['coll_mean']):.1f},{y_px(p['infl_mean']):.1f}" for p in points)
    plot_svg_lines.append(
        f'    <polyline points="{poly_coords}" fill="none" stroke="#4f46e5" stroke-width="2.2"/>'
    )

    # Error bars (+/-1 std), dots, and non-overlapping K labels
    for idx, p in enumerate(points):
        cx = x_px(p["coll_mean"])
        cy = y_px(p["infl_mean"])

        # Horizontal +/-1 std error bar (collision rate)
        if p["coll_std"] > 0.0:
            x_lo = x_px(p["coll_mean"] - p["coll_std"])
            x_hi = x_px(p["coll_mean"] + p["coll_std"])
            plot_svg_lines.append(
                f'    <line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" '
                f'stroke="#6366f1" stroke-width="1.4"/>'
            )
            plot_svg_lines.append(
                f'    <line x1="{x_lo:.1f}" y1="{cy - 3:.1f}" x2="{x_lo:.1f}" y2="{cy + 3:.1f}" '
                f'stroke="#6366f1" stroke-width="1.2"/>'
            )
            plot_svg_lines.append(
                f'    <line x1="{x_hi:.1f}" y1="{cy - 3:.1f}" x2="{x_hi:.1f}" y2="{cy + 3:.1f}" '
                f'stroke="#6366f1" stroke-width="1.2"/>'
            )

        # Vertical +/-1 std error bar (inflation ratio)
        if p["infl_std"] > 0.0:
            y_lo = y_px(p["infl_mean"] - p["infl_std"])
            y_hi = y_px(p["infl_mean"] + p["infl_std"])
            plot_svg_lines.append(
                f'    <line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" '
                f'stroke="#6366f1" stroke-width="1.4"/>'
            )
            plot_svg_lines.append(
                f'    <line x1="{cx - 3:.1f}" y1="{y_hi:.1f}" x2="{cx + 3:.1f}" y2="{y_hi:.1f}" '
                f'stroke="#6366f1" stroke-width="1.2"/>'
            )
            plot_svg_lines.append(
                f'    <line x1="{cx - 3:.1f}" y1="{y_lo:.1f}" x2="{cx + 3:.1f}" y2="{y_lo:.1f}" '
                f'stroke="#6366f1" stroke-width="1.2"/>'
            )

        plot_svg_lines.append(
            f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="#4f46e5" stroke="#ffffff" stroke-width="1.5"/>'
        )

        # Deterministic label placement avoiding right edge and neighbors
        if cx > plot_right - 36.0:
            lx, ly, anchor = cx - 9.0, cy + 4.0, "end"
        elif idx == 1:
            lx, ly, anchor = cx + 9.0, cy - 5.0, "start"
        elif idx == 2:
            lx, ly, anchor = cx + 8.0, cy - 8.0, "start"
        else:
            lx, ly, anchor = cx, cy - 11.0, "middle"

        plot_svg_lines.append(
            f'    <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
            f'fill="#1e1b4b" font-size="10.5" font-weight="700">K={p["k"]}</text>'
        )

    # Right panel table rows
    table_rows_svg: list[str] = []
    ty = 184
    for p in points:
        table_rows_svg.append(
            f'    <text x="482" y="{ty}" fill="#0f172a" font-size="11" font-weight="700">'
            f'K={p["k"]} ({p["space"]})</text>'
        )
        table_rows_svg.append(
            f'    <text x="634" y="{ty}" text-anchor="end" fill="#334155" font-size="11">'
            f'{p["coll_mean"]:.4f} ± {p["coll_std"]:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="704" y="{ty}" text-anchor="end" fill="#334155" font-size="11">'
            f'{p["sid_ndcg_mean"]:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="774" y="{ty}" text-anchor="end" fill="#334155" font-size="11">'
            f'{p["item_ndcg_mean"]:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="884" y="{ty}" text-anchor="end" fill="#1e1b4b" font-size="11" font-weight="700">'
            f'{p["infl_mean"]:.4f} ± {p["infl_std"]:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <line x1="482" y1="{ty + 7}" x2="884" y2="{ty + 7}" stroke="#f1f5f9"/>'
        )
        ty += 25

    # Honest caption and footer
    caption_text = (
        f"CLINC150 proxy · dim={dim} hashed TF-IDF · zero-parameter centroid scorer (not seq2seq) · "
        f"N={n_catalog} intent prototypes, {n_queries} held-out test queries · preregistered {status_label}."
    )
    runtime_s = float(data["total_runtime_ms"]) / 1000.0
    sha_short = str(prov.get("sha256", ""))[:12]
    footer_left = f"Measured offline CPU run ({runtime_s:.1f} s) · CLINC150 (CC BY 3.0)"
    if sha_short:
        footer_left += f" · sha256:{sha_short}..."
    footer_right = "No novelty or downstream retrieval quality claim"

    c1_k = int(c1["capacity_k"])
    c1_hit = float(c1[f"rkmeans_constrained_mean_item_hit_at_{primary_k}"])
    c1_maj = float(c1[f"majority_bucket_mean_item_hit_at_{primary_k}"])
    c1_margin = float(c1["margin_over_majority_bucket"])
    c1_margin_thresh = float(c1["min_margin_threshold"])

    desc_points = "; ".join(
        f"K={p['k']}: collision {p['coll_mean']:.4f}, inflation {p['infl_mean']:.4f}x"
        for p in points
    )

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 468" width="920" height="468" role="img" aria-labelledby="e6-title e6-desc">',
            f'  <title id="e6-title">{esc(title)}</title>',
            f'  <desc id="e6-desc">Experiment E6 preregistered verdict: {esc(status_label)}. '
            f'{esc(primary_method)} across K in {{{esc(k_list_str)}}}: {esc(desc_points)}. '
            f'Spearman rho {esc(rho_str)}. CLINC150 proxy, hashed TF-IDF, zero-parameter centroid scorer not seq2seq, '
            f'N={n_catalog} intent prototypes, {n_queries} held-out test queries.</desc>',
            "  <defs>",
            '    <linearGradient id="e6hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="920" height="468" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="920" height="78" rx="14" fill="url(#e6hdr)"/>',
            '  <rect x="0" y="62" width="920" height="16" fill="url(#e6hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="33" fill="#ffffff" font-size="15.5" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="56" fill="#cbd5e1" font-size="11.2" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="696" y="15" width="200" height="48" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="796" y="34" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">PREREGISTERED: {esc(status_label)}</text>',
            f'    <text x="796" y="52" text-anchor="middle" fill="{badge_fg}" font-size="11.5" font-weight="700">Spearman ρ = {esc(rho_str)} (≥{rho_thresh:.2f})</text>',
            "",
            "    <!-- Left Panel: Collision Rate vs. NDCG Inflation Ratio -->",
            '    <rect x="20" y="94" width="430" height="314" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="36" y="117" fill="#0f172a" font-size="13.5" font-weight="700">Collision Rate vs. NDCG Inflation@{primary_k}</text>',
            f'    <text x="36" y="134" fill="#64748b" font-size="11">{esc(primary_method)} · mean ± 1 std across {n_seeds} seeds (0-based axes)</text>',
            *plot_svg_lines,
            '    <rect x="86" y="160" width="166" height="40" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
            f'    <text x="96" y="176" fill="#1e1b4b" font-size="10.5" font-weight="700">Spearman ρ = {esc(rho_str)}</text>',
            f'    <text x="96" y="192" fill="#475569" font-size="10">Gap (K={low_k} − K={high_k}): +{infl_gap:.2f}×</text>',
            '    <text x="251" y="392" text-anchor="middle" fill="#334155" font-size="11" font-weight="600">Catalog Pre-Suffix Collision Rate</text>',
            f'    <text x="34" y="254" text-anchor="middle" fill="#334155" font-size="11" font-weight="600" transform="rotate(-90 34 254)">ndcg_inflation_ratio@{primary_k}</text>',
            "",
            "    <!-- Right Panel: Exact Summary Table & Preregistered Verdict -->",
            '    <rect x="466" y="94" width="434" height="314" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="482" y="117" fill="#0f172a" font-size="13.5" font-weight="700">{esc(primary_method)} Summary (K_eval = {primary_k})</text>',
            f'    <text x="482" y="134" fill="#64748b" font-size="11">Mean ± std across {n_seeds} seeds · max invalid@{primary_k} = {max_invalid_mean:.4f}</text>',
            f'    <text x="482" y="158" fill="#64748b" font-size="10" font-weight="700">K (K^{levels})</text>',
            '    <text x="634" y="158" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">Collision</text>',
            '    <text x="704" y="158" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">SID NDCG</text>',
            '    <text x="774" y="158" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">Item NDCG</text>',
            '    <text x="884" y="158" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">Inflation</text>',
            '    <line x1="482" y1="164" x2="884" y2="164" stroke="#cbd5e1"/>',
            *table_rows_svg,
            f'    <rect x="482" y="310" width="402" height="84" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="494" y="328" fill="{badge_fg}" font-size="11" font-weight="800">Preregistered Check ({esc(status_label)})</text>',
            f'    <text x="494" y="345" fill="#334155" font-size="10.3">C1: K={c1_k} item_hit@{primary_k} = {c1_hit:.4f} vs majority {c1_maj:.4f} (+{c1_margin:.4f} ≥ {c1_margin_thresh:.2f})</text>',
            f'    <text x="494" y="362" fill="#334155" font-size="10.3">C2: {n_defined_total}/{total_seed_k} defined · Spearman ρ = {esc(rho_str)} (≥ {rho_thresh:.2f})</text>',
            f'    <text x="494" y="379" fill="#334155" font-size="10.3">C3: Inflation gap (K={low_k} − K={high_k}) = {infl_gap:.4f}× (≥ {infl_gap_thresh:.2f}×)</text>',
            "",
            f'    <text x="24" y="428" fill="#334155" font-size="9.8" font-weight="600">{esc(caption_text)}</text>',
            f'    <text x="24" y="449" fill="#64748b" font-size="10.2">{esc(footer_left)}</text>',
            f'    <text x="896" y="449" text-anchor="end" fill="#64748b" font-size="10.2">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e6_svg.py",
        description="Generate E6 shareable SVG strictly from real E6 JSON results.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E6 JSON results (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write SVG file (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"error: E6 JSON not found: {in_path}", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e6_svg(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E6 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
