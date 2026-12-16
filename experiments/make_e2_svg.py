#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E2 JSON output.

Usage:
    python3 experiments/make_e2_svg.py \
        --input experiments/results/e2_clinc150_val.json \
        --output examples/e2-partition-ambiguity.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e2_clinc150_val.json"
DEFAULT_OUTPUT = Path("examples") / "e2-partition-ambiguity.svg"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def render_e2_svg(data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from an E2 results JSON dict.

    All ARI bars use an explicit, unexaggerated 0.00-1.00 axis.
    All MSE bars use an explicit 0.00-1.00 axis (relative to L2-normalized initial MSE 1.0).
    """
    cfg = data["config"]
    hyp = data["hypothesis"]
    conds = data["conditions"]
    same_seed = data["same_seed_first_vs_long"]
    prov = data.get("provenance") or {}

    first = conds["first"]
    best4 = conds["best4"]
    long_c = conds["long"]

    esc = html.escape
    title = (
        f"sid-doctor E2 | Bad Local Minima vs. Partition Ambiguity "
        f"(CLINC150 {prov.get('split', 'val')})"
    )
    subtitle = (
        f"RK-Means (L={cfg['levels']}, K={cfg['codebook_size']}) · "
        f"N={cfg['n_items']:,}, dim={cfg['dim']} hashed TF-IDF (not neural) · "
        f"{cfg['n_groups']} groups × {cfg['restarts_per_group']} restarts "
        f"(iter={cfg['base_max_iter']} vs {cfg['long_max_iter']})"
    )

    supported = bool(hyp["supported"])
    badge_fg = "#059669" if supported else "#b45309"
    badge_bg = "#ecfdf5" if supported else "#fffbeb"
    status_label = str(hyp["status"]).upper()
    gain = float(hyp["prefix1_ari_gain_best4_minus_first"])
    thresh = float(hyp["prefix1_ari_gain_threshold"])
    mse_delta = float(hyp["mse_delta_best4_minus_first"])

    # Left panel: Pairwise ARI grouped horizontal bars on full [0.00, 1.00] scale
    bar_x = 112.0
    bar_w = 224.0
    cond_specs = [
        ("FIRST", first, "#64748b"),
        ("BEST4", best4, "#4f46e5"),
        ("LONG", long_c, "#0f766e"),
    ]
    ari_groups = [
        ("prefix_1", "Prefix-1 ARI"),
        ("prefix_2", "Prefix-2 ARI"),
        ("full_base", "Full-Code ARI"),
    ]

    ari_svg_lines: list[str] = []
    # Gridlines for honest 0.00 .. 1.00 scale
    grid_top = 154
    grid_bottom = 310
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        gx = bar_x + tick * bar_w
        ari_svg_lines.append(
            f'    <line x1="{gx:.1f}" y1="{grid_top}" x2="{gx:.1f}" y2="{grid_bottom}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        ari_svg_lines.append(
            f'    <text x="{gx:.1f}" y="{grid_bottom + 14}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{tick:.2f}</text>'
        )

    y_cursor = 160
    for key, label in ari_groups:
        ari_svg_lines.append(
            f'    <text x="34" y="{y_cursor + 24}" fill="#0f172a" font-size="11.5" '
            f'font-weight="700">{esc(label)}</text>'
        )
        for cond_label, cond_obj, color in cond_specs:
            summary = cond_obj["stability_ari"][key]["summary"]
            mean_v = float(summary["mean"])
            std_v = float(summary["std"])
            w = max(2.0, _clamp01(mean_v) * bar_w)
            ari_svg_lines.append(
                f'    <rect x="{bar_x:.1f}" y="{y_cursor}" width="{bar_w:.1f}" height="11" '
                f'rx="3" fill="#f1f5f9"/>'
            )
            ari_svg_lines.append(
                f'    <rect x="{bar_x:.1f}" y="{y_cursor}" width="{w:.1f}" height="11" '
                f'rx="3" fill="{color}"/>'
            )
            ari_svg_lines.append(
                f'    <text x="{bar_x + bar_w + 8:.1f}" y="{y_cursor + 9.5}" '
                f'fill="#334155" font-size="10.5" font-weight="600">'
                f'{mean_v:.4f} ± {std_v:.4f}</text>'
            )
            y_cursor += 15
        y_cursor += 8

    # Same-seed FIRST vs LONG summary inside left panel
    ss_p1 = same_seed["prefix_1"]["summary"]
    ss_full = same_seed["full_base"]["summary"]
    ss_p1_w = max(2.0, _clamp01(float(ss_p1["mean"])) * bar_w)
    ss_full_w = max(2.0, _clamp01(float(ss_full["mean"])) * bar_w)

    # Right panel: MSE bars on honest [0.00, 1.00] scale + exact numeric table
    mse_bar_x = 562.0
    mse_bar_w = 180.0
    mse_svg_lines: list[str] = []
    mse_y = 160
    for cond_label, cond_obj, color in cond_specs:
        mse_s = cond_obj["metrics_summary"]["final_reconstruction_mse"]
        mse_mean = float(mse_s["mean"])
        mse_std = float(mse_s["std"])
        w = max(2.0, _clamp01(mse_mean) * mse_bar_w)
        mse_svg_lines.append(
            f'    <text x="480" y="{mse_y + 11}" fill="#334155" font-size="11.5" '
            f'font-weight="700">{esc(cond_label)}</text>'
        )
        mse_svg_lines.append(
            f'    <rect x="{mse_bar_x:.1f}" y="{mse_y}" width="{mse_bar_w:.1f}" height="14" '
            f'rx="3" fill="#f1f5f9"/>'
        )
        mse_svg_lines.append(
            f'    <rect x="{mse_bar_x:.1f}" y="{mse_y}" width="{w:.1f}" height="14" '
            f'rx="3" fill="{color}"/>'
        )
        mse_svg_lines.append(
            f'    <text x="{mse_bar_x + mse_bar_w + 8:.1f}" y="{mse_y + 11}" '
            f'fill="#0f172a" font-size="11" font-weight="700">{mse_mean:.4f} ± {mse_std:.4f}</text>'
        )
        mse_y += 22

    # Right panel summary table rows
    table_rows_svg: list[str] = []
    ty = 278
    for cond_label, cond_obj, color in cond_specs:
        ms = cond_obj["metrics_summary"]
        ari = cond_obj["stability_ari"]
        mse_m = float(ms["final_reconstruction_mse"]["mean"])
        uniq_m = float(ms["uniqueness"]["mean"])
        p1_m = float(ari["prefix_1"]["summary"]["mean"])
        full_m = float(ari["full_base"]["summary"]["mean"])
        table_rows_svg.append(
            f'    <circle cx="485" cy="{ty - 4}" r="4" fill="{color}"/>'
        )
        table_rows_svg.append(
            f'    <text x="495" y="{ty}" fill="#0f172a" font-size="11.5" font-weight="700">{esc(cond_label)}</text>'
        )
        table_rows_svg.append(
            f'    <text x="615" y="{ty}" text-anchor="end" fill="#334155" font-size="11.5">{mse_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="695" y="{ty}" text-anchor="end" fill="#334155" font-size="11.5">{uniq_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="770" y="{ty}" text-anchor="end" fill="#334155" font-size="11.5">{p1_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="842" y="{ty}" text-anchor="end" fill="#334155" font-size="11.5">{full_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <line x1="480" y1="{ty + 6}" x2="844" y2="{ty + 6}" stroke="#f1f5f9"/>'
        )
        ty += 20

    # Footer
    runtime_s = float(data["total_runtime_ms"]) / 1000.0
    sha_short = str(prov.get("sha256", ""))[:12]
    footer_left = (
        f"Measured offline CPU run ({runtime_s:.1f} s, {cfg['total_runs']} runs) · "
        f"CLINC150 {prov.get('split', 'val')} (CC BY 3.0)"
    )
    if sha_short:
        footer_left += f" · sha256:{sha_short}..."
    footer_right = "Single dataset · Hashed TF-IDF (not neural) · No Recall/MRR claim"

    verdict_note = (
        "BEST4 improved MSE & raised P1 ARI >= 0.10"
        if supported
        else (
            "MSE improved, but P1 ARI gain < 0.10 -> partition ambiguity"
            if hyp["mse_improved"]
            else "BEST4 did not improve mean final MSE"
        )
    )

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 436" width="880" height="436" role="img" aria-labelledby="e2-title e2-desc">',
            f'  <title id="e2-title">{esc(title)}</title>',
            f'  <desc id="e2-desc">Experiment E2 verdict: {esc(status_label)}. '
            f'FIRST mean MSE {hyp["first_mean_final_mse"]:.4f} vs BEST4 {hyp["best4_mean_final_mse"]:.4f}. '
            f'FIRST prefix_1 ARI {hyp["first_mean_prefix1_ari"]:.4f} vs BEST4 {hyp["best4_mean_prefix1_ari"]:.4f} '
            f'(gain {gain:+.4f}, threshold {thresh:.2f}).</desc>',
            "  <defs>",
            '    <linearGradient id="e2hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="880" height="436" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="880" height="78" rx="14" fill="url(#e2hdr)"/>',
            '  <rect x="0" y="62" width="880" height="16" fill="url(#e2hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="33" fill="#ffffff" font-size="15.5" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="56" fill="#cbd5e1" font-size="11.2" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="656" y="15" width="200" height="48" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="756" y="34" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">HYPOTHESIS: {esc(status_label)}</text>',
            f'    <text x="756" y="52" text-anchor="middle" fill="{badge_fg}" font-size="11.5" font-weight="700">ΔP1 ARI {gain:+.4f} (need ≥{thresh:.2f})</text>',
            "",
            "    <!-- Left Panel: Cross-Seed & Same-Seed ARI (Honest 0.00-1.00 Scale) -->",
            '    <rect x="20" y="94" width="428" height="304" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="34" y="117" fill="#0f172a" font-size="13.5" font-weight="700">Cross-Seed Pairwise ARI (10 pairs · Scale 0.00–1.00)</text>',
            '    <text x="34" y="135" fill="#64748b" font-size="11">Legend: </text>',
            '    <rect x="82" y="126" width="10" height="10" rx="2" fill="#64748b"/>',
            f'    <text x="96" y="135" fill="#334155" font-size="11" font-weight="600">FIRST (iter={cfg["base_max_iter"]})</text>',
            '    <rect x="188" y="126" width="10" height="10" rx="2" fill="#4f46e5"/>',
            '    <text x="202" y="135" fill="#334155" font-size="11" font-weight="600">BEST4 (min MSE)</text>',
            '    <rect x="308" y="126" width="10" height="10" rx="2" fill="#0f766e"/>',
            f'    <text x="322" y="135" fill="#334155" font-size="11" font-weight="600">LONG (iter={cfg["long_max_iter"]})</text>',
            *ari_svg_lines,
            '    <line x1="34" y1="334" x2="434" y2="334" stroke="#e2e8f0"/>',
            f'    <text x="34" y="352" fill="#0f172a" font-size="11.5" font-weight="700">Same-Seed FIRST vs LONG (n={same_seed["prefix_1"]["n_seeds"]}, Scale 0.00–1.00)</text>',
            '    <text x="34" y="370" fill="#475569" font-size="11" font-weight="600">Prefix-1</text>',
            f'    <rect x="{bar_x:.1f}" y="361" width="{bar_w:.1f}" height="10" rx="3" fill="#f1f5f9"/>',
            f'    <rect x="{bar_x:.1f}" y="361" width="{ss_p1_w:.1f}" height="10" rx="3" fill="#0284c7"/>',
            f'    <text x="{bar_x + bar_w + 8:.1f}" y="370" fill="#334155" font-size="10.5" font-weight="600">{float(ss_p1["mean"]):.4f} ± {float(ss_p1["std"]):.4f}</text>',
            '    <text x="34" y="388" fill="#475569" font-size="11" font-weight="600">Full-Code</text>',
            f'    <rect x="{bar_x:.1f}" y="379" width="{bar_w:.1f}" height="10" rx="3" fill="#f1f5f9"/>',
            f'    <rect x="{bar_x:.1f}" y="379" width="{ss_full_w:.1f}" height="10" rx="3" fill="#0284c7"/>',
            f'    <text x="{bar_x + bar_w + 8:.1f}" y="388" fill="#334155" font-size="10.5" font-weight="600">{float(ss_full["mean"]):.4f} ± {float(ss_full["std"]):.4f}</text>',
            "",
            "    <!-- Right Panel: Reconstruction MSE & Exact Comparison Table -->",
            '    <rect x="464" y="94" width="396" height="304" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="480" y="117" fill="#0f172a" font-size="13.5" font-weight="700">Final Reconstruction MSE (Scale 0.00–1.00)</text>',
            '    <text x="480" y="135" fill="#64748b" font-size="11">L2-normalized initial MSE = 1.0000 (lower is better; unexaggerated axis)</text>',
            *mse_svg_lines,
            f'    <text x="480" y="240" fill="#475569" font-size="11" font-weight="700">Condition Summary (Mean across {cfg["n_groups"]} groups)</text>',
            '    <text x="495" y="257" fill="#64748b" font-size="10" font-weight="700">Condition</text>',
            '    <text x="615" y="257" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">Final MSE</text>',
            '    <text x="695" y="257" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">Uniqueness</text>',
            '    <text x="770" y="257" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">P1 ARI</text>',
            '    <text x="842" y="257" text-anchor="end" fill="#64748b" font-size="10" font-weight="700">Full ARI</text>',
            '    <line x1="480" y1="262" x2="844" y2="262" stroke="#cbd5e1"/>',
            *table_rows_svg,
            f'    <rect x="480" y="336" width="364" height="52" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="492" y="353" fill="{badge_fg}" font-size="11" font-weight="800">Preregistered Check ({esc(status_label)})</text>',
            f'    <text x="492" y="368" fill="#334155" font-size="10.5">ΔMSE (BEST4−FIRST) = {mse_delta:+.6f} (improved: {hyp["mse_improved"]})</text>',
            f'    <text x="492" y="382" fill="#334155" font-size="10.5">{esc(verdict_note)}</text>',
            "",
            f'    <text x="24" y="420" fill="#64748b" font-size="10.5">{esc(footer_left)}</text>',
            f'    <text x="856" y="420" text-anchor="end" fill="#64748b" font-size="10.5">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e2_svg.py",
        description="Generate E2 shareable SVG strictly from real E2 JSON results.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E2 JSON results (default: {DEFAULT_INPUT}).",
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
        print(f"error: E2 JSON not found: {in_path}", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e2_svg(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E2 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
