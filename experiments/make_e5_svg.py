#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E5 JSON output.

Usage:
    python3 experiments/make_e5_svg.py \
        --input experiments/results/e5_clinc150_minilm_capacity.json \
        --output examples/e5-minilm-capacity-sweep.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e5_clinc150_minilm_capacity.json"
DEFAULT_OUTPUT = Path("examples") / "e5-minilm-capacity-sweep.svg"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def render_e5_svg(e5_data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from real E5 JSON dict.

    All Uniqueness, MSE, and ARI bars use explicit, unexaggerated 0.00-1.00 axes.
    """
    cfg = e5_data["config"]
    hyp = e5_data["hypothesis"]
    prov = e5_data.get("provenance") or {}
    model = prov.get("model") or {}
    ds = prov.get("dataset") or {}
    configs = e5_data["configs"]

    esc = html.escape
    model_short = str(model.get("repo", "all-MiniLM-L6-v2")).split("/")[-1]
    model_license = str(model.get("license", "Apache-2.0"))
    model_rev_short = str(model.get("revision", ""))[:10]
    seeds = cfg["seeds"]
    seed_span = f"{seeds[0]}..{seeds[-1]}" if len(seeds) >= 2 else str(seeds[0])

    title = f"sid-doctor E5 | RK-Means Capacity Sweep on {model_short}"
    subtitle = (
        f"CLINC150 val (N={cfg['n_items']:,}, {ds.get('n_intents', '?')} intents) · "
        f"Cached E4 {cfg['dim']}-dim {model_short} · RK-Means only, max_iter={cfg['max_iter']}, "
        f"seeds {seed_span} (baseline reused from E4)"
    )

    supported = bool(hyp["supported"])
    badge_fg = "#059669" if supported else "#b45309"
    badge_bg = "#ecfdf5" if supported else "#fffbeb"
    status_label = str(hyp["status"]).upper()
    base_mean = float(hyp["baseline_mean_uniqueness"])
    gain_thresh = float(hyp["uniqueness_gain_threshold"])
    req_thresh = float(hyp["required_mean_uniqueness"])
    per_cfg = hyp["per_config"]
    conds = hyp["conditions"]

    k48_mean = float(per_cfg["k48_l3"]["mean_uniqueness"])
    k48_delta = float(per_cfg["k48_l3"]["delta_vs_baseline"])
    k24_l4_mean = float(per_cfg["k24_l4"]["mean_uniqueness"])
    k24_l4_delta = float(per_cfg["k24_l4"]["delta_vs_baseline"])
    n_pairs = int(configs["k24_l3"]["stability_ari"]["prefix_1"]["n_pairs"])
    base_full_ari = float(configs["k24_l3"]["stability_ari"]["full_base"]["summary"]["mean"])
    k24_l4_full_ari = float(configs["k24_l4"]["stability_ari"]["full_base"]["summary"]["mean"])
    k48_p1_ari = float(configs["k48_l3"]["stability_ari"]["prefix_1"]["summary"]["mean"])
    base_p1_ari = float(configs["k24_l3"]["stability_ari"]["prefix_1"]["summary"]["mean"])

    # Left panel: Mean Uniqueness by Config vs Preregistered Threshold (0.00-1.00 axis)
    bar_x = 136.0
    bar_w = 248.0
    grid_top = 150
    grid_bottom = 338

    left_svg: list[str] = []
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        gx = bar_x + tick * bar_w
        left_svg.append(
            f'    <line x1="{gx:.1f}" y1="{grid_top}" x2="{gx:.1f}" y2="{grid_bottom}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        left_svg.append(
            f'    <text x="{gx:.1f}" y="{grid_bottom + 14}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{tick:.2f}</text>'
        )

    config_specs = [
        ("k24_l3", "K=24, L=3", "13,824 IDs (E4)", "#94a3b8"),
        ("k48_l3", "K=48, L=3", "110,592 IDs", "#4f46e5"),
        ("k24_l4", "K=24, L=4", "331,776 IDs", "#0f766e"),
    ]

    y_cursor = 166
    for key, label, sublabel, color in config_specs:
        cobj = configs[key]
        u_sum = cobj["metrics_summary"]["uniqueness"]
        u_mean = float(u_sum["mean"])
        u_std = float(u_sum["std"])
        u_min = float(u_sum["min"])
        u_max = float(u_sum["max"])
        u_rng = float(u_sum["range"])
        w = max(2.0, _clamp01(u_mean) * bar_w)
        x_min = bar_x + _clamp01(u_min) * bar_w
        x_max = bar_x + _clamp01(u_max) * bar_w

        left_svg.append(
            f'    <text x="34" y="{y_cursor + 11}" fill="#0f172a" font-size="11.5" '
            f'font-weight="700">{esc(label)}</text>'
        )
        left_svg.append(
            f'    <text x="34" y="{y_cursor + 25}" fill="#64748b" font-size="9.6">{esc(sublabel)}</text>'
        )
        left_svg.append(
            f'    <rect x="{bar_x:.1f}" y="{y_cursor}" width="{bar_w:.1f}" height="22" '
            f'rx="4" fill="#f1f5f9"/>'
        )
        left_svg.append(
            f'    <rect x="{bar_x:.1f}" y="{y_cursor}" width="{w:.1f}" height="22" '
            f'rx="4" fill="{color}"/>'
        )
        # Min-max seed range whisker
        left_svg.append(
            f'    <line x1="{x_min:.1f}" y1="{y_cursor + 11}" x2="{x_max:.1f}" y2="{y_cursor + 11}" '
            f'stroke="#0f172a" stroke-width="1.6"/>'
        )
        left_svg.append(
            f'    <line x1="{x_min:.1f}" y1="{y_cursor + 6}" x2="{x_min:.1f}" y2="{y_cursor + 16}" '
            f'stroke="#0f172a" stroke-width="1.6"/>'
        )
        left_svg.append(
            f'    <line x1="{x_max:.1f}" y1="{y_cursor + 6}" x2="{x_max:.1f}" y2="{y_cursor + 16}" '
            f'stroke="#0f172a" stroke-width="1.6"/>'
        )
        # Individual seed dots
        for run in cobj["runs"]:
            sx = bar_x + _clamp01(float(run["uniqueness"])) * bar_w
            left_svg.append(
                f'    <circle cx="{sx:.1f}" cy="{y_cursor + 11}" r="2.6" '
                f'fill="#ffffff" stroke="#0f172a" stroke-width="1.2"/>'
            )

        delta_note = (
            "baseline"
            if key == "k24_l3"
            else f"{float(per_cfg[key]['delta_vs_baseline']):+.4f} vs base"
        )
        left_svg.append(
            f'    <text x="{bar_x:.1f}" y="{y_cursor + 37}" fill="#334155" font-size="10.0" font-weight="600">'
            f'mean {u_mean:.4f} ± {u_std:.4f} (rng {u_rng:.4f}) · {esc(delta_note)}</text>'
        )
        y_cursor += 58

    # Preregistered threshold vertical line
    tx = bar_x + _clamp01(req_thresh) * bar_w
    left_svg.append(
        f'    <line x1="{tx:.1f}" y1="{grid_top - 4}" x2="{tx:.1f}" y2="{grid_bottom}" '
        f'stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3"/>'
    )
    left_svg.append(
        f'    <rect x="{tx - 58:.1f}" y="128" width="144" height="18" rx="4" '
        f'fill="#fef2f2" stroke="#dc2626" stroke-width="1"/>'
    )
    left_svg.append(
        f'    <text x="{tx + 14:.1f}" y="140.5" text-anchor="middle" fill="#b91c1c" '
        f'font-size="9.6" font-weight="700">Threshold {req_thresh:.4f} (+{gain_thresh:.2f})</text>'
    )

    # Right panel top: Reconstruction MSE vs Uniqueness tradeoff (MSE moved the other way)
    m_bar_x = 576.0
    m_bar_w = 186.0
    mse_svg: list[str] = []
    my = 152
    for key, label, _sublabel, color in config_specs:
        mse_sum = configs[key]["metrics_summary"]["final_reconstruction_mse"]
        mse_m = float(mse_sum["mean"])
        mse_s = float(mse_sum["std"])
        mw = max(2.0, _clamp01(mse_m) * m_bar_w)
        mse_svg.append(
            f'    <text x="480" y="{my + 9.5}" fill="#334155" font-size="10.5" '
            f'font-weight="700">{esc(label)}</text>'
        )
        mse_svg.append(
            f'    <rect x="{m_bar_x:.1f}" y="{my}" width="{m_bar_w:.1f}" height="12" '
            f'rx="3" fill="#f1f5f9"/>'
        )
        mse_svg.append(
            f'    <rect x="{m_bar_x:.1f}" y="{my}" width="{mw:.1f}" height="12" '
            f'rx="3" fill="{color}"/>'
        )
        mse_svg.append(
            f'    <text x="{m_bar_x + m_bar_w + 8:.1f}" y="{my + 9.5}" '
            f'fill="#0f172a" font-size="10.0" font-weight="700">{mse_m:.4f} ± {mse_s:.4f}</text>'
        )
        my += 18

    # Right panel middle: Exact E5 summary table
    table_rows_svg: list[str] = []
    ty = 266
    for key, label, _sublabel, color in config_specs:
        cobj = configs[key]
        ms = cobj["metrics_summary"]
        ari = cobj["stability_ari"]
        u_m = float(ms["uniqueness"]["mean"])
        c_m = float(ms["pre_suffix_collision_rate"]["mean"])
        mse_m = float(ms["final_reconstruction_mse"]["mean"])
        p1_m = float(ari["prefix_1"]["summary"]["mean"])
        full_m = float(ari["full_base"]["summary"]["mean"])

        table_rows_svg.append(
            f'    <circle cx="485" cy="{ty - 4}" r="4" fill="{color}"/>'
        )
        table_rows_svg.append(
            f'    <text x="495" y="{ty}" fill="#0f172a" font-size="10.5" font-weight="700">{esc(label)}</text>'
        )
        table_rows_svg.append(
            f'    <text x="616" y="{ty}" text-anchor="end" fill="#334155" font-size="10.5">{u_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="676" y="{ty}" text-anchor="end" fill="#334155" font-size="10.5">{c_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="736" y="{ty}" text-anchor="end" fill="#334155" font-size="10.5">{mse_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="798" y="{ty}" text-anchor="end" fill="#334155" font-size="10.5">{p1_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="862" y="{ty}" text-anchor="end" fill="#334155" font-size="10.5">{full_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <line x1="480" y1="{ty + 6}" x2="862" y2="{ty + 6}" stroke="#f1f5f9"/>'
        )
        ty += 21

    runtimes = e5_data.get("runtimes_ms") or {}
    new_s = float(runtimes.get("new_fits_ms", e5_data.get("total_runtime_ms", 0.0))) / 1000.0
    k48_s = float((runtimes.get("by_new_config_ms") or {}).get("k48_l3", 0.0)) / 1000.0
    k24_l4_s = float((runtimes.get("by_new_config_ms") or {}).get("k24_l4", 0.0)) / 1000.0
    reused_s = float(runtimes.get("reused_baseline_e4_ms", 0.0)) / 1000.0

    footer_left = (
        f"This-machine CPU new fits {new_s:.1f} s (K=48,L=3 {k48_s:.1f} s + K=24,L=4 {k24_l4_s:.1f} s; "
        f"E4 base {reused_s:.1f} s reused) · {model_short} ({model_license}, rev {model_rev_short}...)"
    )
    footer_right = "1 corpus, 1 model, 3 seeds · No Recall/NDCG/MRR claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 492" width="900" height="492" role="img" aria-labelledby="e5-title e5-desc">',
            f'  <title id="e5-title">{esc(title)}</title>',
            f'  <desc id="e5-desc">Experiment E5 verdict: {esc(status_label)}. '
            f'On CLINC150 val (N={cfg["n_items"]}) with cached {cfg["dim"]}-dim {esc(model_short)} embeddings '
            f'and seeds {esc(seed_span)}, RK-Means baseline K=24 L=3 mean uniqueness was {base_mean:.4f} '
            f'(required threshold {req_thresh:.4f} = baseline + {gain_thresh:.2f}). '
            f'K=48 L=3 reached {k48_mean:.4f} ({k48_delta:+.4f}, below threshold) while '
            f'K=24 L=4 reached {k24_l4_mean:.4f} ({k24_l4_delta:+.4f}, met threshold), falsifying the preregistered hypothesis.</desc>',
            "  <defs>",
            '    <linearGradient id="e5hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="900" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="900" height="78" rx="14" fill="url(#e5hdr)"/>',
            '  <rect x="0" y="62" width="900" height="16" fill="url(#e5hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="32" fill="#ffffff" font-size="15" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="55" fill="#cbd5e1" font-size="10.0" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="664" y="14" width="214" height="50" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="771" y="33" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">HYPOTHESIS: {esc(status_label)}</text>',
            f'    <text x="771" y="51" text-anchor="middle" fill="{badge_fg}" font-size="10.2" font-weight="700">K=48,L=3 {k48_mean:.4f} &lt; {req_thresh:.4f} · K=24,L=4 {k24_l4_mean:.4f}</text>',
            "",
            "    <!-- Left Panel: Uniqueness by Config vs Preregistered Threshold (Honest 0.00-1.00 Scale) -->",
            '    <rect x="20" y="94" width="436" height="360" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="34" y="116" fill="#0f172a" font-size="13.0" font-weight="700">Mean Uniqueness vs. Threshold (Scale 0.00–1.00)</text>',
            *left_svg,
            '    <line x1="34" y1="366" x2="442" y2="366" stroke="#e2e8f0"/>',
            f'    <text x="34" y="384" fill="#475569" font-size="10.2">Whiskers &amp; open circles show the {len(seeds)} individual seeds ({", ".join(str(s) for s in seeds)}).</text>',
            '    <text x="34" y="400" fill="#475569" font-size="10.2">Both larger configs raised uniqueness on these vectors; adding a level</text>',
            f'    <text x="34" y="415" fill="#475569" font-size="10.2">(K=24, L=4) cleared the +{gain_thresh:.2f} threshold while doubling K (K=48, L=3)</text>',
            f'    <text x="34" y="430" fill="#475569" font-size="10.2">fell short ({k48_delta:+.4f}). Descriptive result only — not a general law.</text>',
            "",
            "    <!-- Right Panel: Reconstruction MSE, Summary Table & Falsified Verdict -->",
            '    <rect x="468" y="94" width="412" height="360" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="480" y="116" fill="#0f172a" font-size="13.0" font-weight="700">Final Reconstruction MSE Moved the Other Way</text>',
            '    <text x="480" y="134" fill="#64748b" font-size="10.3">Lower MSE = tighter fit (Scale 0.00–1.00); K=48, L=3 had lowest MSE</text>',
            *mse_svg,
            f'    <text x="480" y="229" fill="#475569" font-size="10.6" font-weight="700">E5 Summary (CLINC150 val, N={cfg["n_items"]:,}, {cfg["dim"]}-dim, Mean over {len(seeds)} seeds)</text>',
            '    <text x="495" y="246" fill="#64748b" font-size="9.6" font-weight="700">Config</text>',
            '    <text x="616" y="246" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Uniq.</text>',
            '    <text x="676" y="246" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Coll.</text>',
            '    <text x="736" y="246" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">MSE</text>',
            '    <text x="798" y="246" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">P1 ARI</text>',
            '    <text x="862" y="246" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Full ARI</text>',
            '    <line x1="480" y1="251" x2="862" y2="251" stroke="#cbd5e1"/>',
            *table_rows_svg,
            f'    <rect x="480" y="334" width="386" height="110" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="492" y="353" fill="{badge_fg}" font-size="11" font-weight="800">Preregistered E5 Verdict: {esc(status_label)}</text>',
            f'    <text x="492" y="370" fill="#334155" font-size="10.2">Baseline K=24, L=3 (seeds {esc(seed_span)}): mean uniq. = {base_mean:.4f}</text>',
            f'    <text x="492" y="385" fill="#334155" font-size="10.2">Required threshold (baseline + {gain_thresh:.2f}): {req_thresh:.4f}</text>',
            f'    <text x="492" y="401" fill="#334155" font-size="10.2">1. K=48, L=3 mean uniq. = {k48_mean:.4f} ({k48_delta:+.4f}) ≥ {req_thresh:.4f} → {conds["k48_l3_mean_uniqueness_ge_threshold"]}</text>',
            f'    <text x="492" y="416" fill="#334155" font-size="10.2">2. K=24, L=4 mean uniq. = {k24_l4_mean:.4f} ({k24_l4_delta:+.4f}) ≥ {req_thresh:.4f} → {conds["k24_l4_mean_uniqueness_ge_threshold"]}</text>',
            f'    <text x="492" y="434" fill="#475569" font-size="9.6">ARI ({n_pairs} pairs): P1 {base_p1_ari:.4f}/{k48_p1_ari:.4f}; full_base {k24_l4_full_ari:.4f} (L=4) vs {base_full_ari:.4f} (base).</text>',
            "",
            f'    <text x="24" y="476" fill="#64748b" font-size="9.4">{esc(footer_left)}</text>',
            f'    <text x="876" y="476" text-anchor="end" fill="#64748b" font-size="9.6">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e5_svg.py",
        description="Generate E5 shareable SVG strictly from real E5 JSON results.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E5 JSON results (default: {DEFAULT_INPUT}).",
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
        print(f"error: E5 JSON not found: {in_path}", file=sys.stderr)
        return 1

    e5_data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e5_svg(e5_data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E5 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
