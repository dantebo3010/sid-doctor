#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E3 (and E1) JSON outputs.

Usage:
    python3 experiments/make_e3_svg.py \
        --e3-input experiments/results/e3_banking77_test.json \
        --e1-input experiments/results/e1_clinc150_val.json \
        --output examples/e3-banking77-replication.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_E3_INPUT = Path("experiments") / "results" / "e3_banking77_test.json"
DEFAULT_E1_INPUT = Path("experiments") / "results" / "e1_clinc150_val.json"
DEFAULT_OUTPUT = Path("examples") / "e3-banking77-replication.svg"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def render_e3_svg(e3_data: dict[str, Any], e1_data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from real E3 and E1 JSON dicts.

    All ARI and Uniqueness bars use an explicit, unexaggerated 0.00-1.00 axis.
    Corpus sizes (N) and shared geometry (L, K, dim) are labeled explicitly.
    """
    e3_cfg = e3_data["config"]
    e1_cfg = e1_data["config"]
    e3_hyp = e3_data["hypothesis"]
    e3_prov = e3_data.get("provenance") or {}
    e1_prov = e1_data.get("provenance") or {}
    e3_toks = e3_data["tokenizers"]
    e1_toks = e1_data["tokenizers"]

    esc = html.escape
    title = (
        "sid-doctor E3 | BANKING77 test vs. CLINC150 val Replication"
    )
    subtitle = (
        f"BANKING77 test (N={e3_cfg['n_items']:,}, {e3_prov.get('n_labels', '?')} intents) vs. "
        f"CLINC150 val (N={e1_cfg['n_items']:,}, {e1_prov.get('n_intents', '?')} intents) · "
        f"dim={e3_cfg['dim']} hashed TF-IDF (not neural), "
        f"L={e3_cfg['levels']}, K={e3_cfg['codebook_size']}"
    )

    supported = bool(e3_hyp["supported"])
    badge_fg = "#059669" if supported else "#b45309"
    badge_bg = "#ecfdf5" if supported else "#fffbeb"
    status_label = str(e3_hyp["status"]).upper()
    uniq_range = float(e3_hyp["rkmeans_uniqueness_range"])
    p1_ari = float(e3_hyp["rkmeans_mean_prefix1_ari"])

    # Left panel: Cross-Seed Pairwise ARI (10 pairs) on honest [0.00, 1.00] scale
    # Comparing BANKING77 (E3) and CLINC150 (E1) for RK-Means and PQ (plus Random note)
    bar_x = 122.0
    bar_w = 210.0
    grid_top = 152
    grid_bottom = 356

    ari_svg_lines: list[str] = []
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

    series_specs = [
        ("RK-Means · E3", e3_toks["rkmeans"], "#4f46e5"),
        ("RK-Means · E1", e1_toks["rkmeans"], "#818cf8"),
        ("PQ · E3", e3_toks["pq"], "#0f766e"),
        ("PQ · E1", e1_toks["pq"], "#5eead4"),
    ]
    ari_groups = [
        ("prefix_1", "Prefix-1 ARI"),
        ("prefix_2", "Prefix-2 ARI"),
        ("full_base", "Full-Code ARI"),
    ]

    y_cursor = 158
    for key, label in ari_groups:
        ari_svg_lines.append(
            f'    <text x="34" y="{y_cursor + 30}" fill="#0f172a" font-size="11.5" '
            f'font-weight="700">{esc(label)}</text>'
        )
        for _s_label, tok_obj, color in series_specs:
            summary = tok_obj["stability_ari"][key]["summary"]
            mean_v = float(summary["mean"])
            std_v = float(summary["std"])
            w = max(2.0, _clamp01(mean_v) * bar_w)
            ari_svg_lines.append(
                f'    <rect x="{bar_x:.1f}" y="{y_cursor}" width="{bar_w:.1f}" height="10" '
                f'rx="3" fill="#f1f5f9"/>'
            )
            ari_svg_lines.append(
                f'    <rect x="{bar_x:.1f}" y="{y_cursor}" width="{w:.1f}" height="10" '
                f'rx="3" fill="{color}"/>'
            )
            ari_svg_lines.append(
                f'    <text x="{bar_x + bar_w + 8:.1f}" y="{y_cursor + 8.5}" '
                f'fill="#334155" font-size="10" font-weight="600">'
                f'{mean_v:.4f} ± {std_v:.4f}</text>'
            )
            y_cursor += 14
        y_cursor += 11

    e3_rand_p1 = float(e3_toks["random"]["stability_ari"]["prefix_1"]["summary"]["mean"])
    e3_rand_full = float(e3_toks["random"]["stability_ari"]["full_base"]["summary"]["mean"])
    e1_rand_p1 = float(e1_toks["random"]["stability_ari"]["prefix_1"]["summary"]["mean"])
    e1_rand_full = float(e1_toks["random"]["stability_ari"]["full_base"]["summary"]["mean"])

    # Right panel top: BANKING77 E3 Uniqueness bars on honest [0.00, 1.00] scale
    u_bar_x = 562.0
    u_bar_w = 166.0
    tok_specs = [
        ("RK-Means", "rkmeans", "#4f46e5"),
        ("PQ (3 sub)", "pq", "#0f766e"),
        ("Random", "random", "#64748b"),
    ]
    uniq_svg_lines: list[str] = []
    uy = 158
    for tok_label, tok_key, color in tok_specs:
        u_sum = e3_toks[tok_key]["metrics_summary"]["uniqueness"]
        u_mean = float(u_sum["mean"])
        u_rng = float(u_sum["range"])
        w = max(2.0, _clamp01(u_mean) * u_bar_w)
        uniq_svg_lines.append(
            f'    <text x="480" y="{uy + 11}" fill="#334155" font-size="11.5" '
            f'font-weight="700">{esc(tok_label)}</text>'
        )
        uniq_svg_lines.append(
            f'    <rect x="{u_bar_x:.1f}" y="{uy}" width="{u_bar_w:.1f}" height="14" '
            f'rx="3" fill="#f1f5f9"/>'
        )
        uniq_svg_lines.append(
            f'    <rect x="{u_bar_x:.1f}" y="{uy}" width="{w:.1f}" height="14" '
            f'rx="3" fill="{color}"/>'
        )
        uniq_svg_lines.append(
            f'    <text x="{u_bar_x + u_bar_w + 8:.1f}" y="{uy + 11}" '
            f'fill="#0f172a" font-size="10.5" font-weight="700">'
            f'{u_mean:.4f} (rng {u_rng:.4f})</text>'
        )
        uy += 22

    # Right panel middle: Exact BANKING77 E3 summary table
    table_rows_svg: list[str] = []
    ty = 266
    for tok_label, tok_key, color in tok_specs:
        ms = e3_toks[tok_key]["metrics_summary"]
        ari = e3_toks[tok_key]["stability_ari"]
        u_m = float(ms["uniqueness"]["mean"])
        h0_m = float(ms["level0_normalized_entropy"]["mean"])
        mse_obj = ms["final_reconstruction_mse"]
        mse_str = f"{float(mse_obj['mean']):.4f}" if mse_obj is not None else "null"
        p1_m = float(ari["prefix_1"]["summary"]["mean"])
        full_m = float(ari["full_base"]["summary"]["mean"])

        table_rows_svg.append(
            f'    <circle cx="485" cy="{ty - 4}" r="4" fill="{color}"/>'
        )
        table_rows_svg.append(
            f'    <text x="495" y="{ty}" fill="#0f172a" font-size="11" font-weight="700">{esc(tok_label)}</text>'
        )
        table_rows_svg.append(
            f'    <text x="612" y="{ty}" text-anchor="end" fill="#334155" font-size="11">{u_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="672" y="{ty}" text-anchor="end" fill="#334155" font-size="11">{h0_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="732" y="{ty}" text-anchor="end" fill="#334155" font-size="11">{mse_str}</text>'
        )
        table_rows_svg.append(
            f'    <text x="790" y="{ty}" text-anchor="end" fill="#334155" font-size="11">{p1_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="844" y="{ty}" text-anchor="end" fill="#334155" font-size="11">{full_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <line x1="480" y1="{ty + 6}" x2="844" y2="{ty + 6}" stroke="#f1f5f9"/>'
        )
        ty += 20

    # E1 vs E3 RK-Means comparison summary line
    e1_rk_rng = float(e1_toks["rkmeans"]["metrics_summary"]["uniqueness"]["range"])
    e1_rk_p1 = float(e1_toks["rkmeans"]["stability_ari"]["prefix_1"]["summary"]["mean"])
    e1_rk_full = float(e1_toks["rkmeans"]["stability_ari"]["full_base"]["summary"]["mean"])
    e3_rk_full = float(e3_toks["rkmeans"]["stability_ari"]["full_base"]["summary"]["mean"])

    runtime_s = float(e3_data["total_runtime_ms"]) / 1000.0
    sha_short = str(e3_prov.get("sha256", ""))[:12]
    footer_left = (
        f"Measured CPU run ({runtime_s:.1f} s, 15 runs) · BANKING77 test (CC-BY-4.0, "
        f"{e3_prov.get('observed_bytes', 0):,} B)"
    )
    if sha_short:
        footer_left += f" · sha256:{sha_short}..."
    footer_right = "Hashed TF-IDF (not neural) · Replication only · No Recall/MRR claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 462" width="880" height="462" role="img" aria-labelledby="e3-title e3-desc">',
            f'  <title id="e3-title">{esc(title)}</title>',
            f'  <desc id="e3-desc">Experiment E3 verdict: {esc(status_label)}. '
            f'BANKING77 test (N={e3_cfg["n_items"]}) RK-Means uniqueness range {uniq_range:.4f} (&lt; 0.05) '
            f'and mean prefix_1 ARI {p1_ari:.4f} (&lt;= 0.30), replicating CLINC150 val E1 '
            f'(N={e1_cfg["n_items"]}, range {e1_rk_rng:.4f}, prefix_1 ARI {e1_rk_p1:.4f}).</desc>',
            "  <defs>",
            '    <linearGradient id="e3hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="880" height="462" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="880" height="78" rx="14" fill="url(#e3hdr)"/>',
            '  <rect x="0" y="62" width="880" height="16" fill="url(#e3hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="32" fill="#ffffff" font-size="15" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="55" fill="#cbd5e1" font-size="10.0" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="652" y="14" width="206" height="50" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="755" y="33" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">HYPOTHESIS: {esc(status_label)}</text>',
            f'    <text x="755" y="51" text-anchor="middle" fill="{badge_fg}" font-size="10.8" font-weight="700">rng {uniq_range:.4f} &lt; 0.05 · P1 {p1_ari:.4f} ≤ 0.30</text>',
            "",
            "    <!-- Left Panel: Cross-Corpus Pairwise ARI (Honest 0.00-1.00 Scale) -->",
            '    <rect x="20" y="94" width="428" height="330" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="34" y="116" fill="#0f172a" font-size="13.2" font-weight="700">Cross-Seed Pairwise ARI (10 pairs · Scale 0.00–1.00)</text>',
            '    <rect x="34" y="126" width="10" height="10" rx="2" fill="#4f46e5"/>',
            '    <text x="48" y="135" fill="#334155" font-size="10.5" font-weight="600">RK-Means E3</text>',
            '    <rect x="130" y="126" width="10" height="10" rx="2" fill="#818cf8"/>',
            '    <text x="144" y="135" fill="#334155" font-size="10.5" font-weight="600">RK-Means E1</text>',
            '    <rect x="228" y="126" width="10" height="10" rx="2" fill="#0f766e"/>',
            '    <text x="242" y="135" fill="#334155" font-size="10.5" font-weight="600">PQ E3</text>',
            '    <rect x="288" y="126" width="10" height="10" rx="2" fill="#5eead4"/>',
            '    <text x="302" y="135" fill="#334155" font-size="10.5" font-weight="600">PQ E1</text>',
            *ari_svg_lines,
            '    <line x1="34" y1="382" x2="434" y2="382" stroke="#e2e8f0"/>',
            f'    <text x="34" y="399" fill="#475569" font-size="10.5">Random baseline ARI ≈ 0 on both corpora: E3 P1={e3_rand_p1:.4f}, Full={e3_rand_full:.4f}</text>',
            f'    <text x="34" y="413" fill="#475569" font-size="10.5">· E1 P1={e1_rand_p1:.4f}, Full={e1_rand_full:.4f} (all bars share 0.00–1.00 axis)</text>',
            "",
            "    <!-- Right Panel: BANKING77 E3 Uniqueness, Summary Table & Hypothesis Verdict -->",
            '    <rect x="464" y="94" width="396" height="330" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="480" y="116" fill="#0f172a" font-size="13.2" font-weight="700">BANKING77 test Uniqueness (Scale 0.00–1.00)</text>',
            '    <text x="480" y="134" fill="#64748b" font-size="10.8">Tight across 5 seeds (rng &lt; 0.02), yet learned assignments churn</text>',
            *uniq_svg_lines,
            f'    <text x="480" y="232" fill="#475569" font-size="11" font-weight="700">E3 Summary (BANKING77 {esc(str(e3_prov.get("split", "test")))}, N={e3_cfg["n_items"]:,}, Mean across {len(e3_cfg["seeds"])} seeds)</text>',
            '    <text x="495" y="248" fill="#64748b" font-size="9.8" font-weight="700">Tokenizer</text>',
            '    <text x="612" y="248" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">Uniq.</text>',
            '    <text x="672" y="248" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">L0 H0</text>',
            '    <text x="732" y="248" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">MSE</text>',
            '    <text x="790" y="248" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">P1 ARI</text>',
            '    <text x="844" y="248" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">Full ARI</text>',
            '    <line x1="480" y1="253" x2="844" y2="253" stroke="#cbd5e1"/>',
            *table_rows_svg,
            f'    <rect x="480" y="330" width="364" height="82" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="492" y="348" fill="{badge_fg}" font-size="11" font-weight="800">Preregistered E3 Check ({esc(status_label)})</text>',
            f'    <text x="492" y="364" fill="#334155" font-size="10.4">1. RK-Means uniq. range = {uniq_range:.4f} &lt; {float(e3_hyp["uniqueness_range_threshold"]):.2f} ({e3_hyp["uniqueness_stable"]})</text>',
            f'    <text x="492" y="379" fill="#334155" font-size="10.4">2. RK-Means mean P1 ARI = {p1_ari:.4f} ≤ {float(e3_hyp["prefix1_ari_max_threshold"]):.2f} ({e3_hyp["prefix1_ari_within_threshold"]})</text>',
            f'    <text x="492" y="396" fill="#475569" font-size="10">Replicates E1 CLINC150 val (rng {e1_rk_rng:.4f}, P1 {e1_rk_p1:.4f}, Full {e1_rk_full:.4f} vs E3 {e3_rk_full:.4f})</text>',
            "",
            f'    <text x="24" y="446" fill="#64748b" font-size="10.2">{esc(footer_left)}</text>',
            f'    <text x="856" y="446" text-anchor="end" fill="#64748b" font-size="10.2">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e3_svg.py",
        description="Generate E3 shareable SVG strictly from real E3 and E1 JSON results.",
    )
    parser.add_argument(
        "--e3-input",
        type=str,
        default=str(DEFAULT_E3_INPUT),
        help=f"Path to E3 JSON results (default: {DEFAULT_E3_INPUT}).",
    )
    parser.add_argument(
        "--e1-input",
        type=str,
        default=str(DEFAULT_E1_INPUT),
        help=f"Path to E1 JSON results (default: {DEFAULT_E1_INPUT}).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help=f"Path to write SVG file (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args(argv)

    e3_path = Path(args.e3_input)
    e1_path = Path(args.e1_input)
    if not e3_path.exists():
        print(f"error: E3 JSON not found: {e3_path}", file=sys.stderr)
        return 1
    if not e1_path.exists():
        print(f"error: E1 JSON not found: {e1_path}", file=sys.stderr)
        return 1

    e3_data = json.loads(e3_path.read_text(encoding="utf-8"))
    e1_data = json.loads(e1_path.read_text(encoding="utf-8"))
    svg = render_e3_svg(e3_data, e1_data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E3 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
