#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E4 and E1 JSON outputs.

Usage:
    python3 experiments/make_e4_svg.py \
        --e4-input experiments/results/e4_clinc150_minilm.json \
        --e1-input experiments/results/e1_clinc150_val.json \
        --output examples/e4-minilm-dense-embeddings.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_E4_INPUT = Path("experiments") / "results" / "e4_clinc150_minilm.json"
DEFAULT_E1_INPUT = Path("experiments") / "results" / "e1_clinc150_val.json"
DEFAULT_OUTPUT = Path("examples") / "e4-minilm-dense-embeddings.svg"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def render_e4_svg(e4_data: dict[str, Any], e1_data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from real E4 and E1 JSON dicts.

    All ARI and Uniqueness bars use an explicit, unexaggerated 0.00-1.00 axis.
    """
    e4_cfg = e4_data["config"]
    e1_cfg = e1_data["config"]
    e4_hyp = e4_data["hypothesis"]
    e4_prov = e4_data.get("provenance") or {}
    e4_model = e4_prov.get("model") or {}
    e4_ds = e4_prov.get("dataset") or {}
    e4_toks = e4_data["tokenizers"]
    e1_toks = e1_data["tokenizers"]

    esc = html.escape
    model_short = str(e4_model.get("repo", "all-MiniLM-L6-v2")).split("/")[-1]
    model_license = str(e4_model.get("license", "Apache-2.0"))
    model_rev_short = str(e4_model.get("revision", ""))[:10]

    title = f"sid-doctor E4 | Dense Neural ({model_short}) vs. Hashed TF-IDF (E1)"
    subtitle = (
        f"CLINC150 val (N={e4_cfg['n_items']:,}, {e4_ds.get('n_intents', '?')} intents) · "
        f"E4: {e4_cfg['dim']}-dim {model_short} vs. E1: {e1_cfg['dim']}-dim hashed TF-IDF · "
        f"L={e4_cfg['levels']}, K={e4_cfg['codebook_size']}, seeds 0..4"
    )

    supported = bool(e4_hyp["supported"])
    badge_fg = "#059669" if supported else "#b45309"
    badge_bg = "#ecfdf5" if supported else "#fffbeb"
    status_label = str(e4_hyp["status"]).upper()
    uniq_range = float(e4_hyp["rkmeans_uniqueness_range"])
    uniq_thresh = float(e4_hyp["uniqueness_range_threshold"])
    p1_ari = float(e4_hyp["rkmeans_mean_prefix1_ari"])
    p1_min = float(e4_hyp["prefix1_ari_min_threshold"])
    p1_max = float(e4_hyp["prefix1_ari_max_threshold"])
    conds = e4_hyp["conditions"]

    # Left panel: Cross-Seed Pairwise ARI (10 pairs) on honest [0.00, 1.00] scale
    bar_x = 122.0
    bar_w = 216.0
    grid_top = 152
    grid_bottom = 360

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
        ("RK-Means · E4", e4_toks["rkmeans"], "#4f46e5"),
        ("RK-Means · E1", e1_toks["rkmeans"], "#a5b4fc"),
        ("PQ · E4", e4_toks["pq"], "#0f766e"),
        ("PQ · E1", e1_toks["pq"], "#99f6e4"),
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
        y_cursor += 12

    e4_rand_p1 = float(e4_toks["random"]["stability_ari"]["prefix_1"]["summary"]["mean"])
    e4_rand_full = float(e4_toks["random"]["stability_ari"]["full_base"]["summary"]["mean"])
    e1_rand_p1 = float(e1_toks["random"]["stability_ari"]["prefix_1"]["summary"]["mean"])
    e1_rand_full = float(e1_toks["random"]["stability_ari"]["full_base"]["summary"]["mean"])

    # Right panel top: Uniqueness E1 vs E4 on honest [0.00, 1.00] scale
    u_bar_x = 564.0
    u_bar_w = 176.0
    uniq_rows = [
        ("RK-Means E1", e1_toks["rkmeans"], "#a5b4fc"),
        ("RK-Means E4", e4_toks["rkmeans"], "#4f46e5"),
        ("PQ E1", e1_toks["pq"], "#99f6e4"),
        ("PQ E4", e4_toks["pq"], "#0f766e"),
        ("Random E4*", e4_toks["random"], "#64748b"),
    ]
    uniq_svg_lines: list[str] = []
    uy = 154
    for row_label, tok_obj, color in uniq_rows:
        u_sum = tok_obj["metrics_summary"]["uniqueness"]
        u_mean = float(u_sum["mean"])
        u_rng = float(u_sum["range"])
        w = max(2.0, _clamp01(u_mean) * u_bar_w)
        uniq_svg_lines.append(
            f'    <text x="480" y="{uy + 9.5}" fill="#334155" font-size="10.5" '
            f'font-weight="700">{esc(row_label)}</text>'
        )
        uniq_svg_lines.append(
            f'    <rect x="{u_bar_x:.1f}" y="{uy}" width="{u_bar_w:.1f}" height="11" '
            f'rx="3" fill="#f1f5f9"/>'
        )
        uniq_svg_lines.append(
            f'    <rect x="{u_bar_x:.1f}" y="{uy}" width="{w:.1f}" height="11" '
            f'rx="3" fill="{color}"/>'
        )
        uniq_svg_lines.append(
            f'    <text x="{u_bar_x + u_bar_w + 8:.1f}" y="{uy + 9.5}" '
            f'fill="#0f172a" font-size="10" font-weight="700">'
            f'{u_mean:.4f} (rng {u_rng:.4f})</text>'
        )
        uy += 16

    # Right panel middle: Exact E4 summary table
    e1_rk_rng = float(e1_toks["rkmeans"]["metrics_summary"]["uniqueness"]["range"])
    rng_ratio = uniq_range / e1_rk_rng if e1_rk_rng > 0 else 0.0
    sub_dims = e4_cfg.get("pq_subspace_dims") or []
    pq_label = (
        f"PQ ({len(sub_dims)}×{sub_dims[0]})"
        if sub_dims and len(set(sub_dims)) == 1
        else "PQ"
    )
    tok_specs = [
        ("RK-Means", "rkmeans", "#4f46e5"),
        (pq_label, "pq", "#0f766e"),
        ("Random", "random", "#64748b"),
    ]
    table_rows_svg: list[str] = []
    ty = 294
    for tok_label, tok_key, color in tok_specs:
        ms = e4_toks[tok_key]["metrics_summary"]
        ari = e4_toks[tok_key]["stability_ari"]
        u_m = float(ms["uniqueness"]["mean"])
        c_m = float(ms["pre_suffix_collision_rate"]["mean"])
        mse_obj = ms["final_reconstruction_mse"]
        mse_str = f"{float(mse_obj['mean']):.4f}" if mse_obj is not None else "null"
        p1_m = float(ari["prefix_1"]["summary"]["mean"])
        full_m = float(ari["full_base"]["summary"]["mean"])

        table_rows_svg.append(
            f'    <circle cx="485" cy="{ty - 4}" r="4" fill="{color}"/>'
        )
        table_rows_svg.append(
            f'    <text x="495" y="{ty}" fill="#0f172a" font-size="10.8" font-weight="700">{esc(tok_label)}</text>'
        )
        table_rows_svg.append(
            f'    <text x="616" y="{ty}" text-anchor="end" fill="#334155" font-size="10.8">{u_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="676" y="{ty}" text-anchor="end" fill="#334155" font-size="10.8">{c_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="736" y="{ty}" text-anchor="end" fill="#334155" font-size="10.8">{mse_str}</text>'
        )
        table_rows_svg.append(
            f'    <text x="798" y="{ty}" text-anchor="end" fill="#334155" font-size="10.8">{p1_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <text x="862" y="{ty}" text-anchor="end" fill="#334155" font-size="10.8">{full_m:.4f}</text>'
        )
        table_rows_svg.append(
            f'    <line x1="480" y1="{ty + 6}" x2="862" y2="{ty + 6}" stroke="#f1f5f9"/>'
        )
        ty += 19

    runtimes = e4_data.get("runtimes_ms") or {}
    embed_s = float(runtimes.get("embed_ms", 0.0)) / 1000.0
    stab_s = float(runtimes.get("stability_ms", e4_data.get("total_runtime_ms", 0.0))) / 1000.0
    footer_left = (
        f"This-machine CPU run (embed {embed_s:.1f} s + stability {stab_s:.1f} s) · "
        f"{model_short} ({model_license}, rev {model_rev_short}...)"
    )
    footer_right = "1 corpus, 1 model, L=3 K=24 only · No Recall/NDCG/MRR claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 492" width="900" height="492" role="img" aria-labelledby="e4-title e4-desc">',
            f'  <title id="e4-title">{esc(title)}</title>',
            f'  <desc id="e4-desc">Experiment E4 verdict: {esc(status_label)}. '
            f'On CLINC150 val (N={e4_cfg["n_items"]}) with {e4_cfg["dim"]}-dim {esc(model_short)} embeddings, '
            f'RK-Means mean prefix_1 ARI rose from {float(e4_hyp["e1_baseline_prefix1_ari"]):.4f} to {p1_ari:.4f} '
            f'(within [{p1_min:.4f}, {p1_max:.2f}]), but uniqueness dropped from '
            f'{float(e1_toks["rkmeans"]["metrics_summary"]["uniqueness"]["mean"]):.4f} to '
            f'{float(e4_toks["rkmeans"]["metrics_summary"]["uniqueness"]["mean"]):.4f} with range {uniq_range:.4f} '
            f'(>= {uniq_thresh:.2f}), falsifying the preregistered hypothesis.</desc>',
            "  <defs>",
            '    <linearGradient id="e4hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="900" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="900" height="78" rx="14" fill="url(#e4hdr)"/>',
            '  <rect x="0" y="62" width="900" height="16" fill="url(#e4hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="32" fill="#ffffff" font-size="15" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="55" fill="#cbd5e1" font-size="10.0" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="668" y="14" width="210" height="50" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="773" y="33" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">HYPOTHESIS: {esc(status_label)}</text>',
            f'    <text x="773" y="51" text-anchor="middle" fill="{badge_fg}" font-size="10.5" font-weight="700">uniq rng {uniq_range:.4f} ≥ {uniq_thresh:.2f} · P1 {p1_ari:.4f}</text>',
            "",
            "    <!-- Left Panel: Cross-Seed Pairwise ARI (Honest 0.00-1.00 Scale) -->",
            '    <rect x="20" y="94" width="436" height="360" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="34" y="116" fill="#0f172a" font-size="13.0" font-weight="700">Cross-Seed Pairwise ARI Rose (10 pairs · Scale 0.00–1.00)</text>',
            '    <rect x="34" y="126" width="10" height="10" rx="2" fill="#4f46e5"/>',
            '    <text x="48" y="135" fill="#334155" font-size="10.4" font-weight="600">RK-Means E4</text>',
            '    <rect x="130" y="126" width="10" height="10" rx="2" fill="#a5b4fc"/>',
            '    <text x="144" y="135" fill="#334155" font-size="10.4" font-weight="600">RK-Means E1</text>',
            '    <rect x="228" y="126" width="10" height="10" rx="2" fill="#0f766e"/>',
            '    <text x="242" y="135" fill="#334155" font-size="10.4" font-weight="600">PQ E4</text>',
            '    <rect x="290" y="126" width="10" height="10" rx="2" fill="#99f6e4"/>',
            '    <text x="304" y="135" fill="#334155" font-size="10.4" font-weight="600">PQ E1</text>',
            *ari_svg_lines,
            '    <line x1="34" y1="392" x2="442" y2="392" stroke="#e2e8f0"/>',
            f'    <text x="34" y="409" fill="#475569" font-size="10.3">Dense neural embeddings raised ARI for both RK-Means and PQ, yet</text>',
            f'    <text x="34" y="424" fill="#475569" font-size="10.3">partitions remain well below 1.0 (seed churn persists). Random ARI ≈ 0:</text>',
            f'    <text x="34" y="439" fill="#64748b" font-size="10.0">E4 P1={e4_rand_p1:.4f}, Full={e4_rand_full:.4f} · E1 P1={e1_rand_p1:.4f}, Full={e1_rand_full:.4f}</text>',
            "",
            "    <!-- Right Panel: Uniqueness Drop, E4 Table & Falsified Verdict -->",
            '    <rect x="468" y="94" width="412" height="360" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="480" y="116" fill="#0f172a" font-size="13.0" font-weight="700">Uniqueness Fell &amp; Varied More (Scale 0.00–1.00)</text>',
            f'    <text x="480" y="134" fill="#64748b" font-size="10.4">E4 learned uniqueness fell sharply; RK-Means range widened {rng_ratio:.1f}×</text>',
            *uniq_svg_lines,
            '    <text x="480" y="244" fill="#64748b" font-size="9.6">*Random ignores embeddings (ARI ≈ 0, MSE null); higher uniq. is not "better".</text>',
            f'    <text x="480" y="260" fill="#475569" font-size="10.8" font-weight="700">E4 Summary (CLINC150 val, N={e4_cfg["n_items"]:,}, {e4_cfg["dim"]}-dim, Mean across {len(e4_cfg["seeds"])} seeds)</text>',
            '    <text x="495" y="275" fill="#64748b" font-size="9.6" font-weight="700">Tokenizer</text>',
            '    <text x="616" y="275" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Uniq.</text>',
            '    <text x="676" y="275" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Coll.</text>',
            '    <text x="736" y="275" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">MSE</text>',
            '    <text x="798" y="275" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">P1 ARI</text>',
            '    <text x="862" y="275" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Full ARI</text>',
            '    <line x1="480" y1="280" x2="862" y2="280" stroke="#cbd5e1"/>',
            *table_rows_svg,
            f'    <rect x="480" y="348" width="386" height="96" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="492" y="366" fill="{badge_fg}" font-size="11" font-weight="800">Preregistered E4 Verdict: {esc(status_label)}</text>',
            f'    <text x="492" y="382" fill="#334155" font-size="10.2">1. RK-Means uniq. range = {uniq_range:.4f} &lt; {uniq_thresh:.2f} → {conds["uniqueness_range_lt_threshold"]}</text>',
            f'    <text x="492" y="397" fill="#334155" font-size="10.2">2. RK-Means mean P1 ARI = {p1_ari:.4f} ≥ {p1_min:.4f} → {conds["prefix1_ari_ge_min_threshold"]}</text>',
            f'    <text x="492" y="412" fill="#334155" font-size="10.2">3. RK-Means mean P1 ARI = {p1_ari:.4f} ≤ {p1_max:.2f} → {conds["prefix1_ari_le_max_threshold"]}</text>',
            f'    <text x="492" y="431" fill="#475569" font-size="9.7">Plausible, untested hypothesis: tighter clusters at K=24, L=3 pack fewer codes.</text>',
            "",
            f'    <text x="24" y="476" fill="#64748b" font-size="10.0">{esc(footer_left)}</text>',
            f'    <text x="876" y="476" text-anchor="end" fill="#64748b" font-size="10.0">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e4_svg.py",
        description="Generate E4 shareable SVG strictly from real E4 and E1 JSON results.",
    )
    parser.add_argument(
        "--e4-input",
        type=str,
        default=str(DEFAULT_E4_INPUT),
        help=f"Path to E4 JSON results (default: {DEFAULT_E4_INPUT}).",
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

    e4_path = Path(args.e4_input)
    e1_path = Path(args.e1_input)
    if not e4_path.exists():
        print(f"error: E4 JSON not found: {e4_path}", file=sys.stderr)
        return 1
    if not e1_path.exists():
        print(f"error: E1 JSON not found: {e1_path}", file=sys.stderr)
        return 1

    e4_data = json.loads(e4_path.read_text(encoding="utf-8"))
    e1_data = json.loads(e1_path.read_text(encoding="utf-8"))
    svg = render_e4_svg(e4_data, e1_data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E4 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
