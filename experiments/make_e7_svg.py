#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E7 JSON output.

Usage:
    python3 experiments/make_e7_svg.py \
        --input experiments/results/e7_online_retail_ii.json \
        --output examples/e7-retail-basket.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e7_online_retail_ii.json"
DEFAULT_OUTPUT = Path("examples") / "e7-retail-basket.svg"


def render_e7_svg(data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from an E7 results JSON dict.

    Compares primary-cutoff item_hit@K for exact_cosine, RK-Means K=24 and
    K=12 (per-query context-excluded CCE), and train_popularity, with visually
    distinct unadjusted sid_hit@K bars for RK-Means, exact summary metrics,
    preregistered verdict, and an honest scope caption.
    """
    cfg = data["config"]
    cs = data["cleaning_and_split"]
    hyp = data["hypothesis"]
    prov = data.get("provenance") or {}
    methods = data["methods"]

    primary_k = int(cfg.get("primary_k", 10))
    primary_k_str = str(primary_k)
    levels = int(cfg["levels"])
    n_seeds = len(cfg["seeds"])
    dim = int(cfg["embedding_dim"])
    n_catalog = int(cs["n_catalog"])
    n_queries = int(cs["n_queries_selected"])

    exact_pk = methods["exact_cosine"]["per_k"][primary_k_str]
    pop_pk = methods["train_popularity"]["per_k"][primary_k_str]
    rk_agg = methods["rkmeans_constrained"]["aggregates"]

    k24_agg = rk_agg["24"]
    k12_agg = rk_agg["12"]
    k24_pk = k24_agg["per_k"][primary_k_str]
    k12_pk = k12_agg["per_k"][primary_k_str]
    k24_diag = k24_agg["diagnostics"]
    k12_diag = k12_agg["diagnostics"]

    h_exact = float(hyp["H_exact"])
    h_pop = float(hyp["H_pop"])
    h_rk24 = float(hyp["H_rk24"])
    min_ret = float(hyp["min_exact_retention_threshold"])
    ret_ratio = float(hyp["retention_ratio_vs_exact"])
    beats_pop = bool(hyp["beats_popularity"])
    retains_half = bool(hyp["retains_half_exact"])
    verdict = str(hyp["verdict"]).upper()
    supported = verdict == "SUPPORTED"

    exact_ndcg = float(exact_pk["item_ndcg"])
    pop_ndcg = float(pop_pk["item_ndcg"])

    k24_item_hit = float(k24_pk["item_hit"]["mean"])
    k24_item_hit_std = float(k24_pk["item_hit"]["std"])
    k24_sid_hit = float(k24_pk["sid_hit"]["mean"])
    k24_sid_hit_std = float(k24_pk["sid_hit"]["std"])
    k24_item_ndcg = float(k24_pk["item_ndcg"]["mean"])
    k24_hit_infl = float(k24_pk["hit_inflation_ratio"]["mean"])
    k24_inv = float(k24_pk["invalid_prediction_rate"]["mean"])
    k24_dup = float(k24_pk["duplicate_prediction_rate"]["mean"])
    k24_coll = float(k24_diag["pre_suffix_collision_rate"]["mean"])
    k24_coll_target = float(k24_diag["colliding_target_query_rate"]["mean"])

    k12_item_hit = float(k12_pk["item_hit"]["mean"])
    k12_item_hit_std = float(k12_pk["item_hit"]["std"])
    k12_sid_hit = float(k12_pk["sid_hit"]["mean"])
    k12_sid_hit_std = float(k12_pk["sid_hit"]["std"])
    k12_item_ndcg = float(k12_pk["item_ndcg"]["mean"])
    k12_hit_infl = float(k12_pk["hit_inflation_ratio"]["mean"])
    k12_inv = float(k12_pk["invalid_prediction_rate"]["mean"])
    k12_dup = float(k12_pk["duplicate_prediction_rate"]["mean"])
    k12_coll = float(k12_diag["pre_suffix_collision_rate"]["mean"])
    k12_coll_target = float(k12_diag["colliding_target_query_rate"]["mean"])

    max_dup = max(k24_dup, k12_dup)
    thresh_hit = min_ret * h_exact

    badge_fg = "#059669" if supported else "#b91c1c"
    badge_bg = "#ecfdf5" if supported else "#fef2f2"

    esc = html.escape
    title = "sid-doctor E7 | Retail Basket Retrieval Under RK-Means SID Quantization"
    subtitle = (
        f"UCI Online Retail II (temporal split) · N={n_catalog:,} catalog items, "
        f"{n_queries:,} held-out queries · all-MiniLM-L6-v2 ({dim}-dim)"
    )

    # Left panel horizontal bar chart coordinates (0.00 to x_max)
    x_max = max(0.25, h_exact * 1.15, k12_sid_hit * 1.15)
    # Round up cleanly to nearest 0.05
    x_max = round((int(x_max * 20) + (1 if x_max * 20 > int(x_max * 20) else 0)) * 0.05, 2)
    bar_left = 128.0
    bar_right = 434.0
    bar_w = bar_right - bar_left
    chart_top = 170.0
    chart_bottom = 358.0

    def x_px(val: float) -> float:
        clamped = max(0.0, min(x_max, val))
        return bar_left + (clamped / x_max) * bar_w

    chart_svg: list[str] = []

    # Vertical gridlines
    n_ticks = 5
    for idx in range(n_ticks + 1):
        val = (x_max / n_ticks) * idx
        xp = x_px(val)
        chart_svg.append(
            f'    <line x1="{xp:.1f}" y1="{chart_top:.1f}" x2="{xp:.1f}" y2="{chart_bottom:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        chart_svg.append(
            f'    <text x="{xp:.1f}" y="{chart_bottom + 15:.1f}" text-anchor="middle" '
            f'fill="#64748b" font-size="10">{val:.2f}</text>'
        )

    # X-axis baseline & left spine
    chart_svg.append(
        f'    <line x1="{bar_left:.1f}" y1="{chart_bottom:.1f}" x2="{bar_right:.1f}" y2="{chart_bottom:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2"/>'
    )
    chart_svg.append(
        f'    <line x1="{bar_left:.1f}" y1="{chart_top:.1f}" x2="{bar_left:.1f}" y2="{chart_bottom:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2"/>'
    )

    # 50% exact threshold reference line
    x_thresh = x_px(thresh_hit)
    chart_svg.append(
        f'    <line x1="{x_thresh:.1f}" y1="{chart_top - 4:.1f}" x2="{x_thresh:.1f}" y2="{chart_bottom:.1f}" '
        f'stroke="#b91c1c" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    chart_svg.append(
        f'    <text x="{x_thresh + 4:.1f}" y="{chart_top + 7:.1f}" fill="#b91c1c" '
        f'font-size="9.2" font-weight="700">{int(round(min_ret * 100))}% exact ({thresh_hit:.4f})</text>'
    )

    # Row 1: Exact cosine
    y_exact = 186.0
    w_exact = x_px(h_exact) - bar_left
    chart_svg.append(
        f'    <text x="{bar_left - 8:.1f}" y="{y_exact + 13:.1f}" text-anchor="end" '
        f'fill="#0f172a" font-size="10.8" font-weight="700">Exact cosine</text>'
    )
    chart_svg.append(
        f'    <rect x="{bar_left:.1f}" y="{y_exact:.1f}" width="{w_exact:.1f}" height="18" rx="3" fill="#0f766e"/>'
    )
    chart_svg.append(
        f'    <text x="{bar_left + w_exact + 6:.1f}" y="{y_exact + 13:.1f}" '
        f'fill="#0f766e" font-size="10.5" font-weight="700">{h_exact:.4f}</text>'
    )

    # Row 2: RK-Means K=24 (CCE item_hit + distinct unadjusted sid_hit)
    y_k24 = 224.0
    w_k24_item = x_px(k24_item_hit) - bar_left
    w_k24_sid = x_px(k24_sid_hit) - bar_left
    chart_svg.append(
        f'    <text x="{bar_left - 8:.1f}" y="{y_k24 + 12:.1f}" text-anchor="end" '
        f'fill="#0f172a" font-size="10.8" font-weight="700">RK-Means K=24</text>'
    )
    chart_svg.append(
        f'    <text x="{bar_left - 8:.1f}" y="{y_k24 + 26:.1f}" text-anchor="end" '
        f'fill="#64748b" font-size="9.2">(L={levels}, {n_seeds} seeds)</text>'
    )
    chart_svg.append(
        f'    <rect x="{bar_left:.1f}" y="{y_k24:.1f}" width="{w_k24_item:.1f}" height="16" rx="3" fill="#4f46e5"/>'
    )
    # +/-1 std whisker for K=24 item_hit
    if k24_item_hit_std > 0.0:
        x_lo = x_px(k24_item_hit - k24_item_hit_std)
        x_hi = x_px(k24_item_hit + k24_item_hit_std)
        ym = y_k24 + 8.0
        chart_svg.append(
            f'    <line x1="{x_lo:.1f}" y1="{ym:.1f}" x2="{x_hi:.1f}" y2="{ym:.1f}" stroke="#1e1b4b" stroke-width="1.3"/>'
        )
        chart_svg.append(
            f'    <line x1="{x_lo:.1f}" y1="{ym - 3:.1f}" x2="{x_lo:.1f}" y2="{ym + 3:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
        )
        chart_svg.append(
            f'    <line x1="{x_hi:.1f}" y1="{ym - 3:.1f}" x2="{x_hi:.1f}" y2="{ym + 3:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
        )
    chart_svg.append(
        f'    <text x="{max(bar_left + w_k24_item, x_px(k24_item_hit + k24_item_hit_std)) + 6:.1f}" y="{y_k24 + 12:.1f}" '
        f'fill="#312e81" font-size="10.2" font-weight="700">{k24_item_hit:.4f} ± {k24_item_hit_std:.4f}</text>'
    )
    # Distinct unadjusted sid_hit bar for K=24
    chart_svg.append(
        f'    <rect x="{bar_left:.1f}" y="{y_k24 + 19:.1f}" width="{w_k24_sid:.1f}" height="12" rx="2" '
        f'fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>'
    )
    chart_svg.append(
        f'    <text x="{bar_left + w_k24_sid + 6:.1f}" y="{y_k24 + 28.5:.1f}" '
        f'fill="#4338ca" font-size="9.3">SID hit: {k24_sid_hit:.4f}</text>'
    )

    # Row 3: RK-Means K=12 (CCE item_hit + distinct unadjusted sid_hit)
    y_k12 = 276.0
    w_k12_item = x_px(k12_item_hit) - bar_left
    w_k12_sid = x_px(k12_sid_hit) - bar_left
    chart_svg.append(
        f'    <text x="{bar_left - 8:.1f}" y="{y_k12 + 12:.1f}" text-anchor="end" '
        f'fill="#0f172a" font-size="10.8" font-weight="700">RK-Means K=12</text>'
    )
    chart_svg.append(
        f'    <text x="{bar_left - 8:.1f}" y="{y_k12 + 26:.1f}" text-anchor="end" '
        f'fill="#64748b" font-size="9.2">(L={levels}, {n_seeds} seeds)</text>'
    )
    chart_svg.append(
        f'    <rect x="{bar_left:.1f}" y="{y_k12:.1f}" width="{w_k12_item:.1f}" height="16" rx="3" fill="#4f46e5"/>'
    )
    if k12_item_hit_std > 0.0:
        x_lo = x_px(k12_item_hit - k12_item_hit_std)
        x_hi = x_px(k12_item_hit + k12_item_hit_std)
        ym = y_k12 + 8.0
        chart_svg.append(
            f'    <line x1="{x_lo:.1f}" y1="{ym:.1f}" x2="{x_hi:.1f}" y2="{ym:.1f}" stroke="#1e1b4b" stroke-width="1.3"/>'
        )
        chart_svg.append(
            f'    <line x1="{x_lo:.1f}" y1="{ym - 3:.1f}" x2="{x_lo:.1f}" y2="{ym + 3:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
        )
        chart_svg.append(
            f'    <line x1="{x_hi:.1f}" y1="{ym - 3:.1f}" x2="{x_hi:.1f}" y2="{ym + 3:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
        )
    chart_svg.append(
        f'    <text x="{max(bar_left + w_k12_item, x_px(k12_item_hit + k12_item_hit_std)) + 6:.1f}" y="{y_k12 + 12:.1f}" '
        f'fill="#312e81" font-size="10.2" font-weight="700">{k12_item_hit:.4f} ± {k12_item_hit_std:.4f}</text>'
    )
    chart_svg.append(
        f'    <rect x="{bar_left:.1f}" y="{y_k12 + 19:.1f}" width="{w_k12_sid:.1f}" height="12" rx="2" '
        f'fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>'
    )
    chart_svg.append(
        f'    <text x="{bar_left + w_k12_sid + 6:.1f}" y="{y_k12 + 28.5:.1f}" '
        f'fill="#4338ca" font-size="9.3">SID hit: {k12_sid_hit:.4f}</text>'
    )

    # Row 4: Train popularity
    y_pop = 328.0
    w_pop = x_px(h_pop) - bar_left
    chart_svg.append(
        f'    <text x="{bar_left - 8:.1f}" y="{y_pop + 13:.1f}" text-anchor="end" '
        f'fill="#0f172a" font-size="10.8" font-weight="700">Train popularity</text>'
    )
    chart_svg.append(
        f'    <rect x="{bar_left:.1f}" y="{y_pop:.1f}" width="{w_pop:.1f}" height="18" rx="3" fill="#64748b"/>'
    )
    chart_svg.append(
        f'    <text x="{bar_left + w_pop + 6:.1f}" y="{y_pop + 13:.1f}" '
        f'fill="#475569" font-size="10.5" font-weight="700">{h_pop:.4f}</text>'
    )

    # Right panel table rows
    table_rows = [
        ("Exact cosine", f"{h_exact:.4f}", "—", f"{exact_ndcg:.4f}", "upper ref"),
        (
            "RK-Means K=24",
            f"{k24_item_hit:.4f}",
            f"{k24_sid_hit:.4f}",
            f"{k24_item_ndcg:.4f}",
            f"{k24_coll * 100:.1f}% / {k24_hit_infl:.2f}×",
        ),
        (
            "RK-Means K=12",
            f"{k12_item_hit:.4f}",
            f"{k12_sid_hit:.4f}",
            f"{k12_item_ndcg:.4f}",
            f"{k12_coll * 100:.1f}% / {k12_hit_infl:.2f}×",
        ),
        ("Train popularity", f"{h_pop:.4f}", "—", f"{pop_ndcg:.4f}", "query-blind"),
    ]
    table_svg: list[str] = []
    ty = 184
    for method_label, item_h, sid_h, item_n, diag_str in table_rows:
        table_svg.append(
            f'    <text x="488" y="{ty}" fill="#0f172a" font-size="10.8" font-weight="700">{esc(method_label)}</text>'
        )
        table_svg.append(
            f'    <text x="642" y="{ty}" text-anchor="end" fill="#1e1b4b" font-size="10.8" font-weight="700">{esc(item_h)}</text>'
        )
        table_svg.append(
            f'    <text x="706" y="{ty}" text-anchor="end" fill="#4338ca" font-size="10.8">{esc(sid_h)}</text>'
        )
        table_svg.append(
            f'    <text x="774" y="{ty}" text-anchor="end" fill="#334155" font-size="10.8">{esc(item_n)}</text>'
        )
        table_svg.append(
            f'    <text x="886" y="{ty}" text-anchor="end" fill="#475569" font-size="10.3">{esc(diag_str)}</text>'
        )
        table_svg.append(
            f'    <line x1="488" y1="{ty + 8}" x2="886" y2="{ty + 8}" stroke="#f1f5f9"/>'
        )
        ty += 25

    c1_status = "PASS" if beats_pop else "FAIL"
    c2_status = "PASS" if retains_half else "FAIL"
    runtime_s = float(data["runtimes_ms"]["total"]) / 1000.0
    license_str = str(prov.get("license", "CC BY 4.0"))

    caption_text = (
        f"Zero-parameter scorer (not seq2seq) · description-only embeddings · one wholesale retailer · "
        f"{n_queries} queries · UCI Online Retail II ({license_str})."
    )
    footer_left = f"Measured offline CPU run ({runtime_s:.1f} s) · Chen (2012), DOI 10.24432/C5CG6D · CCE: Zhang et al."
    footer_right = "No novelty or trained-recommender generalization claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 476" width="920" height="476" role="img" aria-labelledby="e7-title e7-desc">',
            f'  <title id="e7-title">{esc(title)}</title>',
            f'  <desc id="e7-desc">Experiment E7 preregistered verdict: {esc(verdict)}. '
            f'At k={primary_k} on {n_queries} held-out retail basket queries (N={n_catalog} catalog items): '
            f'exact cosine item_hit@{primary_k} = {h_exact:.4f}, RK-Means K=24 CCE item_hit@{primary_k} = {k24_item_hit:.4f} '
            f'(unadjusted sid_hit@{primary_k} = {k24_sid_hit:.4f}), RK-Means K=12 CCE item_hit@{primary_k} = {k12_item_hit:.4f} '
            f'(unadjusted sid_hit@{primary_k} = {k12_sid_hit:.4f}), train popularity item_hit@{primary_k} = {h_pop:.4f}. '
            f'Retention vs exact = {ret_ratio * 100:.1f}% (below {min_ret * 100:.0f}% threshold). '
            f'Zero-parameter scorer (not seq2seq), description-only embeddings, one wholesale retailer, '
            f'UCI Online Retail II ({esc(license_str)}).</desc>',
            "  <defs>",
            '    <linearGradient id="e7hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="920" height="476" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="920" height="78" rx="14" fill="url(#e7hdr)"/>',
            '  <rect x="0" y="62" width="920" height="16" fill="url(#e7hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="33" fill="#ffffff" font-size="15.2" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="56" fill="#cbd5e1" font-size="11.0" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="692" y="15" width="204" height="48" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="794" y="34" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">PREREGISTERED: {esc(verdict)}</text>',
            f'    <text x="794" y="52" text-anchor="middle" fill="{badge_fg}" font-size="11.2" font-weight="700">Retention: {ret_ratio * 100:.1f}% of exact (&lt;{int(round(min_ret * 100))}%)</text>',
            "",
            "    <!-- Left Panel: Hit@10 Comparison -->",
            '    <rect x="20" y="94" width="438" height="316" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="36" y="117" fill="#0f172a" font-size="13.5" font-weight="700">Hit@{primary_k}: Exact vs. RK-Means CCE vs. Popularity</text>',
            f'    <text x="36" y="134" fill="#64748b" font-size="10.6">Per-query context-excluded CCE (mean ± 1 std, {n_seeds} seeds)</text>',
            '    <rect x="36" y="145" width="12" height="9" rx="2" fill="#4f46e5"/>',
            f'    <text x="53" y="153" fill="#334155" font-size="9.6" font-weight="600">item_hit@{primary_k} (CCE)</text>',
            '    <rect x="158" y="145" width="12" height="9" rx="2" fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>',
            f'    <text x="175" y="153" fill="#4338ca" font-size="9.6" font-weight="600">sid_hit@{primary_k} (unadjusted, inflated)</text>',
            *chart_svg,
            f'    <text x="281" y="394" text-anchor="middle" fill="#334155" font-size="10.8" font-weight="600">Hit@{primary_k} Rate (0-based linear scale)</text>',
            "",
            "    <!-- Right Panel: Exact Summary Table & Preregistered Verdict -->",
            '    <rect x="472" y="94" width="428" height="316" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="488" y="117" fill="#0f172a" font-size="13.5" font-weight="700">Exact Summary &amp; Diagnostics (k = {primary_k})</text>',
            f'    <text x="488" y="134" fill="#64748b" font-size="10.6">RK-Means means across seeds 0..2 · dup@{primary_k} = {max_dup:.4f}</text>',
            '    <text x="488" y="158" fill="#64748b" font-size="9.8" font-weight="700">Method</text>',
            '    <text x="642" y="158" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">Item Hit</text>',
            '    <text x="706" y="158" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">SID Hit</text>',
            '    <text x="774" y="158" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">Item NDCG</text>',
            '    <text x="886" y="158" text-anchor="end" fill="#64748b" font-size="9.8" font-weight="700">Coll. / Hit Infl.</text>',
            '    <line x1="488" y1="164" x2="886" y2="164" stroke="#cbd5e1"/>',
            *table_svg,
            f'    <text x="488" y="286" fill="#475569" font-size="9.8">Context-excl. invalid@{primary_k}: K=24 {k24_inv * 100:.2f}% · K=12 {k12_inv * 100:.2f}%</text>',
            f'    <text x="488" y="301" fill="#475569" font-size="9.8">Colliding target queries: K=24 {k24_coll_target * 100:.1f}% · K=12 {k12_coll_target * 100:.1f}%</text>',
            f'    <rect x="488" y="314" width="398" height="84" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="500" y="332" fill="{badge_fg}" font-size="11" font-weight="800">Preregistered Check ({esc(verdict)})</text>',
            f'    <text x="500" y="349" fill="#334155" font-size="10.1">C1: H_rk24 ({h_rk24:.4f}) &gt; H_pop ({h_pop:.4f}) — {c1_status} (+{h_rk24 - h_pop:.4f})</text>',
            f'    <text x="500" y="366" fill="#334155" font-size="10.1">C2: H_rk24 ({h_rk24:.4f}) ≥ {min_ret:.2f}×H_exact ({thresh_hit:.4f}) — {c2_status} ({ret_ratio * 100:.1f}%)</text>',
            f'    <text x="500" y="383" fill="#475569" font-size="9.6">K=12 sid_hit ({k12_sid_hit:.4f}) &gt; K=24 ({k24_sid_hit:.4f}) while item_hit is lower.</text>',
            "",
            f'    <text x="24" y="432" fill="#334155" font-size="9.8" font-weight="600">{esc(caption_text)}</text>',
            f'    <text x="24" y="454" fill="#64748b" font-size="10.0">{esc(footer_left)}</text>',
            f'    <text x="896" y="454" text-anchor="end" fill="#64748b" font-size="10.0">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e7_svg.py",
        description="Generate E7 shareable SVG strictly from real E7 JSON results.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E7 JSON results (default: {DEFAULT_INPUT}).",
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
        print(f"error: E7 JSON not found: {in_path}", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e7_svg(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E7 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
