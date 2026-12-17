#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E8 JSON output.

Usage:
    python3 experiments/make_e8_svg.py \
        --input experiments/results/e8_online_retail_ii_collab.json \
        --output examples/e8-collab-retail.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e8_online_retail_ii_collab.json"
DEFAULT_OUTPUT = Path("examples") / "e8-collab-retail.svg"


def render_e8_svg(data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from an E8 results JSON dict.

    Compares primary-cutoff item_hit@K for E8 collaborative embeddings
    (128-dim) against reused E7 description-only embeddings (384-dim) and
    train_popularity (reused_from_e7), with visually distinct exact cosine,
    CCE item_hit@K, and unadjusted sid_hit@K bars, exact summary metrics,
    preregistered two-conjunct verdict, and prominent scope limits.
    """
    cfg = data["config"]
    cs = data["cleaning_and_split"]
    hyp = data["hypothesis"]
    prov = data.get("provenance") or {}
    methods = data["methods"]
    reused_e7 = data["reused_e7_baselines"]
    eig = data["collaborative_vectors"]["eigenvalue_summary"]

    primary_k = int(cfg.get("primary_k", 10))
    primary_k_str = str(primary_k)
    n_seeds = len(cfg["seeds"])
    collab_dim = int(cfg["embedding_dim"])
    n_catalog = int(cs["n_catalog"])
    n_queries = int(cs["n_queries_selected"])

    e8_exact_pk = methods["collab_exact_cosine"]["per_k"][primary_k_str]
    e8_rk_agg = methods["collab_rkmeans_constrained"]["aggregates"]
    e8_k24_pk = e8_rk_agg["24"]["per_k"][primary_k_str]
    e8_k12_pk = e8_rk_agg["12"]["per_k"][primary_k_str]
    e8_k24_diag = e8_rk_agg["24"]["diagnostics"]
    e8_k12_diag = e8_rk_agg["12"]["diagnostics"]

    e7_exact_pk = reused_e7["exact_cosine"]["per_k"][primary_k_str]
    e7_pop_pk = reused_e7["train_popularity"]["per_k"][primary_k_str]
    e7_rk_agg = reused_e7["rkmeans_constrained"]["aggregates"]
    e7_k24_pk = e7_rk_agg["24"]["per_k"][primary_k_str]
    e7_k12_pk = e7_rk_agg["12"]["per_k"][primary_k_str]
    e7_k24_diag = e7_rk_agg["24"]["diagnostics"]
    e7_k12_diag = e7_rk_agg["12"]["diagnostics"]

    h_collab_exact = float(hyp["H_collab_exact"])
    h_collab_rk24 = float(hyp["H_collab_rk24"])
    h_e7_exact = float(hyp["H_e7_exact"])
    h_e7_rk24 = float(hyp["H_e7_rk24"])
    beats_e7_exact = bool(hyp["beats_e7_exact"])
    beats_e7_rk24 = bool(hyp["beats_e7_rk24"])
    delta_exact = float(hyp["delta_exact_vs_e7"])
    delta_rk24 = float(hyp["delta_rk24_vs_e7"])
    collab_ret_ratio = float(hyp["descriptive_retention_ratio_vs_collab_exact"])
    e7_ret_ratio = h_e7_rk24 / h_e7_exact if h_e7_exact > 0.0 else 0.0
    verdict = str(hyp["verdict"]).upper()
    supported = verdict == "SUPPORTED"

    e8_exact_ndcg = float(e8_exact_pk["item_ndcg"])
    e7_exact_ndcg = float(e7_exact_pk["item_ndcg"])
    e7_pop_hit = float(e7_pop_pk["item_hit"])
    e7_pop_ndcg = float(e7_pop_pk["item_ndcg"])

    e8_k24_item_hit = float(e8_k24_pk["item_hit"]["mean"])
    e8_k24_item_std = float(e8_k24_pk["item_hit"]["std"])
    e8_k24_sid_hit = float(e8_k24_pk["sid_hit"]["mean"])
    e8_k24_item_ndcg = float(e8_k24_pk["item_ndcg"]["mean"])
    e8_k24_hit_infl = float(e8_k24_pk["hit_inflation_ratio"]["mean"])
    e8_k24_inv = float(e8_k24_pk["invalid_prediction_rate"]["mean"])
    e8_k24_dup = float(e8_k24_pk["duplicate_prediction_rate"]["mean"])
    e8_k24_coll = float(e8_k24_diag["pre_suffix_collision_rate"]["mean"])

    e8_k12_item_hit = float(e8_k12_pk["item_hit"]["mean"])
    e8_k12_item_std = float(e8_k12_pk["item_hit"]["std"])
    e8_k12_sid_hit = float(e8_k12_pk["sid_hit"]["mean"])
    e8_k12_item_ndcg = float(e8_k12_pk["item_ndcg"]["mean"])
    e8_k12_hit_infl = float(e8_k12_pk["hit_inflation_ratio"]["mean"])
    e8_k12_inv = float(e8_k12_pk["invalid_prediction_rate"]["mean"])
    e8_k12_dup = float(e8_k12_pk["duplicate_prediction_rate"]["mean"])
    e8_k12_coll = float(e8_k12_diag["pre_suffix_collision_rate"]["mean"])

    e7_k24_item_hit = float(e7_k24_pk["item_hit"]["mean"])
    e7_k24_item_std = float(e7_k24_pk["item_hit"]["std"])
    e7_k24_sid_hit = float(e7_k24_pk["sid_hit"]["mean"])
    e7_k24_item_ndcg = float(e7_k24_pk["item_ndcg"]["mean"])
    e7_k24_hit_infl = float(e7_k24_pk["hit_inflation_ratio"]["mean"])
    e7_k24_coll = float(e7_k24_diag["pre_suffix_collision_rate"]["mean"])

    e7_k12_item_hit = float(e7_k12_pk["item_hit"]["mean"])
    e7_k12_item_std = float(e7_k12_pk["item_hit"]["std"])
    e7_k12_sid_hit = float(e7_k12_pk["sid_hit"]["mean"])
    e7_k12_item_ndcg = float(e7_k12_pk["item_ndcg"]["mean"])
    e7_k12_hit_infl = float(e7_k12_pk["hit_inflation_ratio"]["mean"])
    e7_k12_coll = float(e7_k12_diag["pre_suffix_collision_rate"]["mean"])

    max_dup = max(e8_k24_dup, e8_k12_dup)
    captured_trace_pct = float(eig["captured_trace_fraction"]) * 100.0
    runtime_s = float(data["runtimes_ms"]["total"]) / 1000.0
    license_str = str(prov.get("license", "CC BY 4.0"))

    badge_fg = "#059669" if supported else "#b91c1c"
    badge_bg = "#ecfdf5" if supported else "#fef2f2"

    esc = html.escape
    title = "sid-doctor E8 | Collaborative vs. Text Embeddings Under RK-Means SIDs"
    subtitle = (
        f"UCI Online Retail II (temporal split) · N={n_catalog:,} catalog, "
        f"{n_queries:,} queries · E8 {collab_dim}-dim collab vs. E7 384-dim text (reused)"
    )

    # Left panel horizontal bar chart (0-based linear scale)
    raw_max = max(
        0.30,
        h_collab_exact * 1.25,
        h_e7_exact * 1.25,
        e8_k12_sid_hit * 1.25,
        e8_k24_sid_hit * 1.25,
    )
    # Round up cleanly to nearest 0.05
    steps = int(raw_max * 20) + (1 if raw_max * 20 > int(raw_max * 20) else 0)
    x_max = round(steps * 0.05, 2)
    bar_left = 132.0
    bar_right = 444.0
    bar_w = bar_right - bar_left
    chart_top = 166.0
    chart_bottom = 424.0

    def x_px(val: float) -> float:
        clamped = max(0.0, min(x_max, val))
        return bar_left + (clamped / x_max) * bar_w

    chart_svg: list[str] = []

    # Vertical gridlines every 0.05
    n_ticks = int(round(x_max / 0.05))
    for idx in range(n_ticks + 1):
        val = 0.05 * idx
        xp = x_px(val)
        chart_svg.append(
            f'    <line x1="{xp:.1f}" y1="{chart_top:.1f}" x2="{xp:.1f}" y2="{chart_bottom:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        chart_svg.append(
            f'    <text x="{xp:.1f}" y="{chart_bottom + 14:.1f}" text-anchor="middle" '
            f'fill="#64748b" font-size="9.6">{val:.2f}</text>'
        )

    # Axes
    chart_svg.append(
        f'    <line x1="{bar_left:.1f}" y1="{chart_bottom:.1f}" x2="{bar_right:.1f}" y2="{chart_bottom:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2"/>'
    )
    chart_svg.append(
        f'    <line x1="{bar_left:.1f}" y1="{chart_top:.1f}" x2="{bar_left:.1f}" y2="{chart_bottom:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2"/>'
    )

    def add_exact_row(y: float, label: str, val: float, fill: str, text_fill: str) -> None:
        w = x_px(val) - bar_left
        chart_svg.append(
            f'    <text x="{bar_left - 8:.1f}" y="{y + 12:.1f}" text-anchor="end" '
            f'fill="#0f172a" font-size="10.2" font-weight="700">{esc(label)}</text>'
        )
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y:.1f}" width="{w:.1f}" height="16" rx="3" fill="{fill}"/>'
        )
        chart_svg.append(
            f'    <text x="{bar_left + w + 5:.1f}" y="{y + 12:.1f}" '
            f'fill="{text_fill}" font-size="10.0" font-weight="700">{val:.4f}</text>'
        )

    def add_rk_row(
        y: float,
        label: str,
        item_mean: float,
        item_std: float,
        sid_mean: float,
        item_fill: str,
    ) -> None:
        w_item = x_px(item_mean) - bar_left
        w_sid = x_px(sid_mean) - bar_left
        chart_svg.append(
            f'    <text x="{bar_left - 8:.1f}" y="{y + 11:.1f}" text-anchor="end" '
            f'fill="#0f172a" font-size="10.2" font-weight="700">{esc(label)}</text>'
        )
        chart_svg.append(
            f'    <text x="{bar_left - 8:.1f}" y="{y + 24:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="8.8">(L=3, {n_seeds} seeds)</text>'
        )
        # Solid CCE item_hit bar
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y:.1f}" width="{w_item:.1f}" height="14" rx="3" fill="{item_fill}"/>'
        )
        if item_std > 0.0:
            x_lo = x_px(item_mean - item_std)
            x_hi = x_px(item_mean + item_std)
            ym = y + 7.0
            chart_svg.append(
                f'    <line x1="{x_lo:.1f}" y1="{ym:.1f}" x2="{x_hi:.1f}" y2="{ym:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
            )
            chart_svg.append(
                f'    <line x1="{x_lo:.1f}" y1="{ym - 3:.1f}" x2="{x_lo:.1f}" y2="{ym + 3:.1f}" stroke="#1e1b4b" stroke-width="1.1"/>'
            )
            chart_svg.append(
                f'    <line x1="{x_hi:.1f}" y1="{ym - 3:.1f}" x2="{x_hi:.1f}" y2="{ym + 3:.1f}" stroke="#1e1b4b" stroke-width="1.1"/>'
            )
        text_x = max(bar_left + w_item, x_px(item_mean + item_std)) + 5.0
        chart_svg.append(
            f'    <text x="{text_x:.1f}" y="{y + 11:.1f}" '
            f'fill="#312e81" font-size="9.6" font-weight="700">{item_mean:.4f} ± {item_std:.4f}</text>'
        )
        # Visually distinct dashed unadjusted sid_hit bar
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y + 16:.1f}" width="{w_sid:.1f}" height="11" rx="2" '
            f'fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>'
        )
        chart_svg.append(
            f'    <text x="{bar_left + w_sid + 5:.1f}" y="{y + 24.5:.1f}" '
            f'fill="#4338ca" font-size="9.0">SID: {sid_mean:.4f}</text>'
        )

    # Exact cosine rows
    add_exact_row(174.0, "E8 Collab exact", h_collab_exact, "#0f766e", "#0f766e")
    add_exact_row(198.0, "E7 Text exact*", h_e7_exact, "#0d9488", "#0f766e")
    chart_svg.append(
        f'    <line x1="36" y1="222" x2="{bar_right:.1f}" y2="222" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # RK-Means K=24 rows
    add_rk_row(230.0, "E8 Collab K=24", e8_k24_item_hit, e8_k24_item_std, e8_k24_sid_hit, "#4f46e5")
    add_rk_row(270.0, "E7 Text K=24*", e7_k24_item_hit, e7_k24_item_std, e7_k24_sid_hit, "#6366f1")
    chart_svg.append(
        f'    <line x1="36" y1="306" x2="{bar_right:.1f}" y2="306" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # RK-Means K=12 rows
    add_rk_row(314.0, "E8 Collab K=12", e8_k12_item_hit, e8_k12_item_std, e8_k12_sid_hit, "#4f46e5")
    add_rk_row(354.0, "E7 Text K=12*", e7_k12_item_hit, e7_k12_item_std, e7_k12_sid_hit, "#6366f1")
    chart_svg.append(
        f'    <line x1="36" y1="390" x2="{bar_right:.1f}" y2="390" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # Train popularity row
    add_exact_row(398.0, "Train pop.*", e7_pop_hit, "#64748b", "#475569")

    # Right panel table rows
    table_rows = [
        ("E8 Collab exact", f"{h_collab_exact:.4f}", "—", f"{e8_exact_ndcg:.4f}", f"{collab_dim}d collab"),
        ("E7 Text exact*", f"{h_e7_exact:.4f}", "—", f"{e7_exact_ndcg:.4f}", "384d text"),
        (
            "E8 Collab K=24",
            f"{e8_k24_item_hit:.4f}",
            f"{e8_k24_sid_hit:.4f}",
            f"{e8_k24_item_ndcg:.4f}",
            f"{e8_k24_coll * 100:.1f}% / {e8_k24_hit_infl:.2f}×",
        ),
        (
            "E7 Text K=24*",
            f"{e7_k24_item_hit:.4f}",
            f"{e7_k24_sid_hit:.4f}",
            f"{e7_k24_item_ndcg:.4f}",
            f"{e7_k24_coll * 100:.1f}% / {e7_k24_hit_infl:.2f}×",
        ),
        (
            "E8 Collab K=12",
            f"{e8_k12_item_hit:.4f}",
            f"{e8_k12_sid_hit:.4f}",
            f"{e8_k12_item_ndcg:.4f}",
            f"{e8_k12_coll * 100:.1f}% / {e8_k12_hit_infl:.2f}×",
        ),
        (
            "E7 Text K=12*",
            f"{e7_k12_item_hit:.4f}",
            f"{e7_k12_sid_hit:.4f}",
            f"{e7_k12_item_ndcg:.4f}",
            f"{e7_k12_coll * 100:.1f}% / {e7_k12_hit_infl:.2f}×",
        ),
        ("Train popularity*", f"{e7_pop_hit:.4f}", "—", f"{e7_pop_ndcg:.4f}", "query-blind"),
    ]
    table_svg: list[str] = []
    ty = 180
    for method_label, item_h, sid_h, item_n, diag_str in table_rows:
        table_svg.append(
            f'    <text x="494" y="{ty}" fill="#0f172a" font-size="10.2" font-weight="700">{esc(method_label)}</text>'
        )
        table_svg.append(
            f'    <text x="646" y="{ty}" text-anchor="end" fill="#1e1b4b" font-size="10.2" font-weight="700">{esc(item_h)}</text>'
        )
        table_svg.append(
            f'    <text x="708" y="{ty}" text-anchor="end" fill="#4338ca" font-size="10.2">{esc(sid_h)}</text>'
        )
        table_svg.append(
            f'    <text x="774" y="{ty}" text-anchor="end" fill="#334155" font-size="10.2">{esc(item_n)}</text>'
        )
        table_svg.append(
            f'    <text x="904" y="{ty}" text-anchor="end" fill="#475569" font-size="9.8">{esc(diag_str)}</text>'
        )
        table_svg.append(
            f'    <line x1="494" y1="{ty + 7}" x2="904" y2="{ty + 7}" stroke="#f1f5f9"/>'
        )
        ty += 23

    c1_status = "PASS" if beats_e7_exact else "FAIL"
    c2_status = "PASS" if beats_e7_rk24 else "FAIL"
    badge_sub = (
        f"Exact {h_collab_exact:.4f} &gt; {h_e7_exact:.4f}"
        if beats_e7_exact
        else f"Collab exact {h_collab_exact:.4f} ≤ {h_e7_exact:.4f}"
    )

    caption_text = (
        f"Zero-parameter scorer (not seq2seq) · {collab_dim}d collab vs. 384d text (unmatched dim) · "
        f"1 UK wholesale corpus · {n_queries} queries · UCI Online Retail II ({license_str})."
    )
    footer_left = (
        f"Measured offline CPU run ({runtime_s:.1f} s) · Chen (2012), DOI 10.24432/C5CG6D · "
        f"CCE: Zhang et al. (arXiv:2605.25330v2)"
    )
    footer_right = "No novelty or general claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 532" width="940" height="532" role="img" aria-labelledby="e8-title e8-desc">',
            f'  <title id="e8-title">{esc(title)}</title>',
            f'  <desc id="e8-desc">Experiment E8 preregistered verdict: {esc(verdict)}. '
            f'At k={primary_k} on {n_queries} held-out retail basket queries (N={n_catalog} catalog items): '
            f'E8 collaborative exact cosine item_hit@{primary_k} = {h_collab_exact:.4f} vs reused E7 text exact = {h_e7_exact:.4f} '
            f'(Conjunct 1 {c1_status}, delta {delta_exact:+.4f}); '
            f'E8 collaborative RK-Means K=24 CCE item_hit@{primary_k} = {e8_k24_item_hit:.4f} '
            f'(unadjusted sid_hit@{primary_k} = {e8_k24_sid_hit:.4f}) vs reused E7 text K=24 = {h_e7_rk24:.4f} '
            f'(Conjunct 2 {c2_status}, delta {delta_rk24:+.4f}); '
            f'E8 K=12 CCE item_hit@{primary_k} = {e8_k12_item_hit:.4f} (unadjusted sid_hit@{primary_k} = {e8_k12_sid_hit:.4f}). '
            f'Descriptive retention vs own exact: {collab_ret_ratio * 100:.1f}% (E8 collab) vs {e7_ret_ratio * 100:.1f}% (E7 text). '
            f'Zero-parameter scorer (not seq2seq), unmatched dimension ({collab_dim} vs 384), one UK wholesale corpus, '
            f'UCI Online Retail II ({esc(license_str)}).</desc>',
            "  <defs>",
            '    <linearGradient id="e8hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="940" height="532" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="940" height="78" rx="14" fill="url(#e8hdr)"/>',
            '  <rect x="0" y="62" width="940" height="16" fill="url(#e8hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="33" fill="#ffffff" font-size="15.0" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="56" fill="#cbd5e1" font-size="10.8" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="706" y="15" width="210" height="48" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="811" y="34" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">PREREGISTERED: {esc(verdict)}</text>',
            f'    <text x="811" y="52" text-anchor="middle" fill="{badge_fg}" font-size="10.5" font-weight="700">{badge_sub}</text>',
            "",
            "    <!-- Left Panel: Hit@10 Comparison -->",
            '    <rect x="20" y="94" width="444" height="374" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="36" y="117" fill="#0f172a" font-size="13.2" font-weight="700">Hit@{primary_k}: E8 Collab ({collab_dim}d) vs. E7 Text* (384d)</text>',
            f'    <text x="36" y="133" fill="#64748b" font-size="10.2">Per-query context-excluded CCE (mean ± 1 std, {n_seeds} seeds; *reused from E7)</text>',
            '    <rect x="36" y="144" width="11" height="9" rx="2" fill="#0f766e"/>',
            f'    <text x="51" y="152" fill="#0f766e" font-size="9.3" font-weight="600">Exact item_hit@{primary_k}</text>',
            '    <rect x="150" y="144" width="11" height="9" rx="2" fill="#4f46e5"/>',
            f'    <text x="165" y="152" fill="#312e81" font-size="9.3" font-weight="600">CCE item_hit@{primary_k}</text>',
            '    <rect x="262" y="144" width="11" height="9" rx="2" fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>',
            f'    <text x="277" y="152" fill="#4338ca" font-size="9.3" font-weight="600">sid_hit@{primary_k} (unadj., inflated)</text>',
            *chart_svg,
            f'    <text x="288" y="456" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">Hit@{primary_k} Rate (0-based linear scale)</text>',
            "",
            "    <!-- Right Panel: Exact Summary Table & Preregistered Verdict -->",
            '    <rect x="478" y="94" width="442" height="374" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="494" y="117" fill="#0f172a" font-size="13.2" font-weight="700">Exact Summary &amp; Preregistered Check (k = {primary_k})</text>',
            f'    <text x="494" y="133" fill="#64748b" font-size="10.2">RK-Means means across seeds 0..2 · dup@{primary_k} = {max_dup:.4f} · *reused from E7</text>',
            '    <text x="494" y="156" fill="#64748b" font-size="9.6" font-weight="700">Method</text>',
            '    <text x="646" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Item Hit</text>',
            '    <text x="708" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">SID Hit</text>',
            '    <text x="774" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Item NDCG</text>',
            '    <text x="904" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Coll. / Hit Infl.</text>',
            '    <line x1="494" y1="162" x2="904" y2="162" stroke="#cbd5e1"/>',
            *table_svg,
            f'    <text x="494" y="342" fill="#475569" font-size="9.6">E8 invalid@{primary_k}: K=24 {e8_k24_inv * 100:.2f}% · K=12 {e8_k12_inv * 100:.2f}% · Top-{collab_dim} Gram trace: {captured_trace_pct:.1f}%</text>',
            f'    <rect x="494" y="354" width="410" height="102" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="506" y="372" fill="{badge_fg}" font-size="10.8" font-weight="800">Preregistered Check ({esc(verdict)} — both conjuncts required)</text>',
            f'    <text x="506" y="390" fill="#334155" font-size="9.9">C1: H_collab_exact ({h_collab_exact:.4f}) &gt; H_e7_exact ({h_e7_exact:.4f}) — {c1_status} ({delta_exact:+.4f})</text>',
            f'    <text x="506" y="407" fill="#334155" font-size="9.9">C2: H_collab_rk24 ({h_collab_rk24:.4f}) &gt; H_e7_rk24 ({h_e7_rk24:.4f}) — {c2_status} ({delta_rk24:+.4f})</text>',
            f'    <text x="506" y="426" fill="#475569" font-size="9.4">Descriptive only: collab K=24 retains {collab_ret_ratio * 100:.1f}% of collab exact (E7: {e7_ret_ratio * 100:.1f}%).</text>',
            f'    <text x="506" y="443" fill="#475569" font-size="9.4">K=12 sid_hit ({e8_k12_sid_hit:.4f}) &gt; K=24 ({e8_k24_sid_hit:.4f}) while CCE item_hit is lower.</text>',
            "",
            f'    <text x="24" y="488" fill="#334155" font-size="9.5" font-weight="600">{esc(caption_text)}</text>',
            f'    <text x="24" y="510" fill="#64748b" font-size="9.8">{esc(footer_left)}</text>',
            f'    <text x="916" y="510" text-anchor="end" fill="#64748b" font-size="9.8">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e8_svg.py",
        description="Generate E8 shareable SVG strictly from real E8 JSON results.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E8 JSON results (default: {DEFAULT_INPUT}).",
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
        print(f"error: E8 JSON not found: {in_path}", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e8_svg(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E8 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
