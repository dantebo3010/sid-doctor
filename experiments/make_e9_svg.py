#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E9 JSON output.

Usage:
    python3 experiments/make_e9_svg.py \
        --input experiments/results/e9_online_retail_ii_hybrid.json \
        --output examples/e9-hybrid-retail.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e9_online_retail_ii_hybrid.json"
DEFAULT_OUTPUT = Path("examples") / "e9-hybrid-retail.svg"


def render_e9_svg(data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from an E9 results JSON dict.

    Compares primary-cutoff item_hit@K for E9 equal-energy hybrid embeddings
    (512-dim: 384-dim text + 128-dim collab) against reused E7 description-only
    embeddings (384-dim), reused E8 collaborative embeddings (128-dim), and
    train_popularity (reused_from_e7), with visually distinct exact cosine,
    CCE item_hit@K, and unadjusted sid_hit@K bars, exact summary metrics,
    preregistered two-conjunct verdict, and prominent scope limits.
    """
    cfg = data["config"]
    cs = data["cleaning_and_split"]
    hyp = data["hypothesis"]
    prov = data.get("provenance") or {}
    methods = data["methods"]
    reused = data["reused_single_signal_baselines"]
    reused_e7 = reused["e7_text"]
    reused_e8 = reused["e8_collab"]
    energy = data["hybrid_vectors"]["block_energy_diagnostics"]

    primary_k = int(cfg.get("primary_k", 10))
    primary_k_str = str(primary_k)
    n_seeds = len(cfg["seeds"])
    text_dim = int(cfg["text_dim"])
    collab_dim = int(cfg["collab_dim"])
    hybrid_dim = int(cfg["hybrid_dim"])
    n_catalog = int(cs["n_catalog"])
    n_queries = int(cs["n_queries_selected"])

    e9_exact_pk = methods["hybrid_exact_cosine"]["per_k"][primary_k_str]
    e9_rk_agg = methods["hybrid_rkmeans_constrained"]["aggregates"]
    e9_k24_pk = e9_rk_agg["24"]["per_k"][primary_k_str]
    e9_k12_pk = e9_rk_agg["12"]["per_k"][primary_k_str]
    e9_k24_diag = e9_rk_agg["24"]["diagnostics"]
    e9_k12_diag = e9_rk_agg["12"]["diagnostics"]

    e7_exact_pk = reused_e7["exact_cosine"]["per_k"][primary_k_str]
    e7_pop_pk = reused_e7["train_popularity"]["per_k"][primary_k_str]
    e7_rk_agg = reused_e7["rkmeans_constrained"]["aggregates"]
    e7_k24_pk = e7_rk_agg["24"]["per_k"][primary_k_str]
    e7_k12_pk = e7_rk_agg["12"]["per_k"][primary_k_str]
    e7_k24_diag = e7_rk_agg["24"]["diagnostics"]
    e7_k12_diag = e7_rk_agg["12"]["diagnostics"]

    e8_exact_pk = reused_e8["collab_exact_cosine"]["per_k"][primary_k_str]
    e8_rk_agg = reused_e8["collab_rkmeans_constrained"]["aggregates"]
    e8_k24_pk = e8_rk_agg["24"]["per_k"][primary_k_str]
    e8_k12_pk = e8_rk_agg["12"]["per_k"][primary_k_str]
    e8_k24_diag = e8_rk_agg["24"]["diagnostics"]
    e8_k12_diag = e8_rk_agg["12"]["diagnostics"]

    h_hybrid_exact = float(hyp["H_hybrid_exact"])
    h_hybrid_rk24 = float(hyp["H_hybrid_rk24"])
    h_best_exact = float(hyp["H_best_single_exact"])
    h_best_rk24 = float(hyp["H_best_single_rk24"])
    beats_exact = bool(hyp["beats_best_single_exact"])
    beats_rk24 = bool(hyp["beats_best_single_rk24"])
    delta_exact = float(hyp["delta_exact_vs_best_single"])
    delta_rk24 = float(hyp["delta_rk24_vs_best_single"])
    hybrid_ret_ratio = float(hyp["descriptive_retention_ratio_vs_hybrid_exact"])

    e7_exact_hit = float(e7_exact_pk["item_hit"])
    e7_exact_ndcg = float(e7_exact_pk["item_ndcg"])
    e8_exact_hit = float(e8_exact_pk["item_hit"])
    e8_exact_ndcg = float(e8_exact_pk["item_ndcg"])
    e9_exact_ndcg = float(e9_exact_pk["item_ndcg"])
    e7_pop_hit = float(e7_pop_pk["item_hit"])
    e7_pop_ndcg = float(e7_pop_pk["item_ndcg"])

    e9_k24_item_hit = float(e9_k24_pk["item_hit"]["mean"])
    e9_k24_item_std = float(e9_k24_pk["item_hit"]["std"])
    e9_k24_sid_hit = float(e9_k24_pk["sid_hit"]["mean"])
    e9_k24_item_ndcg = float(e9_k24_pk["item_ndcg"]["mean"])
    e9_k24_hit_infl = float(e9_k24_pk["hit_inflation_ratio"]["mean"])
    e9_k24_inv = float(e9_k24_pk["invalid_prediction_rate"]["mean"])
    e9_k24_dup = float(e9_k24_pk["duplicate_prediction_rate"]["mean"])
    e9_k24_coll = float(e9_k24_diag["pre_suffix_collision_rate"]["mean"])

    e9_k12_item_hit = float(e9_k12_pk["item_hit"]["mean"])
    e9_k12_item_std = float(e9_k12_pk["item_hit"]["std"])
    e9_k12_sid_hit = float(e9_k12_pk["sid_hit"]["mean"])
    e9_k12_item_ndcg = float(e9_k12_pk["item_ndcg"]["mean"])
    e9_k12_hit_infl = float(e9_k12_pk["hit_inflation_ratio"]["mean"])
    e9_k12_inv = float(e9_k12_pk["invalid_prediction_rate"]["mean"])
    e9_k12_dup = float(e9_k12_pk["duplicate_prediction_rate"]["mean"])
    e9_k12_coll = float(e9_k12_diag["pre_suffix_collision_rate"]["mean"])

    e8_k24_item_hit = float(e8_k24_pk["item_hit"]["mean"])
    e8_k24_item_std = float(e8_k24_pk["item_hit"]["std"])
    e8_k24_sid_hit = float(e8_k24_pk["sid_hit"]["mean"])
    e8_k24_item_ndcg = float(e8_k24_pk["item_ndcg"]["mean"])
    e8_k24_hit_infl = float(e8_k24_pk["hit_inflation_ratio"]["mean"])
    e8_k24_coll = float(e8_k24_diag["pre_suffix_collision_rate"]["mean"])

    e8_k12_item_hit = float(e8_k12_pk["item_hit"]["mean"])
    e8_k12_item_std = float(e8_k12_pk["item_hit"]["std"])
    e8_k12_sid_hit = float(e8_k12_pk["sid_hit"]["mean"])
    e8_k12_item_ndcg = float(e8_k12_pk["item_ndcg"]["mean"])
    e8_k12_hit_infl = float(e8_k12_pk["hit_inflation_ratio"]["mean"])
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

    e8_ret_ratio = e8_k24_item_hit / e8_exact_hit if e8_exact_hit > 0.0 else 0.0
    e7_ret_ratio = e7_k24_item_hit / e7_exact_hit if e7_exact_hit > 0.0 else 0.0

    verdict = str(hyp["verdict"]).upper()
    supported = verdict == "SUPPORTED"

    max_dup = max(e9_k24_dup, e9_k12_dup)
    text_energy_pct = float(energy["text_block_mean_energy"]) * 100.0
    collab_energy_pct = float(energy["collab_block_mean_energy"]) * 100.0
    runtime_s = float(data["runtimes_ms"]["total"]) / 1000.0
    license_str = str(prov.get("license", "CC BY 4.0"))

    badge_fg = "#059669" if supported else "#b91c1c"
    badge_bg = "#ecfdf5" if supported else "#fef2f2"

    esc = html.escape
    title = "sid-doctor E9 | Equal-Energy Hybrid (Text + Collab) Under RK-Means SIDs"
    subtitle = (
        f"UCI Online Retail II (temporal split) · N={n_catalog:,} catalog, "
        f"{n_queries:,} queries · E9 {hybrid_dim}d hybrid ({text_dim}d+{collab_dim}d) vs. E7* & E8†"
    )

    # Left panel horizontal bar chart (0-based linear scale)
    raw_max = max(
        0.30,
        h_hybrid_exact * 1.25,
        e7_exact_hit * 1.25,
        e8_exact_hit * 1.25,
        e9_k12_sid_hit * 1.25,
        e8_k12_sid_hit * 1.25,
    )
    steps = int(raw_max * 20) + (1 if raw_max * 20 > int(raw_max * 20) else 0)
    x_max = round(steps * 0.05, 2)
    bar_left = 132.0
    bar_right = 444.0
    bar_w = bar_right - bar_left
    chart_top = 164.0
    chart_bottom = 502.0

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
            f'    <text x="{bar_left - 8:.1f}" y="{y + 11.5:.1f}" text-anchor="end" '
            f'fill="#0f172a" font-size="10.0" font-weight="700">{esc(label)}</text>'
        )
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y:.1f}" width="{w:.1f}" height="15" rx="3" fill="{fill}"/>'
        )
        chart_svg.append(
            f'    <text x="{bar_left + w + 5:.1f}" y="{y + 11.5:.1f}" '
            f'fill="{text_fill}" font-size="9.8" font-weight="700">{val:.4f}</text>'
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
            f'    <text x="{bar_left - 8:.1f}" y="{y + 10.5:.1f}" text-anchor="end" '
            f'fill="#0f172a" font-size="10.0" font-weight="700">{esc(label)}</text>'
        )
        chart_svg.append(
            f'    <text x="{bar_left - 8:.1f}" y="{y + 22.5:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="8.6">(L=3, {n_seeds} seeds)</text>'
        )
        # Solid CCE item_hit bar
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y:.1f}" width="{w_item:.1f}" height="13" rx="3" fill="{item_fill}"/>'
        )
        if item_std > 0.0:
            x_lo = x_px(item_mean - item_std)
            x_hi = x_px(item_mean + item_std)
            ym = y + 6.5
            chart_svg.append(
                f'    <line x1="{x_lo:.1f}" y1="{ym:.1f}" x2="{x_hi:.1f}" y2="{ym:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
            )
            chart_svg.append(
                f'    <line x1="{x_lo:.1f}" y1="{ym - 2.8:.1f}" x2="{x_lo:.1f}" y2="{ym + 2.8:.1f}" stroke="#1e1b4b" stroke-width="1.1"/>'
            )
            chart_svg.append(
                f'    <line x1="{x_hi:.1f}" y1="{ym - 2.8:.1f}" x2="{x_hi:.1f}" y2="{ym + 2.8:.1f}" stroke="#1e1b4b" stroke-width="1.1"/>'
            )
        text_x = max(bar_left + w_item, x_px(item_mean + item_std)) + 5.0
        chart_svg.append(
            f'    <text x="{text_x:.1f}" y="{y + 10.5:.1f}" '
            f'fill="#312e81" font-size="9.4" font-weight="700">{item_mean:.4f} ± {item_std:.4f}</text>'
        )
        # Visually distinct dashed unadjusted sid_hit bar
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y + 15:.1f}" width="{w_sid:.1f}" height="10" rx="2" '
            f'fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>'
        )
        chart_svg.append(
            f'    <text x="{bar_left + w_sid + 5:.1f}" y="{y + 23.0:.1f}" '
            f'fill="#4338ca" font-size="8.8">SID: {sid_mean:.4f}</text>'
        )

    # Exact cosine rows
    add_exact_row(170.0, "E9 Hybrid exact", h_hybrid_exact, "#0f766e", "#0f766e")
    add_exact_row(192.0, "E7 Text exact*", e7_exact_hit, "#0d9488", "#0f766e")
    add_exact_row(214.0, "E8 Collab exact†", e8_exact_hit, "#14b8a6", "#0f766e")
    chart_svg.append(
        f'    <line x1="36" y1="236" x2="{bar_right:.1f}" y2="236" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # RK-Means K=24 rows
    add_rk_row(244.0, "E9 Hybrid K=24", e9_k24_item_hit, e9_k24_item_std, e9_k24_sid_hit, "#4f46e5")
    add_rk_row(280.0, "E8 Collab K=24†", e8_k24_item_hit, e8_k24_item_std, e8_k24_sid_hit, "#6366f1")
    add_rk_row(316.0, "E7 Text K=24*", e7_k24_item_hit, e7_k24_item_std, e7_k24_sid_hit, "#818cf8")
    chart_svg.append(
        f'    <line x1="36" y1="350" x2="{bar_right:.1f}" y2="350" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # RK-Means K=12 rows
    add_rk_row(358.0, "E9 Hybrid K=12", e9_k12_item_hit, e9_k12_item_std, e9_k12_sid_hit, "#4f46e5")
    add_rk_row(394.0, "E8 Collab K=12†", e8_k12_item_hit, e8_k12_item_std, e8_k12_sid_hit, "#6366f1")
    add_rk_row(430.0, "E7 Text K=12*", e7_k12_item_hit, e7_k12_item_std, e7_k12_sid_hit, "#818cf8")
    chart_svg.append(
        f'    <line x1="36" y1="464" x2="{bar_right:.1f}" y2="464" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # Train popularity row
    add_exact_row(474.0, "Train pop.*", e7_pop_hit, "#64748b", "#475569")

    # Right panel table rows
    table_rows = [
        ("E9 Hybrid exact", f"{h_hybrid_exact:.4f}", "—", f"{e9_exact_ndcg:.4f}", f"{hybrid_dim}d hybrid"),
        ("E7 Text exact*", f"{e7_exact_hit:.4f}", "—", f"{e7_exact_ndcg:.4f}", f"{text_dim}d text"),
        ("E8 Collab exact†", f"{e8_exact_hit:.4f}", "—", f"{e8_exact_ndcg:.4f}", f"{collab_dim}d collab"),
        (
            "E9 Hybrid K=24",
            f"{e9_k24_item_hit:.4f}",
            f"{e9_k24_sid_hit:.4f}",
            f"{e9_k24_item_ndcg:.4f}",
            f"{e9_k24_coll * 100:.1f}% / {e9_k24_hit_infl:.2f}×",
        ),
        (
            "E8 Collab K=24†",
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
            "E9 Hybrid K=12",
            f"{e9_k12_item_hit:.4f}",
            f"{e9_k12_sid_hit:.4f}",
            f"{e9_k12_item_ndcg:.4f}",
            f"{e9_k12_coll * 100:.1f}% / {e9_k12_hit_infl:.2f}×",
        ),
        (
            "E8 Collab K=12†",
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
    ty = 179
    for method_label, item_h, sid_h, item_n, diag_str in table_rows:
        table_svg.append(
            f'    <text x="494" y="{ty}" fill="#0f172a" font-size="10.0" font-weight="700">{esc(method_label)}</text>'
        )
        table_svg.append(
            f'    <text x="646" y="{ty}" text-anchor="end" fill="#1e1b4b" font-size="10.0" font-weight="700">{esc(item_h)}</text>'
        )
        table_svg.append(
            f'    <text x="708" y="{ty}" text-anchor="end" fill="#4338ca" font-size="10.0">{esc(sid_h)}</text>'
        )
        table_svg.append(
            f'    <text x="774" y="{ty}" text-anchor="end" fill="#334155" font-size="10.0">{esc(item_n)}</text>'
        )
        table_svg.append(
            f'    <text x="904" y="{ty}" text-anchor="end" fill="#475569" font-size="9.6">{esc(diag_str)}</text>'
        )
        table_svg.append(
            f'    <line x1="494" y1="{ty + 6}" x2="904" y2="{ty + 6}" stroke="#f1f5f9"/>'
        )
        ty += 21

    c1_status = "PASS" if beats_exact else "FAIL"
    c2_status = "PASS" if beats_rk24 else "FAIL"
    if supported:
        badge_sub = f"Both &gt; best single"
    elif beats_exact and not beats_rk24:
        badge_sub = f"K=24 CCE {h_hybrid_rk24:.4f} ≤ {h_best_rk24:.4f}"
    elif not beats_exact and beats_rk24:
        badge_sub = f"Exact {h_hybrid_exact:.4f} ≤ {h_best_exact:.4f}"
    else:
        badge_sub = "Both conjuncts failed"

    caption_text = (
        f"Zero-parameter scorer (not seq2seq) · untuned 50/50 recipe ({text_dim}d+{collab_dim}d={hybrid_dim}d) · "
        f"1 UK wholesale corpus · {n_queries} queries · UCI Online Retail II ({license_str})."
    )
    footer_left = (
        f"Measured offline CPU run ({runtime_s:.1f} s) · Chen (2012), DOI 10.24432/C5CG6D · "
        f"CCE: Zhang et al. (arXiv:2605.25330v2)"
    )
    footer_right = "No novelty or general claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 616" width="940" height="616" role="img" aria-labelledby="e9-title e9-desc">',
            f'  <title id="e9-title">{esc(title)}</title>',
            f'  <desc id="e9-desc">Experiment E9 preregistered verdict: {esc(verdict)}. '
            f'At k={primary_k} on {n_queries} held-out retail basket queries (N={n_catalog} catalog items): '
            f'E9 equal-energy {hybrid_dim}-dim hybrid exact cosine item_hit@{primary_k} = {h_hybrid_exact:.4f} '
            f'vs best single-signal exact (reused E7 text) = {h_best_exact:.4f} '
            f'(Conjunct 1 {c1_status}, delta {delta_exact:+.4f}); '
            f'E9 hybrid RK-Means K=24 CCE item_hit@{primary_k} = {e9_k24_item_hit:.4f} '
            f'(unadjusted sid_hit@{primary_k} = {e9_k24_sid_hit:.4f}) '
            f'vs best single-signal K=24 CCE (reused E8 collab) = {h_best_rk24:.4f} '
            f'(Conjunct 2 {c2_status}, delta {delta_rk24:+.4f}); '
            f'E9 K=12 CCE item_hit@{primary_k} = {e9_k12_item_hit:.4f} (unadjusted sid_hit@{primary_k} = {e9_k12_sid_hit:.4f}). '
            f'Descriptive retention vs own exact: {hybrid_ret_ratio * 100:.1f}% (E9 hybrid) vs {e8_ret_ratio * 100:.1f}% (E8 collab) and {e7_ret_ratio * 100:.1f}% (E7 text). '
            f'Zero-parameter scorer (not seq2seq), single untuned 50/50 recipe, differing block dims ({text_dim}d+{collab_dim}d={hybrid_dim}d), '
            f'one UK wholesale corpus, UCI Online Retail II ({esc(license_str)}).</desc>',
            "  <defs>",
            '    <linearGradient id="e9hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="940" height="616" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="940" height="78" rx="14" fill="url(#e9hdr)"/>',
            '  <rect x="0" y="62" width="940" height="16" fill="url(#e9hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="33" fill="#ffffff" font-size="14.8" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="56" fill="#cbd5e1" font-size="10.6" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="706" y="15" width="210" height="48" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="811" y="34" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">PREREGISTERED: {esc(verdict)}</text>',
            f'    <text x="811" y="52" text-anchor="middle" fill="{badge_fg}" font-size="10.5" font-weight="700">{badge_sub}</text>',
            "",
            "    <!-- Left Panel: Hit@10 Comparison -->",
            '    <rect x="20" y="94" width="444" height="462" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="36" y="117" fill="#0f172a" font-size="13.0" font-weight="700">Hit@{primary_k}: E9 Hybrid ({hybrid_dim}d) vs. E7* &amp; E8†</text>',
            f'    <text x="36" y="133" fill="#64748b" font-size="10.0">Per-query context-excluded CCE (mean ± 1 std, {n_seeds} seeds; *E7, †E8 reused)</text>',
            '    <rect x="36" y="144" width="11" height="9" rx="2" fill="#0f766e"/>',
            f'    <text x="51" y="152" fill="#0f766e" font-size="9.3" font-weight="600">Exact item_hit@{primary_k}</text>',
            '    <rect x="150" y="144" width="11" height="9" rx="2" fill="#4f46e5"/>',
            f'    <text x="165" y="152" fill="#312e81" font-size="9.3" font-weight="600">CCE item_hit@{primary_k}</text>',
            '    <rect x="262" y="144" width="11" height="9" rx="2" fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>',
            f'    <text x="277" y="152" fill="#4338ca" font-size="9.3" font-weight="600">sid_hit@{primary_k} (unadj., inflated)</text>',
            *chart_svg,
            f'    <text x="288" y="542" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">Hit@{primary_k} Rate (0-based linear scale)</text>',
            "",
            "    <!-- Right Panel: Exact Summary Table & Preregistered Verdict -->",
            '    <rect x="478" y="94" width="442" height="462" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="494" y="117" fill="#0f172a" font-size="13.0" font-weight="700">Exact Summary &amp; Preregistered Check (k = {primary_k})</text>',
            f'    <text x="494" y="133" fill="#64748b" font-size="10.0">RK-Means means across seeds 0..2 · dup@{primary_k} = {max_dup:.4f} · *E7, †E8 reused</text>',
            '    <text x="494" y="156" fill="#64748b" font-size="9.6" font-weight="700">Method</text>',
            '    <text x="646" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Item Hit</text>',
            '    <text x="708" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">SID Hit</text>',
            '    <text x="774" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Item NDCG</text>',
            '    <text x="904" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Coll. / Hit Infl.</text>',
            '    <line x1="494" y1="162" x2="904" y2="162" stroke="#cbd5e1"/>',
            *table_svg,
            f'    <text x="494" y="396" fill="#475569" font-size="9.5">E9 invalid@{primary_k}: K=24 {e9_k24_inv * 100:.2f}% · K=12 {e9_k12_inv * 100:.2f}% · Block energy: {text_energy_pct:.1f}% / {collab_energy_pct:.1f}%</text>',
            f'    <rect x="494" y="408" width="410" height="134" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="506" y="426" fill="{badge_fg}" font-size="10.6" font-weight="800">Preregistered Check ({esc(verdict)} — both conjuncts required)</text>',
            f'    <text x="506" y="444" fill="#334155" font-size="9.7">C1: H_hybrid_exact ({h_hybrid_exact:.4f}) &gt; H_best_exact ({h_best_exact:.4f}, E7*) — {c1_status} ({delta_exact:+.4f})</text>',
            f'    <text x="506" y="461" fill="#334155" font-size="9.7">C2: H_hybrid_rk24 ({h_hybrid_rk24:.4f}) &gt; H_best_rk24 ({h_best_rk24:.4f}, E8†) — {c2_status} ({delta_rk24:+.4f})</text>',
            f'    <text x="506" y="480" fill="#475569" font-size="9.2">Descriptive only: hybrid K=24 retains {hybrid_ret_ratio * 100:.1f}% of hybrid exact (E8: {e8_ret_ratio * 100:.1f}%, E7: {e7_ret_ratio * 100:.1f}%).</text>',
            f'    <text x="506" y="497" fill="#475569" font-size="9.2">K=12 sid_hit ({e9_k12_sid_hit:.4f}) &gt; K=24 ({e9_k24_sid_hit:.4f}) while CCE item_hit is lower ({e9_k12_item_hit:.4f} vs {e9_k24_item_hit:.4f}).</text>',
            f'    <text x="506" y="514" fill="#475569" font-size="9.1">Limits: 1 untuned 50/50 recipe · differing block dims ({text_dim}d+{collab_dim}d={hybrid_dim}d) · {n_queries} queries.</text>',
            f'    <text x="506" y="531" fill="#475569" font-size="9.1">Zero-parameter scorer (not seq2seq) · 1 UK wholesale corpus · no general claim.</text>',
            "",
            f'    <text x="24" y="576" fill="#334155" font-size="9.5" font-weight="600">{esc(caption_text)}</text>',
            f'    <text x="24" y="598" fill="#64748b" font-size="9.8">{esc(footer_left)}</text>',
            f'    <text x="916" y="598" text-anchor="end" fill="#64748b" font-size="9.8">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_e9_svg.py",
        description="Generate E9 shareable SVG strictly from real E9 JSON results.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E9 JSON results (default: {DEFAULT_INPUT}).",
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
        print(f"error: E9 JSON not found: {in_path}", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e9_svg(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E9 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
