#!/usr/bin/env python3
"""Generate a shareable SVG summary strictly from real E10 JSON output.

Usage:
    python3 experiments/make_e10_svg.py \
        --input experiments/results/e10_online_retail_ii_linear_sid.json \
        --output examples/e10-linear-sid-retail.svg
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_INPUT = Path("experiments") / "results" / "e10_online_retail_ii_linear_sid.json"
DEFAULT_OUTPUT = Path("examples") / "e10-linear-sid-retail.svg"


def render_e10_svg(data: dict[str, Any]) -> str:
    """Render a self-contained SVG strictly from an E10 results JSON dict.

    Compares primary-cutoff item_hit@K for E10's small trained linear
    autoregressive SID model (3 linear softmax heads, 300 full-batch GD epochs,
    K=24, L=3, seeds 0..2) against the reused E8 zero-parameter residual-centroid
    beam scorer and E8 exact cosine baseline, with visually distinct exact cosine,
    CCE item_hit@K, and unadjusted sid_hit@K bars, exact summary metrics,
    preregistered verdict, and prominent scope limits.
    """
    cfg = data["config"]
    cs = data["cleaning_and_split"]
    hyp = data["hypothesis"]
    prov = data.get("provenance") or {}
    e10_method = data["methods"]["linear_autoregressive_sid"]
    e10_runs = e10_method["per_seed_runs"]
    e10_agg = e10_method["aggregates"]
    reused_e8 = data["reused_e8_baseline"]

    primary_k = int(cfg.get("primary_k", 10))
    primary_k_str = str(primary_k)
    n_seeds = len(cfg["seeds"])
    n_catalog = int(cs["n_catalog"])
    n_queries = int(cs["n_queries_selected"])
    n_train_pairs = int(cs["n_train_pairs"])
    codebook_size = int(cfg["codebook_size"])
    levels = int(cfg["levels"])
    emb_dim = int(cfg["embedding_dim"])
    model_cfg = cfg["model"]
    epochs = int(model_cfg["epochs"])
    total_params = int(model_cfg["total_params_per_seed"])

    e10_pk = e10_agg["per_k"][primary_k_str]
    e10_k5 = e10_agg["per_k"]["5"]
    e10_diag = e10_agg["diagnostics"]
    e10_train = e10_agg["training"]

    e8_exact_pk = reused_e8["collab_exact_cosine"]["per_k"][primary_k_str]
    e8_rk_agg = reused_e8["collab_rkmeans_constrained_k24"]["aggregates"]
    e8_k24_pk = e8_rk_agg["per_k"][primary_k_str]
    e8_k24_k5 = e8_rk_agg["per_k"]["5"]

    h_trained = float(hyp["H_trained_rk24"])
    h_e8 = float(hyp["H_e8_rk24"])
    delta = float(hyp["delta"])
    beats_e8 = bool(hyp["beats_e8_rk24"])
    verdict = str(hyp["verdict"]).upper()
    supported = verdict == "SUPPORTED"

    e8_exact_hit = float(e8_exact_pk["item_hit"])
    e8_exact_ndcg = float(e8_exact_pk["item_ndcg"])

    e8_k24_item_hit = float(e8_k24_pk["item_hit"]["mean"])
    e8_k24_item_std = float(e8_k24_pk["item_hit"]["std"])
    e8_k24_sid_hit = float(e8_k24_pk["sid_hit"]["mean"])
    e8_k24_item_ndcg = float(e8_k24_pk["item_ndcg"]["mean"])
    e8_k24_hit_infl = float(e8_k24_pk["hit_inflation_ratio"]["mean"])
    e8_k24_inv = float(e8_k24_pk["invalid_prediction_rate"]["mean"])

    e8_k24_k5_item_hit = float(e8_k24_k5["item_hit"]["mean"])
    e8_k24_k5_sid_hit = float(e8_k24_k5["sid_hit"]["mean"])
    e8_k24_k5_item_ndcg = float(e8_k24_k5["item_ndcg"]["mean"])
    e8_k24_k5_hit_infl = float(e8_k24_k5["hit_inflation_ratio"]["mean"])

    e10_item_hit = float(e10_pk["item_hit"]["mean"])
    e10_item_std = float(e10_pk["item_hit"]["std"])
    e10_sid_hit = float(e10_pk["sid_hit"]["mean"])
    e10_item_ndcg = float(e10_pk["item_ndcg"]["mean"])
    e10_hit_infl = float(e10_pk["hit_inflation_ratio"]["mean"])
    e10_inv = float(e10_pk["invalid_prediction_rate"]["mean"])
    e10_dup = float(e10_pk["duplicate_prediction_rate"]["mean"])
    e10_coll = float(e10_diag["pre_suffix_collision_rate"]["mean"])

    e10_k5_item_hit = float(e10_k5["item_hit"]["mean"])
    e10_k5_sid_hit = float(e10_k5["sid_hit"]["mean"])
    e10_k5_item_ndcg = float(e10_k5["item_ndcg"]["mean"])
    e10_k5_hit_infl = float(e10_k5["hit_inflation_ratio"]["mean"])

    loss_start = float(e10_train["train_loss_start_total"]["mean"])
    loss_end = float(e10_train["train_loss_end_total"]["mean"])

    runtime_s = float(data["runtimes_ms"]["total"]) / 1000.0
    license_str = str(prov.get("license", "CC BY 4.0"))

    badge_fg = "#059669" if supported else "#b91c1c"
    badge_bg = "#ecfdf5" if supported else "#fef2f2"

    esc = html.escape
    title = "sid-doctor E10 | Trained Linear Autoregressive SID Model vs. E8 Zero-Parameter Scorer"
    subtitle = (
        f"UCI Online Retail II (temporal split) · N={n_catalog:,} catalog, "
        f"{n_train_pairs:,} train pairs, {n_queries:,} queries · K={codebook_size}, L={levels}, seeds 0..{n_seeds - 1}"
    )

    # Left panel horizontal bar chart (0-based linear scale)
    seed_sid_max = max(float(r["per_k"][primary_k_str]["sid_hit"]) for r in e10_runs)
    raw_max = max(
        0.25,
        e8_exact_hit * 1.25,
        e8_k24_sid_hit * 1.25,
        e10_sid_hit * 1.25,
        seed_sid_max * 1.25,
    )
    steps = int(raw_max * 20) + (1 if raw_max * 20 > int(raw_max * 20) else 0)
    x_max = round(steps * 0.05, 2)
    bar_left = 136.0
    bar_right = 444.0
    bar_w = bar_right - bar_left
    chart_top = 166.0
    chart_bottom = 496.0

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
            f'    <text x="{bar_left - 8:.1f}" y="{y + 12.0:.1f}" text-anchor="end" '
            f'fill="#0f172a" font-size="10.0" font-weight="700">{esc(label)}</text>'
        )
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y:.1f}" width="{w:.1f}" height="16" rx="3" fill="{fill}"/>'
        )
        chart_svg.append(
            f'    <text x="{bar_left + w + 5:.1f}" y="{y + 12.0:.1f}" '
            f'fill="{text_fill}" font-size="9.8" font-weight="700">{val:.4f}</text>'
        )

    def add_sid_row(
        y: float,
        label: str,
        sublabel: str,
        item_val: float,
        item_std: float | None,
        sid_val: float,
        item_fill: str,
        text_fill: str,
    ) -> None:
        w_item = x_px(item_val) - bar_left
        w_sid = x_px(sid_val) - bar_left
        chart_svg.append(
            f'    <text x="{bar_left - 8:.1f}" y="{y + 11.5:.1f}" text-anchor="end" '
            f'fill="#0f172a" font-size="10.0" font-weight="700">{esc(label)}</text>'
        )
        chart_svg.append(
            f'    <text x="{bar_left - 8:.1f}" y="{y + 24.5:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="8.6">{esc(sublabel)}</text>'
        )
        # Solid CCE item_hit bar
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y:.1f}" width="{w_item:.1f}" height="14" rx="3" fill="{item_fill}"/>'
        )
        if item_std is not None and item_std > 0.0:
            x_lo = x_px(item_val - item_std)
            x_hi = x_px(item_val + item_std)
            ym = y + 7.0
            chart_svg.append(
                f'    <line x1="{x_lo:.1f}" y1="{ym:.1f}" x2="{x_hi:.1f}" y2="{ym:.1f}" stroke="#1e1b4b" stroke-width="1.2"/>'
            )
            chart_svg.append(
                f'    <line x1="{x_lo:.1f}" y1="{ym - 2.8:.1f}" x2="{x_lo:.1f}" y2="{ym + 2.8:.1f}" stroke="#1e1b4b" stroke-width="1.1"/>'
            )
            chart_svg.append(
                f'    <line x1="{x_hi:.1f}" y1="{ym - 2.8:.1f}" x2="{x_hi:.1f}" y2="{ym + 2.8:.1f}" stroke="#1e1b4b" stroke-width="1.1"/>'
            )
            text_x = max(bar_left + w_item, x_hi) + 5.0
            val_label = f"{item_val:.4f} ± {item_std:.4f}"
        else:
            text_x = bar_left + w_item + 5.0
            val_label = f"{item_val:.4f}"
        chart_svg.append(
            f'    <text x="{text_x:.1f}" y="{y + 11.0:.1f}" '
            f'fill="{text_fill}" font-size="9.5" font-weight="700">{esc(val_label)}</text>'
        )
        # Visually distinct dashed unadjusted sid_hit bar
        chart_svg.append(
            f'    <rect x="{bar_left:.1f}" y="{y + 17:.1f}" width="{w_sid:.1f}" height="11" rx="2" '
            f'fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>'
        )
        chart_svg.append(
            f'    <text x="{bar_left + w_sid + 5:.1f}" y="{y + 25.5:.1f}" '
            f'fill="#4338ca" font-size="8.9">SID: {sid_val:.4f}</text>'
        )

    # Exact cosine reference (reused_from_e8)
    add_exact_row(176.0, "E8 Collab exact†", e8_exact_hit, "#0f766e", "#0f766e")
    chart_svg.append(
        f'    <line x1="36" y1="206" x2="{bar_right:.1f}" y2="206" stroke="#f1f5f9" stroke-width="1"/>'
    )

    # Primary comparison: E8 zero-parameter K=24 vs E10 trained linear K=24 (mean)
    add_sid_row(
        218.0,
        "E8 Zero-Param†",
        f"K={codebook_size}, L={levels} ({n_seeds} seeds)",
        e8_k24_item_hit,
        e8_k24_item_std,
        e8_k24_sid_hit,
        "#4f46e5",
        "#312e81",
    )
    add_sid_row(
        266.0,
        "E10 Linear SID",
        f"K={codebook_size}, L={levels} ({n_seeds} seeds)",
        e10_item_hit,
        e10_item_std,
        e10_sid_hit,
        "#be123c",
        "#881337",
    )
    chart_svg.append(
        f'    <line x1="36" y1="312" x2="{bar_right:.1f}" y2="312" stroke="#f1f5f9" stroke-width="1"/>'
    )
    chart_svg.append(
        '    <text x="36" y="328" fill="#64748b" font-size="9.4" font-weight="700">'
        "E10 Linear SID per-seed breakdown (descriptive only):</text>"
    )

    # Per-seed E10 rows
    seed_y = 340.0
    for run in e10_runs:
        s_idx = int(run["seed"])
        s_pk = run["per_k"][primary_k_str]
        s_unique = int(run["diagnostics"]["unique_catalog_sids"])
        add_sid_row(
            seed_y,
            f"E10 Seed {s_idx}",
            f"{s_unique:,} unique SIDs",
            float(s_pk["item_hit"]),
            None,
            float(s_pk["sid_hit"]),
            "#e11d48",
            "#881337",
        )
        seed_y += 48.0

    # Right panel table rows
    table_rows = [
        ("E8 Collab exact† (k=10)", f"{e8_exact_hit:.4f}", "—", f"{e8_exact_ndcg:.4f}", f"{emb_dim}d collab"),
        (
            "E8 Zero-Param K=24†",
            f"{e8_k24_item_hit:.4f}",
            f"{e8_k24_sid_hit:.4f}",
            f"{e8_k24_item_ndcg:.4f}",
            f"{e8_k24_hit_infl:.2f}×",
        ),
        (
            "E10 Linear K=24 (mean)",
            f"{e10_item_hit:.4f}",
            f"{e10_sid_hit:.4f}",
            f"{e10_item_ndcg:.4f}",
            f"{e10_hit_infl:.2f}×",
        ),
    ]
    for run in e10_runs:
        s_idx = int(run["seed"])
        s_pk = run["per_k"][primary_k_str]
        s_unique = int(run["diagnostics"]["unique_catalog_sids"])
        table_rows.append(
            (
                f"  E10 Seed {s_idx} ({s_unique:,} SIDs)",
                f"{float(s_pk['item_hit']):.4f}",
                f"{float(s_pk['sid_hit']):.4f}",
                f"{float(s_pk['item_ndcg']):.4f}",
                f"{float(s_pk['hit_inflation_ratio']):.2f}×",
            )
        )
    table_rows.extend(
        [
            (
                "E8 Zero-Param K=24† (k=5)",
                f"{e8_k24_k5_item_hit:.4f}",
                f"{e8_k24_k5_sid_hit:.4f}",
                f"{e8_k24_k5_item_ndcg:.4f}",
                f"{e8_k24_k5_hit_infl:.2f}×",
            ),
            (
                "E10 Linear K=24 (k=5)",
                f"{e10_k5_item_hit:.4f}",
                f"{e10_k5_sid_hit:.4f}",
                f"{e10_k5_item_ndcg:.4f}",
                f"{e10_k5_hit_infl:.2f}×",
            ),
        ]
    )

    table_svg: list[str] = []
    ty = 180
    for method_label, item_h, sid_h, item_n, infl_str in table_rows:
        is_sub = method_label.startswith("  ")
        label_fill = "#475569" if is_sub else "#0f172a"
        label_weight = "500" if is_sub else "700"
        table_svg.append(
            f'    <text x="494" y="{ty}" fill="{label_fill}" font-size="9.9" font-weight="{label_weight}">{esc(method_label.strip()) if not is_sub else "  " + esc(method_label.strip())}</text>'
        )
        table_svg.append(
            f'    <text x="668" y="{ty}" text-anchor="end" fill="#1e1b4b" font-size="9.9" font-weight="{label_weight}">{esc(item_h)}</text>'
        )
        table_svg.append(
            f'    <text x="734" y="{ty}" text-anchor="end" fill="#4338ca" font-size="9.9">{esc(sid_h)}</text>'
        )
        table_svg.append(
            f'    <text x="808" y="{ty}" text-anchor="end" fill="#334155" font-size="9.9">{esc(item_n)}</text>'
        )
        table_svg.append(
            f'    <text x="904" y="{ty}" text-anchor="end" fill="#475569" font-size="9.7">{esc(infl_str)}</text>'
        )
        table_svg.append(
            f'    <line x1="494" y1="{ty + 6}" x2="904" y2="{ty + 6}" stroke="#f1f5f9"/>'
        )
        ty += 23

    check_status = "PASS" if beats_e8 else "FAIL"
    badge_sub = (
        f"CCE {h_trained:.4f} &gt; {h_e8:.4f}"
        if supported
        else f"CCE {h_trained:.4f} ≤ {h_e8:.4f}"
    )

    caption_text = (
        f"1 untuned linear recipe (not transformer/seq2seq) · {epochs} full-batch GD epochs · "
        f"{n_train_pairs:,} train pairs · 1 UK wholesale corpus · UCI Online Retail II ({license_str})."
    )
    footer_left = (
        f"Measured offline CPU run ({runtime_s:.1f} s) · Chen (2012), DOI 10.24432/C5CG6D · "
        f"CCE: Zhang et al. (arXiv:2605.25330v2)"
    )
    footer_right = "No novelty or general claim"

    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 616" width="940" height="616" role="img" aria-labelledby="e10-title e10-desc">',
            f'  <title id="e10-title">{esc(title)}</title>',
            f'  <desc id="e10-desc">Experiment E10 preregistered verdict: {esc(verdict)}. '
            f'At k={primary_k} on {n_queries} held-out retail basket queries (N={n_catalog} catalog items, {n_train_pairs} train pairs, K={codebook_size}, L={levels}, {n_seeds} seeds): '
            f'E10 trained linear autoregressive SID model ({total_params} params/seed, {epochs} full-batch GD epochs) mean per-query context-excluded CCE item_hit@{primary_k} = {h_trained:.4f} '
            f'(std {e10_item_std:.4f}; unadjusted sid_hit@{primary_k} = {e10_sid_hit:.4f}; hit inflation {e10_hit_infl:.2f}x; invalid@{primary_k} = {e10_inv * 100:.2f}%, dup@{primary_k} = {e10_dup:.4f}) '
            f'vs reused E8 zero-parameter residual-centroid beam scorer CCE item_hit@{primary_k} = {h_e8:.4f} '
            f'(std {e8_k24_item_std:.4f}; unadjusted sid_hit@{primary_k} = {e8_k24_sid_hit:.4f}; hit inflation {e8_k24_hit_infl:.2f}x; delta {delta:+.4f}). '
            f'Reused E8 exact cosine item_hit@{primary_k} = {e8_exact_hit:.4f}. '
            f'One untuned linear recipe (not a transformer or seq2seq model), one UK wholesale corpus, UCI Online Retail II ({esc(license_str)}); '
            f'no novelty or general claim and no suggestion that trained models in general lose to zero-parameter scorers.</desc>',
            "  <defs>",
            '    <linearGradient id="e10hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#9f1239"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="940" height="616" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="940" height="78" rx="14" fill="url(#e10hdr)"/>',
            '  <rect x="0" y="62" width="940" height="16" fill="url(#e10hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="33" fill="#ffffff" font-size="14.4" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="56" fill="#cbd5e1" font-size="10.4" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="706" y="15" width="210" height="48" rx="10" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1.5"/>',
            f'    <text x="811" y="34" text-anchor="middle" fill="{badge_fg}" font-size="11" font-weight="800">PREREGISTERED: {esc(verdict)}</text>',
            f'    <text x="811" y="52" text-anchor="middle" fill="{badge_fg}" font-size="10.5" font-weight="700">{badge_sub}</text>',
            "",
            "    <!-- Left Panel: Hit@10 Comparison -->",
            '    <rect x="20" y="94" width="444" height="462" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="36" y="117" fill="#0f172a" font-size="12.8" font-weight="700">Hit@{primary_k}: E10 Linear SID vs. E8 Zero-Parameter†</text>',
            f'    <text x="36" y="133" fill="#64748b" font-size="9.9">Per-query context-excluded CCE (mean ± 1 std, {n_seeds} seeds; †reused_from_e8)</text>',
            '    <rect x="36" y="144" width="11" height="9" rx="2" fill="#0f766e"/>',
            f'    <text x="51" y="152" fill="#0f766e" font-size="9.2" font-weight="600">E8 exact†</text>',
            '    <rect x="108" y="144" width="11" height="9" rx="2" fill="#4f46e5"/>',
            f'    <text x="123" y="152" fill="#312e81" font-size="9.2" font-weight="600">E8 CCE†</text>',
            '    <rect x="176" y="144" width="11" height="9" rx="2" fill="#be123c"/>',
            f'    <text x="191" y="152" fill="#881337" font-size="9.2" font-weight="600">E10 CCE</text>',
            '    <rect x="246" y="144" width="11" height="9" rx="2" fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1" stroke-dasharray="3,2"/>',
            f'    <text x="261" y="152" fill="#4338ca" font-size="9.2" font-weight="600">sid_hit@{primary_k} (unadj., inflated)</text>',
            *chart_svg,
            f'    <text x="290" y="542" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">Hit@{primary_k} Rate (0-based linear scale)</text>',
            "",
            "    <!-- Right Panel: Exact Summary Table & Preregistered Verdict -->",
            '    <rect x="478" y="94" width="442" height="462" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="494" y="117" fill="#0f172a" font-size="12.8" font-weight="700">Exact Summary &amp; Preregistered Check (k = {primary_k} &amp; k = 5)</text>',
            f'    <text x="494" y="133" fill="#64748b" font-size="9.9">Same K={codebook_size}, L={levels} tokenizers ({e10_coll * 100:.2f}% coll.) · dup@{primary_k} = {e10_dup:.4f} · †E8 reused</text>',
            '    <text x="494" y="156" fill="#64748b" font-size="9.6" font-weight="700">Method</text>',
            '    <text x="668" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Item Hit</text>',
            '    <text x="734" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">SID Hit</text>',
            '    <text x="808" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Item NDCG</text>',
            '    <text x="904" y="156" text-anchor="end" fill="#64748b" font-size="9.6" font-weight="700">Hit Infl.</text>',
            '    <line x1="494" y1="162" x2="904" y2="162" stroke="#cbd5e1"/>',
            *table_svg,
            f'    <text x="494" y="382" fill="#475569" font-size="9.4">Context-excl. invalid@{primary_k}: E10 {e10_inv * 100:.2f}% · E8† {e8_k24_inv * 100:.2f}% · Train loss: {loss_start:.3f} → {loss_end:.3f}</text>',
            f'    <rect x="494" y="394" width="410" height="148" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="1"/>',
            f'    <text x="506" y="413" fill="{badge_fg}" font-size="10.6" font-weight="800">Preregistered Check ({esc(verdict)} — single strict inequality)</text>',
            f'    <text x="506" y="432" fill="#334155" font-size="9.7">H_trained_rk24 ({h_trained:.4f}) &gt; H_e8_rk24 ({h_e8:.4f}, E8†) — {check_status} ({delta:+.4f})</text>',
            f'    <text x="506" y="451" fill="#475569" font-size="9.1">Model: 3 linear softmax heads ({total_params:,} params/seed), {epochs} full-batch GD epochs, {n_train_pairs:,} pairs.</text>',
            f'    <text x="506" y="468" fill="#475569" font-size="9.1">Descriptive: E10 hit_infl@{primary_k} = {e10_hit_infl:.2f}× (SID {e10_sid_hit:.4f}) vs. E8† {e8_k24_hit_infl:.2f}× (SID {e8_k24_sid_hit:.4f}).</text>',
            f'    <text x="506" y="485" fill="#475569" font-size="9.1">All emitted SIDs are trie-valid; invalid@{primary_k} occurs when a SID&apos;s items are in context.</text>',
            f'    <text x="506" y="504" fill="#475569" font-size="9.0">Limits: 1 untuned linear recipe (not transformer/seq2seq) · 1 UK wholesale corpus · {n_queries} queries.</text>',
            f'    <text x="506" y="521" fill="#475569" font-size="9.0">Does not imply trained models in general lose to zero-parameter scorers · no general claim.</text>',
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
        prog="make_e10_svg.py",
        description="Generate E10 shareable SVG strictly from real E10 JSON results.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to E10 JSON results (default: {DEFAULT_INPUT}).",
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
        print(f"error: E10 JSON not found: {in_path}", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    svg = render_e10_svg(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote E10 SVG to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
