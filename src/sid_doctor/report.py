"""Terminal (ASCII), Markdown report card, SVG visual, and JSON formatters."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .audit import AuditReport, CompareReport, PairRetention
from .calculator import CodebookEstimate, PlanResult
from .codebooks import EncodeReport
from .diagnostics import DiagnosticReport
from .diff import DiffReport, INT_SCALAR_METRICS
from .evaluate import EvaluationReport
from .gates import GateEvaluation
from .lookup import LookupReport, MAX_LOOKUP_LIMIT
from .repair import RepairReport
from .trie import TrieExportReport


def ascii_bar(fraction: float, width: int = 20) -> str:
    """Render a deterministic ASCII progress bar for a ratio in [0, 1]."""
    clamped = max(0.0, min(1.0, fraction))
    filled = int(round(clamped * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _metadata_label_count(meta: dict[str, Any]) -> tuple[int, str] | None:
    if "n_intents" in meta:
        return meta["n_intents"], "intents"
    if "n_labels" in meta:
        return meta["n_labels"], "labels"
    return None


def _metadata_source_filename(meta: dict[str, Any]) -> str | None:
    download_url = meta.get("download_url")
    if isinstance(download_url, str) and download_url:
        name = Path(urlparse(download_url).path).name
        if name:
            return name
    input_source = meta.get("input_source")
    if isinstance(input_source, str) and ":" in input_source:
        name = Path(input_source.split(":", 1)[1]).name
        if name:
            return name
    return None


def _metadata_repo_relpath(meta: dict[str, Any]) -> str | None:
    download_url = meta.get("download_url")
    if not isinstance(download_url, str) or not download_url:
        return None
    parsed = urlparse(download_url)
    if parsed.netloc == "raw.githubusercontent.com":
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 4:
            return "/".join(parts[3:])
    return None


def _tokenizer_display_name(tokenizer: str) -> str:
    if tokenizer == "rkmeans":
        return "Residual K-Means (RK-Means)"
    if tokenizer == "pq":
        return "Product Quantization (PQ; independent contiguous subspaces)"
    return tokenizer


def format_terminal(report: DiagnosticReport) -> str:
    """Render a concise terminal diagnostic summary with ASCII bar visuals."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Semantic ID Health Check")
    lines.append("=" * 68)
    assignment = "balanced" if report.balanced else "standard"
    lines.append(
        f"Source: {report.source} | Tokenizer: {report.tokenizer} | Items: {report.n_items} | "
        f"Levels: {report.levels} | Codebook: {report.codebook_size} | "
        f"Assignment: {assignment} | Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append("")
    lines.append(
        f"Health Score: {report.health_score:5.1f}/100 (Grade {report.health_grade})  "
        f"{ascii_bar(report.health_score / 100.0, 24)}"
    )
    lines.append("")

    lines.append("Core Metrics")
    lines.append("-" * 68)
    lines.append(
        f"  Collision rate (pre-suffix) : {report.collision_rate * 100:6.2f}%  "
        f"({report.collision_count}/{report.n_items} dupes, max bucket {report.max_bucket_size})"
    )
    lines.append(
        f"  Unique full IDs (w/ suffix) : {report.unique_full_codes}/{report.n_items} (100.0% unique)"
    )
    lines.append(
        f"  Mean codebook utilization   : {report.mean_codebook_utilization * 100:6.2f}%  "
        f"{ascii_bar(report.mean_codebook_utilization, 16)}"
    )
    lines.append(
        f"  Prefix imbalance (L0 max/md): {report.prefix_imbalance:6.2f}x"
    )
    lines.append(
        f"  Prefix entropy (L0)         : {report.prefix_entropy:6.2f} / "
        f"{report.prefix_entropy_max:.2f} bits ({report.prefix_entropy_normalized * 100:.1f}%)"
    )
    lines.append(
        f"  Catalog coverage of ID space: {report.catalog_coverage * 100:6.2f}%  "
        f"({report.unique_base_codes}/{report.id_space_size})"
    )
    lines.append("")

    lines.append("Per-Level Codebook Utilization & Reconstruction MSE")
    lines.append("-" * 68)
    max_mse = max([report.initial_mse, *report.reconstruction_error_per_level, 1e-12])
    for lvl in range(report.levels):
        util = report.codebook_utilization_per_level[lvl]
        dead = report.dead_codes_per_level[lvl]
        mse = report.reconstruction_error_per_level[lvl]
        lines.append(
            f"  Level {lvl}: util {ascii_bar(util, 14)} {util * 100:5.1f}% "
            f"(dead {dead:2d}/{report.codebook_size}) | "
            f"MSE {mse:.4f} {ascii_bar(mse / max_mse, 10)}"
        )
    lines.append("")

    lines.append(
        f"Decoding Invalid-ID Rate ({report.decoding_samples} samples, temp={report.decoding_temperature:g})"
    )
    lines.append("-" * 68)
    lines.append(
        f"  Unconstrained (uniform)     : {report.unconstrained_uniform_invalid_rate * 100:6.2f}% invalid  "
        f"{ascii_bar(report.unconstrained_uniform_invalid_rate, 16)}"
    )
    lines.append(
        f"  Unconstrained (temperature) : {report.unconstrained_temp_invalid_rate * 100:6.2f}% invalid  "
        f"{ascii_bar(report.unconstrained_temp_invalid_rate, 16)}"
    )
    lines.append(
        f"  Trie-constrained            : {report.trie_constrained_invalid_rate * 100:6.2f}% invalid  "
        f"{ascii_bar(report.trie_constrained_invalid_rate, 16)}"
    )
    lines.append("")

    lines.append("Findings")
    lines.append("-" * 68)
    for finding in report.findings:
        lines.append(f"  * {finding}")
    if report.metadata:
        lines.append("")
        lines.append("Dataset Provenance & Embedding Disclosure")
        lines.append("-" * 68)
        meta = report.metadata
        if "dataset_name" in meta:
            lines.append(f"  Dataset      : {meta['dataset_name']}")
        if "split" in meta:
            label_info = _metadata_label_count(meta)
            labels_txt = (
                f" ({label_info[0]} {label_info[1]})" if label_info is not None else ""
            )
            lines.append(f"  Split        : {meta['split']} ({report.n_items} items{labels_txt})")
        if "embedding_method" in meta:
            lines.append(f"  Embeddings   : {meta['embedding_method']}")
        if "tokenizer_supervision" in meta:
            lines.append(f"  Supervision  : {meta['tokenizer_supervision']}")
        if "observed_bytes" in meta:
            expected = meta.get("expected_bytes")
            match_txt = (
                "matches expected"
                if meta.get("size_matches_expected")
                else f"differs from expected {expected:,}"
            )
            lines.append(f"  File size    : {meta['observed_bytes']:,} bytes ({match_txt})")
        if "sha256" in meta:
            lines.append(f"  SHA-256      : {meta['sha256']}")
        if "license_name" in meta:
            lines.append(f"  License      : {meta['license_name']}")
    lines.append("=" * 68)
    return "\n".join(lines)


def format_markdown(report: DiagnosticReport) -> str:
    """Render a shareable Markdown report card from the actual diagnostic run."""
    lines: list[str] = []
    lines.append("# sid-doctor Report Card")
    lines.append("")
    lines.append(
        f"**Health Score:** **{report.health_score:.1f} / 100** (Grade **{report.health_grade}**)"
    )
    lines.append("")
    lines.append(
        f"- **Source:** `{report.source}`"
    )
    lines.append(
        f"- **Tokenizer:** `{report.tokenizer}` ({_tokenizer_display_name(report.tokenizer)})"
    )
    assignment_label = (
        "balanced (greedy, cap ceil(n/k))" if report.balanced else "standard (unbalanced)"
    )
    lines.append(
        f"- **Catalog:** {report.n_items} items | {report.levels} levels | "
        f"codebook size {report.codebook_size} (ID space: {report.id_space_size:,}) | "
        f"assignment: {assignment_label}"
    )
    lines.append(f"- **Runtime:** {report.runtime_ms:.2f} ms (CPU-only, Python stdlib)")
    lines.append("")

    lines.append("## Summary Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(
        f"| Collision rate (before suffix) | {report.collision_rate * 100:.2f}% "
        f"({report.collision_count}/{report.n_items} duplicates; max bucket {report.max_bucket_size}) |"
    )
    lines.append(
        f"| Unique full IDs (with suffix) | {report.unique_full_codes}/{report.n_items} (100.0%) |"
    )
    lines.append(
        f"| Mean codebook utilization | {report.mean_codebook_utilization * 100:.2f}% |"
    )
    lines.append(
        f"| Level-0 prefix imbalance (max/median) | {report.prefix_imbalance:.2f}x |"
    )
    lines.append(
        f"| Level-0 prefix entropy | {report.prefix_entropy:.2f} / {report.prefix_entropy_max:.2f} bits "
        f"({report.prefix_entropy_normalized * 100:.1f}%) |"
    )
    lines.append(
        f"| Initial -> Final MSE | {report.initial_mse:.4f} -> "
        f"{report.reconstruction_error_per_level[-1]:.4f} "
        f"({report.final_relative_mse * 100:.1f}% remaining) |"
    )
    lines.append(
        f"| Catalog coverage of ID space | {report.catalog_coverage * 100:.2f}% "
        f"({report.unique_base_codes}/{report.id_space_size}) |"
    )
    lines.append(
        f"| Unconstrained uniform invalid-ID rate | {report.unconstrained_uniform_invalid_rate * 100:.2f}% |"
    )
    lines.append(
        f"| Unconstrained temp={report.decoding_temperature:g} invalid-ID rate | "
        f"{report.unconstrained_temp_invalid_rate * 100:.2f}% |"
    )
    lines.append(
        f"| Trie-constrained invalid-ID rate | {report.trie_constrained_invalid_rate * 100:.2f}% |"
    )
    lines.append("")

    lines.append("## Per-Level Breakdown")
    lines.append("")
    lines.append("| Level | Dead Codes | Utilization | Reconstruction MSE |")
    lines.append("| --- | --- | --- | --- |")
    for lvl in range(report.levels):
        dead = report.dead_codes_per_level[lvl]
        dead_pct = report.dead_code_rate_per_level[lvl] * 100.0
        util_pct = report.codebook_utilization_per_level[lvl] * 100.0
        mse = report.reconstruction_error_per_level[lvl]
        lines.append(
            f"| {lvl} | {dead}/{report.codebook_size} ({dead_pct:.1f}%) | "
            f"{util_pct:.1f}% | {mse:.4f} |"
        )
    lines.append("")

    lines.append("## Score Breakdown")
    lines.append("")
    lines.append("| Penalty Component | Deduction |")
    lines.append("| --- | --- |")
    for key, val in report.score_breakdown.items():
        lines.append(f"| `{key}` | -{val:.2f} |")
    lines.append("")

    lines.append("## Plain-English Findings")
    lines.append("")
    for finding in report.findings:
        lines.append(f"- {finding}")
    lines.append("")

    if report.metadata:
        meta = report.metadata
        lines.append("## Dataset Provenance & Configuration")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        if "dataset_name" in meta:
            lines.append(f"| Dataset | {meta['dataset_name']} |")
        if "authors_repo" in meta:
            lines.append(f"| Authors repo | {meta['authors_repo']} |")
        if "license_name" in meta:
            lic_url = meta.get("license_url", "")
            lic_val = f"{meta['license_name']} ({lic_url})" if lic_url else meta["license_name"]
            lines.append(f"| License | {lic_val} |")
        if "download_url" in meta:
            lines.append(f"| Exact download URL | `{meta['download_url']}` |")
        if "master_revision" in meta:
            rev_label = (
                "Master revision (observed Dec 15, 2026)"
                if report.source.startswith("clinc150:")
                else "Master revision"
            )
            lines.append(f"| {rev_label} | `{meta['master_revision']}` |")
        if "github_blob_sha" in meta:
            relpath = _metadata_repo_relpath(meta)
            blob_label = (
                f"GitHub blob SHA (`{relpath}`)" if relpath else "GitHub blob SHA"
            )
            lines.append(f"| {blob_label} | `{meta['github_blob_sha']}` |")
        if "uci_citation" in meta:
            lines.append(f"| UCI mirror / citation | {meta['uci_citation']} |")
        if "observed_bytes" in meta:
            expected = meta.get("expected_bytes")
            status = (
                "exact match"
                if meta.get("size_matches_expected")
                else f"differs from expected {expected:,}"
            )
            lines.append(f"| Observed file size | `{meta['observed_bytes']:,}` bytes ({status}) |")
        if "sha256" in meta:
            lines.append(f"| Runtime SHA-256 | `{meta['sha256']}` |")
        if "split" in meta:
            label_info = _metadata_label_count(meta)
            if label_info is not None:
                count_val, count_name = label_info
                split_counts = (
                    f"{meta.get('n_items', report.n_items):,} utterances, "
                    f"{count_val} {count_name}"
                )
            else:
                split_counts = f"{meta.get('n_items', report.n_items):,} items"
            lines.append(f"| Split / counts | `{meta['split']}` ({split_counts}) |")
        if "embedding_method" in meta:
            lines.append(f"| Embeddings | {meta['embedding_method']} |")
        if "tokenizer_supervision" in meta:
            lines.append(f"| Tokenizer supervision | {meta['tokenizer_supervision']} |")
        if "config" in meta and isinstance(meta["config"], dict):
            cfg_str = ", ".join(f"`{k}={v}`" for k, v in meta["config"].items())
            lines.append(f"| Run config | {cfg_str} |")
        lines.append("")

    return "\n".join(lines)


def format_svg(report: DiagnosticReport, title: str | None = None) -> str:
    """Render a self-contained SVG diagnostic visual strictly from report values."""
    meta = report.metadata or {}
    is_clinc150 = "split" in meta and report.source.startswith("clinc150:")
    is_banking77 = "split" in meta and report.source.startswith("banking77:")
    has_text_meta = "split" in meta and "embedding_method" in meta
    if title is None:
        if is_clinc150:
            title = (
                f"sid-doctor | CLINC150 ({meta['split']}) — "
                f"{report.n_items:,} Real Utterances ({meta.get('n_intents', '?')} Intents)"
            )
        elif is_banking77:
            title = (
                f"sid-doctor | BANKING77 ({meta['split']}) — "
                f"{report.n_items:,} Real Utterances ({meta.get('n_labels', '?')} Labels)"
            )
        else:
            title = f"sid-doctor | {report.source} ({report.n_items:,} Items)"
    if report.tokenizer == "pq":
        tok_panel_name = "Unsupervised Product Quantization (PQ; independent subspaces)"
    elif report.tokenizer == "rkmeans":
        tok_panel_name = "Unsupervised Residual K-Means (RK-Means)"
    else:
        tok_panel_name = f"Unsupervised {report.tokenizer}"
    panel_subtitle = (
        f"{tok_panel_name} on real text vectors"
        if (is_clinc150 or is_banking77 or has_text_meta)
        else tok_panel_name
    )

    subtitle_parts = [
        f"tokenizer={report.tokenizer}",
        f"L={report.levels}",
        f"K={report.codebook_size} (space {report.id_space_size:,})",
    ]
    if report.balanced:
        subtitle_parts.append("balanced (greedy)")
    if "embedding_dim" in meta:
        subtitle_parts.append(f"hashed TF-IDF dim={meta['embedding_dim']} (not neural)")
    if "config" in meta and isinstance(meta["config"], dict) and "seed" in meta["config"]:
        subtitle_parts.append(f"seed={meta['config']['seed']}")
    subtitle = " · ".join(subtitle_parts)

    grade_colors = {
        "A": ("#059669", "#ecfdf5"),
        "B": ("#2563eb", "#eff6ff"),
        "C": ("#d97706", "#fffbeb"),
        "D": ("#ea580c", "#fff7ed"),
        "F": ("#e11d48", "#fff1f2"),
    }
    grade_fg, grade_bg = grade_colors.get(report.health_grade, ("#4f46e5", "#eef2ff"))

    bar_max_w = 270.0
    u_unif = report.unconstrained_uniform_invalid_rate
    u_temp = report.unconstrained_temp_invalid_rate
    c_trie = report.trie_constrained_invalid_rate
    w_unif = max(3.0, min(bar_max_w, u_unif * bar_max_w))
    w_temp = max(3.0, min(bar_max_w, u_temp * bar_max_w))
    w_trie = max(3.0, min(bar_max_w, c_trie * bar_max_w))

    mse_drop = (1.0 - report.final_relative_mse) * 100.0 if report.initial_mse > 0 else 0.0
    sha_short = str(meta.get("sha256", ""))[:16]
    footer_left = f"Measured CPU-only run ({report.runtime_ms:.1f} ms) · Python 3.10+ stdlib"
    if sha_short:
        source_file = _metadata_source_filename(meta)
        if source_file:
            footer_left += f" · {source_file} sha256:{sha_short}..."
        else:
            footer_left += f" · sha256:{sha_short}..."
    footer_right = "No downstream Recall@K / NDCG claim"

    esc = html.escape
    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 360" width="860" height="360" role="img" aria-labelledby="sid-title sid-desc">',
            f"  <title id=\"sid-title\">{esc(title)}</title>",
            f"  <desc id=\"sid-desc\">Health score {report.health_score:.1f}/100 (Grade {esc(report.health_grade)}). "
            f"Invalid-ID rates: unconstrained uniform {u_unif * 100:.2f}%, unconstrained temp {u_temp * 100:.2f}%, "
            f"trie-constrained {c_trie * 100:.2f}%.</desc>",
            "  <defs>",
            '    <linearGradient id="hdr" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#1e1b4b"/>',
            '      <stop offset="55%" stop-color="#312e81"/>',
            '      <stop offset="100%" stop-color="#0f766e"/>',
            "    </linearGradient>",
            "  </defs>",
            '  <rect x="0" y="0" width="860" height="360" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
            '  <rect x="0" y="0" width="860" height="76" rx="14" fill="url(#hdr)"/>',
            '  <rect x="0" y="60" width="860" height="16" fill="url(#hdr)"/>',
            '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'    <text x="24" y="34" fill="#ffffff" font-size="17" font-weight="800">{esc(title)}</text>',
            f'    <text x="24" y="57" fill="#cbd5e1" font-size="12.5" font-weight="500">{esc(subtitle)}</text>',
            f'    <rect x="652" y="16" width="184" height="44" rx="10" fill="{grade_bg}" stroke="{grade_fg}" stroke-width="1.5"/>',
            f'    <text x="744" y="35" text-anchor="middle" fill="{grade_fg}" font-size="11" font-weight="700">HEALTH SCORE</text>',
            f'    <text x="744" y="53" text-anchor="middle" fill="{grade_fg}" font-size="16" font-weight="800">{report.health_score:.1f}/100 (Grade {esc(report.health_grade)})</text>',
            "",
            "    <!-- Left Panel: Decoding Invalid-ID Rate -->",
            '    <rect x="20" y="94" width="415" height="222" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            f'    <text x="36" y="119" fill="#0f172a" font-size="14" font-weight="700">Decoding Invalid-ID Rate ({report.decoding_samples} samples)</text>',
            f'    <text x="36" y="137" fill="#64748b" font-size="11.5">Catalog covers {report.catalog_coverage * 100:.2f}% of {report.id_space_size:,} possible base IDs</text>',
            "",
            '    <text x="36" y="168" fill="#334155" font-size="12.5" font-weight="600">Unconstrained (uniform)</text>',
            '    <rect x="36" y="176" width="270" height="18" rx="5" fill="#f1f5f9"/>',
            f'    <rect x="36" y="176" width="{w_unif:.1f}" height="18" rx="5" fill="#e11d48"/>',
            f'    <text x="318" y="190" fill="#be123c" font-size="13" font-weight="800">{u_unif * 100:.2f}% invalid</text>',
            "",
            f'    <text x="36" y="220" fill="#334155" font-size="12.5" font-weight="600">Unconstrained (temp={report.decoding_temperature:g})</text>',
            '    <rect x="36" y="228" width="270" height="18" rx="5" fill="#f1f5f9"/>',
            f'    <rect x="36" y="228" width="{w_temp:.1f}" height="18" rx="5" fill="#d97706"/>',
            f'    <text x="318" y="242" fill="#b45309" font-size="13" font-weight="800">{u_temp * 100:.2f}% invalid</text>',
            "",
            '    <text x="36" y="272" fill="#334155" font-size="12.5" font-weight="600">Trie-constrained decoding</text>',
            '    <rect x="36" y="280" width="270" height="18" rx="5" fill="#f1f5f9"/>',
            f'    <rect x="36" y="280" width="{w_trie:.1f}" height="18" rx="5" fill="#059669"/>',
            f'    <text x="318" y="294" fill="#047857" font-size="13" font-weight="800">{c_trie * 100:.2f}% invalid</text>',
            "",
            "    <!-- Right Panel: Core Codebook & Geometry Metrics -->",
            '    <rect x="451" y="94" width="389" height="222" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
            '    <text x="467" y="119" fill="#0f172a" font-size="14" font-weight="700">Codebook &amp; Prefix Diagnostics</text>',
            f'    <text x="467" y="137" fill="#64748b" font-size="11.5">{esc(panel_subtitle)}</text>',
            "",
            '    <text x="467" y="166" fill="#475569" font-size="12">Pre-suffix collision rate</text>',
            f'    <text x="824" y="166" text-anchor="end" fill="#0f172a" font-size="12.5" font-weight="700">{report.collision_rate * 100:.2f}% ({report.collision_count}/{report.n_items}, max {report.max_bucket_size})</text>',
            '    <line x1="467" y1="175" x2="824" y2="175" stroke="#f1f5f9"/>',
            "",
            '    <text x="467" y="196" fill="#475569" font-size="12">Unique base / full IDs</text>',
            f'    <text x="824" y="196" text-anchor="end" fill="#0f172a" font-size="12.5" font-weight="700">{report.unique_base_codes:,} base · {report.unique_full_codes:,} full (100%)</text>',
            '    <line x1="467" y1="205" x2="824" y2="205" stroke="#f1f5f9"/>',
            "",
            '    <text x="467" y="226" fill="#475569" font-size="12">Mean codebook utilization</text>',
            f'    <text x="824" y="226" text-anchor="end" fill="#059669" font-size="12.5" font-weight="700">{report.mean_codebook_utilization * 100:.2f}% (dead: {sum(report.dead_codes_per_level)}/{report.levels * report.codebook_size})</text>',
            '    <line x1="467" y1="235" x2="824" y2="235" stroke="#f1f5f9"/>',
            "",
            '    <text x="467" y="256" fill="#475569" font-size="12">L0 prefix imbalance / entropy</text>',
            f'    <text x="824" y="256" text-anchor="end" fill="#0f172a" font-size="12.5" font-weight="700">{report.prefix_imbalance:.2f}x · {report.prefix_entropy:.2f}/{report.prefix_entropy_max:.2f} bits</text>',
            '    <line x1="467" y1="265" x2="824" y2="265" stroke="#f1f5f9"/>',
            "",
            '    <text x="467" y="286" fill="#475569" font-size="12">Reconstruction MSE drop</text>',
            f'    <text x="824" y="286" text-anchor="end" fill="#0f172a" font-size="12.5" font-weight="700">{report.initial_mse:.4f} -&gt; {report.reconstruction_error_per_level[-1]:.4f} ({mse_drop:.1f}%)</text>',
            "",
            f'    <text x="24" y="341" fill="#64748b" font-size="11">{esc(footer_left)}</text>',
            f'    <text x="836" y="341" text-anchor="end" fill="#64748b" font-size="11">{esc(footer_right)}</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )


def format_json(
    report: DiagnosticReport,
    *,
    gate_evaluation: GateEvaluation | None = None,
) -> str:
    """Serialize DiagnosticReport as formatted JSON."""
    data = report.to_dict()
    if gate_evaluation is not None:
        data["gates"] = gate_evaluation.to_dict()
    return json.dumps(data, indent=2)


def _fmt_capacity(value: int) -> str:
    """Format an integer capacity cleanly without float overflow for huge K^L."""
    if value < 1_000_000_000_000:
        return f"{value:,}"
    digits = str(value)
    return f"{digits[0]}.{digits[1:3]}e+{len(digits) - 1}"


def _fmt_estimate_block(lines: list[str], label: str, est: CodebookEstimate) -> None:
    lines.append(
        f"  {label:<28}: K = {est.codebook_size:,}  "
        f"({est.codebook_size}^{est.levels} = {_fmt_capacity(est.capacity)} codes)"
    )
    lines.append(
        f"  {'Expected occupied codes':<28}: {est.expected_occupied:,.1f} / "
        f"{_fmt_capacity(est.capacity)} ({est.expected_coverage * 100:.2f}% coverage)"
    )
    lines.append(
        f"  {'Expected colliding items':<28}: {est.expected_colliding_items:,.1f} / "
        f"{est.n_items:,} ({est.expected_collision_rate * 100:.2f}% rate)"
    )
    lines.append(
        f"  {'P(given item shares code)':<28}: {est.prob_item_shares_code * 100:.2f}%"
    )
    lines.append(
        f"  {'Address bits vs. log2(N)':<28}: {est.base_bits:.2f} bits vs "
        f"{est.min_item_bits:.2f} bits ({est.headroom_bits:+.2f} bits headroom)"
    )
    lines.append(
        f"  {'Unconstrained invalid rate':<28}: "
        f"{est.expected_unconstrained_invalid_rate * 100:.2f}% (use prefix-trie decoding)"
    )


def format_plan_terminal(plan: PlanResult) -> str:
    """Render a concise, shareable terminal summary for `sid-doctor plan`."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Codebook Size Planner (Uniform-Random Reference)")
    lines.append("=" * 68)
    lines.append(
        f"Items: {plan.n_items:,} | Levels: {plan.levels} | "
        f"Target collision rate: <= {plan.target_collision_rate * 100:.2f}%"
    )
    lines.append(f"Model: {plan.model_assumption}")
    lines.append("")

    if plan.requested_estimate is not None:
        est = plan.requested_estimate
        status = (
            "MEETS target"
            if est.expected_collision_rate <= plan.target_collision_rate
            else "ABOVE target"
        )
        lines.append(f"Requested K = {est.codebook_size:,} ({status} under uniform baseline)")
        lines.append("-" * 68)
        _fmt_estimate_block(lines, "Evaluated codebook size", est)
        lines.append("")

    lines.append("Recommendation (Uniform-Random Baseline)")
    lines.append("-" * 68)
    if plan.recommended_estimate is not None:
        _fmt_estimate_block(
            lines,
            f"Reference K (<= {plan.target_collision_rate * 100:.2f}%)",
            plan.recommended_estimate,
        )
    else:
        lines.append(
            f"  No K in [{plan.min_k:,}, {plan.max_k:,}] achieves <= "
            f"{plan.target_collision_rate * 100:.2f}% expected collision rate"
        )
        lines.append("  for this (items, levels) pair; try increasing --levels.")
    lines.append("")

    lines.append(f"Candidate Comparison (L = {plan.levels}, N = {plan.n_items:,})")
    lines.append("-" * 68)
    lines.append(
        f"  {'K':>8}  {'Capacity (K^L)':>15}  {'Items/Code':>10}  "
        f"{'Coll.Rate':>9}  {'P(Share)':>8}  {'Coverage':>8}"
    )
    for est in plan.comparison:
        markers: list[str] = []
        if est.codebook_size == plan.recommended_codebook_size:
            markers.append("ref")
        if est.codebook_size == plan.requested_codebook_size:
            markers.append("req")
        prefix = "*" if markers else " "
        suffix = f"  <-- {','.join(markers)}" if markers else ""
        lines.append(
            f"{prefix} {est.codebook_size:>8,}  {_fmt_capacity(est.capacity):>15}  "
            f"{est.items_per_code:>10.4g}  {est.expected_collision_rate * 100:>8.2f}%  "
            f"{est.prob_item_shares_code * 100:>7.2f}%  "
            f"{est.expected_coverage * 100:>7.2f}%{suffix}"
        )
    lines.append("")

    lines.append("Honesty Caveat")
    lines.append("-" * 68)
    lines.append(
        "  * This is a uniform-random reference baseline, NOT a bound or"
    )
    lines.append(
        "    prediction for real tokenizers (RK-Means, RQ-VAE)."
    )
    lines.append(
        "  * Real collisions can be lower (balanced/constrained tokenizers"
    )
    lines.append(
        "    when capacity permits) or higher (clustered unconstrained"
    )
    lines.append(
        "    embeddings; e.g., this repo's CLINC150 val run at N=3,000,"
    )
    lines.append(
        "    L=3, K=24 has 17.53% actual RK-Means vs. 10.10% uniform ref)."
    )
    lines.append(
        "  * Run `sid-doctor check --input <embeddings>` on real vectors to"
    )
    lines.append(
        "    measure actual collisions."
    )
    lines.append("=" * 68)
    return "\n".join(lines)


def format_plan_json(plan: PlanResult) -> str:
    """Serialize PlanResult as formatted JSON."""
    return json.dumps(plan.to_dict(), indent=2)


def _fmt_optional_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def _fmt_optional_ratio(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _fmt_histogram(hist: dict[int, int]) -> str:
    return ", ".join(f"size {size}: {count}" for size, count in hist.items())


def _md_table_code(text: str) -> str:
    """Format a string as inline Markdown code safe inside a Markdown table cell."""
    safe = text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    ticks = "`"
    while ticks in safe:
        ticks += "`"
    if safe.startswith("`") or safe.endswith("`"):
        return f"{ticks} {safe} {ticks}"
    return f"{ticks}{safe}{ticks}"


def format_audit_terminal(report: AuditReport) -> str:
    """Render an exact terminal summary for `sid-doctor audit`."""
    lines: list[str] = []
    cb_str = ",".join(str(k) for k in report.codebook_sizes)
    cb_tag = " [INFERRED: max(token)+1]" if report.codebook_inferred else " [user-specified]"
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Semantic ID Audit (Exact, No Sampling)")
    lines.append("=" * 68)
    lines.append(
        f"Source: {report.source} | Items: {report.n_items:,} | "
        f"Levels: {report.levels} | Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append(f"Codebook sizes: [{cb_str}]{cb_tag}")
    lines.append("Note: No 0-100 health score (no embeddings / reconstruction MSE).")
    lines.append("")

    lines.append("Exact Collision & Suffix Metrics")
    lines.append("-" * 68)
    lines.append(
        f"  Unique base codes           : {report.unique_base_codes:,} / {report.n_items:,}"
    )
    lines.append(
        f"  Collision rate (pre-suffix) : {report.collision_rate * 100:6.2f}%  "
        f"({report.collision_count:,}/{report.n_items:,} dupes)"
    )
    lines.append(
        f"  Items in colliding buckets  : {report.colliding_item_rate * 100:6.2f}%  "
        f"({report.colliding_items:,}/{report.n_items:,} in buckets >= 2)"
    )
    lines.append(
        f"  Max bucket size             : {report.max_bucket_size:,}"
    )
    lines.append(
        f"  Items needing suffix        : {report.items_needing_suffix:,}  "
        f"(min suffix alphabet: {report.min_suffix_alphabet_size:,})"
    )
    lines.append(
        f"  Bucket-size histogram       : {_fmt_histogram(report.bucket_size_histogram)}"
    )
    lines.append("")

    lines.append("Exact ID-Space Coverage & Decoding Invalid Rate")
    lines.append("-" * 68)
    lines.append(
        f"  ID-space size               : {_fmt_capacity(report.id_space_size)}"
        f"{' (INFERRED)' if report.codebook_inferred else ''}"
    )
    lines.append(
        f"  Catalog coverage            : {report.catalog_coverage * 100:6.4f}%  "
        f"({report.unique_base_codes:,} / {_fmt_capacity(report.id_space_size)})"
    )
    lines.append(
        f"  Unconstrained uniform inv.  : "
        f"{report.exact_uniform_unconstrained_invalid_rate * 100:6.4f}%  (exact = 1 - coverage)"
    )
    lines.append(
        "  Trie-constrained invalid    :   0.00%  (by construction, not sampled)"
    )
    lines.append("")

    lvl_hdr = "Per-Level Codebook Utilization & Token Entropy"
    if report.codebook_inferred:
        lvl_hdr += " (INFERRED K)"
    lines.append(lvl_hdr)
    lines.append("-" * 68)
    lines.append(
        f"  Mean codebook utilization   : {report.mean_codebook_utilization * 100:6.2f}%  "
        f"{ascii_bar(report.mean_codebook_utilization, 16)}"
    )
    for lvl in report.per_level:
        lines.append(
            f"  Level {lvl.level}: K={lvl.codebook_size:<5} used={lvl.used_codes:<5} "
            f"dead={lvl.dead_codes:<5} util={lvl.utilization * 100:5.1f}% | "
            f"H={lvl.entropy_bits:.2f}/{lvl.max_entropy_bits:.2f}b "
            f"({lvl.normalized_entropy * 100:5.1f}%)"
        )
    lines.append("")

    lines.append("Per-Prefix Bucket Imbalance (median over observed prefix buckets)")
    lines.append("-" * 68)
    for pref in report.per_prefix:
        lines.append(
            f"  Prefix length {pref.prefix_len}: unique={pref.unique_prefixes:<6} "
            f"max={pref.max_bucket:<5} median={pref.median_bucket:<6g} "
            f"max/median={pref.imbalance:.2f}x"
        )
    lines.append("")

    if report.collision_inspection is not None:
        ci = report.collision_inspection
        lines.append(
            f"Colliding Buckets (exact, top {ci.requested_buckets:,} requested; "
            "size desc, code asc)"
        )
        lines.append("-" * 68)
        if ci.total_colliding_buckets == 0:
            lines.append(
                "  No colliding buckets (0 total; 0 shown, 0 omitted)."
            )
        else:
            lines.append(
                f"  Showing {ci.shown_buckets:,} of {ci.total_colliding_buckets:,} "
                f"colliding buckets ({ci.omitted_buckets:,} omitted; "
                f"max {ci.max_item_ids_per_bucket:,} item IDs/bucket, "
                f"item ID sort: {ci.item_id_sort_order})"
            )
            for bucket in ci.buckets:
                code_str = "[" + ", ".join(str(t) for t in bucket.code) + "]"
                ids_str = ", ".join(bucket.item_ids)
                if bucket.omitted_item_ids > 0:
                    ids_str += f", ... (+{bucket.omitted_item_ids:,} omitted)"
                lines.append(f"  {code_str} (size={bucket.size:,}): {ids_str}")
        lines.append(f"  Note: {ci.note}")
        lines.append("")

    lines.append("Findings")
    lines.append("-" * 68)
    for finding in report.findings:
        lines.append(f"  * {finding}")
    lines.append("=" * 68)
    return "\n".join(lines)


def format_audit_markdown(report: AuditReport) -> str:
    """Render a Markdown audit report for `sid-doctor audit --report`."""
    cb_str = ", ".join(str(k) for k in report.codebook_sizes)
    cb_note = "INFERRED (`max(token)+1`; dead codes above observed max are invisible)" if report.codebook_inferred else "user-specified"
    lines: list[str] = []
    lines.append("# sid-doctor Semantic ID Audit")
    lines.append("")
    lines.append(f"- **Source:** `{report.source}`")
    lines.append(f"- **Items:** {report.n_items:,} | **Levels:** {report.levels}")
    lines.append(f"- **Codebook sizes:** `[{cb_str}]` ({cb_note})")
    lines.append(f"- **Metrics mode:** exact (no sampling) | **Runtime:** {report.runtime_ms:.2f} ms")
    lines.append("- **Health score:** not computed (no embeddings / reconstruction MSE)")
    lines.append("")

    lines.append("## Exact Collision & ID-Space Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Unique base codes | {report.unique_base_codes:,} / {report.n_items:,} |")
    lines.append(
        f"| Pre-suffix collision rate `(n - unique) / n` | {report.collision_rate * 100:.2f}% "
        f"({report.collision_count:,}/{report.n_items:,} duplicates) |"
    )
    lines.append(
        f"| Items in colliding buckets (`size >= 2`) | {report.colliding_item_rate * 100:.2f}% "
        f"({report.colliding_items:,}/{report.n_items:,}) |"
    )
    lines.append(f"| Max bucket size | {report.max_bucket_size:,} |")
    lines.append(
        f"| Items needing disambiguation suffix | {report.items_needing_suffix:,} "
        f"(min suffix alphabet size: {report.min_suffix_alphabet_size:,}) |"
    )
    lines.append(f"| Bucket-size histogram | {_fmt_histogram(report.bucket_size_histogram)} |")
    lines.append(
        f"| Mean codebook utilization | {report.mean_codebook_utilization * 100:.2f}%"
        f"{' (INFERRED K)' if report.codebook_inferred else ''} |"
    )
    lines.append(
        f"| ID-space size | `{_fmt_capacity(report.id_space_size)}`"
        f"{' (INFERRED)' if report.codebook_inferred else ''} |"
    )
    lines.append(f"| Exact catalog coverage (`unique / space`) | {report.catalog_coverage * 100:.4f}% |")
    lines.append(
        f"| Exact uniform unconstrained invalid rate (`1 - coverage`) | "
        f"{report.exact_uniform_unconstrained_invalid_rate * 100:.4f}% |"
    )
    lines.append("| Trie-constrained invalid rate | 0.00% (by construction, not sampled) |")
    lines.append("")

    lines.append("## Per-Level Breakdown")
    lines.append("")
    lines.append("| Level | Codebook Size | Used | Dead | Utilization | Entropy (bits) | Normalized Entropy |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for lvl in report.per_level:
        k_label = f"{lvl.codebook_size} (INFERRED)" if report.codebook_inferred else str(lvl.codebook_size)
        lines.append(
            f"| {lvl.level} | {k_label} | {lvl.used_codes} | {lvl.dead_codes} | "
            f"{lvl.utilization * 100:.1f}% | {lvl.entropy_bits:.4f} / {lvl.max_entropy_bits:.4f} | "
            f"{lvl.normalized_entropy * 100:.1f}% |"
        )
    lines.append("")

    lines.append("## Per-Prefix Bucket Imbalance")
    lines.append("")
    lines.append("_Median is computed over observed (non-empty) prefix buckets._")
    lines.append("")
    lines.append("| Prefix Length | Unique Prefixes | Max Bucket | Median Bucket | Imbalance (max/median) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for pref in report.per_prefix:
        lines.append(
            f"| {pref.prefix_len} | {pref.unique_prefixes:,} | {pref.max_bucket:,} | "
            f"{pref.median_bucket:g} | {pref.imbalance:.2f}x |"
        )
    lines.append("")

    if report.collision_inspection is not None:
        ci = report.collision_inspection
        lines.append("## Colliding Buckets")
        lines.append("")
        if ci.total_colliding_buckets == 0:
            lines.append(
                f"_No colliding buckets (`0` total; `0` shown, `0` omitted; "
                f"requested top `{ci.requested_buckets:,}`)._"
            )
            lines.append("")
        else:
            lines.append(
                f"_Showing {ci.shown_buckets:,} of {ci.total_colliding_buckets:,} "
                f"colliding buckets ({ci.omitted_buckets:,} omitted; requested top "
                f"{ci.requested_buckets:,}). Ordered by bucket size descending, then "
                f"code lexicographically ascending. Item IDs are sorted "
                f"{ci.item_id_sort_order}ly and capped at "
                f"{ci.max_item_ids_per_bucket:,} per bucket._"
            )
            lines.append("")
            lines.append("| Code | Size | Item IDs | Omitted IDs |")
            lines.append("| --- | --- | --- | --- |")
            for bucket in ci.buckets:
                code_str = "[" + ", ".join(str(t) for t in bucket.code) + "]"
                ids_cell = ", ".join(_md_table_code(item_id) for item_id in bucket.item_ids)
                if bucket.omitted_item_ids > 0:
                    ids_cell += f", ... (+{bucket.omitted_item_ids:,} omitted)"
                lines.append(
                    f"| `{code_str}` | {bucket.size:,} | {ids_cell} | {bucket.omitted_item_ids:,} |"
                )
            lines.append("")
        lines.append(f"_{ci.note}_")
        lines.append("")

    lines.append("## Findings")
    lines.append("")
    for finding in report.findings:
        lines.append(f"- {finding}")
    lines.append("")
    return "\n".join(lines)


def format_audit_json(
    report: AuditReport,
    *,
    gate_evaluation: GateEvaluation | None = None,
) -> str:
    """Serialize AuditReport as formatted JSON."""
    data = report.to_dict()
    if gate_evaluation is not None:
        data["gates"] = gate_evaluation.to_dict()
    return json.dumps(data, indent=2)


def format_audit_svg(report: AuditReport, title: str | None = None) -> str:
    """Render a self-contained SVG visual strictly from AuditReport values."""
    esc = html.escape
    if title is None:
        title = f"sid-doctor | Audit: {report.source} ({report.n_items:,} Items)"

    if len(report.codebook_sizes) <= 6:
        cb_str = ",".join(str(k) for k in report.codebook_sizes)
    else:
        head = ",".join(str(k) for k in report.codebook_sizes[:3])
        cb_str = f"{head},...,{report.codebook_sizes[-1]}"
    cb_label = "INFERRED" if report.codebook_inferred else "user-specified"
    space_str = _fmt_capacity(report.id_space_size)
    subtitle = f"L={report.levels} · K=[{cb_str}] ({cb_label}) · space {space_str} · exact (no sampling)"

    desc = (
        f"Exact pre-computed SID audit for {report.source} ({report.n_items:,} items, L={report.levels}). "
        f"Pre-suffix collision rate {report.collision_rate * 100:.2f}%, "
        f"exact catalog coverage {report.catalog_coverage * 100:.4f}%, "
        f"exact uniform unconstrained invalid rate {report.exact_uniform_unconstrained_invalid_rate * 100:.4f}%, "
        f"trie-constrained invalid 0.00% (by construction). "
        f"No 0-100 score or grade (no embeddings)."
    )

    bar_max_w = 210.0
    u_inv = report.exact_uniform_unconstrained_invalid_rate
    c_trie = report.trie_constrained_invalid_rate
    coll = report.collision_rate
    w_inv = max(3.0, min(bar_max_w, u_inv * bar_max_w))
    w_trie = max(3.0, min(bar_max_w, c_trie * bar_max_w))
    w_coll = max(3.0, min(bar_max_w, coll * bar_max_w))
    inv_color = "#d97706" if u_inv > 0.0 else "#059669"
    inv_text_color = "#b45309" if u_inv > 0.0 else "#047857"
    if coll >= 0.10:
        coll_color, coll_text_color = "#e11d48", "#be123c"
    elif report.collision_count > 0:
        coll_color, coll_text_color = "#d97706", "#b45309"
    else:
        coll_color, coll_text_color = "#059669", "#047857"

    total_dead = sum(lvl.dead_codes for lvl in report.per_level)
    total_k = sum(lvl.codebook_size for lvl in report.per_level)
    inferred_suffix = " (INFERRED K)" if report.codebook_inferred else ""

    max_level_rows = 8
    if len(report.per_level) <= max_level_rows:
        visible_levels = report.per_level
        omitted_levels = 0
    else:
        visible_levels = report.per_level[: max_level_rows - 1]
        omitted_levels = len(report.per_level) - len(visible_levels)

    lvl_bar_w = 116.0
    lvl_start_y = 162
    lvl_pitch = 26
    level_svg_lines: list[str] = []
    for idx, lvl in enumerate(visible_levels):
        row_y = lvl_start_y + idx * lvl_pitch
        w_util = max(3.0, min(lvl_bar_w, lvl.utilization * lvl_bar_w))
        if lvl.utilization >= 0.8:
            util_color = "#059669"
        elif lvl.utilization >= 0.5:
            util_color = "#2563eb"
        else:
            util_color = "#d97706"
        level_svg_lines.extend(
            [
                f'    <text x="467" y="{row_y}" fill="#334155" font-size="12" font-weight="600">L{lvl.level} (K={lvl.codebook_size:,})</text>',
                f'    <rect x="560" y="{row_y - 11}" width="{lvl_bar_w:.0f}" height="13" rx="4" fill="#f1f5f9"/>',
                f'    <rect x="560" y="{row_y - 11}" width="{w_util:.1f}" height="13" rx="4" fill="{util_color}"/>',
                f'    <text x="824" y="{row_y}" text-anchor="end" fill="#0f172a" font-size="12" font-weight="700">{lvl.utilization * 100:.1f}% (dead {lvl.dead_codes:,})</text>',
            ]
        )

    rows_drawn = len(visible_levels)
    if omitted_levels > 0:
        more_y = lvl_start_y + rows_drawn * lvl_pitch
        level_svg_lines.append(
            f'    <text x="467" y="{more_y}" fill="#64748b" font-size="11.5" font-style="italic">... +{omitted_levels} more level(s) (see --json or --report for full breakdown)</text>'
        )
        rows_drawn += 1

    levels_bottom = lvl_start_y + max(0, rows_drawn - 1) * lvl_pitch + 12
    right_div_y = max(286, levels_bottom + 6)
    panel_bottom = max(348, right_div_y + 62)
    panel_h = panel_bottom - 94

    if report.per_prefix:
        l0 = report.per_prefix[0]
        l0_val = f"{l0.imbalance:.2f}x (max {l0.max_bucket:,}, med {l0.median_bucket:g})"
    else:
        l0_val = "n/a"

    if report.codebook_inferred:
        cb_source_val = "inferred: max(token)+1"
        cb_source_color = "#b45309"
    else:
        cb_source_val = "user-specified (exact K)"
        cb_source_color = "#047857"

    banner_lines: list[str] = []
    if report.codebook_inferred:
        banner_y = panel_bottom + 12
        banner_lines = [
            "",
            "    <!-- Inferred Codebook Caveat -->",
            f'    <rect x="20" y="{banner_y}" width="820" height="30" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>',
            f'    <text x="34" y="{banner_y + 19}" fill="#92400e" font-size="11.5" font-weight="600">INFERRED K = max(token)+1: dead codes above observed max are invisible. Pass --codebook-size(s) for exact K.</text>',
        ]
        content_bottom = banner_y + 30
    else:
        content_bottom = panel_bottom

    footer_y = content_bottom + 24
    svg_h = content_bottom + 38
    footer_left = f"Exact CPU-only audit ({report.runtime_ms:.1f} ms) · Python 3.10+ stdlib"
    footer_right = "No 0-100 score or grade (no embeddings)"

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {svg_h}" width="860" height="{svg_h}" role="img" aria-labelledby="sid-audit-title sid-audit-desc">',
        f'  <title id="sid-audit-title">{esc(title)}</title>',
        f'  <desc id="sid-audit-desc">{esc(desc)}</desc>',
        "  <defs>",
        '    <linearGradient id="hdr" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#1e1b4b"/>',
        '      <stop offset="55%" stop-color="#312e81"/>',
        '      <stop offset="100%" stop-color="#0f766e"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect x="0" y="0" width="860" height="{svg_h}" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <rect x="0" y="0" width="860" height="76" rx="14" fill="url(#hdr)"/>',
        '  <rect x="0" y="60" width="860" height="16" fill="url(#hdr)"/>',
        '  <g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
        f'    <text x="24" y="34" fill="#ffffff" font-size="16.5" font-weight="800">{esc(title)}</text>',
        f'    <text x="24" y="57" fill="#cbd5e1" font-size="12.5" font-weight="500">{esc(subtitle)}</text>',
        '    <rect x="652" y="16" width="184" height="44" rx="10" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.5"/>',
        '    <text x="744" y="35" text-anchor="middle" fill="#0f766e" font-size="11" font-weight="700">EXACT AUDIT</text>',
        '    <text x="744" y="53" text-anchor="middle" fill="#0f766e" font-size="14" font-weight="800">No Embeddings</text>',
        "",
        "    <!-- Left Panel: Exact Collisions & Decoding Space -->",
        f'    <rect x="20" y="94" width="415" height="{panel_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
        '    <text x="36" y="119" fill="#0f172a" font-size="14" font-weight="700">Exact Collisions &amp; Decoding Space</text>',
        f'    <text x="36" y="137" fill="#64748b" font-size="11.5">Catalog covers {report.catalog_coverage * 100:.4f}% of {esc(space_str)} possible base IDs</text>',
        "",
        '    <text x="36" y="164" fill="#334155" font-size="12" font-weight="600">Unconstrained uniform invalid (exact = 1 - coverage)</text>',
        f'    <rect x="36" y="171" width="{bar_max_w:.0f}" height="16" rx="5" fill="#f1f5f9"/>',
        f'    <rect x="36" y="171" width="{w_inv:.1f}" height="16" rx="5" fill="{inv_color}"/>',
        f'    <text x="419" y="184" text-anchor="end" fill="{inv_text_color}" font-size="12.5" font-weight="800">{u_inv * 100:.4f}% invalid</text>',
        "",
        '    <text x="36" y="207" fill="#334155" font-size="12" font-weight="600">Trie-constrained invalid</text>',
        f'    <rect x="36" y="214" width="{bar_max_w:.0f}" height="16" rx="5" fill="#f1f5f9"/>',
        f'    <rect x="36" y="214" width="{w_trie:.1f}" height="16" rx="5" fill="#059669"/>',
        '    <text x="419" y="227" text-anchor="end" fill="#047857" font-size="12" font-weight="800">0.00% (by construction)</text>',
        "",
        '    <text x="36" y="250" fill="#334155" font-size="12" font-weight="600">Pre-suffix collision rate</text>',
        f'    <rect x="36" y="257" width="{bar_max_w:.0f}" height="16" rx="5" fill="#f1f5f9"/>',
        f'    <rect x="36" y="257" width="{w_coll:.1f}" height="16" rx="5" fill="{coll_color}"/>',
        f'    <text x="419" y="270" text-anchor="end" fill="{coll_text_color}" font-size="12.5" font-weight="800">{coll * 100:.2f}% ({report.collision_count:,}/{report.n_items:,})</text>',
        "",
        '    <line x1="36" y1="286" x2="419" y2="286" stroke="#f1f5f9"/>',
        '    <text x="36" y="305" fill="#475569" font-size="12">Unique base / max bucket</text>',
        f'    <text x="419" y="305" text-anchor="end" fill="#0f172a" font-size="12" font-weight="700">{report.unique_base_codes:,}/{report.n_items:,} · max {report.max_bucket_size:,}</text>',
        '    <line x1="36" y1="314" x2="419" y2="314" stroke="#f1f5f9"/>',
        '    <text x="36" y="333" fill="#475569" font-size="12">Items needing suffix</text>',
        f'    <text x="419" y="333" text-anchor="end" fill="#0f172a" font-size="12" font-weight="700">{report.items_needing_suffix:,} ({report.colliding_item_rate * 100:.2f}%, min K_s={report.min_suffix_alphabet_size:,})</text>',
        "",
        "    <!-- Right Panel: Per-Level Codebook Utilization -->",
        f'    <rect x="451" y="94" width="389" height="{panel_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
        '    <text x="467" y="119" fill="#0f172a" font-size="14" font-weight="700">Per-Level Codebook Utilization</text>',
        f'    <text x="467" y="137" fill="#64748b" font-size="11.5">Mean {report.mean_codebook_utilization * 100:.2f}% · Dead {total_dead:,}/{total_k:,}{esc(inferred_suffix)}</text>',
        "",
        *level_svg_lines,
        "",
        f'    <line x1="467" y1="{right_div_y}" x2="824" y2="{right_div_y}" stroke="#f1f5f9"/>',
        f'    <text x="467" y="{right_div_y + 19}" fill="#475569" font-size="12">L0 prefix imbalance</text>',
        f'    <text x="824" y="{right_div_y + 19}" text-anchor="end" fill="#0f172a" font-size="12" font-weight="700">{esc(l0_val)}</text>',
        f'    <line x1="467" y1="{right_div_y + 28}" x2="824" y2="{right_div_y + 28}" stroke="#f1f5f9"/>',
        f'    <text x="467" y="{right_div_y + 47}" fill="#475569" font-size="12">Codebook source</text>',
        f'    <text x="824" y="{right_div_y + 47}" text-anchor="end" fill="{cb_source_color}" font-size="12" font-weight="700">{esc(cb_source_val)}</text>',
        *banner_lines,
        "",
        f'    <text x="24" y="{footer_y}" fill="#64748b" font-size="11">{esc(footer_left)}</text>',
        f'    <text x="836" y="{footer_y}" text-anchor="end" fill="#64748b" font-size="11">{esc(footer_right)}</text>',
        "  </g>",
        "</svg>",
        "",
    ]
    return "\n".join(svg_lines)


def _fmt_pair_retention_line(label: str, pr: PairRetention) -> str:
    return (
        f"  {label:<12}: before={pr.pairs_before:,}, after={pr.pairs_after:,}, "
        f"both={pr.pairs_both:,} | "
        f"P={_fmt_optional_ratio(pr.precision)}, "
        f"R={_fmt_optional_ratio(pr.recall)}, "
        f"F1={_fmt_optional_ratio(pr.f1)}"
    )


def format_compare_terminal(report: CompareReport) -> str:
    """Render a terminal summary for `sid-doctor compare`."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Semantic ID Comparison")
    lines.append("=" * 68)
    lines.append(
        f"Common items: {report.common_items:,} | "
        f"Only in before: {report.only_in_before:,} | "
        f"Only in after: {report.only_in_after:,} | "
        f"Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append("")

    lines.append("Full-File Summaries")
    lines.append("-" * 68)
    lines.append(
        f"  Before ({report.before.source}): n={report.before.n_items:,}, "
        f"levels={report.before.levels}, unique={report.before.unique_base_codes:,}, "
        f"collision={report.before.collision_rate * 100:.2f}%"
    )
    lines.append(
        f"  After  ({report.after.source}): n={report.after.n_items:,}, "
        f"levels={report.after.levels}, unique={report.after.unique_base_codes:,}, "
        f"collision={report.after.collision_rate * 100:.2f}%"
    )
    lines.append("")

    lines.append("Partition Agreement (Adjusted Rand Index on common items)")
    lines.append("-" * 68)
    for item in report.prefix_ari:
        label = f"Prefix length {item.prefix_len} ARI"
        lines.append(f"  {label:<28}: {item.ari:+.4f}")
    levels_note = (
        f" (before L={report.before.levels}, after L={report.after.levels})"
        if report.before.levels != report.after.levels
        else f" (L={report.before.levels})"
    )
    lines.append(
        f"  Full-code ARI{levels_note:<15}: {report.full_code_ari:+.4f}"
    )
    lines.append(f"  Interpretation              : {report.interpretation}")
    lines.append("")

    lines.append("Exact Code Label Match (on common items)")
    lines.append("-" * 68)
    lines.append(
        f"  Exact full-code match       : {report.exact_full_code_match_rate * 100:6.2f}%  "
        f"({report.exact_full_code_matches:,}/{report.common_items:,})"
    )
    lines.append(
        f"  Exact prefix-1 match        : {report.exact_prefix1_match_rate * 100:6.2f}%  "
        f"({report.exact_prefix1_matches:,}/{report.common_items:,})"
    )
    lines.append(f"  Caveat: {report.exact_match_caveat}")
    lines.append("")

    lines.append("Co-Membership Pair Retention (O(n) from contingency counts)")
    lines.append("-" * 68)
    lines.append(_fmt_pair_retention_line("Prefix-1", report.pair_retention_prefix1))
    lines.append(_fmt_pair_retention_line("Full-code", report.pair_retention_full))
    lines.append("=" * 68)
    return "\n".join(lines)


def format_compare_markdown(report: CompareReport) -> str:
    """Render a Markdown comparison report for `sid-doctor compare --report`."""
    lines: list[str] = []
    lines.append("# sid-doctor Semantic ID Comparison")
    lines.append("")
    lines.append(
        f"- **Common items:** {report.common_items:,} "
        f"(only in before: {report.only_in_before:,}, only in after: {report.only_in_after:,})"
    )
    lines.append(f"- **Runtime:** {report.runtime_ms:.2f} ms")
    lines.append("")

    lines.append("## Full-File Summaries")
    lines.append("")
    lines.append("| File | Source | Items | Levels | Unique Base Codes | Pre-Suffix Collision Rate |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    lines.append(
        f"| Before | `{report.before.source}` | {report.before.n_items:,} | "
        f"{report.before.levels} | {report.before.unique_base_codes:,} | "
        f"{report.before.collision_rate * 100:.2f}% |"
    )
    lines.append(
        f"| After | `{report.after.source}` | {report.after.n_items:,} | "
        f"{report.after.levels} | {report.after.unique_base_codes:,} | "
        f"{report.after.collision_rate * 100:.2f}% |"
    )
    lines.append("")

    lines.append("## Partition Agreement (ARI on Common Items)")
    lines.append("")
    lines.append("| Scope | ARI |")
    lines.append("| --- | --- |")
    for item in report.prefix_ari:
        lines.append(f"| Prefix length {item.prefix_len} | {item.ari:.4f} |")
    lines.append(
        f"| Full code (before L={report.before.levels}, after L={report.after.levels}) | "
        f"{report.full_code_ari:.4f} |"
    )
    lines.append("")
    lines.append(f"> **Interpretation:** {report.interpretation}")
    lines.append("")

    lines.append("## Exact Code Label Match (Common Items)")
    lines.append("")
    lines.append("| Scope | Exact Matches | Fraction |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| Full code | {report.exact_full_code_matches:,} / {report.common_items:,} | "
        f"{report.exact_full_code_match_rate * 100:.2f}% |"
    )
    lines.append(
        f"| Prefix-1 | {report.exact_prefix1_matches:,} / {report.common_items:,} | "
        f"{report.exact_prefix1_match_rate * 100:.2f}% |"
    )
    lines.append("")
    lines.append(f"> **Caveat:** {report.exact_match_caveat}")
    lines.append("")

    lines.append("## Co-Membership Pair Retention (Common Items)")
    lines.append("")
    lines.append("| Scope | Pairs Before | Pairs After | Pairs Both | Precision | Recall | F1 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for label, pr in (
        ("Prefix-1", report.pair_retention_prefix1),
        ("Full code", report.pair_retention_full),
    ):
        lines.append(
            f"| {label} | {pr.pairs_before:,} | {pr.pairs_after:,} | {pr.pairs_both:,} | "
            f"{_fmt_optional_ratio(pr.precision)} | {_fmt_optional_ratio(pr.recall)} | "
            f"{_fmt_optional_ratio(pr.f1)} |"
        )
    lines.append("")
    return "\n".join(lines)


def format_compare_json(
    report: CompareReport,
    *,
    gate_evaluation: GateEvaluation | None = None,
) -> str:
    """Serialize CompareReport as formatted JSON."""
    data = report.to_dict()
    if gate_evaluation is not None:
        data["gates"] = gate_evaluation.to_dict()
    return json.dumps(data, indent=2)


def format_repair_terminal(report: RepairReport) -> str:
    """Render an exact terminal cost report for `sid-doctor repair`."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Deterministic Collision-Suffix Repair")
    lines.append("=" * 68)
    lines.append(
        f"Source: {report.source} | Items: {report.n_items:,} | "
        f"Levels: {report.levels_before} -> {report.levels_after} | "
        f"Runtime: {report.runtime_ms:.1f} ms"
    )
    if report.output_path:
        lines.append(f"Output: {report.output_path}")
    lines.append("")

    lines.append("Exact Repair Cost Summary")
    lines.append("-" * 68)
    lines.append(
        f"  Unique base codes           : {report.unique_base_codes:,} / {report.n_items:,}"
    )
    lines.append(
        f"  Pre-repair collision rate   : {report.pre_repair_collision_rate * 100:6.2f}%  "
        f"({report.pre_repair_collision_count:,}/{report.n_items:,} dupes)"
    )
    lines.append(
        f"  Colliding buckets (size>=2) : {report.colliding_buckets:,}"
    )
    lines.append(
        f"  Max bucket size             : {report.max_bucket_size:,}"
    )
    lines.append(
        f"  Suffix vocabulary size      : {report.suffix_vocab_size:,}  (tokens 0..{report.suffix_vocab_size - 1})"
    )
    lines.append(
        f"  Items needing nonzero suffix: {report.items_needing_nonzero_suffix:,} / {report.n_items:,}"
    )
    lines.append(
        f"  Items in colliding buckets  : {report.colliding_item_fraction * 100:6.2f}%  "
        f"({report.colliding_items:,}/{report.n_items:,} in buckets >= 2)"
    )
    lines.append(
        f"  Extra tokens total          : {report.extra_tokens_total:,}  (1 per item; L={report.levels_before} -> {report.levels_after})"
    )
    lines.append(
        f"  Post-repair uniqueness      : {report.post_repair_uniqueness * 100:6.2f}%  "
        f"({report.unique_repaired_codes:,}/{report.n_items:,}, verified)"
    )
    lines.append("")

    lines.append("Ordering & Honesty Caveat")
    lines.append("-" * 68)
    lines.append(f"  * {report.ordering_note}")
    lines.append(f"  * {report.honesty_caveat}")
    lines.append("=" * 68)
    return "\n".join(lines)


def format_repair_markdown(report: RepairReport) -> str:
    """Render a Markdown repair cost report card for `sid-doctor repair --report`."""
    lines: list[str] = []
    lines.append("# sid-doctor Collision-Suffix Repair Report")
    lines.append("")
    lines.append(f"- **Source:** `{report.source}`")
    if report.output_path:
        lines.append(f"- **Output:** `{report.output_path}`")
    lines.append(
        f"- **Items:** {report.n_items:,} | **Levels:** {report.levels_before} -> {report.levels_after} "
        f"| **Runtime:** {report.runtime_ms:.2f} ms"
    )
    lines.append("")

    lines.append("## Exact Cost Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Items | {report.n_items:,} |")
    lines.append(f"| Levels (before -> after) | {report.levels_before} -> {report.levels_after} |")
    lines.append(f"| Unique base codes | {report.unique_base_codes:,} / {report.n_items:,} |")
    lines.append(
        f"| Pre-repair collision rate `(n - unique) / n` | {report.pre_repair_collision_rate * 100:.2f}% "
        f"({report.pre_repair_collision_count:,}/{report.n_items:,} duplicates) |"
    )
    lines.append(f"| Colliding buckets (`size >= 2`) | {report.colliding_buckets:,} |")
    lines.append(f"| Max bucket size | {report.max_bucket_size:,} |")
    lines.append(
        f"| Suffix vocabulary size | {report.suffix_vocab_size:,} "
        f"(tokens `0..{report.suffix_vocab_size - 1}`) |"
    )
    lines.append(
        f"| Items needing nonzero suffix (`suffix > 0`) | {report.items_needing_nonzero_suffix:,} / {report.n_items:,} |"
    )
    lines.append(
        f"| Items in colliding buckets (`size >= 2`) | {report.colliding_item_fraction * 100:.2f}% "
        f"({report.colliding_items:,}/{report.n_items:,}) |"
    )
    lines.append(f"| Extra tokens total | {report.extra_tokens_total:,} (1 per item) |")
    lines.append(
        f"| Post-repair uniqueness | {report.post_repair_uniqueness * 100:.2f}% "
        f"({report.unique_repaired_codes:,}/{report.n_items:,}, verified) |"
    )
    lines.append("")

    lines.append("## Ordering & Honesty Caveat")
    lines.append("")
    lines.append(f"- {report.ordering_note}")
    lines.append(f"- {report.honesty_caveat}")
    lines.append("")
    return "\n".join(lines)


def format_repair_json(report: RepairReport) -> str:
    """Serialize RepairReport as formatted JSON."""
    return json.dumps(report.to_dict(), indent=2)


def _fmt_diff_assignment(balanced: bool | None) -> str:
    if balanced is None:
        return "unspecified"
    return "balanced" if balanced else "standard"


def _fmt_diff_tokenizer(tokenizer: str | None) -> str:
    if tokenizer is None:
        return "unspecified"
    return tokenizer


def _fmt_diff_value(metric: str, val: int | float) -> str:
    if metric in INT_SCALAR_METRICS or (isinstance(val, int) and not isinstance(val, bool)):
        return f"{int(val)}"
    if metric == "health_score":
        return f"{val:.1f}"
    return f"{val:.4f}"


def _fmt_diff_delta(metric: str, val: int | float) -> str:
    if metric in INT_SCALAR_METRICS or (isinstance(val, int) and not isinstance(val, bool)):
        return f"{int(val):+d}"
    if metric == "health_score":
        return f"{val:+.1f}"
    return f"{val:+.4f}"


def _diff_metric_label(metric: str) -> str:
    if metric == "health_score":
        return "health_score (heuristic)"
    return metric


def format_diff_terminal(report: DiffReport) -> str:
    """Render a terminal diff table for `sid-doctor diff`."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("  sid-doctor  |  Diagnostic Report Diff (after - before)")
    lines.append("=" * 78)
    lines.append(
        f"Before : {report.before.path} "
        f"(source={report.before.source}, tokenizer={_fmt_diff_tokenizer(report.before.tokenizer)}, "
        f"n={report.before.n_items}, "
        f"L={report.before.levels}, K={report.before.codebook_size}, "
        f"assignment={_fmt_diff_assignment(report.before.balanced)})"
    )
    lines.append(
        f"After  : {report.after.path} "
        f"(source={report.after.source}, tokenizer={_fmt_diff_tokenizer(report.after.tokenizer)}, "
        f"n={report.after.n_items}, "
        f"L={report.after.levels}, K={report.after.codebook_size}, "
        f"assignment={_fmt_diff_assignment(report.after.balanced)})"
    )
    lines.append(
        f"Samples: before={report.before.decoding_samples} (temp={report.before.decoding_temperature:g}) | "
        f"after={report.after.decoding_samples} (temp={report.after.decoding_temperature:g}) | "
        f"Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append("")

    if report.warnings:
        lines.append("Config-Change Warnings (deltas may not be apples-to-apples)")
        lines.append("-" * 78)
        for warning in report.warnings:
            lines.append(f"  ! {warning}")
        lines.append("")

    lines.append("Scalar Metric Deltas (after - before)")
    lines.append("-" * 78)
    lines.append(f"  {'Metric':<36} {'Before':>11} {'After':>11} {'Delta':>12}")
    lines.append(f"  {'-' * 36} {'-' * 11} {'-' * 11} {'-' * 12}")
    for item in report.scalar_deltas:
        label = _diff_metric_label(item.metric)
        b_str = _fmt_diff_value(item.metric, item.before)
        a_str = _fmt_diff_value(item.metric, item.after)
        d_str = _fmt_diff_delta(item.metric, item.delta)
        lines.append(f"  {label:<36} {b_str:>11} {a_str:>11} {d_str:>12}")
    lines.append("")

    lines.append("Per-Level Deltas (after - before)")
    lines.append("-" * 78)
    for pl in report.per_level_diffs:
        lines.append(f"  {pl.metric}:")
        if not pl.comparable or pl.deltas is None:
            lines.append(f"    Not comparable ({pl.reason}).")
            continue
        for lvl, (b_v, a_v, d_v) in enumerate(zip(pl.before, pl.after, pl.deltas)):
            is_int = pl.metric == "dead_codes_per_level"
            if is_int:
                lines.append(
                    f"    Level {lvl:<3} : {int(b_v):>10d} -> {int(a_v):>10d}  (delta {int(d_v):+d})"
                )
            else:
                lines.append(
                    f"    Level {lvl:<3} : {b_v:>10.4f} -> {a_v:>10.4f}  (delta {d_v:+.4f})"
                )
    lines.append("")

    lines.append("Score Breakdown Deltas (Heuristic Penalties, after - before)")
    lines.append("-" * 78)
    if report.score_breakdown_diff.deltas:
        lines.append(f"  {'Penalty':<36} {'Before':>11} {'After':>11} {'Delta':>12}")
        lines.append(f"  {'-' * 36} {'-' * 11} {'-' * 11} {'-' * 12}")
        for item in report.score_breakdown_diff.deltas:
            lines.append(
                f"  {item.metric:<36} {item.before:>11.2f} {item.after:>11.2f} {item.delta:>+12.2f}"
            )
    else:
        lines.append("  No common score_breakdown penalty keys.")
    if report.score_breakdown_diff.only_in_before:
        lines.append(
            "  Only in before: " + ", ".join(report.score_breakdown_diff.only_in_before)
        )
    if report.score_breakdown_diff.only_in_after:
        lines.append(
            "  Only in after : " + ", ".join(report.score_breakdown_diff.only_in_after)
        )
    lines.append("")

    lines.append("Notes & Caveats")
    lines.append("-" * 78)
    lines.append(f"  * {report.honesty_caveat}")
    lines.append(f"  * {report.sampling_note}")
    lines.append("=" * 78)
    return "\n".join(lines)


def format_diff_markdown(report: DiffReport) -> str:
    """Render a Markdown diff report for `sid-doctor diff --report`."""
    lines: list[str] = []
    lines.append("# sid-doctor Diagnostic Report Diff")
    lines.append("")
    lines.append(
        f"- **Before:** `{report.before.path}` "
        f"(source: `{report.before.source}`, tokenizer: {_fmt_diff_tokenizer(report.before.tokenizer)}, "
        f"items: {report.before.n_items:,}, "
        f"L={report.before.levels}, K={report.before.codebook_size}, "
        f"assignment: {_fmt_diff_assignment(report.before.balanced)}, "
        f"samples: {report.before.decoding_samples}, temp: {report.before.decoding_temperature:g})"
    )
    lines.append(
        f"- **After:** `{report.after.path}` "
        f"(source: `{report.after.source}`, tokenizer: {_fmt_diff_tokenizer(report.after.tokenizer)}, "
        f"items: {report.after.n_items:,}, "
        f"L={report.after.levels}, K={report.after.codebook_size}, "
        f"assignment: {_fmt_diff_assignment(report.after.balanced)}, "
        f"samples: {report.after.decoding_samples}, temp: {report.after.decoding_temperature:g})"
    )
    lines.append(f"- **Runtime:** {report.runtime_ms:.2f} ms")
    lines.append("")

    if report.warnings:
        lines.append("## Config-Change Warnings")
        lines.append("")
        lines.append("> **Warning:** Configuration differs between reports; deltas may not be apples-to-apples.")
        lines.append("")
        for warning in report.warnings:
            lines.append(f"- {warning}")
        lines.append("")

    lines.append("## Scalar Metric Deltas (`after - before`)")
    lines.append("")
    lines.append("| Metric | Before | After | Delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    for item in report.scalar_deltas:
        label = _diff_metric_label(item.metric)
        b_str = _fmt_diff_value(item.metric, item.before)
        a_str = _fmt_diff_value(item.metric, item.after)
        d_str = _fmt_diff_delta(item.metric, item.delta)
        lines.append(f"| `{label}` | {b_str} | {a_str} | {d_str} |")
    lines.append("")

    lines.append("## Per-Level Deltas (`after - before`)")
    lines.append("")
    for pl in report.per_level_diffs:
        lines.append(f"### `{pl.metric}`")
        lines.append("")
        if not pl.comparable or pl.deltas is None:
            lines.append(f"_Not comparable ({pl.reason})._")
            lines.append("")
            continue
        lines.append("| Level | Before | After | Delta |")
        lines.append("| ---: | ---: | ---: | ---: |")
        is_int = pl.metric == "dead_codes_per_level"
        for lvl, (b_v, a_v, d_v) in enumerate(zip(pl.before, pl.after, pl.deltas)):
            if is_int:
                lines.append(f"| {lvl} | {int(b_v)} | {int(a_v)} | {int(d_v):+d} |")
            else:
                lines.append(f"| {lvl} | {b_v:.4f} | {a_v:.4f} | {d_v:+.4f} |")
        lines.append("")

    lines.append("## Score Breakdown Deltas (Heuristic Penalties)")
    lines.append("")
    if report.score_breakdown_diff.deltas:
        lines.append("| Penalty | Before | After | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        for item in report.score_breakdown_diff.deltas:
            lines.append(
                f"| `{item.metric}` | {item.before:.2f} | {item.after:.2f} | {item.delta:+.2f} |"
            )
    else:
        lines.append("_No common `score_breakdown` penalty keys._")
    if report.score_breakdown_diff.only_in_before:
        lines.append("")
        lines.append(
            "- **Only in before:** "
            + ", ".join(f"`{k}`" for k in report.score_breakdown_diff.only_in_before)
        )
    if report.score_breakdown_diff.only_in_after:
        lines.append("")
        lines.append(
            "- **Only in after:** "
            + ", ".join(f"`{k}`" for k in report.score_breakdown_diff.only_in_after)
        )
    lines.append("")

    lines.append("## Notes & Caveats")
    lines.append("")
    lines.append(f"- {report.honesty_caveat}")
    lines.append(f"- {report.sampling_note}")
    lines.append("")
    return "\n".join(lines)


def format_diff_json(report: DiffReport) -> str:
    """Serialize DiffReport as formatted JSON."""
    return json.dumps(report.to_dict(), indent=2)


def _fmt_inflation_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "n/a"
    return f"{ratio:.3f}x"


def format_evaluate_terminal(report: EvaluationReport) -> str:
    """Render a terminal summary for `sid-doctor evaluate` (CCE)."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("  sid-doctor  |  Collision-Corrected Evaluation (CCE)")
    lines.append("=" * 78)
    lines.append(
        f"Catalog     : {report.catalog_source} "
        f"(items={report.n_catalog_items:,}, levels={report.levels}, "
        f"unique_sids={report.unique_catalog_sids:,})"
    )
    lines.append(
        f"Predictions : {report.predictions_source} "
        f"(queries={report.n_queries:,}, "
        f"colliding targets g>1: {report.colliding_target_queries:,}/{report.n_queries:,} "
        f"[{report.colliding_target_query_rate * 100:.2f}%])"
    )
    lines.append(
        f"Cutoffs K   : {', '.join(str(k) for k in report.ks)} | "
        f"Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append("")

    lines.append("Mean Metrics Over Queries (SID-Level Reference vs. Item-Level CCE)")
    lines.append("-" * 78)
    lines.append(
        f"  {'K':>3}  {'SID Hit@K':>10}  {'ItemHit@K':>10}  {'Hit Ratio':>10}  "
        f"{'SID NDCG@K':>10}  {'ItemNDCG@K':>10}  {'NDCG Ratio':>10}"
    )
    lines.append(
        f"  {'-' * 3}  {'-' * 10}  {'-' * 10}  {'-' * 10}  "
        f"{'-' * 10}  {'-' * 10}  {'-' * 10}"
    )
    for m in report.per_k:
        lines.append(
            f"  {m.k:>3d}  {m.sid_hit:>10.4f}  {m.item_hit:>10.4f}  "
            f"{_fmt_inflation_ratio(m.hit_inflation_ratio):>10}  "
            f"{m.sid_ndcg:>10.4f}  {m.item_ndcg:>10.4f}  "
            f"{_fmt_inflation_ratio(m.ndcg_inflation_ratio):>10}"
        )
    lines.append("")

    lines.append("Prediction Hygiene Within First K (Denominator = Total Slots Evaluated)")
    lines.append("-" * 78)
    lines.append(
        f"  {'K':>3}  {'Total Slots':>11}  {'Invalid SIDs':>22}  {'Duplicates Removed':>22}"
    )
    lines.append(
        f"  {'-' * 3}  {'-' * 11}  {'-' * 22}  {'-' * 22}"
    )
    for m in report.per_k:
        inv_str = f"{m.invalid_predictions:,} ({m.invalid_prediction_rate * 100:.2f}%)"
        dup_str = f"{m.duplicate_predictions:,} ({m.duplicate_prediction_rate * 100:.2f}%)"
        lines.append(
            f"  {m.k:>3d}  {m.total_predictions:>11,}  {inv_str:>22}  {dup_str:>22}"
        )
    lines.append("")

    lines.append("Method, Semantics & Caveats")
    lines.append("-" * 78)
    lines.append(f"  * Reference : {report.citation}")
    lines.append(f"  * Semantics : {report.semantics_note}")
    lines.append(
        "  * Ratios    : Hit Ratio = SID Hit@K / ItemHit@K and NDCG Ratio = "
        "SID NDCG@K / ItemNDCG@K (descriptive inflation ratio; n/a when denominator is 0)."
    )
    lines.append(f"  * Caveat    : {report.honesty_caveat}")
    lines.append("=" * 78)
    return "\n".join(lines)


def format_evaluate_markdown(
    report: EvaluationReport,
    *,
    gate_evaluation: GateEvaluation | None = None,
) -> str:
    """Render a Markdown report for `sid-doctor evaluate --report`."""
    lines: list[str] = []
    lines.append("# sid-doctor Collision-Corrected Evaluation (CCE)")
    lines.append("")
    lines.append(
        f"- **Catalog:** `{report.catalog_source}` "
        f"(items: {report.n_catalog_items:,}, levels: {report.levels}, "
        f"unique SIDs: {report.unique_catalog_sids:,})"
    )
    lines.append(
        f"- **Predictions:** `{report.predictions_source}` "
        f"(queries: {report.n_queries:,}, colliding targets `g > 1`: "
        f"{report.colliding_target_queries:,}/{report.n_queries:,} "
        f"[{report.colliding_target_query_rate * 100:.2f}%])"
    )
    lines.append(
        f"- **Cutoffs `K`:** {', '.join(str(k) for k in report.ks)} | "
        f"**Runtime:** {report.runtime_ms:.2f} ms"
    )
    lines.append("")

    lines.append("## Mean Metrics Over Queries")
    lines.append("")
    lines.append(
        "| K | SID Hit@K | ItemHit@K | SID/Item Hit Ratio | "
        "SID NDCG@K | ItemNDCG@K | SID/Item NDCG Ratio |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in report.per_k:
        lines.append(
            f"| {m.k} | {m.sid_hit:.4f} | {m.item_hit:.4f} | "
            f"{_fmt_inflation_ratio(m.hit_inflation_ratio)} | "
            f"{m.sid_ndcg:.4f} | {m.item_ndcg:.4f} | "
            f"{_fmt_inflation_ratio(m.ndcg_inflation_ratio)} |"
        )
    lines.append("")

    lines.append("## Prediction Hygiene Within First K")
    lines.append("")
    lines.append(
        "| K | Total Slots Evaluated | Invalid SIDs | Invalid Rate | "
        "Duplicates Removed | Duplicate Rate |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in report.per_k:
        lines.append(
            f"| {m.k} | {m.total_predictions:,} | {m.invalid_predictions:,} | "
            f"{m.invalid_prediction_rate * 100:.2f}% | "
            f"{m.duplicate_predictions:,} | "
            f"{m.duplicate_prediction_rate * 100:.2f}% |"
        )
    lines.append("")

    if gate_evaluation is not None:
        lines.append(format_gates_markdown(gate_evaluation))
        lines.append("")

    lines.append("## Method, Semantics & Caveats")
    lines.append("")
    lines.append(f"- **Reference:** {report.citation}")
    lines.append(f"- **Semantics:** {report.semantics_note}")
    lines.append(
        "- **Inflation ratios:** `SID/Item Hit Ratio = SID Hit@K / ItemHit@K` and "
        "`SID/Item NDCG Ratio = SID NDCG@K / ItemNDCG@K` (descriptive ratios; `n/a` when the item-level denominator is 0)."
    )
    lines.append(f"- **Caveat:** {report.honesty_caveat}")
    lines.append("")
    return "\n".join(lines)


def format_evaluate_json(
    report: EvaluationReport,
    *,
    gate_evaluation: GateEvaluation | None = None,
) -> str:
    """Serialize EvaluationReport as formatted JSON."""
    data = report.to_dict()
    if gate_evaluation is not None:
        data["gates"] = gate_evaluation.to_dict()
    return json.dumps(data, indent=2)


def format_trie_terminal(report: TrieExportReport) -> str:
    """Render a concise terminal summary for `sid-doctor trie`."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Portable Prefix-Trie Export")
    lines.append("=" * 68)
    lines.append(
        f"Source: {report.source} | Output: {report.output_path} | "
        f"Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append("")
    lines.append("Trie Summary")
    lines.append("-" * 68)
    lines.append(f"  Format / version            : {report.format} (v{report.version})")
    lines.append(f"  Input items                 : {report.n_items:,}")
    lines.append(f"  Unique codes in trie        : {report.n_unique_codes:,}")
    if report.collisions_collapsed > 0:
        collapse_note = (
            f"{report.collisions_collapsed:,} "
            "(unique codes only; run `sid-doctor repair` first for unique item IDs)"
        )
    else:
        collapse_note = "0 (all input codes unique)"
    lines.append(f"  Collisions collapsed        : {collapse_note}")
    lines.append(f"  Levels (uniform depth)      : {report.levels}")
    lines.append(f"  Total trie nodes (w/ root)  : {report.n_nodes:,}")
    lines.append("")
    lines.append("Notes & Caveats")
    lines.append("-" * 68)
    lines.append(f"  * {report.honesty_caveat}")
    lines.append("=" * 68)
    return "\n".join(lines)


def format_trie_json(report: TrieExportReport) -> str:
    """Serialize TrieExportReport summary (not the trie body) as JSON."""
    return json.dumps(report.to_dict(), indent=2)


def format_encode_terminal(report: EncodeReport) -> str:
    """Render a concise terminal summary for `sid-doctor encode`."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Encode New Items (Base SIDs Only)")
    lines.append("=" * 68)
    lines.append(
        f"Embeddings: {report.embeddings_source} | Codebooks: {report.codebooks_source}"
    )
    lines.append(f"Output: {report.output_path} | Runtime: {report.runtime_ms:.1f} ms")
    lines.append("")
    lines.append("Encode Summary")
    lines.append("-" * 68)
    tok_desc = (
        f"{report.tokenizer} (balanced={str(report.balanced).lower()})"
        if report.tokenizer == "rkmeans"
        else report.tokenizer
    )
    lines.append(f"  Tokenizer                   : {tok_desc}")
    lines.append(
        f"  Codebook shape              : L={report.levels}, K={report.codebook_size}, dim={report.dim}"
    )
    lines.append(f"  Items encoded               : {report.n_items:,}")
    lines.append(
        f"  Code type                   : base codes only (length {report.levels}, no collision suffix)"
    )
    lines.append(
        f"  Unique codes (batch-only)   : {report.batch_unique_codes:,} / {report.n_items:,}"
    )
    lines.append(
        f"  Collisions (batch-only)     : {report.batch_collision_count:,} "
        f"({report.batch_collision_rate * 100.0:.2f}% within this batch; not catalog-wide)"
    )
    lines.append("")
    lines.append("Notes & Caveats")
    lines.append("-" * 68)
    lines.append(f"  * {report.honesty_caveat}")
    lines.append("=" * 68)
    return "\n".join(lines)


def format_encode_json(report: EncodeReport) -> str:
    """Serialize EncodeReport summary as JSON."""
    return json.dumps(report.to_dict(), indent=2)


def format_lookup_terminal(report: LookupReport) -> str:
    """Render a concise terminal summary for `sid-doctor lookup`."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Semantic ID Prefix Lookup")
    lines.append("=" * 68)
    lines.append(
        f"Source: {report.source} | Items: {report.n_items:,} | "
        f"Levels: {report.levels} | Runtime: {report.runtime_ms:.1f} ms"
    )
    lines.append("")
    lines.append("Lookup Summary")
    lines.append("-" * 68)
    lines.append(f"  Mode                        : {report.mode}")
    if report.mode == "item" and report.query_item_id is not None:
        lines.append(
            f"  Query item                  : {report.query_item_id}  "
            f"code={report.query_item_code}"
        )
    prefix_label = f"Prefix (len {report.prefix_len}/{report.levels})"
    lines.append(f"  {prefix_label:<28}: {report.prefix}")
    lines.append(
        f"  {'Matching items':<28}: {report.total_matches:,} / {report.n_items:,} "
        f"({report.catalog_share * 100.0:.2f}% of catalog)"
    )
    lines.append(f"  {'Unique full codes':<28}: {report.unique_full_codes:,}")
    shown_label = f"Shown / Omitted (limit {report.limit:,})"
    lines.append(
        f"  {shown_label:<28}: "
        f"{report.shown:,} shown, {report.omitted:,} omitted (sorted by item_id)"
    )
    lines.append("")
    lines.append("Matching Items (sorted by item_id)")
    lines.append("-" * 68)
    if not report.matches:
        lines.append("  (no items match this prefix)")
    else:
        id_width = min(max(len(m.item_id) for m in report.matches), 36)
        for m in report.matches:
            lines.append(f"  {m.item_id:<{id_width}}  {m.code}")
        if report.omitted > 0:
            lines.append(
                f"  ... {report.omitted:,} more matching item(s) omitted "
                f"(limit={report.limit:,}; max --limit is {MAX_LOOKUP_LIMIT:,})"
            )
    lines.append("")
    lines.append("Notes & Caveats")
    lines.append("-" * 68)
    lines.append(f"  * {report.honesty_caveat}")
    lines.append("=" * 68)
    return "\n".join(lines)


def format_lookup_json(report: LookupReport) -> str:
    """Serialize LookupReport as JSON."""
    return json.dumps(report.to_dict(), indent=2)


def format_gates_terminal(evaluation: GateEvaluation) -> str:
    """Render a concise PASS/FAIL quality-gate summary for terminal output."""
    status = "PASS" if evaluation.passed else "FAIL"
    passed_count = evaluation.total_count - evaluation.failed_count
    summary = (
        f"{passed_count}/{evaluation.total_count} passed"
        if evaluation.passed
        else f"{evaluation.failed_count}/{evaluation.total_count} failed"
    )
    lines: list[str] = [
        f"Quality Gates ({status}: {summary})",
        "-" * 68,
    ]
    for res in evaluation.results:
        tag = "PASS" if res.passed else "FAIL"
        if res.metric in {"health_score", "prefix1_ari", "full_code_ari"}:
            actual_str = f"{res.actual:.6g}"
            thresh_str = f"{res.threshold:.6g}"
        else:
            actual_str = f"{res.actual:.6g} ({res.actual * 100:.2f}%)"
            thresh_str = f"{res.threshold:.6g} ({res.threshold * 100:.2f}%)"
        metric_suffix = f"  [{res.metric}]" if "@" in res.metric else ""
        lines.append(
            f"  {tag}  {res.flag:<26}  actual={actual_str}  "
            f"threshold {res.operator} {thresh_str}{metric_suffix}"
        )
    return "\n".join(lines)


def format_gates_markdown(evaluation: GateEvaluation) -> str:
    """Render a Markdown Quality Gates section."""
    status = "PASS" if evaluation.passed else "FAIL"
    passed_count = evaluation.total_count - evaluation.failed_count
    summary = (
        f"{passed_count}/{evaluation.total_count} passed"
        if evaluation.passed
        else f"{evaluation.failed_count}/{evaluation.total_count} failed"
    )
    lines: list[str] = [
        "## Quality Gates",
        "",
        f"- **Status:** {status} ({summary})",
        "",
        "| Status | Flag | Metric | Actual | Threshold |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for res in evaluation.results:
        tag = "PASS" if res.passed else "FAIL"
        if res.metric in {"health_score", "prefix1_ari", "full_code_ari"}:
            actual_str = f"{res.actual:.6g}"
            thresh_str = f"{res.operator} {res.threshold:.6g}"
        else:
            actual_str = f"{res.actual:.6g} ({res.actual * 100:.2f}%)"
            thresh_str = f"{res.operator} {res.threshold:.6g} ({res.threshold * 100:.2f}%)"
        lines.append(
            f"| {tag} | `{res.flag}` | `{res.metric}` | {actual_str} | {thresh_str} |"
        )
    lines.append("")
    lines.append(
        "- **Policy note:** Quality-gate thresholds are user-chosen policy, not universal standards."
    )
    return "\n".join(lines)
