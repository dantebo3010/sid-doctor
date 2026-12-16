"""Terminal (ASCII), Markdown report card, and JSON formatters."""

from __future__ import annotations

import json

from .diagnostics import DiagnosticReport


def ascii_bar(fraction: float, width: int = 20) -> str:
    """Render a deterministic ASCII progress bar for a ratio in [0, 1]."""
    clamped = max(0.0, min(1.0, fraction))
    filled = int(round(clamped * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def format_terminal(report: DiagnosticReport) -> str:
    """Render a concise terminal diagnostic summary with ASCII bar visuals."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  sid-doctor  |  Semantic ID Health Check")
    lines.append("=" * 68)
    lines.append(
        f"Source: {report.source} | Items: {report.n_items} | "
        f"Levels: {report.levels} | Codebook: {report.codebook_size} | "
        f"Runtime: {report.runtime_ms:.1f} ms"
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
        f"- **Catalog:** {report.n_items} items | {report.levels} levels | "
        f"codebook size {report.codebook_size} (ID space: {report.id_space_size:,})"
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
    return "\n".join(lines)


def format_json(report: DiagnosticReport) -> str:
    """Serialize DiagnosticReport as formatted JSON."""
    return json.dumps(report.to_dict(), indent=2)
