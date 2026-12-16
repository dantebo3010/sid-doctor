---
name: Feature request
about: Suggest a scoped, stdlib-only improvement to sid-doctor
title: "[feat]: "
labels: enhancement
assignees: ''
---

## Problem / Motivation

What problem does this solve for Semantic ID diagnostics, and why does it fit `sid-doctor`'s scope (CPU-only, Python 3.10+ stdlib only, deterministic, no downstream Recall@K/NDCG@K claims)?

## Proposed Design

Describe the proposed CLI flag, subcommand, metric, input format, or output artifact.

## Example Usage / Reproduction Sketch

```bash
PYTHONPATH=src python3 -m sid_doctor ...
```

## Acceptance Criteria

- [ ] Pure Python 3.10+ standard library only (zero external dependencies)
- [ ] CPU-only and deterministic (explicit `seed` for any randomized path)
- [ ] Unit tests added (`PYTHONPATH=src python3 -m unittest discover -s tests`)
- [ ] Documentation updated (`README.md`, `DESIGN.md`, `examples/README.md`, or `CHANGELOG.md` as applicable)
- [ ] No invented benchmarks, adoption claims, or unverified numbers

## Dataset Provenance & Licensing (required for any dataset proposal)

If proposing a new public dataset demo or experiment:
- **Dataset name & citation:**
- **Exact download URL:**
- **License (must permit on-demand user download; datasets are never bundled in this repo):**
- **Expected file size & SHA-256 (or checksum strategy):**
- **Embedding representation disclosure:** (state honestly whether hashed TF-IDF, precomputed vectors, etc.)

## Environment (if relevant)

- **Python version / OS:**
