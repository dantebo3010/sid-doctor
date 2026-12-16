# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`pyproject.toml` is currently at version `0.1.0`; no tagged release has been published yet.

## [Unreleased]

### Added

- **Core CPU-only, stdlib-only SID diagnostic engine & CLI (`demo`, `check`)** (`src/sid_doctor/`):
  - Deterministic clustered synthetic embedding generator and `.json`/`.csv` embedding loader (`data.py`) with uniform-dimension/finite-float validation and safety caps (`MAX_ITEMS=50,000`, `MAX_DIM=512`, `MAX_CLUSTERS=1,000`).
  - Pure-Python Residual K-Means tokenizer (`tokenizer.py`) with seeded k-means++ initialization, preserved empty clusters for dead-code diagnosis, and deterministic collision-disambiguation suffixes.
  - `PrefixTrie` (`trie.py`) verifying `0.0%` invalid IDs under trie-constrained decoding vs. unconstrained uniform and temperature-scaled decoding.
  - Diagnostic metrics, transparent 0–100 heuristic health score with auditable breakdown (`diagnostics.py`), and ASCII, Markdown (`--report`), SVG (`--svg`), and JSON (`--json`) formatters (`report.py`).
- **Real public dataset demo (`clinc150`)** (`src/sid_doctor/clinc150.py`):
  - Reproducible on-demand fetch and local cache (`.cache/clinc150/`) for CLINC150 `data_full.json` (CC BY 3.0, never bundled), with byte-size and runtime SHA-256 verification plus `--offline` and `--input` support.
  - Deterministic `blake2b` signed hashed TF-IDF embeddings (`dim=64`, unigrams + bigrams, corpus IDF, L2-normalized)—explicitly disclosed as real text, not neural embeddings.
  - Checked-in CLINC150 report card (`examples/clinc150-report-card.md`) and data-driven SVG summary (`examples/clinc150-health.svg`).
- **Preregistered seed-stability experiments E1 & E2** (`experiments/`, `src/sid_doctor/stability.py`):
  - **E1 (`FALSIFIED`):** Evaluated `rkmeans`, `pq`, and `random` across 5 seeds on CLINC150 `val` hashed TF-IDF vectors. RK-Means aggregate uniqueness was tight across seeds (`range = 0.0190 < 0.05`), but the preregistered `>= 0.20` ARI drop from `prefix_1` to `full_base` was falsified (`0.1911 -> 0.0990`, drop `0.0922`) because `prefix_1` ARI was already low on these vectors.
  - **E2 (`FALSIFIED`):** Tested 4-restart min-MSE selection (`BEST4`) and 5× longer Lloyd runs (`LONG`, `max_iter=100`) vs. `FIRST` (`max_iter=20`) on CLINC150 `val` (25 RK-Means runs). `BEST4` lowered mean final MSE (`0.6525 -> 0.6489`), but `prefix_1` ARI did not increase by `>= 0.10` (`0.1850 -> 0.1540`, gain `-0.0310`); `LONG` also lowered MSE (`0.6493`) with cross-seed `prefix_1` ARI `0.1945` and same-seed `FIRST` vs. `LONG` `prefix_1` ARI `0.9275` (`full_base` `0.1526`), supporting partition ambiguity over bad local minima on these vectors. Includes visual summary (`examples/e2-partition-ambiguity.svg`) and recorded JSON results (`experiments/results/`).
- **Codebook-size planner (`plan`)** (`src/sid_doctor/calculator.py`):
  - Uniform-random occupancy (balls-into-bins) reference calculator estimating codebook size `K`, capacity, expected collisions, catalog coverage, address bits, and unconstrained invalid-ID rate, with `--codebook-size` evaluation, `--json` output, and an explicit caveat that it is a reference baseline rather than a bound or prediction for real tokenizers.
- **First-principles interactive explainer page** (`docs/index.html`):
  - Self-contained offline/GitHub Pages visual guide to generative retrieval, Semantic IDs, RQ-VAE, prefix-trie constrained decoding, and `sid-doctor` diagnostics.
- **Adoption & community docs**:
  - Copy-paste usage recipes and verified input-format guide (`examples/README.md`).
  - GitHub issue and pull request templates (`.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md`).
  - Scoped contributor task suggestions with acceptance criteria (`CONTRIBUTING.md`).
