# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`pyproject.toml` is currently at version `0.1.0`; no tagged release has been published yet.

## [Unreleased]

### Added

- **Measured RK-Means CPU scaling benchmark (`benchmarks/rkmeans_scaling.py`, `benchmarks/results/rkmeans_scaling.json`, `benchmarks/README.md`)**:
  - Stdlib-only benchmark timing `RKMeansTokenizer.fit_transform` on deterministic synthetic vectors (`generate_synthetic_embeddings`) across `n=300, 1000, 3000` and `dim=64, 384` (`L=3, K=24, max_iter=20, seed=42`), recording per-config wall seconds, Python version, and platform to JSON and printing a table.
  - Documented measured CPU timings (single run per config, synthetic vectors, pure Python; timings vary run to run: `n=300`: `1.13 s` at `dim=64`, `3.61 s` at `dim=384`; `n=1,000`: `5.27 s` at `dim=64`, `24.64 s` at `dim=384`; `n=3,000`: `25.09 s` at `dim=64`, `118.76 s` at `dim=384`) and plain-language practical limits for pure-Python execution in `benchmarks/README.md`, linked from `README.md`.
- **One-command git install docs (`README.md`, `examples/README.md`)**:
  - Made `pip install git+https://github.com/deep1blue/sid-doctor.git` (noting not on PyPI yet, Python >=3.10, no runtime dependencies) the primary install option while keeping the clone/editable workflow for contributors.

- **External item-IDs file option (`--ids PATH`) for `check`** (`src/sid_doctor/data.py`, `src/sid_doctor/cli.py`, `src/sid_doctor/__init__.py`):
  - Added `load_item_ids` and `apply_item_ids` (stdlib-only, UTF-8, `MAX_ITEMS=50,000` cap) supporting plain text (one ID per line; strips only `\r`/`\n` line endings, preserving spaces/tabs on non-empty IDs) and `.json` (JSON list of strings) so positional embedding inputs (`.npy`, matrix JSON, numeric-only CSV) can carry real item IDs into `--export-sids`, `audit`, and `compare`.
  - Fails fast before `RKMeansTokenizer.fit_transform` on empty/whitespace-only IDs, duplicates, non-string JSON entries, count mismatches, and conflicts with inputs that already carry explicit IDs.
  - Added unit and CLI round-trip tests in `tests/test_data.py` and `tests/test_cli.py`, and updated `README.md` and `examples/README.md`.

- **Stdlib-only NumPy `.npy` embedding input & base SID JSONL export (`--export-sids`)** (`src/sid_doctor/data.py`, `src/sid_doctor/sidfiles.py`, `src/sid_doctor/cli.py`):
  - Zero-dependency `.npy` parser (no `numpy`, never `pickle`/`eval`/`exec`; detected by `.npy` extension or `\x93NUMPY` magic bytes) supporting `.npy` v1.0/v2.0/v3.0 headers parsed via `ast.literal_eval`, 2-D C-contiguous (`fortran_order=False`) numeric arrays (`float16`/`32`/`64` and signed/unsigned 8/16/32/64-bit integers, little- and big-endian), assigning sequential row-index IDs (`item_00000`, ...), and rejecting object/pickle, Fortran-order, complex, boolean, structured, non-2-D, truncated/trailing-data, non-finite, and over-cap (`MAX_ITEMS=50,000`, `MAX_DIM=512`) files with clean CLI errors.
  - `--export-sids PATH` on `check`, `demo`, and `clinc150` (and `export_sids_jsonl` helper) writing JSONL (`{"id": ..., "sid": [...]}`) of **base semantic IDs (pre-suffix, length `L`, excluding disambiguation suffixes)** directly consumable by `sid-doctor audit` and `sid-doctor compare`.
  - Unit and CLI round-trip tests in `tests/test_data.py`, `tests/test_cli.py`, and `tests/test_clinc150.py` (constructed with stdlib `struct`), plus updated docs and verified copy-paste recipes in `README.md`, `examples/README.md`, `DESIGN.md`, and `docs/index.html`.

- **Pre-computed semantic ID `audit` and `compare` commands** (`src/sid_doctor/sidfiles.py`, `src/sid_doctor/audit.py`, `src/sid_doctor/report.py`, `src/sid_doctor/cli.py`):
  - Zero-embedding SID file parser supporting `.json` (list of objects, `{item_id: code}` map, or list of codes), `.jsonl`/`.ndjson`, and `.csv` (required header row with single code column or per-level integer columns), with a separate `MAX_SID_ITEMS=2,000,000` safety cap (independent of the `50,000` embedding `MAX_ITEMS` cap; files are loaded in memory).
  - `sid-doctor audit <file> [--codebook-size K | --codebook-sizes K0,K1,...] [--json] [--report PATH]`: exact (non-sampled) collision rate `(n - unique)/n`, colliding-bucket item fraction, bucket-size histogram, suffix requirements, per-level utilization and token entropy (handling `K=1`), per-prefix bucket imbalance (median over observed buckets), exact catalog coverage and uniform unconstrained invalid rate (`1 - coverage`), `0.00%` trie-constrained invalid by construction, inferred-codebook caveats, and deliberate omission of the 0–100 embedding health score.
  - `sid-doctor compare <before> <after> [--json] [--report PATH]`: item alignment and full-file summaries, prefix `1..min(L_before, L_after)` and full-code ARI reusing `stability.adjusted_rand_index`, exact match rates with relabeling caveat, and `O(n)` contingency-based co-membership pair retention (`precision`/`recall`/`F1` with `null`/`n/a` for undefined ratios).
  - Tiny synthetic illustration files (`examples/sids_before.jsonl`, `examples/sids_after.jsonl`), recipes in `examples/README.md`, and unit tests (`tests/test_sidfiles.py`, `tests/test_audit.py`).
- **Core CPU-only, stdlib-only SID diagnostic engine & CLI (`demo`, `check`)** (`src/sid_doctor/`):
  - Deterministic clustered synthetic embedding generator and `.json`/`.csv` embedding loader (`data.py`) with uniform-dimension/finite-float validation and safety caps (`MAX_ITEMS=50,000`, `MAX_DIM=512`, `MAX_CLUSTERS=1,000`).
  - Pure-Python Residual K-Means tokenizer (`tokenizer.py`) with seeded k-means++ initialization, preserved empty clusters for dead-code diagnosis, and deterministic collision-disambiguation suffixes.
  - `PrefixTrie` (`trie.py`) verifying `0.0%` invalid IDs under trie-constrained decoding vs. unconstrained uniform and temperature-scaled decoding.
  - Diagnostic metrics, transparent 0–100 heuristic health score with auditable breakdown (`diagnostics.py`), and ASCII, Markdown (`--report`), SVG (`--svg`), and JSON (`--json`) formatters (`report.py`).
- **Real public dataset demo (`clinc150`)** (`src/sid_doctor/clinc150.py`):
  - Reproducible on-demand fetch and local cache (`.cache/clinc150/`) for CLINC150 `data_full.json` (CC BY 3.0, never bundled), with byte-size and runtime SHA-256 verification plus `--offline` and `--input` support.
  - Deterministic `blake2b` signed hashed TF-IDF embeddings (`dim=64`, unigrams + bigrams, corpus IDF, L2-normalized)—explicitly disclosed as real text, not neural embeddings.
  - Checked-in CLINC150 report card (`examples/clinc150-report-card.md`) and data-driven SVG summary (`examples/clinc150-health.svg`).
- **Preregistered seed-stability experiments E1–E3** (`experiments/`, `src/sid_doctor/stability.py`, `src/sid_doctor/banking77.py`):
  - **E1 (`FALSIFIED`):** Evaluated `rkmeans`, `pq`, and `random` across 5 seeds on CLINC150 `val` hashed TF-IDF vectors. RK-Means aggregate uniqueness was tight across seeds (`range = 0.0190 < 0.05`), but the preregistered `>= 0.20` ARI drop from `prefix_1` to `full_base` was falsified (`0.1911 -> 0.0990`, drop `0.0922`) because `prefix_1` ARI was already low on these vectors.
  - **E2 (`FALSIFIED`):** Tested 4-restart min-MSE selection (`BEST4`) and 5× longer Lloyd runs (`LONG`, `max_iter=100`) vs. `FIRST` (`max_iter=20`) on CLINC150 `val` (25 RK-Means runs). `BEST4` lowered mean final MSE (`0.6525 -> 0.6489`), but `prefix_1` ARI did not increase by `>= 0.10` (`0.1850 -> 0.1540`, gain `-0.0310`); `LONG` also lowered MSE (`0.6493`) with cross-seed `prefix_1` ARI `0.1945` and same-seed `FIRST` vs. `LONG` `prefix_1` ARI `0.9275` (`full_base` `0.1526`), supporting partition ambiguity over bad local minima on these vectors. Includes visual summary (`examples/e2-partition-ambiguity.svg`) and recorded JSON results (`experiments/results/`).
  - **E3 (`SUPPORTED`):** Replicated E1's protocol (`rkmeans`, `pq`, `random`, `L=3, K=24`, `dim=64` hashed TF-IDF, seeds `0..4`) on single-domain BANKING77 `test` (CC-BY-4.0, `N=3,080` rows, `77` intents, never bundled, fetched on demand to `.cache/banking77/test.csv` with exact `239,961`-byte check, `--offline`/`--input`). RK-Means uniqueness range was `0.0182 < 0.05` and mean `prefix_1` ARI was `0.1565 <= 0.30` (`full_base` `0.0865`; PQ `prefix_1` `0.3172`, `full_base` `0.0972`; random `~0.0000`). Includes `experiments/run_e3.py`, `experiments/make_e3_svg.py`, `examples/e3-banking77-replication.svg`, and `experiments/results/e3_banking77_test.json`.
- **Codebook-size planner (`plan`)** (`src/sid_doctor/calculator.py`):
  - Uniform-random occupancy (balls-into-bins) reference calculator estimating codebook size `K`, capacity, expected collisions, catalog coverage, address bits, and unconstrained invalid-ID rate, with `--codebook-size` evaluation, `--json` output, and an explicit caveat that it is a reference baseline rather than a bound or prediction for real tokenizers.
- **First-principles interactive explainer page** (`docs/index.html`):
  - Self-contained offline/GitHub Pages visual guide to generative retrieval, Semantic IDs, RQ-VAE, prefix-trie constrained decoding, and `sid-doctor` diagnostics.
- **Adoption & community docs**:
  - Copy-paste usage recipes and verified input-format guide (`examples/README.md`).
  - GitHub issue and pull request templates (`.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md`).
  - Scoped contributor task suggestions with acceptance criteria (`CONTRIBUTING.md`).
