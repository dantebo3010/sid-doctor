# sid-doctor

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**Your semantic IDs are sick. Find out in 30 seconds.**

On real public text (**CLINC150 `val`**, 3,000 utterances across 150 intents, unsupervised 3-level RK-Means, `K=24`, 64-dim deterministic hashed TF-IDF—*not neural embeddings*): **83.6% of unconstrained uniform decodes are invalid IDs** (`78.4%` at `temp=0.7`) vs. **0.0% with trie-constrained decoding**, while **17.5% of items collide before disambiguation suffixes** and **65.7% of residual MSE remains** (Health Score **68.0/100, Grade C** vs. **81.7/100, Grade B** on synthetic Gaussians).

![sid-doctor CLINC150 real-dataset diagnostic summary](examples/clinc150-health.svg)

**One-command real public dataset demo** (Python 3.10+ stdlib only, CPU-only, ~20s, caches `data_full.json` locally under `.cache/`):

```bash
git clone https://github.com/deep1blue/sid-doctor.git && cd sid-doctor && PYTHONPATH=src python3 -m sid_doctor clinc150
```

**Already have semantic IDs? 30-second try-it** (no embeddings needed; runs on the bundled tiny synthetic example files — swap in your own SID catalog files (`.jsonl`/`.csv`/`.npy`/`.npz`, etc.) and `--predictions` as JSONL/NDJSON only (`.jsonl`/`.ndjson`, optional `.gz`), or replace `PYTHONPATH=src python3 -m sid_doctor` with `sid-doctor` after `pip install git+https://github.com/deep1blue/sid-doctor.git`):

```bash
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl
PYTHONPATH=src python3 -m sid_doctor evaluate --sids examples/sids_before.jsonl --predictions examples/predictions_cce.jsonl
```

*Real output on that tiny synthetic example (`12` items, `5` queries):* `audit` finds `9/12` unique codes (`25.00%` collisions, max bucket `3`, `83.33%` mean utilization, `85.9375%` exact uniform unconstrained invalid vs. `0.00%` trie-constrained); `compare` shows `0.00%` exact match (`0/11` common items) yet prefix-1/2 ARI `+1.0000` and full-code ARI `+0.6497`; `evaluate` shows `SID Hit@5 = 0.8000` vs. collision-corrected `ItemHit@5 = 0.5333` (`1.500x` inflation) and `SID NDCG@5 = 0.5861` vs. `ItemNDCG@5 = 0.4176` (`1.404x`; `4.00%` invalid, `4.00%` duplicate). Prefer an instant offline synthetic demo (~0.2s)? Run `PYTHONPATH=src python3 -m sid_doctor demo`. Full SID CLI options (`lookup`, `repair`, `trie`, formats) are [below](#already-have-semantic-ids-audit-and-compare-them).

> **Why collisions distort evaluation (Preregistered E6 proxy, `SUPPORTED`):** Under trie-constrained RK-Means (`L=3`, seeds `0..4`), Collision-Corrected Evaluation (CCE) `ndcg_inflation_ratio@10` rises from **`1.1617`** at pre-suffix collision rate **`0.2067`** (`K=8`) to **`8.3916`** at **`0.9467`** (`K=2`), tracking collision rate monotonically (**Spearman `1.0`**). *Scope & caveats:* CLINC150 proxy (`N=150` train intent prototypes, `4,500` held-out test queries), 64-dim hashed TF-IDF (not neural embeddings), zero-parameter residual-centroid scorer (not a trained seq2seq retriever), no downstream retrieval claim, and no novelty claim—CCE is Zhang et al. ([arXiv:2605.25330v2](https://arxiv.org/abs/2605.25330v2)). See [protocol](experiments/E6_PROTOCOL.md) · [results JSON](experiments/results/e6_clinc150_proxy.json) · [visual](examples/e6-cce-inflation.svg) · [Pages explainer](https://deep1blue.github.io/sid-doctor/#sec-e6).

> **Links:** [Copy-Paste Recipes (`examples/README.md`)](examples/README.md) · [Real CLINC150 Report Card (`examples/clinc150-report-card.md`)](examples/clinc150-report-card.md) · [Synthetic Report Card (`examples/report-card.md`)](examples/report-card.md) · [Experiments E1–E10 (`experiments/README.md`)](experiments/README.md) · [RK-Means CPU Scaling Benchmark (`benchmarks/README.md`)](benchmarks/README.md) · [Interactive First-Principles Guide (GitHub Pages)](https://deep1blue.github.io/sid-doctor/) (offline fallback: [`docs/index.html`](docs/index.html))

`sid-doctor` is a CPU-only, standard-library-only diagnostic tool for **semantic IDs (SIDs)**—the coarse-to-fine discrete token sequences used in generative retrieval for documents, catalogs, and items (as introduced in DSI and TIGER). Before spending GPU hours training a seq2seq retriever over broken discrete IDs, check your ID space for collisions, dead codebook entries, prefix imbalance, reconstruction error, sparse catalog coverage, and unconstrained vs. trie-constrained invalid-ID rates.

## Who This Is For

- **ML engineers and researchers** prototyping generative retrieval (DSI, TIGER, or custom hierarchical-ID models) for search, recommendations, or document/item indexing.
- **Anyone building or debugging discrete item tokenizers** who wants a fast, zero-dependency CPU sanity check on embeddings before launching seq2seq training.
- **Not for:** training neural tokenizers/retrievers or running end-to-end retrieval benchmarks—`sid-doctor evaluate` computes collision-corrected SID/item Hit@K and NDCG@K from prediction files you supply, but `sid-doctor` does not train models or run retrieval systems.

## Real Public Dataset vs. Synthetic (Measured CPU Runs)

All numbers below are from actual CPU-only runs (seed `42`, 500 decoding samples, `temp=0.7`):

| Metric | Real Text: CLINC150 `val` *(hashed TF-IDF, NOT neural)* | Real Text: BANKING77 `test` *(hashed TF-IDF, NOT neural)* | Synthetic Default *(clustered Gaussians)* |
| --- | --- | --- | --- |
| Items / structure | `3,000` utterances (`150` intents, unsupervised) | `3,080` utterances (`77` intents, unsupervised) | `300` items (`8` skewed clusters) |
| Vector representation | `64`-dim signed hashed TF-IDF (unigrams + bigrams, L2-norm) | `64`-dim signed hashed TF-IDF (unigrams + bigrams, L2-norm) | `16`-dim synthetic Gaussian clusters |
| Tokenizer config | `3` RK-Means levels, `K=24` (`13,824` ID space) | `3` RK-Means levels, `K=24` (`13,824` ID space) | `3` RK-Means levels, `K=12` (`1,728` ID space) |
| **Health Score** | **68.0 / 100 (Grade C)** | **70.2 / 100 (Grade B)** | **81.7 / 100 (Grade B)** |
| Pre-suffix collision rate | **17.53%** (`526/3,000` dupes, max bucket `6`) | **13.86%** (`427/3,080` dupes, max bucket `7`) | **10.67%** (`32/300` dupes, max bucket `3`) |
| Unique full IDs (w/ suffix) | `3,000 / 3,000` (`100.0%`) | `3,080 / 3,080` (`100.0%`) | `300 / 300` (`100.0%`) |
| Mean codebook utilization | `100.00%` (`0/24` dead per level) | `100.00%` (`0/24` dead per level) | `100.00%` (`0/12` dead per level) |
| L0 prefix imbalance / entropy | `1.40x` · `4.55 / 4.58 bits` (`99.3%`) | `1.36x` · `4.57 / 4.58 bits` (`99.7%`) | `2.04x` · `3.36 / 3.58 bits` (`93.8%`) |
| Reconstruction MSE drop | `1.0000 -> 0.6566` (`34.3%` drop; `65.7%` left) | `1.0000 -> 0.6557` (`34.4%` drop; `65.6%` left) | `25.3763 -> 1.6016` (`93.7%` drop; `6.3%` left) |
| Catalog coverage of ID space | `17.90%` (`2,474 / 13,824`) | `19.19%` (`2,653 / 13,824`) | `15.51%` (`268 / 1,728`) |
| **Unconstrained (uniform) invalid** | **83.60%** | **83.20%** | **84.60%** |
| **Unconstrained (`temp=0.7`) invalid** | **78.40%** | **78.20%** | **69.20%** |
| **Trie-constrained invalid** | **0.00%** | **0.00%** | **0.00%** |
| Measured CPU runtime | `20.3 s` (`20,282 ms`) | `21.7 s` (`21,651 ms`) | `0.18 s` (`176 ms`) |

Notice why real text matters: synthetic Gaussians compress cleanly (`93.7%` MSE reduction), whereas real sparse utterance vectors retain `65.7%` residual MSE and suffer `17.53%` pre-suffix collisions even with `K=24`.

## Seed-Stability Checks (Preregistered Experiments E1–E5)

In E1 (`experiments/README.md`), RK-Means aggregate metrics on CLINC150 `val` (`N=3,000`, 150 intents) were tight across seeds (`uniqueness` range `0.0190`) while cross-seed item assignments churned (`prefix_1` ARI `0.1911`, `full_base` `0.0990`).

- **E2 (`FALSIFIED`, CLINC150 `val`, 25 RK-Means runs, 619.9 s CPU):** Testing bad local minima vs. partition ambiguity, `BEST4` lowered mean final MSE (`0.6525 -> 0.6489`), but `prefix_1` ARI moved from `0.1850` to `0.1540` (gain `-0.0310 < 0.10`). `LONG` (`max_iter=100`) also lowered MSE (`0.6493`) while keeping cross-seed `prefix_1` ARI at `0.1945` (`full_base` `0.1131`; same-seed `FIRST` vs `LONG` `prefix_1` ARI `0.9275`, `full_base` `0.1526`), supporting **partition ambiguity** over bad local minima on these hashed TF-IDF vectors ([`e2_clinc150_val.json`](experiments/results/e2_clinc150_val.json)).
- **E3 (`SUPPORTED`, BANKING77 `test`, CC-BY-4.0, `N=3,080`, 77 single-domain intents, 150.6 s CPU):** Replicating E1's protocol (`dim=64` hashed TF-IDF—*not neural*, `L=3, K=24`, seeds `0..4`), RK-Means uniqueness stayed tight across seeds (mean `0.8467`, range `0.0182 < 0.05`; MSE `0.6579`) while assignments churned (`prefix_1` ARI `0.1565 <= 0.30`, `full_base` `0.0865`; PQ `prefix_1` `0.3172`, `full_base` `0.0972`; random `~0.0000`). Replication/resource evidence only; no downstream Recall/MRR/NDCG claim. See [`experiments/README.md`](experiments/README.md) and [`e3_banking77_test.json`](experiments/results/e3_banking77_test.json).
- **E4 (`FALSIFIED`, CLINC150 `val`, `384`-dim `all-MiniLM-L6-v2` Apache-2.0, `L=3, K=24`, seeds `0..4`; this-machine CPU runtimes: embed `17.7 s`, stability `775.1 s`):** Replacing E1's 64-dim hashed TF-IDF with dense neural embeddings (optional ONNX embed stage isolated from the stdlib-only core) raised cross-seed ARI (`rkmeans` `prefix_1` `0.1911 -> 0.4887`, `full_base` `0.0990 -> 0.3589`; `pq` `prefix_1` `0.4629`, `full_base` `0.5526`), meeting the `[0.2911, 0.70]` ARI band, **but** learned uniqueness fell sharply (`rkmeans` `0.8379 -> 0.2340`, pre-suffix collision `0.7660`; `pq` `0.1397`, collision `0.8603`) and RK-Means uniqueness varied more across seeds (`range 0.1007 >= 0.05`), falsifying the preregistered hypothesis. Random codes stayed at `0.8979` uniqueness (`~0.000` ARI, `null` MSE)—not "better", since they ignore embeddings. Tighter semantic clusters at small fixed `K=24, L=3` are a plausible, untested explanation for a future codebook-size sweep. Single corpus, single model, no downstream Recall/NDCG/MRR claim ([`experiments/README.md`](experiments/README.md), [`e4_clinc150_minilm.json`](experiments/results/e4_clinc150_minilm.json)).
- **E5 (`FALSIFIED`, CLINC150 `val`, cached E4 `all-MiniLM-L6-v2`, RK-Means only, seeds `0..2`; this-machine CPU new fits `1,117.9 s`, E4 `K=24, L=3` baseline reused):** Increasing capacity raised mean uniqueness on these vectors from `0.2402` (`K=24, L=3`) to `0.4121` (`K=48, L=3`, `+0.1719`) and `0.4438` (`K=24, L=4`, `+0.2036`); adding a level met the preregistered `+0.20` threshold (`0.4402`) while doubling `K` did not, **falsifying** the hypothesis. Final reconstruction MSE moved the other way (`K=48, L=3`: `0.4881` vs. `K=24, L=4`: `0.5389`, baseline `0.5799`), and `full_base` ARI was lower on `L=4` (`0.3229` vs. `0.3689` baseline; `prefix_1` ARI `~0.53` across configs). Descriptive result only (one corpus, one model, 3 seeds, not a general law, no downstream Recall/NDCG/MRR claim; [`experiments/README.md`](experiments/README.md), [`e5_clinc150_minilm_capacity.json`](experiments/results/e5_clinc150_minilm_capacity.json)).

![sid-doctor E4 dense neural all-MiniLM-L6-v2 vs E1 hashed TF-IDF visual](examples/e4-minilm-dense-embeddings.svg)

![sid-doctor E5 RK-Means capacity sweep on all-MiniLM-L6-v2 visual](examples/e5-minilm-capacity-sweep.svg)

- **E7 (`FALSIFIED`, UCI Online Retail II CC BY 4.0, real temporal retail baskets, `N=4,230` train catalog items, `500` held-out test queries, `384`-dim `all-MiniLM-L6-v2` description-only embeddings, `L=3`, seeds `0..2`, offline CPU `167.9 s`):** Under per-query context-excluded CCE (Zhang et al., `arXiv:2605.25330v2`), trie-constrained RK-Means `K=24` achieved `item_hit@10 = 0.0642` (`K=12`: `0.0564`), beating query-blind `train_popularity` (`0.0380`) but retaining only `31.8%` (~a third) of `exact_cosine` (`0.2020`), missing the preregistered `>= 50%` retention threshold (`0.1010`) and **falsifying** the hypothesis. Unadjusted `sid_hit@10` looked much higher and inverted capacity order (`K=12`: `0.1753` vs. `K=24`: `0.1060`). Zero-parameter residual-centroid scorer (not a trained seq2seq/generative recommender), description-only embeddings, one wholesale retailer; does not generalize to trained generative recommenders ([protocol](experiments/E7_PROTOCOL.md) · [results JSON](experiments/results/e7_online_retail_ii.json) · [visual](examples/e7-retail-basket.svg) · [details](experiments/README.md#preregistered-experiment-e7) · [Pages explainer](https://deep1blue.github.io/sid-doctor/#sec-e7)).

![sid-doctor E7 retail basket retrieval under RK-Means SID quantization visual](examples/e7-retail-basket.svg)

- **E8 (`FALSIFIED`, UCI Online Retail II CC BY 4.0, identical E7 split/catalog/queries `N=4,230` / `500` queries, train-only `128`-dim collaborative SVD vs. reused E7 `384`-dim `all-MiniLM-L6-v2` text, `L=3`, seeds `0..2`, offline CPU `132.8 s`):** Preregistered hypothesis required collaborative vectors to beat E7 on **both** exact cosine and RK-Means `K=24` CCE `item_hit@10` (Zhang et al., `arXiv:2605.25330v2`). Collaborative exact `item_hit@10` (`0.1980`) did **not** beat E7 text exact (`0.2020`, `-0.0040`), **falsifying** the primary hypothesis, even though collaborative `K=24` CCE `item_hit@10` (`0.1233`) was higher than E7 `K=24` (`0.0642`, `+0.0591`; `K=12`: `0.0994`, unadjusted `sid_hit@10`: `0.2700` at `K=12` vs. `0.2213` at `K=24`; descriptive retention vs. own exact: `62.3%` vs. E7's `31.8%`). Zero-parameter scorer (not seq2seq), unmatched dimension (`128` vs. `384`, comparing pipelines rather than isolated signal), one untuned recipe, one UK wholesale corpus; no novelty or general downstream claim ([protocol](experiments/E8_PROTOCOL.md) · [results JSON](experiments/results/e8_online_retail_ii_collab.json) · [visual](examples/e8-collab-retail.svg) · [details](experiments/README.md#preregistered-experiment-e8)).

![sid-doctor E8 collaborative vs text embeddings under RK-Means SID quantization visual](examples/e8-collab-retail.svg)

- **E9 (`FALSIFIED`, UCI Online Retail II CC BY 4.0, identical E7/E8 split/catalog/queries `N=4,230` / `500` queries, equal-energy `512`-dim hybrid of reused E7 `384`-dim text + reused E8 `128`-dim collab, `L=3`, seeds `0..2`, offline CPU `204.3 s`):** Preregistered hypothesis required the untuned `50/50` hybrid to beat the best committed single-signal baseline on **both** exact cosine and RK-Means `K=24` CCE `item_hit@10` (Zhang et al., `arXiv:2605.25330v2`). Hybrid exact `item_hit@10` (`0.2360`) beat E7 text exact (`0.2020`, `+0.0340`), **but** hybrid `K=24` CCE `item_hit@10` (`0.1122`) did **not** beat E8 collaborative `K=24` (`0.1233`, `-0.0112`), **falsifying** the primary hypothesis (descriptive only: `K=12` CCE `0.0972`, unadjusted `sid_hit@10` `0.2433` at `K=12` vs. `0.1980` at `K=24`, retention vs. own exact `47.5%` vs. E8's `62.3%` and E7's `31.8%`). Zero-parameter scorer (not seq2seq), single untuned equal-energy recipe, differing block dims (`384` vs. `128`; `512` total), one UK wholesale corpus; no novelty or general downstream claim ([protocol](experiments/E9_PROTOCOL.md) · [results JSON](experiments/results/e9_online_retail_ii_hybrid.json) · [visual](examples/e9-hybrid-retail.svg) · [details](experiments/README.md#preregistered-experiment-e9) · [Pages explainer](https://deep1blue.github.io/sid-doctor/#sec-e9)).

![sid-doctor E9 equal-energy hybrid text plus collaborative embeddings under RK-Means SID quantization visual](examples/e9-hybrid-retail.svg)

- **E10 (`FALSIFIED`, UCI Online Retail II CC BY 4.0, identical E8 split/catalog/queries `N=4,230` / `500` queries, `8,000` train pairs, `K=24, L=3`, seeds `0..2`, offline CPU `213.8 s`):** First trained model in the series — three `numpy`-only linear softmax heads (`11,016` params/seed, `300` full-batch GD epochs, `lr=0.5`, `lambda=1e-4`, exact trie-valid catalog SID decoding) on E8's `128`-dim collaborative vectors. Mean per-query context-excluded CCE `item_hit@10` was **`0.0472`** (`± 0.0034`) vs. reused E8 zero-parameter **`0.1233`** (`± 0.0162`, delta `-0.0761`), **falsifying** the primary hypothesis (descriptive only: unadjusted `sid_hit@10` `0.1760`, `hit_infl@10 = 3.7225×` vs. E8's `1.8209×`; `invalid@10 = 0.50%` from context-excluded SIDs, `dup@10 = 0.0000`; train loss `9.5342 -> 6.9100`). One untuned linear recipe (not a transformer/seq2seq), one UK wholesale corpus; no novelty or general claim, and no suggestion that trained models in general lose to zero-parameter scorers ([protocol](experiments/E10_PROTOCOL.md) · [results JSON](experiments/results/e10_online_retail_ii_linear_sid.json) · [visual](examples/e10-linear-sid-retail.svg) · [details](experiments/README.md#preregistered-experiment-e10) · [Pages explainer](https://deep1blue.github.io/sid-doctor/#sec-e10)).

![sid-doctor E10 trained linear autoregressive SID model vs E8 zero-parameter residual-centroid scorer visual](examples/e10-linear-sid-retail.svg)

### CLINC150 Provenance & Reproduction

`sid-doctor` **never bundles or redistributes** CLINC150. Running `clinc150` fetches `data_full.json` once into `.cache/clinc150/` (gitignored), verifies byte size (`2,495,390` bytes), computes runtime SHA-256, and supports `--offline` and `--input PATH` for air-gapped or pre-downloaded copies:

```bash
# Fetch once to .cache/clinc150/ and generate report card + SVG:
PYTHONPATH=src python3 -m sid_doctor clinc150 \
  --report examples/clinc150-report-card.md \
  --svg examples/clinc150-health.svg

# Re-run strictly offline using cache or a local copy:
PYTHONPATH=src python3 -m sid_doctor clinc150 --offline
PYTHONPATH=src python3 -m sid_doctor clinc150 --input /path/to/data_full.json --offline
```

- **Dataset:** CLINC150, Larson et al. (2019), *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*
- **Authors repo:** [https://github.com/clinc/oos-eval/](https://github.com/clinc/oos-eval/)
- **License:** Creative Commons Attribution 3.0 Unported (CC BY 3.0) ([LICENSE](https://github.com/clinc/oos-eval/blob/master/LICENSE))
- **Exact download URL:** `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json`
- **Master revision (observed Dec 15, 2026):** `828f8093932c8fe6ca7936c3d2e52903b1c523de`
- **GitHub blob SHA (`data/data_full.json`):** `7a7b26c5f2dfbbf213f3e67d2dd0727e1af545aa` (`2,495,390` bytes)
- **Observed runtime SHA-256:** `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`
- **UCI mirror / citation:** CLINC150 [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5MP58
- **Embedding disclosure:** Deterministic `hashlib.blake2b` signed hashed TF-IDF (word unigrams + bigrams, corpus IDF from `val`, L2-normalized, `dim=64`)—**real text, NOT neural embeddings**. Intent labels are used solely for provenance/counts, never for supervised tokenizer training.

### BANKING77 Provenance & Reproduction

`sid-doctor` **never bundles or redistributes** BANKING77. Running `banking77` fetches `test.csv` once into `.cache/banking77/` (gitignored), verifies exact byte size (`239,961` bytes), computes runtime SHA-256, and supports `--offline` and `--input PATH` for air-gapped or pre-downloaded copies:

```bash
# Fetch once to .cache/banking77/ and run diagnostics:
PYTHONPATH=src python3 -m sid_doctor banking77

# Re-run strictly offline using cache or a local copy:
PYTHONPATH=src python3 -m sid_doctor banking77 --offline
PYTHONPATH=src python3 -m sid_doctor banking77 --input /path/to/test.csv --offline
```

- **Dataset:** BANKING77, Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*, [arXiv:2003.04807](https://arxiv.org/abs/2003.04807) (`test` split: `3,080` utterances across `77` intents)
- **Authors repo:** [https://github.com/PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets)
- **License:** Creative Commons Attribution 4.0 International (CC-BY-4.0) ([license](https://creativecommons.org/licenses/by/4.0/))
- **Exact download URL:** `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv`
- **Master revision:** `57ec275d8078af65b7731c2a98be812d844a6d6b`
- **GitHub blob SHA (`banking_data/test.csv`):** `799687a8367359432985b8b13d85a2baf73f92dd` (`239,961` bytes)
- **Observed runtime SHA-256:** `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d`
- **Embedding disclosure:** Deterministic `hashlib.blake2b` signed hashed TF-IDF (word unigrams + bigrams, corpus IDF from `test`, L2-normalized, `dim=64`)—**real text, NOT neural embeddings**. Tokenizer is unsupervised; intent labels are used solely for provenance/counts.

### Real Dense Neural Embeddings Try-It (CLINC150 `val` + `all-MiniLM-L6-v2`)

Want to run `sid-doctor` end to end on real **dense neural embeddings** rather than hashed TF-IDF? Reuse the pinned E4 embed stage (`experiments/run_e4.py --stage embed`) to encode CLINC150 `val` (`3,000` utterances, `150` intents, CC BY 3.0) with [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`Apache-2.0`, pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-dim mean-pooled L2-normalized `float32`), then run the existing stdlib-only `sid-doctor check`, `audit`, and `repair` commands:

- **Dependency & data isolation:** `src/sid_doctor/` stays 100% Python stdlib-only. Optional ONNX inference packages (`onnxruntime`, `tokenizers`, `numpy`) live in a gitignored `.venv`, and downloaded datasets/models/embeddings stay under gitignored `.cache/` (never bundled).
- **Sizes & provenance:** One-time network fetch for a fresh user downloads ~`93.4 MB` into `.cache/` (`data_full.json`: `2,495,390` bytes, SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`; `onnx/model.onnx`: `90,405,214` bytes, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`; `tokenizer.json`: `466,247` bytes, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`) and writes `.cache/e4_minilm/clinc150_val_minilm_l6_v2.npy` (`4,608,128` bytes, shape `(3000, 384)`, SHA-256 `1127bec5fcf291801c1611ea33a05bf930eb852f22b007ee1537570bd01ee929`; E4 metadata recorded `17.7 s` CPU for `--stage embed`). Pass `--offline` once cached; if `.npy` is already present, skip Step 1 completely and run Steps 2–4 strictly offline with stdlib-only `python3`. *(Verification note: in this repo's check environment, `.cache/clinc150/data_full.json` and `.cache/e4_minilm/clinc150_val_minilm_l6_v2.npy` were already cached from E4, so Steps 2–4 below were executed end to end offline; fresh network download and `.venv` ONNX execution were not re-run during this check.)*

```bash
# 1. Optional isolated venv + one-time embed stage (skip if .cache/e4_minilm/clinc150_val_minilm_l6_v2.npy exists):
python3 -m venv .venv
.venv/bin/pip install onnxruntime tokenizers numpy
PYTHONPATH=src .venv/bin/python experiments/run_e4.py --stage embed          # or add --offline when cached

# 2. Write real CLINC150 val item IDs (clinc150_val_00000..clinc150_val_02999, stdlib-only, offline):
PYTHONPATH=src python3 -c "
from pathlib import Path
from sid_doctor.clinc150 import fetch_clinc150_bytes, parse_clinc150_split
raw, *_ = fetch_clinc150_bytes(offline=True)
item_ids, _, _ = parse_clinc150_split(raw, split='val')
Path('.cache/e4_minilm/clinc150_val_ids.txt').write_text('\n'.join(item_ids) + '\n', encoding='utf-8')
"

# 3. Diagnose the 384-dim neural .npy embeddings with real IDs and export base SIDs (stdlib-only, offline):
PYTHONPATH=src python3 -m sid_doctor check \
  --input .cache/e4_minilm/clinc150_val_minilm_l6_v2.npy \
  --ids .cache/e4_minilm/clinc150_val_ids.txt \
  --levels 3 --codebook-size 24 --seed 42 \
  --export-sids .cache/e4_minilm/clinc150_val_minilm_s42.jsonl

# 4. Audit exported base SIDs (exact metrics + top 5 colliding buckets), repair collisions, and verify:
PYTHONPATH=src python3 -m sid_doctor audit \
  .cache/e4_minilm/clinc150_val_minilm_s42.jsonl --codebook-size 24 --show-collisions 5
PYTHONPATH=src python3 -m sid_doctor repair \
  .cache/e4_minilm/clinc150_val_minilm_s42.jsonl \
  --out .cache/e4_minilm/clinc150_val_minilm_s42_repaired.jsonl --force
PYTHONPATH=src python3 -m sid_doctor audit \
  .cache/e4_minilm/clinc150_val_minilm_s42_repaired.jsonl --codebook-sizes 24,24,24,25
```

- **Measured CPU output (this machine, stdlib-only offline run on cached `.npy`):**
  - `check` (`59.2 s` CPU): **Health Score `45.2/100 (Grade D)`**, **`74.67%` pre-suffix collisions** (`2,240/3,000` dupes, `760/3,000` unique base codes, max bucket `25`), `100.00%` utilization (`0/24` dead/level), L0 imbalance `2.41x` (`4.44/4.58` bits), MSE `1.0000 -> 0.5804` (`42.0%` drop), `5.50%` catalog coverage, sampled (`n_samples=500`, default `--samples 500`) unconstrained invalid `95.40%` uniform / `44.20%` `temp=0.7` vs. **`0.00%` trie-constrained**.
  - `audit --show-collisions 5` (`83.8 ms`): exact `760/3,000` unique base codes, **`90.97%` (`2,729/3,000`) items in `489` colliding buckets** (largest buckets `[10, 11, 12]` and `[13, 3, 3]` at `size=25`), exact uniform unconstrained invalid `94.5023%` (`1 - coverage`, vs. `check`'s 500-sample estimate) vs. `0.00%` trie-constrained.
  - `repair` (`202.6 ms`) + post-repair `audit` (`73.4 ms`): `L = 3 -> 4` (suffix vocab `25`), verified `3,000/3,000` unique (`0.00%` collisions, max bucket `1`, exact coverage `0.8681%`, exact uniform invalid `99.1319%`).
- **What this proves and does not prove:** Shows the stdlib-only CLI (`check -> audit -> repair`) running end to end on real 384-dim dense neural `.npy` vectors with real item IDs, surfacing severe codebook crowding (`74.67%` collisions at `K=24, L=3` vs. `17.53%` on 64-dim hashed TF-IDF). It makes **no downstream retrieval quality claim** (no Recall@K, NDCG@K, or MRR@K; heuristic health score only; single corpus, single model, single seed; suffix repair guarantees unique IDs only and does not fix semantic crowding). See [`examples/README.md`](examples/README.md) for the full recipe.

## Install & 30-Second Quickstart

Requires **Python >=3.10** with **no runtime dependencies** (standard library only). Not on PyPI yet—install directly from git in one command:

```bash
pip install git+https://github.com/deep1blue/sid-doctor.git
sid-doctor --version   # 0.1.0
sid-doctor demo        # instant offline synthetic sanity check (~0.2s)
sid-doctor clinc150    # real public text demo (~20s CPU, caches data_full.json)
sid-doctor banking77   # second real public text demo (~22s CPU, caches test.csv)
```

For contributors (clone & editable install, or run directly from a checkout):

```bash
git clone https://github.com/deep1blue/sid-doctor.git && cd sid-doctor
pip install -e . --no-build-isolation

# Or run without installing:
PYTHONPATH=src python3 -m sid_doctor demo
PYTHONPATH=src python3 -m sid_doctor demo --report examples/report-card.md
```

See [`examples/README.md`](examples/README.md) for copy-paste recipes (synthetic demo, codebook planner, verified JSON/CSV input formats, offline CLINC150, and Markdown/SVG/JSON exports), plus [`examples/clinc150-report-card.md`](examples/clinc150-report-card.md) (real public text) and [`examples/report-card.md`](examples/report-card.md) (synthetic) for unmodified Markdown report cards generated by `--report`.

## Already Have Semantic IDs? Audit and Compare Them

If you already have semantic IDs from an RQ-VAE, TIGER, or custom tokenizer, you do not need embeddings. `sid-doctor` provides two exact, zero-dependency commands:

```bash
# Audit one pre-computed SID file (exact metrics, no sampling):
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4
# Or per-level codebook sizes / JSON / Markdown report / self-contained SVG / opt-in collision buckets:
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-sizes 4,4,4 --json
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4 --show-collisions 5
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4 --report audit.md --svg examples/sids-before-audit.svg

# Compare two SID assignments (e.g., before/after a tokenizer retrain):
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl --json --report compare.md

# Exact prefix lookup by explicit --prefix or by --item (terminal or --json only):
PYTHONPATH=src python3 -m sid_doctor lookup examples/sids_before.jsonl --prefix 0,0
PYTHONPATH=src python3 -m sid_doctor lookup examples/sids_before.jsonl --item item-01
PYTHONPATH=src python3 -m sid_doctor lookup examples/sids_before.jsonl --prefix 0,1 --json
```

- **Supported SID formats (by extension):** `.json` (list of objects with `id`/`item_id` + `sid`/`semantic_id`/`code`/`codes`, `{item_id: code}` map, or list of codes), `.jsonl`/`.ndjson` (one object per line), `.csv`/`.tsv` (comma- or tab-delimited; header required: `id`/`item_id` plus either a single code column or one integer column per level; source labels `csv:` / `tsv:`), their gzip-compressed UTF-8 text forms `.json.gz`, `.jsonl.gz`, `.ndjson.gz`, `.csv.gz`, `.tsv.gz` (stdlib `gzip` only, decompressed in memory with bounded chunked reads capped at `MAX_GZIP_DECOMPRESSED_BYTES=256 MiB`, reusing the exact same parsers, validation, explicit-ID/sidecar rules, and `MAX_SID_ITEMS` cap; source labels use `json.gz:`, `jsonl.gz:`, `csv.gz:`, `tsv.gz:`; unsupported `.gz` extensions such as `.npy.gz` or `.txt.gz` are rejected), `.npy` (2-D C-contiguous non-negative integer NumPy array of shape `(n_items, levels)`, signed/unsigned 8/16/32/64-bit, parsed with stdlib only — no `numpy`, no pickle/`eval`/`exec`; floats, booleans, objects, complex/string/structured dtypes, Fortran order, and negative tokens are rejected), and `.npz` (stdlib `zipfile`, read strictly in memory without extracting to disk; `STORED`/`DEFLATED` flat `.npy` members only; primary member `codes.npy`, or accepted when the archive has a single `.npy` member other than `ids.npy`, plus optional 1-D fixed-width Unicode `U` / UTF-8 bytes `S` `ids.npy`; rejects unsafe paths, duplicates, non-`.npy` members, encryption, unsupported compression, object/pickle dtypes, and member-count/size caps `MAX_NPZ_MEMBERS=16`, `MAX_NPZ_MEMBER_BYTES=256 MiB`, `MAX_NPZ_TOTAL_BYTES=512 MiB` with bounded reads). For text formats, codes may be lists of non-negative ints/digit-strings or strings separated by `-`, `_`, `/`, `:`, or whitespace. Positional sources (`.npy`, `.npz` without `ids.npy`, and JSON/JSON-gzip list-of-codes) assign string indices `"0"`, `"1"`, ... unless paired with an external UTF-8 item-ID sidecar (plain text one ID per line, or `.json` list of strings; row order must match the code rows): pass `--ids PATH` to `audit`/`repair`/`evaluate`/`lookup`, or `--before-ids PATH` / `--after-ids PATH` to `compare` (combining a sidecar with an explicit-ID input — including `.npz` containing `ids.npy` — count mismatches, duplicates, or empty/non-string IDs are rejected). Safety cap: `MAX_SID_ITEMS=2,000,000` (separate from the `50,000` embedding cap, applied to both SID files and SID sidecars, since `audit`/`compare` are `O(n)`; note that SID files are loaded in memory).
- **No 0–100 health score for `audit`:** without embeddings there is no reconstruction MSE term, so a comparable 0–100 score would be misleading.
- **Opt-in collision-bucket inspection (`--show-collisions N` on `audit` only):** omitted by default (leaving default terminal, `--json`, `--report`, and `--svg` outputs unchanged). When supplied with an integer `N` in `[1, 1000]`, lists the `N` largest colliding base-code buckets (`size >= 2`) ordered deterministically by bucket size descending then code lexicographically ascending, with plain lexicographically sorted `item_ids` capped at `100` per bucket plus explicit `total_colliding_buckets`, `shown_buckets`, `omitted_buckets`, and per-bucket `omitted_item_ids` counts (never silent truncation) across terminal, additive `--json` (`collision_inspection`), and `--report` Markdown outputs (`--svg` remains unchanged; quality gates work alongside it with unchanged exit `3`). On `examples/sids_before.jsonl --codebook-size 4 --show-collisions 5`, this reports `2` of `2` colliding buckets (`0` omitted): `[0, 1, 0]` (`size=3`: `item-04, item-05, item-06`) and `[0, 0, 1]` (`size=2`: `item-01, item-02`); `--show-collisions 1` shows `1` of `2` (`1` omitted). Exact listing from the input SID file only—no semantic similarity or downstream quality claim. **Privacy note:** item IDs come directly from your local input file and are emitted in reports only when `--show-collisions` is explicitly passed.
- **Exact prefix lookup (`sid-doctor lookup <sid-file> (--prefix C0,C1,... | --item ITEM_ID [--prefix-len K]) [--ids PATH] [--limit N] [--json]`):** queries all catalog items matching an exact prefix or sharing an item's prefix (default `prefix_len = levels - 1` when `levels >= 2`, else `1`; `--prefix-len` is only valid with `--item`). Reuses `load_sids` (including `--ids` sidecars for positional inputs) and validates `--prefix` format, `--prefix-len`, and `--limit` (`1..10,000`, default `100`) before file IO with clean exit `1` on invalid values. Reports exact matching count, catalog share, unique full codes under the prefix, shown/omitted counts, and matched items sorted lexicographically by `item_id` with full codes (terminal and `--json` only). On `examples/sids_before.jsonl`, `--prefix 0,0` and `--item item-01` (`code=[0, 0, 1]`, default `prefix_len=2`) both match `3/12` items (`25.00%` of catalog, `2` unique full codes: `item-01 [0, 0, 1]`, `item-02 [0, 0, 1]`, `item-03 [0, 0, 2]`), while `--prefix 0,1` matches `3/12` items (`25.00%`, `1` unique full code `[0, 1, 0]`: `item-04`, `item-05`, `item-06`). **Honesty caveat:** prefix sharing reflects discrete code structure only (no semantic similarity or downstream retrieval quality claim); for Product Quantization (PQ) codes, prefixes come from independent subspaces rather than coarse-to-fine hierarchies, and lookup cannot determine which tokenizer produced the SID file.
- **No-install browser-local auditor:** for quick paste-in checks without installing Python (up to `50,000` rows, `32` levels, tokens `0..999,999`), use Section 14 of the [Interactive Guide (GitHub Pages)](https://deep1blue.github.io/sid-doctor/#sec-audit) (offline: `docs/index.html` + `docs/sid-audit.js`), including a copy/downloadable Markdown report card. Everything runs locally in the browser; nothing is uploaded. Use `sid-doctor audit <file>` for files on disk and larger catalogs.
- **Why `compare` matters (E1–E3 context):** in this repo's E1–E3 experiments, aggregate metrics stayed tight across seeds (`uniqueness` range `0.0190` on CLINC150 `val`, `0.0182` on BANKING77 `test`) while item assignments churned (`prefix_1` ARI `0.1911` and `0.1565`; `full_base` ARI `0.0990` and `0.0865`). `compare` measures partition agreement (ARI) and co-membership pair retention directly—not just exact code-string equality, which drops to `0%` under harmless codebook relabeling.

Below is actual output captured from running `audit` and `compare` on the tiny 12-item synthetic illustration files (`examples/sids_before.jsonl` and `examples/sids_after.jsonl`):

```text
====================================================================
  sid-doctor  |  Semantic ID Audit (Exact, No Sampling)
====================================================================
Source: jsonl:sids_before.jsonl | Items: 12 | Levels: 3 | Runtime: 0.7 ms
Codebook sizes: [4,4,4] [user-specified]
Note: No 0-100 health score (no embeddings / reconstruction MSE).

Exact Collision & Suffix Metrics
--------------------------------------------------------------------
  Unique base codes           : 9 / 12
  Collision rate (pre-suffix) :  25.00%  (3/12 dupes)
  Items in colliding buckets  :  41.67%  (5/12 in buckets >= 2)
  Max bucket size             : 3
  Items needing suffix        : 5  (min suffix alphabet: 3)
  Bucket-size histogram       : size 1: 7, size 2: 1, size 3: 1

Exact ID-Space Coverage & Decoding Invalid Rate
--------------------------------------------------------------------
  ID-space size               : 64
  Catalog coverage            : 14.0625%  (9 / 64)
  Unconstrained uniform inv.  : 85.9375%  (exact = 1 - coverage)
  Trie-constrained invalid    :   0.00%  (by construction, not sampled)

Per-Level Codebook Utilization & Token Entropy
--------------------------------------------------------------------
  Mean codebook utilization   :  83.33%  [#############---]
  Level 0: K=4     used=3     dead=1     util= 75.0% | H=1.50/2.00b ( 75.0%)
  Level 1: K=4     used=3     dead=1     util= 75.0% | H=1.55/2.00b ( 77.7%)
  Level 2: K=4     used=4     dead=0     util=100.0% | H=1.96/2.00b ( 98.0%)

Per-Prefix Bucket Imbalance (median over observed prefix buckets)
--------------------------------------------------------------------
  Prefix length 1: unique=3      max=6     median=3      max/median=2.00x
  Prefix length 2: unique=7      max=3     median=1      max/median=3.00x
  Prefix length 3: unique=9      max=3     median=1      max/median=3.00x
```

```text
====================================================================
  sid-doctor  |  Semantic ID Comparison
====================================================================
Common items: 11 | Only in before: 1 | Only in after: 1 | Runtime: 0.8 ms

Full-File Summaries
--------------------------------------------------------------------
  Before (jsonl:sids_before.jsonl): n=12, levels=3, unique=9, collision=25.00%
  After  (jsonl:sids_after.jsonl): n=12, levels=3, unique=10, collision=16.67%

Partition Agreement (Adjusted Rand Index on common items)
--------------------------------------------------------------------
  Prefix length 1 ARI         : +1.0000
  Prefix length 2 ARI         : +1.0000
  Prefix length 3 ARI         : +0.6497
  Full-code ARI (L=3)         : +0.6497
  Interpretation              : ARI 1.0 = identical item partition; ~0.0 = chance-level agreement (negative = less agreement than chance).

Exact Code Label Match (on common items)
--------------------------------------------------------------------
  Exact full-code match       :   0.00%  (0/11)
  Exact prefix-1 match        :   0.00%  (0/11)
  Caveat: Code labels are arbitrary: a relabeled identical partition has 0.0% exact match and ARI 1.0. Use ARI (not exact match) to measure partition stability.

Co-Membership Pair Retention (O(n) from contingency counts)
--------------------------------------------------------------------
  Prefix-1    : before=19, after=19, both=19 | P=1.0000, R=1.0000, F1=1.0000
  Full-code   : before=4, after=2, both=2 | P=1.0000, R=0.5000, F1=0.6667
====================================================================
```

### Deterministic Collision-Suffix Repair (`repair`)

In E4 and E5 above, pre-suffix uniqueness on dense neural embeddings stayed below `0.45` even at larger codebook capacity. When you have existing semantic IDs with collisions and need guaranteed-unique codes, `sid-doctor repair` appends exactly one deterministic 0-based within-bucket suffix token to every item (consistent length `L -> L+1`, following the collision-disambiguation suffix pattern in TIGER, Rajput et al., 2023, [arXiv:2305.05065](https://arxiv.org/abs/2305.05065)), ordered lexicographically by item ID so output rows and suffixes are invariant to input row order:

```bash
# Repair collisions into a new JSONL file (.jsonl or .ndjson) and inspect the exact cost report:
PYTHONPATH=src python3 -m sid_doctor repair examples/sids_before.jsonl --out /tmp/sids_repaired.jsonl
PYTHONPATH=src python3 -m sid_doctor repair examples/sids_before.jsonl --out /tmp/sids_repaired.jsonl --force --json --report /tmp/repair.md

# Verify zero collisions on the repaired file:
PYTHONPATH=src python3 -m sid_doctor audit /tmp/sids_repaired.jsonl --codebook-sizes 4,4,4,3
```

- **Safety & format:** reuses `sidfiles.py` parsing and caps, validates that `--out` ends with `.jsonl` or `.ndjson` before reading input, refuses to overwrite the input file (even with `--force`), refuses to overwrite an existing `--out` unless `--force` is passed, and verifies post-repair uniqueness `== 1.0` before writing. Supports `--json` and `--report PATH`.
- **Exact cost report:** reports items, levels before/after, unique base codes, pre-repair collision rate `(n - unique) / n`, colliding buckets, max bucket size, suffix vocabulary size (`= max bucket size`), items needing a nonzero suffix, fraction of items in colliding buckets, extra tokens total (`1` per item), and post-repair uniqueness (`1.0`).
- **Honesty caveats:** within-bucket item-ID ordering (`0, 1, ...`) is deterministic and invariant to input row order, but **semantically arbitrary**. Suffix repair guarantees **unique IDs only** (`post_repair_uniqueness = 1.0`)—it does not fix semantic crowding, the appended suffix token is hard to predict from a query, and no downstream retrieval quality (Recall@K / NDCG@K / MRR) is claimed.

Actual output captured on the tiny 12-item **synthetic** illustration file (`examples/sids_before.jsonl`):

```text
====================================================================
  sid-doctor  |  Deterministic Collision-Suffix Repair
====================================================================
Source: jsonl:sids_before.jsonl | Items: 12 | Levels: 3 -> 4 | Runtime: 0.8 ms
Output: /tmp/sids_repaired.jsonl

Exact Repair Cost Summary
--------------------------------------------------------------------
  Unique base codes           : 9 / 12
  Pre-repair collision rate   :  25.00%  (3/12 dupes)
  Colliding buckets (size>=2) : 2
  Max bucket size             : 3
  Suffix vocabulary size      : 3  (tokens 0..2)
  Items needing nonzero suffix: 3 / 12
  Items in colliding buckets  :  41.67%  (5/12 in buckets >= 2)
  Extra tokens total          : 12  (1 per item; L=3 -> 4)
  Post-repair uniqueness      : 100.00%  (12/12, verified)

Ordering & Honesty Caveat
--------------------------------------------------------------------
  * Within each base-code bucket, suffix tokens (0, 1, 2, ...) are assigned by sorting item IDs lexicographically. This ordering is deterministic and invariant to input row order, but semantically arbitrary.
  * Suffix repair guarantees unique IDs only (post-repair uniqueness = 1.0). It does not fix semantic crowding, the appended suffix token is semantically arbitrary and hard to predict from a query, and no downstream retrieval quality (Recall/NDCG/MRR) is claimed.
====================================================================
```

Running `sid-doctor audit /tmp/sids_repaired.jsonl --codebook-sizes 4,4,4,3` confirms `12 / 12` unique codes (`0.00%` collision rate, max bucket `1`).

### Portable Constrained-Decoding Trie Export (`trie`)

Export a versioned, deterministic JSON prefix trie (`sid-doctor.trie`, v1) of unique semantic IDs so decoders in Python or other languages can query valid next tokens at every step:

```bash
PYTHONPATH=src python3 -m sid_doctor trie examples/sids_before.jsonl --out /tmp/sids_trie.json
PYTHONPATH=src python3 -m sid_doctor trie examples/sids_before.jsonl --out /tmp/sids_trie.json --force --json
```

On `examples/sids_before.jsonl` (`12` items, `3` levels), this writes `9` unique codes (`3` collisions collapsed) across `20` trie nodes (including root). Refuses non-`.json` outputs, refuses overwriting input or existing files without `--force`, and prints a concise summary (`--json` emits the summary, not the full trie).

- **Honesty caveats:** the exported trie stores **unique codes only**—colliding items collapse to a single code (run `sid-doctor repair` first if unique per-item IDs are needed). Constrained decoding guarantees `0%` invalid IDs **only** if the decoder actually restricts every step to valid next tokens from the trie. No downstream retrieval quality (Recall/NDCG/MRR) is claimed; tries are built and loaded in memory.

### What Codebook Size Do I Need? (Uniform-Random Reference)

Before fitting a tokenizer, estimate the codebook size `K` needed to meet a target collision rate under a **uniform-random occupancy reference baseline**:

```bash
PYTHONPATH=src python3 -m sid_doctor plan --items 100000 --levels 3 --target-collision-rate 0.05
```

Actual output highlights (`N = 100,000`, `L = 3`, target `<= 5.00%`):
- **Reference `K` (uniform baseline):** `K = 99` (`99^3 = 970,299` codes; `19.89` address bits vs. `16.61` bits `log2(N)`, `+3.28` bits headroom)
- **Expected colliding items:** `4,980.4 / 100,000` (`4.98%` rate; `95,019.6` occupied codes; `P(given item shares code) = 9.79%`)
- **Unconstrained invalid-ID rate:** `90.21%` (use prefix-trie decoding)
- Pass `--codebook-size K` to evaluate a specific `K`, or `--json` for machine-readable output.

> **Honesty caveat:** This is a **uniform-random occupancy reference baseline**, *not* a bound or a prediction for RK-Means or RQ-VAE. Real collisions can be **lower** (balanced/constrained tokenizers when capacity permits) or **higher** (clustered unconstrained embeddings—for example, on this repo's CLINC150 `val` run at `N=3,000, L=3, K=24`, actual RK-Means pre-suffix collisions are `17.53%` vs. `10.10%` uniform reference). Always run `sid-doctor check --input <embeddings>` on real vectors.

### Real Output (Synthetic, CPU-Only)

Below is actual output captured from running `PYTHONPATH=src python3 -m sid_doctor demo` on CPU with the default synthetic clustered dataset (`300` items, `16` dims, `8` skewed clusters, `3` RK-Means levels, codebook size `12`, seed `42`):

```text
====================================================================
  sid-doctor  |  Semantic ID Health Check
====================================================================
Source: synthetic | Items: 300 | Levels: 3 | Codebook: 12 | Runtime: 175.8 ms

Health Score:  81.7/100 (Grade B)  [####################----]

Core Metrics
--------------------------------------------------------------------
  Collision rate (pre-suffix) :  10.67%  (32/300 dupes, max bucket 3)
  Unique full IDs (w/ suffix) : 300/300 (100.0% unique)
  Mean codebook utilization   : 100.00%  [################]
  Prefix imbalance (L0 max/md):   2.04x
  Prefix entropy (L0)         :   3.36 / 3.58 bits (93.8%)
  Catalog coverage of ID space:  15.51%  (268/1728)

Per-Level Codebook Utilization & Reconstruction MSE
--------------------------------------------------------------------
  Level 0: util [##############] 100.0% (dead  0/12) | MSE 2.9881 [#---------]
  Level 1: util [##############] 100.0% (dead  0/12) | MSE 2.2205 [#---------]
  Level 2: util [##############] 100.0% (dead  0/12) | MSE 1.6016 [#---------]

Decoding Invalid-ID Rate (500 samples, temp=0.7)
--------------------------------------------------------------------
  Unconstrained (uniform)     :  84.60% invalid  [##############--]
  Unconstrained (temperature) :  69.20% invalid  [###########-----]
  Trie-constrained            :   0.00% invalid  [----------------]

Findings
--------------------------------------------------------------------
  * High pre-suffix collision rate: 10.7% (32/300 duplicate base IDs; max bucket size 3).
  * Level-0 prefixes are imbalanced (max/median = 2.04x; entropy 3.36/3.58 bits).
  * Reconstruction MSE dropped 93.7% across 3 levels (25.3763 -> 1.6016).
  * Unconstrained decoding yields 84.6% invalid IDs (uniform) and 69.2% invalid IDs (temp=0.7); trie-constrained decoding yields 0.0% invalid IDs (catalog covers 15.51% of ID space).
====================================================================
```

## Usage

### Diagnose your own embeddings (JSON, JSONL/NDJSON, CSV, TSV, or NumPy `.npy`/`.npz`)

```bash
sid-doctor check --input embeddings.npy --ids item_ids.txt --levels 3 --codebook-size 16 --export-sids sids.jsonl
sid-doctor check --input embeddings.npz --levels 3 --codebook-size 16
sid-doctor check --input embeddings.json --levels 3 --codebook-size 16
sid-doctor check --input embeddings.jsonl --levels 3 --codebook-size 16
sid-doctor check --input embeddings.csv --levels 4 --codebook-size 32 --report report.md
sid-doctor check --input embeddings.tsv --levels 4 --codebook-size 32
sid-doctor check --input embeddings.json --json
```

Supported input formats:
- **NumPy `.npy`** (stdlib-only parser, no `numpy` required, never uses `pickle`/`eval`/`exec`; detected by `.npy` extension or `\x93NUMPY` magic bytes):
  - 2-D C-contiguous (`fortran_order=False`) numeric arrays (`float16`/`32`/`64` and signed/unsigned 8/16/32/64-bit integers, little- or big-endian, `.npy` v1.0/v2.0/v3.0).
  - Rows are assigned sequential IDs `item_00000`, `item_00001`, ... unless `--ids PATH` is provided; object/pickle, Fortran-order, complex, structured, non-2-D, non-finite, truncated/trailing-data, and over-cap arrays (`MAX_ITEMS=50,000`, `MAX_DIM=512`) are rejected.
- **NumPy `.npz`** (stdlib `zipfile` + `.npy` parser, read strictly in memory without extracting to disk, never uses `pickle`/`eval`/`exec`; dispatched by `.npz` extension):
  - Primary member `embeddings.npy` (or accepted when the archive contains exactly one `.npy` member other than `ids.npy`), plus optional `ids.npy` (1-D fixed-width Unicode `U` or UTF-8 bytes `S` array of unique non-empty item IDs matching row count; sets explicit IDs so `--ids` conflicts are rejected).
  - Allows only flat `.npy` members with `STORED` or `DEFLATED` compression; rejects unsafe paths (absolute, `..`, backslashes, nested/directory entries), duplicates, non-`.npy` members, encryption, unsupported compression, object/pickle dtypes, and caps (`MAX_NPZ_MEMBERS=16`, `MAX_NPZ_MEMBER_BYTES=256 MiB`, `MAX_NPZ_TOTAL_BYTES=512 MiB` with bounded reads, plus `MAX_ITEMS=50,000` and `MAX_DIM=512`).
- **External item IDs (`--ids PATH` on `check`)** for positional inputs (`.npy`, `.npz` without `ids.npy`, matrix JSON, positional JSONL/NDJSON, numeric-only CSV/TSV):
  - UTF-8 plain text (one ID per line; strips only `\r`/`\n` line endings, preserving leading/trailing spaces or tabs on non-empty IDs) or `.json` (JSON list of strings).
  - Enforces `MAX_ITEMS=50,000` and rejects empty/whitespace-only IDs, duplicates, non-string JSON entries, count mismatches, and inputs that already carry explicit IDs (rejecting conflicts avoids silent row-order misalignment, especially for JSON object maps).
- **JSON**:
  - List of objects: `[{"id": "doc-1", "embedding": [0.1, 0.2, ...]}, ...]` (`vector` or `values` keys also accepted)
  - Object map: `{"doc-1": [0.1, 0.2, ...], ...}`
  - Matrix: `[[0.1, 0.2, ...], [0.3, 0.4, ...]]`
- **JSONL / NDJSON** (`.jsonl`, `.ndjson`):
  - One JSON record per non-blank line: either a bare numeric vector (`[0.1, 0.2, ...]`, positional) or a JSON object (`{"id": "doc-1", "embedding": [0.1, 0.2, ...]}`; `vector`/`values` keys accepted; optional `id` must be consistently present or absent across all records).
- **CSV / TSV** (`.csv`, `.tsv`):
  - Comma- or tab-delimited, with or without header row; optional string ID column in column 0, followed by numeric embedding columns.
- **Gzipped text embeddings** (`.json.gz`, `.jsonl.gz`, `.ndjson.gz`, `.csv.gz`, `.tsv.gz`):
  - Gzip-compressed UTF-8 forms of `.json`, `.jsonl`/`.ndjson`, `.csv`, and `.tsv`, decompressed in memory via stdlib `gzip` with bounded chunked reads capped at `MAX_GZIP_DECOMPRESSED_BYTES=256 MiB`, reusing the exact same parsers, validation, explicit-ID / `--ids` sidecar rules, and `MAX_ITEMS=50,000` / `MAX_DIM=512` caps.
  - Source labels reflect compression (`json.gz:<name>`, `jsonl.gz:<name>`, `csv.gz:<name>`, `tsv.gz:<name>`). Corrupt, truncated, 0-byte, non-UTF-8, or oversized gzip files and unsupported `.gz` double extensions (such as `.npy.gz`, `.npz.gz`, or `.txt.gz`) are rejected with `ValueError`.

### Export semantic IDs for `audit` and `compare` (`--export-sids`)

Pass `--export-sids PATH` (`.jsonl` or `.ndjson`) to `check`, `demo`, `clinc150`, or `banking77` to write JSONL (`{"id": "...", "sid": [c0, c1, ...]}`) containing **base semantic IDs (pre-suffix, length `L`, excluding the disambiguation suffix)** so `sid-doctor audit` can inspect pre-suffix collisions directly and `sid-doctor compare` can compare assignments across seeds or runs (pair with `--ids PATH` on `check` so positional inputs like `.npy` carry real item IDs):

```bash
sid-doctor check --input embeddings.npy --ids item_ids.txt --levels 3 --codebook-size 16 --seed 42 --export-sids sids_42.jsonl
sid-doctor check --input embeddings.npy --ids item_ids.txt --levels 3 --codebook-size 16 --seed 43 --export-sids sids_43.jsonl
sid-doctor audit sids_42.jsonl --codebook-size 16
sid-doctor compare sids_42.jsonl sids_43.jsonl
```

### Export codebooks & encode new items (`--export-codebooks`, `encode`)

Pass `--export-codebooks PATH` (`.json` only; refuses to overwrite an existing file unless `--force` is passed) to `demo`, `check`, `clinc150`, or `banking77` to save fitted RK-Means or PQ codebooks as a versioned JSON artifact (`format: "sid-doctor.codebooks"`, `version: 1`), then assign base semantic IDs to new item embeddings in the same space without refitting:

```bash
sid-doctor demo --seed 42 --export-codebooks codebooks.json --export-sids train_sids.jsonl
sid-doctor encode new_items.jsonl --codebooks codebooks.json --out new_sids.jsonl
sid-doctor audit new_sids.jsonl --codebook-size 12
```

- **Formats & IDs:** `encode` accepts the same embedding formats and `--ids PATH` rules as `check` (`.npy`, `.npz`, `.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, plus `.json.gz`, `.jsonl.gz`/`.ndjson.gz`, `.csv.gz`, `.tsv.gz`), and writes `.jsonl`/`.ndjson` base SIDs in the same schema as `--export-sids` (refusing to overwrite inputs or existing `--out` files unless `--force` is passed; `--json` emits a machine-readable summary).
- **Encoding rules:** RK-Means assigns sequential residual nearest centroids; PQ assigns independent subspace nearest centroids (`subspace_slices(dim, levels)`). Ties break deterministically to the lowest centroid index. Dimension mismatches are rejected. For converged default (unbalanced) RK-Means and PQ fits, encoding the training embeddings reproduces the fitted base codes.
- **Honesty caveats:**
  - **Base codes only (no collision suffix):** Suffixes depend on the full catalog; merge newly encoded SIDs with your existing catalog and run `sid-doctor audit` / `sid-doctor repair` after merging.
  - **Batch-only collisions:** Collision counts printed by `encode` measure collisions *within the newly encoded batch only*—new items may also collide with existing catalog items.
  - **Embedding compatibility:** New embeddings must come from the exact same embedding model and preprocessing pipeline used to fit the codebooks; `sid-doctor` verifies vector dimension only and cannot verify model/preprocessing identity.
  - **Balanced RK-Means caveat:** For `--balanced` codebooks (`balanced: true`), nearest-centroid encoding does not enforce training-time `ceil(n/k)` capacity constraints and may differ from capacity-constrained training assignments.
  - **Non-converged fits caveat:** For unbalanced RK-Means and PQ fits that stop at `max_iter` before Lloyd assignments stabilize, centroids are updated after the final training assignments, so nearest-centroid encoding of training embeddings with the exported final codebooks may differ from the fitted training base codes.
  - **Scope:** In-memory processing only; no downstream retrieval quality (Recall@K, NDCG@K, or MRR) is claimed.

### Opt-in balanced RK-Means assignment (`--balanced`)

By default, `RKMeansTokenizer` uses standard unconstrained Lloyd assignment (`balanced=False`). Pass `--balanced` to `demo`, `check`, `clinc150`, or `banking77` (or `RKMeansTokenizer(..., balanced=True)` in Python) to cap each cluster at `ceil(n / k)` items at every RK-Means level:

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --balanced
PYTHONPATH=src python3 -m sid_doctor check --input embeddings.npy --levels 3 --codebook-size 16 --balanced
```

- **Algorithm & complexity:** Pure-Python **greedy** heuristic (not optimal transport / not Sinkhorn). Each Lloyd iteration scores all `n * k` `(item, centroid)` pairs by squared Euclidean distance, sorts by `(sq_dist, item_index, centroid_index)` ascending for deterministic tie-breaking, and greedily assigns each unassigned item to the closest centroid with count `< ceil(n / k)`. Total capacity `k * ceil(n / k) >= n` guarantees every item is assigned. Per-iteration complexity is `O(n * k * (d + log(n * k)))` time and `O(n * k)` extra memory (vs. `O(n * k * d)` time for the default path, which is unchanged).
- **Honest caveats:** Per-level capacity caps bound **per-level** cluster size only. Balanced assignment does **not** guarantee unique full semantic IDs (tokens across levels can still combine into collisions), does **not** guarantee better reconstruction (expect an MSE trade-off), and makes **no** downstream Recall/MRR/NDCG/quality claim.
- **Measured synthetic CPU comparison** (`PYTHONPATH=src python3 -m sid_doctor demo --seed 42` vs. `demo --seed 42 --balanced`; synthetic Gaussians, `300` items, `16` dims, `8` clusters, `skew=0.9`, `L=3`, `K=12`, `max_iter=20`, `seed=42`, `500` samples, `temp=0.7`): `--balanced` lowered L0 prefix imbalance from `2.04x` (`3.36/3.58` bits) to `1.00x` (`3.58/3.58` bits, cap `25` per cluster), while pre-suffix collisions rose from `10.67%` (`32/300`, max bucket `3`) to `21.67%` (`65/300`, max bucket `9`), final MSE rose from `1.6016` to `3.1508`, and Health Score moved from `81.7` to `75.7`.

### Opt-in Product Quantization tokenizer (`--tokenizer pq`)

`demo`, `check`, `clinc150`, and `banking77` default to `--tokenizer rkmeans` (Residual K-Means) and accept `--tokenizer pq` to run `ProductQuantizationTokenizer`:

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --tokenizer pq
PYTHONPATH=src python3 -m sid_doctor check --input embeddings.npy --levels 3 --codebook-size 16 --tokenizer pq
```

- **Semantics & caveats:** PQ partitions embedding dimensions into `L` independent contiguous subspaces (`subspace_slices(dim, levels)`) and runs Lloyd's k-means independently on each subspace. PQ codes are **not** coarse-to-fine residual prefixes, so level-0 imbalance/entropy and per-level MSE reflect subspace-0 / cumulative subspace quantization rather than a coarse-to-fine hierarchy. `--balanced` is RK-Means only (`--balanced` + `--tokenizer pq` is rejected before loading data). Diagnostics only—no claim that either tokenizer is better downstream.
- **Measured synthetic CPU comparison** (`demo --seed 42` [`rkmeans`] vs. `demo --seed 42 --tokenizer pq` [`pq`]; synthetic Gaussians, `300` items, `16` dims, `8` clusters, `skew=0.9`, `L=3`, `K=12`, `seed=42`, `500` samples, `temp=0.7`): `pq` had `81.33%` pre-suffix collisions (`244/300`, max bucket `23`) vs. `10.67%` (`32/300`, max bucket `3`) for `rkmeans`; L0 imbalance `1.67x` (`3.49/3.58` bits) vs. `2.04x` (`3.36/3.58` bits); final MSE `2.7684` (`89.1%` drop) vs. `1.6016` (`93.7%` drop); trie-constrained invalid rate `0.00%` for both; heuristic Health Score `57.6` vs. `81.7`.

### Diff two diagnostic JSON reports (`diff`)

Compare two saved `--json` `DiagnosticReport` files from `demo`, `check`, `clinc150`, or `banking77` (distinct from `compare`, which compares pre-computed SID files):

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --json > /tmp/before.json
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --balanced --json > /tmp/after.json
PYTHONPATH=src python3 -m sid_doctor diff /tmp/before.json /tmp/after.json
PYTHONPATH=src python3 -m sid_doctor diff /tmp/before.json /tmp/after.json --report diff.md --json
```

- **What it reports:** strictly validates both JSON files and computes exact `after - before` deltas for scalar metrics, per-level lists (marked non-comparable if `levels` differ), and heuristic `score_breakdown` penalties, with ASCII, `--json`, and `--report PATH` (Markdown, `-` for stdout) outputs.
- **Config-change warnings & caveats:** warns when `source`, `tokenizer`, `n_items`, `levels`, `codebook_size`, `balanced`, `decoding_samples`, or `decoding_temperature` differ across runs, and notes that sampled invalid-ID rates depend on `decoding_samples`, `decoding_temperature`, and RNG seed.
- **Honesty:** reports numeric deltas only—no better/worse verdict, `health_score` is the existing `sid-doctor` heuristic summary only, and no downstream retrieval quality (Recall/NDCG/MRR) is claimed.

### Collision-corrected evaluation (`evaluate`)

Clean-room implementation of **Collision-Corrected Evaluation (CCE)** from Zhang et al., *"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"* (`arXiv:2605.25330v2`, CIKM 2026), for single-target retrieval predictions:

```bash
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --k 5,10
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --k 5,10 --json --report eval.md
```

- **Inputs:** `--sids` accepts any catalog format supported by `audit` (`.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, `.json.gz`, `.jsonl.gz`/`.ndjson.gz`, `.csv.gz`, `.tsv.gz`, `.npy`, `.npz`; `MAX_SID_ITEMS=2,000,000`, `MAX_GZIP_DECOMPRESSED_BYTES=256 MiB`). For positional `--sids` catalogs (`.npy`, `.npz` without `ids.npy`, or JSON/JSON-gzip list-of-codes), pass `--ids PATH` (UTF-8 one ID per line or `.json` list of strings; row order must match `--sids` rows) so `target` item IDs can use real IDs instead of `"0"`, `"1"`, .... `--predictions` accepts `.jsonl`, `.ndjson`, `.jsonl.gz`, or `.ndjson.gz` (gzipped files are decompressed in memory via stdlib `gzip` with bounded chunked reads capped at `MAX_GZIP_DECOMPRESSED_BYTES=256 MiB`; `predictions_source` uses `jsonl.gz:` / `ndjson.gz:`; other `.gz` extensions such as `.json.gz` or `.txt.gz` are rejected) with one JSON object per non-blank line: `{"query_id": "...", "target": "<item id>", "predictions": [[int, ...], ...]}` (unique non-empty `query_id`, `target` present in catalog, empty `predictions` list allowed, each predicted SID matching catalog length with non-negative non-boolean ints; caps `MAX_EVAL_QUERIES=500,000`, `MAX_PREDICTIONS_PER_QUERY=1,000`).
- **Semantics:** for each cutoff `K` (default `5,10`), only the first `K` predictions are evaluated—duplicates are not replaced by rank `K+1`. SID-level rank `r` is the 1-based position of the target SID's first occurrence in that first-`K` list; item expansion offset `p = 1 + sum(group_size)` sums catalog collision-group sizes of distinct preceding predictions. Invalid SIDs (absent from the catalog) occupy a SID rank but contribute `0` expanded items. Invalid and duplicate rates use total prediction slots evaluated across all queries within the first `K` as denominator. Inflation ratios (`SID Hit@K / ItemHit@K`, `SID NDCG@K / ItemNDCG@K`) are descriptive and reported as `null`/`n/a` when the item-level denominator is `0`.
- **Tiny synthetic example run** (`examples/sids_before.jsonl` [12 items, 9 unique SIDs] + `examples/predictions_cce.jsonl` [5 synthetic queries, 2 with colliding targets `g>1`]): at `K=5`, `SID Hit@5 = 0.8000` vs. `ItemHit@5 = 0.5333` (`1.500x`), `SID NDCG@5 = 0.5861` vs. `ItemNDCG@5 = 0.4176` (`1.404x`), `1/25 (4.00%)` invalid SIDs, `1/25 (4.00%)` duplicates removed; at `K=10`, `SID Hit@10 = 1.0000` vs. `ItemHit@10 = 1.0000` (`1.000x`), `SID NDCG@10 = 0.6574` vs. `ItemNDCG@10 = 0.5838` (`1.126x`), `1/26 (3.85%)` invalid SIDs, `1/26 (3.85%)` duplicates removed.
- **Honest framing:** CCE is Zhang et al.'s method (clean-room implementation, single-target only). Fractional item credit assumes the target item is uniformly likely within its unordered collision group. Metrics describe only the supplied catalog and prediction files; no claim is made about any model, dataset, or downstream quality beyond those inputs.

### Opt-in CI quality gates

Optional threshold flags let CI pipelines fail on metric regressions while still emitting the full requested report/JSON/SVG/SID artifact:

- **`audit`:** `--max-collision-rate FLOAT` (`[0, 1]`), `--min-codebook-utilization FLOAT` (`[0, 1]`, mean utilization), `--max-uniform-invalid-rate FLOAT` (`[0, 1]`, exact `1 - coverage`).
- **`compare`:** `--min-prefix1-ari FLOAT` (`[-1, 1]`, prefix-1 ARI on common items), `--min-full-code-ari FLOAT` (`[-1, 1]`, full-code ARI on common items).
- **`evaluate`:** `--min-item-hit FLOAT` (`[0, 1]`, collision-corrected `item_hit`), `--min-item-ndcg FLOAT` (`[0, 1]`, collision-corrected `item_ndcg`), `--max-invalid-prediction-rate FLOAT` (`[0, 1]`), plus optional `--gate-k INT` (must be one of the requested `--k` cutoffs; defaults to the largest requested `--k`, and requires at least one threshold flag). Inflation ratios are not gated.
- **`demo`, `check`, `clinc150`, `banking77`:** `--max-collision-rate FLOAT` (`[0, 1]`), `--min-health-score FLOAT` (`[0, 100]`), `--min-codebook-utilization FLOAT` (`[0, 1]`, mean utilization).
- **Semantics & exit codes:** all flags default to `None` (behavior and output unchanged). Thresholds (and `--gate-k` membership) are validated as finite numbers in range before heavy work/IO. Boundaries are **inclusive-pass** (a max gate fails only when `actual > threshold`; a min gate only when `actual < threshold`), and every supplied gate is evaluated so all failures are reported. Exit codes: `0` pass (or no gates), `1` runtime/IO/validation error, `2` CLI usage error (`argparse`), **`3` quality gate failure**.
- **Output:** reports (`--report`, `--svg`, `--export-sids`, terminal, `--json`) are still written/printed on failure. `--json` stays valid single-object JSON with an additive `"gates"` object only when gates are supplied (for `evaluate`, metric names include the cutoff, e.g. `item_hit@10`, `item_ndcg@5`, `invalid_prediction_rate@5`); terminal mode appends PASS/FAIL lines (`--report -` writes gate lines to stderr), and `evaluate --report` includes a `## Quality Gates` Markdown section when gates are supplied.

Real example runs (each exits `3` with the full report printed above):

```bash
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl \
  --codebook-size 4 \
  --max-collision-rate 0.10 \
  --min-codebook-utilization 0.70 \
  --max-uniform-invalid-rate 0.90
```

```text
Quality Gates (FAIL: 1/3 failed)
--------------------------------------------------------------------
  FAIL  --max-collision-rate        actual=0.25 (25.00%)  threshold <= 0.1 (10.00%)
  PASS  --min-codebook-utilization  actual=0.833333 (83.33%)  threshold >= 0.7 (70.00%)
  PASS  --max-uniform-invalid-rate  actual=0.859375 (85.94%)  threshold <= 0.9 (90.00%)
```

```bash
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl \
  --min-prefix1-ari 0.80 \
  --min-full-code-ari 0.80
```

```text
Quality Gates (FAIL: 1/2 failed)
--------------------------------------------------------------------
  PASS  --min-prefix1-ari           actual=1  threshold >= 0.8
  FAIL  --min-full-code-ari         actual=0.649682  threshold >= 0.8
```

```bash
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --gate-k 5 --min-item-hit 0.80 --min-item-ndcg 0.50 --max-invalid-prediction-rate 0.02
```

```text
Quality Gates (FAIL: 3/3 failed)
--------------------------------------------------------------------
  FAIL  --min-item-hit              actual=0.533333 (53.33%)  threshold >= 0.8 (80.00%)  [item_hit@5]
  FAIL  --min-item-ndcg             actual=0.417595 (41.76%)  threshold >= 0.5 (50.00%)  [item_ndcg@5]
  FAIL  --max-invalid-prediction-rate  actual=0.04 (4.00%)  threshold <= 0.02 (2.00%)  [invalid_prediction_rate@5]
```

- **Honesty:** thresholds are user-chosen policy; `health_score` is a heuristic summary (not a universal quality metric); ARI is label-permutation invariant and computed on common items only (`~0` is chance-level agreement, negative is worse than chance); `evaluate` metrics describe only the supplied catalog and prediction files; stable assignments and passing gates guarantee nothing about downstream Recall or NDCG beyond the supplied inputs, and churn does not by itself prove a worse tokenizer.

### Custom synthetic benchmarks

```bash
sid-doctor check --items 500 --dim 32 --clusters 12 --skew 1.1 --levels 3 --codebook-size 16 --report card.md
```

### Shareable Markdown report card, SVG visual & JSON

- `--report PATH`: writes a Markdown report card computed strictly from the current run (`--report -` prints to stdout). See [`examples/report-card.md`](examples/report-card.md) for sample output generated by `sid-doctor demo --report examples/report-card.md`.
- `--svg PATH`: writes a self-contained, data-driven SVG visual computed strictly from `DiagnosticReport` (`demo`, `check`, `clinc150`, `banking77`) or `AuditReport` (`audit`, exact metrics with no 0–100 score or grade).
- `--json`: prints the full structured diagnostic report as JSON.

```bash
PYTHONPATH=src python3 -m sid_doctor demo --svg /tmp/sid_doctor_demo.svg
PYTHONPATH=src python3 -m sid_doctor check --input embeddings.json --levels 3 --codebook-size 16 --svg /tmp/sid_doctor_check.svg
```

### Python API

Using `sid-doctor` from a notebook or Python script? See [`PYTHON_API.md`](PYTHON_API.md) for the documented public API (`diagnose`, `audit_sids`, `compare_sids`, `repair_sids`, `plan_codebook`, `evaluate_predictions`, `evaluate_gates`, `constrained_beam_search` / `unconstrained_beam_search`, and file loaders), [`examples/python_api.py`](examples/python_api.py) for an end-to-end offline synthetic example, and [`examples/constrained_decoding.py`](examples/constrained_decoding.py) for trie-constrained vs. unconstrained beam search with a synthetic scorer.

## Health Score Formula (0–100)

The health score is a transparent, heuristic starting point—not an absolute truth. It starts at **100** and subtracts five bounded penalties:

| Component | Max Deduction | Formula |
| --- | --- | --- |
| Pre-suffix collisions | `-30` | `min(30, collision_rate * 60)` |
| Dead codebook entries | `-25` | `min(25, mean_dead_code_rate * 35)` |
| Level-0 prefix imbalance | `-20` | `min(20, max(0, prefix_imbalance - 1.5) * 4)` |
| Residual reconstruction MSE | `-15` | `min(15, final_relative_mse * 20)` |
| Unconstrained invalid-ID risk | `-10` | `min(10, unconstrained_uniform_invalid_rate * 10)` |

Grades: **A** (`>=85`), **B** (`>=70`), **C** (`>=55`), **D** (`>=40`), **F** (`<40`). See [`DESIGN.md`](DESIGN.md) for exact definitions of every metric.

## References

- **DSI**: Tay et al. (2022), *Transformer Memory as a Differentiable Search Index*, [arXiv:2202.06991](https://arxiv.org/abs/2202.06991)
- **TIGER**: Rajput et al. (2023), *Recommender Systems with Generative Retrieval*, [arXiv:2305.05065](https://arxiv.org/abs/2305.05065)
- **GRID**: *GRID practitioner's handbook*, [arXiv:2507.22224](https://arxiv.org/abs/2507.22224)
- **CCE**: Zhang et al. (2026), *Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation*, [arXiv:2605.25330v2](https://arxiv.org/abs/2605.25330v2), CIKM 2026

## Honest Limitations

- **Hashed TF-IDF, not neural embeddings (for `clinc150` and `banking77`)**: The built-in CLINC150 and BANKING77 demos use deterministic `blake2b` signed hashed TF-IDF over real utterances to stay stdlib-only and CPU-only. For neural representations, run the [Real Dense Neural Embeddings Try-It](#real-dense-neural-embeddings-try-it-clinc150-val--all-minilm-l6-v2) above or export your own embeddings to `.npy`, `.npz`, `.json`, `.jsonl`/`.ndjson`, `.csv`, or `.tsv` and run `sid-doctor check --input ...`.
- **Synthetic default (`demo`)**: `demo` (and `check` without `--input`) uses deterministic clustered Gaussian-like synthetic vectors, which compress much more cleanly than real sparse text or long-tail catalogs.
- **RK-Means, not RQ-VAE**: `sid-doctor` implements pure-Python Residual K-Means (RK-Means), not neural Residual Quantized VAEs (RQ-VAE) with learned encoders/commit losses.
- **Heuristic health score**: The 0–100 score and penalty weights are hand-tuned heuristics designed to surface common failure modes quickly, not a universal quality metric.
- **No downstream retrieval quality claim**: Good codebook hygiene (low collisions, balanced prefixes, 0% invalid constrained decoding) is necessary for sanity, not sufficient to guarantee strong Recall@K or NDCG@K on your downstream task.
- **Pure-Python CPU performance & memory**: Embedding commands (`check`, `demo`, `clinc150`, `banking77`) enforce safety caps (`MAX_ITEMS=50,000`, `MAX_DIM=512`) to prevent accidental OOM or multi-hour runs in pure Python. Post-optimization single-machine synthetic `RKMeansTokenizer` (`balanced=False`) fit timings (`L=3, K=24, max_iter=20, seed=42`, Python `3.12.3`, Linux `x86_64`, interleaved median of `3` repeats, single pair for `n=3,000, dim=384`; [`benchmarks/README.md`](benchmarks/README.md)): `n=1,000` takes `0.6450 s` (`dim=64`) / `2.5287 s` (`dim=384`), and `n=3,000` takes `3.0150 s` (`dim=64`) / `11.6306 s` (`dim=384`). These benchmark timings measure `RKMeansTokenizer.fit_transform` on synthetic Gaussian clusters, not end-to-end CLI runtime (which adds file I/O, diagnostics, and decoding sampling; data distribution and convergence can also change runtime—for example, `sid-doctor check` on `3,000` real `384`-dim `all-MiniLM-L6-v2` CLINC150 vectors measured `59.2 s` end to end on this machine). Execution remains single-threaded pure Python and timings vary across hardware, CPU load, and data distribution. Pre-computed SID commands (`audit`, `compare`, `repair`) are `O(n)` (`O(n log n)` for `repair` due to item-ID sorting) and use a separate cap (`MAX_SID_ITEMS=2,000,000`), though SID files are loaded in memory.

## Roadmap

Planned improvements, scoped to keeping `sid-doctor` lightweight and honest:

- **Optional NumPy acceleration:** keep the zero-dependency stdlib path as default while allowing an optional fast path for larger catalogs (>50k items).
- **CI test workflow:** add automated multi-version Python testing once the repo enables GitHub Actions.

## AI-Assistance Disclosure

This repository was built with AI assistance. Test results and measured runs are stated as run; see the experiments section for scope and limits.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
