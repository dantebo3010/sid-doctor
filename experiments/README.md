# Experiments: SID Diagnostic Stability vs. Assignment Churn

This directory contains reproducible, offline-capable empirical checks built on `sid-doctor`. We treat these as replication and resource-evidence checks rather than novelty claims.

## Related Work & Scope

Recent work largely settles whether intrinsic semantic-ID (SID) diagnostics predict downstream retrieval quality:

- **Allal et al.** (`arXiv:2610.08732`): code uniqueness flags representation collapse, but among non-collapsed spaces no intrinsic metric explains downstream MRR@10 (`R^2 <= 0.30`).
- **Chen et al.** (`arXiv:2609.24430`): codebook utilization is a useful diagnostic signal for degenerate codebooks, but insufficient on its own.
- **Zhang et al.** (`arXiv:2605.25330`): code collisions can inflate SID-level metrics relative to item-level performance.
- **GRID** (`arXiv:2507.22224`): practitioner's handbook covering generative-retrieval SID design and operational diagnostics.
- **Semantic IDs Are Interfaces: Stability-Constrained Evolution for Continual Generative Recommendation** (`arXiv:2612.01572`): already studies continual semantic-ID migration/churn and stability constraints, so churn/stability as a theme is not new; E1 is narrower tokenizer-seed replication/resource evidence.

We do **not** claim that "intrinsic diagnostics predict downstream quality" is a novel question, and we make **no** downstream retrieval or Recall@K/MRR@K claims here.

---

## Preregistered Experiment E1

### Research Question

Are aggregate SID diagnostics stable across tokenizer random seeds while per-item code assignments churn?

### Fixed Protocol

- **Dataset:** CLINC150 `val` split (`3,000` utterances, `150` intents; intent labels unused for tokenization), loaded offline from `.cache/clinc150/data_full.json`.
  - Source: [clinc/oos-eval](https://github.com/clinc/oos-eval/) · License: CC BY 3.0 · Observed size: `2,495,390` bytes · SHA-256: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
- **Embeddings:** Existing `sid-doctor` deterministic `blake2b` signed hashed TF-IDF (`dim=64`, word unigrams + bigrams, corpus IDF, L2-normalized) — **real text, not neural embeddings**.
- **Codebook Geometry & Seeds:** `L=3`, `K=24` (`24^3 = 13,824` base ID space), `max_iter=20`, seeds `0, 1, 2, 3, 4`.
- **Tokenizers:**
  1. `rkmeans`: existing `RKMeansTokenizer` (3-level Residual K-Means).
  2. `pq`: `ProductQuantizationTokenizer` (3 independent subspaces, matched `L=3, K=24`). Because `64` is not divisible by `3`, dimensions are partitioned deterministically via `divmod(64, 3)` into contiguous slices `[0:22]`, `[22:43]`, `[43:64]` (widths `22, 21, 21`).
  3. `random`: `RandomCodeTokenizer` (i.i.d. uniform tokens in `0..23`, matched `L=3, K=24`; reconstruction MSE is undefined / `null`).
- **Metrics per run:** uniqueness (`unique_base_codes / N`), pre-suffix collision rate (`collision_rate = (N - unique_base_codes) / N = 1 - uniqueness`, i.e., duplicate base-ID rate rather than `colliding_item_rate`, the fraction of items sharing a non-unique base code), mean codebook utilization, level-0 normalized entropy (`H_0 / log2(K)`), and final reconstruction MSE where defined (`null` for random).
- **Assignment stability:** Pairwise Hubert-Arabie Adjusted Rand Index (ARI) across all `C(5, 2) = 10` seed pairs within each tokenizer, computed via a stdlib contingency table for `prefix_1` (`code[:1]`), `prefix_2` (`code[:2]`), and `full_base` (`code[:3]`, pre-suffix).
- **Preregistered Hypothesis (fixed prior to running):**
  1. RK-Means uniqueness range across seeds `< 0.05`, **AND**
  2. RK-Means mean `full_base` ARI is at least `0.20` below mean `prefix_1` ARI (`mean(ARI_prefix1) - mean(ARI_full) >= 0.20`).

### Reproduction Command

```bash
PYTHONPATH=src python3 experiments/run_e1.py --offline --output experiments/results/e1_clinc150_val.json
```

Raw per-seed outputs, pairwise ARI tables, runtime, and full provenance are recorded in [`results/e1_clinc150_val.json`](results/e1_clinc150_val.json).

---

## Measured Results (CLINC150 `val`, 5 seeds, CPU runtime 145.1 s)

**Preregistered Hypothesis Verdict: `FALSIFIED`**

- Conjunct 1 (`RK-Means uniqueness range < 0.05`): **True** — measured range `0.0190` (`0.8237` to `0.8427`).
- Conjunct 2 (`mean(ARI_prefix1) - mean(ARI_full) >= 0.20`): **False** — measured drop `0.0922` (`0.1911 -> 0.0990`).

### Aggregate Diagnostics (Mean ± Std [Range] across seeds `0..4`)

| Tokenizer | Uniqueness | Pre-Suffix Collision | Mean Util. | L0 Norm. Entropy | Final Recon. MSE | Runtime (5 seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| `rkmeans` | `0.8379 ± 0.0081` [`0.0190`] | `0.1621 ± 0.0081` [`0.0190`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9950 ± 0.0017` [`0.0044`] | `0.6520 ± 0.0045` [`0.0112`] | `105.6 s` |
| `pq` | `0.7954 ± 0.0049` [`0.0120`] | `0.2046 ± 0.0049` [`0.0120`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9734 ± 0.0115` [`0.0291`] | `0.6615 ± 0.0024` [`0.0059`] | `39.2 s` |
| `random` | `0.8979 ± 0.0051` [`0.0117`] | `0.1021 ± 0.0051` [`0.0117`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9989 ± 0.0004` [`0.0011`] | `null` | `0.03 s` |

### Pairwise Seed Stability — Adjusted Rand Index (Mean ± Std [Min, Max], 10 seed pairs)

| Tokenizer | `prefix_1` ARI | `prefix_2` ARI | `full_base` ARI | Drop (`prefix_1 -> full_base`) |
| --- | --- | --- | --- | --- |
| `rkmeans` | `0.1911 ± 0.0400` [`0.1336`, `0.2714`] | `0.0673 ± 0.0087` [`0.0500`, `0.0767`] | `0.0990 ± 0.0108` [`0.0816`, `0.1183`] | `0.0922` |
| `pq` | `0.3504 ± 0.0626` [`0.2760`, `0.4565`] | `0.1329 ± 0.0296` [`0.0980`, `0.1971`] | `0.1060 ± 0.0182` [`0.0873`, `0.1394`] | `0.2444` |
| `random` | `-0.0001 ± 0.0004` [`-0.0007`, `0.0005`] | `-0.0002 ± 0.0004` [`-0.0010`, `0.0005`] | `0.0005 ± 0.0019` [`-0.0001`, `0.0058`] | `-0.0006` |

**Reading the falsification accurately:** Aggregate diagnostics for RK-Means were indeed tight across seeds (uniqueness range `0.0190`, MSE range `0.0112`, entropy range `0.0044`), and item assignments churned heavily. However, the preregistered `>= 0.20` drop threshold was falsified because RK-Means `prefix_1` ARI was already low (`0.1911`) on these 64-dim hashed TF-IDF vectors, leaving less than `0.20` headroom above `0`. By contrast, `pq` started higher at `prefix_1` (`0.3504`) and dropped by `0.2444` to `0.1060` at `full_base`. Notice also that `random` has higher uniqueness (`0.8979`) and higher L0 entropy (`0.9989`) than both learned tokenizers while having `~0.000` ARI and undefined reconstruction MSE.

---

## Limitations

- **Single dataset:** Only CLINC150 `val` (`3,000` short utterances) is evaluated here.
- **Hashed TF-IDF, not neural embeddings:** 64-dim signed hashed TF-IDF vectors are sparse/noisy compared to dense pretrained neural embeddings; k-means local minima may be flatter and less repeatable than on dense semantic embeddings.
- **No downstream retrieval model:** No seq2seq retriever is trained and no Recall@K, NDCG@K, or MRR@K claim is made.
- **Novelty uncertain:** E1 and E2 are small replication/resource checks; whether cross-seed assignment churn has practical impact beyond what existing SID literature covers is not established here.

---

## Preregistered Experiment E2

### Research Question

Is E1's low cross-seed ARI mainly under-convergence / bad local minima, or many near-equal partitions?

### Fixed Protocol

- **Dataset & Embeddings:** Same CLINC150 `val` offline cache (`3,000` utterances, `150` intents unused for tokenization, CC BY 3.0, SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`) and same 64-dim deterministic `blake2b` signed hashed TF-IDF vectors (real text, **not** neural embeddings).
- **Tokenizer & Geometry:** **RK-Means only**, `L=3`, `K=24` (`13,824` base ID space).
- **Groups & Restarts:** Five independent groups `g = 0..4`, each with `4` restarts using seeds `g*100 + 0..3` (`[0..3]`, `[100..103]`, `[200..203]`, `[300..303]`, `[400..403]`) at `max_iter=20` (`20` runs).
- **Conditions:**
  1. `FIRST`: restart `0` of each group (seeds `0, 100, 200, 300, 400`, `max_iter=20`).
  2. `BEST4`: lowest final reconstruction MSE restart per group among the 4 restarts (ties broken by lowest seed, `max_iter=20`).
  3. `LONG`: restart `0` seeds (`0, 100, 200, 300, 400`) rerun at `max_iter=100` (`5` runs).
- **Metrics:** Final reconstruction MSE, uniqueness, within-condition pairwise ARI (`prefix_1`, `prefix_2`, `full_base`, `C(5,2) = 10` pairs), same-seed ARI `FIRST` vs `LONG` (`prefix_1` and `full_base`, plus `prefix_2`, `n=5` seeds), and runtime.
- **Preregistered Primary Hypothesis (fixed prior to running):**
  1. `BEST4` mean final MSE `<` `FIRST` mean final MSE, **AND**
  2. `BEST4` mean `prefix_1` ARI exceeds `FIRST` mean `prefix_1` ARI by `>= 0.10`.
  - Falsified if either fails.
  - **Preregistered interpretation:** If MSE improves but `prefix_1` ARI gain `< 0.10`, that supports **partition ambiguity** over bad local minima as the main story on these vectors.

### Reproduction Commands

```bash
PYTHONPATH=src python3 experiments/run_e2.py --offline --output experiments/results/e2_clinc150_val.json
python3 experiments/make_e2_svg.py --input experiments/results/e2_clinc150_val.json --output examples/e2-partition-ambiguity.svg
```

Raw per-restart outputs, selected seeds per group, pairwise/same-seed ARI tables, runtime, and full provenance are recorded in [`results/e2_clinc150_val.json`](results/e2_clinc150_val.json).

![sid-doctor E2 bad local minima vs partition ambiguity visual](../examples/e2-partition-ambiguity.svg)

### Measured Results (CLINC150 `val`, 25 RK-Means runs, CPU runtime 619.9 s)

**Preregistered Hypothesis Verdict: `FALSIFIED`**

- Conjunct 1 (`BEST4 mean final MSE < FIRST mean final MSE`): **True** — `0.648939` vs `0.652455` (`Δ = -0.003516`).
- Conjunct 2 (`BEST4 mean prefix_1 ARI - FIRST mean prefix_1 ARI >= 0.10`): **False** — `0.1540` vs `0.1850` (`gain = -0.0310`).
- **Selected `BEST4` seeds per group:** `g0 -> 1` (`0.645193`), `g1 -> 100` (`0.649176`), `g2 -> 202` (`0.648911`), `g3 -> 300` (`0.650517`), `g4 -> 402` (`0.650899`).

#### Condition Summary (Mean ± Std across 5 groups; Pairwise ARI across 10 pairs)

| Condition | Final Recon. MSE | Uniqueness | `prefix_1` ARI | `prefix_2` ARI | `full_base` ARI |
| --- | --- | --- | --- | --- | --- |
| `FIRST` (`iter=20`) | `0.6525 ± 0.0033` | `0.8354 ± 0.0046` | `0.1850 ± 0.0313` | `0.0646 ± 0.0085` | `0.1012 ± 0.0117` |
| `BEST4` (`min-MSE of 4`, `iter=20`) | `0.6489 ± 0.0023` | `0.8336 ± 0.0067` | `0.1540 ± 0.0380` | `0.0682 ± 0.0096` | `0.1115 ± 0.0120` |
| `LONG` (`iter=100`, same `FIRST` seeds) | `0.6493 ± 0.0025` | `0.8392 ± 0.0041` | `0.1945 ± 0.0332` | `0.0684 ± 0.0108` | `0.1131 ± 0.0143` |

#### Same-Seed Agreement: `FIRST` (`max_iter=20`) vs `LONG` (`max_iter=100`, 5 seeds)

| Prefix Level | Mean ± Std | Min | Max | Per-Seed ARI (`0, 100, 200, 300, 400`) |
| --- | --- | --- | --- | --- |
| `prefix_1` | `0.9275 ± 0.0404` | `0.8884` | `0.9820` | `0.9820, 0.9585, 0.9047, 0.9039, 0.8884` |
| `prefix_2` | `0.2541 ± 0.0562` | `0.1905` | `0.3120` | `0.2480, 0.2092, 0.1905, 0.3120, 0.3106` |
| `full_base` | `0.1526 ± 0.0147` | `0.1272` | `0.1644` | `0.1553, 0.1563, 0.1272, 0.1644, 0.1599` |

**Reading E2 accurately:** Both 4-restart selection (`BEST4`, MSE `0.6489`) and 5× longer Lloyd runs (`LONG`, MSE `0.6493`) shaved ~`0.003` off `FIRST`'s mean final MSE (`0.6525`), yet cross-seed `prefix_1` ARI did not jump (`0.1540` for `BEST4`, `0.1945` for `LONG` vs `0.1850` for `FIRST`) and `full_base` ARI remained around `0.10–0.11`. Meanwhile, same-seed `FIRST` vs `LONG` `prefix_1` ARI was high (`0.9275`), showing Level-0 partitions were already largely converged by `max_iter=20`—even though small Level-0 residual shifts still cascaded into low same-seed `full_base` ARI (`0.1526`). Together, this supports **partition ambiguity** (many near-equal-MSE partitions) over bad local minima / under-convergence as the main driver of low cross-seed ARI on these 64-dim hashed TF-IDF vectors.

---

## Preregistered Experiment E3

### Research Question

Does E1's pattern (tight aggregate diagnostics, churning item assignments) replicate on a second public corpus, single-domain instead of 150 intents?

### Fixed Protocol

- **Dataset & Attribution:** **BANKING77** `test` split — Casanueva et al. (2020), *"Efficient Intent Detection with Dual Sentence Encoders"*, [arXiv:2003.04807](https://arxiv.org/abs/2003.04807).
  - Source repo: [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) · License: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (never bundled or redistributed).
  - Exact URL: `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv`
  - Master revision: `57ec275d8078af65b7731c2a98be812d844a6d6b` · GitHub blob SHA: `799687a8367359432985b8b13d85a2baf73f92dd` · Verified size: `239,961` bytes · Observed runtime SHA-256: `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d`.
  - Parsed via Python stdlib `csv` inspecting the header (`['text', 'category']`, `text_column='text'`, `label_column='category'`): **`3,080` rows** across **`77` single-domain banking intents**, every row kept as an item (**not deduplicated**), labels used strictly for provenance/counts (unsupervised tokenizer).
- **Embeddings:** Same `sid-doctor` deterministic `blake2b` signed hashed TF-IDF code path as CLINC150 (`dim=64`, word unigrams + bigrams, corpus IDF, L2-normalized) — **real text, NOT neural embeddings**.
- **Codebook Geometry, Seeds & Tokenizers:** Matched to E1 — `L=3`, `K=24` (`13,824` base ID space), `max_iter=20`, seeds `0, 1, 2, 3, 4`; `rkmeans`, `pq` (3 subspaces `[0:22]`, `[22:43]`, `[43:64]`), and `random` (final reconstruction MSE `null`).
- **Metrics & Stability:** Same E1 per-run metrics (`uniqueness`, `pre_suffix_collision_rate`, `mean_codebook_utilization`, `level0_normalized_entropy`, `final_reconstruction_mse`) and pairwise Hubert-Arabie ARI across all `C(5, 2) = 10` seed pairs for `prefix_1`, `prefix_2`, and `full_base`.
- **Preregistered Primary Hypothesis (fixed prior to running):**
  1. RK-Means uniqueness range across seeds `< 0.05`, **AND**
  2. RK-Means mean `prefix_1` ARI `<= 0.30` (CLINC150 E1 `prefix_1` ARI was `0.1911`).
  - Falsified if either fails.

### Reproduction Commands

```bash
# Fetches test.csv once into gitignored .cache/banking77/test.csv (239,961 bytes verified):
PYTHONPATH=src python3 experiments/run_e3.py --output experiments/results/e3_banking77_test.json
# Re-run strictly offline using cache or a local copy:
PYTHONPATH=src python3 experiments/run_e3.py --offline --output experiments/results/e3_banking77_test.json
PYTHONPATH=src python3 experiments/run_e3.py --input /path/to/test.csv --offline
# Regenerate comparison SVG strictly from real E3 & E1 JSON:
python3 experiments/make_e3_svg.py \
  --e3-input experiments/results/e3_banking77_test.json \
  --e1-input experiments/results/e1_clinc150_val.json \
  --output examples/e3-banking77-replication.svg
```

Raw per-seed outputs, pairwise ARI tables, runtime, and full provenance are recorded in [`results/e3_banking77_test.json`](results/e3_banking77_test.json).

![sid-doctor E3 BANKING77 test vs CLINC150 val replication visual](../examples/e3-banking77-replication.svg)

### Measured Results (BANKING77 `test`, `N=3,080`, 5 seeds, CPU runtime 150.6 s)

**Preregistered Hypothesis Verdict: `SUPPORTED`**

- Conjunct 1 (`RK-Means uniqueness range < 0.05`): **True** — measured range `0.0182` (`0.8338` to `0.8519`).
- Conjunct 2 (`RK-Means mean prefix_1 ARI <= 0.30`): **True** — measured mean `0.1565` (`[0.1360, 0.1730]`).

#### Aggregate Diagnostics (Mean ± Std [Range] across seeds `0..4`)

| Tokenizer | Uniqueness | Pre-Suffix Collision | Mean Util. | L0 Norm. Entropy | Final Recon. MSE | Runtime (5 seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| `rkmeans` | `0.8467 ± 0.0074` [`0.0182`] | `0.1533 ± 0.0074` [`0.0182`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9959 ± 0.0009` [`0.0024`] | `0.6579 ± 0.0015` [`0.0039`] | `109.5 s` |
| `pq` | `0.8200 ± 0.0064` [`0.0153`] | `0.1800 ± 0.0064` [`0.0153`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9803 ± 0.0043` [`0.0100`] | `0.6622 ± 0.0028` [`0.0067`] | `40.7 s` |
| `random` | `0.8960 ± 0.0048` [`0.0107`] | `0.1040 ± 0.0048` [`0.0107`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9989 ± 0.0004` [`0.0010`] | `null` | `0.04 s` |

#### Pairwise Seed Stability — Adjusted Rand Index (Mean ± Std [Min, Max], 10 seed pairs)

| Tokenizer | `prefix_1` ARI | `prefix_2` ARI | `full_base` ARI |
| --- | --- | --- | --- |
| `rkmeans` | `0.1565 ± 0.0110` [`0.1360`, `0.1730`] | `0.0540 ± 0.0039` [`0.0491`, `0.0595`] | `0.0865 ± 0.0076` [`0.0779`, `0.1037`] |
| `pq` | `0.3172 ± 0.0548` [`0.2381`, `0.4382`] | `0.1339 ± 0.0322` [`0.0902`, `0.2098`] | `0.0972 ± 0.0179` [`0.0668`, `0.1265`] |
| `random` | `0.0000 ± 0.0004` [`-0.0007`, `0.0005`] | `-0.0002 ± 0.0004` [`-0.0010`, `0.0005`] | `0.0005 ± 0.0018` [`-0.0001`, `0.0055`] |

**Reading E3 accurately:** On single-domain BANKING77 `test` (`N=3,080`, 77 intents), E1's qualitative pattern replicates closely: aggregate metrics stay tightly clustered across seeds (RK-Means uniqueness range `0.0182`, MSE range `0.0039`, L0 entropy range `0.0024`), while per-item assignments churn heavily (`rkmeans` `prefix_1` ARI `0.1565`, `full_base` `0.0865`; `pq` `prefix_1` `0.3172`, `full_base` `0.0972`; `random` `~0.000`). Note the same limitations apply: 64-dim hashed TF-IDF vectors are **not** neural embeddings, both E1 and E3 are short-utterance intent corpora, no downstream Recall/MRR/NDCG claim is made, and this is replication/resource evidence rather than a novelty claim on SID stability/churn.

---

## Preregistered Experiment E4

### Research Question

Does E1's pattern (tight aggregate diagnostics, churning assignments on 64-dim hashed TF-IDF) change with dense neural embeddings of the same items?

### Fixed Protocol & Provenance

- **Dataset:** Same CLINC150 `val` offline cache as E1 (`3,000` utterances, `150` intents, CC BY 3.0, `.cache/clinc150/data_full.json`, observed size `2,495,390` bytes, SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`). Rows `0..2999` correspond 1-to-1 to `parse_clinc150_split(raw, split='val')` order (`clinc150_val_00000..clinc150_val_02999`) without deduplication or shuffling. Intent labels are unused for tokenization (unsupervised).
- **Dense Neural Embedding Model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  - **License:** `Apache-2.0`
  - **Pinned revision:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
  - **Architecture & preprocessing:** Transformer + mean-token pooling + L2 normalize (`dim=384`, `max_seq_length=256`, ONNX `CPUExecutionProvider`, inputs `input_ids`/`attention_mask`/`token_type_ids`, output `last_hidden_state`).
- **Optional-Dependency Isolation & Caching:** The embed stage (`--stage embed`) runs ONNX inference in an optional isolated environment (`python 3.12.3`, `numpy 2.5.5`, `onnxruntime 1.32.0`, `tokenizers 1.0.0`); these are **optional experiment dependencies, not core `sid-doctor` dependencies**. The stability stage (`--stage stability`) is strictly stdlib-only and offline, loading the cached `.npy` via `sid_doctor.data.load_embeddings`. Model weights, dataset files, and cached embeddings are stored under gitignored `.cache/` and are never bundled.
- **Verified Artifact Hashes & Sizes:**
  - `onnx/model.onnx`: `90,405,214` bytes (`size_matches_expected: true`) · SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`
  - `tokenizer.json`: `466,247` bytes · SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`
  - `clinc150_val_minilm_l6_v2.npy`: `4,608,128` bytes (`float32`, shape `(3000, 384)`, all finite, L2-normalized with `max_abs_norm_error = 1.07e-7 <= 0.001`) · SHA-256 `1127bec5fcf291801c1611ea33a05bf930eb852f22b007ee1537570bd01ee929`
  - `clinc150_val_minilm_l6_v2.meta.json`: `3,242` bytes · SHA-256 `019254bf2b2636e4a83abef168cf444696d40291971428c1e2a381ef4f1cd875`
- **Codebook Geometry, Seeds & Tokenizers:** Matched to E1 — `L=3`, `K=24` (`24^3 = 13,824` base ID space), `max_iter=20`, seeds `0, 1, 2, 3, 4`; `rkmeans`, `pq` (3 contiguous subspaces `[0:128]`, `[128:256]`, `[256:384]`, widths `128, 128, 128`), and `random` (final reconstruction MSE `null`).
- **Metrics & Stability:** Same E1 definitions from `src/sid_doctor/stability.py`: `uniqueness = unique_base_codes / N`, `pre_suffix_collision_rate = (N - unique_base_codes) / N = 1 - uniqueness` (duplicate base-ID rate, not colliding-item fraction), `mean_codebook_utilization`, `level0_normalized_entropy`, `final_reconstruction_mse`, and pairwise Hubert-Arabie ARI across all `C(5, 2) = 10` seed pairs for `prefix_1`, `prefix_2`, and `full_base`.
- **Preregistered Primary Hypothesis (fixed prior to running):**
  1. RK-Means uniqueness range across seeds `< 0.05`, **AND**
  2. RK-Means mean `prefix_1` ARI `>= 0.2911` (E1 baseline `0.1911 + 0.10`), **AND**
  3. RK-Means mean `prefix_1` ARI `<= 0.70`.
  - Falsified if any condition fails.

### Reproduction Commands

```bash
# 1. Embed stage (optional isolated venv with onnxruntime, tokenizers, numpy; caches into gitignored .cache/e4_minilm/):
PYTHONPATH=src .venv/bin/python experiments/run_e4.py --stage embed
# 2. Stability stage (stdlib-only, strictly offline from cached .npy + sidecar):
PYTHONPATH=src python3 experiments/run_e4.py --stage stability --offline --output experiments/results/e4_clinc150_minilm.json
# 3. Regenerate comparison SVG strictly from real E4 & E1 JSON:
python3 experiments/make_e4_svg.py \
  --e4-input experiments/results/e4_clinc150_minilm.json \
  --e1-input experiments/results/e1_clinc150_val.json \
  --output examples/e4-minilm-dense-embeddings.svg
```

Raw per-seed outputs, pairwise ARI tables, hashes, validation checks, runtimes, and provenance are recorded in [`results/e4_clinc150_minilm.json`](results/e4_clinc150_minilm.json).

![sid-doctor E4 dense neural all-MiniLM-L6-v2 vs E1 hashed TF-IDF visual](../examples/e4-minilm-dense-embeddings.svg)

### Measured Results (CLINC150 `val`, `N=3,000`, `384`-dim `all-MiniLM-L6-v2`, 5 seeds)

*This-machine measured CPU runtimes from JSON: embed stage `17.7 s` (`17,683 ms`), stability stage `775.1 s` (`775,082 ms`: `578.4 s` RK-Means, `196.4 s` PQ, `0.03 s` random).*

**Preregistered Hypothesis Verdict: `FALSIFIED`**

- Condition 1 (`RK-Means uniqueness range < 0.05`): **False** — measured range `0.1007` (`0.1873` to `0.2880`; `562` to `864` unique base codes out of `3,000`).
- Condition 2 (`RK-Means mean prefix_1 ARI >= 0.2911`): **True** — measured mean `0.4887` (`+0.2976` vs. E1 baseline `0.1911`).
- Condition 3 (`RK-Means mean prefix_1 ARI <= 0.70`): **True** — measured mean `0.4887` (`[0.4311, 0.5737]`).

#### Aggregate Diagnostics (Mean ± Std [Range] across seeds `0..4`)

| Tokenizer | Uniqueness | Pre-Suffix Collision | Mean Util. | L0 Norm. Entropy | Final Recon. MSE | Runtime (5 seeds, this machine) |
| --- | --- | --- | --- | --- | --- | --- |
| `rkmeans` | `0.2340 ± 0.0437` [`0.1007`] | `0.7660 ± 0.0437` [`0.1007`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9570 ± 0.0150` [`0.0362`] | `0.5819 ± 0.0066` [`0.0162`] | `578.4 s` |
| `pq` | `0.1397 ± 0.0097` [`0.0237`] | `0.8603 ± 0.0097` [`0.0237`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9621 ± 0.0095` [`0.0245`] | `0.7026 ± 0.0019` [`0.0040`] | `196.4 s` |
| `random` | `0.8979 ± 0.0051` [`0.0117`] | `0.1021 ± 0.0051` [`0.0117`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9989 ± 0.0004` [`0.0011`] | `null` | `0.03 s` |

#### Pairwise Seed Stability — Adjusted Rand Index (Mean ± Std [Min, Max], 10 seed pairs)

| Tokenizer | `prefix_1` ARI | `prefix_2` ARI | `full_base` ARI |
| --- | --- | --- | --- |
| `rkmeans` | `0.4887 ± 0.0458` [`0.4311`, `0.5737`] | `0.3730 ± 0.0306` [`0.3358`, `0.4217`] | `0.3589 ± 0.0106` [`0.3432`, `0.3785`] |
| `pq` | `0.4629 ± 0.0517` [`0.3886`, `0.5360`] | `0.5324 ± 0.0347` [`0.4741`, `0.5840`] | `0.5526 ± 0.0324` [`0.5033`, `0.6234`] |
| `random` | `-0.0001 ± 0.0004` [`-0.0007`, `0.0005`] | `-0.0002 ± 0.0004` [`-0.0010`, `0.0005`] | `0.0005 ± 0.0019` [`-0.0001`, `0.0058`] |

**Reading E4 accurately:** Switching from E1's 64-dim hashed TF-IDF to 384-dim `all-MiniLM-L6-v2` embeddings on the exact same `3,000` CLINC150 `val` items substantially raised cross-seed ARI for both learned tokenizers (`rkmeans` `prefix_1` `0.1911 -> 0.4887`, `full_base` `0.0990 -> 0.3589`; `pq` `prefix_1` `0.3504 -> 0.4629`, `full_base` `0.1060 -> 0.5526`), though partitions remain well below `1.0` so seed churn still occurs. At the same time, learned uniqueness fell sharply (`rkmeans` `0.8379 -> 0.2340`, pre-suffix collision `0.1621 -> 0.7660`; `pq` `0.7954 -> 0.1397`, collision `0.2046 -> 0.8603`), and RK-Means uniqueness varied more than 5× as much across seeds (range `0.1007` vs. `0.0190`), failing the `< 0.05` stability threshold and **falsifying** the preregistered hypothesis.

- **Plausible, untested explanation (hypothesis for future work, not a finding):** Tighter semantic clusters in dense sentence-transformer space at a small fixed codebook (`K=24, L=3`) may concentrate many utterances into fewer codes, lowering uniqueness and making uniqueness more sensitive to seed initialization; testing this requires a codebook-size sweep (varying `K` and `L`).
- **Random baseline caveat:** `random` kept higher uniqueness (`0.8979`, range `0.0117`) than both learned tokenizers, which is **not** "better": random codes ignore embeddings completely, yielding `~0.000` ARI and undefined (`null`) reconstruction MSE.
- **E4 Limitations:** Single corpus (CLINC150 `val`, `3,000` short intent utterances), single dense embedding model (`all-MiniLM-L6-v2`), single codebook geometry (`L=3, K=24`), no seq2seq model trained, and no downstream Recall@K, NDCG@K, or MRR@K claim. Replication/resource evidence only; SID churn/stability is not claimed as a novel theme.

---

## Preregistered Experiment E5

### Research Question

Does increasing RK-Means code-space capacity (wider `K=48, L=3` or deeper `K=24, L=4`) substantially raise uniqueness on dense neural embeddings (`all-MiniLM-L6-v2` on CLINC150 `val`) relative to E4's `K=24, L=3` baseline, and how does it affect cross-seed ARI?

### Fixed Protocol & Provenance

- **Cached Embeddings (Identical to E4):** Strictly offline, stdlib-only run loading the exact cached E4 `.npy` file (`.cache/e4_minilm/clinc150_val_minilm_l6_v2.npy`, `3,000` CLINC150 `val` utterances, `150` intents, `384`-dim `sentence-transformers/all-MiniLM-L6-v2`, `Apache-2.0`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), verified by byte count (`4,608,128` bytes), L2 normalization (`max_abs_norm_error = 1.07e-7 <= 0.001`), and SHA-256 (`1127bec5fcf291801c1611ea33a05bf930eb852f22b007ee1537570bd01ee929`, `sha256_matches_e4: true`) against `experiments/results/e4_clinc150_minilm.json` (SHA-256 `180476ceba745d53c1262e3b98745258d16cf5c721701a683303d2d10d258507`).
- **Tokenizer & Seeds:** `rkmeans` only (`max_iter=20`), seeds `0, 1, 2` (`C(3, 2) = 3` pairwise ARI comparisons per configuration).
- **Capacity Configurations:**
  - `k24_l3` (baseline, `K=24, L=3`, `13,824` base IDs): **reused** from `experiments/results/e4_clinc150_minilm.json` for seeds `0, 1, 2` rather than rerun.
  - `k48_l3` (wider, `K=48, L=3`, `110,592` base IDs): newly fit across seeds `0, 1, 2`.
  - `k24_l4` (deeper, `K=24, L=4`, `331,776` base IDs): newly fit across seeds `0, 1, 2`.
- **Preregistered Primary Hypothesis (fixed prior to running):**
  - Both larger configurations (`k48_l3` and `k24_l4`) achieve mean uniqueness `>=` the same-seed `k24_l3` baseline mean `+ 0.20` (`0.2402 + 0.20 = 0.4402`).
  - Falsified if either configuration fails to meet the threshold.

### Reproduction Commands

```bash
# 1. Run E5 strictly offline from E4's cached embeddings and E4's baseline JSON (stdlib-only):
PYTHONPATH=src python3 experiments/run_e5.py --output experiments/results/e5_clinc150_minilm_capacity.json

# 2. Regenerate E5 SVG strictly from real E5 JSON:
python3 experiments/make_e5_svg.py \
  --input experiments/results/e5_clinc150_minilm_capacity.json \
  --output examples/e5-minilm-capacity-sweep.svg
```

Raw per-seed outputs, pairwise ARI tables, hashes, validation checks, runtimes, and provenance are recorded in [`results/e5_clinc150_minilm_capacity.json`](results/e5_clinc150_minilm_capacity.json).

![sid-doctor E5 RK-Means capacity sweep on all-MiniLM-L6-v2 visual](../examples/e5-minilm-capacity-sweep.svg)

### Measured Results (CLINC150 `val`, `N=3,000`, `384`-dim `all-MiniLM-L6-v2`, RK-Means, seeds `0..2`)

*This-machine measured CPU runtimes from JSON: new fits `1,117.9 s` (`1,117,888 ms`: `k48_l3` `663.3 s`, `k24_l4` `454.6 s`); baseline `k24_l3` `345.3 s` (`345,275 ms`) reused from E4 (not rerun).*

**Preregistered Hypothesis Verdict: `FALSIFIED`**

- Baseline `k24_l3` (seeds `0, 1, 2`, reused from E4): mean uniqueness `0.2402`; preregistered threshold (`+0.20`) = `0.4402`.
- Condition 1 (`k48_l3_mean_uniqueness_ge_threshold`): **False** — measured mean uniqueness `0.4121` (`+0.1719` vs. baseline; `< 0.4402`).
- Condition 2 (`k24_l4_mean_uniqueness_ge_threshold`): **True** — measured mean uniqueness `0.4438` (`+0.2036` vs. baseline; `>= 0.4402`).

#### Aggregate Diagnostics (Mean ± Std [Range] across seeds `0..2`)

| Config | ID Space | Uniqueness | Pre-Suffix Collision | Mean Util. | L0 Norm. Entropy | Final Recon. MSE | Runtime (3 seeds, this machine) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `k24_l3` *(reused from E4)* | `13,824` | `0.2402 ± 0.0478` [`0.0957`] | `0.7598 ± 0.0478` [`0.0957`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9527 ± 0.0193` [`0.0362`] | `0.5799 ± 0.0033` [`0.0066`] | `345.3 s` *(reused)* |
| `k48_l3` | `110,592` | `0.4121 ± 0.0195` [`0.0347`] | `0.5879 ± 0.0195` [`0.0347`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9678 ± 0.0038` [`0.0067`] | `0.4881 ± 0.0026` [`0.0051`] | `663.3 s` |
| `k24_l4` | `331,776` | `0.4438 ± 0.0575` [`0.1133`] | `0.5562 ± 0.0575` [`0.1133`] | `1.0000 ± 0.0000` [`0.0000`] | `0.9527 ± 0.0193` [`0.0362`] | `0.5389 ± 0.0025` [`0.0050`] | `454.6 s` |

#### Pairwise Seed Stability — Adjusted Rand Index (Mean ± Std [Min, Max], 3 seed pairs)

| Config | `prefix_1` ARI | `full_base` ARI |
| --- | --- | --- |
| `k24_l3` *(reused from E4, len 3)* | `0.5293 ± 0.0416` [`0.4912`, `0.5737`] | `0.3689 ± 0.0083` [`0.3641`, `0.3785`] |
| `k48_l3` *(len 3)* | `0.5273 ± 0.0089` [`0.5197`, `0.5371`] | `0.3593 ± 0.0215` [`0.3375`, `0.3804`] |
| `k24_l4` *(len 4)* | `0.5293 ± 0.0416` [`0.4912`, `0.5737`] | `0.3229 ± 0.0160` [`0.3106`, `0.3410`] |

**Reading E5 accurately (descriptive only):** Increasing code-space capacity raised mean uniqueness via both routes on these vectors (`0.2402 -> 0.4121` for `k48_l3` and `0.2402 -> 0.4438` for `k24_l4`), with adding a level (`k24_l4`) meeting the preregistered `+0.20` threshold (`+0.2036`) while doubling `K` (`k48_l3`) fell short (`+0.1719`), **falsifying** the preregistered hypothesis. Final reconstruction MSE moved the other way: `k48_l3` achieved lower MSE (`0.4881`) than `k24_l4` (`0.5389`, vs. baseline `0.5799`), and `k48_l3` had a narrower uniqueness range across the 3 seeds (`0.0347`) than `k24_l4` (`0.1133`) or `k24_l3` (`0.0957`). Cross-seed `prefix_1` ARI was virtually unchanged (`0.5293`, `0.5273`, `0.5293`; `k24_l4` shares `k24_l3`'s level-0 fit for identical seeds), while `full_base` ARI was lower at `L=4` (`0.3229` vs. `0.3689` baseline and `0.3593` for `k48_l3`). These results are descriptive of this specific run only: do not treat them as a general law about width vs. depth, and they do not prove the semantic-cluster explanation floated after E4.

- **E5 Limitations:** Single corpus (CLINC150 `val`, `3,000` short utterances), single dense neural embedding model (`all-MiniLM-L6-v2`, `384`-dim), small seed count (`3` seeds `0, 1, 2`, yielding only `3` pairwise ARI comparisons per configuration), baseline `K=24, L=3` reused from E4 rather than rerun, no downstream retrieval model trained and no Recall@K, NDCG@K, or MRR@K claim. Replication and resource-evidence check only; cross-seed assignment churn is not claimed as a novel theme.

---

## Preregistered Experiment E6

### Research Question

On held-out CLINC150 `test` queries (`4,500` utterances) against a `train`-built 150-intent prototype catalog, does a stdlib-only, CPU-small residual-centroid SID predictor exhibit Collision-Corrected Evaluation (CCE) item-level vs. SID-level metric inflation (`ndcg_inflation_ratio@10`) that monotonically tracks catalog pre-suffix collision rate across a preregistered codebook-capacity sweep?

### Fixed Protocol & Provenance

- **Protocol:** [`E6_PROTOCOL.md`](E6_PROTOCOL.md) (preregistered prior to any E6 code or execution; run once to completion with zero design, threshold, seed, capacity, beam, cutoff, or stopping-rule changes).
- **Dataset:** CLINC150 (`data_full.json`, Larson et al., 2019; CC BY 3.0), loaded strictly offline from `.cache/clinc150/data_full.json` and verified before tokenization (`2,495,390` bytes, SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`).
  - `train` (`15,000` utterances, `150` intents × `100`): smooth corpus IDF (`31,263` terms, word unigrams + bigrams) and `dim = 64` `blake2b` signed hashed TF-IDF vectors, aggregated into `N = 150` unit-L2-normalized intent prototypes (`intent:<name>`).
  - `test` (`4,500` utterances, `150` intents × `30`): held-out evaluation queries embedded strictly with `train`-frozen IDF (`3` all-OOV queries mapped to `[0.0] * 64`).
  - `val` (`3,000`) and `oos_*` (`1,200`) untouched/excluded.
- **Sweep, Predictor & Baselines:** Fixed `L = 3`, `K in {2, 3, 4, 6, 8}`, `max_iter = 20`, seeds `0..4`, zero-parameter telescoping residual-centroid scorer (`||r_l||_2^2 - ||r_l - C_l[c]||_2^2`), `beam_width = 16`, `num_results = 10`, evaluated via `sid_doctor.evaluate.evaluate_predictions(..., ks=[1, 5, 10])` (primary cutoff `K_eval = 10`):
  1. `rkmeans_constrained` (primary): `RKMeansTokenizer` + `constrained_beam_search`.
  2. `rkmeans_unconstrained`: identical codebooks/scorer + `unconstrained_beam_search`.
  3. `random_constrained`: `RandomCodeTokenizer` + sequential empirical residual centroids from `train` prototypes + `constrained_beam_search`.
  4. `majority_bucket`: query-blind top-10 `RKMeansTokenizer` SIDs ranked by descending `train` collision-group size.
- **Protocol Resolutions (documented literally):**
  - `random_constrained` empirical centroids are computed sequentially across levels `l = 0..L-1` (mean of current `train`-catalog residuals assigned token `c`, or `[0.0] * 64` if unused, then subtracted before `l + 1`).
  - Spearman rank correlation uses standard average-rank tie handling and Pearson correlation of rank vectors (`null` if zero variance).
  - Per-`(method, K)` summaries use sample std (`ddof = 1`); inflation ratio summaries are `null` if any seed is undefined.

### Reproduction Commands

```bash
PYTHONPATH=src python3 experiments/run_e6.py --offline --output experiments/results/e6_clinc150_proxy.json
python3 experiments/make_e6_svg.py --input experiments/results/e6_clinc150_proxy.json --output examples/e6-cce-inflation.svg
```

Raw per-`(method, K, seed)` metrics, aggregates, Spearman correlations, provenance, stage runtimes, and verdict are recorded in [`results/e6_clinc150_proxy.json`](results/e6_clinc150_proxy.json).

![sid-doctor E6 CCE metric inflation vs catalog collision rate visual](../examples/e6-cce-inflation.svg)

### Measured Results (CLINC150 `train` prototypes -> `test` queries, `N=150`, `4,500` queries, 5 seeds)

*This-machine measured CPU wall-clock runtime from JSON: **`258.35 s`** (`258,348.71 ms`: embed `0.64 s`, tokenize `2.26 s`, decode `248.73 s`, evaluate `6.68 s`; well below the `1,200 s` stopping cap). Decoder-invariant check passed (`0.0000` invalid and duplicate rates on all constrained runs).*

**Preregistered Hypothesis Verdict: `SUPPORTED`**

- **Conjunct 1** (`K = 8` `rkmeans_constrained` mean `item_hit@10 >= 0.25` **AND** `>= majority_bucket + 0.15`): **True** — `0.4560` vs. `0.0667` (`+0.3893` margin).
- **Conjunct 2** (all `25/25` seed×capacity `ndcg_inflation_ratio@10` defined **AND** Spearman `rho >= 0.90` between per-`K` mean `pre_suffix_collision_rate` and mean `ndcg_inflation_ratio@10`): **True** — `25/25` defined, Spearman `rho = 1.0000`.
- **Conjunct 3** (mean `ndcg_inflation_ratio@10` at `K = 2` minus `K = 8` `>= 1.50`): **True** — `8.3916 - 1.1617 = 7.2299`.

#### Primary Method: `rkmeans_constrained` at `K_eval = 10` (Mean ± Std across seeds `0..4`, Spearman `rho = 1.0000`)

| `K` (`K^3`) | Unique SIDs | Pre-Suffix Collision | `sid_hit@10` | `item_hit@10` | `sid_ndcg@10` | `item_ndcg@10` | `ndcg_inflation@10` | `invalid@10` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `2` (`8`) | `8.0` | `0.9467 ± 0.0000` | `1.0000 ± 0.0000` | `0.1713 ± 0.0092` | `0.6527 ± 0.0060` | `0.0779 ± 0.0041` | `8.3916 ± 0.3907` | `0.0000` |
| `3` (`27`) | `26.4` | `0.8240 ± 0.0089` | `0.7746 ± 0.0289` | `0.2776 ± 0.0140` | `0.4580 ± 0.0159` | `0.1337 ± 0.0059` | `3.4355 ± 0.2812` | `0.0000` |
| `4` (`64`) | `55.4` | `0.6307 ± 0.0180` | `0.5947 ± 0.0243` | `0.3396 ± 0.0050` | `0.3468 ± 0.0174` | `0.1746 ± 0.0029` | `1.9855 ± 0.0936` | `0.0000` |
| `6` (`216`) | `98.6` | `0.3427 ± 0.0229` | `0.5129 ± 0.0103` | `0.4131 ± 0.0098` | `0.3036 ± 0.0063` | `0.2316 ± 0.0070` | `1.3119 ± 0.0467` | `0.0000` |
| `8` (`512`) | `119.0` | `0.2067 ± 0.0279` | `0.5090 ± 0.0094` | `0.4560 ± 0.0041` | `0.3106 ± 0.0066` | `0.2674 ± 0.0027` | `1.1617 ± 0.0318` | `0.0000` |

#### Baselines at `K_eval = 10` (Mean across seeds `0..4`; all methods Spearman `rho = 1.0000`)

| Method | `K=2` `item_hit` / `ndcg_infl` | `K=4` `item_hit` / `ndcg_infl` | `K=6` `item_hit` / `ndcg_infl` | `K=8` `item_hit` / `ndcg_infl` | `K=8` `invalid@10` |
| --- | --- | --- | --- | --- | --- |
| `rkmeans_constrained` | `0.1713` / `8.3916` | `0.3396` / `1.9855` | `0.4131` / `1.3119` | `0.4560` / `1.1617` | `0.0000` |
| `rkmeans_unconstrained` | `0.1713` / `8.3916` | `0.3395` / `1.8787` | `0.3727` / `1.0419` | `0.3243` / `0.8547` | `0.6192` |
| `random_constrained` | `0.1043` / `11.8134` | `0.1760` / `2.1731` | `0.2347` / `1.2934` | `0.2785` / `1.1005` | `0.0000` |
| `majority_bucket` | `0.0667` / `18.0998` | `0.0667` / `5.8036` | `0.0667` / `3.4153` | `0.0667` / `2.9037` | `0.0000` |

**Reading E6 accurately:** Across `K = 2 -> 8`, `rkmeans_constrained` `sid_ndcg@10` *falls* (`0.6527 -> 0.3106`) while collision-corrected `item_ndcg@10` *rises* (`0.0779 -> 0.2674`), illustrating why unadjusted SID-level metrics invert capacity rankings under heavy collisions. For `rkmeans_unconstrained`, invalid prediction rate climbs to `61.92%` at `K = 8`, pulling `item_hit@10` down from `0.4560` to `0.3243`; because invalid SIDs occupy SID ranks while contributing `0` expanded items in CCE, `sid_ndcg@10` (`0.1876`) falls below `item_ndcg@10` (`0.2195`, ratio `0.8547`).

- **E6 Limitations (unchanged from `E6_PROTOCOL.md`):** Hashed TF-IDF (`dim = 64`), not neural embeddings; zero-parameter residual-centroid beam search, not a trained seq2seq retriever; small supervised proxy catalog (`N = 150` CLINC150 `train` intent centroids); single corpus and geometry (`L = 3`); no novelty claim (CCE is Zhang et al., `arXiv:2605.25330v2`, CIKM 2026); and no downstream retrieval quality claim.

---

## Preregistered Experiment E7

### Research Question

On real temporal held-out retail baskets (UCI Online Retail II), how much exact description-embedding retrieval signal survives RK-Means semantic-ID quantization with trie-constrained zero-parameter residual-centroid beam search, versus train popularity, under per-query context-excluded Collision-Corrected Evaluation (CCE)?

### Fixed Protocol, Provenance & Counts

- **Protocol:** [`E7_PROTOCOL.md`](E7_PROTOCOL.md) (preregistered prior to any E7 code or execution; run once to completion with zero threshold, hyperparameter, split, or query-selection changes).
- **Dataset Provenance & License:** **UCI Online Retail II** — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>, **CC BY 4.0**. Never bundled or redistributed in this repository; fetched into gitignored `.cache/` from `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`.
  - Pre-verified source integrity: `online+retail+ii.zip` (`45,622,418` bytes, SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`); contained `online_retail_II.xlsx` (`45,622,278` bytes, SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`).
- **Description Embeddings:** Pinned [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`Apache-2.0`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-dim mean-token pooling + L2 norm, `max_seq_length = 256`, ONNX `CPUExecutionProvider`): `onnx/model.onnx` (`90,405,214` bytes, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`) and `tokenizer.json` (`466,247` bytes, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`). Cached catalog `.npy` (`e7_catalog_minilm_l6_v2.npy`, shape `[4230, 384]`, `float32`, `6,497,408` bytes, SHA-256 `62ad66dc0f9b4fc174eef814450b5a387ef55185e5ba309cd2d06e90e72e4389`, `max_abs_norm_error = 9.07e-08`).
- **Cleaning, Temporal Split & Query Counts:**
  - Raw rows: **`1,067,371`** (`Year 2009-2010`: `525,461`; `Year 2010-2011`: `541,910`).
  - Dropped sequentially: **`30,494`** (`invalid_date`: `0`, `cancellation_invoice`: `19,494`, `non_positive_quantity`: `3,457`, `non_positive_price`: `2,750`, `invalid_stock_code`: `4,793`); retained rows: **`1,036,877`**.
  - Temporal split (`2011-10-01 00:00:00`): **train** `869,689` retained rows (`33,944` distinct invoices, `829,682` distinct `(invoice_id, stock_code)` pairs); **test** `167,188` retained rows (`5,572` distinct invoices, `162,228` distinct pairs); **`0`** cross-boundary invoices excluded.
  - Train-only catalog (`train_invoice_count >= 5` and non-empty modal train description): **`N_catalog = 4,230`**.
  - Held-out test queries (`3 <= n_items <= 10` in train catalog, ordered deterministically by `SHA-256(invoice_id)`): **`1,437`** eligible test invoices, **`500`** selected queries (context sizes `2..9`: `58, 65, 71, 62, 73, 69, 64, 38`). Each query vector is the L2-normalized mean of its `context` items' catalog embeddings (`target` never leaks into catalog, popularity, embeddings, tokenizer, trie, or query vector).
- **Methods & Evaluation:** `exact_cosine` (upper reference, `Catalog \ context`), `train_popularity` (query-blind global train invoice count, `Catalog \ context`), and `rkmeans_constrained` (`RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, balanced=False)` for `K in {12, 24}`, seeds `0, 1, 2`, `PrefixTrie` + `constrained_beam_search(beam_width=16, num_results=10)` with the zero-parameter telescoping residual-centroid scorer). Evaluated at `ks = [5, 10]` (primary **`k = 10`**) using per-query context-excluded Collision-Corrected Evaluation (CCE; Zhang et al., `arXiv:2605.25330v2`, CIKM 2026), where removing `context(q_i)` from the effective catalog aligns the candidate pool with baselines and marks context-only predicted SIDs as invalid.

### Reproduction Commands (Offline From Cache)

The dataset and ONNX artifacts are **not bundled** in the repository. Place the verified UCI Online Retail II zip and pinned `all-MiniLM-L6-v2` ONNX artifacts in gitignored `.cache/`, and install the optional embedding/inference dependencies (`numpy`, `onnxruntime`, `tokenizers`) in an isolated gitignored `.venv` (core `sid_doctor` remains strictly stdlib-only):

```bash
PYTHONPATH=src .venv/bin/python experiments/run_e7.py --offline --output experiments/results/e7_online_retail_ii.json
python3 experiments/make_e7_svg.py --input experiments/results/e7_online_retail_ii.json --output examples/e7-retail-basket.svg
```

Raw per-seed metrics, aggregates, provenance hashes, cleaning/split counts, collision diagnostics, stage runtimes, and verdict are recorded in [`results/e7_online_retail_ii.json`](results/e7_online_retail_ii.json).

![sid-doctor E7 retail basket retrieval under RK-Means SID quantization visual](../examples/e7-retail-basket.svg)

### Measured Results (`N = 4,230` train catalog items, `500` held-out test basket queries, `3` seeds)

*This-machine measured offline CPU runtime from JSON: **`167.89 s`** (`167,889.16 ms`: parse/clean `50.39 s`, embed `0.24 s` with `reused_cache = true`, baselines `0.42 s`, tokenize `113.27 s`, decode `2.31 s`, evaluate `0.04 s`). Decoder duplicate check passed (`0.0000` duplicates on all runs).*

**Preregistered Hypothesis Verdict: `FALSIFIED`**

- **Conjunct 1** (`H_rk24 > H_pop`, where `H_rk24` is `K=24` mean CCE `item_hit@10` and `H_pop` is `train_popularity` `item_hit@10`): **True** — `0.0642 > 0.0380` (`+0.0262` margin).
- **Conjunct 2** (`H_rk24 >= 0.50 * H_exact`, where `H_exact` is `exact_cosine` `item_hit@10 = 0.2020`, threshold `0.1010`): **False** — `0.0642 < 0.1010` (retention ratio **`0.3180`** = **`31.8%`**, roughly a third of exact cosine signal).

#### Exact Retrieval Metrics at `k = 10` (Primary) and `k = 5`

*RK-Means rows report `mean ± std` (`ddof = 1`) across seeds `0, 1, 2` under per-query context-excluded CCE.*

| Method | `item_hit@10` | `sid_hit@10` | `item_ndcg@10` | `sid_ndcg@10` | `hit_infl@10` | `ndcg_infl@10` | `item_hit@5` | `item_ndcg@5` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exact_cosine` *(upper ref)* | `0.2020` | `—` | `0.1232` | `—` | `—` | `—` | `0.1620` | `0.1108` |
| `rkmeans_constrained` (`K=24, L=3`) | `0.0642 ± 0.0024` | `0.1060 ± 0.0040` | `0.0315 ± 0.0016` | `0.0572 ± 0.0040` | `1.6524 ± 0.1083` | `1.8197 ± 0.1528` | `0.0363 ± 0.0037` | `0.0225 ± 0.0016` |
| `rkmeans_constrained` (`K=12, L=3`) | `0.0564 ± 0.0074` | `0.1753 ± 0.0212` | `0.0262 ± 0.0026` | `0.1021 ± 0.0064` | `3.1594 ± 0.7073` | `3.9100 ± 0.3488` | `0.0280 ± 0.0041` | `0.0171 ± 0.0015` |
| `train_popularity` *(baseline)* | `0.0380` | `—` | `0.0211` | `—` | `—` | `—` | `0.0220` | `0.0156` |

#### RK-Means Collision & Effective-Catalog Diagnostics (Mean ± Std across seeds `0, 1, 2`)

| Config (`K^3`) | Unique Catalog SIDs | Pre-Suffix Collision | Max Group | Mean Group | Colliding Target Queries | `invalid@10` | `dup@10` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `K=12` (`1,728`) | `964.0 ± 59.3` [`899`, `1015`] | `0.7721 ± 0.0140` | `44.7 ± 4.5` [`40`, `49`] | `4.3993 ± 0.2764` | `0.9327 ± 0.0301` | `0.0053 ± 0.0019` | `0.0000` |
| `K=24` (`13,824`) | `2127.7 ± 105.2` [`2033`, `2241`] | `0.4970 ± 0.0249` | `27.7 ± 6.4` [`23`, `35`] | `1.9913 ± 0.0974` | `0.6973 ± 0.0371` | `0.0327 ± 0.0022` | `0.0000` |

**Reading E7 accurately:**

- **Unadjusted SID-level hit looks much better than collision-corrected item hit — and inverts capacity order:** `K=12` achieves a *higher* unadjusted `sid_hit@10` (`0.1753`) and `sid_ndcg@10` (`0.1021`) than `K=24` (`0.1060` and `0.0572`), while its collision-corrected `item_hit@10` (`0.0564`) and `item_ndcg@10` (`0.0262`) are *lower* than `K=24` (`0.0642` and `0.0315`). Heavy collisions at `K=12` (`77.21%` pre-suffix collision rate; `93.27%` of queries have a colliding target) inflate `sid_hit@10` by `3.16×` (`3.91×` on NDCG), versus `1.65×` (`1.82×` on NDCG) at `K=24`.
- **Roughly a third of exact cosine signal survived quantization under this scorer:** `K=24` CCE `item_hit@10` (`0.0642`) cleared `train_popularity` (`0.0380`) but retained only `31.8%` of `exact_cosine` (`0.2020`), falsifying the preregistered `>= 50%` retention threshold (`0.1010`). Context-excluded `invalid@10` (`3.27%` at `K=24`, `0.53%` at `K=12`) reflects predicted SIDs whose catalog members all appeared in the query's basket context.
- **Do not overgeneralize:** This measures one zero-parameter residual-centroid beam scorer over RK-Means codebooks on description-only embeddings for one retailer. It does **not** generalize to trained seq2seq or generative recommenders.

### Prominent Limitations (Unchanged From `E7_PROTOCOL.md`)

- **Zero-parameter scorer, not a trained seq2seq model:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.
- **Description-only embeddings:** Items are represented solely by modal train text descriptions via `all-MiniLM-L6-v2` (no collaborative filtering, co-occurrence training, price, quantity, or customer history).
- **Single wholesale gift retailer corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (2009–2011); results do not generalize across domains or catalogs.
- **Hash-selected basket target:** Holding out one deterministically hashed item from a basket measures basket-completion similarity, not chronological next-item prediction.
- **Small query cap (`500` queries):** Evaluation is capped at `500` held-out test invoices, limiting statistical precision for small differences.
- **CCE uniform-credit assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E7 makes no novelty claim and no general downstream recommendation quality claim.

---

## Preregistered Experiment E8

### Research Question

On the identical UCI Online Retail II temporal split, train-only catalog (`N = 4,230`), and `500` held-out test basket queries used in E7, does a train-only collaborative signal (`128`-dim normalized incidence-matrix eigendecomposition) improve **both** exact retrieval (`exact_cosine` `item_hit@10`) **and** quantized SID retrieval (RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10`) relative to E7's description-only pipeline (`384`-dim `all-MiniLM-L6-v2`)?

### Fixed Protocol, Provenance & Counts

- **Protocol:** [`E8_PROTOCOL.md`](E8_PROTOCOL.md) (preregistered prior to any E8 code or execution; run once to completion with zero threshold, hyperparameter, split, or query-selection changes; `bug_fix_log: []`).
- **Dataset Provenance & License (Identical to E7):** **UCI Online Retail II** — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>, **CC BY 4.0**. Never bundled or redistributed in this repository; verified in gitignored `.cache/` (`online+retail+ii.zip`: `45,622,418` bytes, SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`; `online_retail_II.xlsx`: `45,622,278` bytes, SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`).
- **Exact E7 Alignment Verified:** Identical cleaning (`1,067,371` raw rows, `30,494` dropped, `1,036,877` retained), temporal split (`2011-10-01 00:00:00`; `0` cross-boundary invoices excluded), train-only catalog (`N_catalog = 4,230`, `catalog_fingerprint_sha256 = 1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8`), and held-out test queries (`1,437` eligible test invoices, `500` selected queries).
- **Train-Only Collaborative Vectors (`128`-dim):** Built strictly from the `33,930` distinct cleaned train invoices containing at least one catalog item (`X[i, j] = 1 / sqrt(m_j)`, `G = X @ X.T` in `float64`, top-`128` symmetric eigenpairs, negative eigenvalues clipped at `0.0`, sign-canonicalized, scaled by `sqrt(lambda_r)`, L2-normalized, and cached as `float32`).
  - Eigenvalue summary: `lambda_0 = 788.7089`, `lambda_127 = 44.1905`, clipped top-`128` sum `10,886.4900`, `total_gram_trace = 33,930.0`, `captured_trace_fraction = 0.3209` (`32.09%`), `0` negative eigenvalues clipped.
  - Cached `.npy` (`e8_catalog_collab_svd128.npy`, shape `[4230, 128]`, `float32`, `2,165,888` bytes, SHA-256 `f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e`, `max_abs_norm_error = 2.83e-08`, `reused_cache = false`).
- **Methods, Reused E7 Baselines & Evaluation:** Executes `collab_exact_cosine` (`Catalog \ context`) and `collab_rkmeans_constrained` (`RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, balanced=False)` for `K in {12, 24}`, seeds `0, 1, 2`, `PrefixTrie` + `constrained_beam_search(beam_width=16, num_results=10)` with the zero-parameter telescoping residual-centroid scorer). E7 description-only baselines (`exact_cosine`, `rkmeans_constrained` `K=12`/`K=24`, and `train_popularity`) are **reused directly** from [`results/e7_online_retail_ii.json`](results/e7_online_retail_ii.json) (`SHA-256 c7c4dccb6ac2939c4713f3dcfe5efeb9790cdeb10cf18afb25ec771ae992c84c`, labeled `reused_from_e7`) and not rerun. Evaluated at `ks = [5, 10]` (primary **`k = 10`**) using per-query context-excluded Collision-Corrected Evaluation (CCE; Zhang et al., `arXiv:2605.25330v2`, CIKM 2026).

### Reproduction Commands (Offline From Cache)

The dataset archive and `.npy` vector cache are **not bundled** in the repository. Place the verified UCI Online Retail II zip in gitignored `.cache/` and install optional `numpy` in an isolated gitignored `.venv` (core `sid_doctor` remains strictly stdlib-only):

```bash
PYTHONPATH=src .venv/bin/python experiments/run_e8.py --offline --output experiments/results/e8_online_retail_ii_collab.json
python3 experiments/make_e8_svg.py --input experiments/results/e8_online_retail_ii_collab.json --output examples/e8-collab-retail.svg
```

Raw per-seed metrics, aggregates, provenance hashes, eigenvalue diagnostics, cleaning/split verification counts, collision diagnostics, reused E7 reference metrics, stage runtimes, and verdict are recorded in [`results/e8_online_retail_ii_collab.json`](results/e8_online_retail_ii_collab.json).

![sid-doctor E8 collaborative vs text embeddings under RK-Means SID quantization visual](../examples/e8-collab-retail.svg)

### Measured Results (`N = 4,230` train catalog items, `500` held-out test basket queries, `3` seeds)

*This-machine measured offline CPU runtime from JSON: **`132.80 s`** (`132,800.82 ms`: parse/clean `50.83 s`, collaborative vectors `36.57 s`, exact cosine `0.38 s`, tokenize `42.78 s`, decode `1.81 s`, evaluate `0.04 s`). Decoder duplicate check passed (`0.0000` duplicates on all runs).*

**Preregistered Hypothesis Verdict: `FALSIFIED`**

Both strict inequalities against E7's description-only reference values were required for `SUPPORTED`:

- **Conjunct 1** (`H_collab_exact > H_e7_exact`, where `H_collab_exact` is E8 `collab_exact_cosine` `item_hit@10` and `H_e7_exact` is `reused_from_e7` `exact_cosine` `item_hit@10`): **False** — `0.1980 <= 0.2020` (`-0.0040` delta).
- **Conjunct 2** (`H_collab_rk24 > H_e7_rk24`, where `H_collab_rk24` is E8 `collab_rkmeans_constrained` `K=24` mean CCE `item_hit@10` and `H_e7_rk24` is `reused_from_e7` `K=24` mean CCE `item_hit@10`): **True** — `0.1233 > 0.0642` (`+0.0591` delta).

Because Conjunct 1 failed, the preregistered primary hypothesis is **`FALSIFIED`**. All other metrics — including the descriptive retention ratio vs. collaborative exact (`0.1233 / 0.1980 = 0.6229`, or `62.3%`, compared descriptively with E7's `31.8%`), `K=12`, `k=5`, NDCG, unadjusted SID metrics, inflation ratios, and collision diagnostics — are **descriptive only** with no preregistered winner claim.

#### Exact Retrieval Metrics at `k = 10` (Primary Cutoff)

*RK-Means rows report `mean ± std` (`ddof = 1`) across seeds `0, 1, 2` under per-query context-excluded CCE. Rows marked `reused_from_e7` are copied directly from `experiments/results/e7_online_retail_ii.json` without rerunning.*

| Method | Source | `item_hit@10` | `sid_hit@10` | `item_ndcg@10` | `sid_ndcg@10` | `hit_infl@10` | `ndcg_infl@10` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `collab_exact_cosine` (`128`-dim) | E8 | `0.1980` | `—` | `0.1307` | `—` | `—` | `—` |
| `exact_cosine` (`384`-dim text) | `reused_from_e7` | `0.2020` | `—` | `0.1232` | `—` | `—` | `—` |
| `collab_rkmeans_constrained` (`K=24, L=3`) | E8 | `0.1233 ± 0.0162` | `0.2213 ± 0.0175` | `0.0611 ± 0.0085` | `0.1297 ± 0.0061` | `1.8209 ± 0.3251` | `2.1519 ± 0.3301` |
| `rkmeans_constrained` (`K=24, L=3`) | `reused_from_e7` | `0.0642 ± 0.0024` | `0.1060 ± 0.0040` | `0.0315 ± 0.0016` | `0.0572 ± 0.0040` | `1.6524 ± 0.1083` | `1.8197 ± 0.1528` |
| `collab_rkmeans_constrained` (`K=12, L=3`) | E8 | `0.0994 ± 0.0107` | `0.2700 ± 0.0174` | `0.0482 ± 0.0043` | `0.1744 ± 0.0107` | `2.7328 ± 0.2801` | `3.6262 ± 0.2228` |
| `rkmeans_constrained` (`K=12, L=3`) | `reused_from_e7` | `0.0564 ± 0.0074` | `0.1753 ± 0.0212` | `0.0262 ± 0.0026` | `0.1021 ± 0.0064` | `3.1594 ± 0.7073` | `3.9100 ± 0.3488` |
| `train_popularity` *(baseline)* | `reused_from_e7` | `0.0380` | `—` | `0.0211` | `—` | `—` | `—` |

#### Exact Retrieval Metrics at `k = 5` (Descriptive Only)

| Method | Source | `item_hit@5` | `sid_hit@5` | `item_ndcg@5` | `sid_ndcg@5` | `hit_infl@5` | `ndcg_infl@5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `collab_exact_cosine` (`128`-dim) | E8 | `0.1540` | `—` | `0.1164` | `—` | `—` | `—` |
| `exact_cosine` (`384`-dim text) | `reused_from_e7` | `0.1620` | `—` | `0.1108` | `—` | `—` | `—` |
| `collab_rkmeans_constrained` (`K=24, L=3`) | E8 | `0.0728 ± 0.0095` | `0.1587 ± 0.0058` | `0.0449 ± 0.0064` | `0.1094 ± 0.0025` | `2.2087 ± 0.3419` | `2.4709 ± 0.3429` |
| `rkmeans_constrained` (`K=24, L=3`) | `reused_from_e7` | `0.0363 ± 0.0037` | `0.0713 ± 0.0042` | `0.0225 ± 0.0016` | `0.0460 ± 0.0037` | `1.9887 ± 0.3335` | `2.0565 ± 0.2802` |
| `collab_rkmeans_constrained` (`K=12, L=3`) | E8 | `0.0601 ± 0.0063` | `0.2100 ± 0.0140` | `0.0356 ± 0.0029` | `0.1552 ± 0.0097` | `3.5170 ± 0.3777` | `4.3680 ± 0.2446` |
| `rkmeans_constrained` (`K=12, L=3`) | `reused_from_e7` | `0.0280 ± 0.0041` | `0.1220 ± 0.0125` | `0.0171 ± 0.0015` | `0.0850 ± 0.0082` | `4.3866 ± 0.5383` | `4.9558 ± 0.0459` |
| `train_popularity` *(baseline)* | `reused_from_e7` | `0.0220` | `—` | `0.0156` | `—` | `—` | `—` |

#### RK-Means Collision & Effective-Catalog Diagnostics (Descriptive Only; Mean ± Std across seeds `0, 1, 2`)

| Config (`K^3`) | Source | Unique Catalog SIDs | Pre-Suffix Collision | Max Group | Mean Group | Colliding Target Queries | `invalid@10` | `dup@10` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `K=12` (`1,728`) | E8 Collab | `763.7 ± 146.8` [`597`, `874`] | `0.8195 ± 0.0347` | `65.0 ± 7.2` [`59`, `73`] | `5.6946 ± 1.2150` | `0.9507 ± 0.0050` | `0.0070 ± 0.0017` | `0.0000` |
| `K=24` (`13,824`) | E8 Collab | `1757.7 ± 102.4` [`1643`, `1840`] | `0.5845 ± 0.0242` | `45.0 ± 8.2` [`38`, `54`] | `2.4122 ± 0.1442` | `0.8247 ± 0.0219` | `0.0239 ± 0.0015` | `0.0000` |
| `K=12` (`1,728`) | `reused_from_e7` | `964.0 ± 59.3` [`899`, `1015`] | `0.7721 ± 0.0140` | `44.7 ± 4.5` [`40`, `49`] | `4.3993 ± 0.2764` | `0.9327 ± 0.0301` | `0.0053 ± 0.0019` | `0.0000` |
| `K=24` (`13,824`) | `reused_from_e7` | `2127.7 ± 105.2` [`2033`, `2241`] | `0.4970 ± 0.0249` | `27.7 ± 6.4` [`23`, `35`] | `1.9913 ± 0.0974` | `0.6973 ± 0.0371` | `0.0327 ± 0.0022` | `0.0000` |

**Reading E8 accurately:**

- **Primary hypothesis is `FALSIFIED`:** The untuned `128`-dim collaborative exact cosine baseline (`item_hit@10 = 0.1980`) did not beat E7's `384`-dim description-only exact cosine (`0.2020`, delta `-0.0040`), failing Conjunct 1. Do not spin this as a primary win.
- **Descriptive quantized SID difference:** On the quantized RK-Means `K=24` path, collaborative CCE `item_hit@10` (`0.1233 ± 0.0162`) was substantially higher than E7 text `K=24` (`0.0642 ± 0.0024`, `+0.0591`, satisfying Conjunct 2), descriptively retaining `62.3%` of its own exact baseline versus `31.8%` in E7 — even though pre-suffix collisions were higher on collaborative vectors (`58.45%` vs. `49.70%` at `K=24`). Because vector dimensions are unmatched (`128` vs. `384`) and only one untuned recipe and one zero-parameter scorer were tested, this descriptive observation cannot isolate collaborative signal from dimensionality or generalize to trained seq2seq recommenders.
- **Unadjusted SID-level hit still inverts capacity order:** Just as in E7, collaborative `K=12` had a higher unadjusted `sid_hit@10` (`0.2700`) than `K=24` (`0.2213`) while its collision-corrected `item_hit@10` was lower (`0.0994` vs. `0.1233`; hit inflation `2.73×` at `K=12` vs. `1.82×` at `K=24`).

### Prominent Limitations (Unchanged From `E8_PROTOCOL.md`)

- **Zero-parameter scorer, not a trained seq2seq or generative recommender:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.
- **Single UK wholesale corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (`2009–2011`); results do not generalize across domains, catalogs, or interaction regimes.
- **Basket proxy with hashed target:** Holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction.
- **Small evaluation scale (`500` queries, `3` seeds):** Evaluation is capped at `500` held-out test invoices and `3` RK-Means seeds, limiting statistical precision for small differences.
- **One untuned collaborative recipe:** The collaborative vectors use a single fixed normalized incidence-matrix eigendecomposition recipe (`128`-dim, `1/sqrt(m_j)` weighting) with no tuning or hyperparameter search after seeing outcomes.
- **Unmatched vector dimension vs. E7 (`128` vs. `384`):** Collaborative vectors have `128` dimensions whereas E7's `all-MiniLM-L6-v2` description vectors have `384` dimensions. E8 therefore compares two complete pipelines rather than isolating collaborative vs. text signal at matched dimensionality.
- **CCE uniform-within-collision-group assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E8 makes no novelty claim and no general downstream recommendation quality claim.

---

## Preregistered Experiment E9

### Research Question

On the identical UCI Online Retail II temporal split, train-only catalog (`N = 4,230`), and `500` held-out test basket queries used in E7 and E8, does an equal-energy `512`-dim hybrid of E7's description text embeddings (`384`-dim `all-MiniLM-L6-v2`) and E8's train-only collaborative vectors (`128`-dim normalized incidence-matrix eigendecomposition) beat the best committed single-signal pipeline on **both** exact retrieval (`exact_cosine` `item_hit@10`) **and** quantized SID retrieval (RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10`)?

### Fixed Protocol, Provenance & Counts

- **Protocol:** [`E9_PROTOCOL.md`](E9_PROTOCOL.md) (preregistered prior to any E9 code or execution; run once to completion with zero threshold, recipe, hyperparameter, split, or query-selection changes; `bug_fix_log: []`).
- **Dataset Provenance & License (Identical to E7/E8):** **UCI Online Retail II** — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>, **CC BY 4.0**. Never bundled or redistributed in this repository; verified in gitignored `.cache/` (`online+retail+ii.zip`: `45,622,418` bytes, SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`; `online_retail_II.xlsx`: `45,622,278` bytes, SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`).
- **Exact E7/E8 Alignment Verified:** Identical cleaning (`1,067,371` raw rows, `30,494` dropped, `1,036,877` retained), temporal split (`2011-10-01 00:00:00`; `0` cross-boundary invoices excluded), train-only catalog (`N_catalog = 4,230`, `train_invoices_in_incidence = 33,930`, `catalog_fingerprint_sha256 = 1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8`, `collab_fingerprint_sha256 = 2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320`), and held-out test queries (`1,437` eligible test invoices, `500` selected queries).
- **Equal-Energy Hybrid Vectors (`512`-dim):** Built by separate `float64` blockwise L2 normalization of reused cached E7 MiniLM text (`4,230 x 384`, `e7_catalog_minilm_l6_v2.npy`, SHA-256 `62ad66dc0f9b4fc174eef814450b5a387ef55185e5ba309cd2d06e90e72e4389`) and reused cached E8 train-only collaborative vectors (`4,230 x 128`, `e8_catalog_collab_svd128.npy`, SHA-256 `f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e`), equal-energy `sqrt(0.5)` scaling per block, text-first concatenation (`512`-dim), and cast to contiguous `float32`.
  - Block energy & norm diagnostics: `text_block_mean_energy = 0.5000000001` (`50.0%`), `collab_block_mean_energy = 0.4999999999` (`50.0%`), `max_abs_block_energy_error = 2.18e-08`, `max_abs_norm_error = 1.03e-08`.
  - Cached `.npy` (`e9_catalog_hybrid_minilm384_collab128.npy`, shape `[4230, 512]`, `float32`, `8,663,168` bytes, SHA-256 `236efb18aaee57d151393044ef02f4ddbd919ce8ff87796981fbfa025bf2b937`, `hybrid_fingerprint_sha256 = aa8252286a2e79bb4b2b48e38e5a8a777033dc1cb486ccda0c86ed7e01ce92f2`, `reused_cache = false`).
- **Methods, Reused Single-Signal Baselines & Evaluation:** Executes `hybrid_exact_cosine` (`Catalog \ context`) and `hybrid_rkmeans_constrained` (`RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, balanced=False)` for `K in {12, 24}`, seeds `0, 1, 2`, `PrefixTrie` + `constrained_beam_search(beam_width=16, num_results=10)` with the zero-parameter telescoping residual-centroid scorer). Single-signal baselines are **reused directly** without rerunning from [`results/e7_online_retail_ii.json`](results/e7_online_retail_ii.json) (`SHA-256 c7c4dccb6ac2939c4713f3dcfe5efeb9790cdeb10cf18afb25ec771ae992c84c`, labeled `reused_from_e7`) and [`results/e8_online_retail_ii_collab.json`](results/e8_online_retail_ii_collab.json) (`SHA-256 2914fab925709398eff93b3039a0407a7560db9a2aa03db6d23f0a623cbff02b`, labeled `reused_from_e8`). Evaluated at `ks = [5, 10]` (primary **`k = 10`**) using per-query context-excluded Collision-Corrected Evaluation (CCE; Zhang et al., `arXiv:2605.25330v2`, CIKM 2026).

### Reproduction Commands (Offline From Cache)

The dataset archive and `.npy` vector caches are **not bundled** in the repository. Place the verified UCI Online Retail II zip (and cached E7/E8 `.npy` blocks, or pinned MiniLM ONNX artifacts if recomputing E7) in gitignored `.cache/` and install optional `numpy` in an isolated gitignored `.venv` (core `sid_doctor` remains strictly stdlib-only):

```bash
PYTHONPATH=src .venv/bin/python experiments/run_e9.py --offline --output experiments/results/e9_online_retail_ii_hybrid.json
python3 experiments/make_e9_svg.py --input experiments/results/e9_online_retail_ii_hybrid.json --output examples/e9-hybrid-retail.svg
```

Raw per-seed metrics, aggregates, provenance hashes, block-energy diagnostics, cleaning/split verification counts, collision diagnostics, reused E7/E8 reference metrics, stage runtimes, and verdict are recorded in [`results/e9_online_retail_ii_hybrid.json`](results/e9_online_retail_ii_hybrid.json).

![sid-doctor E9 equal-energy hybrid text plus collaborative embeddings under RK-Means SID quantization visual](../examples/e9-hybrid-retail.svg)

### Measured Results (`N = 4,230` train catalog items, `500` held-out test basket queries, `3` seeds)

*This-machine measured offline CPU runtime from JSON: **`204.29 s`** (`204,288.92 ms`: parse/clean `51.92 s`, block load & hybrid vectors `1.25 s`, exact cosine `1.39 s`, tokenize `146.25 s`, decode `2.60 s`, evaluate `0.05 s`). Decoder duplicate check passed (`0.0000` duplicates on all runs).*

**Preregistered Hypothesis Verdict: `FALSIFIED`**

Both strict inequalities against the best committed single-signal baselines were required for `SUPPORTED`:

- **Conjunct 1** (`H_hybrid_exact > H_best_single_exact`, where `H_hybrid_exact` is E9 `hybrid_exact_cosine` `item_hit@10` and `H_best_single_exact` is `reused_from_e7` `exact_cosine` `item_hit@10`): **True** — `0.2360 > 0.2020` (`+0.0340` delta).
- **Conjunct 2** (`H_hybrid_rk24 > H_best_single_rk24`, where `H_hybrid_rk24` is E9 `hybrid_rkmeans_constrained` `K=24` mean CCE `item_hit@10` and `H_best_single_rk24` is `reused_from_e8` `collab_rkmeans_constrained` `K=24` mean CCE `item_hit@10`): **False** — `0.1122 <= 0.1233` (`-0.0112` delta; exact `0.11218522098816215 <= 0.12333745175205219`).

Because Conjunct 2 failed, the preregistered primary hypothesis is **`FALSIFIED`**. All other metrics — including the descriptive retention ratio vs. hybrid exact (`0.1122 / 0.2360 = 0.4754`, or `47.5%`, compared descriptively with E8's `62.3%` and E7's `31.8%`), `K=12`, `k=5`, NDCG, unadjusted SID metrics, inflation ratios, and collision diagnostics — are **descriptive only** with no preregistered winner claim.

#### Exact Retrieval Metrics at `k = 10` (Primary Cutoff)

*RK-Means rows report `mean ± std` (`ddof = 1`) across seeds `0, 1, 2` under per-query context-excluded CCE. Rows marked `reused_from_e7` or `reused_from_e8` are copied directly from their committed JSONs without rerunning.*

| Method | Source | `item_hit@10` | `sid_hit@10` | `item_ndcg@10` | `sid_ndcg@10` | `hit_infl@10` | `ndcg_infl@10` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_exact_cosine` (`512`-dim) | E9 | `0.2360` | `—` | `0.1547` | `—` | `—` | `—` |
| `exact_cosine` (`384`-dim text) | `reused_from_e7` | `0.2020` | `—` | `0.1232` | `—` | `—` | `—` |
| `collab_exact_cosine` (`128`-dim collab) | `reused_from_e8` | `0.1980` | `—` | `0.1307` | `—` | `—` | `—` |
| `hybrid_rkmeans_constrained` (`K=24, L=3`) | E9 | `0.1122 ± 0.0168` | `0.1980 ± 0.0140` | `0.0596 ± 0.0117` | `0.1170 ± 0.0080` | `1.7884 ± 0.2680` | `1.9943 ± 0.2510` |
| `collab_rkmeans_constrained` (`K=24, L=3`) | `reused_from_e8` | `0.1233 ± 0.0162` | `0.2213 ± 0.0175` | `0.0611 ± 0.0085` | `0.1297 ± 0.0061` | `1.8209 ± 0.3251` | `2.1519 ± 0.3301` |
| `rkmeans_constrained` (`K=24, L=3`) | `reused_from_e7` | `0.0642 ± 0.0024` | `0.1060 ± 0.0040` | `0.0315 ± 0.0016` | `0.0572 ± 0.0040` | `1.6524 ± 0.1083` | `1.8197 ± 0.1528` |
| `hybrid_rkmeans_constrained` (`K=12, L=3`) | E9 | `0.0972 ± 0.0106` | `0.2433 ± 0.0277` | `0.0482 ± 0.0031` | `0.1528 ± 0.0174` | `2.5027 ± 0.0492` | `3.1635 ± 0.1558` |
| `collab_rkmeans_constrained` (`K=12, L=3`) | `reused_from_e8` | `0.0994 ± 0.0107` | `0.2700 ± 0.0174` | `0.0482 ± 0.0043` | `0.1744 ± 0.0107` | `2.7328 ± 0.2801` | `3.6262 ± 0.2228` |
| `rkmeans_constrained` (`K=12, L=3`) | `reused_from_e7` | `0.0564 ± 0.0074` | `0.1753 ± 0.0212` | `0.0262 ± 0.0026` | `0.1021 ± 0.0064` | `3.1594 ± 0.7073` | `3.9100 ± 0.3488` |
| `train_popularity` *(baseline)* | `reused_from_e7` | `0.0380` | `—` | `0.0211` | `—` | `—` | `—` |

#### Exact Retrieval Metrics at `k = 5` (Descriptive Only)

| Method | Source | `item_hit@5` | `sid_hit@5` | `item_ndcg@5` | `sid_ndcg@5` | `hit_infl@5` | `ndcg_infl@5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_exact_cosine` (`512`-dim) | E9 | `0.1720` | `—` | `0.1337` | `—` | `—` | `—` |
| `exact_cosine` (`384`-dim text) | `reused_from_e7` | `0.1620` | `—` | `0.1108` | `—` | `—` | `—` |
| `collab_exact_cosine` (`128`-dim collab) | `reused_from_e8` | `0.1540` | `—` | `0.1164` | `—` | `—` | `—` |
| `hybrid_rkmeans_constrained` (`K=24, L=3`) | E9 | `0.0692 ± 0.0163` | `0.1440 ± 0.0173` | `0.0458 ± 0.0115` | `0.0997 ± 0.0122` | `2.1197 ± 0.2572` | `2.2208 ± 0.2731` |
| `collab_rkmeans_constrained` (`K=24, L=3`) | `reused_from_e8` | `0.0728 ± 0.0095` | `0.1587 ± 0.0058` | `0.0449 ± 0.0064` | `0.1094 ± 0.0025` | `2.2087 ± 0.3419` | `2.4709 ± 0.3429` |
| `rkmeans_constrained` (`K=24, L=3`) | `reused_from_e7` | `0.0363 ± 0.0037` | `0.0713 ± 0.0042` | `0.0225 ± 0.0016` | `0.0460 ± 0.0037` | `1.9887 ± 0.3335` | `2.0565 ± 0.2802` |
| `hybrid_rkmeans_constrained` (`K=12, L=3`) | E9 | `0.0566 ± 0.0040` | `0.1767 ± 0.0234` | `0.0352 ± 0.0013` | `0.1314 ± 0.0159` | `3.1133 ± 0.2025` | `3.7300 ± 0.3704` |
| `collab_rkmeans_constrained` (`K=12, L=3`) | `reused_from_e8` | `0.0601 ± 0.0063` | `0.2100 ± 0.0140` | `0.0356 ± 0.0029` | `0.1552 ± 0.0097` | `3.5170 ± 0.3777` | `4.3680 ± 0.2446` |
| `rkmeans_constrained` (`K=12, L=3`) | `reused_from_e7` | `0.0280 ± 0.0041` | `0.1220 ± 0.0125` | `0.0171 ± 0.0015` | `0.0850 ± 0.0082` | `4.3866 ± 0.5383` | `4.9558 ± 0.0459` |
| `train_popularity` *(baseline)* | `reused_from_e7` | `0.0220` | `—` | `0.0156` | `—` | `—` | `—` |

#### RK-Means Collision & Effective-Catalog Diagnostics (Descriptive Only; Mean ± Std across seeds `0, 1, 2`)

| Config (`K^3`) | Source | Unique Catalog SIDs | Pre-Suffix Collision | Max Group | Mean Group | Colliding Target Queries | `invalid@10` | `dup@10` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `K=12` (`1,728`) | E9 Hybrid | `798.3 ± 89.1` [`741`, `901`] | `0.8113 ± 0.0211` | `62.0 ± 31.0` [`38`, `97`] | `5.3403 ± 0.5609` | `0.9400 ± 0.0164` | `0.0079 ± 0.0022` | `0.0000` |
| `K=24` (`13,824`) | E9 Hybrid | `1746.0 ± 71.8` [`1671`, `1814`] | `0.5872 ± 0.0170` | `26.0 ± 4.6` [`22`, `31`] | `2.4254 ± 0.1004` | `0.7447 ± 0.0237` | `0.0302 ± 0.0042` | `0.0000` |
| `K=12` (`1,728`) | `reused_from_e8` | `763.7 ± 146.8` [`597`, `874`] | `0.8195 ± 0.0347` | `65.0 ± 7.2` [`59`, `73`] | `5.6946 ± 1.2150` | `0.9507 ± 0.0050` | `0.0070 ± 0.0017` | `0.0000` |
| `K=24` (`13,824`) | `reused_from_e8` | `1757.7 ± 102.4` [`1643`, `1840`] | `0.5845 ± 0.0242` | `45.0 ± 8.2` [`38`, `54`] | `2.4122 ± 0.1442` | `0.8247 ± 0.0219` | `0.0239 ± 0.0015` | `0.0000` |
| `K=12` (`1,728`) | `reused_from_e7` | `964.0 ± 59.3` [`899`, `1015`] | `0.7721 ± 0.0140` | `44.7 ± 4.5` [`40`, `49`] | `4.3993 ± 0.2764` | `0.9327 ± 0.0301` | `0.0053 ± 0.0019` | `0.0000` |
| `K=24` (`13,824`) | `reused_from_e7` | `2127.7 ± 105.2` [`2033`, `2241`] | `0.4970 ± 0.0249` | `27.7 ± 6.4` [`23`, `35`] | `1.9913 ± 0.0974` | `0.6973 ± 0.0371` | `0.0327 ± 0.0022` | `0.0000` |

**Reading E9 accurately:**

- **Primary hypothesis is `FALSIFIED`:** Although the equal-energy `512`-dim hybrid beat the best single-signal exact cosine baseline (`0.2360 > 0.2020`, delta `+0.0340`, passing Conjunct 1), its quantized RK-Means `K=24` CCE `item_hit@10` (`0.1122 ± 0.0168`) did **not** beat E8's collaborative `K=24` CCE `item_hit@10` (`0.1233 ± 0.0162`, delta `-0.0112`), failing Conjunct 2.
- **Descriptive retention, `K=12`, and collision pattern (descriptive only):** Hybrid `K=24` descriptively retained `47.5%` (`0.4754`) of its own exact baseline (between E7's `31.8%` and E8's `62.3%`), with pre-suffix collision rates (`58.72%` at `K=24`, `81.13%` at `K=12`) close to E8 (`58.45%`, `81.95%`) and higher than E7 (`49.70%`, `77.21%`). At `K=12`, hybrid CCE `item_hit@10` (`0.0972 ± 0.0106`) also stayed below E8 collaborative (`0.0994 ± 0.0107`).
- **Unadjusted SID-level hit still inverts capacity order (descriptive only):** Just as in E7 and E8, hybrid `K=12` had a higher unadjusted `sid_hit@10` (`0.2433`) than `K=24` (`0.1980`) while its collision-corrected `item_hit@10` was lower (`0.0972` vs. `0.1122`; hit inflation `2.5027×` at `K=12` vs. `1.7884×` at `K=24`).

### Prominent Limitations (Unchanged From `E9_PROTOCOL.md`)

- **Zero-parameter scorer, not a trained seq2seq or generative recommender:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.
- **Single UK wholesale corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (`2009–2011`); results do not generalize across domains, catalogs, or interaction regimes.
- **Basket proxy with hashed target & small evaluation scale (`500` queries, `3` seeds):** Holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction, and `500` queries with `3` RK-Means seeds limit statistical precision for small differences.
- **Single fixed equal-energy recipe:** E9 tests only one untuned equal-energy (`sqrt(0.5)` / `sqrt(0.5)`) concatenation recipe with no learned weights, projection, whitening, or hyperparameter search.
- **Differing block dimensions (`384` vs. `128`; `512` total):** The text block has `384` dimensions while the collaborative block has `128` dimensions, and the concatenated hybrid vector has `512` dimensions (compared to `384` in E7 and `128` in E8). Equal L2 energy does not equalize per-coordinate variance or subspace geometry between blocks.
- **CCE uniform-within-collision-group assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E9 makes no novelty claim and no general downstream recommendation quality claim.

---

## Preregistered Experiment E10

### Research Question

On the identical UCI Online Retail II temporal split, train-only catalog (`N = 4,230`), E8 train-only `128`-dim collaborative vectors, RK-Means `K=24, L=3` tokenizers (seeds `0, 1, 2`), and `500` held-out test basket queries, does a small trained linear autoregressive SID model (three `numpy`-only `float64` linear softmax heads trained with deterministic full-batch gradient descent on train-split baskets, decoded by exact scoring of all trie-valid catalog SIDs) beat the E8 zero-parameter residual-centroid beam scorer on quantized SID retrieval (mean per-query context-excluded CCE `item_hit@10 > 0.12333745175205219`)?

### Fixed Protocol, Provenance & Counts

- **Protocol:** [`E10_PROTOCOL.md`](E10_PROTOCOL.md) (preregistered prior to any E10 code or execution; run once to completion with zero threshold, recipe, hyperparameter, split, or query-selection changes; `bug_fix_log: []`).
- **Dataset Provenance & License (Identical to E7/E8/E9):** **UCI Online Retail II** — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>, **CC BY 4.0**. Never bundled or redistributed in this repository; verified in gitignored `.cache/` (`online+retail+ii.zip`: `45,622,418` bytes, SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`; `online_retail_II.xlsx`: `45,622,278` bytes, SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`).
- **Exact E8 Alignment Verified:** Identical cleaning (`1,067,371` raw rows, `30,494` dropped, `1,036,877` retained), temporal split (`2011-10-01 00:00:00`; `0` cross-boundary invoices excluded), train-only catalog (`N_catalog = 4,230`, `train_invoices_in_incidence = 33,930`, `catalog_fingerprint_sha256 = 1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8`, `collab_fingerprint_sha256 = 2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320`), reused cached E8 collaborative `.npy` (`e8_catalog_collab_svd128.npy`, `2,165,888` bytes, shape `[4230, 128]`, `float32`, SHA-256 `f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e`, `reused_cache = true`, `max_abs_norm_error = 2.83e-08`), identical RK-Means `K=24, L=3` `unique_catalog_sids` (`1,840`, `1,790`, `1,643` for seeds `0, 1, 2`), and identical held-out test queries (`1,437` eligible test invoices, `500` selected queries).
- **Training Pairs, Model & Exact Trie-Valid Decoding:** From `8,439` eligible train-split invoices (`3 <= n_items <= 10`, strictly before `2011-10-01 00:00:00`), E10 deterministically selects the first `8,000` by SHA-256 invoice hash (`n_train_pairs = 8,000`) with the same `":target"` hash rule and L2-normalized mean-pooled `128`-dim context vector `x_ctx`. For each seed `0, 1, 2`, three independent `float64` linear softmax heads (`P_1(c_0 | x_ctx)` `[128->24]`, `P_2(c_1 | x_ctx, one_hot(c_0))` `[152->24]`, `P_3(c_2 | x_ctx, one_hot(c_0), one_hot(c_1))` `[176->24]`; `11,016` parameters total: `10,944` regularized weights + `72` unregularized biases) are trained from zero initialization with deterministic full-batch gradient descent (`lr = 0.5`, `l2_lambda = 1e-4`, `300` epochs, no validation split or tuning). At test time, every distinct trie-valid catalog SID (`1,840` / `1,790` / `1,643` SIDs) is scored exactly by summing the three head log-probabilities, emitting the top `10` distinct trie-valid SIDs unchanged.
- **Reused E8 Baseline & Evaluation:** The E8 zero-parameter baseline (`collab_rkmeans_constrained_k24` and descriptive `collab_exact_cosine`) is **reused directly** without rerunning from [`results/e8_online_retail_ii_collab.json`](results/e8_online_retail_ii_collab.json) (`41,710` bytes, SHA-256 `2914fab925709398eff93b3039a0407a7560db9a2aa03db6d23f0a623cbff02b`, labeled `reused_from_e8`). Evaluated at `ks = [5, 10]` (primary **`k = 10`**) using per-query context-excluded Collision-Corrected Evaluation (CCE; Zhang et al., `arXiv:2605.25330v2`, CIKM 2026).

### Reproduction Commands (Offline From Cache)

The dataset archive and `.npy` vector cache are **not bundled** in the repository. Place the verified UCI Online Retail II zip (and cached E8 `.npy` collaborative vectors) in gitignored `.cache/` and install optional `numpy` in an isolated gitignored `.venv` (core `sid_doctor` remains strictly stdlib-only):

```bash
PYTHONPATH=src .venv/bin/python experiments/run_e10.py --offline --output experiments/results/e10_online_retail_ii_linear_sid.json
python3 experiments/make_e10_svg.py --input experiments/results/e10_online_retail_ii_linear_sid.json --output examples/e10-linear-sid-retail.svg
```

Raw per-seed metrics, aggregates, provenance hashes, training-loss diagnostics, cleaning/split verification counts, collision diagnostics, reused E8 reference metrics, stage runtimes, and verdict are recorded in [`results/e10_online_retail_ii_linear_sid.json`](results/e10_online_retail_ii_linear_sid.json).

![sid-doctor E10 trained linear autoregressive SID model vs E8 zero-parameter residual-centroid scorer visual](../examples/e10-linear-sid-retail.svg)

### Measured Results (`N = 4,230` train catalog items, `8,000` train pairs, `500` held-out test basket queries, `3` seeds)

*This-machine measured offline CPU runtime from JSON: **`213.81 s`** (`213,813.56 ms`: parse/clean `91.54 s`, collab vectors `0.12 s`, train pair construction `0.28 s`, tokenize `47.73 s`, train `70.80 s`, decode `1.44 s`, evaluate `0.13 s`). Decoder duplicate check passed (`0.0000` duplicates on all runs).*

**Preregistered Hypothesis Verdict: `FALSIFIED`**

- **Primary test** (`H_trained_rk24 > H_e8_rk24`, where `H_trained_rk24` is E10 `linear_autoregressive_sid` `K=24, L=3` mean per-query context-excluded CCE `item_hit@10` and `H_e8_rk24` is `reused_from_e8` `collab_rkmeans_constrained` `K=24, L=3` mean CCE `item_hit@10`): **False** — `0.0472 <= 0.1233` (`-0.0761` delta; exact `0.047200714957557066 <= 0.12333745175205219`, exact delta `-0.07613673679449512`).

The trained linear autoregressive SID model did **not** beat the E8 zero-parameter residual-centroid beam scorer on any of the three seeds (`0.0511`, `0.0457`, `0.0448` vs. E8 `0.1317`, `0.1337`, `0.1047`). All other metrics — per-seed values, `k=5`, NDCG, unadjusted SID metrics, inflation ratios, invalid rates, and training losses — are **descriptive only** with no secondary winner claim.

#### Exact Retrieval Metrics at `k = 10` (Primary Cutoff)

*RK-Means aggregate rows report `mean ± std` (`ddof = 1`) across seeds `0, 1, 2` under per-query context-excluded CCE. Rows marked `reused_from_e8` are copied directly from E8's committed JSON without rerunning.*

| Method | Source | `item_hit@10` | `sid_hit@10` | `item_ndcg@10` | `sid_ndcg@10` | `hit_infl@10` | `ndcg_infl@10` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `linear_autoregressive_sid` (`K=24, L=3`, mean) | E10 | `0.0472 ± 0.0034` | `0.1760 ± 0.0223` | `0.0243 ± 0.0030` | `0.0950 ± 0.0159` | `3.7225 ± 0.2932` | `3.8929 ± 0.2702` |
| `linear_autoregressive_sid` (seed `0`) | E10 | `0.0511` | `0.1960` | `0.0277` | `0.1115` | `3.8363` | `4.0174` |
| `linear_autoregressive_sid` (seed `1`) | E10 | `0.0457` | `0.1800` | `0.0230` | `0.0938` | `3.9416` | `4.0784` |
| `linear_autoregressive_sid` (seed `2`) | E10 | `0.0448` | `0.1520` | `0.0223` | `0.0798` | `3.3894` | `3.5830` |
| `collab_rkmeans_constrained` (`K=24, L=3`, mean) | `reused_from_e8` | `0.1233 ± 0.0162` | `0.2213 ± 0.0175` | `0.0611 ± 0.0085` | `0.1297 ± 0.0061` | `1.8209 ± 0.3251` | `2.1519 ± 0.3301` |
| `collab_exact_cosine` (`128`-dim) | `reused_from_e8` | `0.1980` | `—` | `0.1307` | `—` | `—` | `—` |

#### Exact Retrieval Metrics at `k = 5` (Descriptive Only)

| Method | Source | `item_hit@5` | `sid_hit@5` | `item_ndcg@5` | `sid_ndcg@5` | `hit_infl@5` | `ndcg_infl@5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `linear_autoregressive_sid` (`K=24, L=3`, mean) | E10 | `0.0308 ± 0.0029` | `0.1107 ± 0.0181` | `0.0191 ± 0.0028` | `0.0740 ± 0.0139` | `3.5878 ± 0.3783` | `3.8740 ± 0.2923` |
| `collab_rkmeans_constrained` (`K=24, L=3`, mean) | `reused_from_e8` | `0.0728 ± 0.0095` | `0.1587 ± 0.0058` | `0.0449 ± 0.0064` | `0.1094 ± 0.0025` | `2.2087 ± 0.3419` | `2.4709 ± 0.3429` |
| `collab_exact_cosine` (`128`-dim) | `reused_from_e8` | `0.1540` | `—` | `0.1164` | `—` | `—` | `—` |

#### Per-Seed Training & Collision Diagnostics (Descriptive Only; `K=24, L=3`)

*Tokenizers are identical to E8 `K=24` (`mean unique SIDs = 1757.7 ± 102.4`, `pre_suffix_collision_rate = 0.5845 ± 0.0242`, `max_group = 45.0 ± 8.2`, `mean_group = 2.4122 ± 0.1442`, `colliding_target_query_rate = 0.8247 ± 0.0219`).*

| Run | Unique SIDs | Pre-Suffix Collision | Max Group | Colliding Target Queries | Train Loss (`ep 0 -> 300`) | `invalid@10` | `dup@10` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E10 Seed `0` | `1,840` | `0.5650` | `43` | `0.8420` | `9.5342 -> 6.9264` | `0.0040` | `0.0000` |
| E10 Seed `1` | `1,790` | `0.5768` | `38` | `0.8000` | `9.5342 -> 6.9439` | `0.0078` | `0.0000` |
| E10 Seed `2` | `1,643` | `0.6116` | `54` | `0.8320` | `9.5342 -> 6.8597` | `0.0032` | `0.0000` |
| E10 Mean ± Std | `1757.7 ± 102.4` | `0.5845 ± 0.0242` | `45.0 ± 8.2` | `0.8247 ± 0.0219` | `9.5342 -> 6.9100 ± 0.0444` | `0.0050 ± 0.0025` | `0.0000` |
| E8 `K=24` (`reused_from_e8`) | `1757.7 ± 102.4` | `0.5845 ± 0.0242` | `45.0 ± 8.2` | `0.8247 ± 0.0219` | `—` | `0.0239 ± 0.0015` | `0.0000` |

**Reading E10 accurately:**

- **Negative result stated plainly (`FALSIFIED`):** On this single untuned linear recipe (`3` linear softmax heads, `11,016` parameters/seed, `300` full-batch GD epochs, `lr = 0.5`, `lambda = 1e-4`, `8,000` train pairs, zero init) and single UK wholesale corpus, mean per-query context-excluded CCE `item_hit@10` was `0.0472 ± 0.0034` vs. E8's zero-parameter `0.1233 ± 0.0162` (delta `-0.0761`). This does **not** suggest that trained models in general lose to zero-parameter scorers; it falsifies only the preregistered hypothesis for this specific untuned linear model and optimization recipe.
- **Measured descriptive contrast in collision inflation:** On the exact same `K=24` tokenizers, E10's unadjusted `sid_hit@10` (`0.1760`) was much closer to E8's (`0.2213`) than its CCE `item_hit@10` (`0.0472` vs. `0.1233`), yielding a `3.7225×` hit inflation ratio (`3.8929×` NDCG inflation) compared to E8's `1.8209×` (`2.1519×` NDCG inflation).
- **Why `invalid@10` is non-zero despite exact trie-valid decoding:** Every emitted prediction is a distinct trie-valid catalog SID (`dup@10 = 0.0000`). Under per-query context-excluded CCE (as defined in `E10_PROTOCOL.md`), removing `context(q_i)` from the catalog leaves `group_sizes_excl[sid] == 0` whenever all catalog items sharing a predicted SID appeared in `context(q_i)`, so that prediction counts as invalid under CCE (occupying a rank slot and expanding to `0` items; `0.50%` for E10 vs. `2.39%` for E8).
- **Interpretation (not a measured finding):** Two plausible, untested reasons for the large gap and high `3.72×` hit inflation are (1) linear softmax heads over discrete SID tokens with `300` un-preconditioned full-batch GD steps may underfit fine-grained item-level distinctions and shift probability mass toward high-frequency / large-collision-group SIDs (which inflate `sid_hit@10` while diluting fractional CCE item credit), and (2) mean-pooled linear projections lack the nonlinear capacity of a seq2seq neural network or transformer. E10 did not test alternative optimizers, learning rates, epochs, or nonlinear architectures, so these remain interpretations rather than measured findings.

### Prominent Limitations (Unchanged From `E10_PROTOCOL.md`)

- **Linear model, not a seq2seq neural network or transformer:** The trained predictor consists of three small teacher-forced linear softmax heads over mean-pooled collaborative context vectors and one-hot prefix tokens, not a nonlinear seq2seq encoder-decoder or transformer generative recommender.
- **Single UK wholesale corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (`2009–2011`); results do not generalize across domains, catalogs, or interaction regimes.
- **Single fixed recipe without tuning:** E10 tests one untuned model and optimization recipe (`lr=0.5`, `lambda=1e-4`, `300` full-batch GD epochs, `<= 8,000` train pairs, zero init, `128`-dim E8 collaborative vectors); neither positive nor negative results imply optimality for linear or nonlinear SID models.
- **Basket proxy with hashed target & small evaluation scale (`500` queries, `3` seeds):** Holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction, and `500` queries with `3` tokenizer seeds limit statistical precision for small differences.
- **CCE uniform-within-collision-group assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E10 makes no novelty claim and no general downstream recommendation quality claim.

## Next Steps

1. Expand capacity and stability checks across additional corpora, embedding models, and larger seed counts before drawing any broader conclusions about `K` vs. `L` tradeoffs.
2. If downstream training is added in future work, test whether cross-seed assignment churn affects seq2seq training convergence or checkpoint compatibility under identical aggregate diagnostics.
