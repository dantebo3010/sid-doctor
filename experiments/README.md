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

## Next Steps

1. Repeat E1–E3 on dense public neural embeddings (e.g., sentence-transformer vectors) to check whether `prefix_1` ARI starts higher and whether multi-restart selection behaves differently on dense semantic geometry.
2. If downstream training is added in future work, test whether cross-seed assignment churn affects seq2seq training convergence or checkpoint compatibility under identical aggregate diagnostics.
