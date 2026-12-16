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
- **Novelty uncertain:** This is a small replication/resource check; whether cross-seed assignment churn has practical impact beyond what existing SID literature covers is not established here.

## Next Steps

1. Repeat E1 on dense public neural embeddings (e.g., sentence-transformer vectors) and additional public corpora to check whether `prefix_1` ARI starts higher and how RK-Means vs. PQ stability behaves on dense geometry.
2. Compare `max_iter` / multi-restart k-means++ initialization to separate optimization under-convergence from intrinsic partition ambiguity.
3. If downstream training is added in future work, test whether cross-seed assignment churn affects seq2seq training convergence or checkpoint compatibility under identical aggregate diagnostics.
