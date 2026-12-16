# sid-doctor Report Card

**Health Score:** **68.0 / 100** (Grade **C**)

- **Source:** `clinc150:val`
- **Catalog:** 3000 items | 3 levels | codebook size 24 (ID space: 13,824)
- **Runtime:** 20282.23 ms (CPU-only, Python stdlib)

## Summary Metrics

| Metric | Value |
| --- | --- |
| Collision rate (before suffix) | 17.53% (526/3000 duplicates; max bucket 6) |
| Unique full IDs (with suffix) | 3000/3000 (100.0%) |
| Mean codebook utilization | 100.00% |
| Level-0 prefix imbalance (max/median) | 1.40x |
| Level-0 prefix entropy | 4.55 / 4.58 bits (99.3%) |
| Initial -> Final MSE | 1.0000 -> 0.6566 (65.7% remaining) |
| Catalog coverage of ID space | 17.90% (2474/13824) |
| Unconstrained uniform invalid-ID rate | 83.60% |
| Unconstrained temp=0.7 invalid-ID rate | 78.40% |
| Trie-constrained invalid-ID rate | 0.00% |

## Per-Level Breakdown

| Level | Dead Codes | Utilization | Reconstruction MSE |
| --- | --- | --- | --- |
| 0 | 0/24 (0.0%) | 100.0% | 0.8582 |
| 1 | 0/24 (0.0%) | 100.0% | 0.7501 |
| 2 | 0/24 (0.0%) | 100.0% | 0.6566 |

## Score Breakdown

| Penalty Component | Deduction |
| --- | --- |
| `collision_penalty` | -10.52 |
| `dead_codes_penalty` | -0.00 |
| `imbalance_penalty` | -0.00 |
| `recon_mse_penalty` | -13.13 |
| `invalid_id_penalty` | -8.36 |

## Plain-English Findings

- High pre-suffix collision rate: 17.5% (526/3000 duplicate base IDs; max bucket size 6).
- Level-0 prefixes are well-balanced (max/median = 1.40x; entropy 4.55/4.58 bits).
- Reconstruction MSE dropped 34.3% across 3 levels (1.0000 -> 0.6566).
- Unconstrained decoding yields 83.6% invalid IDs (uniform) and 78.4% invalid IDs (temp=0.7); trie-constrained decoding yields 0.0% invalid IDs (catalog covers 17.90% of ID space).

## Dataset Provenance & Configuration

| Field | Value |
| --- | --- |
| Dataset | CLINC150, Larson et al. (2019), An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction |
| Authors repo | https://github.com/clinc/oos-eval/ |
| License | Creative Commons Attribution 3.0 Unported (CC BY 3.0) (https://github.com/clinc/oos-eval/blob/master/LICENSE) |
| Exact download URL | `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json` |
| Master revision (observed Dec 15, 2026) | `828f8093932c8fe6ca7936c3d2e52903b1c523de` |
| GitHub blob SHA (`data/data_full.json`) | `7a7b26c5f2dfbbf213f3e67d2dd0727e1af545aa` |
| UCI mirror / citation | CLINC150 [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5MP58 |
| Observed file size | `2,495,390` bytes (exact match) |
| Runtime SHA-256 | `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0` |
| Split / counts | `val` (3,000 utterances, 150 intents) |
| Embeddings | hashed TF-IDF (real text, NOT neural embeddings; blake2b signed hashing, corpus IDF, L2-normalized, word unigrams + bigrams, dim=64) |
| Tokenizer supervision | unsupervised (intent labels used only for provenance/counts) |
| Run config | `split=val`, `dim=64`, `bigrams=True`, `levels=3`, `codebook_size=24`, `max_iter=20`, `samples=500`, `temperature=0.7`, `seed=42` |
