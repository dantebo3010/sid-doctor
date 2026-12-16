# sid-doctor Report Card

**Health Score:** **81.7 / 100** (Grade **B**)

- **Source:** `synthetic`
- **Catalog:** 300 items | 3 levels | codebook size 12 (ID space: 1,728)
- **Runtime:** 175.72 ms (CPU-only, Python stdlib)

## Summary Metrics

| Metric | Value |
| --- | --- |
| Collision rate (before suffix) | 10.67% (32/300 duplicates; max bucket 3) |
| Unique full IDs (with suffix) | 300/300 (100.0%) |
| Mean codebook utilization | 100.00% |
| Level-0 prefix imbalance (max/median) | 2.04x |
| Level-0 prefix entropy | 3.36 / 3.58 bits (93.8%) |
| Initial -> Final MSE | 25.3763 -> 1.6016 (6.3% remaining) |
| Catalog coverage of ID space | 15.51% (268/1728) |
| Unconstrained uniform invalid-ID rate | 84.60% |
| Unconstrained temp=0.7 invalid-ID rate | 69.20% |
| Trie-constrained invalid-ID rate | 0.00% |

## Per-Level Breakdown

| Level | Dead Codes | Utilization | Reconstruction MSE |
| --- | --- | --- | --- |
| 0 | 0/12 (0.0%) | 100.0% | 2.9881 |
| 1 | 0/12 (0.0%) | 100.0% | 2.2205 |
| 2 | 0/12 (0.0%) | 100.0% | 1.6016 |

## Score Breakdown

| Penalty Component | Deduction |
| --- | --- |
| `collision_penalty` | -6.40 |
| `dead_codes_penalty` | -0.00 |
| `imbalance_penalty` | -2.16 |
| `recon_mse_penalty` | -1.26 |
| `invalid_id_penalty` | -8.46 |

## Plain-English Findings

- High pre-suffix collision rate: 10.7% (32/300 duplicate base IDs; max bucket size 3).
- Level-0 prefixes are imbalanced (max/median = 2.04x; entropy 3.36/3.58 bits).
- Reconstruction MSE dropped 93.7% across 3 levels (25.3763 -> 1.6016).
- Unconstrained decoding yields 84.6% invalid IDs (uniform) and 69.2% invalid IDs (temp=0.7); trie-constrained decoding yields 0.0% invalid IDs (catalog covers 15.51% of ID space).
