# Preregistered Experiment E6 Protocol: CCE Metric Inflation vs. Catalog Collision Rate (Not Yet Run)

- **Status:** `PREREGISTERED — NOT RUN` (no experiment code executed, no outcome metrics generated or inspected)
- **Design Verdict:** **`GO` (strictly scoped as a CPU-small proxy-retrieval instrumentation check)** — conditioned on rejecting naive utterance-level CLINC150 retrieval designs (which are circular or ill-posed; see Section 2) and using the non-leaky intent-prototype catalog defined in Section 3.

---

## 1. Research Question & Related-Work Scope

### Research Question

On held-out CLINC150 `test` queries (`4,500` utterances) against a `train`-built 150-intent prototype catalog, does a stdlib-only, CPU-small residual-centroid SID predictor exhibit Collision-Corrected Evaluation (CCE) item-level vs. SID-level metric inflation (`ndcg_inflation_ratio@10`) that monotonically tracks catalog pre-suffix collision rate across a preregistered codebook-capacity sweep?

### Related-Work Boundaries (No Novelty Claim)

- **Zhang et al.** (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) already introduced Collision-Corrected Evaluation (CCE) and established that SID collisions inflate SID-level Hit@K / NDCG@K relative to item-level performance.
- **Allal et al.** (`arXiv:2610.08732`), **Chen et al.** (`arXiv:2609.24430`), **GRID** (`arXiv:2507.22224`), and **Semantic IDs Are Interfaces** (`arXiv:2612.01572`) already cover intrinsic diagnostic limits and SID stability/churn.
- **Scope of E6:** E6 makes **no novelty claim** and **no downstream retrieval quality claim**. It is a reproducible, CPU-small, stdlib-only replication and instrumentation check verifying how `sid-doctor`'s own `tokenizer.py`, `trie.py`, `decode.py`, and `evaluate.py` behave end-to-end across controlled collision regimes on a non-leaky real-text proxy task.
- **Why this is not purely tautological:** While CCE mathematically guarantees `item_metric <= sid_metric` (and `inflation_ratio == 1.0` when catalog collision rate is `0`), a non-oracle predictor's *observed* inflation ratio need not track catalog collision rate monotonically or steeply: a predictor could disproportionately hit singleton (low-collision) items while missing dense collision buckets, or its invalid/preceding predictions could alter expansion offsets `p` non-monotonically across capacities. E6 tests whether monotonic, substantial tracking actually holds under a concrete stdlib predictor and contrasts it with random-tokenizer, unconstrained, and query-blind baselines.

---

## 2. Leakage & Circularity Audit of Candidate CLINC150 Formulations

`sid_doctor.evaluate.evaluate_predictions` requires each `EvaluationQuery` to specify a single ground-truth `target` item ID present in the `SidCatalog`. Because CLINC150 (`data_full.json`) is an intent-classification dataset (`[utterance, intent]` pairs) rather than a user-item interaction log, candidate definitions of `(catalog items, held-out queries)` were audited before preregistration:

1. **Rejected — Utterance self-retrieval (`val` items as catalog, `val` utterances as queries, `target = self`):**
   - **Fatal flaw (circular / leaky):** The query vector is identical to the catalog item vector. Re-encoding a catalog vector with the same RK-Means centroids that assigned its SID makes retrieval trivial (`~100%` SID-Hit@1) and tests nothing about held-out query prediction.
2. **Rejected — Utterance-to-utterance pairing (`val` utterances as `N=3,000` catalog, `test` utterances as queries):**
   - **Fatal flaw (ill-posed or circular):** CLINC150 has no 1-to-1 relevance labels mapping a `test` utterance to a specific `val` utterance. Choosing `target = nearest val utterance in TF-IDF space` is circular (target defined by the same feature geometry as the predictor). Choosing `target = arbitrary 1-of-20 same-intent val utterance` marks 19 equally valid same-intent utterances as wrong and fragments same-intent mass across SIDs, risking near-zero `item_hit` and undefined (`None`) inflation ratios.
3. **Selected — Intent-prototype catalog (`N = 150` intents from `train`) + held-out `test` utterances (`4,500` queries):**
   - **Why it is non-leaky and non-circular:** Each of the 150 CLINC150 intents is a single catalog item represented by its `train`-split prototype vector (mean of 100 `train` utterances). Each held-out `test` utterance is a disjoint single-utterance query whose exact ground-truth `target` is its native CLINC150 intent label. Query vectors are never identical to catalog prototypes, and `test` data never enters IDF fitting, prototype construction, tokenizer fitting, or trie construction.
   - **Accepted tradeoff (documented honestly in Section 9):** Catalog size is small (`N = 150`) and catalog construction uses `train` intent labels (supervised prototypes), unlike unsupervised E1–E5.

---

## 3. Exact Data Splits, Provenance & Zero-Leakage Protocol

- **Dataset:** CLINC150 (`data_full.json`, Larson et al., 2019), source [clinc/oos-eval](https://github.com/clinc/oos-eval/), license **CC BY 3.0** (never bundled or redistributed; loaded strictly offline via `--offline` from `.cache/clinc150/data_full.json` or `--input PATH`).
  - Verified byte size: `2,495,390` bytes.
  - Verified SHA-256: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
- **Exact Split Partition:**
  - **`train` (`15,000` utterances; `150` intents × `100` utterances/intent) — Fit & Catalog Split ONLY:**
    1. Fit smooth corpus IDF strictly on `train` utterances using `sid_doctor.clinc150.tokenize_text(..., include_bigrams=True)` (word unigrams + bigrams):
       `idf_train(term) = log((1 + 15000) / (1 + df_train(term))) + 1.0`.
    2. Embed each `train` utterance into `dim = 64` using `blake2b` signed feature hashing (`_stable_hash_bucket_and_sign`) weighted by `tf * idf_train(term)`, then L2-normalize each utterance vector.
    3. Build the **`N = 150` catalog items** (`item_id = f"intent:{intent_name}"`, sorted lexicographically by `intent_name` for deterministic ordering): each catalog item's vector is the arithmetic mean of its `100` L2-normalized `train` utterance vectors, re-normalized to unit L2 norm.
    4. Fit all tokenizers (`RKMeansTokenizer`, `RandomCodeTokenizer`), build `PrefixTrie` instances, and compute collision-group sizes strictly on these `150` `train`-derived catalog vectors.
  - **`val` (`3,000` utterances; `150` intents × `20`) — UNUSED:** Kept untouched (no tuning, no overlap with E1/E2/E4/E5).
  - **`test` (`4,500` utterances; `150` intents × `30` utterances/intent) — Held-Out Evaluation Queries ONLY:**
    1. Embed each `test` utterance into `dim = 64` using the **`train`-frozen `idf_train` table** and identical `blake2b` signed hashing, then L2-normalize.
    2. **Deterministic OOV rule:** Terms absent from `train` receive weight `0.0` (ignored); if a `test` utterance has zero in-vocabulary tokens, its vector is `[0.0] * 64`.
    3. Query IDs: `clinc150_test_{idx:05d}` in `data_full.json["test"]` order (`0..4499`); ground-truth `target = f"intent:{row[1]}"`.
  - **`oos_train` (`100`), `oos_val` (`100`), `oos_test` (`1,000`) — EXCLUDED:** Out-of-scope utterances have no in-scope catalog target.
- **No-Leakage Invariant:** Zero `test` utterances, `test` term/document frequencies, or `test` labels are accessed during IDF fitting, catalog prototype construction, codebook fitting, trie construction, or baseline ranking.

---

## 4. Predictor Design, Codebook-Capacity Sweep, Seeds & Baselines

### Stdlib CPU-Small SID Predictor (Design Choice & Justification)

- **Tokenizer:** `RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, seed=s, balanced=False)` from `src/sid_doctor/tokenizer.py`, yielding base codes of length `L = 3` (no collision suffix, because E6 explicitly measures pre-suffix collision effects under CCE).
- **Predictor (`telescoping residual-centroid scorer` + `decode.py` beam search):**
  - Given a held-out query vector `q` (64-dim) and fitted RK-Means codebooks `C_0, C_1, C_2` (`C_l[c] in R^64`), at level `l` with prefix `prefix = (c_0, ..., c_{l-1})`:
    - Residual vector: `r_l = q - sum_{j=0}^{l-1} C_j[c_j]`.
    - Step score for candidate token `c in 0..K-1`:
      `score_fn(prefix)[c] = ||r_l||_2^2 - ||r_l - C_l[c]||_2^2` (step residual-energy reduction).
  - **Justification:** `decode.py` (`constrained_beam_search` / `unconstrained_beam_search`) sums step scores across levels `0..L-1`. Because this step score telescopes, the accumulated score of any complete code `(c_0, c_1, c_2)` is identically:
    `||q||_2^2 - ||q - (C_0[c_0] + C_1[c_1] + C_2[c_2])||_2^2`.
    Maximizing the summed score therefore **exactly minimizes squared Euclidean distance** between query `q` and the code's reconstructed vector, with zero learned parameters, zero hyperparameters to tune, deterministic tie-breaking via `decode.py`, and direct use of `PrefixTrie` and `decode.py` without modification.
  - **Beam parameters:** Fixed `beam_width = 16`, `num_results = 10` (matching max evaluation cutoff `K_eval = 10`). Note: for `K = 2` (`2^3 = 8` total codes), `beam_width = 16` is exact over all valid codes and returns up to `min(10, unique_catalog_sids) <= 8` predictions; `evaluate.py` natively handles `< K_eval` prediction lists.

### Codebook-Capacity Sweep & Seeds

- **Levels:** Fixed `L = 3`.
- **Codebook sizes (`K`):** `K in {2, 3, 4, 6, 8}` (`5` capacity points):
  - `K = 2`: `2^3 = 8` base IDs (`N/K^L = 18.75`, guaranteed collision rate `>= 0.9467`)
  - `K = 3`: `3^3 = 27` base IDs (`N/K^L = 5.56`, guaranteed collision rate `>= 0.8200`)
  - `K = 4`: `4^3 = 64` base IDs (`N/K^L = 2.34`, guaranteed collision rate `>= 0.5733`)
  - `K = 6`: `6^3 = 216` base IDs (`N/K^L = 0.69`, moderate collision regime)
  - `K = 8`: `8^3 = 512` base IDs (`N/K^L = 0.29`, low collision regime)
- **Seeds:** `seeds = [0, 1, 2, 3, 4]` (matching E1, E3, E4; `5 × 5 = 25` tokenizer fits per tokenizer family).

### Methods & Required Baselines

All 4 methods are evaluated across all `5` capacities `K in {2, 3, 4, 6, 8}` and all `5` seeds `0..4`:

1. **`rkmeans_constrained` (Primary):** `RKMeansTokenizer` + telescoping residual-centroid scorer + `constrained_beam_search(trie, score_fn, beam_width=16, num_results=10)`. Guarantees `invalid_prediction_rate == 0.0` by construction.
2. **`rkmeans_unconstrained` (Unconstrained Baseline):** Identical `RKMeansTokenizer` codebooks and `score_fn`, decoded with `unconstrained_beam_search(levels=3, codebook_size=K, score_fn, beam_width=16, num_results=10)`. Exposes invalid-SID rates (`invalid_prediction_rate@K`) and how invalid predictions affect CCE rank expansion.
3. **`random_constrained` (Random-Tokenizer Baseline):** `RandomCodeTokenizer(levels=3, codebook_size=K, seed=s)` on the same `150` catalog items. Because `RandomCodeTokenizer` produces no codebooks, construct empirical per-level centroids from the `train` catalog prototypes assigned each token `c` at level `l` (mean of residual vectors assigned `c`, or `[0.0]*64` if unused), then decode with the same telescoping scorer and `constrained_beam_search(trie, score_fn, beam_width=16, num_results=10)`. Contrasts semantically clustered RK-Means collisions against uniform random collisions at matched `(L, K)`.
4. **`majority_bucket` (Query-Blind Majority Baseline):** For each fitted `RKMeansTokenizer` catalog, rank all unique valid catalog SIDs by descending `train` collision-group size (`group_sizes[sid]`, ties broken by lexicographically smaller SID tuple) and emit the top-10 SIDs for every query regardless of query text. Verifies that `rkmeans_constrained` retrieves genuine query signal rather than merely predicting large collision buckets.

---

## 5. CCE Metrics & Evaluation Cutoffs

All predictions are evaluated via `sid_doctor.evaluate.evaluate_predictions(catalog, queries, ks=[1, 5, 10])`:

- **Cutoffs:** `ks = [1, 5, 10]` (primary hypothesis cutoff: **`K_eval = 10`**; secondary diagnostic cutoffs: `1, 5`).
- **Per-`(method, K, seed)` recorded metrics:**
  - Catalog collision diagnostics: `unique_catalog_sids`, `pre_suffix_collision_rate = (150 - unique_catalog_sids) / 150`, `colliding_target_query_rate`, `max_collision_group_size`, `mean_collision_group_size = 150 / unique_catalog_sids`.
  - CCE metrics at each `k in {1, 5, 10}`: `sid_hit`, `item_hit`, `hit_inflation_ratio`, `sid_ndcg`, `item_ndcg`, `ndcg_inflation_ratio`, `invalid_prediction_rate`, `duplicate_prediction_rate`.
  - Wall-clock runtime (`ms`) per stage (embed, tokenize, decode, evaluate).
- **Aggregation:** Mean, sample std, min, and max across the `5` seeds per `(method, K)`.

---

## 6. Preregistered Falsifiable Hypothesis & Falsification Criteria

### Primary Hypothesis (Fixed Prior to Any Run)

Evaluating `rkmeans_constrained` on CLINC150 `test` (`4,500` queries) at primary cutoff `K_eval = 10` across `K in {2, 3, 4, 6, 8}` and seeds `0..4`, **all three** conjuncts must hold:

1. **Non-trivial retrieval signal (non-degeneracy):** At the highest capacity (`K = 8, L = 3`), `rkmeans_constrained` achieves mean `item_hit@10 >= 0.25` **AND** exceeds `majority_bucket` mean `item_hit@10` by `>= 0.15`.
2. **Monotonic inflation tracking:** Across the 5 capacities `K in {2, 3, 4, 6, 8}`, `ndcg_inflation_ratio@10` is defined (non-`None`, i.e., `item_ndcg@10 > 0`) for every seed and capacity, **AND** the Spearman rank correlation `rho` between the 5 per-capacity means of `pre_suffix_collision_rate` and the 5 per-capacity means of `ndcg_inflation_ratio@10` is `>= 0.90`.
3. **Substantial inflation gap:** Mean `ndcg_inflation_ratio@10` at `K = 2` minus mean `ndcg_inflation_ratio@10` at `K = 8` is `>= 1.50`.

### What Result Would Falsify It

The hypothesis verdict is **`FALSIFIED`** if **any** of the three conjuncts fails:

| Failed Conjunct | What Falsification Shows |
| --- | --- |
| Conjunct 1 fails (`item_hit@10 < 0.25` or `< majority + 0.15` at `K=8`) | 64-dim hashed TF-IDF + zero-parameter residual-centroid beam search is too weak on single CLINC150 utterances to support a meaningful proxy retrieval signal; do not salvage by changing features or cutoffs. |
| Conjunct 2 fails (any `None` ratio or Spearman `rho < 0.90`) | Observed CCE inflation does not track catalog collision rate monotonically across the capacity sweep (e.g., predictor accuracy shifts selectively between singleton and colliding intents as `K` changes). |
| Conjunct 3 fails (`ratio(K=2) - ratio(K=8) < 1.50`) | Either low-capacity (`K=2`) SID-NDCG@10 fails to inflate substantially over item-NDCG@10, or high-capacity (`K=8`) still suffers heavy residual collisions, compressing the observable inflation swing below `1.50`. |

---

## 7. Runtime Estimate Grounded in E1–E5 Measured Runtimes

All estimates are calibrated directly from measured CPU runtimes on the same machine class recorded in `experiments/README.md`:

- **Measured baseline throughput (E1 & E3):**
  - E1 (`N = 3,000`, `dim = 64`, `L = 3`, `K = 24`, `max_iter = 20`, 5 seeds): RK-Means took `105.6 s` (`~21.1 s/seed`); E3 (`N = 3,080`) took `109.5 s` (`~21.9 s/seed`).
  - At `<= 3,000 * 24 * 3 * 20 = 4.32M` 64-dim `_sq_dist` calls in `21.1 s`, pure-Python throughput is **`~205,000` 64-dim `_sq_dist` calls/sec**.
- **Projected E6 stage runtimes:**
  1. **Hashed TF-IDF (`15,000` `train` + `4,500` `test`, `dim = 64`):** `6.5×` E1's `3,000` utterances (`< 0.5 s` in E1) -> **`~2–5 s`**.
  2. **Tokenization (`N = 150`, `L = 3`, `K in {2, 3, 4, 6, 8}`, `sum_K = 23`, 5 seeds):** Scaling E1's `21.1 s/seed` by `(150 / 3000) * (23 / 24) = 0.048` gives `~1.0 s/seed` -> **`~5–15 s`** across all 25 RK-Means fits (and `< 0.1 s` for `random`).
  3. **Beam-search decoding (`4,500` queries, `beam_width = 16`, `L = 3`, `K in {2, 3, 4, 6, 8}`):**
     - Per query across `L = 3` levels: at most `K + 16*K + 16*K = 33*K` centroid distance evaluations (`33 * 23 = 759` per query summed across all 5 `K` values; `4,500 * 759 ≈ 3.42M` `_sq_dist` calls per seed per beam-search method).
     - At `~205k` `_sq_dist` calls/sec, one seed across all 5 `K` values takes `~17 s`; `5` seeds take `~85 s` per beam-search method.
     - Across the 3 beam-search methods (`rkmeans_constrained`, `rkmeans_unconstrained`, `random_constrained`): `3 × 85 s ≈` **`~255 s` (`~4.3 min`)**.
  4. **`majority_bucket` + `evaluate_predictions` (`4,500` queries × 25 configs × 4 methods):** **`~5–15 s`**.
- **Total estimated CPU wall-clock runtime:** **`~270–360 s` (`~4.5–6.0 minutes`)** — comfortably below E2 (`619.9 s`), E4 (`792.8 s`), and E5 (`1,117.9 s`).

---

## 8. Stopping Rules

1. **Pre-run integrity abort:** Abort before any tokenization or evaluation (reporting no results) if CLINC150 `data_full.json` fails byte-count (`2,495,390`) or SHA-256 (`36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`) checks, or if `train`/`test` split counts deviate from `15,000`/`4,500` (`150` intents each).
2. **Decoder-invariant abort:** Abort as a code bug (not an experimental result) if any `rkmeans_constrained` or `random_constrained` run reports `invalid_prediction_rate > 0.0` or `duplicate_prediction_rate > 0.0`.
3. **Wall-clock cap:** Abort and record `TIMED_OUT` if total CPU wall-clock exceeds `1,200 s` (`20 minutes`, `~3.3–4.4×` the grounded estimate).
4. **No adaptive stopping / no post-hoc editing:** Once started, run all 5 capacities × 5 seeds × 4 methods to completion. Do not drop seeds, alter `K`, change `beam_width`, switch `dim`, or move numeric thresholds after observing any partial or full output.
5. **Degeneracy rule:** If `item_ndcg@10 == 0.0` on any seed/capacity for `rkmeans_constrained` (yielding `ndcg_inflation_ratio = None`), record the verdict as `FALSIFIED` without substituting cutoffs or predictors.

---

## 9. Honest Limitations

- **Hashed TF-IDF, not neural embeddings:** 64-dim signed hashed TF-IDF bag-of-n-grams vectors are sparse and lexically brittle compared to dense pretrained neural embeddings.
- **Not a trained seq2seq retriever:** The predictor is a zero-parameter residual-centroid scorer paired with stdlib beam search over RK-Means codebooks. It does not train an autoregressive sequence-to-sequence model, cross-attention, or ranking loss, and its behavior should not be equated with learned generative recommenders (e.g., TIGER / RQ-VAE + Transformer).
- **Small, supervised proxy catalog (`N = 150`):** Catalog items are 150 CLINC150 intent centroids constructed using `train` intent labels — orders of magnitude smaller than real recommendation catalogs (`10^4–10^7` items) and distinct from unsupervised item-embedding catalogs.
- **Single corpus & single embedding geometry:** Only CLINC150 (`dim = 64`, `L = 3`) is tested here.
- **No downstream retrieval quality claim:** E6 measures CCE metric-inflation mechanics on a controlled proxy task; it makes **no** claim about downstream Recall@K, NDCG@K, or MRR@K of any real model or tokenizer.
- **No novelty claim:** Collision-driven SID-vs-item metric inflation is already established by Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E6 is strictly a CPU-small replication and instrumentation check.
