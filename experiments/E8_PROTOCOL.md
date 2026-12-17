# Preregistered Experiment E8 Protocol: Train-Only Collaborative Embeddings vs. Description-Only Embeddings Under RK-Means SID Quantization (Not Yet Run)

- **Status:** `PREREGISTERED — NOT RUN` (preregistered prior to any E8 code, collaborative vector computation, or outcome metrics; no dataset contents inspected and no E8 statistics computed)
- **Preregistration Governance:** All design choices, vector construction rules, hyperparameters, abort checks, and hypothesis thresholds below are fixed before any E8 code is written or executed. No design or threshold changes are permitted after any outcome is observed. Any implementation bug fix that does not alter the preregistered design must be explicitly logged alongside the results. Negative results will be reported honestly.

---

## 1. Research Question & Related-Work Scope

### Research Question

In E7, description-only embeddings (`all-MiniLM-L6-v2`, `384`-dim) on UCI Online Retail II yielded `exact_cosine` `item_hit@10 = 0.202` and RK-Means `K=24, L=3` per-query context-excluded CCE `item_hit@10 = 0.06423583268583268` (falsifying E7's `>= 50%` retention hypothesis at `31.8%` retention).

**E8 Question:** On the identical UCI Online Retail II temporal split, train-only catalog, and `500` held-out test basket queries, does a train-only collaborative signal (incidence-matrix eigendecomposition, `128`-dim) improve **both** exact retrieval (`exact_cosine` `item_hit@10`) **and** quantized SID retrieval (RK-Means `K=24, L=3` mean CCE `item_hit@10`) relative to E7's description-only pipeline?

### Scope & Related-Work Boundaries (No Novelty Claim)

- **No novelty claim:** Collision-Corrected Evaluation (CCE) is defined by Zhang et al. (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) and implemented in `sid_doctor.evaluate`.
- **No general downstream claim:** E8 compares one fixed train-only collaborative embedding pipeline (`128`-dim) against E7's fixed description-only embedding pipeline (`384`-dim) under RK-Means SID quantization and a zero-parameter residual-centroid beam scorer on one historical UK wholesale corpus. It is not a trained seq2seq generative recommender benchmark and supports no general downstream retrieval or recommendation quality claim.

---

## 2. Dataset Provenance & Integrity Verification (Identical to E7)

- **Dataset:** UCI Online Retail II — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>.
- **License & Citation:** UCI dataset page states **CC BY 4.0** (`1,067,371` instances; UK online retail transactions `01/12/2009–09/12/2011`). Always cite Chen (2012) / UCI (`10.24432/C5CG6D`) and CC BY 4.0.
- **Storage & Redistribution:** Never bundled or redistributed in the repository. Dataset archives and cached collaborative vector `.npy` files live only in gitignored `.cache/`. Source archive URL: <https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip>.
- **Pre-Verified Source Integrity Targets (copied from E7 protocol and `experiments/results/e7_online_retail_ii.json`; verified before any modeling or evaluation):**
  - Zip archive (`online+retail+ii.zip`): `45,622,418` bytes; SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`.
  - Contained workbook (`online_retail_II.xlsx`): `45,622,278` bytes (uncompressed); SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.

---

## 3. Temporal Split, Cleaning Rules, Catalog & Query Selection (Identical to E7)

The E8 implementation must reuse `experiments/run_e7.py` cleaning, temporal split, catalog construction, query selection, and per-query context-excluded CCE code paths wherever possible.

### Cleaning, Split & Catalog Rules (Unchanged From E7)

- **Workbook parsing & header aliases:** Read all worksheets of `online_retail_II.xlsx` in workbook order (`Year 2009-2010`, `Year 2010-2011`) with the exact E7 case-insensitive stripped column aliases (`Invoice ID`, `Stock Code`, `Description`, `Quantity`, `Invoice Date`, `Unit Price`, and unused `Customer ID`). Missing any required column is a hard parse error.
- **Row-level cleaning:** Retain a row iff all five E7 filters pass: valid timestamp (`InvoiceDate`), non-cancellation non-empty `invoice_id` not starting with `C`/`c`, finite `Quantity > 0`, finite `price > 0`, and valid ASCII alphanumeric `stock_code = raw_stock_code.strip().upper()` starting with a digit. Normalize `Description` as `" ".join(raw_desc.split())`.
- **Temporal split & deduplication:**
  - Train split: cleaned rows with `InvoiceDate < 2011-10-01 00:00:00`.
  - Test split: cleaned rows with `InvoiceDate >= 2011-10-01 00:00:00`.
  - Deduplicate within each split to distinct `(invoice_id, stock_code)` pairs; exclude any cross-boundary `invoice_id` from test query eligibility.
- **Train-only catalog:** Keep all `stock_code` values appearing in `>= 5` distinct cleaned train invoices **and** having at least one cleaned train row with a non-empty normalized `Description`. Sort catalog items ascending lexicographically by `stock_code` (`item_id = stock_code`). (Although collaborative vectors do not use description text, retaining the identical E7 non-empty-train-description filter guarantees the exact same catalog items.)
- **Held-out test query selection:** Take all distinct non-cross-boundary test `invoice_id`s whose set of distinct catalog `stock_code`s has size `3 <= n_items <= 10`, sort ascending by lowercase hex `SHA-256(invoice_id.encode("utf-8")).hexdigest()`, and take the first `500`. For each selected invoice, sort its catalog items ascending lexicographically (`items`), set `target_idx = int(SHA-256((invoice_id + ":target").encode("utf-8")).hexdigest(), 16) % n_items`, `target = items[target_idx]`, and `context = [item for item in items if item != target]`.

### Exact E7 Alignment Targets (Mandatory Abort Checks)

Reproduced cleaning, catalog, and query counts must match `experiments/results/e7_online_retail_ii.json` **exactly**, or E8 must abort before any modeling:

- `n_catalog == 4230`
- `n_eligible_test_invoices == 1437`
- `n_queries_selected == 500`
- `catalog_fingerprint_sha256 == "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"`

Because `experiments/run_e7.py`'s `compute_catalog_fingerprint` hashes the sorted catalog stock codes, canonical train descriptions, `model_onnx_sha256`, `tokenizer_json_sha256`, and `max_seq_length`, E8 reproduces `catalog_fingerprint_sha256` using the E7 JSON constants `model_onnx_sha256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"`, `tokenizer_json_sha256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"`, and `max_seq_length = 256` solely for this alignment check—without downloading or using the text model or incorporating descriptions into collaborative vectors.

### Zero-Leakage Invariant

Test data never enters catalog membership, collaborative incidence matrices or eigenvectors, tokenizer fitting, prefix-trie construction, or train popularity. Within each test query, `target` never contributes to the query vector `q`.

---

## 4. Train-Only Collaborative Item Vectors

Collaborative vectors are built strictly from cleaned **train** invoice–item co-occurrence among catalog items. No description text, unit price, quantity, or customer ID enters the vectors.

1. **Incidence matrix `X` (`float64`):**
   - Rows correspond to the `N_catalog = 4,230` catalog items in ascending lexicographical `stock_code` order.
   - Columns correspond to all distinct cleaned train invoices that contain at least one catalog item (`m_j >= 1`, where `m_j` is the number of distinct catalog items in train invoice `j`).
   - Entry definition:
     `X[i, j] = 1.0 / sqrt(m_j)` if catalog item `i` appears in train invoice `j`, else `0.0`.
2. **Gram matrix `G` (`float64`):**
   - Compute `G = X @ X.T` in `float64` (symmetric `N_catalog x N_catalog` matrix).
   - Record `total_gram_trace = trace(G)` (`float64`).
3. **Symmetric eigendecomposition (`float64`):**
   - Compute the symmetric eigendecomposition of `G` in `float64` and order eigenvalues descending: `lambda_0 >= lambda_1 >= ... >= lambda_{N_catalog - 1}`.
   - Select the top `d = 128` eigenpairs `(lambda_r, u_r)` for `r = 0, ..., 127`.
   - Clip any negative eigenvalues at `0.0`: `lambda_r_clipped = max(lambda_r, 0.0)`.
   - **Sign canonicalization per eigenvector:** For each eigenvector `u_r`, find the index `p = argmax_i |u_r[i]|` (breaking exact magnitude ties by smallest row index `i`); if `u_r[p] < 0.0`, replace `u_r` with `-u_r`.
   - Construct unnormalized `N_catalog x 128` item vectors by scaling each canonicalized eigenvector by the square root of its clipped eigenvalue: `E_raw[:, r] = u_r * sqrt(lambda_r_clipped)`.
4. **Pre-normalization validation & L2 normalization:**
   - **Abort** if any row of `E_raw` has zero L2 norm (`||E_raw[i]||_2 == 0.0`) or contains any non-finite value (`NaN` or `Inf`) before normalization.
   - L2-normalize each row in `float64`: `E_unit[i] = E_raw[i] / ||E_raw[i]||_2`.
5. **`float32` caching & single-source downstream use:**
   - Cast `E_unit` to `float32`, verify all values are finite and unit-normalized within tolerance (`max_abs_norm_error <= 0.001`), and save as a `.npy` file in gitignored `.cache/` with its byte size, shape (`[4230, 128]`), dtype (`float32`), L2-norm diagnostics, and SHA-256 recorded in the results JSON.
   - Load and use these exact cached `float32` vectors for **all** downstream steps (query vectors, `exact_cosine`, RK-Means tokenization, and trie-constrained beam decoding).
6. **Eigenvalue summary (recorded in results JSON):**
   - Top eigenvalue (`lambda_0`), 128th eigenvalue (`lambda_127`), clipped top-128 eigenvalue sum, `total_gram_trace`, and `captured_trace_fraction = sum_{r=0}^{127} lambda_r_clipped / total_gram_trace`.
7. **Dependency isolation:**
   - Optional `numpy` is used only inside an isolated gitignored `.venv` for collaborative matrix construction and caching. Core `sid_doctor` remains strictly stdlib-only and untouched; dataset archives and `.npy` vectors are never bundled in the repository.

---

## 5. Query Vector & Methods

### Query Vector Construction

For each of the `500` selected test queries, compute the arithmetic mean of the `context` items' `float32` collaborative catalog vectors (`128`-dim, accumulated in `float64` and normalized in `float64` to unit L2 norm): `q = mean_vec / ||mean_vec||_2`.

- **Zero-norm query abort:** If `||mean_vec||_2 == 0.0` (or non-finite) for any selected query, **abort** immediately.

### Methods Executed in E8 (Fixed Hyperparameters, Identical to E7)

1. **`collab_exact_cosine` (Collaborative Exact Cosine Retrieval):**
   - For each query `q`, compute exact `float64` cosine similarity `dot(q, e_i)` against every catalog item `i not in context` (using the cached `float32` collaborative vectors).
   - Rank descending by similarity; break ties by ascending lexicographical `stock_code`.
   - Emit top `10` item IDs.
2. **`collab_rkmeans_constrained` (Collaborative RK-Means SID Quantization + Trie-Constrained Beam Search):**
   - Tokenizer: `sid_doctor.tokenizer.RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, seed=s, balanced=False)` fitted on the `4,230` cached `float32` collaborative vectors (`base_codes` of length `L = 3`, no collision suffix).
   - Fixed grid: `K in {12, 24}` × `seeds = [0, 1, 2]` (`6` fits total; `K=12` has `1,728` base IDs, `K=24` has `13,824` base IDs).
   - Build `sid_doctor.trie.PrefixTrie` from the `4,230` catalog `base_codes`.
   - Decode each query `q` with `sid_doctor.decode.constrained_beam_search(trie, score_fn, beam_width=16, num_results=10)` using the zero-parameter telescoping residual-centroid scorer (`r_l = q - sum_{j=0}^{l-1} C_j[c_j]`, `score_fn(prefix)[c] = ||r_l||_2^2 - ||r_l - C_l[c]||_2^2`).
   - Emit the `10` predicted SIDs unchanged (no context-dependent re-decoding or filtering).

### Reused E7 Reference Baselines (Not Rerun)

E7 description-embedding results (`exact_cosine`, `rkmeans_constrained` for `K=12` and `K=24`) and `train_popularity` results are **reused directly** from `experiments/results/e7_online_retail_ii.json` for comparison, are **not rerun**, and must be explicitly labeled as `reused_from_e7` in the E8 results JSON and any reporting tables:

- E7 `exact_cosine` `item_hit@10`: `0.202` (`item_ndcg@10`: `0.1232256154845105`)
- E7 `rkmeans_constrained` `K=24` mean CCE `item_hit@10`: `0.06423583268583268` (`std`: `0.002363014627710704`)
- E7 `rkmeans_constrained` `K=12` mean CCE `item_hit@10`: `0.05642458994364996` (`std`: `0.007429189318738665`)
- E7 `train_popularity` `item_hit@10`: `0.038` (`item_ndcg@10`: `0.021062912212672466`)

---

## 6. Evaluation Protocol & Required Recorded Artifacts

### Evaluation Rules (Identical to E7)

- **Cutoffs:** `ks = [5, 10]`; **primary cutoff: `k = 10`**.
- **Exact baseline (`collab_exact_cosine`):** Standard single-target `item_hit@k` and `item_ndcg@k` averaged across the `500` queries (with `context(q_i)` excluded from candidates).
- **RK-Means per-query context-excluded CCE (`collab_rkmeans_constrained`):**
  - For each query `q_i`, remove `context(q_i)` from the global `SidCatalog` to form `C_excl(q_i)`, and evaluate `q_i`'s unchanged `10` SID predictions under `sid_doctor.evaluate.evaluate_predictions` (or exact equivalent per-query CCE scoring reused from `run_e7.py`).
  - Predicted SIDs whose catalog members all belong to `context(q_i)` have `group_sizes_excl[sid] == 0` and count as invalid under CCE.
  - Aggregate across all `500` queries per seed and summarize across seeds `{0, 1, 2}` (`mean`, `std` with `ddof=1`, `min`, `max`, `range`).

### Required Output JSON & Privacy/Aggregation Rules

Write aggregate-only results to `experiments/results/e8_online_retail_ii_collab.json` (or designated `experiments/results/e8_*.json` path):

- **Aggregate-only:** The JSON must contain **no** item IDs (`StockCode`), invoice IDs, item descriptions, or per-query rows.
- **Required fields:**
  - Full configuration, provenance, and E7 reference metadata (including E7 JSON path/SHA-256 and `reused_from_e7` labels).
  - Integrity hashes: dataset zip and workbook byte sizes and SHA-256s; `catalog_fingerprint_sha256`; cached collaborative `.npy` filename, byte size, shape, dtype, norm error, and SHA-256.
  - Cleaning/split verification counts confirming exact match to E7 (`n_catalog=4230`, `n_eligible=1437`, `n_queries=500`, plus number of train invoices entering `X`).
  - Collaborative eigenvalue summary (top eigenvalue, 128th eigenvalue, clipped top-128 sum, total Gram trace, fraction of Gram trace captured).
  - Per-seed and seed-aggregate metrics (`item_hit`, `item_ndcg`, `sid_hit`, `sid_ndcg`, `hit_inflation_ratio`, `ndcg_inflation_ratio`, `invalid_prediction_rate`, `duplicate_prediction_rate`) at `k=5` and `k=10`.
  - Collision diagnostics (`unique_catalog_sids`, `pre_suffix_collision_rate`, `max_collision_group_size`, `mean_collision_group_size`, `colliding_target_query_rate`).
  - Stage runtimes (`ms`): parse/clean, collaborative vector construction/cache, exact cosine, tokenize, decode, evaluate, total.
  - Hypothesis verdict and bug-fix log (empty list if none).

### Pre-Execution Testing Requirement

Unit and integration tests covering collaborative incidence/Gram/eigendecomposition construction, sign canonicalization, eigenvalue clipping, zero-norm/non-finite aborts, zero-norm query abort, E7 count/fingerprint mismatch aborts, and end-to-end CCE evaluation on synthetic data must be written and pass **before** running E8 on the real UCI Online Retail II dataset.

---

## 7. Primary Hypothesis, Falsification & Abort Rules

### Primary Hypothesis (Fixed Prior to Any Code or Run)

Let:
- `H_collab_exact` = `collab_exact_cosine` `item_hit@10` on the `500` test queries,
- `H_collab_rk24` = mean across seeds `{0, 1, 2}` of `collab_rkmeans_constrained` (`K=24, L=3`) per-query context-excluded CCE `item_hit@10`.

Let the fixed E7 description-only reference values from `experiments/results/e7_online_retail_ii.json` be:
- `H_e7_exact = 0.202`
- `H_e7_rk24 = 0.06423583268583268`

The preregistered primary hypothesis holds iff **both** conditions are satisfied:

1. `H_collab_exact > 0.202`, **AND**
2. `H_collab_rk24 > 0.06423583268583268`.

### Falsification Rule

- Verdict is **`FALSIFIED`** if **either** condition (1) or condition (2) fails (including equality).
- Verdict is **`SUPPORTED`** iff both strict inequalities hold.
- **No secondary preregistered winners:** Retention ratio vs. collaborative exact (`H_collab_rk24 / H_collab_exact`), `K=12` results, `k=5` results, NDCG (`item_ndcg`, `sid_ndcg`), SID-level metrics (`sid_hit`), inflation ratios (`hit_inflation_ratio`, `ndcg_inflation_ratio`), and collision diagnostics are **descriptive only** — no preregistered hypothesis or winner claim is made beyond the primary hypothesis above.

### Mandatory Abort Rules (No Outcome Claim Reported)

1. **Source integrity abort:** Abort before modeling if `online+retail+ii.zip` size != `45,622,418`, zip SHA-256 != `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`, `online_retail_II.xlsx` size != `45,622,278`, or `online_retail_II.xlsx` SHA-256 != `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.
2. **E7 alignment abort:** Abort before modeling if reproduced `n_catalog != 4230`, `n_eligible_test_invoices != 1437`, `n_queries_selected != 500`, or `catalog_fingerprint_sha256 != "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"`.
3. **Collaborative vector abort:** Abort if any row of `E_raw` is zero-norm or non-finite before normalization, or if cached `float32` vectors fail finiteness or L2-norm tolerance (`max_abs_norm_error > 0.001`).
4. **Query vector abort:** Abort if any selected query produces a zero-norm or non-finite mean collaborative query vector.
5. **Decoder bug abort:** Abort as a code bug if `constrained_beam_search` produces `duplicate_prediction_rate > 0.0`.

---

## 8. Prominent Limitations

- **Zero-parameter scorer, not a trained seq2seq or generative recommender:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.
- **Single UK wholesale corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (`2009–2011`); results do not generalize across domains, catalogs, or interaction regimes.
- **Basket proxy with hashed target:** Holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction.
- **Small evaluation scale (`500` queries, `3` seeds):** Evaluation is capped at `500` held-out test invoices and `3` RK-Means seeds, limiting statistical precision for small differences.
- **One untuned collaborative recipe:** The collaborative vectors use a single fixed normalized incidence-matrix eigendecomposition recipe (`128`-dim, `1/sqrt(m_j)` weighting) with no tuning or hyperparameter search after seeing outcomes.
- **Unmatched vector dimension vs. E7 (`128` vs. `384`):** Collaborative vectors have `128` dimensions whereas E7's `all-MiniLM-L6-v2` description vectors have `384` dimensions. E8 therefore compares two complete pipelines rather than isolating collaborative vs. text signal at matched dimensionality.
- **CCE uniform-within-collision-group assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E8 makes no novelty claim and no general downstream recommendation quality claim.
