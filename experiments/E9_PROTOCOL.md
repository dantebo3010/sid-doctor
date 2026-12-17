# Preregistered Experiment E9 Protocol: Equal-Energy Hybrid Text + Collaborative Embeddings Under RK-Means SID Quantization (Not Yet Run)

- **Status:** `PREREGISTERED — NOT RUN` (preregistered prior to any E9 code, hybrid vector computation, or outcome metrics; no E9 experiment has been executed and no E9 test outcomes have been inspected)
- **Preregistration Governance:** All design choices, hybrid vector construction rules, hyperparameters, abort checks, and hypothesis thresholds below are fixed before any E9 code is written or executed. No design, recipe, or threshold changes are permitted after any outcome is observed. Any implementation bug fix that does not alter the preregistered design must be explicitly logged alongside the results (`bug_fix_log`). Negative results will be reported honestly.

---

## 1. Research Question & Related-Work Scope

### Research Question

On UCI Online Retail II (identical temporal split, train-only catalog, and `500` held-out basket queries):
- E7 description-only embeddings (`all-MiniLM-L6-v2`, `384`-dim) achieved the higher exact cosine retrieval baseline (`exact_cosine` `item_hit@10 = 0.202`), but lower quantized SID retrieval (RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10 = 0.06423583268583268`).
- E8 train-only collaborative vectors (`128`-dim) achieved lower exact cosine retrieval (`collab_exact_cosine` `item_hit@10 = 0.198`), but higher quantized SID retrieval (RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10 = 0.12333745175205219`).

**E9 Question:** On the identical UCI Online Retail II temporal split, train-only catalog, and `500` held-out queries as E7/E8, does an equal-energy hybrid of E7 description text embeddings (`384`-dim) and E8 train-only collaborative vectors (`128`-dim) beat the best committed single-signal pipeline on **both** exact retrieval (`exact_cosine` `item_hit@10`) **and** quantized SID retrieval (RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10`)?

### Scope & Related-Work Boundaries (No Novelty Claim)

- **No novelty claim:** Collision-Corrected Evaluation (CCE) is defined by Zhang et al. (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) and implemented in `sid_doctor.evaluate`.
- **No general downstream claim:** E9 evaluates one fixed, untuned, equal-energy concatenation of E7's description-only embeddings (`384`-dim) and E8's train-only collaborative vectors (`128`-dim) under RK-Means SID quantization and a zero-parameter residual-centroid beam scorer on one historical UK wholesale corpus. It is not a trained seq2seq generative recommender benchmark and supports no general downstream retrieval or recommendation quality claim.

---

## 2. Dataset Provenance & Integrity Verification (Identical to E7/E8)

- **Dataset:** UCI Online Retail II — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>.
- **License & Citation:** UCI dataset page states **CC BY 4.0** (`1,067,371` instances; UK online retail transactions `01/12/2009–09/12/2011`). Always cite Chen (2012) / UCI (`10.24432/C5CG6D`) and CC BY 4.0.
- **Storage & Redistribution:** Never bundled or redistributed in the repository. Dataset archives and cached `.npy` vector artifacts live only in gitignored `.cache/` (default directory `.cache/online_retail_ii/`). Source archive URL: <https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip>.
- **Pre-Verified Source Integrity Targets (copied from E7/E8 protocols and committed JSONs; verified before any modeling or evaluation):**
  - Zip archive (`.cache/online_retail_ii/online_retail_ii.zip`, downloaded from `online+retail+ii.zip`): `45,622,418` bytes; SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`.
  - Contained workbook (`online_retail_II.xlsx`): `45,622,278` bytes (uncompressed); SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.
- **Pinned E4/E7 Description Embedding Model Artifacts (in gitignored `.cache/e4_minilm/`, required if E7 embeddings must be recomputed):**
  - Model: [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`Apache-2.0`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-dim mean-token pooling + L2 normalization, `max_seq_length=256`, ONNX `CPUExecutionProvider`).
  - `model.onnx`: `90,405,214` bytes; SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`.
  - `tokenizer.json`: `466,247` bytes; SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`.

---

## 3. Temporal Split, Cleaning Rules, Catalog & Query Selection (Identical to E7/E8)

The E9 implementation must reuse `experiments/run_e7.py` and `experiments/run_e8.py` cleaning, temporal split, catalog construction, query selection, exact cosine, residual-centroid beam scoring, and per-query context-excluded CCE code paths.

### Cleaning, Split, Catalog & Query Rules (Unchanged From E7/E8)

- **Workbook parsing & header aliases:** Read all worksheets of `online_retail_II.xlsx` in workbook order (`Year 2009-2010`, `Year 2010-2011`) with the exact E7 case-insensitive stripped column aliases (`Invoice ID`, `Stock Code`, `Description`, `Quantity`, `Invoice Date`, `Unit Price`, and unused `Customer ID`). Missing any required column is a hard parse error.
- **Row-level cleaning:** Retain a row iff all five E7 filters pass: valid timestamp (`InvoiceDate`), non-cancellation non-empty `invoice_id` not starting with `C`/`c`, finite `Quantity > 0`, finite `price > 0`, and valid ASCII alphanumeric `stock_code = raw_stock_code.strip().upper()` starting with a digit. Normalize `Description` as `" ".join(raw_desc.split())`.
- **Temporal split & deduplication:**
  - Train split: cleaned rows with `InvoiceDate < 2011-10-01 00:00:00`.
  - Test split: cleaned rows with `InvoiceDate >= 2011-10-01 00:00:00`.
  - Deduplicate within each split to distinct `(invoice_id, stock_code)` pairs; exclude any cross-boundary `invoice_id` from test query eligibility.
- **Train-only catalog:** Keep all `stock_code` values appearing in `>= 5` distinct cleaned train invoices **and** having at least one cleaned train row with a non-empty normalized `Description`. For each kept `stock_code`, select its modal train description (breaking frequency ties by lexicographically smallest string). Sort catalog items ascending lexicographically by `stock_code` (`item_id = stock_code`).
- **Held-out test query selection:** Take all distinct non-cross-boundary test `invoice_id`s whose set of distinct catalog `stock_code`s has size `3 <= n_items <= 10`, sort ascending by lowercase hex `SHA-256(invoice_id.encode("utf-8")).hexdigest()`, and take the first `500`. For each selected invoice, sort its catalog items ascending lexicographically (`items`), set `target_idx = int(SHA-256((invoice_id + ":target").encode("utf-8")).hexdigest(), 16) % n_items`, `target = items[target_idx]`, and `context = [item for item in items if item != target]`.

### Exact E7/E8 Alignment Targets (Mandatory Abort Checks)

Reproduced cleaning, catalog, incidence, and query counts/fingerprints must match committed E7 (`experiments/results/e7_online_retail_ii.json`) and E8 (`experiments/results/e8_online_retail_ii_collab.json`) **exactly**, or E9 must abort before any modeling:

- `n_catalog == 4230`
- `n_eligible_test_invoices == 1437`
- `n_queries_selected == 500`
- `train_invoices_in_incidence == 33930`
- `catalog_fingerprint_sha256 == "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"` (reproduced via `run_e7.compute_catalog_fingerprint` with `model_onnx_sha256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"`, `tokenizer_json_sha256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"`, `max_seq_length = 256`)
- `collab_fingerprint_sha256 == "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"` (reproduced via `run_e8.compute_collab_fingerprint` with `embedding_dim = 128`)

### Zero-Leakage Invariant

Test data never enters catalog membership, modal descriptions, E7 description embeddings, E8 collaborative incidence/Gram matrices or eigenvectors, E9 hybrid vectors, tokenizer fitting, or prefix-trie construction. No learned weights or tuning are used anywhere in E9. Within each test query, `target` never contributes to the query vector `q`.

---

## 4. Input Blocks & Equal-Energy Hybrid Vector Construction

### Source Block Provenance, Cache Reuse & Recomputation Policy

E9 combines the exact E7 text embedding block (`4,230 x 384`) and E8 train-only collaborative vector block (`4,230 x 128`) in identical ascending lexicographical `stock_code` catalog order:

1. **Text block `T` (`4,230 x 384`, `float32`):**
   - Expected cache path: `.cache/online_retail_ii/e7_catalog_minilm_l6_v2.npy` (sidecar `.cache/online_retail_ii/e7_catalog_minilm_l6_v2.meta.json`).
   - Committed E7 metadata (`experiments/results/e7_online_retail_ii.json`): `6,497,408` bytes, shape `[4230, 384]`, dtype `float32`, `catalog_fingerprint_sha256 = "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"`, SHA-256 `62ad66dc0f9b4fc174eef814450b5a387ef55185e5ba309cd2d06e90e72e4389`.
   - Reuse the cached `.npy` if present and its sidecar `catalog_fingerprint_sha256`, shape, dtype, byte size, and SHA-256 match the committed E7 values. If the cache file is absent locally, recompute via the identical `experiments/run_e7.py` `embed_or_load_catalog` code path using the verified pinned ONNX artifacts in `.cache/e4_minilm/` and verify `catalog_fingerprint_sha256`, shape `[4230, 384]`, dtype `float32`, finiteness, and `max_abs_norm_error <= 0.001` (recording observed byte size, SHA-256, and whether the cache was reused).
2. **Collaborative block `C` (`4,230 x 128`, `float32`):**
   - Expected cache path: `.cache/online_retail_ii/e8_catalog_collab_svd128.npy` (sidecar `.cache/online_retail_ii/e8_catalog_collab_svd128.meta.json`).
   - Committed E8 metadata (`experiments/results/e8_online_retail_ii_collab.json`): `2,165,888` bytes, shape `[4230, 128]`, dtype `float32`, `collab_fingerprint_sha256 = "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"`, SHA-256 `f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e`.
   - Reuse the cached `.npy` if present and its sidecar `collab_fingerprint_sha256`, shape, dtype, byte size, and SHA-256 match the committed E8 values. If the cache file is absent locally, recompute via the identical `experiments/run_e8.py` `compute_or_load_collaborative_vectors` code path (train-only binary incidence weighted `1/sqrt(m_j)`, `float64` Gram `G = X @ X.T`, symmetric `eigh` top `128`, clip negative eigenvalues at `0.0`, largest-abs sign canonicalization with smallest-index tie-break, `sqrt(lambda_r_clipped)` scaling, row L2 normalization, `float32` cast) and verify `collab_fingerprint_sha256`, shape `[4230, 128]`, dtype `float32`, finiteness, and `max_abs_norm_error <= 0.001` (recording observed byte size, SHA-256, and whether the cache was reused).

### Hybrid Vector Construction & Numeric Details (Fixed Recipe)

For each catalog item `i = 0, ..., 4229` in identical sorted `stock_code` order:

1. **Shape, order, finiteness & zero-norm validation (mandatory abort checks):**
   - **Abort** if `T.shape != (4230, 384)` or `C.shape != (4230, 128)`, or if catalog item order / fingerprints do not match.
   - Promote both blocks to `float64` (`T_f64`, `C_f64`).
   - **Abort** if any entry of `T_f64` or `C_f64` is non-finite (`NaN` or `Inf`).
   - Compute per-row L2 norms `||T_f64[i]||_2` and `||C_f64[i]||_2` in `float64`. **Abort** if any row has zero norm (`== 0.0`) or non-finite norm in either block.
2. **Separate block L2 normalization (`float64`):**
   - `T_hat[i] = T_f64[i] / ||T_f64[i]||_2`
   - `C_hat[i] = C_f64[i] / ||C_f64[i]||_2`
3. **Equal-energy scaling & ordered concatenation (`float64`):**
   - Scale each normalized block by `sqrt(0.5)`:
     - `T_scaled[i] = sqrt(0.5) * T_hat[i]`
     - `C_scaled[i] = sqrt(0.5) * C_hat[i]`
   - Concatenate text block first, then collaborative block:
     - `H_f64[i] = concat(T_scaled[i], C_scaled[i])` (`512`-dim; `||H_f64[i]||_2^2 = 0.5 + 0.5 = 1.0`, so each block contributes exactly `50%` of squared L2 energy).
   - No learned weights, no tuning, no test data in any vector.
4. **`float32` caching & single-source downstream use:**
   - Cast `H_f64` to contiguous `float32` (`H_f32`), verify all values are finite and unit-normalized within tolerance (`max_abs_norm_error <= 0.001`).
   - Save as `.cache/online_retail_ii/e9_catalog_hybrid_minilm384_collab128.npy` (with `.meta.json` sidecar) and record its byte size, shape (`[4230, 512]`), dtype (`float32`), L2-norm diagnostics, and SHA-256 in the output JSON.
   - Load offline via stdlib `sid_doctor.data.load_embeddings` and use these exact cached `float32` hybrid vectors for **all** downstream steps (query vectors, `hybrid_exact_cosine`, RK-Means tokenization, and trie-constrained beam decoding).
5. **Dependency isolation:**
   - Optional `numpy` (and `onnxruntime` / `tokenizers` only if E7 text embeddings must be recomputed from `.cache/e4_minilm/`) is used only inside an isolated gitignored `.venv`. Core `sid_doctor` remains strictly stdlib-only and untouched; dataset archives and `.npy` vectors are never bundled in the repository.

---

## 5. Query Vector & Methods

### Query Vector Construction

For each of the `500` selected test queries, compute the arithmetic mean of the `context` items' cached `float32` hybrid catalog vectors (`512`-dim), accumulated in `float64` and L2-normalized in `float64`: `q = mean_vec / ||mean_vec||_2`.

- **Zero-norm / non-finite query abort:** If any selected query has empty context, a non-finite mean vector, or `||mean_vec||_2 == 0.0` (or non-finite), **abort** immediately (matching E8).
- **No-leakage invariant:** `target` never contributes to `q`.

### Methods Executed in E9 (Fixed Hyperparameters, Identical to E7/E8)

1. **`hybrid_exact_cosine` (Hybrid Exact Cosine Retrieval):**
   - For each query `q`, compute exact `float64` cosine similarity `dot(q, h_i)` against every catalog item `i not in context` (using the cached `float32` `512`-dim hybrid vectors).
   - Rank descending by similarity; break ties by ascending lexicographical `stock_code`.
   - Emit top `10` item IDs.
2. **`hybrid_rkmeans_constrained` (Hybrid RK-Means SID Quantization + Trie-Constrained Beam Search):**
   - Tokenizer: `sid_doctor.tokenizer.RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, seed=s, balanced=False)` fitted on the `4,230` cached `float32` `512`-dim hybrid vectors (`base_codes` of length `L = 3`, no collision suffix).
   - Fixed grid: `K in {12, 24}` × `seeds = [0, 1, 2]` (`6` fits total; `K=12` has `1,728` base IDs, `K=24` has `13,824` base IDs).
   - Build `sid_doctor.trie.PrefixTrie` from the `4,230` catalog `base_codes`.
   - Decode each query `q` with `sid_doctor.decode.constrained_beam_search(trie, score_fn, beam_width=16, num_results=10)` using the zero-parameter telescoping residual-centroid scorer (`r_l = q - sum_{j=0}^{l-1} C_j[c_j]`, `score_fn(prefix)[c] = ||r_l||_2^2 - ||r_l - C_l[c]||_2^2`).
   - Emit the `10` predicted SIDs unchanged (no context-dependent re-decoding or filtering).

### Committed Single-Signal Baselines Copied (Not Rerun)

E7 and E8 results are **copied directly** from their committed JSONs (`experiments/results/e7_online_retail_ii.json` and `experiments/results/e8_online_retail_ii_collab.json`), are **not rerun**, and must be explicitly labeled `reused_from_e7` / `reused_from_e8` in the E9 results JSON and any reporting tables (with both reference JSON files' byte sizes, SHA-256 hashes, and copied metric constants verified at runtime):

- **E7 text exact (`exact_cosine` `item_hit@10`):** `0.202` (`item_ndcg@10`: `0.1232256154845105`) — **best committed single-signal exact baseline** (`experiments/results/e7_online_retail_ii.json`, `28,990` bytes, SHA-256 `c7c4dccb6ac2939c4713f3dcfe5efeb9790cdeb10cf18afb25ec771ae992c84c`).
- **E8 collaborative exact (`collab_exact_cosine` `item_hit@10`):** `0.198` (`item_ndcg@10`: `0.1307315965120332`) (`experiments/results/e8_online_retail_ii_collab.json`; observed byte size and SHA-256 recorded at runtime).
- **E8 collaborative RK-Means `K=24` mean CCE `item_hit@10`:** `0.12333745175205219` (`std`: `0.016210585986955395`) — **best committed single-signal quantized SID baseline**.
- **E7 text RK-Means `K=24` mean CCE `item_hit@10`:** `0.06423583268583268` (`std`: `0.002363014627710704`).
- **Additional descriptive references (copied, not rerun):** E8 collaborative `K=12` mean CCE `item_hit@10 = 0.09936920634557249`, E7 text `K=12` mean CCE `item_hit@10 = 0.05642458994364996`, E7 `train_popularity` `item_hit@10 = 0.038`.

---

## 6. Evaluation Protocol, Metrics, Aggregation & Output Rules

### Evaluation Rules (Identical to E7/E8)

- **Cutoffs:** `ks = [5, 10]`; **primary cutoff: `k = 10`**.
- **Exact baseline (`hybrid_exact_cosine`):** Standard single-target `item_hit@k` (`1.0` if `target` in top-`k`, else `0.0`) and `item_ndcg@k` (`1.0 / log2(rank + 1)` for 1-based `rank <= k`, else `0.0`), averaged across the `500` queries (with `context(q_i)` excluded from candidates).
- **RK-Means per-query context-excluded CCE (`hybrid_rkmeans_constrained`):**
  - For each query `q_i`, remove `context(q_i)` from the global `SidCatalog` to form the query-specific effective catalog `C_excl(q_i)`, and evaluate `q_i`'s unchanged `10` SID predictions against `C_excl(q_i)` using `sid_doctor.evaluate.evaluate_predictions` (or exact equivalent per-query CCE scoring reused from `run_e7.py`).
  - If all catalog items sharing a predicted SID belonged to `context(q_i)`, then `group_sizes_excl[sid] == 0`, so that predicted SID counts as **invalid** under CCE (occupying a SID rank slot and expanding to `0` items).
  - Aggregate across all `500` queries per seed: mean `sid_hit@k`, `sid_ndcg@k`, `item_hit@k`, `item_ndcg@k`; dataset-level `hit_inflation_ratio@k = mean(sid_hit@k) / mean(item_hit@k)` (`None` if `0`), `ndcg_inflation_ratio@k = mean(sid_ndcg@k) / mean(item_ndcg@k)` (`None` if `0`); pooled `invalid_prediction_rate@k` and `duplicate_prediction_rate@k`; and `colliding_target_query_rate` under `C_excl(q_i)`.
  - Summarize across seeds `{0, 1, 2}` using `mean`, `std` (`ddof=1`), `min`, `max`, and `range`.

### Raw JSON Output Path & Aggregate-Only Rule

- **Output path:** `experiments/results/e9_online_retail_ii_hybrid.json`.
- **Aggregate-only rule:** Committed results must contain **no** per-query rows, **no** item identifiers (`StockCode`), **no** invoice identifiers (`InvoiceNo`), and **no** item descriptions.
- **Required recorded fields:**
  - Full configuration, dataset/model provenance, and copied E7/E8 reference metadata (paths, observed byte sizes, SHA-256s, and `reused_from_e7` / `reused_from_e8` labels).
  - Integrity hashes: zip and workbook byte sizes and SHA-256s; `catalog_fingerprint_sha256`; `collab_fingerprint_sha256`; source E7 text `.npy` and E8 collab `.npy` metadata (`reused_cache`, byte sizes, shapes, dtypes, SHA-256s); and cached E9 hybrid `.npy` filename, byte size, shape (`[4230, 512]`), dtype (`float32`), L2-norm diagnostics, and SHA-256.
  - Cleaning/split verification counts confirming exact match to E7/E8 (`n_catalog=4230`, `n_eligible_test_invoices=1437`, `n_queries_selected=500`, `train_invoices_in_incidence=33930`).
  - Per-seed and seed-aggregate metrics at `k=5` and `k=10` (`item_hit`, `item_ndcg`, `sid_hit`, `sid_ndcg`, `hit_inflation_ratio`, `ndcg_inflation_ratio`, `invalid_prediction_rate`, `duplicate_prediction_rate`).
  - Collision diagnostics (`unique_catalog_sids`, `pre_suffix_collision_rate`, `max_collision_group_size`, `mean_collision_group_size`, `colliding_target_query_rate`).
  - Stage runtimes (`ms`): parse/clean, block load/recompute & hybrid construction, exact cosine, tokenize, decode, evaluate, total.
  - Primary hypothesis verdict (`SUPPORTED` or `FALSIFIED`), both conjunct booleans and deltas, `bug_fix_log` (empty list if none), and limitations list.

---

## 7. Primary Hypothesis, Falsification & Abort Rules

### Primary Hypothesis (Fixed Prior to Any Code or Run)

Let:
- `H_hybrid_exact` = `hybrid_exact_cosine` `item_hit@10` on the `500` held-out test queries,
- `H_hybrid_rk24` = mean across seeds `{0, 1, 2}` of `hybrid_rkmeans_constrained` (`K=24, L=3`) per-query context-excluded CCE `item_hit@10`.

Let the fixed best single-signal reference thresholds from `experiments/results/e7_online_retail_ii.json` and `experiments/results/e8_online_retail_ii_collab.json` be:
- `H_best_single_exact = 0.202` (E7 text `exact_cosine` `item_hit@10`),
- `H_best_single_rk24 = 0.12333745175205219` (E8 collaborative RK-Means `K=24` mean CCE `item_hit@10`).

The preregistered primary hypothesis holds iff **both** strict inequalities are satisfied:

1. `H_hybrid_exact > 0.202`, **AND**
2. `H_hybrid_rk24 > 0.12333745175205219`.

### Falsification & Descriptive-Only Rules

- Verdict is **`FALSIFIED`** if **either** condition (1) or condition (2) fails (including equality).
- Verdict is **`SUPPORTED`** iff **both** strict inequalities hold.
- **Descriptive only (no secondary winner claim):** Retention ratio (`H_hybrid_rk24 / H_hybrid_exact`), `K=12` results, `k=5` results, NDCG (`item_ndcg`, `sid_ndcg`), collision diagnostics, SID-hit vs. item-hit (`sid_hit`, `hit_inflation_ratio`, `ndcg_inflation_ratio`), and `invalid_prediction_rate` are **descriptive only** — no secondary preregistered hypothesis or winner claim is permitted if the primary hypothesis is falsified.

### Mandatory Abort Rules (No Outcome Claim Reported)

1. **Source integrity abort:** Abort before modeling if `online_retail_ii.zip` size != `45,622,418`, zip SHA-256 != `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`, `online_retail_II.xlsx` size != `45,622,278`, or `online_retail_II.xlsx` SHA-256 != `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` (and, if E7 text embeddings must be recomputed, if pinned ONNX `model.onnx` or `tokenizer.json` sizes/SHA-256s fail verification).
2. **E7/E8 alignment abort:** Abort before modeling if reproduced `n_catalog != 4230`, `n_eligible_test_invoices != 1437`, `n_queries_selected != 500`, `train_invoices_in_incidence != 33930`, `catalog_fingerprint_sha256 != "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"`, or `collab_fingerprint_sha256 != "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"`.
3. **Hybrid vector abort:** Abort if `T.shape != (4230, 384)` or `C.shape != (4230, 128)`, if catalog order mismatches, if any row in `T` or `C` is zero-norm or non-finite before block normalization, or if cached `float32` hybrid vectors fail finiteness or L2-norm tolerance (`max_abs_norm_error > 0.001`).
4. **Query vector abort:** Abort if any selected query has empty context or produces a zero-norm or non-finite mean hybrid query vector.
5. **Reference baseline integrity abort:** Abort if committed E7/E8 reference JSON files are missing or do not match the fixed baseline constants (`0.202`, `0.198`, `0.12333745175205219`, `0.06423583268583268`).
6. **Decoder bug abort:** Abort as a code bug if `constrained_beam_search` produces `duplicate_prediction_rate > 0.0`.

---

## 8. Prominent Limitations

- **Zero-parameter scorer, not a trained seq2seq or generative recommender:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.
- **Single UK wholesale corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (`2009–2011`); results do not generalize across domains, catalogs, or interaction regimes.
- **Basket proxy with hashed target & small evaluation scale (`500` queries, `3` seeds):** Holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction, and `500` queries with `3` RK-Means seeds limit statistical precision for small differences.
- **Single fixed equal-energy recipe:** E9 tests only one untuned equal-energy (`sqrt(0.5)` / `sqrt(0.5)`) concatenation recipe with no learned weights, projection, whitening, or hyperparameter search.
- **Differing block dimensions (`384` vs. `128`; `512` total):** The text block has `384` dimensions while the collaborative block has `128` dimensions, and the concatenated hybrid vector has `512` dimensions (compared to `384` in E7 and `128` in E8). Equal L2 energy does not equalize per-coordinate variance or subspace geometry between blocks.
- **CCE uniform-within-collision-group assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E9 makes no novelty claim and no general downstream recommendation quality claim.

---

## 9. Reproduction Outline (For Later Implementation)

1. **Pre-execution tests first:** Before executing E9 on the real UCI Online Retail II dataset, write and pass unit/integration tests (e.g., `tests/test_e9.py`) on synthetic data covering blockwise L2 normalization, `sqrt(0.5)` equal-energy scaling, text-first then collaborative concatenation order, shape/order/zero-norm/non-finite aborts, zero-norm query abort, E7/E8 count and fingerprint mismatch aborts, reference-baseline verification, hypothesis verdict logic (`SUPPORTED` vs. `FALSIFIED` on each conjunct and equality), and end-to-end per-query context-excluded CCE evaluation.
2. **Offline execution in isolated `.venv`:** Implement `experiments/run_e9.py` reusing `experiments/run_e7.py` and `experiments/run_e8.py` data/alignment/evaluation helpers and core stdlib `src/sid_doctor/` modules, then run offline:
   ```bash
   PYTHONPATH=src .venv/bin/python experiments/run_e9.py --offline --output experiments/results/e9_online_retail_ii_hybrid.json
   ```
3. **Cache reuse or verified recomputation:** Ensure `.cache/online_retail_ii/online_retail_ii.zip` is present and verified. Reuse cached `.cache/online_retail_ii/e7_catalog_minilm_l6_v2.npy` and `.cache/online_retail_ii/e8_catalog_collab_svd128.npy` when their sidecars and hashes match; otherwise recompute via the identical `run_e7.py` (using `.cache/e4_minilm/`) and `run_e8.py` code paths and verify against the committed alignment constants before constructing `.cache/online_retail_ii/e9_catalog_hybrid_minilm384_collab128.npy`.
4. **Aggregate-only artifact & reporting:** Commit only aggregate results (`experiments/results/e9_online_retail_ii_hybrid.json`, containing no item/invoice IDs or per-query rows) and report both conjunct outcomes honestly regardless of verdict.
