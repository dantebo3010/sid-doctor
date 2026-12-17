# Preregistered Experiment E10 Protocol: Small Trained Linear Autoregressive SID Model vs. E8 Zero-Parameter Residual-Centroid Scorer (Not Yet Run)

- **Status:** `PREREGISTERED — NOT RUN` (preregistered prior to any E10 code, model training, or outcome metrics; no E10 experiment has been executed and no E10 test outcomes have been inspected)
- **Preregistration Governance:** All design choices, training-pair selection rules, model architecture, optimization hyperparameters, decoding rules, abort checks, and the primary hypothesis threshold below are fixed before any E10 code is written or executed. No hyperparameter tuning, no second try with different settings, and no design, recipe, or threshold changes are permitted after any outcome is observed. Any implementation bug fix that does not alter the preregistered design must be explicitly logged alongside the results (`bug_fix_log`). Negative results will be reported honestly.
- **AI-Assistance Disclosure:** Consistent with this repository's disclosure (`README.md`), this protocol was authored with AI assistance; all referenced baseline numbers and hashes are verified directly against committed experiment JSON artifacts.

---

## 1. Research Question & Related-Work Scope

### Research Question

Experiments E7, E8, and E9 evaluated **zero-parameter** residual-centroid beam scorers over RK-Means Semantic IDs (`L=3, K=24`) on UCI Online Retail II (identical temporal split, train-only catalog of `4,230` items, and `500` held-out basket queries):
- E7 description-only embeddings (`all-MiniLM-L6-v2`, `384`-dim): mean per-query context-excluded CCE `item_hit@10 = 0.06423583268583268`.
- E8 train-only collaborative vectors (`128`-dim): mean per-query context-excluded CCE `item_hit@10 = 0.12333745175205219` (highest quantized SID retrieval among E7–E9; `collab_exact_cosine` `item_hit@10 = 0.198`).
- E9 equal-energy hybrid (`512`-dim): mean per-query context-excluded CCE `item_hit@10 = 0.11218522098816215` (`hybrid_exact_cosine` `item_hit@10 = 0.236`).

E10 introduces the **first trained model** in this repository's experiment series.

**E10 Question:** On the identical UCI Online Retail II temporal split, train-only catalog (`4,230` items), E8 train-only `128`-dim collaborative vectors, RK-Means `L=3, K=24` tokenizers (seeds `0, 1, 2`), and `500` held-out basket queries, does a small trained linear autoregressive SID model (three `numpy`-only linear softmax heads trained with full-batch gradient descent on train-split baskets, decoded by exact scoring of all trie-valid catalog SIDs) beat the E8 zero-parameter residual-centroid beam scorer on quantized SID retrieval (mean per-query context-excluded CCE `item_hit@10 > 0.12333745175205219`)?

### Scope & Related-Work Boundaries (No Novelty Claim)

- **No novelty claim:** Collision-Corrected Evaluation (CCE) is defined by Zhang et al. (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) and implemented in `sid_doctor.evaluate`.
- **No general downstream claim:** E10 evaluates one fixed, untuned, small linear autoregressive SID model (three linear softmax heads, not a seq2seq neural network or transformer) on one historical UK wholesale corpus using one fixed collaborative vector and training recipe. It supports no novelty claim and no general downstream retrieval or generative recommendation quality claim.

---

## 2. Dataset Provenance & Integrity Verification (Identical to E7/E8/E9)

- **Dataset:** UCI Online Retail II — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>.
- **License & Citation:** UCI dataset page states **CC BY 4.0** (`1,067,371` instances; UK online retail transactions `01/12/2009–09/12/2011`). Always cite Chen (2012) / UCI (`10.24432/C5CG6D`) and CC BY 4.0.
- **Storage & Redistribution:** Never bundled or redistributed in the repository. Dataset archives and cached `.npy` vector artifacts live only in gitignored `.cache/` (default directory `.cache/online_retail_ii/`). Source archive URL: <https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip>.
- **Pre-Verified Source Integrity Targets (verified against `experiments/results/e8_online_retail_ii_collab.json` before any modeling or evaluation):**
  - Zip archive (`.cache/online_retail_ii/online_retail_ii.zip`, downloaded from `online+retail+ii.zip`): `45,622,418` bytes; SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`.
  - Contained workbook (`online_retail_II.xlsx`): `45,622,278` bytes (uncompressed); SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.

---

## 3. Temporal Split, Cleaning Rules, Catalog & Query Selection (Identical to E7/E8/E9)

The E10 implementation must reuse `experiments/run_e7.py` and `experiments/run_e8.py` cleaning, temporal split, catalog construction, collaborative vector loading/recomputation, held-out query selection, and per-query context-excluded CCE code paths.

### Cleaning, Split, Catalog & Held-Out Test Query Rules (Unchanged From E7/E8/E9)

- **Workbook parsing & header aliases:** Read all worksheets of `online_retail_II.xlsx` in workbook order (`Year 2009-2010`, `Year 2010-2011`) with the exact E7 case-insensitive stripped column aliases (`Invoice ID`, `Stock Code`, `Description`, `Quantity`, `Invoice Date`, `Unit Price`, and unused `Customer ID`). Missing any required column is a hard parse error.
- **Row-level cleaning:** Retain a row iff all five E7 filters pass: valid timestamp (`InvoiceDate`), non-cancellation non-empty `invoice_id` not starting with `C`/`c`, finite `Quantity > 0`, finite `price > 0`, and valid ASCII alphanumeric `stock_code = raw_stock_code.strip().upper()` starting with a digit. Normalize `Description` as `" ".join(raw_desc.split())`.
- **Temporal split & deduplication:**
  - Train split: cleaned rows with `InvoiceDate < 2011-10-01 00:00:00`.
  - Test split: cleaned rows with `InvoiceDate >= 2011-10-01 00:00:00`.
  - Deduplicate within each split to distinct `(invoice_id, stock_code)` pairs; exclude any cross-boundary `invoice_id` from test query eligibility.
- **Train-only catalog:** Keep all `stock_code` values appearing in `>= 5` distinct cleaned train invoices **and** having at least one cleaned train row with a non-empty normalized `Description`. For each kept `stock_code`, select its modal train description (breaking frequency ties by lexicographically smallest string) for E7/E8 fingerprint verification. Sort catalog items ascending lexicographically by `stock_code` (`item_id = stock_code`).
- **Held-out test query selection:** Take all distinct non-cross-boundary test `invoice_id`s whose set of distinct catalog `stock_code`s has size `3 <= n_items <= 10`, sort ascending by lowercase hex `SHA-256(invoice_id.encode("utf-8")).hexdigest()`, and take the first `500`. For each selected invoice, sort its catalog items ascending lexicographically (`items`), set `target_idx = int(SHA-256((invoice_id + ":target").encode("utf-8")).hexdigest(), 16) % n_items`, `target = items[target_idx]`, and `context = [item for item in items if item != target]`.

### Exact E8 Alignment Targets (Mandatory Abort Checks)

Reproduced cleaning, catalog, incidence, and query counts/fingerprints must match committed E8 (`experiments/results/e8_online_retail_ii_collab.json`) **exactly**, or E10 must abort before any modeling:

- `n_catalog == 4230`
- `n_eligible_test_invoices == 1437`
- `n_queries_selected == 500`
- `train_invoices_in_incidence == 33930`
- `catalog_fingerprint_sha256 == "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"` (reproduced via `run_e7.compute_catalog_fingerprint` using the E7 JSON constants `model_onnx_sha256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"`, `tokenizer_json_sha256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"`, `max_seq_length = 256` solely for this alignment check, without loading or using any text model)
- `collab_fingerprint_sha256 == "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"` (reproduced via `run_e8.compute_collab_fingerprint` with `embedding_dim = 128`)

### Zero-Leakage Invariant

Test data (`InvoiceDate >= 2011-10-01 00:00:00`) **never** enters catalog membership, collaborative item vectors, RK-Means tokenizer fitting, prefix-trie / valid-SID set construction, or model training pairs. Within each training pair and each held-out test query, `target` never contributes to the context vector `x_ctx` / `q`.

---

## 4. Item Vectors, Tokenizers & Training Pair Construction (Fixed)

### Item Collaborative Vectors (`4,230 x 128`, Reused From E8)

E10 uses the exact E8 train-only `128`-dim collaborative vectors in ascending lexicographical `stock_code` catalog order:
- Expected cache path: `.cache/online_retail_ii/e8_catalog_collab_svd128.npy` (sidecar `.cache/online_retail_ii/e8_catalog_collab_svd128.meta.json`).
- Committed E8 metadata (`experiments/results/e8_online_retail_ii_collab.json`): `2,165,888` bytes, shape `[4230, 128]`, dtype `float32`, `collab_fingerprint_sha256 = "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"`, SHA-256 `f7cf59297097b354edb3383685acb93a29f79a762c7173aaabcedfc81815900e`.
- Reuse the cached `.npy` if present and its sidecar `collab_fingerprint_sha256`, shape, dtype, byte size, and SHA-256 match the committed E8 values. If absent locally, recompute via the identical `experiments/run_e8.py` `compute_or_load_collaborative_vectors` code path and verify `collab_fingerprint_sha256`, shape `[4230, 128]`, dtype `float32`, finiteness, and `max_abs_norm_error <= 0.001` (recording observed byte size, SHA-256, and whether the cache was reused).
- Load offline via stdlib `sid_doctor.data.load_embeddings` and use these exact cached `float32` vectors for all downstream steps (RK-Means tokenization, training context vectors, and test query vectors).

### RK-Means Tokenizers (Identical to E8 `K=24, L=3`)

For each seed `s in [0, 1, 2]`:
- Fit `sid_doctor.tokenizer.RKMeansTokenizer(levels=3, codebook_size=24, max_iter=20, seed=s, balanced=False)` on the `4,230` cached `float32` `128`-dim collaborative vectors (`base_codes` of length `L = 3`, no collision suffix; `K = 24` tokens per level, `24^3 = 13,824` possible base IDs).
- Build `sid_doctor.trie.PrefixTrie` from the `4,230` catalog `base_codes` (yielding the exact set of distinct trie-valid catalog SIDs for seed `s`).
- **E8 tokenizer alignment check (mandatory abort):** Verify that `unique_catalog_sids` matches committed E8 `K=24` exactly (`1840` for seed `0`, `1790` for seed `1`, `1643` for seed `2`).

### Training Pair Construction (Train-Split Invoices Only)

1. Take all distinct cleaned **train-split** `invoice_id`s (`InvoiceDate < 2011-10-01 00:00:00`, after deduplicating to distinct `(invoice_id, stock_code)` pairs) whose set of distinct catalog `stock_code`s has size `3 <= n_items <= 10`.
2. Sort eligible train `invoice_id`s ascending by lowercase hex `SHA-256(invoice_id.encode("utf-8")).hexdigest()`.
3. Take the first `8,000` eligible train invoices (or all eligible train invoices if fewer than `8,000`); record `n_eligible_train_invoices` and `n_train_pairs` (`<= 8,000`). **Abort** if `n_train_pairs == 0`.
4. For each selected train invoice, construct one deterministic `(context, target)` pair using the exact same `":target"` hash rule as held-out test queries:
   - Sort the invoice's distinct catalog `stock_code`s ascending lexicographically (`items`).
   - `target_idx = int(SHA-256((invoice_id + ":target").encode("utf-8")).hexdigest(), 16) % n_items`.
   - `target = items[target_idx]`, `context = [item for item in items if item != target]`.
5. For each training pair `(context, target)`, compute the context feature vector `x_ctx` (`128`-dim) as the arithmetic mean of the `context` items' cached `float32` collaborative vectors, accumulated in `float64` and L2-normalized in `float64`: `x_ctx = mean_vec / ||mean_vec||_2`. **Abort** if any training pair has empty context or produces a zero-norm or non-finite mean vector.
6. For tokenizer seed `s`, map each training pair's `target` to its catalog base SID `(c_0, c_1, c_2) in {0, ..., 23}^3`.

---

## 5. Model Architecture, Training & Exact Trie-Valid Decoding (Fixed)

### Dependency Isolation

- Model training and decoding use `numpy` only inside an isolated gitignored `.venv` (no PyTorch, JAX, scikit-learn, or other ML frameworks).
- Core `sid_doctor` (`src/sid_doctor/`) remains strictly stdlib-only and untouched.

### Model Per Tokenizer Seed (Three Linear Softmax Heads)

For each tokenizer seed `s in [0, 1, 2]`, train three independent linear softmax heads modeling the autoregressive conditional distribution `P(c_0, c_1, c_2 | x_ctx) = P_1(c_0 | x_ctx) * P_2(c_1 | x_ctx, c_0) * P_3(c_2 | x_ctx, c_0, c_1)` in `float64`:

- **Head 1 (`P_1(c_0 | x_ctx)`):**
  - Input feature `z_1 = x_ctx` (`128`-dim) + unregularized bias `b_1` (`24`-dim).
  - Weight matrix `W_1` of shape `(128, 24)` (`3,072` regularized weights + `24` unregularized biases = `3,096` parameters).
  - Logits: `u_1 = z_1 @ W_1 + b_1`.
- **Head 2 (`P_2(c_1 | x_ctx, c_0)`):**
  - Input feature `z_2 = concat(x_ctx, one_hot(c_0, 24))` (`128 + 24 = 152`-dim) + unregularized bias `b_2` (`24`-dim).
  - Weight matrix `W_2` of shape `(152, 24)` (`3,648` regularized weights + `24` unregularized biases = `3,672` parameters).
  - Logits: `u_2 = z_2 @ W_2 + b_2`.
- **Head 3 (`P_3(c_2 | x_ctx, c_0, c_1)`):**
  - Input feature `z_3 = concat(x_ctx, one_hot(c_0, 24), one_hot(c_1, 24))` (`128 + 24 + 24 = 176`-dim) + unregularized bias `b_3` (`24`-dim).
  - Weight matrix `W_3` of shape `(176, 24)` (`4,224` regularized weights + `24` unregularized biases = `4,248` parameters).
  - Logits: `u_3 = z_3 @ W_3 + b_3`.
- **Total parameters per seed:** `11,016` `float64` parameters (`10,944` regularized weights + `72` unregularized biases).

### Training Procedure (Deterministic Full-Batch Gradient Descent)

For each head `l in {1, 2, 3}` independently, on the `N = n_train_pairs` training pairs (`float64` throughout):

- **Initialization:** Zero initialization (`W_l = np.zeros((d_l, 24), dtype=np.float64)`, `b_l = np.zeros((24,), dtype=np.float64)`).
- **Objective (cross-entropy + L2 weight decay, bias unregularized):**
  `J_l(W_l, b_l) = (1 / N) * sum_{i=1}^N [ -log_softmax(Z_{l,i} @ W_l + b_l)[y_{l,i}] ] + (lambda / 2) * ||W_l||_F^2`,
  with `lambda = 1e-4` (using numerically stable max-shifted `log_softmax` in `float64`).
- **Exact full-batch gradients:**
  - `P_l = softmax(Z_l @ W_l + b_l)` (shape `(N, 24)`).
  - `dJ_l / dW_l = (1 / N) * (Z_l.T @ (P_l - Y_l)) + lambda * W_l`.
  - `dJ_l / db_l = (1 / N) * sum_{i=1}^N (P_{l,i} - Y_{l,i})` (bias unregularized).
- **Optimizer & schedule:** Full-batch gradient descent, fixed learning rate `lr = 0.5`, `epochs = 300`, no shuffling (strictly deterministic), no early stopping, no momentum, no validation split or hyperparameter tuning:
  - `W_l <- W_l - 0.5 * (dJ_l / dW_l)`
  - `b_l <- b_l - 0.5 * (dJ_l / db_l)`
- **Diagnostics recorded (descriptive only):** Initial loss before epoch 1 (`epoch 0`, where `W_l = 0, b_l = 0`, so `J_l = log(24) ≈ 3.178054` per head and `3 * log(24) ≈ 9.534161` total) and final loss after epoch `300`, per head and summed across the 3 heads. **Abort** if any loss, weight, or bias becomes non-finite (`NaN` or `Inf`).

### Held-Out Test Query Vectors & Exact Trie-Valid Decoding

- **Test query vectors:** For each of the `500` held-out test queries, compute `q` (`128`-dim) as the arithmetic mean of its `context` items' cached `float32` collaborative vectors, accumulated and L2-normalized in `float64` (identical to E8). **Abort** if any selected test query has empty context or zero/non-finite norm.
- **Exact decoding over all trie-valid catalog SIDs:**
  - Enumerate the exact set `V_s` of distinct catalog base SIDs `(c_0, c_1, c_2)` present in the seed-`s` `PrefixTrie` (`|V_s| <= 4,230`; `1,840`, `1,790`, and `1,643` for seeds `0, 1, 2` respectively).
  - For each query `q` and every valid catalog SID `(c_0, c_1, c_2) in V_s`, compute the exact autoregressive log-probability in `float64`:
    `score(c_0, c_1, c_2 | q) = log P_1(c_0 | q) + log P_2(c_1 | q, c_0) + log P_3(c_2 | q, c_0, c_1)`.
  - Rank all distinct SIDs in `V_s` descending by `score(c_0, c_1, c_2 | q)`; break exact ties deterministically by ascending lexicographical SID tuple `(c_0, c_1, c_2)`.
  - Emit the top `10` distinct trie-valid SIDs unchanged (no context-dependent re-decoding or filtering).
  - Because `V_s` contains only distinct trie-valid SIDs and `|V_s| >= 10`, every emitted list has `10` distinct trie-valid SIDs (`duplicate_prediction_rate == 0.0` is an abort check).

### Committed E8 Baseline Copied (Not Rerun)

The E8 zero-parameter baseline is **copied directly** from `experiments/results/e8_online_retail_ii_collab.json` (`41,710` bytes, SHA-256 `2914fab925709398eff93b3039a0407a7560db9a2aa03db6d23f0a623cbff02b`), is **not rerun**, and must be explicitly labeled `reused_from_e8` in the E10 results JSON and any reporting tables (with byte size, SHA-256, and copied metric constants verified at runtime):

- **E8 collaborative RK-Means `K=24, L=3` zero-parameter residual-centroid beam scorer (primary comparison target):**
  - Mean per-query context-excluded CCE `item_hit@10`: **`0.12333745175205219`** (`std`: `0.016210585986955395`; per-seed: seed `0 = 0.13169871559469085`, seed `1 = 0.13366026936026934`, seed `2 = 0.10465337030119637`).
  - Descriptive E8 `K=24` references: mean `sid_hit@10 = 0.22133333333333335`, mean `item_ndcg@10 = 0.06112062988300288`, `collab_exact_cosine` `item_hit@10 = 0.198`.

---

## 6. Estimated Compute Feasibility (From Dimensions Only — No Fitting Performed)

All estimates below are derived strictly from problem dimensions (`N <= 8,000`, `d_1 = 128`, `d_2 = 152`, `d_3 = 176`, `K = 24`, `E = 300` epochs, `S = 3` seeds, `Q = 500` queries, `M <= 4,230` distinct catalog SIDs, `float64`) and previously committed E8 runtimes; no E10 model has been fitted:

- **Parameters per seed:** `3,096 + 3,672 + 4,248 = 11,016` `float64` parameters (`~88 KB`).
- **Peak training memory (at `N = 8,000`, `8` bytes per `float64`):**
  - Feature matrices `Z_1` (`8.19 MB`), `Z_2` (`9.73 MB`), `Z_3` (`11.26 MB`), plus probability/gradient buffers (`~1.54 MB` each) -> `< 40 MB` peak RAM.
- **Training compute (upper bound at `N = 8,000`):**
  - Each epoch performs one forward GEMM (`2 * N * d_l * K` FLOPs) and one backward GEMM (`2 * N * d_l * K` FLOPs) per head, i.e., `4 * N * (d_1 + d_2 + d_3) * K = 4 * 8,000 * 456 * 24 = 350.2 MFLOPs` per epoch (plus negligible `O(N * K)` elementwise softmax/loss ops).
  - Across `300` epochs: `~105.1 GFLOPs` per seed; across `3` seeds: `~315.2 GFLOPs` total.
  - At typical CPU `numpy`/BLAS `float64` throughput (`5–20 GFLOP/s`), total training across all `3` seeds is estimated at `~15–65 seconds` (well under `2` minutes even on slower single-threaded BLAS).
- **Exact decoding compute (all `500` queries × all `<= 4,230` valid catalog SIDs):**
  - Exploiting head linearity (`q @ W_l[:128, :]` shared across prefixes, plus adding the prefix one-hot weight rows), computing all query log-probabilities for `500` queries across `<= 24^2 = 576` prefixes and summing over `M <= 4,230` valid SIDs requires `< 0.1 GFLOPs` total across all `3` seeds (`< 1 second` on CPU).
- **End-to-end feasibility:** Combined with E8's committed CPU parse/clean (`~51 s`) and 3-seed `K=24` RK-Means tokenization (`~26 s`, with `.npy` vectors cached), total offline CPU wall-clock runtime is estimated at `~1.5–3 minutes` with `< 100 MB` model/training memory — easily feasible on CPU without a GPU.

---

## 7. Evaluation Protocol, Metrics, Aggregation & Output Rules

### Evaluation Rules (Identical to E7/E8/E9)

- **Cutoffs:** `ks = [5, 10]`; **primary cutoff: `k = 10`**.
- **Per-query context-excluded CCE:**
  - Reuse the exact per-query context-excluded CCE code path from `experiments/run_e7.py` / `sid_doctor.evaluate.evaluate_predictions`.
  - For each query `q_i`, remove `context(q_i)` from the global `SidCatalog` to form the query-specific effective catalog `C_excl(q_i)`, and evaluate `q_i`'s unchanged `10` predicted SIDs against `C_excl(q_i)`.
  - If all catalog items sharing a predicted SID belonged to `context(q_i)`, then `group_sizes_excl[sid] == 0`, so that predicted SID counts as **invalid** under CCE (occupying a SID rank slot and expanding to `0` items).
  - Aggregate across all `500` queries per seed: mean `sid_hit@k`, `sid_ndcg@k`, `item_hit@k`, `item_ndcg@k`; dataset-level `hit_inflation_ratio@k = mean(sid_hit@k) / mean(item_hit@k)` (`None` if `0`), `ndcg_inflation_ratio@k = mean(sid_ndcg@k) / mean(item_ndcg@k)` (`None` if `0`); pooled `invalid_prediction_rate@k` and `duplicate_prediction_rate@k`; and `colliding_target_query_rate` under `C_excl(q_i)`.
  - Summarize across seeds `{0, 1, 2}` using `mean`, `std` (`ddof=1`), `min`, `max`, and `range`.

### Raw JSON Output Path & Aggregate-Only Rule

- **Output path:** `experiments/results/e10_online_retail_ii_linear_sid.json`.
- **Aggregate-only rule:** Committed results must contain **no** per-query rows, **no** training-pair rows, **no** item identifiers (`StockCode`), **no** invoice identifiers (`InvoiceNo`), and **no** item descriptions.
- **Required recorded fields:**
  - Full configuration, dataset provenance, and copied E8 reference metadata (path, observed byte size, SHA-256, and `reused_from_e8` label).
  - Integrity hashes: zip and workbook byte sizes and SHA-256s; `catalog_fingerprint_sha256`; `collab_fingerprint_sha256`; source E8 collaborative `.npy` metadata (`reused_cache`, byte size, shape `[4230, 128]`, dtype `float32`, L2-norm diagnostics, SHA-256).
  - Cleaning/split/training-pair counts confirming exact match to E8 (`n_catalog=4230`, `n_eligible_test_invoices=1437`, `n_queries_selected=500`, `train_invoices_in_incidence=33930`) plus `n_eligible_train_invoices` and `n_train_pairs` (`<= 8000`).
  - Per-seed (`0, 1, 2`) and seed-aggregate metrics at `k=5` and `k=10` (`item_hit`, `item_ndcg`, `sid_hit`, `sid_ndcg`, `hit_inflation_ratio`, `ndcg_inflation_ratio`, `invalid_prediction_rate`, `duplicate_prediction_rate`).
  - Per-seed training diagnostics: `train_loss_start` and `train_loss_end` (per head `1, 2, 3` and total), `n_train_pairs`, and tokenizer collision diagnostics (`unique_catalog_sids`, `pre_suffix_collision_rate`, `max_collision_group_size`, `mean_collision_group_size`, `colliding_target_query_rate`).
  - Stage runtimes (`ms`): parse/clean, collaborative vector load/recompute, training pair construction, tokenize, train, decode, evaluate, total.
  - Primary hypothesis verdict (`SUPPORTED` or `FALSIFIED`), `H_trained_rk24`, `H_e8_rk24`, delta (`H_trained_rk24 - H_e8_rk24`), `bug_fix_log` (empty list if none), and limitations list.

---

## 8. Primary Hypothesis, Falsification & Abort Rules

### Primary Hypothesis (Single, Fixed Prior to Any Code or Run)

Let:
- `H_trained_rk24` = mean across tokenizer seeds `{0, 1, 2}` of the trained linear autoregressive SID model's per-query context-excluded CCE `item_hit@10` on the `500` held-out test queries.
- `H_e8_rk24 = 0.12333745175205219` = E8 `K=24, L=3` zero-parameter residual-centroid beam scorer mean per-query context-excluded CCE `item_hit@10` (verified directly against `experiments/results/e8_online_retail_ii_collab.json`).

The single preregistered primary hypothesis holds iff:

`H_trained_rk24 > 0.12333745175205219`

### Falsification & Descriptive-Only Rules

- Verdict is **`SUPPORTED`** iff `H_trained_rk24 > 0.12333745175205219` (strict inequality).
- Verdict is **`FALSIFIED`** otherwise (including equality).
- **No hyperparameter tuning or second try:** If falsified, report the negative result honestly; do not adjust learning rate, L2 `lambda`, epochs, training-pair cap, initialization, or architecture to re-run E10.
- **Descriptive only (no secondary winner claim):** Per-seed `item_hit@10` values, `sid_hit@10`, `item_ndcg@10`, `sid_ndcg@10`, `k=5` metrics, inflation ratios, `invalid_prediction_rate`, train loss start/end, `n_train_pairs`, and runtime are **descriptive only** — no secondary preregistered hypothesis or winner claim is permitted if the primary hypothesis is falsified.

### Mandatory Abort Rules (No Outcome Claim Reported)

1. **Source integrity abort:** Abort before modeling if `online_retail_ii.zip` size != `45,622,418`, zip SHA-256 != `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`, `online_retail_II.xlsx` size != `45,622,278`, or `online_retail_II.xlsx` SHA-256 != `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.
2. **E8 alignment abort:** Abort before modeling if reproduced `n_catalog != 4230`, `n_eligible_test_invoices != 1437`, `n_queries_selected != 500`, `train_invoices_in_incidence != 33930`, `catalog_fingerprint_sha256 != "1ddcab7b933a59565ee23291be6a3289c322c5ee9ab2533276dd15e8dd4220a8"`, or `collab_fingerprint_sha256 != "2b332e88cb880af09460347de21e77c6b224f9c35281e6114b989fd71a793320"`.
3. **Collaborative vector & tokenizer alignment abort:** Abort if collaborative vectors fail shape `(4230, 128)`, dtype `float32`, finiteness, or `max_abs_norm_error <= 0.001`, or if fitted `K=24, L=3` RK-Means `unique_catalog_sids` fails to match E8 (`1840`, `1790`, `1643` for seeds `0, 1, 2`).
4. **Training-pair & query-vector abort:** Abort if `n_train_pairs == 0` or if any training pair or held-out test query has empty context or produces a zero-norm or non-finite context vector.
5. **Training numerical abort:** Abort if any head loss, gradient, weight, bias, or decoded log-probability becomes non-finite (`NaN` or `Inf`).
6. **Reference baseline integrity abort:** Abort if `experiments/results/e8_online_retail_ii_collab.json` is missing, does not match expected byte size/SHA-256, or does not contain `0.12333745175205219` as E8 `K=24` mean CCE `item_hit@10`.
7. **Decoder bug abort:** Abort as a code bug if exact trie-valid decoding emits any non-trie-valid SID, fewer than `10` predictions, or `duplicate_prediction_rate > 0.0`.

---

## 9. Prominent Limitations

- **Linear model, not a seq2seq neural network or transformer:** The trained predictor consists of three small teacher-forced linear softmax heads over mean-pooled collaborative context vectors and one-hot prefix tokens, not a nonlinear seq2seq encoder-decoder or transformer generative recommender.
- **Single UK wholesale corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (`2009–2011`); results do not generalize across domains, catalogs, or interaction regimes.
- **Single fixed recipe without tuning:** E10 tests one untuned model and optimization recipe (`lr=0.5`, `lambda=1e-4`, `300` full-batch GD epochs, `<= 8,000` train pairs, zero init, `128`-dim E8 collaborative vectors); neither positive nor negative results imply optimality for linear or nonlinear SID models.
- **Basket proxy with hashed target & small evaluation scale (`500` queries, `3` seeds):** Holding out one deterministically hashed item from a basket measures within-basket completion rather than chronological next-item prediction, and `500` queries with `3` tokenizer seeds limit statistical precision for small differences.
- **CCE uniform-within-collision-group assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E10 makes no novelty claim and no general downstream recommendation quality claim.

---

## 10. Reproduction Outline (For Later Implementation)

1. **Pre-execution synthetic tests first (required before any real run):** Before executing E10 on the real UCI Online Retail II dataset, write and pass unit/integration tests (e.g., `tests/test_e10.py`) on synthetic data covering:
   - deterministic train-pair selection (size `3..10` filter, SHA-256 invoice ordering, `8,000`-pair cap, `":target"` hash rule, zero train/test leakage),
   - feature construction for heads 1 (`128`), 2 (`152`), and 3 (`176`) with one-hot prefix encodings and L2-normalized `float64` context vectors,
   - finite-difference gradient verification for cross-entropy + L2 (`lambda=1e-4`, bias unregularized) and deterministic full-batch GD loss decrease from zero init on separable synthetic data,
   - exact scoring of all trie-valid catalog SIDs (verifying trie-validity, no duplicates, deterministic tie-breaking, and equivalence to naive per-SID log-probability summation),
   - mandatory abort checks (source integrity, E8 count/fingerprint/tokenizer alignment, zero-norm/non-finite vectors, non-finite training values, reference baseline mismatch, decoder bugs),
   - primary hypothesis verdict logic (`SUPPORTED` for strict `> 0.12333745175205219`, `FALSIFIED` on equality or `<`), and end-to-end per-query context-excluded CCE evaluation.
2. **Offline execution in isolated `.venv`:** Implement `experiments/run_e10.py` reusing `experiments/run_e7.py` and `experiments/run_e8.py` helpers and core stdlib `src/sid_doctor/` modules (using `numpy` only inside `.venv`), then run offline:
   ```bash
   PYTHONPATH=src .venv/bin/python experiments/run_e10.py --offline --output experiments/results/e10_online_retail_ii_linear_sid.json
   ```
3. **Cache reuse & aggregate-only artifact:** Ensure `.cache/online_retail_ii/online_retail_ii.zip` is present and verified; reuse `.cache/online_retail_ii/e8_catalog_collab_svd128.npy` when its sidecar and hashes match (or recompute via `run_e8.py` if absent). Commit only aggregate results (`experiments/results/e10_online_retail_ii_linear_sid.json`, containing no raw dataset rows, item/invoice IDs, or per-query rows) and report the primary verdict honestly regardless of outcome.
