# Preregistered Experiment E7 Protocol: Real Retail Basket Description-Embedding Retrieval Under RK-Means SID Quantization (Not Yet Run)

- **Status:** `PREREGISTERED — NOT RUN` (no dataset contents inspected, no experiment code written or executed, no outcome metrics generated)

---

## 1. Research Question & Related-Work Scope

### Research Question

On real temporal held-out retail baskets (UCI Online Retail II), how much exact description-embedding retrieval signal survives RK-Means semantic-ID quantization with trie-constrained zero-parameter residual-centroid beam search, versus train popularity, under per-query context-excluded Collision-Corrected Evaluation (CCE)?

### Scope & Related-Work Boundaries (No Novelty Claim)

- **No novelty claim:** Collision-Corrected Evaluation (CCE) is defined by Zhang et al. (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) and implemented in `sid_doctor.evaluate`.
- **No general downstream claim:** E7 measures how much of a description-embedding cosine signal survives RK-Means SID quantization on one historical wholesale retail corpus under a zero-parameter scorer. It is not a trained seq2seq generative recommender benchmark and supports no general downstream retrieval or recommendation quality claim.

---

## 2. Dataset Provenance & Integrity Verification

- **Dataset:** UCI Online Retail II — Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI `10.24432/C5CG6D`, <https://archive.ics.uci.edu/dataset/502/online+retail+ii>.
- **License & Citation:** UCI dataset page states **CC BY 4.0** (`1,067,371` instances; UK online retail transactions `01/12/2009–09/12/2011`). Always cite Chen (2012) / UCI (`10.24432/C5CG6D`) and CC BY 4.0.
- **Storage & Redistribution:** Never bundled or redistributed in the repository. Fetched only into gitignored `.cache/` from <https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip>.
- **Pre-Verified Source Integrity Targets (checked before any modeling or evaluation):**
  - Zip archive (`online+retail+ii.zip`): `45,622,418` bytes; SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`.
  - Contained workbook (`online_retail_II.xlsx`): `45,622,278` bytes (uncompressed).

---

## 3. Temporal Split, Cleaning Rules & Catalog Construction

### Workbook Parsing & Header Aliases

Read all worksheets of `online_retail_II.xlsx` in workbook order. Map header columns case-insensitively after stripping surrounding whitespace using these fixed semantic aliases:

- **Invoice ID:** `invoice`, `invoiceno`
- **Stock Code:** `stockcode`
- **Description:** `description`
- **Quantity:** `quantity`
- **Invoice Date:** `invoicedate`
- **Unit Price:** `price`, `unitprice`
- **Customer ID (unused, parsed for schema logging only):** `customer id`, `customerid`

Missing any required column (`Invoice ID`, `Stock Code`, `Description`, `Quantity`, `Invoice Date`, `Unit Price`) in any sheet is a hard parse error.

### Row-Level Cleaning Rules

Normalize cell values deterministically (converting integer-valued Excel numeric cells for `Invoice ID` or `StockCode` to integer strings without trailing `.0`) and retain a row iff **all** of the following hold:

1. **Valid timestamp:** `InvoiceDate` parses as a valid datetime (Excel 1900 serial date `1899-12-30 + timedelta(days=serial)` or timestamp string).
2. **Non-cancellation invoice:** Stripped `invoice_id` is non-empty and does **not** start with `C` or `c`.
3. **Positive quantity:** `Quantity` parses as a finite number `> 0`.
4. **Positive price:** `price` parses as a finite number `> 0`.
5. **Valid StockCode:** `stock_code = raw_stock_code.strip().upper()` is non-empty ASCII alphanumeric starting with a digit (`stock_code[0].isdigit() and stock_code.isascii() and stock_code.isalnum()`).

Normalize `Description` as `" ".join(raw_desc.split())` (empty string if cell is null/blank).

### Temporal Split & Deduplication

- **Train split:** Cleaned rows with `InvoiceDate < 2011-10-01 00:00:00`.
- **Test split:** Cleaned rows with `InvoiceDate >= 2011-10-01 00:00:00`.
- **Distinct invoice-item pairs:** Within each split, deduplicate to distinct `(invoice_id, stock_code)` pairs.
- **Cross-boundary invoice guard:** If any `invoice_id` appears in both train and test after cleaning, exclude that `invoice_id` from test query eligibility (and log the count) so no invoice leaks across the split boundary.

### Train-Only Catalog Construction

1. Count distinct cleaned train invoices per `stock_code` (`train_invoice_count[stock_code]`).
2. Keep all `stock_code` values with `train_invoice_count >= 5` **and** at least one cleaned train row with a non-empty normalized `Description`.
3. For each kept `stock_code`, select its **modal train description** across all cleaned train rows for that `stock_code` with a non-empty normalized description; break frequency ties by lexicographically smallest string.
4. Sort catalog items ascending lexicographically by `stock_code` (`item_id = stock_code`).
5. **Zero-Leakage Invariant:** Test data never enters catalog membership, modal descriptions, train popularity counts, embeddings, tokenizer fitting, or prefix-trie construction.

---

## 4. Description Embeddings (Pinned E4 ONNX Model)

- **Input:** The `N_catalog` catalog modal descriptions only (in sorted `stock_code` order).
- **Model:** Cached pinned [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) ONNX artifacts from E4 (`Apache-2.0`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-dim mean-token pooling + L2 normalization, `max_seq_length=256`, ONNX `CPUExecutionProvider`):
  - `onnx/model.onnx`: `90,405,214` bytes, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`.
  - `tokenizer.json`: `466,247` bytes, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`.
- **Dependency Isolation:** Embedding runs in an optional gitignored `.venv` and writes cached `float32` embeddings `(N_catalog, 384)` (all finite, L2-normalized with `max_abs_norm_error <= 0.001`) plus a metadata sidecar into gitignored `.cache/`. Core `sid_doctor` remains strictly stdlib-only and loads the cached `.npy` offline via `sid_doctor.data.load_embeddings`.

---

## 5. Held-Out Basket Query Construction

1. **Eligible test invoices:** Take all distinct test `invoice_id`s (excluding any cross-boundary train invoice) whose set of distinct cleaned `stock_code`s present in the train catalog has size `n_items` with `3 <= n_items <= 10`.
2. **Deterministic subsampling:** Order eligible test invoices ascending by lowercase hex `SHA-256(invoice_id.encode("utf-8")).hexdigest()`, and take the first `500` invoices (or all eligible invoices if `100 <= n_eligible < 500`).
3. **Deterministic target/context split:** For each selected invoice, let `items` be its `n_items` catalog `stock_code`s sorted ascending lexicographically:
   - `target_idx = int(SHA-256((invoice_id + ":target").encode("utf-8")).hexdigest(), 16) % n_items`
   - `target = items[target_idx]`
   - `context = [item for item in items if item != target]` (`2 <= len(context) <= 9`).
4. **Query vector:** Compute the arithmetic mean of the `context` items' catalog embeddings (`384`-dim) and re-normalize to unit L2 norm (`q = mean_vec / ||mean_vec||_2`; if `||mean_vec||_2 == 0.0`, keep the zero vector).
5. **No-Leakage Invariant:** `target` never contributes to `q`.

---

## 6. Methods & Fixed Hyperparameters

All three methods are evaluated on the exact same selected test queries.

1. **`exact_cosine` (Exact Description-Embedding Upper Reference):**
   - For each query `q`, compute exact float64 cosine similarity `dot(q, e_i)` against every catalog item `i not in context`.
   - Rank descending by similarity; break ties by ascending lexicographical `stock_code`.
   - Emit top `10` item IDs.
2. **`train_popularity` (Query-Blind Popularity Baseline):**
   - Rank all catalog items globally by descending `train_invoice_count[stock_code]`; break ties by ascending lexicographical `stock_code`.
   - For each query, filter out `context` items while preserving global rank order and emit top `10` item IDs.
3. **`rkmeans_constrained` (RK-Means SID Quantization + Trie-Constrained Beam Search):**
   - Tokenizer: `sid_doctor.tokenizer.RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, seed=s, balanced=False)` fitted on the `N_catalog` catalog embeddings (`base_codes` of length `L = 3`, no collision suffix).
   - Fixed grid: `K in {12, 24}` × `seeds = [0, 1, 2]` (`6` fits total; `K=12` has `1,728` base IDs, `K=24` has `13,824` base IDs).
   - Build `sid_doctor.trie.PrefixTrie` from the `N_catalog` catalog `base_codes`.
   - Decode each query `q` with `sid_doctor.decode.constrained_beam_search(trie, score_fn, beam_width=16, num_results=10)` using the zero-parameter telescoping residual-centroid scorer: at level `l` with prefix `(c_0, ..., c_{l-1})`, `r_l = q - sum_{j=0}^{l-1} C_j[c_j]` and `score_fn(prefix)[c] = ||r_l||_2^2 - ||r_l - C_l[c]||_2^2` (maximizing summed step scores minimizes `||q - recon(code)||_2^2`).
   - Emit the `10` predicted SIDs unchanged (no context-dependent re-decoding or filtering).

---

## 7. Evaluation Protocol & Cutoffs

- **Cutoffs:** `ks = [5, 10]`; **primary cutoff: `k = 10`**.
- **Item baselines (`exact_cosine`, `train_popularity`):** Standard single-target `item_hit@k` (`1.0` if `target` in top-`k`, else `0.0`) and `item_ndcg@k` (`1.0 / log2(rank + 1)` for 1-based `rank <= k`, else `0.0`), averaged across queries.
- **RK-Means per-query context-excluded CCE:**
  - For each query `q_i`, construct the query-specific effective catalog `C_excl(q_i)` by removing `context(q_i)` from the global `SidCatalog` (so `target` remains in `C_excl(q_i)` and collision-group sizes `group_sizes_excl[sid]` exclude context items).
  - Evaluate `q_i`'s unchanged `10` SID predictions against `C_excl(q_i)` using `sid_doctor.evaluate.evaluate_predictions(C_excl(q_i), [EvaluationQuery(query_id=invoice_id, target=target, predictions=preds)], ks=[5, 10])` (or exact equivalent per-query CCE scoring).
  - If all catalog items sharing a predicted SID belonged to `context(q_i)`, then `group_sizes_excl[sid] == 0`, so that predicted SID counts as **invalid** under CCE (occupying a SID rank slot and expanding to `0` items).
  - Aggregate across all `N_queries`: mean `sid_hit@k`, `sid_ndcg@k`, `item_hit@k`, `item_ndcg@k`; dataset-level `hit_inflation_ratio@k = mean(sid_hit@k) / mean(item_hit@k)` (`None` if `0`), `ndcg_inflation_ratio@k = mean(sid_ndcg@k) / mean(item_ndcg@k)` (`None` if `0`); pooled `invalid_prediction_rate@k` and `duplicate_prediction_rate@k`; and `colliding_target_query_rate` under `C_excl(q_i)`.
  - **Difference from single global-catalog `evaluate_predictions`:** Calling `sid_doctor.evaluate.evaluate_predictions` once with the single global `SidCatalog` leaves each query's `context(q_i)` items inside collision groups (inflating group sizes and expansion offsets `p`, and yielding `0%` invalid predictions for trie-constrained decoding). Per-query context-excluded CCE aligns the candidate item pool (`Catalog \ context(q_i)`) with `exact_cosine` and `train_popularity` while leaving SID predictions untouched, which can turn context-only SIDs into invalid predictions.

### Required Recorded Artifacts & Diagnostics

Record in the output JSON:
- **Hashes & provenance:** zip byte size and SHA-256, `online_retail_II.xlsx` byte size, ONNX `model.onnx` and `tokenizer.json` SHA-256, cached catalog `.npy` byte size, shape, L2 norm error, and SHA-256.
- **Cleaning & split counts:** raw rows per sheet, dropped rows per filter (invalid date, cancellation invoice, `Quantity <= 0`, `price <= 0`, invalid `StockCode`), distinct `(invoice_id, stock_code)` pairs in train/test, cross-boundary invoices excluded, `N_catalog`, eligible test invoices, selected `N_queries`, context-size distribution.
- **Collision diagnostics (per `K`, per seed, and mean/std/min/max across seeds):** global catalog `unique_catalog_sids`, `pre_suffix_collision_rate = (N_catalog - unique_catalog_sids) / N_catalog`, `max_collision_group_size`, `mean_collision_group_size`, plus effective-catalog `colliding_target_query_rate`, `invalid_prediction_rate@k`, `duplicate_prediction_rate@k`.
- **Full config & stage runtimes (`ms`):** parse/clean, embed, tokenize, decode, evaluate.

---

## 8. Primary Hypothesis, Falsification & Abort Rules

### Primary Hypothesis (Fixed Prior to Any Run)

Let:
- `H_rk24` = mean across seeds `{0, 1, 2}` of `K=24, L=3` `rkmeans_constrained` per-query context-excluded CCE `item_hit@10`,
- `H_pop` = `train_popularity` `item_hit@10`,
- `H_exact` = `exact_cosine` `item_hit@10`.

The preregistered hypothesis holds iff **both** conditions are satisfied:

1. `H_rk24 > H_pop`, **AND**
2. `H_rk24 >= 0.50 * H_exact` (with `H_exact > 0.0`).

### Falsification & Degeneracy Rules

- **Falsified:** Verdict is **`FALSIFIED`** if either condition (1) or (2) fails.
- **Degenerate exact baseline:** If `H_exact == 0.0`, verdict is **`FALSIFIED` (degenerate)** — zero exact cosine retrieval signal cannot support a retention claim.
- **No adaptive changes:** After any outcome is observed, do not modify thresholds, `K`, `L`, `beam_width`, seeds, temporal split, cleaning rules, target selection, or query count.

### Pre-Run Abort & Infeasibility Rules

1. **Data/model integrity abort (no results reported):** Abort before modeling if `online+retail+ii.zip` size != `45,622,418`, zip SHA-256 != `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`, `online_retail_II.xlsx` size != `45,622,278`, or pinned ONNX artifact hashes fail verification.
2. **Infeasibility abort (no outcome claim):** After deterministic cleaning and splitting, if `N_catalog < 500` **or** eligible test queries `< 100`, abort and record status **`INFEASIBLE`** with **no outcome claim** (neither confirmed nor falsified).
3. **Decoder bug abort:** Abort as a code bug if `constrained_beam_search` produces `duplicate_prediction_rate > 0.0`.

---

## 9. Prominent Limitations

- **Zero-parameter scorer, not a trained seq2seq model:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a learned autoregressive seq2seq model or trained generative recommender.
- **Description-only embeddings:** Items are represented solely by modal train text descriptions via `all-MiniLM-L6-v2` (no collaborative filtering, co-occurrence training, price, quantity, or customer history).
- **Single wholesale gift retailer corpus:** UCI Online Retail II reflects one UK online wholesale/gift retailer (2009–2011); results do not generalize across domains or catalogs.
- **Hash-selected basket target:** Holding out one deterministically hashed item from a basket measures basket-completion similarity, not chronological next-item prediction.
- **Small query cap (`<= 500` queries):** Evaluation is capped at `500` held-out test invoices, limiting statistical precision for small differences.
- **CCE uniform-credit assumption:** Fractional item credit under CCE assumes the target item is uniformly likely within its unordered effective collision group.
- **No novelty & no general downstream claim:** CCE is due to Zhang et al. (`arXiv:2605.25330v2`, CIKM 2026); E7 makes no novelty claim and no general downstream recommendation quality claim.
