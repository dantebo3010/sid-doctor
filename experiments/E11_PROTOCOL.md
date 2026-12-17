# Preregistered Experiment E11 Protocol: Second-Corpus Replication of Collaborative vs. Text RK-Means SID Retention on Wikimedia Wikipedia Clickstream (Not Yet Run)

- **Status:** `PREREGISTERED — NOT RUN` (preregistered prior to any E11 code, dataset inspection, or outcome metrics; only the compressed source file byte size and SHA-256 have been verified — no dataset contents inspected and no dataset statistics or outcome metrics computed)
- **Preregistration Governance:** All design choices, parsing/cleaning rules, subsampling and split hashes, catalog and query construction rules, vector construction recipes, hyperparameters, abort checks, and hypothesis thresholds below are fixed before any E11 code is written or executed. No design or threshold changes are permitted after any outcome is observed. Any implementation bug fix that does not alter the preregistered design must be explicitly logged alongside the results. Negative or degenerate results will be reported honestly.

---

## 1. Research Question, Prior-Result Motivation & Related-Work Scope

### Prior-Result Motivation

On UCI Online Retail II (prior raw results JSONs):
- **E7 (description-only `all-MiniLM-L6-v2`, `384`-dim):** `exact_cosine` `item_hit@10 = 0.202`, RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10 = 0.06423583268583268`, exact retention ratio `= 0.31799917171204295`.
- **E8 (train-only collaborative incidence eigendecomposition, `128`-dim):** `collab_exact_cosine` `item_hit@10 = 0.198`, RK-Means `K=24, L=3` mean per-query context-excluded CCE `item_hit@10 = 0.12333745175205219`, descriptive exact retention ratio `= 0.6229164229901625`. E8's preregistered primary hypothesis was **`FALSIFIED`** because `collab_exact_cosine` (`0.198`) was not strictly greater than E7's `exact_cosine` (`0.202`).

### Research Question

**E11 Question:** On a second, non-retail corpus — Wikimedia Wikipedia Clickstream (English Wikipedia, January 2025 monthly release) — does the **descriptive retention gap** observed between E8 and E7 replicate? Specifically, when both pipelines are evaluated on the exact same held-out source-article queries under RK-Means `K=24, L=3` quantization and trie-constrained zero-parameter residual-centroid beam search with per-query context-excluded CCE, is the collaborative pipeline's exact-retrieval retention ratio (`retention_collab`) strictly greater than the title-text pipeline's exact-retrieval retention ratio (`retention_text`)?

### Scope & Related-Work Boundaries (No Novelty or General Claim)

- **Replication of descriptive retention gap only:** E11 tests only whether the descriptive retention-ratio gap (`retention_collab > retention_text`) replicates on a second corpus. It does not claim that collaborative embeddings are better overall than text embeddings.
- **No novelty claim:** Collision-Corrected Evaluation (CCE) is defined by Zhang et al. (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) and implemented in `sid_doctor.evaluate`.
- **No general or downstream claim:** E11 compares two fixed, unmatched-dimension embedding pipelines (`128`-dim collaborative vs. `384`-dim title-only `all-MiniLM-L6-v2`) under RK-Means SID quantization and a zero-parameter residual-centroid beam scorer on one monthly Wikipedia navigation snapshot. It is not a trained seq2seq generative recommender benchmark and supports no general or downstream retrieval/recommendation claim.

---

## 2. Dataset Provenance, License & Integrity Verification

- **Dataset:** Wikimedia Wikipedia Clickstream — English Wikipedia January 2025 monthly release (`2025-01`).
- **Official Readme:** <https://dumps.wikimedia.org/other/clickstream/readme.html> — states that the dataset consists of `(referer, resource)` pairs extracted from request logs of Wikipedia, is monthly-generated for English, Russian, German, Spanish, and Japanese, and *"All Analytics datasets are available under the Creative Commons CC0 dedication."*
- **Documentation & Canonical Citation:** <https://meta.wikimedia.org/wiki/Research:Wikipedia_clickstream> — canonical/most up-to-date dumps at <https://dumps.wikimedia.org/other/clickstream/>; canonical citation: Ellery Wulczyn, Dario Taraborelli (2015), *Wikipedia Clickstream*, figshare, DOI `10.6084/m9.figshare.1305770`.
- **Upstream Dataset Definition:** One month of main-namespace article requests, with redirects mapped, spider exclusion attempted, and any `(referrer, resource)` pair with `10` or fewer observations removed upstream. Documented 4-column TSV schema:
  - `prev`: mapped referrer
  - `curr`: requested article title
  - `type`: `link` (if referrer and request are both articles and referrer links to request), `external`, or `other`
  - `n`: number of occurrences
- **Source File & Pre-Verified Integrity Targets (checked before any modeling or evaluation):**
  - Source URL: <https://dumps.wikimedia.org/other/clickstream/2025-01/clickstream-enwiki-2025-01.tsv.gz>
  - Local cache path: fetched only to gitignored `.cache/wikimedia_clickstream/clickstream-enwiki-2025-01.tsv.gz`
  - Byte size: `542,546,471` bytes (`542546471`)
  - SHA-256: `8dedd71b0a65a50358a506b35f04bdcda6f954e3874ce07ed88981e834715467`
  - **Inspection boundary:** Dataset contents and outcomes have **NOT** been inspected (only the compressed archive byte size and SHA-256 were verified).
- **Storage, Redistribution & Aggregation Rules:**
  - Never bundled or redistributed in the repository despite the CC0 dedication. Dataset archives and cached `.npy` embedding files live only in gitignored `.cache/`.
  - **Aggregate-only results:** `experiments/results/e11_wikimedia_clickstream.json` must contain aggregate statistics only — **no** article titles, **no** source titles, and **no** per-query rows.

---

## 3. Parsing, Cleaning, Subsampling, Split, Catalog & Query Construction

### 3.1 Streaming Parse & Row-Level Cleaning

Stream-decompress `clickstream-enwiki-2025-01.tsv.gz` line by line without loading the uncompressed file into memory. No header row is assumed per the documented 4-field format; any row failing any rule below is counted by failure reason and skipped.

For each raw line read from the gzip stream:

1. **Line ending & UTF-8 decoding:** Strip only the trailing line ending (`\r\n` or `\n`). Decode strictly as UTF-8; if UTF-8 decoding fails, increment `skipped_malformed_utf8` and skip.
2. **Exact 4-field TSV structure:** Split on `"\t"`. Require `len(fields) == 4`, yielding `(prev, curr, link_type, n_raw)`. Otherwise increment `skipped_malformed_field_count` and skip.
3. **Title handling (deterministic, no surrounding whitespace stripping beyond line ending):** Keep `prev` and `curr` exactly as their raw tab-separated field strings (do **not** strip surrounding whitespace from titles). Require both `prev` and `curr` to be non-empty and not whitespace-only (`prev != "" and prev.strip() != ""` and `curr != "" and curr.strip() != ""`); otherwise increment `skipped_empty_title` and skip.
4. **Internal link filter:** Require `link_type == "link"` (exact match); otherwise increment `skipped_non_link_type` and skip.
5. **Self-loop exclusion:** Require `prev != curr`; otherwise increment `skipped_self_loop` and skip.
6. **Positive integer count `n`:** Require `n_raw` to parse as a strict base-10 integer `> 0` (e.g., ASCII digits only or exact integer with no surrounding whitespace and `int(n_raw) > 0`); otherwise increment `skipped_invalid_count` and skip. The magnitude of `n` is otherwise **unused** — all retained edges are treated as unweighted binary `(prev, curr)` edges.

### 3.2 Deterministic Source Subsample & Edge Deduplication

For bounded CPU and memory usage, apply a deterministic `1/8` subsample **by source title `prev` before retaining edges in memory**:

- Keep source `prev` iff:
  ```python
  int(hashlib.sha256(prev.encode("utf-8")).hexdigest()[:8], 16) % 8 == 0
  ```
- Discard all rows for non-kept sources immediately without retaining them in memory (incrementing `rows_excluded_by_source_subsample`).
- Among kept sources, deduplicate retained `(prev, curr)` pairs to distinct binary edges (storing a `set` of distinct `curr` targets per kept `prev`, and logging `duplicate_edges_skipped` if any duplicate `(prev, curr)` occurs).

### 3.3 Domain Semantics & Source-Disjoint Train/Test Split

- **Prominent Domain-Semantics Note:** Each source article `prev` is modeled as a **"basket"** of its distinct outgoing internal link targets (`curr`) observed during January 2025. This represents **aggregated monthly navigation** across Wikipedia readership, **NOT** individual users, individual sessions, or chronological click sequences.
- **Deterministic source-disjoint split among kept sources:**
  - Assign a kept source `prev` to **`test`** iff:
    ```python
    int(hashlib.sha256(("e11-split:" + prev).encode("utf-8")).hexdigest()[:8], 16) % 5 == 0
    ```
  - Otherwise assign `prev` to **`train`** (~80% train, ~20% test).
- **Zero-Leakage Invariant:** Test sources never enter catalog membership, train popularity counts, collaborative incidence matrices or eigenvectors, tokenizer fitting, or prefix-trie construction. Text embeddings use catalog titles only.

### 3.4 Train-Only Catalog Construction

1. **Provisional catalog:**
   - Count distinct kept **train** sources linking to each target `curr`: `train_source_count[curr]`.
   - Retain all `curr` titles with `train_source_count[curr] >= 10`.
   - Rank descending by `train_source_count[curr]`, breaking ties by ascending lexicographical `curr` (standard Python UTF-8 / Unicode code-point order).
   - Cap at the top `4,000` titles (`provisional_catalog`).
2. **Collaborative-eligible train sources:**
   - For each kept train source `prev`, compute its distinct outgoing targets intersecting `provisional_catalog`.
   - Retain `prev` as a **collaborative-eligible train source** iff `2 <= n_provisional_targets <= 50`.
3. **Final catalog:**
   - Retain all items in `provisional_catalog` that appear in `>= 1` collaborative-eligible train source (`final_catalog`).
   - Sort `final_catalog` ascending lexicographically by title `curr` (`item_id = curr`); this fixed order governs all downstream indexing, vector rows, tokenization, and tie-breaking.
   - **Pre-modeling infeasibility abort:** Abort before modeling if `len(final_catalog) < 1000`.

### 3.5 Held-Out Query Construction

1. **Eligible test sources:** Take all kept **test** sources `prev` whose set of distinct outgoing targets present in `final_catalog` has size `n_items` with `3 <= n_items <= 10`.
2. **Deterministic query selection:**
   - Sort eligible test sources ascending by lowercase hex `hashlib.sha256(prev.encode("utf-8")).hexdigest()`.
   - Take the first `500` eligible test sources (or all eligible sources if `100 <= n_eligible <= 499`).
   - **Pre-modeling infeasibility abort:** Abort before modeling if `n_eligible < 100`.
3. **Deterministic target/context split:**
   - For each selected test source `prev`, let `items` be its `n_items` `final_catalog` targets sorted ascending lexicographically:
     - `target_idx = int(hashlib.sha256((prev + ":target").encode("utf-8")).hexdigest(), 16) % n_items`
     - `target = items[target_idx]`
     - `context = [item for item in items if item != target]` (`2 <= len(context) <= 9`).
   - **No-Leakage Invariant:** `target` never contributes to any query vector.
4. **Query vector per embedding space:**
   - Separately for the text embedding space (`384`-dim) and the collaborative embedding space (`128`-dim), compute the arithmetic mean of the `context` items' cached `float32` catalog vectors accumulated in `float64`, and L2-normalize in `float64`: `q = mean_vec / ||mean_vec||_2`.
   - **Abort** immediately if any selected query produces a zero-norm (`||mean_vec||_2 == 0.0`) or non-finite query vector in either embedding space.

---

## 4. Embedding Spaces (Title-Only Text & Train-Only Collaborative)

### 4.1 Title-Only Text Vectors (Pinned E7 ONNX Model)

- **Input strings:** The `N_catalog` `final_catalog` titles in sorted ascending title order, transformed strictly by replacing `"_"` with `" "` only (`title.replace("_", " ")`). No article body, summary, or category text is used.
- **Model:** Pinned [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) ONNX artifacts identical to E7 (`Apache-2.0`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-dim mean-token pooling + L2 normalization, `max_seq_length = 256`, ONNX `CPUExecutionProvider`):
  - `onnx/model.onnx`: `90,405,214` bytes, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`.
  - `tokenizer.json`: `466,247` bytes, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`.
- **Dependency isolation & caching:** Runs inside an optional gitignored `.venv` and writes cached `float32` embeddings `(N_catalog, 384)` into gitignored `.cache/`. Verify all values are finite and unit L2-normalized (`max_abs_norm_error <= 0.001`; abort otherwise). Use these exact cached `float32` vectors for all downstream text methods.

### 4.2 Train-Only Collaborative Vectors (E8 Recipe Adapted)

Built strictly from the binary incidence between `final_catalog` items and the collaborative-eligible train sources defined in Section 3.4:

1. **Binary incidence matrix `X` (`float64`):**
   - Rows correspond to the `N_catalog` `final_catalog` items in ascending lexicographical title order.
   - Columns correspond to the collaborative-eligible train sources defined in Section 3.4.
   - For each collaborative-eligible train source `j`, recompute `m_j` as the number of distinct `final_catalog` targets of source `j`. (By construction of `final_catalog`, every provisional target of a collaborative-eligible train source enters `final_catalog`, so `m_j >= 2`; as an explicit defensive guard, if any source has `m_j == 0` after projecting to `final_catalog`, exclude it and record `n_collab_sources_excluded_zero_final_targets`.)
   - Entry definition:
     `X[i, j] = 1.0 / sqrt(m_j)` if `final_catalog` item `i` is an outgoing target of source `j`, else `0.0`.
2. **Gram matrix `G` (`float64`):**
   - Compute `G = X @ X.T` in `float64` (symmetric `N_catalog x N_catalog` matrix).
   - Block accumulation over columns (`G = sum_b X_b @ X_b.T` in `float64`) is permitted for memory efficiency **only if** mathematically identical to dense `X @ X.T` and verified by synthetic unit tests before any real run.
   - Record `total_gram_trace = trace(G)` (`float64`).
3. **Symmetric eigendecomposition (`float64`):**
   - Compute symmetric eigendecomposition of `G` in `float64` and order eigenvalues descending: `lambda_0 >= lambda_1 >= ... >= lambda_{N_catalog - 1}`.
   - Select the top `d = 128` eigenpairs `(lambda_r, u_r)` for `r = 0, ..., 127`.
   - Clip negative eigenvalues at `0.0`: `lambda_r_clipped = max(lambda_r, 0.0)`.
   - **Sign canonicalization (identical to E8):** For each eigenvector `u_r`, find `p = argmax_i |u_r[i]|` (breaking exact magnitude ties by smallest row index `i`); if `u_r[p] < 0.0`, replace `u_r` with `-u_r`.
   - Scale by square root of clipped eigenvalue: `E_raw[:, r] = u_r * sqrt(lambda_r_clipped)`.
4. **Pre-normalization validation & L2 normalization:**
   - **Abort** if any row of `E_raw` has zero L2 norm (`||E_raw[i]||_2 == 0.0`) or contains any non-finite value (`NaN` or `Inf`) before normalization.
   - L2-normalize each row in `float64`: `E_unit[i] = E_raw[i] / ||E_raw[i]||_2`.
5. **`float32` caching & eigenvalue summary:**
   - Cast `E_unit` to `float32`, verify all values are finite and unit-normalized (`max_abs_norm_error <= 0.001`; abort otherwise), and save to gitignored `.cache/`.
   - Use these exact cached `float32` vectors for all downstream collaborative methods.
   - Record eigenvalue summary in results JSON: `lambda_0`, `lambda_127`, clipped top-128 eigenvalue sum, `total_gram_trace`, and `captured_trace_fraction = sum_{r=0}^{127} lambda_r_clipped / total_gram_trace`.

---

## 5. Methods & Fixed Hyperparameters

All five methods are evaluated on the exact same `N_queries` selected test queries.

1. **`train_popularity` (Query-Blind Popularity Baseline):**
   - Rank all `final_catalog` items globally by descending `train_source_count[curr]`; break ties by ascending lexicographical title `curr`.
   - For each query, exclude `context` items while preserving global rank order and emit top `10` item IDs.
2. **`text_exact_cosine` (Exact Title-Text Retrieval Reference):**
   - For each query `q_text`, compute exact `float64` cosine similarity `dot(q_text, e_i)` against every `final_catalog` item `i not in context` (using cached `float32` text vectors).
   - Rank descending by similarity; break ties by ascending lexicographical title `curr`; emit top `10` item IDs.
3. **`collab_exact_cosine` (Exact Collaborative Retrieval Reference):**
   - Same as `text_exact_cosine`, using cached `float32` collaborative vectors (`128`-dim) and `q_collab`.
4. **`text_rkmeans_constrained` (Title-Text RK-Means SID Quantization + Trie-Constrained Beam Search):**
   - Tokenizer: `sid_doctor.tokenizer.RKMeansTokenizer(levels=3, codebook_size=K, max_iter=20, seed=s, balanced=False)` fitted on the `N_catalog` cached `float32` text vectors (`base_codes` of length `L = 3`, no collision suffix).
   - Fixed grid: `K in {12, 24}` × `seeds = [0, 1, 2]` (`6` fits total; `K=12` has `1,728` base IDs, `K=24` has `13,824` base IDs).
   - Build `sid_doctor.trie.PrefixTrie` from the `N_catalog` catalog `base_codes`.
   - Decode each query `q_text` with `sid_doctor.decode.constrained_beam_search(trie, score_fn, beam_width=16, num_results=10)` using the zero-parameter telescoping residual-centroid scorer identical to E7/E8 (`r_l = q - sum_{j=0}^{l-1} C_j[c_j]`, `score_fn(prefix)[c] = ||r_l||_2^2 - ||r_l - C_l[c]||_2^2`).
   - Emit the `10` predicted SIDs unchanged (no context-dependent re-decoding or filtering).
5. **`collab_rkmeans_constrained` (Collaborative RK-Means SID Quantization + Trie-Constrained Beam Search):**
   - Identical tokenizer grid (`levels=3`, `K in {12, 24}`, `seeds = [0, 1, 2]`, `max_iter=20`, `balanced=False`, base codes without suffix), `PrefixTrie`, and `constrained_beam_search(beam_width=16, num_results=10)` with the identical zero-parameter telescoping residual-centroid scorer on the cached `float32` collaborative vectors and `q_collab`. Emit the `10` predicted SIDs unchanged.

---

## 6. Evaluation Protocol, Recorded Artifacts & Pre-Execution Tests

### Evaluation Rules (Identical to E7/E8)

- **Cutoffs:** `ks = [5, 10]`; **primary cutoff: `k = 10`**.
- **Item baselines (`train_popularity`, `text_exact_cosine`, `collab_exact_cosine`):** Standard single-target `item_hit@k` and `item_ndcg@k` averaged across `N_queries` (with `context` excluded from candidates).
- **RK-Means per-query context-excluded CCE (`text_rkmeans_constrained`, `collab_rkmeans_constrained`):**
  - For each query `q_i`, remove `context(q_i)` from the global `SidCatalog` to form `C_excl(q_i)`, and evaluate `q_i`'s unchanged `10` SID predictions using `sid_doctor.evaluate.evaluate_predictions` (or exact equivalent per-query CCE helper reused from `run_e7.py`).
  - Predicted SIDs whose catalog members all belong to `context(q_i)` have `group_sizes_excl[sid] == 0` and count as **invalid** under CCE.
  - Aggregate across all `N_queries` per seed and summarize across seeds `{0, 1, 2}`: `mean`, `std` (`ddof=1`), `min`, `max`, and `range`.

### Required Output JSON (`experiments/results/e11_wikimedia_clickstream.json`)

Write strictly **aggregate-only** results to `experiments/results/e11_wikimedia_clickstream.json` (no article titles, no source titles, and no per-query rows):
- **Provenance & integrity hashes:** compressed source file byte size and SHA-256; pinned ONNX `model.onnx` and `tokenizer.json` byte sizes and SHA-256s; catalog fingerprint SHA-256; cached text `.npy` and collaborative `.npy` byte sizes, shapes, dtypes, L2 norm errors, and SHA-256s.
- **Streaming, cleaning, split, catalog & query counts:** total lines read, skipped counts by reason (`malformed_utf8`, `malformed_field_count`, `empty_title`, `non_link_type`, `self_loop`, `invalid_count`), `rows_excluded_by_source_subsample`, `duplicate_edges_skipped`, kept source counts (total, train, test), provisional catalog size, collaborative-eligible train sources (and `n_collab_sources_excluded_zero_final_targets`), `N_catalog`, eligible test sources, `N_queries`, and context-size distribution.
- **Collaborative eigenvalue summary:** `lambda_0`, `lambda_127`, clipped top-128 eigenvalue sum, `total_gram_trace`, `captured_trace_fraction`.
- **Metrics (`k=5` and `k=10`):** `item_hit`, `item_ndcg`, `sid_hit`, `sid_ndcg`, `hit_inflation_ratio`, `ndcg_inflation_ratio`, `invalid_prediction_rate`, `duplicate_prediction_rate` (per seed and seed aggregate).
- **Collision diagnostics:** `unique_catalog_sids`, `pre_suffix_collision_rate`, `max_collision_group_size`, `mean_collision_group_size`, and effective-catalog `colliding_target_query_rate`.
- **Stage runtimes (`ms`):** stream/parse/clean/split, text embedding/cache, collaborative vector build/cache, exact baselines, tokenize, decode, evaluate, and total.
- **Primary hypothesis verdict, retention ratios, and bug-fix log** (empty list if none).

### Pre-Execution Testing Requirement

Unit and integration tests on synthetic data covering streaming gzip TSV parsing and every skip reason, deterministic `1/8` source subsample and `1/5` source-disjoint split hashing, catalog/query selection, block vs. dense `float64` Gram matrix equivalence, sign canonicalization and eigenvalue clipping, all mandatory abort conditions, and end-to-end per-query context-excluded CCE evaluation must be written and pass **before** executing E11 on the real Wikimedia Clickstream file.

---

## 7. Primary Hypothesis, Falsification & Abort Rules

### Primary Hypothesis (Fixed Prior to Any Code or Run)

Let:
- `H_collab_exact` = `collab_exact_cosine` `item_hit@10`
- `H_collab_rk24` = mean across seeds `{0, 1, 2}` of `collab_rkmeans_constrained` (`K=24, L=3`) per-query context-excluded CCE `item_hit@10`
- `H_text_exact` = `text_exact_cosine` `item_hit@10`
- `H_text_rk24` = mean across seeds `{0, 1, 2}` of `text_rkmeans_constrained` (`K=24, L=3`) per-query context-excluded CCE `item_hit@10`

Define the two exact-retrieval retention ratios:
- `retention_collab = H_collab_rk24 / H_collab_exact` (defined iff `H_collab_exact > 0.0`)
- `retention_text = H_text_rk24 / H_text_exact` (defined iff `H_text_exact > 0.0`)

The preregistered primary hypothesis is **`SUPPORTED`** iff **both** conditions hold:

1. `H_collab_exact > 0.0` **AND** `H_text_exact > 0.0`, **AND**
2. `retention_collab > retention_text` (strict inequality).

### Falsification, Degeneracy & Descriptive-Only Rules

- **Falsified:** Verdict is **`FALSIFIED`** otherwise (including `retention_collab <= retention_text`).
- **Degenerate exact baseline:** If `H_collab_exact <= 0.0` or `H_text_exact <= 0.0`, verdict is **`FALSIFIED` (degenerate)** — zero exact cosine retrieval signal makes the retention ratio undefined and cannot support a retention-gap claim.
- **Descriptive-only metrics:** Everything outside the primary hypothesis above — exact-cosine hit levels and their difference, `K=12` results, `k=5` results, NDCG (`item_ndcg`, `sid_ndcg`), SID-level metrics (`sid_hit`), inflation ratios, `train_popularity`, and collision diagnostics — is **descriptive only**.
- **Retention-ratio reporting caveat:** Because a retention ratio (`H_rk24 / H_exact`) divides by the exact baseline, it can favor a representation with a **weaker** exact baseline. Accordingly, exact-cosine levels (`H_collab_exact`, `H_text_exact`) and absolute quantized CCE levels (`H_collab_rk24`, `H_text_rk24`) **must always be reported alongside** `retention_collab` and `retention_text`, and **no "collaborative is better overall" claim** may be made from retention alone.

### Mandatory Abort Rules (No Outcome Claim Reported)

1. **Source integrity abort:** Abort before modeling if `clickstream-enwiki-2025-01.tsv.gz` byte size `!= 542546471` or SHA-256 `!= 8dedd71b0a65a50358a506b35f04bdcda6f954e3874ce07ed88981e834715467`.
2. **Model integrity abort:** Abort before modeling if pinned ONNX `model.onnx` (`90,405,214` bytes, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`) or `tokenizer.json` (`466,247` bytes, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`) fails size or hash verification.
3. **Catalog infeasibility abort:** Abort before modeling and record status **`INFEASIBLE`** (no outcome claim) if `len(final_catalog) < 1000`.
4. **Query infeasibility abort:** Abort before modeling and record status **`INFEASIBLE`** (no outcome claim) if eligible test queries `< 100`.
5. **Vector / norm abort:** Abort if any row of `E_raw` is zero-norm or non-finite before normalization, if cached `float32` text or collaborative vectors contain non-finite values or exceed L2-norm tolerance (`max_abs_norm_error > 0.001`), or if any selected query produces a zero-norm or non-finite query vector in either embedding space.
6. **Decoder bug abort:** Abort as a code bug if `constrained_beam_search` produces `duplicate_prediction_rate > 0.0`.

---

## 8. Prominent Limitations

- **Aggregated monthly navigation baskets, not users or sessions:** A source article's outgoing link targets represent aggregated monthly Wikipedia traffic, not individual users, individual sessions, or chronological sequences.
- **Source-hash subsample (`1/8`) and source-disjoint split (not temporal):** Subsampling `1/8` of source articles and splitting train/test by source hash evaluates cross-article generalization within a single month rather than temporal forecasting.
- **Upstream `<= 10` observation filter:** Wikimedia Clickstream removes all `(referrer, resource)` pairs with `10` or fewer monthly occurrences upstream, biasing the graph toward higher-traffic links.
- **Title-only text embeddings:** Text vectors encode only article titles with underscores replaced by spaces (`title.replace("_", " ")`), omitting article body text, lead sections, and anchor context.
- **Unmatched dimensionality (`128` vs. `384`):** Collaborative vectors are `128`-dim whereas `all-MiniLM-L6-v2` title vectors are `384`-dim; E11 compares two complete pipelines rather than isolating representation signal at matched dimensionality.
- **Zero-parameter scorer, not a trained generative recommender:** The SID predictor is a zero-parameter telescoping residual-centroid beam search over RK-Means codebooks, not a trained autoregressive seq2seq or generative recommender.
- **Popular-item catalog cap (`>= 10` train sources, top `4,000`):** Restricting the catalog to popular targets (`>= 10` train sources, capped at `4,000`) omits long-tail Wikipedia articles.
- **Small evaluation scale (`<= 500` queries, `3` seeds):** Capping queries at `500` and RK-Means fits at `3` seeds limits statistical precision for small differences.
- **Single month and single language:** Uses only English Wikipedia (`enwiki`) for January 2025 (`2025-01`).
- **Retention-ratio caveat:** Retention (`H_rk24 / H_exact`) can favor a weaker exact baseline; exact levels must always be reported alongside, and retention alone supports no "collaborative is better overall" claim.
- **CCE uniform-within-collision-group assumption & citation:** Fractional item credit under CCE assumes uniform target probability within each unordered effective collision group. CCE is due to Zhang et al. (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026).
- **No novelty, general, or downstream claim:** E11 makes no novelty claim, no general representation claim, and no downstream recommendation quality claim.

---

## 9. Implementation Plan

- **Code reuse:** Reuse `experiments/run_e7.py` and `experiments/run_e8.py` code paths wherever possible (pinned ONNX embedding/caching, collaborative eigendecomposition and sign canonicalization, exact cosine evaluation, RK-Means tokenization, trie-constrained residual-centroid beam search, and per-query context-excluded CCE).
- **Streaming, memory-bounded parsing:** Stream `clickstream-enwiki-2025-01.tsv.gz` line by line via stdlib `gzip`, validate row fields, and apply the `1/8` `prev`-hash source subsample **before** retaining any edges in memory. Where helpful for memory bounds, accumulate the `float64` collaborative Gram matrix in source-column blocks and verify mathematical equivalence to dense `X @ X.T` on synthetic data.
- **Stdlib core untouched:** Keep `src/sid_doctor/` strictly stdlib-only and unmodified; isolate `numpy` and ONNX Runtime inside the optional gitignored `.venv` and keep all downloaded data and `.npy` caches inside gitignored `.cache/`.
- **Synthetic tests first:** Implement and pass all synthetic unit/integration tests before running E11 on the real Wikimedia Clickstream archive.
