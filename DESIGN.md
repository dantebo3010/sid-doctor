# sid-doctor Design

`sid-doctor` is intentionally small, deterministic, CPU-only, and built exclusively on the Python 3.10+ standard library.

## Module Layout

```text
src/sid_doctor/
├── __init__.py      # Public package exports and version
├── __main__.py      # `python -m sid_doctor` entry point
├── data.py          # Deterministic synthetic generator + JSON/JSONL/CSV/TSV/NPY loader + safety caps
├── sidfiles.py      # Pre-computed SID file parser (.json, .jsonl/.ndjson, .csv, .npy) & JSONL export
├── audit.py         # Exact pre-computed SID audit & before/after comparison metrics
├── repair.py        # Deterministic collision-suffix repair & exact cost report
├── diff.py          # Strict schema-validated diff between two --json DiagnosticReports
├── evaluate.py      # Collision-Corrected Evaluation (CCE; Zhang et al., arXiv:2605.25330v2)
├── gates.py         # Opt-in CI quality gates (threshold validation, inclusive-pass eval, exit 3)
├── clinc150.py      # Reproducible CLINC150 fetcher/cache/parser + deterministic hashed TF-IDF
├── banking77.py     # Reproducible BANKING77 fetcher/cache/parser (CC-BY-4.0, shared hashed TF-IDF)
├── calculator.py    # Uniform-random occupancy codebook size planner (reference baseline)
├── tokenizer.py     # Residual K-Means (RK-Means) & Product Quantization (PQ) SID tokenizers
├── codebooks.py     # Versioned JSON codebook export/load (`sid-doctor.codebooks` v1) & `encode`
├── trie.py          # PrefixTrie for valid SID membership, constrained decoding & portable JSON export
├── diagnostics.py   # Metric computations, 0-100 health score, plain-English findings
├── report.py        # ASCII terminal formatter, Markdown report card, SVG visual, JSON serializer
└── cli.py           # argparse CLI (`demo`, `check`, `clinc150`, `banking77`, `encode`, `plan`, `audit`, `compare`, `repair`, `trie`, `diff`, `evaluate`)
```

## 1. Data & Safety Caps (`data.py`)

- Synthetic embeddings are generated via `random.Random(seed)`:
  - `n_clusters` centers sampled uniformly in `[-2.0, 2.0]^dim`.
  - Cluster popularity weights follow `1 / (rank + 1) ** skew` (`skew=0.0` is uniform; `skew>0` introduces Zipf-like cluster skew).
  - Item vectors are drawn as `center[d] + rng.gauss(0.0, cluster_std)`.
- Safety caps prevent runaway pure-Python compute:
  - `MAX_ITEMS = 50_000`
  - `MAX_DIM = 512`
  - `MAX_CLUSTERS = 1_000`
- File import (`load_embeddings`) supports `.json` (list of objects, id-to-vector map, or 2D list), `.jsonl`/`.ndjson` (one record per non-blank line: either a bare JSON list of numbers or a JSON object using `"embedding"`, `"vector"`, or `"values"` and an optional `"id"` key, rejecting mixed explicit/implicit IDs, blank-only/empty files, and malformed JSON with line numbers), `.csv` and `.tsv` (shared delimited parser supporting comma or tab delimiters, with or without headers and optional ID column), `.npy` (stdlib-only parser, detected by `.npy` extension or `\x93NUMPY` magic bytes, supporting `.npy` v1.0/v2.0/v3.0 headers parsed via `ast.literal_eval`, 2-D C-contiguous real numeric arrays `float16/32/64` and `int/uint 8/16/32/64` little-/big-endian, assigning row-index IDs `item_00000`, ..., and rejecting object/pickle, `fortran_order=True`, complex, structured, non-2-D, truncated/trailing, non-finite, and over-cap arrays), and `.npz` (stdlib `zipfile` read strictly in memory without extracting to disk; flat `.npy` members only, `STORED`/`DEFLATED` compression only; selects `embeddings.npy` or a sole `.npy` member other than `ids.npy`, plus optional 1-D fixed-width Unicode `U` / UTF-8 bytes `S` `ids.npy` which sets `has_explicit_ids=True` so `--ids` conflicts are rejected; rejects unsafe paths, duplicates, non-`.npy` members, encryption, unsupported compression, object/pickle dtypes, and enforces `MAX_NPZ_MEMBERS = 16`, `MAX_NPZ_MEMBER_BYTES = 256 MiB`, `MAX_NPZ_TOTAL_BYTES = 512 MiB` with bounded streaming reads), validating uniform dimensionality, finite non-boolean float values, and unique non-empty item IDs.

## 2. Residual K-Means Tokenizer (`tokenizer.py`)

For each level `l` in `0 .. levels - 1`:

1. Initialize `K = codebook_size` centroids on the current residual vectors using seeded k-means++-style sampling (distance-squared weighted selection; falls back cleanly to uniform selection if all remaining distances are zero).
2. Run Lloyd's iterations up to `max_iter` (stopping early when assignments stabilize).
   - Default (`balanced=False`): standard nearest-centroid assignment (`O(n * k * d)` time per iteration, `O(n + k * d)` space). Empty clusters retain their previous centroid rather than being forcibly re-seeded so that dead codes are preserved and accurately diagnosed.
   - Opt-in (`balanced=True`, CLI `--balanced` on `demo`, `check`, `clinc150`, `banking77`): **greedy** capacity-constrained assignment capping each cluster at `cap = ceil(n / k)` items per level. Each iteration computes squared Euclidean distance for all `n * k` `(item, centroid)` pairs, sorts by `(sq_dist, item_index, centroid_index)` ascending for deterministic tie-breaking, and assigns each unassigned item to the closest centroid with count `< cap`. Total capacity `k * cap >= n` guarantees every item is assigned. Per-iteration complexity is `O(n * k * (d + log(n * k)))` time and `O(n * k)` extra memory in pure Python; the default `balanced=False` path is untouched. This is a simple greedy heuristic—not optimal transport / not Sinkhorn. Per-level balancing bounds per-level cluster size only; it does **not** guarantee unique full semantic IDs (levels can still combine into collisions), does **not** guarantee better reconstruction (expect an MSE trade-off), and makes no downstream Recall/MRR/NDCG claim.
3. Subtract each item's assigned centroid from its residual vector to form the input for level `l + 1`, and record mean squared L2 norm (`level_mse[l]`).
4. After all `L` levels, append a deterministic collision-disambiguation suffix token (`0, 1, 2, ...`) per unique base code so every item's `full_code` of length `L + 1` is guaranteed unique.

Opt-in Product Quantization (`ProductQuantizationTokenizer`, CLI `--tokenizer pq` on `demo`, `check`, `clinc150`, `banking77`; default `rkmeans`): partitions dimensions into `L` deterministic contiguous slices via `subspace_slices(dim, levels)` and runs standard Lloyd's k-means independently on each subspace. PQ codes are independent subspace codes rather than coarse-to-fine residual prefixes, so level-0 imbalance/entropy and per-level MSE reflect subspace-0 / cumulative subspace quantization rather than a coarse-to-fine hierarchy. `--balanced` is RK-Means only and rejected before IO when combined with `--tokenizer pq`. `RandomCodeTokenizer` is not exposed in the CLI because its reconstruction MSE is undefined. Reports record `tokenizer` across terminal, JSON, Markdown, and SVG outputs, and `sid-doctor diff` handles older reports missing `tokenizer` while warning when two reports used different tokenizers.

## 3. Prefix Trie & Constrained Decoding (`trie.py`)

`PrefixTrie` stores all valid `L`-token base semantic IDs in a tree of `TrieNode(children, is_terminal, count)`.

- **Unconstrained uniform decoding**: draws `L` tokens independently and uniformly from `[0, K)`.
- **Unconstrained temperature decoding**: draws `L` tokens independently from `[0, K)` using temperature-scaled softmax over per-level empirical log-frequency logits (`log(count + 0.1)`).
- **Trie-constrained decoding**: walks from `root` to a leaf, restricting each step's softmax distribution strictly to `sorted(node.children.keys())`. Because every edge exists in the trie and all fixed-length IDs terminate at leaves, the invalid-ID rate is **0.0% by construction** (and verified empirically on every run).
- **Portable JSON export & strict loader (`sid-doctor trie`)**: serializes a non-empty fixed-length `PrefixTrie` into a versioned, deterministic JSON artifact (`format: "sid-doctor.trie"`, `version: 1`, `levels`, `n_items`, `n_unique_codes`, `n_nodes`, and nested `root` object mapping canonical base-10 non-negative integer string token keys in ascending numeric order to child objects, with `{}` leaves at depth `levels`). The loader (`load_trie` / `trie_from_dict`) rejects duplicate JSON keys, non-finite constants, booleans, negative/non-integer or leading-zero token keys, inconsistent depths, empty tries, count mismatches (`n_unique_codes`, `n_nodes`, `n_items < n_unique_codes`), and caps (`MAX_SID_ITEMS`, `MAX_TRIE_LEVELS`). CLI `sid-doctor trie <file> --out <path.json> [--force] [--json]` validates `.json` extension and overwrite rules before loading input, builds and writes the trie in memory, and prints a concise summary (or JSON summary with `--json`). Caveats: stores unique codes only (colliding items collapse; run `repair` first for unique item IDs), 0% invalid IDs hold only if the decoder actually restricts every step to valid next tokens, and no downstream retrieval quality is claimed.

## 4. Exact Metric Definitions (`diagnostics.py`)

Let `N` be `n_items`, `L` be `levels`, `K` be `codebook_size`, and `U` be `unique_base_codes`:

- **Collision rate (pre-suffix)**: `(N - U) / N` (fraction of items needing a non-zero collision suffix). We also report `colliding_item_rate` (fraction of items in buckets with size `> 1`) and `max_bucket_size`.
- **Dead codes per level `l`**: `K - |{code[l] : code in base_codes}|`, with rate `dead[l] / K`.
- **Codebook utilization per level `l`**: `1 - dead[l] / K`, and `mean_codebook_utilization` averaged across levels.
- **Prefix imbalance (level 0)**: `max(active_l0_counts) / median(active_l0_counts)` across non-empty level-0 prefix buckets (`1.0` when perfectly balanced).
- **Prefix entropy (level 0)**: Shannon entropy `H = -sum(p * log2(p))` in bits, normalized by `log2(K)`.
- **Reconstruction error per level `l`**: Mean squared L2 norm of residuals after subtracting level `l`'s centroids, plus `final_relative_mse = level_mse[-1] / initial_mse`.
- **Catalog coverage**: `U / (K ** L)`.

## 5. Health Score (0–100)

```text
score = clamp(0, 100, 100
  - min(30, collision_rate * 60)
  - min(25, mean_dead_code_rate * 35)
  - min(20, max(0, prefix_imbalance - 1.5) * 4)
  - min(15, final_relative_mse * 20)
  - min(10, unconstrained_uniform_invalid_rate * 10)
)
```

Every run exposes the exact `score_breakdown` dictionary in `--json` and `--report` outputs so users can audit every point deducted.

## 6. Real Public Dataset Demos (`clinc150.py`, `banking77.py`)

- **Reproducible fetch & cache:**
  - `clinc150.py` downloads `data_full.json` from the official CLINC150 authors repo (`https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json`, CC BY 3.0) into `.cache/clinc150/data_full.json`, verifying byte size (`2,495,390` bytes) and computing runtime SHA-256. Defaults to the `val` split (`3,000` in-scope utterances across `150` intents).
  - `banking77.py` downloads `test.csv` from the official PolyAI BANKING77 repo (`https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv`, CC-BY-4.0) into `.cache/banking77/test.csv`, verifying byte size (`239,961` bytes) and computing runtime SHA-256. Uses the `test` split (`3,080` utterances across `77` intents).
  - Neither dataset is ever bundled in the repository; both support `--offline` and `--input PATH` for local copies.
- **Unsupervised catalogs:** Intent labels are counted strictly for provenance metadata and are never used to train or supervise the tokenizer.
- **Deterministic hashed TF-IDF:** Tokenizes lowercase word unigrams (and optional bigrams), computes smooth corpus IDF `log((1 + N) / (1 + df)) + 1`, projects features via signed `hashlib.blake2b` hashing (never Python's salted `hash()`), and L2-normalizes every vector. Explicitly disclosed as real-text hashed TF-IDF vectors, not neural embeddings.
- **Data-driven SVG (`format_svg`):** Renders a self-contained SVG diagnostic summary strictly from `DiagnosticReport` values.

## 7. Pre-Computed SID Audit & Comparison (`sidfiles.py`, `audit.py`)

Allows users who already have semantic IDs (e.g., from RQ-VAE, TIGER, or custom tokenizers) to audit one catalog or compare two assignments without embeddings.

### File Parsing & Export (`sidfiles.py`)
- Dispatched strictly by file extension: `.json` (list of objects, `{item_id: code}` map, or list of codes), `.jsonl`/`.ndjson` (one JSON object per non-blank line), `.csv` (required header row with `id`/`item_id` plus either one code column `sid`/`semantic_id`/`code`/`codes` or one integer column per level in file order), `.npy` (reusing `data.py`'s safe stdlib `.npy` v1.0/v2.0/v3.0 parser with `ast.literal_eval` — no pickle/`eval`/`exec` — restricted to 2-D C-contiguous integer arrays of shape `(n_items, levels)` in signed/unsigned 8/16/32/64-bit little-/big-endian dtypes, rejecting floats, booleans, objects, complex/string/structured dtypes, Fortran order, non-2-D/empty/zero-level/truncated/trailing files, and negative tokens), and `.npz` (reusing `data.py`'s hardened in-memory `zipfile` reader and `.npy` stream parsers; selects `codes.npy` or a sole `.npy` member other than `ids.npy`, plus optional 1-D fixed-width Unicode `U` / UTF-8 bytes `S` `ids.npy` under `MAX_SID_ITEMS`, rejecting unsafe paths, duplicates, non-`.npy` members, encryption, unsupported compression, object/pickle dtypes, and enforcing `MAX_NPZ_MEMBERS`/`MAX_NPZ_MEMBER_BYTES`/`MAX_NPZ_TOTAL_BYTES` with bounded reads).
- Codes must have uniform length `L >= 1` across the file; tokens must be non-negative integers (digit strings accepted in text formats; booleans, negatives, floats, and mixed delimiters rejected). Item IDs are coerced to `str` and must be unique and non-empty. `SidCatalog.has_explicit_ids` tracks whether IDs came from the file (`True` for JSON objects/maps, JSONL/NDJSON, CSV, and `.npz` containing `ids.npy`; `False` for positional `.npy`, `.npz` without `ids.npy`, and JSON list-of-codes, which default to `"0"`, `"1"`, ...). Positional catalogs accept an external UTF-8 item-ID sidecar (plain text one ID per line or `.json` list of strings; row order must match the code rows) via `load_sids(path, ids_path=...)`, `apply_sid_item_ids(catalog, item_ids)`, or CLI `--ids` (`audit`, `repair`, `evaluate`) and `--before-ids` / `--after-ids` (`compare`), reusing `data.load_item_ids` validation with `max_items=MAX_SID_ITEMS` and rejecting explicit-ID inputs, count mismatches, duplicates, and empty/whitespace/non-string IDs. Enforces the separate SID cap `MAX_SID_ITEMS = 2_000_000` (independent of the `MAX_ITEMS = 50_000` embedding cap, since `audit` and `compare` are `O(n)`; `.npy` shape/file-size checks also reject truncated/oversized claims before reading payload). Note that SID files are loaded in memory.
- **SID export (`export_sids_jsonl` / `--export-sids PATH`)**: available on `check`, `demo`, `clinc150`, and `banking77`; writes JSONL (`{"id": "<item_id>", "sid": [c0, ..., c_{L-1}]}`) containing **base semantic IDs (pre-suffix, length `L`, excluding the disambiguation suffix)** so `audit` can measure pre-suffix collisions and `compare` can compare base partitions across runs. Requires a `.jsonl` or `.ndjson` extension (validated up front in the CLI) so `audit`/`compare` dispatch the file as JSONL. Follows `--report`/`--svg` file-writing conventions (creates parent directories and overwrites existing target file).
- **Versioned codebook export & encoding (`codebooks.py`, `--export-codebooks PATH`, `sid-doctor encode`)**: serializes fitted RK-Means or PQ codebooks (rejecting `random` and empty codebooks) into a versioned JSON artifact (`format: "sid-doctor.codebooks"`, `version: 1`, `tokenizer`, `levels`, `codebook_size`, `dim`, `balanced` for RK-Means only, and `codebooks` with centroid width `dim` for RK-Means or `subspace_slices(dim, levels)` widths for PQ). The strict loader (`load_codebooks` / `codebooks_from_dict`) mirrors `trie.py` rigor: rejects unknown/missing fields, wrong format/version, booleans where ints or floats are expected, non-finite numbers/constants, duplicate JSON keys, shape/width mismatches, and caps (`MAX_CODEBOOK_LEVELS=256`, `MAX_CODEBOOK_DIM=512`, `MAX_CODEBOOK_SIZE=50_000`, `MAX_CODEBOOK_VALUES=10_000_000`). `encode(codebooks, dataset)` assigns **base codes only** (no collision suffix, because suffixes depend on the full catalog; use `audit`/`repair` after merging) via sequential residual nearest centroid (RK-Means) or independent subspace nearest centroid (PQ) with lowest-index tie-breaking and strict dimension checking. CLI validates `.json` / `.jsonl`/`.ndjson` extensions and overwrite/`--force` rules before heavy work. Caveats: batch-only collision reporting, embedding model/preprocessing must match training (only dimension is checked), balanced RK-Means nearest-centroid encode does not enforce training `ceil(n/k)` capacity constraints and may differ from training assignments, if unbalanced RK-Means or PQ Lloyd iterations stop at `max_iter` before assignments stabilize then centroids are updated after the final training assignments so nearest-centroid encoding of training embeddings may differ from fitted training base codes, in-memory processing, and no downstream retrieval quality claim.

### Exact Audit Metrics (`audit_sids`)
All `audit` metrics are **exact** (no sampling). Let `N` be `n_items`, `L` be `levels`, `K_l` be the codebook size at level `l`, and `U` be `unique_base_codes`:

- **Codebook sizes (`K_0 .. K_{L-1}`)**: if supplied via `--codebook-size` or `--codebook-sizes`, every token at level `l` is validated `< K_l`. If omitted, `K_l` is inferred as `max(token at level l) + 1` and labeled `INFERRED` everywhere, with the explicit caveat that dead codes above the observed maximum are invisible.
- **Pre-suffix collision rate**: `(N - U) / N` (identical definition to `diagnostics.py`).
- **Colliding-bucket item fraction**: `sum(c for c in bucket_sizes if c >= 2) / N`.
- **Bucket-size histogram**: exact map `{bucket_size: count_of_buckets}` sorted by bucket size.
- **Disambiguation suffix**: `items_needing_suffix = sum(c for c in bucket_sizes if c >= 2)` (all items in colliding buckets), and `min_suffix_alphabet_size = max_bucket_size` if `max_bucket_size >= 2` else `0`.
- **Per-level usage & entropy**: `used_codes`, `dead_codes = K_l - used_codes`, `utilization = used_codes / K_l`, Shannon entropy `H_l = -sum(p * log2(p))` in bits, `max_entropy_bits = log2(K_l)` (`0.0` when `K_l = 1`), and `normalized_entropy = H_l / log2(K_l)` (`0.0` when `K_l = 1`, avoiding division by zero).
- **Per-prefix-length `p` in `1..L`**: `unique_prefixes`, `max_bucket`, `median_bucket` (defined over **observed** non-empty prefix buckets), and `imbalance = max_bucket / median_bucket`.
- **ID-space size & exact coverage**: `id_space_size = prod(K_l)` (arbitrary-precision Python `int`; also exported as `id_space_size_str` in JSON; ratio uses log-space fallback above `2^1000` to avoid float `OverflowError`), `catalog_coverage = U / id_space_size`, and `exact_uniform_unconstrained_invalid_rate = 1 - catalog_coverage`. Trie-constrained invalid-ID rate is `0.0` **by construction** (not a sampled measurement).
- **No 0–100 health score**: omitted deliberately because without embeddings there is no reconstruction MSE term, so a comparable score would be misleading.
- **Data-driven audit SVG (`format_audit_svg` / `--svg PATH`)**: renders a self-contained, XML-escaped SVG visual strictly from `AuditReport` values (exact pre-suffix collision rate, max bucket and suffix need, exact catalog coverage and uniform unconstrained invalid rate, `0.00%` trie-constrained invalid labeled by construction, per-level codebook utilization and dead codes, and an inferred-codebook caveat banner when `codebook_inferred` is true; no 0–100 score or grade). Matches `--svg` CLI conventions (creates parent directories, prints `SVG visual written to: <PATH>` in terminal mode, and leaves stdout clean for `--json` / `--report -`).
- **Opt-in collision-bucket inspection (`--show-collisions N`, `inspect_collisions`, `audit_sids(..., show_collisions=N)`)**: omitted by default (`AuditReport.collision_inspection is None`, with the `"collision_inspection"` key omitted from `to_dict()` / `--json` so default terminal, JSON, Markdown, and SVG outputs are byte-for-byte unchanged). Validated before file IO in the CLI (`1 <= N <= MAX_COLLISION_BUCKETS = 1,000`; rejects `0`, negative, booleans, and non-integers; exits `1` on CLI runtime validation). Selects the `N` largest colliding base-code buckets (`size >= 2`) via deterministic ordering (bucket size descending, then code tuple lexicographically ascending) and sorts each bucket's `item_ids` lexicographically (plain Python string sort), bounding per-bucket output at `DEFAULT_MAX_COLLISION_ITEM_IDS = 100` (Python API configurable up to `MAX_COLLISION_ITEM_IDS = 1,000`) with explicit `total_colliding_buckets`, `shown_buckets`, `omitted_buckets`, and per-bucket `omitted_item_ids` counts so truncation is never silent. Rendered in terminal, additive `--json` (`collision_inspection`), and `--report` Markdown outputs (`format_audit_svg` is unchanged; quality gates continue to work alongside it with exit `3`). Exact listing from the input SID file only with no semantic or downstream quality claim; item IDs are the user's own local data and appear in reports only when opted in.
- **Exact prefix lookup (`lookup.py`, `sid-doctor lookup`)**: queries all catalog items matching an explicit `--prefix C0,C1,...` (length `1..levels`) or sharing a queried `--item ITEM_ID`'s prefix (with optional `--prefix-len K` in `1..levels`, defaulting to `levels - 1` if `levels >= 2` else `1`, rejected when paired with `--prefix`). Reuses `load_sids(path, ids_path=...)` (supporting `--ids` sidecars for positional inputs) and validates `--prefix` format, `--prefix-len`, and `--limit` (`DEFAULT_LOOKUP_LIMIT = 100`, `MAX_LOOKUP_LIMIT = 10,000`; rejecting booleans and non-integers) before file IO with clean CLI exit `1`. Returns exact `source`, `n_items`, `levels`, `mode`, resolved `prefix`/`prefix_len`, `query_item_id`/`query_item_code` (item mode), `total_matches`, `shown`, `omitted`, `unique_full_codes`, `catalog_share`, and lexicographically `item_id`-sorted `matches` with full codes (terminal and `--json` only). Caveat: prefix sharing reflects discrete code structure only (no semantic similarity or downstream quality claim); for Product Quantization (PQ) codes, prefixes come from independent subspaces rather than coarse-to-fine hierarchies, and lookup cannot determine which tokenizer produced the SID file.

### Comparison Metrics (`compare_sids`)
Given `before` and `after` catalogs:

- **Item alignment**: computes `common_items`, `only_in_before`, and `only_in_after` (errors if `common_items == 0`), plus a full-file summary (`n_items`, `levels`, `unique_base_codes`, `collision_rate`) for each file.
- **Adjusted Rand Index (ARI)**: reuses `stability.adjusted_rand_index` on common items for each prefix length `1 .. min(L_before, L_after)` and for full codes (valid even when `L_before != L_after`).
- **Exact code match**: fraction of common items with identical full code and identical prefix-1 token, accompanied by the caveat that code labels are arbitrary (a relabeled identical partition has `0.0%` exact match and `ARI = 1.0`).
- **Co-membership pair retention (`compute_pair_retention`)**: computed in `O(n)` from contingency counts `row_sums`, `col_sums`, and `contingency = Counter(zip(labels_before, labels_after))` without enumerating pairs:
  - `pairs_before = sum(C(r, 2))`, `pairs_after = sum(C(c, 2))`, `pairs_both = sum(C(n_rc, 2))`
  - `precision = pairs_both / pairs_after` (`None` / `null` / `n/a` when `pairs_after == 0`)
  - `recall = pairs_both / pairs_before` (`None` / `null` / `n/a` when `pairs_before == 0`)
  - `f1 = 2 * P * R / (P + R)` (`None` / `null` / `n/a` when either `P` or `R` is `None`; `0.0` when both are defined and `pairs_both == 0`).

### Deterministic Collision-Suffix Repair (`repair.py`)
Provides an honest, deterministic uniqueness-repair path for existing semantic IDs with collisions, reusing `load_sids` and `write_sids_jsonl` from `sidfiles.py` (including all validation and `MAX_SID_ITEMS=2,000,000`):

- **Path & format safety (validated before loading input):** `--out` must have a `.jsonl` or `.ndjson` extension, refuses to overwrite the input file (checked via `os.path.samefile` and resolved paths, even with `--force`), and refuses to overwrite an existing `--out` unless `--force` is passed.
- **Deterministic suffixing:** sorts `(item_id, base_code)` pairs lexicographically by `item_id` and appends one 0-based within-bucket rank token (`0, 1, 2, ...`) to every item so all repaired codes have consistent length `L + 1` and both assigned codes and emitted row order are invariant to input row order. Post-repair uniqueness (`unique_repaired_codes == n_items`, `1.0`) is verified in code before writing JSONL.
- **Exact cost report & caveats:** reports `n_items`, `levels_before`/`levels_after`, `unique_base_codes`, `pre_repair_collision_rate = (n - unique) / n`, `colliding_buckets`, `max_bucket_size`, `suffix_vocab_size = max_bucket_size`, `items_needing_nonzero_suffix`, `colliding_item_fraction`, `extra_tokens_total = n_items`, and `post_repair_uniqueness = 1.0`. Explicitly discloses that within-bucket item-ID ordering is deterministic but semantically arbitrary, suffix repair guarantees unique IDs only (does not fix semantic crowding; the suffix token is hard to predict from a query), and no downstream retrieval quality is claimed.

## 8. Diagnostic Report Diff (`diff.py`)

Compares two saved `--json` `DiagnosticReport` files (`before`, `after`) from `demo`, `check`, `clinc150`, or `banking77` using only the Python standard library:

- **Strict validation:** `load_diagnostic_report` / `validate_report_dict` rejects missing/directory/non-UTF-8/malformed JSON inputs, missing required fields, wrong types (rejecting booleans as numbers/ints), and non-finite floats (`NaN`/`Inf`). Optional fields (`runtime_ms`, `balanced`, `metadata`) are handled gracefully when absent in older reports.
- **Exact `after - before` deltas:** computes exact numeric deltas for scalar metrics, elementwise per-level lists (`dead_codes_per_level`, `codebook_utilization_per_level`, `reconstruction_error_per_level`, marked `comparable=False` with a length-mismatch reason when `levels` differ), and key-aligned `score_breakdown` heuristic penalties.
- **Warnings & honesty caveats:** emits config-change warnings whenever `source`, `n_items`, `levels`, `codebook_size`, `balanced`, `decoding_samples`, or `decoding_temperature` differ; notes that sampled invalid-ID rates depend on `decoding_samples`, `decoding_temperature`, and RNG seed; and states explicitly that `diff` issues no better/worse verdict, `health_score` is heuristic only, and no downstream Recall/NDCG/MRR claim is made. Formatted in ASCII, Markdown (`--report PATH`), and JSON (`--json`).

## 9. Collision-Corrected Evaluation (`evaluate.py`)

Clean-room implementation of **Collision-Corrected Evaluation (CCE)** from Zhang et al., *"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026, for single-target queries:

- **Inputs & validation:** reuses `load_sids` from `sidfiles.py` (all catalog formats and `MAX_SID_ITEMS = 2,000,000`). Predictions are loaded from UTF-8 JSONL/NDJSON (blank lines skipped, one JSON object per line: `{"query_id": "...", "target": "<item id>", "predictions": [[int, ...], ...]}`), validating unique non-empty string `query_id`, `target` membership in the catalog, list `predictions` (empty `[]` allowed, yielding `0.0` metrics), exact SID length matching `catalog.levels`, non-negative non-boolean integer tokens, and safety caps (`MAX_EVAL_QUERIES = 500,000`, `MAX_PREDICTIONS_PER_QUERY = 1,000`) with line-numbered errors.
- **Exact CCE & SID-level formulas per cutoff `K`:**
  - Slice strictly to the first `K` predictions (`top_k = predictions[:K]`); duplicates are **not** replaced by rank `K+1`.
  - Let `r` be the 1-based position in `top_k` where the target item's SID first appears (if absent, all metrics are `0.0` for that query/`K`).
  - **SID-level references:** `SID Hit@K = 1` if `r <= K` else `0`; `SID NDCG@K = 1 / log2(r + 1)` if `r <= K` else `0`.
  - **Item-level CCE:** within `top_k[:r - 1]`, deduplicate preserving first occurrence and sum catalog collision-group sizes to get `p = 1 + sum(group_size)`. Invalid SIDs (absent from catalog) have group size `0`, so they occupy a SID rank (affecting `r`) while contributing `0` expanded items to `p`. Let `g = group_size(target_sid) >= 1` and `m = min(g, max(0, K - p + 1))`. Then `ItemHit@K = m / g` and `ItemNDCG@K = (1 / g) * sum_{e=1..m} 1 / log2(p + e)` (`0.0` when `m == 0`).
- **Hygiene, ratios, & caveats:** reports mean metrics over queries, `colliding_target_queries` (`g > 1`), `invalid_predictions`/`invalid_prediction_rate`, and `duplicate_predictions`/`duplicate_prediction_rate` (denominator = total prediction slots evaluated across all queries within the first `K`), plus descriptive `hit_inflation_ratio = SID Hit@K / ItemHit@K` and `ndcg_inflation_ratio = SID NDCG@K / ItemNDCG@K` (`None`/`null`/`n/a` when the item-level denominator is `0`). Explicitly discloses that fractional credit assumes the target item is uniformly likely within its unordered collision group, single-target only, and no claim is made beyond the supplied catalog and prediction files.

## 10. Opt-In CI Quality Gates (`gates.py`)

Allows CI pipelines to fail on metric thresholds without altering default behavior when omitted:

- **Supported commands & flags:**
  - `audit`: `--max-collision-rate` (`collision_rate <= threshold`, `[0, 1]`), `--min-codebook-utilization` (`mean_codebook_utilization >= threshold`, `[0, 1]`), `--max-uniform-invalid-rate` (`exact_uniform_unconstrained_invalid_rate <= threshold`, `[0, 1]`).
  - `compare`: `--min-prefix1-ari` (`prefix1_ari >= threshold`, `[-1, 1]`, resolved from the `prefix_len == 1` entry of `CompareReport.prefix_ari`), `--min-full-code-ari` (`full_code_ari >= threshold`, `[-1, 1]`).
  - `evaluate`: `--min-item-hit` (`item_hit@K >= threshold`, `[0, 1]`), `--min-item-ndcg` (`item_ndcg@K >= threshold`, `[0, 1]`), `--max-invalid-prediction-rate` (`invalid_prediction_rate@K <= threshold`, `[0, 1]`), plus optional `--gate-k INT` (must be in requested `--k`; defaults to `max(ks)`; rejected if supplied without any threshold flag). Only collision-corrected `item_hit`, `item_ndcg`, and `invalid_prediction_rate` from the selected cutoff's `CutoffMetrics` are gated (nullable inflation ratios are excluded).
  - `demo`, `check`, `clinc150`, `banking77`: `--max-collision-rate` (`collision_rate <= threshold`, `[0, 1]`), `--min-health-score` (`health_score >= threshold`, `[0, 100]`), `--min-codebook-utilization` (`mean_codebook_utilization >= threshold`, `[0, 1]`).
- **Validation & evaluation:** all thresholds default to `None` and are validated as finite, non-boolean numbers within range (and `--gate-k` membership in `--k`) before file IO, dataset fetching, or tokenization (`ValueError` -> stderr + exit `1`). `evaluate_gates` resolves metrics from report attributes, metric mappings, `CompareReport.prefix_ari` (`prefix_len == 1`), or `EvaluationReport.per_k` (`<metric>@<K>`), raising `ValueError` if a required metric is missing or non-finite. Boundaries are inclusive-pass (`actual > threshold` fails max gates; `actual < threshold` fails min gates); all supplied gates are evaluated so every failure is reported.
- **Exit codes & artifacts:** `0` = pass or no gates, `1` = runtime/IO/validation error, `2` = CLI usage error (`argparse`), `3` (`GATE_FAILURE_EXIT_CODE`) = one or more gates failed. All requested outputs (`--json`, `--report`, `--svg`, `--export-sids`, terminal) are still emitted on gate failure. `--json` adds an optional top-level `"gates"` object only when gates are supplied (preserving single-object JSON parseability and `sid-doctor diff` compatibility; `evaluate` encodes the cutoff in metric names such as `item_hit@10`); terminal mode appends PASS/FAIL lines (`--report -` sends gate lines to stderr; ARI values are rendered as raw indices, not percentages), and `evaluate --report` includes a `## Quality Gates` Markdown section when gates are supplied.
- **Honesty caveat:** thresholds are user-chosen policy; `health_score` is a heuristic summary (not a universal quality metric); ARI is label-permutation invariant on common items only; `evaluate` metrics describe only the supplied catalog and prediction files; stable assignments and passing gates guarantee nothing about downstream Recall/NDCG beyond those inputs, and churn does not by itself prove a worse tokenizer.
