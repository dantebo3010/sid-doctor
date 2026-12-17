# sid-doctor Python API Guide

`sid-doctor` exports a public, CPU-only, Python 3.10+ standard-library-only API from the top-level `sid_doctor` package (`src/sid_doctor/__init__.py`). Every function and class below runs offline with zero runtime dependencies.

For a complete runnable script covering the core library loop, see [`examples/python_api.py`](examples/python_api.py).

---

## Install & Import

Not on PyPI yet—install directly from git or run from a checkout:

```bash
pip install git+https://github.com/deep1blue/sid-doctor.git
```

Or from a local clone without installing:

```bash
PYTHONPATH=src python3 examples/python_api.py
```

All public symbols documented in this guide are imported directly from `sid_doctor`:

```python
import sid_doctor
```

---

## Quickstart

This snippet (adapted from [`examples/python_api.py`](examples/python_api.py)) generates tiny synthetic embeddings, tokenizes them with Residual K-Means, runs diagnostics, and prints the resulting metrics:

```python
from sid_doctor import RKMeansTokenizer, diagnose, generate_synthetic_embeddings

dataset = generate_synthetic_embeddings(
    n_items=60, dim=12, n_clusters=6, cluster_std=0.45, skew=0.8, seed=42
)
tok = RKMeansTokenizer(levels=3, codebook_size=6, max_iter=20, seed=42).fit_transform(dataset)
diag = diagnose(tok, n_samples=200, temperature=0.7, seed=42)

print(f"health_score={diag.health_score}/100 (grade={diag.health_grade})")
print(f"pre_suffix_collisions={diag.collision_count}/{diag.n_items} ({diag.collision_rate:.2%})")
print(
    f"invalid_rate: uniform={diag.unconstrained_uniform_invalid_rate:.2%}, "
    f"trie={diag.trie_constrained_invalid_rate:.2%}"
)
```

Actual output from running `PYTHONPATH=src python3 examples/python_api.py` on that exact synthetic setup (`60` items, `12` dims, `6` skewed Gaussian clusters, `cluster_std=0.45`, `skew=0.8`, `L=3`, `K=6`, `max_iter=20`, `seed=42`, `n_samples=200`, `temperature=0.7`):

```text
[2] Diagnostics (L=3, K=6, seed=42):
    health_score=75.4/100 (grade=B)
    pre_suffix_collisions=14/60 (23.33%), max_bucket=3
    mean_codebook_utilization=100.00%
    mse=19.4194 -> 1.1879 (final_relative_mse=0.0612)
    invalid_rate: uniform=78.50%, temp=69.00%, trie=0.00%
```

---

## 1. Diagnose Embeddings

Tokenize a `Dataset` of item embeddings and compute collision, utilization, prefix-imbalance, reconstruction-MSE, and decoding-validity diagnostics.

### Key Exports & Signatures

- `generate_synthetic_embeddings(n_items=300, dim=16, n_clusters=10, cluster_std=0.45, skew=0.0, seed=42) -> Dataset`
  Deterministic clustered Gaussian-like synthetic embeddings.
- `RKMeansTokenizer(levels=3, codebook_size=12, max_iter=20, seed=42, balanced=False)`
  Pure-Python Residual K-Means tokenizer. Call `.fit_transform(dataset) -> TokenizationResult`.
  Setting `balanced=True` enables a greedy per-level capacity cap (`ceil(n / k)` per cluster); it is a greedy heuristic (not optimal transport / Sinkhorn).
- `ProductQuantizationTokenizer(levels=3, codebook_size=12, max_iter=20, seed=42)`
  Independent subspace k-means baseline using `subspace_slices(dim, levels)`. Call `.fit_transform(dataset) -> TokenizationResult`.
- `RandomCodeTokenizer(levels=3, codebook_size=12, seed=42)`
  Uniform-random baseline (`level_mse` is empty, `initial_mse=0.0`). Call `.fit_transform(dataset) -> TokenizationResult`.
- `diagnose(result, n_samples=500, temperature=0.7, seed=42, runtime_ms=0.0, metadata=None) -> DiagnosticReport`
  Computes full diagnostics for a `TokenizationResult`.
- `PrefixTrie(codes=())`
  Prefix trie over discrete SID tuples with `.insert(code)`, `.contains(code)`, `.valid_next_tokens(prefix=())`, and `.sample_constrained(rng, temperature=1.0, level_logits=None)`. Supported construction/mutation entry points are `PrefixTrie.__init__`, `.insert()`, `trie_from_dict()`, and `load_trie()`; fixed-length and token invariants are tracked incrementally, and anomalies introduced via `.insert()` fall back to full traversal validation. Direct manual mutation of `trie.root` or `TrieNode` internals is unsupported and may bypass tracked-invariant validation fast paths.
- `trie_to_dict(trie, *, n_items=None) -> dict[str, Any]` / `serialize_trie(trie, *, n_items=None) -> str`
  Serialize a non-empty fixed-length `PrefixTrie` to a versioned (`TRIE_FORMAT = "sid-doctor.trie"`, `TRIE_FORMAT_VERSION = 1`), deterministic dict or formatted JSON string with numerically sorted canonical integer token keys.
- `trie_from_dict(data) -> PrefixTrie` / `load_trie(path) -> PrefixTrie`
  Strictly validate a portable trie artifact (format/version, canonical non-negative integer token keys, no duplicate JSON keys or non-finite constants, uniform depth `1..MAX_TRIE_LEVELS`, exact `n_unique_codes` and `n_nodes` counts, `MAX_SID_ITEMS` cap) and reconstruct a `PrefixTrie` preserving `contains()` and `valid_next_tokens()` for all prefixes.
- `export_trie_json(trie, output_path, *, n_items=None, force=False) -> Path` / `export_trie_file(input_path, output_path, *, force=False) -> TrieExportReport` / `validate_trie_output_path(output_path, *, input_path=None, force=False, flag="--out") -> Path`
  Export a `PrefixTrie` or SID file (via `load_sids`) to a `.json` trie artifact; validates `.json` extension and overwrite rules before loading input, creates parent directories, and returns a `TrieExportReport` (`format`, `version`, `source`, `output_path`, `n_items`, `n_unique_codes`, `collisions_collapsed`, `levels`, `n_nodes`, `honesty_caveat`, `runtime_ms`).
- `diff_report_files(before_path, after_path) -> DiffReport` / `load_diagnostic_report(path) -> LoadedDiagnosticReport` / `diff_reports(before, after, *, runtime_ms=0.0) -> DiffReport`
  Validate and compute exact `after - before` deltas between two saved `--json` `DiagnosticReport` files.

### Key Return Fields

- `TokenizationResult`: `item_ids`, `base_codes` (length `L`), `full_codes` (length `L + 1` with collision suffix), `codebooks`, `level_mse`, `initial_mse`, `levels`, `codebook_size`, `source`, `balanced`, and property `n_items`.
- `DiagnosticReport`: `n_items`, `levels`, `codebook_size`, `id_space_size`, `unique_base_codes`, `unique_full_codes`, `collision_count`, `collision_rate`, `colliding_item_rate`, `max_bucket_size`, `dead_codes_per_level`, `codebook_utilization_per_level`, `mean_codebook_utilization`, `prefix_imbalance`, `prefix_entropy`, `prefix_entropy_normalized`, `initial_mse`, `reconstruction_error_per_level`, `final_relative_mse`, `catalog_coverage`, `unconstrained_uniform_invalid_rate`, `unconstrained_temp_invalid_rate`, `trie_constrained_invalid_rate`, `health_score`, `health_grade`, `score_breakdown`, `findings`, `balanced`, plus `.to_dict()`.

### Honesty Caveats

- `health_score` (0–100) is a transparent heuristic summary, not a universal quality metric.
- `RKMeansTokenizer` is pure-Python Residual K-Means, not a neural RQ-VAE. Per-level `balanced=True` bounds cluster size per level only; it does not guarantee unique full IDs and typically increases reconstruction MSE.
- Diagnostic metrics, report diffs, and exported prefix tries make **no downstream retrieval quality claim** (Recall@K, NDCG@K, or MRR). Portable trie artifacts store **unique codes only** (colliding items collapse to one code; run `repair_sids` first if unique per-item IDs are needed), guarantee `0%` invalid IDs only if the decoder actually restricts every step to valid next tokens from the trie, and are built/loaded in memory.

---

## 2. Audit, Compare & Repair Existing Semantic IDs

Use these functions when you already have semantic IDs (from RQ-VAE, TIGER, RK-Means, or any custom tokenizer) and do not need embeddings.

### Key Exports & Signatures

- `SidCatalog(item_ids, codes, source, has_explicit_ids=False)`
  Frozen dataclass holding validated `item_ids: list[str]`, `codes: list[tuple[int, ...]]`, `source: str`, and `has_explicit_ids: bool` (`False` for positional `.npy` and JSON list-of-codes; `True` for explicit-ID files or catalogs labeled via `apply_sid_item_ids`), with properties `n_items` and `levels`.
- `audit_sids(catalog, *, codebook_sizes=None, show_collisions=None, max_item_ids_per_bucket=DEFAULT_MAX_COLLISION_ITEM_IDS, runtime_ms=0.0) -> AuditReport`
  Computes exact (non-sampled) collision, per-level utilization/entropy, per-prefix imbalance, and exact coverage/uniform-invalid metrics. When `show_collisions` is an integer in `[1, MAX_COLLISION_BUCKETS]` (`1,000`), populates `AuditReport.collision_inspection` with the largest colliding buckets (`size >= 2`), capping item IDs per bucket at `max_item_ids_per_bucket` (default `DEFAULT_MAX_COLLISION_ITEM_IDS = 100`, max `MAX_COLLISION_ITEM_IDS = 1,000`). When `show_collisions=None`, `collision_inspection` is `None` and omitted from `.to_dict()`.
- `inspect_collisions(catalog, *, limit, max_item_ids_per_bucket=DEFAULT_MAX_COLLISION_ITEM_IDS) -> CollisionInspection`
  Standalone opt-in collision-bucket inspector returning `CollisionInspection` (`requested_buckets`, `total_colliding_buckets`, `shown_buckets`, `omitted_buckets`, `max_item_ids_per_bucket`, `item_id_sort_order`, `buckets: list[CollisionBucket]`, `note`), where each `CollisionBucket` has `code`, `size`, `item_ids` (lexicographically sorted), and `omitted_item_ids`. Also exports `validate_show_collisions`, `MAX_COLLISION_BUCKETS`, `DEFAULT_MAX_COLLISION_ITEM_IDS`, `MAX_COLLISION_ITEM_IDS`, and `COLLISION_INSPECTION_NOTE`.
- `lookup_prefix(catalog, *, prefix=None, item_id=None, prefix_len=None, limit=DEFAULT_LOOKUP_LIMIT, runtime_ms=0.0) -> LookupReport` / `lookup_file(sid_path, *, prefix=None, item_id=None, prefix_len=None, ids_path=None, limit=DEFAULT_LOOKUP_LIMIT) -> LookupReport`
  Exact prefix lookup on a `SidCatalog` (or SID file via `load_sids` with optional `ids_path` sidecar). Requires exactly one of `prefix` (non-empty sequence of non-negative ints, length `1..levels`) or `item_id` (existing non-empty item ID; `prefix_len` defaults to `levels - 1` if `levels >= 2` else `1`, only valid with `item_id`). Rejects booleans and validates `limit` in `[1, MAX_LOOKUP_LIMIT]` (`10,000`, default `DEFAULT_LOOKUP_LIMIT = 100`) before IO. Returns `LookupReport` (`source`, `n_items`, `levels`, `mode`, `prefix`, `prefix_len`, `query_item_id`, `query_item_code`, `total_matches`, `shown`, `omitted`, `limit`, `unique_full_codes`, `catalog_share`, `item_id_sort_order`, `matches: list[LookupMatch]`, `honesty_caveat`, `runtime_ms`, plus `.to_dict()`). Also exports `LookupMatch`, `parse_prefix_arg`, `validate_prefix`, `validate_prefix_len`, `validate_lookup_limit`, `DEFAULT_LOOKUP_LIMIT`, `MAX_LOOKUP_LIMIT`, and `LOOKUP_HONESTY_CAVEAT`.
- `compare_sids(before, after, *, runtime_ms=0.0) -> CompareReport`
  Compares two `SidCatalog` instances on their common item IDs using prefix/full Adjusted Rand Index (`adjusted_rand_index`) and `O(n)` co-membership pair retention (`compute_pair_retention`).
- `repair_sids(catalog, *, output_path="", runtime_ms=0.0) -> tuple[SidCatalog, RepairReport]`
  Appends one deterministic 0-based suffix token per item (length `L -> L + 1`), sorting items lexicographically by `item_id` within each base-code bucket so output is invariant to input row order.
- `repair_sid_file(input_path, output_path, *, force=False, ids_path=None) -> RepairReport`
  Loads a SID file (optionally attaching a UTF-8 item-ID sidecar via `ids_path` for positional `.npy` / JSON list-of-codes inputs), repairs collisions, and writes JSONL (`.jsonl`/`.ndjson` only; refuses to overwrite input, and requires `force=True` to overwrite an existing output file).

### Example (from `examples/python_api.py`)

```python
from sid_doctor import SidCatalog, audit_sids, compare_sids, repair_sids

catalog_a = SidCatalog(item_ids=tok_a.item_ids, codes=tok_a.base_codes, source="synthetic:rkmeans_seed42")
catalog_b = SidCatalog(item_ids=tok_b.item_ids, codes=tok_b.base_codes, source="synthetic:rkmeans_seed7")

audit = audit_sids(catalog_a, codebook_sizes=[6, 6, 6])
cmp = compare_sids(catalog_a, catalog_b)
repaired_catalog, repair = repair_sids(catalog_a)
```

Actual values on the 60-item synthetic setup in `examples/python_api.py` (`L=3, K=6`, `seed=42` vs `seed=7`):
- `audit`: `unique_base_codes=46/60`, `collision_rate=23.33%`, `items_needing_suffix=25`, `min_suffix_alphabet_size=3`, `catalog_coverage=21.30%`, `exact_uniform_unconstrained_invalid_rate=78.70%`.
- `cmp`: `common_items=60`, `prefix_ari[0].ari=0.7663`, `full_code_ari=0.0707`, `exact_full_code_match_rate=1.67%`, `pair_retention_prefix1.f1=0.8087`.
- `repair`: `levels_before=3 -> levels_after=4`, `pre_repair_collision_count=14/60`, `colliding_buckets=11`, `suffix_vocab_size=3`, `post_repair_uniqueness=1.0000`.

### Key Return Fields

- `AuditReport`: `n_items`, `levels`, `codebook_sizes`, `codebook_size_source` (`"user"` or `"inferred"`), `codebook_inferred`, `unique_base_codes`, `collision_count`, `collision_rate`, `colliding_items`, `colliding_item_rate`, `max_bucket_size`, `bucket_size_histogram`, `items_needing_suffix`, `min_suffix_alphabet_size`, `per_level` (`list[LevelAudit]`), `mean_codebook_utilization`, `per_prefix` (`list[PrefixAudit]`), `id_space_size`, `catalog_coverage`, `exact_uniform_unconstrained_invalid_rate`, `trie_constrained_invalid_rate` (`0.0`), `findings`, optional `collision_inspection` (`CollisionInspection | None`, omitted from `.to_dict()` when `None`), plus `.to_dict()`.
- `CompareReport`: `before` / `after` (`FileSummary`), `only_in_before`, `only_in_after`, `common_items`, `prefix_ari` (`list[PrefixAri]`), `full_code_ari`, `exact_full_code_matches`, `exact_full_code_match_rate`, `exact_prefix1_matches`, `exact_prefix1_match_rate`, `pair_retention_prefix1` / `pair_retention_full` (`PairRetention`), `interpretation`, `exact_match_caveat`, plus `.to_dict()`.
- `RepairReport`: `n_items`, `levels_before`, `levels_after`, `unique_base_codes`, `pre_repair_collision_count`, `pre_repair_collision_rate`, `colliding_buckets`, `max_bucket_size`, `suffix_vocab_size`, `items_needing_nonzero_suffix`, `colliding_items`, `colliding_item_fraction`, `extra_tokens_total`, `unique_repaired_codes`, `post_repair_uniqueness`, `ordering_note`, `honesty_caveat`, plus `.to_dict()`.

### Honesty Caveats

- **Inferred codebook size (`audit_sids`)**: When `codebook_sizes=None`, `audit_sids` infers per-level `K` as `max(token) + 1` (`codebook_inferred=True`). Unused codes above the observed max are invisible, inflating reported utilization and coverage. Pass explicit `codebook_sizes` whenever you know your tokenizer's true `K`.
- **No 0–100 health score for audit**: Without embeddings there is no reconstruction MSE term, so `AuditReport` deliberately omits a 0–100 score.
- **Collision inspection scope & privacy (`show_collisions` / `inspect_collisions`)**: Reports exact base-code collisions from the input catalog only (no semantic similarity or downstream retrieval claim). Item IDs come directly from your local input and are emitted only when collision inspection is explicitly requested; both bucket count (`MAX_COLLISION_BUCKETS = 1,000`) and per-bucket IDs (`DEFAULT_MAX_COLLISION_ITEM_IDS = 100`, max `1,000`) are bounded with explicit omitted counts.
- **Prefix lookup scope (`lookup_prefix` / `lookup_file`)**: Exact prefix matching on the input SID file only (no semantic similarity or downstream retrieval claim). Prefix sharing reflects discrete code structure only; for Product Quantization (PQ) codes, prefixes come from independent subspaces rather than coarse-to-fine hierarchies, and lookup cannot determine which tokenizer produced the file.
- **Label invariance (`compare_sids`)**: Code labels are arbitrary; a relabeled identical partition has `0.0%` exact match and `ARI = 1.0`. Use `prefix_ari` / `full_code_ari` rather than exact match to measure partition stability.
- **Arbitrary repair suffixes (`repair_sids`)**: Suffix repair guarantees unique IDs (`post_repair_uniqueness == 1.0`), but the appended suffix is semantically arbitrary (lexicographic item-ID order), does not fix semantic crowding, and carries no downstream retrieval quality claim.

---

## 3. Codebook Planning

Estimate expected occupancy and collisions under the exact balls-into-bins (uniform-random) model before fitting a tokenizer.

### Key Exports & Signatures

- `estimate_codebook(n_items, levels=3, codebook_size=16) -> CodebookEstimate`
  Exact uniform-random expectations for a single `(N, L, K)` configuration.
- `recommend_codebook_size(n_items, levels=3, max_collision_rate=0.05, *, min_k=2, max_k=1_000_000) -> int | None`
  Smallest `K` in `[min_k, max_k]` whose uniform-random expected collision rate is `<= max_collision_rate` (or `None` if unreachable within `max_k`).
- `plan_codebook(n_items, levels=3, *, codebook_size=None, target_collision_rate=0.05, min_k=2, max_k=1_000_000) -> PlanResult`
  Combines `recommend_codebook_size`, optional evaluation of a requested `codebook_size`, and a compact `comparison` list of nearby `CodebookEstimate` rows.

### Example (from `examples/python_api.py`)

```python
from sid_doctor import plan_codebook

plan = plan_codebook(n_items=60, levels=3, codebook_size=6, target_collision_rate=0.05)
print(plan.requested_estimate.expected_collision_rate)    # 0.125116... (12.51%)
print(plan.recommended_codebook_size)                     # 9
print(plan.recommended_estimate.expected_collision_rate)  # 0.039413... (3.94%)
```

### Key Return Fields

- `CodebookEstimate`: `n_items`, `levels`, `codebook_size`, `capacity`, `items_per_code`, `expected_occupied`, `expected_colliding_items`, `expected_collision_rate`, `prob_item_shares_code`, `expected_coverage`, `expected_unconstrained_invalid_rate`, `base_bits`, `min_item_bits`, `headroom_bits`, plus `.to_dict()`.
- `PlanResult`: `n_items`, `levels`, `target_collision_rate`, `requested_codebook_size`, `recommended_codebook_size`, `recommended_estimate`, `requested_estimate`, `comparison`, `model_assumption`, `caveat`, plus `.to_dict()`.

### Honesty Caveat

- Uniform-random planning is a **reference baseline only**—not a floor, bound, or prediction for real tokenizers. Real collisions can be **lower** (when balanced/constrained and capacity permits) or **higher** (clustered unconstrained embeddings; e.g., on the 60-item synthetic run above at `L=3, K=6`, actual RK-Means pre-suffix collisions are `23.33%` vs. `12.51%` uniform reference). Always measure on real embeddings with `diagnose(...)`.

---

## 4. Collision-Corrected Evaluation (CCE)

Clean-room implementation of Zhang et al.'s Collision-Corrected Evaluation (*"Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation"*, `arXiv:2605.25330v2`, CIKM 2026) for single-target retrieval predictions.

### Key Exports & Signatures

- `EvaluationQuery(query_id, target, predictions)`
  Frozen dataclass where `predictions` is `tuple[tuple[int, ...], ...]`.
- `load_predictions(path, catalog) -> list[EvaluationQuery]`
  Loads and validates a `.jsonl`, `.ndjson`, `.jsonl.gz`, or `.ndjson.gz` predictions file against a `SidCatalog` (gzipped forms use stdlib `gzip` with bounded chunked reads capped at `MAX_GZIP_DECOMPRESSED_BYTES = 256 MiB`; other `.gz` extensions such as `.json.gz` or `.txt.gz` are rejected; `evaluate_files` sets `predictions_source` to `jsonl.gz:<name>` / `ndjson.gz:<name>` for gzipped inputs).
- `evaluate_predictions(catalog, queries, *, ks=(5, 10), predictions_source="<memory>", runtime_ms=0.0) -> EvaluationReport`
  Computes SID-level and collision-corrected item-level Hit@K and NDCG@K across cutoffs `ks`.
- `evaluate_files(sids_path, predictions_path, *, ks=(5, 10), ids_path=None) -> EvaluationReport`
  Convenience wrapper combining `load_sids` (with optional `ids_path` sidecar for positional catalogs), `load_predictions`, and `evaluate_predictions`.
- `parse_ks_arg(raw) -> list[int]`
  Parses a comma-separated cutoff string such as `"5,10"`.

### Key Return Fields

- `EvaluationReport`: `catalog_source`, `predictions_source`, `n_catalog_items`, `levels`, `unique_catalog_sids`, `n_queries`, `colliding_target_queries`, `colliding_target_query_rate`, `ks`, `per_k` (`list[CutoffMetrics]`), `citation`, `honesty_caveat`, `semantics_note`, plus `.to_dict()`.
- `CutoffMetrics`: `k`, `sid_hit`, `sid_ndcg`, `item_hit`, `item_ndcg`, `hit_inflation_ratio`, `ndcg_inflation_ratio`, `total_predictions`, `invalid_predictions`, `invalid_prediction_rate`, `duplicate_predictions`, `duplicate_prediction_rate`.

### Honesty Caveats

- Single-target queries only; fractional item credit assumes the target item is uniformly likely within its unordered collision group.
- Only the first `K` predictions are evaluated per cutoff (duplicates are not backfilled from rank `K + 1`); invalid SIDs occupy a SID rank and contribute `0` expanded items.
- Metrics describe only the supplied catalog and prediction inputs.

---

## 5. Opt-In Quality Gates

Evaluate user-chosen metric thresholds against a `DiagnosticReport`, `AuditReport`, `CompareReport`, `EvaluationReport`, or metric `Mapping`.

### Key Exports & Signatures

- `build_diagnostic_gates(*, max_collision_rate=None, min_health_score=None, min_codebook_utilization=None) -> list[GateSpec]`
- `build_audit_gates(*, max_collision_rate=None, min_codebook_utilization=None, max_uniform_invalid_rate=None) -> list[GateSpec]`
- `build_compare_gates(*, min_prefix1_ari=None, min_full_code_ari=None) -> list[GateSpec]`
- `build_evaluate_gates(*, ks=None, gate_k=None, min_item_hit=None, min_item_ndcg=None, max_invalid_prediction_rate=None) -> list[GateSpec]`
  Validates finite `[0, 1]` rate thresholds and selects a single cutoff `K` (`gate_k` if supplied, otherwise `max(ks)`), producing cutoff-qualified metric names (`item_hit@K`, `item_ndcg@K`, `invalid_prediction_rate@K`).
- `evaluate_gates(report, specs) -> GateEvaluation`
  Evaluates every supplied gate with inclusive-pass boundaries (`actual <= threshold` for max gates, `actual >= threshold` for min gates).
- `GATE_FAILURE_EXIT_CODE` (`3`): exit code used by the CLI when one or more gates fail.

### Example (from `examples/python_api.py`)

```python
from sid_doctor import build_diagnostic_gates, evaluate_gates

gates = build_diagnostic_gates(max_collision_rate=0.25, min_health_score=70.0)
gate_eval = evaluate_gates(diag, gates)
assert gate_eval.passed  # actual collision_rate=0.2333 <= 0.25, health_score=75.4 >= 70.0
```

### Key Return Fields

- `GateEvaluation`: `passed`, `failed_count`, `total_count`, `results` (`list[GateResult]`), plus `.to_dict()`.
- `GateResult`: `metric`, `flag`, `operator`, `threshold`, `actual`, `passed`, plus `.to_dict()`.

### Honesty Caveat

- Thresholds are user-chosen policy, not universal standards. `health_score` is heuristic, ARI is computed on common items only, passing gates guarantee nothing about downstream Recall/NDCG/MRR, and churn does not by itself prove a worse tokenizer.

---

## 6. Loading & Exporting Files

Load your own embeddings or pre-computed semantic IDs using stdlib-only parsers with built-in validation and safety caps.

### Key Exports & Signatures

- `load_embeddings(path) -> Dataset`
  Loads `.npy` (2-D C-contiguous real numeric arrays, stdlib parser, no `numpy` required), `.npz` (in-memory stdlib `zipfile`, `embeddings.npy` or single `.npy` member, plus optional 1-D fixed-width Unicode/bytes `ids.npy`), `.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, and their gzip-compressed UTF-8 text forms (`.json.gz`, `.jsonl.gz`/`.ndjson.gz`, `.csv.gz`, `.tsv.gz`, stdlib `gzip` with bounded chunked reads capped at `MAX_GZIP_DECOMPRESSED_BYTES = 256 MiB`; source labels `json.gz:`, `jsonl.gz:`, `csv.gz:`, `tsv.gz:`; unsupported `.gz` extensions like `.npy.gz`, `.npz.gz`, or `.txt.gz` are rejected). Safety caps: `50,000` items, `512` dims (`.npz`: `16` members, `256 MiB`/member, `512 MiB` total).
- `load_item_ids(path, *, max_items=None, cap_name="MAX_ITEMS") -> list[str]`
  Loads external item IDs from a `.json` list of strings or a line-delimited text file (`max_items` defaults to `MAX_ITEMS=50,000`; SID sidecars pass `MAX_SID_ITEMS=2,000,000`).
- `apply_item_ids(dataset, item_ids) -> Dataset`
  Attaches external IDs to a positional `Dataset` (`has_explicit_ids=False`), rejecting count mismatches, duplicates, or datasets that already have explicit IDs.
- `load_sids(path, *, ids_path=None) -> SidCatalog`
  Loads pre-computed semantic IDs from `.json`, `.jsonl`/`.ndjson`, `.csv`, `.tsv`, their gzip-compressed UTF-8 text forms (`.json.gz`, `.jsonl.gz`/`.ndjson.gz`, `.csv.gz`, `.tsv.gz`, stdlib `gzip` with bounded chunked reads capped at `MAX_GZIP_DECOMPRESSED_BYTES = 256 MiB`; source labels `json.gz:`, `jsonl.gz:`, `csv.gz:`, `tsv.gz:`; unsupported `.gz` extensions like `.npy.gz` or `.txt.gz` are rejected), `.npy` (2-D C-contiguous non-negative integer array, stdlib parser, positional item IDs `"0"`, `"1"`, ...), or `.npz` (in-memory stdlib `zipfile`, `codes.npy` or single `.npy` member, plus optional 1-D fixed-width Unicode/bytes `ids.npy`; safety cap `MAX_SID_ITEMS = 2_000_000`, `.npz` archive caps `16` members, `256 MiB`/member, `512 MiB` total). Pass `ids_path` to attach a UTF-8 item-ID sidecar (plain text one ID per line or `.json` list of strings; row order must match the code rows) to positional `.npy`, `.npz` without `ids.npy`, or JSON/JSON-gzip list-of-codes inputs without converting codes; explicit-ID files (including `.npz` with `ids.npy`) reject `ids_path`. Also exports `MAX_GZIP_DECOMPRESSED_BYTES`.
- `apply_sid_item_ids(catalog, item_ids) -> SidCatalog`
  Attaches external IDs to a positional `SidCatalog` (`has_explicit_ids=False`), rejecting count mismatches, duplicates, empty/whitespace/non-string IDs, or catalogs that already carry explicit IDs.
- `export_sids_jsonl(item_ids, base_codes, path) -> Path`
  Writes base semantic IDs (length `L`, pre-suffix) as JSONL (`.jsonl`/`.ndjson` extension required) suitable for `load_sids` / `audit_sids` / `compare_sids`.
- `parse_code(raw, *, context) -> tuple[int, ...]`
  Parses a single SID from a list of non-negative ints/digit-strings or a delimited string (`-`, `_`, `/`, `:`, or whitespace).
- `codebooks_from_result(result) -> CodebookModel` / `codebooks_to_dict(model) -> dict[str, Any]` / `serialize_codebooks(model) -> str`
  Extract and serialize fitted RK-Means or PQ codebooks to the versioned JSON artifact (`CODEBOOKS_FORMAT = "sid-doctor.codebooks"`, `CODEBOOKS_FORMAT_VERSION = 1`); rejects `random` and empty codebooks. RK-Means centroids have width `dim` (with `balanced: bool`); PQ centroids have subspace widths from `subspace_slices(dim, levels)` (without `balanced`).
- `codebooks_from_dict(data, *, source="") -> CodebookModel` / `load_codebooks(path) -> CodebookModel`
  Strictly validate a versioned codebooks JSON artifact (format/version, exact keys, no booleans where ints/floats are expected, finite numbers only, no duplicate JSON keys or non-finite constants, exact level/K/width shapes, and caps `MAX_CODEBOOK_LEVELS=256`, `MAX_CODEBOOK_DIM=512`, `MAX_CODEBOOK_SIZE=50_000`, `MAX_CODEBOOK_VALUES=10_000_000`).
- `export_codebooks_json(model, output_path, *, input_path=None, force=False, flag="--export-codebooks") -> Path` / `validate_codebooks_output_path(...) -> Path`
  Validate `.json` extension and overwrite rules before writing a deterministic codebooks artifact.
- `encode(codebooks, dataset) -> SidCatalog` / `encode_file(embeddings_path, codebooks_path, output_path, *, ids_path=None, force=False) -> EncodeReport` / `validate_encode_output_path(...) -> Path`
  Assign **base semantic IDs only** (length `L`, no collision suffix) to a `Dataset` using RK-Means sequential residual nearest centroid or PQ independent subspace nearest centroid with lowest-index tie-breaking (rejecting dimension mismatches). `encode_file` loads embeddings (with optional `ids_path`), writes `.jsonl`/`.ndjson` compatible with `load_sids` / `audit_sids` / `repair_sids`, and returns an `EncodeReport` with batch-only collision counts (`batch_unique_codes`, `batch_collision_count`, `batch_collision_rate`, `code_type="base_codes_only"`, `collision_scope="batch_only"`, `honesty_caveat`).
  - **Honesty caveats (`CODEBOOKS_HONESTY_CAVEAT`):** Base codes only (suffixes depend on the full catalog—merge and run `audit_sids`/`repair_sids` after merging); batch-only collision metrics do not reflect collisions against an existing catalog; new embeddings must come from the same embedding model and preprocessing pipeline used to fit the codebooks (only dimension is verified); for balanced RK-Means (`balanced=True`), nearest-centroid encoding does not enforce training `ceil(n/k)` capacity constraints and may differ from training assignments; for unbalanced RK-Means and PQ fits that stop at `max_iter` before Lloyd assignments stabilize, centroids are updated after the final training assignments so nearest-centroid encoding of training embeddings may differ from fitted training base codes; processed in memory with no downstream Recall/NDCG/MRR claim.

---

## 7. Trie-Constrained Beam Search

Standard-library-only Python reference for decoding fixed-length semantic IDs with your own conditional scorer against a `PrefixTrie` (including tries loaded via `load_trie`), plus an unconstrained baseline for side-by-side comparison. (Python API only; there is no CLI command because a score callable cannot be supplied on a CLI.)

For a runnable offline script using a synthetic hand-written scorer, see [`examples/constrained_decoding.py`](examples/constrained_decoding.py).

### Key Exports & Signatures

- `BeamResult(code, score)`
  Frozen dataclass holding a decoded `code: tuple[int, ...]` and summed `score: float`.
- `constrained_beam_search(trie, score_fn, beam_width=8, num_results=None) -> list[BeamResult]`
  Expands only trie-valid next tokens (`trie.valid_next_tokens(prefix)`) across a validated non-empty, fixed-length `PrefixTrie`. Every returned code is guaranteed to satisfy `trie.contains(code)` with no duplicates.
- `unconstrained_beam_search(levels, codebook_size, score_fn, beam_width=8, num_results=None) -> list[BeamResult]`
  Expands all tokens `0..codebook_size - 1` at each level for honest comparison; returned codes **may be invalid semantic IDs** that do not exist in any catalog trie.
- `DEFAULT_BEAM_WIDTH` (`8`), `MAX_BEAM_WIDTH` (`10_000`), `MAX_DECODE_LEVELS` (`256`), `MAX_DECODE_CODEBOOK_SIZE` (`100_000`), `DECODE_HONESTY_CAVEAT`
  Defaults, safety caps, and honesty caveat constant.

### `score_fn` Contract & Validation

- `score_fn(prefix)` receives a `tuple[int, ...]` (starting with `()` at level 0) and must return a `Mapping` from integer token to conditional score (e.g., log-probability) for the next level.
- Every token actually needed at that step (`trie.valid_next_tokens(prefix)` for constrained search; `0..codebook_size - 1` for unconstrained search) must be present with a finite real number (`bool`, `NaN`, `Inf`, `-Inf`, and non-numbers raise `ValueError` naming the prefix and token). Extra tokens in the mapping (such as a full model vocabulary) are ignored.
- `beam_width`, `num_results`, `levels`, and `codebook_size` must be strict positive ints (rejecting `bool`s) within the documented caps. `num_results` defaults to `beam_width`, cannot exceed `beam_width`, and returns fewer items without duplicates if the trie contains fewer than `num_results` codes.
- Deterministic ordering everywhere (including during beam pruning): higher total score first, breaking ties by lexicographically smaller `code`.

### Example Output (Synthetic Hand-Written Scorer)

Actual output from running `PYTHONPATH=src python3 examples/constrained_decoding.py` (6 valid codes out of `4^3 = 64`, `beam_width=4`, `num_results=4`, using a **synthetic hand-written scorer, not a trained model**):

```text
Unconstrained beam search (tokens 0..3, may return INVALID IDs):
  #1 code=(1, 3, 2)  score=-0.40  [INVALID]
  #2 code=(0, 1, 2)  score=-1.00  [VALID]
  #3 code=(1, 2, 3)  score=-1.20  [VALID]
  #4 code=(0, 1, 3)  score=-1.30  [VALID]

Trie-constrained beam search (valid next tokens only):
  #1 code=(0, 1, 2)  score=-1.00  [VALID]
  #2 code=(1, 2, 3)  score=-1.20  [VALID]
  #3 code=(0, 1, 3)  score=-1.30  [VALID]
  #4 code=(1, 0, 1)  score=-1.60  [VALID]

Summary: unconstrained invalid=1/4, constrained invalid=0/4.
```

### Honesty Caveats

- **Approximate search:** beam search is approximate; a narrow `beam_width` can prune the globally highest-scoring code before the final level.
- **Raw score summation:** step scores are summed directly as supplied by `score_fn` with no normalization (no log-softmax) and no length penalty (all semantic IDs in this project have fixed length).
- **Validity scope & no quality claim:** `unconstrained_beam_search` may return invalid IDs; `constrained_beam_search` guarantees 0% invalid IDs only because every step is restricted to trie-valid next tokens. No model training and no downstream retrieval quality (Recall@K, NDCG@K, or MRR) is claimed.
- **Unsupported internal trie mutation:** `constrained_beam_search` uses an O(1) tracked-invariant validation fast path for `PrefixTrie` instances built or mutated only via `PrefixTrie.__init__`, `insert()`, `trie_from_dict()`, or `load_trie()` (anomalies introduced via `insert()` fall back to full traversal validation). Direct manual mutation of `trie.root` or `TrieNode` internals is unsupported and may bypass tracked-invariant validation.
