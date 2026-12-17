# RK-Means CPU Scaling Benchmark

**Scope:** CPU-only, single-threaded pure Python (Python standard library only), measured on **deterministic synthetic vectors** (`sid_doctor.data.generate_synthetic_embeddings`, `n_clusters=16`, `cluster_std=0.45`, `skew=0.0`, `seed=42`).

**Timing scope:** Times `sid_doctor.tokenizer.RKMeansTokenizer.fit_transform` only (excludes synthetic dataset generation), **single run per configuration** (`seed=42`, `L=3`, `K=24`, `max_iter=20`) across catalog sizes (`n=300, 1000, 3000`) and two dimensions:
- `dim=64` (matching the repo's `clinc150` hashed TF-IDF dimension)
- `dim=384` (a common dense-embedding dimension; synthetic vectors only—no specific embedding model is tested or claimed)

## Reproduce

Run from the repository root:

```bash
PYTHONPATH=src python3 benchmarks/rkmeans_scaling.py
```

Raw JSON output is saved to [`results/rkmeans_scaling.json`](results/rkmeans_scaling.json).

## Measured Results (CPU-Only, Pure Python, Synthetic Vectors)

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`; pure-Python RK-Means is single-threaded). Single run per config; wall-clock timings vary run to run depending on CPU load. All 6 configs completed and none were skipped.

| `n` | `dim` | `L` | `K` | `seed` | `max_iter` | Measured Wall Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `300` | `64` | `3` | `24` | `42` | `20` | `1.1274` |
| `1,000` | `64` | `3` | `24` | `42` | `20` | `5.2705` |
| `3,000` | `64` | `3` | `24` | `42` | `20` | `25.0882` |
| `300` | `384` | `3` | `24` | `42` | `20` | `3.61` |
| `1,000` | `384` | `3` | `24` | `42` | `20` | `24.6375` |
| `3,000` | `384` | `3` | `24` | `42` | `20` | `118.7581` |

## Honest Takeaway

- **Tens of seconds or less:** At `dim=64`, all measured sizes up to `n=3,000` (`25.0882 s`) completed in under 30 seconds (`1.1274 s` at `n=300`, `5.2705 s` at `n=1,000`). At `dim=384`, `n=300` (`3.61 s`) and `n=1,000` (`24.6375 s`) also finished in tens of seconds or less.
- **About 2 minutes, not 30 seconds, at `dim=384, n=3,000`:** A single `dim=384, n=3,000` tokenizer fit (`L=3, K=24, max_iter=20, seed=42`) measured **`118.7581 s`** (~2.0 minutes). Dense-embedding catalogs at that size take minutes rather than 30 seconds in pure Python.
- **Multi-seed studies multiply single-fit time:** Running multiple seeds multiplies that cost proportionally—for example, by **arithmetic extrapolation (not measured)**, 5 seeds at `118.7581 s` per fit would take `5 × 118.7581 s = 593.7905 s` (~9.9 minutes).
- **Run-to-run variance, iteration count & real-data caveats:** Each row is a single run per config, and wall-clock timings vary run to run. Actual Lloyd k-means iterations can stop early before `max_iter=20` (which can cause non-linear jumps across `n`), and real-world embedding distributions may converge in more or fewer iterations than these synthetic Gaussian clusters.
- **Skipping RK-Means for pre-computed SIDs:** If you already have semantic IDs from an external tokenizer, `sid-doctor audit` and `sid-doctor compare` skip RK-Means entirely and run in `O(n)` time (up to `MAX_SID_ITEMS=2,000,000`).

---

# Semantic-ID Audit CPU Scaling Benchmark

**Scope:** CPU-only, single-threaded pure Python (Python standard library only), single machine, measured on **deterministic synthetic semantic-ID catalogs** generated into a temporary CSV file (never committed) by `benchmarks/audit_scaling.py` (`L=3`, `K=128`, `active_K=120` leaving 8 dead codes per level, power-law token skew `int(active_K * (u ** 1.35))`, `seed=42`). Sizes `10,000`, `100,000`, `500,000`, and `1,000,000` span two orders of magnitude up to half of `MAX_SID_ITEMS=2,000,000` while exercising low-to-high pre-suffix collision regimes (`0.44%` to `28.83%`).

**Timing scope:** Measures `sid_doctor.sidfiles.load_sids` (CSV) and `sid_doctor.audit.audit_sids` (with explicit `codebook_sizes=[128, 128, 128]`) **separately** (excludes temporary CSV generation), reporting the **median over 3 timed repeats** per size with `gc.collect()` between repeats.

## Reproduce

Run from the repository root:

```bash
PYTHONPATH=src python3 benchmarks/audit_scaling.py
```

Raw JSON output (including per-repeat timings and min/max) is saved to [`results/audit_scaling.json`](results/audit_scaling.json).

## Measured Results (CPU-Only, Pure Python, Synthetic CSV Catalogs)

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`; pure-Python `load_sids` and `audit_sids` are single-threaded) after both the streamed delimited-loader optimization in `src/sid_doctor/sidfiles.py` and the in-memory `audit_sids` optimization in `src/sid_doctor/audit.py`. Median of `3` repeats per size; wall-clock timings vary across machines and CPU load. All 4 sizes completed and none were skipped.

| `n` | `L` | `K` | Repeats | Collision Rate | Max Bucket | CSV Load Median (s) | Audit Median (s) | Audit Throughput (items/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10,000` | `3` | `128` | `3` | `0.0044` | `2` | `0.0139` | `0.0063` | `1,590,352.5` |
| `100,000` | `3` | `128` | `3` | `0.0398` | `4` | `0.1308` | `0.0576` | `1,734,701.3` |
| `500,000` | `3` | `128` | `3` | `0.1685` | `12` | `0.6595` | `0.3229` | `1,548,382.2` |
| `1,000,000` | `3` | `128` | `3` | `0.2883` | `22` | `1.4032` | `0.7087` | `1,410,951.2` |

## Honest Caveats

- **Synthetic, CPU-only, single machine:** These timings measure synthetic CSV catalogs on one Linux `x86_64` host running pure Python `3.12.3`. Wall-clock timings vary with hardware, Python version, OS cache, and concurrent CPU load. No GPU is used, no downstream retrieval quality is measured, and no comparison to other tools is made.
- **CSV load vs. in-memory audit share:** After both the streamed delimited-loader and in-memory `audit_sids` optimizations, CSV `load_sids` takes roughly twice as long as in-memory `audit_sids` across `10,000` to `1,000,000` items (`1.4032 s` vs. `0.7087 s` at `n=1,000,000`, total median `2.1045 s`). Other input formats (`.json`, `.jsonl`, `.npy`, `.npz`, `.gz`) and different level counts `L` or item-ID string lengths will have different I/O and parsing profiles.
- **Linear-regime audit scaling:** In-memory `audit_sids` scaled from `0.0063 s` (`10,000` items) to `0.7087 s` (`1,000,000` items) on this machine (`~1.41M–1.73M` items/s).

## CSV Load Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.sidfiles.load_sids` with `cProfile` on a temporary `500,000`-row synthetic CSV (`L=3, K=128, active_K=120, skew_exponent=1.35, seed=42`, generated by `benchmarks.audit_scaling.write_synthetic_sid_csv`) identified three main hot spots inside `_parse_delimited_stream`:

1. Upfront list materialization of all rows using `any(cell.strip() for cell in row)` (`500,001` `any()` and generator calls).
2. Per-token `_parse_non_negative_int` calls inside a generator expression (`1,500,000` function calls, `4,500,005` `.strip()` calls, `5,000,003` `isinstance()` calls, and `1,500,000` eagerly formatted f-string error contexts unused on valid rows).
3. Allocating `500,000` `"row N"` context strings for `_validate_catalog` duplicate checks.

**Stdlib optimization applied (`src/sid_doctor/sidfiles.py`):** `_parse_delimited_stream` now streams rows directly from `csv.reader` without upfront materialization, skips blank-row scans when `raw_row[id_col].strip()` is non-empty, validates ASCII-digit multi-column tokens via a bounded (`4,096`-entry) validated-token cache with full fallback to `_parse_non_negative_int` (including identical error messages and row/item/column contexts) on any whitespace or invalid token, and uses a fast `set(item_ids)` uniqueness check in multi-column mode (scanning with exact row numbers on duplicates). All validation rules, `MAX_SID_ITEMS`/`MAX_GZIP_DECOMPRESSED_BYTES` caps, header semantics, error messages/contexts, and `.csv`/`.tsv`/`.csv.gz`/`.tsv.gz` behavior are preserved unchanged.

**Earlier before/after comparison (`load_sids` on temporary synthetic CSV, single-machine synthetic, CPU-only, pure Python):**

Measured during the optimization pass on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), median of `3` timed repeats with `gc.collect()` between repeats (same generator and parameters as `benchmarks/audit_scaling.py`). These earlier "Before" and "After" numbers are from that separate delimited-loader comparison run and are distinct from the latest full `benchmarks/audit_scaling.py` rerun reported in the Measured Results table above and saved in `results/audit_scaling.json` (the initial pre-optimization `audit_scaling.json` CSV load medians were `0.0619 s`, `0.5880 s`, `3.4936 s`, and `7.2510 s` at `n = 10k, 100k, 500k, 1M`, and the immediate post-loader rerun recorded `0.0120 s`, `0.1217 s`, `0.6213 s`, and `1.4275 s`):

| `n` | CSV Size (bytes) | Earlier Before Median (s) | Earlier After Median (s) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| `100,000` | `1,978,953` | `0.5961` | `0.1259` | `4.73x` |
| `500,000` | `10,339,618` | `3.5921` | `0.6843` | `5.25x` |
| `1,000,000` | `20,790,409` | `7.5126` | `1.3633` | `5.51x` |

## JSONL Load Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.sidfiles.load_sids` with `cProfile` on temporary synthetic JSONL catalogs (`{"id": "item_<i>", "sid": [c0, c1, c2]}`, `L=3, K=128, active_K=120, skew_exponent=1.35, seed=42`, same token distribution as `benchmarks/audit_scaling.py`, generated in a temporary directory and never committed) showed that at `500,000` rows, `json.loads` accounted for only `~28.6%` of profiled cumulative time (`19,505,271` total function calls), while per-record Python validation overhead dominated:

1. `_extract_object_record` (`~52.6%` of profiled cumulative time): `1,000,000` `next()` + generator expressions for `ID_KEYS`/`CODE_KEYS` lookup, `500,000` `_extract_item_id` calls, and `500,000` `parse_code` calls.
2. Per-token `_parse_non_negative_int` calls inside a generator expression (`1,500,000` calls, `5,000,003` `isinstance()` calls, and eagerly formatted `f"line {line_no}, item {item_id!r}, level {idx}"` strings unused on valid rows).
3. Per-line `json.loads` wrapper overhead (regex whitespace matching in `JSONDecoder.decode` on already-`.strip()`ped lines) and allocating `500,000` `"line N"` context strings for `_validate_catalog`.

**Stdlib optimization applied (`src/sid_doctor/sidfiles.py`):** `_parse_jsonl_stream` now binds `json.JSONDecoder().raw_decode` directly on stripped lines (falling back to `json.loads` on any decode error or trailing data so `JSONDecodeError` messages—including UTF-8 BOM and extra-data errors—remain identical), checks `ID_KEYS`/`CODE_KEYS` in exact precedence order without per-line generator expressions, validates non-empty lists of non-negative `int` tokens directly via `type(tok) is int and tok >= 0` (excluding `bool`, falling back to `parse_code` for strings or any invalid token with identical error messages and line/item/level contexts), and uses a C-level `set(item_ids)` fast path with tracked `has_ragged` for post-loop validation (falling back to the exact line-ordered duplicate-then-ragged scan on any violation). All validation rules, `MAX_SID_ITEMS`/`MAX_GZIP_DECOMPRESSED_BYTES` caps, key aliases, error messages/line contexts, and `.jsonl`/`.ndjson`/`.jsonl.gz`/`.ndjson.gz` behavior are preserved unchanged.

**Before/after comparison (`load_sids` on temporary synthetic JSONL, single-machine synthetic, CPU-only, pure Python):**

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), median of `3` timed repeats with `gc.collect()` between repeats (temporary files only; wall-clock timings vary across machines and CPU load):

| `n` | JSONL Size (bytes) | Before Median (s) | After Median (s) | Speedup | Same-Run CSV Median (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `100,000` | `4,178,941` | `0.6416` | `0.2016` | `3.18x` | `0.1224` |
| `500,000` | `21,339,606` | `3.3025` | `1.0280` | `3.21x` | `0.6322` |

After optimization, profiled function calls at `n = 500,000` dropped from `19,505,271` to `4,005,272`. On these synthetic `L=3` catalogs, CSV remains `~1.6x` faster to load (`0.6322 s` vs. `1.0280 s` at `500,000` items) and roughly half the uncompressed byte size (`10.3 MB` vs. `21.3 MB`), so CSV is still preferable for large pre-computed SID catalogs when both formats are convenient.

## In-Memory Audit Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.audit.audit_sids` with `cProfile` on an in-memory `500,000`-item synthetic `SidCatalog` (`L=3, K=128, active_K=120, skew_exponent=1.35, seed=42`, same token distribution as `benchmarks/audit_scaling.py`, explicit `codebook_sizes=[128, 128, 128]`) identified four main hot spots (`3,070,361` total function calls):

1. Per-level and per-prefix `Counter` calls driven by Python generator expressions (`Counter(code[lvl] for code in catalog.codes)` and `Counter(code[:p_len] for code in catalog.codes)`), accounting for `3,000,006` generator calls and most of the `8` `_collections._count_elements` passes.
2. Redundant full-catalog prefix passes: prefix length `1` duplicated level-`0` token counts, and prefix length `L` duplicated `base_counts = Counter(catalog.codes)`.
3. Per-item codebook bounds/inference scans in `_resolve_codebook_sizes` (`500,000 × 3` Python token checks for explicit `codebook_sizes`, or `L` full-catalog `max(...)` scans for inferred `codebook_sizes=None`).
4. Full-cardinality passes over `base_counts.values()` (`415,747` unique base codes at `500k`) for `colliding_items`, `max_bucket_size`, and `statistics.median` sorting at prefix length `L`, even though `bucket_size_histogram` already holds the exact sorted `{bucket_size: count}` distribution (`~12–22` entries).

**Stdlib optimization applied (`src/sid_doctor/audit.py`):** `audit_sids` now computes per-level token counts once in C via `Counter(map(operator.itemgetter(lvl), codes))` (preserving exact key insertion order and bit-for-bit identical floating-point entropy sums), resolves inferred codebook sizes and validates explicit codebook bounds via per-level `max(counts)` (falling back to the exact item-by-item scan when any token is out of bounds so the first offending `(item_id, level, token)` error message is preserved), derives `colliding_items`, `max_bucket_size`, and prefix-length-`L` median directly from the sorted `bucket_size_histogram`, reuses `level_counters[0]` for prefix length `1` and `base_counts` for prefix length `L`, and uses `Counter(map(operator.itemgetter(*range(p_len)), codes))` for intermediate prefix lengths `1 < p_len < L`. All metric definitions, exact floats, ordering, quality gates, collision inspection behavior, and error cases are preserved unchanged.

**Earlier before/after comparison (`audit_sids` on in-memory synthetic `SidCatalog`, single-machine synthetic, CPU-only, pure Python):**

Measured during the optimization pass on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), interleaved median of `3` timed repeats with `gc.collect()` between repeats (in-memory only; wall-clock timings vary across machines and CPU load). These earlier "Before" and "After" numbers are from that separate interleaved comparison run and are distinct from the full post-optimization `benchmarks/audit_scaling.py` rerun reported in the Measured Results table above and saved in `results/audit_scaling.json` (which replaced the prior `audit_scaling.json` audit medians of `0.0130 s`, `0.1422 s`, `0.7539 s`, and `1.6492 s` with `0.0063 s`, `0.0576 s`, `0.3229 s`, and `0.7087 s` at `n = 10k, 100k, 500k, 1M`):

| `n` | `codebook_sizes` | Before Median (s) | After Median (s) | Speedup | Reduction |
| ---: | --- | ---: | ---: | ---: | ---: |
| `500,000` | `[128, 128, 128]` (explicit) | `0.7030` | `0.3136` | `2.24x` | `55.4%` |
| `500,000` | `None` (inferred) | `0.6468` | `0.3138` | `2.06x` | `51.5%` |
| `1,000,000` | `[128, 128, 128]` (explicit) | `1.6234` | `0.6889` | `2.36x` | `57.6%` |
| `1,000,000` | `None` (inferred) | `1.4794` | `0.6957` | `2.13x` | `53.0%` |

After optimization, profiled function calls at `n = 500,000` (explicit `K`) dropped from `3,070,361` to `479`.

## Semantic-ID Compare Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.audit.compare_sids` with `cProfile` on deterministic synthetic `SidCatalog` pairs (`L=3, K=128, active_K=120, skew_exponent=1.35, seed=42`, realistic churn: ~2% dropped, ~2% added, common items split 45% unchanged / 25% level-2 changed / 15% levels 1–2 changed / 15% all levels changed, `after` item order shuffled; temporary CSVs for CLI load+compare never committed) identified four main hot spots at `n = 500,000` (`8,805,490` total function calls):

1. **Duplicate `Counter` passes (`18` passes for `L=3`, where only `9` are distinct):** `compare_sids` called `adjusted_rand_index` for `p_len = 1, 2, 3`, then again for full codes (duplicating `p_len = 3` when `before.levels == after.levels`), and then `compute_pair_retention` for prefix 1 and full codes (duplicating `p_len = 1` and full-code contingency tables).
2. **Per-bucket Python `_comb2` calls (`4,082,838` calls) and generator steps:** iterating every bucket (including ~85% singletons with `c == 1`) in `adjusted_rand_index` and `compute_pair_retention`.
3. **Redundant alignment dictionaries/lists:** building both `before_map` and `after_map` plus `common_ids` and double-lookup comprehensions, even when `before.item_ids` and `before.codes` are already parallel (or identical to `after.item_ids`).
4. **Repeated prefix slice comprehensions and Python `sum(1 for ...)` loops:** allocating 1-element tuples `[code[:1] ...]` twice and slicing full-length tuples `[code[:L] ...]`.

**Stdlib optimization applied (`src/sid_doctor/audit.py`, `src/sid_doctor/stability.py`):** `compare_sids` now fast-paths identical `item_ids` with zero dict/copy overhead and aligns differing IDs via C-level `map(after_map.get, ...)` + `filter(None, ...)` + `itertools.compress`; computes `(pairs_before, pairs_after, pairs_both)` once per distinct prefix length via a shared `_partition_pair_counts` helper (reusing prefix-1 for `prefix_ari[0]` and `pair_retention_prefix1`, and full-code counts for `full_code_ari`, `pair_retention_full`, `prefix_ari[-1]` when levels match, and catalog summaries when `only_in_before == 0` / `only_in_after == 0`); extracts prefix tokens via `operator.itemgetter` and exact matches via `sum(map(operator.eq, ...))`; and computes `sum(c * (c - 1) for c in counts.values() if c > 1) // 2` with singleton short-circuits in `_sum_comb2_counts` and `adjusted_rand_index`. All metric definitions, exact floats, ordering, quality gates, and error messages are preserved unchanged.

**Before/after comparison (single-machine synthetic, CPU-only, pure Python):**

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), interleaved median of `3` timed repeats with `gc.collect()` between repeats (synthetic temporary/in-memory catalogs only; wall-clock timings vary across machines and CPU load; no downstream retrieval quality or tool comparison claims):

| Workload | `n` | Before Median (s) | After Median (s) | Speedup | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| In-memory `compare_sids` (churned + shuffled) | `200,000` | `1.6271` | `0.7393` | `2.20x` | `54.6%` |
| In-memory `compare_sids` (churned + shuffled) | `500,000` | `4.6752` | `2.2474` | `2.08x` | `51.9%` |
| CSV `load_sids` (both) + `compare_sids` (churned + shuffled) | `200,000` | `2.5377` | `1.3409` | `1.89x` | `47.2%` |
| CSV `load_sids` (both) + `compare_sids` (churned + shuffled) | `500,000` | `6.9912` | `3.5121` | `1.99x` | `49.8%` |
| In-memory `compare_sids` (aligned IDs) | `200,000` | `2.1646` | `0.8203` | `2.64x` | `62.1%` |
| In-memory `compare_sids` (aligned IDs) | `500,000` | `4.5953` | `1.8646` | `2.46x` | `59.4%` |

After optimization, profiled function calls in `compare_sids` at `n = 500,000` (churned + shuffled) dropped from `8,805,490` to `210,988` (`18 -> 9` `Counter` passes).

## Semantic-ID Repair Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.repair.repair_sids` and `sid_doctor.repair.repair_sid_file` (CSV -> JSONL, temporary files never committed) with `cProfile` on deterministic synthetic `L=3` catalogs (`K=128, active_K=120, skew_exponent=1.35, seed=42`, same token distribution as `benchmarks/audit_scaling.py`, pre-repair collision rate `7.48%` / max bucket `6` at `200,000` items and `16.85%` / max bucket `12` at `500,000` items) identified four main hot spots at `n = 500,000`:

1. **`write_sids_jsonl` (`~57%` of end-to-end `repair_sid_file` wall time):** `500,000` per-row `dict` + `list(code)` allocations and `json.dumps` / `JSONEncoder.encode` / `iterencode` Python calls, followed by materializing all `500,000` lines and joining into a single `~22.8 MB` string.
2. **Tuple-pair allocation and Python `lambda` sort key in `repair_sids`:** `sorted(zip(item_ids, codes), key=lambda pair: pair[0])` allocated `500,000` `(item_id, code)` 2-tuples and invoked a Python `lambda` `500,000` times (`2,139,749` total profiled calls on shuffled `500k`).
3. **Per-item unpacking/copying and post-loop scans in `repair_sids`:** `(*base_code, suffix)` list-then-tuple unpacking on every item, `repaired_ids.append(item_id)` inside the loop, three post-loop passes over `seen_counts.values()` (`415,747` unique base codes at `500k`) for `colliding_buckets`, `max_bucket_size`, and `colliding_items`, and redundant `items_needing_nonzero_suffix` incrementing (identically equal to `n_items - unique_base_codes`).
4. **Redundant `len(set(repaired_codes))` verification pass:** hashing all `500,000` repaired 4-tuples into a temporary `set` even though strictly increasing per-`base_code` suffixes (`0, 1, ..., c - 1`) guarantee uniqueness by construction.

**Stdlib optimization applied (`src/sid_doctor/repair.py`, `src/sid_doctor/sidfiles.py`):** `repair_sids` now uses stable index-based sorting `sorted(range(n_items), key=item_ids.__getitem__)` with `list(map(item_ids.__getitem__, order))`, iterates `map(codes.__getitem__, order)` using tuple concatenation with preallocated small suffix tuples (`0..63`), tracks `colliding_buckets`, `colliding_items`, and `max_bucket_size` inline on colliding items only, sets `items_needing_nonzero_suffix = pre_repair_collision_count`, and omits the redundant `set(repaired_codes)` allocation. `write_sids_jsonl` now streams `16,384`-line chunks using `json.encoder.encode_basestring_ascii` and direct integer formatting for exact-`int` tuples (falling back to `json.dumps` for any non-tuple or non-`int` elements, including `bool`, preserving byte-for-byte identical UTF-8 output). All output ordering, exact `RepairReport` fields, error messages, and file-safety checks remain unchanged.

**Before/after comparison (single-machine synthetic, CPU-only, pure Python):**

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), interleaved median of `3` timed repeats with `gc.collect()` between repeats (synthetic temporary/in-memory catalogs only; wall-clock timings vary across machines and CPU load; no downstream retrieval quality or tool comparison claims):

| Workload | `n` | Before Median (s) | After Median (s) | Speedup | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| In-memory `repair_sids` (`item_i` order) | `200,000` | `0.2229` | `0.1172` | `1.90x` | `47.4%` |
| In-memory `repair_sids` (`item_i` order) | `500,000` | `0.5342` | `0.3413` | `1.56x` | `36.1%` |
| In-memory `repair_sids` (shuffled order) | `200,000` | `0.3462` | `0.2391` | `1.45x` | `30.9%` |
| In-memory `repair_sids` (shuffled order) | `500,000` | `1.0501` | `0.8034` | `1.31x` | `23.5%` |
| Temp JSONL `write_sids_jsonl` (`L+1=4`) | `200,000` | `0.6215` | `0.1336` | `4.65x` | `78.5%` |
| Temp JSONL `write_sids_jsonl` (`L+1=4`) | `500,000` | `1.5888` | `0.3430` | `4.63x` | `78.4%` |
| End-to-end `repair_sid_file` (temp CSV -> JSONL) | `200,000` | `1.0727` | `0.5002` | `2.14x` | `53.4%` |
| End-to-end `repair_sid_file` (temp CSV -> JSONL) | `500,000` | `2.8075` | `1.3635` | `2.06x` | `51.4%` |

After optimization, profiled function calls at `n = 500,000` dropped from `2,139,749` to `1,000,011` in `repair_sids` (shuffled) and from `10,643,090` to `8,503,439` in end-to-end `repair_sid_file` (CSV -> JSONL).

## CCE Evaluate Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.evaluate.load_predictions`, `sid_doctor.evaluate.evaluate_predictions`, and end-to-end `sid_doctor.evaluate.evaluate_files` (CSV catalog + JSONL predictions, temporary files never committed) with `cProfile` on a deterministic synthetic `100,000`-item `L=3` catalog (`K=128, active_K=120, skew_exponent=1.35, seed=42`, same generator as `benchmarks/audit_scaling.py`) and synthetic JSONL query sets (`seed=123`, ~70% target hit rate, ~5% invalid SIDs, ~8% duplicate SIDs, ~2% empty and ~3% short prediction lists) identified four main hot spots at `100,000` queries (`n_preds=10`, `ks=(5, 10)`):

1. **Per-prediction Python function/generator/f-string overhead in `_parse_predictions_stream` (`15,205,050` calls; `70.6%` of profiled `load_predictions` cumulative time):** `1,000,000` `_parse_prediction_sid` calls, `1,100,000` generator steps, `7,500,003` `isinstance` calls, `3,100,000` `list.append` calls, and `1,000,000` eagerly formatted error-context f-strings unused on valid rows, plus `json.loads` wrapper regex overhead on already-`.strip()`ped lines.
2. **Per-token `isinstance` validation in `evaluate_predictions` (`6,100,005` `isinstance` calls at `100k × 10 × 3`):** running `isinstance(tok, bool) or not isinstance(tok, int)` on every token, and re-running the entire per-query/per-token validation a second time inside `evaluate_files` right after `load_predictions` had already validated the exact same invariants against the same catalog.
3. **Repeated per-`K` scans of each query's predictions (`_evaluate_query_at_k` called `len(ks) × n_queries` times):** re-allocating `seen = set()` and re-querying `group_sizes.get(sid, 0)` across overlapping prefixes `predictions[:k]` for every cutoff `K` (e.g., `1 + 5 + 10 + 20 = 36` steps instead of `20` for `ks=(1, 5, 10, 20)`).
4. **Per-hit `math.log2` and generator `sum(...)` calls:** recomputing `1.0 / math.log2(d)` for small integer ranks/positions `d` on every hit.

**Stdlib optimization applied (`src/sid_doctor/evaluate.py`):** `_parse_predictions_stream` now binds `json.JSONDecoder().raw_decode` directly on stripped lines (falling back to `json.loads` on any error or trailing data so `JSONDecodeError` messages including UTF-8 BOM and extra-data errors remain identical), validates non-empty string fields without allocating stripped copies, and inline-validates list-of-exact-`int` SIDs directly via `type(tok) is int and tok >= 0` (delegating to `_parse_prediction_sid` with exact `prediction[idx]` context on any invalid element). `evaluate_predictions` now validates via `type(tok) is int` fast paths (preserving `int`/`str` subclass acceptance and exact error messages), scans each query's predictions once across sorted `ks` segments reusing a single `seen` set, uses a capped (`8,192`-entry) precomputed `inv_log2` table with exact left-to-right `sum(inv_log2[p+1:p+m+1])` (and `math.log2` fallback above the cap) to preserve bit-for-bit identical floats, and `evaluate_files` skips redundant re-validation of queries just validated by `load_predictions`. All validation rules, `MAX_EVAL_QUERIES`/`MAX_PREDICTIONS_PER_QUERY`/`MAX_GZIP_DECOMPRESSED_BYTES` caps, duplicate/invalid SID semantics, original-rank and distinct-group CCE definitions (`Zhang et al., arXiv:2605.25330v2`), and error messages remain unchanged.

**Before/after comparison (single-machine synthetic, CPU-only, pure Python):**

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), interleaved median of `3` timed repeats with `gc.collect()` between repeats (synthetic temporary/in-memory catalogs and query sets only; wall-clock timings vary across machines and CPU load; no downstream retrieval quality or tool comparison claims):

| Workload | `n_queries` | `n_preds` / `ks` | Before Median (s) | After Median (s) | Speedup | Reduction |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `load_predictions` (JSONL, `16.7 MB`) | `50,000` | `20` / `(1,5,10,20)` | `1.8433` | `0.9710` | `1.90x` | `47.3%` |
| `evaluate_predictions` (in-memory) | `50,000` | `20` / `(1,5,10,20)` | `1.5150` | `0.6786` | `2.23x` | `55.2%` |
| `evaluate_files` (CSV + JSONL) | `50,000` | `20` / `(1,5,10,20)` | `3.5574` | `1.5264` | `2.33x` | `57.1%` |
| `load_predictions` (JSONL, `19.9 MB`) | `100,000` | `10` / `(5,10)` | `2.1987` | `1.3239` | `1.66x` | `39.8%` |
| `evaluate_predictions` (in-memory) | `100,000` | `10` / `(5,10)` | `1.5725` | `0.7825` | `2.01x` | `50.2%` |
| `evaluate_files` (CSV + JSONL) | `100,000` | `10` / `(5,10)` | `3.9551` | `1.8448` | `2.14x` | `53.4%` |
| `load_predictions` (JSONL, `40.0 MB`) | `200,000` | `10` / `(5,10)` | `4.3604` | `2.5286` | `1.72x` | `42.0%` |
| `evaluate_predictions` (in-memory) | `200,000` | `10` / `(5,10)` | `3.1157` | `1.5047` | `2.07x` | `51.7%` |
| `evaluate_files` (CSV + JSONL) | `200,000` | `10` / `(5,10)` | `7.6154` | `3.4492` | `2.21x` | `54.7%` |

After optimization, profiled function calls at `n_queries = 100,000` (`n_preds=10`, `ks=(5, 10)`) dropped from `15,205,050` to `2,836,665` in `load_predictions` and from `11,499,065` to `3,492,576` in `evaluate_predictions`, with bit-for-bit identical `EvaluationReport` metrics verified across all three workloads.

## Prefix Trie & Constrained Decoding Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.trie` (`PrefixTrie`, `trie_to_dict`, `serialize_trie`, `load_trie`, `export_trie_file`) and `sid_doctor.decode` (`constrained_beam_search`, `unconstrained_beam_search`) with `cProfile` on deterministic synthetic `L=3` catalogs (`K=128, active_K=120, skew_exponent=1.35, seed=42`, same distribution as `benchmarks/audit_scaling.py`; `96,015` unique codes / `110,458` nodes / `2.04 MB` JSON at `n = 100,000`, and `185,042` unique codes / `199,560` nodes / `3.65 MB` JSON at `n = 200,000`; temporary CSV/JSON files never committed) identified five main hot spots at `n = 200,000`:

1. **Full-trie re-validation on every `constrained_beam_search` call (`96.9%` of profiled time; `16,753,142` calls across 20 queries):** `_validate_fixed_length_trie` traversed all `199,560` trie nodes on every decoding call (`O(|trie|)` per query instead of `O(L × beam_width × branching_factor)`), and each step re-walked from `trie.root` via `valid_next_tokens`.
2. **ABC `isinstance(..., Real)` and `key=` lambda overhead in beam search (`_extract_finite_score` / `_run_beam_search`):** per-candidate `numbers.Real` ABC checks (`_abc._abc_instancecheck`) and `heapq.nsmallest(..., key=lambda item: (-item[1], item[0]))` dominated `unconstrained_beam_search` (`63.6%` of profiled time).
3. **Pure-Python indented JSON encoding in `serialize_trie` / `export_trie_file` (`6,929,592` calls):** `json.dumps(..., indent=2)` fell back to pure-Python `_iterencode_dict` (`3,649,448` calls) after allocating `199,560` intermediate `dict`s in `trie_to_dict`.
4. **Repeated canonical token-key parsing and leaf traversals in `load_trie` / `trie_from_dict` (`2,623,419` calls):** `_parse_canonical_token_key` re-validated the same string keys `199,559` times, `_reject_duplicate_keys` built dicts in a Python loop, and `trie_from_dict` pushed/popped and post-order-summed all `185,042` leaves.
5. **Per-node `__dict__` and per-code `insert()` call overhead in `PrefixTrie(codes)`:** `TrieNode` lacked `slots=True` and `PrefixTrie.__init__` invoked `self.insert` `200,000` times.

**Stdlib optimization applied (`src/sid_doctor/trie.py`, `src/sid_doctor/decode.py`):** `TrieNode` now uses `@dataclass(slots=True)`; `PrefixTrie` tracks fixed-length/token invariants incrementally during `__init__`/`insert`/`trie_from_dict` (inlining batch insertion in `__init__` for exact `PrefixTrie` while preserving subclass `insert()` overrides, and falling back to full traversal on any length/token anomaly); `_serialize_trie_with_meta` emits byte-for-byte identical indented JSON directly without intermediate dicts or `_iterencode_dict` (used by `serialize_trie` and `export_trie_file`); `trie_to_dict` and `trie_from_dict` short-circuit leaf parents and cache small integer/string token conversions (`0..4095`), with C-level `dict(pairs)` duplicate detection in `_reject_duplicate_keys`; `_validate_fixed_length_trie` returns the tracked depth in `O(1)` for clean `PrefixTrie` instances; `_run_constrained_beam_search` traverses `TrieNode` directly; and both beam searches inline `type(raw) is float` fast paths and negate scores directly to eliminate the `heapq.nsmallest` key lambda while preserving exact sorted-token error ordering, tie-breaking, caps, and bit-for-bit identical outputs. Validation is identical for tries constructed or mutated through the supported API (`PrefixTrie.__init__`, `insert()`, `trie_from_dict()`, `load_trie()`), with anomalies introduced via `insert()` falling back to full traversal validation; direct manual mutation of `trie.root` or `TrieNode` internals is unsupported and may bypass tracked-invariant validation fast paths (such as `constrained_beam_search`'s `O(1)` check).

**Before/after comparison (single-machine synthetic, CPU-only, pure Python):**

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), interleaved median of `3` timed repeats with `gc.collect()` between repeats (synthetic temporary/in-memory catalogs and synthetic random step scores only; wall-clock timings vary across machines and CPU load; no downstream retrieval quality or tool comparison claims):

| Workload | `n` | Before Median (s) | After Median (s) | Speedup | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| `PrefixTrie(codes)` | `100,000` | `0.3038` | `0.2602` | `1.17x` | `14.3%` |
| `PrefixTrie(codes)` | `200,000` | `0.5533` | `0.4832` | `1.15x` | `12.7%` |
| `trie_to_dict` | `100,000` | `0.1305` | `0.0659` | `1.98x` | `49.5%` |
| `trie_to_dict` | `200,000` | `0.2324` | `0.1099` | `2.11x` | `52.7%` |
| `serialize_trie` | `100,000` | `0.2455` | `0.0739` | `3.32x` | `69.9%` |
| `serialize_trie` | `200,000` | `0.4269` | `0.1325` | `3.22x` | `69.0%` |
| `load_trie` (`2.04 MB` JSON) | `100,000` | `0.3976` | `0.2826` | `1.41x` | `28.9%` |
| `load_trie` (`3.65 MB` JSON) | `200,000` | `0.6800` | `0.4645` | `1.46x` | `31.7%` |
| `export_trie_file` (temp CSV -> JSON) | `100,000` | `0.6646` | `0.4576` | `1.45x` | `31.1%` |
| `export_trie_file` (temp CSV -> JSON) | `200,000` | `1.2417` | `0.8639` | `1.44x` | `30.4%` |
| `constrained_beam_search` (1 query, `bw=16`) | `100,000` | `0.0584` | `0.0014` | `43.19x` | `97.7%` |
| `constrained_beam_search` (20 queries, `bw=16`) | `100,000` | `1.0826` | `0.0151` | `71.50x` | `98.6%` |
| `constrained_beam_search` (1 query, `bw=16`) | `200,000` | `0.1162` | `0.0015` | `78.18x` | `98.7%` |
| `constrained_beam_search` (20 queries, `bw=16`) | `200,000` | `2.3755` | `0.0165` | `143.83x` | `99.3%` |
| `unconstrained_beam_search` (20 queries, `bw=16`, `K=128`) | — | `0.1007` | `0.0304` | `3.31x` | `69.8%` |
| `unconstrained_beam_search` (20 queries, `bw=64`, `K=128`) | — | `0.3869` | `0.1491` | `2.59x` | `61.5%` |

After optimization, profiled function calls at `n = 200,000` dropped from `16,753,142` to `183,582` in `constrained_beam_search` (20 queries, `bw=16`), from `6,929,592` to `330,229` in `serialize_trie`, and from `2,623,419` to `928,999` in `load_trie`, with byte-for-byte identical JSON artifacts and bit-for-bit identical beam search results verified against the pre-optimization implementation.

## Tokenizer & Diagnostics CPU Profiling & Optimization Note (Single-Machine Synthetic)

Profiling `sid_doctor.tokenizer` (`RKMeansTokenizer` with `balanced=False`/`True`, `ProductQuantizationTokenizer`) and `sid_doctor.diagnostics.diagnose` with `cProfile` on deterministic synthetic embeddings (`sid_doctor.data.generate_synthetic_embeddings`, `n_clusters=16, cluster_std=0.45, skew=0.0, seed=42`, `L=3, K=24, max_iter=20`) identified the dominant CPU bottlenecks:

1. **Pure-Python `_sq_dist` loop (`91.7%–95.3%` of `RKMeansTokenizer.fit_transform`, `92.1%` of `ProductQuantizationTokenizer.fit_transform`, `79.4%` of `RKMeansTokenizer(balanced=True)`):** At `n = 1,000, dim = 384`, `_sq_dist` was invoked `672,000` times (`16.70 s` of `17.52 s` profiled time).
2. **Repeated unpruned `n × K` distance evaluations across Lloyd iterations:** Every Lloyd iteration recomputed all `n × K` distances from scratch even for points far from cluster boundaries whose assigned centroid barely moved.
3. **`diagnostics.diagnose` already negligible relative to tokenization (no library change):** At `n = 1,000, dim = 384`, `diagnose(result, n_samples=500)` took `0.0575 s` (`<0.3%` of pre-optimization tokenization time); even at `n = 100,000, L = 3, K = 64, n_samples = 500`, `diagnose()` took `0.5487 s` with `>80%` inside `PrefixTrie` construction/sampling (`src/sid_doctor/trie.py`, already optimized), leaving no `>=10%` standalone optimization in `src/sid_doctor/diagnostics.py`. `diagnostics.py` was therefore left unchanged.

**Stdlib optimization applied (`src/sid_doctor/tokenizer.py`):**
- `_fit_kmeans_level` (`balanced=False`, used by both `RKMeansTokenizer` and `ProductQuantizationTokenizer`) now uses exact-safe Elkan triangle-inequality pruning with C-level `math.dist`, pairwise centroid distance bounds, and conservative relative safety margins (`dist_margin = 1 + max(1e-9, dim * 1e-12)`, `tri_margin = 1 + max(1e-7, dim * 1e-11)`, `1 ± 1e-12` lower-bound/drift safety factors). Any point with distances outside `[1e-150, 1e150]`, non-finite values, or close candidates within `dist_margin` falls back to exact `_sq_dist` tie-breaking so every assignment, centroid float, residual, and MSE is bit-for-bit identical.
- `_kmeans_pp_init` screens candidate distances with `math.dist` and skips `_sq_dist` whenever `md * md > cur * sq_margin` within `[1e-150, 1e150]`, preserving bit-for-bit identical `min_dists` and RNG draws.
- `_assign_balanced` scores `(item, centroid)` pairs with `math.dist`, sorts, and resolves any contiguous window of pairs within `margin` using exact `(_sq_dist, item_index, centroid_index)` sorting (with full `_sq_dist` fallback outside `[1e-150, 1e150]` or on non-finite distances).

**Before/after comparison (single-machine synthetic, CPU-only, pure Python):**

Measured on `Python 3.12.3`, `Linux-7.0.0-57-generic-x86_64-with-glibc2.39` (`x86_64`, `cpu_count=4`), interleaved median of `3` timed repeats with `gc.collect()` between repeats (single interleaved pair for `n = 3,000, dim = 384`; synthetic Gaussian clusters only; wall-clock timings vary across machines and CPU load; no downstream retrieval quality or tool comparison claims):

| Workload (`L=3, K=24, max_iter=20, seed=42`) | `n` | `dim` | Repeats | Before Median (s) | After Median (s) | Speedup | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RKMeansTokenizer` (`balanced=False`) | `1,000` | `64` | `3` | `3.6822` | `0.6450` | `5.71x` | `82.5%` |
| `RKMeansTokenizer` (`balanced=False`) | `3,000` | `64` | `3` | `17.8878` | `3.0150` | `5.93x` | `83.1%` |
| `RKMeansTokenizer` (`balanced=False`) | `1,000` | `384` | `3` | `17.4771` | `2.5287` | `6.91x` | `85.5%` |
| `RKMeansTokenizer` (`balanced=False`) | `3,000` | `384` | `1` | `92.8159` | `11.6306` | `7.98x` | `87.5%` |
| `RKMeansTokenizer` (`balanced=True`) | `1,000` | `64` | `3` | `6.0922` | `2.6184` | `2.33x` | `57.0%` |
| `ProductQuantizationTokenizer` | `1,000` | `384` | `3` | `3.5958` | `0.5674` | `6.34x` | `84.2%` |
| `ProductQuantizationTokenizer` | `3,000` | `384` | `3` | `22.2595` | `2.4075` | `9.25x` | `89.2%` |

After optimization, profiled function calls at `n = 1,000, dim = 384` (`RKMeansTokenizer`) dropped from `677,265` to `283,824` (`_sq_dist` calls dropped from `672,000` to `13,558`), and bit-for-bit identical `base_codes`, `full_codes`, `codebooks`, `level_mse`, `initial_mse`, and `diagnose()` outputs were verified against the pre-change implementation across all benchmarked workloads and 16 additional edge-case configs (including balanced, PQ, identical vectors, equidistant ties, and extreme float scales).





