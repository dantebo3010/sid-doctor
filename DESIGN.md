# sid-doctor Design

`sid-doctor` is intentionally small, deterministic, CPU-only, and built exclusively on the Python 3.10+ standard library.

## Module Layout

```text
src/sid_doctor/
├── __init__.py      # Public package exports and version
├── __main__.py      # `python -m sid_doctor` entry point
├── data.py          # Deterministic synthetic generator + JSON/CSV loader + safety caps
├── clinc150.py      # Reproducible CLINC150 fetcher/cache/parser + deterministic hashed TF-IDF
├── calculator.py    # Uniform-random occupancy codebook size planner (reference baseline)
├── tokenizer.py     # Residual K-Means (RK-Means) SID tokenizer with collision suffix
├── trie.py          # PrefixTrie for valid SID membership & trie-constrained decoding
├── diagnostics.py   # Metric computations, 0-100 health score, plain-English findings
├── report.py        # ASCII terminal formatter, Markdown report card, SVG visual, JSON serializer
└── cli.py           # argparse CLI (`demo`, `check`, `clinc150`, `plan`)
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
- File import (`load_embeddings`) supports `.json` (list of objects, id-to-vector map, or 2D list) and `.csv` (with or without headers and optional ID column), validating uniform dimensionality and finite float values.

## 2. Residual K-Means Tokenizer (`tokenizer.py`)

For each level `l` in `0 .. levels - 1`:

1. Initialize `K = codebook_size` centroids on the current residual vectors using seeded k-means++-style sampling (distance-squared weighted selection; falls back cleanly to uniform selection if all remaining distances are zero).
2. Run Lloyd's iterations up to `max_iter` (stopping early when assignments stabilize).
   - Empty clusters retain their previous centroid rather than being forcibly re-seeded so that dead codes are preserved and accurately diagnosed.
3. Subtract each item's assigned centroid from its residual vector to form the input for level `l + 1`, and record mean squared L2 norm (`level_mse[l]`).
4. After all `L` levels, append a deterministic collision-disambiguation suffix token (`0, 1, 2, ...`) per unique base code so every item's `full_code` of length `L + 1` is guaranteed unique.

## 3. Prefix Trie & Constrained Decoding (`trie.py`)

`PrefixTrie` stores all valid `L`-token base semantic IDs in a tree of `TrieNode(children, is_terminal, count)`.

- **Unconstrained uniform decoding**: draws `L` tokens independently and uniformly from `[0, K)`.
- **Unconstrained temperature decoding**: draws `L` tokens independently from `[0, K)` using temperature-scaled softmax over per-level empirical log-frequency logits (`log(count + 0.1)`).
- **Trie-constrained decoding**: walks from `root` to a leaf, restricting each step's softmax distribution strictly to `sorted(node.children.keys())`. Because every edge exists in the trie and all fixed-length IDs terminate at leaves, the invalid-ID rate is **0.0% by construction** (and verified empirically on every run).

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

## 6. Real Public Dataset Demo (`clinc150.py`)

- **Reproducible fetch & cache:** Downloads `data_full.json` from the official CLINC150 authors repo (`https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json`, CC BY 3.0) into a gitignored local cache (`.cache/clinc150/data_full.json`), verifying byte size (`2,495,390` bytes) and computing runtime SHA-256. Never bundles dataset text in the repository. Supports `--offline` and `--input PATH` for local copies.
- **Unsupervised catalog:** Defaults to the `val` split (`3,000` in-scope utterances across `150` intents). Intent labels are counted strictly for provenance metadata and are never used to train or supervise the tokenizer.
- **Deterministic hashed TF-IDF:** Tokenizes lowercase word unigrams (and optional bigrams), computes smooth corpus IDF `log((1 + N) / (1 + df)) + 1`, projects features via signed `hashlib.blake2b` hashing (never Python's salted `hash()`), and L2-normalizes every vector. Explicitly disclosed as real-text hashed TF-IDF vectors, not neural embeddings.
- **Data-driven SVG (`format_svg`):** Renders a self-contained SVG diagnostic summary strictly from `DiagnosticReport` values.
