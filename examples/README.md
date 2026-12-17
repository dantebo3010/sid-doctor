# sid-doctor Examples & Copy-Paste Recipes

Every recipe below is **CPU-only** and uses only the **Python 3.10+ standard library** (no runtime dependencies). Not on PyPI yet—install directly from git with `pip install git+https://github.com/deep1blue/sid-doctor.git` and replace `PYTHONPATH=src python3 -m sid_doctor` with `sid-doctor` (or for contributors working from a clone, run from the repository root or use `pip install -e . --no-build-isolation`).

---

## 1. Instant Offline Synthetic Demo (~0.2 s)

Run the default clustered Gaussian synthetic health check (`300` items, `16` dims, `8` skewed clusters, `3` RK-Means levels, `K=12`, seed `42`):

```bash
PYTHONPATH=src python3 -m sid_doctor demo
```

Measured output highlights (seed `42`, 500 decoding samples, `temp=0.7`):
- **Health Score:** `81.7/100 (Grade B)`
- **Pre-suffix collision rate:** `10.67%` (`32/300` dupes, max bucket `3`)
- **Unconstrained invalid-ID rate:** `84.60%` (uniform), `69.20%` (`temp=0.7`) vs. **`0.00%` trie-constrained**

Compare against opt-in greedy per-level balanced assignment (`--balanced`, available on `demo`, `check`, `clinc150`, and `banking77`; caps each cluster at `ceil(n/k)` per level, greedy pair-sorted heuristic, not optimal transport / not Sinkhorn):

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --balanced
```

Measured synthetic CPU highlights (`300` items, `16` dims, `8` clusters, `skew=0.9`, `L=3`, `K=12`, `max_iter=20`, `seed=42`, `500` samples, `temp=0.7`):
- **L0 prefix imbalance:** `1.00x` (`3.58 / 3.58` bits; vs. `2.04x` unbalanced)
- **Pre-suffix collision rate:** `21.67%` (`65/300` dupes, max bucket `9`; vs. `10.67%` unbalanced)
- **Final MSE:** `3.1508` (`87.6%` drop; vs. `1.6016` / `93.7%` drop unbalanced)
- **Health Score:** `75.7/100 (Grade B)` (vs. `81.7/100` unbalanced)
- **Caveat:** Per-level balancing bounds cluster size per level only; it does **not** guarantee unique full semantic IDs or better reconstruction (expect an MSE trade-off), and carries no downstream Recall/MRR/quality claim.

Compare against opt-in Product Quantization (`--tokenizer pq`, available on `demo`, `check`, `clinc150`, and `banking77`; default `rkmeans`; incompatible with `--balanced`):

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --tokenizer pq
```

Measured synthetic CPU highlights (`300` items, `16` dims, `8` clusters, `skew=0.9`, `L=3`, `K=12`, `max_iter=20`, `seed=42`, `500` samples, `temp=0.7`):
- **Pre-suffix collision rate:** `81.33%` (`244/300` dupes, max bucket `23`; vs. `10.67%` for `rkmeans`)
- **L0 (subspace-0) imbalance:** `1.67x` (`3.49 / 3.58` bits; vs. `2.04x` for `rkmeans`)
- **Final MSE:** `2.7684` (`89.1%` drop; vs. `1.6016` / `93.7%` drop for `rkmeans`)
- **Health Score:** `57.6/100 (Grade C)` (vs. `81.7/100` for `rkmeans`); trie-constrained invalid rate `0.00%` for both
- **Caveat:** PQ codes come from independent contiguous subspaces rather than coarse-to-fine residual prefixes, so level-0 imbalance/entropy and per-level MSE mean something different; diagnostics only, no claim either tokenizer is better downstream.

---

## 2. Plan a Codebook Size (`plan`)

CPU-only, Python 3.10+ stdlib only. Estimate a starting codebook size `K` for a given catalog size `N`, hierarchy depth `L`, and target expected collision rate:

```bash
PYTHONPATH=src python3 -m sid_doctor plan --items 100000 --levels 3 --target-collision-rate 0.05
```

Measured output highlights (`N = 100,000`, `L = 3`, target `<= 5.00%`):
- **Reference `K`:** `K = 99` (`99^3 = 970,299` codes; `19.89` address bits vs. `16.61` bits `log2(N)`, `+3.28` bits headroom)
- **Expected colliding items:** `4,980.4 / 100,000` (`4.98%` rate; `95,019.6` occupied codes)
- **Unconstrained invalid-ID rate:** `90.21%` (use prefix-trie decoding)

Evaluate a specific `--codebook-size K` alongside the reference recommendation and emit machine-readable JSON:

```bash
PYTHONPATH=src python3 -m sid_doctor plan --items 3000 --levels 3 --codebook-size 24 --target-collision-rate 0.05 --json
```

For `N = 3,000, L = 3`, the uniform-random reference gives `10.10%` expected collisions at `K = 24` and recommends `K = 31` (`4.87%`) for a `<= 5.00%` target.

> **Honesty caveat (Uniform-Random Reference Baseline):** `sid-doctor plan` models **uniform-random occupancy (balls-into-bins)** as a reference baseline—it is **not** a bound or a prediction for RK-Means, RQ-VAE, or any learned tokenizer. Real collisions can be **lower** (balanced/constrained tokenizers when capacity permits) or **higher** (clustered unconstrained embeddings—for example, on this repo's CLINC150 `val` run at `N=3,000, L=3, K=24`, actual RK-Means pre-suffix collisions are `17.53%` vs. `10.10%` uniform reference). Always measure on your real vectors with `sid-doctor check --input <embeddings>`.

---

## 3. Check Your Own Embeddings (`check --input`) & Export SIDs (`--export-sids`)

`sid-doctor check --input PATH` loads `.npy`, `.npz`, `.json`, `.jsonl`/`.ndjson`, `.csv`, or `.tsv` files directly using only the Python standard library (verified against [`src/sid_doctor/data.py`](../src/sid_doctor/data.py)).

### Accepted Input Formats

**NumPy (`.npy` / `.npz`)** — parsed with the Python standard library only (no `numpy` dependency, never `pickle`/`eval`/`exec`; `.npy` detected by `.npy` extension or `\x93NUMPY` magic bytes; `.npz` dispatched by `.npz` extension):

- Supports `.npy` v1.0, v2.0, and v3.0 headers for **2-D C-contiguous** (`fortran_order=False`) real numeric arrays: `float16`/`float32`/`float64` and signed/unsigned 8/16/32/64-bit integers (little- or big-endian).
- `.npz` archives are read strictly in memory via stdlib `zipfile` (never extracted to disk; `STORED`/`DEFLATED` flat `.npy` members only): expects `embeddings.npy` (or a single `.npy` member other than `ids.npy`), plus optional `ids.npy` (1-D fixed-width Unicode `U` or UTF-8 bytes `S` array of unique non-empty IDs; sets explicit IDs so `--ids` conflicts are rejected). Rejects unsafe paths, duplicates, non-`.npy` members, encryption, unsupported compression, object/pickle dtypes, and caps (`MAX_NPZ_MEMBERS=16`, `MAX_NPZ_MEMBER_BYTES=256 MiB`, `MAX_NPZ_TOTAL_BYTES=512 MiB` with bounded reads).
- Item IDs are assigned sequentially by row index (`item_00000`, `item_00001`, ...) unless `ids.npy` or `--ids PATH` is provided.
- Clearly rejects object/pickle arrays, `fortran_order=True`, complex, boolean, structured dtypes, non-2-D shapes (0-D/1-D/3-D+), truncated or trailing-data files, non-finite values (`NaN`/`Inf`), and arrays exceeding `MAX_ITEMS=50,000` or `MAX_DIM=512`.

User-side export snippet (not required by `sid-doctor`; run in your own NumPy/PyTorch environment):

```python
import numpy as np
np.save("embeddings.npy", np.ascontiguousarray(embeddings, dtype=np.float32))
```

**JSON (`.json`)** — three shapes are accepted:

1. **List of objects** (`"embedding"`, `"vector"`, or `"values"` key; `"id"` is optional and defaults to `item_00000`, ...):
   ```json
   [
     {"id": "doc-01", "embedding": [1.0, 0.1, 0.0, 0.2]},
     {"id": "doc-02", "embedding": [0.9, 0.2, 0.1, 0.1]}
   ]
   ```
2. **Object map** (`id -> vector`):
   ```json
   {
     "doc-01": [1.0, 0.1, 0.0, 0.2],
     "doc-02": [0.9, 0.2, 0.1, 0.1]
   }
   ```
3. **2D numeric matrix** (auto-assigns `item_00000`, ...):
   ```json
   [
     [1.0, 0.1, 0.0, 0.2],
     [0.9, 0.2, 0.1, 0.1]
   ]
   ```

**JSONL / NDJSON (`.jsonl`, `.ndjson`)** — blank lines are ignored; one JSON record per non-blank line in either shape:

1. **JSON objects** (`"embedding"`, `"vector"`, or `"values"` key; `"id"` is optional, but all records must consistently include or omit `"id"`):
   ```jsonl
   {"id": "doc-01", "embedding": [1.0, 0.1, 0.0, 0.2]}
   {"id": "doc-02", "embedding": [0.9, 0.2, 0.1, 0.1]}
   ```
2. **Bare numeric vectors** (positional; auto-assigns `item_00000`, ..., or pair with `--ids`):
   ```jsonl
   [1.0, 0.1, 0.0, 0.2]
   [0.9, 0.2, 0.1, 0.1]
   ```

**CSV (`.csv`) & TSV (`.tsv`)** — comma- or tab-delimited; blank rows are ignored; three variants are accepted:

1. **Header + ID column** (column 0 is treated as an item ID when the header is `id`, `item_id`, `doc_id`, `document_id`, or `name` (case-insensitive), or when any data row has a non-numeric value in column 0):
   ```csv
   id,d0,d1,d2,d3
   doc-01,1.0,0.1,0.0,0.2
   doc-02,0.9,0.2,0.1,0.1
   ```
2. **Headerless with ID column** (`doc-01,1.0,0.1,0.0,0.2`).
3. **Numeric-only CSV** (with or without header; auto-assigns `item_00000`, ...):
   ```csv
   1.0,0.1,0.0,0.2
   0.9,0.2,0.1,0.1
   ```

**Validation & safety caps (`src/sid_doctor/data.py`):**
- All vectors must have the same dimensionality (`1 <= dim <= 512`), at least 1 row (`<= 50,000` items), and finite float values only.

### Copy-Paste JSON & CSV Smoke Tests

```bash
cat <<'EOF' > /tmp/sid_doctor_sample.json
[
  {"id": "doc-01", "embedding": [1.0, 0.1, 0.0, 0.2]},
  {"id": "doc-02", "embedding": [0.9, 0.2, 0.1, 0.1]},
  {"id": "doc-03", "embedding": [0.0, 1.0, 0.1, 0.2]},
  {"id": "doc-04", "embedding": [0.1, 0.9, 0.2, 0.0]},
  {"id": "doc-05", "embedding": [0.0, 0.1, 1.0, 0.2]},
  {"id": "doc-06", "embedding": [0.2, 0.0, 0.9, 0.1]},
  {"id": "doc-07", "embedding": [0.1, 0.0, 0.2, 1.0]},
  {"id": "doc-08", "embedding": [0.0, 0.2, 0.1, 0.9]}
]
EOF

PYTHONPATH=src python3 -m sid_doctor check \
  --input /tmp/sid_doctor_sample.json \
  --levels 2 --codebook-size 4 --seed 42
```

```bash
cat <<'EOF' > /tmp/sid_doctor_sample.csv
id,d0,d1,d2,d3
doc-01,1.0,0.1,0.0,0.2
doc-02,0.9,0.2,0.1,0.1
doc-03,0.0,1.0,0.1,0.2
doc-04,0.1,0.9,0.2,0.0
doc-05,0.0,0.1,1.0,0.2
doc-06,0.2,0.0,0.9,0.1
doc-07,0.1,0.0,0.2,1.0
doc-08,0.0,0.2,0.1,0.9
EOF

PYTHONPATH=src python3 -m sid_doctor check \
  --input /tmp/sid_doctor_sample.csv \
  --levels 2 --codebook-size 4 --seed 42
```

Both commands produce `Health Score: 95.0/100 (Grade A)`, `0.00%` pre-suffix collisions, `100.00%` codebook utilization, and `0.00%` trie-constrained invalid IDs (vs. `49.20%` uniform unconstrained). Clean up with `rm -f /tmp/sid_doctor_sample.json /tmp/sid_doctor_sample.csv`.

### Copy-Paste JSONL & TSV Smoke Tests

```bash
cat <<'EOF' > /tmp/sid_doctor_sample.jsonl
{"id": "doc-01", "embedding": [1.0, 0.1, 0.0, 0.2]}
{"id": "doc-02", "embedding": [0.9, 0.2, 0.1, 0.1]}
{"id": "doc-03", "embedding": [0.0, 1.0, 0.1, 0.2]}
{"id": "doc-04", "embedding": [0.1, 0.9, 0.2, 0.0]}
{"id": "doc-05", "embedding": [0.0, 0.1, 1.0, 0.2]}
{"id": "doc-06", "embedding": [0.2, 0.0, 0.9, 0.1]}
{"id": "doc-07", "embedding": [0.1, 0.0, 0.2, 1.0]}
{"id": "doc-08", "embedding": [0.0, 0.2, 0.1, 0.9]}
EOF

PYTHONPATH=src python3 -m sid_doctor check \
  --input /tmp/sid_doctor_sample.jsonl \
  --levels 2 --codebook-size 4 --seed 42
```

```bash
printf "id\td0\td1\td2\td3\ndoc-01\t1.0\t0.1\t0.0\t0.2\ndoc-02\t0.9\t0.2\t0.1\t0.1\ndoc-03\t0.0\t1.0\t0.1\t0.2\ndoc-04\t0.1\t0.9\t0.2\t0.0\ndoc-05\t0.0\t0.1\t1.0\t0.2\ndoc-06\t0.2\t0.0\t0.9\t0.1\ndoc-07\t0.1\t0.0\t0.2\t1.0\ndoc-08\t0.0\t0.2\t0.1\t0.9\n" > /tmp/sid_doctor_sample.tsv

PYTHONPATH=src python3 -m sid_doctor check \
  --input /tmp/sid_doctor_sample.tsv \
  --levels 2 --codebook-size 4 --seed 42
```

Both commands produce `Health Score: 95.0/100 (Grade A)`, `0.00%` pre-suffix collisions, `100.00%` codebook utilization, and `0.00%` trie-constrained invalid IDs (vs. `49.20%` uniform unconstrained). Clean up with `rm -f /tmp/sid_doctor_sample.jsonl /tmp/sid_doctor_sample.tsv`.

**External item IDs (`--ids PATH` on `check`)** — attach real item IDs to positional inputs (`.npy`, matrix JSON, positional JSONL/NDJSON, numeric-only CSV/TSV):

- **Plain text** (any extension other than `.json`, e.g., `.txt`, `.ids`): UTF-8, one ID per line. Only `\r`/`\n` line endings are stripped; leading/trailing spaces or tabs on non-empty IDs are preserved.
- **JSON** (`.json`): UTF-8 JSON list of strings (e.g., `["sku-0000", "sku-0001"]`). Non-string entries are rejected.
- **Validation & conflict behavior:** enforces `MAX_ITEMS=50,000`, rejects empty/whitespace-only IDs, duplicates, and count mismatches before running RK-Means, and rejects combining `--ids` with inputs that already carry explicit IDs (JSON dict map, JSON object list with `"id"`, CSV with an ID column) to prevent silent row-order misalignment.

### Copy-Paste `.npy` + `--ids` -> `--export-sids` -> `audit` / `compare` Round-Trip

`--export-sids PATH` (available on `check`, `demo`, `clinc150`, and `banking77`; requires a `.jsonl` or `.ndjson` extension; overwrites `PATH` like `--report`/`--svg`) writes JSONL (`{"id": "...", "sid": [c0, ...]}`) containing **base semantic IDs (pre-suffix, length `L`, excluding the disambiguation suffix)** so `audit` sees pre-suffix collisions directly and `compare` compares base partitions across seeds.

```bash
# Generate a tiny 24x4 float32 .npy file and a matching item-IDs file using only the Python stdlib:
python3 - <<'EOF'
import random, struct
rng = random.Random(0)
centers = [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)]
rows = [[c[d] + rng.gauss(0.0, 0.2) for d in range(4)] for c in (centers * 6)]
payload = struct.pack(f"<{len(rows) * 4}f", *[v for r in rows for v in r])
hdr = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({len(rows)}, 4), }}".encode("latin-1")
hdr += b" " * ((64 - ((10 + len(hdr) + 1) % 64)) % 64) + b"\n"
open("/tmp/sid_doctor_sample.npy", "wb").write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + payload)
open("/tmp/sid_doctor_ids.txt", "w", encoding="utf-8").write("\n".join(f"sku-{i:04d}" for i in range(len(rows))) + "\n")
EOF

# Run check on the .npy file with real item IDs across two seeds and export base SIDs as JSONL:
PYTHONPATH=src python3 -m sid_doctor check \
  --input /tmp/sid_doctor_sample.npy --ids /tmp/sid_doctor_ids.txt \
  --levels 2 --codebook-size 4 --seed 42 \
  --export-sids /tmp/sid_doctor_s42.jsonl
PYTHONPATH=src python3 -m sid_doctor check \
  --input /tmp/sid_doctor_sample.npy --ids /tmp/sid_doctor_ids.txt \
  --levels 2 --codebook-size 4 --seed 43 \
  --export-sids /tmp/sid_doctor_s43.jsonl

# Inspect the first 3 exported JSONL records (real SKU IDs, base length L=2):
head -n 3 /tmp/sid_doctor_s42.jsonl

# Audit seed 42's exported base SIDs (exact metrics) and compare seed 42 vs. seed 43:
PYTHONPATH=src python3 -m sid_doctor audit /tmp/sid_doctor_s42.jsonl --codebook-size 4
PYTHONPATH=src python3 -m sid_doctor compare /tmp/sid_doctor_s42.jsonl /tmp/sid_doctor_s43.jsonl

rm -f /tmp/sid_doctor_sample.npy /tmp/sid_doctor_ids.txt /tmp/sid_doctor_s42.jsonl /tmp/sid_doctor_s43.jsonl
```

Measured output highlights from the commands above:
- `head -n 3 /tmp/sid_doctor_s42.jsonl`: `{"id": "sku-0000", "sid": [0, 3]}`, `{"id": "sku-0001", "sid": [2, 1]}`, `{"id": "sku-0002", "sid": [1, 1]}`.
- `check` (`seed=42`): `Health Score: 66.6/100 (Grade C)`, `50.00%` pre-suffix collisions (`12/24` dupes, max bucket `3`); `check` (`seed=43`): `Health Score: 75.9/100 (Grade B)`, `37.50%` pre-suffix collisions (`9/24` dupes, max bucket `3`).
- `audit /tmp/sid_doctor_s42.jsonl --codebook-size 4`: `12/24` unique base codes, `50.00%` pre-suffix collision rate (`19/24` [`79.17%`] items in colliding buckets, max bucket `3`, min suffix alphabet `3`), `75.0000%` exact catalog coverage (`12/16`), `25.0000%` exact uniform unconstrained invalid rate vs. `0.00%` trie-constrained.
- `compare /tmp/sid_doctor_s42.jsonl /tmp/sid_doctor_s43.jsonl`: `24` common items, `Prefix length 1 ARI = +1.0000` (`50.00%` exact prefix-1 match), `Full-code ARI (L=2) = +0.5731` (`20.83%` exact full-code match), `Full-code pair retention: before=17, after=10, both=8 | P=0.8000, R=0.4706, F1=0.5926`.

### Export Codebooks (`--export-codebooks`) & Encode New Items (`encode`)

Export fitted RK-Means or PQ codebooks as a versioned JSON artifact (`sid-doctor.codebooks` v1, `.json` only) and encode new embeddings in the same vector space without refitting:

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 \
  --export-codebooks /tmp/sid_doc_demo_cb.json \
  --export-sids /tmp/sid_doc_demo_train.jsonl

PYTHONPATH=src python3 -c "
import json
from sid_doctor import generate_synthetic_embeddings
ds = generate_synthetic_embeddings(n_items=50, dim=16, n_clusters=8, cluster_std=0.45, skew=0.9, seed=99)
with open('/tmp/sid_doc_new.jsonl', 'w', encoding='utf-8') as f:
    for item_id, vec in zip(ds.item_ids, ds.vectors):
        f.write(json.dumps({'id': f'new_{item_id}', 'embedding': vec}) + '\n')
"

PYTHONPATH=src python3 -m sid_doctor encode /tmp/sid_doc_new.jsonl \
  --codebooks /tmp/sid_doc_demo_cb.json \
  --out /tmp/sid_doc_new_sids.jsonl

PYTHONPATH=src python3 -m sid_doctor audit /tmp/sid_doc_new_sids.jsonl --codebook-size 12

rm -f /tmp/sid_doc_demo_cb.json /tmp/sid_doc_demo_train.jsonl /tmp/sid_doc_new.jsonl /tmp/sid_doc_new_sids.jsonl
```

Measured output highlights from the commands above:
- `demo --seed 42`: `Health Score: 81.7/100 (Grade B)`, `10.67%` pre-suffix collisions (`32/300` dupes), writes `sid-doctor.codebooks` v1 (`rkmeans`, `balanced=false`, `L=3, K=12, dim=16`).
- `encode` (`50` new items, `seed=99`): `22 / 50` unique base codes, `28` collisions (`56.00%` within this batch; **batch-only, not catalog-wide**).
- **Honesty caveats:** Emits **base codes only** (no collision suffix—merge with the existing catalog and run `audit`/`repair` after merging); new embeddings must come from the same embedding model and preprocessing pipeline as training (only dimension is verified); for `--balanced` RK-Means, nearest-centroid `encode` does not enforce training `ceil(n/k)` capacity constraints and may differ from training assignments; for unbalanced RK-Means and PQ fits that stop at `max_iter` before Lloyd assignments stabilize, centroids are updated after the final training assignments so nearest-centroid `encode` of training embeddings may differ from fitted training base codes; processed in memory with no downstream Recall/NDCG claim.

---

## 4. Real Public Dataset Demos (`clinc150`, `banking77`)

### CLINC150 (`val`, 3,000 utterances, 150 intents, CC BY 3.0)

Runs unsupervised 3-level RK-Means (`K=24`, `13,824` ID space, seed `42`) on the CLINC150 `val` split (`3,000` utterances across `150` intents, CC BY 3.0) using deterministic `blake2b` signed hashed TF-IDF (`dim=64`, word unigrams + bigrams, corpus IDF, L2-normalized)—**real text, NOT neural embeddings**. Intent labels are used solely for provenance/counts.

- **First-time network fetch (not run during offline verification):** Running `PYTHONPATH=src python3 -m sid_doctor clinc150` without `--offline` or `--input` requires network access once to download `data_full.json` (`2,495,390` bytes) from `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json` into `.cache/clinc150/` and verifies byte size + SHA-256.
- **Offline / cached run (verified locally against `.cache/clinc150/data_full.json`, ~21 s CPU):**

```bash
PYTHONPATH=src python3 -m sid_doctor clinc150 --offline
```

- **Pre-downloaded local file (air-gapped):**

```bash
PYTHONPATH=src python3 -m sid_doctor clinc150 --input /path/to/data_full.json --offline
```

Measured output highlights (`val`, `3,000` items, `L=3, K=24`, seed `42`):
- **Health Score:** `68.0/100 (Grade C)`
- **Pre-suffix collision rate:** `17.53%` (`526/3,000` dupes, max bucket `6`)
- **Reconstruction MSE:** `1.0000 -> 0.6566` (`34.3%` drop; `65.7%` residual MSE remains)
- **Invalid-ID rate:** `83.60%` uniform / `78.40%` `temp=0.7` unconstrained vs. **`0.00%` trie-constrained**

### BANKING77 (`test`, 3,080 utterances, 77 intents, CC-BY-4.0)

Runs unsupervised 3-level RK-Means (`K=24`, `13,824` ID space, seed `42`) on the BANKING77 `test` split (`3,080` utterances across `77` intents, CC-BY-4.0, never bundled) using the same deterministic `blake2b` signed hashed TF-IDF (`dim=64`, word unigrams + bigrams, corpus IDF, L2-normalized)—**real text, NOT neural embeddings**. Intent labels are used solely for provenance/counts.

- **First-time network fetch:** Running `PYTHONPATH=src python3 -m sid_doctor banking77` without `--offline` or `--input` downloads `test.csv` (`239,961` bytes) from `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv` into `.cache/banking77/` and verifies byte size + SHA-256.
- **Offline / cached run (verified locally against `.cache/banking77/test.csv`, `21.7 s` CPU):**

```bash
PYTHONPATH=src python3 -m sid_doctor banking77 --offline
PYTHONPATH=src python3 -m sid_doctor banking77 --offline --json
PYTHONPATH=src python3 -m sid_doctor banking77 --input /path/to/test.csv --offline
```

Measured output highlights (`test`, `3,080` items, `77` intents, `L=3, K=24`, seed `42`, `500` samples, `temp=0.7`):
- **Health Score:** `70.2/100 (Grade B)`
- **Pre-suffix collision rate:** `13.86%` (`427/3,080` dupes, max bucket `7`; `2,653/13,824` [`19.19%`] catalog coverage)
- **Codebook utilization & L0 balance:** `100.00%` (`0/24` dead per level); L0 imbalance `1.36x`, entropy `4.57 / 4.58 bits` (`99.7%`)
- **Reconstruction MSE:** `1.0000 -> 0.6557` (`34.4%` drop; `65.6%` residual MSE remains)
- **Invalid-ID rate:** `83.20%` uniform / `78.20%` `temp=0.7` unconstrained vs. **`0.00%` trie-constrained**

### Real Dense Neural Embeddings: CLINC150 `val` + `all-MiniLM-L6-v2` (Optional Isolated `.venv` -> Stdlib CLI)

End-to-end practitioner recipe running existing stdlib-only `sid-doctor` commands (`check -> audit -> repair`) on real **384-dim dense neural embeddings** of CLINC150 `val` (`3,000` utterances, `150` intents, CC BY 3.0) encoded with [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`Apache-2.0`, pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, mean-token pooling + L2 normalization, `max_seq_length=256`), reusing `experiments/run_e4.py --stage embed` and its `.cache/` artifacts:

- **Optional dependencies stay isolated:** `src/sid_doctor/` remains 100% Python stdlib-only. ONNX inference dependencies (`onnxruntime`, `tokenizers`, `numpy`) are installed only in a gitignored `.venv`, and datasets/model weights/embeddings stay under gitignored `.cache/` (never bundled).
- **Fresh user download & cache provenance:** Running `experiments/run_e4.py --stage embed` once fetches ~`93.4 MB` total into `.cache/` and verifies sizes/hashes:
  - `.cache/clinc150/data_full.json`: `2,495,390` bytes · SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`
  - `.cache/e4_minilm/model.onnx`: `90,405,214` bytes · SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`
  - `.cache/e4_minilm/tokenizer.json`: `466,247` bytes · SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`
  - Output `.cache/e4_minilm/clinc150_val_minilm_l6_v2.npy`: `4,608,128` bytes (`float32`, shape `(3000, 384)`) · SHA-256 `1127bec5fcf291801c1611ea33a05bf930eb852f22b007ee1537570bd01ee929` (E4 metadata recorded `17.7 s` CPU for `--stage embed` on `python 3.12.3`, `numpy 2.5.5`, `onnxruntime 1.32.0`, `tokenizers 1.0.0`).
- **Offline behavior & verification disclosure:** Once `.cache/clinc150/data_full.json`, `model.onnx`, and `tokenizer.json` are cached, `--stage embed --offline` runs without network access; once `clinc150_val_minilm_l6_v2.npy` exists, Steps 2–4 below run strictly offline with stdlib-only `python3` (no `.venv` needed). In this check environment, `.cache/clinc150/data_full.json` and `.cache/e4_minilm/clinc150_val_minilm_l6_v2.npy` were already cached from E4, so Steps 2–4 were executed end to end offline; fresh network downloads and `.venv` ONNX execution were not re-run during this verification.

```bash
# 1. Optional isolated venv + one-time embed stage (skip if .cache/e4_minilm/clinc150_val_minilm_l6_v2.npy exists):
python3 -m venv .venv
.venv/bin/pip install onnxruntime tokenizers numpy
PYTHONPATH=src .venv/bin/python experiments/run_e4.py --stage embed          # add --offline when cached

# 2. Export matching CLINC150 val item IDs (clinc150_val_00000..clinc150_val_02999, stdlib-only, offline):
PYTHONPATH=src python3 -c "
from pathlib import Path
from sid_doctor.clinc150 import fetch_clinc150_bytes, parse_clinc150_split
raw, *_ = fetch_clinc150_bytes(offline=True)
item_ids, _, _ = parse_clinc150_split(raw, split='val')
Path('.cache/e4_minilm/clinc150_val_ids.txt').write_text('\n'.join(item_ids) + '\n', encoding='utf-8')
"

# 3. Run sid-doctor check on the 384-dim .npy embeddings with real IDs and export base SIDs (stdlib-only, offline):
PYTHONPATH=src python3 -m sid_doctor check \
  --input .cache/e4_minilm/clinc150_val_minilm_l6_v2.npy \
  --ids .cache/e4_minilm/clinc150_val_ids.txt \
  --levels 3 --codebook-size 24 --seed 42 \
  --export-sids .cache/e4_minilm/clinc150_val_minilm_s42.jsonl

# 4. Audit exported base SIDs (exact metrics + top 5 colliding buckets), repair collisions, and re-audit:
PYTHONPATH=src python3 -m sid_doctor audit \
  .cache/e4_minilm/clinc150_val_minilm_s42.jsonl --codebook-size 24 --show-collisions 5
PYTHONPATH=src python3 -m sid_doctor repair \
  .cache/e4_minilm/clinc150_val_minilm_s42.jsonl \
  --out .cache/e4_minilm/clinc150_val_minilm_s42_repaired.jsonl --force
PYTHONPATH=src python3 -m sid_doctor audit \
  .cache/e4_minilm/clinc150_val_minilm_s42_repaired.jsonl --codebook-sizes 24,24,24,25
```

Measured output highlights (offline CPU run on cached `.npy`, `3,000` items, `dim=384`, `L=3, K=24, seed=42`, default `--samples 500` / `n_samples=500`, `temp=0.7`):
- **`check` (`59.2 s` / `59,210.1 ms` CPU):** Health Score `45.2/100 (Grade D)`, pre-suffix collision rate `74.67%` (`2,240/3,000` dupes, `760/3,000` unique base codes, max bucket `25`), mean codebook utilization `100.00%` (`0/24` dead/level), L0 prefix imbalance `2.41x` (`4.44 / 4.58` bits, `96.9%`), reconstruction MSE `1.0000 -> 0.5804` (`42.0%` drop; L0 `0.7126`, L1 `0.6323`, L2 `0.5804`), catalog coverage `5.50%` (`760/13,824`), sampled (`n_samples=500`, default `--samples 500`) unconstrained invalid rate `95.40%` (uniform) / `44.20%` (`temp=0.7`) vs. `0.00%` trie-constrained.
- **`audit --codebook-size 24 --show-collisions 5` (`83.8 ms`):** exact `760 / 3,000` unique base codes, `90.97%` (`2,729/3,000`) items in `489` colliding buckets (min suffix alphabet `25`; top buckets `[10, 11, 12]` and `[13, 3, 3]` at `size=25`, `[2, 1, 20]` at `size=23`, `[10, 4, 22]` at `size=21`, `[6, 11, 20]` at `size=20`), exact catalog coverage `5.4977%`, exact uniform unconstrained invalid `94.5023%` (`1 - coverage`, vs. `check`'s 500-sample estimate) vs. `0.00%` trie-constrained, per-level entropy L0 `96.9%` / L1 `85.0%` / L2 `66.6%`, per-prefix imbalance P1 `2.41x` / P2 `7.12x` / P3 `12.50x`.
- **`repair` (`202.6 ms`) + post-repair `audit --codebook-sizes 24,24,24,25` (`73.4 ms`):** appends 1 deterministic suffix token (`L = 3 -> 4`, suffix vocabulary `25`, `2,240/3,000` items needing a nonzero suffix), reaching verified `100.00%` (`3,000/3,000`) uniqueness (`0.00%` collisions, max bucket `1`, ID-space `345,600`, exact coverage `0.8681%`, exact uniform unconstrained invalid `99.1319%`, trie-constrained `0.00%`).
- **What this proves and does not prove:** Demonstrates the stdlib-only CLI (`check -> audit -> repair`) running end to end on real 384-dim dense neural `.npy` embeddings with real item IDs and diagnosing codebook crowding (`74.67%` pre-suffix collisions at `K=24, L=3`). It does **not** prove downstream retrieval quality (no Recall@K, NDCG@K, or MRR@K claim; heuristic health score only; single corpus, single model, single seed; suffix repair guarantees unique IDs only and does not fix semantic crowding).

---

## 5. Shareable Markdown Report Card, SVG Visual, and JSON

Generate a Markdown report card, self-contained SVG diagnostic visual, or structured JSON from `demo` or `check` (use `--report -` to print Markdown to stdout):

```bash
PYTHONPATH=src python3 -m sid_doctor demo --report /tmp/sid_doctor_demo_report.md --svg /tmp/sid_doctor_demo.svg
PYTHONPATH=src python3 -m sid_doctor check --items 300 --dim 16 --clusters 10 --levels 3 --codebook-size 12 --seed 42 --svg /tmp/sid_doctor_check.svg
PYTHONPATH=src python3 -m sid_doctor demo --json
```

Generate both a Markdown report card and a data-driven SVG summary from `clinc150` (requires cached `.cache/clinc150/data_full.json` when using `--offline`):

```bash
PYTHONPATH=src python3 -m sid_doctor clinc150 --offline \
  --report /tmp/sid_doctor_clinc150.md \
  --svg /tmp/sid_doctor_clinc150.svg
```

## 6. Audit, Compare & Repair Pre-Computed Semantic IDs (`audit`, `compare`, `repair`)

If you already have semantic IDs from an RQ-VAE, TIGER, or custom tokenizer, run exact diagnostics or before/after stability comparisons without embeddings.

### Supported SID File Formats (`src/sid_doctor/sidfiles.py`)

Dispatched by file extension (safety cap: `MAX_SID_ITEMS=2,000,000`, separate from the `50,000` embedding cap; files are loaded in memory; all codes in a file must have the same length `>= 1`; item IDs must be unique and non-empty):

- **`.json`**: list of objects (`id`/`item_id` + `sid`/`semantic_id`/`code`/`codes`), object map `{item_id: code}`, or list of codes (assigned string indices `"0"`, `"1"`, ...).
- **`.jsonl` / `.ndjson`**: one JSON object per non-blank line with `id`/`item_id` and `sid`/`semantic_id`/`code`/`codes`.
- **`.csv`**: header row required — either an `id`/`item_id` column plus one code column (`sid`/`semantic_id`/`code`/`codes`), or an `id`/`item_id` column plus one integer column per level (any column names, in file order).
- **`.npy`**: 2-D C-contiguous non-negative integer NumPy array of shape `(n_items, levels)` (signed/unsigned 8/16/32/64-bit, little-/big-endian), parsed with stdlib only (no `numpy`, no pickle/`eval`/`exec`; floats, booleans, objects, Fortran order, and negative tokens are rejected).
- **`.npz`**: `STORED`/`DEFLATED` NumPy ZIP archive read strictly in memory via stdlib `zipfile` (never extracted to disk; flat `.npy` members only): expects `codes.npy` (or a single `.npy` member other than `ids.npy`), plus optional `ids.npy` (1-D fixed-width Unicode `U` or UTF-8 bytes `S` array of unique non-empty IDs; sets explicit IDs so `--ids` conflicts are rejected). Rejects unsafe paths, duplicates, non-`.npy` members, encryption, unsupported compression, object/pickle dtypes, and caps (`MAX_NPZ_MEMBERS=16`, `MAX_NPZ_MEMBER_BYTES=256 MiB`, `MAX_NPZ_TOTAL_BYTES=512 MiB` with bounded reads).
- Positional sources (`.npy`, `.npz` without `ids.npy`, and JSON list-of-codes) assign string indices `"0"`, `"1"`, ... by default; to use real item IDs without converting your codes, supply an external UTF-8 item-ID sidecar (plain text one ID per line or `.json` list of strings, capped at `MAX_SID_ITEMS=2,000,000`; sidecar row order must match the code rows) via `--ids PATH` on `audit`/`repair`/`evaluate` or `--before-ids PATH` / `--after-ids PATH` on `compare` (explicit-ID files, including `.npz` with `ids.npy`, reject sidecars to prevent silent misalignment).
- **Code syntax** (text formats): list of non-negative ints (digit strings accepted; booleans rejected) or string of ints separated by `-`, `_`, `/`, `:`, or whitespace.

### Run on the Included Tiny Synthetic Illustration Files

`examples/sids_before.jsonl` and `examples/sids_after.jsonl` are tiny 12-item synthetic illustrations:

```bash
# Audit with user-specified codebook size K=4 per level (exact metrics, no sampling):
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4

# Audit with inferred codebook sizes (labeled INFERRED; dead codes above max token are invisible):
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl

# Audit with per-level codebook sizes, JSON output, Markdown report (`-` prints to stdout), SVG visual, or opt-in collision buckets:
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-sizes 4,4,4 --json
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4 --show-collisions 5
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4 --show-collisions 1 --report -
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl --codebook-size 4 --svg /tmp/sid_doctor_audit.svg

# Compare before vs. after assignments (ARI, exact match with relabeling caveat, O(n) pair retention):
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl

# Exact prefix lookup by explicit --prefix or by --item (terminal or --json only):
PYTHONPATH=src python3 -m sid_doctor lookup examples/sids_before.jsonl --prefix 0,0
PYTHONPATH=src python3 -m sid_doctor lookup examples/sids_before.jsonl --item item-01
PYTHONPATH=src python3 -m sid_doctor lookup examples/sids_before.jsonl --prefix 0,1 --json
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl --json
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl --report -

# Deterministically repair collisions by appending 1 suffix token per item (L -> L+1), then audit:
PYTHONPATH=src python3 -m sid_doctor repair examples/sids_before.jsonl --out /tmp/sids_repaired.jsonl
PYTHONPATH=src python3 -m sid_doctor repair examples/sids_before.jsonl --out /tmp/sids_repaired.jsonl --force --json
PYTHONPATH=src python3 -m sid_doctor repair examples/sids_before.jsonl --out /tmp/sids_repaired.jsonl --force --report -
PYTHONPATH=src python3 -m sid_doctor audit /tmp/sids_repaired.jsonl --codebook-sizes 4,4,4,3
rm -f /tmp/sids_repaired.jsonl
```

Measured output highlights on the tiny synthetic illustration files:
- `audit examples/sids_before.jsonl --codebook-size 4`: `9/12` unique base codes, `25.00%` pre-suffix collision rate (`3/12` dupes; `41.67%` [`5/12`] items in colliding buckets, max bucket `3`, min suffix alphabet `3`), `83.33%` mean utilization (`1/4` dead at L0 and L1), `14.0625%` exact catalog coverage (`9/64`), `85.9375%` exact uniform unconstrained invalid rate vs. `0.00%` trie-constrained invalid by construction. No 0–100 health score is computed (no embeddings / reconstruction MSE).
- `audit examples/sids_before.jsonl --codebook-size 4 --show-collisions 5`: lists `2` of `2` colliding buckets (`0` omitted; sorted by size descending, then code lexicographically ascending; item IDs sorted lexicographically, capped at `100`/bucket): `[0, 1, 0]` (`size=3`: `item-04, item-05, item-06`) and `[0, 0, 1]` (`size=2`: `item-01, item-02`). With `--show-collisions 1`, shows `1` of `2` (`1` omitted: `[0, 1, 0]` only). Emitted in terminal, additive `--json` (`collision_inspection`), and `--report` Markdown (`--svg` unchanged; default outputs unchanged when omitted). Exact listing from the input file only (no semantic/downstream claim); item IDs are your own local data and appear only when `--show-collisions` is passed.
- `lookup examples/sids_before.jsonl --prefix 0,0` and `lookup examples/sids_before.jsonl --item item-01` (resolves `item-01` `code=[0, 0, 1]` with default `prefix_len=2` -> prefix `[0, 0]`): `3/12` matching items (`25.00%` of catalog), `2` unique full codes, `3` shown / `0` omitted: `item-01 [0, 0, 1]`, `item-02 [0, 0, 1]`, `item-03 [0, 0, 2]`. `lookup examples/sids_before.jsonl --prefix 0,1 --json`: `3/12` matching items (`25.00%` of catalog), `1` unique full code (`[0, 1, 0]`: `item-04`, `item-05`, `item-06`). Exact prefix lookup from the input file only (no semantic/downstream claim; PQ prefixes come from independent subspaces rather than coarse-to-fine hierarchies, and lookup cannot determine which tokenizer produced the file).
- `compare examples/sids_before.jsonl examples/sids_after.jsonl`: `11` common items (`1` only in before, `1` only in after), `Prefix length 1 ARI = +1.0000`, `Prefix length 2 ARI = +1.0000`, `Full-code ARI = +0.6497`, `Exact full-code match = 0.00% (0/11)` (relabeling caveat), `Full-code pair retention: before=4, after=2, both=2 | P=1.0000, R=0.5000, F1=0.6667`.
- `repair examples/sids_before.jsonl --out /tmp/sids_repaired.jsonl`: `12` items, `L = 3 -> 4`, `9/12` unique base codes (`25.00%` pre-repair collision rate), `2` colliding buckets, max bucket `3`, suffix vocabulary size `3` (`0..2`), `3/12` items needing a nonzero suffix, `41.67%` (`5/12`) items in colliding buckets, `12` extra tokens total, and verified `100.00%` (`12/12`) post-repair uniqueness. Auditing `/tmp/sids_repaired.jsonl` with `--codebook-sizes 4,4,4,3` confirms `0.00%` collisions (`12/12` unique). Note: suffix repair guarantees unique IDs only; the item-ID suffix order is deterministic but semantically arbitrary, does not fix semantic crowding, and carries no downstream retrieval quality claim.

---

## 7. Diff Two Diagnostic JSON Reports (`diff`)

Compare two saved `--json` `DiagnosticReport` files from `demo`, `check`, `clinc150`, or `banking77` (distinct from `compare`, which compares pre-computed SID files):

```bash
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --json > /tmp/sid_demo_before.json
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 --balanced --json > /tmp/sid_demo_after.json
PYTHONPATH=src python3 -m sid_doctor diff /tmp/sid_demo_before.json /tmp/sid_demo_after.json
PYTHONPATH=src python3 -m sid_doctor diff /tmp/sid_demo_before.json /tmp/sid_demo_after.json --report -
PYTHONPATH=src python3 -m sid_doctor diff /tmp/sid_demo_before.json /tmp/sid_demo_after.json --json
rm -f /tmp/sid_demo_before.json /tmp/sid_demo_after.json
```

Measured output highlights (`synthetic`, `N=300`, `L=3`, `K=12`, `seed=42`, `500` decoding samples, `temp=0.7`; standard vs. `--balanced`):
- **Config-change warning:** `balanced differs (before=False, after=True); deltas may not be apples-to-apples.` (`diff` also warns on changes to `source`, `n_items`, `levels`, `codebook_size`, `decoding_samples`, or `decoding_temperature`.)
- **Collisions & buckets (`after - before`):** `unique_base_codes` `268 -> 235` (`-33`), `collision_count` `32 -> 65` (`+33`), `collision_rate` `0.1067 -> 0.2167` (`+0.1100`), `colliding_item_rate` `0.1967 -> 0.3367` (`+0.1400`), `max_bucket_size` `3 -> 9` (`+6`).
- **Prefix balance & reconstruction:** `prefix_imbalance` `2.0408 -> 1.0000` (`-1.0408`), `prefix_entropy_normalized` `0.9379 -> 1.0000` (`+0.0621`), `final_relative_mse` `0.0631 -> 0.1242` (`+0.0610`), `reconstruction_error_per_level` L0 `2.9881 -> 5.6155` (`+2.6274`), L1 `2.2205 -> 4.2016` (`+1.9811`), L2 `1.6016 -> 3.1508` (`+1.5492`).
- **Coverage & sampled invalid-ID rates:** `catalog_coverage` `0.1551 -> 0.1360` (`-0.0191`), `unconstrained_uniform_invalid_rate` `0.8460 -> 0.8780` (`+0.0320`), `unconstrained_temp_invalid_rate` `0.6920 -> 0.8680` (`+0.1760`), `trie_constrained_invalid_rate` `0.0000 -> 0.0000` (`+0.0000`).
- **Heuristic health score & penalties:** `health_score` `81.7 -> 75.7` (`-6.0`, Grade `B -> B`); `score_breakdown` deltas: `collision_penalty` `+6.60`, `imbalance_penalty` `-2.16`, `recon_mse_penalty` `+1.22`, `invalid_id_penalty` `+0.32`, `dead_codes_penalty` `+0.00`.
- **Honesty & sampling caveats:** `diff` reports exact numeric deltas (`after - before`) only—it issues **no better/worse verdict**, `health_score` is the existing `sid-doctor` heuristic summary only, sampled invalid-ID rates depend on `decoding_samples`, `decoding_temperature`, and RNG seed, and no downstream retrieval quality (Recall/NDCG/MRR) is claimed.

---

## 8. Collision-Corrected Evaluation (`evaluate`)

Evaluate single-target semantic-ID retrieval predictions with a clean-room implementation of Zhang et al.'s **Collision-Corrected Evaluation (CCE)** (`arXiv:2605.25330v2`, CIKM 2026) on the tiny synthetic illustration files (`examples/sids_before.jsonl` + `examples/predictions_cce.jsonl`):

```bash
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --k 5,10

# JSON or Markdown report ('-' prints to stdout):
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --k 5,10 --json
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --k 5,10 --report -
```

Actual captured output on the tiny synthetic example (`examples/sids_before.jsonl` + `examples/predictions_cce.jsonl`):

```text
==============================================================================
  sid-doctor  |  Collision-Corrected Evaluation (CCE)
==============================================================================
Catalog     : jsonl:sids_before.jsonl (items=12, levels=3, unique_sids=9)
Predictions : jsonl:predictions_cce.jsonl (queries=5, colliding targets g>1: 2/5 [40.00%])
Cutoffs K   : 5, 10 | Runtime: 0.7 ms

Mean Metrics Over Queries (SID-Level Reference vs. Item-Level CCE)
------------------------------------------------------------------------------
    K   SID Hit@K   ItemHit@K   Hit Ratio  SID NDCG@K  ItemNDCG@K  NDCG Ratio
  ---  ----------  ----------  ----------  ----------  ----------  ----------
    5      0.8000      0.5333      1.500x      0.5861      0.4176      1.404x
   10      1.0000      1.0000      1.000x      0.6574      0.5838      1.126x

Prediction Hygiene Within First K (Denominator = Total Slots Evaluated)
------------------------------------------------------------------------------
    K  Total Slots            Invalid SIDs      Duplicates Removed
  ---  -----------  ----------------------  ----------------------
    5           25               1 (4.00%)               1 (4.00%)
   10           26               1 (3.85%)               1 (3.85%)
```

- **Honest framing:** synthetic 12-item / 5-query illustration only. CCE is Zhang et al.'s method (`arXiv:2605.25330v2`), single-target only, assuming the target is uniformly likely within its unordered collision group; no claim is made about any model, dataset, or downstream quality beyond the supplied files.

### 10. Opt-In CI Quality Gates (`audit`, `compare`, `evaluate`, `demo`, `check`, `clinc150`, `banking77`)

Fail a CI step with exit code `3` when user-chosen metric thresholds are violated, while still printing/writing the full report artifact (`0` pass, `1` runtime/IO/validation error, `2` usage error, `3` gate failure):

```bash
# Audit gate (exits 3 on examples/sids_before.jsonl; collision_rate=0.25 > 0.10):
PYTHONPATH=src python3 -m sid_doctor audit examples/sids_before.jsonl \
  --codebook-size 4 \
  --max-collision-rate 0.10 \
  --min-codebook-utilization 0.70 \
  --max-uniform-invalid-rate 0.90

# Compare churn gate (exits 3: prefix1_ari=1.0 passes >= 0.80, full_code_ari=0.649682 fails >= 0.80):
PYTHONPATH=src python3 -m sid_doctor compare examples/sids_before.jsonl examples/sids_after.jsonl \
  --min-prefix1-ari 0.80 \
  --min-full-code-ari 0.80

# Evaluate gate (default --gate-k is largest --k=10 -> exits 0; --gate-k 5 -> exits 3):
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --min-item-hit 0.80 --min-item-ndcg 0.50 --max-invalid-prediction-rate 0.05
PYTHONPATH=src python3 -m sid_doctor evaluate \
  --sids examples/sids_before.jsonl \
  --predictions examples/predictions_cce.jsonl \
  --gate-k 5 --min-item-hit 0.80 --min-item-ndcg 0.50 --max-invalid-prediction-rate 0.02

# JSON artifact with additive "gates" block (remains valid JSON even on exit 3):
PYTHONPATH=src python3 -m sid_doctor demo --seed 42 \
  --max-collision-rate 0.10 --min-health-score 85 --json
```

Thresholds are user-chosen policy; `health_score` is heuristic only; ARI is label-permutation invariant on common items only; `evaluate` metrics describe only the supplied catalog and prediction files; stable assignments and passing gates guarantee nothing about downstream Recall/NDCG beyond those inputs, and churn does not by itself prove a worse tokenizer.

### 11. Portable Constrained-Decoding Trie Export (`trie`)

Export a versioned, deterministic JSON prefix trie (`sid-doctor.trie`, v1) of unique semantic IDs for constrained decoding in Python or other languages:

```bash
# Export trie artifact (.json required) and print concise terminal summary:
PYTHONPATH=src python3 -m sid_doctor trie examples/sids_before.jsonl --out /tmp/sids_trie.json

# Overwrite with --force and emit machine-readable JSON summary (not the whole trie) to stdout:
PYTHONPATH=src python3 -m sid_doctor trie examples/sids_before.jsonl --out /tmp/sids_trie.json --force --json
```

Actual measured numbers on `examples/sids_before.jsonl` (`12` items, `3` levels):
- **Format / version:** `sid-doctor.trie` (`v1`)
- **Input items:** `12`
- **Unique codes in trie:** `9`
- **Collisions collapsed:** `3`
- **Levels (uniform depth):** `3`
- **Total trie nodes (w/ root):** `20`

- **Honest framing:** the exported trie stores **unique codes only** (colliding items collapse to a single code—run `sid-doctor repair` first if unique per-item IDs are needed). Constrained decoding guarantees `0%` invalid IDs **only** if the decoder actually restricts every decoding step to valid next tokens from the trie. No downstream retrieval quality (Recall/NDCG/MRR) is claimed; tries are built and loaded in memory.

### Checked-In Example Artifacts

- [`python_api.py`](python_api.py) — offline, stdlib-only end-to-end Python API example on tiny synthetic data (see [`../PYTHON_API.md`](../PYTHON_API.md))
- [`constrained_decoding.py`](constrained_decoding.py) — offline, stdlib-only trie-constrained vs. unconstrained beam search example using a synthetic hand-written scorer (see [`../PYTHON_API.md`](../PYTHON_API.md#7-trie-constrained-beam-search))
- [`sids_before.jsonl`](sids_before.jsonl), [`sids_after.jsonl`](sids_after.jsonl) — tiny 12-item synthetic SID illustrations for `audit` and `compare`
- [`predictions_cce.jsonl`](predictions_cce.jsonl) — tiny 5-query synthetic predictions illustration paired with `sids_before.jsonl` for `evaluate` (CCE)
- [`sids-before-audit.svg`](sids-before-audit.svg) — data-driven exact audit SVG generated from `audit examples/sids_before.jsonl --codebook-size 4 --svg examples/sids-before-audit.svg`
- [`report-card.md`](report-card.md) — unmodified Markdown report card from `demo`
- [`clinc150-report-card.md`](clinc150-report-card.md) — unmodified Markdown report card from `clinc150`
- [`clinc150-health.svg`](clinc150-health.svg) — data-driven SVG diagnostic summary from `clinc150`
- [`e2-partition-ambiguity.svg`](e2-partition-ambiguity.svg) — E2 partition-ambiguity summary visual (see [`../experiments/README.md`](../experiments/README.md))

See also: [`../README.md`](../README.md) · [`../PYTHON_API.md`](../PYTHON_API.md) · [`../DESIGN.md`](../DESIGN.md) · [`../experiments/README.md`](../experiments/README.md)
