# sid-doctor Examples & Copy-Paste Recipes

Every recipe below is **CPU-only** and uses only the **Python 3.10+ standard library** (zero external dependencies). Run commands from the repository root (or replace `PYTHONPATH=src python3 -m sid_doctor` with `sid-doctor` after `pip install -e . --no-build-isolation`).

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

## 3. Check Your Own Embeddings (`check --input`)

`sid-doctor check --input PATH` loads `.json` or `.csv` files directly (verified against [`src/sid_doctor/data.py`](../src/sid_doctor/data.py)).

### Accepted Input Formats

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

**CSV (`.csv`)** — blank rows are ignored; three variants are accepted:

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

---

## 4. Real Public Dataset Demo (`clinc150`)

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

---

## 5. Shareable Markdown Report Card, SVG Visual, and JSON

Generate a Markdown report card or structured JSON from `demo` or `check` (use `--report -` to print Markdown to stdout):

```bash
PYTHONPATH=src python3 -m sid_doctor demo --report /tmp/sid_doctor_demo_report.md
PYTHONPATH=src python3 -m sid_doctor demo --json
```

Generate both a Markdown report card and a self-contained, data-driven SVG summary from `clinc150` (`--svg` is currently available on `clinc150`; requires cached `.cache/clinc150/data_full.json` when using `--offline`):

```bash
PYTHONPATH=src python3 -m sid_doctor clinc150 --offline \
  --report /tmp/sid_doctor_clinc150.md \
  --svg /tmp/sid_doctor_clinc150.svg
```

### Checked-In Example Artifacts

- [`report-card.md`](report-card.md) — unmodified Markdown report card from `demo`
- [`clinc150-report-card.md`](clinc150-report-card.md) — unmodified Markdown report card from `clinc150`
- [`clinc150-health.svg`](clinc150-health.svg) — data-driven SVG diagnostic summary from `clinc150`
- [`e2-partition-ambiguity.svg`](e2-partition-ambiguity.svg) — E2 partition-ambiguity summary visual (see [`../experiments/README.md`](../experiments/README.md))

See also: [`../README.md`](../README.md) · [`../DESIGN.md`](../DESIGN.md) · [`../experiments/README.md`](../experiments/README.md)
