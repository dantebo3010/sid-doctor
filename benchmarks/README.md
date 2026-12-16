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
