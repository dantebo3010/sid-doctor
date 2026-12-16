# Contributing to sid-doctor

Thanks for your interest in improving `sid-doctor`!

## Project Principles

1. **Zero external dependencies**: Core library and CLI must use only the Python 3.10+ standard library.
2. **CPU-only & fast**: Everything should run quickly on a standard laptop CPU.
3. **Deterministic**: All randomized paths must accept an explicit `seed` and produce reproducible results.
4. **Clean-room & domain-neutral**: Keep framing generic (documents/items) and ground algorithms in published literature.
5. **Honest reporting**: Report numbers strictly from actual runs; never fabricate metrics or claim downstream retrieval gains.

## Local Development

```bash
# Run the test suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run the CLI demo
PYTHONPATH=src python3 -m sid_doctor demo
```

## Submitting Changes

- Keep changes focused, small, and well-tested with `unittest`.
- Add or update unit tests for any new metric, tokenizer behavior, file format, or CLI flag.
- Update `README.md`, `DESIGN.md`, `examples/README.md`, or `CHANGELOG.md` when behavior or CLI options change.
- Ensure all tests pass (`PYTHONPATH=src python3 -m unittest discover -s tests`) before opening a pull request.
- Disclose any AI assistance used in your pull request description, and include only numbers from commands you actually ran.

## Suggested Scoped Tasks (Good First Contributions)

The items below are concrete, self-contained ideas for contributors (listed here as suggestions rather than pre-opened issues):

1. **Support `.jsonl` and `.tsv` embedding inputs in `check`**
   - *Scope:* Extend `src/sid_doctor/data.py` (which currently supports `.json`, `.csv`, and `.npy` embeddings) to load `.jsonl`/`.ndjson` (one JSON object or vector per line) and `.tsv` (tab-delimited) embedding files.
   - *Acceptance criteria:*
     - Pure Python 3.10+ stdlib only; preserves existing safety caps (`MAX_ITEMS`, `MAX_DIM`), finite-float validation, `--ids` compatibility/conflict rules, and clean CLI errors.
     - Unit tests in `tests/test_data.py` and `tests/test_cli.py` cover valid files, edge cases, and malformed inputs.
     - Exact accepted formats are documented in `examples/README.md` and `DESIGN.md`.

2. **Add a side-by-side diagnostic report diff command or helper**
   - *Scope:* Compare two `--json` `DiagnosticReport` outputs from `demo`, `check`, or `clinc150` (for example `K=16` vs. `K=32`, standard vs. `--balanced`, or before/after embedding changes) and print a compact delta table in ASCII and Markdown (distinct from `compare`, which compares pre-computed SID files).
   - *Acceptance criteria:*
     - Pure stdlib, deterministic output, clear error messages on schema mismatch or missing files.
     - Unit tests verify metric deltas, grade changes, and CLI exit codes.
     - Documented with a verified copy-paste example in `examples/README.md`.

3. **Add a second public dataset CLI demo with full provenance**
   - *Scope:* Expose a second on-demand, never-bundled public dataset demo in `src/sid_doctor/cli.py` (currently only `clinc150` is wired as a CLI demo; `src/sid_doctor/banking77.py` already provides an on-demand CC-BY-4.0 loader used by E3, or a new loader can be added for another clearly open-licensed dataset such as CC BY / Apache-2.0 / MIT).
   - *Acceptance criteria:*
     - Fetches on demand into a gitignored `.cache/<dataset>/` directory; supports `--offline` and `--input PATH`.
     - Verifies file size and computes runtime SHA-256; prints dataset citation, exact source URL, license, and explicit embedding disclosure (e.g., hashed TF-IDF vs. precomputed vectors).
     - Unit tests run 100% offline using fixtures (zero network calls in `unittest`).

4. **Add `--svg` visual export for `audit` (pre-computed SIDs)**
   - *Scope:* Add a stdlib-only SVG formatter in `src/sid_doctor/report.py` for `AuditReport` and expose `--svg PATH` on `sid-doctor audit` in `src/sid_doctor/cli.py`.
   - *Acceptance criteria:*
     - Generates valid, self-contained SVG strictly from `AuditReport` values (exact collision rate, catalog coverage, per-level utilization, and inferred-codebook caveat if applicable; no 0–100 health score).
     - Creates parent directories and matches existing `--svg` CLI conventions without changing default outputs when `--svg` is omitted.
     - Covered by unit tests verifying XML/SVG parseability and exact metric rendering.

