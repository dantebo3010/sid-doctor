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

1. **Add a second public dataset demo with full provenance**
   - *Scope:* Add an on-demand, never-bundled public dataset loader (analogous to `src/sid_doctor/clinc150.py`) using a clearly open-licensed dataset (e.g., CC BY / Apache-2.0 / MIT).
   - *Acceptance criteria:*
     - Fetches on demand into a gitignored `.cache/<dataset>/` directory; supports `--offline` and `--input PATH`.
     - Verifies file size and computes runtime SHA-256; prints dataset citation, exact source URL, license, and explicit embedding disclosure (e.g., hashed TF-IDF vs. precomputed vectors).
     - Unit tests run 100% offline using fixtures (zero network calls in `unittest`).

2. **Support an additional stdlib-only input format (JSONL or pre-computed SIDs)**
   - *Scope:* Either extend `src/sid_doctor/data.py` to load `.jsonl` / `.tsv` embeddings, or add a pre-computed Semantic ID ingestion path so users can diagnose IDs produced by an external RQ-VAE without re-running RK-Means.
   - *Acceptance criteria:*
     - Pure Python 3.10+ stdlib only; preserves existing safety caps (`MAX_ITEMS`, `MAX_DIM`) and validation errors.
     - Unit tests cover valid files, edge cases, and malformed inputs.
     - Exact accepted format is documented in `examples/README.md` and `DESIGN.md`.

3. **Add `--svg` output support to `demo` and `check`**
   - *Scope:* Expose `--svg PATH` on `demo` and `check` in `src/sid_doctor/cli.py`, reusing `format_svg` in `src/sid_doctor/report.py`.
   - *Acceptance criteria:*
     - Generates valid, self-contained SVG strictly from `DiagnosticReport` values with no external dependencies or fonts required.
     - Handles synthetic and user-supplied (`json:...` / `csv:...`) sources cleanly without assuming CLINC150 metadata.
     - Covered by unit tests in `tests/test_cli.py` (and report tests if applicable).

4. **Add a side-by-side diagnostic report diff command or helper**
   - *Scope:* Compare two `--json` outputs from `sid-doctor` (for example `K=16` vs. `K=32`, or before/after embedding changes) and print a compact delta table in ASCII and Markdown.
   - *Acceptance criteria:*
     - Pure stdlib, deterministic output, clear error messages on schema mismatch or missing files.
     - Unit tests verify metric deltas, grade changes, and CLI exit codes.
     - Documented with a verified copy-paste example in `examples/README.md`.

