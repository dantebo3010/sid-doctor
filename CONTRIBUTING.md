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

The item below is a concrete, self-contained idea for contributors (listed here as a suggestion rather than a pre-opened issue):

1. **Add a GitHub Actions CI workflow for multi-version Python testing**
   - *Scope:* Add `.github/workflows/ci.yml` running `PYTHONPATH=src python3 -m unittest discover -s tests -v` on pull requests and pushes across supported Python versions (3.10–3.13) with zero external dependencies.
   - *Acceptance criteria:*
     - Runs 100% offline without network dataset downloads or optional third-party packages.
     - Fails fast on test failures and keeps workflow permissions minimal (`contents: read`).
     - Documented briefly in `CONTRIBUTING.md` or `README.md`.

