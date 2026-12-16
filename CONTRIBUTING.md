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
- Update `README.md` or `DESIGN.md` if you change metric formulas or CLI options.
- Ensure all tests pass before opening a pull request.
