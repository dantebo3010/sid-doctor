---
name: Bug report
about: Report a reproducible bug in sid-doctor
title: "[bug]: "
labels: bug
assignees: ''
---

## Summary

A clear, concise description of what went wrong.

## Reproduction Command

Provide the exact command (and minimal input file/snippet if using `--input`) that reproduces the issue:

```bash
PYTHONPATH=src python3 -m sid_doctor ...
```

## Expected Behavior

What you expected to happen.

## Actual Behavior / Output

Paste the exact terminal output, traceback, or JSON/Markdown output from your run. Include only numbers actually produced by the command above.

```text
...
```

## Environment

- **Python version:** (e.g. `python3 --version`)
- **OS / architecture:** (e.g. Linux x86_64, macOS arm64)
- **Git commit / branch:** (e.g. `git rev-parse --short HEAD`)
- **Install method:** (`PYTHONPATH=src` / `pip install -e .`)

## Dataset Provenance (if applicable)

If this bug involves a dataset or embedding file:
- **Dataset name & split:**
- **Exact source URL & license:**
- **Embedding type:** (e.g., hashed TF-IDF, specific neural encoder, synthetic)
- **File size / SHA-256 (if public):**

## Additional Context

Any other details (e.g. whether `PYTHONPATH=src python3 -m unittest discover -s tests` passes in your environment).
