## Summary

Briefly describe what this PR changes and why.

## Verification & Reproduction Commands

List the exact commands you ran and their observed outcomes (do not include unrun commands or estimated numbers):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
# Add any CLI / example commands you ran:
```

## Environment

- **Python version:**
- **OS:**

## Dataset Provenance & Licensing (if applicable)

If this PR adds or references a dataset or dataset results:
- **Dataset name, split, and citation:**
- **Exact source URL & license:**
- **Verification (byte size / SHA-256) & offline support:**
- **Embedding disclosure (e.g. hashed TF-IDF vs. neural embeddings):**
- [ ] Dataset files are **not** bundled or committed into the repository.

## Checklist

- [ ] Pure Python 3.10+ standard library only (no new external dependencies) and CPU-only
- [ ] All tests pass (`PYTHONPATH=src python3 -m unittest discover -s tests`)
- [ ] No invented benchmarks, users, adoption claims, or unverified numbers (all reported metrics copied from actual runs)
- [ ] Related docs updated (`README.md`, `DESIGN.md`, `examples/README.md`, `CHANGELOG.md` as appropriate)
- [ ] No workflow/CI files added unexpectedly

## AI-Assistance Disclosure

State honestly whether AI tools were used to author, edit, or review this contribution, and confirm a human reviewed and verified the changes:

- [ ] AI assistance was used (briefly note how) and all changes were human-reviewed and locally verified.
- [ ] No AI assistance was used.
