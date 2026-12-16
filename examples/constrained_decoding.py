"""Offline, deterministic example of trie-constrained vs. unconstrained beam search.

Uses a tiny catalog of 3-level semantic IDs (codebook_size=4) and a clearly
SYNTHETIC, hand-written conditional scorer (not a trained model) to show:
  - Unconstrained beam search can place an invalid semantic ID at rank 1.
  - Trie-constrained beam search restricts every step to trie-valid next tokens,
    so every returned code is valid in the catalog trie.

Run from the repository root:
    PYTHONPATH=src python3 examples/constrained_decoding.py
"""

from __future__ import annotations

from sid_doctor import (
    PrefixTrie,
    constrained_beam_search,
    unconstrained_beam_search,
)

LEVELS = 3
CODEBOOK_SIZE = 4

# Tiny synthetic catalog: 6 valid semantic IDs out of 4^3 = 64 possible codes.
CATALOG_CODES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2),
    (0, 1, 3),
    (0, 2, 0),
    (1, 0, 1),
    (1, 2, 3),
    (3, 1, 0),
)


def synthetic_score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
    """Synthetic hand-written conditional log-score table (NOT a trained model).

    Returns scores over tokens 0..3 (plus an extra vocabulary token 99 that
    constrained decoding ignores). Deliberately favors invalid continuation
    (1, 3, 2) over valid catalog IDs to illustrate unconstrained invalid output.
    """
    # Extra vocabulary token (99) simulates a full model vocabulary.
    if prefix == ():
        return {0: -0.5, 1: -0.2, 2: -1.8, 3: -1.1, 99: -0.01}
    if prefix == (1,):
        return {0: -0.9, 1: -1.5, 2: -0.6, 3: -0.1, 99: -0.01}
    if prefix == (0,):
        return {0: -1.4, 1: -0.3, 2: -0.8, 3: -1.9, 99: -0.01}
    if prefix == (1, 3):
        return {0: -1.0, 1: -1.2, 2: -0.1, 3: -1.5, 99: -0.01}
    if prefix == (1, 2):
        return {0: -1.1, 1: -1.0, 2: -1.3, 3: -0.4, 99: -0.01}
    if prefix == (0, 1):
        return {0: -1.2, 1: -1.4, 2: -0.2, 3: -0.5, 99: -0.01}
    if prefix == (0, 2):
        return {0: -0.7, 1: -1.1, 2: -1.3, 3: -1.4, 99: -0.01}
    if prefix == (1, 0):
        return {0: -1.2, 1: -0.5, 2: -1.3, 3: -1.4, 99: -0.01}
    # Default synthetic fallback for any other unconstrained prefix.
    return {0: -1.0, 1: -1.1, 2: -1.2, 3: -1.3, 99: -0.01}


def main() -> None:
    trie = PrefixTrie(CATALOG_CODES)
    beam_width = 4
    num_results = 4

    unconstrained = unconstrained_beam_search(
        levels=LEVELS,
        codebook_size=CODEBOOK_SIZE,
        score_fn=synthetic_score_fn,
        beam_width=beam_width,
        num_results=num_results,
    )
    constrained = constrained_beam_search(
        trie=trie,
        score_fn=synthetic_score_fn,
        beam_width=beam_width,
        num_results=num_results,
    )

    print("=== sid-doctor Constrained Beam Search Example (synthetic scorer) ===")
    print(
        f"Catalog: {trie.size} valid codes out of {CODEBOOK_SIZE ** LEVELS} "
        f"(levels={LEVELS}, codebook_size={CODEBOOK_SIZE})"
    )
    print(f"Beam search: beam_width={beam_width}, num_results={num_results}")

    print("\nUnconstrained beam search (tokens 0..3, may return INVALID IDs):")
    for rank, res in enumerate(unconstrained, start=1):
        status = "VALID" if trie.contains(res.code) else "INVALID"
        print(f"  #{rank} code={res.code}  score={res.score:+.2f}  [{status}]")

    print("\nTrie-constrained beam search (valid next tokens only):")
    for rank, res in enumerate(constrained, start=1):
        status = "VALID" if trie.contains(res.code) else "INVALID"
        print(f"  #{rank} code={res.code}  score={res.score:+.2f}  [{status}]")

    unconstrained_invalid = sum(not trie.contains(r.code) for r in unconstrained)
    constrained_invalid = sum(not trie.contains(r.code) for r in constrained)
    print(
        f"\nSummary: unconstrained invalid={unconstrained_invalid}/{len(unconstrained)}, "
        f"constrained invalid={constrained_invalid}/{len(constrained)}."
    )
    print(
        "Note: synthetic hand-written scorer (not a trained model); beam search is "
        "approximate and makes no downstream retrieval quality claim."
    )


if __name__ == "__main__":
    main()
