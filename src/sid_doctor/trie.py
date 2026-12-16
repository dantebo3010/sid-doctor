"""Prefix trie for valid semantic ID storage and trie-constrained decoding."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class TrieNode:
    """Single node in a semantic ID prefix trie."""

    children: dict[int, TrieNode] = field(default_factory=dict)
    is_terminal: bool = False
    count: int = 0


def _softmax_sample(
    tokens: list[int],
    logits: list[float],
    temperature: float,
    rng: random.Random,
) -> int:
    if len(tokens) == 1:
        return tokens[0]
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    scaled = [val / temperature for val in logits]
    max_val = max(scaled)
    weights = [math.exp(val - max_val) for val in scaled]
    return rng.choices(tokens, weights=weights, k=1)[0]


class PrefixTrie:
    """Prefix trie over discrete semantic ID tuples.

    Guarantees 0% invalid IDs during trie-constrained decoding by restricting
    each decoding step to tokens that have a valid continuation in the trie.
    """

    def __init__(self, codes: Iterable[tuple[int, ...]] = ()) -> None:
        self.root = TrieNode()
        self._size = 0
        for code in codes:
            self.insert(code)

    @property
    def size(self) -> int:
        """Number of unique semantic IDs stored in the trie."""
        return self._size

    def insert(self, code: tuple[int, ...]) -> None:
        """Insert a semantic ID tuple into the trie."""
        if not code:
            raise ValueError("Cannot insert an empty semantic ID into PrefixTrie.")
        node = self.root
        node.count += 1
        for token in code:
            child = node.children.get(token)
            if child is None:
                child = TrieNode()
                node.children[token] = child
            node = child
            node.count += 1
        if not node.is_terminal:
            node.is_terminal = True
            self._size += 1

    def contains(self, code: tuple[int, ...]) -> bool:
        """Return True iff the exact semantic ID tuple exists in the trie."""
        node = self.root
        for token in code:
            child = node.children.get(token)
            if child is None:
                return False
            node = child
        return node.is_terminal

    def valid_next_tokens(self, prefix: tuple[int, ...] = ()) -> list[int]:
        """Return sorted valid next tokens for a given prefix."""
        node = self.root
        for token in prefix:
            child = node.children.get(token)
            if child is None:
                return []
            node = child
        return sorted(node.children.keys())

    def sample_constrained(
        self,
        rng: random.Random,
        temperature: float = 1.0,
        level_logits: list[list[float]] | None = None,
    ) -> tuple[int, ...]:
        """Sample a valid semantic ID by walking only valid trie edges.

        Because every step restricts choices to `node.children`, any sampled
        sequence is guaranteed to exist in the trie (0% invalid by construction).
        """
        if self._size == 0:
            raise ValueError("Cannot sample from an empty PrefixTrie.")

        node = self.root
        tokens: list[int] = []
        depth = 0

        while node.children:
            valid = sorted(node.children.keys())
            if level_logits is not None and depth < len(level_logits):
                vocab_logits = level_logits[depth]
                step_logits = [
                    vocab_logits[t] if 0 <= t < len(vocab_logits) else 0.0
                    for t in valid
                ]
            else:
                step_logits = [0.0] * len(valid)

            chosen = _softmax_sample(valid, step_logits, temperature, rng)
            tokens.append(chosen)
            node = node.children[chosen]
            depth += 1

            # Stop as soon as a terminal leaf is reached; for fixed-length SIDs
            # all terminals are leaves.
            if node.is_terminal and not node.children:
                break

        return tuple(tokens)


def sample_unconstrained_uniform(
    levels: int,
    codebook_size: int,
    rng: random.Random,
) -> tuple[int, ...]:
    """Sample a length-`levels` token sequence uniformly over [0, codebook_size)."""
    return tuple(rng.randrange(codebook_size) for _ in range(levels))


def sample_unconstrained_temperature(
    level_logits: list[list[float]],
    temperature: float,
    rng: random.Random,
) -> tuple[int, ...]:
    """Sample a sequence independently at each level using temperature-scaled logits."""
    tokens: list[int] = []
    for vocab_logits in level_logits:
        vocab = list(range(len(vocab_logits)))
        tokens.append(_softmax_sample(vocab, vocab_logits, temperature, rng))
    return tuple(tokens)
