"""Tests for PrefixTrie membership and constrained vs unconstrained decoding."""

from __future__ import annotations

import random
import unittest

from sid_doctor.trie import (
    PrefixTrie,
    sample_unconstrained_temperature,
    sample_unconstrained_uniform,
)


class TestPrefixTrie(unittest.TestCase):
    def test_insert_contains_and_valid_next_tokens(self) -> None:
        codes = [(0, 1, 2), (0, 1, 5), (0, 3, 1), (2, 0, 0)]
        trie = PrefixTrie(codes)

        self.assertEqual(trie.size, 4)
        for c in codes:
            self.assertTrue(trie.contains(c))

        # Partial prefixes and unseen tuples must not match.
        self.assertFalse(trie.contains((0, 1)))
        self.assertFalse(trie.contains((0, 1, 3)))
        self.assertFalse(trie.contains((9, 9, 9)))

        self.assertEqual(trie.valid_next_tokens(()), [0, 2])
        self.assertEqual(trie.valid_next_tokens((0,)), [1, 3])
        self.assertEqual(trie.valid_next_tokens((0, 1)), [2, 5])
        self.assertEqual(trie.valid_next_tokens((9,)), [])

    def test_trie_constrained_decoding_zero_invalid_by_construction(self) -> None:
        codes = [(0, 2, 1), (0, 4, 3), (3, 1, 0), (5, 5, 2)]
        trie = PrefixTrie(codes)
        logits = [[float(i) for i in range(6)] for _ in range(3)]

        for temp in (0.2, 1.0, 2.5):
            rng = random.Random(42)
            for _ in range(300):
                sample = trie.sample_constrained(rng, temperature=temp, level_logits=logits)
                self.assertTrue(trie.contains(sample))

    def test_unconstrained_decoding_produces_invalid_ids_in_sparse_space(self) -> None:
        # Only 2 valid codes out of 10^3 = 1000 possible codes.
        trie = PrefixTrie([(0, 0, 0), (1, 1, 1)])
        rng = random.Random(7)

        uniform_invalid = sum(
            not trie.contains(sample_unconstrained_uniform(3, 10, rng))
            for _ in range(200)
        )
        self.assertGreater(uniform_invalid, 180)

        logits = [[0.0] * 10 for _ in range(3)]
        temp_invalid = sum(
            not trie.contains(sample_unconstrained_temperature(logits, 0.8, rng))
            for _ in range(200)
        )
        self.assertGreater(temp_invalid, 180)

    def test_empty_trie_sampling_raises(self) -> None:
        trie = PrefixTrie()
        with self.assertRaises(ValueError):
            trie.sample_constrained(random.Random(0))


if __name__ == "__main__":
    unittest.main()
