"""Tests for trie-constrained and unconstrained beam search in sid_doctor.decode."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import MappingProxyType

import sid_doctor
from sid_doctor import (
    DECODE_HONESTY_CAVEAT,
    DEFAULT_BEAM_WIDTH,
    MAX_BEAM_WIDTH,
    MAX_DECODE_CODEBOOK_SIZE,
    MAX_DECODE_LEVELS,
    BeamResult,
    PrefixTrie,
    constrained_beam_search,
    unconstrained_beam_search,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PATH = REPO_ROOT / "examples" / "constrained_decoding.py"


class TestBeamResultAndExports(unittest.TestCase):
    def test_beam_result_is_frozen_dataclass(self) -> None:
        self.assertTrue(dataclasses.is_dataclass(BeamResult))
        res = BeamResult(code=(0, 1, 2), score=-1.25)
        self.assertEqual(res.code, (0, 1, 2))
        self.assertEqual(res.score, -1.25)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            res.score = 0.0  # type: ignore[misc]

    def test_package_exports(self) -> None:
        expected = [
            "BeamResult",
            "DECODE_HONESTY_CAVEAT",
            "DEFAULT_BEAM_WIDTH",
            "MAX_BEAM_WIDTH",
            "MAX_DECODE_CODEBOOK_SIZE",
            "MAX_DECODE_LEVELS",
            "constrained_beam_search",
            "unconstrained_beam_search",
        ]
        for name in expected:
            self.assertIn(name, sid_doctor.__all__)
            self.assertTrue(hasattr(sid_doctor, name))
        self.assertIsInstance(DECODE_HONESTY_CAVEAT, str)
        self.assertIn("approximate", DECODE_HONESTY_CAVEAT.lower())


class TestConstrainedVsUnconstrainedBeamSearch(unittest.TestCase):
    def _build_fixture(self):
        # 4 valid codes in a 3-level, codebook_size=4 space (64 possible codes).
        codes = [(0, 1, 2), (0, 1, 3), (1, 0, 1), (2, 2, 0)]
        trie = PrefixTrie(codes)

        # Scorer strongly prefers invalid code (3, 3, 3) and invalid continuation (1, 3, 2).
        def score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
            if prefix == ():
                return {0: -1.0, 1: -0.5, 2: -1.5, 3: -0.05, 99: 10.0}
            if prefix == (3,):
                return {0: -2.0, 1: -2.0, 2: -2.0, 3: -0.05}
            if prefix == (3, 3):
                return {0: -2.0, 1: -2.0, 2: -2.0, 3: -0.05}
            if prefix == (1,):
                return {0: -0.6, 1: -2.0, 2: -2.0, 3: -0.1}
            if prefix == (1, 3):
                return {0: -2.0, 1: -2.0, 2: -0.1, 3: -2.0}
            if prefix == (1, 0):
                return {0: -2.0, 1: -0.4, 2: -2.0, 3: -2.0}
            if prefix == (0,):
                return {0: -2.0, 1: -0.2, 2: -2.0, 3: -2.0}
            if prefix == (0, 1):
                return {0: -2.0, 1: -2.0, 2: -0.1, 3: -0.3}
            if prefix == (2,):
                return {0: -2.0, 1: -2.0, 2: -0.5, 3: -2.0}
            if prefix == (2, 2):
                return {0: -0.5, 1: -2.0, 2: -2.0, 3: -2.0}
            return {0: -2.0, 1: -2.0, 2: -2.0, 3: -2.0}

        return trie, score_fn

    def test_constrained_all_valid_when_scorer_prefers_invalid(self) -> None:
        trie, score_fn = self._build_fixture()
        results = constrained_beam_search(trie, score_fn, beam_width=4, num_results=4)

        self.assertEqual(len(results), 4)
        for res in results:
            self.assertTrue(trie.contains(res.code), msg=f"Invalid code returned: {res.code}")

        # Exact expected scores and descending order:
        # (0, 1, 2): -1.0 + -0.2 + -0.1 = -1.3
        # (0, 1, 3): -1.0 + -0.2 + -0.3 = -1.5
        # (1, 0, 1): -0.5 + -0.6 + -0.4 = -1.5  (tie with (0, 1, 3); (0, 1, 3) < (1, 0, 1))
        # (2, 2, 0): -1.5 + -0.5 + -0.5 = -2.5
        self.assertEqual(
            [r.code for r in results],
            [(0, 1, 2), (0, 1, 3), (1, 0, 1), (2, 2, 0)],
        )
        expected_scores = [-1.3, -1.5, -1.5, -2.5]
        for res, exp in zip(results, expected_scores):
            self.assertAlmostEqual(res.score, exp, places=12)

    def test_unconstrained_top_result_is_invalid_in_same_setup(self) -> None:
        trie, score_fn = self._build_fixture()
        results = unconstrained_beam_search(
            levels=3,
            codebook_size=4,
            score_fn=score_fn,
            beam_width=4,
            num_results=4,
        )

        self.assertEqual(len(results), 4)
        self.assertEqual(results[0].code, (3, 3, 3))
        self.assertAlmostEqual(results[0].score, -0.15, places=12)
        self.assertFalse(trie.contains(results[0].code))
        self.assertEqual(results[1].code, (1, 3, 2))
        self.assertAlmostEqual(results[1].score, -0.7, places=12)
        self.assertFalse(trie.contains(results[1].code))

    def test_prefix_dependent_conditional_scores(self) -> None:
        trie = PrefixTrie([(0, 0), (0, 1), (1, 0), (1, 1)])
        seen_prefixes: list[tuple[int, ...]] = []

        def score_fn(prefix: tuple[int, ...]) -> MappingProxyType[int, float]:
            seen_prefixes.append(prefix)
            if prefix == ():
                return MappingProxyType({0: -0.5, 1: -0.4})
            if prefix == (0,):
                # Under prefix (0,), token 1 is strongly preferred.
                return MappingProxyType({0: -2.0, 1: -0.1})
            if prefix == (1,):
                # Under prefix (1,), token 0 is preferred, but total is worse than (0, 1).
                return MappingProxyType({0: -0.5, 1: -1.5})
            raise AssertionError(f"Unexpected prefix {prefix!r}")

        results = constrained_beam_search(trie, score_fn, beam_width=4, num_results=4)
        self.assertEqual(seen_prefixes, [(), (1,), (0,)])
        self.assertEqual([r.code for r in results], [(0, 1), (1, 0), (1, 1), (0, 0)])
        self.assertAlmostEqual(results[0].score, -0.6, places=12)
        self.assertAlmostEqual(results[1].score, -0.9, places=12)
        self.assertAlmostEqual(results[2].score, -1.9, places=12)
        self.assertAlmostEqual(results[3].score, -2.5, places=12)

    def test_deterministic_tie_breaking_final_and_during_pruning(self) -> None:
        # Four prefixes at level 1 all tie at score -1.0; beam_width=2 must keep
        # lexicographically smallest prefixes (0,) and (1,), pruning (2,) and (3,)
        # even though (3, 0) would have scored higher at level 2.
        trie = PrefixTrie([(0, 0), (1, 0), (2, 0), (3, 0)])

        def score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
            if prefix == ():
                return {3: -1.0, 1: -1.0, 2: -1.0, 0: -1.0}
            if prefix == (3,):
                return {0: 10.0}
            return {0: -0.5}

        results = constrained_beam_search(trie, score_fn, beam_width=2)
        self.assertEqual(results, [BeamResult((0, 0), -1.5), BeamResult((1, 0), -1.5)])

        # Unconstrained tie-breaking across all 4 codes of length 2.
        unconstrained = unconstrained_beam_search(
            levels=2,
            codebook_size=2,
            score_fn=lambda _p: {1: -0.5, 0: -0.5},
            beam_width=4,
        )
        self.assertEqual(
            [r.code for r in unconstrained],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
        )

    def test_narrow_beam_approximation_prunes_global_best(self) -> None:
        # (1, 0) has globally highest total score (-0.6 + -0.05 = -0.65),
        # while (0, 0) has higher level-1 prefix score (-0.5) but worse total (-0.5 + -1.0 = -1.5).
        trie = PrefixTrie([(0, 0), (1, 0)])

        def score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
            if prefix == ():
                return {0: -0.5, 1: -0.6}
            if prefix == (0,):
                return {0: -1.0}
            if prefix == (1,):
                return {0: -0.05}
            return {}

        narrow = constrained_beam_search(trie, score_fn, beam_width=1)
        self.assertEqual(narrow, [BeamResult((0, 0), -1.5)])

        wider = constrained_beam_search(trie, score_fn, beam_width=2, num_results=1)
        self.assertEqual(wider, [BeamResult((1, 0), -0.65)])

    def test_num_results_and_no_duplicates_when_trie_smaller_than_beam(self) -> None:
        trie = PrefixTrie([(0, 1), (1, 0)])
        score_fn = lambda _p: {0: -0.2, 1: -0.5}

        # Default num_results = beam_width, capped cleanly by trie size with no duplicates.
        res_default = constrained_beam_search(trie, score_fn, beam_width=DEFAULT_BEAM_WIDTH)
        self.assertEqual(len(res_default), 2)
        self.assertEqual(len({r.code for r in res_default}), 2)

        # Explicit num_results < beam_width truncates cleanly.
        res_top1 = constrained_beam_search(trie, score_fn, beam_width=4, num_results=1)
        self.assertEqual(len(res_top1), 1)
        self.assertEqual(res_top1[0].code, (0, 1))

    def test_extra_vocabulary_tokens_ignored(self) -> None:
        trie = PrefixTrie([(0, 2)])

        def score_fn(prefix: tuple[int, ...]) -> dict[int, object]:
            if prefix == ():
                # Token 0 is needed; extra tokens include invalid values/non-numbers and must be ignored.
                return {0: -0.25, 1: float("nan"), 2: float("inf"), 999: "not-a-number"}
            if prefix == (0,):
                return {2: -0.75, 0: True, 3: None}
            return {}

        results = constrained_beam_search(trie, score_fn, beam_width=2)  # type: ignore[arg-type]
        self.assertEqual(results, [BeamResult((0, 2), -1.0)])

        # Extra tokens outside 0..codebook_size-1 are also ignored by unconstrained search.
        unconstrained = unconstrained_beam_search(
            levels=1,
            codebook_size=2,
            score_fn=lambda _p: {0: -0.2, 1: -0.4, 2: float("nan"), 99: "ignored"},  # type: ignore[arg-type,return-value]
            beam_width=2,
        )
        self.assertEqual(unconstrained, [BeamResult((0,), -0.2), BeamResult((1,), -0.4)])


class TestBeamSearchValidation(unittest.TestCase):
    def test_empty_trie_raises(self) -> None:
        trie = PrefixTrie()
        with self.assertRaisesRegex(ValueError, "empty"):
            constrained_beam_search(trie, lambda _p: {0: 0.0})

    def test_mixed_length_trie_raises(self) -> None:
        trie_diff_leaves = PrefixTrie([(0, 1), (1, 2, 3)])
        with self.assertRaisesRegex(ValueError, "mixed code lengths"):
            constrained_beam_search(trie_diff_leaves, lambda _p: {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0})

        trie_prefix_terminal = PrefixTrie([(0, 1), (0, 1, 2)])
        with self.assertRaisesRegex(ValueError, "mixed code lengths"):
            constrained_beam_search(trie_prefix_terminal, lambda _p: {0: 0.0, 1: 0.0, 2: 0.0})

    def test_non_trie_argument_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "PrefixTrie"):
            constrained_beam_search([(0, 1)], lambda _p: {0: 0.0, 1: 0.0})  # type: ignore[arg-type]

    def test_missing_token_score_names_prefix_and_token(self) -> None:
        trie = PrefixTrie([(0, 2)])

        def score_fn(prefix: tuple[int, ...]) -> dict[int, float]:
            if prefix == ():
                return {0: -0.1}
            return {1: -0.2}  # missing token 2 for prefix (0,)

        with self.assertRaises(ValueError) as ctx:
            constrained_beam_search(trie, score_fn, beam_width=2)
        msg = str(ctx.exception)
        self.assertIn("(0,)", msg)
        self.assertIn("2", msg)

        with self.assertRaises(ValueError) as ctx2:
            unconstrained_beam_search(
                levels=1,
                codebook_size=3,
                score_fn=lambda _p: {0: -0.1, 1: -0.2},  # missing token 2
                beam_width=2,
            )
        msg2 = str(ctx2.exception)
        self.assertIn("()", msg2)
        self.assertIn("2", msg2)

    def test_non_finite_bool_and_non_number_scores_rejected(self) -> None:
        trie = PrefixTrie([(0,)])
        bad_values = [
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            "0.5",
            None,
            1 + 2j,
        ]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    constrained_beam_search(trie, lambda _p, v=bad: {0: v}, beam_width=1)  # type: ignore[arg-type,return-value]
                with self.assertRaises(ValueError):
                    unconstrained_beam_search(
                        levels=1,
                        codebook_size=1,
                        score_fn=lambda _p, v=bad: {0: v},  # type: ignore[arg-type,return-value]
                        beam_width=1,
                    )

    def test_non_mapping_or_non_callable_score_fn_rejected(self) -> None:
        trie = PrefixTrie([(0,)])
        with self.assertRaisesRegex(ValueError, "callable"):
            constrained_beam_search(trie, {0: -0.1})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Mapping"):
            constrained_beam_search(trie, lambda _p: [-0.1])  # type: ignore[arg-type,return-value]
        with self.assertRaisesRegex(ValueError, "Mapping"):
            unconstrained_beam_search(1, 1, lambda _p: [-0.1])  # type: ignore[arg-type,return-value]

    def test_invalid_beam_width_num_results_levels_codebook_size(self) -> None:
        trie = PrefixTrie([(0, 1)])
        score_fn = lambda _p: {0: -0.1, 1: -0.2}

        for bad_bw in (0, -1, True, False, 1.5, "2", MAX_BEAM_WIDTH + 1):
            with self.subTest(beam_width=bad_bw):
                with self.assertRaises(ValueError):
                    constrained_beam_search(trie, score_fn, beam_width=bad_bw)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    unconstrained_beam_search(2, 2, score_fn, beam_width=bad_bw)  # type: ignore[arg-type]

        for bad_nr in (0, -2, True, False, 1.0, "1", 5):
            with self.subTest(num_results=bad_nr):
                with self.assertRaises(ValueError):
                    constrained_beam_search(trie, score_fn, beam_width=4, num_results=bad_nr)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    unconstrained_beam_search(2, 2, score_fn, beam_width=4, num_results=bad_nr)  # type: ignore[arg-type]

        for bad_levels in (0, -1, True, False, 2.0, "3", MAX_DECODE_LEVELS + 1):
            with self.subTest(levels=bad_levels):
                with self.assertRaises(ValueError):
                    unconstrained_beam_search(bad_levels, 2, score_fn)  # type: ignore[arg-type]

        for bad_k in (0, -3, True, False, 2.5, "4", MAX_DECODE_CODEBOOK_SIZE + 1):
            with self.subTest(codebook_size=bad_k):
                with self.assertRaises(ValueError):
                    unconstrained_beam_search(2, bad_k, score_fn)  # type: ignore[arg-type]

    def test_insert_after_init_malformed_trie_still_rejected(self) -> None:
        trie_prefix = PrefixTrie([(0, 1), (0, 2)])
        trie_prefix.insert((0, 1, 2))
        with self.assertRaisesRegex(ValueError, "mixed code lengths"):
            constrained_beam_search(trie_prefix, lambda _p: {0: 0.0, 1: 0.0, 2: 0.0})

        trie_branch = PrefixTrie([(0, 1)])
        trie_branch.insert((1, 2, 3))
        with self.assertRaisesRegex(ValueError, "mixed code lengths"):
            constrained_beam_search(trie_branch, lambda _p: {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0})

        trie_neg = PrefixTrie([(0, 1)])
        trie_neg.insert((-1, 1))
        with self.assertRaisesRegex(ValueError, "negative token"):
            constrained_beam_search(trie_neg, lambda _p: {0: 0.0, 1: 0.0, -1: 0.0})

        for bad_tok in (True, "0", 1.5):
            with self.subTest(bad_tok=bad_tok):
                trie_bad = PrefixTrie([(0, 1)])
                trie_bad.insert((bad_tok, 1))  # type: ignore[arg-type]
                with self.assertRaisesRegex(ValueError, "non-integer token"):
                    constrained_beam_search(trie_bad, lambda _p: {0: 0.0, 1: 0.0})

    def test_empty_and_nonempty_generator_codes(self) -> None:
        empty_trie = PrefixTrie(c for c in ())
        self.assertEqual(empty_trie.size, 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            constrained_beam_search(empty_trie, lambda _p: {0: 0.0})

        gen_trie = PrefixTrie(c for c in [(0, 1), (0, 2)])
        results = constrained_beam_search(gen_trie, lambda _p: {0: -0.1, 1: -0.2, 2: -0.3}, beam_width=2)
        self.assertEqual(results, [BeamResult((0, 1), -0.30000000000000004), BeamResult((0, 2), -0.4)])

    def test_constrained_error_reports_smallest_offending_token_deterministically(self) -> None:
        # Insert tokens in reverse order so dict order visits 5 before 2.
        trie = PrefixTrie([(5,), (2,)])
        with self.assertRaises(ValueError) as ctx_missing:
            constrained_beam_search(trie, lambda _p: {}, beam_width=2)
        self.assertIn("token 2", str(ctx_missing.exception))

        with self.assertRaises(ValueError) as ctx_nan:
            constrained_beam_search(
                trie, lambda _p: {5: float("nan"), 2: float("inf")}, beam_width=2
            )
        self.assertIn("token 2", str(ctx_nan.exception))

    def test_equivalence_with_reference_beam_search_including_ties_and_int_scores(self) -> None:
        import random
        from fractions import Fraction

        rng = random.Random(1234)
        codes = [
            tuple(rng.randrange(8) for _ in range(3))
            for _ in range(80)
        ]
        trie = PrefixTrie(codes)

        # Mix float, int, Fraction, and exact ties (including 0.0).
        level_scores = [
            {t: (0.0 if t == 0 else (-t % 3) * 0.5) for t in range(8)},
            {t: (-1 if t % 2 == 0 else Fraction(-1, 2)) for t in range(8)},
            {t: -float(t % 4) * 0.25 for t in range(8)},
        ]
        score_fn = lambda p: level_scores[len(p)]

        def naive_beam(levels: int, next_fn, bw: int, nr: int) -> list[BeamResult]:
            beam = [((), 0.0)]
            for _ in range(levels):
                cands = []
                for prefix, pscore in beam:
                    smap = score_fn(prefix)
                    for tok in next_fn(prefix):
                        total = pscore + float(smap[tok])
                        if total == 0.0:
                            total = 0.0
                        cands.append((prefix + (tok,), total))
                cands.sort(key=lambda item: (-item[1], item[0]))
                beam = cands[:bw]
            return [BeamResult(c, s) for c, s in beam[:nr]]

        for bw in (1, 4, 16, 128):
            nr = min(bw, 10)
            self.assertEqual(
                constrained_beam_search(trie, score_fn, beam_width=bw, num_results=nr),
                naive_beam(3, trie.valid_next_tokens, bw, nr),
            )
            self.assertEqual(
                unconstrained_beam_search(3, 8, score_fn, beam_width=bw, num_results=nr),
                naive_beam(3, lambda _p: range(8), bw, nr),
            )


class TestConstrainedDecodingExample(unittest.TestCase):
    def _run_example(self) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
        return subprocess.run(
            [sys.executable, str(EXAMPLE_PATH)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_example_runs_deterministically_and_shows_invalid_vs_valid(self) -> None:
        run1 = self._run_example()
        run2 = self._run_example()
        self.assertEqual(run1.returncode, 0, msg=f"stderr:\n{run1.stderr}")
        self.assertEqual(run1.stdout, run2.stdout)

        out = run1.stdout
        self.assertIn("Unconstrained beam search", out)
        self.assertIn("#1 code=(1, 3, 2)  score=-0.40  [INVALID]", out)
        self.assertIn("Trie-constrained beam search", out)
        self.assertIn("#1 code=(0, 1, 2)  score=-1.00  [VALID]", out)
        self.assertIn("Summary: unconstrained invalid=1/4, constrained invalid=0/4.", out)
        self.assertIn("synthetic hand-written scorer (not a trained model)", out)


if __name__ == "__main__":
    unittest.main()
