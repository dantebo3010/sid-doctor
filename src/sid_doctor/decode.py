"""Standard-library-only reference implementation of trie-constrained beam search."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

from .trie import MAX_TRIE_LEVELS, PrefixTrie, TrieNode

DEFAULT_BEAM_WIDTH = 8
MAX_BEAM_WIDTH = 10_000
MAX_DECODE_LEVELS = MAX_TRIE_LEVELS
MAX_DECODE_CODEBOOK_SIZE = 100_000

DECODE_HONESTY_CAVEAT = (
    "Beam search is approximate: a narrow beam_width can prune the globally "
    "highest-scoring code before the final level. Step scores are summed as "
    "supplied by score_fn with no normalization or length penalty (all codes "
    "have fixed length). Constrained decoding guarantees 0% invalid IDs only "
    "because every step is restricted to trie-valid next tokens; unconstrained "
    "decoding may return invalid IDs. No downstream retrieval quality "
    "(Recall/NDCG/MRR) is claimed."
)

ScoreFn = Callable[[tuple[int, ...]], Mapping[int, Real]]


@dataclass(frozen=True)
class BeamResult:
    """Single decoded semantic ID tuple and its summed conditional score."""

    code: tuple[int, ...]
    score: float


def _validate_positive_int(value: Any, *, name: str, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be a positive integer, got {type(value).__name__} ({value!r})."
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    if value > max_value:
        raise ValueError(f"{name} ({value}) exceeds maximum allowed cap ({max_value}).")
    return value


def _validate_beam_params(
    beam_width: int,
    num_results: int | None,
) -> tuple[int, int]:
    bw = _validate_positive_int(
        beam_width,
        name="beam_width",
        max_value=MAX_BEAM_WIDTH,
    )
    if num_results is None:
        nr = bw
    else:
        nr = _validate_positive_int(
            num_results,
            name="num_results",
            max_value=MAX_BEAM_WIDTH,
        )
        if nr > bw:
            raise ValueError(
                f"num_results ({nr}) cannot exceed beam_width ({bw})."
            )
    return bw, nr


def _validate_score_fn(score_fn: Any) -> ScoreFn:
    if not callable(score_fn):
        raise ValueError(
            f"score_fn must be callable, got {type(score_fn).__name__}."
        )
    return score_fn


def _validate_fixed_length_trie(trie: Any) -> int:
    """Verify a PrefixTrie is non-empty and fixed-length, returning its depth.

    For exact ``PrefixTrie`` instances built or mutated only through
    ``PrefixTrie.__init__``, ``insert()``, ``trie_from_dict()``, or
    ``load_trie()`` without anomalies, returns the tracked depth in O(1);
    anomalies introduced via ``insert()`` and ``PrefixTrie`` subclasses fall
    back to full traversal validation. Direct manual mutation of ``trie.root``
    or ``TrieNode`` internals is unsupported and may bypass this fast path.
    """
    if not isinstance(trie, PrefixTrie):
        raise ValueError(
            f"Expected PrefixTrie instance, got {type(trie).__name__}."
        )
    if trie.size == 0 or not trie.root.children:
        raise ValueError("Cannot run constrained_beam_search on an empty PrefixTrie.")
    if trie.root.is_terminal:
        raise ValueError("PrefixTrie root cannot be terminal (empty code is invalid).")

    if (
        type(trie) is PrefixTrie
        and not trie._needs_full_validation
        and trie._uniform_levels is not None
        and 1 <= trie._uniform_levels <= MAX_DECODE_LEVELS
    ):
        return trie._uniform_levels

    stack: list[tuple[TrieNode, int]] = [(trie.root, 0)]
    expected_levels: int | None = None
    leaf_count = 0

    while stack:
        node, depth = stack.pop()
        if depth > MAX_DECODE_LEVELS:
            raise ValueError(
                f"PrefixTrie depth {depth} exceeds MAX_DECODE_LEVELS={MAX_DECODE_LEVELS}."
            )
        if not node.children:
            if not node.is_terminal:
                raise ValueError(
                    f"PrefixTrie contains a non-terminal dead-end node at depth {depth}."
                )
            if expected_levels is None:
                expected_levels = depth
            elif depth != expected_levels:
                raise ValueError(
                    f"PrefixTrie has mixed code lengths: found lengths {expected_levels} and {depth}."
                )
            leaf_count += 1
            continue

        if node.is_terminal:
            raise ValueError(
                f"PrefixTrie has mixed code lengths: terminal node at depth {depth} also has children."
            )

        for token, child in node.children.items():
            if isinstance(token, bool) or not isinstance(token, int):
                raise ValueError(
                    f"PrefixTrie contains non-integer token {token!r} "
                    f"({type(token).__name__}) at depth {depth}."
                )
            if token < 0:
                raise ValueError(
                    f"PrefixTrie contains negative token {token} at depth {depth}."
                )
            stack.append((child, depth + 1))

    if expected_levels is None or expected_levels < 1:
        raise ValueError("Cannot run constrained_beam_search on an empty PrefixTrie.")
    if leaf_count != trie.size:
        raise ValueError(
            f"PrefixTrie internal size mismatch: leaf count {leaf_count} != trie.size {trie.size}."
        )
    return expected_levels


def _call_score_fn(
    score_fn: ScoreFn,
    prefix: tuple[int, ...],
) -> Mapping[int, Real]:
    scores = score_fn(prefix)
    if type(scores) is not dict and not isinstance(scores, Mapping):
        raise ValueError(
            f"score_fn({prefix!r}) must return a Mapping, got {type(scores).__name__}."
        )
    return scores


_MISSING = object()
_isfinite = math.isfinite


def _extract_finite_score(
    scores: Mapping[int, Real],
    *,
    prefix: tuple[int, ...],
    token: int,
) -> float:
    raw = scores.get(token, _MISSING)
    if raw is _MISSING:
        raise ValueError(
            f"score_fn({prefix!r}) is missing required score for token {token}."
        )
    raw_type = type(raw)
    if raw_type is float:
        if not _isfinite(raw):
            raise ValueError(
                f"Score for prefix {prefix!r}, token {token} must be finite, got {raw!r}."
            )
        return raw
    if raw_type is int:
        try:
            return float(raw)
        except OverflowError as exc:
            raise ValueError(
                f"Score for prefix {prefix!r}, token {token} overflows float: {raw!r}."
            ) from exc
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise ValueError(
            f"Score for prefix {prefix!r}, token {token} must be a finite real number, "
            f"got {raw!r} ({type(raw).__name__})."
        )
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ValueError(
            f"Score for prefix {prefix!r}, token {token} overflows float: {raw!r}."
        ) from exc
    if not _isfinite(value):
        raise ValueError(
            f"Score for prefix {prefix!r}, token {token} must be finite, got {raw!r}."
        )
    return value


def _raise_ordered_score_error(
    tokens: Iterable[int],
    step_scores: Mapping[int, Real],
    prefix: tuple[int, ...],
    prefix_score: float,
) -> None:
    for token in tokens:
        token_score = _extract_finite_score(step_scores, prefix=prefix, token=token)
        total_score = prefix_score + token_score
        if not _isfinite(total_score):
            raise ValueError(
                f"Accumulated score for prefix {prefix!r}, token {token} "
                f"overflowed to non-finite value {total_score!r}."
            )


def _run_constrained_beam_search(
    *,
    trie: PrefixTrie,
    levels: int,
    score_fn: ScoreFn,
    beam_width: int,
    num_results: int,
) -> list[BeamResult]:
    # Beam entries are (-score, code, node); higher score -> smaller -score,
    # ties broken by lexicographically smaller code (which is unique, so node is never compared).
    beam: list[tuple[float, tuple[int, ...], TrieNode]] = [(0.0, (), trie.root)]
    isfinite = _isfinite
    nsmallest = heapq.nsmallest
    missing = _MISSING

    for _ in range(levels):
        candidates: list[tuple[float, tuple[int, ...], TrieNode]] = []
        cand_append = candidates.append
        for neg_prefix_score, prefix, node in beam:
            prefix_score = 0.0 if neg_prefix_score == 0.0 else -neg_prefix_score
            step_scores = _call_score_fn(score_fn, prefix)
            scores_get = step_scores.get
            children = node.children
            for token, child in children.items():
                raw = scores_get(token, missing)
                if type(raw) is float and isfinite(raw):
                    token_score = raw
                else:
                    # Validate in sorted token order so error messages match sorted traversal.
                    try:
                        token_score = _extract_finite_score(
                            step_scores, prefix=prefix, token=token
                        )
                    except ValueError:
                        _raise_ordered_score_error(
                            sorted(children), step_scores, prefix, prefix_score
                        )
                        raise
                total_score = prefix_score + token_score
                if not isfinite(total_score):
                    _raise_ordered_score_error(
                        sorted(children), step_scores, prefix, prefix_score
                    )
                cand_append(
                    (0.0 if total_score == 0.0 else -total_score, prefix + (token,), child)
                )

        if len(candidates) <= beam_width:
            candidates.sort()
            beam = candidates
        else:
            beam = nsmallest(beam_width, candidates)

    return [
        BeamResult(code=code, score=0.0 if neg_score == 0.0 else -neg_score)
        for neg_score, code, _ in beam[:num_results]
    ]


def _run_beam_search(
    *,
    levels: int,
    next_tokens_fn: Callable[[tuple[int, ...]], Iterable[int]],
    score_fn: ScoreFn,
    beam_width: int,
    num_results: int,
) -> list[BeamResult]:
    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    isfinite = _isfinite
    nsmallest = heapq.nsmallest
    missing = _MISSING

    for _ in range(levels):
        candidates: list[tuple[float, tuple[int, ...]]] = []
        cand_append = candidates.append
        for neg_prefix_score, prefix in beam:
            prefix_score = 0.0 if neg_prefix_score == 0.0 else -neg_prefix_score
            allowed_tokens = next_tokens_fn(prefix)
            step_scores = _call_score_fn(score_fn, prefix)
            scores_get = step_scores.get
            for token in allowed_tokens:
                raw = scores_get(token, missing)
                if type(raw) is float and isfinite(raw):
                    token_score = raw
                else:
                    token_score = _extract_finite_score(
                        step_scores,
                        prefix=prefix,
                        token=token,
                    )
                total_score = prefix_score + token_score
                if not isfinite(total_score):
                    raise ValueError(
                        f"Accumulated score for prefix {prefix!r}, token {token} "
                        f"overflowed to non-finite value {total_score!r}."
                    )
                cand_append(
                    (0.0 if total_score == 0.0 else -total_score, prefix + (token,))
                )

        if len(candidates) <= beam_width:
            candidates.sort()
            beam = candidates
        else:
            beam = nsmallest(beam_width, candidates)

    return [
        BeamResult(code=code, score=0.0 if neg_score == 0.0 else -neg_score)
        for neg_score, code in beam[:num_results]
    ]


def constrained_beam_search(
    trie: PrefixTrie,
    score_fn: ScoreFn,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    num_results: int | None = None,
) -> list[BeamResult]:
    """Run trie-constrained beam search over a fixed-length PrefixTrie.

    At each level, ``score_fn(prefix)`` is called for every surviving prefix
    tuple and must return a mapping from token to conditional score (e.g.,
    log-probability). Only tokens valid in ``trie`` for that prefix are
    expanded; extra tokens in the mapping (such as a full model vocabulary)
    are ignored. Step scores are summed as supplied (no normalization or
    length penalty).

    Beam search is approximate: a narrow ``beam_width`` can prune the globally
    highest-scoring code before the final level. Results are ordered by higher
    total score first, breaking ties by lexicographically smaller code. Every
    returned code is guaranteed to exist in ``trie`` with no duplicates.

    Validation uses an O(1) tracked-invariant fast path for ``PrefixTrie``
    instances built or mutated only via ``PrefixTrie.__init__``, ``insert()``,
    ``trie_from_dict()``, or ``load_trie()``; anomalies introduced via
    ``insert()`` fall back to full traversal validation. Direct manual mutation
    of ``trie.root`` or ``TrieNode`` internals is unsupported and may bypass
    tracked-invariant validation.
    """
    levels = _validate_fixed_length_trie(trie)
    validated_score_fn = _validate_score_fn(score_fn)
    bw, nr = _validate_beam_params(beam_width, num_results)

    results = _run_constrained_beam_search(
        trie=trie,
        levels=levels,
        score_fn=validated_score_fn,
        beam_width=bw,
        num_results=nr,
    )
    for result in results:
        if not trie.contains(result.code):
            raise RuntimeError(
                f"Internal error: constrained_beam_search produced code {result.code!r} not in trie."
            )
    return results


def unconstrained_beam_search(
    levels: int,
    codebook_size: int,
    score_fn: ScoreFn,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    num_results: int | None = None,
) -> list[BeamResult]:
    """Run unconstrained beam search over tokens ``0..codebook_size-1`` at each level.

    Provided for honest side-by-side comparison with ``constrained_beam_search``.
    Because decoding is not restricted to a catalog prefix trie, returned codes
    may be invalid semantic IDs that do not correspond to any catalog item.

    Beam search is approximate: a narrow ``beam_width`` can prune the globally
    highest-scoring code before the final level. Step scores are summed as
    supplied (no normalization or length penalty), and results are ordered by
    higher total score first, breaking ties by lexicographically smaller code.
    """
    validated_levels = _validate_positive_int(
        levels,
        name="levels",
        max_value=MAX_DECODE_LEVELS,
    )
    validated_codebook_size = _validate_positive_int(
        codebook_size,
        name="codebook_size",
        max_value=MAX_DECODE_CODEBOOK_SIZE,
    )
    validated_score_fn = _validate_score_fn(score_fn)
    bw, nr = _validate_beam_params(beam_width, num_results)

    vocab = range(validated_codebook_size)
    return _run_beam_search(
        levels=validated_levels,
        next_tokens_fn=lambda _prefix: vocab,
        score_fn=validated_score_fn,
        beam_width=bw,
        num_results=nr,
    )
