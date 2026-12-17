"""Prefix trie for valid semantic ID storage, constrained decoding, and portable export."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .sidfiles import MAX_SID_ITEMS, load_sids

TRIE_FORMAT = "sid-doctor.trie"
TRIE_FORMAT_VERSION = 1
MAX_TRIE_LEVELS = 256

TRIE_HONESTY_CAVEAT = (
    "This trie stores unique semantic ID codes only; colliding items collapse "
    "to a single code (run `sid-doctor repair` first if unique per-item IDs are "
    "needed). Constrained decoding guarantees 0% invalid IDs only if the "
    "decoder actually restricts every decoding step to valid next tokens from "
    "this trie. No downstream retrieval quality (Recall/NDCG/MRR) is claimed; "
    "tries are built and loaded in memory."
)

_EXPECTED_ARTIFACT_KEYS = frozenset(
    {"format", "version", "levels", "n_items", "n_unique_codes", "n_nodes", "root"}
)

_TOKEN_CACHE_LIMIT = 4096
_TOKEN_STR_CACHE: tuple[str, ...] = tuple(str(i) for i in range(_TOKEN_CACHE_LIMIT))
_STR_TO_TOKEN_CACHE: dict[str, int] = {
    _TOKEN_STR_CACHE[i]: i for i in range(_TOKEN_CACHE_LIMIT)
}
_INDENT_CACHE: tuple[str, ...] = tuple("  " * i for i in range(MAX_TRIE_LEVELS + 4))


@dataclass(frozen=True)
class TrieExportReport:
    """Summary report for portable prefix-trie JSON export."""

    format: str
    version: int
    source: str
    output_path: str
    n_items: int
    n_unique_codes: int
    collisions_collapsed: int
    levels: int
    n_nodes: int
    honesty_caveat: str
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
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

    Supported construction and mutation entry points are ``PrefixTrie.__init__``,
    ``insert()``, ``trie_from_dict()``, and ``load_trie()``. Fixed-length and
    token invariants are tracked incrementally through those methods, and any
    anomaly introduced via ``insert()`` falls back to full traversal validation.
    Direct manual mutation of ``root`` or ``TrieNode`` internals is unsupported
    and may bypass tracked-invariant validation fast paths (such as
    ``constrained_beam_search``).
    """

    def __init__(self, codes: Iterable[tuple[int, ...]] = ()) -> None:
        self.root = TrieNode()
        self._size = 0
        self._uniform_levels: int | None = None
        self._needs_full_validation: bool = False
        if not codes:
            return
        if type(self) is not PrefixTrie:
            for code in codes:
                self.insert(code)
            return

        root = self.root
        node_cls = TrieNode
        size = 0
        uniform_levels: int | None = None
        needs_full = False
        max_levels = MAX_TRIE_LEVELS

        for code in codes:
            if not code:
                self._size = size
                self._uniform_levels = uniform_levels
                self._needs_full_validation = needs_full
                raise ValueError("Cannot insert an empty semantic ID into PrefixTrie.")
            node = root
            node.count += 1
            code_len = 0
            for token in code:
                code_len += 1
                if not needs_full and (type(token) is not int or token < 0):
                    needs_full = True
                children = node.children
                child = children.get(token)
                if child is None:
                    child = node_cls()
                    children[token] = child
                node = child
                node.count += 1
            if not needs_full:
                if uniform_levels is None:
                    if code_len > max_levels:
                        needs_full = True
                    else:
                        uniform_levels = code_len
                elif code_len != uniform_levels:
                    needs_full = True
            if not node.is_terminal:
                node.is_terminal = True
                size += 1

        self._size = size
        self._uniform_levels = uniform_levels
        self._needs_full_validation = needs_full

    @property
    def size(self) -> int:
        """Number of unique semantic IDs stored in the trie."""
        return self._size

    def insert(self, code: tuple[int, ...]) -> None:
        """Insert a semantic ID tuple into the trie.

        This is the supported mutation method; fixed-length and token invariants
        are tracked incrementally, and any anomaly (mixed lengths, negative or
        non-int tokens, or depth exceeding ``MAX_TRIE_LEVELS``) triggers full
        traversal validation on subsequent serialization or decoding.
        """
        if not code:
            raise ValueError("Cannot insert an empty semantic ID into PrefixTrie.")
        node = self.root
        node.count += 1
        code_len = 0
        needs_full = self._needs_full_validation
        node_cls = TrieNode
        for token in code:
            code_len += 1
            if not needs_full and (type(token) is not int or token < 0):
                needs_full = True
            children = node.children
            child = children.get(token)
            if child is None:
                child = node_cls()
                children[token] = child
            node = child
            node.count += 1
        if not needs_full:
            uniform_levels = self._uniform_levels
            if uniform_levels is None:
                if code_len > MAX_TRIE_LEVELS:
                    needs_full = True
                else:
                    self._uniform_levels = code_len
            elif code_len != uniform_levels:
                needs_full = True
        if needs_full:
            self._needs_full_validation = True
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


def _require_strict_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Field {field_name!r} must be an integer, got {type(value).__name__} ({value!r})."
        )
    return value


def _parse_canonical_token_key(key: Any, *, context: str) -> int:
    if not isinstance(key, str):
        raise ValueError(
            f"Trie token key must be a string, got {type(key).__name__} ({context})."
        )
    if not key:
        raise ValueError(f"Empty token key in trie ({context}).")
    if not (key.isascii() and key.isdigit()):
        raise ValueError(
            f"Invalid token key {key!r}: must be a canonical non-negative "
            f"base-10 integer string ({context})."
        )
    if len(key) > 1 and key.startswith("0"):
        raise ValueError(
            f"Non-canonical token key {key!r} with leading zero is not allowed ({context})."
        )
    return int(key)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if not pairs:
        return {}
    obj = dict(pairs)
    if len(obj) != len(pairs):
        seen: set[str] = set()
        for key, _ in pairs:
            if key in seen:
                raise ValueError(f"Duplicate JSON object key {key!r} in trie artifact.")
            seen.add(key)
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(
        f"Non-finite JSON constant {token!r} is not allowed in trie artifact."
    )


def _validate_trie_export_header(
    trie: PrefixTrie,
    *,
    n_items: int | None = None,
) -> int:
    if not isinstance(trie, PrefixTrie):
        raise ValueError(
            f"Expected PrefixTrie instance, got {type(trie).__name__}."
        )
    if trie.size == 0 or not trie.root.children:
        raise ValueError("Cannot export an empty PrefixTrie.")
    if trie.size > MAX_SID_ITEMS:
        raise ValueError(
            f"PrefixTrie has {trie.size} unique codes, exceeding MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )
    if trie.root.is_terminal:
        raise ValueError("PrefixTrie root cannot be terminal (empty code is invalid).")

    if n_items is None:
        return trie.size
    resolved_n_items = _require_strict_int(n_items, field_name="n_items")
    if resolved_n_items < trie.size:
        raise ValueError(
            f"n_items ({resolved_n_items}) cannot be less than unique codes ({trie.size})."
        )
    if resolved_n_items > MAX_SID_ITEMS:
        raise ValueError(
            f"n_items ({resolved_n_items}) exceeds MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )
    return resolved_n_items


def trie_to_dict(
    trie: PrefixTrie,
    *,
    n_items: int | None = None,
) -> dict[str, Any]:
    """Serialize a non-empty fixed-length PrefixTrie to a versioned, deterministic dict."""
    resolved_n_items = _validate_trie_export_header(trie, n_items=n_items)

    root_dict: dict[str, Any] = {}
    stack: list[tuple[TrieNode, dict[str, Any], int]] = [(trie.root, root_dict, 0)]
    expected_levels: int | None = None
    leaf_count = 0
    node_count = 1
    token_str_cache = _TOKEN_STR_CACHE
    cache_limit = _TOKEN_CACHE_LIMIT
    max_levels = MAX_TRIE_LEVELS

    while stack:
        node, target_dict, depth = stack.pop()
        if depth > max_levels:
            raise ValueError(
                f"PrefixTrie depth {depth} exceeds MAX_TRIE_LEVELS={MAX_TRIE_LEVELS}."
            )
        children = node.children
        if not children:
            if not node.is_terminal:
                raise ValueError(
                    f"PrefixTrie contains a non-terminal dead-end node at depth {depth}."
                )
            if expected_levels is None:
                expected_levels = depth
            elif depth != expected_levels:
                raise ValueError(
                    f"PrefixTrie has inconsistent code lengths: found {depth} and {expected_levels}."
                )
            leaf_count += 1
            continue

        if node.is_terminal:
            raise ValueError(
                f"PrefixTrie has inconsistent code lengths: terminal node at depth {depth} also has children."
            )

        for tok in children:
            if type(tok) is int:
                if tok < 0:
                    raise ValueError(
                        f"Negative token {tok} at depth {depth} is not allowed."
                    )
            else:
                if isinstance(tok, bool) or not isinstance(tok, int):
                    raise ValueError(
                        f"Non-integer token {tok!r} (type {type(tok).__name__}) at depth {depth}."
                    )
                if tok < 0:
                    raise ValueError(
                        f"Negative token {tok} at depth {depth} is not allowed."
                    )

        sorted_tokens = sorted(children)
        next_depth = depth + 1
        # Fast path when next_depth is the leaf level: avoid pushing/popping all leaves.
        if (
            expected_levels is not None
            and next_depth == expected_levels
            and next_depth <= max_levels
        ):
            all_clean_leaves = True
            for tok in sorted_tokens:
                child = children[tok]
                if child.children or not child.is_terminal:
                    all_clean_leaves = False
                    break
            if all_clean_leaves:
                for tok in sorted_tokens:
                    tok_str = token_str_cache[tok] if tok < cache_limit else str(tok)
                    target_dict[tok_str] = {}
                n_leaves = len(sorted_tokens)
                node_count += n_leaves
                leaf_count += n_leaves
                continue

        children_to_push: list[tuple[TrieNode, dict[str, Any], int]] = []
        for tok in sorted_tokens:
            child_dict: dict[str, Any] = {}
            tok_str = token_str_cache[tok] if tok < cache_limit else str(tok)
            target_dict[tok_str] = child_dict
            node_count += 1
            children_to_push.append((children[tok], child_dict, next_depth))

        for entry in reversed(children_to_push):
            stack.append(entry)

    if expected_levels is None or expected_levels < 1:
        raise ValueError("Cannot export an empty PrefixTrie.")
    if leaf_count != trie.size:
        raise ValueError(
            f"PrefixTrie internal size mismatch: leaf count {leaf_count} != trie.size {trie.size}."
        )

    return {
        "format": TRIE_FORMAT,
        "version": TRIE_FORMAT_VERSION,
        "levels": expected_levels,
        "n_items": resolved_n_items,
        "n_unique_codes": leaf_count,
        "n_nodes": node_count,
        "root": root_dict,
    }


def _serialize_trie_with_meta(
    trie: PrefixTrie,
    *,
    n_items: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate and directly emit deterministic indented JSON identical to json.dumps(..., indent=2)."""
    resolved_n_items = _validate_trie_export_header(trie, n_items=n_items)

    # Delegate any potentially malformed trie to trie_to_dict for exact error messages.
    if (
        type(trie) is not PrefixTrie
        or trie._needs_full_validation
        or trie._uniform_levels is None
        or trie._uniform_levels < 1
        or trie._uniform_levels > MAX_TRIE_LEVELS
    ):
        payload = trie_to_dict(trie, n_items=resolved_n_items)
        return json.dumps(payload, indent=2, allow_nan=False) + "\n", payload

    expected_levels = trie._uniform_levels
    token_str_cache = _TOKEN_STR_CACHE
    cache_limit = _TOKEN_CACHE_LIMIT
    indent_cache = _INDENT_CACHE
    leaf_parent_depth = expected_levels - 1

    parts: list[str] = []
    append = parts.append
    stack: list[Any] = [(trie.root, 0)]
    pop = stack.pop
    push = stack.append
    leaf_count = 0
    node_count = 1
    anomaly = False

    while stack:
        item = pop()
        if type(item) is str:
            append(item)
            continue

        node, depth = item
        children = node.children
        if node.is_terminal or not children:
            anomaly = True
            break

        for tok in children:
            if type(tok) is not int or tok < 0:
                anomaly = True
                break
        if anomaly:
            break

        sorted_tokens = sorted(children)
        indent = indent_cache[depth + 2]
        n_toks = len(sorted_tokens)
        last_idx = n_toks - 1

        if depth == leaf_parent_depth:
            for i, tok in enumerate(sorted_tokens):
                child = children[tok]
                if child.children or not child.is_terminal:
                    anomaly = True
                    break
                tok_str = token_str_cache[tok] if tok < cache_limit else str(tok)
                if i < last_idx:
                    append(f'{indent}"{tok_str}": {{}},\n')
                else:
                    append(f'{indent}"{tok_str}": {{}}\n')
            if anomaly:
                break
            leaf_count += n_toks
            node_count += n_toks
            continue

        next_depth = depth + 1
        node_count += n_toks
        for i in range(last_idx, -1, -1):
            tok = sorted_tokens[i]
            child = children[tok]
            if child.is_terminal or not child.children:
                anomaly = True
                break
            tok_str = token_str_cache[tok] if tok < cache_limit else str(tok)
            push(f"{indent}}},\n" if i < last_idx else f"{indent}}}\n")
            push((child, next_depth))
            push(f'{indent}"{tok_str}": {{\n')
        if anomaly:
            break

    if anomaly or leaf_count != trie.size:
        payload = trie_to_dict(trie, n_items=resolved_n_items)
        return json.dumps(payload, indent=2, allow_nan=False) + "\n", payload

    header = (
        "{\n"
        f'  "format": "{TRIE_FORMAT}",\n'
        f'  "version": {TRIE_FORMAT_VERSION},\n'
        f'  "levels": {expected_levels},\n'
        f'  "n_items": {resolved_n_items},\n'
        f'  "n_unique_codes": {leaf_count},\n'
        f'  "n_nodes": {node_count},\n'
        '  "root": {\n'
    )
    serialized = header + "".join(parts) + "  }\n}\n"
    meta = {
        "format": TRIE_FORMAT,
        "version": TRIE_FORMAT_VERSION,
        "levels": expected_levels,
        "n_items": resolved_n_items,
        "n_unique_codes": leaf_count,
        "n_nodes": node_count,
    }
    return serialized, meta


def serialize_trie(
    trie: PrefixTrie,
    *,
    n_items: int | None = None,
) -> str:
    """Serialize a PrefixTrie to a deterministic, formatted JSON string.

    Uses tracked-invariant fast paths for tries constructed or mutated only via
    ``PrefixTrie.__init__``, ``insert()``, ``trie_from_dict()``, or
    ``load_trie()`` (falling back to full validation in ``trie_to_dict`` on any
    anomaly). Direct manual mutation of ``trie.root`` or ``TrieNode`` internals
    is unsupported.
    """
    serialized, _ = _serialize_trie_with_meta(trie, n_items=n_items)
    return serialized


def trie_from_dict(data: Mapping[str, Any]) -> PrefixTrie:
    """Strictly validate a portable trie artifact mapping and reconstruct a PrefixTrie."""
    if not isinstance(data, Mapping):
        raise ValueError(
            f"Trie artifact root must be a JSON object, got {type(data).__name__}."
        )

    keys = set(data.keys())
    missing = sorted(_EXPECTED_ARTIFACT_KEYS - keys)
    if missing:
        raise ValueError(f"Trie artifact missing required fields: {', '.join(missing)}.")
    extra = sorted(keys - _EXPECTED_ARTIFACT_KEYS)
    if extra:
        raise ValueError(f"Trie artifact contains unknown fields: {', '.join(extra)}.")

    fmt = data["format"]
    if not isinstance(fmt, str) or fmt != TRIE_FORMAT:
        raise ValueError(
            f"Unsupported trie artifact format {fmt!r} (expected {TRIE_FORMAT!r})."
        )

    version = _require_strict_int(data["version"], field_name="version")
    if version != TRIE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported trie artifact version {version} (expected {TRIE_FORMAT_VERSION})."
        )

    levels = _require_strict_int(data["levels"], field_name="levels")
    if levels < 1 or levels > MAX_TRIE_LEVELS:
        raise ValueError(
            f"Field 'levels' must be in [1, {MAX_TRIE_LEVELS}], got {levels}."
        )

    n_unique_codes = _require_strict_int(
        data["n_unique_codes"], field_name="n_unique_codes"
    )
    if n_unique_codes < 1:
        raise ValueError(
            f"Field 'n_unique_codes' must be >= 1 (empty trie is invalid), got {n_unique_codes}."
        )
    if n_unique_codes > MAX_SID_ITEMS:
        raise ValueError(
            f"Field 'n_unique_codes' ({n_unique_codes}) exceeds MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )

    n_items = _require_strict_int(data["n_items"], field_name="n_items")
    if n_items < n_unique_codes:
        raise ValueError(
            f"Field 'n_items' ({n_items}) cannot be less than 'n_unique_codes' ({n_unique_codes})."
        )
    if n_items > MAX_SID_ITEMS:
        raise ValueError(
            f"Field 'n_items' ({n_items}) exceeds MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )

    max_possible_nodes = 1 + n_unique_codes * levels
    n_nodes = _require_strict_int(data["n_nodes"], field_name="n_nodes")
    if n_nodes < 1 + levels or n_nodes > max_possible_nodes:
        raise ValueError(
            f"Field 'n_nodes' ({n_nodes}) is out of valid bounds "
            f"[{1 + levels}, {max_possible_nodes}] for levels={levels}, "
            f"n_unique_codes={n_unique_codes}."
        )

    raw_root = data["root"]
    if not isinstance(raw_root, dict):
        raise ValueError(
            f"Field 'root' must be a JSON object, got {type(raw_root).__name__}."
        )
    if not raw_root:
        raise ValueError("Trie artifact 'root' is empty.")

    trie = PrefixTrie()
    internal_order: list[TrieNode] = [trie.root]
    stack: list[tuple[dict[Any, Any], TrieNode, int]] = [(raw_root, trie.root, 0)]
    node_count = 1
    leaf_count = 0
    max_allowed_nodes = 1 + MAX_SID_ITEMS * levels
    leaf_parent_depth = levels - 1
    token_cache_get = _STR_TO_TOKEN_CACHE.get
    node_cls = TrieNode

    while stack:
        raw_node, trie_node, depth = stack.pop()
        if not raw_node:
            raise ValueError(
                f"Inconsistent trie depth: empty node at depth {depth}, expected {levels}."
            )

        children = trie_node.children
        if depth == leaf_parent_depth:
            for raw_key, raw_child in raw_node.items():
                token = token_cache_get(raw_key)
                if token is None:
                    token = _parse_canonical_token_key(raw_key, context=f"depth {depth}")
                if token in children:
                    raise ValueError(
                        f"Duplicate token {token} at depth {depth} in trie artifact."
                    )
                if type(raw_child) is not dict and not isinstance(raw_child, dict):
                    raise ValueError(
                        f"Trie child for token {token} at depth {depth} must be a JSON object, "
                        f"got {type(raw_child).__name__}."
                    )
                if raw_child:
                    raise ValueError(
                        f"Inconsistent trie depth: node at leaf depth {levels} has "
                        f"{len(raw_child)} unexpected children."
                    )
                children[token] = node_cls({}, True, 1)
                node_count += 1
                if node_count > max_allowed_nodes:
                    raise ValueError(
                        f"Trie node count exceeds safety cap ({max_allowed_nodes})."
                    )
                leaf_count += 1
                if leaf_count > MAX_SID_ITEMS:
                    raise ValueError(
                        f"Trie unique code count exceeds MAX_SID_ITEMS={MAX_SID_ITEMS}."
                    )
            continue

        next_depth = depth + 1
        for raw_key, raw_child in raw_node.items():
            token = token_cache_get(raw_key)
            if token is None:
                token = _parse_canonical_token_key(raw_key, context=f"depth {depth}")
            if token in children:
                raise ValueError(
                    f"Duplicate token {token} at depth {depth} in trie artifact."
                )
            if type(raw_child) is not dict and not isinstance(raw_child, dict):
                raise ValueError(
                    f"Trie child for token {token} at depth {depth} must be a JSON object, "
                    f"got {type(raw_child).__name__}."
                )
            child_node = node_cls()
            children[token] = child_node
            internal_order.append(child_node)
            node_count += 1
            if node_count > max_allowed_nodes:
                raise ValueError(
                    f"Trie node count exceeds safety cap ({max_allowed_nodes})."
                )
            stack.append((raw_child, child_node, next_depth))

    for node in reversed(internal_order):
        node.count = sum(child.count for child in node.children.values())

    if leaf_count != n_unique_codes:
        raise ValueError(
            f"Trie 'n_unique_codes' mismatch: header declares {n_unique_codes}, "
            f"but trie contains {leaf_count} unique codes."
        )
    if node_count != n_nodes:
        raise ValueError(
            f"Trie 'n_nodes' mismatch: header declares {n_nodes}, "
            f"but trie contains {node_count} nodes."
        )

    trie._size = leaf_count
    trie._uniform_levels = levels
    trie._needs_full_validation = False
    return trie


def load_trie(path: str | Path) -> PrefixTrie:
    """Load and strictly validate a portable prefix-trie JSON artifact into a PrefixTrie."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Trie file not found: {file_path}")
    if file_path.is_dir():
        raise ValueError(f"Trie path is a directory: '{file_path}'.")

    raw_text = file_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Trie JSON file '{file_path.name}' is empty.")

    try:
        payload = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in '{file_path.name}' (line {exc.lineno}, col {exc.colno}): {exc.msg}."
        ) from exc

    return trie_from_dict(payload)


def validate_trie_output_path(
    output_path: str | Path,
    *,
    input_path: str | Path | None = None,
    force: bool = False,
    flag: str = "--out",
) -> Path:
    """Validate trie JSON output extension and overwrite rules before heavy work."""
    out_p = Path(output_path)
    suffix = out_p.suffix.lower()
    if suffix != ".json":
        ext_desc = f"'{suffix}'" if suffix else "no extension"
        raise ValueError(
            f"{flag} writes a portable trie JSON artifact and requires a .json extension "
            f"(got {ext_desc} for '{out_p.name}')."
        )

    if input_path is not None:
        in_p = Path(input_path)
        same_target = False
        try:
            if in_p.exists() and out_p.exists() and os.path.samefile(in_p, out_p):
                same_target = True
        except OSError:
            pass
        if same_target or in_p.resolve() == out_p.resolve():
            raise ValueError(
                f"Refusing to overwrite input file '{in_p}' with {flag} '{out_p}'."
            )

    if out_p.exists():
        if out_p.is_dir():
            raise ValueError(f"Output path is a directory: '{out_p}'.")
        if not force:
            raise ValueError(
                f"Output file already exists: '{out_p}'. Pass --force to overwrite."
            )

    return out_p


def export_trie_json(
    trie: PrefixTrie,
    output_path: str | Path,
    *,
    n_items: int | None = None,
    force: bool = False,
) -> Path:
    """Validate path, serialize PrefixTrie deterministically, and write JSON artifact."""
    out_p = validate_trie_output_path(output_path, force=force)
    serialized = serialize_trie(trie, n_items=n_items)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(serialized, encoding="utf-8")
    return out_p


def export_trie_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    force: bool = False,
) -> TrieExportReport:
    """Validate output path, load SIDs, build PrefixTrie, and write portable JSON artifact."""
    t0 = time.perf_counter()
    out_p = validate_trie_output_path(
        output_path,
        input_path=input_path,
        force=force,
    )
    catalog = load_sids(input_path)
    trie = PrefixTrie(catalog.codes)
    serialized, payload = _serialize_trie_with_meta(trie, n_items=catalog.n_items)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(serialized, encoding="utf-8")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TrieExportReport(
        format=payload["format"],
        version=payload["version"],
        source=catalog.source,
        output_path=str(out_p),
        n_items=payload["n_items"],
        n_unique_codes=payload["n_unique_codes"],
        collisions_collapsed=payload["n_items"] - payload["n_unique_codes"],
        levels=payload["levels"],
        n_nodes=payload["n_nodes"],
        honesty_caveat=TRIE_HONESTY_CAVEAT,
        runtime_ms=elapsed_ms,
    )
