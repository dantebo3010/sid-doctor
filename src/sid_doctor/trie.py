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
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON object key {key!r} in trie artifact.")
        obj[key] = value
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(
        f"Non-finite JSON constant {token!r} is not allowed in trie artifact."
    )


def trie_to_dict(
    trie: PrefixTrie,
    *,
    n_items: int | None = None,
) -> dict[str, Any]:
    """Serialize a non-empty fixed-length PrefixTrie to a versioned, deterministic dict."""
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
        resolved_n_items = trie.size
    else:
        resolved_n_items = _require_strict_int(n_items, field_name="n_items")
        if resolved_n_items < trie.size:
            raise ValueError(
                f"n_items ({resolved_n_items}) cannot be less than unique codes ({trie.size})."
            )
        if resolved_n_items > MAX_SID_ITEMS:
            raise ValueError(
                f"n_items ({resolved_n_items}) exceeds MAX_SID_ITEMS={MAX_SID_ITEMS}."
            )

    root_dict: dict[str, Any] = {}
    stack: list[tuple[TrieNode, dict[str, Any], int]] = [(trie.root, root_dict, 0)]
    expected_levels: int | None = None
    leaf_count = 0
    node_count = 1

    while stack:
        node, target_dict, depth = stack.pop()
        if depth > MAX_TRIE_LEVELS:
            raise ValueError(
                f"PrefixTrie depth {depth} exceeds MAX_TRIE_LEVELS={MAX_TRIE_LEVELS}."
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
                    f"PrefixTrie has inconsistent code lengths: found {depth} and {expected_levels}."
                )
            leaf_count += 1
            continue

        if node.is_terminal:
            raise ValueError(
                f"PrefixTrie has inconsistent code lengths: terminal node at depth {depth} also has children."
            )

        raw_tokens = list(node.children.keys())
        for tok in raw_tokens:
            if isinstance(tok, bool) or not isinstance(tok, int):
                raise ValueError(
                    f"Non-integer token {tok!r} (type {type(tok).__name__}) at depth {depth}."
                )
            if tok < 0:
                raise ValueError(
                    f"Negative token {tok} at depth {depth} is not allowed."
                )

        sorted_tokens = sorted(raw_tokens)
        children_to_push: list[tuple[TrieNode, dict[str, Any], int]] = []
        for tok in sorted_tokens:
            child_dict: dict[str, Any] = {}
            target_dict[str(tok)] = child_dict
            node_count += 1
            children_to_push.append((node.children[tok], child_dict, depth + 1))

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


def serialize_trie(
    trie: PrefixTrie,
    *,
    n_items: int | None = None,
) -> str:
    """Serialize a PrefixTrie to a deterministic, formatted JSON string."""
    payload = trie_to_dict(trie, n_items=n_items)
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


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
    order: list[TrieNode] = [trie.root]
    stack: list[tuple[dict[Any, Any], TrieNode, int]] = [(raw_root, trie.root, 0)]
    node_count = 1
    leaf_count = 0
    max_allowed_nodes = 1 + MAX_SID_ITEMS * levels

    while stack:
        raw_node, trie_node, depth = stack.pop()
        if depth == levels:
            if raw_node:
                raise ValueError(
                    f"Inconsistent trie depth: node at leaf depth {depth} has "
                    f"{len(raw_node)} unexpected children."
                )
            trie_node.is_terminal = True
            trie_node.count = 1
            leaf_count += 1
            if leaf_count > MAX_SID_ITEMS:
                raise ValueError(
                    f"Trie unique code count exceeds MAX_SID_ITEMS={MAX_SID_ITEMS}."
                )
            continue

        if not raw_node:
            raise ValueError(
                f"Inconsistent trie depth: empty node at depth {depth}, expected {levels}."
            )

        for raw_key, raw_child in raw_node.items():
            token = _parse_canonical_token_key(raw_key, context=f"depth {depth}")
            if token in trie_node.children:
                raise ValueError(
                    f"Duplicate token {token} at depth {depth} in trie artifact."
                )
            if not isinstance(raw_child, dict):
                raise ValueError(
                    f"Trie child for token {token} at depth {depth} must be a JSON object, "
                    f"got {type(raw_child).__name__}."
                )
            child_node = TrieNode()
            trie_node.children[token] = child_node
            order.append(child_node)
            node_count += 1
            if node_count > max_allowed_nodes:
                raise ValueError(
                    f"Trie node count exceeds safety cap ({max_allowed_nodes})."
                )
            stack.append((raw_child, child_node, depth + 1))

    for node in reversed(order):
        if not node.is_terminal:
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
    payload = trie_to_dict(trie, n_items=catalog.n_items)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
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
