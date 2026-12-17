"""Parsing and validation for pre-computed semantic ID (SID) files.

Supported formats (dispatched by file extension):
- .json:
    * List of objects with id key (`id` or `item_id`) and code key
      (`sid`, `semantic_id`, `code`, or `codes`).
    * Object map `{item_id: code}`.
    * List of codes (item IDs are assigned as string indices "0", "1", ...).
- .jsonl / .ndjson:
    * One JSON object per non-blank line with id key and code key as above.
- .csv / .tsv:
    * Comma-delimited (`.csv`) or tab-delimited (`.tsv`); header row required.
    * Either an id column (`id` or `item_id`) plus a single code column
      (`sid`, `semantic_id`, `code`, or `codes`), or an id column plus one
      integer column per level (any other column names, in file order).
- .json.gz / .jsonl.gz / .ndjson.gz / .csv.gz / .tsv.gz:
    * Gzip-compressed UTF-8 text forms of `.json`, `.jsonl`, `.ndjson`, `.csv`,
      and `.tsv`, decompressed in memory via stdlib `gzip` with bounded chunked
      reads capped at `MAX_GZIP_DECOMPRESSED_BYTES` (256 MiB) and parsed with
      the exact same validators, explicit-ID/sidecar rules, and `MAX_SID_ITEMS`
      cap as their uncompressed counterparts. Other `.gz` double extensions
      (such as `.npy.gz` or `.txt.gz`) are rejected.
- .npy:
    * 2-D C-contiguous integer NumPy array of shape `(n_items, levels)`
      (signed/unsigned 8/16/32/64-bit, little- or big-endian), parsed using
      only the Python standard library (no pickle/eval/exec).
    * Tokens must be non-negative. Item IDs are assigned positionally as
      string indices "0", "1", ... unless paired with an external item-ID
      sidecar (`ids_path` / `--ids`, UTF-8 plain text one-per-line or JSON
      list of strings, in the same row order as the code rows).
- .npz:
    * Uncompressed (`STORED`) or `DEFLATED` NumPy ZIP archive read strictly in
      memory via stdlib `zipfile` (never extracted to disk; flat `.npy` members
      only; rejects unsafe paths, duplicates, non-`.npy` members, encryption,
      unsupported compression, member-count/size caps, and object/pickle dtypes).
    * Primary member name: `codes.npy` (or accepted if the archive contains
      exactly one `.npy` member other than `ids.npy`).
    * Optional `ids.npy` member: 1-D fixed-width Unicode (`U`) or UTF-8 bytes
      (`S`) array of unique non-empty item IDs matching the code row count;
      sets `has_explicit_ids=True` (combining with `ids_path` / `--ids` is
      rejected). When `ids.npy` is absent, positional IDs `"0"`, `"1"`, ... are
      assigned and `ids_path` / `--ids` is accepted.
"""

from __future__ import annotations

import csv
import io
import json
import struct
from dataclasses import dataclass
from json.encoder import encode_basestring_ascii as _encode_json_str
from pathlib import Path
from typing import Any, Sequence, TextIO

from .data import (
    MAX_GZIP_DECOMPRESSED_BYTES,
    _NpyArray2D,
    _read_gzip_bytes_bounded as _data_read_gzip_bytes_bounded,
    _read_gzip_text_bounded as _data_read_gzip_text_bounded,
    _read_npy_1d_strings_stream,
    _read_npy_2d,
    _read_npy_2d_stream,
    _read_npz_members,
    load_item_ids,
)

MAX_SID_ITEMS = 2_000_000

ID_KEYS = ("id", "item_id")
CODE_KEYS = ("sid", "semantic_id", "code", "codes")
JSONL_EXTENSIONS = (".jsonl", ".ndjson")
GZIP_TEXT_EXTENSIONS = (".json.gz", ".jsonl.gz", ".ndjson.gz", ".csv.gz", ".tsv.gz")
SUPPORTED_EXTENSIONS = (
    ".json",
    ".jsonl",
    ".ndjson",
    ".csv",
    ".tsv",
    ".json.gz",
    ".jsonl.gz",
    ".ndjson.gz",
    ".csv.gz",
    ".tsv.gz",
    ".npy",
    ".npz",
)
_NON_WS_DELIMITERS = (":", "/", "_")


@dataclass(frozen=True)
class SidCatalog:
    """A validated collection of pre-computed semantic IDs."""

    item_ids: list[str]
    codes: list[tuple[int, ...]]
    source: str
    has_explicit_ids: bool = False

    @property
    def n_items(self) -> int:
        return len(self.codes)

    @property
    def levels(self) -> int:
        return len(self.codes[0]) if self.codes else 0


def _parse_non_negative_int(value: Any, *, context: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Boolean token {value!r} is not a valid integer ({context}).")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(
                f"Negative token {value} is not allowed ({context})."
            )
        return value
    if isinstance(value, str):
        token = value.strip()
        if not token:
            raise ValueError(f"Empty token in semantic ID ({context}).")
        if token.startswith("-"):
            rest = token[1:]
            if rest.isascii() and rest.isdigit():
                raise ValueError(
                    f"Negative token {token!r} is not allowed ({context})."
                )
            raise ValueError(
                f"Non-integer token {token!r} in semantic ID ({context})."
            )
        if not (token.isascii() and token.isdigit()):
            raise ValueError(
                f"Non-integer token {token!r} in semantic ID ({context})."
            )
        return int(token)
    raise ValueError(
        f"Non-integer token {value!r} (type {type(value).__name__}) in semantic ID ({context})."
    )


def _split_code_string(raw: str, *, context: str) -> list[str]:
    text = raw.strip()
    if not text:
        raise ValueError(f"Empty semantic ID string ({context}).")

    present_non_ws = [d for d in _NON_WS_DELIMITERS if d in text]
    if len(present_non_ws) > 1:
        raise ValueError(
            f"Mixed delimiters {present_non_ws} in semantic ID {raw!r} ({context})."
        )
    if len(present_non_ws) == 1:
        delim = present_non_ws[0]
        parts = [p.strip() for p in text.split(delim)]
        if any(p == "" for p in parts):
            raise ValueError(
                f"Empty token in delimiter-separated semantic ID {raw!r} ({context})."
            )
        return parts

    if any(ch.isspace() for ch in text):
        return text.split()

    if "-" in text:
        if text.startswith("-"):
            raise ValueError(
                f"Negative or leading-hyphen token in semantic ID {raw!r} ({context})."
            )
        parts = text.split("-")
        if any(p == "" for p in parts):
            raise ValueError(
                f"Empty or negative token in hyphen-separated semantic ID {raw!r} ({context})."
            )
        return parts

    return [text]


def parse_code(raw: Any, *, context: str) -> tuple[int, ...]:
    """Parse a semantic ID from a list of ints/digit-strings or a delimited string."""
    if isinstance(raw, list):
        if not raw:
            raise ValueError(f"Semantic ID must have at least 1 level ({context}).")
        return tuple(
            _parse_non_negative_int(tok, context=f"{context}, level {idx}")
            for idx, tok in enumerate(raw)
        )
    if isinstance(raw, str):
        parts = _split_code_string(raw, context=context)
        return tuple(
            _parse_non_negative_int(tok, context=f"{context}, level {idx}")
            for idx, tok in enumerate(parts)
        )
    raise ValueError(
        f"Semantic ID must be a list of integers or a delimited string, "
        f"got {type(raw).__name__} ({context})."
    )


def _extract_item_id(raw_id: Any, *, context: str) -> str:
    if raw_id is None or isinstance(raw_id, bool):
        raise ValueError(f"Invalid item ID {raw_id!r} ({context}).")
    item_id = str(raw_id)
    if not item_id.strip():
        raise ValueError(f"Empty item ID ({context}).")
    return item_id


def _extract_object_record(obj: Any, *, context: str) -> tuple[str, tuple[int, ...]]:
    if not isinstance(obj, dict):
        raise ValueError(
            f"Expected JSON object with item ID and semantic ID, got {type(obj).__name__} ({context})."
        )
    id_key = next((k for k in ID_KEYS if k in obj), None)
    if id_key is None:
        raise ValueError(
            f"Missing item ID key (expected one of {ID_KEYS}) ({context})."
        )
    code_key = next((k for k in CODE_KEYS if k in obj), None)
    if code_key is None:
        raise ValueError(
            f"Missing semantic ID key (expected one of {CODE_KEYS}) ({context})."
        )
    item_id = _extract_item_id(obj[id_key], context=context)
    code = parse_code(obj[code_key], context=f"{context}, item {item_id!r}")
    return item_id, code


def _validate_catalog(
    item_ids: list[str],
    codes: list[tuple[int, ...]],
    contexts: list[str],
    *,
    source: str,
    has_explicit_ids: bool = False,
) -> SidCatalog:
    if not codes:
        raise ValueError(f"SID file '{source}' contains no items.")
    if len(codes) > MAX_SID_ITEMS:
        raise ValueError(
            f"SID file '{source}' has {len(codes)} items, exceeding safety cap MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )

    expected_levels = len(codes[0])
    if expected_levels < 1:
        raise ValueError(f"Semantic IDs must have at least 1 level ({contexts[0]}).")

    seen: dict[str, str] = {}
    for item_id, code, ctx in zip(item_ids, codes, contexts):
        if item_id in seen:
            raise ValueError(
                f"Duplicate item ID {item_id!r} at {ctx} (first seen at {seen[item_id]})."
            )
        seen[item_id] = ctx

        if len(code) != expected_levels:
            raise ValueError(
                f"Ragged semantic ID for item {item_id!r} at {ctx}: "
                f"got {len(code)} levels, expected {expected_levels}."
            )

    return SidCatalog(
        item_ids=item_ids,
        codes=codes,
        source=source,
        has_explicit_ids=has_explicit_ids,
    )


def _read_gzip_bytes_bounded(
    path: Path,
    *,
    max_bytes: int | None = None,
    file_label: str = "SID file",
) -> bytes:
    """Stream-decompress a gzip file into memory with a strict upper bound on bytes."""
    cap = MAX_GZIP_DECOMPRESSED_BYTES if max_bytes is None else max_bytes
    return _data_read_gzip_bytes_bounded(
        path,
        max_bytes=cap,
        file_label=file_label,
    )


def _read_gzip_text_bounded(
    path: Path,
    *,
    max_bytes: int | None = None,
    file_label: str = "SID file",
) -> str:
    """Decompress a gzipped UTF-8 text file with bounded reads."""
    cap = MAX_GZIP_DECOMPRESSED_BYTES if max_bytes is None else max_bytes
    return _data_read_gzip_text_bounded(
        path,
        max_bytes=cap,
        file_label=file_label,
    )


def _parse_json_text(raw_text: str, *, filename: str, source: str) -> SidCatalog:
    if not raw_text.strip():
        raise ValueError(f"JSON file '{filename}' is empty.")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in '{filename}' (line {exc.lineno}, col {exc.colno}): {exc.msg}."
        ) from exc

    item_ids: list[str] = []
    codes: list[tuple[int, ...]] = []
    contexts: list[str] = []
    has_explicit_ids = False

    if isinstance(payload, dict):
        if not payload:
            raise ValueError(f"JSON file '{filename}' contains an empty object.")
        has_explicit_ids = True
        for idx, (raw_key, raw_code) in enumerate(payload.items()):
            ctx = f"entry {idx}"
            item_id = _extract_item_id(raw_key, context=ctx)
            code = parse_code(raw_code, context=f"{ctx}, item {item_id!r}")
            item_ids.append(item_id)
            codes.append(code)
            contexts.append(ctx)
    elif isinstance(payload, list):
        if not payload:
            raise ValueError(f"JSON file '{filename}' contains an empty list.")
        first = payload[0]
        if isinstance(first, dict):
            has_explicit_ids = True
            for idx, row in enumerate(payload):
                ctx = f"record {idx}"
                item_id, code = _extract_object_record(row, context=ctx)
                item_ids.append(item_id)
                codes.append(code)
                contexts.append(ctx)
        elif isinstance(first, (list, str)):
            has_explicit_ids = False
            for idx, row in enumerate(payload):
                ctx = f"index {idx}"
                if isinstance(row, dict):
                    raise ValueError(
                        f"Mixed object and code entries in JSON list ({ctx})."
                    )
                item_id = str(idx)
                code = parse_code(row, context=ctx)
                item_ids.append(item_id)
                codes.append(code)
                contexts.append(ctx)
        else:
            raise ValueError(
                f"Unsupported JSON list entry type {type(first).__name__} in '{filename}'."
            )
    else:
        raise ValueError(
            f"JSON root in '{filename}' must be a list or object, got {type(payload).__name__}."
        )

    return _validate_catalog(
        item_ids,
        codes,
        contexts,
        source=source,
        has_explicit_ids=has_explicit_ids,
    )


def _load_json(path: Path) -> SidCatalog:
    raw_text = path.read_text(encoding="utf-8")
    return _parse_json_text(raw_text, filename=path.name, source=f"json:{path.name}")


def _load_json_gz(path: Path) -> SidCatalog:
    raw_text = _read_gzip_text_bounded(path)
    return _parse_json_text(raw_text, filename=path.name, source=f"json.gz:{path.name}")


def _parse_jsonl_stream(stream: TextIO, *, filename: str, source: str) -> SidCatalog:
    raw_decode = json.JSONDecoder().raw_decode
    loads = json.loads
    item_ids: list[str] = []
    codes: list[tuple[int, ...]] = []
    row_lines: list[int] = []
    append_id = item_ids.append
    append_code = codes.append
    append_line = row_lines.append
    _int = int
    _str = str
    _list = list
    _dict = dict
    _tuple = tuple
    expected_levels = -1
    has_ragged = False

    for line_no, raw_line in enumerate(stream, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj, end = raw_decode(stripped, 0)
        except json.JSONDecodeError:
            try:
                obj = loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in '{filename}' at line {line_no}: {exc.msg}."
                ) from exc
        else:
            if end != len(stripped):
                try:
                    obj = loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in '{filename}' at line {line_no}: {exc.msg}."
                    ) from exc

        if type(obj) is _dict:
            if "id" in obj:
                raw_id = obj["id"]
            elif "item_id" in obj:
                raw_id = obj["item_id"]
            else:
                raise ValueError(
                    f"Missing item ID key (expected one of {ID_KEYS}) (line {line_no})."
                )

            if "sid" in obj:
                raw_code = obj["sid"]
            elif "semantic_id" in obj:
                raw_code = obj["semantic_id"]
            elif "code" in obj:
                raw_code = obj["code"]
            elif "codes" in obj:
                raw_code = obj["codes"]
            else:
                raise ValueError(
                    f"Missing semantic ID key (expected one of {CODE_KEYS}) (line {line_no})."
                )

            if type(raw_id) is _str and raw_id and not raw_id.isspace():
                item_id = raw_id
            else:
                item_id = _extract_item_id(raw_id, context=f"line {line_no}")

            if type(raw_code) is _list and raw_code:
                for tok in raw_code:
                    if type(tok) is not _int or tok < 0:
                        code = parse_code(
                            raw_code, context=f"line {line_no}, item {item_id!r}"
                        )
                        break
                else:
                    code = _tuple(raw_code)
            else:
                code = parse_code(
                    raw_code, context=f"line {line_no}, item {item_id!r}"
                )
        else:
            item_id, code = _extract_object_record(obj, context=f"line {line_no}")

        code_len = len(code)
        if expected_levels == -1:
            expected_levels = code_len
        elif code_len != expected_levels:
            has_ragged = True

        append_id(item_id)
        append_code(code)
        append_line(line_no)

    if not codes:
        raise ValueError(f"JSONL file '{filename}' is empty.")
    if len(codes) > MAX_SID_ITEMS:
        raise ValueError(
            f"SID file '{source}' has {len(codes)} items, exceeding safety cap MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )
    if has_ragged or len(set(item_ids)) != len(item_ids):
        seen: dict[str, int] = {}
        for item_id, code, line_no in zip(item_ids, codes, row_lines):
            if item_id in seen:
                raise ValueError(
                    f"Duplicate item ID {item_id!r} at line {line_no} (first seen at line {seen[item_id]})."
                )
            seen[item_id] = line_no
            if len(code) != expected_levels:
                raise ValueError(
                    f"Ragged semantic ID for item {item_id!r} at line {line_no}: "
                    f"got {len(code)} levels, expected {expected_levels}."
                )

    return SidCatalog(
        item_ids=item_ids,
        codes=codes,
        source=source,
        has_explicit_ids=True,
    )


def _load_jsonl(path: Path) -> SidCatalog:
    with path.open("r", encoding="utf-8") as f:
        return _parse_jsonl_stream(f, filename=path.name, source=f"jsonl:{path.name}")


def _load_jsonl_gz(path: Path) -> SidCatalog:
    raw_text = _read_gzip_text_bounded(path)
    return _parse_jsonl_stream(
        io.StringIO(raw_text),
        filename=path.name,
        source=f"jsonl.gz:{path.name}",
    )


def _parse_delimited_stream(
    stream: TextIO,
    *,
    filename: str,
    source: str,
    delimiter: str,
    label: str,
) -> SidCatalog:
    reader = csv.reader(stream, delimiter=delimiter)
    row_iter = enumerate(reader, start=1)

    header_line = 0
    raw_header: list[str] | None = None
    for line_no, row in row_iter:
        if any(cell.strip() for cell in row):
            header_line = line_no
            raw_header = row
            break

    if raw_header is None:
        raise ValueError(f"{label} file '{filename}' is empty.")

    header = [c.strip() for c in raw_header]
    header_lower = [c.lower() for c in header]

    id_col_indices = [idx for idx, name in enumerate(header_lower) if name in ID_KEYS]
    if not id_col_indices:
        raise ValueError(
            f"{label} file '{filename}' (line {header_line}) requires a header row with an "
            f"'id' or 'item_id' column; got columns {header!r}."
        )
    if len(id_col_indices) > 1:
        raise ValueError(
            f"{label} file '{filename}' (line {header_line}) has multiple ID columns: "
            f"{[header[i] for i in id_col_indices]!r}."
        )
    id_col = id_col_indices[0]

    other_cols = tuple(idx for idx in range(len(header)) if idx != id_col)
    if not other_cols:
        raise ValueError(
            f"{label} file '{filename}' (line {header_line}) has an ID column but no semantic ID columns."
        )

    single_code_mode = (
        len(other_cols) == 1 and header_lower[other_cols[0]] in CODE_KEYS
    )

    item_ids: list[str] = []
    codes: list[tuple[int, ...]] = []
    row_lines: list[int] = []
    expected_ncols = len(header)
    append_id = item_ids.append
    append_code = codes.append
    append_line = row_lines.append

    if single_code_mode:
        code_col = other_cols[0]
        for line_no, raw_row in row_iter:
            if len(raw_row) != expected_ncols:
                if not any(cell.strip() for cell in raw_row):
                    continue
                raise ValueError(
                    f"Ragged {label} row in '{filename}' at row {line_no}: "
                    f"got {len(raw_row)} columns, expected {expected_ncols}."
                )
            item_id = raw_row[id_col].strip()
            if not item_id:
                if not any(cell.strip() for cell in raw_row):
                    continue
                raise ValueError(f"Empty item ID (row {line_no}).")

            code = parse_code(
                raw_row[code_col].strip(),
                context=f"row {line_no}, item {item_id!r}",
            )
            append_id(item_id)
            append_code(code)
            append_line(line_no)
    else:
        # Bounded cache of already-validated ASCII digit strings (common for small codebooks).
        token_cache: dict[str, int] = {}
        cache_get = token_cache.get
        to_int = int
        for line_no, raw_row in row_iter:
            if len(raw_row) != expected_ncols:
                if not any(cell.strip() for cell in raw_row):
                    continue
                raise ValueError(
                    f"Ragged {label} row in '{filename}' at row {line_no}: "
                    f"got {len(raw_row)} columns, expected {expected_ncols}."
                )
            item_id = raw_row[id_col].strip()
            if not item_id:
                if not any(cell.strip() for cell in raw_row):
                    continue
                raise ValueError(f"Empty item ID (row {line_no}).")

            row_vals: list[int] = []
            for col_idx in other_cols:
                raw_tok = raw_row[col_idx]
                val = cache_get(raw_tok)
                if val is None:
                    if raw_tok.isascii() and raw_tok.isdigit():
                        val = to_int(raw_tok)
                        if len(token_cache) < 4096:
                            token_cache[raw_tok] = val
                    else:
                        val = _parse_non_negative_int(
                            raw_tok,
                            context=f"row {line_no}, item {item_id!r}, column {header[col_idx]!r}",
                        )
                row_vals.append(val)
            append_id(item_id)
            append_code(tuple(row_vals))
            append_line(line_no)

    if not codes:
        raise ValueError(
            f"{label} file '{filename}' contains only a header row and no data rows."
        )
    if len(codes) > MAX_SID_ITEMS:
        raise ValueError(
            f"SID file '{source}' has {len(codes)} items, exceeding safety cap MAX_SID_ITEMS={MAX_SID_ITEMS}."
        )

    if single_code_mode:
        expected_levels = len(codes[0])
        if expected_levels < 1:
            raise ValueError(
                f"Semantic IDs must have at least 1 level (row {row_lines[0]})."
            )
        seen: dict[str, int] = {}
        for item_id, code, line_no in zip(item_ids, codes, row_lines):
            if item_id in seen:
                raise ValueError(
                    f"Duplicate item ID {item_id!r} at row {line_no} (first seen at row {seen[item_id]})."
                )
            seen[item_id] = line_no
            if len(code) != expected_levels:
                raise ValueError(
                    f"Ragged semantic ID for item {item_id!r} at row {line_no}: "
                    f"got {len(code)} levels, expected {expected_levels}."
                )
    else:
        if len(set(item_ids)) != len(item_ids):
            seen = {}
            for item_id, line_no in zip(item_ids, row_lines):
                if item_id in seen:
                    raise ValueError(
                        f"Duplicate item ID {item_id!r} at row {line_no} (first seen at row {seen[item_id]})."
                    )
                seen[item_id] = line_no

    return SidCatalog(
        item_ids=item_ids,
        codes=codes,
        source=source,
        has_explicit_ids=True,
    )


def _load_delimited(
    path: Path,
    *,
    delimiter: str,
    label: str,
    source_prefix: str,
) -> SidCatalog:
    with path.open("r", encoding="utf-8", newline="") as f:
        return _parse_delimited_stream(
            f,
            filename=path.name,
            source=f"{source_prefix}:{path.name}",
            delimiter=delimiter,
            label=label,
        )


def _load_delimited_gz(
    path: Path,
    *,
    delimiter: str,
    label: str,
    source_prefix: str,
) -> SidCatalog:
    raw_text = _read_gzip_text_bounded(path)
    return _parse_delimited_stream(
        io.StringIO(raw_text, newline=""),
        filename=path.name,
        source=f"{source_prefix}:{path.name}",
        delimiter=delimiter,
        label=label,
    )


def _load_csv(path: Path) -> SidCatalog:
    return _load_delimited(path, delimiter=",", label="CSV", source_prefix="csv")


def _load_csv_gz(path: Path) -> SidCatalog:
    return _load_delimited_gz(path, delimiter=",", label="CSV", source_prefix="csv.gz")


def _load_tsv(path: Path) -> SidCatalog:
    return _load_delimited(path, delimiter="\t", label="TSV", source_prefix="tsv")


def _load_tsv_gz(path: Path) -> SidCatalog:
    return _load_delimited_gz(path, delimiter="\t", label="TSV", source_prefix="tsv.gz")


def _unpack_npy_sid_codes(arr: _NpyArray2D) -> list[tuple[int, ...]]:
    row_struct = struct.Struct(f"{arr.endian}{arr.n_cols}{arr.fmt_char}")
    row_bytes = arr.n_cols * arr.itemsize
    is_signed = arr.fmt_char in ("b", "h", "i", "q")

    if is_signed:
        codes: list[tuple[int, ...]] = []
        for i in range(arr.n_rows):
            row = row_struct.unpack_from(arr.payload, i * row_bytes)
            for lvl, tok in enumerate(row):
                if tok < 0:
                    raise ValueError(
                        f"Negative token {tok} is not allowed (row {i}, level {lvl})."
                    )
            codes.append(row)
        return codes

    return [
        row_struct.unpack_from(arr.payload, i * row_bytes)
        for i in range(arr.n_rows)
    ]


def _load_npy(path: Path) -> SidCatalog:
    arr = _read_npy_2d(
        path,
        allow_float=False,
        max_rows=MAX_SID_ITEMS,
        max_rows_error=(
            f"SID file 'npy:{path.name}' has {{n_rows}} items, "
            "exceeding safety cap MAX_SID_ITEMS={max_rows}."
        ),
        max_cols=None,
        shape_hint="(n_items, levels)",
        col_label="levels",
    )

    codes = _unpack_npy_sid_codes(arr)
    item_ids = [str(i) for i in range(arr.n_rows)]
    return SidCatalog(
        item_ids=item_ids,
        codes=codes,
        source=f"npy:{path.name}",
        has_explicit_ids=False,
    )


def _load_npz(path: Path) -> SidCatalog:
    data_name, data_bytes, ids_bytes = _read_npz_members(
        path,
        primary_name="codes.npy",
    )
    arr = _read_npy_2d_stream(
        io.BytesIO(data_bytes),
        total_size=len(data_bytes),
        source_name=f"{path.name}:{data_name}",
        allow_float=False,
        max_rows=MAX_SID_ITEMS,
        max_rows_error=(
            f"SID file 'npz:{path.name}' has {{n_rows}} items, "
            "exceeding safety cap MAX_SID_ITEMS={max_rows}."
        ),
        max_cols=None,
        shape_hint="(n_items, levels)",
        col_label="levels",
    )
    codes = _unpack_npy_sid_codes(arr)

    if ids_bytes is not None:
        item_ids = _read_npy_1d_strings_stream(
            io.BytesIO(ids_bytes),
            total_size=len(ids_bytes),
            source_name=f"{path.name}:ids.npy",
            max_items=MAX_SID_ITEMS,
            cap_name="MAX_SID_ITEMS",
        )
        if len(item_ids) != arr.n_rows:
            raise ValueError(
                f"Item ID count mismatch in .npz archive '{path.name}': "
                f"'ids.npy' has {len(item_ids)} IDs, but '{data_name}' has {arr.n_rows} rows."
            )
        has_explicit_ids = True
    else:
        item_ids = [str(i) for i in range(arr.n_rows)]
        has_explicit_ids = False

    return SidCatalog(
        item_ids=item_ids,
        codes=codes,
        source=f"npz:{path.name}",
        has_explicit_ids=has_explicit_ids,
    )


def apply_sid_item_ids(catalog: SidCatalog, item_ids: Sequence[str]) -> SidCatalog:
    """Attach external item IDs to a positional SidCatalog.

    Rejects catalogs that already carry explicit IDs (to avoid silent row-order
    misalignment) as well as count mismatches, non-string IDs, empty or
    whitespace-only IDs, and duplicate IDs.
    """
    if catalog.has_explicit_ids:
        raise ValueError(
            f"SID catalog '{catalog.source}' already contains explicit item IDs; "
            "cannot combine with external item IDs (omit --ids to use the input's IDs, "
            "or use a positional SID input such as .npy or a JSON list of codes)."
        )
    if isinstance(item_ids, (str, bytes)):
        raise ValueError(
            "item_ids must be a sequence of item ID strings, not a single str/bytes "
            "(use load_sids(path, ids_path=...) or load_item_ids(...) to read IDs from a file)."
        )
    if len(item_ids) != catalog.n_items:
        raise ValueError(
            f"Item ID count mismatch: sidecar provides {len(item_ids)} IDs, "
            f"but SID catalog '{catalog.source}' has {catalog.n_items} items."
        )

    validated: list[str] = []
    seen: dict[str, int] = {}
    for idx, item_id in enumerate(item_ids):
        if not isinstance(item_id, str):
            raise ValueError(
                f"Non-string item ID at index {idx}: expected str, got {type(item_id).__name__}."
            )
        if not item_id or not item_id.strip():
            raise ValueError(f"Empty or whitespace-only item ID at index {idx}.")
        if item_id in seen:
            raise ValueError(
                f"Duplicate item ID {item_id!r} at index {idx} (first seen at index {seen[item_id]})."
            )
        seen[item_id] = idx
        validated.append(item_id)

    return SidCatalog(
        item_ids=validated,
        codes=catalog.codes,
        source=catalog.source,
        has_explicit_ids=True,
    )


def load_sids(
    path: str | Path,
    *,
    ids_path: str | Path | None = None,
) -> SidCatalog:
    """Load and validate pre-computed semantic IDs.

    Supported formats: ``.json``, ``.jsonl``, ``.ndjson``, ``.csv``, ``.tsv``,
    their gzip-compressed text forms (``.json.gz``, ``.jsonl.gz``,
    ``.ndjson.gz``, ``.csv.gz``, ``.tsv.gz``, bounded by
    ``MAX_GZIP_DECOMPRESSED_BYTES``), ``.npy``, and ``.npz``.

    When ``ids_path`` is provided, loads an external UTF-8 item-ID sidecar (plain
    text one ID per line, or ``.json`` list of strings, capped at ``MAX_SID_ITEMS``)
    and attaches it to a positional catalog (``.npy``, ``.npz`` without ``ids.npy``,
    or JSON/JSON-gzip list of codes) via :func:`apply_sid_item_ids`. Supplying
    ``ids_path`` for an input that already carries explicit IDs (including ``.npz``
    with ``ids.npy``) is rejected with ``ValueError``.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"SID file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".gz":
        suffixes = [s.lower() for s in file_path.suffixes]
        double_ext = "".join(suffixes[-2:]) if len(suffixes) >= 2 else ".gz"
        if double_ext == ".json.gz":
            catalog = _load_json_gz(file_path)
        elif double_ext in (".jsonl.gz", ".ndjson.gz"):
            catalog = _load_jsonl_gz(file_path)
        elif double_ext == ".csv.gz":
            catalog = _load_csv_gz(file_path)
        elif double_ext == ".tsv.gz":
            catalog = _load_tsv_gz(file_path)
        else:
            raise ValueError(
                f"Unsupported gzipped SID file extension '{double_ext}' for '{file_path.name}'. "
                f"Supported gzipped extensions: {', '.join(GZIP_TEXT_EXTENSIONS)} "
                f"(all supported extensions: {', '.join(SUPPORTED_EXTENSIONS)})."
            )
    elif suffix == ".json":
        catalog = _load_json(file_path)
    elif suffix in JSONL_EXTENSIONS:
        catalog = _load_jsonl(file_path)
    elif suffix == ".csv":
        catalog = _load_csv(file_path)
    elif suffix == ".tsv":
        catalog = _load_tsv(file_path)
    elif suffix == ".npy":
        catalog = _load_npy(file_path)
    elif suffix == ".npz":
        catalog = _load_npz(file_path)
    else:
        raise ValueError(
            f"Unsupported SID file extension '{suffix}' for '{file_path.name}'. "
            f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    if ids_path is not None:
        if catalog.has_explicit_ids:
            raise ValueError(
                f"SID catalog '{catalog.source}' already contains explicit item IDs; "
                "cannot combine with external item IDs (omit --ids to use the input's IDs, "
                "or use a positional SID input such as .npy or a JSON list of codes)."
            )
        external_ids = load_item_ids(
            ids_path,
            max_items=MAX_SID_ITEMS,
            cap_name="MAX_SID_ITEMS",
        )
        return apply_sid_item_ids(catalog, external_ids)

    return catalog


def validate_jsonl_path(path: str | Path, *, flag: str = "--out") -> Path:
    """Validate that a JSONL SID output path uses a .jsonl or .ndjson extension."""
    out_path = Path(path)
    suffix = out_path.suffix.lower()
    if suffix not in JSONL_EXTENSIONS:
        ext_desc = f"'{suffix}'" if suffix else "no extension"
        raise ValueError(
            f"{flag} writes JSONL and requires a .jsonl or .ndjson extension "
            f"(got {ext_desc} for '{out_path.name}') so sid-doctor audit/compare "
            f"dispatch it as JSONL."
        )
    return out_path


def validate_export_sids_path(path: str | Path) -> Path:
    """Validate that a JSONL SID export path uses a .jsonl or .ndjson extension."""
    return validate_jsonl_path(path, flag="--export-sids")


def write_sids_jsonl(
    item_ids: Sequence[str],
    codes: Sequence[tuple[int, ...]],
    path: str | Path,
    *,
    flag: str = "--out",
) -> Path:
    """Write semantic IDs as JSONL (``{"id": "<item_id>", "sid": [...]}``)."""
    out_path = validate_jsonl_path(path, flag=flag)
    if len(item_ids) != len(codes):
        raise ValueError(
            f"Number of item IDs ({len(item_ids)}) must match number of codes ({len(codes)})."
        )
    if not codes:
        raise ValueError("Cannot export empty semantic IDs.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_size = 16384
    _int = int
    _str = str
    _tuple = tuple
    _type = type
    _int_set = {_int}
    _encode = _encode_json_str
    _dumps = json.dumps

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        buf: list[str] = []
        append = buf.append
        for item_id, code in zip(item_ids, codes):
            s_id = _encode(item_id if _type(item_id) is _str else _str(item_id))
            if _type(code) is _tuple:
                n_c = len(code)
                if n_c == 4:
                    c0, c1, c2, c3 = code
                    if (
                        _type(c0) is _int
                        and _type(c1) is _int
                        and _type(c2) is _int
                        and _type(c3) is _int
                    ):
                        append(f'{{"id": {s_id}, "sid": [{c0}, {c1}, {c2}, {c3}]}}\n')
                    else:
                        append(_dumps({"id": _str(item_id), "sid": list(code)}) + "\n")
                elif n_c == 3:
                    c0, c1, c2 = code
                    if _type(c0) is _int and _type(c1) is _int and _type(c2) is _int:
                        append(f'{{"id": {s_id}, "sid": [{c0}, {c1}, {c2}]}}\n')
                    else:
                        append(_dumps({"id": _str(item_id), "sid": list(code)}) + "\n")
                elif n_c == 2:
                    c0, c1 = code
                    if _type(c0) is _int and _type(c1) is _int:
                        append(f'{{"id": {s_id}, "sid": [{c0}, {c1}]}}\n')
                    else:
                        append(_dumps({"id": _str(item_id), "sid": list(code)}) + "\n")
                elif n_c == 1:
                    c0 = code[0]
                    if _type(c0) is _int:
                        append(f'{{"id": {s_id}, "sid": [{c0}]}}\n')
                    else:
                        append(_dumps({"id": _str(item_id), "sid": list(code)}) + "\n")
                elif n_c > 4 and set(map(_type, code)) == _int_set:
                    append(f'{{"id": {s_id}, "sid": [{_str(code)[1:-1]}]}}\n')
                else:
                    append(_dumps({"id": _str(item_id), "sid": list(code)}) + "\n")
            else:
                append(_dumps({"id": _str(item_id), "sid": list(code)}) + "\n")
            if len(buf) >= chunk_size:
                fh.write("".join(buf))
                buf.clear()
        if buf:
            fh.write("".join(buf))
    return out_path


def export_sids_jsonl(
    item_ids: Sequence[str],
    base_codes: Sequence[tuple[int, ...]],
    path: str | Path,
) -> Path:
    """Write base semantic IDs (pre-suffix, length L) as JSONL for audit/compare.

    Each line is ``{"id": "<item_id>", "sid": [c0, c1, ...]}`` matching the
    schema accepted by :func:`load_sids`. Disambiguation suffixes are
    intentionally omitted so ``sid-doctor audit`` can measure pre-suffix
    collisions directly. Requires a ``.jsonl`` or ``.ndjson`` extension.
    """
    return write_sids_jsonl(item_ids, base_codes, path, flag="--export-sids")
