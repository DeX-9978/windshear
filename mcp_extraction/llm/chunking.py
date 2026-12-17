from __future__ import annotations

import re
from typing import Callable

_DEFAULT_ROW_PATTERNS = [
    r"[A-Z]\d{1,4}[A-Z]?\b",
    r"A/[A-Z][a-z]+/\d+/\d{4}",
    r"B/[A-Z][a-z]+/\d+/\d{4}",
]

_TABLE_HINT_RE = re.compile(r"(?:\s{2,}|\t|\|){1,}")


def _build_row_re(patterns: list[str]) -> re.Pattern:
    combined = "|".join(f"(?:{p})" for p in patterns)
    return re.compile(r"^\s*(?:" + combined + r")")


_ROW_RE = _build_row_re(_DEFAULT_ROW_PATTERNS)


def _make_is_table_line(patterns: list[str] | None) -> Callable[[str], bool]:
    row_re = _build_row_re(patterns) if patterns else _ROW_RE

    def _check(line: str) -> bool:
        if not _TABLE_HINT_RE.search(line):
            return False
        return bool(row_re.match(line))

    return _check


def rolling_chunks(text: str, size: int, overlap: int, table_row_patterns: list[str] | None = None) -> list[str]:
    """Split text into rolling chunks of `size` chars with `overlap` tail overlap.

    Table-aware: a table block (contiguous run of table-like lines) is kept
    together with its preceding header line and never split across chunks.
    """
    if size <= 0:
        return [text]
    overlap = max(0, min(overlap, size - 1))
    if len(text) <= size:
        return [text]

    is_table_line = _make_is_table_line(table_row_patterns)

    lines = text.split("\n")
    # Group lines into blocks: table blocks stay atomic, others are plain lines.
    blocks: list[list[str]] = []
    current_table: list[str] | None = None
    for line in lines:
        if is_table_line(line):
            if current_table is None:
                current_table = []
                blocks.append(current_table)
            current_table.append(line)
        else:
            current_table = None
            blocks.append([line])

    # Attach the nearest preceding non-empty line (likely the table header) to
    # each table block.
    decorated: list[list[str]] = []
    for i, block in enumerate(blocks):
        if is_table_line(block[0]) and i > 0:
            header = None
            for j in range(i - 1, -1, -1):
                candidate = blocks[j][0]
                if candidate.strip():
                    header = blocks[j]
                    break
            if header is not None:
                decorated.append(header + block)
                continue
        decorated.append(block)

    # Pack blocks into chunks of at most `size` chars.
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for block in decorated:
        block_text = "\n".join(block)
        block_len = len(block_text) + 1
        if current and current_len + block_len > size:
            chunks.append("\n".join(current))
            current = []
            current_len = 0
        # A single oversized block (huge table or one long line) is split by
        # char windows so no chunk exceeds `size`.
        if block_len > size:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            for start in range(0, len(block_text), size - overlap):
                window = block_text[start : start + size]
                chunks.append(window)
                if start + size >= len(block_text):
                    break
            continue
        current.append(block_text)
        current_len += block_len

    if current:
        chunks.append("\n".join(current))

    # Add rolling overlap: prepend the tail of the previous chunk.
    if overlap > 0 and len(chunks) > 1:
        overlapped: list[str] = [chunks[0]]
        for prev, chunk in zip(chunks, chunks[1:]):
            tail = prev[-overlap:]
            # Don't cut mid-line in the overlap tail.
            nl = tail.find("\n")
            if nl != -1:
                tail = tail[nl + 1 :]
            overlapped.append(tail + "\n" + chunk)
        chunks = overlapped

    return chunks
