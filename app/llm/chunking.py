from __future__ import annotations


def rolling_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Split text into rolling chunks of `size` chars with `overlap` tail overlap."""
    if size <= 0:
        return [text]
    overlap = max(0, min(overlap, size - 1))
    if len(text) <= size:
        return [text]
    stride = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += stride
    return chunks
