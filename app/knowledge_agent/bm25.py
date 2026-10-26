"""Minimal BM25 index over paper sections/spans with exact-match boosting.

Pure Python, no external dependencies. Built once per paper and reused across
questions. Embeddings are stubbed out (hook present, disabled by default).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

# Mutation / identifier notation like N501Y, D614G, A123T, delins, ORF1ab:p.3
_IDENTIFIER_RE = re.compile(r"\b[A-Z]\d+[A-Z]\b|\b[A-Z]\d+(?:del|ins|dup)\w*\b|\b\w+:\w+\b")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def find_identifiers(text: str) -> set[str]:
    return set(_IDENTIFIER_RE.findall(text))


@dataclass
class Chunk:
    chunk_id: str
    section_id: str
    start: int
    end: int
    text: str
    tokens: list[str] = field(default_factory=list)


@dataclass
class SearchHit:
    chunk_id: str
    section_id: str
    start: int
    end: int
    text: str
    score: float


class BM25Index:
    """BM25 over fixed-size overlapping chunks of each section."""

    def __init__(
        self,
        sections: list[tuple[str, str, str]],  # (section_id, title, text)
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        for section_id, _title, text in sections:
            self.chunks.extend(self._chunk(section_id, text, chunk_size, chunk_overlap))
        self._build()

    def _chunk(self, section_id: str, text: str, size: int, overlap: int) -> list[Chunk]:
        if not text.strip():
            return []
        chunks: list[Chunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + size, len(text))
            # snap to word boundary
            if end < len(text):
                space = text.rfind(" ", start + size - 100, end)
                if space > start:
                    end = space
            chunk_text = text[start:end]
            chunks.append(
                Chunk(
                    chunk_id=f"{section_id}#{idx}",
                    section_id=section_id,
                    start=start,
                    end=end,
                    text=chunk_text,
                )
            )
            idx += 1
            if end >= len(text):
                break
            start = end - overlap
        return chunks

    def _build(self) -> None:
        for chunk in self.chunks:
            chunk.tokens = tokenize(chunk.text)
        self.doc_len = [len(c.tokens) for c in self.chunks]
        self.avg_len = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 1.0
        self.df: dict[str, int] = {}
        for chunk in self.chunks:
            for term in set(chunk.tokens):
                self.df[term] = self.df.get(term, 0) + 1
        self.n = len(self.chunks)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return math.log(1 + (self.n - df + 0.5) / (df + 0.5)) + 1
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        query_identifiers = find_identifiers(query)
        scores: list[float] = []
        for chunk in self.chunks:
            score = 0.0
            tf: dict[str, int] = {}
            for token in chunk.tokens:
                tf[token] = tf.get(token, 0) + 1
            for term in query_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                score += self._idf(term) * (f * (self.k1 + 1)) / (
                    f + self.k1 * (1 - self.b + self.b * len(chunk.tokens) / self.avg_len)
                )
            # exact-match boost for identifiers (case-sensitive)
            if query_identifiers:
                chunk_identifiers = find_identifiers(chunk.text)
                matched = query_identifiers & chunk_identifiers
                if matched:
                    score += 2.0 * len(matched)
            scores.append(score)
        ranked = sorted(zip(scores, self.chunks), key=lambda pair: -pair[0])
        hits: list[SearchHit] = []
        for score, chunk in ranked[:top_k]:
            if score <= 0:
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    section_id=chunk.section_id,
                    start=chunk.start,
                    end=chunk.end,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
        return hits
