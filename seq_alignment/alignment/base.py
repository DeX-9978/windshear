"""Aligner interface.

The pipeline depends only on this protocol, so MAFFT can be swapped for a
stub in tests or for another aligner later without touching the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class AlignmentResult:
    """A pairwise alignment plus the metadata needed to judge it."""

    ref_id: str
    query_id: str
    ref_aligned: str
    query_aligned: str
    ref_sequence: str = ""
    query_sequence: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def aligned_length(self) -> int:
        return len(self.ref_aligned)

    def to_dict(self) -> dict[str, object]:
        return {
            "ref_id": self.ref_id,
            "query_id": self.query_id,
            "aligned_length": self.aligned_length,
            "ref_aligned": self.ref_aligned,
            "query_aligned": self.query_aligned,
        }


class AlignerError(RuntimeError):
    """Raised when the aligner cannot produce an alignment."""


@runtime_checkable
class Aligner(Protocol):
    """Anything that can align two sequences."""

    def align(self, ref_id: str, ref_sequence: str, query_id: str, query_sequence: str) -> AlignmentResult:
        ...

    def version(self) -> str | None:
        ...
