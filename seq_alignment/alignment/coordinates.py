"""Alignment metrics and coordinate mapping.

The alignment is the bridge between two independent coordinate systems:

* **background** coordinates - positions in the neutral strain's protein
* **global** coordinates - positions in the global reference (Met1 = 1)

Mapping a background position to a global position means finding the alignment
column that holds that background residue and reading the reference residue in
the same column. Columns where the reference has a gap are insertions relative
to the reference and have no global coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import AlignmentMetrics
from .base import AlignmentResult

GAP_CHARS = frozenset({"-", ".", "~"})


def _is_gap(char: str) -> bool:
    return char in GAP_CHARS


@dataclass
class AlignmentMap:
    """Bidirectional coordinate map derived from a pairwise alignment."""

    alignment: AlignmentResult
    metrics: AlignmentMetrics
    ref_positions: list[int | None] = field(default_factory=list)
    query_positions: list[int | None] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Unrounded ratios; ``metrics`` holds the 4-dp values written to reports.
    raw_identity: float | None = None
    raw_coverage: float | None = None

    # ------------------------------------------------------------------
    @classmethod
    def build(cls, alignment: AlignmentResult) -> "AlignmentMap":
        ref_aligned = alignment.ref_aligned
        query_aligned = alignment.query_aligned
        if len(ref_aligned) != len(query_aligned):
            raise ValueError("aligned sequences must have equal length")

        ref_positions: list[int | None] = []
        query_positions: list[int | None] = []
        ref_index = 0
        query_index = 0

        matches = 0
        comparable = 0
        ref_residues = 0
        query_residues = 0
        # Reference residues that have a query residue in the same column. Every
        # reference residue sits in some column, so counting all of them would
        # make coverage always 1.0 whatever the query looks like.
        covered = 0

        for ref_char, query_char in zip(ref_aligned, query_aligned):
            ref_gap = _is_gap(ref_char)
            query_gap = _is_gap(query_char)

            if ref_gap:
                ref_positions.append(None)
            else:
                ref_index += 1
                ref_positions.append(ref_index)
                ref_residues += 1

            if query_gap:
                query_positions.append(None)
            else:
                query_index += 1
                query_positions.append(query_index)
                query_residues += 1

            if not ref_gap and not query_gap:
                comparable += 1
                covered += 1
                if ref_char.upper() == query_char.upper():
                    matches += 1

        identity = (matches / comparable) if comparable else 0.0
        coverage = (covered / len(alignment.ref_sequence)) if alignment.ref_sequence else 0.0

        metrics = AlignmentMetrics(
            identity=round(identity, 4),
            coverage=round(coverage, 4),
            aligned_length=len(ref_aligned),
            ref_length=len(alignment.ref_sequence),
            query_length=len(alignment.query_sequence),
        )

        return cls(
            alignment=alignment,
            metrics=metrics,
            ref_positions=ref_positions,
            query_positions=query_positions,
            raw_identity=identity,
            raw_coverage=coverage,
        )

    # ------------------------------------------------------------------
    def column_for_query_position(self, query_position: int) -> int | None:
        """Alignment column holding a 1-based background position."""
        for column, position in enumerate(self.query_positions):
            if position == query_position:
                return column
        return None

    def column_for_ref_position(self, ref_position: int) -> int | None:
        """Alignment column holding a 1-based global reference position."""
        for column, position in enumerate(self.ref_positions):
            if position == ref_position:
                return column
        return None

    def global_position(self, query_position: int) -> int | None:
        """Map a background position to a global position.

        Returns ``None`` when the background residue sits in an insertion
        relative to the reference (no global coordinate exists).
        """
        column = self.column_for_query_position(query_position)
        if column is None:
            return None
        return self.ref_positions[column]

    def query_position(self, ref_position: int) -> int | None:
        """Map a global position to a background position."""
        column = self.column_for_ref_position(ref_position)
        if column is None:
            return None
        return self.query_positions[column]

    def ref_residue_at_query(self, query_position: int) -> str | None:
        """Reference residue aligned to a background position."""
        column = self.column_for_query_position(query_position)
        if column is None:
            return None
        char = self.alignment.ref_aligned[column]
        return None if _is_gap(char) else char.upper()

    def query_residue_at_query(self, query_position: int) -> str | None:
        """Background residue at a background position."""
        column = self.column_for_query_position(query_position)
        if column is None:
            return None
        char = self.alignment.query_aligned[column]
        return None if _is_gap(char) else char.upper()

    # ------------------------------------------------------------------
    def describe_site(self, query_position: int) -> dict[str, object]:
        """Diagnostic description of where a background position lands."""
        column = self.column_for_query_position(query_position)
        if column is None:
            return {"query_position": query_position, "situation": "outside_alignment"}
        ref_position = self.ref_positions[column]
        if ref_position is None:
            return {"query_position": query_position, "situation": "insertion_relative_to_reference"}
        return {
            "query_position": query_position,
            "situation": "aligned",
            "global_position": ref_position,
            "ref_aa": self.ref_residue_at_query(query_position),
            "query_aa": self.query_residue_at_query(query_position),
        }

    def passes(self, min_identity: float, min_coverage: float) -> bool:
        # Compare the unrounded ratios so 4-dp rounding cannot flip a decision
        # at the threshold boundary.
        identity = self.metrics.identity if self.raw_identity is None else self.raw_identity
        coverage = self.metrics.coverage if self.raw_coverage is None else self.raw_coverage
        return identity >= min_identity and coverage >= min_coverage
