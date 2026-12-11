"""Plain data structures shared across the mapper.

Everything here is a dataclass or enum with no behaviour beyond serialisation,
so the module can be driven from the pipeline stage or a test without any
framework in the way.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from typing import Any


class Status(str, enum.Enum):
    """Terminal status of a single record."""

    RESOLVED = "resolved"
    RESOLVED_FALLBACK = "resolved_fallback"
    AMBIGUOUS = "ambiguous"
    NUMBERING_UNRESOLVED = "numbering_unresolved"
    STRAIN_NOT_FOUND = "strain_not_found"
    ALIGNMENT_FAILED = "alignment_failed"
    UNSUPPORTED_NOTATION = "unsupported_notation"
    NO_REFERENCE = "no_reference"
    ERROR = "error"


ALL_STATUSES: tuple[str, ...] = tuple(s.value for s in Status)


class Confidence(str, enum.Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class ExtractedRecord:
    """One row of the extraction dataset, normalised to spec field names."""

    record_id: str
    paper_id: str
    mutation: str
    protein: str
    subtype: str
    neutral_strain: str | None = None
    numbering_hint: str | None = None
    record_index: int | None = None
    source_table: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedMutation:
    """A single substitution parsed out of a mutation string."""

    ref_aa: str
    position: int
    mutant_aa: str
    original: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParseOutcome:
    """Result of parsing a mutation string.

    ``mutations`` holds one entry per substitution. A string that is not a
    supported substitution yields an empty list plus a ``reason``.
    """

    mutations: list[ParsedMutation] = field(default_factory=list)
    reason: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.mutations) and self.reason is None


@dataclass
class NumberingHypothesis:
    """A candidate paper-numbering scheme expressed as an integer offset."""

    scheme: str
    offset: int
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NumberingResult:
    """Outcome of joint numbering inference for one (paper_id, protein, subtype) group."""

    scheme: str | None
    offset: int | None
    confidence: str
    evidence: str
    outcome: str = "resolved"
    # How much of the group the chosen offset actually explains. Kept separate
    # from the vote counts because a hypothesis can win its vote decisively and
    # still fail most of the group - the signature of a mis-resolved background.
    explained: int = 0
    scorable: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Offsets that reproduce each record's reference residue, keyed by record_id.
    # A paper can report mutations against several strains with different
    # numbering, so a record may need an offset other than the group's.
    record_offsets: dict[str, list[int]] = field(default_factory=dict)
    # Offset -> scheme name, so a per-record offset can be named.
    offset_schemes: dict[int, str] = field(default_factory=dict)
    # Offset -> number of records that this offset alone explains.
    support: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PanelNumbering:
    """The offset the subtype panel is searched with, and where it came from.

    The panel holds full translations (Met1 = 1, signal peptide included), so a
    paper that numbers from the mature protein only reproduces its reference
    residues against the panel once the offset is applied. Searching at the
    paper's raw position silently misses every mature-numbered HA and NA
    mutation, and now and then hits an unrelated site by coincidence.

    ``source`` records whether the offset came from the article sequence (the
    stronger evidence, reused as-is) or from a vote over the panel itself.

    One of these is resolved per *background strain* within a group, not per
    group: one paper can report mutations against several strains, and an
    offset established for one strain is not evidence about another.
    """

    offset: int | None
    scheme: str | None
    source: str
    outcome: str
    evidence: str
    strain: str = ""
    support: dict[int, int] = field(default_factory=dict)
    record_offsets: dict[str, list[int]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    record_reasons: dict[str, list[str]] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.offset is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset": self.offset,
            "scheme": self.scheme,
            "source": self.source,
            "outcome": self.outcome,
            "evidence": self.evidence,
            "strain": self.strain,
            "support": {str(k): v for k, v in self.support.items()},
            "record_offsets": dict(self.record_offsets),
            "reasons": list(self.reasons),
            "record_reasons": {k: list(v) for k, v in self.record_reasons.items()},
        }


@dataclass
class AlignmentMetrics:
    identity: float
    coverage: float
    aligned_length: int
    ref_length: int
    query_length: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MappingResult:
    """Full per-record output row."""

    record_id: str
    paper_id: str
    record_index: int | None
    mutation: str
    protein: str
    subtype: str
    neutral_strain: str | None
    status: str
    inferred_numbering: dict[str, Any] | None = None
    paper_position: int | None = None
    background_position: int | None = None
    global_position: int | None = None
    global_reference_aa: str | None = None
    background_aa: str | None = None
    mutant_aa: str | None = None
    global_mutation_1letter: str | None = None
    global_mutation_3letter: str | None = None
    accession: str | None = None
    identity: float | None = None
    coverage: float | None = None
    confidence: str | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunSummary:
    """Aggregate counts and run metadata."""

    dataset: str
    total: int
    counts: dict[str, int]
    started_at: str
    finished_at: str
    duration_s: float
    mafft_version: str | None = None
    config_echo: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
