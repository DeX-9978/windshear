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
