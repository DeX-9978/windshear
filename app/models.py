from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, field_validator, model_validator

FIELD_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

# Mapper result columns the user may select as alignment outputs. ``status`` is
# always included and therefore not selectable here.
ALLOWED_ALIGNMENT_OUTPUT_FIELDS: tuple[str, ...] = (
    "inferred_numbering",
    "paper_position",
    "background_position",
    "global_position",
    "global_reference_aa",
    "background_aa",
    "mutant_aa",
    "global_mutation_1letter",
    "global_mutation_3letter",
    "accession",
    "identity",
    "coverage",
    "confidence",
    "warnings",
)
DATASET_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ExtractionField(BaseModel):
    name: str
    description: str
    # Marks a field as part of the record's identity (what makes one instance
    # distinct). Equivalent to listing it in ExtractionContext.identity_fields.
    identity: bool = False


class ExtractionContext(BaseModel):
    goal: str
    fields: list[ExtractionField]
    multi_record: bool = True
    identity_fields: list[str] | None = None

    @field_validator("goal")
    @classmethod
    def _goal_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("goal must be non-empty")
        return v.strip()

    @model_validator(mode="after")
    def _validate_fields(self) -> "ExtractionContext":
        if not self.fields:
            raise ValueError("fields must contain at least one field")
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("field names must be unique")
        for n in names:
            if not FIELD_NAME_RE.match(n):
                raise ValueError(
                    f"invalid field name {n!r}: must match [A-Za-z][A-Za-z0-9_]*"
                )
        if self.identity_fields:
            known = set(names)
            for n in self.identity_fields:
                if n not in known:
                    raise ValueError(
                        f"identity field {n!r} is not one of the extraction fields"
                    )
        return self

    def identity_field_names(self) -> list[str]:
        """Fields that make an instance unique.

        An explicit ``identity_fields`` list wins, then fields flagged
        ``identity=True``, then the first field. Domain-pack roles are resolved
        by :func:`app.domain.domains.resolve_identity_fields` before a run starts
        and written into ``identity_fields``.
        """
        if self.identity_fields:
            return list(self.identity_fields)
        flagged = [f.name for f in self.fields if f.identity]
        if flagged:
            return flagged
        return [self.fields[0].name]


class RunStatus(str, Enum):
    PENDING = "pending"
    RANKING = "ranking"
    FETCHING = "fetching"
    EXTRACTING = "extracting"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PaperStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FORCE_STOPPED = "force_stopped"
    FAILED = "failed"


class PaperResult(BaseModel):
    external_id: str
    title: str = ""
    authors: list[str] = []
    year: int | None = None
    source: str = "pubmed"
    doi: str | None = None
    url: str | None = None
    status: PaperStatus
    stop_reason: str | None = None
    records: list[dict] | None = None
    record_count: int = 0
    triage_reason: str | None = None
    error: str | None = None


class RunRequest(BaseModel):
    query: str
    context: ExtractionContext
    dataset_name: str | None = None
    log_prompts: bool = False
    alignment_template: AlignmentTemplate | None = None
    # None = inherit dataset default, False = force off, True = require template
    alignment_enabled: bool | None = None

    @field_validator("query")
    @classmethod
    def _query_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("query must be non-empty")
        return v.strip()


@dataclass
class AlignmentFieldMapping:
    """Maps alignment inputs to extraction field names (matched case-insensitively)."""

    mutation: str
    protein: str
    subtype: str | None = None
    neutral_strain: str | None = None
    numbering_hint: str | None = None

    def to_dict(self) -> dict:
        return {
            "mutation": self.mutation,
            "protein": self.protein,
            "subtype": self.subtype,
            "neutral_strain": self.neutral_strain,
            "numbering_hint": self.numbering_hint,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentFieldMapping":
        if not isinstance(data, dict):
            raise ValueError("mapping must be an object")
        mutation = data.get("mutation")
        protein = data.get("protein")
        if not isinstance(mutation, str) or not mutation.strip():
            raise ValueError("mapping.mutation is required")
        if not isinstance(protein, str) or not protein.strip():
            raise ValueError("mapping.protein is required")
        optional: dict[str, str | None] = {}
        for key in ("subtype", "neutral_strain", "numbering_hint"):
            value = data.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"mapping.{key} must be a string or null")
            optional[key] = value.strip() or None if isinstance(value, str) else None
        return cls(mutation=mutation.strip(), protein=protein.strip(), **optional)


@dataclass
class AlignmentReferences:
    """Reference sequences the extracted mutations are aligned against."""

    global_fasta: str
    subtype_fasta: str | None = None

    def to_dict(self) -> dict:
        return {"global_fasta": self.global_fasta, "subtype_fasta": self.subtype_fasta}

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentReferences":
        if not isinstance(data, dict):
            raise ValueError("references must be an object")
        global_fasta = data.get("global_fasta")
        if not isinstance(global_fasta, str) or not global_fasta.strip():
            raise ValueError("references.global_fasta is required")
        subtype_fasta = data.get("subtype_fasta")
        if subtype_fasta is not None and not isinstance(subtype_fasta, str):
            raise ValueError("references.subtype_fasta must be a string or null")
        return cls(global_fasta=global_fasta, subtype_fasta=subtype_fasta or None)


@dataclass
class AlignmentTemplate:
    """User-filled template controlling the optional sequence-alignment stage."""

    mapping: AlignmentFieldMapping
    references: AlignmentReferences
    output_fields: list[str] = dataclass_field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mapping": self.mapping.to_dict(),
            "references": self.references.to_dict(),
            "output_fields": list(self.output_fields),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentTemplate":
        if not isinstance(data, dict):
            raise ValueError("alignment template must be an object")
        mapping = AlignmentFieldMapping.from_dict(data.get("mapping"))
        references = AlignmentReferences.from_dict(data.get("references"))
        output_fields = data.get("output_fields", [])
        if not isinstance(output_fields, list) or not all(
            isinstance(f, str) for f in output_fields
        ):
            raise ValueError("output_fields must be a list of strings")
        if len(set(output_fields)) != len(output_fields):
            raise ValueError("output_fields must not contain duplicates")
        unknown = [f for f in output_fields if f not in ALLOWED_ALIGNMENT_OUTPUT_FIELDS]
        if unknown:
            raise ValueError(f"unknown output fields: {', '.join(unknown)}")
        return cls(mapping=mapping, references=references, output_fields=list(output_fields))

    def validate(self, field_names: list[str]) -> list[str]:
        """Cross-check mapped fields against the run's extraction fields."""
        problems: list[str] = []
        known = {name.strip().lower() for name in field_names}
        for role in ("mutation", "protein", "subtype", "neutral_strain", "numbering_hint"):
            value = getattr(self.mapping, role)
            if value and value.strip().lower() not in known:
                problems.append(f"mapping.{role} {value!r} is not an extraction field")
        return problems

    def output_columns(self) -> list[str]:
        return ["status", *self.output_fields]


class AlignmentRunSummary(BaseModel):
    enabled: bool = False
    status: str = "skipped"
    message: str | None = None
    mapped: int = 0
    total: int = 0
    counts: dict[str, int] = {}
    output_fields: list[str] = []
    json_path: str | None = None
    csv_path: str | None = None
    log_path: str | None = None
    mafft_version: str | None = None
    warnings: list[str] = []


class RunResult(BaseModel):
    run_id: str
    status: RunStatus
    input_type: Literal["query", "pdf"]
    query: str | None = None
    reformulated_query: str | None = None
    context: ExtractionContext
    dataset_name: str | None = None
    domain: str | None = None
    papers: list[PaperResult] = []
    total_papers: int = 0
    total_records: int = 0
    total_failed: int = 0
    llm_calls: int = 0
    llm_tokens: int = 0
    llm_duration_ms: int = 0
    error: str | None = None
    created_at: str | None = None
    completed_at: str | None = None
    duration_ms: int | None = None
    alignment: AlignmentRunSummary | None = None


class PipelineEvent(BaseModel):
    id: int | None = None
    timestamp: str
    run_id: str
    stage: str
    paper_id: str | None = None
    event_type: str
    message: str
    context: dict = {}
    severity: str = "info"


class DatasetCreate(BaseModel):
    name: str
    description: str | None = None
    fields: list[ExtractionField]
    metadata_fields: list[str] = ["external_id", "title", "year", "doi"]

    @field_validator("name")
    @classmethod
    def _name_valid(cls, v: str) -> str:
        if not DATASET_NAME_RE.match(v):
            raise ValueError("dataset name must match [a-zA-Z0-9_-]{1,64}")
        return v

    @model_validator(mode="after")
    def _validate_fields(self) -> "DatasetCreate":
        if not self.fields:
            raise ValueError("fields must contain at least one field")
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("field names must be unique")
        for n in names:
            if not FIELD_NAME_RE.match(n):
                raise ValueError(
                    f"invalid field name {n!r}: must match [A-Za-z][A-Za-z0-9_]*"
                )
        for n in self.metadata_fields:
            if not FIELD_NAME_RE.match(n):
                raise ValueError(
                    f"invalid metadata field name {n!r}: must match [A-Za-z][A-Za-z0-9_]*"
                )
        return self


@dataclass
class Paper:
    """Internal representation of a paper moving through the pipeline."""

    external_id: str
    title: str = ""
    authors: list[str] = dataclass_field(default_factory=list)
    year: int | None = None
    source: str = "pubmed"
    doi: str | None = None
    url: str | None = None
    pmcid: str | None = None
    abstract: str | None = None
    full_text: str | None = None
    triage_reason: str | None = None
    ingest_error: str | None = None

    def to_result(
        self,
        status: PaperStatus,
        *,
        stop_reason: str | None = None,
        records: list[dict] | None = None,
        error: str | None = None,
    ) -> PaperResult:
        recs = records if records is not None else []
        return PaperResult(
            external_id=self.external_id,
            title=self.title,
            authors=list(self.authors),
            year=self.year,
            source=self.source,
            doi=self.doi,
            url=self.url,
            status=status,
            stop_reason=stop_reason,
            records=recs,
            record_count=len(recs),
            triage_reason=self.triage_reason,
            error=error,
        )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_default(value: Any) -> str:
    if isinstance(value, (set, tuple)):
        return str(list(value))
    return str(value)
