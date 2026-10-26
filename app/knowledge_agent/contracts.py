"""Pydantic contracts for the Knowledge Agent.

These models define the data crossing node boundaries (as plain dicts in the
subgraph state) and the per-question return contract consumed by the merge
step and the evaluation harness.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class GapReason(str, Enum):
    missing = "missing"
    low_confidence = "low_confidence"
    inconsistent = "inconsistent"
    suspect = "suspect"


class EntityContext(BaseModel):
    """What the field refers to (which mutation / strain / sample)."""

    record_id: str | None = None
    identity: dict[str, Any] = Field(default_factory=dict)
    description: str | None = None


class Gap(BaseModel):
    field_path: str
    reason: GapReason = GapReason.missing
    current_value: Any = None
    entity_context: EntityContext = Field(default_factory=EntityContext)


class FieldDef(BaseModel):
    name: str
    description: str = ""
    type: str = "string"  # string | number | integer | boolean | array
    allowed_values: list[Any] = Field(default_factory=list)
    pattern: str | None = None


class Evidence(BaseModel):
    quote: str
    section_id: str | None = None
    location: dict[str, Any] = Field(default_factory=dict)


class Candidate(BaseModel):
    value: Any = None
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: float = 0.0


class QuestionResult(BaseModel):
    """Return contract for one question."""

    question_id: str
    field_path: str
    entity_context: dict[str, Any] = Field(default_factory=dict)
    status: Literal["found", "partial", "not_found", "conflicting", "error"]
    answer: Any = None
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: float = 0.0
    rationale: str = ""
    steps_used: int = 0
    candidates: list[Candidate] = Field(default_factory=list)
    gap_reason: str | None = None
    error: str | None = None


class MergeAction(BaseModel):
    field_path: str
    record_id: str | None = None
    action: Literal["filled", "overwritten", "flagged", "checked", "skipped"]
    previous_value: Any = None
    new_value: Any = None
    detail: str = ""
    provenance: dict[str, Any] = Field(default_factory=dict)


class MergeReport(BaseModel):
    actions: list[MergeAction] = Field(default_factory=list)

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for a in self.actions:
            counts[a.action] = counts.get(a.action, 0) + 1
        return counts
