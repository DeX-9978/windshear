"""Subgraph state for the Knowledge Agent.

Deliberately separate from the parent pipeline state (app.pipeline.state):
the parent graph never sees per-agent fields. Nodes communicate through this
TypedDict; values crossing into Pydantic contracts are plain dicts.
"""
from __future__ import annotations

from typing import Any, TypedDict


class KAgentState(TypedDict, total=False):
    # identity
    question_id: str
    field_path: str
    field_def: dict[str, Any]          # FieldDef.model_dump()
    entity_context: dict[str, Any]     # EntityContext.model_dump()
    first_pass: dict[str, Any]         # {reason, current_value}
    paper_title: str

    # question_builder output
    question: str

    # planner output
    search_plan: dict[str, Any]        # {restated_question, evidence_expectations, search_terms}

    # navigator outputs
    tool_history: list[dict[str, Any]]  # [{tool, arguments, result, step}]
    steps_used: int
    passages: list[dict[str, Any]]      # [{section_id, location, text}]

    # reader outputs
    proposed_answer: Any
    candidate_evidence: list[dict[str, Any]]  # [{quote, section_id, location}]
    reader_confidence: float
    reader_rationale: str

    # verifier outputs
    verification: dict[str, Any]       # {supported, right_entity, confidence, rationale}
    quote_check_ok: bool

    # router outputs
    decision: str                      # answer | reformulate | give_up
    decision_reason: str
    reformulations: int

    # accumulated across rounds (survives reformulation loops)
    candidates: list[dict[str, Any]]   # [{value, evidence, confidence}]
    attempts: list[dict[str, Any]]     # per-attempt summaries for rationale

    # final result (QuestionResult.model_dump())
    result: dict[str, Any]
