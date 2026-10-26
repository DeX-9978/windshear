"""Merge step: patch the first-pass record with Knowledge Agent results.

Rules:
- never silently overwrite a first-pass value
- every patched field carries provenance
- not_found leaves the field as is and records that it was checked
- conflicting flags the field for review with all candidates
- overwrite policy is configurable (fill_only | fill_and_correct | flag_only)
"""
from __future__ import annotations

import json
from typing import Any

from app.knowledge_agent.contracts import MergeAction, MergeReport, QuestionResult
from app.logging_setup import get_logger, log_preview

logger = get_logger("knowledge_agent.merge")

VALID_POLICIES = ("fill_only", "fill_and_correct", "flag_only")


def _set_nested(record: dict[str, Any], field_path: str, value: Any) -> bool:
    """Set a (possibly dotted) path in the record dict. Returns True on success."""
    parts = field_path.split(".")
    node: Any = record
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    if not isinstance(node, dict):
        return False
    node[parts[-1]] = value
    return True


def _get_nested(record: dict[str, Any], field_path: str) -> tuple[bool, Any]:
    parts = field_path.split(".")
    node: Any = record
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _matches_entity(result: QuestionResult, record: dict[str, Any]) -> bool:
    """Check the result's entity_context matches the record it patches.

    A result with no record_id applies to the single-record case; otherwise
    the record must carry a matching id under common id keys.
    """
    record_id = (result.entity_context or {}).get("record_id")
    if not record_id:
        return True
    for key in ("record_id", "id", "record_index"):
        if str(record.get(key, "")).strip() == str(record_id).strip():
            return True
    return False


def merge_results(
    record: dict[str, Any],
    results: list[QuestionResult],
    policy: str = "fill_and_correct",
    record_id: str | None = None,
) -> tuple[dict[str, Any], MergeReport]:
    """Patch the record in place (a copy is returned) and produce a report."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"unknown merge policy: {policy!r} (valid: {VALID_POLICIES})")
    merged = json.loads(json.dumps(record, default=str))  # deep copy
    actions: list[MergeAction] = []

    for result in results:
        field_path = result.field_path
        if record_id is not None and not _matches_entity(result, merged):
            actions.append(
                MergeAction(
                    field_path=field_path,
                    record_id=(result.entity_context or {}).get("record_id"),
                    action="skipped",
                    detail="entity_context does not match this record",
                    provenance=_provenance(result),
                )
            )
            continue

        exists, current = _get_nested(merged, field_path)
        if not exists:
            actions.append(
                MergeAction(
                    field_path=field_path,
                    record_id=(result.entity_context or {}).get("record_id"),
                    action="skipped",
                    detail="field path not present in record",
                    provenance=_provenance(result),
                )
            )
            continue

        is_empty = current is None or current == "" or current == [] or current == {}

        if result.status == "found":
            if policy == "flag_only":
                actions.append(_flag_action(result, current, "policy=flag_only"))
            elif is_empty:
                _set_nested(merged, field_path, result.answer)
                actions.append(_filled_action(result, current))
            elif policy == "fill_and_correct" and current != result.answer:
                _set_nested(merged, field_path, result.answer)
                actions.append(_overwritten_action(result, current))
            else:
                actions.append(
                    MergeAction(
                        field_path=field_path,
                        record_id=(result.entity_context or {}).get("record_id"),
                        action="skipped",
                        detail="value already present and policy does not allow correction",
                        previous_value=current,
                        provenance=_provenance(result),
                    )
                )
        elif result.status == "conflicting":
            actions.append(_flag_action(result, current, "conflicting candidates require review"))
        elif result.status == "not_found":
            actions.append(
                MergeAction(
                    field_path=field_path,
                    record_id=(result.entity_context or {}).get("record_id"),
                    action="checked",
                    detail="knowledge agent checked; answer not found in paper",
                    previous_value=current,
                    provenance=_provenance(result),
                )
            )
        elif result.status == "partial":
            if policy == "flag_only":
                actions.append(_flag_action(result, current, "partial answer; policy=flag_only"))
            elif is_empty:
                _set_nested(merged, field_path, result.answer)
                actions.append(_filled_action(result, current))
            else:
                actions.append(_flag_action(result, current, "partial answer; existing value kept"))
        else:  # error
            actions.append(
                MergeAction(
                    field_path=field_path,
                    record_id=(result.entity_context or {}).get("record_id"),
                    action="skipped",
                    detail=f"question error: {result.error}",
                    previous_value=current,
                    provenance=_provenance(result),
                )
            )

    report = MergeReport(actions=actions)
    for action in actions:
        logger.info(
            "ka merge action field=%s record=%s action=%s previous=%s new=%s detail=%s confidence=%s",
            action.field_path,
            action.record_id or "-",
            action.action,
            log_preview(action.previous_value),
            log_preview(action.new_value),
            log_preview(action.detail),
            action.provenance.get("confidence"),
        )
    logger.info(
        "ka merge done policy=%s summary=%s",
        policy,
        json.dumps(report.summary()),
    )
    return merged, report


def _provenance(result: QuestionResult) -> dict[str, Any]:
    return {
        "source": "knowledge_agent",
        "question_id": result.question_id,
        "evidence": [e.model_dump() for e in result.evidence],
        "confidence": result.confidence,
        "status": result.status,
        "rationale": result.rationale,
    }


def _filled_action(result: QuestionResult, previous: Any) -> MergeAction:
    return MergeAction(
        field_path=result.field_path,
        record_id=(result.entity_context or {}).get("record_id"),
        action="filled",
        previous_value=previous,
        new_value=result.answer,
        detail="filled missing field from knowledge agent",
        provenance=_provenance(result),
    )


def _overwritten_action(result: QuestionResult, previous: Any) -> MergeAction:
    return MergeAction(
        field_path=result.field_path,
        record_id=(result.entity_context or {}).get("record_id"),
        action="overwritten",
        previous_value=previous,
        new_value=result.answer,
        detail="corrected flagged value from knowledge agent (policy=fill_and_correct)",
        provenance=_provenance(result),
    )


def _flag_action(result: QuestionResult, current: Any, detail: str) -> MergeAction:
    return MergeAction(
        field_path=result.field_path,
        record_id=(result.entity_context or {}).get("record_id"),
        action="flagged",
        previous_value=current,
        new_value=None,
        detail=detail,
        provenance={
            **_provenance(result),
            "candidates": [c for c in result.candidates],
        },
    )
