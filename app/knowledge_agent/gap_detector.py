"""Gap detector interface for the Knowledge Agent.

The real gap detector is provided by the pipeline owner; this module defines
the Gap contract and a simple default detector so the integration works out
of the box. Replace `detect_gaps` (or pass your own gaps list) as needed.

A gap is: {field_path, reason (missing | low_confidence | inconsistent |
suspect), current_value, entity_context}.
"""
from __future__ import annotations

import json
from typing import Any

from app.knowledge_agent.contracts import EntityContext, Gap, GapReason
from app.logging_setup import get_logger
logger = get_logger("knowledge_agent.gap_detector")

# Keys a record may use to mark confidence / issues from the first pass.
_CONFIDENCE_KEYS = ("confidence", "_confidence", "field_confidence")
_ISSUE_KEYS = ("issues", "_issues", "flags", "_flags")
_LOW_CONFIDENCE_THRESHOLD = 0.5

_EMPTY_VALUES = (None, "", [], {})


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _record_id(record: dict[str, Any], index: int) -> str:
    for key in ("record_id", "id", "record_index"):
        if key in record and record[key] is not None:
            return str(record[key])
    return str(index)


def detect_gaps(
    records: list[dict[str, Any]],
    context: Any = None,
) -> list[Gap]:
    """Detect gaps in first-pass records.

    Simple heuristic default:
    - missing: field defined in context.fields is absent/empty in the record
    - low_confidence: record carries a confidence below threshold for a field
    - suspect/inconsistent: record flags the field with an issue marker

    `context` is the pipeline ExtractionContext (uses .fields when present).
    """
    gaps: list[Gap] = []
    field_names: list[str] = []
    if context is not None:
        fields = getattr(context, "fields", None) or []
        field_names = [f.name for f in fields]

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        rid = _record_id(record, index)
        identity = {
            k: record[k]
            for k in ("strain", "sample", "mutation", "isolate", "virus", "species")
            if k in record and not _is_empty(record[k])
        }
        entity = EntityContext(
            record_id=rid,
            identity=identity,
            description=None,
        )
        names = field_names or [k for k in record.keys() if not k.startswith("_")]
        for name in names:
            value = record.get(name)
            if _is_empty(value):
                gaps.append(
                    Gap(
                        field_path=name,
                        reason=GapReason.missing,
                        current_value=value,
                        entity_context=entity,
                    )
                )
                continue
            # confidence markers
            conf = None
            for key in _CONFIDENCE_KEYS:
                holder = record.get(key)
                if isinstance(holder, dict) and name in holder:
                    conf = holder.get(name)
                    break
            if isinstance(conf, (int, float)) and conf < _LOW_CONFIDENCE_THRESHOLD:
                gaps.append(
                    Gap(
                        field_path=name,
                        reason=GapReason.low_confidence,
                        current_value=value,
                        entity_context=entity,
                    )
                )
                continue
            # issue markers
            for key in _ISSUE_KEYS:
                holder = record.get(key)
                if isinstance(holder, dict) and name in holder:
                    marker = str(holder.get(name, "")).lower()
                    if marker in ("inconsistent", "suspect", "low_confidence"):
                        gaps.append(
                            Gap(
                                field_path=name,
                                reason=GapReason(marker) if marker in GapReason.__members__ else GapReason.suspect,
                                current_value=value,
                                entity_context=entity,
                            )
                        )
                    break
    by_reason: dict[str, int] = {}
    by_record: dict[str, int] = {}
    for gap in gaps:
        reason = getattr(gap.reason, "value", gap.reason)
        by_reason[str(reason)] = by_reason.get(str(reason), 0) + 1
        rid = (gap.entity_context or EntityContext()).record_id or "-"
        by_record[str(rid)] = by_record.get(str(rid), 0) + 1
    logger.info(
        "ka gap_detection done gaps=%d records=%d by_reason=%s by_record=%s",
        len(gaps),
        len(records),
        json.dumps(by_reason, sort_keys=True),
        json.dumps(by_record, sort_keys=True),
    )
    return gaps
