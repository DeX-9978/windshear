from __future__ import annotations

import re

from app.domain.domains import domain_block
from app.engine import prompts
from app.engine.graph_issues import parse_issue_prefix
from app.llm import parsers
from app.llm.client import LLMClient, messages_from
from app.logging_setup import get_logger
from app.models import ExtractionContext, Paper
from app.pipeline.state import RunState

log = get_logger("engine.critique")

_CONFIDENCE_RE = re.compile(r"confidence\D{0,20}?(\d+(?:\.\d+)?)", re.IGNORECASE)


def _salvage_confidence(raw: str) -> float | None:
    match = _CONFIDENCE_RE.search(raw)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if value > 1.0:
        value = value / 100.0
    return value if 0.0 <= value <= 1.0 else None


async def critique_extraction(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    extracted_data,
    feedback: str | None = None,
) -> dict:
    """Critique the current extraction. Returns the critique dict.

    Shape: {confidence: float|None, field_issues: {field: str}, critique: str}
    On parse failure: {confidence: None, field_issues: {}, critique: "critique_unparseable"}
    """
    system = prompts.CRITIQUE_SYSTEM + domain_block(knowledge)
    multi = context.multi_record
    user = prompts.critique_user(context, extracted_data, text, multi)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=3000,
        call_type="critique",
        paper_id=paper.external_id,
        log_prompts=state.log_prompts,
    )
    try:
        obj = parsers.parse_json_object(raw)
    except ValueError as exc:
        confidence = _salvage_confidence(raw)
        if confidence is not None:
            log.warning(
                "critique unparseable paper=%s; salvaged confidence=%.2f via regex",
                paper.external_id,
                confidence,
            )
            return {
                "confidence": confidence,
                "field_issues": {},
                "confidence_source": "regex_salvage",
            }
        log.warning(
            "critique unparseable paper=%s and no confidence salvageable: %s",
            paper.external_id,
            exc,
        )
        return {"confidence": None, "field_issues": {}, "critique": "critique_unparseable"}

    confidence = obj.get("confidence")
    if isinstance(confidence, str):
        try:
            confidence = float(confidence)
        except ValueError:
            confidence = None
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        confidence = float(confidence)
        if confidence > 1.0:
            confidence = confidence / 100.0
        if not (0.0 <= confidence <= 1.0):
            confidence = None
    else:
        confidence = None

    field_issues = obj.get("field_issues")
    if not isinstance(field_issues, dict):
        field_issues = {}
    field_issues = {
        str(k): str(v) for k, v in field_issues.items() if v is not None and str(v).strip()
    }

    critique_text = obj.get("critique")
    if critique_text is not None and not isinstance(critique_text, str):
        critique_text = str(critique_text)

    # Approach A: count actionable issues ([set]/[clear]/[delete_record]) so the
    # agent state can report how much work the critique implies.
    actionable = sum(
        1
        for v in field_issues.values()
        if parse_issue_prefix(str(v))[0] in ("set", "clear", "delete_record")
    )

    log.info(
        "critique paper=%s confidence=%s issues=%d",
        paper.external_id,
        "n/a" if confidence is None else f"{confidence:.2f}",
        len(field_issues),
    )
    if field_issues:
        log.debug("critique issues paper=%s: %s", paper.external_id, field_issues)

    return {
        "confidence": confidence,
        "field_issues": field_issues,
        "critique": critique_text,
        "confidence_source": "parsed",
        "actionable_issues": actionable,
    }


async def review_records(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
) -> list[dict]:
    """Terminal reviewer pass over accepted records, in batches of 10.

    Stamps _reviewer_verdict/_reviewer_note/_review_issues onto each record.
    Unparseable batch response → every record in the batch gets "flag".
    """
    system = prompts.REVIEWER_SYSTEM + domain_block(knowledge)
    result = [dict(r) for r in records]
    batch_size = 10
    multi = context.multi_record
    log.info(
        "reviewer start paper=%s records=%d batches=%d",
        paper.external_id,
        len(result),
        (len(result) + batch_size - 1) // batch_size,
    )
    for start in range(0, len(result), batch_size):
        batch = result[start : start + batch_size]
        user = prompts.reviewer_user(context, batch, text, multi)
        raw = await client.chat(
            state.run_id,
            messages_from(system, user),
            max_tokens=4000,
            call_type="review",
            paper_id=paper.external_id,
            log_prompts=state.log_prompts,
        )
        verdicts: dict[int, dict] | None
        try:
            obj = parsers.parse_json_object(raw)
            verdicts = _parse_verdicts(obj, len(batch))
        except ValueError as exc:
            log.warning(
                "reviewer response unparseable paper=%s batch=%d-%d: %s",
                paper.external_id,
                start,
                start + len(batch) - 1,
                exc,
            )
            verdicts = None
        if verdicts is None:
            log.warning(
                "reviewer verdicts unusable paper=%s batch=%d-%d; flagging all %d records",
                paper.external_id,
                start,
                start + len(batch) - 1,
                len(batch),
            )
            for record in batch:
                record["_reviewer_verdict"] = "flag"
                record["_reviewer_note"] = "reviewer response unparseable"
                record["_review_issues"] = []
                record["error"] = "reviewer flagged this record for review"
            log.info(
                "reviewer batch paper=%s range=%d-%d accept=0 flag=%d reject=0 (unparseable)",
                paper.external_id,
                start,
                start + len(batch) - 1,
                len(batch),
            )
            continue
        counts = {"accept": 0, "flag": 0, "reject": 0}
        for offset, record in enumerate(batch):
            verdict = verdicts.get(offset, {"verdict": "accept"})
            record["_reviewer_verdict"] = verdict.get("verdict", "accept")
            record["_reviewer_note"] = verdict.get("note")
            record["_review_issues"] = verdict.get("issues", [])
            counts[record["_reviewer_verdict"]] = counts.get(record["_reviewer_verdict"], 0) + 1
            if record["_reviewer_verdict"] == "reject":
                record["error"] = "reviewer rejected this record"
            elif record["_reviewer_verdict"] == "flag":
                record["error"] = "reviewer flagged this record for review"
        log.info(
            "reviewer batch paper=%s range=%d-%d accept=%d flag=%d reject=%d",
            paper.external_id,
            start,
            start + len(batch) - 1,
            counts["accept"],
            counts["flag"],
            counts["reject"],
        )
    return result


def _parse_verdicts(obj: dict, batch_len: int) -> dict[int, dict] | None:
    """Parse a reviewer response into per-record verdicts.

    The reviewer prompt asks for one verdict for the whole batch:
    {"verdict": "accept|flag|reject", "notes": "...", "field_issues": {...}}.
    A {"verdicts": [{"index", ...}]} array is also accepted for per-record
    verdicts. Returns None when neither shape parses.
    """
    items = obj.get("verdicts")
    if isinstance(items, list):
        verdicts: dict[int, dict] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                continue
            if not (0 <= index < batch_len):
                continue
            verdict = str(item.get("verdict", "accept")).lower()
            if verdict not in ("accept", "flag", "reject"):
                verdict = "flag"
            verdicts[index] = {
                "verdict": verdict,
                "note": item.get("note") if isinstance(item.get("note"), str) else None,
                "issues": item.get("issues") if isinstance(item.get("issues"), list) else [],
            }
        # An empty verdicts array is prompt-compliant ("Omit records that are
        # fine") and means every record in the batch is accepted; None is
        # reserved for responses that could not be parsed at all.
        return verdicts

    verdict = str(obj.get("verdict", "")).lower()
    if verdict not in ("accept", "flag", "reject"):
        return None
    note = obj.get("notes") if isinstance(obj.get("notes"), str) else None
    if note is None:
        note = obj.get("note") if isinstance(obj.get("note"), str) else None
    issues = obj.get("field_issues") if isinstance(obj.get("field_issues"), dict) else {}
    issue_lines = [f"{k}: {v}" for k, v in issues.items() if str(v).strip()]
    return {
        offset: {"verdict": verdict, "note": note, "issues": issue_lines}
        for offset in range(batch_len)
    }
