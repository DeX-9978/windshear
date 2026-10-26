"""Approach B: tool implementations for the agentic graph.

Each tool is a single-purpose function the manager LLM can invoke:
- agentic_extract: recall pass + fill pass (one LLM call each), returns records;
- agentic_critique: structured issues {record_id, field, op, issue, evidence};
- agentic_repair: ONE batched LLM call applying all open issues (set/clear/delete);
- agentic_review: per-record verdicts (accept/flag/reject) with notes;
- agentic_lookup: code-only (no LLM) search / verify_quote / get_record.

Deterministic helpers: _identity_key (composite identity), _quote_supported
(verbatim quote check against the paper text), _schema_violations.
"""
from __future__ import annotations

import json
import re
import unicodedata

from app.agent import prompts
from app.llm.client import LLMClient, messages_from
from app.logging_setup import get_logger, log_preview
from app.models import ExtractionContext, Paper
from app.pipeline.state import RunState

log = get_logger("agent.agent_tools")

MUTATION_RE = re.compile(r"^[A-Z]\d+[A-Z]$")


def _preview(value: object, limit: int = 120) -> str:
    return log_preview(value, limit)

PROTEIN_ENUM = ("HA", "NA", "M1", "M2", "NS1", "NS2", "NP", "PA", "PB1", "PB2")
EFFECTS_ENUM = (
    "Antigenic Drift",
    "Virulence",
    "Host Specificity Shift",
    "Mild Drug Resistance",
    "Strong Drug Resistance",
    "Other",
)
INTERACTION_ENUM = ("none", "antibody", "hostProtein", "drug", "nucleic_acids", "other")


def _identity_key(record: dict, identity_fields: list[str]) -> str | None:
    """Composite identity key from the configured identity fields.

    Returns None when every identity field is empty (record cannot be
    identified, so it is never deduped away).
    """
    parts: list[str] = []
    for field in identity_fields:
        value = record.get(field)
        if value is None:
            parts.append("")
        elif isinstance(value, str):
            parts.append(_loose(value))
        else:
            parts.append(str(value))
    if not any(parts):
        return None
    return "|".join(parts)


def _loose(value: str) -> str:
    """Loose normalization for identity/quote comparison."""
    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("-", "").replace("–", "").replace("—", "")
    value = re.sub(r"\s+", "", value)
    return value.lower()


def _quote_supported(quote: str, text: str) -> bool:
    """True when the quote appears verbatim (loose-normalized) in the text."""
    if not quote or not text:
        return False
    return _loose(quote) in _loose(text)


def _schema_violations(record: dict, context: ExtractionContext) -> list[str]:
    """Deterministic schema checks: context field patterns + known enums."""
    violations: list[str] = []
    for field in context.fields:
        pattern = getattr(field, "pattern", None)
        value = record.get(field.name)
        if pattern and isinstance(value, str) and value.strip():
            try:
                if not re.fullmatch(pattern, value.strip()):
                    violations.append(f"{field.name} {value!r} fails pattern {pattern}")
            except re.error:
                pass
    protein = record.get("protein")
    if isinstance(protein, str) and protein.strip() and protein.strip() not in PROTEIN_ENUM:
        violations.append(f"protein {protein!r} not in enum")
    effects = record.get("Effects")
    if isinstance(effects, str) and effects.strip() and effects.strip() not in EFFECTS_ENUM:
        violations.append(f"Effects {effects!r} not in enum")
    interaction = record.get("Interaction")
    if isinstance(interaction, str) and interaction.strip() and interaction.strip() not in INTERACTION_ENUM:
        violations.append(f"Interaction {interaction!r} not in enum")
    return violations


def _strip_code_fences(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        first_newline = raw.find("\n")
        if first_newline != -1:
            raw = raw[first_newline + 1:]
        if raw.rstrip().endswith("```"):
            raw = raw.rstrip()[:-3]
    return raw.strip()


def _parse_obj(raw: str) -> dict | None:
    """Parse a JSON object from an LLM response; None when unparseable."""
    from app.llm import parsers

    try:
        obj = parsers.parse_json_object(raw)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    try:
        obj = json.loads(_strip_code_fences(raw))
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _parse_records(raw: str) -> list[dict]:
    """Parse an extraction response into a list of record dicts.

    The model is asked for JSON Lines (one flat object per line), so the
    response is usually NOT valid JSON as a whole. parse_json_objects scans
    for every top-level object; the wrapped-shape branches above it only
    handle responses that happen to be valid JSON.
    """
    from app.llm import parsers

    try:
        obj = parsers.parse_json_object(raw)
        if isinstance(obj, dict):
            for key in ("records", "data", "results"):
                if isinstance(obj.get(key), list):
                    return [r for r in obj[key] if isinstance(r, dict)]
        if isinstance(obj, list):
            return [r for r in obj if isinstance(r, dict)]
    except ValueError:
        pass
    try:
        arr = json.loads(_strip_code_fences(raw))
        if isinstance(arr, list):
            return [r for r in arr if isinstance(r, dict)]
    except (json.JSONDecodeError, ValueError):
        pass
    return parsers.parse_json_objects(raw)


def _parse_issues(raw: str) -> list[dict]:
    """Parse a critique response into structured issues."""
    obj = _parse_obj(raw)
    if not obj:
        return []
    issues = obj.get("issues")
    if not isinstance(issues, list):
        return []
    result: list[dict] = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        record_id = issue.get("record_id")
        field = issue.get("field")
        op = issue.get("op")
        if not record_id or not field or op not in ("set", "clear", "delete"):
            continue
        result.append(
            {
                "record_id": str(record_id),
                "field": str(field),
                "op": str(op),
                "issue": str(issue.get("issue") or ""),
                "evidence": str(issue.get("evidence") or ""),
                "value": issue.get("value"),
            }
        )
    return result


def _parse_verdicts(raw: str) -> dict[str, dict]:
    """Parse a review response into {record_id: {verdict, note}}."""
    obj = _parse_obj(raw)
    if not obj:
        return {}
    verdicts = obj.get("verdicts")
    if not isinstance(verdicts, list):
        return {}
    result: dict[str, dict] = {}
    for item in verdicts:
        if not isinstance(item, dict):
            continue
        record_id = item.get("record_id")
        verdict = item.get("verdict")
        if not record_id or verdict not in ("accept", "flag", "reject"):
            continue
        result[str(record_id)] = {
            "verdict": str(verdict),
            "note": str(item.get("note") or ""),
        }
    return result


def _parse_repair(raw: str) -> dict[str, dict]:
    """Parse a repair response into {issue_key: {status, value, reason}}."""
    obj = _parse_obj(raw)
    if not obj:
        return {}
    fixes = obj.get("fixes")
    if not isinstance(fixes, list):
        return {}
    result: dict[str, dict] = {}
    for item in fixes:
        if not isinstance(item, dict):
            continue
        record_id = item.get("record_id")
        field = item.get("field")
        op = item.get("op")
        if not record_id or not field or op not in ("set", "clear", "delete"):
            continue
        key = f"{record_id}|{field}|{op}"
        result[key] = {
            "status": str(item.get("status") or "applied"),
            "value": item.get("value"),
            "reason": str(item.get("reason") or ""),
        }
    return result


async def agentic_extract(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
) -> tuple[list[dict], str]:
    """Recall pass (find all mutations) + fill pass (complete fields per record)."""
    from app.config import settings
    from app.llm.chunking import rolling_chunks

    chunks = rolling_chunks(text, settings.extraction_chunk_size, settings.extraction_chunk_overlap)
    all_records: list[dict] = []
    for index, chunk in enumerate(chunks):
        system = prompts.AGENTIC_EXTRACT_SYSTEM
        user = prompts.agentic_extract_user(context, knowledge, chunk, paper.title or "")
        raw = await client.chat(
            state.run_id,
            messages_from(system, user),
            max_tokens=8000,
            call_type="agentic_extract",
            paper_id=paper.external_id,
            chunk_index=index,
            log_prompts=state.log_prompts,
        )
        records = _parse_records(raw)
        for record in records:
            record["_chunk_index"] = index
        all_records.extend(records)
        log.info(
            "agentic extract chunk=%d/%d records=%d total=%d paper=%s",
            index + 1,
            len(chunks),
            len(records),
            len(all_records),
            paper.external_id,
        )
    log.info(
        "agentic extract done paper=%s records=%d chunks=%d",
        paper.external_id,
        len(all_records),
        len(chunks),
    )
    summary = f"extracted {len(all_records)} records from {len(chunks)} chunk(s)"
    return all_records, summary


async def agentic_critique(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
) -> tuple[list[dict], str]:
    """One LLM call producing structured issues for all records."""
    if not records:
        return [], "no records to critique"
    system = prompts.AGENTIC_CRITIQUE_SYSTEM
    user = prompts.agentic_critique_user(context, knowledge, text, records)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=6000,
        call_type="agentic_critique",
        paper_id=paper.external_id,
        log_prompts=state.log_prompts,
    )
    issues = _parse_issues(raw)
    by_op: dict[str, int] = {}
    for issue in issues:
        by_op[issue["op"]] = by_op.get(issue["op"], 0) + 1
    log.info(
        "agentic critique done paper=%s issues=%d by_op=%s records=%d",
        paper.external_id,
        len(issues),
        json.dumps(by_op, sort_keys=True),
        len(records),
    )
    return issues, f"critique found {len(issues)} issue(s)"


async def agentic_repair(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
    issues: list[dict],
) -> tuple[set[tuple], str]:
    """ONE batched LLM call applying all open issues.

    Returns (resolved_issue_keys, summary). Records are mutated in place.

    ``resolved`` covers every issue the LLM adjudicated, i.e. applied *and*
    skipped. A skipped issue is a final answer ("the text does not state this
    value"), not a pending one, so the caller must drop it too — otherwise the
    decide loop re-offers the same issue until the step budget runs out.
    """
    if not issues:
        return set(), "no open issues"
    by_id = {r.get("record_id"): r for r in records}
    system = prompts.AGENTIC_REPAIR_SYSTEM
    user = prompts.agentic_repair_user(context, knowledge, text, records, issues)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=6000,
        call_type="agentic_repair",
        paper_id=paper.external_id,
        log_prompts=state.log_prompts,
    )
    fixes = _parse_repair(raw)
    applied: set[tuple] = set()
    resolved: set[tuple] = set()
    skipped = 0
    for issue in issues:
        key = f"{issue['record_id']}|{issue['field']}|{issue['op']}"
        fix = fixes.get(key)
        if fix is None:
            continue
        record = by_id.get(issue["record_id"])
        if record is None:
            continue
        issue_key = (issue["record_id"], issue["field"], issue["op"])
        if fix["status"] == "applied":
            _apply_fix(record, issue, fix)
            applied.add(issue_key)
            resolved.add(issue_key)
            log.info(
                "agentic repair applied record=%s field=%s op=%s value=%s",
                issue["record_id"],
                issue["field"],
                issue["op"],
                _preview(fix.get("value")),
            )
        else:
            resolved.add(issue_key)
            skipped += 1
            log.info(
                "agentic repair skipped record=%s field=%s op=%s reason=%s",
                issue["record_id"],
                issue["field"],
                issue["op"],
                fix.get("reason") or fix["status"],
            )
    log.info(
        "agentic repair done paper=%s applied=%d skipped=%d/%d",
        paper.external_id,
        len(applied),
        skipped,
        len(issues),
    )
    summary = f"repair applied {len(applied)}/{len(issues)} issue(s)"
    if skipped:
        summary += f", skipped {skipped} (no value in text)"
    return resolved, summary


def _apply_fix(record: dict, issue: dict, fix: dict) -> None:
    op = issue["op"]
    field = issue["field"]
    if op == "set":
        value = fix.get("value")
        record[field] = value if value is not None else ""
    elif op == "clear":
        record[field] = None
    elif op == "delete":
        record["_deleted"] = True


async def agentic_review(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
) -> str:
    """Per-record verdicts (accept/flag/reject) with notes."""
    if not records:
        return "no records to review"
    system = prompts.AGENTIC_REVIEW_SYSTEM
    user = prompts.agentic_review_user(context, knowledge, text, records)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=4000,
        call_type="agentic_review",
        paper_id=paper.external_id,
        log_prompts=state.log_prompts,
    )
    verdicts = _parse_verdicts(raw)
    for record in records:
        verdict = verdicts.get(record.get("record_id"))
        if verdict:
            record["_reviewer_verdict"] = verdict["verdict"]
            record["_reviewer_note"] = verdict["note"]
    flagged = sum(1 for v in verdicts.values() if v["verdict"] == "flag")
    rejected = sum(1 for v in verdicts.values() if v["verdict"] == "reject")
    accepted = sum(1 for v in verdicts.values() if v["verdict"] == "accept")
    log.info(
        "agentic review done paper=%s verdicts=%d accept=%d flag=%d reject=%d records=%d",
        paper.external_id,
        len(verdicts),
        accepted,
        flagged,
        rejected,
        len(records),
    )
    return f"review: {len(verdicts)} verdicts ({flagged} flag, {rejected} reject)"


def snapshot_records(records: list[dict]) -> list[dict]:
    """Deep-copy a list of record dicts (for review_repair revert)."""
    return [dict(r) for r in records]


def verdicts_improved(before: dict, after: dict) -> bool:
    """True when the re-review has strictly fewer flag+reject verdicts."""
    def bad(v: dict) -> int:
        return sum(
            1
            for verdict in (x.get("verdict") for x in v.values())
            if verdict in ("flag", "reject")
        )

    return bad(after) < bad(before)


def agentic_lookup(
    state: RunState,
    paper: Paper,
    text: str,
    args: dict,
    records: list[dict],
) -> str:
    """Code-only lookup tool: search / verify_quote / get_record."""
    mode = str(args.get("mode") or args.get("op") or "search")
    log.info(
        "agentic lookup mode=%s args=%s",
        mode,
        _preview({k: v for k, v in args.items() if k not in ("mode", "op")}),
    )
    if mode == "search":
        query = str(args.get("query") or "")
        if not query:
            return "lookup search: no query given"
        hits = _search_text(query, text)
        return f"lookup search {query!r}: {len(hits)} hit(s)" + (
            ":\n" + "\n".join(hits[:5]) if hits else ""
        )
    if mode == "verify_quote":
        quote = str(args.get("quote") or "")
        if not quote:
            return "lookup verify_quote: no quote given"
        ok = _quote_supported(quote, text)
        return f"verify_quote: {'FOUND' if ok else 'NOT FOUND'} in text"
    if mode == "get_record":
        record_id = str(args.get("record_id") or "")
        record = next((r for r in records if r.get("record_id") == record_id), None)
        if record is None:
            return f"get_record {record_id}: no such record"
        return f"get_record {record_id}: {json.dumps(record, ensure_ascii=False)[:600]}"
    return f"lookup mode {mode!r} not recognized (search|verify_quote|get_record)"


def _search_text(query: str, text: str) -> list[str]:
    """Find loose-normalized occurrences of query with surrounding context."""
    loose_text = _loose(text)
    loose_query = _loose(query)
    if not loose_query or loose_query not in loose_text:
        return []
    hits: list[str] = []
    positions = [m.start() for m in re.finditer(re.escape(loose_query), loose_text)]
    for pos in positions[:5]:
        ratio = len(text) / max(len(loose_text), 1)
        orig_pos = min(int(pos * ratio), max(len(text) - 1, 0))
        start = max(0, orig_pos - 120)
        end = min(len(text), orig_pos + len(query) + 120)
        hits.append(text[start:end].replace("\n", " "))
    return hits
