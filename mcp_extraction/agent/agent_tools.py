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

import asyncio
import json
import re
import unicodedata

from mcp_extraction.agent import derive, prompts
from mcp_extraction.llm.client import LLMClient, messages_from
from mcp_extraction.logging_setup import get_logger, log_preview
from mcp_extraction.models import ExtractionContext, Paper
from mcp_extraction.pipeline.state import RunState

log = get_logger("agent.agent_tools")

def _preview(value: object, limit: int = 120) -> str:
    return log_preview(value, limit)


def _identity_parts(record: dict, identity_fields: list[str]) -> list[str]:
    """Normalised value of each identity field, empty string when unset."""
    parts: list[str] = []
    for field in identity_fields:
        value = record.get(field)
        if value is None:
            parts.append("")
        elif isinstance(value, str):
            parts.append(_loose(value))
        else:
            parts.append(str(value))
    return parts


def _identity_key(record: dict, identity_fields: list[str]) -> str | None:
    """Composite identity key from the configured identity fields.

    Returns None when every identity field is empty (record cannot be
    identified, so it is never deduped away).
    """
    parts = _identity_parts(record, identity_fields)
    if not any(parts):
        return None
    return "|".join(parts)


def fill_missing_fields(target: dict, source: dict) -> None:
    """Copy each non-empty public value of ``source`` into an empty slot of ``target``."""
    for name, value in source.items():
        if name.startswith("_"):
            continue
        if target.get(name) in (None, "") and value not in (None, ""):
            target[name] = value


def merge_partial_identities(records: list[dict], identity_fields: list[str]) -> list[dict]:
    """Merge a record with an empty identity part into the one record it can only be.

    The same instance is often extracted twice, once with the strain and once
    without it (the later chunk never saw the sentence naming the strain). The two
    then have different identity keys and both survive, and a reviewer may delete
    the complete one as a "duplicate" of the empty one. An empty part is treated as
    unknown rather than as a value: the partial record merges into a record that
    matches on every part it does state and states at least one part it lacks.

    Only an unambiguous match merges. With two candidate strains the partial record
    could belong to either, so it stays separate rather than risk filling the wrong
    instance. The more specific record survives and keeps its place in the order.
    """
    parts = [_identity_parts(r, identity_fields) for r in records]
    absorbed: set[int] = set()
    for i, mine in enumerate(parts):
        if i in absorbed or not any(mine) or all(mine):
            continue
        stated = [n for n, value in enumerate(mine) if value]
        candidates = [
            j
            for j, other in enumerate(parts)
            if j != i
            and j not in absorbed
            and all(other[n] == mine[n] for n in stated)
            and any(other[n] for n, value in enumerate(mine) if not value)
        ]
        if len(candidates) != 1:
            continue
        target = records[candidates[0]]
        fill_missing_fields(target, records[i])
        absorbed.add(i)
        log.info(
            "agentic dedupe merged partial record %s into %s (identity %s)",
            records[i].get("mutation"),
            target.get("record_id"),
            parts[candidates[0]],
        )
    return [r for n, r in enumerate(records) if n not in absorbed]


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
    """Deterministic schema checks using per-field pattern/enum from context and domain pack."""
    violations: list[str] = []
    domain_specs: dict[str, dict] = getattr(context, "_domain_field_specs", {}) or {}
    for field in context.fields:
        value = record.get(field.name)
        pattern = field.pattern or domain_specs.get(field.name, {}).get("pattern")
        if pattern and isinstance(value, str) and value.strip():
            try:
                if not re.fullmatch(pattern, value.strip()):
                    violations.append(f"{field.name} {value!r} fails pattern {pattern}")
            except re.error:
                pass
        enum = field.enum or domain_specs.get(field.name, {}).get("enum")
        if enum and isinstance(value, str) and value.strip() and value.strip() not in enum:
            violations.append(f"{field.name} {value!r} not in enum")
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
    from mcp_extraction.llm import parsers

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
    from mcp_extraction.llm import parsers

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


def _parse_issues(raw: str, valid_fields: list[str] | None = None) -> list[dict]:
    """Parse a critique response into structured issues.

    When ``valid_fields`` is given, a set or clear issue must name one of those
    fields (matched case-insensitively and mapped to the canonical spelling).
    Models sometimes copy the placeholder ``FieldName`` from the prompt's example
    shape; such an issue can never be applied, yet it stays open, takes repair
    capacity and keeps the loop going. Delete issues act on the whole record, so
    their field is not checked.
    """
    canonical = {f.lower(): f for f in valid_fields} if valid_fields else None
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
        field = str(field)
        if canonical is not None and op != "delete":
            known = canonical.get(field.strip().lower())
            if known is None:
                log.info("critique issue dropped: unknown field %r", field)
                continue
            field = known
        result.append(
            {
                "record_id": str(record_id),
                "field": field,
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
    *,
    glossary: dict[str, str] | None = None,
    glossary_field_names: list[str] | None = None,
) -> tuple[list[dict], str]:
    """Recall pass (find all mutations) + fill pass (complete fields per record)."""
    from mcp_extraction.config import settings
    from mcp_extraction.llm.chunking import rolling_chunks

    bounded_text = text[:settings.extraction_text_limit] if settings.extraction_text_limit else text
    table_row_patterns = getattr(context, "_table_row_patterns", None) or None
    chunks = rolling_chunks(bounded_text, settings.extraction_chunk_size, settings.extraction_chunk_overlap, table_row_patterns=table_row_patterns)

    async def _extract_chunk(index: int, chunk: str) -> list[dict]:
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
            for violation in _schema_violations(record, context):
                log.warning(
                    "schema violation at extract chunk=%d paper=%s: %s",
                    index,
                    paper.external_id,
                    violation,
                )
        log.info(
            "agentic extract chunk=%d/%d records=%d paper=%s",
            index + 1,
            len(chunks),
            len(records),
            paper.external_id,
        )
        return records

    chunk_results = await asyncio.gather(*[_extract_chunk(i, c) for i, c in enumerate(chunks)])
    all_records: list[dict] = [r for chunk_records in chunk_results for r in chunk_records]
    derived = derive.apply_post_processors(all_records, context, overwrite=True)
    if derived:
        log.info("agentic extract derived %d field value(s) by rule paper=%s", derived, paper.external_id)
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
    issues = _parse_issues(raw, [f.name for f in context.fields])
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
            if issue["op"] == "delete":
                _keep_duplicate_data(record, issue, by_id)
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


_DUPLICATE_OF = re.compile(
    r"(?:duplicate(?:s)?\s+of|same\s+as|see|copy\s+of|duplicates)\s+(r[0-9]+)",
    re.IGNORECASE,
)


def _keep_duplicate_data(record: dict, issue: dict, by_id: dict) -> None:
    """Before deleting a record as a duplicate, give its data to the record it duplicates.

    The critique names the survivor ("Duplicate of r42") but does not check which copy
    is the richer one. In one run it deleted seven copies that carried the strain and
    kept the seven empty ones. Filling the survivor's gaps first means a wrong choice
    of which copy to keep no longer loses data.
    """
    match = _DUPLICATE_OF.search(str(issue.get("issue") or ""))
    if not match:
        return
    survivor = by_id.get(match.group(1))
    if survivor is None or survivor is record or survivor.get("_deleted"):
        return
    fill_missing_fields(survivor, record)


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


# Notes stamped on records the reviewer failed to cover. They mark a gap in the
# review itself, not a defect in the record, so there is nothing for repair to fix.
REVIEW_UNCOVERED_NOTE = "not covered by any reviewer verdict"
REVIEW_UNPARSEABLE_NOTE = "reviewer response could not be parsed"
REVIEW_GAP_NOTES = (REVIEW_UNCOVERED_NOTE, REVIEW_UNPARSEABLE_NOTE)


def is_review_gap(note: str | None) -> bool:
    """True when a reviewer note records a review failure rather than a record defect."""
    return bool(note) and any(str(note).startswith(n) for n in REVIEW_GAP_NOTES)


def _review_response_status(raw: str) -> str:
    """Classify a review response: ``ok``, ``truncated`` or ``unparseable``.

    A response that only parses after the truncation repair was cut off mid-object.
    ``LLMClient.chat`` retries a length stop only when the content is empty, so a
    partial verdict list reaches the caller looking like a complete answer.
    """
    from mcp_extraction.llm import parsers

    text = parsers.strip_json_fence(parsers.strip_think_block(raw or ""))
    try:
        if isinstance(json.loads(text), dict):
            return "ok"
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        if isinstance(json.loads(parsers.try_repair_truncated_json(text)), dict):
            return "truncated"
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        parsers.parse_json_object(raw or "")
        return "ok"  # a complete object wrapped in prose
    except ValueError:
        return "unparseable"


async def agentic_review(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
    *,
    batch_size: int | None = None,
) -> str:
    """Per-record verdicts (accept/flag/reject) with notes, in bounded batches.

    A single call cannot emit verdicts for the 60+ records a long paper yields, and
    a truncated answer used to leave the unseen records silently accepted. Records
    are reviewed ``batch_size`` at a time, and any record the reviewer did not cover
    is flagged instead of accepted. A well-formed empty verdict list still means
    "nothing to report" and stamps nothing.
    """
    if not records:
        return "no records to review"
    if batch_size is None:
        from mcp_extraction.config import settings

        batch_size = settings.review_batch_size
    batch_size = max(1, int(batch_size))

    verdict_count = flagged = rejected = accepted = uncovered = 0
    batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]
    for number, batch in enumerate(batches, start=1):
        user = prompts.agentic_review_user(context, knowledge, text, batch)
        raw = await client.chat(
            state.run_id,
            messages_from(prompts.AGENTIC_REVIEW_SYSTEM, user),
            max_tokens=8000,
            call_type="agentic_review",
            paper_id=paper.external_id,
            chunk_index=number - 1,
            log_prompts=state.log_prompts,
        )
        status = _review_response_status(raw)
        verdicts = _parse_verdicts(raw)
        for record in batch:
            verdict = verdicts.get(record.get("record_id"))
            if verdict:
                record["_reviewer_verdict"] = verdict["verdict"]
                record["_reviewer_note"] = verdict["note"]
        if status == "unparseable":
            gap_note = REVIEW_UNPARSEABLE_NOTE
        elif status == "truncated" or verdicts:
            gap_note = REVIEW_UNCOVERED_NOTE
        else:
            gap_note = None  # well-formed and empty: the reviewer found nothing to report
        if gap_note:
            for record in batch:
                if record.get("record_id") not in verdicts:
                    record["_reviewer_verdict"] = "flag"
                    record["_reviewer_note"] = gap_note
                    uncovered += 1
            if status != "ok":
                log.warning(
                    "agentic review batch %d/%d paper=%s response %s; "
                    "flagged the records it did not cover",
                    number,
                    len(batches),
                    paper.external_id,
                    status,
                )
        verdict_count += len(verdicts)
        flagged += sum(1 for v in verdicts.values() if v["verdict"] == "flag")
        rejected += sum(1 for v in verdicts.values() if v["verdict"] == "reject")
        accepted += sum(1 for v in verdicts.values() if v["verdict"] == "accept")
    log.info(
        "agentic review done paper=%s batches=%d verdicts=%d accept=%d flag=%d reject=%d "
        "uncovered=%d records=%d",
        paper.external_id,
        len(batches),
        verdict_count,
        accepted,
        flagged,
        rejected,
        uncovered,
        len(records),
    )
    summary = f"review: {verdict_count} verdicts ({flagged} flag, {rejected} reject)"
    if uncovered:
        summary += f", {uncovered} record(s) flagged as not covered"
    return summary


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
