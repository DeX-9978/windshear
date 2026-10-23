from __future__ import annotations

import re

from app.domain.domains import domain_block
from app.engine import prompts
from app.llm import parsers
from app.llm.chunking import rolling_chunks
from app.llm.client import LLMClient, messages_from
from app.logging_setup import get_logger
from app.models import ExtractionContext, Paper
from app.pipeline.state import RunState

PARSE_ERROR_KEY = "_parse_error"

log = get_logger("engine.extract")


def _identity_key(record: dict, identity_fields: list[str]) -> str | None:
    """Composite identity key from the configured identity fields.

    Returns None when ALL identity fields are null (record is unkeyed and kept
    as-is). A partial key (some fields null) still dedupes on the non-null part.
    """
    parts: list[str] = []
    for field in identity_fields:
        value = record.get(field)
        parts.append("" if value is None else str(value).strip().lower())
    if not any(parts):
        return None
    return "|".join(parts)


def _dedupe_records(records: list[dict], identity_fields: list[str]) -> list[dict]:
    seen: set[str] = set()
    result: list[dict] = []
    for record in records:
        key = _identity_key(record, identity_fields)
        if key:
            if key in seen:
                _merge_record_fields(result, identity_fields, key, record)
                continue
            seen.add(key)
        result.append(record)
    return result


def _merge_record_fields(
    existing: list[dict], identity_fields: list[str], key: str, incoming: dict
) -> None:
    """Fill null fields of the matching record from a re-reported duplicate.

    Later chunks often carry metadata (e.g. strain names in a table) for an
    instance an earlier chunk already recorded with nulls; dropping the
    duplicate loses that data.
    """
    for record in existing:
        if _identity_key(record, identity_fields) != key:
            continue
        for field, value in incoming.items():
            if field in identity_fields or field.startswith("_"):
                continue
            if record.get(field) is None and value is not None:
                record[field] = value


async def run_extraction(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    *,
    feedback: str | None = None,
) -> tuple[list[dict] | dict, str | None]:
    """Full extraction pass. Returns (data, raw_response).

    data is a list[dict] for multi-record mode, a dict for single-record mode,
    or a {"_parse_error": True, "_raw_response": ...} marker on parse failure.
    """
    system = prompts.EXTRACT_SYSTEM + domain_block(knowledge)
    limit = state.settings.extraction_text_limit
    log.info(
        "extraction start paper=%s chars=%d limit=%d multi_record=%s feedback=%s",
        paper.external_id,
        len(text),
        limit,
        context.multi_record,
        bool(feedback),
    )
    if len(text) > limit:
        log.info(
            "text exceeds limit; using rolling chunks (size=%d overlap=%d)",
            state.settings.extraction_chunk_size,
            state.settings.extraction_chunk_overlap,
        )
        if context.multi_record:
            return await _rolling_multi(client, state, paper, context, system, text, feedback)
        return await _rolling_single(client, state, paper, context, system, text, feedback)

    if context.multi_record:
        user = prompts.extraction_multi_user(context, knowledge, text, feedback)
        raw = await client.chat(
            state.run_id,
            messages_from(system, user),
            max_tokens=8000,
            call_type="extract",
            paper_id=paper.external_id,
            log_prompts=state.log_prompts,
        )
        records = parsers.parse_json_lines(raw)
        identity_fields = context.identity_field_names()
        before = len(records)
        records = _dedupe_records(records, identity_fields)
        log.info(
            "extraction multi-record paper=%s parsed=%d deduped=%d",
            paper.external_id,
            before,
            len(records),
        )
        return records, raw

    user = prompts.extraction_single_user(context, knowledge, text, feedback)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=8000,
        call_type="extract",
        paper_id=paper.external_id,
        log_prompts=state.log_prompts,
    )
    try:
        record = parsers.parse_json_object(raw)
        log.info("extraction single-record paper=%s fields=%d", paper.external_id, len(record))
        return record, raw
    except ValueError as exc:
        log.warning(
            "extraction response unparseable paper=%s: %s (raw chars=%d)",
            paper.external_id,
            exc,
            len(raw or ""),
        )
        return {PARSE_ERROR_KEY: True, "_raw_response": raw}, raw


async def _rolling_multi(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    system: str,
    text: str,
    feedback: str | None,
) -> tuple[list[dict] | dict, str | None]:
    settings = state.settings
    chunks = rolling_chunks(text, settings.extraction_chunk_size, settings.extraction_chunk_overlap)
    identity_fields = context.identity_field_names()
    found: list[dict] = []
    seen: set[str] = set()
    last_raw: str | None = None
    log.info("rolling multi-record extraction paper=%s chunks=%d", paper.external_id, len(chunks))
    for index, chunk in enumerate(chunks):
        known = [
            _identity_key(r, identity_fields)
            for r in found
            if _identity_key(r, identity_fields) is not None
        ]
        user = prompts.extraction_rolling_multi_user(context, chunk, known, feedback)
        raw = await client.chat(
            state.run_id,
            messages_from(system, user),
            max_tokens=8000,
            call_type="extract",
            paper_id=paper.external_id,
            chunk_index=index,
            log_prompts=state.log_prompts,
        )
        last_raw = raw
        if raw.strip() == parsers.THINK_SENTINEL:
            log.debug("chunk %d/%d returned NO_NEW_RECORDS", index + 1, len(chunks))
            continue
        records = parsers.parse_json_lines(raw)
        added = 0
        for record in records:
            key = _identity_key(record, identity_fields)
            if key:
                if key in seen:
                    _merge_record_fields(found, identity_fields, key, record)
                    continue
                seen.add(key)
            found.append(record)
            added += 1
        log.info(
            "chunk %d/%d paper=%s parsed=%d new=%d total=%d",
            index + 1,
            len(chunks),
            paper.external_id,
            len(records),
            added,
            len(found),
        )
    return found, last_raw


async def _rolling_single(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    system: str,
    text: str,
    feedback: str | None,
) -> tuple[dict, str | None]:
    settings = state.settings
    chunks = rolling_chunks(text, settings.extraction_chunk_size, settings.extraction_chunk_overlap)
    current: dict = {f.name: None for f in context.fields}
    last_raw: str | None = None
    log.info("rolling single-record extraction paper=%s chunks=%d", paper.external_id, len(chunks))
    for index, chunk in enumerate(chunks):
        user = prompts.extraction_rolling_single_user(context, chunk, current, feedback)
        raw = await client.chat(
            state.run_id,
            messages_from(system, user),
            max_tokens=8000,
            call_type="extract",
            paper_id=paper.external_id,
            chunk_index=index,
            log_prompts=state.log_prompts,
        )
        last_raw = raw
        try:
            obj = parsers.parse_json_object(raw)
        except ValueError as exc:
            log.warning(
                "chunk %d/%d unparseable paper=%s: %s",
                index + 1,
                len(chunks),
                paper.external_id,
                exc,
            )
            continue
        filled = 0
        for key, value in obj.items():
            if key in current and value is not None:
                current[key] = value
                filled += 1
        log.info(
            "chunk %d/%d paper=%s filled=%d/%d fields",
            index + 1,
            len(chunks),
            paper.external_id,
            filled,
            len(current),
        )
    return current, last_raw


async def run_targeted_fix(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    field_name: str,
    reason: str,
    anchor: dict | None,
) -> tuple[str | None, str | None]:
    """Re-extract ONE field of ONE record. Returns (value, raw_response)."""
    system = prompts.TARGETED_FIX_SYSTEM + domain_block(knowledge)
    effective_text = text
    limit = state.settings.extraction_text_limit
    if anchor and len(text) > limit:
        effective_text = _most_relevant_chunks(text, anchor, state)
    user = prompts.targeted_fix_user(context, field_name, reason, effective_text, anchor)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=2000,
        call_type="targeted_fix",
        paper_id=paper.external_id,
        field_name=field_name,
        log_prompts=state.log_prompts,
    )
    try:
        obj = parsers.parse_json_object(raw)
    except ValueError as exc:
        log.warning(
            "targeted_fix unparseable paper=%s field=%s: %s",
            paper.external_id,
            field_name,
            exc,
        )
        return None, raw
    value = obj.get(field_name)
    if value is not None and not isinstance(value, str):
        value = str(value)
    log.info(
        "targeted_fix paper=%s field=%s value=%r", paper.external_id, field_name, value
    )
    return value, raw


def _most_relevant_chunks(
    text: str,
    anchor: dict,
    state: RunState,
) -> str:
    """Score chunks by keyword overlap with the anchor values; send the best ones."""
    settings = state.settings
    chunks = rolling_chunks(text, settings.extraction_chunk_size, settings.extraction_chunk_overlap)
    tokens: set[str] = set()
    for value in anchor.values():
        if isinstance(value, str):
            tokens.update(t for t in re.split(r"[^A-Za-z0-9]+", value.lower()) if len(t) > 2)
    if not tokens:
        return chunks[0] if chunks else text[: settings.extraction_chunk_size]

    scored = []
    for index, chunk in enumerate(chunks):
        lowered = chunk.lower()
        score = sum(lowered.count(t) for t in tokens)
        scored.append((score, index, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    budget = settings.extraction_text_limit
    selected: list[str] = []
    used = 0
    for score, _index, chunk in scored:
        if score <= 0 and selected:
            break
        if used + len(chunk) > budget:
            continue
        selected.append(chunk)
        used += len(chunk)
        if used >= budget:
            break
    if not selected:
        return scored[0][2]
    return "\n\n[...]\n\n".join(selected)
