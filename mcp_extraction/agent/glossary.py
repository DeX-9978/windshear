"""Glossary extraction and resolution.

A single LLM call on the full paper text builds a {abbreviation: canonical}
mapping for fields that tend to have canonical values (strains, proteins,
subtypes, numbering schemes). After chunked extraction, a deterministic
resolution step replaces abbreviated values with their canonical forms.

The LLM only records abbreviations explicitly defined in the text. Deterministic
resolution uses exact case-insensitive matching — it never guesses.
"""

from __future__ import annotations

import json

from mcp_extraction.logging_setup import get_logger

log = get_logger("agent.glossary")



def _parse_glossary(raw: str) -> dict[str, str]:
    """Parse a glossary LLM response into a {abbrev: canonical} dict."""
    from mcp_extraction.llm import parsers

    text = parsers.strip_json_fence(parsers.strip_think_block(raw or ""))
    obj: dict | None = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            obj = parsed
    except (json.JSONDecodeError, ValueError):
        pass
    if obj is None:
        try:
            obj = parsers.parse_json_object(raw or "")
        except (ValueError, Exception):
            return {}
    result: dict[str, str] = {}
    for k, v in obj.items():
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
            result[k.strip()] = v.strip()
    return result


async def agentic_glossary(
    client,
    state,
    paper,
    context,
    text: str,
    field_names: list[str],
) -> dict[str, str]:
    """Run a single glossary-extraction LLM call and return the parsed mapping.

    Returns an empty dict on any failure — the caller continues without a glossary.
    """
    from mcp_extraction.agent.prompts import AGENTIC_GLOSSARY_SYSTEM, agentic_glossary_user
    from mcp_extraction.config import settings
    from mcp_extraction.llm.client import messages_from

    try:
        truncated = text[: settings.glossary_text_limit]
        user = agentic_glossary_user(context, truncated, field_names, paper.title or "")
        raw = await client.chat(
            state.run_id,
            messages_from(AGENTIC_GLOSSARY_SYSTEM, user),
            max_tokens=2000,
            call_type="agentic_glossary",
            paper_id=paper.external_id,
            log_prompts=state.log_prompts,
        )
        glossary = _parse_glossary(raw)
        log.info(
            "agentic glossary paper=%s terms=%d fields=%s",
            paper.external_id,
            len(glossary),
            field_names,
        )
        return glossary
    except Exception as exc:  # noqa: BLE001 - fail soft; extraction must continue
        log.warning(
            "agentic glossary failed paper=%s: %s: %s",
            getattr(paper, "external_id", "?"),
            type(exc).__name__,
            exc,
        )
        return {}


def resolve_glossary(
    records: list[dict],
    glossary: dict[str, str],
    field_names: list[str],
) -> int:
    """Replace abbreviated values in records with their canonical forms.

    Only exact case-insensitive matches are replaced. Ambiguous keys (two keys
    that differ only by case but map to different canonicals) are skipped to
    prevent silent corruption. Returns the count of replacements made.
    """
    if not glossary or not field_names:
        return 0

    # Build case-insensitive lookup; mark ambiguous entries so they are skipped.
    ci: dict[str, str | None] = {}
    for key, canonical in glossary.items():
        lower = key.lower()
        existing = ci.get(lower)
        if existing is None:
            ci[lower] = canonical
        elif existing != canonical:
            ci[lower] = None  # ambiguous — different canonicals for the same normalised key

    name_set = set(field_names)
    changed = 0
    for record in records:
        for field in name_set:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                continue
            canonical = ci.get(value.strip().lower())
            if canonical is None:
                continue
            if canonical != value:
                log.info(
                    "glossary resolved field=%s %r -> %r record=%s",
                    field,
                    value,
                    canonical,
                    record.get("record_id", "?"),
                )
                record[field] = canonical
                changed += 1
    return changed


async def agentic_resolve_glossary(
    client,
    state,
    paper,
    context,
    records: list[dict],
    glossary: dict[str, str],
    field_names: list[str],
) -> int:
    """Apply the glossary to extracted records using an LLM judgement call.

    Unlike the deterministic ``resolve_glossary``, the LLM can distinguish a
    canonical short form (HA, H3N2) from a genuine abbreviation (Vic, Perth09)
    even when both appear in the glossary. Returns the number of fields updated.
    Fails soft — returns 0 on any error.
    """
    if not glossary or not field_names or not records:
        return 0
    from mcp_extraction.agent.prompts import AGENTIC_GLOSSARY_RESOLVE_SYSTEM, agentic_glossary_resolve_user
    from mcp_extraction.llm.client import messages_from

    try:
        user = agentic_glossary_resolve_user(context, records, glossary, field_names)
        raw = await client.chat(
            state.run_id,
            messages_from(AGENTIC_GLOSSARY_RESOLVE_SYSTEM, user),
            max_tokens=2000,
            call_type="agentic_glossary_resolve",
            paper_id=paper.external_id,
            log_prompts=state.log_prompts,
        )
        corrections = _parse_corrections(raw)
        by_id = {r.get("record_id"): r for r in records}
        applied = 0
        for c in corrections:
            record_id = c.get("record_id")
            field = c.get("field")
            value = c.get("value")
            if not record_id or not field or value is None:
                continue
            record = by_id.get(record_id)
            if record is None or field not in {f for f in field_names}:
                continue
            old = record.get(field)
            if old == value:
                continue
            log.info(
                "glossary resolve field=%s %r -> %r record=%s",
                field, old, value, record_id,
            )
            record[field] = value
            applied += 1
        if applied:
            log.info(
                "agentic glossary resolve paper=%s applied=%d",
                paper.external_id, applied,
            )
        return applied
    except Exception as exc:  # noqa: BLE001 - fail soft
        log.warning(
            "agentic glossary resolve failed paper=%s: %s: %s",
            getattr(paper, "external_id", "?"),
            type(exc).__name__,
            exc,
        )
        return 0


def _parse_corrections(raw: str) -> list[dict]:
    """Parse a glossary-resolve response into a list of correction dicts."""
    from mcp_extraction.llm import parsers

    text = parsers.strip_json_fence(parsers.strip_think_block(raw or ""))
    obj: dict | None = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            obj = parsed
    except (json.JSONDecodeError, ValueError):
        pass
    if obj is None:
        try:
            obj = parsers.parse_json_object(raw or "")
        except (ValueError, Exception):
            return []
    items = obj.get("corrections") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record_id = item.get("record_id")
        field = item.get("field")
        value = item.get("value")
        if record_id and field and isinstance(value, str):
            result.append({"record_id": str(record_id), "field": str(field), "value": value})
    return result


def get_glossary_field_names(context, domain: str | None) -> list[str]:
    """Return the field names whose values should be glossary-resolved.

    Tries domain-pack glossary_roles first (matched against context fields by
    the same regex patterns used for identity_roles). Falls back to the
    context's identity field names when no pack config is found.
    """
    from mcp_extraction.domain.domains import get_glossary_config, _field_matches

    glossary_roles, role_patterns = get_glossary_config(domain)
    if not glossary_roles:
        return list(context.identity_field_names())

    matched: list[str] = []
    for role in glossary_roles:
        patterns = role_patterns.get(role, [])
        if not patterns:
            continue
        for field in context.fields:
            if field.name not in matched and _field_matches(field.name, patterns):
                matched.append(field.name)
                break

    if not matched:
        return list(context.identity_field_names())
    return matched
