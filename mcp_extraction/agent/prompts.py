"""Prompt builders for the agentic extraction graph.

Only the AGENTIC_* builders remain: these are the prompts the LangGraph
extraction agent (app/agent/extraction_agent.py) uses. The legacy
single-shot pipeline prompts (extract/critique/review/targeted_fix/decide)
were removed when the strategy switch was dropped.
"""

from __future__ import annotations

import json

from mcp_extraction.domain.domains import extraction_rules_block
from mcp_extraction.models import ExtractionContext


def field_lines(context: ExtractionContext) -> str:
    return "\n".join(f"- {f.name}: {f.description}" for f in context.fields)


def rules_lines(context: ExtractionContext) -> str:
    """Domain extraction rules, injected via a private attribute set by the caller."""
    return extraction_rules_block(getattr(context, "_domain_extraction_rules", None))


AGENTIC_DECIDE_SYSTEM = (
    "You are the manager of a paper-extraction pipeline. One paper, one decision at a time.\n"
    "You pick the next tool from the LEGAL actions listed in the state; the caller executes it,\n"
    "runs automatic checks (quote verification, dedupe, schema), and shows you the updated state.\n"
    "Keep working until the record set is complete and supported by the text, then choose finish."
)

AGENTIC_ACTION_HELP = {
    "extract": (
        '"extract": run a full extraction pass over the source text. REPLACES the current record\n'
        "  set — use when many records are wrong/missing, or when the last repair deleted records\n"
        "  that the text actually supports (records_deleted_last_repair > 0) and you want them\n"
        "  back. args: {}"
    ),
    "lookup": (
        '"lookup": search the source text or verify a quote — code-only, no extraction cost. args:\n'
        '  {"mode": "search", "query": "..."} or {"mode": "verify_quote", "record_id": "rN",\n'
        '  "field": "FieldName"} or {"mode": "get_record", "record_id": "rN"}'
    ),
    "critique": (
        '"critique": a reviewer checks the current records against the source and returns structured\n'
        "  issues (record_id, field, op=set/clear/delete, evidence). args: {}"
    ),
    "repair": (
        '"repair": apply ALL open issues in ONE step — set (re-extract one field from the text),\n'
        "  clear (remove an unsupported value), delete (remove an out-of-scope/duplicate\n"
        "  record). args: {}"
    ),
    "review": (
        '"review": independent fresh-context reviewer gives per-record verdicts\n'
        "(accept/flag/reject). After a post-review re-extract, review is forced by the\n"
        "router and runs automatically. args: {}"
    ),
    "finish": (
        '"finish": finalize the run — verified clean records are accepted; flagged or unverifiable\n'
        "  ones are quarantined with reasons. args: {}"
    ),
}


def agentic_legal_actions_block(legal_actions: list[str]) -> str:
    lines = ["LEGAL actions (choose exactly one of these):"]
    for name in legal_actions:
        lines.append("- " + AGENTIC_ACTION_HELP.get(name, f'"{name}"'))
    return "\n".join(lines)


AGENTIC_DECIDE_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"action": "<one legal action>", "args": {}, "reasoning": "one short sentence"}\n'
    "Rules:\n"
    "- Choose ONLY an action from the LEGAL list; anything else is rejected.\n"
    "- A wrong or unsupported value -> repair (clear/delete), NOT a full re-extract.\n"
    "- If records_deleted_last_repair > 0, the last repair deleted record(s); if the text\n"
    "  still supports them, choose extract to rebuild the record set. Note: a rebuild after\n"
    "  review triggers a mandatory second review before finish.\n"
    "- A value the text does not state stays null — never guess.\n"
    "- Do not repeat an action that returned the same result twice; pick a different tool.\n"
    "- Choose finish once records are complete and every open issue is either resolved or\n"
    "  legitimately unresolvable (the text does not state the value)."
)


def agentic_decide_user(
    context: ExtractionContext,
    view: dict,
    legal_actions: list[str],
) -> str:
    parts = [
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        rules_lines(context),
        "Current state:",
        json.dumps(view, ensure_ascii=False, default=str),
        agentic_legal_actions_block(legal_actions),
        AGENTIC_DECIDE_SHAPE,
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------- agentic tools

AGENTIC_EXTRACT_SYSTEM = (
    "You extract structured information from scientific paper text about the goal below.\n"
    "Work in two passes within one response: first recall every relevant instance mentioned\n"
    "anywhere in the text (including tables, footnotes and figure legends), then fill in all\n"
    "fields you can support from the text. Never invent values — an unstated field stays null."
)

AGENTIC_EXTRACT_SHAPE = (
    "Respond in JSON Lines format: one flat JSON object per line, and nothing else on that line. Do NOT\n"
    "wrap the objects in a JSON array — no surrounding [ ] brackets, no commas between lines. Each line\n"
    'must be an independently valid JSON object shaped like: {"Field1": "...", ...}\n'
    "(one line per instance found; a single instance = a single line).\n"
    "Every field value must be a clipped JSON string or null — never a list, never a nested object.\n"
    "Instance conventions:\n"
    "- ONE record per (instance x context) pair. When the text reports the same instance in several\n"
    "  contexts (e.g. one mutation tested against several strains), emit one record per pair and\n"
    "  duplicate the shared fields.\n"
    "- Data in tables, table footnotes and figure legends counts. When a narrative sentence and a\n"
    "  table disagree, prefer the table value and note the conflict in a free-text field if one exists.\n"
    "- Never invent values: if the text does not state a field, use null. A null is always better\n"
    "  than a guess."
)


def agentic_extract_user(
    context: ExtractionContext,
    knowledge: str | None,
    chunk: str,
    paper_title: str,
) -> str:
    parts = [
        f"Paper title: {paper_title}",
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        rules_lines(context),
    ]
    if knowledge:
        parts.append("Domain knowledge:\n" + knowledge)
    parts.append("Source text:\n" + chunk)
    parts.append(AGENTIC_EXTRACT_SHAPE)
    return "\n".join(parts)


AGENTIC_CRITIQUE_SYSTEM = (
    "You are a meticulous reviewer. You get the source text and the current extracted records\n"
    "(each with a record_id). Find every problem: values the text does not support, wrong values,\n"
    "schema violations, duplicates, out-of-scope records, missing fields the text clearly states.\n"
    "Report each problem as a structured issue with the exact fix operation."
)

AGENTIC_CRITIQUE_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"issues": [{"record_id": "rN", "field": "FieldName", "op": "set|clear|delete",\n'
    '  "issue": "what is wrong", "evidence": "short verbatim quote from the text",\n'
    '  "value": "correct value for set ops, otherwise null"}]}\n'
    "Rules:\n"
    "- op=set: the text states the correct value; give it in value.\n"
    "- op=clear: the current value is not supported by the text; it must become null.\n"
    "- op=delete: the whole record is out of scope, a duplicate, or fabricated. The evidence\n"
    "  must be a quote that DIRECTLY establishes this (e.g. the paper only cites the finding\n"
    "  from another study and never tests it here) — a quote merely describing the finding is\n"
    "  not enough to delete a record.\n"
    "- field must be one of the extracted field names (use mutation for delete).\n"
    "- evidence must be a verbatim quote from the source text.\n"
    "- If the records are clean, respond with an empty issues list."
)


def agentic_critique_user(
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
) -> str:
    parts = [
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        rules_lines(context),
    ]
    if knowledge:
        parts.append("Domain knowledge:\n" + knowledge)
    parts.append("Current records:")
    parts.append(json.dumps(records, ensure_ascii=False, default=str))
    parts.append("Source text:\n" + text)
    parts.append(AGENTIC_CRITIQUE_SHAPE)
    return "\n".join(parts)


AGENTIC_REPAIR_SYSTEM = (
    "You apply reviewer issues to extraction records. For each issue you either apply the fix\n"
    "(re-extracting the field value from the source text when op=set) or skip it with a reason.\n"
    "Never invent values: if the text does not state the value, skip with reason instead of guessing."
)

AGENTIC_REPAIR_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"fixes": [{"record_id": "rN", "field": "FieldName", "op": "set|clear|delete",\n'
    '  "status": "applied|skipped", "value": "new value for set ops, otherwise null",\n'
    '  "reason": "one short sentence"}]}\n'
    "Rules:\n"
    "- One fix entry per issue, same record_id/field/op.\n"
    "- op=set: only when the source text states the value; copy it exactly.\n"
    "- op=clear/delete: status=applied unless the issue is wrong.\n"
    "- If the text does not state the value for a set, status=skipped with the reason."
)


def agentic_repair_user(
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
    issues: list[dict],
) -> str:
    parts = [
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        rules_lines(context),
    ]
    if knowledge:
        parts.append("Domain knowledge:\n" + knowledge)
    parts.append("Open issues to apply:")
    parts.append(json.dumps(issues, ensure_ascii=False, default=str))
    parts.append("Current records:")
    parts.append(json.dumps(records, ensure_ascii=False, default=str))
    parts.append("Source text:\n" + text)
    parts.append(AGENTIC_REPAIR_SHAPE)
    return "\n".join(parts)


AGENTIC_GLOSSARY_SYSTEM = (
    "You are a terminology specialist reading a scientific paper. Your task is to build a\n"
    "glossary of abbreviated or shorthand names the paper introduces for canonical entities:\n"
    "virus strains, proteins, subtypes, serotypes, numbering schemes, and similar domain\n"
    "identifiers. Record each abbreviation exactly as the paper uses it, paired with the\n"
    "full canonical form exactly as the paper states it. Return only the JSON object."
)

AGENTIC_GLOSSARY_SHAPE = (
    'Respond ONLY with a single flat JSON object: {"abbreviated_form": "canonical_form", ...}\n'
    "Rules:\n"
    "- Include only terms where the paper explicitly equates the short form with a full form\n"
    '  (e.g. "A/Victoria/361/2011 (Vic)" → {"Vic": "A/Victoria/361/2011"}).\n'
    "- Do not map a term onto itself; do not invent mappings the paper does not state.\n"
    "- If the paper uses no relevant abbreviations, return an empty object: {}\n"
    "- Both keys and values must be plain strings."
)


def agentic_glossary_user(
    context: ExtractionContext,
    text: str,
    glossary_field_names: list[str],
    paper_title: str,
) -> str:
    name_set = set(glossary_field_names)
    targeted = [f"- {f.name}: {f.description}" for f in context.fields if f.name in name_set]
    parts = [
        f"Paper title: {paper_title}",
        "Fields that may contain abbreviated values:",
        "\n".join(targeted) if targeted else "(none specified)",
        rules_lines(context),
        "Source text:\n" + text,
        AGENTIC_GLOSSARY_SHAPE,
    ]
    return "\n".join(parts)


AGENTIC_GLOSSARY_RESOLVE_SYSTEM = (
    "You apply a glossary of abbreviations to extracted records. For each record, check whether\n"
    "any of the specified field values is an abbreviated shorthand that the glossary defines.\n"
    "Use judgment: only flag a value for replacement when it is clearly a shorthand (e.g. a\n"
    "nickname like 'Vic' for 'A/Victoria/361/2011'). Never expand a value that already looks\n"
    "canonical — if a value appears in the glossary both as a key and as a value, leave it alone.\n"
    "Return only corrections where you are confident the current value is the abbreviated form."
)

AGENTIC_GLOSSARY_RESOLVE_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"corrections": [{"record_id": "rN", "field": "FieldName", "value": "canonical_form"}]}\n'
    "Rules:\n"
    "- Include only records and fields where the current value is an abbreviated shorthand.\n"
    "- The value must be the canonical form from the glossary — copy it exactly.\n"
    "- If no values need expanding, return an empty corrections list: {\"corrections\": []}"
)


def agentic_glossary_resolve_user(
    context: ExtractionContext,
    records: list[dict],
    glossary: dict,
    glossary_field_names: list[str],
) -> str:
    import json as _json

    name_set = set(glossary_field_names)
    compact = [
        {"record_id": r.get("record_id"), **{f: r.get(f) for f in name_set if r.get(f) not in (None, "")}}
        for r in records
    ]
    parts = [
        f"End goal: {context.goal}",
        "Glossary (abbreviated_form → canonical_form):",
        _json.dumps(glossary, ensure_ascii=False),
        "Fields being checked: " + ", ".join(glossary_field_names),
        "Records (only the relevant fields shown):",
        _json.dumps(compact, ensure_ascii=False),
        AGENTIC_GLOSSARY_RESOLVE_SHAPE,
    ]
    return "\n".join(parts)


AGENTIC_REVIEW_SYSTEM = (
    "You are an independent reviewer with fresh eyes. You get the source text and extracted\n"
    "records (each with a record_id). Judge each record on its own merits: is every non-null\n"
    "value supported by the text, is the record in scope, is it a duplicate?\n"
    "Do not fix records — only judge them."
)

AGENTIC_REVIEW_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"verdicts": [{"record_id": "rN", "verdict": "accept|flag|reject",\n'
    '  "note": "one short sentence"}]}\n'
    "Rules:\n"
    "- accept: every value is text-supported and the record is in scope.\n"
    "- flag: mostly right but has a specific concern (name it in note).\n"
    "- reject: fabricated, out of scope, or a duplicate.\n"
    "- One verdict per record_id."
)


def agentic_review_user(
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    records: list[dict],
) -> str:
    parts = [
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        rules_lines(context),
    ]
    if knowledge:
        parts.append("Domain knowledge:\n" + knowledge)
    parts.append("Records to review:")
    parts.append(json.dumps(records, ensure_ascii=False, default=str))
    parts.append("Source text:\n" + text)
    parts.append(AGENTIC_REVIEW_SHAPE)
    return "\n".join(parts)
