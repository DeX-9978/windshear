from __future__ import annotations

import json

from app.domain.domains import domain_block, extraction_rules_block
from app.models import ExtractionContext

DECIDE_ACTIONS = {
    "fetch",
    "extract",
    "critique",
    "targeted_fix",
    "accept",
    "reject_paper",
}


def field_lines(context: ExtractionContext) -> str:
    return "\n".join(f"- {f.name}: {f.description}" for f in context.fields)


def rules_lines(context: ExtractionContext) -> str:
    """Domain extraction rules, injected via a private attribute set by the caller."""
    return extraction_rules_block(getattr(context, "_domain_extraction_rules", None))


def feedback_line(feedback: str | None) -> str:
    if not feedback:
        return ""
    return f"Previous attempt had issues — fix them:\n{feedback}"


# ---------------------------------------------------------------- extraction

EXTRACT_SYSTEM = "You extract structured information from scientific paper text."

EXTRACT_SINGLE_SHAPE = (
    'Respond ONLY with a single flat JSON object of this exact shape (use null if a field isn\'t found):\n'
    '{"Field1": "...", "Field2": "..."}\n'
    "Every value must be a plain JSON string or null — never a list, never a nested object."
)

EXTRACT_MULTI_SHAPE = (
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


def extraction_single_user(
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    feedback: str | None = None,
) -> str:
    parts = [
        f"User's end goal: {context.goal}",
        "Extract the following fields:",
        field_lines(context),
        rules_lines(context),
        EXTRACT_SINGLE_SHAPE,
    ]
    if feedback:
        parts.append(feedback_line(feedback))
    parts.append(f"\nPAPER TEXT:\n{text}")
    return "\n".join(parts)


def extraction_multi_user(
    context: ExtractionContext,
    knowledge: str | None,
    text: str,
    feedback: str | None = None,
) -> str:
    parts = [
        "This paper may describe MULTIPLE distinct instances of what you're extracting — extract ONE "
        "record per distinct instance, not just the first one you find. If no instances are present, "
        "DO NOT create a fake record.",
        f"User's end goal: {context.goal}",
        "For each instance, extract these fields:",
        field_lines(context),
        rules_lines(context),
        EXTRACT_MULTI_SHAPE,
    ]
    if feedback:
        parts.append(feedback_line(feedback))
    parts.append(f"\nPAPER TEXT:\n{text}")
    return "\n".join(parts)


def extraction_rolling_multi_user(
    context: ExtractionContext,
    text: str,
    known_values: list,
    feedback: str | None = None,
) -> str:
    identity_fields = context.identity_field_names()
    known = json.dumps(known_values, ensure_ascii=False)
    parts = [
        "You are extracting from ONE SECTION of a longer paper. This paper may describe MULTIPLE "
        "distinct instances — extract ONE record per distinct instance.",
        f"Already-found instance keys (composite {identity_fields} values, '|' = field separator; if "
        f"this section describes one of these instances with MORE detail — e.g. fills a field that is "
        f"null or empty — re-report that instance in full; otherwise do not repeat it): {known}",
        f"If this section has NO new instances, respond with exactly: NO_NEW_RECORDS",
        f"User's end goal: {context.goal}",
        "For each instance, extract these fields:",
        field_lines(context),
        rules_lines(context),
        EXTRACT_MULTI_SHAPE,
    ]
    if feedback:
        parts.append(feedback_line(feedback))
    parts.append(f"\nSECTION TEXT:\n{text}")
    return "\n".join(parts)


def extraction_rolling_single_user(
    context: ExtractionContext,
    text: str,
    current: dict,
    feedback: str | None = None,
) -> str:
    parts = [
        "You are extracting from ONE SECTION of a longer paper.",
        f"Already extracted so far (null = not yet found): {json.dumps(current, ensure_ascii=False)}. "
        "Repeat unchanged values; fill nulls; only overwrite when this section is clearly more "
        "specific/correct.",
        f"User's end goal: {context.goal}",
        "Extract the following fields:",
        field_lines(context),
        EXTRACT_SINGLE_SHAPE,
    ]
    if feedback:
        parts.append(feedback_line(feedback))
    parts.append(f"\nSECTION TEXT:\n{text}")
    return "\n".join(parts)


# ---------------------------------------------------------------- critique

CRITIQUE_SYSTEM = (
    "You are critiquing a previous extraction attempt against the full source text."
)

CRITIQUE_SINGLE_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"critique": "...", "confidence": 0.0, "field_issues": {"field_name": "what is wrong with it"}}\n'
    '"critique" is 1-3 sentences. "confidence" is 0.0-1.0 for completeness+accuracy (1.0 fully correct).\n'
    '"field_issues" lists ONLY wrong/missing/hallucinated fields with a short reason each; {} if all correct.\n'
    "Prefix each issue with the fix it implies:\n"
    '- "[set] <field> should be <value> because ..." — the text supports a specific correct value.\n'
    '- "[clear] <field> is not supported by the text" — the value looks hallucinated/unsupported; it '
    "should be removed (set to null), not replaced.\n"
    '- "[delete_record] this record is out of scope / duplicated / fabricated" — the whole record '
    "should be removed.\n"
    '- "[note] ..." — an observation that needs no direct fix (e.g. a field is legitimately null).\n'
    "Choose [set] only when you can point to the supporting text; otherwise prefer [clear]."
)

CRITIQUE_RETRY_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"confidence": 0.0, "field_issues": {"field_name": "what is wrong with it"}, "critique": "..."}\n'
    '"confidence" is 0.0-1.0 for completeness+accuracy (1.0 fully correct). Put "confidence" and '
    '"field_issues" FIRST.\n'
    '"field_issues" lists ONLY wrong/missing/hallucinated fields with a short reason each; {} if all correct.\n'
    "Prefix each issue with [set]/[clear]/[delete_record]/[note] as described above.\n"
    '"critique" is 1-3 sentences.'
)


def critique_user(
    context: ExtractionContext,
    extracted,
    text: str,
    multi: bool,
    retry: bool = False,
) -> str:
    shape = CRITIQUE_RETRY_SHAPE if retry else CRITIQUE_SINGLE_SHAPE
    parts = [
        f"User's end goal: {context.goal}",
        "The extraction was meant to capture:",
        field_lines(context),
        rules_lines(context),
        "Check for: missed information present in the text, hallucinated values not supported by the "
        "text, incomplete or vague answers, and any value that violates the field descriptions above.",
    ]
    if multi:
        numbered = [
            {"_index": i, **{k: v for k, v in r.items() if not str(k).startswith("_")}}
            for i, r in enumerate(extracted)
        ]
        parts.append(
            "The extraction consists of multiple records, each labeled with its 0-based _index:\n"
            + json.dumps(numbered, ensure_ascii=False, indent=2)
        )
        parts.append(
            '"field_issues" must be keyed by the record\'s 0-based _index as a string ("0", "2", ...); '
            "when an issue concerns ONE field of that record, name the field inside the issue text "
            '(e.g. "[set] Host should be \'A/Perth/16/2009\' because ..."). '
            "confidence covers the whole record set."
        )
    else:
        parts.append(
            "The extraction is a single record:\n"
            + json.dumps(extracted, ensure_ascii=False, indent=2)
        )
    parts.append(shape)
    parts.append(f"\nFULL SOURCE TEXT:\n{text}")
    return "\n".join(parts)


# ---------------------------------------------------------------- reviewer

REVIEWER_SYSTEM = (
    "You are the final reviewer for a completed extraction. The extraction/critique loop has already\n"
    "finished — you cannot send it back for more work. Give a final verdict on the record set below,\n"
    "judged against the full source text."
)

REVIEWER_SHAPE = (
    'Respond ONLY with a single flat JSON object of this exact shape:\n'
    '{"verdicts": [{"index": 0, "verdict": "accept", "note": "...", "issues": ["..."]}, ...]}\n'
    'Give ONE entry per record, using its 0-based "index". "verdict" is exactly one of: "accept"\n'
    '(usable as-is), "flag" (usable, specific problems a human should see), "reject" (fundamentally\n'
    'wrong — hallucinated, out of scope, or fabricated). "issues" lists short problem strings for\n'
    'flagged/rejected records; prefix them with [set]/[clear]/[delete_record]/[note] when a specific\n'
    'fix applies. Omit records that are fine.'
)


def reviewer_user(
    context: ExtractionContext,
    records: list[dict],
    text: str,
    multi: bool,
) -> str:
    parts = [
        f"User's end goal: {context.goal}",
        "The records were meant to capture:",
        field_lines(context),
        rules_lines(context),
        "Judge the record set as a whole: are the records real instances from the text (not hallucinated "
        "or duplicated), are the values supported by the text, is anything important missing?",
    ]
    if multi:
        numbered = [
            {"_index": i, **{k: v for k, v in r.items() if not str(k).startswith("_")}}
            for i, r in enumerate(records)
        ]
        parts.append(
            "Record set, each labeled with its 0-based _index:\n"
            + json.dumps(numbered, ensure_ascii=False, indent=2)
        )
        parts.append(
            'Return one verdict per record via the "verdicts" array, keyed by the record\'s 0-based\n'
            '_index within this record set ("index": 0, 1, ...).'
        )
    else:
        parts.append(
            "Record:\n" + json.dumps(records[0] if records else {}, ensure_ascii=False, indent=2)
        )
    parts.append(REVIEWER_SHAPE)
    parts.append(f"\nFULL SOURCE TEXT:\n{text}")
    return "\n".join(parts)


# ---------------------------------------------------------------- targeted fix

TARGETED_FIX_SYSTEM = "You extract structured information from scientific paper text."


def targeted_fix_user(
    context: ExtractionContext,
    field_name: str,
    reason: str,
    text: str,
    anchor: dict | None = None,
) -> str:
    target_lines = "\n".join(
        f"- {f.name}: {f.description}"
        for f in context.fields
        if f.name == field_name
    )
    parts = []
    rules = rules_lines(context)
    if rules:
        parts.append(rules.strip())
    if anchor:
        anchor_lines = "\n".join(f"- {k}: {v}" for k, v in anchor.items())
        parts.append(
            "The source text describes multiple distinct instances. You previously extracted one specific\n"
            "instance, identified by these already-confirmed fields:\n"
            f"{anchor_lines}"
        )
        parts.append(
            f"Only the following field(s) of THAT SAME instance need to be re-extracted:\n{target_lines}"
        )
    else:
        parts.append(
            f"Only the following field(s) need to be re-extracted:\n{target_lines}"
        )
    parts.append(f"Why they need fixing: {reason}")
    parts.append(
        "Re-read the relevant part of the text carefully before answering. If the text genuinely does "
        "not state a value, respond with null — do not guess."
    )
    parts.append(
        'Respond ONLY with a single flat JSON object shaped like {"Field": "..."} (null if not found).'
    )
    parts.append(f"\nPAPER TEXT:\n{text}")
    return "\n".join(parts)


# ---------------------------------------------------------------- decide

DECIDE_SYSTEM = (
    "You are autonomously extracting structured data from ONE scientific paper, one decision at a time.\n"
    "You choose the next action; the caller executes it and shows you the updated state, then asks you\n"
    "to decide again — repeat until you accept the result or run out of steps."
)

DECIDE_ACTIONS_BLOCK = """Available actions:
- "fetch": fetch this paper's full text (do this first if has_full_text is false).
- "extract": run a full extraction pass over the fetched text.
- "critique": have a reviewer check the current extraction against the source text.
- "targeted_fix": repair ONE specific field or record. args must include:
    {"field": "...", "reason": "...", "record_index": N, "mode": "set"|"clear"|"delete_record"}
    - mode "set" (default): re-extract the field from the text (an LLM call).
    - mode "clear": remove an unsupported/hallucinated value (direct edit, no LLM call).
    - mode "delete_record": remove an entire out-of-scope/duplicated/fabricated record
      (direct edit, no LLM call; requires record_index).
  Prefer targeted_fix over a full re-extract when last_critique.field_issues names specific
  fields. The issue_action_menu in the state tells you exactly which mode each issue needs.
- "accept": finalize the current extraction as done. Only choose this once the extraction is
  genuinely complete and supported by the text.
- "reject_paper": abandon this paper entirely (e.g. irrelevant or unfetchable).

Repair vocabulary:
- Wrong value with a known correct value -> targeted_fix mode=set.
- Value not supported by the text (hallucinated) -> targeted_fix mode=clear, NOT re-extract.
- Whole record wrong/out of scope -> targeted_fix mode=delete_record, NOT re-extract.
- Many fields wrong across many records -> extract (full re-extraction) instead."""

DECIDE_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"action": "fetch", "args": {}, "reasoning": "..."}\n'
    '"reasoning" must be one short sentence. Do not repeat an action that already failed with no new\n'
    "information — pick a different action instead. When the state includes an issue_action_menu,\n"
    "follow it: each menu entry names the exact action+args that resolves that issue."
)


def decide_user(
    context: ExtractionContext,
    state_summary: dict,
    hard_rules: list[str],
) -> str:
    valid_fields = ", ".join(f.name for f in context.fields)
    parts = [
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        rules_lines(context),
        f"targeted_fix field must be ONE of: {valid_fields} — never 'all', 'record', "
        "or any other name.",
        "Current state:",
        json.dumps(state_summary, ensure_ascii=False, default=str),
        DECIDE_ACTIONS_BLOCK,
    ]
    if hard_rules:
        parts.append("Hard rules:\n" + "\n".join(hard_rules))
    parts.append(DECIDE_SHAPE)
    return "\n".join(parts)


# ---------------------------------------------------------------- agentic decide (Approach B)

AGENTIC_DECIDE_SYSTEM = (
    "You are the manager of a paper-extraction pipeline. One paper, one decision at a time.\n"
    "You pick the next tool from the LEGAL actions listed in the state; the caller executes it,\n"
    "runs automatic checks (quote verification, dedupe, schema), and shows you the updated state.\n"
    "Keep working until the record set is complete and supported by the text, then choose finish."
)

AGENTIC_ACTION_HELP = {
    "extract": (
        '"extract": run a full extraction pass over the source text. REPLACES the current record\n'
        "  set — use only when many records are wrong/missing, not for one bad field. args: {}"
    ),
    "lookup": (
        '"lookup": search the source text or verify a quote — code-only, no extraction cost. args:\n'
        '  {"mode": "search", "query": "..."} or {"mode": "verify_quote", "record_id": "rN",\n'
        '  "field": "FieldName"} or {"mode": "get_record", "record_id": "rN"}'
    ),
    "critique": (
        '"critique": a reviewer checks the current records against the source and returns structured\n'
        "  issues (record_id, field, op=set/clear/delete/note, evidence). args: {}"
    ),
    "repair": (
        '"repair": apply ALL open issues in ONE step — set (re-extract one field from the text),\n'
        "  clear (remove an unsupported value), delete (remove an out-of-scope/duplicate\n"
        "  record). args: {}"
    ),
    "review": (
        '"review": independent fresh-context reviewer gives per-record verdicts\n'
        "(accept/flag/reject). args: {}"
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


# ---------------------------------------------------------------- agentic tools (Approach B)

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
    "- op=delete: the whole record is out of scope, a duplicate, or fabricated.\n"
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

