from __future__ import annotations

import json

from app.domain.domains import domain_block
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
    "Every field value must be a clipped JSON string or null — never a list, never a nested object."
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
    identity_field = context.fields[0].name
    known = json.dumps(known_values, ensure_ascii=False)
    parts = [
        "You are extracting from ONE SECTION of a longer paper. This paper may describe MULTIPLE "
        "distinct instances — extract ONE record per distinct instance.",
        f"Already-found {identity_field} values (if this section describes one of these instances "
        f"with MORE detail — e.g. fills a field that is null or empty — re-report that instance in "
        f"full; otherwise do not repeat it): {known}",
        f"If this section has NO new instances, respond with exactly: NO_NEW_RECORDS",
        f"User's end goal: {context.goal}",
        "For each instance, extract these fields:",
        field_lines(context),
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
    '"field_issues" lists ONLY wrong/missing/hallucinated fields with a short reason each; {} if all correct.'
)

CRITIQUE_RETRY_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"confidence": 0.0, "field_issues": {"field_name": "what is wrong with it"}, "critique": "..."}\n'
    '"confidence" is 0.0-1.0 for completeness+accuracy (1.0 fully correct). Put "confidence" and '
    '"field_issues" FIRST.\n'
    '"field_issues" lists ONLY wrong/missing/hallucinated fields with a short reason each; {} if all correct.\n'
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
    'Respond ONLY with: {"verdict": "accept", "notes": "...", "field_issues": {...}}\n'
    '"verdict" is exactly one of: "accept" (usable as-is), "flag" (usable, specific problems a human\n'
    'should see), "reject" (fundamentally wrong — hallucinated records, wrong subject, mostly fabricated).'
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
            '"field_issues" must be keyed by the record\'s 0-based _index as a string ("0", "1", ...) '
            "within this record set."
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
- "targeted_fix": re-extract ONE specific field. args must include {"field": "...", "reason": "..."}
  (and "record_index" for multi-record). Prefer targeted_fix over a full re-extract when
  last_critique.field_issues names specific fields.
- "accept": finalize the current extraction as done. Only choose this once the extraction is
  genuinely complete and supported by the text.
- "reject_paper": abandon this paper entirely (e.g. irrelevant or unfetchable)."""

DECIDE_SHAPE = (
    "Respond ONLY with a single flat JSON object of this exact shape:\n"
    '{"action": "fetch", "args": {}, "reasoning": "..."}\n'
    '"reasoning" must be one short sentence. Do not repeat an action that already failed with no new\n'
    "information — pick a different action instead."
)


def decide_user(
    context: ExtractionContext,
    state_summary: dict,
    hard_rules: list[str],
) -> str:
    parts = [
        f"End goal: {context.goal}",
        "Fields to extract:",
        field_lines(context),
        "Current state:",
        json.dumps(state_summary, ensure_ascii=False, default=str),
        DECIDE_ACTIONS_BLOCK,
    ]
    if hard_rules:
        parts.append("Hard rules:\n" + "\n".join(hard_rules))
    parts.append(DECIDE_SHAPE)
    return "\n".join(parts)
