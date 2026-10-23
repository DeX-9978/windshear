"""Approach B: agentic hub-and-spoke extraction graph.

A single manager LLM picks the next tool from a LEGAL action menu; the caller
executes it, runs deterministic auto-checks (dedupe, schema), and shows the
manager a compact state view. The manager keeps deciding until it chooses
finish or the step budget runs out.

Differences from Approach A (graph.py):
- guard enforces the legal-action menu (invalid action -> one retry, then a
  forced critique);
- structured issues carry record_id + op + evidence instead of free-text
  prefixes;
- repair applies ALL open issues in ONE step (batched set/clear/delete);
- lookup is a code-only tool (search/verify_quote/get_record) with no LLM cost;
- finalize quarantines flagged/unverifiable records instead of dropping them.
"""
from __future__ import annotations

import re
import time

from app.config import settings
from app.engine import prompts
from app.engine.agentic_tools import (
    _identity_key,
    agentic_critique,
    agentic_extract,
    agentic_lookup,
    agentic_repair,
    agentic_review,
)
from app.llm.client import LLMClient, messages_from
from app.logging_setup import get_logger
from app.models import ExtractionContext, Paper, PaperStatus
from app.pipeline.state import RunState

log = get_logger("engine.agentic_graph")

LEGAL_ACTIONS = ("extract", "lookup", "critique", "repair", "review", "finish")

MUTATION_RE = re.compile(r"^[A-Z]\d+[A-Z]$")


class AgenticState:
    """Mutable per-paper state for the agentic loop."""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self.issues: list[dict] = []
        self.last_action: str | None = None
        self.last_result_summary: str | None = None
        self.invalid_action_streak: int = 0
        self.forced_critique: bool = False
        self.steps: int = 0
        self.finished: bool = False
        self.finish_reason: str | None = None
        self.tool_counts: dict[str, int] = {
            "extract": 0,
            "lookup": 0,
            "critique": 0,
            "repair": 0,
            "review": 0,
        }

    def view(self) -> dict:
        """Compact state view shown to the manager LLM."""
        open_issues = [
            {
                "record_id": i.get("record_id"),
                "field": i.get("field"),
                "op": i.get("op"),
                "issue": (i.get("issue") or "")[:160],
            }
            for i in self.issues
        ]
        return {
            "steps_used": self.steps,
            "max_steps": settings.agent_max_steps_per_paper,
            "records_count": len(self.records),
            "records": [_record_view(r) for r in self.records],
            "open_issues": open_issues,
            "open_issue_count": len(self.issues),
            "last_action": self.last_action,
            "last_result_summary": self.last_result_summary,
            "action_counts": dict(self.tool_counts),
            "forced_critique": self.forced_critique,
        }


def _record_view(record: dict) -> dict:
    """One compact entry per record for the manager's state view."""
    view: dict = {"record_id": record.get("record_id")}
    for field in ("mutation", "protein", "Subtype", "Host", "Neutral_AA", "Negative_AA",
                  "Effects", "Interaction", "strain_neutral", "strain_mutant",
                  "strain_neutral_year", "strain_mutant_year"):
        value = record.get(field)
        if isinstance(value, str) and len(value) > 60:
            value = value[:60] + "..."
        view[field] = value
    comments = record.get("Comments")
    if isinstance(comments, str) and len(comments) > 80:
        comments = comments[:80] + "..."
    view["Comments"] = comments
    evidence = record.get("Evidence")
    if isinstance(evidence, str) and len(evidence) > 80:
        evidence = evidence[:80] + "..."
    view["Evidence"] = evidence
    if record.get("_quarantine_reason"):
        view["quarantined"] = True
    return view


def _assign_record_ids(records: list[dict]) -> None:
    """Stable record_id r1..rN by list position; re-stamped after every mutation."""
    for index, record in enumerate(records):
        record["record_id"] = f"r{index + 1}"


def _issue_key(issue: dict) -> tuple:
    return (issue.get("record_id"), issue.get("field"), issue.get("op"))


def _dedupe_issues(issues: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    result: list[dict] = []
    for issue in issues:
        key = _issue_key(issue)
        if key in seen:
            continue
        seen.add(key)
        result.append(issue)
    return result


def _legal_actions(state: AgenticState) -> list[str]:
    """Action menu for the current state.

    extract is only legal before the first extraction or when the record set is
    empty (a failed pass) — afterwards repair/critique handle corrections, so a
    full re-extract cannot silently destroy repaired records.
    """
    actions = ["lookup", "critique", "repair", "review", "finish"]
    if not state.records:
        actions.insert(0, "extract")
    if state.forced_critique:
        actions = ["critique", "finish"]
    return actions


def _parse_decision(raw: str) -> dict | None:
    """Parse the manager's decision JSON; None when unparseable."""
    from app.llm import parsers

    try:
        obj = parsers.parse_json_object(raw)
    except ValueError:
        return None
    action = obj.get("action")
    if not isinstance(action, str):
        return None
    args = obj.get("args")
    if not isinstance(args, dict):
        args = {}
    reasoning = obj.get("reasoning")
    return {
        "action": action.strip().lower(),
        "args": args,
        "reasoning": reasoning if isinstance(reasoning, str) else "",
    }


async def _decide(
    client: LLMClient,
    state: RunState,
    paper: Paper,
    context: ExtractionContext,
    knowledge: str | None,
    agentic: AgenticState,
    legal_actions: list[str],
) -> dict | None:
    system = prompts.AGENTIC_DECIDE_SYSTEM
    user = prompts.agentic_decide_user(context, agentic.view(), legal_actions)
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=1000,
        call_type="agentic_decide",
        paper_id=paper.external_id,
        log_prompts=state.log_prompts,
    )
    decision = _parse_decision(raw)
    if decision is None:
        log.warning(
            "agentic decide unparseable paper=%s raw_chars=%d",
            paper.external_id,
            len(raw or ""),
        )
    return decision


async def run_paper_agentic(
    state: RunState,
    context: ExtractionContext,
    paper: Paper,
    fetch_sem,  # noqa: ANN001 - signature parity with run_paper_agent
) -> tuple[str, list[dict], str | None, int]:
    """Agentic extraction for one paper.

    Returns (status, records, error, steps). Records include accepted ones plus
    quarantined ones (flagged with _quarantine_reason); the dataset writer only
    takes accepted records.
    """
    started = time.monotonic()
    knowledge = state.domain_knowledge
    text = paper.full_text or ""
    agentic = AgenticState()

    if not text:
        return PaperStatus.FAILED.value, [], "no_full_text", state.job_step_count + 0

    client = state.client

    async def run_tool(action: str, args: dict) -> tuple[str, bool]:
        """Execute one tool. Returns (summary, records_changed)."""
        if action == "extract":
            records, summary = await agentic_extract(
                client, state, paper, context, knowledge, text
            )
            agentic.records = records
            _assign_record_ids(agentic.records)
            agentic.tool_counts["extract"] += 1
            return summary, True
        if action == "critique":
            issues, summary = await agentic_critique(
                client, state, paper, context, knowledge, text, agentic.records
            )
            agentic.issues = _dedupe_issues(issues)
            agentic.tool_counts["critique"] += 1
            agentic.forced_critique = False
            return summary, False
        if action == "repair":
            applied, summary = await agentic_repair(
                client, state, paper, context, knowledge, text,
                agentic.records, agentic.issues,
            )
            _assign_record_ids(agentic.records)
            agentic.issues = [i for i in agentic.issues if _issue_key(i) not in applied]
            agentic.tool_counts["repair"] += 1
            return summary, True
        if action == "review":
            summary = await agentic_review(
                client, state, paper, context, knowledge, text, agentic.records
            )
            agentic.tool_counts["review"] += 1
            return summary, False
        if action == "lookup":
            summary = await agentic_lookup(state, paper, text, args, agentic.records)
            agentic.tool_counts["lookup"] += 1
            return summary, False
        return "unknown tool", False

    max_steps = settings.agent_max_steps_per_paper
    while not agentic.finished and agentic.steps < max_steps and not state.cancelled:
        legal = _legal_actions(agentic)
        decision = await _decide(client, state, paper, context, knowledge, agentic, legal)
        agentic.steps += 1

        if decision is None:
            agentic.invalid_action_streak += 1
            agentic.last_action = "invalid"
            agentic.last_result_summary = (
                "decision unparseable; respond with JSON from the LEGAL list"
            )
            if agentic.invalid_action_streak >= 2:
                agentic.forced_critique = True
            continue

        action = decision["action"]
        if action == "finish":
            agentic.finished = True
            agentic.finish_reason = decision.get("reasoning") or "manager chose finish"
            break
        if action not in legal:
            agentic.invalid_action_streak += 1
            agentic.last_action = action
            agentic.last_result_summary = (
                f"action {action!r} is NOT legal now; legal actions: "
                f"{', '.join(legal)}. Pick again."
            )
            if agentic.invalid_action_streak >= 2:
                agentic.forced_critique = True
            continue

        agentic.invalid_action_streak = 0
        try:
            summary, changed = await run_tool(action, decision["args"])
        except Exception as exc:
            log.exception("agentic tool %s failed paper=%s", action, paper.external_id)
            summary = f"tool {action} failed: {type(exc).__name__}: {exc}"
            changed = False
        agentic.last_action = action
        agentic.last_result_summary = summary
        if changed:
            _run_auto_checks(agentic, context)

    if state.cancelled:
        return (
            PaperStatus.FAILED.value,
            [],
            "cancelled",
            state.job_step_count + agentic.steps,
        )
    if not agentic.finished:
        agentic.finish_reason = f"step budget exhausted ({max_steps} steps)"

    _quote_check_records(agentic, text)
    accepted, quarantined = _finalize(agentic)
    log.info(
        "agentic done paper=%s steps=%d tools=%s accepted=%d quarantined=%d reason=%s (%.1fs)",
        paper.external_id,
        agentic.steps,
        agentic.tool_counts,
        len(accepted),
        len(quarantined),
        agentic.finish_reason,
        time.monotonic() - started,
    )
    return (
        PaperStatus.ACCEPTED.value,
        accepted + quarantined,
        None,
        state.job_step_count + agentic.steps,
    )


def _quote_check_records(agentic: AgenticState, text: str) -> None:
    """Stamp records whose mutation is not supported by the source text.

    Mirrors verify.py semantics: mutation-shaped values are checked by
    position-in-text (so legitimately normalized values like Glu327Gly -> E327G
    still pass), other values by loose full-string match. Failures are
    quarantined at finalize, not dropped (GOAL: keep but flag).
    """
    for record in agentic.records:
        mutation = record.get("mutation")
        if not isinstance(mutation, str) or not mutation.strip():
            continue
        stripped = mutation.strip()
        if MUTATION_RE.match(stripped):
            position = re.search(r"\d+", stripped)
            if position and re.search(
                rf"(?<!\d){re.escape(position.group(0))}(?!\d)", text
            ):
                continue
            record["_quote_check"] = (
                f"mutation position {position.group(0) if position else '?'} "
                "not found in source text"
            )
            continue
        from app.engine.agentic_tools import _quote_supported

        if not _quote_supported(stripped, text):
            record["_quote_check"] = "mutation not found in source text"


def _run_auto_checks(agentic: AgenticState, context: ExtractionContext) -> None:
    """Deterministic post-mutation checks: dedupe + schema. Quote verification
    runs at finalize (it needs the full text)."""
    identity_fields = context.identity_field_names()
    seen: set[str] = set()
    kept: list[dict] = []
    dropped_deleted = 0
    for record in agentic.records:
        if record.get("_deleted"):
            dropped_deleted += 1
            continue
        key = _identity_key(record, identity_fields)
        if key:
            if key in seen:
                continue
            seen.add(key)
        kept.append(record)
    if dropped_deleted:
        log.info("agentic auto-check dropped %d deleted record(s)", dropped_deleted)
    if len(kept) != len(agentic.records):
        log.info("agentic auto-dedupe %d -> %d records", len(agentic.records), len(kept))
    agentic.records = kept
    _assign_record_ids(agentic.records)


def _finalize(agentic: AgenticState) -> tuple[list[dict], list[dict]]:
    """Split records into accepted vs quarantined.

    Quarantine: reviewer flag/reject, reviewer error stamp, or a mutation value
    that fails the schema regex. Accepted records are clean and text-supported.
    """
    accepted: list[dict] = []
    quarantined: list[dict] = []
    for record in agentic.records:
        reasons: list[str] = []
        verdict = record.get("_reviewer_verdict")
        if verdict == "flag":
            reasons.append("reviewer flagged: " + str(record.get("_reviewer_note") or ""))
        elif verdict == "reject":
            reasons.append("reviewer rejected: " + str(record.get("_reviewer_note") or ""))
        if record.get("error"):
            reasons.append(str(record["error"]))
        if record.get("_quote_check"):
            reasons.append(str(record["_quote_check"]))
        mutation = record.get("mutation")
        if isinstance(mutation, str) and mutation.strip() and not MUTATION_RE.match(mutation.strip()):
            reasons.append(f"mutation {mutation!r} fails schema ^[A-Z]\\d+[A-Z]$")
        if reasons:
            record["_quarantine_reason"] = "; ".join(reasons)
            quarantined.append(record)
        else:
            accepted.append(record)
    for index, record in enumerate(accepted + quarantined):
        record["record_id"] = f"r{index + 1}"
    return accepted, quarantined
