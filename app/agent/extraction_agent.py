"""LangGraph implementation of the agentic extraction loop.

Replaces the hand-written while loop with a bounded StateGraph:

    START -> decide -> route_after_decide
        halt (cancelled / budget) or action == "finish" -> finalize -> END
        invalid / unparseable decision -> decide (streak + forced critique)
        action == "review" (first time) -> review_repair -> decide
        valid action -> tool_execute -> decide

The graph state is a plain TypedDict (no parent-state coupling). Shared
runtime objects (client, RunState, paper, context, ...) live in a context
holder attached to the compiled graph: mutate the holder dict, never
reassign it.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from app.agent import agent_tools, prompts
from app.llm.client import LLMClient, messages_from
from app.models import ExtractionContext, Paper, PaperStatus
from app.pipeline import persistence
from app.pipeline.state import RunState
from app.logging_setup import get_logger, log_preview

log = get_logger("agent.extraction_agent")

MUTATION_RE = re.compile(r"^[A-Z]\d+[A-Z]$")

# step_type values written to the agent_steps table / emitter events.
_STEP_DECIDE = "decide"
_STEP_TOOL = "tool"
_STEP_REVIEW_REPAIR = "review_repair"


class AgenticGraphState(TypedDict, total=False):
    """Per-paper graph state. Plain dict; no parent-state coupling."""

    records: list[dict]
    issues: list[dict]
    last_action: str
    last_result_summary: str
    invalid_action_streak: int
    forced_critique: bool
    steps: int
    halt: str | None  # None | "finish" | "budget" | "cancelled"
    finish_reason: str | None
    tool_counts: dict[str, int]
    decision: dict | None  # {"action", "args", "reasoning"} | None
    review_repair_used: bool
    pre_repair_snapshot: list[dict] | None
    repair_stalls: int
    records_deleted_last_repair: int
    accepted: list[dict]
    quarantined: list[dict]


@dataclass
class AgenticCtx:
    """Runtime objects shared by all nodes of one paper's graph run."""

    client: LLMClient
    run_state: RunState
    paper: Paper
    context: ExtractionContext
    knowledge: str | None
    text: str
    fetch_sem: Any = None  # kept for call-site parity; unused


# --------------------------------------------------------------------------- helpers


def _record_view(record: dict) -> dict:
    """Compact per-record view for the LLM state dump."""
    def trunc(value: Any, limit: int) -> str:
        text = "" if value is None else str(value)
        return text if len(text) <= limit else text[:limit] + "..."

    view = {
        "record_id": record.get("record_id"),
        "mutation": trunc(record.get("mutation"), 60),
        "protein": trunc(record.get("protein"), 60),
        "Subtype": trunc(record.get("Subtype"), 60),
        "Host": trunc(record.get("Host"), 60),
        "Neutral_AA": trunc(record.get("Neutral_AA"), 60),
        "Negative_AA": trunc(record.get("Negative_AA"), 60),
        "Effects": trunc(record.get("Effects"), 60),
        "Interaction": trunc(record.get("Interaction"), 60),
        "strain_neutral": trunc(record.get("strain_neutral"), 60),
        "strain_mutant": trunc(record.get("strain_mutant"), 60),
        "strain_neutral_year": trunc(record.get("strain_neutral_year"), 60),
        "strain_mutant_year": trunc(record.get("strain_mutant_year"), 60),
        "Comments": trunc(record.get("Comments"), 80),
        "Evidence": trunc(record.get("Evidence"), 80),
    }
    if record.get("_quarantine_reason"):
        view["quarantined"] = True
    return view


def _assign_record_ids(records: list[dict]) -> None:
    """Stamp r1..rN in list order."""
    for index, record in enumerate(records, start=1):
        record["record_id"] = f"r{index}"


def _record_is_empty(record: dict) -> bool:
    """True when no domain field carries a value.

    Ignores private keys (_chunk_index, _deleted, ...), record_id, and error:
    a record with only an error message and no extracted data is still empty.
    """
    for name, value in record.items():
        if name.startswith("_") or name in ("record_id", "error"):
            continue
        if isinstance(value, str):
            if value.strip():
                return False
        elif value is not None:
            return False
    return True


def _issue_key(issue: dict) -> tuple:
    return (issue.get("record_id"), issue.get("field"), issue.get("op"))


def _dedupe_issues(issues: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    unique: list[dict] = []
    for issue in issues:
        key = _issue_key(issue)
        if key in seen:
            continue
        seen.add(key)
        unique.append(issue)
    return unique


def _drop_unsupported_deletes(issues: list[dict], text: str) -> tuple[list[dict], int]:
    """Drop op=delete issues whose evidence is not a verbatim quote from the text.

    A delete removes a whole record, so its evidence must come from the source
    text itself; a quote lifted from a cited study's description does not
    qualify as proof that the record is out of scope.
    """
    from app.agent.agent_tools import _quote_supported

    kept: list[dict] = []
    dropped = 0
    for issue in issues:
        if issue.get("op") == "delete" and not _quote_supported(
            issue.get("evidence") or "", text
        ):
            dropped += 1
            log.info(
                "agentic critique dropped delete issue record=%s field=%s:"
                " evidence not verbatim in source text",
                issue.get("record_id"),
                issue.get("field"),
            )
            continue
        kept.append(issue)
    return kept, dropped


def _legal_actions(state: AgenticGraphState) -> list[str]:
    if state.get("forced_critique"):
        return ["critique", "finish"]
    actions = ["lookup", "critique", "repair", "review", "finish"]
    if not state.get("records") or state.get("records_deleted_last_repair"):
        actions.insert(0, "extract")
    if state.get("review_repair_used"):
        actions.remove("review")
    return actions


def _parse_decision(raw: str) -> dict | None:
    from app.llm import parsers

    try:
        obj = parsers.parse_json_object(raw)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    if not isinstance(action, str):
        return None
    args = obj.get("args")
    if not isinstance(args, dict):
        args = {}
    reasoning = obj.get("reasoning")
    if not isinstance(reasoning, str):
        reasoning = ""
    return {
        "action": action.strip().lower(),
        "args": args,
        "reasoning": reasoning,
    }


def _view(state: AgenticGraphState, context: ExtractionContext, max_steps: int) -> dict:
    records = state.get("records") or []
    issues = state.get("issues") or []
    tool_counts = state.get("tool_counts") or {}
    return {
        "steps_used": state.get("steps", 0),
        "max_steps": max_steps,
        "records_count": len(records),
        "records": [_record_view(r) for r in records],
        "open_issues": [
            {
                "record_id": i.get("record_id"),
                "field": i.get("field"),
                "op": i.get("op"),
                "issue": (i.get("issue") or "")[:160],
            }
            for i in issues
        ],
        "open_issue_count": len(issues),
        "last_action": state.get("last_action"),
        "last_result_summary": state.get("last_result_summary"),
        "action_counts": dict(tool_counts),
        "forced_critique": state.get("forced_critique", False),
        "records_deleted_last_repair": state.get("records_deleted_last_repair", 0),
    }


def _quote_check_records(records: list[dict], text: str) -> None:
    """Stamp _quote_check on records whose mutation is not in the source text."""
    for record in records:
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
                f"mutation position {position.group(0) if position else '?'}"
                " not found in source text"
            )
        else:
            from app.agent.agent_tools import _quote_supported

            if _quote_supported(stripped, text):
                continue
            record["_quote_check"] = "mutation not found in source text"


def _run_auto_checks(state: AgenticGraphState, context: ExtractionContext) -> None:
    """Post-tool hygiene: drop deleted/empty records, dedupe, re-stamp ids."""
    from app.agent.agent_tools import _identity_key

    records = state.get("records") or []
    kept = [r for r in records if not r.get("_deleted")]
    dropped = len(records) - len(kept)
    if dropped:
        log.info(
            "agentic auto-check dropped %d deleted record(s)", dropped
        )
    content = [r for r in kept if not _record_is_empty(r)]
    dropped_empty = len(kept) - len(content)
    if dropped_empty:
        log.info(
            "agentic auto-check dropped %d empty record(s)", dropped_empty
        )
    kept = content
    unique: list[dict] = []
    seen: dict[str, dict] = {}
    for record in kept:
        key = _identity_key(record, context.identity_field_names())
        if key is not None and key in seen:
            first = seen[key]
            for name, value in record.items():
                if name.startswith("_"):
                    continue
                if first.get(name) in (None, "") and value not in (None, ""):
                    first[name] = value
            continue
        if key is not None:
            seen[key] = record
        unique.append(record)
    if len(unique) != len(kept):
        log.info(
            "agentic auto-dedupe %d -> %d records", len(kept), len(unique)
        )
    _assign_record_ids(unique)
    state["records"] = unique


def _finalize(state: AgenticGraphState) -> tuple[list[dict], list[dict]]:
    """Split records into accepted / quarantined with reasons."""
    records = state.get("records") or []
    accepted: list[dict] = []
    quarantined: list[dict] = []
    for record in records:
        reasons: list[str] = []
        verdict = record.get("_reviewer_verdict")
        note = record.get("_reviewer_note") or ""
        if verdict == "flag":
            reasons.append(f"reviewer flagged: {note}")
        elif verdict == "reject":
            reasons.append(f"reviewer rejected: {note}")
        if record.get("error"):
            reasons.append(str(record["error"]))
        if record.get("_quote_check"):
            reasons.append(str(record["_quote_check"]))
        mutation = record.get("mutation")
        if isinstance(mutation, str) and mutation.strip() and not MUTATION_RE.match(
            mutation.strip()
        ):
            reasons.append(
                f"mutation {mutation.strip()!r} fails schema ^[A-Z]\\d+[A-Z]$"
            )
        if reasons:
            record["_quarantine_reason"] = "; ".join(reasons)
            quarantined.append(record)
        else:
            accepted.append(record)
    _assign_record_ids(accepted + quarantined)
    return accepted, quarantined


# --------------------------------------------------------------------------- nodes


async def _decide(state: AgenticGraphState) -> AgenticGraphState:
    ctx: AgenticCtx = _AGENTIC_CTX_HOLDER["ctx"]
    run_state = ctx.run_state
    settings = run_state.settings

    if run_state.cancelled:
        return {"halt": "cancelled", "decision": None}
    if state.get("steps", 0) >= settings.agent_max_steps_per_paper:
        return {"halt": "budget", "decision": None}

    legal = _legal_actions(state)
    view = _view(state, ctx.context, settings.agent_max_steps_per_paper)
    system = prompts.AGENTIC_DECIDE_SYSTEM
    user = prompts.agentic_decide_user(ctx.context, view, legal)
    started = time.perf_counter()
    raw = await ctx.client.chat(
        run_state.run_id,
        messages_from(system, user),
        max_tokens=1000,
        call_type="agentic_decide",
        paper_id=ctx.paper.external_id,
        log_prompts=run_state.log_prompts,
    )
    decision = _parse_decision(raw)
    steps = state.get("steps", 0) + 1
    duration_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "agentic decide paper=%s step=%d action=%s args=%s reasoning=%s duration_ms=%d",
        ctx.paper.external_id,
        steps,
        (decision or {}).get("action", "<unparseable>"),
        log_preview((decision or {}).get("args")),
        log_preview((decision or {}).get("reasoning")),
        duration_ms,
    )

    if decision is None:
        streak = state.get("invalid_action_streak", 0) + 1
        forced = streak >= 2
        await _log_step(
            ctx,
            step_type=_STEP_DECIDE,
            step_num=steps,
            action="invalid",
            tool_args={},
            tool_result_summary="decision unparseable; respond with JSON from the LEGAL list",
            reasoning_text="",
            duration_ms=duration_ms,
        )
        return {
            "steps": steps,
            "decision": None,
            "last_action": "invalid",
            "last_result_summary": "decision unparseable; respond with JSON from the LEGAL list",
            "invalid_action_streak": streak,
            "forced_critique": forced,
        }

    action = decision["action"]
    if action not in legal:
        streak = state.get("invalid_action_streak", 0) + 1
        forced = streak >= 2
        summary = (
            f"action {action!r} is NOT legal now; legal actions: "
            f"{', '.join(legal)}. Pick again."
        )
        await _log_step(
            ctx,
            step_type=_STEP_DECIDE,
            step_num=steps,
            action=action,
            tool_args=decision.get("args") or {},
            tool_result_summary=summary,
            reasoning_text=decision.get("reasoning") or "",
            duration_ms=duration_ms,
        )
        return {
            "steps": steps,
            "decision": decision,
            "last_action": action,
            "last_result_summary": summary,
            "invalid_action_streak": streak,
            "forced_critique": forced,
        }

    await _log_step(
        ctx,
        step_type=_STEP_DECIDE,
        step_num=steps,
        action=action,
        tool_args=decision.get("args") or {},
        tool_result_summary="",
        reasoning_text=decision.get("reasoning") or "",
        duration_ms=duration_ms,
    )
    return {
        "steps": steps,
        "decision": decision,
        "last_action": action,
        "invalid_action_streak": 0,
        "forced_critique": state.get("forced_critique", False),
    }


def route_after_decide(state: AgenticGraphState) -> str:
    if state.get("halt"):
        return "finalize" if state["halt"] == "budget" else END
    decision = state.get("decision")
    if decision is None:
        return "decide"
    action = decision["action"]
    if action == "finish":
        return "finalize"
    if action == "review" and not state.get("review_repair_used"):
        return "review_repair"
    if action not in _legal_actions(state):
        return "decide"
    return "tool_execute"


async def _tool_execute(state: AgenticGraphState) -> AgenticGraphState:
    ctx: AgenticCtx = _AGENTIC_CTX_HOLDER["ctx"]
    decision = state.get("decision") or {}
    action = decision.get("action") or ""
    args = decision.get("args") or {}
    records = state.get("records") or []
    issues = state.get("issues") or []
    started = time.perf_counter()
    changed = False
    summary = ""
    deleted = 0
    try:
        if action == "extract":
            new_records, summary = await agent_tools.agentic_extract(
                ctx.client,
                ctx.run_state,
                ctx.paper,
                ctx.context,
                ctx.knowledge,
                ctx.text,
            )
            _assign_record_ids(new_records)
            records = new_records
            changed = True
        elif action == "critique":
            new_issues, summary = await agent_tools.agentic_critique(
                ctx.client,
                ctx.run_state,
                ctx.paper,
                ctx.context,
                ctx.knowledge,
                ctx.text,
                records,
            )
            issues = _dedupe_issues(new_issues)
            issues, dropped_deletes = _drop_unsupported_deletes(issues, ctx.text)
            if dropped_deletes:
                summary = (
                    f"{summary}; dropped {dropped_deletes} delete issue(s)"
                    " with unsupported evidence"
                )
            changed = False
        elif action == "repair":
            resolved, summary = await agent_tools.agentic_repair(
                ctx.client,
                ctx.run_state,
                ctx.paper,
                ctx.context,
                ctx.knowledge,
                ctx.text,
                records,
                issues,
            )
            _assign_record_ids(records)
            # Only content-bearing deletions set the rebuild hint: deleting an
            # empty placeholder record is cleanup, not data loss, and must not
            # trigger a full re-extract that discards repair corrections.
            deleted = sum(
                1
                for r in records
                if r.get("_deleted") and not _record_is_empty(r)
            )
            # Drop every adjudicated issue, including skipped ones: a skip is a
            # final answer, and keeping it open makes the decide loop re-offer
            # the same issue until the step budget is exhausted.
            issues = [
                i for i in issues if _issue_key(i) not in resolved
            ]
            # Only re-run auto-checks when a fix actually mutated a record.
            changed = bool(resolved)
            # A repair that resolves nothing (unparseable response, unknown
            # record ids) would otherwise be retried forever. Clear the issues
            # after two consecutive no-op repairs so the loop can finish.
            if resolved:
                state["repair_stalls"] = 0
            else:
                stalls = state.get("repair_stalls", 0) + 1
                state["repair_stalls"] = stalls
                if stalls >= 2 and issues:
                    log.warning(
                        "agentic repair stalled %d time(s); dropping %d unresolved issue(s)",
                        stalls,
                        len(issues),
                    )
                    summary = f"{summary}; dropped {len(issues)} unresolved issue(s)"
                    issues = []
        elif action == "review":
            summary = await agent_tools.agentic_review(
                ctx.client,
                ctx.run_state,
                ctx.paper,
                ctx.context,
                ctx.knowledge,
                ctx.text,
                records,
            )
            changed = False
        elif action == "lookup":
            summary = agent_tools.agentic_lookup(
                ctx.run_state,
                ctx.paper,
                ctx.text,
                args,
                records,
            )
            changed = False
        else:
            summary = "unknown tool"
            changed = False
    except Exception as exc:  # noqa: BLE001 - fail soft per step
        summary = f"tool {action} failed: {type(exc).__name__}: {exc}"
        changed = False
        log.warning("agentic tool %s failed: %s", action, exc)

    if changed:
        state["records"] = records
        state["issues"] = issues
        _run_auto_checks(state, ctx.context)
        records = state["records"]

    tool_counts = dict(state.get("tool_counts") or {})
    tool_counts[action] = tool_counts.get(action, 0) + 1
    duration_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "agentic tool done paper=%s step=%d action=%s records=%d issues=%d changed=%s duration_ms=%d summary=%s",
        ctx.paper.external_id,
        state.get("steps", 0),
        action,
        len(records),
        len(issues),
        changed,
        duration_ms,
        log_preview(summary),
    )

    update: AgenticGraphState = {
        "records": records,
        "issues": issues,
        "last_action": action,
        "last_result_summary": summary,
        "tool_counts": tool_counts,
    }
    if action == "critique":
        update["forced_critique"] = False
    if action == "repair":
        update["records_deleted_last_repair"] = deleted
    if action == "extract":
        update["records_deleted_last_repair"] = 0
    if action == "review":
        update["pre_repair_snapshot"] = agent_tools.snapshot_records(records)

    await _log_step(
        ctx,
        step_type=_STEP_TOOL,
        step_num=state.get("steps", 0),
        action=action,
        tool_args=args,
        tool_result_summary=summary,
        reasoning_text=decision.get("reasoning") or "",
        duration_ms=duration_ms,
    )
    return update


async def _review_repair(state: AgenticGraphState) -> AgenticGraphState:
    """One-shot review->repair->re-review round with revert on no improvement."""
    ctx: AgenticCtx = _AGENTIC_CTX_HOLDER["ctx"]
    records = state.get("records") or []
    snapshot = state.get("pre_repair_snapshot")
    started = time.perf_counter()

    before = {
        r.get("record_id"): {
            "verdict": r.get("_reviewer_verdict"),
            "note": r.get("_reviewer_note") or "",
        }
        for r in records
    }

    issues: list[dict] = []
    for record in records:
        verdict = record.get("_reviewer_verdict")
        note = record.get("_reviewer_note") or ""
        if verdict == "reject":
            issues.append(
                {
                    "record_id": record.get("record_id"),
                    "field": "mutation",
                    "op": "delete",
                    "issue": f"reviewer rejected: {note}",
                }
            )
        elif verdict == "flag":
            field = "mutation"
            for candidate in ctx.context.fields:
                if candidate.name and candidate.name in note:
                    field = candidate.name
                    break
            issues.append(
                {
                    "record_id": record.get("record_id"),
                    "field": field,
                    "op": "set",
                    "issue": f"reviewer flagged: {note}",
                    "value": None,
                }
            )

    summary = "review_repair: no flagged/rejected records to repair"
    if issues:
        try:
            resolved, repair_summary = await agent_tools.agentic_repair(
                ctx.client,
                ctx.run_state,
                ctx.paper,
                ctx.context,
                ctx.knowledge,
                ctx.text,
                records,
                issues,
            )
            _assign_record_ids(records)
            summary = f"review_repair: {repair_summary}"
        except Exception as exc:  # noqa: BLE001 - fail soft
            summary = f"review_repair failed: {type(exc).__name__}: {exc}"
            log.warning("review_repair failed: %s", exc)
            resolved = set()

        try:
            review_summary = await agent_tools.agentic_review(
                ctx.client,
                ctx.run_state,
                ctx.paper,
                ctx.context,
                ctx.knowledge,
                ctx.text,
                records,
            )
            summary = f"{summary}; {review_summary}"
        except Exception as exc:  # noqa: BLE001 - fail soft
            summary = f"{summary}; re-review failed: {type(exc).__name__}: {exc}"
            log.warning("review_repair re-review failed: %s", exc)

    after = {
        r.get("record_id"): {
            "verdict": r.get("_reviewer_verdict"),
            "note": r.get("_reviewer_note") or "",
        }
        for r in records
    }
    improved = agent_tools.verdicts_improved(before, after)

    def _bad_counts(v: dict) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in v.values():
            verdict = item.get("verdict") or "none"
            counts[verdict] = counts.get(verdict, 0) + 1
        return counts

    log.info(
        "agentic review_repair paper=%s issues=%d verdicts_before=%s verdicts_after=%s improved=%s",
        ctx.paper.external_id,
        len(issues),
        json.dumps(_bad_counts(before), sort_keys=True),
        json.dumps(_bad_counts(after), sort_keys=True),
        improved,
    )

    update: AgenticGraphState = {
        "review_repair_used": True,
        "last_action": "review_repair",
        "last_result_summary": summary,
    }
    if improved:
        _run_auto_checks(state, ctx.context)
        update["records"] = state["records"]
        update["issues"] = state.get("issues") or []
    elif snapshot is not None:
        restored = agent_tools.snapshot_records(snapshot)
        _assign_record_ids(restored)
        update["records"] = restored
        log.info("review_repair reverted to pre-repair snapshot")

    await _log_step(
        ctx,
        step_type=_STEP_REVIEW_REPAIR,
        step_num=state.get("steps", 0),
        action="review_repair",
        tool_args={},
        tool_result_summary=summary,
        reasoning_text="",
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    return update


async def _finalize_node(state: AgenticGraphState) -> AgenticGraphState:
    ctx: AgenticCtx = _AGENTIC_CTX_HOLDER["ctx"]
    records = state.get("records") or []
    _quote_check_records(records, ctx.text)
    accepted, quarantined = _finalize(state)
    halt = state.get("halt")
    if halt == "budget":
        finish_reason = (
            f"step budget exhausted ({ctx.run_state.settings.agent_max_steps_per_paper} steps)"
        )
    else:
        finish_reason = None
    quarantine_reasons: dict[str, int] = {}
    for record in quarantined:
        reason = str(record.get("_quarantine_reason", "unknown"))[:80]
        quarantine_reasons[reason] = quarantine_reasons.get(reason, 0) + 1
    log.info(
        "agentic finalize paper=%s accepted=%d quarantined=%d halt=%s finish_reason=%s quarantine_reasons=%s tool_counts=%s",
        ctx.paper.external_id,
        len(accepted),
        len(quarantined),
        halt,
        finish_reason or "-",
        json.dumps(quarantine_reasons, ensure_ascii=False) if quarantine_reasons else "{}",
        json.dumps(state.get("tool_counts") or {}, sort_keys=True),
    )
    return {
        "accepted": accepted,
        "quarantined": quarantined,
        "halt": "finish" if halt != "budget" else "budget",
        "finish_reason": finish_reason,
    }


# --------------------------------------------------------------------------- graph


def _build_graph() -> Any:
    holder: dict[str, AgenticCtx] = {}

    async def _with_ctx(state: AgenticGraphState) -> AgenticGraphState:
        return await _decide(state)

    graph = StateGraph(AgenticGraphState)
    graph.add_node("decide", _with_ctx)
    graph.add_node("tool_execute", _tool_execute)
    graph.add_node("review_repair", _review_repair)
    graph.add_node("finalize", _finalize_node)

    graph.add_edge(START, "decide")
    graph.add_conditional_edges(
        "decide",
        route_after_decide,
        {
            "decide": "decide",
            "tool_execute": "tool_execute",
            "review_repair": "review_repair",
            "finalize": "finalize",
            END: END,
        },
    )
    graph.add_edge("tool_execute", "decide")
    graph.add_edge("review_repair", "decide")
    graph.add_edge("finalize", END)

    app = graph.compile()
    app._agentic_ctx = holder  # type: ignore[attr-defined]
    return app


_AGENTIC_CTX_HOLDER: dict[str, AgenticCtx] = {}


async def _log_step(
    ctx: AgenticCtx,
    *,
    step_type: str,
    step_num: int,
    action: str,
    tool_args: dict,
    tool_result_summary: str,
    reasoning_text: str,
    duration_ms: int,
) -> None:
    """Persist one agent step and emit an event; never raises."""
    run_state = ctx.run_state
    try:
        await asyncio.to_thread(
            persistence.write_agent_step,
            run_id=run_state.run_id,
            paper_external_id=ctx.paper.external_id,
            step_type=step_type,
            step_num=step_num,
            job_step_num=run_state.job_step_count + step_num,
            action=action,
            tool_args=json.dumps(tool_args, ensure_ascii=False, default=str) if tool_args else None,
            tool_result_summary=tool_result_summary,
            reasoning_text=reasoning_text,
            duration_ms=duration_ms,
        )
    except Exception as exc:  # noqa: BLE001 - persistence must not break the run
        log.warning("write_agent_step failed: %s", exc)
    try:
        await run_state.emitter.emit(
            stage="paper",
            event_type="agent_step",
            message=f"agent {step_type} {action}",
            paper_id=ctx.paper.external_id,
            context={
                "action": action,
                "summary": tool_result_summary,
                "steps": step_num,
                "step_type": step_type,
            },
        )
    except Exception:  # noqa: BLE001 - emitter must never raise
        pass


async def run_paper_agent(
    state: RunState,
    context: ExtractionContext,
    paper: Paper,
    fetch_sem: Any = None,
) -> tuple[str, list[dict], str | None, int]:
    """Run the agentic extraction graph for one paper.

    Returns (status, records, error, job_steps_used).
    """
    settings = state.settings
    text = paper.full_text or ""
    if not text.strip():
        return (PaperStatus.FAILED.value, [], "no_full_text", state.job_step_count + 0)

    started = time.perf_counter()
    graph = _build_graph()
    initial: AgenticGraphState = {
        "records": [],
        "issues": [],
        "last_action": "",
        "last_result_summary": "",
        "invalid_action_streak": 0,
        "forced_critique": False,
        "steps": 0,
        "halt": None,
        "finish_reason": None,
        "tool_counts": {},
        "decision": None,
        "review_repair_used": False,
        "pre_repair_snapshot": None,
        "repair_stalls": 0,
        "records_deleted_last_repair": 0,
    }
    ctx = AgenticCtx(
        client=state.client,
        run_state=state,
        paper=paper,
        context=context,
        knowledge=state.domain_knowledge,
        text=text,
        fetch_sem=fetch_sem,
    )
    graph._agentic_ctx["ctx"] = ctx  # type: ignore[attr-defined]
    _AGENTIC_CTX_HOLDER["ctx"] = ctx

    max_steps = settings.agent_max_steps_per_paper
    log.info(
        "agentic start paper=%s chars=%d max_steps=%d",
        paper.external_id,
        len(text),
        max_steps,
    )
    try:
        final_state = await graph.ainvoke(
            initial,
            config={"recursion_limit": max_steps * 2 + 10},
        )
    except Exception as exc:  # noqa: BLE001 - fail soft per paper
        log.exception("agentic graph failed paper=%s: %s", paper.external_id, exc)
        return (
            PaperStatus.FAILED.value,
            [],
            f"agentic graph error: {type(exc).__name__}: {exc}",
            state.job_step_count,
        )

    if state.cancelled:
        return (
            PaperStatus.FAILED.value,
            [],
            "cancelled",
            state.job_step_count + final_state.get("steps", 0),
        )

    accepted = final_state.get("accepted") or []
    quarantined = final_state.get("quarantined") or []
    steps = final_state.get("steps", 0)
    finish_reason = final_state.get("finish_reason")
    status = PaperStatus.ACCEPTED.value
    error = finish_reason  # None on clean finish; budget note on budget halt
    log.info(
        "agentic done paper=%s steps=%d tools=%s accepted=%d quarantined=%d reason=%s (%.1fs)",
        paper.external_id,
        steps,
        json.dumps(final_state.get("tool_counts") or {}, sort_keys=True),
        len(accepted),
        len(quarantined),
        finish_reason,
        time.perf_counter() - started,
    )
    return (status, accepted + quarantined, error, state.job_step_count + steps)