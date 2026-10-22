from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.domain.domains import domain_block
from app.engine import critique as critique_mod
from app.engine import extract as extract_mod
from app.engine import normalize as normalize_mod
from app.engine import prompts, verify as verify_mod
from app.engine.extract import PARSE_ERROR_KEY
from app.fetcher import fetch_full_text
from app.logging_setup import get_logger
from app.models import ExtractionContext, Paper, PaperStatus, now_iso
from app.pipeline import persistence
from app.pipeline.state import RunState

# Refuse further targeted_fix attempts after this many consecutive no-op fixes
# (fix returned the exact same value as before). 1 means the FIRST identical
# return blocks the field, so a stalled field costs at most one wasted LLM call.
MAX_FIX_STALLS = 1

log = get_logger("engine.graph")


class GraphState(TypedDict, total=False):
    run_state: RunState
    context: ExtractionContext
    paper: Paper
    fetch_sem: asyncio.Semaphore
    extracted_data: Any
    last_critique: dict | None
    critiqued_hash: str | None
    fix_stalls: dict
    invalid_decisions: int
    pending_action: dict | None
    step_count: int
    job_step_count: int
    blocked: bool
    block_reason: str | None
    done: bool
    accepted: bool
    stop_reason: str | None
    # outputs
    final_status: str
    final_records: list[dict]
    final_error: str | None


def _data_hash(data) -> str:
    try:
        blob = json.dumps(data, sort_keys=True, default=str)
    except (TypeError, ValueError):
        blob = repr(data)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _stalled_fields(fix_stalls: dict | None) -> list[str]:
    """Fields whose last targeted_fix returned an identical value MAX_FIX_STALLS times."""
    return sorted(k for k, v in (fix_stalls or {}).items() if v >= MAX_FIX_STALLS)


def _state_summary(g: GraphState) -> dict:
    paper: Paper = g["paper"]
    critique = g.get("last_critique")
    critique_is_current = bool(
        critique is not None
        and g.get("critiqued_hash") is not None
        and g.get("critiqued_hash") == _data_hash(g.get("extracted_data"))
    )
    stalled = _stalled_fields(g.get("fix_stalls"))
    return {
        "paper_title": paper.title,
        "has_full_text": bool(paper.full_text),
        "extracted_data": g.get("extracted_data"),
        "last_critique": critique,
        "critique_is_current": critique_is_current,
        "stalled_fields": stalled,
        "step": g.get("step_count", 0),
        "max_steps": g["run_state"].settings.agent_max_steps_per_paper,
        "blocked_last_accept_reason": g.get("block_reason") if g.get("blocked") else None,
    }


def _hard_rules(g: GraphState) -> list[str]:
    paper: Paper = g["paper"]
    critique = g.get("last_critique")
    critique_is_current = (
        critique is not None
        and g.get("critiqued_hash") == _data_hash(g.get("extracted_data"))
    )
    rules: list[str] = []
    if paper.full_text:
        rules.append("Never choose fetch: this paper's full text is already present.")
    if critique_is_current:
        rules.append("Never choose critique: the current extraction has already been critiqued.")
    stalled = _stalled_fields(g.get("fix_stalls"))
    if stalled:
        rules.append(
            "Never targeted_fix these stalled fields: " + ", ".join(stalled)
        )
    threshold = g["run_state"].settings.agent_min_confidence
    if threshold > 0 and critique is not None and critique.get("confidence") is not None:
        if critique["confidence"] < threshold:
            rules.append(
                f"Last critique confidence {critique['confidence']:.2f} is below the minimum "
                f"{threshold:.2f}; do not accept — fix flagged fields first."
            )
    return rules


async def _record_step(
    g: GraphState,
    step_type: str,
    *,
    action: str | None = None,
    tool_args: dict | None = None,
    summary: str | None = None,
    reasoning: str | None = None,
    duration_ms: int | None = None,
) -> None:
    run_state: RunState = g["run_state"]
    paper: Paper = g["paper"]
    step_num = g.get("step_count", 0)
    job_step_num = g.get("job_step_count", 0)
    try:
        await asyncio.to_thread(
            persistence.write_agent_step,
            run_id=run_state.run_id,
            paper_external_id=paper.external_id,
            step_type=step_type,
            step_num=step_num,
            job_step_num=job_step_num,
            action=action,
            tool_args=json.dumps(tool_args, default=str) if tool_args else None,
            tool_result_summary=summary,
            reasoning_text=reasoning,
            duration_ms=duration_ms,
        )
    except Exception as exc:
        log.error(
            "failed to persist agent step type=%s paper=%s: %s: %s",
            step_type,
            paper.external_id,
            type(exc).__name__,
            exc,
        )


async def _emit(g: GraphState, stage: str, event_type: str, message: str, **kw) -> None:
    await g["run_state"].emitter.emit(stage, event_type, message, paper_id=g["paper"].external_id, **kw)


# ------------------------------------------------------------------ nodes


async def guard(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    settings = run_state.settings
    step_count = g.get("step_count", 0) + 1
    job_step_count = g.get("job_step_count", 0) + 1
    run_state.job_step_count = job_step_count
    updates: dict = {"step_count": step_count, "job_step_count": job_step_count}

    if run_state.cancelled:
        return {**updates, "done": True, "accepted": False, "stop_reason": "cancelled"}

    if step_count > settings.agent_max_steps_per_paper:
        return {
            **updates,
            "done": True,
            "accepted": False,
            "stop_reason": "per_paper_budget_exhausted",
        }
    if job_step_count > settings.agent_max_job_steps:
        return {
            **updates,
            "done": True,
            "accepted": False,
            "stop_reason": "job_budget_exhausted",
        }
    return updates


def _route_guard(g: GraphState) -> str:
    if g.get("done"):
        return "force_stop"
    return "decide"


async def decide(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    context: ExtractionContext = g["context"]
    started = now_iso()
    system = prompts.DECIDE_SYSTEM + domain_block(run_state.domain_knowledge)
    user = prompts.decide_user(context, _state_summary(g), _hard_rules(g))
    raw = ""
    error: str | None = None
    action: str | None = None
    args: dict = {}
    reasoning: str | None = None
    try:
        raw = await run_state.client.chat(
            run_state.run_id,
            messages_from_decide(system, user),
            max_tokens=600,
            call_type="decide",
            paper_id=g["paper"].external_id,
            log_prompts=run_state.log_prompts,
        )
        obj = parse_decide(raw)
        action = obj.get("action")
        raw_args = obj.get("args")
        if isinstance(raw_args, dict):
            args = raw_args
        reasoning = obj.get("reasoning")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        log.error(
            "decide failed paper=%s step=%s: %s",
            g["paper"].external_id,
            g.get("step_count", 0),
            error,
        )

    valid = action in prompts.DECIDE_ACTIONS
    updates: dict = {}
    if valid:
        updates["invalid_decisions"] = 0
        updates["pending_action"] = {"action": action, "args": args, "reasoning": reasoning}
        if action == "reject_paper":
            updates["stop_reason"] = "agent_rejected"
    else:
        invalid = g.get("invalid_decisions", 0) + 1
        updates["invalid_decisions"] = invalid
        updates["pending_action"] = None
        if invalid >= 2:
            updates["stop_reason"] = "decide_unparseable"

    await _record_step(
        g,
        "decide",
        action=action,
        tool_args=args or None,
        summary=summary_of(action, args),
        reasoning=reasoning or error,
    )
    await _emit(
        g,
        "agent",
        "decide",
        f"decide -> {action or 'unparseable'}: {reasoning or error or 'no reasoning'}",
        context={"action": action, "args": args, "reasoning": reasoning, "error": error},
        severity="error" if error else "info",
    )
    return updates


def parse_decide(raw: str) -> dict:
    from app.llm import parsers

    obj = parsers.parse_json_object(raw)
    if not isinstance(obj, dict) or "action" not in obj:
        raise ValueError("decide response missing action")
    return obj


def summary_of(action: str | None, args: dict) -> str | None:
    if action == "targeted_fix":
        return f"field={args.get('field')} record={args.get('record_index')}"
    return None


def messages_from_decide(system: str, user: str) -> list[dict]:
    from app.llm.client import messages_from

    return messages_from(system, user)


def _route_decide(g: GraphState) -> str:
    if g.get("stop_reason") == "decide_unparseable":
        return "force_stop"
    action = (g.get("pending_action") or {}).get("action")
    if action == "fetch":
        return "tool_fetch"
    if action == "extract":
        return "tool_extract"
    if action == "critique":
        return "tool_critique"
    if action == "targeted_fix":
        return "tool_targeted_fix"
    if action == "accept":
        return "accept_gate"
    if action == "reject_paper":
        return "force_stop"
    return "guard"


async def tool_fetch(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    paper: Paper = g["paper"]
    if paper.full_text:
        await _emit(g, "fetch", "skip", "full text already present (PDF upload)")
        return {}
    sem: asyncio.Semaphore | None = g.get("fetch_sem")
    started = now_iso()
    log.info("fetching full text paper=%s doi=%s", paper.external_id, paper.doi)
    try:
        if sem is not None:
            async with sem:
                result = await fetch_full_text(paper)
        else:
            result = await fetch_full_text(paper)
    except Exception as exc:
        log.error(
            "fetch crashed paper=%s: %s: %s", paper.external_id, type(exc).__name__, exc
        )
        await _emit(g, "fetch", "error", f"fetch crashed: {type(exc).__name__}: {exc}")
        return {
            "done": True,
            "accepted": False,
            "stop_reason": "fetch_failed",
            "final_error": f"fetch crashed: {type(exc).__name__}: {exc}",
        }
    duration_ms = 0
    if result.text:
        paper.full_text = result.text
        log.info(
            "fetch ok paper=%s chars=%d via=%s attempts=%d",
            paper.external_id,
            result.char_count,
            result.content_type,
            len(result.attempts or []),
        )
        await _emit(
            g,
            "fetch",
            "success",
            f"fetched {result.char_count} chars via {result.content_type}",
            context={"attempts": result.attempts},
        )
        return {}
    log.warning(
        "fetch failed paper=%s error=%s attempts=%s",
        paper.external_id,
        result.error,
        result.attempts,
    )
    await _emit(
        g,
        "fetch",
        "failure",
        f"fetch failed: {result.error}",
        context={"attempts": result.attempts},
        severity="warn",
    )
    return {
        "done": True,
        "accepted": False,
        "stop_reason": "fetch_failed",
        "final_error": result.error or "fetch failed",
    }


def _route_fetch(g: GraphState) -> str:
    if g.get("done"):
        return "force_stop"
    return "guard"


async def tool_extract(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    context: ExtractionContext = g["context"]
    paper: Paper = g["paper"]
    feedback = _feedback_from_critique(g)
    data, raw = await extract_mod.run_extraction(
        run_state.client,
        run_state,
        paper,
        context,
        run_state.domain_knowledge,
        paper.full_text or "",
        feedback=feedback,
    )
    if isinstance(data, dict) and data.get(PARSE_ERROR_KEY):
        log.warning("extraction unparseable paper=%s", paper.external_id)
        await _emit(g, "extract", "parse_error", "extraction response unparseable", severity="warn")
        return {
            "extracted_data": data,
            "done": True,
            "accepted": False,
            "stop_reason": "extract_parse_error",
        }
    count = len(data) if isinstance(data, list) else 1
    log.info("extraction ok paper=%s records=%d", paper.external_id, count)
    await _emit(g, "extract", "success", f"extraction produced {count} record(s)")
    return {
        "extracted_data": data,
        "critiqued_hash": None,
        "last_critique": None,
        "fix_stalls": {},
    }


def _feedback_from_critique(g: GraphState) -> str | None:
    critique = g.get("last_critique")
    if not critique:
        return None
    issues = critique.get("field_issues") or {}
    if not issues:
        return None
    lines = [f"- {k}: {v}" for k, v in issues.items()]
    critique_text = critique.get("critique")
    if critique_text:
        lines.insert(0, str(critique_text))
    return "\n".join(lines)


async def tool_critique(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    context: ExtractionContext = g["context"]
    paper: Paper = g["paper"]
    data = g.get("extracted_data")
    if data is None:
        return {"pending_action": None}
    current_hash = _data_hash(data)
    if g.get("critiqued_hash") == current_hash:
        await _emit(g, "critique", "skip", "data unchanged since last critique")
        return {"pending_action": None}
    result = await critique_mod.critique_extraction(
        run_state.client,
        run_state,
        paper,
        context,
        run_state.domain_knowledge,
        paper.full_text or "",
        data,
    )
    await _emit(
        g,
        "critique",
        "done",
        f"confidence={result.get('confidence')} issues={list((result.get('field_issues') or {}).keys())}",
        context={"confidence": result.get("confidence")},
    )
    log.info(
        "critique paper=%s confidence=%s issues=%s",
        paper.external_id,
        result.get("confidence"),
        list((result.get("field_issues") or {}).keys()),
    )
    return {
        "last_critique": result,
        "critiqued_hash": current_hash,
        "pending_action": None,
    }


async def tool_targeted_fix(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    context: ExtractionContext = g["context"]
    paper: Paper = g["paper"]
    pending = g.get("pending_action") or {}
    args = pending.get("args") or {}
    field_name = str(args.get("field") or "")
    reason = str(args.get("reason") or "critique flagged this field")
    stalls: dict = dict(g.get("fix_stalls") or {})

    if not field_name or field_name not in {f.name for f in context.fields}:
        await _emit(g, "fix", "invalid_field", f"targeted_fix for unknown field {field_name!r}", severity="warn")
        return {"pending_action": None, "fix_stalls": stalls}

    data = g.get("extracted_data")
    anchor: dict | None = None
    record_index: int | None = None
    if isinstance(data, list):
        raw_index = args.get("record_index")
        if isinstance(raw_index, int) and not isinstance(raw_index, bool) and 0 <= raw_index < len(data):
            record_index = raw_index
        elif data:
            await _emit(
                g,
                "fix",
                "invalid_index",
                f"targeted_fix record_index {raw_index!r} out of range for {len(data)} records; "
                "defaulting to record 0",
                severity="warn",
            )
            record_index = 0
        record = data[record_index]
        anchor = {
            k: v
            for k, v in record.items()
            if k != field_name and v is not None and not str(k).startswith("_")
        }
    elif isinstance(data, dict):
        record = data
        anchor = None

    stall_key = field_name
    if record_index is not None:
        stall_key = f"{record_index}:{field_name}"
    if stalls.get(stall_key, 0) >= MAX_FIX_STALLS:
        await _emit(
            g,
            "fix",
            "stalled",
            f"field {stall_key} is stalled; refusing further fixes",
            severity="warn",
        )
        return {"pending_action": None, "fix_stalls": stalls}

    value, raw = await extract_mod.run_targeted_fix(
        run_state.client,
        run_state,
        paper,
        context,
        run_state.domain_knowledge,
        paper.full_text or "",
        field_name,
        reason,
        anchor,
    )
    if value is None:
        await _emit(g, "fix", "no_value", f"targeted_fix returned no value for {field_name}")
        return {"pending_action": None, "fix_stalls": stalls}

    if isinstance(data, list) and record_index is not None:
        old = data[record_index].get(field_name)
        data[record_index][field_name] = value
        if old == value:
            stalls[stall_key] = stalls.get(stall_key, 0) + 1
        else:
            stalls[stall_key] = 0
            g["critiqued_hash"] = None  # data changed; critique is stale
        await _emit(
            g,
            "fix",
            "applied",
            f"targeted_fix set record {record_index} {field_name}={value!r}",
        )
        return {"pending_action": None, "fix_stalls": stalls}
    if isinstance(data, dict):
        old = data.get(field_name)
        data[field_name] = value
        if old == value:
            stalls[stall_key] = stalls.get(stall_key, 0) + 1
        else:
            stalls[stall_key] = 0
            g["critiqued_hash"] = None
    await _emit(g, "fix", "applied", f"targeted_fix set {field_name}={value!r}")
    return {"pending_action": None, "fix_stalls": stalls}


async def accept_gate(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    threshold = run_state.settings.agent_min_confidence
    if threshold <= 0:
        return {"pending_action": None, "blocked": False}
    data = g.get("extracted_data")
    current_hash = _data_hash(data)
    critique = g.get("last_critique")
    critique_is_current = critique is not None and g.get("critiqued_hash") == current_hash
    if not critique_is_current:
        return {"pending_action": None, "blocked": False}
    confidence = critique.get("confidence")
    if confidence is None:
        return {"pending_action": None, "blocked": False}
    if confidence >= threshold:
        return {"pending_action": None, "blocked": False}
    reason = (
        f"accept blocked: critique confidence {confidence:.2f} < minimum {threshold:.2f}"
    )
    await _emit(g, "agent", "accept_blocked", reason, severity="warn")
    return {"pending_action": None, "blocked": True, "block_reason": reason}


def _route_accept_gate(g: GraphState) -> str:
    if g.get("blocked"):
        return "decide"
    return "accept"


async def accept(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    context: ExtractionContext = g["context"]
    paper: Paper = g["paper"]
    data = g.get("extracted_data")
    first_field = context.fields[0].name
    full_text = paper.full_text or ""

    records: list[dict]
    if isinstance(data, list):
        records = [r for r in data if isinstance(r, dict)]
    elif isinstance(data, dict):
        records = [data]
    else:
        records = []

    kept, dropped = verify_mod.verify_records(records, full_text, first_field)
    for record, reason in dropped:
        log.info("record dropped paper=%s reason=%s", paper.external_id, reason)
        await _emit(g, "verify", "dropped", f"record dropped: {reason}", context={"record": record})

    if not kept:
        log.warning(
            "zero yield paper=%s: all %d record(s) failed verification",
            paper.external_id,
            len(records),
        )
        await _emit(g, "verify", "zero_yield", "all records failed verification", severity="warn")
        return {
            "done": True,
            "accepted": False,
            "stop_reason": "zero_yield",
            "final_status": PaperStatus.REJECTED.value,
            "final_records": records,
            "final_error": "all extracted records failed anti-hallucination verification",
        }

    normalized = normalize_mod.normalize_records(kept, context)

    reviewed = await critique_mod.review_records(
        run_state.client,
        run_state,
        paper,
        context,
        run_state.domain_knowledge,
        full_text,
        normalized,
    )
    await _emit(g, "review", "done", f"reviewer stamped {len(reviewed)} record(s)")
    log.info(
        "paper accepted paper=%s records=%d (verified %d, dropped %d)",
        paper.external_id,
        len(reviewed),
        len(kept),
        len(dropped),
    )
    return {
        "done": True,
        "accepted": True,
        "final_status": PaperStatus.ACCEPTED.value,
        "final_records": reviewed,
    }


async def force_stop(g: GraphState) -> dict:
    run_state: RunState = g["run_state"]
    stop_reason = g.get("stop_reason")
    if stop_reason and (stop_reason.endswith("_budget_exhausted") or stop_reason == "cancelled"):
        status = PaperStatus.FORCE_STOPPED.value
    elif stop_reason == "agent_rejected":
        status = PaperStatus.REJECTED.value
    else:
        status = PaperStatus.FAILED.value
    error = f"[{status}] {stop_reason} — best-effort result kept"
    log.warning("force stop paper=%s status=%s reason=%s", g["paper"].external_id, status, stop_reason)
    await _emit(g, "agent", "force_stop", error, severity="warn")
    records = g.get("extracted_data")
    if isinstance(records, dict):
        records = [records]
    return {
        "done": True,
        "accepted": False,
        "final_status": status,
        "final_records": records if isinstance(records, list) else [],
        "final_error": error,
    }


def build_graph() -> Any:
    builder = StateGraph(GraphState)
    builder.add_node("guard", guard)
    builder.add_node("decide", decide)
    builder.add_node("tool_fetch", tool_fetch)
    builder.add_node("tool_extract", tool_extract)
    builder.add_node("tool_critique", tool_critique)
    builder.add_node("tool_targeted_fix", tool_targeted_fix)
    builder.add_node("accept_gate", accept_gate)
    builder.add_node("accept", accept)
    builder.add_node("force_stop", force_stop)

    builder.add_edge(START, "guard")
    builder.add_conditional_edges("guard", _route_guard, {"decide": "decide", "force_stop": "force_stop"})
    builder.add_conditional_edges(
        "decide",
        _route_decide,
        {
            "tool_fetch": "tool_fetch",
            "tool_extract": "tool_extract",
            "tool_critique": "tool_critique",
            "tool_targeted_fix": "tool_targeted_fix",
            "accept_gate": "accept_gate",
            "force_stop": "force_stop",
            "guard": "guard",
        },
    )
    builder.add_conditional_edges("tool_fetch", _route_fetch, {"guard": "guard", "force_stop": "force_stop"})
    builder.add_edge("tool_extract", "guard")
    builder.add_edge("tool_critique", "guard")
    builder.add_edge("tool_targeted_fix", "guard")
    builder.add_conditional_edges(
        "accept_gate",
        _route_accept_gate,
        {"accept": "accept", "decide": "decide"},
    )
    builder.add_edge("accept", END)
    builder.add_edge("force_stop", END)
    return builder.compile()


graph = build_graph()


async def run_paper_agent(
    run_state: RunState,
    context: ExtractionContext,
    paper: Paper,
    fetch_sem: asyncio.Semaphore | None = None,
) -> tuple[str, list[dict] | None, str | None, int]:
    """Run the per-paper agent loop. Returns (status, records, error, job_step_count)."""
    initial: GraphState = {
        "run_state": run_state,
        "context": context,
        "paper": paper,
        "fetch_sem": fetch_sem,
        "extracted_data": None,
        "last_critique": None,
        "critiqued_hash": None,
        "fix_stalls": {},
        "invalid_decisions": 0,
        "pending_action": None,
        "step_count": 0,
        "job_step_count": run_state.job_step_count,
        "blocked": False,
        "block_reason": None,
        "done": False,
        "accepted": False,
        "stop_reason": None,
    }
    config = {"recursion_limit": run_state.settings.agent_max_steps_per_paper * 4 + 20}
    log.info(
        "agent start paper=%s title=%r full_text_chars=%d",
        paper.external_id,
        (paper.title or "")[:120],
        len(paper.full_text or ""),
    )
    try:
        final = await graph.ainvoke(initial, config=config)
    except Exception as exc:
        log.exception("agent crashed paper=%s: %s: %s", paper.external_id, type(exc).__name__, exc)
        raise
    status = final.get("final_status", PaperStatus.FAILED.value)
    records = final.get("final_records") or []
    log.info(
        "agent done paper=%s status=%s records=%d stop_reason=%s steps=%s error=%s",
        paper.external_id,
        status,
        len(records),
        final.get("stop_reason"),
        final.get("step_count"),
        final.get("final_error"),
    )
    return (
        status,
        records,
        final.get("final_error"),
        final.get("job_step_count", run_state.job_step_count),
    )
