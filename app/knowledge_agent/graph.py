"""LangGraph subgraph for the Knowledge Agent plus the per-paper rounds loop.

Topology:
  START -> question_builder -> planner -> navigator -> reader -> verifier -> router
  router: answer -> finalize -> END
          reformulate -> planner (budget-gated in code)
          give_up -> finalize -> END
"""
from __future__ import annotations

import json
import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.knowledge_agent.config import KnowledgeAgentConfig
from app.knowledge_agent.contracts import (
    EntityContext,
    FieldDef,
    Gap,
    QuestionResult,
)
from app.knowledge_agent.document import PaperDocument
from app.knowledge_agent.nodes import (
    NodeContext,
    finalize_node,
    navigator_node,
    planner_node,
    question_builder_node,
    reader_node,
    router_node,
    verifier_node,
)
from app.knowledge_agent.prompt_loader import PromptLibrary
from app.knowledge_agent.state import KAgentState
from app.knowledge_agent.tools import PaperTools
from app.logging_setup import get_logger

logger = get_logger("knowledge_agent.graph")


def _route_after_router(state: KAgentState) -> str:
    if state.get("decision") == "reformulate":
        return "planner"
    return "finalize"


def build_knowledge_graph() -> Any:
    """Build the Knowledge Agent subgraph.

    Node dependencies (tools, prompts, client, config) are injected via a
    NodeContext held in a closure; LangGraph nodes receive only state.
    """
    ctx_holder: dict[str, NodeContext] = {}

    def _with_ctx(node_fn):
        def wrapped(state: KAgentState) -> dict[str, Any]:
            ctx = ctx_holder.get("ctx")
            if ctx is None:
                raise RuntimeError(
                    "NodeContext not injected; call graph._ka_ctx['ctx'] = ctx before invoke"
                )
            return node_fn(state, ctx)

        wrapped.__name__ = node_fn.__name__
        return wrapped

    builder = StateGraph(KAgentState)
    builder.add_node("question_builder", _with_ctx(question_builder_node))
    builder.add_node("planner", _with_ctx(planner_node))
    builder.add_node("navigator", _with_ctx(navigator_node))
    builder.add_node("reader", _with_ctx(reader_node))
    builder.add_node("verifier", _with_ctx(verifier_node))
    builder.add_node("router", _with_ctx(router_node))
    builder.add_node("finalize", _with_ctx(finalize_node))

    builder.add_edge(START, "question_builder")
    builder.add_edge("question_builder", "planner")
    builder.add_edge("planner", "navigator")
    builder.add_edge("navigator", "reader")
    builder.add_edge("reader", "verifier")
    builder.add_edge("verifier", "router")
    builder.add_conditional_edges("router", _route_after_router, {"planner": "planner", "finalize": "finalize"})
    builder.add_edge("finalize", END)
    graph = builder.compile()
    graph._ka_ctx = ctx_holder  # type: ignore[attr-defined]
    return graph


def _initial_state(
    question_id: str,
    gap: Gap,
    field_def: FieldDef,
    document: PaperDocument,
) -> KAgentState:
    return KAgentState(
        question_id=question_id,
        field_path=gap.field_path,
        field_def=field_def.model_dump(),
        entity_context=gap.entity_context.model_dump(),
        first_pass={"reason": gap.reason.value, "current_value": gap.current_value},
        paper_title=document.title,
        tool_history=[],
        steps_used=0,
        passages=[],
        reformulations=0,
        candidates=[],
        attempts=[],
    )


def run_question(
    graph: Any,
    question_id: str,
    gap: Gap,
    field_def: FieldDef,
    document: PaperDocument,
    ctx: NodeContext,
) -> QuestionResult:
    """Run the subgraph for one gap. Fail-soft: errors become status='error'."""
    state = _initial_state(question_id, gap, field_def, document)
    ctx_holder = getattr(graph, "_ka_ctx", None)
    if ctx_holder is not None:
        ctx_holder["ctx"] = ctx
    started = time.monotonic()
    try:
        final_state = graph.invoke(state, config={"recursion_limit": 50})
        result = QuestionResult.model_validate(final_state["result"])
    except Exception as exc:
        logger.error(
            "question %s failed (%s: %s); recording error status",
            question_id,
            type(exc).__name__,
            exc,
        )
        result = QuestionResult(
            question_id=question_id,
            field_path=gap.field_path,
            entity_context=gap.entity_context.model_dump(),
            status="error",
            rationale=f"{type(exc).__name__}: {exc}",
            steps_used=int(state.get("steps_used", 0)),
            gap_reason=gap.reason.value,
            error=str(exc),
        )
    duration_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "question_done question_id=%s field=%s status=%s steps=%s duration_ms=%d",
        question_id,
        gap.field_path,
        result.status,
        result.steps_used,
        duration_ms,
    )
    return result


def run_knowledge_agent(
    document: PaperDocument,
    record: dict[str, Any],
    gaps: list[Gap],
    field_schemas: dict[str, FieldDef],
    client: Any,
    config: KnowledgeAgentConfig,
    run_id: str | None = None,
    qa_cache: dict[str, QuestionResult] | None = None,
) -> tuple[list[QuestionResult], dict[str, Any]]:
    """Run the Knowledge Agent over all gaps for one paper.

    Rounds: round 1 answers all gaps; unresolved gaps (not_found / error) are
    retried in later rounds up to config.max_rounds. A Q&A cache keyed by
    (field_path, record_id, normalized question) is reused across questions.

    Returns (results, meta) where meta includes tool call counts and timing.
    """
    if qa_cache is None:
        qa_cache = {}
    tools = PaperTools(
        document,
        top_k=config.top_k,
        tool_result_max_chars=config.tool_result_max_chars,
    )
    prompts = PromptLibrary(config.prompts_dir)
    graph = build_knowledge_graph()
    # attach the context holder so run_question can inject per-paper deps
    ctx: NodeContext = NodeContext(
        tools=tools,
        prompts=prompts,
        client=client,
        config=config,
        run_id=run_id,
        paper_id=document.paper_id,
    )
    # Mutate the holder created by build_knowledge_graph so the node closures
    # (which captured that same dict) see the injected context.
    ctx_holder = getattr(graph, "_ka_ctx", None)
    if ctx_holder is None:
        ctx_holder = {}
        graph._ka_ctx = ctx_holder  # type: ignore[attr-defined]
    ctx_holder["ctx"] = ctx

    results: list[QuestionResult] = []
    pending = list(gaps)
    rounds_used = 0
    for round_no in range(1, max(1, config.max_rounds) + 1):
        if not pending:
            break
        rounds_used = round_no
        logger.info(
            "ka round start round=%d/%d pending=%d field=%s",
            round_no,
            config.max_rounds,
            len(pending),
            ",".join(sorted({g.field_path for g in pending})),
        )
        still_pending: list[Gap] = []
        for gap in pending:
            field_def = field_schemas.get(gap.field_path)
            if field_def is None:
                logger.warning("no field schema for %s; skipping", gap.field_path)
                continue
            question_id = f"{gap.field_path}:{gap.entity_context.record_id or 'na'}:r{round_no}"
            # cache lookup: same field + entity already answered this run
            cache_key = f"{gap.field_path}|{gap.entity_context.record_id or ''}"
            cached = qa_cache.get(cache_key)
            if cached is not None and cached.status in ("found", "conflicting"):
                logger.info(
                    "ka cache hit key=%s status=%s confidence=%.2f",
                    cache_key,
                    cached.status,
                    cached.confidence,
                )
                results.append(cached)
                continue
            logger.debug("ka cache miss key=%s round=%d", cache_key, round_no)
            result = run_question(graph, question_id, gap, field_def, document, ctx)
            results.append(result)
            if result.status in ("found", "conflicting"):
                qa_cache[cache_key] = result
            elif round_no < config.max_rounds:
                still_pending.append(gap)
                logger.info(
                    "ka retry queued field=%s record=%s round=%d status=%s",
                    gap.field_path,
                    gap.entity_context.record_id or "-",
                    round_no + 1,
                    result.status,
                )
        pending = still_pending

    meta = {
        "rounds_used": rounds_used,
        "tool_calls": dict(tools.call_counts),
        "questions_total": len(results),
        "by_status": _count_by_status(results),
    }
    logger.info(
        "ka done paper=%s meta=%s",
        document.paper_id,
        json.dumps(meta, default=str),
    )
    return results, meta


def _count_by_status(results: list[QuestionResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts
