"""The six Knowledge Agent nodes.

Each node is a narrow function over KAgentState. LLM prompts come from files
via PromptLibrary; deterministic checks (quote existence, schema validation,
budgets) live in code here, not in prompts.
"""
from __future__ import annotations

import json
import re
from typing import Any

from app.knowledge_agent.contracts import FieldDef
from app.knowledge_agent.llm_io import (
    call_llm_json,
    call_llm_tools,
)
from app.knowledge_agent.prompt_loader import PromptLibrary
from app.knowledge_agent.state import KAgentState
from app.knowledge_agent.tools import PaperTools
from app.logging_setup import get_logger, log_preview

logger = get_logger("knowledge_agent.nodes")

_WS_RE = re.compile(r"\s+")


def quote_exists(quote: str, paper_text: str) -> bool:
    """Deterministic check: quote must literally exist in the paper text.

    Normalizes whitespace only (case-preserving).
    """
    if not quote or not quote.strip():
        return False
    norm_quote = _WS_RE.sub(" ", quote).strip()
    norm_paper = _WS_RE.sub(" ", paper_text)
    return norm_quote in norm_paper


def validate_answer(value: Any, field_def: dict[str, Any]) -> tuple[bool, str]:
    """Validate an answer against the field definition. Returns (ok, error)."""
    ftype = (field_def.get("type") or "string").lower()
    allowed = field_def.get("allowed_values") or []
    if value is None:
        return True, ""
    if ftype in ("number", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, f"expected number, got {type(value).__name__}"
    elif ftype == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, f"expected integer, got {type(value).__name__}"
    elif ftype == "boolean":
        if not isinstance(value, bool):
            return False, f"expected boolean, got {type(value).__name__}"
    elif ftype == "array":
        if not isinstance(value, list):
            return False, f"expected array, got {type(value).__name__}"
    elif ftype == "string":
        if not isinstance(value, str):
            return False, f"expected string, got {type(value).__name__}"
    if allowed and value not in allowed:
        return False, f"value {value!r} not in allowed values {allowed}"
    pattern = field_def.get("pattern")
    if pattern and isinstance(value, str):
        if not re.fullmatch(pattern, value):
            return False, f"value {value!r} does not match pattern {pattern!r}"
    return True, ""


class NodeContext:
    """Shared per-question dependencies passed to every node."""

    def __init__(
        self,
        *,
        tools: PaperTools,
        prompts: PromptLibrary,
        client: Any,
        config: Any,
        run_id: str | None = None,
        paper_id: str | None = None,
    ):
        self.tools = tools
        self.prompts = prompts
        self.client = client
        self.config = config
        self.run_id = run_id
        self.paper_id = paper_id
        self.paper_text = tools.document.raw_text()


# --------------------------------------------------------------------------
# question_builder
# --------------------------------------------------------------------------
def question_builder_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    field_def = state["field_def"]
    entity_context = state["entity_context"]
    first_pass = state["first_pass"]
    qid = state.get("question_id", "?")
    logger.info(
        "ka question_builder start question_id=%s field=%s mode=%s reason=%s current=%s",
        qid,
        state.get("field_path", "?"),
        ctx.config.question_builder_mode,
        first_pass.get("reason"),
        log_preview(first_pass.get("current_value")),
    )

    if ctx.config.question_builder_mode == "llm":
        try:
            rendered = ctx.prompts.render(
                "question_builder",
                field_definition=field_def,
                entity_context=entity_context,
                first_pass=first_pass,
                paper_title=state.get("paper_title", ""),
            )
            schema = {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            }
            parsed = call_llm_json(
                ctx.client,
                ctx.run_id,
                rendered,
                schema,
                max_tokens=ctx.config.max_tokens_question_builder,
                call_type="ka_question_builder",
                paper_id=ctx.paper_id,
                temperature=ctx.config.temperature,
            )
            question = str(parsed.get("question", "")).strip()
            if question:
                logger.info(
                    "ka question_builder llm question_id=%s question=%s",
                    qid,
                    log_preview(question),
                )
                return {"question": question}
            logger.warning("question_builder llm returned empty question; falling back to templated")
        except Exception as exc:
            logger.warning(
                "question_builder llm failed (%s: %s); falling back to templated",
                type(exc).__name__,
                exc,
            )

    # Templated mode (also the fallback): deterministic, no LLM.
    parts: list[str] = []
    name = field_def.get("name", "the field")
    description = field_def.get("description") or ""
    parts.append(f"What is the value of '{name}'" + (f" ({description})" if description else "") + "?")
    identity = entity_context.get("identity") or {}
    if identity:
        id_str = ", ".join(f"{k}={v}" for k, v in identity.items())
        parts.append(f"The question is about the entity: {id_str}.")
    if entity_context.get("description"):
        parts.append(f"Entity description: {entity_context['description']}")
    reason = first_pass.get("reason", "missing")
    current = first_pass.get("current_value")
    if reason == "missing" or current in (None, "", [], {}):
        parts.append("The first pass did not extract a value for this field.")
    else:
        parts.append(
            f"The first pass extracted {current!r} but flagged it as {reason}; verify or correct it."
        )
    allowed = field_def.get("allowed_values") or []
    if allowed:
        parts.append(f"Allowed values: {allowed}.")
    ftype = field_def.get("type", "string")
    parts.append(f"Answer type: {ftype}.")
    question = " ".join(parts)
    logger.info(
        "ka question_builder templated question_id=%s question=%s",
        qid,
        log_preview(question),
    )
    return {"question": question}


# --------------------------------------------------------------------------
# planner
# --------------------------------------------------------------------------
def planner_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    sections = [
        {"section_id": s["section_id"], "title": s.get("title", "")}
        for s in ctx.tools.document.list_sections()
    ]
    logger.info(
        "ka planner start question_id=%s field=%s sections=%d",
        state.get("question_id", "?"),
        state.get("field_path", "?"),
        len(sections),
    )
    rendered = ctx.prompts.render(
        "planner",
        question=state["question"],
        field_definition=state["field_def"],
        entity_context=state["entity_context"],
        sections=sections,
    )
    schema = {
        "type": "object",
        "properties": {
            "restated_question": {"type": "string"},
            "evidence_expectations": {"type": "array", "items": {"type": "string"}},
            "search_terms": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["restated_question", "evidence_expectations", "search_terms"],
    }
    try:
        parsed = call_llm_json(
            ctx.client,
            ctx.run_id,
            rendered,
            schema,
            max_tokens=ctx.config.max_tokens_planner,
            call_type="ka_planner",
            paper_id=ctx.paper_id,
            temperature=ctx.config.temperature,
        )
    except Exception as exc:
        logger.warning("planner failed (%s: %s); using question terms as fallback", type(exc).__name__, exc)
        parsed = {
            "restated_question": state["question"],
            "evidence_expectations": [],
            "search_terms": _terms_from_question(state["question"]),
        }
    search_terms = [str(t).strip() for t in parsed.get("search_terms", []) if str(t).strip()]
    if not search_terms:
        search_terms = _terms_from_question(state["question"])
    logger.info(
        "ka planner done question_id=%s terms=%s expectations=%d restated=%s",
        state.get("question_id", "?"),
        search_terms,
        len(parsed.get("evidence_expectations", [])),
        log_preview(parsed.get("restated_question", state["question"])),
    )
    return {
        "search_plan": {
            "restated_question": str(parsed.get("restated_question", state["question"])),
            "evidence_expectations": list(parsed.get("evidence_expectations", [])),
            "search_terms": search_terms,
        }
    }


def _terms_from_question(question: str) -> list[str]:
    """Fallback search terms: quoted phrases and identifier-like tokens."""
    terms: list[str] = []
    for phrase in re.findall(r'"([^"]{3,60})"', question):
        terms.append(phrase)
    for token in re.findall(r"\b[A-Z]\d+[A-Z]\b|\b[A-Za-z]{4,}\b", question):
        if token not in terms:
            terms.append(token)
    return terms[:8]


# --------------------------------------------------------------------------
# navigator
# --------------------------------------------------------------------------
def navigator_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    """Real tool-calling loop with a hard step budget enforced in code."""
    budget = int(ctx.config.max_steps_per_question)
    steps_used = int(state.get("steps_used", 0))
    tool_history: list[dict[str, Any]] = list(state.get("tool_history", []))
    passages: list[dict[str, Any]] = list(state.get("passages", []))
    sections = [
        {"section_id": s["section_id"], "title": s.get("title", "")}
        for s in ctx.tools.document.list_sections()
    ]

    if ctx.config.mode == "full_text":
        # Full-text mode: paper text is already in context; navigator just
        # collects the passages the reader will cite from.
        raw = ctx.tools.document.raw_text()
        passages = [{"section_id": "full_text", "location": {"start": 0, "end": len(raw)}, "text": raw}]
        logger.info(
            "ka navigator full_text question_id=%s chars=%d steps_used=%d",
            state.get("question_id", "?"),
            len(raw),
            steps_used,
        )
        return {"passages": passages, "steps_used": steps_used, "tool_history": tool_history}

    search_plan = state.get("search_plan", {})
    system = ctx.prompts.render(
        "navigator",
        question=state["question"],
        field_definition=state["field_def"],
        entity_context=state["entity_context"],
        search_plan=search_plan,
        sections=sections,
        steps_used=str(steps_used),
        steps_budget=str(budget),
        prior_findings=tool_history[-6:],
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Begin. Use the tools to find evidence for the question."},
    ]
    tool_specs = ctx.tools.openai_tool_specs()
    logger.info(
        "ka navigator start question_id=%s field=%s budget=%d steps_used=%d terms=%s",
        state.get("question_id", "?"),
        state.get("field_path", "?"),
        budget,
        steps_used,
        (search_plan or {}).get("search_terms"),
    )

    while steps_used < budget:
        response = call_llm_tools(
            ctx.client,
            ctx.run_id,
            messages,
            tool_specs,
            max_tokens=ctx.config.max_tokens_navigator,
            call_type="ka_navigator",
            paper_id=ctx.paper_id,
            temperature=ctx.config.temperature,
        )
        tool_calls = response.get("tool_calls") or []
        if not tool_calls:
            # model is done navigating
            logger.info(
                "ka navigator done question_id=%s steps_used=%d/%d tool_calls=%s passages=%d",
                state.get("question_id", "?"),
                steps_used,
                budget,
                json.dumps(ctx.tools.call_counts, sort_keys=True),
                len(passages),
            )
            break
        messages.append(
            {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments"]},
                    }
                    for tc in tool_calls
                ],
            }
        )
        for tc in tool_calls:
            if steps_used >= budget:
                tool_result = json.dumps({"error": "step budget exhausted"})
            else:
                try:
                    arguments = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else dict(tc["arguments"])
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                try:
                    tool_result = ctx.tools.dispatch(tc["name"], arguments)
                except Exception as exc:
                    tool_result = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
                steps_used += 1
            logger.info(
                "ka navigator tool question_id=%s step=%d/%d tool=%s args=%s result=%s",
                state.get("question_id", "?"),
                steps_used,
                budget,
                tc["name"],
                log_preview(arguments),
                log_preview(tool_result, 200),
            )
            tool_history.append(
                {"tool": tc["name"], "arguments": arguments, "result": tool_result, "step": steps_used}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_result,
                }
            )
            # collect search/read hits as candidate passages for the reader
            _collect_passages(tool_result, passages, ctx.config.tool_result_max_chars)

    return {"passages": passages, "steps_used": steps_used, "tool_history": tool_history}


def _collect_passages(tool_result: str, passages: list[dict[str, Any]], max_chars: int) -> None:
    try:
        data = json.loads(tool_result)
    except (json.JSONDecodeError, TypeError):
        return
    if not isinstance(data, dict):
        return
    if "hits" in data and isinstance(data["hits"], list):
        for hit in data["hits"]:
            passages.append(
                {
                    "section_id": hit.get("section_id"),
                    "location": hit.get("location", {}),
                    "text": hit.get("text", ""),
                }
            )
    elif "text" in data and "section_id" in data:
        text = data["text"]
        if len(text) > max_chars:
            text = text[:max_chars]
        passages.append(
            {
                "section_id": data.get("section_id"),
                "location": data.get("location", {}),
                "text": text,
            }
        )


# --------------------------------------------------------------------------
# reader
# --------------------------------------------------------------------------
def reader_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    passages = state.get("passages", [])
    logger.info(
        "ka reader start question_id=%s field=%s passages=%d",
        state.get("question_id", "?"),
        state.get("field_path", "?"),
        len(passages),
    )
    if not passages:
        return {
            "proposed_answer": None,
            "candidate_evidence": [],
            "reader_confidence": 0.0,
            "reader_rationale": "no passages were retrieved",
        }
    rendered = ctx.prompts.render(
        "reader",
        question=state["question"],
        field_definition=state["field_def"],
        entity_context=state["entity_context"],
        passages=passages,
    )
    schema = {
        "type": "object",
        "properties": {
            "proposed_answer": {},
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "quote": {"type": "string"},
                        "section_id": {"type": "string"},
                        "location": {"type": "object"},
                    },
                    "required": ["quote"],
                },
            },
            "confidence": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": ["proposed_answer", "evidence", "confidence", "rationale"],
    }
    try:
        parsed = call_llm_json(
            ctx.client,
            ctx.run_id,
            rendered,
            schema,
            max_tokens=ctx.config.max_tokens_reader,
            call_type="ka_reader",
            paper_id=ctx.paper_id,
            temperature=ctx.config.temperature,
        )
    except Exception as exc:
        logger.warning("reader failed (%s: %s)", type(exc).__name__, exc)
        return {
            "proposed_answer": None,
            "candidate_evidence": [],
            "reader_confidence": 0.0,
            "reader_rationale": f"reader error: {exc}",
        }
    evidence = []
    for item in parsed.get("evidence", []):
        if isinstance(item, dict) and item.get("quote"):
            evidence.append(
                {
                    "quote": str(item["quote"]),
                    "section_id": item.get("section_id"),
                    "location": item.get("location") or {},
                }
            )
    confidence = parsed.get("confidence", 0.0)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.0
    logger.info(
        "ka reader done question_id=%s answer=%s evidence=%d confidence=%.2f rationale=%s",
        state.get("question_id", "?"),
        log_preview(parsed.get("proposed_answer")),
        len(evidence),
        confidence,
        log_preview(parsed.get("rationale")),
    )
    return {
        "proposed_answer": parsed.get("proposed_answer"),
        "candidate_evidence": evidence,
        "reader_confidence": confidence,
        "reader_rationale": str(parsed.get("rationale", "")),
    }


# --------------------------------------------------------------------------
# verifier
# --------------------------------------------------------------------------
def verifier_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    evidence = state.get("candidate_evidence", [])
    proposed = state.get("proposed_answer")
    qid = state.get("question_id", "?")
    logger.info(
        "ka verifier start question_id=%s field=%s answer=%s evidence=%d",
        qid,
        state.get("field_path", "?"),
        log_preview(proposed),
        len(evidence),
    )

    # Deterministic check 1: every quote must literally exist in the paper.
    quote_check_ok = bool(evidence) and all(
        quote_exists(e.get("quote", ""), ctx.paper_text) for e in evidence
    )
    if evidence and not quote_check_ok:
        failed = [
            i
            for i, e in enumerate(evidence)
            if not quote_exists(e.get("quote", ""), ctx.paper_text)
        ]
        logger.info(
            "ka verifier quote_check question_id=%s ok=False failed_quotes=%s",
            qid,
            failed,
        )
    if proposed is None:
        return {
            "quote_check_ok": quote_check_ok,
            "verification": {
                "supported": False,
                "right_entity": False,
                "confidence": 0.0,
                "rationale": "no answer proposed",
            },
        }
    # Deterministic check 2: schema validation.
    schema_ok, schema_error = validate_answer(proposed, state["field_def"])
    if not quote_check_ok:
        logger.info(
            "ka verifier rejected question_id=%s reason=quote_check_failed",
            qid,
        )
        return {
            "quote_check_ok": quote_check_ok,
            "verification": {
                "supported": False,
                "right_entity": False,
                "confidence": 0.0,
                "rationale": "evidence quotes failed verbatim existence check"
                if evidence
                else "no evidence quotes",
            },
        }
    if not schema_ok:
        logger.info(
            "ka verifier rejected question_id=%s reason=schema_violation detail=%s",
            qid,
            log_preview(schema_error),
        )
        return {
            "quote_check_ok": quote_check_ok,
            "verification": {
                "supported": False,
                "right_entity": False,
                "confidence": 0.0,
                "rationale": f"answer failed schema validation: {schema_error}",
            },
        }

    # LLM judgment: does the evidence support the answer for the right entity?
    rendered = ctx.prompts.render(
        "verifier",
        question=state["question"],
        field_definition=state["field_def"],
        entity_context=state["entity_context"],
        proposed_answer=proposed,
        evidence=evidence,
    )
    schema = {
        "type": "object",
        "properties": {
            "supported": {"type": "boolean"},
            "right_entity": {"type": "boolean"},
            "confidence": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": ["supported", "right_entity", "confidence", "rationale"],
    }
    try:
        parsed = call_llm_json(
            ctx.client,
            ctx.run_id,
            rendered,
            schema,
            max_tokens=ctx.config.max_tokens_verifier,
            call_type="ka_verifier",
            paper_id=ctx.paper_id,
            temperature=ctx.config.temperature,
        )
    except Exception as exc:
        logger.warning("verifier llm failed (%s: %s); rejecting by default", type(exc).__name__, exc)
        parsed = {
            "supported": False,
            "right_entity": False,
            "confidence": 0.0,
            "rationale": f"verifier error: {exc}",
        }
    verification = {
        "supported": bool(parsed.get("supported", False)),
        "right_entity": bool(parsed.get("right_entity", False)),
        "confidence": max(0.0, min(1.0, float(parsed.get("confidence", 0.0) or 0.0))),
        "rationale": str(parsed.get("rationale", "")),
    }
    logger.info(
        "ka verifier llm question_id=%s supported=%s right_entity=%s confidence=%.2f rationale=%s",
        qid,
        verification["supported"],
        verification["right_entity"],
        verification["confidence"],
        log_preview(verification["rationale"]),
    )
    return {"quote_check_ok": quote_check_ok, "verification": verification}


# --------------------------------------------------------------------------
# router
# --------------------------------------------------------------------------
def router_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    steps_used = int(state.get("steps_used", 0))
    budget = int(ctx.config.max_steps_per_question)
    reformulations = int(state.get("reformulations", 0))
    max_reformulations = int(ctx.config.max_reformulations)
    verification = state.get("verification", {})
    qid = state.get("question_id", "?")
    logger.info(
        "ka router start question_id=%s field=%s steps=%d/%d reformulations=%d/%d supported=%s right_entity=%s",
        qid,
        state.get("field_path", "?"),
        steps_used,
        budget,
        reformulations,
        max_reformulations,
        verification.get("supported"),
        verification.get("right_entity"),
    )

    # Budget enforcement in code first: if out of steps or reformulations,
    # the LLM cannot extend the loop.
    can_reformulate = steps_used < budget and reformulations < max_reformulations

    decision: str
    reason: str
    if verification.get("supported") and verification.get("right_entity"):
        decision, reason = "answer", "verified evidence supports the answer"
    elif not can_reformulate:
        decision, reason = "give_up", "budget exhausted or verification failed without retry option"
    else:
        # LLM-assisted decision, bounded by the code-side budgets above.
        try:
            rendered = ctx.prompts.render(
                "router",
                question=state["question"],
                verification=verification,
                steps_used=str(steps_used),
                steps_budget=str(budget),
                reformulations=str(reformulations),
                max_reformulations=str(max_reformulations),
            )
            schema = {
                "type": "object",
                "properties": {
                    "decision": {"type": "string", "enum": ["answer", "reformulate", "give_up"]},
                    "reason": {"type": "string"},
                },
                "required": ["decision", "reason"],
            }
            parsed = call_llm_json(
                ctx.client,
                ctx.run_id,
                rendered,
                schema,
                max_tokens=ctx.config.max_tokens_router,
                call_type="ka_router",
                paper_id=ctx.paper_id,
                temperature=ctx.config.temperature,
            )
            raw = str(parsed.get("decision", "")).strip().lower()
            if raw in ("answer", "reformulate", "give_up"):
                decision = raw
            else:
                decision = "give_up"
            reason = str(parsed.get("reason", ""))
        except Exception as exc:
            logger.warning("router llm failed (%s: %s); giving up", type(exc).__name__, exc)
            decision, reason = "give_up", f"router error: {exc}"
        # code-side overrides after the LLM decision
        if decision == "answer" and not (verification.get("supported") and verification.get("right_entity")):
            decision, reason = "give_up", "cannot answer without verified evidence"
        if decision == "reformulate" and not can_reformulate:
            decision, reason = "give_up", "reformulation budget exhausted"

    logger.info(
        "ka router decision question_id=%s decision=%s reason=%s",
        qid,
        decision,
        log_preview(reason),
    )
    update: dict[str, Any] = {"decision": decision, "decision_reason": reason}
    if decision == "reformulate":
        # Must be recorded here: can_reformulate above reads this counter, so
        # leaving it at 0 lets the router loop until LangGraph's recursion limit.
        update["reformulations"] = reformulations + 1
        update["attempts"] = [
            *state.get("attempts", []),
            {
                "summary": f"attempt {reformulations + 1}: {reason}",
                "steps_used": steps_used,
            },
        ]
    return update

def finalize_node(state: KAgentState, ctx: NodeContext) -> dict[str, Any]:
    """Build the final QuestionResult from accumulated state."""
    verification = state.get("verification", {})
    evidence = state.get("candidate_evidence", [])
    candidates = list(state.get("candidates", []))
    attempts = list(state.get("attempts", []))
    steps_used = int(state.get("steps_used", 0))
    decision = state.get("decision", "give_up")
    proposed = state.get("proposed_answer")

    status: str
    answer: Any = None
    confidence = 0.0
    rationale_parts = list(state.get("decision_reason", "") and [state["decision_reason"]] or [])

    if decision == "answer" and verification.get("supported") and verification.get("right_entity"):
        # conflicting if multiple distinct verified candidates accumulated
        distinct = {json.dumps(c.get("value"), sort_keys=True, default=str) for c in candidates}
        distinct.add(json.dumps(proposed, sort_keys=True, default=str))
        if len(distinct) > 1:
            status = "conflicting"
            if proposed is not None:
                candidates.append(
                    {
                        "value": proposed,
                        "evidence": evidence,
                        "confidence": float(verification.get("confidence", 0.0)),
                    }
                )
            rationale_parts.append(
                "multiple distinct candidate values were found; returning all candidates"
            )
        else:
            status = "found"
            answer = proposed
            confidence = float(verification.get("confidence", 0.0))
        rationale_parts.append(str(verification.get("rationale", "")))
    else:
        status = "not_found"
        rationale_parts.append(
            str(verification.get("rationale", "")) or "no verified evidence found"
        )

    for attempt in attempts:
        rationale_parts.append(str(attempt.get("summary", "")))

    result = {
        "question_id": state["question_id"],
        "field_path": state["field_path"],
        "entity_context": state.get("entity_context", {}),
        "status": status,
        "answer": answer,
        "evidence": evidence,
        "confidence": confidence,
        "rationale": " ".join(p for p in rationale_parts if p),
        "steps_used": steps_used,
        "candidates": candidates,
        "gap_reason": (state.get("first_pass") or {}).get("reason"),
        "error": None,
    }
    logger.info(
        "ka finalize question_id=%s field=%s status=%s answer=%s confidence=%.2f steps=%d candidates=%d",
        state["question_id"],
        state["field_path"],
        status,
        log_preview(answer),
        confidence,
        steps_used,
        len(candidates),
    )
    return {"result": result}
