from __future__ import annotations

from mcp_extraction.domain.domains import domain_block
from mcp_extraction.llm import parsers
from mcp_extraction.llm.client import LLMClient, messages_from
from mcp_extraction.logging_setup import get_logger
from mcp_extraction.models import Paper
from mcp_extraction.pipeline.state import RunState

log = get_logger("agent.ranker")


async def rank_papers(
    client: LLMClient,
    state: RunState,
    candidates: list[Paper],
    target: int,
) -> list[Paper]:
    """ONE LLM call to rank the search pool (not part of agent step budgets).

    Returns up to `target` papers, most-relevant first.
    Fallback: first `target` candidates in pool order, with a warn event.
    """
    if not candidates:
        log.info("rank skipped: empty candidate pool")
        return []
    if len(candidates) < target:
        log.info(
            "rank skipped: pool=%d <= target=%d, keeping all", len(candidates), target
        )
        return list(candidates)

    log.info("rank start pool=%d target=%d", len(candidates), target)

    knowledge = state.domain_knowledge
    system = domain_block(knowledge)
    pool_lines = []
    for index, paper in enumerate(candidates, start=1):
        abstract = (paper.abstract or "").replace("\n", " ")[:1200]
        pool_lines.append(
            f"{index}. external_id='{paper.external_id}' title='{paper.title}'\n"
            f"   abstract: {abstract}"
        )
    user = (
        "You are ranking a pool of candidate papers by title and abstract only (no full text yet) for\n"
        "relevance to the extraction goal below.\n\n"
        f"End goal for this extraction: {state.context.goal}\n"
        f"User query: {state.query}\n\n"
        f"Candidate pool ({len(candidates)} papers):\n"
        + "\n".join(pool_lines)
        + "\n\n"
        f"Select ONLY papers genuinely relevant to the goal, ordered most-relevant first, up to {target} papers.\n"
        "Reject off-topic, review-only, or insufficiently relevant papers. If fewer than "
        f"{target} are relevant,\nselect only those.\n\n"
        "Respond ONLY with a single flat JSON object of this exact shape:\n"
        '{"selected": [{"external_id": "...", "reason": "..."}], "rejected_note": "..."}\n'
        '"selected" must use the exact external_id strings shown above, ordered by relevance '
        "(most relevant first)."
    )
    raw = await client.chat(
        state.run_id,
        messages_from(system, user),
        max_tokens=4000,
        call_type="rank",
        log_prompts=state.log_prompts,
    )
    try:
        obj = parsers.parse_json_object(raw)
        selected = obj.get("selected")
        if not isinstance(selected, list):
            raise ValueError("selected is not a list")
    except ValueError as exc:
        log.warning("rank response unparseable: %s; falling back to pool order", exc)
        await state.emitter.emit(
            "rank",
            "warn",
            "ranker response unparseable; falling back to first candidates",
        )
        return list(candidates[:target])

    by_id = {p.external_id: p for p in candidates}
    ranked: list[Paper] = []
    for item in selected:
        if not isinstance(item, dict):
            continue
        external_id = item.get("external_id")
        paper = by_id.get(external_id)
        if paper is None or paper in ranked:
            continue
        paper.triage_reason = str(item.get("reason") or "").strip() or None
        ranked.append(paper)
        if len(ranked) >= target:
            break
    if not ranked:
        note = str(obj.get("rejected_note") or "").strip()
        log.warning("rank rejected every candidate: %s", note or "(no note)")
        await state.emitter.emit(
            "rank",
            "warn",
            "ranker rejected every candidate paper"
            + (f": {note}" if note else ""),
        )
        return []
    if len(ranked) < target:
        log.warning(
            "rank selected only %d of %d; padding from pool order", len(ranked), target
        )
        await state.emitter.emit(
            "rank",
            "warn",
            f"ranker selected only {len(ranked)} of {target}; padding from pool order",
        )
        for paper in candidates:
            if len(ranked) >= target:
                break
            if paper not in ranked:
                ranked.append(paper)
    log.info(
        "rank done selected=%d ids=%s",
        len(ranked),
        [p.external_id for p in ranked],
    )
    return ranked
