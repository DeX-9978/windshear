from __future__ import annotations

import math

from mcp_extraction.domain.domains import domain_block
from mcp_extraction.llm import parsers
from mcp_extraction.llm.client import LLMClient, messages_from
from mcp_extraction.logging_setup import get_logger
from mcp_extraction.models import Paper
from mcp_extraction.pipeline.state import RunState

log = get_logger("agent.ranker")

# Max papers per single LLM ranking call.  At ~1 200 chars per abstract this
# keeps the prompt well under typical context-window limits.
_RANK_BATCH_SIZE = 50


async def _rank_one_batch(
    client: LLMClient,
    state: RunState,
    candidates: list[Paper],
    target: int,
    batch_label: str = "",
) -> list[Paper]:
    """Single LLM call that ranks `candidates` and returns up to `target` papers."""
    knowledge = state.domain_knowledge
    system = domain_block(knowledge)
    pool_lines = []
    for index, paper in enumerate(candidates, start=1):
        abstract = (paper.abstract or "").replace("\n", " ")[:1200]
        pool_lines.append(
            f"{index}. external_id='{paper.external_id}' title='{paper.title}'\n"
            f"   abstract: {abstract}"
        )
    label = f" {batch_label}" if batch_label else ""
    user = (
        f"You are ranking a pool of candidate papers{label} by title and abstract only "
        "(no full text yet) for\nrelevance to the extraction goal below.\n\n"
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
        log.warning("rank%s response unparseable: %s; keeping batch in pool order", label, exc)
        await state.emitter.emit(
            "rank", "warn",
            f"ranker{label} response unparseable; keeping batch in pool order",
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
    return ranked


async def rank_papers(
    client: LLMClient,
    state: RunState,
    candidates: list[Paper],
    target: int,
) -> list[Paper]:
    """Rank the search pool, returning up to `target` papers most-relevant first.

    For large pools (> _RANK_BATCH_SIZE) uses a two-pass approach:
      1. Rank each batch of _RANK_BATCH_SIZE papers, over-selecting per batch.
      2. Re-rank the combined batch winners to produce the final ordered list.

    Fallback: first `target` candidates in pool order, with a warn event.
    """
    if not candidates:
        log.info("rank skipped: empty candidate pool")
        return []
    if len(candidates) <= target:
        log.info(
            "rank skipped: pool=%d <= target=%d, keeping all", len(candidates), target
        )
        return list(candidates)

    log.info("rank start pool=%d target=%d", len(candidates), target)

    # --- single-batch fast path ---
    if len(candidates) <= _RANK_BATCH_SIZE:
        ranked = await _rank_one_batch(client, state, candidates, target)
        return await _finalise(ranked, candidates, target, state)

    # --- multi-batch path ---
    # Over-select from each batch so good papers aren't dropped before the
    # final pass.  Aim for 2× the final target spread across all batches,
    # but always keep at least 1 paper per batch.
    num_batches = math.ceil(len(candidates) / _RANK_BATCH_SIZE)
    per_batch_target = max(1, math.ceil(target * 2 / num_batches))

    log.info(
        "rank batched: pool=%d batches=%d per_batch_target=%d",
        len(candidates), num_batches, per_batch_target,
    )
    await state.emitter.emit(
        "rank", "info",
        f"ranking {len(candidates)}-paper pool in {num_batches} batches",
    )

    batch_winners: list[Paper] = []
    seen: set[str] = set()
    for i in range(num_batches):
        batch = candidates[i * _RANK_BATCH_SIZE : (i + 1) * _RANK_BATCH_SIZE]
        label = f"(batch {i + 1}/{num_batches})"
        winners = await _rank_one_batch(
            client, state, batch, per_batch_target, batch_label=label
        )
        for p in winners:
            if p.external_id not in seen:
                seen.add(p.external_id)
                batch_winners.append(p)
        log.info("rank %s: selected %d", label, len(winners))

    # Final re-rank pass on the combined batch winners
    if len(batch_winners) <= target:
        # All winners fit — sort pass unnecessary, return them directly.
        log.info("rank final: %d winners <= target %d, skipping re-rank", len(batch_winners), target)
        return await _finalise(batch_winners, candidates, target, state)

    log.info("rank final re-rank: pool=%d target=%d", len(batch_winners), target)
    await state.emitter.emit(
        "rank", "info",
        f"final re-rank of {len(batch_winners)} batch winners → top {target}",
    )
    ranked = await _rank_one_batch(client, state, batch_winners, target, batch_label="(final)")
    return await _finalise(ranked, candidates, target, state)


async def _finalise(
    ranked: list[Paper],
    candidates: list[Paper],
    target: int,
    state: RunState,
) -> list[Paper]:
    """Pad with pool-order candidates if the ranker under-selected, then log."""
    if not ranked:
        log.warning("rank returned no papers")
        await state.emitter.emit("rank", "warn", "ranker rejected every candidate paper")
        return []
    if len(ranked) < target:
        log.warning("rank selected only %d of %d; padding from pool order", len(ranked), target)
        await state.emitter.emit(
            "rank", "warn",
            f"ranker selected only {len(ranked)} of {target}; padding from pool order",
        )
        seen = {p.external_id for p in ranked}
        for paper in candidates:
            if len(ranked) >= target:
                break
            if paper.external_id not in seen:
                ranked.append(paper)
                seen.add(paper.external_id)
    log.info("rank done selected=%d", len(ranked))
    return ranked
