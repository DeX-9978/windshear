from __future__ import annotations

import asyncio
import time

from mcp_extraction.agent.extraction_agent import run_paper_agent
from mcp_extraction.agent.ranker import rank_papers
from mcp_extraction.llm.client import LLMClient
from mcp_extraction.logging_setup import get_logger, set_run_id
from mcp_extraction.models import (
    ExtractionContext,
    Paper,
    PaperResult,
    PaperStatus,
    RunStatus,
    now_iso,
)
from mcp_extraction.pipeline import filestore, persistence
from mcp_extraction.pipeline.state import RunState
from mcp_extraction.sources import pubmed

log = get_logger("pipeline.orchestrator")


async def execute_run(state: RunState) -> None:
    """Top-level orchestration for one run. Runs as an asyncio task."""
    started = time.monotonic()
    run_id = state.run_id
    set_run_id(run_id)
    log.info(
        "run start run_id=%s input_type=%s dataset=%s goal=%r",
        run_id,
        state.input_type,
        state.dataset_name,
        (state.context.goal or "")[:200],
    )
    try:
        await asyncio.to_thread(
            persistence.create_run_row,
            run_id,
            input_type=state.input_type,
            query=state.query,
            context=state.context.model_dump(),
            dataset_name=state.dataset_name,
            max_papers=state.max_papers,
            owner=getattr(state, "owner", "_local"),
        )
        await state.emitter.emit(
            "run", "start", f"run started ({state.input_type})", context={"goal": state.context.goal}
        )
        await asyncio.to_thread(
            persistence.update_run_row,
            run_id,
            status=RunStatus.EXTRACTING.value,
            domain=state.domain,
        )

        if state.input_type == "query":
            await _prepare_query_papers(state)
        else:
            await _validate_pdf_papers(state)

        if state.cancelled:
            raise _Cancelled()

        state.result.status = RunStatus.EXTRACTING
        await asyncio.to_thread(
            persistence.update_run_row, run_id, status=RunStatus.EXTRACTING.value
        )

        context: ExtractionContext = state.context
        # Domain extraction rules ride on the context as a private attribute so
        # every prompt builder can inject them without changing signatures.
        from mcp_extraction.agent import derive

        context._domain_post_processors = derive.resolve_post_processors(context, state.domain)
        # Rules are filtered against the resolved processors so a rule whose
        # consumer was skipped (e.g. effect_direction without residue fields)
        # never reaches the extraction or review prompts.
        context._domain_extraction_rules = derive.filter_extraction_rules(
            state.domain_extraction_rules, context._domain_post_processors
        )
        from mcp_extraction.domain.domains import get_field_specs, get_table_row_patterns
        context._domain_field_specs = get_field_specs(state.domain)
        context._table_row_patterns = get_table_row_patterns(state.domain)
        await _resolve_identity(state, context)
        fetch_sem = asyncio.Semaphore(state.settings.fetch_concurrency)
        paper_sem = asyncio.Semaphore(state.settings.paper_concurrency)
        lock = asyncio.Lock()
        log.info("processing %d paper(s) (concurrency=%d)", len(state.papers), state.settings.paper_concurrency)

        async def _run_one_paper(paper: Paper) -> None:
            async with paper_sem:
                if state.cancelled:
                    return
                if paper.ingest_error:
                    log.warning(
                        "skipping paper=%s: ingest error %s", paper.external_id, paper.ingest_error
                    )
                    result = paper.to_result(
                        PaperStatus.FAILED,
                        stop_reason="ingest_error",
                        error=paper.ingest_error,
                    )
                    async with lock:
                        state.result.papers.append(result)
                    await asyncio.to_thread(persistence.write_paper_row, run_id, result)
                    await state.emitter.emit(
                        "ingest", "failed", f"{paper.external_id}: {paper.ingest_error}", severity="warn"
                    )
                    return
                status, records, error, job_steps = await run_paper_agent(
                    state, context, paper, fetch_sem
                )
                result = paper.to_result(
                    PaperStatus(status),
                    stop_reason=None if status == PaperStatus.ACCEPTED.value else error,
                    records=records,
                    error=error,
                )
                async with lock:
                    state.job_step_count = job_steps
                    state.result.papers.append(result)
                await asyncio.to_thread(persistence.write_paper_row, run_id, result)
                log.info(
                    "paper done external_id=%s status=%s records=%d error=%s",
                    paper.external_id,
                    status,
                    len(records or []),
                    error,
                )
                await state.emitter.emit(
                    "paper",
                    "done",
                    f"{paper.external_id}: {status} ({len(records or [])} records)",
                    paper_id=paper.external_id,
                )

        await asyncio.gather(*(_run_one_paper(p) for p in state.papers), return_exceptions=True)

        if state.cancelled:
            raise _Cancelled()

        # Top-up: if fewer papers than the target yielded records, process more
        # candidates from the remaining ranked pool one at a time.
        if state.input_type == "query" and state.ranked_pool_remaining:
            n_target = state.max_papers or state.settings.search_results_per_round
            papers_with_records = sum(
                1 for p in state.result.papers
                if p.status == PaperStatus.ACCEPTED and p.records
            )
            if papers_with_records < n_target:
                log.info(
                    "top-up: %d/%d papers have records; %d candidate(s) in pool",
                    papers_with_records, n_target, len(state.ranked_pool_remaining),
                )
                await state.emitter.emit(
                    "paper", "topup_start",
                    f"{papers_with_records}/{n_target} papers yielded records; "
                    f"trying up to {len(state.ranked_pool_remaining)} more candidate(s)",
                )
                while papers_with_records < n_target and state.ranked_pool_remaining and not state.cancelled:
                    candidate = await _fetch_next_from_pool(state, fetch_sem)
                    if candidate is None:
                        break
                    await _run_one_paper(candidate)
                    new_result = next(
                        (p for p in reversed(state.result.papers) if p.external_id == candidate.external_id),
                        None,
                    )
                    if new_result and new_result.status == PaperStatus.ACCEPTED and new_result.records:
                        papers_with_records += 1
                        log.info(
                            "top-up: %s added %d records (%d/%d)",
                            candidate.external_id, len(new_result.records), papers_with_records, n_target,
                        )
                if papers_with_records < n_target:
                    log.info(
                        "top-up exhausted: %d/%d papers have records",
                        papers_with_records, n_target,
                    )
                    await state.emitter.emit(
                        "paper", "topup_exhausted",
                        f"pool exhausted after top-up: {papers_with_records}/{n_target} papers with records",
                        severity="warn",
                    )

        if state.cancelled:
            raise _Cancelled()

        await _write_dataset(state)
        await _write_run_tsv(state)

        state.result.completed_at = now_iso()
        state.result.duration_ms = int((time.monotonic() - started) * 1000)
        state.result.total_papers = len(state.result.papers)
        state.result.total_failed = sum(
            1 for p in state.result.papers if p.status == PaperStatus.FAILED
        )
        state.result.total_records = sum(
            len(p.records or []) for p in state.result.papers
        )
        state.result.status, state.result.error = _terminal_status(
            state.result.papers, target_n=state.max_papers
        )
        usage = state.client.usage(run_id)
        state.result.llm_calls = usage.get("calls", 0)
        state.result.llm_tokens = usage.get("tokens", 0)
        state.result.llm_duration_ms = usage.get("duration_ms", 0)
        failed_calls = usage.get("failed_calls", 0)
        total_accepted = total_flagged = total_rejected = 0
        for p in state.result.papers:
            for r in p.records or []:
                v = r.get("_reviewer_verdict")
                if v == "accept":
                    total_accepted += 1
                elif v == "flag":
                    total_flagged += 1
                elif v == "reject":
                    total_rejected += 1
        await asyncio.to_thread(
            persistence.update_run_row,
            run_id,
            status=state.result.status.value,
            total_papers=state.result.total_papers,
            total_records=state.result.total_records,
            total_records_accepted=total_accepted,
            total_records_flagged=total_flagged,
            total_records_rejected=total_rejected,
            total_failed=state.result.total_failed,
            error=state.result.error,
            completed_at=state.result.completed_at,
            duration_ms=state.result.duration_ms,
        )
        log.info(
            "run complete run_id=%s status=%s papers=%d failed=%d records=%d "
            "llm_calls=%d failed_calls=%d tokens=%d duration_ms=%d",
            run_id,
            state.result.status.value,
            state.result.total_papers,
            state.result.total_failed,
            state.result.total_records,
            state.result.llm_calls,
            failed_calls,
            state.result.llm_tokens,
            state.result.duration_ms,
        )
        if failed_calls:
            log.warning(
                "run %s finished with %d failed LLM call(s) out of %d",
                run_id,
                failed_calls,
                state.result.llm_calls,
            )
            await state.emitter.emit(
                "run",
                "llm_failures",
                f"{failed_calls} of {state.result.llm_calls} LLM call(s) failed during this run",
                context={"failed_calls": failed_calls, "calls": state.result.llm_calls},
                severity="warn",
            )
        await state.emitter.emit(
            "run",
            "complete",
            f"run {state.result.status.value}: {state.result.total_papers} papers, "
            f"{state.result.total_records} records"
            + (
                f", {state.result.total_failed} failed"
                if state.result.total_failed
                else ""
            ),
        )
    except _Cancelled:
        state.result.status = RunStatus.CANCELLED
        state.result.completed_at = now_iso()
        state.result.duration_ms = int((time.monotonic() - started) * 1000)
        state.result.total_papers = len(state.result.papers)
        state.result.total_records = sum(len(p.records or []) for p in state.result.papers)
        usage = state.client.usage(run_id)
        state.result.llm_calls = usage.get("calls", 0)
        state.result.llm_tokens = usage.get("tokens", 0)
        state.result.llm_duration_ms = usage.get("duration_ms", 0)
        await asyncio.to_thread(
            persistence.update_run_row,
            run_id,
            status=RunStatus.CANCELLED.value,
            completed_at=state.result.completed_at,
            duration_ms=state.result.duration_ms,
            total_papers=state.result.total_papers,
            total_records=state.result.total_records,
        )
        await state.emitter.emit("run", "cancel", "run cancelled")
        log.warning("run cancelled run_id=%s after %d ms", run_id, state.result.duration_ms)
    except (NoRelevantPapers, AllFetchesFailed) as exc:
        state.result.status = RunStatus.FAILED
        state.result.error = str(exc)
        state.result.completed_at = now_iso()
        state.result.duration_ms = int((time.monotonic() - started) * 1000)
        state.result.total_papers = len(state.result.papers)
        state.result.total_failed = sum(
            1 for p in state.result.papers if p.status == PaperStatus.FAILED
        )
        state.result.total_records = sum(
            len(p.records or []) for p in state.result.papers
        )
        usage = state.client.usage(run_id)
        state.result.llm_calls = usage.get("calls", 0)
        state.result.llm_tokens = usage.get("tokens", 0)
        state.result.llm_duration_ms = usage.get("duration_ms", 0)
        log.warning("run produced no extractable papers run_id=%s: %s", run_id, state.result.error)
        await asyncio.to_thread(
            persistence.update_run_row,
            run_id,
            status=RunStatus.FAILED.value,
            error=state.result.error,
            total_papers=state.result.total_papers,
            total_failed=state.result.total_failed,
            total_records=state.result.total_records,
            completed_at=state.result.completed_at,
            duration_ms=state.result.duration_ms,
        )
        await state.emitter.emit(
            "run", "fail", f"run failed: {state.result.error}", severity="error"
        )
    except Exception as exc:
        state.result.status = RunStatus.FAILED
        state.result.error = f"{type(exc).__name__}: {exc}"
        state.result.completed_at = now_iso()
        state.result.duration_ms = int((time.monotonic() - started) * 1000)
        usage = state.client.usage(run_id)
        state.result.llm_calls = usage.get("calls", 0)
        state.result.llm_tokens = usage.get("tokens", 0)
        state.result.llm_duration_ms = usage.get("duration_ms", 0)
        log.exception("run failed run_id=%s: %s", run_id, state.result.error)
        await asyncio.to_thread(
            persistence.update_run_row,
            run_id,
            status=RunStatus.FAILED.value,
            error=state.result.error,
            completed_at=state.result.completed_at,
            duration_ms=state.result.duration_ms,
        )
        await state.emitter.emit(
            "run", "fail", f"run failed: {state.result.error}", severity="error"
        )
    finally:
        try:
            await asyncio.to_thread(filestore.zip_run_dir, run_id)
        except Exception as exc:  # noqa: BLE001 - zipping must never mask the run result
            log.error("failed to zip run dir run_id=%s: %s: %s", run_id, type(exc).__name__, exc)
        set_run_id(None)


async def _resolve_identity(state: RunState, context: ExtractionContext) -> None:
    """Fix the identity key for this run and tell the caller how it was chosen."""
    from mcp_extraction.domain.domains import resolve_identity_fields

    fields, source = resolve_identity_fields(context, state.domain)
    if source in ("flag", "pack"):
        context.identity_fields = fields
    warn = source == "default" and context.multi_record and len(context.fields) > 1
    log.log(
        30 if warn else 20,
        "identity fields=%s source=%s",
        fields,
        source,
    )
    await state.emitter.emit(
        "run",
        "identity",
        f"identity fields {fields} (from {source})"
        + (
            "; single-field key, so records that differ only in other fields will be merged"
            if warn
            else ""
        ),
        context={"fields": fields, "source": source},
        severity="warn" if warn else "info",
    )


class _Cancelled(Exception):
    pass


class NoRelevantPapers(Exception):
    """Raised when the search/rank stage yields nothing worth extracting."""


class AllFetchesFailed(Exception):
    """Raised when papers were selected but none yielded full text."""


def _failure_summary(papers: list[PaperResult]) -> str:
    failed = [p for p in papers if p.status == PaperStatus.FAILED]
    shown = ", ".join(
        f"{p.external_id} ({p.stop_reason or 'failed'})" for p in failed[:5]
    )
    if len(failed) > 5:
        shown += f", +{len(failed) - 5} more"
    return f"{len(failed)} of {len(papers)} paper(s) failed: {shown}"


def _terminal_status(
    papers: list[PaperResult], target_n: int | None = None
) -> tuple[RunStatus, str | None]:
    """Decide the final run status from per-paper outcomes.

    A run that produced nothing must never report success, and a run that lost
    some papers must not report a clean completion.

    When target_n is given (a max_articles cap), fetch failures that come from
    the over-fetched pool are not counted against the run: if the number of
    successfully extracted papers meets the target, the status is COMPLETED.
    Pool-level failures are expected overhead, not a user-visible shortfall.
    """
    total = len(papers)
    failed = sum(1 for p in papers if p.status == PaperStatus.FAILED)
    succeeded = total - failed
    if total and failed >= total:
        return RunStatus.FAILED, _failure_summary(papers)
    if failed:
        # If a target was set and we met it, fetch failures are pool overhead.
        if target_n is not None and succeeded >= target_n:
            return RunStatus.COMPLETED, None
        return RunStatus.PARTIAL, _failure_summary(papers)
    return RunStatus.COMPLETED, None


async def _fetch_next_from_pool(state: RunState, fetch_sem: asyncio.Semaphore) -> Paper | None:
    """Pop candidates from the ranked pool until one has full text.

    Papers that already have full_text (pre-fetched trimmed candidates) are
    returned immediately. Fetch failures are recorded as FAILED and the loop
    continues. Returns None when the pool is exhausted.
    """
    from mcp_extraction.fetcher import fetch_full_text

    while state.ranked_pool_remaining:
        candidate = state.ranked_pool_remaining.pop(0)
        if candidate.full_text:
            return candidate
        async with fetch_sem:
            result = await fetch_full_text(candidate)
        if result.text:
            candidate.full_text = result.text
            log.info(
                "top-up fetch ok paper=%s chars=%d via=%s",
                candidate.external_id, result.char_count, result.content_type,
            )
            await state.emitter.emit(
                "fetch", "success",
                f"{candidate.external_id}: {result.char_count} chars via {result.content_type}",
                paper_id=candidate.external_id,
            )
            return candidate
        candidate.ingest_error = result.error or "fetch failed"
        log.warning(
            "top-up fetch failed paper=%s error=%s",
            candidate.external_id, result.error,
        )
        await state.emitter.emit(
            "fetch", "failure",
            f"{candidate.external_id}: {result.error}",
            paper_id=candidate.external_id,
            severity="warn",
        )
        failed = candidate.to_result(
            PaperStatus.FAILED, stop_reason="fetch_failed", error=candidate.ingest_error
        )
        state.result.papers.append(failed)
        await asyncio.to_thread(persistence.write_paper_row, state.run_id, failed)
    return None


async def _prepare_query_papers(state: RunState) -> None:
    settings = state.settings
    n = state.max_papers or settings.search_results_per_round

    state.result.status = RunStatus.RANKING
    await asyncio.to_thread(
        persistence.update_run_row, state.run_id, status=RunStatus.RANKING.value
    )

    pool_size = n * settings.search_pool_multiplier
    identifier = pubmed.identifier_term(state.query)
    if identifier:
        # A bare PMID/PMCID/DOI must be looked up exactly. Reformulating it makes
        # PubMed match the literal words "PMID"/"pubmed" and bury the real paper.
        state.reformulated_query = identifier
        await asyncio.to_thread(
            persistence.update_run_row,
            state.run_id,
            reformulated_query=state.reformulated_query,
        )
        log.info("query is an identifier; direct lookup term=%r", identifier)
        await state.emitter.emit(
            "query",
            "identifier",
            f"query is an identifier; looking up {identifier} directly",
            context={"term": identifier},
        )
        await state.emitter.emit(
            "query", "search", f"searching PubMed (pool target {pool_size})"
        )
        pool = await pubmed.search_identifier(identifier, pool_size)
    else:
        variants = await state.client.reformulate_query(
            state.run_id, state.query, log_prompts=state.log_prompts
        )
        state.reformulated_query = "; ".join(variants)
        await asyncio.to_thread(
            persistence.update_run_row,
            state.run_id,
            reformulated_query=state.reformulated_query,
        )
        log.info("query reformulated into %d variants: %s", len(variants), variants)
        await state.emitter.emit(
            "query",
            "reformulate",
            f"reformulated into {len(variants)} variants",
            context={"variants": variants},
        )

        await state.emitter.emit(
            "query", "search", f"searching PubMed (pool target {pool_size})"
        )
        pool = await pubmed.search_variants(variants, pool_size)

    log.info("pubmed pool size=%d (target %d)", len(pool), pool_size)
    await state.emitter.emit("query", "pool", f"PubMed pool: {len(pool)} unique papers")
    if not pool:
        raise NoRelevantPapers(
            f"PubMed returned no results for query {state.query!r}"
        )

    # Rank the full pool so the batch fetch loop can greedily pick exactly n
    # papers with full text, using the ranker's ordering as the priority queue.
    selected = await rank_papers(state.client, state, pool, len(pool))
    log.info(
        "ranking selected %d paper(s): %s",
        len(selected),
        [p.external_id for p in selected],
    )
    if not selected:
        raise NoRelevantPapers(
            f"no relevant papers found for query {state.query!r} "
            f"(ranker rejected all {len(pool)} candidate(s))"
        )

    if state.dataset_name:
        from mcp_extraction.pipeline import dataset_store
        existing_ids = await asyncio.to_thread(
            dataset_store.get_existing_external_ids, state.dataset_name
        )
        if existing_ids:
            before = len(selected)
            selected = [p for p in selected if p.external_id not in existing_ids]
            skipped = before - len(selected)
            if skipped:
                log.info(
                    "dedup: skipping %d paper(s) already in dataset %s",
                    skipped, state.dataset_name,
                )
                await state.emitter.emit(
                    "rank", "dedup",
                    f"skipped {skipped} paper(s) already in dataset {state.dataset_name!r}",
                    context={"skipped": skipped, "existing": skipped},
                )
        if not selected:
            log.info(
                "all ranked papers already in dataset %s; run complete with 0 new records",
                state.dataset_name,
            )
            await state.emitter.emit(
                "rank", "dedup",
                f"all selected papers already in dataset {state.dataset_name!r}; nothing new to extract",
            )
            state.papers = []
            return

    await state.emitter.emit(
        "rank",
        "selected",
        f"ranked {len(selected)} papers for extraction",
        context={
            "picks": [
                {"external_id": p.external_id, "reason": p.triage_reason}
                for p in selected
            ]
        },
    )

    state.result.status = RunStatus.FETCHING
    await asyncio.to_thread(
        persistence.update_run_row, state.run_id, status=RunStatus.FETCHING.value
    )
    sem = asyncio.Semaphore(settings.fetch_concurrency)

    async def fetch_one(paper: Paper) -> Paper:
        async with sem:
            from mcp_extraction.fetcher import fetch_full_text

            result = await fetch_full_text(paper)
        if result.text:
            paper.full_text = result.text
            log.info(
                "fetch ok paper=%s chars=%d via=%s",
                paper.external_id,
                result.char_count,
                result.content_type,
            )
            await state.emitter.emit(
                "fetch",
                "success",
                f"{paper.external_id}: {result.char_count} chars via {result.content_type}",
                paper_id=paper.external_id,
            )
        else:
            paper.ingest_error = result.error or "fetch failed"
            log.warning(
                "fetch failed paper=%s error=%s attempts=%s",
                paper.external_id,
                result.error,
                result.attempts,
            )
            await state.emitter.emit(
                "fetch",
                "failure",
                f"{paper.external_id}: {result.error}",
                paper_id=paper.external_id,
                severity="warn",
            )
        return paper

    # Fetch ranked candidates in batches of fetch_concurrency, in rank order,
    # stopping as soon as n papers have full text. This guarantees exactly n
    # extracted papers even when some fetches fail, without fetching more than
    # necessary.
    with_text: list[Paper] = []
    failed_fetch: list[Paper] = []
    trimmed: list[Paper] = []  # fetched ok but beyond the initial n — reusable for top-up
    remaining_pool_start = len(selected)
    batch_size = settings.fetch_concurrency
    for batch_start in range(0, len(selected), batch_size):
        if len(with_text) >= n:
            remaining_pool_start = batch_start
            break
        batch = selected[batch_start : batch_start + batch_size]
        results = await asyncio.gather(*(fetch_one(p) for p in batch))
        for paper in results:
            if paper.full_text:
                if len(with_text) < n:
                    with_text.append(paper)
                else:
                    # Hit n mid-batch; keep for the top-up pool rather than discarding.
                    trimmed.append(paper)
            else:
                failed_fetch.append(paper)

    # Pre-fetched trimmed papers go first (already have full text); unfetched
    # remainder follows in rank order. Both are available for the top-up phase.
    state.ranked_pool_remaining = trimmed + selected[remaining_pool_start:]

    if len(with_text) < n and failed_fetch:
        log.warning(
            "only %d of %d target paper(s) have full text; %d fetch(es) failed",
            len(with_text),
            n,
            len(failed_fetch),
        )
        await state.emitter.emit(
            "fetch",
            "shortfall",
            f"{len(with_text)} of {n} target paper(s) fetched; "
            f"{len(failed_fetch)} failed",
            severity="warn",
        )

    # Failed fetches must leave a durable per-paper record; otherwise the only
    # trace is a warn event and the run looks clean.
    for paper in failed_fetch:
        result = paper.to_result(
            PaperStatus.FAILED,
            stop_reason="fetch_failed",
            error=paper.ingest_error,
        )
        state.result.papers.append(result)
        await asyncio.to_thread(persistence.write_paper_row, state.run_id, result)

    if not with_text:
        raise AllFetchesFailed(
            f"all {len(failed_fetch)} selected paper(s) failed to fetch full text: "
            + ", ".join(
                f"{p.external_id} ({p.ingest_error})" for p in failed_fetch[:5]
            )
        )

    state.papers = with_text
    log.info("selected %d paper(s) for extraction", len(state.papers))


async def _validate_pdf_papers(state: RunState) -> None:
    for paper in state.papers:
        if paper.ingest_error:
            await state.emitter.emit(
                "ingest",
                "failed",
                f"{paper.external_id}: {paper.ingest_error}",
                paper_id=paper.external_id,
                severity="warn",
            )


async def _write_run_tsv(state: RunState) -> None:
    """Write clean records to output/<run_id>.tsv for MCP resource access."""
    field_names = [f.name for f in state.context.fields]
    records = await asyncio.to_thread(persistence.get_clean_records, state.run_id, field_names)
    if not records:
        return
    _meta = ["external_id", "title", "year", "doi"]
    _review = ["record_id", "quarantine_reason", "reviewer_verdict", "reviewer_note"]
    cols = _meta + _review + field_names
    rows = [[rec.get(c) for c in cols] for rec in records]
    path = filestore.run_tsv_path(state.run_id)
    await asyncio.to_thread(filestore.write_tsv, path, cols, rows)
    log.info("wrote run TSV run_id=%s records=%d", state.run_id, len(records))


async def _write_dataset(state: RunState) -> None:
    if not state.dataset_name:
        return
    from mcp_extraction.pipeline import dataset_store

    dataset = await asyncio.to_thread(dataset_store.get_dataset, state.dataset_name)
    if dataset is None:
        log.warning("dataset %s no longer exists; skipping write", state.dataset_name)
        await state.emitter.emit(
            "dataset", "missing", f"dataset {state.dataset_name} no longer exists", severity="warn"
        )
        return

    field_names = [f["name"] for f in dataset["fields"]]
    from mcp_extraction.pipeline.persistence import NOT_DEFINED_SENTINEL

    rows: list[dict] = []
    for paper in state.result.papers:
        if paper.status != PaperStatus.ACCEPTED:
            continue
        for index, record in enumerate(paper.records or []):
            if record.get("_quarantine_reason"):
                continue
            row = {}
            for name in field_names:
                value = record.get(name)
                row[name] = value if value not in (None, "") else NOT_DEFINED_SENTINEL
            row["external_id"] = paper.external_id
            row["title"] = paper.title
            row["year"] = paper.year
            row["doi"] = paper.doi
            row["record_index"] = index
            row["extracted_at"] = now_iso()
            row["reviewer_verdict"] = record.get("_reviewer_verdict")
            row["reviewer_note"] = record.get("_reviewer_note")
            rows.append(row)
    if not rows:
        log.info("no accepted records to write to dataset %s", state.dataset_name)
        await state.emitter.emit("dataset", "empty", "no accepted records to write")
        return

    rowids = await asyncio.to_thread(
        dataset_store.write_records, state.dataset_name, field_names, rows
    )
    written = len(rowids)
    log.info("wrote %d row(s) to dataset %s", written, state.dataset_name)
    await state.emitter.emit(
        "dataset", "written", f"wrote {written} row(s) to {state.dataset_name}"
    )


