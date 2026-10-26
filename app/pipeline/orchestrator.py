from __future__ import annotations

import asyncio
import json
import time

from app.agent.extraction_agent import run_paper_agent
from app.agent.ranker import rank_papers
from app.knowledge_agent.config import KnowledgeAgentConfig
from app.llm.client import LLMClient
from app.logging_setup import get_logger, set_run_id
from app.models import (
    ExtractionContext,
    Paper,
    PaperResult,
    PaperStatus,
    RunStatus,
    now_iso,
)
from app.pipeline import persistence
from app.pipeline.state import RunState
from app.sources import pubmed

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
        context._domain_extraction_rules = state.domain_extraction_rules
        ka_settings = KnowledgeAgentConfig.from_settings(state.settings)
        fetch_sem = asyncio.Semaphore(state.settings.fetch_concurrency)
        log.info("processing %d paper(s)", len(state.papers))
        for paper in state.papers:
            if state.cancelled:
                raise _Cancelled()
            if paper.ingest_error:
                log.warning(
                    "skipping paper=%s: ingest error %s", paper.external_id, paper.ingest_error
                )
                result = paper.to_result(
                    PaperStatus.FAILED,
                    stop_reason="ingest_error",
                    error=paper.ingest_error,
                )
                state.result.papers.append(result)
                await asyncio.to_thread(persistence.write_paper_row, run_id, result)
                await state.emitter.emit(
                    "ingest", "failed", f"{paper.external_id}: {paper.ingest_error}", severity="warn"
                )
                continue
            status, records, error, job_steps = await run_paper_agent(
                state, context, paper, fetch_sem
            )
            if ka_settings.enabled and records:
                try:
                    records = await _run_knowledge_agent_for_paper(
                        state, context, paper, records
                    )
                except Exception as ka_exc:
                    log.error(
                        "knowledge agent failed for paper=%s (%s: %s); keeping first-pass records",
                        paper.external_id,
                        type(ka_exc).__name__,
                        ka_exc,
                    )
            state.job_step_count = job_steps
            result = paper.to_result(
                PaperStatus(status),
                stop_reason=None if status == PaperStatus.ACCEPTED.value else error,
                records=records,
                error=error,
            )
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

        if state.cancelled:
            raise _Cancelled()

        await _write_dataset(state)

        state.result.completed_at = now_iso()
        state.result.duration_ms = int((time.monotonic() - started) * 1000)
        state.result.total_papers = len(state.result.papers)
        state.result.total_failed = sum(
            1 for p in state.result.papers if p.status == PaperStatus.FAILED
        )
        state.result.total_records = sum(
            len(p.records or []) for p in state.result.papers
        )
        state.result.status, state.result.error = _terminal_status(state.result.papers)
        usage = state.client.usage(run_id)
        state.result.llm_calls = usage.get("calls", 0)
        state.result.llm_tokens = usage.get("tokens", 0)
        state.result.llm_duration_ms = usage.get("duration_ms", 0)
        failed_calls = usage.get("failed_calls", 0)
        await asyncio.to_thread(
            persistence.update_run_row,
            run_id,
            status=state.result.status.value,
            total_papers=state.result.total_papers,
            total_records=state.result.total_records,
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
        set_run_id(None)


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


async def _run_knowledge_agent_for_paper(
    state: RunState,
    context: ExtractionContext,
    paper: Paper,
    records: list[dict],
) -> list[dict]:
    """Detect gaps in first-pass records, run the Knowledge Agent, merge back."""
    from app.knowledge_agent.config import KnowledgeAgentConfig
    from app.knowledge_agent.contracts import EntityContext, FieldDef, Gap, GapReason
    from app.knowledge_agent.document import document_from_paper
    from app.knowledge_agent.gap_detector import detect_gaps
    from app.knowledge_agent.graph import run_knowledge_agent
    from app.knowledge_agent.merge import merge_results

    ka_config = KnowledgeAgentConfig.from_settings(state.settings)
    document = document_from_paper(paper)
    if not document.raw_text().strip():
        log.warning("knowledge agent skipped for %s: no full text", paper.external_id)
        return records

    gaps = detect_gaps(records, context)
    if not gaps:
        log.info(
            "knowledge agent skip paper=%s reason=no_gaps records=%d",
            paper.external_id,
            len(records),
        )
        return records
    log.info(
        "knowledge agent start paper=%s gaps=%d records=%d policy=%s mode=%s max_rounds=%d",
        paper.external_id,
        len(gaps),
        len(records),
        ka_config.merge_policy,
        ka_config.mode,
        ka_config.max_rounds,
    )

    field_schemas = {
        f.name: FieldDef(
            name=f.name,
            description=f.description,
            type="string",
        )
        for f in context.fields
    }

    qa_cache: dict = {}
    merged_records: list[dict] = []
    ka_started = time.perf_counter()
    for idx, record in enumerate(records):
        record_gaps = [
            g
            for g in gaps
            if not g.entity_context.record_id
            or g.entity_context.record_id == str(record.get("record_id", idx))
        ]
        if not record_gaps:
            merged_records.append(record)
            continue
        results, meta = run_knowledge_agent(
            document=document,
            record=record,
            gaps=record_gaps,
            field_schemas=field_schemas,
            client=state.client,
            config=ka_config,
            run_id=state.run_id,
            qa_cache=qa_cache,
        )
        merged, report = merge_results(
            record,
            results,
            policy=ka_config.merge_policy,
            record_id=str(record.get("record_id", idx)),
        )
        log.info(
            "knowledge agent merge paper=%s record=%s actions=%s rounds=%s tool_calls=%s duration_ms=%d",
            paper.external_id,
            record.get("record_id", idx),
            report.summary(),
            meta.get("rounds_used"),
            json.dumps(meta.get("tool_calls", {}), sort_keys=True),
            int((time.perf_counter() - ka_started) * 1000),
        )
        merged_records.append(merged)
    log.info(
        "knowledge agent done paper=%s records=%d gaps=%d duration_ms=%d",
        paper.external_id,
        len(merged_records),
        len(gaps),
        int((time.perf_counter() - ka_started) * 1000),
    )
    return merged_records


def _terminal_status(papers: list[PaperResult]) -> tuple[RunStatus, str | None]:
    """Decide the final run status from per-paper outcomes.

    A run that produced nothing must never report success, and a run that lost
    some papers must not report a clean completion.
    """
    total = len(papers)
    failed = sum(1 for p in papers if p.status == PaperStatus.FAILED)
    if total and failed >= total:
        return RunStatus.FAILED, _failure_summary(papers)
    if failed:
        return RunStatus.PARTIAL, _failure_summary(papers)
    return RunStatus.COMPLETED, None


async def _prepare_query_papers(state: RunState) -> None:
    settings = state.settings
    n = settings.search_results_per_round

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

    target = n + 2
    selected = await rank_papers(state.client, state, pool, target)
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
            from app.fetcher import fetch_full_text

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

    fetched = await asyncio.gather(*(fetch_one(p) for p in selected))

    with_text = [p for p in fetched if p.full_text]
    without = [p for p in fetched if not p.full_text]
    if len(with_text) > n:
        overflow = with_text[n:]
        for paper in overflow:
            paper.ingest_error = "trimmed: fetch buffer exceeded target N"
        with_text = with_text[:n]
        log.info("trimmed %d fetched paper(s) beyond target N=%d", len(overflow), n)
    if len(with_text) < n and without:
        log.warning(
            "only %d of %d target paper(s) have full text; %d fetch(es) failed",
            len(with_text),
            n,
            len(without),
        )
        await state.emitter.emit(
            "fetch",
            "backfill",
            f"{len(with_text)} fetched; {len(without)} failed fetches could not be backfilled",
            severity="warn",
        )

    # Failed fetches must leave a durable per-paper record; otherwise the only
    # trace is a warn event and the run looks clean.
    for paper in without:
        result = paper.to_result(
            PaperStatus.FAILED,
            stop_reason="fetch_failed",
            error=paper.ingest_error,
        )
        state.result.papers.append(result)
        await asyncio.to_thread(persistence.write_paper_row, state.run_id, result)

    if not with_text:
        raise AllFetchesFailed(
            f"all {len(fetched)} selected paper(s) failed to fetch full text: "
            + ", ".join(
                f"{p.external_id} ({p.ingest_error})" for p in without[:5]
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


async def _write_dataset(state: RunState) -> None:
    if not state.dataset_name:
        return
    from app.pipeline import dataset_store

    dataset = await asyncio.to_thread(dataset_store.get_dataset, state.dataset_name)
    if dataset is None:
        log.warning("dataset %s no longer exists; skipping write", state.dataset_name)
        await state.emitter.emit(
            "dataset", "missing", f"dataset {state.dataset_name} no longer exists", severity="warn"
        )
        return

    field_names = [f["name"] for f in dataset["fields"]]
    rows: list[dict] = []
    for paper in state.result.papers:
        if paper.status != PaperStatus.ACCEPTED:
            continue
        for index, record in enumerate(paper.records or []):
            if record.get("_quarantine_reason"):
                continue
            row = {name: record.get(name) for name in field_names}
            row["external_id"] = paper.external_id
            row["title"] = paper.title
            row["year"] = paper.year
            row["doi"] = paper.doi
            row["record_index"] = index
            row["extracted_at"] = now_iso()
            rows.append(row)
    if not rows:
        log.info("no accepted records to write to dataset %s", state.dataset_name)
        await state.emitter.emit("dataset", "empty", "no accepted records to write")
        return

    written = await asyncio.to_thread(dataset_store.write_records, state.dataset_name, field_names, rows)
    log.info("wrote %d row(s) to dataset %s", written, state.dataset_name)
    await state.emitter.emit(
        "dataset", "written", f"wrote {written} row(s) to {state.dataset_name}"
    )
