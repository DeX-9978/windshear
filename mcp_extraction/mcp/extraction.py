"""Extraction MCP server — exposes the windshear extraction pipeline as MCP tools.

Returns: run status/counts, literature metadata (external_id, title, year, doi),
extracted field values, and per-record review info (record_id, quarantine_reason,
reviewer_verdict, reviewer_note). All records from accepted papers are returned —
quarantined and non-quarantined — so callers decide how to process them. Pipeline
internals (stop_reason, triage_reason, llm_calls, per-paper errors) are never
returned to callers. Zip archives are backend-only audit artifacts.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp_extraction.config import settings
from mcp_extraction.logging_setup import configure_logging, get_logger
from mcp_extraction.models import Paper, RunRequest
from mcp_extraction.pdf_text import extract_text, validate_upload
from mcp_extraction.pipeline import filestore, persistence
from mcp_extraction.pipeline.filestore import escape_tsv
from mcp_extraction.pipeline.registry import registry

log = get_logger("mcp.extraction")


@asynccontextmanager
async def _lifespan(server):
    configure_logging()
    await asyncio.to_thread(filestore.sweep_old_runs, settings.event_retention_days)
    log.info("extraction MCP server started")
    yield
    from mcp_extraction.fetcher import aclose as close_fetcher
    from mcp_extraction.sources import pubmed
    await pubmed.aclose()
    await close_fetcher()
    log.info("extraction MCP server stopped")


mcp = FastMCP("windshear-extraction", lifespan=_lifespan)


@mcp.tool()
async def run_extraction_query(
    query: str,
    context: dict[str, Any],
    dataset_name: str | None = None,
    log_prompts: bool = False,
    max_papers: int | None = None,
) -> dict[str, Any]:
    """
    Start a PubMed query extraction run.

    context must be: {goal: str, fields: [{name, description}], multi_record: bool (optional)}.
    max_papers overrides the SEARCH_RESULTS_PER_ROUND env setting for this run.
    Returns {run_id, status} immediately. Poll get_run(run_id) until status is
    'completed', 'partial', 'failed', or 'cancelled'.
    """
    from mcp_extraction.domain.domains import detect, get_extraction_rules, get_knowledge
    from mcp_extraction.pipeline.orchestrator import execute_run
    from mcp_extraction.pipeline.state import RunState

    try:
        req = RunRequest(query=query, context=context, dataset_name=dataset_name, log_prompts=log_prompts)
    except Exception as exc:
        return {"error": str(exc)}

    if dataset_name:
        from mcp_extraction.pipeline import dataset_store
        if not dataset_store.dataset_exists(dataset_name):
            return {"error": f"unknown dataset {dataset_name!r}"}

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id,
        input_type="query",
        query=req.query,
        context=req.context,
        dataset_name=dataset_name,
        log_prompts=log_prompts,
        papers=[],
    )
    if max_papers is not None and max_papers > 0:
        state.max_papers = max_papers
    goal_text = req.context.goal + " " + " ".join(f.description for f in req.context.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)
    registry.register(state)
    asyncio.create_task(execute_run(state))
    return {"run_id": run_id, "status": "pending"}


@mcp.tool()
async def run_extraction_pdf(
    pdf_base64: str,
    context: dict[str, Any],
    dataset_name: str | None = None,
    log_prompts: bool = False,
) -> dict[str, Any]:
    """
    Start a PDF extraction run. pdf_base64 is a single base64-encoded PDF.

    context must be: {goal: str, fields: [{name, description}], multi_record: bool (optional)}.
    Returns {run_id, status} immediately.
    """
    import base64

    from mcp_extraction.domain.domains import detect, get_extraction_rules, get_knowledge
    from mcp_extraction.pipeline.orchestrator import execute_run
    from mcp_extraction.pipeline.state import RunState

    try:
        data = base64.b64decode(pdf_base64)
    except Exception as exc:
        return {"error": f"invalid base64: {exc}"}

    try:
        context_obj = RunRequest(query="pdf-upload", context=context).context
    except Exception as exc:
        return {"error": f"invalid context: {exc}"}

    upload_error = validate_upload(data, settings.upload_max_bytes)
    if upload_error:
        return {"error": upload_error}

    text, parse_error = extract_text(data)
    digest = hashlib.sha1(data).hexdigest()[:12]
    external_id = f"pdf:{digest}"
    first_line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    title = first_line[:120] or "PDF upload"
    paper = Paper(external_id=external_id, title=title, source="pdf", full_text=text, ingest_error=parse_error)

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id, input_type="pdf", query=None,
        context=context_obj, dataset_name=dataset_name,
        log_prompts=log_prompts, papers=[paper],
    )
    goal_text = context_obj.goal + " " + " ".join(f.description for f in context_obj.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)
    registry.register(state)
    asyncio.create_task(execute_run(state))
    return {"run_id": run_id, "status": "pending"}


@mcp.tool()
async def get_run(run_id: str) -> dict[str, Any]:
    """
    Get the result of an extraction run.

    Returns {run_id, status, total_records, total_papers, records: [...]}.
    Each record contains literature metadata (external_id, title, year, doi),
    the extracted fields, and review info (record_id, quarantine_reason,
    reviewer_verdict, reviewer_note). All records from accepted papers are
    returned — quarantined and non-quarantined — so the caller decides how to
    process them further. Poll until status is 'completed', 'partial',
    'failed', or 'cancelled'.
    """
    state = registry.get(run_id)
    if state is not None:
        field_names = [f.name for f in state.context.fields]
        records = persistence.get_clean_records(run_id, field_names)
        return {
            "run_id": run_id,
            "status": state.result.status.value,
            "total_records": len(records),
            "total_papers": len(state.result.papers),
            "records": records,
        }

    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None:
        return {"error": f"run {run_id} not found"}

    context_data = run_row.get("context") or {}
    if isinstance(context_data, str):
        try:
            context_data = json.loads(context_data)
        except Exception:
            context_data = {}
    field_names = [f["name"] for f in context_data.get("fields", [])]

    records = await asyncio.to_thread(persistence.get_clean_records, run_id, field_names)
    return {
        "run_id": run_id,
        "status": run_row.get("status"),
        "total_records": len(records),
        "total_papers": run_row.get("total_papers", 0),
        "records": records,
    }


@mcp.tool()
async def get_run_events(run_id: str, since: int = 0) -> dict[str, Any]:
    """Get ordered pipeline progress events. Use `since` to poll incrementally."""
    state = registry.get(run_id)
    if state is not None:
        events = [e for e in state.emitter.snapshot() if (e.id or 0) > since]
        return {"run_id": run_id, "events": [e.model_dump() for e in events]}
    rows = await asyncio.to_thread(persistence.get_event_rows, run_id, since)
    for row in rows:
        row["paper_id"] = row.pop("paper_external_id", None)
    return {"run_id": run_id, "events": rows}


@mcp.tool()
async def cancel_run(run_id: str) -> dict[str, Any]:
    """Request cooperative cancellation of an in-progress run."""
    state = registry.get(run_id)
    if state is None:
        return {"error": f"run {run_id} not found or already finished"}
    registry.cancel(run_id)
    return {"run_id": run_id, "cancelled": True}


@mcp.tool()
async def create_dataset(
    name: str,
    fields: list[dict[str, Any]],
    description: str | None = None,
) -> dict[str, Any]:
    """
    Register a dataset. fields: [{name, description}].
    Returns {name, created: true} or {error}.
    """
    from mcp_extraction.models import DatasetCreate
    from mcp_extraction.pipeline import dataset_store

    try:
        req = DatasetCreate(name=name, description=description, fields=fields)
    except Exception as exc:
        return {"error": str(exc)}

    if await asyncio.to_thread(dataset_store.dataset_exists, name):
        return {"error": f"dataset {name!r} already exists"}

    await asyncio.to_thread(dataset_store.create_dataset, req)
    return {"name": name, "created": True}


@mcp.tool()
async def list_datasets() -> dict[str, Any]:
    """List registered datasets."""
    from mcp_extraction.pipeline import dataset_store
    datasets = await asyncio.to_thread(dataset_store.list_datasets)
    return {"datasets": datasets}


@mcp.tool()
async def get_dataset_records(
    name: str,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """
    Get paged records from a dataset.
    Returns {name, count, records: [{external_id, title, year, doi, <fields...>}]}.
    """
    from mcp_extraction.pipeline import dataset_store
    if not await asyncio.to_thread(dataset_store.dataset_exists, name):
        return {"error": f"dataset {name!r} not found"}
    count, records = await asyncio.to_thread(dataset_store.get_records, name, limit, offset)
    return {"name": name, "count": count, "records": records}


_META_COLS = ["external_id", "title", "year", "doi"]
_REVIEW_COLS = ["record_id", "quarantine_reason", "reviewer_verdict", "reviewer_note"]


def _records_to_tsv(records: list[dict], field_names: list[str]) -> str:
    cols = _META_COLS + _REVIEW_COLS + field_names
    lines = ["\t".join(cols)]
    for rec in records:
        lines.append("\t".join(escape_tsv(rec.get(c)) for c in cols))
    return "\n".join(lines) + "\n"


@mcp.tool()
async def get_run_tsv(run_id: str) -> dict[str, Any]:
    """
    Get extraction results as a TSV string with one column per extracted field.

    Returns {run_id, status, tsv} where tsv has a header row followed by one
    data row per record. Columns: external_id, title, year, doi, record_id,
    quarantine_reason, reviewer_verdict, reviewer_note, then the extracted
    fields. All records from accepted papers are returned — quarantined and
    non-quarantined — so the caller decides how to process them further.
    Poll until status is not 'pending' or 'running'.
    """
    state = registry.get(run_id)
    if state is not None:
        field_names = [f.name for f in state.context.fields]
        records = persistence.get_clean_records(run_id, field_names)
        return {
            "run_id": run_id,
            "status": state.result.status.value,
            "tsv": _records_to_tsv(records, field_names),
        }

    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None:
        return {"error": f"run {run_id} not found"}

    context_data = run_row.get("context") or {}
    if isinstance(context_data, str):
        try:
            context_data = json.loads(context_data)
        except Exception:
            context_data = {}
    field_names = [f["name"] for f in context_data.get("fields", [])]

    records = await asyncio.to_thread(persistence.get_clean_records, run_id, field_names)
    return {
        "run_id": run_id,
        "status": run_row.get("status"),
        "tsv": _records_to_tsv(records, field_names),
    }


if __name__ == "__main__":
    mcp.run()
