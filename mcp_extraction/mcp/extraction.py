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
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp_extraction.pipeline.state import RunState

from mcp.server.fastmcp import FastMCP

from mcp_extraction.config import settings
from mcp_extraction.logging_setup import configure_logging, get_logger
from mcp_extraction.models import Paper, RunRequest
from mcp_extraction.pdf_text import extract_text, validate_upload
from mcp_extraction.pipeline import filestore, persistence
from mcp_extraction.pipeline.filestore import escape_tsv
from mcp_extraction.pipeline.registry import registry


def _build_auth():
    """Return (token_verifier, auth_settings) when OAuth is configured, else (None, None)."""
    if not settings.oauth_enabled or not settings.oauth_issuer:
        return None, None
    from mcp.server.auth.settings import AuthSettings
    from security.token_verifier import JWTTokenVerifier

    jwks_uri = settings.oauth_jwks_uri or f"{settings.oauth_issuer.rstrip('/')}/.well-known/jwks.json"
    verifier = JWTTokenVerifier(settings.oauth_issuer, settings.oauth_audience, jwks_uri)
    auth = AuthSettings(
        issuer_url=settings.oauth_issuer,  # type: ignore[arg-type]
        resource_server_url=settings.oauth_resource_server_url or None,  # type: ignore[arg-type]
        validate_token_resource=False,
    )
    return verifier, auth


_token_verifier, _auth_settings = _build_auth()

from security.job_store import ConcurrencyGate

_extraction_gate = ConcurrencyGate(
    max_global=settings.max_concurrent_runs_global,
    max_per_user=settings.max_concurrent_runs_per_user,
)
# Runs that are queued but not yet started: run_id → RunState
_pending_extraction_runs: dict[str, Any] = {}

log = get_logger("mcp.extraction")

EXTRACTION_DISCLAIMER = (
    "These records were extracted by an AI pipeline and have not been independently "
    "verified. All extracted data must be reviewed by a qualified human expert before "
    "use in research, clinical, or decision-making contexts."
)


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


async def _run_extraction_with_gate(state: "RunState") -> None:
    """Wrapper around execute_run that releases the gate slot when the run ends."""
    from mcp_extraction.pipeline.orchestrator import execute_run

    # Ensure the state is in the in-memory registry before execution begins.
    # (For the initial submit path registry.register is called by the caller;
    # for dequeued runs we register here, just before the run starts.)
    registry.register(state)
    try:
        await execute_run(state)
    finally:
        next_item = _extraction_gate.release(state.run_id)
        if next_item:
            next_id, _ = next_item
            next_state = _pending_extraction_runs.pop(next_id, None)
            if next_state is not None:
                asyncio.create_task(_run_extraction_with_gate(next_state))


mcp = FastMCP(
    "windshear-extraction",
    host=settings.host,
    port=settings.port,
    token_verifier=_token_verifier,
    auth=_auth_settings,
    lifespan=_lifespan,
)


def _read_path(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


@mcp.resource("windshear://output/{run_id}", mime_type="text/tab-separated-values")
async def run_output_resource(run_id: str) -> str:
    """TSV export of clean records for a completed extraction run."""
    content = await asyncio.to_thread(_read_path, filestore.run_tsv_path(run_id))
    if content is None:
        return f"# Run {run_id}: output not yet available\n"
    return content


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
    from mcp_extraction.pipeline.state import RunState
    from security.user import get_user_id

    user_id = get_user_id()

    try:
        req = RunRequest(query=query, context=context, dataset_name=dataset_name, log_prompts=log_prompts)
    except Exception as exc:
        return {"error": str(exc)}

    if dataset_name:
        from mcp_extraction.pipeline import dataset_store
        ds_meta = await asyncio.to_thread(dataset_store.get_dataset, dataset_name)
        if ds_meta is None:
            return {"error": f"unknown dataset {dataset_name!r}"}
        if ds_meta.get("owner", "_local") != user_id:
            return {"error": f"dataset {dataset_name!r} not found"}

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id,
        input_type="query",
        query=req.query,
        context=req.context,
        dataset_name=dataset_name,
        log_prompts=log_prompts,
        papers=[],
        owner=user_id,
    )
    if max_papers is not None and max_papers > 0:
        state.max_papers = max_papers
    goal_text = req.context.goal + " " + " ".join(f.description for f in req.context.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)

    started, queue_pos = _extraction_gate.submit(run_id, user_id)
    if started:
        asyncio.create_task(_run_extraction_with_gate(state))
        return {"run_id": run_id, "status": "pending", "output_resource_uri": f"windshear://output/{run_id}"}
    _pending_extraction_runs[run_id] = state
    return {"run_id": run_id, "status": "queued", "queue_position": queue_pos,
            "message": f"server is busy — your run is queued at position {queue_pos}"}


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
    from mcp_extraction.pipeline.state import RunState
    from security.user import get_user_id

    user_id = get_user_id()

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
        owner=user_id,
    )
    goal_text = context_obj.goal + " " + " ".join(f.description for f in context_obj.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)

    started, queue_pos = _extraction_gate.submit(run_id, user_id)
    if started:
        asyncio.create_task(_run_extraction_with_gate(state))
        return {"run_id": run_id, "status": "pending", "output_resource_uri": f"windshear://output/{run_id}"}
    _pending_extraction_runs[run_id] = state
    return {"run_id": run_id, "status": "queued", "queue_position": queue_pos,
            "message": f"server is busy — your run is queued at position {queue_pos}"}


_TERMINAL_STATUSES = {"completed", "partial", "failed", "cancelled"}


@mcp.tool()
async def get_run(run_id: str, limit: int = 200, offset: int = 0) -> dict[str, Any]:
    """
    Get the result of an extraction run.

    Returns {run_id, status, max_papers, total_papers, total_records,
    offset, has_more, records: [...]}.
    - max_papers: the article count the user requested (null = no limit set).
    - total_papers: papers processed in total (includes those that failed full-text fetch).
    - total_records: data records successfully extracted.
    - limit: max records to return per call (default 200). Use limit=0 for a pure status/count
      poll with no records returned.
    - offset: starting index for pagination. When has_more is true, call again with
      offset += limit to retrieve the next page.
    - queue_position: set when status is 'queued'; 1-based position in the waiting queue.

    ALWAYS report results in exactly this two-part format (no more, no less):

    Part 1 — completion line:
      "Run complete (<run_id>): <max_papers> articles extracted successfully."
      Use "partial extraction" instead of "extracted successfully" when status == 'partial'.
      If max_papers is null, omit the article count and write "extraction complete".

    Part 2 — detail line (always include, even on success):
      When max_papers is set:
        "<total_records> records extracted."
      When max_papers is null:
        "<total_records> records extracted from <total_papers> papers."

    Do not add any other sentences, counts, or commentary.

    Each record contains literature metadata (external_id, title, year, doi),
    extracted fields, and review info (record_id, quarantine_reason,
    reviewer_verdict, reviewer_note). All records from accepted papers are
    returned — quarantined and non-quarantined — so the caller decides how to
    process them further. Poll until status is 'completed', 'partial',
    'failed', or 'cancelled'. When has_more is true, call get_records with
    increasing offset to retrieve remaining records.
    """
    from security.user import get_user_id

    user_id = get_user_id()

    # Queued runs are not yet in the registry.
    pending_state = _pending_extraction_runs.get(run_id)
    if pending_state is not None and pending_state.owner == user_id:
        pos = _extraction_gate.queue_position(run_id)
        return {
            "run_id": run_id,
            "status": "queued",
            "queue_position": pos,
            "message": f"run is queued at position {pos} — waiting for a free slot",
        }

    state = registry.get(run_id, owner=user_id)
    if state is not None:
        field_names = [f.name for f in state.context.fields]
        total = persistence.count_clean_records(run_id)
        records = (
            persistence.get_clean_records_page(run_id, field_names, offset, limit)
            if limit > 0
            else []
        )
        has_more = (offset + limit) < total if limit > 0 else total > 0
        status_val = state.result.status.value
        result: dict[str, Any] = {
            "run_id": run_id,
            "status": status_val,
            "max_papers": state.max_papers,
            "total_papers": len(state.result.papers),
            "total_records": total,
            "offset": offset,
            "has_more": has_more,
            "records": records,
            "disclaimer": EXTRACTION_DISCLAIMER,
        }
        if status_val in _TERMINAL_STATUSES:
            result["output_resource_uri"] = f"windshear://output/{run_id}"
            result["output_file"] = f"{run_id}.tsv"
        return result

    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None or run_row.get("owner", "_local") != user_id:
        return {"error": f"run {run_id} not found"}

    run_row = await asyncio.to_thread(persistence.infer_run_status, run_id, run_row)
    run_row.pop("_status_inferred", None)

    context_data = run_row.get("context") or {}
    if isinstance(context_data, str):
        try:
            context_data = json.loads(context_data)
        except Exception:
            context_data = {}
    field_names = [f["name"] for f in context_data.get("fields", [])]

    total = await asyncio.to_thread(persistence.count_clean_records, run_id)
    records = (
        await asyncio.to_thread(
            persistence.get_clean_records_page, run_id, field_names, offset, limit
        )
        if limit > 0
        else []
    )
    has_more = (offset + limit) < total if limit > 0 else total > 0
    status_val = run_row.get("status")
    result = {
        "run_id": run_id,
        "status": status_val,
        "max_papers": run_row.get("max_papers"),
        "total_papers": run_row.get("total_papers", 0),
        "total_records": total,
        "offset": offset,
        "has_more": has_more,
        "records": records,
        "disclaimer": EXTRACTION_DISCLAIMER,
    }
    if status_val in _TERMINAL_STATUSES:
        result["output_resource_uri"] = f"windshear://output/{run_id}"
        result["output_file"] = f"{run_id}.tsv"
    return result


@mcp.tool()
async def get_records(run_id: str, offset: int = 0, limit: int = 200) -> dict[str, Any]:
    """
    Get a page of extraction records for a completed run.

    Returns {run_id, status, total_records, offset, limit, has_more, records, disclaimer}.
    Returns {error} if the run is still in progress or not found.
    Call repeatedly with offset += limit until has_more is false to retrieve all records.
    """
    from security.user import get_user_id

    user_id = get_user_id()
    state = registry.get(run_id, owner=user_id)
    if state is not None:
        status = state.result.status.value
        if status not in _TERMINAL_STATUSES:
            return {"error": f"run {run_id} still in progress (status: {status})"}
        field_names = [f.name for f in state.context.fields]
        total = persistence.count_clean_records(run_id)
        records = persistence.get_clean_records_page(run_id, field_names, offset, limit)
        return {
            "run_id": run_id,
            "status": status,
            "total_records": total,
            "offset": offset,
            "limit": limit,
            "has_more": (offset + limit) < total,
            "records": records,
            "disclaimer": EXTRACTION_DISCLAIMER,
        }

    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None or run_row.get("owner", "_local") != user_id:
        return {"error": f"run {run_id} not found"}

    run_row = await asyncio.to_thread(persistence.infer_run_status, run_id, run_row)
    run_row.pop("_status_inferred", None)
    status = run_row.get("status")
    if status not in _TERMINAL_STATUSES:
        return {"error": f"run {run_id} still in progress (status: {status})"}

    context_data = run_row.get("context") or {}
    if isinstance(context_data, str):
        try:
            context_data = json.loads(context_data)
        except Exception:
            context_data = {}
    field_names = [f["name"] for f in context_data.get("fields", [])]

    total = await asyncio.to_thread(persistence.count_clean_records, run_id)
    records = await asyncio.to_thread(
        persistence.get_clean_records_page, run_id, field_names, offset, limit
    )
    return {
        "run_id": run_id,
        "status": status,
        "total_records": total,
        "offset": offset,
        "limit": limit,
        "has_more": (offset + limit) < total,
        "records": records,
        "disclaimer": EXTRACTION_DISCLAIMER,
    }


@mcp.tool()
async def get_run_events(run_id: str, since: int = 0) -> dict[str, Any]:
    """Get ordered pipeline progress events. Use `since` to poll incrementally."""
    from security.user import get_user_id

    user_id = get_user_id()
    state = registry.get(run_id, owner=user_id)
    if state is not None:
        events = [e for e in state.emitter.snapshot() if (e.id or 0) > since]
        return {"run_id": run_id, "events": [e.model_dump() for e in events]}
    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None or run_row.get("owner", "_local") != user_id:
        return {"run_id": run_id, "events": []}
    rows = await asyncio.to_thread(persistence.get_event_rows, run_id, since)
    for row in rows:
        row["paper_id"] = row.pop("paper_external_id", None)
    return {"run_id": run_id, "events": rows}


@mcp.tool()
async def cancel_run(run_id: str) -> dict[str, Any]:
    """Request cooperative cancellation of an in-progress or queued run."""
    from security.user import get_user_id

    user_id = get_user_id()

    # Handle queued (not yet started) runs.
    pending_state = _pending_extraction_runs.get(run_id)
    if pending_state is not None and pending_state.owner == user_id:
        if _extraction_gate.cancel_queued(run_id, user_id):
            _pending_extraction_runs.pop(run_id, None)
            return {"run_id": run_id, "cancelled": True, "was_queued": True}

    state = registry.get(run_id, owner=user_id)
    if state is None:
        return {"error": f"run {run_id} not found or already finished"}
    registry.cancel(run_id, owner=user_id)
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
    from security.user import get_user_id

    user_id = get_user_id()

    try:
        req = DatasetCreate(name=name, description=description, fields=fields)
    except Exception as exc:
        return {"error": str(exc)}

    existing = await asyncio.to_thread(dataset_store.get_dataset, name)
    if existing is not None:
        # Treat a name owned by another user as "not found" to avoid enumeration.
        if existing.get("owner", "_local") != user_id:
            return {"error": f"dataset {name!r} already exists"}
        return {"error": f"dataset {name!r} already exists"}

    await asyncio.to_thread(dataset_store.create_dataset, req, user_id)
    return {"name": name, "created": True}


@mcp.tool()
async def list_datasets() -> dict[str, Any]:
    """List registered datasets."""
    from mcp_extraction.pipeline import dataset_store
    from security.user import get_user_id

    user_id = get_user_id()
    datasets = await asyncio.to_thread(dataset_store.list_datasets, user_id)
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
    from security.user import get_user_id

    user_id = get_user_id()
    meta = await asyncio.to_thread(dataset_store.get_dataset, name)
    if meta is None or meta.get("owner", "_local") != user_id:
        return {"error": f"dataset {name!r} not found"}
    count, records = await asyncio.to_thread(dataset_store.get_records, name, limit, offset)
    return {"name": name, "count": count, "records": records, "disclaimer": EXTRACTION_DISCLAIMER}


_META_COLS = ["external_id", "title", "year", "doi"]
_REVIEW_COLS = ["record_id", "quarantine_reason", "reviewer_verdict", "reviewer_note"]


def _records_to_tsv(records: list[dict], field_names: list[str]) -> str:
    cols = _META_COLS + _REVIEW_COLS + field_names
    lines = ["\t".join(cols)]
    for rec in records:
        lines.append("\t".join(escape_tsv(rec.get(c)) for c in cols))
    return "\n".join(lines) + "\n"


@mcp.tool()
async def get_run_tsv(run_id: str, offset: int = 0, limit: int = 0) -> dict[str, Any]:
    """
    Get extraction results as a TSV string with one column per extracted field.

    Returns {run_id, status, total_records, offset, has_more, tsv, disclaimer}.
    tsv has a header row followed by data rows. Columns: external_id, title, year, doi,
    record_id, quarantine_reason, reviewer_verdict, reviewer_note, then extracted fields.
    All records from accepted papers are returned (quarantined and non-quarantined).

    limit=0 (default) returns all records (backward-compatible). When limit > 0, returns
    up to limit rows starting at offset; each page includes the header row. When has_more
    is true, call again with offset += limit to get the next page.
    Poll until status is not 'pending' or 'running'.
    """
    from security.user import get_user_id

    user_id = get_user_id()
    state = registry.get(run_id, owner=user_id)
    if state is not None:
        field_names = [f.name for f in state.context.fields]
        total = persistence.count_clean_records(run_id)
        if limit > 0:
            records = persistence.get_clean_records_page(run_id, field_names, offset, limit)
            has_more = (offset + limit) < total
        else:
            records = persistence.get_clean_records(run_id, field_names)
            has_more = False
        return {
            "run_id": run_id,
            "status": state.result.status.value,
            "total_records": total,
            "offset": offset,
            "has_more": has_more,
            "tsv": _records_to_tsv(records, field_names),
            "disclaimer": EXTRACTION_DISCLAIMER,
        }

    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None or run_row.get("owner", "_local") != user_id:
        return {"error": f"run {run_id} not found"}

    run_row = await asyncio.to_thread(persistence.infer_run_status, run_id, run_row)
    run_row.pop("_status_inferred", None)

    context_data = run_row.get("context") or {}
    if isinstance(context_data, str):
        try:
            context_data = json.loads(context_data)
        except Exception:
            context_data = {}
    field_names = [f["name"] for f in context_data.get("fields", [])]

    total = await asyncio.to_thread(persistence.count_clean_records, run_id)
    if limit > 0:
        records = await asyncio.to_thread(
            persistence.get_clean_records_page, run_id, field_names, offset, limit
        )
        has_more = (offset + limit) < total
    else:
        records = await asyncio.to_thread(persistence.get_clean_records, run_id, field_names)
        has_more = False
    return {
        "run_id": run_id,
        "status": run_row.get("status"),
        "total_records": total,
        "offset": offset,
        "has_more": has_more,
        "tsv": _records_to_tsv(records, field_names),
        "disclaimer": EXTRACTION_DISCLAIMER,
    }


@mcp.tool()
async def get_export(run_id: str) -> dict[str, Any]:
    """
    Download the TSV export for a completed extraction run.

    Returns {run_id, name, content} where content is the full TSV text.
    Returns an error dict if the run is not found, not yet complete, or the
    file is no longer on disk.
    """
    from security.user import get_user_id

    user_id = get_user_id()

    state = registry.get(run_id, owner=user_id)
    if state is not None:
        status = state.result.status.value
        if status not in _TERMINAL_STATUSES:
            return {"error": f"run {run_id} is not yet complete (status: {status})"}
        field_names = [f.name for f in state.context.fields]
        records = persistence.get_clean_records(run_id, field_names)
        return {
            "run_id": run_id,
            "name": f"{run_id}.tsv",
            "content": _records_to_tsv(records, field_names),
        }

    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None or run_row.get("owner", "_local") != user_id:
        return {"error": f"run {run_id} not found"}

    run_row = await asyncio.to_thread(persistence.infer_run_status, run_id, run_row)
    status = run_row.get("status")
    if status not in _TERMINAL_STATUSES:
        return {"error": f"run {run_id} is not yet complete (status: {status})"}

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
        "name": f"{run_id}.tsv",
        "content": _records_to_tsv(records, field_names),
    }


if __name__ == "__main__":
    mcp.run()
