from __future__ import annotations

import asyncio
import hashlib
import json
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import settings
from app.logging_setup import get_logger
from app.models import Paper, RunRequest
from app.pdf_text import extract_text, validate_upload
from app.pipeline.registry import registry
from app.pipeline.orchestrator import execute_run

router = APIRouter()
log = get_logger("api.runs")


def _start_run(state) -> None:
    task = asyncio.create_task(execute_run(state))
    registry.attach_task(state.run_id, task)
    log.info(
        "run queued run_id=%s input_type=%s papers=%d dataset=%s log_prompts=%s",
        state.run_id,
        state.input_type,
        len(state.papers),
        state.dataset_name,
        state.log_prompts,
    )


@router.post("/api/runs", response_model=None)
async def create_query_run(request: RunRequest) -> dict:
    from app.domain.domains import detect, get_extraction_rules, get_knowledge
    from app.pipeline.state import RunState

    if request.dataset_name:
        from app.pipeline import dataset_store

        if not dataset_store.dataset_exists(request.dataset_name):
            log.warning("rejected run: unknown dataset %r", request.dataset_name)
            raise HTTPException(status_code=400, detail=f"unknown dataset {request.dataset_name!r}")

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id,
        input_type="query",
        query=request.query,
        context=request.context,
        dataset_name=request.dataset_name,
        log_prompts=request.log_prompts,
        papers=[],
    )
    state.domain = detect(request.context.goal + " " + " ".join(f.description for f in request.context.fields))
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)
    registry.register(state)
    _start_run(state)
    return state.result.model_dump()


@router.post("/api/runs/pdf")
async def create_pdf_run(
    files: list[UploadFile] = File(...),
    context: str = Form(...),
    dataset_name: str | None = Form(None),
    log_prompts: bool = Form(False),
) -> dict:
    from app.domain.domains import detect, get_extraction_rules, get_knowledge
    from app.models import RunRequest
    from app.pipeline.state import RunState

    try:
        context_obj = RunRequest(
            query="pdf-upload",
            context=json.loads(context),
        ).context
    except Exception as exc:
        log.warning("rejected PDF run: invalid context JSON: %s", exc)
        raise HTTPException(status_code=400, detail=f"invalid context JSON: {exc}")

    if dataset_name:
        from app.pipeline import dataset_store

        if not dataset_store.dataset_exists(dataset_name):
            log.warning("rejected PDF run: unknown dataset %r", dataset_name)
            raise HTTPException(status_code=400, detail=f"unknown dataset {dataset_name!r}")

    papers: list[Paper] = []
    for upload in files:
        data = await upload.read()
        error = validate_upload(data, settings.upload_max_bytes)
        if error:
            log.warning("rejected upload %s: %s", upload.filename, error)
            raise HTTPException(status_code=400, detail=f"{upload.filename}: {error}")
        text, parse_error = extract_text(data)
        digest = hashlib.sha1(data).hexdigest()[:12]
        external_id = f"pdf:{digest}"
        title = "PDF upload"
        if text:
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            title = first_line[:120] or "PDF upload"
        log.info(
            "ingested upload file=%s bytes=%d chars=%d parse_error=%s",
            upload.filename,
            len(data),
            len(text or ""),
            parse_error,
        )
        papers.append(
            Paper(
                external_id=external_id,
                title=title,
                source="pdf",
                full_text=text,
                ingest_error=parse_error,
            )
        )

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id,
        input_type="pdf",
        query=None,
        context=context_obj,
        dataset_name=dataset_name,
        log_prompts=log_prompts,
        papers=papers,
    )
    goal_text = context_obj.goal + " " + " ".join(f.description for f in context_obj.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)
    registry.register(state)
    _start_run(state)
    return state.result.model_dump()


@router.get("/api/runs")
async def list_runs(limit: int = 50) -> dict:
    from app.pipeline import persistence

    rows = await asyncio.to_thread(persistence.list_run_rows, limit)
    return {"runs": rows}


@router.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    from app.pipeline import persistence

    state = registry.get(run_id)
    if state is not None:
        result = state.result.model_dump()
        usage = state.client.usage(run_id)
        result["llm_calls"] = usage.get("calls", 0)
        result["llm_tokens"] = usage.get("tokens", 0)
        result["llm_duration_ms"] = usage.get("duration_ms", 0)
        return result
    row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    papers = await asyncio.to_thread(persistence.get_paper_rows, run_id)
    row.pop("context", None)
    row["papers"] = [
        {
            "external_id": p["external_id"],
            "title": p["title"],
            "status": p["status"],
            "stop_reason": p["stop_reason"],
            "records": json.loads(p["records"]) if p["records"] else [],
            "record_count": len(json.loads(p["records"])) if p["records"] else 0,
            "triage_reason": p["triage_reason"],
            "error": p["error"],
        }
        for p in papers
    ]
    return row


@router.get("/api/runs/{run_id}/events")
async def get_run_events(run_id: str, since: int = 0) -> dict:
    from app.pipeline import persistence

    state = registry.get(run_id)
    if state is not None:
        events = [e for e in state.emitter.snapshot() if (e.id or 0) > since]
        return {
            "run_id": run_id,
            "events": [e.model_dump() for e in events],
        }
    row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    rows = await asyncio.to_thread(persistence.get_event_rows, run_id, since)
    for row_event in rows:
        row_event["paper_id"] = row_event.pop("paper_external_id", None)
    return {"run_id": run_id, "events": rows}


@router.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict:
    state = registry.get(run_id)
    if state is None:
        log.warning("cancel requested for unknown/finished run %s", run_id)
        raise HTTPException(status_code=404, detail=f"run {run_id} not found or already finished")
    registry.cancel(run_id)
    log.info("cancel requested run_id=%s", run_id)
    return {"run_id": run_id, "cancelled": True}
