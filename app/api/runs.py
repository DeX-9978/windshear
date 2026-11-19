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


def _resolve_alignment_template(request: RunRequest) -> tuple[object | None, str | None]:
    """Resolve the alignment template for a run; returns (template, error).

    ``alignment_enabled`` is a tri-state: ``None`` inherits the dataset default,
    ``False`` forces the stage off, ``True`` requires a resolvable template.
    """
    from app.models import AlignmentTemplate
    from app.pipeline import dataset_store

    template = request.alignment_template
    if request.alignment_enabled is False:
        return None, None
    if template is None and request.dataset_name:
        try:
            saved = dataset_store.get_alignment_template(request.dataset_name)
        except Exception as exc:  # noqa: BLE001
            return None, f"failed to load saved alignment template: {exc}"
        if saved is not None:
            try:
                template = AlignmentTemplate.from_dict(saved)
            except ValueError as exc:
                return None, f"saved alignment template for dataset {request.dataset_name!r} is invalid: {exc}"
    if request.alignment_enabled is True and template is None:
        return None, "alignment_enabled is true but no alignment template was provided or saved on the dataset"
    if template is not None:
        problems = template.validate([f.name for f in request.context.fields])
        if problems:
            return None, "; ".join(problems)
    return template, None


@router.post("/api/runs", response_model=None)
async def create_query_run(request: RunRequest) -> dict:
    from app.domain.domains import detect, get_extraction_rules, get_knowledge
    from app.pipeline.state import RunState

    if request.dataset_name:
        from app.pipeline import dataset_store

        if not dataset_store.dataset_exists(request.dataset_name):
            log.warning("rejected run: unknown dataset %r", request.dataset_name)
            raise HTTPException(status_code=400, detail=f"unknown dataset {request.dataset_name!r}")

    alignment_template, alignment_error = _resolve_alignment_template(request)
    if alignment_error:
        raise HTTPException(status_code=400, detail=alignment_error)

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
    state.alignment_template = alignment_template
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
    alignment_template: str | None = Form(None),
    alignment_enabled: str | None = Form(None),
) -> dict:
    from app.domain.domains import detect, get_extraction_rules, get_knowledge
    from app.models import AlignmentTemplate, RunRequest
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

    template_obj: AlignmentTemplate | None = None
    if alignment_template and alignment_template.strip():
        try:
            template_obj = AlignmentTemplate.from_dict(json.loads(alignment_template))
        except (ValueError, json.JSONDecodeError) as exc:
            log.warning("rejected PDF run: invalid alignment template: %s", exc)
            raise HTTPException(status_code=400, detail=f"invalid alignment template: {exc}")

    enabled_flag: bool | None = None
    if alignment_enabled is not None and str(alignment_enabled).strip() != "":
        lowered = str(alignment_enabled).strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            enabled_flag = True
        elif lowered in ("false", "0", "no", "off"):
            enabled_flag = False
        else:
            raise HTTPException(status_code=400, detail=f"invalid alignment_enabled value: {alignment_enabled}")

    if enabled_flag is False:
        template_obj = None
    else:
        if template_obj is None and dataset_name:
            from app.pipeline import dataset_store

            try:
                saved = dataset_store.get_alignment_template(dataset_name)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"failed to load saved alignment template: {exc}")
            if saved is not None:
                try:
                    template_obj = AlignmentTemplate.from_dict(saved)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"saved alignment template for dataset {dataset_name!r} is invalid: {exc}",
                    )
        if enabled_flag is True and template_obj is None:
            raise HTTPException(
                status_code=400,
                detail="alignment_enabled is true but no alignment template was provided or saved on the dataset",
            )
        if template_obj is not None:
            problems = template_obj.validate([f.name for f in context_obj.fields])
            if problems:
                raise HTTPException(status_code=400, detail="; ".join(problems))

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
    state.alignment_template = template_obj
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
