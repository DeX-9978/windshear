"""Alignment MCP server — exposes the sequence-alignment mapper as MCP tools.

Completely isolated from app.*. Accepts extracted records as a JSON list.
Writes results to its own configured output directory.
"""
from __future__ import annotations

import asyncio
import csv
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

from mcp.server.fastmcp import FastMCP

from mcp_seq_alignment.config import MapperConfig
from mcp_seq_alignment.mcp.template import AlignmentTemplate, configure_fasta_limits
from mcp_seq_alignment.models import ExtractedRecord

# Load server config once at startup (host/port/auth for HTTP transport).
_server_config = MapperConfig.load()

# Apply configurable FASTA limits from server config.
configure_fasta_limits(
    max_bytes=_server_config.fasta_max_bytes,
    max_sequences=_server_config.fasta_max_sequences,
)


def _build_auth(cfg: MapperConfig):
    """Return (token_verifier, auth_settings) when OAuth is configured, else (None, None)."""
    if not cfg.oauth_enabled or not cfg.oauth_issuer:
        return None, None
    from mcp.server.auth.settings import AuthSettings
    from security.token_verifier import JWTTokenVerifier

    jwks_uri = cfg.oauth_jwks_uri or f"{cfg.oauth_issuer.rstrip('/')}/.well-known/jwks.json"
    verifier = JWTTokenVerifier(cfg.oauth_issuer, cfg.oauth_audience, jwks_uri)
    auth = AuthSettings(
        issuer_url=cfg.oauth_issuer,  # type: ignore[arg-type]
        resource_server_url=cfg.oauth_resource_server_url or None,  # type: ignore[arg-type]
        validate_token_resource=False,
    )
    return verifier, auth


_token_verifier, _auth_settings = _build_auth(_server_config)

from security.job_store import ConcurrencyGate

# Job registry: job_id → {status, result, cancel_event, owner, created_at, started_at}
_jobs: dict[str, dict[str, Any]] = {}
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="alignment")

_alignment_gate = ConcurrencyGate(
    max_global=_server_config.max_concurrent_alignment_global,
    max_per_user=_server_config.max_concurrent_alignment_per_user,
)
# Alignment jobs waiting for a slot: job_id → (extracted, input_rows, template, cancel_event)
_pending_alignment_jobs: dict[str, tuple] = {}
_pending_jobs_lock = threading.Lock()


@asynccontextmanager
async def _lifespan(server: FastMCP):  # type: ignore[type-arg]
    yield
    _executor.shutdown(wait=False)


mcp = FastMCP(
    "windshear-alignment",
    host=_server_config.host,
    port=_server_config.port,
    token_verifier=_token_verifier,
    auth=_auth_settings,
    lifespan=_lifespan,
)


def _pick(data: dict, name: str) -> str | None:
    """Case-insensitive column pick, skip None/empty."""
    lowered = {str(k).strip().lower(): v for k, v in data.items()}
    v = lowered.get(name.strip().lower())
    return str(v).strip() if v is not None and str(v).strip() else None


def _build_extracted_records(
    rows: list[dict],
    template: AlignmentTemplate,
) -> tuple[list[ExtractedRecord], str | None]:
    """Convert input rows to ExtractedRecord objects. Returns (records, error)."""
    mapping = template.mapping
    records: list[ExtractedRecord] = []
    for i, row in enumerate(rows):
        mutation = _pick(row, mapping.mutation)
        protein = _pick(row, mapping.protein)
        if mutation is None or protein is None:
            continue
        record_id = row.get("external_id") or f"row_{i}"
        subtype = str(_pick(row, mapping.subtype) or "") if mapping.subtype else ""
        neutral_strain = _pick(row, mapping.neutral_strain) if mapping.neutral_strain else None
        numbering_hint = _pick(row, mapping.numbering_hint) if mapping.numbering_hint else None
        records.append(
            ExtractedRecord(
                record_id=f"{record_id}#{i}",
                paper_id=str(record_id),
                mutation=mutation,
                protein=protein,
                subtype=subtype,
                neutral_strain=neutral_strain,
                numbering_hint=numbering_hint,
                record_index=i,
            )
        )
    return records, None

def _merge_with_input(
    input_rows: list[dict],
    results: list[dict],
) -> list[dict]:
    """Merge alignment result fields back into their original input rows.

    Matches by record_index. Output fields that share a name (case-insensitive)
    with an input field are prefixed with 'align_' to avoid collisions.
    """
    result_by_index: dict[int, dict] = {}
    for r in results:
        idx = r.get("record_index")
        if idx is not None:
            result_by_index[int(idx)] = r

    merged: list[dict] = []
    for i, row in enumerate(input_rows):
        result = result_by_index.get(i)
        if result is None:
            merged.append(dict(row))
            continue
        input_keys_lower = {k.lower() for k in row}
        merged_row = dict(row)
        for k, v in result.items():
            dest = f"align_{k}" if k.lower() in input_keys_lower else k
            merged_row[dest] = v
        merged.append(merged_row)
    return merged


def _write_merged_tsv(merged_rows: list[dict], output_dir: str | "Path", job_name: str) -> str:
    """Write merged rows to a TSV in output_dir and return the path."""
    if not merged_rows:
        return ""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{job_name}_merged.tsv"
    all_keys: list[str] = list(dict.fromkeys(k for row in merged_rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged_rows)
    return str(path)


def _rows_from_tsv(tsv_path: str, template: AlignmentTemplate) -> tuple[list[dict], str | None]:
    """Parse a TSV file and check that mapped columns exist."""
    path = Path(tsv_path)
    if not path.exists():
        return [], f"TSV file not found: {tsv_path}"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
        headers = reader.fieldnames or []
    lower_headers = {h.lower() for h in headers}
    for role in ("mutation", "protein"):
        col = getattr(template.mapping, role)
        if col and col.lower() not in lower_headers:
            return [], f"column {col!r} not found in TSV — available: {list(headers)}"
    return rows, None


def _run_mapper_sync(
    records: list[ExtractedRecord],
    input_rows: list[dict],
    template: AlignmentTemplate,
    job_name: str,
    cancel_event: threading.Event,
    job_store: dict[str, Any] | None = None,
    owner: str = "_local",
) -> dict[str, Any]:
    """Blocking mapper execution — always runs in a dedicated thread.

    input_rows: the original input rows used to build records; needed for the
    merge step, which is done here so it cannot be lost to a cancelled awaiter.
    cancel_event: set this to stop the run between NCBI calls.
    job_store: the _jobs[job_id] dict; updated in-place with progress info so
    get_alignment_result can report groups_done/groups_total while running.
    """
    from mcp_seq_alignment.alignment.mafft import MafftAligner
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.log_config import attach_alignment_log, attach_run_file, detach_handler
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.ncbi.cache import NcbiCache
    from mcp_seq_alignment.ncbi.client import NcbiClient
    from mcp_seq_alignment.ncbi.resolver import BackgroundResolver
    from mcp_seq_alignment.readers.fasta import read_fasta_text
    from mcp_seq_alignment.references.database import ReferenceDB
    from mcp_seq_alignment.writers import write_all

    config = MapperConfig.load()
    config.ensure_dirs()
    logging.getLogger("seq_alignment").setLevel(
        getattr(logging, config.log_level.upper(), logging.INFO)
    )
    handler, log_path = attach_run_file(config.log_dir, job_name)
    attach_alignment_log(config.log_dir)
    try:
        global_records = read_fasta_text(template.references.global_fasta)
        subtype_records = (
            read_fasta_text(template.references.subtype_fasta)
            if template.references.subtype_fasta
            else []
        )
        references = ReferenceDB(global_records, subtype_records, config.signal_peptide_lengths)
        if not references.global_records:
            return {"status": "failed", "message": "no global reference sequences parsed from template FASTA"}

        mafft = MafftAligner(
            command=config.mafft_command,
            extra_args=tuple(config.mafft_extra_args),
            timeout_s=config.mafft_timeout_s,
        )
        if mafft.version() is None:
            return {"status": "failed", "message": f"MAFFT not available (command: {config.mafft_command})"}

        cache = NcbiCache(config.cache_dir, enabled=config.ncbi_use_cache)
        client = NcbiClient(
            email=config.ncbi_email,
            api_key=config.ncbi_api_key,
            tool=config.ncbi_tool,
            max_rps=config.ncbi_max_rps,
            timeout_s=config.ncbi_timeout_s,
            retries=config.ncbi_retries,
            cache=cache,
            offline=config.ncbi_offline,
        )
        resolver = BackgroundResolver(client, expected_lengths=references.expected_lengths())

        def _on_progress(event: dict[str, Any]) -> None:
            if job_store is None:
                return
            evt = event.get("event")
            if evt == "run_started":
                job_store["progress"] = {
                    "groups_done": 0,
                    "groups_total": event.get("groups", 0),
                    "records_total": event.get("records", 0),
                }
            elif evt == "group_finished":
                p = job_store.get("progress") or {}
                p["groups_done"] = p.get("groups_done", 0) + 1
                job_store["progress"] = p
            elif evt == "run_cancelled":
                p = job_store.get("progress") or {}
                p["groups_done"] = event.get("completed_groups", p.get("groups_done", 0))
                job_store["progress"] = p

        mapper = MutationMapper(config, references, resolver, mafft, progress=_on_progress)
        results, summary = mapper.run(records, job_name, cancel_event=cancel_event)
        json_path, csv_path = write_all(config.output_dir, job_name, results, summary)

        from security.artifacts import register_artifact

        cancelled = cancel_event.is_set()
        counts = dict(summary.counts) if summary is not None else {}
        mapped = sum(counts.get(s, 0) for s in ("resolved", "resolved_fallback"))

        artifacts: dict[str, str] = {
            "json": register_artifact(json_path, owner, name=f"{job_name}.json"),
            "csv": register_artifact(csv_path, owner, name=f"{job_name}.csv"),
        }

        result: dict[str, Any] = {
            "status": "cancelled" if cancelled else "completed",
            "mapped": mapped,
            "total": summary.total if summary is not None else len(records),
            "counts": counts,
            "output_fields": template.output_fields,
            "results": [r.to_dict() for r in results],
            "artifact_ids": artifacts,
        }

        # Merge must run inside the thread so it is never skipped if the
        # awaiting coroutine is cancelled by the MCP client timeout.
        if input_rows and results:
            merged = _merge_with_input(input_rows, result["results"])
            result["merged_records"] = merged
            merged_path = _write_merged_tsv(merged, config.output_dir, job_name)
            if merged_path:
                result["artifact_ids"]["merged_tsv"] = register_artifact(
                    merged_path, owner, name=f"{job_name}_merged.tsv"
                )

        return result
    finally:
        detach_handler(handler)


def _run_job(
    job_id: str,
    records: list[ExtractedRecord],
    input_rows: list[dict],
    template: AlignmentTemplate,
    job_name: str,
    cancel_event: threading.Event,
    owner: str = "_local",
) -> None:
    """Thread target: runs the mapper, stores the result, then dequeues the next job."""
    _jobs[job_id]["started_at"] = _now_iso()
    try:
        result = _run_mapper_sync(records, input_rows, template, job_name, cancel_event, job_store=_jobs[job_id], owner=owner)
        _jobs[job_id]["status"] = result.get("status", "completed")
        _jobs[job_id]["result"] = result
        _jobs[job_id]["completed_at"] = _now_iso()
    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["result"] = {"status": "failed", "error": str(exc)}
        _jobs[job_id]["completed_at"] = _now_iso()
    finally:
        next_item = _alignment_gate.release(job_id)
        if next_item:
            next_id, _ = next_item
            with _pending_jobs_lock:
                args = _pending_alignment_jobs.pop(next_id, None)
            if args is not None:
                _jobs[next_id]["status"] = "running"
                _executor.submit(_run_job, next_id, *args)


@mcp.tool()
async def run_alignment(
    alignment_template: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """
    Start a sequence-alignment job and return immediately.

    Returns {job_id, status: "running"} straight away — the mapper runs in a
    background thread and is not subject to the MCP client's 180-second tool
    timeout. Poll with get_alignment_result(job_id) until status is no longer
    "running". Cancel early with cancel_alignment(job_id).

    Pass records as a list of dicts from get_run or get_dataset_records.

    references.global_fasta / references.subtype_fasta must be inline FASTA
    text (starting with '>') — filesystem paths are not accepted.

    alignment_template: {
      mapping: {mutation: <col>, protein: <col>, subtype?: <col>, ...},
      references: {global_fasta: <fasta_text>, subtype_fasta?: <fasta_text>},
      output_fields: [<field_name>, ...]
    }
    """
    from security.user import get_user_id

    user_id = get_user_id()

    if records is None:
        return {"error": "records list is required"}

    max_records = _server_config.max_records_per_call
    if len(records) > max_records:
        return {"error": f"records list exceeds maximum of {max_records} items per call ({len(records)} supplied)"}

    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"error": f"invalid alignment_template: {exc}"}

    rows = records or []

    if not rows:
        return {"status": "skipped", "message": "no records provided"}

    extracted, err = _build_extracted_records(rows, template)
    if err:
        return {"error": err}
    if not extracted:
        return {"status": "skipped", "message": "no records matched the mapped columns (mutation/protein both required)"}

    name = job_name or uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    created_at = _now_iso()
    _jobs[name] = {
        "status": "running",
        "result": None,
        "cancel_event": cancel_event,
        "progress": {},
        "owner": user_id,
        "created_at": created_at,
        "started_at": None,
        "completed_at": None,
    }

    started, queue_pos = _alignment_gate.submit(name, user_id)
    if not started:
        _jobs[name]["status"] = "queued"
        with _pending_jobs_lock:
            _pending_alignment_jobs[name] = (extracted, list(rows), template, name, cancel_event, user_id)
        return {
            "job_id": name,
            "status": "queued",
            "queue_position": queue_pos,
            "created_at": created_at,
            "message": f"server is busy — your alignment is queued at position {queue_pos}",
        }

    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(_executor, _run_job, name, extracted, list(rows), template, name, cancel_event, user_id)

    def _log_executor_error(f: "asyncio.Future[None]") -> None:
        exc = f.exception() if not f.cancelled() else None
        if exc is not None:
            logging.getLogger("seq_alignment.server").error(
                "alignment executor error for job %s: %s", name, exc
            )

    future.add_done_callback(_log_executor_error)

    return {"job_id": name, "status": "running", "created_at": created_at, "message": "alignment started — poll with get_alignment_result"}


@mcp.tool()
async def get_alignment_result(job_id: str) -> dict[str, Any]:
    """
    Return the current status of an alignment job started by run_alignment.

    While running: {job_id, status: "running", progress: {groups_done, groups_total, records_total}}.
    When done: the full result dict (status, mapped, total, counts, results,
    merged_records, artifact_ids) — same shape as the old synchronous return value.
    When failed: {status: "failed", error: "..."}.
    When unknown: {error: "no job found with id '...'"}.
    """
    from security.user import get_user_id

    user_id = get_user_id()
    job = _jobs.get(job_id)
    if job is None or job.get("owner") != user_id:
        return {"error": f"no job found with id {job_id!r}"}

    status = job["status"]
    created_at = job.get("created_at")
    started_at = job.get("started_at")

    if status == "queued":
        pos = _alignment_gate.queue_position(job_id)
        return {
            "job_id": job_id,
            "status": "queued",
            "queue_position": pos,
            "created_at": created_at,
        }

    if status == "running":
        response: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "created_at": created_at,
            "started_at": started_at,
        }
        progress = job.get("progress")
        if progress:
            response["progress"] = progress
        return response

    result = dict(job["result"] or {})
    result["job_id"] = job_id
    result["created_at"] = created_at
    result["started_at"] = started_at
    result["completed_at"] = job.get("completed_at")
    return result


@mcp.tool()
async def cancel_alignment(job_id: str) -> dict[str, Any]:
    """
    Request cancellation of a running alignment job.

    Sets a flag checked between NCBI calls and between groups; the thread stops
    at the next safe point and writes partial results. Poll
    get_alignment_result(job_id) to confirm it has stopped.
    """
    from security.user import get_user_id

    user_id = get_user_id()
    job = _jobs.get(job_id)
    if job is None or job.get("owner") != user_id:
        return {"error": f"no job found with id {job_id!r}"}

    status = job["status"]
    if status == "queued":
        if _alignment_gate.cancel_queued(job_id, user_id):
            with _pending_jobs_lock:
                _pending_alignment_jobs.pop(job_id, None)
            job["status"] = "cancelled"
            job["completed_at"] = _now_iso()
            return {"job_id": job_id, "status": "cancelled", "was_queued": True}
        return {"job_id": job_id, "status": status, "message": "job is no longer in queue"}

    if status != "running":
        return {"job_id": job_id, "status": status, "message": "job is not running"}
    cancel_event: threading.Event | None = job.get("cancel_event")
    if cancel_event is not None:
        cancel_event.set()
    return {"job_id": job_id, "status": "cancelling"}


def validate_alignment_template(
    alignment_template: dict[str, Any],
    field_names: list[str],
) -> dict[str, Any]:
    """Validate an alignment template against a list of field names. Returns {valid, problems}."""
    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"valid": False, "problems": [str(exc)]}
    problems = template.validate(field_names)
    return {"valid": len(problems) == 0, "problems": problems}


mcp.tool()(validate_alignment_template)


@mcp.tool()
async def get_export(artifact_id: str) -> dict[str, Any]:
    """
    Download an output file previously produced by run_alignment.

    Returns {artifact_id, name, content} where content is the UTF-8 text of the
    file. Returns an error dict if the artifact does not exist, is owned by
    another user, or the file is no longer on disk.

    artifact_ids are found in the artifact_ids dict returned by
    get_alignment_result once the job has completed.
    """
    from security.artifacts import get_artifact_path
    from security.user import get_user_id

    user_id = get_user_id()
    hit = get_artifact_path(artifact_id, user_id)
    if hit is None:
        return {"error": f"artifact {artifact_id!r} not found or not accessible"}
    path, name = hit
    if not path.exists():
        return {"error": f"artifact file is no longer available: {name}"}
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        return {"error": f"could not read artifact: {exc}"}
    return {"artifact_id": artifact_id, "name": name, "content": content}


@mcp.tool()
async def list_alignment_outputs() -> dict[str, Any]:
    """List alignment output files previously written by this server."""
    from mcp_seq_alignment.config import MapperConfig
    config = await asyncio.to_thread(MapperConfig.load)
    output_dir = Path(config.output_dir)
    if not output_dir.exists():
        return {"outputs": []}
    outputs = []
    for json_file in sorted(output_dir.glob("*.json")):
        stem = json_file.stem
        csv_file = json_file.with_suffix(".csv")
        outputs.append({
            "name": stem,
            "json_path": str(json_file),
            "csv_path": str(csv_file) if csv_file.exists() else None,
        })
    return {"outputs": outputs}


if __name__ == "__main__":
    mcp.run()
