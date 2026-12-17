"""Alignment MCP server — exposes the sequence-alignment mapper as MCP tools.

Completely isolated from app.*. Accepts extracted records as a JSON list or as
a path to a TSV file. Writes results to its own configured output directory.

NOTE: If a tsv_path is provided before the extraction run has completed, the TSV
may be incomplete. Callers should wait for extraction to complete before aligning.
"""
from __future__ import annotations

import asyncio
import csv
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp_seq_alignment.mcp.template import AlignmentTemplate
from mcp_seq_alignment.models import ExtractedRecord

mcp = FastMCP("windshear-alignment")

# Job registry: job_id → {status, result, cancel_event}
# Keyed by job_name so callers can use a meaningful id.
_jobs: dict[str, dict[str, Any]] = {}
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="alignment")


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

        cancelled = cancel_event.is_set()
        counts = dict(summary.counts) if summary is not None else {}
        mapped = sum(counts.get(s, 0) for s in ("resolved", "resolved_fallback"))
        result: dict[str, Any] = {
            "status": "cancelled" if cancelled else "completed",
            "mapped": mapped,
            "total": summary.total if summary is not None else len(records),
            "counts": counts,
            "output_fields": template.output_fields,
            "results": [r.to_dict() for r in results],
            "output_files": {"json": str(json_path), "csv": str(csv_path)},
        }

        # Merge must run inside the thread so it is never skipped if the
        # awaiting coroutine is cancelled by the MCP client timeout.
        if input_rows and results:
            merged = _merge_with_input(input_rows, result["results"])
            result["merged_records"] = merged
            merged_path = _write_merged_tsv(merged, config.output_dir, job_name)
            if merged_path:
                result["output_files"]["merged_tsv"] = merged_path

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
) -> None:
    """Thread target: runs the mapper and stores the result in _jobs."""
    try:
        result = _run_mapper_sync(records, input_rows, template, job_name, cancel_event, job_store=_jobs[job_id])
        _jobs[job_id]["status"] = result.get("status", "completed")
        _jobs[job_id]["result"] = result
    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["result"] = {"status": "failed", "error": str(exc)}


@mcp.tool()
async def run_alignment(
    alignment_template: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    tsv_path: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """
    Start a sequence-alignment job and return immediately.

    Returns {job_id, status: "running"} straight away — the mapper runs in a
    background thread and is not subject to the MCP client's 180-second tool
    timeout. Poll with get_alignment_result(job_id) until status is no longer
    "running". Cancel early with cancel_alignment(job_id).

    Provide either:
      - records: list of dicts from get_run or get_dataset_records
      - tsv_path: path to the extraction output TSV on the same filesystem

    NOTE: If tsv_path is from an in-progress extraction run, the TSV may be
    incomplete. Wait for extraction to complete before calling this tool.

    references.global_fasta / references.subtype_fasta accept inline FASTA
    text (starting with '>') or a path to a FASTA file on the same filesystem.

    alignment_template: {
      mapping: {mutation: <col>, protein: <col>, subtype?: <col>, ...},
      references: {global_fasta: <fasta_text_or_path>, subtype_fasta?: <fasta_text_or_path>},
      output_fields: [<field_name>, ...]
    }
    """
    if records is None and tsv_path is None:
        return {"error": "provide either records or tsv_path"}

    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"error": f"invalid alignment_template: {exc}"}

    if tsv_path is not None:
        rows, err = await asyncio.to_thread(_rows_from_tsv, tsv_path, template)
        if err:
            return {"error": err}
    else:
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
    _jobs[name] = {"status": "running", "result": None, "cancel_event": cancel_event, "progress": {}}

    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(_executor, _run_job, name, extracted, list(rows), template, name, cancel_event)

    def _log_executor_error(f: "asyncio.Future[None]") -> None:
        exc = f.exception() if not f.cancelled() else None
        if exc is not None:
            logging.getLogger("seq_alignment.server").error(
                "alignment executor error for job %s: %s", name, exc
            )

    future.add_done_callback(_log_executor_error)

    return {"job_id": name, "status": "running", "message": "alignment started — poll with get_alignment_result"}


@mcp.tool()
async def get_alignment_result(job_id: str) -> dict[str, Any]:
    """
    Return the current status of an alignment job started by run_alignment.

    While running: {job_id, status: "running", progress: {groups_done, groups_total, records_total}}.
    When done: the full result dict (status, mapped, total, counts, results,
    merged_records, output_files) — same shape as the old synchronous return value.
    When failed: {status: "failed", error: "..."}.
    When unknown: {error: "no job found with id '...'"}.
    """
    job = _jobs.get(job_id)
    if job is None:
        return {"error": f"no job found with id {job_id!r}"}
    if job["status"] == "running":
        response: dict[str, Any] = {"job_id": job_id, "status": "running"}
        progress = job.get("progress")
        if progress:
            response["progress"] = progress
        return response
    result = dict(job["result"] or {})
    result["job_id"] = job_id
    return result


@mcp.tool()
async def cancel_alignment(job_id: str) -> dict[str, Any]:
    """
    Request cancellation of a running alignment job.

    Sets a flag checked between NCBI calls and between groups; the thread stops
    at the next safe point and writes partial results. Poll
    get_alignment_result(job_id) to confirm it has stopped.
    """
    job = _jobs.get(job_id)
    if job is None:
        return {"error": f"no job found with id {job_id!r}"}
    if job["status"] != "running":
        return {"job_id": job_id, "status": job["status"], "message": "job is not running"}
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
