"""File-based run persistence (no database).

Layout (see app/pipeline/filestore.py):
    output_log/<run_id>/run.json           run status/totals (rewritten on update)
    output_log/<run_id>/papers.tsv         one row per paper
    output_log/<run_id>/events.jsonl       one JSON object per line (line number = id)
    output_log/<run_id>/agent_steps.jsonl  one JSON object per line
    output_log/<run_id>.zip                zipped at terminal state (dir removed)

All functions keep the signatures the SQLite version had, so callers and tests
are unaffected. LLM prompt/response transcripts live in logs/agent/<run_id>.log
(LLMClient._append_log); the old llm_calls table is gone.
"""

from __future__ import annotations

import json

from mcp_extraction.models import PaperResult, json_default
from mcp_extraction.pipeline import filestore

# Rendered in place of null/blank extraction-field values at the output
# boundary (get_run / get_run_tsv / dataset records). Internal state keeps null.
NOT_DEFINED_SENTINEL = "not defined"

_PAPERS_HEADER = [
    "external_id",
    "title",
    "authors",
    "year",
    "source",
    "doi",
    "url",
    "status",
    "stop_reason",
    "records",
    "triage_reason",
    "error",
    "records_accepted",
    "records_flagged",
    "records_rejected",
]

_RUN_FIELDS = [
    "run_id",
    "status",
    "input_type",
    "query",
    "reformulated_query",
    "context",
    "dataset_name",
    "domain",
    "total_papers",
    "total_records",
    "total_records_accepted",
    "total_records_flagged",
    "total_records_rejected",
    "total_failed",
    "error",
    "created_at",
    "completed_at",
    "duration_ms",
]


def _verdict_counts(records: list | None) -> tuple[int, int, int]:
    """Return (accepted, flagged, rejected) counts from a list of extracted records."""
    accepted = flagged = rejected = 0
    for r in records or []:
        v = r.get("_reviewer_verdict")
        if v == "accept":
            accepted += 1
        elif v == "flag":
            flagged += 1
        elif v == "reject":
            rejected += 1
    return accepted, flagged, rejected


def create_run_row(
    run_id: str,
    *,
    input_type: str,
    query: str | None,
    context: dict,
    dataset_name: str | None,
    max_papers: int | None = None,
    owner: str = "_local",
) -> None:
    from mcp_extraction.models import now_iso

    filestore._atomic_write_json(
        filestore.run_dir(run_id) / "run.json",
        {
            "run_id": run_id,
            "status": "pending",
            "input_type": input_type,
            "query": query,
            "context": context,
            "dataset_name": dataset_name,
            "max_papers": max_papers,
            "owner": owner,
            "created_at": now_iso(),
        },
    )


def update_run_row(run_id: str, **fields) -> None:
    allowed = {
        "status",
        "reformulated_query",
        "domain",
        "max_papers",
        "total_papers",
        "total_records",
        "total_records_accepted",
        "total_records_flagged",
        "total_records_rejected",
        "total_failed",
        "error",
        "completed_at",
        "duration_ms",
    }
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    row = filestore.read_json(filestore.run_dir(run_id) / "run.json")
    if row is None:
        return
    row.update(updates)
    filestore._atomic_write_json(filestore.run_dir(run_id) / "run.json", row)


def write_paper_row(run_id: str, paper: PaperResult) -> None:
    accepted, flagged, rejected = _verdict_counts(paper.records)
    filestore.append_tsv_row(
        filestore.run_dir(run_id) / "papers.tsv",
        _PAPERS_HEADER,
        [
            paper.external_id,
            paper.title,
            json.dumps(paper.authors),
            paper.year,
            paper.source,
            paper.doi,
            paper.url,
            paper.status.value if hasattr(paper.status, "value") else paper.status,
            paper.stop_reason,
            json.dumps(paper.records, default=json_default)
            if paper.records is not None
            else None,
            paper.triage_reason,
            paper.error,
            accepted,
            flagged,
            rejected,
        ],
    )


def write_event_row(
    *,
    run_id: str,
    stage: str,
    event_type: str,
    message: str,
    paper_external_id: str | None,
    context: dict,
    severity: str,
    timestamp: str,
) -> int:
    return filestore.append_jsonl(
        filestore.run_dir(run_id) / "events.jsonl",
        {
            "run_id": run_id,
            "stage": stage,
            "event_type": event_type,
            "message": message,
            "paper_external_id": paper_external_id,
            "context": context,
            "severity": severity,
            "timestamp": timestamp,
        },
    )


def write_agent_step(
    *,
    run_id: str,
    paper_external_id: str | None,
    step_type: str,
    step_num: int,
    job_step_num: int,
    action: str | None,
    tool_args: str | None,
    tool_result_summary: str | None,
    reasoning_text: str | None,
    duration_ms: int | None,
) -> None:
    filestore.append_jsonl(
        filestore.run_dir(run_id) / "agent_steps.jsonl",
        {
            "run_id": run_id,
            "paper_external_id": paper_external_id,
            "step_type": step_type,
            "step_num": step_num,
            "job_step_num": job_step_num,
            "action": action,
            "tool_args": tool_args,
            "tool_result_summary": tool_result_summary,
            "reasoning_text": reasoning_text,
            "duration_ms": duration_ms,
        },
    )


def get_run_row(run_id: str) -> dict | None:
    text = filestore.read_run_file(run_id, "run.json")
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def list_run_rows(limit: int = 50) -> list[dict]:
    """Scan output_log/ for run.json (live dirs and zips), newest first."""
    root = filestore.output_root()
    if not root.is_dir():
        return []
    rows: list[tuple[str, dict]] = []
    for entry in root.iterdir():
        run_id = entry.stem if entry.suffix == ".zip" else entry.name
        if entry.is_dir() and entry.name != run_id:
            continue
        data = filestore.read_json(filestore.run_dir(run_id) / "run.json")
        if data is None:
            continue
        rows.append((run_id, data))
    rows.sort(key=lambda item: item[1].get("created_at") or "", reverse=True)
    results = []
    for run_id, data in rows[:limit]:
        results.append(
            {
                "run_id": run_id,
                "status": data.get("status"),
                "input_type": data.get("input_type"),
                "query": data.get("query"),
                "dataset_name": data.get("dataset_name"),
                "total_papers": data.get("total_papers"),
                "total_records": data.get("total_records"),
                "total_failed": data.get("total_failed"),
                "error": data.get("error"),
                "created_at": data.get("created_at"),
                "completed_at": data.get("completed_at"),
                "duration_ms": data.get("duration_ms"),
            }
        )
    return results


def get_paper_rows(run_id: str) -> list[dict]:
    text = filestore.read_run_file(run_id, "papers.tsv")
    if not text:
        return []
    lines = text.splitlines()
    if len(lines) < 2:
        return []
    rows = []
    for line in lines[1:]:
        if not line:
            continue
        cells = [filestore.unescape_tsv(c) for c in line.split("\t")]
        cells += [""] * (len(_PAPERS_HEADER) - len(cells))
        row = dict(zip(_PAPERS_HEADER, cells))
        row["year"] = int(row["year"]) if row["year"] else None
        for col in ("records_accepted", "records_flagged", "records_rejected"):
            row[col] = int(row[col]) if row.get(col) else 0
        rows.append(row)
    return rows


def get_clean_records(run_id: str, field_names: list[str]) -> list[dict]:
    """Return all records from accepted papers (quarantined included) with
    metadata, named fields, and review info (record_id, quarantine_reason,
    reviewer_verdict, reviewer_note) so callers can decide how to process them."""
    rows = get_paper_rows(run_id)
    result = []
    for row in rows:
        if row.get("status") != "accepted":
            continue
        raw = row.get("records")
        records = json.loads(raw) if raw else []
        for record in records:
            flat: dict = {
                "external_id": row.get("external_id"),
                "title": row.get("title"),
                "year": str(row["year"]) if row.get("year") is not None else None,
                "doi": row.get("doi"),
                "record_id": record.get("record_id"),
                "quarantine_reason": record.get("_quarantine_reason"),
                "reviewer_verdict": record.get("_reviewer_verdict"),
                "reviewer_note": record.get("_reviewer_note"),
            }
            for name in field_names:
                value = record.get(name)
                flat[name] = value if value not in (None, "") else NOT_DEFINED_SENTINEL
            result.append(flat)
    return result


def count_clean_records(run_id: str) -> int:
    """Count records from accepted papers by parsing the records JSON column.

    Counts all records regardless of reviewer verdict so the total always
    agrees with get_clean_records (which also returns all records from
    accepted papers, including those with no verdict assigned).
    """
    rows = get_paper_rows(run_id)
    total = 0
    for row in rows:
        if row.get("status") != "accepted":
            continue
        raw = row.get("records")
        if raw:
            try:
                total += len(json.loads(raw))
            except (ValueError, TypeError):
                pass
    return total


_TERMINAL_STATUSES = {"completed", "partial", "failed", "cancelled"}


def infer_run_status(run_id: str, run_row: dict) -> dict:
    """Re-derive terminal status from papers.tsv when run.json was left non-terminal by a crash.

    Returns run_row unchanged if status is already terminal. Never writes to disk.
    Adds _status_inferred=True only when the status was actually re-derived.
    """
    if run_row.get("status") in _TERMINAL_STATUSES:
        return run_row
    rows = get_paper_rows(run_id)
    if not rows:
        return run_row
    total = len(rows)
    failed = sum(1 for r in rows if r.get("status") == "failed")
    succeeded = total - failed
    max_papers = run_row.get("max_papers")
    if failed >= total:
        inferred = "failed"
    elif failed > 0:
        inferred = "completed" if (max_papers and succeeded >= max_papers) else "partial"
    else:
        inferred = "completed"
    result = dict(run_row)
    result["status"] = inferred
    result["total_papers"] = total
    result["total_failed"] = failed
    result["total_records"] = count_clean_records(run_id)
    result["_status_inferred"] = True
    return result


def get_clean_records_page(
    run_id: str, field_names: list[str], offset: int, limit: int
) -> list[dict]:
    """Return a slice of clean records starting at offset, up to limit items."""
    all_records = get_clean_records(run_id, field_names)
    return all_records[offset : offset + limit]


def get_event_rows(run_id: str, since: int = 0) -> list[dict]:
    text = filestore.read_run_file(run_id, "events.jsonl")
    if not text:
        return []
    rows = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if int(data.get("id", line_no)) <= since:
            continue
        data["id"] = line_no
        rows.append(data)
    return rows
