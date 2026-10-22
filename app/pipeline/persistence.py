from __future__ import annotations

import json

from app.db import connect
from app.models import PaperResult, json_default


def create_run_row(
    run_id: str,
    *,
    input_type: str,
    query: str | None,
    context: dict,
    dataset_name: str | None,
) -> None:
    conn = connect()
    try:
        with conn:
            conn.execute(
                "INSERT INTO runs (run_id, status, input_type, query, context, dataset_name) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, "pending", input_type, query, json.dumps(context), dataset_name),
            )
    finally:
        conn.close()


def update_run_row(run_id: str, **fields) -> None:
    if not fields:
        return
    allowed = {
        "status",
        "reformulated_query",
        "domain",
        "total_papers",
        "total_records",
        "total_failed",
        "error",
        "completed_at",
        "duration_ms",
    }
    cols = {k: v for k, v in fields.items() if k in allowed}
    if not cols:
        return
    set_clause = ", ".join(f"{k} = ?" for k in cols)
    values = list(cols.values()) + [run_id]
    conn = connect()
    try:
        with conn:
            conn.execute(f"UPDATE runs SET {set_clause} WHERE run_id = ?", values)
    finally:
        conn.close()


def write_paper_row(run_id: str, paper: PaperResult) -> None:
    conn = connect()
    try:
        with conn:
            conn.execute(
                "INSERT INTO papers (run_id, external_id, title, authors, year, source, doi, url, "
                "status, stop_reason, records, triage_reason, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    paper.external_id,
                    paper.title,
                    json.dumps(paper.authors),
                    paper.year,
                    paper.source,
                    paper.doi,
                    paper.url,
                    paper.status.value if hasattr(paper.status, "value") else paper.status,
                    paper.stop_reason,
                    json.dumps(paper.records, default=json_default) if paper.records is not None else None,
                    paper.triage_reason,
                    paper.error,
                ),
            )
    finally:
        conn.close()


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
) -> None:
    conn = connect()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO events (run_id, stage, event_type, message, paper_external_id, "
                "context, severity, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    stage,
                    event_type,
                    message,
                    paper_external_id,
                    json.dumps(context, default=json_default),
                    severity,
                    timestamp,
                ),
            )
            return int(cur.lastrowid)
    finally:
        conn.close()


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
    conn = connect()
    try:
        with conn:
            conn.execute(
                "INSERT INTO agent_steps (run_id, paper_external_id, step_type, step_num, "
                "job_step_num, action, tool_args, tool_result_summary, reasoning_text, duration_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    paper_external_id,
                    step_type,
                    step_num,
                    job_step_num,
                    action,
                    tool_args,
                    tool_result_summary,
                    reasoning_text,
                    duration_ms,
                ),
            )
    finally:
        conn.close()


def write_llm_call(
    *,
    run_id: str,
    paper_external_id: str | None,
    call_type: str,
    chunk_index: int | None,
    record_index: int | None,
    field_name: str | None,
    system_prompt: str | None,
    user_prompt: str | None,
    raw_response: str | None,
    duration_ms: int | None,
    error: str | None,
    http_status: int | None = None,
    attempt: int | None = None,
    model: str | None = None,
    response_body: str | None = None,
) -> None:
    conn = connect()
    try:
        with conn:
            conn.execute(
                "INSERT INTO llm_calls (run_id, paper_external_id, call_type, chunk_index, "
                "record_index, field_name, system_prompt, user_prompt, raw_response, "
                "duration_ms, error, http_status, attempt, model, response_body) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    paper_external_id,
                    call_type,
                    chunk_index,
                    record_index,
                    field_name,
                    system_prompt,
                    user_prompt,
                    raw_response,
                    duration_ms,
                    error,
                    http_status,
                    attempt,
                    model,
                    response_body,
                ),
            )
    finally:
        conn.close()


def get_run_row(run_id: str) -> dict | None:
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_run_rows(limit: int = 50) -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT run_id, status, input_type, query, dataset_name, total_papers, "
            "total_records, total_failed, error, created_at, completed_at, duration_ms "
            "FROM runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_paper_rows(run_id: str) -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT * FROM papers WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_event_rows(run_id: str, since: int = 0) -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT id, timestamp, stage, event_type, message, paper_external_id, context, severity "
            "FROM events WHERE run_id = ? AND id > ? ORDER BY id",
            (run_id, since),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
