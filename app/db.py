from __future__ import annotations

import sqlite3
from pathlib import Path

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    input_type TEXT NOT NULL,
    query TEXT,
    reformulated_query TEXT,
    context TEXT NOT NULL,
    dataset_name TEXT,
    domain TEXT,
    total_papers INTEGER DEFAULT 0,
    total_records INTEGER DEFAULT 0,
    total_failed INTEGER DEFAULT 0,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    duration_ms INTEGER
);
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    external_id TEXT NOT NULL,
    title TEXT, authors TEXT, year INTEGER, source TEXT, doi TEXT, url TEXT,
    status TEXT, stop_reason TEXT,
    records TEXT,
    triage_reason TEXT, error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    stage TEXT NOT NULL, event_type TEXT NOT NULL, message TEXT NOT NULL,
    paper_external_id TEXT, context TEXT, severity TEXT DEFAULT 'info',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS agent_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    paper_external_id TEXT, step_type TEXT, step_num INTEGER, job_step_num INTEGER,
    action TEXT, tool_args TEXT, tool_result_summary TEXT, reasoning_text TEXT,
    duration_ms INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    paper_external_id TEXT, call_type TEXT, chunk_index INTEGER, record_index INTEGER, field_name TEXT,
    system_prompt TEXT, user_prompt TEXT, raw_response TEXT,
    duration_ms INTEGER, error TEXT,
    http_status INTEGER, attempt INTEGER, model TEXT, response_body TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS datasets (
    name TEXT PRIMARY KEY,
    description TEXT,
    fields TEXT NOT NULL,
    metadata_fields TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def connect() -> sqlite3.Connection:
    path = Path(settings.db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was first created."""
    wanted = {
        "runs": {
            "total_failed": "INTEGER DEFAULT 0",
        },
        "llm_calls": {
            "http_status": "INTEGER",
            "attempt": "INTEGER",
            "model": "TEXT",
            "response_body": "TEXT",
        },
        "datasets": {
            "alignment_template": "TEXT",
        },
    }
    for table, columns in wanted.items():
        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if not existing:
            continue  # table absent (created by SCHEMA in init_db); nothing to alter
        for name, decl in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


def init_db() -> None:
    conn = connect()
    try:
        with conn:
            conn.executescript(SCHEMA)
            _migrate(conn)
    finally:
        conn.close()


def retention_sweep() -> None:
    days = max(0, settings.event_retention_days)
    conn = connect()
    try:
        with conn:
            for table in ("events", "llm_calls", "agent_steps", "papers"):
                conn.execute(
                    f"DELETE FROM {table} WHERE created_at < datetime('now', ?)",
                    (f"-{days} days",),
                )
            conn.execute(
                "DELETE FROM runs WHERE created_at < datetime('now', ?)",
                (f"-{days} days",),
            )
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()
