from __future__ import annotations

import json
import re

from app.db import connect
from app.logging_setup import get_logger
from app.models import DatasetCreate

log = get_logger("pipeline.dataset_store")

DATASET_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class DatasetExistsError(Exception):
    pass


class DatasetNotFoundError(Exception):
    pass


def _sanitize_column(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _table_name(name: str) -> str:
    return f"ds_{name}"


def dataset_exists(name: str) -> bool:
    conn = connect()
    try:
        row = conn.execute("SELECT 1 FROM datasets WHERE name = ?", (name,)).fetchone()
        return row is not None
    finally:
        conn.close()


def get_dataset(name: str) -> dict | None:
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM datasets WHERE name = ?", (name,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["fields"] = json.loads(data["fields"])
        data["metadata_fields"] = json.loads(data["metadata_fields"])
        return data
    finally:
        conn.close()


def create_dataset(payload: DatasetCreate) -> None:
    if dataset_exists(payload.name):
        log.warning("dataset create rejected: %r already exists", payload.name)
        raise DatasetExistsError(payload.name)
    conn = connect()
    try:
        with conn:
            conn.execute(
                "INSERT INTO datasets (name, description, fields, metadata_fields) VALUES (?, ?, ?, ?)",
                (
                    payload.name,
                    payload.description,
                    json.dumps([f.model_dump() for f in payload.fields]),
                    json.dumps(payload.metadata_fields),
                ),
            )
            columns = [
                f'"{_sanitize_column(f.name)}" TEXT' for f in payload.fields
            ]
            for meta in payload.metadata_fields:
                meta_type = "INTEGER" if meta == "year" else "TEXT"
                columns.append(f'"{_sanitize_column(meta)}" {meta_type}')
            columns.append('"record_index" INTEGER')
            columns.append('"extracted_at" TEXT')
            conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{_table_name(payload.name)}" ({", ".join(columns)})'
            )
        log.info(
            "dataset created name=%r fields=%d metadata=%d",
            payload.name,
            len(payload.fields),
            len(payload.metadata_fields),
        )
    finally:
        conn.close()


def list_datasets() -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT name, description, fields, created_at FROM datasets ORDER BY created_at DESC"
        ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            name = data["name"]
            count = 0
            try:
                count = conn.execute(
                    f'SELECT COUNT(*) FROM "{_table_name(name)}"'
                ).fetchone()[0]
            except Exception:
                count = 0
            data["row_count"] = count
            data["fields"] = json.loads(data["fields"])
            results.append(data)
        return results
    finally:
        conn.close()


def write_records(name: str, field_names: list[str], rows: list[dict]) -> list[int]:
    """Insert rows and return their rowids (empty list when nothing to write)."""
    if not rows:
        log.info("dataset write skipped name=%r: no rows", name)
        return []
    columns = [_sanitize_column(f) for f in field_names]
    columns += ["external_id", "title", "year", "doi", "record_index", "extracted_at"]
    placeholders = ", ".join("?" for _ in columns)
    quoted = ", ".join(f'"{c}"' for c in columns)
    conn = connect()
    try:
        rowids: list[int] = []
        with conn:
            for row in rows:
                values = [row.get(c) for c in columns]
                cursor = conn.execute(
                    f'INSERT INTO "{_table_name(name)}" ({quoted}) VALUES ({placeholders})',
                    values,
                )
                rowids.append(int(cursor.lastrowid))
        log.info("dataset write name=%r rows=%d columns=%d", name, len(rows), len(columns))
        return rowids
    finally:
        conn.close()


def save_alignment_template(name: str, template: dict) -> None:
    conn = connect()
    try:
        with conn:
            updated = conn.execute(
                "UPDATE datasets SET alignment_template = ? WHERE name = ?",
                (json.dumps(template), name),
            ).rowcount
        if not updated:
            raise DatasetNotFoundError(name)
        log.info("alignment template saved dataset=%r", name)
    finally:
        conn.close()


def get_alignment_template(name: str) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT alignment_template FROM datasets WHERE name = ?", (name,)
        ).fetchone()
        if not row or not row["alignment_template"]:
            return None
        return json.loads(row["alignment_template"])
    finally:
        conn.close()


def clear_alignment_template(name: str) -> None:
    conn = connect()
    try:
        with conn:
            updated = conn.execute(
                "UPDATE datasets SET alignment_template = NULL WHERE name = ?",
                (name,),
            ).rowcount
        if not updated:
            raise DatasetNotFoundError(name)
        log.info("alignment template cleared dataset=%r", name)
    finally:
        conn.close()


def ensure_alignment_columns(name: str, columns: list[str]) -> None:
    """Add any missing ``alignment_{field}`` columns to the dataset table."""
    if not columns:
        return
    conn = connect()
    try:
        existing = {
            row["name"]
            for row in conn.execute(f'PRAGMA table_info("{_table_name(name)}")').fetchall()
        }
        with conn:
            for column in columns:
                sanitized = _sanitize_column(f"alignment_{column}")
                if sanitized not in existing:
                    conn.execute(
                        f'ALTER TABLE "{_table_name(name)}" ADD COLUMN "{sanitized}" TEXT'
                    )
    finally:
        conn.close()


def update_alignment_results(
    name: str, rowids: list[int], columns: list[str], rows: list[dict]
) -> None:
    """Write alignment output values onto dataset rows by rowid."""
    if not rowids or not columns:
        return
    conn = connect()
    try:
        with conn:
            for rowid, row in zip(rowids, rows):
                assignments = ", ".join(
                    f'"{_sanitize_column(f"alignment_{c}")}" = ?' for c in columns
                )
                values = [row.get(c) for c in columns]
                conn.execute(
                    f'UPDATE "{_table_name(name)}" SET {assignments} WHERE rowid = ?',
                    [*values, rowid],
                )
        log.info(
            "alignment results written dataset=%r rows=%d columns=%d",
            name,
            len(rowids),
            len(columns),
        )
    finally:
        conn.close()


def get_records(name: str, limit: int = 100, offset: int = 0) -> tuple[int, list[dict]]:
    table = _table_name(name)
    conn = connect()
    try:
        try:
            count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        except Exception:
            return 0, []
        rows = conn.execute(
            f'SELECT * FROM "{table}" LIMIT ? OFFSET ?', (limit, offset)
        ).fetchall()
        return count, [dict(r) for r in rows]
    finally:
        conn.close()
