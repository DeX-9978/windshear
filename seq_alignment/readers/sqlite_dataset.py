"""Read-only access to extraction datasets stored in SQLite.

Datasets live in ``extraction.db`` as a registry table ``datasets`` plus one
physical table per dataset named ``ds_<name>``. This module opens the database
in read-only mode so the input can never be modified.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from ..models import ExtractedRecord

DATASET_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# Dataset column -> spec field name.
COLUMN_ALIASES: dict[str, str] = {
    "external_id": "paper_id",
    "paper_id": "paper_id",
    "mutation": "mutation",
    "protein": "protein",
    "subtype": "subtype",
    "strain_neutral": "neutral_strain",
    "neutral_strain": "neutral_strain",
    "numbering_hint": "numbering_hint",
    "record_index": "record_index",
}


class DatasetError(RuntimeError):
    """Raised when a dataset cannot be read."""


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise DatasetError(f"database not found: {db_path}")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def table_name(dataset: str) -> str:
    """Physical table name for a dataset, validated against the name rule."""
    if not DATASET_NAME_RE.match(dataset):
        raise DatasetError(f"invalid dataset name: {dataset!r}")
    return f"ds_{dataset}"


def list_datasets(db_path: str | Path) -> list[dict[str, Any]]:
    """Return the dataset registry with row counts."""
    path = Path(db_path)
    conn = _connect_readonly(path)
    try:
        rows = conn.execute("SELECT name, description, fields, created_at FROM datasets ORDER BY name").fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            name = row["name"]
            try:
                count = conn.execute(f'SELECT COUNT(*) AS c FROM "{table_name(name)}"').fetchone()["c"]
            except sqlite3.Error:
                count = 0
            try:
                fields = json.loads(row["fields"]) if row["fields"] else []
            except (TypeError, ValueError):
                fields = []
            result.append(
                {
                    "name": name,
                    "description": row["description"],
                    "fields": fields,
                    "created_at": row["created_at"],
                    "row_count": count,
                }
            )
        return result
    finally:
        conn.close()


def _normalise_row(row: sqlite3.Row, dataset: str, ordinal: int) -> ExtractedRecord:
    """Map a dataset row onto the spec field names.

    ``record_index`` is not unique in practice: a dataset table accumulates rows
    from several extraction runs, so the same ``(external_id, record_index)``
    can appear many times with different content. ``record_id`` therefore also
    carries the row's ordinal within the table, which keeps it unique and stable
    for a given ordering.
    """
    data = {key: row[key] for key in row.keys()}

    def pick(*names: str) -> Any:
        for name in names:
            if name in data and data[name] not in (None, ""):
                return data[name]
            # Case-insensitive fallback (datasets use "Subtype").
            for key, value in data.items():
                if key.lower() == name.lower() and value not in (None, ""):
                    return value
        return None

    paper_id = str(pick("external_id", "paper_id") or "")
    record_index = pick("record_index")
    try:
        record_index_int = int(record_index) if record_index is not None else None
    except (TypeError, ValueError):
        record_index_int = None

    if record_index_int is not None:
        record_id = f"{paper_id}#{record_index_int}.{ordinal}"
    else:
        record_id = f"{paper_id}#{ordinal}"

    return ExtractedRecord(
        record_id=record_id,
        paper_id=paper_id,
        mutation=str(pick("mutation") or ""),
        protein=str(pick("protein") or "").strip().upper(),
        subtype=str(pick("subtype") or "").strip(),
        neutral_strain=(str(pick("strain_neutral", "neutral_strain")).strip() if pick("strain_neutral", "neutral_strain") else None),
        numbering_hint=(str(pick("numbering_hint")).strip() if pick("numbering_hint") else None),
        record_index=record_index_int,
        source_table=table_name(dataset),
        raw=data,
    )


def read_dataset(
    db_path: str | Path,
    dataset: str,
    limit: int | None = None,
    offset: int = 0,
) -> list[ExtractedRecord]:
    """Read records from a dataset table, ordered deterministically."""
    path = Path(db_path)
    conn = _connect_readonly(path)
    try:
        table = table_name(dataset)
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if not exists:
            raise DatasetError(f"dataset table not found: {table}")

        sql = f'SELECT * FROM "{table}" ORDER BY external_id, record_index, rowid'
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])

        rows = conn.execute(sql, params).fetchall()
        return [_normalise_row(row, dataset, ordinal) for ordinal, row in enumerate(rows)]
    finally:
        conn.close()


def dataset_columns(db_path: str | Path, dataset: str) -> list[str]:
    """Column names of a dataset table."""
    conn = _connect_readonly(Path(db_path))
    try:
        rows = conn.execute(f'PRAGMA table_info("{table_name(dataset)}")').fetchall()
        return [row["name"] for row in rows]
    finally:
        conn.close()
