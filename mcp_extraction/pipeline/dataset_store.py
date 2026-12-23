"""File-based dataset store (no database).

Layout (see app/pipeline/filestore.py):
    output/<name>.tsv         extraction rows
    output/<name>.meta.json   {name, description, fields, metadata_fields,
                               created_at}

The TSV header is the sanitized extraction field names plus the metadata
columns ``external_id,title,year,doi,record_index,extracted_at``.
Rows are keyed by ``(external_id, record_index)``.
"""

from __future__ import annotations

import json
import re

from mcp_extraction.logging_setup import get_logger
from mcp_extraction.models import DatasetCreate, now_iso
from mcp_extraction.pipeline import filestore

log = get_logger("pipeline.dataset_store")

DATASET_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_META_COLUMNS = ["external_id", "title", "year", "doi", "record_index", "extracted_at", "reviewer_verdict", "reviewer_note"]


class DatasetExistsError(Exception):
    pass


class DatasetNotFoundError(Exception):
    pass


def _sanitize_column(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _read_meta(name: str) -> dict | None:
    return filestore.read_json(filestore.dataset_meta_path(name))


def _write_meta(name: str, meta: dict) -> None:
    filestore._atomic_write_json(filestore.dataset_meta_path(name), meta)


def _tsv_header(field_names: list[str]) -> list[str]:
    return [_sanitize_column(f) for f in field_names] + _META_COLUMNS


def dataset_exists(name: str) -> bool:
    return filestore.dataset_meta_path(name).is_file()


def get_dataset(name: str) -> dict | None:
    meta = _read_meta(name)
    if meta is None:
        return None
    return meta


def create_dataset(payload: DatasetCreate, owner: str = "_local") -> None:
    if dataset_exists(payload.name):
        log.warning("dataset create rejected: %r already exists", payload.name)
        raise DatasetExistsError(payload.name)
    meta = {
        "name": payload.name,
        "description": payload.description,
        "fields": [f.model_dump() for f in payload.fields],
        "metadata_fields": list(payload.metadata_fields),
        "owner": owner,
        "created_at": now_iso(),
    }
    _write_meta(payload.name, meta)
    filestore.write_tsv(
        filestore.dataset_tsv_path(payload.name),
        _tsv_header([f["name"] for f in meta["fields"]]),
        [],
    )
    log.info(
        "dataset created name=%r fields=%d metadata=%d",
        payload.name,
        len(meta["fields"]),
        len(meta["metadata_fields"]),
    )


def list_datasets(owner: str | None = None) -> list[dict]:
    ddir = filestore.datasets_dir()
    if not ddir.is_dir():
        return []
    results = []
    for meta_path in sorted(ddir.glob("*.meta.json")):
        meta = filestore.read_json(meta_path)
        if meta is None:
            continue
        # Datasets without an owner field were created before auth; treat as _local.
        meta_owner = meta.get("owner", "_local")
        if owner is not None and meta_owner != owner:
            continue
        name = meta.get("name") or meta_path.name[: -len(".meta.json")]
        header, rows = filestore.read_tsv(filestore.dataset_tsv_path(name))
        results.append(
            {
                "name": name,
                "description": meta.get("description"),
                "fields": meta.get("fields", []),
                "created_at": meta.get("created_at"),
                "row_count": len(rows),
            }
        )
    results.sort(key=lambda d: d.get("created_at") or "", reverse=True)
    return results


def get_existing_external_ids(name: str) -> set[str]:
    """Return the set of external_ids already written to the dataset TSV."""
    header, rows = filestore.read_tsv(filestore.dataset_tsv_path(name))
    if not header or "external_id" not in header:
        return set()
    idx = header.index("external_id")
    return {row[idx] for row in rows if len(row) > idx and row[idx]}


def write_records(name: str, field_names: list[str], rows: list[dict]) -> list[tuple[str, int]]:
    """Append rows, skipping any whose external_id is already in the dataset.

    Opens the TSV file once for the whole batch to avoid Windows file-lock
    races that occur when opening/closing once per row. Returns the
    (external_id, record_index) keys of the rows actually written.
    """
    if not rows:
        log.info("dataset write skipped name=%r: no rows", name)
        return []
    header = _tsv_header(field_names)
    existing = get_existing_external_ids(name)
    new_rows = [r for r in rows if r.get("external_id") not in existing]
    skipped = len(rows) - len(new_rows)
    if not new_rows:
        log.info(
            "dataset write skipped name=%r: all %d row(s) already present",
            name, len(rows),
        )
        return []
    value_rows = [[row.get(c) for c in header] for row in new_rows]
    filestore.append_tsv_rows(filestore.dataset_tsv_path(name), header, value_rows)
    keys = [
        (row.get("external_id"), int(row.get("record_index") or 0))
        for row in new_rows
    ]
    log.info(
        "dataset write name=%r rows=%d skipped=%d columns=%d",
        name, len(new_rows), skipped, len(header),
    )
    return keys


def get_records(name: str, limit: int = 100, offset: int = 0) -> tuple[int, list[dict]]:
    header, data_rows = filestore.read_tsv(filestore.dataset_tsv_path(name))
    if not header:
        return 0, []
    page = data_rows[offset : offset + limit]
    return len(data_rows), [dict(zip(header, row)) for row in page]
