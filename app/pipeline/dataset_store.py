"""File-based dataset store (no database).

Layout (see app/pipeline/filestore.py):
    output/datasets/<name>.tsv         extraction rows (+ alignment_* columns)
    output/datasets/<name>.meta.json   {name, description, fields, metadata_fields,
                                        created_at, alignment_template}

The TSV header is the sanitized extraction field names plus the metadata
columns ``external_id,title,year,doi,record_index,extracted_at``. Alignment
output columns (``alignment_{field}``) are appended to the header on merge.
Rows are keyed by ``(external_id, record_index)``.
"""

from __future__ import annotations

import json
import re

from app.logging_setup import get_logger
from app.models import DatasetCreate, now_iso
from app.pipeline import filestore

log = get_logger("pipeline.dataset_store")

DATASET_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_META_COLUMNS = ["external_id", "title", "year", "doi", "record_index", "extracted_at"]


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


def create_dataset(payload: DatasetCreate) -> None:
    if dataset_exists(payload.name):
        log.warning("dataset create rejected: %r already exists", payload.name)
        raise DatasetExistsError(payload.name)
    meta = {
        "name": payload.name,
        "description": payload.description,
        "fields": [f.model_dump() for f in payload.fields],
        "metadata_fields": list(payload.metadata_fields),
        "created_at": now_iso(),
        "alignment_template": None,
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


def list_datasets() -> list[dict]:
    ddir = filestore.datasets_dir()
    if not ddir.is_dir():
        return []
    results = []
    for meta_path in sorted(ddir.glob("*.meta.json")):
        meta = filestore.read_json(meta_path)
        if meta is None:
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


def write_records(name: str, field_names: list[str], rows: list[dict]) -> list[tuple[str, int]]:
    """Append rows and return their (external_id, record_index) keys.

    Empty list when there is nothing to write.
    """
    if not rows:
        log.info("dataset write skipped name=%r: no rows", name)
        return []
    header = _tsv_header(field_names)
    keys: list[tuple[str, int]] = []
    tsv = filestore.dataset_tsv_path(name)
    for row in rows:
        values = [row.get(c) for c in header]
        filestore.append_tsv_row(tsv, header, values)
        keys.append((row.get("external_id"), int(row.get("record_index") or 0)))
    log.info("dataset write name=%r rows=%d columns=%d", name, len(rows), len(header))
    return keys


def save_alignment_template(name: str, template: dict) -> None:
    meta = _read_meta(name)
    if meta is None:
        raise DatasetNotFoundError(name)
    meta["alignment_template"] = template
    _write_meta(name, meta)
    log.info("alignment template saved dataset=%r", name)


def get_alignment_template(name: str) -> dict | None:
    meta = _read_meta(name)
    if meta is None:
        return None
    return meta.get("alignment_template")


def clear_alignment_template(name: str) -> None:
    meta = _read_meta(name)
    if meta is None:
        raise DatasetNotFoundError(name)
    meta["alignment_template"] = None
    _write_meta(name, meta)
    log.info("alignment template cleared dataset=%r", name)


def update_alignment_results(
    name: str, keys: list[tuple[str, int]], columns: list[str], rows: list[dict]
) -> None:
    """Write alignment output values onto dataset rows by (external_id, record_index).

    Missing ``alignment_{column}`` header columns are appended; the TSV is
    rewritten atomically.
    """
    if not keys or not columns:
        return
    tsv = filestore.dataset_tsv_path(name)
    header, raw_rows = filestore.read_tsv(tsv)
    data_rows = [dict(zip(header, row)) for row in raw_rows]
    align_columns = [_sanitize_column(f"alignment_{c}") for c in columns]
    new_header = list(header)
    for col in align_columns:
        if col not in new_header:
            new_header.append(col)
    by_key = {(row.get("external_id"), int(row.get("record_index") or 0)): row for row in data_rows}
    for key, values in zip(keys, rows):
        target = by_key.get((key[0], int(key[1] or 0)))
        if target is None:
            continue
        for col, value in zip(align_columns, values.values() if isinstance(values, dict) else values):
            target[col] = "" if value is None else value
    filestore.write_tsv(
        tsv,
        new_header,
        [[row.get(c) for c in new_header] for row in data_rows],
    )
    log.info(
        "alignment results written dataset=%r rows=%d columns=%d",
        name,
        len(keys),
        len(columns),
    )


def get_records(name: str, limit: int = 100, offset: int = 0) -> tuple[int, list[dict]]:
    header, data_rows = filestore.read_tsv(filestore.dataset_tsv_path(name))
    if not header:
        return 0, []
    page = data_rows[offset : offset + limit]
    return len(data_rows), [dict(zip(header, row)) for row in page]
