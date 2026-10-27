"""Read extracted records from a CSV export."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..models import ExtractedRecord


def _pick(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
        for key, value in row.items():
            if key and key.lower() == name.lower() and value not in (None, ""):
                return value
    return None


def read_csv(path: str | Path) -> list[ExtractedRecord]:
    """Read a CSV export into records."""
    records: list[ExtractedRecord] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            paper_id = str(_pick(row, "external_id", "paper_id") or "")
            record_index = _pick(row, "record_index")
            try:
                record_index_int = int(record_index) if record_index is not None else index
            except (TypeError, ValueError):
                record_index_int = index
            record_id = str(_pick(row, "record_id") or f"{paper_id}#{record_index_int}")
            neutral = _pick(row, "strain_neutral", "neutral_strain")
            records.append(
                ExtractedRecord(
                    record_id=record_id,
                    paper_id=paper_id,
                    mutation=str(_pick(row, "mutation") or ""),
                    protein=str(_pick(row, "protein") or "").strip().upper(),
                    subtype=str(_pick(row, "subtype", "Subtype") or "").strip(),
                    neutral_strain=str(neutral).strip() if neutral else None,
                    numbering_hint=(str(_pick(row, "numbering_hint")).strip() if _pick(row, "numbering_hint") else None),
                    record_index=record_index_int,
                    source_table=str(path),
                    raw=dict(row),
                )
            )
    return records
