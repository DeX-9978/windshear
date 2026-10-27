"""Read extracted records from pipeline run-result JSON files.

The pipeline writes ``results/*.json`` with ``papers[].records[]``. This adapter
lets the mapper consume those files directly, which is the only place a
``record_id`` (``r1..rN``) is persisted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import ExtractedRecord


def _pick(data: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in data and data[name] not in (None, ""):
            return data[name]
        for key, value in data.items():
            if key.lower() == name.lower() and value not in (None, ""):
                return value
    return None


def read_results_json(path: str | Path) -> list[ExtractedRecord]:
    """Flatten ``papers[].records[]`` into records."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    papers = payload.get("papers") if isinstance(payload, dict) else None
    if papers is None and isinstance(payload, list):
        papers = payload
    if not isinstance(papers, list):
        return []

    records: list[ExtractedRecord] = []
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        paper_id = str(_pick(paper, "external_id", "paper_id", "id") or "")
        for index, raw in enumerate(paper.get("records") or []):
            if not isinstance(raw, dict):
                continue
            record_id = str(_pick(raw, "record_id") or f"{paper_id}#{index}")
            neutral = _pick(raw, "strain_neutral", "neutral_strain")
            records.append(
                ExtractedRecord(
                    record_id=record_id,
                    paper_id=paper_id,
                    mutation=str(_pick(raw, "mutation") or ""),
                    protein=str(_pick(raw, "protein") or "").strip().upper(),
                    subtype=str(_pick(raw, "subtype", "Subtype") or "").strip(),
                    neutral_strain=str(neutral).strip() if neutral else None,
                    numbering_hint=(str(_pick(raw, "numbering_hint")).strip() if _pick(raw, "numbering_hint") else None),
                    record_index=index,
                    source_table=str(path),
                    raw=raw,
                )
            )
    return records
