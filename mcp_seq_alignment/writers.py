"""Output writers.

Results are written to a new file under ``output/``; the input dataset is never
touched. Both a JSON document (full detail) and a CSV (one row per record) are
produced so the results can be inspected in a spreadsheet.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .models import MappingResult, RunSummary

CSV_COLUMNS = [
    "record_id",
    "paper_id",
    "record_index",
    "mutation",
    "protein",
    "subtype",
    "neutral_strain",
    "status",
    "inferred_numbering",
    "paper_position",
    "background_position",
    "global_position",
    "global_reference_aa",
    "background_aa",
    "mutant_aa",
    "global_mutation_1letter",
    "global_mutation_3letter",
    "accession",
    "identity",
    "coverage",
    "confidence",
    "warnings",
    "error",
]


def timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def output_paths(output_dir: str | Path, dataset: str, slug: str | None = None) -> tuple[Path, Path]:
    """Return ``(json_path, csv_path)`` for a run, never overwriting."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    safe_dataset = "".join(c if c.isalnum() or c in "-_" else "_" for c in dataset) or "dataset"
    stamp = slug or timestamp_slug()
    base = directory / f"mapping_{safe_dataset}_{stamp}"
    json_path = base.with_suffix(".json")
    csv_path = base.with_suffix(".csv")

    counter = 1
    while json_path.exists() or csv_path.exists():
        json_path = directory / f"mapping_{safe_dataset}_{stamp}_{counter}.json"
        csv_path = directory / f"mapping_{safe_dataset}_{stamp}_{counter}.csv"
        counter += 1
    return json_path, csv_path


def _numbering_text(result: MappingResult) -> str:
    numbering = result.inferred_numbering or {}
    scheme = numbering.get("scheme")
    offset = numbering.get("offset")
    if scheme is None:
        return ""
    if offset is None:
        return str(scheme)
    return f"{scheme} ({int(offset):+d})"


def write_json(path: str | Path, results: Iterable[MappingResult], summary: RunSummary) -> Path:
    target = Path(path)
    payload: dict[str, Any] = {
        "summary": summary.to_dict(),
        "results": [result.to_dict() for result in results],
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def write_csv(path: str | Path, results: Iterable[MappingResult]) -> Path:
    target = Path(path)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for result in results:
            row = result.to_dict()
            row["inferred_numbering"] = _numbering_text(result)
            row["warnings"] = "; ".join(result.warnings)
            writer.writerow({key: row.get(key) for key in CSV_COLUMNS})
    return target


def write_all(
    output_dir: str | Path,
    dataset: str,
    results: list[MappingResult],
    summary: RunSummary,
    slug: str | None = None,
) -> tuple[Path, Path]:
    json_path, csv_path = output_paths(output_dir, dataset, slug)
    write_json(json_path, results, summary)
    write_csv(csv_path, results)
    return json_path, csv_path
