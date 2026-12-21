"""File-based storage: TSV/JSONL run artifacts, dataset files, zip-at-completion.

Layout (no database):
    output_log/<run_id>/        live during a run
        run.json                run status/totals (rewritten on update)
        papers.tsv              one row per paper
        events.jsonl            one JSON object per line (line number = event id)
        agent_steps.jsonl       one JSON object per line
    output_log/<run_id>.zip     zipped + loose dir removed at terminal state
    output/<name>.tsv           extracted dataset rows (+ alignment_* columns)
    output/<name>.meta.json

output_log/ (run archives) and output/ (extracted TSVs) are both swept after
EVENT_RETENTION_DAYS (default 30). LLM prompt/response transcripts live in
logs/agent/<run_id>.log (LLMClient).
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable, Optional

from mcp_extraction.config import settings

# TSV has no quoting standard, so escape the three structural characters.
_TSV_ESCAPES = (("\\", "\\\\"), ("\t", "\\t"), ("\n", "\\n"), ("\r", "\\r"))


def escape_tsv(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    for src, dst in _TSV_ESCAPES:
        text = text.replace(src, dst)
    return text


def unescape_tsv(value: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            nxt = value[i + 1]
            if nxt in ("t", "n", "r", "\\"):
                out.append({"t": "\t", "n": "\n", "r": "\r", "\\": "\\"}[nxt])
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def output_root() -> Path:
    """Root for extraction run archives (run dirs + zips)."""
    return Path(settings.log_dir).parent / "output_log"


def datasets_root() -> Path:
    """Root for extracted dataset TSVs (flat: <name>.tsv + <name>.meta.json)."""
    return Path(settings.log_dir).parent / "output"


def run_dir(run_id: str) -> Path:
    return output_root() / run_id


def datasets_dir() -> Path:
    return datasets_root()


def dataset_tsv_path(name: str) -> Path:
    return datasets_dir() / f"{name}.tsv"


def dataset_meta_path(name: str) -> Path:
    return datasets_dir() / f"{name}.meta.json"


def run_zip_path(run_id: str) -> Path:
    return output_root() / f"{run_id}.zip"


def run_tsv_path(run_id: str) -> Path:
    """Path for a per-run TSV export (output/<run_id>.tsv)."""
    return datasets_root() / f"{run_id}.tsv"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def append_jsonl(path: Path, payload: dict[str, Any]) -> int:
    """Append one JSON line; returns the 1-based line number (the record id)."""
    _ensure_dir(path.parent)
    with path.open("a+", encoding="utf-8") as fh:
        fh.seek(0)
        existing = sum(1 for _ in fh)
        fh.write(json.dumps(payload, default=str) + "\n")
        return existing + 1


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows


def write_tsv(path: Path, header: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    _ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(escape_tsv(c) for c in header) + "\n")
        for row in rows:
            fh.write("\t".join(escape_tsv(v) for v in row) + "\n")
    os.replace(tmp, path)


def append_tsv_row(path: Path, header: Iterable[str], row: Iterable[Any]) -> None:
    _ensure_dir(path.parent)
    exists = path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        if not exists:
            fh.write("\t".join(header) + "\n")
        fh.write("\t".join(escape_tsv(v) for v in row) + "\n")


def append_tsv_rows(
    path: Path, header: Iterable[str], rows: Iterable[Iterable[Any]]
) -> None:
    """Write all rows in a single open/close to avoid Windows file-lock races."""
    _ensure_dir(path.parent)
    exists = path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        if not exists:
            fh.write("\t".join(escape_tsv(c) for c in header) + "\n")
        for row in rows:
            fh.write("\t".join(escape_tsv(v) for v in row) + "\n")


def read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    """Returns (header, rows) with escape sequences decoded."""
    if not path.is_file():
        return [], []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return [], []
    header = [unescape_tsv(c) for c in lines[0].split("\t")]
    rows = [[unescape_tsv(c) for c in line.split("\t")] for line in lines[1:] if line]
    return header, rows


def zip_run_dir(run_id: str) -> Optional[Path]:
    """Zip the run dir at terminal state and remove the loose dir.

    Returns the zip path, or None if there is nothing to zip.
    """
    src = run_dir(run_id)
    if not src.is_dir():
        return None
    dest = run_zip_path(run_id)
    _ensure_dir(dest.parent)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src.parent))
    shutil.rmtree(src, ignore_errors=True)
    return dest


def read_run_file(run_id: str, filename: str) -> Optional[str]:
    """Read a file from a live run dir or from its completed zip."""
    live = run_dir(run_id) / filename
    if live.is_file():
        return live.read_text(encoding="utf-8")
    zip_path = run_zip_path(run_id)
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            name = f"{run_id}/{filename}"
            if name in zf.namelist():
                return zf.read(name).decode("utf-8")
    return None


def delete_run(run_id: str) -> None:
    shutil.rmtree(run_dir(run_id), ignore_errors=True)
    zip_path = run_zip_path(run_id)
    if zip_path.is_file():
        zip_path.unlink()


def sweep_old_runs(retention_days: int) -> None:
    """Delete run archives and extracted dataset files older than the retention window."""
    if retention_days <= 0:
        return
    now = time.time()
    max_age = retention_days * 86400
    for root in (output_root(), datasets_root()):
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            try:
                age = now - entry.stat().st_mtime
            except OSError:
                continue
            if age > max_age:
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
