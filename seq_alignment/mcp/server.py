"""Alignment MCP server — exposes the seq_alignment pipeline as MCP tools.

Completely isolated from app.*. Accepts extracted records as a JSON list or as
a path to a TSV file. Writes results to its own configured output directory.

NOTE: If a tsv_path is provided before the extraction run has completed, the TSV
may be incomplete. Callers should wait for extraction to complete before aligning.
"""
from __future__ import annotations

import asyncio
import csv
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from seq_alignment.config import BASE_DIR
from seq_alignment.mcp.template import AlignmentTemplate
from seq_alignment.models import ExtractedRecord

mcp = FastMCP("windshear-alignment")

# User-registered reference sequences are stored here, separated by kind.
# Files expire after _TTL_SECONDS and are deleted on next access.
_USER_REFS_DIR = BASE_DIR / "user_references"
_REF_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_VALID_KINDS = ("global", "subtype")
_TTL_SECONDS = 3600  # 1 hour


def _refs_dir(kind: str) -> Path:
    d = _USER_REFS_DIR / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def _is_expired(path: Path) -> bool:
    return (time.time() - path.stat().st_mtime) > _TTL_SECONDS


def _expires_at_iso(path: Path) -> str:
    ts = path.stat().st_mtime + _TTL_SECONDS
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sweep_expired() -> None:
    """Delete all expired reference files."""
    if not _USER_REFS_DIR.exists():
        return
    for kind in _VALID_KINDS:
        kind_dir = _USER_REFS_DIR / kind
        if kind_dir.is_dir():
            for f in kind_dir.glob("*.fasta"):
                if _is_expired(f):
                    f.unlink(missing_ok=True)


def _resolve_ref(value: str | None) -> str | None:
    """Replace 'ref:<name>' with the absolute path of the registered file.

    Searches global/ first, then subtype/. Expired files are deleted and
    treated as not found. Returns the value unchanged for plain text or paths.
    """
    if value is None:
        return None
    text = value.strip()
    if not text.startswith("ref:"):
        return value
    name = text[4:].strip()
    if not _REF_NAME_RE.match(name):
        raise ValueError(f"invalid reference name {name!r} — use letters, digits, hyphens, underscores only")
    for kind in _VALID_KINDS:
        candidate = _USER_REFS_DIR / kind / f"{name}.fasta"
        if candidate.is_file():
            if _is_expired(candidate):
                candidate.unlink(missing_ok=True)
                raise ValueError(
                    f"registered reference {name!r} has expired (TTL {_TTL_SECONDS // 60} min) — "
                    "re-register it with register_reference"
                )
            return str(candidate)
    raise ValueError(
        f"registered reference {name!r} not found — "
        "use register_reference to add it first"
    )

_log = logging.getLogger("seq_alignment.mcp")


def _pick(data: dict, name: str) -> str | None:
    """Case-insensitive column pick, skip None/empty."""
    lowered = {str(k).strip().lower(): v for k, v in data.items()}
    v = lowered.get(name.strip().lower())
    return str(v).strip() if v is not None and str(v).strip() else None


def _build_extracted_records(
    rows: list[dict],
    template: AlignmentTemplate,
) -> tuple[list[ExtractedRecord], str | None]:
    """Convert input rows to ExtractedRecord objects. Returns (records, error)."""
    mapping = template.mapping
    records: list[ExtractedRecord] = []
    for i, row in enumerate(rows):
        mutation = _pick(row, mapping.mutation)
        protein = _pick(row, mapping.protein)
        if mutation is None or protein is None:
            continue
        record_id = row.get("external_id") or f"row_{i}"
        subtype = str(_pick(row, mapping.subtype) or "") if mapping.subtype else ""
        neutral_strain = _pick(row, mapping.neutral_strain) if mapping.neutral_strain else None
        numbering_hint = _pick(row, mapping.numbering_hint) if mapping.numbering_hint else None
        records.append(
            ExtractedRecord(
                record_id=f"{record_id}#{i}",
                paper_id=str(record_id),
                mutation=mutation,
                protein=protein,
                subtype=subtype,
                neutral_strain=neutral_strain,
                numbering_hint=numbering_hint,
                record_index=i,
            )
        )
    return records, None


def _rows_from_tsv(tsv_path: str, template: AlignmentTemplate) -> tuple[list[dict], str | None]:
    """Parse a TSV file and check that mapped columns exist."""
    path = Path(tsv_path)
    if not path.exists():
        return [], f"TSV file not found: {tsv_path}"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
        headers = reader.fieldnames or []
    lower_headers = {h.lower() for h in headers}
    for role in ("mutation", "protein"):
        col = getattr(template.mapping, role)
        if col and col.lower() not in lower_headers:
            return [], f"column {col!r} not found in TSV — available: {list(headers)}"
    return rows, None


def _run_mapper_sync(
    records: list[ExtractedRecord],
    template: AlignmentTemplate,
    job_name: str,
) -> dict[str, Any]:
    """Blocking mapper execution. Run via asyncio.to_thread."""
    from seq_alignment.alignment.mafft import MafftAligner
    from seq_alignment.config import MapperConfig
    from seq_alignment.log_config import attach_run_file, detach_handler
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.ncbi.cache import NcbiCache
    from seq_alignment.ncbi.client import NcbiClient
    from seq_alignment.ncbi.resolver import BackgroundResolver
    from seq_alignment.readers.fasta import read_fasta_text
    from seq_alignment.references.database import ReferenceDB
    from seq_alignment.writers import write_all

    config = MapperConfig.load()
    config.ensure_dirs()
    logging.getLogger("seq_alignment").setLevel(
        getattr(logging, config.log_level.upper(), logging.INFO)
    )
    handler, log_path = attach_run_file(config.log_dir, job_name)
    try:
        global_records = read_fasta_text(template.references.global_fasta)
        subtype_records = (
            read_fasta_text(template.references.subtype_fasta)
            if template.references.subtype_fasta
            else []
        )
        references = ReferenceDB(global_records, subtype_records, config.signal_peptide_lengths)
        if not references.global_records:
            return {"status": "failed", "message": "no global reference sequences parsed from template FASTA"}

        mafft = MafftAligner(
            command=config.mafft_command,
            extra_args=tuple(config.mafft_extra_args),
            timeout_s=config.mafft_timeout_s,
        )
        if mafft.version() is None:
            return {"status": "failed", "message": f"MAFFT not available (command: {config.mafft_command})"}

        cache = NcbiCache(config.cache_dir, enabled=config.ncbi_use_cache)
        client = NcbiClient(
            email=config.ncbi_email,
            api_key=config.ncbi_api_key,
            tool=config.ncbi_tool,
            max_rps=config.ncbi_max_rps,
            timeout_s=config.ncbi_timeout_s,
            retries=config.ncbi_retries,
            cache=cache,
            offline=config.ncbi_offline,
        )
        resolver = BackgroundResolver(client, expected_lengths=references.expected_lengths())
        mapper = MutationMapper(config, references, resolver, mafft)
        results, summary = mapper.run(records, job_name)
        json_path, csv_path = write_all(config.output_dir, job_name, results, summary)

        counts = dict(summary.counts) if summary is not None else {}
        mapped = sum(counts.get(s, 0) for s in ("resolved", "resolved_fallback"))
        return {
            "status": "completed",
            "mapped": mapped,
            "total": summary.total if summary is not None else len(records),
            "counts": counts,
            "output_fields": template.output_fields,
            "results": [r.to_dict() for r in results],
            "output_files": {"json": str(json_path), "csv": str(csv_path)},
        }
    finally:
        detach_handler(handler)


@mcp.tool()
async def run_alignment(
    alignment_template: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    tsv_path: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """
    Run the sequence-alignment mapper.

    Provide either:
      - records: list of dicts from get_run or get_dataset_records (each row has
        external_id, title, year, doi, plus extracted field columns)
      - tsv_path: path to the extraction output TSV file on the same filesystem

    NOTE: If tsv_path is from an in-progress extraction run, the TSV may be
    incomplete. Wait for extraction to complete before calling this tool.

    references.global_fasta / references.subtype_fasta accept inline FASTA
    text (starting with '>') or a path to a FASTA file on the same filesystem.

    alignment_template: {
      mapping: {mutation: <col>, protein: <col>, subtype?: <col>, ...},
      references: {global_fasta: <fasta_text_or_path>, subtype_fasta?: <fasta_text_or_path>},
      output_fields: [<field_name>, ...]
    }

    Returns {status, mapped, total, counts, results:[...], output_files:{json, csv}}
    """
    if records is None and tsv_path is None:
        return {"error": "provide either records or tsv_path"}

    # Resolve any ref:<name> shortcuts before template construction.
    try:
        refs = alignment_template.get("references", {})
        resolved_refs = {
            **refs,
            "global_fasta": _resolve_ref(refs.get("global_fasta")),
            "subtype_fasta": _resolve_ref(refs.get("subtype_fasta")),
        }
        alignment_template = {**alignment_template, "references": resolved_refs}
    except ValueError as exc:
        return {"error": str(exc)}

    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"error": f"invalid alignment_template: {exc}"}

    if tsv_path is not None:
        rows, err = await asyncio.to_thread(_rows_from_tsv, tsv_path, template)
        if err:
            return {"error": err}
    else:
        rows = records or []

    if not rows:
        return {"status": "skipped", "message": "no records provided"}

    extracted, err = _build_extracted_records(rows, template)
    if err:
        return {"error": err}
    if not extracted:
        return {"status": "skipped", "message": "no records matched the mapped columns (mutation/protein both required)"}

    name = job_name or uuid.uuid4().hex[:12]
    result = await asyncio.to_thread(_run_mapper_sync, extracted, template, name)
    return result


def validate_alignment_template(
    alignment_template: dict[str, Any],
    field_names: list[str],
) -> dict[str, Any]:
    """Validate an alignment template against a list of field names. Returns {valid, problems}."""
    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"valid": False, "problems": [str(exc)]}
    problems = template.validate(field_names)
    return {"valid": len(problems) == 0, "problems": problems}


mcp.tool()(validate_alignment_template)


@mcp.tool()
async def list_alignment_outputs() -> dict[str, Any]:
    """List alignment output files previously written by this server."""
    from seq_alignment.config import MapperConfig
    config = await asyncio.to_thread(MapperConfig.load)
    output_dir = Path(config.output_dir)
    if not output_dir.exists():
        return {"outputs": []}
    outputs = []
    for json_file in sorted(output_dir.glob("*.json")):
        stem = json_file.stem
        csv_file = json_file.with_suffix(".csv")
        outputs.append({
            "name": stem,
            "json_path": str(json_file),
            "csv_path": str(csv_file) if csv_file.exists() else None,
        })
    return {"outputs": outputs}


@mcp.tool()
async def register_reference(
    name: str,
    fasta_text: str,
    kind: str = "global",
) -> dict[str, Any]:
    """
    Store a FASTA reference so it can be reused by name in alignment_template.

    To use this tool from Claude's chat: attach your .fasta file, then ask Claude
    to register it. Claude will read the file and pass its content here.

    name: short identifier — letters, digits, hyphens, underscores, max 64 chars
    fasta_text: FASTA content (must start with '>')
    kind: "global" (whole-proteome panel) or "subtype" (subtype-specific panel)

    After registering, pass "ref:<name>" in alignment_template.references.global_fasta
    or .subtype_fasta instead of pasting the full text every time.

    ⚠ Temporary storage: registered references are automatically deleted after 1 hour.

    Returns {name, kind, ref_key, expires_at, sequences, notice}
    """
    if not _REF_NAME_RE.match(name):
        return {"error": "name must be 1–64 characters: letters, digits, hyphens, underscores"}
    if kind not in _VALID_KINDS:
        return {"error": f"kind must be one of: {', '.join(_VALID_KINDS)}"}
    text = fasta_text.strip()
    if not text.startswith(">"):
        return {"error": "fasta_text must start with '>' — provide FASTA format, not raw sequence"}

    # Clean up any expired files before writing.
    await asyncio.to_thread(_sweep_expired)

    seq_count = text.count(">")
    dest = _refs_dir(kind) / f"{name}.fasta"
    dest.write_text(text, encoding="utf-8")

    return {
        "name": name,
        "kind": kind,
        "ref_key": f"ref:{name}",
        "sequences": seq_count,
        "expires_at": _expires_at_iso(dest),
        "notice": (
            f"⚠ This reference is stored temporarily and will be automatically "
            f"removed after {_TTL_SECONDS // 60} minutes. "
            f"Re-register it if you need it again after that."
        ),
    }


@mcp.tool()
async def list_references() -> dict[str, Any]:
    """List all registered FASTA references that have not yet expired."""
    await asyncio.to_thread(_sweep_expired)
    refs: list[dict] = []
    if _USER_REFS_DIR.exists():
        for kind in _VALID_KINDS:
            kind_dir = _USER_REFS_DIR / kind
            if kind_dir.is_dir():
                for fasta_file in sorted(kind_dir.glob("*.fasta")):
                    if not fasta_file.is_file():
                        continue
                    text = fasta_file.read_text(encoding="utf-8", errors="replace")
                    refs.append({
                        "name": fasta_file.stem,
                        "kind": kind,
                        "ref_key": f"ref:{fasta_file.stem}",
                        "sequences": text.count(">"),
                        "size_bytes": fasta_file.stat().st_size,
                        "expires_at": _expires_at_iso(fasta_file),
                    })
    return {
        "references": refs,
        "notice": f"References are temporary and expire {_TTL_SECONDS // 60} min after registration.",
    }


@mcp.tool()
async def delete_reference(name: str) -> dict[str, Any]:
    """Delete a registered FASTA reference by name."""
    if not _REF_NAME_RE.match(name):
        return {"error": "invalid reference name"}
    deleted = []
    for kind in _VALID_KINDS:
        candidate = _USER_REFS_DIR / kind / f"{name}.fasta"
        if candidate.is_file():
            candidate.unlink()
            deleted.append(kind)
    if not deleted:
        return {"error": f"no registered reference named {name!r}"}
    return {"deleted": name, "kinds": deleted}


if __name__ == "__main__":
    mcp.run()
