"""FASTA reading and writing for the curated reference files.

The reference files use a two-part header: an underscore-delimited identifier
followed by a pipe-delimited description::

    >HA_H1N1_Human_2009_California07 HA|EPI_ISL_31553|A/California/07/2009|EPI177294|2009-04-09|A/H1N1|C1
    >NP_H5N8_Baikalteal_2014_KoreaDonglim3 NP|A/baikal teal/Korea/Donglim3/2014|2014-01-17|AHL21396||H5N8

The identifier is the reliable part: ``{protein}_{subtype}_{host}_{year}_{strain}``.
The description has variable arity and its trailing fields are free-form, so
protein and subtype are always taken from the identifier (any pathogen). The
description is scanned for a collection date and a strictly-formatted accession,
and retained verbatim in ``extra["fields"]``.

Legacy ``>id|protein=HA|subtype=H3`` headers are still accepted so hand-written
fixtures keep working.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

KNOWN_KEYS = {"id", "protein", "subtype", "signal_peptide", "desc", "description", "segment", "strain"}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Strict sequence accessions: GISAID EPI<digits>,
# RefSeq (NC_/NM_/NP_...), GenBank nucleotide (1-2 letters + 5-6 digits) and
# protein (3 letters + 5-7 digits), classic UniProt (e.g. Q9WFX3), each with an optional ``.version``.
_ISOLATE_RE = re.compile(r"^EPI_ISL_\d+$", re.IGNORECASE)
_ACCESSION_RE = re.compile(
    r"^(?:cds:)?(?:EPI\d+|[A-Z]{2}_\d{6,}|[A-Z]{1,2}\d{5,6}|[A-Z]{3}\d{5,7}|[OPQ]\d[A-Z0-9]{3}\d)(?:\.\d+)?$",
    re.IGNORECASE,
)


@dataclass
class FastaRecord:
    """One FASTA entry with parsed header metadata."""

    id: str
    sequence: str
    protein: str | None = None
    subtype: str | None = None
    signal_peptide: int | None = None
    description: str | None = None
    segment: int | None = None
    strain: str | None = None
    accession: str | None = None
    collection_date: str | None = None
    header: str | None = None
    extra: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.sequence)

    def residue(self, position: int) -> str | None:
        """1-based residue lookup; ``None`` when out of range."""
        if position < 1 or position > len(self.sequence):
            return None
        return self.sequence[position - 1]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "length": self.length,
            "protein": self.protein,
            "subtype": self.subtype,
            "signal_peptide": self.signal_peptide,
            "description": self.description,
            "segment": self.segment,
            "strain": self.strain,
            "accession": self.accession,
            "collection_date": self.collection_date,
        }


def _split_header(header: str) -> tuple[str, str]:
    """Split a header into ``(identifier, description)``."""
    text = header.strip().lstrip(">").strip()
    identifier, _, description = text.partition(" ")
    return identifier.strip(), description.strip()


def _parse_identifier(identifier: str) -> tuple[str | None, str | None, list[str]]:
    """Extract ``(protein, subtype, remaining identifier parts)``.

    The identifier is ``{protein}_{subtype}_...``; any identifier with at least
    two underscore-delimited tokens is accepted, whatever the pathogen. A single
    token (``seq1``) falls through to the legacy ``key=value`` parser.
    """
    parts = [p for p in identifier.split("_") if p]
    if len(parts) < 2:
        return None, None, parts
    return parts[0].upper(), parts[1].upper(), parts[2:]


def _scan_description(fields: list[str]) -> dict[str, str | None]:
    """Scan every description field for a collection date and an accession."""
    date = None
    accession = None
    isolate = None
    for raw in fields:
        value = raw.strip()
        if not value:
            continue
        if date is None and _DATE_RE.match(value):
            date = value
        elif accession is None and _ACCESSION_RE.match(value):
            accession = value
        elif isolate is None and _ISOLATE_RE.match(value):
            isolate = value
    # A sequence accession beats a GISAID isolate id when both are present.
    accession = accession or isolate
    return {"date": date, "accession": accession}


def parse_header(header: str) -> tuple[str, dict[str, object], list[str]]:
    """Split a FASTA header into ``(id, metadata, warnings)``."""
    warnings: list[str] = []
    identifier, description = _split_header(header)
    if not identifier:
        return "", {}, ["empty FASTA header"]

    protein, subtype, remainder = _parse_identifier(identifier)

    if protein is not None:
        fields = description.split("|") if description else []
        scanned = _scan_description(fields)
        metadata: dict[str, object] = {
            "protein": protein,
            "subtype": subtype,
            "accession": scanned["accession"],
            "collection_date": scanned["date"],
            "description": description or None,
            "fields": fields,
            "id_parts": remainder,
        }
        return identifier, metadata, warnings

    # Legacy ``>id|protein=HA|subtype=H3`` headers.
    parts = [p.strip() for p in header.strip().lstrip(">").split("|")]
    record_id = parts[0]
    legacy: dict[str, object] = {}
    for token in parts[1:]:
        if not token:
            continue
        if "=" not in token:
            warnings.append(f"header token without '=' ignored: {token!r}")
            continue
        key, _, value = token.partition("=")
        key = key.strip().lower()
        if key not in KNOWN_KEYS:
            warnings.append(f"unknown header key {key!r} kept as extra metadata")
        legacy[key] = value.strip()
    return record_id, legacy, warnings


def _to_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def build_record(header: str, sequence: str) -> FastaRecord:
    record_id, metadata, warnings = parse_header(header)
    sequence = "".join(sequence.split()).upper()

    record = FastaRecord(
        id=record_id,
        sequence=sequence,
        protein=(str(metadata.get("protein") or "").upper()) or None,
        subtype=(str(metadata.get("subtype") or "").upper()) or None,
        signal_peptide=_to_int(metadata.get("signal_peptide")),
        description=str(metadata.get("desc") or metadata.get("description") or "") or None,
        segment=_to_int(metadata.get("segment")),
        strain=str(metadata.get("strain") or "") or None,
        accession=str(metadata.get("accession") or "") or None,
        collection_date=str(metadata.get("collection_date") or "") or None,
        header=header.strip(),
        warnings=warnings,
    )
    for key, value in metadata.items():
        if key not in KNOWN_KEYS:
            record.extra[key] = value
    return record


def parse_fasta_text(text: str) -> list[FastaRecord]:
    """Parse FASTA text into records."""
    records: list[FastaRecord] = []
    header: str | None = None
    chunks: list[str] = []

    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append(build_record(header, "".join(chunks)))
            header = line
            chunks = []
        elif line.strip():
            if header is None:
                continue
            chunks.append(line.strip())

    if header is not None:
        records.append(build_record(header, "".join(chunks)))

    return records


def read_fasta_text(text: str) -> list[FastaRecord]:
    """Alias of :func:`parse_fasta_text` for pipeline callers."""
    return parse_fasta_text(text)


def read_fasta(path: str | Path) -> list[FastaRecord]:
    """Read a FASTA file into records."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_fasta_text(text)


def iter_fasta(path: str | Path) -> Iterator[FastaRecord]:
    """Stream FASTA records without loading the whole file."""
    header: str | None = None
    chunks: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield build_record(header, "".join(chunks))
                header = line
                chunks = []
            elif line.strip() and header is not None:
                chunks.append(line.strip())
    if header is not None:
        yield build_record(header, "".join(chunks))


def format_fasta(records: Iterable[FastaRecord], width: int = 60) -> str:
    """Render records as FASTA text, preserving original headers when known."""
    out: list[str] = []
    for record in records:
        if record.header:
            header = record.header
        else:
            header = f">{record.id}"
            if record.protein:
                header += f"|protein={record.protein}"
            if record.subtype:
                header += f"|subtype={record.subtype}"
            if record.signal_peptide is not None:
                header += f"|signal_peptide={record.signal_peptide}"
            if record.description:
                header += f"|desc={record.description}"
        out.append(header)
        seq = record.sequence
        for i in range(0, len(seq), width):
            out.append(seq[i : i + width])
    return "\n".join(out) + ("\n" if out else "")


def write_fasta(path: str | Path, records: Iterable[FastaRecord]) -> None:
    Path(path).write_text(format_fasta(records), encoding="utf-8")
