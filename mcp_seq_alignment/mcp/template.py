"""Alignment template models for the sequence-alignment MCP server.

Standalone — no imports from app.*. Uses standard library only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field
from typing import Any

ALLOWED_ALIGNMENT_OUTPUT_FIELDS: tuple[str, ...] = (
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
)


@dataclass
class AlignmentFieldMapping:
    """Maps alignment inputs to extraction field names (matched case-insensitively)."""

    mutation: str
    protein: str
    subtype: str | None = None
    neutral_strain: str | None = None
    numbering_hint: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentFieldMapping":
        if not isinstance(data, dict):
            raise ValueError("mapping must be an object")
        mutation = data.get("mutation")
        protein = data.get("protein")
        if not isinstance(mutation, str) or not mutation.strip():
            raise ValueError("mapping.mutation is required")
        if not isinstance(protein, str) or not protein.strip():
            raise ValueError("mapping.protein is required")
        optional: dict[str, str | None] = {}
        for key in ("subtype", "neutral_strain", "numbering_hint"):
            value = data.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"mapping.{key} must be a string or null")
            optional[key] = value.strip() or None if isinstance(value, str) else None
        return cls(mutation=mutation.strip(), protein=protein.strip(), **optional)


# Amino acid IUPAC one-letter codes (20 standard + ambiguous/gap/stop).
_AA_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBJOUXZacdefghiklmnpqrstvwybjouxz*\-?\s]+$")

# Limits applied before any alignment work begins.  Overridable at startup via
# configure_fasta_limits() so the server can read these from MapperConfig.
FASTA_MAX_BYTES: int = 512_000       # ~500 KB
FASTA_MAX_SEQUENCES: int = 500


def configure_fasta_limits(*, max_bytes: int, max_sequences: int) -> None:
    """Update the module-level FASTA size/count limits from server config."""
    global FASTA_MAX_BYTES, FASTA_MAX_SEQUENCES
    FASTA_MAX_BYTES = max_bytes
    FASTA_MAX_SEQUENCES = max_sequences


def _validate_fasta(text: str, field_name: str) -> str:
    """Validate inline FASTA text and return it stripped.

    Enforces:
    - Starts with '>' (inline text only — filesystem paths are rejected).
    - Syntactically valid FASTA (each header followed by at least one sequence line).
    - Sequence characters in the amino-acid IUPAC alphabet.
    - Total byte size <= FASTA_MAX_BYTES.
    - Sequence count <= FASTA_MAX_SEQUENCES.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{field_name} is required")
    text = text.strip()

    if len(text.encode()) > FASTA_MAX_BYTES:
        raise ValueError(
            f"{field_name} exceeds the {FASTA_MAX_BYTES // 1024} KB size limit"
        )

    if not text.startswith(">"):
        raise ValueError(
            f"{field_name} must be inline FASTA text starting with '>'"
        )

    # Parse records: each block starts with a '>' header line.
    seq_count = 0
    has_seq = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            if seq_count > 0 and not has_seq:
                raise ValueError(
                    f"{field_name}: FASTA record #{seq_count} has no sequence lines"
                )
            seq_count += 1
            if seq_count > FASTA_MAX_SEQUENCES:
                raise ValueError(
                    f"{field_name} exceeds the maximum of {FASTA_MAX_SEQUENCES} sequences"
                )
            current_seq_lines = []
            has_seq = False
        elif stripped:
            if seq_count == 0:
                raise ValueError(
                    f"{field_name}: sequence data found before first '>' header"
                )
            if not _AA_PATTERN.match(stripped):
                bad = next(
                    (c for c in stripped if not re.match(r"[ACDEFGHIKLMNPQRSTVWYBJOUXZacdefghiklmnpqrstvwybjouxz*\-?]", c)),
                    None,
                )
                raise ValueError(
                    f"{field_name}: invalid amino acid character {bad!r} in record #{seq_count}"
                )
            has_seq = True

    if seq_count == 0:
        raise ValueError(f"{field_name}: no FASTA records found")
    if not has_seq:
        raise ValueError(f"{field_name}: FASTA record #{seq_count} has no sequence lines")

    return text


def _load_reference(value: Any, field_name: str) -> str:
    """Accept and validate inline FASTA text only.

    Filesystem path fallback has been removed: callers must supply inline FASTA
    text beginning with '>'. Paths are rejected to prevent server-side file
    disclosure when the server is exposed over HTTP.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")
    return _validate_fasta(value.strip(), field_name)


@dataclass
class AlignmentReferences:
    """Reference sequences the extracted mutations are aligned against.

    Each field holds validated inline FASTA text. Filesystem paths are not
    accepted — callers must supply the FASTA content directly.
    """

    global_fasta: str
    subtype_fasta: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentReferences":
        if not isinstance(data, dict):
            raise ValueError("references must be an object")
        global_fasta = _load_reference(data.get("global_fasta"), "references.global_fasta")
        subtype_fasta = None
        if data.get("subtype_fasta") is not None:
            subtype_fasta = _load_reference(data["subtype_fasta"], "references.subtype_fasta")
        return cls(global_fasta=global_fasta, subtype_fasta=subtype_fasta)


@dataclass
class AlignmentTemplate:
    """Template controlling the sequence-alignment stage."""

    mapping: AlignmentFieldMapping
    references: AlignmentReferences
    output_fields: list[str] = dataclass_field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentTemplate":
        if not isinstance(data, dict):
            raise ValueError("alignment template must be an object")
        mapping = AlignmentFieldMapping.from_dict(data.get("mapping"))
        references = AlignmentReferences.from_dict(data.get("references"))
        output_fields = data.get("output_fields", [])
        if not isinstance(output_fields, list) or not all(
            isinstance(f, str) for f in output_fields
        ):
            raise ValueError("output_fields must be a list of strings")
        if len(set(output_fields)) != len(output_fields):
            raise ValueError("output_fields must not contain duplicates")
        unknown = [f for f in output_fields if f not in ALLOWED_ALIGNMENT_OUTPUT_FIELDS]
        if unknown:
            raise ValueError(f"unknown output fields: {', '.join(unknown)}")
        return cls(mapping=mapping, references=references, output_fields=list(output_fields))

    def validate(self, field_names: list[str]) -> list[str]:
        """Cross-check mapped fields against the run's extraction fields."""
        problems: list[str] = []
        known = {name.strip().lower() for name in field_names}
        for role in ("mutation", "protein", "subtype", "neutral_strain", "numbering_hint"):
            value = getattr(self.mapping, role)
            if value and value.strip().lower() not in known:
                problems.append(f"mapping.{role} {value!r} is not an extraction field")
        return problems
