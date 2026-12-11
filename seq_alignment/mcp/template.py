"""Alignment template models for the seq_alignment MCP server.

Standalone — no imports from app.*. Uses standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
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

    def to_dict(self) -> dict:
        return {
            "mutation": self.mutation,
            "protein": self.protein,
            "subtype": self.subtype,
            "neutral_strain": self.neutral_strain,
            "numbering_hint": self.numbering_hint,
        }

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


def _load_reference(value: Any, field_name: str) -> str:
    """FASTA text, or a path to a FASTA file, loaded as text.

    A value that names an existing file is read from disk; anything else is
    treated as inline FASTA text. This keeps small references inline while
    letting callers point at large curated panels by path.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")
    text = value.strip()
    if text.startswith(">"):
        return text
    path = Path(text)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    raise ValueError(
        f"{field_name} is neither FASTA text (must start with '>') nor an existing file: {text[:200]}"
    )


@dataclass
class AlignmentReferences:
    """Reference sequences the extracted mutations are aligned against.

    Each field holds FASTA text, or a path to a FASTA file on the same
    filesystem as the MCP server (paths are resolved when the template is
    loaded, so the mapper always works from text).
    """

    global_fasta: str
    subtype_fasta: str | None = None

    def to_dict(self) -> dict:
        return {"global_fasta": self.global_fasta, "subtype_fasta": self.subtype_fasta}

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

    def to_dict(self) -> dict:
        return {
            "mapping": self.mapping.to_dict(),
            "references": self.references.to_dict(),
            "output_fields": list(self.output_fields),
        }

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

    def output_columns(self) -> list[str]:
        return ["status", *self.output_fields]
