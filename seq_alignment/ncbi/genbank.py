"""GenBank flat-file parsing for CDS features.

Only the subset needed to extract protein translations is implemented: the
LOCUS/VERSION/DEFINITION headers, the ``source`` qualifiers (strain, serotype,
segment) and every ``CDS`` feature with its ``/translation``, ``/protein_id``,
``/product`` and partial-location markers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_LOCUS = re.compile(r"^LOCUS\s+(\S+)\s+(\d+)\s+bp")
_VERSION = re.compile(r"^VERSION\s+(\S+)")
_DEFINITION = re.compile(r"^DEFINITION\s+(.*)$")
_ACCESSION = re.compile(r"^ACCESSION\s+(\S+)")
_FEATURE_START = re.compile(r"^ {5}(\S+)\s+(.+)$")
_QUALIFIER = re.compile(r"^/(\w+)(?:=(.*))?$")
_TRANSLATION_START = re.compile(r'^/translation="(.*)$')
_LOCATION_PARTIAL = re.compile(r"[<>]")

SOURCE_KEYS = ("strain", "serotype", "segment", "collection_date", "host", "organism", "isolate")


@dataclass
class CdsFeature:
    """One CDS feature with the qualifiers the mapper needs."""

    location: str
    protein_id: str | None = None
    product: str | None = None
    gene: str | None = None
    translation: str | None = None
    codon_start: int = 1
    partial_start: bool = False
    partial_end: bool = False
    qualifiers: dict[str, str] = field(default_factory=dict)

    @property
    def is_partial(self) -> bool:
        return self.partial_start or self.partial_end

    @property
    def length(self) -> int:
        return len(self.translation or "")

    def to_dict(self) -> dict[str, object]:
        return {
            "location": self.location,
            "protein_id": self.protein_id,
            "product": self.product,
            "gene": self.gene,
            "length": self.length,
            "partial": self.is_partial,
            "codon_start": self.codon_start,
        }


@dataclass
class GenBankRecord:
    """A parsed GenBank flat file."""

    locus: str | None = None
    accession: str | None = None
    version: str | None = None
    definition: str = ""
    organism: str | None = None
    strain: str | None = None
    serotype: str | None = None
    segment: str | None = None
    collection_date: str | None = None
    host: str | None = None
    cds_features: list[CdsFeature] = field(default_factory=list)

    @property
    def accession_version(self) -> str:
        return self.version or self.accession or self.locus or ""

    def to_dict(self) -> dict[str, object]:
        return {
            "locus": self.locus,
            "accession": self.accession,
            "version": self.version,
            "definition": self.definition,
            "organism": self.organism,
            "strain": self.strain,
            "serotype": self.serotype,
            "segment": self.segment,
            "collection_date": self.collection_date,
            "host": self.host,
            "cds": [c.to_dict() for c in self.cds_features],
        }


def _unquote(value: str) -> str:
    value = value.strip()
    if value.startswith('"'):
        value = value[1:]
    if value.endswith('"'):
        value = value[:-1]
    return value.strip()


def _split_location(location: str) -> tuple[bool, bool]:
    """Return ``(partial_start, partial_end)`` for a CDS location string."""
    text = location.strip()
    if "join(" in text or "complement(" in text:
        return bool(_LOCATION_PARTIAL.search(text)), bool(_LOCATION_PARTIAL.search(text))
    parts = text.split("..")
    start_partial = bool(_LOCATION_PARTIAL.search(parts[0])) if parts else False
    end_partial = bool(_LOCATION_PARTIAL.search(parts[-1])) if parts else False
    return start_partial, end_partial


def parse_genbank(text: str) -> list[GenBankRecord]:
    """Parse one or more concatenated GenBank flat-file records."""
    records: list[GenBankRecord] = []
    current: GenBankRecord | None = None
    in_features = False
    definition_chunks: list[str] = []

    # Generic feature state: the parser tracks whichever feature is open so
    # that ``source`` qualifiers are captured as well as ``CDS`` ones.
    feature_key: str | None = None
    feature_location = ""
    feature_qualifiers: dict[str, str] = {}
    feature_translation: list[str] = []
    in_translation = False
    last_qualifier: str | None = None

    def flush_feature() -> None:
        nonlocal feature_key, feature_location, feature_qualifiers
        nonlocal feature_translation, in_translation, last_qualifier
        if current is None:
            feature_key = None
            return

        if feature_key == "source":
            for key in SOURCE_KEYS:
                value = feature_qualifiers.get(key)
                if value and getattr(current, key, None) is None:
                    setattr(current, key, value)
        elif feature_key == "CDS":
            partial_start, partial_end = _split_location(feature_location)
            try:
                codon_start = int(feature_qualifiers.get("codon_start", "1"))
            except ValueError:
                codon_start = 1
            translation = "".join(feature_translation).replace(" ", "").rstrip('"') or None
            current.cds_features.append(
                CdsFeature(
                    location=feature_location,
                    protein_id=feature_qualifiers.get("protein_id"),
                    product=feature_qualifiers.get("product"),
                    gene=feature_qualifiers.get("gene"),
                    translation=translation,
                    codon_start=codon_start,
                    partial_start=partial_start,
                    partial_end=partial_end,
                    qualifiers=dict(feature_qualifiers),
                )
            )

        feature_key = None
        feature_location = ""
        feature_qualifiers = {}
        feature_translation = []
        in_translation = False
        last_qualifier = None

    def flush_record() -> None:
        nonlocal current, definition_chunks
        flush_feature()
        if current is not None:
            if definition_chunks:
                current.definition = " ".join(definition_chunks).strip()
            records.append(current)
        current = None
        definition_chunks = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")

        if line.startswith("//"):
            flush_record()
            in_features = False
            continue

        if line.startswith("LOCUS"):
            flush_record()
            current = GenBankRecord()
            in_features = False
            match = _LOCUS.match(line)
            if match:
                current.locus = match.group(1)
            continue

        if current is None:
            continue

        if in_translation:
            stripped = line.strip()
            if stripped.endswith('"'):
                feature_translation.append(stripped[:-1])
                in_translation = False
            else:
                feature_translation.append(stripped)
            continue

        if line.startswith("FEATURES"):
            in_features = True
            continue

        if not in_features:
            if line.startswith("VERSION"):
                match = _VERSION.match(line)
                if match:
                    current.version = match.group(1)
            elif line.startswith("ACCESSION"):
                match = _ACCESSION.match(line)
                if match:
                    current.accession = match.group(1)
            elif line.startswith("DEFINITION"):
                match = _DEFINITION.match(line)
                if match:
                    definition_chunks = [match.group(1).strip()]
            elif definition_chunks and line.startswith(" " * 12):
                definition_chunks.append(line.strip())
            continue

        # Inside FEATURES.
        feature_match = _FEATURE_START.match(line)
        if feature_match:
            flush_feature()
            feature_key = feature_match.group(1)
            feature_location = feature_match.group(2).strip()
            continue

        if feature_key is None:
            continue

        stripped = line.strip()
        if stripped.startswith("/translation="):
            match = _TRANSLATION_START.match(stripped)
            if match:
                value = match.group(1)
                if value.endswith('"'):
                    feature_translation = [value[:-1].replace(" ", "")]
                else:
                    feature_translation = [value]
                    in_translation = True
            last_qualifier = "translation"
            continue

        qualifier_match = _QUALIFIER.match(stripped)
        if qualifier_match:
            key = qualifier_match.group(1)
            value = _unquote(qualifier_match.group(2) or "")
            feature_qualifiers[key] = value
            last_qualifier = key
            continue

        # Continuation of a multi-line qualifier value.
        if stripped and last_qualifier and last_qualifier != "translation":
            feature_qualifiers[last_qualifier] = f"{feature_qualifiers.get(last_qualifier, '')} {stripped}".strip()

    flush_record()
    return records


def parse_genbank_file(path: str | Path) -> list[GenBankRecord]:
    return parse_genbank(Path(path).read_text(encoding="utf-8", errors="replace"))
