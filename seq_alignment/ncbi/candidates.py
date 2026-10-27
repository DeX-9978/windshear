"""Ranking of NCBI CDS candidates for a requested protein.

A single segment record can carry several CDS features (M1/M2 on segment 7,
NS1/NS2 on segment 8), and a strain can have many records. Candidates are
ranked deterministically so the chosen accession is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import PROTEIN_PRODUCT_ALIASES, PROTEIN_SEGMENTS
from .genbank import CdsFeature, GenBankRecord


@dataclass
class Candidate:
    """A CDS feature considered as the background sequence for a protein."""

    record: GenBankRecord
    cds: CdsFeature
    score: int = 0
    reasons: list[str] = field(default_factory=list)

    @property
    def accession(self) -> str:
        return self.cds.protein_id or self.record.accession_version

    @property
    def sequence(self) -> str:
        return (self.cds.translation or "").upper()

    def to_dict(self) -> dict[str, object]:
        return {
            "accession": self.accession,
            "nucleotide_accession": self.record.accession_version,
            "product": self.cds.product,
            "gene": self.cds.gene,
            "length": self.cds.length,
            "partial": self.cds.is_partial,
            "score": self.score,
            "reasons": list(self.reasons),
        }


def _product_matches(product: str | None, protein: str) -> bool:
    if not product:
        return False
    text = product.lower()
    aliases = PROTEIN_PRODUCT_ALIASES.get(protein, (protein.lower(),))
    for alias in aliases:
        if alias in text:
            # Guard against "polymerase pb1" matching a PB2 request.
            if alias in {"pa", "pb1", "pb2", "np", "na", "ha", "m1", "m2", "ns1", "ns2"}:
                if not _word_boundary_match(text, alias):
                    continue
            return True
    return False


def _word_boundary_match(text: str, token: str) -> bool:
    import re

    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text) is not None


def _gene_matches(gene: str | None, protein: str) -> bool:
    if not gene:
        return False
    return gene.strip().upper() == protein.upper()


_INFLUENZA_TOKENS = ("influenza",)


def is_influenza_record(record: GenBankRecord) -> bool:
    """True when the record looks like an influenza virus sequence.

    A strain-name search can return host proteins that merely mention the
    strain (``Heterogeneous nuclear ribonucleoprotein`` for ``SC35``), so the
    organism/definition must be checked before a CDS is considered at all.
    """
    haystack = " ".join(
        part for part in (record.organism, record.definition, record.locus) if part
    ).lower()
    return any(token in haystack for token in _INFLUENZA_TOKENS)


def _length_plausible(length: int, expected_length: int | None) -> bool:
    """Reject translations that cannot be the requested protein.

    Influenza proteins are highly conserved in length, so a candidate more than
    40% off the reference length is a different protein that happens to share a
    product name.
    """
    if not expected_length:
        return True
    return abs(length - expected_length) / max(expected_length, 1) <= 0.40


def rank_candidates(
    records: list[GenBankRecord],
    protein: str,
    expected_length: int | None = None,
) -> list[Candidate]:
    """Rank every CDS in ``records`` as a background sequence for ``protein``.

    Scoring, highest first:

    * +100 gene matches the protein exactly
    * +80 product matches the protein
    * +40 segment matches the protein's canonical segment
    * +20 CDS is not partial
    * +10 translation length within 20% of ``expected_length``
    * +5  translation length is a plausible influenza protein size

    Records that are not influenza sequences, and translations more than 40%
    off ``expected_length``, are dropped before scoring.
    """
    protein = (protein or "").strip().upper()
    expected_segment = PROTEIN_SEGMENTS.get(protein)

    candidates: list[Candidate] = []
    for record in records:
        if not is_influenza_record(record):
            continue
        record_segment: int | None = None
        if record.segment:
            try:
                record_segment = int(str(record.segment).strip())
            except ValueError:
                record_segment = None

        for cds in record.cds_features:
            if not cds.translation:
                continue
            if not _length_plausible(cds.length, expected_length):
                continue

            candidate = Candidate(record=record, cds=cds)

            if _gene_matches(cds.gene, protein):
                candidate.score += 100
                candidate.reasons.append("gene match")
            if _product_matches(cds.product, protein):
                candidate.score += 80
                candidate.reasons.append("product match")
            if expected_segment is not None and record_segment == expected_segment:
                candidate.score += 40
                candidate.reasons.append(f"segment {expected_segment} match")
            if not cds.is_partial:
                candidate.score += 20
                candidate.reasons.append("complete CDS")
            if expected_length:
                delta = abs(cds.length - expected_length) / max(expected_length, 1)
                if delta <= 0.20:
                    candidate.score += 10
                    candidate.reasons.append("length close to reference")
            if 50 <= cds.length <= 2500:
                candidate.score += 5
                candidate.reasons.append("plausible protein length")

            candidates.append(candidate)

    def sort_key(candidate: Candidate) -> tuple[int, int, int, str]:
        # Highest score, then complete CDS, then longest, then accession.
        return (
            -candidate.score,
            1 if candidate.cds.is_partial else 0,
            -candidate.cds.length,
            candidate.accession,
        )

    return sorted(candidates, key=sort_key)


def explain_rejections(
    records: list[GenBankRecord],
    protein: str,
    expected_length: int | None = None,
) -> dict[str, int]:
    """Count why each record produced no candidate.

    ``rank_candidates`` silently drops records, which makes a failed lookup
    look like NCBI returned nothing useful. Reporting the drop reasons turns
    "no candidate accepted" into an actionable message.
    """
    reasons: dict[str, int] = {}
    for record in records:
        if not is_influenza_record(record):
            key = "not an influenza record"
        elif not record.cds_features:
            key = "no CDS features"
        elif not any(cds.translation for cds in record.cds_features):
            key = "CDS has no translation"
        elif not any(_length_plausible(cds.length, expected_length) for cds in record.cds_features if cds.translation):
            key = f"translation length implausible for {protein}"
        else:
            key = "scored below threshold"
        reasons[key] = reasons.get(key, 0) + 1
    return reasons


def best_candidate(
    records: list[GenBankRecord],
    protein: str,
    expected_length: int | None = None,
    min_score: int = 80,
) -> Candidate | None:
    """Return the best candidate, or ``None`` when nothing scores high enough."""
    ranked = rank_candidates(records, protein, expected_length)
    if not ranked:
        return None
    top = ranked[0]
    if top.score < min_score:
        return None
    return top
