"""Resolve a background protein sequence for a neutral strain.

The lookup is two-stage: search ``nuccore`` for the strain and pull GenBank
records (which carry CDS translations), then fall back to searching the
``protein`` database directly. Every query variant produced by
:mod:`seq_alignment.parsing.strain` is tried in order, most specific first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import PROTEIN_PRODUCT_ALIASES
from ..log_config import get_logger
from ..parsing.strain import strain_variants
from ..parsing.subtype import normalize_subtype, subtype_for_protein
from .candidates import (
    Candidate,
    _length_plausible,
    best_candidate,
    explain_rejections,
    is_influenza_record,
    rank_candidates,
)
from .client import NcbiClient, NcbiError
from .genbank import GenBankRecord, parse_genbank

log = get_logger("ncbi.resolver")


@dataclass
class BackgroundResult:
    """Outcome of a background-sequence lookup."""

    sequence: str | None = None
    accession: str | None = None
    nucleotide_accession: str | None = None
    product: str | None = None
    partial: bool = False
    candidates: list[dict[str, object]] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def found(self) -> bool:
        return bool(self.sequence)


def _protein_terms(protein: str) -> list[str]:
    """Search terms for a protein, most specific first."""
    aliases = PROTEIN_PRODUCT_ALIASES.get(protein, (protein.lower(),))
    terms: list[str] = []
    for alias in aliases:
        if alias.isupper() or len(alias) <= 3:
            continue
        if alias not in terms:
            terms.append(alias)
    if not terms:
        terms.append(protein)
    return terms


class BackgroundResolver:
    """Look up the protein translation of a strain's CDS."""

    def __init__(self, client: NcbiClient, expected_lengths: dict[str, int] | None = None) -> None:
        self.client = client
        self.expected_lengths = expected_lengths or {}

    # ------------------------------------------------------------------
    def resolve(
        self,
        strain: str | None,
        protein: str,
        subtype: str | None = None,
        max_records: int = 8,
    ) -> BackgroundResult:
        result = BackgroundResult()
        protein = (protein or "").strip().upper()

        variants = strain_variants(strain)
        if not variants:
            result.error = "no neutral strain provided"
            log.warning(
                "no neutral strain provided",
                extra={"extra_fields": {"protein": protein, "subtype": subtype}},
            )
            return result

        log.info(
            "background lookup started",
            extra={
                "extra_fields": {
                    "strain": strain,
                    "protein": protein,
                    "subtype": subtype,
                    "variants": variants,
                    "terms": _protein_terms(protein),
                    "expected_length": self.expected_lengths.get(protein),
                }
            },
        )

        expected_length = self.expected_lengths.get(protein)
        collected: list[GenBankRecord] = []
        seen_accessions: set[str] = set()

        for variant in variants:
            for term in _protein_terms(protein):
                query = f'"{variant}" {term}'
                result.queries.append(query)
                try:
                    ids = self.client.esearch("nuccore", query, retmax=max_records)
                except NcbiError as exc:
                    result.warnings.append(f"esearch failed for {query!r}: {exc}")
                    log.warning(
                        "esearch failed",
                        extra={"extra_fields": {"db": "nuccore", "query": query, "error": str(exc)}},
                    )
                    continue

                log.info(
                    "esearch",
                    extra={
                        "extra_fields": {
                            "db": "nuccore",
                            "query": query,
                            "hits": len(ids),
                            "ids": ids[:max_records],
                        }
                    },
                )

                for accession in ids:
                    if accession in seen_accessions:
                        continue
                    seen_accessions.add(accession)
                    try:
                        text = self.client.efetch_genbank("nuccore", accession)
                    except NcbiError as exc:
                        result.warnings.append(f"efetch failed for {accession}: {exc}")
                        log.warning(
                            "efetch failed",
                            extra={"extra_fields": {"db": "nuccore", "accession": accession, "error": str(exc)}},
                        )
                        continue
                    for record in parse_genbank(text):
                        collected.append(record)
                        log.debug(
                            "record fetched",
                            extra={
                                "extra_fields": {
                                    "accession": record.accession_version,
                                    "organism": record.organism,
                                    "serotype": record.serotype,
                                    "segment": record.segment,
                                    "cds_count": len(record.cds_features),
                                }
                            },
                        )

                if collected:
                    log.info(
                        "variant matched",
                        extra={
                            "extra_fields": {
                                "variant": variant,
                                "query": query,
                                "records": len(collected),
                                "skipped_variants": variants[variants.index(variant) + 1 :],
                            }
                        },
                    )
                    break
            if collected:
                break

        if not collected:
            result.error = f"no NCBI nucleotide records found for strain {strain!r}"
            log.warning(
                "no nucleotide records",
                extra={
                    "extra_fields": {
                        "strain": strain,
                        "protein": protein,
                        "queries": result.queries,
                        "hint": "the strain name may not be an influenza isolate (e.g. a lab or cell-line name)",
                    }
                },
            )
            return result

        ranked = rank_candidates(collected, protein, expected_length)
        result.candidates = [c.to_dict() for c in ranked[:10]]
        log.info(
            "candidates ranked",
            extra={
                "extra_fields": {
                    "strain": strain,
                    "protein": protein,
                    "collected": len(collected),
                    "accepted": len(ranked),
                    "rejected": explain_rejections(collected, protein, expected_length),
                    "top": [
                        {
                            "accession": c.accession,
                            "score": c.score,
                            "length": c.cds.length,
                            "reasons": c.reasons,
                        }
                        for c in ranked[:5]
                    ],
                }
            },
        )

        chosen: Candidate | None = best_candidate(collected, protein, expected_length)
        if chosen is None:
            # Retry against the protein database, which sometimes has records
            # the nucleotide search misses.
            log.info(
                "no nucleotide candidate accepted, retrying protein db",
                extra={"extra_fields": {"strain": strain, "protein": protein}},
            )
            chosen = self._resolve_from_protein_db(variants, protein, result, expected_length)
            if chosen is None:
                result.error = f"no CDS matching protein {protein} for strain {strain!r}"
                log.warning(
                    "no candidate accepted",
                    extra={
                        "extra_fields": {
                            "strain": strain,
                            "protein": protein,
                            "collected": len(collected),
                            "best_score": ranked[0].score if ranked else None,
                            "reasons": ranked[0].reasons if ranked else None,
                            "rejected": explain_rejections(collected, protein, expected_length),
                            "hint": "the strain name may not be an influenza isolate (e.g. a lab or cell-line name)",
                        }
                    },
                )
                return result

        result.sequence = chosen.sequence
        result.accession = chosen.accession
        result.nucleotide_accession = chosen.record.accession_version
        result.product = chosen.cds.product
        result.partial = chosen.cds.is_partial

        log.info(
            "background resolved",
            extra={
                "extra_fields": {
                    "strain": strain,
                    "protein": protein,
                    "accession": chosen.accession,
                    "nucleotide_accession": chosen.record.accession_version,
                    "product": chosen.cds.product,
                    "length": len(chosen.sequence),
                    "score": chosen.score,
                    "reasons": chosen.reasons,
                    "partial": chosen.cds.is_partial,
                }
            },
        )

        if chosen.cds.is_partial:
            result.warnings.append(
                f"background CDS {chosen.accession} is partial ({chosen.cds.location}); "
                "positions outside the translation cannot be mapped"
            )

        serotype = normalize_subtype(chosen.record.serotype)
        if serotype and subtype:
            wanted = subtype_for_protein(subtype, protein)
            got = subtype_for_protein(serotype, protein)
            if wanted and got and wanted != got:
                # Known limitation: a mismatch is reported but not rejected, so a
                # loose strain variant (e.g. the bare location "Hong Kong") can
                # still win with a record of the wrong influenza type. The
                # alignment identity is reported downstream as a warning.
                result.warnings.append(
                    f"serotype_mismatch: background record {chosen.accession} has serotype "
                    f"{serotype}, which does not match requested {subtype}; the background "
                    "sequence may come from the wrong virus"
                )
                log.warning(
                    "serotype mismatch",
                    extra={
                        "extra_fields": {
                            "accession": chosen.accession,
                            "wanted": wanted,
                            "got": got,
                            "requested_subtype": subtype,
                        }
                    },
                )

        return result

    # ------------------------------------------------------------------
    def _resolve_from_protein_db(
        self,
        variants: list[str],
        protein: str,
        result: BackgroundResult,
        expected_length: int | None = None,
    ) -> Candidate | None:
        for variant in variants:
            for term in _protein_terms(protein):
                query = f'"{variant}" {term}'
                try:
                    ids = self.client.esearch("protein", query, retmax=5)
                except NcbiError as exc:
                    result.warnings.append(f"protein esearch failed for {query!r}: {exc}")
                    log.warning(
                        "esearch failed",
                        extra={"extra_fields": {"db": "protein", "query": query, "error": str(exc)}},
                    )
                    continue

                log.info(
                    "esearch",
                    extra={
                        "extra_fields": {"db": "protein", "query": query, "hits": len(ids), "ids": ids[:5]}
                    },
                )
                if not ids:
                    continue

                for accession in ids:
                    try:
                        text = self.client.efetch_genbank("protein", accession)
                    except NcbiError as exc:
                        result.warnings.append(f"protein efetch failed for {accession}: {exc}")
                        log.warning(
                            "efetch failed",
                            extra={"extra_fields": {"db": "protein", "accession": accession, "error": str(exc)}},
                        )
                        continue
                    for record in parse_genbank(text):
                        if not is_influenza_record(record):
                            log.debug(
                                "protein record rejected: not influenza",
                                extra={
                                    "extra_fields": {
                                        "accession": record.accession_version,
                                        "organism": record.organism,
                                        "definition": record.definition,
                                    }
                                },
                            )
                            continue
                        for cds in record.cds_features:
                            if cds.translation and _length_plausible(cds.length, expected_length):
                                log.info(
                                    "background resolved from protein db",
                                    extra={
                                        "extra_fields": {
                                            "accession": cds.protein_id or record.accession_version,
                                            "length": cds.length,
                                            "expected_length": expected_length,
                                        }
                                    },
                                )
                                return Candidate(record=record, cds=cds, score=100, reasons=["protein db hit"])
        return None
