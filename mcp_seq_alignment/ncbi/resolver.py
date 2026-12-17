"""Resolve a background protein sequence for a neutral strain.

The lookup is two-stage: search ``nuccore`` for the strain and pull GenBank
records (which carry CDS translations), then fall back to searching the
``protein`` database directly. Every query variant produced by
:mod:`seq_alignment.parsing.strain` is tried in order, most specific first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..log_config import get_logger
from ..parsing.strain import strain_variants, variant_kind
from ..parsing.subtype import normalize_subtype, subtype_for_protein
from .candidates import (
    Candidate,
    _length_plausible,
    best_candidate,
    explain_rejections,
    is_viral_record,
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
    """Search terms for a protein.

    Only the protein code is known without a per-pathogen synonym table.
    """
    return [protein]


def _query_forms(variant: str, terms: list[str | None]) -> list[tuple[str | None, str]]:
    """Query spellings for one strain variant, most precise first.

    A quoted term is an NCBI phrase search, which only matches a *complete*
    indexed value. Depositors routinely append the serotype to ``/strain``
    (``A/chicken/Pakistan/UDL-01/2008(H9N2)``), and :func:`clean_strain` strips
    that suffix, so the cleaned name is merely a prefix of the stored value and
    the phrase search returns nothing. The unquoted form tokenises on ``/``,
    ``-`` and parentheses and still matches.

    Every quoted form is tried before any unquoted one: quoting cannot match an
    unrelated isolate, so it stays the first choice and the looser spelling is
    only a fallback.
    """
    quoted = [(term, f'"{variant}" {term}' if term else f'"{variant}"') for term in terms]
    unquoted = [(term, f"{variant} {term}" if term else variant) for term in terms]
    return quoted + unquoted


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

        # The strain exactly as extracted from the paper is tried first, in full
        # (nucleotide, then protein database). Looser variants are only fallbacks
        # for when that strain yields no accepted CDS at all.
        chosen: Candidate | None = None
        used_variant: str | None = None
        any_collected = False
        last_collected: list[GenBankRecord] = []
        last_ranked: list[Candidate] = []
        for variant in variants:
            collected, ranked, chosen = self._try_variant(
                variant, protein, result, expected_length, max_records
            )
            if collected:
                any_collected = True
                last_collected, last_ranked = collected, ranked
            if chosen is not None:
                used_variant = variant
                break
            log.info(
                "variant produced no accepted candidate",
                extra={"extra_fields": {"variant": variant, "strain": strain, "protein": protein}},
            )

        if chosen is None:
            if not any_collected:
                result.error = f"no NCBI nucleotide records found for strain {strain!r}"
                log.warning(
                    "no nucleotide records",
                    extra={
                        "extra_fields": {
                            "strain": strain,
                            "protein": protein,
                            "queries": result.queries,
                            "hint": "the strain name may not match an NCBI isolate (e.g. a lab or cell-line name)",
                        }
                    },
                )
            else:
                result.error = f"no CDS matching protein {protein} for strain {strain!r}"
                log.warning(
                    "no candidate accepted",
                    extra={
                        "extra_fields": {
                            "strain": strain,
                            "protein": protein,
                            "collected": len(last_collected),
                            "best_score": last_ranked[0].score if last_ranked else None,
                            "reasons": last_ranked[0].reasons if last_ranked else None,
                            "rejected": explain_rejections(last_collected, protein, expected_length),
                        }
                    },
                )
            return result

        kind = variant_kind(strain, used_variant or "")
        if kind == "year":
            # The same isolate under the other year spelling. Recorded in the
            # log only: it carries no risk, the chosen accession is in the
            # output either way, and a group's warnings are broadcast to every
            # record in it - so emitting one per strain would bury the warnings
            # that do signal a problem.
            log.info(
                "resolved via year-normalised variant",
                extra={"extra_fields": {"strain": strain, "variant": used_variant, "protein": protein}},
            )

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
                f"article sequence {chosen.accession} is a partial CDS; "
                "positions outside the translation cannot be mapped"
            )

        serotype = normalize_subtype(chosen.record.serotype)
        if serotype and subtype:
            wanted = subtype_for_protein(subtype, protein)
            got = subtype_for_protein(serotype, protein)
            if wanted and got and wanted != got:
                # Known limitation: a mismatch is reported but not rejected, so
                # a record of the wrong influenza type can still win. The
                # alignment identity is reported downstream as a warning.
                result.warnings.append(
                    f"serotype_mismatch: article sequence {chosen.accession} has serotype "
                    f"{serotype}, not the requested {subtype}; it may be the wrong virus"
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
    def _try_variant(
        self,
        variant: str,
        protein: str,
        result: BackgroundResult,
        expected_length: int | None,
        max_records: int,
    ) -> tuple[list[GenBankRecord], list[Candidate], Candidate | None]:
        """Search one strain variant: nucleotide first, then the protein database.

        Each search is first narrowed by the protein term and then run on the
        strain alone, since a protein term can make an otherwise exact strain
        match return nothing. Each of those is tried quoted before unquoted; see
        :func:`_query_forms`.
        """
        terms: list[str | None] = [*_protein_terms(protein), None]
        collected: list[GenBankRecord] = []
        seen_accessions: set[str] = set()

        for term, query in _query_forms(variant, terms):
            result.queries.append(query)
            try:
                # A strain-only query returns every segment (and duplicates), so
                # it needs a wider window or the requested protein can fall off.
                ids = self.client.esearch("nuccore", query, retmax=max_records if term else max(max_records, 24))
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
                    "extra_fields": {"db": "nuccore", "query": query, "hits": len(ids), "ids": ids}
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

            if not collected:
                continue

            ranked = rank_candidates(collected, protein, expected_length)
            chosen = best_candidate(collected, protein, expected_length)
            log.info(
                "candidates ranked",
                extra={
                    "extra_fields": {
                        "variant": variant,
                        "query": query,
                        "protein": protein,
                        "collected": len(collected),
                        "accepted": len(ranked),
                        "rejected": explain_rejections(collected, protein, expected_length),
                        "top": [
                            {"accession": c.accession, "score": c.score, "length": c.cds.length, "reasons": c.reasons}
                            for c in ranked[:5]
                        ],
                    }
                },
            )
            if chosen is not None:
                result.candidates = [c.to_dict() for c in ranked[:10]]
                return collected, ranked, chosen
            # Records were found but none qualified; widen with the next query.

        ranked = rank_candidates(collected, protein, expected_length) if collected else []
        if ranked:
            result.candidates = [c.to_dict() for c in ranked[:10]]
        log.info(
            "no nucleotide candidate accepted, retrying protein db",
            extra={"extra_fields": {"variant": variant, "protein": protein}},
        )
        chosen = self._resolve_from_protein_db([variant], protein, result, expected_length)
        return collected, ranked, chosen

    # ------------------------------------------------------------------
    def _resolve_from_protein_db(
        self,
        variants: list[str],
        protein: str,
        result: BackgroundResult,
        expected_length: int | None = None,
    ) -> Candidate | None:
        for variant in variants:
            for _term, query in _query_forms(variant, [*_protein_terms(protein), None]):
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
                        if not is_viral_record(record):
                            log.debug(
                                "protein record rejected: not viral",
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
