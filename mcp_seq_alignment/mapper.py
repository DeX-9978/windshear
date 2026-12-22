"""Two-phase orchestration of the mapping run.

Phase 1 resolves, per ``(paper_id, protein, subtype)`` group, the background
sequence and its alignment to the global reference. Phase 2 infers the paper's
numbering jointly for the group and then maps every record.

The subtype is part of the group key because one paper can report mutations in
several subtypes whose numbering conventions differ (N1 vs N2 neuraminidase,
H1 vs H3 haemagglutinin). Pooling them makes every hypothesis fit only part of
the group and the inference picks an arbitrary offset.

The two mappings are kept strictly separate:

* numbering inference maps *paper position -> background position* (an integer
  offset, decided by residue identity)
* the alignment maps *background position -> global position*

Conflating them is the classic bug in this kind of tool, so they are computed
by different modules and only combined at the very end.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .alignment import Aligner, AlignerError, AlignmentMap
from .config import MapperConfig
from .log_config import get_logger, now_iso
from .models import (
    Confidence,
    ExtractedRecord,
    MappingResult,
    NumberingResult,
    PanelNumbering,
    RunSummary,
    Status,
)
from .ncbi import BackgroundResolver
from .numbering import (
    NumberingHypothesis,
    Observation,
    generate_hypotheses,
    infer_numbering,
    infer_panel_offset,
)
from .parsing.mutation import parse_mutation, to_three_letter
from .parsing.subtype import normalize_subtype
from .references import ReferenceDB, ReferenceMatch

log = get_logger("mapper")

ProgressCallback = Callable[[dict[str, Any]], None]

# An article-derived offset is only preferred over the panel's own vote when it
# reproduces at least this share of the scorable mutations for the strain it was
# derived from. Below it, the offset is more likely an artefact of a
# mis-resolved background than the paper's actual numbering convention.
_PANEL_CARRYOVER_MIN_SHARE = 0.5


@dataclass
class GroupContext:
    """Everything resolved for one ``(paper_id, protein, subtype)`` group."""

    paper_id: str
    protein: str
    subtype: str
    reference: ReferenceMatch | None = None
    background_sequence: str | None = None
    background_accession: str | None = None
    alignment_map: AlignmentMap | None = None
    numbering: NumberingResult | None = None
    # Offset the subtype panel is searched with, one per background strain
    # (``""`` for records with no strain). Resolved per strain rather than per
    # mutation so the fallback cannot pick a coincidental offset for one
    # mutation, and per strain rather than per group because an offset
    # established for one strain is not evidence about another.
    panels: dict[str, PanelNumbering] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    failure_status: str | None = None
    failure_reason: str | None = None
    # Per-strain data: a paper group can report mutations against several strains.
    backgrounds: dict[str, str] = field(default_factory=dict)
    alignments: dict[str, AlignmentMap] = field(default_factory=dict)
    accessions: dict[str, str] = field(default_factory=dict)

    def panel_for(self, strain: str | None) -> PanelNumbering | None:
        """The panel offset resolved for one record's background strain."""
        return self.panels.get((strain or "").strip())

    def add_warnings(self, warnings: list[str]) -> None:
        """Merge warnings, keeping first-seen order and dropping duplicates.

        A group resolves several strains and each lookup can raise the same
        warning, so without this a record inherits the same line many times.
        """
        for warning in warnings:
            if warning not in self.warnings:
                self.warnings.append(warning)


class MutationMapper:
    """Map extracted mutations onto global reference coordinates."""

    def __init__(
        self,
        config: MapperConfig,
        references: ReferenceDB,
        resolver: BackgroundResolver,
        aligner: Aligner,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.references = references
        self.resolver = resolver
        self.aligner = aligner
        self.progress = progress
        self._background_cache: dict[tuple[str, str, str], Any] = {}
        # Pairwise alignment results keyed by (ref_id, query_id). Panel reference
        # sequences are static within a run so the same pair always produces the
        # same AlignmentMap; caching avoids dozens of redundant MAFFT calls when
        # many records fall back to the same subtype-panel sequence.
        self._alignment_cache: dict[tuple[str, str], AlignmentMap] = {}

    # ------------------------------------------------------------------
    def _emit(self, event: str, **fields: Any) -> None:
        """Record a progress event in the log and forward it to the callback.

        Logging every event makes the JSONL file a complete trace of the run,
        from "run started" to "run finished".
        """
        log.info(event, extra={"extra_fields": {"event": event, **fields}})
        if self.progress is None:
            return
        try:
            self.progress({"event": event, **fields})
        except Exception:  # noqa: BLE001 - progress reporting must never break a run
            pass

    # ------------------------------------------------------------------
    def run(
        self,
        records: list[ExtractedRecord],
        dataset: str,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[MappingResult], RunSummary]:
        """Map every record, failing soft per record.

        cancel_event: when set, the run stops between groups and returns
        whatever has been completed so far with status "cancelled".
        """
        started_at = now_iso()
        started = time.monotonic()

        groups = self._group_records(records)
        self._emit(
            "run_started",
            dataset=dataset,
            records=len(records),
            groups=len(groups),
            config=self.config.echo(),
        )

        contexts: dict[tuple[str, str, str], GroupContext] = {}
        for index, (key, group_records) in enumerate(groups.items(), start=1):
            if cancel_event is not None and cancel_event.is_set():
                self._emit("run_cancelled", completed_groups=index - 1, total_groups=len(groups))
                break
            paper_id, protein, subtype = key
            self._emit(
                "group_started",
                paper_id=paper_id,
                protein=protein,
                subtype=subtype,
                index=index,
                total=len(groups),
                records=len(group_records),
            )
            contexts[key] = self._prepare_group(paper_id, protein, subtype, group_records, cancel_event)
            context = contexts[key]
            self._emit(
                "group_finished",
                paper_id=paper_id,
                protein=protein,
                subtype=subtype,
                status=context.failure_status or "ok",
                numbering=context.numbering.scheme if context.numbering else None,
                offset=context.numbering.offset if context.numbering else None,
                panel_offsets={
                    strain or "<none>": p.offset for strain, p in context.panels.items()
                },
                panel_offset_sources=sorted({p.source for p in context.panels.values()}),
                strains=sorted(context.backgrounds),
                accessions=sorted(a for a in context.accessions.values() if a),
                reason=context.failure_reason,
            )

        results: list[MappingResult] = []
        seen_signatures: dict[tuple[str, ...], str] = {}
        for record in records:
            key = self._group_key(record)
            context = contexts.get(key)
            try:
                result = self._map_record(record, context)
            except Exception as exc:  # noqa: BLE001 - fail soft per record
                log.exception(
                    "record failed",
                    extra={"extra_fields": {"record_id": record.record_id, "error": str(exc)}},
                )
                result = MappingResult(
                    record_id=record.record_id,
                    paper_id=record.paper_id,
                    record_index=record.record_index,
                    mutation=record.mutation,
                    protein=record.protein,
                    subtype=record.subtype,
                    neutral_strain=record.neutral_strain,
                    status=Status.ERROR.value,
                    error=f"{type(exc).__name__}: {exc}",
                )

            # Dataset tables accumulate rows across extraction runs, so the same
            # mutation can appear more than once. Each row is still mapped
            # independently; the warning just makes the repetition visible.
            signature = (
                record.paper_id,
                record.mutation.strip().upper(),
                (record.protein or "").strip().upper(),
                normalize_subtype(record.subtype),
                (record.neutral_strain or "").strip().upper(),
            )
            first = seen_signatures.get(signature)
            if first is None:
                seen_signatures[signature] = record.record_id
            else:
                result.warnings.append(f"duplicate_row: same mutation as {first}")
            results.append(result)
            self._emit(
                "record_mapped",
                record_id=result.record_id,
                mutation=result.mutation,
                protein=result.protein,
                subtype=result.subtype,
                strain=result.neutral_strain,
                status=result.status,
                paper_position=result.paper_position,
                background_position=result.background_position,
                global_position=result.global_position,
                global_mutation=result.global_mutation_1letter,
                accession=result.accession,
                identity=result.identity,
                coverage=result.coverage,
                confidence=result.confidence,
                error=result.error,
                warnings=result.warnings,
            )

        finished_at = now_iso()
        duration = round(time.monotonic() - started, 3)
        counts = {status.value: 0 for status in Status}
        for result in results:
            counts[result.status] = counts.get(result.status, 0) + 1

        summary = RunSummary(
            dataset=dataset,
            total=len(results),
            counts=counts,
            started_at=started_at,
            finished_at=finished_at,
            duration_s=duration,
            mafft_version=self.aligner.version(),
            config_echo=self.config.echo(),
        )
        self._emit(
            "run_finished",
            counts=counts,
            duration_s=duration,
            ncbi=self.resolver.client.stats() if getattr(self.resolver, "client", None) else None,
        )
        return results, summary

    # ------------------------------------------------------------------
    @staticmethod
    def _group_key(record: ExtractedRecord) -> tuple[str, str, str]:
        """Grouping key: a paper numbers each protein/subtype independently."""
        return (
            record.paper_id,
            (record.protein or "").strip().upper(),
            normalize_subtype(record.subtype),
        )

    @classmethod
    def _group_records(
        cls, records: list[ExtractedRecord]
    ) -> dict[tuple[str, str, str], list[ExtractedRecord]]:
        groups: dict[tuple[str, str, str], list[ExtractedRecord]] = {}
        for record in records:
            groups.setdefault(cls._group_key(record), []).append(record)
        return groups

    # ------------------------------------------------------------------
    def _prepare_group(
        self,
        paper_id: str,
        protein: str,
        subtype: str,
        records: list[ExtractedRecord],
        cancel_event: threading.Event | None = None,
    ) -> GroupContext:
        """Resolve reference, background, alignment and numbering for a group."""
        context = GroupContext(paper_id=paper_id, protein=protein, subtype=subtype)

        reference = self.references.select_global(protein, subtype)
        if reference is None:
            context.failure_status = Status.NO_REFERENCE.value
            context.failure_reason = f"no global reference for protein {protein!r} subtype {subtype!r}"
            log.warning(
                "no global reference",
                extra={"extra_fields": {"paper_id": paper_id, "protein": protein, "subtype": subtype}},
            )
            return context
        context.reference = reference
        context.add_warnings(reference.warnings)

        # Parse every record up front: numbering inference needs the parsed
        # reference residues, and unparseable records must not poison the group.
        parsed: list[tuple[ExtractedRecord, Any]] = []
        for record in records:
            outcome = parse_mutation(record.mutation)
            if outcome.ok:
                parsed.append((record, outcome.mutations[0]))

        if not parsed:
            context.failure_status = Status.UNSUPPORTED_NOTATION.value
            context.failure_reason = "no parseable mutations in group"
            return context

        # Background resolution is per strain; a paper group can span strains.
        strains = sorted({(r.neutral_strain or "").strip() for r in records if (r.neutral_strain or "").strip()})
        observations: list[Observation] = []
        alignment_maps: dict[str, AlignmentMap] = {}
        background_sequences: dict[str, str] = {}
        accessions: dict[str, str] = {}

        for strain in strains:
            if cancel_event is not None and cancel_event.is_set():
                break
            background = self._resolve_background(strain, protein, subtype)
            if background is None or not background.found:
                continue
            background_sequences[strain] = background.sequence or ""
            accessions[strain] = background.accession or ""
            context.add_warnings(background.warnings)

            alignment_map = self._align(reference, background.sequence or "", background.accession or strain)
            if alignment_map is None:
                continue
            alignment_maps[strain] = alignment_map

        # A record only ever uses the article sequence of its own strain (the
        # group is already one protein and subtype). A record with no strain, or
        # whose strain could not be resolved, has no sequence: it is left out of
        # numbering inference and goes to the subtype-panel fallback.
        default_strain = next(iter(background_sequences), None)
        default_map = alignment_maps.get(default_strain) if default_strain else None

        for record, mutation in parsed:
            strain = (record.neutral_strain or "").strip()
            observations.append(
                Observation(
                    record_id=record.record_id,
                    mutation=mutation,
                    background_sequence=background_sequences.get(strain),
                )
            )

        signal_peptide = reference.signal_peptide
        hint = next((r.numbering_hint for r in records if r.numbering_hint), None)
        context.numbering = infer_numbering(observations, "", signal_peptide, hint)
        context.add_warnings(context.numbering.warnings)

        context.panels = self._resolve_panel_offsets(
            protein, subtype, parsed, signal_peptide, hint, context.numbering
        )
        for panel in context.panels.values():
            if panel.outcome != "resolved":
                where = f" for strain {panel.strain!r}" if panel.strain else ""
                context.add_warnings(
                    [f"subtype-panel fallback unavailable{where}: {panel.evidence}"]
                )

        if default_map is not None:
            # Group-level summary only; records never read these three fields.
            context.background_sequence = background_sequences.get(default_strain)
            context.background_accession = accessions.get(default_strain)
            context.alignment_map = default_map
        else:
            context.failure_status = Status.STRAIN_NOT_FOUND.value
            context.failure_reason = (
                f"no usable article sequence for strains {strains or ['<none>']}"
            )

        # Stash per-strain data for the mapping phase.
        context.backgrounds = background_sequences
        context.alignments = alignment_maps
        context.accessions = accessions
        return context

    # ------------------------------------------------------------------
    def _resolve_panel_offsets(
        self,
        protein: str,
        subtype: str,
        parsed: list[tuple[ExtractedRecord, Any]],
        signal_peptide: int,
        hint: str | None,
        numbering: NumberingResult | None,
    ) -> dict[str, PanelNumbering]:
        """Decide the offset the subtype panel is searched with, per strain.

        The panel sequences are full translations (Met1 = 1, signal peptide
        included), so a paper numbering from the mature protein only reproduces
        its reference residues against the panel once the offset is applied.

        The group is already one protein and subtype, and the records are
        partitioned further by background strain, because an offset established
        against one strain is not evidence about another. A paper reporting
        against several strains gets one decision per strain; records with no
        strain are their own bucket.

        Within a bucket there are two sources, in order of evidential strength:

        1. The article numbering, when inference resolved it *and* that offset
           reproduces a majority of this bucket's scorable mutations. Such an
           offset was proved against the paper's own sequence, which is better
           evidence than anything the panel can offer, so it is reused unchanged
           and the panel is not allowed to search alternatives on top of it.
        2. A vote over the panel itself, otherwise.

        The majority test on (1) matters: a group whose background was resolved
        to the wrong isolate can produce a confidently "resolved" offset that
        explains only a handful of its mutations, and carrying that into the
        panel propagates one bad lookup into every record in the group. An
        offset that cannot explain the strain it was derived from is not
        evidence worth preferring over the panel.
        """
        hypotheses = generate_hypotheses(signal_peptide, hint)
        scored = numbering.record_offsets if numbering is not None else {}
        article_offset = numbering.offset if numbering is not None else None

        buckets: dict[str, list[Observation]] = {}
        for record, mutation in parsed:
            strain = (record.neutral_strain or "").strip()
            buckets.setdefault(strain, []).append(
                Observation(record_id=record.record_id, mutation=mutation)
            )

        panels: dict[str, PanelNumbering] = {}
        for strain, observations in buckets.items():
            # Only mutations that numbering inference could actually score
            # count towards the majority test; a record with no article
            # sequence is silent, not evidence against the offset.
            scorable = [o for o in observations if o.record_id in scored]
            explained = sum(
                1
                for o in scorable
                if article_offset is not None and article_offset in scored.get(o.record_id, [])
            )
            share = (explained / len(scorable)) if scorable else 0.0

            if article_offset is not None and scorable and share >= _PANEL_CARRYOVER_MIN_SHARE:
                panel = PanelNumbering(
                    offset=article_offset,
                    scheme=numbering.scheme if numbering else None,
                    source="article numbering",
                    outcome="resolved",
                    strain=strain,
                    evidence=(
                        f"offset {article_offset:+d} carried over from the article numbering "
                        f"({numbering.scheme if numbering else '?'}); it explains "
                        f"{explained} of {len(scorable)} scorable mutation(s) for this strain"
                    ),
                )
            else:
                panel = infer_panel_offset(
                    observations,
                    hypotheses,
                    lambda position, ref_aa: self.references.panel_has_residue(
                        protein, subtype, position, ref_aa
                    ),
                    lambda position, ref_aa: self._panel_probe_reason(
                        protein, subtype, position, ref_aa, hypotheses
                    ),
                )
                panel.strain = strain
                if article_offset is not None and scorable:
                    panel.evidence += (
                        f"; the article offset {article_offset:+d} was not carried over "
                        f"because it explains only {explained} of {len(scorable)} "
                        f"scorable mutation(s) for this strain"
                    )
            panels[strain] = panel

            log.info(
                "panel offset",
                extra={
                    "extra_fields": {
                        "protein": protein,
                        "subtype": subtype,
                        "strain": strain,
                        "records": len(observations),
                        "offset": panel.offset,
                        "scheme": panel.scheme,
                        "source": panel.source,
                        "outcome": panel.outcome,
                        "article_offset": article_offset,
                        "article_explained": f"{explained}/{len(scorable)}",
                        "support": {str(k): v for k, v in panel.support.items()},
                    }
                },
            )
        return panels

    # ------------------------------------------------------------------
    def _resolve_background(self, strain: str, protein: str, subtype: str) -> Any:
        key = (strain, protein, normalize_subtype(subtype))
        if key in self._background_cache:
            log.debug(
                "background cache hit",
                extra={"extra_fields": {"strain": strain, "protein": protein, "subtype": subtype}},
            )
            return self._background_cache[key]
        result = self.resolver.resolve(strain, protein, subtype)
        self._background_cache[key] = result
        return result

    # ------------------------------------------------------------------
    def _align(
        self,
        reference: ReferenceMatch,
        sequence: str,
        query_id: str,
        source: str = "article sequence",
    ) -> AlignmentMap | None:
        if not sequence:
            return None
        cache_key = (reference.record.id, query_id)
        if cache_key in self._alignment_cache:
            log.debug(
                "alignment cache hit",
                extra={"extra_fields": {"reference": reference.record.id, "query": query_id}},
            )
            return self._alignment_cache[cache_key]
        try:
            alignment = self.aligner.align(reference.record.id, reference.record.sequence, query_id, sequence)
        except AlignerError as exc:
            log.warning(
                "alignment failed",
                extra={"extra_fields": {"reference": reference.record.id, "query": query_id, "error": str(exc)}},
            )
            return None

        alignment_map = AlignmentMap.build(alignment)
        self._alignment_cache[cache_key] = alignment_map
        metrics = alignment_map.metrics
        identity_ok = metrics.identity >= self.config.min_identity
        coverage_ok = metrics.coverage >= self.config.min_coverage
        if self.config.require_identity and not identity_ok:
            log.warning(
                "alignment below identity threshold, rejected",
                extra={
                    "extra_fields": {
                        "reference": reference.record.id,
                        "query": query_id,
                        "identity": metrics.identity,
                        "min_identity": self.config.min_identity,
                    }
                },
            )
            return None
        if not coverage_ok:
            # A short or partial sequence still maps the positions it does cover,
            # so low coverage is reported instead of discarding the alignment.
            log.warning(
                "alignment below coverage threshold, mapping anyway",
                extra={
                    "extra_fields": {
                        "reference": reference.record.id,
                        "query": query_id,
                        "coverage": metrics.coverage,
                        "min_coverage": self.config.min_coverage,
                    }
                },
            )
            alignment_map.warnings.append(
                f"low_coverage: the {source} {query_id} covers only {metrics.coverage:.0%} "
                f"of the global reference; positions outside that stretch cannot be mapped"
            )
        if not identity_ok:
            # The global reference is fixed and curated (H1N1), so cross-subtype
            # alignments are expected and their lower identity is not a defect.
            # The note is informational; nothing is rejected or downgraded.
            log.info(
                "alignment identity below min_identity; expected across subtypes, mapping anyway",
                extra={
                    "extra_fields": {
                        "reference": reference.record.id,
                        "query": query_id,
                        "identity": metrics.identity,
                        "min_identity": self.config.min_identity,
                    }
                },
            )
            alignment_map.warnings.append(
                f"low_identity: the {source} {query_id} is only {metrics.identity:.0%} identical "
                f"to the global reference; expected across subtypes, so global coordinates are approximate"
            )
        log.info(
            "alignment ok",
            extra={
                "extra_fields": {
                    "reference": reference.record.id,
                    "query": query_id,
                    "identity": alignment_map.metrics.identity,
                    "coverage": alignment_map.metrics.coverage,
                }
            },
        )
        return alignment_map

    # ------------------------------------------------------------------
    def _map_record(self, record: ExtractedRecord, context: GroupContext | None) -> MappingResult:
        base = MappingResult(
            record_id=record.record_id,
            paper_id=record.paper_id,
            record_index=record.record_index,
            mutation=record.mutation,
            protein=record.protein,
            subtype=record.subtype,
            neutral_strain=record.neutral_strain,
            status=Status.ERROR.value,
        )

        outcome = parse_mutation(record.mutation)
        if not outcome.ok:
            base.status = Status.UNSUPPORTED_NOTATION.value
            base.error = outcome.reason
            return base

        mutation = outcome.mutations[0]
        base.paper_position = mutation.position
        base.mutant_aa = mutation.mutant_aa
        base.warnings.extend(outcome.warnings)

        if context is None:
            base.status = Status.ERROR.value
            base.error = "no group context"
            return base

        if context.reference is None:
            base.status = Status.NO_REFERENCE.value
            base.error = context.failure_reason
            return base

        numbering = context.numbering
        if numbering is not None:
            base.inferred_numbering = {
                "scheme": numbering.scheme,
                "offset": numbering.offset,
                "confidence": numbering.confidence,
                "evidence": numbering.evidence,
                "outcome": numbering.outcome,
                "explained": numbering.explained,
                "scorable": numbering.scorable,
                "support": {str(k): v for k, v in numbering.support.items()},
                "record_offsets": {
                    rid: offsets for rid, offsets in numbering.record_offsets.items()
                },
            }
            record_panel = context.panel_for(record.neutral_strain)
            if record_panel is not None:
                base.inferred_numbering["panel"] = record_panel.to_dict()

        backgrounds = context.backgrounds
        alignments = context.alignments
        accessions = context.accessions

        strain = (record.neutral_strain or "").strip()
        sequence = backgrounds.get(strain)
        alignment_map = alignments.get(strain)
        accession = accessions.get(strain)

        if not strain:
            base.warnings.append(
                "no neutral strain on record; no article sequence available, "
                "so the subtype-panel fallback is the only route"
            )

        # --- no background for this record -> fallback path ------------
        if sequence is None:
            attempted = self._fallback(record, mutation, context, base)
            if attempted is not None:
                return attempted
            return base

        # --- numbering unresolved -------------------------------------
        if numbering is None or numbering.offset is None:
            # Without any background sequence there is nothing to infer from, so
            # the fallback panel is the only remaining route. With backgrounds
            # present the group inference simply failed for this record, which
            # is the same dead end - the panel gets one attempt before the
            # original failure is reported.
            if not backgrounds:
                attempted = self._fallback(record, mutation, context, base)
                if attempted is not None:
                    return attempted
                return base
            attempted = self._fallback(
                record,
                mutation,
                context,
                base,
                miss_status=(
                    Status.AMBIGUOUS.value
                    if numbering is not None and numbering.outcome == "ambiguous"
                    else Status.NUMBERING_UNRESOLVED.value
                ),
                miss_error=numbering.evidence if numbering else "numbering not inferred",
            )
            if attempted is not None:
                return attempted
            base.status = (
                Status.AMBIGUOUS.value
                if numbering is not None and numbering.outcome == "ambiguous"
                else Status.NUMBERING_UNRESOLVED.value
            )
            base.error = numbering.evidence if numbering else "numbering not inferred"
            if 1 <= mutation.position <= len(sequence):
                base.background_aa = sequence[mutation.position - 1].upper()
            if numbering is not None and numbering.outcome == "ambiguous":
                self._ambiguous_hypotheses(record, mutation, context, base, numbering)
            return base

        # A paper can report mutations against several strains with different
        # numbering, so prefer the offset that explains *this* record when the
        # group's offset does not.
        offset = numbering.offset
        record_offsets = numbering.record_offsets.get(record.record_id) or []
        if offset not in record_offsets and len(record_offsets) == 1:
            offset = record_offsets[0]
            base.warnings.append(
                f"record uses {numbering.offset_schemes.get(offset, f'offset{offset:+d}')} "
                f"(offset {offset:+d}) instead of the group's "
                f"{numbering.scheme} (offset {numbering.offset:+d})"
            )

        background_position = mutation.position + offset
        base.background_position = background_position

        if 1 <= background_position <= len(sequence):
            base.background_aa = sequence[background_position - 1].upper()
        else:
            base.warnings.append(
                f"position {background_position} is outside the article sequence (1..{len(sequence)})"
            )

        # The offset must reproduce the paper's reference residue in *this*
        # record's background. When it does not, the paper's numbering cannot be
        # reconciled with the background sequence for this mutation, and any
        # coordinate derived from it would be wrong. The subtype panel gets one
        # attempt before the mismatch is reported.
        if base.background_aa is not None and base.background_aa != mutation.ref_aa:
            attempted = self._fallback(
                record,
                mutation,
                context,
                base,
                miss_status=Status.NUMBERING_UNRESOLVED.value,
                miss_error=(
                    f"article sequence has {base.background_aa} at position {background_position} "
                    f"but the paper reports {mutation.ref_aa}; no candidate numbering "
                    f"reproduces this mutation"
                ),
            )
            if attempted is not None:
                return attempted
            base.status = Status.NUMBERING_UNRESOLVED.value
            base.error = (
                f"article sequence has {base.background_aa} at position {background_position} "
                f"but the paper reports {mutation.ref_aa}; no candidate numbering "
                f"reproduces this mutation"
            )
            return base

        # --- alignment failed -> fallback path -------------------------
        if alignment_map is None:
            attempted = self._fallback(
                record,
                mutation,
                context,
                base,
                miss_status=Status.ALIGNMENT_FAILED.value,
                miss_error=f"article sequence for strain {strain!r} could not be aligned to the global reference",
            )
            if attempted is not None:
                return attempted
            return base

        base.accession = accession
        base.identity = alignment_map.metrics.identity
        base.coverage = alignment_map.metrics.coverage
        base.warnings.extend(alignment_map.warnings)

        global_position = alignment_map.global_position(background_position)
        if global_position is None:
            situation = alignment_map.describe_site(background_position).get("situation")
            base.status = Status.ALIGNMENT_FAILED.value
            base.error = f"article sequence position {background_position} is {situation}"
            return base

        global_aa = alignment_map.ref_residue_at_query(background_position)
        base.global_position = global_position
        base.global_reference_aa = global_aa

        # The global mutation is expressed against the *global reference*, so
        # its reference residue is the reference's own residue - which can
        # differ from the paper's if the background strain is not identical to
        # the reference at this site. Say so loudly rather than silently
        # rewriting the paper's mutation.
        ref_for_mutation = global_aa or mutation.ref_aa
        base.global_mutation_1letter = f"{ref_for_mutation}{global_position}{mutation.mutant_aa}"
        three = to_three_letter(mutation.mutant_aa)
        ref_three = to_three_letter(ref_for_mutation)
        if three and ref_three:
            base.global_mutation_3letter = f"{ref_three}{global_position}{three}"

        if global_aa and global_aa != mutation.ref_aa:
            base.warnings.append(
                f"global reference has {global_aa} at position {global_position} "
                f"(article strain has {mutation.ref_aa}); reported as "
                f"{base.global_mutation_1letter} in global coordinates"
            )
        if global_aa and global_aa == mutation.mutant_aa:
            base.warnings.append(
                f"mutant residue {mutation.mutant_aa} already equals the global reference "
                f"residue at position {global_position}; no substitution relative to the reference"
            )

        base.status = Status.RESOLVED.value
        base.confidence = numbering.confidence
        return base

    # ------------------------------------------------------------------
    def _tied_offsets(self, numbering: NumberingResult) -> list[int]:
        """Offsets that tie for best when numbering inference is ambiguous.

        ``support`` counts the records each offset uniquely explains, so the
        tied offsets are the ones with the most support. Without support data
        the scored candidates are used instead (best score, positive only).
        """
        if numbering.support:
            best = max(numbering.support.values())
            tied = sorted(o for o, n in numbering.support.items() if n == best)
            if tied:
                return tied
        scored = [
            (c.get("score", 0), int(c.get("offset", 0)))
            for c in numbering.candidates
            if c.get("score", 0) > 0
        ]
        if not scored:
            return []
        best = max(score for score, _ in scored)
        return sorted(offset for score, offset in scored if score == best)

    def _ambiguous_hypotheses(self, record, mutation, context, base, numbering) -> None:
        """Fill ``base`` with one result per tied numbering hypothesis.

        Each hypothesis gets its own background position, global position and
        global mutation; the per-field values are joined with "," so both
        readings survive into the final extraction output. The status stays
        ``ambiguous`` - nothing here decides between the hypotheses.
        """
        offsets = self._tied_offsets(numbering)
        if not offsets:
            return
        strain = (record.neutral_strain or "").strip()
        sequence = context.backgrounds.get(strain)
        alignment_map = context.alignments.get(strain)
        if sequence is None:
            return

        global_positions: list[str] = []
        global_aas: list[str] = []
        mutations_1: list[str] = []
        mutations_3: list[str] = []
        background_positions: list[str] = []
        background_aas: list[str] = []
        for offset in offsets:
            background_position = mutation.position + offset
            background_positions.append(str(background_position))
            background_aa = None
            if 1 <= background_position <= len(sequence):
                background_aa = sequence[background_position - 1].upper()
            background_aas.append(background_aa or "-")
            global_position = alignment_map.global_position(background_position) if alignment_map else None
            global_positions.append(str(global_position) if global_position is not None else "")
            global_aa = alignment_map.ref_residue_at_query(background_position) if alignment_map else None
            global_aas.append(global_aa or "-")
            if global_position is not None:
                ref_for_mutation = global_aa or mutation.ref_aa
                mutations_1.append(f"{ref_for_mutation}{global_position}{mutation.mutant_aa}")
                three = to_three_letter(mutation.mutant_aa)
                ref_three = to_three_letter(ref_for_mutation)
                mutations_3.append(
                    f"{ref_three}{global_position}{three}" if three and ref_three else ""
                )
            else:
                mutations_1.append("")
                mutations_3.append("")

        base.background_position = background_positions[0]
        base.background_aa = background_aas[0]
        base.global_position = (
            int(global_positions[0]) if global_positions[0] else None
        )
        base.global_reference_aa = global_aas[0]
        base.global_mutation_1letter = ",".join(mutations_1)
        base.global_mutation_3letter = ",".join(mutations_3)
        base.warnings.append(
            "ambiguous numbering: both hypotheses reported ("
            + ", ".join(
                f"{numbering.offset_schemes.get(o, f'offset{o:+d}')} (offset {o:+d})"
                for o in offsets
            )
            + ")"
        )
        self._emit(
            "record_ambiguous_hypotheses",
            record_id=record.record_id,
            mutation=record.mutation,
            protein=record.protein,
            subtype=record.subtype,
            offsets=offsets,
            global_positions=global_positions,
            global_mutations=mutations_1,
        )

    # ------------------------------------------------------------------
    def _fallback(
        self,
        record: ExtractedRecord,
        mutation: Any,
        context: GroupContext,
        base: MappingResult,
        miss_status: str | None = None,
        miss_error: str | None = None,
    ) -> MappingResult | None:
        """Resolve from the subtype panel when the background is unavailable.

        The panel sequence stands in for the background. Because the panel holds
        full translations (Met1 = 1, signal peptide included), the paper's
        position is converted into panel coordinates with the group's panel
        offset before any residue is read - see :meth:`_resolve_panel_offset`.
        The panel sequence is then aligned to the global reference, so the
        reported coordinate is a genuine global coordinate rather than the
        paper's raw position.

        ``miss_status``/``miss_error`` override the failure reported when the
        panel has no match - callers that reach the fallback after a real
        failure (unresolved numbering, residue mismatch) keep their original
        status instead of a misleading "strain not found". Returns ``None`` on
        a miss so the caller can fall through to its own failure path.
        """
        panel = context.panel_for(record.neutral_strain)
        if panel is None or panel.offset is None:
            # No offset means the panel cannot be searched honestly: at the raw
            # position it would miss every mature-numbered HA/NA mutation, and
            # any hit it did score would be coincidence.
            # The panel being unusable is never itself the headline failure:
            # the caller's own reason (residue mismatch, unresolved numbering,
            # strain not found) is what the record actually failed on.
            base.status = miss_status or context.failure_status or Status.STRAIN_NOT_FOUND.value
            base.error = miss_error or context.failure_reason or (
                panel.evidence if panel else "no subtype-panel offset resolved"
            )
            if panel is None:
                reason = (
                    "subtype-panel fallback not attempted: the strain has no "
                    "subtype-panel offset (no panel vote was run for it)"
                )
            else:
                # Name only this record's own mutation and its own probe
                # reasons: the panel vote aggregates the whole strain group,
                # so panel.evidence would drag in other records' entries.
                own_reasons = panel.record_reasons.get(record.record_id, [])
                own_offsets = panel.record_offsets.get(record.record_id, [])
                if own_offsets:
                    # This record's own mutation matched the panel, so the
                    # fallback was skipped by the group vote, not by its probe.
                    offsets_text = ", ".join(f"{o:+d}" for o in own_offsets)
                    reason = (
                        f"subtype-panel fallback not attempted: the subtype-panel "
                        f"offset could not be resolved for this strain group; "
                        f"{mutation.original} itself matches the subtype panel at "
                        f"offset(s) {offsets_text}"
                    )
                else:
                    reason = (
                        f"subtype-panel fallback not attempted: {mutation.original} "
                        f"matches no subtype-panel sequence at any tested offset"
                    )
                    if own_reasons:
                        reason += "; " + "; ".join(own_reasons)
                    else:
                        reason += f"; {panel.evidence}"
            if reason not in base.warnings:
                base.warnings.append(reason)
            log.warning(
                "fallback skipped",
                extra={
                    "extra_fields": {
                        "record_id": record.record_id,
                        "protein": record.protein,
                        "subtype": record.subtype,
                        "outcome": panel.outcome if panel else "missing",
                    }
                },
            )
            return None

        offset = panel.offset
        panel_position = mutation.position + offset
        chosen = self.references.select_fallback(
            record.protein, record.subtype, mutation.position, mutation.ref_aa, offset
        )
        if chosen is None:
            base.status = miss_status or Status.STRAIN_NOT_FOUND.value
            base.error = miss_error or context.failure_reason or (
                "no article sequence and no subtype-panel match"
            )
            base.warnings.append(self._fallback_miss_reason(record, mutation, offset))
            log.warning(
                "fallback miss",
                extra={
                    "extra_fields": {
                        "record_id": record.record_id,
                        "protein": record.protein,
                        "subtype": record.subtype,
                        "position": mutation.position,
                        "panel_position": panel_position,
                        "offset": offset,
                        "ref_aa": mutation.ref_aa,
                        "reason": base.warnings[-1],
                    }
                },
            )
            return None

        log.info(
            "fallback selected",
            extra={
                "extra_fields": {
                    "record_id": record.record_id,
                    "protein": record.protein,
                    "subtype": record.subtype,
                    "position": mutation.position,
                    "panel_position": panel_position,
                    "offset": offset,
                    "offset_source": panel.source,
                    "ref_aa": mutation.ref_aa,
                    "chosen": chosen.id,
                }
            },
        )

        base.status = Status.RESOLVED_FALLBACK.value
        base.confidence = Confidence.LOW.value
        base.accession = chosen.id
        base.background_aa = chosen.residue(panel_position)
        base.background_position = panel_position

        alignment_map = self._align(
            context.reference, chosen.sequence, chosen.id, source="subtype-panel sequence"
        )
        if alignment_map is None:
            reason = (
                "the alignment was below the identity threshold or MAFFT failed"
                if self.config.require_identity
                else "MAFFT failed"
            )
            base.status = Status.ALIGNMENT_FAILED.value
            base.error = (
                f"fallback reference {chosen.id} could not be aligned to "
                f"{context.reference.record.id}: {reason}"
            )
            base.warnings.append(
                f"fallback: numbering assumed identical to subtype reference {chosen.id}; low confidence"
            )
            return base

        base.identity = alignment_map.metrics.identity
        base.coverage = alignment_map.metrics.coverage
        base.warnings.extend(alignment_map.warnings)

        global_position = alignment_map.global_position(panel_position)
        if global_position is None:
            situation = alignment_map.describe_site(panel_position).get("situation")
            base.status = Status.ALIGNMENT_FAILED.value
            base.error = (
                f"fallback position {panel_position} (paper {mutation.position} "
                f"{offset:+d}) is {situation}"
            )
            return base

        global_aa = alignment_map.ref_residue_at_query(panel_position)
        base.global_position = global_position
        base.global_reference_aa = global_aa

        ref_for_mutation = global_aa or mutation.ref_aa
        base.global_mutation_1letter = f"{ref_for_mutation}{global_position}{mutation.mutant_aa}"
        three = to_three_letter(mutation.mutant_aa)
        ref_three = to_three_letter(ref_for_mutation)
        if three and ref_three:
            base.global_mutation_3letter = f"{ref_three}{global_position}{three}"

        base.warnings.append(
            f"fallback: article sequence unavailable; the paper's position {mutation.position} "
            f"was read at position {panel_position} of subtype reference {chosen.id} "
            f"(offset {offset:+d}); low confidence"
        )
        if global_aa and global_aa != mutation.ref_aa:
            base.warnings.append(
                f"fallback reference has {mutation.ref_aa} at position {panel_position} "
                f"but the global reference has {global_aa} at global position {global_position}"
            )
        return base

    # ------------------------------------------------------------------
    def _fallback_miss_reason(
        self, record: ExtractedRecord, mutation: Any, offset: int
    ) -> str:
        """Explain why the subtype panel could not stand in for the background.

        The residues are reported at the panel position actually searched, so
        the message can be checked against the panel FASTA directly.
        """
        candidates = self.references.fallback_candidates(record.protein, record.subtype)
        if not candidates:
            return (
                f"fallback: no subtype-panel sequence for protein {record.protein!r} "
                f"subtype {record.subtype!r}"
            )
        panel_position = mutation.position + offset
        return (
            f"fallback: no subtype-panel sequence has {mutation.ref_aa} at position "
            f"{panel_position} (paper {mutation.position} {offset:+d})"
        )

    # ------------------------------------------------------------------
    def _panel_probe_reason(
        self,
        protein: str,
        subtype: str,
        position: int,
        ref_aa: str,
        hypotheses: list[NumberingHypothesis],
    ) -> str | None:
        """Explain why no panel offset reproduces one mutation's residue.

        ``position`` is the paper position and ``ref_aa`` the residue the paper
        reports; the panel is searched at ``position + offset`` for every
        hypothesis. Returns ``None`` when the probe actually matched (the
        mutation is explained by at least one offset).
        """
        tested: list[str] = []
        for hypothesis in hypotheses:
            panel_position = position + hypothesis.offset
            if panel_position < 1:
                tested.append(
                    f"offset {hypothesis.scheme}({hypothesis.offset:+d}): paper "
                    f"position {position} maps to panel position {panel_position}, "
                    f"which falls before the start of the panel sequence"
                )
                continue
            detail = self.references.panel_probe_detail(
                protein, subtype, panel_position, ref_aa
            )
            if detail["matched"]:
                return None
            tested.append(
                self._panel_probe_detail_reason(detail, position, hypothesis.offset, ref_aa)
            )
        if not tested:
            return (
                f"no numbering hypothesis to test against the subtype panel for "
                f"{ref_aa}{position}"
            )
        return (
            f"{ref_aa}{position} matches no subtype-panel sequence at any tested "
            f"offset: " + "; ".join(tested)
        )

    # ------------------------------------------------------------------
    def _panel_probe_detail_reason(
        self,
        detail: dict[str, Any],
        position: int,
        offset: int,
        ref_aa: str,
    ) -> str:
        """Turn one failed panel probe into a specific human-readable reason.

        Each clause names the mapping explicitly: the paper position, the
        offset applied to it, and the panel position that was then checked.
        """
        where = (
            f"offset {offset:+d}: paper position {position} maps to panel "
            f"position {position + offset}"
        )
        if not detail["protein_has_records"]:
            return (
                f"{where}, but the subtype panel has no sequences for protein "
                f"{detail['protein_key']!r}"
            )
        if not detail["candidate_count"]:
            subtypes = ", ".join(str(s) for s in detail["subtypes_present"])
            return (
                f"{where}, but the subtype panel has no "
                f"{detail['subtype_wanted']!r} sequence for protein "
                f"{detail['protein_key']!r} (panel subtypes: {subtypes})"
            )
        if not detail["position_in_range"]:
            return (
                f"{where}, but panel position {position + offset} is outside every "
                f"{detail['candidate_count']} subtype-panel sequence(s)"
            )
        residues = detail["residues_at_position"]
        found = ", ".join(f"{aa} ({count})" for aa, count in residues.items())
        return (
            f"{where}, but panel position {position + offset} holds {found} in the "
            f"{detail['candidate_count']} subtype-panel sequence(s), not {ref_aa}"
        )
