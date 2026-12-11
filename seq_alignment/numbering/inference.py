"""Joint numbering inference.

Numbering is inferred per ``(paper_id, protein, subtype)`` group rather than per
record, because a paper uses one scheme consistently and a single mutation is
often not enough to distinguish hypotheses. The subtype is part of the key
because N1 and N2 neuraminidase (or H1 and H3 haemagglutinin) are numbered
differently even within one paper.

The inference is deliberately independent of the alignment: it only asks which
integer offset makes the paper's reference residues match the background
sequence. The alignment answers a different question (background -> global).

A hypothesis is only accepted when it explains *every* scorable observation.
A partial match is not proof - several offsets routinely explain a subset of
the mutations - and accepting one silently produces wrong coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..models import (
    Confidence,
    NumberingHypothesis,
    NumberingResult,
    PanelNumbering,
    ParsedMutation,
)
from .hypotheses import generate_hypotheses


@dataclass
class Observation:
    """One mutation to test a hypothesis against.

    ``background_sequence`` overrides the group default, so a paper that
    reports mutations against several strains is still scored correctly.
    """

    record_id: str
    mutation: ParsedMutation
    background_sequence: str | None = None


@dataclass
class HypothesisScore:
    hypothesis: NumberingHypothesis
    matches: int = 0
    total: int = 0
    out_of_range: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return (self.matches / self.total) if self.total else 0.0

    @property
    def complete(self) -> bool:
        """True when the hypothesis explains every observation."""
        return self.total > 0 and self.matches == self.total

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme": self.hypothesis.scheme,
            "offset": self.hypothesis.offset,
            "description": self.hypothesis.description,
            "matches": self.matches,
            "total": self.total,
            "out_of_range": self.out_of_range,
            "score": round(self.score, 4),
            "complete": self.complete,
            "mismatches": self.mismatches,
        }


def _residue_at(sequence: str, position: int) -> str | None:
    if position < 1 or position > len(sequence):
        return None
    return sequence[position - 1].upper()


def score_hypothesis(
    hypothesis: NumberingHypothesis,
    observations: list[Observation],
    background_sequence: str,
) -> HypothesisScore:
    """Count how many observations the hypothesis explains."""
    score = HypothesisScore(hypothesis=hypothesis, total=len(observations))
    for observation in observations:
        mutation = observation.mutation
        sequence = observation.background_sequence or background_sequence
        background_position = mutation.position + hypothesis.offset
        residue = _residue_at(sequence, background_position)
        if residue is None:
            score.out_of_range += 1
            score.mismatches.append(
                f"{observation.record_id}:{mutation.original} -> position {background_position} outside 1..{len(sequence)}"
            )
            continue
        if residue == mutation.ref_aa.upper():
            score.matches += 1
        else:
            score.mismatches.append(
                f"{observation.record_id}:{mutation.original} -> position {background_position} is {residue}, expected {mutation.ref_aa.upper()}"
            )
    return score


def infer_panel_offset(
    observations: list[Observation],
    hypotheses: list[NumberingHypothesis],
    probe: Callable[[int, str], bool],
    probe_detail: Callable[[int, str], str | None] | None = None,
) -> PanelNumbering:
    """Vote on the offset that lets the subtype panel reproduce the group's mutations.

    This is the fallback-path counterpart of :func:`infer_numbering`. It exists
    because the panel is a *set* of strains rather than one background sequence:
    ``probe(position, ref_aa)`` reports whether any panel sequence for the group
    carries ``ref_aa`` at that position, and the individual sequence is chosen
    per mutation afterwards.

    The voting discipline is deliberately the same as the article path. Only a
    mutation that exactly one offset explains casts a vote, because the panel is
    large enough that a single mutation routinely matches several offsets by
    chance - and picking one of those produces a confident wrong coordinate,
    which is worse than reporting nothing. A tie is reported as ambiguous rather
    than broken arbitrarily.

    ``probe_detail`` optionally returns a human-readable reason for a failed
    probe (``None`` when the probe matched); the reasons are collected into
    ``PanelNumbering.reasons`` and folded into the unresolved evidence.
    """
    record_offsets: dict[str, list[int]] = {}
    failure_reasons: list[str] = []
    record_reasons: dict[str, list[str]] = {}
    for observation in observations:
        mutation = observation.mutation
        matching = [
            hypothesis.offset
            for hypothesis in hypotheses
            if mutation.position + hypothesis.offset >= 1
            and probe(mutation.position + hypothesis.offset, mutation.ref_aa.upper())
        ]
        if probe_detail is not None and not matching:
            reason = probe_detail(mutation.position, mutation.ref_aa.upper())
            if reason:
                record_reasons.setdefault(observation.record_id, []).append(reason)
                if reason not in failure_reasons:
                    failure_reasons.append(reason)
        record_offsets[observation.record_id] = matching

    support: dict[int, int] = {}
    for offsets in record_offsets.values():
        if len(offsets) == 1:
            support[offsets[0]] = support.get(offsets[0], 0) + 1

    schemes = {h.offset: h.scheme for h in hypotheses}

    if not support:
        explained = sum(1 for offsets in record_offsets.values() if offsets)
        evidence = (
            f"no mutation is uniquely explained by a single offset against the "
            f"subtype panel ({explained} of {len(record_offsets)} mutation(s) "
            f"match more than one offset or none)"
        )
        if failure_reasons:
            evidence += "; " + "; ".join(failure_reasons)
        return PanelNumbering(
            offset=None,
            scheme=None,
            source="subtype panel vote",
            outcome="unresolved",
            evidence=evidence,
            support=support,
            record_offsets=record_offsets,
            reasons=failure_reasons,
            record_reasons=record_reasons,
        )

    ranked = sorted(support.items(), key=lambda item: (-item[1], item[0]))
    top_offset, top_support = ranked[0]
    tied = [offset for offset, count in ranked if count == top_support]

    if len(tied) > 1:
        named = ", ".join(f"{schemes.get(o, '?')}({o:+d})" for o in tied)
        return PanelNumbering(
            offset=None,
            scheme=None,
            source="subtype panel vote",
            outcome="ambiguous",
            evidence=(
                f"{len(tied)} offsets are equally supported against the subtype panel "
                f"({top_support} mutation(s) each): {named}"
            ),
            support=support,
            record_offsets=record_offsets,
            record_reasons=record_reasons,
        )

    decidable = sum(1 for offsets in record_offsets.values() if len(offsets) == 1)
    explained = sum(1 for offsets in record_offsets.values() if top_offset in offsets)
    scheme = schemes.get(top_offset, f"offset{top_offset:+d}")
    return PanelNumbering(
        offset=top_offset,
        scheme=scheme,
        source="subtype panel vote",
        outcome="resolved",
        evidence=(
            f"{top_support} of {decidable} decidable mutation(s) are uniquely explained "
            f"against the subtype panel by {scheme} (offset {top_offset:+d}); "
            f"{explained} of {len(record_offsets)} match it"
        ),
        support=support,
        record_offsets=record_offsets,
        record_reasons=record_reasons,
    )


def infer_numbering(
    observations: list[Observation],
    background_sequence: str,
    signal_peptide: int,
    hint: str | None = None,
) -> NumberingResult:
    """Infer the paper's numbering scheme for one ``(paper_id, protein, subtype)`` group.

    The spec's rule is applied per mutation first: apply each candidate offset to
    the paper's position, read the background residue, and compare it with the
    paper's reference residue. One matching offset identifies the scheme for that
    mutation; several make it ambiguous; none leaves it unresolved.

    The group then votes. A paper normally uses one scheme throughout, so the
    offset that uniquely explains the most mutations wins. This matters because
    a single mutation often matches several offsets by chance (a short sequence
    has many coincidental residues), while the group as a whole does not.

    Per-record offsets are kept in ``record_offsets`` so a record whose strain
    uses a different convention than the group majority can still be mapped
    instead of being discarded.
    """
    if not observations:
        return NumberingResult(
            scheme=None,
            offset=None,
            confidence=Confidence.LOW.value,
            evidence="no observations",
            outcome="unresolved",
            warnings=["no mutations available for numbering inference"],
        )

    # Observations without a background sequence cannot be scored; counting
    # them would make a full match impossible for every hypothesis.
    scorable = [o for o in observations if (o.background_sequence or background_sequence)]
    if not scorable:
        return NumberingResult(
            scheme=None,
            offset=None,
            confidence=Confidence.LOW.value,
            evidence="no article sequence",
            outcome="unresolved",
            warnings=["article sequence unavailable; numbering cannot be inferred"],
        )

    hypotheses = generate_hypotheses(signal_peptide, hint)
    scores = [score_hypothesis(h, scorable, background_sequence) for h in hypotheses]
    candidates = [s.to_dict() for s in scores]
    offset_schemes = {h.offset: h.scheme for h in hypotheses}

    warnings: list[str] = []
    if len(scorable) < len(observations):
        warnings.append(
            f"{len(observations) - len(scorable)} of {len(observations)} mutations "
            "had no article sequence and were skipped"
        )

    # --- per-mutation matching ----------------------------------------
    record_offsets: dict[str, list[int]] = {}
    for observation in scorable:
        mutation = observation.mutation
        sequence = observation.background_sequence or background_sequence
        matching: list[int] = []
        for hypothesis in hypotheses:
            position = mutation.position + hypothesis.offset
            if 1 <= position <= len(sequence) and sequence[position - 1].upper() == mutation.ref_aa.upper():
                matching.append(hypothesis.offset)
        record_offsets[observation.record_id] = matching

    # --- group vote ----------------------------------------------------
    # Only mutations that a single offset explains cast a vote; a mutation that
    # matches several offsets carries no information about which one is right.
    support: dict[int, int] = {}
    for offsets in record_offsets.values():
        if len(offsets) == 1:
            support[offsets[0]] = support.get(offsets[0], 0) + 1

    if hint:
        hint_scores = [s for s in scores if s.hypothesis.scheme == "hint"]
        if hint_scores and not hint_scores[0].complete:
            warnings.append(
                f"numbering_hint '{hint}' explains {hint_scores[0].matches}/{hint_scores[0].total} "
                f"reference residues; hint ignored"
            )

    if not support:
        # No mutation was uniquely explained. Fall back to the offset that
        # explains the most mutations overall, but only report it as ambiguous
        # when it is genuinely tied.
        best_score = max(s.score for s in scores)
        best = [s for s in scores if s.score == best_score]
        if best_score == 0.0:
            evidence = f"no hypothesis matched any of {len(scorable)} mutations"
            warnings.append("no candidate numbering scheme explains the observed reference residues")
            outcome = "unresolved"
        elif len(best) > 1:
            schemes = ", ".join(
                f"{s.hypothesis.scheme}({s.hypothesis.offset:+d}) {s.matches}/{s.total}" for s in best
            )
            evidence = f"{len(best)} hypotheses tie at {best_score:.2f}: {schemes}"
            warnings.append(f"ambiguous numbering: {schemes}")
            outcome = "ambiguous"
        else:
            evidence = (
                f"no mutation is uniquely explained; best is "
                f"{best[0].hypothesis.scheme}({best[0].hypothesis.offset:+d}) "
                f"{best[0].matches}/{best[0].total} at {best_score:.2f}"
            )
            warnings.append(
                "numbering unresolved: no single offset explains any mutation"
            )
            outcome = "unresolved"
        return NumberingResult(
            scheme=None,
            offset=None,
            confidence=Confidence.LOW.value,
            evidence=evidence,
            outcome=outcome,
            candidates=candidates,
            warnings=warnings,
            record_offsets=record_offsets,
            offset_schemes=offset_schemes,
            support=support,
        )

    ranked = sorted(support.items(), key=lambda item: (-item[1], item[0]))
    top_offset, top_support = ranked[0]
    tied = [offset for offset, count in ranked if count == top_support]

    if len(tied) > 1:
        schemes = ", ".join(f"{offset_schemes.get(o, '?')}({o:+d})" for o in tied)
        return NumberingResult(
            scheme=None,
            offset=None,
            confidence=Confidence.LOW.value,
            evidence=f"{len(tied)} offsets are equally supported ({top_support} mutations each): {schemes}",
            outcome="ambiguous",
            candidates=candidates,
            warnings=warnings + [f"ambiguous numbering: {schemes}"],
            record_offsets=record_offsets,
            offset_schemes=offset_schemes,
            support=support,
        )

    scheme = offset_schemes.get(top_offset, f"offset{top_offset:+d}")
    explained = sum(1 for offsets in record_offsets.values() if top_offset in offsets)
    total = len(scorable)
    decidable = sum(1 for offsets in record_offsets.values() if len(offsets) == 1)
    share = top_support / decidable if decidable else 0.0
    match_rate = explained / total if total else 0.0

    # Confidence weighs two separate things, and both must hold.
    #
    # ``share`` is how decisively the winner beat the other hypotheses among the
    # mutations that could discriminate at all. ``match_rate`` is how much of
    # the group the winner actually explains. Judging on ``share`` alone treats
    # a unanimous vote from a handful of decidable mutations as strong even when
    # most of the group contradicts it - which is what a mis-resolved background
    # sequence looks like: the offset wins its small vote and fails everything
    # else. A hypothesis is only accepted as strong evidence when it explains
    # the group it was derived from.
    if top_support >= 3 and share >= 0.75 and match_rate >= 0.75:
        confidence = Confidence.HIGH
    elif top_support >= 2 and share >= 0.60 and match_rate >= 0.50:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW
        warnings.append(
            f"weak numbering evidence: only {explained} of {total} mutations match "
            f"{scheme} (offset {top_offset:+d}); coordinates are provisional"
        )

    if explained < total:
        warnings.append(
            f"{total - explained} of {total} mutations do not match "
            f"{scheme} (offset {top_offset:+d})"
        )
    if total and match_rate < 0.5:
        warnings.append(
            f"{scheme} (offset {top_offset:+d}) explains only {explained} of {total} "
            f"mutations; the article sequence may be the wrong isolate"
        )

    return NumberingResult(
        scheme=scheme,
        offset=top_offset,
        confidence=confidence.value,
        evidence=(
            f"{top_support} of {decidable} decidable mutations are uniquely explained by "
            f"{scheme} (offset {top_offset:+d}); {explained} of {total} match it"
        ),
        explained=explained,
        scorable=total,
        outcome="resolved",
        candidates=candidates,
        warnings=warnings,
        record_offsets=record_offsets,
        offset_schemes=offset_schemes,
        support=support,
    )
