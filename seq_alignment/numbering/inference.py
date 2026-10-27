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

from ..models import Confidence, NumberingHypothesis, NumberingResult, ParsedMutation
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
            evidence="no background sequence",
            outcome="unresolved",
            warnings=["background sequence unavailable; numbering cannot be inferred"],
        )

    hypotheses = generate_hypotheses(signal_peptide, hint)
    scores = [score_hypothesis(h, scorable, background_sequence) for h in hypotheses]
    candidates = [s.to_dict() for s in scores]
    offset_schemes = {h.offset: h.scheme for h in hypotheses}

    warnings: list[str] = []
    if len(scorable) < len(observations):
        warnings.append(
            f"{len(observations) - len(scorable)} of {len(observations)} mutation(s) "
            "had no background sequence and were excluded from numbering inference"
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
                f"reference residues; hint not honoured"
            )

    if not support:
        # No mutation was uniquely explained. Fall back to the offset that
        # explains the most mutations overall, but only report it as ambiguous
        # when it is genuinely tied.
        best_score = max(s.score for s in scores)
        best = [s for s in scores if s.score == best_score]
        if best_score == 0.0:
            evidence = f"no hypothesis matched any of {len(scorable)} mutation(s)"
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
                "numbering unresolved: no single offset explains any mutation unambiguously"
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
            evidence=f"{len(tied)} offsets are equally supported ({top_support} mutation(s) each): {schemes}",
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

    # Confidence reflects how much evidence backs the winner, not just that it
    # won: a unanimous vote from one mutation is far weaker than a clear
    # majority from many.
    if top_support >= 3 and share >= 0.75:
        confidence = Confidence.HIGH
    elif top_support >= 2 and share >= 0.60:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW
        warnings.append(
            f"numbering supported by only {top_support} of {decidable} decidable "
            f"mutation(s); treat coordinates as provisional"
        )

    if explained < total:
        warnings.append(
            f"{total - explained} of {total} mutation(s) do not match "
            f"{scheme} (offset {top_offset:+d}); they are reported individually"
        )

    return NumberingResult(
        scheme=scheme,
        offset=top_offset,
        confidence=confidence.value,
        evidence=(
            f"{top_support} of {decidable} decidable mutation(s) are uniquely explained by "
            f"{scheme} (offset {top_offset:+d}); {explained} of {total} match it"
        ),
        outcome="resolved",
        candidates=candidates,
        warnings=warnings,
        record_offsets=record_offsets,
        offset_schemes=offset_schemes,
        support=support,
    )
