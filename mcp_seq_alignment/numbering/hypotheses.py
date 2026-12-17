"""Candidate numbering hypotheses.

A hypothesis is an integer offset applied to the paper's position to index the
background sequence. The offset is what distinguishes "Met1 = 1 including the
signal peptide" from "mature numbering with the signal peptide removed".
"""

from __future__ import annotations

import re

from ..models import NumberingHypothesis

_HINT_OFFSET = re.compile(r"offset\s*=\s*([+-]?\d+)", re.IGNORECASE)
_HINT_SCHEME = re.compile(r"scheme\s*=\s*([a-z_]+)", re.IGNORECASE)
_HINT_BARE_INT = re.compile(r"^[+-]?\d+$")

SCHEME_DESCRIPTIONS: dict[str, str] = {
    "sequential": "sequential numbering including the signal peptide (Met1 = 1)",
    "mature": "mature numbering with the signal peptide removed",
    "hint": "explicit numbering hint from the dataset",
}


def parse_hint(hint: str | None) -> NumberingHypothesis | None:
    """Turn a ``numbering_hint`` string into a hypothesis.

    Accepted forms: ``offset=+1``, ``scheme=mature``, ``+1``, ``-1``.
    """
    if not hint:
        return None
    text = str(hint).strip()
    if not text:
        return None

    match = _HINT_OFFSET.search(text)
    if match:
        offset = int(match.group(1))
        return NumberingHypothesis(scheme="hint", offset=offset, description=f"hint offset {offset:+d}")

    match = _HINT_SCHEME.search(text)
    if match:
        scheme = match.group(1).lower()
        return NumberingHypothesis(
            scheme="hint",
            offset=0,
            description=f"hint scheme {scheme}",
        )

    if _HINT_BARE_INT.match(text):
        offset = int(text)
        return NumberingHypothesis(scheme="hint", offset=offset, description=f"hint offset {offset:+d}")

    return None


def generate_hypotheses(signal_peptide: int, hint: str | None = None) -> list[NumberingHypothesis]:
    """Build the ordered, de-duplicated hypothesis list for a protein.

    ``signal_peptide`` is the deterministic signal peptide length for the
    reference. Only two schemes are considered: ``sequential`` (offset 0) and
    ``mature`` (offset = signal peptide length). Arbitrary ±1 offsets are not
    generated - they had no biological basis and produced spurious ambiguity.
    For proteins without a cleaved signal peptide the offset is 0, which
    collapses ``sequential`` and ``mature`` into a single hypothesis.
    """
    sp = max(0, int(signal_peptide))

    raw: list[NumberingHypothesis] = [
        NumberingHypothesis("sequential", 0, SCHEME_DESCRIPTIONS["sequential"]),
        NumberingHypothesis("mature", sp, SCHEME_DESCRIPTIONS["mature"]),
    ]

    hint_hypothesis = parse_hint(hint)
    if hint_hypothesis is not None:
        raw.insert(0, hint_hypothesis)

    seen: set[int] = set()
    unique: list[NumberingHypothesis] = []
    for hypothesis in raw:
        if hypothesis.offset in seen:
            continue
        seen.add(hypothesis.offset)
        unique.append(hypothesis)
    return unique
