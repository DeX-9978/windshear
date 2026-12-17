"""Subtype normalisation, independent of the pathogen.

A subtype/serotype/genotype label is reduced to its *segments*: a single
letter followed by digits, not preceded by another letter (``H1``, ``N2``,
``B3``). ``A(H1N1)pdm09`` -> ``H1N1``, ``H3N2v`` -> ``H3N2``. Labels without
such segments (``DENV-1``, ``SARS-CoV-2``, ``B``) are kept as the stripped,
upper-cased text with a label/number hyphen removed (``DENV-1`` -> ``DENV1``).
Two subtypes match when their normalised forms are equal. No organism-specific
grammar is encoded here.
"""

from __future__ import annotations

import re

_SEGMENT = re.compile(r"(?<![A-Z])[A-Z]\d+")
_LABEL_NUMBER = re.compile(r"([A-Z])[-\s]+(\d)")


def normalize_subtype(raw: str | None) -> str:
    """Return a canonical subtype token (see module docstring)."""
    if not raw:
        return ""
    text = str(raw).strip().upper()
    if not text:
        return ""
    segments = _SEGMENT.findall(text)
    if segments:
        return "".join(segments)
    return _LABEL_NUMBER.sub(r"\1\2", text)


def first_segment(raw: str | None) -> str:
    """First segment of a subtype (``H10N8`` -> ``H10``); the whole label if none."""
    normalized = normalize_subtype(raw)
    match = _SEGMENT.search(normalized)
    return match.group(0) if match else normalized


def subtype_for_protein(raw: str | None, protein: str | None = None) -> str:
    """Subtype used to select references for ``protein``.

    The same normalised subtype applies to every protein; ``protein`` is
    accepted for call-site compatibility.
    """
    return normalize_subtype(raw)
