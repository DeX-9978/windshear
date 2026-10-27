"""Subtype normalisation.

Papers write subtypes as ``H1N1``, ``A(H1N1)``, ``A(H1N1)pdm09``, ``B``,
``H4N2`` and so on. HA needs the H number, NA needs the N number, and the
internal proteins only need the type (A or B).
"""

from __future__ import annotations

import re

_TYPE_A = re.compile(r"\bA\s*\(\s*H(\d{1,2})\s*N(\d{1,2})\s*\)", re.IGNORECASE)
_HN = re.compile(r"\bH(\d{1,2})\s*N(\d{1,2})\b", re.IGNORECASE)
_HN_VARIANT = re.compile(r"\bH(\d{1,2})\s*N(\d{1,2})\s*[Vv]\b", re.IGNORECASE)
_H_ONLY = re.compile(r"\bH(\d{1,2})\b", re.IGNORECASE)
_N_ONLY = re.compile(r"\bN(\d{1,2})\b", re.IGNORECASE)
_TYPE_B = re.compile(r"\bB\b", re.IGNORECASE)

# Proteins that live on the HA or NA segment.
HA_PROTEINS = frozenset({"HA", "HA1", "HA2", "HEMAGGLUTININ"})
NA_PROTEINS = frozenset({"NA", "NEURAMINIDASE"})


def normalize_subtype(raw: str | None) -> str:
    """Return a canonical subtype token.

    ``A(H1N1)`` -> ``H1N1``; ``H1N1pdm09`` -> ``H1N1``; ``H3N2v`` -> ``H3N2``;
    ``B`` and ``B / H0N0`` -> ``B``; unknown input is returned upper-cased and
    stripped.
    """
    if not raw:
        return ""
    text = str(raw).strip()
    if not text:
        return ""

    match = _TYPE_A.search(text)
    if match:
        return _canonical_hn(match.group(1), match.group(2))

    match = _HN_VARIANT.search(text)
    if match:
        return _canonical_hn(match.group(1), match.group(2))

    match = _HN.search(text)
    if match:
        return _canonical_hn(match.group(1), match.group(2))

    if _TYPE_B.search(text) and not _H_ONLY.search(text):
        return "B"

    return text.upper()


def _canonical_hn(h: str, n: str) -> str:
    """Build ``H{h}N{n}``; ``H0N0`` is the influenza B placeholder."""
    if h == "0" and n == "0":
        return "B"
    return f"H{h}N{n}"


def subtype_parts(raw: str | None) -> tuple[str | None, str | None]:
    """Split a subtype into ``(h_number, n_number)``.

    Returns ``(None, None)`` for influenza B or unparseable input.
    """
    canonical = normalize_subtype(raw)
    match = _HN.search(canonical)
    if match:
        return f"H{match.group(1)}", f"N{match.group(2)}"
    return None, None


def subtype_for_protein(raw: str | None, protein: str | None) -> str:
    """Return the subtype component relevant to a protein.

    HA -> ``H3``; NA -> ``N2``; internal proteins -> ``A`` or ``B``.
    """
    protein_token = (protein or "").strip().upper()
    canonical = normalize_subtype(raw)

    if protein_token in HA_PROTEINS:
        h, _ = subtype_parts(canonical)
        return h or canonical
    if protein_token in NA_PROTEINS:
        _, n = subtype_parts(canonical)
        return n or canonical

    if canonical == "B":
        return "B"
    if canonical:
        return "A"
    return ""


def is_influenza_b(raw: str | None) -> bool:
    return normalize_subtype(raw) == "B"
