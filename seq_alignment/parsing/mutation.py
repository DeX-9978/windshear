"""Amino-acid code tables and mutation-string parsing.

Supports one-letter and three-letter codes, deletions, insertions, ranges,
multi-mutation strings and stop codons. Anything that is not a plain
substitution is reported as ``unsupported_notation`` with a reason, so the
pipeline can fail soft per record.
"""

from __future__ import annotations

import re

from ..models import ParsedMutation, ParseOutcome

# Three-letter and full-name codes -> one-letter code.
AMINO_ACIDS: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "ASX": "B", "GLX": "Z", "XAA": "X",
    "TER": "*", "STOP": "*",
    # Full names, occasionally written out in papers.
    "ALANINE": "A", "ARGININE": "R", "ASPARAGINE": "N", "ASPARTATE": "D",
    "ASPARTIC": "D", "CYSTEINE": "C", "GLUTAMINE": "Q", "GLUTAMATE": "E",
    "GLUTAMIC": "E", "GLYCINE": "G", "HISTIDINE": "H", "ISOLEUCINE": "I",
    "LEUCINE": "L", "LYSINE": "K", "METHIONINE": "M", "PHENYLALANINE": "F",
    "PROLINE": "P", "SERINE": "S", "THREONINE": "T", "TRYPTOPHAN": "W",
    "TYROSINE": "Y", "VALINE": "V",
}

VALID_ONE_LETTER = set("ACDEFGHIKLMNPQRSTVWYBXZUO*")

# A single substitution token: 1-3 letter code, position, 1-3 letter code.
_SUB_TOKEN = re.compile(r"^([A-Za-z]{1,3})(\d{1,5})([A-Za-z]{1,3})$")

# Deletion / insertion markers.
_DEL_TOKEN = re.compile(r"^(?:del|DEL|Del)$")
_INS_TOKEN = re.compile(r"^(?:ins|INS|Ins)$")
_DEL_RANGE = re.compile(r"^(?:del|DEL)([A-Za-z]{1,3})?(\d{1,5})(?:_([A-Za-z]{1,3})?(\d{1,5}))?$")
_INS_AFTER = re.compile(r"^(\d{1,5})_(\d{1,5})ins([A-Za-z]{1,5})$")
_INS_SIMPLE = re.compile(r"^(\d{1,5})ins([A-Za-z]{1,5})$")

# Range like "123-125" or "123..125".
_RANGE = re.compile(r"^(\d{1,5})\s*(?:-|\.\.|–|—|to)\s*(\d{1,5})$")

# Separators between multiple mutations in one string.
_MULTI_SPLIT = re.compile(r"\s*(?:[/,;+]|\band\b|\bplus\b)\s*", re.IGNORECASE)

# Frameshift / nonsense markers.
_STOP_MARKERS = ("*", "fs", "FS", "X", "stop", "STOP", "nonsense", "Ter")


def to_one_letter(code: str) -> str | None:
    """Normalise a 1- or 3-letter (or full-name) amino-acid code."""
    if not code:
        return None
    token = code.strip().upper()
    if len(token) == 1:
        return token if token in VALID_ONE_LETTER else None
    return AMINO_ACIDS.get(token)


def to_three_letter(code: str) -> str | None:
    """Convert a one-letter code to its three-letter form."""
    if not code:
        return None
    token = code.strip().upper()
    if len(token) == 3 and token in AMINO_ACIDS:
        return token
    for three, one in AMINO_ACIDS.items():
        if len(three) == 3 and one == token:
            return three
    return None


def _classify_unsupported(text: str) -> str:
    """Give a precise reason for rejecting a mutation string."""
    stripped = text.strip()
    if not stripped:
        return "empty mutation string"
    if any(marker in stripped for marker in ("*", "fs", "FS", "Ter", "stop", "STOP", "nonsense")):
        return "stop or frameshift notation is not supported"
    if _DEL_TOKEN.search(stripped) or _DEL_RANGE.match(stripped):
        return "deletion notation is not supported"
    if _INS_TOKEN.search(stripped) or _INS_AFTER.match(stripped) or _INS_SIMPLE.match(stripped):
        return "insertion notation is not supported"
    if _RANGE.match(stripped):
        return "range notation is not supported"
    if _MULTI_SPLIT.search(stripped):
        return "multi-mutation string is not supported"
    return f"unrecognised mutation notation: {stripped!r}"


def parse_mutation(text: str) -> ParseOutcome:
    """Parse a mutation string into substitutions.

    Returns a :class:`ParseOutcome`. When ``reason`` is set the string is not a
    supported substitution and ``mutations`` is empty.
    """
    outcome = ParseOutcome()
    if text is None:
        outcome.reason = "empty mutation string"
        return outcome

    raw = str(text).strip()
    if not raw:
        outcome.reason = "empty mutation string"
        return outcome

    # Reject anything that is not a single clean substitution first, so the
    # reason is precise rather than "unrecognised".
    if _MULTI_SPLIT.search(raw):
        outcome.reason = "multi-mutation string is not supported"
        return outcome
    if any(marker in raw for marker in ("*", "fs", "FS", "Ter", "stop", "STOP", "nonsense")):
        outcome.reason = "stop or frameshift notation is not supported"
        return outcome
    if _DEL_TOKEN.search(raw) or _DEL_RANGE.match(raw):
        outcome.reason = "deletion notation is not supported"
        return outcome
    if _INS_TOKEN.search(raw) or _INS_AFTER.match(raw) or _INS_SIMPLE.match(raw):
        outcome.reason = "insertion notation is not supported"
        return outcome
    if _RANGE.match(raw):
        outcome.reason = "range notation is not supported"
        return outcome

    match = _SUB_TOKEN.match(raw)
    if not match:
        outcome.reason = _classify_unsupported(raw)
        return outcome

    ref_code, position_text, mutant_code = match.groups()
    ref_aa = to_one_letter(ref_code)
    mutant_aa = to_one_letter(mutant_code)

    if ref_aa is None:
        outcome.reason = f"unrecognised reference amino acid: {ref_code!r}"
        return outcome
    if mutant_aa is None:
        outcome.reason = f"unrecognised mutant amino acid: {mutant_code!r}"
        return outcome

    position = int(position_text)
    if position < 1:
        outcome.reason = f"position must be >= 1, got {position}"
        return outcome

    if ref_aa == mutant_aa:
        outcome.warnings.append(f"synonymous substitution {raw} (reference equals mutant)")

    outcome.mutations.append(
        ParsedMutation(ref_aa=ref_aa, position=position, mutant_aa=mutant_aa, original=raw)
    )
    return outcome
