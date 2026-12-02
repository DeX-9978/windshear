"""Strain-name normalisation for NCBI queries.

Paper strain names are terse and inconsistent: ``A/PR/8/34``, ``A/Texas/36/91 (H1N1)``,
``SC35``, ``DENV-1/SG/2016``. This module produces an ordered list of query variants, most specific first, so the
client can try them in turn. It is pathogen-agnostic: no lab-strain tables.

Only variants that still denote the same isolate are offered: the name as
written and the trailing year respelled. Broader terms (e.g. the bare location
token) are deliberately not generated - they match unrelated isolates and were
the primary cause of serotype mismatches in past runs.
"""

from __future__ import annotations

import re

_PAREN_SUFFIX = re.compile(r"\s*[\(\[]\s*[^)\]]*\s*[\)\]]\s*$")
_WHITESPACE = re.compile(r"\s+")

_TWO_DIGIT_YEAR = re.compile(r"^\d{2}$")
_FOUR_DIGIT_YEAR = re.compile(r"^(?:19|20)\d{2}$")

# Papers abbreviate the year ("A/Netherlands/178/95") while the sequence
# databases usually spell it out ("A/Netherlands/178/1995"), and occasionally
# the reverse. Below this pivot a two-digit year is genuinely ambiguous - "/18"
# could be 1918 or 2018 - so both centuries are offered, 2000s first, because
# modern isolates vastly outnumber 1918-1930 ones. At or above it the year can
# only be 1900s: influenza sequencing starts in the 1930s and 2031 is still in
# the future.
_CENTURY_PIVOT = 31


def _year_forms(token: str) -> list[str]:
    """Alternative spellings of a trailing year token, most likely first.

    Returns an empty list when ``token`` is not a year.
    """
    if _TWO_DIGIT_YEAR.match(token):
        value = int(token)
        if value >= _CENTURY_PIVOT:
            return [f"19{token}"]
        return [f"20{token}", f"19{token}"]
    if _FOUR_DIGIT_YEAR.match(token):
        return [token[2:]]
    return []


def clean_strain(raw: str | None) -> str:
    """Strip parenthetical subtype suffixes and collapse whitespace."""
    if not raw:
        return ""
    text = str(raw).strip()
    text = _PAREN_SUFFIX.sub("", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip(" ,;")


def strain_variants(raw: str | None) -> list[str]:
    """Ordered NCBI query variants for a strain name, most specific first."""
    cleaned = clean_strain(raw)
    if not cleaned:
        return []

    variants: list[str] = []

    def add(value: str) -> None:
        value = _WHITESPACE.sub(" ", value).strip()
        if value and value not in variants:
            variants.append(value)

    add(cleaned)

    parts = [p for p in cleaned.split("/") if p]

    # The same strain with the trailing year rewritten. A two-digit year as
    # written in a paper usually finds nothing in NCBI while the four-digit form
    # finds the isolate, and the reverse happens too. A year respelling still
    # denotes the same isolate, so it is safe to try; broader terms are not
    # generated at all because they match unrelated viruses.
    if len(parts) >= 3:
        for form in _year_forms(parts[-1]):
            add("/".join([*parts[:-1], form]))

    return variants


def variant_kind(raw: str | None, variant: str) -> str:
    """Classify a variant of ``raw`` produced by :func:`strain_variants`.

    ``exact`` is the name as written and ``year`` is the same isolate with the
    trailing year respelled. Anything else is ``loose``: a broader term that
    may well match a different isolate entirely. ``strain_variants`` no longer
    generates loose variants, but the classification is kept so callers can
    still tell a safe respelling from anything unexpected.
    """
    cleaned = clean_strain(raw)
    if not variant or not cleaned:
        return "loose"
    if variant == cleaned:
        return "exact"
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 3:
        for form in _year_forms(parts[-1]):
            if variant == "/".join([*parts[:-1], form]):
                return "year"
    return "loose"


def strain_key(raw: str | None) -> str:
    """A stable comparison key for a strain name."""
    cleaned = clean_strain(raw).upper()
    return _WHITESPACE.sub("", cleaned)
