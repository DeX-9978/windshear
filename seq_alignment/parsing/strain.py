"""Strain-name normalisation for NCBI queries.

Paper strain names are terse and inconsistent: ``A/PR/8/34``, ``A/Texas/36/91 (H1N1)``,
``SC35``, ``DENV-1/SG/2016``. This module produces an ordered list of query variants, most specific first, so the
client can try them in turn. It is pathogen-agnostic: no lab-strain tables.
"""

from __future__ import annotations

import re

_PAREN_SUFFIX = re.compile(r"\s*[\(\[]\s*[^)\]]*\s*[\)\]]\s*$")
_WHITESPACE = re.compile(r"\s+")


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

    # The bare location token (e.g. "Texas" from "A/Texas/36/1991"). Skip purely
    # numeric tokens (years/ids) which are useless as search terms.
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 2 and not parts[1].isdigit():
        add(parts[1])

    return variants


def strain_key(raw: str | None) -> str:
    """A stable comparison key for a strain name."""
    cleaned = clean_strain(raw).upper()
    return _WHITESPACE.sub("", cleaned)
