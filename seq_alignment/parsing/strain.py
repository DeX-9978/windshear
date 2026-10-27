"""Strain-name normalisation for NCBI queries.

Paper strain names are terse and inconsistent: ``A/PR/8/34``, ``A/WSN RG/33``,
``A/Texas/36/91 (H1N1)``, ``SC35``. NCBI needs something closer to
``A/Puerto Rico/8/1934``. This module produces an ordered list of query
variants, most specific first, so the client can try them in turn.
"""

from __future__ import annotations

import re

# Lab-strain abbreviations that NCBI indexes under their full name.
LAB_STRAIN_ALIASES: dict[str, str] = {
    "PR": "Puerto Rico",
    "PR8": "Puerto Rico",
    "A/PR/8/34": "A/Puerto Rico/8/1934",
    "A/PR8/34": "A/Puerto Rico/8/1934",
    "WSN": "WSN",
    "A/WSN/33": "A/WSN/33",
    "A/WSN RG/33": "A/WSN/33",
    "A/WSN-RG/33": "A/WSN/33",
    "HK": "Hong Kong",
    "A/HK/68": "A/Hong Kong/1/1968",
    "A/NT/60/68": "A/Northern Territory/60/1968",
    "A/NT/68": "A/Northern Territory/60/1968",
    "A/UDORN/72": "A/Udorn/307/1972",
    "A/UDORN/307/72": "A/Udorn/307/1972",
    "A/BANGKOK/1/79": "A/Bangkok/1/1979",
    "A/VICTORIA/3/75": "A/Victoria/3/1975",
    "A/TEXAS/36/91": "A/Texas/36/1991",
    "A/AICHI/2/68": "A/Aichi/2/1968",
    "A/ADACHI/2/57": "A/Adachi/2/1957",
}

_PAREN_SUFFIX = re.compile(r"\s*[\(\[]\s*[^)\]]*\s*[\)\]]\s*$")
_WHITESPACE = re.compile(r"\s+")
_YEAR_TAIL = re.compile(r"^(?P<prefix>.*/)(?P<year>\d{2}|\d{4})$")


def _expand_year(year: str) -> str:
    """Expand a two-digit influenza year to four digits."""
    if len(year) == 4:
        return year
    value = int(year)
    # Influenza A human isolates start in 1918; a two-digit year >= 18 is 19xx,
    # anything lower is 20xx.
    return f"19{year}" if value >= 18 else f"20{year}"


def clean_strain(raw: str | None) -> str:
    """Strip parenthetical subtype suffixes and collapse whitespace."""
    if not raw:
        return ""
    text = str(raw).strip()
    text = _PAREN_SUFFIX.sub("", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip(" ,;")


def expand_year(strain: str) -> str:
    """Expand a trailing two-digit year in a slash-delimited strain name."""
    match = _YEAR_TAIL.match(strain)
    if not match:
        return strain
    return f"{match.group('prefix')}{_expand_year(match.group('year'))}"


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

    alias = LAB_STRAIN_ALIASES.get(cleaned.upper())
    if alias:
        add(alias)

    expanded = expand_year(cleaned)
    add(expanded)

    alias_expanded = LAB_STRAIN_ALIASES.get(expanded.upper())
    if alias_expanded:
        add(alias_expanded)

    # Drop a reassortant marker such as "WSN RG" -> "WSN".
    if " RG" in cleaned.upper():
        add(cleaned.upper().replace(" RG", ""))

    # Finally, the bare location token (e.g. "Texas" from "A/Texas/36/1991").
    parts = [p for p in expanded.split("/") if p]
    if len(parts) >= 2:
        add(parts[1])

    return variants


def strain_key(raw: str | None) -> str:
    """A stable comparison key for a strain name."""
    cleaned = clean_strain(raw).upper()
    return _WHITESPACE.sub("", cleaned)
