from __future__ import annotations

import re
import unicodedata

from app.logging_setup import get_logger

log = get_logger("engine.verify")

MUTATION_RE = re.compile(r"^[A-Za-z]\d+[A-Za-z]$")

_HYPHEN_VARIANTS = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\-]+")


def loose_normalize(value: str) -> str:
    """NFKC fold, strip whitespace/hyphen variants/soft hyphen, case-insensitive."""
    text = unicodedata.normalize("NFKC", value)
    text = text.replace("\u00ad", "")
    text = _HYPHEN_VARIANTS.sub("", text)
    text = re.sub(r"\s+", "", text)
    return text.lower()


def _is_mutation(value: str) -> bool:
    return bool(MUTATION_RE.match(value.strip()))


def _mutation_position(value: str) -> str | None:
    match = re.search(r"\d+", value)
    return match.group(0) if match else None


def _position_in_text(position: str, text: str) -> bool:
    return re.search(rf"(?<!\d){re.escape(position)}(?!\d)", text) is not None


def verify_record(record: dict, full_text: str, first_field: str) -> str | None:
    """Return a drop reason for the record, or None if it passes."""
    value = record.get(first_field)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return f"empty {first_field!r} value"
    stripped = value.strip()
    if _is_mutation(stripped):
        position = _mutation_position(stripped)
        if position and re.search(rf"(?<!\d){re.escape(position)}(?!\d)", full_text):
            return None
        return f"mutation position {position} not found in source text"
    needle = loose_normalize(stripped)
    if not needle:
        return None
    if loose_normalize(full_text).find(needle) != -1:
        return None
    return f"value {value!r} not found verbatim in source text"


def verify_records(
    records: list[dict],
    full_text: str,
    first_field: str,
) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Anti-hallucination floor: runs FIRST, on raw extracted values.

    Returns (kept_records, dropped_records_with_reasons).
    """
    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []
    for record in records:
        if not isinstance(record, dict):
            dropped.append(({"_raw": str(record)}, "record is not a JSON object"))
            continue
        reason = verify_record(record, full_text, first_field)
        if reason is None:
            kept.append(record)
        else:
            dropped.append((record, reason))
    if dropped:
        log.warning(
            "verification dropped %d/%d records (field=%s); first reasons: %s",
            len(dropped),
            len(records),
            first_field,
            [reason for _, reason in dropped[:5]],
        )
    else:
        log.info("verification passed all %d records (field=%s)", len(kept), first_field)
    return kept, dropped
