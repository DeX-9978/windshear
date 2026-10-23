from __future__ import annotations

import re

from app.logging_setup import get_logger
from app.models import ExtractionContext

log = get_logger("engine.normalize")

NA_VALUES = {
    # NOTE: bare "na" is intentionally NOT here — it collides with the
    # influenza neuraminidase protein name (and similar domain values).
    # "n/a" still catches the "not applicable" placeholder.
    "n/a",
    "none",
    "null",
    "nan",
    "unknown",
    "not applicable",
    "not stated",
    "not reported",
    "not found",
    "not available",
    "-",
    "--",
    "",
}

AMINO_ACIDS = {
    "ala": "A", "arg": "R", "asn": "N", "asp": "D", "cys": "C", "gln": "Q",
    "glu": "E", "gly": "G", "his": "H", "ile": "I", "leu": "L", "lys": "K",
    "met": "M", "phe": "F", "pro": "P", "ser": "S", "thr": "T", "trp": "W",
    "tyr": "Y", "val": "V",
    "alanine": "A", "arginine": "R", "asparagine": "N", "aspartic acid": "D",
    "cysteine": "C", "glutamine": "Q", "glutamic acid": "E", "glycine": "G",
    "histidine": "H", "isoleucine": "I", "leucine": "L", "lysine": "K",
    "methionine": "M", "phenylalanine": "F", "proline": "P", "serine": "S",
    "threonine": "T", "tryptophan": "W", "tyrosine": "Y", "valine": "V",
}

_MUT_TOKEN = re.compile(r"([A-Za-z]{1,3})(\d{1,5})([A-Za-z]{1,3})")
_MUT_EXACT = re.compile(r"^[A-Za-z]{1,3}\d{1,5}[A-Za-z]{1,3}$")
_COMBINATION_SPLIT_RE = re.compile(r"\s*[/,;]\s*|\s+and\s+")


def _collapse_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _is_na(value: str) -> bool:
    return value.strip().lower() in NA_VALUES


def _normalize_mutation(value: str) -> str | None:
    """Return a normalized mutation string, or None if the value isn't mutation-shaped.

    Handles bare mutations (E327G), three-letter forms (Glu327Gly) and
    separator-terminated prefixes (p.E327G, HA E327G, HA-E327G).
    """
    stripped = value.strip()
    match = _MUT_TOKEN.search(stripped)
    if not match:
        return None
    prefix = stripped[: match.start()]
    suffix = stripped[match.end() :].strip()
    if suffix:
        return None
    if prefix and re.search(r"[A-Za-z0-9]$", prefix):
        # a prefix must end with a separator (e.g. "p.", "HA ", "HA-") unless the
        # mutation token covers the whole value
        if not _MUT_EXACT.match(stripped):
            return None
    ref, pos, mut = match.group(1), match.group(2), match.group(3)
    ref_code = ref.upper() if len(ref) == 1 else AMINO_ACIDS.get(ref.lower())
    mut_code = mut.upper() if len(mut) == 1 else AMINO_ACIDS.get(mut.lower())
    if ref_code is None or mut_code is None:
        return None
    return f"{ref_code}{pos}{mut_code}"


def _is_combination(value: str) -> bool:
    parts = _COMBINATION_SPLIT_RE.split(value.strip())
    if len(parts) < 2:
        return False
    return all(_MUT_EXACT.match(p.strip()) for p in parts)


def normalize_value(value, multi_record: bool):
    """Normalize one field value.

    Returns (value, extra_values): extra_values is a list of additional
    substitution values when a combination mutation was split (multi-record only).
    """
    if value is None:
        return None, None
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    if not isinstance(value, str):
        return value, None
    collapsed = _collapse_whitespace(value)
    if _is_na(collapsed):
        return None, None
    if multi_record and _is_combination(collapsed):
        parts = [p.strip() for p in _COMBINATION_SPLIT_RE.split(collapsed) if p.strip()]
        normalized_parts = []
        for part in parts:
            mut = _normalize_mutation(part)
            normalized_parts.append(mut if mut is not None else part)
        return normalized_parts[0], normalized_parts[1:]
    mutation = _normalize_mutation(collapsed)
    if mutation:
        return mutation, None
    if collapsed.lower() in AMINO_ACIDS:
        return AMINO_ACIDS[collapsed.lower()], None
    return collapsed, None


def normalize_records(records: list[dict], context: ExtractionContext) -> list[dict]:
    """Deterministic cleanup — runs SECOND, only on records that passed verification."""
    from app.engine.extract import _identity_key

    identity_fields = context.identity_field_names()
    normalized: list[dict] = []
    seen_identity: set[str] = set()

    for record in records:
        if not isinstance(record, dict):
            continue
        cleaned: dict = {}
        extra_values: list = []
        split_key: str | None = None
        for key, value in record.items():
            if isinstance(value, str):
                new_value, extra = normalize_value(value, context.multi_record)
                if extra is not None:
                    split_key = key
                    extra_values = extra
                value = new_value
            elif value is None or isinstance(value, (int, float, bool)):
                pass
            else:
                value = str(value)
            cleaned[key] = value

        candidates = [cleaned]
        if split_key is not None and extra_values:
            for extra_value in extra_values:
                clone = dict(cleaned)
                clone[split_key] = extra_value
                candidates.append(clone)

        for candidate in candidates:
            identity = _identity_key(candidate, identity_fields)
            if identity is not None:
                key = identity.lower()
                if key in seen_identity:
                    continue
                seen_identity.add(key)
            normalized.append(candidate)
    if len(normalized) != len(records):
        log.info(
            "normalization %d -> %d records (deduped/split, identity=%s)",
            len(records),
            len(normalized),
            "+".join(identity_fields),
        )
    else:
        log.debug("normalization kept all %d records", len(normalized))
    return normalized
