"""Deterministic post-processors that a domain pack can switch on.

A post-processor fills fields from other fields by rule, so the assignment is
testable and cannot be misremembered by a model. The engine knows nothing about
any domain: the pack names the processors and says which field plays which role.

``residue_pair_by_direction`` assigns a substitution's two residues to a neutral
slot and a negative slot. The reference residue is neutral and the mutant residue
is negative when the substitution has a negative effect, or no effect. The slots
swap when the effect is positive, meaning beneficial or reducing a negative
impact. The direction itself is a judgement, so the extraction model supplies it
as an ``effect_direction`` label; only the assignment is code.
"""

from __future__ import annotations

import re
from typing import Callable

from app.domain.domains import get_post_processors
from app.logging_setup import get_logger

log = get_logger("agent.derive")

DIRECTIONS = ("negative", "positive", "neutral", "unknown")
_SUBSTITUTION = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")

# Field roles each processor needs the pack to map onto real field names.
REQUIRED_ROLES: dict[str, tuple[str, ...]] = {
    "residue_pair_by_direction": ("mutation", "neutral_residue", "negative_residue"),
}


def _normalise_direction(record: dict) -> str | None:
    """Move the model's ``effect_direction`` label to a private key and validate it."""
    raw = record.pop("effect_direction", None)
    if isinstance(raw, str) and raw.strip().lower() in DIRECTIONS:
        record["_effect_direction"] = raw.strip().lower()
    direction = record.get("_effect_direction")
    return direction if direction in DIRECTIONS else None


def residue_pair_by_direction(records: list[dict], fields: dict[str, str], overwrite: bool) -> int:
    """Assign Neutral/Negative residues from the mutation and its effect direction.

    ``overwrite`` is true right after extraction, when the label is authoritative over
    whatever letters the model also wrote. Afterwards it is false: a value set
    explicitly by a repair is kept, but a field a critique cleared is filled again,
    so a critique cannot undo a rule.
    """
    neutral_field, negative_field = fields["neutral_residue"], fields["negative_residue"]
    changed = 0
    for record in records:
        direction = _normalise_direction(record)
        if direction is None:
            continue
        match = _SUBSTITUTION.match(str(record.get(fields["mutation"]) or "").strip())
        if not match:
            continue  # a combination or a non-substitution has no single residue pair
        ref, mut = match.group(1), match.group(3)
        if direction in ("negative", "neutral"):
            pair = (ref, mut)
        elif direction == "positive":
            pair = (mut, ref)
        else:
            pair = (None, None)  # the article states no direction, so no pair is claimed
        for field, value in ((neutral_field, pair[0]), (negative_field, pair[1])):
            current = record.get(field)
            if overwrite or current in (None, ""):
                if current != value:
                    changed += 1
                record[field] = value
        record["_aa_basis"] = f"direction={direction}: neutral={pair[0]} negative={pair[1]}"
    return changed


PROCESSORS: dict[str, Callable[[list[dict], dict[str, str], bool], int]] = {
    "residue_pair_by_direction": residue_pair_by_direction,
}


def resolve_post_processors(context, domain: str | None) -> list[dict]:
    """Match the pack's processors and field roles to this run's actual fields.

    A processor whose roles cannot all be matched is skipped, so a caller that
    names its fields differently simply gets no derivation instead of an error.
    """
    names, role_patterns = get_post_processors(domain)
    resolved: list[dict] = []
    for name in names:
        if name not in PROCESSORS:
            log.warning("domain pack names unknown post-processor %r", name)
            continue
        mapping: dict[str, str] = {}
        for role in REQUIRED_ROLES[name]:
            for field in context.fields:
                if any(_matches(field.name, p) for p in role_patterns.get(role, [])):
                    mapping[role] = field.name
                    break
        if len(mapping) == len(REQUIRED_ROLES[name]):
            resolved.append({"name": name, "fields": mapping})
        else:
            missing = sorted(set(REQUIRED_ROLES[name]) - set(mapping))
            log.info("post-processor %s skipped: no field for roles %s", name, missing)
    return resolved


def _matches(name: str, pattern: str) -> bool:
    try:
        return re.search(pattern, name) is not None
    except re.error:
        return False  # a bad pack pattern must not break a run


def apply_post_processors(records: list[dict], context, overwrite: bool) -> int:
    """Run the processors resolved for this run; a no-op when none were resolved."""
    changed = 0
    for config in getattr(context, "_domain_post_processors", None) or []:
        changed += PROCESSORS[config["name"]](records, config["fields"], overwrite)
    return changed
