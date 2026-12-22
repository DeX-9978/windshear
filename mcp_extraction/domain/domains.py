from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

PACKS_DIR = Path(__file__).resolve().parent / "packs"

DOMAIN_HEADER = (
    "\n\nDOMAIN BACKGROUND (context to interpret the paper correctly; "
    "do not extract facts from this section):\n{knowledge}\n"
)


class DomainPack:
    def __init__(
        self,
        name: str,
        triggers: list[str],
        knowledge: str,
        extraction_rules: list[str] | None = None,
        identity_roles: list[dict] | None = None,
        post_processors: list[str] | None = None,
        field_roles: dict[str, list[str]] | None = None,
        glossary_roles: list[str] | None = None,
        glossary_field_patterns: dict[str, list[str]] | None = None,
        field_specs: dict[str, dict] | None = None,
        table_row_patterns: list[str] | None = None,
    ) -> None:
        self.name = name
        self.triggers = triggers
        self.knowledge = knowledge
        self.extraction_rules = extraction_rules or []
        # Ordered identity roles, each {"role": str, "field_patterns": [regex]}.
        self.identity_roles = identity_roles or []
        # Deterministic post-processors to run, and the field-name patterns that say
        # which of the caller's fields plays each role they need.
        self.post_processors = post_processors or []
        self.field_roles = field_roles or {}
        # Role names whose field values often appear abbreviated in papers, plus any
        # field patterns declared directly on a glossary role (these win over the
        # identity_roles derivation so the two lists cannot silently diverge).
        self.glossary_roles: list[str] = glossary_roles or []
        self.glossary_field_patterns: dict[str, list[str]] = glossary_field_patterns or {}
        # Per-field validation specs: {field_name: {pattern?: str, enum?: list[str]}}.
        self.field_specs: dict[str, dict] = field_specs or {}
        # Regexes for table-row detection (passed to rolling_chunks).
        self.table_row_patterns: list[str] = table_row_patterns or []


@lru_cache(maxsize=1)
def load_packs() -> dict[str, DomainPack]:
    packs: dict[str, DomainPack] = {}
    if not PACKS_DIR.exists():
        return packs
    for path in sorted(PACKS_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not data.get("name"):
            continue
        packs[str(data["name"])] = DomainPack(
            name=str(data["name"]),
            triggers=[str(t) for t in (data.get("triggers") or [])],
            knowledge=str(data.get("domain_knowledge") or ""),
            extraction_rules=[str(r) for r in (data.get("extraction_rules") or [])],
            identity_roles=[
                {
                    "role": str(r.get("role") or ""),
                    "field_patterns": [str(x) for x in (r.get("field_patterns") or [])],
                }
                for r in (data.get("identity_roles") or [])
                if isinstance(r, dict)
            ],
            post_processors=[str(x) for x in (data.get("post_processors") or [])],
            field_roles={
                str(role): [str(x) for x in (patterns or [])]
                for role, patterns in (data.get("field_roles") or {}).items()
            },
            glossary_roles=[
                str(entry.get("role") if isinstance(entry, dict) else entry)
                for entry in (data.get("glossary_roles") or [])
            ],
            glossary_field_patterns={
                str(role): [str(x) for x in (entry.get("field_patterns") or [])]
                for entry in (data.get("glossary_roles") or [])
                if isinstance(entry, dict)
                for role in [str(entry.get("role") or "")]
                if role
            },
            field_specs={
                str(spec["name"]): {
                    k: v for k, v in spec.items() if k != "name"
                }
                for spec in (data.get("field_specs") or [])
                if isinstance(spec, dict) and spec.get("name")
            },
            table_row_patterns=[str(p) for p in (data.get("table_row_patterns") or [])],
        )
    return packs


_FALLBACK_PACK = "virology_general"


def detect(text: str) -> str | None:
    """Return the best-matching domain pack name, or None below 1 trigger hit.

    virology_general is treated as a fallback: it is only selected when no
    other pack reaches a score of at least 1.
    """
    if not text:
        return None
    lowered = text.lower()
    best_name: str | None = None
    best_score = 0
    fallback_score = 0
    for pack in load_packs().values():
        score = sum(1 for t in pack.triggers if t and t.lower() in lowered)
        if pack.name == _FALLBACK_PACK:
            fallback_score = score
            continue
        if score > best_score:
            best_name = pack.name
            best_score = score
    if best_score >= 1:
        return best_name
    return _FALLBACK_PACK if fallback_score >= 1 else None


def get_knowledge(name: str | None) -> str | None:
    if not name:
        return None
    pack = load_packs().get(name)
    return pack.knowledge if pack and pack.knowledge else None


def get_extraction_rules(name: str | None) -> list[str]:
    if not name:
        return []
    pack = load_packs().get(name)
    return list(pack.extraction_rules) if pack else []


def domain_block(knowledge: str | None) -> str:
    if not knowledge:
        return ""
    return DOMAIN_HEADER.format(knowledge=knowledge)


def extraction_rules_block(rules: list[str] | None) -> str:
    if not rules:
        return ""
    body = "\n".join(f"- {r}" for r in rules)
    return (
        "\n\nEXTRACTION RULES (how to map this domain's conventions onto the fields; "
        "follow these when the text is ambiguous):\n" + body + "\n"
    )


def resolve_identity_fields(context, domain: str | None) -> tuple[list[str], str]:
    """Decide which fields make one record distinct, and say where that came from.

    Tiers, first match wins: ``explicit`` (the caller's ``identity_fields`` list),
    ``flag`` (fields marked ``identity=True``), ``pack`` (the domain pack's identity
    roles matched against field names), then ``default`` (the first field). The
    default is the one that merges records differing only in other fields, so the
    caller should treat it as a warning.
    """
    if getattr(context, "identity_fields", None):
        return list(context.identity_fields), "explicit"
    flagged = [f.name for f in context.fields if getattr(f, "identity", False)]
    if flagged:
        return flagged, "flag"
    pack = load_packs().get(domain) if domain else None
    if pack and pack.identity_roles:
        matched: list[str] = []
        for role in pack.identity_roles:
            for field in context.fields:
                if field.name in matched:
                    continue
                if _field_matches(field.name, role["field_patterns"]):
                    matched.append(field.name)
                    break
        if matched:
            return matched, "pack"
    return [context.fields[0].name], "default"


def _field_matches(name: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        try:
            if re.search(pattern, name):
                return True
        except re.error:
            continue  # a bad pack pattern must not break a run
    return False


def get_post_processors(name: str | None) -> tuple[list[str], dict[str, list[str]]]:
    """The pack's post-processor names and its field-role patterns."""
    pack = load_packs().get(name) if name else None
    if pack is None:
        return [], {}
    return list(pack.post_processors), dict(pack.field_roles)


def get_field_specs(name: str | None) -> dict[str, dict]:
    """Per-field validation specs from the domain pack: {field_name: {pattern?, enum?}}."""
    pack = load_packs().get(name) if name else None
    return dict(pack.field_specs) if pack else {}


def get_table_row_patterns(name: str | None) -> list[str]:
    """Regex patterns for table-row detection, used by rolling_chunks."""
    pack = load_packs().get(name) if name else None
    return list(pack.table_row_patterns) if pack else []


def get_glossary_config(name: str | None) -> tuple[list[str], dict[str, list[str]]]:
    """Return (glossary_role_names, {role: [field_patterns]}).

    A glossary role's field patterns come from, in order:
    1. ``field_patterns`` declared directly on the role in the YAML
       (``glossary_roles: [{role: subtype, field_patterns: [...]}]``);
    2. the matching ``identity_roles`` entry, when the role name lines up;
    3. the role name itself as a literal field-name pattern, so a declared
       role can never be silently dropped just because no pattern matched.
    """
    pack = load_packs().get(name) if name else None
    if pack is None or not pack.glossary_roles:
        return [], {}
    identity_patterns = {
        role_def.get("role", ""): list(role_def.get("field_patterns") or [])
        for role_def in pack.identity_roles
    }
    role_patterns: dict[str, list[str]] = {}
    for role in pack.glossary_roles:
        patterns = pack.glossary_field_patterns.get(role) or identity_patterns.get(role) or [role]
        role_patterns[role] = patterns
    return list(pack.glossary_roles), role_patterns
