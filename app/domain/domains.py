from __future__ import annotations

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
    ) -> None:
        self.name = name
        self.triggers = triggers
        self.knowledge = knowledge
        self.extraction_rules = extraction_rules or []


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
        )
    return packs


def detect(text: str) -> str | None:
    """Return the best-matching domain pack name, or None below 1 trigger hit."""
    if not text:
        return None
    lowered = text.lower()
    best_name: str | None = None
    best_score = 0
    for pack in load_packs().values():
        score = sum(1 for t in pack.triggers if t and t.lower() in lowered)
        if score > best_score:
            best_name = pack.name
            best_score = score
    return best_name if best_score >= 1 else None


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
