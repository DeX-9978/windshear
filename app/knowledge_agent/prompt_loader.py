"""Prompt loader for the Knowledge Agent.

Loads plain-text prompt files with `{{name}}` placeholders (replace-based, NOT
str.format, so JSON braces in prompts need no escaping). Lines starting with
`#` are treated as header comments and stripped before rendering.

Fail-fast rules:
- missing prompt file -> PromptNotFoundError
- unknown placeholder in the template -> UnknownPlaceholderError
- required placeholder not supplied -> MissingPlaceholderError

Every render logs the prompt file name and a sha256 content hash for
reproducibility.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from app.logging_setup import get_logger

logger = get_logger("knowledge_agent.prompts")

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class PromptError(Exception):
    pass


class PromptNotFoundError(PromptError):
    pass


class UnknownPlaceholderError(PromptError):
    pass


class MissingPlaceholderError(PromptError):
    pass


class PromptTemplate:
    """A loaded prompt template with header comments stripped."""

    def __init__(self, name: str, text: str, path: Path):
        self.name = name
        self.path = path
        self.sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.placeholders = sorted(set(_PLACEHOLDER_RE.findall(text)))
        lines = text.splitlines()
        body_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
        self.body = "\n".join(body_lines).strip()

    def render(self, **values: object) -> str:
        supplied = set(values.keys())
        unknown = [p for p in self.placeholders if p not in supplied]
        if unknown:
            raise MissingPlaceholderError(
                f"prompt '{self.name}' requires placeholder(s) {unknown} not supplied"
            )
        extra = supplied - set(self.placeholders)
        if extra:
            raise UnknownPlaceholderError(
                f"prompt '{self.name}' does not use placeholder(s) {sorted(extra)}"
            )

        def _sub(match: re.Match) -> str:
            key = match.group(1)
            value = values[key]
            if isinstance(value, str):
                return value
            try:
                return json.dumps(value, ensure_ascii=False, indent=2, default=str)
            except TypeError:
                return str(value)

        return _PLACEHOLDER_RE.sub(_sub, self.body)


class PromptLibrary:
    """Loads and caches prompt templates from a directory."""

    def __init__(self, prompts_dir: str | Path):
        self.prompts_dir = Path(prompts_dir)
        self._cache: dict[str, PromptTemplate] = {}

    def get(self, name: str) -> PromptTemplate:
        if name in self._cache:
            return self._cache[name]
        path = self.prompts_dir / f"{name}.txt"
        if not path.is_file():
            raise PromptNotFoundError(
                f"prompt file not found: {path} (set KA_PROMPTS_DIR to override)"
            )
        template = PromptTemplate(name, path.read_text(encoding="utf-8"), path)
        self._cache[name] = template
        logger.info(
            "prompt_loaded name=%s path=%s sha256=%s placeholders=%s",
            name,
            path,
            template.sha256[:12],
            template.placeholders,
        )
        return template

    def render(self, name: str, /, **values: object) -> str:
        template = self.get(name)
        rendered = template.render(**values)
        logger.info(
            "prompt_rendered name=%s sha256=%s chars=%d",
            name,
            template.sha256[:12],
            len(rendered),
        )
        return rendered
