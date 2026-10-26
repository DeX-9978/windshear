"""Paper tools exposed to the navigator: list_sections, search, read_section,
get_table, read_span. All outputs carry location metadata and are size-bounded.
"""
from __future__ import annotations

import json
from typing import Any

from app.knowledge_agent.bm25 import BM25Index
from app.knowledge_agent.document import PaperDocument
from app.logging_setup import get_logger, log_preview

logger = get_logger("knowledge_agent.tools")

TOOL_NAMES = ["list_sections", "search", "read_section", "get_table", "read_span"]

_TOOL_RESULT_MAX_CHARS_DEFAULT = 4000


def _clip(obj: Any, max_chars: int) -> str:
    rendered = json.dumps(obj, ensure_ascii=False, default=str)
    if len(rendered) <= max_chars:
        return rendered
    # keep the head and mark truncation; total length stays within max_chars
    suffix = f'...[truncated {len(rendered) - max_chars + 20} chars]'
    return rendered[: max(0, max_chars - len(suffix))] + suffix


class PaperTools:
    """Tool facade over a PaperDocument with a cached BM25 index."""

    def __init__(
        self,
        document: PaperDocument,
        top_k: int = 5,
        tool_result_max_chars: int = _TOOL_RESULT_MAX_CHARS_DEFAULT,
    ):
        self.document = document
        self.top_k = top_k
        self.tool_result_max_chars = tool_result_max_chars
        self._index: BM25Index | None = None
        self.call_counts: dict[str, int] = {name: 0 for name in TOOL_NAMES}

    @property
    def index(self) -> BM25Index:
        if self._index is None:
            sections = [
                (s["section_id"], s.get("title", ""), self.document.get_section_text(s["section_id"]) or "")
                for s in self.document.list_sections()
            ]
            self._index = BM25Index(sections)
        return self._index

    # -- tool implementations ------------------------------------------------
    def list_sections(self) -> str:
        self.call_counts["list_sections"] += 1
        sections = self.document.list_sections()
        return _clip(
            {"sections": [{"section_id": s["section_id"], "title": s.get("title", "")} for s in sections]},
            self.tool_result_max_chars,
        )

    def search(self, query: str, top_k: int | None = None) -> str:
        self.call_counts["search"] += 1
        k = top_k or self.top_k
        hits = self.index.search(query, top_k=k)
        return _clip(
            {
                "query": query,
                "hits": [
                    {
                        "section_id": h.section_id,
                        "location": {"start": h.start, "end": h.end},
                        "score": h.score,
                        "text": h.text,
                    }
                    for h in hits
                ],
            },
            self.tool_result_max_chars,
        )

    def read_section(self, section_id: str) -> str:
        self.call_counts["read_section"] += 1
        text = self.document.get_section_text(section_id)
        if text is None:
            return _clip({"error": f"unknown section_id: {section_id}"}, self.tool_result_max_chars)
        return _clip(
            {"section_id": section_id, "location": {"start": 0, "end": len(text)}, "text": text},
            self.tool_result_max_chars,
        )

    def get_table(self, table_id: str) -> str:
        self.call_counts["get_table"] += 1
        table = self.document.get_table(table_id)
        if table is None:
            return _clip({"error": f"unknown table_id: {table_id}"}, self.tool_result_max_chars)
        return _clip(table, self.tool_result_max_chars)

    def read_span(self, start: int, end: int) -> str:
        self.call_counts["read_span"] += 1
        raw = self.document.raw_text()
        start = max(0, int(start))
        end = min(len(raw), int(end))
        if end <= start:
            return _clip({"error": "empty span"}, self.tool_result_max_chars)
        return _clip(
            {
                "location": {"start": start, "end": end},
                "text": raw[start:end],
            },
            self.tool_result_max_chars,
        )

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool by name with JSON-able arguments."""
        logger.debug(
            "ka tool call tool=%s args=%s",
            name,
            log_preview(arguments),
        )
        if name == "list_sections":
            return self.list_sections()
        if name == "search":
            return self.search(str(arguments.get("query", "")), arguments.get("top_k"))
        if name == "read_section":
            return self.read_section(str(arguments.get("section_id", "")))
        if name == "get_table":
            return self.get_table(str(arguments.get("table_id", "")))
        if name == "read_span":
            return self.read_span(int(arguments.get("start", 0)), int(arguments.get("end", 0)))
        logger.warning("ka tool unknown tool=%s args=%s", name, log_preview(arguments))
        raise ValueError(f"unknown tool: {name}")

    def openai_tool_specs(self) -> list[dict[str, Any]]:
        """OpenAI function-calling specs for the five tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_sections",
                    "description": "List the sections of the paper with their ids and titles.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Hybrid keyword search over the paper. Boosts exact matches for identifiers (e.g. mutation notation like N501Y).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query; include exact entity notation."},
                            "top_k": {"type": "integer", "description": "Max hits to return (default from config)."},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_section",
                    "description": "Read the full text of one section by id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"section_id": {"type": "string"}},
                        "required": ["section_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_table",
                    "description": "Read one table by id (caption and rows).",
                    "parameters": {
                        "type": "object",
                        "properties": {"table_id": {"type": "string"}},
                        "required": ["table_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_span",
                    "description": "Read a character span of the raw paper text by start/end offsets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                        },
                        "required": ["start", "end"],
                    },
                },
            },
        ]
