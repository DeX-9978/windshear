"""Document layer for the Knowledge Agent.

`PaperDocument` is the protocol the agent is written against. Adapters wrap
whatever the parser produces; `FlatTextDocument` is the simple adapter for
flat text with heuristic section splitting.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, runtime_checkable

from app.logging_setup import get_logger

logger = get_logger("knowledge_agent.document")


@runtime_checkable
class PaperDocument(Protocol):
    """Interface the Knowledge Agent reads the paper through."""

    @property
    def paper_id(self) -> str: ...

    @property
    def title(self) -> str: ...

    def list_sections(self) -> list[dict[str, Any]]:
        """[{section_id, title, start, end}] with character offsets into raw text."""
        ...

    def get_section_text(self, section_id: str) -> str | None: ...

    def list_tables(self) -> list[dict[str, Any]]:
        """[{table_id, caption, section_id}]"""
        ...

    def get_table(self, table_id: str) -> dict[str, Any] | None:
        """{table_id, caption, section_id, rows: [[...]]}"""
        ...

    def list_figures(self) -> list[dict[str, Any]]:
        """[{figure_id, caption, section_id}]"""
        ...

    def raw_text(self) -> str: ...


@dataclass
class _Section:
    section_id: str
    title: str
    start: int
    end: int


_HEADING_RE = re.compile(
    r"^(?P<hash>#{1,3}\s+)?(?P<num>\d+(\.\d+)*[.)]?\s+)?(?P<title>[A-Z][A-Za-z \-/]{2,60})\s*$"
)
_COMMON_HEADINGS = {
    "abstract",
    "background",
    "introduction",
    "methods",
    "materials and methods",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "limitations",
    "acknowledgments",
    "acknowledgements",
    "funding",
    "conflicts of interest",
    "references",
    "supplementary material",
    "author contributions",
    "data availability",
}


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if stripped.startswith("#"):
        return True
    if stripped.endswith(":") and len(stripped) <= 60:
        return True
    match = _HEADING_RE.match(stripped)
    if match and match.group("num"):
        return True
    if stripped.lower().rstrip(":") in _COMMON_HEADINGS:
        return True
    return False


@dataclass
class FlatTextDocument:
    """Adapter for flat text with heuristic section splitting.

    Splits on markdown-style headings, numbered headings, common section
    titles, and `Title:` lines. Detects simple table blocks (lines with 2+
    `|` or tab-separated columns) and figure captions (`Figure N:`).
    """

    paper_id_value: str
    title_value: str = ""
    text: str = ""
    _sections: list[_Section] = field(default_factory=list, init=False)
    _tables: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _figures: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._split_sections()
        self._detect_tables_and_figures()

    # -- PaperDocument protocol ------------------------------------------
    @property
    def paper_id(self) -> str:
        return self.paper_id_value

    @property
    def title(self) -> str:
        return self.title_value

    def list_sections(self) -> list[dict[str, Any]]:
        return [
            {"section_id": s.section_id, "title": s.title, "start": s.start, "end": s.end}
            for s in self._sections
        ]

    def get_section_text(self, section_id: str) -> str | None:
        for s in self._sections:
            if s.section_id == section_id:
                return self.text[s.start : s.end]
        return None

    def list_tables(self) -> list[dict[str, Any]]:
        return [
            {
                "table_id": t["table_id"],
                "caption": t["caption"],
                "section_id": t["section_id"],
            }
            for t in self._tables.values()
        ]

    def get_table(self, table_id: str) -> dict[str, Any] | None:
        return self._tables.get(table_id)

    def list_figures(self) -> list[dict[str, Any]]:
        return list(self._figures)

    def raw_text(self) -> str:
        return self.text

    # -- internals ---------------------------------------------------------
    def _split_sections(self) -> None:
        lines = self.text.splitlines(keepends=True)
        offsets: list[int] = []
        pos = 0
        for line in lines:
            offsets.append(pos)
            pos += len(line)

        headings: list[tuple[int, str]] = []
        for i, line in enumerate(lines):
            if _is_heading(line):
                title = line.strip().rstrip(":").lstrip("#").strip()
                headings.append((offsets[i], title))

        if not headings:
            self._sections = [
                _Section("sec_0", "full_text", 0, len(self.text))
            ]
            return

        # Anything before the first heading is a preamble section.
        if headings[0][0] > 0:
            preamble = self.text[: headings[0][0]].strip()
            if preamble:
                headings.insert(0, (0, "preamble"))

        sections: list[_Section] = []
        for idx, (start, title) in enumerate(headings):
            end = headings[idx + 1][0] if idx + 1 < len(headings) else len(self.text)
            sections.append(_Section(f"sec_{idx}", title, start, end))
        self._sections = sections

    def _detect_tables_and_figures(self) -> None:
        lines = self.text.splitlines()
        offsets: list[int] = []
        pos = 0
        for line in lines:
            offsets.append(pos)
            pos += len(line) + 1

        current_table: list[str] = []
        table_start_line = 0
        table_counter = 0

        def _flush_table(end_line: int) -> None:
            nonlocal table_counter, current_table, table_start_line
            if len(current_table) >= 2:
                table_counter += 1
                table_id = f"tab_{table_counter}"
                caption = current_table[0].strip().lstrip("#").strip()
                section_id = self._section_for_offset(offsets[table_start_line])
                rows = [
                    [c.strip() for c in re.split(r"\||\t", ln.strip().strip("|"))]
                    for ln in current_table
                ]
                self._tables[table_id] = {
                    "table_id": table_id,
                    "caption": caption[:200],
                    "section_id": section_id,
                    "rows": rows,
                }
            current_table = []
            table_start_line = end_line

        for i, line in enumerate(lines):
            stripped = line.strip()
            is_row = (
                stripped.count("|") >= 2 or ("\t" in stripped and len(stripped.split("\t")) >= 2)
            ) and len(stripped) > 3
            if is_row:
                if not current_table:
                    table_start_line = i
                current_table.append(stripped)
            else:
                if current_table:
                    _flush_table(i)

        if current_table:
            _flush_table(len(lines))

        figure_re = re.compile(r"^\s*(Figure|Fig\.?)\s*(\d+)\s*[:.]\s*(.+)$", re.IGNORECASE)
        for i, line in enumerate(lines):
            match = figure_re.match(line)
            if match:
                self._figures.append(
                    {
                        "figure_id": f"fig_{match.group(2)}",
                        "caption": match.group(3).strip()[:300],
                        "section_id": self._section_for_offset(offsets[i]),
                    }
                )

    def _section_for_offset(self, offset: int) -> str:
        for s in self._sections:
            if s.start <= offset < s.end:
                return s.section_id
        return self._sections[-1].section_id if self._sections else "sec_0"


def document_from_paper(paper: Any) -> FlatTextDocument:
    """Build a FlatTextDocument from an app.models.Paper (or similar)."""
    full_text = getattr(paper, "full_text", None) or ""
    if not full_text:
        abstract = getattr(paper, "abstract", None) or ""
        full_text = abstract
    title = getattr(paper, "title", None) or ""
    paper_id = getattr(paper, "external_id", None) or getattr(paper, "pmcid", None) or "paper"
    return FlatTextDocument(paper_id_value=str(paper_id), title_value=title, text=full_text)
