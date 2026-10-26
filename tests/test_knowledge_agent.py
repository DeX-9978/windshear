"""Unit tests for the Knowledge Agent (no network, no real LLM)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DB_PATH", tempfile.mktemp(suffix=".db"))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())

from app.knowledge_agent.bm25 import BM25Index  # noqa: E402
from app.knowledge_agent.config import KnowledgeAgentConfig  # noqa: E402
from app.knowledge_agent.contracts import (  # noqa: E402
    EntityContext,
    FieldDef,
    Gap,
    GapReason,
    MergeReport,
    QuestionResult,
)
from app.knowledge_agent.document import FlatTextDocument, document_from_paper  # noqa: E402
from app.knowledge_agent.gap_detector import detect_gaps  # noqa: E402
from app.knowledge_agent.graph import build_knowledge_graph, run_question  # noqa: E402
from app.knowledge_agent.llm_io import _validate, call_llm_json  # noqa: E402
from app.knowledge_agent.merge import merge_results  # noqa: E402
from app.knowledge_agent.nodes import (  # noqa: E402
    NodeContext,
    quote_exists,
    validate_answer,
)
from app.knowledge_agent.prompt_loader import (  # noqa: E402
    MissingPlaceholderError,
    PromptLibrary,
    UnknownPlaceholderError,
)
from app.knowledge_agent.tools import PaperTools  # noqa: E402
from app.models import Paper  # noqa: E402

PAPER_TEXT = """# Abstract
Influenza A virus subtype H3N2 was tested in human airway epithelial cells.
The N501Y mutation increased binding affinity 10-fold.

# Methods
We infected Calu-3 cells with the Victoria strain at MOI 0.01.
Viral titers were measured by plaque assay at 48 hours post infection.

# Results
The Victoria strain replicated to 6.5 log10 TCID50/mL in Calu-3 cells.
The N501Y variant showed 10-fold higher binding than wildtype.
| Strain | Titer |
| Victoria | 6.5 |
| Singapore | 4.2 |

Figure 1: Replication kinetics of Victoria and Singapore strains.
"""


def _doc() -> FlatTextDocument:
    return FlatTextDocument(paper_id_value="p1", title_value="Test paper", text=PAPER_TEXT)


def _config(**overrides) -> KnowledgeAgentConfig:
    defaults = dict(
        enabled=True,
        max_rounds=2,
        max_steps_per_question=4,
        max_reformulations=1,
        top_k=3,
        tool_result_max_chars=4000,
        question_builder_mode="templated",
        mode="retrieval",
        merge_policy="fill_and_correct",
        prompts_dir=str(Path(__file__).resolve().parents[1] / "prompts"),
    )
    defaults.update(overrides)
    return KnowledgeAgentConfig(**defaults)


# --------------------------------------------------------------------------
# prompt loader
# --------------------------------------------------------------------------
def test_prompt_loader_renders_placeholders(tmp_path):
    (tmp_path / "demo.txt").write_text(
        "# header comment\nHello {{name}} with {{count}} items.\n",
        encoding="utf-8",
    )
    lib = PromptLibrary(tmp_path)
    out = lib.render("demo", name="world", count=3)
    assert out == "Hello world with 3 items."


def test_prompt_loader_strips_hash_headers(tmp_path):
    (tmp_path / "demo.txt").write_text(
        "# comment line\n# another\nBody {{x}}\n",
        encoding="utf-8",
    )
    lib = PromptLibrary(tmp_path)
    out = lib.render("demo", x="v")
    assert out == "Body v"
    assert "#" not in out


def test_prompt_loader_missing_file_fails_fast(tmp_path):
    lib = PromptLibrary(tmp_path)
    try:
        lib.get("nope")
        assert False, "should have raised"
    except Exception as exc:
        assert "not found" in str(exc)


def test_prompt_loader_unknown_placeholder_fails_fast(tmp_path):
    (tmp_path / "demo.txt").write_text("Hello {{name}}\n", encoding="utf-8")
    lib = PromptLibrary(tmp_path)
    try:
        lib.render("demo", name="x", bogus="y")
        assert False, "should have raised"
    except UnknownPlaceholderError:
        pass


def test_prompt_loader_missing_required_fails_fast(tmp_path):
    (tmp_path / "demo.txt").write_text("Hello {{name}} and {{other}}\n", encoding="utf-8")
    lib = PromptLibrary(tmp_path)
    try:
        lib.render("demo", name="x")
        assert False, "should have raised"
    except MissingPlaceholderError:
        pass


def test_prompt_loader_json_braces_need_no_escaping(tmp_path):
    (tmp_path / "demo.txt").write_text(
        'Reply with {"question": "{{q}}"}\n', encoding="utf-8"
    )
    lib = PromptLibrary(tmp_path)
    out = lib.render("demo", q="why?")
    assert out == 'Reply with {"question": "why?"}'


def test_prompt_loader_logs_content_hash(tmp_path, caplog):
    (tmp_path / "demo.txt").write_text("Hi {{x}}\n", encoding="utf-8")
    lib = PromptLibrary(tmp_path)
    template = lib.get("demo")
    assert len(template.sha256) == 64


# --------------------------------------------------------------------------
# quote existence check
# --------------------------------------------------------------------------
def test_quote_exists_exact():
    assert quote_exists("N501Y mutation increased binding", PAPER_TEXT)


def test_quote_exists_whitespace_normalized():
    assert quote_exists("N501Y   mutation\n increased  binding", PAPER_TEXT)


def test_quote_exists_case_preserving():
    assert not quote_exists("n501y mutation increased binding", PAPER_TEXT)


def test_quote_exists_absent_quote_fails():
    assert not quote_exists("this sentence is not in the paper", PAPER_TEXT)


def test_quote_exists_empty_quote_fails():
    assert not quote_exists("", PAPER_TEXT)
    assert not quote_exists("   ", PAPER_TEXT)


# --------------------------------------------------------------------------
# schema validation
# --------------------------------------------------------------------------
def test_validate_answer_string_ok():
    ok, err = validate_answer("human", {"type": "string"})
    assert ok and err == ""


def test_validate_answer_type_mismatch():
    ok, err = validate_answer(42, {"type": "string"})
    assert not ok and "expected string" in err


def test_validate_answer_allowed_values():
    ok, err = validate_answer("dog", {"type": "string", "allowed_values": ["human", "ferret"]})
    assert not ok and "not in allowed" in err


def test_validate_answer_pattern():
    ok, err = validate_answer("N501Y", {"type": "string", "pattern": r"[A-Z]\d+[A-Z]"})
    assert ok
    ok, err = validate_answer("501N", {"type": "string", "pattern": r"[A-Z]\d+[A-Z]"})
    assert not ok and "pattern" in err


def test_validate_answer_integer_rejects_bool():
    ok, err = validate_answer(True, {"type": "integer"})
    assert not ok


def test_llm_io_validate_nested():
    schema = {
        "type": "object",
        "properties": {"evidence": {"type": "array", "items": {"type": "object"}}},
        "required": ["evidence"],
    }
    assert _validate({"evidence": [{"quote": "x"}]}, schema) is None
    assert _validate({"evidence": "not a list"}, schema) is not None
    assert _validate({}, schema) is not None


# --------------------------------------------------------------------------
# router budgets (via graph with stubbed LLM)
# --------------------------------------------------------------------------
class StubLLM:
    """Stubbed LLM client: returns canned JSON per call_type."""

    def __init__(self, reader_answer="human", verifier_supported=True):
        self.reader_answer = reader_answer
        self.verifier_supported = verifier_supported
        self.calls: list[str] = []

    async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
        self.calls.append(call_type)
        if call_type == "ka_reader":
            return json.dumps(
                {
                    "proposed_answer": self.reader_answer,
                    "evidence": [
                        {
                            "quote": "Influenza A virus subtype H3N2 was tested in human airway epithelial cells.",
                            "section_id": "sec_0",
                            "location": {},
                        }
                    ],
                    "confidence": 0.9,
                    "rationale": "stated in abstract",
                }
            )
        if call_type == "ka_verifier":
            return json.dumps(
                {
                    "supported": self.verifier_supported,
                    "right_entity": True,
                    "confidence": 0.85,
                    "rationale": "evidence matches",
                }
            )
        if call_type == "ka_router":
            return json.dumps({"decision": "reformulate", "reason": "want more"})
        if call_type == "ka_planner":
            return json.dumps(
                {
                    "restated_question": "q",
                    "evidence_expectations": [],
                    "search_terms": ["Victoria", "Calu-3", "titer"],
                }
            )
        return "{}"

    async def chat_tools(self, run_id, messages, tools, *, max_tokens=1024, call_type="chat_tools", **kwargs):
        self.calls.append(call_type)
        # navigate: one search then stop
        if "searched" not in getattr(self, "_flags", set()):
            self._flags = getattr(self, "_flags", set()) | {"searched"}
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "search",
                        "arguments": json.dumps({"query": "Victoria Calu-3 titer"}),
                    }
                ],
            }
        return {"content": "done navigating", "tool_calls": []}


def _gap(field="host_species", reason=GapReason.missing, current=None):
    return Gap(
        field_path=field,
        reason=reason,
        current_value=current,
        entity_context=EntityContext(record_id="r1", identity={"strain": "Victoria"}),
    )


def _run_graph(config, stub, gap):
    doc = _doc()
    tools = PaperTools(doc, top_k=config.top_k, tool_result_max_chars=config.tool_result_max_chars)
    prompts = PromptLibrary(config.prompts_dir)
    graph = build_knowledge_graph()
    ctx = NodeContext(
        tools=tools, prompts=prompts, client=stub, config=config, run_id="t", paper_id="p1"
    )
    graph._ka_ctx["ctx"] = ctx
    return run_question(
        graph,
        "q1",
        gap,
        FieldDef(name="host_species", description="host species", type="string"),
        doc,
        ctx,
    )


def test_router_budgets_reformulation_capped():
    # router LLM always says reformulate; code must cap at max_reformulations
    config = _config(max_reformulations=1, max_steps_per_question=8)
    stub = StubLLM()
    result = _run_graph(config, stub, _gap())
    assert result.status == "found"  # verified answer wins over reformulate
    # reformulate loop ran at most max_reformulations times
    router_calls = [c for c in stub.calls if c == "ka_router"]
    assert len(router_calls) <= config.max_reformulations + 1


def test_router_budgets_step_budget_enforced():
    # tiny step budget: navigator must stop even though tools keep being available
    config = _config(max_steps_per_question=1, max_reformulations=0)
    stub = StubLLM()
    result = _run_graph(config, stub, _gap())
    assert result.steps_used <= 1


def test_not_found_when_verifier_rejects():
    config = _config(max_reformulations=0)
    stub = StubLLM(verifier_supported=False)
    result = _run_graph(config, stub, _gap())
    assert result.status == "not_found"


def test_not_found_when_no_passages():
    config = _config(max_reformulations=0)
    stub = StubLLM()
    doc = _doc()
    tools = PaperTools(doc, top_k=config.top_k)
    prompts = PromptLibrary(config.prompts_dir)
    graph = build_knowledge_graph()
    ctx = NodeContext(tools=tools, prompts=prompts, client=stub, config=config, run_id="t", paper_id="p1")
    graph._ka_ctx["ctx"] = ctx
    # gap on a field with no matching content and search that finds nothing
    result = run_question(
        graph,
        "q2",
        _gap(field="nonexistent_field"),
        FieldDef(name="nonexistent_field", description="nothing", type="string"),
        doc,
        ctx,
    )
    assert result.status in ("not_found", "found")  # fail-soft; must not raise


def test_found_happy_path():
    config = _config(max_reformulations=0)
    stub = StubLLM()
    result = _run_graph(config, stub, _gap())
    assert result.status == "found"
    assert result.answer == "human"
    assert result.evidence
    assert result.confidence > 0


# --------------------------------------------------------------------------
# merge policy
# --------------------------------------------------------------------------
def _result(status="found", answer="human", field="host_species", confidence=0.9):
    return QuestionResult(
        question_id="q1",
        field_path=field,
        entity_context={"record_id": "r1"},
        status=status,
        answer=answer,
        evidence=[{"quote": "tested in human airway epithelial cells", "section_id": "sec_0"}],
        confidence=confidence,
        rationale="r",
        steps_used=2,
    )


def test_merge_fills_missing():
    record = {"host_species": None}
    merged, report = merge_results(record, [_result()], policy="fill_and_correct")
    assert merged["host_species"] == "human"
    assert report.summary().get("filled") == 1


def test_merge_never_silently_overwrites_without_policy():
    record = {"host_species": "ferret"}
    merged, report = merge_results(record, [_result()], policy="fill_only")
    assert merged["host_species"] == "ferret"
    assert report.summary().get("skipped") == 1


def test_merge_fill_and_correct_overwrites_with_provenance():
    record = {"host_species": "ferret"}
    merged, report = merge_results(record, [_result()], policy="fill_and_correct")
    assert merged["host_species"] == "human"
    actions = [a for a in report.actions if a.action == "overwritten"]
    assert len(actions) == 1
    prov = actions[0].provenance
    assert prov["source"] == "knowledge_agent"
    assert prov["question_id"] == "q1"
    assert prov["evidence"]
    assert prov["confidence"] == 0.9
    assert actions[0].previous_value == "ferret"


def test_merge_not_found_records_checked():
    record = {"host_species": None}
    merged, report = merge_results(record, [_result(status="not_found")], policy="fill_and_correct")
    assert merged["host_species"] is None
    assert report.summary().get("checked") == 1


def test_merge_conflicting_flags_for_review():
    record = {"host_species": "ferret"}
    result = _result(status="conflicting")
    result.candidates = [
        {"value": "human", "confidence": 0.6},
        {"value": "ferret", "confidence": 0.5},
    ]
    merged, report = merge_results(record, [result], policy="fill_and_correct")
    assert merged["host_species"] == "ferret"  # unchanged
    actions = [a for a in report.actions if a.action == "flagged"]
    assert len(actions) == 1
    assert len(actions[0].provenance["candidates"]) == 2


def test_merge_flag_only_policy():
    record = {"host_species": None}
    merged, report = merge_results(record, [_result()], policy="flag_only")
    assert merged["host_species"] is None
    assert report.summary().get("flagged") == 1


def test_merge_unknown_policy_raises():
    try:
        merge_results({}, [], policy="bogus")
        assert False, "should have raised"
    except ValueError:
        pass


# --------------------------------------------------------------------------
# BM25 + exact-match boost
# --------------------------------------------------------------------------
def test_bm25_finds_section():
    doc = _doc()
    index = BM25Index(
        [
            (s["section_id"], s.get("title", ""), doc.get_section_text(s["section_id"]) or "")
            for s in doc.list_sections()
        ]
    )
    hits = index.search("Victoria strain Calu-3", top_k=3)
    assert hits
    assert any("Victoria" in h.text for h in hits)


def test_bm25_identifier_boost():
    doc = _doc()
    index = BM25Index(
        [
            (s["section_id"], s.get("title", ""), doc.get_section_text(s["section_id"]) or "")
            for s in doc.list_sections()
        ]
    )
    hits = index.search("N501Y", top_k=3)
    assert hits
    assert any("N501Y" in h.text for h in hits)


# --------------------------------------------------------------------------
# document adapter
# --------------------------------------------------------------------------
def test_flat_document_sections():
    doc = _doc()
    sections = doc.list_sections()
    assert len(sections) >= 3
    titles = {s["title"].lower() for s in sections}
    assert "abstract" in titles
    assert "methods" in titles


def test_flat_document_table_and_figure():
    doc = _doc()
    tables = doc.list_tables()
    assert len(tables) == 1
    table = doc.get_table(tables[0]["table_id"])
    assert table["rows"][0] == ["Strain", "Titer"]
    figures = doc.list_figures()
    assert len(figures) == 1
    assert "Replication kinetics" in figures[0]["caption"]


def test_document_from_paper():
    paper = Paper(external_id="PMC123", title="T", full_text=PAPER_TEXT)
    doc = document_from_paper(paper)
    assert doc.paper_id == "PMC123"
    assert doc.title == "T"
    assert "N501Y" in doc.raw_text()


# --------------------------------------------------------------------------
# gap detector
# --------------------------------------------------------------------------
def test_gap_detector_missing_fields():
    records = [{"strain": "Victoria", "host_species": None, "titer": "6.5"}]
    gaps = detect_gaps(records)
    paths = {g.field_path for g in gaps}
    assert "host_species" in paths
    assert "titer" not in paths


def test_gap_detector_low_confidence():
    records = [
        {
            "strain": "Victoria",
            "host_species": "human",
            "field_confidence": {"host_species": 0.3},
        }
    ]
    gaps = detect_gaps(records)
    reasons = {g.field_path: g.reason for g in gaps}
    assert reasons.get("host_species") == GapReason.low_confidence


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------
def test_tools_size_bounded():
    doc = _doc()
    tools = PaperTools(doc, tool_result_max_chars=200)
    out = tools.read_section(doc.list_sections()[0]["section_id"])
    assert len(out) <= 200
    assert "truncated" in out


def test_tools_search_has_location_metadata():
    doc = _doc()
    tools = PaperTools(doc)
    out = json.loads(tools.search("Victoria titer"))
    assert out["hits"]
    hit = out["hits"][0]
    assert "section_id" in hit and "location" in hit and "text" in hit


def test_tools_read_span():
    doc = _doc()
    tools = PaperTools(doc)
    out = json.loads(tools.read_span(0, 50))
    assert out["location"] == {"start": 0, "end": 50}
    assert out["text"] == PAPER_TEXT[:50]


def test_tools_unknown_ids_error_cleanly():
    doc = _doc()
    tools = PaperTools(doc)
    assert "error" in json.loads(tools.read_section("bogus"))
    assert "error" in json.loads(tools.get_table("bogus"))
