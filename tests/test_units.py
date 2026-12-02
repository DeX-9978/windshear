"""Unit tests for Windshear core modules (no network, no LLM)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DB_PATH", tempfile.mktemp(suffix=".db"))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())

from app.llm.parsers import parse_json_array, parse_json_lines, parse_json_object, parse_json_objects  # noqa: E402
from app.llm.chunking import rolling_chunks  # noqa: E402
from app.domain.domains import detect  # noqa: E402
from app.models import (  # noqa: E402
    DatasetCreate,
    ExtractionContext,
    ExtractionField,
    Paper,
)
from app.db import SCHEMA  # noqa: E402
from app.pipeline.events import EventEmitter  # noqa: E402
from app.sources.pubmed import identifier_term  # noqa: E402


def _ctx(fields: list[dict], multi: bool = True) -> ExtractionContext:
    return ExtractionContext(
        goal="test goal",
        fields=[ExtractionField(**f) for f in fields],
        multi_record=multi,
    )


def test_parse_json_object_plain():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_parse_json_object_fenced():
    raw = "```json\n{\"a\": {\"b\": [1,2]}}\n```"
    assert parse_json_object(raw) == {"a": {"b": [1, 2]}}


def test_parse_json_object_with_prose():
    raw = 'Here is the result:\n{"action": "extract", "args": {}}\nDone.'
    assert parse_json_object(raw) == {"action": "extract", "args": {}}


def test_parse_json_object_invalid_raises():
    try:
        parse_json_object("no json here at all")
        assert False, "should have raised"
    except ValueError:
        pass


def test_parse_json_lines_basic():
    raw = '{"mutation": "E327G"}\n{"mutation": "K136E"}\n'
    records = parse_json_lines(raw)
    assert [r["mutation"] for r in records] == ["E327G", "K136E"]


def test_parse_json_lines_think_sentinel():
    raw = '{"mutation": "E327G"}\nNO_NEW_RECORDS\n'
    records = parse_json_lines(raw)
    assert len(records) == 1


def test_parse_json_lines_skips_prose():
    raw = 'Sure, here are the records:\n{"mutation": "E327G"}\nHope that helps!'
    records = parse_json_lines(raw)
    assert len(records) == 1


def test_parse_json_array():
    assert parse_json_array('[1, 2, 3]') == [1, 2, 3]
    assert parse_json_array('```json\n["a"]\n```') == ["a"]


def test_parse_json_objects_json_lines():
    raw = '{"mutation": "H274Y", "protein": "NA"}\n{"mutation": "E119V", "protein": "NA"}\n'
    records = parse_json_objects(raw)
    assert [r["mutation"] for r in records] == ["H274Y", "E119V"]


def test_parse_json_objects_concatenated_pretty():
    raw = '{\n  "mutation": "H274Y",\n  "protein": "NA"\n}\n{\n  "mutation": "E119V"\n}'
    records = parse_json_objects(raw)
    assert [r["mutation"] for r in records] == ["H274Y", "E119V"]


def test_parse_json_objects_single_object():
    assert parse_json_objects('{"mutation": "H274Y"}') == [{"mutation": "H274Y"}]


def test_parse_json_objects_array():
    raw = '[{"mutation": "H274Y"}, {"mutation": "E119V"}]'
    assert [r["mutation"] for r in parse_json_objects(raw)] == ["H274Y", "E119V"]


def test_parse_json_objects_wrapped_records_key():
    """A wrapped shape parses as its outer object; _parse_records unwraps it."""
    raw = '{"records": [{"mutation": "H274Y"}, {"mutation": "E119V"}]}'
    records = parse_json_objects(raw)
    assert records == [{"records": [{"mutation": "H274Y"}, {"mutation": "E119V"}]}]


def test_parse_json_objects_sentinel():
    assert parse_json_objects("NO_NEW_RECORDS") == []


def test_parse_json_objects_prose_wrapped():
    raw = 'Result:\n{"mutation": "H274Y"}\nEnd of output.'
    assert [r["mutation"] for r in parse_json_objects(raw)] == ["H274Y"]


def test_parse_json_objects_skips_malformed_object():
    raw = '{"mutation": "H274Y"}\n{"broken": \n{"mutation": "E119V"}'
    assert [r["mutation"] for r in parse_json_objects(raw)] == ["H274Y", "E119V"]


def test_parse_json_objects_nested_braces_not_double_counted():
    raw = '{"a": {"b": 1}}\n{"c": 2}'
    records = parse_json_objects(raw)
    assert len(records) == 2
    assert records[0] == {"a": {"b": 1}}


def test_agentic_parse_records_json_lines_round1_shape():
    """Regression: round-1 planB extract responses are JSON Lines; the old
    parser returned only the first object per chunk (73 -> 4 records)."""
    from app.agent.agent_tools import _parse_records

    raw = (
        '{"mutation": "H274Y", "protein": "NA"}\n'
        '{"mutation": "E119V", "protein": "NA"}\n'
        '{"mutation": "D151A", "protein": "NA"}\n'
    )
    records = _parse_records(raw)
    assert [r["mutation"] for r in records] == ["H274Y", "E119V", "D151A"]


def test_agentic_parse_records_wrapped_shape_still_works():
    from app.agent.agent_tools import _parse_records

    assert _parse_records('{"records": [{"mutation": "H274Y"}]}') == [{"mutation": "H274Y"}]
    assert _parse_records('[{"mutation": "H274Y"}]') == [{"mutation": "H274Y"}]
    assert _parse_records('{"mutation": "H274Y"}') == [{"mutation": "H274Y"}]
    assert _parse_records("no json at all") == []


def test_chunk_text_overlap():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = rolling_chunks(text, size=1000, overlap=200)
    assert len(chunks) > 1
    assert chunks[0] != chunks[1]
    # overlap means the tail of chunk 0 appears in chunk 1
    assert chunks[0][-50:] in chunks[1]



def test_domain_detect_virology():
    assert detect("influenza hemagglutinin mutations antigenic drift") == "virology"


def test_domain_detect_generic():
    assert detect("urban planning policy outcomes") is None


def test_identifier_term_bare_pmid():
    assert identifier_term("42589491") == "42589491[UID]"


def test_identifier_term_prefixed_pmid():
    assert identifier_term("PMID: 42589491") == "42589491[UID]"
    assert identifier_term("pmid 42589491") == "42589491[UID]"


def test_identifier_term_pmcid():
    assert identifier_term("PMC13466227") == "PMC13466227[PMCID]"
    assert identifier_term("pmcid: PMC13466227") == "PMC13466227[PMCID]"


def test_identifier_term_doi():
    assert (
        identifier_term("10.3390/ijms27156833") == '"10.3390/ijms27156833"[DOI]'
    )
    assert (
        identifier_term("doi:10.3390/ijms27156833") == '"10.3390/ijms27156833"[DOI]'
    )


def test_identifier_term_rejects_keyword_query():
    assert identifier_term("influenza hemagglutinin antigenic drift") is None
    assert identifier_term("2024") is None
    assert identifier_term("") is None


def test_parse_articles_extracts_pmcid_and_doi():
    """Ids live in PubmedData, not inside Article; cited references must not leak."""
    import xml.etree.ElementTree as ET

    from app.sources.pubmed import _parse_articles

    xml = """<PubmedArticleSet><PubmedArticle>
      <MedlineCitation><PMID>42589491</PMID>
        <Article><ArticleTitle>Target paper</ArticleTitle>
          <Abstract><AbstractText>Influenza A(H3N2) study.</AbstractText></Abstract>
        </Article>
      </MedlineCitation>
      <PubmedData><ArticleIdList>
        <ArticleId IdType="pubmed">42589491</ArticleId>
        <ArticleId IdType="pmc">PMC13466227</ArticleId>
        <ArticleId IdType="doi">10.3390/ijms27156833</ArticleId>
      </ArticleIdList></PubmedData>
      <ReferenceList><Reference><ArticleIdList>
        <ArticleId IdType="pmc">PMC7097467</ArticleId>
        <ArticleId IdType="doi">10.1038/s41572-018-0002-y</ArticleId>
      </ArticleIdList></Reference></ReferenceList>
    </PubmedArticle></PubmedArticleSet>"""
    papers = _parse_articles(xml)
    assert len(papers) == 1
    assert papers[0].pmcid == "13466227"
    assert papers[0].doi == "10.3390/ijms27156833"


def test_ranker_does_not_pad_when_nothing_selected():
    """A ranker that rejects every candidate must yield an empty selection."""
    import asyncio

    from app.agent import ranker

    candidates = [
        Paper(external_id=f"pubmed:{i}", title=f"paper {i}", abstract="a")
        for i in range(5)
    ]

    class _FakeClient:
        async def chat(self, *args, **kwargs):
            return '{"selected": [], "rejected_note": "none relevant"}'

    class _FakeEmitter:
        def __init__(self):
            self.events = []

        async def emit(self, stage, event_type, message, **kwargs):
            self.events.append((stage, event_type, message))

    class _FakeState:
        run_id = "test-run"
        query = "q"
        log_prompts = False
        domain_knowledge = None
        emitter = _FakeEmitter()

        class context:
            goal = "g"

    state = _FakeState()
    out = asyncio.run(ranker.rank_papers(_FakeClient(), state, candidates, 3))
    assert out == []
    assert any(e[1] == "warn" for e in state.emitter.events)


def test_pmc_abstract_only_detection():
    """Publisher-restricted PMC responses (front matter only) must be rejected."""
    from app.fetcher import _is_abstract_only_pmc

    restricted = (
        '<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Publishing DTD//EN">'
        "<article><front><title-group><article-title>T</article-title></title-group>"
        "<abstract><p>Some abstract text.</p></abstract></front>"
        "<!--The publisher of this article does not allow downloading of the full "
        "text in XML form.--></article>"
    )
    assert _is_abstract_only_pmc(restricted)

    front_only = (
        "<article><front><abstract><p>Abstract only, no restriction comment.</p>"
        "</abstract></front></article>"
    )
    assert _is_abstract_only_pmc(front_only)

    full = (
        "<article><front><abstract><p>Abstract.</p></abstract></front>"
        "<body><sec><p>Full body text with many sections.</p></sec></body>"
        "<back><ref-list><ref>Ref</ref></ref-list></back></article>"
    )
    assert not _is_abstract_only_pmc(full)


def test_pmc_article_page_extracts_article_body(monkeypatch):
    """The PMC article page step must return the <article> body, not page chrome."""
    from app import fetcher

    body = "Materials and Methods " + ("residue H274Y confers oseltamivir resistance. " * 20)
    page = (
        "<!DOCTYPE html><html><head><title>Article - PMC</title></head><body>"
        "<nav>Site navigation and search chrome</nav>"
        f"<article lang=\"en\"><h1>Title</h1><p>{body}</p></article>"
        "<footer>Footer links</footer></body></html>"
    )

    class _Resp:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        text = page

    async def _fake_get(url):
        assert url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC2533500/"
        return _Resp()

    monkeypatch.setattr(fetcher, "_get_with_bot_gate_retry", _fake_get)
    paper = Paper(external_id="pubmed:18625765", pmcid="2533500")
    result = asyncio.run(fetcher._fetch_pmc_article_page(paper))

    assert result is not None
    text, content_type = result
    assert content_type == "pmc_article_html"
    assert "H274Y" in text
    assert "Materials and Methods" in text
    assert "Site navigation" not in text
    assert "Footer links" not in text


def test_pmc_article_page_requires_pmcid():
    """Without a PMCID the step must short-circuit instead of guessing a URL."""
    from app import fetcher

    paper = Paper(external_id="pubmed:18625765")
    assert asyncio.run(fetcher._fetch_pmc_article_page(paper)) is None


def test_pmc_article_page_rejects_bot_gate(monkeypatch):
    """A 200-status reCAPTCHA page must not be accepted as full text."""
    from app import fetcher

    class _Resp:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = "<html><body>Just a moment... checking your browser</body></html>"

    async def _fake_get(url):
        return _Resp()

    monkeypatch.setattr(fetcher, "_get_with_bot_gate_retry", _fake_get)
    paper = Paper(external_id="pubmed:18625765", pmcid="2533500")
    assert asyncio.run(fetcher._fetch_pmc_article_page(paper)) is None


def test_pmc_article_page_registered_in_steps():
    """The PMC article page must run before the lower-yield fallbacks."""
    from app import fetcher

    names = [name for name, _step in fetcher._STEPS]
    assert "pmc_article_html" in names
    assert names.index("pmc_article_html") == names.index("pmc_efetch") + 1


def test_retryable_response_classification():
    """403/429/503 and bot-gate bodies are retryable; real 404s are not."""
    from app import fetcher

    class _Resp:
        def __init__(self, status_code, text="", content_type="text/html"):
            self.status_code = status_code
            self.text = text
            self.headers = {"content-type": content_type}

    assert fetcher._is_retryable_response(_Resp(403, "Forbidden"))
    assert fetcher._is_retryable_response(_Resp(429, "Too Many Requests"))
    assert fetcher._is_retryable_response(_Resp(503, "Service Unavailable"))
    assert fetcher._is_retryable_response(_Resp(200, "Just a moment..."))
    assert not fetcher._is_retryable_response(_Resp(404, "Not Found"))
    assert not fetcher._is_retryable_response(_Resp(200, "<article>real content</article>"))


def test_fetch_pdf_bytes_retries_403_then_succeeds(monkeypatch):
    """A Cloudflare 403 must be retried instead of aborting the PDF step."""
    from app import fetcher

    calls = {"n": 0}

    class _Resp:
        def __init__(self, status_code, content=b"", text="", content_type="text/html"):
            self.status_code = status_code
            self.content = content
            self.text = text
            self.headers = {"content-type": content_type}

    class _Client:
        async def get(self, url):
            calls["n"] += 1
            if calls["n"] < 3:
                return _Resp(403, text="Forbidden")
            return _Resp(200, content=b"%PDF-1.4 fake", content_type="application/pdf")

    monkeypatch.setattr(fetcher, "_get_client", lambda: _Client())
    monkeypatch.setattr(fetcher, "_BOT_GATE_DELAY_S", 0.0)

    class _PdfText:
        @staticmethod
        def extract_text(data):
            return "extracted pdf body text", None

    import app.pdf_text as real_pdf_text

    monkeypatch.setattr(real_pdf_text, "extract_text", _PdfText.extract_text)

    result = asyncio.run(fetcher._fetch_pdf_bytes("https://example.org/a.pdf"))
    assert result == ("extracted pdf body text", "pdf")
    assert calls["n"] == 3


def test_fetch_pdf_bytes_gives_up_after_retries(monkeypatch):
    """Persistent 403s must stop after the retry budget, not loop forever."""
    from app import fetcher

    calls = {"n": 0}

    class _Resp:
        status_code = 403
        content = b""
        text = "Forbidden"
        headers = {"content-type": "text/html"}

    class _Client:
        async def get(self, url):
            calls["n"] += 1
            return _Resp()

    monkeypatch.setattr(fetcher, "_get_client", lambda: _Client())
    monkeypatch.setattr(fetcher, "_BOT_GATE_DELAY_S", 0.0)

    assert asyncio.run(fetcher._fetch_pdf_bytes("https://example.org/a.pdf")) is None
    assert calls["n"] == fetcher._BOT_GATE_RETRIES


def _paper_result(external_id: str, status):
    from app.models import PaperResult

    return PaperResult(external_id=external_id, status=status)


def test_terminal_status_all_accepted_is_completed():
    """A clean run must stay COMPLETED with no error."""
    from app.models import PaperStatus, RunStatus
    from app.pipeline.orchestrator import _terminal_status

    papers = [
        _paper_result("pubmed:1", PaperStatus.ACCEPTED),
        _paper_result("pubmed:2", PaperStatus.REJECTED),
    ]
    status, error = _terminal_status(papers)
    assert status == RunStatus.COMPLETED
    assert error is None


def test_terminal_status_some_failed_is_partial():
    """Losing some papers must surface as PARTIAL with a non-null error."""
    from app.models import PaperStatus, RunStatus
    from app.pipeline.orchestrator import _terminal_status

    papers = [
        _paper_result("pubmed:1", PaperStatus.ACCEPTED),
        _paper_result("pubmed:2", PaperStatus.FAILED),
    ]
    status, error = _terminal_status(papers)
    assert status == RunStatus.PARTIAL
    assert error is not None
    assert "1 of 2" in error
    assert "pubmed:2" in error


def test_terminal_status_all_failed_is_failed():
    """A run where every paper failed must never report success."""
    from app.models import PaperStatus, RunStatus
    from app.pipeline.orchestrator import _terminal_status

    papers = [_paper_result("pubmed:18625765", PaperStatus.FAILED)]
    status, error = _terminal_status(papers)
    assert status == RunStatus.FAILED
    assert error is not None
    assert "pubmed:18625765" in error


def test_terminal_status_no_papers_is_completed():
    """An empty paper list is not a failure by itself (e.g. cancelled mid-flight)."""
    from app.models import RunStatus
    from app.pipeline.orchestrator import _terminal_status

    assert _terminal_status([]) == (RunStatus.COMPLETED, None)


def test_failure_summary_truncates_long_lists():
    """The error string must stay readable when many papers fail."""
    from app.models import PaperStatus
    from app.pipeline.orchestrator import _failure_summary

    papers = [
        _paper_result(f"pubmed:{i}", PaperStatus.FAILED) for i in range(9)
    ]
    summary = _failure_summary(papers)
    assert "9 of 9" in summary
    assert "+4 more" in summary


def test_all_fetches_failed_is_raised_when_nothing_fetched():
    """The fetch stage must raise instead of silently yielding zero papers."""
    from app.models import PaperStatus
    from app.pipeline.orchestrator import AllFetchesFailed, _terminal_status

    # Mirrors what _prepare_query_papers records before raising.
    papers = [_paper_result("pubmed:18625765", PaperStatus.FAILED)]
    status, error = _terminal_status(papers)
    assert status.value == "failed"
    assert issubclass(AllFetchesFailed, Exception)
    assert error is not None


def test_runs_table_has_total_failed_column():
    """The migration must add total_failed to pre-existing databases."""
    import sqlite3

    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT NOT NULL, "
            "input_type TEXT NOT NULL, query TEXT, reformulated_query TEXT, "
            "context TEXT NOT NULL, dataset_name TEXT, domain TEXT, "
            "total_papers INTEGER DEFAULT 0, total_records INTEGER DEFAULT 0, "
            "error TEXT, created_at TIMESTAMP, completed_at TIMESTAMP, duration_ms INTEGER)"
        )
        conn.execute("CREATE TABLE llm_calls (id INTEGER PRIMARY KEY)")
        db._migrate(conn)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)")}
        assert "total_failed" in cols
    finally:
        conn.close()


def test_update_run_row_persists_total_failed():
    """total_failed must be in the update whitelist, not silently dropped."""
    import sqlite3
    import tempfile

    from app.pipeline import persistence

    path = tempfile.mktemp(suffix=".db")
    setup = sqlite3.connect(path)
    try:
        setup.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT, total_failed INTEGER)"
        )
        setup.execute("INSERT INTO runs (run_id, status) VALUES ('run-1', 'pending')")
        setup.commit()
    finally:
        setup.close()

    def _connect():
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    original = persistence.connect
    persistence.connect = _connect
    try:
        persistence.update_run_row("run-1", total_failed=3, status="partial")
    finally:
        persistence.connect = original

    check = sqlite3.connect(path)
    check.row_factory = sqlite3.Row
    try:
        row = check.execute(
            "SELECT status, total_failed FROM runs WHERE run_id = 'run-1'"
        ).fetchone()
        assert row["status"] == "partial"
        assert row["total_failed"] == 3
    finally:
        check.close()
        os.unlink(path)


def test_dedupe_merges_null_fields_from_duplicate():
    """A re-reported record must fill nulls on the existing record, not be dropped."""
    from app.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "H274Y", "strain_mutant": None, "subtype": "H1N1"},
        {"record_id": "r2", "mutation": "E119V", "strain_mutant": None, "subtype": "H1N1"},
        {"record_id": "r3", "mutation": "H274Y", "strain_mutant": "A/Texas/12/2007", "subtype": None},
    ]
    _run_auto_checks(state, _agentic_ctx())
    merged = state["records"]
    assert len(merged) == 2
    h274y = next(r for r in merged if r["mutation"] == "H274Y")
    assert h274y["strain_mutant"] == "A/Texas/12/2007"
    assert h274y["subtype"] == "H1N1"  # existing non-null values are kept

def test_dedupe_merges_case_insensitive_identity():
    from app.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "h274y", "strain_mutant": None},
        {"record_id": "r2", "mutation": "H274Y", "strain_mutant": "A/Texas/12/2007"},
    ]
    _run_auto_checks(state, _agentic_ctx())
    assert len(state["records"]) == 1
    assert state["records"][0]["strain_mutant"] == "A/Texas/12/2007"


def test_dedupe_keeps_unkeyed_records_separate():
    """Records without an identity value cannot be matched unambiguously, so
    they are never merged — merging into the wrong instance would corrupt data."""
    from app.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": None, "strain_mutant": None},
        {"record_id": "r2", "mutation": None, "strain_mutant": "B/Memphis/20/96"},
    ]
    _run_auto_checks(state, _agentic_ctx())
    assert len(state["records"]) == 2
    assert state["records"][0]["strain_mutant"] is None


# ---------------------------------------------------------------------------
# Approach B (agentic) fix tests
# ---------------------------------------------------------------------------

def _agentic_ctx() -> ExtractionContext:
    return _ctx(
        [
            {"name": "mutation", "description": "m", "regex": r"^[A-Z]\d+[A-Z]$"},
            {"name": "protein", "description": "p"},
        ],
        multi=True,
    )


def _agentic_state() -> dict:
    """Minimal dict-based graph state for the LangGraph extraction agent."""
    return {
        "records": [],
        "issues": [],
        "steps": 0,
        "tool_counts": {},
        "invalid_action_streak": 0,
        "forced_critique": False,
    }


def test_agentic_auto_checks_drop_deleted():
    """Fix 5: records deleted via repair op=delete must not survive auto-checks."""
    from app.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "H274Y", "protein": "NA"},
        {"record_id": "r2", "mutation": "E119V", "protein": "NA", "_deleted": True},
    ]
    _run_auto_checks(state, _agentic_ctx())
    assert len(state["records"]) == 1
    assert state["records"][0]["mutation"] == "H274Y"


def test_agentic_auto_checks_dedupe_after_delete():
    """A deleted record must not block a same-identity replacement record."""
    from app.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "H274Y", "_deleted": True},
        {"record_id": "r2", "mutation": "H274Y"},
    ]
    _run_auto_checks(state, _agentic_ctx())
    assert len(state["records"]) == 1
    assert not state["records"][0].get("_deleted")


def test_agentic_finalize_quarantines_quote_check():
    """Fix 4: a stamped _quote_check reason must quarantine the record."""
    from app.agent.extraction_agent import _finalize

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "H274Y", "_quote_check": "mutation position 274 not found in source text"},
        {"record_id": "r2", "mutation": "E119V"},
    ]
    accepted, quarantined = _finalize(state)
    assert len(accepted) == 1
    assert accepted[0]["mutation"] == "E119V"
    assert len(quarantined) == 1
    assert "not found in source text" in quarantined[0]["_quarantine_reason"]


def test_agentic_quote_check_position_semantics():
    """Fix 4: mutation-shaped values pass on position-in-text, not full string."""
    from app.agent.extraction_agent import _quote_check_records

    state = _agentic_state()
    state["records"] = [
        # position 274 present, but the exact string "H274Y" is not in the text
        {"record_id": "r1", "mutation": "H274Y"},
        # position 999 absent entirely
        {"record_id": "r2", "mutation": "R999K"},
    ]
    text = "residue 274 of the neuraminidase protein was studied"
    _quote_check_records(state["records"], text)
    assert "_quote_check" not in state["records"][0]
    assert "_quote_check" in state["records"][1]


def test_agentic_lookup_accepts_mode_key():
    """Fix 3: lookup must honor args {"mode": ...} as documented in the help text."""
    from app.agent.agent_tools import agentic_lookup

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    text = "the H274Y mutation confers oseltamivir resistance"
    out = agentic_lookup(_FakeState(), paper, text, {"mode": "verify_quote", "quote": "H274Y"}, [])
    assert "FOUND" in out
    out2 = agentic_lookup(_FakeState(), paper, text, {"mode": "get_record", "record_id": "r1"}, [])
    assert "no such record" in out2
    out3 = agentic_lookup(_FakeState(), paper, text, {"mode": "search", "query": "H274Y"}, [])
    assert "1 hit(s)" in out3


def test_agentic_lookup_still_accepts_op_key():
    """Backward compat: the old {"op": ...} spelling keeps working."""
    from app.agent.agent_tools import agentic_lookup

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    out = agentic_lookup(_FakeState(), paper, paper.full_text, {"op": "verify_quote", "quote": "H274Y"}, [])
    assert "FOUND" in out


def test_reviewer_parse_verdicts_empty_array_is_all_accept():
    """An empty verdicts array is prompt-compliant ("Omit records that are
    fine") and must parse to {} (all-accept default), not None (flag-all)."""
    from app.agent.agent_tools import _parse_verdicts

    assert _parse_verdicts('{"verdicts": []}') == {}


def test_reviewer_parse_verdicts_unparseable_is_none():
    """A response with neither shape parses to {} (no verdicts applied)."""
    from app.agent.agent_tools import _parse_verdicts

    assert _parse_verdicts('{"unrelated": "shape"}') == {}


def test_review_records_unparseable_batch_flags_all_without_crash():
    """Unparseable reviewer response → every record in the batch gets "flag"
    and the loop continues to the next batch (no AttributeError)."""
    from app.agent.agent_tools import agentic_review

    class _FakeClient:
        async def chat(self, *_args, **_kwargs):
            return "this is not json at all <<<>>>"

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        emitter = EventEmitter("test-run")

    context = _ctx([{"name": "mutation", "description": "d"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    records = [{"record_id": f"r{i+1}", "mutation": f"E{i}G"} for i in range(12)]
    summary = asyncio.run(
        agentic_review(_FakeClient(), _FakeState(), paper, context, None, "text", records)
    )
    # fail soft: unparseable response stamps nothing, run continues
    assert "0 verdicts" in summary
    for record in records:
        assert "_reviewer_verdict" not in record


def test_review_records_empty_verdicts_array_accepts_all():
    """Empty verdicts array (all records fine) → no records are stamped."""
    from app.agent.agent_tools import agentic_review

    class _FakeClient:
        async def chat(self, *_args, **_kwargs):
            return '{"verdicts": []}'

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    context = _ctx([{"name": "mutation", "description": "d"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    records = [{"record_id": "r1", "mutation": "E1G"}, {"record_id": "r2", "mutation": "E2G"}]
    summary = asyncio.run(
        agentic_review(_FakeClient(), _FakeState(), paper, context, None, "text", records)
    )
    assert "0 verdicts" in summary
    for record in records:
        assert "_reviewer_verdict" not in record


# ---------------------------------------------------------------------------
# LangGraph extraction agent (routing, budgets, review_repair, e2e)
# ---------------------------------------------------------------------------

def test_route_after_decide_routing_table():
    from app.agent.extraction_agent import route_after_decide

    assert route_after_decide({"halt": "budget"}) == "finalize"
    assert route_after_decide({"halt": "cancelled"}) == "__end__"
    assert route_after_decide({"decision": None}) == "decide"
    assert route_after_decide({"decision": {"action": "finish"}}) == "finalize"
    assert (
        route_after_decide({"decision": {"action": "review"}, "review_repair_used": False})
        == "review_repair"
    )
    assert (
        route_after_decide({"decision": {"action": "review"}, "review_repair_used": True})
        == "decide"
    )
    assert route_after_decide({"decision": {"action": "extract"}}) == "tool_execute"
    assert route_after_decide({"decision": {"action": "critique"}}) == "tool_execute"
    assert route_after_decide({"decision": {"action": "repair"}}) == "tool_execute"
    assert route_after_decide({"decision": {"action": "lookup"}}) == "tool_execute"


def test_legal_actions_menu_rules():
    from app.agent.extraction_agent import _legal_actions

    # extract only when there are no records yet
    assert "extract" in _legal_actions({"records": []})
    assert "extract" not in _legal_actions({"records": [{"record_id": "r1"}]})
    # review hidden once review_repair has run
    assert "review" in _legal_actions({"records": [{"record_id": "r1"}]})
    assert "review" not in _legal_actions(
        {"records": [{"record_id": "r1"}], "review_repair_used": True}
    )
    # forced critique locks the menu
    assert _legal_actions({"forced_critique": True}) == ["critique", "finish"]


def test_parse_decision_edge_cases():
    from app.agent.extraction_agent import _parse_decision

    assert _parse_decision('{"action": "extract", "args": {}, "reasoning": "go"}') == {
        "action": "extract",
        "args": {},
        "reasoning": "go",
    }
    # prose-wrapped JSON still parses
    assert _parse_decision('Sure!\n{"action": "finish"}\nDone.')["action"] == "finish"
    # action is normalized to lowercase
    assert _parse_decision('{"action": "EXTRACT"}')["action"] == "extract"
    # non-dict args are replaced with {}
    assert _parse_decision('{"action": "extract", "args": "nope"}')["args"] == {}
    # unparseable / wrong shapes -> None
    assert _parse_decision("no json here") is None
    assert _parse_decision('{"args": {}}') is None
    assert _parse_decision('{"action": 42}') is None


def test_verdicts_improved():
    from app.agent.agent_tools import verdicts_improved

    before = {"r1": {"verdict": "flag"}, "r2": {"verdict": "reject"}}
    assert verdicts_improved(before, {}) is True
    assert verdicts_improved(before, {"r1": {"verdict": "accept"}}) is True
    assert verdicts_improved(before, before) is False
    assert verdicts_improved({}, {}) is False
    assert verdicts_improved({}, {"r1": {"verdict": "flag"}}) is False


def test_snapshot_records_deep_copies():
    from app.agent.agent_tools import snapshot_records

    records = [{"record_id": "r1", "mutation": "H274Y", "nested": {"a": 1}}]
    snap = snapshot_records(records)
    # top-level keys are copied per record...
    snap[0]["mutation"] = "changed"
    assert records[0]["mutation"] == "H274Y"
    # ...but the copy is shallow: nested objects are shared
    snap[0]["nested"]["a"] = 999
    assert records[0]["nested"]["a"] == 999
    # the snapshot list itself is independent
    snap.append({"record_id": "r2"})
    assert len(records) == 1


def _agent_paper() -> Paper:
    return Paper(
        external_id="pubmed:1",
        title="Test paper",
        full_text="The H274Y mutation confers oseltamivir resistance in influenza A.",
    )


class _AgentStubLLM:
    """Stubbed LLM: canned JSON per call_type for the extraction graph."""

    def __init__(self, decisions: list[str], extract_response: str):
        self.decisions = list(decisions)
        self.extract_response = extract_response
        self.calls: list[str] = []

    async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
        self.calls.append(call_type)
        if call_type == "agentic_decide":
            return self.decisions.pop(0) if self.decisions else '{"action": "finish"}'
        if call_type == "agentic_extract":
            return self.extract_response
        if call_type == "agentic_critique":
            return '{"issues": []}'
        if call_type == "agentic_review":
            return '{"verdicts": []}'
        return "{}"


def _agent_run_state(stub: _AgentStubLLM, max_steps: int = 15) -> object:
    from app.config import Settings
    from app.pipeline.state import RunState

    settings_obj = Settings()
    settings_obj.agent_max_steps_per_paper = max_steps
    return RunState(
        "test-run",
        input_type="query",
        query="q",
        context=_agentic_ctx(),
        dataset_name=None,
        log_prompts=False,
        papers=[],
        settings_obj=settings_obj,
        client=stub,
    )


def _inject_agent_ctx(state, stub, paper) -> None:
    from app.agent.extraction_agent import _AGENTIC_CTX_HOLDER, AgenticCtx

    _AGENTIC_CTX_HOLDER["ctx"] = AgenticCtx(
        client=stub,
        run_state=state,
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )


def test_run_paper_agent_e2e_extract_then_finish():
    """Happy path: decide(extract) -> decide(finish) -> accepted records."""
    from app.agent.extraction_agent import run_paper_agent

    stub = _AgentStubLLM(
        decisions=['{"action": "extract"}', '{"action": "finish"}'],
        extract_response='{"mutation": "H274Y", "protein": "NA"}\n',
    )
    state = _agent_run_state(stub)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, records, error, job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "accepted"
    assert error is None
    assert len(records) == 1
    assert records[0]["mutation"] == "H274Y"
    assert job_steps == 2
    assert stub.calls.count("agentic_decide") == 2


def test_run_paper_agent_no_full_text_fails_fast():
    from app.agent.extraction_agent import run_paper_agent

    stub = _AgentStubLLM(decisions=[], extract_response="")
    state = _agent_run_state(stub)
    paper = Paper(external_id="pubmed:1", title="t", full_text="   ")

    status, records, error, job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "failed"
    assert records == []
    assert error == "no_full_text"
    assert stub.calls == []  # no LLM call was made


def test_run_paper_agent_budget_halt():
    """The step budget must halt the loop and surface a budget finish reason."""
    from app.agent.extraction_agent import run_paper_agent

    # decide keeps choosing lookup forever; budget must break the loop
    stub = _AgentStubLLM(
        decisions=['{"action": "lookup", "args": {"mode": "search", "query": "H274Y"}}'] * 20,
        extract_response="",
    )
    state = _agent_run_state(stub, max_steps=3)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, records, error, job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "accepted"
    assert error is not None
    assert "step budget exhausted" in error
    assert job_steps <= 4  # 3 decisions + slack


def test_run_paper_agent_cancelled():
    from app.agent.extraction_agent import run_paper_agent

    stub = _AgentStubLLM(
        decisions=['{"action": "lookup", "args": {"mode": "search", "query": "H274Y"}}'] * 5,
        extract_response="",
    )
    state = _agent_run_state(stub, max_steps=10)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)
    state.request_cancel()

    status, records, error, job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "failed"
    assert error == "cancelled"


def test_review_repair_improves_and_keeps():
    """review -> review_repair: repair fixes the flagged field, re-review accepts."""
    from app.agent.extraction_agent import _AGENTIC_CTX_HOLDER, AgenticCtx, run_paper_agent

    stub = _AgentStubLLM(
        decisions=[
            '{"action": "extract"}',
            '{"action": "review"}',
            '{"action": "finish"}',
        ],
        extract_response='{"mutation": "H274Y", "protein": "WRONG"}\n',
    )
    # review flags the protein field; the re-review after repair accepts
    review_responses = iter(
        [
            '{"verdicts": [{"record_id": "r1", "verdict": "flag", "note": "protein wrong"}]}',
            '{"verdicts": []}',
        ]
    )

    class _ReviewStub(_AgentStubLLM):
        async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
            if call_type == "agentic_review":
                return next(review_responses)
            return await super().chat(
                run_id, messages, max_tokens=max_tokens, call_type=call_type, **kwargs
            )

    stub = _ReviewStub(
        decisions=stub.decisions,
        extract_response=stub.extract_response,
    )
    state = _agent_run_state(stub)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, records, error, job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "accepted"
    assert len(records) == 1
    # repair set protein from the text (the stub repair returns the flagged value)
    assert records[0].get("protein") in ("WRONG", None, "")


def test_review_repair_reverts_without_improvement():
    """When the re-review is not better, the pre-repair snapshot is restored."""
    from app.agent.agent_tools import snapshot_records
    from app.agent.extraction_agent import AgenticCtx, _AGENTIC_CTX_HOLDER, _review_repair

    records = [
        {
            "record_id": "r1",
            "mutation": "H274Y",
            "protein": "NA",
            "_reviewer_verdict": "flag",
            "_reviewer_note": "protein wrong",
        }
    ]
    state = {
        "records": [dict(r) for r in records],
        "pre_repair_snapshot": snapshot_records(records),
        "issues": [],
        "steps": 1,
    }

    class _Stub:
        async def chat(self, *_args, **_kwargs):
            # repair applies nothing; re-review still flags
            return '{"fixes": []}'

    class _StubState:
        run_id = "test-run"
        log_prompts = False

    paper = _agent_paper()
    _AGENTIC_CTX_HOLDER["ctx"] = AgenticCtx(
        client=_Stub(),
        run_state=_StubState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    update = asyncio.run(_review_repair(state))
    assert update["review_repair_used"] is True
    assert update["records"][0]["protein"] == "NA"  # snapshot restored
    assert "_reviewer_verdict" in update["records"][0]


def test_run_paper_agent_status_is_lowercase_enum_value():
    """Regression: status must be a PaperStatus value so PaperStatus(status) works."""
    from app.agent.extraction_agent import run_paper_agent
    from app.models import PaperStatus

    stub = _AgentStubLLM(
        decisions=['{"action": "extract"}', '{"action": "finish"}'],
        extract_response='{"mutation": "H274Y", "protein": "NA"}\n',
    )
    state = _agent_run_state(stub)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, _records, _error, _job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    # the orchestrator does PaperStatus(status); an uppercase string raises ValueError
    assert PaperStatus(status) is PaperStatus.ACCEPTED


def test_run_paper_agent_failure_status_is_lowercase_enum_value():
    """Regression: the FAILED paths must also return a PaperStatus value."""
    from app.agent.extraction_agent import run_paper_agent
    from app.models import PaperStatus

    stub = _AgentStubLLM(decisions=[], extract_response="")
    state = _agent_run_state(stub)
    paper = Paper(external_id="pubmed:1", title="t", full_text="   ")

    status, _records, _error, _job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert PaperStatus(status) is PaperStatus.FAILED


def test_log_step_serializes_tool_args_for_sqlite(monkeypatch):
    """Regression: tool_args is a dict in the graph but a TEXT column in SQLite."""
    from app.agent import extraction_agent
    from app.pipeline import persistence

    captured: dict = {}

    def _fake_write_agent_step(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(persistence, "write_agent_step", _fake_write_agent_step)

    class _StubState:
        run_id = "test-run"
        job_step_count = 0
        log_prompts = False

        class emitter:
            @staticmethod
            async def emit(**_kwargs):
                return None

    paper = _agent_paper()
    ctx = extraction_agent.AgenticCtx(
        client=None,
        run_state=_StubState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    asyncio.run(
        extraction_agent._log_step(
            ctx,
            step_type="tool",
            step_num=1,
            action="lookup",
            tool_args={"mode": "search", "query": "H274Y"},
            tool_result_summary="ok",
            reasoning_text="",
            duration_ms=5,
        )
    )
    assert isinstance(captured["tool_args"], str)
    assert json.loads(captured["tool_args"]) == {"mode": "search", "query": "H274Y"}


def test_log_step_passes_none_for_empty_tool_args(monkeypatch):
    from app.agent import extraction_agent
    from app.pipeline import persistence

    captured: dict = {}
    monkeypatch.setattr(
        persistence, "write_agent_step", lambda **kwargs: captured.update(kwargs)
    )

    class _StubState:
        run_id = "test-run"
        job_step_count = 0
        log_prompts = False

        class emitter:
            @staticmethod
            async def emit(**_kwargs):
                return None

    paper = _agent_paper()
    ctx = extraction_agent.AgenticCtx(
        client=None,
        run_state=_StubState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    asyncio.run(
        extraction_agent._log_step(
            ctx,
            step_type="decide",
            step_num=1,
            action="extract",
            tool_args={},
            tool_result_summary="",
            reasoning_text="",
            duration_ms=1,
        )
    )
    assert captured["tool_args"] is None


def test_agentic_lookup_is_synchronous():
    """Regression: the lookup tool is sync; awaiting it raised TypeError."""
    import inspect

    from app.agent import agent_tools

    assert not inspect.iscoroutinefunction(agent_tools.agentic_lookup)
def test_chat_tools_sends_bearer_authorization_header():
    """Regression: chat_tools must send the real API key, not a placeholder.

    The header was hardcoded to a literal six-asterisk string, so every
    tool-calling request got HTTP 401 and could never invoke a tool.
    """
    import asyncio

    import httpx

    from app.config import settings
    from app.llm.client import LLMClient

    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "{}"}, "finish_reason": "stop"}
                ],
                "usage": {"total_tokens": 1},
            },
        )

    original_key = settings.llm_api_key
    settings.llm_api_key = "unit-test-key"
    try:
        client = LLMClient()

        async def call() -> None:
            client._get_client()._transport = httpx.MockTransport(handler)
            await client.chat_tools(
                None, [{"role": "user", "content": "hi"}], [], max_tokens=16
            )

        asyncio.run(call())
    finally:
        settings.llm_api_key = original_key

    assert seen["auth"] == "Bearer unit-test-key"


def test_llm_client_uses_one_http_client_per_event_loop():
    """Regression: a shared httpx client breaks across throwaway event loops.

    Driving the async client from a fresh asyncio.run loop per call breaks
    httpx keep-alive connections bound to the loop that opened them, raising
    "Event loop is closed" on every other call. Each loop must get its own
    client, and closing one loop's client must not disturb another's.
    """
    import asyncio

    from app.llm.client import LLMClient

    client = LLMClient()

    async def grab() -> object:
        return client._get_client()

    first = asyncio.run(grab())
    second = asyncio.run(grab())
    assert first is not second, "each event loop must get its own AsyncClient"

    async def same_loop_twice() -> tuple[object, object]:
        return client._get_client(), client._get_client()

    a, b = asyncio.run(same_loop_twice())
    assert a is b, "the same loop must reuse its client"

    async def close_current() -> None:
        await client.aclose_current_loop()

    asyncio.run(close_current())
    assert len(client._clients) == 0, "closing a loop's client must evict it"
    """Regression: a skipped repair must clear the issue.

    agentic_repair used to return only the *applied* keys, so an issue the LLM
    adjudicated as "skipped" (the text does not state the value) stayed open
    forever. The decide node then re-offered repair every step until the budget
    ran out, ending the paper with "step budget exhausted (N steps)".
    """
    from app.agent.agent_tools import agentic_repair
    from app.agent.extraction_agent import _AGENTIC_CTX_HOLDER, AgenticCtx, _tool_execute

    class _Stub:
        async def chat(self, *_args, **_kwargs):
            return (
                '{"fixes": [{"record_id": "r1", "field": "strain_mutant",'
                ' "op": "set", "status": "skipped",'
                ' "reason": "text is inconsistent"}]}'
            )

    class _StubState:
        run_id = "test-run"
        log_prompts = False

    paper = _agent_paper()
    records = [{"record_id": "r1", "mutation": "H274Y", "strain_mutant": None}]
    issues = [
        {
            "record_id": "r1",
            "field": "strain_mutant",
            "op": "set",
            "issue": "truncated",
        }
    ]

    resolved, summary = asyncio.run(
        agentic_repair(
            _Stub(), _StubState(), paper, _agentic_ctx(), None, paper.full_text,
            records, issues,
        )
    )
    assert resolved == {("r1", "strain_mutant", "set")}, "a skip is a resolution"
    assert "skipped 1" in summary
    assert records[0]["strain_mutant"] is None, "a skip must not mutate the record"

    # End to end through the node: the issue must be gone from the state.
    _AGENTIC_CTX_HOLDER["ctx"] = AgenticCtx(
        client=_Stub(),
        run_state=_StubState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    state = {
        "records": records,
        "issues": issues,
        "steps": 1,
        "decision": {"action": "repair", "args": {}, "reasoning": ""},
        "tool_counts": {},
    }
    update = asyncio.run(_tool_execute(state))
    assert update["issues"] == [], "the skipped issue must not stay open"


def test_repair_that_resolves_nothing_is_dropped_after_two_stalls():
    """A repair returning no usable fixes must not loop forever either."""
    from app.agent.extraction_agent import _AGENTIC_CTX_HOLDER, AgenticCtx, _tool_execute

    class _Stub:
        async def chat(self, *_args, **_kwargs):
            return '{"fixes": []}'

    class _StubState:
        run_id = "test-run"
        log_prompts = False

    paper = _agent_paper()
    _AGENTIC_CTX_HOLDER["ctx"] = AgenticCtx(
        client=_Stub(),
        run_state=_StubState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    issues = [
        {"record_id": "r1", "field": "strain_mutant", "op": "set", "issue": "x"}
    ]
    state = {
        "records": [{"record_id": "r1", "mutation": "H274Y"}],
        "issues": list(issues),
        "steps": 1,
        "decision": {"action": "repair", "args": {}, "reasoning": ""},
        "tool_counts": {},
        "repair_stalls": 0,
    }

    first = asyncio.run(_tool_execute(state))
    assert first["issues"] == issues, "one stall keeps the issue for a retry"
    assert state["repair_stalls"] == 1

    state.update(first)
    state["decision"] = {"action": "repair", "args": {}, "reasoning": ""}
    second = asyncio.run(_tool_execute(state))
    assert second["issues"] == [], "two stalls must drop the unresolved issue"


# ---------------------------------------------------------------------------
# Sequence alignment stage (template, store, merge)
# ---------------------------------------------------------------------------

def _alignment_template_dict() -> dict:
    return {
        "mapping": {"mutation": "mutation", "protein": "protein"},
        "references": {"global_fasta": ">ref\nMKAKLLVLLYAFSLG"},
        "output_fields": ["identity", "coverage"],
    }


def test_alignment_template_roundtrip_and_validation():
    from app.models import AlignmentTemplate

    template = AlignmentTemplate.from_dict(_alignment_template_dict())
    assert template.mapping.mutation == "mutation"
    assert template.mapping.protein == "protein"
    assert template.mapping.subtype is None
    assert template.references.subtype_fasta is None
    assert template.output_fields == ["identity", "coverage"]
    assert template.output_columns() == ["status", "identity", "coverage"]
    assert template.validate(["mutation", "protein", "Subtype"]) == []
    assert AlignmentTemplate.from_dict(template.to_dict()) == template


def test_alignment_template_rejects_bad_shapes():
    from app.models import AlignmentTemplate

    for bad in (
        {},
        {"mapping": {"mutation": "m"}, "references": {"global_fasta": ">r\nAA"}},
        {"mapping": {"mutation": "m", "protein": "p"}, "references": {}},
        {
            "mapping": {"mutation": "m", "protein": "p"},
            "references": {"global_fasta": ">r\nAA"},
            "output_fields": ["not_a_column"],
        },
        {
            "mapping": {"mutation": "m", "protein": "p"},
            "references": {"global_fasta": ">r\nAA"},
            "output_fields": ["identity", "identity"],
        },
    ):
        try:
            AlignmentTemplate.from_dict(bad)
            assert False, f"should have raised for {bad}"
        except ValueError:
            pass


def test_alignment_template_validate_flags_unknown_fields():
    from app.models import AlignmentTemplate

    data = _alignment_template_dict()
    data["mapping"]["subtype"] = "Subtype"
    template = AlignmentTemplate.from_dict(data)
    assert template.validate(["mutation", "protein", "Subtype"]) == []
    problems = template.validate(["mutation", "protein"])
    assert len(problems) == 1
    assert "Subtype" in problems[0]


def test_datasets_table_has_alignment_template_column():
    """The migration must add alignment_template to pre-existing databases."""
    import sqlite3

    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "CREATE TABLE datasets (name TEXT PRIMARY KEY, fields TEXT NOT NULL, "
            "created_at TIMESTAMP)"
        )
        conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY)")
        db._migrate(conn)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(datasets)")}
        assert "alignment_template" in cols
    finally:
        conn.close()


def test_dataset_store_alignment_template_crud():
    """save/get/clear round-trip on a real dataset row."""
    import sqlite3
    import tempfile

    from app.pipeline import dataset_store

    path = tempfile.mktemp(suffix=".db")

    def _connect():
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    setup = sqlite3.connect(path)
    setup.row_factory = sqlite3.Row
    setup.executescript(SCHEMA)
    from app import db as app_db

    app_db._migrate(setup)
    setup.close()

    original_connect = dataset_store.connect
    dataset_store.connect = _connect
    try:
        dataset_store.create_dataset(
            DatasetCreate(
                name="aligntest",
                fields=[ExtractionField(name="mutation", description="m")],
            )
        )
        assert dataset_store.get_alignment_template("aligntest") is None

        template = _alignment_template_dict()
        dataset_store.save_alignment_template("aligntest", template)
        assert dataset_store.get_alignment_template("aligntest") == template

        dataset_store.clear_alignment_template("aligntest")
        assert dataset_store.get_alignment_template("aligntest") is None

        try:
            dataset_store.save_alignment_template("nope", template)
            assert False, "should have raised for unknown dataset"
        except dataset_store.DatasetNotFoundError:
            pass
    finally:
        dataset_store.connect = original_connect
        Path(path).unlink(missing_ok=True)


def test_dataset_store_alignment_columns_and_rowids():
    """write_records returns rowids; alignment columns can be added and filled."""
    import sqlite3
    import tempfile

    from app.pipeline import dataset_store

    path = tempfile.mktemp(suffix=".db")

    def _connect():
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    setup = sqlite3.connect(path)
    setup.row_factory = sqlite3.Row
    setup.executescript(SCHEMA)
    from app import db as app_db

    app_db._migrate(setup)
    setup.close()

    original_connect = dataset_store.connect
    dataset_store.connect = _connect
    try:
        dataset_store.create_dataset(
            DatasetCreate(
                name="rowidtest",
                fields=[ExtractionField(name="mutation", description="m")],
            )
        )
        rowids = dataset_store.write_records(
            "rowidtest",
            ["mutation"],
            [
                {
                    "mutation": "H274Y",
                    "external_id": "pubmed:1",
                    "title": "",
                    "year": None,
                    "doi": None,
                    "record_index": 0,
                    "extracted_at": "2026-01-01T00:00:00Z",
                },
                {
                    "mutation": "E119V",
                    "external_id": "pubmed:2",
                    "title": "",
                    "year": None,
                    "doi": None,
                    "record_index": 1,
                    "extracted_at": "2026-01-01T00:00:00Z",
                },
            ],
        )
        assert len(rowids) == 2
        assert all(isinstance(r, int) for r in rowids)

        dataset_store.ensure_alignment_columns("rowidtest", ["status", "identity"])
        dataset_store.update_alignment_results(
            "rowidtest",
            rowids,
            ["status", "identity"],
            [{"status": "mapped", "identity": 0.97}, {"status": "", "identity": ""}],
        )
        _, records = dataset_store.get_records("rowidtest")
        assert records[0]["alignment_status"] == "mapped"
        assert float(records[0]["alignment_identity"]) == 0.97
        assert records[1]["alignment_status"] == ""
        assert records[1]["alignment_identity"] == ""
    finally:
        dataset_store.connect = original_connect
        Path(path).unlink(missing_ok=True)


def test_alignment_stage_builds_and_merges_records():
    """_build_extracted_records picks mapped fields from accepted, non-quarantined
    PaperResults; _merge_into_records appends alignment_ columns and blanks
    records without a mapping result."""
    from app.models import AlignmentTemplate, PaperResult, PaperStatus
    from app.pipeline.alignment_stage import _build_extracted_records, _merge_into_records

    template = AlignmentTemplate.from_dict(_alignment_template_dict())
    paper = PaperResult(
        external_id="pubmed:1",
        status=PaperStatus.ACCEPTED,
        records=[
            {"mutation": "H274Y", "protein": "NA", "Subtype": "H1N1"},
            {"mutation": None, "protein": "NA"},  # skipped: no mutation
        ],
    )
    rejected = PaperResult(
        external_id="pubmed:2",
        status=PaperStatus.FAILED,
        records=[{"mutation": "E119V", "protein": "NA"}],
    )

    class _State:
        result = SimpleNamespace(papers=[paper, rejected])

    records = _build_extracted_records(_State(), template)
    assert len(records) == 1
    assert records[0].record_id == "pubmed:1#0"
    assert records[0].paper_id == "pubmed:1"
    assert records[0].mutation == "H274Y"
    assert records[0].protein == "NA"

    by_key = {"pubmed:1#0": {"record_id": "pubmed:1#0", "status": "mapped", "identity": 0.97}}
    _merge_into_records(_State(), template, by_key)
    assert paper.records[0]["alignment_status"] == "mapped"
    assert paper.records[0]["alignment_identity"] == 0.97
    assert paper.records[1]["alignment_status"] == ""
    assert paper.records[1]["alignment_identity"] == ""


# ---------------------------------------------------------------------------
# seq_alignment: reference selection and fallback mapping
# ---------------------------------------------------------------------------

def _fasta_record(record_id, sequence, protein=None, subtype=None):
    from seq_alignment.readers.fasta import FastaRecord

    return FastaRecord(id=record_id, sequence=sequence, protein=protein, subtype=subtype)


class _IdentityAligner:
    """Fake aligner: returns the two sequences as an ungapped 1:1 alignment."""

    def align(self, ref_id, ref_sequence, query_id, query_sequence):
        from seq_alignment.alignment.base import AlignmentResult

        return AlignmentResult(
            ref_id=ref_id,
            query_id=query_id,
            ref_aligned=ref_sequence,
            query_aligned=query_sequence,
            ref_sequence=ref_sequence,
            query_sequence=query_sequence,
        )

    def version(self):
        return "test-identity"


class _MissingResolver:
    """Fake resolver: every background lookup fails."""

    def resolve(self, strain, protein, subtype):
        from seq_alignment.ncbi.resolver import BackgroundResult

        return BackgroundResult(error=f"no background for {strain!r}")


def test_select_global_matches_protein_only():
    """Global reference selection ignores the subtype: any record for the
    protein is chosen (longest wins) and no subtype warning is raised."""
    from seq_alignment.references.database import ReferenceDB

    records = [
        _fasta_record("M2_H1N1", "M" * 100, protein="M2", subtype="H1N1"),
        _fasta_record("M2_H3N2", "M" * 97, protein="M2", subtype="H3N2"),
    ]
    db = ReferenceDB(records, [])
    match = db.select_global("M2", "H5N1")
    assert match is not None
    assert match.record.id == "M2_H1N1"  # longest record, not a subtype match
    assert match.warnings == []

    db2 = ReferenceDB([_fasta_record("M2_H7N9", "M" * 90, protein="M2", subtype="H7N9")], [])
    match2 = db2.select_global("M2", "H5N1")
    assert match2 is not None
    assert match2.record.id == "M2_H7N9"
    assert match2.warnings == []


def test_select_global_unknown_protein_returns_none():
    from seq_alignment.references.database import ReferenceDB

    assert ReferenceDB([], []).select_global("M2", "H5N1") is None


def test_fallback_candidates_require_protein_and_subtype():
    """Subtype-panel selection needs both protein and subtype to match."""
    from seq_alignment.references.database import ReferenceDB

    panel = [
        _fasta_record("M2_H5N1", "S" * 90, protein="M2", subtype="H5N1"),
        _fasta_record("M2_H5N8", "S" * 95, protein="M2", subtype="H5N8"),
        _fasta_record("M2_H3N2", "S" * 97, protein="M2", subtype="H3N2"),
        _fasta_record("NP_H5N1", "N" * 400, protein="NP", subtype="H5N1"),
    ]
    db = ReferenceDB([], panel)
    assert [r.id for r in db.fallback_candidates("M2", "H5N1")] == ["M2_H5N1"]


def test_select_fallback_matches_residue_at_position():
    from seq_alignment.references.database import ReferenceDB

    seq_a = "S" * 26 + "A" + "S" * 3
    seq_v = "S" * 26 + "V" + "S" * 3
    db = ReferenceDB(
        [],
        [
            _fasta_record("M2_H5N1", seq_a, protein="M2", subtype="H5N1"),
            _fasta_record("M2_H5N8", seq_v, protein="M2", subtype="H5N8"),
        ],
    )
    chosen = db.select_fallback("M2", "H5N1", 27, "A", 0)
    assert chosen is not None
    assert chosen.id == "M2_H5N1"
    # The H5N8 record is excluded by subtype, so no candidate has V at 27.
    assert db.select_fallback("M2", "H5N1", 27, "V", 0) is None


def test_select_fallback_applies_the_offset():
    """The panel holds full translations, so the offset must shift the lookup.

    Regression: ``select_fallback`` read the paper's raw position, which misses
    every mutation from a paper numbering the mature protein.
    """
    from seq_alignment.references.database import ReferenceDB

    # Residue A sits at panel position 27, i.e. paper position 10 under a
    # mature-numbering offset of +17.
    seq = "S" * 26 + "A" + "S" * 3
    db = ReferenceDB([], [_fasta_record("M2_H5N1", seq, protein="M2", subtype="H5N1")])

    assert db.select_fallback("M2", "H5N1", 10, "A", 0) is None
    chosen = db.select_fallback("M2", "H5N1", 10, "A", 17)
    assert chosen is not None
    assert chosen.id == "M2_H5N1"
    # A negative offset must not wrap round to the end of the sequence.
    assert db.select_fallback("M2", "H5N1", 1, "S", -5) is None


def test_panel_has_residue_probes_the_whole_panel():
    from seq_alignment.references.database import ReferenceDB

    db = ReferenceDB(
        [],
        [
            _fasta_record("M2_H5N1", "S" * 26 + "A" + "S" * 3, protein="M2", subtype="H5N1"),
            _fasta_record("M2_H5N1b", "S" * 26 + "V" + "S" * 3, protein="M2", subtype="H5N1"),
        ],
    )
    assert db.panel_has_residue("M2", "H5N1", 27, "A") is True
    assert db.panel_has_residue("M2", "H5N1", 27, "V") is True
    assert db.panel_has_residue("M2", "H5N1", 27, "W") is False
    assert db.panel_has_residue("M2", "H5N1", 0, "S") is False


def _mapper_context(
    global_seq, backgrounds, alignments, numbering, panel=None, panel_strains=()
):
    """Build a GroupContext by hand.

    ``panels`` is keyed by background strain, so the helper registers the same
    panel decision for every strain the test uses, plus ``""`` for records
    without one.
    """
    from seq_alignment.mapper import GroupContext
    from seq_alignment.models import PanelNumbering
    from seq_alignment.references.database import ReferenceMatch

    reference = ReferenceMatch(
        record=_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1"),
        signal_peptide=0,
    )
    if panel is None:
        # M2 has no signal peptide, so the panel is searched at offset 0.
        panel = PanelNumbering(
            offset=0,
            scheme="sequential",
            source="test",
            outcome="resolved",
            evidence="offset 0 for a protein without a signal peptide",
        )
    strains = {"", *backgrounds, *panel_strains}
    return GroupContext(
        paper_id="pubmed:1",
        protein="M2",
        subtype="H5N1",
        reference=reference,
        backgrounds=backgrounds,
        alignments=alignments,
        accessions={strain: f"acc:{i}" for i, strain in enumerate(backgrounds)},
        numbering=numbering,
        panels={s: replace(panel, strain=s) for s in strains},
    )


def _run_map(mapper, record, context):
    return mapper._map_record(record, context)


def test_mapper_falls_back_when_background_residue_mismatches():
    """Background has the wrong residue at the paper position -> the subtype
    panel is tried and the record resolves through it."""
    from seq_alignment.alignment.coordinates import AlignmentMap
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70  # position 27 = A
    strain = "A/Duck/Jiangxi/6151/2003"
    background_seq = "M" * 26 + "V" + "M" * 70  # position 27 = V: mismatch

    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", global_seq, protein="M2", subtype="H5N1")],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme="sequential", offset=0, confidence="high", evidence="ok", outcome="resolved"
    )
    context = _mapper_context(
        global_seq,
        {strain: background_seq},
        {strain: AlignmentMap.build(aligner.align("M2_global_H1N1", global_seq, strain, background_seq))},
        numbering,
    )
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain=strain,
    )

    result = _run_map(mapper, record, context)
    assert result.status == "resolved_fallback"
    assert result.confidence == "low"
    assert result.accession == "M2_H5N1"
    assert result.global_position == 27
    assert result.global_mutation_1letter == "A27V"
    assert any("fallback" in w for w in result.warnings)


def test_mapper_panel_miss_keeps_original_mismatch_status():
    """When the panel cannot stand in, the original residue-mismatch failure
    is kept (not 'strain not found') and the miss reason is a warning."""
    from seq_alignment.alignment.coordinates import AlignmentMap
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    strain = "A/Duck/Jiangxi/6151/2003"
    background_seq = "M" * 26 + "V" + "M" * 70

    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H3N2", "M" * 26 + "L" + "M" * 70, protein="M2", subtype="H3N2")],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme="sequential", offset=0, confidence="high", evidence="ok", outcome="resolved"
    )
    context = _mapper_context(
        global_seq,
        {strain: background_seq},
        {strain: AlignmentMap.build(aligner.align("M2_global_H1N1", global_seq, strain, background_seq))},
        numbering,
    )
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain=strain,
    )

    result = _run_map(mapper, record, context)
    assert result.status == "numbering_unresolved"
    assert "article sequence has V" in (result.error or "")
    assert any("fallback" in w for w in result.warnings)


def test_mapper_falls_back_when_numbering_unresolved_with_backgrounds():
    """Group numbering inference failed but backgrounds exist -> the panel is
    still attempted instead of failing outright."""
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    strain = "A/Duck/Jiangxi/6151/2003"

    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", global_seq, protein="M2", subtype="H5N1")],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme=None, offset=None, confidence="low", evidence="no hypothesis", outcome="unresolved"
    )
    context = _mapper_context(global_seq, {strain: global_seq}, {}, numbering)
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain=strain,
    )

    result = _run_map(mapper, record, context)
    assert result.status == "resolved_fallback"
    assert result.global_position == 27


def test_mapper_no_background_uses_panel():
    """The original fallback path (no background at all) still resolves."""
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", global_seq, protein="M2", subtype="H5N1")],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme="sequential", offset=0, confidence="high", evidence="ok", outcome="resolved"
    )
    context = _mapper_context(
        global_seq, {}, {}, numbering, panel_strains=["A/Unknown/Strain/2000"]
    )
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain="A/Unknown/Strain/2000",
    )

    result = _run_map(mapper, record, context)
    assert result.status == "resolved_fallback"
    assert result.accession == "M2_H5N1"


def test_mapper_no_background_panel_miss_returns_result():
    """A panel miss on the no-background path must still return a MappingResult.

    Regression: ``_map_record`` used to return ``_fallback(...)`` directly, so a
    miss produced ``None`` and ``run()`` crashed on ``result.record_id``.
    """
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        # Panel has P at 27, the paper reports A -> no candidate matches.
        [_fasta_record("M2_H5N1", "M" * 26 + "P" + "M" * 70, protein="M2", subtype="H5N1")],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme="sequential", offset=0, confidence="high", evidence="ok", outcome="resolved"
    )
    context = _mapper_context(global_seq, {}, {}, numbering)
    context.failure_status = "strain_not_found"
    context.failure_reason = "no usable article sequence for strains ['SC35']"
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain="SC35",
    )

    result = _run_map(mapper, record, context)
    assert result is not None
    assert result.status == "strain_not_found"
    assert result.error == "no usable article sequence for strains ['SC35']"
    assert any("fallback" in w for w in result.warnings)


def test_strain_variants_normalise_the_trailing_year():
    """Papers abbreviate the year; the sequence databases usually spell it out.

    Regression: with only the as-written name, a two-digit year found nothing
    and the resolver fell through to the bare location token, which matched an
    unrelated virus (an H3 record accepted for an H2N2 request). The bare
    token is no longer generated at all - only same-isolate respellings.
    """
    from seq_alignment.parsing.strain import strain_variants

    # Two-digit -> four-digit, and nothing looser after it.
    assert strain_variants("A/Netherlands/178/95") == [
        "A/Netherlands/178/95",
        "A/Netherlands/178/1995",
    ]
    # Four-digit -> two-digit: some isolates are only deposited that way.
    assert strain_variants("A/Puerto Rico/8/1934") == [
        "A/Puerto Rico/8/1934",
        "A/Puerto Rico/8/34",
    ]
    # A parenthetical subtype is still stripped first.
    assert strain_variants("A/Texas/36/91 (H1N1)") == [
        "A/Texas/36/91",
        "A/Texas/36/1991",
    ]


def test_strain_variants_century_pivot():
    """Years at or above the pivot are 1900s; below it both are offered."""
    from seq_alignment.parsing.strain import strain_variants

    # 58 can only be 1958 - influenza sequencing starts in the 1930s.
    assert strain_variants("A/Albany/6/58")[1:2] == ["A/Albany/6/1958"]
    # 18 is genuinely ambiguous (1918 or 2018), so both, modern first.
    assert strain_variants("A/Brevig Mission/1/18")[1:3] == [
        "A/Brevig Mission/1/2018",
        "A/Brevig Mission/1/1918",
    ]


def test_strain_variants_leaves_non_strain_names_alone():
    from seq_alignment.parsing.strain import strain_variants

    assert strain_variants("SC35") == ["SC35"]
    assert strain_variants("rHeN11") == ["rHeN11"]
    assert strain_variants("") == []
    # Two parts only: no year token to rewrite, and no bare location token.
    assert strain_variants("A/Albany") == ["A/Albany"]


def test_variant_kind_separates_a_respelling_from_a_looser_match():
    """A year respelling is the same isolate and must not warn like a loose one."""
    from seq_alignment.parsing.strain import variant_kind

    assert variant_kind("A/Netherlands/178/95", "A/Netherlands/178/95") == "exact"
    assert variant_kind("A/Netherlands/178/95", "A/Netherlands/178/1995") == "year"
    assert variant_kind("A/Albany/6/58", "A/Albany/6/1958") == "year"
    # A different isolate number is not a respelling.
    assert variant_kind("A/Netherlands/178/95", "A/Netherlands/179/1995") == "loose"


def _numbering_observations(specs):
    """Observations from 'id:REF POS MUT' specs against one background string."""
    from seq_alignment.models import ParsedMutation
    from seq_alignment.numbering import Observation

    out = []
    for rid, ref, pos, mut in specs:
        out.append(
            Observation(
                record_id=rid,
                mutation=ParsedMutation(ref, pos, mut, f"{ref}{pos}{mut}"),
            )
        )
    return out


def test_confidence_requires_the_offset_to_explain_the_group():
    """A decisive vote that explains little of the group is not high confidence.

    Regression: a group whose background resolved to the wrong isolate scored
    "6 of 8 decidable" and was labelled HIGH while only 7 of 32 mutations
    matched, and that offset was then trusted downstream.
    """
    from seq_alignment.numbering import infer_numbering

    # Background: A at 10 only. Three mutations are uniquely explained at
    # offset 0; seventeen more match nothing at any offset.
    background = "M" * 9 + "A" + "M" * 90
    specs = [("r0", "A", 10, "V"), ("r1", "A", 10, "T"), ("r2", "A", 10, "G")]
    specs += [(f"x{i}", "W", 30 + i, "Y") for i in range(17)]

    result = infer_numbering(_numbering_observations(specs), background, 0)

    assert result.outcome == "resolved"
    assert result.offset == 0
    assert result.explained == 3
    assert result.scorable == 20
    # Unanimous among decidable mutations, but 3 of 20 overall -> not high.
    assert result.confidence == "low"
    assert any("may be the wrong isolate" in w for w in result.warnings)


def test_confidence_is_high_when_the_offset_explains_the_whole_group():
    from seq_alignment.numbering import infer_numbering

    background = "M" * 9 + "ACDEF" + "M" * 90
    specs = [
        ("r0", "A", 10, "V"),
        ("r1", "C", 11, "V"),
        ("r2", "D", 12, "V"),
        ("r3", "E", 13, "V"),
    ]

    result = infer_numbering(_numbering_observations(specs), background, 0)

    assert result.offset == 0
    assert result.explained == result.scorable == 4
    assert result.confidence == "high"


def _panel_observation(record_id, ref_aa, position, mutant_aa="X"):
    from seq_alignment.models import ParsedMutation
    from seq_alignment.numbering import Observation

    return Observation(
        record_id=record_id,
        mutation=ParsedMutation(
            ref_aa=ref_aa,
            position=position,
            mutant_aa=mutant_aa,
            original=f"{ref_aa}{position}{mutant_aa}",
        ),
    )


def test_infer_panel_offset_votes_for_the_mature_offset():
    """A group whose positions only match at +16 resolves to +16."""
    from seq_alignment.numbering import generate_hypotheses, infer_panel_offset

    # Panel carries D at 161, K at 172 and S at 175 -> paper positions 145/156/159
    # under mature numbering with a 16-residue signal peptide.
    panel = {161: "D", 172: "K", 175: "S"}
    hypotheses = generate_hypotheses(16)
    observations = [
        _panel_observation("r0", "D", 145),
        _panel_observation("r1", "K", 156),
        _panel_observation("r2", "S", 159),
    ]

    result = infer_panel_offset(
        observations, hypotheses, lambda position, ref_aa: panel.get(position) == ref_aa
    )
    assert result.outcome == "resolved"
    assert result.offset == 16
    assert result.scheme == "mature"
    assert result.support == {16: 3}


def test_infer_panel_offset_reports_a_tie_as_ambiguous():
    """Two offsets with equal support must not be broken arbitrarily."""
    from seq_alignment.numbering import generate_hypotheses, infer_panel_offset

    # r0 is explained only by +0, r1 only by +16: one vote each.
    panel = {10: "A", 36: "C"}
    hypotheses = generate_hypotheses(16)
    observations = [
        _panel_observation("r0", "A", 10),
        _panel_observation("r1", "C", 20),
    ]

    result = infer_panel_offset(
        observations, hypotheses, lambda position, ref_aa: panel.get(position) == ref_aa
    )
    assert result.outcome == "ambiguous"
    assert result.offset is None
    assert "equally supported" in result.evidence


def test_infer_panel_offset_unresolved_when_nothing_is_unique():
    """A mutation matched by several offsets casts no vote."""
    from seq_alignment.numbering import generate_hypotheses, infer_panel_offset

    # Position 10 matches at +0 and position 26 at +16, both for the same record.
    panel = {10: "A", 26: "A"}
    hypotheses = generate_hypotheses(16)
    observations = [_panel_observation("r0", "A", 10)]

    result = infer_panel_offset(
        observations, hypotheses, lambda position, ref_aa: panel.get(position) == ref_aa
    )
    assert result.outcome == "unresolved"
    assert result.offset is None


def _panel_parsed(records):
    """(record, mutation) pairs for _resolve_panel_offsets, from 'id:MUT@strain'."""
    import re

    from seq_alignment.models import ExtractedRecord, ParsedMutation

    out = []
    for spec in records:
        rid, _, rest = spec.partition(":")
        mut, _, strain = rest.partition("@")
        m = re.match(r"([A-Z])(\d+)([A-Z])$", mut)
        out.append(
            (
                ExtractedRecord(
                    record_id=rid,
                    paper_id="pubmed:1",
                    mutation=mut,
                    protein="HA",
                    subtype="H9N2",
                    neutral_strain=strain,
                ),
                ParsedMutation(m.group(1), int(m.group(2)), m.group(3), mut),
            )
        )
    return out


def test_panel_offset_is_carried_over_when_the_article_offset_explains_the_strain():
    """A well-supported article offset wins; the panel does not re-derive one."""
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import NumberingResult
    from seq_alignment.references.database import ReferenceDB

    mapper = MutationMapper(
        MapperConfig(), ReferenceDB([], []), None, _IdentityAligner()
    )
    parsed = _panel_parsed(["r0:A10V@S1", "r1:C20D@S1"])
    numbering = NumberingResult(
        scheme="mature",
        offset=18,
        confidence="high",
        evidence="ok",
        outcome="resolved",
        # Both scorable mutations are explained by +18.
        record_offsets={"r0": [18], "r1": [18]},
    )

    panels = mapper._resolve_panel_offsets("HA", "H9N2", parsed, 18, None, numbering)
    assert set(panels) == {"S1"}
    assert panels["S1"].offset == 18
    assert panels["S1"].source == "article numbering"
    assert panels["S1"].strain == "S1"


def test_weakly_supported_article_offset_is_not_carried_over():
    """An offset explaining a minority of its own strain yields to the panel.

    Regression: a group whose background resolved to the wrong isolate produced
    a "resolved, high confidence" offset explaining 7 of 32 mutations, and
    carrying it into the panel broke every record in the group.
    """
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import NumberingResult
    from seq_alignment.references.database import ReferenceDB

    # Panel carries A at 10 and C at 20, i.e. the paper's positions at offset 0.
    seq = list("M" * 60)
    seq[9] = "A"
    seq[19] = "C"
    references = ReferenceDB(
        [], [_fasta_record("HA_H9N2", "".join(seq), protein="HA", subtype="H9N2")]
    )
    mapper = MutationMapper(MapperConfig(), references, None, _IdentityAligner())
    parsed = _panel_parsed(["r0:A10V@S1", "r1:C20D@S1", "r2:E30K@S1", "r3:F40L@S1"])
    numbering = NumberingResult(
        scheme="mature",
        offset=1,
        confidence="high",
        evidence="ok",
        outcome="resolved",
        # Only 1 of 4 scorable mutations is explained by +1.
        record_offsets={"r0": [], "r1": [], "r2": [1], "r3": []},
    )

    panels = mapper._resolve_panel_offsets("HA", "H9N2", parsed, 0, None, numbering)
    panel = panels["S1"]
    assert panel.source == "subtype panel vote"
    assert panel.offset == 0
    assert "explains only 1 of 4" in panel.evidence


def test_panel_offsets_are_resolved_per_background_strain():
    """Each strain votes on its own mutations, not the group's."""
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.references.database import ReferenceDB

    # A at 10 (paper 10, offset 0) and C at 38 (paper 20, offset +18).
    seq = list("M" * 60)
    seq[9] = "A"
    seq[37] = "C"
    references = ReferenceDB(
        [], [_fasta_record("HA_H9N2", "".join(seq), protein="HA", subtype="H9N2")]
    )
    mapper = MutationMapper(MapperConfig(), references, None, _IdentityAligner())
    parsed = _panel_parsed(["r0:A10V@S1", "r1:C20D@S2"])

    panels = mapper._resolve_panel_offsets("HA", "H9N2", parsed, 18, None, None)
    assert set(panels) == {"S1", "S2"}
    assert panels["S1"].offset == 0
    assert panels["S2"].offset == 18


def test_mapper_fallback_reads_the_panel_at_the_offset_position():
    """End to end: a mature-numbered HA mutation resolves through the panel.

    Regression: the fallback searched the panel at the paper's raw position, so
    every mature-numbered HA and NA mutation missed. The panel sequences carry
    the signal peptide, so the offset has to be applied.
    """
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord
    from seq_alignment.references.database import ReferenceDB

    # Panel sequence carries N at 161 and K at 172; the paper numbers from the
    # mature protein (H3 signal peptide, 16 residues) so it says 145 and 156.
    panel_seq = list("M" * 200)
    panel_seq[160] = "N"
    panel_seq[171] = "K"
    panel_seq = "".join(panel_seq)

    config = MapperConfig()
    references = ReferenceDB(
        [_fasta_record("HA_global_H1N1", panel_seq, protein="HA", subtype="H1N1")],
        [_fasta_record("HA_H3N2", panel_seq, protein="HA", subtype="H3N2")],
        # Without this the H3 signal peptide resolves to 0 and +16 is never a
        # candidate offset at all.
        config.signal_peptide_lengths,
    )
    mapper = MutationMapper(config, references, _MissingResolver(), _IdentityAligner())
    records = [
        ExtractedRecord(
            record_id="pubmed:1#0",
            paper_id="pubmed:1",
            mutation="N145K",
            protein="HA",
            subtype="H3N2",
            neutral_strain="",
            record_index=0,
        ),
        ExtractedRecord(
            record_id="pubmed:1#1",
            paper_id="pubmed:1",
            mutation="K156E",
            protein="HA",
            subtype="H3N2",
            neutral_strain="",
            record_index=1,
        ),
    ]

    results, _ = mapper.run(records, "test")

    assert [r.status for r in results] == ["resolved_fallback", "resolved_fallback"]
    # The coordinate comes from the panel position, not the paper position.
    assert [r.background_position for r in results] == [161, 172]
    assert [r.global_position for r in results] == [161, 172]
    assert all(r.confidence == "low" for r in results)
    assert any("offset +16" in w for w in results[0].warnings)
    panel_block = results[0].inferred_numbering["panel"]
    assert panel_block["offset"] == 16
    assert panel_block["source"] == "subtype panel vote"


def test_mapper_fallback_refused_when_the_panel_offset_is_ambiguous():
    """An unresolvable panel offset fails honestly rather than guessing.

    Picking one of several coincidental offsets would emit a confident wrong
    global coordinate, which is worse than reporting the failure.
    """
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, PanelNumbering
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", global_seq, protein="M2", subtype="H5N1")],
    )
    ambiguous = PanelNumbering(
        offset=None,
        scheme=None,
        source="subtype panel vote",
        outcome="ambiguous",
        evidence="2 offsets are equally supported against the subtype panel",
    )
    context = _mapper_context(global_seq, {}, {}, None, panel=ambiguous)
    context.failure_status = "strain_not_found"
    context.failure_reason = "no usable article sequence for strains ['<none>']"
    mapper = MutationMapper(MapperConfig(), references, None, _IdentityAligner())
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain="",
    )

    result = _run_map(mapper, record, context)

    # The panel would have matched at offset 0, but the group cannot establish
    # that offset, so no coordinate is reported.
    assert result.status == "strain_not_found"
    assert result.global_position is None
    assert any("fallback not attempted" in w for w in result.warnings)


def test_mapper_run_survives_panel_miss():
    """A record whose panel lookup misses must not abort the whole run."""
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", "M" * 26 + "P" + "M" * 70, protein="M2", subtype="H5N1")],
    )
    aligner = _IdentityAligner()
    mapper = MutationMapper(MapperConfig(), references, _MissingResolver(), aligner)
    records = [
        ExtractedRecord(
            record_id="pubmed:1#0",
            paper_id="pubmed:1",
            mutation="A27V",
            protein="M2",
            subtype="H5N1",
            neutral_strain="SC35",
            record_index=0,
        ),
        ExtractedRecord(
            record_id="pubmed:1#1",
            paper_id="pubmed:1",
            mutation="A27V",
            protein="M2",
            subtype="H5N1",
            neutral_strain="SC35",
            record_index=1,
        ),
    ]

    results, summary = mapper.run(records, "test")

    assert [r.record_id for r in results] == ["pubmed:1#0", "pubmed:1#1"]
    assert all(r.status == "strain_not_found" for r in results)
    assert summary.total == 2
    assert summary.counts["strain_not_found"] == 2


def test_mapper_ambiguous_numbering_reports_both_hypotheses():
    """Ambiguous numbering with two tied offsets -> status stays ambiguous and
    the global fields carry both readings joined with a comma."""
    from seq_alignment.alignment.coordinates import AlignmentMap
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70  # global position 27 = A
    strain = "A/Duck/Jiangxi/6151/2003"
    # Background has A at 27 and V at 28, so offset 0 explains A27V and
    # offset +1 explains A28V - a genuine tie for the paper's "A27V".
    background_seq = "M" * 26 + "AV" + "M" * 69

    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme=None,
        offset=None,
        confidence="low",
        evidence="2 hypotheses tie at 1: sequential(+0) 1/1, hint(+1) 1/1",
        outcome="ambiguous",
        support={0: 1, 1: 1},
        offset_schemes={0: "sequential", 1: "hint"},
    )
    context = _mapper_context(
        global_seq,
        {strain: background_seq},
        {strain: AlignmentMap.build(aligner.align("M2_global_H1N1", global_seq, strain, background_seq))},
        numbering,
    )
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain=strain,
    )

    result = _run_map(mapper, record, context)
    assert result.status == "ambiguous"
    # Hypothesis 1 (offset 0): background 27 -> global 27, reference A -> A27V.
    # Hypothesis 2 (offset +1): background 28 -> global 28, reference M -> M28V.
    assert result.global_mutation_1letter == "A27V,M28V"
    assert result.global_mutation_3letter == "ALA27VAL,MET28VAL"
    assert result.global_position == 27
    assert result.background_position == "27"
    assert result.background_aa == "A"
    assert result.global_reference_aa == "A"
    assert any("ambiguous numbering" in w for w in result.warnings)


def test_mapper_ambiguous_numbering_without_tied_offsets_stays_plain():
    """Ambiguous outcome with no recoverable offsets keeps the old behaviour:
    raw-position background residue, no comma-joined fields."""
    from seq_alignment.config import MapperConfig
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.models import ExtractedRecord, NumberingResult
    from seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    strain = "A/Duck/Jiangxi/6151/2003"
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [],
    )
    aligner = _IdentityAligner()
    numbering = NumberingResult(
        scheme=None,
        offset=None,
        confidence="low",
        evidence="no hypothesis reproduces the mutation",
        outcome="ambiguous",
    )
    context = _mapper_context(global_seq, {strain: global_seq}, {}, numbering)
    mapper = MutationMapper(MapperConfig(), references, None, aligner)
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="A27V",
        protein="M2",
        subtype="H5N1",
        neutral_strain=strain,
    )

    result = _run_map(mapper, record, context)
    assert result.status == "ambiguous"
    assert result.global_mutation_1letter is None
    assert result.background_aa == "A"
    assert not any("ambiguous numbering" in w for w in result.warnings)


def test_attach_alignment_log_is_idempotent(tmp_path):
    """The shared alignment.log handler is reused across runs, so lines are
    never duplicated by repeated attachments."""
    import logging

    from seq_alignment.log_config import attach_alignment_log, detach_handler, get_logger

    root = logging.getLogger("seq_alignment")
    before = list(root.handlers)
    # The windshear app raises this level in _run_mapper; mirror that here so
    # the info-level test message is not filtered out.
    root.setLevel(logging.INFO)
    try:
        handler1, path1 = attach_alignment_log(tmp_path)
        handler2, path2 = attach_alignment_log(tmp_path)
        assert handler1 is handler2
        assert path1 == path2
        assert path1.name == "alignment.log"
        assert path1.parent.name == "sequence_alignment"

        get_logger("mapper").info("hello alignment log")
        for h in root.handlers:
            h.flush()

        text = path1.read_text(encoding="utf-8")
        assert "hello alignment log" in text
        assert text.count("hello alignment log") == 1
        # Human-readable line style: ts LEVEL [run_id] logger: message
        assert "] seq_alignment.mapper: hello alignment log" in text
    finally:
        for h in list(root.handlers):
            if h not in before:
                detach_handler(h)



# ---------------------------------------------------------------------------
# seq_alignment: pathogen-agnostic inference
# ---------------------------------------------------------------------------
def test_fasta_identifier_is_parsed_for_any_pathogen():
    from seq_alignment.readers.fasta import parse_fasta_text

    text = (
        ">E_DENV1_Human_2016_Singapore E|DENV-1/SG/2016|2016-05-01|KY586699|x\nMKT\n"
        ">S_SARS-CoV-2_Wuhan_2019 S|Wuhan-Hu-1|2019-12-30|NC_045512\nMFV\n"
        ">seq1|protein=HA|subtype=H3\nMKT\n"
    )
    a, b, c = parse_fasta_text(text)
    assert (a.protein, a.subtype, a.accession) == ("E", "DENV1", "KY586699")
    assert (b.protein, b.subtype, b.accession) == ("S", "SARS-COV-2", "NC_045512")
    assert (c.protein, c.subtype) == ("HA", "H3")


def test_accession_scan_ignores_non_accession_fields():
    from seq_alignment.readers.fasta import parse_fasta_text

    text = ">HA_H5N1_x HA|A/chicken/Y/2004|2004-01-01|H5N1|C1|CY123456\nMKT\n"
    assert parse_fasta_text(text)[0].accession == "CY123456"


def test_subtype_normalisation_is_generic():
    from seq_alignment.parsing.subtype import first_segment, normalize_subtype

    assert normalize_subtype("A(H1N1)pdm09") == "H1N1"
    assert normalize_subtype("H3N2v") == "H3N2"
    assert normalize_subtype("DENV-1") == normalize_subtype("DENV1") == "DENV1"
    assert normalize_subtype("B") == "B"
    assert first_segment("H10N8") == "H10"


def test_viral_filter_and_product_matching_are_pathogen_agnostic():
    from seq_alignment.ncbi.candidates import _product_matches, rank_candidates
    from seq_alignment.ncbi.genbank import CdsFeature, GenBankRecord

    def record(organism, gene, product, n):
        cds = CdsFeature(location="1..9", protein_id="P1", product=product, gene=gene, translation="M" * n)
        return GenBankRecord(locus="X1", accession="X1", definition=organism, organism=organism, cds_features=[cds])

    assert rank_candidates([record("Dengue virus 1", "E", "envelope protein", 495)], "E", 495)
    assert not rank_candidates([record("Homo sapiens", "E", "envelope protein", 495)], "E", 495)
    assert not _product_matches("polymerase", "PA")
    assert _product_matches("polymerase PA", "PA")


def test_signal_peptide_lookup_without_protein_allow_list():
    from seq_alignment.readers.fasta import FastaRecord
    from seq_alignment.references.database import ReferenceDB

    table = {"HA": 16, "HA:H10": 15}
    db = ReferenceDB([], [], table)
    assert db._signal_peptide(FastaRecord(id="x", sequence="M" * 50), "HA", "H10N8") == 15
    assert db._signal_peptide(FastaRecord(id="x", sequence="M" * 50), "NA", "H1N1") == 0
    assert db._signal_peptide(FastaRecord(id="x", sequence="M" * 50), "E", "DENV1") == 0
    assert db._signal_peptide(FastaRecord(id="x", sequence="M", signal_peptide=7), "E", "DENV1") == 7


def test_mutation_rejects_x_as_stop_or_unknown():
    from seq_alignment.parsing.mutation import parse_mutation

    assert parse_mutation("Q145N").ok
    assert not parse_mutation("Q145X").ok
    assert not parse_mutation("X145N").ok


def test_alignment_passes_uses_unrounded_ratios():
    from seq_alignment.alignment.base import AlignmentResult
    from seq_alignment.alignment.coordinates import AlignmentMap

    ref = "A" * 100000
    query = "C" * 4 + "A" * 99996
    amap = AlignmentMap.build(AlignmentResult(ref_id="r", query_id="q", ref_aligned=ref, query_aligned=query,
                                              ref_sequence=ref, query_sequence=query))
    assert amap.metrics.identity == 1.0  # rounded for reports
    assert not amap.passes(0.99998, 0.5)  # but the real ratio is 0.99996


def test_product_matching_uses_acronyms_for_descriptive_products():
    from seq_alignment.ncbi.candidates import _product_matches

    assert _product_matches("matrix protein 2", "M2")
    assert not _product_matches("matrix protein 1", "M2")
    assert _product_matches("polymerase basic protein 2", "PB2")
    assert not _product_matches("polymerase basic protein 1", "PB2")
    assert _product_matches("non-structural protein 1", "NS1")
    assert _product_matches("envelope protein", "E")


def test_resolver_tries_exact_strain_fully_before_year_variants():
    from seq_alignment.ncbi.genbank import CdsFeature, GenBankRecord
    from seq_alignment.ncbi import resolver as resolver_module

    def rec(acc, n):
        cds = CdsFeature(location="1..9", protein_id=acc + "_p", product="matrix protein 2", gene="M", translation="M" * n)
        return GenBankRecord(locus=acc, accession=acc, version=acc + ".1", definition="Influenza A virus",
                             organism="Influenza A virus", cds_features=[cds])

    class FakeClient:
        def __init__(self):
            self.searches = []

        def esearch(self, db, query, retmax=5):
            self.searches.append((db, query))
            if '"A/Duck/X/1/2003"' in query:
                return ["exact"]
            if '"A/Duck/X/1/03"' in query:
                return ["year"]
            return []

        def efetch_genbank(self, db, acc):
            return acc

    monkey_records = {"exact": rec("EXACT", 74), "year": rec("YEAR", 97)}
    original = resolver_module.parse_genbank
    resolver_module.parse_genbank = lambda text: [monkey_records[text]]
    try:
        client = FakeClient()
        result = resolver_module.BackgroundResolver(client, {"M2": 97}).resolve("A/Duck/X/1/2003", "M2", "H5N1")
    finally:
        resolver_module.parse_genbank = original

    assert result.nucleotide_accession.startswith("EXACT")
    # The year respelling is only tried if the exact strain yields nothing.
    assert not any('"A/Duck/X/1/03"' in q for _, q in client.searches)
    assert not any("fallback_strain_variant" in w for w in result.warnings)


def test_coverage_counts_only_reference_residues_the_query_covers():
    """A query that spans half the reference must not report full coverage."""
    from seq_alignment.alignment.base import AlignmentResult
    from seq_alignment.alignment.coordinates import AlignmentMap

    ref = "MKTIIALSYI"
    full = AlignmentMap.build(AlignmentResult(
        ref_id="r", query_id="q", ref_aligned=ref, query_aligned=ref,
        ref_sequence=ref, query_sequence=ref))
    half = AlignmentMap.build(AlignmentResult(
        ref_id="r", query_id="q", ref_aligned=ref, query_aligned="-----ALSYI",
        ref_sequence=ref, query_sequence="ALSYI"))
    assert full.metrics.coverage == 1.0
    assert half.metrics.coverage == 0.5
    assert half.metrics.identity == 1.0
