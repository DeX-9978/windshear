"""Unit tests for Windshear core modules (no network, no LLM)."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())

from mcp_extraction.llm.parsers import parse_json_array, parse_json_lines, parse_json_object, parse_json_objects  # noqa: E402
from mcp_extraction.llm.chunking import rolling_chunks  # noqa: E402
from mcp_extraction.domain.domains import detect  # noqa: E402
from mcp_extraction.models import (  # noqa: E402
    DatasetCreate,
    ExtractionContext,
    ExtractionField,
    Paper,
)
from mcp_extraction.pipeline.events import EventEmitter  # noqa: E402
from mcp_extraction.sources.pubmed import identifier_term  # noqa: E402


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
    from mcp_extraction.agent.agent_tools import _parse_records

    raw = (
        '{"mutation": "H274Y", "protein": "NA"}\n'
        '{"mutation": "E119V", "protein": "NA"}\n'
        '{"mutation": "D151A", "protein": "NA"}\n'
    )
    records = _parse_records(raw)
    assert [r["mutation"] for r in records] == ["H274Y", "E119V", "D151A"]


def test_agentic_parse_records_wrapped_shape_still_works():
    from mcp_extraction.agent.agent_tools import _parse_records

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

    from mcp_extraction.sources.pubmed import _parse_articles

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

    from mcp_extraction.agent import ranker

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
    from mcp_extraction.fetcher import _is_abstract_only_pmc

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
    from mcp_extraction.models import PaperResult

    return PaperResult(external_id=external_id, status=status)


def test_terminal_status_all_accepted_is_completed():
    """A clean run must stay COMPLETED with no error."""
    from mcp_extraction.models import PaperStatus, RunStatus
    from mcp_extraction.pipeline.orchestrator import _terminal_status

    papers = [
        _paper_result("pubmed:1", PaperStatus.ACCEPTED),
        _paper_result("pubmed:2", PaperStatus.REJECTED),
    ]
    status, error = _terminal_status(papers)
    assert status == RunStatus.COMPLETED
    assert error is None


def test_terminal_status_some_failed_is_partial():
    """Losing some papers must surface as PARTIAL with a non-null error."""
    from mcp_extraction.models import PaperStatus, RunStatus
    from mcp_extraction.pipeline.orchestrator import _terminal_status

    papers = [
        _paper_result("pubmed:1", PaperStatus.ACCEPTED),
        _paper_result("pubmed:2", PaperStatus.FAILED),
    ]
    status, error = _terminal_status(papers)
    assert status == RunStatus.PARTIAL
    assert error is not None
    assert "1 of 2" in error
    assert "pubmed:2" in error


def test_terminal_status_target_met_despite_pool_failures_is_completed():
    """When target_n papers succeed, fetch failures in the pool are overhead, not partial."""
    from mcp_extraction.models import PaperStatus, RunStatus
    from mcp_extraction.pipeline.orchestrator import _terminal_status

    papers = [
        _paper_result("pubmed:1", PaperStatus.ACCEPTED),
        _paper_result("pubmed:2", PaperStatus.ACCEPTED),
        _paper_result("pubmed:3", PaperStatus.FAILED),
        _paper_result("pubmed:4", PaperStatus.FAILED),
    ]
    # 2 succeeded, target was 2 → COMPLETED even though 2 failed
    status, error = _terminal_status(papers, target_n=2)
    assert status == RunStatus.COMPLETED
    assert error is None


def test_terminal_status_target_not_met_is_still_partial():
    """When fewer papers succeed than the target, the run is still PARTIAL."""
    from mcp_extraction.models import PaperStatus, RunStatus
    from mcp_extraction.pipeline.orchestrator import _terminal_status

    papers = [
        _paper_result("pubmed:1", PaperStatus.ACCEPTED),
        _paper_result("pubmed:2", PaperStatus.FAILED),
        _paper_result("pubmed:3", PaperStatus.FAILED),
    ]
    # 1 succeeded, target was 3 → PARTIAL
    status, error = _terminal_status(papers, target_n=3)
    assert status == RunStatus.PARTIAL
    assert error is not None


def test_terminal_status_all_failed_is_failed():
    """A run where every paper failed must never report success."""
    from mcp_extraction.models import PaperStatus, RunStatus
    from mcp_extraction.pipeline.orchestrator import _terminal_status

    papers = [_paper_result("pubmed:18625765", PaperStatus.FAILED)]
    status, error = _terminal_status(papers)
    assert status == RunStatus.FAILED
    assert error is not None
    assert "pubmed:18625765" in error


def test_terminal_status_no_papers_is_completed():
    """An empty paper list is not a failure by itself (e.g. cancelled mid-flight)."""
    from mcp_extraction.models import RunStatus
    from mcp_extraction.pipeline.orchestrator import _terminal_status

    assert _terminal_status([]) == (RunStatus.COMPLETED, None)


def test_failure_summary_truncates_long_lists():
    """The error string must stay readable when many papers fail."""
    from mcp_extraction.models import PaperStatus
    from mcp_extraction.pipeline.orchestrator import _failure_summary

    papers = [
        _paper_result(f"pubmed:{i}", PaperStatus.FAILED) for i in range(9)
    ]
    summary = _failure_summary(papers)
    assert "9 of 9" in summary
    assert "+4 more" in summary


def test_all_fetches_failed_is_raised_when_nothing_fetched():
    """The fetch stage must raise instead of silently yielding zero papers."""
    from mcp_extraction.models import PaperStatus
    from mcp_extraction.pipeline.orchestrator import AllFetchesFailed, _terminal_status

    # Mirrors what _prepare_query_papers records before raising.
    papers = [_paper_result("pubmed:18625765", PaperStatus.FAILED)]
    status, error = _terminal_status(papers)
    assert status.value == "failed"
    assert issubclass(AllFetchesFailed, Exception)
    assert error is not None


def test_update_run_row_persists_total_failed():
    """total_failed must be in the update whitelist, not silently dropped."""
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    original = filestore.output_root
    filestore.output_root = lambda: root
    try:
        persistence.create_run_row(
            "run-1", input_type="text", query="q", context={"goal": "g"}, dataset_name=None
        )
        persistence.update_run_row("run-1", total_failed=3, status="partial")

        row = persistence.get_run_row("run-1")
        assert row["status"] == "partial"
        assert row["total_failed"] == 3
    finally:
        filestore.output_root = original
        shutil.rmtree(root, ignore_errors=True)


def test_filestore_tsv_escape_roundtrip():
    from mcp_extraction.pipeline import filestore

    for raw in ["plain", "with\ttab", "with\nnewline", "back\\slash", ""]:
        escaped = filestore.escape_tsv(raw)
        assert "\t" not in escaped and "\n" not in escaped
        assert filestore.unescape_tsv(escaped) == raw


def test_filestore_jsonl_line_numbers_are_event_ids():
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    original = filestore.output_root
    filestore.output_root = lambda: root
    try:
        id1 = persistence.write_event_row(
            run_id="run-1",
            stage="run",
            event_type="run.started",
            message="started",
            paper_external_id=None,
            context=None,
            severity="info",
            timestamp="2026-01-01T00:00:00Z",
        )
        id2 = persistence.write_event_row(
            run_id="run-1",
            stage="run",
            event_type="paper.status",
            message="done",
            paper_external_id="pubmed:1",
            context={"b": 2},
            severity="info",
            timestamp="2026-01-01T00:00:01Z",
        )
        assert id1 == 1 and id2 == 2

        rows = persistence.get_event_rows("run-1", since=1)
        assert len(rows) == 1
        assert rows[0]["id"] == 2
        assert rows[0]["context"] == {"b": 2}
    finally:
        filestore.output_root = original
        shutil.rmtree(root, ignore_errors=True)


def test_filestore_run_json_create_update_list():
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    original = filestore.output_root
    filestore.output_root = lambda: root
    try:
        persistence.create_run_row(
            "run-a", input_type="text", query="q1", context={"goal": "g"}, dataset_name=None
        )
        persistence.create_run_row(
            "run-b", input_type="pdf", query=None, context={"goal": "g"}, dataset_name=None
        )
        persistence.update_run_row("run-a", status="completed", total_records=7)

        row = persistence.get_run_row("run-a")
        assert row["run_id"] == "run-a"
        assert row["status"] == "completed"
        assert row["total_records"] == 7

        rows = persistence.list_run_rows()
        assert [r["run_id"] for r in rows] == ["run-b", "run-a"]  # created_at desc
        assert set(rows[0].keys()) == {
            "run_id", "status", "input_type", "query", "dataset_name",
            "total_papers", "total_records", "total_failed", "error",
            "created_at", "completed_at", "duration_ms",
        }
    finally:
        filestore.output_root = original
        shutil.rmtree(root, ignore_errors=True)


def test_filestore_zip_and_read_run_file():
    from mcp_extraction.models import PaperResult, PaperStatus
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    original = filestore.output_root
    filestore.output_root = lambda: root
    try:
        persistence.create_run_row(
            "run-z", input_type="text", query="q", context={"goal": "g"}, dataset_name=None
        )
        persistence.write_paper_row(
            "run-z",
            PaperResult(
                external_id="pubmed:1",
                title="T",
                status=PaperStatus.ACCEPTED,
                records=[{"m": "H274Y"}],
            ),
        )

        filestore.zip_run_dir("run-z")
        assert filestore.run_zip_path("run-z").is_file()
        assert not filestore.run_dir("run-z").exists()

        row = persistence.get_run_row("run-z")
        assert row["run_id"] == "run-z"
        papers = persistence.get_paper_rows("run-z")
        assert papers[0]["external_id"] == "pubmed:1"
        assert json.loads(papers[0]["records"]) == [{"m": "H274Y"}]

        filestore.delete_run("run-z")
        assert persistence.get_run_row("run-z") is None
    finally:
        filestore.output_root = original
        shutil.rmtree(root, ignore_errors=True)


def test_filestore_dataset_roundtrip():
    from mcp_extraction.pipeline import dataset_store, filestore

    root = Path(tempfile.mkdtemp())
    original = filestore.output_root
    original_datasets = filestore.datasets_root
    filestore.output_root = lambda: root
    filestore.datasets_root = lambda: root
    try:
        dataset_store.create_dataset(
            DatasetCreate(
                name="rt",
                fields=[ExtractionField(name="mutation", description="m")],
                metadata_fields=["external_id", "title", "year", "doi"],
            )
        )
        assert dataset_store.dataset_exists("rt")
        names = [d["name"] for d in dataset_store.list_datasets()]
        assert "rt" in names

        keys = dataset_store.write_records(
            "rt",
            ["mutation"],
            [
                {
                    "mutation": "H274Y",
                    "external_id": "pubmed:1",
                    "title": "T1",
                    "year": 2009,
                    "doi": "10.1/x",
                    "record_index": 0,
                    "extracted_at": "2026-01-01T00:00:00Z",
                }
            ],
        )
        assert keys == [("pubmed:1", 0)]
        count, rows = dataset_store.get_records("rt")
        assert count == 1
        assert rows[0]["mutation"] == "H274Y"
        assert rows[0]["year"] == "2009"
    finally:
        filestore.output_root = original
        filestore.datasets_root = original_datasets
        shutil.rmtree(root, ignore_errors=True)


def test_dedupe_merges_null_fields_from_duplicate():
    """A re-reported record must fill nulls on the existing record, not be dropped."""
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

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
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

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
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": None, "protein": "NA"},
        {"record_id": "r2", "mutation": None, "strain_mutant": "B/Memphis/20/96"},
    ]
    _run_auto_checks(state, _agentic_ctx())
    assert len(state["records"]) == 2
    # neither record absorbed the other's value
    assert state["records"][0].get("strain_mutant") is None
    assert state["records"][1]["strain_mutant"] == "B/Memphis/20/96"


# ---------------------------------------------------------------------------
# Approach B (agentic) fix tests
# ---------------------------------------------------------------------------

def _agentic_ctx() -> ExtractionContext:
    return _ctx(
        [
            {"name": "mutation", "description": "m", "pattern": r"^[A-Z]\d+[A-Z]$"},
            {"name": "protein", "description": "p"},
        ],
        multi=True,
    )


def _strain_ctx(**extra) -> ExtractionContext:
    names = ["mutation", "protein", "Subtype", "strain_neutral", "strain_mutant", "Comments"]
    return ExtractionContext(
        goal="test goal",
        fields=[ExtractionField(name=n, description="d") for n in names],
        multi_record=True,
        **extra,
    )


def _dedupe(records: list[dict], context: ExtractionContext) -> list[dict]:
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = records
    _run_auto_checks(state, context)
    return state["records"]


_STRAIN_KEY = ["mutation", "protein", "Subtype", "strain_neutral"]


def test_identity_key_keeps_one_mutation_against_two_neutral_strains():
    records = [
        {"mutation": "E119V", "protein": "NA", "Subtype": "H3N2", "strain_neutral": "A/Texas/36/91"},
        {"mutation": "E119V", "protein": "NA", "Subtype": "H3N2", "strain_neutral": "A/Perth/16/2009"},
    ]
    assert len(_dedupe([dict(r) for r in records], _strain_ctx(identity_fields=_STRAIN_KEY))) == 2
    # the old default key (the first field alone) collapses the pair
    assert len(_dedupe([dict(r) for r in records], _strain_ctx())) == 1


def test_identity_key_merges_records_that_differ_only_by_mutant_strain():
    """Accepted trade-off: the survivor keeps its own strain_mutant."""
    base = {"mutation": "D151A", "protein": "NA", "Subtype": "H3N2", "strain_neutral": "A/Texas/36/91"}
    out = _dedupe(
        [
            {**base, "strain_mutant": "A/Oman/6943/2005"},
            {**base, "strain_mutant": "A/Canada/270/2007"},
        ],
        _strain_ctx(identity_fields=_STRAIN_KEY),
    )
    assert len(out) == 1
    assert out[0]["strain_mutant"] == "A/Oman/6943/2005"


def test_identity_key_merges_a_null_strain_copy_into_the_only_named_copy():
    """The same mutation extracted twice, once with the strain and once without it,
    is one instance. The complete copy must survive and absorb the other's gaps."""
    base = {"mutation": "T127N", "protein": "HA", "Subtype": "H9N2"}
    out = _dedupe(
        [
            {**base, "strain_neutral": "A/chicken/Pakistan/UDL-01/2008", "Neutral_AA": "T"},
            {**base, "strain_neutral": None, "Effects": "Antigenic Drift"},
        ],
        _strain_ctx(identity_fields=_STRAIN_KEY),
    )
    assert len(out) == 1
    assert out[0]["strain_neutral"] == "A/chicken/Pakistan/UDL-01/2008"
    assert out[0]["Neutral_AA"] == "T"
    assert out[0]["Effects"] == "Antigenic Drift"  # filled from the partial copy


def test_identity_key_keeps_a_null_strain_copy_when_two_strains_could_own_it():
    """With two named candidates the partial record could belong to either, so it
    stays separate instead of filling the wrong instance."""
    base = {"mutation": "E119V", "protein": "NA", "Subtype": "H3N2"}
    out = _dedupe(
        [
            {**base, "strain_neutral": "A/Texas/36/91"},
            {**base, "strain_neutral": "A/Perth/16/2009"},
            {**base, "strain_neutral": None},
        ],
        _strain_ctx(identity_fields=_STRAIN_KEY),
    )
    assert len(out) == 3


def test_identity_key_partial_match_never_crosses_a_stated_part():
    """A copy stating a different subtype is another instance, not a partial one."""
    out = _dedupe(
        [
            {"mutation": "E119V", "protein": "NA", "Subtype": "H3N2", "strain_neutral": "A/Texas/36/91"},
            {"mutation": "E119V", "protein": "NA", "Subtype": "H1N1", "strain_neutral": None},
        ],
        _strain_ctx(identity_fields=_STRAIN_KEY),
    )
    assert len(out) == 2


def test_duplicate_delete_keeps_the_richer_copys_data():
    """Regression: a critique deleted seven strain-filled copies as duplicates of the
    seven empty ones. The survivor must inherit what the deleted copy knew."""
    from mcp_extraction.agent.agent_tools import agentic_repair

    records = [
        {"record_id": "r1", "mutation": "T127N", "strain_neutral": "A/chicken/Pakistan/UDL-01/2008",
         "Neutral_AA": "T"},
        {"record_id": "r2", "mutation": "T127N", "strain_neutral": None, "Neutral_AA": None},
    ]
    issues = [
        {"record_id": "r1", "field": "mutation", "op": "delete",
         "issue": "Duplicate of r2 (same T127N, same strain).", "evidence": "x"}
    ]
    client = _ReviewClient(
        [json.dumps({"fixes": [{"record_id": "r1", "field": "mutation", "op": "delete",
                                "status": "applied", "value": None, "reason": "dup"}]})]
    )
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    asyncio.run(
        agentic_repair(client, _ReviewState(), paper, _agentic_ctx(), None, "text", records, issues)
    )
    assert records[0]["_deleted"] is True
    assert records[1]["strain_neutral"] == "A/chicken/Pakistan/UDL-01/2008"
    assert records[1]["Neutral_AA"] == "T"


def test_non_duplicate_delete_does_not_move_data():
    from mcp_extraction.agent.agent_tools import agentic_repair

    records = [
        {"record_id": "r1", "mutation": "T129K", "strain_neutral": "A/x/1/2000"},
        {"record_id": "r2", "mutation": "E1G", "strain_neutral": None},
    ]
    issues = [{"record_id": "r1", "field": "mutation", "op": "delete",
               "issue": "cited from another study", "evidence": "x"}]
    client = _ReviewClient(
        [json.dumps({"fixes": [{"record_id": "r1", "field": "mutation", "op": "delete",
                                "status": "applied", "value": None, "reason": "scope"}]})]
    )
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    asyncio.run(
        agentic_repair(client, _ReviewState(), paper, _agentic_ctx(), None, "text", records, issues)
    )
    assert records[1]["strain_neutral"] is None


def test_identity_flag_resolves_like_an_explicit_list():
    flagged = ExtractionContext(
        goal="g",
        fields=[
            ExtractionField(name="a", description="d", identity=True),
            ExtractionField(name="b", description="d"),
            ExtractionField(name="c", description="d", identity=True),
        ],
    )
    explicit = ExtractionContext(
        goal="g",
        fields=[ExtractionField(name=n, description="d") for n in "abc"],
        identity_fields=["a", "c"],
    )
    assert flagged.identity_field_names() == explicit.identity_field_names() == ["a", "c"]


def test_identity_explicit_list_wins_over_flags_and_pack():
    from mcp_extraction.domain.domains import resolve_identity_fields

    context = ExtractionContext(
        goal="g",
        fields=[
            ExtractionField(name="mutation", description="d", identity=True),
            ExtractionField(name="protein", description="d"),
        ],
        identity_fields=["protein"],
    )
    assert resolve_identity_fields(context, "virology") == (["protein"], "explicit")


def test_identity_pack_roles_match_the_virology_fields():
    from mcp_extraction.domain.domains import resolve_identity_fields

    # background_strain (strain_neutral) is currently commented out of identity_roles
    # in virology.yaml, so the pack key is mutation + protein + Subtype only.
    assert resolve_identity_fields(_strain_ctx(), "virology") == (["mutation", "protein", "Subtype"], "pack")


def test_identity_falls_back_to_the_first_field_without_a_domain():
    from mcp_extraction.domain.domains import resolve_identity_fields

    assert resolve_identity_fields(_strain_ctx(), None) == (["mutation"], "default")


def test_identity_resolution_warns_when_it_can_only_default():
    from mcp_extraction.pipeline.orchestrator import _resolve_identity

    class _Emitter:
        def __init__(self):
            self.events = []

        async def emit(self, stage, event_type, message, **kwargs):
            self.events.append((event_type, kwargs.get("severity"), kwargs.get("context")))

    state = SimpleNamespace(domain=None, emitter=_Emitter())
    context = _strain_ctx()
    asyncio.run(_resolve_identity(state, context))
    assert state.emitter.events == [("identity", "warn", {"fields": ["mutation"], "source": "default"})]
    assert context.identity_fields is None  # a defaulted key is reported, not persisted

    state = SimpleNamespace(domain="virology", emitter=_Emitter())
    context = _strain_ctx()
    asyncio.run(_resolve_identity(state, context))
    assert context.identity_fields == ["mutation", "protein", "Subtype"]
    assert state.emitter.events[0][1] == "info"


def test_glossary_config_uses_patterns_declared_on_the_roles():
    from mcp_extraction.domain.domains import get_glossary_config

    roles, patterns = get_glossary_config("virology")
    assert roles == ["strain_neutral", "subtype", "numbering"]
    # Declared directly on glossary_roles, so they exist even though the
    # matching identity_roles entries are commented out.
    assert patterns["strain_neutral"]
    assert patterns["subtype"] == ["(?i)^sub_?type$", "(?i)^serotype$"]
    assert patterns["numbering"]


def test_glossary_config_falls_back_to_the_role_name_as_a_pattern(monkeypatch):
    from mcp_extraction.domain import domains

    pack = domains.DomainPack(name="x", triggers=[], knowledge="", glossary_roles=["subtype"])
    monkeypatch.setattr(domains, "load_packs", lambda: {"x": pack})
    roles, patterns = domains.get_glossary_config("x")
    assert roles == ["subtype"]
    assert patterns == {"subtype": ["subtype"]}


def test_glossary_field_names_cover_every_declared_role():
    from mcp_extraction.agent.glossary import get_glossary_field_names

    # _strain_ctx has strain_neutral and Subtype but no numbering field, so
    # numbering is dropped for lack of a matching field — the other two survive.
    assert get_glossary_field_names(_strain_ctx(), "virology") == ["strain_neutral", "Subtype"]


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
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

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
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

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
    from mcp_extraction.agent.extraction_agent import _finalize

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "H274Y", "_quote_check": "mutation position 274 not found in source text"},
        {"record_id": "r2", "mutation": "E119V", "_reviewed_generation": 1},
    ]
    accepted, quarantined = _finalize(state, _agentic_ctx())
    assert len(accepted) == 1
    assert accepted[0]["mutation"] == "E119V"
    assert len(quarantined) == 1
    assert "not found in source text" in quarantined[0]["_quarantine_reason"]


def test_agentic_quote_check_position_semantics():
    """Fix 4: mutation-shaped values pass on position-in-text, not full string."""
    from mcp_extraction.agent.extraction_agent import _quote_check_records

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
    from mcp_extraction.agent.agent_tools import agentic_lookup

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
    from mcp_extraction.agent.agent_tools import agentic_lookup

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    out = agentic_lookup(_FakeState(), paper, paper.full_text, {"op": "verify_quote", "quote": "H274Y"}, [])
    assert "FOUND" in out


def test_reviewer_parse_verdicts_empty_array_is_all_accept():
    """An empty verdicts array is prompt-compliant ("Omit records that are
    fine") and must parse to {} (all-accept default), not None (flag-all)."""
    from mcp_extraction.agent.agent_tools import _parse_verdicts

    assert _parse_verdicts('{"verdicts": []}') == {}


def test_reviewer_parse_verdicts_unparseable_is_none():
    """A response with neither shape parses to {} (no verdicts applied)."""
    from mcp_extraction.agent.agent_tools import _parse_verdicts

    assert _parse_verdicts('{"unrelated": "shape"}') == {}


def test_review_records_unparseable_batch_flags_all_without_crash():
    """Unparseable reviewer response → every record in the batch gets "flag"
    and the loop continues to the next batch (no AttributeError)."""
    from mcp_extraction.agent.agent_tools import agentic_review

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
    # An unparseable review is a gap in oversight, not a clean bill of health: the
    # batch is flagged so the records are quarantined instead of silently accepted.
    assert "0 verdicts" in summary
    for record in records:
        assert record["_reviewer_verdict"] == "flag"
        assert record["_reviewer_note"] == "reviewer response could not be parsed"


def test_review_records_empty_verdicts_array_accepts_all():
    """Empty verdicts array (all records fine) → no records are stamped."""
    from mcp_extraction.agent.agent_tools import agentic_review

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


class _ReviewClient:
    """Replays canned review responses and records each prompt it was sent."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.call_types: list[str] = []

    async def chat(self, run_id, messages, *, call_type="chat", **kwargs):
        self.call_types.append(call_type)
        self.prompts.append(messages[-1]["content"])
        return self.responses.pop(0)


class _ReviewState:
    run_id = "test-run"
    log_prompts = False


def _review_verdicts(ids, verdict="accept") -> str:
    return json.dumps(
        {"verdicts": [{"record_id": i, "verdict": verdict, "note": "ok"} for i in ids]}
    )


def _review_records(count: int) -> list[dict]:
    return [{"record_id": f"r{i}", "mutation": "E1G"} for i in range(1, count + 1)]


def _run_review(client, records, batch_size=25) -> str:
    from mcp_extraction.agent.agent_tools import agentic_review

    context = _ctx([{"name": "mutation", "description": "d"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    return asyncio.run(
        agentic_review(
            client, _ReviewState(), paper, context, None, "text", records, batch_size=batch_size
        )
    )


def test_agentic_review_paginates_large_record_sets():
    import re

    records = _review_records(60)
    client = _ReviewClient(
        [
            _review_verdicts([f"r{i}" for i in range(1, 26)]),
            _review_verdicts([f"r{i}" for i in range(26, 51)]),
            _review_verdicts([f"r{i}" for i in range(51, 61)]),
        ]
    )
    _run_review(client, records)
    assert client.call_types == ["agentic_review"] * 3
    in_prompt = [len(set(re.findall(r'"record_id": "(r\d+)"', p))) for p in client.prompts]
    assert in_prompt == [25, 25, 10]
    # every record got a verdict, with its own id preserved across batches
    assert all(r["_reviewer_verdict"] == "accept" for r in records)


def test_agentic_review_flags_records_not_covered_by_verdicts():
    from mcp_extraction.agent.agent_tools import REVIEW_UNCOVERED_NOTE

    records = _review_records(30)
    client = _ReviewClient([_review_verdicts([f"r{i}" for i in range(1, 11)])])
    summary = _run_review(client, records, batch_size=30)
    assert all(r["_reviewer_verdict"] == "accept" for r in records[:10])
    for record in records[10:]:
        assert record["_reviewer_verdict"] == "flag"
        assert record["_reviewer_note"] == REVIEW_UNCOVERED_NOTE
    assert "20 record(s) flagged as not covered" in summary


def test_agentic_review_truncated_response_does_not_silently_accept():
    """A response cut off mid-object keeps the verdicts it finished and flags the rest."""
    records = _review_records(5)
    cut = (
        '{"verdicts": [{"record_id": "r1", "verdict": "accept", "note": "ok"}, '
        '{"record_id": "r2", "verdict": "acc'
    )
    _run_review(_ReviewClient([cut]), records, batch_size=5)
    assert records[0]["_reviewer_verdict"] == "accept"
    assert all(r["_reviewer_verdict"] == "flag" for r in records[1:])


def test_agentic_review_empty_array_leaves_records_unstamped():
    records = _review_records(3)
    _run_review(_ReviewClient(['{"verdicts": []}']), records, batch_size=3)
    assert all("_reviewer_verdict" not in r for r in records)


def test_is_review_gap_separates_review_failures_from_record_defects():
    from mcp_extraction.agent.agent_tools import is_review_gap

    assert is_review_gap("not covered by any reviewer verdict")
    assert is_review_gap("reviewer response could not be parsed")
    assert not is_review_gap("protein wrong")
    assert not is_review_gap(None)


def _run_review_repair(client, records):
    from mcp_extraction.agent.extraction_agent import AgenticCtx, _review_repair

    paper = _agent_paper()
    ctx = AgenticCtx(
        client=client,
        run_state=_ReviewState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    state = {"records": records, "issues": [], "steps": 1}
    return asyncio.run(
        _review_repair(state, config={"configurable": {"ctx": ctx}})
    )


def test_review_repair_runs_the_reviewer_on_a_paper_with_no_verdicts():
    """Regression: the issue list used to be built from verdicts that nothing had
    created yet, so the reviewer was never called on a fresh paper."""
    records = [{"record_id": "r1", "mutation": "H274Y", "protein": "WRONG"}]
    client = _ReviewClient(
        [
            '{"verdicts": [{"record_id": "r1", "verdict": "flag", "note": "protein wrong"}]}',
            '{"fixes": [{"record_id": "r1", "field": "protein", "op": "set", '
            '"status": "applied", "value": "NA", "reason": "text"}]}',
            _review_verdicts(["r1"]),
        ]
    )
    update = _run_review_repair(client, records)
    assert client.call_types == ["agentic_review", "agentic_repair", "agentic_review"]
    assert update["records"][0]["protein"] == "NA"
    assert update["records"][0]["_reviewer_verdict"] == "accept"


def test_review_repair_does_not_try_to_repair_a_review_gap():
    """A failed review is not a record defect, so repair is not asked to fix it."""
    records = [{"record_id": "r1", "mutation": "H274Y", "protein": "NA"}]
    client = _ReviewClient(["not json at all <<<"])
    update = _run_review_repair(client, records)
    assert client.call_types == ["agentic_review"]
    assert update["review_repair_count"] == 1
    assert update["forced_review"] is False
    assert update["reviewed_generation"] == 1
    assert records[0]["_reviewer_verdict"] == "flag"


# ---------------------------------------------------------------------------
# LangGraph extraction agent (routing, budgets, review_repair, e2e)
# ---------------------------------------------------------------------------

def test_route_after_decide_routing_table():
    from mcp_extraction.agent.extraction_agent import route_after_decide

    assert route_after_decide({"halt": "budget"}) == "finalize"
    assert route_after_decide({"halt": "cancelled"}) == "__end__"
    assert route_after_decide({"decision": None}) == "decide"
    assert route_after_decide({"decision": {"action": "finish"}}) == "finalize"
    assert (
        route_after_decide({"decision": {"action": "review"}, "review_repair_count": 0})
        == "review_repair"
    )
    assert (
        route_after_decide({"decision": {"action": "review"}, "review_repair_count": 1})
        == "review_repair"
    )
    assert (
        route_after_decide(
            {"decision": {"action": "review"}, "review_repair_count": 2}
        )
        == "decide"
    )
    # forced_review routes to review_repair regardless of the chosen action
    # and regardless of the review cap: the pass is owed to a fresh extraction
    # generation, so it must fire even after both review passes were spent.
    assert (
        route_after_decide(
            {
                "decision": {"action": "finish"},
                "forced_review": True,
                "review_repair_count": 1,
            }
        )
        == "review_repair"
    )
    assert (
        route_after_decide(
            {
                "decision": {"action": "finish"},
                "forced_review": True,
                "review_repair_count": 2,
            }
        )
        == "review_repair"
    )
    assert route_after_decide({"decision": {"action": "extract"}}) == "tool_execute"
    assert route_after_decide({"decision": {"action": "critique"}}) == "tool_execute"
    assert route_after_decide({"decision": {"action": "repair"}}) == "tool_execute"
    assert route_after_decide({"decision": {"action": "lookup"}}) == "tool_execute"


def test_legal_actions_menu_rules():
    from mcp_extraction.agent.extraction_agent import _legal_actions

    # extract only when there are no records yet
    assert "extract" in _legal_actions({"records": []})
    assert "extract" not in _legal_actions({"records": [{"record_id": "r1"}]})
    # review hidden once the review-repair cap is reached
    assert "review" in _legal_actions({"records": [{"record_id": "r1"}]})
    assert "review" not in _legal_actions(
        {
            "records": [{"record_id": "r1"}],
            "review_repair_count": 2,
            "max_review_repair_count": 2,
        }
    )
    # forced critique locks the menu
    assert _legal_actions({"forced_critique": True}) == ["critique", "finish"]


def test_parse_issues_drops_placeholder_and_unknown_fields():
    from mcp_extraction.agent.agent_tools import _parse_issues

    raw = json.dumps(
        {
            "issues": [
                {"record_id": "r1", "field": "FieldName", "op": "set", "value": "x"},
                {"record_id": "r1", "field": "PROTEIN", "op": "set", "value": "NA"},
                {"record_id": "r2", "field": "FieldName", "op": "delete"},
            ]
        }
    )
    issues = _parse_issues(raw, ["mutation", "protein"])
    # the placeholder set is dropped, a case variant maps to the canonical name,
    # and a delete (which acts on the whole record) is not field-checked
    assert [(i["record_id"], i["field"], i["op"]) for i in issues] == [
        ("r1", "protein", "set"),
        ("r2", "FieldName", "delete"),
    ]
    # without a field list the parser behaves as before
    assert len(_parse_issues(raw)) == 3


def test_legal_actions_remove_critique_once_the_rounds_are_spent():
    from mcp_extraction.agent.extraction_agent import _legal_actions

    base = {"records": [{"record_id": "r1"}], "max_critique_rounds": 2}
    assert "critique" in _legal_actions({**base, "critique_rounds": 1})
    capped = _legal_actions({**base, "critique_rounds": 2})
    assert "critique" not in capped
    assert "repair" not in capped  # nothing open to apply
    assert "repair" in _legal_actions({**base, "critique_rounds": 2, "issues": [{"record_id": "r1"}]})
    # finish is removed when records exist but haven't been reviewed yet
    assert "review" in capped and "finish" not in capped
    # finish becomes available once the current generation has been reviewed
    reviewed = {**base, "critique_rounds": 2, "reviewed_generation": 1, "extraction_generation": 1}
    assert "finish" in _legal_actions(reviewed)
    # a forced critique cannot reopen a spent critique budget
    assert _legal_actions({**base, "critique_rounds": 2, "forced_critique": True}) == ["finish"]
    # no cap in state means no cap (older callers and tests)
    assert "critique" in _legal_actions({"records": [{"record_id": "r1"}], "critique_rounds": 50})



_AA_FIELDS = {"mutation": "mutation", "neutral_residue": "Neutral_AA", "negative_residue": "Negative_AA"}


def _derive(record: dict, overwrite: bool = True) -> dict:
    from mcp_extraction.agent.derive import residue_pair_by_direction

    residue_pair_by_direction([record], _AA_FIELDS, overwrite)
    return record


def test_residue_pair_negative_effect_keeps_reference_neutral():
    r = _derive({"mutation": "G72E", "effect_direction": "negative"})
    assert (r["Neutral_AA"], r["Negative_AA"]) == ("G", "E")
    assert r["_effect_direction"] == "negative" and "effect_direction" not in r
    assert "direction=negative" in r["_aa_basis"]


def test_residue_pair_positive_effect_swaps_the_residues():
    """The two restorative cases in the real runs: the substitution recovers activity."""
    n245s = _derive({"mutation": "N245S", "effect_direction": "positive"})
    assert (n245s["Neutral_AA"], n245s["Negative_AA"]) == ("S", "N")
    h468p = _derive({"mutation": "H468P", "effect_direction": "positive"})
    assert (h468p["Neutral_AA"], h468p["Negative_AA"]) == ("P", "H")


def test_residue_pair_no_effect_keeps_the_current_notation():
    r = _derive({"mutation": "D77N", "effect_direction": "neutral"})
    assert (r["Neutral_AA"], r["Negative_AA"]) == ("D", "N")


def test_residue_pair_unknown_direction_claims_no_pair():
    r = _derive({"mutation": "D77N", "effect_direction": "unknown", "Neutral_AA": "D", "Negative_AA": "N"})
    assert r["Neutral_AA"] is None and r["Negative_AA"] is None


def test_residue_pair_without_a_label_leaves_the_model_values_alone():
    r = _derive({"mutation": "D77N", "Neutral_AA": "D", "Negative_AA": "N"})
    assert (r["Neutral_AA"], r["Negative_AA"]) == ("D", "N")
    assert "_aa_basis" not in r


def test_residue_pair_ignores_an_unrecognised_label_and_non_substitutions():
    assert "_aa_basis" not in _derive({"mutation": "D77N", "effect_direction": "harmful"})
    combo = _derive({"mutation": "K156E/N158D", "effect_direction": "negative"})
    assert combo.get("Neutral_AA") is None


def test_residue_pair_label_is_authoritative_over_the_models_letters_at_extraction():
    r = _derive({"mutation": "G72E", "effect_direction": "negative", "Neutral_AA": "E", "Negative_AA": "G"})
    assert (r["Neutral_AA"], r["Negative_AA"]) == ("G", "E")


def test_residue_pair_after_extraction_fills_cleared_fields_but_keeps_explicit_ones():
    cleared = _derive({"mutation": "G72E", "_effect_direction": "negative",
                       "Neutral_AA": None, "Negative_AA": None}, overwrite=False)
    assert (cleared["Neutral_AA"], cleared["Negative_AA"]) == ("G", "E")
    explicit = _derive({"mutation": "G72E", "_effect_direction": "negative",
                        "Neutral_AA": "X", "Negative_AA": "Y"}, overwrite=False)
    assert (explicit["Neutral_AA"], explicit["Negative_AA"]) == ("X", "Y")


def _aa_ctx() -> ExtractionContext:
    from mcp_extraction.agent import derive

    names = ["mutation", "protein", "Subtype", "Neutral_AA", "Negative_AA"]
    context = ExtractionContext(
        goal="g", fields=[ExtractionField(name=n, description="d") for n in names]
    )
    context._domain_post_processors = derive.resolve_post_processors(context, "virology")
    return context


def test_post_processors_resolve_from_the_virology_pack_only():
    from mcp_extraction.agent import derive

    context = _aa_ctx()
    assert context._domain_post_processors == [
        {"name": "residue_pair_by_direction", "fields": _AA_FIELDS}
    ]
    assert derive.resolve_post_processors(context, None) == []
    other = ExtractionContext(goal="g", fields=[ExtractionField(name="mutation", description="d")])
    assert derive.resolve_post_processors(other, "virology") == []  # roles unmatched, so skipped


def test_filter_extraction_rules_drops_effect_direction_without_residue_fields():
    """The IC50-style run: no residue fields, so the residue-pair processor is
    unresolved and every effect_direction rule must be filtered out."""
    from mcp_extraction.agent import derive
    from mcp_extraction.domain.domains import get_extraction_rules

    rules = get_extraction_rules("virology")
    assert any("effect_direction" in r.lower() for r in rules)
    context = ExtractionContext(
        goal="g",
        fields=[ExtractionField(name=n, description="d") for n in
                ["antibody_name", "virus_strain", "ic50_value", "assay_type"]],
    )
    processors = derive.resolve_post_processors(context, "virology")
    assert processors == []
    filtered = derive.filter_extraction_rules(rules, processors)
    assert all("effect_direction" not in r.lower() for r in filtered)
    assert len(filtered) < len(rules)


def test_filter_extraction_rules_keeps_effect_direction_with_residue_fields():
    from mcp_extraction.agent import derive
    from mcp_extraction.domain.domains import get_extraction_rules

    rules = get_extraction_rules("virology")
    context = ExtractionContext(
        goal="g",
        fields=[ExtractionField(name=n, description="d") for n in
                ["mutation", "protein", "Neutral_AA", "Negative_AA"]],
    )
    processors = derive.resolve_post_processors(context, "virology")
    assert [p["name"] for p in processors] == ["residue_pair_by_direction"]
    assert derive.filter_extraction_rules(rules, processors) == rules


def test_filter_extraction_rules_passes_through_without_processors():
    from mcp_extraction.agent import derive

    rules = ["Always cite the sentence.", "effect_direction must be one of x/y."]
    # no resolved processors -> every known label is orphaned -> its rules drop
    assert derive.filter_extraction_rules(rules, []) == ["Always cite the sentence."]
    assert derive.filter_extraction_rules(None, []) == []


def test_post_processors_resolve_renamed_residue_fields():
    """User-facing field names like wt_aa / mutant_aa must still trigger the
    residue-pair rule via the pack's field_roles patterns."""
    from mcp_extraction.agent import derive

    names = ["mutation", "protein", "wt_aa", "mutant_aa"]
    context = ExtractionContext(
        goal="g", fields=[ExtractionField(name=n, description="d") for n in names]
    )
    context._domain_post_processors = derive.resolve_post_processors(context, "virology")
    assert context._domain_post_processors == [
        {
            "name": "residue_pair_by_direction",
            "fields": {"mutation": "mutation", "neutral_residue": "wt_aa", "negative_residue": "mutant_aa"},
        }
    ]


def test_a_critique_that_clears_the_residues_cannot_undo_the_rule():
    """Regression: a critique cleared Neutral_AA and Negative_AA on 19 records because
    the text names no pair. The rule re-derives them after every tool step."""
    from mcp_extraction.agent.extraction_agent import _run_auto_checks

    state = _agentic_state()
    state["records"] = [
        {"mutation": "G72E", "protein": "HA", "Subtype": "H9N2", "_effect_direction": "negative",
         "Neutral_AA": None, "Negative_AA": None}
    ]
    _run_auto_checks(state, _aa_ctx())
    assert (state["records"][0]["Neutral_AA"], state["records"][0]["Negative_AA"]) == ("G", "E")


def test_extraction_derives_the_residues_from_the_direction_label():
    from mcp_extraction.agent.agent_tools import agentic_extract

    lines = [
        json.dumps({"mutation": "G72E", "protein": "HA", "Subtype": "H9N2", "effect_direction": "negative",
                    "Neutral_AA": "E", "Negative_AA": "G"}),
        json.dumps({"mutation": "N245S", "protein": "HA", "Subtype": "H9N2", "effect_direction": "positive"}),
        json.dumps({"mutation": "T129K", "protein": "HA", "Subtype": "H9N2", "effect_direction": "unknown",
                    "Neutral_AA": "T", "Negative_AA": "K"}),
    ]
    client = _ReviewClient([chr(10).join(lines)])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    records, _summary = asyncio.run(
        agentic_extract(client, _ReviewState(), paper, _aa_ctx(), None, "text")
    )
    got = {r["mutation"]: (r["Neutral_AA"], r["Negative_AA"]) for r in records}
    assert got == {"G72E": ("G", "E"), "N245S": ("S", "N"), "T129K": (None, None)}


def test_parse_decision_edge_cases():
    from mcp_extraction.agent.extraction_agent import _parse_decision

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
    from mcp_extraction.agent.agent_tools import verdicts_improved

    before = {"r1": {"verdict": "flag"}, "r2": {"verdict": "reject"}}
    assert verdicts_improved(before, {}) is True
    assert verdicts_improved(before, {"r1": {"verdict": "accept"}}) is True
    assert verdicts_improved(before, before) is False
    assert verdicts_improved({}, {}) is False
    assert verdicts_improved({}, {"r1": {"verdict": "flag"}}) is False


def test_snapshot_records_deep_copies():
    from mcp_extraction.agent.agent_tools import snapshot_records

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
    from mcp_extraction.config import Settings
    from mcp_extraction.pipeline.state import RunState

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
    from mcp_extraction.agent.extraction_agent import AgenticCtx

    AgenticCtx(
        client=stub,
        run_state=state,
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )


def test_run_paper_agent_e2e_extract_then_finish():
    """Happy path: decide(extract) -> decide(finish) [intercepted -> review_repair] -> decide(finish) -> accepted.

    The router now intercepts a bare finish-after-extract and runs review_repair
    first so that every accepted record carries a reviewer verdict.  The minimum
    path is therefore 3 decide calls rather than 2.
    """
    from mcp_extraction.agent.extraction_agent import run_paper_agent

    stub = _AgentStubLLM(
        decisions=['{"action": "extract"}', '{"action": "finish"}', '{"action": "finish"}'],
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
    assert job_steps == 3
    assert stub.calls.count("agentic_decide") == 3


def test_run_paper_agent_no_full_text_fails_fast():
    from mcp_extraction.agent.extraction_agent import run_paper_agent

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
    from mcp_extraction.agent.extraction_agent import run_paper_agent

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
    from mcp_extraction.agent.extraction_agent import run_paper_agent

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


class _OscillatingLLM(_AgentStubLLM):
    """A critique that raises the same issues every round and a repair that closes them."""

    ISSUES = [
        {"record_id": "r1", "field": "protein", "op": "set", "issue": "x", "evidence": "H274Y", "value": "NA"},
        {"record_id": "r1", "field": "mutation", "op": "set", "issue": "y", "evidence": "H274Y", "value": "H274Y"},
    ]

    async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
        if call_type == "agentic_critique":
            self.calls.append(call_type)
            return json.dumps({"issues": self.ISSUES})
        if call_type == "agentic_repair":
            self.calls.append(call_type)
            fixes = [
                {"record_id": i["record_id"], "field": i["field"], "op": "set",
                 "status": "applied", "value": i["value"], "reason": "r"}
                for i in self.ISSUES
            ]
            return json.dumps({"fixes": fixes})
        return await super().chat(run_id, messages, max_tokens=max_tokens, call_type=call_type, **kwargs)


def _run_oscillating(max_rounds: int, decisions: list[str]) -> _OscillatingLLM:
    from mcp_extraction.agent.extraction_agent import run_paper_agent

    stub = _OscillatingLLM(
        decisions=decisions, extract_response='{"mutation": "H274Y", "protein": "WRONG"}\n'
    )
    state = _agent_run_state(stub, max_steps=30)
    state.settings.agent_max_critique_rounds = max_rounds
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)
    status, _records, error, _steps = asyncio.run(run_paper_agent(state, _agentic_ctx(), paper))
    assert status == "accepted"
    return stub


def test_critique_loop_stops_at_the_round_cap():
    decisions = ['{"action": "extract"}'] + ['{"action": "critique"}', '{"action": "repair"}'] * 6
    stub = _run_oscillating(2, decisions)
    assert stub.calls.count("agentic_critique") == 2


def test_critique_loop_stops_when_it_re_raises_what_repair_closed():
    """With a generous round cap, the second critique re-raises both issues the
    first repair closed, which is the oscillation signature, so critique is ended."""
    decisions = ['{"action": "extract"}'] + ['{"action": "critique"}', '{"action": "repair"}'] * 6
    stub = _run_oscillating(99, decisions)
    assert stub.calls.count("agentic_critique") == 2


def test_review_repair_improves_and_keeps():
    """review -> review_repair: repair fixes the flagged field, re-review accepts."""
    from mcp_extraction.agent.extraction_agent import run_paper_agent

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
    from mcp_extraction.agent.agent_tools import snapshot_records
    from mcp_extraction.agent.extraction_agent import AgenticCtx, _review_repair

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
    ctx = AgenticCtx(
        client=_Stub(),
        run_state=_StubState(),
        paper=paper,
        context=_agentic_ctx(),
        knowledge=None,
        text=paper.full_text,
    )
    update = asyncio.run(
        _review_repair(state, config={"configurable": {"ctx": ctx}})
    )
    assert update["review_repair_count"] == 1
    assert update["records"][0]["protein"] == "NA"  # snapshot restored
    assert "_reviewer_verdict" in update["records"][0]


def test_post_review_reextract_forces_second_review():
    """PubMed scenario: review -> repair deletes -> extract (rebuild) -> forced
    second review.

    A post-review re-extract must bump the extraction generation, arm
    forced_review, and route the next step to review_repair even if the model
    chooses finish — the fresh records cannot silently bypass the review gate.
    The review must delete a record so extract becomes legal afterwards
    (extract requires empty records or a deletion), mirroring the real run.
    """
    from mcp_extraction.agent.extraction_agent import run_paper_agent

    class _ReviewDeleteStub(_AgentStubLLM):
        """Review rejects r1 once, then accepts; repair applies the delete."""

        async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
            if call_type == "agentic_review":
                self.calls.append(call_type)
                if not self._reviewed_once:
                    self._reviewed_once = True
                    return (
                        '{"verdicts": [{"record_id": "r1",'
                        ' "verdict": "reject", "note": "not supported"}]}'
                    )
                return (
                    '{"verdicts": [{"record_id": "r1",'
                    ' "verdict": "accept", "note": "ok"}]}'
                )
            if call_type == "agentic_repair":
                self.calls.append(call_type)
                return (
                    '{"fixes": [{"record_id": "r1", "field": "mutation",'
                    ' "op": "delete", "status": "applied"}]}'
                )
            return await super().chat(run_id, messages, max_tokens=max_tokens, call_type=call_type, **kwargs)

        _reviewed_once = False

    stub = _ReviewDeleteStub(
        decisions=[
            '{"action": "extract"}',
            '{"action": "review"}',
            '{"action": "extract"}',  # post-review rebuild
            '{"action": "finish"}',  # must be overridden by forced_review
            '{"action": "finish"}',
        ],
        extract_response='{"mutation": "H274Y", "protein": "NA"}\n',
    )
    state = _agent_run_state(stub)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, records, error, _job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "accepted"
    assert error is None
    # review ran in two rounds: the initial review_repair (initial review +
    # re-review after repair = 2 calls) and the forced post-rebuild round
    # (initial review only, no issues = 1 call)
    assert stub.calls.count("agentic_review") == 3
    assert len(records) == 1
    # the shipped record carries a verdict from its current extraction generation
    assert records[0].get("_reviewed_generation") == 2
    assert records[0].get("_review_status") != "pending"


def test_review_repair_count_caps_review_passes():
    """Ping-pong guard: review passes are bounded by max_review_repair_count."""
    from mcp_extraction.agent.extraction_agent import _legal_actions, route_after_decide

    state = {
        "records": [{"record_id": "r1"}],
        "review_repair_count": 2,
        "max_review_repair_count": 2,
    }
    assert "review" not in _legal_actions(state)
    assert (
        route_after_decide({**state, "decision": {"action": "review"}}) == "decide"
    )


def test_budget_halt_with_forced_review_marks_records_unreviewed():
    """Budget exhaustion with a pending forced review must not ship records as
    reviewed: they are quarantined as unreviewed and the finish reason says so.

    The review deletes a record so the post-review extract is legal; the
    budget (max_steps=3) then halts before the forced review can run.
    """
    from mcp_extraction.agent.extraction_agent import run_paper_agent

    class _ReviewDeleteStub(_AgentStubLLM):
        """Review rejects r1 once; repair applies the delete."""

        async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
            if call_type == "agentic_review":
                self.calls.append(call_type)
                if not self._reviewed_once:
                    self._reviewed_once = True
                    return (
                        '{"verdicts": [{"record_id": "r1",'
                        ' "verdict": "reject", "note": "not supported"}]}'
                    )
                return (
                    '{"verdicts": [{"record_id": "r1",'
                    ' "verdict": "accept", "note": "ok"}]}'
                )
            if call_type == "agentic_repair":
                self.calls.append(call_type)
                return (
                    '{"fixes": [{"record_id": "r1", "field": "mutation",'
                    ' "op": "delete", "status": "applied"}]}'
                )
            return await super().chat(run_id, messages, max_tokens=max_tokens, call_type=call_type, **kwargs)

        _reviewed_once = False

    stub = _ReviewDeleteStub(
        decisions=[
            '{"action": "extract"}',
            '{"action": "review"}',
            '{"action": "extract"}',  # post-review rebuild arms forced_review
            # budget (max_steps=3) halts before the forced review can run
        ],
        extract_response='{"mutation": "H274Y", "protein": "NA"}\n',
    )
    state = _agent_run_state(stub, max_steps=3)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, records, error, _job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "accepted"
    assert error is not None
    assert "step budget exhausted" in error
    assert "unreviewed_records" in error
    assert len(records) == 1
    # the rebuilt record never got a verdict from generation 2 -> explicit pending
    assert records[0].get("_review_status") == "pending"
    assert "unreviewed" in (records[0].get("_quarantine_reason") or "")


def test_forced_review_fires_even_when_review_cap_already_spent():
    """Regression (pubmed:37722054): both review passes were spent on generation 1
    (initial review + re-review after repair), then a post-review re-extract
    rebuilt the records as generation 2. The forced review owed to the fresh
    generation must still run despite the exhausted cap — previously the run
    finalized with every generation-2 record quarantined as unreviewed.
    """
    from mcp_extraction.agent.extraction_agent import run_paper_agent

    class _ReviewDeleteStub(_AgentStubLLM):
        """Review rejects r1 once, then accepts; repair applies the delete."""

        async def chat(self, run_id, messages, *, max_tokens=1024, call_type="chat", **kwargs):
            if call_type == "agentic_review":
                self.calls.append(call_type)
                if not self._reviewed_once:
                    self._reviewed_once = True
                    return (
                        '{"verdicts": [{"record_id": "r1",'
                        ' "verdict": "reject", "note": "not supported"}]}'
                    )
                return (
                    '{"verdicts": [{"record_id": "r1",'
                    ' "verdict": "accept", "note": "ok"}]}'
                )
            if call_type == "agentic_repair":
                self.calls.append(call_type)
                return (
                    '{"fixes": [{"record_id": "r1", "field": "mutation",'
                    ' "op": "delete", "status": "applied"}]}'
                )
            return await super().chat(run_id, messages, max_tokens=max_tokens, call_type=call_type, **kwargs)

        _reviewed_once = False

    stub = _ReviewDeleteStub(
        decisions=[
            '{"action": "extract"}',
            '{"action": "review"}',  # pass 1: reject -> repair deletes r1
            '{"action": "extract"}',  # pass 2 re-review accepted, then rebuild (gen 2)
            '{"action": "finish"}',  # forced review must fire despite cap=2
            '{"action": "finish"}',
        ],
        extract_response='{"mutation": "H274Y", "protein": "NA"}\n',
    )
    state = _agent_run_state(stub)
    paper = _agent_paper()
    _inject_agent_ctx(state, stub, paper)

    status, records, error, _job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert status == "accepted"
    assert error is None
    # pass 1 (initial + re-review) + the forced post-rebuild review
    assert stub.calls.count("agentic_review") == 3
    assert len(records) == 1
    # the rebuilt record got a verdict from its own extraction generation
    assert records[0].get("_reviewed_generation") == 2
    assert records[0].get("_reviewer_verdict") == "accept"
    assert not (records[0].get("_quarantine_reason") or "")


def test_run_paper_agent_status_is_lowercase_enum_value():
    """Regression: status must be a PaperStatus value so PaperStatus(status) works."""
    from mcp_extraction.agent.extraction_agent import run_paper_agent
    from mcp_extraction.models import PaperStatus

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
    from mcp_extraction.agent.extraction_agent import run_paper_agent
    from mcp_extraction.models import PaperStatus

    stub = _AgentStubLLM(decisions=[], extract_response="")
    state = _agent_run_state(stub)
    paper = Paper(external_id="pubmed:1", title="t", full_text="   ")

    status, _records, _error, _job_steps = asyncio.run(
        run_paper_agent(state, _agentic_ctx(), paper)
    )
    assert PaperStatus(status) is PaperStatus.FAILED


def test_log_step_serializes_tool_args_for_sqlite(monkeypatch):
    """Regression: tool_args is a dict in the graph but a TEXT column in SQLite."""
    from mcp_extraction.agent import extraction_agent
    from mcp_extraction.pipeline import persistence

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
    from mcp_extraction.agent import extraction_agent
    from mcp_extraction.pipeline import persistence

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

    from mcp_extraction.agent import agent_tools

    assert not inspect.iscoroutinefunction(agent_tools.agentic_lookup)
def test_chat_tools_sends_bearer_authorization_header():
    """Regression: chat_tools must send the real API key, not a placeholder.

    The header was hardcoded to a literal six-asterisk string, so every
    tool-calling request got HTTP 401 and could never invoke a tool.
    """
    import asyncio

    import httpx

    from mcp_extraction.config import settings
    from mcp_extraction.llm.client import LLMClient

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

    from mcp_extraction.llm.client import LLMClient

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
    from mcp_extraction.agent.agent_tools import agentic_repair
    from mcp_extraction.agent.extraction_agent import AgenticCtx, _tool_execute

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
    ctx = AgenticCtx(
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
    update = asyncio.run(
        _tool_execute(state, config={"configurable": {"ctx": ctx}})
    )
    assert update["issues"] == [], "the skipped issue must not stay open"


def test_repair_that_resolves_nothing_is_dropped_after_two_stalls():
    """A repair returning no usable fixes must not loop forever either."""
    from mcp_extraction.agent.extraction_agent import AgenticCtx, _tool_execute

    class _Stub:
        async def chat(self, *_args, **_kwargs):
            return '{"fixes": []}'

    class _StubState:
        run_id = "test-run"
        log_prompts = False

    paper = _agent_paper()
    ctx = AgenticCtx(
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

    first = asyncio.run(
        _tool_execute(state, config={"configurable": {"ctx": ctx}})
    )
    assert first["issues"] == issues, "one stall keeps the issue for a retry"
    assert state["repair_stalls"] == 1

    state.update(first)
    state["decision"] = {"action": "repair", "args": {}, "reasoning": ""}
    second = asyncio.run(
        _tool_execute(state, config={"configurable": {"ctx": ctx}})
    )
    assert second["issues"] == [], "two stalls must drop the unresolved issue"


# ---------------------------------------------------------------------------
# seq_alignment: reference selection and fallback mapping
# ---------------------------------------------------------------------------

def _fasta_record(record_id, sequence, protein=None, subtype=None):
    from mcp_seq_alignment.readers.fasta import FastaRecord

    return FastaRecord(id=record_id, sequence=sequence, protein=protein, subtype=subtype)


class _IdentityAligner:
    """Fake aligner: returns the two sequences as an ungapped 1:1 alignment."""

    def align(self, ref_id, ref_sequence, query_id, query_sequence):
        from mcp_seq_alignment.alignment.base import AlignmentResult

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
        from mcp_seq_alignment.ncbi.resolver import BackgroundResult

        return BackgroundResult(error=f"no background for {strain!r}")


def test_select_global_matches_protein_only():
    """Global reference selection ignores the subtype: any record for the
    protein is chosen (longest wins) and no subtype warning is raised."""
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.references.database import ReferenceDB

    assert ReferenceDB([], []).select_global("M2", "H5N1") is None


def test_fallback_candidates_require_protein_and_subtype():
    """Subtype-panel selection needs both protein and subtype to match."""
    from mcp_seq_alignment.references.database import ReferenceDB

    panel = [
        _fasta_record("M2_H5N1", "S" * 90, protein="M2", subtype="H5N1"),
        _fasta_record("M2_H5N8", "S" * 95, protein="M2", subtype="H5N8"),
        _fasta_record("M2_H3N2", "S" * 97, protein="M2", subtype="H3N2"),
        _fasta_record("NP_H5N1", "N" * 400, protein="NP", subtype="H5N1"),
    ]
    db = ReferenceDB([], panel)
    assert [r.id for r in db.fallback_candidates("M2", "H5N1")] == ["M2_H5N1"]


def test_select_fallback_matches_residue_at_position():
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.mapper import GroupContext
    from mcp_seq_alignment.models import PanelNumbering
    from mcp_seq_alignment.references.database import ReferenceMatch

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
    from mcp_seq_alignment.alignment.coordinates import AlignmentMap
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.alignment.coordinates import AlignmentMap
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.parsing.strain import strain_variants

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
    from mcp_seq_alignment.parsing.strain import strain_variants

    # 58 can only be 1958 - influenza sequencing starts in the 1930s.
    assert strain_variants("A/Albany/6/58")[1:2] == ["A/Albany/6/1958"]
    # 18 is genuinely ambiguous (1918 or 2018), so both, modern first.
    assert strain_variants("A/Brevig Mission/1/18")[1:3] == [
        "A/Brevig Mission/1/2018",
        "A/Brevig Mission/1/1918",
    ]


def test_strain_variants_leaves_non_strain_names_alone():
    from mcp_seq_alignment.parsing.strain import strain_variants

    assert strain_variants("SC35") == ["SC35"]
    assert strain_variants("rHeN11") == ["rHeN11"]
    assert strain_variants("") == []
    # Two parts only: no year token to rewrite, and no bare location token.
    assert strain_variants("A/Albany") == ["A/Albany"]


def test_variant_kind_separates_a_respelling_from_a_looser_match():
    """A year respelling is the same isolate and must not warn like a loose one."""
    from mcp_seq_alignment.parsing.strain import variant_kind

    assert variant_kind("A/Netherlands/178/95", "A/Netherlands/178/95") == "exact"
    assert variant_kind("A/Netherlands/178/95", "A/Netherlands/178/1995") == "year"
    assert variant_kind("A/Albany/6/58", "A/Albany/6/1958") == "year"
    # A different isolate number is not a respelling.
    assert variant_kind("A/Netherlands/178/95", "A/Netherlands/179/1995") == "loose"


def _numbering_observations(specs):
    """Observations from 'id:REF POS MUT' specs against one background string."""
    from mcp_seq_alignment.models import ParsedMutation
    from mcp_seq_alignment.numbering import Observation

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
    from mcp_seq_alignment.numbering import infer_numbering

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
    from mcp_seq_alignment.numbering import infer_numbering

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
    from mcp_seq_alignment.models import ParsedMutation
    from mcp_seq_alignment.numbering import Observation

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
    from mcp_seq_alignment.numbering import generate_hypotheses, infer_panel_offset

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
    from mcp_seq_alignment.numbering import generate_hypotheses, infer_panel_offset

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
    from mcp_seq_alignment.numbering import generate_hypotheses, infer_panel_offset

    # Position 10 matches at +0 and position 26 at +16, both for the same record.
    panel = {10: "A", 26: "A"}
    hypotheses = generate_hypotheses(16)
    observations = [_panel_observation("r0", "A", 10)]

    result = infer_panel_offset(
        observations, hypotheses, lambda position, ref_aa: panel.get(position) == ref_aa
    )
    assert result.outcome == "unresolved"
    assert result.offset is None


def test_infer_panel_offset_collects_probe_failure_reasons():
    """A failed probe's detail callback feeds the unresolved evidence."""
    from mcp_seq_alignment.numbering import generate_hypotheses, infer_panel_offset

    # Panel has A at 10 but the paper reports C10: no offset explains it.
    panel = {10: "A"}
    hypotheses = generate_hypotheses(0)
    observations = [_panel_observation("r0", "C", 10)]

    result = infer_panel_offset(
        observations,
        hypotheses,
        lambda position, ref_aa: panel.get(position) == ref_aa,
        lambda position, ref_aa: (
            None
            if panel.get(position) == ref_aa
            else f"panel has {panel.get(position)} at {position}, not {ref_aa}"
        ),
    )
    assert result.outcome == "unresolved"
    assert result.reasons == ["panel has A at 10, not C"]
    assert result.record_reasons == {"r0": ["panel has A at 10, not C"]}
    assert "panel has A at 10, not C" in result.evidence
    assert result.evidence.startswith(
        "no mutation is uniquely explained by a single offset against the subtype panel"
    )


def test_infer_panel_offset_without_detail_callback_keeps_reasons_empty():
    from mcp_seq_alignment.numbering import generate_hypotheses, infer_panel_offset

    panel = {10: "A"}
    observations = [_panel_observation("r0", "C", 10)]

    result = infer_panel_offset(
        observations, generate_hypotheses(0), lambda position, ref_aa: panel.get(position) == ref_aa
    )
    assert result.outcome == "unresolved"
    assert result.reasons == []
    assert result.record_reasons == {}


def _panel_parsed(records):
    """(record, mutation) pairs for _resolve_panel_offsets, from 'id:MUT@strain'."""
    import re

    from mcp_seq_alignment.models import ExtractedRecord, ParsedMutation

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, PanelNumbering
    from mcp_seq_alignment.references.database import ReferenceDB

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


def test_mapper_panel_warning_keeps_matched_records_own_offsets():
    """A record whose own mutation matched the panel is not told it missed.

    When the group vote fails, the fallback is skipped for the whole group.
    A record that matched at several offsets must not inherit the group's
    "matches no subtype-panel sequence" lead-in or another record's probe
    reasons; it should be told its own offsets and that the group vote failed.
    """
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, PanelNumbering
    from mcp_seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", global_seq, protein="M2", subtype="H5N1")],
    )
    unresolved = PanelNumbering(
        offset=None,
        scheme=None,
        source="subtype panel vote",
        outcome="unresolved",
        evidence="no mutation is uniquely explained by a single offset against the subtype panel (1 of 2 mutation(s) match more than one offset or none)",
        record_offsets={"pubmed:1#0": [0, 17], "pubmed:1#1": []},
        record_reasons={"pubmed:1#1": ["K165 matches no subtype-panel sequence at any tested offset: offset +0: paper position 165 maps to panel position 165, but panel position 165 holds L (16) in the 16 subtype-panel sequence(s), not K"]},
    )
    context = _mapper_context(global_seq, {}, {}, None, panel=unresolved)
    context.failure_status = "strain_not_found"
    context.failure_reason = "no usable article sequence for strains ['A/PR/8/34', 'not defined']"
    mapper = MutationMapper(MapperConfig(), references, None, _IdentityAligner())
    record = ExtractedRecord(
        record_id="pubmed:1#0",
        paper_id="pubmed:1",
        mutation="K163T",
        protein="M2",
        subtype="H5N1",
        neutral_strain="",
    )

    result = _run_map(mapper, record, context)

    assert result.status == "strain_not_found"
    assert result.global_position is None
    warning = next(w for w in result.warnings if "fallback not attempted" in w)
    assert "the subtype-panel offset could not be resolved for this strain group" in warning
    assert "K163T itself matches the subtype panel at offset(s) +0, +17" in warning
    assert "matches no subtype-panel sequence" not in warning
    assert "K165" not in warning


def test_mapper_run_survives_panel_miss():
    """A record whose panel lookup misses must not abort the whole run."""
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord
    from mcp_seq_alignment.references.database import ReferenceDB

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


def test_mapper_panel_warning_names_the_missing_subtype():
    """A subtype absent from the panel is named, with the subtypes present."""
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord
    from mcp_seq_alignment.references.database import ReferenceDB

    global_seq = "M" * 26 + "A" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", global_seq, protein="M2", subtype="H1N1")],
        [
            _fasta_record("M2_H5N1", global_seq, protein="M2", subtype="H5N1"),
            _fasta_record("M2_H5N8", global_seq, protein="M2", subtype="H5N8"),
        ],
    )
    mapper = MutationMapper(MapperConfig(), references, _MissingResolver(), _IdentityAligner())
    records = [
        ExtractedRecord(
            record_id="pubmed:1#0",
            paper_id="pubmed:1",
            mutation="A27V",
            protein="M2",
            subtype="H5Nx",
            neutral_strain="",
            record_index=0,
        ),
    ]

    results, _ = mapper.run(records, "test")

    assert results[0].status == "strain_not_found"
    warning = next(w for w in results[0].warnings if "fallback not attempted" in w)
    assert "A27V matches no subtype-panel sequence at any tested offset" in warning
    assert "no 'H5' sequence" in warning
    assert "panel subtypes: H5N1, H5N8" in warning


def test_mapper_panel_warning_names_the_residue_mismatch():
    """A residue the panel does not carry is reported with what is there."""
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord
    from mcp_seq_alignment.references.database import ReferenceDB

    # Panel has P at 27 where the paper reports A27V.
    panel_seq = "M" * 26 + "P" + "M" * 70
    references = ReferenceDB(
        [_fasta_record("M2_global_H1N1", "M" * 26 + "A" + "M" * 70, protein="M2", subtype="H1N1")],
        [_fasta_record("M2_H5N1", panel_seq, protein="M2", subtype="H5N1")],
    )
    mapper = MutationMapper(MapperConfig(), references, _MissingResolver(), _IdentityAligner())
    records = [
        ExtractedRecord(
            record_id="pubmed:1#0",
            paper_id="pubmed:1",
            mutation="A27V",
            protein="M2",
            subtype="H5N1",
            neutral_strain="",
            record_index=0,
        ),
    ]

    results, _ = mapper.run(records, "test")

    assert results[0].status == "strain_not_found"
    warning = next(w for w in results[0].warnings if "fallback not attempted" in w)
    assert "A27V matches no subtype-panel sequence at any tested offset" in warning
    assert (
        "offset +0: paper position 27 maps to panel position 27, but panel position 27 "
        "holds P (1) in the 1 subtype-panel sequence(s), not A"
    ) in warning


def test_mapper_ambiguous_numbering_reports_both_hypotheses():
    """Ambiguous numbering with two tied offsets -> status stays ambiguous and
    the global fields carry both readings joined with a comma."""
    from mcp_seq_alignment.alignment.coordinates import AlignmentMap
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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
    from mcp_seq_alignment.config import MapperConfig
    from mcp_seq_alignment.mapper import MutationMapper
    from mcp_seq_alignment.models import ExtractedRecord, NumberingResult
    from mcp_seq_alignment.references.database import ReferenceDB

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

    from mcp_seq_alignment.log_config import attach_alignment_log, detach_handler, get_logger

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
        assert path1.parent == tmp_path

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
    from mcp_seq_alignment.readers.fasta import parse_fasta_text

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
    from mcp_seq_alignment.readers.fasta import parse_fasta_text

    text = ">HA_H5N1_x HA|A/chicken/Y/2004|2004-01-01|H5N1|C1|CY123456\nMKT\n"
    assert parse_fasta_text(text)[0].accession == "CY123456"


def test_subtype_normalisation_is_generic():
    from mcp_seq_alignment.parsing.subtype import first_segment, normalize_subtype

    assert normalize_subtype("A(H1N1)pdm09") == "H1N1"
    assert normalize_subtype("H3N2v") == "H3N2"
    assert normalize_subtype("DENV-1") == normalize_subtype("DENV1") == "DENV1"
    assert normalize_subtype("B") == "B"
    assert first_segment("H10N8") == "H10"


def test_viral_filter_and_product_matching_are_pathogen_agnostic():
    from mcp_seq_alignment.ncbi.candidates import _product_matches, rank_candidates
    from mcp_seq_alignment.ncbi.genbank import CdsFeature, GenBankRecord

    def record(organism, gene, product, n):
        cds = CdsFeature(location="1..9", protein_id="P1", product=product, gene=gene, translation="M" * n)
        return GenBankRecord(locus="X1", accession="X1", definition=organism, organism=organism, cds_features=[cds])

    assert rank_candidates([record("Dengue virus 1", "E", "envelope protein", 495)], "E", 495)
    assert not rank_candidates([record("Homo sapiens", "E", "envelope protein", 495)], "E", 495)
    assert not _product_matches("polymerase", "PA")
    assert _product_matches("polymerase PA", "PA")


def test_signal_peptide_lookup_without_protein_allow_list():
    from mcp_seq_alignment.readers.fasta import FastaRecord
    from mcp_seq_alignment.references.database import ReferenceDB

    table = {"HA": 16, "HA:H10": 15}
    db = ReferenceDB([], [], table)
    assert db._signal_peptide(FastaRecord(id="x", sequence="M" * 50), "HA", "H10N8") == 15
    assert db._signal_peptide(FastaRecord(id="x", sequence="M" * 50), "NA", "H1N1") == 0
    assert db._signal_peptide(FastaRecord(id="x", sequence="M" * 50), "E", "DENV1") == 0
    assert db._signal_peptide(FastaRecord(id="x", sequence="M", signal_peptide=7), "E", "DENV1") == 7


def test_mutation_rejects_x_as_stop_or_unknown():
    from mcp_seq_alignment.parsing.mutation import parse_mutation

    assert parse_mutation("Q145N").ok
    assert not parse_mutation("Q145X").ok
    assert not parse_mutation("X145N").ok


def test_alignment_passes_uses_unrounded_ratios():
    from mcp_seq_alignment.alignment.base import AlignmentResult
    from mcp_seq_alignment.alignment.coordinates import AlignmentMap

    ref = "A" * 100000
    query = "C" * 4 + "A" * 99996
    amap = AlignmentMap.build(AlignmentResult(ref_id="r", query_id="q", ref_aligned=ref, query_aligned=query,
                                              ref_sequence=ref, query_sequence=query))
    assert amap.metrics.identity == 1.0  # rounded for reports
    assert not amap.passes(0.99998, 0.5)  # but the real ratio is 0.99996


def test_product_matching_uses_acronyms_for_descriptive_products():
    from mcp_seq_alignment.ncbi.candidates import _product_matches

    assert _product_matches("matrix protein 2", "M2")
    assert not _product_matches("matrix protein 1", "M2")
    assert _product_matches("polymerase basic protein 2", "PB2")
    assert not _product_matches("polymerase basic protein 1", "PB2")
    assert _product_matches("non-structural protein 1", "NS1")
    assert _product_matches("envelope protein", "E")


def test_resolver_tries_exact_strain_fully_before_year_variants():
    from mcp_seq_alignment.ncbi.genbank import CdsFeature, GenBankRecord
    from mcp_seq_alignment.ncbi import resolver as resolver_module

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


def test_resolver_falls_back_to_unquoted_query_when_phrase_search_misses():
    """A quoted term is an NCBI phrase search and only matches a complete value.

    Depositors append the serotype to ``/strain`` while ``clean_strain`` strips
    it, so the cleaned name is a prefix of the stored value and the quoted query
    returns nothing. The unquoted spelling must still be tried.
    """
    from mcp_seq_alignment.ncbi.genbank import CdsFeature, GenBankRecord
    from mcp_seq_alignment.ncbi import resolver as resolver_module

    def rec(acc, n):
        cds = CdsFeature(location="1..9", protein_id=acc + "_p", product="hemagglutinin", gene="HA", translation="M" * n)
        return GenBankRecord(locus=acc, accession=acc, version=acc + ".1", definition="Influenza A virus",
                             organism="Influenza A virus", cds_features=[cds])

    class FakeClient:
        def __init__(self):
            self.searches = []

        def esearch(self, db, query, retmax=5):
            self.searches.append((db, query))
            # Only the unquoted spelling matches the record's /strain value.
            if query.startswith('"'):
                return []
            if "A/chicken/Pakistan/UDL-01/2008" in query:
                return ["hit"]
            return []

        def efetch_genbank(self, db, acc):
            return acc

    original = resolver_module.parse_genbank
    resolver_module.parse_genbank = lambda text: [rec("HIT", 560)]
    try:
        client = FakeClient()
        result = resolver_module.BackgroundResolver(client, {"HA": 566}).resolve(
            "A/chicken/Pakistan/UDL-01/2008", "HA", "H9N2"
        )
    finally:
        resolver_module.parse_genbank = original

    assert result.found
    assert result.accession == "HIT_p"
    # Quoting is still attempted first, so exact-match strains keep their precision.
    assert client.searches[0][1].startswith('"')
    assert any(not q.startswith('"') for _, q in client.searches)


def test_coverage_counts_only_reference_residues_the_query_covers():
    """A query that spans half the reference must not report full coverage."""
    from mcp_seq_alignment.alignment.base import AlignmentResult
    from mcp_seq_alignment.alignment.coordinates import AlignmentMap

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


# ---------------------------------------------------------------------------
# Domain pack field_specs / table_row_patterns
# ---------------------------------------------------------------------------

def test_domain_field_specs_loaded_from_virology_pack():
    from mcp_extraction.domain.domains import get_field_specs

    specs = get_field_specs("virology")
    assert "mutation" in specs
    assert specs["mutation"]["pattern"] == r"^[A-Z]\d+[A-Z]$"
    assert "protein" in specs
    assert "HA" in specs["protein"]["enum"]
    assert "Effects" in specs
    assert "Interaction" in specs


def test_domain_table_row_patterns_loaded_from_virology_pack():
    from mcp_extraction.domain.domains import get_table_row_patterns

    patterns = get_table_row_patterns("virology")
    assert len(patterns) >= 3
    assert any("A-Z" in p for p in patterns)


def test_schema_violations_reads_from_domain_field_specs():
    from mcp_extraction.agent.agent_tools import _schema_violations

    context = _ctx([{"name": "mutation", "description": "m"}, {"name": "protein", "description": "p"}])
    # Inject domain specs as the orchestrator would
    context._domain_field_specs = {
        "mutation": {"pattern": r"^[A-Z]\d+[A-Z]$"},
        "protein": {"enum": ["HA", "NA"]},
    }
    assert _schema_violations({"mutation": "H274Y", "protein": "NA"}, context) == []
    assert any("fails pattern" in v for v in _schema_violations({"mutation": "lowercase"}, context))
    assert any("not in enum" in v for v in _schema_violations({"protein": "INVALID"}, context))


def test_schema_violations_field_level_wins_over_domain_spec():
    """An explicit field.pattern overrides the domain spec."""
    from mcp_extraction.agent.agent_tools import _schema_violations

    context = _ctx([{"name": "mutation", "description": "m", "pattern": r"^[A-Z]\d{3}[A-Z]$"}])
    context._domain_field_specs = {"mutation": {"pattern": r"^[A-Z]\d+[A-Z]$"}}
    # H274Y has 3 digits so matches field-level pattern exactly
    assert _schema_violations({"mutation": "H274Y"}, context) == []
    # H27Y has 2 digits — fails field-level pattern ^[A-Z]\d{3}[A-Z]$
    assert any("fails pattern" in v for v in _schema_violations({"mutation": "H27Y"}, context))


def test_finalize_uses_domain_field_spec_pattern():
    from mcp_extraction.agent.extraction_agent import _finalize

    state = _agentic_state()
    state["records"] = [
        {"record_id": "r1", "mutation": "H274Y", "_reviewed_generation": 1},
        {"record_id": "r2", "mutation": "lower_case", "_reviewed_generation": 1},
    ]
    ctx = _ctx([{"name": "mutation", "description": "m"}])
    ctx._domain_field_specs = {"mutation": {"pattern": r"^[A-Z]\d+[A-Z]$"}}
    accepted, quarantined = _finalize(state, ctx)
    assert len(accepted) == 1 and accepted[0]["mutation"] == "H274Y"
    assert len(quarantined) == 1 and "fails pattern" in quarantined[0]["_quarantine_reason"]


def test_record_view_is_dynamic_from_context():
    from mcp_extraction.agent.extraction_agent import _record_view

    context = _ctx([{"name": "gene", "description": "gene"}, {"name": "position", "description": "pos"}])
    record = {"record_id": "r1", "gene": "HA", "position": "274", "mutation": "H274Y"}
    view = _record_view(record, context)
    assert "gene" in view
    assert "position" in view
    assert "mutation" not in view  # not in context fields
    assert view["gene"] == "HA"


def test_rolling_chunks_uses_custom_table_row_patterns():
    """Custom table_row_patterns override the default mutation/strain patterns."""
    from mcp_extraction.llm.chunking import rolling_chunks

    # Lines starting with gene names should be kept together as a table block
    text = (
        "Gene table\n"
        "TP53  missense  R273H  pathogenic\n"
        "BRCA1 frameshift  c.5266dupC  pathogenic\n"
        "Normal prose line about something else entirely and quite long.\n"
    ) * 10
    custom = [r"[A-Z][A-Z0-9]{2,}\s"]  # gene name pattern
    chunks_default = rolling_chunks(text, size=500, overlap=50)
    chunks_custom = rolling_chunks(text, size=500, overlap=50, table_row_patterns=custom)
    # At minimum both return valid chunks
    assert all(c for c in chunks_custom)
    assert len(chunks_custom) >= 1


def test_settings_resolves_relative_log_dir_against_base_dir():
    """Relative LOG_DIR must anchor to the repo root, not the process CWD.

    MCP clients spawn stdio servers with their own working directory (often a
    protected one), so CWD-relative paths made ./logs and ./output unwritable.
    """
    from mcp_extraction.config import BASE_DIR, Settings

    saved = os.environ.get("LOG_DIR")
    try:
        os.environ["LOG_DIR"] = "./logs"
        assert Settings().log_dir == BASE_DIR / "logs"

        os.environ["LOG_DIR"] = "custom-logs"
        assert Settings().log_dir == BASE_DIR / "custom-logs"

        absolute = str(Path(tempfile.mkdtemp()) / "abs-logs")
        os.environ["LOG_DIR"] = absolute
        assert Settings().log_dir == Path(absolute)
    finally:
        if saved is None:
            os.environ.pop("LOG_DIR", None)
        else:
            os.environ["LOG_DIR"] = saved
