"""Unit tests for Windshear core modules (no network, no LLM)."""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DB_PATH", tempfile.mktemp(suffix=".db"))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())

from app.llm.parsers import parse_json_array, parse_json_lines, parse_json_object, parse_json_objects  # noqa: E402
from app.llm.chunking import rolling_chunks  # noqa: E402
from app.engine.verify import verify_records  # noqa: E402
from app.engine.normalize import normalize_records  # noqa: E402
from app.domain.domains import detect  # noqa: E402
from app.models import ExtractionContext, ExtractionField, Paper  # noqa: E402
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
    from app.engine.agentic_tools import _parse_records

    raw = (
        '{"mutation": "H274Y", "protein": "NA"}\n'
        '{"mutation": "E119V", "protein": "NA"}\n'
        '{"mutation": "D151A", "protein": "NA"}\n'
    )
    records = _parse_records(raw)
    assert [r["mutation"] for r in records] == ["H274Y", "E119V", "D151A"]


def test_agentic_parse_records_wrapped_shape_still_works():
    from app.engine.agentic_tools import _parse_records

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


def test_verify_mutation_positional():
    kept, dropped = verify_records(
        [{"mutation": "E327G"}],
        "The E327G substitution in HA was tested.",
        "mutation",
    )
    assert len(kept) == 1
    assert not dropped


def test_verify_mutation_position_missing():
    kept, dropped = verify_records(
        [{"mutation": "E999Z"}],
        "The E327G substitution in HA was tested.",
        "mutation",
    )
    assert not kept
    assert dropped[0][1]  # has a reason


def test_verify_verbatim_field():
    kept, dropped = verify_records(
        [{"mutation": "E327G", "effect": "increased fusion"}],
        "E327G showed increased fusion activity in the assay.",
        "mutation",
    )
    assert len(kept) == 1


def test_verify_null_field_passes():
    kept, dropped = verify_records(
        [{"mutation": "E327G", "effect": None}],
        "E327G was tested.",
        "mutation",
    )
    assert len(kept) == 1


def test_verify_empty_first_field_dropped():
    kept, dropped = verify_records(
        [{"mutation": "", "effect": "x"}],
        "some text",
        "mutation",
    )
    assert not kept


def test_normalize_na_values():
    records = [
        {"mutation": "E327G", "effect": "N/A"},
        {"mutation": "K136E", "effect": "not reported"},
        {"mutation": "R5Q", "effect": "None"},
        {"mutation": "V1A", "effect": "-"},
    ]
    out = normalize_records(records, _ctx([{"name": "mutation", "description": "m"}]))
    by_mut = {r["mutation"]: r for r in out}
    assert by_mut["E327G"]["effect"] is None
    assert by_mut["K136E"]["effect"] is None
    assert by_mut["R5Q"]["effect"] is None
    assert by_mut["V1A"]["effect"] is None


def test_normalize_preserves_na_protein():
    # "NA" is the influenza neuraminidase protein — a legitimate value that
    # must survive normalization (regression for the accept-time nulling bug).
    # Bare "na" was removed from NA_VALUES; "n/a" still nulls placeholders.
    records = [
        {"mutation": "H274Y", "protein": "NA"},
        {"mutation": "E119V", "protein": "na"},
        {"mutation": "R371K", "protein": "N/A"},
    ]
    out = normalize_records(records, _ctx([{"name": "mutation", "description": "m"}]))
    by_mut = {r["mutation"]: r for r in out}
    assert by_mut["H274Y"]["protein"] == "NA"
    assert by_mut["E119V"]["protein"] == "na"
    assert by_mut["R371K"]["protein"] is None


def test_normalize_three_letter_mutation():
    out = normalize_records([{"mutation": "Glu327Gly"}], _ctx([{"name": "mutation", "description": "m"}]))
    assert out[0]["mutation"] == "E327G"


def test_normalize_prefix_stripped():
    ctx = _ctx([{"name": "mutation", "description": "m"}])
    out = normalize_records([{"mutation": "p.E327G"}], ctx)
    assert out[0]["mutation"] == "E327G"
    out = normalize_records([{"mutation": "HA E327G"}], ctx)
    assert out[0]["mutation"] == "E327G"


def test_normalize_combination_split():
    out = normalize_records([{"mutation": "E327G/K136E"}], _ctx([{"name": "mutation", "description": "m"}]))
    mutations = sorted(r["mutation"] for r in out)
    assert mutations == ["E327G", "K136E"]


def test_normalize_dedupe():
    out = normalize_records(
        [{"mutation": "E327G", "effect": "a"}, {"mutation": "e327g", "effect": "b"}],
        _ctx([{"name": "mutation", "description": "m"}]),
    )
    assert len(out) == 1


def test_normalize_whitespace():
    out = normalize_records(
        [{"mutation": "  E327G  ", "effect": "  increased  fusion "}],
        _ctx([{"name": "mutation", "description": "m"}]),
    )
    assert out[0]["mutation"] == "E327G"
    assert out[0]["effect"] == "increased fusion"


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

    from app.engine import ranker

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
    from app.pipeline.run_strategy import _terminal_status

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
    from app.pipeline.run_strategy import _terminal_status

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
    from app.pipeline.run_strategy import _terminal_status

    papers = [_paper_result("pubmed:18625765", PaperStatus.FAILED)]
    status, error = _terminal_status(papers)
    assert status == RunStatus.FAILED
    assert error is not None
    assert "pubmed:18625765" in error


def test_terminal_status_no_papers_is_completed():
    """An empty paper list is not a failure by itself (e.g. cancelled mid-flight)."""
    from app.models import RunStatus
    from app.pipeline.run_strategy import _terminal_status

    assert _terminal_status([]) == (RunStatus.COMPLETED, None)


def test_failure_summary_truncates_long_lists():
    """The error string must stay readable when many papers fail."""
    from app.models import PaperStatus
    from app.pipeline.run_strategy import _failure_summary

    papers = [
        _paper_result(f"pubmed:{i}", PaperStatus.FAILED) for i in range(9)
    ]
    summary = _failure_summary(papers)
    assert "9 of 9" in summary
    assert "+4 more" in summary


def test_all_fetches_failed_is_raised_when_nothing_fetched():
    """The fetch stage must raise instead of silently yielding zero papers."""
    from app.models import PaperStatus
    from app.pipeline.run_strategy import AllFetchesFailed, _terminal_status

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
    from app.engine.extract import _dedupe_records

    records = [
        {"mutation": "H274Y", "strain_mutant": None, "subtype": "H1N1"},
        {"mutation": "E119V", "strain_mutant": None, "subtype": "H1N1"},
        {"mutation": "H274Y", "strain_mutant": "A/Texas/12/2007", "subtype": None},
    ]
    merged = _dedupe_records(records, ["mutation"])
    assert len(merged) == 2
    h274y = next(r for r in merged if r["mutation"] == "H274Y")
    assert h274y["strain_mutant"] == "A/Texas/12/2007"
    assert h274y["subtype"] == "H1N1"  # existing non-null values are kept


def test_dedupe_merges_case_insensitive_identity():
    from app.engine.extract import _dedupe_records

    records = [
        {"mutation": "h274y", "strain_mutant": None},
        {"mutation": "H274Y", "strain_mutant": "A/Texas/12/2007"},
    ]
    merged = _dedupe_records(records, ["mutation"])
    assert len(merged) == 1
    assert merged[0]["strain_mutant"] == "A/Texas/12/2007"


def test_dedupe_keeps_unkeyed_records_separate():
    """Records without an identity value cannot be matched unambiguously, so
    they are never merged — merging into the wrong instance would corrupt data."""
    from app.engine.extract import _dedupe_records

    records = [
        {"mutation": None, "strain_mutant": None},
        {"mutation": None, "strain_mutant": "B/Memphis/20/96"},
    ]
    merged = _dedupe_records(records, ["mutation"])
    assert len(merged) == 2
    assert merged[0]["strain_mutant"] is None


def test_stalled_fields_threshold():
    """A field is stalled once its no-op fix count reaches MAX_FIX_STALLS."""
    from app.engine.graph import MAX_FIX_STALLS, _stalled_fields

    assert _stalled_fields({}) == []
    assert _stalled_fields(None) == []
    assert _stalled_fields({"mutation": MAX_FIX_STALLS - 1}) == []
    assert _stalled_fields({"mutation": MAX_FIX_STALLS}) == ["mutation"]
    assert _stalled_fields({"mutation": MAX_FIX_STALLS + 3}) == ["mutation"]
    # per-record keys sort naturally alongside plain field keys
    assert _stalled_fields({"2:mutation": MAX_FIX_STALLS, "0:effect": MAX_FIX_STALLS}) == [
        "0:effect",
        "2:mutation",
    ]


def test_targeted_fix_stall_lifecycle():
    """No-op fix increments the stall counter; a real change resets it."""
    from app.engine.graph import tool_targeted_fix

    ctx = _ctx([{"name": "mutation", "description": "m"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    data = {"mutation": "E327G"}

    class _FakeClient:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        async def chat(self, *args, **kwargs):
            self.calls += 1
            return f'{{"{kwargs.get("field_name")}": "{self.value}"}}'

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        domain_knowledge = None
        client = None
        emitter = EventEmitter("test-run")

        class settings:
            extraction_text_limit = 100000

    state = _FakeState()

    async def _run(stalls, value):
        client = _FakeClient(value)
        state.client = client
        g = {
            "run_state": state,
            "context": ctx,
            "paper": paper,
            "extracted_data": data,
            "fix_stalls": dict(stalls),
            "pending_action": {"args": {"field": "mutation", "reason": "r"}},
        }
        out = await tool_targeted_fix(g)
        return out, client.calls

    # first no-op fix: value identical -> stall counter goes to 1
    out, calls = asyncio.run(_run({}, "E327G"))
    assert calls == 1
    assert out["fix_stalls"] == {"mutation": 1}

    # second attempt is refused BEFORE calling the LLM (MAX_FIX_STALLS = 1)
    out, calls = asyncio.run(_run({"mutation": 1}, "E327G"))
    assert calls == 0
    assert out["fix_stalls"] == {"mutation": 1}

    # from a clean state, a fix that CHANGES the value resets/keeps the counter
    # at 0 and marks the critique stale
    g_critique_hash = "stale"
    client = _FakeClient("K136E")
    state.client = client
    g = {
        "run_state": state,
        "context": ctx,
        "paper": paper,
        "extracted_data": data,
        "fix_stalls": {},
        "critiqued_hash": g_critique_hash,
        "pending_action": {"args": {"field": "mutation", "reason": "r"}},
    }
    out = asyncio.run(tool_targeted_fix(g))
    assert client.calls == 1
    assert out["fix_stalls"] == {"mutation": 0}
    assert data["mutation"] == "K136E"
    assert g["critiqued_hash"] is None


def test_targeted_fix_stall_keyed_per_record():
    """Multi-record: record 0 stalled does not block record 1 for the same field."""
    from app.engine.graph import tool_targeted_fix

    ctx = _ctx([{"name": "mutation", "description": "m"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    data = [{"mutation": "E327G"}, {"mutation": "K136E"}]

    class _FakeClient:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        async def chat(self, *args, **kwargs):
            self.calls += 1
            return f'{{"{kwargs.get("field_name")}": "{self.value}"}}'

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        domain_knowledge = None
        client = None
        emitter = EventEmitter("test-run")

        class settings:
            extraction_text_limit = 100000

    state = _FakeState()

    async def _run(stalls, record_index, value):
        client = _FakeClient(value)
        state.client = client
        g = {
            "run_state": state,
            "context": ctx,
            "paper": paper,
            "extracted_data": data,
            "fix_stalls": dict(stalls),
            "pending_action": {
                "args": {"field": "mutation", "reason": "r", "record_index": record_index}
            },
        }
        out = await tool_targeted_fix(g)
        return out, client.calls

    # record 0 no-op -> stalls {"0:mutation": 1}
    out, calls = asyncio.run(_run({}, 0, "E327G"))
    assert calls == 1
    assert out["fix_stalls"] == {"0:mutation": 1}

    # record 0 refused without an LLM call...
    out, calls = asyncio.run(_run({"0:mutation": 1}, 0, "E327G"))
    assert calls == 0
    assert out["fix_stalls"] == {"0:mutation": 1}

    # ...but record 1 for the same field still runs and is tracked separately
    out, calls = asyncio.run(_run({"0:mutation": 1}, 1, "A143T"))
    assert calls == 1
    assert out["fix_stalls"] == {"0:mutation": 1, "1:mutation": 0}
    assert data[1]["mutation"] == "A143T"


def test_stalled_fields_surface_in_hard_rules():
    """Stalled fields must appear in the decide prompt's hard rules."""
    from app.engine.graph import _hard_rules

    paper = Paper(external_id="pubmed:1", title="t", full_text="text")

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        domain_knowledge = None
        emitter = EventEmitter("test-run")

        class settings:
            agent_min_confidence = 0.0

    g = {
        "run_state": _FakeState(),
        "paper": paper,
        "fix_stalls": {"0:mutation": 1, "effect": 0},
        "last_critique": None,
        "critiqued_hash": None,
        "extracted_data": None,
    }
    rules = _hard_rules(g)
    stalled_rule = next(r for r in rules if "stalled" in r)
    assert "0:mutation" in stalled_rule
    assert "effect" not in stalled_rule


def test_targeted_fix_hard_breaker_blocks_without_llm_call():
    """After N consecutive fix failures, targeted_fix must refuse outright
    (no LLM call) instead of letting the model retry invalid fields."""
    from app.engine.graph import tool_targeted_fix

    ctx = _ctx([{"name": "mutation", "description": "m"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")

    class _FakeClient:
        def __init__(self):
            self.calls = 0

        async def chat(self, *args, **kwargs):
            self.calls += 1
            return '{"mutation": "E327G"}'

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        domain_knowledge = None
        emitter = EventEmitter("test-run")

        class settings:
            extraction_text_limit = 100000
            agent_max_consecutive_fix_failures = 3

    state = _FakeState()
    client = _FakeClient()
    state.client = client
    g = {
        "run_state": state,
        "context": ctx,
        "paper": paper,
        "extracted_data": [{"mutation": "E327G"}],
        "fix_stalls": {},
        "consecutive_fix_failures": 3,
        "pending_action": {"args": {"field": "all", "reason": "r", "record_index": 0}},
    }
    out = asyncio.run(tool_targeted_fix(g))
    assert client.calls == 0
    assert out["last_fix_result"]["outcome"] == "blocked_by_breaker"
    assert out["consecutive_fix_failures"] == 3


def test_targeted_fix_breaker_inactive_below_threshold():
    """Below the breaker threshold, targeted_fix still runs (invalid field
    fails with invalid_field, which increments the failure counter)."""
    from app.engine.graph import tool_targeted_fix

    ctx = _ctx([{"name": "mutation", "description": "m"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")

    class _FakeClient:
        def __init__(self):
            self.calls = 0

        async def chat(self, *args, **kwargs):
            self.calls += 1
            return '{"mutation": "E327G"}'

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        domain_knowledge = None
        emitter = EventEmitter("test-run")

        class settings:
            extraction_text_limit = 100000
            agent_max_consecutive_fix_failures = 3

    state = _FakeState()
    client = _FakeClient()
    state.client = client
    g = {
        "run_state": state,
        "context": ctx,
        "paper": paper,
        "extracted_data": [{"mutation": "E327G"}],
        "fix_stalls": {},
        "consecutive_fix_failures": 2,
        "pending_action": {"args": {"field": "all", "reason": "r", "record_index": 0}},
    }
    out = asyncio.run(tool_targeted_fix(g))
    assert client.calls == 0  # invalid_field fails before any LLM call
    assert out["last_fix_result"]["outcome"] == "invalid_field"
    assert out["consecutive_fix_failures"] == 3


def test_decide_user_lists_valid_targeted_fix_fields():
    """The decide prompt must name the valid targeted_fix fields explicitly."""
    from app.engine.prompts import decide_user

    ctx = _ctx(
        [
            {"name": "mutation", "description": "m"},
            {"name": "protein", "description": "p"},
        ]
    )
    prompt = decide_user(ctx, {}, [])
    assert "targeted_fix field must be ONE of: mutation, protein" in prompt
    assert "never 'all', 'record'" in prompt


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


def _agentic_state() -> "object":
    from app.engine.agentic_graph import AgenticState

    return AgenticState()


def test_agentic_auto_checks_drop_deleted():
    """Fix 5: records deleted via repair op=delete must not survive auto-checks."""
    from app.engine.agentic_graph import _run_auto_checks

    agentic = _agentic_state()
    agentic.records = [
        {"record_id": "r1", "mutation": "H274Y", "protein": "NA"},
        {"record_id": "r2", "mutation": "E119V", "protein": "NA", "_deleted": True},
    ]
    _run_auto_checks(agentic, _agentic_ctx())
    assert len(agentic.records) == 1
    assert agentic.records[0]["mutation"] == "H274Y"


def test_agentic_auto_checks_dedupe_after_delete():
    """A deleted record must not block a same-identity replacement record."""
    from app.engine.agentic_graph import _run_auto_checks

    agentic = _agentic_state()
    agentic.records = [
        {"record_id": "r1", "mutation": "H274Y", "_deleted": True},
        {"record_id": "r2", "mutation": "H274Y"},
    ]
    _run_auto_checks(agentic, _agentic_ctx())
    assert len(agentic.records) == 1
    assert not agentic.records[0].get("_deleted")


def test_agentic_finalize_quarantines_quote_check():
    """Fix 4: a stamped _quote_check reason must quarantine the record."""
    from app.engine.agentic_graph import _finalize

    agentic = _agentic_state()
    agentic.records = [
        {"record_id": "r1", "mutation": "H274Y", "_quote_check": "mutation position 274 not found in source text"},
        {"record_id": "r2", "mutation": "E119V"},
    ]
    accepted, quarantined = _finalize(agentic)
    assert len(accepted) == 1
    assert accepted[0]["mutation"] == "E119V"
    assert len(quarantined) == 1
    assert "not found in source text" in quarantined[0]["_quarantine_reason"]


def test_agentic_quote_check_position_semantics():
    """Fix 4: mutation-shaped values pass on position-in-text, not full string."""
    from app.engine.agentic_graph import _quote_check_records

    agentic = _agentic_state()
    agentic.records = [
        # position 274 present, but the exact string "H274Y" is not in the text
        {"record_id": "r1", "mutation": "H274Y"},
        # position 999 absent entirely
        {"record_id": "r2", "mutation": "R999K"},
    ]
    text = "residue 274 of the neuraminidase protein was studied"
    _quote_check_records(agentic, text)
    assert "_quote_check" not in agentic.records[0]
    assert "_quote_check" in agentic.records[1]


def test_agentic_lookup_accepts_mode_key():
    """Fix 3: lookup must honor args {"mode": ...} as documented in the help text."""
    from app.engine.agentic_tools import agentic_lookup

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    text = "the H274Y mutation confers oseltamivir resistance"
    out = asyncio.run(
        agentic_lookup(_FakeState(), paper, text, {"mode": "verify_quote", "quote": "H274Y"}, [])
    )
    assert "FOUND" in out
    out2 = asyncio.run(
        agentic_lookup(_FakeState(), paper, text, {"mode": "get_record", "record_id": "r1"}, [])
    )
    assert "no such record" in out2
    out3 = asyncio.run(
        agentic_lookup(_FakeState(), paper, text, {"mode": "search", "query": "H274Y"}, [])
    )
    assert "1 hit(s)" in out3


def test_agentic_lookup_still_accepts_op_key():
    """Backward compat: the old {"op": ...} spelling keeps working."""
    from app.engine.agentic_tools import agentic_lookup

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    out = asyncio.run(
        agentic_lookup(_FakeState(), paper, paper.full_text, {"op": "verify_quote", "quote": "H274Y"}, [])
    )
    assert "FOUND" in out


def test_reviewer_parse_verdicts_empty_array_is_all_accept():
    """An empty verdicts array is prompt-compliant ("Omit records that are
    fine") and must parse to {} (all-accept default), not None (flag-all)."""
    from app.engine.critique import _parse_verdicts

    assert _parse_verdicts({"verdicts": []}, 3) == {}


def test_reviewer_parse_verdicts_unparseable_is_none():
    """A response with neither shape parses to None (flag-all path)."""
    from app.engine.critique import _parse_verdicts

    assert _parse_verdicts({"unrelated": "shape"}, 2) is None


def test_review_records_unparseable_batch_flags_all_without_crash():
    """Unparseable reviewer response → every record in the batch gets "flag"
    and the loop continues to the next batch (no AttributeError)."""
    from app.engine import critique as critique_mod

    class _FakeClient:
        async def chat(self, *_args, **_kwargs):
            return "this is not json at all <<<>>>"

    class _FakeEmitter:
        pass

    class _FakeState:
        run_id = "test-run"
        log_prompts = False
        emitter = _FakeEmitter()

    context = _ctx([{"name": "mutation", "description": "d"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    records = [{"mutation": f"E{i}G"} for i in range(12)]
    result = asyncio.run(
        critique_mod.review_records(
            _FakeClient(), _FakeState(), paper, context, None, "text", records
        )
    )
    assert len(result) == 12
    for record in result:
        assert record["_reviewer_verdict"] == "flag"
        assert record["_reviewer_note"] == "reviewer response unparseable"
        assert record["error"] == "reviewer flagged this record for review"


def test_review_records_empty_verdicts_array_accepts_all():
    """Empty verdicts array (all records fine) → all records accepted."""
    from app.engine import critique as critique_mod

    class _FakeClient:
        async def chat(self, *_args, **_kwargs):
            return '{"verdicts": []}'

    class _FakeState:
        run_id = "test-run"
        log_prompts = False

    context = _ctx([{"name": "mutation", "description": "d"}])
    paper = Paper(external_id="pubmed:1", title="t", full_text="text")
    records = [{"mutation": "E1G"}, {"mutation": "E2G"}]
    result = asyncio.run(
        critique_mod.review_records(
            _FakeClient(), _FakeState(), paper, context, None, "text", records
        )
    )
    assert len(result) == 2
    for record in result:
        assert record["_reviewer_verdict"] == "accept"
        assert "error" not in record
