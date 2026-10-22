"""Unit tests for Windshear core modules (no network, no LLM)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DB_PATH", tempfile.mktemp(suffix=".db"))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())

from app.llm.parsers import parse_json_array, parse_json_lines, parse_json_object  # noqa: E402
from app.llm.chunking import rolling_chunks  # noqa: E402
from app.engine.verify import verify_records  # noqa: E402
from app.engine.normalize import normalize_records  # noqa: E402
from app.domain.domains import detect  # noqa: E402
from app.models import ExtractionContext, ExtractionField, Paper  # noqa: E402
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
