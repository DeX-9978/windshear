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
from app.models import ExtractionContext, ExtractionField  # noqa: E402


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
