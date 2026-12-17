"""Tests for the extraction MCP server."""
from __future__ import annotations

import asyncio


def test_extraction_tools_registered():
    from mcp_extraction.mcp.extraction import mcp
    tool_names = {t.name for t in mcp._tool_manager.list_tools()}
    for name in ("run_extraction_query", "run_extraction_pdf", "get_run",
                 "get_run_events", "cancel_run", "create_dataset",
                 "list_datasets", "get_dataset_records"):
        assert name in tool_names, f"tool {name!r} not registered"


def test_get_run_missing_returns_error():
    from mcp_extraction.mcp.extraction import get_run
    result = asyncio.get_event_loop().run_until_complete(get_run("no-such-run"))
    assert "error" in result


def test_get_run_response_has_no_pipeline_internals():
    from mcp_extraction.mcp.extraction import get_run
    result = asyncio.get_event_loop().run_until_complete(get_run("no-such-run"))
    forbidden = {"stop_reason", "triage_reason", "llm_calls", "llm_tokens", "llm_duration_ms"}
    for key in forbidden:
        assert key not in result, f"pipeline internal {key!r} leaked into MCP response"


def test_cancel_missing_run_returns_error():
    from mcp_extraction.mcp.extraction import cancel_run
    result = asyncio.get_event_loop().run_until_complete(cancel_run("no-such-run"))
    assert "error" in result


def test_get_run_tsv_includes_review_columns():
    from mcp_extraction.mcp.extraction import _records_to_tsv
    records = [
        {
            "external_id": "pubmed:1",
            "title": "Test Paper",
            "year": "2024",
            "doi": "10.1/x",
            "record_id": "r1",
            "quarantine_reason": None,
            "reviewer_verdict": "accept",
            "reviewer_note": "ok",
            "mutation": "H274Y",
        },
        {
            "external_id": "pubmed:1",
            "title": "Test Paper",
            "year": "2024",
            "doi": "10.1/x",
            "record_id": "r2",
            "quarantine_reason": "reviewer flagged: out of scope",
            "reviewer_verdict": "flag",
            "reviewer_note": "out of scope",
            "mutation": "E119V",
        },
    ]
    tsv = _records_to_tsv(records, ["mutation"])
    header = tsv.splitlines()[0]
    cols = header.split("\t")
    assert cols == [
        "external_id", "title", "year", "doi",
        "record_id", "quarantine_reason", "reviewer_verdict", "reviewer_note",
        "mutation",
    ]
    rows = [line.split("\t") for line in tsv.splitlines()[1:]]
    assert len(rows) == 2
    assert rows[0][cols.index("reviewer_verdict")] == "accept"
    assert rows[1][cols.index("quarantine_reason")] == "reviewer flagged: out of scope"
    assert rows[1][cols.index("reviewer_verdict")] == "flag"
