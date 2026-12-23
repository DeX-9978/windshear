"""Tests for the extraction MCP server."""
from __future__ import annotations

import asyncio
import shutil

import pytest


def test_extraction_tools_registered():
    from mcp_extraction.mcp.extraction import mcp
    tool_names = {t.name for t in mcp._tool_manager.list_tools()}
    for name in ("run_extraction_query", "run_extraction_pdf", "get_run",
                 "get_records", "get_run_tsv", "get_run_events", "cancel_run",
                 "create_dataset", "list_datasets", "get_dataset_records",
                 "get_export"):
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


# ---------------------------------------------------------------------------
# Helpers shared by Task 3 + Task 4 tests
# ---------------------------------------------------------------------------


def _make_disk_run(tmp_path, run_id: str, n_records: int):
    """Write a completed run with n_records accepted records to tmp_path."""
    from mcp_extraction.pipeline import persistence
    from mcp_extraction.models import PaperResult, PaperStatus

    persistence.create_run_row(
        run_id, input_type="query", query="q",
        context={"fields": [{"name": "mutation", "description": "mutation"}]},
        dataset_name=None,
    )
    persistence.update_run_row(run_id, status="completed")
    pr = PaperResult(
        external_id="pubmed:1",
        status=PaperStatus.ACCEPTED,
        records=[
            {"record_id": f"r{i}", "_reviewer_verdict": "accept", "mutation": f"M{i}"}
            for i in range(n_records)
        ],
    )
    persistence.write_paper_row(run_id, pr)


# ---------------------------------------------------------------------------
# Task 3: paginate get_run + new get_records tool
# ---------------------------------------------------------------------------


def test_get_run_returns_has_more_when_records_exceed_limit(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore
    from mcp_extraction.mcp.extraction import get_run

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    _make_disk_run(tmp_path, "gr001", 5)
    result = asyncio.get_event_loop().run_until_complete(get_run("gr001", limit=3, offset=0))
    assert "error" not in result
    assert len(result["records"]) == 3
    assert result["has_more"] is True
    assert result["total_records"] == 5
    assert result["offset"] == 0


def test_get_run_limit_zero_returns_no_records(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore
    from mcp_extraction.mcp.extraction import get_run

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    _make_disk_run(tmp_path, "gr002", 3)
    result = asyncio.get_event_loop().run_until_complete(get_run("gr002", limit=0, offset=0))
    assert "error" not in result
    assert result["records"] == []
    assert result["total_records"] == 3
    assert result["has_more"] is True


def test_get_run_status_recovered_from_papers_tsv(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.models import PaperResult, PaperStatus
    from mcp_extraction.mcp.extraction import get_run

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "gr003"
    persistence.create_run_row(
        run_id, input_type="query", query="q",
        context={"fields": [{"name": "mutation", "description": "m"}]},
        dataset_name=None,
    )
    # Leave status as "pending" (non-terminal, as if server crashed before final update)
    pr = PaperResult(
        external_id="pubmed:1", status=PaperStatus.ACCEPTED,
        records=[{"record_id": "r1", "_reviewer_verdict": "accept", "mutation": "H274Y"}],
    )
    persistence.write_paper_row(run_id, pr)
    result = asyncio.get_event_loop().run_until_complete(get_run(run_id, limit=10, offset=0))
    assert "error" not in result
    assert result["status"] == "completed"


def test_get_records_returns_page(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore
    from mcp_extraction.mcp.extraction import get_records

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    _make_disk_run(tmp_path, "rec001", 5)
    result = asyncio.get_event_loop().run_until_complete(get_records("rec001", offset=2, limit=2))
    assert "error" not in result
    assert len(result["records"]) == 2
    assert result["records"][0]["mutation"] == "M2"
    assert result["has_more"] is True
    assert result["total_records"] == 5


def test_get_records_error_when_run_in_progress(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.mcp.extraction import get_records

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "rec002"
    persistence.create_run_row(
        run_id, input_type="query", query="q",
        context={"fields": [{"name": "mutation", "description": "m"}]},
        dataset_name=None,
    )
    # status remains "pending" and no papers written
    result = asyncio.get_event_loop().run_until_complete(get_records(run_id, offset=0, limit=10))
    assert "error" in result


# ---------------------------------------------------------------------------
# Task 4: paginate get_run_tsv
# ---------------------------------------------------------------------------


def test_get_run_tsv_paginated(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore
    from mcp_extraction.mcp.extraction import get_run_tsv

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    _make_disk_run(tmp_path, "tsv001", 5)
    result = asyncio.get_event_loop().run_until_complete(get_run_tsv("tsv001", offset=0, limit=3))
    assert "error" not in result
    lines = result["tsv"].splitlines()
    assert lines[0].startswith("external_id\t")  # header
    assert len(lines) == 4  # header + 3 data rows
    assert result["has_more"] is True
    assert result["total_records"] == 5


def test_get_run_tsv_no_limit_returns_all(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore
    from mcp_extraction.mcp.extraction import get_run_tsv

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    _make_disk_run(tmp_path, "tsv002", 5)
    result = asyncio.get_event_loop().run_until_complete(get_run_tsv("tsv002", offset=0, limit=0))
    assert "error" not in result
    lines = [l for l in result["tsv"].splitlines() if l]
    assert len(lines) == 6  # header + 5 data rows
    assert result["has_more"] is False
    assert result["total_records"] == 5


def test_get_run_tsv_header_present_on_every_page(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore
    from mcp_extraction.mcp.extraction import get_run_tsv

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    _make_disk_run(tmp_path, "tsv003", 5)
    result = asyncio.get_event_loop().run_until_complete(get_run_tsv("tsv003", offset=2, limit=2))
    assert "error" not in result
    lines = result["tsv"].splitlines()
    assert lines[0].startswith("external_id\t")  # header always first
    assert len(lines) == 3  # header + 2 data rows
