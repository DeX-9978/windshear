"""Tests for persistence.get_clean_records — all-records extraction output for MCP."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest


def _make_paper_row(external_id, title, year, doi, status, records):
    return {
        "external_id": external_id,
        "title": title,
        "year": year,
        "doi": doi,
        "status": status,
        "records": json.dumps(records) if records is not None else None,
        "stop_reason": None,
        "triage_reason": None,
        "error": None,
        "authors": None,
        "source": None,
        "url": None,
        "record_count": len(records) if records else 0,
    }


def _setup_run(root, run_id, paper_rows):
    from mcp_extraction.pipeline import filestore, persistence

    orig = filestore.output_root
    filestore.output_root = lambda: root
    try:
        persistence.create_run_row(run_id, input_type="query", query="test", context={}, dataset_name=None)
        for row in paper_rows:
            from mcp_extraction.models import PaperResult, PaperStatus
            pr = PaperResult(
                external_id=row["external_id"],
                title=row["title"],
                year=row["year"],
                doi=row["doi"],
                status=PaperStatus(row["status"]),
                records=json.loads(row["records"]) if row["records"] else [],
            )
            persistence.write_paper_row(run_id, pr)
    finally:
        filestore.output_root = orig
    return orig


def test_get_clean_records_includes_quarantined_with_review_info():
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    orig = filestore.output_root
    filestore.output_root = lambda: root
    try:
        run_id = "test001"
        persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
        from mcp_extraction.models import PaperResult, PaperStatus
        pr = PaperResult(
            external_id="pubmed:1",
            title="Test Paper",
            year=2024,
            doi="10.1/x",
            status=PaperStatus.ACCEPTED,
            records=[
                {
                    "record_id": "r1",
                    "mutation": "H274Y",
                    "protein": "NA",
                    "_reviewer_verdict": "accept",
                    "_reviewer_note": "supported by quote",
                },
                {
                    "record_id": "r2",
                    "mutation": "E119V",
                    "protein": "PB1",
                    "_quarantine_reason": "reviewer flagged: out of scope",
                    "_reviewer_verdict": "flag",
                    "_reviewer_note": "out of scope",
                },
            ],
        )
        persistence.write_paper_row(run_id, pr)
        records = persistence.get_clean_records(run_id, ["mutation", "protein"])
        assert len(records) == 2
        clean = records[0]
        assert clean["mutation"] == "H274Y"
        assert clean["protein"] == "NA"
        assert clean["external_id"] == "pubmed:1"
        assert clean["title"] == "Test Paper"
        assert clean["year"] == "2024"
        assert clean["doi"] == "10.1/x"
        assert clean["record_id"] == "r1"
        assert clean["quarantine_reason"] is None
        assert clean["reviewer_verdict"] == "accept"
        assert clean["reviewer_note"] == "supported by quote"
        quarantined = records[1]
        assert quarantined["mutation"] == "E119V"
        assert quarantined["record_id"] == "r2"
        assert quarantined["quarantine_reason"] == "reviewer flagged: out of scope"
        assert quarantined["reviewer_verdict"] == "flag"
        assert quarantined["reviewer_note"] == "out of scope"
    finally:
        filestore.output_root = orig
        shutil.rmtree(root, ignore_errors=True)


def test_get_clean_records_skips_non_accepted_papers():
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    orig = filestore.output_root
    filestore.output_root = lambda: root
    try:
        run_id = "test002"
        persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
        from mcp_extraction.models import PaperResult, PaperStatus
        for status in (PaperStatus.FAILED, PaperStatus.REJECTED):
            pr = PaperResult(
                external_id=f"pubmed:{status.value}",
                status=status,
                records=[{"mutation": "H274Y"}],
            )
            persistence.write_paper_row(run_id, pr)
        records = persistence.get_clean_records(run_id, ["mutation"])
        assert records == []
    finally:
        filestore.output_root = orig
        shutil.rmtree(root, ignore_errors=True)


def test_get_clean_records_only_returns_named_fields():
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    orig = filestore.output_root
    filestore.output_root = lambda: root
    try:
        run_id = "test003"
        persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
        from mcp_extraction.models import PaperResult, PaperStatus
        pr = PaperResult(
            external_id="pubmed:1",
            status=PaperStatus.ACCEPTED,
            records=[{"mutation": "H274Y", "protein": "NA", "extra_field": "should_not_appear"}],
        )
        persistence.write_paper_row(run_id, pr)
        records = persistence.get_clean_records(run_id, ["mutation"])
        assert "protein" not in records[0]
        assert "extra_field" not in records[0]
        assert "mutation" in records[0]
    finally:
        filestore.output_root = orig
        shutil.rmtree(root, ignore_errors=True)


def test_get_clean_records_null_and_blank_fields_become_not_defined():
    from mcp_extraction.pipeline import filestore, persistence

    root = Path(tempfile.mkdtemp())
    orig = filestore.output_root
    filestore.output_root = lambda: root
    try:
        run_id = "test004"
        persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
        from mcp_extraction.models import PaperResult, PaperStatus
        pr = PaperResult(
            external_id="pubmed:1",
            status=PaperStatus.ACCEPTED,
            records=[
                {
                    "record_id": "r1",
                    "mutation": "H274Y",
                    "Neutral_AA": None,
                    "Negative_AA": "",
                },
            ],
        )
        persistence.write_paper_row(run_id, pr)
        records = persistence.get_clean_records(run_id, ["mutation", "Neutral_AA", "Negative_AA"])
        assert len(records) == 1
        clean = records[0]
        assert clean["mutation"] == "H274Y"
        assert clean["Neutral_AA"] == "not defined"
        assert clean["Negative_AA"] == "not defined"
        assert clean["quarantine_reason"] is None
        assert clean["reviewer_verdict"] is None
        assert clean["reviewer_note"] is None
    finally:
        filestore.output_root = orig
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Task 1: count_clean_records and infer_run_status
# ---------------------------------------------------------------------------


def test_count_clean_records_matches_get_clean_records(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.models import PaperResult, PaperStatus

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "cnt001"
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    pr = PaperResult(
        external_id="pubmed:1",
        status=PaperStatus.ACCEPTED,
        records=[
            {"record_id": "r1", "_reviewer_verdict": "accept", "mutation": "H274Y"},
            {"record_id": "r2", "_reviewer_verdict": "flag", "mutation": "E119V"},
        ],
    )
    persistence.write_paper_row(run_id, pr)
    assert persistence.count_clean_records(run_id) == len(
        persistence.get_clean_records(run_id, ["mutation"])
    )


def test_infer_run_status_leaves_terminal_unchanged(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "inf_term"
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    for status in ("completed", "partial", "failed", "cancelled"):
        row = {"run_id": run_id, "status": status}
        result = persistence.infer_run_status(run_id, row)
        assert result["status"] == status
        assert "_status_inferred" not in result


def test_infer_run_status_all_succeeded(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.models import PaperResult, PaperStatus

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "inf001"
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    pr = PaperResult(
        external_id="pubmed:1",
        status=PaperStatus.ACCEPTED,
        records=[{"record_id": "r1", "_reviewer_verdict": "accept", "mutation": "H274Y"}],
    )
    persistence.write_paper_row(run_id, pr)
    row = {"run_id": run_id, "status": "extracting", "max_papers": None}
    result = persistence.infer_run_status(run_id, row)
    assert result["status"] == "completed"
    assert result["total_papers"] == 1
    assert result["total_failed"] == 0
    assert result["_status_inferred"] is True


def test_infer_run_status_some_failed(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.models import PaperResult, PaperStatus

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "inf002"
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    for eid, st in [("pubmed:1", PaperStatus.ACCEPTED), ("pubmed:2", PaperStatus.FAILED)]:
        persistence.write_paper_row(
            run_id,
            PaperResult(
                external_id=eid,
                status=st,
                records=(
                    [{"record_id": "r1", "_reviewer_verdict": "accept", "mutation": "X"}]
                    if st == PaperStatus.ACCEPTED
                    else []
                ),
            ),
        )
    row = {"run_id": run_id, "status": "extracting", "max_papers": None}
    result = persistence.infer_run_status(run_id, row)
    assert result["status"] == "partial"
    assert result["total_failed"] == 1


def test_infer_run_status_no_papers_returns_unchanged(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import filestore, persistence

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "inf003"
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    row = {"run_id": run_id, "status": "ranking", "max_papers": 5}
    result = persistence.infer_run_status(run_id, row)
    assert result["status"] == "ranking"
    assert "_status_inferred" not in result


# ---------------------------------------------------------------------------
# Task 2: get_clean_records_page
# ---------------------------------------------------------------------------


def _make_accepted_run(tmp_path, monkeypatch, run_id: str, n_records: int):
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.models import PaperResult, PaperStatus

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    pr = PaperResult(
        external_id="pubmed:1",
        status=PaperStatus.ACCEPTED,
        records=[
            {"record_id": f"r{i}", "_reviewer_verdict": "accept", "mutation": f"M{i}"}
            for i in range(n_records)
        ],
    )
    persistence.write_paper_row(run_id, pr)


def test_get_clean_records_page_first_page(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import persistence

    _make_accepted_run(tmp_path, monkeypatch, "page001", 5)
    page = persistence.get_clean_records_page("page001", ["mutation"], offset=0, limit=3)
    assert len(page) == 3
    assert page[0]["mutation"] == "M0"
    assert page[2]["mutation"] == "M2"


def test_get_clean_records_page_second_page(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import persistence

    _make_accepted_run(tmp_path, monkeypatch, "page002", 5)
    page = persistence.get_clean_records_page("page002", ["mutation"], offset=3, limit=3)
    assert len(page) == 2
    assert page[0]["mutation"] == "M3"
    assert page[1]["mutation"] == "M4"


def test_get_clean_records_page_offset_beyond_end(tmp_path, monkeypatch):
    from mcp_extraction.pipeline import persistence

    _make_accepted_run(tmp_path, monkeypatch, "page003", 1)
    page = persistence.get_clean_records_page("page003", ["mutation"], offset=100, limit=50)
    assert page == []


def test_count_clean_records_includes_records_with_no_verdict(tmp_path, monkeypatch):
    """count_clean_records must agree with get_clean_records even for records lacking a verdict."""
    from mcp_extraction.pipeline import filestore, persistence
    from mcp_extraction.models import PaperResult, PaperStatus

    monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
    run_id = "cnt_noverd"
    persistence.create_run_row(run_id, input_type="query", query="q", context={}, dataset_name=None)
    pr = PaperResult(
        external_id="pubmed:1",
        status=PaperStatus.ACCEPTED,
        records=[
            {"record_id": "r1", "_reviewer_verdict": "accept", "mutation": "H274Y"},
            {"record_id": "r2", "mutation": "E119V"},  # no _reviewer_verdict
        ],
    )
    persistence.write_paper_row(run_id, pr)
    count = persistence.count_clean_records(run_id)
    full = persistence.get_clean_records(run_id, ["mutation"])
    assert count == len(full)  # must be 2, not 1
