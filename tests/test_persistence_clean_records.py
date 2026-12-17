"""Tests for persistence.get_clean_records — all-records extraction output for MCP."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path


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
