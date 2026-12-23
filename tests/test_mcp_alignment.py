"""Tests for the alignment MCP server."""
from __future__ import annotations

import asyncio
from pathlib import Path


def test_alignment_tools_registered():
    from mcp_seq_alignment.mcp.server import mcp
    tool_names = {t.name for t in mcp._tool_manager.list_tools()}
    for name in ("run_alignment", "get_alignment_result", "cancel_alignment",
                 "validate_alignment_template", "get_export", "list_alignment_outputs"):
        assert name in tool_names, f"tool {name!r} not registered"


def test_validate_alignment_template_ok():
    from mcp_seq_alignment.mcp.server import validate_alignment_template
    result = validate_alignment_template(
        alignment_template={
            "mapping": {"mutation": "Mutation", "protein": "Protein"},
            "references": {"global_fasta": ">ref\nMEKL\n"},
            "output_fields": [],
        },
        field_names=["Mutation", "Protein"],
    )
    assert result["valid"] is True
    assert result["problems"] == []


def test_validate_alignment_template_missing_column():
    from mcp_seq_alignment.mcp.server import validate_alignment_template
    result = validate_alignment_template(
        alignment_template={
            "mapping": {"mutation": "Mutation", "protein": "Protein"},
            "references": {"global_fasta": ">ref\nMEKL\n"},
            "output_fields": [],
        },
        field_names=["NotMutation", "Protein"],
    )
    assert result["valid"] is False
    assert len(result["problems"]) >= 1


def test_run_alignment_empty_records():
    from mcp_seq_alignment.mcp.server import run_alignment
    result = asyncio.get_event_loop().run_until_complete(
        run_alignment(
            alignment_template={
                "mapping": {"mutation": "Mutation", "protein": "Protein"},
                "references": {"global_fasta": ">ref\nMEKL\n"},
                "output_fields": [],
            },
            records=[],
        )
    )
    assert result.get("status") == "skipped"
    assert "no records" in (result.get("message") or "").lower()


def test_run_alignment_missing_tsv_column():
    from mcp_seq_alignment.mcp.server import run_alignment
    result = asyncio.get_event_loop().run_until_complete(
        run_alignment(
            alignment_template={
                "mapping": {"mutation": "Mutation", "protein": "Protein"},
                "references": {"global_fasta": ">ref\nMEKL\n"},
                "output_fields": [],
            },
            records=[{"external_id": "x", "NotMutation": "E327G", "Protein": "HA"}],
        )
    )
    assert result.get("status") in ("skipped", "failed", "error") or "error" in result


def test_references_reject_file_path(tmp_path):
    """Stage 3b: filesystem paths are no longer accepted — inline FASTA text only."""
    import pytest
    from mcp_seq_alignment.mcp.template import AlignmentTemplate
    fasta = tmp_path / "refs.fasta"
    fasta.write_text(">ref\nMEKL\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be inline FASTA text"):
        AlignmentTemplate.from_dict(
            {
                "mapping": {"mutation": "Mutation", "protein": "Protein"},
                "references": {"global_fasta": str(fasta)},
                "output_fields": [],
            }
        )


def test_references_reject_nonexistent_path():
    """A non-existent path is also rejected (not treated as inline FASTA)."""
    import pytest
    from mcp_seq_alignment.mcp.template import AlignmentTemplate
    with pytest.raises(ValueError, match="must be inline FASTA text"):
        AlignmentTemplate.from_dict(
            {
                "mapping": {"mutation": "Mutation", "protein": "Protein"},
                "references": {"global_fasta": str(Path("Z:/no/such/file.fasta"))},
                "output_fields": [],
            }
        )


def test_references_still_accept_inline_text():
    from mcp_seq_alignment.mcp.template import AlignmentTemplate
    template = AlignmentTemplate.from_dict(
        {
            "mapping": {"mutation": "Mutation", "protein": "Protein"},
            "references": {"global_fasta": ">ref\nMEKL\n"},
            "output_fields": [],
        }
    )
    assert template.references.global_fasta == ">ref\nMEKL"


def test_no_app_import_in_alignment_server():
    import sys
    before = set(sys.modules)
    import mcp_seq_alignment.mcp.server  # noqa: F401
    after = set(sys.modules)
    app_mods = [m for m in (after - before) if m.startswith("app.")]
    assert not app_mods, f"app.* imported: {app_mods}"
