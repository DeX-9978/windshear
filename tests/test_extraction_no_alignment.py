"""Regression tests: extraction app must have zero alignment artefacts."""


def test_run_request_has_no_alignment_fields():
    """RunRequest must not carry alignment_template or alignment_enabled after cleanup."""
    from mcp_extraction.models import RunRequest

    fields = RunRequest.model_fields
    assert "alignment_template" not in fields
    assert "alignment_enabled" not in fields


def test_run_result_has_no_alignment_field():
    from mcp_extraction.models import RunResult

    assert "alignment" not in RunResult.model_fields


def test_alignment_symbols_absent_from_app_models():
    import app.models as m

    for name in (
        "AlignmentTemplate",
        "AlignmentFieldMapping",
        "AlignmentReferences",
        "AlignmentRunSummary",
        "ALLOWED_ALIGNMENT_OUTPUT_FIELDS",
    ):
        assert not hasattr(m, name), f"app.models still exports {name}"


def test_alignment_stage_not_importable():
    try:
        import app.pipeline.alignment_stage  # noqa: F401

        assert False, "alignment_stage should be deleted"
    except ModuleNotFoundError:
        pass
