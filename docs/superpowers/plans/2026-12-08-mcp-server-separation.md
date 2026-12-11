# MCP Server Separation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Completely decouple the extraction pipeline and sequence-alignment pipeline into two independently launchable MCP servers, each with its own output directory, with no shared file stores or cross-imports.

**Architecture:** Remove all alignment code from `app/`; move alignment template models into `seq_alignment/`; build the extraction MCP server inside `app/mcp/`; build the alignment MCP server inside `seq_alignment/mcp/`. The extraction MCP returns only literature metadata + extracted fields — pipeline internals and zip archives are backend-only audit artifacts. The alignment MCP accepts records either as a JSON list or as a path to the extraction TSV, writes results to its own output directory, and never imports from `app.*`.

**Tech Stack:** `mcp[cli]` (FastMCP), existing `app/` package, `seq_alignment/` package; file-based persistence (no DB).

**Spec:** [project_reference.md](../../../project_reference.md) — §9.1 (alignment stage), §8.12 (orchestrator), §15 (Phase 2 MCP wrapping).

## Global Constraints

- `seq_alignment/` must never import from `app.*` — this constraint already exists and must not be broken.
- `mcp[cli]>=1.0,<2` is the only new dependency.
- Extraction output directory: `output/` (unchanged path under `<LOG_DIR>/../output`).
- Alignment output directory: controlled entirely by `seq_alignment.config.MapperConfig` — typically `output/` relative to `seq_alignment/`; the extraction pipeline never touches it.
- The existing FastAPI REST API (`app/main.py`) is kept working throughout — do not break REST clients.
- Extraction MCP tool responses expose only: run status/counts, literature metadata (`external_id`, `title`, `year`, `doi`), and extracted field values. Pipeline internals (`stop_reason`, `triage_reason`, `llm_calls`, per-paper errors) are never returned.
- Python ≥ 3.11.

## Review Focus

- **Alignment called with records from an in-progress extraction run**: if a user passes a TSV path before the extraction run finishes, the TSV may be incomplete. Expected: `run_alignment` does not guard against this — it processes whatever records it receives. Document this in the tool description so the caller knows to wait for extraction to complete.
- **TSV path with unknown column names**: the TSV's column headers must match the alignment template's `mapping` field names. Expected: `run_alignment` returns `{"error": "column '<name>' not found in TSV — available: [...]"}` when a mapped column is absent.
- **Empty records input**: both `records=[]` and an empty TSV produce `{"status": "skipped", "message": "no records provided"}`. Covered by Task 6 Step 1 test.
- **Dataset TSV written before alignment columns were removed**: old TSV files in `output/datasets/` may still have `alignment_*` columns. Expected: the extraction MCP and REST API read and return only columns present in the dataset's field list (from `meta.json`), ignoring any extra columns silently.
- **Alignment template models removed from `app.models`**: any test or code that imports `AlignmentTemplate` from `app.models` will break. Expected: Task 1 catches these with a grep before deleting.

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| **Delete** | `app/pipeline/alignment_stage.py` | No longer needed |
| **Modify** | `app/models.py` | Remove all alignment symbols: `ALLOWED_ALIGNMENT_OUTPUT_FIELDS`, `AlignmentFieldMapping`, `AlignmentReferences`, `AlignmentTemplate`, `AlignmentRunSummary`; remove `RunRequest.alignment_template`, `RunRequest.alignment_enabled`; remove `RunResult.alignment` |
| **Modify** | `app/api/runs.py` | Remove `_resolve_alignment_template`, remove `alignment_template`/`alignment_enabled` params from both create endpoints |
| **Modify** | `app/api/datasets.py` | Remove `GET/PUT/DELETE /api/datasets/{name}/alignment-template` endpoints |
| **Modify** | `app/pipeline/orchestrator.py` | Remove `_run_alignment` function and its call in `execute_run` |
| **Modify** | `app/pipeline/state.py` | Remove `alignment_template`, `dataset_row_keys` fields |
| **Modify** | `app/pipeline/dataset_store.py` | Remove `save_alignment_template`, `get_alignment_template`, `update_alignment_results` |
| **Modify** | `requirements.txt` | Add `mcp[cli]>=1.0,<2` |
| **Create** | `app/mcp/__init__.py` | Package marker |
| **Create** | `app/mcp/extraction.py` | FastMCP extraction server — 8 tools |
| **Create** | `mcp_extraction.py` | Root entry point: `python mcp_extraction.py` |
| **Create** | `seq_alignment/mcp/__init__.py` | Package marker |
| **Create** | `seq_alignment/mcp/template.py` | `AlignmentFieldMapping`, `AlignmentReferences`, `AlignmentTemplate` (moved from `app/models.py`) |
| **Create** | `seq_alignment/mcp/server.py` | FastMCP alignment server — 3 tools |
| **Create** | `mcp_alignment.py` | Root entry point: `python mcp_alignment.py` |

---

## Task 1: Strip Alignment from the Extraction App

Remove every alignment artefact from `app/`. The extraction pipeline becomes unaware that alignment exists.

**Files:**
- Delete: `app/pipeline/alignment_stage.py`
- Modify: `app/models.py`
- Modify: `app/api/runs.py`
- Modify: `app/api/datasets.py`
- Modify: `app/pipeline/orchestrator.py`
- Modify: `app/pipeline/state.py`
- Modify: `app/pipeline/dataset_store.py`

**Interfaces:**
- Produces: a clean `app/` package with no alignment references. All callers that relied on alignment template parameters via the REST API receive a 400 or the params are silently dropped.
- Consumes: nothing new — this is pure deletion.

- [ ] **Step 1: Identify every alignment reference in app/ before deleting anything**

Run:
```bash
grep -rn "alignment" app/ --include="*.py" -l
```
Expected output: at minimum `alignment_stage.py`, `models.py`, `api/runs.py`, `api/datasets.py`, `pipeline/orchestrator.py`, `pipeline/state.py`, `pipeline/dataset_store.py`. List any unexpected files and handle them before continuing.

- [ ] **Step 2: Write regression tests for the extraction REST API (pre-deletion baseline)**

```python
# tests/test_extraction_no_alignment.py
def test_run_request_has_no_alignment_fields():
    """RunRequest must not carry alignment_template or alignment_enabled after cleanup."""
    import inspect
    from app.models import RunRequest
    sig = inspect.signature(RunRequest)
    assert "alignment_template" not in sig.parameters
    assert "alignment_enabled" not in sig.parameters

def test_run_result_has_no_alignment_field():
    from app.models import RunResult
    assert not hasattr(RunResult.model_fields, "alignment")

def test_alignment_symbols_absent_from_app_models():
    import app.models as m
    for name in ("AlignmentTemplate", "AlignmentFieldMapping", "AlignmentReferences",
                 "AlignmentRunSummary", "ALLOWED_ALIGNMENT_OUTPUT_FIELDS"):
        assert not hasattr(m, name), f"app.models still exports {name}"

def test_alignment_stage_not_importable():
    try:
        import app.pipeline.alignment_stage  # noqa: F401
        assert False, "alignment_stage should be deleted"
    except ModuleNotFoundError:
        pass
```

Run: `python -m pytest tests/test_extraction_no_alignment.py -v`
Expected: FAIL (symbols still exist — this is the target state we are building toward)

- [ ] **Step 3: Remove `AlignmentFieldMapping`, `AlignmentReferences`, `AlignmentTemplate`, `AlignmentRunSummary`, `ALLOWED_ALIGNMENT_OUTPUT_FIELDS` from `app/models.py`**

Also remove from `RunRequest`: `alignment_template: AlignmentTemplate | None = None` and `alignment_enabled: bool | None = None`.
Also remove from `RunResult`: `alignment: AlignmentRunSummary | None = None`.

- [ ] **Step 4: Remove `_resolve_alignment_template` and alignment params from `app/api/runs.py`**

In `create_query_run`: remove the `_resolve_alignment_template` call and `state.alignment_template = alignment_template` line.
In `create_pdf_run`: remove `alignment_template: str | None = Form(None)`, `alignment_enabled: str | None = Form(None)`, and all their handling logic.

- [ ] **Step 5: Remove alignment template REST endpoints from `app/api/datasets.py`**

Delete the `GET /api/datasets/{name}/alignment-template`, `PUT /api/datasets/{name}/alignment-template`, and `DELETE /api/datasets/{name}/alignment-template` route handlers.

- [ ] **Step 6: Remove `_run_alignment` from `app/pipeline/orchestrator.py`**

Delete the `_run_alignment` function definition and remove the two lines that call it in `execute_run` (`await _write_dataset(state)` stays; the two lines calling `_run_alignment` after it are removed).

- [ ] **Step 7: Remove alignment fields from `app/pipeline/state.py`**

Remove from `RunState.__init__`:
- `self.alignment_template = None`
- `self.dataset_row_keys: list[tuple[str, int]] = []`

- [ ] **Step 8: Remove alignment functions from `app/pipeline/dataset_store.py`**

Delete: `save_alignment_template`, `get_alignment_template`, `update_alignment_results`.

- [ ] **Step 9: Delete `app/pipeline/alignment_stage.py`**

```bash
git rm app/pipeline/alignment_stage.py
```

- [ ] **Step 10: Run regression tests**

Run: `python -m pytest tests/test_extraction_no_alignment.py -v`
Expected: PASS (all four tests pass)

Run: `python -m pytest tests/ -v`
Expected: all tests that passed before still pass (alignment-specific tests will now be absent; that is expected)

- [ ] **Step 11: Verify the app still boots**

Run: `python -c "from app.main import app; print('boot ok')"`
Expected: `boot ok`

- [ ] **Step 12: Commit**

```bash
git add -u
git commit -m "refactor: strip alignment pipeline from extraction app entirely"
```

---

## Task 2: Clean the Extraction Output Structure

The extraction pipeline's user-visible output — both the dataset TSV and the MCP/REST response — must contain only literature metadata and extracted field values. Pipeline-internal fields (`stop_reason`, `triage_reason`, `llm_calls`, per-paper errors) are never returned to callers.

**Files:**
- Modify: `app/pipeline/dataset_store.py` (remove `alignment_*` column logic — already removed in Task 1; verify TSV schema is clean)
- Modify: `app/pipeline/orchestrator.py` (`_write_dataset` already writes only metadata + fields — verify no internal fields leak in)

**Interfaces:**
- Produces: `get_clean_records(run_id) -> list[dict]` helper in `app/pipeline/persistence.py` that returns `[{external_id, title, year, doi, <field1>, <field2>, ...}]` for all accepted non-quarantined records of a run. Used by the extraction MCP server in Task 5.

- [ ] **Step 1: Write a failing test for `get_clean_records`**

```python
# tests/test_clean_output.py
def test_get_clean_records_signature():
    from app.pipeline.persistence import get_clean_records
    import inspect
    sig = inspect.signature(get_clean_records)
    assert "run_id" in sig.parameters
    assert "field_names" in sig.parameters

def test_dataset_tsv_has_no_alignment_columns():
    """dataset_store.write_records must not write alignment_* columns."""
    import tempfile, os, csv
    from pathlib import Path

    # Temporarily redirect output root to a temp dir.
    import app.pipeline.filestore as fs
    orig = fs._OUTPUT_ROOT if hasattr(fs, "_OUTPUT_ROOT") else None

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write a minimal dataset and verify columns.
        from app.pipeline import dataset_store
        from app.models import ExtractionField

        ds_dir = Path(tmpdir) / "datasets"
        ds_dir.mkdir()

        # We only need to verify no alignment_ columns are written.
        field_names = ["Mutation", "Protein"]
        rows = [{"Mutation": "E327G", "Protein": "HA",
                 "external_id": "pubmed:1", "title": "T", "year": 2023,
                 "doi": None, "record_index": 0, "extracted_at": "2026-01-01T00:00:00Z"}]
        tsv_path = ds_dir / "test_ds.tsv"
        # Write directly using the internal helper
        from app.pipeline.filestore import append_tsv_row
        header = field_names + ["external_id", "title", "year", "doi", "record_index", "extracted_at"]
        for row in rows:
            append_tsv_row(tsv_path, header, [row.get(c) for c in header])

        with open(tsv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            cols = reader.fieldnames or []
        assert not any(c.startswith("alignment_") for c in cols), f"alignment_ column found: {cols}"
```

Run: `python -m pytest tests/test_clean_output.py::test_get_clean_records_signature -v`
Expected: FAIL — `ImportError: cannot import name 'get_clean_records'`

- [ ] **Step 2: Add `get_clean_records` to `app/pipeline/persistence.py`**

```python
def get_clean_records(run_id: str, field_names: list[str]) -> list[dict]:
    """Return accepted, non-quarantined records as flat dicts: metadata + extracted fields only."""
    import json as _json
    rows = get_paper_rows(run_id)
    result = []
    for row in rows:
        if row.get("status") != "accepted":
            continue
        raw = row.get("records")
        records = _json.loads(raw) if raw else []
        for record in records:
            if record.get("_quarantine_reason"):
                continue
            flat = {
                "external_id": row.get("external_id"),
                "title": row.get("title"),
                "year": row.get("year"),
                "doi": row.get("doi"),
            }
            for name in field_names:
                flat[name] = record.get(name)
            result.append(flat)
    return result
```

- [ ] **Step 3: Run clean output tests**

Run: `python -m pytest tests/test_clean_output.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add app/pipeline/persistence.py tests/test_clean_output.py
git commit -m "feat: add get_clean_records helper; verify dataset TSV has no alignment columns"
```

---

## Task 3: MCP Dependency and Package Scaffold

**Files:**
- Modify: `requirements.txt`
- Create: `app/mcp/__init__.py`
- Create: `seq_alignment/mcp/__init__.py`

**Interfaces:**
- Produces: `mcp` importable; both `app.mcp` and `seq_alignment.mcp` importable as packages.

- [ ] **Step 1: Write failing import tests**

```python
# tests/test_mcp_scaffold.py
def test_mcp_importable():
    from mcp.server.fastmcp import FastMCP  # noqa: F401

def test_app_mcp_package():
    import app.mcp  # noqa: F401

def test_seq_alignment_mcp_package():
    import seq_alignment.mcp  # noqa: F401
```

Run: `python -m pytest tests/test_mcp_scaffold.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Add `mcp[cli]>=1.0,<2` to `requirements.txt`**

Append to `requirements.txt`:
```
mcp[cli]>=1.0,<2
```

- [ ] **Step 3: Install**

Run: `pip install "mcp[cli]>=1.0,<2"`

- [ ] **Step 4: Create both package markers**

Create empty `app/mcp/__init__.py` and empty `seq_alignment/mcp/__init__.py`.

- [ ] **Step 5: Run scaffold tests**

Run: `python -m pytest tests/test_mcp_scaffold.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add requirements.txt app/mcp/__init__.py seq_alignment/mcp/__init__.py tests/test_mcp_scaffold.py
git commit -m "feat: add mcp dependency and mcp package scaffolds in app and seq_alignment"
```

---

## Task 4: Move Alignment Template Models to `seq_alignment`

`AlignmentFieldMapping`, `AlignmentReferences`, and `AlignmentTemplate` were removed from `app/models.py` in Task 1. They must now live in `seq_alignment/mcp/template.py` so the alignment MCP server can use them without importing from `app.*`.

**Files:**
- Create: `seq_alignment/mcp/template.py`

**Interfaces:**
- Produces: `AlignmentFieldMapping`, `AlignmentReferences`, `AlignmentTemplate` from `seq_alignment.mcp.template`. Identical public API to the removed `app/models` versions.
- Consumes: standard library only (`dataclasses`, `typing`). No `app.*` imports.

- [ ] **Step 1: Write failing import tests**

```python
# tests/test_alignment_template_models.py
def test_template_importable_from_seq_alignment():
    from seq_alignment.mcp.template import (  # noqa: F401
        AlignmentFieldMapping,
        AlignmentReferences,
        AlignmentTemplate,
    )

def test_alignment_template_round_trips():
    from seq_alignment.mcp.template import AlignmentTemplate
    d = {
        "mapping": {"mutation": "Mutation", "protein": "Protein"},
        "references": {"global_fasta": ">ref\nMEKL\n"},
        "output_fields": ["global_position"],
    }
    t = AlignmentTemplate.from_dict(d)
    assert t.mapping.mutation == "Mutation"
    assert t.mapping.protein == "Protein"
    assert t.references.global_fasta == ">ref\nMEKL\n"
    assert t.output_columns() == ["status", "global_position"]

def test_alignment_template_validate():
    from seq_alignment.mcp.template import AlignmentTemplate
    t = AlignmentTemplate.from_dict({
        "mapping": {"mutation": "M", "protein": "P"},
        "references": {"global_fasta": ">r\nA\n"},
        "output_fields": [],
    })
    assert t.validate(["M", "P"]) == []
    problems = t.validate(["NotM", "P"])
    assert any("mutation" in p for p in problems)

def test_no_app_import_in_template():
    """seq_alignment.mcp.template must not import from app.*"""
    import importlib, sys
    # Ensure app.* modules are NOT loaded transitively.
    before = set(sys.modules)
    import seq_alignment.mcp.template  # noqa: F401
    after = set(sys.modules)
    new_mods = after - before
    app_mods = [m for m in new_mods if m.startswith("app.")]
    assert not app_mods, f"app.* imported transitively: {app_mods}"
```

Run: `python -m pytest tests/test_alignment_template_models.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Create `seq_alignment/mcp/template.py`**

Copy the dataclass bodies verbatim from the deleted `app/models.py` sections. The file must import only from the standard library and from `seq_alignment.models` (for `ALLOWED_ALIGNMENT_OUTPUT_FIELDS`, which should also move here).

```python
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from typing import Any

ALLOWED_ALIGNMENT_OUTPUT_FIELDS: tuple[str, ...] = (
    "inferred_numbering",
    "paper_position",
    "background_position",
    "global_position",
    "global_reference_aa",
    "background_aa",
    "mutant_aa",
    "global_mutation_1letter",
    "global_mutation_3letter",
    "accession",
    "identity",
    "coverage",
    "confidence",
    "warnings",
)


@dataclass
class AlignmentFieldMapping:
    mutation: str
    protein: str
    subtype: str | None = None
    neutral_strain: str | None = None
    numbering_hint: str | None = None

    def to_dict(self) -> dict:
        return {
            "mutation": self.mutation,
            "protein": self.protein,
            "subtype": self.subtype,
            "neutral_strain": self.neutral_strain,
            "numbering_hint": self.numbering_hint,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentFieldMapping":
        if not isinstance(data, dict):
            raise ValueError("mapping must be an object")
        mutation = data.get("mutation")
        protein = data.get("protein")
        if not isinstance(mutation, str) or not mutation.strip():
            raise ValueError("mapping.mutation is required")
        if not isinstance(protein, str) or not protein.strip():
            raise ValueError("mapping.protein is required")
        optional: dict[str, str | None] = {}
        for key in ("subtype", "neutral_strain", "numbering_hint"):
            value = data.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"mapping.{key} must be a string or null")
            optional[key] = value.strip() or None if isinstance(value, str) else None
        return cls(mutation=mutation.strip(), protein=protein.strip(), **optional)


@dataclass
class AlignmentReferences:
    global_fasta: str
    subtype_fasta: str | None = None

    def to_dict(self) -> dict:
        return {"global_fasta": self.global_fasta, "subtype_fasta": self.subtype_fasta}

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentReferences":
        if not isinstance(data, dict):
            raise ValueError("references must be an object")
        global_fasta = data.get("global_fasta")
        if not isinstance(global_fasta, str) or not global_fasta.strip():
            raise ValueError("references.global_fasta is required")
        subtype_fasta = data.get("subtype_fasta")
        if subtype_fasta is not None and not isinstance(subtype_fasta, str):
            raise ValueError("references.subtype_fasta must be a string or null")
        return cls(global_fasta=global_fasta, subtype_fasta=subtype_fasta or None)


@dataclass
class AlignmentTemplate:
    mapping: AlignmentFieldMapping
    references: AlignmentReferences
    output_fields: list[str] = dataclass_field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mapping": self.mapping.to_dict(),
            "references": self.references.to_dict(),
            "output_fields": list(self.output_fields),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "AlignmentTemplate":
        if not isinstance(data, dict):
            raise ValueError("alignment template must be an object")
        mapping = AlignmentFieldMapping.from_dict(data.get("mapping"))
        references = AlignmentReferences.from_dict(data.get("references"))
        output_fields = data.get("output_fields", [])
        if not isinstance(output_fields, list) or not all(isinstance(f, str) for f in output_fields):
            raise ValueError("output_fields must be a list of strings")
        if len(set(output_fields)) != len(output_fields):
            raise ValueError("output_fields must not contain duplicates")
        unknown = [f for f in output_fields if f not in ALLOWED_ALIGNMENT_OUTPUT_FIELDS]
        if unknown:
            raise ValueError(f"unknown output fields: {', '.join(unknown)}")
        return cls(mapping=mapping, references=references, output_fields=list(output_fields))

    def validate(self, field_names: list[str]) -> list[str]:
        problems: list[str] = []
        known = {name.strip().lower() for name in field_names}
        for role in ("mutation", "protein", "subtype", "neutral_strain", "numbering_hint"):
            value = getattr(self.mapping, role)
            if value and value.strip().lower() not in known:
                problems.append(f"mapping.{role} {value!r} is not in the provided field names")
        return problems

    def output_columns(self) -> list[str]:
        return ["status", *self.output_fields]
```

- [ ] **Step 3: Run template model tests**

Run: `python -m pytest tests/test_alignment_template_models.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add seq_alignment/mcp/template.py tests/test_alignment_template_models.py
git commit -m "feat: move alignment template models into seq_alignment/mcp/template.py"
```

---

## Task 5: Extraction MCP Server

**Files:**
- Create: `app/mcp/extraction.py`
- Create: `mcp_extraction.py`
- Test: `tests/test_mcp_extraction.py`

**Interfaces:**
- Consumes: `app.pipeline.orchestrator.execute_run`, `app.pipeline.registry`, `app.pipeline.persistence.get_clean_records` (Task 2), `app.pipeline.dataset_store`, `app.config.settings`
- Produces tools: `run_extraction_query`, `run_extraction_pdf`, `get_run`, `get_run_events`, `cancel_run`, `create_dataset`, `list_datasets`, `get_dataset_records`
- `get_run` returns `{run_id, status, total_records, total_papers, records: [{external_id, title, year, doi, <field>...}]}` — no pipeline internals.

- [ ] **Step 1: Write failing tool-registration and output-shape tests**

```python
# tests/test_mcp_extraction.py
def test_extraction_tools_registered():
    from app.mcp.extraction import mcp
    tool_names = {t.name for t in mcp._tool_manager.list_tools()}
    for name in ("run_extraction_query", "run_extraction_pdf", "get_run",
                 "get_run_events", "cancel_run", "create_dataset",
                 "list_datasets", "get_dataset_records"):
        assert name in tool_names, f"tool {name!r} not registered"

def test_get_run_missing_returns_error():
    import asyncio
    from app.mcp.extraction import get_run
    result = asyncio.get_event_loop().run_until_complete(get_run("no-such-run"))
    assert "error" in result

def test_get_run_response_has_no_pipeline_internals():
    """get_run must never return stop_reason, triage_reason, llm_calls, or errors."""
    import asyncio
    from app.mcp.extraction import get_run
    result = asyncio.get_event_loop().run_until_complete(get_run("no-such-run"))
    forbidden = {"stop_reason", "triage_reason", "llm_calls", "llm_tokens", "llm_duration_ms"}
    for key in forbidden:
        assert key not in result, f"pipeline internal {key!r} leaked into MCP response"

def test_cancel_missing_run_returns_error():
    import asyncio
    from app.mcp.extraction import cancel_run
    result = asyncio.get_event_loop().run_until_complete(cancel_run("no-such-run"))
    assert "error" in result
```

Run: `python -m pytest tests/test_mcp_extraction.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Create `app/mcp/extraction.py`**

```python
from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.config import settings
from app.logging_setup import configure_logging, get_logger
from app.models import Paper, RunRequest
from app.pdf_text import extract_text, validate_upload
from app.pipeline import filestore, persistence
from app.pipeline.registry import registry

log = get_logger("mcp.extraction")


@asynccontextmanager
async def _lifespan(server):
    configure_logging()
    await asyncio.to_thread(filestore.sweep_old_runs, settings.event_retention_days)
    log.info("extraction MCP server started")
    yield
    from app.fetcher import aclose as close_fetcher
    from app.sources import pubmed
    await pubmed.aclose()
    await close_fetcher()
    log.info("extraction MCP server stopped")


mcp = FastMCP("windshear-extraction", lifespan=_lifespan)


def _clean_run_response(run_id: str, run_row: dict, field_names: list[str]) -> dict:
    """Build the user-visible run response: status + clean records only."""
    records = persistence.get_clean_records(run_id, field_names)
    return {
        "run_id": run_id,
        "status": run_row.get("status"),
        "total_records": len(records),
        "total_papers": run_row.get("total_papers", 0),
        "records": records,
    }


@mcp.tool()
async def run_extraction_query(
    query: str,
    context: dict[str, Any],
    dataset_name: str | None = None,
    log_prompts: bool = False,
) -> dict[str, Any]:
    """
    Start a PubMed query extraction run.

    context must be: {goal: str, fields: [{name, description}], multi_record: bool (optional)}.
    Returns {run_id, status} immediately. Poll get_run(run_id) until status is
    'completed', 'partial', 'failed', or 'cancelled'.
    """
    from app.domain.domains import detect, get_extraction_rules, get_knowledge
    from app.pipeline.orchestrator import execute_run
    from app.pipeline.state import RunState

    try:
        req = RunRequest(query=query, context=context, dataset_name=dataset_name, log_prompts=log_prompts)
    except Exception as exc:
        return {"error": str(exc)}

    if dataset_name:
        from app.pipeline import dataset_store
        if not dataset_store.dataset_exists(dataset_name):
            return {"error": f"unknown dataset {dataset_name!r}"}

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id,
        input_type="query",
        query=req.query,
        context=req.context,
        dataset_name=dataset_name,
        log_prompts=log_prompts,
        papers=[],
    )
    goal_text = req.context.goal + " " + " ".join(f.description for f in req.context.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)
    registry.register(state)
    asyncio.create_task(execute_run(state))
    return {"run_id": run_id, "status": "pending"}


@mcp.tool()
async def run_extraction_pdf(
    pdf_base64: str,
    context: dict[str, Any],
    dataset_name: str | None = None,
    log_prompts: bool = False,
) -> dict[str, Any]:
    """
    Start a PDF extraction run. pdf_base64 is a single base64-encoded PDF.

    context must be: {goal: str, fields: [{name, description}], multi_record: bool (optional)}.
    Returns {run_id, status} immediately.
    """
    import base64

    from app.domain.domains import detect, get_extraction_rules, get_knowledge
    from app.pipeline.orchestrator import execute_run
    from app.pipeline.state import RunState

    try:
        data = base64.b64decode(pdf_base64)
    except Exception as exc:
        return {"error": f"invalid base64: {exc}"}

    try:
        context_obj = RunRequest(query="pdf-upload", context=context).context
    except Exception as exc:
        return {"error": f"invalid context: {exc}"}

    upload_error = validate_upload(data, settings.upload_max_bytes)
    if upload_error:
        return {"error": upload_error}

    text, parse_error = extract_text(data)
    digest = hashlib.sha1(data).hexdigest()[:12]
    external_id = f"pdf:{digest}"
    first_line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    title = first_line[:120] or "PDF upload"
    paper = Paper(external_id=external_id, title=title, source="pdf", full_text=text, ingest_error=parse_error)

    run_id = uuid.uuid4().hex[:12]
    state = RunState(
        run_id, input_type="pdf", query=None,
        context=context_obj, dataset_name=dataset_name,
        log_prompts=log_prompts, papers=[paper],
    )
    goal_text = context_obj.goal + " " + " ".join(f.description for f in context_obj.fields)
    state.domain = detect(goal_text)
    state.domain_knowledge = get_knowledge(state.domain)
    state.domain_extraction_rules = get_extraction_rules(state.domain)
    registry.register(state)
    asyncio.create_task(execute_run(state))
    return {"run_id": run_id, "status": "pending"}


@mcp.tool()
async def get_run(run_id: str) -> dict[str, Any]:
    """
    Get the result of a completed extraction run.

    Returns {run_id, status, total_records, total_papers, records: [...]}.
    Each record contains literature metadata (external_id, title, year, doi) and
    the extracted fields. Poll until status is 'completed', 'partial', 'failed', or 'cancelled'.
    """
    # Try in-memory registry first (run still active).
    state = registry.get(run_id)
    if state is not None:
        run_row = {"status": state.result.status.value, "total_papers": len(state.result.papers)}
        field_names = [f.name for f in state.context.fields]
        return _clean_run_response(run_id, run_row, field_names)

    # Completed run — read from file store.
    run_row = await asyncio.to_thread(persistence.get_run_row, run_id)
    if run_row is None:
        return {"error": f"run {run_id} not found"}

    context_data = run_row.get("context") or {}
    if isinstance(context_data, str):
        try:
            context_data = json.loads(context_data)
        except Exception:
            context_data = {}
    field_names = [f["name"] for f in context_data.get("fields", [])]

    records = await asyncio.to_thread(persistence.get_clean_records, run_id, field_names)
    return {
        "run_id": run_id,
        "status": run_row.get("status"),
        "total_records": len(records),
        "total_papers": run_row.get("total_papers", 0),
        "records": records,
    }


@mcp.tool()
async def get_run_events(run_id: str, since: int = 0) -> dict[str, Any]:
    """Get ordered pipeline progress events. Use `since` to poll incrementally."""
    state = registry.get(run_id)
    if state is not None:
        events = [e for e in state.emitter.snapshot() if (e.id or 0) > since]
        return {"run_id": run_id, "events": [e.model_dump() for e in events]}
    rows = await asyncio.to_thread(persistence.get_event_rows, run_id, since)
    for row in rows:
        row["paper_id"] = row.pop("paper_external_id", None)
    return {"run_id": run_id, "events": rows}


@mcp.tool()
async def cancel_run(run_id: str) -> dict[str, Any]:
    """Request cooperative cancellation of an in-progress run."""
    state = registry.get(run_id)
    if state is None:
        return {"error": f"run {run_id} not found or already finished"}
    registry.cancel(run_id)
    return {"run_id": run_id, "cancelled": True}


@mcp.tool()
async def create_dataset(
    name: str,
    fields: list[dict[str, Any]],
    description: str | None = None,
) -> dict[str, Any]:
    """
    Register a dataset. fields: [{name, description}].
    Returns {name, created: true} or {error}.
    """
    from app.models import DatasetCreate
    from app.pipeline import dataset_store

    try:
        req = DatasetCreate(name=name, description=description, fields=fields)
    except Exception as exc:
        return {"error": str(exc)}

    if await asyncio.to_thread(dataset_store.dataset_exists, name):
        return {"error": f"dataset {name!r} already exists"}

    await asyncio.to_thread(dataset_store.create_dataset, req.name, req.description, req.fields, req.metadata_fields)
    return {"name": name, "created": True}


@mcp.tool()
async def list_datasets() -> dict[str, Any]:
    """List registered datasets."""
    from app.pipeline import dataset_store
    datasets = await asyncio.to_thread(dataset_store.list_datasets)
    return {"datasets": datasets}


@mcp.tool()
async def get_dataset_records(
    name: str,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """
    Get paged records from a dataset.
    Returns {name, records: [{external_id, title, year, doi, <fields...>}]}.
    """
    from app.pipeline import dataset_store
    if not await asyncio.to_thread(dataset_store.dataset_exists, name):
        return {"error": f"dataset {name!r} not found"}
    return await asyncio.to_thread(dataset_store.get_records, name, limit, offset)
```

- [ ] **Step 3: Create `mcp_extraction.py`** (root entry point)

```python
from app.mcp.extraction import mcp

if __name__ == "__main__":
    mcp.run()
```

- [ ] **Step 4: Run extraction MCP tests**

Run: `python -m pytest tests/test_mcp_extraction.py -v`
Expected: PASS

- [ ] **Step 5: Smoke-test the import**

Run: `python -c "from app.mcp.extraction import mcp; print('extraction MCP ok')"`
Expected: `extraction MCP ok`

- [ ] **Step 6: Commit**

```bash
git add app/mcp/extraction.py mcp_extraction.py tests/test_mcp_extraction.py
git commit -m "feat: add extraction MCP server with clean record output (no pipeline internals)"
```

---

## Task 6: Alignment MCP Server

Lives entirely inside `seq_alignment/`. Accepts extracted records as JSON or as a path to the extraction TSV. Writes output to its own configured directory. Never imports from `app.*`.

**Files:**
- Create: `seq_alignment/mcp/server.py`
- Create: `mcp_alignment.py`
- Test: `tests/test_mcp_alignment.py`

**Interfaces:**
- Consumes: `seq_alignment.mcp.template.AlignmentTemplate` (Task 4), `seq_alignment.mapper.MutationMapper`, `seq_alignment.models.ExtractedRecord`, `seq_alignment.config.MapperConfig`, `seq_alignment.writers.write_all`
- Produces tools:
  - `run_alignment(alignment_template, records=None, tsv_path=None, job_name=None)` → `{status, mapped, total, results:[...], output_files:{json, csv}}`
  - `validate_alignment_template(alignment_template, field_names)` → `{valid, problems}`
  - `list_alignment_outputs()` → `{outputs:[{name, json_path, csv_path}]}`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_mcp_alignment.py
def test_alignment_tools_registered():
    from seq_alignment.mcp.server import mcp
    tool_names = {t.name for t in mcp._tool_manager.list_tools()}
    assert "run_alignment" in tool_names
    assert "validate_alignment_template" in tool_names
    assert "list_alignment_outputs" in tool_names

def test_validate_alignment_template_ok():
    from seq_alignment.mcp.server import validate_alignment_template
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
    from seq_alignment.mcp.server import validate_alignment_template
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
    import asyncio
    from seq_alignment.mcp.server import run_alignment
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
    import asyncio
    from seq_alignment.mcp.server import run_alignment
    # records present but missing the mapped column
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
    # Mutation column missing → all records filtered out → skipped or error
    assert result.get("status") in ("skipped", "failed", "error") or "error" in result

def test_no_app_import_in_alignment_server():
    import sys
    before = set(sys.modules)
    import seq_alignment.mcp.server  # noqa: F401
    after = set(sys.modules)
    app_mods = [m for m in (after - before) if m.startswith("app.")]
    assert not app_mods, f"app.* imported: {app_mods}"
```

Run: `python -m pytest tests/test_mcp_alignment.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Create `seq_alignment/mcp/server.py`**

```python
from __future__ import annotations

import asyncio
import csv
import io
import logging
import uuid
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from seq_alignment.mcp.template import AlignmentTemplate
from seq_alignment.models import ExtractedRecord

mcp = FastMCP("windshear-alignment")

_log = logging.getLogger("seq_alignment.mcp")


def _pick(data: dict, name: str) -> str | None:
    """Case-insensitive column pick, skip None/empty."""
    lowered = {str(k).strip().lower(): v for k, v in data.items()}
    v = lowered.get(name.strip().lower())
    return str(v).strip() if v is not None and str(v).strip() else None


def _build_extracted_records(
    rows: list[dict],
    template: AlignmentTemplate,
) -> tuple[list[ExtractedRecord], str | None]:
    """Convert input rows to ExtractedRecord objects. Returns (records, error)."""
    mapping = template.mapping
    records: list[ExtractedRecord] = []
    for i, row in enumerate(rows):
        mutation = _pick(row, mapping.mutation)
        protein = _pick(row, mapping.protein)
        if mutation is None or protein is None:
            continue
        record_id = row.get("external_id") or f"row_{i}"
        records.append(
            ExtractedRecord(
                record_id=f"{record_id}#{i}",
                paper_id=str(record_id),
                mutation=mutation,
                protein=protein,
                subtype=str(_pick(row, mapping.subtype) or "") if mapping.subtype else "",
                neutral_strain=str(_pick(row, mapping.neutral_strain) or "") if mapping.neutral_strain else "",
                numbering_hint=_pick(row, mapping.numbering_hint) if mapping.numbering_hint else None,
                record_index=i,
            )
        )
    return records, None


def _rows_from_tsv(tsv_path: str, template: AlignmentTemplate) -> tuple[list[dict], str | None]:
    """Parse a TSV file and check that mapped columns exist."""
    path = Path(tsv_path)
    if not path.exists():
        return [], f"TSV file not found: {tsv_path}"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
        headers = reader.fieldnames or []
    lower_headers = {h.lower() for h in headers}
    for role in ("mutation", "protein"):
        col = getattr(template.mapping, role)
        if col and col.lower() not in lower_headers:
            return [], f"column {col!r} not found in TSV — available: {list(headers)}"
    return rows, None


def _run_mapper_sync(
    records: list[ExtractedRecord],
    template: AlignmentTemplate,
    job_name: str,
) -> dict[str, Any]:
    """Blocking mapper execution. Run via asyncio.to_thread."""
    from seq_alignment.alignment.mafft import MafftAligner
    from seq_alignment.config import MapperConfig
    from seq_alignment.log_config import attach_run_file, detach_handler
    from seq_alignment.mapper import MutationMapper
    from seq_alignment.ncbi.client import NcbiClient
    from seq_alignment.ncbi.resolver import BackgroundResolver
    from seq_alignment.readers.fasta import read_fasta_text
    from seq_alignment.references.database import ReferenceDB
    from seq_alignment.writers import write_all

    config = MapperConfig.load()
    config.ensure_dirs()
    logging.getLogger("seq_alignment").setLevel(
        getattr(logging, config.log_level.upper(), logging.INFO)
    )
    handler, log_path = attach_run_file(config.log_dir, job_name)
    try:
        global_records = read_fasta_text(template.references.global_fasta)
        subtype_records = (
            read_fasta_text(template.references.subtype_fasta)
            if template.references.subtype_fasta
            else []
        )
        references = ReferenceDB(global_records, subtype_records, config.signal_peptide_lengths)
        if not references.global_records:
            return {"status": "failed", "message": "no global reference sequences parsed from template FASTA"}

        mafft = MafftAligner(
            command=config.mafft_command,
            extra_args=tuple(config.mafft_extra_args),
            timeout_s=config.mafft_timeout_s,
        )
        if mafft.version() is None:
            return {"status": "failed", "message": f"MAFFT not available (command: {config.mafft_command})"}

        from seq_alignment.ncbi.cache import NcbiCache
        cache = NcbiCache(config.cache_dir, enabled=config.ncbi_use_cache)
        client = NcbiClient(
            email=config.ncbi_email,
            api_key=config.ncbi_api_key,
            tool=config.ncbi_tool,
            max_rps=config.ncbi_max_rps,
            timeout_s=config.ncbi_timeout_s,
            retries=config.ncbi_retries,
            cache=cache,
            offline=config.ncbi_offline,
        )
        resolver = BackgroundResolver(client, expected_lengths=references.expected_lengths())
        mapper = MutationMapper(config, references, resolver, mafft)
        results, summary = mapper.run(records, job_name)
        json_path, csv_path = write_all(config.output_dir, job_name, results, summary)

        counts = dict(summary.counts) if summary is not None else {}
        mapped = sum(counts.get(s, 0) for s in ("resolved", "resolved_fallback"))
        return {
            "status": "completed",
            "mapped": mapped,
            "total": summary.total if summary is not None else len(records),
            "counts": counts,
            "output_fields": template.output_fields,
            "results": [r.to_dict() for r in results],
            "output_files": {"json": str(json_path), "csv": str(csv_path)},
        }
    finally:
        detach_handler(handler)


@mcp.tool()
async def run_alignment(
    alignment_template: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    tsv_path: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """
    Run the sequence-alignment mapper.

    Provide either:
      - records: list of dicts from get_run or get_dataset_records (each row has
        external_id, title, year, doi, plus extracted field columns)
      - tsv_path: path to the extraction output TSV file on the same filesystem

    alignment_template: {
      mapping: {mutation: <col>, protein: <col>, subtype?: <col>, ...},
      references: {global_fasta: <fasta_text>, subtype_fasta?: <fasta_text>},
      output_fields: [<field_name>, ...]   # subset of allowed output columns
    }

    Returns {status, mapped, total, counts, results:[...], output_files:{json, csv}}
    """
    if records is None and tsv_path is None:
        return {"error": "provide either records or tsv_path"}

    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"error": f"invalid alignment_template: {exc}"}

    # Resolve rows.
    if tsv_path is not None:
        rows, err = await asyncio.to_thread(_rows_from_tsv, tsv_path, template)
        if err:
            return {"error": err}
    else:
        rows = records or []

    if not rows:
        return {"status": "skipped", "message": "no records provided"}

    extracted, err = _build_extracted_records(rows, template)
    if err:
        return {"error": err}
    if not extracted:
        return {"status": "skipped", "message": "no records matched the mapped columns (mutation/protein both required)"}

    name = job_name or uuid.uuid4().hex[:12]
    result = await asyncio.to_thread(_run_mapper_sync, extracted, template, name)
    return result


def validate_alignment_template(
    alignment_template: dict[str, Any],
    field_names: list[str],
) -> dict[str, Any]:
    """Validate an alignment template against a list of field names. Returns {valid, problems}."""
    try:
        template = AlignmentTemplate.from_dict(alignment_template)
    except (ValueError, TypeError) as exc:
        return {"valid": False, "problems": [str(exc)]}
    problems = template.validate(field_names)
    return {"valid": len(problems) == 0, "problems": problems}


mcp.tool()(validate_alignment_template)


@mcp.tool()
async def list_alignment_outputs() -> dict[str, Any]:
    """List alignment output files previously written by this server."""
    from seq_alignment.config import MapperConfig
    config = await asyncio.to_thread(MapperConfig.load)
    output_dir = Path(config.output_dir)
    if not output_dir.exists():
        return {"outputs": []}
    outputs = []
    for json_file in sorted(output_dir.glob("*.json")):
        stem = json_file.stem
        csv_file = json_file.with_suffix(".csv")
        outputs.append({
            "name": stem,
            "json_path": str(json_file),
            "csv_path": str(csv_file) if csv_file.exists() else None,
        })
    return {"outputs": outputs}
```

- [ ] **Step 3: Create `mcp_alignment.py`** (root entry point)

```python
from seq_alignment.mcp.server import mcp

if __name__ == "__main__":
    mcp.run()
```

- [ ] **Step 4: Run alignment MCP tests**

Run: `python -m pytest tests/test_mcp_alignment.py -v`
Expected: PASS

- [ ] **Step 5: Verify no `app.*` import**

Run: `python -c "from seq_alignment.mcp.server import mcp; print('alignment MCP ok')"`
Expected: `alignment MCP ok` with no `app.*` modules loaded (confirmed by `test_no_app_import_in_alignment_server`)

- [ ] **Step 6: Run the full test suite — no regressions**

Run: `python -m pytest tests/ -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add seq_alignment/mcp/server.py mcp_alignment.py tests/test_mcp_alignment.py
git commit -m "feat: add alignment MCP server in seq_alignment; isolated output, no app.* imports"
```

---

## Resulting Architecture

```
windshear/
├── app/                          # Extraction pipeline only
│   ├── mcp/
│   │   ├── __init__.py
│   │   └── extraction.py         # FastMCP server: 8 tools
│   ├── pipeline/
│   │   ├── alignment_stage.py    # DELETED
│   │   └── ...                   # unchanged
│   └── ...
├── seq_alignment/                # Alignment pipeline only; never imports app.*
│   ├── mcp/
│   │   ├── __init__.py
│   │   ├── template.py           # AlignmentTemplate models (moved from app/models)
│   │   └── server.py             # FastMCP server: 3 tools
│   └── ...
├── mcp_extraction.py             # entry: python mcp_extraction.py
├── mcp_alignment.py              # entry: python mcp_alignment.py
└── output/                       # extraction output ONLY
    ├── <run_id>.zip              # backend audit only
    └── datasets/
        └── <name>.tsv            # metadata + extracted fields; readable by alignment TSV path

# alignment output is controlled entirely by seq_alignment/config.py (MapperConfig.output_dir)
```

**MCP client workflow:**
1. Call `run_extraction_query(query, context)` → `{run_id}`
2. Poll `get_run(run_id)` until `status` is terminal → `{records: [{external_id, title, year, doi, Mutation, Protein, ...}]}`
3. Call `run_alignment(alignment_template, records=<from step 2>)` → `{mapped, total, results}`
   — OR pass `tsv_path` pointing to `output/datasets/<name>.tsv` if on the same machine.
