"""Optional post-extraction sequence-alignment stage.

Runs the ``seq_alignment`` mapper once extraction completes, merges the
alignment outputs into the run JSON records and the dataset rows, and writes
the mapper artifacts (JSON/CSV/log) under ``cache/alignment/{run_id}/``.

The stage is fail-soft: it never raises into the orchestrator. Any problem is
reported through the returned :class:`AlignmentRunSummary` and run events.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.logging_setup import get_logger
from app.models import (
    AlignmentRunSummary,
    AlignmentTemplate,
    PaperStatus,
)
from app.pipeline.state import RunState
from seq_alignment.alignment.mafft import MafftAligner
from seq_alignment.config import MapperConfig
from seq_alignment.log_config import attach_alignment_log, attach_run_file, detach_handler
from seq_alignment.mapper import MutationMapper
from seq_alignment.models import ExtractedRecord
from seq_alignment.ncbi.client import NcbiClient
from seq_alignment.ncbi.resolver import BackgroundResolver
from seq_alignment.readers.fasta import read_fasta_text
from seq_alignment.references.database import ReferenceDB
from seq_alignment.writers import write_all

log = get_logger("pipeline.alignment")

STAGE = "alignment"


def _record_id(external_id: str, record_index: int) -> str:
    return f"{external_id}#{record_index}"


def _pick(data: dict, *names: str):
    """Case-insensitive field pick that skips None and empty strings."""
    lowered = {str(key).strip().lower(): value for key, value in data.items()}
    for name in names:
        value = lowered.get(name.strip().lower())
        if value is not None and str(value).strip() != "":
            return value
    return None


def _build_extracted_records(state: RunState, template: AlignmentTemplate) -> list[ExtractedRecord]:
    """Build mapper inputs from accepted, non-quarantined papers."""
    mapping = template.mapping
    records: list[ExtractedRecord] = []
    for paper in state.result.papers:
        if paper.status != PaperStatus.ACCEPTED or paper.records is None:
            continue
        for index, data in enumerate(paper.records):
            if data.get("_quarantine_reason"):
                continue
            mutation = _pick(data, mapping.mutation)
            protein = _pick(data, mapping.protein)
            if mutation is None or protein is None:
                continue
            records.append(
                ExtractedRecord(
                    record_id=_record_id(paper.external_id, index),
                    paper_id=paper.external_id,
                    mutation=str(mutation),
                    protein=str(protein),
                    subtype=str(_pick(data, mapping.subtype) or "") if mapping.subtype else "",
                    neutral_strain=(
                        str(_pick(data, mapping.neutral_strain) or "") if mapping.neutral_strain else ""
                    ),
                    numbering_hint=(
                        str(_pick(data, mapping.numbering_hint) or "") if mapping.numbering_hint else None
                    ),
                    record_index=index,
                )
            )
    return records


def _resolve_template(state: RunState) -> tuple[AlignmentTemplate | None, str | None]:
    """Per-run template wins; otherwise inherit the dataset default."""
    if state.alignment_template is not None:
        return state.alignment_template, None
    if not state.dataset_name:
        return None, None
    from app.pipeline.dataset_store import get_alignment_template

    try:
        saved = get_alignment_template(state.dataset_name)
    except Exception as exc:  # noqa: BLE001 - fail-soft stage
        return None, f"failed to load saved alignment template: {exc}"
    if saved is None:
        return None, None
    try:
        return AlignmentTemplate.from_dict(saved), None
    except ValueError as exc:
        return None, f"saved alignment template for dataset {state.dataset_name!r} is invalid: {exc}"


def _write_reference_files(state: RunState, template: AlignmentTemplate) -> tuple[Path | None, Path | None]:
    """Persist the template FASTA text for traceability; returns (global, subtype)."""
    run_dir = Path("cache") / "alignment" / state.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    global_path = run_dir / "references_global.fasta"
    global_path.write_text(template.references.global_fasta, encoding="utf-8")
    subtype_path: Path | None = None
    if template.references.subtype_fasta and template.references.subtype_fasta.strip():
        subtype_path = run_dir / "references_subtype.fasta"
        subtype_path.write_text(template.references.subtype_fasta, encoding="utf-8")
    return global_path, subtype_path


def _run_mapper(
    state: RunState,
    template: AlignmentTemplate,
    records: list[ExtractedRecord],
    global_path: Path,
    subtype_path: Path | None,
) -> tuple[list, object, Path, Path, str | None, Path]:
    """Blocking mapper run; executed via ``asyncio.to_thread``."""
    config = MapperConfig.load()
    config.ensure_dirs()
    # The windshear app never calls seq_alignment's configure(), so the
    # "seq_alignment" logger stays at WARNING and every mapper log.info() is
    # dropped before it reaches the per-run file - the JSONL ends up empty.
    logging.getLogger("seq_alignment").setLevel(
        getattr(logging, config.log_level.upper(), logging.INFO)
    )
    handler, log_path = attach_run_file(config.log_dir, state.run_id)
    alignment_handler, alignment_log_path = attach_alignment_log(config.log_dir)
    try:
        global_records = read_fasta_text(global_path.read_text(encoding="utf-8"))
        subtype_records = (
            read_fasta_text(subtype_path.read_text(encoding="utf-8")) if subtype_path else []
        )
        references = ReferenceDB(global_records, subtype_records, config.signal_peptide_lengths)
        if not references.global_records:
            raise RuntimeError("no global reference sequences parsed from the template FASTA")

        mafft = MafftAligner(
            command=config.mafft_command,
            extra_args=tuple(config.mafft_extra_args),
            timeout_s=config.mafft_timeout_s,
        )
        mafft_version = mafft.version()
        if mafft_version is None:
            raise RuntimeError(f"MAFFT is not available (command: {config.mafft_command})")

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
        mapper = MutationMapper(config, references, resolver, mafft, progress=_progress(state))
        results, summary = mapper.run(records, state.dataset_name or state.run_id)
        json_path, csv_path = write_all(
            config.output_dir, state.dataset_name or state.run_id, results, summary
        )
        return results, summary, json_path, csv_path, mafft_version, log_path
    finally:
        detach_handler(handler)
        # The shared alignment.log handler is reused across runs (idempotent),
        # so it is only closed when this run created it.
        if alignment_handler not in logging.getLogger("seq_alignment").handlers:
            detach_handler(alignment_handler)


def _progress(state):
    def callback(event: dict) -> None:
        try:
            state.emitter.emit_sync(
                STAGE,
                str(event.get("event") or "progress"),
                str(event.get("message") or ""),
                paper_id=event.get("paper_id"),
                context={k: v for k, v in event.items() if k not in ("event", "message")},
            )
        except Exception:  # noqa: BLE001 - progress must never break the stage
            pass

    return callback


def _merge_into_records(state, template: AlignmentTemplate, by_key: dict) -> None:
    """Append ``alignment_{field}`` values into each run-JSON record."""
    columns = template.output_columns()
    for paper in state.result.papers:
        if paper.records is None:
            continue
        for index, data in enumerate(paper.records):
            result = by_key.get(_record_id(paper.external_id, index))
            for column in columns:
                key = f"alignment_{column}"
                if result is not None:
                    value = result.get(column)
                    data[key] = "" if value is None else value
                else:
                    data[key] = ""


def _update_dataset(state, template: AlignmentTemplate, by_key: dict) -> None:
    """Write alignment values onto the dataset rows written by this run."""
    if not state.dataset_name or not state.dataset_rowids:
        return
    from app.pipeline import dataset_store

    columns = template.output_columns()
    rows = []
    for rowid, (external_id, index) in zip(state.dataset_rowids, state.dataset_row_keys):
        result = by_key.get(_record_id(external_id, index), {})
        rows.append({column: result.get(column, "") for column in columns})
    dataset_store.ensure_alignment_columns(state.dataset_name, columns)
    dataset_store.update_alignment_results(state.dataset_name, state.dataset_rowids, columns, rows)


def run_alignment_stage(state) -> AlignmentRunSummary:
    """Run the alignment stage; never raises. Called via ``asyncio.to_thread``."""
    template, resolve_error = _resolve_template(state)
    if template is None:
        if resolve_error:
            log.warning("alignment skipped run=%s: %s", state.run_id, resolve_error)
            return AlignmentRunSummary(enabled=False, status="skipped", message=resolve_error)
        return AlignmentRunSummary(enabled=False, status="skipped", message="alignment not enabled")

    field_names = [field.name for field in state.context.fields]
    problems = template.validate(field_names)
    if problems:
        message = "; ".join(problems)
        log.warning("alignment failed run=%s: %s", state.run_id, message)
        state.emitter.emit_sync(STAGE, "alignment_failed", message, severity="error")
        return AlignmentRunSummary(enabled=True, status="failed", message=message)

    records = _build_extracted_records(state, template)
    if not records:
        message = "no accepted records available for alignment"
        log.warning("alignment skipped run=%s: %s", state.run_id, message)
        state.emitter.emit_sync(STAGE, "alignment_skipped", message, severity="warning")
        return AlignmentRunSummary(enabled=True, status="skipped", message=message)

    state.emitter.emit_sync(
        STAGE,
        "alignment_started",
        f"aligning {len(records)} records",
        context={"output_fields": template.output_fields},
    )
    try:
        global_path, subtype_path = _write_reference_files(state, template)
        results, summary, json_path, csv_path, mafft_version, log_path = _run_mapper(
            state, template, records, global_path, subtype_path
        )
    except Exception as exc:  # noqa: BLE001 - fail-soft stage
        message = f"alignment stage failed: {exc}"
        log.exception("alignment failed run=%s", state.run_id)
        state.emitter.emit_sync(STAGE, "alignment_failed", message, severity="error")
        return AlignmentRunSummary(enabled=True, status="failed", message=message)

    by_key = {result.record_id: result.to_dict() for result in results}
    _merge_into_records(state, template, by_key)

    try:
        _update_dataset(state, template, by_key)
    except Exception as exc:  # noqa: BLE001 - dataset update is best-effort
        log.exception("alignment dataset update failed run=%s", state.run_id)
        state.emitter.emit_sync(
            STAGE,
            "alignment_dataset_update_failed",
            f"dataset update failed: {exc}",
            severity="warning",
        )

    counts = dict(summary.counts) if summary is not None else {}
    mapped = sum(counts.get(status, 0) for status in ("resolved", "resolved_fallback"))
    run_summary = AlignmentRunSummary(
        enabled=True,
        status="completed",
        mapped=mapped,
        total=summary.total if summary is not None else len(records),
        counts=counts,
        output_fields=template.output_fields,
        json_path=str(json_path),
        csv_path=str(csv_path),
        log_path=str(log_path),
        mafft_version=mafft_version,
        warnings=list(summary.warnings) if summary is not None else [],
    )
    state.emitter.emit_sync(
        STAGE,
        "alignment_completed",
        f"alignment finished: {run_summary.mapped}/{run_summary.total} mapped",
        context={
            "mapped": run_summary.mapped,
            "total": run_summary.total,
            "json_path": run_summary.json_path,
            "csv_path": run_summary.csv_path,
        },
    )
    return run_summary
