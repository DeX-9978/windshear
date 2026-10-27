"""Command-line interface for the sequence alignment mapper."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .alignment import MafftAligner
from .config import MapperConfig
from .readers.csv_dataset import read_csv
from .readers.json_dataset import read_results_json
from .readers.sqlite_dataset import DatasetError, list_datasets, read_dataset
from .log_config import attach_run_file, configure, detach_handler, get_logger
from .models import ExtractedRecord
from .ncbi import BackgroundResolver, NcbiCache, NcbiClient
from .mapper import MutationMapper
from .references import ReferenceDB
from .writers import write_all

log = get_logger("cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seq_alignment",
        description="Map extracted influenza mutations onto global reference coordinates.",
    )
    parser.add_argument("--config", help="path to a JSON config file")
    parser.add_argument("--env-file", help="path to a .env file (default: ./.env)")
    parser.add_argument("--log-level", help="override the configured log level")

    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="map a dataset")
    run.add_argument("--dataset", help="dataset name in extraction.db")
    run.add_argument("--input", help="path to a results JSON or CSV file instead of a dataset")
    run.add_argument("--input-format", choices=["json", "csv"], help="format of --input")
    run.add_argument("--limit", type=int, help="process at most N records")
    run.add_argument("--output-dir", help="override the output directory")
    run.add_argument("--offline", action="store_true", help="use only cached NCBI responses")
    run.add_argument("--min-identity", type=float, help="override the identity threshold")
    run.add_argument("--min-coverage", type=float, help="override the coverage threshold")
    run.add_argument(
        "--require-identity",
        action="store_true",
        help="reject alignments below --min-identity instead of mapping them with a warning",
    )
    run.add_argument("--quiet", action="store_true", help="suppress the per-record progress lines")

    sub.add_parser("list-datasets", help="list datasets in extraction.db")
    sub.add_parser("validate-config", help="check configuration and reference files")

    serve = sub.add_parser("serve", help="start the HTML runner")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--open", action="store_true", help="open a browser window")

    return parser


def _load_records(args: argparse.Namespace, config: MapperConfig) -> tuple[list[ExtractedRecord], str]:
    if args.input:
        path = Path(args.input)
        fmt = args.input_format or ("json" if path.suffix.lower() == ".json" else "csv")
        records = read_results_json(path) if fmt == "json" else read_csv(path)
        return records, path.stem

    if not args.dataset:
        raise SystemExit("either --dataset or --input is required")

    records = read_dataset(config.db_path, args.dataset, limit=args.limit)
    return records, args.dataset


def _cmd_run(args: argparse.Namespace, config: MapperConfig) -> int:
    if args.output_dir:
        config.output_dir = Path(args.output_dir)
    if args.offline:
        config.ncbi_offline = True
    if args.min_identity is not None:
        config.min_identity = args.min_identity
    if args.min_coverage is not None:
        config.min_coverage = args.min_coverage
    if args.require_identity:
        config.require_identity = True

    config.ensure_dirs()

    try:
        records, dataset = _load_records(args, config)
    except (DatasetError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not records:
        print("error: no records to process", file=sys.stderr)
        return 2

    references = ReferenceDB.load(
        config.global_reference_path,
        config.subtype_reference_path,
        config.signal_peptide_lengths,
    )
    if not references.global_records:
        print(f"error: no global references loaded from {config.global_reference_path}", file=sys.stderr)
        return 2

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
    aligner = MafftAligner(
        command=config.mafft_command,
        extra_args=tuple(config.mafft_extra_args),
        timeout_s=config.mafft_timeout_s,
    )

    def progress(event: dict[str, object]) -> None:
        if args.quiet:
            return
        kind = event.get("event")
        if kind == "group_started":
            print(
                f"[{event.get('index')}/{event.get('total')}] {event.get('paper_id')} {event.get('protein')}",
                file=sys.stderr,
            )

    mapper = MutationMapper(config, references, resolver, aligner, progress=progress)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    handler, log_path = attach_run_file(config.log_dir, run_id)
    try:
        results, summary = mapper.run(records, dataset)
    finally:
        detach_handler(handler)

    json_path, csv_path = write_all(config.output_dir, dataset, results, summary)
    print(
        json.dumps(
            {
                "summary": summary.to_dict(),
                "outputs": {"json": str(json_path), "csv": str(csv_path), "log": str(log_path)},
            },
            indent=2,
        )
    )
    return 0


def _cmd_list_datasets(args: argparse.Namespace, config: MapperConfig) -> int:
    try:
        datasets = list_datasets(config.db_path)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for entry in datasets:
        print(f"{entry['name']:<24} {entry['row_count']:>6} rows  {entry['description'] or ''}")
    return 0


def _cmd_validate(args: argparse.Namespace, config: MapperConfig) -> int:
    problems = config.validate()
    references = ReferenceDB.load(
        config.global_reference_path,
        config.subtype_reference_path,
        config.signal_peptide_lengths,
    )
    if not references.global_records:
        problems.append("global reference file contains no records")
    if not references.subtype_records:
        problems.append("subtype reference file contains no records")

    aligner = MafftAligner(command=config.mafft_command, timeout_s=config.mafft_timeout_s)
    version = aligner.version()
    if version is None:
        problems.append(f"could not determine the MAFFT version from {config.mafft_command!r}")

    print(json.dumps({"ok": not problems, "problems": problems, "mafft_version": version}, indent=2))
    return 0 if not problems else 1


def _cmd_serve(args: argparse.Namespace, config: MapperConfig) -> int:
    from .webapp.server import serve

    serve(config, host=args.host, port=args.port, open_browser=args.open)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = MapperConfig.load(args.config, args.env_file)
    if args.log_level:
        config.log_level = args.log_level
    configure(config.log_dir, config.log_level)

    handlers = {
        "run": _cmd_run,
        "list-datasets": _cmd_list_datasets,
        "validate-config": _cmd_validate,
        "serve": _cmd_serve,
    }
    return handlers[args.command](args, config)


if __name__ == "__main__":
    raise SystemExit(main())
