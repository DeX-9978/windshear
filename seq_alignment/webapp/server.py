"""Standard-library HTTP server for the HTML runner.

Endpoints:

* ``GET /``            - the runner page
* ``GET /app.js``      - page script
* ``GET /api/datasets``- datasets available in extraction.db
* ``GET /api/config``  - effective config (secrets redacted)
* ``POST /api/run``    - start a run, returns a run id
* ``GET /api/events``  - Server-Sent Events stream of logs and progress
* ``GET /api/result``  - the finished run's summary and rows
* ``GET /api/download``- the generated JSON or CSV file

Runs execute in a background thread; the page follows progress over SSE.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import traceback
import urllib.parse
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..alignment import MafftAligner
from ..config import MapperConfig
from ..readers.sqlite_dataset import DatasetError, list_datasets, read_dataset
from ..log_config import add_emitter, attach_run_file, configure, detach_handler, get_logger, remove_emitter
from ..ncbi import BackgroundResolver, NcbiCache, NcbiClient
from ..mapper import MutationMapper
from ..references import ReferenceDB
from ..writers import write_all

log = get_logger("webapp.server")
WEB_DIR = Path(__file__).resolve().parent


class RunState:
    """Shared state for the single active run."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self.condition = threading.Condition(self.lock)
        self.running = False
        self.finished = False
        self.error: str | None = None
        self.summary: dict[str, Any] | None = None
        self.results: list[dict[str, Any]] = []
        self.outputs: dict[str, str] = {}
        self.dataset: str | None = None

    def reset(self, dataset: str) -> None:
        with self.condition:
            self.events = []
            self.running = True
            self.finished = False
            self.error = None
            self.summary = None
            self.results = []
            self.outputs = {}
            self.dataset = dataset
            self.condition.notify_all()

    def push(self, event: dict[str, Any]) -> None:
        with self.condition:
            self.events.append(event)
            self.condition.notify_all()

    def finish(self, summary: dict[str, Any], results: list[dict[str, Any]], outputs: dict[str, str]) -> None:
        with self.condition:
            self.summary = summary
            self.results = results
            self.outputs = outputs
            self.running = False
            self.finished = True
            self.condition.notify_all()

    def fail(self, message: str) -> None:
        with self.condition:
            self.error = message
            self.running = False
            self.finished = True
            self.condition.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "finished": self.finished,
                "error": self.error,
                "dataset": self.dataset,
                "summary": self.summary,
                "results": self.results,
                "outputs": self.outputs,
            }


STATE = RunState()


def _run_mapper(config: MapperConfig, dataset: str, limit: int | None) -> None:
    """Execute a run in a worker thread, streaming progress to SSE clients."""
    emitter = STATE.push
    add_emitter(emitter)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    handler, log_path = attach_run_file(config.log_dir, run_id)
    log.info(
        "run requested",
        extra={
            "extra_fields": {
                "dataset": dataset,
                "limit": limit,
                "log_file": str(log_path),
                "config": config.echo(),
            }
        },
    )
    try:
        records = read_dataset(config.db_path, dataset, limit=limit)
        if not records:
            STATE.fail(f"dataset {dataset!r} contains no records")
            return
        log.info(
            "dataset loaded",
            extra={"extra_fields": {"dataset": dataset, "records": len(records)}},
        )

        references = ReferenceDB.load(
            config.global_reference_path,
            config.subtype_reference_path,
            config.signal_peptide_lengths,
        )
        if not references.global_records:
            STATE.fail(f"no global references loaded from {config.global_reference_path}")
            return
        log.info(
            "references loaded",
            extra={
                "extra_fields": {
                    "global_records": len(references.global_records),
                    "subtype_records": len(references.subtype_records),
                }
            },
        )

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
        aligner = MafftAligner(
            command=config.mafft_command,
            extra_args=tuple(config.mafft_extra_args),
            timeout_s=config.mafft_timeout_s,
        )
        mapper = MutationMapper(
            config,
            references,
            BackgroundResolver(client, expected_lengths=references.expected_lengths()),
            aligner,
        )
        results, summary = mapper.run(records, dataset)
        json_path, csv_path = write_all(config.output_dir, dataset, results, summary)
        log.info(
            "output written",
            extra={"extra_fields": {"json": str(json_path), "csv": str(csv_path)}},
        )
        STATE.finish(
            summary.to_dict(),
            [result.to_dict() for result in results],
            {"json": str(json_path), "csv": str(csv_path), "log": str(log_path)},
        )
    except Exception as exc:  # noqa: BLE001 - surface any failure to the page
        log.exception("run failed", extra={"extra_fields": {"error": str(exc)}})
        STATE.fail(f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")
    finally:
        remove_emitter(emitter)
        detach_handler(handler)


class Handler(BaseHTTPRequestHandler):
    server_version = "SequenceAlignment/1.0"
    config: MapperConfig

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003 - stdlib signature
        log.info("http", extra={"extra_fields": {"message": fmt % args}})

    # ------------------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def _file(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path.name}"})
            return
        if content_type is None:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, path.read_bytes(), content_type)

    # ------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html"):
            self._file(WEB_DIR / "index.html")
        elif route == "/app.js":
            self._file(WEB_DIR / "app.js")
        elif route == "/api/datasets":
            try:
                self._json(HTTPStatus.OK, {"datasets": list_datasets(self.config.db_path)})
            except DatasetError as exc:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        elif route == "/api/config":
            self._json(
                HTTPStatus.OK,
                {
                    "config": self.config.echo(),
                    "problems": self.config.validate(),
                },
            )
        elif route == "/api/result":
            self._json(HTTPStatus.OK, STATE.snapshot())
        elif route == "/api/events":
            self._stream_events()
        elif route == "/api/download":
            query = urllib.parse.parse_qs(parsed.query)
            kind = (query.get("kind") or ["json"])[0]
            target = STATE.snapshot()["outputs"].get(kind)
            if not target:
                self._json(HTTPStatus.NOT_FOUND, {"error": "no output available"})
                return
            self._file(Path(target), "text/plain; charset=utf-8" if kind == "log" else None)
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {route}"})

    # ------------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/run":
            self._json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {parsed.path}"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"})
            return

        dataset = str(payload.get("dataset") or "").strip()
        if not dataset:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "dataset is required"})
            return

        with STATE.lock:
            if STATE.running:
                self._json(HTTPStatus.CONFLICT, {"error": "a run is already in progress"})
                return

        limit = payload.get("limit")
        try:
            limit_int = int(limit) if limit not in (None, "", 0) else None
        except (TypeError, ValueError):
            limit_int = None

        STATE.reset(dataset)
        thread = threading.Thread(
            target=_run_mapper,
            args=(self.config, dataset, limit_int),
            name="mapper-run",
            daemon=True,
        )
        thread.start()
        self._json(HTTPStatus.ACCEPTED, {"started": True, "dataset": dataset})

    # ------------------------------------------------------------------
    def _stream_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        cursor = 0
        try:
            while True:
                with STATE.condition:
                    if cursor >= len(STATE.events) and not STATE.finished:
                        STATE.condition.wait(timeout=15.0)
                    pending = STATE.events[cursor:]
                    cursor = len(STATE.events)
                    finished = STATE.finished

                if not pending and not finished:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue

                for event in pending:
                    data = json.dumps(event, default=str)
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                if finished:
                    self.wfile.write(b"event: done\ndata: {}\n\n")
                self.wfile.flush()

                if finished:
                    break
        except (BrokenPipeError, ConnectionResetError):
            return


def serve(config: MapperConfig, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    """Start the runner server and block until interrupted."""
    configure(config.log_dir, config.log_level)
    config.ensure_dirs()

    handler = type("BoundHandler", (Handler,), {"config": config})
    httpd = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    print(f"sequence alignment mapper runner listening on {url}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        httpd.server_close()
