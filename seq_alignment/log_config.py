"""Structured JSON-lines logging for the mapper.

Every log record is a single JSON object on one line so the HTML runner can
stream and filter it without parsing free text.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_EMITTERS: list[Callable[[dict[str, Any]], None]] = []
_LOCK = threading.Lock()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def add_emitter(fn: Callable[[dict[str, Any]], None]) -> None:
    """Register a callback invoked for every log record (used by the web UI)."""
    with _LOCK:
        _EMITTERS.append(fn)


def remove_emitter(fn: Callable[[dict[str, Any]], None]) -> None:
    with _LOCK:
        if fn in _EMITTERS:
            _EMITTERS.remove(fn)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": now_iso(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class _EmitterHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        payload: dict[str, Any] = {
            "ts": now_iso(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        with _LOCK:
            emitters = list(_EMITTERS)
        for fn in emitters:
            try:
                fn(payload)
            except Exception:  # noqa: BLE001 - a broken sink must not kill the run
                pass


class TextRunFormatter(logging.Formatter):
    """Human-readable formatter for the cumulative ``alignment.log``.

    Mirrors the windshear app's line style (``ts LEVEL [run_id] name: msg``)
    and appends the structured event fields so a line stays greppable without
    being JSON.
    """

    def __init__(self) -> None:
        super().__init__(
            "%(asctime)s %(levelname)-8s [%(run_id)s] %(name)s: %(message)s",
            "%Y-%m-%dT%H:%M:%S%z",
        )

    def format(self, record: logging.LogRecord) -> str:
        record.run_id = getattr(record, "run_id", None) or "-"
        line = super().format(record)
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict) and extra:
            parts = []
            for key, value in extra.items():
                if isinstance(value, (dict, list)):
                    text = json.dumps(value, ensure_ascii=False, default=str)
                else:
                    text = str(value)
                parts.append(f"{key}={text}")
            line = f"{line} | {' '.join(parts)}"
        return line


_CONFIGURED = False


def configure(log_dir: Path | None = None, level: str = "INFO", run_id: str | None = None) -> None:
    """Install JSON handlers on the ``seq_alignment`` logger tree."""
    global _CONFIGURED
    root = logging.getLogger("seq_alignment")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    if not _CONFIGURED:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(JsonFormatter())
        root.addHandler(stream)

        emitter = _EmitterHandler()
        emitter.setFormatter(JsonFormatter())
        root.addHandler(emitter)
        _CONFIGURED = True

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        name = f"mapper_{run_id}.jsonl" if run_id else "mapper.jsonl"
        target = log_dir / name
        already = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == target.resolve()
            for h in root.handlers
        )
        if not already:
            handler = logging.FileHandler(target, encoding="utf-8")
            handler.setFormatter(JsonFormatter())
            root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"seq_alignment.{name}")


def attach_run_file(log_dir: Path, run_id: str) -> tuple[logging.Handler, Path]:
    """Attach a dedicated log file for one run and return it with its path.

    ``mapper.jsonl`` accumulates every run, so isolating one run's trace means
    scanning past unrelated entries. Each run also gets its own file, which the
    caller detaches when the run ends.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    target = log_dir / f"mapper_{run_id}.jsonl"
    handler = logging.FileHandler(target, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    logging.getLogger("seq_alignment").addHandler(handler)
    return handler, target


def attach_alignment_log(log_dir: Path) -> tuple[logging.Handler, Path]:
    """Attach the cumulative ``logs/sequence_alignment/alignment.log`` file.

    One shared, human-readable file across all runs (unlike the per-run JSONL
    files), so alignment activity can be reviewed without knowing run ids.
    Idempotent: an existing handler for the same file is reused, so repeated
    runs never duplicate lines.
    """
    target = log_dir / "sequence_alignment" / "alignment.log"
    target.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("seq_alignment")
    resolved = str(target.resolve())
    for existing in root.handlers:
        if isinstance(existing, logging.FileHandler) and existing.baseFilename == resolved:
            return existing, target
    handler = logging.FileHandler(target, encoding="utf-8")
    handler.setFormatter(TextRunFormatter())
    root.addHandler(handler)
    return handler, target


def detach_handler(handler: logging.Handler) -> None:
    """Remove and close a handler installed by :func:`attach_run_file`."""
    root = logging.getLogger("seq_alignment")
    root.removeHandler(handler)
    try:
        handler.close()
    except Exception:  # noqa: BLE001 - closing a log file must never raise
        pass


def log_event(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    """Log a message with structured fields attached."""
    logger.log(level, message, extra={"extra_fields": fields})
