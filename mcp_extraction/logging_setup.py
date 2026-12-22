"""Central logging configuration for Windshear.

Every module logs through :func:`get_logger`. Records carry the active run id
(via a context variable) so a single ``logs/windshear.log`` can be filtered
per run. The per-run prompt transcript in ``logs/agent/{run_id}.log`` is
written separately by :mod:`app.llm.client`.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from contextvars import ContextVar
from pathlib import Path

from mcp_extraction.config import settings

LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(run_id)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

_run_id: ContextVar[str] = ContextVar("windshear_run_id", default="-")
_configured = False


def set_run_id(run_id: str | None) -> None:
    """Bind the current task/thread to a run id for log correlation."""
    _run_id.set(run_id or "-")


def get_run_id() -> str:
    return _run_id.get()


class _RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _run_id.get()
        return True


def configure_logging(level: str | None = None) -> None:
    """Idempotently attach console + rotating-file handlers to the app logger."""
    global _configured
    if _configured:
        return
    _configured = True

    logger = logging.getLogger("windshear")
    logger.setLevel((level or settings.log_level).upper())
    logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    run_filter = _RunIdFilter()

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    console.addFilter(run_filter)
    logger.addHandler(console)

    try:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "windshear.log",
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(run_filter)
        logger.addHandler(file_handler)
    except OSError as exc:  # pragma: no cover - depends on filesystem
        logger.warning("file logging disabled (%s); console only", exc)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"windshear.{name}")


def log_preview(value: object, limit: int = 120) -> str:
    """Compact single-line preview of a value for structured log messages.

    JSON-serializes (dicts/lists), stringifies scalars, collapses whitespace,
    and clips with an ellipsis so log lines stay readable and bounded.
    """
    if value is None:
        return "-"
    if isinstance(value, (dict, list)):
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
