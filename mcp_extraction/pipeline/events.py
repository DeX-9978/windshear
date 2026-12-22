from __future__ import annotations

import asyncio

from mcp_extraction.logging_setup import get_logger
from mcp_extraction.models import PipelineEvent, now_iso
from mcp_extraction.pipeline import persistence

EVENT_CAP = 2000

log = get_logger("pipeline.events")

_SEVERITY_LEVEL = {
    "debug": 10,
    "info": 20,
    "warn": 30,
    "warning": 30,
    "error": 40,
    "critical": 50,
}


class EventEmitter:
    """In-memory ring of events per run, mirrored to SQLite and the log file."""

    def __init__(self, run_id: str, cap: int = EVENT_CAP) -> None:
        self.run_id = run_id
        self._events: list[PipelineEvent] = []
        self._cap = cap

    def _record(
        self,
        stage: str,
        event_type: str,
        message: str,
        *,
        paper_id: str | None,
        context: dict | None,
        severity: str,
    ) -> PipelineEvent:
        event = PipelineEvent(
            timestamp=now_iso(),
            run_id=self.run_id,
            stage=stage,
            paper_id=paper_id,
            event_type=event_type,
            message=message,
            context=context or {},
            severity=severity,
        )
        self._events.append(event)
        if len(self._events) > self._cap:
            del self._events[: len(self._events) - self._cap]
        log.log(
            _SEVERITY_LEVEL.get(severity, 20),
            "event %s/%s paper=%s: %s",
            stage,
            event_type,
            paper_id or "-",
            message,
        )
        return event

    async def emit(
        self,
        stage: str,
        event_type: str,
        message: str,
        *,
        paper_id: str | None = None,
        context: dict | None = None,
        severity: str = "info",
    ) -> PipelineEvent:
        event = self._record(
            stage,
            event_type,
            message,
            paper_id=paper_id,
            context=context,
            severity=severity,
        )
        try:
            event.id = await asyncio.to_thread(
                persistence.write_event_row,
                run_id=self.run_id,
                stage=stage,
                event_type=event_type,
                message=message,
                paper_external_id=paper_id,
                context=event.context,
                severity=severity,
                timestamp=event.timestamp,
            )
        except Exception as exc:
            log.error(
                "failed to persist event %s/%s for run %s: %s: %s",
                stage,
                event_type,
                self.run_id,
                type(exc).__name__,
                exc,
            )
        return event

    def emit_sync(
        self,
        stage: str,
        event_type: str,
        message: str,
        *,
        paper_id: str | None = None,
        context: dict | None = None,
        severity: str = "info",
    ) -> PipelineEvent:
        """Synchronous emit for worker threads (e.g. the alignment stage).

        ``emit`` is a coroutine and must be awaited on the event loop; calling
        it from a thread spawned by ``asyncio.to_thread`` would silently drop
        the event ("coroutine was never awaited"). This variant writes the
        event row directly instead.
        """
        event = self._record(
            stage,
            event_type,
            message,
            paper_id=paper_id,
            context=context,
            severity=severity,
        )
        try:
            event.id = persistence.write_event_row(
                run_id=self.run_id,
                stage=stage,
                event_type=event_type,
                message=message,
                paper_external_id=paper_id,
                context=event.context,
                severity=severity,
                timestamp=event.timestamp,
            )
        except Exception as exc:
            log.error(
                "failed to persist event %s/%s for run %s: %s: %s",
                stage,
                event_type,
                self.run_id,
                type(exc).__name__,
                exc,
            )
        return event

    def snapshot(self) -> list[PipelineEvent]:
        return list(self._events)
