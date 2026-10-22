from __future__ import annotations

import asyncio

from app.logging_setup import get_logger
from app.pipeline.state import RunState

log = get_logger("pipeline.registry")

REGISTRY_CAP = 200


class RunRegistry:
    """In-memory registry of live/recent runs and their asyncio tasks."""

    def __init__(self) -> None:
        self._runs: dict[str, RunState] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    def register(self, state: RunState) -> None:
        self._runs[state.run_id] = state
        evicted = 0
        while len(self._runs) > REGISTRY_CAP:
            self._runs.pop(next(iter(self._runs)), None)
            evicted += 1
        log.debug(
            "registry register run=%s size=%d evicted=%d",
            state.run_id,
            len(self._runs),
            evicted,
        )

    def get(self, run_id: str) -> RunState | None:
        return self._runs.get(run_id)

    def attach_task(self, run_id: str, task: asyncio.Task) -> None:
        self._tasks[run_id] = task
        self._tasks[run_id].add_done_callback(lambda _t: self._tasks.pop(run_id, None))
        log.debug("registry attach_task run=%s active_tasks=%d", run_id, len(self._tasks))

    def cancel(self, run_id: str) -> bool:
        state = self._runs.get(run_id)
        if state is None:
            log.warning("cancel requested for unknown run=%s", run_id)
            return False
        state.request_cancel()
        log.info("cancel flag set run=%s", run_id)
        return True


registry = RunRegistry()
