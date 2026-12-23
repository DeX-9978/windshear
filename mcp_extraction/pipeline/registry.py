from __future__ import annotations

from mcp_extraction.logging_setup import get_logger
from mcp_extraction.pipeline.state import RunState

log = get_logger("pipeline.registry")

REGISTRY_CAP = 200


class RunRegistry:
    """In-memory registry of live/recent runs."""

    def __init__(self) -> None:
        self._runs: dict[str, RunState] = {}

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

    def get(self, run_id: str, owner: str | None = None) -> RunState | None:
        state = self._runs.get(run_id)
        if state is None:
            return None
        if owner is not None and state.owner != owner:
            return None
        return state

    def cancel(self, run_id: str, owner: str | None = None) -> bool:
        state = self._runs.get(run_id)
        if state is None:
            log.warning("cancel requested for unknown run=%s", run_id)
            return False
        if owner is not None and state.owner != owner:
            log.warning("cancel refused: run=%s owner=%s caller=%s", run_id, state.owner, owner)
            return False
        state.request_cancel()
        log.info("cancel flag set run=%s", run_id)
        return True


registry = RunRegistry()
