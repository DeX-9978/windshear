"""Concurrency gate for extraction and alignment jobs.

Each server creates one ConcurrencyGate instance.  The gate enforces:
  - global max concurrent running jobs
  - per-user max concurrent running jobs

Jobs that cannot start immediately are held in a FIFO queue and started
automatically when a running job finishes (via release()).
"""
from __future__ import annotations

import threading
from typing import Any


class ConcurrencyGate:
    """Thread-safe concurrency gate with per-user and global limits."""

    def __init__(self, *, max_global: int, max_per_user: int) -> None:
        self._max_global = max(1, max_global)
        self._max_per_user = max(1, max_per_user)
        self._running: dict[str, str] = {}       # job_id → owner
        self._queue: list[tuple[str, str]] = []  # (job_id, owner) FIFO
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def submit(self, job_id: str, owner: str) -> tuple[bool, int]:
        """
        Try to acquire a slot for job_id owned by owner.

        Returns (started, queue_position):
          started=True, queue_position=0 — slot acquired, job may run now
          started=False, queue_position≥1 — job queued at that 1-based position
        """
        with self._lock:
            if self._can_start(owner):
                self._running[job_id] = owner
                return True, 0
            pos = len(self._queue) + 1
            self._queue.append((job_id, owner))
            return False, pos

    def release(self, job_id: str) -> tuple[str, str] | None:
        """
        Release the slot held by job_id and promote the next eligible queued job.

        Returns (next_job_id, next_owner) if a queued job was promoted, else None.
        The caller is responsible for actually starting the returned job.
        """
        with self._lock:
            self._running.pop(job_id, None)
            for i, (queued_id, queued_owner) in enumerate(self._queue):
                if self._can_start(queued_owner):
                    self._queue.pop(i)
                    self._running[queued_id] = queued_owner
                    return queued_id, queued_owner
            return None

    def cancel_queued(self, job_id: str, owner: str) -> bool:
        """Remove a queued (not yet started) job. Returns True if removed."""
        with self._lock:
            for i, (qid, qowner) in enumerate(self._queue):
                if qid == job_id and qowner == owner:
                    self._queue.pop(i)
                    return True
            return False

    def queue_position(self, job_id: str) -> int | None:
        """Return 1-based queue position, or None if not in queue."""
        with self._lock:
            for i, (qid, _) in enumerate(self._queue):
                if qid == job_id:
                    return i + 1
            return None

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._running

    @property
    def running_count(self) -> int:
        with self._lock:
            return len(self._running)

    @property
    def queue_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": list(self._running.keys()),
                "queue": [{"job_id": jid, "owner": o} for jid, o in self._queue],
                "max_global": self._max_global,
                "max_per_user": self._max_per_user,
            }

    # ------------------------------------------------------------------
    def _can_start(self, owner: str) -> bool:
        """Must be called with _lock held."""
        if len(self._running) >= self._max_global:
            return False
        user_running = sum(1 for o in self._running.values() if o == owner)
        return user_running < self._max_per_user
