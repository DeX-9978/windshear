"""Artifact registry for ownership-checked file delivery.

Output files produced by alignment and extraction jobs are registered here
with their owner.  Remote callers receive an opaque artifact_id rather than a
filesystem path; get_export() reads the file contents after verifying ownership.
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path

_lock = threading.Lock()
_registry: dict[str, dict[str, str]] = {}  # artifact_id → {owner, path, name}


def register_artifact(path: str | Path, owner: str, name: str | None = None) -> str:
    """Register a local file and return an opaque artifact_id."""
    artifact_id = uuid.uuid4().hex
    with _lock:
        _registry[artifact_id] = {
            "owner": owner,
            "path": str(path),
            "name": name or Path(path).name,
        }
    return artifact_id


def get_artifact_path(artifact_id: str, owner: str) -> tuple[Path, str] | None:
    """Return (path, name) if artifact_id exists and belongs to owner, else None."""
    with _lock:
        entry = _registry.get(artifact_id)
    if entry is None:
        return None
    if entry["owner"] != owner:
        return None
    return Path(entry["path"]), entry["name"]
