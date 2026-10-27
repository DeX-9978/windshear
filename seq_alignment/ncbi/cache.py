"""On-disk cache for NCBI responses, keyed by accession.version.

Two kinds of entry are stored:

* ``gb/<accession.version>.gb`` - raw GenBank flat file text
* ``search/<sha1>.json`` - cached esearch result id lists

The cache is authoritative: when a file exists it is used without any network
call, which is what makes the test suite offline.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class NcbiCache:
    """Filesystem cache with atomic writes."""

    def __init__(self, root: str | Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        if self.enabled:
            (self.root / "gb").mkdir(parents=True, exist_ok=True)
            (self.root / "search").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    @staticmethod
    def _safe(name: str) -> str:
        return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)

    def _write_atomic(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------------
    def genbank_path(self, accession: str) -> Path:
        return self.root / "gb" / f"{self._safe(accession)}.gb"

    def get_genbank(self, accession: str) -> str | None:
        if not self.enabled:
            return None
        path = self.genbank_path(accession)
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8")
            except OSError:
                return None
        return None

    def put_genbank(self, accession: str, text: str) -> None:
        if not self.enabled or not text.strip():
            return
        self._write_atomic(self.genbank_path(accession), text)

    # ------------------------------------------------------------------
    def _search_path(self, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.root / "search" / f"{digest}.json"

    def get_search(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self._search_path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put_search(self, key: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._write_atomic(self._search_path(key), json.dumps(payload, indent=2, sort_keys=True))

    # ------------------------------------------------------------------
    def stats(self) -> dict[str, int]:
        if not self.enabled:
            return {"genbank": 0, "search": 0}
        gb = len(list((self.root / "gb").glob("*.gb"))) if (self.root / "gb").is_dir() else 0
        search = len(list((self.root / "search").glob("*.json"))) if (self.root / "search").is_dir() else 0
        return {"genbank": gb, "search": search}
