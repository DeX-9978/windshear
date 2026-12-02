"""NCBI E-utilities client with rate limiting, retries and caching.

Only the two endpoints the mapper needs are implemented: ``esearch`` and
``efetch``. Requests are serialised through a token-bucket limiter so the
configured request rate is never exceeded, and every response is cached on
disk so repeated runs and the test suite never touch the network.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ..log_config import get_logger
from .cache import NcbiCache

log = get_logger("ncbi.client")

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class NcbiError(RuntimeError):
    """Raised when NCBI cannot be reached or returns an unusable response."""


class RateLimiter:
    """Token-bucket limiter enforcing a maximum request rate."""

    def __init__(self, max_rps: float) -> None:
        self.min_interval = 1.0 / max_rps if max_rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_allowed = now + self.min_interval


class NcbiClient:
    """Minimal E-utilities client."""

    def __init__(
        self,
        email: str | None,
        api_key: str | None = None,
        tool: str = "windshear-seq-alignment",
        max_rps: float = 3.0,
        timeout_s: int = 30,
        retries: int = 3,
        cache: NcbiCache | None = None,
        offline: bool = False,
    ) -> None:
        self.email = email
        self.api_key = api_key
        self.tool = tool
        self.timeout_s = timeout_s
        self.retries = max(1, retries)
        self.cache = cache or NcbiCache(PathLike_default_cache(), enabled=False)
        self.offline = offline
        # NCBI allows 10 rps with an API key, 3 without.
        effective_rps = max_rps if not api_key else max(max_rps, 10.0)
        self.limiter = RateLimiter(effective_rps)
        self.request_count = 0
        self.cache_hits = 0

    # ------------------------------------------------------------------
    def _common_params(self) -> dict[str, str]:
        params = {"tool": self.tool}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _request(self, endpoint: str, params: dict[str, str]) -> str:
        query = urllib.parse.urlencode({**params, **self._common_params()})
        url = f"{EUTILS_BASE}/{endpoint}?{query}"

        last_error: Exception | None = None
        for attempt in range(self.retries):
            self.limiter.acquire()
            self.request_count += 1
            started = time.monotonic()
            try:
                with urllib.request.urlopen(url, timeout=self.timeout_s) as response:
                    body = response.read().decode("utf-8", "replace")
                log.debug(
                    "ncbi request",
                    extra={
                        "extra_fields": {
                            "endpoint": endpoint,
                            "params": {k: v for k, v in params.items() if k != "api_key"},
                            "attempt": attempt + 1,
                            "bytes": len(body),
                            "elapsed_s": round(time.monotonic() - started, 3),
                        }
                    },
                )
                return body
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (429, 500, 502, 503, 504):
                    backoff = 2**attempt
                    log.warning(
                        "ncbi http error, retrying",
                        extra={"extra_fields": {"status": exc.code, "attempt": attempt + 1, "backoff_s": backoff}},
                    )
                    time.sleep(backoff)
                    continue
                raise NcbiError(f"NCBI HTTP {exc.code} for {endpoint}: {exc.reason}") from exc
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_error = exc
                backoff = 2**attempt
                log.warning(
                    "ncbi network error, retrying",
                    extra={"extra_fields": {"error": str(exc), "attempt": attempt + 1, "backoff_s": backoff}},
                )
                time.sleep(backoff)

        raise NcbiError(f"NCBI request failed after {self.retries} attempts: {last_error}")

    # ------------------------------------------------------------------
    def esearch(self, db: str, term: str, retmax: int = 20) -> list[str]:
        """Return matching accession ids, using the cache when possible."""
        cache_key = f"esearch|{db}|{retmax}|{term}"
        cached = self.cache.get_search(cache_key)
        if cached is not None:
            self.cache_hits += 1
            ids = list(cached.get("ids") or [])
            log.debug(
                "esearch cache hit",
                extra={"extra_fields": {"db": db, "term": term, "hits": len(ids)}},
            )
            return ids

        if self.offline:
            raise NcbiError(f"offline mode: no cached esearch result for {term!r}")

        log.debug("esearch cache miss", extra={"extra_fields": {"db": db, "term": term}})
        # NCBI answers rate-limit and overload conditions with an HTTP 200 HTML/XML
        # error page, so a non-JSON body is treated as transient and retried.
        payload = None
        for attempt in range(max(self.retries, 1)):
            text = self._request(
                "esearch.fcgi",
                {"db": db, "term": term, "retmode": "json", "retmax": str(retmax)},
            )
            try:
                payload = json.loads(text)
                break
            except ValueError as exc:
                log.warning(
                    "esearch returned non-JSON, retrying",
                    extra={"extra_fields": {"db": db, "term": term, "attempt": attempt + 1}},
                )
                if attempt + 1 >= max(self.retries, 1):
                    raise NcbiError(f"NCBI esearch returned non-JSON for {term!r}") from exc
                time.sleep(2**attempt)

        result = payload.get("esearchresult") or {}
        ids = [str(i) for i in (result.get("idlist") or [])]
        self.cache.put_search(cache_key, {"term": term, "db": db, "ids": ids, "count": result.get("count")})
        return ids

    def efetch_genbank(self, db: str, accession: str) -> str:
        """Fetch a GenBank flat file, using the cache when possible."""
        cached = self.cache.get_genbank(accession)
        if cached is not None:
            self.cache_hits += 1
            log.debug("genbank cache hit", extra={"extra_fields": {"db": db, "accession": accession}})
            return cached

        if self.offline:
            raise NcbiError(f"offline mode: no cached GenBank record for {accession}")

        log.debug("genbank cache miss", extra={"extra_fields": {"db": db, "accession": accession}})
        text = self._request(
            "efetch.fcgi",
            {"db": db, "id": accession, "rettype": "gb", "retmode": "text"},
        )
        if not text.strip() or text.lstrip().startswith("Error"):
            raise NcbiError(f"NCBI efetch returned no record for {accession}")
        self.cache.put_genbank(accession, text)
        return text

    def efetch_fasta(self, db: str, accession: str) -> str:
        """Fetch a FASTA record (used when only the sequence is needed)."""
        cache_key = f"fasta|{db}|{accession}"
        cached = self.cache.get_search(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return str(cached.get("text") or "")

        if self.offline:
            raise NcbiError(f"offline mode: no cached FASTA for {accession}")

        text = self._request(
            "efetch.fcgi",
            {"db": db, "id": accession, "rettype": "fasta", "retmode": "text"},
        )
        self.cache.put_search(cache_key, {"text": text})
        return text

    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        return {
            "requests": self.request_count,
            "cache_hits": self.cache_hits,
            "cache": self.cache.stats(),
            "offline": self.offline,
        }


def PathLike_default_cache() -> str:
    from ..config import BASE_DIR

    return str(BASE_DIR / "cache" / "ncbi")
