from __future__ import annotations

import asyncio
import re

import httpx

from mcp_extraction.config import settings
from mcp_extraction.logging_setup import get_logger
from mcp_extraction.models import Paper
from mcp_extraction.sources import pubmed

log = get_logger("fetcher")

BOT_GATE_MARKERS = [
    "just a moment",
    "captcha",
    "are you a robot",
    "enable javascript",
    "checking your browser",
    "cloudflare",
]

_BOT_GATE_RE = re.compile("|".join(re.escape(m) for m in BOT_GATE_MARKERS), re.IGNORECASE)

_BOT_GATE_RETRIES = 5
_BOT_GATE_DELAY_S = 2.0

# 403/429/503 from these hosts are bot challenges or rate limits, not real answers.
_RETRYABLE_STATUS = frozenset({403, 429, 503})


class FetchResult:
    def __init__(
        self,
        text: str | None,
        char_count: int,
        content_type: str,
        attempts: list[str],
        error: str | None = None,
    ) -> None:
        self.text = text
        self.char_count = char_count
        self.content_type = content_type
        self.attempts = attempts
        self.error = error


def _strip_html(xml_or_html: str) -> str:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", xml_or_html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    import html as html_mod

    text = html_mod.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _is_bot_gate(text: str) -> bool:
    sample = text[:4000].lower()
    return bool(_BOT_GATE_RE.search(sample))


def _is_retryable_response(resp: httpx.Response) -> bool:
    """True when a non-200 response is worth retrying rather than accepting."""
    if resp.status_code in _RETRYABLE_STATUS:
        return True
    content_type = resp.headers.get("content-type", "")
    if "html" in content_type.lower() or "xml" in content_type.lower() or not content_type:
        return _is_bot_gate(resp.text)
    return False


# NCBI embeds this comment when the publisher forbids full-text XML download;
# the response then contains only <front> (metadata + abstract), no <body>.
_PMC_RESTRICTION_MARKER = "does not allow downloading of the full text in xml form"


def _is_abstract_only_pmc(xml_text: str) -> bool:
    """True when a PMC efetch response carries front matter only."""
    lowered = xml_text.lower()
    if _PMC_RESTRICTION_MARKER in lowered:
        return True
    return "<body" not in lowered


_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=60.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; WindshearPipeline/1.0)"},
        )
    return _client


async def aclose() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


async def _get_with_bot_gate_retry(url: str) -> httpx.Response:
    client = _get_client()
    resp = await client.get(url)
    for attempt in range(1, _BOT_GATE_RETRIES):
        if not _is_retryable_response(resp):
            return resp
        log.warning(
            "bot gate or retryable status url=%s attempt=%d/%d status=%d",
            url,
            attempt,
            _BOT_GATE_RETRIES,
            resp.status_code,
        )
        await asyncio.sleep(_BOT_GATE_DELAY_S)
        resp = await client.get(url)
    return resp


async def _fetch_pmc_body(paper: Paper) -> tuple[str, str] | None:
    """Step 1: NCBI efetch db=pmc body — only when we have a PMCID."""
    if not paper.pmcid:
        return None
    client = httpx.AsyncClient(timeout=60.0)
    try:
        params = {
            "db": "pmc",
            "id": paper.pmcid,
            "retmode": "xml",
        }
        resp = await client.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params=params)
        resp.raise_for_status()
        xml_text = resp.text
        if not xml_text.strip():
            return None
        if _is_bot_gate(xml_text):
            return None
        if _is_abstract_only_pmc(xml_text):
            log.info(
                "pmc efetch abstract-only paper=%s pmcid=%s; trying fallbacks",
                paper.external_id,
                paper.pmcid,
            )
            return None
        text = _strip_html(xml_text)
        if len(text.strip()) < 200:
            return None
        return text, "pmc_efetch_xml"
    finally:
        await client.aclose()


async def _fetch_pmc_article_page(paper: Paper) -> tuple[str, str] | None:
    """Step 2: PMC article HTML page — recovers publisher-restricted full text."""
    if not paper.pmcid:
        return None
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{paper.pmcid}/"
    resp = await _get_with_bot_gate_retry(url)
    if resp.status_code != 200:
        return None
    content_type = resp.headers.get("content-type", "")
    if "html" not in content_type.lower() and content_type:
        return None
    html_text = resp.text
    if _is_bot_gate(html_text):
        return None
    # The page wraps the article in <article>; fall back to the whole document.
    match = re.search(r"(?is)<article\b[^>]*>(.*?)</article>", html_text)
    text = _strip_html(match.group(1) if match else html_text)
    if len(text.strip()) < 200:
        return None
    return text, "pmc_article_html"


async def _fetch_europepmc_xml(paper: Paper) -> tuple[str, str] | None:
    """Step 3: Europe PMC fullTextXML."""
    if not paper.pmcid:
        return None
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{paper.pmcid}/fullTextXML"
    resp = await _get_with_bot_gate_retry(url)
    if resp.status_code != 200:
        return None
    text = _strip_html(resp.text)
    if len(text.strip()) < 200:
        return None
    return text, "europepmc_fulltext_xml"


async def _fetch_unpaywall(paper: Paper) -> tuple[str, str] | None:
    """Step 4: Unpaywall by DOI — skipped when UNPAYWALL_EMAIL is empty."""
    if not paper.doi or not settings.unpaywall_email:
        return None
    url = f"https://api.unpaywall.org/v2/{paper.doi}?email={settings.unpaywall_email}"
    resp = await _get_with_bot_gate_retry(url)
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except Exception:
        return None
    best = data.get("best_oa_location") or {}
    pdf_url = best.get("url_for_pdf")
    if not pdf_url:
        return None
    return await _fetch_pdf_bytes(pdf_url)


async def _fetch_europepmc_pdf(paper: Paper) -> tuple[str, str] | None:
    """Step 5: Europe PMC PDF render."""
    if not paper.pmcid:
        return None
    url = f"https://europepmc.org/articles/{paper.pmcid}?pdf=render"
    return await _fetch_pdf_bytes(url)


async def _fetch_pdf_bytes(url: str) -> tuple[str, str] | None:
    from app import pdf_text

    client = _get_client()
    for attempt in range(_BOT_GATE_RETRIES):
        resp = await client.get(url)
        if resp.status_code != 200:
            if _is_retryable_response(resp) and attempt < _BOT_GATE_RETRIES - 1:
                log.warning(
                    "pdf fetch retryable status url=%s attempt=%d/%d status=%d",
                    url,
                    attempt + 1,
                    _BOT_GATE_RETRIES,
                    resp.status_code,
                )
                await asyncio.sleep(_BOT_GATE_DELAY_S)
                continue
            return None
        data = resp.content
        if data[:5] == b"%PDF-":
            text, error = pdf_text.extract_text(data)
            if text:
                return text, "pdf"
            return None
        content_type = resp.headers.get("content-type", "")
        if "html" in content_type.lower():
            body = resp.text
            if _is_bot_gate(body) and attempt < _BOT_GATE_RETRIES - 1:
                await asyncio.sleep(_BOT_GATE_DELAY_S)
                continue
            return None
        return None
    return None


async def _fetch_paper_url(paper: Paper) -> tuple[str, str] | None:
    """Step 6: whatever URL the paper record carries."""
    if not paper.url:
        return None
    client = _get_client()
    resp = await client.get(paper.url)
    if resp.status_code != 200:
        return None
    data = resp.content
    if data[:5] == b"%PDF-":
        from app import pdf_text

        text, _error = pdf_text.extract_text(data)
        if text:
            return text, "url_pdf"
        return None
    content_type = resp.headers.get("content-type", "")
    if "html" in content_type.lower() or "xml" in content_type.lower():
        text = _strip_html(resp.text)
        if _is_bot_gate(text):
            return None
        if len(text.strip()) >= 200:
            return text, "url_html"
    return None


_STEPS = [
    ("pmc_efetch", _fetch_pmc_body),
    ("pmc_article_html", _fetch_pmc_article_page),
    ("europepmc_xml", _fetch_europepmc_xml),
    ("unpaywall", _fetch_unpaywall),
    ("europepmc_pdf", _fetch_europepmc_pdf),
    ("paper_url", _fetch_paper_url),
]


async def fetch_full_text(paper: Paper) -> FetchResult:
    """Run the fetch chain; first success wins."""
    attempts: list[str] = []
    log.debug(
        "fetch chain start paper=%s pmcid=%s doi=%s url=%s",
        paper.external_id,
        paper.pmcid,
        paper.doi,
        paper.url,
    )
    for name, step in _STEPS:
        try:
            result = await step(paper)
        except Exception as exc:
            attempts.append(f"{name}:error:{type(exc).__name__}: {exc}")
            log.warning(
                "fetch step crashed paper=%s step=%s: %s: %s",
                paper.external_id,
                name,
                type(exc).__name__,
                exc,
            )
            continue
        if result is None:
            attempts.append(f"{name}:no_result")
            log.debug("fetch step no result paper=%s step=%s", paper.external_id, name)
            continue
        text, content_type = result
        attempts.append(f"{name}:ok:{len(text)} chars")
        log.info(
            "fetch step succeeded paper=%s step=%s chars=%d type=%s",
            paper.external_id,
            name,
            len(text),
            content_type,
        )
        return FetchResult(
            text=text,
            char_count=len(text),
            content_type=content_type,
            attempts=attempts,
        )
    log.warning(
        "all fetch steps failed paper=%s attempts=%s", paper.external_id, attempts
    )
    return FetchResult(
        text=None,
        char_count=0,
        content_type="none",
        attempts=attempts,
        error="all fetch steps failed",
    )
