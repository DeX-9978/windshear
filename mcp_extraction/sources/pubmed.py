from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET

import httpx

from mcp_extraction.config import settings
from mcp_extraction.logging_setup import get_logger
from mcp_extraction.models import Paper

log = get_logger("sources.pubmed")


class NCBIError(Exception):
    pass


# A bare number is only treated as a PMID from 6 digits up: shorter numbers are
# far more likely to be a year or a count than a PubMed identifier.
_PMID_PREFIXED_RE = re.compile(r"^pmid[:\s]*(\d{1,9})$", re.IGNORECASE)
_PMID_BARE_RE = re.compile(r"^(\d{6,9})$")
_PMCID_RE = re.compile(r"^(?:pmcid[:\s]*)?(PMC\d+)$", re.IGNORECASE)
_DOI_RE = re.compile(r"^(?:doi[:\s]*)?(10\.\d{4,9}/\S+)$", re.IGNORECASE)


def identifier_term(query: str) -> str | None:
    """Return a field-tagged PubMed term when the query is a single identifier.

    Bare PMIDs, PMCIDs and DOIs must be looked up exactly. Sending them through
    query reformulation produces variants like ``PMID 42589491``, and PubMed
    expands the word "PMID" into a match-everything term, so the real paper is
    buried far below the result cap.
    """
    text = query.strip().strip('"').strip()
    if not text:
        return None
    match = _DOI_RE.match(text)
    if match:
        doi = match.group(1).rstrip(".,;")
        return f'"{doi}"[DOI]'
    match = _PMCID_RE.match(text)
    if match:
        return f"{match.group(1).upper()}[PMCID]"
    match = _PMID_PREFIXED_RE.match(text) or _PMID_BARE_RE.match(text)
    if match:
        return f"{match.group(1)}[UID]"
    return None


class NCBILimiter:
    """One slot per 1/rps seconds, shared across all coroutines."""

    def __init__(self, rps: float) -> None:
        self._interval = 1.0 / max(rps, 0.1)
        self._lock = asyncio.Lock()
        self._next_slot = 0.0

    async def wait_for_slot(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_slot = max(self._next_slot, now) + self._interval


_limiter = NCBILimiter(settings.ncbi_max_rps)
_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=30.0)
    return _client


async def aclose() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def _text_of(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return "".join(element.itertext()).strip()


def _parse_year(article: ET.Element) -> int | None:
    for tag in ("PubDate", "ArticleDate"):
        node = article.find(f".//{tag}")
        if node is None:
            continue
        raw = node.findtext("Year")
        if raw and raw.isdigit():
            return int(raw)
        raw = node.findtext("MedlineDate")
        if raw:
            match = re.search(r"\d{4}", raw)
            if match:
                return int(match.group(0))
    return None


def _parse_authors(article: ET.Element) -> list[str]:
    authors: list[str] = []
    for author in article.findall(".//AuthorList/Author"):
        last = author.findtext("LastName") or ""
        initials = author.findtext("Initials") or ""
        collective = author.findtext("CollectiveName")
        if last:
            authors.append(f"{last} {initials}".strip())
        elif collective:
            authors.append(collective.strip())
    return authors


def _parse_pmcid(article: ET.Element) -> str | None:
    """PMCID from the article's own id list, ignoring ids of cited references.

    ``ArticleIdList`` also appears inside every ``Reference``, so the search is
    scoped to the article's own ``PubmedData`` block.
    """
    for aid in article.findall("./PubmedData/ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "") == "pmc":
            value = (aid.text or "").strip()
            if value:
                return value.upper().removeprefix("PMC")
    return None


def _parse_doi(article: ET.Element) -> str | None:
    for aid in article.findall("./PubmedData/ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "") == "doi":
            value = (aid.text or "").strip()
            if value:
                return value
    for aid in article.findall("./MedlineCitation/Article//ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "") == "doi":
            value = (aid.text or "").strip()
            if value:
                return value
    return None


def _parse_articles(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for article in root.findall(".//PubmedArticle"):
        medline = article.find("MedlineCitation")
        if medline is None:
            continue
        pmid = medline.findtext("PMID")
        if not pmid:
            continue
        art = medline.find("Article")
        if art is None:
            continue
        title = _text_of(art.find("ArticleTitle"))
        abstract_parts = [
            _text_of(node) for node in art.findall("Abstract/AbstractText")
        ]
        abstract = " ".join(p for p in abstract_parts if p)
        papers.append(
            Paper(
                external_id=f"pubmed:{pmid}",
                title=_text_of(art.find("ArticleTitle")) or f"PMID {pmid}",
                authors=_parse_authors(art),
                year=_parse_year(art),
                source="pubmed",
                doi=_parse_doi(article),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                pmcid=_parse_pmcid(article),
                abstract=abstract or None,
            )
        )
    return papers


async def search(query: str, retmax: int) -> list[Paper]:
    """esearch + efetch for one query variant. Raises NCBIError on failure."""
    client = _get_client()
    await _limiter.wait_for_slot()
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max(0, retmax),
        "retmode": "json",
        "sort": "relevance",
    }
    log.debug("pubmed esearch retmax=%d term=%r", retmax, query[:300])
    resp = await client.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params=params)
    if resp.status_code >= 400:
        log.error(
            "pubmed esearch failed status=%d body=%s", resp.status_code, resp.text[:500]
        )
    resp.raise_for_status()
    data = resp.json()
    ids = (data.get("esearchresult") or {}).get("idlist") or []
    log.info("pubmed esearch returned %d id(s)", len(ids))
    if not ids:
        return []

    await _limiter.wait_for_slot()
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml",
    }
    resp = await client.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params=params)
    if resp.status_code >= 400:
        log.error(
            "pubmed efetch failed status=%d body=%s", resp.status_code, resp.text[:500]
        )
    resp.raise_for_status()
    papers = _parse_articles(resp.text)
    log.info("pubmed efetch parsed %d paper(s)", len(papers))
    return papers


async def search_variants(variants: list[str], retmax: int) -> list[Paper]:
    """Run each variant, OR-merge, dedupe by DOI then normalized title."""
    combined_term = " OR ".join(f"({v})" for v in variants)
    try:
        papers = await search(combined_term, retmax)
    except Exception as exc:
        log.error("pubmed search failed: %s: %s", type(exc).__name__, exc)
        raise NCBIError(f"pubmed search failed: {type(exc).__name__}: {exc}") from exc

    seen_doi: set[str] = set()
    seen_title: set[str] = set()
    unique: list[Paper] = []
    for paper in papers:
        if paper.doi:
            key = paper.doi.lower()
            if key in seen_doi:
                continue
            seen_doi.add(key)
        else:
            title_key = _normalize_title(paper.title)
            if title_key and title_key in seen_title:
                continue
            if title_key:
                seen_title.add(title_key)
        unique.append(paper)
    log.info("pubmed dedupe: %d -> %d unique paper(s)", len(papers), len(unique))
    return unique


async def search_identifier(term: str, retmax: int = 5) -> list[Paper]:
    """Exact lookup for a field-tagged identifier term (see ``identifier_term``)."""
    try:
        papers = await search(term, retmax)
    except Exception as exc:
        log.error("pubmed identifier lookup failed: %s: %s", type(exc).__name__, exc)
        raise NCBIError(f"pubmed identifier lookup failed: {type(exc).__name__}: {exc}") from exc
    log.info("pubmed identifier lookup term=%r returned %d paper(s)", term, len(papers))
    return papers
