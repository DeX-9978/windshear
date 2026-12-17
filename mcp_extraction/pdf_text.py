from __future__ import annotations

import re
import unicodedata

import pymupdf  # PyMuPDF

from mcp_extraction.logging_setup import get_logger

log = get_logger("pdf_text")

# Repeated running headers/footers, e.g. "VOL. 12, 2008 THE FASEB JOURNAL 2274–2283"
_HEADER_FOOTER_RE = re.compile(
    r"^(?:VOL\.\s*\d+|THE FASEB JOURNAL|.*\d{4}\s*[–—-]\s*\d{4})\b.*$",
    re.IGNORECASE,
)
# A line that is only a page number (optionally with dashes)
_PAGE_NUMBER_RE = re.compile(r"^\s*[–—-]?\s*\d{1,4}\s*[–—-]?\s*$")
# Ligature characters that PDF extraction often leaves behind
_LIGATURES = {
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "ft",
    "ﬆ": "st",
}


def _clean_page_text(page_text: str) -> str:
    """Normalize one page: ligatures, hyphenation, headers/footers, stray artifacts."""
    text = unicodedata.normalize("NFKC", page_text)
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)

    lines = text.split("\n")
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if _HEADER_FOOTER_RE.match(stripped) or _PAGE_NUMBER_RE.match(stripped):
            continue
        kept.append(line)

    # De-hyphenate words broken across line breaks: "neuramini-\ndase" -> "neuraminidase"
    out: list[str] = []
    for line in kept:
        if (
            out
            and out[-1].endswith("-")
            and line
            and line[:1].islower()
        ):
            out[-1] = out[-1][:-1] + line.lstrip()
        else:
            out.append(line)
    text = "\n".join(out)

    # Restore "±" when extraction turned it into a bare number-space-number
    text = re.sub(r"(?<=\d) (?=±)", "", text)
    text = re.sub(r"± (?=\d)", "±", text)
    # Collapse runs of blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_pdf_text(text: str) -> str:
    """Clean raw PDF-extracted text; idempotent via the _pdf_cleaned marker."""
    if "_pdf_cleaned" in text:
        return text
    cleaned = "\n".join(_clean_page_text(page) for page in text.split("\f"))
    cleaned = cleaned + "\n\n_pdf_cleaned"
    return cleaned


def extract_text(data: bytes) -> tuple[str | None, str | None]:
    """Extract text from PDF bytes. Returns (text, error) — exactly one is None."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.page_count == 0:
                log.warning("pdf has zero pages (%d bytes)", len(data))
                return None, "empty_pdf"
            pages = [page.get_text() for page in doc]
            page_count = doc.page_count
    except Exception as exc:
        log.error("pdf parse failed (%d bytes): %s: %s", len(data), type(exc).__name__, exc)
        return None, f"pdf_parse_error:{type(exc).__name__}"
    text = "\n".join(pages).strip()
    if not text:
        log.warning("pdf produced no text across %d pages (scanned image?)", page_count)
        return None, "empty_pdf"
    text = clean_pdf_text(text)
    log.info("pdf text extracted pages=%d chars=%d", page_count, len(text))
    return text, None


def validate_upload(data: bytes, max_bytes: int) -> str | None:
    """Return an error string if the upload is invalid, else None."""
    if len(data) > max_bytes:
        log.warning("upload rejected: %d bytes exceeds max %d", len(data), max_bytes)
        return f"file exceeds max size {max_bytes} bytes"
    if not data.startswith(b"%PDF-"):
        log.warning("upload rejected: missing %%PDF- magic bytes (%d bytes)", len(data))
        return "not a PDF (missing %PDF- magic bytes)"
    return None


def make_pdf_paper_meta(data: bytes) -> tuple[str, str]:
    """Returns (external_id, placeholder_title) derived from the raw bytes."""
    import hashlib

    digest = hashlib.sha1(data).hexdigest()[:12]
    return f"pdf:{digest}", "PDF upload"
