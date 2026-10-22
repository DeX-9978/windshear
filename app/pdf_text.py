from __future__ import annotations

import re

import pymupdf  # PyMuPDF

from app.logging_setup import get_logger

log = get_logger("pdf_text")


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
