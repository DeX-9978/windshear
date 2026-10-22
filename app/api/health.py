from __future__ import annotations

from fastapi import APIRouter

from app.config import settings
from app.db import connect
from app.logging_setup import get_logger

log = get_logger("api.health")

router = APIRouter()


@router.get("/api/health")
async def health() -> dict:
    db_ok = True
    try:
        conn = connect()
        try:
            conn.execute("SELECT 1")
        finally:
            conn.close()
    except Exception as exc:
        db_ok = False
        log.error("health check: database unreachable: %s: %s", type(exc).__name__, exc)
    if not settings.llm_configured:
        log.warning("health check: LLM is not configured")
    return {
        "status": "ok" if db_ok else "degraded",
        "llm_configured": settings.llm_configured,
        "db_ok": db_ok,
    }
