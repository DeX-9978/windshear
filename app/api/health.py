from __future__ import annotations

from fastapi import APIRouter

from app.config import settings
from app.logging_setup import get_logger

log = get_logger("api.health")

router = APIRouter()


@router.get("/api/health")
async def health() -> dict:
    if not settings.llm_configured:
        log.warning("health check: LLM is not configured")
    return {
        "status": "ok",
        "llm_configured": settings.llm_configured,
    }
