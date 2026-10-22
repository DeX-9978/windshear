from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import datasets, health, runs
from app.config import settings
from app.db import init_db, retention_sweep
from app.logging_setup import configure_logging, get_logger

log = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    log.info(
        "windshear starting: db=%s log_dir=%s llm_url=%s model=%r",
        settings.db_path,
        settings.log_dir,
        settings.llm_url,
        settings.llm_model,
    )
    if not settings.llm_configured:
        log.error("LLM_MODEL is not set; extraction runs will fail")
    await asyncio.to_thread(init_db)
    await asyncio.to_thread(retention_sweep)
    log.info("startup complete")
    yield
    from app.fetcher import aclose as close_fetcher
    from app.sources import pubmed

    log.info("windshear shutting down")
    await pubmed.aclose()
    await close_fetcher()
    log.info("shutdown complete")


BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Windshear", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(runs.router)
app.include_router(datasets.router)

app.mount("/", StaticFiles(directory=BASE_DIR / "testpage", html=True), name="testpage")
