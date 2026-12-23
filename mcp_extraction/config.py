from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _strip_inline_comment(value: str) -> str:
    """Drop a trailing ``# comment`` from an unquoted dotenv value.

    Only a ``#`` preceded by whitespace starts a comment, so values that
    legitimately contain ``#`` (API keys, URLs with fragments) survive.
    """
    for idx, char in enumerate(value):
        if char == "#" and idx > 0 and value[idx - 1] in " \t":
            return value[:idx].rstrip()
    return value


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = _strip_inline_comment(value)
        os.environ.setdefault(key, value)


_load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class Settings:
    def __init__(self) -> None:
        self.llm_url = os.environ.get("LLM_URL", "http://localhost:8000/v1/chat/completions")
        self.llm_model = os.environ.get("LLM_MODEL", "")
        self.llm_api_key = os.environ.get("LLM_API_KEY", "")
        self.llm_reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", "low")
        self.llm_timeout = _env_int("LLM_TIMEOUT", 300)
        self.http_timeout = _env_int("HTTP_TIMEOUT", 20)
        self.ncbi_max_rps = _env_float("NCBI_MAX_RPS", 3.0)
        self.fetch_concurrency = _env_int("FETCH_CONCURRENCY", 2)
        self.paper_concurrency = _env_int("PAPER_CONCURRENCY", 2)
        self.search_results_per_round = _env_int("SEARCH_RESULTS_PER_ROUND", 10)
        self.search_pool_multiplier = _env_int("SEARCH_POOL_MULTIPLIER", 5)
        self.agent_max_steps_per_paper = _env_int("AGENT_MAX_STEPS_PER_PAPER", 15)
        self.review_batch_size = _env_int("REVIEW_BATCH_SIZE", 10)
        # Critique/repair rounds allowed per paper before the manager must review or finish.
        self.agent_max_critique_rounds = _env_int("AGENT_MAX_CRITIQUE_ROUNDS", 2)
        # Review passes allowed per paper (initial review + post-re-extract
        # re-reviews). One extra pass is enough for one post-review rebuild.
        self.agent_max_review_repair_count = _env_int(
            "AGENT_MAX_REVIEW_REPAIR_COUNT", 2
        )
        self.glossary_enabled = _env_bool("GLOSSARY_ENABLED", True)
        self.glossary_text_limit = _env_int("GLOSSARY_TEXT_LIMIT", 20000)
        self.extraction_text_limit = _env_int("EXTRACTION_TEXT_LIMIT", 35000)
        self.extraction_chunk_size = _env_int("EXTRACTION_CHUNK_SIZE", 15000)
        self.extraction_chunk_overlap = _env_int("EXTRACTION_CHUNK_OVERLAP", 1500)
        self.thinking_max_tokens_bonus = _env_int("THINKING_MAX_TOKENS_BONUS", 12000)
        self.upload_max_bytes = _env_int("UPLOAD_MAX_BYTES", 52428800)
        # Resolve relative paths against the repo root, not the process CWD:
        # MCP clients spawn stdio servers with their own CWD (often a protected
        # directory), which previously made ./logs and ./output unwritable.
        self.log_dir = Path(os.environ.get("LOG_DIR", "./logs"))
        if not self.log_dir.is_absolute():
            self.log_dir = BASE_DIR / self.log_dir
        self.log_level = os.environ.get("LOG_LEVEL", "INFO")
        self.log_max_bytes = _env_int("LOG_MAX_BYTES", 10 * 1024 * 1024)
        self.log_backup_count = _env_int("LOG_BACKUP_COUNT", 5)
        self.event_retention_days = _env_int("EVENT_RETENTION_DAYS", 30)
        self.unpaywall_email = os.environ.get("UNPAYWALL_EMAIL", "")
        self.host = os.environ.get("EXTRACTION_HOST", "127.0.0.1")
        self.port = _env_int("EXTRACTION_PORT", 8100)
        # Concurrency limits — cap simultaneous runs to protect GPU memory
        self.max_concurrent_runs_global = _env_int("MAX_CONCURRENT_RUNS_GLOBAL", 2)
        self.max_concurrent_runs_per_user = _env_int("MAX_CONCURRENT_RUNS_PER_USER", 1)
        # OAuth / authentication — leave OAUTH_ISSUER unset to disable auth
        self.oauth_enabled = _env_bool("OAUTH_ENABLED", False)
        self.oauth_issuer = os.environ.get("OAUTH_ISSUER", "")
        self.oauth_audience = os.environ.get("OAUTH_AUDIENCE", "")
        self.oauth_jwks_uri = os.environ.get("OAUTH_JWKS_URI", "")
        self.oauth_resource_server_url = os.environ.get("OAUTH_RESOURCE_SERVER_URL", "")

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_model)


settings = Settings()
