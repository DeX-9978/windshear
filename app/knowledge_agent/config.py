"""Knowledge Agent configuration.

Reads KA_* environment variables (with .env support via the existing app
config loader) and reuses the existing LLM_* settings for the model endpoint.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from app.config import BASE_DIR, Settings


@dataclass
class KnowledgeAgentConfig:
    enabled: bool = False
    max_rounds: int = 2
    max_steps_per_question: int = 8
    max_reformulations: int = 2
    top_k: int = 5
    tool_result_max_chars: int = 4000
    question_builder_mode: str = "templated"  # templated | llm
    mode: str = "retrieval"  # retrieval | full_text
    merge_policy: str = "fill_and_correct"  # fill_only | fill_and_correct | flag_only
    prompts_dir: str = str(BASE_DIR / "prompts")
    temperature: float = 0.0
    max_tokens_reader: int = 4000
    max_tokens_navigator: int = 4000
    max_tokens_planner: int = 3000
    max_tokens_verifier: int = 4000
    max_tokens_question_builder: int = 3000
    max_tokens_router: int = 2000
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_settings(cls, settings: Settings) -> "KnowledgeAgentConfig":
        prompts_dir = os.environ.get("KA_PROMPTS_DIR") or str(BASE_DIR / "prompts")
        return cls(
            enabled=_env_bool("KA_ENABLED", False),
            max_rounds=_env_int("KA_MAX_ROUNDS", 2),
            max_steps_per_question=_env_int("KA_MAX_STEPS_PER_QUESTION", 8),
            max_reformulations=_env_int("KA_MAX_REFORMULATIONS", 2),
            top_k=_env_int("KA_TOP_K", 5),
            tool_result_max_chars=_env_int("KA_TOOL_RESULT_MAX_CHARS", 8000),
            question_builder_mode=os.environ.get("KA_QUESTION_BUILDER_MODE", "templated"),
            mode=os.environ.get("KA_MODE", "retrieval"),
            merge_policy=os.environ.get("KA_MERGE_POLICY", "fill_and_correct"),
            prompts_dir=prompts_dir,
            temperature=_env_float("KA_TEMPERATURE", 0.0),
            max_tokens_reader=_env_int("KA_MAX_TOKENS_READER", 4000),
            max_tokens_navigator=_env_int("KA_MAX_TOKENS_NAVIGATOR", 4000),
            max_tokens_planner=_env_int("KA_MAX_TOKENS_PLANNER", 3000),
            max_tokens_verifier=_env_int("KA_MAX_TOKENS_VERIFIER", 4000),
            max_tokens_question_builder=_env_int("KA_MAX_TOKENS_QUESTION_BUILDER", 3000),
            max_tokens_router=_env_int("KA_MAX_TOKENS_ROUTER", 2000),
        )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
