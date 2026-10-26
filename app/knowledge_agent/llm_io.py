"""LLM I/O helpers for the Knowledge Agent.

Wraps the shared LLMClient with:
- schema-validated JSON parsing with ONE bounded repair/retry attempt
- native tool-calling passthrough

Never loops unbounded: exactly one repair attempt on schema failure.
"""
from __future__ import annotations

import json
from typing import Any

from app.llm import parsers
from app.logging_setup import get_logger

logger = get_logger("knowledge_agent.llm_io")


def _validate(value: Any, schema: dict[str, Any], path: str = "$") -> str | None:
    """Minimal JSON-schema validation for the subset we use. Returns error or None."""
    stype = schema.get("type")
    if stype == "object":
        if not isinstance(value, dict):
            return f"{path}: expected object, got {type(value).__name__}"
        for req in schema.get("required", []):
            if req not in value:
                return f"{path}: missing required key {req!r}"
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value and sub:
                err = _validate(value[key], sub, f"{path}.{key}")
                if err:
                    return err
        return None
    if stype == "array":
        if not isinstance(value, list):
            return f"{path}: expected array, got {type(value).__name__}"
        items = schema.get("items")
        if items:
            for i, item in enumerate(value):
                err = _validate(item, items, f"{path}[{i}]")
                if err:
                    return err
        return None
    if stype == "string":
        if not isinstance(value, str):
            return f"{path}: expected string, got {type(value).__name__}"
    elif stype == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{path}: expected number, got {type(value).__name__}"
    elif stype == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{path}: expected integer, got {type(value).__name__}"
    elif stype == "boolean":
        if not isinstance(value, bool):
            return f"{path}: expected boolean, got {type(value).__name__}"
    return None


def call_llm_json(
    client: Any,
    run_id: str | None,
    prompt: str,
    schema: dict[str, Any],
    *,
    max_tokens: int = 1024,
    call_type: str = "ka_json",
    paper_id: str | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Synchronous wrapper: run the async chat + parse + validate + one repair.

    The Knowledge Agent nodes are sync functions over LangGraph state; the
    shared client is async, so we drive it with asyncio.run in a dedicated
    loop-safe way.
    """
    import asyncio

    messages = [
        {"role": "user", "content": prompt},
    ]
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        # Already inside an event loop (e.g. LangGraph astream): run in a thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            content = pool.submit(
                asyncio.run,
                client.chat(
                    run_id,
                    messages,
                    max_tokens=max_tokens,
                    call_type=call_type,
                    paper_id=paper_id,
                    temperature=temperature,
                ),
            ).result()
    else:
        content = asyncio.run(
            client.chat(
                run_id,
                messages,
                max_tokens=max_tokens,
                call_type=call_type,
                paper_id=paper_id,
                temperature=temperature,
            )
        )

    parsed = _parse_and_validate(content, schema)
    if parsed is not None:
        return parsed

    # ONE bounded repair attempt: ask the model to fix its JSON.
    repair_prompt = (
        f"{prompt}\n\nYour previous reply was not valid JSON matching the required schema:\n"
        f"{content[:2000]}\n\n"
        "Reply again with ONLY the corrected JSON object."
    )
    if loop is not None and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            content2 = pool.submit(
                asyncio.run,
                client.chat(
                    run_id,
                    messages,
                    max_tokens=max_tokens,
                    call_type=f"{call_type}_repair",
                    paper_id=paper_id,
                    temperature=temperature,
                ),
            ).result()
    else:
        content2 = asyncio.run(
            client.chat(
                run_id,
                messages,
                max_tokens=max_tokens,
                call_type=f"{call_type}_repair",
                paper_id=paper_id,
                temperature=temperature,
            )
        )
    parsed2 = _parse_and_validate(content2, schema)
    if parsed2 is not None:
        return parsed2
    raise ValueError(f"LLM output failed schema validation after one repair attempt: {schema}")


def _parse_and_validate(content: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    try:
        obj = parsers.parse_json_object(content)
    except Exception as exc:
        logger.debug("json parse failed: %s", exc)
        return None
    err = _validate(obj, schema)
    if err is None:
        return obj
    logger.debug("schema validation failed: %s", err)
    return None


def call_llm_tools(
    client: Any,
    run_id: str | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    call_type: str = "ka_tools",
    paper_id: str | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Synchronous wrapper around client.chat_tools(). Same loop handling."""
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    coro = client.chat_tools(
        run_id,
        messages,
        tools,
        max_tokens=max_tokens,
        call_type=call_type,
        paper_id=paper_id,
        temperature=temperature,
    )
    if loop is not None and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)
