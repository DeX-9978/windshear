from __future__ import annotations

import asyncio
import json
import time
import weakref
from collections import OrderedDict
from datetime import datetime, timezone

import httpx

from app.config import settings
from app.llm import parsers
from app.logging_setup import get_logger
from app.pipeline import persistence

USAGE_CAP = 500
BODY_PREVIEW_CHARS = 2000

log = get_logger("llm.client")

REFORMULATE_PROMPT = """You reformulate user search queries for a scientific literature pipeline.
Given the user's query, produce 3-6 concise search query variants suitable for PubMed
(use synonyms, spelled-out and abbreviated forms; no boolean operators needed).
Respond ONLY with a JSON array of strings, e.g. ["query one", "query two"]."""


class LLMEmptyResponseError(RuntimeError):
    pass


class UsageTracker:
    def __init__(self, cap: int = USAGE_CAP) -> None:
        self._cap = cap
        self._usage: OrderedDict[str, dict] = OrderedDict()

    def add(
        self,
        run_id: str,
        *,
        calls: int = 0,
        failed_calls: int = 0,
        tokens: int = 0,
        duration_ms: int = 0,
    ) -> None:
        entry = self._usage.setdefault(
            run_id,
            {"calls": 0, "failed_calls": 0, "tokens": 0, "duration_ms": 0},
        )
        entry["calls"] += calls
        entry["failed_calls"] += failed_calls
        entry["tokens"] += tokens
        entry["duration_ms"] += duration_ms
        self._usage.move_to_end(run_id)
        while len(self._usage) > self._cap:
            self._usage.popitem(last=False)

    def get(self, run_id: str) -> dict:
        return dict(self._usage.get(run_id, {"calls": 0, "failed_calls": 0, "tokens": 0, "duration_ms": 0}))


def messages_from(system: str, user: str) -> list[dict]:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return messages


class LLMClient:
    """Single choke point for all chat-completions calls, with usage counters."""

    def __init__(self) -> None:
        self._usage = UsageTracker()
        # One AsyncClient per event loop: the knowledge agent drives this client
        # from short-lived loops (asyncio.run in worker threads), and httpx pools
        # keep-alive connections bound to the loop that opened them. Sharing a
        # single client across loops raises "Event loop is closed".
        self._clients: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        log.info(
            "llm client ready url=%s model=%r effort=%s timeout=%ss api_key=%s",
            settings.llm_url,
            settings.llm_model,
            settings.llm_reasoning_effort,
            settings.llm_timeout,
            "set" if settings.llm_api_key else "MISSING",
        )
        if not settings.llm_model:
            log.error("LLM_MODEL is empty; every LLM call will fail")
        elif settings.llm_model != settings.llm_model.strip() or " " in settings.llm_model:
            log.warning(
                "LLM_MODEL contains whitespace (%r); the endpoint will reject it",
                settings.llm_model,
            )

    def _get_client(self) -> httpx.AsyncClient:
        """Return an AsyncClient bound to the currently running event loop."""
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=settings.llm_timeout)
            self._clients[loop] = client
        return client

    async def aclose(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            try:
                await client.aclose()
            except Exception as exc:  # a loop may already be gone
                log.debug("llm client close skipped: %s", exc)

    async def aclose_current_loop(self) -> None:
        """Close and forget the client bound to the running loop.

        Callers that drive this client from a throwaway loop (the knowledge
        agent's sync bridge) use this so pooled connections do not outlive it.
        """
        client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is None:
            return
        try:
            await client.aclose()
        except Exception as exc:
            log.debug("llm client close skipped: %s", exc)

    def usage(self, run_id: str) -> dict:
        return self._usage.get(run_id)

    async def chat(
        self,
        run_id: str | None,
        messages: list[dict],
        *,
        max_tokens: int = 8000,
        reasoning_effort: str | None = None,
        call_type: str = "chat",
        paper_id: str | None = None,
        chunk_index: int | None = None,
        record_index: int | None = None,
        field_name: str | None = None,
        log_prompts: bool = False,
        temperature: float | None = None,
    ) -> str:
        started = time.monotonic()
        payload: dict = {
            "model": settings.llm_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0 if temperature is None else temperature,
        }
        effort = reasoning_effort if reasoning_effort is not None else settings.llm_reasoning_effort
        if effort:
            payload["reasoning_effort"] = effort
        headers = {}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"

        system_prompt = next(
            (m.get("content", "") for m in messages if m.get("role") == "system"), ""
        )
        user_prompt = "\n\n".join(
            m.get("content", "") for m in messages if m.get("role") != "system"
        )

        content = ""
        tokens = 0
        error: str | None = None
        http_status: int | None = None
        response_body: str | None = None
        attempt_used = 0
        try:
            for attempt in range(2):
                attempt_used = attempt + 1
                log.debug(
                    "llm request call_type=%s attempt=%d model=%s max_tokens=%s effort=%s",
                    call_type,
                    attempt_used,
                    payload["model"],
                    payload["max_tokens"],
                    payload.get("reasoning_effort"),
                )
                resp = await self._get_client().post(settings.llm_url, json=payload, headers=headers)
                http_status = resp.status_code
                if resp.status_code >= 400:
                    response_body = resp.text[:BODY_PREVIEW_CHARS]
                    log.error(
                        "llm http error call_type=%s attempt=%d status=%d model=%r url=%s body=%s",
                        call_type,
                        attempt_used,
                        resp.status_code,
                        payload["model"],
                        settings.llm_url,
                        response_body,
                    )
                resp.raise_for_status()
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                finish_reason = choice.get("finish_reason")
                usage = data.get("usage") or {}
                tokens = int(usage.get("total_tokens") or 0)
                if content:
                    log.debug(
                        "llm ok call_type=%s status=%d tokens=%d chars=%d",
                        call_type,
                        http_status,
                        tokens,
                        len(content),
                    )
                    break
                if finish_reason == "length" and attempt == 0:
                    log.warning(
                        "llm truncated call_type=%s max_tokens=%s; retrying with %s",
                        call_type,
                        payload["max_tokens"],
                        max_tokens * 3,
                    )
                    payload["max_tokens"] = max_tokens * 3
                    continue
                raise LLMEmptyResponseError(
                    f"empty LLM response (finish_reason={finish_reason!r})"
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, httpx.HTTPStatusError):
                error = (
                    f"{error} | status={http_status} model={payload['model']!r} "
                    f"body={response_body or ''}"
                )
            log.error(
                "llm call failed call_type=%s paper=%s attempt=%d status=%s: %s",
                call_type,
                paper_id,
                attempt_used,
                http_status,
                error,
            )
            if run_id:
                self._usage.add(run_id, failed_calls=1)
            raise
        finally:
            duration_ms = int((time.monotonic() - started) * 1000)
            if run_id:
                self._usage.add(run_id, calls=1, tokens=tokens, duration_ms=duration_ms)
            # Observability must never mask the real error, so both writes are guarded.
            try:
                await asyncio.to_thread(
                    self._append_log,
                    run_id,
                    call_type,
                    paper_id,
                    chunk_index,
                    system_prompt,
                    user_prompt,
                    content,
                    duration_ms,
                    tokens,
                    error,
                    http_status,
                    attempt_used,
                    payload["model"],
                    response_body,
                )
            except Exception as log_exc:
                log.error(
                    "failed to write agent log file call_type=%s: %s: %s",
                    call_type,
                    type(log_exc).__name__,
                    log_exc,
                )
            if log_prompts and run_id:
                try:
                    await asyncio.to_thread(
                        persistence.write_llm_call,
                        run_id=run_id,
                        paper_external_id=paper_id,
                        call_type=call_type,
                        chunk_index=chunk_index,
                        record_index=record_index,
                        field_name=field_name,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        raw_response=content,
                        duration_ms=duration_ms,
                        error=error,
                        http_status=http_status,
                        attempt=attempt_used,
                        model=payload["model"],
                        response_body=response_body,
                    )
                except Exception as db_exc:
                    log.error(
                        "failed to persist llm_call row call_type=%s run=%s: %s: %s",
                        call_type,
                        run_id,
                        type(db_exc).__name__,
                        db_exc,
                    )
        return content

    def _append_log(
        self,
        run_id: str | None,
        call_type: str,
        paper_id: str | None,
        chunk_index: int | None,
        system_prompt: str,
        user_prompt: str,
        response: str,
        duration_ms: int,
        tokens: int,
        error: str | None,
        http_status: int | None = None,
        attempt: int | None = None,
        model: str | None = None,
        response_body: str | None = None,
    ) -> None:
        if not run_id:
            return
        log_dir = settings.log_dir / "agent"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).isoformat()
        with (log_dir / f"{run_id}.log").open("a", encoding="utf-8") as fh:
            fh.write("=" * 80 + "\n")
            fh.write(
                f"[{stamp}] call_type={call_type} paper={paper_id} chunk={chunk_index} "
                f"duration_ms={duration_ms} tokens={tokens} "
                f"status={http_status if http_status is not None else '-'} "
                f"attempt={attempt if attempt is not None else '-'} model={model or '-'}"
                + (f" error={error}" if error else "")
                + "\n"
            )
            fh.write("--- SYSTEM ---\n" + (system_prompt or "") + "\n")
            fh.write("--- USER ---\n" + (user_prompt or "") + "\n")
            fh.write("--- RESPONSE ---\n" + (response or "") + "\n")
            if response_body:
                fh.write("--- ERROR BODY ---\n" + response_body + "\n")

    async def chat_tools(
        self,
        run_id: str | None,
        messages: list[dict],
        tools: list[dict],
        *,
        max_tokens: int = 1024,
        call_type: str = "chat_tools",
        paper_id: str | None = None,
        temperature: float | None = None,
    ) -> dict:
        """One chat-completions call with native OpenAI tool-calling.

        Returns the assistant message dict, which may contain `tool_calls`
        (list of {id, type, function: {name, arguments}}) and/or `content`.
        Usage is tracked under the same run_id as chat().
        """
        started = time.monotonic()
        payload: dict = {
            "model": settings.llm_model,
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
            "temperature": 0.0 if temperature is None else temperature,
        }
        effort = settings.llm_reasoning_effort
        if effort:
            payload["reasoning_effort"] = effort
        headers = {}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"

        system_prompt = next(
            (m.get("content", "") for m in messages if m.get("role") == "system"), ""
        )
        user_prompt = "\n\n".join(
            m.get("content", "") for m in messages if m.get("role") != "system"
        )

        content = ""
        tool_calls: list[dict] = []
        tokens = 0
        error: str | None = None
        http_status: int | None = None
        response_body: str | None = None
        try:
            resp = await self._get_client().post(settings.llm_url, json=payload, headers=headers)
            http_status = resp.status_code
            if resp.status_code >= 400:
                response_body = resp.text[:BODY_PREVIEW_CHARS]
                log.error(
                    "llm http error call_type=%s status=%d model=%r url=%s body=%s",
                    call_type,
                    resp.status_code,
                    payload["model"],
                    settings.llm_url,
                    response_body,
                )
            resp.raise_for_status()
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content") or ""
            raw_calls = message.get("tool_calls") or []
            for call in raw_calls:
                fn = call.get("function") or {}
                tool_calls.append(
                    {
                        "id": call.get("id") or "",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
            usage = data.get("usage") or {}
            tokens = int(usage.get("total_tokens") or 0)
            log.debug(
                "llm tools ok call_type=%s status=%d tokens=%d tool_calls=%d chars=%d",
                call_type,
                http_status,
                tokens,
                len(tool_calls),
                len(content),
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, httpx.HTTPStatusError):
                error = (
                    f"{error} | status={http_status} model={payload['model']!r} "
                    f"body={response_body or ''}"
                )
            log.error(
                "llm tools call failed call_type=%s paper=%s status=%s: %s",
                call_type,
                paper_id,
                http_status,
                error,
            )
            if run_id:
                self._usage.add(run_id, failed_calls=1)
            raise
        finally:
            duration_ms = int((time.monotonic() - started) * 1000)
            if run_id:
                self._usage.add(run_id, calls=1, tokens=tokens, duration_ms=duration_ms)
            try:
                await asyncio.to_thread(
                    self._append_log,
                    run_id,
                    call_type,
                    paper_id,
                    None,
                    system_prompt,
                    user_prompt,
                    content or json.dumps(tool_calls),
                    duration_ms,
                    tokens,
                    error,
                    http_status,
                    1,
                    payload["model"],
                    response_body,
                )
            except Exception as log_exc:
                log.error(
                    "failed to write agent log file call_type=%s: %s: %s",
                    call_type,
                    type(log_exc).__name__,
                    log_exc,
                )
        return {"content": content, "tool_calls": tool_calls}

    async def reformulate_query(
        self, run_id: str, query: str, *, log_prompts: bool = False
    ) -> list[str]:
        prompt = f"User query: {query}\n\n{REFORMULATE_PROMPT}"
        try:
            content = await self.chat(
                run_id,
                messages_from("", prompt),
                max_tokens=500,
                call_type="reformulate",
                log_prompts=log_prompts,
            )
            variants = parsers.parse_json_array(content)
            cleaned = [str(v).strip() for v in variants if isinstance(v, str) and v.strip()]
            log.info("reformulated query into %d variants: %s", len(cleaned[:6]), cleaned[:6])
            return cleaned[:6] or [query]
        except Exception as exc:
            log.warning(
                "query reformulation failed (%s: %s); falling back to the original query",
                type(exc).__name__,
                exc,
            )
            return [query]
