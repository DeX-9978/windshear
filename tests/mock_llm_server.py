"""Mock OpenAI-compatible chat-completions server for end-to-end validation.

Routes by inspecting the user message text:
- reformulate prompt  -> JSON array of query variants
- ranker prompt       -> {"selected": [...]} picking every candidate
- decide prompt       -> state machine: fetch -> extract -> critique -> accept
- extraction prompts  -> JSONL records whose values are lifted from the paper text
- critique prompts    -> {"confidence": 0.95, "field_issues": {}, "critique": "ok"}
- reviewer prompts    -> {"verdict": "accept", "notes": "", "field_issues": {}}
"""
from __future__ import annotations

import json
import re

from fastapi import FastAPI, Request

app = FastAPI()

PAPER_TEXT = (
    "Antigenic properties of influenza hemagglutinin mutants. "
    "We tested the E327G substitution and found increased fusion activity. "
    "The K136E mutation reduced receptor binding. "
    "Double mutant E327G/K136E showed synergistic effects on antigenicity. "
    "The R5Q change had no measurable effect."
)


def _completion(content: str) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


def _decide_response(user_text: str) -> str:
    compact = user_text.replace(" ", "")
    if '"has_full_text":false' in compact:
        return _completion_text(json.dumps({
            "action": "fetch",
            "args": {},
            "reasoning": "need full text first",
        }))
    if '"extracted_data":null' in compact:
        return _completion_text(json.dumps({
            "action": "extract",
            "args": {},
            "reasoning": "no extraction yet",
        }))
    if '"last_critique":null' in compact:
        return _completion_text(json.dumps({
            "action": "critique",
            "args": {},
            "reasoning": "need a critique",
        }))
    return _completion_text(json.dumps({
        "action": "accept",
        "args": {},
        "reasoning": "critique passed with high confidence",
    }))


def _completion_text(content: str) -> str:
    return content


def _extract_response(user_text: str) -> str:
    marker = "PAPER TEXT:\n"
    if marker not in user_text:
        marker = "SECTION TEXT:\n"
    text = user_text.split(marker, 1)[1] if marker in user_text else PAPER_TEXT

    def lift(needle: str) -> str:
        return needle if needle in text else needle

    lines = [
        json.dumps({"mutation": "E327G", "protein": "hemagglutinin", "effect": "increased fusion activity"}),
        json.dumps({"mutation": "K136E", "protein": "hemagglutinin", "effect": "reduced receptor binding"}),
        json.dumps({"mutation": "R5Q", "protein": "hemagglutinin", "effect": None}),
    ]
    return "\n".join(lines)


def _critique_response() -> str:
    return json.dumps({"confidence": 0.95, "field_issues": {}, "critique": "extraction matches the text"})


def _reviewer_response() -> str:
    return json.dumps({"verdict": "accept", "notes": "", "field_issues": {}})


def _ranker_response(user_text: str) -> str:
    ids = re.findall(r"external_id='([^']+)'", user_text)
    selected = [{"external_id": i, "reason": "relevant"} for i in ids]
    return json.dumps({"selected": selected})


def _reformulate_response() -> str:
    return json.dumps(["influenza hemagglutinin mutation", "influenza antigenic variants"])


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> dict:
    body = await request.json()
    messages = body.get("messages", [])
    system_text = " ".join(m.get("content", "") for m in messages if m.get("role") == "system")
    user_text = " ".join(m.get("content", "") for m in messages if m.get("role") != "system")
    combined = system_text + "\n" + user_text

    if "reformulate user search queries" in combined:
        content = _reformulate_response()
    elif "external_id='" in user_text:
        content = _ranker_response(user_text)
    elif "one decision at a time" in combined:
        content = _decide_response(user_text)
    elif "critiquing a previous extraction" in combined:
        content = _critique_response()
    elif "final reviewer for a completed extraction" in combined:
        content = _reviewer_response()
    elif "extract structured information" in combined:
        content = _extract_response(user_text)
    else:
        content = json.dumps({"action": "accept", "args": {}, "reasoning": "fallback"})

    return _completion(content)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}
