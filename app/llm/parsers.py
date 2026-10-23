from __future__ import annotations

import json
import re
from typing import Any

THINK_SENTINEL = "NO_NEW_RECORDS"

_THINK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_think_block(content: str) -> str:
    return _THINK_RE.sub("", content).strip()


def strip_json_fence(content: str) -> str:
    text = content.strip()
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        body = text[3:]
        if "\n" in body:
            body = body.split("\n", 1)[1]
        return body.replace("```", "").strip()
    return text.strip()


def try_repair_truncated_json(content: str) -> str:
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in content:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    repaired = content
    if in_string:
        repaired += '"'
    repaired = repaired.rstrip()
    while repaired.endswith(","):
        repaired = repaired[:-1].rstrip()
    for bracket in reversed(stack):
        repaired += "}" if bracket == "{" else "]"
    return repaired


def _first_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def parse_json_object(content: str) -> dict:
    text = strip_json_fence(strip_think_block(content))
    candidates = [text, try_repair_truncated_json(text)]
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    obj = _first_balanced_object(text)
    if obj is not None:
        for candidate in (obj, try_repair_truncated_json(obj)):
            try:
                data = json.loads(candidate)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(data, dict):
                return data
    raise ValueError("no JSON object found in LLM response")


def parse_json_array(content: str) -> list:
    text = strip_json_fence(strip_think_block(content))
    for candidate in (text, try_repair_truncated_json(text)):
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, list):
            return data
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(try_repair_truncated_json(text[start : end + 1]))
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    raise ValueError("no JSON array found in LLM response")


def parse_json_objects(content: str) -> list[dict]:
    """Extract ALL top-level JSON objects from an LLM response.

    Handles every observed response shape: JSON Lines (one object per line),
    pretty-printed concatenated objects, a single object, an array of objects,
    and prose wrapping. Uses raw_decode from each '{' so a malformed object
    never aborts the scan of the remaining text.
    """
    text = strip_json_fence(strip_think_block(content))
    if text.strip() == THINK_SENTINEL:
        return []
    if text.startswith("["):
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return [r for r in data if isinstance(r, dict)]
        except (json.JSONDecodeError, ValueError):
            pass
    decoder = json.JSONDecoder()
    records: list[dict] = []
    pos = 0
    while pos < len(text):
        start = text.find("{", pos)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            records.append(obj)
        pos = max(end, start + 1)
    return records


def parse_json_lines(content: str) -> list[dict]:
    text = strip_json_fence(strip_think_block(content))
    if text.strip() == THINK_SENTINEL:
        return []
    if text.startswith("["):
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return [r for r in data if isinstance(r, dict)]
        except (json.JSONDecodeError, ValueError):
            pass
    records: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line == THINK_SENTINEL:
            break
        candidate = line.rstrip(",")
        for attempt in (candidate, try_repair_truncated_json(candidate)):
            try:
                obj = json.loads(attempt)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(obj, dict):
                records.append(obj)
            break
    return records
