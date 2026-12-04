"""Structured history compaction.

Below a 131072-token window the proxy keeps the system prompt, the first
user goal, and the last six messages. Everything in between becomes one
structured block with ``actions_taken``, ``errors_encountered``,
``decisions_made``, and ``current_state``. The block is extracted
deterministically so it cannot drift into prose.

At or above 131072 tokens the proxy does not summarize. It marks older
messages with a one-line role prefix and drops oldest messages only when
the estimate exceeds 90% of the window.
"""

from __future__ import annotations

import json
import re
from typing import Any

from compression import estimate_tokens, message_text

SUMMARY_PREFIX = "Structured history of omitted turns (deterministic extract, not prose):"
LONG_CONTEXT = 131072
TAIL_KEEP = 6
MARKER = "role:"

_PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:)?(?:/[\w.\-]+)+)|[\w.\-]+\.(?:py|ts|tsx|js|go|rs|json|toml|yml|yaml|sh|md)\b"
)
_ERROR_LINE_RE = re.compile(r"(?i).*(error|exception|traceback|failed).*")
_SERVICE_RE = re.compile(
    r"(?i)\b((?:localhost|127\.0\.0\.1):\d{2,5}|[a-z][\w.-]*\.(?:service|sock))\b"
)


def _content(message: dict[str, Any]) -> str:
    return message_text(message)


def estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(_content(message))
        total += estimate_tokens(message.get("role") or "")
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            total += estimate_tokens(str(fn.get("name") or ""))
            total += estimate_tokens(str(fn.get("arguments") or ""))
    return total


def _truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _tool_call_actions(message: dict[str, Any]) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            args = raw_args
        else:
            args = json.dumps(raw_args or {}, sort_keys=True, separators=(",", ":"))
        if name:
            actions.append({"tool": name, "args": _truncate(args, 80)})
    return actions


def extract_structured(messages: list[dict[str, Any]]) -> dict[str, Any]:
    actions: list[dict[str, str]] = []
    errors: list[str] = []
    decisions: list[str] = []
    files: list[str] = []
    services: list[str] = []
    for message in messages:
        text = _content(message)
        role = message.get("role") or ""
        actions.extend(_tool_call_actions(message))
        for match in _PATH_RE.finditer(text):
            path = match.group(0)
            if path not in files:
                files.append(path)
        for match in _SERVICE_RE.finditer(text):
            service = match.group(1)
            if service not in services:
                services.append(service)
        if role in {"tool", "user", "assistant"}:
            for line in text.splitlines():
                if _ERROR_LINE_RE.match(line):
                    compact = _truncate(line, 160)
                    if compact and compact not in errors:
                        errors.append(compact)
                    break
        if role == "assistant" and text:
            sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
            sentence = _truncate(sentence, 160)
            if sentence and sentence not in decisions:
                decisions.append(sentence)
    return {
        "actions_taken": actions[:12],
        "errors_encountered": errors[:8],
        "decisions_made": decisions[:8],
        "current_state": {
            "file": files[-1] if files else "",
            "path": files[-1] if files else "",
            "service": services[-1] if services else "",
        },
    }


def format_structured(block: dict[str, Any]) -> str:
    body = json.dumps(block, ensure_ascii=False, indent=2, sort_keys=True)
    return SUMMARY_PREFIX + "\n" + body


def _mark(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role") or "unknown"
    text = _content(message)
    first = text.splitlines()[0] if text else ""
    if first.startswith(f"{MARKER}{role}"):
        return message
    updated = dict(message)
    updated["content"] = f"{MARKER}{role}\n{text}" if text else f"{MARKER}{role}"
    return updated


def _passthrough(messages: list[dict[str, Any]], num_ctx: int) -> tuple[list[dict[str, Any]], int]:
    if len(messages) <= TAIL_KEEP:
        return list(messages), 0
    head = [_mark(message) for message in messages[:-TAIL_KEEP]]
    tail = list(messages[-TAIL_KEEP:])
    combined = head + tail
    before = estimate_message_tokens(messages)
    limit = int(num_ctx * 0.90)
    dropped_tokens = 0
    while head and estimate_message_tokens(head + tail) > limit:
        removed = head.pop(0)
        dropped_tokens += estimate_message_tokens([removed])
        combined = head + tail
    after = estimate_message_tokens(combined)
    saved = max(0, before - after) if dropped_tokens else 0
    return combined, saved


def compact_history(
    messages: list[dict[str, Any]],
    num_ctx: int,
    aggressive: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Return ``(messages, tokens_saved)``.

    ``aggressive`` is the local fallback: drop the structured middle and keep
    the system prompt plus the last two messages.
    """

    systems = [message for message in messages if message.get("role") == "system"]
    rest = [message for message in messages if message.get("role") != "system"]
    before = estimate_message_tokens(messages)

    if aggressive:
        systems = [
            message
            for message in systems
            if not _content(message).startswith("Structured history of omitted turns")
        ]
        trimmed = systems + rest[-2:]
        after = estimate_message_tokens(trimmed)
        return trimmed, max(0, before - after)

    if num_ctx >= LONG_CONTEXT:
        marked, saved = _passthrough(messages, num_ctx)
        return marked, saved

    if len(rest) <= TAIL_KEEP + 1:
        return list(messages), 0

    goal = rest[:1]
    tail = rest[-TAIL_KEEP:]
    middle = rest[1:-TAIL_KEEP]
    if not middle:
        return list(messages), 0
    block = extract_structured(middle)
    summary = {"role": "system", "content": format_structured(block)}
    compacted = systems + goal + [summary] + tail
    after = estimate_message_tokens(compacted)
    saved = before - after
    if saved <= 0:
        return list(messages), 0
    return compacted, saved
