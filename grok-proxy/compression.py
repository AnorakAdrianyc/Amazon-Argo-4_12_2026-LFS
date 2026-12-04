"""Tool-output compression with a verification gate.

A ``role: tool`` message longer than 1500 characters is sent to the local
model at temperature 0. The summary is accepted only when it is under 400
characters and still carries a real signal from the original (an error
string, a file path, an exit code, or a numeric result). Anything else falls
back to a head+tail truncation. A low-quality summary is never forwarded.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

log = logging.getLogger("grok_proxy.compression")

TRIGGER_CHARS = 1500
TARGET_CHARS = 400
HEAD_CHARS = 200
TAIL_CHARS = 200

CompleteFn = Callable[[list[dict[str, Any]], float], Awaitable[str]]

_PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:)?(?:/|\\)[\w.\-]+)+(?:/|\\)?|[\w.\-]+\.(?:py|ts|tsx|js|jsx|go|rs|json|toml|yml|yaml|sh|md|css|html)\b"
)
_EXIT_RE = re.compile(r"(?i)\bexit(?:\s*code)?\s*[:=]?\s*(\d{1,3})\b")
_ERROR_RE = re.compile(
    r"(?i)\b(error|exception|traceback|failed|failure|errno)\b[:\s]*([^\n]{0,120})"
)
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")

COMPRESS_SYSTEM = (
    "You compress tool output for a coding agent. "
    "Extract only errors, stack traces, file paths, exit codes, and key numeric results. "
    "Preserve error strings, paths, and exit codes verbatim when they appear. "
    "Plain text, under 400 characters, no markdown, no preamble. "
    "Do not invent facts. Temperature 0."
)


@dataclass
class CompressionEvent:
    original_chars: int
    compressed_chars: int
    ratio: float
    accepted: bool
    method: str
    original_tokens: int
    compressed_tokens: int

    @property
    def tokens_saved(self) -> int:
        return max(0, self.original_tokens - self.compressed_tokens)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _anchors(text: str) -> list[str]:
    found: list[str] = []
    for match in _PATH_RE.finditer(text):
        token = match.group(0).strip()
        if len(token) >= 3 and token not in found:
            found.append(token)
    for match in _EXIT_RE.finditer(text):
        token = match.group(0).strip()
        if token not in found:
            found.append(token)
    for match in _ERROR_RE.finditer(text):
        phrase = " ".join(match.group(0).split())
        if len(phrase) >= 5 and phrase not in found:
            found.append(phrase[:80])
    return found[:12]


def has_signal(text: str) -> bool:
    if _ERROR_RE.search(text):
        return True
    if _PATH_RE.search(text):
        return True
    if _EXIT_RE.search(text):
        return True
    if _NUMBER_RE.search(text):
        return True
    return False


def verify_summary(original: str, summary: str) -> bool:
    """Accept a summary only when it is short and still carries evidence."""

    text = summary.strip()
    if not text or len(text) >= TARGET_CHARS:
        return False
    if not has_signal(text):
        return False
    anchors = _anchors(original)
    if not anchors:
        # The original itself has no error, path, or exit code. A number-only
        # signal is too easy to hallucinate, so require a number that already
        # appeared in the original when one exists.
        numbers = _NUMBER_RE.findall(original)
        if numbers and not any(number in text for number in numbers):
            return False
        return True
    lowered = text.lower()
    for anchor in anchors:
        if anchor.lower() in lowered:
            return True
        # Exit-code lines still count if the digits survived next to "exit".
        if _EXIT_RE.search(anchor) and _EXIT_RE.search(text):
            if _EXIT_RE.search(anchor).group(1) == _EXIT_RE.search(text).group(1):
                return True
    return False


def head_tail(text: str) -> str:
    if len(text) <= HEAD_CHARS + TAIL_CHARS + len("[truncated]"):
        return text
    return text[:HEAD_CHARS] + "[truncated]" + text[-TAIL_CHARS:]


def _strip_model_wrapper(text: str) -> str:
    cleaned = text.lstrip("\ufeff").strip()
    fence = re.search(r"```(?:text|plain|json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned.strip().strip('"')


async def compress_tool_message(
    message: dict[str, Any],
    complete_fn: CompleteFn | None,
) -> tuple[dict[str, Any], CompressionEvent | None]:
    if message.get("role") != "tool":
        return message, None
    original = message_text(message)
    if len(original) <= TRIGGER_CHARS:
        return message, None
    original_tokens = estimate_tokens(original)
    summary = ""
    method = "head_tail"
    accepted = False
    if complete_fn is not None:
        messages = [
            {"role": "system", "content": COMPRESS_SYSTEM},
            {
                "role": "user",
                "content": (
                    "Compress the following tool output. Keep at least one of: "
                    "the error string, a file path, an exit code, a numeric result.\n\n"
                    + original
                ),
            },
        ]
        try:
            summary = _strip_model_wrapper(await complete_fn(messages, 0.0))
        except Exception as exc:  # noqa: BLE001 — compression must not fail the turn
            log.warning("tool compression call failed: %s", exc)
            summary = ""
        if summary and verify_summary(original, summary):
            accepted = True
            method = "model"
        else:
            log.info(
                "tool compression rejected by verification gate (chars=%d); using head+tail",
                len(summary),
            )
            summary = ""
    if not accepted:
        summary = head_tail(original)
        method = "head_tail"
    event = CompressionEvent(
        original_chars=len(original),
        compressed_chars=len(summary),
        ratio=(len(summary) / len(original)) if original else 1.0,
        accepted=accepted,
        method=method,
        original_tokens=original_tokens,
        compressed_tokens=estimate_tokens(summary),
    )
    log.info(
        "tool_compression chars %d -> %d ratio=%.3f method=%s saved_tokens=%d",
        event.original_chars,
        event.compressed_chars,
        event.ratio,
        event.method,
        event.tokens_saved,
    )
    updated = dict(message)
    updated["content"] = summary
    return updated, event


async def compress_messages(
    messages: list[dict[str, Any]],
    complete_fn: CompleteFn | None,
) -> tuple[list[dict[str, Any]], list[CompressionEvent]]:
    output: list[dict[str, Any]] = []
    events: list[CompressionEvent] = []
    for message in messages:
        updated, event = await compress_tool_message(message, complete_fn)
        output.append(updated)
        if event is not None:
            events.append(event)
    return output, events
