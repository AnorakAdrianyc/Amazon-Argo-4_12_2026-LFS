"""Canonical system+tools prefix and drift detection.

Ergo's prompt cache only pays off when the leading bytes stay identical.
This module serializes the stable prefix in a fixed order, hashes it, and
warns with a unified diff when the hash changes between requests.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("grok_proxy.cache_guard")

_DROPPED_MESSAGE_KEYS = {"timestamp", "created_at", "created", "time", "sent_at", "ts"}


def stabilize(value: Any) -> Any:
    """Sort object keys and round floats so equivalent payloads hash alike."""

    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {str(key): stabilize(value[key]) for key in sorted(value, key=lambda item: str(item))}
    if isinstance(value, list):
        return [stabilize(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        stabilize(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _tool_sort_key(tool: dict[str, Any]) -> str:
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(name, str):
        name = tool.get("name") if isinstance(tool.get("name"), str) else ""
    return name


def canonical_tools(tools: list[dict[str, Any]] | None) -> list[Any]:
    ordered = sorted(tools or [], key=lambda tool: _tool_sort_key(tool) if isinstance(tool, dict) else "")
    return stabilize(ordered)


def _system_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    collected: list[dict[str, str]] = []
    for message in messages:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, list):
            text = "\n".join(
                item.get("text", "") if isinstance(item, dict) else str(item) for item in content
            )
        else:
            text = "" if content is None else str(content)
        collected.append({"role": "system", "content": text})
    return collected


def canonical_prefix(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
    """Byte string of the cache-critical prefix: system, then tools.

    Serialization order of a full turn (tools are a sibling field, not a
    message) is system -> tools (sorted keys) -> few-shot -> variable content
    -> user. Only system and tools are hashed, because that is the part that
    must stay byte-identical for Ergo's prefix cache.
    """

    payload = {
        "system": _system_messages(messages),
        "tools": canonical_tools(tools),
    }
    return canonical_json(payload)


def prefix_sha256(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> tuple[str, str]:
    text = canonical_prefix(messages, tools)
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), text


def strip_volatile_keys(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            cleaned.append(message)
            continue
        cleaned.append({key: value for key, value in message.items() if key not in _DROPPED_MESSAGE_KEYS})
    return cleaned


def prepare_outbound_tools(tools: list[dict[str, Any]] | None) -> list[Any] | None:
    if not tools:
        return None
    return canonical_tools(tools)


class PrefixGuard:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.previous_hash = ""
        self.previous_text = ""
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, dict):
            self.previous_hash = str(raw.get("sha256") or "")
            self.previous_text = str(raw.get("prefix") or "")

    def _save(self, digest: str, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps({"prefix": text, "sha256": digest}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def observe(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> tuple[str, bool, str]:
        digest, text = prefix_sha256(messages, tools)
        drifted = bool(self.previous_hash) and digest != self.previous_hash
        diff = ""
        if drifted:
            diff = "\n".join(
                difflib.unified_diff(
                    self.previous_text.splitlines(),
                    text.splitlines(),
                    fromfile=self.previous_hash[:12],
                    tofile=digest[:12],
                    lineterm="",
                    n=1,
                )
            )
            log.warning(
                "prefix drift sha256 %s -> %s\n%s",
                self.previous_hash,
                digest,
                diff or "(prefix changed but diff was empty)",
            )
        else:
            log.info("prefix sha256=%s", digest)
        self.previous_hash = digest
        self.previous_text = text
        self._save(digest, text)
        return digest, drifted, diff
