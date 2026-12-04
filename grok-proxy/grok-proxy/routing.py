"""Complexity heuristic and the adaptive local-routing threshold.

A high score goes to Ergo. A low score stays on the local model, which costs
nothing. Every 50 requests the proxy looks at how often a local decision was
wrong (the next turn repeated the same goal, or the turn escalated straight
away). A failure rate above 10% tightens the threshold so fewer borderline
turns stay local. State is a small JSON file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from compression import estimate_tokens, message_text

log = logging.getLogger("grok_proxy.routing")

KEYWORDS = ("refactor", "architecture", "migrate", "multi-file", "multifile", "multi file")
_ERROR_RE = re.compile(r"(?i)\b(traceback|exception|error:|exit code\s*[1-9]|panic)\b")
_SIMPLE_BASH_RE = re.compile(
    r"(?i)^\s*(?:please\s+)?(?:run\s+)?(ls|pwd|whoami|git status|df -h|free -h|ps|uptime|echo)\b"
)
_FORMAT_RE = re.compile(r"(?i)\b(format|prettier|black|gofmt|rustfmt)\b")
_MULTIFILE_RE = re.compile(r"(?i)\b(multi-file|multifile|across files|every file|all files)\b")

WINDOW = 50
TIGHTEN_STEP = 0.05
MIN_THRESHOLD = 0.15


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def goal_text(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            return message_text(message)
    if messages:
        return message_text(messages[-1])
    return ""


def latest_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message_text(message)
    return ""


def _goal_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())[:500]
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _message_blob(messages: list[dict[str, Any]], limit: int = 8) -> str:
    parts: list[str] = []
    for message in messages[-limit:]:
        parts.append(message_text(message))
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            parts.append(str(fn.get("name") or ""))
            parts.append(str(fn.get("arguments") or ""))
    return "\n".join(parts)


@dataclass
class RouteDecision:
    route: str
    score: float
    threshold: float
    reasons: dict[str, float] = field(default_factory=dict)
    force_reason: str = ""

    @property
    def label(self) -> str:
        return self.route.upper()


def score_request(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    est_tokens: int,
) -> tuple[float, dict[str, float]]:
    votes: dict[str, float] = {}
    count = len(messages)
    if count >= 16:
        votes["message_count"] = 1.0
    elif count >= 10:
        votes["message_count"] = 0.6
    elif count >= 6:
        votes["message_count"] = 0.2
    else:
        votes["message_count"] = 0.0

    if est_tokens >= 8000:
        votes["token_count"] = 1.0
    elif est_tokens >= 2000:
        votes["token_count"] = 0.55
    else:
        votes["token_count"] = 0.0

    tool_count = len(tools or [])
    if tool_count >= 6:
        votes["tool_count"] = 0.8
    elif tool_count >= 3:
        votes["tool_count"] = 0.35
    else:
        votes["tool_count"] = 0.0

    blob = _message_blob(messages)
    votes["error_signature"] = 1.0 if _ERROR_RE.search(blob) else 0.0
    user = latest_user_text(messages).lower()
    votes["keywords"] = 1.0 if any(word in user for word in KEYWORDS) or _MULTIFILE_RE.search(user) else 0.0

    score = (
        0.10 * votes["message_count"]
        + 0.50 * votes["token_count"]
        + 0.10 * votes["tool_count"]
        + 0.55 * votes["error_signature"]
        + 0.55 * votes["keywords"]
    )

    # Positive local evidence pulls the score down. These turns are the ones
    # that still cost $3/M output on Ergo for almost no benefit.
    if est_tokens < 2000 and votes["error_signature"] == 0.0 and votes["keywords"] == 0.0:
        score -= 0.25
        votes["small_context"] = -0.25
    if _SIMPLE_BASH_RE.search(user) and est_tokens < 2000 and votes["error_signature"] == 0.0:
        score -= 0.35
        votes["simple_bash"] = -0.35
    if (
        _FORMAT_RE.search(user)
        and not _MULTIFILE_RE.search(user)
        and votes["error_signature"] == 0.0
        and est_tokens < 4000
    ):
        score -= 0.30
        votes["single_file_format"] = -0.30

    score = max(0.0, min(1.0, score))
    return score, votes


class RoutingState:
    def __init__(self, path: Path, threshold: float) -> None:
        self.path = path
        self.threshold = threshold
        self.base_threshold = threshold
        self.seen = 0
        self.failures_in_window = 0
        self.recent: list[dict[str, Any]] = []
        self.failure_rate = 0.0
        self.adjustments = 0
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("routing state at %s is unreadable; starting fresh", self.path)
            return
        if not isinstance(raw, dict):
            return
        stored = raw.get("threshold")
        if isinstance(stored, (int, float)):
            self.threshold = max(MIN_THRESHOLD, min(1.0, float(stored)))
        self.seen = int(raw.get("seen") or 0)
        self.failures_in_window = int(raw.get("failures_in_window") or 0)
        self.failure_rate = float(raw.get("failure_rate") or 0.0)
        self.adjustments = int(raw.get("adjustments") or 0)
        recent = raw.get("recent")
        if isinstance(recent, list):
            self.recent = [item for item in recent if isinstance(item, dict)][-8:]

    def save(self) -> None:
        _atomic_write(
            self.path,
            {
                "adjustments": self.adjustments,
                "base_threshold": self.base_threshold,
                "failure_rate": self.failure_rate,
                "failures_in_window": self.failures_in_window,
                "recent": self.recent[-8:],
                "seen": self.seen,
                "threshold": self.threshold,
            },
        )

    def decide(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        est_tokens: int,
    ) -> RouteDecision:
        score, votes = score_request(messages, tools, est_tokens)
        route = "ergo" if score >= self.threshold else "local"
        return RouteDecision(route=route, score=score, threshold=self.threshold, reasons=votes)

    def observe(self, messages: list[dict[str, Any]], route: str, escalated: bool) -> bool:
        """Record the outcome of a turn. Returns True when this turn was a local failure."""

        digest = _goal_hash(goal_text(messages))
        failed = False
        if self.recent:
            prev = self.recent[-1]
            if prev.get("route") == "local" and prev.get("goal") == digest:
                failed = True
        if escalated or (route == "local" and escalated):
            failed = True
        if escalated:
            failed = True
        if failed:
            self.failures_in_window += 1
        self.recent.append({"goal": digest, "route": "fallback" if escalated else route, "escalated": escalated})
        self.recent = self.recent[-8:]
        self.seen += 1
        if self.seen % WINDOW == 0:
            self.failure_rate = self.failures_in_window / WINDOW
            if self.failure_rate > 0.10:
                previous = self.threshold
                self.threshold = max(MIN_THRESHOLD, round(self.threshold - TIGHTEN_STEP, 4))
                self.adjustments += 1
                log.warning(
                    "local routing failure rate %.1f%% over %d requests; "
                    "tightening threshold %.2f -> %.2f",
                    self.failure_rate * 100,
                    WINDOW,
                    previous,
                    self.threshold,
                )
            else:
                log.info(
                    "local routing failure rate %.1f%% over %d requests; threshold stays %.2f",
                    self.failure_rate * 100,
                    WINDOW,
                    self.threshold,
                )
            self.failures_in_window = 0
        self.save()
        return failed

    def reset(self) -> None:
        self.threshold = self.base_threshold
        self.seen = 0
        self.failures_in_window = 0
        self.recent = []
        self.failure_rate = 0.0
        self.adjustments = 0
        self.save()
