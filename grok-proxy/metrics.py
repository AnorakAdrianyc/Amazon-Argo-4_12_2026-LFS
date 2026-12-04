"""Prometheus metrics and the rolling 7-day cache-hit warning.

Counters live on a private registry so tests and reloads do not collide with
the process-global default registry.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Info,
    generate_latest,
)

log = logging.getLogger("grok_proxy.metrics")

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "proxy_requests_total",
    "Chat completion requests by the route that actually served them.",
    ["route"],
    registry=REGISTRY,
)
TOKENS_SAVED = Counter(
    "proxy_tokens_saved_total",
    "Input tokens removed before a model call, by pipeline stage.",
    ["stage"],
    registry=REGISTRY,
)
PREFIX_HASH = Gauge(
    "proxy_cache_prefix_hash",
    "First 8 hex digits of the canonical system+tools prefix, as an integer.",
    registry=REGISTRY,
)
PREFIX_INFO = Info(
    "proxy_cache_prefix",
    "Full SHA-256 of the canonical system+tools prefix.",
    registry=REGISTRY,
)
ROUTING_FAILURES = Counter(
    "proxy_local_routing_failure_total",
    "Local routes whose next turn repeated the goal, or that escalated immediately.",
    registry=REGISTRY,
)
TOOL_REPAIR = Counter(
    "proxy_toolcall_repair_total",
    "Outcome of the local tool-call validator.",
    ["result"],
    registry=REGISTRY,
)
CACHE_HIT_TOKENS = Counter(
    "proxy_prompt_cache_hit_tokens_total",
    "Prompt tokens Ergo reported as cache hits.",
    registry=REGISTRY,
)
CACHE_MISS_TOKENS = Counter(
    "proxy_prompt_cache_miss_tokens_total",
    "Prompt tokens Ergo reported (or we inferred) as cache misses.",
    registry=REGISTRY,
)
COST_SAVED = Gauge(
    "proxy_cost_saved_usd",
    "Cumulative estimated USD saved versus a naive uncached Ergo call.",
    registry=REGISTRY,
)

TOOL_RESULTS = ("ok", "repaired", "retried", "escalated", "failed")
ROUTES = ("local", "ergo", "fallback")
TOKEN_STAGES = ("tool_compression", "history_compaction")


def render() -> bytes:
    return generate_latest(REGISTRY)


def content_type() -> str:
    return CONTENT_TYPE_LATEST


def record_request(route: str) -> None:
    if route not in ROUTES:
        route = "fallback"
    REQUESTS.labels(route=route).inc()


def record_tokens_saved(stage: str, tokens: int) -> None:
    if tokens <= 0 or stage not in TOKEN_STAGES:
        return
    TOKENS_SAVED.labels(stage=stage).inc(tokens)


def set_prefix_hash(hex_digest: str) -> None:
    prefix = hex_digest[:8] or "0"
    PREFIX_HASH.set(int(prefix, 16))
    PREFIX_INFO.info({"sha256": hex_digest})


def record_routing_failure() -> None:
    ROUTING_FAILURES.inc()


def record_tool_result(result: str) -> None:
    if result not in TOOL_RESULTS:
        result = "failed"
    TOOL_REPAIR.labels(result=result).inc()


def set_cost_saved(usd: float) -> None:
    COST_SAVED.set(usd)


def _day_key(now: datetime) -> str:
    return now.astimezone(timezone.utc).date().isoformat()


def _load_days(path: Path) -> dict[str, dict[str, int]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    days = raw.get("days") if isinstance(raw, dict) else None
    if not isinstance(days, dict):
        return {}
    clean: dict[str, dict[str, int]] = {}
    for key, value in days.items():
        if isinstance(value, dict):
            clean[str(key)] = {
                "hit": int(value.get("hit") or 0),
                "miss": int(value.get("miss") or 0),
            }
    return clean


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _rate(days: dict[str, dict[str, int]], start, end) -> float | None:
    hit = 0
    miss = 0
    cursor = start
    while cursor <= end:
        bucket = days.get(cursor.isoformat())
        if bucket:
            hit += bucket["hit"]
            miss += bucket["miss"]
        cursor += timedelta(days=1)
    total = hit + miss
    if total <= 0:
        return None
    return hit / total


def record_cache_tokens(state_dir: Path, hit: int, miss: int, now: datetime | None = None) -> None:
    """Add today's cache counters and warn if the 7-day hit rate fell more than 20%."""

    hit = max(0, int(hit))
    miss = max(0, int(miss))
    if hit:
        CACHE_HIT_TOKENS.inc(hit)
    if miss:
        CACHE_MISS_TOKENS.inc(miss)
    now = now or datetime.now(timezone.utc)
    path = state_dir / "cache_weekly.json"
    days = _load_days(path)
    key = _day_key(now)
    bucket = days.setdefault(key, {"hit": 0, "miss": 0})
    bucket["hit"] += hit
    bucket["miss"] += miss
    today = now.astimezone(timezone.utc).date()
    # Keep a little over two weeks so the previous window is still available.
    cutoff = (today - timedelta(days=21)).isoformat()
    days = {k: v for k, v in days.items() if k >= cutoff}
    recent = _rate(days, today - timedelta(days=6), today)
    previous = _rate(days, today - timedelta(days=13), today - timedelta(days=7))
    warned = False
    if recent is not None and previous is not None and previous > 0:
        drop = (previous - recent) / previous
        if drop > 0.20:
            warned = True
            log.warning(
                "weekly cache-hit rate dropped %.1f%% (previous 7d %.1f%% -> recent 7d %.1f%%). "
                "A drifting system prompt or tools JSON is the usual cause. "
                "Check the prefix SHA-256 warning.",
                drop * 100,
                previous * 100,
                recent * 100,
            )
    _atomic_write(
        path,
        {
            "days": days,
            "recent_7d_hit_rate": recent,
            "previous_7d_hit_rate": previous,
            "warned": warned,
        },
    )
