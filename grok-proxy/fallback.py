"""Fallback ladder, off-peak hint, and the cumulative savings budget.

Ergo is the primary route when the heuristic says so. A timeout or HTTP 429
is retried once with jitter and then handed to the local model, which has
already had its history collapsed to the system prompt plus the last two
messages. If that still does not fit ``LOCAL_NUM_CTX`` the client gets
HTTP 503 ``context_overflow_local``.

``COST_BUDGET_USD`` is a savings target, not a spend cap. Once cumulative
estimated savings reach it, later turns are forced local and a warning is
logged on every one of them.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config import (
    PRICE_CACHED_INPUT_PER_MTOK,
    PRICE_INPUT_PER_MTOK,
    PRICE_OUTPUT_PER_MTOK,
)

log = logging.getLogger("grok_proxy.fallback")

# DeepSeek-style off-peak window, UTC. Peak is 00:30 inclusive through 16:30 exclusive.
OFFPEAK_START_MINUTES = 16 * 60 + 30
OFFPEAK_END_MINUTES = 30


class ContextOverflow(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class UpstreamFailure(Exception):
    def __init__(self, upstream: str, reason: str, status: int | None = None) -> None:
        super().__init__(f"{upstream}: {reason}")
        self.upstream = upstream
        self.reason = reason
        self.status = status


@dataclass
class LadderOutcome:
    route: str
    fatal: bool = False
    status_code: int = 200
    detail: str = ""
    retry_after: int | None = None


def is_offpeak(now: datetime | None = None) -> bool:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    minutes = current.astimezone(timezone.utc).hour * 60 + current.minute
    return minutes >= OFFPEAK_START_MINUTES or minutes < OFFPEAK_END_MINUTES


def offpeak_label(now: datetime | None = None) -> str:
    return "offpeak" if is_offpeak(now) else "peak"


def jitter_seconds() -> float:
    # Short on purpose: the retry is there to ride out a 429, not to add latency.
    return random.uniform(0.15, 0.45) + random.uniform(0.0, 0.25)


def should_retry_ergo(status: int | None, timed_out: bool) -> bool:
    if timed_out:
        return True
    return status == 429


def context_overflow_body(detail: str) -> dict[str, str]:
    return {"error": "context_overflow_local", "detail": detail}


def both_failed_body(failures: list[UpstreamFailure]) -> dict:
    return {
        "error": "upstreams_unavailable",
        "detail": "Both Ergo and the local model failed.",
        "upstreams": [
            {"name": item.upstream, "reason": item.reason, "status": item.status}
            for item in failures
        ],
    }


def naive_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (
        max(0, input_tokens) * PRICE_INPUT_PER_MTOK
        + max(0, output_tokens) * PRICE_OUTPUT_PER_MTOK
    ) / 1_000_000


def ergo_cost_usd(input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    cached = max(0, min(cached_tokens, input_tokens))
    uncached = max(0, input_tokens - cached)
    return (
        uncached * PRICE_INPUT_PER_MTOK
        + cached * PRICE_CACHED_INPUT_PER_MTOK
        + max(0, output_tokens) * PRICE_OUTPUT_PER_MTOK
    ) / 1_000_000


def savings_usd(
    route: str,
    orig_tokens: int,
    comp_tokens: int,
    output_tokens: int,
    cached_tokens: int,
) -> float:
    """USD not spent versus sending the original prompt to Ergo with no cache.

    A local turn saves the entire naive cost. An Ergo turn saves the cache
    discount plus whatever compression removed from the input.
    """

    baseline = naive_cost_usd(orig_tokens, output_tokens)
    if route == "local":
        return baseline
    paid = ergo_cost_usd(comp_tokens, cached_tokens, output_tokens)
    return max(0.0, baseline - paid)


def per_iteration_costs(
    prefix_tokens: int = 40_000,
    new_tokens: int = 3_000,
    output_tokens: int = 2_000,
    compressed_new_tokens: int = 1_200,
    turns: int = 12,
    local_turns: int = 8,
) -> dict[str, float]:
    """Worked example used by the README and the savings desk.

    Each iteration sends a stable prefix plus new tokens and receives
    ``output_tokens`` (Ergo always reasons, so this is not free). Scenario
    (c) routes ``local_turns`` of ``turns`` to the local model at $0 and
    compresses the new-token portion on the Ergo turns. The one-time cache
    write is reported separately and is not inside the per-iteration figure.
    """

    uncached = naive_cost_usd(prefix_tokens + new_tokens, output_tokens)
    cached = ergo_cost_usd(prefix_tokens + new_tokens, prefix_tokens, output_tokens)
    ergo_turns = max(0, turns - local_turns)
    mixed_turn = ergo_cost_usd(
        prefix_tokens + compressed_new_tokens,
        prefix_tokens,
        output_tokens,
    )
    mixed = (ergo_turns * mixed_turn) / turns if turns else 0.0
    write = prefix_tokens * 1.25 / 1_000_000

    def saved(cost: float) -> float:
        if uncached <= 0:
            return 0.0
        return (uncached - cost) / uncached * 100

    return {
        "a_no_cache": uncached,
        "b_prefix_cache": cached,
        "c_cache_compress_local": mixed,
        "saved_b_pct": saved(cached),
        "saved_c_pct": saved(mixed),
        "cache_write_once": write,
        "session_a": uncached * turns,
        "session_b": cached * turns,
        "session_c": mixed * turns,
        "ergo_turn_c": mixed_turn,
    }


class CostTracker:
    def __init__(self, path: Path, budget_usd: float | None) -> None:
        self.path = path
        self.budget_usd = budget_usd
        self.saved_usd = 0.0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, dict):
            self.saved_usd = float(raw.get("saved_usd") or 0.0)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "budget_usd": self.budget_usd,
                    "exhausted": self.exhausted,
                    "saved_usd": round(self.saved_usd, 8),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    @property
    def exhausted(self) -> bool:
        return self.budget_usd is not None and self.saved_usd >= self.budget_usd

    def add(self, amount: float) -> None:
        if amount <= 0:
            self._save()
            return
        self.saved_usd += amount
        if self.exhausted:
            log.warning(
                "COST BUDGET REACHED: cumulative estimated savings $%.4f >= budget $%.4f. "
                "Subsequent requests are forced local. Set FORCE_ERGO=true to override.",
                self.saved_usd,
                self.budget_usd if self.budget_usd is not None else 0.0,
            )
        self._save()
