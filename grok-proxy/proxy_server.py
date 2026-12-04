"""OpenAI-compatible router: local Ollama for cheap turns, Amazon Ergo otherwise.

Lifecycle of ``POST /v1/chat/completions``:

1. Canonicalize the system+tools prefix and log its SHA-256.
2. Score the turn. ``FORCE_ERGO``, the savings budget, an explicit
   force-local flag, and the off-peak queue can override the score.
3. On a local turn, compress oversized tool outputs and compact history.
4. If that turn declared tools, call Ollama with ``stream=false``, validate,
   repair, and retry once at temperature 0. Only a valid message is turned
   into SSE. The client never sees a partial tool call.
5. Ergo timeout or HTTP 429 is retried once with jitter, then the local
   model gets an aggressively trimmed prompt.
6. One summary line is logged and the Prometheus counters move.

Client disconnects cancel the upstream read.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict

import metrics as metrics_mod
from cache_guard import PrefixGuard, canonical_json, prepare_outbound_tools, strip_volatile_keys
from compression import compress_messages, estimate_tokens
from config import estimate_vram, load_config, log_vram_estimate
from fallback import (
    ContextOverflow,
    CostTracker,
    UpstreamFailure,
    both_failed_body,
    context_overflow_body,
    is_offpeak,
    jitter_seconds,
    offpeak_label,
    savings_usd,
    should_retry_ergo,
)
from history import compact_history, estimate_message_tokens
from routing import RoutingState
from toolcall import content_text, openai_completion, resolve_local_tool_turn, synthesize_sse

log = logging.getLogger("grok_proxy")

CFG = load_config()
VRAM = estimate_vram(CFG)
log_vram_estimate(VRAM)

ROUTING = RoutingState(CFG.state_dir / "routing_state.json", CFG.routing_score_threshold)
PREFIXES = PrefixGuard(CFG.state_dir / "prefix_cache.json")
COSTS = CostTracker(CFG.state_dir / "cost_state.json", CFG.cost_budget_usd)
metrics_mod.set_cost_saved(COSTS.saved_usd)


class ChatIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stream: bool = False
    temperature: float | None = None
    parallel_tool_calls: bool | None = None


class ToolEscalation(UpstreamFailure):
    """Local tool call stayed invalid and the turn should move to Ergo."""


def _configure_logging() -> None:
    level = getattr(logging, CFG.log_level, logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    timeout = httpx.Timeout(connect=10.0, read=CFG.local_timeout_seconds, write=30.0, pool=10.0)
    app.state.http = httpx.AsyncClient(timeout=timeout)
    try:
        yield
    finally:
        await app.state.http.aclose()


app = FastAPI(title="Grok Proxy", version="1.0.0", lifespan=_lifespan)


def _header_true(request: Request, name: str) -> bool:
    return request.headers.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _budget_forces_local() -> bool:
    return COSTS.exhausted and not CFG.force_ergo


def _estimate_messages(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    return estimate_message_tokens(messages) + estimate_tokens(canonical_json(tools or []))


def _completion_tokens(message: dict[str, Any]) -> int:
    total = estimate_tokens(content_text(message))
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += estimate_tokens(str(fn.get("name") or ""))
        total += estimate_tokens(str(fn.get("arguments") or ""))
    return total


def _usage(prompt_tokens: int, completion_tokens: int, cached: int = 0) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
        usage["prompt_cache_hit_tokens"] = cached
        usage["prompt_cache_miss_tokens"] = max(0, prompt_tokens - cached)
    return usage


def _extract_cache(usage: dict[str, Any] | None, prompt_tokens: int) -> tuple[int, int]:
    if not isinstance(usage, dict):
        return 0, prompt_tokens
    hit = usage.get("prompt_cache_hit_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    if hit is None:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            hit = details.get("cached_tokens")
    if hit is None and usage.get("cache_read_input_tokens") is not None:
        hit = usage.get("cache_read_input_tokens")
    hit_i = int(hit or 0)
    if miss is None:
        reported = int(usage.get("prompt_tokens") or prompt_tokens)
        miss_i = max(0, reported - hit_i)
    else:
        miss_i = int(miss)
    return hit_i, miss_i


def _message_from_upstream(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices") or []
    if not choices:
        return {"role": "assistant", "content": ""}
    message = dict(choices[0].get("message") or {})
    message.setdefault("role", "assistant")
    return message


def _local_body(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    stream: bool,
    temperature: float | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": CFG.local_model_id,
        "messages": messages,
        "stream": stream,
        "keep_alive": CFG.local_keep_alive,
        "options": {
            "num_ctx": CFG.local_num_ctx,
            "num_gpu": CFG.local_num_gpu,
            "temperature": 0 if temperature is None else temperature,
        },
    }
    outbound = prepare_outbound_tools(tools)
    if outbound:
        body["tools"] = outbound
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    return body


def _ergo_body(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    stream: bool,
    temperature: float | None,
    parallel_tool_calls: bool | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": CFG.ergo_model_id,
        "messages": messages,
        "stream": stream,
    }
    if temperature is not None:
        body["temperature"] = temperature
    outbound = prepare_outbound_tools(tools)
    if outbound:
        body["tools"] = outbound
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        body["parallel_tool_calls"] = parallel_tool_calls
    return body


def _ergo_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if CFG.ergo_api_key:
        headers["Authorization"] = f"Bearer {CFG.ergo_api_key}"
    return headers


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> httpx.Response:
    return await client.post(
        url,
        content=canonical_json(body).encode("utf-8"),
        headers=headers,
        timeout=httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=10.0),
    )


async def _ollama_complete(
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    temperature: float | None,
    timeout: float,
) -> dict[str, Any]:
    body = _local_body(messages, tools, tool_choice, stream=False, temperature=temperature)
    try:
        response = await post_json(
            client,
            f"{CFG.local_api_base}/chat/completions",
            body,
            {"Content-Type": "application/json"},
            timeout,
        )
    except httpx.TimeoutException as exc:
        raise UpstreamFailure("local", f"timeout after {timeout:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise UpstreamFailure("local", str(exc)) from exc
    if response.status_code >= 400:
        raise UpstreamFailure("local", response.text[:500], response.status_code)
    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise UpstreamFailure("local", "response was not JSON") from exc
    return _message_from_upstream(payload)


async def _compress_via_local(
    client: httpx.AsyncClient, messages: list[dict[str, Any]], temperature: float
) -> str:
    message = await _ollama_complete(
        client,
        messages,
        tools=None,
        tool_choice=None,
        temperature=temperature,
        timeout=CFG.local_compression_timeout_seconds,
    )
    return content_text(message)


async def _prepare_local_messages(
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    aggressive: bool,
) -> list[dict[str, Any]]:
    async def complete(prompt_messages: list[dict[str, Any]], temperature: float) -> str:
        return await _compress_via_local(client, prompt_messages, temperature)

    compressed, events = await compress_messages(messages, complete)
    metrics_mod.record_tokens_saved("tool_compression", sum(event.tokens_saved for event in events))
    compacted, history_saved = compact_history(compressed, CFG.local_num_ctx, aggressive=aggressive)
    metrics_mod.record_tokens_saved("history_compaction", history_saved)
    return compacted


def _fit_or_raise(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    tokens = _estimate_messages(messages, tools)
    if tokens > CFG.local_num_ctx:
        raise ContextOverflow(
            f"local context is {tokens} tokens after compression and the "
            f"LOCAL_NUM_CTX window is {CFG.local_num_ctx}."
        )
    return tokens


async def _call_ergo_once(client: httpx.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
    if not CFG.ergo_api_base or not CFG.ergo_api_key:
        raise UpstreamFailure("ergo", "ERGO_API_BASE or ERGO_API_KEY is unset", 401)
    try:
        response = await post_json(
            client,
            f"{CFG.ergo_api_base}/chat/completions",
            body,
            _ergo_headers(),
            CFG.ergo_timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise UpstreamFailure("ergo", f"timeout after {CFG.ergo_timeout_seconds:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise UpstreamFailure("ergo", str(exc)) from exc
    if response.status_code >= 400:
        raise UpstreamFailure("ergo", response.text[:500], response.status_code)
    try:
        return response.json()
    except json.JSONDecodeError as exc:
        raise UpstreamFailure("ergo", "response was not JSON") from exc


async def _call_ergo_with_retry(client: httpx.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
    try:
        return await _call_ergo_once(client, body)
    except UpstreamFailure as first:
        timed_out = first.status is None and "timeout" in first.reason
        if not should_retry_ergo(first.status, timed_out):
            raise
        delay = jitter_seconds()
        log.warning("ergo %s; retrying once in %.2fs", first.reason, delay)
        await asyncio.sleep(delay)
        return await _call_ergo_once(client, body)


def _summary(
    route_label: str,
    orig_tokens: int,
    comp_tokens: int,
    cache_hit: int,
    cache_miss: int,
    tool_calls: int,
    repaired: int,
    escalated: int,
) -> str:
    return (
        f"[{route_label}] | orig_tokens={orig_tokens} | comp_tokens={comp_tokens} | "
        f"saved={max(0, orig_tokens - comp_tokens)} | cache_hit={cache_hit} cache_miss={cache_miss} | "
        f"tool_calls={tool_calls} repaired={repaired} escalated={escalated} | "
        f"cum_saved_usd={COSTS.saved_usd:.6f}"
    )


def _account(
    metric_route: str,
    savings_route: str,
    route_label: str,
    orig_tokens: int,
    comp_tokens: int,
    output_tokens: int,
    cache_hit: int,
    cache_miss: int,
    tool_calls: int,
    repaired: int,
    escalated: int,
) -> None:
    COSTS.add(savings_usd(savings_route, orig_tokens, comp_tokens, output_tokens, cache_hit))
    metrics_mod.set_cost_saved(COSTS.saved_usd)
    metrics_mod.record_cache_tokens(CFG.state_dir, cache_hit, cache_miss)
    metrics_mod.record_request(metric_route)
    log.info(
        _summary(
            route_label,
            orig_tokens,
            comp_tokens,
            cache_hit,
            cache_miss,
            tool_calls,
            repaired,
            escalated,
        )
    )


async def _serve_local(
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    temperature: float | None,
    aggressive: bool,
    force_local: bool,
) -> tuple[dict[str, Any], int, int, int]:
    """Return ``(message, comp_tokens, tool_call_count, repaired)``.

    Raises :class:`ToolEscalation` when a tool call cannot be repaired and
    escalation is allowed. ``repaired`` is 1 when the result was repaired or
    retried.
    """

    prepared = await _prepare_local_messages(client, messages, aggressive)
    comp_tokens = _fit_or_raise(prepared, tools)
    if not tools:
        message = await _ollama_complete(
            client, prepared, None, None, temperature, CFG.local_timeout_seconds
        )
        return message, comp_tokens, 0, 0

    raw = await _ollama_complete(
        client,
        prepared,
        tools,
        tool_choice,
        0.0 if temperature is None else temperature,
        CFG.local_timeout_seconds,
    )

    async def retry(retry_messages: list[dict[str, Any]], retry_temperature: float) -> dict[str, Any]:
        return await _ollama_complete(
            client,
            retry_messages,
            tools,
            tool_choice,
            retry_temperature,
            CFG.local_timeout_seconds,
        )

    resolved = await resolve_local_tool_turn(
        raw,
        tools,
        tool_choice,
        prepared,
        retry,
        CFG.toolcall_max_repair_attempts,
        CFG.toolcall_escalate_on_fail and not force_local,
    )
    metrics_mod.record_tool_result(resolved.result)
    repaired = 1 if resolved.result in {"repaired", "retried"} else 0
    if resolved.escalated:
        raise ToolEscalation("local", "tool call could not be repaired")
    if not resolved.ok:
        raise UpstreamFailure("local", "tool call invalid after repair: " + "; ".join(resolved.errors))
    return resolved.message, comp_tokens, len(resolved.tool_calls), repaired


def _respond(
    request_model: str,
    message: dict[str, Any],
    usage: dict[str, Any],
    want_stream: bool,
    metric_route: str,
    upstream_model: str,
    prefix_hash: str,
    request: Request,
) -> Response:
    completion = openai_completion(message, request_model, usage)
    headers = {
        "X-Proxy-Route": metric_route,
        "X-Proxy-Prefix-Sha256": prefix_hash,
        "X-Proxy-Upstream-Model": upstream_model,
    }
    if not want_stream:
        return JSONResponse(completion, headers=headers)

    lines = synthesize_sse(message, request_model, usage)

    async def gen() -> AsyncIterator[str]:
        for line in lines:
            if await request.is_disconnected():
                log.info("client disconnected during synthesized stream")
                break
            yield line

    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)


async def _stream_upstream(
    request: Request,
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> AsyncIterator[str]:
    timeout_cfg = httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=10.0)
    async with client.stream(
        "POST",
        url,
        content=canonical_json(body).encode("utf-8"),
        headers=headers,
        timeout=timeout_cfg,
    ) as response:
        if response.status_code >= 400:
            raw = await response.aread()
            text = raw.decode("utf-8", errors="replace")[:500]
            upstream = "ergo" if "chat/completions" in url and CFG.ergo_api_base and url.startswith(CFG.ergo_api_base) else "local"
            raise UpstreamFailure(upstream, text, response.status_code)
        async for line in response.aiter_lines():
            if await request.is_disconnected():
                log.info("client disconnected; closing upstream stream")
                break
            yield (line + "\n") if line else "\n"


def _sniff_usage(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if not data or data == "[DONE]":
        return None
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return None
    usage = payload.get("usage")
    return usage if isinstance(usage, dict) else None


def _approx_delta_tokens(line: str) -> int:
    if _sniff_usage(line):
        return 0
    if not line.startswith("data:"):
        return 0
    data = line[len("data:") :].strip()
    if not data or data == "[DONE]":
        return 0
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return 0
    choices = payload.get("choices") or [{}]
    delta = choices[0].get("delta") or {}
    text = delta.get("content") or ""
    return estimate_tokens(text) if isinstance(text, str) and text else 0


def _client_error(exc: UpstreamFailure) -> bool:
    return exc.status is not None and 400 <= exc.status < 500 and exc.status not in {408, 429}


@app.get("/health")
async def health() -> dict[str, Any]:
    ollama = "unknown"
    client: httpx.AsyncClient | None = getattr(app.state, "http", None)
    if client is not None:
        root = CFG.local_api_base[: -len("/v1")] if CFG.local_api_base.endswith("/v1") else CFG.local_api_base
        try:
            response = await client.get(f"{root}/api/tags", timeout=1.5)
            ollama = "up" if response.status_code == 200 else "down"
        except httpx.HTTPError:
            ollama = "down"
    return {
        "status": "ok",
        "ollama": ollama,
        "local_model": CFG.local_model_id,
        "ergo_model": CFG.ergo_model_id,
        "ergo_configured": bool(CFG.ergo_api_base and CFG.ergo_api_key),
        "vram_estimate_gb": round(VRAM.total_gb, 3),
        "vram_within_budget": VRAM.within_budget,
        "vram_headroom_gb": round(VRAM.headroom_gb, 3),
        "force_local_budget": _budget_forces_local(),
        "routing_threshold": ROUTING.threshold,
        "offpeak": is_offpeak(),
        "cum_saved_usd": round(COSTS.saved_usd, 6),
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    now = int(time.time())
    rows = [
        ("grok-proxy", "grok-proxy"),
        (CFG.local_model_id, "ollama"),
        (CFG.ergo_model_id, "amazon-ergo"),
    ]
    data = []
    seen: set[str] = set()
    for model_id, owner in rows:
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        data.append({"id": model_id, "object": "model", "created": now, "owned_by": owner})
    return {"object": "list", "data": data}


@app.get("/metrics")
async def metrics_endpoint() -> Response:
    return Response(content=metrics_mod.render(), media_type=metrics_mod.content_type())


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    try:
        raw_payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": {"message": "invalid JSON", "type": "invalid_request"}}, status_code=400)
    try:
        incoming = ChatIn.model_validate(raw_payload)
    except Exception as exc:  # noqa: BLE001 — pydantic text is the client error
        return JSONResponse({"error": {"message": str(exc), "type": "invalid_request"}}, status_code=400)

    client: httpx.AsyncClient = request.app.state.http
    messages = strip_volatile_keys(list(incoming.messages))
    tools = incoming.tools
    prefix_hash, _drifted, _diff = PREFIXES.observe(messages, tools)
    metrics_mod.set_prefix_hash(prefix_hash)
    orig_tokens = _estimate_messages(messages, tools)
    decision = ROUTING.decide(messages, tools, orig_tokens)
    force_local = _header_true(request, "x-proxy-force-local") or bool(raw_payload.get("force_local"))
    if CFG.force_ergo and not force_local:
        decision.route = "ergo"
        decision.force_reason = "FORCE_ERGO"
    if _budget_forces_local():
        decision.route = "local"
        decision.force_reason = "COST_BUDGET_USD"
        log.warning(
            "COST BUDGET active ($%.4f saved >= $%.4f); forcing local",
            COSTS.saved_usd,
            CFG.cost_budget_usd or 0.0,
        )
    if force_local:
        decision.route = "local"
        decision.force_reason = "force_local"
    if (
        CFG.ergo_offpeak_queue
        and decision.route == "ergo"
        and not is_offpeak()
        and decision.score < 0.85
        and not CFG.force_ergo
    ):
        decision.route = "local"
        log.info(
            "ERGO_OFFPEAK_QUEUE peak=%s; serving local unless it fails. score=%.2f",
            offpeak_label(),
            decision.score,
        )
    else:
        log.info(
            "offpeak_hint=%s queue=%s score=%.2f threshold=%.2f initial_route=%s",
            offpeak_label(),
            CFG.ergo_offpeak_queue,
            decision.score,
            decision.threshold,
            decision.route,
        )

    requested_model = incoming.model or "grok-proxy"
    want_stream = bool(incoming.stream)
    pinned_local = force_local or _budget_forces_local()

    try:
        if decision.route == "local":
            return await _handle_local(
                request,
                client,
                messages,
                tools,
                incoming,
                requested_model,
                want_stream,
                prefix_hash,
                orig_tokens,
                pinned_local,
            )
        return await _handle_ergo(
            request,
            client,
            messages,
            tools,
            incoming,
            requested_model,
            want_stream,
            prefix_hash,
            orig_tokens,
            allow_local_fallback=not CFG.force_ergo,
        )
    except asyncio.CancelledError:
        log.info("request cancelled by client disconnect")
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("unhandled proxy error")
        return JSONResponse({"error": {"message": str(exc), "type": "proxy_error"}}, status_code=500)


async def _handle_local(
    request: Request,
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    incoming: ChatIn,
    requested_model: str,
    want_stream: bool,
    prefix_hash: str,
    orig_tokens: int,
    pinned_local: bool,
) -> Response:
    failures: list[UpstreamFailure] = []
    try:
        if tools or not want_stream:
            message, comp_tokens, tool_calls, repaired = await _serve_local(
                client,
                messages,
                tools,
                incoming.tool_choice,
                incoming.temperature,
                aggressive=False,
                force_local=pinned_local,
            )
            output_tokens = _completion_tokens(message)
            ROUTING.observe(messages, "local", escalated=False)
            _account(
                "local",
                "local",
                "LOCAL",
                orig_tokens,
                comp_tokens,
                output_tokens,
                0,
                0,
                tool_calls,
                repaired,
                0,
            )
            # Tool turns are buffered even when the client asked to stream.
            stream_out = want_stream
            return _respond(
                requested_model,
                message,
                _usage(comp_tokens, output_tokens),
                stream_out,
                "local",
                CFG.local_model_id,
                prefix_hash,
                request,
            )

        prepared = await _prepare_local_messages(client, messages, aggressive=False)
        comp_tokens = _fit_or_raise(prepared, None)

        async def gen_text() -> AsyncIterator[str]:
            output_guess = 0
            try:
                async for line in _stream_upstream(
                    request,
                    client,
                    f"{CFG.local_api_base}/chat/completions",
                    _local_body(prepared, None, None, True, incoming.temperature),
                    {"Content-Type": "application/json"},
                    CFG.local_timeout_seconds,
                ):
                    output_guess += _approx_delta_tokens(line)
                    yield line
            except UpstreamFailure as exc:
                if pinned_local:
                    yield "data: " + json.dumps({"error": exc.reason, "upstream": "local"}) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return
                log.warning("local text stream failed (%s); falling back to ergo", exc.reason)
                try:
                    payload = await _call_ergo_with_retry(
                        client,
                        _ergo_body(
                            messages,
                            None,
                            None,
                            False,
                            incoming.temperature,
                            incoming.parallel_tool_calls,
                        ),
                    )
                except UpstreamFailure as ergo_exc:
                    body = both_failed_body([exc, ergo_exc])
                    yield "data: " + json.dumps(body) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return
                message = _message_from_upstream(payload)
                usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                hit, miss = _extract_cache(usage, orig_tokens)
                output_tokens = int(usage.get("completion_tokens") or _completion_tokens(message))
                prompt_tokens = int(usage.get("prompt_tokens") or orig_tokens)
                ROUTING.observe(messages, "fallback", escalated=False)
                _account(
                    "fallback",
                    "ergo",
                    "FALLBACK",
                    orig_tokens,
                    prompt_tokens,
                    output_tokens,
                    hit,
                    miss,
                    len(message.get("tool_calls") or []),
                    0,
                    0,
                )
                for line in synthesize_sse(message, requested_model, usage or _usage(prompt_tokens, output_tokens, hit)):
                    yield line
                return
            ROUTING.observe(messages, "local", escalated=False)
            _account("local", "local", "LOCAL", orig_tokens, comp_tokens, output_guess, 0, 0, 0, 0, 0)

        return StreamingResponse(
            gen_text(),
            media_type="text/event-stream",
            headers={
                "X-Proxy-Route": "local",
                "X-Proxy-Prefix-Sha256": prefix_hash,
                "X-Proxy-Upstream-Model": CFG.local_model_id,
            },
        )
    except ContextOverflow as exc:
        if pinned_local:
            return JSONResponse(context_overflow_body(exc.detail), status_code=503, headers={"Retry-After": "5"})
        failures.append(UpstreamFailure("local", exc.detail, 503))
        log.warning("local context overflow; trying ergo")
        return await _ergo_or_503(
            request, client, messages, tools, incoming, requested_model, want_stream, prefix_hash, orig_tokens, failures
        )
    except ToolEscalation as exc:
        failures.append(exc)
        ROUTING.observe(messages, "local", escalated=True)
        log.warning("local tool call escalated to ergo")
        return await _ergo_or_503(
            request,
            client,
            messages,
            tools,
            incoming,
            requested_model,
            want_stream,
            prefix_hash,
            orig_tokens,
            failures,
            escalated=1,
        )
    except UpstreamFailure as exc:
        failures.append(exc)
        if pinned_local or _client_error(exc):
            status = 502 if "tool call" in exc.reason else (exc.status or 503)
            if "tool call" in exc.reason:
                ROUTING.observe(messages, "local", escalated=False)
                metrics_mod.record_request("local")
                return JSONResponse({"error": "tool_call_invalid", "detail": exc.reason}, status_code=502)
            return JSONResponse(
                {"error": {"message": exc.reason, "type": "upstream_error", "upstream": "local"}},
                status_code=status if status < 500 else 503,
            )
        log.warning("local failed (%s); falling back to ergo", exc.reason)
        return await _ergo_or_503(
            request, client, messages, tools, incoming, requested_model, want_stream, prefix_hash, orig_tokens, failures
        )


async def _handle_ergo(
    request: Request,
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    incoming: ChatIn,
    requested_model: str,
    want_stream: bool,
    prefix_hash: str,
    orig_tokens: int,
    allow_local_fallback: bool,
) -> Response:
    body = _ergo_body(
        messages,
        tools,
        incoming.tool_choice,
        want_stream,
        incoming.temperature,
        incoming.parallel_tool_calls,
    )
    if want_stream:
        return await _stream_ergo(
            request,
            client,
            messages,
            tools,
            incoming,
            requested_model,
            prefix_hash,
            orig_tokens,
            body,
            allow_local_fallback,
        )
    failures: list[UpstreamFailure] = []
    try:
        payload = await _call_ergo_with_retry(client, {**body, "stream": False})
    except UpstreamFailure as exc:
        failures.append(exc)
        if _client_error(exc) and exc.status not in {408, 429}:
            return JSONResponse(
                {"error": {"message": exc.reason, "type": "upstream_error", "upstream": "ergo"}},
                status_code=exc.status or 502,
            )
        if not allow_local_fallback:
            return JSONResponse(both_failed_body(failures), status_code=503)
        log.warning("ergo failed (%s); local fallback", exc.reason)
        return await _local_fallback_response(
            request, client, messages, tools, incoming, requested_model, want_stream, prefix_hash, orig_tokens, failures
        )
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    message = _message_from_upstream(payload)
    hit, miss = _extract_cache(usage, orig_tokens)
    output_tokens = int(usage.get("completion_tokens") or _completion_tokens(message))
    prompt_tokens = int(usage.get("prompt_tokens") or orig_tokens)
    ROUTING.observe(messages, "ergo", escalated=False)
    _account("ergo", "ergo", "ERGO", orig_tokens, prompt_tokens, output_tokens, hit, miss, len(message.get("tool_calls") or []), 0, 0)
    completion = openai_completion(message, requested_model, usage or _usage(prompt_tokens, output_tokens, hit))
    if usage:
        completion["usage"] = usage
    return JSONResponse(
        completion,
        headers={
            "X-Proxy-Route": "ergo",
            "X-Proxy-Prefix-Sha256": prefix_hash,
            "X-Proxy-Upstream-Model": CFG.ergo_model_id,
        },
    )


async def _stream_ergo(
    request: Request,
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    incoming: ChatIn,
    requested_model: str,
    prefix_hash: str,
    orig_tokens: int,
    body: dict[str, Any],
    allow_local_fallback: bool,
) -> Response:
    async def gen() -> AsyncIterator[str]:
        hit = miss = 0
        output_tokens = 0
        prompt_tokens = orig_tokens
        yielded = False

        async def pump(target: AsyncIterator[str]) -> AsyncIterator[str]:
            nonlocal hit, miss, output_tokens, prompt_tokens, yielded
            async for line in target:
                yielded = True
                usage = _sniff_usage(line)
                if usage:
                    hit, miss = _extract_cache(usage, orig_tokens)
                    output_tokens = int(usage.get("completion_tokens") or output_tokens)
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                else:
                    output_tokens += _approx_delta_tokens(line)
                yield line

        try:
            async for line in pump(
                _stream_upstream(
                    request,
                    client,
                    f"{CFG.ergo_api_base}/chat/completions",
                    body,
                    _ergo_headers(),
                    CFG.ergo_timeout_seconds,
                )
            ):
                yield line
        except UpstreamFailure as exc:
            timed_out = exc.status is None and "timeout" in exc.reason
            if not yielded and should_retry_ergo(exc.status, timed_out):
                delay = jitter_seconds()
                log.warning("ergo stream %s; retrying once in %.2fs", exc.reason, delay)
                await asyncio.sleep(delay)
                try:
                    async for line in pump(
                        _stream_upstream(
                            request,
                            client,
                            f"{CFG.ergo_api_base}/chat/completions",
                            body,
                            _ergo_headers(),
                            CFG.ergo_timeout_seconds,
                        )
                    ):
                        yield line
                except UpstreamFailure as second:
                    exc = second
                else:
                    ROUTING.observe(messages, "ergo", escalated=False)
                    _account("ergo", "ergo", "ERGO", orig_tokens, prompt_tokens, output_tokens, hit, miss, 0, 0, 0)
                    return
            if yielded or not allow_local_fallback or _client_error(exc):
                yield "data: " + json.dumps({"error": {"message": exc.reason, "upstream": "ergo"}}) + "\n\n"
                yield "data: [DONE]\n\n"
                return
            log.warning("ergo stream failed before any byte (%s); local fallback", exc.reason)
            try:
                message, comp_tokens, tool_calls, repaired = await _serve_local(
                    client,
                    messages,
                    tools,
                    incoming.tool_choice,
                    incoming.temperature,
                    aggressive=True,
                    force_local=True,
                )
            except (ContextOverflow, UpstreamFailure, ToolEscalation) as local_exc:
                reason = local_exc.detail if isinstance(local_exc, ContextOverflow) else local_exc.reason
                status = 503 if isinstance(local_exc, ContextOverflow) else local_exc.status
                payload = (
                    context_overflow_body(reason)
                    if isinstance(local_exc, ContextOverflow)
                    else both_failed_body([exc, UpstreamFailure("local", reason, status)])
                )
                yield "data: " + json.dumps(payload) + "\n\n"
                yield "data: [DONE]\n\n"
                return
            output_tokens = _completion_tokens(message)
            ROUTING.observe(messages, "fallback", escalated=False)
            _account(
                "fallback",
                "local",
                "FALLBACK",
                orig_tokens,
                comp_tokens,
                output_tokens,
                0,
                0,
                tool_calls,
                repaired,
                0,
            )
            for line in synthesize_sse(message, requested_model, _usage(comp_tokens, output_tokens)):
                yield line
            return
        ROUTING.observe(messages, "ergo", escalated=False)
        _account("ergo", "ergo", "ERGO", orig_tokens, prompt_tokens, output_tokens, hit, miss, 0, 0, 0)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "X-Proxy-Route": "ergo",
            "X-Proxy-Prefix-Sha256": prefix_hash,
            "X-Proxy-Upstream-Model": CFG.ergo_model_id,
        },
    )


async def _ergo_or_503(
    request: Request,
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    incoming: ChatIn,
    requested_model: str,
    want_stream: bool,
    prefix_hash: str,
    orig_tokens: int,
    failures: list[UpstreamFailure],
    escalated: int = 0,
) -> Response:
    try:
        payload = await _call_ergo_with_retry(
            client,
            _ergo_body(
                messages,
                tools,
                incoming.tool_choice,
                False,
                incoming.temperature,
                incoming.parallel_tool_calls,
            ),
        )
    except UpstreamFailure as exc:
        failures.append(exc)
        return JSONResponse(both_failed_body(failures), status_code=503)
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    message = _message_from_upstream(payload)
    hit, miss = _extract_cache(usage, orig_tokens)
    output_tokens = int(usage.get("completion_tokens") or _completion_tokens(message))
    prompt_tokens = int(usage.get("prompt_tokens") or orig_tokens)
    if escalated == 0:
        ROUTING.observe(messages, "fallback", escalated=False)
    _account(
        "fallback",
        "ergo",
        "FALLBACK",
        orig_tokens,
        prompt_tokens,
        output_tokens,
        hit,
        miss,
        len(message.get("tool_calls") or []),
        0,
        escalated,
    )
    completion = openai_completion(message, requested_model, usage or _usage(prompt_tokens, output_tokens, hit))
    if usage:
        completion["usage"] = usage
    return _respond(
        requested_model,
        message,
        completion["usage"],
        want_stream,
        "fallback",
        CFG.ergo_model_id,
        prefix_hash,
        request,
    )


async def _local_fallback_response(
    request: Request,
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    incoming: ChatIn,
    requested_model: str,
    want_stream: bool,
    prefix_hash: str,
    orig_tokens: int,
    failures: list[UpstreamFailure],
) -> Response:
    try:
        message, comp_tokens, tool_calls, repaired = await _serve_local(
            client,
            messages,
            tools,
            incoming.tool_choice,
            incoming.temperature,
            aggressive=True,
            force_local=True,
        )
    except ContextOverflow as exc:
        return JSONResponse(context_overflow_body(exc.detail), status_code=503, headers={"Retry-After": "5"})
    except (UpstreamFailure, ToolEscalation) as exc:
        reason = exc.reason if isinstance(exc, UpstreamFailure) else str(exc)
        failures.append(UpstreamFailure("local", reason, getattr(exc, "status", None)))
        return JSONResponse(both_failed_body(failures), status_code=503)
    output_tokens = _completion_tokens(message)
    ROUTING.observe(messages, "fallback", escalated=False)
    _account(
        "fallback",
        "local",
        "FALLBACK",
        orig_tokens,
        comp_tokens,
        output_tokens,
        0,
        0,
        tool_calls,
        repaired,
        0,
    )
    return _respond(
        requested_model,
        message,
        _usage(comp_tokens, output_tokens),
        want_stream,
        "fallback",
        CFG.local_model_id,
        prefix_hash,
        request,
    )


def main() -> None:
    _configure_logging()
    import uvicorn

    uvicorn.run("proxy_server:app", host=CFG.proxy_host, port=CFG.proxy_port, log_level=CFG.log_level.lower())


if __name__ == "__main__":
    main()
