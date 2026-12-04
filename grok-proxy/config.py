"""Environment-backed proxy configuration and the VRAM budget estimate.

The KV-cache formula used at startup is the operator-facing one documented in
the README:

    kv_cache_bytes = num_layers * 2 * num_ctx * num_kv_heads * head_dim * bytes_per_element

`2` is the pair of K and V tensors. ``LOCAL_KV_CACHE_TYPE=q8_0`` stores one
byte per element and therefore halves the cache versus ``f16``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

log = logging.getLogger("grok_proxy.config")

# Amazon Ergo-1.0, Global cross-Region inference, Standard tier.
# Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
PRICE_INPUT_PER_MTOK = 1.00
PRICE_CACHED_INPUT_PER_MTOK = 0.03
PRICE_OUTPUT_PER_MTOK = 3.00
PRICE_CACHE_WRITE_PER_MTOK = 1.25

VRAM_BUDGET_GB = 4.0
RUNTIME_OVERHEAD_GB = 0.5
HEADROOM_TARGET_GB = 1.0
GIB = 1024 ** 3

# Element width. q8_0 is half of f16; that is the whole point of the default.
KV_ELEMENT_BYTES: dict[str, float] = {
    "f16": 2.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "f32": 4.0,
    "fp32": 4.0,
    "q8_0": 1.0,
    "q8": 1.0,
    "q4_0": 0.5,
    "q4": 0.5,
}


@dataclass(frozen=True)
class ModelProfile:
    """Static shape used only for the startup VRAM estimate.

    These are planning numbers, not a claim that Ollama loaded this exact
    graph. ``start.sh`` still checks ``nvidia-smi`` after warmup.
    """

    key: str
    display: str
    quant: str
    weights_gb: float
    num_layers: int
    num_kv_heads: int
    head_dim: int


# Order matters: the first substring match wins, so more specific ids come
# before the generic coder tags.
PROFILES: tuple[ModelProfile, ...] = (
    ModelProfile("spark-x2.5-4b", "Spark-X2.5-4B", "Q4_K_M", 2.60, 36, 2, 128),
    ModelProfile("qwen2.5-coder:3b", "Qwen2.5-Coder-3B", "Q6_K", 2.80, 36, 2, 128),
    ModelProfile("qwen2.5-coder-3b", "Qwen2.5-Coder-3B", "Q6_K", 2.80, 36, 2, 128),
    ModelProfile("iq4_xs", "Qwen2.5-Coder-7B", "IQ4_XS", 3.70, 28, 4, 128),
    ModelProfile("q3_k_m", "Qwen2.5-Coder-7B", "Q3_K_M", 3.40, 28, 4, 128),
    ModelProfile("qwen2.5-coder:7b", "Qwen2.5-Coder-7B", "Q4_K_M", 4.70, 28, 4, 128),
    ModelProfile("qwen2.5-coder", "Qwen2.5-Coder-7B", "Q4_K_M", 4.70, 28, 4, 128),
)

FALLBACK_PROFILE = ModelProfile(
    "generic", "unrecognised-model", "unknown", 3.00, 32, 2, 128
)


@dataclass(frozen=True)
class VramEstimate:
    profile: ModelProfile
    kv_cache_bytes: int
    kv_cache_gb: float
    weights_gb: float
    overhead_gb: float
    total_gb: float
    headroom_gb: float
    element_bytes: float
    num_ctx: int
    cache_type: str

    @property
    def within_budget(self) -> bool:
        return self.total_gb <= VRAM_BUDGET_GB + 1e-9

    @property
    def headroom_ok(self) -> bool:
        return self.headroom_gb + 1e-9 >= HEADROOM_TARGET_GB


@dataclass(frozen=True)
class ProxyConfig:
    ergo_api_base: str
    ergo_api_key: str
    ergo_model_id: str
    ergo_timeout_seconds: float
    local_model_id: str
    local_num_ctx: int
    local_num_gpu: int
    local_kv_cache_type: str
    local_keep_alive: str
    local_timeout_seconds: float
    local_compression_timeout_seconds: float
    local_api_base: str
    proxy_host: str
    proxy_port: int
    log_level: str
    force_ergo: bool
    cost_budget_usd: float | None
    ergo_offpeak_queue: bool
    routing_score_threshold: float
    toolcall_max_repair_attempts: int
    toolcall_escalate_on_fail: bool
    state_dir: Path
    allow_vram_overage: bool

    def redacted(self) -> str:
        key = self.ergo_api_key
        shown = "(unset)" if not key else f"{key[:4]}…len={len(key)}"
        return (
            f"ergo_base={self.ergo_api_base or '(unset)'} "
            f"ergo_model={self.ergo_model_id} key={shown} "
            f"local_model={self.local_model_id} ctx={self.local_num_ctx} "
            f"kv={self.local_kv_cache_type}"
        )


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise SystemExit(f"{name} must be a number, got {raw!r}") from exc


def _optional_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise SystemExit(f"{name} must be a number, got {raw!r}") from exc


def kv_element_bytes(cache_type: str) -> float:
    key = cache_type.strip().lower()
    if key not in KV_ELEMENT_BYTES:
        known = ", ".join(sorted(set(KV_ELEMENT_BYTES)))
        raise SystemExit(
            f"LOCAL_KV_CACHE_TYPE={cache_type!r} is not supported. Use one of: {known}. "
            "q8_0 (the default) stores 1 byte per element and halves the KV cache versus f16."
        )
    return KV_ELEMENT_BYTES[key]


def select_profile(model_id: str) -> ModelProfile:
    mid = model_id.lower()
    # Quant-specific tags must beat the generic 7B Q4 profile.
    if "qwen2.5-coder" in mid and ("3b" in mid):
        return next(p for p in PROFILES if p.key == "qwen2.5-coder:3b")
    if "q3_k_m" in mid or "q3-k-m" in mid:
        return next(p for p in PROFILES if p.key == "q3_k_m")
    if "iq4_xs" in mid or "iq4-xs" in mid:
        return next(p for p in PROFILES if p.key == "iq4_xs")
    for profile in PROFILES:
        if profile.key in {"q3_k_m", "iq4_xs"}:
            continue
        if profile.key in mid:
            return profile
    log.warning(
        "no VRAM profile for LOCAL_MODEL_ID=%s; using a generic 32-layer GQA estimate",
        model_id,
    )
    return FALLBACK_PROFILE


def estimate_kv_cache_bytes(
    num_layers: int,
    num_ctx: int,
    cache_type: str,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    """Bytes of K+V cache.

    Spec shorthand ``num_layers * 2 * num_ctx * kv_bytes(type)`` counts one
    element per layer per token. Real GQA cache multiplies by
    ``num_kv_heads * head_dim``. Both factors are included here so a 7B model
    is not reported as a few hundred kilobytes.
    """

    element = kv_element_bytes(cache_type)
    return int(num_layers * 2 * num_ctx * num_kv_heads * head_dim * element)


def estimate_vram(cfg: ProxyConfig) -> VramEstimate:
    profile = select_profile(cfg.local_model_id)
    element = kv_element_bytes(cfg.local_kv_cache_type)
    kv_bytes = estimate_kv_cache_bytes(
        profile.num_layers,
        cfg.local_num_ctx,
        cfg.local_kv_cache_type,
        profile.num_kv_heads,
        profile.head_dim,
    )
    kv_gb = kv_bytes / GIB
    total = profile.weights_gb + kv_gb + RUNTIME_OVERHEAD_GB
    return VramEstimate(
        profile=profile,
        kv_cache_bytes=kv_bytes,
        kv_cache_gb=kv_gb,
        weights_gb=profile.weights_gb,
        overhead_gb=RUNTIME_OVERHEAD_GB,
        total_gb=total,
        headroom_gb=VRAM_BUDGET_GB - total,
        element_bytes=element,
        num_ctx=cfg.local_num_ctx,
        cache_type=cfg.local_kv_cache_type,
    )


def log_vram_estimate(estimate: VramEstimate) -> None:
    profile = estimate.profile
    log.info(
        "VRAM estimate model=%s quant=%s layers=%d kv_heads=%d head_dim=%d "
        "ctx=%d cache=%s element_bytes=%s weights_gb=%.3f kv_gb=%.3f "
        "overhead_gb=%.3f total_gb=%.3f headroom_gb=%.3f budget_gb=%.1f",
        profile.display,
        profile.quant,
        profile.num_layers,
        profile.num_kv_heads,
        profile.head_dim,
        estimate.num_ctx,
        estimate.cache_type,
        estimate.element_bytes,
        estimate.weights_gb,
        estimate.kv_cache_gb,
        estimate.overhead_gb,
        estimate.total_gb,
        estimate.headroom_gb,
        VRAM_BUDGET_GB,
    )
    if not estimate.within_budget:
        log.warning(
            "estimated VRAM %.2f GB exceeds the 4GB local budget. "
            "Lower LOCAL_NUM_CTX first (KV cache is linear in context), then "
            "switch quant. start.sh aborts if nvidia-smi shows the Ollama "
            "process above 4096 MiB after warmup.",
            estimate.total_gb,
        )
    elif not estimate.headroom_ok:
        log.warning(
            "estimated headroom is %.2f GB, under the 1GB target inside the "
            "4GB cap. Weights (%.2f GB) plus %.1f GB runtime overhead already "
            "consume most of the budget. Lower LOCAL_NUM_CTX before changing quant.",
            estimate.headroom_gb,
            estimate.weights_gb,
            estimate.overhead_gb,
        )


def load_config() -> ProxyConfig:
    load_dotenv(override=False)
    cfg = ProxyConfig(
        ergo_api_base=os.environ.get("ERGO_API_BASE", "").strip().rstrip("/"),
        ergo_api_key=os.environ.get("ERGO_API_KEY", "").strip(),
        ergo_model_id=os.environ.get("ERGO_MODEL_ID", "global.amazon.ergo-1.0").strip(),
        ergo_timeout_seconds=_float("ERGO_TIMEOUT_SECONDS", 30.0),
        local_model_id=os.environ.get("LOCAL_MODEL_ID", "spark-x2.5-4b-q4").strip(),
        local_num_ctx=_int("LOCAL_NUM_CTX", 16384),
        local_num_gpu=_int("LOCAL_NUM_GPU", -1),
        local_kv_cache_type=os.environ.get("LOCAL_KV_CACHE_TYPE", "q8_0").strip(),
        local_keep_alive=os.environ.get("LOCAL_KEEP_ALIVE", "30m").strip(),
        local_timeout_seconds=_float("LOCAL_TIMEOUT_SECONDS", 180.0),
        local_compression_timeout_seconds=_float("LOCAL_COMPRESSION_TIMEOUT_SECONDS", 45.0),
        local_api_base=os.environ.get("LOCAL_API_BASE", "http://127.0.0.1:11434/v1").strip().rstrip("/"),
        proxy_host=os.environ.get("PROXY_HOST", "0.0.0.0").strip() or "0.0.0.0",
        proxy_port=_int("PROXY_PORT", 8000),
        log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        force_ergo=_bool("FORCE_ERGO", False),
        cost_budget_usd=_optional_float("COST_BUDGET_USD"),
        ergo_offpeak_queue=_bool("ERGO_OFFPEAK_QUEUE", False),
        routing_score_threshold=_float("ROUTING_SCORE_THRESHOLD", 0.45),
        toolcall_max_repair_attempts=_int("TOOLCALL_MAX_REPAIR_ATTEMPTS", 2),
        toolcall_escalate_on_fail=_bool("TOOLCALL_ESCALATE_ON_FAIL", True),
        state_dir=Path(os.environ.get("PROXY_STATE_DIR", "state")).expanduser(),
        allow_vram_overage=_bool("ALLOW_VRAM_OVERAGE", False),
    )
    if cfg.local_num_ctx < 512:
        raise SystemExit("LOCAL_NUM_CTX must be >= 512")
    if cfg.proxy_port < 1 or cfg.proxy_port > 65535:
        raise SystemExit("PROXY_PORT is out of range")
    if cfg.toolcall_max_repair_attempts < 0:
        raise SystemExit("TOOLCALL_MAX_REPAIR_ATTEMPTS must be >= 0")
    if not 0.0 <= cfg.routing_score_threshold <= 1.0:
        raise SystemExit("ROUTING_SCORE_THRESHOLD must be between 0 and 1")
    if cfg.ergo_timeout_seconds <= 0 or cfg.local_timeout_seconds <= 0:
        raise SystemExit("timeouts must be positive")
    # Touch the cache-type table so a bad value fails at startup, not mid-request.
    kv_element_bytes(cfg.local_kv_cache_type)
    if not cfg.ergo_api_base or not cfg.ergo_api_key:
        log.warning(
            "ERGO_API_BASE or ERGO_API_KEY is unset. Ergo routing will fail "
            "closed and the ladder will try the local model."
        )
    if cfg.proxy_host in {"0.0.0.0", "::"}:
        log.warning(
            "proxy binds %s:%d. That exposes an unauthenticated OpenAI-compatible "
            "endpoint on the LAN. Bind 127.0.0.1 unless you intend to share it.",
            cfg.proxy_host,
            cfg.proxy_port,
        )
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    return cfg
