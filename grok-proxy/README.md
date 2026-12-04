# Grok Proxy — OpenAI-compatible router (Local Ollama <-> Amazon Ergo)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI 0.115.6](https://img.shields.io/badge/FastAPI-0.115.6-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-local-000000)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![local-first](https://img.shields.io/badge/routing-local--first-C6F25C)](#why-this-exists)

Grok Proxy is a small OpenAI-compatible server that sits in front of Grok Build. Simple turns run on a quantized local model through Ollama, inside about 4 GB of VRAM. Planning, multi-file edits, and anything the local model cannot turn into a valid tool call go to Amazon Ergo on Bedrock. The proxy repairs local tool calls before the client sees them, and it keeps the system prompt and tools JSON byte-stable so Ergo's prefix cache can hit.

> [!IMPORTANT]
> The proxy only saves money if the system prompt and the tools JSON are byte-identical across turns. Ergo's prefix cache is a prefix, not a fuzzy match. It also never silently forwards an unvalidated local tool call. A local turn that declared tools is buffered, checked, and only then re-emitted as SSE.

## Table of Contents

- [Why this exists](#why-this-exists)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Configuration](#configuration)
  - [Ergo upstream](#ergo-upstream)
  - [Local model](#local-model)
  - [Routing and cost control](#routing-and-cost-control)
  - [Tool-call validation](#tool-call-validation)
  - [Server](#server)
- [VRAM budget and quantization](#vram-budget-and-quantization)
- [Tool-call validation pipeline](#tool-call-validation-pipeline)
- [Token-saving pipeline](#token-saving-pipeline)
  - [Tool output compression](#tool-output-compression)
  - [History compaction](#history-compaction)
  - [Prefix determinism (cache guard)](#prefix-determinism-cache-guard)
- [Routing heuristic](#routing-heuristic)
- [Fallback ladder](#fallback-ladder)
- [Observability](#observability)
- [Grok Build integration](#grok-build-integration)
- [systemd user service](#systemd-user-service)
- [Verifying savings](#verifying-savings)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Security and privacy](#security-and-privacy)

## Why this exists

Amazon Ergo-1.0 on Bedrock Global cross-Region inference is priced on the [model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html) at $1.00 per million input tokens, $0.03 per million cached input tokens, and $3.00 per million output tokens. Cache writes are $1.25 per million for a 30-minute TTL. A coding agent re-sends the same system prompt and tools on every turn. That prefix is the expensive part, and Ergo still spends output tokens because it always reasons. `reasoning_effort=none` returns HTTP 400.

| Line | Global CRIS `global.amazon.ergo-1.0` | US CRIS `us.amazon.ergo-1.0` |
| --- | ---: | ---: |
| Input | $1.00 / M | $1.10 / M |
| Cached input | $0.03 / M | $0.033 / M |
| Output | $3.00 / M | $3.30 / M |
| Cache write (30 min) | $1.25 / M | $1.375 / M |

```text
Assumptions for one iteration of a 12-turn loop
  stable prefix              40,000 tokens
  new input                   3,000 tokens
  output (always-on reasoning) 2,000 tokens
Prices, Global CRIS, Amazon Ergo-1.0 model card
  input         $1.00 / M
  cached input  $0.03 / M
  output        $3.00 / M
  cache write   $1.25 / M   (once per prefix, not inside the per-iteration number)

(a) no cache
  input  43,000 / 1e6 * 1.00 = $0.043000
  output  2,000 / 1e6 * 3.00 = $0.006000
  per iteration              = $0.049000
  12-turn session            = $0.588000
  saved vs (a)               = 0%

(b) warm prefix cache, every turn still on Ergo
  cached prefix 40,000 / 1e6 * 0.03 = $0.001200
  new input      3,000 / 1e6 * 1.00 = $0.003000
  output         2,000 / 1e6 * 3.00 = $0.006000
  per iteration                     = $0.010200
  saved vs (a)                      = 79.18%
  12-turn session                   = $0.122400
  one-time cache write 40,000 / 1e6 * 1.25 = $0.050000

(c) warm cache + tool-output compression + local routing
  new input after compression = 1,200 tokens
  8 of 12 turns served locally at $0
  4 of 12 turns stay on Ergo:
    cached prefix                         $0.001200
    new input 1,200 / 1e6 * 1.00          $0.001200
    output                                $0.006000
    one Ergo turn                         $0.008400
  average per iteration = 4 * 0.008400 / 12 = $0.002800
  saved vs (a)                              = 94.29%
  12-turn session                           = $0.033600

Compression on an Ergo turn saves 1,800 input tokens * $1/M = $0.001800.
Sending one simple turn to the local model instead saves the $0.006000 output charge.
```

> [!NOTE]
> Ergo always reasons, so a simple turn still pays output tokens at $3 per million. Routing those turns to the local model is the largest single lever. Compression helps, and the prefix cache helps more than compression, but neither one removes the reasoning tokens. The local model does.

## Architecture

```mermaid
flowchart LR
  grok[Grok Build] --> proxy["POST /v1/chat/completions"]
  proxy --> guard[cache guard]
  guard --> route[routing heuristic]
  route --> compress[tool compression]
  compress --> history[history compaction]
  history --> validate[tool-call validation]
  validate --> ollama["Ollama local, about 4GB"]
  route --> ergo["Ergo on Bedrock or Featherless"]
  validate -->|unrepairable| ergo
  ergo -->|timeout or HTTP 429| history
  ollama --> client[OpenAI JSON or SSE]
  ergo --> client
```

The cache guard in [cache_guard.py](cache_guard.py) hashes the canonical system prompt and tools JSON on every request. A changed hash is logged with a unified diff. Ergo only discounts tokens when that prefix is byte-identical and the next turn arrives inside the cache TTL, so the proxy sorts tool keys, strips timestamp fields, and refuses to put a clock into the prefix.

Routing in [routing.py](routing.py) scores the turn. A low score stays on Ollama and costs nothing. A high score, `FORCE_ERGO`, or a local tool call that cannot be repaired goes to Ergo. The threshold tightens on its own when local decisions keep failing.

Tool-output compression in [compression.py](compression.py) and history compaction in [history.py](history.py) run only on the local path. They cut the tokens the small model has to read. They do not rewrite the prefix that Ergo caches.

Tool-call validation in [toolcall.py](toolcall.py) is the gate in front of the client. Local turns that declared tools are not streamed from Ollama. The proxy waits for the full message, repairs it, and only then writes SSE.

The fallback ladder in [fallback.py](fallback.py) retries Ergo once on timeout or HTTP 429, then calls the local model with a much shorter history. If that still does not fit, the client gets HTTP 503 instead of a silent truncation.

## Quick start

| Component | Minimum version | Check command |
| --- | --- | --- |
| Python | 3.10 | `python3 --version` |
| Ollama | 0.5 | `ollama --version` |
| NVIDIA driver | one that ships `nvidia-smi` | `nvidia-smi` |
| Disk for the quant | about 4 GB free | `df -h` |

1. Create a virtualenv and install the pinned dependencies.

```bash
cd grok-proxy
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

2. Pull the default quant. The `-q4` suffix means Q4_K_M.

```bash
ollama pull spark-x2.5-4b-q4
```

3. Configure Ergo. The example file has no real key.

```bash
cp .env.example .env
chmod 600 .env
```

4. Make the preflight script executable and start the proxy. It checks Ollama, checks that the model is pulled, warms it with `keep_alive`, checks VRAM, then starts uvicorn.

```bash
chmod +x start.sh
./start.sh
```

5. Verify the process.

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/models
curl -sS http://127.0.0.1:8000/metrics | head
```

`/health` looks like this. `ollama` is `up` only when `GET /api/tags` answers.

```json
{
  "status": "ok",
  "ollama": "up",
  "local_model": "spark-x2.5-4b-q4",
  "ergo_model": "global.amazon.ergo-1.0",
  "ergo_configured": true,
  "vram_estimate_gb": 3.381,
  "vram_within_budget": true,
  "vram_headroom_gb": 0.619,
  "force_local_budget": false,
  "routing_threshold": 0.45,
  "offpeak": false,
  "cum_saved_usd": 0.0
}
```

`/v1/models` always includes the router alias `grok-proxy` plus the configured local and Ergo ids.

```json
{
  "object": "list",
  "data": [
    {"id": "grok-proxy", "object": "model", "owned_by": "grok-proxy"}
  ]
}
```

`/metrics` is Prometheus text. A scrape that has served no traffic still lists the metric names.

## Configuration

Values come from the environment. A `.env` file next to `start.sh` is loaded with `python-dotenv`, and a real environment variable wins over the file. See [.env.example](.env.example).

### Ergo upstream

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `ERGO_API_BASE` | empty | yes, for Ergo routes | OpenAI-compatible base, including `/v1`. Bedrock, LiteLLM, or Featherless. |
| `ERGO_API_KEY` | empty | yes, for Ergo routes | Bearer token. Never commit it. |
| `ERGO_MODEL_ID` | `global.amazon.ergo-1.0` | yes | Inference profile id. Do not send the base id `amazon.ergo-1.0`. |
| `ERGO_TIMEOUT_SECONDS` | `30` | no | Read timeout. A timeout is retried once, then the turn goes local. |

### Local model

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `LOCAL_MODEL_ID` | `spark-x2.5-4b-q4` | no | Ollama tag. `-q4` documents Q4_K_M. A 7B tag such as `qwen2.5-coder:7b-instruct-q4_K_M` is usually too big. |
| `LOCAL_NUM_CTX` | `16384` | no | Context window. KV cache grows linearly with this. Must fit the 4 GB budget. |
| `LOCAL_NUM_GPU` | `-1` | no | Ollama `num_gpu`. `-1` puts every layer on the GPU. |
| `LOCAL_KV_CACHE_TYPE` | `q8_0` | no | `q8_0` is 1 byte per element and halves KV cache versus `f16`. Also exported as `OLLAMA_KV_CACHE_TYPE`. |
| `LOCAL_KEEP_ALIVE` | `30m` | no | How long Ollama keeps the weights resident. Avoids a cold reload between turns. |
| `LOCAL_TIMEOUT_SECONDS` | `180` | no | Local generation timeout. Slow is acceptable. |
| `LOCAL_COMPRESSION_TIMEOUT_SECONDS` | `45` | no | Timeout for one tool-output compression call. Failure falls back to head+tail. |

### Routing and cost control

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `FORCE_ERGO` | `false` | no | Send every turn to Ergo. Overrides the heuristic and the savings budget. |
| `COST_BUDGET_USD` | empty | no | Savings target in USD. Once cumulative estimated savings reach it, later turns are forced local. |
| `ROUTING_SCORE_THRESHOLD` | `0.45` | no | Score at or above this goes to Ergo. The adaptive loop may lower it. |
| `ERGO_OFFPEAK_QUEUE` | `false` | no | When true, peak-hour Ergo turns under a score of 0.85 are served locally first. |

### Tool-call validation

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `TOOLCALL_MAX_REPAIR_ATTEMPTS` | `2` | no | `0` normalizes only, `1` allows syntactic repair, `2` or more also does one temperature-0 model retry. |
| `TOOLCALL_ESCALATE_ON_FAIL` | `true` | no | After repair and the retry still fail, send the whole turn to Ergo. |

### Server

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `PROXY_PORT` | `8000` | no | Port uvicorn listens on. |
| `PROXY_HOST` | `0.0.0.0` | no | Bind address. Use `127.0.0.1` on a shared network. |
| `LOG_LEVEL` | `INFO` | no | Python log level. `start.sh` lowercases it for uvicorn. |

```ini
ERGO_API_BASE=https://your-litellm-or-bedrock-openai-base/v1
ERGO_API_KEY=replace-me
ERGO_MODEL_ID=global.amazon.ergo-1.0
ERGO_TIMEOUT_SECONDS=30
LOCAL_MODEL_ID=spark-x2.5-4b-q4
LOCAL_NUM_CTX=16384
LOCAL_NUM_GPU=-1
LOCAL_KV_CACHE_TYPE=q8_0
LOCAL_KEEP_ALIVE=30m
LOCAL_TIMEOUT_SECONDS=180
LOCAL_COMPRESSION_TIMEOUT_SECONDS=45
PROXY_HOST=127.0.0.1
PROXY_PORT=8000
LOG_LEVEL=INFO
FORCE_ERGO=false
COST_BUDGET_USD=
ROUTING_SCORE_THRESHOLD=0.45
ERGO_OFFPEAK_QUEUE=false
TOOLCALL_MAX_REPAIR_ATTEMPTS=2
TOOLCALL_ESCALATE_ON_FAIL=true
```

> [!WARNING]
> `ERGO_API_KEY` must never be committed. `.gitignore` ignores `.env`. Binding `0.0.0.0` exposes the proxy to the LAN. There is no authentication on these routes. Anyone who can open the port can spend your Ergo budget.

## VRAM budget and quantization

The local budget is weights plus KV cache plus about 0.50 GB of runtime overhead, and that sum should stay under about 4 GB on an 8 GB GPU. The default tag is `spark-x2.5-4b-q4` (Q4_K_M). It is the only row in this table that fits. A 7B Q4_K_M tag such as `qwen2.5-coder:7b-instruct-q4_K_M` is about 4.70 GB of weights before KV cache, so it is not a candidate. Prefer `IQ4_XS` or `Q3_K_M` if you insist on 7B, and expect the startup estimate to warn.

Numbers below use `LOCAL_NUM_CTX=16384` and `LOCAL_KV_CACHE_TYPE=q8_0`. They are planning estimates. `start.sh` still reads `nvidia-smi` after warmup.

| Model | Quant | Approx weights | KV cache at default `LOCAL_NUM_CTX` | Total | Headroom |
| --- | --- | ---: | ---: | ---: | ---: |
| Spark-X2.5-4B | `Q4_K_M` | 2.60 GB | 0.281 GB | 3.381 GB | 0.619 GB |
| Qwen2.5-Coder-7B | `IQ4_XS` | 3.70 GB | 0.438 GB | 4.638 GB | over by 0.638 GB |
| Qwen2.5-Coder-7B | `Q3_K_M` | 3.40 GB | 0.438 GB | 4.338 GB | over by 0.338 GB |
| Qwen2.5-Coder-3B | `Q6_K` | 2.80 GB | 0.281 GB | 3.581 GB | 0.419 GB |

```text
kv_cache_bytes = num_layers * 2 * LOCAL_NUM_CTX * num_kv_heads * head_dim * bytes_per_element

num_layers             transformer blocks
2                      one factor for K and one for V
LOCAL_NUM_CTX          tokens reserved for the cache
num_kv_heads           GQA heads (not the full attention head count)
head_dim               channels per head
bytes_per_element      f16 = 2, q8_0 = 1, q4_0 = 0.5

Spark-X2.5-4B Q4_K_M, the default, at q8_0:
  36 * 2 * 16384 * 2 * 128 * 1 = 301,989,888 bytes = 0.281 GiB
The same cache at f16 is 603,979,776 bytes. q8_0 is half of that.
total = 2.60 + 0.281 + 0.50 = 3.381 GiB, headroom 0.619 GiB inside 4 GiB.
```

`LOCAL_KV_CACHE_TYPE=q8_0` stores one byte per element. `f16` stores two. The K and V tensors are the only thing that shrinks. Weights do not. Halving the cache is why the default is `q8_0` rather than `f16` on an 8 GB card that is only allowed to spend about 4 GB on this model.

No recommended row leaves a full 1 GB free inside the 4 GB cap at 16384 context, because 2.60 GB of weights plus 0.50 GB of overhead already leaves only 0.90 GB before any cache. The startup log warns when headroom is under 1 GB and warns louder when the estimate exceeds 4 GB.

> [!TIP]
> If VRAM overshoots, lower `LOCAL_NUM_CTX` first. KV cache is linear in context. Dropping 16384 to 8192 cuts the cache in half and does not change the quant. Change the quant only after context is as small as the agent can live with.

> [!WARNING]
> `start.sh` aborts when post-warmup `nvidia-smi` shows the Ollama processes using more than 4096 MiB. Set `ALLOW_VRAM_OVERAGE=1` only if you have measured the card yourself and you accept the risk of the desktop or the driver getting killed.

## Tool-call validation pipeline

This is the path every local completion takes when the request declared tools. The implementation is [toolcall.py](toolcall.py). Ergo responses are not rewritten. The local model is not trusted.

```mermaid
stateDiagram-v2
  [*] --> Raw
  Raw --> Normalize
  Normalize --> Validate
  Validate --> Emit: schema valid
  Validate --> Repair: schema invalid
  Repair --> Emit: repaired
  Repair --> Retry: still invalid
  Retry --> Emit: temperature 0 retry valid
  Retry --> Escalate: still invalid
  Escalate --> Metric: TOOLCALL_ESCALATE_ON_FAIL
  Metric --> Emit: Ergo served the turn
  Emit --> [*]
```

Normalization strips a BOM, markdown fences, and prose wrapped around the JSON. It accepts an OpenAI `tool_calls` array and a legacy `function_call` object. Names are matched exactly, then case-insensitively, then with a snake_case / camelCase fold (`ReadFile` matches `read_file`). Unknown names are rejected. There is no edit-distance guessing.

Validation checks three things. The name is in the declared tools. `arguments` is JSON, and a double-encoded JSON string is unwrapped. Required keys, types, enums, nested objects, and arrays of objects are checked, and `jsonschema` runs as a second pass for bounds such as `minLength`. `tool_choice` is applied after that.

Repair is bounded. `TOOLCALL_MAX_REPAIR_ATTEMPTS=0` only normalizes. `1` allows the syntactic repairs below. `2` (the default) also retries the local model once. The retry appends a system message that contains the invalid call, the exact validation errors, and the tool schema. Temperature is 0. That retry is not skipped. If it is still invalid and `TOOLCALL_ESCALATE_ON_FAIL` is true, the whole turn goes to Ergo unless the request set force-local. The metric is `proxy_toolcall_repair_total{result="escalated"}`.

| Transformation | Example before | Example after |
| --- | --- | --- |
| Strip fences and prose | `` ```json {"name":"read_file"} ``` `` | `{"name":"read_file"}` |
| Trailing comma | `{"path":"a.py",}` | `{"path":"a.py"}` |
| Close brackets | `{"path":"a.py"` | `{"path":"a.py"}` |
| Coerce a numeric string | `{"count":"1"}` with `"type":"integer"` | `{"count":1}` |
| Unwrap double-encoded JSON | `"\"{\\\"path\\\":\\\"a.py\\\"}\""` | `{"path":"a.py"}` |
| Single quotes, only after a parse error | `{'path': 'a.py'}` | `{"path": "a.py"}` |
| Fold the tool name | `ReadFile` declared as `read_file` | `read_file` |

| `tool_choice` | What the proxy does |
| --- | --- |
| `"none"` | Drops every tool call and returns the text content. |
| A specific function | Only that declared name is legal. Any other name is a failure. |
| `"required"` | The message must contain at least one valid tool call, or the turn fails. |
| Omitted or `"auto"` | Zero or more calls. Each call is validated on its own. Text with no call is fine. |

Parallel calls stay in order. Each call is validated on its own. The synthesized SSE gives them `index` 0, 1, 2, and so on. One invalid call fails the turn. A half-valid list is not forwarded.

> [!IMPORTANT]
> A local turn whose `tools` list is non-empty is executed inside the proxy with `stream=false`. The full message is normalized, validated, and maybe retried at temperature 0. Only then does the proxy write OpenAI SSE: a role chunk, an optional content chunk, one `tool_calls` chunk per call with `index`, and `finish_reason` of `tool_calls`. The client never receives a malformed partial tool call. This is why a local tool turn can be slow. That slowness is intentional.

| Metric sample | Meaning |
| --- | --- |
| `proxy_toolcall_repair_total{result="ok"}` | The local message was valid with no repair. |
| `proxy_toolcall_repair_total{result="repaired"}` | Syntactic repair produced a schema-valid call. The model was not retried. |
| `proxy_toolcall_repair_total{result="retried"}` | The temperature-0 corrective call succeeded. |
| `proxy_toolcall_repair_total{result="escalated"}` | Repair and the retry failed, and the turn was sent to Ergo. |
| `proxy_toolcall_repair_total{result="failed"}` | Still invalid, and escalation is off or the request is force-local. The client gets HTTP 502. |

## Token-saving pipeline

These three stages run for local turns. Ergo turns keep the original messages so the cached prefix stays intact. The code is [compression.py](compression.py), [history.py](history.py), and [cache_guard.py](cache_guard.py).

### Tool output compression

A `role: "tool"` message longer than 1500 characters is sent to the local model at temperature 0. The prompt asks for errors, stack traces, file paths, exit codes, and numeric results, in under 400 characters. The summary is kept only when it is shorter than 400 characters and it still contains at least one of those signals, and when a concrete path, error line, or exit code from the original survived. Otherwise the proxy uses the first 200 characters, the marker `[truncated]`, and the last 200 characters. A vague summary is never forwarded. Each message logs `chars before -> after`, the ratio, and the method.

```text
Error: boom in src/app.py
... 1,600 characters of compile log ...
exit code 2
```

```text
Error: boom in src/app.py
```

If the model instead returns `the command finished`, verification fails and the client-bound tool message becomes the head, `[truncated]`, and the tail. The tail still holds `exit code 2` when that line was at the end.

### History compaction

The system prompt, the first user goal, and the last six messages stay as they are. When `LOCAL_NUM_CTX` is below 131072, older middle turns become one structured block. The block is extracted from the messages. It is not a prose summary, and it is only inserted when it is smaller than the text it replaces.

```json
{
  "actions_taken": [
    {"args": "{\"cmd\":\"pytest tests/test_0.py\"}", "tool": "bash"}
  ],
  "current_state": {"file": "tests/test_0.py", "path": "tests/test_0.py", "service": ""},
  "decisions_made": ["Kept the change in src/app.py."],
  "errors_encountered": ["Error: failed tests/test_0.py exit code 1"]
}
```

When `LOCAL_NUM_CTX` is 131072 or more, the proxy does not summarize. Older messages get a one-line `role:` marker and are dropped from the front only if the estimate is over 90% of the window.

The aggressive fallback used after Ergo fails drops that structured block too. It keeps the original system messages and the last two messages.

### Prefix determinism (cache guard)

Outgoing tool JSON is canonical. Keys are sorted, floats are rounded to 6 places, and message fields named `timestamp`, `created_at`, `created`, `time`, `sent_at`, or `ts` are removed before the hash and before the upstream call. The order that has to stay stable is:

```text
system -> tools (sorted keys, fixed float precision, no timestamps) -> few-shot -> variable content -> user message
```

The SHA-256 covers system plus tools, which is the cache-critical prefix. It is logged on every request as `prefix sha256=...` and exposed as the gauge `proxy_cache_prefix_hash` (first 8 hex digits) plus `proxy_cache_prefix_info{sha256="..."}`. If the hash changes, the log includes a unified diff. Ergo responses are scanned for `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `prompt_tokens_details.cached_tokens`, and `cache_read_input_tokens`.

## Routing heuristic

A score at or above `ROUTING_SCORE_THRESHOLD` (default `0.45`) goes to Ergo. Anything lower stays local. The weights are in [routing.py](routing.py).

| Feature | How it votes |
| --- | --- |
| Message count | 0 under 6 messages, 0.2 from 6, 0.6 from 10, 1.0 from 16. Weight 0.10. |
| Token count | 0 under 2,000 tokens, 0.55 from 2,000, 1.0 from 8,000. Weight 0.50, so a large window alone routes to Ergo. |
| Tool-call count | 0 under 3 declared tools, 0.35 from 3, 0.8 from 6. Weight 0.10. |
| Error signature | 1.0 when recent tool output matches traceback, `Error:`, a non-zero exit, or panic. Weight 0.55, so an error alone routes to Ergo. |
| Keywords | 1.0 when the latest user text contains `refactor`, `architecture`, `migrate`, or `multi-file`. Weight 0.55. |
| Small context | Subtracts 0.25 when the turn is under 2,000 tokens and has no error and no keyword. |
| Simple bash | Subtracts 0.35 for a short `git status`, `ls`, `pwd`, and similar, with no error. |
| Single-file format | Subtracts 0.30 for format or prettier or black under 4,000 tokens, with no multi-file wording and no error. |

Every request records the goal hash, the route, and whether the turn escalated. A failure is a local turn whose next user goal is the same text, or a turn that escalated immediately. Every 50 requests, if that failure rate is over 10%, the threshold drops by 0.05, down to a floor of 0.15. State is stored in `state/routing_state.json`. Delete that file, or call `RoutingState.reset()`, to restore `ROUTING_SCORE_THRESHOLD`.

> [!NOTE]
> `FORCE_ERGO=true` overrides the heuristic, the off-peak queue, and the savings budget. A request header `X-Proxy-Force-Local: true` (or a JSON field `force_local`) overrides `FORCE_ERGO` for that one call and also disables tool-call escalation.

## Fallback ladder

| Trigger | Action | Client-visible result |
| --- | --- | --- |
| Ergo times out (`ERGO_TIMEOUT_SECONDS`) | Sleep a short jitter, retry Ergo once, then local with aggressive history | `X-Proxy-Route: fallback` when the local model served it. The body is a normal completion. |
| Ergo returns HTTP 429 | Same retry, then local | Same as a timeout. |
| Ergo returns another 5xx, or the retry also fails | Local, aggressive compression, system prompt plus the last two messages | `X-Proxy-Route: fallback`, or HTTP 503 if the local call also fails. |
| Local prompt still exceeds `LOCAL_NUM_CTX` | Do not call the model | HTTP 503 `{"error":"context_overflow_local","detail":"..."}` and `Retry-After: 5`. |
| Both upstreams fail | Stop | HTTP 503 `{"error":"upstreams_unavailable",...}` naming which upstream failed and why. |
| Cumulative estimated savings reach `COST_BUDGET_USD` | Force local on later turns and log a warning every time | Local completions, with the warning in the server log. `FORCE_ERGO` still wins. |
| Ergo returns HTTP 401 or another 4xx that is not 408 or 429 | Do not hide it behind the local model | The upstream status and the error text. |

Peak and off-peak follow a DeepSeek-style clock. Off-peak is 16:30–00:30 UTC. The log line includes `offpeak_hint=peak` or `offpeak_hint=offpeak` on every request. Nothing is delayed unless `ERGO_OFFPEAK_QUEUE=true`. When that flag is set, a peak-hour Ergo decision whose score is under 0.85 is tried locally first and falls back to Ergo if the local call fails.

## Observability

```text
[LOCAL] | orig_tokens=12000 | comp_tokens=4100 | saved=7900 | cache_hit=0 cache_miss=0 | tool_calls=1 repaired=1 escalated=0 | cum_saved_usd=0.041000
```

1. `LOCAL`, `ERGO`, or `FALLBACK` is the route that produced the body.
2. `orig_tokens` is the estimate before compression and compaction, about 4 characters per token.
3. `comp_tokens` is the estimate actually sent upstream.
4. `saved` is `orig_tokens - comp_tokens`, not dollars.
5. `cache_hit` and `cache_miss` come from the Ergo usage object. Local turns report zeros.
6. `tool_calls` is how many calls were emitted. `repaired` is 1 when the result was `repaired` or `retried`. `escalated` is 1 when Ergo had to take over a broken local tool call.
7. `cum_saved_usd` is the running estimate versus sending the original prompt to Ergo with no cache. A local turn adds the whole naive cost. An Ergo turn adds the cache discount plus the input tokens compression removed.

| Metric | Type | Labels | What to alert on |
| --- | --- | --- | --- |
| `proxy_requests_total` | counter | `route=local\|ergo\|fallback` | `fallback` rising against `ergo` means the upstream is timing out or returning 429. |
| `proxy_tokens_saved_total` | counter | `stage=tool_compression\|history_compaction` | A flat line during a long local session means compression is not firing. |
| `proxy_cache_prefix_hash` | gauge | none | Any change. Pair it with the diff in the log. |
| `proxy_local_routing_failure_total` | counter | none | A sustained climb means the threshold should tighten, or already has. |
| `proxy_toolcall_repair_total` | counter | `result=ok\|repaired\|retried\|escalated\|failed` | `escalated` or `failed` over 10% of tool turns. |
| `proxy_prompt_cache_hit_tokens_total` | counter | none | Hit rate down more than 20% week over week. The process logs that on its own. |
| `proxy_prompt_cache_miss_tokens_total` | counter | none | Same alert, as the denominator. |
| `proxy_cost_saved_usd` | gauge | none | Crossing `COST_BUDGET_USD`, after which the proxy forces local. |

```yaml
scrape_configs:
  - job_name: grok-proxy
    scrape_interval: 15s
    static_configs:
      - targets: ["127.0.0.1:8000"]
    metrics_path: /metrics
```

```promql
sum(rate(proxy_tokens_saved_total[5m]))
```

```promql
sum(rate(proxy_prompt_cache_hit_tokens_total[15m]))
/ sum(rate(proxy_prompt_cache_hit_tokens_total[15m]) + rate(proxy_prompt_cache_miss_tokens_total[15m]))
```

```promql
sum(rate(proxy_toolcall_repair_total{result="escalated"}[15m]))
/ sum(rate(proxy_toolcall_repair_total[15m]))
```

The weekly cache warning uses `state/cache_weekly.json`. If the latest 7-day hit rate is more than 20% below the previous 7 days, the log says so once for that update.

## Grok Build integration

Point Grok Build at the proxy, not at Ergo and not at Ollama. The snippet is [grok-config.toml.snippet](grok-config.toml.snippet).

```toml
# ~/.grok/config.toml
model = "grok-proxy"

[provider]
kind = "openai"
base_url = "http://localhost:8000/v1"
api_key = "local-proxy-no-upstream-key"
```

> [!NOTE]
> The model name in that file has to match an id from `GET /v1/models`. The router alias is `grok-proxy`. The same list also shows `LOCAL_MODEL_ID` and `ERGO_MODEL_ID`. Sending `grok-proxy` lets the proxy choose. Sending the Ergo id does not bypass routing. The proxy still scores the turn and rewrites the upstream model field itself.

## systemd user service

The unit is [grok-proxy.service](grok-proxy.service). `Restart=on-failure` is set. `EnvironmentFile=-%h/grok-proxy/.env` uses the systemd user home and ignores a missing file. Change that path if the checkout lives somewhere else.

```bash
mkdir -p ~/.config/systemd/user
cp grok-proxy.service ~/.config/systemd/user/grok-proxy.service
systemctl --user daemon-reload
systemctl --user enable --now grok-proxy.service
loginctl enable-linger "$USER"
```

```bash
journalctl --user -u grok-proxy -f
```

## Verifying savings

Run one local turn and one Ergo turn, then read `/metrics`.

- Local turn. A short format request should stay on Ollama.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"grok-proxy","messages":[{"role":"user","content":"format src/app.py with black"}]}'
```

Expect `X-Proxy-Route: local` and the log prefix `[LOCAL]`. Then:

```bash
curl -sS http://127.0.0.1:8000/metrics | grep 'proxy_requests_total{route="local"}'
```

That counter should have moved by 1.

- Ergo turn. Architecture keywords score above the default threshold.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"grok-proxy","messages":[{"role":"user","content":"Refactor the architecture across a multi-file migrate."}]}'
```

Expect `X-Proxy-Route: ergo` when Ergo is configured and healthy, and `[ERGO]` in the log with `cache_hit` and `cache_miss` filled in when the upstream reports them.

```bash
curl -sS http://127.0.0.1:8000/metrics | grep 'proxy_requests_total{route="ergo"}'
curl -sS http://127.0.0.1:8000/metrics | grep proxy_prompt_cache_hit_tokens_total
curl -sS http://127.0.0.1:8000/metrics | grep proxy_cost_saved_usd
```

`proxy_requests_total{route="ergo"}` moves by 1. Cache counters move only if Ergo's usage object included them. `proxy_cost_saved_usd` moves on both turns: the local turn by the full naive cost, the Ergo turn by the cache discount.

- Tool repair. Send a turn with tools. A clean call increments `result="ok"`. A fenced, trailing-comma call increments `result="repaired"` and the SSE body still has `finish_reason` of `tool_calls`.

```bash
curl -sS http://127.0.0.1:8000/metrics | grep proxy_toolcall_repair_total
```

## Troubleshooting

<details>
<summary>VRAM over 4 GB, or Ollama exits with an out-of-memory error</summary>

The quant plus the KV cache does not fit. `start.sh` aborts when the Ollama process is over 4096 MiB after warmup. Lower context before you change the quant. `q8_0` should already be set. If it is not, the cache is twice as large.

```bash
# in .env
LOCAL_NUM_CTX=8192
LOCAL_KV_CACHE_TYPE=q8_0
# then
./start.sh
nvidia-smi --query-compute-apps=process_name,used_memory --format=csv
```

</details>

<details>
<summary>Invalid or missing tool calls</summary>

The local model returned a name that is not in `tools`, arguments that are not JSON, or no call when `tool_choice` is `required`. With the default settings the proxy repairs, retries once at temperature 0, then escalates. Check the metric before you change models.

```bash
curl -sS http://127.0.0.1:8000/metrics | grep proxy_toolcall_repair_total
# result="escalated" climbing: the local quant cannot follow the schema.
# result="failed": TOOLCALL_ESCALATE_ON_FAIL=false or the request was force-local.
# Confirm the declared tool names and that required fields match the schema.
```

</details>

<details>
<summary>Low cache-hit rate</summary>

The system prompt or the tools JSON changed between turns, or the gap was longer than the 30-minute cache TTL. The proxy logs `prefix drift` and a diff when the hash changes.

```bash
journalctl --user -u grok-proxy | grep 'prefix drift'
# Keep the system message and the tools array byte-stable.
# Do not put a timestamp, a random id, or a reordered tool list in the prefix.
# Confirm ERGO_MODEL_ID is global.amazon.ergo-1.0 or us.amazon.ergo-1.0.
```

</details>

<details>
<summary>Ergo returns HTTP 429 or times out</summary>

The ladder retries once with jitter, then serves the turn locally and labels it `FALLBACK`. A storm of 429s means the local route should be taking more of the easy turns, or you are in the peak window and want the queue.

```bash
# optional: serve easy peak-hour turns locally first
# ERGO_OFFPEAK_QUEUE=true
curl -sS http://127.0.0.1:8000/metrics | grep 'proxy_requests_total{route="fallback"}'
curl -sS http://127.0.0.1:8000/health
```

</details>

<details>
<summary>HTTP 503 context_overflow_local</summary>

After compression and the aggressive trim, the prompt is still larger than `LOCAL_NUM_CTX`. The body is `{"error":"context_overflow_local","detail":"..."}` and `Retry-After` is 5. Raising context costs KV cache. Check the VRAM estimate before you do that.

```bash
curl -sS -D - http://127.0.0.1:8000/health | head
# If headroom allows it:
# LOCAL_NUM_CTX=32768
# Otherwise shorten the tool outputs the agent is sending, or start a new thread.
```

</details>

<details>
<summary>Streaming tool calls never arrive in the client</summary>

Local tool turns are buffered on purpose. The client gets nothing until validation finishes, including the temperature-0 retry, which can take most of `LOCAL_TIMEOUT_SECONDS`. The stream then arrives as a short burst of SSE, not as tokens. If it never arrives, the local call failed and escalation is off, or both upstreams failed.

```bash
# Watch for the summary line. tool_calls=0 and a 502 means validation failed closed.
journalctl --user -u grok-proxy -f
curl -sS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"grok-proxy","stream":true,"messages":[{"role":"user","content":"read a.py"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],"tool_choice":"required"}'
```

</details>

<details>
<summary>Local model missing after reboot</summary>

Ollama does not keep a model loaded across a restart of the machine, and a user service does not start until you linger the user. `start.sh` refuses to boot the proxy when `GET /api/tags` does not list `LOCAL_MODEL_ID`. Pull it again and enable linger.

```bash
ollama pull "${LOCAL_MODEL_ID:-spark-x2.5-4b-q4}"
systemctl --user restart grok-proxy.service
loginctl enable-linger "$USER"
curl -sS http://127.0.0.1:11434/api/tags
```

</details>

## Project layout

```text
grok-proxy/
  proxy_server.py             FastAPI app, httpx, SSE, disconnects, request lifecycle
  config.py                   ProxyConfig, env checks, startup VRAM estimate
  toolcall.py                 Normalize, validate, repair, retry, escalate, SSE synthesize
  compression.py              Tool-output compression, verification, head+tail fallback
  history.py                  Structured compaction, long-context passthrough
  routing.py                  Complexity score and adaptive threshold JSON
  cache_guard.py              Canonical prefix, SHA-256, drift diff
  fallback.py                 Ladder, off-peak clock, savings and cost budget
  metrics.py                  Prometheus counters, gauges, 7-day cache warning
  requirements.txt            Pinned runtime dependencies
  start.sh                    Ollama, model, warmup, nvidia-smi, then uvicorn
  grok-proxy.service          systemd user unit
  grok-config.toml.snippet    Paste into ~/.grok/config.toml
  .env.example                Documented environment template, no secrets
  .gitignore                  Ignores .env and state/
  LICENSE                     MIT
  README.md                   This file
  tests/test_core.py          Unit and ASGI tests, no GPU required
```

## Security and privacy

> [!WARNING]
> `ERGO_API_KEY` is a secret. Do not commit `.env`, do not pass the key on the command line of a shared host, and do not log it. The proxy redacts the key at startup. Binding `PROXY_HOST=0.0.0.0` publishes an unauthenticated OpenAI endpoint on every interface. Bind `127.0.0.1` unless you mean to share it. Tool outputs can contain source code and credentials. Local compression sends those outputs to Ollama on the same machine. Ergo routes send the prompt off the machine. The proxy stores goal hashes, the canonical prefix, aggregate counters, and the savings total under `state/`. It does not store full prompts. Delete `state/` to wipe that.

The license is the MIT license in [LICENSE](LICENSE).
