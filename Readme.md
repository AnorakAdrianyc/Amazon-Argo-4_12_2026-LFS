# grok-proxy (Amazon Ergo + Local Ollama Router)

An OpenAI-compatible hybrid local-cloud inference proxy designed for agentic coding workflows (such as Grok Build). It pairs a VRAM-constrained local Ollama model (**~4 GB VRAM budget**) with a cloud endpoint (**Amazon Ergo**), using deterministic JSON/regex tool-call repair, bounded retries, prompt-prefix caching, and adaptive circuit-breaking to keep agent loops fast, inexpensive, and schema-valid.

---

## Key Features

* **Hybrid Complexity & Health Routing:** Routes routine turns and simple tool calls to local Ollama while escalating complex prompts—or any request when rolling 50-turn local failure rates exceed **10%**—to Amazon Ergo.
* **Zero-Token Deterministic Repair:** Strips markdown code fences, balances truncated JSON brackets, and extracts tool calls via regex in **less than 1 ms** on CPU before spending retry tokens.
* **Bounded Self-Correction Loop:** Feeds explicit JSON schema validation errors back to the local model up to `MAX_RETRIES`, falling back cleanly to the cloud endpoint if validation still fails.
* **Mini PC VRAM Lifecycle Management:** Uses `LOCAL_KEEP_ALIVE` to hold weights in VRAM during active coding bursts and automatically evict them back to SSD storage when idle (dropping GPU usage to **0 MiB**).
* **Prompt-Prefix Caching:** Preserves stable system prompts and tool schemas at the prefix boundary to maximize KV-cache reuse across multi-turn tool-calling loops.

---

## Documentation

* **[System Architecture & Flow Diagrams](docs/ARCHITECTURE.md)** — Mermaid flowcharts and sequence diagrams covering request routing, deterministic tool-call repair, bounded retries, and cloud escalation.
* **[VRAM Management & Semantic Routing Guide](docs/VRAM_AND_SEMANTIC_ROUTING.md)** — Mini PC SSD offloading instructions (`keep_alive`, sleep/wake toggles) and roadmap for CPU-bound ONNX semantic routing + SQLite episodic failure memory.

---

## VRAM & Resource Budget

Designed to run reliably alongside desktop workloads on a Mini PC without starving system memory or GPU VRAM:

| Component | Runtime Target | Active Footprint | Idle Footprint |
| :--- | :--- | :--- | :--- |
| **Local LLM (Ollama)** | Discrete GPU or AMD/Intel iGPU | ~3.5 – 4.0 GB VRAM | **0 MB VRAM** (evicted to SSD after `LOCAL_KEEP_ALIVE`) |
| **`grok-proxy` Middleware** | Python / System RAM | ~60 – 120 MB RAM | ~60 MB RAM |
| **Semantic Router *(Planned)*** | CPU ONNX (`CPUExecutionProvider`) | ~35 – 280 MB RAM (0 MB VRAM) | ~35 – 280 MB RAM |

---

## Quick Start & Setup

### 1. Prerequisites
* **Ollama** installed and running locally (`http://localhost:11434`) with your quantized coding model pulled.
* **Python 3.10+** (or your configured runtime environment for `proxy_server.py`).
* Valid **Amazon Ergo** API credentials for cloud fallback.

### 2. Configure Environment
Copy the example environment file and configure your local model ID, VRAM keep-alive timeout, and cloud endpoint credentials:

```bash
cp .env.example .env

Recommended .env defaults for Mini PC VRAM efficiency:

Ini, TOML
# Local Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
LOCAL_MODEL_ID=qwen2.5-coder:7b-instruct-q4_K_M
LOCAL_KEEP_ALIVE=3m

# Cloud Fallback Endpoint (Amazon Ergo)
CLOUD_API_BASE=https://your-amazon-ergo-endpoint/v1
CLOUD_API_KEY=your_api_key_here
CLOUD_MODEL_ID=amazon-ergo-default

# Proxy & Reliability Guardrails
PROXY_PORT=8080
MAX_RETRIES=2
FAILURE_WINDOW_SIZE=50
FAILURE_RATE_THRESHOLD=0.10
3. Start the Proxy
Bash
chmod +x start.sh
./start.sh
Or run as a background user service with systemd:

Bash
systemctl --user enable --now grok-proxy.service
4. Point Your Coding Client to the Proxy
Configure your OpenAI-compatible client (e.g., Grok Build) to use the local proxy endpoint:

Base URL: http://localhost:8080/v1

API Key: local-proxy (or any non-empty string; authentication to Amazon Ergo is handled by the proxy)

Managing VRAM on a Mini PC
When switching away from coding to GPU-heavy tasks, you can immediately evict the model from VRAM back to your SSD without waiting for LOCAL_KEEP_ALIVE to expire:

Bash
# Instant Unload: Free VRAM immediately (weights remain safely on SSD)
curl -s http://localhost:11434/api/generate -d '{"model": "'"$LOCAL_MODEL_ID"'", "keep_alive": 0}' > /dev/null
systemctl --user stop grok-proxy.service

# Instant Wake: Reload model into VRAM and resume routing
systemctl --user start grok-proxy.service
Verify current GPU allocation anytime with ollama ps or nvidia-smi.


---

### Commit All Documentation Files to GitHub

If you have created `README.md`, `docs/ARCHITECTURE.md`, and `docs/VRAM_AND_SEMANTIC_ROUTING.md` locally, commit and push them together:

```bash
git add README.md docs/ARCHITECTURE.md docs/VRAM_AND_SEMANTIC_ROUTING.md
git commit -m "docs: add root README, architecture diagrams, and VRAM management guide"
git push origin main