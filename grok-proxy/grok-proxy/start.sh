#!/usr/bin/env bash
# Preflight for the local model, then the proxy.
# Aborts when the Ollama process is using more than 4096 MiB after warmup
# unless ALLOW_VRAM_OVERAGE=1.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

: "${LOCAL_MODEL_ID:=spark-x2.5-4b-q4}"
: "${LOCAL_NUM_CTX:=16384}"
: "${LOCAL_NUM_GPU:=-1}"
: "${LOCAL_KV_CACHE_TYPE:=q8_0}"
: "${LOCAL_KEEP_ALIVE:=30m}"
: "${PROXY_PORT:=8000}"
: "${PROXY_HOST:=0.0.0.0}"

export OLLAMA_KV_CACHE_TYPE="${LOCAL_KV_CACHE_TYPE}"
export LOCAL_MODEL_ID LOCAL_NUM_CTX LOCAL_NUM_GPU LOCAL_KEEP_ALIVE

echo "grok-proxy preflight model=${LOCAL_MODEL_ID} ctx=${LOCAL_NUM_CTX} kv=${LOCAL_KV_CACHE_TYPE}"

if ! curl -sf --max-time 5 http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Ollama is not running at http://127.0.0.1:11434. Start it with: ollama serve" >&2
  exit 1
fi

python3 - <<'PY'
import json
import os
import sys
import urllib.request

model = os.environ["LOCAL_MODEL_ID"]
with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as resp:
    payload = json.load(resp)
names = [item.get("name", "") for item in payload.get("models", [])]

def present(wanted: str, known: list[str]) -> bool:
    base = wanted.split(":")[0]
    for name in known:
        tag = name.split(":")[0]
        if name == wanted or tag == wanted or tag == base or name.startswith(wanted + ":"):
            return True
    return False

if not present(model, names):
    print(f"model {model} is not pulled. Run: ollama pull {model}", file=sys.stderr)
    print("pulled:", ", ".join(names) or "(none)", file=sys.stderr)
    sys.exit(1)
print("model present:", model)
PY

echo "warmup keep_alive=${LOCAL_KEEP_ALIVE}"
WARMUP_JSON="$(python3 - <<'PY'
import json
import os

print(json.dumps({
    "model": os.environ["LOCAL_MODEL_ID"],
    "messages": [{"role": "user", "content": "Reply with the single word pong."}],
    "stream": False,
    "keep_alive": os.environ.get("LOCAL_KEEP_ALIVE", "30m"),
    "options": {
        "num_ctx": int(os.environ.get("LOCAL_NUM_CTX", "16384")),
        "num_gpu": int(os.environ.get("LOCAL_NUM_GPU", "-1")),
        "temperature": 0,
    },
}))
PY
)"

curl -sf --max-time 180 http://127.0.0.1:11434/api/chat \
  -H "Content-Type: application/json" \
  -d "${WARMUP_JSON}" \
  -o /tmp/grok-proxy-warmup.json

python3 - <<'PY'
import json
body = json.load(open("/tmp/grok-proxy-warmup.json", encoding="utf-8"))
content = (body.get("message") or {}).get("content") or ""
print("warmup ok:", content.strip().splitlines()[0][:80] if content else "(empty)")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  sleep 1
  used="$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader,nounits \
    | awk -F, 'BEGIN{s=0} tolower($1) ~ /ollama/ {gsub(/ /, "", $2); s+=$2} END{printf "%d", s}')"
  echo "ollama VRAM after warmup: ${used} MiB (cap 4096)"
  if [[ "${used}" -eq 0 ]]; then
    echo "WARNING: nvidia-smi did not report an Ollama process. Check the name and that the model stayed resident (LOCAL_KEEP_ALIVE)." >&2
  fi
  if [[ "${used}" -gt 4096 ]]; then
    echo "WARNING: Ollama is using ${used} MiB, over the 4GB budget." >&2
    if [[ "${ALLOW_VRAM_OVERAGE:-0}" != "1" ]]; then
      echo "Aborting. Lower LOCAL_NUM_CTX first, or set ALLOW_VRAM_OVERAGE=1 to start anyway." >&2
      exit 1
    fi
    echo "ALLOW_VRAM_OVERAGE=1 set; continuing despite the VRAM warning." >&2
  fi
else
  echo "WARNING: nvidia-smi not found; skipping the post-warmup VRAM check." >&2
fi

mkdir -p "${PROXY_STATE_DIR:-state}"
level="${LOG_LEVEL:-info}"
exec python3 -m uvicorn proxy_server:app --host "${PROXY_HOST}" --port "${PROXY_PORT}" --log-level "${level,,}"
