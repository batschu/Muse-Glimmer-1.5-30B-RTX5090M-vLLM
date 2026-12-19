#!/usr/bin/env bash
set -euo pipefail
URL="${1:-http://127.0.0.1:8032}"
MODEL="${2:-muse-glimmer-1.5-30b-nvfp4}"

echo "=== 1. Health check ==="
curl -sf "${URL}/health" && echo " OK"

echo "=== 2. Quick chat + DFlash-2 metrics check ==="
curl -sf "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Compute 7^2026 mod 100 and reply with the exact integer.\"}],
    \"max_tokens\": 1024,
    \"temperature\": 1.0,
    \"top_p\": 0.95,
    \"top_k\": 64,
    \"reasoning_effort\": \"low\"
  }" | python3 -c '
import sys, json
d = json.load(sys.stdin)
msg = d["choices"][0]["message"]
print("Content:", repr((msg.get("content") or "")[:160]))
print("Usage:", d.get("usage"))
if d.get("metrics"):
    m = d["metrics"]
    itl = m.get("mean_itl_ms")
    tps = (1000.0 / itl) if itl else None
    print(f"Pure decode: {tps:.1f} tok/s | Spec:", m.get("speculative_decoding"))
'
