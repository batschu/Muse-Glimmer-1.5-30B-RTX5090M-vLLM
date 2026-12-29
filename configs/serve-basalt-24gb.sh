#!/usr/bin/env bash
# Serve Meta Muse Glimmer 1.5 (30B + DFlash-2) v5 on Patched Basalt v0.12.0+ (d5f512f + 01-basalt-glimmer-v5.patch)
# Two verified 100%-in-24GB profiles (select via PROFILE=nvfp4 or PROFILE=stq):
#   - PROFILE=nvfp4 (default, Max Speed): Official Meta NVFP4 + --kv nvfp4 · 1M + Vision · 18.2 GiB idle (5.7 GiB free)
#     243.5 tok/s reasoning (245.7 pk, 250.1 pk on 512K int8!) · 217.6 T=1 code · 430.5 C=4 · 6,295 read · 3.8 s boot
#   - PROFILE=stq (Max Quality + 1M INT8): Dense STQ 3.50bpw-Attn4.00 + --kv int8 · 1M + Vision · 15.5 GiB idle (8.4 GiB free!)
#     −34.4% lower BF16 KLD vs NVFP4+--kv nvfp4 · 852K INT8+Vision needle PASS (2.37 GiB free!) · 223.9 reasoning · 381.8 C=4
set -euo pipefail

BASALT_DIR="${BASALT_DIR:-/opt/basalt-glimmer}"
PROFILE="${PROFILE:-nvfp4}"
PORT="${PORT:-8032}"
HOST="${HOST:-0.0.0.0}"

if [[ "$PROFILE" == "stq" ]]; then
  MODEL_PACK="${MODEL_PACK:-/srv/models/basalt/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt}"
  ALIAS="${ALIAS:-muse-glimmer-1.5-30b-stq350}"
  KV_TYPE="${KV_TYPE:-int8}"
  MAX_CTX="${MAX_CTX:-1048576}"
else
  MODEL_PACK="${MODEL_PACK:-/srv/models/basalt/Muse-Glimmer-1.5-30B-NVFP4.basalt}"
  ALIAS="${ALIAS:-muse-glimmer-1.5-30b-nvfp4}"
  KV_TYPE="${KV_TYPE:-nvfp4}"
  MAX_CTX="${MAX_CTX:-1048576}"
fi

# Temperature-Scaled All-4-Path + Batched C=4 Stanford Zero Entropy Speculation (ZE v3, arXiv:2612.25280, beta_eff = min(1.0, beta*T))
export BASALT_GLIMMER_ZE="${BASALT_GLIMMER_ZE:-1}"
export BASALT_GLIMMER_ZE_BETA="${BASALT_GLIMMER_ZE_BETA:-0.65}"
# Optional: BASALT_GLIMMER_TREE_NODES=24 (up to 32) or BASALT_GLIMMER_STQ_VERIFY_ROWS=64 for structured bursts
export BASALT_GLIMMER_TREE_NODES="${BASALT_GLIMMER_TREE_NODES:-16}"

exec "$BASALT_DIR/bin/basalt" serve "$MODEL_PACK" \
  --python "$BASALT_DIR/.venv/bin/python" \
  --alias "$ALIAS" \
  --host "$HOST" --port "$PORT" \
  --max-context "$MAX_CTX" \
  --vision dynamic \
  --max-running 4 \
  --kv "$KV_TYPE"
