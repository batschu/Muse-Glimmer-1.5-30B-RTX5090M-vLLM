#!/usr/bin/env bash
# Fast-start (4-5s cold boot, zero Docker) native llama.cpp alternative for 24 GB RTX 5090M.
# Built with stacked PRs #35154 (SWA KV types), #33537 (DFlash buffer fix), #35170 (vision), #31802 (fused quant KV MMA).
# Default profile: 384K context with Q8_0 global + F16 SWA KV (~22.6 GiB VRAM).
# For 768K context, pass CTX=786432 GLOBAL_KV=q4_1.
set -Eeuo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-/opt/llama.cpp-glimmer15/build/bin/llama-server}"
GGUF_DIR="${GGUF_DIR:-/srv/models/glimmer15/gguf}"
PORT="${PORT:-8033}"
CTX="${CTX:-393216}"
GLOBAL_KV="${GLOBAL_KV:-q8_0}"

exec "${LLAMA_SERVER}" \
  -m "${GGUF_DIR}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  -md "${GGUF_DIR}/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --mmproj "${GGUF_DIR}/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" \
  --alias muse-glimmer-1.5-30b-int4 \
  --host 127.0.0.1 --port "${PORT}" \
  -ngl all --spec-draft-ngl all \
  -fa on \
  -c "${CTX}" -np 4 -kvu \
  -b 2048 -ub 1024 \
  -ctk "${GLOBAL_KV}" -ctv "${GLOBAL_KV}" \
  --cache-type-k-swa f16 --cache-type-v-swa f16 \
  -ctkd q8_0 -ctvd q8_0 \
  --spec-draft-n-max 15 \
  --spec-draft-n-ubatch 64 \
  --spec-draft-sampling probabilistic \
  --jinja --reasoning-format auto \
  -t 8 -tb 16
