#!/usr/bin/env bash
# Production v2 launcher for Muse Glimmer 1.5 (30B NVFP4 + DFlash-2) on 24 GB RTX 5090M.
#
# Default (TEXT_ONLY=0): Full 4-image Vision + 512K verified context (528,635 GPU KV tokens),
#   BLNHC layout with NVFP4 global + native BF16 SWA/drafter KV, probabilistic/block DFlash-2.
# Text-only (TEXT_ONLY=1): Full 1,048,576 (1M) context (1,083,007 GPU KV tokens) with native
#   BF16 SWA/drafter KV inside 24 GB VRAM (482.8 tok/s C=4, 198.5 tok/s greedy).
set -Eeuo pipefail

MODEL_DIR="${MODEL_DIR:-/srv/models/glimmer15/nvfp4}"
DRAFT_DIR="${DRAFT_DIR:-/srv/models/glimmer15/nvfp4-assistant}"
IMAGE="${IMAGE:-muse-glimmer-1.5-rtx5090m:24gb-v2}"
CACHE_VOLUME="${CACHE_VOLUME:-glimmer15-vllm-v2-cache}"
PORT="${PORT:-8032}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
GPU="${GPU:-0}"
TEXT_ONLY="${TEXT_ONLY:-0}"

if [[ "${TEXT_ONLY}" == "1" ]]; then
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
  KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-4700000000}"
  MM_ARGS=(--language-model-only)
else
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
  KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-2550000000}"
  MM_ARGS=(--limit-mm-per-prompt '{"image":4,"video":0}' --skip-mm-profiling)
fi

docker volume create "$CACHE_VOLUME" >/dev/null

exec docker run --rm --name "muse-glimmer-1.5-24gb-${PORT}" \
  --gpus "device=${GPU}" --ipc=host -p "${BIND_ADDRESS}:${PORT}:8000" \
  -v "${MODEL_DIR}:/models/Muse-Glimmer-1.5-30B-NVFP4:ro" \
  -v "${DRAFT_DIR}:/models/Muse-Glimmer-1.5-30B-NVFP4-assistant:ro" \
  -v "${CACHE_VOLUME}:/root/.cache" \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0 \
  -e VLLM_KV_CACHE_LAYOUT=BLNHC \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  "${IMAGE}" \
  /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --served-model-name muse-glimmer-1.5-30b-nvfp4 \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs 4 \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --kv-cache-memory "${KV_CACHE_MEMORY}" \
  --no-enable-extensible-kv-cache \
  --kv-cache-dtype nvfp4 \
  --kv-cache-dtype-skip-layers sliding_window \
  "${MM_ARGS[@]}" \
  --reasoning-parser muse_glimmer \
  --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer \
  --enable-per-request-metrics \
  --enable-prompt-tokens-details \
  --speculative-config '{"method":"dflash","model":"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15,"draft_sample_method":"probabilistic","draft_temperature_scale":1.0,"rejection_sample_method":"block"}' \
  --per-request-spec-decode-metrics summary
