#!/usr/bin/env bash
# Production launcher for Muse Glimmer 1.5 (30B NVFP4 + DFlash-2 + Vision) on 24 GB RTX 5090M.
# Uses our 24 GB Zero-Waste Hybrid KV layout (Target Global=nvfp4, Target SWA=fp8, DFlash-2=nvfp4)
# for 437,593 GPU KV tokens (384K verified context) with ~219-537 MiB scratch headroom.
set -Eeuo pipefail

MODEL_DIR="${MODEL_DIR:-/srv/models/glimmer15/nvfp4}"
DRAFT_DIR="${DRAFT_DIR:-/srv/models/glimmer15/nvfp4-assistant}"
IMAGE="${IMAGE:-muse-glimmer-1.5-rtx5090m:24gb}"
CACHE_VOLUME="${CACHE_VOLUME:-glimmer15-vllm-cache}"
PORT="${PORT:-8032}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
GPU="${GPU:-0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-393216}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-1900000000}"

docker volume create "$CACHE_VOLUME" >/dev/null

exec docker run --rm --name "muse-glimmer-1.5-24gb-${PORT}" \
  --gpus "device=${GPU}" --ipc=host -p "${BIND_ADDRESS}:${PORT}:8000" \
  -v "${MODEL_DIR}:/models/Muse-Glimmer-1.5-30B-NVFP4:ro" \
  -v "${DRAFT_DIR}:/models/Muse-Glimmer-1.5-30B-NVFP4-assistant:ro" \
  -v "${CACHE_VOLUME}:/root/.cache" \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0 \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  "${IMAGE}" \
  /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --served-model-name muse-glimmer-1.5-30b-nvfp4 \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs 4 \
  --kv-cache-memory "${KV_CACHE_MEMORY}" \
  --no-enable-extensible-kv-cache \
  --kv-cache-dtype nvfp4_swa_fp8 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --reasoning-parser muse_glimmer \
  --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer \
  --enable-per-request-metrics \
  --enable-prompt-tokens-details \
  --speculative-config '{"method":"dflash","model":"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15,"kv_cache_dtype":"nvfp4"}' \
  --per-request-spec-decode-metrics summary
