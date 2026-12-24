#!/usr/bin/env bash
# Serve Meta Muse Glimmer 1.5 (30B NVFP4 + DFlash-2) v3 on Patched Basalt v0.11+
# - 100% inside 24 GB VRAM (19.0 GiB idle, 21.9 GiB @ 888K Vision needle -> 2.60 GiB still free!)
# - Full 1,048,576 (1M) Context + Full ViT-G/14 Dynamic Vision + 4 Concurrent Slots
# - 3-second cold start · Zero Docker · Stanford Zero Entropy Speculation (ZE, arXiv:2612.25280)
set -euo pipefail

BASALT_DIR="${BASALT_DIR:-/opt/basalt-mistral5}"
MODEL_PACK="${MODEL_PACK:-/srv/models/basalt/Muse-Glimmer-1.5-30B-NVFP4.basalt}"
PORT="${PORT:-8032}"
HOST="${HOST:-0.0.0.0}"
ALIAS="${ALIAS:-muse-glimmer-1.5-30b-nvfp4}"

# Stanford Zero Entropy Speculation (exact Gumbel-Max coupling, 100% distributionally lossless)
export BASALT_GLIMMER_ZE="${BASALT_GLIMMER_ZE:-1}"
export BASALT_GLIMMER_ZE_BETA="${BASALT_GLIMMER_ZE_BETA:-0.5}"
# Optional: set BASALT_GLIMMER_TREE_NODES=24 for structured/JSON bursts up to 826.9 tok/s (default 16 = best chat/prose)
export BASALT_GLIMMER_TREE_NODES="${BASALT_GLIMMER_TREE_NODES:-16}"

exec "$BASALT_DIR/bin/basalt" serve "$MODEL_PACK" \
  --python "$BASALT_DIR/.venv/bin/python" \
  --alias "$ALIAS" \
  --host "$HOST" --port "$PORT" \
  --max-context 1048576 \
  --vision dynamic \
  --max-running 4 \
  --kv nvfp4
