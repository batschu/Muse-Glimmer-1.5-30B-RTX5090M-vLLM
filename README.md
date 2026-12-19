# Muse Glimmer 1.5 (30B) on a 24 GB RTX 5090M

A practical, reproducible **v2** recipe for running Meta's **Muse Glimmer 1.5 30B** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) — with its bundled **DFlash-2** 15-token drafter, **native BF16 SWA + NVFP4 Global KV**, full **ViT-G/14 Vision**, strict `json_schema` outputs, and **512K verified context (or full 1M context in `TEXT_ONLY=1` mode)** — **100% inside 24 GB of VRAM** on a single **RTX 5090 Laptop GPU (175 W)** (tested on an Olares One; works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/muse-glimmer-1.5-30b-rtx5090m/
- **Model:** 29.6B dense multimodal (27.8B LLM + 1.8B ViT-G/14 Vision) · Official Meta QAT **NVFP4** weights (zero extra quantization loss) · DFlash-2 drafter
- **Winning Engine (v2):** **vLLM `v0.36.0rc1`** + [PR `#75696`](https://github.com/vllm-project/vllm/pull/75696) + [`@mxfp0`](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090) v2 fusions, SM120 XQA split fix & API patches + **our 24 GB fixes** ([`image/patch_glimmer_24gb.py`](image/patch_glimmer_24gb.py))
- **Fast-Start Alternative:** **`llama.cpp`** + Meta QAT `INT4-Q4_K` + 4 stacked PRs ([`patches/`](patches/)) — boots in **4 seconds**, fits up to **768K context** in 24 GB VRAM with zero Docker

---

## Why This v2 Setup Matters

32 GB desktop RTX 5090 recipes for Muse Glimmer 1.5 NVFP4 crash immediately with a CUDA OOM on 24 GB GPUs. Combining our **24 GB VRAM fixes** with **`@mxfp0`'s v2 SM120 kernel fusions, dynamic XQA split clamping (auto-scaled to 82 SMs), `BLNHC` zero-padding layout, and probabilistic/block DFlash-2** unlocks two complete 24 GB modes — both strictly at Meta's official QAT precision:

### Profile A — Default with Full 4-Image Vision (**512K Verified Context**)
- **189.7 tok/s** reasoning (`T=1.0`, peak **194.3 tok/s**, **+34% over v1**) · **186.8 tok/s** code (`T=1.0`) · **195.8 tok/s** greedy (`T=0`)
- **4,363 tok/s** prompt reading (`202K` read in 98 s at `2,054 tok/s`) · **86–90 ms** TTFT (`−25%` vs v1)
- **528,635 GPU KV tokens (512K)** with **native BF16 SWA/drafter KV**, **0% global padding waste**, and **64-token** prefix-cache granularity
- **502,349-token Needle-in-a-Haystack PASS**, Vision (shapes + OCR), Tools (`0` spurious), strict `json_schema` & `usage.reasoning_tokens` PASS (`23.85 / 24.46 GB` peak, `0` OOMs)

### Profile B — `TEXT_ONLY=1` (**Full 1,048,576 / 1M Context Inside 24 GB VRAM!**)
- Drops the ~1.6 GiB ViT-G/14 vision tower (`--language-model-only`) and caps prefill chunks to `1024` tokens
- **1,083,007 GPU KV tokens (`1.03×` full 1M context)** with **native BF16 SWA/drafter KV** inside **23.85 GB peak VRAM**
- **198.5 tok/s** greedy (`63.7 ms` TTFT) · **184.7 tok/s** reasoning (`T=1.0`) · **482.8 tok/s across 4 parallel streams** (`134.8 tok/s` per user)

---

## Head-to-Head Engine Comparison (24 GB RTX 5090M @ 175 W)

Every run below was measured on the **exact same machine** (Olares One, RTX 5090M 24 GB / 82 SMs @ 175 W, driver `595.112.07`, CUDA 13.2), strictly `>= FP4`, using Meta's recommended sampling (`T=1.0, top_p=0.95, top_k=64`) plus greedy (`T=0`):

| Engine & Profile | Boot | Context (24 GB) | Reasoning (`T=1`) | Code (`T=1`) | Code (`T=0`) | 6.5K / 101K Read | 4 Parallel Users |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM v2 · Vision (Default Winner)**<br><sub>BLNHC · BF16 SWA + NVFP4 Global · Prob/Block DFlash-2</sub> | 36 s *(warm)* | **512K** *(529K pool)* | **189.7 tok/s** *(194.3 peak)* | **173.5 tok/s** *(186.8 peak)* | **193.3 tok/s** *(195.8 peak)* | **4,363 / 2,840 tok/s** *(2,054 @ 202K)* | **428.5 tok/s** *(126.0/stream)* |
| **vLLM v2 · `TEXT_ONLY=1` (Full 1M)**<br><sub>BLNHC · BF16 SWA + NVFP4 Global · `--language-model-only`</sub> | 35 s *(warm)* | **1M** *(1,083K pool)* | **184.7 tok/s** | **172.8 tok/s** | **198.5 tok/s** *(63.7 ms TTFT)* | **4,258 / 3,392** *(51K)* | **482.8 tok/s** *(134.8/stream)* |
| vLLM v1 · Zero-Waste `LBNHC` (Prior)<br><sub>FP8 SWA + NVFP4 Drafter · Greedy DFlash-2</sub> | 43 s *(warm)* | 384K *(438K pool)* | 141.6 tok/s | 163.7 tok/s | 192.7 tok/s *(199.4 peak)* | 4,013 / 2,750 tok/s | 444.0 tok/s *(126.5/stream)* |
| vLLM v1 · `mxfp0` v1 FP8 Drafter<br><sub>Same 1.77 GiB KV · 43.75% pad waste</sub> | 43 s *(warm)* | 224K *(239K pool)* | 150.4 tok/s | 135.9 tok/s | 187.6 tok/s | — | — |
| **`llama.cpp` + Meta QAT `INT4-Q4_K` (Prob.)**<br><sub>4 stacked PRs · `q4_1`/`f16` KV · Zero Docker</sub> | **4 s** | **768K** *(21.9 GB)* | 137.8 tok/s | 150.1 tok/s | 156.3 tok/s | — | — |
| **`llama.cpp` + Meta QAT `INT4-Q4_K`**<br><sub>4 stacked PRs · `q8_0`/`f16` KV · Vision</sub> | **5 s** | 384K *(23.0 GB)* | 127.2 tok/s | 134.3 tok/s | 154.7 tok/s *(161.3 peak)* | 1,807 / 1,432 tok/s | 259.4 tok/s *(75.3/stream)* |
| **`llama.cpp` + Unsloth `NVFP4.gguf`**<br><sub>4 stacked PRs · W4A4 Blackwell FP4 · Vision</sub> | **3 s** | 384K *(22.6 GB)* | 115.2 tok/s | 124.2 tok/s | 144.6 tok/s | 2,880 / 2,031 tok/s | 318.5 tok/s *(95.2/stream)* |
| Baseline Without DFlash-2 (vLLM & `llama.cpp`)<br><sub>Raw 30B dense GDDR7 bandwidth ceiling</sub> | — | — | 41.3 tok/s | 41.4 tok/s | 41.5 tok/s | — | — |

**Key Takeaways:**
- **v2 vs v1 on 24 GB:** Probabilistic/block DFlash-2 + SM120 fusions jump `T=1.0` Reasoning from `141.6 → 189.7 tok/s` (**+34%**), cut short-prompt TTFT by **25%** (`120 → 89 ms`), lift prompt reading **+9%** (`4,013 → 4,363 tok/s`), and expand Vision context from `384K → 512K` while upgrading all 39 SWA layers + drafter from FP8 to **native BF16**.
- **Full 1M context in 24 GB VRAM:** Setting `TEXT_ONLY=1` reclaims the ~1.6 GiB vision tower and unlocks **1,083,007 GPU KV tokens (1.03× 1M)** + **482.8 tok/s (`C=4`)** inside a single 24 GB laptop GPU.
- **`llama.cpp` remains the instant-boot runner-up:** Boots in **4 seconds** with zero Docker and reaches **150.1 tok/s** code / **768K context** (`--spec-draft-sampling probabilistic`).

---

## What Makes 24 GB VRAM Work (Our Fixes + `@mxfp0` v2)

| Layer | Fix | Impact on 24 GB RTX 5090M (82 SMs) |
| --- | --- | --- |
| **Our 24 GB Patch** (`patch_glimmer_24gb.py`) | **Eliminate 5.02 GiB phantom DFlash init allocation** | Upstream `qwen3_dflash.py` allocates unused 2.51 GiB BF16 `embed_tokens` + 2.51 GiB `lm_head` on GPU and deletes them 50 ms later. Deferring both saves **5.02 GiB peak init VRAM** and prevents instant OOM on 24 GB cards. |
| **Our 24 GB Config** (`serve-vllm-24gb.sh`) | **Non-extensible KV + explicit 24 GB batch/KV sizing** | vLLM's default `extensible_kv_cache` double-counted 1.77 GiB of warmup memory (leaving `0.0 GiB` KV). Using `--no-enable-extensible-kv-cache` + `--kv-cache-memory` (`2.55 GB` Vision / `4.70 GB` 1M Text-Only) and capping `--max-num-batched-tokens` (`2048` Vision / `1024` 1M Text-Only instead of desktop `4096`) prevents prefill SwiGLU OOMs. |
| **`@mxfp0` v2** (`patch_muse_fusions.py`) | **QKV+Gate fusion, Triton in-place softcap, DFlash K/V-only** | Fuses 52 `qkv+gate` projections, eliminates 3 out-of-place `[M, 202048]` logit allocations (saving peak activation VRAM!), and cuts 2/3 wasted Q reads in DFlash-2. |
| **`@mxfp0` v2** (`patch_xqa_splits.py`) | **Dynamic SM120 XQA split clamping** | Dynamically scales from `sm_count` (82 SMs on 5090M): cuts speculative XQA from 41 splits (8 waves) down to `10` splits (`C=1`) / `2` splits (`C=4`). |
| **`@mxfp0` v2** (`BLNHC` + `probabilistic/block`) | **Zero-padding BF16-SWA KV + Meta block rejection** | Packs NVFP4 global + BF16 SWA with 0% padding waste and 64-token prefix caching; probabilistic/block DFlash-2 boosts `T=1.0` reasoning by **+34%**. |
| **`@mxfp0` v2** (`patch_muse_api.py`) | **API & structured output fixes** | Fixes strict `response_format: json_schema` after reasoning, `usage.reasoning_tokens` (was `0`), Anthropic `thinking.budget_tokens`, and `/v1/messages` prefix caching. |

---

## Real-World Verification (v2 · 512K Vision Profile)

All checks ran live against our 24 GB vLLM v2 server (`528,635` KV tokens, `23,852 / 24,463 MiB` peak, `65 °C`, `0` OOMs):

| Check | Result | Notes |
| --- | :---: | --- |
| **Math Reasoning** (`7^2026 mod 100`) | **PASS** | Exact answer `49` with full modular proof |
| **Executable Python Code** (`O(n log n)` LIS) | **PASS** | `4/4` unit tests executed cleanly |
| **German Logic Trap & Technical Prose** | **PASS** | Correct deduction · **0 CJK character leaks** |
| **OpenAI Tool Calling** (positive + negative) | **PASS** | Clean `get_weather("Berlin")` call · **0 spurious calls** on math |
| **Strict `json_schema` + `reasoning_tokens`** *(v2)* | **PASS** | Valid JSON `{"city":"Berlin","population_millions":3.7}` · `reasoning_tokens: 101` |
| **Vision** (geometric layout + OCR receipt) | **PASS** | Exact shapes/positions & exact `MG-7419 / $284.50 / APPROVED` |
| **Needle-in-a-Haystack @ 98,432 tok** | **PASS** | Exact code `GLIMMER-482900` in 34.8 s |
| **Needle-in-a-Haystack @ 502,349 tok (512K class)** | **PASS** | Exact code `GLIMMER-483037` in 447.3 s · 133 MiB VRAM still free |

Raw JSON receipts for v1, v2 (512K Vision & 1M Text-Only), and `llama.cpp` live in [`results/`](results/).

---

## Good to Know (Honest Caveats)

- **Don't copy 32 GB `--max-num-batched-tokens 4096` onto 24 GB:** On 24 GB VRAM, keep `2048` for the 512K Vision profile (`493 MiB` free → `133 MiB` free at 502K needle peak) and `1024` for the 1M Text-Only profile (`223 MiB` free → `139 MiB` free under `C=4` + 51K prefill). Using `2048` on 1M Text-Only OOMs on the first 4K prefill chunk.
- **Give Muse Glimmer room to think:** Default `reasoning_effort` is `xhigh` and the model always reasons before answering. Pass `reasoning_effort: "low"` for snappy chat/code APIs and set `max_tokens >= 1024` (or `2048+` for `high`).
- **First v2 boot compiles kernels (~2.5 min):** Mount a persistent Docker volume (`glimmer15-vllm-v2-cache`) to `/root/.cache`; warm restarts take only **~35 seconds**. Use a fresh cache volume if upgrading from v1.

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell)

### Option A — Winning vLLM v2 Setup (512K Vision or Full 1M Text-Only)

```bash
# 1. Unlock full 175 W GPU & CPU speed (Olares One)
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service

# 2. Download official Meta NVFP4 weights (16.21 GiB) + DFlash-2 drafter (1.74 GiB)
mkdir -p /srv/models/glimmer15/nvfp4 /srv/models/glimmer15/nvfp4-assistant
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --local-dir /srv/models/glimmer15/nvfp4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /srv/models/glimmer15/nvfp4-assistant

# 3. Build the 24 GB v2 patched vLLM image
docker build -t muse-glimmer-1.5-rtx5090m:24gb-v2 ./image

# 4a. Default: Full 4-Image Vision + 512K Verified Context (529K KV pool)
bash configs/serve-vllm-24gb.sh

# 4b. Or Text-Only: Full 1,048,576 (1M) Context in 24 GB VRAM (1,083K KV pool, 483 tok/s C=4)
TEXT_ONLY=1 bash configs/serve-vllm-24gb.sh

# 5. Smoke test
bash scripts/smoke-test.sh http://127.0.0.1:8032 muse-glimmer-1.5-30b-nvfp4
```

### Option B — Fast-Start Native `llama.cpp` (4 s Cold Start · 150 tok/s · Up to 768K Context)

```bash
git clone https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp-glimmer15
cd /opt/llama.cpp-glimmer15 && git checkout e922afc6eaaf
git apply /path/to/patches/llamacpp-pr35154-swa-kv.diff
git apply /path/to/patches/llamacpp-pr33537-dflash-reserve.diff
git apply /path/to/patches/llamacpp-pr35170-vision-video.diff
git apply --exclude='tests/*' /path/to/patches/llamacpp-pr31802-fused-quant-kv.diff

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120a-real" -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1"
cmake --build build -j"$(nproc --ignore=2)" --target llama-server llama-bench

huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --local-dir /srv/models/glimmer15/gguf

bash configs/serve-llamacpp-24gb.sh
# Or for 768K context in 24 GB VRAM:
CTX=786432 GLOBAL_KV=q4_1 bash configs/serve-llamacpp-24gb.sh
```

---

## Copy-Paste AI-Agent Install Prompt

```text
Set up Muse Glimmer 1.5 (30B NVFP4 + DFlash-2) v2 on this 24 GB NVIDIA Blackwell (SM120) machine using the batschu AI Lab recipe:
https://github.com/batschu/Muse-Glimmer-1.5-30B-RTX5090M-vLLM

Steps:
1. On Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor). Verify Docker + NVIDIA Container Toolkit.
2. Download meta-models/Muse-Glimmer-1.5-30B-NVFP4 (rev 10be8b0abc62ea899ac715f7d9ad29517b203604) to /srv/models/glimmer15/nvfp4 and meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (rev 29586efd3008f8df8f0c6fd573ec283e3cd85e43) to /srv/models/glimmer15/nvfp4-assistant.
3. Build the 24 GB v2 patched vLLM image from ./image/Dockerfile (`docker build -t muse-glimmer-1.5-rtx5090m:24gb-v2 ./image`), stacking PR #75696, mxfp0 v2 fusions/XQA/API patches, and our patch_glimmer_24gb.py (-5.02 GiB DFlash init OOM fix).
4. Start the server with configs/serve-vllm-24gb.sh (default: 512K Vision + BF16 SWA, --max-num-batched-tokens 2048, --kv-cache-memory 2550000000; or set TEXT_ONLY=1 for full 1,048,576 1M context with --max-num-batched-tokens 1024 and --kv-cache-memory 4700000000). First boot caches JIT into glimmer15-vllm-v2-cache (~2.5 min; ~35 s warm thereafter).
5. Run scripts/smoke-test.sh and scripts/verify_glimmer.py to confirm 529K/1.08M KV pool, 185-199 tok/s decode, strict json_schema, vision, tools, and long-context recall.
```

---

## Credits

- **Model & Official Checkpoints:** Meta Superintelligence Labs ([`meta-models`](https://huggingface.co/meta-models) · [@AIatMeta](https://x.com/AIatMeta)) — [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), and [`Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
- **v2 Fusions, SM120 XQA Split Fix, API Patches & 32 GB Recipe:** Herlon Aguiar ([@mxfp0](https://x.com/mxfp0) · [`mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090`](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090), commit `3fef5e91`)
- **vLLM & Muse Glimmer 1.5 Engine Support:** [@vllm_project](https://x.com/vllm_project) & [@ruanslv](https://github.com/ruanslv) (vLLM PR [#75696](https://github.com/vllm-project/vllm/pull/75696)) · FlashInfer (`flashinfer-ai`)
- **`llama.cpp` Comparison & Stacked PR Authors:**
  - Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
  - [@ruanslv](https://github.com/ruanslv) — PRs [#35153](https://github.com/ggml-org/llama.cpp/pull/35153) (Glimmer 1.5 vision/mtmd) & [#35154](https://github.com/ggml-org/llama.cpp/pull/35154) (`--cache-type-k-swa / --cache-type-v-swa`)
  - [@LLLeix](https://github.com/LLLeix) — PR [#33537](https://github.com/ggml-org/llama.cpp/pull/33537) (DFlash reserve buffer bloat fix)
  - Mike ([@Vect0rM](https://x.com/Vect0rM) · [GitHub](https://github.com/Vect0rM)) — PR [#35170](https://github.com/ggml-org/llama.cpp/pull/35170) (Muse Glimmer vision/video frame fix)
  - Javier Argomedo ([@diabluz](https://github.com/diabluz)) — PR [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) (fused quantized KV MMA flash-attention)
  - Unsloth AI ([@unslothai](https://x.com/unslothai) · [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)) for the `NVFP4.gguf` benchmark checkpoint
