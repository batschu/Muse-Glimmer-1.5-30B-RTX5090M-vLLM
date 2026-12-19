# Muse Glimmer 1.5 (30B) on a 24 GB RTX 5090M

A practical, reproducible recipe for running Meta's **Muse Glimmer 1.5 30B** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) — with its bundled **DFlash-2** 15-token drafter, full **ViT-G/14 Vision**, tool calling, and **384K verified context** — **100% inside 24 GB of VRAM** on a single **RTX 5090 Laptop GPU (175 W)** (tested on an Olares One; works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/muse-glimmer-1.5-30b-rtx5090m/
- **Model:** 29.6B dense multimodal (27.8B LLM + 1.8B ViT-G/14 Vision) · Official Meta QAT **NVFP4** weights (no extra quantization loss) · DFlash-2 drafter
- **Winning Engine:** **vLLM `v0.36.0rc1`** + [PR `#75696`](https://github.com/vllm-project/vllm/pull/75696) + [`mxfp0`](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090) NVFP4 KV-page patch + **our 2 custom 24 GB patches** ([`image/patch_glimmer_24gb.py`](image/patch_glimmer_24gb.py))
- **Fast-Start Alternative:** **`llama.cpp`** + Meta QAT `INT4-Q4_K` + 4 stacked PRs ([`patches/`](patches/)) — boots in **4 seconds**, fits up to **768K context** in 24 GB VRAM with zero Docker

---

## Why This Setup Matters

Community vLLM recipes for Muse Glimmer 1.5 NVFP4 were built for 32 GB desktop RTX 5090 cards (`~29.8 GB` peak VRAM) and crash immediately with a CUDA OOM on 24 GB GPUs.

We tracked down **three specific 24 GB memory bugs/bottlenecks** in vLLM and fixed them cleanly — bringing the full official **NVFP4 model + DFlash-2 drafter + Vision (up to 4 images) + 384K verified context** entirely inside **23.7 GB VRAM** with **zero extra quantization loss**:

- **163–199 tok/s** single-stream code decode (`4.0–4.8×` faster than without DFlash-2)
- **444 tok/s** across **4 parallel streams** (`126.5 tok/s` per user)
- **4,013 tok/s** cold prompt reading (`202K` tokens read in 100 s at `2,003 tok/s`)
- **437,593 GPU KV tokens** in just **1.77 GiB KV VRAM** (**+82.9% more context** in the exact same memory vs. `mxfp0`'s FP8 drafter layout)
- **10/10 verification passed:** Math, executable Python, German logic & clean German (`0` CJK leaks), Tool Calling (`0` spurious calls), Vision (shapes + OCR), and Needle-in-a-Haystack up to **393,132 actual tokens (99.98% of 384K)**

---

## Which Engine Is Fastest? (Head-to-Head on 24 GB RTX 5090M)

All runs below were measured on the **exact same machine** (Olares One, RTX 5090M 24 GB @ 175 W, driver `595.112.07`, CUDA 13.2, Core Ultra 9 275HX), strictly using **`>= FP4`** official/community checkpoints and Meta's recommended sampling (`T=1.0, top_p=0.95, top_k=64`) plus greedy (`T=0`):

| Engine & Checkpoint | Cold Start | Context (24 GB) | Reasoning (`T=1`) | Code (`T=1`) | Code (`T=0`) | 6.5K / 101K Read | 4 Parallel Users |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM `24gb` (Our Zero-Waste Hybrid)**<br><sub>Meta NVFP4 + DFlash-2 (`nvfp4`) + Vision</sub> | ~43 s *(warm)* | **384K** *(438K pool)* | **141.6 tok/s** | **163.7 tok/s** | **192.7 tok/s** *(199.4 peak)* | **4,013 / 2,750 tok/s** | **444.0 tok/s** *(126.5/stream)* |
| **vLLM `24gb` (`mxfp0` FP8 Drafter KV)**<br><sub>Same 1.77 GiB KV budget, 43.75% pad waste</sub> | ~43 s *(warm)* | 224K *(239K pool)* | 150.4 tok/s | 135.9 tok/s | 187.6 tok/s | — | — |
| **vLLM Baseline (No DFlash-2)**<br><sub>Meta NVFP4 + Vision, no drafter</sub> | ~43 s *(warm)* | 512K *(599K pool)* | 41.3 tok/s | 41.3 tok/s | 41.5 tok/s | — | — |
| **`llama.cpp` + Meta QAT `INT4-Q4_K` (Prob.)**<br><sub>DFlash-2 + Vision + 4 PRs · `q4_1`/`f16` KV</sub> | **4 s** | **768K** *(21.9 GB)* | 137.8 tok/s | 150.1 tok/s | 156.3 tok/s | — | — |
| **`llama.cpp` + Meta QAT `INT4-Q4_K`**<br><sub>DFlash-2 + Vision + 4 PRs · `q8_0`/`f16` KV</sub> | **5 s** | 384K *(23.0 GB)* | 127.2 tok/s | 134.3 tok/s | 154.7 tok/s *(161.3 peak)* | 1,807 / 1,432 tok/s | 259.4 tok/s *(75.3/stream)* |
| **`llama.cpp` + Unsloth `NVFP4.gguf`**<br><sub>DFlash-2 + Vision + 4 PRs · W4A4 FP4</sub> | **3 s** | 384K *(22.6 GB)* | 115.2 tok/s | 124.2 tok/s | 144.6 tok/s | 2,880 / 2,031 tok/s | 318.5 tok/s *(95.2/stream)* |
| **`llama.cpp` Baseline (No DFlash-2)**<br><sub>Meta QAT `INT4-Q4_K`, no drafter</sub> | 3 s | 64K | 41.3 tok/s | 41.4 tok/s | 41.2 tok/s | — | — |

**Takeaways:**
- **Without DFlash-2**, both engines sit at the exact same hardware GDDR7 memory-bandwidth ceiling (**41.3–41.5 tok/s**).
- **With DFlash-2**, our patched **vLLM** wins every throughput metric on 24 GB: **+22–32% faster single-stream code**, **1.4–2.2× faster prompt reading**, and **1.4–1.7× higher 4-stream concurrency (`444 tok/s`)**.
- **`llama.cpp`** is a great zero-Docker runner-up if you want a **4-second cold start** or **768K context** (`-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16` + `--spec-draft-sampling probabilistic`, which lifts `llama.cpp` code decode from 134 → **150.1 tok/s**).

---

## What We Fixed for 24 GB GPUs

Three real memory bugs/traps blocked Muse Glimmer 1.5 NVFP4 + DFlash-2 on 24 GB cards. All three are solved cleanly in [`image/patch_glimmer_24gb.py`](image/patch_glimmer_24gb.py) and [`configs/serve-vllm-24gb.sh`](configs/serve-vllm-24gb.sh):

### 1. Eliminated a 5.02 GiB Phantom GPU OOM During DFlash-2 Init
Upstream `DFlashQwen3Model.__init__` and `DFlashQwen3ForCausalLM.__init__` unconditionally allocate a **2.51 GiB** BF16 `embed_tokens` table and a **2.51 GiB** BF16 `lm_head` table on GPU — **5.02 GiB total** — even though Muse Glimmer's DFlash-2 drafter ships neither tensor and `load_dflash_model()` immediately deletes both 50 ms later to share the target model's weights.
- On 32 GB cards, this transient spike went unnoticed. On 24 GB cards (`16.21 + 1.74 + 5.02 + CUDA ctx > 23.42 GiB`), it caused an **instant CUDA OOM during model load**.
- Deferring both to `None` (with lazy fallback if a checkpoint ever carries its own weights) saves **5.02 GiB of peak init VRAM** with zero runtime or quality impact.

### 2. Zero-Waste Hybrid KV Cache (**+82.9% More Context** in Identical VRAM)
Even after `@mxfp0`'s clever `patch_nvfp4_kv_page.py`, all 13 target global NVFP4 layers still lost **43.75% of every page to padding** (`73,728 B` used inside `131,072 B`), because the 8-KV-head DFlash-2 drafter stayed on `fp8` (`131,072 B`). Worse, upstream `load_dflash_model()` forgot to clear `sliding_window_cache_dtype` when `speculative_config.kv_cache_dtype="nvfp4"` was set.
- Fixing that single line lets **DFlash-2 use `nvfp4` (`73,728 B`)**, while **all 39 target SWA layers stay `fp8`** and **all 13 target global layers use `nvfp4` (`4 × 18,432 B = 73,728 B` → 0.00% padding waste!)**.
- Since the target model verifies every drafted token against its own exact logits, moving only the drafter's scratch KV to `nvfp4` cannot alter output quality — and expands the GPU KV pool in the **exact same 1.77 GiB** from **239,246 → 437,593 tokens (+82.9%)**, unlocking **384K verified context** on 24 GB VRAM.

### 3. Avoided `extensible_kv_cache` Double-Accounting on 24 GB
vLLM `v0.36`'s default extensible KV allocator double-counted `1.77 GiB` of transient warmup reservation growth on 24 GB, leaving `0.0 GiB` for KV cache even when `3.24 GiB` was free. Passing `--no-enable-extensible-kv-cache` with an explicit `--kv-cache-memory 1900000000` (`1.77 GiB`) locks in **437,593 KV tokens** while keeping **~219–537 MiB** of free scratch VRAM for 2048-token prefills, 4-image vision, and `C=4` concurrency with **zero OOMs**.

---

## Real-World Verification (10/10 PASS)

All checks ran live against our 24 GB vLLM Zero-Waste Hybrid server (`384K` context, Vision enabled, `23,766 / 24,463 MiB` peak VRAM, `63 °C`):

| Check | Result | Notes |
| --- | :---: | --- |
| **Math Reasoning** (`7^2026 mod 100`) | **PASS** | Exact answer `49` with complete modular proof |
| **Executable Python Code** (`O(n log n)` LIS) | **PASS** | `4/4` unit tests executed cleanly |
| **German Logic Trap & Technical Prose** | **PASS** | Correct deduction · **0 CJK character leaks** |
| **OpenAI Tool Calling** (positive + negative) | **PASS** | Clean `get_weather("Berlin")` call · **0 spurious calls** on math |
| **Vision** (geometric layout + OCR receipt) | **PASS** | Exact shape/color/position & exact `MG-7419 / $284.50 / APPROVED` |
| **Needle-in-a-Haystack @ 98,431 tok** | **PASS** | Exact code `GLIMMER-482900` in 36.0 s |
| **Needle-in-a-Haystack @ 196,661 tok** | **PASS** | Exact code `GLIMMER-483037` in 97.6 s |
| **Needle-in-a-Haystack @ 393,132 tok (99.98% of 384K)** | **PASS** | Exact code `GLIMMER-483174` in 297.9 s · 219 MiB VRAM still free |

Raw JSON receipts for every single run live in [`results/`](results/).

---

## Good to Know (Honest Caveats)

- **Leave ~400–500 MiB free for prefill scratch:** Pushing `--gpu-memory-utilization 0.97` (`2.20 GiB` KV = 564K tokens) boots cleanly and decodes fast, but leaves only 52 MiB free — which OOMs on the 156 MiB SwiGLU buffer during 4K+ chunked prefill. Use `--kv-cache-memory 1900000000` (`1.77 GiB`, 438K KV pool, 384K verified) for rock-solid zero-OOM operation.
- **Give Muse Glimmer room to think:** Default `reasoning_effort` is `xhigh` and the model always reasons before answering. Pass `reasoning_effort: "low"` for snappy chat/code APIs and set `max_tokens >= 1024` (or `2048+` for `high`).
- **First vLLM boot compiles kernels (~3.5 min):** Mount a persistent Docker volume to `/root/.cache`; every restart after the first takes only **~43–58 seconds**. If you need a **4-second cold start**, use our `llama.cpp` launcher (`configs/serve-llamacpp-24gb.sh`).

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell)

### Option A — Winning vLLM Setup (163–199 tok/s · 444 tok/s C=4 · 384K Verified)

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

# 3. Build the 24 GB patched vLLM image
docker build -t muse-glimmer-1.5-rtx5090m:24gb ./image

# 4. Launch & verify
bash configs/serve-vllm-24gb.sh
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

# Download Meta QAT INT4-Q4_K (14.61 GiB) + DFlash-2 (1.75 GiB) + Vision mmproj (1.55 GiB)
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
Set up Muse Glimmer 1.5 (30B NVFP4 + DFlash-2 + Vision) on this 24 GB NVIDIA Blackwell (SM120) machine using the batschu AI Lab recipe:
https://github.com/batschu/Muse-Glimmer-1.5-30B-RTX5090M-vLLM

Steps:
1. On Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor). Verify Docker + NVIDIA Container Toolkit (`docker run --rm --gpus all ubuntu:26.04 nvidia-smi`).
2. Download meta-models/Muse-Glimmer-1.5-30B-NVFP4 (rev 10be8b0abc62ea899ac715f7d9ad29517b203604) to /srv/models/glimmer15/nvfp4 and meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (rev 29586efd3008f8df8f0c6fd573ec283e3cd85e43) to /srv/models/glimmer15/nvfp4-assistant.
3. Build the patched vLLM image from ./image/Dockerfile (`docker build -t muse-glimmer-1.5-rtx5090m:24gb ./image`), which stacks PR #75696, mxfp0's patch_nvfp4_kv_page.py, and our patch_glimmer_24gb.py (5.02 GiB DFlash init OOM fix + drafter NVFP4 KV override).
4. Start the server via configs/serve-vllm-24gb.sh (keep --no-enable-extensible-kv-cache, --kv-cache-memory 1900000000, --max-model-len 393216, --kv-cache-dtype nvfp4_swa_fp8, and speculative_config.kv_cache_dtype="nvfp4"). Wait ~3.5 min on first boot for AOT/FlashInfer JIT caching into Docker volume glimmer15-vllm-cache.
5. Run scripts/smoke-test.sh and scripts/verify_glimmer.py to confirm 437K GPU KV pool, 160+ tok/s decode, vision, tools, and long-context recall.
```

---

## Credits

- **Model & Checkpoints:** Meta Superintelligence Labs ([`meta-models`](https://huggingface.co/meta-models) · [@AIatMeta](https://x.com/AIatMeta)) — [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), and [`Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
- **32 GB vLLM Recipe & NVFP4 KV Page Patch:** Herlon Aguiar ([@mxfp0](https://x.com/mxfp0) · [`mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090`](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090))
- **vLLM & Muse Glimmer 1.5 Engine Support:** [@vllm_project](https://x.com/vllm_project) & [@ruanslv](https://github.com/ruanslv) (vLLM PR [#75696](https://github.com/vllm-project/vllm/pull/75696)) · FlashInfer (`flashinfer-ai`)
- **`llama.cpp` Comparison & Stacked PR Authors:**
  - Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
  - [@ruanslv](https://github.com/ruanslv) — PRs [#35153](https://github.com/ggml-org/llama.cpp/pull/35153) (Glimmer 1.5 vision/mtmd) & [#35154](https://github.com/ggml-org/llama.cpp/pull/35154) (`--cache-type-k-swa / --cache-type-v-swa`)
  - [@LLLeix](https://github.com/LLLeix) — PR [#33537](https://github.com/ggml-org/llama.cpp/pull/33537) (DFlash reserve buffer bloat fix)
  - Mike ([@Vect0rM](https://x.com/Vect0rM) · [GitHub](https://github.com/Vect0rM)) — PR [#35170](https://github.com/ggml-org/llama.cpp/pull/35170) (Muse Glimmer vision/video frame fix)
  - Javier Argomedo ([@diabluz](https://github.com/diabluz)) — PR [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) (fused quantized KV MMA flash-attention)
  - Unsloth AI ([@unslothai](https://x.com/unslothai) · [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)) for the `NVFP4.gguf` benchmark checkpoint
