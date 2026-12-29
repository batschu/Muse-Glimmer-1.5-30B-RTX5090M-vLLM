# Muse Glimmer 1.5 (30B) on a 24 GB RTX 5090M — v5

A practical, reproducible **v5** recipe for running Meta's **Muse Glimmer 1.5 30B** — with its bundled **DFlash-2** drafter, full **ViT-G/14 Vision**, strict `json_schema` outputs, and **full 1,048,576 (1M) context WITH Vision active** — **100% inside 24 GB of VRAM** on a single **RTX 5090 Laptop GPU (175 W)** (tested on an Olares One; works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/muse-glimmer-1.5-30b-rtx5090m/
- **Model:** 29.6B dense multimodal (27.8B LLM + 1.8B ViT-G/14 Vision) · DFlash-2 drafter
- **NEW Winning Engine (v5):** **Patched [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.12.0+` (`d5f512f`, Dec 29, 2026)** + **Temperature-Scaled All-4-Path & Batched `C=4` Stanford Zero Entropy Speculation (`ZE` v3, `arXiv:2612.25280`, `β_eff = min(1.0, 0.65·T)`)** with **CUDA-Graph-Native `draft_solo` (`ds.ze_d`)** + **Blackwell SM120 STQ `PAIR1` Kernel Optimizations** (`L2::evict_first`, `ws24`, `T≥9` static `gate/up` split, missing `case 58`/`62`) + **82-SM `window_gemm_nvfp4` `k3/k4`** + **Multi-Slot Solo Graph & Lookup64** ([`patches/01-basalt-glimmer-v5.patch`](patches/01-basalt-glimmer-v5.patch): just **22 files, +542/−79 lines, 63 KB**, verified **0-line diff** from `d5f512f`!)
- **Two Verified 1M + Vision 24 GB Profiles (3.7 s Cold Start · Zero Docker):**
  1. **Max-Speed Profile (`PROFILE=nvfp4` · Official Meta NVFP4 + `--kv nvfp4`):** **`243.5 tok/s` reasoning median (`245.7` peak; `250.1` peak on 512K `--kv int8`!!)**, **`217.6 tok/s` `T=1` code (`219.3` peak)**, **`430.5–435.6 tok/s` `C=4`**, **`6,295 tok/s` live read** (`6,769` `pp4096` / `6,239` `pp16384`), `18.2 GiB` idle VRAM (`5.7 GiB` free!).
  2. **NEW Max-Quality + Full 1M INT8 Profile (`PROFILE=stq` · Dense STQ `3.50bpw-Attn4.00` + `--kv int8`):** Fits **full 1,048,576 (1M) `--kv int8` (zero FP4 KV loss!) + Vision** in just **`15.5 GiB` idle VRAM (`8.38 GiB` FREE!!)** — **`−34.4%` lower BF16 KLD** (`0.0353` vs `0.0538`) than `NVFP4 + --kv nvfp4`, **`852,180`-token INT8+Vision needle PASS** (`2.37 GiB` still free!), and **`223.9 tok/s` reasoning / `192.8` `T=1` code / `381.8` `C=4`** (still **+18% faster than vLLM v2 NVFP4**!).
- **Archived Alternatives:** Basalt v4 (`8cf24e5`), Basalt v3 (`d931d9d49f`), Dockerized **vLLM `v0.36.0rc1` v2** ([`image/`](image/) & [`configs/serve-vllm-24gb.sh`](configs/serve-vllm-24gb.sh)), and **`llama.cpp`** ([`patches/`](patches/)).

---

## What's New in v5 (Dec 29, 2026) — Rebased on Basalt `v0.12.0+`, `ZE` v3 & Blackwell SM120 STQ

1. **Clean Rebase onto Basalt `v0.12.0+` (`d5f512f`) — Patch Shrinks 8.5× (`539 KB → 63 KB`, 22 files):**
   - Upstream merged nearly all 21 v4 PRs plus CUDA-graphed `draft_solo` (`block_graph_`) and faster prefill (+8.3% to +11.8% live prefill: **`6,295 / 4,427 / 3,237 tok/s`** at 10K / 79K / 156K vs v4's `5,811 / 3,966 / 2,895`).
   - Re-engineered Stanford `ZE` to read per-step `ZeTreeParams` from device memory (`ds.ze_d` staged from pinned `ds.ze_h`), keeping upstream's `block_graph_` captured ONCE and replaying dynamically with zero graph invalidation — plus unlocked `graphs_drafts()` for solo turns on `--max-running 4` servers and fixed `Session::resample_row` to advance `sp.ze_pos += row` on non-zero row redraws.
2. **NEW Temperature-Scaled Zero Entropy (`ZE` v3, `β_eff = min(1.0, 0.65 · T)`):**
   - Constant `β=0.65` in v4 matched Basalt's calibrated tree temperature (`1/kTreeTemp = 0.60`) at `T=1.0`, but over-sharpened the tree at lower temperatures (`0.65 / 0.6 = 1.083` at `T=0.6`).
   - Scaling `β_eff = min(1.0, 0.65 · T)` preserves the exact Bayesian posterior variance scaling (`σ_err ∝ σ_0 / T`) across all temperatures:
     - **`T=1.0` (Meta official):** **`243.5 tok/s` reasoning (+11.6% / +25.3 tok/s vs untouched Stock `v0.12.0+`'s `218.2`!)**, **`217.6 tok/s` code (+14.5% / +27.5 tok/s vs Stock `190.1`!)**, **`430.5–435.6 tok/s` `C=4`**, and **`250.1 tok/s` peak reasoning** on `--kv int8`!
     - **`T=0.6` (`basalt-bench`):** Jumps NVFP4 `--kv int8` **`tg conv` `150 → 169.0 tok/s` (+12.7%!)** and **`tg prose` `109 → 116.9 tok/s` (+7.2%!)**, and NVFP4 `--kv nvfp4` `tg conv` `148 → 153.9 tok/s` (+4.0%)!
3. **NEW Dense STQ `3.50bpw-Attn4.00` Full 1M `--kv int8` + Vision + 4 Lossless SM120 STQ Kernel Optimizations:**
   - Using `@florian862-art`'s adaptive `PAIR1` pack (`15.32 GiB` disk / `13.7 GiB` weights, SHA-256 verified) leaves **`8.38 GiB` free VRAM** (`15.5 GiB` idle) — unlocking **full 1M `--kv int8` (zero FP4 KV loss!) + Vision** with **−34.4% lower BF16 KLD** (`0.0353` vs `0.0538`)!
   - Four individually ablated, 100%-lossless Blackwell SM120 STQ kernel wins (verified bit-exact on `museglimmer_stq_dense_parity` & `museglimmer_stq_prompt_parity`):
     - **`L2::evict_first` in `stq_pair_common.cuh:cp_async_cg_16`:** Stops 180 MB/layer streaming trellis weights from polluting Blackwell's 48 MB L2 — **+3.1% across the real 52-layer model on identical token streams** (`tg conv` `144.1 → 148.5`, `tg struct` `705.3 → 725.0`, `tg prose` `101.0 → 103.5`, 0 register spills!).
     - **`T ≥ 9` Static `gate/up` Split in `stq_dense.cu`:** 43/52 adaptive STQ layers have `gate.rate_n != up.rate_n`; splitting them into two `StaticWsPolicy` launches for `T ≥ 9` (while keeping merged dual for bandwidth-bound `T ≤ 8`) adds **+2.3%** on real 52-layer STQ (`tg struct` `708.5 → 725.0`, `tg conv` `146.0 → 148.5`).
     - **NEW `stq_dense_ws24_kernel` (`G_MAX=3, T=17..24`) in `stq_dense_ws.cu`:** Eliminates wasted 32-row work for `T=17..24` (**−16.2% per layer**: `502.4 → 420.9 µs` on 1-layer microbench, 0 spills).
     - **Missing `case 58:` & `case 62:` in `stq_prompt_mxfp8.cu:launch_dequant`:** Restores static MXFP8 strip dequantization for 31 MLP tensors in `3.50bpw-Attn4.00` that previously fell back to `DynDqPolicy<2>`.
     - *(Combined live STQ server gain vs untouched Stock `v0.12.0+`: **`+5.3%` on `C=4` (`362.7 → 381.8 tok/s`)**, `+4.2` reasoning, `+5.1` `T=1` code, `+5.0` `T=0` code, `+19.3` `tg struct` (`725.0`, or `730.7` with `BASALT_GLIMMER_STQ_VERIFY_ROWS=64`)!)*

---

## Head-to-Head Engine Comparison (24 GB RTX 5090M @ 175 W)

Every run below was measured on the **exact same Olares One** (RTX 5090M 24 GB / 82 SMs @ 175 W, stock clocks) using Meta's official sampling (`T=1.0, top_p=0.95, top_k=64`) plus greedy (`T=0`):

| Engine & Profile | Cold Boot | Context (24 GB) · Idle VRAM | Reasoning (`T=1`) | Code (`T=1`) | Code (`T=0`) | Prefill (10K / 79K / 156K) | 4 Parallel Users (`T=1`) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Basalt v5 + `ZE` v3 · NVFP4 (`--kv nvfp4` · Speed Winner)**<br><sub>`d5f512f` + 63 KB patch · CUDA-Graph `ZE` v3 · 82-SM `k3/k4` · Zero Docker</sub> | **3.8 s** | **1M + Vision**<br>*(18.2 GiB · 5.7 GiB free)* | **243.5 tok/s**<br>*(245.7 peak!!)* | **217.6 tok/s**<br>*(219.3 peak!!)* | **236.4 tok/s**<br>*(237.6 peak)* | **6,295 / 4,427 / 3,237** | **430.5 tok/s**<br>*(113.6/stream)* |
| **Basalt v5 + `ZE` v3 · NVFP4 (`--kv int8` · 512K Speed-KV)**<br><sub>`tg conv 169.0` (+12.7%!) · `tg prose 116.9` (+7.2%) · `tg struct 894`</sub> | **3.6 s** | **512K + Vision**<br>*(18.2 GiB · `--kv int8`)* | **240.6 tok/s**<br>*(**250.1 PEAK!!**)* | **204.4 tok/s**<br>*(211.8 peak)* | 229.0 tok/s | 6,199 *(16K)* | **435.6 tok/s**<br>*(118.2/stream!)* |
| **Basalt v5 + `ZE` v3 · STQ `3.50bpw-Attn4.00` (`--kv int8` · Quality+1M Winner)**<br><sub>**−34.4% BF16 KLD** (`0.0353` vs `0.0538`) · SM120 `L2::evict_first` + `ws24` + split</sub> | **3.7 s** | **1M INT8 + Vision**<br>*(15.5 GiB · **8.4 GiB free!**)* | **223.9 tok/s**<br>*(224.5 peak)* | **192.8 tok/s**<br>*(197.6 peak)* | **204.5 tok/s**<br>*(206.1 peak)* | **3,100 / 2,596 / 2,129** | **381.8 tok/s**<br>*(107.6/stream · +5.3%)* |
| Stock Basalt `v0.12.0+` (`d5f512f`) Control — NVFP4 (`--kv nvfp4`)<br><sub>Untouched upstream control (`ZE` v3 adds **+25.3** reas / **+27.5** code / **+7.4** `C=4`)</sub> | 3.9 s | 1M + Vision | 218.2 tok/s | 190.1 tok/s | 237.3 tok/s | — | 423.1 tok/s |
| Stock Basalt `v0.12.0+` (`d5f512f`) Control — STQ `3.50bpw` (`--kv int8`)<br><sub>Untouched upstream control (v5 adds **+4.2** reas / **+5.1** code / **+19.1** `C=4`)</sub> | 3.7 s | 1M INT8 + Vision | 219.7 tok/s | 187.7 tok/s | 199.5 tok/s | — | 362.7 tok/s |
| Basalt v4 + `ZE` v2 (`8cf24e5` + 21 PRs, prior release) | 3 s | 1M + Vision | 239.9 tok/s | 207.1 tok/s | 233.9 tok/s | 5,811 / 3,966 / 2,895 | 420.0 tok/s |
| **vLLM v2 · Vision (Archived Docker)**<br><sub>BLNHC · BF16 SWA + NVFP4 Global · Prob/Block DFlash-2</sub> | 36 s *(warm)*<br>2.5 m *(cold)* | 512K *(Vision)*<br>*(1M Text-Only)* | 189.7 tok/s | 173.5 tok/s | 193.3 tok/s | 4,363 / 3,392 / 2,840 | 428.5 tok/s<br>*(482.8 Txt-Only)* |
| **`llama.cpp` + Meta QAT `INT4-Q4_K` (Prob.)** | 4 s | 768K *(21.9 GB)* | 137.8 tok/s | 150.1 tok/s | 156.3 tok/s | 1,807 *(6.5K)* | 259.4 tok/s *(q8)* |
| Baseline Without DFlash-2 (Raw 30B dense GDDR7) | — | — | 41.3 tok/s | 41.4 tok/s | 41.5 tok/s | — | — |

### `basalt-bench` (`--seed 1`, 175 W, Stock `d5f512f` vs Patched v5)

| Pack & KV | Build | `pp4096` | `pp16384` | `pp65536` | `pp131072` | `tg conv` (`T=0.6`) | `tg struct` (`T=0`) | `tg prose` (`T=0.6`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NVFP4 (`--kv nvfp4 1M`)** | Stock `v0.12.0+` | 6,813 | 6,256 | 4,776 | 3,567 | 148 *(20.8%)* | 733 *(96.2%)* | 110 *(13.6%)* |
| **NVFP4 (`--kv nvfp4 1M`)** | **Patched v5 + `ZE` v3** | **6,769** | **6,239** | **4,745** | **3,555** | **153.9** *(21.5% · **+4.0%**)* | **732.7** *(96.1%)* | **107.2** *(13.1%)* |
| **NVFP4 (`--kv int8 512K`)** | Stock `v0.12.0+` | 6,780 | 6,204 | 4,690 | — | 150 *(20.7%)* | 895 *(96.4%)* | 109 *(13.3%)* |
| **NVFP4 (`--kv int8 512K`)** | **Patched v5 + `ZE` v3** | **6,737** | **6,199** | **4,684** | — | **169.0** *(24.0% · **+12.7%!!**)* | **894.4** *(96.4%)* | **116.9** *(14.8% · **+7.2%!**)* |
| **STQ `3.50bpw` (`--kv int8 1M`)** | Stock `v0.12.0+` | 3,028 | 3,123 | 2,719 | 2,266 | 142.6 *(21.3%)* | 705.7 *(96.1%)* | 100.9 *(13.2%)* |
| **STQ `3.50bpw` (`--kv int8 1M`)** | **Patched v5 STQ-SM120** | **3,035** | **3,113** | **2,719** | **2,268** | **148.5** *(21.6% · **+4.1%**)* | **725.0** *(**730.7** @ VR64 · **+3.5%**)* | **103.5** *(13.1% · **+2.6%**)* |

---

## Real-World Verification (v5 · 1M Context + Vision Active)

All checks ran live against our 24 GB Basalt v5 + `ZE` v3 servers (`--max-context 1048576 --vision dynamic --max-running 4`, `0` OOMs):

| Check | STQ `3.50bpw` (`--kv int8 1M`) | NVFP4 (`--kv nvfp4 1M`) | Notes |
| --- | :---: | :---: | --- |
| **11/11 Sampler $\chi^2$ + 9/9 CUDA/STQ Parity + 8/8 Draft Tests** | **100% PASS** | **100% PASS** | `ze_chi2_test` (`|z|≤1.26`, `0` out-of-support, `0/448` diffs), `sampler_parity --split`, `window_gemm_parity`, `dense_ops_parity`, `stq_dense/prompt_parity`, `kv_nvfp4/attn_parity`, `draft_test` & `batch_draft_test` (`ZE=0 & 1`) |
| **Math Reasoning** (`7^2026 mod 100`) | **PASS** | **PASS** | Exact `49` with full modular proof |
| **Executable Python Code** (`O(n log n)` LIS) | **PASS** | **PASS** | `ALL_4_TESTS_OK` (`4/4` unit tests executed cleanly) |
| **German Logic Trap & Technical Prose** | **PASS** | **PASS** | Exact `Anna Schurkin, Ben Ritter` · **0 CJK leaks** |
| **OpenAI Tool Calling** (positive + negative) | **PASS** | **PASS** | Clean `get_weather(Berlin)` · **0 spurious calls** on `391` |
| **Strict `json_schema`** (5-field schema, direct) | **PASS** (`966 ms`) | **PASS** (`699 ms`) | `3/3` schema-valid JSON responses |
| **Vision** (geometric shapes + OCR receipt) | **PASS** | **PASS** | Exact shapes/positions & `ORDER: MG-7419 / TOTAL: $284.50 / STATUS: APPROVED` |
| **Needles @ 98K / 197K / 393K** | **3 / 3 PASS** | **PASS** *(98K in `24.7 s`)* | STQ: `98K` (`40.5 s`), `197K` (`101.8 s`), `393K` (`288.7 s`) |
| **Deep Needle @ ~1M WITH VISION ACTIVE!** | **PASS (`852,180` tok INT8!)** | **PASS (`887,769` tok, v4)** | **STQ 852K `--kv int8` + Vision:** `GLIMMER-V5-STQ-1M-9421` · **`22,040 / 24,463 MiB` (`2.37 GiB` STILL FREE!)** · `0` OOMs |

All 18 raw v5 JSON & `basalt-bench` logs (`mg_v5_*.json`, `v5_*_bench.log`, `stock_v012_*_bench.log`) live in [`results/`](results/).

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell)

### Option A — NEW v5 Winner: Patched Basalt `v0.12.0+` (`d5f512f`) + `ZE` v3 + SM120 STQ (3.7 s Boot · 1M + Vision · Zero Docker)

```bash
# 1. Unlock full 175 W GPU & CPU speed + Driver 620 / CUDA 13.5 / iommu=pt (Olares One)
sudo apt-get update && sudo apt-get install -y ioport ninja-build
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo cp configs/nvidia-perf.conf /etc/modprobe.d/nvidia-perf.conf
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service

# 2. Build Patched Basalt v5 (0-line diff verified from d5f512f, 22 files / 63 KB patch!)
git clone https://github.com/jesdga95/basalt.git /opt/basalt-glimmer
cd /opt/basalt-glimmer && git checkout d5f512f
git apply /path/to/patches/01-basalt-glimmer-v5.patch
uv sync --frozen --python /usr/bin/python3

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF
ninja -C build -j "$(nproc --ignore=2)" basalt basalt-bench

# 3a. Download Max-Speed NVFP4 Pack (18.0 GiB) — OR 3b. Max-Quality STQ 3.50bpw-Attn4.00 Pack (15.32 GiB, 1M INT8!)
mkdir -p /srv/models/basalt
huggingface-cli download jesdga/Muse-Glimmer-1.5-30B-Basalt \
  Muse-Glimmer-1.5-30B-NVFP4.basalt --local-dir /srv/models/basalt
# Optional / Recommended for Quality + Full 1M --kv int8 (−34.4% BF16 KLD, 8.4 GiB free VRAM):
huggingface-cli download florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt \
  Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --local-dir /srv/models/basalt

# 4. Serve — Max-Speed NVFP4 (1M NVFP4 + Vision) OR Max-Quality STQ (1M INT8 + Vision)
BASALT_DIR=/opt/basalt-glimmer PROFILE=nvfp4 bash configs/serve-basalt-24gb.sh
# Or for Full 1M --kv int8 + Vision (−34.4% KLD):
# BASALT_DIR=/opt/basalt-glimmer PROFILE=stq bash configs/serve-basalt-24gb.sh

# 5. Smoke test & verify
bash scripts/smoke-test.sh http://127.0.0.1:8032 muse-glimmer-1.5-30b-nvfp4
```

### Option B — Archived vLLM v2 (Docker) & Option C — `llama.cpp`
- **vLLM v2:** `docker build -t muse-glimmer-1.5-rtx5090m:24gb-v2 ./image && bash configs/serve-vllm-24gb.sh` (`TEXT_ONLY=1` for 1M Text-Only / `482.8 tok/s` `C=4`).
- **`llama.cpp`:** Apply [`patches/llamacpp-pr*.diff`](patches/) onto `e922afc6eaaf` and run `bash configs/serve-llamacpp-24gb.sh`.

---

## Copy-Paste AI-Agent Install Prompt

```text
Set up Muse Glimmer 1.5 (30B + DFlash-2) v5 on Patched Basalt v0.12.0+ (d5f512f) with Temperature-Scaled All-4-Path & Batched C=4 Stanford Zero Entropy Speculation (ZE v3, arXiv:2612.25280, beta_eff=min(1.0, 0.65*T)), CUDA-Graph-Native draft_solo, Blackwell SM120 STQ PAIR1 kernel optimizations (L2::evict_first, ws24, T>=9 static split, case 58/62), 82-SM window_gemm_nvfp4 k3/k4, 3.7s cold start, and full 1M context + Vision inside 24 GB VRAM using the batschu AI Lab recipe:
https://github.com/batschu/Muse-Glimmer-1.5-30B-RTX5090M-vLLM

Steps:
1. On Olares One, install ioport & ninja-build, enable configs/olares-perfmode.service (175 W) and configs/olares-cpu-perf.service, install configs/nvidia-perf.conf to /etc/modprobe.d/, and ensure NVIDIA Driver 620.73.04-open + CUDA 13.5 + `intel_iommu=on iommu=pt` are active.
2. Clone https://github.com/jesdga95/basalt at commit d5f512f into /opt/basalt-glimmer, apply patches/01-basalt-glimmer-v5.patch (22 files, 0-line diff verified), run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt with Ninja (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF).
3. Download your preferred 1M + Vision pack to /srv/models/basalt/:
   - Max Speed (243.5 reasoning / 217.6 code / 6.3K read / 430.5 C=4): jesdga/Muse-Glimmer-1.5-30B-Basalt (Muse-Glimmer-1.5-30B-NVFP4.basalt, 18.0 GiB)
   - Max Quality + Full 1M --kv int8 (−34.4% BF16 KLD, 15.5 GiB idle / 8.4 GiB free, 223.9 reasoning / 381.8 C=4): florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt (Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt, 15.32 GiB)
4. Launch with `BASALT_DIR=/opt/basalt-glimmer PROFILE=nvfp4 bash configs/serve-basalt-24gb.sh` (or `PROFILE=stq` for 1M INT8).
5. Run scripts/smoke-test.sh and scripts/verify_glimmer.py to confirm 3.7s boot, 224–244 tok/s reasoning (250 peak on 512K int8), Vision OCR, Tools, and 1M context inside 24 GB VRAM.
```

---

## Credits

- **Model & Official Checkpoints:** Meta Superintelligence Labs ([`meta-models`](https://huggingface.co/meta-models) · [@AIatMeta](https://x.com/AIatMeta)) — [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) & [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **Basalt Engine & NVFP4 Model Pack (`v0.12.0+` @ `d5f512f`):** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) · [`jesdga/Muse-Glimmer-1.5-30B-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-30B-Basalt))
- **Dense STQ `PAIR1` Packs (`3.50bpw-Attn4.00`) & Upstream Basalt STQ CUDA Kernels:** Florian ([@florian862-art](https://huggingface.co/florian862-art) · [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt))
- **Zero Entropy Speculation (`ZE`, `arXiv:2612.25280`, Dec 2026):** Daniel Yau, Christopher Ré, Percy Liang (Stanford University) — Temperature-Scaled `ZE` v3, CUDA-Graph-Native `draft_solo` & Batched `C=4` `ZE` implementation by batschu AI Lab
- **vLLM v2 & `llama.cpp` Comparison Contributors:** Herlon Aguiar ([@mxfp0](https://x.com/mxfp0)), [@vllm_project](https://x.com/vllm_project), [@ruanslv](https://github.com/ruanslv), Georgi Gerganov ([@ggerganov](https://github.com/ggerganov)), [@LLLeix](https://github.com/LLLeix), Mike ([@Vect0rM](https://x.com/Vect0rM)), Javier Argomedo ([@diabluz](https://github.com/diabluz)), Unsloth AI ([@unslothai](https://x.com/unslothai))
- **v5 Engineering (Temperature-Scaled `ZE` v3, CUDA-Graph-Native `ds.ze_d`, Blackwell SM120 STQ `L2::evict_first` / `ws24` / `T≥9` static split / `case 58,62`, 82-SM `window_gemm_nvfp4` `k3`, `resample_row` `ze_pos` fix, 11/11 $\chi^2$ Verifier & Benchmarks):** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
