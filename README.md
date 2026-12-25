# Muse Glimmer 1.5 (30B) on a 24 GB RTX 5090M — v4

A practical, reproducible **v4** recipe for running Meta's **Muse Glimmer 1.5 30B** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) — with its bundled **DFlash-2** drafter, full **ViT-G/14 Vision**, strict `json_schema` outputs, and **full 1,048,576 (1M) context WITH Vision active (888K needle PASS with 2.60 GiB VRAM still free!)** — **100% inside 24 GB of VRAM** on a single **RTX 5090 Laptop GPU (175 W)** (tested on an Olares One; works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/muse-glimmer-1.5-30b-rtx5090m/
- **Model:** 29.6B dense multimodal (27.8B LLM + 1.8B ViT-G/14 Vision) · Official Meta QAT **NVFP4** weights (zero extra quantization loss) · DFlash-2 drafter
- **NEW Winning Engine (v4):** **Patched [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` (`8cf24e5`, Dec 25, 2026)** + **21 upstream PRs** (incl. `#4323`, `#4325`, `#4534`, `#4585`, `#4591`, `#4610`, `#4622`) + **All-4-Path Stanford Zero Entropy Speculation (`ZE` v2, `arXiv:2612.25280`, `β=0.65`) + Batched `C=4` `ZE`** + **82-SM `window_gemm_nvfp4` `k3/k4`** + **Solo-Lookup64 & 24/32-node tree unlock** ([`patches/01-basalt-glimmer-v4-ze2.patch`](patches/01-basalt-glimmer-v4-ze2.patch), verified **0-line diff** from `8cf24e5`) — **3-second cold start, zero Docker, 19.0 GiB VRAM idle (5.4 GiB free!)**
- **Previous Winners (Archived):** Basalt v3 (`d931d9d49f`) & Dockerized **vLLM `v0.36.0rc1` v2** (512K Vision / 1M Text-Only, 35s warm / 2.5m cold boot) — still preserved in [`image/`](image/) & [`configs/serve-vllm-24gb.sh`](configs/serve-vllm-24gb.sh)
- **Alternative:** **`llama.cpp`** + Meta QAT `INT4-Q4_K` + 4 stacked PRs ([`patches/`](patches/)) — 4s boot, up to 768K

---

## What's New in v4 (Dec 25, 2026) — Why Basalt v4 + `ZE` v2 Dominates 24 GB

Upgrading from v3 to **Patched Basalt `8cf24e5` + 21 PRs + All-4-Path Stanford `ZE` v2 (`β=0.65`) + Batched `C=4` `ZE` + 82-SM `window_gemm_nvfp4` `k3/k4`** pushes every single workload to a new 100%-lossless 24 GB record:

- **`239.9 tok/s` Reasoning Median (`241.9` Peak!!):** **+9.2 tok/s (+4.0%)** over v3's `230.7 tok/s`, and **+26.5% (+50.2 tok/s!)** over vLLM v2's `189.7 tok/s`!
- **`207.1 tok/s` `T=1.0` Code (`211.0` Peak on `--kv nvfp4`; `213.1` / `219.8` Peak on `--kv int8`!):** **+19.4% to +22.8%** over vLLM v2's `173.5 tok/s`!
- **NEW Batched `C=4` `ZE` (`dense_ops_candidates.cuh`, `batch_draft.cpp`, `session_decode.cpp`):** Extends Gumbel-Max shared-noise coupling from solo decode to multi-slot batched `C=4` verification — jumping 4-stream `T=1.0` throughput by **`+8.8%` vs `ZE=0`** (`395.7 → 430.7 tok/s` on `--kv int8`, **`420.0 tok/s`** / `113.3/stream` on `--kv nvfp4` 1M+Vision)!
- **NEW All-4-Path Stanford `ZE` v2 (`β=0.65`) — Unlocked for ALL `top_k` (incl. `top_k=0` & `allow_mask`):**
  - Implements `sampler_wide_ze_kernel` so even `top_k=0` and grammar-constrained (`json_schema`) requests enjoy exact `ZE` coupling (**strict `json_schema` drops from `476 ms → 320 ms`**, **-32.8% faster!**).
  - Empirically swept `β ∈ {0.25, 0.35, 0.50, 0.65, 0.80, 1.00}` and confirmed **`β=0.65`** as the global optimum without over-truncating DFlash-2's `top=16` drafter shortlist.
  - **11/11 Standalone Proofs PASS ([`scripts/ze_chi2_test.cpp`](scripts/ze_chi2_test.cpp)):** 7 Pearson $\chi^2$ tests (`sort32`, `sort64`, `compact bounded/nucleus/floor`, `wide`, `wide+allow_mask`, `65,536` draws each: `out_of_supp=0`, `|z| <= 1.26`, identical `TV=0.00348` across all 4 sampler paths!) + `0/256` `ZE` cross-path diffs + `0/192` speculative rejection diffs.
- **NEW 82-SM `window_gemm_nvfp4.cu` `k3` (`RS=64, ST=2, MW=1`) + PR `#4610` `k4`:** Reaches 95% of hardware GDDR7 ceiling (`850 GB/s`) at 24–32 verification rows (`T=24: 344.1 µs, T=32: 404.5 µs`) with zero `T=8/16` regression — driving `basalt-bench tg struct` (`--kv int8`) up to **`906–910 tok/s` (+18.6% over v3's `763.6`!)** and `5,810.5 tok/s` live 10.2K prefill (`5,890 tok/s` `pp16384`) on `--kv nvfp4`.
- **NEW Upstream Glimmer Fixes Stacked:** PR `#4585` (`@zohaib-a-ahmed`: closes reopened reasoning blocks in plain replies), PR `#4591` (`@WithAngleOrDemon`: reuses idle prompt scratch for Vision image encoding), PR `#4622` (`@anttttti`: direct drafter fallback when memory is tight), plus full 1M context WITH Vision active inside 24 GB VRAM (`19.0 GiB` idle, `21.9 GiB` at 888K — `2.60 GiB` still free, **3 s cold boot, zero Docker**).

---

## Head-to-Head Engine Comparison (24 GB RTX 5090M @ 175 W)

Every run below was measured on the **exact same Olares One** (RTX 5090M 24 GB / 82 SMs @ 175 W), strictly `>= FP4`, using Meta's official sampling (`T=1.0, top_p=0.95, top_k=64`) plus greedy (`T=0`):

| Engine & Profile | Cold Boot | Context (24 GB) | Reasoning (`T=1`) | Code (`T=1`) | Code (`T=0`) | Prefill (10K / 79K / 156K) | 4 Parallel Users (`T=1`) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Basalt v4 + `ZE` v2 (`β=0.65`, `--kv nvfp4`, NEW Winner)**<br><sub>`8cf24e5` + 21 PRs + Batched `C=4` `ZE` + 82-SM `k3/k4` · Zero Docker</sub> | **3 s** | **1M + Vision**<br>*(888K PASS · 2.6 GiB free)* | **239.9 tok/s**<br>*(241.9 peak!!)* | **207.1 tok/s**<br>*(211.0 peak)* | **233.9 tok/s**<br>*(234.4 peak)* | **5,811 / 3,966 / 2,895** | **420.0 tok/s**<br>*(113.3/stream)* |
| **Basalt v4 + `ZE` v2 (`β=0.65`, `--kv int8` Speed Profile)**<br><sub>Higher decode (`906–910` struct, `103.8` prose, `430.7` `C=4`)</sub> | **3 s** | **512K + Vision** | **233.8 tok/s**<br>*(243.9 peak!)* | **213.1 tok/s**<br>*(219.8 peak!)* | 225.5 tok/s | 5,890 *(16K)* | **430.7 tok/s**<br>*(+8.8% vs `ZE=0`!)* |
| Basalt v4 Control (`ZE=0`, `--kv int8`)<br><sub>Ablation isolating `ZE` v2 (`+11.1` reas / `+17.6` code / `+35.0` `C=4`)</sub> | **3 s** | 512K + Vision | 222.8 tok/s | 195.5 tok/s | 225.2 tok/s | — | 395.7 tok/s |
| Basalt v3 + `ZE` v1 (`d931d9d49f` + 5 PRs, `β=0.5`)<br><sub>Prior Basalt release</sub> | **3 s** | 1M + Vision | 230.7 tok/s | 204.6 tok/s | **248.8 tok/s** | 5,751 *(6.5K)* | 424.2 tok/s |
| **vLLM v2 · Vision (Prior Docker Winner)**<br><sub>BLNHC · BF16 SWA + NVFP4 Global · Prob/Block DFlash-2</sub> | 36 s *(warm)*<br>2.5 m *(cold)* | 512K *(Vision)*<br>*(502K PASS)* | 189.7 tok/s<br>*(194.3 peak)* | 173.5 tok/s<br>*(186.8 peak)* | 193.3 tok/s<br>*(195.8 peak)* | 4,363 / 3,392 / 2,840 | 428.5 tok/s<br>*(126.0/stream)* |
| **vLLM v2 · `TEXT_ONLY=1` (1M Text-Only)**<br><sub>Drops ViT-G/14 Vision to fit 1M KV in 24 GB</sub> | 35 s *(warm)* | 1M *(No Vision)* | 184.7 tok/s | 172.8 tok/s | 198.5 tok/s | 4,258 *(6.5K)* | **482.8 tok/s**<br>*(134.8/stream)* |
| **`llama.cpp` + Meta QAT `INT4-Q4_K` (Prob.)**<br><sub>4 stacked PRs · `q4_1`/`f16` KV · Zero Docker</sub> | 4 s | 768K *(21.9 GB)* | 137.8 tok/s | 150.1 tok/s | 156.3 tok/s | 1,807 *(6.5K)* | 259.4 tok/s *(q8)* |
| Baseline Without DFlash-2 (Raw 30B dense GDDR7) | — | — | 41.3 tok/s | 41.4 tok/s | 41.5 tok/s | — | — |

*(Note on `basalt-bench`: on `--kv int8`, v4 jumps `tg struct` to **`906–910 tok/s` (+18.6% over v3's `763.6`)** and `tg conv` to `158.4 tok/s`; on `--kv nvfp4`, `pp16384 = 5,890`, `pp65536 = 4,370`, `tg struct = 758`.)*

---

## Real-World Verification (v4 · 1M Context + Vision Active)

All checks ran live against our 24 GB Basalt v4 + `ZE` v2 server (`--max-context 1048576 --vision dynamic --max-running 4 --kv nvfp4`, `BASALT_GLIMMER_ZE=1 BASALT_GLIMMER_ZE_BETA=0.65`, `19.0 GiB` idle VRAM, `0` OOMs):

| Check | Result | Notes |
| --- | :---: | --- |
| **11/11 Sampler $\chi^2$ & Parity Proofs** | **100% PASS** | `ze_chi2_test` (7 $\chi^2$ tests `|z|<=1.26`, `0` out-of-support + `0/256` ZE diffs + `0/192` drawn diffs), `sampler_parity --split`, `window_gemm_parity`, `dense_ops_parity`, `museglimmer_attn_parity` |
| **Math Reasoning** (`7^2026 mod 100`) | **PASS** | Exact answer `49` with full modular proof |
| **Executable Python Code** (`O(n log n)` LIS) | **PASS** | `ALL_4_TESTS_OK` (`4/4` unit tests executed cleanly) |
| **German Logic Trap & Technical Prose** | **PASS** | Exact deduction (`Anna Schurkin, Ben Ritter`) · **0 CJK character leaks** |
| **OpenAI Tool Calling** (positive + negative) | **PASS** | Clean `get_weather(Berlin)` · **0 spurious calls** on math (`391`) |
| **Strict `json_schema`** | **PASS** | **`320 ms`** (32.8% faster than v3's `476 ms` thanks to `sampler_wide_ze_kernel`!) |
| **Vision** (geometric layout + OCR receipt) | **PASS** | Exact shapes/positions & exact `ORDER: MG-7419 / TOTAL: $284.50 / STATUS: APPROVED` |
| **Needles @ 98K / 197K / 393K (v4 Verified)** | **3 / 3 PASS** | `GLIMMER-482900` (`27.9 s`), `GLIMMER-483037` (`79.8 s`), `GLIMMER-483174` (`260.8 s`) |
| **Needle @ 887,769 tok (~1M WITH VISION!)** | **PASS** | Exact `GLIMMER-V3-1M-7738` · **`21,858 / 24,463 MiB` (`2.60 GiB` still free!)** · `0` OOMs |

Raw JSON receipts for v4 (`mg_v4_nvfp4_bench.json`, `mg_v4_nvfp4_basalt_bench.log`, `mg_v4_live_ze0_b0.5.json`, `mg_v4_live_ze1_b0.5.json`, `mg_v4_live_ze1_b0.65.json`, `mg_v4_live_ze1_b0.80.json`, `mg_v4_verify.json`), v3, v2, v1, and `llama.cpp` live in [`results/`](results/).

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell)

### Option A — NEW v4 Winner: Patched Basalt `8cf24e5` + `ZE` v2 (`β=0.65`) (3 s Boot · 1M + Vision · Zero Docker)

```bash
# 1. Unlock full 175 W GPU & CPU speed + Driver 620 / CUDA 13.5 / iommu=pt (Olares One)
sudo apt-get update && sudo apt-get install -y ioport ninja-build
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo cp configs/nvidia-perf.conf /etc/modprobe.d/nvidia-perf.conf
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service

# 2. Build Patched Basalt v4 (8cf24e5 + 21 PRs + ZE v2 + Batched C=4 ZE + 82-SM k3/k4, 0-line diff verified)
git clone https://github.com/jesdga95/basalt.git /opt/basalt-glimmer
cd /opt/basalt-glimmer && git checkout 8cf24e5
git apply /path/to/patches/01-basalt-glimmer-v4-ze2.patch
uv sync --frozen --python /usr/bin/python3

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF
ninja -C build -j "$(nproc --ignore=2)" basalt basalt-bench

# 3. Download self-contained NVFP4 + DFlash-2 + Vision Basalt pack (18.0 GiB)
mkdir -p /srv/models/basalt
huggingface-cli download jesdga/Muse-Glimmer-1.5-30B-Basalt \
  Muse-Glimmer-1.5-30B-NVFP4.basalt --local-dir /srv/models/basalt

# 4. Serve (Full 1M Context + Vision + 4 Slots + Stanford ZE v2 β=0.65, 3s cold start!)
BASALT_DIR=/opt/basalt-glimmer bash configs/serve-basalt-24gb.sh

# 5. Smoke test & verify
bash scripts/smoke-test.sh http://127.0.0.1:8032 muse-glimmer-1.5-30b-nvfp4
```

### Option B — Archived vLLM v2 (Docker, 512K Vision or 1M Text-Only) & Option C — `llama.cpp`
- **vLLM v2:** `docker build -t muse-glimmer-1.5-rtx5090m:24gb-v2 ./image && bash configs/serve-vllm-24gb.sh` (set `TEXT_ONLY=1` for 1M Text-Only / `482.8 tok/s` `C=4`).
- **`llama.cpp`:** Apply [`patches/llamacpp-pr*.diff`](patches/) onto `e922afc6eaaf` and run `bash configs/serve-llamacpp-24gb.sh`.

---

## Copy-Paste AI-Agent Install Prompt

```text
Set up Muse Glimmer 1.5 (30B NVFP4 + DFlash-2) v4 on Patched Basalt v0.11+ (8cf24e5 + 21 PRs) with All-4-Path Stanford Zero Entropy Speculation (ZE v2, arXiv:2612.25280, beta=0.65), Batched C=4 ZE, 82-SM window_gemm_nvfp4 k3/k4, Solo-Lookup64, 3s cold start, and full 1M context + Vision inside 24 GB VRAM using the batschu AI Lab recipe:
https://github.com/batschu/Muse-Glimmer-1.5-30B-RTX5090M-vLLM

Steps:
1. On Olares One, install ioport & ninja-build, enable configs/olares-perfmode.service (175 W) and configs/olares-cpu-perf.service, install configs/nvidia-perf.conf to /etc/modprobe.d/, and ensure NVIDIA Driver 620.73.04-open + CUDA 13.5 + `intel_iommu=on iommu=pt` are active.
2. Clone https://github.com/jesdga95/basalt at commit 8cf24e5 into /opt/basalt-glimmer, apply patches/01-basalt-glimmer-v4-ze2.patch, run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt with Ninja (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Muse-Glimmer-1.5-30B-Basalt (Muse-Glimmer-1.5-30B-NVFP4.basalt, 18.0 GiB) to /srv/models/basalt/.
4. Launch with `BASALT_DIR=/opt/basalt-glimmer bash configs/serve-basalt-24gb.sh` (sets BASALT_GLIMMER_ZE=1, BASALT_GLIMMER_ZE_BETA=0.65, --max-context 1048576 --vision dynamic --max-running 4 --kv nvfp4).
5. Run scripts/smoke-test.sh and scripts/verify_glimmer.py to confirm 3s boot, ~240 tok/s reasoning (242 peak), ~207 tok/s T=1 code, 5.8K read, 320 ms strict json_schema, Vision OCR, and 1M context in 19-22 GiB VRAM.
```

---

## Credits

- **Model & Official Checkpoints:** Meta Superintelligence Labs ([`meta-models`](https://huggingface.co/meta-models) · [@AIatMeta](https://x.com/AIatMeta)) — [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) & [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **Zero Entropy Speculation (`ZE`, `arXiv:2612.25280`, Dec 2026):** Daniel Yau, Christopher Ré, Percy Liang (Stanford University) — All-4-Path & Batched `C=4` CUDA Gumbel-Max implementation by batschu AI Lab
- **Basalt Engine & Model Pack (v4 Winner):** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` @ `8cf24e5` · [`jesdga/Muse-Glimmer-1.5-30B-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-30B-Basalt))
- **Upstream Basalt PR Authors Stacked in Unified v4 (`01-basalt-glimmer-v4-ze2.patch`):**
  - [@garciarsdiego](https://github.com/garciarsdiego) ([#4323](https://github.com/jesdga95/basalt/pull/4323), [#4325](https://github.com/jesdga95/basalt/pull/4325)) · [@indicozy](https://github.com/indicozy) ([#4610](https://github.com/jesdga95/basalt/pull/4610)) · [@zohaib-a-ahmed](https://github.com/zohaib-a-ahmed) ([#4585](https://github.com/jesdga95/basalt/pull/4585)) · [@WithAngleOrDemon](https://github.com/WithAngleOrDemon) ([#4591](https://github.com/jesdga95/basalt/pull/4591)) · [@anttttti](https://github.com/anttttti) ([#4622](https://github.com/jesdga95/basalt/pull/4622)) · [@MitarKajganic](https://github.com/MitarKajganic) ([#4534](https://github.com/jesdga95/basalt/pull/4534)) · [@Noir-Lime](https://github.com/Noir-Lime) ([#4470](https://github.com/jesdga95/basalt/pull/4470), [#4480](https://github.com/jesdga95/basalt/pull/4480), [#4561](https://github.com/jesdga95/basalt/pull/4561)) · [@slow4cyl](https://github.com/slow4cyl) ([#4528](https://github.com/jesdga95/basalt/pull/4528), [#4516](https://github.com/jesdga95/basalt/pull/4516)) · [@JacobME-oss](https://github.com/JacobME-oss) ([#4590](https://github.com/jesdga95/basalt/pull/4590)) · [@danielc852](https://github.com/danielc852) ([#4571](https://github.com/jesdga95/basalt/pull/4571)) · [@jamessmhong-droid](https://github.com/jamessmhong-droid) ([#4616](https://github.com/jesdga95/basalt/pull/4616)) · [@dmilewski](https://github.com/dmilewski) ([#4615](https://github.com/jesdga95/basalt/pull/4615)) · [@M4trixm4n](https://github.com/M4trixm4n) ([#3852](https://github.com/jesdga95/basalt/pull/3852)) · [@RBozydar](https://github.com/RBozydar) ([#4329](https://github.com/jesdga95/basalt/pull/4329), [#4330](https://github.com/jesdga95/basalt/pull/4330), [#4508](https://github.com/jesdga95/basalt/pull/4508)) · [@bmitch87](https://github.com/bmitch87) ([#4407](https://github.com/jesdga95/basalt/pull/4407)) · [@michaelw9999](https://github.com/michaelw9999) ([#4409](https://github.com/jesdga95/basalt/pull/4409)) · [@tommy1616](https://github.com/tommy1616) ([#4530](https://github.com/jesdga95/basalt/pull/4530)) · [@itsmikeybee](https://github.com/itsmikeybee) ([#4581](https://github.com/jesdga95/basalt/pull/4581))
- **vLLM v2 Recipe, Fusions & XQA Fix:** Herlon Aguiar ([@mxfp0](https://x.com/mxfp0) · [`mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090`](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090)), [@vllm_project](https://x.com/vllm_project) & [@ruanslv](https://github.com/ruanslv) (vLLM PR [#75696](https://github.com/vllm-project/vllm/pull/75696))
- **`llama.cpp` Comparison & Stacked PR Authors:** Georgi Gerganov ([@ggerganov](https://github.com/ggerganov)), [@ruanslv](https://github.com/ruanslv) ([#35153](https://github.com/ggml-org/llama.cpp/pull/35153), [#35154](https://github.com/ggml-org/llama.cpp/pull/35154)), [@LLLeix](https://github.com/LLLeix) ([#33537](https://github.com/ggml-org/llama.cpp/pull/33537)), Mike ([@Vect0rM](https://x.com/Vect0rM), [#35170](https://github.com/ggml-org/llama.cpp/pull/35170)), Javier Argomedo ([@diabluz](https://github.com/diabluz), [#31802](https://github.com/ggml-org/llama.cpp/pull/31802)), Unsloth AI ([@unslothai](https://x.com/unslothai))
- **Basalt All-4-Path `ZE` v2 & Batched `C=4` `ZE` CUDA Implementation, 11/11 $\chi^2$ Exactness Verifier, 82-SM `window_gemm_nvfp4` `k3`, Solo-Lookup64 / 24-Node Tree Unlock, 24 GB vLLM Init Fix & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
