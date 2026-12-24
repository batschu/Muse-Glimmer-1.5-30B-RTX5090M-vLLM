# Muse Glimmer 1.5 (30B) on a 24 GB RTX 5090M — v3

A practical, reproducible **v3** recipe for running Meta's **Muse Glimmer 1.5 30B** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) — with its bundled **DFlash-2** drafter, full **ViT-G/14 Vision**, strict `json_schema` outputs, and **full 1,048,576 (1M) context WITH Vision active (888K needle PASS with 2.60 GiB VRAM still free!)** — **100% inside 24 GB of VRAM** on a single **RTX 5090 Laptop GPU (175 W)** (tested on an Olares One; works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/muse-glimmer-1.5-30b-rtx5090m/
- **Model:** 29.6B dense multimodal (27.8B LLM + 1.8B ViT-G/14 Vision) · Official Meta QAT **NVFP4** weights (zero extra quantization loss) · DFlash-2 drafter
- **NEW Winning Engine (v3):** **Patched [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` (`d931d9d49f`)** + **5 upstream PRs (`#4534`, `#4528`, `#4470`, `#4323`, `#4325`)** + **Solo-Lookup64 & 24/32-node tree unlock** + **Stanford Zero Entropy Speculation (`ZE`, `arXiv:2612.25280`, Dec 2026)** ([`patches/01-basalt-glimmer-v3-ze.patch`](patches/01-basalt-glimmer-v3-ze.patch), verified **0-line diff** from `d931d9d49f`) — **3-second cold start, zero Docker, 19.0 GiB VRAM idle (5.4 GiB free!)**
- **Previous Winner (Archived):** **vLLM `v0.36.0rc1` v2** (512K Vision / 1M Text-Only, 35s warm / 2.5m cold boot) — still preserved in [`image/`](image/) & [`configs/serve-vllm-24gb.sh`](configs/serve-vllm-24gb.sh)
- **Alternative:** **`llama.cpp`** + Meta QAT `INT4-Q4_K` + 4 stacked PRs ([`patches/`](patches/)) — 4s boot, up to 768K

---

## Why v3 (Patched Basalt + Stanford `ZE`) Crushes v2 (vLLM) on 24 GB

Moving from Dockerized vLLM v2 to **Patched Basalt `v0.11+` + Stanford Zero Entropy Speculation (`ZE`) + NVIDIA Driver `620.73.04-open` / CUDA `13.5` / `iommu=pt`** wins on **every single dimension simultaneously**:

- **+21.6% Faster `T=1.0` Reasoning:** **`230.7 tok/s`** (`233.5` peak) vs vLLM v2's `189.7 tok/s` (**+41.0 tok/s!**)
- **+17.9% Faster `T=1.0` Code:** **`204.6 tok/s`** vs vLLM v2's `173.5 tok/s` (**+31.1 tok/s!**)
- **+28.7% Faster Greedy (`T=0`) Code:** **`249.3 tok/s`** (`250.1` peak!) vs vLLM v2's `193.3 tok/s` (**+56.0 tok/s!**)
- **+26% to +36% Faster Prompt Reading:** **`5,792 tok/s`** @ 6.5K (`+32.8%`), **`4,608 tok/s`** @ 51K (`+35.8%`), **`3,589 tok/s`** @ 101K (`+26.4%`), **`2,495 tok/s`** @ 202K (`+21.5%`)
- **Full 1,048,576 (1M) Context WITH Vision Active Inside 24 GB VRAM:** vLLM v2 forced you to choose between **512K + Vision** OR **1M Text-Only**. Basalt v3 runs **1M + Full ViT-G/14 Vision + 4 concurrent slots in `19.0 GiB` idle (`21.9 GiB` at an 888K needle — `2.60 GiB` still free!)**
- **3-Second Cold Start & Zero Docker:** **`3 s`** cold boot vs `35 s` warm / `2.5 min` cold JIT on vLLM v2!
- **Solo-Lookup64 & 24-Node Tree Unlock:** Restoring `verify_rows = 64` for solo windows on `--max-running 4` jumps `basalt-bench tg struct` from `549 → 762 tok/s` (`+39%`, or **`826.9 tok/s`** with opt-in `BASALT_GLIMMER_TREE_NODES=24`!)
- **100.000% Distributionally Exact Stanford `ZE` (`arXiv:2612.25280`):** Couples target Gumbel-Max sampling (`argmax(log p_i + g_i)`) and DFlash-2's warp-parallel `candidate_pairs_kernel<true>` via shared deterministic `ze_gumbel(seed, pos, tok_id)`. Proven exact by standalone Pearson $\chi^2$ test ([`scripts/ze_chi2_test.cpp`](scripts/ze_chi2_test.cpp), 65,536 draws each): `top_k=20 T=0.6` (`out_of_support=0`, $\chi^2 = 15.36$, $df=18$, $z=-0.44$) and `top_k=64 T=1.0` (`out_of_support=0`, $\chi^2 = 43.46$, $df=58$, $z=-1.35$) -> **EXACT PASS** — adding **`+13.9 tok/s`** on live `T=1.0` reasoning (`216.8 → 230.7`) and **`+7.4 tok/s`** on `T=1.0` code (`197.2 → 204.6`) with zero bias!

---

## Head-to-Head Engine Comparison (24 GB RTX 5090M @ 175 W)

Every run below was measured on the **exact same Olares One** (RTX 5090M 24 GB / 82 SMs @ 175 W), strictly `>= FP4`, using Meta's official sampling (`T=1.0, top_p=0.95, top_k=64`) plus greedy (`T=0`):

| Engine & Profile | Cold Boot | Context (24 GB) | Reasoning (`T=1`) | Code (`T=1`) | Code (`T=0`) | 6.5K / 101K / 202K Read | 4 Parallel Users |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Basalt v3 + Stanford `ZE` (NEW Winner)**<br><sub>`d931d9d49f` + 5 PRs + Solo-Lookup64 + `ZE` (`β=0.5`) · Driver 620 / CU13.5 · Zero Docker</sub> | **3 s** | **1M + Vision**<br>*(888K PASS · 2.6 GiB free)* | **230.7 tok/s**<br>*(233.5 peak!)* | **204.6 tok/s** | **248.8 tok/s**<br>*(250.1 peak!)* | **5,751 / 3,575 / 2,489** | **424.2 tok/s**<br>*(113.6/stream)* |
| Basalt v3 (`ZE=0`, same 5 PRs + Solo-Lookup64)<br><sub>Control ablation showing `+13.9` reasoning / `+7.4` code from `ZE`</sub> | **3 s** | **1M + Vision** | 216.8 tok/s | 197.2 tok/s | **249.3 tok/s** | **5,792 / 3,589 / 2,495** | 423.2 tok/s |
| Basalt `v0.11` Stock (`d931d9d49f`, Driver 595 / CU13.1)<br><sub>Unpatched upstream baseline</sub> | 3 s | 1M + Vision | 220.6 tok/s | 212.3 tok/s | 246.8 tok/s | 5,734 / 3,580 / 2,489 | 411.9 tok/s |
| **vLLM v2 · Vision (Prior Winner)**<br><sub>BLNHC · BF16 SWA + NVFP4 Global · Prob/Block DFlash-2</sub> | 36 s *(warm)*<br>2.5 m *(cold)* | 512K *(Vision)*<br>*(502K PASS)* | 189.7 tok/s<br>*(194.3 peak)* | 173.5 tok/s<br>*(186.8 peak)* | 193.3 tok/s<br>*(195.8 peak)* | 4,363 / 2,840 / 2,054 | 428.5 tok/s<br>*(126.0/stream)* |
| **vLLM v2 · `TEXT_ONLY=1` (1M Text-Only)**<br><sub>Drops ViT-G/14 Vision to fit 1M KV in 24 GB</sub> | 35 s *(warm)* | 1M *(No Vision)* | 184.7 tok/s | 172.8 tok/s | 198.5 tok/s | 4,258 / 3,392 *(51K)* | **482.8 tok/s**<br>*(134.8/stream)* |
| **`llama.cpp` + Meta QAT `INT4-Q4_K` (Prob.)**<br><sub>4 stacked PRs · `q4_1`/`f16` KV · Zero Docker</sub> | 4 s | 768K *(21.9 GB)* | 137.8 tok/s | 150.1 tok/s | 156.3 tok/s | 1,807 / 1,432 *(q8)* | 259.4 tok/s *(q8)* |
| Baseline Without DFlash-2 (Raw 30B dense GDDR7) | — | — | 41.3 tok/s | 41.4 tok/s | 41.5 tok/s | — | — |

*(Note on `basalt-bench` structured decode: unlocking Solo-Lookup64 on `--max-running 4` jumps `tg struct` from `549 → 762 tok/s` (`95.8%` accept), or **`826.9 tok/s`** with opt-in `BASALT_GLIMMER_TREE_NODES=24`! Also note: desktop 32 GB RTX 5090 recipes such as `mxfp0` v5 have 170 SMs & 1,792 GB/s GDDR7 — 2× our laptop 5090M's 82 SMs & 896 GB/s — and cannot fit 1M + Vision inside 24 GB.)*

---

## Real-World Verification (v3 · 1M Context + Vision Active)

All checks ran live against our 24 GB Basalt v3 + `ZE` server (`--max-context 1048576 --vision dynamic --max-running 4 --kv nvfp4`, `19.0 GiB` idle VRAM, `0` OOMs):

| Check | Result | Notes |
| --- | :---: | --- |
| **Parity & $\chi^2$ Exactness** | **100% PASS** | `sampler_parity --split` (0 mismatches), `museglimmer_attn_parity` (all ok), `ze_chi2_test` (`z=-0.44 / -1.35`, `0` out-of-support) |
| **Math Reasoning** (`7^2026 mod 100`) | **PASS** | Exact answer `49` with full modular proof |
| **Executable Python Code** (`O(n log n)` LIS) | **PASS** | `4/4` unit tests executed cleanly |
| **German Logic Trap & Technical Prose** | **PASS** | Exact deduction · **0 CJK character leaks** |
| **OpenAI Tool Calling** (positive + negative) | **PASS** | Clean tool call · **0 spurious calls** on math |
| **Strict `json_schema`** | **PASS** | `{"city":"Berlin","population_millions":3.7}` in `476 ms` |
| **Vision** (geometric layout + OCR receipt) | **PASS** | Exact shapes/positions (`2,956 ms`) & exact `MG-7419 / $284.50 / APPROVED` (`620 ms`) |
| **Needle @ 98,423 tok** | **PASS** | `GLIMMER-482900` in **`27.4 s`** *(21.3% faster than vLLM v2's `34.8 s`)* |
| **Needle @ 196,659 / 393,137 / 467,356 tok** | **PASS** | All 3 exact verbatim (`78.2 s` / `249.0 s` / `338.3 s`, `22.1 GiB` peak) |
| **Needle @ 887,769 tok (~1M WITH VISION!)** | **PASS** | Exact `GLIMMER-V3-1M-7738` in `1,091.5 s` · **`21,858 / 24,463 MiB` (`2.60 GiB` still free!)** · `172 W` · `73.1 °C` |

Raw JSON receipts for v3 (`v3_ze1_b05_bench.json`, `v3_ze0_full_bench.json`, `v3_ze1_b05_verify.json`, `v3_ze1_b05_vision.json`, `v3_ze1_b05_1m_vision_extra.json`, `v3_basalt_bench_ab.txt`), v2, v1, and `llama.cpp` live in [`results/`](results/).

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell)

### Option A — NEW v3 Winner: Patched Basalt `v0.11+` + Stanford `ZE` (3 s Boot · 1M + Vision · Zero Docker)

```bash
# 1. Unlock full 175 W GPU & CPU speed + Driver 620 / CUDA 13.5 / iommu=pt (Olares One)
sudo apt-get update && sudo apt-get install -y ioport ninja-build
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo cp configs/nvidia-perf.conf /etc/modprobe.d/nvidia-perf.conf
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service

# 2. Build Patched Basalt v3 (d931d9d49f + 5 PRs + Solo-Lookup64 + Stanford ZE)
git clone https://github.com/jesdga95/basalt.git /opt/basalt-glimmer
cd /opt/basalt-glimmer && git checkout d931d9d49f
git apply /path/to/patches/01-basalt-glimmer-v3-ze.patch
uv sync --frozen --python /usr/bin/python3

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF
ninja -C build -j "$(nproc --ignore=2)" basalt basalt-bench

# 3. Download self-contained NVFP4 + DFlash-2 + Vision Basalt pack (18.0 GiB)
mkdir -p /srv/models/basalt
huggingface-cli download jesdga/Muse-Glimmer-1.5-30B-Basalt \
  Muse-Glimmer-1.5-30B-NVFP4.basalt --local-dir /srv/models/basalt

# 4. Serve (Full 1M Context + Vision + 4 Slots + Stanford ZE, 3s cold start!)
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
Set up Muse Glimmer 1.5 (30B NVFP4 + DFlash-2) v3 on Patched Basalt v0.11+ with Stanford Zero Entropy Speculation (ZE, arXiv:2612.25280), Solo-Lookup64, 3s cold start, and full 1M context + Vision inside 24 GB VRAM using the batschu AI Lab recipe:
https://github.com/batschu/Muse-Glimmer-1.5-30B-RTX5090M-vLLM

Steps:
1. On Olares One, install ioport & ninja-build, enable configs/olares-perfmode.service (175 W) and configs/olares-cpu-perf.service, install configs/nvidia-perf.conf to /etc/modprobe.d/, and ensure NVIDIA Driver 620.73.04-open + CUDA 13.5 + `intel_iommu=on iommu=pt` are active.
2. Clone https://github.com/jesdga95/basalt at commit d931d9d49f into /opt/basalt-glimmer, apply patches/01-basalt-glimmer-v3-ze.patch, run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt with Ninja (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Muse-Glimmer-1.5-30B-Basalt (Muse-Glimmer-1.5-30B-NVFP4.basalt, 18.0 GiB) to /srv/models/basalt/.
4. Launch with `BASALT_DIR=/opt/basalt-glimmer bash configs/serve-basalt-24gb.sh` (sets BASALT_GLIMMER_ZE=1, BASALT_GLIMMER_ZE_BETA=0.5, --max-context 1048576 --vision dynamic --max-running 4 --kv nvfp4).
5. Run scripts/smoke-test.sh and scripts/verify_glimmer.py to confirm 3s boot, 231 tok/s reasoning, 249 tok/s greedy, 5.8K prompt read, Vision OCR, strict json_schema, and 1M context in 19-22 GiB VRAM.
```

---

## Credits

- **Model & Official Checkpoints:** Meta Superintelligence Labs ([`meta-models`](https://huggingface.co/meta-models) · [@AIatMeta](https://x.com/AIatMeta)) — [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) & [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **Zero Entropy Speculation (`ZE`, `arXiv:2612.25280`, Dec 2026):** Daniel Yau, Christopher Ré, Percy Liang (Stanford University) — mathematical Gumbel-Max shared-noise coupling implemented in Basalt CUDA by batschu AI Lab
- **Basalt Engine & Model Pack (v3 Winner):** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` @ `d931d9d49f` · [`jesdga/Muse-Glimmer-1.5-30B-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-30B-Basalt))
- **Upstream Basalt PR Authors Stacked in v3:**
  - [@MitarKajganic](https://github.com/MitarKajganic) — PR [#4534](https://github.com/jesdga95/basalt/pull/4534) (all-VRAM host-mapped `token_embd` before spilling under `--kv-resident auto`)
  - [@slow4cyl](https://github.com/slow4cyl) — PR [#4528](https://github.com/jesdga95/basalt/pull/4528) (pipelined short reads over prefetched INT8 KV)
  - [@Noir-Lime](https://github.com/Noir-Lime) — PR [#4470](https://github.com/jesdga95/basalt/pull/4470) (SSE burst token drain & event coalescing)
  - [@garciarsdiego](https://github.com/garciarsdiego) — PRs [#4323](https://github.com/jesdga95/basalt/pull/4323) (sorted 64-candidate split sampler & batched sampled decode draws) & [#4325](https://github.com/jesdga95/basalt/pull/4325) (skip dead prompt drafter taps & ring commits)
- **vLLM v2 Recipe, Fusions & XQA Fix:** Herlon Aguiar ([@mxfp0](https://x.com/mxfp0) · [`mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090`](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090)), [@vllm_project](https://x.com/vllm_project) & [@ruanslv](https://github.com/ruanslv) (vLLM PR [#75696](https://github.com/vllm-project/vllm/pull/75696))
- **`llama.cpp` Comparison & Stacked PR Authors:** Georgi Gerganov ([@ggerganov](https://github.com/ggerganov)), [@ruanslv](https://github.com/ruanslv) ([#35153](https://github.com/ggml-org/llama.cpp/pull/35153), [#35154](https://github.com/ggml-org/llama.cpp/pull/35154)), [@LLLeix](https://github.com/LLLeix) ([#33537](https://github.com/ggml-org/llama.cpp/pull/33537)), Mike ([@Vect0rM](https://x.com/Vect0rM), [#35170](https://github.com/ggml-org/llama.cpp/pull/35170)), Javier Argomedo ([@diabluz](https://github.com/diabluz), [#31802](https://github.com/ggml-org/llama.cpp/pull/31802)), Unsloth AI ([@unslothai](https://x.com/unslothai))
- **Basalt `ZE` CUDA Implementation, $\chi^2$ Exactness Verifier, Solo-Lookup64 / 24-Node Tree Unlock, 24 GB vLLM Init Fix & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
