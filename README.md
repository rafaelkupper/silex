<p align="center">
  <img src="assets/silex-banner.png" alt="Silex — SM86 CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Zero-dependency C++20 / CUDA SM86 core inference engine for Qwen4-35B-A3B on RTX 3090</strong><br/>
  No cuBLAS · No PyTorch · No NCCL · No NVLink · OpenAI HTTP/SSE Server (Python + HF <code>tokenizers</code>)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/2×_RTX_3090_Fresh_Code-511_tok%2Fs-ff7a1a?style=for-the-badge" alt="511 tok/s fresh code" />
  <img src="https://img.shields.io/badge/1×_RTX_3090_Fresh_Code-380_tok%2Fs-ff7a1a?style=for-the-badge" alt="380 tok/s single 3090" />
  <img src="https://img.shields.io/badge/16--Slot_Decode-1%2C005--1%2C019_tok%2Fs-ff7a1a?style=for-the-badge" alt="1,005-1,019 tok/s 16-slot decode" />
  <img src="https://img.shields.io/badge/Core_Engine-C%2B%2B20_%2F_CUDA_SM86-18181c?style=for-the-badge" alt="C++20 / CUDA SM86 Core Engine" />
  <img src="https://img.shields.io/badge/License-MIT-18181c?style=for-the-badge" alt="MIT License" />
</p>

> **507–511 tok/s** fresh C++ code (`478–482` wall), **412–418 tok/s** 5-seed mean (**437 tok/s** peak, **409–415** wall, **0-KL exact**) sampled real-world thinking+coding (`medium`, `temp=0.6`, `4K` rollout @ `128K` ctx), and **1,005–1,019 tok/s** 16-concurrent decode aggregate (**837–847 tok/s** wall including all 16 prefills) on **2× RTX 3090 over PCIe 3.0 PHB (no NVLink / no CUDA P2P)** · **380 tok/s** fresh code, **251–255 tok/s** sampled thinking+coding, and **695 tok/s** 16-concurrent decode (**608** wall) on **1× RTX 3090** (leaving the other GPU 100% idle). Full `qwen4exp` hybrid architecture with identical sparse top-512 QSA Lightning Indexer math across 1-GPU, 2-GPU, single-stream, and ragged continuous batching: 30 GDN + 10 Sparse QSA + 4-stream Hyper-Connections + Layer-1 PLE + 256-expert dynamic EP=2 MoE (`140` auto-replicated shared experts) + native `Q6_K` `lm_head` & `hc_up` + DFlash2 + Wide-64 Suffix + Looped `T=2` + `128K–256K` paged `int8` KV.

### Live Demo — `2× RTX 3090` (`UD-IQ4_XS`, Real-Time Unedited Recording)

<video src="assets/silex-demo.mp4" controls muted autoplay loop playsinline width="100%"></video>

*[Direct link: `assets/silex-demo.mp4`](assets/silex-demo.mp4) — Live streaming a thread-safe O(1) Python LRU cache + full pytest suite (`4,515` tokens in `11.49s`, peak `676 tok/s`, sustained `397.1 tok/s`, `123 ms` TTFT, `23/23` generated tests verified passing).*

---

## Decode Speed vs Hardware Cost

![Silex on Qwen4-35B-A3B Decode Speed vs Hardware Cost](assets/cost-vs-speed-silex-overlay.png)
*Base chart by [@vinrambone](https://x.com/vinrambone) (note from chart footnote: `RTX 5090 · NInfer` reports `790 tok/s` on code generation with a drafter and `500–510 tok/s` on heavy thinking). Silex points are plotted on the 512-token fresh C++ coding benchmark (`strata_code_cpp_512`: `510.9` on `2× 3090 UD-IQ4_XS`, `419.8` on `2× 3090 True Q8_0`, `380.1` on `1× 3090 UD-IQ4_XS`).*

---

## Verified Performance (Dual & Single RTX 3090, PCIe 3.0 PHB, No NVLink)

| Workload / Gate | `2× RTX 3090` `UD-IQ4_XS` | `1× RTX 3090` `UD-IQ4_XS` (GPU 1 only) | `2× RTX 3090` `True Q8_0` |
|---|---|---|---|
| **Raw `T=1` CUDA Graph Decode** | **`191.2 tok/s`** | **`185.3 tok/s`** | **`177.8 tok/s`** |
| **Fresh C++ Code (`strata_code_cpp_512`, greedy)** | **`510.9 tok/s`** (`482.0` wall) | **`380.1 tok/s`** (`+18.2%` vs Strata `321.6`) | **`419.8 tok/s`** (`461.8` M2B `code_lru`) |
| **Real Coding (`medium`, sampled `T=0.6`, `T=1`, `4K` @ `128K` ctx, 0-KL)** | **`412.0–418.4 tok/s`** 5-seed mean (`409–415` wall, **`437.1`** peak) | **`255.1 tok/s`** `2K` (`252.9` wall) / **`251.0`** `4K` | — |
| **Real Coding (`medium`, sampled `T=0.6`, Looped `T=2`, post-fix)** | **`112.9 tok/s`** (`112.3` wall) | *`T=1` only* | **`113.8 tok/s`** *(greedy `T=2`)* |
| **Thinking Math (`think_math_512`, greedy)** | **`523.5–545.1 tok/s`** | **`379.7 tok/s`** (`+5.0%` vs Strata `361.7`) | **`431.4 tok/s`** |
| **Sampled Prose / Code (`temp=0.6`, post-fix `verify_gpu_hardening.py`)** | **`266.4`** (`256.4` wall) / **`265.6 tok/s`** (`258.0` wall) | **`192.9`** (`188.0` wall) / **`245.5 tok/s`** (`239.6` wall) | `209.6` *(greedy)* |
| **Mixed-Temp Ragged (`B=4`, `T=0/0.3/0.6/1.0`, graphed)** | **`329.4 agg tok/s`** | **`243.8 agg tok/s`** | **`311.3 agg tok/s`** |
| **Wide-64 Copy-Edit (`code_copyedit_wide64`)** | **`652.2`** HTTP / **`820.0`** M2B | **`595.9`** shootout / **`696.4`** HTTP | **`618.5`** shootout / **`755.1`** M2B |
| **8-Concurrent Aggregate (`B=8`, 16-slot CUDA Graph)** | **`827–843 tok/s`** dec (`706–718` wall, `103–105/user`) | **`600.4 tok/s`** dec (`532.0` wall, `75.1/user`) | **`725.0 tok/s`** dec (`624.8` wall, `90.6/user`) |
| **16-Concurrent Aggregate (`B=16`, 16-slot CUDA Graph)** | **`1,005–1,019 tok/s`** dec (`837–847` wall, `63–64/user`) | **`695.3 tok/s`** dec (`608.3` wall, `43.5/user`) | **`880.8 tok/s`** dec (`740.0` wall, `55.0/user`) |
| **Long Context (`64K–256K` Sparse Top-512 Parity)** | **`3/3` @ `128K`** (`98.8K`-tok needle, `1.85K` pf), `64K–256K` sparse top-512 | `64K` deterministic sparse top-512 (single + ragged, `1.2 GiB` free) | **`3/3` @ `64K` & `3/3` @ `256K`** (`5,734`-tok `0`-diff repeat) |
| **Quality / Vision / Thermals** | `M4 8/8 PASS`, `5/5` probe, `0 MiB` Vision, `45–55°C` | `M5 ALL PASS`, `5/5` probe, `0 MiB` Vision, `55–59°C` | `seed=42 PASS`, `46–57°C` |

### Complete 11-Prompt Head-to-Head Shootout + Real Coding (`tests/bench_shootout.py`)

Reporting **every prompt** in the suite without omission (including lower-acceptance prose prompts and the 4 prompts where `1× RTX 3090` Silex trails `1× RTX 3090` Strata):

| Prompt (400–512 tok; `real_coding` = 4,096 tok) | `Strata SM86 1× 3090` | `Silex 1× 3090` (GPU 1) | `1-GPU Delta` | `Silex 2× 3090 UD-IQ4_XS` |
|---|---:|---:|---:|---:|
| `prose_greedy_400` | `211.0` | `199.2` | `-5.6%` | **`249.2 tok/s`** |
| `prose_stoch_400` *(re-measured post-fix, `temp=0.6`)* | `203.5` *(`0.7`)* | `192.9` (`188.0` wall) | `-5.2%` | **`266.4 tok/s`** (`256.4` wall) |
| `fresh_code_py_512` | `287.6` | **`325.1`** | **`+13.0%`** | **`434.1 tok/s`** |
| `fresh_code_cpp_512` | `252.5` | **`274.3`** | **`+8.6%`** | **`352.2 tok/s`** |
| `fresh_code_stoch_512` *(re-measured post-fix, `temp=0.6`)* | `296.4` *(`0.7`)* | `245.5` (`239.6` wall) | `-17.2%` | **`265.6 tok/s`** (`258.0` wall) |
| `think_math_512` | `361.7` | `312.9` *(cvec)* / **`379.7`** *(Pass 2)* | **`+5.0%`** | **`523.5–545.1 tok/s`** |
| `think_math_hard_512` | `310.4` | **`374.8–390.2`** | **`+20.7%`** | **`468.8 tok/s`** |
| `code_copyedit_wide64` | `473.5` | **`595.9`** | **`+25.9%`** | **`650.8 tok/s`** *(M2B: `820.0`)* |
| `strata_code_py_512` | `316.6` | **`316.9`** | **`+0.1%`** | **`400.9 tok/s`** |
| `strata_code_cpp_512` | `321.6` | **`380.1`** | **`+18.2%`** | **`510.9 tok/s`** (`482.0` wall) |
| `strata_math_think_512` | `364.1` | **`373.9`** | **`+2.7%`** | **`470.8–525.3 tok/s`** |
| **`real_coding_med_samp_t1`** *(medium, `T=0.6`, `4K` @ `128K` ctx, 0-KL)* | — | **`255.1`** (`252.9` wall) / **`251.0`** | — | **`412.0–418.4 tok/s`** mean (`409–415` wall, **`437.1`** peak) |
| **`real_coding_med_samp_t2`** *(medium, `T=0.6`, Looped `T=2`, post-fix)* | — | *N/A* | — | **`112.9 tok/s`** (`112.3` wall) |

*Benchmark date note:* `2× RTX 3090 UD-IQ4_XS` `real_coding_med_samp_t1` (`4K` @ `128K` ctx, `temp=0.6`, `top_p=0.95`, `min_p=0.05`, `effort=medium`) was re-measured on Dec 10, 2026 across 5 seeds (`42, 101, 202, 303, 404`, `100%` default flags, `0-KL` exact certified Leviathan/Chen rejection sampling with full-vocab fallback) after adding 100%-graphed stochastic verify (`T=2..8`), calibrated continuous `OPTK`, dynamic EP=2 shared-expert balancing (`140` shared experts), native `MatQ6_K_SOA` `lm_head` + all 81 `hc_up` matrices, `512`-thread 32-half-warp `IQ4_XS` `MoE_GU`, shared-memory `Q8_1` DP4A `ShExp`, and the 10L QSA overhaul (`308.5 -> 412.0–418.4 tok/s` mean, `437.1` peak; greedy `strata_code_cpp_512 = 506.6 tok/s`; `3/3` `128K` needle recall; `19/19` CPU unit tests + `verify_gpu_hardening.py` PASS). Earlier `1× 3090` / `T=2` sampled rows were measured on Dec 9, 2026 via [`tests/verify_gpu_hardening.py`](tests/verify_gpu_hardening.py); earlier greedy rows come from `tests/bench_shootout.py`.

### Concurrent Aggregate Scaling (`B = 1, 8, 16`, 256 tokens/request, `64K` context, 16 slots)

Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) against `/v1/chat/completions` with distinct coding/systems prompts (`8/8` and `16/16` verified distinct & coherent). `B = 1` runs the DFlash2 + Wide-64 Suffix speculative path (and recovers Wide-64 Suffix speculation after returning from ragged to `B = 1` on slot 0); `B = 2..16` runs lazy-captured per-`B` CUDA-Graphed ragged continuous batching (for both greedy and mixed-temperature stochastic batches with exact per-slot `inv_temp`, and deterministic top-512 sparse Lightning Indexer parity on both `2× 3090` and `1× 3090` past `2,048` tokens):

| Silex Profile | `B = 1` Decode (`spec`) | `B = 8` Decode Agg (`per-user`) | `B = 8` Wall Agg *(incl. 8 prefills)* | `B = 16` Decode Agg (`per-user`) | `B = 16` Wall Agg *(incl. 16 prefills)* | Free VRAM @ 64K / 16 slots |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `UD-IQ4_XS`** *(with sparse ragged idx)* | `490–595 tok/s` | **`827.1 tok/s`** (`103.4`) | `706.1 tok/s` (`88.3`) | **`1,004.9 tok/s`** (`62.8`) | `836.5 tok/s` (`52.3`) | `7.9 / 11.5 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`EP=2/TP=2`) | `363.0 tok/s` | **`725.0 tok/s`** (`90.6`) | `624.8 tok/s` (`78.1`) | **`880.8 tok/s`** (`55.0`) | `740.0 tok/s` (`46.3`) | `1.6 / 3.5 GiB` |
| **`1× RTX 3090` `UD-IQ4_XS`** *(with sparse ragged idx, `GPU 1`)* | `380.0 tok/s` | **`600.4 tok/s`** (`75.1`) | `532.0 tok/s` (`66.5`) | **`695.3 tok/s`** (`43.5`) | `608.3 tok/s` (`38.0`) | `1.2 GiB` (`GPU 0` `0%` idle) |

*Note on KV pool sizing & admission:* `--max-seq` sets the shared paged KV pool capacity across all concurrent slots (e.g., `65,536` tokens shared across up to `16` slots). Prompts exceeding `max_seq` or containing invalid token IDs fail fast with **HTTP `400`**; concurrent arrivals when free KV pages cannot cover prompt + decode headroom stay queued in backpressure until active slots drain, and any unrecoverable KV exhaustion fails cleanly with **HTTP `503`** rather than writing past page bounds.

---

## Output Fidelity (Hard Data vs `llama.cpp` & `Strata`)

Measured on **48 teacher-forced Top-20 logprob checkpoints** (Python code, math, systems prose, JSON) and **10 greedy rollouts** on the exact same GGUF weights, including a controlled A/B swapping the `Q8_0` MoE router back to exact `FP32`:

| Engine Pair | Router | 48-Ckpt Top-1 | Mean KL | Median KL | 10 Greedy Rollouts (Exact / Char Sim) |
|---|---|---:|---:|---:|---|
| **`Silex UD-IQ4_XS`** vs `llama.cpp UD-IQ4_XS` | **`Q8_0`** | **`42/48` (`87.5%`)** | **`0.0653`** | `0.0215` | **`5/10` (`0.8785`)** |
| **`Silex UD-IQ4_XS`** vs `llama.cpp UD-IQ4_XS` | Exact `FP32` | `42/48` (`87.5%`) | `0.0645` | `0.0139` | `5/10` (`0.8251`) |
| `Strata UD-IQ4_XS (df2q8)` vs `llama.cpp UD-IQ4_XS` | — | — | — | — | `5/10` (`0.8345`) |
| **`Silex UD-IQ4_XS`** vs `llama.cpp Q8_0` | **`Q8_0`** | **`45/48` (`93.75%`)** | **`0.1001`** | **`0.0412`** | `4/10` (`0.8139`) |
| `llama.cpp UD-IQ4_XS` vs `llama.cpp Q8_0` *(quant floor)* | `FP32` | `40/48` (`83.3%`) | `0.1003` | `0.0416` | `4/10` (`0.8258`) |
| **`Silex True Q8_0`** vs `llama.cpp Q8_0` | **`Q8_0`** | **`44/48` (`91.7%`)** | **`0.0806`** | `0.0174` | **`5/10` (`0.8339`)** |
| **`Silex True Q8_0`** vs `llama.cpp Q8_0` | Exact `FP32` | `44/48` (`91.7%`) | `0.0822` | `0.0138` | `5/10` (`0.8479`) |

*Known numerical trade-offs:*
- **`Q8_0` MoE Router:** Swapping `Q8_0` vs `FP32` routing produces identical Top-1 (`42/48` on `UD-IQ4_XS`, `44/48` on `True Q8_0`) and a `+0.0008` Mean KL delta on `UD-IQ4_XS` (`-0.0016` on `True Q8_0`).
- **Fused `atomicAdd` `Q4_K` MoE Down (`UD-IQ4_XS` only):** Trades strict bit-repeatability across runs (~1-ULP FP32 accumulation-order variance on razor-thin logit ties) for `-0.156 ms/step`. `True Q8_0` uses deterministic reduction and passes exact `seed=42` repeatability.
- **Stochastic Speculative Sampling (`temperature > 0`):** Performs exact `0-KL` Leviathan/Chen rejection sampling (plus opt-in Sun et al. Block Verification via `SILEX_BLOCK_VERIFY=1`) over the merged top-256 sharded target logits with exact global `sum_exp`, exact missing-mass shortlist certification + automatic full-vocab D2H fallback, and 100%-graphed `graph_verify_stoch[2..8]` with calibrated continuous `OPTK` (`T=2..8`).

---

## Key Engineering Highlights

1. **Lock-Free 64-Bit PCIe PHB Doorbell AllReduce (`6.1 µs` vs. NCCL's `~50–80 µs`):**
   Mapped pinned host buffers with `uint64_t` monotonic sequence counters, writer-side `__threadfence_system()`, `st_release_sys_u64` / `ld_acquire_sys_u64`, bounded peer-fault timeouts (`clock64()` → `__trap()`), `512`-thread packed FP16 transfers (`uint4`), and MoE AllReduce overlapped on `copy_s` behind Shared Expert compute — eliminating the no-NVLink dual-GPU bottleneck across all 80 syncs/step.
2. **SM86-Native Packed SOA Kernels (`85–93%` GDDR6X Bandwidth):**
   - **6-instruction bit-exact PTX `prmt.b32` `512`-thread 32-half-warp `IQ4_XS` MoE Gate/Up** (verified `65,536 / 65,536` bit-exact) + **fused atomic `HW16 uint4` `Q4_K` MoE Down** + **dynamic EP=2 auto-replicated shared experts** (`140` shared experts with 256-thread parallel weighted prefix-sum balancing, zero extra comm).
   - **Native `MatQ6_K_SOA` `lm_head` & all 81 `hc_up` matrices** (`512`-thread 2-stream `1×` weight read + fused DFlash2 tap capture), **`4×`-parallel `dim3(4, T)` Hyper-Connections combine+norm**, and **`splitk8` HC Down**.
   - **`1×`-W-read `128×128` Shared Expert GU + `256`-CTA shared-memory `Q8_1` DP4A Down** + **`Q8_0` `__dp4a` MoE router with parallel `moe_out` zeroing** + **fused 10L QSA QKV+Idx GEMM/prep, register-cached Top-512, and 8-token FA-2 shared-KV FlashDecoding**.
   - **Pure-PTX SM86 `mma.m16n8k32` INT8 Tensor-Core Prefill** (`1,735–1,850 tok/s` at `64K`–`256K` context).
3. **Full Per-GPU CUDA Graphs + `1.09 ms` DFlash2 Q8 + Wide-64 Suffix Drafting:**
   Whole-model CUDA Graphs for `T=1`, `T=2..8` & `16` greedy & stochastic verify (with 2-stage parallel logits stats/top-K and calibrated continuous `OPTK`), `T=256` TC prefill, `commit[1..8]`, and `B=1..16` greedy & stochastic ragged decode (with per-slot `inv_temp`), paired with a GPU0-only `65K` single-graph Split-K FA-2 DFlash2 drafter (`1.09 ms/step`) and Wide-64 SuffixDrafter (which automatically re-syncs when returning from ragged to `B=1` on slot 0).
4. **Hardened Serving & Continuous Batching Layer:**
   - `256K` Paged `int8` QSA KV Cache + 4-token compressed `int8` Lightning Indexer + **deterministic 32-bit radix + CTA prefix-sum top-512 selector** (zero `atomicAdd` tie-break races; identical sparse math on `2× 3090`, `1× 3090`, single-stream, and ragged continuous batching).
   - Shared continuous-batching scheduler (`src/daemon_common.hpp`) with KV admission backpressure, HTTP `400` on invalid/oversized prompts vs HTTP `503` on KV pool exhaustion, streaming AND non-streaming disconnect `CANCEL <rid>` slot reclamation, `stop` sequences, `top_k`, `tool_choice` (`none`/`auto`/`required`/named), `response_format` validation, `data:`-only default `image_url` guard (opt in to local paths via `SILEX_ALLOW_LOCAL_IMAGE_PATHS=1`), daemon-exit wakeup & `/health` `503`, streaming `<tool_call>` delta emission, multi-turn `tool_calls`/`role=tool` prompt history, multi-image `SVE1` concatenation, overflow-checked GGUF/DFlash2/safetensors loaders, and cryptographic default seeds.
   - Native Looped `T=2` adapter (`Qwen4-35B-A3B-Loop.safetensors`) with `0 ms` overhead when thinking is off (`loop_direct_t1=true`), runtime control-vector (`cvec`) projection, optional `0 MiB` VRAM CPU-offloaded Vision sidecar, and automatic `60 ms` startup bad-VRAM slab quarantine (fails fast if bit errors persist after quarantine unless `SILEX_ALLOW_UNVERIFIED_VRAM=1` is set).

---

## Requirements & Model Files Manifest

### Requirements
- **GPUs:** `1×` or `2×` NVIDIA Ampere SM86 (`RTX 3090`, 24 GB VRAM each; override `ARCH=sm_89` / `sm_80` at build time if experimenting on other CUDA architectures).
- **Toolchain:** CUDA Toolkit (`nvcc` 12.x / 13.x), `g++` with C++20 support, `make`.
- **Python (HTTP server & tests):** Python 3.10+ and `pip install tokenizers` (for standard Hugging Face `tokenizer.json`).

### Expected Model Files (`MODELS_DIR`)

| File | Required? | Purpose |
|---|---|---|
| `qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf` *(or `qwen4-35b-a3b-Q8_0-trunk40.gguf`)* | **Yes** | 40-layer Qwen4-35B-A3B trunk weights (split 1 / trunk GGUF without the host PLE table) |
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` *(or `Q8_0-00002-of-00002.gguf`)* | **Yes** | Host-resident `Q8_0` `per_layer_token_embd.weight` (`~20B` N-gram table, stays in system RAM via `mmap`) |
| `tokenizer.json` | **Yes** | Standard Hugging Face Qwen4 tokenizer file (from the model repo) |
| `dflash2-qwen4-35b-a3b-q8.pack` | Recommended | DFlash2 Q8 speculative drafter pack (`272 MiB` VRAM + `242 MiB` host RAM codebooks) |
| `Qwen4-35B-A3B-Loop.safetensors` | Optional | Native Looped `T=2` reasoning adapter (`strata_dual_coda_loop_v1`) |
| `qwen4-35b-a3b-cvec-nht.gguf` | Optional | Runtime refusal/behavior control vector |
| `mmproj-BF16.gguf` | Optional | Multimodal projector for `0 MiB` VRAM CPU Vision (requires `--vision-exe`) |

---

## Build, Host Unit Tests & Quickstart

```bash
# 1. Run host-only C++20 & Python server unit tests (no GPU / no CUDA required!)
make test-cpu

# 2. Build both CUDA daemons and all GPU test/benchmark binaries
make -j4 all
# Produces: build/silex-daemon, build/silex-1gpu-daemon, and tests in build/

# 3. Install Hugging Face tokenizer library for the OpenAI server
pip install tokenizers
```

### Run `2× RTX 3090` (`UD-IQ4_XS` — 507–511 tok/s fresh code, 412–418 tok/s sampled coding @ 128K, 1,005–1,019 tok/s 16-slot decode)

```bash
export MODELS_DIR=/path/to/models/Qwen4-35B-A3B

python3 server/server.py \
  --daemon ./build/silex-daemon \
  --trunk "$MODELS_DIR/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" \
  --ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf" \
  --tokenizer "$MODELS_DIR/tokenizer.json" \
  --dflash2 "$MODELS_DIR/dflash2-qwen4-35b-a3b-q8.pack" \
  --loop-adapter "$MODELS_DIR/Qwen4-35B-A3B-Loop.safetensors" \
  --max-seq 65536 --max-slots 16 \
  --model-id silex-iq4xs-2gpu \
  --host 127.0.0.1 --port 8089
```

*(For `True Q8_0`, pass `--trunk "$MODELS_DIR/qwen4-35b-a3b-Q8_0-trunk40.gguf"`.)*

### Run `1× RTX 3090` (`UD-IQ4_XS` — 380 tok/s fresh code, 251 tok/s sampled coding, 695 tok/s 16-slot decode)

```bash
python3 server/server.py \
  --daemon ./build/silex-1gpu-daemon \
  --trunk "$MODELS_DIR/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" \
  --ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf" \
  --tokenizer "$MODELS_DIR/tokenizer.json" \
  --dflash2 "$MODELS_DIR/dflash2-qwen4-35b-a3b-q8.pack" \
  --max-seq 65536 --max-slots 16 --gpu-id 1 \
  --model-id silex-iq4xs-1gpu \
  --host 127.0.0.1 --port 8090
```

See [configs/llama-swap.example.yaml](configs/llama-swap.example.yaml) for a ready-to-adapt `llama-swap` configuration covering all three profiles (`silex-iq4xs-2gpu`, `silex-q8-2gpu`, and `silex-iq4xs-1gpu` explicitly pinned to `--gpu-id 1`).

---

## Repository Layout

| Path | Role |
|---|---|
| `src/comm_pcie.cuh` | Lock-free 64-bit PCIe PHB zero-copy doorbell `PhbAllReduce2` (`6.1 µs` @ `T=1`, bounded peer timeout) |
| `src/gguf.{hpp,cpp}` | Zero-dependency `mmap` GGUF v3 parser |
| `src/quant_host.hpp`, `src/model_common.hpp` | Pure-host GGML block dequantizers, strict SOA unpackers, shape checks, range-checked embeddings |
| `src/kernels_q8.cuh`, `src/kernels_layers.cuh` | SOA `MatQ8_0` SM86 `__dp4a` GEMV, HC, PLE, GDN, QSA, MoE, LM-head |
| `src/kernels_batch.cuh`, `src/kernels_tc.cuh` | Weight-reuse `T=1..64` verify kernels + pure-PTX SM86 `mma.m16n8k32` INT8 Tensor Cores |
| `src/quant_soa.cuh` | 6-inst PTX `prmt.b32` `512`-thread `IQ4_XS`, `HW16 uint4` `Q4_K`, & native `MatQ6_K_SOA` (`lm_head`/`hc_up`) kernels |
| `src/kv_cache.cuh` | Paged `int8` QSA KV cache + 4-token compressed `int8` Lightning Indexer + Top-512 radix selector |
| `src/kernels_ragged.cuh` | Per-slot ragged continuous batching kernels (`B = 1..16`, with sparse top-512 Lightning Indexer) |
| `src/dflash2.{hpp,cu}`, `src/suffix_drafter.hpp`, `src/sampler.hpp` | CUDA-Graphed DFlash2 (`1.09 ms` GPU0 `65K` Split-K FA-2), Wide-64 SuffixDrafter, certified `0-KL` & Block Verification sampler |
| `src/loop_adapter.{hpp,cu}` | Native Looped `T=2` (`strata_dual_coda_loop_v1`) loader & LoRA/mixer kernels |
| `src/daemon_common.hpp` | Unified continuous-batching scheduler (`SUBMIT`, `CANCEL`, `QUIT`, KV-pool OOM guards) |
| `src/model.{hpp,cu}`, `src/engine.{hpp,cu}`, `src/server_daemon.cu` | `2× RTX 3090` (`UD-IQ4_XS` & `Q8_0`) engine & daemon (`silex-daemon`) |
| `src/engine_1gpu.{hpp,cu}`, `src/server_daemon_1gpu.cu` | `1× RTX 3090` `EP=1/TP=1` engine & daemon (`silex-1gpu-daemon`) |
| `server/server.py`, `server/tokenizer_loader.py` | OpenAI HTTP/SSE server (streaming tools, multi-turn tools, multi-image SVE1, `CANCEL`, `/health` 503) |
| `configs/llama-swap.example.yaml` | Portable `llama-swap` config for all 3 profiles |
| `tests/` | Host unit tests (`test_host_unit.cpp`, `test_scheduler_unit.cpp`, `test_server_unit.py` — 19 tests via `make test-cpu`), live GPU sparse-parity & hardening suite (`verify_gpu_hardening.py`), parity (`verify_m1_parity.py`), speculative (`run_m2b_suite.py`), `256K` needle (`run_m3_needle.py`), HTTP (`test_m4_suite.py`, `test_m5_http.py`), shootout (`bench_shootout.py`), and `B=1,8,16` aggregate (`bench_aggregate.py`) |

---

## License

MIT — see [LICENSE](LICENSE).
