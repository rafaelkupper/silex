<p align="center">
  <img src="assets/silex-banner.png" alt="Silex — SM86 CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Zero-dependency C++20 / CUDA SM86 core inference engine for Qwen4-35B-A3B on RTX 3090</strong><br/>
  No cuBLAS · No PyTorch · No NCCL · No NVLink · OpenAI HTTP/SSE Server (Python + HF <code>tokenizers</code>)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Real_Coding_(0--KL)-411_tok%2Fs-ff7a1a?style=for-the-badge" alt="411 tok/s real coding (5-seed mean)" />
  <img src="https://img.shields.io/badge/2×_3090_Peak_Code-522_tok%2Fs-ff7a1a?style=for-the-badge" alt="522 tok/s fresh code (5-run mean)" />
  <img src="https://img.shields.io/badge/1×_3090_Peak_Code-392_tok%2Fs-ff7a1a?style=for-the-badge" alt="392 tok/s single 3090 (5-run mean)" />
  <img src="https://img.shields.io/badge/16--Slot_Batch-958_tok%2Fs-ff7a1a?style=for-the-badge" alt="958 tok/s 16-slot decode" />
  <img src="https://img.shields.io/badge/License-MIT-18181c?style=for-the-badge" alt="MIT License" />
</p>

### Headline Performance *(5-run averages, PCIe 3.0 PHB — no NVLink / no CUDA P2P)*

| Profile | Real Coding *(4K, `medium`, `T=0.6`, 0-KL)* | Max Single-Stream *(C++ code / copy-edit)* | Max Batch *(16-slot greedy / `T=0.6`)* |
|---|---:|---:|---:|
| **`2× RTX 3090 · UD-IQ4_XS`** *(`128K` ctx)* | **`411 tok/s`** *(437 peak)* | **`522 tok/s`** *(554 pk · 658 edit)* | **`958` / `945 tok/s`** |
| **`2× RTX 3090 · True Q8_0`** *(`64K` ctx)* | **`343 tok/s`** *(355 peak)* | **`432 tok/s`** *(438 steady · 592 edit)* | **`832` / `843 tok/s`** |
| **`1× RTX 3090 · UD-IQ4_XS`** *(`64K` ctx, GPU 0 idle)* | **`314 tok/s`** *(327 peak)* | **`392 tok/s`** *(410 pk · 559 edit)* | **`652` / `646 tok/s`** |

**Engine overview**
- **Full `qwen4exp` hybrid architecture:** 30 GDN + 10 Sparse Top-512 QSA (identical Lightning Indexer math across 1-GPU, 2-GPU, single-stream, and ragged batching) + 4-stream Hyper-Connections + Layer-1 PLE + 256-expert MoE + Looped `T=2` adapter.
- **Zero-KL speculative decoding:** `100%`-graphed `T=2..8` greedy & stochastic verify, exact certified Leviathan/Chen rejection sampling with full-vocab fallback, DFlash2 Q8 + calibrated continuous `OPTK` + Wide-64 Suffix drafting.
- **Custom SM86 kernels & memory:** Native `Q6_K` `lm_head`, `512`-thread `IQ4_XS` MoE, dynamic EP=2 shared-expert replication (`140` shared experts), lock-free `6.1 µs` PCIe PHB doorbell AllReduce, and `128K–256K` paged `int8` KV cache.

### Live Demo — `2× RTX 3090` (`UD-IQ4_XS`, `128K`, `medium` Reasoning, `T=0.6`, 0-KL — Unedited)

<video src="assets/silex-demo.mp4" controls muted autoplay loop playsinline width="100%"></video>

*[Direct link: `assets/silex-demo.mp4`](assets/silex-demo.mp4) — Real-time unedited recording of `Real Coding` (`reasoning_effort=medium`, `T=0.6`, `top_p=0.95`, `min_p=0.05`, exact `0-KL` speculative decoding): generating a thread-safe O(1) Python LRU cache with per-entry monotonic TTL, singleflight stampede protection (`get_or_load`), and a 17-test `unittest` suite — **`14,403` tokens in `37.05 s`**, sustained **`390.4 tok/s`** (peak **`752 tok/s`**), `161 ms` TTFT, `50°C` GPU. Generated `lru_cache.py` has zero bugs (`17/17` tests pass against unmodified `lru_cache.py` after fixing 3 small typos in `test_lru_cache.py`).*

---

## Decode Speed vs Hardware Cost

![Silex on Qwen4-35B-A3B Decode Speed vs Hardware Cost](assets/cost-vs-speed-silex-overlay.png)
*Base chart by [@vinrambone](https://x.com/vinrambone) (note from chart footnote: `RTX 5090 · NInfer` reports `790 tok/s` on code generation with a drafter and `500–510 tok/s` on heavy thinking). Silex points are plotted on the 5-run mean 512-token fresh C++ coding benchmark (`strata_code_cpp_512`: `521.5` on `2× 3090 UD-IQ4_XS` @ `128K`, `432.0` on `2× 3090 True Q8_0`, `391.5` on `1× 3090 UD-IQ4_XS`).*

---

## Verified Performance (5-Run Averages, Dual & Single RTX 3090, PCIe 3.0 PHB, No NVLink)

All rows below are **5-run averages** (5 distinct seeds `42, 101, 202, 303, 404` for every sampled row) measured on Dec 10, 2026 on a single unified server per profile (`2× 3090 UD-IQ4_XS` at **`128K` ctx / `16` slots**; `1× 3090 UD-IQ4_XS` and `2× 3090 True Q8_0` at **`64K` ctx / `16` slots**):

| Workload / Gate (5-Run Mean) | `2× RTX 3090` `UD-IQ4_XS` (`128K/16`) | `1× RTX 3090` `UD-IQ4_XS` (`GPU 1`, `64K/16`) | `2× RTX 3090` `True Q8_0` (`64K/16`) |
|---|---|---|---|
| **Raw `T=1` CUDA Graph Decode** | **`191.2 tok/s`** | **`187.1 tok/s`** | **`177.8 tok/s`** |
| **Fresh C++ Code (`strata_code_cpp_512`, greedy)** | **`521.5 tok/s`** (`491.1` wall, **`554.3`** peak) | **`391.5 tok/s`** (`373.2` wall, **`409.9`** peak) | **`432.0 tok/s`** (`409.0` wall, **`437.9`** steady) |
| **Real Coding (`medium`, sampled `T=0.6`, `T=1`, `4K`, 0-KL)** | **`411.3 tok/s`** (`408.4` wall; `418.4` idle / **`437.1`** peak) | **`314.1 tok/s`** (`312.2` wall, **`327.3`** peak) | **`342.7 tok/s`** (`340.4` wall, **`354.8`** peak) |
| **Real Coding (`medium`, sampled `T=0.6`, Looped `T=2`)** | **`114.5 tok/s`** (`113.7` wall) | *`T=1` only* | **`107.1 tok/s`** (`105.9` wall) |
| **Thinking Math (`think_math_512`, greedy)** | **`532.1 tok/s`** (`502.0` wall, **`551.4`** peak) | **`401.1 tok/s`** (`383.4` wall, **`414.1`** peak) | **`423.4 tok/s`** (`402.4` wall) |
| **Sampled Prose / Python Code (`T=0.6`, 0-KL)** | **`294.3`** (`282.0` w) / **`500.1 tok/s`** (`471.8` w) | **`238.0`** (`229.8` w) / **`381.2 tok/s`** (`364.1` w) | **`240.0`** (`231.2` w) / **`403.3 tok/s`** (`383.6` w) |
| **Wide-64 Copy-Edit (`code_copyedit_wide64`, greedy)** | **`657.5 tok/s`** (`484.1` wall; `820.0` M2B) | **`558.5 tok/s`** (`346.0` wall) | **`591.5 tok/s`** (`434.2` wall; `755.1` M2B) |
| **8-Concurrent Greedy (`B=8`, 16-slot CUDA Graph)** | **`815.4 tok/s`** dec (`695.0` wall, `101.9/user`) | **`584.7 tok/s`** dec (`514.7` wall, `73.1/user`) | **`656.7 tok/s`** dec (`569.7` wall, `82.1/user`) |
| **8-Concurrent Sampled (`B=8`, `T=0.6`, 16-slot Graph)** | **`798.7 tok/s`** dec (`673.5` wall, `99.8/user`) | **`577.1 tok/s`** dec (`506.9` wall, `72.1/user`) | **`674.0 tok/s`** dec (`578.6` wall, `84.2/user`) |
| **16-Concurrent Greedy (`B=16`, 16-slot CUDA Graph)** | **`958.0 tok/s`** dec (`800.0` wall, `59.9/user`) | **`652.3 tok/s`** dec (`570.1` wall, `40.8/user`) | **`831.5 tok/s`** dec (`702.0` wall, `52.0/user`) |
| **16-Concurrent Sampled (`B=16`, `T=0.6`, 16-slot Graph)** | **`945.4 tok/s`** dec (`778.8` wall, `59.1/user`) | **`645.6 tok/s`** dec (`561.2` wall, `40.4/user`) | **`842.8 tok/s`** dec (`701.7` wall, `52.7/user`) |
| **Mixed-Temp Ragged (`B=4`, `T=0/0.3/0.6/1.0`, graphed)** | **`329.4 agg tok/s`** | **`332.4 agg tok/s`** | **`311.3 agg tok/s`** |
| **Long Context (`64K–256K` Sparse Top-512 Parity)** | **`3/3` @ `128K`** (`98.8K`-tok needle, `1.85K` pf), `64K–256K` sparse top-512 | `64K` deterministic sparse top-512 (`1.12 GiB` free) | **`3/3` @ `64K` & `3/3` @ `256K`** (`5,734`-tok `0`-diff repeat) |
| **Quality / Vision / Thermals** | `M4 8/8 PASS`, `5/5` probe, `0 MiB` Vision, `45–62°C` | `verify_gpu_hardening PASS`, `5/5` probe, `0 MiB` Vision, `55–74°C` | `seed=42` exact, `46–67°C` |

### Complete 14-Prompt Shootout + Real Coding (`tests/bench_shootout.py`, 5-Run Averages)

Reporting **every prompt** in the suite without omission (all Silex columns are 5-run means measured Dec 10, 2026 via `--repeats 5 --seeds 42,101,202,303,404`; sampled prompts use `temp=0.6, top_p=0.95, min_p=0.05`, exact `0-KL` certified Leviathan/Chen rejection sampling):

| Prompt (`400–512` tok; `real_coding` = `4,096` tok) | `Strata SM86 1× 3090` | `Silex 1× 3090` (`64K`) | `1-GPU Delta` | `Silex 2× 3090 UD-IQ4_XS` (`128K`) | `Silex 2× 3090 True Q8_0` (`64K`) |
|---|---:|---:|---:|---:|---:|
| `prose_greedy_400` | `211.0` | `201.6` (`196.2` w) | `-4.5%` | **`250.4 tok/s`** (`242.0` w) | `217.3` (`210.4` w) |
| `prose_stoch_400` *(`T=0.6`, 0-KL)* | `203.5` *(`0.7`)* | **`238.0`** (`229.8` w) | **`+17.0%`** | **`294.3 tok/s`** (`282.0` w) | `240.0` (`231.2` w) |
| `fresh_code_py_512` | `287.6` | **`322.8`** (`311.3` w) | **`+12.2%`** | **`442.2 tok/s`** (`421.2` w) | `392.1` (`374.4` w) |
| `fresh_code_cpp_512` | `252.5` | **`258.2`** (`251.1` w) | **`+2.3%`** | **`342.8 tok/s`** (`330.4` w) | `298.2` (`288.2` w) |
| `fresh_code_stoch_512` *(`T=0.6`, 0-KL)* | `296.4` *(`0.7`)* | **`381.2`** (`364.1` w) | **`+28.6%`** | **`500.1 tok/s`** (`471.8` w) | `403.3` (`383.6` w) |
| `think_math_512` | `361.7` | **`401.1`** (`383.4` w) | **`+10.9%`** | **`532.1 tok/s`** (`502.0` w) | `423.4` (`402.4` w) |
| `think_math_hard_512` | `310.4` | **`376.1`** (`354.3` w) | **`+21.2%`** | **`480.9 tok/s`** (`451.9` w) | `400.6` (`378.7` w) |
| `code_copyedit_wide64` | `473.5` | **`558.5`** (`346.0` w) | **`+18.0%`** | **`657.5 tok/s`** (`484.1` w) | `591.5` (`434.2` w) |
| `strata_code_py_512` | `316.6` | **`373.0`** (`354.5` w) | **`+17.8%`** | **`478.7 tok/s`** (`452.4` w) | `390.2` (`371.2` w) |
| `strata_code_cpp_512` | `321.6` | **`391.5`** (`373.2` w) | **`+21.7%`** | **`521.5 tok/s`** (`491.1` w) | `432.0` (`409.0` w) |
| `strata_math_think_512` | `364.1` | **`371.1`** (`345.2` w) | **`+1.9%`** | **`488.1 tok/s`** (`452.8` w) | `401.4` (`375.2` w) |
| **`real_coding_med_samp_t1`** *(medium, `T=0.6`, `4K`, 0-KL)* | — | **`314.1`** (`312.2` w) | — | **`411.3 tok/s`** (`408.4` w; `418.4` idle) | **`342.7`** (`340.4` w) |
| `looped_t2_think_256` *(greedy, Looped `T=2`)* | — | *N/A* | — | **`118.5 tok/s`** (`113.9` w) | `110.8` (`106.6` w) |
| **`real_coding_med_samp_t2`** *(medium, `T=0.6`, Looped `T=2`)* | — | *N/A* | — | **`114.5 tok/s`** (`113.7` w) | `107.1` (`105.9` w) |

*Benchmark methodology note:* All three Silex profiles were benchmarked on Dec 10, 2026 on the exact same commit using `100%` default flags (`0-KL` exact certified Leviathan/Chen rejection sampling with full-vocab fallback, 100%-graphed `T=2..8` greedy & stochastic verify, calibrated continuous `OPTK`, native `MatQ6_K_SOA` `lm_head`, `512`-thread 32-half-warp `IQ4_XS` `MoE_GU`, shared-memory `Q8_1` DP4A `ShExp`, fused 10L QSA + 8-tok FA-2, `65K`-slice DFlash2, and `140` dynamic EP=2 shared experts on `2× 3090 UD-IQ4_XS`). Note that `1× 3090` Silex now beats `1× 3090` Strata on **10 of 11** head-to-head prompts (trailing only `prose_greedy_400` by `-4.5%`).

### Concurrent Aggregate Scaling (`B = 1, 8, 16`, 256 tokens/request, 5-Run Averages)

Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) (`--repeats 5`) against `/v1/chat/completions` with distinct coding/systems prompts (`100%` verified distinct & coherent across all measured runs). `B = 1` runs the DFlash2 + Wide-64 Suffix speculative path; `B = 2..16` runs lazy-captured per-`B` CUDA-Graphed ragged continuous batching (both greedy `T=0.0` and sampled `T=0.6, top_p=0.95, min_p=0.05` with exact per-slot `inv_temp` and deterministic top-512 sparse Lightning Indexer parity past `2,048` tokens):

| Silex Profile (Context / Slots) | `B = 1` Greedy (`spec`) | `B = 8` Greedy Dec / Wall (`per-user`) | `B = 8` Sampled `T=0.6` Dec / Wall (`per-user`) | `B = 16` Greedy Dec / Wall (`per-user`) | `B = 16` Sampled `T=0.6` Dec / Wall (`per-user`) | Free VRAM |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `UD-IQ4_XS`** (`128K` / `16` slots) | **`509.8`** (`459.1` w) | **`815.4`** / `695.0` (`101.9`) | **`798.7`** / `673.5` (`99.8`) | **`958.0`** / `800.0` (`59.9`) | **`945.4`** / `778.8` (`59.1`) | `4.64 / 4.65 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`64K` / `16` slots) | **`360.4`** (`329.2` w) | **`656.7`** / `569.7` (`82.1`) | **`674.0`** / `578.6` (`84.2`) | **`831.5`** / `702.0` (`52.0`) | **`842.8`** / `701.7` (`52.7`) | `1.45 / 3.56 GiB` |
| **`1× RTX 3090` `UD-IQ4_XS`** (`GPU 1`, `64K` / `16` slots) | **`405.7`** (`372.0` w) | **`584.7`** / `514.7` (`73.1`) | **`577.1`** / `506.9` (`72.1`) | **`652.3`** / `570.1` (`40.8`) | **`645.6`** / `561.2` (`40.4`) | `1.12 GiB` (`GPU 0` idle) |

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
   - **Native `MatQ6_K_SOA` `lm_head`** (and opt-in `SILEX_Q6K_HC=1` for `hc_up`, with L2-resident `Q8_0` DP4A `hc_up` default after `-0.25 ms/step` A/B win), **`4×`-parallel `dim3(4, T)` Hyper-Connections combine+norm**, and **`splitk8` HC Down**.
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
