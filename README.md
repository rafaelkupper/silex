<p align="center">
  <img src="assets/silex-banner.png" alt="Silex — SM86 CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Zero-dependency C++20 / CUDA SM86 core inference engine for Qwen4-35B-A3B on RTX 3090</strong><br/>
  No cuBLAS · No PyTorch · No NCCL · No NVLink · OpenAI HTTP/SSE Server (Python + HF <code>tokenizers</code>)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Real_Coding_(0--KL)-433--436_tok%2Fs-ff7a1a?style=for-the-badge" alt="433-436 tok/s real coding (5-seed mean)" />
  <img src="https://img.shields.io/badge/2×_3090_Peak_Code-560_tok%2Fs-ff7a1a?style=for-the-badge" alt="560 tok/s C++ LRU code (5-run mean)" />
  <img src="https://img.shields.io/badge/1×_3090_Peak_Code-410_tok%2Fs-ff7a1a?style=for-the-badge" alt="410 tok/s single 3090 (5-run mean)" />
  <img src="https://img.shields.io/badge/TC_Prefill-5.7K_tok%2Fs-ff7a1a?style=for-the-badge" alt="5.7K tok/s SM86 Tensor Core prefill" />
  <img src="https://img.shields.io/badge/16--Slot_Batch-958_tok%2Fs-ff7a1a?style=for-the-badge" alt="958 tok/s 16-slot decode" />
  <img src="https://img.shields.io/badge/License-MIT-18181c?style=for-the-badge" alt="MIT License" />
</p>

### Headline Performance *(5-run averages, PCIe 3.0 PHB — no NVLink / no CUDA P2P; raw JSON in [`benchmarks/`](benchmarks/))*

| Profile | Real Coding *(4K, `medium`, `T=0.6`, 0-KL)* | Max Single-Stream *(C++ LRU code / copy-edit)* | Prefill *(SM86 TC)* | Max Batch *(16-slot greedy / `T=0.6`)* |
|---|---:|---:|---:|---:|
| **`2× RTX 3090 · UD-IQ4_XS`** *(out-of-box / `EP_G1_WT=112`)* | **`433–454 tok/s`** *(500 pk)* | **`537–560 tok/s`** *(586 pk · **760** edit)* | **`4,504 tok/s`** | **`958` / `945 tok/s`** |
| **`2× RTX 3090 · True Q8_0`** *(`64K` ctx)* | **`343 tok/s`** *(355 peak)* | **`432 tok/s`** *(438 steady · 592 edit)* | **`~3.5K tok/s`** | **`832` / `843 tok/s`** |
| **`1× RTX 3090 · UD-IQ4_XS`** *(stock `350 W`, GPU 0 idle)* | **`386 tok/s`** *(403 pk)* | **`410–492 tok/s`** *(532 pk · **618** edit)* | **`5,281–5,665 tok/s`** | **`652` / `646 tok/s`** |

**Engine overview**
- **Full `qwen4exp` hybrid architecture:** 30 GDN + 10 Sparse Top-512 QSA (unified `<int TP>` kernels across 1-GPU & 2-GPU; deterministic Lightning Indexer verified `0 / 522,240` mismatches across decode/prefill/ragged kernels given identical keys, and `105/105` exact `512/512` GPU-vs-CPU top-512 radix matches on real 40-layer runs; 20-prompt long-context KL sweep & strict tripwire PASS/FAIL matrix documented below) + 4-stream Hyper-Connections + Layer-1 PLE + 256-expert MoE + Looped `T=2` adapter + native runtime control-vector (`--cvec`) projection & `0 MiB` VRAM CPU Vision.
- **Exact speculative decoding (0-KL vs. Silex's own target distribution):** `100%`-graphed `T=2..8` greedy & stochastic verify, exact Leviathan/Chen rejection sampling with missing-mass shortlist certification + full-vocab fallback (host 250K–400K Monte Carlo & GPU FP64-reference verified), MSE-optimal `Q4_1` Tensor-Core DFlash2 (`0.90 ms/step` with `65,536`-row draft slice and automatic full-`248K` fallback) + strict stop-at-first-peak online-EMA `OPTK` + Wide-64 Suffix drafting. *(Engine-to-`llama.cpp` numerical fidelity is measured separately below.)*
- **Custom SM86 Tensor-Core & SOA kernels:** Full SM86 INT8/FP16/TF32 Tensor-Core prefill (`T=2048` chunking with aliased stage scratch pool, **chunkwise WY TF32 Tensor-Core GDN** keeping state `S` 100% register-resident, **parallel 64-token MoE TC tiles** eliminating hot-expert stragglers, L2-swizzled double-block `Q8_0`/`Q4_1` TC GEMM, FP16 TC `Q6_K` `HC_Up`, single-pass fused `SPLIT_K=1` QSA INT8+FP16 TC -> **`5.1–5.7K tok/s`** on stock `350 W` `1× 3090` and **`4.5K tok/s`** on `2× 3090`), selective GPU MSE-optimal `Q4_1` MMA-packed dense projections (`SILEX_DENSE_Q41=21` on `UD-IQ4_XS`, keeping `ssm_out` & `attn_out` in `Q8_0` and `True Q8_0` untouched), bounds-checked native `Q6_K` `lm_head`, `512`-thread `IQ4_XS` MoE, dynamic EP=2 shared-expert replication (`208–212/256` shared experts at `SILEX_EP_RESERVE_GB=13.5`), lock-free `6.5 µs` PCIe PHB doorbell AllReduce, and `128K–256K` paged `int8` KV cache.

### Live Demo — `2× RTX 3090` (`UD-IQ4_XS`, `128K`, `medium` Reasoning, `T=0.6`, 0-KL — Unedited)

<video src="assets/silex-demo.mp4" controls muted autoplay loop playsinline width="100%"></video>

*[Direct link: `assets/silex-demo.mp4`](assets/silex-demo.mp4) — Real-time unedited recording of `Real Coding` (`reasoning_effort=medium`, `T=0.6`, `top_p=0.95`, `min_p=0.05`, exact `0-KL` speculative decoding): generating a thread-safe O(1) Python LRU cache with per-entry monotonic TTL, singleflight stampede protection (`get_or_load`), and a 17-test `unittest` suite — **`14,403` tokens in `37.05 s`**, sustained **`390.4 tok/s`** (peak **`752 tok/s`**), `161 ms` TTFT, `50°C` GPU. Generated `lru_cache.py` has zero bugs (`17/17` tests pass against unmodified `lru_cache.py` after fixing 3 small typos in `test_lru_cache.py`).*

---

## Decode Speed vs Hardware Cost

![Silex on Qwen4-35B-A3B Decode Speed vs Hardware Cost](assets/cost-vs-speed-silex-overlay.png)
*Base chart by [@vinrambone](https://x.com/vinrambone) (note from chart footnote: `RTX 5090 · NInfer` reports `790 tok/s` on code generation with a drafter and `500–510 tok/s` on heavy thinking). Silex points plot the 5-run mean 512-token C++ LRU-cache coding prompt (`strata_code_cpp_512`: `522` on `2× 3090 UD-IQ4_XS` @ `128K`, `432` on `2× 3090 True Q8_0`, `392` on `1× 3090 UD-IQ4_XS`); across the full 14-prompt suite below, `2× 3090 UD-IQ4_XS` spans `250 tok/s` (greedy prose) and `343 tok/s` (`fresh_code_cpp_512`) up to `658 tok/s` (copy-edit).*

---

## Verified Performance (Dual & Single RTX 3090, PCIe 3.0 PHB, No NVLink)

All throughput shootout and aggregate rows below are **5-run averages** (5 distinct seeds `42, 101, 202, 303, 404` for sampled rows; raw JSON archived in [`benchmarks/`](benchmarks/)) on a single unified server per profile (`2× 3090 UD-IQ4_XS` at **`128K` ctx / `16` slots**; `1× 3090 UD-IQ4_XS` and `2× 3090 True Q8_0` at **`64K` ctx / `16` slots**). Raw `T=1` decode is a 10-prompt mean measured on HEAD by `verify_m1_parity.py`, and Mixed-Temp Ragged is a single-run live verification (`verify_gpu_hardening.py`):

| Workload / Gate | `2× RTX 3090` `UD-IQ4_XS` (`128K/16`) | `1× RTX 3090` `UD-IQ4_XS` (`GPU 1`, `64K/16`) | `2× RTX 3090` `True Q8_0` (`64K/16`) |
|---|---|---|---|
| **Raw `T=1` CUDA Graph Decode** *(10-prompt mean)* | **`189.4 tok/s`** | **`201.4 tok/s`** *(`205.7` steady)* | **`167.2 tok/s`** |
| **C++ LRU Code (`strata_code_cpp_512`, 5-run greedy)** | **`522.4 tok/s`** (`491.7` wall, **`553.0`** pk) | **`391.5 tok/s`** (`373.2` wall, **`409.9`** pk) | **`432.0 tok/s`** (`409.0` wall, **`437.9`** st) |
| **Real Coding (`medium`, `T=0.6`, `T=1`, `4K`, 5-seed)** | **`422.6 tok/s`** (`419.6` wall, **`445.9`** pk) | **`314.1 tok/s`** (`312.2` wall, **`327.3`** pk) | **`342.7 tok/s`** (`340.4` wall, **`354.8`** pk) |
| **Real Coding (`medium`, `T=0.6`, Looped `T=2`, 5-seed)** | **`114.5 tok/s`** (`113.7` wall) | *`T=1` only* | **`107.1 tok/s`** (`105.9` wall) |
| **Thinking Math (`think_math_512`, 5-run greedy)** | **`532.1 tok/s`** (`502.0` wall, **`551.4`** pk) | **`401.1 tok/s`** (`383.4` wall, **`414.1`** pk) | **`423.4 tok/s`** (`402.4` wall) |
| **Sampled Prose / Python Code (`T=0.6`, 5-seed)** | **`294.3`** (`282.0` w) / **`500.1 tok/s`** (`471.8` w) | **`238.0`** (`229.8` w) / **`381.2 tok/s`** (`364.1` w) | **`240.0`** (`231.2` w) / **`403.3 tok/s`** (`383.6` w) |
| **Wide-64 Copy-Edit (`code_copyedit_wide64`, 5-run)** | **`657.5 tok/s`** (`484.1` wall; `820.0` M2B) | **`558.5 tok/s`** (`346.0` wall) | **`591.5 tok/s`** (`434.2` wall; `755.1` M2B) |
| **8-Concurrent Greedy (`B=8`, 5-run, 16-slot Graph)** | **`815.4 tok/s`** dec (`695.0` wall, `101.9/user`) | **`584.7 tok/s`** dec (`514.7` wall, `73.1/user`) | **`656.7 tok/s`** dec (`569.7` wall, `82.1/user`) |
| **8-Concurrent Sampled (`B=8`, `T=0.6`, 5-run)** | **`798.7 tok/s`** dec (`673.5` wall, `99.8/user`) | **`577.1 tok/s`** dec (`506.9` wall, `72.1/user`) | **`674.0 tok/s`** dec (`578.6` wall, `84.2/user`) |
| **16-Concurrent Greedy (`B=16`, 5-run, 16-slot Graph)** | **`958.0 tok/s`** dec (`800.0` wall, `59.9/user`) | **`652.3 tok/s`** dec (`570.1` wall, `40.8/user`) | **`831.5 tok/s`** dec (`702.0` wall, `52.0/user`) |
| **16-Concurrent Sampled (`B=16`, `T=0.6`, 5-run)** | **`945.4 tok/s`** dec (`778.8` wall, `59.1/user`) | **`645.6 tok/s`** dec (`561.2` wall, `40.4/user`) | **`842.8 tok/s`** dec (`701.7` wall, `52.7/user`) |
| **Mixed-Temp Ragged (`B=4`, `T=0/0.3/0.6/1.0`, 1-run)** | **`299.3–329.4 agg tok/s`** | **`332.4 agg tok/s`** | **`311.3 agg tok/s`** |
| **Long Context (`64K–256K` Sparse Top-512 Parity)** | **`3/3` @ `128K`** (`98.8K`-tok needle, `1.85K` pf), `64K–256K` sparse top-512 | `64K` deterministic sparse top-512 (`1.12 GiB` free) | **`3/3` @ `64K` & `3/3` @ `256K`** (`5,734`-tok `0`-diff repeat) |
| **Quality / Vision / Thermals** | `verify_gpu_hardening PASS`, `test_gpu_sampler_verify PASS`, `0 MiB` Vision, `45–62°C` | `verify_gpu_hardening PASS`, `5/5` probe, `0 MiB` Vision, `55–74°C` | `seed=42` exact, `46–67°C` |

### Complete 14-Prompt Shootout + Real Coding (`tests/bench_shootout.py`, 5-Run Averages)

Reporting **every prompt** in the suite without omission (archived Dec 10 5-run means in [`benchmarks/dec10/`](benchmarks/dec10/) and [`benchmarks/head_spotcheck_2gpu_iq4xs.json`](benchmarks/head_spotcheck_2gpu_iq4xs.json) used `--repeats 5 --seeds 42,101,202,303,404`; `bench_shootout.py` and `bench_aggregate.py` now default to **unseeded** requests so future sweeps exercise the production online-EMA `SpecDraftPolicy` directly, with `--seeds` / `--seed` available as opt-in for fixed-seed reproducibility, and record daemon build commit + effective config from `/health`). Head-to-head `1-GPU Delta` is reported **only** on identical-setting greedy prompts (the two sampled prompts are marked `—` in the delta column because the earlier `Strata SM86` baseline ran at `T=0.7` whereas Silex ran at `T=0.6`):

| Prompt (`400–512` tok; `real_coding` = `4,096` tok) | `Strata SM86 1× 3090` | `Silex 1× 3090` (`64K`) | `1-GPU Greedy Delta` | `Silex 2× 3090 UD-IQ4_XS` (`128K`) | `Silex 2× 3090 True Q8_0` (`64K`) |
|---|---:|---:|---:|---:|---:|
| `prose_greedy_400` | `211.0` | `201.6` (`196.2` w) | `-4.5%` | **`250.4 tok/s`** (`242.0` w) | `217.3` (`210.4` w) |
| `prose_stoch_400` *(`T=0.6` vs Strata `0.7`)* | `203.5` *(`T=0.7`)* | **`238.0`** (`229.8` w) | *— (diff T)* | **`294.3 tok/s`** (`282.0` w) | `240.0` (`231.2` w) |
| `fresh_code_py_512` | `287.6` | **`322.8`** (`311.3` w) | **`+12.2%`** | **`442.2 tok/s`** (`421.2` w) | `392.1` (`374.4` w) |
| `fresh_code_cpp_512` | `252.5` | **`258.2`** (`251.1` w) | **`+2.3%`** | **`342.8 tok/s`** (`330.4` w) | `298.2` (`288.2` w) |
| `fresh_code_stoch_512` *(`T=0.6` vs Strata `0.7`)* | `296.4` *(`T=0.7`)* | **`381.2`** (`364.1` w) | *— (diff T)* | **`500.1 tok/s`** (`471.8` w) | `403.3` (`383.6` w) |
| `think_math_512` | `361.7` | **`401.1`** (`383.4` w) | **`+10.9%`** | **`532.1 tok/s`** (`502.0` w) | `423.4` (`402.4` w) |
| `think_math_hard_512` | `310.4` | **`376.1`** (`354.3` w) | **`+21.2%`** | **`480.9 tok/s`** (`451.9` w) | `400.6` (`378.7` w) |
| `code_copyedit_wide64` | `473.5` | **`558.5`** (`346.0` w) | **`+18.0%`** | **`657.5 tok/s`** (`484.1` w) | `591.5` (`434.2` w) |
| `strata_code_py_512` | `316.6` | **`373.0`** (`354.5` w) | **`+17.8%`** | **`478.7 tok/s`** (`452.4` w) | `390.2` (`371.2` w) |
| `strata_code_cpp_512` | `321.6` | **`391.5`** (`373.2` w) | **`+21.7%`** | **`522.4 tok/s`** (`491.7` w) | `432.0` (`409.0` w) |
| `strata_math_think_512` | `364.1` | **`371.1`** (`345.2` w) | **`+1.9%`** | **`488.1 tok/s`** (`452.8` w) | `401.4` (`375.2` w) |
| **`real_coding_med_samp_t1`** *(medium, `T=0.6`, `4K`)* | — | **`314.1`** (`312.2` w) | — | **`422.6 tok/s`** (`419.6` w; `411.3` full-sweep) | **`342.7`** (`340.4` w) |
| `looped_t2_think_256` *(greedy, Looped `T=2`)* | — | *N/A* | — | **`118.5 tok/s`** (`113.9` w) | `110.8` (`106.6` w) |
| **`real_coding_med_samp_t2`** *(medium, `T=0.6`, Looped `T=2`)* | — | *N/A* | — | **`114.5 tok/s`** (`113.7` w) | `107.1` (`105.9` w) |

*Benchmark environment & custom profile disclosure:* Measured on a dual-RTX 3090 workstation over PCIe 3.0 PHB (no NVLink / no CUDA P2P) where GPU 0 has `41` bad `64 MiB` slabs quarantined at startup (`19.25 GiB` clean) and power limits of `300 W` (GPU 0) / `260 W` (GPU 1). The benchmarks above used a machine/workload profile (`SILEX_EP_G1_WT=108` for the `300 W`/`260 W` split and `SILEX_DF2_VOCAB=65536` for English/code drafting); the engine's compiled-in defaults are hardware-neutral (`SILEX_EP_G1_WT=100` symmetric 50/50 split, `SILEX_DF2_VOCAB=0` full `248,320` multilingual vocab, and online-EMA self-calibrating `OPTK` latencies — see [`configs/custom-profile.example.env`](configs/custom-profile.example.env)). On apples-to-apples greedy head-to-head prompts, `1× 3090` Silex beats `1× 3090` Strata on **8 of 9** prompts (trailing only `prose_greedy_400` by `-4.5%`).

### Apples-to-Apples vs. `qwengine` (`RTX 3090 sm_86`, Stock `350 W` / Uncapped, `T=2048` Prefill, 1 Warmup + 3 Reps)

Measured against `/v1/chat/completions` (`--max-seq 65536`, `temperature=0.0`, `max_tokens=256`, fresh prefill every rep, pure unmodified GGUF `UD-IQ4_XS` — no NVFP4/FP8 conversion; uncapped stock `350 W` GPU 1 / `370 W` GPU 0, peak `73.7°C` / `59.2°C`) using [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine)'s exact benchmark prompts (`coding-turn1`, `coding-turn2`, `pp1024/4096/16384 + tg256`) alongside `qwengine`'s published `1× RTX 3090` (`NVFP4+FP8`, `--prefill-chunk 2048`) numbers:

| Benchmark | `qwengine` `1× 3090` *(NVFP4+FP8)* | `Silex` `1× 3090` @ `350 W` *(GGUF `UD-IQ4_XS`)* | `Silex` `2× 3090` *(GGUF `UD-IQ4_XS`)* |
|---|---:|---:|---:|
| **Raw No-Spec Decode (`T=1`)** | `177–184 tok/s` | **`201.4 tok/s`** *(+10–14%)* | **`189.4 tok/s`** |
| **`coding-turn1` (greedy, 256t, DFlash2)** | `506 tok/s` *(330 MTP)* | `389.2` *(med)* / `430.9` *(off, 483 pk)* | `423.5` *(med)* / **`530.1`** *(off, **603** pk)* |
| **`coding-turn2` (greedy, 256t, DFlash2)** | `320 tok/s` *(313 MTP)* | **`334.6`** *(med)* / **`492.2`** *(off, **532** pk)* | **`371.5`** *(med)* / **`515.4`** *(off)* |
| **`pp1024 + tg256` (prefill / spec decode)** | `4.9K pp/s` *(184 no-spec)* | **`5,096 pp/s`** *(`5,252` raw)* / **`345.1 tg/s`** | `4,341 pp/s` / **`426.9 spec tg/s`** |
| **`pp4096 + tg256` (prefill / spec decode)** | `5.0K pp/s` *(178 no-spec)* | **`5,281 pp/s`** *(`5,465` raw · `5,665` `pp2048`)* / `272.1 tg/s` | `4,518 pp/s` / **`321.0 spec tg/s`** |
| **`pp16384 + tg256` (prefill / spec decode)** | `4.9K pp/s` *(174 no-spec)* | **`5,170 pp/s`** *(`5,307` raw)* / **`299.3 tg/s`** | `4,524 pp/s` / **`417.2 spec tg/s`** |
| **Real Coding (`T=1.0`, `medium`, 5-seed)** | *—* | **`385.7 tok/s`** *(**402.7** max)* | **`446.4–453.7 tok/s`** *(**500.0** max)* |

### Concurrent Aggregate Scaling (`B = 1, 8, 16`, 256 tokens/request, 5-Run Averages)

Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) (`--repeats 5`) against `/v1/chat/completions` with distinct coding/systems prompts (`100%` verified distinct & coherent across all measured runs). `B = 1` runs the DFlash2 + Wide-64 Suffix speculative path; `B = 2..16` runs lazy-captured per-`B` CUDA-Graphed ragged continuous batching (both greedy `T=0.0` and sampled `T=0.6, top_p=0.95, min_p=0.05` with exact per-slot `inv_temp` and deterministic top-512 sparse Lightning Indexer parity past `2,048` tokens):

| Silex Profile (Context / Slots) | `B = 1` Greedy (`spec`) | `B = 8` Greedy Dec / Wall (`per-user`) | `B = 8` Sampled `T=0.6` Dec / Wall (`per-user`) | `B = 16` Greedy Dec / Wall (`per-user`) | `B = 16` Sampled `T=0.6` Dec / Wall (`per-user`) | Free VRAM |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `UD-IQ4_XS`** (`128K` / `16` slots) | **`509.8`** (`459.1` w) | **`815.4`** / `695.0` (`101.9`) | **`798.7`** / `673.5` (`99.8`) | **`958.0`** / `800.0` (`59.9`) | **`945.4`** / `778.8` (`59.1`) | `4.64 / 4.65 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`64K` / `16` slots) | **`360.4`** (`329.2` w) | **`656.7`** / `569.7` (`82.1`) | **`674.0`** / `578.6` (`84.2`) | **`831.5`** / `702.0` (`52.0`) | **`842.8`** / `701.7` (`52.7`) | `1.45 / 3.56 GiB` |
| **`1× RTX 3090` `UD-IQ4_XS`** (`GPU 1`, `64K` / `16` slots) | **`405.7`** (`372.0` w) | **`584.7`** / `514.7` (`73.1`) | **`577.1`** / `506.9` (`72.1`) | **`652.3`** / `570.1` (`40.8`) | **`645.6`** / `561.2` (`40.4`) | `1.12 GiB` (`GPU 0` idle) |

*Note on KV pool sizing, reservation & scheduling:* `--max-seq` sets the shared paged KV pool capacity across all concurrent slots (e.g., `131,072` tokens / `1,024` pages on `2× 3090 UD-IQ4_XS` shared across up to `16` slots; `65,536` tokens / `512` pages on `64K` profiles). `server/server.py` defaults `max_tokens` to `4096`, reserving `ceil((prompt_len + max_tokens + verify_headroom) / 128)` pages of `128` tokens each (`verify_headroom = 64` on 2-GPU and `16` on 1-GPU → `33` pages for short prompts → `15` concurrent slots on a `64K` pool and `16` on `128K`, or `10` concurrent on `64K` with `2K`-token prompts; callers can pass smaller `max_tokens` for full `16`-way concurrency on `64K` or larger `max_tokens` for long reasoning). Prompts exceeding `max_seq` or containing invalid token IDs/non-numeric parameters fail fast with **HTTP `400`**; concurrent arrivals check both physically free KV pages and active requests' remaining `max_tokens` KV reservations (`daemon_common.hpp`), with bounded head-of-line (HoL) bypass (capped at `kMaxHolBypasses = 4` even within a burst) so small requests behind a large queued request can still batch without starving the large request. Note that prefill currently runs inline on the daemon loop before resuming decode steps, and any unrecoverable KV exhaustion fails cleanly with **HTTP `503`** rather than writing past page bounds.

---

## Output Fidelity (Short-Context `llama.cpp` Checkpoints & 20-Prompt Long-Context KL Sweep)

### 1. Short-Context 48 Checkpoints + 10 Greedy Rollouts vs `llama.cpp` (`~90–220` tok)

Measured across **48 teacher-forced Top-20 logprob checkpoints** (Python code, math, systems prose, JSON; `~90–220` tokens per checkpoint, below the `2,048`-token sparse QSA threshold and below the 2-GPU `256`-token chunk boundary) and **10 greedy rollouts** on the exact same GGUF weights, covering both `step_token` (`T=1`) and `prefill` ingestion — all 12 raw JSON reports committed in [`benchmarks/fidelity_{head,prefill}_*.json`](benchmarks/) (`a575557`, default `Q8_0` router) and [`benchmarks/fidelity_f32r_{head,prefill}_*.json`](benchmarks/) (`45353df`, opt-in `F32` router):

| Engine / Ingest Mode (default `Q8_0` router) | 48-Ckpt Top-1 | Mean KL | Median KL | 10 Greedy Rollouts (Exact / Char Sim) |
|---|---:|---:|---:|---|
| `Silex 2-GPU UD-IQ4_XS` (`step_token`) vs `llama.cpp UD-IQ4_XS` | `42/48` (`87.50%`) | `0.0807` | `0.0411` | `7/10` (`0.8945`) |
| `Silex 2-GPU UD-IQ4_XS` (`prefill`) vs `llama.cpp UD-IQ4_XS` | `41/48` (`85.42%`) | `0.0954` | `0.0258` | `5/10` (`0.8848`) |
| `Silex 1-GPU UD-IQ4_XS` (`step_token`, GPU 1) vs `llama.cpp UD-IQ4_XS` | `41/48` (`85.42%`) | `0.1137` | `0.0431` | `5/10` (`0.8421`) |
| `Silex 1-GPU UD-IQ4_XS` (`prefill`, GPU 1) vs `llama.cpp UD-IQ4_XS` | `43/48` (`89.58%`) | `0.0745` | `0.0243` | `7/10` (`0.8766`) |
| `Strata UD-IQ4_XS (df2q8)` vs `llama.cpp UD-IQ4_XS` | — | — | — | `5/10` (`0.8345`) |
| `Silex 2-GPU UD-IQ4_XS` (`step_token` / `prefill`) vs `llama.cpp Q8_0` | `45/48` / `47/48` | `0.1145` / `0.1034` | `0.0425` / `0.0411` | `4/10` (`0.7684` / `0.8000`) |
| `Silex 1-GPU UD-IQ4_XS` (`step_token` / `prefill`) vs `llama.cpp Q8_0` | `43/48` / `44/48` | `0.1241` / `0.1003` | `0.0423` / `0.0481` | `4/10` (`0.7469` / `0.7647`) |
| `llama.cpp UD-IQ4_XS` vs `llama.cpp Q8_0` *(quant floor)* | `40/48` (`83.3%`) | `0.1003` | `0.0416` | `4/10` (`0.8258`) |
| `Silex 2-GPU True Q8_0` (`step_token`) vs `llama.cpp Q8_0` | `44/48` (`91.67%`) | `0.0710` | `0.0194` | `6/10` (`0.8347`) |
| `Silex 2-GPU True Q8_0` (`prefill`) vs `llama.cpp Q8_0` | `46/48` (`95.83%`) | `0.0688` | `0.0195` | `6/10` (`0.8430`) |

*Short-context takeaway:* `step_token` and `prefill` are **tied within MoE routing noise** against `llama.cpp` (on 1-GPU alone, the two ingest paths swing by `0.039` mean KL — `0.1137` vs `0.0745` — while 2-GPU `UD-IQ4_XS` moves the opposite direction, `0.0807` vs `0.0954`, and `Q8_0` moves `0.0710` vs `0.0688`). Across all 12 committed cells (`Q8_0` vs `F32` router), short-context fidelity is likewise tied (`Q8_0`: mean KL `0.0840`, `42.8/48` Top-1, `6.0/10` greedy vs `F32`: mean KL `0.0825`, `42.5/48` Top-1, `5.3/10` greedy). *(Note: `llama.cpp` is not installed on the test host to generate new 2.5K-token reference checkpoints; long-context cross-ingest drift is measured directly below.)*

### 2. Long-Context Verification (`2.5K–32K` tok, Sparse QSA Active, `7f110ce`, `git_dirty=0`)

1. **20-Prompt Cross-Ingest Anchor KL Sweep (`2,512–2,717` tok, `make verify-kl-sweep`):**
   Measured at **`7f110ce`** (`git_dirty=0`) across **20 frozen 2.5K–2.7K-token prompts** ([`tests/fixtures/SHA256SUMS`](tests/fixtures/SHA256SUMS); full per-prompt log in [`benchmarks/longctx_kl_sweep.txt`](benchmarks/longctx_kl_sweep.txt)), gated against an explicit cross-ingest budget (`Top-1 >= 85%`, `mean KL(pf||t1) <= 0.30`, `mean JS <= 0.06` — **7/7 configs PASS**):

| Config (`7f110ce`, `N=20` frozen 2.5K–2.7K prompts) | Top-1 Match | Near-Ties | Confident Flips | Mean / Med `KL(pf\|\|t1)` | Max `KL(pf\|\|t1)` | Mean `JS` | Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`2-GPU Q8_0` (`Q8_0` router, `FP16` AR — default)** | `19/20` (`95.0%`) | `0` | `1` (`5.0%`) | `0.1812` / `0.1380` | `0.6331` | `0.0386` | **PASS** |
| `2-GPU Q8_0` (`F32` router, `FP16` AR) | `18/20` (`90.0%`) | `1` | `1` (`5.0%`) | `0.1409` / `0.1009` | `0.8932` | `0.0304` | **PASS** |
| `2-GPU Q8_0` (`Q8_0` router, **`F32` AR counterfactual**) | `18/20` (`90.0%`) | `2` | `0` (`0.0%`) | `0.1262` / `0.1154` | `0.2744` | `0.0290` | **PASS** |
| **`2-GPU UD-IQ4_XS` (`Q8_0` router, `FP16` AR — default)** | `20/20` (`100.0%`) | `0` | `0` (`0.0%`) | `0.1338` / `0.0794` | `0.6244` | `0.0301` | **PASS** |
| `2-GPU UD-IQ4_XS` (`F32` router, `FP16` AR) | `19/20` (`95.0%`) | `0` | `1` (`5.0%`) | `0.1519` / `0.0924` | `0.6781` | `0.0363` | **PASS** |
| **`1-GPU UD-IQ4_XS` (`Q8_0` router — default)** | `19/20` (`95.0%`) | `0` | `1` (`5.0%`) | `0.1534` / `0.1107` | `0.7665` | `0.0365` | **PASS** |
| `1-GPU UD-IQ4_XS` (`F32` router) | `20/20` (`100.0%`) | `0` | `0` (`0.0%`) | `0.1785` / `0.1313` | `0.6298` | `0.0398` | **PASS** |

2. **External Long-Context Reference Triangle vs Independent `Strata` Engine (`2.5K` & `8K`, [`benchmarks/longctx_ref_triangle.json`](benchmarks/longctx_ref_triangle.json)):**
   Exact full-vocab float32 anchor logits (`STRATA_DUMP_FIRST_LOGITS` on bit-identical token IDs across 5 × `2.5K–2.6K` + `8,192`-tok frozen prompts; Top-20 KL):
   - **`Silex 2-GPU Q8_0 (prefill)` vs `Strata Q8_0`:** **`6/6 (100%)`** Top-1 (incl. `8K`), **`mean KL = 0.3478` (`med 0.2598`)** — tighter than `Silex T=1` vs `Strata Q8_0` (`6/6`, `0.4040`) and nearly `4×` tighter than the `Strata UD-IQ4_XS` vs `Strata Q8_0` quantization floor (`3/6`, `1.3121` KL).
   - **`Silex 2-GPU UD-IQ4_XS (prefill)` vs `Strata Q8_0`:** **`5/6`** Top-1 (`0.8720` KL, tighter than `Strata UD-IQ4_XS` vs `Strata Q8_0`); vs `Strata UD-IQ4_XS`: `4/6` `PF` (`0.6337` KL), `5/6` `T=1` (`0.4723` KL).
   - **`Silex 1-GPU UD-IQ4_XS` vs `Strata UD-IQ4_XS`:** `4/6` `PF` (`0.7338` KL), `3/6` `T=1` (`0.8693` KL).

3. **Graphed Speculative Verify (`T=6`) vs `T=1` Step from Identical `2.6K` & `8K` Prefixes ([`benchmarks/verify_vs_step_longctx.txt`](benchmarks/verify_vs_step_longctx.txt)):**
   Across `24` verified positions (`4` prompts × `6` verify slots, including `8,192` tok):
   - **`2-GPU Q8_0`:** **`24/24 (100.0%)`** Top-1, `mean KL(v||t1) = 0.0348`, `mean JS = 0.0082`.
   - **`2-GPU UD-IQ4_XS`:** **`24/24 (100.0%)`** Top-1, **`mean KL(v||t1) = 0.0045`**, `mean JS = 0.0011`.
   - **`1-GPU UD-IQ4_XS`:** **`23/24 (95.8%)`** Top-1, **`mean KL(v||t1) = 0.0026`**, `mean JS = 0.0006` (`35–60×` tighter than cross-ingest `prefill vs T=1`).

4. **Context-Length Scaling Scan (`2.6K → 8K → 16K → 32K`, [`benchmarks/length_scan.txt`](benchmarks/length_scan.txt)):**
   `L39` cosine between chunked prefill and `T=1` step remains bounded across `12×` context growth (`2-GPU Q8_0`: `4/4` Top-1 matches, `L39_cos = 0.945 → 0.945 → 0.950 → 0.876`; `2-GPU UD-IQ4_XS`: `0.933 → 0.957 → 0.926 → 0.899`; `1-GPU UD-IQ4_XS`: `0.945 → 0.934 → 0.914 → 0.918`).

*Router & AllReduce default decision (`SILEX_F32_ROUTER=0`, `SILEX_F32_ALLREDUCE=0` kept as fast defaults):*
- Across all **60 long-context sparse-active trials** (`3` engines × `20` prompts), `Q8_0` and `F32` routing are statistically tied (`58/60` = `96.7%` vs `57/60` = `95.0%` Top-1 match; `2/60` = `3.3%` confident flips each; mean `KL(pf||t1)` `0.1561` vs `0.1571`; mean `JS` `0.0351` vs `0.0355`). The earlier 3-prompt advantage for `F32` was small-sample variance.
- Speed ablation logged in [`benchmarks/router_speed_ablation.txt`](benchmarks/router_speed_ablation.txt) (`45353df`, 2-GPU `UD-IQ4_XS` DFlash2+Suffix on 2.5K prompts): default (`Q8_0` router + `FP16` AR) achieves `1,936–1,998 tok/s` prefill and `283.2 / 349.4 / 467.7 tok/s` decode; `SILEX_F32_ROUTER=1` costs **-2.3%** prefill and **-2.9% to -11.0%** decode (`275.1 / 311.0 / 424.9 tok/s`, plus **-1.5% to -2.2%** raw `T=1`); `SILEX_F32_ALLREDUCE=1` cuts `2-GPU Q8_0` long-context mean KL by **30%** (`0.1812 → 0.1262`) and max KL by **57%** (`0.6331 → 0.2744`) with `0/20` confident flips, but costs **-27.8%** prefill (`1,402–1,428 tok/s`) and **-11.2% to -12.1%** decode (`251.5 / 307.1 / 413.3 tok/s`). Both flags remain opt-in and are stamped in `/health` `config` and `silex_env`.

*Known numerical trade-offs:*
- **Native `Q6_K` `lm_head` & `Q8_1` DP4A Shared-Expert Down (`k_shexp_down_q8_dp4a`):** `MatQ6_K_SOA` rounds each `Q6_K` sub-block scale `d * sc` to FP16, and `k_shexp_down_q8_dp4a` quantizes shared-expert hidden activations to `int8` per 32-element block. On `UD-IQ4_XS`, this raises 48-ckpt Mean KL vs `llama.cpp UD-IQ4_XS` from `0.0653` to `0.0807` while improving greedy rollout exact matches to `7/10` (`0.8945` char sim); on `True Q8_0`, Mean KL vs `llama.cpp Q8_0` improved to `0.0710` (`6/10` exact).
- **Fused `atomicAdd` `Q4_K` MoE Down (`UD-IQ4_XS` only):** Trades strict bit-repeatability across runs for `-0.156 ms/step`. Because FP32 `atomicAdd` order is non-deterministic, greedy `UD-IQ4_XS` rollouts typically diverge within 512 tokens across repeats (producing different verify-step counts on most prompts). `True Q8_0` uses deterministic reduction and deterministic static `OPTK` timings when an explicit `seed` is passed, giving bit-identical repeatability (`seed=42` exact).
- **Stochastic Speculative Sampling (`temperature > 0`):** Performs exact `0-KL` (relative to Silex's own target logits) Leviathan/Chen rejection sampling (plus opt-in Sun et al. Block Verification via `SILEX_BLOCK_VERIFY=1`) over merged top-256 sharded logits with exact global `sum_exp` (GPU kernel verified against FP64 CPU to `1.29e-7` relative error in `tests/test_gpu_sampler_verify.cu`), exact missing-mass shortlist certification + automatic full-vocab D2H fallback, and strict stop-at-first-peak online-EMA `OPTK` with stale-arm exploration (`T=2..8`, verified `TV = 0.00423` over 250K Monte Carlo trials with biased-rule negative control; uses fixed timings when an explicit `seed` is passed for bit-reproducibility on `True Q8_0`).

---

## Key Engineering Highlights

1. **Lock-Free 64-Bit PCIe PHB Doorbell AllReduce (`6.5 µs` @ `T=1`, `+4.36 µs` net overlapped cost vs. NCCL's `~50–80 µs`):**
   Mapped pinned host buffers with `uint64_t` monotonic sequence counters, writer-side `__threadfence_system()`, `st_release_sys_u64` / `ld_acquire_sys_u64`, bounded peer-fault timeouts (`clock64()` → `__trap()`), `512`-thread packed FP16 transfers (`uint4`), and MoE AllReduce overlapped on `copy_s` behind Shared Expert compute — eliminating the no-NVLink dual-GPU bottleneck across all 80 syncs/step.
2. **SM86-Native Packed SOA Kernels (`85–93%` GDDR6X Bandwidth):**
   - **6-instruction bit-exact PTX `prmt.b32` `512`-thread 32-half-warp `IQ4_XS` MoE Gate/Up** (verified `65,536 / 65,536` bit-exact) + **fused atomic `HW16 uint4` `Q4_K` MoE Down** + **dynamic EP=2 auto-replicated shared experts** (`140` shared experts with 256-thread parallel weighted prefix-sum balancing, symmetric `50/50` default).
   - **Bounds-checked native `MatQ6_K_SOA` `lm_head`** (host packer unit-tested in `tests/test_host_unit.cpp`; opt-in `SILEX_Q6K_HC=1` for `hc_up`, with L2-resident `Q8_0` DP4A `hc_up` default after `-0.25 ms/step` A/B win), **`4×`-parallel `dim3(4, T)` Hyper-Connections combine+norm**, and **`splitk8` HC Down**.
   - **`1×`-W-read `128×128` Shared Expert GU + `256`-CTA shared-memory `Q8_1` DP4A Down (`k_shexp_down_q8_dp4a`)** + **`Q8_0` `__dp4a` MoE router with parallel `moe_out` zeroing** + **fused 10L QSA QKV+Idx GEMM/prep, register-cached Top-512, and 8-token FA-2 shared-KV FlashDecoding**.
   - **Pure-PTX SM86 `mma.m16n8k32` INT8 Tensor-Core Prefill & Sparse Parity Audit (`make verify-sparse`):** Commits completed indexer blocks before sparse scoring (`0 / 522,240` kernel-level top-512 mismatches vs. 1-tok decode and staggered-position ragged `B=2` given identical keys in [gpu_kernel_verify.txt](benchmarks/gpu_kernel_verify.txt); Looped `T=2` pass 1 scores in-chunk blocks from pass-1 keys while preserving `k_tail` for pass 2). Reproducible end-to-end 40-layer cross-mode measurements (`make verify-sparse`, capturing `2>&1` + exit codes into [real_sparse_parity.txt](benchmarks/real_sparse_parity.txt) and [layer_bisect.txt](benchmarks/layer_bisect.txt) across three committed tokenized prompt fixtures in `tests/fixtures/` of `2560`/`2563`/`2601` tokens) show:
     - **Exact invariants (`7/7` configs PASS, `105/105` checks at `7f110ce`, `git_dirty=0`):** GPU top-512 radix selection matches exact CPU reference `512/512` on every check, sink/local blocks are fixed `1e30f`, `Q8_0` ragged repeats are bit-identical (`512/512`, `max_d=0.0000`, `8/8` rollout), and chunk-boundary keys are not degraded relative to interior blocks (`boundary_cos_min >= 0.884`). Cross-ingest MoE routing drift is logged as `[DIAG]` in `make verify-sparse` and gated statistically across all 20 frozen prompts in `make verify-kl-sweep` (`7/7` PASS above).
     - **Bitwise + `pos=2600` + Counterfactual Layer Bisect (`benchmarks/layer_bisect.txt`, `T=1` vs `T=8`, `T=64`, `ragged B=2`, and `pos=2600` chunked prefill on `real_python_2601`):**
       1. *Bitwise floor (`first_bit_diff_layer=0` across all configs, including 1-GPU with zero AllReduce):* IEEE `uint32_t` comparison shows sub-`1e-6` FP32 reduction-order differences between `T=1` and batched kernels already exist at `L00`. On 1-GPU `UD-IQ4_XS` (`pos=0`), differences stay `<= 1e-6` through `L08` for `T=1 vs T=64` (`first_gt_1e6_layer=9`) and `L06` for `ragged B=2`, whereas `T=1 vs T=8` crosses `1e-6` at `L01` (`pos=0`) / `L02` (`pos=7`); at `pos=2600` (sparse active), differences exceed `1e-6` at `L01` and first flip a 1-of-8 MoE expert at `L11`.
       2. *2-GPU `SILEX_F32_ALLREDUCE=1` counterfactual:* Under default `FP16` PHB AllReduce (`f32_ar=0`), `L00` starts at `attn max_d=0.00014`, `router max_d=0.00800`, `moe max_d=0.00341` (`pos=0: T=1 vs T=64`). Flipping `SILEX_F32_ALLREDUCE=1` collapses `L00` by **1,566×–14,328×** (`attn 8.94e-08`, `router 9.54e-07`, `moe 2.38e-07`, `first_gt_1e6_layer=3`), eliminates all 40-layer expert flips on `pos=0` `T=8`/`T=64` when paired with `f32_router=1`, and halves `pos=2600` anchor `KL(pf||t1)` (`0.5134 → 0.2438`), confirming FP16 vs FP32 AllReduce is the dominant early 2-GPU divergence source while leaving the sub-`1e-6` FP32 accumulation-order floor.
3. **Full Per-GPU CUDA Graphs + Unified Online-EMA `SpecDraftPolicy` + DFlash2 Q8 + Wide-64 Suffix Drafting:**
   Whole-model CUDA Graphs for `T=1`, `T=2..8` & `16` greedy & stochastic verify (with 2-stage parallel logits stats/top-K and one shared `SpecDraftPolicy` in `src/spec_policy.hpp` across both engines), `T=256` TC prefill, `commit[1..8]`, and `B=1..16` greedy & stochastic ragged decode (with per-slot `inv_temp`), paired with a CUDA-Graphed Split-K FA-2 DFlash2 drafter (full `248,320` vocab by default; `1.09 ms/step` with `SILEX_DF2_VOCAB=65536`) and Wide-64 SuffixDrafter.
4. **Hardened Serving & Continuous Batching Layer:**
   - `256K` Paged `int8` QSA KV Cache + 4-token compressed `int8` Lightning Indexer + **deterministic 32-bit radix + CTA prefix-sum top-512 selector** (zero `atomicAdd` tie-break races; shared `<int TP>` indexer kernels verified `0 / 522,240` mismatches given identical keys across decode, prefill, and staggered-position ragged `B=2`, and `512/512` vs. exact CPU selection on every real-engine run; end-to-end 40-layer cross-mode drift and router/chunk ablations documented in [real_sparse_parity.txt](benchmarks/real_sparse_parity.txt)).
   - Shared continuous-batching scheduler (`src/daemon_common.hpp`) with `max_tokens`-aware KV page reservation & backpressure, HTTP `400` on invalid/oversized prompts or malformed numeric parameters vs HTTP `503` on KV pool exhaustion, streaming AND non-streaming disconnect `CANCEL <rid>` slot reclamation, `stop` sequences, `top_k`, `tool_choice` (`none`/`auto`/`required`/named), `response_format` validation, `data:`-only default `image_url` guard (opt in to local paths via `SILEX_ALLOW_LOCAL_IMAGE_PATHS=1`), daemon-exit wakeup & `/health` `503`, streaming `<tool_call>` delta emission, multi-turn `tool_calls`/`role=tool` prompt history, multi-image `SVE1` concatenation, overflow/bounds-checked GGUF/Q6_K/DFlash2/safetensors loaders, and cryptographic default seeds.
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

### Run `2× RTX 3090` (`UD-IQ4_XS` — `522 tok/s` C++ LRU code, `423 tok/s` sampled coding @ `128K`, `958 tok/s` 16-slot decode)

```bash
export MODELS_DIR=/path/to/models/Qwen4-35B-A3B

python3 server/server.py \
  --daemon ./build/silex-daemon \
  --trunk "$MODELS_DIR/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" \
  --ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf" \
  --tokenizer "$MODELS_DIR/tokenizer.json" \
  --dflash2 "$MODELS_DIR/dflash2-qwen4-35b-a3b-q8.pack" \
  --loop-adapter "$MODELS_DIR/Qwen4-35B-A3B-Loop.safetensors" \
  --max-seq 131072 --max-slots 16 \
  --model-id silex-iq4xs-2gpu \
  --host 127.0.0.1 --port 8089
```

*(For `True Q8_0`, pass `--trunk "$MODELS_DIR/qwen4-35b-a3b-Q8_0-trunk40.gguf" --max-seq 65536`.)*

### Run `1× RTX 3090` (`UD-IQ4_XS` — `392 tok/s` C++ LRU code, `314 tok/s` sampled coding, `652 tok/s` 16-slot decode)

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

See [configs/llama-swap.example.yaml](configs/llama-swap.example.yaml) for a ready-to-adapt `llama-swap` configuration covering all three profiles, and [configs/custom-profile.example.env](configs/custom-profile.example.env) for optional machine/workload tuning overrides.

---

## Configuration & Environment Variables

All compiled-in defaults are hardware- and language-neutral. Optional tuning and safety overrides:

| Variable | Default | Scope / Purpose |
|---|---|---|
| `SILEX_EP_G1_WT` | `100` | Relative GPU 1 cost weight across verify & ragged (`100` = symmetric 50/50 split; e.g. `112` for `300 W` GPU 0 / `260 W` GPU 1) |
| `SILEX_EP_RESERVE_GB` | `13.5` | Per-GPU VRAM reserve (GiB) when auto-sizing EP=2 replicated shared experts (`13.5` → `212/256` shared experts; `16.0` for `256K` KV) |
| `SILEX_EP_SHARED` | *auto* | Override count of EP=2 replicated shared experts on 2-GPU `UD-IQ4_XS` (default auto-fills free VRAM, `212` at `13.5 GiB` reserve) |
| `SILEX_DENSE_Q41` | `21` / `0` | Bitmask of dense target projections quantized to GPU MSE-optimal `Q4_1` MMA TC (`21 = 0x15`: `gdn_in + qsa_qkv_idx + shexp_gu` on `UD-IQ4_XS`; `0` on `True Q8_0`) |
| `SILEX_DF2_Q41` | `1` | DFlash2 `Q4_1` MMA TC mode (`1` = all 5 layers `Q4_1` TC with `fc_` in `Q8_0`, `2` = MLP-only `Q4_1` TC, `0` = pure `Q8_0`) |
| `SILEX_DF2_LM_Q41` | `1` | `1` = compact `Q4_1` TC draft LM-head slice on GPU 0 / 1-GPU; `0` = native `Q6_K`/`Q8_0` |
| `SILEX_DF2_VOCAB` | `65536` | DFlash2 drafter vocab slice (`65536` default with automatic exact fallback to full `248,320` whenever `anchor >= slice`; `0` = always full `248,320`) |
| `SILEX_OPTK` | `-1` | Continuous stop-at-first-peak `OPTK` (`-1` = auto ON for sampled / `th3/th5` for greedy, `1` = on, `0` = off) |
| `SILEX_GAMMA` / `SILEX_MINK` | `1.35` / `1` | `OPTK` survival decay exponent and minimum draft length |
| `SILEX_DR_MS` / `SILEX_VR_MS` | *auto EMA* | Optional fixed draft latency (ms) and 7 comma-separated `T=2..8` verify latencies (ms); auto-calibrated by default |
| `SILEX_TH3` / `SILEX_TH5` | *auto* | Manual cumulative-confidence thresholds for 3/5/7-token adaptive drafting when `OPTK` is off |
| `SILEX_SUF_MIN` | `8` | Minimum Wide-64 Suffix match length when DFlash2 is loaded |
| `SILEX_DF2_QSCALE` | `0.35` | DFlash2 stochastic proposal temperature scale |
| `SILEX_BLOCK_VERIFY` | `0` | `1` enables Sun et al. exact Block Verification (`0` = Leviathan/Chen tokenwise) |
| `SILEX_Q6K_HC` / `SILEX_NO_Q6K` | `0` / `0` | `SILEX_Q6K_HC=1` keeps `hc_*_up` in native `Q6_K`; `SILEX_NO_Q6K=1` disables native `Q6_K` `lm_head` |
| `SILEX_MOE_HW16` | `1` | Toggle fused `HW16 uint4` `Q4_K` MoE Down kernel |
| `SILEX_F32_ROUTER` | `0` | `0` = uniform `Q8_0` MoE router across all `T`; `1` = uniform `F32` MoE router across all `T` |
| `SILEX_F32_ALLREDUCE` | `0` | `0` = fast `FP16` batched PHB AllReduce (`T >= 2`); `1` = opt-in `FP32` batched PHB AllReduce diagnostic (`T <= 128`) |
| `SILEX_ALLOW_UNVERIFIED_VRAM` | `0` | `1` bypasses fail-fast abort if VRAM bit errors persist after bad-slab quarantine |
| `SILEX_ALLOW_LOCAL_IMAGE_PATHS` | `0` | `1` allows local filesystem paths in `image_url` (default allows `data:` base64 URIs only) |
| `SILEX_TOKENIZER` / `SILEX_VISION_EXE` | *unset* | Optional env fallbacks for `--tokenizer` and `--vision-exe` in `server/server.py` |

---

## Repository Layout

| Path | Role |
|---|---|
| `src/comm_pcie.cuh` | Lock-free 64-bit PCIe PHB zero-copy doorbell `PhbAllReduce2` (`6.5 µs` @ `T=1`, bounded peer timeout) |
| `src/gguf.{hpp,cpp}` | Zero-dependency `mmap` GGUF v3 parser |
| `src/quant_host.hpp`, `src/model_common.hpp`, `src/model_arena.cuh` | Pure-host GGML block dequantizers, strict SOA unpackers, shape checks, shared verified GPU weight arena builder (`ArenaBuilder`, bad-VRAM quarantine, multi-threaded Q6_K/HC packers & PLE prefault) |
| `src/kernels_q8.cuh`, `src/kernels_layers.cuh` | SOA `MatQ8_0` SM86 `__dp4a` GEMV, HC, PLE, GDN, QSA, MoE, LM-head |
| `src/kernels_batch.cuh`, `src/kernels_tc.cuh`, `src/kernels_q4_1_tc.cuh` | Shared `<int TP>` (`TP=1`/`TP=2`) weight-reuse `T=1..64` verify kernels, pure-PTX SM86 `T=2048` INT8/FP16/TF32 Tensor-Core prefill (chunkwise WY TF32 GDN, parallel 64-tok MoE TC tiles, L2-swizzled `Q8_0`/`Q4_1` TC, FP16 TC `Q6_K` `hc_up`), and GPU MSE-optimal `MatQ4_1_MMA` Tensor-Core GEMM |
| `src/quant_soa.cuh` | 6-inst PTX `prmt.b32` `512`-thread `IQ4_XS`, `HW16 uint4` `Q4_K`, & native `MatQ6_K_SOA` (`lm_head`/`hc_up`) kernels |
| `src/kv_cache.cuh` | Shared `<int TP>` paged `int8` QSA KV cache + 4-token compressed `int8` Lightning Indexer + deterministic Top-512 radix selector |
| `src/kernels_ragged.cuh` | Shared `<int TP>` per-slot ragged continuous batching kernels (`B = 1..16`, with sparse top-512 Lightning Indexer) |
| `src/dflash2.{hpp,cu}`, `src/suffix_drafter.hpp`, `src/sampler.hpp`, `src/spec_policy.hpp`, `src/spec_driver.hpp` | CUDA-Graphed DFlash2, Wide-64 SuffixDrafter, certified `0-KL` & Block Verification sampler, unified stop-at-first-peak online-EMA `SpecDraftPolicy`, shared speculative step & KV page-pool driver (`run_speculative_step`) |
| `src/loop_adapter.{hpp,cu}` | Native Looped `T=2` (`strata_dual_coda_loop_v1`) loader & LoRA/mixer kernels |
| `src/daemon_common.hpp` | Unified continuous-batching scheduler (`SUBMIT`, `CANCEL`, `QUIT`, KV-pool OOM guards) |
| `src/model.{hpp,cu}`, `src/engine.{hpp,cu}`, `src/server_daemon.cu` | `2× RTX 3090` (`UD-IQ4_XS` & `Q8_0`) engine & daemon (`silex-daemon`) |
| `src/engine_1gpu.{hpp,cu}`, `src/server_daemon_1gpu.cu` | `1× RTX 3090` `EP=1/TP=1` engine & daemon (`silex-1gpu-daemon`) |
| `server/server.py`, `server/tokenizer_loader.py` | OpenAI HTTP/SSE server (streaming tools, multi-turn tools, multi-image SVE1, `CANCEL`, `/health` 503) |
| `configs/` | Portable `llama-swap.example.yaml` and optional machine/workload profile (`custom-profile.example.env`) |
| `benchmarks/` | Committed raw JSON & stamped verification logs (`a575557`/`45353df`, `dirty=0`): all 12 short-context 48-ckpt fidelity JSONs (`fidelity_{head,prefill}_*.json` & `fidelity_f32r_{head,prefill}_*.json`), 20-prompt long-context cross-ingest KL sweep (`longctx_kl_sweep.txt`), router/AllReduce speed ablation (`router_speed_ablation.txt`), HEAD spotcheck, full 5-run Dec 10 sweeps (`dec10/`), stamped GPU kernel verify (`gpu_kernel_verify.txt`), 7-config × 3-frozen-prompt `make verify-sparse` output (`real_sparse_parity.txt`), 6-config bitwise + `pos=2600` + counterfactual bisect (`layer_bisect.txt`), and live 1-GPU daemon hardening & sampled verify (`gpu_1gpu_verify.txt`) |
| `tests/` | Host unit tests (`test_host_unit.cpp`, `test_scheduler_unit.cpp`, `test_server_unit.py` — 26 tests via `make test-cpu`; GitHub Actions Host CI workflow in `.github/workflows/ci.yml`, passing on `instabox-medium`), GPU kernel verify (`test_gpu_sampler_verify.cu`), 20 committed tokenized 2.5K–2.7K prompt fixtures (`tests/fixtures/*.bin` + `SHA256SUMS`, regenerable via `gen_sparse_parity_prompts.py`), reproducible `make verify-sparse` (`run_sparse_parity.sh`) & `make verify-kl-sweep` (`run_kl_sweep.sh`, both default to `build/`, set `SILEX_UPDATE_BENCHMARKS=1` to refresh `benchmarks/`), live GPU hardening (`verify_gpu_hardening.py`), 48-ckpt `step_token` & `prefill` fidelity (`verify_m1_parity.py`), speculative (`run_m2b_suite.py`), `256K` needle (`run_m3_needle.py`), HTTP (`test_m4_suite.py`, `test_m5_http.py`), shootout (`bench_shootout.py`), and `B=1,8,16` aggregate (`bench_aggregate.py`) |

---

## License

MIT — see [LICENSE](LICENSE).
