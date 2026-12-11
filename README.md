<p align="center">
  <img src="assets/silex-banner.png" alt="Silex — SM86 CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Zero-dependency C++20 / CUDA SM86 core inference engine for Qwen4-35B-A3B on RTX 3090</strong><br/>
  No cuBLAS · No PyTorch · No NCCL · No NVLink · Native GGUF + Hugging Face NVFP4/FP8 · OpenAI HTTP/SSE Server
</p>

<p align="center">
  <img src="https://img.shields.io/badge/2×_3090_Real_Coding_(0--KL)-471--487_tok%2Fs-ff7a1a?style=for-the-badge" alt="471-487 tok/s real coding low/med/high (5-run mean)" />
  <img src="https://img.shields.io/badge/2×_3090_Peak_Code-567_tok%2Fs-ff7a1a?style=for-the-badge" alt="567 tok/s C++ LRU code (5-run mean)" />
  <img src="https://img.shields.io/badge/1×_3090_Real_Coding-402--422_tok%2Fs-ff7a1a?style=for-the-badge" alt="402-422 tok/s single 3090 real coding (5-run mean)" />
  <img src="https://img.shields.io/badge/TC_Prefill-5.4K_tok%2Fs-ff7a1a?style=for-the-badge" alt="5.4K tok/s SM86 Tensor Core prefill" />
  <img src="https://img.shields.io/badge/16--Slot_Batch-1109_tok%2Fs-ff7a1a?style=for-the-badge" alt="1109 tok/s 16-slot decode" />
  <img src="https://img.shields.io/badge/Formats-GGUF_%2B_NVFP4%2FFP8-18181c?style=for-the-badge" alt="Native GGUF and Hugging Face NVFP4+FP8 Safetensors" />
  <img src="https://img.shields.io/badge/License-MIT-18181c?style=for-the-badge" alt="MIT License" />
</p>

### Headline Performance *(5-run averages, stock `370 W / 350 W`, compiled-in defaults, PCIe 3.0 PHB — no NVLink / no CUDA P2P; raw JSON in [`benchmarks/dec11/`](benchmarks/dec11/))*

| Profile | Real Coding *(LRU, `low` / `med` / `high`, `T=0.6`, 0-KL)* | Max Single-Stream *(C++ LRU / copy-edit)* | Prefill *(HTTP `1K–16K`, SM86 TC)* | Max Batch *(16-slot greedy / sampled)* |
|---|---:|---:|---:|---:|
| **`2× RTX 3090 · NVFP4+FP8`** *(HF safetensors, `128K` ctx)* | **`436` / `480` / `487 tok/s`** *(511 pk)* | **`567 tok/s`** *(598 pk · **835** edit)* | **`4,265–4,603 tok/s`** | **`1,109` / `1,103 tok/s`** |
| **`2× RTX 3090 · UD-IQ4_XS`** *(GGUF, `128K` ctx)* | **`471` / `483` / `476 tok/s`** *(517 pk)* | **`547 tok/s`** *(576 pk · **821** edit)* | **`4,394–4,673 tok/s`** | **`1,097` / `1,086 tok/s`** |
| **`2× RTX 3090 · True Q8_0`** *(GGUF, `64K` ctx)* | **`330` / `388` / `397 tok/s`** *(408 pk)* | **`445 tok/s`** *(476 math · **738** edit)* | **`4,361–4,689 tok/s`** | **`883` / `847 tok/s`** |
| **`1× RTX 3090 · NVFP4+FP8`** *(HF safetensors, `64K` ctx)* | **`385` / `402` / `402 tok/s`** *(422 pk)* | **`468 tok/s`** *(482 pk · **712** edit)* | **`4,874–5,276 tok/s`** | **`803` / `793 tok/s`** |
| **`1× RTX 3090 · UD-IQ4_XS`** *(GGUF, `64K` ctx, GPU 0 idle)* | **`422` / `412` / `417 tok/s`** *(511 pk)* | **`468 tok/s`** *(474 math · **691** edit)* | **`5,026–5,406 tok/s`** | **`792` / `783 tok/s`** |

**Engine overview**
- **Dual native weight formats (zero conversion required):** Auto-detects both **GGUF** (`UD-IQ4_XS` and `True Q8_0`) and **Hugging Face ModelOpt sharded `NVFP4 + FP8` safetensors** directories on `--trunk` (supporting native `shard_0..127` FP8 PLE shards or an optional `--ple` `Q8_0` shard). On SM86, `2 × E2M1 = {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}` is bit-exact in `int8_t`, enabling 6-instruction PTX `prmt.b32` unpacking + 4-instruction bit-exact OCP FP8 `E4M3FN` scaling into `512`-thread `hw16` MoE Gate+Up, `HW16` MoE Down, split-`k16` INT8 Tensor-Core NVFP4 prefill, and `BF16 → MatQ6_K_SOA` `lm_head` (`+293–804 MiB` extra free VRAM over `UD-IQ4_XS`).
- **Full `qwen4exp` hybrid architecture:** 30 GDN + 10 Sparse Top-512 QSA (unified `<int TP>` kernels across 1-GPU & 2-GPU; deterministic Lightning Indexer verified `0 / 522,240` mismatches across decode/prefill/ragged kernels given identical keys, and `105/105` exact `512/512` GPU-vs-CPU top-512 radix matches on 40-layer runs) + 4-stream Hyper-Connections + Layer-1 PLE + 256-expert MoE + Looped `T=2` adapter + native runtime control-vector (`--cvec`) projection & `0 MiB` VRAM CPU Vision.
- **Exact speculative decoding (0-KL vs. Silex's own target distribution):** `100%`-graphed `T=2..8` greedy & stochastic verify, exact Leviathan/Chen rejection sampling with missing-mass shortlist certification + full-vocab fallback (verified via 250K–400K host Monte Carlo & GPU FP64 reference), MSE-optimal `Q4_1` Tensor-Core DFlash2 (`0.90 ms/step` with `65,536`-row draft slice and automatic full-`248K` fallback) + strict stop-at-first-peak online-EMA `OPTK` + Wide-64 Suffix drafting.
- **Custom SM86 Tensor-Core & SOA kernels:** Full SM86 INT8/FP16/TF32 Tensor-Core prefill (`T=2048` chunking with aliased stage scratch pool, **chunkwise WY TF32 Tensor-Core GDN** keeping state `S` 100% register-resident, **parallel 64-token MoE TC tiles**, L2-swizzled double-block `Q8_0`/`Q4_1` TC GEMM, FP16 TC `Q6_K` `HC_Up`, single-pass fused `SPLIT_K=1` QSA INT8+FP16 TC → **`5.0–5.4K tok/s`** HTTP / **`5.67K tok/s`** raw on `1× 3090` and **`4.5–4.7K tok/s`** on `2× 3090`), selective GPU MSE-optimal `Q4_1` MMA dense projections (`SILEX_DENSE_Q41=21` on 4-bit profiles, `0` on `True Q8_0`), bounds-checked native `MatQ6_K_SOA` `lm_head`, `512`-thread `hw16` `IQ4_XS` & `NVFP4` MoE, dynamic EP=2 shared-expert replication (`212/256` shared experts at `SILEX_EP_RESERVE_GB=13.5`), lock-free `6.5 µs` PCIe PHB doorbell AllReduce, and `128K–256K` paged `int8` KV cache.

### Live Demo — `2× RTX 3090` (`128K`, `medium` Reasoning, `T=0.6`, 0-KL — Unedited)

<video src="assets/silex-demo.mp4" controls muted autoplay loop playsinline width="100%"></video>

*[Direct link: `assets/silex-demo.mp4`](assets/silex-demo.mp4) — Real-time unedited recording of `Real Coding` (`reasoning_effort=medium`, `T=0.6`, `top_p=0.95`, `min_p=0.05`, exact `0-KL` speculative decoding): generating a thread-safe O(1) Python LRU cache with per-entry monotonic TTL, singleflight stampede protection (`get_or_load`), and a 17-test `unittest` suite — **`14,403` tokens in `37.05 s`**, sustained **`390.4 tok/s`** (peak **`752 tok/s`**), `161 ms` TTFT, `50°C` GPU.*

---

## Decode Speed vs Hardware Cost

![Silex on Qwen4-35B-A3B Decode Speed vs Hardware Cost](assets/cost-vs-speed-silex-overlay.png)
*Base chart by [@vinrambone](https://x.com/vinrambone). On the 512-token C++ LRU-cache coding prompt (`strata_code_cpp_512`), Silex now reaches **`567 tok/s`** on `2× 3090 NVFP4+FP8`, **`547 tok/s`** on `2× 3090 UD-IQ4_XS`, **`468 tok/s`** on `1× 3090`, and **`445 tok/s`** on `2× 3090 True Q8_0` (spanning **`260–835 tok/s`** across the full 16-prompt suite below).*

---

## Verified Performance (Dual & Single RTX 3090, Stock `370 W / 350 W`, PCIe 3.0 PHB, No NVLink)

All shootout and aggregate rows below are **5-run unseeded averages** with compiled-in hardware-neutral defaults (`SILEX_EP_G1_WT=100`, `SILEX_DF2_VOCAB=65536`, `SILEX_MOE_HW16=1`; raw JSON archived in [`benchmarks/dec11/`](benchmarks/dec11/)) on a single unified server per profile (`128K/16` on `2× 3090` 4-bit profiles; `64K/16` on `1× 3090` and `2× 3090 True Q8_0`). Raw `T=1` decode is a 10-prompt mean via `verify_m1_parity.py`, and HTTP prefill is a 3-rep mean (`1K–16K` fresh prompt tokens):

| Workload / Gate | `2× RTX 3090` `NVFP4+FP8` (`128K/16`) | `2× RTX 3090` `UD-IQ4_XS` (`128K/16`) | `1× RTX 3090` `NVFP4+FP8` (`64K/16`) | `1× RTX 3090` `UD-IQ4_XS` (`64K/16`) | `2× RTX 3090` `True Q8_0` (`64K/16`) |
|---|---|---|---|---|---|
| **Raw `T=1` CUDA Graph Decode** *(10-prompt mean)* | **`189.3 tok/s`** | **`189.9 tok/s`** | **`205.4 tok/s`** | **`204.8 tok/s`** | **`167.1 tok/s`** |
| **HTTP Prefill (`pp1K / 2K / 4K / 8K / 16K`)** | **`4,265 / 4,603 / 4,527 / 4,556 / 4,571`** | **`4,394 / 4,673 / 4,603 / 4,624 / 4,650`** | **`4,874 / 5,276 / 5,116 / 5,143 / 5,118`** | **`5,026 / 5,406 / 5,246 / 5,251 / 5,234`** | **`4,361 / 4,689 / 4,629 / 4,653 / 4,658`** |
| **Real Coding — `low` (`T=0.6`, LRU `4K`, 5-run)** | **`436.4`** (`433.2` w, **`511.0`** pk) | **`470.7`** (`466.9` w, **`517.4`** pk) | **`384.7`** (`381.6` w, **`422.3`** pk) | **`421.9`** (`419.1` w, **`510.9`** pk) | **`329.5`** (`327.8` w, **`343.9`** pk) |
| **Real Coding — `medium` (`T=0.6`, LRU `4K`, 5-run)** | **`479.8`** (`476.2` w, **`492.0`** pk) | **`483.0`** (`479.5` w, **`498.6`** pk) | **`402.2`** (`399.6` w, **`416.3`** pk) | **`412.1`** (`409.3` w, **`421.0`** pk) | **`387.9`** (`385.4` w, **`406.2`** pk) |
| **Real Coding — `high` (`T=0.6`, LRU `4K`, 5-run)** | **`486.9`** (`483.2` w, **`493.7`** pk) | **`475.7`** (`472.3` w, **`484.5`** pk) | **`401.7`** (`399.1` w, **`414.9`** pk) | **`416.9`** (`414.2` w, **`429.7`** pk) | **`397.2`** (`394.6` w, **`407.9`** pk) |
| **Real Coding — `medium` Looped `T=2` (`T=0.6`, 5-run)** | **`116.8 tok/s`** (`115.6` w) | **`116.9 tok/s`** (`115.8` w) | *`T=1` only* | *`T=1` only* | **`108.9 tok/s`** (`108.3` w) |
| **C++ LRU Code (`strata_code_cpp_512`, 5-run)** | **`566.9`** (`538.9` w, **`597.8`** pk) | **`547.3`** (`519.4` w, **`576.2`** pk) | **`468.1`** (`446.2` w, **`482.3`** pk) | **`467.8`** (`447.5` w, **`473.8`** pk) | **`445.4`** (`425.0` w, **`456.5`** pk) |
| **Thinking Math (`think_math_512`, 5-run)** | **`523.0`** (`500.8` w, **`557.9`** pk) | **`552.4`** (`527.2` w, **`573.3`** pk) | **`460.8`** (`440.0` w, **`477.2`** pk) | **`474.1`** (`453.0` w, **`486.6`** pk) | **`458.7`** (`438.1` w, **`467.4`** pk) |
| **Sampled Prose / Python (`T=0.6`, 5-run)** | **`312.3`** / **`520.7 tok/s`** | **`328.2`** / **`520.3 tok/s`** | **`263.1`** / **`421.3 tok/s`** | **`271.6`** / **`424.9 tok/s`** | **`253.6`** / **`405.9 tok/s`** |
| **Wide-64 Copy-Edit (`code_copyedit_wide64`, 5-run)** | **`835.3`** (`642.4` w, **`837.9`** pk) | **`820.6`** (`629.2` w, **`843.9`** pk) | **`712.0`** (`562.5` w, **`713.0`** pk) | **`691.0`** (`556.2` w, **`700.5`** pk) | **`738.0`** (`565.1` w, **`750.7`** pk) |
| **8-Concurrent Greedy (`B=8`, 5-run)** | **`903.1`** (`785.4` w, `112.9/u`) | **`885.8`** (`768.8` w, `110.7/u`) | **`678.9`** (`601.4` w, `84.9/u`) | **`673.3`** (`598.8` w, `84.2/u`) | **`708.5`** (`628.8` w, `88.6/u`) |
| **8-Concurrent Sampled (`B=8`, 5-run)** | **`891.0`** (`760.6` w, `111.4/u`) | **`886.2`** (`758.5` w, `110.8/u`) | **`665.4`** (`584.1` w, `83.2/u`) | **`663.2`** (`583.5` w, `82.9/u`) | **`676.8`** (`594.7` w, `84.6/u`) |
| **16-Concurrent Greedy (`B=16`, 5-run)** | **`1,109.0`** (`939.7` w, `69.3/u`) | **`1,096.9`** (`932.6` w, `68.6/u`) | **`802.7`** (`701.0` w, `50.2/u`) | **`791.8`** (`693.5` w, `49.5/u`) | **`882.5`** (`765.9` w, `55.2/u`) |
| **16-Concurrent Sampled (`B=16`, 5-run)** | **`1,102.9`** (`916.5` w, `68.9/u`) | **`1,086.3`** (`907.2` w, `67.9/u`) | **`793.2`** (`684.8` w, `49.6/u`) | **`782.9`** (`678.1` w, `48.9/u`) | **`847.5`** (`726.8` w, `53.0/u`) |
| **Free VRAM @ Target Context + DFlash2** | **`2.21 / 2.81 GiB`** (`212` sh) | `1.43 / 2.19 GiB` (`212` sh) | **`1.67 GiB`** (`GPU 0` idle) | `1.39 GiB` (`GPU 0` idle) | `0.81 / 3.08 GiB` |
| **Fidelity vs `llama.cpp Q8_0` (48-Ckpt)** | `42/48` (`87.5%`), KL `0.1058` (max `0.57`) | `43/48` (`89.6%`), KL `0.1175` (max `1.59`) | `42/48` (`87.5%`), KL `0.1205` (max `0.59`) | `44/48` (`91.7%`), KL `0.0948` (max `0.76`) | `45/48` (`93.8%`), KL `0.0620` (max `0.41`) |

### Complete 16-Prompt Shootout + Real Coding `low`/`medium`/`high` (`tests/bench_shootout.py`, 5-Run Averages)

Reporting **every prompt** in the suite without omission (5-run unseeded means archived in [`benchmarks/dec11/`](benchmarks/dec11/)):

| Prompt (`300–512` tok; `real_coding` = Python LRU `4,096` tok) | `Strata 1×` | `Silex 1× NVFP4` | `Silex 1× IQ4` | `Silex 2× NVFP4` (`128K`) | `Silex 2× IQ4` (`128K`) | `Silex 2× Q8` (`64K`) |
|---|---:|---:|---:|---:|---:|---:|
| `prose_greedy_400` | `211.0` | `222.8` | **`229.2`** | `260.1` | **`278.8`** | `233.8` |
| `prose_stoch_400` *(`T=0.6`)* | `203.5` | `263.1` | **`271.6`** | `312.3` | **`328.2`** | `253.6` |
| `fresh_code_py_512` | `287.6` | `393.2` | **`393.8`** | **`503.8`** | `488.3` | `404.6` |
| `fresh_code_cpp_512` | `252.5` | `303.2` | **`313.1`** | `350.6` | **`390.9`** | `300.9` |
| `fresh_code_stoch_512` *(`T=0.6`)* | `296.4` | `421.3` | **`424.9`** | **`520.7`** | `520.3` | `405.9` |
| `think_math_512` | `361.7` | `460.8` | **`474.1`** | `523.0` | **`552.4`** | `458.7` |
| `think_math_hard_512` | `310.4` | **`447.8`** | `434.3` | `500.1` | **`509.8`** | `422.8` |
| `code_copyedit_wide64` | `473.5` | **`712.0`** | `691.0` | **`835.3`** | `820.6` | `738.0` |
| `strata_code_py_512` | `316.6` | `409.2` | **`412.8`** | `474.9` | **`484.2`** | `408.6` |
| `strata_code_cpp_512` | `321.6` | **`468.1`** | `467.8` | **`566.9`** | `547.3` | `445.4` |
| `strata_math_think_512` | `364.1` | **`439.5`** | `432.3` | `515.7` | **`528.8`** | `475.5` |
| **`real_coding_low_samp_t1`** *(LRU `low`, `4K`)* | — | `384.7` | **`421.9`** | `436.4` | **`470.7`** | `329.5` |
| **`real_coding_med_samp_t1`** *(LRU `med`, `4K`)* | — | `402.2` | **`412.1`** | `479.8` | **`483.0`** | `387.9` |
| **`real_coding_high_samp_t1`** *(LRU `high`, `4K`)* | — | `401.7` | **`416.9`** | **`486.9`** | `475.7` | `397.2` |
| `looped_t2_think_256` *(greedy, Looped `T=2`)* | — | *N/A* | *N/A* | `120.1` | **`120.2`** | `111.1` |
| **`real_coding_med_samp_t2`** *(LRU `med`, `T=2`)* | — | *N/A* | *N/A* | `116.8` | **`116.9`** | `108.9` |

*Testbed & defaults:* Dual RTX 3090 workstation over PCIe 3.0 PHB (no NVLink / no CUDA P2P) where GPU 0 quarantines `41` bad `64 MiB` slabs at startup (`19.25 GiB` clean), stock power limits (`370 W` GPU 0 / `350 W` GPU 1) with `--cool-below 72` thermal pacing (peak `58–62°C` GPU 0, `77–80.6°C` GPU 1, zero thermal throttle). All runs use compiled-in hardware-neutral defaults (`SILEX_EP_G1_WT=100`, `SILEX_DF2_VOCAB=65536` with exact fallback to full `248,320`, online-EMA `OPTK` — see [`configs/custom-profile.example.env`](configs/custom-profile.example.env)). On greedy head-to-head prompts, both `1× 3090` Silex profiles beat `1× 3090` Strata on **9 of 9** prompts (`+5.6%` to `+50.4%`).

### Concurrent Aggregate Scaling (`B = 1, 8, 16`, 256 tokens/request, 5-Run Averages)

Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) (`--repeats 5`, unseeded) against `/v1/chat/completions` with distinct coding/systems prompts. `B = 1` runs DFlash2 + Wide-64 Suffix speculative decoding; `B = 2..16` runs lazy-captured per-`B` CUDA-Graphed ragged continuous batching (both greedy `T=0.0` and sampled with exact per-slot `inv_temp` and deterministic top-512 sparse Lightning Indexer parity past `2,048` tokens):

| Silex Profile (Context / Slots) | `B = 1` Greedy (`spec`) | `B = 8` Greedy Dec / Wall (`per-user`) | `B = 8` Sampled Dec / Wall (`per-user`) | `B = 16` Greedy Dec / Wall (`per-user`) | `B = 16` Sampled Dec / Wall (`per-user`) | Free VRAM |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `NVFP4+FP8`** (`128K` / `16` slots) | **`690.6`** (`619.3` w) | **`903.1`** / `785.4` (`112.9`) | **`891.0`** / `760.6` (`111.4`) | **`1,109.0`** / `939.7` (`69.3`) | **`1,102.9`** / `916.5` (`68.9`) | **`2.21 / 2.81 GiB`** |
| **`2× RTX 3090` `UD-IQ4_XS`** (`128K` / `16` slots) | **`487.7`** (`445.2` w) | **`885.8`** / `768.8` (`110.7`) | **`886.2`** / `758.5` (`110.8`) | **`1,096.9`** / `932.6` (`68.6`) | **`1,086.3`** / `907.2` (`67.9`) | `1.43 / 2.19 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`64K` / `16` slots) | **`528.8`** (`481.5` w) | **`708.5`** / `628.8` (`88.6`) | **`676.8`** / `594.7` (`84.6`) | **`882.5`** / `765.9` (`55.2`) | **`847.5`** / `726.8` (`53.0`) | `0.81 / 3.08 GiB` |
| **`1× RTX 3090` `NVFP4+FP8`** (`GPU 1`, `64K` / `16` slots) | **`535.8`** (`484.4` w) | **`678.9`** / `601.4` (`84.9`) | **`665.4`** / `584.1` (`83.2`) | **`802.7`** / `701.0` (`50.2`) | **`793.2`** / `684.8` (`49.6`) | **`1.67 GiB`** (`GPU 0` idle) |
| **`1× RTX 3090` `UD-IQ4_XS`** (`GPU 1`, `64K` / `16` slots) | **`475.6`** (`435.2` w) | **`673.3`** / `598.8` (`84.2`) | **`663.2`** / `583.5` (`82.9`) | **`791.8`** / `693.5` (`49.5`) | **`782.9`** / `678.1` (`48.9`) | `1.39 GiB` (`GPU 0` idle) |

*KV pool reservation & scheduling:* `--max-seq` sets the shared paged KV pool capacity across all concurrent slots (`128`-token pages). `server/server.py` defaults `max_tokens` to `4096` and checks both physically free KV pages and active requests' remaining reservations (`daemon_common.hpp`), with bounded head-of-line bypass (`kMaxHolBypasses = 4`). Invalid/oversized prompts fail fast with **HTTP `400`**; unrecoverable KV exhaustion fails cleanly with **HTTP `503`** rather than writing past page bounds.

---

## Output Fidelity & Long-Context Verification

### 1. Short-Context 48 Checkpoints + 10 Greedy Rollouts vs `llama.cpp Q8_0` (`verify_m1_parity.py`)

Measured across **48 teacher-forced Top-20 logprob checkpoints** (Python code, math, systems prose, JSON) and **10 greedy rollouts** against `llama.cpp Q8_0` (`sim-llamacpp-q8-nospec`, raw JSON in [`benchmarks/dec11/`](benchmarks/dec11/)):

| Silex Profile (`prefill` ingest, compiled-in defaults) | 48-Ckpt Top-1 | Mean KL | Median KL | Max KL | 10 Greedy Rollouts (Exact / Char Sim) |
|---|---:|---:|---:|---:|---|
| **`2× RTX 3090 True Q8_0`** | **`45/48` (`93.8%`)** | **`0.0620`** | **`0.0242`** | **`0.4067`** | `4/10` (`0.7654`) |
| **`1× RTX 3090 UD-IQ4_XS`** | **`44/48` (`91.7%`)** | **`0.0948`** | **`0.0270`** | `0.7571` | `5/10` (`0.7025`) |
| **`2× RTX 3090 UD-IQ4_XS`** | **`43/48` (`89.6%`)** | `0.1175` | `0.0382` | `1.5948` | `6/10` (`0.7254`) |
| **`2× RTX 3090 NVFP4+FP8`** *(HF ModelOpt)* | **`42/48` (`87.5%`)** | **`0.1058`** | `0.0544` | **`0.5728`** | `4/10` (`0.6688`) |
| **`1× RTX 3090 NVFP4+FP8`** *(HF ModelOpt)* | **`42/48` (`87.5%`)** | `0.1205` | `0.0522` | **`0.5945`** | `4/10` (`0.6838`) |
| *Reference quant floor: `llama.cpp UD-IQ4_XS` vs `llama.cpp Q8_0`* | *`40/48` (`83.3%`)* | *`0.1003`* | *`0.0416`* | — | *`4/10` (`0.8258`)* |

### 2. Long-Context & Sparse QSA Verification (`2.5K–256K` tok)

- **20-Prompt Cross-Ingest Anchor KL Sweep (`2.5K–2.7K` tok, `make verify-kl-sweep`):** **7/7 configs PASS** (`Top-1 >= 90%`, `mean KL(pf||t1) <= 0.18`, `mean JS <= 0.04` across `2-GPU Q8_0`, `2-GPU UD-IQ4_XS`, and `1-GPU UD-IQ4_XS`; `Q8_0` router and `F32` router statistically tied at `96.7%` vs `95.0%` Top-1 over 60 trials; log in [`benchmarks/longctx_kl_sweep.txt`](benchmarks/longctx_kl_sweep.txt)).
- **Graphed Speculative Verify (`T=6`) vs `T=1` Step (Sparse QSA Active):**
  - `2-GPU NVFP4+FP8`: **`6/6` (`100.0%`)** Top-1, `mean KL(v||t1) = 0.0201` (`2,560` tok).
  - `1-GPU NVFP4+FP8`: **`6/6` (`100.0%`)** Top-1, `mean KL(v||t1) = 0.0192` (`2,560` tok).
  - `2-GPU UD-IQ4_XS`: **`24/24` (`100.0%`)** Top-1, `mean KL(v||t1) = 0.0045` (`2.6K` & `8K`).
  - `1-GPU UD-IQ4_XS`: **`23/24` (`95.8%`)** Top-1, `mean KL(v||t1) = 0.0026` (`2.6K` & `8K`).
  - `2-GPU True Q8_0`: **`24/24` (`100.0%`)** Top-1, `mean KL(v||t1) = 0.0348` (`2.6K` & `8K`).
- **Context Scaling & Needle Recall:** `L39` cosine stays bounded across `2.6K → 32K` (`0.88–0.96`), deterministic top-512 radix selection matches CPU `512/512` across `105/105` real 40-layer checks (`0 / 522,240` kernel mismatches), and needle recall passes **`3/3` @ `64K`**, **`3/3` @ `128K`**, and **`3/3` @ `256K`**.

*Numerical trade-offs:*
- **Native `MatQ6_K_SOA` `lm_head` & `Q4_1` dense projections (`SILEX_DENSE_Q41=21` on 4-bit profiles):** Keeps `ssm_out` and `attn_out` in `Q8_0` (`True Q8_0` keeps all dense layers in `Q8_0`); opt out via `SILEX_NO_Q6K=1` or `SILEX_DENSE_Q41=0`.
- **Fused `atomicAdd` MoE Down (4-bit profiles):** Saves `-0.156 ms/step` with non-deterministic FP32 reduction order; `True Q8_0` uses deterministic reduction (`seed=42` bit-exact).
- **Exact `0-KL` Stochastic Speculative Sampling (`temperature > 0`):** Leviathan/Chen rejection sampling (plus opt-in Sun et al. Block Verification via `SILEX_BLOCK_VERIFY=1`) over merged top-256 sharded logits with exact global `sum_exp` (`1.29e-7` relative error vs FP64 CPU in `tests/test_gpu_sampler_verify.cu`), missing-mass shortlist certification + automatic full-vocab fallback, and strict stop-at-first-peak online-EMA `OPTK` (`TV = 0.00423` over 250K Monte Carlo trials).

---

## Key Engineering Highlights

1. **Lock-Free 64-Bit PCIe PHB Doorbell AllReduce (`6.5 µs` @ `T=1`, `+4.36 µs` net overlapped cost vs. NCCL's `~50–80 µs`):**
   Mapped pinned host buffers with `uint64_t` monotonic sequence counters, writer-side `__threadfence_system()`, `st_release_sys_u64` / `ld_acquire_sys_u64`, bounded peer-fault timeouts (`clock64()` → `__trap()`), `512`-thread packed FP16 transfers (`uint4`), and MoE AllReduce overlapped on `copy_s` behind Shared Expert compute.
2. **SM86-Native Packed SOA & Tensor-Core Kernels (`85–93%` GDDR6X Bandwidth):**
   - **6-instruction bit-exact PTX `prmt.b32` `512`-thread `hw16` MoE Gate+Up** for both `IQ4_XS` and `NVFP4` (`2 × E2M1` exact in `int8_t`, 4-inst OCP FP8 `E4M3FN`) + **fused atomic `HW16` `Q4_K` & `NVFP4` MoE Down** + **dynamic EP=2 auto-replicated shared experts** (`212/256` shared experts at `SILEX_EP_RESERVE_GB=13.5`).
   - **Bounds-checked native `MatQ6_K_SOA` `lm_head`** (both GGUF `Q6_K` and HF `BF16 → Q6_K_SOA` host packer), L2-resident `Q8_0` DP4A `hc_up` (`SILEX_Q6K_HC=1` opt-in), `4×`-parallel Hyper-Connections combine+norm, `splitk8` HC Down, and `1×`-W-read Shared Expert GU + `Q8_1` DP4A Down.
   - **Pure-PTX SM86 `T=2048` Tensor-Core Prefill:** Chunkwise WY TF32 Tensor-Core GDN (100% register-resident state `S`), parallel 64-token INT8 TC MoE tiles (`IQ4_XS`, `Q4_K`, `NVFP4`, `Q8_0`), L2-swizzled double-block `Q8_0`/`Q4_1` TC GEMM, and fused single-pass `SPLIT_K=1` QSA INT8+FP16 TC FlashAttention.
3. **Full Per-GPU CUDA Graphs + Unified Online-EMA `SpecDraftPolicy` + DFlash2 + Wide-64 Suffix Drafting:**
   Whole-model CUDA Graphs for `T=1`, `T=2..8` & `16` greedy & stochastic verify, `T=2048` TC prefill, `commit[1..8]`, and `B=1..16` greedy & stochastic ragged decode, paired with a CUDA-Graphed `Q4_1` TC DFlash2 drafter (`0.90 ms/step` with default `SILEX_DF2_VOCAB=65536` + exact full-`248K` fallback) and Wide-64 SuffixDrafter.
4. **Hardened Serving & Continuous Batching Layer:**
   - `256K` Paged `int8` QSA KV Cache + 4-token compressed `int8` Lightning Indexer + deterministic 32-bit radix + CTA prefix-sum top-512 selector.
   - Shared continuous-batching scheduler (`src/daemon_common.hpp`) with `max_tokens`-aware KV reservation, HTTP `400`/`503` enforcement, disconnect `CANCEL <rid>` slot reclamation, `stop` sequences, `top_k`, `tool_choice`, `response_format` validation, `data:`-only default `image_url` guard, streaming `<tool_call>` deltas, multi-turn tool history, multi-image `SVE1` concatenation, overflow/bounds-checked loaders, native Looped `T=2` (`0 ms` overhead when off), runtime control-vector (`--cvec`) projection, `0 MiB` VRAM CPU Vision sidecar, and automatic `60 ms` startup bad-VRAM slab quarantine.

---

## Requirements & Model Files Manifest

### Requirements
- **GPUs:** `1×` or `2×` NVIDIA Ampere SM86 (`RTX 3090`, 24 GB VRAM each; override `ARCH=sm_89` / `sm_80` at build time for other CUDA architectures).
- **Toolchain:** CUDA Toolkit (`nvcc` 12.x / 13.x), `g++` with C++20 support, `make`.
- **Python (HTTP server & tests):** Python 3.10+ and `pip install tokenizers` (for standard Hugging Face `tokenizer.json`).

### Expected Model Files (`MODELS_DIR`)

| File | Required? | Purpose |
|---|---|---|
| `qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf` *(or `Q8_0-trunk40.gguf`, **or** HF ModelOpt `NVFP4+FP8` safetensors dir)* | **Yes** | 40-layer Qwen4-35B-A3B trunk weights (GGUF trunk **or** sharded Hugging Face ModelOpt NVFP4+FP8 directory with `model.safetensors.index.json`, auto-detected) |
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` *(or `Q8_0-00002-of-00002.gguf`)* | **GGUF only** *(optional for NVFP4)* | Host-resident `Q8_0` `per_layer_token_embd.weight` (`~20B` N-gram table, stays in system RAM via `mmap`). Full HF NVFP4+FP8 directories with `shard_0..127` FP8 PLE shards work without `--ple`. |
| `tokenizer.json` | **Yes** | Standard Hugging Face Qwen4 tokenizer file (from the model repo) |
| `dflash2-q4_0-sel4.pack` *(or `dflash2-qwen4-35b-a3b-q8.pack`)* | Recommended | DFlash2 speculative drafter pack |
| `Qwen4-35B-A3B-Loop.safetensors` | Optional | Native Looped `T=2` reasoning adapter (`strata_dual_coda_loop_v1`) |
| `qwen4-35b-a3b-cvec-nht.gguf` | Optional | Runtime refusal/behavior control vector |
| `mmproj-BF16.gguf` | Optional | Multimodal projector for `0 MiB` VRAM CPU Vision (requires `--vision-exe`) |

---

## Build, Host Unit Tests & Quickstart

```bash
# 1. Run host-only C++20 & Python server unit tests (no GPU / no CUDA required!)
make test-cpu

# 2. Build both CUDA daemons and all GPU test/benchmark binaries
make -j8 all
# Produces: build/silex-daemon, build/silex-1gpu-daemon, and tests in build/

# 3. Install Hugging Face tokenizer library for the OpenAI server
pip install tokenizers
```

### Run `2× RTX 3090` (`NVFP4+FP8` or `UD-IQ4_XS` — up to `567 tok/s` C++ LRU, `471–487 tok/s` real coding @ `128K`, `1,109 tok/s` 16-slot decode)

```bash
export MODELS_DIR=/path/to/models/Qwen4-35B-A3B

# Hugging Face ModelOpt NVFP4+FP8 safetensors directory (zero conversion):
python3 server/server.py \
  --daemon ./build/silex-daemon \
  --trunk /path/to/Qwen4-35B-A3B-NVFP4 \
  --tokenizer "$MODELS_DIR/tokenizer.json" \
  --dflash2 "$MODELS_DIR/dflash2-q4_0-sel4.pack" \
  --loop-adapter "$MODELS_DIR/Qwen4-35B-A3B-Loop.safetensors" \
  --max-seq 131072 --max-slots 16 \
  --model-id silex-nvfp4-2gpu \
  --host 127.0.0.1 --port 8089
```

*(Pass `--ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf"` if your NVFP4 directory omits the FP8 PLE shards `00001..00005`. For GGUF `UD-IQ4_XS`, pass `--trunk "$MODELS_DIR/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" --ple ...`; for `True Q8_0`, pass `--trunk "$MODELS_DIR/qwen4-35b-a3b-Q8_0-trunk40.gguf" --ple ... --max-seq 65536`.)*

### Run `1× RTX 3090` (`NVFP4+FP8` or `UD-IQ4_XS` — `468 tok/s` C++ LRU, `402–422 tok/s` real coding, `5.4K tok/s` prefill, `803 tok/s` 16-slot decode)

```bash
python3 server/server.py \
  --daemon ./build/silex-1gpu-daemon \
  --trunk /path/to/Qwen4-35B-A3B-NVFP4 \
  --tokenizer "$MODELS_DIR/tokenizer.json" \
  --dflash2 "$MODELS_DIR/dflash2-q4_0-sel4.pack" \
  --max-seq 65536 --max-slots 16 --gpu-id 1 \
  --model-id silex-nvfp4-1gpu \
  --host 127.0.0.1 --port 8090
```

See [configs/llama-swap.example.yaml](configs/llama-swap.example.yaml) for a ready-to-adapt `llama-swap` configuration and [configs/custom-profile.example.env](configs/custom-profile.example.env) for optional machine/workload tuning overrides.

---

## Configuration & Environment Variables

All compiled-in defaults are hardware- and language-neutral. Optional tuning and safety overrides:

| Variable | Default | Scope / Purpose |
|---|---|---|
| `SILEX_EP_G1_WT` | `100` | Relative GPU 1 cost weight across verify & ragged (`100` = symmetric 50/50 split) |
| `SILEX_EP_RESERVE_GB` | `13.5` | Per-GPU VRAM reserve (GiB) when auto-sizing EP=2 replicated shared experts (`13.5` → `212/256` shared experts; `16.0` for `256K` KV) |
| `SILEX_EP_SHARED` | *auto* | Override count of EP=2 replicated shared experts on 2-GPU `NVFP4+FP8` / `UD-IQ4_XS` (default auto-fills free VRAM) |
| `SILEX_DENSE_Q41` | `21` / `0` | Bitmask of dense projections quantized to GPU MSE-optimal `Q4_1` MMA TC (`21 = 0x15`: `gdn_in + qsa_qkv_idx + shexp_gu` on 4-bit profiles; `0` on `True Q8_0`) |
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
| `SILEX_Q6K_HC` / `SILEX_NO_Q6K` | `0` / `0` | `SILEX_Q6K_HC=1` keeps `hc_*_up` in native `Q6_K`; `SILEX_NO_Q6K=1` disables `MatQ6_K_SOA` `lm_head` |
| `SILEX_MOE_HW16` | `1` | Toggle `512`-thread `hw16` Gate+Up & fused atomic `HW16` MoE Down kernels (`IQ4_XS`/`Q4_K` & `NVFP4`) |
| `SILEX_F32_ROUTER` | `0` | `0` = uniform `Q8_0` MoE router across all `T`; `1` = uniform `F32` MoE router across all `T` |
| `SILEX_F32_ALLREDUCE` | `0` | `0` = fast `FP16` batched PHB AllReduce (`T >= 2`); `1` = opt-in `FP32` batched PHB AllReduce (`T <= 128`) |
| `SILEX_ALLOW_UNVERIFIED_VRAM` | `0` | `1` bypasses fail-fast abort if VRAM bit errors persist after bad-slab quarantine |
| `SILEX_ALLOW_LOCAL_IMAGE_PATHS` | `0` | `1` allows local filesystem paths in `image_url` (default allows `data:` base64 URIs only) |
| `SILEX_TOKENIZER` / `SILEX_VISION_EXE` | *unset* | Optional env fallbacks for `--tokenizer` and `--vision-exe` in `server/server.py` |

---

## Repository Layout

| Path | Role |
|---|---|
| `src/comm_pcie.cuh` | Lock-free 64-bit PCIe PHB zero-copy doorbell `PhbAllReduce2` (`6.5 µs` @ `T=1`, bounded peer timeout) |
| `src/gguf.{hpp,cpp}`, `src/safetensors.hpp`, `src/model_safetensors.cuh` | Zero-dependency `mmap` GGUF v3 and sharded Hugging Face ModelOpt `NVFP4 + FP8` safetensors parsers + OCP FP8 `E4M3FN` & `2*E2M1` PRMT host packers |
| `src/quant_host.hpp`, `src/model_common.hpp`, `src/model_arena.cuh` | Pure-host GGML/Q6_K/NVFP4 dequantizers & packers, strict SOA unpackers, shape checks, shared verified GPU weight arena builder (`ArenaBuilder`, bad-VRAM quarantine, multi-threaded Q6_K/NVFP4/HC packers & PLE prefault) |
| `src/kernels_q8.cuh`, `src/kernels_layers.cuh` | SOA `MatQ8_0` SM86 `__dp4a` GEMV, HC, PLE, GDN, QSA, MoE, LM-head |
| `src/kernels_batch.cuh`, `src/kernels_tc.cuh`, `src/kernels_q4_1_tc.cuh` | Shared `<int TP>` (`TP=1`/`TP=2`) weight-reuse `T=1..64` verify kernels, pure-PTX SM86 `T=2048` INT8/FP16/TF32 Tensor-Core prefill (chunkwise WY TF32 GDN, parallel 64-tok IQ4_XS/Q4_K/NVFP4 MoE TC tiles, L2-swizzled `Q8_0`/`Q4_1` TC, FP16 TC `Q6_K` `hc_up`), and GPU MSE-optimal `MatQ4_1_MMA` Tensor-Core GEMM |
| `src/quant_soa.cuh`, `src/quant_nvfp4.cuh` | 6-inst PTX `prmt.b32` `512`-thread `hw16` `IQ4_XS` & `NVFP4` MoE Gate/Up, `HW16` `Q4_K` & `NVFP4` MoE Down, & native `MatQ6_K_SOA` (`lm_head`/`hc_up`) kernels |
| `src/kv_cache.cuh` | Shared `<int TP>` paged `int8` QSA KV cache + 4-token compressed `int8` Lightning Indexer + deterministic Top-512 radix selector |
| `src/kernels_ragged.cuh` | Shared `<int TP>` per-slot ragged continuous batching kernels (`B = 1..16`, with sparse top-512 Lightning Indexer) |
| `src/dflash2.{hpp,cu}`, `src/suffix_drafter.hpp`, `src/sampler.hpp`, `src/spec_policy.hpp`, `src/spec_driver.hpp` | CUDA-Graphed DFlash2, Wide-64 SuffixDrafter, certified `0-KL` & Block Verification sampler, unified stop-at-first-peak online-EMA `SpecDraftPolicy`, shared speculative step & KV page-pool driver (`run_speculative_step`) |
| `src/loop_adapter.{hpp,cu}` | Native Looped `T=2` (`strata_dual_coda_loop_v1`) loader & LoRA/mixer kernels |
| `src/daemon_common.hpp` | Unified continuous-batching scheduler (`SUBMIT`, `CANCEL`, `QUIT`, KV-pool OOM guards) |
| `src/model.{hpp,cu}`, `src/engine.{hpp,cu}`, `src/server_daemon.cu` | `2× RTX 3090` (`NVFP4+FP8`, `UD-IQ4_XS` & `Q8_0`) engine & daemon (`silex-daemon`) |
| `src/engine_1gpu.{hpp,cu}`, `src/server_daemon_1gpu.cu` | `1× RTX 3090` `EP=1/TP=1` (`NVFP4+FP8` & `UD-IQ4_XS`) engine & daemon (`silex-1gpu-daemon`) |
| `server/server.py`, `server/tokenizer_loader.py` | OpenAI HTTP/SSE server (streaming tools, multi-turn tools, multi-image SVE1, `CANCEL`, `/health` 503) |
| `configs/` | Portable `llama-swap.example.yaml` and optional machine/workload profile (`custom-profile.example.env`) |
| `benchmarks/` | Raw JSON benchmark outputs (`dec11/`: 5-run sweeps across all 5 profiles — `*_t1_fidelity.json`, `*_prefill.json`, `*_shootout.json`, `*_agg_*.json`) plus long-context sparse parity & KL sweep verification logs |
| `tests/` | Host C++20 & Python unit tests (`make test-cpu` — 27 tests, CI workflow in `.github/workflows/ci.yml`), GPU kernel verify (`test_gpu_sampler_verify.cu`), 20 frozen 2.5K–2.7K prompt fixtures (`tests/fixtures/`), `make verify-sparse`, `make verify-kl-sweep`, live GPU hardening (`verify_gpu_hardening.py`), fidelity (`verify_m1_parity.py`), shootout (`bench_shootout.py`), and concurrent aggregate (`bench_aggregate.py`) |

---

## License

MIT — see [LICENSE](LICENSE).
