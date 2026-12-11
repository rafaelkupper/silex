<p align="center">
  <img src="assets/silex-banner.png" alt="Silex — SM86 CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Zero-dependency C++20 / CUDA SM86 core inference engine for Qwen4-35B-A3B on RTX 3090</strong><br/>
  No cuBLAS · No PyTorch · No NCCL · No NVLink · OpenAI HTTP/SSE Server (Python + HF <code>tokenizers</code>)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Real_Coding_(0--KL)-471--487_tok%2Fs-ff7a1a?style=for-the-badge" alt="471-487 tok/s real coding low/med/high (5-run mean)" />
  <img src="https://img.shields.io/badge/2×_3090_Peak_Code-567_tok%2Fs-ff7a1a?style=for-the-badge" alt="567 tok/s C++ LRU code (5-run mean)" />
  <img src="https://img.shields.io/badge/1×_3090_Real_Coding-402--422_tok%2Fs-ff7a1a?style=for-the-badge" alt="402-422 tok/s single 3090 real coding (5-run mean)" />
  <img src="https://img.shields.io/badge/TC_Prefill-5.4K_tok%2Fs-ff7a1a?style=for-the-badge" alt="5.4K tok/s SM86 Tensor Core prefill" />
  <img src="https://img.shields.io/badge/16--Slot_Batch-1109_tok%2Fs-ff7a1a?style=for-the-badge" alt="1109 tok/s 16-slot decode" />
  <img src="https://img.shields.io/badge/Formats-GGUF_%2B_NVFP4%2FFP8-18181c?style=for-the-badge" alt="Native GGUF and Hugging Face NVFP4+FP8 Safetensors" />
  <img src="https://img.shields.io/badge/License-MIT-18181c?style=for-the-badge" alt="MIT License" />
</p>

### Headline Performance *(5-run averages, stock `370 W / 350 W` uncapped, compiled-in defaults, PCIe 3.0 PHB — no NVLink / no CUDA P2P; raw JSON in [`benchmarks/dec11/`](benchmarks/dec11/))*

| Profile | Real Coding *(LRU, `low` / `med` / `high`, `T=0.6`, 0-KL)* | Max Single-Stream *(C++ LRU code / copy-edit)* | Prefill *(HTTP `1K–16K`, SM86 TC)* | Max Batch *(16-slot greedy / sampled)* |
|---|---:|---:|---:|---:|
| **`2× RTX 3090 · NVFP4+FP8`** *(HF safetensors, `128K` ctx)* | **`436` / `480` / `487 tok/s`** *(511 pk)* | **`567 tok/s`** *(598 pk · **835** edit)* | **`4,265–4,603 tok/s`** | **`1,109` / `1,103 tok/s`** |
| **`2× RTX 3090 · UD-IQ4_XS`** *(GGUF, `128K` ctx)* | **`471` / `483` / `476 tok/s`** *(517 pk)* | **`547 tok/s`** *(576 pk · **821** edit)* | **`4,394–4,673 tok/s`** | **`1,097` / `1,086 tok/s`** |
| **`2× RTX 3090 · True Q8_0`** *(GGUF, `64K` ctx)* | **`330` / `388` / `397 tok/s`** *(408 pk)* | **`445 tok/s`** *(476 math · **738** edit)* | **`4,361–4,689 tok/s`** | **`883` / `847 tok/s`** |
| **`1× RTX 3090 · NVFP4+FP8`** *(HF safetensors, `64K` ctx)* | **`385` / `402` / `402 tok/s`** *(422 pk)* | **`468 tok/s`** *(482 pk · **712** edit)* | **`4,874–5,276 tok/s`** | **`803` / `793 tok/s`** |
| **`1× RTX 3090 · UD-IQ4_XS`** *(GGUF, `64K` ctx, GPU 0 idle)* | **`422` / `412` / `417 tok/s`** *(511 pk)* | **`468 tok/s`** *(474 math · **691** edit)* | **`5,026–5,406 tok/s`** | **`792` / `783 tok/s`** |

**Engine overview**
- **Dual native weight formats (zero conversion required):** Loads both **GGUF** (`UD-IQ4_XS` and `True Q8_0`) and **Hugging Face ModelOpt sharded `NVFP4 + FP8` safetensors** directories (auto-detected on `--trunk`; supports native FP8 PLE shards `shard_0..127` or an optional `--ple` `Q8_0` shard). On SM86, `2 × E2M1 = {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}` is bit-exact in `int8_t`, enabling 6-instruction PTX `prmt.b32` unpacking + 4-instruction bit-exact OCP FP8 `E4M3FN` scaling into `512`-thread `hw16` MoE Gate+Up, `HW16` MoE Down, split-`k16` INT8 Tensor-Core NVFP4 prefill, and `BF16 -> MatQ6_K_SOA` `lm_head` (`+293–804 MiB` extra free VRAM over `UD-IQ4_XS`).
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

## Verified Performance (Dual & Single RTX 3090, Stock `370 W / 350 W`, PCIe 3.0 PHB, No NVLink)

All throughput shootout and aggregate rows below are **5-run unseeded averages** (exercising the production online-EMA `SpecDraftPolicy` with compiled-in hardware-neutral defaults `SILEX_EP_G1_WT=100`, `SILEX_DF2_VOCAB=65536`; raw JSON archived in [`benchmarks/dec11/`](benchmarks/dec11/)) on a single unified server per profile (`2× 3090 UD-IQ4_XS` at **`128K` ctx / `16` slots**; `1× 3090 UD-IQ4_XS` and `2× 3090 True Q8_0` at **`64K` ctx / `16` slots**). Raw `T=1` decode is a 10-prompt mean measured on HEAD by `verify_m1_parity.py`, HTTP prefill is a 3-rep mean after 1 warmup (`1K–16K` fresh prompt tokens), and Mixed-Temp Ragged is a single-run live verification (`verify_gpu_hardening.py`):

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

Reporting **every prompt** in the suite without omission (Dec 11 uncapped 5-run unseeded means archived in [`benchmarks/dec11/`](benchmarks/dec11/); earlier Dec 10 capped `300 W / 260 W` baseline retained in [`benchmarks/dec10/`](benchmarks/dec10/)). Head-to-head `1-GPU Delta` is reported **only** on identical-setting greedy prompts (the two sampled prompts are marked `—` because the earlier `Strata SM86` baseline ran at `T=0.7` whereas Silex ran at `T=0.6`):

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

*Benchmark environment & defaults disclosure:* Measured on a dual-RTX 3090 workstation over PCIe 3.0 PHB (no NVLink / no CUDA P2P) where GPU 0 has `41` bad `64 MiB` slabs quarantined at startup (`19.25 GiB` clean) at stock uncapped power limits (`370 W` GPU 0 / `350 W` GPU 1) with `--cool-below 72` between-run thermal pacing (peak `58–62°C` GPU 0, `77–80.6°C` GPU 1, zero thermal throttle). All Dec 11 runs used compiled-in hardware-neutral defaults (`SILEX_EP_G1_WT=100` symmetric 50/50 split, `SILEX_DF2_VOCAB=65536` with automatic exact fallback to full `248,320`, online-EMA self-calibrating `OPTK` latencies — see [`configs/custom-profile.example.env`](configs/custom-profile.example.env)). On apples-to-apples greedy head-to-head prompts, both `1× 3090` Silex profiles (`NVFP4+FP8` and `UD-IQ4_XS`) beat `1× 3090` Strata on **9 of 9** prompts (`+5.6%` to `+50.4%`).

### Concurrent Aggregate Scaling (`B = 1, 8, 16`, 256 tokens/request, 5-Run Averages)

Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) (`--repeats 5`, unseeded) against `/v1/chat/completions` with distinct coding/systems prompts (`100%` verified distinct & coherent across all measured runs). `B = 1` runs the DFlash2 + Wide-64 Suffix speculative path; `B = 2..16` runs lazy-captured per-`B` CUDA-Graphed ragged continuous batching (both greedy `T=0.0` and sampled with exact per-slot `inv_temp` and deterministic top-512 sparse Lightning Indexer parity past `2,048` tokens):

| Silex Profile (Context / Slots) | `B = 1` Greedy (`spec`) | `B = 8` Greedy Dec / Wall (`per-user`) | `B = 8` Sampled Dec / Wall (`per-user`) | `B = 16` Greedy Dec / Wall (`per-user`) | `B = 16` Sampled Dec / Wall (`per-user`) | Free VRAM |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `NVFP4+FP8`** (`128K` / `16` slots) | **`690.6`** (`619.3` w) | **`903.1`** / `785.4` (`112.9`) | **`891.0`** / `760.6` (`111.4`) | **`1,109.0`** / `939.7` (`69.3`) | **`1,102.9`** / `916.5` (`68.9`) | **`2.21 / 2.81 GiB`** |
| **`2× RTX 3090` `UD-IQ4_XS`** (`128K` / `16` slots) | **`487.7`** (`445.2` w) | **`885.8`** / `768.8` (`110.7`) | **`886.2`** / `758.5` (`110.8`) | **`1,096.9`** / `932.6` (`68.6`) | **`1,086.3`** / `907.2` (`67.9`) | `1.43 / 2.19 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`64K` / `16` slots) | **`528.8`** (`481.5` w) | **`708.5`** / `628.8` (`88.6`) | **`676.8`** / `594.7` (`84.6`) | **`882.5`** / `765.9` (`55.2`) | **`847.5`** / `726.8` (`53.0`) | `0.81 / 3.08 GiB` |
| **`1× RTX 3090` `NVFP4+FP8`** (`GPU 1`, `64K` / `16` slots) | **`535.8`** (`484.4` w) | **`678.9`** / `601.4` (`84.9`) | **`665.4`** / `584.1` (`83.2`) | **`802.7`** / `701.0` (`50.2`) | **`793.2`** / `684.8` (`49.6`) | **`1.67 GiB`** (`GPU 0` idle) |
| **`1× RTX 3090` `UD-IQ4_XS`** (`GPU 1`, `64K` / `16` slots) | **`475.6`** (`435.2` w) | **`673.3`** / `598.8` (`84.2`) | **`663.2`** / `583.5` (`82.9`) | **`791.8`** / `693.5` (`49.5`) | **`782.9`** / `678.1` (`48.9`) | `1.39 GiB` (`GPU 0` idle) |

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
| `Silex 2-GPU NVFP4+FP8` (`prefill`, HF ModelOpt) vs `llama.cpp Q8_0` | `42/48` (`87.50%`) | `0.1058` | `0.0544` | `4/10` (`0.6688`) |
| `Silex 1-GPU NVFP4+FP8` (`prefill`, GPU 1) vs `llama.cpp Q8_0` | `42/48` (`87.50%`) | `0.1205` | `0.0522` | `4/10` (`0.6838`) |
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
| `qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf` *(or `Q8_0-trunk40.gguf`, **or** HF ModelOpt `NVFP4+FP8` safetensors dir)* | **Yes** | 40-layer Qwen4-35B-A3B trunk weights (GGUF trunk **or** sharded Hugging Face ModelOpt NVFP4+FP8 directory with `model.safetensors.index.json`, auto-detected) |
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` *(or `Q8_0-00002-of-00002.gguf`)* | **GGUF only** *(optional for NVFP4)* | Host-resident `Q8_0` `per_layer_token_embd.weight` (`~20B` N-gram table, stays in system RAM via `mmap`). Full HF NVFP4+FP8 directories with `shard_0..127` FP8 PLE shards work without `--ple`. |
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

### Run `2× RTX 3090` (`UD-IQ4_XS` — `547 tok/s` C++ LRU code, `471–483 tok/s` real coding @ `128K`, `1,097 tok/s` 16-slot decode)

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

*(For `True Q8_0`, pass `--trunk "$MODELS_DIR/qwen4-35b-a3b-Q8_0-trunk40.gguf" --max-seq 65536`. For **Hugging Face ModelOpt `NVFP4+FP8` safetensors** — e.g. `RadixArk/Qwen4-35B-A3B-NVFP4` — simply pass `--trunk /path/to/Qwen4-35B-A3B-NVFP4` on either `silex-daemon` or `silex-1gpu-daemon`; omit `--ple` if the directory includes the FP8 PLE shards `00001..00005`, or pass `--ple` to reuse the `Q8_0` PLE GGUF.)*

### Run `1× RTX 3090` (`UD-IQ4_XS` — `468 tok/s` C++ LRU code, `412–422 tok/s` real coding, `792 tok/s` 16-slot decode)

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
| `src/gguf.{hpp,cpp}`, `src/safetensors.hpp`, `src/model_safetensors.cuh` | Zero-dependency `mmap` GGUF v3 and sharded Hugging Face ModelOpt `NVFP4 + FP8` safetensors parsers + OCP FP8 `E4M3FN` & `2*E2M1` PRMT host packers |
| `src/quant_host.hpp`, `src/model_common.hpp`, `src/model_arena.cuh` | Pure-host GGML/Q6_K/NVFP4 dequantizers & packers, strict SOA unpackers, shape checks, shared verified GPU weight arena builder (`ArenaBuilder`, bad-VRAM quarantine, multi-threaded Q6_K/NVFP4/HC packers & PLE prefault) |
| `src/kernels_q8.cuh`, `src/kernels_layers.cuh` | SOA `MatQ8_0` SM86 `__dp4a` GEMV, HC, PLE, GDN, QSA, MoE, LM-head |
| `src/kernels_batch.cuh`, `src/kernels_tc.cuh`, `src/kernels_q4_1_tc.cuh` | Shared `<int TP>` (`TP=1`/`TP=2`) weight-reuse `T=1..64` verify kernels, pure-PTX SM86 `T=2048` INT8/FP16/TF32 Tensor-Core prefill (chunkwise WY TF32 GDN, parallel 64-tok IQ4_XS/Q4_K/NVFP4 MoE TC tiles, L2-swizzled `Q8_0`/`Q4_1` TC, FP16 TC `Q6_K` `hc_up`), and GPU MSE-optimal `MatQ4_1_MMA` Tensor-Core GEMM |
| `src/quant_soa.cuh`, `src/quant_nvfp4.cuh` | 6-inst PTX `prmt.b32` `512`-thread `hw16` `IQ4_XS` & `NVFP4` MoE Gate/Up, `HW16 uint4` `Q4_K` & `NVFP4` MoE Down, & native `MatQ6_K_SOA` (`lm_head`/`hc_up`) kernels |
| `src/kv_cache.cuh` | Shared `<int TP>` paged `int8` QSA KV cache + 4-token compressed `int8` Lightning Indexer + deterministic Top-512 radix selector |
| `src/kernels_ragged.cuh` | Shared `<int TP>` per-slot ragged continuous batching kernels (`B = 1..16`, with sparse top-512 Lightning Indexer) |
| `src/dflash2.{hpp,cu}`, `src/suffix_drafter.hpp`, `src/sampler.hpp`, `src/spec_policy.hpp`, `src/spec_driver.hpp` | CUDA-Graphed DFlash2, Wide-64 SuffixDrafter, certified `0-KL` & Block Verification sampler, unified stop-at-first-peak online-EMA `SpecDraftPolicy`, shared speculative step & KV page-pool driver (`run_speculative_step`) |
| `src/loop_adapter.{hpp,cu}` | Native Looped `T=2` (`strata_dual_coda_loop_v1`) loader & LoRA/mixer kernels |
| `src/daemon_common.hpp` | Unified continuous-batching scheduler (`SUBMIT`, `CANCEL`, `QUIT`, KV-pool OOM guards) |
| `src/model.{hpp,cu}`, `src/engine.{hpp,cu}`, `src/server_daemon.cu` | `2× RTX 3090` (`UD-IQ4_XS` & `Q8_0`) engine & daemon (`silex-daemon`) |
| `src/engine_1gpu.{hpp,cu}`, `src/server_daemon_1gpu.cu` | `1× RTX 3090` `EP=1/TP=1` engine & daemon (`silex-1gpu-daemon`) |
| `server/server.py`, `server/tokenizer_loader.py` | OpenAI HTTP/SSE server (streaming tools, multi-turn tools, multi-image SVE1, `CANCEL`, `/health` 503) |
| `configs/` | Portable `llama-swap.example.yaml` and optional machine/workload profile (`custom-profile.example.env`) |
| `benchmarks/` | Committed raw JSON & stamped verification logs: full Dec 11 stock-uncapped (`370 W / 350 W`) 5-run sweeps across all 3 profiles (`dec11/`: `*_t1_fidelity.json`, `*_prefill.json`, `*_shootout.json` incl. LRU `low`/`medium`/`high` real coding, `*_agg_{greedy,sampled}.json`), earlier Dec 10 capped sweeps (`dec10/`), all 12 short-context 48-ckpt fidelity JSONs (`fidelity_{head,prefill}_*.json` & `fidelity_f32r_{head,prefill}_*.json`), 20-prompt long-context cross-ingest KL sweep (`longctx_kl_sweep.txt`), router/AllReduce speed ablation (`router_speed_ablation.txt`), HEAD spotcheck, stamped GPU kernel verify (`gpu_kernel_verify.txt`), 7-config × 3-frozen-prompt `make verify-sparse` output (`real_sparse_parity.txt`), 6-config bitwise + `pos=2600` + counterfactual bisect (`layer_bisect.txt`), and live 1-GPU daemon hardening & sampled verify (`gpu_1gpu_verify.txt`) |
| `tests/` | Host unit tests (`test_host_unit.cpp`, `test_scheduler_unit.cpp`, `test_server_unit.py` — 26 tests via `make test-cpu`; GitHub Actions Host CI workflow in `.github/workflows/ci.yml`, passing on `instabox-medium`), GPU kernel verify (`test_gpu_sampler_verify.cu`), 20 committed tokenized 2.5K–2.7K prompt fixtures (`tests/fixtures/*.bin` + `SHA256SUMS`, regenerable via `gen_sparse_parity_prompts.py`), reproducible `make verify-sparse` (`run_sparse_parity.sh`) & `make verify-kl-sweep` (`run_kl_sweep.sh`, both default to `build/`, set `SILEX_UPDATE_BENCHMARKS=1` to refresh `benchmarks/`), live GPU hardening (`verify_gpu_hardening.py`), 48-ckpt `step_token` & `prefill` fidelity (`verify_m1_parity.py`), speculative (`run_m2b_suite.py`), `256K` needle (`run_m3_needle.py`), HTTP (`test_m4_suite.py`, `test_m5_http.py`), shootout (`bench_shootout.py`), and `B=1,8,16` aggregate (`bench_aggregate.py`) |

---

## License

MIT — see [LICENSE](LICENSE).
