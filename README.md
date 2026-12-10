<p align="center">
  <img src="assets/silex-banner.png" alt="Silex — SM86 CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Zero-dependency C++20 / CUDA SM86 inference engine for Qwen4-35B-A3B on RTX 3090</strong><br/>
  No cuBLAS · No PyTorch · No NCCL · No NVLink
</p>

<p align="center">
  <img src="https://img.shields.io/badge/2×_RTX_3090_Fresh_Code-511_tok%2Fs-ff7a1a?style=for-the-badge" alt="511 tok/s fresh code" />
  <img src="https://img.shields.io/badge/1×_RTX_3090_Fresh_Code-380_tok%2Fs-ff7a1a?style=for-the-badge" alt="380 tok/s single 3090" />
  <img src="https://img.shields.io/badge/16--Slot_Aggregate-1%2C019_tok%2Fs-ff7a1a?style=for-the-badge" alt="1,019 tok/s 16-slot aggregate" />
  <img src="https://img.shields.io/badge/CUDA_SM86-Zero_Dependencies-18181c?style=for-the-badge" alt="CUDA SM86 Zero Dependencies" />
  <img src="https://img.shields.io/badge/License-MIT-18181c?style=for-the-badge" alt="MIT License" />
</p>

> **511 tok/s** fresh C++ code & **1,019 tok/s** 16-concurrent aggregate on **2× RTX 3090 over PCIe 3.0 PHB (no NVLink / no CUDA P2P)** · **380 tok/s** single-stream & **695 tok/s** 16-concurrent on **1× RTX 3090** (leaving GPU 0 100% idle) · Full `qwen4exp` hybrid architecture (30 GDN + 10 Sparse QSA + 4-stream Hyper-Connections + Layer-1 PLE + 256-expert MoE + DFlash2 + Looped `T=2` + `256K` paged `int8` KV).

### Live Demo — `2× RTX 3090` (`UD-IQ4_XS`, Real-Time Unedited Recording)

<video src="assets/silex-demo.mp4" controls muted autoplay loop playsinline width="100%"></video>

*[Direct link: `assets/silex-demo.mp4`](assets/silex-demo.mp4) — Live streaming a thread-safe O(1) Python LRU cache + full pytest suite (`4,515` tokens in `11.49s`, peak `676 tok/s`, sustained `397.1 tok/s`, `123 ms` TTFT, `23/23` generated tests verified passing).*

---

## Decode Speed vs Hardware Cost

![Silex on Qwen4-35B-A3B Decode Speed vs Hardware Cost](assets/cost-vs-speed-silex-overlay.png)
*Base chart by [@vinrambone](https://x.com/vinrambone); Silex overlay plotted on the identical 512-token fresh C++ coding benchmark (`strata_code_cpp_512`).*

---

## Verified Performance (Dual & Single RTX 3090, PCIe 3.0 PHB, No NVLink)

| Workload / Gate | `2× RTX 3090` `UD-IQ4_XS` (`$3.5k`) | `1× RTX 3090` `UD-IQ4_XS` (`$1.7k`, GPU 1 only) | `2× RTX 3090` `True Q8_0` (`$3.5k`) |
|---|---|---|---|
| **Raw `T=1` CUDA Graph Decode** | **`191.2 tok/s`** | **`185.3 tok/s`** | **`177.8 tok/s`** |
| **Fresh C++ Code (`strata_code_cpp_512`)** | **`510.9 tok/s`** (`482.0` wall) | **`380.1 tok/s`** (`+18.2%` vs Strata `321.6`) | **`419.8 tok/s`** (`461.8` M2B `code_lru`) |
| **Thinking Math (`think_math_512`)** | **`523.5–545.1 tok/s`** | **`379.7 tok/s`** (`+5.0%` vs Strata `361.7`) | **`431.4 tok/s`** |
| **Hard Thinking Math (`think_math_hard_512`)** | **`468.8 tok/s`** | **`374.8 tok/s`** (`+20.7%` vs Strata `310.4`) | **`404.1 tok/s`** |
| **HTTP Coding / Wide-64 Copy-Edit** | **`652.2`** HTTP / **`820.0`** M2B edit | **`595.9`** shootout / **`696.4`** HTTP edit | **`437.0`** HTTP / **`755.1`** M2B edit |
| **8-Concurrent Aggregate (`B=8`, 16-slot CUDA Graph)** | **`843.3 tok/s`** decode (`718.4` wall, `105.4/user`) | **`601.0 tok/s`** decode (`532.6` wall, `75.1/user`, GPU 0 idle) | **`725.0 tok/s`** decode (`624.8` wall, `90.6/user`) |
| **16-Concurrent Aggregate (`B=16`, 16-slot CUDA Graph)** | **`1,019.1 tok/s`** decode (`846.6` wall, `63.7/user`) | **`694.8 tok/s`** decode (`608.2` wall, `43.4/user`, GPU 0 idle) | **`880.8 tok/s`** decode (`740.0` wall, `55.0/user`) |
| **Long Context (`256K` Needle Recall)** | `64K`–`256K` paged `int8` KV | `64K` paged `int8` KV (`1.2 GiB` free @ 16 slots) | **`3/3` @ `64K` & `3/3` @ `256K`** (`1,735 tok/s` prefill, `177 tok/s` decode) |
| **Quality / Vision / Thermals** | `M4 8/8 PASS`, `5/5` probe, `0 MiB` Vision, `45–55°C` | `M5 ALL PASS`, `5/5` probe, `0 MiB` Vision, `55–59°C` | `seed=42 PASS`, `46–57°C` |

### Concurrent Aggregate Scaling (`B = 1, 8, 16`, 256 tokens/request, `64K` context, 16 slots)

Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) against `/v1/chat/completions` with distinct coding/systems prompts (`8/8` and `16/16` verified distinct & coherent). `B = 1` runs the DFlash2 + Wide-64 Suffix speculative path; `B = 2..16` automatically transitions to lazy-captured per-`B` CUDA-Graphed ragged continuous batching (`ragged` on 2-GPU, `ragged_1gpu` on 1-GPU with zero AllReduce):

| Silex Profile | `B = 1` Decode (`spec`) | `B = 8` Decode Agg (`per-user`) | `B = 8` Wall Agg *(incl. 8 prefills)* | `B = 16` Decode Agg (`per-user`) | `B = 16` Wall Agg *(incl. 16 prefills)* | Free VRAM @ 64K / 16 slots |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `UD-IQ4_XS`** (`EP=2/TP=2`) | `489.7 tok/s` | **`843.3 tok/s`** (`105.4`) | `718.4 tok/s` (`89.8`) | **`1,019.1 tok/s`** (`63.7`) | `846.6 tok/s` (`52.9`) | `8.0 / 11.5 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`EP=2/TP=2`) | `363.0 tok/s` | **`725.0 tok/s`** (`90.6`) | `624.8 tok/s` (`78.1`) | **`880.8 tok/s`** (`55.0`) | `740.0 tok/s` (`46.3`) | `1.6 / 3.5 GiB` |
| **`1× RTX 3090` `UD-IQ4_XS`** (`GPU 1` only) | `389.3 tok/s` | **`601.0 tok/s`** (`75.1`) | `532.6 tok/s` (`66.6`) | **`694.8 tok/s`** (`43.4`) | `608.2 tok/s` (`38.0`) | `1.2 GiB` (`GPU 0` `0%` idle) |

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

*Trade-off note:* On `UD-IQ4_XS`, the fused `atomicAdd` `Q4_K` MoE Down kernel (`-0.156 ms/step`) trades strict bit-repeatability across runs (~1-ULP FP32 accumulation order variance on razor-thin logit ties) for throughput, without affecting distribution quality. `True Q8_0` uses deterministic reduction and passes exact `seed=42` determinism.

---

## Key Engineering Highlights

1. **Lock-Free PCIe PHB Doorbell AllReduce (`6.1 µs` vs. NCCL's `~50–80 µs`):**
   Mapped pinned host buffers with `ld_acquire_sys` / `st_release_sys`, `512`-thread packed FP16 transfers (`uint4`), and MoE AllReduce overlapped on `copy_s` behind Shared Expert compute — eliminating the no-NVLink dual-GPU bottleneck across all 80 syncs/step.
2. **SM86-Native Packed SOA Kernels (`85–93%` GDDR6X Bandwidth):**
   - **6-instruction bit-exact PTX `prmt.b32` `IQ4_XS` unpacker** (verified `65,536 / 65,536` bit-exact) + **fused atomic `HW16 uint4` `Q4_K` MoE Down**.
   - **`4×`-parallel `dim3(4, T)` Hyper-Connections combine+norm** (`-0.75 ms`), **`splitk8` HC Down** (`-0.14 ms`), and **`T_SLICE=4/3/2` HC Up** (`-0.10 ms`).
   - **`1×`-W-read `64×256` Shared Expert GU + Direct F32 Down** (`-0.30 ms`, zero intermediate `Q8_1` loss) + **`Q8_0` `__dp4a` MoE router with parallel `moe_out` zeroing** (`-0.16 ms`).
   - **Pure-PTX SM86 `mma.m16n8k32` INT8 Tensor-Core Prefill** (`1,735–1,826 tok/s` at `64K`–`256K` context).
3. **Full Per-GPU CUDA Graphs + `1.23 ms` DFlash2 Q8 + Wide-64 Suffix Drafting:**
   Whole-model CUDA Graphs for `T=1`, `T=4/6/8/16` verify, `T=256` TC prefill, and `commit[1..8]`, paired with an 8-warp Shared-KV CUDA-Graphed DFlash2 drafter and Wide-64 SuffixDrafter (`2.7×`–`4.3×` over raw `T=1`, exact greedy & exact rejection sampling).
4. **Full Production Feature Set:**
   - `256K` Paged `int8` QSA KV Cache + 4-token compressed `int8` Lightning Indexer + Top-512 radix selector.
   - `16`-slot CUDA-Graphed ragged continuous batching (`decode_slots_ragged`) on both `2× RTX 3090` (`1,019 tok/s` @ `B=16`) and `1× RTX 3090` (`695 tok/s` @ `B=16`, zero AllReduce) over an OpenAI-compatible HTTP/SSE server (`<think>` → `reasoning_content`, XML/JSON `tool_calls`).
   - Native Looped `T=2` adapter (`Qwen4-35B-A3B-Loop.safetensors`) with `0 ms` overhead when thinking is off (`loop_direct_t1=true`), runtime control-vector (`cvec`) projection, optional `0 MiB` VRAM CPU-offloaded Vision sidecar, and automatic `60 ms` startup bad-VRAM slab quarantine + asymmetric `EP=2` balancing.

For the full chronological engineering notebook (every microbenchmark, dead-end, bug catch, and hardware fault discovery), see [DEVLOG.md](DEVLOG.md).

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

## Build & Quickstart

```bash
# 1. Build both daemons and all test/benchmark binaries
make -j4 all
# Produces: build/silex-daemon, build/silex-1gpu-daemon, and tests in build/

# 2. Install Hugging Face tokenizer library for the OpenAI server
pip install tokenizers
```

### Run `2× RTX 3090` (`UD-IQ4_XS` — 511 tok/s single-stream, 1,019 tok/s 16-slot aggregate)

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

*(For `True Q8_0`, simply pass `--trunk "$MODELS_DIR/qwen4-35b-a3b-Q8_0-trunk40.gguf"`.)*

### Run `1× RTX 3090` (`UD-IQ4_XS` — 380 tok/s single-stream, 695 tok/s 16-slot aggregate, leaves the other GPU 100% idle)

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
| `src/comm_pcie.cuh` | Lock-free PCIe PHB zero-copy doorbell `PhbAllReduce2` (`6.1 µs` @ `T=1`) |
| `src/gguf.{hpp,cpp}` | Zero-dependency `mmap` GGUF v3 parser |
| `src/kernels_q8.cuh`, `src/kernels_layers.cuh` | SOA `MatQ8_0` SM86 `__dp4a` GEMV, HC, PLE, GDN, QSA, MoE, LM-head |
| `src/kernels_batch.cuh`, `src/kernels_tc.cuh` | Weight-reuse `T=1..64` verify kernels + pure-PTX SM86 `mma.m16n8k32` INT8 Tensor Cores |
| `src/quant_soa.cuh`, `src/quant_k.cuh` | 6-inst PTX `prmt.b32` `IQ4_XS` & `HW16 uint4` `Q4_K` SOA MoE kernels |
| `src/kv_cache.cuh` | Paged `int8` QSA KV cache + 4-token compressed `int8` Lightning Indexer + Top-512 radix selector |
| `src/kernels_ragged.cuh` | Per-slot ragged continuous batching kernels (`B = 1..16`) |
| `src/dflash2.{hpp,cu}`, `src/suffix_drafter.hpp`, `src/sampler.hpp` | CUDA-Graphed DFlash2 (`2-GPU` & `1-GPU`), Wide-64 SuffixDrafter, exact rejection sampler |
| `src/loop_adapter.{hpp,cu}` | Native Looped `T=2` (`strata_dual_coda_loop_v1`) loader & LoRA/mixer kernels |
| `src/model.{hpp,cu}`, `src/engine.{hpp,cu}`, `src/server_daemon.cu` | `2× RTX 3090` (`UD-IQ4_XS` & `Q8_0`) engine & daemon (`silex-daemon`) |
| `src/engine_1gpu.{hpp,cu}`, `src/server_daemon_1gpu.cu` | `1× RTX 3090` `EP=1/TP=1` engine & daemon (`silex-1gpu-daemon`) |
| `server/server.py`, `server/tokenizer_loader.py` | OpenAI HTTP/SSE server & portable Hugging Face tokenizer loader |
| `configs/llama-swap.example.yaml` | Portable `llama-swap` config for all 3 profiles |
| `tests/` | Parity (`verify_m1_parity.py`), speculative (`run_m2b_suite.py`), `256K` needle (`run_m3_needle.py`), HTTP (`test_m4_suite.py`, `test_m5_http.py`), shootout (`bench_shootout.py`), and `B=1,8,16` aggregate (`bench_aggregate.py`) suites |
| `DEVLOG.md` | Full chronological engineering log (every optimization, dead-end, bug catch, and verification run) |

---

## License

MIT — see [LICENSE](LICENSE).
