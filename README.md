<p align="center">
  <img src="assets/silex-banner.png" alt="Silex: SM86 CUDA inference engine" width="100%" />
</p>

<h1 align="center">Silex</h1>

<p align="center">
  <strong>Muse-Glimmer-1.5-30B at 325 tok/s on two RTX 3090s, straight from the published NVFP4 weights.</strong><br/>
  A zero-dependency C++20 / CUDA inference engine with an OpenAI-compatible server. Also runs Qwen4-35B-A3B at 491 tok/s.
</p>

<p align="center">
  <a href="#whats-new">What's new</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#fidelity">Fidelity</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#configuration">Configuration</a>
</p>

<p align="center">
  <img src="assets/silex-glimmer-metrics.png" alt="Silex Muse-Glimmer headline metrics: 325 tok/s median coding on 2× 3090 lossless NVFP4, 18 coding tasks in 46.5 s, 941 tok/s at 8K prefill, 250 tok/s U4xS8 and 222 tok/s NVFP4 coding on 1× 3090, KL 3.0e-5 vs Hugging Face FP32, 928 tok/s 16-slot batching" width="100%" />
</p>

Silex is a from-scratch engine for two models on one GPU family: Muse-Glimmer-1.5-30B and Qwen4-35B-A3B on Ampere (SM86). It uses no cuBLAS, PyTorch, or NCCL, runs two cards over plain PCIe 3.0 without NVLink, and serves an OpenAI-compatible HTTP/SSE API.

- **Fast single stream.** Muse-Glimmer decodes at a 325 tok/s median (438 peak) across an 18-task coding suite on two 3090s and finishes it in 46.5 s, against 70.5 s for the earlier Strata INT4 reference on one card. In the [single-card comparison](#coding-throughput), one 3090 reached 250 tok/s in `U4xS8` mode and 222 tok/s with the published NVFP4 weights.
- **[Long prompts](#long-prompts-on-one-and-two-rtx-3090s).** A cold 32,768-token Muse-Glimmer prompt now prefills in 15.4 s on two 3090s and 24.6 s on one, down from 41.7 s and 63.8 s.
- **[Multi-turn chats](#conversation-reuse).** A follow-up to an 8,192-token chat reaches its first token in 84 to 97 ms on Qwen4 and 231 to 250 ms on Muse-Glimmer, even when the client edited the previous reply.
- **[FP16 prefill](#fp16-prefill-on-one-rtx-3090).** One 3090 processed an 8,192-token prompt at 941 tok/s, up from 784 tok/s with the original kernel.
- **The published weights, unconverted.** Silex computes directly on the Hugging Face NVFP4 safetensors. It loads in 4.5 to 6.8 s and matches the FP32 reference logits to a KL of 5.4e-6 on one card and 3.0e-5 on two.
- **Exact speculative decoding.** A native DFlash-2 drafter proposes a tree of up to 24 candidate tokens per step and one CUDA-graphed pass verifies it, greedy or sampled (0-KL vs. Silex's own target distribution).
- **Serving.** Ragged continuous batching up to 16 slots (928 tok/s aggregate in the engine-level test), streaming, and native tool calling.
- **Qwen4-35B-A3B, as before.** 458 to 491 tok/s on real coding work, 560 tok/s peak, 1,134 tok/s across 16 slots, 5.2K tok/s prefill, from GGUF or NVFP4+FP8 weights. See the [Qwen4 benchmarks](#qwen4-35b-a3b-benchmarks).

| | Muse-Glimmer-1.5-30B | Qwen4-35B-A3B |
|---|---|---|
| Weights | Hugging Face NVFP4 safetensors, read as published | GGUF (`UD-IQ4_XS`, `Q8_0`) or Hugging Face ModelOpt NVFP4+FP8 |
| Drafter | DFlash-2 assistant checkpoint, tree speculation | DFlash2 pack + Wide-64 suffix drafter |
| Daemon | `silex-glimmer-daemon` (`--gpus 1` or `2`) | `silex-daemon`, `silex-1gpu-daemon` |
| Coding, 2× RTX 3090 | 325 tok/s median, 438 peak | 458 to 491 tok/s, 560 peak |
| Coding, 1× RTX 3090 | 250 tok/s (U4xS8), 222 tok/s (lossless NVFP4) | 369 to 406 tok/s |
| Also | Tool calling, 16-slot batching | Tool calling, vision, 16-slot batching, `256K` paged KV |

## What's new

**2026-12-28: faster long prompts and multi-turn chats.** Decode speed is unchanged. These changes cut the wait before the first token.

<p align="center">
  <img src="assets/silex-glimmer-long-prefill.svg" alt="Median cold prefill of a 32,768-token Muse-Glimmer prompt: two RTX 3090s fell from 41.7 s to 15.4 s and one RTX 3090 from 63.8 s to 24.6 s." width="100%" />
</p>

| Change | Before | Now | Output |
|---|---:|---:|---|
| Cold 32,768-token Glimmer prompt, 2× RTX 3090 | 41.7 s | **15.4 s** (2.7×) | Small floating-point differences |
| Cold 32,768-token Glimmer prompt, 1× RTX 3090 | 63.8 s | **24.6 s** (2.6×) | Small floating-point differences |
| Edited follow-up in an 8,192-token Glimmer chat, 2× / 1× | 6.74 s / 9.36 s | **231 ms / 250 ms** | Byte-identical in the sampled coding test |
| Edited follow-up in an 8,192-token Qwen4 chat, 2× / 1× | 1.80 s / 1.72 s | **84 ms / 97 ms** | Identical arithmetic |
| Eight-turn Qwen4 chat, 2× / 1× | 8.61 s / 8.28 s | **1.99 s / 2.08 s** | 32/32 answers correct |

- **Conversation checkpoints.** Qwen4 and Glimmer reuse an earlier checkpoint when a client retries, edits a reply, strips reasoning or reformats a tool call. Unchanged Glimmer replies no longer miss the cache after speculative decoding. [Report](docs/conversation-prefill.md)
- **Tensor Core attention for prefill.** Glimmer's 39 sliding-window layers join the 13 global layers on FP16 Tensor Cores, and draft work outside the final 2,048-token window is skipped. [Report](docs/conversation-prefill.md#cold-glimmer-prefill)
- **Two-card AllReduce.** Prefill reductions now use both PCIe directions at once and overlap with compute. This cut a 32,768-token prefill by another 4.98 s with bit-identical logits, and raised two-card scaling over one card from 1.21× to 1.60×. [Report](docs/glimmer-allreduce.md)
- **Serving defaults.** The [example profiles](configs/llama-swap.example.yaml) enable all of the above and unload idle models after five minutes. Compiled-in defaults are unchanged, so a bare daemon launch behaves as before. See [recommended settings](#recommended-settings).

The Glimmer rows use hybrid weights (`SILEX_GLIMMER_NVFP4=11`) and are medians of five matched runs. The eight-turn chat is a single conversation per layout.

## Demo

<p align="center">
  <a href="assets/silex-glimmer-demo.mp4"><img src="assets/silex-glimmer-demo-preview.webp" alt="Silex live demo of Muse-Glimmer-1.5-30B on 2× RTX 3090 lossless NVFP4: 7-second real-time animated preview, click to watch the full 40s recording" width="100%" /></a>
</p>

[Play the recording](assets/silex-glimmer-demo.mp4). Unedited and in real time: **11,889 tokens in 38.7 s** on `2× RTX 3090` (lossless `NVFP4`, `medium` reasoning, greedy).

<details>
<summary><strong>Prompt and settings</strong></summary>

- **Prompt:** a self-contained single-file HTML5 Canvas 2D rigid-body physics sandbox with SAT collision and contact manifold clipping, an impulse solver with friction and restitution, interactive tools and scene presets, and a live HUD with a debug overlay.
- **Settings:** Muse-Glimmer-1.5-30B, lossless `NVFP4`, `64K` context, `reasoning_effort=medium`, greedy (`temperature=0`) with DFlash-2 tree speculation.
- **Result:** `11,889` tokens in `38.66 s`, sustained `310.3 tok/s`, `357 ms` TTFT, `64°C` GPU (`350 W` cap per card). A repeat of the same request again produced `11,889` tokens, at `310.9 tok/s` ([raw JSON](benchmarks/glimmer/single_stream_2026-12-20.json)).

</details>

<details>
<summary><strong>Qwen4-35B-A3B demo</strong></summary>

<p align="center">
  <a href="assets/silex-demo.mp4"><img src="assets/silex-demo-preview.webp" alt="Silex live demo of Qwen4-35B-A3B on 2× RTX 3090 NVFP4+FP8: 7-second real-time animated preview, click to watch the full 49s recording" width="100%" /></a>
</p>

[Play the recording](assets/silex-demo.mp4). Unedited and in real time: **20,677 tokens in 48.8 s** on `2× RTX 3090` (`NVFP4+FP8`, `medium` reasoning, `T=0.6`, 0-KL).

- **Prompt:** a thread-safe O(1) Python LRU cache with per-entry monotonic TTL, singleflight stampede protection (`get_or_load`), and a `unittest` suite (27/27 tests pass out of the box).
- **Settings:** `NVFP4+FP8`, `128K` context, `reasoning_effort=medium`, `T=0.6`, `top_p=0.95`, `min_p=0.05`, exact `0-KL` speculative decoding (vs. Silex's target distribution).
- **Result:** `20,677` tokens in `48.81 s`, sustained `424.9 tok/s` (peak `911 tok/s`), `142 ms` TTFT, `52°C` GPU (`300 W` cap).

</details>

## Quickstart

> [!NOTE]
> Needs one or two NVIDIA Ampere SM86 GPUs (`RTX 3090`, 24 GB VRAM each), CUDA Toolkit (`nvcc` 12.x / 13.x), `g++` with C++20 support, `make`, and Python 3.10+. For other CUDA architectures, override `ARCH=sm_89` / `sm_80` at build time. Muse-Glimmer needs only its two Hugging Face directories. The Qwen4 files are listed under *Qwen4 model files* below.

```bash
# 1. Run host-only C++20 & Python server unit tests (no GPU / no CUDA required!)
make test-cpu

# 2. Build all CUDA daemons (Qwen4 + Muse-Glimmer + Vision) and GPU test/benchmark binaries
make -j8 all
# Produces: build/silex-daemon, build/silex-1gpu-daemon, build/silex-glimmer-daemon, build/silex-glimmer-vision, and tests in build/
# (Or build only Muse-Glimmer with `make -j8 glimmer` / `make -j8 glimmer-tests`.)

# 3. Install Hugging Face tokenizer library for the OpenAI server
pip install tokenizers
```

### Serve Muse-Glimmer-1.5-30B

Download `Muse-Glimmer-1.5-30B-NVFP4` and its DFlash-2 assistant `Muse-Glimmer-1.5-30B-NVFP4-assistant` from Hugging Face, then point the server at the two directories. There is no conversion step, and `--tokenizer` defaults to `--trunk`.

```bash
# 2× RTX 3090: tensor-parallel across both cards, 64K context, 8 slots
python3 server/server.py \
  --arch glimmer \
  --daemon ./build/silex-glimmer-daemon \
  --trunk /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash2 /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpus 2 --max-seq 65536 --max-slots 8 \
  --model-id muse-glimmer-1.5-30b-nvfp4 \
  --host 127.0.0.1 --port 8091
```

Point any OpenAI client at `http://127.0.0.1:8091/v1`. The server answers `POST /v1/chat/completions` (streaming and non-streaming, including `image_url` multimodal inputs and `<atem:function_calls>` tool calling), `GET /v1/models`, and `GET /health`. Prefix/KV cache reuse across turns is enabled by default, and native zero-dependency CUDA Vision (`build/silex-glimmer-vision`, lazy-loaded on first image at `0 MiB` idle VRAM) auto-enables when the checkpoint contains `vision_config` (disable with `--no-vision`). Check `/health` for `"quant"` and `"dflash2"` to confirm what loaded.

#### Recommended settings

The daemon's compiled-in defaults keep the original prefill kernels. For chats and long prompts, set these before launching the server. The [example profiles](configs/llama-swap.example.yaml) already do.

```bash
# Muse-Glimmer on one or two cards: edit-tolerant chat cache, Tensor Core attention, draft skipping
export SILEX_PREFIX_CACHE=1 SILEX_GLIMMER_TURN_CACHE=1
export SILEX_GLIMMER_TC_PREFILL=1 SILEX_GLIMMER_TC_LOCAL_PREFILL=1 SILEX_GLIMMER_DF2_PREFILL_SKIP=1

# Two cards only: full-duplex, overlapped prefill AllReduce (bit-exact, +134 MiB VRAM per GPU)
export SILEX_GLIMMER_PREFILL_AR_PIPE=1 SILEX_GLIMMER_PREFILL_AR_OVERLAP=1

# Qwen4: one conversation checkpoint on slot 0
export SILEX_PREFIX_CACHE=1
```

The two Tensor Core attention switches can change floating-point reduction order. In 60 sampled coding comparisons every response matched the original kernels byte for byte. The cache and AllReduce switches do not change the arithmetic. Cached entries are shared by every caller of one daemon, so set `SILEX_PREFIX_CACHE=0` when sessions must not share state.

<details>
<summary><strong>Single RTX 3090 and weight modes</strong></summary>

The one-card profile is sized for `32K` context. Replace `--gpus 2 --max-seq 65536` with:

```bash
  --gpus 1 --gpu-id 0 --max-seq 32768 \
```

Single-GPU Glimmer with full NVFP4 weights uses FP16 Tensor Cores for global attention during prompt processing. Four query rows share each key/value tile. This uses about 2 MiB of extra scratch space on one GPU. The weight format, KV cache, sliding-window attention and decoding kernels stay the same.

Set `SILEX_GLIMMER_TC_PREFILL=0` to use the original global attention kernel or `1` to opt in on other Glimmer profiles. With the variable unset or empty, two-GPU, hybrid and U4xS8 runs keep the original global kernel. Local attention and draft prefill have [separate switches](#muse-glimmer-15-30b-variables).

`SILEX_GLIMMER_NVFP4` selects how the target weights run. The default keeps every projection in the published NVFP4 format. On one card the re-quantized `U4xS8` path is faster, because INT8 Tensor-Core throughput is twice the FP16 rate, at a measurable cost in fidelity and startup time:

| `SILEX_GLIMMER_NVFP4` | Weights | 1× 3090 coding, greedy | KL vs. HF FP32 | Load |
|---|---|---:|---:|---:|
| `31` *(default)* | Lossless NVFP4, FP16 Tensor Cores | 199.7 tok/s | 5.37e-6 | 4.5 s |
| `15` | Hybrid: NVFP4 except the MLP gate/up projections | 185.5 tok/s | 1.24e-2 | 14.8 s |
| `0` | U4xS8, re-quantized at startup, INT8 Tensor Cores | 234.5 tok/s | 4.87e-2 | 24.4 s |

Speeds are the cache-task rows of the [same-prompt runs](#muse-glimmer-15-30b-benchmarks). The hybrid mode did not pay for itself there, so pick between the first and last rows.

```bash
SILEX_GLIMMER_NVFP4=0 python3 server/server.py --arch glimmer --gpus 1 --gpu-id 0 --max-seq 32768 ...
```

On two cards both modes decode at about the same rate (324.9 vs. 329.0 tok/s median), so the lossless default costs nothing there.

</details>

### Serve Qwen4-35B-A3B

Serve on two GPUs with `128K` context and 16 slots, straight from a Hugging Face ModelOpt NVFP4+FP8 directory:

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

Point any OpenAI client at `http://127.0.0.1:8089/v1`.

With the two-GPU loop adapter loaded, reasoning requests use two passes by default. To use DFlash2 for a single coding request, send `"loop_passes": 1` alongside `"reasoning_effort": "medium"`. With reasoning off, the server already defaults to one pass. Check `/health` for `loop` and `dflash2` before relying on either feature.

<details>
<summary><strong>Single RTX 3090</strong></summary>

`64K` context on one card: `465 tok/s` C++ LRU, `369–406 tok/s` real coding, `5.2K tok/s` prefill, `802 tok/s` 16-slot decode.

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

</details>

<details>
<summary><strong>GGUF weights (UD-IQ4_XS, True Q8_0)</strong></summary>

Replace the `--trunk` line of either command and add `--ple`:

```bash
# UD-IQ4_XS
  --trunk "$MODELS_DIR/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" \
  --ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf" \

# True Q8_0 (2× RTX 3090, 64K context)
  --trunk "$MODELS_DIR/qwen4-35b-a3b-Q8_0-trunk40.gguf" \
  --ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf" \
  --max-seq 65536 \
```

An NVFP4 directory that omits the FP8 PLE shards `00001..00005` also needs `--ple "$MODELS_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf"`.

</details>

<details>
<summary><strong>Qwen4 model files</strong></summary>

Expected in `MODELS_DIR`:

| File | Required? | Purpose |
|---|---|---|
| `qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf` *(or `Q8_0-trunk40.gguf`, **or** HF ModelOpt `NVFP4+FP8` safetensors dir)* | **Yes** | 40-layer Qwen4-35B-A3B trunk weights (GGUF trunk **or** sharded Hugging Face ModelOpt NVFP4+FP8 directory with `model.safetensors.index.json`, auto-detected) |
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` *(or `Q8_0-00002-of-00002.gguf`)* | **GGUF only** *(optional for NVFP4)* | Host-resident `Q8_0` `per_layer_token_embd.weight` (`~20B` N-gram table, stays in system RAM via `mmap`). Full HF NVFP4+FP8 directories with `shard_0..127` FP8 PLE shards work without `--ple`. |
| `tokenizer.json` | **Yes** | Standard Hugging Face Qwen4 tokenizer file (from the model repo) |
| `dflash2-q4_0-sel4.pack` *(or `dflash2-qwen4-35b-a3b-q8.pack`)* | Recommended | DFlash2 speculative drafter pack |
| `Qwen4-35B-A3B-Loop.safetensors` | Optional | Native Looped `T=2` reasoning adapter (`strata_dual_coda_loop_v1`) |
| `qwen4-35b-a3b-cvec-nht.gguf` | Optional | Runtime refusal/behavior control vector |
| `mmproj-BF16.gguf` | Optional | Multimodal projector for `0 MiB` VRAM CPU Vision (requires `--vision-exe`) |

</details>

See [configs/llama-swap.example.yaml](configs/llama-swap.example.yaml) for a ready-to-adapt `llama-swap` configuration with the recommended settings and a five-minute idle unload (`ttl: 300`), and [configs/custom-profile.example.env](configs/custom-profile.example.env) for optional machine/workload tuning overrides.

### Conversation reuse

On one RTX 3090, an edited follow-up to an 8,192-token prompt reached its first token in **97 ms** for Qwen4 and **530 ms** for hybrid Glimmer (mask 11, U4S8 MSE) with checkpoint reuse alone. Stock Silex took 1,715 ms and 9,359 ms, respectively. These are medians of five matched chats. Glimmer reached **250 ms** with both Tensor Core attention switches and draft skipping. See [measurements, tradeoffs and reproduction steps](docs/conversation-prefill.md).

| Edited follow-up, 8,192-token chat | Stock | Checkpoint | Checkpoint + faster prefill | Both turns |
|---|---:|---:|---:|---:|
| Qwen4, 1× RTX 3090 | 1,715 ms | **97 ms** | n/a | 3.49 s to 1.89 s |
| Qwen4, 2× RTX 3090 | 1,801 ms | **84 ms** | n/a | 3.64 s to 1.94 s |
| Glimmer, 1× RTX 3090 | 9,359 ms | 530 ms | **250 ms** | 18.83 s to 5.64 s |
| Glimmer, 2× RTX 3090 | 6,741 ms | 356 ms | **231 ms** | 13.64 s to 5.04 s |

Times are client time to first token. *Both turns* is wall time including generation, stock against the fastest setting. With the [two-card AllReduce changes](docs/glimmer-allreduce.md#two-gpu-conversation-with-turn-cache) added, a separate three-run check cut the same two-card Glimmer conversation by a further 25% (5.02 s to 3.74 s). Over HTTP, two streamed Python edits finished 31 to 35% sooner on Qwen4 and 54 to 61% sooner on Glimmer, with byte-identical responses.

Set these environment variables on the daemon or its parent process before launch. Keep sending the full conversation. Silex compares the rendered token IDs and only reuses an exact prefix shorter than the new prompt. A hit saves prompt processing time. It does not expand the context limit. Entries live in one process and can be shared across requests with matching tokens. Disable reuse with `SILEX_PREFIX_CACHE=0` when requests must never share state.

- **Qwen4** uses `SILEX_PREFIX_CACHE=1` to keep one conversation on slot 0. It saves whole 128-token pages before the trailing two thinking tokens, plus recurrent and draft state. It saves no checkpoint for prompts shorter than 321 tokens. Images, two-pass loops and other slots bypass reuse. It can save one page less or decline a shortened match to keep the original prefill kernels. A different eligible prompt can replace the entry. The state tensors use about 63.1 MiB on one GPU or 31.7 MiB per GPU on two. DFlash-2 adds 10 MiB on the first rank.
- **Glimmer** already caches system prompts and completed histories. `SILEX_GLIMMER_TURN_CACHE=1` also saves the last complete prefill chunk up to the most recent end of turn. This can survive retries, changed assistant replies and tool calls. It also keeps speculative tokens after the native end-of-turn or end-of-sequence marker out of the saved reply. Each entry can use 78 MiB of local attention state plus 40 MiB of draft state, split across ranks. Keep space for the system, intermediate and final entries. Images bypass the cache.

Streaming and non-streaming completions report `usage.prompt_tokens_details.cached_tokens` for reused tokens and `timings.prefilled_tokens` for fresh tokens. The total prompt size includes both. These fields are absent if a stop string ends the request before the daemon sends its final counts. Daemon `DONE` records include slot release time in milliseconds and a cumulative `cache_evictions_total`. Active requests can reclaim cached pages. Cancelling a request skips saving the reply. Glimmer can still reuse completed input checkpoints.

## Benchmarks

### Muse-Glimmer-1.5-30B benchmarks

#### FP16 prefill on one RTX 3090

<p align="center">
  <img src="assets/silex-glimmer-prefill.svg" alt="At 8,192 prompt tokens, FP16 Tensor Cores processed 941.3 tok/s and the original kernel processed 784.2 tok/s. Both retrieved all six codes." width="100%" />
</p>

With full NVFP4 weights, FP16 global attention increased prefill throughput by **20.0%** and cut total request time by **1.74 s**. At 513 tokens, the difference was just 6 ms.

The [2026-12-23 measurements](benchmarks/glimmer/prefill_and_decode_2026-12-23.json) used `a80758b`, DFlash-2, one slot, a 32K context pool and greedy decoding. Each mode ran once per length with the same synthetic log and no prefix reuse. Timing starts at request submission and ends after generation. Both modes returned all six codes in order at both lengths.

An earlier instrumented prototype ran five pairs at 8,192 tokens with a 256K pool. Median throughput rose from 770.5 (769.2 to 774.0) to 916.9 (916.6 to 921.4) tok/s. All ten answers were exact.

#### Long prompts on one and two RTX 3090s

Median cold prefill in seconds with hybrid weights (`SILEX_GLIMMER_NVFP4=11`), caching off, five matched seeds per setting. Every configuration returned exact retrieval answers.

| GPUs | Prompt tokens | Original kernels | Tensor Core attention + draft skip | + AllReduce pipe and overlap | Speedup | Prompt tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 9.40 | **5.29** | n/a | 1.78× | 872 to 1,549 |
| 1 | 32,768 | 63.81 | **24.62** | n/a | 2.59× | 514 to 1,331 |
| 2 | 8,192 | 6.80 | 4.69 | **3.39** | 2.01× | 1,204 to 2,419 |
| 2 | 32,768 | 41.70 | 20.32 | **15.36** | 2.72× | 786 to 2,134 |

The second card used to add little to prefill. With Tensor Core attention on, 41% of a two-card 32,768-token run was spent inside the cross-card reduction. Silex now moves those payloads through both GPUs' copy engines in both PCIe directions at once and overlaps them with the next microbatch's compute. The reduction step is bit-identical to the original across 9.7M compared logits, and decode speed is unchanged. With full NVFP4 weights the same change cut a two-card 32,768-token prefill from 21.97 s to 17.85 s.

Details, ranges and reproduction steps are in the [attention report](docs/conversation-prefill.md#cold-glimmer-prefill) and the [AllReduce report](docs/glimmer-allreduce.md). Raw data: [`conversation_3090_2026-12-27.json`](benchmarks/conversation_3090_2026-12-27.json) and [`glimmer_allreduce_3090_2026-12-28.json`](benchmarks/glimmer_allreduce_3090_2026-12-28.json).

#### Coding throughput

<p align="center">
  <img src="assets/silex-glimmer-single-stream.svg" alt="Median greedy decode in tok/s on two RTX 3090s was 329.0 for U4xS8 and 324.9 for NVFP4. On one card, U4xS8 reached 250.3, NVFP4 221.8 and Strata IQ3_XXS 224.3. With sampling, NVFP4 reached 158.5 and Strata 24.4." width="100%" />
</p>

The [single-card comparison](benchmarks/glimmer/prefill_and_decode_2026-12-23.json) used identical prompt IDs across engines, low reasoning, a 32K context pool and a 350 W limit. Each profile ran 18 coding tasks once. Prefix reuse was disabled, and Silex used the original global prefill kernel. Wall time includes prompt processing and generation. Output lengths varied.

| One RTX 3090 | Sampling | Median decode | Wall time | Passed |
|---|---|---:|---:|---:|
| Silex U4xS8 | Greedy | 250.3 tok/s | 69.38 s | 16/18 |
| Silex NVFP4 | Greedy | 221.8 tok/s | 74.08 s | 16/18 |
| Strata GSQ-RCO IQ3_XXS | Greedy | 224.3 tok/s | 76.00 s | 17/18 |
| Silex NVFP4 | `T=0.6` | 158.5 tok/s | 96.52 s | 17/18 |
| Strata GSQ-RCO IQ3_XXS | `T=0.6` | 24.4 tok/s | 596.16 s | 16/18 |

At `T=0.6` and `top_p=0.95`, Silex kept DFlash-2 speculation active. The [tested Strata runner](https://github.com/alesha-pro/Strata/blob/bf172658fe448c9697a03ee63ec41270eeee2924/engine/src/glimmer15/runner/glimmer_runner.cu#L1384) switched to serial decoding. The timing gap includes that difference, so it cannot isolate the cost of the weight format. The sampled Strata run saved all answers before a software thermal flag during teardown. Other GPU activity varied during the separate greedy run.

<details>
<summary>Earlier 18-task suite on one and two RTX 3090s, including the Strata INT4 reference</summary>

**18-task coding suite.** 18 short single-turn coding tasks with executable graders, `low` reasoning, one request at a time, `350 W` per card. Wall time covers all 18 requests, including prefill and reasoning. Sampled rows use `T=0.6` with exact speculative decoding (0-KL vs. Silex's own target distribution).

| Profile | Sampling | Wall time | Median decode | Peak decode | Passed |
|---|---|---:|---:|---:|---:|
| **2× RTX 3090** · lossless NVFP4 *(default)* | greedy | **46.5 s** | **324.9** | 438.1 | 15/18 |
| **2× RTX 3090** · lossless NVFP4 *(default)* | `T=0.6` | 72.3 s | 201.8 | 352.8 | 16/18 |
| **2× RTX 3090** · U4xS8 | greedy | 53.9 s | 329.0 | **525.2** | 17/18 |
| **2× RTX 3090** · U4xS8 | `T=0.6` | 82.9 s | 248.2 | 411.3 | 15/18 |
| **1× RTX 3090** · U4xS8 | greedy | 65.2 s | 234.9 | 317.4 | 15/18 |
| **1× RTX 3090** · U4xS8 | `T=0.6` | 93.1 s | 175.4 | 265.6 | 16/18 |
| **1× RTX 3090** · lossless NVFP4 *(default)* | greedy | 85.3 s | 184.8 | 256.7 | 15/18 |
| **1× RTX 3090** · lossless NVFP4 *(default)* | `T=0.6` | 115.8 s | 140.2 | 220.3 | 15/18 |
| *Reference: Strata INT4 on 1× RTX 3090* | *greedy* | *70.5 s* | *225.7* | *261.5* | *16 to 17/18* |

Decode columns are tok/s. Each Silex row is a single run, and the Strata row is the median of five. Every profile also passed the suite's two-turn tool-calling check.

- **Two cards.** The lossless default finishes the suite 1.52× sooner than Strata does on one card. It beats the U4xS8 path on wall time at a near-identical decode rate because it generated fewer tokens (`13,115` vs. `15,940`).
- **One card.** U4xS8 is the fast path: 5 s ahead of Strata on wall time and 4% ahead on median decode. Lossless NVFP4 on one card trades about a fifth of that speed for exact weights and a 4.5 s load.
- **Scores.** With one run per row, 15 to 17 passes out of 18 is within run-to-run variation and does not rank the modes. The suite covers short single-turn tasks only.
- **Tuning.** The sampled rows and the one-card greedy rows predate the final tree-budget defaults, which measured 5 to 10% faster on one card in a four-task subset.

</details>

#### Same-prompt runs

One request at a time through the HTTP server on 2026-12-20, decode tok/s as reported by the server. Raw JSON is in [`benchmarks/glimmer/`](benchmarks/glimmer/single_stream_2026-12-20.json).

| Profile | Cache task, greedy<br/>(3-run mean) | Cache task, `T=0.6`<br/>(3-run mean) | Physics sandbox, greedy<br/>(1 run) |
|---|---:|---:|---:|
| **2× RTX 3090** · lossless NVFP4 *(default)* | **315.0** | **211.9** | **310.9** (`11,889` tok in `38.5 s`) |
| **1× RTX 3090** · U4xS8 | 234.5 | 189.4 | 247.4 (`13,953` tok in `56.6 s`) |
| **1× RTX 3090** · hybrid | 185.5 | 169.8 | 209.2 (`13,823` tok in `66.3 s`) |
| **1× RTX 3090** · lossless NVFP4 *(default)* | 199.7 | 129.7 | 203.6 (`13,509` tok in `66.7 s`) |

*Cache task* is a roughly 1.1K to 1.5K-token Python TTL + LRU cache implementation at `low` reasoning. *Physics sandbox* is the [demo](#demo) prompt at `medium` reasoning. Greedy runs repeated to within 1%. Sampled runs vary more, from 193 to 235 tok/s on two cards and from 101 to 159 tok/s on one card with lossless weights. Each quantization mode writes a different answer, so token counts differ between rows.

**Batching.** In the engine-level `test_glimmer_verify_suite` on two cards with lossless weights, 16 ragged slots decode at `928 tok/s` aggregate and stay bit-exact against each slot's standalone rollout.

### Qwen4-35B-A3B benchmarks

<p align="center">
  <img src="assets/silex-metrics.png" alt="Silex Qwen4 headline metrics: 491 tok/s real coding on 2× 3090, 560 tok/s peak code, 406 tok/s real coding on 1× 3090, 5.2K tok/s Tensor-Core prefill, 1,134 tok/s 16-slot batching" width="100%" />
</p>

The two-pass measurements below predate the [2026-12-16 loop correction](docs/architecture.md#two-pass-reasoning). The original engine reused one pass's state in the other and applied the adapter differently from the reference. Those historical speeds do not measure the corrected path or establish that the generated code worked.

Five-run averages at stock power limits (`370 W` / `350 W`) with compiled-in defaults, over PCIe 3.0 PHB with no NVLink and no CUDA P2P. Raw JSON is in [`benchmarks/dec11/`](benchmarks/dec11/) (all 4-bit profiles and all fidelity/verification runs stamped at clean commit `3b7f464`, `git_dirty=false`; `2× 3090 True Q8_0` throughput is from the earlier Dec 11 uncapped sweep on the same kernel path while its fidelity and long-context verification are stamped at `3b7f464`).

<p align="center">
  <img src="assets/silex-single-stream.svg" alt="Single-stream decode on the C++ coding prompt, tok/s: 2× 3090 NVFP4+FP8 560, 2× 3090 UD-IQ4_XS 559, 1× 3090 NVFP4+FP8 465, 1× 3090 UD-IQ4_XS 452, 2× 3090 True Q8_0 445, Strata on 1× 3090 322" width="100%" />
</p>

| Profile | Context | Real coding<br/>low / med / high | Peak code | Prefill | 16 slots |
|---|---|---:|---:|---:|---:|
| **2× RTX 3090** · NVFP4+FP8 | 128K | 458 / **491** / 489 | **560** | 4.3K to 4.6K | **1,134** |
| **2× RTX 3090** · UD-IQ4_XS | 128K | 446 / 465 / 468 | 559 | 4.4K to 4.6K | 1,107 |
| **2× RTX 3090** · True Q8_0 | 64K | 330 / 388 / 397 | 445 | 4.4K to 4.7K | 883 |
| **1× RTX 3090** · NVFP4+FP8 | 64K | 369 / 387 / 398 | 465 | 4.9K to 5.2K | 802 |
| **1× RTX 3090** · UD-IQ4_XS | 64K | 393 / 400 / 406 | 452 | **5.0K to 5.2K** | 793 |

All values are tok/s. *Real coding* is a 4K-token Python LRU-cache task at three reasoning efforts, sampled at `T=0.6` with exact speculative decoding (0-KL vs. Silex's own target distribution). *Peak code* is the 512-token C++ LRU-cache prompt (`strata_code_cpp_512`). *Prefill* is HTTP ingest of `1K–16K` fresh prompt tokens. *16 slots* is greedy aggregate decode across 16 concurrent requests.

<details>
<summary><strong>All workloads and gates</strong></summary>

All shootout and aggregate rows below are **5-run unseeded averages** with compiled-in hardware-neutral defaults (`SILEX_EP_G1_WT=100`, `SILEX_DF2_VOCAB=65536`, `SILEX_MOE_HW16=1`; raw JSON archived in [`benchmarks/dec11/`](benchmarks/dec11/)) on a single unified server per profile (`128K/16` on `2× 3090` 4-bit profiles; `64K/16` on `1× 3090` and `2× 3090 True Q8_0`). Raw `T=1` decode is a 10-prompt mean via `verify_m1_parity.py`, and HTTP prefill is a 3-rep mean (`1K–16K` fresh prompt tokens):

| Workload / Gate | `2× RTX 3090` `NVFP4+FP8` (`128K/16`) | `2× RTX 3090` `UD-IQ4_XS` (`128K/16`) | `1× RTX 3090` `NVFP4+FP8` (`64K/16`) | `1× RTX 3090` `UD-IQ4_XS` (`64K/16`) | `2× RTX 3090` `True Q8_0` (`64K/16`) |
|---|---|---|---|---|---|
| **Raw `T=1` CUDA Graph Decode** *(10-prompt mean)* | **`187.2 tok/s`** | **`189.3 tok/s`** | **`204.1 tok/s`** | **`205.8 tok/s`** | **`165.1 tok/s`** |
| **HTTP Prefill (`pp1K / 2K / 4K / 8K / 16K`)** | **`4,379 / 4,324 / 4,519 / 4,570 / 4,575`** | **`4,415 / 4,431 / 4,545 / 4,620 / 4,623`** | **`5,065 / 4,925 / 5,102 / 5,159 / 5,125`** | **`5,162 / 4,979 / 5,156 / 5,216 / 5,191`** | **`4,361 / 4,689 / 4,629 / 4,653 / 4,658`** |
| **Real Coding — `low` (`T=0.6`, LRU `4K`, 5-run)** | **`457.7`** (`454.7` w, **`480.6`** pk) | **`446.0`** (`442.5` w, **`487.9`** pk) | **`369.3`** (`367.2` w, **`391.6`** pk) | **`393.1`** (`390.4` w, **`425.2`** pk) | **`329.5`** (`327.8` w, **`343.9`** pk) |
| **Real Coding — `medium` (`T=0.6`, LRU `4K`, 5-run)** | **`491.2`** (`487.5` w, **`497.4`** pk) | **`464.8`** (`461.5` w, **`487.3`** pk) | **`387.3`** (`385.0` w, **`408.2`** pk) | **`399.8`** (`397.2` w, **`414.6`** pk) | **`387.9`** (`385.4` w, **`406.2`** pk) |
| **Real Coding — `high` (`T=0.6`, LRU `4K`, 5-run)** | **`489.3`** (`485.6` w, **`495.5`** pk) | **`468.4`** (`465.1` w, **`479.6`** pk) | **`398.1`** (`395.6` w, **`408.1`** pk) | **`406.3`** (`403.7` w, **`415.3`** pk) | **`397.2`** (`394.6` w, **`407.9`** pk) |
| **Real Coding — `medium` Looped `T=2` (`T=0.6`, 5-run)** | **`121.2 tok/s`** (`120.6` w) | **`119.4 tok/s`** (`117.8` w) | *`T=1` only* | *`T=1` only* | **`108.9 tok/s`** (`108.3` w) |
| **C++ LRU Code (`strata_code_cpp_512`, 5-run)** | **`560.2`** (`530.8` w, **`588.9`** pk) | **`559.3`** (`530.3` w, **`583.7`** pk) | **`464.5`** (`442.5` w, **`484.2`** pk) | **`451.6`** (`431.8` w, **`465.4`** pk) | **`445.4`** (`425.0` w, **`456.5`** pk) |
| **Thinking Math (`think_math_512`, 5-run)** | **`559.0`** (`532.6` w, **`586.9`** pk) | **`549.4`** (`522.0` w, **`568.4`** pk) | **`452.1`** (`432.4` w, **`463.7`** pk) | **`458.6`** (`439.1` w, **`473.7`** pk) | **`458.7`** (`438.1` w, **`467.4`** pk) |
| **Sampled Prose / Python (`T=0.6`, 5-run)** | **`329.6`** / **`515.2 tok/s`** | **`305.6`** / **`496.0 tok/s`** | **`265.0`** / **`426.3 tok/s`** | **`254.8`** / **`417.4 tok/s`** | **`253.6`** / **`405.9 tok/s`** |
| **Wide-64 Copy-Edit (`code_copyedit_wide64`, 5-run)** | **`831.2`** (`633.2` w, **`850.9`** pk) | **`799.1`** (`612.0` w, **`844.2`** pk) | **`709.7`** (`559.9` w, **`715.1`** pk) | **`686.0`** (`550.4` w, **`700.0`** pk) | **`738.0`** (`565.1` w, **`750.7`** pk) |
| **8-Concurrent Greedy (`B=8`, 5-run)** | **`924.8`** (`799.9` w, `115.6/u`) | **`920.9`** (`798.0` w, `115.1/u`) | **`678.0`** (`601.0` w, `84.8/u`) | **`673.8`** (`599.3` w, `84.2/u`) | **`708.5`** (`628.8` w, `88.6/u`) |
| **8-Concurrent Sampled (`B=8`, 5-run)** | **`898.6`** (`766.1` w, `112.3/u`) | **`895.1`** (`765.2` w, `111.9/u`) | **`666.5`** (`585.8` w, `83.3/u`) | **`662.1`** (`582.6` w, `82.8/u`) | **`676.8`** (`594.7` w, `84.6/u`) |
| **16-Concurrent Greedy (`B=16`, 5-run)** | **`1,133.8`** (`959.4` w, `70.9/u`) | **`1,107.1`** (`940.6` w, `69.2/u`) | **`801.8`** (`699.8` w, `50.1/u`) | **`792.6`** (`695.3` w, `49.5/u`) | **`882.5`** (`765.9` w, `55.2/u`) |
| **16-Concurrent Sampled (`B=16`, 5-run)** | **`1,119.8`** (`930.8` w, `70.0/u`) | **`1,095.1`** (`914.9` w, `68.4/u`) | **`791.6`** (`683.3` w, `49.5/u`) | **`781.7`** (`677.8` w, `48.9/u`) | **`847.5`** (`726.8` w, `53.0/u`) |
| **Free VRAM @ Target Context + DFlash2** | **`2.21 / 2.81 GiB`** (`212` sh) | `1.88 / 2.19 GiB` (`180` sh) | **`1.67 GiB`** (`GPU 0` idle) | `1.05 GiB` (`GPU 0` idle) | `0.81 / 3.08 GiB` |
| **Fidelity vs `llama.cpp Q8_0` (48-Ckpt)** | `42/48` (`87.5%`), KL `0.1058` (max `0.57`) | `44/48` (`91.7%`), KL `0.1168` (max `0.87`) | `42/48` (`87.5%`), KL `0.1205` (max `0.59`) | `44/48` (`91.7%`), KL `0.1257` (max `0.91`) | `45/48` (`93.8%`), KL `0.0620` (max `0.41`) |

</details>

<details>
<summary><strong>Full 16-prompt shootout</strong></summary>

From `tests/bench_shootout.py`, including real coding at `low` / `medium` / `high`. Reporting **every prompt** in the suite without omission (5-run unseeded means archived in [`benchmarks/dec11/`](benchmarks/dec11/)):

| Prompt (`300–512` tok; `real_coding` = Python LRU `4,096` tok) | `Strata 1×` | `Silex 1× NVFP4` | `Silex 1× IQ4` | `Silex 2× NVFP4` (`128K`) | `Silex 2× IQ4` (`128K`) | `Silex 2× Q8` (`64K`) |
|---|---:|---:|---:|---:|---:|---:|
| `prose_greedy_400` | `211.0` | **`223.2`** | `220.0` | **`276.5`** | `274.9` | `233.8` |
| `prose_stoch_400` *(`T=0.6`)* | `203.5` | **`265.0`** | `254.8` | **`329.6`** | `305.6` | `253.6` |
| `fresh_code_py_512` | `287.6` | **`401.4`** | `381.9` | **`521.0`** | `471.6` | `404.6` |
| `fresh_code_cpp_512` | `252.5` | **`309.4`** | `308.8` | `368.2` | **`371.0`** | `300.9` |
| `fresh_code_stoch_512` *(`T=0.6`)* | `296.4` | **`426.3`** | `417.4` | **`515.2`** | `496.0` | `405.9` |
| `think_math_512` | `361.7` | `452.1` | **`458.6`** | **`559.0`** | `549.4` | `458.7` |
| `think_math_hard_512` | `310.4` | **`452.5`** | `424.6` | **`503.4`** | `497.7` | `422.8` |
| `code_copyedit_wide64` | `473.5` | **`709.7`** | `686.0` | **`831.2`** | `799.1` | `738.0` |
| `strata_code_py_512` | `316.6` | `393.9` | **`394.6`** | `482.6` | **`489.3`** | `408.6` |
| `strata_code_cpp_512` | `321.6` | **`464.5`** | `451.6` | **`560.2`** | `559.3` | `445.4` |
| `strata_math_think_512` | `364.1` | **`424.1`** | `423.7` | **`531.2`** | `511.1` | `475.5` |
| **`real_coding_low_samp_t1`** *(LRU `low`, `4K`)* | — | `369.3` | **`393.1`** | **`457.7`** | `446.0` | `329.5` |
| **`real_coding_med_samp_t1`** *(LRU `med`, `4K`)* | — | `387.3` | **`399.8`** | **`491.2`** | `464.8` | `387.9` |
| **`real_coding_high_samp_t1`** *(LRU `high`, `4K`)* | — | `398.1` | **`406.3`** | **`489.3`** | `468.4` | `397.2` |
| `looped_t2_think_256` *(greedy, Looped `T=2`)* | — | *N/A* | *N/A* | **`125.6`** | `120.3` | `111.1` |
| **`real_coding_med_samp_t2`** *(LRU `med`, `T=2`)* | — | *N/A* | *N/A* | **`121.2`** | `119.4` | `108.9` |

On greedy head-to-head prompts, both `1× 3090` Silex profiles beat `1× 3090` Strata on **9 of 9** prompts (`+4.3%` to `+49.9%`).

</details>

<details>
<summary><strong>Concurrent scaling at B = 1, 8, 16</strong></summary>

256 tokens per request, 5-run averages. Measured via [`tests/bench_aggregate.py`](tests/bench_aggregate.py) (`--repeats 5`, unseeded) against `/v1/chat/completions` with distinct coding/systems prompts. `B = 1` runs DFlash2 + Wide-64 Suffix speculative decoding; `B = 2..16` runs lazy-captured per-`B` CUDA-Graphed ragged continuous batching (both greedy `T=0.0` and sampled with exact per-slot `inv_temp` and deterministic top-512 sparse Lightning Indexer parity past `2,048` tokens):

| Silex Profile (Context / Slots) | `B = 1` Greedy (`spec`) | `B = 8` Greedy Dec / Wall (`per-user`) | `B = 8` Sampled Dec / Wall (`per-user`) | `B = 16` Greedy Dec / Wall (`per-user`) | `B = 16` Sampled Dec / Wall (`per-user`) | Free VRAM |
|---|---:|---:|---:|---:|---:|---|
| **`2× RTX 3090` `NVFP4+FP8`** (`128K` / `16` slots) | **`643.9`** (`576.8` w) | **`924.8`** / `799.9` (`115.6`) | **`898.6`** / `766.1` (`112.3`) | **`1,133.8`** / `959.4` (`70.9`) | **`1,119.8`** / `930.8` (`70.0`) | **`2.21 / 2.81 GiB`** |
| **`2× RTX 3090` `UD-IQ4_XS`** (`128K` / `16` slots) | **`499.4`** (`453.8` w) | **`920.9`** / `798.0` (`115.1`) | **`895.1`** / `765.2` (`111.9`) | **`1,107.1`** / `940.6` (`69.2`) | **`1,095.1`** / `914.9` (`68.4`) | `1.88 / 2.19 GiB` |
| **`2× RTX 3090` `True Q8_0`** (`64K` / `16` slots) | **`528.8`** (`481.5` w) | **`708.5`** / `628.8` (`88.6`) | **`676.8`** / `594.7` (`84.6`) | **`882.5`** / `765.9` (`55.2`) | **`847.5`** / `726.8` (`53.0`) | `0.81 / 3.08 GiB` |
| **`1× RTX 3090` `NVFP4+FP8`** (`GPU 1`, `64K` / `16` slots) | **`491.0`** (`446.7` w) | **`678.0`** / `601.0` (`84.8`) | **`666.5`** / `585.8` (`83.3`) | **`801.8`** / `699.8` (`50.1`) | **`791.6`** / `683.3` (`49.5`) | **`1.67 GiB`** (`GPU 0` idle) |
| **`1× RTX 3090` `UD-IQ4_XS`** (`GPU 1`, `64K` / `16` slots) | **`507.1`** (`461.6` w) | **`673.8`** / `599.3` (`84.2`) | **`662.1`** / `582.6` (`82.8`) | **`792.6`** / `695.3` (`49.5`) | **`781.7`** / `677.8` (`48.9`) | `1.05 GiB` (`GPU 0` idle) |

*KV pool reservation & scheduling:* `--max-seq` sets the shared paged KV pool capacity across all concurrent slots (`128`-token pages). `server/server.py` defaults `max_tokens` to `4096` and checks both physically free KV pages and active requests' remaining reservations (`daemon_common.hpp`), with bounded head-of-line bypass (`kMaxHolBypasses = 4`). Invalid/oversized prompts fail fast with **HTTP `400`**; unrecoverable KV exhaustion fails cleanly with **HTTP `503`** rather than writing past page bounds.

</details>

<details>
<summary><strong>Test bed and methodology</strong></summary>

Dual RTX 3090 workstation over PCIe 3.0 PHB (no NVLink / no CUDA P2P) with automatic startup bad-VRAM slab quarantine, stock power limits (`370 W` / `350 W`) with `--cool-below 72` thermal pacing (zero thermal throttle). All runs use compiled-in hardware-neutral defaults (`SILEX_EP_G1_WT=100`, `SILEX_DF2_VOCAB=65536` with exact fallback to full `248,320`, online-EMA `OPTK` — see [`configs/custom-profile.example.env`](configs/custom-profile.example.env)).

</details>

#### Speed against hardware cost

<p align="center">
  <a href="assets/cost-vs-speed-silex-overlay.png"><img src="assets/cost-vs-speed-silex-overlay.png" alt="Silex on Qwen4-35B-A3B: decode speed vs hardware cost" width="640" /></a>
</p>

*Base chart by [@vinrambone](https://x.com/vinrambone). On the 512-token C++ LRU-cache coding prompt (`strata_code_cpp_512`), Silex reaches **`560 tok/s`** on `2× 3090 NVFP4+FP8`, **`559 tok/s`** on `2× 3090 UD-IQ4_XS`, **`465 tok/s`** on `1× 3090 NVFP4+FP8`, **`452 tok/s`** on `1× 3090 UD-IQ4_XS`, and **`445 tok/s`** on `2× 3090 True Q8_0` (spanning **`275–831 tok/s`** across the full 16-prompt suite).*

## Fidelity

### Muse-Glimmer-1.5-30B fidelity

Silex runs the NVFP4 weights as published, so the comparison is against the official Hugging Face implementation in FP32 loading the same checkpoint. [`tests/verify_glimmer_hf_parity.py`](tests/verify_glimmer_hf_parity.py) compares the full `202,048`-entry next-token logits on a fixed prompt:

| Mode | Top-5 order | Top-10 | `rel_l2` | KL(HF ‖ Silex) | Load |
|---|---:|---:|---:|---:|---:|
| **1× RTX 3090** · lossless NVFP4 *(default)* | **5/5** | **10/10** | **0.002213** | **5.37e-6** | **4.5 s** |
| **2× RTX 3090** · lossless NVFP4 *(default)* | **5/5** | **10/10** | 0.005021 | 2.97e-5 | 6.8 s |
| *Reference: Hugging Face `torch.bfloat16` vs. FP32* | *5/5* | *10/10* | *0.009652* | *6.89e-5* | |
| **1× RTX 3090** · hybrid (`SILEX_GLIMMER_NVFP4=15`) | 1/5 | 10/10 | 0.052426 | 1.24e-2 | 14.8 s |
| **1× RTX 3090** · U4xS8 (`SILEX_GLIMMER_NVFP4=0`) | 1/5 | 9/10 | 0.114081 | 4.87e-2 | 24.4 s |

Both lossless rows sit closer to the FP32 reference than the same model run in `torch.bfloat16`. "Lossless" describes the weights: no projection is re-quantized. Activations still pass through FP16 Tensor-Core kernels with FP32 accumulation, and the two-card path adds an 8-bit cross-GPU AllReduce, which accounts for the gap between the first two rows. This is one prompt at one position, so it checks the kernels rather than measuring fidelity over a corpus.

- **Kernel tests.** `test_glimmer_nvfp4` matches an FP32 reference to `rel_l2 = 5.8e-8`, and in `test_glimmer_parity` a 16-token verify pass matches single-step decoding `16/16` on one and two cards.
- **Batching.** In `test_glimmer_verify_suite`, ragged batches of 8 and 16 slots reproduce each slot's standalone greedy rollout exactly (`136/136` and `272/272` tokens).
- **Sampling.** Multi-branch stochastic tree verification keeps the output distribution unchanged. A 200,000-trial Monte Carlo unit test in `make test-cpu` measures `TVD = 0.00104` and `KL = 3.71e-6` against the target distribution, inside the test's `TVD < 0.005` bound.

Build these with `make -j8 glimmer-tests`. The tests that load the model take its paths from `SILEX_GLIMMER_MODEL` and `SILEX_GLIMMER_DRAFT`.

### Qwen4-35B-A3B fidelity

Compared apples-to-apples against **`llama.cpp Q8_0`** (`sim-llamacpp-q8-nospec`) over 48 teacher-forced top-20 logprob checkpoints (Python code, math, systems prose, JSON) and 10 greedy rollouts, using `verify_m1_parity.py` with `prefill` ingest and compiled-in defaults (all five profiles stamped at clean commit `3b7f464`, `git_dirty=false`). Compared against `llama.cpp Q8_0`, Silex's 4-bit profiles achieve higher top-1 agreement than `llama.cpp UD-IQ4_XS` (`87.5–91.7%` vs `83.3%`) with slightly higher mean KL (`0.1058–0.1257` vs `0.1003`); same-quant comparisons against `llama.cpp UD-IQ4_XS` and `SILEX_DENSE_Q41=0` opt-out A/B numbers are included below. Raw JSON is in [`benchmarks/dec11/`](benchmarks/dec11/) and [`benchmarks/fidelity_q41_off_*.json`](benchmarks/).

| Profile | Top-1 vs `llama.cpp Q8_0` | Mean KL | Median KL | Max KL | Greedy rollouts<br/>exact (char sim) |
|---|---:|---:|---:|---:|---:|
| **2× RTX 3090** · True Q8_0 | **45/48 (93.8%)** | **0.0620** | **0.0242** | **0.4067** | 4/10 (0.7654) |
| **2× RTX 3090** · UD-IQ4_XS *(default `Q41=21`)* | 44/48 (91.7%) | 0.1168 | 0.0579 | 0.8740 | 4/10 (0.6533) |
| **1× RTX 3090** · UD-IQ4_XS *(default `Q41=21`)* | 44/48 (91.7%) | 0.1257 | 0.0558 | 0.9085 | 4/10 (0.6916) |
| **2× RTX 3090** · NVFP4+FP8 *(default `Q41=21`)* | 42/48 (87.5%) | 0.1058 | 0.0544 | 0.5728 | 4/10 (0.6688) |
| **1× RTX 3090** · NVFP4+FP8 *(default `Q41=21`)* | 42/48 (87.5%) | 0.1205 | 0.0522 | 0.5945 | 4/10 (0.6838) |
| *Reference: `llama.cpp UD-IQ4_XS` vs `Q8_0`* | *40/48 (83.3%)* | *0.1003* | *0.0416* | | *4/10 (0.8258)* |

*Same-quant comparison vs `llama.cpp UD-IQ4_XS` (`sim-llamacpp-iq4xs-nospec`, same JSONs):* `2× UD-IQ4_XS` = `43/48 (89.6%)`, KL `0.1175` (med `0.0382`, max `1.5948`), greedy `6/10` (`0.7254`); `1× UD-IQ4_XS` = `44/48 (91.7%)`, KL `0.0948` (med `0.0270`, max `0.7571`), greedy `5/10` (`0.7025`).

<details>
<summary><strong>Precision-cut A/B isolation: SILEX_DENSE_Q41=21 (default) vs 0 (pure Q8_0 dense)</strong></summary>

Default 4-bit profiles quantize `gdn_in`, `qsa_qkv_idx`, and `shexp_gu` to GPU MSE-optimal `Q4_1` MMA TC (`SILEX_DENSE_Q41=21`) for `+3.2%` to `+10.2%` raw `T=1` throughput while keeping `ssm_out` and `attn_out` in `Q8_0`. Opting out via `SILEX_DENSE_Q41=0` (`benchmarks/fidelity_q41_off_*.json`, commit `3b7f464`) isolates its exact fidelity cost against `llama.cpp Q8_0`:

| Profile | Default (`Q41=21`) Raw `T=1` / Top-1 / Mean KL | Opt-out (`Q41=0`) Raw `T=1` / Top-1 / Mean KL | Delta (`Q41=21` vs `0`) |
|---|---|---|---|
| **2× 3090 UD-IQ4_XS** | `189.3 tok/s` · `44/48 (91.7%)` · KL `0.1168` | `182.0 tok/s` · `44/48 (91.7%)` · KL `0.1091` | `+4.0%` `T=1` · `+0.0077` KL |
| **1× 3090 UD-IQ4_XS** | `205.8 tok/s` · `44/48 (91.7%)` · KL `0.1257` | `186.8 tok/s` · `45/48 (93.8%)` · KL `0.0963` | `+10.2%` `T=1` · `+0.0294` KL |
| **2× 3090 NVFP4+FP8** | `187.2 tok/s` · `42/48 (87.5%)` · KL `0.1058` | `181.2 tok/s` · `43/48 (89.6%)` · KL `0.1179` | `+3.3%` `T=1` · `-0.0121` KL |
| **1× 3090 NVFP4+FP8** | `204.1 tok/s` · `42/48 (87.5%)` · KL `0.1205` | `185.7 tok/s` · `44/48 (91.7%)` · KL `0.1060` | `+9.9%` `T=1` · `+0.0145` KL |

</details>

<details>
<summary><strong>Long-context, sparse-attention, and direct GPU kernel verification (2K to 256K tokens)</strong></summary>

All logs below are stamped at clean commit `3b7f464` (`git_dirty=0`):

- **Direct GPU Kernel Verification ([`benchmarks/gpu_kernel_verify.txt`](benchmarks/gpu_kernel_verify.txt)):** **7/7 PASS** on RTX 3090 (`sm_86`):
  - **Chunkwise WY TF32 GDN vs FP32 recurrent GDN (`2K / 8K / 32K` tok):** `state_rel_l2 = 0.000456 / 0.000460 / 0.000460` (`cos = 0.9999999`), `out_rel_l2 = 0.000534 / 0.000537 / 0.000536` (`cos = 0.9999999`) — TF32 operand rounding saturates immediately with zero unbounded drift from `2K` to `32K`.
  - **NVFP4 GPU kernels vs FP64 CPU reference:** `hw16` Gate+Up `<= 0.500 qstep`, `HW16` Down `max_abs = 4.9e-5`, INT8 TC prefill Gate+Up `4.2e-5` / Down `2.4e-5`.
  - **`MatQ4_1_MMA` Tensor-Core GEMM:** `splitk` verify vs prefill `max_diff = 5e-6`, cosine vs FP32 reference `0.9985`.
  - **Sampler & Top-512 radix selector:** global `sum_exp` `1.29e-7` rel err vs FP64 CPU; `0 / 522,240` top-512 prefill/ragged/decode mismatches (`149,255` on negative control).
- **Real-Engine Sparse Parity & Layer Bisect ([`benchmarks/real_sparse_parity.txt`](benchmarks/real_sparse_parity.txt), [`benchmarks/layer_bisect.txt`](benchmarks/layer_bisect.txt)):** **9/9 configs PASS** (including `2× NVFP4` and `1× NVFP4`); deterministic top-512 radix selection matches CPU `512/512` across every check.
- **20-Prompt Cross-Ingest Anchor KL Sweep (`2.5K–2.7K` tok, [`benchmarks/longctx_kl_sweep.txt`](benchmarks/longctx_kl_sweep.txt)):** **9/9 configs PASS** against the enforced gate budget (`Top-1 >= 85%`, `mean KL <= 0.30`, `mean JS <= 0.06`), measuring `85.0%–100.0%` Top-1, `0.098–0.190` mean KL, and `0.023–0.043` mean JS across `2× Q8_0`, `2× UD-IQ4_XS`, `1× UD-IQ4_XS`, `2× NVFP4`, and `1× NVFP4`.
- **Graphed Speculative Verify (`T=6`) vs `T=1` Step (Sparse QSA Active, `2.6K` & `8K`, 24 tokens/profile, [`benchmarks/verify_vs_step_longctx.txt`](benchmarks/verify_vs_step_longctx.txt)):**
  - `1× NVFP4+FP8`: **`24/24` (`100.0%`)** Top-1, `mean KL(v||t1) = 0.0040` (`max 0.021`).
  - `1× UD-IQ4_XS`: **`24/24` (`100.0%`)** Top-1, `mean KL(v||t1) = 0.0055` (`max 0.035`).
  - `2× NVFP4+FP8`: **`21/24` (`87.5%`)** Top-1, `mean KL(v||t1) = 0.0145` (`max 0.089`).
  - `2× UD-IQ4_XS`: **`23/24` (`95.8%`)** Top-1, `mean KL(v||t1) = 0.0201` (`max 0.287`).
  - `2× True Q8_0`: **`22/24` (`91.7%`)** Top-1, `mean KL(v||t1) = 0.0203` (`max 0.172`).
- **Context-Length Scaling Scan (`2.6K → 32K`, 1 prompt per length across all 5 profiles = 20 rows, [`benchmarks/length_scan.txt`](benchmarks/length_scan.txt)):** `L39` cosine remains in `0.904–0.973` with `17/20` Top-1 matches (`4/4` on `2× Q8_0`, `2× NVFP4`, and `1× NVFP4`; `3/4` on `1× UD-IQ4_XS`; `2/4` on `2× UD-IQ4_XS`, with `KL = 0.13–0.83`).
- **Needle-in-a-Haystack Recall ([`benchmarks/needle_recall.txt`](benchmarks/needle_recall.txt)):** Passes **`3/3` @ `64K`**, **`3/3` @ `128K`**, and **`3/3` @ `256K`** (`245K` tokens, 10%/50%/90% depth) on **both** `2× 3090 UD-IQ4_XS` (`4.05K–4.50K tok/s` prefill) and `2× 3090 NVFP4+FP8` (`4.01K–4.43K tok/s` prefill, `227–238 tok/s` decode at `245K`).

</details>

<details>
<summary><strong>Numerical trade-offs and path-dependence contract</strong></summary>

- **Path dependence:** Output depends on ingest path (`chunked TC prefill` vs `step_token`), speculative verify batch size (`T=2..8` vs `T=1`, where `2× 3090` uses `FP16` batched PHB AllReduce for `T >= 2` unless `SILEX_F32_ALLREDUCE=1`), and concurrent batch composition (`ragged B=2..16` vs single-stream) due to TF32/INT8 Tensor-Core arithmetic and parallel FP32 reduction order. Exact measured cross-path KL/Top-1 budgets are tracked in `benchmarks/longctx_kl_sweep.txt` and `benchmarks/verify_vs_step_longctx.txt`.
- **Native `MatQ6_K_SOA` `lm_head` & `Q4_1` dense projections (`SILEX_DENSE_Q41=21` on 4-bit profiles):** Keeps `ssm_out` and `attn_out` in `Q8_0` (`True Q8_0` keeps all dense layers in `Q8_0`); opt out via `SILEX_NO_Q6K=1` or `SILEX_DENSE_Q41=0` (A/B measured above).
- **Fused `atomicAdd` MoE Down (4-bit profiles):** Saves `-0.156 ms/step` with non-deterministic FP32 reduction order; `True Q8_0` uses deterministic reduction (`seed=42` bit-exact).
- **Exact `0-KL` Stochastic Speculative Sampling (`temperature > 0`):** Exact `0-KL` **vs. Silex's own target verify distribution** via Leviathan/Chen rejection sampling (plus opt-in Sun et al. Block Verification via `SILEX_BLOCK_VERIFY=1`) over merged top-256 sharded logits with exact global `sum_exp` (`1.29e-7` relative error vs FP64 CPU), missing-mass shortlist certification + automatic full-vocab fallback, and strict stop-at-first-peak online-EMA `OPTK` (`TV = 0.00423` over 250K Monte Carlo trials).

</details>

## How it works

```mermaid
flowchart LR
    client["OpenAI client"] --> server["server.py<br/>HTTP/SSE, tokenizer, tools"]
    server --> daemon["silex-daemon<br/>scheduler, 16 slots, paged KV"]
    daemon --> gpus["GPU 0 ⇄ GPU 1<br/>PCIe doorbell AllReduce, 6.5 µs"]
    subgraph step["Decode step"]
        direction LR
        draft["Draft<br/>DFlash2 + Wide-64 suffix"] --> verify["Verify<br/>CUDA-graphed, T = 2..8"]
        verify --> accept["Accept<br/>exact rejection sampling"]
    end
    daemon --> step
```

1. **PCIe doorbell AllReduce.** Lock-free cross-GPU sync in `6.5 µs` over plain PCIe, against roughly `50–80 µs` for NCCL.
2. **Hand-written SM86 kernels.** Tensor-Core prefill and packed SOA decode kernels that reach `85–93%` of GDDR6X bandwidth.
3. **Exact speculative decoding.** A small drafter proposes tokens, whole-model CUDA Graphs verify them, and rejection sampling keeps the output distribution unchanged.
4. **Hardened serving.** Continuous batching, a `256K` paged KV cache, tools and vision, and clean HTTP `400` / `503` failures.

The full kernel-level write-up of the Qwen4 engine is in [`docs/architecture.md`](docs/architecture.md).

**The Muse-Glimmer engine** lives in `src/glimmer/` and shares the scheduler, sampler, and server with the Qwen4 path. Its differences:

1. **NVFP4 in place.** Scale-premultiplied 142-TFLOPS FP16 Tensor-Core kernels (`mma.m16n8k16.f16` with per-`K=64` FP32 flush, `SILEX_NVFP4_F16ACC=1` default) consume the published 4-bit weights directly, which is why startup takes seconds and prefill reaches `70–83 TFLOPS`. `SILEX_GLIMMER_NVFP4=0` swaps in INT8 Tensor-Core kernels over weights re-quantized at load.
2. **Tensor parallelism on two cards.** Each GPU holds half of every MLP and half of the `202,048`-entry vocabulary. A fused 8-bit AllReduce over the same PCIe doorbell joins them inside the verify kernels. Prefill can instead send the same 8-bit payloads through both copy engines in full duplex and overlap them with compute ([report](docs/glimmer-allreduce.md)).
3. **Tree speculation.** The 5-layer DFlash-2 assistant drafts a 15-token block, expanded into a calibrated tree of up to 24 nodes (16 on one card). One CUDA-graphed pass scores the whole tree. Greedy decoding keeps the longest verified branch, and sampling runs exact multi-branch rejection sampling over it.
4. **Hybrid attention state & Prefix/KV cache reuse.** 39 of the 52 layers use a 2,048-token sliding window held in ring buffers, while the 13 global layers use a refcounted CoW paged KV cache. Complete system prefixes (at the first `<|eot|>`) and multi-turn histories are snapshotted automatically across global pages, 39 SWA rings, and 5 DFlash-2 KV rings for `23–35×` faster multi-turn TTFT with exact `16/16` greedy parity.
5. **Zero-dependency native Vision.** `silex-glimmer-vision` decodes PNG/JPEG/BMP/GIF via vendored `stb_image.h`, applies exact Lanczos-3 `smart_resize`, and runs the 50-layer mixed-precision ViT (`MXFP8` + `W4A16 NVFP4`, FP32 residual stream) + adapter + projection directly from shard 5 (`1.62 GiB` lazy-loaded on first image, `~50–65 ms/image`, closer to HF FP32 than HF `torch.bfloat16`).

<details>
<summary><strong>Repository layout</strong></summary>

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
| `src/glimmer/*` | Muse-Glimmer-1.5-30B-NVFP4 SM86 engine, lossless NVFP4 FP16-MMA & U4xS8 INT8-TC kernels, refcounted prefix/KV cache reuse, native DFlash-2 tree drafter, zero-dep 50L ViT (`silex-glimmer-vision`), and `silex-glimmer-daemon` (`1×` and `2× RTX 3090`) |
| `server/server.py`, `server/glimmer_chat.py`, `server/tokenizer_loader.py` | OpenAI HTTP/SSE server (Qwen4 & Muse-Glimmer chat templates, streaming tools, multi-turn tools, multi-image SVE1, `CANCEL`, `/health` 503) |
| `configs/` | Portable `llama-swap.example.yaml` and optional machine/workload profile (`custom-profile.example.env`) |
| `benchmarks/` | Muse-Glimmer prefill, coding and same-prompt runs (`glimmer/`) and Qwen4 raw JSON benchmark outputs (`dec11/`: 5-run sweeps across all 5 profiles — `*_t1_fidelity.json`, `*_prefill.json`, `*_shootout.json`, `*_agg_*.json`), `SILEX_DENSE_Q41=0` A/B fidelity JSONs (`fidelity_q41_off_*.json`), direct GPU kernel verify (`gpu_kernel_verify.txt`), sparse parity & layer bisect, 20-prompt KL sweep, 5-profile `verify-vs-step` & `length-scan`, and `64K`/`128K`/`256K` needle recall (`needle_recall.txt`) |
| `tests/` | Host C++20 & Python unit tests (`make test-cpu`, CI workflow in `.github/workflows/ci.yml`), GPU kernel verify (`test_gpu_sampler_verify.cu`), 20 frozen 2.5K–2.7K prompt fixtures (`tests/fixtures/`), `make verify-sparse`, `make verify-kl-sweep`, live GPU hardening (`verify_gpu_hardening.py`), Muse-Glimmer kernel, parity, batching, and HTTP tests (`test_glimmer_*`, `verify_glimmer_hf_parity.py`), fidelity (`verify_m1_parity.py`), shootout (`bench_shootout.py`), concurrent aggregate (`bench_aggregate.py`), and [conversation and streamed edit benchmarks](docs/conversation-prefill.md) |

</details>

## Configuration

All compiled-in defaults are hardware- and language-neutral and need no tuning.

### Muse-Glimmer-1.5-30B variables

The defaults give lossless NVFP4 and exact tree speculation. The one you are most likely to change is `SILEX_GLIMMER_NVFP4` on a single card. The prefill and turn-cache switches below default to off in the binary and are turned on by the [recommended settings](#recommended-settings).

| Variable | Default | Scope / Purpose |
|---|---|---|
| `SILEX_GLIMMER_NVFP4` | `31` (`all`) | Bitmask of target projections using lossless NVFP4 FP16-MMA (`31`/`all` = full lossless NVFP4, `15`/`hybrid` = NVFP4 except MLP gate/up, `0`/`u4s8` = re-quantized U4xS8 INT8-TC) |
| `SILEX_GLIMMER_TC_PREFILL` | Auto | Use FP16 Tensor Cores for global prefill on one GPU with full NVFP4. Set `0` for the original kernel or `1` to opt in on other Glimmer profiles. |
| `SILEX_GLIMMER_TC_LOCAL_PREFILL` | `0` | Use FP16 Tensor Cores for the 39 sliding-window layers during prefill. Floating-point reduction order can change. |
| `SILEX_GLIMMER_DF2_PREFILL_SKIP` | `0` | Skip draft work for chunks outside the 2,048-token windows needed by the final prompt and each checkpoint. |
| `SILEX_GLIMMER_TURN_CACHE` | `0` | Retain a fallback before the assistant reply when the prefix cache is enabled. |
| `SILEX_GLIMMER_PREFILL_AR_PIPE` | `0` | `1` uses pipelined Copy-Engine DMA for TP=2 prefill AllReduce (bit-exact Q8, full-duplex PCIe). See [AllReduce report](docs/glimmer-allreduce.md). |
| `SILEX_GLIMMER_PREFILL_AR_OVERLAP` | `0` | `1` overlaps TP=2 prefill AllReduce with compute via causal microbatch ping-pong (`1,024`-token macro-chunks, unsplit global attention, bit-exact Q8, `+134 MiB/GPU`). |
| `SILEX_GLIMMER_PREFILL_AR_MODE` | *(inherits `SILEX_AR_MODE`)* | Prefill-only TP=2 AllReduce format (`q8`, `q6`, or `q6_16`), keeping decode on `SILEX_AR_MODE`. |
| `SILEX_NVFP4_F16ACC` | `1` | `1` uses scale-premultiplied 142-TFLOPS `mma.m16n8k16.f16` with per-`K=64` FP32 flush (`+18–27%` faster prefill, `KL=5.37e-6`); `0` uses `mma.f32` |
| `SILEX_PREFIX_CACHE` | `1` | `1` enables cross-turn & system-prompt Prefix/KV cache reuse (`SILEX_PREFIX_CACHE_SLOTS` defaults to `8` on TP=2, `4` on TP=1); `0` disables |
| `SILEX_AR_MODE` | `2` (`q8`) | TP=2 PHB AllReduce mode (`2`/`q8` default symmetric Q8, `4`/`q6` or `5`/`q6_16` opt-in higher-speed Q6, `0`/`f32`, `1`/`f16`) |
| `SILEX_TREE_SPEC` | `1` | `1` enables calibrated greedy tree speculation (`T <= 24` on TP=2, `T <= 16` on TP=1); `0` uses linear drafting |
| `SILEX_STOCH_TREE` | `1` | `1` enables exact `0-KL` multi-branch stochastic tree speculation when `temperature > 0` (`SILEX_STOCH_TREE_T` = `20`/`16`, `SILEX_STOCH_TREE_BRANCH` = `3`) |
| `SILEX_DF2_U3_LM` | `1` | `1` uses a 3-bit MSE shadow LM head in the DFlash-2 drafter only (target verification stays full 4-bit NVFP4) |
| `SILEX_ADAPTIVE_K` | `1` | `1` enables Bayesian adaptive verify size for greedy speculation (automatically disabled for `temperature > 0` to preserve exact `0-KL`) |
| *Internal debug knobs* | *auto* | `SILEX_TREE_MAX_T`, `SILEX_TREE_BETA`, `SILEX_TREE_MIN_P`, `SILEX_STOCH_Q_SCALE`, `SILEX_DF2_AR_MODE`, `SILEX_DF2_LM_MULT`, `SILEX_DF2_SOFTCAP`, `SILEX_GLIMMER_TAP_SHIFT`, `SILEX_AK_CAL`, `SILEX_VER_M` |

### Qwen4-35B-A3B variables

The three you are most likely to change:

| Variable | Default | Purpose |
|---|---|---|
| `SILEX_EP_G1_WT` | `100` | Balance work between two unequal GPUs (`100` is a symmetric 50/50 split) |
| `SILEX_EP_RESERVE_GB` | `13.5` | VRAM held back per GPU (`16.0` for `256K` KV) |
| `SILEX_DF2_VOCAB` | `65536` | Drafter vocabulary slice (`0` always uses the full vocabulary, best for heavy CJK or multilingual work) |

<details>
<summary><strong>All Qwen4 and server environment variables</strong></summary>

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
| `SILEX_PREFIX_CACHE` | `0` | Enable [one Qwen4 conversation checkpoint](#conversation-reuse). `SILEX_PREFIX_CACHE_SLOTS=0` disables it. A positive slot count still stores one entry. |
| `SILEX_DETERMINISTIC_MOE` | `0` | Set to `1` for a fixed reduction order in short 4-bit MoE batches. The Qwen4 prefix parity tests use this setting to control cold-run variation. |
| `SILEX_MOE_HW16` | `1` | Toggle `512`-thread `hw16` Gate+Up & fused atomic `HW16` MoE Down kernels (`IQ4_XS`/`Q4_K` & `NVFP4`) |
| `SILEX_F32_ROUTER` | `0` | `0` = uniform `Q8_0` MoE router across all `T`; `1` = uniform `F32` MoE router across all `T` |
| `SILEX_F32_ALLREDUCE` | `0` | `0` = fast `FP16` batched PHB AllReduce (`T >= 2`); `1` = opt-in `FP32` batched PHB AllReduce (`T <= 1024`) |
| `SILEX_VRAM_GUARD` | `1` | `0` disables startup bad-VRAM slab quarantine & post-alloc arena check (useful on shared/multi-tenant GPUs) |
| `SILEX_ALLOW_UNVERIFIED_VRAM` | `0` | `1` bypasses fail-fast abort if VRAM bit errors persist after bad-slab quarantine |
| `SILEX_API_KEY` | *unset* | Optional Bearer API key required on `/v1/models` and `/v1/chat/completions` (same as `--api-key`) |
| `SILEX_ALLOW_LOCAL_IMAGE_PATHS` | `0` | `1` allows local filesystem paths in `image_url` (default allows `data:` base64 URIs only; optionally restrict via `SILEX_LOCAL_IMAGE_ROOT`) |
| `SILEX_TOKENIZER` / `SILEX_VISION_EXE` | *unset* | Optional env fallbacks for `--tokenizer` and `--vision-exe` in `server/server.py` |

</details>

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
