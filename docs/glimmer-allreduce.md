# Glimmer TP=2 Prefill AllReduce on Two RTX 3090s

On two RTX 3090s connected over PCIe without NVLink (GPU 0 on PCIe 3.0 x8, GPU 1 on PCIe 3.0 x16, PHB topology, peer access unavailable), Silex's previous two-card trace spent **8.36 s (41.0%)** of a 32,768-token cold prefill inside AllReduce (**1.257 ms/call** across 6,656 reductions).

Implementing all three proposed improvements and benchmarking them across matched guarded runs produced:

1. **Pipelined Copy-Engine DMA Q8 (`SILEX_GLIMMER_PREFILL_AR_PIPE=1`)** cut standalone `T=512` AllReduce latency from **1.262 ms to 0.834 ms/call** (**1.51×**, beating the `< 0.95 ms` target by 12%), **bit-exact** to stock Q8. End-to-end 32,768-token hybrid prefill dropped from **20.34 s to 18.14 s** (**−10.8%**, **−2.19 s**).
2. **Compute–Communication Overlap (`SILEX_GLIMMER_PREFILL_AR_OVERLAP=1`)** with `1,024`-token (`2 × 512`) causal microbatch ping-pong and unsplit global attention cut 32,768-token hybrid prefill to **15.36 s** (**−24.5%**, **1.32×**, **−4.98 s**) and 8,192-token prefill from **4.70 s to 3.39 s** (**−27.9%**, **1.39×**), still **100% bit-exact** to stock Q8 (`0.0` KL across 9.7M logits under both Tensor Core and scalar attention). Two-card scaling over single-card hybrid prefill (`24.62 s` at 32K, `5.29 s` at 8K) rose from **1.21× → 1.60×** at 32K and **1.13× → 1.56×** at 8K.
3. **Prefill-only Q6 (`SILEX_GLIMMER_PREFILL_AR_MODE=q6` / `q6_16`)** saved an extra `0.94 s` without overlap (`18.14 → 17.21 s` for per-32 `q6`, mean KL `0.0108`, `47/48` top-1), but **with overlap enabled**, per-16 `q6_16` (`15.16 s`, mean KL `0.0068`, `48/48` top-1) saved only **200 ms (1.3%)** over bit-exact Q8 overlap (`15.36 s`).

**Recommendation:** enable `SILEX_GLIMMER_PREFILL_AR_PIPE=1` and `SILEX_GLIMMER_PREFILL_AR_OVERLAP=1` for two-GPU RTX 3090 Glimmer serving, and keep default **Q8** (`SILEX_GLIMMER_PREFILL_AR_MODE=q8`). Decode speed and parity are unchanged (`89.6–89.9 tok/s` T=1, `15.7 ms/step` T=16 verify). All switches remain opt-in and default to off.

[Choose a setting](#choose-a-setting) | [Why Copy Engines beat SM zero-copy](#why-copy-engines-beat-sm-zero-copy) | [Hybrid 5-seed results](#hybrid-nvfp411-cold-prefill-5-seeds) | [Full NVFP4 3-seed results](#full-nvfp431-cold-prefill-3-seeds) | [Turn-cache chat](#two-gpu-conversation-with-turn-cache) | [Fidelity and decode parity](#fidelity-and-decode-parity) | [Reproduce](#reproduce)

## Choose a setting

| Workload | Environment variables | Effect and cost |
| --- | --- | --- |
| 2-GPU Glimmer, lowest VRAM overhead | `SILEX_GLIMMER_PREFILL_AR_PIPE=1` | Full-duplex Copy-Engine DMA Q8 prefill AllReduce. Bit-exact Q8 (`0` KL). `+8 MiB/GPU` VRAM, `+30.7 MiB` pinned host RAM. |
| 2-GPU Glimmer, fastest bit-exact prefill **(recommended)** | `SILEX_GLIMMER_PREFILL_AR_PIPE=1` `SILEX_GLIMMER_PREFILL_AR_OVERLAP=1` | Adds `1,024`-token (`2 × 512`) causal microbatch ping-pong with unsplit global attention. Bit-exact Q8 (`0` KL). `+134 MiB/GPU` VRAM, `+30.7 MiB` pinned host RAM. |
| 2-GPU Glimmer, prefill-only Q6 experiment | `SILEX_GLIMMER_PREFILL_AR_MODE=q6_16` (or `q6`) | Compresses prefill AllReduce payload by 22% (`q6_16`) or 28% (`q6`) while keeping decode on `SILEX_AR_MODE` (default Q8). Lossy (`0.0068–0.0108` mean KL); only `1.3%` faster than bit-exact Q8 once overlap is on. |

All three options apply only to TP=2 prefill. Decode (`T=1`), speculative verify (`T=2..24`), and ragged decode graphs continue to use Silex's existing low-latency SM zero-copy path unchanged.

## Why Copy Engines beat SM zero-copy

Raw PCIe microbenchmarks on unRaptor (`bench_glimmer_ar_lab`, 3.834 MB = one `T=512` Q8 payload) showed that both RTX 3090s have dual hardware Copy Engines (`asyncEngineCount=2`) capable of simultaneous full-duplex D2H + H2D transfers:

- **GPU 0 (PCIe 3.0 x8):** D2H `0.588 ms` (`6.52 GB/s`), H2D `0.644 ms` (`5.95 GB/s`), **bidirectional `0.688 ms`** (`11.14 GB/s` aggregate, **1.79×** speedup over sequential sum).
- **GPU 1 (PCIe 3.0 x16):** D2H `0.295 ms` (`12.99 GB/s`), H2D `0.321 ms` (`11.95 GB/s`), **bidirectional `0.343 ms`** (`22.35 GB/s` aggregate, **1.80×** speedup).

Pipelining zero-copy loads/stores inside SMs topped out at `1.088 ms/call` due to SM/L2 PCIe MSHR sharing and `__threadfence_system()` stalls. Separating pack, D2H, H2D, and unpack across four high-priority streams (`ar_pack_s`, `ar_tx_s`, `ar_rx_s`, `ar_unpack_s`) with staged hardware Copy-Engine transfers achieved **0.834 ms/call** bit-exact Q8 and kept SMs free for concurrent GEMMs:

| Standalone kernel (TP=2) | `T=512` ms/call | `T=512` speedup | `T=256` ms/call | Bit-exact vs stock Q8 |
| --- | ---: | ---: | ---: | --- |
| Stock SM zero-copy Q8 (`indep_q8<8>`) | 1.262 | 1.00× | 0.632 | Reference |
| Pipelined SM zero-copy Q8 (8+8 CTAs, `S=16`) | 1.088 | 1.16× | 0.558 | Yes |
| Stock SM zero-copy Q6-g32 (`mcta_q6<4>`) | 0.905 | 1.39× | 0.458 | No (Q6 per-32) |
| **CE-DMA Q8 (`S=8` / `S=4`, shipped #1)** | **0.834** | **1.51×** | **0.446** | **Yes** |
| CE-DMA Q6-g16 (`S=6` / `S=4`) | 0.661 | 1.91× | 0.358 | No (Q6 per-16) |
| CE-DMA Q6-g32 (`S=6` / `S=4`) | 0.658 | 1.92× | 0.363 | No (Q6 per-32) |

In a synthetic overlap probe (`T=256` CE-DMA Q8 `S=4` concurrent with GEMM compute), adding the full AllReduce added only **+0.071 ms** to both `0.460 ms` and `0.916 ms` compute kernels (~84% hidden).

Three implementation choices turned that microbenchmark into a 5-second end-to-end win at 32K:

- **Unsplit global attention (13/52 layers).** Splitting global attention into two microbatches doubled long-context KV cache reads at 32K (`+1.55 s`). Running `qkv_gate + qk_prep` per microbatch, executing global attention once over the full chunk, and then splitting `o_proj` and `MLP` back into ping-pong microbatches eliminated the KV-read tax completely.
- **1,024-token (`2 × 512`) macro-chunks.** Splitting a 512-token chunk into `2 × 256` halved L2 weight reuse (`+27.7 ms / 512 tok`). Using `1,024`-token macro-chunks whenever `n - off >= 1024` (and clamping to `<= 512` on remainders and prefix/turn checkpoints) keeps each microbatch at 512 tokens while preserving 100% bit-exactness across partial lengths (`513..544`).
- **Overlapped pack/unpack CTA cap (`12` blocks).** Capping high-priority `pack`/`unpack` launches to 12 CTAs during overlap avoids preempting SMs from concurrent `comp_stream` GEMMs.

## Hybrid NVFP4=11 cold prefill (5 seeds)

Medians and full ranges across **5 rotated guarded seeds** (`510, 520, 530, 540, 550`), caching disabled, `SILEX_GLIMMER_NVFP4=11`, `SILEX_U4S8_MSE=1`, `SILEX_GLIMMER_TC_PREFILL=1`, `SILEX_GLIMMER_TC_LOCAL_PREFILL=1`, `SILEX_GLIMMER_DF2_PREFILL_SKIP=1`, DFlash-2 loaded, `--max-seq 131072 --max-slots 8`. Every configuration processed identical prompts and passed **100/100** exact retrieval checks with **100/100** identical output token hashes vs stock Q8.

| Tokens | Stock Q8 (baseline) | Pipe Q8 (#1) | Pipe Q6 (#1+#3) | **Overlap Q8 (#1+#2)** | Overlap Q6-g16 | Overlap Q8 tok/s (speedup) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 513 | 300.0 ms (299.1–300.4) | 264.6 ms (263.7–264.7) | 250.4 ms (250.1–250.7) | **226.6 ms** (225.0–228.5) | 222.8 ms (221.4–224.3) | **2,264 tok/s (1.32×)** |
| 2,183 | 1,258.1 ms (1,254.8–1,259.0) | 1,109.8 ms (1,107.2–1,113.5) | 1,050.8 ms (1,049.5–1,051.8) | **946.3 ms** (934.6–947.9) | 930.1 ms (926.5–932.8) | **2,307 tok/s (1.33×)** |
| 8,192 | 4,700.1 ms (4,688.5–4,704.2) | 4,134.4 ms (4,121.9–4,138.3) | 3,910.2 ms (3,906.0–3,915.9) | **3,386.7 ms** (3,359.6–3,391.8) | 3,325.7 ms (3,322.6–3,328.6) | **2,419 tok/s (1.39×)** |
| 32,768 | 20,337.8 ms (20,304.9–20,366.9) | 18,143.6 ms (18,127.9–18,148.4) | 17,208.0 ms (17,188.4–17,234.5) | **15,359.1 ms** (15,282.9–15,377.0) | 15,159.2 ms (15,141.5–15,173.5) | **2,134 tok/s (1.32×)** |

Compared against the `8.36 s` AllReduce trace at 32,768 tokens, `overlap_q8` removes **4.98 s** (**~60%** of exposed AllReduce time, reducing effective per-call overhead from `1.257 ms` to `~0.51 ms`). Compared against original stock scalar TP=2 prefill (`41.70 s` in [conversation-prefill.md](conversation-prefill.md)), total 32K prefill speedup is now **2.72×**.

## Full NVFP4=31 cold prefill (3 seeds)

Medians and full ranges across **3 rotated guarded seeds** (`510, 520, 530`), `SILEX_GLIMMER_NVFP4=31`, `SILEX_U4S8_MSE=0`, `--max-seq 65536 --max-slots 4` (increased from 32,768 so a 32,768-token prompt has room to decode). All **36/36** retrieval answers were exact and matched stock Q8 output token hashes.

| Tokens | Stock Q8 (baseline) | Pipe Q8 (#1) | **Overlap Q8 (#1+#2)** | Overlap Q8 tok/s (speedup) |
| ---: | ---: | ---: | ---: | ---: |
| 513 | 326.8 ms (325.4–327.3) | 298.4 ms (297.7–298.5) | **261.9 ms** (261.9–263.1) | **1,959 tok/s (1.25×)** |
| 2,183 | 1,367.2 ms (1,367.0–1,370.7) | 1,258.0 ms (1,254.9–1,261.5) | **1,119.4 ms** (1,112.1–1,127.5) | **1,950 tok/s (1.22×)** |
| 8,192 | 5,086.0 ms (5,085.6–5,100.9) | 4,664.0 ms (4,658.7–4,672.6) | **4,028.2 ms** (4,018.4–4,042.4) | **2,034 tok/s (1.26×)** |
| 32,768 | 21,967.1 ms (21,953.8–21,967.8) | 20,214.5 ms (20,213.8–20,230.1) | **17,853.8 ms** (17,819.9–17,887.8) | **1,835 tok/s (1.23×)** |

## Two-GPU conversation with turn cache

Medians of 3 repeats (`seed=810`, `8,192` tokens, hybrid `NVFP4=11`) with `SILEX_PREFIX_CACHE=1`, `SILEX_GLIMMER_TURN_CACHE=1`, TC global + local, and DF2 prefill skip enabled. All **24/24** answers were exact and **12/12** paired prompts/outputs matched token-for-token.

| Case | Setting | Turn 1 prefill ms | Turn 2 prefill ms (reused) | Both turns wall s |
| --- | --- | ---: | ---: | ---: |
| Edited reply (`rewrite`) | Stock Q8 | 4,727.0 (4,714.7–4,728.1) | 228.4 (227.5–229.2) · 7,866 | 5.02 (5.01–5.03) |
| Edited reply (`rewrite`) | **Overlap Q8** | **3,492.7** (3,479.4–3,499.4) | **189.8** (188.8–191.0) · 7,866 | **3.74** (3.74–3.76) |
| Unedited reply (`follow`) | Stock Q8 | 4,729.2 (4,716.7–4,730.6) | 45.9 (45.8–47.7) · 8,194 | 4.84 (4.84–4.85) |
| Unedited reply (`follow`) | **Overlap Q8** | **3,492.6** (3,487.7–3,500.8) | 48.2 (48.2–49.0) · 8,194 | **3.61** (3.61–3.62) |

On a tiny unedited follow-up (`25` fresh tokens after `8,194` cached), Copy-Engine event chaining adds `+2.3 ms` (`45.9 → 48.2 ms`), while Turn 1 saves `1,237 ms` (`−25.4%` across both turns). On the edited follow-up (`353` fresh tokens), Turn 2 drops `16.9%` (`228.4 → 189.8 ms`) and both turns drop `25.5%` (`5.02 → 3.74 s`).

## Fidelity and decode parity

Whole-vocab fidelity was measured on the final binary over three held-out fixtures (`real_cpp_2560`, `real_prose_2563`, `real_python_2601` re-encoded to `2,318`, `2,146`, and `2,427` Glimmer tokens × 16 forced steps = **48 positions × 202,048 logits = 9.7M logits**), plus a 13-length partial/split boundary sweep (`1, 17, 64, 127, 128, 129, 255, 256, 383, 511, 512, 513, 1024`):

| Candidate vs Reference | Attention | Exact logits | Top-1 match | Mean KL (nats) | Max KL (nats) | Max |Δlogit| |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `pipe_q8` vs `stock_q8` | TC=1 | **48/48** (13/13 bounds) | **48/48** | **0.0** | **0.0** | **0.0** |
| `overlap_q8` vs `stock_q8` | TC=1 | **48/48** (13/13 bounds) | **48/48** | **0.0** | **0.0** | **0.0** |
| `overlap_q8` vs `stock_q8` | TC=0 (scalar) | **48/48** | **48/48** | **0.0** | **0.0** | **0.0** |
| `pipe_q6` & `overlap_q6` vs `stock_q6` | TC=1 | **48/48** | **48/48** | **0.0** | **0.0** | **0.0** |
| `overlap_q6_16` vs `pipe_q6_16` | TC=1 | **48/48** | **48/48** | **0.0** | **0.0** | **0.0** |
| `q6` (per-32) vs `stock_q8` | TC=1 | 0/48 | 47/48 | 0.01079 | 0.11059 | 7.253 |
| `q6_16` (per-16) vs `stock_q8` | TC=1 | 0/48 | 48/48 | 0.00682 | 0.06439 | 5.043 |

Decode parity and verification suites on TP=2 (`test_glimmer_parity`, `test_glimmer_verify_suite`, `test_conversation_http.py`):

- **Decode speed & parity (`test_glimmer_parity`):** Hybrid `stock_q8` = `89.92 tok/s` T=1 (`11.12 ms/tok`), `15.68 ms/step` T=16 verify (`16/16` exact); `pipe_q8` = `89.70 tok/s`, `15.74 ms/step` (`16/16`); `overlap_q8` = `89.57 tok/s`, `15.74 ms/step` (`16/16`), identical 32-token generated sequence, `pp2048` `1,137.3 → 804.5 ms` (`2,546 tok/s`), `513 vs 512+decode` and `2049 vs 2048+decode` MATCH on both Hybrid and Full NVFP4 (`75.92 tok/s` T=1, `17.39 ms/step` T=16).
- **Prefix/turn cache, ragged batching, stochastic DFlash-2 (`test_glimmer_verify_suite` with `overlap_q8 + turn_cache`):** `prefix` PASS (`SysHit=2200`, `MultiTurnHit=2370`, exact match across `202,048` logits after edit, `8192` retry/change/full/discard/ragged-DF2 PASS); `ragged B=8` PASS (`126/136`, `7/8` exact, `12.65 ms/step`, `632.6 tok/s` agg); `stoch T=0.7` PASS (`183.84 tok/s`, `3.75 tok/step`).
- **Live HTTP suite (`test_conversation_http.py` with `overlap_q8 + turn_cache`):** **10/10 PASS** (JSON + SSE, `3,101` exact replay, `2,753` edited fallback, `193` changed document, `0` changed system, early stop, `1,190/1,595` reasoning stripped, `1,484/1,886` reordered tool arguments).

## Measurement conditions

- Raw data: [glimmer_allreduce_3090_2026-12-28.json](../benchmarks/glimmer_allreduce_3090_2026-12-28.json) · Interactive chart: [glimmer-allreduce-3090.html](glimmer-allreduce-3090.html).
- All 36 guarded launches ran inside disposable SM86 CUDA 13.0.88 containers on unRaptor with both RTX 3090s at their fixed power limits (`350 W` GPU 0, `260 W` GPU 1) and resident allocations untouched.
- Across all 36 accepted launches (`160/160` exact answers), the host GPU monitor collected **3,614 samples** (`flags=0`, peak temperatures `59.4 °C` GPU 0 / `63.2 °C` GPU 1). Twelve attempts that tripped a transient 1–2 sample GPU 0 `sw_thermal_slowdown` flag (at `47–52 °C`, typically on daemon exit) were excluded and cleanly re-run; split `513/2183/8192` + `32768` batches were used to limit sustained heat while preserving identical seeds and prompt SHA-256 hashes. Four initial `nv31` 32K attempts failed fast because `--max-seq 32768` leaves no room for generation and were re-run cleanly at `--max-seq 65536`.

## Reproduce

```sh
make -j4 build/silex-glimmer-daemon build/test_glimmer_parity build/test_glimmer_verify_suite
make test-cpu

export SILEX_GLIMMER_NVFP4=11 SILEX_U4S8_MSE=1
export SILEX_GLIMMER_TC_PREFILL=1 SILEX_GLIMMER_TC_LOCAL_PREFILL=1 SILEX_GLIMMER_DF2_PREFILL_SKIP=1
export SILEX_GLIMMER_PREFILL_AR_PIPE=1 SILEX_GLIMMER_PREFILL_AR_OVERLAP=1
export SILEX_GLIMMER_PREFILL_AR_MODE=q8

python3 tests/bench_conversation.py --arch glimmer \
  --tokenizer "$G" --case cold --lengths 513 2183 8192 32768 --seed 510 --repeats 1 -- \
  build/silex-glimmer-daemon --gpus 2 --trunk "$G" --dflash2 "$D" --max-seq 131072 --max-slots 8
```
