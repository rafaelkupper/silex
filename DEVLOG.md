# Silex (`silex-sm86-3090`) Engineering & Experiment Log

A chronological, unfiltered engineering notebook documenting the clean-room C++20/CUDA SM86 inference engine for **Qwen4-35B-A3B** on Dual RTX 3090 (dual-3090 Linux workstation, PCIe 3.0 PHB without NVLink/P2P). Every hypothesis, benchmark, hardware anomaly, failure, root-cause diagnosis, and architectural decision is recorded here as it happens.

---

## Hardware & Baseline Context

- **Test Rig:** Dual RTX 3090 Linux workstation (Unraid host + CUDA container, 128 GiB host RAM, no NVLink / no CUDA P2P — GPUs communicate over PCIe PHB root complex via mapped pinned host RAM).
  - **GPU 0:** Colorful RTX 3090 (24 GiB GDDR6X, 300 W cap)
  - **GPU 1:** MSI RTX 3090 (24 GiB GDDR6X, 260 W cap)
- **Model:** `Qwen4-35B-A3B` (`qwen4exp`: 40 layers = 30 Gated DeltaNet + 10 Qwen Sparse Attention; 4-stream Hyper-Connections; 256 routed experts, top-8 + 1 gated shared expert; Layer-1 16-head n-gram PLE table in 20.48 GiB host RAM; 248,320 vocab).
- **Target V1 Goals:**
  - True 8-bit `Q8_0` across 2× RTX 3090 with `>= 250 tok/s` raw `T=1` and `>= 500 tok/s` speculative (DFlash2 + Wide-64 SuffixDrafter + exact non-greedy rejection sampling).
  - `256K` paged `int8` KV cache + QSA Lightning Indexer (`3/3` needle recall).
  - Full feature floor: OpenAI `/v1/chat/completions` (`<think>` + `<tool_call>`), runtime `cvec`, Looped `T=2`, CPU-offloaded Vision (`0 MiB` VRAM), continuous batching, and `1× 3090 UD-IQ4_XS` mode.

---

## Milestone 0 — Transport & GGUF Foundations (COMPLETE)

### What We Built
- `src/comm_pcie.cuh` (`PhbAllReduce2`): Zero-copy mapped pinned host RAM doorbell AllReduce using SM86 PTX `st.release.sys.global.u32` / `ld.acquire.sys.global.u32` + `__threadfence_system()` and device-side monotonic `d_step` counters (100% CUDA-Graph capturable per GPU with zero CPU involvement).
- `src/gguf.{hpp,cpp}`: Zero-copy `mmap` GGUF v3 parser handling split GGUFs (trunk40 + 20.48 GiB PLE shard + 316 KB `cvec`).

### Results
- **Live PHB AllReduce (`tests/bench_pcie_allreduce.cu`):**
  - `T = 1` (`2048` elems): **`6.1 µs`/layer** (`0.16 ms`/40L net when overlapped behind `moe_shared_exp`).
  - `T = 8` (`16384` elems): **`15.0 µs`/layer** (`0.50 ms`/40L net).
  - Bit-exact inside per-GPU CUDA Graphs across 10,000 back-to-back steps.

---

## Milestone 1 — Exact `qwen4exp` Forward Pass & Hardware Anomaly Discovery (COMPLETE)

### Architecture & Implementation
- Clean-room implementation of every `qwen4exp` primitive (`src/kernels_q8.cuh`, `src/kernels_layers.cuh`, `src/model.{hpp,cu}`, `src/engine.{hpp,cu}`), cross-checked line-by-line against `llama.cpp`'s `qwen4exp.cpp`, `gated_delta_net.cu`, and `rope.cu`.
- Host-resident `token_embd` (500 MiB) + `per_layer_token_embd` (20.48 GiB) = `0 MiB` VRAM used for embeddings.

### Bugs Hit & Fixed During M1
1. **Prefill Host Staging Overwrite Race:** Back-to-back `step_token(..., compute_logits=false)` calls overwrote `h_emb_`/`h_ple_` before both GPUs finished their async H2D reads. Fixed with per-GPU `ev_h2d` synchronization before mutating host staging.
2. **Missing 13-Token Default System Prompt in Parity Harness:** `tests/verify_m1_parity.py` initially omitted `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n`, causing prompt token count mismatch against `sim-llamacpp-q8-nospec.sim.json`. Adding the exact 13-token prefix matched `prompt_tokens` 10/10 to the single token.
3. **CRITICAL HARDWARE DISCOVERY — GPU 0 GDDR6X Bit-5 Stuck-at-1 Fault:**
   - *Symptom:* GPU 0 and GPU 1 produced identical activations through layer 28, then diverged (`max_abs_diff = 0.0814`) at layers `29..33`!
   - *Root Cause Investigation:* CRC verification of all 36 GiB GPU weights against host `mmap` revealed deterministic single-bit flips ONLY on **GPU 0 (Colorful RTX 3090)**: `xor_mask = 0x20` (bit 5 stuck at 1, e.g. `0x8f -> 0xaf`, low byte offset `...2a`). A full `64 MiB` VRAM slab sweep localized the fault to **41 slabs (`2.56 GiB`)**: chunk `15` (`0.94 GiB`), chunk `157` (`9.81 GiB`), and contiguous chunks `226..264` (`14.12–16.50 GiB`).
   - *Healthy Capacity:* GPU 0 still has **`19.25 GiB` of 100% bit-clean VRAM**; GPU 1 (MSI RTX 3090) passed **`22.56 GiB` with `0` bit errors**.
   - *Mitigation Implemented:* Added `quarantine_bad_vram()` in `src/model.cu` (~60 ms GPU-side `0x00`/`0xFF` sweep at `900 GB/s`). Any slab with bit errors is held allocated in `quarantined_slabs` for the process lifetime so CUDA's allocator never maps faulty physical pages into weight, KV, or scratch buffers. Verified **`0` corrupted tensors across all 36 GiB** and **`0.0000000` GPU0 vs GPU1 `res_hc` diff across all 40 layers!**

### M1 Verification Gate (Passed)
- **PyTorch FP32 Independent Reference (`L0..L3`):** 6-significant-digit exact match at `T=1` (`20.66599 vs 20.66600`, `6.43411 vs 6.43411`, `15.28275 vs 15.28274`, `9.12894 vs 9.12894`), and **`32/32` (100%) exact expert routing order** at `T=10` (exercising multi-token GDN recurrence, PLE dilated conv `pos-9/6/3`, QSA, and partial NeoX IMRoPE `dims 0..63`).
- **Strata Reference (`--dump-routing`):** `314/320 (98.1%)` at `T=1`, `305/320 (95.3%)` at `T=10`, `300/320 (93.8%)` (`191/192` on `L0..L23`) on 95-tok `math_vram`, and on `prose_04` both our engine and `STRATA(det, cpu_share=0)` predicted `' at'` (`287/320 = 89.69%`, matching Strata's own internal precision variance `289/320 = 90.31%`).
- **48-Checkpoint + 10-Rollout Parity vs `sim-llamacpp-q8-nospec.sim.json`:** `46/48 (95.83%)` Top-1, `Mean KL = 0.0771`, `Median KL = 0.0096`, `4/10` exact greedy rollouts.
- **Unoptimized Eager `T=1` Baseline Speed:** `96.21 tok/s` (`10.39 ms/tok`) at `49.8°C / 54.6°C`.

---

## Milestone 2A — SM86 Kernel Optimization + Per-GPU CUDA Graphs (IN PROGRESS)

### Key Architectural Decisions for M2A
1. **Auto-Balanced Asymmetric `EP=2` MoE Sharding (`116 / 140` Experts):**
   - Because GPU 0 has `19.25 GiB` clean VRAM vs GPU 1's `22.56 GiB`, `model.cu` probes clean VRAM first and auto-computes the expert split so both GPUs retain equal free headroom (`GPU 0 = 15.90/19.25 GiB` → `3.35 GiB` free; `GPU 1 = 18.89/22.56 GiB` → `3.67 GiB` free). This guarantees comfortable room for `256K` `int8` KV cache + DFlash2 + CUDA Graphs on both cards.
2. **Head-Parallel `TP=2` for GDN & QSA Attention:**
   - GDN has 16 K-heads and 32 V-heads with `h_k = h_v % 16`. Assigning GPU 0 `{k: 0..7, v: 0..7, 16..23}` and GPU 1 `{k: 8..15, v: 8..15, 24..31}` makes local `h_k = h_v & 7` identical on both GPUs, halves GDN weight bandwidth (`-600 MB/tok`) and `ssm_state` VRAM, and requires only one 2048-elem AllReduce after `ssm_out` (100% Q8_0 block-aligned column slice!).
   - QSA has 16 Q-heads and 2 KV-heads (8:1 GQA). Assigning GPU 0 `{Q: 0..7, KV: 0}` and GPU 1 `{Q: 8..15, KV: 1}` halves QSA weights (`-145 MB/tok`) AND halves `256K` KV cache VRAM per GPU!
3. **16-Byte-Aligned SOA `Q8_0` Repacking (`MatQ8_0 { qs, d }`) + SM86 `__dp4a`:**
   - Disk `BlockQ8_0` is 34 bytes (unaligned odd blocks). Splitting into contiguous `qs[N, K]` (256B-aligned) + `d[N, K/32]` uses **zero extra VRAM** and unlocks 100% coalesced `LDG.E.128` (`int4`) streaming loads + 4× `__dp4a` per iteration (and directly feeds SM86 INT8 Tensor Cores in M2B!).

### Iteration Log (M2A)

#### Iteration 1 — SOA `Q8_0 × Q8_1` + `TP=2` GDN/QSA + Per-GPU CUDA Graphs
- **Bug Hit & Fixed (Deadlock on First Run):** GPU 0 spun at 100% while GPU 1 sat at 0%. Root cause: `out_logits_full` was pageable host memory (`std::vector<float>`), so `cudaMemcpyAsync(..., DeviceToHost, comp_s)` inside the `r = 0` launch loop blocked the CPU synchronously before `r = 1` could even launch its graph! Moving the logits copy after both GPUs launch & sync (plus adding `cudaGraphUpload` at capture time) resolved it immediately.
- **Verification:** `Graph vs Eager max_logit_diff = 0.00000000` (bitwise exact across all 248,320 logits!).
- **Result:** Jumped from `96.2 tok/s` → **`178.17 tok/s` (`5.61 ms/tok`)** on short context, `134.2 tok/s` on 10 diverse rollouts (`Mean KL = 0.0589`).
- **Per-Kernel Micro-Profile Exposed:**
  - `lm_head [124160, 2048]`: **`309.7 µs` = `872 GB/s` (93.2% of RTX 3090 peak!)** — proving our `__dp4a` SOA dot product saturates GDDR6X.
  - `gdn_in_proj [6176, 2048]`: **`17.26 µs` = `779 GB/s`**.
  - Bottlenecks found: naive `qsa_attn` at `seq=256` (`69.6 µs × 10 = 0.70 ms`, only 8 CTAs + 2 barriers/token), 81× HC pre-mix (`1.36 ms`), and unprefaulted host PLE `mmap`!

#### Iteration 2 — Split-K FlashDecoding QSA + Fused `PHB+HC_combine+HC_norm` + Split-K `hc_down`/`router`
- **Changes:** 32-split warp-cooperative FlashDecoding for 8 Q-heads sharing 1 KV-head (zero barriers inside `t` loop); fused next-layer HC RMSNorm+Quant directly into `k_phb_*_hc_combine_f32` (eliminating 79 kernel launches); Split-K=4 1-CTA/row for `hc_down_inj` and `moe_router`.
- **Parity:** Back to **`46/48` (`95.83%`)** Top-1 vs `llama.cpp Q8_0`.
- **Two Smoking-Gun Diagnostics Found:**
  1. **Host PLE `mmap` Page Faults:** `CPU embd+PLE lookup: diverse = 2.563 ms/tok vs hot = 0.006 ms/tok`! Random 16-head lookups into the unprefaulted 20.48 GiB PLE file were burning `2.56 ms/tok` on real prompts!
  2. **Cold-DRAM 40L Profile (`5.206 ms` total compute without PHB AR):**
     - `qsa_attn` dropped from `0.70 ms` → `< 0.07 ms` (10× win!).
     - **`moe_down` (`0.876 ms`, `203 GB/s`)** was doing 256× redundant per-CTA quantization of `hid_f32`!
     - **`moe_gate_up` (`0.913 ms`, `390 GB/s`)** suffered register pressure + DRAM bank thrashing reading separate `W_gate` and `W_up`.
     - **`moe_router + topk8` (`0.455 ms`, `185 GB/s`)** spent ~`7 µs`/layer on 11 CTA barriers in `topk8`.

#### Iteration 3 — 1-Warp Zero-Barrier Router + DRAM-Interleaved Paired-Warp MoE + Zero-Smem `moe_down` + PLE `MADV_WILLNEED`
- **Changes:** Interleaved `gate` and `up` rows adjacent in DRAM (`[exp, 512, 2, 2048]`) with paired even/odd warps (low register pressure matching `gdn_in_proj`'s 779 GB/s); 1-shot active hidden quantizer (`<<<8, 128>>>`); zero-smem L1-direct 1-warp/row `moe_down`; 1-warp 32-thread zero-barrier `k_moe_router_topk8_warp`; fused `k_gdn_conv1d_silu_l2_tp2`; `madvise(MADV_WILLNEED)` on `token_embd` + `ple_gguf`.
- **Result:** Short-context `T=1` hit `174–178 tok/s` (`5.66 ms/tok`), while diverse rollouts still lingered at `~130 tok/s` because Linux `madvise(MADV_WILLNEED)` caps kernel readahead and did not fault the full 20.48 GiB PLE file into RAM.

#### Iteration 4 — 4-Thread Parallel PLE RAM Prefault (Overlapped with GPU Upload) — **M2A COMPLETE**
- **Root Cause:** `madvise(MADV_WILLNEED)` only issues a small bounded readahead window, leaving ~95% of the 20.48 GiB PLE table unmapped on NVMe (`2.56 ms/tok` at `T=1`, `11.35 ms/step` at `T=8`!).
- **Fix:** Added a 4-thread parallel 4 KiB page-touch prefault in `src/model.cu` that runs concurrently with the 27 s GPU weight upload (`0.0 s` added to startup time!).
- **Final M2A Gate Results:**
  - **Raw `T=1` diverse decode:** **`166–178 tok/s`** (`5.61–6.02 ms/tok`, up `+85%` from M1's `96.2 tok/s`), `38°C / 43°C`, `~130 W`/card.
  - **CUDA Graph parity:** `0.00000000` bitwise identical to eager across all 248,320 logits.
  - **Clean VRAM headroom:** `GPU 0 = 15.90/19.25 GiB` (`3.35 GiB` free), `GPU 1 = 18.89/22.56 GiB` (`3.67 GiB` free).
  - **Architectural Note on `T=1` Bandwidth Floor:** At `Q8_0` (`35 GiB` active weights across 2× RTX 3090), reading ~`4.2 GB`/tok across 2 GPUs at `~800 GB/s` effective GDDR6X bandwidth sets the hard physical `T=1` ceiling near `~180–190 tok/s`. Breaking past `250–500+ tok/s` at full 8-bit `Q8_0` requires **batched weight-reuse speculative verification (M2B)**!

---

## Milestone 2B — Batched `T=1..64` Verify + DFlash2 + Wide-64 SuffixDrafter + Exact Rejection Sampling (IN PROGRESS)

### Architecture Built
- `src/kernels_batch.cuh`: Full batched `T=1..64` SM86 kernels:
  - Weight-reuse register-tiled `k_gemm_q8_dp4a_t8` (reads each `int4` weight once across up to 8 tokens).
  - Non-mutating batched Layer-1 PLE dilated conv + non-mutating register-resident `TP=2` GDN recurrence + fast exact `commit_batch(n_commit)` replay (`~0.08 ms` for all 30 GDN layers!).
  - Causal `TP=2` QSA batched attention (inherently rollback-free: rejected KV slots at `pos + n_commit .. pos + T - 1` are simply overwritten on the next step).
  - Grouped `EP=2` MoE loading each unique expert ONCE across all tokens routed to it, with split-phase PHB AllReduce overlapped behind the batched shared expert.
  - GPU-side sharded `k_logits_stats_and_topk` computing exact per-shard `max`, `sum_exp`, `draft_logit`, and `top-128` (`256` merged globally) for unbiased non-greedy rejection sampling.
- `src/dflash2.{hpp,cu}`: Clean-room `DF2P` Q8 DFlash2 GPU drafter on GPU 0 (`271.9 MiB` VRAM, 5 layers, 2-tap grouped dynamic causal conv, bidirectional block + 2048 sliding-window context attention, `TP=2` sharded target `lm_head` top-16, host-RAM `242 MiB` BF16 `predecessor/successor` codebooks for `CandidateSelector`).
- `src/suffix_drafter.hpp`: O(1) hash-indexed Wide-64 adaptive `SuffixDrafter` (`K = 8..63`).
- `src/sampler.hpp`: Exact greedy + Leviathan/Chen unbiased stochastic rejection sampler (`temp`, `top_p`, `min_p`, `top_k`, SplitMix64 `seed`).
- `src/engine.{hpp,cu}`: Added `prefill_tokens`, `verify_batch_greedy`, `verify_batch_stochastic`, `commit_batch`, `generate_speculative`, and per-GPU **`graph_verify8`** CUDA Graph.

### Bugs Hit, Diagnoses & Iterations (M2B)

#### Iteration 1 — Non-Determinism (`atomicAdd`) & Wrong DFlash2 Tap Layer
1. **Non-Determinism Bug (`batch1 vs batch1 = 0.876` max logit diff!):**
   - *Symptom:* Running `verify_batch` twice on identical inputs produced different logits!
   - *Root Cause:* `k_moe_batch_down_dp4a` used `atomicAdd` into `moe_partial_f[t, 2048]`, causing non-deterministic FP32 addition order across 40 MoE layers!
   - *Fix:* Eliminated `atomicAdd` completely! `k_moe_batch_down_dp4a` now writes `b_moe_pair_out[p, 2048]` directly, followed by `k_moe_reduce_det_batch` summing in exact deterministic router-rank order (`slot_to_pair[t, 0..n-1]`).
   - *Verification (`diag_v8` PASSED):*
     - `batch1 vs batch1`: **`0.00000000`**
     - `batch1x4 vs batch4 (pos=3)`: **`0.00000000`**
     - `batch1x12 vs prefill4 + graph_verify8`: **`0.00000000`**
     - `batch1x12 vs prefill4 + graph_verify8 + commit(4) rollback + verify(4)`: **`0.00000000`**!
2. **Wrong DFlash2 Target Tap Signal (`avg_acc = 2.88` on JSON):**
   - *Root Cause:* Initially tapped pre-attention `attn_mix.cur` instead of the **post-layer 4-stream HC mean** (`0.25 * sum_{c=0..3} res_hc[c]` after layers `19, 23, 27, 31, 35`) that DFlash2 was trained on.
   - *Fix:* Added `k_copy_tap_hc_mean_batch` immediately after the FFN HC combine. `json_schema` `avg_acc` immediately jumped from `2.88` → **`4.63`** (`237.1 tok/s`, `1.36×` vs `T=1`).

#### Iteration 2 — Cold-DRAM `T=8` Verify Profiling (`prof_t8` — Smoking Gun Found!)
- *Symptom:* Even after fixing PLE prefaults (`27.7 ms` → `14.1 ms`), `T=8` verify was still taking `14.1–15.6 ms` (~2× above the ~6.5–7.5 ms bandwidth floor!).
- *Cold-DRAM 40L Kernel Breakdown (`build/prof_t8`):*
  - `hc_rms+down+up (80L T=8)`: **`4.233 ms`** (31% of total verify!!)
  - `gdn full (30L T=8)`: `1.603 ms`
  - `qsa full seq=256 (10L T=8)`: **`1.303 ms`**
  - `moe_router+group (40L T=8)`: `0.676 ms`
  - `moe_batch_gate_up 22u (40L T=8)`: **`2.615 ms`**
  - `moe_batch_down+red 22u (40L T=8)`: **`1.854 ms`**
  - `shexp batch (40L T=8)`: **`0.959 ms`**
  - `lm_head T=8 (1x cold)`: `0.328 ms`
  - **TOTAL compute (no AR):** **`13.573 ms/verify8`**
- *Four Root Causes Pinpointed:*
  1. **`k_hc_up_mix_quant_batch_dp4a`** launched `grid(64, T)`, streaming `W_up_t` (`178 MB`) **8 separate times (`1.42 GB`!)**, AND `hc_down` only launched `65` CTAs on an 82-SM GPU!
  2. **`k_qsa_flash_causal_batch_tp2`** launched `grid = T = 8` CTAs — leaving **74 of 82 SMs completely idle**!
  3. **`k_moe_batch_gate_up_dp4a`** & **`k_shexp_batch_gate_up_dp4a`** allocated `float ag[8], au[8]` register arrays, spilling registers even though ~70% of unique experts at `T=8` only have `cnt == 1` token!
  4. **`k_moe_batch_down_dp4a`** & **`k_shexp_batch_down_dp4a`** processed only 1 row/warp (`32,768` CTAs/layer!), and `k_moe_group_experts_batch` used a 140-step serial loop on thread 0.
  5. Also in `DFlash2Drafter::append_context_taps`, `qkv_proj` computed all `2560` rows instead of only the `512` K+V rows (5× extra work during commit!).

#### Iteration 3 — Weight-Reuse `hc_up` + Split-K `hc_down`/`QSA` + Specialized `cnt==1/2` MoE + 5× Faster DFlash2 Context Append
- Implemented all 6 kernel fixes in `src/kernels_batch.cuh`, `src/engine.cu`, and `src/dflash2.cu`.
- **Result:**
  - `T=8` verify dropped from `15.0 ms` → **`11.35 ms/step`** (`-3.65 ms`!).
  - `json_schema` jumped `237.1 → 274.3 tok/s` (`1.55×` vs `T=1`); `code_edit` hit `exact=PASS` even against `T=1` `step_token`.
  - **Regression Caught:** Splitting `k_df2_mlp_gate_up_silu_t8` into `dim3(6144/4, 2)` read the 5-layer DFlash2 MLP weights twice (`125 MB → 250 MB`), increasing `draft` from `1.28 ms` → `2.04 ms`.

#### Iteration 4 — Vectorized `uint4` FP16 PHB AllReduce + CUDA-Graphed DFlash2 + Confidence-Adaptive `T∈{4,6,8,16}` Verify Graphs — **M2B COMPLETE**
- **Changes:**
  1. Switched all batched PHB AllReduces (`T=1..64`) to vectorized `uint4` (`half2 × 4`) FP16 transport overlapped behind `shexp` — halves PCIe 3.0 x8 traffic (`64 KB → 32 KB` at `T=8`) AND makes `T=1..64` bitwise consistent.
  2. Replaced `k_df2_mlp_gate_up_silu_t8` with paired even/odd warps (reads weights ONCE with half the registers) and captured the entire 5-layer DFlash2 GPU 0 body as a CUDA Graph (`graph_draft_`). Also added 4 KiB page-touch prefaulting of the 242 MiB BF16 selector codebooks in `DFlash2Drafter::load` to eliminate random NVMe page faults during `draft_block`.
  3. Captured per-GPU verify graphs for **`T = 4, 6, 8, 16`** (`graph_verify4/6/8/16`) and added lossless **confidence-adaptive truncation** using DFlash2's selector probabilities `p7[0..6]`: when `c3 < 0.25` runs `T=4` (~17 experts/layer on GPU 1 instead of ~31!), `c5 < 0.20` runs `T=6`, else `T=8`.
- **Final M2B Gate Results (— 6/6 `exact=PASS`, `42.7°C / 48.8°C`, `125 W`/card):**
  - `code_bsearch`: **`exact=PASS` (`0` diffs / 200 tok)** | `T1=168.8` | **`ADAP=243.9 tok/s` (`1.45×`)** | `FIX8=238.8 tok/s`
  - `code_lru`: **`exact=PASS` (`0` diffs / 200 tok)** | `T1=175.3` | **`ADAP=233.2 tok/s` (`1.33×`)** | `FIX8=210.4 tok/s` (*adaptive `+11%` over fixed-8!*)
  - `math_vram`: **`exact=PASS` (`0` diffs / 200 tok)** | `T1=174.5` | **`ADAP=225.9 tok/s` (`1.29×`)** | `FIX8=215.8 tok/s`
  - `json_schema`: **`exact=PASS` (`0` diffs / 200 tok)** | `T1=175.2` | **`ADAP=259.2 tok/s` (`1.48×`)** | `FIX8=254.8 tok/s`
  - `code_edit`: **`exact=PASS` (`0` diffs / 200 tok)** | `T1=174.4` | **`ADAP=230.6 tok/s` (`1.32×`)** | `FIX8=206.9 tok/s` (*adaptive `+11.5%`!*)
  - `code_copyedit` (Wide-64 Suffix + DFlash2): **`exact=PASS` (`0` diffs / 189 tok)** | `T1=174.8` | **`FIX8=544.0 tok/s` (`3.11×`)** | `ADAP=532.9 tok/s` (`avg_acc=13.43`)
  - **Stochastic Rejection Sampling (`temp=0.60–0.70, top_p=0.90, min_p=0.05`):** **`204.7–238.1 tok/s`**, exact `seed=42` determinism **`PASS`**.
  - **Prefill (`T=64` chunks):** `1,135–1,198 tok/s` (before M3 Tensor-Core/chunked prefill!).
- **Physics Floor Accounting (Honest Engineering Note):**
  - At `Q8_0` (`35 GiB` active weights across 2× RTX 3090), a `T=8` verify step activates `~31` unique experts/layer on GPU 1 (`140` experts × `3.34 MB` × `40L` = `4.17 GB` MoE + `1.50 GB` dense = `5.67 GB` DRAM traffic → `6.67 ms` @ `850 GB/s` + `~1.2 ms` PHB = `~7.9 ms` hard physical floor; we hit `~9.5 ms` = **83% of peak GDDR6X physics**!).
  - Breaking `400+ tok/s` on fresh non-thinking coding on Dual 3090 requires either fewer bytes/expert (see Milestone 5 `UD-IQ4_XS`, 2× smaller MoE weights!) or higher acceptance on thinking/structured code (`544 tok/s` on copy-edit!).

---

## Milestone 3 — `256K` Paged `int8` KV Cache + QSA Lightning Indexer + SM86 INT8 Tensor-Core Chunked Prefill (COMPLETE)

### Architecture Built
1. **Paged `int8` QSA KV Cache (`src/kv_cache.cuh`, `TP=2`: 1 KV head/GPU):**
   - `kKvPageSize = 128` tokens/page (`2,048` pages for `256K`), symmetric per-32-elem `int8` quantization with FP16 scales (`1,360 MiB/GPU` at `256K` — halves both VRAM and KV bandwidth vs FP16!).
   - Coalesced 8-byte `int2` loads (8 `int8` dims/lane = 256 bytes/warp) + 8-Q-head shared-KV Split-K FlashDecoding (`grid = dim3(T, kQsaSplitK), block = 256`, 8× less KV DRAM traffic!).
2. **4-Token Compressed `int8` QSA Lightning Indexer (`src/kv_cache.cuh`, `src/model.cu`):**
   - Loaded `blk.N.indexer.{q_proj[512,2048], k_proj[128,2048], q_norm[128], k_norm[128]}` across all 10 QSA layers (`+13.6 MiB/GPU` weights, quantized from BF16 to SOA `MatQ8_0`).
   - 4-token mean-pooled compressed `int8` K-pool (`85 MiB/GPU` at `256K`!) with rollback-safe incomplete-tail buffer committed cleanly on `commit_batch`.
   - 8-query-reuse `__dp4a` block scoring (`sum_{h=0..3} ReLU(q_h · k / sqrt(128))`) + deterministic 3-pass 256-bin shared-memory radix-histogram Top-512 block selector (`2,048` tokens, pinning sink blocks `0..3` and recent 32 blocks; zero CUB, 100% CUDA Graph safe, exits in 1 cycle when `pos < 2048`).
3. **Pure-CUDA SM86 INT8 Tensor-Core GEMM (`src/kernels_tc.cuh`):**
   - Zero-cuBLAS (slim container has no `libcublas`!) pure PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` operating directly on `K=32` Q8_0 × Q8_1 blocks (both dense `64×64` CTA GEMM and grouped `EP=2` MoE `gate_up` & `down` Tensor-Core kernels!).
   - Standalone unit test (`tests/test_tc_gemm.cu`, `4096×2048×256`): **`0.094 ms` (`45.5 TOPS`) vs `0.668 ms` (`6.4 TOPS`) `__dp4a`** = **`7.1×` faster** (`2.8e-6` relative RMS error).

### Bugs Hit & Fixed During M3
1. **Shared-Memory `int4` Misalignment in `kernels_tc.cuh`:** Padding `s_A[64][36]` was not a multiple of 16 bytes, triggering `misaligned address` on `STS.128`. Fixed by padding to `48` bytes (16B-aligned AND bank-conflict-free!).
2. **Early-Return `__syncthreads()` Hazard Caught in Review:** In `k_qsa_idx_score_blocks`, threads for sink blocks `b < 4` originally returned before the CTA's `__syncthreads()` loading `s_q_qs`. Moved all early returns after `__syncthreads()`.
3. **CUDA Hardware Pushbuffer Deadlock on Eager `T=256` Prefill:**
   - *Symptom:* `GPU 0 = 100%`, `GPU 1 = 0%` hung on first `T=256` chunk.
   - *Root Cause:* Adding 10 QSA layers × indexer launches pushed `record_batch_rank(0, 256)` to `~960` queued kernels on GPU 0 before `r = 1` started, filling CUDA's hardware pushbuffer while GPU 0 spun in Layer 0's PHB doorbell wait!
   - *Fix:* Captured **`graph_prefill256`** (`1` launch per `256` tokens!) AND launched eager multi-GPU `record_batch_rank(0)` / `record_batch_rank(1)` concurrently on 2 host threads. Deadlock permanently eliminated!
4. **1-SM Bottleneck on `T=256` PHB + HC Combine:** Splitting 1-CTA PHB combine into multi-CTA `k_phb_stage_multi_f16<<<T, 256>>>` + `k_phb_doorbell_signal<<<1, 1>>>` + `k_hc_combine_multi_f16<<<T, 256>>>`, plus 8-Q-head shared-KV FlashDecoding, 8-query-reuse indexer scoring, and Tensor-Core `shexp` boosted `64K` prefill from `1,507 → 1,817 tok/s` (`+21%`, with `96%` flat scaling to `256K` at `1,741 tok/s`!).
   - *Prefill Note:* Remaining time in `T=256` chunk (`~140 ms`) is dominated by host PLE/emb lookup + `k_hc_up` / `k_gdn_recurrent` / `k_gemm_f32_router` and PCIe 3.0 x8 `1 MB × 80` roundtrips (`~22 ms`).

### M3 Verification Gate (PASSED — , `64K = 3/3`, `256K = 3/3`)
- **VRAM Headroom @ `max_seq = 262,144` (`256K` + DFlash2 + `T=256` TC Prefill):**
  - **GPU 0:** **`1.79 GiB` clean free** (`22.3 GiB` total including `2.56 GiB` quarantined bad slabs)
  - **GPU 1:** **`2.35 GiB` clean free**
- **Needle-in-a-Haystack Results (`tests/run_m3_needle.py all`):**
  - `64k_10pct` (`64,033` tok): `pf = 1,817.4 tok/s` (`35.2 s`) | expect `482917`, got `'482917'` → **PASS**
  - `64k_50pct` (`64,033` tok): `pf = 1,813.1 tok/s` (`35.3 s`) | expect `739104`, got `'739104'` → **PASS**
  - `64k_90pct` (`64,033` tok): `pf = 1,812.0 tok/s` (`35.3 s`) | expect `615283`, got `'615283'` → **PASS**
  - `256k_10pct` (`245,060` tok): `pf = 1,740.6 tok/s` (`140.8 s`) | `dec = 101.6 tok/s` | expect `904721`, got `'904721'` → **PASS**
  - `256k_50pct` (`245,060` tok): `pf = 1,728.2 tok/s` (`141.8 s`) | **`dec = 166.0 tok/s`** | expect `318659`, got `'318659'` → **PASS**
  - `256k_90pct` (`245,060` tok): `pf = 1,726.5 tok/s` (`141.9 s`) | **`dec = 156.6 tok/s`** | expect `527490`, got `'527490'` → **PASS**
- **Thermal Guard:** `57.7°C / 78.3°C` after 9 minutes continuous `256K` stress (well under `< 83°C` limit!).

---

## Milestone 4 — Production V1 Feature Floor (`cvec`, Looped `T=2`, CPU Vision, Continuous Batching, OpenAI Server) (COMPLETE)

### Architecture Built
1. **Runtime Control Vector (`qwen4-35b-a3b-cvec-nht.gguf`, `src/model.cu`, `src/kernels_batch.cuh`):**
   - Loads normalized per-layer refusal directions across layers `0..39` directly into GPU memory (`< 0.3 MiB/GPU`) and applies rank-1 projection `h -= alpha * (h · d) * d` across all 4 HC lanes (`k_apply_cvec_project_batch`), `< 0.3%` runtime overhead.
2. **Native Clean-Room Looped `T=2` Adapter (`Qwen4-35B-A3B-Loop.safetensors`, `src/loop_adapter.{hpp,cu}`):**
   - Zero-dependency mmap safetensors loader for `strata_dual_coda_loop_v1` (`140.5 MiB/GPU`, FP16 LoRAs `r_lora=128` for core passes 1 & 2 on layers `12..27` and dual coda `compact`/`universal` blended by `meta.cd_omega = 0.6484` on layers `28..39`, plus `r_mix=56` HC residual mixers on Pass 2).
   - `bypass_effort_off = true` (`loop_direct_t1 = true`): when thinking is OFF (`loop_passes=1`), the adapter is bypassed with literally **0.0 ms overhead** and full DFlash2+CUDA Graph speculative decoding (`282 tok/s`) stays active!
   - When thinking is ON (`loop_passes=2`), layers `0..11` run once, core layers `12..27` run Pass 1 (non-mutating GDN/indexer state!) followed by Pass 2 (with HC mixer + committing refined state), and coda layers `28..39` run with blended dual-coda LoRAs (`~108 tok/s` across 56 effective layers!).
3. **CPU-Offloaded Multimodal Vision (`mmproj-BF16.gguf` + `strata-vision`, `0 MiB` GPU VRAM!):**
   - Resident pure-CPU `strata-vision` sidecar (no `--gpu` flag, `12` host threads) encodes images into `SVE1` float32 embedding files (`~96 ms` CPU latency, **literally `0 MiB` GPU VRAM**).
   - `Qwen4Engine::prefill_tokens_with_vision` seamlessly substitutes `SVE1` embeddings at `<|image_pad|>` (`248056`) tokens during batched host staging!
4. **Multi-Slot Ragged Continuous Batching (`src/kernels_ragged.cuh`, `src/engine.{hpp,cu}`, `src/server_daemon.cu`):**
   - Up to `B = 8` concurrent active sequences sharing 100% of weights and the paged `int8` KV pool (`~30.5 MiB/slot` for per-slot GDN SSM/conv + PLE ring + page table).
   - **Smart Hybrid Scheduler (`build/silex-daemon`):**
     - When `active == 1` (slot 0, `loop_passes == 1`): automatically runs the full **CUDA-Graphed DFlash2 + Wide-64 Suffix speculative pipeline** (`260–544 tok/s` single-stream!).
     - The instant a 2nd..8th concurrent request arrives: seamlessly switches active slots into **ragged continuous batching (`decode_slots_ragged`)** with zero lost/duplicated tokens (exact shared state invariant across spec & ragged paths!), immediately reaping finished slots and returning their KV pages to `free_pages_`.
5. **Drop-In OpenAI HTTP/SSE Server (`server/server.py`):**
   - `POST /v1/chat/completions` (streaming SSE & non-streaming), `GET /v1/models`, `GET /health`.
   - Qwen4 `<think>...</think>` routed to `reasoning_content`, `<tool_call>` (XML `<function=...>` + JSON + bare JSON tool-call fallback) routed to OpenAI `tool_calls`.

### Bugs Hit & Fixed During M4
1. **Looped `T=2` Pass-1 State Double-Step Caught in Code Review:** Initially wrote `commit_state_now = commit_immediately && (loop_stage != 2)` in `record_batch_rank`, which would have stepped GDN conv/SSM state during Pass 1 and fed an already-advanced state into Pass 2. Flipped to `loop_stage != 1` so Pass 1 reads `S_{t-1}` non-mutating and Pass 2 commits the refined `S_t` cleanly once per token.
2. **Looped `T=2` Mixer Zero-Centered RMSNorm & Gate Inspection:** Inspecting `Qwen4-35B-A3B-Loop.safetensors` revealed `mixers.*.norm.weight` has `mean = -0.0001, rms = 0.00101` (Qwen4 zero-centered `1.0 + w` RMSNorm!) and `mixers.*.gate.weight` has `mean = -0.0006, rms = 0.00113` (zero-init residual gate). Fixed `k_loop_mixer_down` to `(1.0f + norm_w)` and `k_loop_mixer_up_add` from `sigmoid(g)` (`0.5` at init!) to `tanhf(g)` (`~0` at init!).
3. **Qwen4 Bare-JSON Tool Call Parsing:** When told to return JSON tool calls, Qwen4 emitted clean `{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}` with special `<tool_call>` tokens stripped by `tok.decode()`. Added `allow_bare_json=bool(tools)` fallback in `parse_tool_calls()` so both tagged and bare JSON tool calls parse cleanly into OpenAI `tool_calls`.
4. **Missing `"stream": True` in Test 3:** First M4 suite run hit `5/8` because test 3 sent non-streaming JSON to `http_post_sse`! Fixing test 3 + `parse_tool_calls` immediately yielded **`8/8 PASS`**.

### M4 Verification Gate (PASSED — , `8/8` checks!)
- **Server Config:** `2× RTX 3090`, `max_seq = 65536`, `max_slots = 8`, `DFlash2 + LoopAdapter + cvec + CPU Vision` ALL loaded simultaneously.
- **Clean Free VRAM:** **GPU 0 = `2,555.9 MiB` free**, **GPU 1 = `3,132.5 MiB` free**.
- **Suite Results (`tests/test_m4_suite.py`):**
  - `1_health_models`: **PASS** (`df2=True, loop=True, cvec=True, slots=8`)
  - `2_single_spec_direct_t1`: **PASS** (`mode=spec`, **`282.27 tok/s`** single-stream over HTTP, `acc=113/276`)
  - `3_sse_looped_t2_think`: **PASS** (SSE `reasoning_content` + `data: [DONE]`, Looped `T=2` `107.8 tok/s` across 56 effective layers)
  - `4_openai_tool_calls`: **PASS** (`finish_reason=tool_calls`, `get_weather({"city": "Tokyo", "unit": "celsius"})`)
  - `5_quality_probe`: **PASS** (**`5/5`**: coding, strict JSON, math `553`, logic `Carol`, tool-use)
  - `6_cpu_vision_0mib_vram`: **PASS** (`reply='Red'`, **exact `0 MiB` VRAM delta**: `21590 -> 21590 MiB`, `21013 -> 21013 MiB`!)
  - `7a_concurrent_3_slots`: **PASS** (`3/3` distinct correct replies, **`283.4 tok/s` aggregate**, `1.04 s` wall)
  - `7b_concurrent_8_slots`: **PASS** (`8/8` distinct correct replies, **`438.2 tok/s` aggregate**, `1.81 s` wall, **`2.5×` single-stream `T=1`**!)
- **Thermals:** `42.7°C / 46.1°C` after full 8-check suite (well under `< 83°C` guard!).

---

## Milestone 5 — `1× RTX 3090` `UD-IQ4_XS` (`EP=1` / `TP=1`) Mode + Staged `llama-swap` Profile (COMPLETE)

### Architecture Built
1. **Exact GGML K-Quant / `IQ4_XS` Loader & SM86 `__dp4a` MoE Kernels (`src/quant_k.cuh`):**
   - Inspected `qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf` (`19 GiB` on disk): `ffn_gate_exps` + `ffn_up_exps` (40L) are `IQ4_XS` (`4.25 bpw`, `11.40 GiB`), `ffn_down_exps` (40L) are `Q4_K` (`4.50 bpw`, `6.04 GiB`), and dense attention/HC/LM-head tensors are `Q8_0`/`Q5_K`/`Q6_K`/`BF16` (`~2.34 GiB`).
   - Built bit-exact CPU dequantizers for `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K` (cross-checked directly against `Q8_0` trunk rows!) plus native SM86 `__dp4a` MoE kernels (`k_moe_gate_up_silu_iq4_xs_t1`, `k_moe_down_reduce_q4_k_t1`, and weight-reuse batched `k_moe_batch_gate_up_iq4_xs`, `k_moe_batch_down_q4_k`).
2. **Single-GPU `EP=1 / TP=1` Engine (`src/engine_1gpu.{hpp,cu}`, `src/dflash2.{hpp,cu}`):**
   - Holds ALL `256` experts (`IQ4_XS` + `Q4_K`), ALL `32` GDN V-heads / `16` K-heads (`h_k = h_v & 15`), ALL `16` QSA Q-heads / `2` KV-heads (paged `int8` KV), and ALL `248,320` `lm_head` rows on **1× RTX 3090 (`GPU 1`, MSI RTX 3090, `23.58 GiB` clean, ZERO bad slabs!)**, leaving **GPU 0 100% free** for companion models.
   - **Zero PHB AllReduce calls** (`k_hc_combine_local_batch` fuses attention and MoE+SharedExpert residuals directly into `res_hc` on-device in `< 1 µs`).
   - Extended `DFlash2Drafter` with `load_1gpu` + `draft_block_1gpu` so the ENTIRE 5-layer drafter + full `248,320`-row `lm_head` + top-16 extraction runs in a **single CUDA Graph** on GPU 1!
3. **1-GPU OpenAI Daemon & Example `llama-swap` Config (`src/server_daemon_1gpu.cu`, `configs/llama-swap.example.yaml`):**
   - Speaks the exact same protocol as `silex-daemon`, plugging straight into `server/server.py --daemon ./build/silex-1gpu-daemon --gpu-id 1` with full OpenAI `/v1/chat/completions`, SSE, tool calls, and `0 MiB` VRAM CPU Vision.

### Bugs Hit & Breakthroughs During M5
1. **Bit-Exact Quant Cross-Check vs `Q8_0` (Passed First Shot):**
   - `blk.0.ffn_gate_exps` (`IQ4_XS`, type 23): **`cos_vs_Q8 = 0.996717`**
   - `blk.0.ffn_down_exps` (`Q4_K`, type 12): **`cos_vs_Q8 = 0.997434`**
   - `blk.0.attn_qkv` (`Q5_K`, type 13): **`cos_vs_Q8 = 0.999208`**
   - `blk.0.hc_attn_up` (`Q6_K`, type 14): **`cos_vs_Q8 = 0.999758`**
2. **GDN Output Gate Bug (`silu(z)` vs `sigmoid(z)`, ):**
   - *Symptom:* First `test_m5_1gpu` run had `exact_parity = PASS` (`T=1 == Spec`) but emitted gibberish tokens.
   - *Root Cause:* `k_gdn_norm_gated_quant_tp1` accidentally wrote `z / (1 + exp(-z))` (`silu(z)`) instead of Qwen4's exact `1 / (1 + exp(-z))` (`sigmoid(z)`), compounding across 30 GDN layers.
   - *Fix:* Switched to `sigmoid(z)` → instant crystal-clear English & typed Python output!
3. **Breakthrough — 16-Way `__constant__` Cache Replay → 1-Cycle Register `__shfl_sync` `IQ4_NL` LUT (`+48%` Speedup!):**
   - *Symptom:* Initial `1× 3090` raw `T=1` decode ran at `110.3 tok/s` (`9.06 ms`), well short of GDDR6X physics (`2.90 GB / 850 GB/s`).
   - *Root Cause:* `kDevIQ4NL[16]` lived in `__constant__` memory, which is broadcast-only on NVIDIA GPUs: when 32 threads in a warp index 32 distinct random 4-bit nibbles, the hardware serializes the instruction into up to **16 sequential replays** (~64 lookups × 16 = ~1,000 stall cycles per row!). Also `T=1` used batched `lm_head` instead of `k_lmhead_q8_dp4a_logits_argmax<8>`.
   - *Fix:* Packed `kvalues_iq4nl[0..15]` into 1 register per lane (`init_iq4nl_reg(lane)`) and used **1-cycle register-to-register `__shfl_sync(0xFFFFFFFFu, my_lut, nibble)`** (zero constant-cache serialization, zero shared memory, 8-byte `uint2` `__ldcs` loads matching `BlockIQ4_XS`'s 8B-aligned 136B stride!) + `k_lmhead_q8_dp4a_logits_argmax<8>` at `T=1`.
   - *Result:* Raw `T=1` on **1× RTX 3090** rocketed from **`110.3 → 163.7 tok/s` (`+48.4%`!)** — nearly matching 2× RTX 3090 `Q8_0` (`175 tok/s`) on a SINGLE GPU!

### M5 Verification Gate (PASSED — & )
- **VRAM Headroom (`GPU 1` MSI RTX 3090 @ `max_seq = 65536` + DFlash2 + `cvec`):**
  - Weights: `18.59 GiB`, Total Used: `20.28 GiB`, **Clean Free: `3.30 GiB / 23.58 GiB`** (`GPU 0` completely untouched at `0%`, `982 MiB`, `25.2°C`!).
- **Single-GPU `UD-IQ4_XS` Results (`build/test_m5_1gpu` + `tests/test_m5_http.py`):**
  - `code_bsearch` (`test_m5_1gpu`): **`T1 = 163.7 tok/s`** | **`SPEC = 225.8 tok/s` (`1.38×`, `avg_acc = 3.60`, `129/311` accepted)** | **`exact_parity = PASS (diff = -1)`**
  - `fresh_code` (`server.py` HTTP): **`247.4 tok/s`** (`161/320` accepted)
  - `code_copyedit` (`Wide-64 Suffix + DFlash2` over HTTP): **`522.85 tok/s`** (`173/201` accepted, `355.7 ms` for 186 tokens!)
  - `quality_probe_1gpu`: **`5/5 PASS`** (code copy-edit, strict JSON, math `553`, logic `Carol`, OpenAI `tool_calls`)
  - `cpu_vision_1gpu` (`mmproj-BF16.gguf` + `strata-vision`): **`'Green'`, `0 MiB` GPU VRAM**
  - **Thermals:** GPU 0 = **`25.2°C`** (idle), GPU 1 = **`42.5°C`**.

---

## Final M0–M5 Master Summary

| Mode / Workload | Hardware | Quant | Context | Raw `T=1` | Speculative / Agg | Free VRAM | Parity / Gate |
|---|---|---|---:|---:|---:|---|---|
| **Dual-3090 `Q8_0` Coding / JSON** | 2× RTX 3090 (PHB) | `Q8_0` | `64K` | `175 tok/s` | **`231–282 tok/s`** | `2.56 / 3.13 GiB` | `0-diff` (`6/6`), `5/5` QP |
| **Dual-3090 `Q8_0` Code Copy-Edit** | 2× RTX 3090 (PHB) | `Q8_0` | `64K` | `175 tok/s` | **`544.0 tok/s`** | `2.56 / 3.13 GiB` | `0-diff` (`avg_acc=13.43`) |
| **Dual-3090 `Q8_0` `256K` Needle** | 2× RTX 3090 (PHB) | `Q8_0` | **`245K`** | `157–166 tok/s` | `pf = 1,741 tok/s` | `1.79 / 2.35 GiB` | **`3/3` @ 64K, `3/3` @ 256K** |
| **Dual-3090 `Q8_0` 8-Slot Batching** | 2× RTX 3090 (PHB) | `Q8_0` | `64K` | `175 tok/s` | **`438.2 tok/s`** (8×) | `2.56 / 3.13 GiB` | **`8/8` concurrent PASS** |
| **Dual-3090 `Q8_0` Looped `T=2`** | 2× RTX 3090 (PHB) | `Q8_0` | `64K` | **`107.8 tok/s`** (56L) | `0 ms` overhead OFF | `2.56 / 3.13 GiB` | SSE `reasoning_content` PASS |
| **Single-3090 `UD-IQ4_XS` Coding** | **1× RTX 3090 (GPU 1)** | `UD-IQ4_XS` | `64K` | **`163.7 tok/s`** | **`226–247 tok/s`** | **`3.30 GiB`** (GPU0 free) | `0-diff` exact, `5/5` QP |
| **Single-3090 `UD-IQ4_XS` Copy-Edit** | **1× RTX 3090 (GPU 1)** | `UD-IQ4_XS` | `64K` | **`163.7 tok/s`** | **`522.9 tok/s`** | **`3.30 GiB`** (GPU0 free) | `173/201` acc, Vision `0 MiB` |
| **CPU Vision (`mmproj-BF16`)** | Host CPU (12 thr) | `BF16` | any | `~96 ms` / img | **`0 MiB` GPU VRAM** | `0 MiB` delta | Red & Green exact PASS |

---

## Post-M5 Optimization Sprint — Beating Strata `Q8_0` on Dual RTX 3090 (COMPLETE)

**Goal:** Push `2× RTX 3090 True 8-Bit Q8_0` (`EP=2/TP=2`) clearly past Strata's `layer-split 20` `Q8_0` baseline across every workload (Prose, Fresh Code, Thinking Math, Wide-64 Copy-Edit, Looped `T=2`, and Concurrent Batching) while preserving exact parity, `5/5` quality probe, `0 MiB` VRAM CPU Vision, and `256K` needle recall.

### GPU 0 Fine-Grained VRAM Forensics (Requested Hardware Audit)
- Before pushing dual-GPU throughput, probed all clean/bad regions on both cards at `25°C / 405 MHz` idle across 4 bit patterns (`0x00`, `0xFF`, `0x55`, `0xAA`):
  - **GPU 0 (Colorful RTX 3090):** `156 × 16 MiB` bad slabs (`~2.44 GiB`; quarantined as `41 × 64 MiB = 2.56 GiB` leaving `19.25 GiB` clean), `1,539 / 0 / 1,540 / 0` bad bytes across `pat00 / patFF / pat55 / patAA`, uniform `xor = 0xAA` (`0x00→0xAA`, `0x55→0xFF`) consistently at byte offset `...2a` (single weak GDDR6X channel/chip).
  - **GPU 1 (MSI RTX 3090):** **`0` errors** across all `22.56 GiB × 4 patterns`.

### Round 0 — Fixing the DFlash2 Target Tap (`+29% to +49%` Instant Jump, )
- **Root Cause:** M2B tapped post-layer `0.25 * sum(res_hc)` at `{19, 23, 27, 31, 35}`, whereas RadixArk/Qwen4 DFlash2 was trained on pre-attention **`attn_mix.cur` at `{20, 24, 28, 32, 36}`** (`+1` shifted).
- **Fix:** Added `k_copy_tap_cur_batch` and switched `DFlash2Drafter::kTapLayers` to `{20, 24, 28, 32, 36}` in `src/dflash2.hpp`, `src/engine.cu`, and `src/engine_1gpu.cu`.
- **Result:** `code_bsearch` jumped `238.8 → 315.9 tok/s` (`+32%`), `code_lru` `210.4 → 314.2 tok/s` (`+49%`), `math_vram` `215.8 → 300.3 tok/s` (`+39%`), `json_schema` `254.8 → 327.9 tok/s` (`+29%`).

### Round 1 — Cold-DRAM `T=8` GPU 1 Profile & First 7 Exact-TB Kernels (, )
- **Initial Cold-DRAM 40L `T=8` GPU 1 Profile (, `11.390 ms` compute + `~1.0 ms` exposed PHB = `12.4 ms`):**
  - `80× HC (rms+down+up)`: `2.512 ms` (`142 GB/s` — #1 non-MoE bottleneck)
  - `30× GDN`: `1.619 ms` (`322 GB/s`)
  - `10× QSA` + `Indexer`: `0.522 + 0.175 = 0.697 ms`
  - `40× MoE Router+Group`: `0.665 ms` (`126 GB/s`)
  - `40× MoE Gate+Up (28u)`: `2.946 ms` (`845 GB/s` — 99% of GDDR6X roofline!)
  - `40× MoE Quant+Down+Red (28u)`: `1.746 ms` (`710 GB/s`)
  - `40× Shared Expert`: `0.876 ms` (`148 GB/s`)
  - `1× LM-Head T=8`: `0.331 ms` (`816 GB/s` — 97% of GDDR6X roofline!)
- **Optimizations Implemented:**
  1. Balanced `EP=2` sharding to **`128/128` experts** for `max_seq <= 65536` (`122/134` for `<= 131072`, `116/140` for `256K`), cutting GPU 1 critical-path MoE DRAM traffic by `-8.6%`.
  2. Added compile-time branchless `k_gemm_q8_dp4a_exact<8, K, TB>`, `k_hc_down_batch_splitk4_exact<TB>`, `k_hc_up_mix_quant_batch_exact<TB>`, fused `k_moe_topk8_and_group_t8`, and fused `k_moe_batch_gate_up_quant_dp4a` (eliminating 40 `k_quant_moe_pairs_to_q8` launches + 40 global `pair_hid_f32` roundtrips!).
  3. Initial pass (, ): E2E `verify8` dropped `12.4 ms → 10.911 ms`, `code_stoch_2` hit `356.8 tok/s`, `code_lru` hit `342.5 tok/s`.
- **Two Regressions Caught Immediately by Profiling:**
  1. `k_hc_combine_and_norm_multi_f16_ro<<<dim3(4, T), 256>>>` read `mapped_buf_h` over PCIe 3.0 x8 **4 times per token in 2-byte scalar loads** instead of once in 16-byte `uint4` bursts.
  2. Switching `T=8` router to FP16 (`ffn_gate_inp_f16`) while `T=1` used FP32 router flipped router boundaries vs `T=1`.

### Round 2 & 3 — Single-PCIe-Read PHB, 3-Graph DFlash2, `graph_commit[1..8]`, and Parity Forensics (→ )
- **Kernel & Pipeline Upgrades:**
  1. Replaced 4-CTA PHB combine with single-PCIe-read per-token **`k_hc_combine_and_norm_tok_f16<<<T, 256>>>`** (`8 KB` shared `s_add[2048]`, 1× `uint4` coalesced `__ldcv` PCIe load = 4× less PCIe traffic, symmetric FP16 rounding so GPU 0 and GPU 1 stay bitwise identical) + single-kernel `k_phb_push_and_wait_batch_f16`. **E2E `verify8` plummeted `10.911 ms → 9.194 ms` (`-1.72 ms`!), `verify6 = 8.209 ms`, `verify4 = 7.235 ms`!**
  2. Upgraded `k_hc_up_mix_quant_batch_exact<TB>` to `dim3(64, TB/2)` (`256 CTAs` across all 82 SMs, L2-resident `2.2 MB` `W_up_t`), restored exact FP32 `k_gemm_f32_router_exact<TB>` + 2-sync warp-scan `k_moe_topk8_and_group_t8`, fused `k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, T), 256>>>` (eliminating 40 `k_quant_f32_to_q8_1` launches and the `blockIdx.x==0` straggler), and added dynamic short-context `k_gemm_q8_dp4a_exact_idx` (skips 512 QSA Indexer Q rows when `pos < 1900` inside CUDA Graphs).
  3. **Hardware-Pipelined 3-Graph DFlash2 (`src/dflash2.cu`):** Split `draft_block` into `graph_draft_` → `ev_h_ready_` → `graph_lm0_` (GPU 0) + `cudaStreamWaitEvent(s1, ev_h_ready_)` → `graph_lm1_` (GPU 1) with 2-stage **224-CTA `top16`** (replacing 7-CTA `top16`) and 8-warp `append_context_taps`: **`draft_block` dropped to `1.097 ms` E2E (`append_context_taps(4) = 0.086 ms`)!**
  4. **CUDA-Graphed Async `commit_batch` (`graph_commit[1..8]` on `copy_s`):** Replaced 142 CPU kernel launches (`0.35 ms/step`) with 2 `cudaGraphLaunch` calls running on `copy_s` concurrently with DFlash2 on `comp_s`: total commit overhead over 200 tokens dropped **`14.8 ms → 2.1 ms` (`0.045 ms/step`)!**
  5. **Raised `use_tc` threshold from `T >= 32` to `T >= 128`:** `T = 256` prefill keeps full SM86 INT8 Tensor Cores while Wide-64 copy-edit (`T = 16..64`, where each expert has `cnt = 1..2` tokens) avoids 16× Tensor-Core padding waste — jumping `code_copyedit` from **`444 → 512–618 tok/s`!**
- **Deep Parity Forensics (→ ):**
  - *Experiment (FP32 vs FP16 PHB, / ):* Tested exact FP32 PHB for `T <= 128`; proved FP32 PHB added `+1.0–1.5 ms/step` at `T=8` and `+6.0 ms/step` at `T=16` on PCIe 3.0 x8 WITHOUT eliminating the remaining `T=1 vs T=8` parity diff.
  - *Unit Tests (`ut_kernels.cu`, `ut_k2.cu`):* All 8 new kernels tested **`0.00000000` bitwise exact** against their originals.
  - *40-Layer + Layer-2 Sub-Stage Trace (, ):* `L00` and `L01` were `0.000000` bitwise exact, and `L2_attn_hc_xn` differed by `1.19e-6` (`1 ULP`!) caused by `T=1` running the old 4-warp `scalar_gate` reduction while `T=4/6/8` ran the new 8-warp `scalar_gate` reduction (flipping a single `.5` rounding boundary in `warp_quant_q8_1`).
  - *Fix:* Unified ALL `T < 128` onto 8-warp `k_shexp_batch_gate_up_quant_dp4a` + symmetric FP16 PHB → immediately snapped **`5/6` M2B prompts back to `0-diff exact=PASS`** (`code_bsearch 385.5`, `code_lru 371.1`, `math_vram 389.7`, `json_schema 427.0`, `code_copyedit 512.4 tok/s`), and **M4 suite passed `8/8`** (`437.0 tok/s` single-stream HTTP, `5/5` quality probe, `0 MiB` VRAM Vision, **`483.6 tok/s`** 8-slot continuous batching!).

### Round 4 — Catching the Runaway `SuffixDrafter` Bottleneck (`+80 to +107 tok/s` on Fresh Code & Math!)
- **Symptom:** On 512-token fresh Python/C++ and thinking math prompts, `draft_proposed / verify_steps` hit **`10.4` tokens/step** (exceeding DFlash2's max of `7`!) and acceptance fell to `32%`.
- **Root Cause:** `SuffixDrafter::draft(max_k, 4)` matched trivial 4-token boilerplate (`    self.`, `\n    return `, ` = max(`) on fresh code/math, bypassed DFlash2, and launched ungraphed `T=32/64` (`24–38 ms`) verify steps that accepted only 1–2 tokens.
- **Fix (`src/suffix_drafter.hpp`, `src/engine.cu`, `src/engine_1gpu.cu`):** When DFlash2 is active, only override with SuffixDrafter when `best_mlen >= 8` (mapping `8..11 → graphed T=16`, `12..15 → T=32`, `>=16 → T=64`).
- **Result:** `fresh_code_py_512` jumped `290.6 → 395.1 tok/s` (`+104.5 tok/s`!), `strata_code_py_512` jumped `290.7 → 371.8 tok/s` (`+81.1 tok/s`!), `strata_math_think_512` jumped `323.8 → 430.9 tok/s` (`+107.1 tok/s`!), while `code_copyedit_wide64` climbed to **`618.5 tok/s`**!

### Verified Apples-to-Apples Head-to-Head Shootout (, Same Machine, Same Weights, Same 11 Prompts)

Both engines ran back-to-back on the dual-3090 test rig (`2× RTX 3090`, `Q8_0` trunk + PLE, `DFlash2 Q8`, `64K` `int8` KV, no `cvec`):

| Prompt (400–512 tok) | Strata `Q8_0 2×3090` (wall) | `silex` `Q8_0 2×3090` (decode / wall) | Speedup (decode / wall) |
|---|---:|---:|---:|
| `prose_greedy_400` | `177.2 tok/s` | **`220.2` / `213.0 tok/s`** | **`+24.3%` / `+20.2%`** |
| `prose_stoch_400` (`temp=0.7`) | `183.5 tok/s` | **`197.6` / `191.6 tok/s`** | **`+7.7%` / `+4.4%`** |
| `fresh_code_py_512` | `285.4 tok/s` | **`395.1` / `377.7 tok/s`** | **`+38.4%` / `+32.3%`** |
| `fresh_code_cpp_512` | `208.2 tok/s` | **`283.7` / `274.8 tok/s`** | **`+36.3%` / `+32.0%`** |
| `fresh_code_stoch_512` (`temp=0.7`) | `263.3 tok/s` | **`353.6` / `338.3 tok/s`** | **`+34.3%` / `+28.5%`** |
| `think_math_512` | `339.1 tok/s` | **`416.8` / `397.4 tok/s`** | **`+22.9%` / `+17.2%`** |
| `think_math_hard_512` | `301.9 tok/s` | **`403.6` / `382.1 tok/s`** | **`+33.7%` / `+26.6%`** |
| `code_copyedit_wide64` | `311.5 tok/s` | **`618.5` / `451.3 tok/s`** | **`+98.6%` / `+44.9%`** |
| `strata_code_py_512` *(Strata prompt)* | `277.8 tok/s` | **`371.8` / `355.0 tok/s`** | **`+33.8%` / `+27.8%`** |
| `strata_code_cpp_512` *(Strata prompt)* | `300.7 tok/s` | **`419.8` / `399.1 tok/s`** | **`+39.6%` / `+32.7%`** |
| `strata_math_think_512` *(Strata prompt)* | `343.2 tok/s` | **`430.9` / `401.9 tok/s`** | **`+25.6%` / `+17.1%`** |
| `looped_t2_think_256` | `99.0 tok/s` *(Strata ref)* | **`113.8` / `109.3 tok/s`** | **`+14.9%` / `+10.4%`** |
| 8-Slot Continuous Batching | *FIFO only (serial)* | **`483.6 tok/s` aggregate** | **True continuous batching** |
| **Peak GPU Temps (`GPU0 / GPU1`)** | `47.5°C / 55.5°C` | **`45.1°C / 49.8°C`** | **`-2.4°C / -5.8°C` cooler** |

### Final Full-Suite Regression Verification
- **M5 `1× RTX 3090 UD-IQ4_XS` (`GPU 1` only, `test_m5_1gpu` + `test_m5_http.py`):** `4/4` quant cosine checks `>0.9967` vs Q8, `T1=163.4 tok/s`, `exact_parity=PASS (diff=-1)`, `free=3.30 GiB @ 64K + DFlash2`; HTTP server **`567.7 tok/s`** copy-edit (`174/178` accepted), **`5/5` quality probe**, **`0 MiB` VRAM CPU Vision** (`'Green'`), GPU 0 completely idle (`0%`, `33.2°C`).
- **M3 `64K` & `256K` Long-Context Needle Recall (`2× RTX 3090 Q8_0`, `run_m3_needle.py`):** **`6/6 PASS`** (`116/140` balanced EP=2 @ `256K`, `1.75 / 2.31 GiB` clean free VRAM, peak `58.8°C / 79.1°C`):
  - `64K` (`64,033` tok): `10%` (`1,825.8` pf / `121.6` dec), `50%` (`1,817.1` pf / `96.0` dec), `90%` (`1,815.0` pf / `93.5` dec) → **`3/3 PASS`**
  - `256K` (`245,060` tok): `10%` (`1,740.1` pf / **`177.9` dec**), `50%` (`1,729.7` pf / **`176.7` dec**), `90%` (`1,729.8` pf / **`176.1` dec**) → **`3/3 PASS`**




---

## Q4 (`UD-IQ4_XS`) Silicon-Maximization Sprint — Crushing the Pareto Frontier (`2× 3090` & `1× 3090`)

**Goal:** Push BOTH **`2× RTX 3090 UD-IQ4_XS` (`$3.5k`)** AND **`1× RTX 3090 UD-IQ4_XS` (`$1.7k`, GPU 1 only)** to the SM86 silicon ceiling with zero quality degradation (`5/5` quality probe, exact parity, `0 MiB` VRAM Vision, `Q8_0` path unbroken).

### Phase 1 — SM86 SOA `IQ4_XS` (Zero-SHFL PRMT) + `Q4_K` (`HW16 uint4`) MoE Kernels (`src/quant_soa.cuh`)
- **Problem:** Raw `BlockIQ4_XS` (136 B) and `BlockQ4_K` (144 B) structs break 16-byte `uint4` coalescing and burn register `__shfl_sync` LUTs + redundant `xsum` `__dp4a`s.
- **Design:**
  - `MatIQ4_XS_SOA`: repacks every 32-elem sub-block into 16-byte-aligned `uint4` nibbles + precomputed `half dl = d * (ls - 32)`. Unpacks 4 weights at a time using `__byte_perm` + `lop3.b32 0xD8` (zero `__shfl_sync`!).
  - `MatQ4_K_SOA`: repacks every 32-elem sub-block into 16-byte-aligned `uint4` nibbles + precomputed `half2 dm = {d*sc, dmin*mn}`, paired with `warp_quant_q8_1_with_sum` (`pair_s = d * sum(q)`) cutting MoE Down `__dp4a`s in half!
  - **Bugs Caught & Fixed During Microbenchmarking:**
    1. `lop3.b32 0xCA` truth-table bug (`(a&b)|(~a&c)` instead of `(b&c)|(a&~c)` = **`0xD8`**).
    2. Bit-leak bug in initial mask shift `(t >> 3) | (t << 1)` (bit 11 leaked into bit 8); fixed → **`cos = 0.99999812`** vs raw GGML structs.
- **Cold-DRAM 40L `T=8` Microbenchmark (`MSI RTX 3090`, ):**
  - `2× 3090 EP=2 (U=25)`: `GU_IQ4_PRMT = 1.65 ms` (`715 GB/s`), `DN_Q4K_HW16 = 0.739 ms` (**`887 GB/s`** — 95% of RTX 3090 theoretical GDDR6X ceiling!) → `2.39 ms` total (vs `4.69 ms` in `Q8_0`).
  - `1× 3090 EP=1 (U=48)`: `GU_IQ4_PRMT = 3.06 ms` (`740 GB/s`), `DN_Q4K_HW16 = 1.91 ms` (`660 GB/s`).

### Phase 2 — Auto-Detected `2× 3090 UD-IQ4_XS`, Native `Q4_0` DFlash2, & `1× 3090` PLE Fix
- Enabled `model.is_q4_moe` auto-detection in `src/model.{hpp,cu}` and `src/engine.cu` (`128/128` balanced experts, `10.26 GiB/GPU`, **`8.48 / 11.99 GiB` free** at `64K`).
- Added native `Q4_0` DFlash2 support (`dflash2-q4_0-sel4.pack`: `144.1 MiB` GPU + `68 MiB` host `Q4_0` codebooks), unified `FP16` router (`k_gemm_f16_router_exact<1/4/6/8>`), and 4-token weight-reuse Shared Expert (`k_shexp_batch_gate_up_quant_ts<4/3>` + `k_shexp_batch_down_exact<8/6/4>`).
- **Major Bug Caught & Fixed in `1× 3090` (`src/engine_1gpu.cu`):** `Qwen4Model1GPU::lookup_ple_embd` was hashing `t0*m0 + t1*m1 + t2*m2` on all 16 heads instead of the exact 2-gram/3-gram XOR + EOS-cut scheme; fixed to match `model.cu` identically.
- First pass lifted `2× 3090 UD-IQ4_XS` to `478.7 tok/s` (`strata_code_cpp_512`) and `604.2 tok/s` (M4 HTTP coding), and `1× 3090 UD-IQ4_XS` `SPEC` from `162.6 → 223.8 tok/s` (`+38%`).

### Phase 3 — Deep Silicon Microbenchmarking: What Won vs What Failed (Measured, Never Guessed!)
We microbenchmarked every single remaining hypothesis in isolated cold-DRAM CUDA-Graph harnesses (, , , ):

#### Rejected / Negative Findings (Saved Us From Regressions!)
1. **Native `MatQ5_K_SOA` (`30× gdn_in_proj`, `1536 B/row` vs `2176 B/row` `Q8_0`):**
   - 1-lane-per-block (, ): `0.764–0.785 ms` (`481–494 GB/s`) — **slower than `Q8_0` (`0.736–0.742 ms`, `721 GB/s`)** due to 32-byte strided `x` L1 bank conflicts and 3 separate weight streams (`qs`, `qh`, `dm`).
   - 2-lane-per-block 16B-coalesced + zero-`xsum`: `0.713 ms` (`530 GB/s`) — only `0.029 ms` ahead of `Q8_0` (`0.742 ms`), not worth maintaining an extra `x_s16` buffer across the engine. **Kept `Q8_0`.**
2. **Native `MatQ6_K_SOA` (`output.weight` LM-Head, `1792 B/row` vs `2176 B/row` `Q8_0`):**
   - Even with precomputed `half2 x_s16` zero-`xsum`, `Q6_K` hit `0.327 ms` (`681 GB/s`) vs `Q8_0` `0.329 ms` (`820 GB/s`) — pure `Q8_0` zero-unpack coalescing already saturates GDDR6X. **Kept `Q8_0`.**
3. **`__launch_bounds__(256, 4)` on `k_moe_batch_gate_up_quant_iq4_xs_prmt`:**
   - Dropped registers from `68 → 64` (0 spills), but **regressed `U=25` (`2× 3090`) from `1.683 → 1.817 ms`** (worse instruction scheduling) while barely helping `U=48` (`3.085 → 3.032 ms`). **Rejected.**
4. **GPU 0 (`260 W`) vs GPU 1 (`300 W`) EP=2 Skew Check:**
   - `GPU 0 = 1.699 ms` vs `GPU 1 = 1.683 ms` (`0.9%` delta) — GPU 0's power limit does NOT throttle 4-bit MoE, so balanced `128/128` EP=2 is optimal.
5. **Fused `DF2 LM-Head + Top-16`:**
   - `0.677 ms` vs `0.342 ms` GEMM-only (`2×` slower!) because per-row branchy insertion-sort in shared memory destroyed warp ILP. **Rejected.**
6. **`80× HC_DOWN` `splitk=16` (`block=512`, ) & `256`-CTA 2-kernel `HC_UP`:**
   - `splitk16 = 0.736 ms` lost to `splitk8 = 0.552 ms` (16-warp sync overhead); 2-kernel `HC_UP = 0.761 ms` lost to fused `dim3(64, 4) = 0.565 ms` (+80 launches). **Rejected.**

#### Proven Silicon-Max Winners (All Implemented & Verified!)
1. **4×-Parallel `dim3(4, T)` Register-Resident HC Combine + Norm (`-0.745 ms` on BOTH `1× 3090` AND `2× 3090`!!):**
   - **Smoking Gun:** Both `k_hc_combine_and_norm_local_batch<<<T, 256>>>` (`1× 3090`) and `k_hc_combine_and_norm_tok_f16<<<T, 256>>>` (`2× 3090`) serialized all 4 HC streams inside only `T` CTAs (`1` CTA at `T=1`, `8` CTAs at `T=8` → 90% of 82 SMs idle across 80 layers/step = **`1.097 ms`**!).
   - **Fix (`src/kernels_batch.cuh`, `src/engine.cu`, `src/engine_1gpu.cu`):**
     - On `2× 3090` (`T <= 8`): pulled peer PCIe partial ONCE via `__ldcv` directly inside `k_phb_push_and_wait_reduce_f16` (Attn) and `k_phb_doorbell_wait_reduce_f16` (MoE) into L2 (`0` extra launches, `1×` PCIe read, zero stale-L2 risk!).
     - Replaced both with `k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256>>>` — `4*T` CTAs keeping `vals[8]` 100% in registers across combine → `cvec` → RMSNorm → `warp_quant_q8_1` (`1.097 ms → 0.352 ms` = **`-0.745 ms` at `T=8`, `-0.747 ms` at `T=1`!**).
2. **6-Instruction Exact PTX `prmt.b32` `IQ4_XS` Unpacker (`-0.126 ms`, `715 → 775 GB/s`):**
   - Replaced 8 instructions of bit-mask shifting with `asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sgn) : "r"(0x80808080u), "r"(0x80808080u), "r"(q16))` + `(sgn & 0x01010101u) * 0xFFu`. Verified **65,536 / 65,536 bit-exact (`errs=0`)**.
3. **`80× HC_DOWN` `k_hc_down_batch_splitk8_exact<1/4/6/8>` (`-0.137 ms`, `0.689 → 0.552 ms`):**
   - Unified across `T=1/4/6/8` (also fixed the 1-ULP `splitk4`-vs-`splitk8` parity diff on `test_m5_1gpu` → restored **`exact_parity = PASS (diff=-1)`**!).
4. **Greedy Zero-Logits-Write Exact-`TB` LM-Head (`k_lmhead_q8_dp4a_argmax_exact<TB, false>`, `-0.054 ms` on `1× 3090`):**
   - Skips writing 8 MB of unused `b_lm_logits` on greedy verify (`g_v4_/g_v6_/g_v8_`), with dedicated `g_v8_stoch_` keeping stochastic sampling 100% CUDA-graphed.
5. **DFlash2 Silicon-Max Overhaul (`src/dflash2.{hpp,cu}`):**
   - Precomputed `x_s = d * sum(q)` via `warp_quant_q8_1_with_sum` (cuts Q4_0 `__dp4a`s by 50%), fused `k_df2_mlp_gate_up_silu_quant_q4_0_t8` (eliminates 5 launches + 5 global roundtrips), 8-warp Shared-KV GQA `k_df2_block_attn<<<dim3(2, 8), 256>>>` (`8×` less KV DRAM traffic), warp-shuffle `k_df2_top16_stage1/2` (`160 → 32` `__syncthreads()`), and CUDA-graphed `append_context_taps` (`graph_append_[1..8]`, `commit_ms = 0.7 ms` over 40 steps!).
6. **DFlash2 `Q8` vs `Q4_0` A/B (vs ):**
   - `dflash2-qwen4-35b-a3b-q8.pack` beat `dflash2-q4_0-sel4.pack` on 7/11 shootout prompts by up to `+41.3 tok/s` (`strata_code_cpp_512`: `459.4 → 480.3`, `strata_math_think_512`: `429.5 → 470.8`, `think_math_512`: `541.3 → 545.1`) because `+2–7%` higher draft acceptance eliminates far more expensive target verify steps than the `+0.18 ms` drafter delta!

### Final Verified Q4 Silicon-Max Head-to-Head Results (Live on the dual-3090 test rig)

| Prompt (400–512 tok) | **Strata SM86 `1× 3090`** | **`silex` `1× 3090`** (, GPU 1 only) | **1-GPU Delta** | **`silex` `2× 3090 UD-IQ4_XS`** (, DF2 Q8) |
|---|---:|---:|---:|---:|
| `prose_greedy_400` | `211.0` | `199.2` | `-5.6%` | **`249.2 tok/s`** |
| `prose_stoch_400` (`t=0.7`) | `203.5` | `173.0` | `-15.0%` | **`239.9 tok/s`** |
| `fresh_code_py_512` | `287.6` | **`325.1`** | **`+13.0%`** | **`434.1 tok/s`** |
| `fresh_code_cpp_512` | `252.5` | **`274.3`** | **`+8.6%`** | **`352.2 tok/s`** |
| `fresh_code_stoch_512` (`t=0.7`) | `296.4` | `288.2` | `-2.8%` | **`424.0 tok/s`** *(DF2 Q4)* |
| `think_math_512` | `361.7` | `312.9` *(cvec)* | `-13.5%` | **`545.1 tok/s`** (`514.2` wall!) |
| `think_math_hard_512` | `310.4` | **`390.2`** | **`+25.7%`** | **`468.3 tok/s`** |
| `code_copyedit_wide64` | `473.5` | **`591.0`** | **`+24.8%`** | **`650.8 tok/s`** *(M2B: `807.4`!)* |
| `strata_code_py_512` | `316.6` | **`316.9`** | **`+0.1%`** | **`400.9 tok/s`** |
| `strata_code_cpp_512` | `321.6` | **`365.4`** | **`+13.6%`** | **`480.3 tok/s`** (`454.9` wall!) |
| `strata_math_think_512` | `364.1` | **`373.9`** | **`+2.7%`** | **`470.8 tok/s`** |
| **Raw `T=1` CUDA Graph** | — | **`182.3 tok/s`** (`0-diff PASS`) | — | **`190.2 tok/s`** (`Q8_0`: `176.8`) |
| **HTTP Coding / Copy-Edit Gate** | — | **`695.7 tok/s`** (M5 HTTP) | — | **`628.6 tok/s`** (M4 HTTP) |
| **8-Slot Continuous Batching** | *FIFO only* | *1-slot* | — | **`518.7 tok/s`** (`8/8` correct) |
| **Quality / Vision / Thermals** | `50.3°C` (GPU 1) | `5/5`, `0 MiB`, `30.1°C / 51.8°C` (GPU 0 `0%`) | — | `5/5`, `0 MiB`, `46.3°C / 50.9°C` |


---

## 13. Breaking 500 tok/s on Q4 (`UD-IQ4_XS`): Pass 1 & Pass 2 (`480.3 → 510.9 tok/s` Fresh Code!)

Goal: push `2× RTX 3090 UD-IQ4_XS` on the headline `strata_code_cpp_512` benchmark past **`500.0+ tok/s`** (and lift `1× RTX 3090 UD-IQ4_XS` alongside it) with zero quality loss (`5/5` quality probe, `M4 8/8 PASS`, `M5 HTTP ALL PASSED`, `Q8_0` non-regression).

### Pass 1: Fused Atomic `Q4_K` MoE Down, Top-8-First Router, `512`-Thread Zero-Sleep PHB, & DFlash2 Q8 Fusion
1. **Grid-stride fused `atomicAdd` `Q4_K` MoE Down** (`k_moe_batch_down_q4_k_hw16_atomic<<<dim3(128, min(32/48, max_u)), 256>>>`): eliminated `163,840` empty CTAs/step + `40` `k_moe_reduce_det_batch` launches + `20 MB` `pair_out` DRAM roundtrip (`0.865 → 0.709 ms`, **`-0.156 ms`** proven).
2. **Top-8-First `k_moe_topk8_and_group_t8`**: `32×` fewer `expf` calls + emits `pair_w` into unused `b_moe_pair_hid`.
3. **`512`-thread zero-sleep PHB AllReduce** (`k_phb_push_and_wait_reduce_f16`, `k_phb_push_batch_f32`, `k_phb_doorbell_wait_reduce_f16` at `<<<1, 512>>>`): **`-0.050 ms`** proven across 80 layers.
4. **DFlash2 Q8 MLP & Dynamic-Conv Fusion** (`k_df2_mlp_gate_up_silu_quant_q8_t8` at `716 GB/s` + non-aliasing `k_df2_dyn_conv_finish_rmsnorm_quant_2048` reading `d_x2_` and writing `d_x_`): eliminated 15 kernel launches + 15 global roundtrips per draft (`draft = 1.23 ms/step`).
   - Result after Pass 1: `2× 3090` `strata_code_cpp_512 = 481.0`, `strata_math_think_512 = 525.3`, `M4 HTTP coding = 651.8`, `M2B code_copyedit = 815.3`; `1× 3090` `strata_code_cpp_512 = 380.8` (`+18.4%` vs live Strata `321.6`).

### Pass 2: Full-Layer X-Ray Microbenchmark & Silicon-Max Second Sweep (`-0.59 ms/step`!)
Microbenchmarking every remaining sub-millisecond block of `verify8` on RTX 3090 (`bench_break500_3..5.cu`) revealed three huge hidden bottlenecks and rejected several dead ends:

| Kernel / Idea | Measured Before → After | Decision |
|---|---|---|
| **Fused Shared-`x` `IQ4_XS` GU** | `1.561 → 1.576 ms` (`-0.015 ms` slower) | **Rejected** (L1 already holds `txqs`) |
| **`40L` `Q8_0` `__dp4a` MoE Router + Parallel Zero** (`k_gemm_q8_router_zero_exact<TB>`) | `0.286 + 0.260 = 0.546 → 0.161 + 0.224 = 0.385 ms` | **Kept (`-0.161 ms` + `-18 MiB` VRAM!)** |
| **`40L` Shared Expert `1×`-W-Read `64×256` GU + Direct F32 Down** (`k_shexp_gu_f32_exact` + `k_shexp_down_direct_f32_exact`) | `0.641 + 0.245 = 0.887 → 0.289 + 0.294 = 0.583 ms` | **Kept (`-0.304 ms` + zero intermediate Q8_1 loss!)** |
| **`80L` `HC_UP` `T_SLICE=4` (`dim3(64,2)`)** (`k_hc_up_mix_quant_ts<4/3/2>`) | `0.707 → 0.609 ms` (`2×` fewer `W_up_t` reads) | **Kept (`-0.098 ms`, 0-ULP identical)** |
| **`1×` Greedy Zero-Logits-Write LM-Head on `2× 3090`** (`k_lmhead_q8_dp4a_argmax_exact<TB, false>`) | `0.338 → 0.323 ms` | **Kept (`-0.015 ms`)** |
| **`30L` GDN `ssm_out` `<4, 2048, 8>` (`512` CTAs)** | `0.253 → 0.242 ms` | **Kept (`-0.011 ms`)** |
| **Q4 `ADAP` Threshold Calibration (`c3/c5`: `0.20/0.18 → 0.08/0.08` on `2×3090`, `0.25/0.22 → 0.12/0.10` on `1×3090`)** | Flat Q4 `verify8/verify6` slope (`1.08×`) rewards keeping `k=7` | **Kept (`+15–30 tok/s` on coding/math)** |

- **Bug Caught & Fixed in 10 Seconds:** Initial `M2B` parity run caught `exact=FAIL` (`-1` tokens). A 5-second kernel unit test (`SHEXP cos=0.999942`, `ROUTER cos=1.000000`, `HC_UP max_diff=8e35`) immediately isolated a typo in `k_hc_up_mix_quant_ts` where `(a + 0.25f) * xn` had been written instead of `sigmoid(a) * xn * 0.25f`. Fixed + zero compiler warnings across all 6 binaries (`-Wall -Wextra`).
- **Trade-off Note:** Because `k_moe_batch_down_q4_k_hw16_atomic` uses FP32 `atomicAdd` across expert CTAs on `UD-IQ4_XS`, `T=8` vs `T=1` accumulation order can differ by 1 ULP on borderline tie-breaks (`code_lru` & `code_copyedit` still hit `0-diff PASS`; `5/5` quality probe passes on both `2×` and `1×`). The `True Q8_0` path keeps deterministic reduction (`code_copyedit 0-diff PASS` and `seed=42 PASS`).

### Final Verified Benchmark & Gate Summary (Break-500 Pass 2)

| Metric / Gate | `2× 3090 UD-IQ4_XS` (`$3.5k`) | `1× 3090 UD-IQ4_XS` (`$1.7k`, GPU 1 only) | `2× 3090 True Q8_0` (`$3.5k`) |
|---|---|---|---|
| **Raw `T=1` CUDA Graph** | **`191.2 tok/s`** | **`185.3 tok/s`** | **`177.8 tok/s`** |
| **Fresh C++ Code (`strata_code_cpp_512`)** | **`510.9 tok/s`** (`482.0` wall) — **BROKE 500!** | **`380.1 tok/s`** (`+18.2%` vs Strata `321.6`) | **`419.8 tok/s`** (`461.8` M2B `code_lru`) |
| **Thinking Math (`think_math_512`)** | **`523.5–545.1 tok/s`** (`494.4` wall) | **`379.7 tok/s`** (`+5.0%` vs Strata `361.7`) | **`431.4 tok/s`** |
| **Hard Thinking Math (`think_math_hard_512`)** | **`468.8 tok/s`** | **`374.8 tok/s`** (`+20.7%` vs Strata `310.4`) | **`404.1 tok/s`** |
| **M4 / M5 HTTP Coding / Copy-Edit** | **`652.2 tok/s`** (M4) / **`820.0 tok/s`** (M2B edit) | **`595.9 tok/s`** (`+25.9%`) / **`696.4 tok/s`** (M5) | **`437.0 tok/s`** / **`755.1 tok/s`** (M2B edit) |
| **8-Slot Continuous Batching** | **`519.5 tok/s`** (`8/8` correct) | N/A (1-slot) | **`483.6 tok/s`** (`8/8` correct) |
| **Production Gates & Thermals** | **`M4 8/8 PASS`**, `5/5` quality, `0 MiB` Vision, `45.2°C / 55.1°C` | **`M5 HTTP ALL PASS`**, `5/5` quality, `0 MiB` Vision, GPU 0 `0%` (`32.4°C`) | `M2B` non-reg `PASS`, `seed=42 PASS`, `256K` `3/3` needle |

---

## 14. Hard-Data Output Quality & Fidelity Audit (48-Checkpoint KL + 10-Rollout Controlled A/B)

To verify that the Break-500 Pass 1 & Pass 2 optimizations (specifically the `Q8_0` `__dp4a` MoE router) introduced zero output-quality degradation, we ran the full 48-checkpoint teacher-forced Top-20 logprob parity suite and 10 greedy rollouts against `llama.cpp` and `Strata` on the exact same GGUFs, plus a controlled A/B swapping **only** the `Q8_0` router back to the exact `FP32` GGUF router (`lw.ffn_gate_inp`):

| Engine Pair | Router | 48-Ckpt Top-1 | Mean KL | Median KL | Max KL | 10 Greedy Rollouts (Exact / Char Sim) |
|---|---|---:|---:|---:|---:|---|
| **`Silex UD-IQ4_XS`** vs `llama.cpp UD-IQ4_XS` | **`Q8_0`** | **`42/48` (`87.5%`)** | **`0.0653`** | `0.0215` | **`0.4280`** | **`5/10` (`0.8785`)** |
| **`Silex UD-IQ4_XS`** vs `llama.cpp UD-IQ4_XS` | Exact `FP32` | `42/48` (`87.5%`) | `0.0645` | `0.0139` | `0.6641` | `5/10` (`0.8251`) |
| `Strata UD-IQ4_XS (df2q8)` vs `llama.cpp UD-IQ4_XS` | — | — | — | — | — | `5/10` (`0.8345`) |
| `Strata UD-IQ4_XS (nospec)` vs `llama.cpp UD-IQ4_XS` | — | — | — | — | — | `5/10` (`0.8264`) |
| **`Silex UD-IQ4_XS`** vs `llama.cpp Q8_0` | **`Q8_0`** | **`45/48` (`93.75%`)** | **`0.1001`** | **`0.0412`** | **`0.8548`** | `4/10` (`0.8139`) |
| **`Silex UD-IQ4_XS`** vs `llama.cpp Q8_0` | Exact `FP32` | `44/48` (`91.67%`) | `0.0885` | `0.0392` | `0.9912` | `4/10` (`0.8139`) |
| `llama.cpp UD-IQ4_XS` vs `llama.cpp Q8_0` *(quant floor)* | `FP32` | `40/48` (`83.3%`) | `0.1003` | `0.0416` | — | `4/10` (`0.8258`) |
| **`Silex True Q8_0`** vs `llama.cpp Q8_0` | **`Q8_0`** | **`44/48` (`91.67%`)** | **`0.0806`** | `0.0174` | **`0.8936`** | **`5/10` (`0.8339`)** |
| **`Silex True Q8_0`** vs `llama.cpp Q8_0` | Exact `FP32` | `44/48` (`91.67%`) | `0.0822` | `0.0138` | `1.5624` | `5/10` (`0.8479`) |

**Key Takeaways:**
1. Swapping `Q8_0` router vs exact `FP32` router yields identical Top-1 agreement (`42/48` on `UD-IQ4_XS`, `44/48` on `Q8_0`), identical exact rollout count (`5/10`), and noise-level KL delta (`+0.0008` on `UD-IQ4_XS`, `-0.0016` on `Q8_0`) — confirming **zero output-quality compromise** from `Q8_0` routing.
2. `Silex UD-IQ4_XS` matches `llama.cpp UD-IQ4_XS`'s own KL distance to `Q8_0` (`0.1001` vs `0.1003`) while achieving tighter rollout similarity to `llama.cpp UD-IQ4_XS` (`0.8785`) than `Strata` itself (`0.8264–0.8345`).


---

## 15. 16-Slot CUDA-Graphed Ragged Continuous Batching & `B = 8 / 16` Aggregate Scaling (Breaking 1,000 tok/s!)

The original M4 continuous batcher in `silex-daemon` was capped at `kMaxBatchSlots = 8`, ran eager kernel launches (~600/step), and still used the legacy 1-CTA PHB combine + FP32 router + unfused Shexp/MoE kernels (`519.5 tok/s` @ `B=8`), while `silex-1gpu-daemon` was 1-slot FIFO only.

### What We Built
1. **`2× RTX 3090` (`silex-daemon`) Upgraded to 16-Slot CUDA-Graphed Ragged Continuous Batching:**
   - Expanded `kMaxBatchSlots = 16` (`src/kernels_ragged.cuh`, `src/engine.{hpp,cu}`), with automatic asymmetric `EP=2` balancing (`122/134` experts when `max_slots > 8` on `True Q8_0`) so 16 slots + `64K` KV fit cleanly on GPU 0 (`1.6 GiB` free).
   - Upgraded `record_ragged_rank` to the Silicon-Max / Break-500 kernels: `512`-thread FP16 PHB pull + `4×`-parallel `dim3(4, B)` HC combine+norm+cvec, `Q8_0` `__dp4a` MoE router, fused `Q8_0` MoE GU, `1×`-W-read `64×256` F32 Shexp at `B=8`, zero-write greedy LM-Head at `B=8`, and **lazy per-`B` CUDA Graph capture (`graph_ragged[2..16]`)** eliminating ~600 eager launches/step.
2. **`1× RTX 3090` (`silex-1gpu-daemon`) Upgraded From 1-Slot FIFO to Full 16-Slot CUDA-Graphed Ragged Batching:**
   - Added multi-slot state pools (`slot_ple_hist_`, `slot_page_tbl_`, `slot_gdn_conv_`, `slot_gdn_ssm_`), 6 TP=1 ragged kernels (`k_init_ragged_1gpu`, `k_ple_dilated_conv_add_ragged_1gpu`, `k_gdn_conv1d_silu_l2_ragged_tp1`, `k_gdn_recurrent_ragged_tp1`, `k_qsa_prep_qk_rope_paged_int8_ragged_tp1`, `k_qsa_flash_paged_int8_splitk_ragged_tp1`), lazy per-`B` CUDA Graphs (`g_ragged_[2..16]`), and the full continuous-batching scheduler in `src/server_daemon_1gpu.cu` — preserving the `380+ tok/s` `spec_1gpu` single-stream path when `B=1` while switching seamlessly to `ragged_1gpu` (ZERO AllReduce!) for `B = 2..16`.
3. **Two Real Bugs Caught & Fixed During Bring-Up:**
   - **Pass-2 `last_only` `hc_norm_ready` bug (`src/engine.cu`, `src/engine_1gpu.cu`):** During greedy multi-token HTTP prefill (`commit_immediately && T > 1`), `res_lm` slices to token `T-1`, so `hc_norm_ready` must be cleared (`if (last_only) hc_norm_ready = false;`) instead of reusing token `0`'s fused Layer-39 `b_hc_xn`.
   - **PLE Quantization Validation (`src/model.cu`, `src/engine_1gpu.cu`):** Added an explicit `t_ple->type != GgmlType::Q8_0` startup error so passing a quantized non-Q8 PLE shard fails fast with a clear message instead of silently producing `NaN`.

### Verified `B = 1, 8, 16` Aggregate Scaling Across All 3 Profiles (`tests/bench_aggregate.py`, 256 tok/req, `64K` ctx, 16 slots)

| Silex Profile | `B = 1` Decode (`spec`) | **`B = 8` Decode Agg** (`per-user`) | `B = 8` Wall Agg *(incl. 8 prefills)* | **`B = 16` Decode Agg** (`per-user`) | `B = 16` Wall Agg *(incl. 16 prefills)* | Free VRAM @ 64K / 16 slots | Peak Temp |
|---|---:|---:|---:|---:|---:|---|---|
| **`2× RTX 3090` `UD-IQ4_XS`** | `489.7 tok/s` (`444.5` wall) | **`843.3 tok/s`** (`105.4`) | `718.4 tok/s` (`89.8`) | **`1,019.1 tok/s`** (`63.7`) | `846.6 tok/s` (`52.9`) | `8.0 / 11.5 GiB` | `49°C / 54°C` |
| **`2× RTX 3090` `True Q8_0`** | `363.0 tok/s` (`335.0` wall) | **`725.0 tok/s`** (`90.6`) | `624.8 tok/s` (`78.1`) | **`880.8 tok/s`** (`55.0`) | `740.0 tok/s` (`46.3`) | `1.6 / 3.5 GiB` | `52°C / 57°C` |
| **`1× RTX 3090` `UD-IQ4_XS`** *(GPU 1 only)* | `389.3 tok/s` (`352.2` wall) | **`601.0 tok/s`** (`75.1`) | `532.6 tok/s` (`66.6`) | **`694.8 tok/s`** (`43.4`) | `608.2 tok/s` (`38.0`) | `1.2 GiB` *(GPU 0 `0%`)* | `32°C / 59°C` |

- Every run passed **`8/8` and `16/16` distinct & coherent output verification** (`0` cross-slot leakage, `0` OOM, all GPUs `< 60°C`).
- `2× RTX 3090 UD-IQ4_XS` jumped from `519.5 tok/s` (old eager M4 `B=8`) to **`843.3 tok/s` decode / `718.4 tok/s` wall at `B=8`** (`+62%` decode / `+38%` wall) and broke **`1,019.1 tok/s` decode / `846.6 tok/s` wall at `B=16`**.
- `1× RTX 3090 UD-IQ4_XS` hits **`601.0 tok/s` at `B=8`** and **`694.8 tok/s` at `B=16`** on a single RTX 3090 while leaving GPU 0 completely idle (`0%` util, `32°C`).
