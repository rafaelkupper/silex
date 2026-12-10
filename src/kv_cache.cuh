#pragma once

#include "kernels_batch.cuh"
#include "kernels_layers.cuh"
#include "kernels_q8.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

static constexpr int kKvPageSize     = 128;  // 128 tokens per physical KV page
static constexpr int kIdxBlockSize   = 4;    // QSA compress_ratio = 4 tokens per indexer block
static constexpr int kIdxBlocksPerPg = kKvPageSize / kIdxBlockSize; // 32 compressed blocks/page
static constexpr int kIdxHeads       = 4;
static constexpr int kIdxDim         = 128;
static constexpr int kIdxTopBlocks   = 512;  // 512 * 4 = 2048 selected tokens!
static constexpr int kIdxSinkBlocks  = 4;    // First 16 tokens always kept (attention sinks)
static constexpr int kIdxLocalBlocks = 32;   // Last 128 historical tokens always kept

// Symmetric int8 quantize 32 floats across a warp -> int8[32] + half scale
static __device__ __forceinline__ void warp_quant_int8_h(
    float val,
    int8_t* __restrict__ dst_qs,
    half*   __restrict__ dst_d,
    int lane
) {
    float amax = warp_max_broadcast(fabsf(val));
    float d    = amax * (1.0f / 127.0f);
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    q = max(-127, min(127, q));
    dst_qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) *dst_d = __float2half(d);
}

// =============================================================================
// 1. Paged int8 QSA KV Prep (RMSNorm + Partial NeoX RoPE + Symmetric int8 Store)
// =============================================================================

// T=1 Paged int8 QSA Prep (CUDA Graph safe: reads pos from pkt!)
// Launch: grid = 9, block = 256 (0..7 = Q heads, 8 = K + V head)
static __global__ void k_qsa_prep_qk_rope_paged_int8_t1(
    const float* __restrict__ qkv_buf,    // [4608]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    float*  __restrict__ q_out,           // [8, 256]
    float*  __restrict__ gate_out,        // [8, 256]
    int8_t* __restrict__ k_qs_pool,       // [max_pages * 128, 256]
    half*   __restrict__ k_d_pool,        // [max_pages * 128, 8]
    int8_t* __restrict__ v_qs_pool,       // [max_pages * 128, 256]
    half*   __restrict__ v_d_pool,        // [max_pages * 128, 8]
    const int32_t* __restrict__ page_tbl, // [max_pages]
    const StepInputPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x; // 0..8
    const int d    = threadIdx.x;
    const int wid  = d >> 5;     // 0..7 (8 Q8 blocks of 32 dims)
    const int lane = d & 31;
    const bool is_q = (blk < 8);
    const int pos  = pkt->params.pos;

    const float* src = is_q ? (qkv_buf + blk * 512) : (qkv_buf + 4096);
    const float* nw  = is_q ? q_norm_w : k_norm_w;

    const size_t phys_tok = size_t(page_tbl[pos >> 7]) * kKvPageSize + (pos & 127);

    if (is_q) {
        gate_out[blk * 256 + d] = qkv_buf[blk * 512 + 256 + d];
    } else {
        float vv = qkv_buf[4352 + d];
        warp_quant_int8_h(vv, v_qs_pool + phys_tok * 256 + wid * 32, v_d_pool + phys_tok * 8 + wid, lane);
    }

    float x = src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[256];
    __shared__ float inv_rms;
    if (d == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float inv_freq = exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
        float angle = float(pos) * inv_freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[blk * 256 + d] = out_v;
    } else {
        warp_quant_int8_h(out_v, k_qs_pool + phys_tok * 256 + wid * 32, k_d_pool + phys_tok * 8 + wid, lane);
    }
}

// Batched Paged int8 QSA Prep for T=1..256 (templated TP=1 / TP=2, CUDA Graph safe!)
// Launch: grid = dim3((16/TP) + (2/TP), T), block = 256
template <int TP = 2, typename PktT = BatchInputPacket>
static __global__ void k_qsa_prep_qk_rope_paged_int8_batch(
    const float* __restrict__ qkv_buf,    // [T, 9216/TP]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    float*  __restrict__ q_out,           // [T, 16/TP, 256]
    float*  __restrict__ gate_out,        // [T, 16/TP, 256]
    int8_t* __restrict__ k_qs_pool,       // [max_pages * 128, 2/TP, 256]
    half*   __restrict__ k_d_pool,        // [max_pages * 128, 2/TP, 8]
    int8_t* __restrict__ v_qs_pool,       // [max_pages * 128, 2/TP, 256]
    half*   __restrict__ v_d_pool,        // [max_pages * 128, 2/TP, 8]
    const int32_t* __restrict__ page_tbl, // [max_pages]
    const PktT* __restrict__ pkt,
    float eps,
    float rope_base
) {
    constexpr int kQHds  = 16 / TP;
    constexpr int kKVHds = 2 / TP;
    constexpr int kQDim  = kQHds * 256;
    constexpr int kQkv   = kQHds * 512 + kKVHds * 512;
    constexpr int kKOff  = kQHds * 512;
    constexpr int kVOff  = kKOff + kKVHds * 256;

    const int blk  = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;
    const bool is_q = (blk < kQHds);
    const int kv_h  = (kKVHds == 1) ? 0 : (blk - kQHds);
    const int pos  = pkt->pos + t;

    const float* qkv_t = qkv_buf + size_t(t) * kQkv;
    const float* src   = is_q ? (qkv_t + blk * 512) : (qkv_t + kKOff + kv_h * 256);
    const float* nw    = is_q ? q_norm_w : k_norm_w;

    const size_t phys_tok = size_t(page_tbl[pos >> 7]) * kKvPageSize + (pos & 127);

    if (is_q) {
        gate_out[size_t(t) * kQDim + blk * 256 + d] = qkv_t[blk * 512 + 256 + d];
    } else {
        const size_t v_base = (phys_tok * kKVHds + kv_h) * 256;
        const size_t s_base = (phys_tok * kKVHds + kv_h) * 8;
        warp_quant_int8_h(qkv_t[kVOff + kv_h * 256 + d], v_qs_pool + v_base + wid * 32, v_d_pool + s_base + wid, lane);
    }

    float x = src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[256];
    __shared__ float inv_rms;
    if (d == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float inv_freq = exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
        float angle = float(pos) * inv_freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[size_t(t) * kQDim + blk * 256 + d] = out_v;
    } else {
        const size_t k_base = (phys_tok * kKVHds + kv_h) * 256;
        const size_t s_base = (phys_tok * kKVHds + kv_h) * 8;
        warp_quant_int8_h(out_v, k_qs_pool + k_base + wid * 32, k_d_pool + s_base + wid, lane);
    }
}

// =============================================================================
// 2. QSA Lightning Indexer (RMSNorm + Partial RoPE + 4-Token Mean Pool + Top-512)
// =============================================================================

// Prep Indexer Q[T, 4, 128] -> Q8_1 AND K[T, 128] -> F32 (for rollback-safe commit into 4-token pool!)
// Launch: grid = dim3(5, T), block = 128 (blk 0..3 = Q heads, blk 4 = K head)
static __global__ void k_qsa_idx_prep_qk_batch(
    const float* __restrict__ idx_qk_buf, // [T, 640] (Q[0..511], K[512..639])
    const float* __restrict__ q_norm_w,   // [128]
    const float* __restrict__ k_norm_w,   // [128]
    int8_t* __restrict__ idx_q_qs,        // [T, 4, 128]
    float*  __restrict__ idx_q_d,         // [T, 4, 4]
    float*  __restrict__ idx_k_f32,       // [T, 128]
    const int32_t* __restrict__ pos0_ptr, // points to pkt->pos (works for both StepInputPacket & BatchInputPacket!)
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x; // 0..4
    const int t    = blockIdx.y; // 0..T-1
    const int d    = threadIdx.x;// 0..127
    const int wid  = d >> 5;     // 0..3
    const int lane = d & 31;
    const bool is_q = (blk < 4);
    const int pos  = *pos0_ptr + t;

    const float* src = idx_qk_buf + size_t(t) * 640 + blk * 128;
    const float* nw  = is_q ? q_norm_w : k_norm_w;

    float x = src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[128];
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float inv_freq = exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
        float angle = float(pos) * inv_freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        size_t q_off = (size_t(t) * 4 + blk) * 128 + wid * 32;
        size_t d_off = (size_t(t) * 4 + blk) * 4 + wid;
        warp_quant_q8_1(out_v, idx_q_qs + q_off, idx_q_d + d_off, lane);
    } else {
        idx_k_f32[size_t(t) * 128 + d] = out_v;
    }
}

// Fused QSA QKV + Indexer QK Prep (templated TP=1 / TP=2, -10 kernel launches!)
// TP=1: grid = dim3(23, T), row=9856; TP=2: grid = dim3(14, T), row=5248.
template <int TP = 2, typename PktT = BatchInputPacket>
static __global__ void k_qsa_prep_fused_batch(
    const float* __restrict__ qkv_idx_buf,// [T, 9216/TP + 640]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    const float* __restrict__ iq_norm_w,  // [128]
    const float* __restrict__ ik_norm_w,  // [128]
    float*  __restrict__ q_out,           // [T, 16/TP, 256]
    float*  __restrict__ gate_out,        // [T, 16/TP, 256]
    int8_t* __restrict__ k_qs_pool,       // [max_pages * 128, 2/TP, 256]
    half*   __restrict__ k_d_pool,        // [max_pages * 128, 2/TP, 8]
    int8_t* __restrict__ v_qs_pool,       // [max_pages * 128, 2/TP, 256]
    half*   __restrict__ v_d_pool,        // [max_pages * 128, 2/TP, 8]
    int8_t* __restrict__ idx_q_qs,        // [T, 4, 128]
    float*  __restrict__ idx_q_d,         // [T, 4, 4]
    float*  __restrict__ idx_k_f32,       // [T, 128]
    const int32_t* __restrict__ page_tbl, // [max_pages]
    const PktT* __restrict__ pkt,
    float eps,
    float rope_base
) {
    constexpr int kQHds    = 16 / TP;
    constexpr int kKVHds   = 2 / TP;
    constexpr int kQDim    = kQHds * 256;
    constexpr int kQkvBlks = kQHds + kKVHds;
    constexpr int kQkv     = kQHds * 512 + kKVHds * 512;
    constexpr int kKOff    = kQHds * 512;
    constexpr int kVOff    = kKOff + kKVHds * 256;
    constexpr int kRowDim  = kQkv + 640;

    const int blk  = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;
    const int pos  = pkt->pos + t;
    const float* row_t = qkv_idx_buf + size_t(t) * kRowDim;

    __shared__ float sm[8];
    __shared__ float s_norm[256];
    __shared__ float inv_rms;

    if (blk < kQkvBlks) {
        const bool is_q = (blk < kQHds);
        const int kv_h  = (kKVHds == 1) ? 0 : (blk - kQHds);
        const float* src = is_q ? (row_t + blk * 512) : (row_t + kKOff + kv_h * 256);
        const float* nw  = is_q ? q_norm_w : k_norm_w;
        const size_t phys_tok = size_t(page_tbl[pos >> 7]) * kKvPageSize + (pos & 127);

        if (is_q) {
            gate_out[size_t(t) * kQDim + blk * 256 + d] = row_t[blk * 512 + 256 + d];
        } else {
            const size_t v_base = (phys_tok * kKVHds + kv_h) * 256;
            const size_t s_base = (phys_tok * kKVHds + kv_h) * 8;
            warp_quant_int8_h(row_t[kVOff + kv_h * 256 + d], v_qs_pool + v_base + wid * 32, v_d_pool + s_base + wid, lane);
        }

        float x = src[d];
        float ss = warp_sum(x * x);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot += sm[i];
            inv_rms = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        s_norm[d] = x * inv_rms * nw[d];
        __syncthreads();

        float out_v = s_norm[d];
        if (d < 64) {
            int pair_i = (d < 32) ? d : (d - 32);
            float inv_freq = exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
            float angle = float(pos) * inv_freq;
            float c = cosf(angle), s = sinf(angle);
            float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
            out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        if (is_q) {
            q_out[size_t(t) * kQDim + blk * 256 + d] = out_v;
        } else {
            const size_t k_base = (phys_tok * kKVHds + kv_h) * 256;
            const size_t s_base = (phys_tok * kKVHds + kv_h) * 8;
            warp_quant_int8_h(out_v, k_qs_pool + k_base + wid * 32, k_d_pool + s_base + wid, lane);
        }
    } else {
        // Indexer Q (ib 0..3) and K (ib 4): 128 dims
        const int ib = blk - kQkvBlks;
        const bool is_q = (ib < 4);
        if (d < 128) {
            const float* src = row_t + kQkv + ib * 128;
            float x = src[d];
            float ss = warp_sum(x * x);
            if (lane == 0) sm[wid] = ss;
        }
        __syncthreads();
        if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
        __syncthreads();
        if (d < 128) {
            const float* src = row_t + kQkv + ib * 128;
            const float* nw  = is_q ? iq_norm_w : ik_norm_w;
            s_norm[d] = src[d] * inv_rms * nw[d];
        }
        __syncthreads();
        if (d < 128) {
            float out_v = s_norm[d];
            if (d < 64) {
                int pair_i = (d < 32) ? d : (d - 32);
                float inv_freq = exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
                float angle = float(pos) * inv_freq;
                float c = cosf(angle), s = sinf(angle);
                float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
                out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            if (is_q) {
                size_t q_off = (size_t(t) * 4 + ib) * 128 + wid * 32;
                size_t d_off = (size_t(t) * 4 + ib) * 4 + wid;
                warp_quant_q8_1(out_v, idx_q_qs + q_off, idx_q_d + d_off, lane);
            } else {
                idx_k_f32[size_t(t) * 128 + d] = out_v;
            }
        }
    }
}

// Commit n_commit tokens [pos0 .. pos0 + n_commit - 1] from idx_k_f32[T, 128] into 4-token compressed K pool!
// Launch: grid = 1, block = 128 (handles T=1..256 in < 5 us!)
static __global__ void k_qsa_idx_commit_kpool(
    const float* __restrict__ idx_k_f32,    // [T, 128]
    float*  __restrict__ k_tail,            // [4, 128]
    int8_t* __restrict__ k_pool_qs,         // [max_pages * 32, 128]
    half*   __restrict__ k_pool_d,          // [max_pages * 32, 4]
    const int32_t* __restrict__ page_tbl,   // [max_pages]
    const int32_t* __restrict__ pos0_ptr,   // if non-null reads *pos0_ptr (Graph safe!), else uses pos0_imm
    int pos0_imm,
    int n_commit,
    bool update_tail = true
) {
    const int d    = threadIdx.x; // 0..127
    const int wid  = d >> 5;      // 0..3
    const int lane = d & 31;
    const int pos0 = (pos0_ptr != nullptr) ? *pos0_ptr : pos0_imm;

    float t0 = k_tail[0 * 128 + d];
    float t1 = k_tail[1 * 128 + d];
    float t2 = k_tail[2 * 128 + d];

    for (int i = 0; i < n_commit; ++i) {
        int pos = pos0 + i;
        int rem = pos & 3;
        float kv = idx_k_f32[size_t(i) * 128 + d];
        if (rem == 0)      t0 = kv;
        else if (rem == 1) t1 = kv;
        else if (rem == 2) t2 = kv;
        else {
            // Complete 4-token block blk = pos >> 2 -> mean-pool and quantize to int8!
            float mean_v = 0.25f * (t0 + t1 + t2 + kv);
            int blk = pos >> 2;
            size_t phys_blk = size_t(page_tbl[blk >> 5]) * kIdxBlocksPerPg + (blk & 31);
            warp_quant_int8_h(mean_v, k_pool_qs + phys_blk * 128 + wid * 32,
                              k_pool_d + phys_blk * 4 + wid, lane);
        }
    }
    if (update_tail) {
        k_tail[0 * 128 + d] = t0;
        k_tail[1 * 128 + d] = t1;
        k_tail[2 * 128 + d] = t2;
    }
}

// Score ALL completed 4-token blocks b = 0 .. n_blocks-1 for up to 8 queries per CTA (8x less K-pool DRAM BW!)
// When n_blocks <= kIdxTopBlocks (512 -> pos0 < 2048), exits immediately in 1 cycle (dense path)!
// Launch: grid = dim3(max_blocks_grid, (nq + 7) / 8), block = 256
static __global__ void k_qsa_idx_score_blocks(
    const int8_t*  __restrict__ idx_q_qs,   // [nq, 4, 128]
    const float*   __restrict__ idx_q_d,    // [nq, 4, 4]
    const int8_t*  __restrict__ k_pool_qs,  // [max_pages * 32, 128]
    const half*    __restrict__ k_pool_d,   // [max_pages * 32, 4]
    const int32_t* __restrict__ page_tbl,   // [max_pages]
    const int32_t* __restrict__ pos0_ptr,   // points to pkt->pos
    float* __restrict__ block_scores,       // [nq, max_blocks]
    int max_blocks,
    int nq,
    int q_offset = 0,
    int committed_add = 0
) {
    const int pos0 = *pos0_ptr;
    const int base_blocks = (pos0 + committed_add) >> 2;
    const int max_n_blocks = (pos0 + q_offset + nq - 1) >> 2;
    if (max_n_blocks <= kIdxTopBlocks) return; // Dense attention path for all queries!
    if (blockIdx.x * 256 >= max_n_blocks) return; // Skip out-of-range CTAs BEFORE loading 4 KB shared mem!

    const int q0  = blockIdx.y * 8;
    const int nqt = min(8, nq - q0);
    const int b   = blockIdx.x * 256 + threadIdx.x;

    // Load up to 8 queries x 4 heads x 128B = 4 KB into shared memory BEFORE any per-thread return!
    __shared__ __align__(16) int8_t s_q_qs[8][4][128];
    __shared__ float s_q_d[8][4][4];
    {
        const int total_i4 = nqt * 32; // 32 int4s (512 bytes) per query
        if (threadIdx.x < total_i4) {
            int qi = threadIdx.x >> 5;
            int li = threadIdx.x & 31;
            const int4* qsrc = reinterpret_cast<const int4*>(idx_q_qs + size_t(q0 + qi) * 512);
            reinterpret_cast<int4*>(s_q_qs[qi])[li] = qsrc[li];
        }
        const int total_d = nqt * 16;
        if (threadIdx.x < total_d) {
            int qi = threadIdx.x >> 4;
            int li = threadIdx.x & 15;
            reinterpret_cast<float*>(s_q_d[qi])[li] = idx_q_d[size_t(q0 + qi) * 16 + li];
        }
    }
    __syncthreads();

    if (b >= max_n_blocks) return;

    // Newly completed blocks [base_blocks .. q_nb - 1] (at most 2 for T <= 8) are always within
    // kIdxLocalBlocks (32) of q_nb, so they are forced 1e30f without reading uncommitted k_pool_qs!
    const int q_nb_last = (pos0 + q_offset + q0 + nqt - 1) >> 2;
    if (b < kIdxSinkBlocks || b >= base_blocks || b >= q_nb_last - kIdxLocalBlocks) {
        for (int qi = 0; qi < nqt; ++qi) {
            const int q_nb = (pos0 + q_offset + q0 + qi) >> 2;
            if (b < q_nb) {
                block_scores[size_t(q0 + qi) * max_blocks + b] = 1e30f;
            }
        }
        return;
    }

    // Load 128 bytes of committed K_pool[b] (guaranteed b < base_blocks here!) ONCE!
    const size_t phys_blk = size_t(page_tbl[b >> 5]) * kIdxBlocksPerPg + (b & 31);
    const int4* k4 = reinterpret_cast<const int4*>(k_pool_qs + phys_blk * 128);
    const half* kd = k_pool_d + phys_blk * 4;

    int4 kv[8];
    float kscale[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        kv[g * 2 + 0] = __ldg(k4 + g * 2 + 0);
        kv[g * 2 + 1] = __ldg(k4 + g * 2 + 1);
        kscale[g] = __half2float(__ldg(kd + g));
    }

    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    for (int qi = 0; qi < nqt; ++qi) {
        const int q_nb = (pos0 + q_offset + q0 + qi) >> 2;
        if (q_nb <= kIdxTopBlocks || b >= q_nb) continue;
        if (b >= q_nb - kIdxLocalBlocks) {
            block_scores[size_t(q0 + qi) * max_blocks + b] = 1e30f;
            continue;
        }
        float total_score = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int4* qh4 = reinterpret_cast<const int4*>(s_q_qs[qi][h]);
            float dot = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int4 q0v = qh4[g * 2 + 0], q1v = qh4[g * 2 + 1];
                int s = __dp4a(q0v.x, kv[g * 2 + 0].x, 0);
                s = __dp4a(q0v.y, kv[g * 2 + 0].y, s);
                s = __dp4a(q0v.z, kv[g * 2 + 0].z, s);
                s = __dp4a(q0v.w, kv[g * 2 + 0].w, s);
                s = __dp4a(q1v.x, kv[g * 2 + 1].x, s);
                s = __dp4a(q1v.y, kv[g * 2 + 1].y, s);
                s = __dp4a(q1v.z, kv[g * 2 + 1].z, s);
                s = __dp4a(q1v.w, kv[g * 2 + 1].w, s);
                dot = fmaf(s_q_d[qi][h][g] * kscale[g], static_cast<float>(s), dot);
            }
            total_score += fmaxf(0.0f, dot * inv_sqrt_128);
        }
        block_scores[size_t(q0 + qi) * max_blocks + b] = total_score;
    }
}

static __device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Exact 4-pass 32-bit Radix-Histogram + Deterministic Block-Index Tie-Break Top-512 Selector!
// Zero atomicAdd races in output emission: strict winners (key > thresh) and boundary ties
// (key == thresh) are both emitted in strictly ascending block-index order via CTA prefix-sum,
// guaranteeing bit-identical selection across runs, GPUs, single-stream, ragged, and 1-GPU!
static __device__ __forceinline__ void idx_select_top512_det_cta(
    const float* __restrict__ sc,
    int n_blocks,
    int32_t* __restrict__ out
) {
    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_warp_gt[16];
    __shared__ uint32_t s_warp_eq[16];
    __shared__ uint32_t s_total_gt;

    if (tid == 0) { s_prefix = 0u; s_rem = kIdxTopBlocks; }
    __syncthreads();

    // Register-cached fast path when n_blocks <= 1024 (covers 100% of pos=2048..4096!):
    // Reads sc[b] ONCE into 2 registers per thread (5x fewer DRAM reads, bit-identical output!)
    if (n_blocks <= 1024) {
        const int b0 = tid * 2;
        const int b1 = b0 + 1;
        const bool v0 = (b0 < n_blocks);
        const bool v1 = (b1 < n_blocks);
        const uint32_t k0 = v0 ? float_to_sortable_u32(sc[b0]) : 0u;
        const uint32_t k1 = v1 ? float_to_sortable_u32(sc[b1]) : 0u;

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
            const uint32_t pval  = s_prefix;

            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();

            auto add_key = [&](bool valid, uint32_t key) {
                bool match = valid && ((key & pmask) == pval);
                uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
                if (match) {
                    uint32_t bin = (key >> shift) & 0xFFu;
                    uint32_t peers = __match_any_sync(active, bin);
                    int leader = __ffs(peers) - 1;
                    if (lane == leader) atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            };
            add_key(v0, k0);
            add_key(v1, k1);
            __syncthreads();

            if (tid == 0) {
                uint32_t rem = s_rem;
                uint32_t chosen_bin = 0u;
                for (int bin = 255; bin >= 0; --bin) {
                    uint32_t c = s_hist[bin];
                    if (c >= rem) { chosen_bin = static_cast<uint32_t>(bin); break; }
                    rem -= c;
                }
                s_prefix = pval | (chosen_bin << shift);
                s_rem = rem;
            }
            __syncthreads();
        }

        const uint32_t thresh = s_prefix;
        uint32_t my_gt = (v0 && k0 > thresh ? 1u : 0u) + (v1 && k1 > thresh ? 1u : 0u);
        uint32_t my_eq = (v0 && k0 == thresh ? 1u : 0u) + (v1 && k1 == thresh ? 1u : 0u);
        uint32_t gt_inc = my_gt, eq_inc = my_eq;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t g_up = __shfl_up_sync(0xFFFFFFFFu, gt_inc, d);
            uint32_t e_up = __shfl_up_sync(0xFFFFFFFFu, eq_inc, d);
            if (lane >= d) { gt_inc += g_up; eq_inc += e_up; }
        }
        if (lane == 31) { s_warp_gt[wid] = gt_inc; s_warp_eq[wid] = eq_inc; }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc_gt = 0u, acc_eq = 0u;
            for (int w = 0; w < 16; ++w) {
                uint32_t wg = s_warp_gt[w], we = s_warp_eq[w];
                s_warp_gt[w] = acc_gt; s_warp_eq[w] = acc_eq;
                acc_gt += wg; acc_eq += we;
            }
            s_total_gt = acc_gt;
        }
        __syncthreads();
        uint32_t gpos = s_warp_gt[wid] + (gt_inc - my_gt);
        uint32_t epos = s_total_gt + s_warp_eq[wid] + (eq_inc - my_eq);
        if (v0) {
            if (k0 > thresh) { if (gpos < kIdxTopBlocks) out[gpos++] = b0; }
            else if (k0 == thresh) { if (epos < kIdxTopBlocks) out[epos++] = b0; }
        }
        if (v1) {
            if (k1 > thresh) { if (gpos < kIdxTopBlocks) out[gpos++] = b1; }
            else if (k1 == thresh) { if (epos < kIdxTopBlocks) out[epos++] = b1; }
        }
        return;
    }

    // 4 radix passes (bytes 3, 2, 1, 0 -> full 32-bit exact IEEE-754 float order!)
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t pval  = s_prefix;

        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const int n_blocks_pad = (n_blocks + 511) & ~511;
        for (int b = tid; b < n_blocks_pad; b += 512) {
            uint32_t key = (b < n_blocks) ? float_to_sortable_u32(sc[b]) : 0u;
            bool match = (b < n_blocks) && ((key & pmask) == pval);
            uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
            if (match) {
                uint32_t bin = (key >> shift) & 0xFFu;
                // Warp-aggregated atomicAdd eliminates up to 32x shared-mem bank contention in Pass 0!
                uint32_t peers = __match_any_sync(active, bin);
                int leader = __ffs(peers) - 1;
                if (lane == leader) {
                    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen_bin = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = s_hist[bin];
                if (c >= rem) {
                    chosen_bin = static_cast<uint32_t>(bin);
                    break;
                }
                rem -= c;
            }
            s_prefix = pval | (chosen_bin << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;

    // Partition [0, n_blocks) into contiguous thread-owned ranges so prefix-sum preserves
    // strictly ascending block-index order (lowest block index wins ties deterministically).
    const int chunk = (n_blocks + 511) >> 9;
    const int b_lo  = tid * chunk;
    const int b_hi  = min(n_blocks, b_lo + chunk);

    uint32_t my_gt = 0u, my_eq = 0u;
    for (int b = b_lo; b < b_hi; ++b) {
        uint32_t key = float_to_sortable_u32(sc[b]);
        if (key > thresh)      my_gt++;
        else if (key == thresh) my_eq++;
    }

    // Warp-level inclusive scan
    uint32_t gt_inc = my_gt, eq_inc = my_eq;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t g_up = __shfl_up_sync(0xFFFFFFFFu, gt_inc, d);
        uint32_t e_up = __shfl_up_sync(0xFFFFFFFFu, eq_inc, d);
        if (lane >= d) { gt_inc += g_up; eq_inc += e_up; }
    }
    if (lane == 31) {
        s_warp_gt[wid] = gt_inc;
        s_warp_eq[wid] = eq_inc;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc_gt = 0u, acc_eq = 0u;
        for (int w = 0; w < 16; ++w) {
            uint32_t wg = s_warp_gt[w];
            uint32_t we = s_warp_eq[w];
            s_warp_gt[w] = acc_gt;
            s_warp_eq[w] = acc_eq;
            acc_gt += wg;
            acc_eq += we;
        }
        s_total_gt = acc_gt;
    }
    __syncthreads();

    uint32_t gpos = s_warp_gt[wid] + (gt_inc - my_gt);
    uint32_t epos = s_total_gt + s_warp_eq[wid] + (eq_inc - my_eq);
    for (int b = b_lo; b < b_hi; ++b) {
        uint32_t key = float_to_sortable_u32(sc[b]);
        if (key > thresh) {
            if (gpos < kIdxTopBlocks) out[gpos++] = b;
        } else if (key == thresh) {
            if (epos < kIdxTopBlocks) out[epos++] = b;
        }
    }
}

// Launch: grid = T, block = 512
static __global__ void k_qsa_idx_select_top512(
    const float*   __restrict__ block_scores, // [T, max_blocks]
    const int32_t* __restrict__ pos0_ptr,
    int32_t* __restrict__ sel_blocks,         // [T, kIdxTopBlocks]
    int max_blocks,
    int q_offset = 0
) {
    const int pos0 = *pos0_ptr;
    const int qt = blockIdx.x;
    const int n_blocks = (pos0 + q_offset + qt) >> 2;
    if (n_blocks <= kIdxTopBlocks) return; // Dense path for this query!
    idx_select_top512_det_cta(block_scores + size_t(qt) * max_blocks, n_blocks,
                              sel_blocks + size_t(qt) * kIdxTopBlocks);
}

// =============================================================================
// 2b. Shared Ragged QSA Lightning Indexer Templates (used by BOTH 2-GPU & 1-GPU!)
// =============================================================================

template <typename RaggedPktT>
static __global__ void k_qsa_idx_prep_qk_ragged(
    const float* __restrict__ idx_qk_buf, // [B, 640]
    const float* __restrict__ q_norm_w,   // [128]
    const float* __restrict__ k_norm_w,   // [128]
    int8_t* __restrict__ idx_q_qs,        // [B, 4, 128]
    float*  __restrict__ idx_q_d,         // [B, 4, 4]
    float*  __restrict__ idx_k_f32,       // [B, 128]
    const RaggedPktT* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x; // 0..4
    const int t    = blockIdx.y; // 0..B-1
    const int d    = threadIdx.x;// 0..127
    const int wid  = d >> 5;     // 0..3
    const int lane = d & 31;
    const bool is_q = (blk < 4);
    const int pos  = pkt->slots[t].pos;

    const float* src = idx_qk_buf + size_t(t) * 640 + blk * 128;
    const float* nw  = is_q ? q_norm_w : k_norm_w;

    float x = src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[128];
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float inv_freq = exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
        float angle = float(pos) * inv_freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        size_t q_off = (size_t(t) * 4 + blk) * 128 + wid * 32;
        size_t d_off = (size_t(t) * 4 + blk) * 4 + wid;
        warp_quant_q8_1(out_v, idx_q_qs + q_off, idx_q_d + d_off, lane);
    } else {
        idx_k_f32[size_t(t) * 128 + d] = out_v;
    }
}

template <typename RaggedPktT>
static __global__ void k_qsa_idx_score_blocks_ragged(
    const int8_t*  __restrict__ idx_q_qs,   // [B, 4, 128]
    const float*   __restrict__ idx_q_d,    // [B, 4, 4]
    const int8_t*  __restrict__ k_pool_qs,  // [max_pages * 32, 128]
    const half*    __restrict__ k_pool_d,   // [max_pages * 32, 4]
    const RaggedPktT* __restrict__ pkt,
    float* __restrict__ block_scores,       // [B, max_blocks]
    int max_blocks
) {
    const int qt = blockIdx.y;
    const int pos0 = pkt->slots[qt].pos;
    const int n_blocks = pos0 >> 2;
    if (n_blocks <= kIdxTopBlocks) return;

    const int b = blockIdx.x * 256 + threadIdx.x;

    __shared__ __align__(16) int8_t s_q_qs[4][128];
    __shared__ float s_q_d[4][4];
    if (threadIdx.x < 32) {
        const int4* qsrc = reinterpret_cast<const int4*>(idx_q_qs + size_t(qt) * 512);
        reinterpret_cast<int4*>(s_q_qs)[threadIdx.x] = qsrc[threadIdx.x];
    }
    if (threadIdx.x < 16) {
        reinterpret_cast<float*>(s_q_d)[threadIdx.x] = idx_q_d[size_t(qt) * 16 + threadIdx.x];
    }
    __syncthreads();

    if (b >= n_blocks) return;

    if (b < kIdxSinkBlocks || b >= n_blocks - kIdxLocalBlocks) {
        block_scores[size_t(qt) * max_blocks + b] = 1e30f;
        return;
    }

    const int32_t* page_tbl = pkt->slots[qt].page_table;
    const size_t phys_blk = size_t(page_tbl[b >> 5]) * kIdxBlocksPerPg + (b & 31);
    const int4* k4 = reinterpret_cast<const int4*>(k_pool_qs + phys_blk * 128);
    const half* kd = k_pool_d + phys_blk * 4;

    int4 kv[8];
    float kscale[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        kv[g * 2 + 0] = __ldg(k4 + g * 2 + 0);
        kv[g * 2 + 1] = __ldg(k4 + g * 2 + 1);
        kscale[g] = __half2float(__ldg(kd + g));
    }

    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    float total_score = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int4* qh4 = reinterpret_cast<const int4*>(s_q_qs[h]);
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int4 q0v = qh4[g * 2 + 0], q1v = qh4[g * 2 + 1];
            int s = __dp4a(q0v.x, kv[g * 2 + 0].x, 0);
            s = __dp4a(q0v.y, kv[g * 2 + 0].y, s);
            s = __dp4a(q0v.z, kv[g * 2 + 0].z, s);
            s = __dp4a(q0v.w, kv[g * 2 + 0].w, s);
            s = __dp4a(q1v.x, kv[g * 2 + 1].x, s);
            s = __dp4a(q1v.y, kv[g * 2 + 1].y, s);
            s = __dp4a(q1v.z, kv[g * 2 + 1].z, s);
            s = __dp4a(q1v.w, kv[g * 2 + 1].w, s);
            dot = fmaf(s_q_d[h][g] * kscale[g], static_cast<float>(s), dot);
        }
        total_score += fmaxf(0.0f, dot * inv_sqrt_128);
    }
    block_scores[size_t(qt) * max_blocks + b] = total_score;
}

template <typename RaggedPktT>
static __global__ void k_qsa_idx_select_top512_ragged(
    const float* __restrict__ block_scores, // [B, max_blocks]
    const RaggedPktT* __restrict__ pkt,
    int32_t* __restrict__ sel_blocks,       // [B, kIdxTopBlocks]
    int max_blocks
) {
    const int qt = blockIdx.x;
    const int pos0 = pkt->slots[qt].pos;
    const int n_blocks = pos0 >> 2;
    if (n_blocks <= kIdxTopBlocks) return;
    idx_select_top512_det_cta(block_scores + size_t(qt) * max_blocks, n_blocks,
                              sel_blocks + size_t(qt) * kIdxTopBlocks);
}

template <typename RaggedPktT>
static __global__ void k_qsa_idx_commit_kpool_ragged(
    const float* __restrict__ idx_k_f32, // [B, 128]
    int8_t* __restrict__ k_pool_qs,      // [max_pages * 32, 128]
    half*   __restrict__ k_pool_d,       // [max_pages * 32, 4]
    const RaggedPktT* __restrict__ pkt,
    int qi
) {
    const int t    = blockIdx.x;
    const int d    = threadIdx.x; // 0..127
    const int wid  = d >> 5;
    const int lane = d & 31;

    const int pos = pkt->slots[t].pos;
    const int rem = pos & 3;
    float* k_tail = pkt->slots[t].idx_tail[qi];
    float kv = idx_k_f32[size_t(t) * 128 + d];

    if (rem < 3) {
        k_tail[rem * 128 + d] = kv;
    } else {
        float mean_v = 0.25f * (k_tail[0 * 128 + d] + k_tail[1 * 128 + d] + k_tail[2 * 128 + d] + kv);
        const int blk = pos >> 2;
        const int32_t* page_tbl = pkt->slots[t].page_table;
        size_t phys_blk = size_t(page_tbl[blk >> 5]) * kIdxBlocksPerPg + (blk & 31);
        warp_quant_int8_h(mean_v, k_pool_qs + phys_blk * 128 + wid * 32,
                          k_pool_d + phys_blk * 4 + wid, lane);
    }
}

// =============================================================================
// 3. Paged int8 FlashDecoding (Dense for pos0 < 2048, Sparse O(2048) up to 256K!)
// =============================================================================

static __device__ __forceinline__ void flash_attend_token_int8(
    int pos,
    const int32_t* __restrict__ page_tbl,
    const int8_t*  __restrict__ k_qs_pool,
    const half*    __restrict__ k_d_pool,
    const int8_t*  __restrict__ v_qs_pool,
    const half*    __restrict__ v_d_pool,
    int lane,
    float q0, float q1, float q2, float q3, float q4, float q5, float q6, float q7,
    float& a0, float& a1, float& a2, float& a3, float& a4, float& a5, float& a6, float& a7,
    float& m_max, float& l_sum
) {
    const size_t phys_tok = size_t(page_tbl[pos >> 7]) * kKvPageSize + (pos & 127);
    const int grp = lane >> 2; // 0..7 (8 groups of 32 dims; 4 lanes x 8 dims = 32 dims!)

    // Coalesced 8-byte int2 load (8 int8 dims per lane = 256 bytes/warp -> 2x less BW than FP16!)
    const int2 kv = __ldg(reinterpret_cast<const int2*>(k_qs_pool + phys_tok * 256) + lane);
    const float ks = __half2float(__ldg(k_d_pool + phys_tok * 8 + grp));
    const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);

    float dot = (q0 * float(kb[0]) + q1 * float(kb[1]) + q2 * float(kb[2]) + q3 * float(kb[3])
               + q4 * float(kb[4]) + q5 * float(kb[5]) + q6 * float(kb[6]) + q7 * float(kb[7])) * ks;
    float score = warp_sum(dot);
    score = __shfl_sync(0xFFFFFFFFu, score, 0);

    float new_max = fmaxf(m_max, score);
    float alpha = expf(m_max - new_max);
    float beta  = expf(score - new_max);
    l_sum = l_sum * alpha + beta;
    m_max = new_max;

    const int2 vv = __ldg(reinterpret_cast<const int2*>(v_qs_pool + phys_tok * 256) + lane);
    const float bvs = beta * __half2float(__ldg(v_d_pool + phys_tok * 8 + grp));
    const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);

    a0 = fmaf(bvs, float(vb[0]), a0 * alpha);
    a1 = fmaf(bvs, float(vb[1]), a1 * alpha);
    a2 = fmaf(bvs, float(vb[2]), a2 * alpha);
    a3 = fmaf(bvs, float(vb[3]), a3 * alpha);
    a4 = fmaf(bvs, float(vb[4]), a4 * alpha);
    a5 = fmaf(bvs, float(vb[5]), a5 * alpha);
    a6 = fmaf(bvs, float(vb[6]), a6 * alpha);
    a7 = fmaf(bvs, float(vb[7]), a7 * alpha);
}

// T=1 Split-K Paged int8 FlashDecoding (Dense for pos < 2048, Sparse Top-512 blocks for pos >= 2048!)
// Launch: grid = kQsaSplitK, block = 256 (8 warps = 8 Q-heads)
static __global__ void k_qsa_flash_paged_int8_splitk_t1(
    const float*   __restrict__ q,          // [8, 256]
    const int8_t*  __restrict__ k_qs_pool,
    const half*    __restrict__ k_d_pool,
    const int8_t*  __restrict__ v_qs_pool,
    const half*    __restrict__ v_d_pool,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ sel_blocks, // [kIdxTopBlocks] (used when pos >= 2048)
    float* __restrict__ split_acc,          // [kQsaSplitK, 8, 256]
    float* __restrict__ split_m,            // [kQsaSplitK, 8]
    float* __restrict__ split_l,            // [kQsaSplitK, 8]
    const StepInputPacket* __restrict__ pkt
) {
    const int sk   = blockIdx.x;
    const int qh   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos0 = pkt->params.pos;
    const int seq_len = pos0 + 1;
    const int n_blocks = pos0 >> 2;
    const bool sparse = (n_blocks > kIdxTopBlocks);

    const int n_items = sparse ? (kIdxTopBlocks * 4 + (seq_len - n_blocks * 4)) : seq_len;
    const int chunk = (n_items + kQsaSplitK - 1) / kQsaSplitK;
    const int i0 = sk * chunk;
    const int i1 = min(n_items, i0 + chunk);

    if (i0 >= i1) {
        if (lane == 0) {
            split_m[sk * 8 + qh] = -1e30f;
            split_l[sk * 8 + qh] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + qh * 256);
    float4 qa = q4[lane * 2 + 0], qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float m_max = -1e30f, l_sum = 0.0f;

    if (!sparse) {
        for (int t = i0; t < i1; ++t) {
            flash_attend_token_int8(t, page_tbl, k_qs_pool, k_d_pool, v_qs_pool, v_d_pool, lane,
                                    q0, q1, q2, q3, q4v, q5, q6, q7,
                                    a0, a1, a2, a3, a4, a5, a6, a7, m_max, l_sum);
        }
    } else {
        const int tail_start = n_blocks * 4;
        const int sparse_end = kIdxTopBlocks * 4;
        for (int it = i0; it < i1; ++it) {
            int t = (it < sparse_end) ? (sel_blocks[it >> 2] * 4 + (it & 3))
                                      : (tail_start + (it - sparse_end));
            flash_attend_token_int8(t, page_tbl, k_qs_pool, k_d_pool, v_qs_pool, v_d_pool, lane,
                                    q0, q1, q2, q3, q4v, q5, q6, q7,
                                    a0, a1, a2, a3, a4, a5, a6, a7, m_max, l_sum);
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(split_acc + (size_t(sk) * 8 + qh) * 256);
    dst4[lane * 2 + 0] = make_float4(a0, a1, a2, a3);
    dst4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        split_m[sk * 8 + qh] = m_max;
        split_l[sk * 8 + qh] = l_sum;
    }
}

// Batched Split-K Paged int8 Causal FlashDecoding (templated TP=1 / TP=2, 8 Q-heads share 1 CTA!)
// Launch: grid = dim3(T * (2/TP), SPLIT_K), block = 256
template <int SPLIT_K = kQsaSplitK, int TP = 2, typename PktT = BatchInputPacket>
static __global__ void k_qsa_flash_paged_int8_splitk_batch(
    const float*   __restrict__ q,          // [T, 16/TP, 256]
    const int8_t*  __restrict__ k_qs_pool,  // [max_toks, 2/TP, 256]
    const half*    __restrict__ k_d_pool,   // [max_toks, 2/TP, 8]
    const int8_t*  __restrict__ v_qs_pool,
    const half*    __restrict__ v_d_pool,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ sel_blocks, // [T, kIdxTopBlocks] or nullptr
    float* __restrict__ split_acc,          // [T, SPLIT_K, 16/TP, 256]
    float* __restrict__ split_m,            // [T, SPLIT_K, 16/TP]
    float* __restrict__ split_l,            // [T, SPLIT_K, 16/TP]
    const PktT* __restrict__ pkt
) {
    constexpr int kQHds  = 16 / TP;
    constexpr int kKVHds = 2 / TP;
    constexpr int kQDim  = kQHds * 256;

    const int qt   = (kKVHds == 1) ? blockIdx.x : (blockIdx.x / kKVHds);
    const int kv_h = (kKVHds == 1) ? 0 : (blockIdx.x % kKVHds);
    const int sk   = blockIdx.y;
    const int qh_l = threadIdx.x >> 5;       // 0..7
    const int qh   = kv_h * 8 + qh_l;        // 0..kQHds-1
    const int lane = threadIdx.x & 31;

    const int q_pos = pkt->pos + qt;
    const int seq_len = q_pos + 1;
    const int n_blocks = q_pos >> 2;
    const bool sparse = (sel_blocks != nullptr) && (n_blocks > kIdxTopBlocks);

    const int tail_start = n_blocks * 4;
    const int sparse_end = kIdxTopBlocks * 4;
    const int n_items = sparse ? (sparse_end + (seq_len - tail_start)) : seq_len;
    const int chunk = (n_items + SPLIT_K - 1) / SPLIT_K;
    const int i0 = sk * chunk;
    const int i1 = min(n_items, i0 + chunk);

    const size_t ml_idx = (size_t(qt) * SPLIT_K + sk) * kQHds + qh;
    if (i0 >= i1) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + size_t(qt) * kQDim + qh * 256);
    float4 qa = q4[lane * 2 + 0], qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float m_max = -1e30f, l_sum = 0.0f;

    // 8-token shared-KV tile + FlashAttention-2 tile max-rescale (8x fewer page_tbl/KV loads & 8x fewer expf/rescales!)
    __shared__ int2 s_k[8][32];
    __shared__ half s_kd[8][8];
    __shared__ int2 s_v[8][32];
    __shared__ half s_vd[8][8];
    const int grp = lane >> 2; // 0..7
    const int32_t* sb = sparse ? (sel_blocks + size_t(qt) * kIdxTopBlocks) : nullptr;

    for (int it0 = i0; it0 < i1; it0 += 8) {
        const int tile_n = min(8, i1 - it0);
        if (qh_l < tile_n) {
            const int it = it0 + qh_l;
            const int pos_t = !sparse ? it
                            : ((it < sparse_end) ? (sb[it >> 2] * 4 + (it & 3))
                                                 : (tail_start + (it - sparse_end)));
            const size_t phys_tok = size_t(page_tbl[pos_t >> 7]) * kKvPageSize + (pos_t & 127);
            const size_t kv_base  = (phys_tok * kKVHds + kv_h) * 256;
            const size_t s_base   = (phys_tok * kKVHds + kv_h) * 8;
            s_k[qh_l][lane] = __ldg(reinterpret_cast<const int2*>(k_qs_pool + kv_base) + lane);
            s_v[qh_l][lane] = __ldg(reinterpret_cast<const int2*>(v_qs_pool + kv_base) + lane);
            if (lane < 8) {
                s_kd[qh_l][lane] = __ldg(k_d_pool + s_base + lane);
                s_vd[qh_l][lane] = __ldg(v_d_pool + s_base + lane);
            }
        }
        __syncthreads();

        float sc[8];
        float tile_max = m_max;
        for (int j = 0; j < tile_n; ++j) {
            const int2 kv = s_k[j][lane];
            const float ks = __half2float(s_kd[j][grp]);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
            float dot = (q0 * float(kb[0]) + q1 * float(kb[1]) + q2 * float(kb[2]) + q3 * float(kb[3])
                       + q4v * float(kb[4]) + q5 * float(kb[5]) + q6 * float(kb[6]) + q7 * float(kb[7])) * ks;
            float s = warp_sum(dot);
            s = __shfl_sync(0xFFFFFFFFu, s, 0);
            sc[j] = s;
            tile_max = fmaxf(tile_max, s);
        }

        // Distribute 9 warp-uniform expf() across lanes 0..8 (32x fewer MUFU SFU stalls!)
        float my_exp = 0.0f;
        if (lane < tile_n) my_exp = expf(sc[lane] - tile_max);
        else if (lane == 8) my_exp = expf(m_max - tile_max);
        const float alpha = __shfl_sync(0xFFFFFFFFu, my_exp, 8);
        l_sum *= alpha;
        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
        a4 *= alpha; a5 *= alpha; a6 *= alpha; a7 *= alpha;
        m_max = tile_max;

        for (int j = 0; j < tile_n; ++j) {
            const float beta = __shfl_sync(0xFFFFFFFFu, my_exp, j);
            l_sum += beta;
            const int2 vv = s_v[j][lane];
            const float bvs = beta * __half2float(s_vd[j][grp]);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);
            a0 = fmaf(bvs, float(vb[0]), a0);
            a1 = fmaf(bvs, float(vb[1]), a1);
            a2 = fmaf(bvs, float(vb[2]), a2);
            a3 = fmaf(bvs, float(vb[3]), a3);
            a4 = fmaf(bvs, float(vb[4]), a4);
            a5 = fmaf(bvs, float(vb[5]), a5);
            a6 = fmaf(bvs, float(vb[6]), a6);
            a7 = fmaf(bvs, float(vb[7]), a7);
        }
        __syncthreads();
    }

    float4* dst4 = reinterpret_cast<float4*>(split_acc + ml_idx * 256);
    dst4[lane * 2 + 0] = make_float4(a0, a1, a2, a3);
    dst4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        split_m[ml_idx] = m_max;
        split_l[ml_idx] = l_sum;
    }
}

} // namespace q4
