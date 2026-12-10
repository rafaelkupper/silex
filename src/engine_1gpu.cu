#include "engine_1gpu.hpp"
#include "model_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <thread>

namespace q4 {

namespace {

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

// Universal checked row converter from supported GGUF tensor types -> SOA Q8_0 (fails loudly on unsupported type)
inline void convert_gguf_rows_to_soa_q8(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    std::string err;
    if (!unpack_gguf_rows_to_soa_q8_checked(t, start_row, n_rows, cols, dst_qs, dst_d, err)) {
        std::fprintf(stderr, "[silex-1gpu] FATAL weight unpack error: %s\n", err.c_str());
        std::abort();
    }
}

template <typename T>
void alloc_dev(T** ptr, size_t count) {
    Q4_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    Q4_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
}

inline int tap_index_for_layer_1gpu(int il) {
    for (int i = 0; i < DFlash2Drafter::kNumTaps; ++i) {
        if (DFlash2Drafter::kTapLayers[i] == il) return i;
    }
    return -1;
}

// =============================================================================
// TP=1 Zero-AllReduce Kernels (1x RTX 3090!)
// =============================================================================

// Init 1-GPU batch input packet -> res_hc[T, 4, 2048] & ple_q8[T, 2048]
// Launch: grid = dim3(16, T), block = 128
static __global__ void k_init_1gpu_input(
    const Batch1GPUPacket* __restrict__ pkt,
    float*  __restrict__ res_hc,
    int8_t* __restrict__ ple_qs,
    float*  __restrict__ ple_d
) {
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid;
    const int idx  = blk * 32 + lane;

    float e = pkt->emb[size_t(t) * 2048 + idx];
    float* dst = res_hc + size_t(t) * 8192;
    dst[0 * 2048 + idx] = e;
    dst[1 * 2048 + idx] = e;
    dst[2 * 2048 + idx] = e;
    dst[3 * 2048 + idx] = e;

    float p = pkt->ple[size_t(t) * 2048 + idx];
    warp_quant_q8_1(p, ple_qs + size_t(t) * 2048 + blk * 32, ple_d + size_t(t) * 64 + blk, lane);
}

// PLE dilated conv for 1GPU Batch1GPUPacket
// Launch: grid = dim3(32, T), block = 256
static __global__ void k_ple_dilated_conv_add_1gpu(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ ple_hist,
    const half*  __restrict__ ple_conv1d_f16,
    const Batch1GPUPacket* __restrict__ pkt
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t  = blockIdx.y;
    if (ch >= 8192) return;
    const int pos0 = pkt->pos;
    const int pos  = pos0 + t;
    const half* wk = ple_conv1d_f16 + ch * 4;

    auto read_lag = [&](int lag) -> float {
        int p = pos - lag;
        if (p < 0) return 0.0f;
        if (p >= pos0) return normed[size_t(p - pos0) * 8192 + ch];
        return ple_hist[(p % 9) * 8192 + ch];
    };
    float v0 = read_lag(9), v1 = read_lag(6), v2 = read_lag(3);
    float x0 = normed[size_t(t) * 8192 + ch];
    float conv = __half2float(wk[0]) * v0 + __half2float(wk[1]) * v1
               + __half2float(wk[2]) * v2 + __half2float(wk[3]) * x0;
    float conv_silu = conv / (1.0f + expf(-conv));
    res_hc[size_t(t) * 8192 + ch] += gated[size_t(t) * 8192 + ch] + conv_silu;
}

// Commit PLE hist for 1GPU
static __global__ void k_ple_commit_hist_1gpu(
    const float* __restrict__ normed,
    float* __restrict__ ple_hist,
    const Batch1GPUPacket* __restrict__ pkt,
    int pos0_override,
    int n_commit
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    const int pos0 = pkt ? pkt->pos : pos0_override;
    const int start_t = max(0, n_commit - 9);
    for (int t = start_t; t < n_commit; ++t) {
        ple_hist[((pos0 + t) % 9) * 8192 + ch] = normed[size_t(t) * 8192 + ch];
    }
}

// TP=1 GDN Conv1D + SiLU + L2 Norm (64 heads x 128 = 8192: Q=0..15, K=16..31, V=32..63!)
// Launch: grid = dim3(64, T), block = 128
static __global__ void k_gdn_conv1d_silu_l2_tp1(
    const float* __restrict__ gdn_in_out, // [T, 12352]
    const float* __restrict__ conv_hist,  // [3, 8192]
    const float* __restrict__ conv_w,     // [8192, 4]
    float* __restrict__ qkv_out,          // [T, 8192]
    float eps
) {
    const int head = blockIdx.x; // 0..63
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int ch   = head * 128 + i;

    auto read_in = [&](int ti) -> float {
        if (ti < 0) return conv_hist[(ti + 3) * 8192 + ch];
        return gdn_in_out[size_t(ti) * 12352 + ch];
    };
    float h0 = read_in(t - 3), h1 = read_in(t - 2), h2 = read_in(t - 1), x = read_in(t);
    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    float y = c / (1.0f + expf(-c));

    if (head < 32) { // Q (0..15) and K (16..31) get L2 normalized!
        float ss = warp_sum(y * y);
        __shared__ float sm[4];
        int wid = i >> 5, lane = i & 31;
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        __shared__ float inv_n;
        if (i == 0) inv_n = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + eps);
        __syncthreads();
        y *= inv_n;
    }
    qkv_out[size_t(t) * 8192 + ch] = y;
}

// TP=1 GDN Conv History Commit ([3, 8192])
// Launch: grid = 32, block = 256
static __global__ void k_gdn_commit_conv_hist_tp1(
    const float* __restrict__ gdn_in_out, // [T, 12352]
    float* __restrict__ conv_hist,        // [3, 8192]
    int n_commit
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h0 = conv_hist[0 * 8192 + ch];
    float h1 = conv_hist[1 * 8192 + ch];
    float h2 = conv_hist[2 * 8192 + ch];
    auto get_in = [&](int idx) -> float {
        if (idx >= 0) return gdn_in_out[size_t(idx) * 12352 + ch];
        if (idx == -1) return h2;
        if (idx == -2) return h1;
        return h0;
    };
    float n0 = get_in(n_commit - 3);
    float n1 = get_in(n_commit - 2);
    float n2 = get_in(n_commit - 1);
    conv_hist[0 * 8192 + ch] = n0;
    conv_hist[1 * 8192 + ch] = n1;
    conv_hist[2 * 8192 + ch] = n2;
}

// TP=1 GDN Recurrence (32 V-heads, 16 K-heads with h_k = h_v & 15!)
// Launch: grid = dim3(32, 16), block = dim3(32, 8)
static __global__ void k_gdn_recurrent_tp1(
    const float* __restrict__ qkv_normed, // [T, 8192]
    const float* __restrict__ gdn_in_out, // [T, 12352]
    const float* __restrict__ ssm_a,      // [32]
    const float* __restrict__ ssm_dt,     // [32]
    float* __restrict__ state,            // [32, 128, 128]
    float* __restrict__ out,              // [T, 4096] or nullptr
    int T,
    bool write_state
) {
    const int h_v  = blockIdx.x; // 0..31
    const int h_k  = h_v & 15;   // exact Qwen4 GDN GQA mapping!
    const int col  = blockIdx.y * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;

    float* s_row = state + (size_t(h_v) * 128 + col) * 128;
    float s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s_reg[r] = s_row[r * 32 + lane];

    const float a_w  = ssm_a[h_v];
    const float dt_b = ssm_dt[h_v];

    for (int t = 0; t < T; ++t) {
        const float* q = qkv_normed + size_t(t) * 8192 + h_k * 128;
        const float* k = qkv_normed + size_t(t) * 8192 + 2048 + h_k * 128;
        const float* v = qkv_normed + size_t(t) * 8192 + 4096 + h_v * 128;

        float a_in = gdn_in_out[size_t(t) * 12352 + 12288 + h_v] + dt_b;
        float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        float g_val = expf(a_w * sp);
        float b_val = 1.0f / (1.0f + expf(-gdn_in_out[size_t(t) * 12352 + 12320 + h_v]));

        float k_reg[4], q_reg[4];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = r * 32 + lane;
            k_reg[r] = k[i];
            q_reg[r] = q[i];
            kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
        }
        float kv_col = __shfl_sync(0xFFFFFFFFu, warp_sum(kv_part), 0);
        float delta_col = (v[col] - g_val * kv_col) * b_val;

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg[r] = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
            o_part = fmaf(s_reg[r], q_reg[r], o_part);
        }
        float o_col = warp_sum(o_part);
        if (lane == 0 && out != nullptr) {
            out[size_t(t) * 4096 + h_v * 128 + col] = o_col * 0.08838834764831845f;
        }
    }

    if (write_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_row[r * 32 + lane] = s_reg[r];
    }
}

// TP=1 GDN RMSNorm + SiLU(Z) gate + Q8_1 quant ([T, 4096])
// Launch: grid = dim3(32, T), block = 128
static __global__ void k_gdn_norm_gated_quant_tp1(
    const float* __restrict__ rec_out,    // [T, 4096]
    const float* __restrict__ ssm_norm,   // [128]
    const float* __restrict__ gdn_in_out, // [T, 12352] (Z at +8192)
    int8_t* __restrict__ out_qs,          // [T, 4096]
    float*  __restrict__ out_d,           // [T, 128]
    float eps
) {
    const int h    = blockIdx.x; // 0..31
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int wid  = i >> 5;
    const int lane = i & 31;

    float x = rec_out[size_t(t) * 4096 + h * 128 + i];
    float ss = warp_sum(x * x);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (i == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();

    float z = gdn_in_out[size_t(t) * 12352 + 8192 + h * 128 + i];
    float sig = 1.0f / (1.0f + expf(-z));
    float y = x * inv_rms * ssm_norm[i] * sig;

    const int blk = h * 4 + wid;
    warp_quant_q8_1(y, out_qs + size_t(t) * 4096 + blk * 32, out_d + size_t(t) * 128 + blk, lane);
}

// TP=1 QSA Prep (16 Q-heads + 16 gates + 2 KV-heads stored into paged int8 KV pool!)
// KV pool layout: [phys_tok, 2, 256] int8 + [phys_tok, 2, 8] half
// Launch: grid = dim3(18, T), block = 256
static __global__ void k_qsa_prep_qk_rope_paged_int8_tp1(
    const float* __restrict__ qkv_buf, // [T, 9216]
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float*  __restrict__ q_out,        // [T, 16, 256]
    float*  __restrict__ gate_out,     // [T, 16, 256]
    int8_t* __restrict__ k_qs_pool,    // [max_toks, 2, 256]
    half*   __restrict__ k_d_pool,     // [max_toks, 2, 8]
    int8_t* __restrict__ v_qs_pool,    // [max_toks, 2, 256]
    half*   __restrict__ v_d_pool,     // [max_toks, 2, 8]
    const int32_t* __restrict__ page_table,
    const Batch1GPUPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x; // 0..15 = Q heads, 16..17 = K/V heads 0..1
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;
    const bool is_q = (blk < 16);
    const int kv_h  = blk - 16;
    const int pos   = pkt->pos + t;

    const float* qkv_t = qkv_buf + size_t(t) * 9216;
    const float* src   = is_q ? (qkv_t + blk * 512) : (qkv_t + 8192 + kv_h * 256);
    const float* nw    = is_q ? q_norm_w : k_norm_w;
    const size_t phys_tok = size_t(page_table[pos >> 7]) * kKvPageSize + (pos & 127);

    if (is_q) {
        gate_out[size_t(t) * 4096 + blk * 256 + d] = qkv_t[blk * 512 + 256 + d];
    } else {
        const size_t v_base = (phys_tok * 2 + kv_h) * 256;
        const size_t s_base = (phys_tok * 2 + kv_h) * 8;
        warp_quant_int8_h(qkv_t[8704 + kv_h * 256 + d], v_qs_pool + v_base + wid * 32, v_d_pool + s_base + wid, lane);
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
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float angle = float(pos) * exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[size_t(t) * 4096 + blk * 256 + d] = out_v;
    } else {
        const size_t k_base = (phys_tok * 2 + kv_h) * 256;
        const size_t s_base = (phys_tok * 2 + kv_h) * 8;
        warp_quant_int8_h(out_v, k_qs_pool + k_base + wid * 32, k_d_pool + s_base + wid, lane);
    }
}

// Fused TP=1 QSA QKV[9216] + Indexer QK[640] Prep reading contiguous [T, 9856] (-10 launches across 10L!)
// Launch: grid = dim3(23, T), block = 256 (blk 0..15 = Q, 16..17 = KV 0..1, 18..21 = idx Q 0..3, 22 = idx K)
static __global__ void k_qsa_prep_fused_batch_tp1(
    const float* __restrict__ qkv_idx_buf, // [T, 9856]
    const float* __restrict__ q_norm_w,    // [256]
    const float* __restrict__ k_norm_w,    // [256]
    const float* __restrict__ iq_norm_w,   // [128]
    const float* __restrict__ ik_norm_w,   // [128]
    float*  __restrict__ q_out,            // [T, 16, 256]
    float*  __restrict__ gate_out,         // [T, 16, 256]
    int8_t* __restrict__ k_qs_pool,        // [max_toks, 2, 256]
    half*   __restrict__ k_d_pool,         // [max_toks, 2, 8]
    int8_t* __restrict__ v_qs_pool,        // [max_toks, 2, 256]
    half*   __restrict__ v_d_pool,         // [max_toks, 2, 8]
    int8_t* __restrict__ idx_q_qs,         // [T, 4, 128]
    float*  __restrict__ idx_q_d,          // [T, 4, 4]
    float*  __restrict__ idx_k_f32,        // [T, 128]
    const int32_t* __restrict__ page_table,
    const Batch1GPUPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x; // 0..22
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;
    const int pos  = pkt->pos + t;
    const float* row_t = qkv_idx_buf + size_t(t) * 9856;

    __shared__ float sm[8];
    __shared__ float s_norm[256];
    __shared__ float inv_rms;

    if (blk < 18) {
        const bool is_q = (blk < 16);
        const int kv_h  = blk - 16;
        const float* src = is_q ? (row_t + blk * 512) : (row_t + 8192 + kv_h * 256);
        const float* nw  = is_q ? q_norm_w : k_norm_w;
        const size_t phys_tok = size_t(page_table[pos >> 7]) * kKvPageSize + (pos & 127);

        if (is_q) {
            gate_out[size_t(t) * 4096 + blk * 256 + d] = row_t[blk * 512 + 256 + d];
        } else {
            const size_t v_base = (phys_tok * 2 + kv_h) * 256;
            const size_t s_base = (phys_tok * 2 + kv_h) * 8;
            warp_quant_int8_h(row_t[8704 + kv_h * 256 + d], v_qs_pool + v_base + wid * 32, v_d_pool + s_base + wid, lane);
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
            float angle = float(pos) * exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
            float c = cosf(angle), s = sinf(angle);
            float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
            out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        if (is_q) {
            q_out[size_t(t) * 4096 + blk * 256 + d] = out_v;
        } else {
            const size_t k_base = (phys_tok * 2 + kv_h) * 256;
            const size_t s_base = (phys_tok * 2 + kv_h) * 8;
            warp_quant_int8_h(out_v, k_qs_pool + k_base + wid * 32, k_d_pool + s_base + wid, lane);
        }
    } else {
        const int ib = blk - 18; // 0..3 = idx Q, 4 = idx K
        const bool is_q = (ib < 4);
        if (d < 128) {
            const float* src = row_t + 9216 + ib * 128;
            float x = src[d];
            float ss = warp_sum(x * x);
            if (lane == 0) sm[wid] = ss;
        }
        __syncthreads();
        if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
        __syncthreads();
        if (d < 128) {
            const float* src = row_t + 9216 + ib * 128;
            const float* nw  = is_q ? iq_norm_w : ik_norm_w;
            s_norm[d] = src[d] * inv_rms * nw[d];
        }
        __syncthreads();
        if (d < 128) {
            float out_v = s_norm[d];
            if (d < 64) {
                int pair_i = (d < 32) ? d : (d - 32);
                float angle = float(pos) * exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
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

// TP=1 Paged int8 Split-K FlashDecoding with 8-token shared-KV FA-2 tile + warp-distributed expf!
// 2 KV heads -> 2 CTAs per token, 8 Q-heads share 1 KV head!
// Launch: grid = dim3(T * 2, SPLIT_K), block = 256
template <int SPLIT_K = kQsaSplitK>
static __global__ void k_qsa_flash_paged_int8_splitk_tp1(
    const float*  __restrict__ q,         // [T, 16, 256]
    const int8_t* __restrict__ k_qs_pool, // [max_toks, 2, 256]
    const half*   __restrict__ k_d_pool,  // [max_toks, 2, 8]
    const int8_t* __restrict__ v_qs_pool,
    const half*   __restrict__ v_d_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ sel_blocks, // [T, kIdxTopBlocks] or nullptr
    float* __restrict__ split_acc,        // [T, SPLIT_K, 16, 256]
    float* __restrict__ split_m,          // [T, SPLIT_K, 16]
    float* __restrict__ split_l,          // [T, SPLIT_K, 16]
    const Batch1GPUPacket* __restrict__ pkt
) {
    const int qt   = blockIdx.x >> 1;
    const int kv_h = blockIdx.x & 1;
    const int sk   = blockIdx.y;
    const int qh_l = threadIdx.x >> 5;       // 0..7
    const int qh   = kv_h * 8 + qh_l;        // 0..15
    const int lane = threadIdx.x & 31;

    const int q_pos      = pkt->pos + qt;
    const int seq_len    = q_pos + 1;
    const int n_blocks   = q_pos >> 2;
    const bool sparse    = (sel_blocks != nullptr) && (n_blocks > kIdxTopBlocks);
    const int tail_start = n_blocks * 4;
    const int sparse_end = kIdxTopBlocks * 4;
    const int n_items    = sparse ? (sparse_end + (seq_len - tail_start)) : seq_len;
    const int chunk      = (n_items + SPLIT_K - 1) / SPLIT_K;
    const int i0         = sk * chunk;
    const int i1         = min(n_items, i0 + chunk);

    const size_t ml_idx = (size_t(qt) * SPLIT_K + sk) * 16 + qh;
    if (i0 >= i1) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + size_t(qt) * 4096 + qh * 256);
    float4 qa = q4[lane * 2 + 0], qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float m_max = -1e30f, l_sum = 0.0f;

    __shared__ int2 s_k[8][32];
    __shared__ half s_kd[8][8];
    __shared__ int2 s_v[8][32];
    __shared__ half s_vd[8][8];
    const int grp = lane >> 2;
    const int32_t* sel_row = sparse ? (sel_blocks + size_t(qt) * kIdxTopBlocks) : nullptr;

    for (int it0 = i0; it0 < i1; it0 += 8) {
        const int tile_n = min(8, i1 - it0);
        if (qh_l < tile_n) {
            const int it = it0 + qh_l;
            const int p = !sparse ? it
                                  : ((it < sparse_end) ? (sel_row[it >> 2] * 4 + (it & 3))
                                                       : (tail_start + (it - sparse_end)));
            const size_t phys_tok = size_t(page_table[p >> 7]) * kKvPageSize + (p & 127);
            const size_t kv_base  = (phys_tok * 2 + kv_h) * 256;
            const size_t s_base   = (phys_tok * 2 + kv_h) * 8;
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
            float s = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0);
            sc[j] = s;
            tile_max = fmaxf(tile_max, s);
        }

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
            a0 = fmaf(bvs, float(vb[0]), a0); a1 = fmaf(bvs, float(vb[1]), a1);
            a2 = fmaf(bvs, float(vb[2]), a2); a3 = fmaf(bvs, float(vb[3]), a3);
            a4 = fmaf(bvs, float(vb[4]), a4); a5 = fmaf(bvs, float(vb[5]), a5);
            a6 = fmaf(bvs, float(vb[6]), a6); a7 = fmaf(bvs, float(vb[7]), a7);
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

// TP=1 Split-K Reduce + Sigmoid Gate + Q8_1 Quant ([T, 4096])
// Launch: grid = dim3(16, T), block = 256
template <int SPLIT_K = kQsaSplitK>
static __global__ void k_qsa_flash_reduce_gated_quant_tp1(
    const float* __restrict__ split_acc, // [T, SPLIT_K, 16, 256]
    const float* __restrict__ split_m,   // [T, SPLIT_K, 16]
    const float* __restrict__ split_l,   // [T, SPLIT_K, 16]
    const float* __restrict__ gate,      // [T, 16, 256]
    int8_t* __restrict__ out_qs,         // [T, 4096]
    float*  __restrict__ out_d           // [T, 128]
) {
    const int qh   = blockIdx.x; // 0..15
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;

    float gm = -1e30f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        gm = fmaxf(gm, split_m[(size_t(t) * SPLIT_K + sk) * 16 + qh]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        size_t idx = (size_t(t) * SPLIT_K + sk) * 16 + qh;
        float l = split_l[idx];
        if (l > 0.0f) {
            float scale = expf(split_m[idx] - gm);
            gl += l * scale;
            acc = fmaf(scale, split_acc[idx * 256 + d], acc);
        }
    }
    float g = gate[size_t(t) * 4096 + qh * 256 + d];
    float sg = 1.0f / (1.0f + expf(-g));
    float y = (gl > 0.0f ? (acc / gl) : 0.0f) * sg;

    const int blk = qh * 8 + wid;
    warp_quant_q8_1(y, out_qs + size_t(t) * 4096 + blk * 32, out_d + size_t(t) * 128 + blk, lane);
}

// =============================================================================
// TP=1 Ragged Continuous Batching Kernels (B = 1..16 concurrent requests on 1 GPU!)
// =============================================================================

static __global__ void k_init_ragged_1gpu(
    const Ragged1GPUPacket* __restrict__ pkt,
    float*  __restrict__ res_hc,
    int8_t* __restrict__ ple_qs,
    float*  __restrict__ ple_d
) {
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid;
    const int idx  = blk * 32 + lane;

    float e = pkt->emb[size_t(t) * 2048 + idx];
    float* dst = res_hc + size_t(t) * 8192;
    dst[0 * 2048 + idx] = e;
    dst[1 * 2048 + idx] = e;
    dst[2 * 2048 + idx] = e;
    dst[3 * 2048 + idx] = e;

    float p = pkt->ple[size_t(t) * 2048 + idx];
    warp_quant_q8_1(p, ple_qs + size_t(t) * 2048 + blk * 32, ple_d + size_t(t) * 64 + blk, lane);
}

static __global__ void k_ple_dilated_conv_add_ragged_1gpu(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const half*  __restrict__ ple_conv1d_f16,
    const Ragged1GPUPacket* __restrict__ pkt
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t  = blockIdx.y;
    if (ch >= 8192) return;

    const int pos = pkt->slots[t].pos;
    float* hist   = pkt->slots[t].ple_hist;
    const half* wk = ple_conv1d_f16 + ch * 4;

    float v0 = (pos >= 9) ? hist[((pos - 9) % 9) * 8192 + ch] : 0.0f;
    float v1 = (pos >= 6) ? hist[((pos - 6) % 9) * 8192 + ch] : 0.0f;
    float v2 = (pos >= 3) ? hist[((pos - 3) % 9) * 8192 + ch] : 0.0f;
    float x0 = normed[size_t(t) * 8192 + ch];
    hist[(pos % 9) * 8192 + ch] = x0;

    float conv = __half2float(wk[0]) * v0 + __half2float(wk[1]) * v1
               + __half2float(wk[2]) * v2 + __half2float(wk[3]) * x0;
    float conv_silu = conv / (1.0f + expf(-conv));
    res_hc[size_t(t) * 8192 + ch] += gated[size_t(t) * 8192 + ch] + conv_silu;
}

static __global__ void k_gdn_conv1d_silu_l2_ragged_tp1(
    const float* __restrict__ gdn_in_out, // [B, 12352]
    const float* __restrict__ conv_w,     // [8192, 4]
    float* __restrict__ qkv_out,          // [B, 8192]
    const Ragged1GPUPacket* __restrict__ pkt,
    int gi,
    float eps
) {
    const int head = blockIdx.x; // 0..63
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int ch   = head * 128 + i;

    float* hist = pkt->slots[t].gdn_conv[gi];
    float h0 = hist[0 * 8192 + ch];
    float h1 = hist[1 * 8192 + ch];
    float h2 = hist[2 * 8192 + ch];
    float x  = gdn_in_out[size_t(t) * 12352 + ch];
    hist[0 * 8192 + ch] = h1;
    hist[1 * 8192 + ch] = h2;
    hist[2 * 8192 + ch] = x;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    float y = c / (1.0f + expf(-c));

    if (head < 32) {
        float ss = warp_sum(y * y);
        __shared__ float sm[4];
        int wid = i >> 5, lane = i & 31;
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        __shared__ float inv_n;
        if (i == 0) inv_n = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + eps);
        __syncthreads();
        y *= inv_n;
    }
    qkv_out[size_t(t) * 8192 + ch] = y;
}

static __global__ void k_gdn_recurrent_ragged_tp1(
    const float* __restrict__ qkv_normed, // [B, 8192]
    const float* __restrict__ gdn_in_out, // [B, 12352]
    const float* __restrict__ ssm_a,      // [32]
    const float* __restrict__ ssm_dt,     // [32]
    float* __restrict__ out,              // [B, 4096]
    const Ragged1GPUPacket* __restrict__ pkt,
    int gi
) {
    const int h_v  = blockIdx.x; // 0..31
    const int h_k  = h_v & 15;
    const int col  = blockIdx.y * blockDim.y + threadIdx.y;
    const int t    = blockIdx.z;
    const int lane = threadIdx.x;

    float* state = pkt->slots[t].gdn_ssm[gi];
    const float* q = qkv_normed + size_t(t) * 8192 + h_k * 128;
    const float* k = qkv_normed + size_t(t) * 8192 + 2048 + h_k * 128;
    const float* v = qkv_normed + size_t(t) * 8192 + 4096 + h_v * 128;

    float a_in = gdn_in_out[size_t(t) * 12352 + 12288 + h_v] + ssm_dt[h_v];
    float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    float g_val = expf(ssm_a[h_v] * sp);
    float b_val = 1.0f / (1.0f + expf(-gdn_in_out[size_t(t) * 12352 + 12320 + h_v]));

    float* s_row = state + (size_t(h_v) * 128 + col) * 128;
    float s_reg[4], k_reg[4], q_reg[4];
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = r * 32 + lane;
        s_reg[r] = s_row[i];
        k_reg[r] = k[i];
        q_reg[r] = q[i];
        kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
    }
    float kv_col = __shfl_sync(0xFFFFFFFFu, warp_sum(kv_part), 0);
    float delta_col = (v[col] - g_val * kv_col) * b_val;

    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_reg[r] = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
        s_row[r * 32 + lane] = s_reg[r];
        o_part = fmaf(s_reg[r], q_reg[r], o_part);
    }
    float o_col = warp_sum(o_part);
    if (lane == 0) out[size_t(t) * 4096 + h_v * 128 + col] = o_col * 0.08838834764831845f;
}

static __global__ void k_qsa_prep_qk_rope_paged_int8_ragged_tp1(
    const float* __restrict__ qkv_buf, // [B, 9216]
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float*  __restrict__ q_out,        // [B, 16, 256]
    float*  __restrict__ gate_out,     // [B, 16, 256]
    int8_t* __restrict__ k_qs_pool,
    half*   __restrict__ k_d_pool,
    int8_t* __restrict__ v_qs_pool,
    half*   __restrict__ v_d_pool,
    const Ragged1GPUPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x; // 0..15 = Q, 16..17 = KV 0..1
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;
    const bool is_q = (blk < 16);
    const int kv_h  = blk - 16;
    const int pos   = pkt->slots[t].pos;
    const int32_t* ptbl = pkt->slots[t].page_table;

    const float* qkv_t = qkv_buf + size_t(t) * 9216;
    const float* src   = is_q ? (qkv_t + blk * 512) : (qkv_t + 8192 + kv_h * 256);
    const float* nw    = is_q ? q_norm_w : k_norm_w;
    const size_t phys_tok = size_t(ptbl[pos >> 7]) * kKvPageSize + (pos & 127);

    if (is_q) {
        gate_out[size_t(t) * 4096 + blk * 256 + d] = qkv_t[blk * 512 + 256 + d];
    } else {
        const size_t v_base = (phys_tok * 2 + kv_h) * 256;
        const size_t s_base = (phys_tok * 2 + kv_h) * 8;
        warp_quant_int8_h(qkv_t[8704 + kv_h * 256 + d], v_qs_pool + v_base + wid * 32, v_d_pool + s_base + wid, lane);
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
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float angle = float(pos) * exp2f(log2f(rope_base) * (-0.03125f * float(pair_i)));
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[size_t(t) * 4096 + blk * 256 + d] = out_v;
    } else {
        const size_t k_base = (phys_tok * 2 + kv_h) * 256;
        const size_t s_base = (phys_tok * 2 + kv_h) * 8;
        warp_quant_int8_h(out_v, k_qs_pool + k_base + wid * 32, k_d_pool + s_base + wid, lane);
    }
}

static __global__ void k_qsa_flash_paged_int8_splitk_ragged_tp1(
    const float*  __restrict__ q,
    const int8_t* __restrict__ k_qs_pool,
    const half*   __restrict__ k_d_pool,
    const int8_t* __restrict__ v_qs_pool,
    const half*   __restrict__ v_d_pool,
    const int32_t* __restrict__ sel_blocks, // [B, kIdxTopBlocks] or nullptr
    float* __restrict__ split_acc,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    const Ragged1GPUPacket* __restrict__ pkt
) {
    const int qt   = blockIdx.x >> 1;
    const int kv_h = blockIdx.x & 1;
    const int sk   = blockIdx.y;
    const int qh_l = threadIdx.x >> 5;
    const int qh   = kv_h * 8 + qh_l;
    const int lane = threadIdx.x & 31;

    const int pos0       = pkt->slots[qt].pos;
    const int seq_len    = pos0 + 1;
    const int32_t* ptbl  = pkt->slots[qt].page_table;
    const int n_blocks   = pos0 >> 2;
    const bool sparse    = (sel_blocks != nullptr) && (n_blocks > kIdxTopBlocks);
    const int tail_start = n_blocks * 4;
    const int sparse_end = kIdxTopBlocks * 4;
    const int n_items    = sparse ? (sparse_end + (seq_len - tail_start)) : seq_len;
    const int chunk      = (n_items + kQsaSplitK - 1) / kQsaSplitK;
    const int i0         = sk * chunk;
    const int i1         = min(n_items, i0 + chunk);

    const size_t ml_idx = (size_t(qt) * kQsaSplitK + sk) * 16 + qh;
    if (i0 >= i1) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + size_t(qt) * 4096 + qh * 256);
    float4 qa = q4[lane * 2 + 0], qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float m_max = -1e30f, l_sum = 0.0f;

    __shared__ int2 s_k[8][32];
    __shared__ half s_kd[8][8];
    __shared__ int2 s_v[8][32];
    __shared__ half s_vd[8][8];
    const int grp = lane >> 2;
    const int32_t* sel_row = sparse ? (sel_blocks + size_t(qt) * kIdxTopBlocks) : nullptr;
    for (int it0 = i0; it0 < i1; it0 += 8) {
        const int tile_n = min(8, i1 - it0);
        if (qh_l < tile_n) {
            const int it = it0 + qh_l;
            const int p = !sparse ? it
                                  : ((it < sparse_end) ? (sel_row[it >> 2] * 4 + (it & 3))
                                                       : (tail_start + (it - sparse_end)));
            const size_t phys_tok = size_t(ptbl[p >> 7]) * kKvPageSize + (p & 127);
            const size_t kv_base  = (phys_tok * 2 + kv_h) * 256;
            const size_t s_base   = (phys_tok * 2 + kv_h) * 8;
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
            float s = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0);
            sc[j] = s;
            tile_max = fmaxf(tile_max, s);
        }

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
            a0 = fmaf(bvs, float(vb[0]), a0); a1 = fmaf(bvs, float(vb[1]), a1);
            a2 = fmaf(bvs, float(vb[2]), a2); a3 = fmaf(bvs, float(vb[3]), a3);
            a4 = fmaf(bvs, float(vb[4]), a4); a5 = fmaf(bvs, float(vb[5]), a5);
            a6 = fmaf(bvs, float(vb[6]), a6); a7 = fmaf(bvs, float(vb[7]), a7);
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

} // namespace

// =============================================================================
// Qwen4Model1GPU Loader (Native IQ4_XS + Q4_K MoE + Universal Q8_0 Dense!)
// =============================================================================

bool Qwen4Model1GPU::load(
    const std::string& trunk_path, const std::string& ple_path,
    const std::string& cvec_path, float cvec_alpha, int gpu_id, std::string& err
) {
    auto t0 = std::chrono::steady_clock::now();
    dev_id = gpu_id;
    if (!trunk_gguf.open(trunk_path, err)) return false;
    if (!ple_gguf.open(ple_path, err)) return false;

    has_cvec = false;
    cvec_scale = cvec_alpha;
    if (!cvec_path.empty()) {
        if (!cvec_gguf.open(cvec_path, err)) return false;
        has_cvec = true;
    }

    auto req = [&](const GgufFile& gf, const std::string& name) -> const GgufTensor* {
        const GgufTensor* t = gf.find(name);
        if (!t) err = "missing tensor: " + name;
        return t;
    };

    const GgufTensor* t_embd = require_gguf_tensor(trunk_gguf, "token_embd.weight", err, Qwen4Config::kEmbd, Qwen4Config::kVocab);
    const GgufTensor* t_ple  = require_gguf_tensor(ple_gguf, "per_layer_token_embd.weight", err, Qwen4Config::kPleHeadDim);
    const GgufTensor* t_out  = require_gguf_tensor(trunk_gguf, "output.weight", err, Qwen4Config::kEmbd, Qwen4Config::kVocab);
    const GgufTensor* t_oh_n = req(trunk_gguf, "output_hc_norm.weight");
    const GgufTensor* t_oh_d = req(trunk_gguf, "output_hc_down.weight");
    const GgufTensor* t_oh_u = req(trunk_gguf, "output_hc_up.weight");
    if (!t_embd || !t_ple || !t_out || !t_oh_n || !t_oh_d || !t_oh_u) return false;
    if (!is_supported_embd_type(t_embd->type)) {
        err = std::string("Unsupported token_embd.weight type: ") + ggml_type_info(t_embd->type).name;
        return false;
    }
    if (t_ple->type != GgmlType::Q8_0) {
        err = "per_layer_token_embd.weight must be Q8_0 (pass the Q8_0 PLE shard, e.g. Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf)";
        return false;
    }
    const uint64_t ple_total_rows = ple_head_offset[15] + ple_head_vocab[15];
    if (!check_gguf_tensor_bytes(t_ple, ple_total_rows * (Qwen4Config::kPleHeadDim / 32) * sizeof(BlockQ8_0), err)) {
        return false;
    }
    if (!check_gguf_tensor_bytes(t_oh_n, 8192ULL * sizeof(float), err)) return false;

    h_token_embd_raw = t_embd->data;
    token_embd_type  = t_embd->type;
    h_ple_table      = reinterpret_cast<const BlockQ8_0*>(t_ple->data);

    ::madvise(const_cast<uint8_t*>(t_embd->data), t_embd->nbytes, MADV_WILLNEED);
    ::madvise(const_cast<uint8_t*>(t_ple->data),  t_ple->nbytes,  MADV_WILLNEED);

    // Arena builder for 1 GPU
    struct RawEntry { size_t off, nbytes; const void* src; std::vector<uint8_t> owned; const void** dst; };
    struct Q8Entry  {
        size_t rows, cols, qs_off, d_off;
        MatQ8_0* target;
        std::function<void(int8_t*, uint16_t*)> fn;
    };
    struct Q6KEntry {
        size_t rows, cols, qs_off, qh_off, d2_off;
        MatQ6_K_SOA* target;
        std::function<void(uint8_t*, uint2*, uint32_t*)> fn;
    };
    struct MoeGUEntry {
        size_t qs_off, dl_off;
        const BlockIQ4_XS* gate_src;
        const BlockIQ4_XS* up_src;
        MatIQ4_XS_SOA* target;
    };
    struct MoeDnEntry {
        size_t qs_off, dm_off;
        const BlockQ4_K* src;
        MatQ4_K_SOA* target;
    };

    size_t total = 0;
    std::vector<RawEntry>   raws;
    std::vector<Q8Entry>    q8s;
    std::vector<Q6KEntry>   q6ks;
    std::vector<MoeGUEntry> moes_gu;
    std::vector<MoeDnEntry> moes_dn;

    auto add_raw = [&](const void* src, size_t nbytes, auto** dst) {
        size_t off = align256(total);
        total = off + nbytes;
        raws.push_back({off, nbytes, src, {}, reinterpret_cast<const void**>(dst)});
    };
    auto add_q8 = [&](size_t rows, size_t cols, MatQ8_0* target, std::function<void(int8_t*, uint16_t*)> fn) {
        size_t qoff = align256(total); total = qoff + rows * cols;
        size_t doff = align256(total); total = doff + rows * (cols / 32) * 2;
        q8s.push_back({rows, cols, qoff, doff, target, std::move(fn)});
    };
    auto add_q8_tensor = [&](const GgufTensor* t, size_t rows, size_t cols, MatQ8_0* target) {
        add_q8(rows, cols, target, [t, rows, cols](int8_t* qs, uint16_t* d) {
            convert_gguf_rows_to_soa_q8(t, 0, rows, static_cast<int>(cols), qs, d);
        });
    };
    auto add_q6k = [&](size_t rows, size_t cols, MatQ6_K_SOA* target,
                       std::function<void(uint8_t*, uint2*, uint32_t*)> fn) {
        size_t qsoff = align256(total); total = qsoff + rows * (cols / 2);
        size_t qhoff = align256(total); total = qhoff + rows * (cols / 32) * sizeof(uint2);
        size_t d2off = align256(total); total = d2off + rows * (cols / 32) * sizeof(uint32_t);
        q6ks.push_back({rows, cols, qsoff, qhoff, d2off, target, std::move(fn)});
    };

    const bool env_no_q6k = []() {
        const char* e = std::getenv("SILEX_NO_Q6K");
        return (e && *e && std::atoi(e) != 0);
    }();
    const bool env_q6k_hc = []() {
        const char* e = std::getenv("SILEX_Q6K_HC");
        return (e && *e && std::atoi(e) != 0);
    }();
    const GgufTensor* t0_hcu = trunk_gguf.find("blk.0.hc_attn_up.weight");
    is_q6k_lm = (!env_no_q6k && t_out->type == GgmlType::Q6_K);
    is_q6k_hc = (!env_no_q6k && env_q6k_hc && t0_hcu && t0_hcu->type == GgmlType::Q6_K);

    // Output HC + full LM head [248320, 2048] (native MatQ6_K_SOA when Q6_K: faster + saves ~188 MiB VRAM!)
    add_raw(t_oh_n->data, t_oh_n->nbytes, &out_hc_norm);
    add_q8_tensor(t_oh_d, 256, 8192, &out_hc_down);
    if (is_q6k_hc && t_oh_u->type == GgmlType::Q6_K) {
        add_q6k(8192, 256, &out_hc_up_q6k, [t_oh_u](uint8_t* qs, uint2* qh, uint32_t* d2) {
            const BlockQ6_K* src = reinterpret_cast<const BlockQ6_K*>(t_oh_u->data);
            for (int dim = 0; dim < 2048; ++dim) {
                for (int c = 0; c < 4; ++c) {
                    size_t sr = size_t(c) * 2048 + dim;
                    size_t dr = size_t(dim) * 4 + c;
                    pack_q6_k_row_soa(src + sr, 256, qs + dr * 128, qh + dr * 8, d2 + dr * 8);
                }
            }
        });
    } else {
        add_q8(8192, 256, &out_hc_up_t, [t_oh_u](int8_t* qs, uint16_t* d) {
            std::vector<int8_t> tmp_q(8192 * 256);
            std::vector<uint16_t> tmp_d(8192 * 8);
            convert_gguf_rows_to_soa_q8(t_oh_u, 0, 8192, 256, tmp_q.data(), tmp_d.data());
            for (int dim = 0; dim < 2048; ++dim) {
                for (int c = 0; c < 4; ++c) {
                    size_t sr = size_t(c) * 2048 + dim;
                    size_t dr = size_t(dim) * 4 + c;
                    std::memcpy(qs + dr * 256, tmp_q.data() + sr * 256, 256);
                    std::memcpy(d  + dr * 8,   tmp_d.data() + sr * 8,   8 * 2);
                }
            }
        });
    }
    if (is_q6k_lm) {
        add_q6k(Qwen4Config::kVocab, 2048, &lm_head_q6k, [t_out](uint8_t* qs, uint2* qh, uint32_t* d2) {
            const BlockQ6_K* src = reinterpret_cast<const BlockQ6_K*>(t_out->data);
            std::thread workers[8];
            for (int tid = 0; tid < 8; ++tid) {
                workers[tid] = std::thread([&, tid]() {
                    size_t r0 = (size_t(Qwen4Config::kVocab) * tid) / 8;
                    size_t r1 = (size_t(Qwen4Config::kVocab) * (tid + 1)) / 8;
                    for (size_t i = r0; i < r1; ++i) {
                        pack_q6_k_row_soa(src + i * 8, 2048, qs + i * 1024, qh + i * 64, d2 + i * 64);
                    }
                });
            }
            for (auto& w : workers) w.join();
        });
    } else {
        add_q8_tensor(t_out, Qwen4Config::kVocab, 2048, &lm_head_full);
    }

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        auto& lw = layers[il];

        auto add_hc = [&](const std::string& kind, const float** norm_d, MatQ8_0* down_d,
                          MatQ8_0* up_d, MatQ6_K_SOA* up_q6k_d) -> bool {
            const GgufTensor* tn = req(trunk_gguf, p + "hc_" + kind + "_norm.weight");
            const GgufTensor* td = req(trunk_gguf, p + "hc_" + kind + "_down.weight");
            const GgufTensor* ti = req(trunk_gguf, p + "hc_" + kind + "_inject.weight");
            const GgufTensor* tu = req(trunk_gguf, p + "hc_" + kind + "_up.weight");
            if (!tn || !td || !ti || !tu) return false;
            if (!check_gguf_tensor_bytes(tn, 8192ULL * sizeof(float), err)) return false;
            add_raw(tn->data, tn->nbytes, norm_d);
            add_q8(260, 8192, down_d, [td, ti](int8_t* qs, uint16_t* d) {
                convert_gguf_rows_to_soa_q8(td, 0, 256, 8192, qs, d);
                convert_gguf_rows_to_soa_q8(ti, 0, 4,   8192, qs + 256ULL * 8192, d + 256ULL * 256);
            });
            if (is_q6k_hc && tu->type == GgmlType::Q6_K) {
                add_q6k(8192, 256, up_q6k_d, [tu](uint8_t* qs, uint2* qh, uint32_t* d2) {
                    const BlockQ6_K* src = reinterpret_cast<const BlockQ6_K*>(tu->data);
                    for (int dim = 0; dim < 2048; ++dim) {
                        for (int c = 0; c < 4; ++c) {
                            size_t sr = size_t(c) * 2048 + dim;
                            size_t dr = size_t(dim) * 4 + c;
                            pack_q6_k_row_soa(src + sr, 256, qs + dr * 128, qh + dr * 8, d2 + dr * 8);
                        }
                    }
                });
            } else {
                add_q8(8192, 256, up_d, [tu](int8_t* qs, uint16_t* d) {
                    std::vector<int8_t> tq(8192 * 256);
                    std::vector<uint16_t> td_b(8192 * 8);
                    convert_gguf_rows_to_soa_q8(tu, 0, 8192, 256, tq.data(), td_b.data());
                    for (int dim = 0; dim < 2048; ++dim) {
                        for (int c = 0; c < 4; ++c) {
                            size_t sr = size_t(c) * 2048 + dim;
                            size_t dr = size_t(dim) * 4 + c;
                            std::memcpy(qs + dr * 256, tq.data() + sr * 256, 256);
                            std::memcpy(d  + dr * 8,   td_b.data() + sr * 8, 8 * 2);
                        }
                    }
                });
            }
            return true;
        };
        if (!add_hc("attn", &lw.hc_attn_norm, &lw.hc_attn_down_inj, &lw.hc_attn_up_t, &lw.hc_attn_up_q6k)) return false;
        if (!add_hc("ffn",  &lw.hc_ffn_norm,  &lw.hc_ffn_down_inj,  &lw.hc_ffn_up_t,  &lw.hc_ffn_up_q6k))  return false;

        if (il == Qwen4Config::kPleLayer) {
            const GgufTensor* tpk = req(trunk_gguf, p + "ple_key.weight");
            const GgufTensor* tpv = req(trunk_gguf, p + "ple_value.weight");
            const GgufTensor* tnk = req(trunk_gguf, p + "ple_norm_key.weight");
            const GgufTensor* tnq = req(trunk_gguf, p + "ple_norm_query.weight");
            const GgufTensor* tnc = req(trunk_gguf, p + "ple_norm_conv.weight");
            const GgufTensor* tcv = req(trunk_gguf, p + "ple_conv1d.weight");
            if (!tpk || !tpv || !tnk || !tnq || !tnc || !tcv) return false;
            if (!check_gguf_tensor_bytes(tnk, 8192ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tnq, 8192ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tnc, 8192ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tcv, 8192ULL * 4 * sizeof(uint16_t), err)) return false;
            add_q8(10240, 2048, &lw.ple_key_val, [tpk, tpv](int8_t* qs, uint16_t* d) {
                convert_gguf_rows_to_soa_q8(tpk, 0, 8192, 2048, qs, d);
                convert_gguf_rows_to_soa_q8(tpv, 0, 2048, 2048, qs + 8192ULL * 2048, d + 8192ULL * 64);
            });
            add_raw(tnk->data, tnk->nbytes, &lw.ple_norm_key);
            add_raw(tnq->data, tnq->nbytes, &lw.ple_norm_query);
            add_raw(tnc->data, tnc->nbytes, &lw.ple_norm_conv);
            add_raw(tcv->data, tcv->nbytes, &lw.ple_conv1d);
        }

        if (!Qwen4Config::is_qsa(il)) {
            const GgufTensor* tqkv = req(trunk_gguf, p + "attn_qkv.weight");
            const GgufTensor* tg   = req(trunk_gguf, p + "attn_gate.weight");
            const GgufTensor* ta   = req(trunk_gguf, p + "ssm_alpha.weight");
            const GgufTensor* tb   = req(trunk_gguf, p + "ssm_beta.weight");
            const GgufTensor* tsa  = req(trunk_gguf, p + "ssm_a");
            const GgufTensor* tsdt = req(trunk_gguf, p + "ssm_dt.bias");
            const GgufTensor* tsc  = req(trunk_gguf, p + "ssm_conv1d.weight");
            const GgufTensor* tsn  = req(trunk_gguf, p + "ssm_norm.weight");
            const GgufTensor* tso  = req(trunk_gguf, p + "ssm_out.weight");
            if (!tqkv || !tg || !ta || !tb || !tsa || !tsdt || !tsc || !tsn || !tso) return false;
            if (!check_gguf_tensor_bytes(tsa,  32ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tsdt, 32ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tsc,  8192ULL * 4 * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tsn,  128ULL * sizeof(float), err)) return false;

            add_q8(12352, 2048, &lw.gdn_in_proj, [tqkv, tg, ta, tb](int8_t* qs, uint16_t* d) {
                convert_gguf_rows_to_soa_q8(tqkv, 0, 8192, 2048, qs,                   d);
                convert_gguf_rows_to_soa_q8(tg,   0, 4096, 2048, qs + 8192ULL * 2048,  d + 8192ULL * 64);
                convert_gguf_rows_to_soa_q8(ta,   0, 32,   2048, qs + 12288ULL * 2048, d + 12288ULL * 64);
                convert_gguf_rows_to_soa_q8(tb,   0, 32,   2048, qs + 12320ULL * 2048, d + 12320ULL * 64);
            });
            add_raw(tsa->data,  tsa->nbytes,  &lw.ssm_a);
            add_raw(tsdt->data, tsdt->nbytes, &lw.ssm_dt);
            add_raw(tsc->data,  tsc->nbytes,  &lw.ssm_conv);
            add_raw(tsn->data,  tsn->nbytes,  &lw.ssm_norm);
            add_q8_tensor(tso, 2048, 4096, &lw.ssm_out);
        } else {
            const GgufTensor* tq  = req(trunk_gguf, p + "attn_q.weight");
            const GgufTensor* tk  = req(trunk_gguf, p + "attn_k.weight");
            const GgufTensor* tv  = req(trunk_gguf, p + "attn_v.weight");
            const GgufTensor* tqn = req(trunk_gguf, p + "attn_q_norm.weight");
            const GgufTensor* tkn = req(trunk_gguf, p + "attn_k_norm.weight");
            const GgufTensor* to  = req(trunk_gguf, p + "attn_output.weight");
            if (!tq || !tk || !tv || !tqn || !tkn || !to) return false;
            if (!check_gguf_tensor_bytes(tqn, 256ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tkn, 256ULL * sizeof(float), err)) return false;

            // Fused QSA QKV[9216] + Lightning Indexer QK[640] = [9856, 2048] (zero-copy sub-views!)
            const GgufTensor* t_iq  = req(trunk_gguf, p + "indexer.q_proj.weight");
            const GgufTensor* t_ik  = req(trunk_gguf, p + "indexer.k_proj.weight");
            const GgufTensor* t_iqn = req(trunk_gguf, p + "indexer.q_norm.weight");
            const GgufTensor* t_ikn = req(trunk_gguf, p + "indexer.k_norm.weight");
            if (!t_iq || !t_ik || !t_iqn || !t_ikn) return false;
            if (!check_gguf_tensor_bytes(t_iqn, 128ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(t_ikn, 128ULL * sizeof(float), err)) return false;
            add_q8(9856, 2048, &lw.qsa_qkv_idx_proj, [tq, tk, tv, t_iq, t_ik](int8_t* qs, uint16_t* d) {
                convert_gguf_rows_to_soa_q8(tq,   0, 8192, 2048, qs,                  d);
                convert_gguf_rows_to_soa_q8(tk,   0, 512,  2048, qs + 8192ULL * 2048, d + 8192ULL * 64);
                convert_gguf_rows_to_soa_q8(tv,   0, 512,  2048, qs + 8704ULL * 2048, d + 8704ULL * 64);
                convert_gguf_rows_to_soa_q8(t_iq, 0, 512,  2048, qs + 9216ULL * 2048, d + 9216ULL * 64);
                convert_gguf_rows_to_soa_q8(t_ik, 0, 128,  2048, qs + 9728ULL * 2048, d + 9728ULL * 64);
            });
            add_raw(tqn->data, tqn->nbytes, &lw.attn_q_norm);
            add_raw(tkn->data, tkn->nbytes, &lw.attn_k_norm);
            add_q8_tensor(to, 2048, 4096, &lw.attn_output);
            add_raw(t_iqn->data, t_iqn->nbytes, &lw.idx_q_norm);
            add_raw(t_ikn->data, t_ikn->nbytes, &lw.idx_k_norm);
        }

        // MoE router + ALL 256 experts in native IQ4_XS (gate+up) and Q4_K (down)!
        const GgufTensor* tgi = req(trunk_gguf, p + "ffn_gate_inp.weight");
        const GgufTensor* tge = req(trunk_gguf, p + "ffn_gate_exps.weight");
        const GgufTensor* tue = req(trunk_gguf, p + "ffn_up_exps.weight");
        const GgufTensor* tde = req(trunk_gguf, p + "ffn_down_exps.weight");
        if (!tgi || !tge || !tue || !tde) return false;
        if (tge->type != GgmlType::IQ4_XS || tue->type != GgmlType::IQ4_XS || tde->type != GgmlType::Q4_K) {
            err = "1-GPU UD-IQ4_XS mode requires IQ4_XS gate/up_exps and Q4_K down_exps";
            return false;
        }
        if (!check_gguf_tensor_bytes(tgi, 256ULL * 2048 * sizeof(float), err) ||
            !check_gguf_tensor_bytes(tge, 256ULL * 512 * 8 * sizeof(BlockIQ4_XS), err) ||
            !check_gguf_tensor_bytes(tue, 256ULL * 512 * 8 * sizeof(BlockIQ4_XS), err) ||
            !check_gguf_tensor_bytes(tde, 256ULL * 2048 * 2 * sizeof(BlockQ4_K), err)) return false;
        add_raw(tgi->data, tgi->nbytes, &lw.ffn_gate_inp);
        add_q8_tensor(tgi, 256, 2048, &lw.ffn_gate_inp_q8);
        {
            size_t qoff = align256(total); total = qoff + 256ULL * 1024ULL * 1024ULL;
            size_t doff = align256(total); total = doff + 256ULL * 1024ULL * 64ULL * 2ULL;
            moes_gu.push_back({qoff, doff,
                               reinterpret_cast<const BlockIQ4_XS*>(tge->data),
                               reinterpret_cast<const BlockIQ4_XS*>(tue->data),
                               &lw.moe_gate_up_iq4});
        }
        {
            size_t qoff = align256(total); total = qoff + 256ULL * 2048ULL * 256ULL;
            size_t doff = align256(total); total = doff + 256ULL * 2048ULL * 16ULL * 4ULL;
            moes_dn.push_back({qoff, doff,
                               reinterpret_cast<const BlockQ4_K*>(tde->data),
                               &lw.moe_down_q4k});
        }

        // Shared expert
        const GgufTensor* tsg  = req(trunk_gguf, p + "ffn_gate_shexp.weight");
        const GgufTensor* tsu  = req(trunk_gguf, p + "ffn_up_shexp.weight");
        const GgufTensor* tsd  = req(trunk_gguf, p + "ffn_down_shexp.weight");
        const GgufTensor* tsgi = req(trunk_gguf, p + "ffn_gate_inp_shexp.weight");
        if (!tsg || !tsu || !tsd || !tsgi) return false;
        if (!check_gguf_tensor_bytes(tsgi, 2048ULL * sizeof(float), err)) return false;
        add_q8(1024, 2048, &lw.ffn_gate_up_shexp, [tsg, tsu](int8_t* qs, uint16_t* d) {
            std::vector<int8_t> gq(512 * 2048), uq(512 * 2048);
            std::vector<uint16_t> gd(512 * 64), ud(512 * 64);
            convert_gguf_rows_to_soa_q8(tsg, 0, 512, 2048, gq.data(), gd.data());
            convert_gguf_rows_to_soa_q8(tsu, 0, 512, 2048, uq.data(), ud.data());
            for (int r = 0; r < 512; ++r) {
                std::memcpy(qs + (size_t(r) * 2 + 0) * 2048, gq.data() + size_t(r) * 2048, 2048);
                std::memcpy(d  + (size_t(r) * 2 + 0) * 64,   gd.data() + size_t(r) * 64,   64 * 2);
                std::memcpy(qs + (size_t(r) * 2 + 1) * 2048, uq.data() + size_t(r) * 2048, 2048);
                std::memcpy(d  + (size_t(r) * 2 + 1) * 64,   ud.data() + size_t(r) * 64,   64 * 2);
            }
        });
        add_q8_tensor(tsd, 2048, 512, &lw.ffn_down_shexp);
        add_raw(tsgi->data, tsgi->nbytes, &lw.ffn_gate_inp_shexp);

        if (has_cvec) {
            const GgufTensor* tcv = cvec_gguf.find("direction." + std::to_string(il));
            if (tcv) add_raw(tcv->data, tcv->nbytes, &lw.cvec_dir);
        }
    }

    Q4_CUDA_CHECK(cudaSetDevice(dev_id));
    Q4_CUDA_CHECK(cudaMalloc(&vram_arena, total));
    vram_bytes = total;

    for (const auto& e : raws) {
        const void* src = e.owned.empty() ? e.src : e.owned.data();
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena + e.off, src, e.nbytes, cudaMemcpyHostToDevice));
        *e.dst = vram_arena + e.off;
    }

    // Pack all 256 experts per layer into PRMT IQ4_XS SOA (interleaved gate/up) & HW16 Q4_K SOA using 8 host threads!
    {
        std::vector<uint8_t>  gu_qs(256ULL * 1024ULL * 1024ULL);
        std::vector<uint16_t> gu_dl(256ULL * 1024ULL * 64ULL);
        for (const auto& m : moes_gu) {
            std::thread workers[8];
            for (int tid = 0; tid < 8; ++tid) {
                workers[tid] = std::thread([&, tid]() {
                    for (int e = tid * 32; e < (tid + 1) * 32; ++e) {
                        const BlockIQ4_XS* eg = m.gate_src + size_t(e) * 512ULL * 8ULL;
                        const BlockIQ4_XS* eu = m.up_src   + size_t(e) * 512ULL * 8ULL;
                        uint8_t*  dq = gu_qs.data() + size_t(e) * 1024ULL * 1024ULL;
                        uint16_t* dd = gu_dl.data() + size_t(e) * 1024ULL * 64ULL;
                        for (int r = 0; r < 512; ++r) {
                            pack_iq4_xs_row_prmt(eg + r * 8, 2048, dq + (size_t(r) * 2 + 0) * 1024, dd + (size_t(r) * 2 + 0) * 64);
                            pack_iq4_xs_row_prmt(eu + r * 8, 2048, dq + (size_t(r) * 2 + 1) * 1024, dd + (size_t(r) * 2 + 1) * 64);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + m.qs_off, gu_qs.data(), gu_qs.size(), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + m.dl_off, gu_dl.data(), gu_dl.size() * 2, cudaMemcpyHostToDevice));
            m.target->qs   = reinterpret_cast<const uint8_t*>(vram_arena + m.qs_off);
            m.target->dl   = reinterpret_cast<const half*>(vram_arena + m.dl_off);
            m.target->rows = 256 * 1024;
            m.target->cols = 2048;
        }
    }
    {
        std::vector<uint8_t>  dn_qs(256ULL * 2048ULL * 256ULL);
        std::vector<uint32_t> dn_dm(256ULL * 2048ULL * 16ULL);
        for (const auto& m : moes_dn) {
            std::thread workers[8];
            for (int tid = 0; tid < 8; ++tid) {
                workers[tid] = std::thread([&, tid]() {
                    const size_t r0 = size_t(tid) * 32ULL * 2048ULL;
                    const size_t r1 = size_t(tid + 1) * 32ULL * 2048ULL;
                    for (size_t row = r0; row < r1; ++row) {
                        pack_q4_k_row_hw16(m.src + row * 2, 512, dn_qs.data() + row * 256, dn_dm.data() + row * 16);
                    }
                });
            }
            for (auto& w : workers) w.join();
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + m.qs_off, dn_qs.data(), dn_qs.size(), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + m.dm_off, dn_dm.data(), dn_dm.size() * 4, cudaMemcpyHostToDevice));
            m.target->qs   = reinterpret_cast<const uint8_t*>(vram_arena + m.qs_off);
            m.target->dm   = reinterpret_cast<const half2*>(vram_arena + m.dm_off);
            m.target->rows = 256 * 2048;
            m.target->cols = 512;
        }
    }

    std::vector<int8_t> tmp_qs;
    std::vector<uint16_t> tmp_d;
    for (const auto& e : q8s) {
        size_t qb = e.rows * e.cols;
        size_t de = e.rows * (e.cols / 32);
        if (tmp_qs.size() < qb) tmp_qs.resize(qb);
        if (tmp_d.size() < de) tmp_d.resize(de);
        e.fn(tmp_qs.data(), tmp_d.data());
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena + e.qs_off, tmp_qs.data(), qb, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena + e.d_off,  tmp_d.data(),  de * 2, cudaMemcpyHostToDevice));
        e.target->qs = reinterpret_cast<const int8_t*>(vram_arena + e.qs_off);
        e.target->d  = reinterpret_cast<const half*>(vram_arena + e.d_off);
    }
    // Zero-copy sub-views of fused qsa_qkv_idx_proj [9856, 2048] -> qsa_qkv_proj [9216] + idx_qk_proj [640]
    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        if (Qwen4Config::is_qsa(il)) {
            auto& lw = layers[il];
            lw.qsa_qkv_proj = lw.qsa_qkv_idx_proj;
            lw.idx_qk_proj.qs = lw.qsa_qkv_idx_proj.qs + 9216ULL * 2048;
            lw.idx_qk_proj.d  = lw.qsa_qkv_idx_proj.d  + 9216ULL * 64;
        }
    }
    if (!q6ks.empty()) {
        std::vector<uint8_t>  t6_qs;
        std::vector<uint2>    t6_qh;
        std::vector<uint32_t> t6_d2;
        for (const auto& e : q6ks) {
            size_t qsb = e.rows * (e.cols / 2);
            size_t qhe = e.rows * (e.cols / 32);
            if (t6_qs.size() < qsb) t6_qs.resize(qsb);
            if (t6_qh.size() < qhe) t6_qh.resize(qhe);
            if (t6_d2.size() < qhe) t6_d2.resize(qhe);
            e.fn(t6_qs.data(), t6_qh.data(), t6_d2.data());
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + e.qs_off, t6_qs.data(), qsb, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + e.qh_off, t6_qh.data(), qhe * sizeof(uint2), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(vram_arena + e.d2_off, t6_d2.data(), qhe * sizeof(uint32_t), cudaMemcpyHostToDevice));
            e.target->qs   = reinterpret_cast<const uint8_t*>(vram_arena + e.qs_off);
            e.target->qh   = reinterpret_cast<const uint2*>(vram_arena + e.qh_off);
            e.target->d2   = reinterpret_cast<const half2*>(vram_arena + e.d2_off);
            e.target->rows = static_cast<int>(e.rows);
            e.target->cols = static_cast<int>(e.cols);
        }
    }

    // 4-thread parallel PLE RAM prefault
    {
        const uint8_t* ple_b = reinterpret_cast<const uint8_t*>(t_ple->data);
        const size_t ple_sz = t_ple->nbytes;
        uint64_t partials[4] = {};
        std::thread pt[4];
        for (int ti = 0; ti < 4; ++ti) {
            pt[ti] = std::thread([&, ti]() {
                uint64_t acc = 0;
                size_t lo = (ple_sz * ti) / 4;
                size_t hi = (ple_sz * (ti + 1)) / 4;
                for (size_t off = lo; off < hi; off += 4096) acc += ple_b[off];
                partials[ti] = acc;
            });
        }
        for (auto& th : pt) th.join();
        volatile uint64_t sink = partials[0] + partials[1] + partials[2] + partials[3];
        (void)sink;
    }

    size_t free_b = 0, tot_b = 0;
    Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex-1gpu] Loaded UD-IQ4_XS EP=1/TP=1 on GPU%d in %.2f s | weights=%.2f GiB, free=%.2f GiB | q6k_lm=%d q6k_hc=%d\n",
                dev_id, sec, vram_bytes / 1073741824.0, free_b / 1073741824.0, int(is_q6k_lm), int(is_q6k_hc));
    return true;
}

void Qwen4Model1GPU::destroy() {
    if (vram_arena) {
        cudaSetDevice(dev_id);
        cudaFree(vram_arena);
        vram_arena = nullptr;
    }
    trunk_gguf.close();
    ple_gguf.close();
    cvec_gguf.close();
}

void Qwen4Model1GPU::lookup_token_embd(int32_t tok, float* out_f32) const {
    if (!lookup_token_embd_host(h_token_embd_raw, token_embd_type, tok,
                                Qwen4Config::kVocab, Qwen4Config::kEmbd, out_f32)) {
        std::fprintf(stderr, "[silex-1gpu] WARNING: out-of-range token id %d (vocab=%d)\n", tok, Qwen4Config::kVocab);
    }
}

// EXACT Qwen4 PLE n-gram XOR + EOS-cut hash (shared with model.cu via model_common.hpp!)
void Qwen4Model1GPU::lookup_ple_embd(int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2, float* out_f32) const {
    lookup_ple_embd_host(h_ple_table, ple_mult, ple_head_vocab, ple_head_offset,
                         tok_cur, tok_prev1, tok_prev2,
                         Qwen4Config::kVocab, Qwen4Config::kPleEosId, Qwen4Config::kPleHeadDim, out_f32);
}

// =============================================================================
// Qwen4Engine1GPU Implementation
// =============================================================================

bool Qwen4Engine1GPU::init(Qwen4Model1GPU* model, int max_seq, bool use_graphs, int max_slots) {
    model_ = model;
    dev_id_ = model->dev_id;
    max_seq_ = max_seq;
    max_pages_ = (max_seq + kKvPageSize - 1) / kKvPageSize;
    max_idx_blocks_ = max_pages_ * kIdxBlocksPerPg;
    max_slots_ = std::clamp(max_slots, 1, kMaxBatchSlots1GPU);
    pos_ = 0;
    use_graphs_ = use_graphs;
    slots_.assign(max_slots_, Slot1GPU{});
    free_pages_.clear();
    free_pages_.reserve(max_pages_);
    for (int p = max_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);

    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_s_, cudaStreamNonBlocking));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming));
    commit_inflight_ = false;

    Q4_CUDA_CHECK(cudaHostAlloc(&h_pkt_,      sizeof(Batch1GPUPacket), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_rpkt_,     sizeof(Ragged1GPUPacket), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_best_v_,   kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_best_i_,   kMaxVerifyT * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_max_, kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_se_,  kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_dl_,  kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_tv_,  kMaxVerifyT * kSampleTopK * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_ti_,  kMaxVerifyT * kSampleTopK * sizeof(int32_t), cudaHostAllocPortable));

    alloc_dev(&d_pkt_, 1);
    alloc_dev(&d_rpkt_, 1);
    alloc_dev(&d_taps_, size_t(kMaxChunkT) * DFlash2Drafter::kNumTaps * 2048);

    std::vector<int32_t> ptbl(max_pages_);
    for (int i = 0; i < max_pages_; ++i) ptbl[i] = i;
    alloc_dev(&d_page_table_, max_pages_);
    Q4_CUDA_CHECK(cudaMemcpy(d_page_table_, ptbl.data(), size_t(max_pages_) * sizeof(int32_t), cudaMemcpyHostToDevice));

    alloc_dev(&ple_hist_, 9 * 8192);
    for (int g = 0; g < 30; ++g) {
        alloc_dev(&gdn_conv_[g], 3 * 8192);
        alloc_dev(&gdn_ssm_[g],  32ULL * 128 * 128);
    }
    slot_ple_hist_[0] = ple_hist_;
    slot_page_tbl_[0] = d_page_table_;
    for (int g = 0; g < 30; ++g) {
        slot_gdn_conv_[0][g] = gdn_conv_[g];
        slot_gdn_ssm_[0][g]  = gdn_ssm_[g];
    }
    for (int sid = 1; sid < max_slots_; ++sid) {
        alloc_dev(&slot_ple_hist_[sid], 9 * 8192);
        alloc_dev(&slot_page_tbl_[sid], max_pages_);
        for (int g = 0; g < 30; ++g) {
            alloc_dev(&slot_gdn_conv_[sid][g], 3 * 8192);
            alloc_dev(&slot_gdn_ssm_[sid][g],  32ULL * 128 * 128);
        }
    }
    const size_t kv_toks = size_t(max_pages_) * kKvPageSize;
    for (int q = 0; q < 10; ++q) {
        alloc_dev(&qsa_k_qs_[q], kv_toks * 2 * 256);
        alloc_dev(&qsa_k_d_[q],  kv_toks * 2 * 8);
        alloc_dev(&qsa_v_qs_[q], kv_toks * 2 * 256);
        alloc_dev(&qsa_v_d_[q],  kv_toks * 2 * 8);
        alloc_dev(&idx_k_pool_qs_[q], size_t(max_idx_blocks_) * 128);
        alloc_dev(&idx_k_pool_d_[q],  size_t(max_idx_blocks_) * 4);
        alloc_dev(&idx_k_tail_[q],    4 * 128);
        slot_idx_tail_[0][q] = idx_k_tail_[q];
        for (int sid = 1; sid < max_slots_; ++sid) {
            alloc_dev(&slot_idx_tail_[sid][q], 4 * 128);
        }
        size_t cap = (q == 0) ? kMaxChunkT : kMaxVerifyT;
        alloc_dev(&b_idx_k_save_[q], cap * 128);
    }
    alloc_dev(&b_idx_qk_out_,     size_t(kMaxChunkT) * Qwen4Config::kQsaIdxQK);
    alloc_dev(&b_idx_q_qs_,       size_t(kMaxChunkT) * 4 * 128);
    alloc_dev(&b_idx_q_d_,        size_t(kMaxChunkT) * 4 * 4);
    alloc_dev(&b_idx_scores_,     size_t(64) * max_idx_blocks_);
    alloc_dev(&b_idx_sel_blocks_, size_t(kMaxChunkT) * kIdxTopBlocks);

    alloc_dev(&b_res_hc_,    kMaxChunkT * 8192);
    alloc_dev(&b_hc_xn_,     kMaxChunkT * 8192);
    alloc_dev(&b_hc_xn_qs_,  kMaxChunkT * 8192);
    alloc_dev(&b_hc_xn_d_,   kMaxChunkT * 256);
    alloc_dev(&b_hc_lo_inj_, kMaxChunkT * 260);
    alloc_dev(&b_cur_,       kMaxChunkT * 2048);
    alloc_dev(&b_cur_qs_,    kMaxChunkT * 2048);
    alloc_dev(&b_cur_d_,     kMaxChunkT * 64);
    alloc_dev(&b_attn_out_,  kMaxChunkT * 2048);

    alloc_dev(&b_ple_emb_qs_, kMaxChunkT * 2048);
    alloc_dev(&b_ple_emb_d_,  kMaxChunkT * 64);
    alloc_dev(&b_ple_kv_out_, kMaxChunkT * 10240);
    alloc_dev(&b_ple_kn_,     kMaxChunkT * 8192);
    alloc_dev(&b_ple_qn_,     kMaxChunkT * 8192);
    alloc_dev(&b_ple_gated_,  kMaxChunkT * 8192);
    alloc_dev(&b_ple_normed_, kMaxChunkT * 8192);

    for (int g = 0; g < 30; ++g) {
        size_t cap = (g == 0) ? kMaxChunkT : kMaxVerifyT;
        alloc_dev(&b_gdn_in_[g],  cap * 12352);
        alloc_dev(&b_gdn_qkv_[g], cap * 8192);
    }
    alloc_dev(&b_gdn_rec_,    kMaxChunkT * 4096);
    alloc_dev(&b_attn_in_qs_, kMaxChunkT * 4096);
    alloc_dev(&b_attn_in_d_,  kMaxChunkT * 128);

    alloc_dev(&b_qsa_qkv_,       kMaxChunkT * 9856);
    alloc_dev(&b_qsa_q_,         kMaxChunkT * 4096);
    alloc_dev(&b_qsa_gate_,      kMaxChunkT * 4096);
    alloc_dev(&b_qsa_split_acc_, kMaxChunkT * kQsaSplitK * 16 * 256);
    alloc_dev(&b_qsa_split_m_,   kMaxChunkT * kQsaSplitK * 16);
    alloc_dev(&b_qsa_split_l_,   kMaxChunkT * kQsaSplitK * 16);

    alloc_dev(&b_moe_logits_,   kMaxChunkT * 256);
    alloc_dev(&b_moe_top_e_,    kMaxChunkT * 8);
    alloc_dev(&b_moe_top_w_,    kMaxChunkT * 8);
    alloc_dev(&b_moe_n_loc_,    kMaxChunkT);
    alloc_dev(&b_moe_uniq_e_,   256);
    alloc_dev(&b_moe_uniq_off_, 257);
    alloc_dev(&b_moe_n_uniq_,   1);
    alloc_dev(&b_moe_pair_tok_, kMaxChunkT * 8);
    alloc_dev(&b_moe_s2p_,      kMaxChunkT * 8);
    alloc_dev(&b_moe_pair_hid_, kMaxChunkT * 8 * 512);
    alloc_dev(&b_moe_pair_qs_,  kMaxChunkT * 8 * 512);
    alloc_dev(&b_moe_pair_d_,   kMaxChunkT * 8 * 16);
    alloc_dev(&b_moe_pair_s_,   kMaxChunkT * 8 * 16);
    alloc_dev(&b_moe_pair_out_, kMaxChunkT * 8 * 2048);
    alloc_dev(&b_moe_out_f_,    kMaxChunkT * 2048);

    alloc_dev(&b_shexp_mid_f_,  kMaxChunkT * 512);
    alloc_dev(&b_shexp_mid_qs_, kMaxChunkT * 512);
    alloc_dev(&b_shexp_mid_d_,  kMaxChunkT * 16);
    alloc_dev(&b_shexp_gate_s_, kMaxChunkT);
    alloc_dev(&b_shexp_out_f_,  kMaxChunkT * 2048);

    const int lm_blocks = (Qwen4Config::kVocab + 7) / 8;
    alloc_dev(&b_lm_logits_,   size_t(kMaxVerifyT) * Qwen4Config::kVocab);
    alloc_dev(&b_lm_blk_val_,  size_t(kMaxVerifyT) * lm_blocks);
    alloc_dev(&b_lm_blk_idx_,  size_t(kMaxVerifyT) * lm_blocks);
    alloc_dev(&b_lm_best_val_, kMaxVerifyT);
    alloc_dev(&b_lm_best_idx_, kMaxVerifyT);

    alloc_dev(&b_draft_ids_, kMaxVerifyT);
    alloc_dev(&b_samp_max_,  kMaxVerifyT);
    alloc_dev(&b_samp_se_,   kMaxVerifyT);
    alloc_dev(&b_samp_dl_,   kMaxVerifyT);
    alloc_dev(&b_samp_tv_,   kMaxVerifyT * kSampleTopK);
    alloc_dev(&b_samp_ti_,   kMaxVerifyT * kSampleTopK);
    alloc_dev(&b_samp_c_max_, kMaxVerifyT * kLogitsChunks);
    alloc_dev(&b_samp_c_se_,  kMaxVerifyT * kLogitsChunks);
    alloc_dev(&b_samp_c_tv_,  kMaxVerifyT * kLogitsChunks * kLogitsChunkTopK);
    alloc_dev(&b_samp_c_ti_,  kMaxVerifyT * kLogitsChunks * kLogitsChunkTopK);

    reset_sequence();
    if (use_graphs_) capture_graphs();
    return true;
}

bool Qwen4Engine1GPU::init_dflash2(const std::string& pack_path, std::string& err) {
    if (!model_) { err = "init_dflash2 called before init"; return false; }
    float h_mask[2048];
    model_->lookup_token_embd(dflash2_.mask_token_id, h_mask);
    return dflash2_.load_1gpu(pack_path, dev_id_, h_mask, err);
}

void Qwen4Engine1GPU::destroy() {
    dflash2_.destroy();
    cudaSetDevice(dev_id_);
    if (g_t1_decode_) { cudaGraphExecDestroy(g_t1_decode_); g_t1_decode_ = nullptr; }
    for (int tv = 0; tv <= 8; ++tv) {
        if (g_v_[tv])       { cudaGraphExecDestroy(g_v_[tv]);       g_v_[tv]       = nullptr; }
        if (g_v_stoch_[tv]) { cudaGraphExecDestroy(g_v_stoch_[tv]); g_v_stoch_[tv] = nullptr; }
    }
    if (g_v16_) { cudaGraphExecDestroy(g_v16_); g_v16_ = nullptr; }
    for (int nc = 1; nc <= 8; ++nc) {
        if (g_commit_[nc]) { cudaGraphExecDestroy(g_commit_[nc]); g_commit_[nc] = nullptr; }
    }
    for (int b = 0; b <= kMaxBatchSlots1GPU; ++b) {
        if (g_ragged_[b])       { cudaGraphExecDestroy(g_ragged_[b]);       g_ragged_[b]       = nullptr; }
        if (g_ragged_stoch_[b]) { cudaGraphExecDestroy(g_ragged_stoch_[b]); g_ragged_stoch_[b] = nullptr; }
    }
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    ple_hist_     = slot_ple_hist_[0];
    d_page_table_ = slot_page_tbl_[0];
    for (int g = 0; g < 30; ++g) { gdn_conv_[g] = slot_gdn_conv_[0][g]; gdn_ssm_[g] = slot_gdn_ssm_[0][g]; }
    for (int q = 0; q < 10; ++q) { idx_k_tail_[q] = slot_idx_tail_[0][q]; }
    for (int sid = 1; sid < max_slots_; ++sid) {
        cf(slot_ple_hist_[sid]);
        cf(slot_page_tbl_[sid]);
        for (int g = 0; g < 30; ++g) { cf(slot_gdn_conv_[sid][g]); cf(slot_gdn_ssm_[sid][g]); }
        for (int q = 0; q < 10; ++q) { cf(slot_idx_tail_[sid][q]); }
    }
    cf(d_pkt_); cf(d_rpkt_); cf(d_taps_); cf(d_page_table_); cf(ple_hist_);
    for (int g = 0; g < 30; ++g) { cf(gdn_conv_[g]); cf(gdn_ssm_[g]); cf(b_gdn_in_[g]); cf(b_gdn_qkv_[g]); }
    for (int q = 0; q < 10; ++q) {
        cf(qsa_k_qs_[q]); cf(qsa_k_d_[q]); cf(qsa_v_qs_[q]); cf(qsa_v_d_[q]);
        cf(idx_k_pool_qs_[q]); cf(idx_k_pool_d_[q]); cf(idx_k_tail_[q]); cf(b_idx_k_save_[q]);
    }
    cf(b_idx_qk_out_); cf(b_idx_q_qs_); cf(b_idx_q_d_); cf(b_idx_scores_); cf(b_idx_sel_blocks_);
    cf(b_res_hc_); cf(b_hc_xn_); cf(b_hc_xn_qs_); cf(b_hc_xn_d_); cf(b_hc_lo_inj_);
    cf(b_cur_); cf(b_cur_qs_); cf(b_cur_d_); cf(b_attn_out_);
    cf(b_ple_emb_qs_); cf(b_ple_emb_d_); cf(b_ple_kv_out_); cf(b_ple_kn_); cf(b_ple_qn_); cf(b_ple_gated_); cf(b_ple_normed_);
    cf(b_gdn_rec_); cf(b_attn_in_qs_); cf(b_attn_in_d_);
    cf(b_qsa_qkv_); cf(b_qsa_q_); cf(b_qsa_gate_); cf(b_qsa_split_acc_); cf(b_qsa_split_m_); cf(b_qsa_split_l_);
    cf(b_moe_logits_); cf(b_moe_top_e_); cf(b_moe_top_w_); cf(b_moe_n_loc_);
    cf(b_moe_uniq_e_); cf(b_moe_uniq_off_); cf(b_moe_n_uniq_); cf(b_moe_pair_tok_); cf(b_moe_s2p_);
    cf(b_moe_pair_hid_); cf(b_moe_pair_qs_); cf(b_moe_pair_d_); cf(b_moe_pair_s_); cf(b_moe_pair_out_); cf(b_moe_out_f_);
    cf(b_shexp_mid_f_); cf(b_shexp_mid_qs_); cf(b_shexp_mid_d_); cf(b_shexp_gate_s_); cf(b_shexp_out_f_);
    cf(b_lm_logits_); cf(b_lm_blk_val_); cf(b_lm_blk_idx_); cf(b_lm_best_val_); cf(b_lm_best_idx_);
    cf(b_draft_ids_); cf(b_samp_max_); cf(b_samp_se_); cf(b_samp_dl_); cf(b_samp_tv_); cf(b_samp_ti_);
    cf(b_samp_c_max_); cf(b_samp_c_se_); cf(b_samp_c_tv_); cf(b_samp_c_ti_);
    if (ev_commit_) { cudaEventDestroy(ev_commit_); ev_commit_ = nullptr; }
    if (copy_s_)    { cudaStreamDestroy(copy_s_);   copy_s_    = nullptr; }
    if (stream_)    { cudaStreamDestroy(stream_);   stream_    = nullptr; }
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cfh(h_pkt_); cfh(h_rpkt_); cfh(h_best_v_); cfh(h_best_i_); cfh(h_samp_max_); cfh(h_samp_se_); cfh(h_samp_dl_); cfh(h_samp_tv_); cfh(h_samp_ti_);
}

void Qwen4Engine1GPU::reset_sequence() {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }
    pos_ = 0;
    pending_T_ = 0;
    history_.clear();
    suffix_.reset();
    dflash2_.reset();
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMemsetAsync(ple_hist_, 0, 9 * 8192 * sizeof(float), stream_));
    for (int g = 0; g < 30; ++g) {
        Q4_CUDA_CHECK(cudaMemsetAsync(gdn_conv_[g], 0, 3 * 8192 * sizeof(float), stream_));
        Q4_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_[g],  0, 32ULL * 128 * 128 * sizeof(float), stream_));
    }
    for (int q = 0; q < 10; ++q) {
        Q4_CUDA_CHECK(cudaMemsetAsync(idx_k_tail_[q], 0, 4 * 128 * sizeof(float), stream_));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Qwen4Engine1GPU::record_batch(
    int T, bool commit_immediately, bool compute_logits,
    bool need_sampling_stats, const int32_t* draft_ids_for_stats,
    float inv_temp, bool capture_taps, bool force_write_logits
) {
    const int ny  = (T + 7) / 8;
    const int max_u = std::min(256, T * 8);

    auto dispatch_tb = [](int tc, auto&& fn) -> bool {
        switch (tc) {
            case 1: fn(std::integral_constant<int, 1>{}); return true;
            case 2: fn(std::integral_constant<int, 2>{}); return true;
            case 3: fn(std::integral_constant<int, 3>{}); return true;
            case 4: fn(std::integral_constant<int, 4>{}); return true;
            case 5: fn(std::integral_constant<int, 5>{}); return true;
            case 6: fn(std::integral_constant<int, 6>{}); return true;
            case 7: fn(std::integral_constant<int, 7>{}); return true;
            case 8: fn(std::integral_constant<int, 8>{}); return true;
            default: return false;
        }
    };

    k_init_1gpu_input<<<dim3(16, T), 128, 0, stream_>>>(d_pkt_, b_res_hc_, b_ple_emb_qs_, b_ple_emb_d_);

    auto launch_q8 = [&](auto K_tag, MatQ8_0 W, const int8_t* xqs, const float* xd, float* y, int N) {
        constexpr int K = decltype(K_tag)::value;
        if (T == 1) {
            k_gemv_q8_dp4a<4, K><<<(N + 3) / 4, 128, 0, stream_>>>(W, xqs, xd, y, N);
        } else if (!dispatch_tb(T, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_gemm_q8_dp4a_exact<8, K, TB><<<(N + 7) / 8, 256, 0, stream_>>>(W, xqs, xd, y, N);
        })) {
            k_gemm_q8_dp4a_t8<8, K><<<dim3((N + 7) / 8, ny), 256, 0, stream_>>>(W, xqs, xd, y, N, T);
        }
    };

    bool hc_norm_ready = false;
    auto hc_mix = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                      MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k,
                      const float* res_in, int Tc,
                      float* tap_dst = nullptr, int tap_idx = 0) {
        const int nyc = (Tc + 7) / 8;
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_batch<<<dim3(4, Tc), 256, 0, stream_>>>(
                res_in, w_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        if (dispatch_tb(Tc, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_hc_down_batch_splitk8_exact<TB><<<down_rows, 256, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_ts<TB><<<dim3(64, 1), 512, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, TB,
                    tap_dst, tap_idx);
            } else {
                if constexpr (TB == 1) {
                    k_hc_up_mix_quant_dp4a<<<64, 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_);
                } else if constexpr (TB <= 4) {
                    k_hc_up_mix_quant_ts<TB><<<64, 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_);
                } else if constexpr (TB == 6) {
                    k_hc_up_mix_quant_ts<3><<<dim3(64, 2), 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_);
                } else if constexpr (TB == 8) {
                    k_hc_up_mix_quant_ts<4><<<dim3(64, 2), 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_);
                } else {
                    k_hc_up_mix_quant_batch_dp4a<<<dim3(64, 1), 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, TB);
                }
                if (tap_dst != nullptr) {
                    k_copy_tap_cur_batch<<<dim3(2048 / 256, TB), 256, 0, stream_>>>(b_cur_, tap_dst, tap_idx);
                }
            }
        })) {
            // handled
        } else {
            k_hc_down_batch_splitk4_t8<<<dim3(down_rows, nyc), 128, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows, Tc);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (Tc + 3) / 4), 256, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, Tc,
                    tap_dst, tap_idx);
            } else {
                k_hc_up_mix_quant_batch_dp4a<<<dim3(64, nyc), 256, 0, stream_>>>(
                    w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, Tc);
                if (tap_dst != nullptr) {
                    k_copy_tap_cur_batch<<<dim3(2048 / 256, Tc), 256, 0, stream_>>>(b_cur_, tap_dst, tap_idx);
                }
            }
        }
    };

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const auto& lw = model_->layers[il];

        if (il == Qwen4Config::kPleLayer) {
            hc_norm_ready = false; // PLE mutates res_hc before Layer-1 attn HC!
            MatQ8_0 w_pk = lw.ple_key_val;
            MatQ8_0 w_pv;
            w_pv.qs = lw.ple_key_val.qs + 8192ULL * 2048;
            w_pv.d  = lw.ple_key_val.d  + 8192ULL * 64;
            float* d_pk = b_ple_kv_out_;
            float* d_pv = b_ple_kv_out_ + size_t(kMaxChunkT) * 8192;
            launch_q8(std::integral_constant<int, 2048>{}, w_pk, b_ple_emb_qs_, b_ple_emb_d_, d_pk, 8192);
            launch_q8(std::integral_constant<int, 2048>{}, w_pv, b_ple_emb_qs_, b_ple_emb_d_, d_pv, 2048);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, stream_>>>(d_pk, lw.ple_norm_key, b_ple_kn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, stream_>>>(b_res_hc_, lw.ple_norm_query, b_ple_qn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_gate_value_batch<<<dim3(4, T), 256, 0, stream_>>>(b_ple_kn_, b_ple_qn_, d_pv, b_ple_gated_);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, stream_>>>(b_ple_gated_, lw.ple_norm_conv, b_ple_normed_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add_1gpu<<<dim3(32, T), 256, 0, stream_>>>(b_res_hc_, b_ple_gated_, b_ple_normed_, ple_hist_, lw.ple_conv1d, d_pkt_);
            if (commit_immediately) {
                k_ple_commit_hist_1gpu<<<32, 256, 0, stream_>>>(b_ple_normed_, ple_hist_, d_pkt_, 0, T);
            }
        }

        {
            int ti = capture_taps ? tap_index_for_layer_1gpu(il) : -1;
            hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inj, 260, lw.hc_attn_up_t, lw.hc_attn_up_q6k,
                   b_res_hc_, T, (ti >= 0) ? d_taps_ : nullptr, (ti >= 0) ? ti : 0);
        }

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            float* gdn_in  = commit_immediately ? b_gdn_in_[0]  : b_gdn_in_[gi];
            float* gdn_qkv = commit_immediately ? b_gdn_qkv_[0] : b_gdn_qkv_[gi];
            launch_q8(std::integral_constant<int, 2048>{}, lw.gdn_in_proj, b_cur_qs_, b_cur_d_, gdn_in, 12352);
            k_gdn_conv1d_silu_l2_tp1<<<dim3(64, T), 128, 0, stream_>>>(
                gdn_in, gdn_conv_[gi], lw.ssm_conv, gdn_qkv, Qwen4Config::kRmsEps);
            k_gdn_recurrent_tp1<<<dim3(32, 16), dim3(32, 8), 0, stream_>>>(
                gdn_qkv, gdn_in, lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], b_gdn_rec_, T, commit_immediately);
            if (commit_immediately) {
                k_gdn_commit_conv_hist_tp1<<<32, 256, 0, stream_>>>(gdn_in, gdn_conv_[gi], T);
            }
            k_gdn_norm_gated_quant_tp1<<<dim3(32, T), 128, 0, stream_>>>(
                b_gdn_rec_, lw.ssm_norm, gdn_in, b_attn_in_qs_, b_attn_in_d_, Qwen4Config::kRmsEps);
            launch_q8(std::integral_constant<int, 4096>{}, lw.ssm_out, b_attn_in_qs_, b_attn_in_d_, b_attn_out_, 2048);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            float* idx_k_buf = commit_immediately ? b_idx_k_save_[0] : b_idx_k_save_[qi];
            if (max_seq_ > 2048 && T <= 8) {
                // Fused QSA QKV[9216] + Indexer QK[640] = 1 GEMM + 1 Prep kernel (-20 launches across 10L!)
                launch_q8(std::integral_constant<int, 2048>{}, lw.qsa_qkv_idx_proj, b_cur_qs_, b_cur_d_, b_qsa_qkv_, 9856);
                k_qsa_prep_fused_batch_tp1<<<dim3(23, T), 256, 0, stream_>>>(
                    b_qsa_qkv_, lw.attn_q_norm, lw.attn_k_norm, lw.idx_q_norm, lw.idx_k_norm,
                    b_qsa_q_, b_qsa_gate_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    b_idx_q_qs_, b_idx_q_d_, idx_k_buf, d_page_table_, d_pkt_,
                    Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                k_qsa_idx_score_blocks<<<dim3((max_idx_blocks_ + 255) / 256, 1), 256, 0, stream_>>>(
                    b_idx_q_qs_, b_idx_q_d_, idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, &d_pkt_->pos, b_idx_scores_, max_idx_blocks_, T, 0);
                k_qsa_idx_select_top512<<<T, 512, 0, stream_>>>(
                    b_idx_scores_, &d_pkt_->pos, b_idx_sel_blocks_, max_idx_blocks_, 0);
            } else {
                launch_q8(std::integral_constant<int, 2048>{}, lw.qsa_qkv_proj, b_cur_qs_, b_cur_d_, b_qsa_qkv_, 9216);
                k_qsa_prep_qk_rope_paged_int8_tp1<<<dim3(18, T), 256, 0, stream_>>>(
                    b_qsa_qkv_, lw.attn_q_norm, lw.attn_k_norm,
                    b_qsa_q_, b_qsa_gate_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, d_pkt_, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                if (max_seq_ > 2048) {
                    launch_q8(std::integral_constant<int, 2048>{}, lw.idx_qk_proj,
                              b_cur_qs_, b_cur_d_, b_idx_qk_out_, Qwen4Config::kQsaIdxQK);
                    k_qsa_idx_prep_qk_batch<<<dim3(5, T), 128, 0, stream_>>>(
                        b_idx_qk_out_, lw.idx_q_norm, lw.idx_k_norm, b_idx_q_qs_, b_idx_q_d_,
                        idx_k_buf, &d_pkt_->pos, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                    for (int qoff = 0; qoff < T; qoff += 64) {
                        int nq = std::min(64, T - qoff);
                        k_qsa_idx_score_blocks<<<dim3((max_idx_blocks_ + 255) / 256, (nq + 7) / 8), 256, 0, stream_>>>(
                            b_idx_q_qs_ + size_t(qoff) * 512, b_idx_q_d_ + size_t(qoff) * 16,
                            idx_k_pool_qs_[qi], idx_k_pool_d_[qi], d_page_table_, &d_pkt_->pos,
                            b_idx_scores_, max_idx_blocks_, nq, qoff);
                        k_qsa_idx_select_top512<<<nq, 512, 0, stream_>>>(
                            b_idx_scores_, &d_pkt_->pos, b_idx_sel_blocks_ + size_t(qoff) * kIdxTopBlocks,
                            max_idx_blocks_, qoff);
                    }
                }
            }
            if (T >= 4) {
                k_qsa_flash_paged_int8_splitk_tp1<16><<<dim3(T * 2, 16), 256, 0, stream_>>>(
                    b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, d_pkt_);
                k_qsa_flash_reduce_gated_quant_tp1<16><<<dim3(16, T), 256, 0, stream_>>>(
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_);
            } else {
                k_qsa_flash_paged_int8_splitk_tp1<kQsaSplitK><<<dim3(T * 2, kQsaSplitK), 256, 0, stream_>>>(
                    b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, d_pkt_);
                k_qsa_flash_reduce_gated_quant_tp1<kQsaSplitK><<<dim3(16, T), 256, 0, stream_>>>(
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_);
            }
            if (commit_immediately && max_seq_ > 2048) {
                k_qsa_idx_commit_kpool<<<1, 128, 0, stream_>>>(
                    idx_k_buf, idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, &d_pkt_->pos, 0, T);
            }
            launch_q8(std::integral_constant<int, 4096>{}, lw.attn_output, b_attn_in_qs_, b_attn_in_d_, b_attn_out_, 2048);
        }

        // ZERO PHB AllReduce — 4x-parallel dim3(4, T) fused attention residual + FFN RMSNorm+Quant (-0.75 ms!)
        k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256, 0, stream_>>>(
            b_attn_out_, nullptr, b_res_hc_, b_hc_lo_inj_, nullptr, 0.0f,
            lw.hc_ffn_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = true;

        hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260, lw.hc_ffn_up_t, lw.hc_ffn_up_q6k, b_res_hc_, T);

        // Full EP=1 4-bit MoE (512-thread HW16 PRMT IQ4_XS + HW16 Q4_K SOA, Q8_0 dp4a router + parallel zero!)
        if (T == 1) {
            k_gemm_q8_router_zero_exact<1><<<256, 128, 0, stream_>>>(
                lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, nullptr);
            k_moe_router_topk8_batch<<<1, 32, 0, stream_>>>(
                b_moe_logits_, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, 0, 256);
            k_moe_gate_up_quant_iq4_xs_prmt_t1<<<dim3(16, 8), 256, 0, stream_>>>(
                lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_, b_moe_top_e_, b_moe_n_loc_,
                b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            k_moe_down_reduce_q4_k_hw16_t1<<<2048 / 16, 256, 0, stream_>>>(
                lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
        } else {
            const bool use_atomic = (T >= 2 && T <= 8);
            float* pw_buf  = use_atomic ? b_moe_pair_hid_ : nullptr;
            float* zmo_buf = use_atomic ? b_moe_out_f_    : nullptr;
            if (!dispatch_tb(T, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                k_gemm_q8_router_zero_exact<TB><<<256, 128, 0, stream_>>>(
                    lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, zmo_buf);
                k_moe_topk8_and_group_t8<<<1, 256, 0, stream_>>>(
                    b_moe_logits_, TB, 0, 256, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_,
                    pw_buf, nullptr);
            })) {
                k_gemm_f32_router_batch<<<dim3(256, ny), 128, 0, stream_>>>(lw.ffn_gate_inp, b_cur_, b_moe_logits_, T);
                k_moe_router_topk8_batch<<<T, 32, 0, stream_>>>(
                    b_moe_logits_, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, 0, 256);
                k_moe_group_experts_batch<<<1, 256, 0, stream_>>>(
                    b_moe_top_e_, b_moe_n_loc_, T, 256,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_);
            }
            static const bool use_moe_hw16 = []() {
                const char* e = std::getenv("SILEX_MOE_HW16");
                return !(e && *e && std::atoi(e) == 0);
            }();
            if (use_moe_hw16 && T <= 8) {
                k_moe_batch_gate_up_quant_iq4_xs_hw16<<<dim3(16, max_u), 512, 0, stream_>>>(
                    lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            } else {
                k_moe_batch_gate_up_quant_iq4_xs_prmt<<<dim3(16, max_u), 256, 0, stream_>>>(
                    lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            }
            if (use_atomic) {
                k_moe_batch_down_q4_k_hw16_atomic<<<dim3(128, std::min(48, max_u)), 256, 0, stream_>>>(
                    lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_,
                    b_moe_pair_tok_, pw_buf, b_moe_out_f_);
            } else {
                k_moe_batch_down_q4_k_hw16<<<dim3(128, max_u), 256, 0, stream_>>>(
                    lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_out_);
                k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, stream_>>>(
                    b_moe_pair_out_, b_moe_s2p_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
            }
        }

        // 1x-W-Read 128x128 Shared Expert GU -> L2 mid_f32 -> 256-CTA Shared-Mem Q8_1 DP4A Down!
        if (!dispatch_tb(T, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_shexp_gu_f32_exact<TB><<<128, 128, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_qsa_qkv_, b_shexp_gate_s_);
            k_shexp_down_direct_f32_exact<TB><<<256, 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_qsa_qkv_, b_shexp_gate_s_, b_shexp_out_f_);
        })) {
            k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, T), 256, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
            k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_, b_shexp_out_f_, T);
        }

        // Fuse MoE + SharedExpert + optional cvec + next-layer RMSNorm+Quant (4x-parallel dim3(4, T)!)
        const bool fuse_next = (il + 1 < Qwen4Config::kLayers && (il + 1) != Qwen4Config::kPleLayer);
        const float* next_nw = fuse_next ? model_->layers[il + 1].hc_attn_norm
                                         : ((il + 1 == Qwen4Config::kLayers && compute_logits && !(commit_immediately && T > 1))
                                                ? model_->out_hc_norm : nullptr);
        k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256, 0, stream_>>>(
            b_moe_out_f_, b_shexp_out_f_, b_res_hc_, b_hc_lo_inj_,
            lw.cvec_dir, model_->cvec_scale,
            next_nw, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = (next_nw != nullptr);
    }

    if (compute_logits) {
        const bool last_only = (commit_immediately && T > 1);
        if (last_only) hc_norm_ready = false; // res_lm points to token T-1, not slot 0 of b_hc_xn_!
        const int  T_lm      = last_only ? 1 : T;
        const int  ny_lm     = (T_lm + 7) / 8;
        const float* res_lm  = last_only ? (b_res_hc_ + size_t(T - 1) * 8192) : b_res_hc_;
        const int lm_blocks  = (Qwen4Config::kVocab + 7) / 8;

        hc_mix(model_->out_hc_norm, model_->out_hc_down, 256, model_->out_hc_up_t, model_->out_hc_up_q6k, res_lm, T_lm);
        const bool write_logits = need_sampling_stats || force_write_logits;
        if (model_->is_q6k_lm) {
            if (!dispatch_tb(T_lm, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (write_logits) {
                    k_lmhead_q6_k_argmax_exact<TB, true><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                        b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                } else {
                    k_lmhead_q6_k_argmax_exact<TB, false><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                        nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                }
            })) {
                k_lmhead_q6_k_batch_argmax<<<dim3(lm_blocks, ny_lm), 256, 0, stream_>>>(
                    model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                    b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, T_lm);
            }
        } else {
            if (!dispatch_tb(T_lm, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (write_logits) {
                    k_lmhead_q8_dp4a_argmax_exact<TB, true><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_full, b_cur_qs_, b_cur_d_,
                        b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                } else {
                    k_lmhead_q8_dp4a_argmax_exact<TB, false><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_full, b_cur_qs_, b_cur_d_,
                        nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                }
            })) {
                k_lmhead_batch_dp4a_argmax<<<dim3(lm_blocks, ny_lm), 256, 0, stream_>>>(
                    model_->lm_head_full, b_cur_qs_, b_cur_d_,
                    b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, T_lm);
            }
        }

        if (!need_sampling_stats) {
            k_reduce_argmax_batch_stage2<<<T_lm, 256, 0, stream_>>>(
                b_lm_blk_val_, b_lm_blk_idx_, lm_blocks, b_lm_best_val_, b_lm_best_idx_);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_v_, b_lm_best_val_, T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_i_, b_lm_best_idx_, T_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        } else {
            const int32_t* dev_draft_ids = nullptr;
            const float*   dev_inv_temps = nullptr;
            if (draft_ids_for_stats != nullptr) {
                std::memcpy(h_samp_ti_, draft_ids_for_stats, T_lm * sizeof(int32_t));
                Q4_CUDA_CHECK(cudaMemcpyAsync(b_draft_ids_, h_samp_ti_, T_lm * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                dev_draft_ids = b_draft_ids_;
            } else if (force_write_logits && T_lm <= kMaxVerifyT) {
                // Inside 100%-graphed stochastic verify capture: read draft_ids & inv_temps directly from d_pkt_!
                dev_draft_ids = d_pkt_->draft_ids;
                dev_inv_temps = d_pkt_->inv_temps;
            }
            launch_logits_stats_and_topk(
                stream_, T_lm,
                b_lm_logits_, dev_draft_ids,
                Qwen4Config::kVocab, 0, inv_temp,
                b_samp_c_max_, b_samp_c_se_, b_samp_c_tv_, b_samp_c_ti_,
                b_samp_max_, b_samp_se_, b_samp_dl_, b_samp_tv_, b_samp_ti_,
                dev_inv_temps);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_, b_samp_max_, T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_,  b_samp_se_,  T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_dl_,  b_samp_dl_,  T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_,  b_samp_tv_,  T_lm * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_,  b_samp_ti_,  T_lm * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
    }
}

void Qwen4Engine1GPU::capture_graphs() {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    auto cap = [&](cudaGraphExec_t& exec, int T, bool commit_now, bool taps, bool stoch = false) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_batch(T, commit_now, /*compute_logits=*/true, stoch, nullptr, 1.0f, taps, stoch);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(exec, stream_));
    };
    cap(g_t1_decode_, 1, true,  false, false);
    for (int tv = 2; tv <= 8; ++tv) {
        cap(g_v_[tv],       tv, false, true, false);
        cap(g_v_stoch_[tv], tv, false, true, true);
    }
    cap(g_v16_, 16, false, true, false);
    for (int nc = 1; nc <= 8; ++nc) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(copy_s_, cudaStreamCaptureModeRelaxed));
        k_ple_commit_hist_1gpu<<<32, 256, 0, copy_s_>>>(b_ple_normed_, ple_hist_, d_pkt_, 0, nc);
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (!Qwen4Config::is_qsa(il)) {
                const int gi = Qwen4Config::gdn_idx(il);
                const auto& lw = model_->layers[il];
                k_gdn_commit_conv_hist_tp1<<<32, 256, 0, copy_s_>>>(b_gdn_in_[gi], gdn_conv_[gi], nc);
                k_gdn_recurrent_tp1<<<dim3(32, 16), dim3(32, 8), 0, copy_s_>>>(
                    b_gdn_qkv_[gi], b_gdn_in_[gi], lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], nullptr, nc, true);
            } else if (max_seq_ > 2048) {
                const int qi = Qwen4Config::qsa_idx(il);
                k_qsa_idx_commit_kpool<<<1, 128, 0, copy_s_>>>(
                    b_idx_k_save_[qi], idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, &d_pkt_->pos, 0, nc);
            }
        }
        Q4_CUDA_CHECK(cudaStreamEndCapture(copy_s_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_commit_[nc], g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_commit_[nc], copy_s_));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
    Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
    std::printf("[silex-1gpu] Captured CUDA Graphs on GPU%d (T=1 + T=2..8 greedy/stoch + T=16 verify + commit[1..8], 40L, ZERO AllReduce!)\n", dev_id_);
}

void Qwen4Engine1GPU::run_batch(
    const int32_t* tokens, int T, bool commit_immediately,
    bool compute_logits, bool need_sampling_stats,
    const int32_t* draft_ids_for_stats, float inv_temp,
    bool capture_taps, const float* img_embs, int n_img, int* img_cursor
) {
    const int pos0 = pos_;
    h_pkt_->pos = pos0;
    h_pkt_->T   = T;
    if (need_sampling_stats && T <= kMaxVerifyT) {
        for (int t = 0; t < T; ++t) {
            h_pkt_->draft_ids[t] = draft_ids_for_stats ? draft_ids_for_stats[t] : -1;
            h_pkt_->inv_temps[t] = inv_temp;
        }
    }
    constexpr int32_t kImagePadTok = 248056;
    for (int t = 0; t < T; ++t) {
        int32_t cur = tokens[t];
        int32_t p1 = (t >= 1) ? tokens[t - 1] : ((pos0 >= 1) ? history_[pos0 - 1] : -1);
        int32_t p2 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? ((pos0 >= 1) ? history_[pos0 - 1] : -1)
                                                          : ((pos0 >= 2) ? history_[pos0 - 2] : -1));
        if (cur == kImagePadTok && img_embs && img_cursor && *img_cursor < n_img) {
            std::memcpy(h_pkt_->emb + size_t(t) * 2048, img_embs + size_t(*img_cursor) * 2048, 2048 * sizeof(float));
            (*img_cursor)++;
        } else {
            model_->lookup_token_embd(cur, h_pkt_->emb + size_t(t) * 2048);
        }
        model_->lookup_ple_embd(cur, p1, p2, h_pkt_->ple + size_t(t) * 2048);
    }

    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_commit_, 0));
        commit_inflight_ = false;
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_pkt_, h_pkt_, offsetof(Batch1GPUPacket, emb) + size_t(T) * 2048 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_pkt_->ple, h_pkt_->ple, size_t(T) * 2048 * sizeof(float), cudaMemcpyHostToDevice, stream_));

    const bool is_slot0 = (d_page_table_ == slot_page_tbl_[0]);
    bool use_t1_g = use_graphs_ && is_slot0 && commit_immediately && compute_logits && !capture_taps && !need_sampling_stats && (T == 1);
    bool use_v_g  = use_graphs_ && is_slot0 && !commit_immediately && compute_logits &&
                    ((T >= 2 && T <= 8) || (!need_sampling_stats && T == 16));

    if (use_t1_g) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_t1_decode_, stream_));
    } else if (use_v_g) {
        cudaGraphExec_t vg = (T >= 2 && T <= 8)
                           ? (need_sampling_stats ? g_v_stoch_[T] : g_v_[T])
                           : g_v16_;
        Q4_CUDA_CHECK(cudaGraphLaunch(vg, stream_));
    } else {
        record_batch(T, commit_immediately, compute_logits, need_sampling_stats, draft_ids_for_stats, inv_temp, capture_taps);
    }

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (commit_immediately) {
        if (capture_taps && dflash2_.is_loaded()) {
            dflash2_.append_context_taps(d_taps_, pos0, T, stream_);
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        for (int t = 0; t < T; ++t) {
            history_.push_back(tokens[t]);
            suffix_.append(tokens[t]);
        }
        pos_ += T;
        pending_T_ = 0;
    } else {
        pending_pos0_ = pos0;
        pending_T_ = T;
        pending_has_taps_ = capture_taps;
        for (int t = 0; t < T; ++t) pending_tokens_[t] = tokens[t];
    }
}

void Qwen4Engine1GPU::commit_batch(int n_commit, bool sync) {
    if (pending_T_ <= 0 || n_commit <= 0) return;
    n_commit = std::min(n_commit, pending_T_);
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));

    // Launch CUDA-Graphed PLE + 30x GDN + 10x QSA-idx commit on copy_s_ (slot 0 only; sid>=1 uses eager pointers!)
    const bool is_slot0 = (d_page_table_ == slot_page_tbl_[0]);
    if (use_graphs_ && is_slot0 && n_commit >= 1 && n_commit <= 8 && g_commit_[n_commit]) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_commit_[n_commit], copy_s_));
    } else {
        k_ple_commit_hist_1gpu<<<32, 256, 0, copy_s_>>>(b_ple_normed_, ple_hist_, nullptr, pending_pos0_, n_commit);
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (!Qwen4Config::is_qsa(il)) {
                const int gi = Qwen4Config::gdn_idx(il);
                const auto& lw = model_->layers[il];
                k_gdn_commit_conv_hist_tp1<<<32, 256, 0, copy_s_>>>(b_gdn_in_[gi], gdn_conv_[gi], n_commit);
                k_gdn_recurrent_tp1<<<dim3(32, 16), dim3(32, 8), 0, copy_s_>>>(
                    b_gdn_qkv_[gi], b_gdn_in_[gi], lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], nullptr, n_commit, true);
            } else if (max_seq_ > 2048) {
                const int qi = Qwen4Config::qsa_idx(il);
                k_qsa_idx_commit_kpool<<<1, 128, 0, copy_s_>>>(
                    b_idx_k_save_[qi], idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, nullptr, pending_pos0_, n_commit);
            }
        }
    }
    Q4_CUDA_CHECK(cudaEventRecord(ev_commit_, copy_s_));
    commit_inflight_ = true;

    // Append context taps on stream_ so the immediately-following draft_block_1gpu sees them!
    if (pending_has_taps_ && dflash2_.is_loaded()) {
        dflash2_.append_context_taps(d_taps_, pending_pos0_, n_commit, stream_);
    }
    if (sync) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        commit_inflight_ = false;
    }
    for (int t = 0; t < n_commit; ++t) history_.push_back(pending_tokens_[t]);
    pos_ += n_commit;
    pending_T_ = 0;
}

int32_t Qwen4Engine1GPU::step_token(int32_t token_id, bool compute_logits) {
    run_batch(&token_id, 1, /*commit_immediately=*/true, compute_logits, false, nullptr, 1.0f, false);
    return compute_logits ? h_best_i_[0] : -1;
}

int32_t Qwen4Engine1GPU::prefill_tokens(const int32_t* tokens, int n, const float* img_embs, int n_img) {
    int img_cursor = 0;
    for (int off = 0; off < n; off += kMaxChunkT) {
        int nb = std::min(kMaxChunkT, n - off);
        bool is_last = (off + nb == n);
        bool need_taps = dflash2_.is_loaded() && (off + nb > n - DFlash2Drafter::kWindow);
        run_batch(tokens + off, nb, true, is_last, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
    }
    return h_best_i_[0];
}

void Qwen4Engine1GPU::ensure_shortlist_certified_1gpu(int pos_t, ShardedPosDist& d, const SamplingParams* sp_cert) {
    if (sp_cert == nullptr || SpeculativeSampler::shortlist_is_certified(d, *sp_cert)) return;
    std::vector<float> full_lg(Qwen4Config::kVocab);
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMemcpy(full_lg.data(),
                             b_lm_logits_ + size_t(pos_t) * Qwen4Config::kVocab,
                             size_t(Qwen4Config::kVocab) * sizeof(float), cudaMemcpyDeviceToHost));
    d.cands.resize(Qwen4Config::kVocab);
    for (int i = 0; i < Qwen4Config::kVocab; ++i) d.cands[i] = {full_lg[i], i};
    std::sort(d.cands.begin(), d.cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
}

std::vector<int32_t> Qwen4Engine1GPU::generate_speculative(
    const std::vector<int32_t>& prompt, int max_new_tokens,
    const SamplingParams& sp, bool use_dflash2, bool use_suffix,
    int32_t eos_id, Spec1GPUStats& stats,
    const float* img_embs, int n_img, std::function<void(int32_t)> on_token
) {
    stats = Spec1GPUStats{};
    stats.prompt_tokens = static_cast<int>(prompt.size());
    std::vector<int32_t> gen;
    if (prompt.empty() || max_new_tokens <= 0) return gen;

    reset_sequence();
    FastRng rng(sp.seed);
    const bool greedy = (sp.temperature <= 0.0f);

    auto tp0 = std::chrono::steady_clock::now();
    int32_t anchor = -1;
    if (greedy) {
        anchor = prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), img_embs, n_img);
    } else {
        int img_cursor = 0;
        int n = static_cast<int>(prompt.size());
        if (n > 1) {
            for (int off = 0; off < n - 1; off += kMaxChunkT) {
                int nb = std::min(kMaxChunkT, (n - 1) - off);
                bool need_taps = dflash2_.is_loaded() && (off + nb > n - DFlash2Drafter::kWindow);
                run_batch(prompt.data() + off, nb, true, false, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
            }
        }
        int32_t last_p = prompt.back();
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        run_batch(&last_p, 1, false, true, true, nullptr, inv_t, dflash2_.is_loaded(), img_embs, n_img, &img_cursor);
        ShardedPosDist d;
        d.global_max = h_samp_max_[0];
        d.global_sum_exp = double(h_samp_se_[0]);
        d.draft_logit = -1e30f;
        d.cands.resize(kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[k], h_samp_ti_[k]};
        ensure_shortlist_certified_1gpu(0, d, &sp);
        commit_batch(1);
        std::vector<ShardedPosDist> d1 = {d};
        auto dec = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sp, rng);
        anchor = dec.accepted_tokens[0];
    }
    stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    auto is_stop = [&](int32_t tok) { return tok < 0 || tok == eos_id || tok == 248044 || tok == 248046; };
    if (is_stop(anchor)) return gen;
    gen.push_back(anchor);
    suffix_.append(anchor);
    if (on_token) on_token(anchor);

    auto td0 = std::chrono::steady_clock::now();
    float anchor_emb[2048];
    int32_t verify_buf[kMaxVerifyT];
    int32_t draft_ids_stats[kMaxVerifyT];
    std::vector<ShardedPosDist> pos_dists;

    while (static_cast<int>(gen.size()) < max_new_tokens && pos_ + kMaxVerifyT < max_seq_) {
        const int rem = max_new_tokens - static_cast<int>(gen.size());
        const int max_k = std::min(kMaxVerifyT - 1, rem);

        auto dr0 = std::chrono::steady_clock::now();
        std::vector<int32_t> draft_toks;
        if (use_suffix && max_k >= 2) {
            draft_toks = suffix_.draft(max_k, (use_dflash2 && dflash2_.is_loaded()) ? 8 : 4);
            if (!draft_toks.empty()) stats.suffix_steps++;
        }
        DraftDist q7[7];
        bool has_draft_q = false;
        if (draft_toks.empty() && use_dflash2 && dflash2_.is_loaded() && max_k >= 2) {
            int32_t d7[7]; float p7[7];
            model_->lookup_token_embd(anchor, anchor_emb);
            dflash2_.draft_block_1gpu(pos_, anchor, anchor_emb, model_->lm_head_full,
                                      stream_, b_lm_logits_, d7, p7,
                                      greedy ? nullptr : &sp, greedy ? nullptr : &rng, greedy ? nullptr : q7,
                                      model_->lm_head_q6k);
            has_draft_q = (!greedy && q7[0].n > 0);
            int k = std::min(7, max_k);
            if (k == 7) {
                static int   env_optk  = []() { const char* e = std::getenv("SILEX_OPTK");  return (e && *e) ? std::atoi(e) : -1; }();
                static float env_gamma = []() { const char* e = std::getenv("SILEX_GAMMA"); return (e && *e) ? std::strtof(e, nullptr) : 1.35f; }();
                static int   env_mink  = []() { const char* e = std::getenv("SILEX_MINK");  return (e && *e) ? std::atoi(e) : 1; }();
                static float env_th3   = []() { const char* e = std::getenv("SILEX_TH3");   return (e && *e) ? std::strtof(e, nullptr) : -1.0f; }();
                static float env_th5   = []() { const char* e = std::getenv("SILEX_TH5");   return (e && *e) ? std::strtof(e, nullptr) : -1.0f; }();
                const bool use_optk = (env_optk >= 0) ? (env_optk != 0) : (!greedy && env_th3 < 0.0f && env_th5 < 0.0f);
                if (!use_optk) {
                    float c3 = p7[0] * p7[1] * p7[2];
                    float c5 = c3 * p7[3] * p7[4];
                    const float th3 = (env_th3 >= 0.0f) ? env_th3 : 0.12f;
                    const float th5 = (env_th5 >= 0.0f) ? env_th5 : 0.10f;
                    if (c3 < th3)      k = 3;
                    else if (c5 < th5) k = 5;
                    else               k = 7;
                } else {
                    static constexpr float kVrMs1GPU[9] = {0.0f, 5.40f, 6.20f, 7.00f, 7.80f, 8.65f, 9.50f, 10.30f, 11.10f};
                    static float dr_ms = []() { const char* e = std::getenv("SILEX_DR_MS"); return (e && *e) ? std::strtof(e, nullptr) : 1.15f; }();
                    float best_rate = -1.0f;
                    int best_k = 3;
                    float surv = 1.0f;
                    float etok = 1.0f;
                    for (int kk = 1; kk <= 7; ++kk) {
                        float pi = std::clamp(p7[kk - 1], 0.0f, 1.0f);
                        surv *= (env_gamma == 1.0f) ? pi : std::pow(pi, env_gamma);
                        etok += surv;
                        if (kk >= env_mink) {
                            float rate = etok / (dr_ms + kVrMs1GPU[kk + 1]);
                            if (rate > best_rate) { best_rate = rate; best_k = kk; }
                        }
                    }
                    k = best_k;
                }
            }
            draft_toks.assign(d7, d7 + k);
            stats.dflash2_steps++;
        }
        stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();

        // Fast T=1 raw CUDA Graph path when no drafter is active!
        if (draft_toks.empty() && greedy) {
            int32_t nt = step_token(anchor, true);
            stats.verify_steps++;
            if (is_stop(nt)) break;
            gen.push_back(nt);
            suffix_.append(nt);
            if (on_token) on_token(nt);
            anchor = nt;
            continue;
        }

        const int K = static_cast<int>(draft_toks.size());
        const int T = 1 + K;
        verify_buf[0] = anchor;
        for (int i = 0; i < K; ++i) verify_buf[1 + i] = draft_toks[i];
        stats.verify_steps++;
        stats.draft_proposed += K;

        auto vr0 = std::chrono::steady_clock::now();
        SpeculativeSampler::VerifyDecision dec;
        if (greedy) {
            run_batch(verify_buf, T, false, true, false, nullptr, 1.0f, dflash2_.is_loaded());
            dec = SpeculativeSampler::verify_greedy(h_best_i_, draft_toks.data(), T);
        } else {
            const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
            for (int i = 0; i < K; ++i) draft_ids_stats[i] = draft_toks[i];
            draft_ids_stats[K] = -1;
            run_batch(verify_buf, T, false, true, true, draft_ids_stats, inv_t, dflash2_.is_loaded());
            pos_dists.resize(T);
            for (int t = 0; t < T; ++t) {
                auto& d = pos_dists[t];
                d.global_max = h_samp_max_[t];
                d.global_sum_exp = double(h_samp_se_[t]);
                d.draft_logit = h_samp_dl_[t];
                d.cands.resize(kSampleTopK);
                for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[t * kSampleTopK + k], h_samp_ti_[t * kSampleTopK + k]};
                ensure_shortlist_certified_1gpu(t, d, &sp);
            }
            dec = SpeculativeSampler::verify_stochastic(pos_dists, draft_toks.data(), nullptr, T, sp, rng,
                                                        has_draft_q ? q7 : nullptr);
        }
        stats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();

        auto cm0 = std::chrono::steady_clock::now();
        const bool will_continue = (static_cast<int>(gen.size()) + int(dec.accepted_tokens.size()) < max_new_tokens);
        commit_batch(dec.n_draft_accepted + 1, /*sync=*/!will_continue);
        stats.commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
        stats.draft_accepted += dec.n_draft_accepted;

        bool hit_eos = false;
        for (int32_t tok : dec.accepted_tokens) {
            if (is_stop(tok)) { hit_eos = true; break; }
            gen.push_back(tok);
            suffix_.append(tok);
            if (on_token) on_token(tok);
            if (static_cast<int>(gen.size()) >= max_new_tokens) break;
        }
        if (hit_eos) break;
        anchor = dec.accepted_tokens.back();
    }

    stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    stats.generated_tokens = static_cast<int>(gen.size());
    return gen;
}

// =============================================================================
// 1-GPU Multi-Slot Ragged Continuous Batching (B = 1..16 on 1x RTX 3090!)
// =============================================================================

int Qwen4Engine1GPU::alloc_slot() {
    for (int sid = 0; sid < max_slots_; ++sid) {
        if (!slots_[sid].active) {
            slots_[sid].active = true;
            slots_[sid].pos = 0;
            slots_[sid].history.clear();
            slots_[sid].pages.clear();
            Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
            if (commit_inflight_) {
                Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
                commit_inflight_ = false;
            }
            Q4_CUDA_CHECK(cudaMemsetAsync(slot_ple_hist_[sid], 0, 9 * 8192 * sizeof(float), stream_));
            for (int g = 0; g < 30; ++g) {
                Q4_CUDA_CHECK(cudaMemsetAsync(slot_gdn_conv_[sid][g], 0, 3 * 8192 * sizeof(float), stream_));
                Q4_CUDA_CHECK(cudaMemsetAsync(slot_gdn_ssm_[sid][g],  0, 32ULL * 128 * 128 * sizeof(float), stream_));
            }
            for (int q = 0; q < 10; ++q) {
                Q4_CUDA_CHECK(cudaMemsetAsync(slot_idx_tail_[sid][q], 0, 4 * 128 * sizeof(float), stream_));
            }
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            return sid;
        }
    }
    return -1;
}

void Qwen4Engine1GPU::free_slot(int sid) {
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active) return;
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }
    for (int32_t pg : slots_[sid].pages) free_pages_.push_back(pg);
    slots_[sid].pages.clear();
    slots_[sid].history.clear();
    slots_[sid].pos = 0;
    slots_[sid].active = false;
}

bool Qwen4Engine1GPU::ensure_slot_pages(int sid, int needed_tokens) {
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active) return false;
    const int needed_pages = (std::max(1, needed_tokens) + kKvPageSize - 1) / kKvPageSize;
    auto& pages = slots_[sid].pages;
    if (static_cast<int>(pages.size()) >= needed_pages) return true;
    const int add = needed_pages - static_cast<int>(pages.size());
    if (static_cast<int>(free_pages_.size()) < add) return false;
    const int old_n = static_cast<int>(pages.size());
    for (int i = 0; i < add; ++i) {
        pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(
        slot_page_tbl_[sid] + old_n, pages.data() + old_n,
        size_t(add) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return true;
}

void Qwen4Engine1GPU::bind_slot_as_active(int sid) {
    ple_hist_     = slot_ple_hist_[sid];
    d_page_table_ = slot_page_tbl_[sid];
    for (int g = 0; g < 30; ++g) {
        gdn_conv_[g] = slot_gdn_conv_[sid][g];
        gdn_ssm_[g]  = slot_gdn_ssm_[sid][g];
    }
    for (int q = 0; q < 10; ++q) {
        idx_k_tail_[q] = slot_idx_tail_[sid][q];
    }
    pos_ = slots_[sid].pos;
    history_ = slots_[sid].history;
    pending_T_ = 0;
}

int32_t Qwen4Engine1GPU::prefill_slot(
    int sid, const int32_t* tokens, int n,
    const float* img_embs, int n_img,
    const SamplingParams& sp, FastRng& rng,
    bool* out_of_kv
) {
    if (out_of_kv) *out_of_kv = false;
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active || n <= 0) return -1;
    if (!ensure_slot_pages(sid, n + kMaxVerifyT + 64)) {
        if (out_of_kv) *out_of_kv = true;
        return -2;
    }
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }

    bind_slot_as_active(sid);
    if (sid == 0) {
        dflash2_.reset();
        suffix_.reset();
    }

    int32_t next_tok = -1;
    int img_cursor = 0;
    const bool greedy = (sp.temperature <= 0.0f);
    if (greedy) {
        for (int off = 0; off < n; off += kMaxChunkT) {
            int nb = std::min(kMaxChunkT, n - off);
            bool is_last = (off + nb == n);
            bool need_taps = (sid == 0 && dflash2_.is_loaded() && off + nb > n - DFlash2Drafter::kWindow);
            run_batch(tokens + off, nb, true, is_last, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
        }
        next_tok = h_best_i_[0];
    } else {
        if (n > 1) {
            for (int off = 0; off < n - 1; off += kMaxChunkT) {
                int nb = std::min(kMaxChunkT, (n - 1) - off);
                bool need_taps = (sid == 0 && dflash2_.is_loaded() && off + nb > n - DFlash2Drafter::kWindow);
                run_batch(tokens + off, nb, true, false, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
            }
        }
        int32_t last_p = tokens[n - 1];
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        run_batch(&last_p, 1, false, true, true, nullptr, inv_t, sid == 0 && dflash2_.is_loaded(), img_embs, n_img, &img_cursor);
        ShardedPosDist d;
        d.global_max = h_samp_max_[0];
        d.global_sum_exp = double(h_samp_se_[0]);
        d.draft_logit = -1e30f;
        d.cands.resize(kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[k], h_samp_ti_[k]};
        ensure_shortlist_certified_1gpu(0, d, &sp);
        commit_batch(1, /*sync=*/true);
        std::vector<ShardedPosDist> d1 = {d};
        next_tok = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sp, rng).accepted_tokens[0];
    }

    slots_[sid].pos = pos_;
    slots_[sid].history = history_;
    if (sid == 0 && next_tok >= 0) suffix_.append(next_tok);
    return next_tok;
}

void Qwen4Engine1GPU::resync_slot0_suffix(int32_t anchor) {
    suffix_.reset();
    for (int32_t tok : slots_[0].history) suffix_.append(tok);
    if (anchor >= 0) suffix_.append(anchor);
}

std::vector<int32_t> Qwen4Engine1GPU::step_slot0_speculative(
    int32_t anchor, int max_k,
    const SamplingParams& sp, FastRng& rng,
    bool use_dflash2, bool use_suffix,
    Spec1GPUStats* stats
) {
    bind_slot_as_active(0);
    if (!ensure_slot_pages(0, pos_ + kMaxVerifyT + 16)) return {};
    max_k = std::clamp(max_k, 1, kMaxVerifyT - 1);

    auto dr0 = std::chrono::steady_clock::now();
    std::vector<int32_t> draft_toks;
    if (use_suffix && max_k >= 2) {
        draft_toks = suffix_.draft(max_k, (use_dflash2 && dflash2_.is_loaded()) ? 8 : 4);
        if (!draft_toks.empty() && stats) stats->suffix_steps++;
    }
    DraftDist q7[7];
    bool has_draft_q = false;
    const bool greedy = (sp.temperature <= 0.0f);
    if (draft_toks.empty() && use_dflash2 && dflash2_.is_loaded() && max_k >= 2) {
        float anchor_emb[2048];
        int32_t d7[7]; float p7[7];
        model_->lookup_token_embd(anchor, anchor_emb);
        dflash2_.draft_block_1gpu(pos_, anchor, anchor_emb, model_->lm_head_full,
                                  stream_, b_lm_logits_, d7, p7,
                                  greedy ? nullptr : &sp, greedy ? nullptr : &rng, greedy ? nullptr : q7,
                                  model_->lm_head_q6k);
        has_draft_q = (!greedy && q7[0].n > 0);
        int k = std::min(7, max_k);
        if (k == 7) {
            static int   env_optk  = []() { const char* e = std::getenv("SILEX_OPTK");  return (e && *e) ? std::atoi(e) : -1; }();
            static float env_gamma = []() { const char* e = std::getenv("SILEX_GAMMA"); return (e && *e) ? std::strtof(e, nullptr) : 1.35f; }();
            static int   env_mink  = []() { const char* e = std::getenv("SILEX_MINK");  return (e && *e) ? std::atoi(e) : 1; }();
            static float env_th3   = []() { const char* e = std::getenv("SILEX_TH3");   return (e && *e) ? std::strtof(e, nullptr) : -1.0f; }();
            static float env_th5   = []() { const char* e = std::getenv("SILEX_TH5");   return (e && *e) ? std::strtof(e, nullptr) : -1.0f; }();
            const bool use_optk = (env_optk >= 0) ? (env_optk != 0) : (!greedy && env_th3 < 0.0f && env_th5 < 0.0f);
            if (!use_optk) {
                float c3 = p7[0] * p7[1] * p7[2];
                float c5 = c3 * p7[3] * p7[4];
                const float th3 = (env_th3 >= 0.0f) ? env_th3 : 0.12f;
                const float th5 = (env_th5 >= 0.0f) ? env_th5 : 0.10f;
                if (c3 < th3)      k = 3;
                else if (c5 < th5) k = 5;
                else               k = 7;
            } else {
                static constexpr float kVrMs1GPU[9] = {0.0f, 5.40f, 6.20f, 7.00f, 7.80f, 8.80f, 9.80f, 10.80f, 11.80f};
                static float dr_ms = []() { const char* e = std::getenv("SILEX_DR_MS"); return (e && *e) ? std::strtof(e, nullptr) : 1.25f; }();
                float best_rate = -1.0f;
                int best_k = 3;
                float surv = 1.0f;
                float etok = 1.0f;
                for (int kk = 1; kk <= 7; ++kk) {
                    float pi = std::clamp(p7[kk - 1], 0.0f, 1.0f);
                    surv *= (env_gamma == 1.0f) ? pi : std::pow(pi, env_gamma);
                    etok += surv;
                    if (kk >= env_mink) {
                        float rate = etok / (dr_ms + kVrMs1GPU[kk + 1]);
                        if (rate > best_rate) { best_rate = rate; best_k = kk; }
                    }
                }
                k = best_k;
            }
        }
        draft_toks.assign(d7, d7 + k);
        if (stats) stats->dflash2_steps++;
    }
    if (stats) stats->draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();

    if (draft_toks.empty() && greedy) {
        int32_t nt = step_token(anchor, true);
        if (stats) stats->verify_steps++;
        slots_[0].pos = pos_;
        slots_[0].history = history_;
        if (nt >= 0) suffix_.append(nt);
        return {nt};
    }

    const int K = static_cast<int>(draft_toks.size());
    const int T = 1 + K;
    int32_t verify_buf[kMaxVerifyT];
    verify_buf[0] = anchor;
    for (int i = 0; i < K; ++i) verify_buf[1 + i] = draft_toks[i];
    if (stats) {
        stats->verify_steps++;
        stats->draft_proposed += K;
    }

    auto vr0 = std::chrono::steady_clock::now();
    SpeculativeSampler::VerifyDecision dec;
    if (greedy) {
        run_batch(verify_buf, T, false, true, false, nullptr, 1.0f, dflash2_.is_loaded());
        dec = SpeculativeSampler::verify_greedy(h_best_i_, draft_toks.data(), T);
    } else {
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        int32_t draft_ids_stats[kMaxVerifyT];
        for (int i = 0; i < K; ++i) draft_ids_stats[i] = draft_toks[i];
        draft_ids_stats[K] = -1;
        run_batch(verify_buf, T, false, true, true, draft_ids_stats, inv_t, dflash2_.is_loaded());
        static thread_local std::vector<ShardedPosDist> pos_dists;
        pos_dists.resize(T);
        for (int t = 0; t < T; ++t) {
            auto& d = pos_dists[t];
            d.global_max = h_samp_max_[t];
            d.global_sum_exp = double(h_samp_se_[t]);
            d.draft_logit = h_samp_dl_[t];
            d.cands.resize(kSampleTopK);
            for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[t * kSampleTopK + k], h_samp_ti_[t * kSampleTopK + k]};
            ensure_shortlist_certified_1gpu(t, d, &sp);
        }
        dec = SpeculativeSampler::verify_stochastic(pos_dists, draft_toks.data(), nullptr, T, sp, rng,
                                                    has_draft_q ? q7 : nullptr);
    }
    if (stats) stats->verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();

    auto cm0 = std::chrono::steady_clock::now();
    const int n_commit = dec.n_draft_accepted + 1;
    commit_batch(n_commit, /*sync=*/false);
    if (stats) {
        stats->commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
        stats->draft_accepted += dec.n_draft_accepted;
    }
    slots_[0].pos = pos_;
    if (slots_[0].history.size() + size_t(n_commit) == history_.size()) {
        for (int i = 0; i < n_commit; ++i) {
            slots_[0].history.push_back(history_[history_.size() - size_t(n_commit) + size_t(i)]);
        }
    } else {
        slots_[0].history = history_;
    }
    for (int32_t tok : dec.accepted_tokens) suffix_.append(tok);
    return dec.accepted_tokens;
}

void Qwen4Engine1GPU::record_ragged(int B, bool need_sampling_stats, float inv_temp, bool force_write_logits) {
    const int ny    = (B + 7) / 8;
    const int max_u = std::min(256, B * 8);

    k_init_ragged_1gpu<<<dim3(16, B), 128, 0, stream_>>>(d_rpkt_, b_res_hc_, b_ple_emb_qs_, b_ple_emb_d_);

    bool hc_norm_ready = false;
    auto hc_mix = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                      MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k) {
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(
                b_res_hc_, w_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        if (B == 8) {
            k_hc_down_batch_splitk8_exact<8><<<down_rows, 256, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_ts<4><<<dim3(64, 2), 512, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, 8);
            } else {
                k_hc_up_mix_quant_ts<4><<<dim3(64, 2), 256, 0, stream_>>>(
                    w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_);
            }
        } else {
            k_hc_down_batch_splitk4_t8<<<dim3(down_rows, ny), 128, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows, B);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (B + 3) / 4), 256, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, B);
            } else {
                k_hc_up_mix_quant_batch_dp4a<<<dim3(64, ny), 256, 0, stream_>>>(
                    w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, B);
            }
        }
    };

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const auto& lw = model_->layers[il];

        if (il == Qwen4Config::kPleLayer) {
            hc_norm_ready = false;
            MatQ8_0 w_pk = lw.ple_key_val;
            MatQ8_0 w_pv;
            w_pv.qs = lw.ple_key_val.qs + 8192ULL * 2048;
            w_pv.d  = lw.ple_key_val.d  + 8192ULL * 64;
            float* d_pk = b_ple_kv_out_;
            float* d_pv = b_ple_kv_out_ + size_t(kMaxChunkT) * 8192;
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(8192 / 4, ny), 128, 0, stream_>>>(w_pk, b_ple_emb_qs_, b_ple_emb_d_, d_pk, 8192, B);
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(2048 / 4, ny), 128, 0, stream_>>>(w_pv, b_ple_emb_qs_, b_ple_emb_d_, d_pv, 2048, B);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(d_pk, lw.ple_norm_key, b_ple_kn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(b_res_hc_, lw.ple_norm_query, b_ple_qn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_gate_value_batch<<<dim3(4, B), 256, 0, stream_>>>(b_ple_kn_, b_ple_qn_, d_pv, b_ple_gated_);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(b_ple_gated_, lw.ple_norm_conv, b_ple_normed_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add_ragged_1gpu<<<dim3(32, B), 256, 0, stream_>>>(b_res_hc_, b_ple_gated_, b_ple_normed_, lw.ple_conv1d, d_rpkt_);
        }

        hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inj, 260, lw.hc_attn_up_t, lw.hc_attn_up_q6k);

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            float* gdn_in  = b_gdn_in_[0];
            float* gdn_qkv = b_gdn_qkv_[0];
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3((12352 + 3) / 4, ny), 128, 0, stream_>>>(lw.gdn_in_proj, b_cur_qs_, b_cur_d_, gdn_in, 12352, B);
            k_gdn_conv1d_silu_l2_ragged_tp1<<<dim3(64, B), 128, 0, stream_>>>(gdn_in, lw.ssm_conv, gdn_qkv, d_rpkt_, gi, Qwen4Config::kRmsEps);
            k_gdn_recurrent_ragged_tp1<<<dim3(32, 16, B), dim3(32, 8), 0, stream_>>>(gdn_qkv, gdn_in, lw.ssm_a, lw.ssm_dt, b_gdn_rec_, d_rpkt_, gi);
            k_gdn_norm_gated_quant_tp1<<<dim3(32, B), 128, 0, stream_>>>(b_gdn_rec_, lw.ssm_norm, gdn_in, b_attn_in_qs_, b_attn_in_d_, Qwen4Config::kRmsEps);
            k_gemm_q8_dp4a_t8<4, 4096><<<dim3(2048 / 4, ny), 128, 0, stream_>>>(lw.ssm_out, b_attn_in_qs_, b_attn_in_d_, b_attn_out_, 2048, B);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3((9216 + 3) / 4, ny), 128, 0, stream_>>>(lw.qsa_qkv_proj, b_cur_qs_, b_cur_d_, b_qsa_qkv_, 9216, B);
            k_qsa_prep_qk_rope_paged_int8_ragged_tp1<<<dim3(18, B), 256, 0, stream_>>>(
                b_qsa_qkv_, lw.attn_q_norm, lw.attn_k_norm, b_qsa_q_, b_qsa_gate_,
                qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                d_rpkt_, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
            if (max_seq_ > 2048) {
                k_gemm_q8_dp4a_t8<4, 2048><<<dim3((Qwen4Config::kQsaIdxQK + 3) / 4, ny), 128, 0, stream_>>>(
                    lw.idx_qk_proj, b_cur_qs_, b_cur_d_, b_idx_qk_out_, Qwen4Config::kQsaIdxQK, B);
                k_qsa_idx_prep_qk_ragged<<<dim3(5, B), 128, 0, stream_>>>(
                    b_idx_qk_out_, lw.idx_q_norm, lw.idx_k_norm,
                    b_idx_q_qs_, b_idx_q_d_, b_idx_k_save_[0],
                    d_rpkt_, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                k_qsa_idx_score_blocks_ragged<<<dim3((max_idx_blocks_ + 255) / 256, B), 256, 0, stream_>>>(
                    b_idx_q_qs_, b_idx_q_d_, idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_rpkt_, b_idx_scores_, max_idx_blocks_);
                k_qsa_idx_select_top512_ragged<<<B, 512, 0, stream_>>>(
                    b_idx_scores_, d_rpkt_, b_idx_sel_blocks_, max_idx_blocks_);
            }
            k_qsa_flash_paged_int8_splitk_ragged_tp1<<<dim3(B * 2, kQsaSplitK), 256, 0, stream_>>>(
                b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, d_rpkt_);
            k_qsa_flash_reduce_gated_quant_tp1<<<dim3(16, B), 256, 0, stream_>>>(
                b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_);
            if (max_seq_ > 2048) {
                k_qsa_idx_commit_kpool_ragged<<<B, 128, 0, stream_>>>(
                    b_idx_k_save_[0], idx_k_pool_qs_[qi], idx_k_pool_d_[qi], d_rpkt_, qi);
            }
            k_gemm_q8_dp4a_t8<4, 4096><<<dim3(2048 / 4, ny), 128, 0, stream_>>>(lw.attn_output, b_attn_in_qs_, b_attn_in_d_, b_attn_out_, 2048, B);
        }

        k_hc_combine_and_norm_stream_batch<<<dim3(4, B), 256, 0, stream_>>>(
            b_attn_out_, nullptr, b_res_hc_, b_hc_lo_inj_, nullptr, 0.0f,
            lw.hc_ffn_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = true;

        hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260, lw.hc_ffn_up_t, lw.hc_ffn_up_q6k);

        k_gemm_q8_dp4a_t8<4, 2048><<<dim3(256 / 4, ny), 128, 0, stream_>>>(
            lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, 256, B);
        if (B <= 8) {
            k_moe_topk8_and_group_t8<<<1, 256, 0, stream_>>>(
                b_moe_logits_, B, 0, 256, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_);
        } else {
            k_moe_router_topk8_batch<<<B, 32, 0, stream_>>>(
                b_moe_logits_, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, 0, 256);
            k_moe_group_experts_batch<<<1, 256, 0, stream_>>>(
                b_moe_top_e_, b_moe_n_loc_, B, 256,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_);
        }
        static const bool use_moe_hw16 = []() {
            const char* e = std::getenv("SILEX_MOE_HW16");
            return !(e && *e && std::atoi(e) == 0);
        }();
        if (use_moe_hw16 && B <= 8) {
            k_moe_batch_gate_up_quant_iq4_xs_hw16<<<dim3(16, max_u), 512, 0, stream_>>>(
                lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
        } else {
            k_moe_batch_gate_up_quant_iq4_xs_prmt<<<dim3(16, max_u), 256, 0, stream_>>>(
                lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
        }
        k_moe_batch_down_q4_k_hw16<<<dim3(128, max_u), 256, 0, stream_>>>(
            lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
            b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_out_);
        k_moe_reduce_det_batch<<<dim3(2048 / 256, B), 256, 0, stream_>>>(
            b_moe_pair_out_, b_moe_s2p_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);

        if (B == 8) {
            k_shexp_gu_f32_exact<8><<<128, 128, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_qsa_qkv_, b_shexp_gate_s_);
            k_shexp_down_direct_f32_exact<8><<<256, 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_qsa_qkv_, b_shexp_gate_s_, b_shexp_out_f_);
        } else {
            k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, B), 256, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
            k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_, b_shexp_out_f_, B);
        }

        const bool fuse_next = (il + 1 < Qwen4Config::kLayers && (il + 1) != Qwen4Config::kPleLayer);
        const float* next_nw = fuse_next ? model_->layers[il + 1].hc_attn_norm
                                         : ((il + 1 == Qwen4Config::kLayers) ? model_->out_hc_norm : nullptr);
        k_hc_combine_and_norm_stream_batch<<<dim3(4, B), 256, 0, stream_>>>(
            b_moe_out_f_, b_shexp_out_f_, b_res_hc_, b_hc_lo_inj_,
            lw.cvec_dir, model_->cvec_scale,
            next_nw, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = (next_nw != nullptr);
    }

    const int lm_blocks = (Qwen4Config::kVocab + 7) / 8;
    const bool write_logits = need_sampling_stats || force_write_logits;
    hc_mix(model_->out_hc_norm, model_->out_hc_down, 256, model_->out_hc_up_t, model_->out_hc_up_q6k);
    if (model_->is_q6k_lm) {
        if (!write_logits && B == 8) {
            k_lmhead_q6_k_argmax_exact<8, false><<<lm_blocks, 256, 0, stream_>>>(
                model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
        } else if (write_logits && B == 8) {
            k_lmhead_q6_k_argmax_exact<8, true><<<lm_blocks, 256, 0, stream_>>>(
                model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
        } else {
            k_lmhead_q6_k_batch_argmax<<<dim3(lm_blocks, ny), 256, 0, stream_>>>(
                model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, B);
        }
    } else if (!write_logits && B == 8) {
        k_lmhead_q8_dp4a_argmax_exact<8, false><<<lm_blocks, 256, 0, stream_>>>(
            model_->lm_head_full, b_cur_qs_, b_cur_d_,
            nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
    } else if (write_logits && B == 8) {
        k_lmhead_q8_dp4a_argmax_exact<8, true><<<lm_blocks, 256, 0, stream_>>>(
            model_->lm_head_full, b_cur_qs_, b_cur_d_,
            b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
    } else {
        k_lmhead_batch_dp4a_argmax<<<dim3(lm_blocks, ny), 256, 0, stream_>>>(
            model_->lm_head_full, b_cur_qs_, b_cur_d_,
            b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, B);
    }
    k_reduce_argmax_batch_stage2<<<B, 256, 0, stream_>>>(
        b_lm_blk_val_, b_lm_blk_idx_, lm_blocks, b_lm_best_val_, b_lm_best_idx_);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_v_, b_lm_best_val_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_i_, b_lm_best_idx_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));

    if (need_sampling_stats) {
        launch_logits_stats_and_topk(
            stream_, B,
            b_lm_logits_, nullptr, Qwen4Config::kVocab, 0, inv_temp,
            b_samp_c_max_, b_samp_c_se_, b_samp_c_tv_, b_samp_c_ti_,
            b_samp_max_, b_samp_se_, b_samp_dl_, b_samp_tv_, b_samp_ti_,
            d_rpkt_->inv_temp);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_, b_samp_max_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_,  b_samp_se_,  B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_,  b_samp_tv_,  B * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_,  b_samp_ti_,  B * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
}

bool Qwen4Engine1GPU::decode_slots_ragged(
    const int* sids, const int32_t* toks, int B,
    const SamplingParams* sps, FastRng* rngs,
    int32_t* out_next_toks
) {
    if (B <= 0 || B > kMaxBatchSlots1GPU) return false;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }

    bool any_stoch = false;
    bool any_oom   = false;
    for (int i = 0; i < B; ++i) {
        int sid = sids[i];
        out_next_toks[i] = -1;
        if (!ensure_slot_pages(sid, slots_[sid].pos + 8)) {
            out_next_toks[i] = -2;
            any_oom = true;
        }
        if (sps[i].temperature > 0.0f) {
            any_stoch = true;
        }
    }
    if (any_oom) return false;

    h_rpkt_->B = B;
    for (int i = 0; i < B; ++i) {
        const int sid = sids[i];
        h_rpkt_->inv_temp[i] = (sps[i].temperature > 0.0f) ? (1.0f / std::max(sps[i].temperature, 1e-5f)) : 1.0f;
        auto& desc = h_rpkt_->slots[i];
        desc.pos        = slots_[sid].pos;
        desc.ple_hist   = slot_ple_hist_[sid];
        desc.page_table = slot_page_tbl_[sid];
        for (int g = 0; g < 30; ++g) {
            desc.gdn_conv[g] = slot_gdn_conv_[sid][g];
            desc.gdn_ssm[g]  = slot_gdn_ssm_[sid][g];
        }
        for (int q = 0; q < 10; ++q) {
            desc.idx_tail[q] = slot_idx_tail_[sid][q];
        }
        const auto& hist = slots_[sid].history;
        int32_t p1 = (hist.size() >= 1) ? hist[hist.size() - 1] : -1;
        int32_t p2 = (hist.size() >= 2) ? hist[hist.size() - 2] : -1;
        model_->lookup_token_embd(toks[i], h_rpkt_->emb + size_t(i) * 2048);
        model_->lookup_ple_embd(toks[i], p1, p2, h_rpkt_->ple + size_t(i) * 2048);
    }

    const bool can_graph = use_graphs_ && (B >= 1) && (B <= kMaxBatchSlots1GPU);
    if (can_graph && !any_stoch && !g_ragged_[B]) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_ragged(B, false, 1.0f, false);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_ragged_[B], g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_ragged_[B], stream_));
    } else if (can_graph && any_stoch && !g_ragged_stoch_[B]) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_ragged(B, false, 1.0f, /*force_write_logits=*/true);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_ragged_stoch_[B], g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_ragged_stoch_[B], stream_));
    }

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_rpkt_, h_rpkt_, sizeof(Ragged1GPUPacket), cudaMemcpyHostToDevice, stream_));
    if (can_graph && !any_stoch && g_ragged_[B]) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_ragged_[B], stream_));
    } else if (can_graph && any_stoch && g_ragged_stoch_[B]) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_ragged_stoch_[B], stream_));
        launch_logits_stats_and_topk(
            stream_, B,
            b_lm_logits_, nullptr, Qwen4Config::kVocab, 0, 1.0f,
            b_samp_c_max_, b_samp_c_se_, b_samp_c_tv_, b_samp_c_ti_,
            b_samp_max_, b_samp_se_, b_samp_dl_, b_samp_tv_, b_samp_ti_,
            d_rpkt_->inv_temp);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_, b_samp_max_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_,  b_samp_se_,  B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_,  b_samp_tv_,  B * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_,  b_samp_ti_,  B * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    } else {
        record_ragged(B, any_stoch, 1.0f, any_stoch);
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int i = 0; i < B; ++i) {
        const int sid = sids[i];
        slots_[sid].history.push_back(toks[i]);
        slots_[sid].pos += 1;
        if (sps[i].temperature <= 0.0f) {
            out_next_toks[i] = h_best_i_[i];
        } else {
            ShardedPosDist d;
            d.global_max = h_samp_max_[i];
            d.global_sum_exp = double(h_samp_se_[i]);
            d.draft_logit = -1e30f;
            d.cands.resize(kSampleTopK);
            for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[i * kSampleTopK + k], h_samp_ti_[i * kSampleTopK + k]};
            ensure_shortlist_certified_1gpu(i, d, &sps[i]);
            std::vector<ShardedPosDist> d1 = {d};
            out_next_toks[i] = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sps[i], rngs[i]).accepted_tokens[0];
        }
    }
    return true;
}

} // namespace q4
