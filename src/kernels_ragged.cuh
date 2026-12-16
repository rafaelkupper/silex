#pragma once

#include "kernels_batch.cuh"
#include "kv_cache.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

static constexpr int kMaxBatchSlots = 16;

// Per-token ragged slot descriptor for continuous batching (B = 1..16 concurrent sequences!)
struct RaggedSlotDesc {
    static constexpr int kGdnStates = 42;
    static constexpr int kQsaStates = 14;

    int32_t  pos;            // current position for this slot
    int32_t  pad;
    float*   ple_hist;       // [9, 8192]
    int32_t* page_table;     // [max_pages]
    float*   gdn_conv[kGdnStates];   // each [3, 4096]
    float*   gdn_ssm[kGdnStates];    // each [16, 128, 128]
    float*   idx_tail[kQsaStates];   // each [4, 128]
};

struct alignas(16) RaggedBatchPacket {
    int32_t B; // active slots (1..16)
    int32_t pad[3];
    float inv_temp[kMaxBatchSlots];
    RaggedSlotDesc slots[kMaxBatchSlots];
    float emb[kMaxBatchSlots * 2048];
    float ple[kMaxBatchSlots * 2048];
};

// Init ragged batch inputs: emb[B, 2048] -> res_hc[B, 4, 2048], ple[B, 2048] -> ple_q8[B]
// Shared across TP=1 (Ragged1GPUPacket) and TP=2 (RaggedBatchPacket).
// Launch: grid = dim3(16, B), block = 128
template <typename RaggedPktT = RaggedBatchPacket>
static __global__ void k_init_ragged_input(
    const RaggedPktT* __restrict__ pkt,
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

// Ragged Layer-1 PLE dilated conv + in-place ring update across B independent sequences!
// Launch: grid = dim3(32, B), block = 256
template <typename RaggedPktT = RaggedBatchPacket>
static __global__ void k_ple_dilated_conv_add_ragged(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const half*  __restrict__ ple_conv1d_f16,
    const RaggedPktT* __restrict__ pkt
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

// Ragged GDN Conv1D + SiLU + L2 Norm (templated TP=1 / TP=2, updates each slot's own conv_hist!)
// Launch: grid = dim3(64 / TP, B), block = 128
template <int TP = 2, typename RaggedPktT = RaggedBatchPacket>
static __global__ void k_gdn_conv1d_silu_l2_ragged(
    const float* __restrict__ gdn_in_out, // [B, 12352/TP]
    const float* __restrict__ conv_w,     // [8192/TP, 4]
    float* __restrict__ qkv_out,          // [B, 8192/TP]
    const RaggedPktT* __restrict__ pkt,
    int gi,
    float eps,
    bool write_state = true
) {
    constexpr int kQkv   = 8192 / TP;
    constexpr int kIn    = 12352 / TP;
    constexpr int kQkHds = 32 / TP;

    const int head = blockIdx.x;
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int ch   = head * 128 + i;

    float* hist = pkt->slots[t].gdn_conv[gi];
    float h0 = hist[0 * kQkv + ch];
    float h1 = hist[1 * kQkv + ch];
    float h2 = hist[2 * kQkv + ch];
    float x  = gdn_in_out[size_t(t) * kIn + ch];

    if (write_state) {
        hist[0 * kQkv + ch] = h1;
        hist[1 * kQkv + ch] = h2;
        hist[2 * kQkv + ch] = x;
    }

    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    float y = c / (1.0f + expf(-c));

    if (head < kQkHds) {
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
    qkv_out[size_t(t) * kQkv + ch] = y;
}

// Ragged GDN Recurrence across B independent slots in parallel (templated TP=1 / TP=2)!
// Launch: grid = dim3(32 / TP, 16, B), block = dim3(32, 8)
template <int TP = 2, typename RaggedPktT = RaggedBatchPacket>
static __global__ void k_gdn_recurrent_ragged(
    const float* __restrict__ qkv_normed, // [B, 8192/TP]
    const float* __restrict__ gdn_in_out, // [B, 12352/TP]
    const float* __restrict__ ssm_a,      // [32/TP]
    const float* __restrict__ ssm_dt,     // [32/TP]
    float* __restrict__ out,              // [B, 4096/TP]
    const RaggedPktT* __restrict__ pkt,
    int gi,
    bool write_state = true
) {
    constexpr int kQkv  = 8192 / TP;
    constexpr int kIn   = 12352 / TP;
    constexpr int kOut  = 4096 / TP;
    constexpr int kKHds = 16 / TP;
    constexpr int kKOff = 2048 / TP;
    constexpr int kVOff = 4096 / TP;
    constexpr int kAOff = 12288 / TP;
    constexpr int kBOff = (12288 + 32) / TP;

    const int h_v  = blockIdx.x;
    const int h_k  = h_v & (kKHds - 1);
    const int col  = blockIdx.y * blockDim.y + threadIdx.y;
    const int t    = blockIdx.z;
    const int lane = threadIdx.x;

    float* state = pkt->slots[t].gdn_ssm[gi];
    const float* q = qkv_normed + size_t(t) * kQkv + h_k * 128;
    const float* k = qkv_normed + size_t(t) * kQkv + kKOff + h_k * 128;
    const float* v = qkv_normed + size_t(t) * kQkv + kVOff + h_v * 128;

    float a_in = gdn_in_out[size_t(t) * kIn + kAOff + h_v] + ssm_dt[h_v];
    float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    float g_val = expf(ssm_a[h_v] * sp);
    float b_val = 1.0f / (1.0f + expf(-gdn_in_out[size_t(t) * kIn + kBOff + h_v]));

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
        if (write_state) s_row[r * 32 + lane] = s_reg[r];
        o_part = fmaf(s_reg[r], q_reg[r], o_part);
    }
    float o_col = warp_sum(o_part);
    if (lane == 0) out[size_t(t) * kOut + h_v * 128 + col] = o_col * 0.08838834764831845f;
}

// Ragged Paged int8 QSA Prep (templated TP=1 / TP=2; each slot writes to its own page_table!)
// Launch: grid = dim3((16/TP) + (2/TP), B), block = 256
template <int TP = 2, typename RaggedPktT = RaggedBatchPacket>
static __global__ void k_qsa_prep_qk_rope_paged_int8_ragged(
    const float* __restrict__ qkv_buf,    // [B, 9216/TP]
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float*  __restrict__ q_out,           // [B, 16/TP, 256]
    float*  __restrict__ gate_out,        // [B, 16/TP, 256]
    int8_t* __restrict__ k_qs_pool,
    half*   __restrict__ k_d_pool,
    int8_t* __restrict__ v_qs_pool,
    half*   __restrict__ v_d_pool,
    const RaggedPktT* __restrict__ pkt,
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
    const int pos   = pkt->slots[t].pos;
    const int32_t* ptbl = pkt->slots[t].page_table;

    const float* qkv_t = qkv_buf + size_t(t) * kQkv;
    const float* src   = is_q ? (qkv_t + blk * 512) : (qkv_t + kKOff + kv_h * 256);
    const float* nw    = is_q ? q_norm_w : k_norm_w;
    const size_t phys_tok = size_t(ptbl[pos >> 7]) * kKvPageSize + (pos & 127);

    if (is_q) {
        gate_out[size_t(t) * kQDim + blk * 256 + d] = qkv_t[blk * 512 + 256 + d];
    } else {
        const size_t v_base = (phys_tok * kKVHds + kv_h) * 256;
        const size_t s_base = (phys_tok * kKVHds + kv_h) * 8;
        warp_quant_int8_h(qkv_t[kVOff + kv_h * 256 + d], v_qs_pool + v_base + wid * 32,
                          v_d_pool + s_base + wid, lane);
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
        warp_quant_int8_h(out_v, k_qs_pool + k_base + wid * 32,
                          k_d_pool + s_base + wid, lane);
    }
}

// Ragged Paged int8 Split-K FlashDecoding with 8-token shared-KV FA-2 tile (templated TP=1 / TP=2)!
// Matches single-stream/batch QSA: dense for pos < 2048, sparse Top-512 blocks for pos >= 2048!
// Launch: grid = dim3(B * (2/TP), kQsaSplitK), block = 256
template <int TP = 2, typename RaggedPktT = RaggedBatchPacket>
static __global__ void k_qsa_flash_paged_int8_splitk_ragged(
    const float*   __restrict__ q,          // [B, 16/TP, 256]
    const int8_t*  __restrict__ k_qs_pool,
    const half*    __restrict__ k_d_pool,
    const int8_t*  __restrict__ v_qs_pool,
    const half*    __restrict__ v_d_pool,
    const int32_t* __restrict__ sel_blocks, // [B, kIdxTopBlocks] or nullptr
    float* __restrict__ split_acc,          // [B, kQsaSplitK, 16/TP, 256]
    float* __restrict__ split_m,            // [B, kQsaSplitK, 16/TP]
    float* __restrict__ split_l,            // [B, kQsaSplitK, 16/TP]
    const RaggedPktT* __restrict__ pkt
) {
    constexpr int kQHds  = 16 / TP;
    constexpr int kKVHds = 2 / TP;
    constexpr int kQDim  = kQHds * 256;

    const int qt   = (kKVHds == 1) ? blockIdx.x : (blockIdx.x / kKVHds);
    const int kv_h = (kKVHds == 1) ? 0 : (blockIdx.x % kKVHds);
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

    const size_t ml_idx = (size_t(qt) * kQsaSplitK + sk) * kQHds + qh;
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

} // namespace q4
