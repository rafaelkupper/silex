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
    int32_t  pos;            // current position for this slot
    int32_t  pad;
    float*   ple_hist;       // [9, 8192]
    int32_t* page_table;     // [max_pages]
    float*   gdn_conv[30];   // each [3, 4096]
    float*   gdn_ssm[30];    // each [16, 128, 128]
    float*   idx_tail[10];   // each [4, 128]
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
// Launch: grid = dim3(16, B), block = 128
static __global__ void k_init_ragged_input(
    const RaggedBatchPacket* __restrict__ pkt,
    float*  __restrict__ res_hc,
    int8_t* __restrict__ ple_qs,
    float*  __restrict__ ple_d
) {
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid;
    const int idx  = blk * 32 + lane;

    float e = pkt->emb[t * 2048 + idx];
    float* dst = res_hc + size_t(t) * 8192;
    dst[0 * 2048 + idx] = e;
    dst[1 * 2048 + idx] = e;
    dst[2 * 2048 + idx] = e;
    dst[3 * 2048 + idx] = e;

    float p = pkt->ple[t * 2048 + idx];
    warp_quant_q8_1(p, ple_qs + size_t(t) * 2048 + blk * 32, ple_d + size_t(t) * 64 + blk, lane);
}

// Ragged Layer-1 PLE dilated conv + in-place ring update across B independent sequences!
// Launch: grid = dim3(32, B), block = 256
static __global__ void k_ple_dilated_conv_add_ragged(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const half*  __restrict__ ple_conv1d_f16,
    const RaggedBatchPacket* __restrict__ pkt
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

// Ragged TP=2 GDN Conv1D + SiLU + L2 Norm (updates each slot's own conv_hist[3, 4096]!)
// Launch: grid = dim3(32, B), block = 128
static __global__ void k_gdn_conv1d_silu_l2_ragged_tp2(
    const float* __restrict__ gdn_in_out, // [B, 6176]
    const float* __restrict__ conv_w,     // [4096, 4]
    float* __restrict__ qkv_out,          // [B, 4096]
    const RaggedBatchPacket* __restrict__ pkt,
    int gi,
    float eps,
    bool write_state = true
) {
    const int head = blockIdx.x;
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int ch   = head * 128 + i;

    float* hist = pkt->slots[t].gdn_conv[gi];
    float h0 = hist[0 * 4096 + ch];
    float h1 = hist[1 * 4096 + ch];
    float h2 = hist[2 * 4096 + ch];
    float x  = gdn_in_out[size_t(t) * 6176 + ch];

    if (write_state) {
        hist[0 * 4096 + ch] = h1;
        hist[1 * 4096 + ch] = h2;
        hist[2 * 4096 + ch] = x;
    }

    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    float y = c / (1.0f + expf(-c));

    if (head < 16) {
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
    qkv_out[size_t(t) * 4096 + ch] = y;
}

// Ragged TP=2 GDN Recurrence across B independent slots in parallel!
// Launch: grid = dim3(16, 16, B), block = dim3(32, 8)
static __global__ void k_gdn_recurrent_ragged_tp2(
    const float* __restrict__ qkv_normed, // [B, 4096]
    const float* __restrict__ gdn_in_out, // [B, 6176]
    const float* __restrict__ ssm_a,      // [16]
    const float* __restrict__ ssm_dt,     // [16]
    float* __restrict__ out,              // [B, 2048]
    const RaggedBatchPacket* __restrict__ pkt,
    int gi,
    bool write_state = true
) {
    const int h_v  = blockIdx.x;
    const int h_k  = h_v & 7;
    const int col  = blockIdx.y * blockDim.y + threadIdx.y;
    const int t    = blockIdx.z;
    const int lane = threadIdx.x;

    float* state = pkt->slots[t].gdn_ssm[gi];
    const float* q = qkv_normed + size_t(t) * 4096 + h_k * 128;
    const float* k = qkv_normed + size_t(t) * 4096 + 1024 + h_k * 128;
    const float* v = qkv_normed + size_t(t) * 4096 + 2048 + h_v * 128;

    float a_in = gdn_in_out[size_t(t) * 6176 + 6144 + h_v] + ssm_dt[h_v];
    float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    float g_val = expf(ssm_a[h_v] * sp);
    float b_val = 1.0f / (1.0f + expf(-gdn_in_out[size_t(t) * 6176 + 6160 + h_v]));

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
    if (lane == 0) out[size_t(t) * 2048 + h_v * 128 + col] = o_col * 0.08838834764831845f;
}

// Ragged Paged int8 QSA Prep (each slot t writes to its own page_table[pos >> 7]!)
// Launch: grid = dim3(9, B), block = 256
static __global__ void k_qsa_prep_qk_rope_paged_int8_ragged(
    const float* __restrict__ qkv_buf,    // [B, 4608]
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float*  __restrict__ q_out,           // [B, 8, 256]
    float*  __restrict__ gate_out,        // [B, 8, 256]
    int8_t* __restrict__ k_qs_pool,
    half*   __restrict__ k_d_pool,
    int8_t* __restrict__ v_qs_pool,
    half*   __restrict__ v_d_pool,
    const RaggedBatchPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;
    const bool is_q = (blk < 8);
    const int pos  = pkt->slots[t].pos;
    const int32_t* ptbl = pkt->slots[t].page_table;

    const float* qkv_t = qkv_buf + size_t(t) * 4608;
    const float* src   = is_q ? (qkv_t + blk * 512) : (qkv_t + 4096);
    const float* nw    = is_q ? q_norm_w : k_norm_w;
    const size_t phys_tok = size_t(ptbl[pos >> 7]) * kKvPageSize + (pos & 127);

    if (is_q) {
        gate_out[size_t(t) * 2048 + blk * 256 + d] = qkv_t[blk * 512 + 256 + d];
    } else {
        warp_quant_int8_h(qkv_t[4352 + d], v_qs_pool + phys_tok * 256 + wid * 32,
                          v_d_pool + phys_tok * 8 + wid, lane);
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
        float angle = float(pos) * powf(rope_base, -2.0f * float(pair_i) / 64.0f);
        float c = cosf(angle), s = sinf(angle);
        float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[size_t(t) * 2048 + blk * 256 + d] = out_v;
    } else {
        warp_quant_int8_h(out_v, k_qs_pool + phys_tok * 256 + wid * 32,
                          k_d_pool + phys_tok * 8 + wid, lane);
    }
}

// Ragged Paged int8 Split-K FlashDecoding across B independent slots (8 Q-heads share 1 CTA!)
// Matches single-stream/batch QSA exactly: dense for pos < 2048, sparse Top-512 blocks for pos >= 2048!
// Launch: grid = dim3(B, kQsaSplitK), block = 256
static __global__ void k_qsa_flash_paged_int8_splitk_ragged(
    const float*   __restrict__ q, // [B, 8, 256]
    const int8_t*  __restrict__ k_qs_pool,
    const half*    __restrict__ k_d_pool,
    const int8_t*  __restrict__ v_qs_pool,
    const half*    __restrict__ v_d_pool,
    const int32_t* __restrict__ sel_blocks, // [B, kIdxTopBlocks] or nullptr
    float* __restrict__ split_acc, // [B, kQsaSplitK, 8, 256]
    float* __restrict__ split_m,   // [B, kQsaSplitK, 8]
    float* __restrict__ split_l,   // [B, kQsaSplitK, 8]
    const RaggedBatchPacket* __restrict__ pkt
) {
    const int qt   = blockIdx.x;
    const int sk   = blockIdx.y;
    const int qh   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pos0      = pkt->slots[qt].pos;
    const int seq_len   = pos0 + 1;
    const int32_t* ptbl = pkt->slots[qt].page_table;
    const int n_blocks  = pos0 >> 2;
    const bool sparse   = (sel_blocks != nullptr) && (n_blocks > kIdxTopBlocks);

    const int tail_start = n_blocks * 4;
    const int sparse_end = kIdxTopBlocks * 4;
    const int n_items    = sparse ? (sparse_end + (seq_len - tail_start)) : seq_len;
    const int chunk      = (n_items + kQsaSplitK - 1) / kQsaSplitK;
    const int i0         = sk * chunk;
    const int i1         = min(n_items, i0 + chunk);

    const size_t ml_idx = (size_t(qt) * kQsaSplitK + sk) * 8 + qh;
    if (i0 >= i1) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + size_t(qt) * 2048 + qh * 256);
    float4 qa = q4[lane * 2 + 0], qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float m_max = -1e30f, l_sum = 0.0f;

    if (!sparse) {
        for (int p = i0; p < i1; ++p) {
            flash_attend_token_int8(p, ptbl, k_qs_pool, k_d_pool, v_qs_pool, v_d_pool, lane,
                                    q0, q1, q2, q3, q4v, q5, q6, q7,
                                    a0, a1, a2, a3, a4, a5, a6, a7, m_max, l_sum);
        }
    } else {
        const int32_t* sb = sel_blocks + size_t(qt) * kIdxTopBlocks;
        for (int it = i0; it < i1; ++it) {
            int p = (it < sparse_end) ? (sb[it >> 2] * 4 + (it & 3))
                                      : (tail_start + (it - sparse_end));
            flash_attend_token_int8(p, ptbl, k_qs_pool, k_d_pool, v_qs_pool, v_d_pool, lane,
                                    q0, q1, q2, q3, q4v, q5, q6, q7,
                                    a0, a1, a2, a3, a4, a5, a6, a7, m_max, l_sum);
        }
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
