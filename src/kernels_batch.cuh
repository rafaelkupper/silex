#pragma once

#include "comm_pcie.cuh"
#include "kernels_layers.cuh"
#include "kernels_q8.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

static constexpr int kMaxVerifyT  = 64;
static constexpr int kMaxPrefillT = 256;

// Contiguous host->device batched verify/prefill input packet (up to T=256 tokens)
struct alignas(16) BatchInputPacket {
    int32_t pos;     // starting sequence position of token 0
    int32_t T;       // number of tokens in this batch (1..256)
    int32_t pad[2];
    float   emb[kMaxPrefillT * 2048]; // [T, 2048]
    float   ple[kMaxPrefillT * 2048]; // [T, 2048]
};

// =============================================================================
// 1. Batched Input Init, HC RMSNorm+Quant, and Weight-Reuse Q8_0 x Q8_1 GEMM
// =============================================================================

// Broadcast emb[T, 2048] -> res_hc[T, 4, 2048] AND quantize ple[T, 2048] -> ple_q8[T]
// Launch: grid = dim3(16, T), block = 128 (4 warps/CTA, 64 blocks of 32 elems per token)
static __global__ void k_init_batch_input(
    const BatchInputPacket* __restrict__ pkt,
    float*  __restrict__ res_hc,   // [T, 4, 2048]
    int8_t* __restrict__ ple_qs,   // [T, 2048]
    float*  __restrict__ ple_d     // [T, 64]
) {
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid; // 0..63
    const int idx  = blk * 32 + lane;      // 0..2047

    float e = pkt->emb[t * 2048 + idx];
    float* dst = res_hc + size_t(t) * 8192;
    dst[0 * 2048 + idx] = e;
    dst[1 * 2048 + idx] = e;
    dst[2 * 2048 + idx] = e;
    dst[3 * 2048 + idx] = e;

    float p = pkt->ple[t * 2048 + idx];
    warp_quant_q8_1(p, ple_qs + size_t(t) * 2048 + blk * 32, ple_d + size_t(t) * 64 + blk, lane);
}

// Batched Grouped RMSNorm [T, 4, 2048] -> out_f32[T, 4, 2048] (+ optional Q8_1 quant!)
// Launch: grid = dim3(4, T), block = 256
static __global__ void k_hc_rms_norm_quant_batch(
    const float* __restrict__ x,      // [T, 4, 2048]
    const float* __restrict__ w_norm, // [4, 2048]
    float*  __restrict__ out_f32,     // [T, 4, 2048]
    int8_t* __restrict__ out_qs,      // [T, 8192] or nullptr
    float*  __restrict__ out_d,       // [T, 256] or nullptr
    float eps
) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const float* xc = x + size_t(t) * 8192 + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* oc = out_f32 + size_t(t) * 8192 + c * 2048;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float v = xc[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float s = inv_rms;

    if (out_qs != nullptr) {
        int8_t* qdst = out_qs + size_t(t) * 8192 + c * 2048;
        float*  ddst = out_d  + size_t(t) * 256  + c * 64;
        #pragma unroll
        for (int blk = wid; blk < 64; blk += 8) {
            int i = blk * 32 + lane;
            float y = xc[i] * s * wc[i];
            oc[i] = y;
            warp_quant_q8_1(y, qdst + blk * 32, ddst + blk, lane);
        }
    } else {
        for (int i = threadIdx.x; i < 2048; i += 256) {
            oc[i] = xc[i] * s * wc[i];
        }
    }
}

// Weight-Reuse Register-Tiled SM86 __dp4a GEMM: Y[T, N] = X_q8[T, K] @ W[N, K]^T!
// Reads each 16B weight int4 ONCE and dots against TB tokens (up to 8) in registers!
// Launch: grid = dim3((N + WARPS_PER_CTA - 1) / WARPS_PER_CTA, (T + 7) / 8), block = WARPS_PER_CTA * 32
template <int WARPS_PER_CTA, int K>
__global__ void k_gemm_q8_dp4a_t8(
    MatQ8_0 W,                         // [N, K]
    const int8_t* __restrict__ x_qs,   // [T, K]
    const float*  __restrict__ x_d,    // [T, K / 32]
    float* __restrict__ y,             // [T, N]
    int N,
    int T
) {
    constexpr int n_blocks = K >> 5;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_CTA + wid;
    if (row >= N) return;

    const int t0 = blockIdx.y * 8;
    const int nt = min(8, T - t0);

    const int b0 = lane >> 1;
    const int hb = lane & 1;
    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * K);
    const half* wd = W.d + size_t(row) * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = b0; b < n_blocks; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        float w_scale = __half2float(__ldg(wd + b));

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < nt) {
                const int t = t0 + ti;
                const int4* x4 = reinterpret_cast<const int4*>(x_qs + size_t(t) * K);
                int4 xv = __ldg(x4 + vec_idx);
                int isum = __dp4a(wv.x, xv.x, 0);
                isum = __dp4a(wv.y, xv.y, isum);
                isum = __dp4a(wv.z, xv.z, isum);
                isum = __dp4a(wv.w, xv.w, isum);
                float sc = w_scale * __ldg(x_d + size_t(t) * n_blocks + b);
                acc[ti] = fmaf(sc, static_cast<float>(isum), acc[ti]);
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < nt) {
            float s = warp_sum(acc[ti]);
            if (lane == 0) y[size_t(t0 + ti) * N + row] = s;
        }
    }
}

// Split-K=4 Weight-Reuse Q8_0 x Q8_1 GEMM for HC Down [N=256/260, K=8192]:
// Launches N CTAs (256..260 -> saturates all 82 SMs instead of 65 CTAs!), 4 warps/CTA split K=8192 into 4x2048!
// Launch: grid = dim3(N, (T + 7) / 8), block = 128
static __global__ void k_hc_down_batch_splitk4_t8(
    MatQ8_0 W,                         // [N, 8192]
    const int8_t* __restrict__ x_qs,   // [T, 8192]
    const float*  __restrict__ x_d,    // [T, 256]
    float* __restrict__ y,             // [T, N]
    int N,
    int T
) {
    const int row  = blockIdx.x;
    const int t0   = blockIdx.y * 8;
    const int nt   = min(8, T - t0);
    const int wid  = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;

    const int b_start = wid * 64 + (lane >> 1);
    const int hb      = lane & 1;
    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * 8192);
    const half* wd = W.d + size_t(row) * 256;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int b = b_start + step * 16;
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        float w_scale = __half2float(__ldg(wd + b));

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < nt) {
                const int t = t0 + ti;
                int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 8192) + vec_idx);
                int isum = __dp4a(wv.x, xv.x, 0);
                isum = __dp4a(wv.y, xv.y, isum);
                isum = __dp4a(wv.z, xv.z, isum);
                isum = __dp4a(wv.w, xv.w, isum);
                acc[ti] = fmaf(w_scale * __ldg(x_d + size_t(t) * 256 + b), static_cast<float>(isum), acc[ti]);
            }
        }
    }

    __shared__ float sm[8][4];
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < nt) {
            float s = warp_sum(acc[ti]);
            if (lane == 0) sm[ti][wid] = s;
        }
    }
    __syncthreads();

    if (threadIdx.x < nt) {
        int ti = threadIdx.x;
        y[size_t(t0 + ti) * N + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3];
    }
}

// Weight-Reuse Batched Fused HC Up + Mix + Q8_1 Quantize (reads W_up_t ONCE per 8 tokens -> 8x less DRAM!)
// Launch: grid = dim3(64, (T + 7) / 8), block = 256
static __global__ void k_hc_up_mix_quant_batch_dp4a(
    MatQ8_0 W_up_t,                    // [2048 * 4, 256]
    const float* __restrict__ hc_lo,   // [T, lo_stride] (lo_stride = 260 or 256)
    int lo_stride,
    const float* __restrict__ hc_xn,   // [T, 4, 2048]
    float*  __restrict__ cur_out,      // [T, 2048]
    int8_t* __restrict__ cur_qs,       // [T, 2048]
    float*  __restrict__ cur_d,        // [T, 64]
    int T
) {
    __shared__ __align__(16) int8_t s_lo_qs[8][256];
    __shared__ float s_lo_d[8][8];
    __shared__ float s_cur[8][32];

    const int t0   = blockIdx.y * 8;
    const int nt   = min(8, T - t0);
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // 1. Load & SiLU + Q8_1 quantize all nt <= 8 tokens' hc_lo[256] into 2 KB shared mem ONCE!
    for (int ti = 0; ti < nt; ++ti) {
        float v = hc_lo[size_t(t0 + ti) * lo_stride + tid] * 0.25f;
        float sv = v / (1.0f + expf(-v));
        warp_quant_q8_1(sv, s_lo_qs[ti] + wid * 32, &s_lo_d[ti][wid], lane);
    }
    __syncthreads();

    const int hw = tid >> 4; // 0..15
    const int hl = tid & 15; // 0..15 (16B chunk index in 256B row)
    const int b  = hl >> 1;  // 0..7  (Q8 block index)
    const int d_base = blockIdx.x * 32;

    // 2. Load W_up_t ONCE from DRAM and dot against all nt tokens from L1-speed shared mem!
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int d_off = hw + rep * 16;
        const int d = d_base + d_off;
        const size_t row0 = size_t(d) * 4;

        const int4* w4_base = reinterpret_cast<const int4*>(W_up_t.qs + row0 * 256);
        int4 wv0 = __ldcs(w4_base + 0 * 16 + hl);
        int4 wv1 = __ldcs(w4_base + 1 * 16 + hl);
        int4 wv2 = __ldcs(w4_base + 2 * 16 + hl);
        int4 wv3 = __ldcs(w4_base + 3 * 16 + hl);

        const half* wd_base = W_up_t.d + row0 * 8;
        float wd0 = __half2float(__ldg(wd_base + 0 * 8 + b));
        float wd1 = __half2float(__ldg(wd_base + 1 * 8 + b));
        float wd2 = __half2float(__ldg(wd_base + 2 * 8 + b));
        float wd3 = __half2float(__ldg(wd_base + 3 * 8 + b));

        for (int ti = 0; ti < nt; ++ti) {
            const int4 xv = reinterpret_cast<const int4*>(s_lo_qs[ti])[hl];
            const float xd = s_lo_d[ti][b];

            auto dot16 = [&](int4 wv, float sc) -> float {
                int s = __dp4a(wv.x, xv.x, 0);
                s = __dp4a(wv.y, xv.y, s);
                s = __dp4a(wv.z, xv.z, s);
                s = __dp4a(wv.w, xv.w, s);
                return half_warp_sum(sc * static_cast<float>(s));
            };

            float g0 = dot16(wv0, wd0 * xd);
            float g1 = dot16(wv1, wd1 * xd);
            float g2 = dot16(wv2, wd2 * xd);
            float g3 = dot16(wv3, wd3 * xd);

            if (hl == 0) {
                const float* xn_t = hc_xn + size_t(t0 + ti) * 8192;
                float mix_sum = 0.0f;
                mix_sum = fmaf(xn_t[0 * 2048 + d], 1.0f / (1.0f + expf(-g0)), mix_sum);
                mix_sum = fmaf(xn_t[1 * 2048 + d], 1.0f / (1.0f + expf(-g1)), mix_sum);
                mix_sum = fmaf(xn_t[2 * 2048 + d], 1.0f / (1.0f + expf(-g2)), mix_sum);
                mix_sum = fmaf(xn_t[3 * 2048 + d], 1.0f / (1.0f + expf(-g3)), mix_sum);
                s_cur[ti][d_off] = mix_sum * 0.25f;
            }
        }
    }
    __syncthreads();

    // 3. All nt warps write & quantize their 32-elem block in parallel!
    if (wid < nt) {
        const int t = t0 + wid;
        float v = s_cur[wid][lane];
        cur_out[size_t(t) * 2048 + d_base + lane] = v;
        warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, lane);
    }
}

// =============================================================================
// 2. Batched Layer-1 PLE (Non-Mutating Verify + Exact Commit!)
// =============================================================================

// Launch: grid = dim3(4, T), block = 256
static __global__ void k_ple_gate_value_batch(
    const float* __restrict__ key_norm,   // [T, 4, 2048]
    const float* __restrict__ query_norm, // [T, 4, 2048]
    const float* __restrict__ ple_val,    // [T, 2048]
    float* __restrict__ gated             // [T, 4, 2048]
) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const float* kc  = key_norm   + size_t(t) * 8192 + c * 2048;
    const float* qc  = query_norm + size_t(t) * 8192 + c * 2048;
    const float* val = ple_val    + size_t(t) * 2048;
    float* gc        = gated      + size_t(t) * 8192 + c * 2048;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) dot = fmaf(kc[i], qc[i], dot);
    dot = warp_sum(dot);
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    __shared__ float g_val;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += sm[i];
        s *= rsqrtf(2048.0f);
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        g_val = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
    __syncthreads();
    float g = g_val;
    for (int i = threadIdx.x; i < 2048; i += 256) gc[i] = val[i] * g;
}

// Non-mutating causal dilated conv1d across t = 0..T-1!
// Reads pos0 from device-resident BatchInputPacket -> 100% CUDA Graph capturable!
// Launch: grid = dim3(32, T), block = 256
static __global__ void k_ple_dilated_conv_add_batch(
    float* __restrict__ res_hc,              // [T, 8192]
    const float* __restrict__ gated,         // [T, 8192]
    const float* __restrict__ normed,        // [T, 8192] (preserved for commit!)
    const float* __restrict__ ple_hist,      // [9, 8192] (read-only during verify!)
    const half*  __restrict__ ple_conv1d_f16,// [8192, 4]
    const BatchInputPacket* __restrict__ pkt
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t  = blockIdx.y;
    if (ch >= 8192) return;

    const int pos0 = pkt->pos;
    const int pos = pos0 + t;
    const half* wk = ple_conv1d_f16 + ch * 4;

    auto read_tap = [&](int offset) -> float {
        int p = pos - offset;
        if (p < 0) return 0.0f;
        if (p >= pos0) return normed[size_t(p - pos0) * 8192 + ch];
        return ple_hist[(p % 9) * 8192 + ch];
    };

    float v0 = read_tap(9);
    float v1 = read_tap(6);
    float v2 = read_tap(3);
    float x0 = normed[size_t(t) * 8192 + ch];

    float conv = __half2float(wk[0]) * v0
               + __half2float(wk[1]) * v1
               + __half2float(wk[2]) * v2
               + __half2float(wk[3]) * x0;
    float conv_silu = conv / (1.0f + expf(-conv));
    res_hc[size_t(t) * 8192 + ch] += gated[size_t(t) * 8192 + ch] + conv_silu;
}

// Commit n_acc accepted tokens from ple_normed[0..n_acc-1] into ple_hist[9, 8192]!
// If pkt != nullptr, reads pos0 from pkt->pos (100% CUDA Graph safe!).
// Launch: grid = 32, block = 256
static __global__ void k_ple_commit_hist(
    const float* __restrict__ normed, // [T, 8192]
    float* __restrict__ ple_hist,     // [9, 8192]
    const BatchInputPacket* __restrict__ pkt,
    int pos0_imm,
    int n_acc
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    const int pos0 = (pkt != nullptr) ? pkt->pos : pos0_imm;
    const int start_t = max(0, n_acc - 9);
    for (int t = start_t; t < n_acc; ++t) {
        ple_hist[((pos0 + t) % 9) * 8192 + ch] = normed[size_t(t) * 8192 + ch];
    }
}

// =============================================================================
// 3. Batched TP=2 GDN (Register-Resident Non-Mutating Verify + Fast Exact Commit!)
// =============================================================================

// Non-mutating causal Conv1D + SiLU + L2 Norm on Q/K across t = 0..T-1!
// Reads historical taps from conv_hist[3, 4096] and in-batch taps from gdn_in_out[t_prev, 6176]!
// Launch: grid = dim3(32, T), block = 128
static __global__ void k_gdn_conv1d_silu_l2_batch_tp2(
    const float* __restrict__ gdn_in_out, // [T, 6176] (QKV is [0..4095])
    const float* __restrict__ conv_hist,  // [3, 4096] (read-only during verify!)
    const float* __restrict__ conv_w,     // [4096, 4]
    float* __restrict__ qkv_out,          // [T, 4096]
    float eps
) {
    const int head = blockIdx.x; // 0..31
    const int t    = blockIdx.y; // 0..T-1
    const int i    = threadIdx.x; // 0..127
    const int ch   = head * 128 + i;

    auto read_in = [&](int dt) -> float {
        int tt = t - dt;
        if (tt >= 0) return gdn_in_out[size_t(tt) * 6176 + ch];
        return conv_hist[(3 + tt) * 4096 + ch]; // tt=-1 -> hist[2], -2 -> hist[1], -3 -> hist[0]
    };

    float h0 = read_in(3);
    float h1 = read_in(2);
    float h2 = read_in(1);
    float x  = gdn_in_out[size_t(t) * 6176 + ch];

    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    float y = c / (1.0f + expf(-c));

    if (head < 16) {
        float ss = warp_sum(y * y);
        __shared__ float sm[4];
        int wid = i >> 5;
        int lane = i & 31;
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        __shared__ float inv_n;
        if (i == 0) inv_n = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + eps);
        __syncthreads();
        y *= inv_n;
    }

    qkv_out[size_t(t) * 4096 + ch] = y;
}

// Register-Resident Batched GDN Recurrence for T = 1..64!
// Loads ssm_state[h_v, col, 0..127] into s_reg[4] ONCE, steps t = 0..T-1 in registers (T x less DRAM BW!).
// If write_state == true, writes final state back in-place (used for non-speculative prefill OR commit!).
// If write_state == false, leaves ssm_state untouched for exact rollback on speculative verify!
// Also saves compact (qkv_out, alpha, beta) in gdn_saved_qkv/ab during verify so commit replays n_acc steps!
// Launch: grid = dim3(16, 16), block = dim3(32, 8)
static __global__ void k_gdn_recurrent_batch_tp2(
    const float* __restrict__ qkv_normed, // [T, 4096]
    const float* __restrict__ gdn_in_out, // [T, 6176] (alpha at +6144, beta at +6160)
    const float* __restrict__ ssm_a,      // [16]
    const float* __restrict__ ssm_dt,     // [16]
    float* __restrict__ state,            // [16, 128, 128]
    float* __restrict__ out,              // [T, 2048] (can be nullptr during commit!)
    int T,
    bool write_state
) {
    const int h_v  = blockIdx.x;
    const int h_k  = h_v & 7;
    const int col  = blockIdx.y * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;

    const float a_coeff = ssm_a[h_v];
    const float dt_bias = ssm_dt[h_v];
    constexpr float q_scale = 0.08838834764831845f;

    float* s_row = state + (size_t(h_v) * 128 + col) * 128;
    float s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s_reg[r] = s_row[r * 32 + lane];

    for (int t = 0; t < T; ++t) {
        const float* q = qkv_normed + size_t(t) * 4096 + h_k * 128;
        const float* k = qkv_normed + size_t(t) * 4096 + 1024 + h_k * 128;
        const float* v = qkv_normed + size_t(t) * 4096 + 2048 + h_v * 128;

        float a_in = gdn_in_out[size_t(t) * 6176 + 6144 + h_v] + dt_bias;
        float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        float g_val = expf(a_coeff * sp);
        float b_val = 1.0f / (1.0f + expf(-gdn_in_out[size_t(t) * 6176 + 6160 + h_v]));

        float k_reg[4], q_reg[4];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = r * 32 + lane;
            k_reg[r] = k[i];
            q_reg[r] = q[i];
            kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
        }
        float kv_col = warp_sum(kv_part);
        kv_col = __shfl_sync(0xFFFFFFFFu, kv_col, 0);

        float delta_col = (v[col] - g_val * kv_col) * b_val;

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg[r] = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
            if (out != nullptr) o_part = fmaf(s_reg[r], q_reg[r], o_part);
        }
        if (out != nullptr) {
            float o_col = warp_sum(o_part);
            if (lane == 0) out[size_t(t) * 2048 + h_v * 128 + col] = o_col * q_scale;
        }
    }

    if (write_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_row[r * 32 + lane] = s_reg[r];
    }
}

// Commit n_acc accepted tokens into gdn_conv_hist[3, 4096] from saved raw gdn_in_out[T, 6176]
// Launch: grid = 16, block = 256 (4096 channels)
static __global__ void k_gdn_commit_conv_hist_tp2(
    const float* __restrict__ gdn_in_out, // [T, 6176] (QKV is [0..4095])
    float* __restrict__ conv_hist,        // [3, 4096]
    int n_acc
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 4096) return;

    float h0 = conv_hist[0 * 4096 + ch];
    float h1 = conv_hist[1 * 4096 + ch];
    float h2 = conv_hist[2 * 4096 + ch];

    auto get_tok = [&](int idx) -> float {
        // idx is relative to start of batch: idx < 0 -> old hist, idx >= 0 -> gdn_in_out[idx]
        if (idx >= 0) return gdn_in_out[size_t(idx) * 6176 + ch];
        if (idx == -1) return h2;
        if (idx == -2) return h1;
        return h0;
    };

    float n0 = get_tok(n_acc - 3);
    float n1 = get_tok(n_acc - 2);
    float n2 = get_tok(n_acc - 1);
    conv_hist[0 * 4096 + ch] = n0;
    conv_hist[1 * 4096 + ch] = n1;
    conv_hist[2 * 4096 + ch] = n2;
}

// Batched GDN Gated RMSNorm + Q8_1 Quantize: [T, 16, 128] -> attn_out_q8[T, 2048]
// Launch: grid = dim3(16, T), block = 128
static __global__ void k_gdn_norm_gated_sigmoid_quant_batch_tp2(
    const float* __restrict__ in_out,     // [T, 2048]
    const float* __restrict__ ssm_norm,   // [128]
    const float* __restrict__ gdn_in_out, // [T, 6176] (Z is at +4096)
    int8_t* __restrict__ out_qs,          // [T, 2048]
    float*  __restrict__ out_d,           // [T, 64]
    float eps
) {
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int wid  = i >> 5;
    const int lane = i & 31;

    const float* oh = in_out     + size_t(t) * 2048 + h * 128;
    const float* zh = gdn_in_out + size_t(t) * 6176 + 4096 + h * 128;

    float v = oh[i];
    float ss = warp_sum(v * v);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (i == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    float val = v * inv_rms * ssm_norm[i] * (1.0f / (1.0f + expf(-zh[i])));

    int blk = h * 4 + wid;
    warp_quant_q8_1(val, out_qs + size_t(t) * 2048 + blk * 32, out_d + size_t(t) * 64 + blk, lane);
}

// =============================================================================
// 4. Batched TP=2 QSA (Causal Attention for T=1..64 -> Exact Rollback-Free!)
// =============================================================================

// Launch: grid = dim3(9, T), block = 256 (reads pos0 from pkt -> CUDA Graph safe!)
static __global__ void k_qsa_prep_qk_rope_kv_batch_tp2(
    const float* __restrict__ qkv_buf,  // [T, 4608]
    const float* __restrict__ q_norm_w, // [256]
    const float* __restrict__ k_norm_w, // [256]
    float* __restrict__ q_out,          // [T, 8, 256]
    float* __restrict__ gate_out,       // [T, 8, 256]
    half*  __restrict__ k_cache,        // [max_seq, 256]
    half*  __restrict__ v_cache,        // [max_seq, 256]
    const BatchInputPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk  = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const bool is_q = (blk < 8);
    const int pos  = pkt->pos + t;

    const float* qkv_t = qkv_buf + size_t(t) * 4608;
    const float* src   = is_q ? (qkv_t + blk * 512) : (qkv_t + 4096);
    const float* nw    = is_q ? q_norm_w : k_norm_w;

    if (is_q) {
        gate_out[size_t(t) * 2048 + blk * 256 + d] = qkv_t[blk * 512 + 256 + d];
    } else {
        v_cache[size_t(pos) * 256 + d] = __float2half(qkv_t[4352 + d]);
    }

    float x = src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[8];
    int wid = d >> 5;
    int lane = d & 31;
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
        float inv_freq = powf(rope_base, -2.0f * float(pair_i) / 64.0f);
        float angle = float(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = s_norm[pair_i];
        float x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[size_t(t) * 2048 + blk * 256 + d] = out_v;
    } else {
        k_cache[size_t(pos) * 256 + d] = __float2half(out_v);
    }
}

// Split-K Batched Causal FlashDecoding (matches T=1 kQsaSplitK=4 AND saturates all 82 SMs!)
// Stage 1: Launch grid = dim3(8, T, kQsaSplitK), block = 32 (256 CTAs for T=8!)
static __global__ void k_qsa_flash_causal_splitk_batch_tp2(
    const float* __restrict__ q,       // [T, 8, 256]
    const half*  __restrict__ k_cache, // [max_seq, 256]
    const half*  __restrict__ v_cache, // [max_seq, 256]
    float* __restrict__ split_acc,     // [T, kQsaSplitK, 8, 256]
    float* __restrict__ split_m,       // [T, kQsaSplitK, 8]
    float* __restrict__ split_l,       // [T, kQsaSplitK, 8]
    const BatchInputPacket* __restrict__ pkt
) {
    const int qh   = blockIdx.x; // 0..7
    const int qt   = blockIdx.y; // 0..T-1
    const int sk   = blockIdx.z; // 0..kQsaSplitK-1
    const int lane = threadIdx.x;

    const int seq_len = pkt->pos + qt + 1;
    const int chunk = (seq_len + kQsaSplitK - 1) / kQsaSplitK;
    const int t0 = sk * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    const size_t ml_idx = (size_t(qt) * kQsaSplitK + sk) * 8 + qh;
    if (t0 >= t1) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + size_t(qt) * 2048 + qh * 256);
    float4 qa = q4[lane * 2 + 0];
    float4 qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + size_t(t) * 256) + lane);
        const half2* kh = reinterpret_cast<const half2*>(&kv);
        float2 k01 = __half22float2(kh[0]);
        float2 k23 = __half22float2(kh[1]);
        float2 k45 = __half22float2(kh[2]);
        float2 k67 = __half22float2(kh[3]);

        float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y
                  + q4v * k45.x + q5 * k45.y + q6 * k67.x + q7 * k67.y;
        float score = warp_sum(dot);
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float beta  = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + size_t(t) * 256) + lane);
        const half2* vh = reinterpret_cast<const half2*>(&vv);
        float2 v01 = __half22float2(vh[0]);
        float2 v23 = __half22float2(vh[1]);
        float2 v45 = __half22float2(vh[2]);
        float2 v67 = __half22float2(vh[3]);

        a0 = fmaf(beta, v01.x, a0 * alpha);
        a1 = fmaf(beta, v01.y, a1 * alpha);
        a2 = fmaf(beta, v23.x, a2 * alpha);
        a3 = fmaf(beta, v23.y, a3 * alpha);
        a4 = fmaf(beta, v45.x, a4 * alpha);
        a5 = fmaf(beta, v45.y, a5 * alpha);
        a6 = fmaf(beta, v67.x, a6 * alpha);
        a7 = fmaf(beta, v67.y, a7 * alpha);
    }

    float4* dst4 = reinterpret_cast<float4*>(split_acc + ml_idx * 256);
    dst4[lane * 2 + 0] = make_float4(a0, a1, a2, a3);
    dst4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        split_m[ml_idx] = m_max;
        split_l[ml_idx] = l_sum;
    }
}

// Stage 2: Merge kQsaSplitK splits + sigmoid gate + Q8_1 quantize!
// Launch: grid = dim3(8, T), block = 256
static __global__ void k_qsa_flash_reduce_gated_quant_batch_tp2(
    const float* __restrict__ split_acc, // [T, kQsaSplitK, 8, 256]
    const float* __restrict__ split_m,   // [T, kQsaSplitK, 8]
    const float* __restrict__ split_l,   // [T, kQsaSplitK, 8]
    const float* __restrict__ gate,      // [T, 8, 256]
    int8_t* __restrict__ out_qs,         // [T, 2048]
    float*  __restrict__ out_d           // [T, 64]
) {
    const int qh   = blockIdx.x;
    const int qt   = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;

    float gm = -1e30f;
    #pragma unroll
    for (int sk = 0; sk < kQsaSplitK; ++sk) {
        gm = fmaxf(gm, split_m[(size_t(qt) * kQsaSplitK + sk) * 8 + qh]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < kQsaSplitK; ++sk) {
        size_t idx = (size_t(qt) * kQsaSplitK + sk) * 8 + qh;
        float ls = split_l[idx];
        if (ls > 0.0f) {
            float sc = expf(split_m[idx] - gm);
            gl  = fmaf(sc, ls, gl);
            acc = fmaf(sc, split_acc[idx * 256 + d], acc);
        }
    }
    float g = gate[size_t(qt) * 2048 + qh * 256 + d];
    float val = (acc / gl) / (1.0f + expf(-g));

    int blk = qh * 8 + wid;
    warp_quant_q8_1(val, out_qs + size_t(qt) * 2048 + blk * 32, out_d + size_t(qt) * 64 + blk, lane);
}

// =============================================================================
// 5. Batched Grouped EP=2 MoE (Loads Each Unique Expert ONCE Across Batch!)
// =============================================================================

// Batched F32 Router GEMM: logits[T, 256] = cur[T, 2048] @ W[256, 2048]^T
// Launch: grid = dim3(256, (T + 7) / 8), block = 128 (Split-K=4, weight-reuse over up to 8 tokens!)
static __global__ void k_gemm_f32_router_batch(
    const float* __restrict__ W, // [256, 2048]
    const float* __restrict__ x, // [T, 2048]
    float* __restrict__ y,       // [T, 256]
    int T
) {
    const int row  = blockIdx.x;
    const int t0   = blockIdx.y * 8;
    const int nt   = min(8, T - t0);
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float4* wr = reinterpret_cast<const float4*>(W + size_t(row) * 2048);
    const int base = wid * 128 + lane;
    float4 w0 = __ldcs(wr + base + 0);
    float4 w1 = __ldcs(wr + base + 32);
    float4 w2 = __ldcs(wr + base + 64);
    float4 w3 = __ldcs(wr + base + 96);

    __shared__ float sm[8][4];
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < nt) {
            const float4* xr = reinterpret_cast<const float4*>(x + size_t(t0 + ti) * 2048);
            float4 x0 = __ldg(xr + base + 0);
            float4 x1 = __ldg(xr + base + 32);
            float4 x2 = __ldg(xr + base + 64);
            float4 x3 = __ldg(xr + base + 96);
            float acc = 0.0f;
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc); acc = fmaf(w0.z, x0.z, acc); acc = fmaf(w0.w, x0.w, acc);
            acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc); acc = fmaf(w1.z, x1.z, acc); acc = fmaf(w1.w, x1.w, acc);
            acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc); acc = fmaf(w2.z, x2.z, acc); acc = fmaf(w2.w, x2.w, acc);
            acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc); acc = fmaf(w3.z, x3.z, acc); acc = fmaf(w3.w, x3.w, acc);
            acc = warp_sum(acc);
            if (lane == 0) sm[ti][wid] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x < nt) {
        int ti = threadIdx.x;
        y[size_t(t0 + ti) * 256 + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3];
    }
}

// Per-token 1-warp topk8 for T tokens: writes local_e[T, 8], local_w[T, 8], n_local[T]
// Launch: grid = T, block = 32
static __global__ void k_moe_router_topk8_batch(
    const float* __restrict__ logits, // [T, 256]
    int32_t* __restrict__ local_e,    // [T, 8]
    float*   __restrict__ local_w,    // [T, 8]
    int32_t* __restrict__ n_local,    // [T]
    int exp_base,
    int exp_count
) {
    const int t    = blockIdx.x;
    const int lane = threadIdx.x;
    const float* lg = logits + size_t(t) * 256;

    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = lg[j * 32 + lane];
        lmax = fmaxf(lmax, v[j]);
    }
    float gmax = warp_max_broadcast(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = expf(v[j] - gmax);
        lsum += v[j];
    }
    float gsum = warp_sum(lsum);
    gsum = __shfl_sync(0xFFFFFFFFu, gsum, 0);
    float inv_sum = 1.0f / gsum;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sum;

    int32_t ids[8];
    float   ws[8];
    float w_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = v[0];
        int32_t bi = lane;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            int32_t idx = j * 32 + lane;
            if (v[j] > bv || (v[j] == bv && idx < bi)) { bv = v[j]; bi = idx; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
        ids[k] = bi;
        ws[k]  = bv;
        w_sum += bv;
        if ((bi & 31) == lane) {
            int j_win = bi >> 5;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j == j_win) v[j] = -2.0f;
        }
    }

    if (lane == 0) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        int n = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int le = ids[k] - exp_base;
            if (le >= 0 && le < exp_count) {
                local_e[t * 8 + n] = le;
                local_w[t * 8 + n] = ws[k] * inv_w;
                n++;
            }
        }
        n_local[t] = n;
    }
}

// Compact expert grouping for batched EP=2 MoE (parallel 256-thread Hillis-Steele scan -> zero serial loop!)
// Launch: grid = 1, block = 256
static __global__ void k_moe_group_experts_batch(
    const int32_t* __restrict__ local_e,  // [T, 8]
    const int32_t* __restrict__ n_local,  // [T]
    int T,
    int exp_count,
    int32_t* __restrict__ uniq_e,         // [exp_count]
    int32_t* __restrict__ uniq_off,       // [exp_count + 1]
    int32_t* __restrict__ n_uniq_out,     // [1]
    int32_t* __restrict__ pair_tok,       // [kMaxVerifyT * 8]
    int32_t* __restrict__ slot_to_pair    // [kMaxVerifyT * 8]
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_uid[256];
    __shared__ int32_t s_cur[256];
    const int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    const int total_slots = T * 8;
    for (int idx = tid; idx < total_slots; idx += 256) {
        int t = idx >> 3;
        int a = idx & 7;
        if (a < n_local[t]) atomicAdd(&s_cnt[local_e[idx]], 1);
    }
    __syncthreads();

    int c = (tid < exp_count) ? s_cnt[tid] : 0;
    int nz = (c > 0) ? 1 : 0;
    s_off[tid] = c;
    s_uid[tid] = nz;
    __syncthreads();

    // Parallel inclusive scan across all 256 lanes in 8 steps!
    #pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        int vo = (tid >= stride) ? s_off[tid - stride] : 0;
        int vu = (tid >= stride) ? s_uid[tid - stride] : 0;
        __syncthreads();
        s_off[tid] += vo;
        s_uid[tid] += vu;
        __syncthreads();
    }

    int excl_off = s_off[tid] - c;
    int excl_u   = s_uid[tid] - nz;
    if (tid < exp_count && c > 0) {
        uniq_e[excl_u]   = tid;
        uniq_off[excl_u] = excl_off;
        s_cur[tid]       = excl_off;
    }
    if (tid == 255) {
        int total_u = s_uid[255];
        uniq_off[total_u] = s_off[255];
        *n_uniq_out = total_u;
    }
    __syncthreads();

    for (int idx = tid; idx < total_slots; idx += 256) {
        int t = idx >> 3;
        int a = idx & 7;
        if (a < n_local[t]) {
            int le = local_e[idx];
            int dst = atomicAdd(&s_cur[le], 1);
            pair_tok[dst] = t;
            slot_to_pair[idx] = dst;
        }
    }
}

// Grouped EP=2 MoE Gate+Up+SiLU: specialized cnt==1 / cnt==2 / TB=4 paths -> ZERO register spill, peak DRAM BW!
// Launch: grid = dim3(512 / 16, max_u), block = 128
static __global__ void k_moe_batch_gate_up_dp4a(
    MatQ8_0 W_gate_up_local,              // [exp_count * 1024, 2048]
    const int8_t*  __restrict__ x_qs,     // [T, 2048]
    const float*   __restrict__ x_d,      // [T, 64]
    const int32_t* __restrict__ uniq_e,   // [exp_count]
    const int32_t* __restrict__ uniq_off, // [exp_count + 1]
    const int32_t* __restrict__ n_uniq,   // [1]
    const int32_t* __restrict__ pair_tok, // [512]
    float* __restrict__ pair_hid_f32      // [512, 512]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;

    const int le    = uniq_e[u];
    const int p0    = uniq_off[u];
    const int p_end = uniq_off[u + 1];
    const int cnt   = p_end - p0;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0   = lane >> 1;
    const int hb   = lane & 1;
    const int row_base = blockIdx.x * 16 + wid * 4;
    const size_t exp_row_base = size_t(le) * 1024;

    if (cnt == 1) {
        // Ultra-low-register fast path (~70% of unique experts at T=8!)
        const int t = pair_tok[p0];
        const int4* x4 = reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048);
        const float* xd_ptr = x_d + size_t(t) * 64;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const size_t gr = exp_row_base + size_t(row) * 2;
            const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048);
            const half* wgd = W_gate_up_local.d + gr * 64;
            const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + (gr + 1) * 2048);
            const half* wud = W_gate_up_local.d + (gr + 1) * 64;
            float ag = 0.0f, au = 0.0f;
            #pragma unroll
            for (int b = b0; b < 64; b += 16) {
                const int vec_idx = (b << 1) | hb;
                int4 wgv = __ldcs(wg4 + vec_idx);
                int4 wuv = __ldcs(wu4 + vec_idx);
                int4 xv  = __ldg(x4 + vec_idx);
                float xd = __ldg(xd_ptr + b);
                int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
                sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
                int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
                su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
                ag = fmaf(__half2float(__ldg(wgd + b)) * xd, static_cast<float>(sg), ag);
                au = fmaf(__half2float(__ldg(wud + b)) * xd, static_cast<float>(su), au);
            }
            float g = warp_sum(ag);
            float uv = warp_sum(au);
            if (lane == 0) pair_hid_f32[size_t(p0) * 512 + row] = (g / (1.0f + expf(-g))) * uv;
        }
        return;
    }

    if (cnt == 2) {
        const int t0 = pair_tok[p0];
        const int t1 = pair_tok[p0 + 1];
        const int4* x4_0 = reinterpret_cast<const int4*>(x_qs + size_t(t0) * 2048);
        const int4* x4_1 = reinterpret_cast<const int4*>(x_qs + size_t(t1) * 2048);
        const float* xd0 = x_d + size_t(t0) * 64;
        const float* xd1 = x_d + size_t(t1) * 64;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const size_t gr = exp_row_base + size_t(row) * 2;
            const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048);
            const half* wgd = W_gate_up_local.d + gr * 64;
            const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + (gr + 1) * 2048);
            const half* wud = W_gate_up_local.d + (gr + 1) * 64;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll
            for (int b = b0; b < 64; b += 16) {
                const int vec_idx = (b << 1) | hb;
                int4 wgv = __ldcs(wg4 + vec_idx);
                int4 wuv = __ldcs(wu4 + vec_idx);
                float dg = __half2float(__ldg(wgd + b));
                float du = __half2float(__ldg(wud + b));

                int4 xv0 = __ldg(x4_0 + vec_idx); float d0 = __ldg(xd0 + b);
                int sg0 = __dp4a(wgv.x, xv0.x, 0); sg0 = __dp4a(wgv.y, xv0.y, sg0);
                sg0 = __dp4a(wgv.z, xv0.z, sg0);   sg0 = __dp4a(wgv.w, xv0.w, sg0);
                int su0 = __dp4a(wuv.x, xv0.x, 0); su0 = __dp4a(wuv.y, xv0.y, su0);
                su0 = __dp4a(wuv.z, xv0.z, su0);   su0 = __dp4a(wuv.w, xv0.w, su0);
                ag0 = fmaf(dg * d0, static_cast<float>(sg0), ag0);
                au0 = fmaf(du * d0, static_cast<float>(su0), au0);

                int4 xv1 = __ldg(x4_1 + vec_idx); float d1 = __ldg(xd1 + b);
                int sg1 = __dp4a(wgv.x, xv1.x, 0); sg1 = __dp4a(wgv.y, xv1.y, sg1);
                sg1 = __dp4a(wgv.z, xv1.z, sg1);   sg1 = __dp4a(wgv.w, xv1.w, sg1);
                int su1 = __dp4a(wuv.x, xv1.x, 0); su1 = __dp4a(wuv.y, xv1.y, su1);
                su1 = __dp4a(wuv.z, xv1.z, su1);   su1 = __dp4a(wuv.w, xv1.w, su1);
                ag1 = fmaf(dg * d1, static_cast<float>(sg1), ag1);
                au1 = fmaf(du * d1, static_cast<float>(su1), au1);
            }
            float g0 = warp_sum(ag0), u0 = warp_sum(au0);
            float g1 = warp_sum(ag1), u1 = warp_sum(au1);
            if (lane == 0) {
                pair_hid_f32[size_t(p0)     * 512 + row] = (g0 / (1.0f + expf(-g0))) * u0;
                pair_hid_f32[size_t(p0 + 1) * 512 + row] = (g1 / (1.0f + expf(-g1))) * u1;
            }
        }
        return;
    }

    // General path (cnt >= 3): tile in chunks of 4 tokens -> zero register spilling!
    for (int chunk = 0; chunk < cnt; chunk += 4) {
        const int nt = min(4, cnt - chunk);
        int toks[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) toks[i] = (i < nt) ? pair_tok[p0 + chunk + i] : 0;

        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const size_t gr = exp_row_base + size_t(row) * 2;
            const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048);
            const half* wgd = W_gate_up_local.d + gr * 64;
            const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + (gr + 1) * 2048);
            const half* wud = W_gate_up_local.d + (gr + 1) * 64;

            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int b = b0; b < 64; b += 16) {
                const int vec_idx = (b << 1) | hb;
                int4 wgv = __ldcs(wg4 + vec_idx);
                int4 wuv = __ldcs(wu4 + vec_idx);
                float d_g = __half2float(__ldg(wgd + b));
                float d_u = __half2float(__ldg(wud + b));

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < nt) {
                        int t = toks[i];
                        int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048) + vec_idx);
                        float xd = __ldg(x_d + size_t(t) * 64 + b);
                        int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
                        sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
                        int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
                        su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
                        ag[i] = fmaf(d_g * xd, static_cast<float>(sg), ag[i]);
                        au[i] = fmaf(d_u * xd, static_cast<float>(su), au[i]);
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < nt) {
                    float g = warp_sum(ag[i]);
                    float u_v = warp_sum(au[i]);
                    if (lane == 0) {
                        pair_hid_f32[size_t(p0 + chunk + i) * 512 + row] = (g / (1.0f + expf(-g))) * u_v;
                    }
                }
            }
        }
    }
}

// Quantize all active pair hidden vectors [total_pairs, 512] FP32 -> Q8_1
// Launch: grid = kMaxVerifyT * 8 (or T * 8), block = 128
static __global__ void k_quant_moe_pairs_to_q8(
    const float*   __restrict__ pair_hid_f32, // [512, 512]
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    int8_t* __restrict__ pair_hid_qs,         // [512, 512]
    float*  __restrict__ pair_hid_d           // [512, 16]
) {
    const int p = blockIdx.x;
    if (p >= uniq_off[*n_uniq]) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* src = pair_hid_f32 + size_t(p) * 512;
    #pragma unroll
    for (int blk = wid; blk < 16; blk += 4) {
        warp_quant_q8_1(src[blk * 32 + lane], pair_hid_qs + size_t(p) * 512 + blk * 32, pair_hid_d + size_t(p) * 16 + blk, lane);
    }
}

// Grouped EP=2 MoE Down Projection: 4 rows/warp (16 rows/CTA -> 4x fewer CTAs!) + zero dead branches!
// Launch: grid = dim3(2048 / 16, max_u), block = 128
static __global__ void k_moe_batch_down_dp4a(
    MatQ8_0 W_down_local,                   // [exp_count * 2048, 512]
    const int8_t*  __restrict__ pair_hid_qs,// [512, 512]
    const float*   __restrict__ pair_hid_d, // [512, 16]
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    float* __restrict__ pair_out            // [512, 2048]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;

    const int le    = uniq_e[u];
    const int p0    = uniq_off[u];
    const int p_end = uniq_off[u + 1];

    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 16 + wid * 4;
    const int b        = lane >> 1; // 0..15
    const int hb       = lane & 1;
    const int vec_idx  = (b << 1) | hb;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        const size_t full_row = size_t(le) * 2048 + row;
        int4 wv = __ldcs(reinterpret_cast<const int4*>(W_down_local.qs + full_row * 512) + vec_idx);
        float w_scale = __half2float(__ldg(W_down_local.d + full_row * 16 + b));

        for (int p = p0; p < p_end; ++p) {
            int4 xv = __ldg(reinterpret_cast<const int4*>(pair_hid_qs + size_t(p) * 512) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0);
            isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);
            isum = __dp4a(wv.w, xv.w, isum);
            float part = (w_scale * __ldg(pair_hid_d + size_t(p) * 16 + b)) * static_cast<float>(isum);
            float v = warp_sum(part);
            if (lane == 0) pair_out[size_t(p) * 2048 + row] = v;
        }
    }
}

// Deterministic router-rank-order reduction of pair_out[p, 2048] -> moe_partial_f[T, 2048]!
// Zero atomicAdd -> 100% bitwise deterministic across runs AND matches T=1 addition order!
// Launch: grid = dim3(2048 / 256, T), block = 256
static __global__ void k_moe_reduce_det_batch(
    const float*   __restrict__ pair_out,     // [512, 2048]
    const int32_t* __restrict__ slot_to_pair, // [T, 8]
    const float*   __restrict__ local_w,      // [T, 8]
    const int32_t* __restrict__ n_local,      // [T]
    float* __restrict__ moe_partial_f         // [T, 2048]
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int n = n_local[t];
    float acc = 0.0f;
    for (int a = 0; a < n; ++a) {
        int p = slot_to_pair[t * 8 + a];
        acc = fmaf(local_w[t * 8 + a], pair_out[size_t(p) * 2048 + d], acc);
    }
    moe_partial_f[size_t(t) * 2048 + d] = acc;
}

// Exact DFlash2 target tap capture: mean of the 4 HC residual streams AFTER completed layer il!
// Launch: grid = dim3(2048 / 256, T), block = 256
static __global__ void k_copy_tap_hc_mean_batch(
    const float* __restrict__ res_hc, // [T, 4, 2048]
    float* __restrict__ taps_out,     // [T, 5 * 2048]
    int tap_idx                       // 0..4
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const float* hc = res_hc + size_t(t) * 8192;
    float mean = 0.25f * (hc[0 * 2048 + d] + hc[1 * 2048 + d] + hc[2 * 2048 + d] + hc[3 * 2048 + d]);
    taps_out[size_t(t) * 10240 + size_t(tap_idx) * 2048 + d] = mean;
}

// Exact Qwen4/RadixArk DFlash2 tap: copies attn_mix.cur[T, 2048] at layers {20, 24, 28, 32, 36}!
static __global__ void k_copy_tap_cur_batch(
    const float* __restrict__ cur, // [T, 2048]
    float* __restrict__ taps_out,  // [T, 5 * 2048]
    int tap_idx                    // 0..4
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    taps_out[size_t(t) * 10240 + size_t(tap_idx) * 2048 + d] = cur[size_t(t) * 2048 + d];
}

// =============================================================================
// 6. Batched Shared Expert (Weight-Reuse across T tokens!)
// =============================================================================

// Batched Shared Expert Gate+Up+SiLU + Scalar Gate -> shexp_mid_f32[T, 512], shexp_gate_s[T]
// Uses TB=4 token tiling -> zero register spill!
// Launch: grid = dim3(512 / 4, (T + 3) / 4), block = 128
static __global__ void k_shexp_batch_gate_up_dp4a(
    MatQ8_0 W_gate_up,                      // [1024, 2048]
    const float*  __restrict__ w_shexp_gate,// [2048]
    const float*  __restrict__ x_f32,       // [T, 2048]
    const int8_t* __restrict__ x_qs,        // [T, 2048]
    const float*  __restrict__ x_d,         // [T, 64]
    float* __restrict__ mid_f32,            // [T, 512]
    float* __restrict__ scalar_gate,        // [T]
    int T
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int t0   = blockIdx.y * 4;
    const int nt   = min(4, T - t0);
    const int b0   = lane >> 1;
    const int hb   = lane & 1;

    const size_t gr = size_t(row) * 2;
    const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up.qs + gr * 2048);
    const half* wgd = W_gate_up.d + gr * 64;
    const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up.qs + (gr + 1) * 2048);
    const half* wud = W_gate_up.d + (gr + 1) * 64;

    float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int b = b0; b < 64; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wgv = __ldcs(wg4 + vec_idx);
        int4 wuv = __ldcs(wu4 + vec_idx);
        float dg = __half2float(__ldg(wgd + b));
        float du = __half2float(__ldg(wud + b));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < nt) {
                int t = t0 + i;
                int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048) + vec_idx);
                float xd = __ldg(x_d + size_t(t) * 64 + b);
                int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
                sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
                int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
                su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
                ag[i] = fmaf(dg * xd, static_cast<float>(sg), ag[i]);
                au[i] = fmaf(du * xd, static_cast<float>(su), au[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < nt) {
            float g = warp_sum(ag[i]);
            float u = warp_sum(au[i]);
            if (lane == 0) mid_f32[size_t(t0 + i) * 512 + row] = (g / (1.0f + expf(-g))) * u;
        }
    }

    if (blockIdx.x == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_shexp_gate);
        __shared__ float sm[4];
        for (int i = 0; i < nt; ++i) {
            const float4* xf4 = reinterpret_cast<const float4*>(x_f32 + size_t(t0 + i) * 2048);
            float acc = 0.0f;
            for (int j = threadIdx.x; j < 512; j += 128) {
                float4 wv = w4[j], xv = xf4[j];
                acc = fmaf(wv.x, xv.x, acc); acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc); acc = fmaf(wv.w, xv.w, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) sm[wid] = acc;
            __syncthreads();
            if (threadIdx.x == 0) {
                float s = sm[0] + sm[1] + sm[2] + sm[3];
                scalar_gate[t0 + i] = 1.0f / (1.0f + expf(-s));
            }
            __syncthreads();
        }
    }
}

// Batched Shared Expert Down Projection (4 rows/warp = 16 rows/CTA -> 4x fewer CTAs!)
// Launch: grid = dim3(2048 / 16, (T + 7) / 8), block = 128
static __global__ void k_shexp_batch_down_dp4a(
    MatQ8_0 W_down,                       // [2048, 512]
    const int8_t* __restrict__ mid_qs,    // [T, 512]
    const float*  __restrict__ mid_d,     // [T, 16]
    const float*  __restrict__ scalar_gate,// [T]
    float* __restrict__ out_f32,          // [T, 2048]
    int T
) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 16 + wid * 4;
    const int t0       = blockIdx.y * 8;
    const int nt       = min(8, T - t0);
    const int b        = lane >> 1;
    const int hb       = lane & 1;
    const int vec_idx  = (b << 1) | hb;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        int4 wv = __ldcs(reinterpret_cast<const int4*>(W_down.qs + size_t(row) * 512) + vec_idx);
        float w_scale = __half2float(__ldg(W_down.d + size_t(row) * 16 + b));

        for (int i = 0; i < nt; ++i) {
            int t = t0 + i;
            int4 xv = __ldg(reinterpret_cast<const int4*>(mid_qs + size_t(t) * 512) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0);
            isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);
            isum = __dp4a(wv.w, xv.w, isum);
            float part = (w_scale * __ldg(mid_d + size_t(t) * 16 + b)) * static_cast<float>(isum);
            float v = warp_sum(part);
            if (lane == 0) out_f32[size_t(t) * 2048 + row] = v * scalar_gate[t];
        }
    }
}

// =============================================================================
// 7. Batched PHB AllReduce (Vectorized uint4 FP16 transport for ALL T=1..64!) + HC Combine
// =============================================================================
// Using identical FP16 PHB transport for T=1..64 cuts PCIe 3.0 x8 traffic in HALF (32 KB vs 64 KB at T=8)
// AND guarantees 0.00000000 bitwise exactness across T=1, T=4, T=6, T=8, T=16, T=32, T=64!

static __device__ __forceinline__ uint4 pack_f32x8_to_h2x4(float4 a, float4 b) {
    uint4 out;
    half2 h0 = __floats2half2_rn(a.x, a.y);
    half2 h1 = __floats2half2_rn(a.z, a.w);
    half2 h2 = __floats2half2_rn(b.x, b.y);
    half2 h3 = __floats2half2_rn(b.z, b.w);
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

static __device__ __forceinline__ void unpack_h2x4_to_f32x8(uint4 in, float4& a, float4& b) {
    half2 h0 = *reinterpret_cast<const half2*>(&in.x);
    half2 h1 = *reinterpret_cast<const half2*>(&in.y);
    half2 h2 = *reinterpret_cast<const half2*>(&in.z);
    half2 h3 = *reinterpret_cast<const half2*>(&in.w);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// Launch: grid = 1, block = 256
static __global__ void k_phb_allreduce_hc_combine_batch(
    const float* __restrict__ local_partial, // [T, 2048]
    const float* __restrict__ shared_out,    // [T, 2048] or nullptr
    float* __restrict__ res_hc,              // [T, 4, 2048]
    const float* __restrict__ hc_lo_inj,     // [T, 260] (inject is at +256)
    half*  __restrict__ mapped_buf_h,        // mapped pinned host buffer (kMaxElems = 64*2048 halfs)
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const int nvec8 = (T * 2048) >> 3; // 256 uint4s per token (8 halfs = 16 bytes each)

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += 256) {
        my_stage[i] = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) asm volatile("nanosleep.u32 32;");
        *step_ptr = step;
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        const float* inj = hc_lo_inj + size_t(t) * 260 + 256;
        float w0 = 2.0f / (1.0f + expf(-inj[0] * 0.25f));
        float w1 = 2.0f / (1.0f + expf(-inj[1] * 0.25f));
        float w2 = 2.0f / (1.0f + expf(-inj[2] * 0.25f));
        float w3 = 2.0f / (1.0f + expf(-inj[3] * 0.25f));

        // Each thread handles 1 uint4 = 8 floats (2 float4s) -> 256 threads cover all 2048 dims in ONE pass!
        const int i = tid;
        const float4* l4 = loc4 + size_t(t) * 512;
        const float4* s4 = shared_out ? (reinterpret_cast<const float4*>(shared_out) + size_t(t) * 512) : nullptr;
        uint4 pv = __ldcv(peer_stage + size_t(t) * 256 + i);
        float4 pa, pb;
        unpack_h2x4_to_f32x8(pv, pa, pb);

        float4 la = l4[i * 2 + 0], lb = l4[i * 2 + 1];
        float4 ba = make_float4(la.x + pa.x, la.y + pa.y, la.z + pa.z, la.w + pa.w);
        float4 bb = make_float4(lb.x + pb.x, lb.y + pb.y, lb.z + pb.z, lb.w + pb.w);
        if (s4) {
            float4 sa = s4[i * 2 + 0], sb = s4[i * 2 + 1];
            ba.x += sa.x; ba.y += sa.y; ba.z += sa.z; ba.w += sa.w;
            bb.x += sb.x; bb.y += sb.y; bb.z += sb.z; bb.w += sb.w;
        }

        auto upd = [&](float* base, float w) {
            float4* h4 = reinterpret_cast<float4*>(base);
            float4 r0 = h4[i * 2 + 0], r1 = h4[i * 2 + 1];
            h4[i * 2 + 0] = make_float4(fmaf(w, ba.x, r0.x), fmaf(w, ba.y, r0.y), fmaf(w, ba.z, r0.z), fmaf(w, ba.w, r0.w));
            h4[i * 2 + 1] = make_float4(fmaf(w, bb.x, r1.x), fmaf(w, bb.y, r1.y), fmaf(w, bb.z, r1.z), fmaf(w, bb.w, r1.w));
        };
        float* hc = res_hc + size_t(t) * 8192;
        upd(hc + 0 * 2048, w0);
        upd(hc + 1 * 2048, w1);
        upd(hc + 2 * 2048, w2);
        upd(hc + 3 * 2048, w3);
    }
}

// Split-phase Batched PHB Push (Vectorized uint4 FP16 on copy_s overlapped with shexp on comp_s!)
static __global__ void k_phb_push_batch_f32(
    const float* __restrict__ local_partial, // [T, 2048]
    half* __restrict__ mapped_buf_h,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int nvec8 = (T * 2048) >> 3;

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += blockDim.x) {
        my_stage[i] = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        *step_ptr = step;
    }
}

static __global__ void k_phb_wait_add_shared_hc_combine_batch_f32(
    const float* __restrict__ local_partial, // [T, 2048]
    const float* __restrict__ shared_out,    // [T, 2048]
    float* __restrict__ res_hc,              // [T, 4, 2048]
    const float* __restrict__ hc_lo_inj,     // [T, 260]
    const half*  __restrict__ mapped_buf_h,
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    if (tid == 0) {
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) asm volatile("nanosleep.u32 32;");
    }
    __syncthreads();

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems);
    const float4* sh4 = reinterpret_cast<const float4*>(shared_out);

    for (int t = 0; t < T; ++t) {
        const float* inj = hc_lo_inj + size_t(t) * 260 + 256;
        float w0 = 2.0f / (1.0f + expf(-inj[0] * 0.25f));
        float w1 = 2.0f / (1.0f + expf(-inj[1] * 0.25f));
        float w2 = 2.0f / (1.0f + expf(-inj[2] * 0.25f));
        float w3 = 2.0f / (1.0f + expf(-inj[3] * 0.25f));

        const int i = tid;
        const float4* l4 = loc4 + size_t(t) * 512;
        const float4* s4 = sh4  + size_t(t) * 512;
        uint4 pv = __ldcv(peer_stage + size_t(t) * 256 + i);
        float4 pa, pb;
        unpack_h2x4_to_f32x8(pv, pa, pb);

        float4 la = l4[i * 2 + 0], lb = l4[i * 2 + 1];
        float4 sa = s4[i * 2 + 0], sb = s4[i * 2 + 1];
        float4 ba = make_float4(la.x + pa.x + sa.x, la.y + pa.y + sa.y, la.z + pa.z + sa.z, la.w + pa.w + sa.w);
        float4 bb = make_float4(lb.x + pb.x + sb.x, lb.y + pb.y + sb.y, lb.z + pb.z + sb.z, lb.w + pb.w + sb.w);

        auto upd = [&](float* base, float w) {
            float4* h4 = reinterpret_cast<float4*>(base);
            float4 r0 = h4[i * 2 + 0], r1 = h4[i * 2 + 1];
            h4[i * 2 + 0] = make_float4(fmaf(w, ba.x, r0.x), fmaf(w, ba.y, r0.y), fmaf(w, ba.z, r0.z), fmaf(w, ba.w, r0.w));
            h4[i * 2 + 1] = make_float4(fmaf(w, bb.x, r1.x), fmaf(w, bb.y, r1.y), fmaf(w, bb.z, r1.z), fmaf(w, bb.w, r1.w));
        };
        float* hc = res_hc + size_t(t) * 8192;
        upd(hc + 0 * 2048, w0);
        upd(hc + 1 * 2048, w1);
        upd(hc + 2 * 2048, w2);
        upd(hc + 3 * 2048, w3);
    }
}

// =============================================================================
// 7b. Multi-CTA PHB Push + Doorbell + Multi-CTA HC Combine (for large T=32..256 prefill!)
// Eliminates the 1-SM bottleneck (~55 ms -> ~10 ms at T=256!) by spreading 8.4 MB res_hc across T CTAs!
// =============================================================================

// Step 1: Parallel PCIe FP16 staging across T CTAs (1 CTA per token, 256 threads = 1 uint4/thread!)
// Launch: grid = T, block = 256
static __global__ void k_phb_stage_multi_f16(
    const float* __restrict__ local_partial, // [T, 2048]
    half* __restrict__ mapped_buf_h,
    const uint32_t* __restrict__ step_ptr,
    int rank
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial + size_t(t) * 2048);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems + size_t(t) * 2048);
    my_stage[tid] = pack_f32x8_to_h2x4(loc4[tid * 2 + 0], loc4[tid * 2 + 1]);
}

// Step 2: 1-thread system fence + doorbell signal (and optional peer wait!)
// Launch: grid = 1, block = 1
static __global__ void k_phb_doorbell_signal(
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    bool also_wait
) {
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    __threadfence_system();
    st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
    if (also_wait) {
        const int peer = 1 - rank;
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) asm volatile("nanosleep.u32 32;");
    }
    *step_ptr = step;
}

static __global__ void k_phb_doorbell_wait_only(
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint32_t* __restrict__ step_ptr,
    int rank
) {
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
    while (ld_acquire_sys_u32(peer_flag) < step) asm volatile("nanosleep.u32 32;");
}

// Step 3: Multi-CTA HC Combine across all T CTAs (full 850 GB/s GDDR6X bandwidth on res_hc!)
// Launch: grid = T, block = 256
static __global__ void k_hc_combine_multi_f16(
    const float* __restrict__ local_partial, // [T, 2048]
    const float* __restrict__ shared_out,    // [T, 2048] or nullptr
    float* __restrict__ res_hc,              // [T, 4, 2048]
    const float* __restrict__ hc_lo_inj,     // [T, 260]
    const half*  __restrict__ mapped_buf_h,
    const uint32_t* __restrict__ step_ptr,
    int rank
) {
    const int t   = blockIdx.x;
    const int i   = threadIdx.x; // 0..255
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const float* inj = hc_lo_inj + size_t(t) * 260 + 256;
    float w0 = 2.0f / (1.0f + expf(-inj[0] * 0.25f));
    float w1 = 2.0f / (1.0f + expf(-inj[1] * 0.25f));
    float w2 = 2.0f / (1.0f + expf(-inj[2] * 0.25f));
    float w3 = 2.0f / (1.0f + expf(-inj[3] * 0.25f));

    const float4* l4 = reinterpret_cast<const float4*>(local_partial + size_t(t) * 2048);
    const float4* s4 = shared_out ? reinterpret_cast<const float4*>(shared_out + size_t(t) * 2048) : nullptr;
    const uint4* p8  = reinterpret_cast<const uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems + size_t(t) * 2048);

    uint4 pv = __ldcv(p8 + i);
    float4 pa, pb;
    unpack_h2x4_to_f32x8(pv, pa, pb);

    float4 la = l4[i * 2 + 0], lb = l4[i * 2 + 1];
    float4 ba = make_float4(la.x + pa.x, la.y + pa.y, la.z + pa.z, la.w + pa.w);
    float4 bb = make_float4(lb.x + pb.x, lb.y + pb.y, lb.z + pb.z, lb.w + pb.w);
    if (s4) {
        float4 sa = s4[i * 2 + 0], sb = s4[i * 2 + 1];
        ba.x += sa.x; ba.y += sa.y; ba.z += sa.z; ba.w += sa.w;
        bb.x += sb.x; bb.y += sb.y; bb.z += sb.z; bb.w += sb.w;
    }

    auto upd = [&](float* base, float w) {
        float4* h4 = reinterpret_cast<float4*>(base);
        float4 r0 = h4[i * 2 + 0], r1 = h4[i * 2 + 1];
        h4[i * 2 + 0] = make_float4(fmaf(w, ba.x, r0.x), fmaf(w, ba.y, r0.y), fmaf(w, ba.z, r0.z), fmaf(w, ba.w, r0.w));
        h4[i * 2 + 1] = make_float4(fmaf(w, bb.x, r1.x), fmaf(w, bb.y, r1.y), fmaf(w, bb.z, r1.z), fmaf(w, bb.w, r1.w));
    };
    float* hc = res_hc + size_t(t) * 8192;
    upd(hc + 0 * 2048, w0);
    upd(hc + 1 * 2048, w1);
    upd(hc + 2 * 2048, w2);
    upd(hc + 3 * 2048, w3);
}

// Fast Tensor-Core Shared Expert epilogues (for T >= 32 prefill):
// 1) Interleaved [T, 1024] -> SiLU(gate)*up -> Q8_1 [T, 512] + scalar_gate[T]
// Launch: grid = T, block = 512 (16 warps = 16 Q8_1 blocks of 32!)
static __global__ void k_shexp_silu_mul_quant_and_gate_tc(
    const float* __restrict__ gate_up_interleaved, // [T, 1024] (2*j=gate, 2*j+1=up)
    const float* __restrict__ w_shexp_gate,        // [2048]
    const float* __restrict__ x_f32,               // [T, 2048]
    int8_t* __restrict__ mid_qs,                   // [T, 512]
    float*  __restrict__ mid_d,                    // [T, 16]
    float*  __restrict__ scalar_gate               // [T]
) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int lane = tid & 31;

    const float* gu = gate_up_interleaved + size_t(t) * 1024;
    float g = gu[tid * 2 + 0];
    float u = gu[tid * 2 + 1];
    float y = (g / (1.0f + expf(-g))) * u;
    warp_quant_q8_1(y, mid_qs + size_t(t) * 512 + wid * 32, mid_d + size_t(t) * 16 + wid, lane);

    // Also compute scalar_gate[t] = sigmoid(dot(w_shexp_gate, x_f32[t])) across all 512 threads (4 floats/thread!)
    const float4 wv = reinterpret_cast<const float4*>(w_shexp_gate)[tid];
    const float4 xv = reinterpret_cast<const float4*>(x_f32 + size_t(t) * 2048)[tid];
    float dot = warp_sum(wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w);
    __shared__ float sm[16];
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s += sm[i];
        scalar_gate[t] = 1.0f / (1.0f + expf(-s));
    }
}

// 2) Scale shexp_out_f[T, 2048] in-place by scalar_gate[T]
// Launch: grid = T, block = 256 (each thread scales 2 float4s = 8 floats!)
static __global__ void k_shexp_apply_scalar_gate(
    float* __restrict__ out_f32,          // [T, 2048]
    const float* __restrict__ scalar_gate // [T]
) {
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    const float g = scalar_gate[t];
    float4* o4 = reinterpret_cast<float4*>(out_f32 + size_t(t) * 2048);
    float4 a = o4[i * 2 + 0], b = o4[i * 2 + 1];
    o4[i * 2 + 0] = make_float4(a.x * g, a.y * g, a.z * g, a.w * g);
    o4[i * 2 + 1] = make_float4(b.x * g, b.y * g, b.z * g, b.w * g);
}

// Batched cvec projection for [T, 4, 2048]
// Launch: grid = dim3(4, T), block = 256
static __global__ void k_apply_cvec_project_batch(
    float* __restrict__ res_hc,   // [T, 4, 2048]
    const float* __restrict__ v,  // [2048]
    float scale
) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    float* hc = res_hc + size_t(t) * 8192 + c * 2048;
    float dot = 0.0f, vv = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        dot = fmaf(hc[i], v[i], dot);
        vv  = fmaf(v[i], v[i], vv);
    }
    dot = warp_sum(dot);
    vv  = warp_sum(vv);
    __shared__ float sd[8], sv[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sd[wid] = dot; sv[wid] = vv; }
    __syncthreads();
    __shared__ float coeff;
    if (threadIdx.x == 0) {
        float td = 0.0f, tv = 0.0f;
        for (int i = 0; i < 8; ++i) { td += sd[i]; tv += sv[i]; }
        coeff = (tv > 1e-12f) ? (scale * td / tv) : 0.0f;
    }
    __syncthreads();
    float a = coeff;
    for (int i = threadIdx.x; i < 2048; i += 256) hc[i] -= a * v[i];
}

// =============================================================================
// 8. Batched Sharded TP=2 LM-Head + Per-Token Argmax (Weight-Reuse across T!)
// =============================================================================

// Computes sharded LM-Head for up to 8 tokens per gridDim.y tile -> reads 270 MB lm_head ONCE for T=8!
// Outputs optional logits_out[T, N_local] AND per-block argmax [T, gridDim.x].
// Launch: grid = dim3((N_local + 7) / 8, (T + 7) / 8), block = 256 (8 warps/CTA)
static __global__ void k_lmhead_batch_dp4a_argmax(
    MatQ8_0 W_shard,                       // [N_local, 2048]
    const int8_t* __restrict__ x_qs,       // [T, 2048]
    const float*  __restrict__ x_d,        // [T, 64]
    float*   __restrict__ logits_out,      // [T, N_local] or nullptr
    float*   __restrict__ block_max_val,   // [T, gridDim.x]
    int32_t* __restrict__ block_max_idx,   // [T, gridDim.x]
    int N_local,
    int row_offset,
    int T
) {
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    const int t0   = blockIdx.y * 8;
    const int nt   = min(8, T - t0);

    const int b0 = lane >> 1;
    const int hb = lane & 1;

    float acc[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};

    if (row < N_local) {
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = 0.0f;

        const int4* w4 = reinterpret_cast<const int4*>(W_shard.qs + size_t(row) * 2048);
        const half* wd = W_shard.d + size_t(row) * 64;

        #pragma unroll
        for (int b = b0; b < 64; b += 16) {
            const int vec_idx = (b << 1) | hb;
            int4 wv = __ldcs(w4 + vec_idx);
            float w_scale = __half2float(__ldg(wd + b));
            #pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                if (ti < nt) {
                    int t = t0 + ti;
                    int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048) + vec_idx);
                    int isum = __dp4a(wv.x, xv.x, 0);
                    isum = __dp4a(wv.y, xv.y, isum);
                    isum = __dp4a(wv.z, xv.z, isum);
                    isum = __dp4a(wv.w, xv.w, isum);
                    acc[ti] = fmaf(w_scale * __ldg(x_d + size_t(t) * 64 + b), static_cast<float>(isum), acc[ti]);
                }
            }
        }
    }

    __shared__ float   s_v[8][8]; // [ti][wid]
    __shared__ int32_t s_i[8][8];
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < nt) {
            float val = (row < N_local) ? warp_sum(acc[ti]) : -1e30f;
            if (lane == 0) {
                if (row < N_local && logits_out != nullptr) {
                    logits_out[size_t(t0 + ti) * N_local + row] = val;
                }
                s_v[ti][wid] = val;
                s_i[ti][wid] = (row < N_local) ? (row_offset + row) : -1;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < nt) {
        int ti = threadIdx.x;
        float bv = s_v[ti][0];
        int32_t bi = s_i[ti][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[ti][w] > bv) { bv = s_v[ti][w]; bi = s_i[ti][w]; }
        }
        block_max_val[size_t(t0 + ti) * gridDim.x + blockIdx.x] = bv;
        block_max_idx[size_t(t0 + ti) * gridDim.x + blockIdx.x] = bi;
    }
}

// Stage 2 per-token argmax reduction across T tokens
// Launch: grid = T, block = 256
static __global__ void k_reduce_argmax_batch_stage2(
    const float*   __restrict__ in_val,  // [T, n_blocks]
    const int32_t* __restrict__ in_idx,  // [T, n_blocks]
    int n_blocks,
    float*   __restrict__ out_val,       // [T]
    int32_t* __restrict__ out_idx        // [T]
) {
    const int t = blockIdx.x;
    const float*   iv = in_val + size_t(t) * n_blocks;
    const int32_t* ii = in_idx + size_t(t) * n_blocks;

    float bv = -1e30f;
    int32_t bi = -1;
    for (int i = threadIdx.x; i < n_blocks; i += 256) {
        float v = iv[i];
        if (v > bv) { bv = v; bi = ii[i]; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_val[t] = sv[0];
        out_idx[t] = si[0];
    }
}

// =============================================================================
// 9. GPU-Side Sharded Top-K + LogSumExp for Exact Non-Greedy Rejection Sampling
// =============================================================================
// Given sharded logits[T, N_local] (124,160 rows/GPU), computes:
//   - exact local max_l[t] and sum_exp[t] (so host merges exact global logsumexp across 2 GPUs!)
//   - top-K candidates (K = 128 per GPU -> 256 merged globally!) for temperature/top_p/min_p sampling
//   - exact target logit at a specific draft token ID (if owned by this GPU) -> guarantees 100% EXACT p(draft_tok)!
// Launch: grid = T, block = 256
static constexpr int kSampleTopK = 128;

static __global__ void k_logits_stats_and_topk(
    const float*   __restrict__ logits,       // [T, N_local]
    const int32_t* __restrict__ draft_ids,    // [T] (or nullptr; draft_ids[t] is token predicted by pos t)
    int N_local,
    int row_offset,
    float inv_temp,
    float*   __restrict__ out_max,            // [T]
    float*   __restrict__ out_sum_exp,        // [T] (sum of exp((l - max)*inv_temp))
    float*   __restrict__ out_draft_logit,    // [T] (-1e30 if not on this shard)
    float*   __restrict__ out_topk_val,       // [T, kSampleTopK]
    int32_t* __restrict__ out_topk_idx        // [T, kSampleTopK]
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lg = logits + size_t(t) * N_local;

    // 1. Exact local max
    float lm = -1e30f;
    for (int i = tid; i < N_local; i += 256) lm = fmaxf(lm, lg[i]);
    __shared__ float s_red[256];
    s_red[tid] = lm;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
        __syncthreads();
    }
    const float gmax = s_red[0];

    // 2. Exact local sum_exp at temperature
    float lse = 0.0f;
    for (int i = tid; i < N_local; i += 256) lse += expf((lg[i] - gmax) * inv_temp);
    s_red[tid] = lse;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        out_max[t] = gmax;
        out_sum_exp[t] = s_red[0];
        float dl = -1e30f;
        if (draft_ids != nullptr) {
            int did = draft_ids[t];
            if (did >= row_offset && did < row_offset + N_local) {
                dl = lg[did - row_offset];
            }
        }
        out_draft_logit[t] = dl;
    }

    // 3. Per-thread top-1 across 256 threads, then iteratively extract top-128 from thread candidates!
    // Wait: a single thread's stride-256 slice might hold 2 of the global top-128, so keep top-4 per thread = 1024 pool!
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};
    for (int i = tid; i < N_local; i += 256) {
        float v = lg[i];
        if (v > tv[3]) {
            int pos = 3;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                pos--;
            }
            tv[pos] = v;
            ti[pos] = row_offset + i;
        }
    }

    // Store thread heads in shared mem and extract top-128 cleanly
    __shared__ float   s_cand_v[256];
    __shared__ int32_t s_cand_i[256];
    __shared__ int32_t s_win_tid;
    int ptr = 0;
    s_cand_v[tid] = tv[0];
    s_cand_i[tid] = ti[0];
    __syncthreads();

    for (int k = 0; k < kSampleTopK; ++k) {
        // Parallel argmax over 256 thread heads
        float bv = s_cand_v[tid];
        int32_t bt = tid;
        __shared__ float r_v[256];
        __shared__ int32_t r_t[256];
        r_v[tid] = bv;
        r_t[tid] = bt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && r_v[tid + s] > r_v[tid]) {
                r_v[tid] = r_v[tid + s];
                r_t[tid] = r_t[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int wt = r_t[0];
            s_win_tid = wt;
            out_topk_val[t * kSampleTopK + k] = s_cand_v[wt];
            out_topk_idx[t * kSampleTopK + k] = s_cand_i[wt];
        }
        __syncthreads();
        if (tid == s_win_tid) {
            ptr++;
            s_cand_v[tid] = (ptr < 4) ? tv[ptr] : -1e30f;
            s_cand_i[tid] = (ptr < 4) ? ti[ptr] : -1;
        }
        __syncthreads();
    }
}

// =============================================================================
// 10. High-Throughput Exact-TB SM86 Kernels (T=4/6/8 Verify Optimization Pass)
// =============================================================================

// 1) Branchless compile-time TB Q8_0 x Q8_1 GEMM (WARPS_PER_CTA=8 -> 816+ GB/s like lm_head!)
// Launch: grid = (N + WARPS_PER_CTA - 1) / WARPS_PER_CTA, block = WARPS_PER_CTA * 32
template <int WARPS_PER_CTA, int K, int TB>
__global__ void k_gemm_q8_dp4a_exact(
    MatQ8_0 W,                         // [N, K]
    const int8_t* __restrict__ x_qs,   // [TB, K]
    const float*  __restrict__ x_d,    // [TB, K / 32]
    float* __restrict__ y,             // [TB, N]
    int N
) {
    constexpr int n_blocks = K >> 5;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_CTA + wid;
    if (row >= N) return;

    const int b0 = lane >> 1;
    const int hb = lane & 1;
    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * K);
    const half* wd = W.d + size_t(row) * n_blocks;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int b = b0; b < n_blocks; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        float w_scale = __half2float(__ldg(wd + b));
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * K) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0);
            isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);
            isum = __dp4a(wv.w, xv.w, isum);
            acc[ti] = fmaf(w_scale * __ldg(x_d + size_t(ti) * n_blocks + b), static_cast<float>(isum), acc[ti]);
        }
    }

    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) y[size_t(ti) * N + row] = s;
    }
}

// 1b) Dynamic short-ctx QSA Indexer QK projection (skips 512 Q rows when *pos_ptr < thresh!)
template <int WARPS_PER_CTA, int K, int TB>
__global__ void k_gemm_q8_dp4a_exact_idx(
    MatQ8_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float* __restrict__ y,
    int N,
    int skip_below,
    const int32_t* __restrict__ pos_ptr,
    int thresh
) {
    constexpr int n_blocks = K >> 5;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_CTA + wid;
    if (row >= N) return;
    if (row < skip_below && *pos_ptr < thresh) return;

    const int b0 = lane >> 1;
    const int hb = lane & 1;
    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * K);
    const half* wd = W.d + size_t(row) * n_blocks;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int b = b0; b < n_blocks; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        float w_scale = __half2float(__ldg(wd + b));
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * K) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0);
            isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);
            isum = __dp4a(wv.w, xv.w, isum);
            acc[ti] = fmaf(w_scale * __ldg(x_d + size_t(ti) * n_blocks + b), static_cast<float>(isum), acc[ti]);
        }
    }

    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) y[size_t(ti) * N + row] = s;
    }
}

// 2a-f16) Single-kernel FP16 PHB Push + Doorbell Signal + Wait for T <= 8 Attn AllReduce!
// Launch: grid = 1, block = 256
static __global__ void k_phb_push_and_wait_batch_f16(
    const float* __restrict__ local_partial, // [T, 2048]
    half* __restrict__ mapped_buf_h,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const int nvec8 = (T * 2048) >> 3;

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += 256) {
        my_stage[i] = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) asm volatile("nanosleep.u32 32;");
        *step_ptr = step;
    }
}

// 2a) Single-kernel EXACT FP32 PHB Push + Doorbell Signal + Wait for T <= 8 Attn AllReduce!
// Matches T=1 k_phb_allreduce_hc_combine_f32 stride (kMaxElems / 2 floats) -> 0.000000 exact parity!
// Launch: grid = 1, block = 256
static __global__ void k_phb_push_and_wait_batch_f32(
    const float* __restrict__ local_partial, // [T, 2048]
    float* __restrict__ mapped_buf_f,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const int nvec4 = (T * 2048) >> 2;

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    float4* my_stage = reinterpret_cast<float4*>(
        mapped_buf_f + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec4; i += 256) {
        my_stage[i] = loc4[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) asm volatile("nanosleep.u32 32;");
        *step_ptr = step;
    }
}

// 2a-push) Single-kernel EXACT FP32 PHB Push (for copy_s FFN overlap at T <= 8)
static __global__ void k_phb_push_batch_exact_f32(
    const float* __restrict__ local_partial, // [T, 2048]
    float* __restrict__ mapped_buf_f,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int nvec4 = (T * 2048) >> 2;

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    float4* my_stage = reinterpret_cast<float4*>(
        mapped_buf_f + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec4; i += 256) {
        my_stage[i] = loc4[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        *step_ptr = step;
    }
}

// 2a-multi) Multi-CTA EXACT FP32 PHB Stage for T = 16..128 (grid = T, block = 256)
static __global__ void k_phb_stage_multi_f32(
    const float* __restrict__ local_partial, // [T, 2048]
    float* __restrict__ mapped_buf_f,
    const uint32_t* __restrict__ step_ptr,
    int rank
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial + size_t(t) * 2048);
    float4* my_stage = reinterpret_cast<float4*>(
        mapped_buf_f + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2) + size_t(t) * 2048);
    my_stage[tid * 2 + 0] = loc4[tid * 2 + 0];
    my_stage[tid * 2 + 1] = loc4[tid * 2 + 1];
}

// 2b) Single-PCIe-Read Per-Token EXACT FP32 HC Combine + Optional cvec + Fused Next-Layer RMSNorm+Quant!
// Reads peer_stage ONCE per token in 16-byte coalesced float4 bursts -> 0.000000 exact parity with T=1!
// Launch: grid = T, block = 256 (8 KB shared mem)
static __global__ void k_hc_combine_and_norm_tok_f32(
    const float* __restrict__ local_partial,
    const float* __restrict__ shared_out,
    float*       __restrict__ res_hc,
    const float* __restrict__ hc_lo_inj,
    const float* __restrict__ mapped_buf_f,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    const float* __restrict__ cvec_dir,
    float cvec_scale,
    const float* __restrict__ next_w_norm,
    float*  __restrict__ next_hc_xn,
    int8_t* __restrict__ next_hc_xn_qs,
    float*  __restrict__ next_hc_xn_d,
    float eps
) {
    __shared__ float s_add[2048];
    __shared__ float sm0[8], sm1[8];
    __shared__ float s_scalar;

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const float4* l4 = reinterpret_cast<const float4*>(local_partial + size_t(t) * 2048);
    const float4* s4 = shared_out ? reinterpret_cast<const float4*>(shared_out + size_t(t) * 2048) : nullptr;
    const float4* p4 = reinterpret_cast<const float4*>(
        mapped_buf_f + (size_t(slot) * 2 + peer) * (PhbAllReduce2::kMaxElems / 2) + size_t(t) * 2048);

    float4 pa = __ldcv(p4 + tid * 2 + 0);
    float4 pb = __ldcv(p4 + tid * 2 + 1);
    float4 la = l4[tid * 2 + 0], lb = l4[tid * 2 + 1];

    float4 ba = make_float4(la.x + pa.x, la.y + pa.y, la.z + pa.z, la.w + pa.w);
    float4 bb = make_float4(lb.x + pb.x, lb.y + pb.y, lb.z + pb.z, lb.w + pb.w);
    if (s4) {
        float4 sa = s4[tid * 2 + 0], sb = s4[tid * 2 + 1];
        ba.x += sa.x; ba.y += sa.y; ba.z += sa.z; ba.w += sa.w;
        bb.x += sb.x; bb.y += sb.y; bb.z += sb.z; bb.w += sb.w;
    }
    float4* sadd4 = reinterpret_cast<float4*>(s_add);
    sadd4[tid * 2 + 0] = ba;
    sadd4[tid * 2 + 1] = bb;
    __syncthreads();

    const float* inj = hc_lo_inj + size_t(t) * 260 + 256;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float wc = 2.0f / (1.0f + expf(-inj[c] * 0.25f));
        float* hc = res_hc + size_t(t) * 8192 + c * 2048;

        float vals[8];
        float ss = 0.0f;
        float c_dot = 0.0f, c_vv = 0.0f;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int i = (p * 8 + wid) * 32 + lane;
            float v = fmaf(wc, s_add[i], hc[i]);
            vals[p] = v;
            if (cvec_dir) {
                float cv = __ldg(cvec_dir + i);
                c_dot = fmaf(v, cv, c_dot);
                c_vv  = fmaf(cv, cv, c_vv);
            } else {
                ss = fmaf(v, v, ss);
            }
        }

        if (cvec_dir) {
            c_dot = warp_sum(c_dot);
            c_vv  = warp_sum(c_vv);
            if (lane == 0) { sm0[wid] = c_dot; sm1[wid] = c_vv; }
            __syncthreads();
            if (tid == 0) {
                float td = 0.0f, tv = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) { td += sm0[k]; tv += sm1[k]; }
                s_scalar = (tv > 1e-12f) ? (cvec_scale * td / tv) : 0.0f;
            }
            __syncthreads();
            float a = s_scalar;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int i = (p * 8 + wid) * 32 + lane;
                float v = vals[p] - a * __ldg(cvec_dir + i);
                vals[p] = v;
                hc[i] = v;
                ss = fmaf(v, v, ss);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int i = (p * 8 + wid) * 32 + lane;
                hc[i] = vals[p];
            }
        }

        if (next_w_norm != nullptr) {
            ss = warp_sum(ss);
            if (lane == 0) sm0[wid] = ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) tot += sm0[k];
                s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_r = s_scalar;
            const float* wn   = next_w_norm + c * 2048;
            float*  oc        = next_hc_xn + size_t(t) * 8192 + c * 2048;
            int8_t* qdst      = next_hc_xn_qs + size_t(t) * 8192 + c * 2048;
            float*  ddst      = next_hc_xn_d  + size_t(t) * 256  + c * 64;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int blk = p * 8 + wid;
                int i   = blk * 32 + lane;
                float y = vals[p] * inv_r * __ldg(wn + i);
                oc[i] = y;
                warp_quant_q8_1(y, qdst + blk * 32, ddst + blk, lane);
            }
        }
    }
}

// 2c) Single-PCIe-Read Per-Token FP16 HC Combine + Optional cvec + Fused Next-Layer RMSNorm+Quant (for T=256 prefill!)
static __global__ void k_hc_combine_and_norm_tok_f16(
    const float* __restrict__ local_partial,
    const float* __restrict__ shared_out,
    float*       __restrict__ res_hc,
    const float* __restrict__ hc_lo_inj,
    const half*  __restrict__ mapped_buf_h,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    const float* __restrict__ cvec_dir,
    float cvec_scale,
    const float* __restrict__ next_w_norm,
    float*  __restrict__ next_hc_xn,
    int8_t* __restrict__ next_hc_xn_qs,
    float*  __restrict__ next_hc_xn_d,
    float eps
) {
    __shared__ float s_add[2048];
    __shared__ float sm0[8], sm1[8];
    __shared__ float s_scalar;

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const float4* l4 = reinterpret_cast<const float4*>(local_partial + size_t(t) * 2048);
    const float4* s4 = shared_out ? reinterpret_cast<const float4*>(shared_out + size_t(t) * 2048) : nullptr;
    const uint4*  p8 = reinterpret_cast<const uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems + size_t(t) * 2048);

    uint4 pv = __ldcv(p8 + tid);
    float4 pa, pb;
    unpack_h2x4_to_f32x8(pv, pa, pb);

    uint4 lv_h = pack_f32x8_to_h2x4(l4[tid * 2 + 0], l4[tid * 2 + 1]);
    float4 la, lb;
    unpack_h2x4_to_f32x8(lv_h, la, lb);

    float4 ba = make_float4(la.x + pa.x, la.y + pa.y, la.z + pa.z, la.w + pa.w);
    float4 bb = make_float4(lb.x + pb.x, lb.y + pb.y, lb.z + pb.z, lb.w + pb.w);
    if (s4) {
        float4 sa = s4[tid * 2 + 0], sb = s4[tid * 2 + 1];
        ba.x += sa.x; ba.y += sa.y; ba.z += sa.z; ba.w += sa.w;
        bb.x += sb.x; bb.y += sb.y; bb.z += sb.z; bb.w += sb.w;
    }
    float4* sadd4 = reinterpret_cast<float4*>(s_add);
    sadd4[tid * 2 + 0] = ba;
    sadd4[tid * 2 + 1] = bb;
    __syncthreads();

    const float* inj = hc_lo_inj + size_t(t) * 260 + 256;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float wc = 2.0f / (1.0f + expf(-inj[c] * 0.25f));
        float* hc = res_hc + size_t(t) * 8192 + c * 2048;

        float vals[8];
        float ss = 0.0f;
        float c_dot = 0.0f, c_vv = 0.0f;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int i = (p * 8 + wid) * 32 + lane;
            float v = fmaf(wc, s_add[i], hc[i]);
            vals[p] = v;
            if (cvec_dir) {
                float cv = __ldg(cvec_dir + i);
                c_dot = fmaf(v, cv, c_dot);
                c_vv  = fmaf(cv, cv, c_vv);
            } else {
                ss = fmaf(v, v, ss);
            }
        }

        if (cvec_dir) {
            c_dot = warp_sum(c_dot);
            c_vv  = warp_sum(c_vv);
            if (lane == 0) { sm0[wid] = c_dot; sm1[wid] = c_vv; }
            __syncthreads();
            if (tid == 0) {
                float td = 0.0f, tv = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) { td += sm0[k]; tv += sm1[k]; }
                s_scalar = (tv > 1e-12f) ? (cvec_scale * td / tv) : 0.0f;
            }
            __syncthreads();
            float a = s_scalar;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int i = (p * 8 + wid) * 32 + lane;
                float v = vals[p] - a * __ldg(cvec_dir + i);
                vals[p] = v;
                hc[i] = v;
                ss = fmaf(v, v, ss);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int i = (p * 8 + wid) * 32 + lane;
                hc[i] = vals[p];
            }
        }

        if (next_w_norm != nullptr) {
            ss = warp_sum(ss);
            if (lane == 0) sm0[wid] = ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) tot += sm0[k];
                s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_r = s_scalar;
            const float* wn   = next_w_norm + c * 2048;
            float*  oc        = next_hc_xn + size_t(t) * 8192 + c * 2048;
            int8_t* qdst      = next_hc_xn_qs + size_t(t) * 8192 + c * 2048;
            float*  ddst      = next_hc_xn_d  + size_t(t) * 256  + c * 64;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int blk = p * 8 + wid;
                int i   = blk * 32 + lane;
                float y = vals[p] * inv_r * __ldg(wn + i);
                oc[i] = y;
                warp_quant_q8_1(y, qdst + blk * 32, ddst + blk, lane);
            }
        }
    }
}

// 3) Branchless Split-K=4 HC Down for exact TB (4, 6, 8) -> profiled faster (0.675 vs 0.752 ms)!
// Launch: grid = N (260 or 256), block = 128
template <int TB>
static __global__ void k_hc_down_batch_splitk4_exact(
    MatQ8_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float* __restrict__ y,
    int N
) {
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b_start = wid * 64 + (lane >> 1);
    const int hb      = lane & 1;
    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * 8192);
    const half* wd = W.d + size_t(row) * 256;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int b = b_start + step * 16;
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        float w_scale = __half2float(__ldg(wd + b));
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 8192) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0);
            isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);
            isum = __dp4a(wv.w, xv.w, isum);
            acc[ti] = fmaf(w_scale * __ldg(x_d + size_t(ti) * 256 + b), static_cast<float>(isum), acc[ti]);
        }
    }

    __shared__ float sm[TB][4];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) sm[ti][wid] = s;
    }
    __syncthreads();

    if (threadIdx.x < TB) {
        int ti = threadIdx.x;
        y[size_t(ti) * N + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3];
    }
}

// 4) Full-SM-Saturation HC Up + Mix + Q8_1 Quant (2 tokens/CTA -> 256 CTAs at T=8, L2-resident 2.2 MB W!)
// Launch: grid = dim3(64, TB / 2), block = 256
template <int TB>
static __global__ void k_hc_up_mix_quant_batch_exact(
    MatQ8_0 W_up_t,
    const float* __restrict__ hc_lo,
    int lo_stride,
    const float* __restrict__ hc_xn,
    float*  __restrict__ cur_out,
    int8_t* __restrict__ cur_qs,
    float*  __restrict__ cur_d
) {
    __shared__ __align__(16) int8_t s_lo_qs[2][256];
    __shared__ float s_lo_d[2][8];
    __shared__ float s_cur[2][32];

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int t0   = blockIdx.y * 2;

    const int idx256 = wid * 32 + lane;
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
        float v = hc_lo[size_t(t0 + ti) * lo_stride + idx256] * 0.25f;
        float sv = v / (1.0f + expf(-v));
        warp_quant_q8_1(sv, s_lo_qs[ti] + wid * 32, &s_lo_d[ti][wid], lane);
    }
    __syncthreads();

    const int hw     = tid >> 4; // 0..15
    const int hl     = tid & 15; // 0..15
    const int b      = hl >> 1;  // 0..7
    const int d_base = blockIdx.x * 32;

    const int4 xv0 = reinterpret_cast<const int4*>(s_lo_qs[0])[hl];
    const float xd0 = s_lo_d[0][b];
    const int4 xv1 = reinterpret_cast<const int4*>(s_lo_qs[1])[hl];
    const float xd1 = s_lo_d[1][b];

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int d_off = rep * 16 + hw;
        const int d     = d_base + d_off;
        const size_t row0 = size_t(d) * 4;

        // __ldg hits RTX 3090's 6 MB L2 cache across all TB/2 y-slices for the 2.2 MB W_up_t!
        const int4* w4_base = reinterpret_cast<const int4*>(W_up_t.qs + row0 * 256);
        int4 wv0 = __ldg(w4_base + 0 * 16 + hl);
        int4 wv1 = __ldg(w4_base + 1 * 16 + hl);
        int4 wv2 = __ldg(w4_base + 2 * 16 + hl);
        int4 wv3 = __ldg(w4_base + 3 * 16 + hl);

        const half* wd_base = W_up_t.d + row0 * 8;
        float wd0 = __half2float(__ldg(wd_base + 0 * 8 + b));
        float wd1 = __half2float(__ldg(wd_base + 1 * 8 + b));
        float wd2 = __half2float(__ldg(wd_base + 2 * 8 + b));
        float wd3 = __half2float(__ldg(wd_base + 3 * 8 + b));

        auto dot16 = [&](int4 wv, int4 xv, float sc) -> float {
            int s = __dp4a(wv.x, xv.x, 0);
            s = __dp4a(wv.y, xv.y, s);
            s = __dp4a(wv.z, xv.z, s);
            s = __dp4a(wv.w, xv.w, s);
            return half_warp_sum(sc * static_cast<float>(s));
        };

        float g00 = dot16(wv0, xv0, wd0 * xd0);
        float g10 = dot16(wv1, xv0, wd1 * xd0);
        float g20 = dot16(wv2, xv0, wd2 * xd0);
        float g30 = dot16(wv3, xv0, wd3 * xd0);
        if (hl == 0) {
            const float* xn = hc_xn + size_t(t0) * 8192;
            float ms = 0.0f;
            ms = fmaf(xn[0 * 2048 + d], 1.0f / (1.0f + expf(-g00)), ms);
            ms = fmaf(xn[1 * 2048 + d], 1.0f / (1.0f + expf(-g10)), ms);
            ms = fmaf(xn[2 * 2048 + d], 1.0f / (1.0f + expf(-g20)), ms);
            ms = fmaf(xn[3 * 2048 + d], 1.0f / (1.0f + expf(-g30)), ms);
            s_cur[0][d_off] = ms * 0.25f;
        }

        float g01 = dot16(wv0, xv1, wd0 * xd1);
        float g11 = dot16(wv1, xv1, wd1 * xd1);
        float g21 = dot16(wv2, xv1, wd2 * xd1);
        float g31 = dot16(wv3, xv1, wd3 * xd1);
        if (hl == 0) {
            const float* xn = hc_xn + size_t(t0 + 1) * 8192;
            float ms = 0.0f;
            ms = fmaf(xn[0 * 2048 + d], 1.0f / (1.0f + expf(-g01)), ms);
            ms = fmaf(xn[1 * 2048 + d], 1.0f / (1.0f + expf(-g11)), ms);
            ms = fmaf(xn[2 * 2048 + d], 1.0f / (1.0f + expf(-g21)), ms);
            ms = fmaf(xn[3 * 2048 + d], 1.0f / (1.0f + expf(-g31)), ms);
            s_cur[1][d_off] = ms * 0.25f;
        }
    }
    __syncthreads();

    if (wid < 2) {
        int t = t0 + wid;
        float v = s_cur[wid][lane];
        cur_out[size_t(t) * 2048 + d_base + lane] = v;
        warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, lane);
    }
}

// 5b) EXACT FP16 Split-K=4 MoE Router [256, 2048] (2x faster DRAM; unified across T=1,4,6,8 -> 0-diff parity!)
// Launch: grid = 256, block = 128 (4 warps x 32 lanes x 2 uint4s = 2048 halfs!)
template <int TB>
static __global__ void k_gemm_f16_router_exact(
    const half*  __restrict__ W_f16, // [256, 2048]
    const float* __restrict__ x,     // [TB, 2048]
    float*       __restrict__ y      // [TB, 256]
) {
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint4* w8 = reinterpret_cast<const uint4*>(W_f16 + size_t(row) * 2048);

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int g = (wid * 2 + rep) * 32 + lane; // 0..255 (each g = 8 halfs = 2 float4s!)
        const uint4 wv = __ldcs(w8 + g);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 f0 = __half22float2(wh[0]);
        float2 f1 = __half22float2(wh[1]);
        float2 f2 = __half22float2(wh[2]);
        float2 f3 = __half22float2(wh[3]);
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            const float4* xf = reinterpret_cast<const float4*>(x + size_t(ti) * 2048) + g * 2;
            const float4 xa = __ldg(xf + 0);
            const float4 xb = __ldg(xf + 1);
            float a = acc[ti];
            a = fmaf(f0.x, xa.x, a); a = fmaf(f0.y, xa.y, a);
            a = fmaf(f1.x, xa.z, a); a = fmaf(f1.y, xa.w, a);
            a = fmaf(f2.x, xb.x, a); a = fmaf(f2.y, xb.y, a);
            a = fmaf(f3.x, xb.z, a); a = fmaf(f3.y, xb.w, a);
            acc[ti] = a;
        }
    }

    __shared__ float sm[TB][4];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) sm[ti][wid] = s;
    }
    __syncthreads();

    if (threadIdx.x < TB) {
        int ti = threadIdx.x;
        y[size_t(ti) * 256 + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3];
    }
}

// 5) EXACT FP32 Split-K=4 MoE Router [256, 2048] (0-diff exact parity with T=1!)
// Launch: grid = 256, block = 128 (4 warps x 32 lanes x 4 float4s = 2048 floats!)
template <int TB>
static __global__ void k_gemm_f32_router_exact(
    const float* __restrict__ W_f32, // [256, 2048]
    const float* __restrict__ x,     // [TB, 2048]
    float*       __restrict__ y      // [TB, 256]
) {
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4* w4 = reinterpret_cast<const float4*>(W_f32 + size_t(row) * 2048);

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int g = (wid * 4 + rep) * 32 + lane; // 0..511 (each g = 4 floats!)
        const float4 wv = __ldcs(w4 + g);
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + size_t(ti) * 2048) + g);
            float a = acc[ti];
            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
            acc[ti] = a;
        }
    }

    __shared__ float sm[TB][4];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) sm[ti][wid] = s;
    }
    __syncthreads();
    if (threadIdx.x < TB) {
        int ti = threadIdx.x;
        y[size_t(ti) * 256 + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3];
    }
}

// Fused TopK-8 Router + 2-Sync Warp-Scan Expert Grouping in ONE CTA for T <= 8!
// Replaces 16-sync Hillis-Steele with 2-sync warp-shuffle inclusive scan!
// Launch: grid = 1, block = 256 (8 warps = 1 warp per token t = 0..T-1!)
static __global__ void k_moe_topk8_and_group_t8(
    const float* __restrict__ logits,  // [T, 256]
    int T,
    int exp_base,
    int exp_count,
    int32_t* __restrict__ local_e,     // [T, 8]
    float*   __restrict__ local_w,     // [T, 8]
    int32_t* __restrict__ n_local,     // [T]
    int32_t* __restrict__ uniq_e,
    int32_t* __restrict__ uniq_off,
    int32_t* __restrict__ n_uniq_out,
    int32_t* __restrict__ pair_tok,
    int32_t* __restrict__ slot_to_pair,
    float*   __restrict__ pair_w = nullptr,
    float*   __restrict__ zero_moe_out = nullptr
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wo[8];
    __shared__ int32_t s_wu[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..7
    const int lane = tid & 31;
    s_cnt[tid] = 0;
    __syncthreads();

    // Top-8-First on raw logits (mathematically identical to softmax->top8->renorm; 32x fewer expf calls!)
    if (wid < T) {
        const float* row = logits + size_t(wid) * 256;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = row[j * 32 + lane];

        int32_t ids[8];
        float   lgs[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = -1e30f;
            int32_t bi = 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int idx = j * 32 + lane;
                if (v[j] > bv || (v[j] == bv && idx < bi)) { bv = v[j]; bi = idx; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            ids[k] = bi;
            lgs[k] = bv;
            if ((bi & 31) == lane) {
                int j_win = bi >> 5;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j == j_win) v[j] = -1e30f;
            }
        }
        if (lane == 0) {
            float top_max = lgs[0];
            float ws[8];
            float w_sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ws[k] = expf(lgs[k] - top_max);
                w_sum += ws[k];
            }
            float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
            int n = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int le = ids[k] - exp_base;
                if (le >= 0 && le < exp_count) {
                    local_e[wid * 8 + n] = le;
                    local_w[wid * 8 + n] = ws[k] * inv_w;
                    atomicAdd(&s_cnt[le], 1);
                    n++;
                }
            }
            n_local[wid] = n;
        }
    }
    __syncthreads();

    // 2-sync warp-shuffle inclusive scan across all 256 experts!
    int c  = (tid < exp_count) ? s_cnt[tid] : 0;
    int nz = (c > 0) ? 1 : 0;
    int vo = c, vu = nz;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int po = __shfl_up_sync(0xFFFFFFFFu, vo, off);
        int pu = __shfl_up_sync(0xFFFFFFFFu, vu, off);
        if (lane >= off) { vo += po; vu += pu; }
    }
    if (lane == 31) { s_wo[wid] = vo; s_wu[wid] = vu; }
    __syncthreads();

    if (wid == 0) {
        int ao = (lane < 8) ? s_wo[lane] : 0;
        int au = (lane < 8) ? s_wu[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int po = __shfl_up_sync(0xFFFFFFFFu, ao, off);
            int pu = __shfl_up_sync(0xFFFFFFFFu, au, off);
            if (lane >= off) { ao += po; au += pu; }
        }
        if (lane < 8) { s_wo[lane] = ao; s_wu[lane] = au; }
    }
    __syncthreads();

    int base_o   = (wid > 0) ? s_wo[wid - 1] : 0;
    int base_u   = (wid > 0) ? s_wu[wid - 1] : 0;
    int excl_off = base_o + vo - c;
    int excl_u   = base_u + vu - nz;
    if (tid < exp_count && c > 0) {
        uniq_e[excl_u]   = tid;
        uniq_off[excl_u] = excl_off;
        s_cur[tid]       = excl_off;
    }
    if (tid == 255) {
        int total_u = base_u + vu;
        uniq_off[total_u] = base_o + vo;
        *n_uniq_out = total_u;
    }
    __syncthreads();

    const int total_slots = T * 8;
    if (tid < total_slots) {
        int t = tid >> 3;
        int a = tid & 7;
        if (a < n_local[t]) {
            int le = local_e[tid];
            int dst = atomicAdd(&s_cur[le], 1);
            pair_tok[dst] = t;
            slot_to_pair[tid] = dst;
            if (pair_w) pair_w[dst] = local_w[tid];
        }
    }
    if (zero_moe_out != nullptr) {
        float4* z4 = reinterpret_cast<float4*>(zero_moe_out);
        const int n4 = (T * 2048) >> 2;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < n4; i += 256) z4[i] = z;
    }
}

// 6) Fused Shared Expert Gate+Up+SiLU + Direct Q8_1 Quant (128 CTAs at T=8, L2-resident 2.2 MB W!)
// Eliminates 40 k_quant_f32_to_q8_1 launches AND removes the blockIdx.x==0 8-token serial straggler!
// Launch: grid = dim3(16, T), block = 256 (8 warps x 4 rows/warp = 32 rows = 1 exact Q8_1 block!)
static __global__ void k_shexp_batch_gate_up_quant_dp4a(
    MatQ8_0 W_gate_up,
    const float*  __restrict__ w_shexp_gate,
    const float*  __restrict__ x_f32,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    int8_t* __restrict__ mid_qs,      // [T, 512]
    float*  __restrict__ mid_d,       // [T, 16]
    float*  __restrict__ scalar_gate  // [T]
) {
    const int blk_idx  = blockIdx.x;   // 0..15
    const int t        = blockIdx.y;   // 0..T-1
    const int wid      = threadIdx.x >> 5; // 0..7
    const int lane     = threadIdx.x & 31;
    const int b0       = lane >> 1;
    const int hb       = lane & 1;
    const int row_base = blk_idx * 32 + wid * 4;

    const int4* x4 = reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048);
    const float* xd_ptr = x_d + size_t(t) * 64;

    __shared__ float s_val[32];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        const size_t gr = size_t(row) * 2;
        // __ldg hits L2 cache across all T tokens for the 2.2 MB W_gate_up!
        const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up.qs + gr * 2048);
        const half* wgd = W_gate_up.d + gr * 64;
        const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up.qs + (gr + 1) * 2048);
        const half* wud = W_gate_up.d + (gr + 1) * 64;

        float ag = 0.0f, au = 0.0f;
        #pragma unroll
        for (int b = b0; b < 64; b += 16) {
            const int vec_idx = (b << 1) | hb;
            int4 wgv = __ldg(wg4 + vec_idx);
            int4 wuv = __ldg(wu4 + vec_idx);
            int4 xv  = __ldg(x4 + vec_idx);
            float xd = __ldg(xd_ptr + b);
            int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
            sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
            int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
            su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
            ag = fmaf(__half2float(__ldg(wgd + b)) * xd, static_cast<float>(sg), ag);
            au = fmaf(__half2float(__ldg(wud + b)) * xd, static_cast<float>(su), au);
        }
        float g = warp_sum(ag);
        float u = warp_sum(au);
        if (lane == 0) s_val[wid * 4 + r] = (g / (1.0f + expf(-g))) * u;
    }
    __syncthreads();

    if (wid == 0) {
        warp_quant_q8_1(s_val[lane], mid_qs + size_t(t) * 512 + blk_idx * 32,
                        mid_d + size_t(t) * 16 + blk_idx, lane);
    }

    // Parallel scalar_gate[t]: each token t computes its own dot product on blockIdx.x == 0!
    if (blk_idx == 0) {
        const float4* wf4 = reinterpret_cast<const float4*>(w_shexp_gate);
        const float4* xf4 = reinterpret_cast<const float4*>(x_f32 + size_t(t) * 2048);
        float a = 0.0f;
        #pragma unroll
        for (int j = threadIdx.x; j < 512; j += 256) {
            float4 wv = __ldg(wf4 + j), xv = __ldg(xf4 + j);
            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        __shared__ float sm[8];
        if (lane == 0) sm[wid] = a;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
            scalar_gate[t] = 1.0f / (1.0f + expf(-s));
        }
    }
}

// Multi-token weight-reuse Shared Expert Gate+Up+Quant (T_SLICE tokens per CTA -> 4x less W_gate_up reads!)
// Exact same reduction order as k_shexp_batch_gate_up_quant_dp4a -> bitwise identical to T=1!
// Launch: grid = dim3(16, TB / T_SLICE), block = 256
template <int T_SLICE>
static __global__ void k_shexp_batch_gate_up_quant_ts(
    MatQ8_0 W_gate_up,
    const float*  __restrict__ w_shexp_gate,
    const float*  __restrict__ x_f32,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    int8_t* __restrict__ mid_qs,      // [T, 512]
    float*  __restrict__ mid_d,       // [T, 16]
    float*  __restrict__ scalar_gate  // [T]
) {
    const int blk_idx  = blockIdx.x;       // 0..15
    const int t0       = blockIdx.y * T_SLICE;
    const int wid      = threadIdx.x >> 5; // 0..7
    const int lane     = threadIdx.x & 31;
    const int b0       = lane >> 1;
    const int hb       = lane & 1;
    const int row_base = blk_idx * 32 + wid * 4;

    __shared__ float s_val[T_SLICE][32];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        const size_t gr = size_t(row) * 2;
        const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up.qs + gr * 2048);
        const half* wgd = W_gate_up.d + gr * 64;
        const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up.qs + (gr + 1) * 2048);
        const half* wud = W_gate_up.d + (gr + 1) * 64;

        float ag[T_SLICE], au[T_SLICE];
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) { ag[ti] = 0.0f; au[ti] = 0.0f; }

        #pragma unroll
        for (int b = b0; b < 64; b += 16) {
            const int vec_idx = (b << 1) | hb;
            int4 wgv = __ldg(wg4 + vec_idx);
            int4 wuv = __ldg(wu4 + vec_idx);
            float wgs = __half2float(__ldg(wgd + b));
            float wus = __half2float(__ldg(wud + b));
            #pragma unroll
            for (int ti = 0; ti < T_SLICE; ++ti) {
                const int t = t0 + ti;
                int4 xv  = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048) + vec_idx);
                float xd = __ldg(x_d + size_t(t) * 64 + b);
                int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
                sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
                int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
                su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
                ag[ti] = fmaf(wgs * xd, static_cast<float>(sg), ag[ti]);
                au[ti] = fmaf(wus * xd, static_cast<float>(su), au[ti]);
            }
        }
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            float g = warp_sum(ag[ti]);
            float u = warp_sum(au[ti]);
            if (lane == 0) s_val[ti][wid * 4 + r] = (g / (1.0f + expf(-g))) * u;
        }
    }
    __syncthreads();

    if (wid < T_SLICE) {
        const int t = t0 + wid;
        warp_quant_q8_1(s_val[wid][lane], mid_qs + size_t(t) * 512 + blk_idx * 32,
                        mid_d + size_t(t) * 16 + blk_idx, lane);
    }

    if (blk_idx == 0) {
        const float4* wf4 = reinterpret_cast<const float4*>(w_shexp_gate);
        float a[T_SLICE];
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) a[ti] = 0.0f;
        #pragma unroll
        for (int j = threadIdx.x; j < 512; j += 256) {
            float4 wv = __ldg(wf4 + j);
            #pragma unroll
            for (int ti = 0; ti < T_SLICE; ++ti) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + size_t(t0 + ti) * 2048) + j);
                a[ti] = fmaf(wv.x, xv.x, a[ti]); a[ti] = fmaf(wv.y, xv.y, a[ti]);
                a[ti] = fmaf(wv.z, xv.z, a[ti]); a[ti] = fmaf(wv.w, xv.w, a[ti]);
            }
        }
        __shared__ float sm[T_SLICE][8];
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            float v = warp_sum(a[ti]);
            if (lane == 0) sm[ti][wid] = v;
        }
        __syncthreads();
        if (threadIdx.x < T_SLICE) {
            int ti = threadIdx.x;
            float s = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3]
                    + sm[ti][4] + sm[ti][5] + sm[ti][6] + sm[ti][7];
            scalar_gate[t0 + ti] = 1.0f / (1.0f + expf(-s));
        }
    }
}

// High-occupancy L2-tiled Shared Expert Down (256 CTAs at T=8, 4 rows/warp, T_SLICE tokens/CTA!)
// Launch: grid = dim3(2048 / 16, TB / T_SLICE), block = 128
template <int T_SLICE>
static __global__ void k_shexp_batch_down_exact(
    MatQ8_0 W_down,
    const int8_t* __restrict__ mid_qs,
    const float*  __restrict__ mid_d,
    const float*  __restrict__ scalar_gate,
    float* __restrict__ out_f32
) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 16 + wid * 4;
    const int t0       = blockIdx.y * T_SLICE;
    const int b        = lane >> 1;
    const int hb       = lane & 1;
    const int vec_idx  = (b << 1) | hb;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        int4 wv = __ldg(reinterpret_cast<const int4*>(W_down.qs + size_t(row) * 512) + vec_idx);
        float w_scale = __half2float(__ldg(W_down.d + size_t(row) * 16 + b));

        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            int t = t0 + ti;
            int4 xv = __ldg(reinterpret_cast<const int4*>(mid_qs + size_t(t) * 512) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0); isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);  isum = __dp4a(wv.w, xv.w, isum);
            float s = warp_sum(w_scale * __ldg(mid_d + size_t(t) * 16 + b) * static_cast<float>(isum));
            if (lane == 0) out_f32[size_t(t) * 2048 + row] = s * __ldg(scalar_gate + t);
        }
    }
}

// 7) Fused MoE Gate+Up+SiLU + Direct Q8_1 Quantization (32 rows/CTA = 1 exact Q8_1 block!)
// Eliminates 40 k_quant_moe_pairs_to_q8 launches + 40 global pair_hid_f32 roundtrips!
// Launch: grid = dim3(512 / 32, max_u) = dim3(16, max_u), block = 256 (8 warps x 4 rows/warp = 32 rows!)
static __global__ void k_moe_batch_gate_up_quant_dp4a(
    MatQ8_0 W_gate_up_local,
    const int8_t*  __restrict__ x_qs,
    const float*   __restrict__ x_d,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ pair_qs,   // [512, 512]
    float*  __restrict__ pair_d     // [512, 16]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;

    const int le    = uniq_e[u];
    const int p0    = uniq_off[u];
    const int p_end = uniq_off[u + 1];
    const int cnt   = p_end - p0;

    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int b0   = lane >> 1;
    const int hb   = lane & 1;
    const int blk_idx  = blockIdx.x;   // 0..15 (which 32-elem Q8_1 block of the 512 hidden dim!)
    const int row_base = blk_idx * 32 + wid * 4;
    const size_t exp_row_base = size_t(le) * 1024;

    __shared__ float s_val[4][32];

    if (cnt == 1) {
        const int t = pair_tok[p0];
        const int4* x4 = reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048);
        const float* xd_ptr = x_d + size_t(t) * 64;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const size_t gr = exp_row_base + size_t(row) * 2;
            const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048);
            const half* wgd = W_gate_up_local.d + gr * 64;
            const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + (gr + 1) * 2048);
            const half* wud = W_gate_up_local.d + (gr + 1) * 64;
            float ag = 0.0f, au = 0.0f;
            #pragma unroll
            for (int b = b0; b < 64; b += 16) {
                const int vec_idx = (b << 1) | hb;
                int4 wgv = __ldcs(wg4 + vec_idx);
                int4 wuv = __ldcs(wu4 + vec_idx);
                int4 xv  = __ldg(x4 + vec_idx);
                float xd = __ldg(xd_ptr + b);
                int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
                sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
                int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
                su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
                ag = fmaf(__half2float(__ldg(wgd + b)) * xd, static_cast<float>(sg), ag);
                au = fmaf(__half2float(__ldg(wud + b)) * xd, static_cast<float>(su), au);
            }
            float g = warp_sum(ag);
            float uv = warp_sum(au);
            if (lane == 0) s_val[0][wid * 4 + r] = (g / (1.0f + expf(-g))) * uv;
        }
        __syncthreads();
        if (wid == 0) {
            warp_quant_q8_1(s_val[0][lane], pair_qs + size_t(p0) * 512 + blk_idx * 32,
                            pair_d + size_t(p0) * 16 + blk_idx, lane);
        }
        return;
    }

    if (cnt == 2) {
        const int t0 = pair_tok[p0], t1 = pair_tok[p0 + 1];
        const int4* x4_0 = reinterpret_cast<const int4*>(x_qs + size_t(t0) * 2048);
        const int4* x4_1 = reinterpret_cast<const int4*>(x_qs + size_t(t1) * 2048);
        const float* xd0 = x_d + size_t(t0) * 64;
        const float* xd1 = x_d + size_t(t1) * 64;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const size_t gr = exp_row_base + size_t(row) * 2;
            const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048);
            const half* wgd = W_gate_up_local.d + gr * 64;
            const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + (gr + 1) * 2048);
            const half* wud = W_gate_up_local.d + (gr + 1) * 64;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll
            for (int b = b0; b < 64; b += 16) {
                const int vec_idx = (b << 1) | hb;
                int4 wgv = __ldcs(wg4 + vec_idx);
                int4 wuv = __ldcs(wu4 + vec_idx);
                float dg = __half2float(__ldg(wgd + b));
                float du = __half2float(__ldg(wud + b));
                int4 xv0 = __ldg(x4_0 + vec_idx);
                float d0 = __ldg(xd0 + b);
                int sg0 = __dp4a(wgv.x, xv0.x, 0); sg0 = __dp4a(wgv.y, xv0.y, sg0);
                sg0 = __dp4a(wgv.z, xv0.z, sg0);   sg0 = __dp4a(wgv.w, xv0.w, sg0);
                int su0 = __dp4a(wuv.x, xv0.x, 0); su0 = __dp4a(wuv.y, xv0.y, su0);
                su0 = __dp4a(wuv.z, xv0.z, su0);   su0 = __dp4a(wuv.w, xv0.w, su0);
                ag0 = fmaf(dg * d0, static_cast<float>(sg0), ag0);
                au0 = fmaf(du * d0, static_cast<float>(su0), au0);

                int4 xv1 = __ldg(x4_1 + vec_idx);
                float d1 = __ldg(xd1 + b);
                int sg1 = __dp4a(wgv.x, xv1.x, 0); sg1 = __dp4a(wgv.y, xv1.y, sg1);
                sg1 = __dp4a(wgv.z, xv1.z, sg1);   sg1 = __dp4a(wgv.w, xv1.w, sg1);
                int su1 = __dp4a(wuv.x, xv1.x, 0); su1 = __dp4a(wuv.y, xv1.y, su1);
                su1 = __dp4a(wuv.z, xv1.z, su1);   su1 = __dp4a(wuv.w, xv1.w, su1);
                ag1 = fmaf(dg * d1, static_cast<float>(sg1), ag1);
                au1 = fmaf(du * d1, static_cast<float>(su1), au1);
            }
            float g0 = warp_sum(ag0), u0 = warp_sum(au0);
            float g1 = warp_sum(ag1), u1 = warp_sum(au1);
            if (lane == 0) {
                s_val[0][wid * 4 + r] = (g0 / (1.0f + expf(-g0))) * u0;
                s_val[1][wid * 4 + r] = (g1 / (1.0f + expf(-g1))) * u1;
            }
        }
        __syncthreads();
        if (wid < 2) {
            int p = p0 + wid;
            warp_quant_q8_1(s_val[wid][lane], pair_qs + size_t(p) * 512 + blk_idx * 32,
                            pair_d + size_t(p) * 16 + blk_idx, lane);
        }
        return;
    }

    for (int base = p0; base < p_end; base += 4) {
        const int nb = min(4, p_end - base);
        int toks[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) toks[i] = (i < nb) ? pair_tok[base + i] : pair_tok[base];

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const size_t gr = exp_row_base + size_t(row) * 2;
            const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048);
            const half* wgd = W_gate_up_local.d + gr * 64;
            const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up_local.qs + (gr + 1) * 2048);
            const half* wud = W_gate_up_local.d + (gr + 1) * 64;
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int b = b0; b < 64; b += 16) {
                const int vec_idx = (b << 1) | hb;
                int4 wgv = __ldcs(wg4 + vec_idx);
                int4 wuv = __ldcs(wu4 + vec_idx);
                float dg = __half2float(__ldg(wgd + b));
                float du = __half2float(__ldg(wud + b));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < nb) {
                        int t = toks[i];
                        int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048) + vec_idx);
                        float xd = __ldg(x_d + size_t(t) * 64 + b);
                        int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
                        sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
                        int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
                        su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
                        ag[i] = fmaf(dg * xd, static_cast<float>(sg), ag[i]);
                        au[i] = fmaf(du * xd, static_cast<float>(su), au[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < nb) {
                    float g = warp_sum(ag[i]);
                    float uv = warp_sum(au[i]);
                    if (lane == 0) s_val[i][wid * 4 + r] = (g / (1.0f + expf(-g))) * uv;
                }
            }
        }
        __syncthreads();
        if (wid < nb) {
            int p = base + wid;
            warp_quant_q8_1(s_val[wid][lane], pair_qs + size_t(p) * 512 + blk_idx * 32,
                            pair_d + size_t(p) * 16 + blk_idx, lane);
        }
        __syncthreads();
    }
}

// =============================================================================
// Silicon-Max SM86 Kernels (SplitK=8 HC_DOWN, PHB Pull-to-L2, 4*T Stream HC Combine, Exact LM-Head)
// =============================================================================

// Split-K=8 Exact-TB HC Down [N=256/260, K=8192]: 8 warps/CTA x 2 K-steps -> -0.137 ms across 80L!
// Launch: grid = N, block = 256
template <int TB>
static __global__ void k_hc_down_batch_splitk8_exact(
    MatQ8_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float* __restrict__ y,
    int N
) {
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int b_start = wid * 32 + (lane >> 1);
    const int hb      = lane & 1;

    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * 8192);
    const half* wd = W.d + size_t(row) * 256;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int b = b_start + step * 16;
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        float ws = __half2float(__ldg(wd + b));
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 8192) + vec_idx);
            int isum = __dp4a(wv.x, xv.x, 0); isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);  isum = __dp4a(wv.w, xv.w, isum);
            acc[ti] = fmaf(ws * __ldg(x_d + size_t(ti) * 256 + b), static_cast<float>(isum), acc[ti]);
        }
    }

    __shared__ float sm[TB][8];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) sm[ti][wid] = s;
    }
    __syncthreads();

    if (threadIdx.x < TB) {
        int ti = threadIdx.x;
        y[size_t(ti) * N + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3]
                                + sm[ti][4] + sm[ti][5] + sm[ti][6] + sm[ti][7];
    }
}

// Single-kernel PHB FP16 Push + Doorbell + Wait + 1x __ldcv Pull-Reduce into local_partial (hot in L2!)
// Enables 4x-parallel k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256>>> with ZERO extra PCIe reads!
// Launch: grid = 1, block = 256 (for T <= 8 Attn AllReduce)
static __global__ void k_phb_push_and_wait_reduce_f16(
    float* __restrict__ local_partial, // [T, 2048] (in: local partial, out: half(local)+half(peer)!)
    half*  __restrict__ mapped_buf_h,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const int nvec8 = (T * 2048) >> 3;

    float4* loc4 = reinterpret_cast<float4*>(local_partial);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += blockDim.x) {
        my_stage[i] = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *step_ptr = step;
    }
    __syncthreads();

    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems);
    for (int i = tid; i < nvec8; i += blockDim.x) {
        uint4 pv = __ldcv(peer_stage + i);
        float4 pa, pb, la, lb;
        unpack_h2x4_to_f32x8(pv, pa, pb);
        uint4 lv_h = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
        unpack_h2x4_to_f32x8(lv_h, la, lb);
        loc4[i * 2 + 0] = make_float4(la.x + pa.x, la.y + pa.y, la.z + pa.z, la.w + pa.w);
        loc4[i * 2 + 1] = make_float4(lb.x + pb.x, lb.y + pb.y, lb.z + pb.z, lb.w + pb.w);
    }
}

// Single-kernel PHB Doorbell Wait + 1x __ldcv Pull-Reduce + SharedExpert Add into local_partial (hot in L2!)
// Replaces k_phb_doorbell_wait_only<<<1, 1>>> for T <= 8 MoE AllReduce (0 extra launches, 1x PCIe read!)
// Launch: grid = 1, block = 512
static __global__ void k_phb_doorbell_wait_reduce_f16(
    float* __restrict__ local_partial,       // [T, 2048] (in: local moe, out: half(loc)+half(peer)+shared!)
    const float* __restrict__ shared_out,    // [T, 2048] or nullptr
    const half*  __restrict__ mapped_buf_h,
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    if (tid == 0) {
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {}
    }
    __syncthreads();

    const int nvec8 = (T * 2048) >> 3;
    float4* loc4 = reinterpret_cast<float4*>(local_partial);
    const float4* s4 = shared_out ? reinterpret_cast<const float4*>(shared_out) : nullptr;
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += blockDim.x) {
        uint4 pv = __ldcv(peer_stage + i);
        float4 pa, pb, la, lb;
        unpack_h2x4_to_f32x8(pv, pa, pb);
        uint4 lv_h = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
        unpack_h2x4_to_f32x8(lv_h, la, lb);
        float4 ba = make_float4(la.x + pa.x, la.y + pa.y, la.z + pa.z, la.w + pa.w);
        float4 bb = make_float4(lb.x + pb.x, lb.y + pb.y, lb.z + pb.z, lb.w + pb.w);
        if (s4) {
            float4 sa = s4[i * 2 + 0], sb = s4[i * 2 + 1];
            ba.x += sa.x; ba.y += sa.y; ba.z += sa.z; ba.w += sa.w;
            bb.x += sb.x; bb.y += sb.y; bb.z += sb.z; bb.w += sb.w;
        }
        loc4[i * 2 + 0] = ba;
        loc4[i * 2 + 1] = bb;
    }
}

// 4x-Parallel Stream-Level HC Combine + Optional cvec + Next-Layer RMSNorm & Q8_1 Quant!
// 100% register-resident across combine -> cvec -> RMSNorm -> Q8_1 quant (ZERO s_add, ZERO L1 reload!).
// Proven -0.745 ms across 80L on SM86 vs <<<T, 256>>>!
// Launch: grid = dim3(4, T), block = 256 (blockIdx.x = stream c 0..3, blockIdx.y = token t 0..T-1)
static __global__ void k_hc_combine_and_norm_stream_batch(
    const float* __restrict__ a_buf,       // [T, 2048] (in L2!)
    const float* __restrict__ b_buf,       // [T, 2048] or nullptr
    float*       __restrict__ res_hc,      // [T, 4, 2048]
    const float* __restrict__ hc_lo_inj,   // [T, 260]
    const float* __restrict__ cvec_dir,    // [2048] or nullptr
    float        cvec_scale,
    const float* __restrict__ next_w_norm, // [8192] or nullptr
    float*       __restrict__ next_hc_xn,  // [T, 8192]
    int8_t*      __restrict__ next_hc_xn_qs,// [T, 8192]
    float*       __restrict__ next_hc_xn_d,// [T, 256]
    float        eps
) {
    const int c    = blockIdx.x; // 0..3
    const int t    = blockIdx.y; // 0..T-1
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float wc = 2.0f / (1.0f + expf(-hc_lo_inj[size_t(t) * 260 + 256 + c] * 0.25f));
    const float* a_t = a_buf + size_t(t) * 2048;
    const float* b_t = b_buf ? (b_buf + size_t(t) * 2048) : nullptr;
    float* hc        = res_hc + size_t(t) * 8192 + c * 2048;

    float vals[8];
    float ss = 0.0f;
    float c_dot = 0.0f, c_vv = 0.0f;

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int i = (p * 8 + wid) * 32 + lane;
        float add_v = __ldg(a_t + i);
        if (b_t) add_v += __ldg(b_t + i);
        float v = fmaf(wc, add_v, hc[i]);
        vals[p] = v;
        if (cvec_dir) {
            float cv = __ldg(cvec_dir + i);
            c_dot = fmaf(v, cv, c_dot);
            c_vv  = fmaf(cv, cv, c_vv);
        } else {
            ss = fmaf(v, v, ss);
        }
    }

    __shared__ float sm0[8], sm1[8];
    __shared__ float s_scalar;

    if (cvec_dir) {
        c_dot = warp_sum(c_dot);
        c_vv  = warp_sum(c_vv);
        if (lane == 0) { sm0[wid] = c_dot; sm1[wid] = c_vv; }
        __syncthreads();
        if (tid == 0) {
            float td = 0.0f, tv = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { td += sm0[k]; tv += sm1[k]; }
            s_scalar = (tv > 1e-12f) ? (cvec_scale * td / tv) : 0.0f;
        }
        __syncthreads();
        float a = s_scalar;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int i = (p * 8 + wid) * 32 + lane;
            float v = vals[p] - a * __ldg(cvec_dir + i);
            vals[p] = v;
            hc[i] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int i = (p * 8 + wid) * 32 + lane;
            hc[i] = vals[p];
        }
    }

    if (next_w_norm != nullptr) {
        ss = warp_sum(ss);
        if (lane == 0) sm0[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) tot += sm0[k];
            s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_r = s_scalar;
        const float* wn   = next_w_norm + c * 2048;
        float*  oc        = next_hc_xn + size_t(t) * 8192 + c * 2048;
        int8_t* qdst      = next_hc_xn_qs + size_t(t) * 8192 + c * 2048;
        float*  ddst      = next_hc_xn_d  + size_t(t) * 256  + c * 64;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int blk = p * 8 + wid;
            int i   = blk * 32 + lane;
            float y = vals[p] * inv_r * __ldg(wn + i);
            oc[i] = y;
            warp_quant_q8_1(y, qdst + blk * 32, ddst + blk, lane);
        }
    }
}

// Compile-time exact-TB LM-Head + Argmax Stage 1 (optional zero-logits-write for greedy verify!)
// Launch: grid = (N_local + 7) / 8, block = 256
template <int TB, bool WRITE_LOGITS>
static __global__ void k_lmhead_q8_dp4a_argmax_exact(
    MatQ8_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float*   __restrict__ logits,
    float*   __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    int N_local,
    int row_offset
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    const int b0   = lane >> 1;
    const int hb   = lane & 1;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = -1e30f;

    if (row < N_local) {
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;
        const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * 2048);
        const half* wd = W.d + size_t(row) * 64;
        #pragma unroll
        for (int b = b0; b < 64; b += 16) {
            const int vec_idx = (b << 1) | hb;
            int4 wv = __ldcs(w4 + vec_idx);
            float ws = __half2float(__ldg(wd + b));
            #pragma unroll
            for (int ti = 0; ti < TB; ++ti) {
                int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048) + vec_idx);
                int isum = __dp4a(wv.x, xv.x, 0); isum = __dp4a(wv.y, xv.y, isum);
                isum = __dp4a(wv.z, xv.z, isum);  isum = __dp4a(wv.w, xv.w, isum);
                acc[ti] = fmaf(ws * __ldg(x_d + size_t(ti) * 64 + b), static_cast<float>(isum), acc[ti]);
            }
        }
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            acc[ti] = warp_sum(acc[ti]);
            if (WRITE_LOGITS && lane == 0) logits[size_t(ti) * N_local + row] = acc[ti];
        }
    }

    __shared__ float sv[TB][8];
    if (lane == 0) {
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) sv[ti][wid] = acc[ti];
    }
    __syncthreads();
    if (threadIdx.x < TB) {
        int ti = threadIdx.x;
        float best = sv[ti][0]; int bi = 0;
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            if (sv[ti][r] > best) { best = sv[ti][r]; bi = r; }
        }
        const int n_blk = (N_local + 7) >> 3;
        blk_val[size_t(ti) * n_blk + blockIdx.x] = best;
        blk_idx[size_t(ti) * n_blk + blockIdx.x] = row_offset + blockIdx.x * 8 + bi;
    }
}

// =============================================================================
// Break-500 Pass 2 Kernels (Q8_0 Router + Zero, 64x256 SHEXP F32 Direct, HC_UP TS)
// =============================================================================

// Q8_0 dp4a MoE Router [256, 2048] x [TB, 2048] + FREE parallel zero of zero_moe_out[TB, 2048]!
// Proven -0.161 ms across 40L vs FP16 router + 1-CTA TopK zero!
// Launch: grid = 256, block = 128 (4 warps split K=2048 into 4x512)
template <int TB>
static __global__ void k_gemm_q8_router_zero_exact(
    MatQ8_0 W,                         // [256, 2048]
    const int8_t* __restrict__ x_qs,   // [TB, 2048]
    const float*  __restrict__ x_d,    // [TB, 64]
    float* __restrict__ y,             // [TB, 256]
    float* __restrict__ zero_moe_out   // [TB, 2048] or nullptr
) {
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = wid * 16 + (lane >> 1);
    const int hb   = lane & 1;
    const int vec_idx = (b << 1) | hb;

    if (zero_moe_out != nullptr && threadIdx.x < TB * 2) {
        int t = threadIdx.x >> 1;
        int sub = threadIdx.x & 1;
        reinterpret_cast<float4*>(zero_moe_out + size_t(t) * 2048)[row * 2 + sub] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * 2048);
    int4 wv = __ldcs(w4 + vec_idx);
    float ws = __half2float(__ldg(W.d + size_t(row) * 64 + b));

    __shared__ float sm[TB][4];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048) + vec_idx);
        int isum = __dp4a(wv.x, xv.x, 0);
        isum = __dp4a(wv.y, xv.y, isum);
        isum = __dp4a(wv.z, xv.z, isum);
        isum = __dp4a(wv.w, xv.w, isum);
        float s = warp_sum(ws * __ldg(x_d + size_t(ti) * 64 + b) * static_cast<float>(isum));
        if (lane == 0) sm[ti][wid] = s;
    }
    __syncthreads();
    if (threadIdx.x < TB) {
        int ti = threadIdx.x;
        y[size_t(ti) * 256 + row] = sm[ti][0] + sm[ti][1] + sm[ti][2] + sm[ti][3];
    }
}

// 1x-W-Read Shared Expert Gate+Up+SiLU -> L2 mid_f32[TB, 512] + Parallel scalar_gate[TB]!
// Proven 0.641 -> 0.289 ms (-0.352 ms!) across 40L at T=8!
// Launch: grid = 64, block = 256 (8 rows/CTA = 1 row/warp, reads W_gate_up ONCE across all TB tokens!)
template <int TB>
static __global__ void k_shexp_gu_f32_exact(
    MatQ8_0 W_gate_up,
    const float*  __restrict__ w_shexp_gate,
    const float*  __restrict__ x_f32,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float* __restrict__ mid_f32,      // [TB, 512]
    float* __restrict__ scalar_gate   // [TB]
) {
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int b0   = lane >> 1;
    const int hb   = lane & 1;
    const int row  = blockIdx.x * 8 + wid;

    const size_t gr = size_t(row) * 2;
    const int4* wg4 = reinterpret_cast<const int4*>(W_gate_up.qs + gr * 2048);
    const half* wgd = W_gate_up.d + gr * 64;
    const int4* wu4 = reinterpret_cast<const int4*>(W_gate_up.qs + (gr + 1) * 2048);
    const half* wud = W_gate_up.d + (gr + 1) * 64;

    float ag[TB], au[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) { ag[ti] = 0.0f; au[ti] = 0.0f; }

    #pragma unroll
    for (int b = b0; b < 64; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wgv = __ldcs(wg4 + vec_idx);
        int4 wuv = __ldcs(wu4 + vec_idx);
        float wgs = __half2float(__ldg(wgd + b));
        float wus = __half2float(__ldg(wud + b));
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            int4 xv  = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048) + vec_idx);
            float xd = __ldg(x_d + size_t(ti) * 64 + b);
            int sg = __dp4a(wgv.x, xv.x, 0); sg = __dp4a(wgv.y, xv.y, sg);
            sg = __dp4a(wgv.z, xv.z, sg);    sg = __dp4a(wgv.w, xv.w, sg);
            int su = __dp4a(wuv.x, xv.x, 0); su = __dp4a(wuv.y, xv.y, su);
            su = __dp4a(wuv.z, xv.z, su);    su = __dp4a(wuv.w, xv.w, su);
            ag[ti] = fmaf(wgs * xd, static_cast<float>(sg), ag[ti]);
            au[ti] = fmaf(wus * xd, static_cast<float>(su), au[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float g = warp_sum(ag[ti]);
        float u = warp_sum(au[ti]);
        if (lane == 0) mid_f32[size_t(ti) * 512 + row] = (g / (1.0f + expf(-g))) * u;
    }

    if (blockIdx.x < TB) {
        const int t = blockIdx.x;
        const float4* wf4 = reinterpret_cast<const float4*>(w_shexp_gate);
        const float4* xf4 = reinterpret_cast<const float4*>(x_f32 + size_t(t) * 2048);
        float a = 0.0f;
        #pragma unroll
        for (int j = threadIdx.x; j < 512; j += 256) {
            float4 wv = __ldg(wf4 + j), xv = __ldg(xf4 + j);
            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        __shared__ float sm[8];
        if (lane == 0) sm[wid] = a;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
            scalar_gate[t] = 1.0f / (1.0f + expf(-s));
        }
    }
}

// Direct F32-Activation Shared Expert Down (0 intermediate Q8_1 loss, ws factored out!)
// Launch: grid = 128, block = 128 (4 warps x 4 rows/warp = 16 rows/CTA -> 2048 rows)
template <int TB>
static __global__ void k_shexp_down_direct_f32_exact(
    MatQ8_0 W_down,
    const float* __restrict__ mid_f32,     // [TB, 512]
    const float* __restrict__ scalar_gate, // [TB]
    float* __restrict__ out_f32            // [TB, 2048]
) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 16 + wid * 4;
    const int b        = lane >> 1;
    const int hb       = lane & 1;
    const int vec_idx  = (b << 1) | hb;
    const int col0     = b * 32 + hb * 16;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        int4 wv = __ldcs(reinterpret_cast<const int4*>(W_down.qs + size_t(row) * 512) + vec_idx);
        float ws = __half2float(__ldg(W_down.d + size_t(row) * 16 + b));
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf0 = float(wb[0]),  wf1 = float(wb[1]),  wf2 = float(wb[2]),  wf3 = float(wb[3]);
        float wf4 = float(wb[4]),  wf5 = float(wb[5]),  wf6 = float(wb[6]),  wf7 = float(wb[7]);
        float wf8 = float(wb[8]),  wf9 = float(wb[9]),  wf10= float(wb[10]), wf11= float(wb[11]);
        float wf12= float(wb[12]), wf13= float(wb[13]), wf14= float(wb[14]), wf15= float(wb[15]);

        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            const float4* m4 = reinterpret_cast<const float4*>(mid_f32 + size_t(ti) * 512 + col0);
            float4 m0 = __ldg(m4 + 0), m1 = __ldg(m4 + 1), m2 = __ldg(m4 + 2), m3 = __ldg(m4 + 3);
            float acc = fmaf(wf0,  m0.x, fmaf(wf1,  m0.y, fmaf(wf2,  m0.z, wf3  * m0.w)));
            acc = fmaf(wf4,  m1.x, fmaf(wf5,  m1.y, fmaf(wf6,  m1.z, fmaf(wf7,  m1.w, acc))));
            acc = fmaf(wf8,  m2.x, fmaf(wf9,  m2.y, fmaf(wf10, m2.z, fmaf(wf11, m2.w, acc))));
            acc = fmaf(wf12, m3.x, fmaf(wf13, m3.y, fmaf(wf14, m3.z, fmaf(wf15, m3.w, acc))));
            float s = warp_sum(acc * ws);
            if (lane == 0) out_f32[size_t(ti) * 2048 + row] = s * __ldg(scalar_gate + ti);
        }
    }
}

// Weight-Reuse Tuned HC Up + Mix + Q8_1 Quant (T_SLICE=4 at T=8 -> 128 CTAs, 2x less W_up_t reads, -0.098 ms!)
// Launch: grid = dim3(64, TB / T_SLICE), block = 256
template <int T_SLICE>
static __global__ void k_hc_up_mix_quant_ts(
    MatQ8_0 W_up_t,
    const float* __restrict__ hc_lo,
    int lo_stride,
    const float* __restrict__ hc_xn,
    float*  __restrict__ cur_out,
    int8_t* __restrict__ cur_qs,
    float*  __restrict__ cur_d
) {
    __shared__ __align__(16) int8_t s_lo_qs[T_SLICE][256];
    __shared__ float s_lo_d[T_SLICE][8];
    __shared__ float s_cur[T_SLICE][32];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int t0   = blockIdx.y * T_SLICE;

    const int idx256 = wid * 32 + lane;
    #pragma unroll
    for (int ti = 0; ti < T_SLICE; ++ti) {
        float v = hc_lo[size_t(t0 + ti) * lo_stride + idx256] * 0.25f;
        float sv = v / (1.0f + expf(-v));
        warp_quant_q8_1(sv, s_lo_qs[ti] + wid * 32, &s_lo_d[ti][wid], lane);
    }
    __syncthreads();

    const int hw     = tid >> 4;
    const int hl     = tid & 15;
    const int b      = hl >> 1;
    const int d_base = blockIdx.x * 32;

    int4 xv[T_SLICE];
    float xd[T_SLICE];
    #pragma unroll
    for (int ti = 0; ti < T_SLICE; ++ti) {
        xv[ti] = reinterpret_cast<const int4*>(s_lo_qs[ti])[hl];
        xd[ti] = s_lo_d[ti][b];
    }

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int d_off = rep * 16 + hw;
        const int d     = d_base + d_off;
        const size_t row0 = size_t(d) * 4;
        const int4* w4_base = reinterpret_cast<const int4*>(W_up_t.qs + row0 * 256);
        int4 wv0 = __ldg(w4_base + 0 * 16 + hl);
        int4 wv1 = __ldg(w4_base + 1 * 16 + hl);
        int4 wv2 = __ldg(w4_base + 2 * 16 + hl);
        int4 wv3 = __ldg(w4_base + 3 * 16 + hl);
        float wd0 = __half2float(__ldg(W_up_t.d + (row0 + 0) * 8 + b));
        float wd1 = __half2float(__ldg(W_up_t.d + (row0 + 1) * 8 + b));
        float wd2 = __half2float(__ldg(W_up_t.d + (row0 + 2) * 8 + b));
        float wd3 = __half2float(__ldg(W_up_t.d + (row0 + 3) * 8 + b));

        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            int s0 = __dp4a(wv0.x, xv[ti].x, 0); s0 = __dp4a(wv0.y, xv[ti].y, s0); s0 = __dp4a(wv0.z, xv[ti].z, s0); s0 = __dp4a(wv0.w, xv[ti].w, s0);
            int s1 = __dp4a(wv1.x, xv[ti].x, 0); s1 = __dp4a(wv1.y, xv[ti].y, s1); s1 = __dp4a(wv1.z, xv[ti].z, s1); s1 = __dp4a(wv1.w, xv[ti].w, s1);
            int s2 = __dp4a(wv2.x, xv[ti].x, 0); s2 = __dp4a(wv2.y, xv[ti].y, s2); s2 = __dp4a(wv2.z, xv[ti].z, s2); s2 = __dp4a(wv2.w, xv[ti].w, s2);
            int s3 = __dp4a(wv3.x, xv[ti].x, 0); s3 = __dp4a(wv3.y, xv[ti].y, s3); s3 = __dp4a(wv3.z, xv[ti].z, s3); s3 = __dp4a(wv3.w, xv[ti].w, s3);
            float a0 = wd0 * xd[ti] * static_cast<float>(s0);
            float a1 = wd1 * xd[ti] * static_cast<float>(s1);
            float a2 = wd2 * xd[ti] * static_cast<float>(s2);
            float a3 = wd3 * xd[ti] * static_cast<float>(s3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off, 16);
                a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off, 16);
                a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off, 16);
                a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off, 16);
            }
            if (hl == 0) {
                const float* xn = hc_xn + size_t(t0 + ti) * 8192;
                float ms = 0.0f;
                ms = fmaf(__ldg(xn + 0 * 2048 + d), 1.0f / (1.0f + expf(-a0)), ms);
                ms = fmaf(__ldg(xn + 1 * 2048 + d), 1.0f / (1.0f + expf(-a1)), ms);
                ms = fmaf(__ldg(xn + 2 * 2048 + d), 1.0f / (1.0f + expf(-a2)), ms);
                ms = fmaf(__ldg(xn + 3 * 2048 + d), 1.0f / (1.0f + expf(-a3)), ms);
                s_cur[ti][d_off] = ms * 0.25f;
            }
        }
    }
    __syncthreads();
    if (wid < T_SLICE) {
        const int t = t0 + wid;
        float v = s_cur[wid][lane];
        cur_out[size_t(t) * 2048 + d_base + lane] = v;
        warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, lane);
    }
}

} // namespace q4
