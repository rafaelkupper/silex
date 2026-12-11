#pragma once

#include "comm_pcie.cuh"
#include "kernels_layers.cuh"
#include "kernels_q8.cuh"
#include "quant_soa.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

static constexpr int kMaxVerifyT  = 64;
static constexpr int kMaxPrefillT = 2048;

// Contiguous host->device batched verify/prefill input packet (up to T=256 tokens)
struct alignas(16) BatchInputPacket {
    int32_t pos;     // starting sequence position of token 0
    int32_t T;       // number of tokens in this batch (1..256)
    int32_t pad[2];
    float   inv_temps[kMaxVerifyT];   // per-pos 1/T for CUDA-graphed stochastic verify
    int32_t draft_ids[kMaxVerifyT];   // per-pos draft token IDs (-1 if none) for CUDA-graphed verify
    float   emb[kMaxPrefillT * 2048]; // [T, 2048]
    float   ple[kMaxPrefillT * 2048]; // [T, 2048]
};

// =============================================================================
// 1. Batched Input Init, HC RMSNorm+Quant, and Weight-Reuse Q8_0 x Q8_1 GEMM
// =============================================================================

// Broadcast emb[T, 2048] -> res_hc[T, 4, 2048] AND quantize ple[T, 2048] -> ple_q8[T]
// Shared by 2-GPU BatchInputPacket, 1-GPU Batch1GPUPacket, and Ragged packets!
// Launch: grid = dim3(16, T), block = 128 (4 warps/CTA, 64 blocks of 32 elems per token)
template <typename PktT>
static __global__ void k_init_batch_input(
    const PktT* __restrict__ pkt,
    float*  __restrict__ res_hc,   // [T, 4, 2048]
    int8_t* __restrict__ ple_qs,   // [T, 2048]
    float*  __restrict__ ple_d     // [T, 64]
) {
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid; // 0..63
    const int idx  = blk * 32 + lane;      // 0..2047

    float e = pkt->emb[size_t(t) * 2048 + idx];
    float* dst = res_hc + size_t(t) * 8192;
    dst[0 * 2048 + idx] = e;
    dst[1 * 2048 + idx] = e;
    dst[2 * 2048 + idx] = e;
    dst[3 * 2048 + idx] = e;

    float p = pkt->ple[size_t(t) * 2048 + idx];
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
    int T,
    float*  __restrict__ cur_s = nullptr // optional [T, 64]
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
        if (cur_s != nullptr) {
            warp_quant_q8_1_with_sum(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, cur_s + size_t(t) * 64 + blockIdx.x, lane);
        } else {
            warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, lane);
        }
    }
}

// Fast Tensor-Core HC_Up epilogues for prefill (T >= 32):
// Step 1: SiLU(hc_lo[t, 0..255] * 0.25) -> Q8_1 [T, 256]
// Launch: grid = T, block = 256 (8 warps = 8 Q8_1 blocks of 32!)
static __global__ void k_hc_lo_silu_quant_tc(
    const float* __restrict__ hc_lo, // [T, lo_stride]
    int lo_stride,
    int8_t* __restrict__ lo_qs,      // [T, 256]
    float*  __restrict__ lo_d        // [T, 8]
) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    float v  = hc_lo[size_t(t) * lo_stride + tid] * 0.25f;
    float sv = v / (1.0f + expf(-v));
    warp_quant_q8_1(sv, lo_qs + size_t(t) * 256 + wid * 32, lo_d + size_t(t) * 8 + wid, lane);
}

// Step 3 (after k_gemm_q8_tc_m16n8k32<256> produces gates[T, 8192]):
// Mix 4 HC streams using sigmoid(gates) * 0.25 -> cur_out + Q8_1 quant + optional DFlash2 tap copy!
// Launch: grid = dim3(64, T), block = 32 (1 warp = 32 dims = 1 Q8_1 block!)
static __global__ void k_hc_mix_from_gates_quant_tc(
    const float* __restrict__ gates, // [T, 8192] (4 gates contiguous per dim d)
    const float* __restrict__ hc_xn, // [T, 4, 2048]
    float*  __restrict__ cur_out,    // [T, 2048]
    int8_t* __restrict__ cur_qs,     // [T, 2048]
    float*  __restrict__ cur_d,      // [T, 64]
    float*  __restrict__ tap_dst = nullptr,
    int tap_idx = 0,
    float*  __restrict__ cur_s = nullptr
) {
    const int blk  = blockIdx.x; // 0..63
    const int t    = blockIdx.y; // 0..T-1
    const int lane = threadIdx.x;// 0..31
    const int d    = blk * 32 + lane;

    const float4 g = reinterpret_cast<const float4*>(gates + size_t(t) * 8192)[d];
    const float* xn_t = hc_xn + size_t(t) * 8192;
    float mix_sum = 0.0f;
    mix_sum = fmaf(xn_t[0 * 2048 + d], 1.0f / (1.0f + expf(-g.x)), mix_sum);
    mix_sum = fmaf(xn_t[1 * 2048 + d], 1.0f / (1.0f + expf(-g.y)), mix_sum);
    mix_sum = fmaf(xn_t[2 * 2048 + d], 1.0f / (1.0f + expf(-g.z)), mix_sum);
    mix_sum = fmaf(xn_t[3 * 2048 + d], 1.0f / (1.0f + expf(-g.w)), mix_sum);
    float v = mix_sum * 0.25f;

    cur_out[size_t(t) * 2048 + d] = v;
    if (cur_s != nullptr) {
        warp_quant_q8_1_with_sum(v, cur_qs + size_t(t) * 2048 + blk * 32, cur_d + size_t(t) * 64 + blk,
                                 cur_s + size_t(t) * 64 + blk, lane);
    } else {
        warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + blk * 32, cur_d + size_t(t) * 64 + blk, lane);
    }
    if (tap_dst != nullptr) {
        tap_dst[(size_t(t) * 5 + tap_idx) * 2048 + d] = v;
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

// Non-mutating causal dilated conv1d across t = 0..T-1 (shared by TP=1 and TP=2)!
// Reads pos0 from device-resident packet -> 100% CUDA Graph capturable!
// Launch: grid = dim3(32, T), block = 256
template <typename PktT>
static __global__ void k_ple_dilated_conv_add_batch(
    float* __restrict__ res_hc,              // [T, 8192]
    const float* __restrict__ gated,         // [T, 8192]
    const float* __restrict__ normed,        // [T, 8192] (preserved for commit!)
    const float* __restrict__ ple_hist,      // [9, 8192] (read-only during verify!)
    const half*  __restrict__ ple_conv1d_f16,// [8192, 4]
    const PktT* __restrict__ pkt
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
template <typename PktT = BatchInputPacket>
static __global__ void k_ple_commit_hist(
    const float* __restrict__ normed, // [T, 8192]
    float* __restrict__ ple_hist,     // [9, 8192]
    const PktT* __restrict__ pkt,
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
// 3. Batched GDN (Templated TP=1 / TP=2: Non-Mutating Verify + Fast Exact Commit!)
// =============================================================================

// Non-mutating causal Conv1D + SiLU + L2 Norm on Q/K across t = 0..T-1!
// TP=1: grid = dim3(64, T), QKV=8192, In=12352; TP=2: grid = dim3(32, T), QKV=4096, In=6176.
// Launch: grid = dim3(64 / TP, T), block = 128
template <int TP = 2>
static __global__ void k_gdn_conv1d_silu_l2_batch(
    const float* __restrict__ gdn_in_out, // [T, 12352/TP]
    const float* __restrict__ conv_hist,  // [3, 8192/TP] (read-only during verify!)
    const float* __restrict__ conv_w,     // [8192/TP, 4]
    float* __restrict__ qkv_out,          // [T, 8192/TP]
    float eps
) {
    constexpr int kQkv    = 8192 / TP;
    constexpr int kIn     = 12352 / TP;
    constexpr int kQkHds  = 32 / TP;

    const int head = blockIdx.x;
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int ch   = head * 128 + i;

    auto read_in = [&](int dt) -> float {
        int tt = t - dt;
        if (tt >= 0) return gdn_in_out[size_t(tt) * kIn + ch];
        return conv_hist[(3 + tt) * kQkv + ch];
    };

    float h0 = read_in(3);
    float h1 = read_in(2);
    float h2 = read_in(1);
    float x  = gdn_in_out[size_t(t) * kIn + ch];

    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    float y = c / (1.0f + expf(-c));

    if (head < kQkHds) {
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

    qkv_out[size_t(t) * kQkv + ch] = y;
}

// Register-Resident Batched GDN Recurrence for Decode/Verify T = 1..kMaxVerifyT (64) (512B smem -> max SM occupancy!)
// Launch: grid = dim3(32 / TP, 16), block = dim3(32, 8)
template <int TP = 2>
static __global__ void k_gdn_recurrent_batch(
    const float* __restrict__ qkv_normed, // [T, 8192/TP]
    const float* __restrict__ gdn_in_out, // [T, 12352/TP]
    const float* __restrict__ ssm_a,      // [32/TP]
    const float* __restrict__ ssm_dt,     // [32/TP]
    float* __restrict__ state,            // [32/TP, 128, 128]
    float* __restrict__ out,              // [T, 4096/TP] (can be nullptr during commit!)
    int T,
    bool write_state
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
    const int lane = threadIdx.x;

    const float a_coeff = ssm_a[h_v];
    const float dt_bias = ssm_dt[h_v];
    constexpr float q_scale = 0.08838834764831845f;

    __shared__ float s_g[kMaxVerifyT];
    __shared__ float s_b[kMaxVerifyT];
    const int tid = threadIdx.y * 32 + lane;
    if (tid < T && tid < kMaxVerifyT) {
        float a_in = gdn_in_out[size_t(tid) * kIn + kAOff + h_v] + dt_bias;
        float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        s_g[tid]   = expf(a_coeff * sp);
        s_b[tid]   = 1.0f / (1.0f + expf(-gdn_in_out[size_t(tid) * kIn + kBOff + h_v]));
    }
    __syncthreads();

    float* s_row = state + (size_t(h_v) * 128 + col) * 128;
    float s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s_reg[r] = s_row[r * 32 + lane];

    for (int t = 0; t < T; ++t) {
        const float* q = qkv_normed + size_t(t) * kQkv + h_k * 128;
        const float* k = qkv_normed + size_t(t) * kQkv + kKOff + h_k * 128;
        const float* v = qkv_normed + size_t(t) * kQkv + kVOff + h_v * 128;

        const float g_val = s_g[t];
        const float b_val = s_b[t];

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
            if (lane == 0) out[size_t(t) * kOut + h_v * 128 + col] = o_col * q_scale;
        }
    }

    if (write_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_row[r * 32 + lane] = s_reg[r];
    }
}
// Shared-Memory-Tiled GDN Recurrence for Prefill T = 17..arbitrary T!
// Launch: grid = dim3(32 / TP, 16), block = dim3(32, 8)
template <int TP = 2>
static __global__ void k_gdn_recurrent_prefill_batch(
    const float* __restrict__ qkv_normed, // [T, 8192/TP]
    const float* __restrict__ gdn_in_out, // [T, 12352/TP]
    const float* __restrict__ ssm_a,      // [32/TP]
    const float* __restrict__ ssm_dt,     // [32/TP]
    float* __restrict__ state,            // [32/TP, 128, 128]
    float* __restrict__ out,              // [T, 4096/TP]
    int T,
    bool write_state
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
    const int lane = threadIdx.x;

    const float a_coeff = ssm_a[h_v];
    const float dt_bias = ssm_dt[h_v];
    constexpr float q_scale = 0.08838834764831845f;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    __shared__ float s_q[16][128];
    __shared__ float s_k[16][128];
    __shared__ float s_v[16][8];
    const int tid = threadIdx.y * 32 + lane;

    float* s_row = state + (size_t(h_v) * 128 + col) * 128;
    float s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s_reg[r] = s_row[r * 32 + lane];

    const int col0 = blockIdx.y * 8;
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tn = min(16, T - t0);
        if (tid < tn) {
            const int tt = t0 + tid;
            float a_in = gdn_in_out[size_t(tt) * kIn + kAOff + h_v] + dt_bias;
            float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            s_g[tid]   = expf(a_coeff * sp);
            s_b[tid]   = 1.0f / (1.0f + expf(-gdn_in_out[size_t(tt) * kIn + kBOff + h_v]));
        }
        for (int idx = tid; idx < tn * 32; idx += 256) {
            int j = idx >> 5;
            int c4 = idx & 31;
            const float* qsrc = qkv_normed + size_t(t0 + j) * kQkv + h_k * 128;
            const float* ksrc = qkv_normed + size_t(t0 + j) * kQkv + kKOff + h_k * 128;
            reinterpret_cast<float4*>(s_q[j])[c4] = __ldg(reinterpret_cast<const float4*>(qsrc) + c4);
            reinterpret_cast<float4*>(s_k[j])[c4] = __ldg(reinterpret_cast<const float4*>(ksrc) + c4);
        }
        if (tid < tn * 8) {
            int j = tid >> 3;
            int c = tid & 7;
            s_v[j][c] = __ldg(qkv_normed + size_t(t0 + j) * kQkv + kVOff + h_v * 128 + col0 + c);
        }
        __syncthreads();

        for (int j = 0; j < tn; ++j) {
            const int t = t0 + j;
            const float g_val = s_g[j];
            const float b_val = s_b[j];
            float k_reg[4], q_reg[4];
            float kv_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int i = r * 32 + lane;
                k_reg[r] = s_k[j][i];
                q_reg[r] = s_q[j][i];
                kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
            }
            float kv_col = __shfl_sync(0xFFFFFFFFu, warp_sum(kv_part), 0);
            float delta_col = (s_v[j][threadIdx.y] - g_val * kv_col) * b_val;
            float o_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_reg[r] = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
                if (out != nullptr) o_part = fmaf(s_reg[r], q_reg[r], o_part);
            }
            if (out != nullptr) {
                float o_col = warp_sum(o_part);
                if (lane == 0) out[size_t(t) * kOut + h_v * 128 + col] = o_col * q_scale;
            }
        }
        __syncthreads();
    }

    if (write_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_row[r * 32 + lane] = s_reg[r];
    }
}

// =============================================================================
// Chunkwise WY SM86 TF32 Tensor-Core GDN Prefill (C=32, V_TILE=32, 100% Register-Resident S!)
// Algebraically equivalent to k_gdn_recurrent_prefill_batch in exact arithmetic;
// operands are rounded to TF32 (10-bit mantissa, ~5e-4 rel) for mma.sync.aligned.m16n8k8.tf32
// while accumulators and recurrent state S remain FP32 (non-positive exponents, overflow-free).
// Launch: grid = dim3(32 / TP, 4), block = 128 (4 warps)
// =============================================================================
static __device__ __forceinline__ uint32_t gdn_f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float gdn_round_tf32(float x) {
    return __uint_as_float(gdn_f32_to_tf32(x));
}

static __device__ __forceinline__ void gdn_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

template <int TP = 2>
static __global__ __launch_bounds__(128, 2) void k_gdn_chunkwise_wy_prefill(
    const float* __restrict__ qkv_normed, // [T, 8192/TP]
    const float* __restrict__ gdn_in_out, // [T, 12352/TP]
    const float* __restrict__ ssm_a,      // [32/TP]
    const float* __restrict__ ssm_dt,     // [32/TP]
    float* __restrict__ state,            // [32/TP, 128, 128]
    float* __restrict__ out,              // [T, 4096/TP]
    int T,
    bool write_state
) {
    constexpr int kQkv  = 8192 / TP;
    constexpr int kIn   = 12352 / TP;
    constexpr int kOut  = 4096 / TP;
    constexpr int kKHds = 16 / TP;
    constexpr int kKOff = 2048 / TP;
    constexpr int kVOff = 4096 / TP;
    constexpr int kAOff = 12288 / TP;
    constexpr int kBOff = (12288 + 32) / TP;
    constexpr float q_scale = 0.08838834764831845f;

    const int h_v    = blockIdx.x;
    const int v_base = blockIdx.y * 32;
    const int h_k    = h_v & (kKHds - 1);

    const int tid  = threadIdx.x;       // 0..127
    const int wid  = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int gid  = lane >> 2;         // 0..7
    const int sub  = lane & 3;          // 0..3
    const int base = lane & ~3;

    // Warp partition of register-resident S_tile[32 V, 128 K]:
    const int wv = (wid >> 1) * 16;     // 0 or 16 (V-rows)
    const int wk = (wid & 1)  * 64;     // 0 or 64 (K-cols)
    // Warp 2x2 quadrant partition for 32x32 matrices:
    const int wr = (wid >> 1) * 16;     // 0 or 16
    const int wc = (wid & 1)  * 16;     // 0 or 16

    const float a_coeff = ssm_a[h_v];
    const float dt_bias = ssm_dt[h_v];

    // Static smem = 47,936 B (<= 48 KiB -> 2 CTAs/SM on RTX 3090's 100 KiB SMEM!)
    __shared__ float s_K[32][132];
    __shared__ float s_Buf[32][132];
    __shared__ float s_VU[32][36];
    __shared__ float s_Mat[32][36];
    __shared__ float s_O[32][36];
    __shared__ float s_logG[32];
    __shared__ float s_G[32];
    __shared__ float s_b[32];
    __shared__ float s_bG[32];

    // Load initial state S[v_base + wv : +16, wk : +64] into exact MMA D-layout registers!
    float s_acc[8][4];
    {
        const float* s_ptr = state + (size_t(h_v) * 128 + v_base + wv) * 128 + wk;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            s_acc[kt][0] = s_ptr[size_t(gid)     * 128 + kt * 8 + sub * 2 + 0];
            s_acc[kt][1] = s_ptr[size_t(gid)     * 128 + kt * 8 + sub * 2 + 1];
            s_acc[kt][2] = s_ptr[size_t(gid + 8) * 128 + kt * 8 + sub * 2 + 0];
            s_acc[kt][3] = s_ptr[size_t(gid + 8) * 128 + kt * 8 + sub * 2 + 1];
        }
    }

    const int src_lo = base + (sub >> 1);
    const int src_hi = src_lo + 2;
    const int take_odd = sub & 1;

    for (int t0 = 0; t0 < T; t0 += 32) {
        const int tn = min(32, T - t0);

        // 1. Compute log_G[0..31], G[0..31], b[0..31], bG[0..31] (warp 0 prefix scan!)
        if (wid == 0) {
            float lg = 0.0f;
            float bv = 0.0f;
            if (lane < tn) {
                const int tt = t0 + lane;
                float a_in = gdn_in_out[size_t(tt) * kIn + kAOff + h_v] + dt_bias;
                float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                lg = a_coeff * sp; // <= 0
                bv = 1.0f / (1.0f + expf(-gdn_in_out[size_t(tt) * kIn + kBOff + h_v]));
            }
            // Inclusive warp prefix sum of lg
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xFFFFFFFFu, lg, off);
                if (lane >= off) lg += up;
            }
            float gv = expf(lg);
            s_logG[lane] = lg;
            s_G[lane]    = gv;
            s_b[lane]    = bv;
            s_bG[lane]   = bv * gv;
        }

        // Load s_K[0..31][0..127] pre-rounded to TF32 once!
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int j  = idx >> 5;
            const int c4 = idx & 31;
            float4 kv = (j < tn)
                      ? __ldg(reinterpret_cast<const float4*>(qkv_normed + size_t(t0 + j) * kQkv + kKOff + h_k * 128) + c4)
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            kv.x = gdn_round_tf32(kv.x); kv.y = gdn_round_tf32(kv.y);
            kv.z = gdn_round_tf32(kv.z); kv.w = gdn_round_tf32(kv.w);
            reinterpret_cast<float4*>(s_K[j])[c4] = kv;
        }
        // Load V[0..31][0..31] into s_VU (scaled by s_b[j] after sync!)
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int j  = idx >> 3;
            const int c4 = idx & 7;
            float4 vv = (j < tn)
                      ? __ldg(reinterpret_cast<const float4*>(qkv_normed + size_t(t0 + j) * kQkv + kVOff + h_v * 128 + v_base) + c4)
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4*>(s_VU[j])[c4] = vv;
        }
        __syncthreads();

        // Scale s_VU[j][v] *= s_b[j] and pre-round to TF32 once!
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int j = idx >> 5;
            const int v = idx & 31;
            s_VU[j][v] = gdn_round_tf32(s_VU[j][v] * s_b[j]);
        }

        // 2. Compute strictly lower-triangular A[r, c] = b[r] * exp(logG[r] - logG[c]) * (K[r] . K[c]) into s_O!
        {
            float acc[2][4] = {};
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 8) {
                uint32_t a0 = __float_as_uint(s_K[wr + gid    ][k0 + sub    ]);
                uint32_t a1 = __float_as_uint(s_K[wr + gid + 8][k0 + sub    ]);
                uint32_t a2 = __float_as_uint(s_K[wr + gid    ][k0 + sub + 4]);
                uint32_t a3 = __float_as_uint(s_K[wr + gid + 8][k0 + sub + 4]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int n_row = wc + ni * 8 + gid;
                    uint32_t b0 = __float_as_uint(s_K[n_row][k0 + sub    ]);
                    uint32_t b1 = __float_as_uint(s_K[n_row][k0 + sub + 4]);
                    gdn_mma_m16n8k8_tf32(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = wr + gid;
            const int r1 = r0 + 8;
            const float br0 = s_b[r0], lg_r0 = s_logG[r0];
            const float br1 = s_b[r1], lg_r1 = s_logG[r1];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = wc + ni * 8 + sub * 2 + 0;
                const int c1 = c0 + 1;
                s_O[r0][c0] = (c0 < r0) ? (br0 * expf(lg_r0 - s_logG[c0]) * acc[ni][0]) : 0.0f;
                s_O[r0][c1] = (c1 < r0) ? (br0 * expf(lg_r0 - s_logG[c1]) * acc[ni][1]) : 0.0f;
                s_O[r1][c0] = (c0 < r1) ? (br1 * expf(lg_r1 - s_logG[c0]) * acc[ni][2]) : 0.0f;
                s_O[r1][c1] = (c1 < r1) ? (br1 * expf(lg_r1 - s_logG[c1]) * acc[ni][3]) : 0.0f;
            }
        }
        __syncthreads();

        // 3. Invert unit lower-triangular (I + A) -> M = (I + A)^{-1} in s_Mat!
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            s_Mat[r][c] = (r == c) ? 1.0f : 0.0f;
        }
        __syncthreads();
        if (wid == 0) {
            const int c = lane;
            for (int r = 1; r < 32; ++r) {
                if (c < r) {
                    float sum = -s_O[r][c];
                    for (int k = c + 1; k < r; ++k) {
                        sum = fmaf(-s_O[r][k], s_Mat[k][c], sum);
                    }
                    s_Mat[r][c] = sum;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // 4. U_0 = M @ (diag(b) V) -> hold in registers, then write to s_VU!
        {
            float u0[2][4] = {};
            #pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 8) {
                uint32_t a0 = gdn_f32_to_tf32(s_Mat[wr + gid    ][k0 + sub    ]);
                uint32_t a1 = gdn_f32_to_tf32(s_Mat[wr + gid + 8][k0 + sub    ]);
                uint32_t a2 = gdn_f32_to_tf32(s_Mat[wr + gid    ][k0 + sub + 4]);
                uint32_t a3 = gdn_f32_to_tf32(s_Mat[wr + gid + 8][k0 + sub + 4]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int v_col = wc + ni * 8 + gid;
                    uint32_t b0 = __float_as_uint(s_VU[k0 + sub    ][v_col]);
                    uint32_t b1 = __float_as_uint(s_VU[k0 + sub + 4][v_col]);
                    gdn_mma_m16n8k8_tf32(u0[ni][0], u0[ni][1], u0[ni][2], u0[ni][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
            const int r0 = wr + gid, r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = wc + ni * 8 + sub * 2 + 0;
                const int c1 = c0 + 1;
                s_VU[r0][c0] = u0[ni][0];
                s_VU[r0][c1] = u0[ni][1];
                s_VU[r1][c0] = u0[ni][2];
                s_VU[r1][c1] = u0[ni][3];
            }
        }
        // Scale columns of M by b[c]*G[c] and pre-round to TF32 once!
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            s_Mat[r][c] = gdn_round_tf32(s_Mat[r][c] * s_bG[c]);
        }
        __syncthreads();

        // 5. W[32, 128] = s_Mat[32, 32] @ s_K[32, 128] -> s_Buf[32][132] (pre-rounded to TF32!)
        {
            float w_acc[8][4] = {};
            #pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 8) {
                uint32_t a0 = __float_as_uint(s_Mat[wv + gid    ][k0 + sub    ]);
                uint32_t a1 = __float_as_uint(s_Mat[wv + gid + 8][k0 + sub    ]);
                uint32_t a2 = __float_as_uint(s_Mat[wv + gid    ][k0 + sub + 4]);
                uint32_t a3 = __float_as_uint(s_Mat[wv + gid + 8][k0 + sub + 4]);
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int k_col = wk + kt * 8 + gid;
                    uint32_t b0 = __float_as_uint(s_K[k0 + sub    ][k_col]);
                    uint32_t b1 = __float_as_uint(s_K[k0 + sub + 4][k_col]);
                    gdn_mma_m16n8k8_tf32(w_acc[kt][0], w_acc[kt][1], w_acc[kt][2], w_acc[kt][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = wv + gid, r1 = r0 + 8;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int c0 = wk + kt * 8 + sub * 2 + 0;
                const int c1 = c0 + 1;
                s_Buf[r0][c0] = gdn_round_tf32(w_acc[kt][0]);
                s_Buf[r0][c1] = gdn_round_tf32(w_acc[kt][1]);
                s_Buf[r1][c0] = gdn_round_tf32(w_acc[kt][2]);
                s_Buf[r1][c1] = gdn_round_tf32(w_acc[kt][3]);
            }
        }
        __syncthreads();

        // 6. U = U_0 - W @ S_0^T using register-resident s_acc[8][4]!
        {
            float p_acc[4][4] = {};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                float d0_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][0], src_lo);
                float d1_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][1], src_lo);
                float d2_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][2], src_lo);
                float d3_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][3], src_lo);
                float d0_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][0], src_hi);
                float d1_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][1], src_hi);
                float d2_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][2], src_hi);
                float d3_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][3], src_hi);
                uint32_t a0 = gdn_f32_to_tf32(take_odd ? d1_lo : d0_lo);
                uint32_t a1 = gdn_f32_to_tf32(take_odd ? d3_lo : d2_lo);
                uint32_t a2 = gdn_f32_to_tf32(take_odd ? d1_hi : d0_hi);
                uint32_t a3 = gdn_f32_to_tf32(take_odd ? d3_hi : d2_hi);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int tok = ni * 8 + gid;
                    uint32_t b0 = __float_as_uint(s_Buf[tok][wk + kt * 8 + sub    ]);
                    uint32_t b1 = __float_as_uint(s_Buf[tok][wk + kt * 8 + sub + 4]);
                    gdn_mma_m16n8k8_tf32(p_acc[ni][0], p_acc[ni][1], p_acc[ni][2], p_acc[ni][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            const int v0 = wv + gid, v1 = v0 + 8;
            if (wk == 0) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int t_0 = ni * 8 + sub * 2 + 0, t_1 = t_0 + 1;
                    s_O[t_0][v0] = p_acc[ni][0];
                    s_O[t_1][v0] = p_acc[ni][1];
                    s_O[t_0][v1] = p_acc[ni][2];
                    s_O[t_1][v1] = p_acc[ni][3];
                }
            }
            __syncthreads();
            if (wk != 0) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int t_0 = ni * 8 + sub * 2 + 0, t_1 = t_0 + 1;
                    s_VU[t_0][v0] = gdn_round_tf32(s_VU[t_0][v0] - (s_O[t_0][v0] + p_acc[ni][0]));
                    s_VU[t_1][v0] = gdn_round_tf32(s_VU[t_1][v0] - (s_O[t_1][v0] + p_acc[ni][1]));
                    s_VU[t_0][v1] = gdn_round_tf32(s_VU[t_0][v1] - (s_O[t_0][v1] + p_acc[ni][2]));
                    s_VU[t_1][v1] = gdn_round_tf32(s_VU[t_1][v1] - (s_O[t_1][v1] + p_acc[ni][3]));
                }
            }
        }
        __syncthreads();

        // 7-10. Compute Output O = q_scale * (diag(G) Q S_0^T + tril(exp(logG_t-logG_j) Q K^T) U)
        if (out != nullptr) {
            // 7. Load Q[0..31][0..127] into s_Buf (pre-rounded to TF32 once!)
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                const int j  = idx >> 5;
                const int c4 = idx & 31;
                float4 qv = (j < tn)
                          ? __ldg(reinterpret_cast<const float4*>(qkv_normed + size_t(t0 + j) * kQkv + h_k * 128) + c4)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                qv.x = gdn_round_tf32(qv.x); qv.y = gdn_round_tf32(qv.y);
                qv.z = gdn_round_tf32(qv.z); qv.w = gdn_round_tf32(qv.w);
                reinterpret_cast<float4*>(s_Buf[j])[c4] = qv;
            }
            __syncthreads();

            // 8. O_inter = (diag(G) Q) @ S_0^T -> s_O[t][v]
            {
                float q_acc[4][4] = {};
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    float d0_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][0], src_lo);
                    float d1_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][1], src_lo);
                    float d2_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][2], src_lo);
                    float d3_lo = __shfl_sync(0xFFFFFFFFu, s_acc[kt][3], src_lo);
                    float d0_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][0], src_hi);
                    float d1_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][1], src_hi);
                    float d2_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][2], src_hi);
                    float d3_hi = __shfl_sync(0xFFFFFFFFu, s_acc[kt][3], src_hi);
                    uint32_t a0 = gdn_f32_to_tf32(take_odd ? d1_lo : d0_lo);
                    uint32_t a1 = gdn_f32_to_tf32(take_odd ? d3_lo : d2_lo);
                    uint32_t a2 = gdn_f32_to_tf32(take_odd ? d1_hi : d0_hi);
                    uint32_t a3 = gdn_f32_to_tf32(take_odd ? d3_hi : d2_hi);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int tok = ni * 8 + gid;
                        uint32_t b0 = __float_as_uint(s_Buf[tok][wk + kt * 8 + sub    ]);
                        uint32_t b1 = __float_as_uint(s_Buf[tok][wk + kt * 8 + sub + 4]);
                        gdn_mma_m16n8k8_tf32(q_acc[ni][0], q_acc[ni][1], q_acc[ni][2], q_acc[ni][3],
                                             a0, a1, a2, a3, b0, b1);
                    }
                }
                const int v0 = wv + gid, v1 = v0 + 8;
                if (wk == 0) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int t_0 = ni * 8 + sub * 2 + 0, t_1 = t_0 + 1;
                        s_O[t_0][v0] = q_acc[ni][0];
                        s_O[t_1][v0] = q_acc[ni][1];
                        s_O[t_0][v1] = q_acc[ni][2];
                        s_O[t_1][v1] = q_acc[ni][3];
                    }
                }
                __syncthreads();
                if (wk != 0) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int t_0 = ni * 8 + sub * 2 + 0, t_1 = t_0 + 1;
                        const float g0 = s_G[t_0], g1 = s_G[t_1];
                        s_O[t_0][v0] = (s_O[t_0][v0] + q_acc[ni][0]) * g0;
                        s_O[t_1][v0] = (s_O[t_1][v0] + q_acc[ni][1]) * g1;
                        s_O[t_0][v1] = (s_O[t_0][v1] + q_acc[ni][2]) * g0;
                        s_O[t_1][v1] = (s_O[t_1][v1] + q_acc[ni][3]) * g1;
                    }
                }
            }

            // 9. L_qk[r, c] = (c <= r) ? exp(logG[r] - logG[c]) * (Q[r] . K[c]) : 0 -> s_Mat (TF32)!
            {
                float qk[2][4] = {};
                #pragma unroll
                for (int k0 = 0; k0 < 128; k0 += 8) {
                    uint32_t a0 = __float_as_uint(s_Buf[wr + gid    ][k0 + sub    ]);
                    uint32_t a1 = __float_as_uint(s_Buf[wr + gid + 8][k0 + sub    ]);
                    uint32_t a2 = __float_as_uint(s_Buf[wr + gid    ][k0 + sub + 4]);
                    uint32_t a3 = __float_as_uint(s_Buf[wr + gid + 8][k0 + sub + 4]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int n_row = wc + ni * 8 + gid;
                        uint32_t b0 = __float_as_uint(s_K[n_row][k0 + sub    ]);
                        uint32_t b1 = __float_as_uint(s_K[n_row][k0 + sub + 4]);
                        gdn_mma_m16n8k8_tf32(qk[ni][0], qk[ni][1], qk[ni][2], qk[ni][3],
                                             a0, a1, a2, a3, b0, b1);
                    }
                }
                const int r0 = wr + gid, r1 = r0 + 8;
                const float lg_r0 = s_logG[r0], lg_r1 = s_logG[r1];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c0 = wc + ni * 8 + sub * 2 + 0;
                    const int c1 = c0 + 1;
                    s_Mat[r0][c0] = (c0 <= r0) ? gdn_round_tf32(expf(lg_r0 - s_logG[c0]) * qk[ni][0]) : 0.0f;
                    s_Mat[r0][c1] = (c1 <= r0) ? gdn_round_tf32(expf(lg_r0 - s_logG[c1]) * qk[ni][1]) : 0.0f;
                    s_Mat[r1][c0] = (c0 <= r1) ? gdn_round_tf32(expf(lg_r1 - s_logG[c0]) * qk[ni][2]) : 0.0f;
                    s_Mat[r1][c1] = (c1 <= r1) ? gdn_round_tf32(expf(lg_r1 - s_logG[c1]) * qk[ni][3]) : 0.0f;
                }
            }
            __syncthreads();

            // 10. O = q_scale * (O_inter + L_qk @ U) -> write global out!
            {
                float oi[2][4] = {};
                #pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 8) {
                    uint32_t a0 = __float_as_uint(s_Mat[wr + gid    ][k0 + sub    ]);
                    uint32_t a1 = __float_as_uint(s_Mat[wr + gid + 8][k0 + sub    ]);
                    uint32_t a2 = __float_as_uint(s_Mat[wr + gid    ][k0 + sub + 4]);
                    uint32_t a3 = __float_as_uint(s_Mat[wr + gid + 8][k0 + sub + 4]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int v_col = wc + ni * 8 + gid;
                        uint32_t b0 = __float_as_uint(s_VU[k0 + sub    ][v_col]);
                        uint32_t b1 = __float_as_uint(s_VU[k0 + sub + 4][v_col]);
                        gdn_mma_m16n8k8_tf32(oi[ni][0], oi[ni][1], oi[ni][2], oi[ni][3],
                                             a0, a1, a2, a3, b0, b1);
                    }
                }
                const int r0 = wr + gid, r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int v0 = wc + ni * 8 + sub * 2 + 0;
                    const int v1 = v0 + 1;
                    if (r0 < tn) {
                        out[size_t(t0 + r0) * kOut + h_v * 128 + v_base + v0] = (s_O[r0][v0] + oi[ni][0]) * q_scale;
                        out[size_t(t0 + r0) * kOut + h_v * 128 + v_base + v1] = (s_O[r0][v1] + oi[ni][1]) * q_scale;
                    }
                    if (r1 < tn) {
                        out[size_t(t0 + r1) * kOut + h_v * 128 + v_base + v0] = (s_O[r1][v0] + oi[ni][2]) * q_scale;
                        out[size_t(t0 + r1) * kOut + h_v * 128 + v_base + v1] = (s_O[r1][v1] + oi[ni][3]) * q_scale;
                    }
                }
            }
        }

        // 11. State update: S_next = G_end * S_0 + U^T @ (diag(G_end / G) K) directly in s_acc[8][4]!
        const float lg_end = s_logG[tn - 1];
        const float g_end  = s_G[tn - 1];
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int j  = idx >> 5;
            const int c4 = idx & 31;
            const float sc = (j < tn) ? expf(lg_end - s_logG[j]) : 0.0f;
            float4 kv = reinterpret_cast<float4*>(s_K[j])[c4];
            kv.x = gdn_round_tf32(kv.x * sc); kv.y = gdn_round_tf32(kv.y * sc);
            kv.z = gdn_round_tf32(kv.z * sc); kv.w = gdn_round_tf32(kv.w * sc);
            reinterpret_cast<float4*>(s_K[j])[c4] = kv;
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            s_acc[kt][0] *= g_end; s_acc[kt][1] *= g_end;
            s_acc[kt][2] *= g_end; s_acc[kt][3] *= g_end;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 8) {
            uint32_t a0 = __float_as_uint(s_VU[k0 + sub    ][wv + gid    ]);
            uint32_t a1 = __float_as_uint(s_VU[k0 + sub    ][wv + gid + 8]);
            uint32_t a2 = __float_as_uint(s_VU[k0 + sub + 4][wv + gid    ]);
            uint32_t a3 = __float_as_uint(s_VU[k0 + sub + 4][wv + gid + 8]);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int k_col = wk + kt * 8 + gid;
                uint32_t b0 = __float_as_uint(s_K[k0 + sub    ][k_col]);
                uint32_t b1 = __float_as_uint(s_K[k0 + sub + 4][k_col]);
                gdn_mma_m16n8k8_tf32(s_acc[kt][0], s_acc[kt][1], s_acc[kt][2], s_acc[kt][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (write_state) {
        float* s_ptr = state + (size_t(h_v) * 128 + v_base + wv) * 128 + wk;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            s_ptr[size_t(gid)     * 128 + kt * 8 + sub * 2 + 0] = s_acc[kt][0];
            s_ptr[size_t(gid)     * 128 + kt * 8 + sub * 2 + 1] = s_acc[kt][1];
            s_ptr[size_t(gid + 8) * 128 + kt * 8 + sub * 2 + 0] = s_acc[kt][2];
            s_ptr[size_t(gid + 8) * 128 + kt * 8 + sub * 2 + 1] = s_acc[kt][3];
        }
    }
}

// Commit n_acc accepted tokens into gdn_conv_hist[3, 8192/TP] from saved raw gdn_in_out[T, 12352/TP]
// Launch: grid = 32 / TP, block = 256
template <int TP = 2>
static __global__ void k_gdn_commit_conv_hist(
    const float* __restrict__ gdn_in_out, // [T, 12352/TP]
    float* __restrict__ conv_hist,        // [3, 8192/TP]
    int n_acc
) {
    constexpr int kQkv = 8192 / TP;
    constexpr int kIn  = 12352 / TP;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= kQkv) return;

    float h0 = conv_hist[0 * kQkv + ch];
    float h1 = conv_hist[1 * kQkv + ch];
    float h2 = conv_hist[2 * kQkv + ch];

    auto get_tok = [&](int idx) -> float {
        if (idx >= 0) return gdn_in_out[size_t(idx) * kIn + ch];
        if (idx == -1) return h2;
        if (idx == -2) return h1;
        return h0;
    };

    float n0 = get_tok(n_acc - 3);
    float n1 = get_tok(n_acc - 2);
    float n2 = get_tok(n_acc - 1);
    conv_hist[0 * kQkv + ch] = n0;
    conv_hist[1 * kQkv + ch] = n1;
    conv_hist[2 * kQkv + ch] = n2;
}

// Batched GDN Gated RMSNorm + Q8_1 Quantize: [T, 32/TP, 128] -> attn_out_q8[T, 4096/TP]
// Launch: grid = dim3(32 / TP, T), block = 128
template <int TP = 2>
static __global__ void k_gdn_norm_gated_sigmoid_quant_batch(
    const float* __restrict__ in_out,     // [T, 4096/TP]
    const float* __restrict__ ssm_norm,   // [128]
    const float* __restrict__ gdn_in_out, // [T, 12352/TP] (Z at +8192/TP)
    int8_t* __restrict__ out_qs,          // [T, 4096/TP]
    float*  __restrict__ out_d,           // [T, 128/TP]
    float eps,
    float*  __restrict__ out_s = nullptr
) {
    constexpr int kOut  = 4096 / TP;
    constexpr int kIn   = 12352 / TP;
    constexpr int kZOff = 8192 / TP;
    constexpr int kBlks = kOut / 32;

    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int i    = threadIdx.x;
    const int wid  = i >> 5;
    const int lane = i & 31;

    const float* oh = in_out     + size_t(t) * kOut + h * 128;
    const float* zh = gdn_in_out + size_t(t) * kIn + kZOff + h * 128;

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
    if (out_s != nullptr) {
        warp_quant_q8_1_with_sum(val, out_qs + size_t(t) * kOut + blk * 32,
                                 out_d + size_t(t) * kBlks + blk, out_s + size_t(t) * kBlks + blk, lane);
    } else {
        warp_quant_q8_1(val, out_qs + size_t(t) * kOut + blk * 32, out_d + size_t(t) * kBlks + blk, lane);
    }
}

// =============================================================================
// 4. Batched QSA Reduce (Templated TP=1 / TP=2)
// =============================================================================

// Stage 2: Merge SPLIT_K splits + sigmoid gate + Q8_1 quantize!
// Launch: grid = dim3(16 / TP, T), block = 256
template <int SPLIT_K = kQsaSplitK, int TP = 2>
static __global__ void k_qsa_flash_reduce_gated_quant_batch(
    const float* __restrict__ split_acc, // [T, SPLIT_K, 16/TP, 256]
    const float* __restrict__ split_m,   // [T, SPLIT_K, 16/TP]
    const float* __restrict__ split_l,   // [T, SPLIT_K, 16/TP]
    const float* __restrict__ gate,      // [T, 16/TP, 256]
    int8_t* __restrict__ out_qs,         // [T, 4096/TP]
    float*  __restrict__ out_d,          // [T, 128/TP]
    float*  __restrict__ out_s = nullptr
) {
    constexpr int kQHds = 16 / TP;
    constexpr int kOut  = 4096 / TP;
    constexpr int kBlks = kOut / 32;

    const int qh   = blockIdx.x;
    const int qt   = blockIdx.y;
    const int d    = threadIdx.x;
    const int wid  = d >> 5;
    const int lane = d & 31;

    __shared__ float s_w[SPLIT_K];
    __shared__ float s_inv_l;
    if (wid == 0) {
        const size_t idx = (size_t(qt) * SPLIT_K + lane) * kQHds + qh;
        float lm = (lane < SPLIT_K) ? split_m[idx] : -1e30f;
        float ll = (lane < SPLIT_K) ? split_l[idx] : 0.0f;
        float gm = lm;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        }
        float w = (ll > 0.0f) ? expf(lm - gm) : 0.0f;
        if (lane < SPLIT_K) s_w[lane] = w;
        float gl = warp_sum(w * ll);
        if (lane == 0) s_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        float w = s_w[sk];
        if (w > 0.0f) {
            size_t idx = (size_t(qt) * SPLIT_K + sk) * kQHds + qh;
            acc = fmaf(w, split_acc[idx * 256 + d], acc);
        }
    }
    float g = gate[size_t(qt) * kOut + qh * 256 + d];
    float val = (acc * s_inv_l) / (1.0f + expf(-g));

    int blk = qh * 8 + wid;
    if (out_s != nullptr) {
        warp_quant_q8_1_with_sum(val, out_qs + size_t(qt) * kOut + blk * 32,
                                 out_d + size_t(qt) * kBlks + blk, out_s + size_t(qt) * kBlks + blk, lane);
    } else {
        warp_quant_q8_1(val, out_qs + size_t(qt) * kOut + blk * 32, out_d + size_t(qt) * kBlks + blk, lane);
    }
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
    int exp_count,
    int own_base = -1,
    int own_count = -1
) {
    if (own_base < 0)  own_base  = exp_base;
    if (own_count < 0) own_count = exp_count;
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
            int oe = ids[k] - own_base;
            if (oe >= 0 && oe < own_count) {
                local_e[t * 8 + n] = ids[k] - exp_base;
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
    int32_t* __restrict__ pair_tok,       // [T * 8]
    int32_t* __restrict__ slot_to_pair,   // [T * 8]
    int32_t* __restrict__ tile_e      = nullptr, // [<= 512] parallel 64-tok tiles (zero MoE stragglers!)
    int32_t* __restrict__ tile_p0     = nullptr, // [<= 512]
    int32_t* __restrict__ tile_nt     = nullptr, // [<= 512]
    int32_t* __restrict__ n_tiles_out = nullptr  // [1]
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_uid[256];
    __shared__ int32_t s_nt[256];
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

    int c  = (tid < exp_count) ? s_cnt[tid] : 0;
    int nz = (c > 0) ? 1 : 0;
    int nt = (c + 63) >> 6;
    s_off[tid] = c;
    s_uid[tid] = nz;
    s_nt[tid]  = nt;
    __syncthreads();

    // Parallel inclusive scan across all 256 lanes in 8 steps!
    #pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        int vo = (tid >= stride) ? s_off[tid - stride] : 0;
        int vu = (tid >= stride) ? s_uid[tid - stride] : 0;
        int vt = (tid >= stride) ? s_nt[tid - stride]  : 0;
        __syncthreads();
        s_off[tid] += vo;
        s_uid[tid] += vu;
        s_nt[tid]  += vt;
        __syncthreads();
    }

    int excl_off = s_off[tid] - c;
    int excl_u   = s_uid[tid] - nz;
    int excl_t   = s_nt[tid]  - nt;
    if (tid < exp_count && c > 0) {
        uniq_e[excl_u]   = tid;
        uniq_off[excl_u] = excl_off;
        s_cur[tid]       = excl_off;
        if (tile_e != nullptr) {
            for (int k = 0; k < nt; ++k) {
                const int idx = excl_t + k;
                tile_e[idx]  = tid;
                tile_p0[idx] = excl_off + k * 64;
                tile_nt[idx] = min(64, c - k * 64);
            }
        }
    }
    if (tid == 255) {
        int total_u = s_uid[255];
        uniq_off[total_u] = s_off[255];
        *n_uniq_out = total_u;
        if (n_tiles_out != nullptr) *n_tiles_out = s_nt[255];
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

// Quantize all active pair hidden vectors [total_pairs, 512] FP32 -> Q8_1 (+ optional x_s for Q4_K Down!)
// Launch: grid = kMaxVerifyT * 8 (or T * 8), block = 128
static __global__ void k_quant_moe_pairs_to_q8(
    const float*   __restrict__ pair_hid_f32, // [total_pairs, 512]
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    int8_t* __restrict__ pair_hid_qs,         // [total_pairs, 512]
    float*  __restrict__ pair_hid_d,          // [total_pairs, 16]
    float*  __restrict__ pair_hid_s = nullptr // [total_pairs, 16] optional d*sum(q) for Q4_K TC Down
) {
    const int p = blockIdx.x;
    if (p >= uniq_off[*n_uniq]) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* src = pair_hid_f32 + size_t(p) * 512;
    if (pair_hid_s != nullptr) {
        #pragma unroll
        for (int blk = wid; blk < 16; blk += 4) {
            warp_quant_q8_1_with_sum(src[blk * 32 + lane],
                                     pair_hid_qs + size_t(p) * 512 + blk * 32,
                                     pair_hid_d  + size_t(p) * 16 + blk,
                                     pair_hid_s  + size_t(p) * 16 + blk, lane);
        }
    } else {
        #pragma unroll
        for (int blk = wid; blk < 16; blk += 4) {
            warp_quant_q8_1(src[blk * 32 + lane], pair_hid_qs + size_t(p) * 512 + blk * 32, pair_hid_d + size_t(p) * 16 + blk, lane);
        }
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

// Split-phase Batched PHB Push (Vectorized uint4 FP16 on copy_s overlapped with shexp on comp_s!)
static __global__ void k_phb_push_batch_f32(
    const float* __restrict__ local_partial, // [T, 2048]
    half* __restrict__ mapped_buf_h,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int nvec8 = (T * 2048) >> 3;

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += blockDim.x) {
        my_stage[i] = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        *step_ptr = step;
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
    const uint64_t* __restrict__ step_ptr,
    int rank
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial + size_t(t) * 2048);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems + size_t(t) * 2048);
    my_stage[tid] = pack_f32x8_to_h2x4(loc4[tid * 2 + 0], loc4[tid * 2 + 1]);
    // Every staging writer flushes its own PCIe writes to system visibility before
    // the subsequent k_phb_doorbell_signal kernel publishes the doorbell flag.
    __threadfence_system();
}

// Step 2: 1-thread doorbell signal (and optional bounded peer wait!)
// Launch: grid = 1, block = 1
static __global__ void k_phb_doorbell_signal(
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    int rank,
    bool also_wait
) {
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    __threadfence_system();
    st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
    if (also_wait) {
        const int peer = 1 - rank;
        phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
    }
    *step_ptr = step;
}

static __global__ void k_phb_doorbell_wait_only(
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint64_t* __restrict__ step_ptr,
    int rank
) {
    const uint64_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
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

// 1b) Interleaved [T, 1024] -> SiLU(gate)*up -> mid_f32[T, 512] + scalar_gate[T]
// Used with Q4_1 TC gate_up + k_shexp_down_q8_dp4a<TB> (1-us L2-hot epilogue!)
// Launch: grid = T, block = 512
static __global__ void k_shexp_silu_mul_f32_and_gate(
    const float* __restrict__ gate_up_interleaved, // [T, 1024] (2*j=gate, 2*j+1=up)
    const float* __restrict__ w_shexp_gate,        // [2048]
    const float* __restrict__ x_f32,               // [T, 2048]
    float* __restrict__ mid_f32,                   // [T, 512]
    float* __restrict__ scalar_gate                // [T]
) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float2 gu = reinterpret_cast<const float2*>(gate_up_interleaved + size_t(t) * 1024)[tid];
    mid_f32[size_t(t) * 512 + tid] = (gu.x / (1.0f + expf(-gu.x))) * gu.y;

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
// Given sharded logits[T, N_local] (124,160 rows/GPU on 2-GPU, 248,320 on 1-GPU), computes:
//   - exact local max_l[t] and sum_exp[t] (so host merges exact global logsumexp across GPUs)
//   - top-K candidates (K = 128 per GPU -> 256 merged globally) for temperature/top_p/min_p sampling
//   - exact target logit at a specific draft token ID (if owned by this GPU) -> 100% EXACT p(draft_tok)
//
// 2-Stage Parallel implementation (32 chunks x T CTAs = 256 CTAs at T=8 -> full SM occupancy,
// SINGLE DRAM read of logits via online max+sum_exp + warp-shuffle top-16 + 512-elem bitonic merge):
static constexpr int kSampleTopK      = 128;
static constexpr int kLogitsChunks    = 32;
static constexpr int kLogitsChunkTopK = 16; // 32 * 16 = 512 candidates merged in Stage 2

// Stage 1: Launch grid = dim3(kLogitsChunks, T), block = 256
static __global__ void k_logits_stats_stage1(
    const float* __restrict__ logits,       // [T, N_local]
    int N_local,
    int row_offset,
    float inv_temp,
    float*   __restrict__ c_max,            // [T, kLogitsChunks]
    float*   __restrict__ c_se,             // [T, kLogitsChunks]
    float*   __restrict__ c_tv,             // [T, kLogitsChunks * kLogitsChunkTopK]
    int32_t* __restrict__ c_ti,             // [T, kLogitsChunks * kLogitsChunkTopK]
    const float* __restrict__ inv_temps = nullptr
) {
    const int c    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* lg = logits + size_t(t) * N_local;
    const float  it = (inv_temps != nullptr) ? inv_temps[t] : inv_temp;

    // 1. Single-pass coalesced scan: exact online (max, sum_exp) + per-thread top-4
    float lm = -1e30f;
    float lse = 0.0f;
    float tv[4]   = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};

    for (int i = c * 256 + tid; i < N_local; i += kLogitsChunks * 256) {
        float v = lg[i];
        if (v > lm) {
            lse = (lse > 0.0f) ? (lse * expf((lm - v) * it) + 1.0f) : 1.0f;
            lm = v;
        } else {
            lse += expf((v - lm) * it);
        }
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

    // 2. Exact warp + block reduction of (lm, lse)
    float wmax = lm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
    }
    float wse = (lse > 0.0f) ? (lse * expf((lm - wmax) * it)) : 0.0f;
    wse = warp_sum(wse);

    __shared__ float   s_wval[8];
    __shared__ float   s_wse[8];
    __shared__ int32_t s_wtid[8];
    __shared__ float   s_cand_v[256];
    __shared__ int32_t s_cand_i[256];
    __shared__ int32_t s_win_tid;

    if (lane == 0) {
        s_wval[wid] = wmax;
        s_wse[wid]  = wse;
    }
    s_cand_v[tid] = tv[0];
    s_cand_i[tid] = ti[0];
    __syncthreads();

    if (wid == 0) {
        float bm = (lane < 8) ? s_wval[lane] : -1e30f;
        float bs = (lane < 8) ? s_wse[lane]  : 0.0f;
        float cmax = bm;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            cmax = fmaxf(cmax, __shfl_xor_sync(0xFFFFFFFFu, cmax, off));
        }
        float cse = (bs > 0.0f) ? (bs * expf((bm - cmax) * it)) : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            cse += __shfl_xor_sync(0xFFFFFFFFu, cse, off);
        }
        if (lane == 0) {
            c_max[size_t(t) * kLogitsChunks + c] = cmax;
            c_se[size_t(t) * kLogitsChunks + c]  = cse;
        }
    }
    __syncthreads();

    // 3. Fast warp-shuffle extraction of top-16 from 256x4 thread candidates (32 syncs total!)
    int ptr = 0;
    const size_t out_base = (size_t(t) * kLogitsChunks + c) * kLogitsChunkTopK;
    for (int k = 0; k < kLogitsChunkTopK; ++k) {
        float   bv = s_cand_v[tid];
        int32_t bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, bt, off);
            if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
        }
        if (lane == 0) {
            s_wval[wid] = bv;
            s_wtid[wid] = bt;
        }
        __syncthreads();

        if (wid == 0) {
            float   mv = (lane < 8) ? s_wval[lane] : -1e30f;
            int32_t mt = (lane < 8) ? s_wtid[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, mt, off);
                if (ov > mv || (ov == mv && ot < mt)) { mv = ov; mt = ot; }
            }
            if (lane == 0) {
                s_win_tid = mt;
                c_tv[out_base + k] = s_cand_v[mt];
                c_ti[out_base + k] = s_cand_i[mt];
            }
        }
        if (k + 1 < kLogitsChunkTopK) {
            __syncthreads();
            if (tid == s_win_tid) {
                ptr++;
                s_cand_v[tid] = (ptr < 4) ? tv[ptr] : -1e30f;
                s_cand_i[tid] = (ptr < 4) ? ti[ptr] : -1;
            }
            __syncthreads();
        }
    }
}

// Stage 2: Launch grid = T, block = 256
// Merges 32 chunk (max, sum_exp) exactly, fetches exact draft_logit, and bitonic-sorts 512 -> top-128!
static __global__ void k_logits_stats_stage2(
    const float*   __restrict__ logits,       // [T, N_local] (for O(1) draft_logit lookup)
    const int32_t* __restrict__ draft_ids,    // [T] or nullptr
    int N_local,
    int row_offset,
    float inv_temp,
    const float*   __restrict__ c_max,        // [T, 32]
    const float*   __restrict__ c_se,         // [T, 32]
    const float*   __restrict__ c_tv,         // [T, 512]
    const int32_t* __restrict__ c_ti,         // [T, 512]
    float*   __restrict__ out_max,            // [T]
    float*   __restrict__ out_sum_exp,        // [T]
    float*   __restrict__ out_draft_logit,    // [T]
    float*   __restrict__ out_topk_val,       // [T, kSampleTopK]
    int32_t* __restrict__ out_topk_idx,       // [T, kSampleTopK]
    const float* __restrict__ inv_temps = nullptr
) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float it = (inv_temps != nullptr) ? inv_temps[t] : inv_temp;

    // 1. Exact 32-chunk merge in warp 0
    if (wid == 0) {
        float cm = c_max[size_t(t) * kLogitsChunks + lane];
        float cs = c_se[size_t(t) * kLogitsChunks + lane];
        float gmax = cm;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
        }
        float gse = (cs > 0.0f) ? (cs * expf((cm - gmax) * it)) : 0.0f;
        gse = warp_sum(gse);
        if (lane == 0) {
            out_max[t] = gmax;
            out_sum_exp[t] = gse;
            float dl = -1e30f;
            if (draft_ids != nullptr) {
                int did = draft_ids[t];
                if (did >= row_offset && did < row_offset + N_local) {
                    dl = logits[size_t(t) * N_local + (did - row_offset)];
                }
            }
            out_draft_logit[t] = dl;
        }
    }

    // 2. Load 512 candidates into shared memory and bitonic-sort descending
    constexpr int kPool = kLogitsChunks * kLogitsChunkTopK; // 512
    __shared__ float   s_v[kPool];
    __shared__ int32_t s_i[kPool];
    const size_t base = size_t(t) * kPool;
    s_v[tid]       = c_tv[base + tid];
    s_i[tid]       = c_ti[base + tid];
    s_v[tid + 256] = c_tv[base + tid + 256];
    s_i[tid + 256] = c_ti[base + tid + 256];
    __syncthreads();

    for (int k = 2; k <= kPool; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ix0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int ix1 = ix0 | j;
            const bool desc = ((ix0 & k) == 0);
            float   v0 = s_v[ix0], v1 = s_v[ix1];
            int32_t i0 = s_i[ix0], i1 = s_i[ix1];
            bool do_swap = desc ? (v0 < v1 || (v0 == v1 && i0 > i1))
                                : (v0 > v1 || (v0 == v1 && i0 < i1));
            if (do_swap) {
                s_v[ix0] = v1; s_i[ix0] = i1;
                s_v[ix1] = v0; s_i[ix1] = i0;
            }
            __syncthreads();
        }
    }

    if (tid < kSampleTopK) {
        out_topk_val[size_t(t) * kSampleTopK + tid] = s_v[tid];
        out_topk_idx[size_t(t) * kSampleTopK + tid] = s_i[tid];
    }
}

static inline void launch_logits_stats_and_topk(
    cudaStream_t stream,
    int T,
    const float* logits,
    const int32_t* draft_ids,
    int N_local,
    int row_offset,
    float inv_temp,
    float* c_max,
    float* c_se,
    float* c_tv,
    int32_t* c_ti,
    float* out_max,
    float* out_sum_exp,
    float* out_draft_logit,
    float* out_topk_val,
    int32_t* out_topk_idx,
    const float* inv_temps = nullptr
) {
    k_logits_stats_stage1<<<dim3(kLogitsChunks, T), 256, 0, stream>>>(
        logits, N_local, row_offset, inv_temp, c_max, c_se, c_tv, c_ti, inv_temps);
    k_logits_stats_stage2<<<T, 256, 0, stream>>>(
        logits, draft_ids, N_local, row_offset, inv_temp, c_max, c_se, c_tv, c_ti,
        out_max, out_sum_exp, out_draft_logit, out_topk_val, out_topk_idx, inv_temps);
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

// 2c) Single-PCIe-Read Per-Token FP16 HC Combine + Optional cvec + Fused Next-Layer RMSNorm+Quant (for T=256 prefill!)
static __global__ void k_hc_combine_and_norm_tok_f16(
    const float* __restrict__ local_partial,
    const float* __restrict__ shared_out,
    float*       __restrict__ res_hc,
    const float* __restrict__ hc_lo_inj,
    const half*  __restrict__ mapped_buf_h,
    const uint64_t* __restrict__ step_ptr,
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

    const uint64_t step = *step_ptr;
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

// Fused TopK-8 Router + Deterministic Dynamic EP=2 Balancer + 2-Sync Warp-Scan Grouping for T <= 8!
// When sh_lo < sh_hi (replicated shared experts on both GPUs), deterministically assigns shared
// active experts to minimize max(load0, g1_wt*load1) with ZERO extra inter-GPU communication!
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
    float*   __restrict__ zero_moe_out = nullptr,
    int      rank = 0,
    int      sh_lo = 256,
    int      sh_hi = 0,
    int      g1_wt_pct = 100
) {
    __shared__ int32_t  s_gcnt[256];
    __shared__ uint8_t  s_owner[256];
    __shared__ int32_t  s_tok_e[8][8];
    __shared__ float    s_tok_w[8][8];
    __shared__ int32_t  s_cur[256];
    __shared__ int32_t  s_wo[8];
    __shared__ int32_t  s_wu[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..7
    const int lane = tid & 31;
    s_gcnt[tid] = 0;
    __syncthreads();

    // 1. Top-8-First on raw logits (mathematically identical to softmax->top8->renorm; 32x fewer expf calls!)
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
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_tok_e[wid][k] = ids[k];
                s_tok_w[wid][k] = ws[k] * inv_w;
                atomicAdd(&s_gcnt[ids[k]], 1);
            }
        }
    }
    __syncthreads();

    // 2. Deterministic 256-Thread Parallel Dynamic EP=2 Assignment (zero serial loop, zero local spills!)
    if (sh_lo < sh_hi) {
        const int cnt_t = s_gcnt[tid];
        const int c_e   = (cnt_t > 0) ? (100 + 15 * (cnt_t - 1)) : 0;
        int f0 = (tid < sh_lo) ? c_e : 0;
        int f1 = (tid >= sh_hi) ? c_e : 0;
        int sh = (tid >= sh_lo && tid < sh_hi) ? c_e : 0;

        // 2-sync warp-shuffle inclusive scan on (f0, f1, sh) across all 256 experts!
        int vf0 = f0, vf1 = f1, vsh = sh;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int p0 = __shfl_up_sync(0xFFFFFFFFu, vf0, off);
            int p1 = __shfl_up_sync(0xFFFFFFFFu, vf1, off);
            int ps = __shfl_up_sync(0xFFFFFFFFu, vsh, off);
            if (lane >= off) { vf0 += p0; vf1 += p1; vsh += ps; }
        }
        __shared__ int32_t s_wf0[8], s_wf1[8], s_wsh[8], s_target0;
        if (lane == 31) { s_wf0[wid] = vf0; s_wf1[wid] = vf1; s_wsh[wid] = vsh; }
        __syncthreads();

        if (wid == 0) {
            int a0 = (lane < 8) ? s_wf0[lane] : 0;
            int a1 = (lane < 8) ? s_wf1[lane] : 0;
            int as = (lane < 8) ? s_wsh[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int p0 = __shfl_up_sync(0xFFFFFFFFu, a0, off);
                int p1 = __shfl_up_sync(0xFFFFFFFFu, a1, off);
                int ps = __shfl_up_sync(0xFFFFFFFFu, as, off);
                if (lane >= off) { a0 += p0; a1 += p1; as += ps; }
            }
            if (lane < 8) { s_wsh[lane] = as; }
            if (lane == 7) {
                // Balance: 100 * (a0 + S0) == g1_wt_pct * (a1 + as - S0)
                s_target0 = (g1_wt_pct * (a1 + as) - 100 * a0) / (100 + g1_wt_pct);
            }
        }
        __syncthreads();

        const int pref_sh = ((wid > 0) ? s_wsh[wid - 1] : 0) + vsh - sh;
        if (tid < sh_lo)       s_owner[tid] = 0;
        else if (tid >= sh_hi) s_owner[tid] = 1;
        else                   s_owner[tid] = (pref_sh + (sh >> 1) < s_target0) ? 0 : 1;
        __syncthreads();
    } else {
        s_owner[tid] = (tid >= exp_base && tid < exp_base + exp_count)
                     ? static_cast<uint8_t>(rank) : static_cast<uint8_t>(1 - rank);
        __syncthreads();
    }

    // 3. Filter per-token local experts for this rank
    if (wid < T && lane == 0) {
        int n = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int ge = s_tok_e[wid][k];
            if (s_owner[ge] == static_cast<uint8_t>(rank)) {
                local_e[wid * 8 + n] = ge - exp_base;
                local_w[wid * 8 + n] = s_tok_w[wid][k];
                n++;
            }
        }
        n_local[wid] = n;
    }

    // 4. 2-sync warp-shuffle inclusive scan across all 256 local expert slots!
    const int ge_tid = exp_base + tid;
    const int c = (tid < exp_count && ge_tid < 256 && s_owner[ge_tid] == static_cast<uint8_t>(rank))
                ? s_gcnt[ge_tid] : 0;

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
        for (int j = threadIdx.x; j < 512; j += 128) {
            float4 wv = __ldg(wf4 + j), xv = __ldg(xf4 + j);
            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        __shared__ float sm[4];
        if (lane == 0) sm[wid] = a;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = sm[0] + sm[1] + sm[2] + sm[3];
            scalar_gate[t] = 1.0f / (1.0f + expf(-s));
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
    uint64_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const int nvec8 = (T * 2048) >> 3;

    float4* loc4 = reinterpret_cast<float4*>(local_partial);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf_h + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec8; i += blockDim.x) {
        my_stage[i] = pack_f32x8_to_h2x4(loc4[i * 2 + 0], loc4[i * 2 + 1]);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 0);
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
    const uint64_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint64_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    if (tid == 0) {
        phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 0);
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

// Opt-in FP32 batched PHB AllReduce kernels (SILEX_F32_ALLREDUCE=1, T <= 1024; matches T=1 FP32 precision).
static __global__ void k_phb_push_batch_f32_exact(
    const float* __restrict__ local_partial, // [T, 2048]
    half* __restrict__ mapped_buf_h,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int nvec4 = (T * 2048) >> 2;

    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    float4* my_stage = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(mapped_buf_h) + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec4; i += blockDim.x) {
        my_stage[i] = loc4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        *step_ptr = step;
    }
}

static __global__ void k_phb_push_and_wait_reduce_f32(
    float* __restrict__ local_partial, // [T, 2048] (in: local partial, out: loc + peer in FP32)
    half*  __restrict__ mapped_buf_h,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    const int nvec4 = (T * 2048) >> 2;

    float4* loc4 = reinterpret_cast<float4*>(local_partial);
    float4* my_stage = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(mapped_buf_h) + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec4; i += blockDim.x) {
        my_stage[i] = loc4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 0);
        *step_ptr = step;
    }
    __syncthreads();

    const float4* peer_stage = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(mapped_buf_h) + (size_t(slot) * 2 + peer) * (PhbAllReduce2::kMaxElems / 2));
    for (int i = tid; i < nvec4; i += blockDim.x) {
        float4 a = loc4[i];
        float4 b = __ldcv(peer_stage + i);
        loc4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

static __global__ void k_phb_doorbell_wait_reduce_f32(
    float* __restrict__ local_partial,       // [T, 2048] (in: local moe, out: loc + peer + shared in FP32)
    const float* __restrict__ shared_out,    // [T, 2048] or nullptr
    const half*  __restrict__ mapped_buf_h,
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint64_t* __restrict__ step_ptr,
    int rank,
    int T
) {
    const int tid = threadIdx.x;
    const uint64_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;
    if (tid == 0) {
        phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 0);
    }
    __syncthreads();

    const int nvec4 = (T * 2048) >> 2;
    float4* loc4 = reinterpret_cast<float4*>(local_partial);
    const float4* s4 = shared_out ? reinterpret_cast<const float4*>(shared_out) : nullptr;
    const float4* peer_stage = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(mapped_buf_h) + (size_t(slot) * 2 + peer) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec4; i += blockDim.x) {
        float4 a = loc4[i];
        float4 b = __ldcv(peer_stage + i);
        float4 c = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        if (s4) {
            float4 s = s4[i];
            c.x += s.x; c.y += s.y; c.z += s.z; c.w += s.w;
        }
        loc4[i] = c;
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
// Launch: grid = 128, block = 128 (4 rows/CTA = 1 row/warp -> fills ALL 82 SMs, reads W_gate_up ONCE!)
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
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int b0   = lane >> 1;
    const int hb   = lane & 1;
    const int row  = blockIdx.x * 4 + wid;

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
        for (int j = threadIdx.x; j < 512; j += 128) {
            float4 wv = __ldg(wf4 + j), xv = __ldg(xf4 + j);
            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        __shared__ float sm[4];
        if (lane == 0) sm[wid] = a;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = sm[0] + sm[1] + sm[2] + sm[3];
            scalar_gate[t] = 1.0f / (1.0f + expf(-s));
        }
    }
}

// Shared-Memory Q8_1 DP4A Shared Expert Down (4x faster DP4A vs scalar FP32 FMA, matches T=256 prefill Q8_1!)
// Launch: grid = 256, block = 128 (4 warps x 2 rows/warp = 8 rows/CTA -> 2048 rows!)
template <int TB>
static __global__ void k_shexp_down_q8_dp4a(
    MatQ8_0 W_down,
    const float* __restrict__ mid_f32,     // [TB, 512]
    const float* __restrict__ scalar_gate, // [TB]
    float* __restrict__ out_f32            // [TB, 2048]
) {
    const int tid      = threadIdx.x; // 0..127
    const int wid      = tid >> 5;    // 0..3
    const int lane     = tid & 31;

    // Quantize mid_f32[0..TB-1, 0..511] into shared memory ONCE per CTA (4.5 KB smem, 0 extra launches!)
    __shared__ __align__(16) int8_t s_mqs[TB][512];
    __shared__ float s_md[TB][16];
    __shared__ float s_sg[TB];

    if (tid < TB) s_sg[tid] = __ldg(scalar_gate + tid);
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        const float* src = mid_f32 + size_t(ti) * 512;
        #pragma unroll
        for (int blk = wid; blk < 16; blk += 4) {
            warp_quant_q8_1(src[blk * 32 + lane], s_mqs[ti] + blk * 32, &s_md[ti][blk], lane);
        }
    }
    __syncthreads();

    const int row_base = blockIdx.x * 8 + wid * 2;
    const int b        = lane >> 1; // 0..15
    const int hb       = lane & 1;
    const int vec_idx  = (b << 1) | hb;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row_base + r;
        int4 wv = __ldcs(reinterpret_cast<const int4*>(W_down.qs + size_t(row) * 512) + vec_idx);
        float ws = __half2float(__ldg(W_down.d + size_t(row) * 16 + b));

        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            int4 xv = reinterpret_cast<const int4*>(s_mqs[ti])[vec_idx];
            int isum = __dp4a(wv.x, xv.x, 0);
            isum = __dp4a(wv.y, xv.y, isum);
            isum = __dp4a(wv.z, xv.z, isum);
            isum = __dp4a(wv.w, xv.w, isum);
            float s = warp_sum(ws * s_md[ti][b] * static_cast<float>(isum));
            if (lane == 0) out_f32[size_t(ti) * 2048 + row] = s * s_sg[ti];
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
    float*  __restrict__ cur_d,
    float*  __restrict__ cur_s = nullptr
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
        if (cur_s != nullptr) {
            warp_quant_q8_1_with_sum(v, cur_qs + size_t(t) * 2048 + d_base,
                                     cur_d + size_t(t) * 64 + blockIdx.x, cur_s + size_t(t) * 64 + blockIdx.x, lane);
        } else {
            warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, lane);
        }
    }
}

// =============================================================================
// Native Q6_K HC Up + Mix + Quant (zero Q6_K->Q8_0 requantization, -30 MiB/GPU, native T=2..8 + fused DFlash2 tap!)
// =============================================================================

// Shared device implementation of Native Q6_K HC_Up + Sigmoid Mix + Q8_1 Quant (+ optional DFlash2 tap!)
// 256 threads = 32 groups x 8 sub-blocks (b=0..7 covers K=256 in 1 pass, <= 44 regs, 0 spills!)
template <int T_SLICE>
static __device__ __forceinline__ void hc_up_mix_quant_q6k_device(
    MatQ6_K_SOA W_up_q6k,
    const float* __restrict__ hc_lo,
    int lo_stride,
    const float* __restrict__ hc_xn,
    float*  __restrict__ cur_out,
    int8_t* __restrict__ cur_qs,
    float*  __restrict__ cur_d,
    int blk,        // 0..63 (32 dims)
    int t0,
    int n_tok,      // <= T_SLICE
    float*  __restrict__ tap_dst,
    int tap_idx,
    int8_t s_lo_qs[T_SLICE][256],
    float  s_lo_d[T_SLICE][8],
    float  s_cur[T_SLICE][32],
    float* __restrict__ cur_s = nullptr
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int ti = 0; ti < T_SLICE; ++ti) {
        if (ti < n_tok) {
            float v = hc_lo[size_t(t0 + ti) * lo_stride + tid] * 0.25f;
            float sv = v / (1.0f + expf(-v));
            warp_quant_q8_1(sv, s_lo_qs[ti] + wid * 32, &s_lo_d[ti][wid], lane);
        }
    }
    __syncthreads();

    const int grp    = tid >> 3; // 0..31 (dim within 32-dim block)
    const int b      = tid & 7;  // 0..7  (exact 8 sub-blocks of K=256)
    const int d_base = blk * 32;
    const int d      = d_base + grp;

    float ms[T_SLICE];
    #pragma unroll
    for (int ti = 0; ti < T_SLICE; ++ti) ms[ti] = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const size_t row = size_t(d) * 4 + c;
        const uint4  qv  = __ldcs(reinterpret_cast<const uint4*>(W_up_q6k.qs + row * 128ULL) + b);
        const uint2  qh  = __ldcs(W_up_q6k.qh + row * 8ULL + b);
        const float2 d2  = __half22float2(__ldg(W_up_q6k.d2 + row * 8ULL + b));
        const int wa0 = q6_sext4((qv.x & 0x0F0F0F0Fu) | (qh.x & 0x30303030u));
        const int wa1 = q6_sext4((qv.y & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u));
        const int wa2 = q6_sext4((qv.z & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u));
        const int wa3 = q6_sext4((qv.w & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u));
        const int wb0 = q6_sext4(((qv.x >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u));
        const int wb1 = q6_sext4(((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u));
        const int wb2 = q6_sext4(((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u));
        const int wb3 = q6_sext4(((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u));

        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            if (ti < n_tok) {
                const int4 xa = reinterpret_cast<const int4*>(s_lo_qs[ti] + b * 32)[0];
                const int4 xb = reinterpret_cast<const int4*>(s_lo_qs[ti] + b * 32)[1];
                int ida = 0, idb = 0;
                ida = __dp4a(wa0, xa.x, ida); ida = __dp4a(wa1, xa.y, ida);
                ida = __dp4a(wa2, xa.z, ida); ida = __dp4a(wa3, xa.w, ida);
                idb = __dp4a(wb0, xb.x, idb); idb = __dp4a(wb1, xb.y, idb);
                idb = __dp4a(wb2, xb.z, idb); idb = __dp4a(wb3, xb.w, idb);
                float a = s_lo_d[ti][b] * fmaf(d2.x, static_cast<float>(ida), d2.y * static_cast<float>(idb));
                a += __shfl_down_sync(0xFFFFFFFFu, a, 4, 8);
                a += __shfl_down_sync(0xFFFFFFFFu, a, 2, 8);
                a += __shfl_down_sync(0xFFFFFFFFu, a, 1, 8);
                if (b == 0) {
                    const float xnv = __ldg(hc_xn + size_t(t0 + ti) * 8192 + size_t(c) * 2048 + d);
                    ms[ti] = fmaf(xnv, 1.0f / (1.0f + expf(-a)), ms[ti]);
                }
            }
        }
    }
    if (b == 0) {
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            if (ti < n_tok) s_cur[ti][grp] = ms[ti] * 0.25f;
        }
    }
    __syncthreads();

    if (wid < n_tok) {
        const int t = t0 + wid;
        const float v = s_cur[wid][lane];
        cur_out[size_t(t) * 2048 + d_base + lane] = v;
        if (tap_dst != nullptr) {
            tap_dst[size_t(t) * 10240 + size_t(tap_idx) * 2048 + d_base + lane] = v;
        }
        if (cur_s != nullptr) {
            warp_quant_q8_1_with_sum(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blk, cur_s + size_t(t) * 64 + blk, lane);
        } else {
            warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blk, lane);
        }
    }
}

// Standalone Native Q6_K HC_Up + Mix + Quant (covers T=1, L0/L1/out_hc, prefill T>8, and ragged!)
// Launch: grid = dim3(64, (T + 3) / 4), block = 256
static __global__ void k_hc_up_mix_quant_q6k_batch(
    MatQ6_K_SOA W_up_q6k,
    const float* __restrict__ hc_lo,
    int lo_stride,
    const float* __restrict__ hc_xn,
    float*  __restrict__ cur_out,
    int8_t* __restrict__ cur_qs,
    float*  __restrict__ cur_d,
    int T,
    float*  __restrict__ tap_dst = nullptr,
    int tap_idx = 0,
    float*  __restrict__ cur_s = nullptr
) {
    __shared__ __align__(16) int8_t s_lo_qs[4][256];
    __shared__ float s_lo_d[4][8];
    __shared__ float s_cur[4][32];

    const int t0    = blockIdx.y * 4;
    const int n_tok = min(4, T - t0);
    if (n_tok <= 0) return;
    hc_up_mix_quant_q6k_device<4>(
        W_up_q6k, hc_lo, lo_stride, hc_xn, cur_out, cur_qs, cur_d,
        blockIdx.x, t0, n_tok, tap_dst, tap_idx, s_lo_qs, s_lo_d, s_cur, cur_s);
}

// Exact-T_SLICE High-Concurrency 512-Thread Native Q6_K HC_Up (2 c-streams in parallel -> 2x warps/SM & 1x W read!)
// Launch: grid = dim3(64, n_slices), block = 512
template <int T_SLICE>
static __global__ __launch_bounds__(512, 2) void k_hc_up_mix_quant_q6k_ts(
    MatQ6_K_SOA W_up_q6k,
    const float* __restrict__ hc_lo,
    int lo_stride,
    const float* __restrict__ hc_xn,
    float*  __restrict__ cur_out,
    int8_t* __restrict__ cur_qs,
    float*  __restrict__ cur_d,
    int T_total,
    float*  __restrict__ tap_dst = nullptr,
    int tap_idx = 0,
    float*  __restrict__ cur_s = nullptr
) {
    __shared__ __align__(16) int8_t s_lo_qs[T_SLICE][256];
    __shared__ float s_lo_d[T_SLICE][8];
    __shared__ float s_cur_p[2][T_SLICE][32];

    const int t0    = blockIdx.y * T_SLICE;
    const int n_tok = min(T_SLICE, T_total - t0);
    if (n_tok <= 0) return;

    const int tid    = threadIdx.x; // 0..511
    const int wid    = tid >> 5;    // 0..15
    const int lane   = tid & 31;
    const int half_c = tid >> 8;    // 0: streams c={0,1}, 1: streams c={2,3}
    const int ltid   = tid & 255;

    // Cooperative 512-thread Q8_1 quant of hc_lo[0..n_tok-1, 0..255]:
    if (tid < 256) {
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            if (ti < n_tok) {
                float v = hc_lo[size_t(t0 + ti) * lo_stride + tid] * 0.25f;
                float sv = v / (1.0f + expf(-v));
                warp_quant_q8_1(sv, s_lo_qs[ti] + wid * 32, &s_lo_d[ti][wid], lane);
            }
        }
    }
    __syncthreads();

    const int grp    = ltid >> 3; // 0..31
    const int b      = ltid & 7;  // 0..7
    const int d_base = blockIdx.x * 32;
    const int d      = d_base + grp;

    float ms[T_SLICE];
    #pragma unroll
    for (int ti = 0; ti < T_SLICE; ++ti) ms[ti] = 0.0f;

    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        const int c = half_c * 2 + ci;
        const size_t row = size_t(d) * 4 + c;
        const uint4  qv  = __ldcs(reinterpret_cast<const uint4*>(W_up_q6k.qs + row * 128ULL) + b);
        const uint2  qh  = __ldcs(W_up_q6k.qh + row * 8ULL + b);
        const float2 d2  = __half22float2(__ldg(W_up_q6k.d2 + row * 8ULL + b));
        const int wa0 = q6_sext4((qv.x & 0x0F0F0F0Fu) | (qh.x & 0x30303030u));
        const int wa1 = q6_sext4((qv.y & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u));
        const int wa2 = q6_sext4((qv.z & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u));
        const int wa3 = q6_sext4((qv.w & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u));
        const int wb0 = q6_sext4(((qv.x >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u));
        const int wb1 = q6_sext4(((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u));
        const int wb2 = q6_sext4(((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u));
        const int wb3 = q6_sext4(((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u));

        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            if (ti < n_tok) {
                const int4 xa = reinterpret_cast<const int4*>(s_lo_qs[ti] + b * 32)[0];
                const int4 xb = reinterpret_cast<const int4*>(s_lo_qs[ti] + b * 32)[1];
                int ida = 0, idb = 0;
                ida = __dp4a(wa0, xa.x, ida); ida = __dp4a(wa1, xa.y, ida);
                ida = __dp4a(wa2, xa.z, ida); ida = __dp4a(wa3, xa.w, ida);
                idb = __dp4a(wb0, xb.x, idb); idb = __dp4a(wb1, xb.y, idb);
                idb = __dp4a(wb2, xb.z, idb); idb = __dp4a(wb3, xb.w, idb);
                float a = s_lo_d[ti][b] * fmaf(d2.x, static_cast<float>(ida), d2.y * static_cast<float>(idb));
                a += __shfl_down_sync(0xFFFFFFFFu, a, 4, 8);
                a += __shfl_down_sync(0xFFFFFFFFu, a, 2, 8);
                a += __shfl_down_sync(0xFFFFFFFFu, a, 1, 8);
                if (b == 0) {
                    const float xnv = __ldg(hc_xn + size_t(t0 + ti) * 8192 + size_t(c) * 2048 + d);
                    ms[ti] = fmaf(xnv, 1.0f / (1.0f + expf(-a)), ms[ti]);
                }
            }
        }
    }
    if (b == 0) {
        #pragma unroll
        for (int ti = 0; ti < T_SLICE; ++ti) {
            if (ti < n_tok) s_cur_p[half_c][ti][grp] = ms[ti];
        }
    }
    __syncthreads();

    if (wid < n_tok) {
        const int t = t0 + wid;
        const float v = (s_cur_p[0][wid][lane] + s_cur_p[1][wid][lane]) * 0.25f;
        cur_out[size_t(t) * 2048 + d_base + lane] = v;
        if (tap_dst != nullptr) {
            tap_dst[size_t(t) * 10240 + size_t(tap_idx) * 2048 + d_base + lane] = v;
        }
        if (cur_s != nullptr) {
            warp_quant_q8_1_with_sum(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, cur_s + size_t(t) * 64 + blockIdx.x, lane);
        } else {
            warp_quant_q8_1(v, cur_qs + size_t(t) * 2048 + d_base, cur_d + size_t(t) * 64 + blockIdx.x, lane);
        }
    }
}

} // namespace q4
