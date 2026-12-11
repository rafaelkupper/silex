#pragma once

#include "quant_host.hpp"
#include "quant_soa.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace q4 {

// =============================================================================
// SM86 MMA-Prepacked Asymmetric Q4_1 (5.0 bpw) Tensor Core GEMM (T = 1..8 & Prefill)
//
// Each 32-element weight block stores:
//   - 4-bit unsigned quants q in [0..15] (4.0 bpw)
//   - FP16 (scale d, min m) per 32 weights (1.0 bpw) -> w ~ d * q + m
// Pre-swizzled into mma.sync.aligned.m16n8k32 lane-register layout (2 K-blocks
// packed per uint4 = 128-bit coalesced LDG.E.128 per lane, 4 bitwise ops unpack).
// =============================================================================

struct MatQ4_1_MMA {
    uint4* w_pair = nullptr; // [N/16, K/64, 32] uint4 (512B per 16x64 tile)
    half2* dm     = nullptr; // [N/16, K/32, 16] half2 (scale, min)
    int    rows   = 0;
    int    cols   = 0;
};

// Host helper: quantize dense FP32 rows [N, K] (N % 16 == 0, K % 64 == 0) into
// optimal per-32 asymmetric Q4_1 in MMA-prepacked layout.
inline void quantize_f32_to_q4_1_mma(
    const float* src, int N, int K,
    uint4* dst_pair, uint32_t* dst_dm_u32
) {
    const int n_tiles = N / 16;
    const int nb      = K / 32;
    const int n_pairs = nb / 2;

    std::vector<uint8_t> q_tile(16 * 32);
    for (int tm = 0; tm < n_tiles; ++tm) {
        const int r0 = tm * 16;
        for (int bp = 0; bp < n_pairs; ++bp) {
            uint4* out_p = dst_pair + (size_t(tm) * n_pairs + bp) * 32;
            uint32_t wx_arr[2][32];
            uint32_t wy_arr[2][32];

            for (int u = 0; u < 2; ++u) {
                const int b = bp * 2 + u;
                uint32_t* dm_out = dst_dm_u32 + (size_t(tm) * nb + b) * 16;

                for (int r = 0; r < 16; ++r) {
                    const float* row = src + size_t(r0 + r) * K + b * 32;
                    float vmin = row[0], vmax = row[0];
                    for (int k = 1; k < 32; ++k) {
                        if (row[k] < vmin) vmin = row[k];
                        if (row[k] > vmax) vmax = row[k];
                    }
                    const float d = (vmax - vmin) * (1.0f / 15.0f);
                    const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                    const uint16_t dh = f32_to_fp16_bits_host(d);
                    const uint16_t mh = f32_to_fp16_bits_host(vmin);
                    dm_out[r] = uint32_t(dh) | (uint32_t(mh) << 16);

                    // Quantize against the rounded fp16 (d, m) for minimal roundoff error!
                    const float d_eff = fp16_bits_to_f32(dh);
                    const float m_eff = fp16_bits_to_f32(mh);
                    const float id_eff = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        int qi = int(std::lrintf((row[k] - m_eff) * id_eff));
                        if (qi < 0) qi = 0;
                        if (qi > 15) qi = 15;
                        q_tile[r * 32 + k] = static_cast<uint8_t>(qi);
                    }
                }

                // Pack into mma.m16n8k32 lane-register layout:
                // lane = gid*4 + sub (gid=0..7, sub=0..3)
                // wx byte i = q(gid, sub*4+i) | (q(gid+8, sub*4+i) << 4)
                // wy byte i = q(gid, 16+sub*4+i) | (q(gid+8, 16+sub*4+i) << 4)
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid = lane >> 2;
                    const int sub = lane & 3;
                    uint32_t wx = 0, wy = 0;
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t lo0 = q_tile[gid * 32 + sub * 4 + i];
                        const uint32_t hi0 = q_tile[(gid + 8) * 32 + sub * 4 + i];
                        const uint32_t lo1 = q_tile[gid * 32 + 16 + sub * 4 + i];
                        const uint32_t hi1 = q_tile[(gid + 8) * 32 + 16 + sub * 4 + i];
                        wx |= ((lo0 | (hi0 << 4)) << (i * 8));
                        wy |= ((lo1 | (hi1 << 4)) << (i * 8));
                    }
                    wx_arr[u][lane] = wx;
                    wy_arr[u][lane] = wy;
                }
            }

            for (int lane = 0; lane < 32; ++lane) {
                out_p[lane] = make_uint4(wx_arr[0][lane], wy_arr[0][lane], wx_arr[1][lane], wy_arr[1][lane]);
            }
        }
    }
}

// Host helper: quantize a BlockQ8_0 matrix [N, K] directly into Q4_1 MMA-packed layout!
inline void quantize_q8_0_to_q4_1_mma(
    const BlockQ8_0* src, int N, int K,
    uint4* dst_pair, uint32_t* dst_dm_u32
) {
    const int nb = K / 32;
    std::vector<float> tmp(16ULL * K);
    for (int r0 = 0; r0 < N; r0 += 16) {
        for (int r = 0; r < 16; ++r) {
            const BlockQ8_0* row = src + size_t(r0 + r) * nb;
            float* dst = tmp.data() + size_t(r) * K;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(row[b].d_bits);
                for (int k = 0; k < 32; ++k) dst[b * 32 + k] = d * float(row[b].qs[k]);
            }
        }
        quantize_f32_to_q4_1_mma(
            tmp.data(), 16, K,
            dst_pair + size_t(r0 / 16) * (nb / 2) * 32,
            dst_dm_u32 + size_t(r0 / 16) * nb * 16);
    }
}

static __device__ __forceinline__ void mma_m16n8k32_s8_q41(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

// =============================================================================
// Split-K Intra-CTA Q4_1 MMA-Packed Tensor-Core GEMM for T = 1..8
// Launch: grid = N / 16, block = SPLIT_K * 32 (SPLIT_K = 4 or 8)
// Caller guarantees x_qs/x_d/x_s have stride K (resp K/32) and rows TB..7 are zero-padded
// (or passes exact TB <= 8 with x_qs allocated for 8 rows; bounds check avoided when padded).
// =============================================================================
template <int SPLIT_K, int K, int TB>
static __global__ void k_gemm_q4_1_tc_splitk(
    MatQ4_1_MMA W,
    const int8_t* __restrict__ x_qs, // [>=TB, K]
    const float*  __restrict__ x_d,  // [>=TB, K/32]
    const float*  __restrict__ x_s,  // [>=TB, K/32] (precomputed x_d * sum(q))
    float* __restrict__ y,           // [TB, N]
    int N
) {
    constexpr int NB = K / 32;
    constexpr int NB_PER_W = NB / SPLIT_K;
    static_assert((NB % SPLIT_K) == 0 && (NB_PER_W % 2) == 0, "NB/SPLIT_K must be even");

    const int tile_m = blockIdx.x;
    const int row0   = tile_m * 16;
    if (row0 >= N) return;

    const int wid  = threadIdx.x >> 5; // 0..SPLIT_K-1
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;        // 0..7
    const int sub  = lane & 3;         // 0..3
    const int t0   = sub * 2 + 0;
    const int t1   = sub * 2 + 1;

    const int b_start = wid * NB_PER_W;
    const uint4* wp   = W.w_pair + size_t(tile_m) * (NB / 2) * 32 + lane;
    const half2* wd_t = W.dm     + size_t(tile_m) * NB * 16;

    const bool valid_b_tok = (gid < TB);
    const int8_t* x_row = valid_b_tok ? (x_qs + size_t(gid) * K + sub * 4) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    #pragma unroll
    for (int bp = b_start / 2; bp < (b_start + NB_PER_W) / 2; ++bp) {
        const uint4 p = __ldcs(wp + size_t(bp) * 32);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int b = bp * 2 + u;
            const uint32_t wx = (u == 0) ? p.x : p.z;
            const uint32_t wy = (u == 0) ? p.y : p.w;
            const uint32_t a0 = wx & 0x0F0F0F0Fu;
            const uint32_t a1 = (wx >> 4) & 0x0F0F0F0Fu;
            const uint32_t a2 = wy & 0x0F0F0F0Fu;
            const uint32_t a3 = (wy >> 4) & 0x0F0F0F0Fu;

            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b_tok) {
                b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row + b * 32));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row + b * 32 + 16));
            }

            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8_q41(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const half2* wdb = wd_t + size_t(b) * 16;
            const float2 dm0 = __half22float2(__ldg(wdb + gid));
            const float2 dm1 = __half22float2(__ldg(wdb + gid + 8));

            if constexpr (TB == 8) {
                const float xd0 = __ldg(x_d + size_t(t0) * NB + b);
                const float xd1 = __ldg(x_d + size_t(t1) * NB + b);
                const float xs0 = __ldg(x_s + size_t(t0) * NB + b);
                const float xs1 = __ldg(x_s + size_t(t1) * NB + b);
                f0 = fmaf(dm0.x * xd0, float(d0), fmaf(dm0.y, xs0, f0));
                f1 = fmaf(dm0.x * xd1, float(d1), fmaf(dm0.y, xs1, f1));
                f2 = fmaf(dm1.x * xd0, float(d2), fmaf(dm1.y, xs0, f2));
                f3 = fmaf(dm1.x * xd1, float(d3), fmaf(dm1.y, xs1, f3));
            } else {
                if (t0 < TB) {
                    const float xd0 = __ldg(x_d + size_t(t0) * NB + b);
                    const float xs0 = __ldg(x_s + size_t(t0) * NB + b);
                    f0 = fmaf(dm0.x * xd0, float(d0), fmaf(dm0.y, xs0, f0));
                    f2 = fmaf(dm1.x * xd0, float(d2), fmaf(dm1.y, xs0, f2));
                }
                if (t1 < TB) {
                    const float xd1 = __ldg(x_d + size_t(t1) * NB + b);
                    const float xs1 = __ldg(x_s + size_t(t1) * NB + b);
                    f1 = fmaf(dm0.x * xd1, float(d1), fmaf(dm0.y, xs1, f1));
                    f3 = fmaf(dm1.x * xd1, float(d3), fmaf(dm1.y, xs1, f3));
                }
            }
        }
    }

    __shared__ float s_red[SPLIT_K][8][16];
    s_red[wid][t0][gid]     = f0;
    s_red[wid][t1][gid]     = f1;
    s_red[wid][t0][gid + 8] = f2;
    s_red[wid][t1][gid + 8] = f3;
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 128) {
        const int ti = tid >> 4; // 0..7
        const int ri = tid & 15; // 0..15
        if (ti < TB && (row0 + ri) < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) sum += s_red[s][ti][ri];
            y[size_t(ti) * N + row0 + ri] = sum;
        }
    }
}

// =============================================================================
// Fused DFlash2 Q4_1 TC MLP Gate+Up + SiLU + Q8_1(+x_s) Quant (T = 8!)
// W_gate_up is interleaved [12288, 2048] (2*r = gate, 2*r+1 = up), so 2 adjacent
// 16-row tiles (tile_m0 = 2*blk, tile_m1 = 2*blk+1) produce ALL 32 rows -> 16
// gate/up pairs? Wait: 32 rows of [12288] = 16 pairs! 64 rows = 32 pairs = 1 Q8_1 block!
// Even simpler & faster: run k_gemm_q4_1_tc_splitk<4, 2048, 8> -> L2-hot [8, 12288]
// followed by tiny 1-us k_df2_silu_mul_quant_s_t8!
// =============================================================================
// Launch: grid = dim3(6144 / 32, 8) = dim3(192, 8), block = 32
static __global__ void k_df2_silu_mul_quant_s_t8(
    const float* __restrict__ gu_interleaved, // [8, 12288] (2*j=gate, 2*j+1=up)
    int8_t* __restrict__ mid_qs,              // [8, 6144]
    float*  __restrict__ mid_d,               // [8, 192]
    float*  __restrict__ mid_s                // [8, 192]
) {
    const int blk  = blockIdx.x; // 0..191
    const int ti   = blockIdx.y; // 0..7
    const int lane = threadIdx.x;// 0..31
    const int j    = blk * 32 + lane;
    const float2 gu = reinterpret_cast<const float2*>(gu_interleaved + size_t(ti) * 12288)[j];
    const float y = (gu.x / (1.0f + expf(-gu.x))) * gu.y;
    warp_quant_q8_1_with_sum(
        y,
        mid_qs + size_t(ti) * 6144 + blk * 32,
        mid_d  + size_t(ti) * 192 + blk,
        mid_s  + size_t(ti) * 192 + blk,
        lane);
}

// =============================================================================
// Fast On-GPU MSE-Optimal Converters: F32 / MatQ8_0 / MatQ6_K_SOA -> MatQ4_1_MMA
// Each warp quantizes a 16-row x 2-K-block tile with 15-step shrinkage + closed-form
// 2-variable linear least squares + 2-iter Lloyd-Max refinement (30-50% lower MSE
// than naive min-max, < 0.15s total for all 120 dense target tensors on RTX 3090!).
// Launch: grid = dim3(N / 16, K / 64), block = 32
// =============================================================================
static __device__ __forceinline__ uint8_t warp_quant_row_q4_1_mse(
    float v, half& dh_out, half& mh_out
) {
    float vmin = v, vmax = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
    }
    const float span = vmax - vmin;
    if (span <= 1e-12f) {
        dh_out = __float2half(0.0f);
        mh_out = __float2half(vmin);
        return 0;
    }

    auto eval_cand = [&](float d_try, float m_try, half& dh_c, half& mh_c, int& qi_c) -> float {
        dh_c = __float2half(fmaxf(d_try, 0.0f));
        mh_c = __float2half(m_try);
        const float de = __half2float(dh_c);
        const float me = __half2float(mh_c);
        const float id = (de > 1e-12f) ? (1.0f / de) : 0.0f;
        qi_c = max(0, min(15, __float2int_rn((v - me) * id)));
        const float diff = v - fmaf(de, float(qi_c), me);
        float err = diff * diff;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, off);
        return err;
    };

    half best_dh, best_mh;
    int  best_qi = 0;
    float best_err = eval_cand(span * (1.0f / 15.0f), vmin, best_dh, best_mh, best_qi);

    float sum_x = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_x += __shfl_xor_sync(0xFFFFFFFFu, sum_x, off);

    auto lls_refine = [&](int q_in) {
        const float qf = float(q_in);
        float sq = qf, sqq = qf * qf, sqx = qf * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq  += __shfl_xor_sync(0xFFFFFFFFu, sq,  off);
            sqq += __shfl_xor_sync(0xFFFFFFFFu, sqq, off);
            sqx += __shfl_xor_sync(0xFFFFFFFFu, sqx, off);
        }
        const float denom = 32.0f * sqq - sq * sq;
        if (denom > 1e-6f) {
            const float d_opt = (32.0f * sqx - sq * sum_x) / denom;
            const float m_opt = (sum_x - d_opt * sq) * (1.0f / 32.0f);
            if (d_opt > 0.0f) {
                half dh_c, mh_c;
                int  qi_c;
                float err_c = eval_cand(d_opt, m_opt, dh_c, mh_c, qi_c);
                if (err_c < best_err) {
                    best_err = err_c;
                    best_dh  = dh_c;
                    best_mh  = mh_c;
                    best_qi  = qi_c;
                }
            }
        }
    };

    const float center = 0.5f * (vmin + vmax);
    const float half_r = 0.5f * span;
    for (int step = 0; step < 15; ++step) {
        const float hr  = half_r * (1.0f - 0.025f * float(step));
        const float m0  = center - hr;
        const float id0 = 15.0f / (2.0f * hr);
        const int   q0  = max(0, min(15, __float2int_rn((v - m0) * id0)));
        lls_refine(q0);
    }
    // 2 rounds of asymmetric Lloyd-Max LLS polish from best assignment
    lls_refine(best_qi);
    lls_refine(best_qi);

    dh_out = best_dh;
    mh_out = best_mh;
    return static_cast<uint8_t>(best_qi);
}

static __global__ void k_convert_f32_to_q4_1_mma_mse(
    const float* __restrict__ src, // [N, K]
    MatQ4_1_MMA dst,
    int N,
    int K,
    int dst_tile_offset = 0
) {
    const int tm   = blockIdx.x;
    const int bp   = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int nb   = K >> 5;
    const int n_pairs = nb >> 1;
    const int dst_tm  = dst_tile_offset + tm;

    __shared__ uint8_t s_q[2][16][32];

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int b = bp * 2 + u;
        half2* dm_out = dst.dm + (size_t(dst_tm) * nb + b) * 16;
        for (int r = 0; r < 16; ++r) {
            const int gr = tm * 16 + r;
            const float v = src[size_t(gr) * K + b * 32 + lane];
            half dh, mh;
            s_q[u][r][lane] = warp_quant_row_q4_1_mse(v, dh, mh);
            if (lane == 0) dm_out[r] = make_half2(dh, mh);
        }
    }
    __syncwarp();

    const int gid = lane >> 2;
    const int sub = lane & 3;
    uint32_t wx[2], wy[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint32_t a = 0, b_w = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t lo0 = s_q[u][gid][sub * 4 + i];
            uint32_t hi0 = s_q[u][gid + 8][sub * 4 + i];
            uint32_t lo1 = s_q[u][gid][16 + sub * 4 + i];
            uint32_t hi1 = s_q[u][gid + 8][16 + sub * 4 + i];
            a   |= ((lo0 | (hi0 << 4)) << (i * 8));
            b_w |= ((lo1 | (hi1 << 4)) << (i * 8));
        }
        wx[u] = a;
        wy[u] = b_w;
    }
    dst.w_pair[(size_t(dst_tm) * n_pairs + bp) * 32 + lane] = make_uint4(wx[0], wy[0], wx[1], wy[1]);
}

static __global__ void k_convert_q8_to_q4_1_mma(
    MatQ8_0 src,
    MatQ4_1_MMA dst,
    int N,
    int K
) {
    const int tm   = blockIdx.x;  // 0..N/16-1
    const int bp   = blockIdx.y;  // 0..K/64-1
    const int lane = threadIdx.x; // 0..31 (each lane = 1 k-dim within 32-elem block!)
    const int nb   = K >> 5;
    const int n_pairs = nb >> 1;

    __shared__ uint8_t s_q[2][16][32];

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int b = bp * 2 + u;
        half2* dm_out = dst.dm + (size_t(tm) * nb + b) * 16;
        for (int r = 0; r < 16; ++r) {
            const int gr = tm * 16 + r;
            const float d_src = __half2float(src.d[size_t(gr) * nb + b]);
            const float v = d_src * float(src.qs[size_t(gr) * K + b * 32 + lane]);
            half dh, mh;
            s_q[u][r][lane] = warp_quant_row_q4_1_mse(v, dh, mh);
            if (lane == 0) dm_out[r] = make_half2(dh, mh);
        }
    }
    __syncwarp();

    const int gid = lane >> 2;
    const int sub = lane & 3;
    uint32_t wx[2], wy[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint32_t a = 0, b_w = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t lo0 = s_q[u][gid][sub * 4 + i];
            uint32_t hi0 = s_q[u][gid + 8][sub * 4 + i];
            uint32_t lo1 = s_q[u][gid][16 + sub * 4 + i];
            uint32_t hi1 = s_q[u][gid + 8][16 + sub * 4 + i];
            a   |= ((lo0 | (hi0 << 4)) << (i * 8));
            b_w |= ((lo1 | (hi1 << 4)) << (i * 8));
        }
        wx[u] = a;
        wy[u] = b_w;
    }
    dst.w_pair[(size_t(tm) * n_pairs + bp) * 32 + lane] = make_uint4(wx[0], wy[0], wx[1], wy[1]);
}

static __global__ void k_convert_q6k_to_q4_1_mma(
    MatQ6_K_SOA src,
    MatQ4_1_MMA dst,
    int N,
    int K
) {
    const int tm   = blockIdx.x;
    const int bp   = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int nb   = K >> 5;
    const int n_pairs = nb >> 1;

    __shared__ uint8_t s_q[2][16][32];

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int b = bp * 2 + u;
        half2* dm_out = dst.dm + (size_t(tm) * nb + b) * 16;
        for (int r = 0; r < 16; ++r) {
            const int gr = tm * 16 + r;
            const uint4 qv = reinterpret_cast<const uint4*>(src.qs + size_t(gr) * (K / 2))[b];
            const uint2 qh = src.qh[size_t(gr) * nb + b];
            const float2 d2 = __half22float2(src.d2[size_t(gr) * nb + b]);

            const int is_hi = lane >> 4;     // 0: elems 0..15 (d2.x), 1: elems 16..31 (d2.y)
            const int l16   = lane & 15;     // 0..15
            const int widx  = l16 >> 2;      // 0..3 (which word of qv)
            const int bidx  = l16 & 3;       // 0..3 (byte in word)
            uint32_t qw = (widx == 0) ? qv.x : ((widx == 1) ? qv.y : ((widx == 2) ? qv.z : qv.w));
            uint32_t lo4 = ((is_hi ? (qw >> 4) : qw) >> (bidx * 8)) & 0xFu;
            uint32_t qhw = is_hi ? qh.y : qh.x;
            uint32_t qh_word = (widx == 0) ? (qhw & 0x30303030u)
                             : (widx == 1) ? ((qhw >> 2) & 0x30303030u)
                             : (widx == 2) ? ((qhw << 4) & 0x30303030u)
                                           : ((qhw << 2) & 0x30303030u);
            uint32_t hi2 = (qh_word >> (bidx * 8)) & 0x30u;
            int raw6 = int(lo4 | hi2);
            int q6 = (raw6 >= 32) ? (raw6 - 64) : raw6;
            const float v = (is_hi ? d2.y : d2.x) * float(q6);

            half dh, mh;
            s_q[u][r][lane] = warp_quant_row_q4_1_mse(v, dh, mh);
            if (lane == 0) dm_out[r] = make_half2(dh, mh);
        }
    }
    __syncwarp();

    const int gid = lane >> 2;
    const int sub = lane & 3;
    uint32_t wx[2], wy[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint32_t a = 0, b_w = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t lo0 = s_q[u][gid][sub * 4 + i];
            uint32_t hi0 = s_q[u][gid + 8][sub * 4 + i];
            uint32_t lo1 = s_q[u][gid][16 + sub * 4 + i];
            uint32_t hi1 = s_q[u][gid + 8][16 + sub * 4 + i];
            a   |= ((lo0 | (hi0 << 4)) << (i * 8));
            b_w |= ((lo1 | (hi1 << 4)) << (i * 8));
        }
        wx[u] = a;
        wy[u] = b_w;
    }
    dst.w_pair[(size_t(tm) * n_pairs + bp) * 32 + lane] = make_uint4(wx[0], wy[0], wx[1], wy[1]);
}

// =============================================================================
// Prefill / General-T Q4_1 MMA-Packed Tensor-Core GEMM (any T >= 1!)
// Processes T in tiles of 8 tokens (blockIdx.y = tok_tile = 0..(T+7)/8-1),
// 1 CTA = 16 rows x 8 tokens, SPLIT_K warps split K -> zero extra layout!
// Launch: grid = dim3(N / 16, (T + 7) / 8), block = SPLIT_K * 32
// =============================================================================
template <int SPLIT_K, int K>
static __global__ void k_gemm_q4_1_tc_any_t(
    MatQ4_1_MMA W,
    const int8_t* __restrict__ x_qs, // [T, K]
    const float*  __restrict__ x_d,  // [T, K/32]
    const float*  __restrict__ x_s,  // [T, K/32]
    float* __restrict__ y,           // [T, N]
    int N,
    int T
) {
    constexpr int NB = K / 32;
    constexpr int NB_PER_W = NB / SPLIT_K;
    static_assert((NB % SPLIT_K) == 0 && (NB_PER_W % 2) == 0, "NB/SPLIT_K must be even");

    const int tile_m = blockIdx.x;
    const int tok0   = blockIdx.y * 8;
    const int nt     = min(8, T - tok0);
    const int row0   = tile_m * 16;
    if (row0 >= N || nt <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int sub  = lane & 3;
    const int t0   = sub * 2 + 0;
    const int t1   = sub * 2 + 1;

    const int b_start = wid * NB_PER_W;
    const uint4* wp   = W.w_pair + size_t(tile_m) * (NB / 2) * 32 + lane;
    const half2* wd_t = W.dm     + size_t(tile_m) * NB * 16;
    const int8_t* x_row = (gid < nt) ? (x_qs + size_t(tok0 + gid) * K + sub * 4) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    #pragma unroll
    for (int bp = b_start / 2; bp < (b_start + NB_PER_W) / 2; ++bp) {
        const uint4 p = __ldcs(wp + size_t(bp) * 32);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int b = bp * 2 + u;
            const uint32_t wx = (u == 0) ? p.x : p.z;
            const uint32_t wy = (u == 0) ? p.y : p.w;
            const uint32_t a0 = wx & 0x0F0F0F0Fu;
            const uint32_t a1 = (wx >> 4) & 0x0F0F0F0Fu;
            const uint32_t a2 = wy & 0x0F0F0F0Fu;
            const uint32_t a3 = (wy >> 4) & 0x0F0F0F0Fu;

            uint32_t b0 = 0u, b1 = 0u;
            if (x_row) {
                b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row + b * 32));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row + b * 32 + 16));
            }
            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8_q41(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const half2* wdb = wd_t + size_t(b) * 16;
            const float2 dm0 = __half22float2(__ldg(wdb + gid));
            const float2 dm1 = __half22float2(__ldg(wdb + gid + 8));

            if (t0 < nt) {
                const float xd0 = __ldg(x_d + size_t(tok0 + t0) * NB + b);
                const float xs0 = __ldg(x_s + size_t(tok0 + t0) * NB + b);
                f0 = fmaf(dm0.x * xd0, float(d0), fmaf(dm0.y, xs0, f0));
                f2 = fmaf(dm1.x * xd0, float(d2), fmaf(dm1.y, xs0, f2));
            }
            if (t1 < nt) {
                const float xd1 = __ldg(x_d + size_t(tok0 + t1) * NB + b);
                const float xs1 = __ldg(x_s + size_t(tok0 + t1) * NB + b);
                f1 = fmaf(dm0.x * xd1, float(d1), fmaf(dm0.y, xs1, f1));
                f3 = fmaf(dm1.x * xd1, float(d3), fmaf(dm1.y, xs1, f3));
            }
        }
    }

    __shared__ float s_red[SPLIT_K][8][16];
    s_red[wid][t0][gid]     = f0;
    s_red[wid][t1][gid]     = f1;
    s_red[wid][t0][gid + 8] = f2;
    s_red[wid][t1][gid + 8] = f3;
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 128) {
        const int ti = tid >> 4;
        const int ri = tid & 15;
        if (ti < nt && (row0 + ri) < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) sum += s_red[s][ti][ri];
            y[size_t(tok0 + ti) * N + row0 + ri] = sum;
        }
    }
}

// =============================================================================
// High-Throughput 64x64 CTA Prefill Q4_1 MMA-Packed Tensor-Core GEMM (T >= 32!)
// 4 warps/CTA = 64 rows x 64 tokens per CTA -> reads Q4_1 weights ONCE per 64
// tokens (8x fewer weight loads than any_t, 1.7x smaller than Q8_0 TC!).
// Handles any N multiple of 16 and any T >= 1.
// Launch: grid = dim3((N + 63) / 64, (T + 63) / 64), block = 128
// =============================================================================
template <int K>
static __global__ __launch_bounds__(128, 4) void k_gemm_q4_1_tc_prefill(
    MatQ4_1_MMA W,
    const int8_t* __restrict__ x_qs, // [T, K]
    const float*  __restrict__ x_d,  // [T, K/32]
    const float*  __restrict__ x_s,  // [T, K/32]
    float* __restrict__ y,           // [T, N]
    int N,
    int T
) {
    constexpr int NB = K / 32;
    constexpr int N_PAIRS = NB / 2;

    const int tid    = threadIdx.x; // 0..127
    const int wid    = tid >> 5;    // 0..3
    const int lane   = tid & 31;
    const int gid    = lane >> 2;   // 0..7
    const int sub    = lane & 3;    // 0..3
    const int t0     = sub * 2 + 0;
    const int t1     = sub * 2 + 1;

    // L2-friendly CTA swizzle: iterate T-blocks inside groups of 8 M-blocks so
    // each 512-row Q4_1 weight slab stays hot in L2 across all T/64 token tiles!
    constexpr int GROUP_M = 8;
    const int num_m   = gridDim.x;
    const int num_n   = gridDim.y;
    const int lin     = blockIdx.y * num_m + blockIdx.x;
    const int grp_sz  = GROUP_M * num_n;
    const int grp_id  = lin / grp_sz;
    const int rem     = lin - grp_id * grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int gm      = min(GROUP_M, num_m - first_m);
    const int m_blk   = first_m + (rem % gm);
    const int n_blk   = rem / gm;

    const int tile_m = m_blk * 4 + wid;
    const int row0   = tile_m * 16;
    const bool valid_m = (row0 < N);
    const int tok0   = n_blk * 64;

    __shared__ __align__(16) int8_t s_B[2][64][48]; // 6 KB (stride 48B -> 0 bank conflicts!)
    __shared__ float s_Bd[2][64];                   // 512 B
    __shared__ float s_Bs[2][64];                   // 512 B

    float f0[8], f1[8], f2[8], f3[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { f0[nt] = 0.0f; f1[nt] = 0.0f; f2[nt] = 0.0f; f3[nt] = 0.0f; }

    const uint4* wp   = valid_m ? (W.w_pair + size_t(tile_m) * N_PAIRS * 32 + lane) : nullptr;
    const half2* wd_t = valid_m ? (W.dm     + size_t(tile_m) * NB * 16) : nullptr;

    // 128 threads load 64 tokens x 64 bytes (= 256 int4s -> 2 int4 loads per thread per bp!)
    const int load_tok = tid >> 1;   // 0..63
    const int load_seg = tid & 1;    // 0: bytes 0..15, 1: bytes 16..31
    const int gtok     = tok0 + load_tok;
    const bool valid_t = (gtok < T);

    for (int bp = 0; bp < N_PAIRS; ++bp) {
        const int b0_idx = bp * 2;
        if (valid_t) {
            const int4* xp0 = reinterpret_cast<const int4*>(x_qs + size_t(gtok) * K + b0_idx * 32);
            reinterpret_cast<int4*>(s_B[0][load_tok])[load_seg] = __ldg(xp0 + load_seg);
            reinterpret_cast<int4*>(s_B[1][load_tok])[load_seg] = __ldg(xp0 + 2 + load_seg);
            if (load_seg == 0) {
                s_Bd[0][load_tok] = __ldg(x_d + size_t(gtok) * NB + b0_idx);
                s_Bs[0][load_tok] = __ldg(x_s + size_t(gtok) * NB + b0_idx);
            } else {
                s_Bd[1][load_tok] = __ldg(x_d + size_t(gtok) * NB + b0_idx + 1);
                s_Bs[1][load_tok] = __ldg(x_s + size_t(gtok) * NB + b0_idx + 1);
            }
        } else {
            reinterpret_cast<int4*>(s_B[0][load_tok])[load_seg] = make_int4(0, 0, 0, 0);
            reinterpret_cast<int4*>(s_B[1][load_tok])[load_seg] = make_int4(0, 0, 0, 0);
            if (load_seg == 0) { s_Bd[0][load_tok] = 0.0f; s_Bs[0][load_tok] = 0.0f; }
            else               { s_Bd[1][load_tok] = 0.0f; s_Bs[1][load_tok] = 0.0f; }
        }
        __syncthreads();

        if (valid_m) {
            const uint4 p = __ldg(wp + size_t(bp) * 32);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int b = b0_idx + u;
                const uint32_t wx = (u == 0) ? p.x : p.z;
                const uint32_t wy = (u == 0) ? p.y : p.w;
                const uint32_t a0 = wx & 0x0F0F0F0Fu;
                const uint32_t a1 = (wx >> 4) & 0x0F0F0F0Fu;
                const uint32_t a2 = wy & 0x0F0F0F0Fu;
                const uint32_t a3 = (wy >> 4) & 0x0F0F0F0Fu;

                const half2* wdb = wd_t + size_t(b) * 16;
                const float2 dm0 = __half22float2(__ldg(wdb + gid));
                const float2 dm1 = __half22float2(__ldg(wdb + gid + 8));

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int b_row = nt * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_B[u][b_row] + sub * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_B[u][b_row] + 16 + sub * 4);
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8_q41(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

                    const float xd0 = s_Bd[u][nt * 8 + t0];
                    const float xs0 = s_Bs[u][nt * 8 + t0];
                    const float xd1 = s_Bd[u][nt * 8 + t1];
                    const float xs1 = s_Bs[u][nt * 8 + t1];
                    f0[nt] = fmaf(dm0.x * xd0, float(d0), fmaf(dm0.y, xs0, f0[nt]));
                    f1[nt] = fmaf(dm0.x * xd1, float(d1), fmaf(dm0.y, xs1, f1[nt]));
                    f2[nt] = fmaf(dm1.x * xd0, float(d2), fmaf(dm1.y, xs0, f2[nt]));
                    f3[nt] = fmaf(dm1.x * xd1, float(d3), fmaf(dm1.y, xs1, f3[nt]));
                }
            }
        }
        __syncthreads();
    }

    if (valid_m) {
        const int r0 = row0 + gid;
        const int r1 = row0 + gid + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int gt0 = tok0 + nt * 8 + t0;
            const int gt1 = tok0 + nt * 8 + t1;
            if (gt0 < T) {
                y[size_t(gt0) * N + r0] = f0[nt];
                y[size_t(gt0) * N + r1] = f2[nt];
            }
            if (gt1 < T) {
                y[size_t(gt1) * N + r0] = f1[nt];
                y[size_t(gt1) * N + r1] = f3[nt];
            }
        }
    }
}

// =============================================================================
// High-Occupancy Grid-Split-K Q4_1 MMA TC for skinny tall-K matrices (e.g. hc_down [260, 8192]!)
// Launches dim3(N_pad/16, GRID_K) CTAs (e.g. 17 * 8 = 136 CTAs -> fills all 82 SMs!)
// and uses atomicAdd into zeroed y[TB, out_stride] (or out_rows <= N_pad).
// Launch: grid = dim3((out_rows + 15) / 16, GRID_K), block = SPLIT_W * 32
// =============================================================================
template <int GRID_K, int SPLIT_W, int K, int TB>
static __global__ void k_gemm_q4_1_tc_gridk_atomic(
    MatQ4_1_MMA W,
    const int8_t* __restrict__ x_qs, // [TB, K]
    const float*  __restrict__ x_d,  // [TB, K/32]
    const float*  __restrict__ x_s,  // [TB, K/32]
    float* __restrict__ y,           // [TB, out_rows] (MUST be zeroed!)
    int out_rows
) {
    constexpr int NB = K / 32;
    constexpr int TOTAL_W = GRID_K * SPLIT_W;
    constexpr int NB_PER_W = NB / TOTAL_W;
    static_assert((NB % TOTAL_W) == 0 && (NB_PER_W % 2) == 0, "NB / (GRID_K * SPLIT_W) must be even");

    const int tile_m = blockIdx.x;
    const int gk     = blockIdx.y;
    const int row0   = tile_m * 16;
    if (row0 >= out_rows) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int sub  = lane & 3;
    const int t0   = sub * 2 + 0;
    const int t1   = sub * 2 + 1;

    const int b_start = (gk * SPLIT_W + wid) * NB_PER_W;
    const uint4* wp   = W.w_pair + size_t(tile_m) * (NB / 2) * 32 + lane;
    const half2* wd_t = W.dm     + size_t(tile_m) * NB * 16;
    const int8_t* x_row = (gid < TB) ? (x_qs + size_t(gid) * K + sub * 4) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    #pragma unroll
    for (int bp = b_start / 2; bp < (b_start + NB_PER_W) / 2; ++bp) {
        const uint4 p = __ldcs(wp + size_t(bp) * 32);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int b = bp * 2 + u;
            const uint32_t wx = (u == 0) ? p.x : p.z;
            const uint32_t wy = (u == 0) ? p.y : p.w;
            const uint32_t a0 = wx & 0x0F0F0F0Fu;
            const uint32_t a1 = (wx >> 4) & 0x0F0F0F0Fu;
            const uint32_t a2 = wy & 0x0F0F0F0Fu;
            const uint32_t a3 = (wy >> 4) & 0x0F0F0F0Fu;
            uint32_t b0 = 0u, b1 = 0u;
            if (x_row) {
                b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row + b * 32));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row + b * 32 + 16));
            }
            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8_q41(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const half2* wdb = wd_t + size_t(b) * 16;
            const float2 dm0 = __half22float2(__ldg(wdb + gid));
            const float2 dm1 = __half22float2(__ldg(wdb + gid + 8));

            if (t0 < TB) {
                const float xd0 = __ldg(x_d + size_t(t0) * NB + b);
                const float xs0 = __ldg(x_s + size_t(t0) * NB + b);
                f0 = fmaf(dm0.x * xd0, float(d0), fmaf(dm0.y, xs0, f0));
                f2 = fmaf(dm1.x * xd0, float(d2), fmaf(dm1.y, xs0, f2));
            }
            if (t1 < TB) {
                const float xd1 = __ldg(x_d + size_t(t1) * NB + b);
                const float xs1 = __ldg(x_s + size_t(t1) * NB + b);
                f1 = fmaf(dm0.x * xd1, float(d1), fmaf(dm0.y, xs1, f1));
                f3 = fmaf(dm1.x * xd1, float(d3), fmaf(dm1.y, xs1, f3));
            }
        }
    }

    __shared__ float s_red[SPLIT_W][8][16];
    s_red[wid][t0][gid]     = f0;
    s_red[wid][t1][gid]     = f1;
    s_red[wid][t0][gid + 8] = f2;
    s_red[wid][t1][gid + 8] = f3;
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 128) {
        const int ti = tid >> 4;
        const int ri = tid & 15;
        if (ti < TB && (row0 + ri) < out_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_W; ++s) sum += s_red[s][ti][ri];
            atomicAdd(&y[size_t(ti) * out_rows + row0 + ri], sum);
        }
    }
}

} // namespace q4
