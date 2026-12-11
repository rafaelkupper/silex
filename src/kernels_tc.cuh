#pragma once

#include "kernels_q8.cuh"
#include "quant_nvfp4.cuh"
#include "quant_soa.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

// =============================================================================
// SM86 INT8 Tensor Core Q8_0 x Q8_1 GEMM: Y[T, N] = X_q8[T, K] @ W[N, K]^T
// Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 directly on K=32 Q8 blocks!
// Zero dequant buffer, zero cuBLAS dependency, mathematically exact to __dp4a!
// =============================================================================

static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
}

static __device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
}

// 64x64 CTA tile (4 warps = 128 threads, K_TILE=64 double-block unroll, L2-swizzled, __ldg!)
// Launch: grid = dim3((N + 63) / 64, (T + 63) / 64), block = 128
template <int K>
__global__ __launch_bounds__(128, 4) void k_gemm_q8_tc_m16n8k32(
    MatQ8_0 W,                         // [N, K]
    const int8_t* __restrict__ x_qs,   // [T, K]
    const float*  __restrict__ x_d,    // [T, K / 32]
    float* __restrict__ y,             // [T, N]
    int N,
    int T
) {
    constexpr int n_blocks = K >> 5;
    static_assert((n_blocks & 1) == 0, "K must be a multiple of 64 for double-block Q8 TC GEMM");

    // L2-friendly CTA swizzle: sweep T-blocks across groups of 8 M-blocks so each
    // 512-row weight slab stays hot in L2 across all T/64 token tiles!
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

    // Pad stride to 48 bytes (multiple of 16B for int4 STS.128 AND avoids 32-bank conflicts!)
    __shared__ __align__(16) int8_t s_A[2][64][48];
    __shared__ __align__(16) int8_t s_B[2][64][48];
    __shared__ float s_Ad[2][64];
    __shared__ float s_Bd[2][64];

    const int tid  = threadIdx.x;       // 0..127
    const int wid  = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int wm   = (wid >> 1) * 32;   // warp M offset: 0 or 32
    const int wn   = (wid & 1)  * 32;   // warp N offset: 0 or 32

    const int row0 = m_blk * 64;
    const int tok0 = n_blk * 64;

    const int g = lane >> 2;  // 0..7
    const int c = lane & 3;   // 0..3

    const int load_row = tid >> 1;      // 0..63
    const int load_hl  = (tid & 1) * 16;// 0 or 16

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    const int g_row = row0 + load_row;
    const int g_tok = tok0 + load_row;
    const bool valid_r = (g_row < N);
    const bool valid_t = (g_tok < T);

    for (int b0 = 0; b0 < n_blocks; b0 += 2) {
        // 1. Load 64x64 tile of W.qs (2 K-blocks = 64B coalesced per row!) and 2x64 scales
        if (valid_r) {
            const int4* wp = reinterpret_cast<const int4*>(W.qs + size_t(g_row) * K + b0 * 32);
            *reinterpret_cast<int4*>(&s_A[0][load_row][load_hl]) = __ldg(wp + (tid & 1));
            *reinterpret_cast<int4*>(&s_A[1][load_row][load_hl]) = __ldg(wp + 2 + (tid & 1));
            if ((tid & 1) == 0) {
                s_Ad[0][load_row] = __half2float(__ldg(W.d + size_t(g_row) * n_blocks + b0));
            } else {
                s_Ad[1][load_row] = __half2float(__ldg(W.d + size_t(g_row) * n_blocks + b0 + 1));
            }
        } else {
            *reinterpret_cast<int4*>(&s_A[0][load_row][load_hl]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_A[1][load_row][load_hl]) = make_int4(0, 0, 0, 0);
            if ((tid & 1) == 0) s_Ad[0][load_row] = 0.0f;
            else                s_Ad[1][load_row] = 0.0f;
        }

        // 2. Load 64x64 tile of x_qs and 2x64 scales
        if (valid_t) {
            const int4* xp = reinterpret_cast<const int4*>(x_qs + size_t(g_tok) * K + b0 * 32);
            *reinterpret_cast<int4*>(&s_B[0][load_row][load_hl]) = __ldg(xp + (tid & 1));
            *reinterpret_cast<int4*>(&s_B[1][load_row][load_hl]) = __ldg(xp + 2 + (tid & 1));
            if ((tid & 1) == 0) {
                s_Bd[0][load_row] = __ldg(x_d + size_t(g_tok) * n_blocks + b0);
            } else {
                s_Bd[1][load_row] = __ldg(x_d + size_t(g_tok) * n_blocks + b0 + 1);
            }
        } else {
            *reinterpret_cast<int4*>(&s_B[0][load_row][load_hl]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_B[1][load_row][load_hl]) = make_int4(0, 0, 0, 0);
            if ((tid & 1) == 0) s_Bd[0][load_row] = 0.0f;
            else                s_Bd[1][load_row] = 0.0f;
        }
        __syncthreads();

        // 3. Execute 2 K-blocks x 8 SM86 INT8 Tensor Core mma.m16n8k32 instructions
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t a_reg[2][4];
            float    ad_reg[2][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm + mi * 16 + g;
                int r1 = r0 + 8;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&s_A[u][r0][c * 4]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&s_A[u][r1][c * 4]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&s_A[u][r0][c * 4 + 16]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&s_A[u][r1][c * 4 + 16]);
                ad_reg[mi][0] = s_Ad[u][r0];
                ad_reg[mi][1] = s_Ad[u][r1];
            }

            uint32_t b_reg[4][2];
            float    bd_reg[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int n0 = wn + ni * 8 + g;
                b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&s_B[u][n0][c * 4]);
                b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&s_B[u][n0][c * 4 + 16]);
                bd_reg[ni][0] = s_Bd[u][wn + ni * 8 + c * 2 + 0];
                bd_reg[ni][1] = s_Bd[u][wn + ni * 8 + c * 2 + 1];
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3,
                                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                    b_reg[ni][0], b_reg[ni][1]);
                    acc[mi][ni][0] = fmaf(ad_reg[mi][0] * bd_reg[ni][0], static_cast<float>(d0), acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(ad_reg[mi][0] * bd_reg[ni][1], static_cast<float>(d1), acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(ad_reg[mi][1] * bd_reg[ni][0], static_cast<float>(d2), acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(ad_reg[mi][1] * bd_reg[ni][1], static_cast<float>(d3), acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: write Y[t, row]
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = row0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int t0 = tok0 + wn + ni * 8 + c * 2;
            int t1 = t0 + 1;
            if (r0 < N) {
                if (t0 < T) y[size_t(t0) * N + r0] = acc[mi][ni][0];
                if (t1 < T) y[size_t(t1) * N + r0] = acc[mi][ni][1];
            }
            if (r1 < N) {
                if (t0 < T) y[size_t(t0) * N + r1] = acc[mi][ni][2];
                if (t1 < T) y[size_t(t1) * N + r1] = acc[mi][ni][3];
            }
        }
    }
}

// =============================================================================
// SM86 FP16 Tensor-Core Native Q6_K HC_Up Prefill:
//   gates[T, 8192] = SiLU(hc_lo[T, 256] * 0.25) @ W_up_q6k[8192, 256]^T
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 directly on exact
// 16-elem Q6_K half-block scales (d2.x / d2.y) with zero Q8_1 quantization error!
// Launch: grid = dim3(8192 / 64, (T + 63) / 64), block = 128
// =============================================================================
static __global__ __launch_bounds__(128, 4) void k_hc_up_q6k_tc_prefill(
    MatQ6_K_SOA W_up_q6k,            // [8192, 256]
    const float* __restrict__ hc_lo, // [T, lo_stride]
    int lo_stride,
    float* __restrict__ gates_out,   // [T, 8192]
    int T
) {
    // L2-friendly CTA swizzle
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

    const int row0 = m_blk * 64;
    const int tok0 = n_blk * 64;

    // 2 blocks of 32 K-elements = 64 halves/row; stride 40 halves (80B) -> 0 bank conflicts!
    __shared__ __align__(16) half s_A[2][64][40];
    __shared__ __align__(16) half s_B[2][64][40];

    const int tid  = threadIdx.x;       // 0..127
    const int wid  = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int wm   = (wid >> 1) * 32;   // 0 or 32
    const int wn   = (wid & 1)  * 32;   // 0 or 32
    const int g    = lane >> 2;         // 0..7
    const int c    = lane & 3;          // 0..3

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    const int lr = tid >> 1; // 0..63
    const int bi = tid & 1;  // 0 or 1 (2 Q6_K sub-blocks per iter)
    const int g_row = row0 + lr;
    const int g_tok = tok0 + lr;

    auto unpack4_to_half = [](int w, float sc, half* dst) {
        int8_t b0 = static_cast<int8_t>(w);
        int8_t b1 = static_cast<int8_t>(w >> 8);
        int8_t b2 = static_cast<int8_t>(w >> 16);
        int8_t b3 = static_cast<int8_t>(w >> 24);
        dst[0] = __float2half(float(b0) * sc);
        dst[1] = __float2half(float(b1) * sc);
        dst[2] = __float2half(float(b2) * sc);
        dst[3] = __float2half(float(b3) * sc);
    };

    for (int b0 = 0; b0 < 8; b0 += 2) {
        const int b = b0 + bi;
        // 1. Dequant Q6_K row (lr, b) into 32 halves in s_A[bi][lr][0..31]
        {
            const uint4  qv = __ldg(reinterpret_cast<const uint4*>(W_up_q6k.qs + size_t(g_row) * 128ULL) + b);
            const uint2  qh = __ldg(W_up_q6k.qh + size_t(g_row) * 8ULL + b);
            const float2 d2 = __half22float2(__ldg(W_up_q6k.d2 + size_t(g_row) * 8ULL + b));
            half* dst = s_A[bi][lr];
            unpack4_to_half(q6_sext4((qv.x & 0x0F0F0F0Fu) | (qh.x & 0x30303030u)),          d2.x, dst + 0);
            unpack4_to_half(q6_sext4((qv.y & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u)),   d2.x, dst + 4);
            unpack4_to_half(q6_sext4((qv.z & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u)),   d2.x, dst + 8);
            unpack4_to_half(q6_sext4((qv.w & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u)),   d2.x, dst + 12);
            unpack4_to_half(q6_sext4(((qv.x >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u)),        d2.y, dst + 16);
            unpack4_to_half(q6_sext4(((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u)), d2.y, dst + 20);
            unpack4_to_half(q6_sext4(((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u)), d2.y, dst + 24);
            unpack4_to_half(q6_sext4(((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u)), d2.y, dst + 28);
        }

        // 2. Load hc_lo[g_tok, b*32..b*32+31], apply SiLU(v * 0.25f) -> half into s_B[bi][lr][0..31]
        if (g_tok < T) {
            const float* src = hc_lo + size_t(g_tok) * lo_stride + b * 32;
            half* dst = s_B[bi][lr];
            #pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                float4 fv = __ldg(reinterpret_cast<const float4*>(src) + k4);
                float v0 = fv.x * 0.25f, v1 = fv.y * 0.25f, v2 = fv.z * 0.25f, v3 = fv.w * 0.25f;
                dst[k4 * 4 + 0] = __float2half(v0 / (1.0f + expf(-v0)));
                dst[k4 * 4 + 1] = __float2half(v1 / (1.0f + expf(-v1)));
                dst[k4 * 4 + 2] = __float2half(v2 / (1.0f + expf(-v2)));
                dst[k4 * 4 + 3] = __float2half(v3 / (1.0f + expf(-v3)));
            }
        } else {
            half* dst = s_B[bi][lr];
            #pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                *reinterpret_cast<uint2*>(dst + k4 * 4) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 3. 4 FP16 mma.m16n8k16 steps (2 blocks x 2 halves of 16)
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k0 = kh * 16;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r0 = wm + mi * 16 + g;
                    int r1 = r0 + 8;
                    a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&s_A[u][r0][k0 + c * 2]);
                    a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&s_A[u][r1][k0 + c * 2]);
                    a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&s_A[u][r0][k0 + c * 2 + 8]);
                    a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&s_A[u][r1][k0 + c * 2 + 8]);
                }
                uint32_t b_reg[4][2];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int n0 = wn + ni * 8 + g;
                    b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&s_B[u][n0][k0 + c * 2]);
                    b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&s_B[u][n0][k0 + c * 2 + 8]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k16_f16(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            b_reg[ni][0], b_reg[ni][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 4. Store gates_out[t, row]
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = row0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int t0 = tok0 + wn + ni * 8 + c * 2;
            int t1 = t0 + 1;
            if (t0 < T) {
                gates_out[size_t(t0) * 8192 + r0] = acc[mi][ni][0];
                gates_out[size_t(t0) * 8192 + r1] = acc[mi][ni][2];
            }
            if (t1 < T) {
                gates_out[size_t(t1) * 8192 + r0] = acc[mi][ni][1];
                gates_out[size_t(t1) * 8192 + r1] = acc[mi][ni][3];
            }
        }
    }
}

// Grouped MoE Gate+Up+SiLU using SM86 INT8 Tensor Cores (parallel 64-tok tiles, 256 threads = 8 warps!)
// Launch: grid = dim3(512 / 32, max_tiles), block = 256
static __global__ __launch_bounds__(256, 3) void k_moe_prefill_tc_gate_up(
    MatQ8_0 W_gate_up_local,              // [exp_count * 1024, 2048] (2*r = gate, 2*r+1 = up)
    const int8_t*  __restrict__ x_qs,     // [T, 2048]
    const float*   __restrict__ x_d,      // [T, 64]
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_p0,
    const int32_t* __restrict__ tile_nt,
    const int32_t* __restrict__ n_tiles,
    const int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_hid_f32      // [total_pairs, 512]
) {
    const int ti = blockIdx.y;
    if (ti >= *n_tiles) return;

    const int le = tile_e[ti];
    const int p0 = tile_p0[ti];
    const int nt = tile_nt[ti];
    if (nt <= 0) return;

    __shared__ union {
        struct {
            __align__(16) int8_t Ag[2][32][48];
            __align__(16) int8_t Au[2][32][48];
            __align__(16) int8_t B[2][64][48];
        } ab;
        float g_out[32][64]; // 8 KB (overlays Ag/Au/B safely during epilogue!)
    } smem;
    __shared__ float s_Adg[2][32], s_Adu[2][32], s_Bd[2][64];
    __shared__ int32_t s_toks[64];

    const int tid   = threadIdx.x;       // 0..255
    const int wid   = tid >> 5;          // 0..7
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int c     = lane & 3;
    const int is_up = wid >> 2;          // 0=gate (warps 0..3), 1=up (warps 4..7)
    const int wm    = ((wid >> 1) & 1) * 16; // 0 or 16
    const int wn    = (wid & 1) * 32;    // 0 or 32

    const int row0 = blockIdx.x * 32;
    const size_t exp_row_base = size_t(le) * 1024;

    if (tid < 64) s_toks[tid] = (tid < nt) ? pair_tok[p0 + tid] : -1;
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    for (int b0 = 0; b0 < 64; b0 += 2) {
        {
            const int gu  = tid >> 7;
            const int rem = tid & 127;
            const int lr  = rem >> 2;
            const int s4  = rem & 3;
            const int bi  = s4 >> 1;
            const int hl  = (s4 & 1) * 16;
            const size_t gr = exp_row_base + size_t(row0 + lr) * 2 + gu;
            int4 v = __ldg(reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048 + b0 * 32) + s4);
            if (gu == 0) {
                *reinterpret_cast<int4*>(&smem.ab.Ag[bi][lr][hl]) = v;
                if ((s4 & 1) == 0) s_Adg[bi][lr] = __half2float(__ldg(W_gate_up_local.d + gr * 64 + b0 + bi));
            } else {
                *reinterpret_cast<int4*>(&smem.ab.Au[bi][lr][hl]) = v;
                if ((s4 & 1) == 0) s_Adu[bi][lr] = __half2float(__ldg(W_gate_up_local.d + gr * 64 + b0 + bi));
            }
        }
        {
            const int lt = tid >> 2;
            const int s4 = tid & 3;
            const int bi = s4 >> 1;
            const int hl = (s4 & 1) * 16;
            const int tk = s_toks[lt];
            if (tk >= 0) {
                *reinterpret_cast<int4*>(&smem.ab.B[bi][lt][hl]) =
                    __ldg(reinterpret_cast<const int4*>(x_qs + size_t(tk) * 2048 + b0 * 32) + s4);
                if ((s4 & 1) == 0) s_Bd[bi][lt] = __ldg(x_d + size_t(tk) * 64 + b0 + bi);
            } else {
                *reinterpret_cast<int4*>(&smem.ab.B[bi][lt][hl]) = make_int4(0, 0, 0, 0);
                if ((s4 & 1) == 0) s_Bd[bi][lt] = 0.0f;
            }
        }
        __syncthreads();

        const int r0 = wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int8_t (*sA)[48] = is_up ? smem.ab.Au[bi] : smem.ab.Ag[bi];
            const float*   sAd     = is_up ? s_Adu[bi] : s_Adg[bi];
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4 + 16]);
            float ad0 = sAd[r0], ad1 = sAd[r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j_base = wn + ni * 8;
                if (j_base < nt) {
                    int n0 = j_base + g;
                    uint32_t b0v = *reinterpret_cast<const uint32_t*>(&smem.ab.B[bi][n0][c * 4]);
                    uint32_t b1v = *reinterpret_cast<const uint32_t*>(&smem.ab.B[bi][n0][c * 4 + 16]);
                    float bd0 = s_Bd[bi][j_base + c * 2 + 0];
                    float bd1 = s_Bd[bi][j_base + c * 2 + 1];
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                    acc[ni][0] = fmaf(ad0 * bd0, static_cast<float>(d0), acc[ni][0]);
                    acc[ni][1] = fmaf(ad0 * bd1, static_cast<float>(d1), acc[ni][1]);
                    acc[ni][2] = fmaf(ad1 * bd0, static_cast<float>(d2), acc[ni][2]);
                    acc[ni][3] = fmaf(ad1 * bd1, static_cast<float>(d3), acc[ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = wm + g, r1 = r0 + 8;
    if (!is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                smem.g_out[r0][j0] = acc[ni][0] / (1.0f + expf(-acc[ni][0]));
                smem.g_out[r1][j0] = acc[ni][2] / (1.0f + expf(-acc[ni][2]));
            }
            if (j1 < nt) {
                smem.g_out[r0][j1] = acc[ni][1] / (1.0f + expf(-acc[ni][1]));
                smem.g_out[r1][j1] = acc[ni][3] / (1.0f + expf(-acc[ni][3]));
            }
        }
    }
    __syncthreads();
    if (is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                pair_hid_f32[size_t(p0 + j0) * 512 + row0 + r0] = smem.g_out[r0][j0] * acc[ni][0];
                pair_hid_f32[size_t(p0 + j0) * 512 + row0 + r1] = smem.g_out[r1][j0] * acc[ni][2];
            }
            if (j1 < nt) {
                pair_hid_f32[size_t(p0 + j1) * 512 + row0 + r0] = smem.g_out[r0][j1] * acc[ni][1];
                pair_hid_f32[size_t(p0 + j1) * 512 + row0 + r1] = smem.g_out[r1][j1] * acc[ni][3];
            }
        }
    }
}

// Grouped MoE Down Projection using SM86 INT8 Tensor Cores (parallel 64-tok tiles, 256 threads = 8 warps!)
// Launch: grid = dim3(2048 / 64, max_tiles), block = 256
static __global__ __launch_bounds__(256, 3) void k_moe_prefill_tc_down(
    MatQ8_0 W_down_local,                   // [exp_count * 2048, 512]
    const int8_t*  __restrict__ pair_hid_qs,// [total_pairs, 512]
    const float*   __restrict__ pair_hid_d, // [total_pairs, 16]
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_p0,
    const int32_t* __restrict__ tile_nt,
    const int32_t* __restrict__ n_tiles,
    float* __restrict__ pair_out            // [total_pairs, 2048]
) {
    const int ti = blockIdx.y;
    if (ti >= *n_tiles) return;

    const int le = tile_e[ti];
    const int p0 = tile_p0[ti];
    const int nt = tile_nt[ti];
    if (nt <= 0) return;

    __shared__ __align__(16) int8_t s_A[2][64][48];
    __shared__ __align__(16) int8_t s_B[2][64][48];
    __shared__ float s_Ad[2][64], s_Bd[2][64];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 32;
    const int row0 = blockIdx.x * 64;

    const int lr = tid >> 2;
    const int s4 = tid & 3;
    const int bi = s4 >> 1;
    const int hl = (s4 & 1) * 16;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    for (int b0 = 0; b0 < 16; b0 += 2) {
        const size_t full_row = size_t(le) * 2048 + row0 + lr;
        *reinterpret_cast<int4*>(&s_A[bi][lr][hl]) =
            __ldg(reinterpret_cast<const int4*>(W_down_local.qs + full_row * 512 + b0 * 32) + s4);
        if ((s4 & 1) == 0) s_Ad[bi][lr] = __half2float(__ldg(W_down_local.d + full_row * 16 + b0 + bi));

        if (lr < nt) {
            const int p = p0 + lr;
            *reinterpret_cast<int4*>(&s_B[bi][lr][hl]) =
                __ldg(reinterpret_cast<const int4*>(pair_hid_qs + size_t(p) * 512 + b0 * 32) + s4);
            if ((s4 & 1) == 0) s_Bd[bi][lr] = __ldg(pair_hid_d + size_t(p) * 16 + b0 + bi);
        } else {
            *reinterpret_cast<int4*>(&s_B[bi][lr][hl]) = make_int4(0, 0, 0, 0);
            if ((s4 & 1) == 0) s_Bd[bi][lr] = 0.0f;
        }
        __syncthreads();

        const int r0 = wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int u_k = 0; u_k < 2; ++u_k) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[u_k][r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[u_k][r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[u_k][r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[u_k][r1][c * 4 + 16]);
            float ad0 = s_Ad[u_k][r0], ad1 = s_Ad[u_k][r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j_base = wn + ni * 8;
                if (j_base < nt) {
                    int n0 = j_base + g;
                    uint32_t b0v = *reinterpret_cast<const uint32_t*>(&s_B[u_k][n0][c * 4]);
                    uint32_t b1v = *reinterpret_cast<const uint32_t*>(&s_B[u_k][n0][c * 4 + 16]);
                    float bd0 = s_Bd[u_k][j_base + c * 2 + 0];
                    float bd1 = s_Bd[u_k][j_base + c * 2 + 1];
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                    acc[ni][0] = fmaf(ad0 * bd0, static_cast<float>(d0), acc[ni][0]);
                    acc[ni][1] = fmaf(ad0 * bd1, static_cast<float>(d1), acc[ni][1]);
                    acc[ni][2] = fmaf(ad1 * bd0, static_cast<float>(d2), acc[ni][2]);
                    acc[ni][3] = fmaf(ad1 * bd1, static_cast<float>(d3), acc[ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = row0 + wm + g, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
        if (j0 < nt) {
            pair_out[size_t(p0 + j0) * 2048 + r0] = acc[ni][0];
            pair_out[size_t(p0 + j0) * 2048 + r1] = acc[ni][2];
        }
        if (j1 < nt) {
            pair_out[size_t(p0 + j1) * 2048 + r0] = acc[ni][1];
            pair_out[size_t(p0 + j1) * 2048 + r1] = acc[ni][3];
        }
    }
}

// =============================================================================
// 64B-Coalesced SM86 INT8 Tensor-Core MoE Prefill: IQ4_XS Gate+Up+SiLU
// Parallel 64-tok tiles (zero hot-expert stragglers!), 256 threads = 8 warps!
// Launch: grid = dim3(512 / 32, max_tiles), block = 256
// =============================================================================
static __global__ __launch_bounds__(256, 3) void k_moe_prefill_tc_gate_up_iq4_xs(
    MatIQ4_XS_SOA exps_gu,
    const int8_t*  __restrict__ x_qs,
    const float*   __restrict__ x_d,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_p0,
    const int32_t* __restrict__ tile_nt,
    const int32_t* __restrict__ n_tiles,
    const int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_hid_f32
) {
    const int ti = blockIdx.y;
    if (ti >= *n_tiles) return;
    const int le = tile_e[ti], p0 = tile_p0[ti], nt = tile_nt[ti];
    if (nt <= 0) return;

    __shared__ union {
        struct {
            __align__(16) int8_t Ag[4][32][48];
            __align__(16) int8_t Au[4][32][48];
            __align__(16) int8_t B[4][64][48];
        } ab;
        float g_out[32][64]; // 8 KB (aliased safely over ab during epilogue!)
    } smem;
    __shared__ float   s_Adg[4][32], s_Adu[4][32], s_Bd[4][64];
    __shared__ int32_t s_toks[64];

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int c     = lane & 3;
    const int is_up = wid >> 2;
    const int wm    = ((wid >> 1) & 1) * 16;
    const int wn    = (wid & 1) * 32;
    const int row0  = blockIdx.x * 32;
    const size_t exp_row_base = size_t(le) * 1024ULL;

    const int w_gu = tid >> 7;
    const int w_lr = (tid & 127) >> 2;
    const int w_sb = tid & 3;

    if (tid < 64) s_toks[tid] = (tid < nt) ? pair_tok[p0 + tid] : -1;
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    for (int b0 = 0; b0 < 64; b0 += 4) {
        {
            const size_t r_idx = exp_row_base + size_t(row0 + w_lr) * 2ULL + size_t(w_gu);
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(exps_gu.qs + r_idx * 1024ULL) + b0 + w_sb);
            const float dl = __half2float(__ldg(exps_gu.dl + r_idx * 64ULL + b0 + w_sb));
            int4 lo = make_int4(iq4nl_pack4_prmt(qv.x), iq4nl_pack4_prmt(qv.y),
                                iq4nl_pack4_prmt(qv.z), iq4nl_pack4_prmt(qv.w));
            int4 hi = make_int4(iq4nl_pack4_prmt(qv.x >> 16), iq4nl_pack4_prmt(qv.y >> 16),
                                iq4nl_pack4_prmt(qv.z >> 16), iq4nl_pack4_prmt(qv.w >> 16));
            if (w_gu == 0) {
                *reinterpret_cast<int4*>(&smem.ab.Ag[w_sb][w_lr][0])  = lo;
                *reinterpret_cast<int4*>(&smem.ab.Ag[w_sb][w_lr][16]) = hi;
                s_Adg[w_sb][w_lr] = dl;
            } else {
                *reinterpret_cast<int4*>(&smem.ab.Au[w_sb][w_lr][0])  = lo;
                *reinterpret_cast<int4*>(&smem.ab.Au[w_sb][w_lr][16]) = hi;
                s_Adu[w_sb][w_lr] = dl;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int lt  = idx >> 3;
            const int s8  = idx & 7;
            const int tk  = s_toks[lt];
            const int sbi = s8 >> 1;
            const int hl  = (s8 & 1) * 16;
            if (tk >= 0) {
                *reinterpret_cast<int4*>(&smem.ab.B[sbi][lt][hl]) =
                    __ldg(reinterpret_cast<const int4*>(x_qs + size_t(tk) * 2048 + b0 * 32) + s8);
                if ((s8 & 1) == 0) s_Bd[sbi][lt] = __ldg(x_d + size_t(tk) * 64 + b0 + sbi);
            } else {
                *reinterpret_cast<int4*>(&smem.ab.B[sbi][lt][hl]) = make_int4(0, 0, 0, 0);
                if ((s8 & 1) == 0) s_Bd[sbi][lt] = 0.0f;
            }
        }
        __syncthreads();

        const int r0 = wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int sbi = 0; sbi < 4; ++sbi) {
            const int8_t (*sA)[48] = is_up ? smem.ab.Au[sbi] : smem.ab.Ag[sbi];
            const float*   sAd     = is_up ? s_Adu[sbi] : s_Adg[sbi];
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4 + 16]);
            float ad0 = sAd[r0], ad1 = sAd[r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j_base = wn + ni * 8;
                if (j_base < nt) {
                    int n0 = j_base + g;
                    uint32_t b0v = *reinterpret_cast<const uint32_t*>(&smem.ab.B[sbi][n0][c * 4]);
                    uint32_t b1v = *reinterpret_cast<const uint32_t*>(&smem.ab.B[sbi][n0][c * 4 + 16]);
                    float bd0 = s_Bd[sbi][j_base + c * 2 + 0];
                    float bd1 = s_Bd[sbi][j_base + c * 2 + 1];
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                    acc[ni][0] = fmaf(ad0 * bd0, static_cast<float>(d0), acc[ni][0]);
                    acc[ni][1] = fmaf(ad0 * bd1, static_cast<float>(d1), acc[ni][1]);
                    acc[ni][2] = fmaf(ad1 * bd0, static_cast<float>(d2), acc[ni][2]);
                    acc[ni][3] = fmaf(ad1 * bd1, static_cast<float>(d3), acc[ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = wm + g, r1 = r0 + 8;
    if (!is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                smem.g_out[r0][j0] = acc[ni][0] / (1.0f + expf(-acc[ni][0]));
                smem.g_out[r1][j0] = acc[ni][2] / (1.0f + expf(-acc[ni][2]));
            }
            if (j1 < nt) {
                smem.g_out[r0][j1] = acc[ni][1] / (1.0f + expf(-acc[ni][1]));
                smem.g_out[r1][j1] = acc[ni][3] / (1.0f + expf(-acc[ni][3]));
            }
        }
    }
    __syncthreads();
    if (is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                pair_hid_f32[size_t(p0 + j0) * 512 + row0 + r0] = smem.g_out[r0][j0] * acc[ni][0];
                pair_hid_f32[size_t(p0 + j0) * 512 + row0 + r1] = smem.g_out[r1][j0] * acc[ni][2];
            }
            if (j1 < nt) {
                pair_hid_f32[size_t(p0 + j1) * 512 + row0 + r0] = smem.g_out[r0][j1] * acc[ni][1];
                pair_hid_f32[size_t(p0 + j1) * 512 + row0 + r1] = smem.g_out[r1][j1] * acc[ni][3];
            }
        }
    }
}

// =============================================================================
// 64B-Coalesced SM86 INT8 Tensor-Core MoE Prefill: Q4_K Down
// Parallel 64-tok tiles (zero hot-expert stragglers!), 256 threads = 8 warps!
// Launch: grid = dim3(2048 / 64, max_tiles), block = 256
// =============================================================================
static __global__ __launch_bounds__(256, 3) void k_moe_prefill_tc_down_q4_k(
    MatQ4_K_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,
    const float*   __restrict__ pair_d,
    const float*   __restrict__ pair_s,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_p0,
    const int32_t* __restrict__ tile_nt,
    const int32_t* __restrict__ n_tiles,
    float* __restrict__ pair_out
) {
    const int ti = blockIdx.y;
    if (ti >= *n_tiles) return;
    const int le = tile_e[ti], p0 = tile_p0[ti], nt = tile_nt[ti];
    if (nt <= 0) return;

    __shared__ __align__(16) int8_t s_A[4][64][48];
    __shared__ __align__(16) int8_t s_B[4][64][48];
    __shared__ float s_Ad[4][64], s_Am[4][64], s_Bd[4][64], s_Bs[4][64];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 32;
    const int row0 = blockIdx.x * 64;

    const int w_lr = tid >> 2;
    const int w_sb = tid & 3;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    for (int b0 = 0; b0 < 16; b0 += 4) {
        {
            const size_t full_row = size_t(le) * 2048ULL + size_t(row0 + w_lr);
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(exps_down.qs + full_row * 256ULL) + b0 + w_sb);
            const float2 dm = __half22float2(__ldg(exps_down.dm + full_row * 16ULL + b0 + w_sb));
            *reinterpret_cast<int4*>(&s_A[w_sb][w_lr][0])  = make_int4(qv.x & 0x0F0F0F0Fu, qv.y & 0x0F0F0F0Fu,
                                                                       qv.z & 0x0F0F0F0Fu, qv.w & 0x0F0F0F0Fu);
            *reinterpret_cast<int4*>(&s_A[w_sb][w_lr][16]) = make_int4((qv.x >> 4) & 0x0F0F0F0Fu, (qv.y >> 4) & 0x0F0F0F0Fu,
                                                                       (qv.z >> 4) & 0x0F0F0F0Fu, (qv.w >> 4) & 0x0F0F0F0Fu);
            s_Ad[w_sb][w_lr] = dm.x;
            s_Am[w_sb][w_lr] = dm.y;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int lt  = idx >> 3;
            const int s8  = idx & 7;
            const int sbi = s8 >> 1;
            const int hl  = (s8 & 1) * 16;
            if (lt < nt) {
                const int pp = p0 + lt;
                *reinterpret_cast<int4*>(&s_B[sbi][lt][hl]) =
                    __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(pp) * 512 + b0 * 32) + s8);
                if ((s8 & 1) == 0) {
                    s_Bd[sbi][lt] = __ldg(pair_d + size_t(pp) * 16 + b0 + sbi);
                    s_Bs[sbi][lt] = __ldg(pair_s + size_t(pp) * 16 + b0 + sbi);
                }
            } else {
                *reinterpret_cast<int4*>(&s_B[sbi][lt][hl]) = make_int4(0, 0, 0, 0);
                if ((s8 & 1) == 0) { s_Bd[sbi][lt] = 0.0f; s_Bs[sbi][lt] = 0.0f; }
            }
        }
        __syncthreads();

        const int r0 = wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int sbi = 0; sbi < 4; ++sbi) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r1][c * 4 + 16]);
            float ad0 = s_Ad[sbi][r0], am0 = s_Am[sbi][r0];
            float ad1 = s_Ad[sbi][r1], am1 = s_Am[sbi][r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j_base = wn + ni * 8;
                if (j_base < nt) {
                    int n0 = j_base + g;
                    uint32_t b0v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4]);
                    uint32_t b1v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4 + 16]);
                    float bd0 = s_Bd[sbi][j_base + c * 2 + 0], bd1 = s_Bd[sbi][j_base + c * 2 + 1];
                    float bs0 = s_Bs[sbi][j_base + c * 2 + 0], bs1 = s_Bs[sbi][j_base + c * 2 + 1];
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                    acc[ni][0] += fmaf(ad0 * bd0, static_cast<float>(d0), -am0 * bs0);
                    acc[ni][1] += fmaf(ad0 * bd1, static_cast<float>(d1), -am0 * bs1);
                    acc[ni][2] += fmaf(ad1 * bd0, static_cast<float>(d2), -am1 * bs0);
                    acc[ni][3] += fmaf(ad1 * bd1, static_cast<float>(d3), -am1 * bs1);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = row0 + wm + g, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
        if (j0 < nt) {
            pair_out[size_t(p0 + j0) * 2048 + r0] = acc[ni][0];
            pair_out[size_t(p0 + j0) * 2048 + r1] = acc[ni][2];
        }
        if (j1 < nt) {
            pair_out[size_t(p0 + j1) * 2048 + r0] = acc[ni][1];
            pair_out[size_t(p0 + j1) * 2048 + r1] = acc[ni][3];
        }
    }
}

// =============================================================================
// 64B-Coalesced SM86 INT8 Tensor-Core MoE Prefill: Native NVFP4 Gate+Up+SiLU
// Uses bit-exact 2*E2M1 int8 unpack + per-16 FP8 E4M3FN scales via split-k16 MMA!
// Launch: grid = dim3(512 / 32, max_tiles), block = 256
// =============================================================================
static __global__ __launch_bounds__(256, 3) void k_moe_prefill_tc_gate_up_nvfp4(
    MatNVFP4_SOA exps_gu,
    const int8_t*  __restrict__ x_qs,
    const float*   __restrict__ x_d,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_p0,
    const int32_t* __restrict__ tile_nt,
    const int32_t* __restrict__ n_tiles,
    const int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_hid_f32
) {
    const int ti = blockIdx.y;
    if (ti >= *n_tiles) return;
    const int le = tile_e[ti], p0 = tile_p0[ti], nt = tile_nt[ti];
    if (nt <= 0) return;

    __shared__ union {
        struct {
            __align__(16) int8_t Ag[4][32][48];
            __align__(16) int8_t Au[4][32][48];
            __align__(16) int8_t B[4][64][48];
        } ab;
        float g_out[32][64];
    } smem;
    __shared__ float s_Adg0[4][32], s_Adg1[4][32], s_Adu0[4][32], s_Adu1[4][32], s_Bd[4][64];
    __shared__ int32_t s_toks[64];

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int c     = lane & 3;
    const int is_up = wid >> 2;
    const int wm    = ((wid >> 1) & 1) * 16;
    const int wn    = (wid & 1) * 32;
    const int row0  = blockIdx.x * 32;
    const size_t exp_row_base = size_t(le) * 1024ULL;
    const float s2_scale = exps_gu.s2[le * 2 + is_up];

    const int w_gu = tid >> 7;
    const int w_lr = (tid & 127) >> 2;
    const int w_sb = tid & 3;

    if (tid < 64) s_toks[tid] = (tid < nt) ? pair_tok[p0 + tid] : -1;
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    for (int b0 = 0; b0 < 64; b0 += 4) {
        {
            const size_t r_idx = exp_row_base + size_t(row0 + w_lr) * 2ULL + size_t(w_gu);
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(exps_gu.qs + r_idx * 1024ULL) + b0 + w_sb);
            const uint32_t ds16 = uint32_t(__ldg(exps_gu.ds + r_idx * 64ULL + b0 + w_sb));
            const float d0 = fp8_e4m3_to_f32_dev(ds16 & 0xFFu);
            const float d1 = fp8_e4m3_to_f32_dev(ds16 >> 8);
            int4 lo = make_int4(nvfp4_pack4_prmt(qv.x), nvfp4_pack4_prmt(qv.y),
                                nvfp4_pack4_prmt(qv.z), nvfp4_pack4_prmt(qv.w));
            int4 hi = make_int4(nvfp4_pack4_prmt(qv.x >> 16), nvfp4_pack4_prmt(qv.y >> 16),
                                nvfp4_pack4_prmt(qv.z >> 16), nvfp4_pack4_prmt(qv.w >> 16));
            if (w_gu == 0) {
                *reinterpret_cast<int4*>(&smem.ab.Ag[w_sb][w_lr][0])  = lo;
                *reinterpret_cast<int4*>(&smem.ab.Ag[w_sb][w_lr][16]) = hi;
                s_Adg0[w_sb][w_lr] = d0;
                s_Adg1[w_sb][w_lr] = d1;
            } else {
                *reinterpret_cast<int4*>(&smem.ab.Au[w_sb][w_lr][0])  = lo;
                *reinterpret_cast<int4*>(&smem.ab.Au[w_sb][w_lr][16]) = hi;
                s_Adu0[w_sb][w_lr] = d0;
                s_Adu1[w_sb][w_lr] = d1;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int lt  = idx >> 3;
            const int s8  = idx & 7;
            const int tk  = s_toks[lt];
            const int sbi = s8 >> 1;
            const int hl  = (s8 & 1) * 16;
            if (tk >= 0) {
                *reinterpret_cast<int4*>(&smem.ab.B[sbi][lt][hl]) =
                    __ldg(reinterpret_cast<const int4*>(x_qs + size_t(tk) * 2048 + b0 * 32) + s8);
                if ((s8 & 1) == 0) s_Bd[sbi][lt] = __ldg(x_d + size_t(tk) * 64 + b0 + sbi);
            } else {
                *reinterpret_cast<int4*>(&smem.ab.B[sbi][lt][hl]) = make_int4(0, 0, 0, 0);
                if ((s8 & 1) == 0) s_Bd[sbi][lt] = 0.0f;
            }
        }
        __syncthreads();

        const int r0 = wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int sbi = 0; sbi < 4; ++sbi) {
            const int8_t (*sA)[48] = is_up ? smem.ab.Au[sbi] : smem.ab.Ag[sbi];
            const float*   sAd0    = is_up ? s_Adu0[sbi] : s_Adg0[sbi];
            const float*   sAd1    = is_up ? s_Adu1[sbi] : s_Adg1[sbi];
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4 + 16]);
            float ad0_0 = sAd0[r0], ad1_0 = sAd0[r1];
            float ad0_1 = sAd1[r0], ad1_1 = sAd1[r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j_base = wn + ni * 8;
                if (j_base < nt) {
                    int n0 = j_base + g;
                    uint32_t b0v = *reinterpret_cast<const uint32_t*>(&smem.ab.B[sbi][n0][c * 4]);
                    uint32_t b1v = *reinterpret_cast<const uint32_t*>(&smem.ab.B[sbi][n0][c * 4 + 16]);
                    float bd0 = s_Bd[sbi][j_base + c * 2 + 0];
                    float bd1 = s_Bd[sbi][j_base + c * 2 + 1];
                    int32_t p0_0, p0_1, p0_2, p0_3;
                    int32_t p1_0, p1_1, p1_2, p1_3;
                    mma_m16n8k32_s8(p0_0, p0_1, p0_2, p0_3, a0, a1, 0u, 0u, b0v, 0u);
                    mma_m16n8k32_s8(p1_0, p1_1, p1_2, p1_3, 0u, 0u, a2, a3, 0u, b1v);
                    acc[ni][0] = fmaf(bd0, fmaf(ad0_0, float(p0_0), ad0_1 * float(p1_0)), acc[ni][0]);
                    acc[ni][1] = fmaf(bd1, fmaf(ad0_0, float(p0_1), ad0_1 * float(p1_1)), acc[ni][1]);
                    acc[ni][2] = fmaf(bd0, fmaf(ad1_0, float(p0_2), ad1_1 * float(p1_2)), acc[ni][2]);
                    acc[ni][3] = fmaf(bd1, fmaf(ad1_0, float(p0_3), ad1_1 * float(p1_3)), acc[ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = wm + g, r1 = r0 + 8;
    if (!is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                float v0 = acc[ni][0] * s2_scale;
                float v2 = acc[ni][2] * s2_scale;
                smem.g_out[r0][j0] = v0 / (1.0f + expf(-v0));
                smem.g_out[r1][j0] = v2 / (1.0f + expf(-v2));
            }
            if (j1 < nt) {
                float v1 = acc[ni][1] * s2_scale;
                float v3 = acc[ni][3] * s2_scale;
                smem.g_out[r0][j1] = v1 / (1.0f + expf(-v1));
                smem.g_out[r1][j1] = v3 / (1.0f + expf(-v3));
            }
        }
    }
    __syncthreads();
    if (is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                pair_hid_f32[size_t(p0 + j0) * 512 + row0 + r0] = smem.g_out[r0][j0] * (acc[ni][0] * s2_scale);
                pair_hid_f32[size_t(p0 + j0) * 512 + row0 + r1] = smem.g_out[r1][j0] * (acc[ni][2] * s2_scale);
            }
            if (j1 < nt) {
                pair_hid_f32[size_t(p0 + j1) * 512 + row0 + r0] = smem.g_out[r0][j1] * (acc[ni][1] * s2_scale);
                pair_hid_f32[size_t(p0 + j1) * 512 + row0 + r1] = smem.g_out[r1][j1] * (acc[ni][3] * s2_scale);
            }
        }
    }
}

// =============================================================================
// 64B-Coalesced SM86 INT8 Tensor-Core MoE Prefill: Native NVFP4 Down
// Launch: grid = dim3(2048 / 64, max_tiles), block = 256
// =============================================================================
static __global__ __launch_bounds__(256, 3) void k_moe_prefill_tc_down_nvfp4(
    MatNVFP4_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,
    const float*   __restrict__ pair_d,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_p0,
    const int32_t* __restrict__ tile_nt,
    const int32_t* __restrict__ n_tiles,
    float* __restrict__ pair_out
) {
    const int ti = blockIdx.y;
    if (ti >= *n_tiles) return;
    const int le = tile_e[ti], p0 = tile_p0[ti], nt = tile_nt[ti];
    if (nt <= 0) return;

    __shared__ __align__(16) int8_t s_A[4][64][48];
    __shared__ __align__(16) int8_t s_B[4][64][48];
    __shared__ float s_Ad0[4][64], s_Ad1[4][64], s_Bd[4][64];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 32;
    const int row0 = blockIdx.x * 64;
    const float s2_scale = exps_down.s2[le];

    const int w_lr = tid >> 2;
    const int w_sb = tid & 3;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

    for (int b0 = 0; b0 < 16; b0 += 4) {
        {
            const size_t full_row = size_t(le) * 2048ULL + size_t(row0 + w_lr);
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(exps_down.qs + full_row * 256ULL) + b0 + w_sb);
            const uint32_t ds16 = uint32_t(__ldg(exps_down.ds + full_row * 16ULL + b0 + w_sb));
            *reinterpret_cast<int4*>(&s_A[w_sb][w_lr][0]) =
                make_int4(nvfp4_pack4_prmt(qv.x), nvfp4_pack4_prmt(qv.y),
                          nvfp4_pack4_prmt(qv.z), nvfp4_pack4_prmt(qv.w));
            *reinterpret_cast<int4*>(&s_A[w_sb][w_lr][16]) =
                make_int4(nvfp4_pack4_prmt(qv.x >> 16), nvfp4_pack4_prmt(qv.y >> 16),
                          nvfp4_pack4_prmt(qv.z >> 16), nvfp4_pack4_prmt(qv.w >> 16));
            s_Ad0[w_sb][w_lr] = fp8_e4m3_to_f32_dev(ds16 & 0xFFu);
            s_Ad1[w_sb][w_lr] = fp8_e4m3_to_f32_dev(ds16 >> 8);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int lt  = idx >> 3;
            const int s8  = idx & 7;
            const int sbi = s8 >> 1;
            const int hl  = (s8 & 1) * 16;
            if (lt < nt) {
                const int pp = p0 + lt;
                *reinterpret_cast<int4*>(&s_B[sbi][lt][hl]) =
                    __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(pp) * 512 + b0 * 32) + s8);
                if ((s8 & 1) == 0) s_Bd[sbi][lt] = __ldg(pair_d + size_t(pp) * 16 + b0 + sbi);
            } else {
                *reinterpret_cast<int4*>(&s_B[sbi][lt][hl]) = make_int4(0, 0, 0, 0);
                if ((s8 & 1) == 0) s_Bd[sbi][lt] = 0.0f;
            }
        }
        __syncthreads();

        const int r0 = wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int sbi = 0; sbi < 4; ++sbi) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[sbi][r1][c * 4 + 16]);
            float ad0_0 = s_Ad0[sbi][r0], ad1_0 = s_Ad0[sbi][r1];
            float ad0_1 = s_Ad1[sbi][r0], ad1_1 = s_Ad1[sbi][r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j_base = wn + ni * 8;
                if (j_base < nt) {
                    int n0 = j_base + g;
                    uint32_t b0v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4]);
                    uint32_t b1v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4 + 16]);
                    float bd0 = s_Bd[sbi][j_base + c * 2 + 0], bd1 = s_Bd[sbi][j_base + c * 2 + 1];
                    int32_t p0_0, p0_1, p0_2, p0_3;
                    int32_t p1_0, p1_1, p1_2, p1_3;
                    mma_m16n8k32_s8(p0_0, p0_1, p0_2, p0_3, a0, a1, 0u, 0u, b0v, 0u);
                    mma_m16n8k32_s8(p1_0, p1_1, p1_2, p1_3, 0u, 0u, a2, a3, 0u, b1v);
                    acc[ni][0] = fmaf(bd0, fmaf(ad0_0, float(p0_0), ad0_1 * float(p1_0)), acc[ni][0]);
                    acc[ni][1] = fmaf(bd1, fmaf(ad0_0, float(p0_1), ad0_1 * float(p1_1)), acc[ni][1]);
                    acc[ni][2] = fmaf(bd0, fmaf(ad1_0, float(p0_2), ad1_1 * float(p1_2)), acc[ni][2]);
                    acc[ni][3] = fmaf(bd1, fmaf(ad1_0, float(p0_3), ad1_1 * float(p1_3)), acc[ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = row0 + wm + g, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int j0 = wn + ni * 8 + c * 2, j1 = j0 + 1;
        if (j0 < nt) {
            pair_out[size_t(p0 + j0) * 2048 + r0] = acc[ni][0] * s2_scale;
            pair_out[size_t(p0 + j0) * 2048 + r1] = acc[ni][2] * s2_scale;
        }
        if (j1 < nt) {
            pair_out[size_t(p0 + j1) * 2048 + r0] = acc[ni][1] * s2_scale;
            pair_out[size_t(p0 + j1) * 2048 + r1] = acc[ni][3] * s2_scale;
        }
    }
}

} // namespace q4
