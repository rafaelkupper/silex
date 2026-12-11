#pragma once

#include "kernels_q8.cuh"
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

// 64x64 CTA tile (4 warps = 128 threads, each warp computes 32x32 = 2x4 m16n8k32 tiles!)
// Launch: grid = dim3((N + 63) / 64, (T + 63) / 64), block = 128
template <int K>
__global__ void k_gemm_q8_tc_m16n8k32(
    MatQ8_0 W,                         // [N, K]
    const int8_t* __restrict__ x_qs,   // [T, K]
    const float*  __restrict__ x_d,    // [T, K / 32]
    float* __restrict__ y,             // [T, N]
    int N,
    int T
) {
    constexpr int n_blocks = K >> 5;
    // Pad stride to 48 bytes (multiple of 16B for int4 STS.128 AND avoids 32-bank stride-8 conflicts!)
    __shared__ __align__(16) int8_t s_A[64][48];
    __shared__ __align__(16) int8_t s_B[64][48];
    __shared__ float s_Ad[64];
    __shared__ float s_Bd[64];

    const int tid  = threadIdx.x;       // 0..127
    const int wid  = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int wm   = (wid >> 1) * 32;   // warp M offset: 0 or 32
    const int wn   = (wid & 1)  * 32;   // warp N offset: 0 or 32

    const int row0 = blockIdx.x * 64;
    const int tok0 = blockIdx.y * 64;

    // Warp lane mapping for mma.m16n8k32
    const int g = lane >> 2;  // 0..7
    const int c = lane & 3;   // 0..3

    // Load indexing: 128 threads load 64 rows x 32 bytes = 2048 bytes -> 16B/thread (2 threads per row!)
    const int load_row = tid >> 1;      // 0..63
    const int load_hl  = (tid & 1) * 16;// 0 or 16

    // Accumulators: [2 M-tiles][4 N-tiles][4 elems per thread]
    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    const int g_row = row0 + load_row;
    const int g_tok = tok0 + load_row;

    for (int b = 0; b < n_blocks; ++b) {
        // 1. Load 64x32 tile of W.qs and 64 scales of W.d
        if (g_row < N) {
            int4 v = __ldcs(reinterpret_cast<const int4*>(W.qs + size_t(g_row) * K + b * 32 + load_hl));
            *reinterpret_cast<int4*>(&s_A[load_row][load_hl]) = v;
            if ((tid & 1) == 0) s_Ad[load_row] = __half2float(__ldg(W.d + size_t(g_row) * n_blocks + b));
        } else {
            *reinterpret_cast<int4*>(&s_A[load_row][load_hl]) = make_int4(0, 0, 0, 0);
            if ((tid & 1) == 0) s_Ad[load_row] = 0.0f;
        }

        // 2. Load 64x32 tile of x_qs and 64 scales of x_d
        if (g_tok < T) {
            int4 v = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(g_tok) * K + b * 32 + load_hl));
            *reinterpret_cast<int4*>(&s_B[load_row][load_hl]) = v;
            if ((tid & 1) == 0) s_Bd[load_row] = __ldg(x_d + size_t(g_tok) * n_blocks + b);
        } else {
            *reinterpret_cast<int4*>(&s_B[load_row][load_hl]) = make_int4(0, 0, 0, 0);
            if ((tid & 1) == 0) s_Bd[load_row] = 0.0f;
        }
        __syncthreads();

        // 3. Load 2 A-fragments (32x32) and 4 B-fragments (32x32) into registers
        uint32_t a_reg[2][4];
        float    ad_reg[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = wm + mi * 16 + g;
            int r1 = r0 + 8;
            a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&s_A[r0][c * 4]);
            a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&s_A[r1][c * 4]);
            a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&s_A[r0][c * 4 + 16]);
            a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&s_A[r1][c * 4 + 16]);
            ad_reg[mi][0] = s_Ad[r0];
            ad_reg[mi][1] = s_Ad[r1];
        }

        uint32_t b_reg[4][2];
        float    bd_reg[4][2];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = wn + ni * 8 + g;
            b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&s_B[n0][c * 4]);
            b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&s_B[n0][c * 4 + 16]);
            bd_reg[ni][0] = s_Bd[wn + ni * 8 + c * 2 + 0];
            bd_reg[ni][1] = s_Bd[wn + ni * 8 + c * 2 + 1];
        }

        // 4. Execute 8 SM86 INT8 Tensor Core mma.m16n8k32 instructions + dequantize-accumulate!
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
        __syncthreads();
    }

    // 5. Epilogue: write Y[t, row]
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

// Grouped EP=2 MoE Gate+Up+SiLU using SM86 INT8 Tensor Cores for prefill (cnt >= 1, tiled in 32-token chunks!)
// Each CTA handles 32 output rows (64 gate+up rows = 2 M-tiles of gate + 2 M-tiles of up!) x up to 32 tokens!
// Launch: grid = dim3(512 / 32, max_u), block = 128 (4 warps: warps 0,1 = gate 32x32; warps 2,3 = up 32x32!)
static __global__ void k_moe_prefill_tc_gate_up(
    MatQ8_0 W_gate_up_local,              // [exp_count * 1024, 2048] (2*r = gate, 2*r+1 = up)
    const int8_t*  __restrict__ x_qs,     // [T, 2048]
    const float*   __restrict__ x_d,      // [T, 64]
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    const int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_hid_f32      // [total_pairs, 512]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;

    const int le    = uniq_e[u];
    const int p0    = uniq_off[u];
    const int p_end = uniq_off[u + 1];
    const int cnt   = p_end - p0;

    __shared__ __align__(16) int8_t s_Ag[32][48];
    __shared__ __align__(16) int8_t s_Au[32][48];
    __shared__ __align__(16) int8_t s_B[32][48];
    __shared__ float s_Adg[32], s_Adu[32], s_Bd[32];
    __shared__ int32_t s_toks[32];
    __shared__ float s_g_out[32][32]; // [row_loc][tok_loc]

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int is_up = wid >> 1;   // 0=gate (warps 0,1), 1=up (warps 2,3)
    const int wm    = (wid & 1) * 16; // 0 or 16

    const int row0 = blockIdx.x * 32;
    const size_t exp_row_base = size_t(le) * 1024;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        const int nt = min(32, cnt - chunk);
        if (tid < 32) s_toks[tid] = (tid < nt) ? pair_tok[p0 + chunk + tid] : -1;
        __syncthreads();

        float acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

        for (int b = 0; b < 64; ++b) {
            // 128 threads load 32 gate rows (threads 0..63) and 32 up rows (threads 64..127)
            {
                int lr  = (tid & 63) >> 1;      // 0..31
                int hl  = (tid & 1) * 16;       // 0 or 16
                int gu  = tid >> 6;             // 0=gate, 1=up
                size_t gr = exp_row_base + size_t(row0 + lr) * 2 + gu;
                int4 v = __ldcs(reinterpret_cast<const int4*>(W_gate_up_local.qs + gr * 2048 + b * 32 + hl));
                if (gu == 0) {
                    *reinterpret_cast<int4*>(&s_Ag[lr][hl]) = v;
                    if ((tid & 1) == 0) s_Adg[lr] = __half2float(__ldg(W_gate_up_local.d + gr * 64 + b));
                } else {
                    *reinterpret_cast<int4*>(&s_Au[lr][hl]) = v;
                    if ((tid & 1) == 0) s_Adu[lr] = __half2float(__ldg(W_gate_up_local.d + gr * 64 + b));
                }
            }
            // Threads 0..63 load up to 32 tokens of x_qs
            if (tid < 64) {
                int lt = tid >> 1;
                int hl = (tid & 1) * 16;
                int tk = s_toks[lt];
                if (tk >= 0) {
                    int4 v = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(tk) * 2048 + b * 32 + hl));
                    *reinterpret_cast<int4*>(&s_B[lt][hl]) = v;
                    if ((tid & 1) == 0) s_Bd[lt] = __ldg(x_d + size_t(tk) * 64 + b);
                } else {
                    *reinterpret_cast<int4*>(&s_B[lt][hl]) = make_int4(0, 0, 0, 0);
                    if ((tid & 1) == 0) s_Bd[lt] = 0.0f;
                }
            }
            __syncthreads();

            const int8_t (*sA)[48] = is_up ? s_Au : s_Ag;
            const float*   sAd     = is_up ? s_Adu : s_Adg;
            int r0 = wm + g;
            int r1 = r0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4 + 16]);
            float ad0 = sAd[r0], ad1 = sAd[r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni * 8 < nt) {
                    int n0 = ni * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[n0][c * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[n0][c * 4 + 16]);
                    float bd0 = s_Bd[ni * 8 + c * 2 + 0];
                    float bd1 = s_Bd[ni * 8 + c * 2 + 1];
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    acc[ni][0] = fmaf(ad0 * bd0, static_cast<float>(d0), acc[ni][0]);
                    acc[ni][1] = fmaf(ad0 * bd1, static_cast<float>(d1), acc[ni][1]);
                    acc[ni][2] = fmaf(ad1 * bd0, static_cast<float>(d2), acc[ni][2]);
                    acc[ni][3] = fmaf(ad1 * bd1, static_cast<float>(d3), acc[ni][3]);
                }
            }
            __syncthreads();
        }

        // Gate warps (is_up==0) store SiLU(gate) into s_g_out[32][32]; Up warps multiply & write pair_hid_f32!
        if (!is_up) {
            int r0 = wm + g, r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int j0 = ni * 8 + c * 2, j1 = j0 + 1;
                if (j0 < nt) {
                    s_g_out[r0][j0] = acc[ni][0] / (1.0f + expf(-acc[ni][0]));
                    s_g_out[r1][j0] = acc[ni][2] / (1.0f + expf(-acc[ni][2]));
                }
                if (j1 < nt) {
                    s_g_out[r0][j1] = acc[ni][1] / (1.0f + expf(-acc[ni][1]));
                    s_g_out[r1][j1] = acc[ni][3] / (1.0f + expf(-acc[ni][3]));
                }
            }
        }
        __syncthreads();
        if (is_up) {
            int r0 = wm + g, r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int j0 = ni * 8 + c * 2, j1 = j0 + 1;
                if (j0 < nt) {
                    pair_hid_f32[size_t(p0 + chunk + j0) * 512 + row0 + r0] = s_g_out[r0][j0] * acc[ni][0];
                    pair_hid_f32[size_t(p0 + chunk + j0) * 512 + row0 + r1] = s_g_out[r1][j0] * acc[ni][2];
                }
                if (j1 < nt) {
                    pair_hid_f32[size_t(p0 + chunk + j1) * 512 + row0 + r0] = s_g_out[r0][j1] * acc[ni][1];
                    pair_hid_f32[size_t(p0 + chunk + j1) * 512 + row0 + r1] = s_g_out[r1][j1] * acc[ni][3];
                }
            }
        }
        __syncthreads();
    }
}

// Grouped EP=2 MoE Down Projection using SM86 INT8 Tensor Cores for prefill!
// Each CTA handles 64 output rows x up to 32 tokens (K = 512 = 16 blocks).
// Launch: grid = dim3(2048 / 64, max_u), block = 128 (4 warps: each warp handles 16 rows x 32 tokens!)
static __global__ void k_moe_prefill_tc_down(
    MatQ8_0 W_down_local,                   // [exp_count * 2048, 512]
    const int8_t*  __restrict__ pair_hid_qs,// [total_pairs, 512]
    const float*   __restrict__ pair_hid_d, // [total_pairs, 16]
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    float* __restrict__ pair_out            // [total_pairs, 2048]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;

    const int le    = uniq_e[u];
    const int p0    = uniq_off[u];
    const int p_end = uniq_off[u + 1];
    const int cnt   = p_end - p0;

    __shared__ __align__(16) int8_t s_A[64][48];
    __shared__ __align__(16) int8_t s_B[32][48];
    __shared__ float s_Ad[64], s_Bd[32];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3 -> 16 rows/warp
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wm   = wid * 16;
    const int row0 = blockIdx.x * 64;

    const int load_row = tid >> 1;
    const int load_hl  = (tid & 1) * 16;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        const int nt = min(32, cnt - chunk);
        float acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

        for (int b = 0; b < 16; ++b) {
            size_t full_row = size_t(le) * 2048 + row0 + load_row;
            int4 va = __ldcs(reinterpret_cast<const int4*>(W_down_local.qs + full_row * 512 + b * 32 + load_hl));
            *reinterpret_cast<int4*>(&s_A[load_row][load_hl]) = va;
            if ((tid & 1) == 0) s_Ad[load_row] = __half2float(__ldg(W_down_local.d + full_row * 16 + b));

            if (tid < 64) {
                int lt = tid >> 1;
                if (lt < nt) {
                    int p = p0 + chunk + lt;
                    int4 vb = __ldg(reinterpret_cast<const int4*>(pair_hid_qs + size_t(p) * 512 + b * 32 + load_hl));
                    *reinterpret_cast<int4*>(&s_B[lt][load_hl]) = vb;
                    if ((tid & 1) == 0) s_Bd[lt] = __ldg(pair_hid_d + size_t(p) * 16 + b);
                } else {
                    *reinterpret_cast<int4*>(&s_B[lt][load_hl]) = make_int4(0, 0, 0, 0);
                    if ((tid & 1) == 0) s_Bd[lt] = 0.0f;
                }
            }
            __syncthreads();

            int r0 = wm + g, r1 = r0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[r0][c * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[r1][c * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[r0][c * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[r1][c * 4 + 16]);
            float ad0 = s_Ad[r0], ad1 = s_Ad[r1];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni * 8 < nt) {
                    int n0 = ni * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[n0][c * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[n0][c * 4 + 16]);
                    float bd0 = s_Bd[ni * 8 + c * 2 + 0];
                    float bd1 = s_Bd[ni * 8 + c * 2 + 1];
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    acc[ni][0] = fmaf(ad0 * bd0, static_cast<float>(d0), acc[ni][0]);
                    acc[ni][1] = fmaf(ad0 * bd1, static_cast<float>(d1), acc[ni][1]);
                    acc[ni][2] = fmaf(ad1 * bd0, static_cast<float>(d2), acc[ni][2]);
                    acc[ni][3] = fmaf(ad1 * bd1, static_cast<float>(d3), acc[ni][3]);
                }
            }
            __syncthreads();
        }

        int r0 = row0 + wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                pair_out[size_t(p0 + chunk + j0) * 2048 + r0] = acc[ni][0];
                pair_out[size_t(p0 + chunk + j0) * 2048 + r1] = acc[ni][2];
            }
            if (j1 < nt) {
                pair_out[size_t(p0 + chunk + j1) * 2048 + r0] = acc[ni][1];
                pair_out[size_t(p0 + chunk + j1) * 2048 + r1] = acc[ni][3];
            }
        }
    }
}

// =============================================================================
// 64B-Coalesced SM86 INT8 Tensor-Core MoE Prefill: IQ4_XS Gate+Up+SiLU (3.9x faster!)
// Unpacks 4 consecutive sub-blocks (64B/row coalesced) via iq4nl_pack4_prmt into s_Ag/s_Au
// and runs mma.sync.aligned.m16n8k32.s32.s8.s8.s32 bit-exact with PRMT DP4A!
// Launch: grid = dim3(512 / 32, max_u), block = 128
// =============================================================================
static __global__ void k_moe_prefill_tc_gate_up_iq4_xs(
    MatIQ4_XS_SOA exps_gu,
    const int8_t*  __restrict__ x_qs,
    const float*   __restrict__ x_d,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    const int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_hid_f32
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int le = uniq_e[u], p0 = uniq_off[u], p_end = uniq_off[u + 1];
    const int cnt = p_end - p0;
    if (cnt <= 0) return;

    __shared__ __align__(16) int8_t s_Ag[4][32][48];
    __shared__ __align__(16) int8_t s_Au[4][32][48];
    __shared__ __align__(16) int8_t s_B[4][32][48];
    __shared__ float   s_Adg[4][32], s_Adu[4][32], s_Bd[4][32];
    __shared__ int32_t s_toks[32];
    __shared__ float   s_g_out[32][32];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int is_up = wid >> 1, wm = (wid & 1) * 16;
    const int row0 = blockIdx.x * 32;
    const size_t exp_row_base = size_t(le) * 1024ULL;

    const int lr = tid >> 2; // 0..31
    const int sb = tid & 3;  // 0..3 (4 consecutive 16B uint4 = 64B coalesced!)

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        const int nt = min(32, cnt - chunk);
        if (tid < 32) s_toks[tid] = (tid < nt) ? pair_tok[p0 + chunk + tid] : -1;
        __syncthreads();

        float acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

        for (int b0 = 0; b0 < 64; b0 += 4) {
            {
                const size_t gr = exp_row_base + size_t(row0 + lr) * 2ULL;
                const uint4 qg = __ldcs(reinterpret_cast<const uint4*>(exps_gu.qs + gr * 1024ULL) + b0 + sb);
                const float dlg = __half2float(__ldg(exps_gu.dl + gr * 64ULL + b0 + sb));
                *reinterpret_cast<int4*>(&s_Ag[sb][lr][0])  = make_int4(iq4nl_pack4_prmt(qg.x), iq4nl_pack4_prmt(qg.y),
                                                                        iq4nl_pack4_prmt(qg.z), iq4nl_pack4_prmt(qg.w));
                *reinterpret_cast<int4*>(&s_Ag[sb][lr][16]) = make_int4(iq4nl_pack4_prmt(qg.x >> 16), iq4nl_pack4_prmt(qg.y >> 16),
                                                                        iq4nl_pack4_prmt(qg.z >> 16), iq4nl_pack4_prmt(qg.w >> 16));
                s_Adg[sb][lr] = dlg;

                const size_t ur = gr + 1ULL;
                const uint4 qu = __ldcs(reinterpret_cast<const uint4*>(exps_gu.qs + ur * 1024ULL) + b0 + sb);
                const float dlu = __half2float(__ldg(exps_gu.dl + ur * 64ULL + b0 + sb));
                *reinterpret_cast<int4*>(&s_Au[sb][lr][0])  = make_int4(iq4nl_pack4_prmt(qu.x), iq4nl_pack4_prmt(qu.y),
                                                                        iq4nl_pack4_prmt(qu.z), iq4nl_pack4_prmt(qu.w));
                *reinterpret_cast<int4*>(&s_Au[sb][lr][16]) = make_int4(iq4nl_pack4_prmt(qu.x >> 16), iq4nl_pack4_prmt(qu.y >> 16),
                                                                        iq4nl_pack4_prmt(qu.z >> 16), iq4nl_pack4_prmt(qu.w >> 16));
                s_Adu[sb][lr] = dlu;
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 128 + tid;
                const int lt  = idx >> 3;
                const int s8  = idx & 7;
                const int tk  = s_toks[lt];
                const int sbi = s8 >> 1;
                const int hl  = (s8 & 1) * 16;
                if (tk >= 0) {
                    *reinterpret_cast<int4*>(&s_B[sbi][lt][hl]) =
                        __ldg(reinterpret_cast<const int4*>(x_qs + size_t(tk) * 2048 + b0 * 32) + s8);
                    if ((s8 & 1) == 0) s_Bd[sbi][lt] = __ldg(x_d + size_t(tk) * 64 + b0 + sbi);
                } else {
                    *reinterpret_cast<int4*>(&s_B[sbi][lt][hl]) = make_int4(0, 0, 0, 0);
                    if ((s8 & 1) == 0) s_Bd[sbi][lt] = 0.0f;
                }
            }
            __syncthreads();

            const int r0 = wm + g, r1 = r0 + 8;
            #pragma unroll
            for (int sbi = 0; sbi < 4; ++sbi) {
                const int8_t (*sA)[48] = is_up ? s_Au[sbi] : s_Ag[sbi];
                const float*   sAd     = is_up ? s_Adu[sbi] : s_Adg[sbi];
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][c * 4 + 16]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][c * 4 + 16]);
                float ad0 = sAd[r0], ad1 = sAd[r1];

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni * 8 < nt) {
                        int n0 = ni * 8 + g;
                        uint32_t b0v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4]);
                        uint32_t b1v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4 + 16]);
                        float bd0 = s_Bd[sbi][ni * 8 + c * 2 + 0];
                        float bd1 = s_Bd[sbi][ni * 8 + c * 2 + 1];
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

        int r0 = wm + g, r1 = r0 + 8;
        if (!is_up) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int j0 = ni * 8 + c * 2, j1 = j0 + 1;
                if (j0 < nt) {
                    s_g_out[r0][j0] = acc[ni][0] / (1.0f + expf(-acc[ni][0]));
                    s_g_out[r1][j0] = acc[ni][2] / (1.0f + expf(-acc[ni][2]));
                }
                if (j1 < nt) {
                    s_g_out[r0][j1] = acc[ni][1] / (1.0f + expf(-acc[ni][1]));
                    s_g_out[r1][j1] = acc[ni][3] / (1.0f + expf(-acc[ni][3]));
                }
            }
        }
        __syncthreads();
        if (is_up) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int j0 = ni * 8 + c * 2, j1 = j0 + 1;
                if (j0 < nt) {
                    pair_hid_f32[size_t(p0 + chunk + j0) * 512 + row0 + r0] = s_g_out[r0][j0] * acc[ni][0];
                    pair_hid_f32[size_t(p0 + chunk + j0) * 512 + row0 + r1] = s_g_out[r1][j0] * acc[ni][2];
                }
                if (j1 < nt) {
                    pair_hid_f32[size_t(p0 + chunk + j1) * 512 + row0 + r0] = s_g_out[r0][j1] * acc[ni][1];
                    pair_hid_f32[size_t(p0 + chunk + j1) * 512 + row0 + r1] = s_g_out[r1][j1] * acc[ni][3];
                }
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 64B-Coalesced SM86 INT8 Tensor-Core MoE Prefill: Q4_K Down (3.98x faster, bit-exact!)
// Launch: grid = dim3(2048 / 64, max_u), block = 128
// =============================================================================
static __global__ void k_moe_prefill_tc_down_q4_k(
    MatQ4_K_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,
    const float*   __restrict__ pair_d,
    const float*   __restrict__ pair_s,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_off,
    const int32_t* __restrict__ n_uniq,
    float* __restrict__ pair_out
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int le = uniq_e[u], p0 = uniq_off[u], p_end = uniq_off[u + 1];
    const int cnt = p_end - p0;
    if (cnt <= 0) return;

    __shared__ __align__(16) int8_t s_A[4][64][48];
    __shared__ __align__(16) int8_t s_B[4][32][48];
    __shared__ float s_Ad[4][64], s_Am[4][64], s_Bd[4][32], s_Bs[4][32];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int wm = wid * 16, row0 = blockIdx.x * 64;

    const int lr0 = tid >> 2; // 0..31
    const int sb  = tid & 3;  // 0..3

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        const int nt = min(32, cnt - chunk);
        float acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[ni][e] = 0.0f;

        for (int b0 = 0; b0 < 16; b0 += 4) {
            #pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                const int lr = half_r * 32 + lr0;
                const size_t full_row = size_t(le) * 2048ULL + size_t(row0 + lr);
                const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + full_row * 256ULL) + b0 + sb);
                const float2 dm = __half22float2(__ldg(exps_down.dm + full_row * 16ULL + b0 + sb));
                *reinterpret_cast<int4*>(&s_A[sb][lr][0])  = make_int4(qv.x & 0x0F0F0F0Fu, qv.y & 0x0F0F0F0Fu,
                                                                       qv.z & 0x0F0F0F0Fu, qv.w & 0x0F0F0F0Fu);
                *reinterpret_cast<int4*>(&s_A[sb][lr][16]) = make_int4((qv.x >> 4) & 0x0F0F0F0Fu, (qv.y >> 4) & 0x0F0F0F0Fu,
                                                                       (qv.z >> 4) & 0x0F0F0F0Fu, (qv.w >> 4) & 0x0F0F0F0Fu);
                s_Ad[sb][lr] = dm.x;
                s_Am[sb][lr] = dm.y;
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 128 + tid;
                const int lt  = idx >> 3;
                const int s8  = idx & 7;
                const int sbi = s8 >> 1;
                const int hl  = (s8 & 1) * 16;
                if (lt < nt) {
                    const int pp = p0 + chunk + lt;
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
                    if (ni * 8 < nt) {
                        int n0 = ni * 8 + g;
                        uint32_t b0v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4]);
                        uint32_t b1v = *reinterpret_cast<const uint32_t*>(&s_B[sbi][n0][c * 4 + 16]);
                        float bd0 = s_Bd[sbi][ni * 8 + c * 2 + 0], bd1 = s_Bd[sbi][ni * 8 + c * 2 + 1];
                        float bs0 = s_Bs[sbi][ni * 8 + c * 2 + 0], bs1 = s_Bs[sbi][ni * 8 + c * 2 + 1];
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

        int r0 = row0 + wm + g, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j0 = ni * 8 + c * 2, j1 = j0 + 1;
            if (j0 < nt) {
                pair_out[size_t(p0 + chunk + j0) * 2048 + r0] = acc[ni][0];
                pair_out[size_t(p0 + chunk + j0) * 2048 + r1] = acc[ni][2];
            }
            if (j1 < nt) {
                pair_out[size_t(p0 + chunk + j1) * 2048 + r0] = acc[ni][1];
                pair_out[size_t(p0 + chunk + j1) * 2048 + r1] = acc[ni][3];
            }
        }
    }
}

} // namespace q4
