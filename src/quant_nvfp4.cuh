#pragma once

#include "kernels_q8.cuh"
#include "safetensors.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

// =============================================================================
// SM86-Optimized SOA Layout & Kernels for Native NVFP4 (E2M1 + FP8 E4M3FN)
// =============================================================================
// Key SM86 insight:
//   2 * E2M1 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
//   is 100% BIT-EXACT in int8_t!
//   That lets SM86 unpack 4 NVFP4 nibbles -> int8x4 in 6 PTX instructions (prmt+lop3)
//   and execute native 4-MAC/clk __dp4a against Q8_1 activations with 18 B/32 weights
//   (16 B nibbles + 2 B FP8 E4M3FN scales; 0.5f * weight_scale_2 folded once per row!).

struct MatNVFP4_SOA {
    const uint8_t*  qs = nullptr; // [rows, cols / 2] PRMT-packed 16B per 32-elem sub-block (16B aligned)
    const uint16_t* ds = nullptr; // [rows, cols / 32] lo byte = g0 E4M3 scale, hi byte = g1 E4M3 scale
    const float*    s2 = nullptr; // Pre-halved global scales (0.5f * weight_scale_2):
                                  //   gate_up: [exp_count * 2] (s2[e*2+0]=gate, s2[e*2+1]=up)
                                  //   down:    [exp_count]     (s2[e]=down)
    int rows = 0;
    int cols = 0;
};

// Bit-exact 4-instruction OCP FP8 E4M3FN -> FP32 converter (all 256 values, NaN -> 0)
__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    float v = (mag >= 8u)
        ? __uint_as_float((mag << 20) + 0x3C000000u)
        : (float(int(mag)) * 0.001953125f); // 2^-9
    return (b & 0x80u) ? -v : v;
}

// Zero-SHFL 6-instruction PTX prmt.b32 unpacker for 4 E2M1 nibbles -> exact int8x4 (2 * E2M1)!
// L0 = {0, 1, 2, 3}       (0x03020100), L1 = {4, 6, 8, 12}       (0x0C080604)
// L2 = {0, -1, -2, -3}    (0xFDFEFF00), L3 = {-4, -6, -8, -12}   (0xF4F8FAFC)
__device__ __forceinline__ int nvfp4_pack4_prmt(uint32_t q16) {
    const uint32_t sel = q16 & 0x7777u;
    const uint32_t lo8 = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t hi8 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    uint32_t sgn;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sgn) : "r"(0x80808080u), "r"(0x80808080u), "r"(q16));
    const uint32_t mask = (sgn & 0x01010101u) * 0xFFu;
    int res;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(res) : "r"(lo8), "r"(hi8), "r"(mask));
    return res;
}

// Single-row PRMT NVFP4 dot product (K=2048 -> 64 sub-blocks of 32 = 128 groups of 16)
__device__ __forceinline__ float warp_dot_nvfp4_prmt_k2048(
    const uint8_t*  __restrict__ w_qs,
    const uint16_t* __restrict__ w_ds,
    float s2_half,
    const int8_t*   __restrict__ xqs,
    const float*    __restrict__ xd,
    int lane
) {
    const uint4* qs4 = reinterpret_cast<const uint4*>(w_qs);
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int sub = lane + pass * 32;
        const uint32_t ds16 = uint32_t(__ldg(w_ds + sub));
        const float s0 = fp8_e4m3_to_f32_dev(ds16 & 0xFFu);
        const float s1 = fp8_e4m3_to_f32_dev(ds16 >> 8);
        const float xs = __ldg(xd + sub);
        const uint4 qv4 = __ldcs(qs4 + sub);
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs + sub * 32) + 1);
        int id0 = 0, id1 = 0;
        id0 = __dp4a(nvfp4_pack4_prmt(qv4.x),       xa.x, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv4.x >> 16), xb.x, id1);
        id0 = __dp4a(nvfp4_pack4_prmt(qv4.y),       xa.y, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv4.y >> 16), xb.y, id1);
        id0 = __dp4a(nvfp4_pack4_prmt(qv4.z),       xa.z, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv4.z >> 16), xb.z, id1);
        id0 = __dp4a(nvfp4_pack4_prmt(qv4.w),       xa.w, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv4.w >> 16), xb.w, id1);
        acc = fmaf(xs, fmaf(s0, float(id0), s1 * float(id1)), acc);
    }
    return warp_sum(acc) * s2_half;
}

// =============================================================================
// T=1 Fused MoE Gate+Up+SiLU+Quant (NVFP4 PRMT SOA, EP=1 or EP=2!)
// =============================================================================
// Launch: grid = dim3(16, 8), block = 256 (8 warps x 4 rows = 32 rows = 1 Q8_1 block)
static __global__ void k_moe_gate_up_quant_nvfp4_prmt_t1(
    const MatNVFP4_SOA exps_gu,
    const int8_t*  __restrict__ xqs,       // [2048]
    const float*   __restrict__ xd,        // [64]
    const int32_t* __restrict__ local_e,   // [8] (local expert id)
    const int32_t* __restrict__ n_local_p, // [1]
    int8_t*        __restrict__ hid_qs,    // [8, 512]
    float*         __restrict__ hid_d,     // [8, 16]
    float*         __restrict__ hid_s      // [8, 16]
) {
    const int slot = blockIdx.y;
    if (slot >= *n_local_p) return;

    const int e_loc = local_e[slot];
    const int wid   = threadIdx.x >> 5; // 0..7
    const int lane  = threadIdx.x & 31;
    const int blk   = blockIdx.x;       // 0..15

    __shared__ float sm[32];
    const size_t exp_row_base = size_t(e_loc) * 1024ULL;
    const float s2_g = exps_gu.s2[e_loc * 2 + 0];
    const float s2_u = exps_gu.s2[e_loc * 2 + 1];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r_in_blk = wid * 4 + i;
        const int row = blk * 32 + r_in_blk;
        const size_t g_row = exp_row_base + size_t(row) * 2ULL;
        const size_t u_row = g_row + 1ULL;

        float g = warp_dot_nvfp4_prmt_k2048(
            exps_gu.qs + g_row * 1024ULL, exps_gu.ds + g_row * 64ULL, s2_g, xqs, xd, lane);
        float u = warp_dot_nvfp4_prmt_k2048(
            exps_gu.qs + u_row * 1024ULL, exps_gu.ds + u_row * 64ULL, s2_u, xqs, xd, lane);
        if (lane == 0) {
            float sg = g / (1.0f + expf(-g));
            sm[r_in_blk] = sg * u;
        }
    }
    __syncthreads();

    if (wid == 0) {
        warp_quant_q8_1_with_sum(
            sm[lane],
            hid_qs + size_t(slot) * 512 + blk * 32,
            hid_d  + size_t(slot) * 16 + blk,
            hid_s  + size_t(slot) * 16 + blk,
            lane);
    }
}

// =============================================================================
// T=1 MoE Down + Weighted Sum (NVFP4 PRMT HW16 SOA, EP=1 or EP=2!)
// =============================================================================
// Launch: grid = 2048 / 16 = 128, block = 256 (16 half-warps = 16 output rows)
static __global__ void k_moe_down_reduce_nvfp4_prmt_t1(
    const MatNVFP4_SOA exps_down,
    const int8_t*  __restrict__ hid_qs,    // [8, 512]
    const float*   __restrict__ hid_d,     // [8, 16]
    const int32_t* __restrict__ local_e,   // [8] (local expert id)
    const float*   __restrict__ local_w,   // [8]
    const int32_t* __restrict__ n_local_p, // [1]
    float*         __restrict__ out_f32    // [2048]
) {
    const int hw_id = threadIdx.x >> 4; // 0..15
    const int sub   = threadIdx.x & 15; // 0..15
    const int row   = blockIdx.x * 16 + hw_id;
    if (row >= 2048) return;

    const int n_loc = *n_local_p;
    float sum = 0.0f;
    for (int s = 0; s < n_loc; ++s) {
        const int e_loc = local_e[s];
        const size_t w_row = size_t(e_loc) * 2048ULL + size_t(row);
        const uint32_t ds16 = uint32_t(__ldg(exps_down.ds + w_row * 16ULL + sub));
        const float s0 = fp8_e4m3_to_f32_dev(ds16 & 0xFFu);
        const float s1 = fp8_e4m3_to_f32_dev(ds16 >> 8);
        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + w_row * 256ULL) + sub);

        const int4 xa = __ldg(reinterpret_cast<const int4*>(hid_qs + size_t(s) * 512 + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(hid_qs + size_t(s) * 512 + sub * 32) + 1);
        const float xs = __ldg(hid_d + size_t(s) * 16 + sub);

        int id0 = 0, id1 = 0;
        id0 = __dp4a(nvfp4_pack4_prmt(qv.x),       xa.x, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv.x >> 16), xb.x, id1);
        id0 = __dp4a(nvfp4_pack4_prmt(qv.y),       xa.y, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv.y >> 16), xb.y, id1);
        id0 = __dp4a(nvfp4_pack4_prmt(qv.z),       xa.z, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv.z >> 16), xb.z, id1);
        id0 = __dp4a(nvfp4_pack4_prmt(qv.w),       xa.w, id0);
        id1 = __dp4a(nvfp4_pack4_prmt(qv.w >> 16), xb.w, id1);

        float val = xs * fmaf(s0, float(id0), s1 * float(id1));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
        }
        sum = fmaf(local_w[s] * exps_down.s2[e_loc], val, sum);
    }
    if (sub == 0) out_f32[row] = sum;
}

// =============================================================================
// Batched Grouped MoE Gate+Up+SiLU+Quant (NVFP4 PRMT SOA, nb==1 fast path + 4-tok reuse!)
// =============================================================================
// Launch: grid = dim3(16, max_u), block = 256 (8 warps x 4 rows = 32 rows = 1 Q8_1 block)
static __global__ void k_moe_batch_gate_up_quant_nvfp4_prmt(
    const MatNVFP4_SOA exps_gu,
    const int8_t*  __restrict__ xqs_all,  // [T, 2048]
    const float*   __restrict__ xd_all,   // [T, 64]
    const int32_t* __restrict__ uniq_e,   // [max_u]
    const int32_t* __restrict__ uniq_off, // [max_u + 1]
    const int32_t* __restrict__ n_uniq_p, // [1]
    const int32_t* __restrict__ pair_tok, // [T * 8]
    int8_t*        __restrict__ pair_qs,  // [T * 8, 512]
    float*         __restrict__ pair_d,   // [T * 8, 16]
    float*         __restrict__ pair_s    // [T * 8, 16]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq_p) return;

    const int e_loc = uniq_e[u];
    const int p0 = uniq_off[u];
    const int p1 = uniq_off[u + 1];
    if (p0 >= p1) return;

    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x;       // 0..15

    __shared__ float sm[4][32];
    const size_t exp_row_base = size_t(e_loc) * 1024ULL;
    const float s2_g = exps_gu.s2[e_loc * 2 + 0];
    const float s2_u = exps_gu.s2[e_loc * 2 + 1];

    // Fast path for single-token experts (~75% at T=8): minimal register pressure!
    if (p1 - p0 == 1) {
        const int tok = pair_tok[p0];
        const int8_t* txqs = xqs_all + size_t(tok) * 2048;
        const float*  txd  = xd_all  + size_t(tok) * 64;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r_in_blk = wid * 4 + i;
            const int row = blk * 32 + r_in_blk;
            const size_t g_row = exp_row_base + size_t(row) * 2ULL;
            const size_t u_row = g_row + 1ULL;
            float g = warp_dot_nvfp4_prmt_k2048(
                exps_gu.qs + g_row * 1024ULL, exps_gu.ds + g_row * 64ULL, s2_g, txqs, txd, lane);
            float uv = warp_dot_nvfp4_prmt_k2048(
                exps_gu.qs + u_row * 1024ULL, exps_gu.ds + u_row * 64ULL, s2_u, txqs, txd, lane);
            if (lane == 0) {
                float sg = g / (1.0f + expf(-g));
                sm[0][r_in_blk] = sg * uv;
            }
        }
        __syncthreads();
        if (wid == 0) {
            warp_quant_q8_1_with_sum(
                sm[0][lane],
                pair_qs + size_t(p0) * 512 + blk * 32,
                pair_d  + size_t(p0) * 16 + blk,
                pair_s  + size_t(p0) * 16 + blk,
                lane);
        }
        return;
    }

    // Multi-token path: tile up to 4 pairs at a time, loading & unpacking each weight ONCE!
    for (int pb = p0; pb < p1; pb += 4) {
        const int nb = (p1 - pb < 4) ? (p1 - pb) : 4;
        int toks[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) toks[k] = (k < nb) ? pair_tok[pb + k] : 0;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r_in_blk = wid * 4 + i;
            const int row = blk * 32 + r_in_blk;
            const size_t g_row = exp_row_base + size_t(row) * 2ULL;
            const size_t u_row = g_row + 1ULL;
            const uint4* gqs4 = reinterpret_cast<const uint4*>(exps_gu.qs + g_row * 1024ULL);
            const uint4* uqs4 = reinterpret_cast<const uint4*>(exps_gu.qs + u_row * 1024ULL);
            const uint16_t* gds = exps_gu.ds + g_row * 64ULL;
            const uint16_t* uds = exps_gu.ds + u_row * 64ULL;

            float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int sub = lane + pass * 32;
                const uint32_t gds16 = uint32_t(__ldg(gds + sub));
                const float gs0 = fp8_e4m3_to_f32_dev(gds16 & 0xFFu);
                const float gs1 = fp8_e4m3_to_f32_dev(gds16 >> 8);
                const uint4 gqv = __ldcs(gqs4 + sub);
                const int ga0 = nvfp4_pack4_prmt(gqv.x),       gb0 = nvfp4_pack4_prmt(gqv.x >> 16);
                const int ga1 = nvfp4_pack4_prmt(gqv.y),       gb1 = nvfp4_pack4_prmt(gqv.y >> 16);
                const int ga2 = nvfp4_pack4_prmt(gqv.z),       gb2 = nvfp4_pack4_prmt(gqv.z >> 16);
                const int ga3 = nvfp4_pack4_prmt(gqv.w),       gb3 = nvfp4_pack4_prmt(gqv.w >> 16);

                const uint32_t uds16 = uint32_t(__ldg(uds + sub));
                const float us0 = fp8_e4m3_to_f32_dev(uds16 & 0xFFu);
                const float us1 = fp8_e4m3_to_f32_dev(uds16 >> 8);
                const uint4 uqv = __ldcs(uqs4 + sub);
                const int ua0 = nvfp4_pack4_prmt(uqv.x),       ub0 = nvfp4_pack4_prmt(uqv.x >> 16);
                const int ua1 = nvfp4_pack4_prmt(uqv.y),       ub1 = nvfp4_pack4_prmt(uqv.y >> 16);
                const int ua2 = nvfp4_pack4_prmt(uqv.z),       ub2 = nvfp4_pack4_prmt(uqv.z >> 16);
                const int ua3 = nvfp4_pack4_prmt(uqv.w),       ub3 = nvfp4_pack4_prmt(uqv.w >> 16);

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < nb) {
                        const int tk = toks[k];
                        const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(tk) * 2048 + sub * 32) + 0);
                        const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(tk) * 2048 + sub * 32) + 1);
                        const float xs = __ldg(xd_all + size_t(tk) * 64 + sub);

                        int gid0 = 0, gid1 = 0;
                        gid0 = __dp4a(ga0, xa.x, gid0); gid1 = __dp4a(gb0, xb.x, gid1);
                        gid0 = __dp4a(ga1, xa.y, gid0); gid1 = __dp4a(gb1, xb.y, gid1);
                        gid0 = __dp4a(ga2, xa.z, gid0); gid1 = __dp4a(gb2, xb.z, gid1);
                        gid0 = __dp4a(ga3, xa.w, gid0); gid1 = __dp4a(gb3, xb.w, gid1);
                        gacc[k] = fmaf(xs, fmaf(gs0, float(gid0), gs1 * float(gid1)), gacc[k]);

                        int uid0 = 0, uid1 = 0;
                        uid0 = __dp4a(ua0, xa.x, uid0); uid1 = __dp4a(ub0, xb.x, uid1);
                        uid0 = __dp4a(ua1, xa.y, uid0); uid1 = __dp4a(ub1, xb.y, uid1);
                        uid0 = __dp4a(ua2, xa.z, uid0); uid1 = __dp4a(ub2, xb.z, uid1);
                        uid0 = __dp4a(ua3, xa.w, uid0); uid1 = __dp4a(ub3, xb.w, uid1);
                        uacc[k] = fmaf(xs, fmaf(us0, float(uid0), us1 * float(uid1)), uacc[k]);
                    }
                }
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < nb) {
                    float g  = warp_sum(gacc[k]) * s2_g;
                    float uv = warp_sum(uacc[k]) * s2_u;
                    if (lane == 0) {
                        float sg = g / (1.0f + expf(-g));
                        sm[k][r_in_blk] = sg * uv;
                    }
                }
            }
        }
        __syncthreads();

        if (wid < nb) {
            const int p = pb + wid;
            warp_quant_q8_1_with_sum(
                sm[wid][lane],
                pair_qs + size_t(p) * 512 + blk * 32,
                pair_d  + size_t(p) * 16 + blk,
                pair_s  + size_t(p) * 16 + blk,
                lane);
        }
        __syncthreads();
    }
}

// =============================================================================
// High-Concurrency 32-Half-Warp (512-Thread) NVFP4 MoE Gate+Up+Quant (1 row/half-warp!)
// =============================================================================
// Launch: grid = dim3(16, max_u), block = 512 (32 half-warps = all 32 rows computed simultaneously!)
// Zero serial 4-row loop, interleaved Gate+Up __ldcs loads to hide GDDR6X latency!
static __global__ void k_moe_batch_gate_up_quant_nvfp4_hw16(
    const MatNVFP4_SOA exps_gu,
    const int8_t*  __restrict__ xqs_all,  // [T, 2048]
    const float*   __restrict__ xd_all,   // [T, 64]
    const int32_t* __restrict__ uniq_e,   // [max_u]
    const int32_t* __restrict__ uniq_off, // [max_u + 1]
    const int32_t* __restrict__ n_uniq_p, // [1]
    const int32_t* __restrict__ pair_tok, // [T * 8]
    int8_t*        __restrict__ pair_qs,  // [T * 8, 512]
    float*         __restrict__ pair_d,   // [T * 8, 16]
    float*         __restrict__ pair_s    // [T * 8, 16]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq_p) return;

    const int e_loc = uniq_e[u];
    const int p0 = uniq_off[u];
    const int p1 = uniq_off[u + 1];
    if (p0 >= p1) return;

    const int r_in_blk = threadIdx.x >> 4; // 0..31 (exact 1 row per half-warp!)
    const int lane16   = threadIdx.x & 15; // 0..15
    const int wid      = threadIdx.x >> 5; // 0..15
    const int lane     = threadIdx.x & 31;
    const int blk      = blockIdx.x;       // 0..15
    const int row      = blk * 32 + r_in_blk;

    const size_t exp_row_base = size_t(e_loc) * 1024ULL;
    const size_t g_row = exp_row_base + size_t(row) * 2ULL;
    const size_t u_row = g_row + 1ULL;

    const uint4*    g_qs4 = reinterpret_cast<const uint4*>(exps_gu.qs + g_row * 1024ULL);
    const uint16_t* g_dsp = exps_gu.ds + g_row * 64ULL;
    const uint4*    u_qs4 = reinterpret_cast<const uint4*>(exps_gu.qs + u_row * 1024ULL);
    const uint16_t* u_dsp = exps_gu.ds + u_row * 64ULL;
    const float s2_g = exps_gu.s2[e_loc * 2 + 0];
    const float s2_u = exps_gu.s2[e_loc * 2 + 1];

    __shared__ float sm[4][32];

    if (p1 - p0 == 1) {
        const int tok = pair_tok[p0];
        const int8_t* txqs = xqs_all + size_t(tok) * 2048;
        const float*  txd  = xd_all  + size_t(tok) * 64;

        float acc_g = 0.0f, acc_u = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int sub = lane16 + pass * 16;
            const uint4 gq = __ldcs(g_qs4 + sub);
            const uint4 uq = __ldcs(u_qs4 + sub);
            const uint32_t gds16 = uint32_t(__ldg(g_dsp + sub));
            const uint32_t uds16 = uint32_t(__ldg(u_dsp + sub));
            const float gs0 = fp8_e4m3_to_f32_dev(gds16 & 0xFFu);
            const float gs1 = fp8_e4m3_to_f32_dev(gds16 >> 8);
            const float us0 = fp8_e4m3_to_f32_dev(uds16 & 0xFFu);
            const float us1 = fp8_e4m3_to_f32_dev(uds16 >> 8);
            const int4 xa = __ldg(reinterpret_cast<const int4*>(txqs + sub * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(txqs + sub * 32) + 1);
            const float xs = __ldg(txd + sub);

            int gid0 = 0, gid1 = 0;
            gid0 = __dp4a(nvfp4_pack4_prmt(gq.x),       xa.x, gid0);
            gid1 = __dp4a(nvfp4_pack4_prmt(gq.x >> 16), xb.x, gid1);
            gid0 = __dp4a(nvfp4_pack4_prmt(gq.y),       xa.y, gid0);
            gid1 = __dp4a(nvfp4_pack4_prmt(gq.y >> 16), xb.y, gid1);
            gid0 = __dp4a(nvfp4_pack4_prmt(gq.z),       xa.z, gid0);
            gid1 = __dp4a(nvfp4_pack4_prmt(gq.z >> 16), xb.z, gid1);
            gid0 = __dp4a(nvfp4_pack4_prmt(gq.w),       xa.w, gid0);
            gid1 = __dp4a(nvfp4_pack4_prmt(gq.w >> 16), xb.w, gid1);
            acc_g = fmaf(xs, fmaf(gs0, float(gid0), gs1 * float(gid1)), acc_g);

            int uid0 = 0, uid1 = 0;
            uid0 = __dp4a(nvfp4_pack4_prmt(uq.x),       xa.x, uid0);
            uid1 = __dp4a(nvfp4_pack4_prmt(uq.x >> 16), xb.x, uid1);
            uid0 = __dp4a(nvfp4_pack4_prmt(uq.y),       xa.y, uid0);
            uid1 = __dp4a(nvfp4_pack4_prmt(uq.y >> 16), xb.y, uid1);
            uid0 = __dp4a(nvfp4_pack4_prmt(uq.z),       xa.z, uid0);
            uid1 = __dp4a(nvfp4_pack4_prmt(uq.z >> 16), xb.z, uid1);
            uid0 = __dp4a(nvfp4_pack4_prmt(uq.w),       xa.w, uid0);
            uid1 = __dp4a(nvfp4_pack4_prmt(uq.w >> 16), xb.w, uid1);
            acc_u = fmaf(xs, fmaf(us0, float(uid0), us1 * float(uid1)), acc_u);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, off, 16);
            acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, off, 16);
        }
        if (lane16 == 0) {
            const float g  = acc_g * s2_g;
            const float uv = acc_u * s2_u;
            sm[0][r_in_blk] = (g / (1.0f + expf(-g))) * uv;
        }
        __syncthreads();
        if (wid == 0) {
            warp_quant_q8_1_with_sum(
                sm[0][lane],
                pair_qs + size_t(p0) * 512 + blk * 32,
                pair_d  + size_t(p0) * 16 + blk,
                pair_s  + size_t(p0) * 16 + blk,
                lane);
        }
        return;
    }

    for (int base = p0; base < p1; base += 4) {
        const int nb = min(4, p1 - base);
        int toks[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) toks[k] = (k < nb) ? pair_tok[base + k] : pair_tok[base];

        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int sub = lane16 + pass * 16;
            const uint4 gq = __ldcs(g_qs4 + sub);
            const uint4 uq = __ldcs(u_qs4 + sub);
            const uint32_t gds16 = uint32_t(__ldg(g_dsp + sub));
            const uint32_t uds16 = uint32_t(__ldg(u_dsp + sub));
            const float gs0 = fp8_e4m3_to_f32_dev(gds16 & 0xFFu);
            const float gs1 = fp8_e4m3_to_f32_dev(gds16 >> 8);
            const float us0 = fp8_e4m3_to_f32_dev(uds16 & 0xFFu);
            const float us1 = fp8_e4m3_to_f32_dev(uds16 >> 8);

            const int ga0 = nvfp4_pack4_prmt(gq.x),       gb0 = nvfp4_pack4_prmt(gq.x >> 16);
            const int ga1 = nvfp4_pack4_prmt(gq.y),       gb1 = nvfp4_pack4_prmt(gq.y >> 16);
            const int ga2 = nvfp4_pack4_prmt(gq.z),       gb2 = nvfp4_pack4_prmt(gq.z >> 16);
            const int ga3 = nvfp4_pack4_prmt(gq.w),       gb3 = nvfp4_pack4_prmt(gq.w >> 16);

            const int ua0 = nvfp4_pack4_prmt(uq.x),       ub0 = nvfp4_pack4_prmt(uq.x >> 16);
            const int ua1 = nvfp4_pack4_prmt(uq.y),       ub1 = nvfp4_pack4_prmt(uq.y >> 16);
            const int ua2 = nvfp4_pack4_prmt(uq.z),       ub2 = nvfp4_pack4_prmt(uq.z >> 16);
            const int ua3 = nvfp4_pack4_prmt(uq.w),       ub3 = nvfp4_pack4_prmt(uq.w >> 16);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nb) break;
                const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32) + 0);
                const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32) + 1);
                const float xs = __ldg(xd_all + size_t(toks[k]) * 64 + sub);

                int gid0 = 0, gid1 = 0;
                gid0 = __dp4a(ga0, xa.x, gid0); gid1 = __dp4a(gb0, xb.x, gid1);
                gid0 = __dp4a(ga1, xa.y, gid0); gid1 = __dp4a(gb1, xb.y, gid1);
                gid0 = __dp4a(ga2, xa.z, gid0); gid1 = __dp4a(gb2, xb.z, gid1);
                gid0 = __dp4a(ga3, xa.w, gid0); gid1 = __dp4a(gb3, xb.w, gid1);
                acc_g[k] = fmaf(xs, fmaf(gs0, float(gid0), gs1 * float(gid1)), acc_g[k]);

                int uid0 = 0, uid1 = 0;
                uid0 = __dp4a(ua0, xa.x, uid0); uid1 = __dp4a(ub0, xb.x, uid1);
                uid0 = __dp4a(ua1, xa.y, uid0); uid1 = __dp4a(ub1, xb.y, uid1);
                uid0 = __dp4a(ua2, xa.z, uid0); uid1 = __dp4a(ub2, xb.z, uid1);
                uid0 = __dp4a(ua3, xa.w, uid0); uid1 = __dp4a(ub3, xb.w, uid1);
                acc_u[k] = fmaf(xs, fmaf(us0, float(uid0), us1 * float(uid1)), acc_u[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= nb) break;
            float g = acc_g[k], uv = acc_u[k];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                g  += __shfl_xor_sync(0xFFFFFFFFu, g,  off, 16);
                uv += __shfl_xor_sync(0xFFFFFFFFu, uv, off, 16);
            }
            if (lane16 == 0) {
                const float gs = g * s2_g;
                const float us = uv * s2_u;
                sm[k][r_in_blk] = (gs / (1.0f + expf(-gs))) * us;
            }
        }
        __syncthreads();
        if (wid < nb) {
            const int p = base + wid;
            warp_quant_q8_1_with_sum(
                sm[wid][lane],
                pair_qs + size_t(p) * 512 + blk * 32,
                pair_d  + size_t(p) * 16 + blk,
                pair_s  + size_t(p) * 16 + blk,
                lane);
        }
        __syncthreads();
    }
}

// =============================================================================
// Batched Grouped MoE Down (Deterministic, NVFP4 PRMT HW16 SOA — 16 rows/CTA!)
// =============================================================================
// Launch: grid = dim3(128, max_u), block = 256
static __global__ void k_moe_batch_down_nvfp4_prmt(
    const MatNVFP4_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,  // [T * 8, 512]
    const float*   __restrict__ pair_d,   // [T * 8, 16]
    const int32_t* __restrict__ uniq_e,   // [max_u]
    const int32_t* __restrict__ uniq_off, // [max_u + 1]
    const int32_t* __restrict__ n_uniq_p, // [1]
    float*         __restrict__ pair_out  // [T * 8, 2048]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq_p) return;

    const int e_loc = uniq_e[u];
    const int p0 = uniq_off[u];
    const int p1 = uniq_off[u + 1];
    if (p0 >= p1) return;

    const int hw_id = threadIdx.x >> 4; // 0..15 (16 rows/CTA)
    const int sub   = threadIdx.x & 15; // 0..15 (1 thread = 32 elems = 2 NVFP4 groups)
    const int row   = blockIdx.x * 16 + hw_id;
    if (row >= 2048) return;

    const size_t w_row = size_t(e_loc) * 2048ULL + size_t(row);
    const uint32_t ds16 = uint32_t(__ldg(exps_down.ds + w_row * 16ULL + sub));
    const float s0 = fp8_e4m3_to_f32_dev(ds16 & 0xFFu);
    const float s1 = fp8_e4m3_to_f32_dev(ds16 >> 8);
    const float s2 = exps_down.s2[e_loc];

    const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + w_row * 256ULL) + sub);
    const int qa0 = nvfp4_pack4_prmt(qv.x),       qb0 = nvfp4_pack4_prmt(qv.x >> 16);
    const int qa1 = nvfp4_pack4_prmt(qv.y),       qb1 = nvfp4_pack4_prmt(qv.y >> 16);
    const int qa2 = nvfp4_pack4_prmt(qv.z),       qb2 = nvfp4_pack4_prmt(qv.z >> 16);
    const int qa3 = nvfp4_pack4_prmt(qv.w),       qb3 = nvfp4_pack4_prmt(qv.w >> 16);

    for (int p = p0; p < p1; ++p) {
        const int4 xa = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 1);
        const float xs = __ldg(pair_d + size_t(p) * 16 + sub);

        int id0 = 0, id1 = 0;
        id0 = __dp4a(qa0, xa.x, id0); id1 = __dp4a(qb0, xb.x, id1);
        id0 = __dp4a(qa1, xa.y, id0); id1 = __dp4a(qb1, xb.y, id1);
        id0 = __dp4a(qa2, xa.z, id0); id1 = __dp4a(qb2, xb.z, id1);
        id0 = __dp4a(qa3, xa.w, id0); id1 = __dp4a(qb3, xb.w, id1);

        float val = xs * fmaf(s0, float(id0), s1 * float(id1));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
        }
        if (sub == 0) pair_out[size_t(p) * 2048 + row] = val * s2;
    }
}

// =============================================================================
// Grid-Stride Fused MoE Down (NVFP4 PRMT HW16) + Weighted AtomicAdd into moe_out!
// Launch: grid = dim3(128, min(32/48, max_u)), block = 256
// =============================================================================
static __global__ void k_moe_batch_down_nvfp4_prmt_atomic(
    const MatNVFP4_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,   // [T * 8, 512]
    const float*   __restrict__ pair_d,    // [T * 8, 16]
    const int32_t* __restrict__ uniq_e,    // [max_u]
    const int32_t* __restrict__ uniq_off,  // [max_u + 1]
    const int32_t* __restrict__ n_uniq_p,  // [1]
    const int32_t* __restrict__ pair_tok,  // [T * 8]
    const float*   __restrict__ pair_w,    // [T * 8]
    float*         __restrict__ moe_out    // [T, 2048] (pre-zeroed!)
) {
    const int n_u   = *n_uniq_p;
    const int hw_id = threadIdx.x >> 4; // 0..15
    const int sub   = threadIdx.x & 15; // 0..15
    const int row   = blockIdx.x * 16 + hw_id;
    if (row >= 2048) return;

    for (int u = blockIdx.y; u < n_u; u += gridDim.y) {
        const int e_loc = uniq_e[u];
        const int p0 = uniq_off[u];
        const int p1 = uniq_off[u + 1];
        if (p0 >= p1) continue;

        const size_t w_row = size_t(e_loc) * 2048ULL + size_t(row);
        const uint32_t ds16 = uint32_t(__ldg(exps_down.ds + w_row * 16ULL + sub));
        const float s0 = fp8_e4m3_to_f32_dev(ds16 & 0xFFu);
        const float s1 = fp8_e4m3_to_f32_dev(ds16 >> 8);
        const float s2 = exps_down.s2[e_loc];

        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + w_row * 256ULL) + sub);
        const int qa0 = nvfp4_pack4_prmt(qv.x),       qb0 = nvfp4_pack4_prmt(qv.x >> 16);
        const int qa1 = nvfp4_pack4_prmt(qv.y),       qb1 = nvfp4_pack4_prmt(qv.y >> 16);
        const int qa2 = nvfp4_pack4_prmt(qv.z),       qb2 = nvfp4_pack4_prmt(qv.z >> 16);
        const int qa3 = nvfp4_pack4_prmt(qv.w),       qb3 = nvfp4_pack4_prmt(qv.w >> 16);

        for (int p = p0; p < p1; ++p) {
            const int4 xa = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 1);
            const float xs = __ldg(pair_d + size_t(p) * 16 + sub);

            int id0 = 0, id1 = 0;
            id0 = __dp4a(qa0, xa.x, id0); id1 = __dp4a(qb0, xb.x, id1);
            id0 = __dp4a(qa1, xa.y, id0); id1 = __dp4a(qb1, xb.y, id1);
            id0 = __dp4a(qa2, xa.z, id0); id1 = __dp4a(qb2, xb.z, id1);
            id0 = __dp4a(qa3, xa.w, id0); id1 = __dp4a(qb3, xb.w, id1);

            float val = xs * fmaf(s0, float(id0), s1 * float(id1));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                val += __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
            }
            if (sub == 0) {
                atomicAdd(moe_out + size_t(pair_tok[p]) * 2048 + row, (pair_w[p] * s2) * val);
            }
        }
    }
}

} // namespace q4
