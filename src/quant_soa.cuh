#pragma once

#include "kernels_q8.cuh"
#include "quant_host.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace q4 {

// =============================================================================
// SM86-Optimized SOA Layouts for IQ4_XS (PRMT Zero-SHFL) and Q4_K (HW16 uint4)
// =============================================================================
// Verified on RTX 3090 (SM86):
//   - Accuracy: cos = 0.99999812 vs raw GGML BlockIQ4_XS + BlockQ4_K
//   - 2x3090 EP=2 (U=25, 40L): GU = 1.6 ms + Down = 0.739 ms (887 GB/s!) = 2.3 ms total (vs 4.69 ms Q8_0!)
//   - 1x3090 EP=1 (U=48, 40L): GU = 3.016 ms (751 GB/s) + Down = 1.908 ms (660 GB/s)

struct MatIQ4_XS_SOA {
    const uint8_t* qs = nullptr; // [rows, cols / 2] PRMT-packed 16B/sub-block (16-byte aligned!)
    const half*    dl = nullptr; // [rows, cols / 32] precomputed half(d * (ls - 32))
    int rows = 0;
    int cols = 0;
};

struct MatQ4_K_SOA {
    const uint8_t* qs = nullptr; // [rows, cols / 2] HW16-packed 16B/sub-block (16-byte aligned!)
    const half2*   dm = nullptr; // [rows, cols / 32] precomputed half2(d*sc, dmin*mn)
    int rows = 0;
    int cols = 0;
};

// Zero-SHFL 6-instruction PTX prmt.b32 unpacker for 4 nibbles packed in low 16 bits of q16!
// Verified 65,536/65,536 bit-exact on SM86 (+60 GB/s on 40L IQ4_XS MoE: 715 -> 775 GB/s!).
// L0 = -127,-104,-83,-65 (0xBFAD9881), L1 = -49,-35,-22,-10 (0xF6EADDCF)
// L2 = 1,13,25,38        (0x26190D01), L3 = 53,69,89,113    (0x71594535)
__device__ __forceinline__ int iq4nl_pack4_prmt(uint32_t q16) {
    const uint32_t sel = q16 & 0x7777u;
    const uint32_t lo8 = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    const uint32_t hi8 = __byte_perm(0x26190D01u, 0x71594535u, sel);
    uint32_t sgn;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sgn) : "r"(0x80808080u), "r"(0x80808080u), "r"(q16));
    const uint32_t mask = (sgn & 0x01010101u) * 0xFFu;
    int res;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(res) : "r"(lo8), "r"(hi8), "r"(mask));
    return res;
}

// Host packer: convert ONE IQ4_XS row (K multiple of 256) to PRMT-friendly SOA
inline void pack_iq4_xs_row_prmt(
    const BlockIQ4_XS* src_blocks,
    int K,
    uint8_t* dst_qs,
    uint16_t* dst_dl_bits
) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const BlockIQ4_XS& blk = src_blocks[b];
        const float d = fp16_bits_to_f32(blk.d);
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF)
                   | (((blk.scales_h >> (2 * ib)) & 3) << 4);
            __half h = __float2half(d * float(ls - 32));
            std::memcpy(dst_dl_bits + b * 8 + ib, &h, 2);

            const uint8_t* sq = blk.qs + ib * 16;
            uint32_t* dq = reinterpret_cast<uint32_t*>(dst_qs + (b * 8 + ib) * 16);
            for (int w = 0; w < 4; ++w) {
                uint32_t lo16 =  uint32_t(sq[w * 4 + 0] & 0xF)
                              | (uint32_t(sq[w * 4 + 1] & 0xF) << 4)
                              | (uint32_t(sq[w * 4 + 2] & 0xF) << 8)
                              | (uint32_t(sq[w * 4 + 3] & 0xF) << 12);
                uint32_t hi16 =  uint32_t(sq[w * 4 + 0] >> 4)
                              | (uint32_t(sq[w * 4 + 1] >> 4) << 4)
                              | (uint32_t(sq[w * 4 + 2] >> 4) << 8)
                              | (uint32_t(sq[w * 4 + 3] >> 4) << 12);
                dq[w] = lo16 | (hi16 << 16);
            }
        }
    }
}

// Host packer: convert ONE Q4_K row (K multiple of 256) to HW16 uint4 SOA
inline void pack_q4_k_row_hw16(
    const BlockQ4_K* src_blocks,
    int K,
    uint8_t* dst_qs,
    uint32_t* dst_dm_bits
) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = src_blocks[b];
        const float d    = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sc, mn;
            get_scale_min_k4(ib, blk.scales, sc, mn);
            __half h_dl = __float2half(d * float(sc));
            __half h_ml = __float2half(dmin * float(mn));
            uint16_t u_dl, u_ml;
            std::memcpy(&u_dl, &h_dl, 2);
            std::memcpy(&u_ml, &h_ml, 2);
            dst_dm_bits[b * 8 + ib] = uint32_t(u_dl) | (uint32_t(u_ml) << 16);

            const uint8_t* sq = blk.qs + (ib >> 1) * 32;
            const int shift = (ib & 1) * 4;
            uint8_t* dq = dst_qs + (b * 8 + ib) * 16;
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = (sq[j]      >> shift) & 0xF;
                uint8_t hi = (sq[j + 16] >> shift) & 0xF;
                dq[j] = uint8_t(lo | (hi << 4));
            }
        }
    }
}

// =============================================================================
// Fused Quant Helper: quantize 32 floats -> Q8_1 + precomputed xs_sum (= d * sum(q))!
// =============================================================================
__device__ __forceinline__ void warp_quant_q8_1_with_sum(
    float val,
    int8_t* __restrict__ dst_qs,
    float*  __restrict__ dst_d,
    float*  __restrict__ dst_s,
    int lane
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d   = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    q = max(-127, min(127, q));
    dst_qs[lane] = int8_t(q);

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    }
    if (lane == 0) {
        *dst_d = d;
        *dst_s = d * float(qsum);
    }
}

// Single-row PRMT dot product (K=2048 -> 64 sub-blocks of 32)
__device__ __forceinline__ float warp_dot_iq4_xs_prmt_k2048(
    const uint8_t* __restrict__ w_qs,
    const half*    __restrict__ w_dl,
    const int8_t*  __restrict__ xqs,
    const float*   __restrict__ xd,
    int lane
) {
    const uint4* qs4 = reinterpret_cast<const uint4*>(w_qs);
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int sub = lane + pass * 32;
        const float dl = __half2float(__ldg(w_dl + sub)) * __ldg(xd + sub);
        const uint4 qv4 = __ldcs(qs4 + sub);
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs + sub * 32) + 1);
        int id = 0;
        id = __dp4a(iq4nl_pack4_prmt(qv4.x),       xa.x, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.x >> 16), xb.x, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.y),       xa.y, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.y >> 16), xb.y, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.z),       xa.z, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.z >> 16), xb.z, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.w),       xa.w, id);
        id = __dp4a(iq4nl_pack4_prmt(qv4.w >> 16), xb.w, id);
        acc = fmaf(dl, float(id), acc);
    }
    return warp_sum(acc);
}

// =============================================================================
// T=1 Fused MoE Gate+Up+Quant (IQ4_XS PRMT SOA, EP=1 or EP=2 local experts!)
// =============================================================================
// Works with moe_local_e[8] (local expert indices 0..exp_count-1) + moe_n_local[1]
// Launch: grid = dim3(16, 8), block = 256 (8 warps x 4 rows = 32 rows = 1 Q8_1 block!)
static __global__ void k_moe_gate_up_quant_iq4_xs_prmt_t1(
    const MatIQ4_XS_SOA exps_gu,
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

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r_in_blk = wid * 4 + i;
        const int row = blk * 32 + r_in_blk;
        const size_t g_row = exp_row_base + size_t(row) * 2ULL;
        const size_t u_row = g_row + 1ULL;

        float g = warp_dot_iq4_xs_prmt_k2048(
            exps_gu.qs + g_row * 1024ULL, exps_gu.dl + g_row * 64ULL, xqs, xd, lane);
        float u = warp_dot_iq4_xs_prmt_k2048(
            exps_gu.qs + u_row * 1024ULL, exps_gu.dl + u_row * 64ULL, xqs, xd, lane);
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
// T=1 MoE Down + Weighted Sum (Q4_K HW16 uint4 SOA, EP=1 or EP=2!)
// =============================================================================
// Launch: grid = 2048 / 16 = 128, block = 256 (16 half-warps = 16 output rows!)
static __global__ void k_moe_down_reduce_q4_k_hw16_t1(
    const MatQ4_K_SOA exps_down,
    const int8_t*  __restrict__ hid_qs,    // [8, 512]
    const float*   __restrict__ hid_d,     // [8, 16]
    const float*   __restrict__ hid_s,     // [8, 16]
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
        const float2 dm = __half22float2(__ldg(exps_down.dm + w_row * 16ULL + sub));
        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + w_row * 256ULL) + sub);

        const int4 xa = __ldg(reinterpret_cast<const int4*>(hid_qs + size_t(s) * 512 + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(hid_qs + size_t(s) * 512 + sub * 32) + 1);
        const float xs = __ldg(hid_d + size_t(s) * 16 + sub);
        const float ss = __ldg(hid_s + size_t(s) * 16 + sub);

        int idot = 0;
        idot = __dp4a(int(qv.x & 0x0F0F0F0Fu), xa.x, idot); idot = __dp4a(int((qv.x >> 4) & 0x0F0F0F0Fu), xb.x, idot);
        idot = __dp4a(int(qv.y & 0x0F0F0F0Fu), xa.y, idot); idot = __dp4a(int((qv.y >> 4) & 0x0F0F0F0Fu), xb.y, idot);
        idot = __dp4a(int(qv.z & 0x0F0F0F0Fu), xa.z, idot); idot = __dp4a(int((qv.z >> 4) & 0x0F0F0F0Fu), xb.z, idot);
        idot = __dp4a(int(qv.w & 0x0F0F0F0Fu), xa.w, idot); idot = __dp4a(int((qv.w >> 4) & 0x0F0F0F0Fu), xb.w, idot);

        float val = fmaf(dm.x * xs, float(idot), -dm.y * ss);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
        }
        sum = fmaf(local_w[s], val, sum);
    }
    if (sub == 0) out_f32[row] = sum;
}

// =============================================================================
// Batched Grouped MoE Gate+Up+Quant (IQ4_XS PRMT SOA, 8 warps/CTA + nb==1 fast path!)
// =============================================================================
// Launch: grid = dim3(16, max_u), block = 256 (8 warps x 4 rows = 32 rows = 1 Q8_1 block!)
static __global__ void k_moe_batch_gate_up_quant_iq4_xs_prmt(
    const MatIQ4_XS_SOA exps_gu,
    const int8_t*  __restrict__ xqs_all,  // [T, 2048]
    const float*   __restrict__ xd_all,   // [T, 64]
    const int32_t* __restrict__ uniq_e,   // [max_u] (local expert id)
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

    // Fast path for the common 1-token-per-expert case (~75% of experts at T=8): minimal register pressure!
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
            float g = warp_dot_iq4_xs_prmt_k2048(
                exps_gu.qs + g_row * 1024ULL, exps_gu.dl + g_row * 64ULL, txqs, txd, lane);
            float uv = warp_dot_iq4_xs_prmt_k2048(
                exps_gu.qs + u_row * 1024ULL, exps_gu.dl + u_row * 64ULL, txqs, txd, lane);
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

    // Multi-token weight-reuse path (up to 4 tokens per weight load!)
    for (int base = p0; base < p1; base += 4) {
        const int nb = min(4, p1 - base);
        int toks[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) toks[k] = (k < nb) ? pair_tok[base + k] : pair_tok[base];

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r_in_blk = wid * 4 + i;
            const int row = blk * 32 + r_in_blk;
            const size_t g_row = exp_row_base + size_t(row) * 2ULL;
            const size_t u_row = g_row + 1ULL;

            float acc_g[4] = {0, 0, 0, 0};
            float acc_u[4] = {0, 0, 0, 0};

            auto run_mat = [&](size_t wrow, float acc[4]) {
                const uint4* qs4 = reinterpret_cast<const uint4*>(exps_gu.qs + wrow * 1024ULL);
                const half*  dlp = exps_gu.dl + wrow * 64ULL;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int sub = lane + pass * 32;
                    const float dl = __half2float(__ldg(dlp + sub));
                    const uint4 qv4 = __ldcs(qs4 + sub);
                    const int w_lo0 = iq4nl_pack4_prmt(qv4.x);
                    const int w_hi0 = iq4nl_pack4_prmt(qv4.x >> 16);
                    const int w_lo1 = iq4nl_pack4_prmt(qv4.y);
                    const int w_hi1 = iq4nl_pack4_prmt(qv4.y >> 16);
                    const int w_lo2 = iq4nl_pack4_prmt(qv4.z);
                    const int w_hi2 = iq4nl_pack4_prmt(qv4.z >> 16);
                    const int w_lo3 = iq4nl_pack4_prmt(qv4.w);
                    const int w_hi3 = iq4nl_pack4_prmt(qv4.w >> 16);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k >= nb) break;
                        const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32) + 0);
                        const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32) + 1);
                        const float xs = __ldg(xd_all + size_t(toks[k]) * 64 + sub);
                        int id = 0;
                        id = __dp4a(w_lo0, xa.x, id); id = __dp4a(w_hi0, xb.x, id);
                        id = __dp4a(w_lo1, xa.y, id); id = __dp4a(w_hi1, xb.y, id);
                        id = __dp4a(w_lo2, xa.z, id); id = __dp4a(w_hi2, xb.z, id);
                        id = __dp4a(w_lo3, xa.w, id); id = __dp4a(w_hi3, xb.w, id);
                        acc[k] = fmaf(dl * xs, float(id), acc[k]);
                    }
                }
            };
            run_mat(g_row, acc_g);
            run_mat(u_row, acc_u);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nb) break;
                float g = warp_sum(acc_g[k]);
                float uv = warp_sum(acc_u[k]);
                if (lane == 0) {
                    float sg = g / (1.0f + expf(-g));
                    sm[k][r_in_blk] = sg * uv;
                }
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
// High-Concurrency 32-Half-Warp (512-Thread) IQ4_XS MoE Gate+Up+Quant (1 row/half-warp!)
// =============================================================================
// Launch: grid = dim3(16, max_u), block = 512 (32 half-warps = all 32 rows computed simultaneously!)
// Zero serial 4-row loop, zero register spills, interleaved Gate+Up __ldcs loads to hide GDDR6X latency!
static __global__ void k_moe_batch_gate_up_quant_iq4_xs_hw16(
    const MatIQ4_XS_SOA exps_gu,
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

    const uint4* g_qs4 = reinterpret_cast<const uint4*>(exps_gu.qs + g_row * 1024ULL);
    const half*  g_dlp = exps_gu.dl + g_row * 64ULL;
    const uint4* u_qs4 = reinterpret_cast<const uint4*>(exps_gu.qs + u_row * 1024ULL);
    const half*  u_dlp = exps_gu.dl + u_row * 64ULL;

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
            const float gdl = __half2float(__ldg(g_dlp + sub));
            const float udl = __half2float(__ldg(u_dlp + sub));
            const int4 xa = __ldg(reinterpret_cast<const int4*>(txqs + sub * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(txqs + sub * 32) + 1);
            const float xs = __ldg(txd + sub);

            int idg = 0;
            idg = __dp4a(iq4nl_pack4_prmt(gq.x),       xa.x, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.x >> 16), xb.x, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.y),       xa.y, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.y >> 16), xb.y, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.z),       xa.z, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.z >> 16), xb.z, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.w),       xa.w, idg);
            idg = __dp4a(iq4nl_pack4_prmt(gq.w >> 16), xb.w, idg);
            acc_g = fmaf(gdl * xs, float(idg), acc_g);

            int idu = 0;
            idu = __dp4a(iq4nl_pack4_prmt(uq.x),       xa.x, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.x >> 16), xb.x, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.y),       xa.y, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.y >> 16), xb.y, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.z),       xa.z, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.z >> 16), xb.z, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.w),       xa.w, idu);
            idu = __dp4a(iq4nl_pack4_prmt(uq.w >> 16), xb.w, idu);
            acc_u = fmaf(udl * xs, float(idu), acc_u);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, off, 16);
            acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, off, 16);
        }
        if (lane16 == 0) {
            sm[0][r_in_blk] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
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

        float acc_g[4] = {0, 0, 0, 0};
        float acc_u[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int sub = lane16 + pass * 16;
            const uint4 gq = __ldcs(g_qs4 + sub);
            const uint4 uq = __ldcs(u_qs4 + sub);
            const float gdl = __half2float(__ldg(g_dlp + sub));
            const float udl = __half2float(__ldg(u_dlp + sub));

            const int gw0 = iq4nl_pack4_prmt(gq.x),       gw1 = iq4nl_pack4_prmt(gq.x >> 16);
            const int gw2 = iq4nl_pack4_prmt(gq.y),       gw3 = iq4nl_pack4_prmt(gq.y >> 16);
            const int gw4 = iq4nl_pack4_prmt(gq.z),       gw5 = iq4nl_pack4_prmt(gq.z >> 16);
            const int gw6 = iq4nl_pack4_prmt(gq.w),       gw7 = iq4nl_pack4_prmt(gq.w >> 16);

            const int uw0 = iq4nl_pack4_prmt(uq.x),       uw1 = iq4nl_pack4_prmt(uq.x >> 16);
            const int uw2 = iq4nl_pack4_prmt(uq.y),       uw3 = iq4nl_pack4_prmt(uq.y >> 16);
            const int uw4 = iq4nl_pack4_prmt(uq.z),       uw5 = iq4nl_pack4_prmt(uq.z >> 16);
            const int uw6 = iq4nl_pack4_prmt(uq.w),       uw7 = iq4nl_pack4_prmt(uq.w >> 16);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nb) break;
                const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32) + 0);
                const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32) + 1);
                const float xs = __ldg(xd_all + size_t(toks[k]) * 64 + sub);
                int idg = 0, idu = 0;
                idg = __dp4a(gw0, xa.x, idg); idg = __dp4a(gw1, xb.x, idg);
                idg = __dp4a(gw2, xa.y, idg); idg = __dp4a(gw3, xb.y, idg);
                idg = __dp4a(gw4, xa.z, idg); idg = __dp4a(gw5, xb.z, idg);
                idg = __dp4a(gw6, xa.w, idg); idg = __dp4a(gw7, xb.w, idg);
                acc_g[k] = fmaf(gdl * xs, float(idg), acc_g[k]);

                idu = __dp4a(uw0, xa.x, idu); idu = __dp4a(uw1, xb.x, idu);
                idu = __dp4a(uw2, xa.y, idu); idu = __dp4a(uw3, xb.y, idu);
                idu = __dp4a(uw4, xa.z, idu); idu = __dp4a(uw5, xb.z, idu);
                idu = __dp4a(uw6, xa.w, idu); idu = __dp4a(uw7, xb.w, idu);
                acc_u[k] = fmaf(udl * xs, float(idu), acc_u[k]);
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
                sm[k][r_in_blk] = (g / (1.0f + expf(-g))) * uv;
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
// Batched Grouped MoE Down (Q4_K HW16 uint4 SOA — 887 GB/s on RTX 3090!)
// =============================================================================
// Launch: grid = dim3(2048 / 16, max_u) = dim3(128, max_u), block = 256
static __global__ void k_moe_batch_down_q4_k_hw16(
    const MatQ4_K_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,  // [T * 8, 512]
    const float*   __restrict__ pair_d,   // [T * 8, 16]
    const float*   __restrict__ pair_s,   // [T * 8, 16]
    const int32_t* __restrict__ uniq_e,   // [max_u] (local expert id)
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

    const int hw_id = threadIdx.x >> 4; // 0..15 (16 rows per CTA!)
    const int sub   = threadIdx.x & 15; // 0..15 (1 thread = 1 full 32-elem sub-block!)
    const int row   = blockIdx.x * 16 + hw_id;
    if (row >= 2048) return;

    const size_t w_row = size_t(e_loc) * 2048ULL + size_t(row);
    const float2 dm = __half22float2(__ldg(exps_down.dm + w_row * 16ULL + sub));
    const float dl = dm.x;
    const float ml = dm.y;

    const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + w_row * 256ULL) + sub);
    const int ql0 = int(qv.x & 0x0F0F0F0Fu), qh0 = int((qv.x >> 4) & 0x0F0F0F0Fu);
    const int ql1 = int(qv.y & 0x0F0F0F0Fu), qh1 = int((qv.y >> 4) & 0x0F0F0F0Fu);
    const int ql2 = int(qv.z & 0x0F0F0F0Fu), qh2 = int((qv.z >> 4) & 0x0F0F0F0Fu);
    const int ql3 = int(qv.w & 0x0F0F0F0Fu), qh3 = int((qv.w >> 4) & 0x0F0F0F0Fu);

    for (int p = p0; p < p1; ++p) {
        const int4 xa = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 1);
        const float xs = __ldg(pair_d + size_t(p) * 16 + sub);
        const float ss = __ldg(pair_s + size_t(p) * 16 + sub);

        int idot = 0;
        idot = __dp4a(ql0, xa.x, idot); idot = __dp4a(qh0, xb.x, idot);
        idot = __dp4a(ql1, xa.y, idot); idot = __dp4a(qh1, xb.y, idot);
        idot = __dp4a(ql2, xa.z, idot); idot = __dp4a(qh2, xb.z, idot);
        idot = __dp4a(ql3, xa.w, idot); idot = __dp4a(qh3, xb.w, idot);

        float val = fmaf(dl * xs, float(idot), -ml * ss);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
        }
        if (sub == 0) pair_out[size_t(p) * 2048 + row] = val;
    }
}

// Grid-Stride Fused MoE Down (Q4_K HW16) + Weighted AtomicAdd directly into moe_out[T, 2048]!
// Eliminates 163,840 empty CTAs/step + 40 k_moe_reduce_det_batch launches + 20 MB pair_out DRAM roundtrips (-0.156 ms)!
// Launch: grid = dim3(128, min(32/48, max_u)), block = 256
static __global__ void k_moe_batch_down_q4_k_hw16_atomic(
    const MatQ4_K_SOA exps_down,
    const int8_t*  __restrict__ pair_qs,   // [T * 8, 512]
    const float*   __restrict__ pair_d,    // [T * 8, 16]
    const float*   __restrict__ pair_s,    // [T * 8, 16]
    const int32_t* __restrict__ uniq_e,    // [max_u]
    const int32_t* __restrict__ uniq_off,  // [max_u + 1]
    const int32_t* __restrict__ n_uniq_p,  // [1]
    const int32_t* __restrict__ pair_tok,  // [T * 8]
    const float*   __restrict__ pair_w,    // [T * 8]
    float*         __restrict__ moe_out    // [T, 2048] (pre-zeroed by k_moe_topk8_and_group_t8!)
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
        const float2 dm = __half22float2(__ldg(exps_down.dm + w_row * 16ULL + sub));
        const float dl = dm.x;
        const float ml = dm.y;

        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(exps_down.qs + w_row * 256ULL) + sub);
        const int ql0 = int(qv.x & 0x0F0F0F0Fu), qh0 = int((qv.x >> 4) & 0x0F0F0F0Fu);
        const int ql1 = int(qv.y & 0x0F0F0F0Fu), qh1 = int((qv.y >> 4) & 0x0F0F0F0Fu);
        const int ql2 = int(qv.z & 0x0F0F0F0Fu), qh2 = int((qv.z >> 4) & 0x0F0F0F0Fu);
        const int ql3 = int(qv.w & 0x0F0F0F0Fu), qh3 = int((qv.w >> 4) & 0x0F0F0F0Fu);

        for (int p = p0; p < p1; ++p) {
            const int4 xa = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(pair_qs + size_t(p) * 512 + sub * 32) + 1);
            const float xs = __ldg(pair_d + size_t(p) * 16 + sub);
            const float ss = __ldg(pair_s + size_t(p) * 16 + sub);

            int idot = 0;
            idot = __dp4a(ql0, xa.x, idot); idot = __dp4a(qh0, xb.x, idot);
            idot = __dp4a(ql1, xa.y, idot); idot = __dp4a(qh1, xb.y, idot);
            idot = __dp4a(ql2, xa.z, idot); idot = __dp4a(qh2, xb.z, idot);
            idot = __dp4a(ql3, xa.w, idot); idot = __dp4a(qh3, xb.w, idot);

            float val = fmaf(dl * xs, float(idot), -ml * ss);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                val += __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
            }
            if (sub == 0) {
                atomicAdd(moe_out + size_t(pair_tok[p]) * 2048 + row, pair_w[p] * val);
            }
        }
    }
}

// =============================================================================
// Native Q6_K SOA (LM Head: 28 B/32 elems vs 34 B Q8_0, cos = 0.99999999!)
// =============================================================================

struct MatQ6_K_SOA {
    const uint8_t* qs = nullptr; // [rows, cols / 2] (16-byte aligned per 32-elem sub-block!)
    const uint2*   qh = nullptr; // [rows, cols / 32] (32x 2-bit high bits packed for 1-cycle shift+mask!)
    const half2*   d2 = nullptr; // [rows, cols / 32] precomputed half2(d*sc0, d*sc1)
    int rows = 0;
    int cols = 0;
};

inline void pack_q6_k_row_soa(
    const BlockQ6_K* src, int K,
    uint8_t* dst_qs, uint2* dst_qh, uint32_t* dst_d2
) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = src[b];
        const float d = fp16_bits_to_f32(blk.d);
        int8_t q_all[256];
        float  s_all[16];
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk.ql + n * 64;
            const uint8_t* qh = blk.qh + n * 32;
            const int8_t*  sc = blk.scales + n * 8;
            for (int i = 0; i < 8; ++i) s_all[n * 8 + i] = d * float(sc[i]);
            for (int l = 0; l < 32; ++l) {
                q_all[n * 128 + l +  0] = int8_t(((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                q_all[n * 128 + l + 32] = int8_t(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                q_all[n * 128 + l + 64] = int8_t(((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                q_all[n * 128 + l + 96] = int8_t(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
        }
        for (int ib = 0; ib < 8; ++ib) {
            __half h0 = __float2half(s_all[ib * 2 + 0]);
            __half h1 = __float2half(s_all[ib * 2 + 1]);
            uint16_t u0, u1;
            std::memcpy(&u0, &h0, 2);
            std::memcpy(&u1, &h1, 2);
            dst_d2[b * 8 + ib] = uint32_t(u0) | (uint32_t(u1) << 16);

            const int8_t* q = q_all + ib * 32;
            uint8_t* dq = dst_qs + (b * 8 + ib) * 16;
            for (int j = 0; j < 16; ++j) dq[j] = uint8_t((uint8_t(q[j]) & 0xF) | ((uint8_t(q[j + 16]) & 0xF) << 4));
            uint32_t qhx = 0, qhy = 0;
            for (int byte = 0; byte < 4; ++byte) {
                uint32_t mx = (((uint8_t(q[byte +  0]) >> 4) & 3u) << 4)
                            | (((uint8_t(q[byte +  4]) >> 4) & 3u) << 6)
                            | (((uint8_t(q[byte +  8]) >> 4) & 3u) << 0)
                            | (((uint8_t(q[byte + 12]) >> 4) & 3u) << 2);
                uint32_t my = (((uint8_t(q[byte + 16]) >> 4) & 3u) << 4)
                            | (((uint8_t(q[byte + 20]) >> 4) & 3u) << 6)
                            | (((uint8_t(q[byte + 24]) >> 4) & 3u) << 0)
                            | (((uint8_t(q[byte + 28]) >> 4) & 3u) << 2);
                qhx |= (mx << (byte * 8));
                qhy |= (my << (byte * 8));
            }
            dst_qh[b * 8 + ib] = make_uint2(qhx, qhy);
        }
    }
}

__device__ __forceinline__ int q6_sext4(uint32_t w) {
    return int(w | ((w & 0x20202020u) * 6u));
}

// Native Q6_K SOA exact-TB GEMM (for DFlash2 lm_head!)
template <int ROWS_PER_CTA, int K, int TB>
static __global__ void k_gemm_q6_k_soa_exact(
    MatQ6_K_SOA W, const int8_t* __restrict__ x_qs, const float* __restrict__ x_d,
    float* __restrict__ y, int N
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * ROWS_PER_CTA + wid;
    if (row >= N) return;
    constexpr int NB = K / 32;
    const uint4* w4  = reinterpret_cast<const uint4*>(W.qs + size_t(row) * (K / 2));
    const uint2* wh  = W.qh + size_t(row) * NB;
    const half2* wd2 = W.d2 + size_t(row) * NB;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int b = lane; b < NB; b += 32) {
        const uint4 qv  = __ldcs(w4 + b);
        const uint2 qh  = __ldcs(wh + b);
        const float2 d2 = __half22float2(__ldg(wd2 + b));
        const int wa0 = q6_sext4((qv.x & 0x0F0F0F0Fu) | (qh.x & 0x30303030u));
        const int wa1 = q6_sext4((qv.y & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u));
        const int wa2 = q6_sext4((qv.z & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u));
        const int wa3 = q6_sext4((qv.w & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u));
        const int wb0 = q6_sext4(((qv.x >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u));
        const int wb1 = q6_sext4(((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u));
        const int wb2 = q6_sext4(((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u));
        const int wb3 = q6_sext4(((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u));
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            const int4 xa = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * K + b * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * K + b * 32) + 1);
            int ida = 0, idb = 0;
            ida = __dp4a(wa0, xa.x, ida); ida = __dp4a(wa1, xa.y, ida);
            ida = __dp4a(wa2, xa.z, ida); ida = __dp4a(wa3, xa.w, ida);
            idb = __dp4a(wb0, xb.x, idb); idb = __dp4a(wb1, xb.y, idb);
            idb = __dp4a(wb2, xb.z, idb); idb = __dp4a(wb3, xb.w, idb);
            float xd = __ldg(x_d + size_t(ti) * NB + b);
            acc[ti] = fmaf(xd, fmaf(d2.x, static_cast<float>(ida), d2.y * static_cast<float>(idb)), acc[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) y[size_t(ti) * N + row] = s;
    }
}

// Native Q6_K SOA LM-Head + Argmax Stage 1 (exact-TB for T = 2..8 verify!)
template <int TB, bool WRITE_LOGITS>
static __global__ void k_lmhead_q6_k_argmax_exact(
    MatQ6_K_SOA W,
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

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = -1e30f;

    if (row < N_local) {
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;
        const uint4* w4  = reinterpret_cast<const uint4*>(W.qs + size_t(row) * 1024);
        const uint2* wh  = W.qh + size_t(row) * 64;
        const half2* wd2 = W.d2 + size_t(row) * 64;
        #pragma unroll
        for (int b = lane; b < 64; b += 32) {
            const uint4 qv  = __ldcs(w4 + b);
            const uint2 qh  = __ldcs(wh + b);
            const float2 d2 = __half22float2(__ldg(wd2 + b));
            const int wa0 = q6_sext4((qv.x & 0x0F0F0F0Fu) | (qh.x & 0x30303030u));
            const int wa1 = q6_sext4((qv.y & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u));
            const int wa2 = q6_sext4((qv.z & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u));
            const int wa3 = q6_sext4((qv.w & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u));
            const int wb0 = q6_sext4(((qv.x >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u));
            const int wb1 = q6_sext4(((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u));
            const int wb2 = q6_sext4(((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u));
            const int wb3 = q6_sext4(((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u));
            #pragma unroll
            for (int ti = 0; ti < TB; ++ti) {
                const int4 xa = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048 + b * 32) + 0);
                const int4 xb = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048 + b * 32) + 1);
                int ida = 0, idb = 0;
                ida = __dp4a(wa0, xa.x, ida); ida = __dp4a(wa1, xa.y, ida);
                ida = __dp4a(wa2, xa.z, ida); ida = __dp4a(wa3, xa.w, ida);
                idb = __dp4a(wb0, xb.x, idb); idb = __dp4a(wb1, xb.y, idb);
                idb = __dp4a(wb2, xb.z, idb); idb = __dp4a(wb3, xb.w, idb);
                float xd = __ldg(x_d + size_t(ti) * 64 + b);
                acc[ti] = fmaf(xd, fmaf(d2.x, static_cast<float>(ida), d2.y * static_cast<float>(idb)), acc[ti]);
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

// Native Q6_K SOA LM-Head + Argmax Stage 1 (general batch T=1..64 / ragged!)
static __global__ void k_lmhead_q6_k_batch_argmax(
    MatQ6_K_SOA W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float*   __restrict__ logits,
    float*   __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    int N_local,
    int row_offset,
    int T
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    const int t0   = blockIdx.y * 8;
    const int nt   = min(8, T - t0);
    if (nt <= 0) return;

    float acc[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    if (row < N_local) {
        for (int ti = 0; ti < nt; ++ti) acc[ti] = 0.0f;
        const uint4* w4  = reinterpret_cast<const uint4*>(W.qs + size_t(row) * 1024);
        const uint2* wh  = W.qh + size_t(row) * 64;
        const half2* wd2 = W.d2 + size_t(row) * 64;
        #pragma unroll
        for (int b = lane; b < 64; b += 32) {
            const uint4 qv  = __ldcs(w4 + b);
            const uint2 qh  = __ldcs(wh + b);
            const float2 d2 = __half22float2(__ldg(wd2 + b));
            const int wa0 = q6_sext4((qv.x & 0x0F0F0F0Fu) | (qh.x & 0x30303030u));
            const int wa1 = q6_sext4((qv.y & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u));
            const int wa2 = q6_sext4((qv.z & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u));
            const int wa3 = q6_sext4((qv.w & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u));
            const int wb0 = q6_sext4(((qv.x >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u));
            const int wb1 = q6_sext4(((qv.y >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u));
            const int wb2 = q6_sext4(((qv.z >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u));
            const int wb3 = q6_sext4(((qv.w >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u));
            for (int ti = 0; ti < nt; ++ti) {
                const int t = t0 + ti;
                const int4 xa = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048 + b * 32) + 0);
                const int4 xb = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * 2048 + b * 32) + 1);
                int ida = 0, idb = 0;
                ida = __dp4a(wa0, xa.x, ida); ida = __dp4a(wa1, xa.y, ida);
                ida = __dp4a(wa2, xa.z, ida); ida = __dp4a(wa3, xa.w, ida);
                idb = __dp4a(wb0, xb.x, idb); idb = __dp4a(wb1, xb.y, idb);
                idb = __dp4a(wb2, xb.z, idb); idb = __dp4a(wb3, xb.w, idb);
                float xd = __ldg(x_d + size_t(t) * 64 + b);
                acc[ti] = fmaf(xd, fmaf(d2.x, static_cast<float>(ida), d2.y * static_cast<float>(idb)), acc[ti]);
            }
        }
        for (int ti = 0; ti < nt; ++ti) {
            acc[ti] = warp_sum(acc[ti]);
            if (logits != nullptr && lane == 0) logits[size_t(t0 + ti) * N_local + row] = acc[ti];
        }
    }

    __shared__ float sv[8][8];
    if (lane == 0) {
        for (int ti = 0; ti < nt; ++ti) sv[ti][wid] = acc[ti];
    }
    __syncthreads();
    if (threadIdx.x < nt) {
        int ti = threadIdx.x;
        float best = sv[ti][0]; int bi = 0;
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            if (sv[ti][r] > best) { best = sv[ti][r]; bi = r; }
        }
        const int n_blk = (N_local + 7) >> 3;
        blk_val[size_t(t0 + ti) * n_blk + blockIdx.x] = best;
        blk_idx[size_t(t0 + ti) * n_blk + blockIdx.x] = row_offset + blockIdx.x * 8 + bi;
    }
}

} // namespace q4
