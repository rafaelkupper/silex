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

} // namespace q4
