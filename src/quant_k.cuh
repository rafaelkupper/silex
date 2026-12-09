#pragma once

#include "kernels_q8.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4 {

// =============================================================================
// Exact GGML K-Quant / IQ4_XS Block Definitions & Host Dequantizers
// =============================================================================

#pragma pack(push, 1)
struct BlockIQ4_XS {
    uint16_t d;           // fp16 superblock scale
    uint16_t scales_h;    // 2 high bits per sub-block (8 sub-blocks of 32 elems)
    uint8_t  scales_l[4]; // 4 low bits per sub-block
    uint8_t  qs[128];     // 8 x 16 bytes -> 256 4-bit indices into kvalues_iq4nl
};

struct BlockQ4_K {
    uint16_t d;           // fp16 superblock scale
    uint16_t dmin;        // fp16 superblock min scale
    uint8_t  scales[12];  // packed 6-bit scales & mins for 8 sub-blocks of 32
    uint8_t  qs[128];     // 4 x 32 bytes -> 256 4-bit unsigned quants
};

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};

struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");
static_assert(sizeof(BlockQ4_K)   == 144, "BlockQ4_K must be 144 bytes");
static_assert(sizeof(BlockQ5_K)   == 176, "BlockQ5_K must be 176 bytes");
static_assert(sizeof(BlockQ6_K)   == 210, "BlockQ6_K must be 210 bytes");

static constexpr int8_t kHostIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __constant__ int8_t kDevIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__host__ __device__ inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline void dequant_iq4_xs_row(const BlockIQ4_XS* blocks, float* dst, int K) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        const float d = fp16_bits_to_f32(blk.d);
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((blk.scales_l[ib / 2] >> (4 * (ib & 1))) & 0xF)
                   | (((blk.scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * float(ls - 32);
            const uint8_t* q = blk.qs + 16 * ib;
            float* out = dst + b * 256 + ib * 32;
            for (int j = 0; j < 16; ++j) {
                out[j]      = dl * float(kHostIQ4NL[q[j] & 0xF]);
                out[j + 16] = dl * float(kHostIQ4NL[q[j] >> 4]);
            }
        }
    }
}

inline void dequant_q4_k_row(const BlockQ4_K* blocks, float* dst, int K) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        const float d    = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);
        const uint8_t* q = blk.qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk.scales, sc1, m1);
            get_scale_min_k4(is + 1, blk.scales, sc2, m2);
            const float d1 = d * sc1, min1 = dmin * m1;
            const float d2 = d * sc2, min2 = dmin * m2;
            float* out = dst + b * 256 + j;
            for (int l = 0; l < 32; ++l) out[l]      = d1 * float(q[l] & 0xF) - min1;
            for (int l = 0; l < 32; ++l) out[l + 32] = d2 * float(q[l] >> 4)  - min2;
            q += 32;
            is += 2;
        }
    }
}

inline void dequant_q5_k_row(const BlockQ5_K* blocks, float* dst, int K) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        const float d    = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);
        const uint8_t* q = blk.qs;
        const uint8_t* qh = blk.qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk.scales, sc1, m1);
            get_scale_min_k4(is + 1, blk.scales, sc2, m2);
            const float d1 = d * sc1, min1 = dmin * m1;
            const float d2 = d * sc2, min2 = dmin * m2;
            float* out = dst + b * 256 + j;
            for (int l = 0; l < 32; ++l) {
                int v1 = (q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                int v2 = (q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
                out[l]      = d1 * float(v1) - min1;
                out[l + 32] = d2 * float(v2) - min2;
            }
            q += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

inline void dequant_q6_k_row(const BlockQ6_K* blocks, float* dst, int K) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        const float d = fp16_bits_to_f32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t*  sc = blk.scales;
        for (int n = 0; n < 256; n += 128) {
            float* out = dst + b * 256 + n;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = int8_t((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = int8_t((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = int8_t((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l +  0] = d * float(sc[is + 0]) * float(q1);
                out[l + 32] = d * float(sc[is + 2]) * float(q2);
                out[l + 64] = d * float(sc[is + 4]) * float(q3);
                out[l + 96] = d * float(sc[is + 6]) * float(q4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// =============================================================================
// SM86 Device Helpers: Exact __dp4a Dot Products for IQ4_XS and Q4_K vs Q8_1!
// =============================================================================

// Pack 4 int8 bytes into int32 for __dp4a
__device__ __forceinline__ int pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int(uint8_t(a)))
         | (int(uint8_t(b)) << 8)
         | (int(uint8_t(c)) << 16)
         | (int(uint8_t(d)) << 24);
}

// Zero-serialization 16-entry IQ4_NL LUT in registers via 1-cycle __shfl_sync!
// Eliminates 16-way __constant__ cache replay when 32 lanes look up distinct random nibbles!
__device__ __forceinline__ int init_iq4nl_reg(int lane) {
    // 4 packed 32-bit words covering indices 0..15
    const int idx = lane & 15;
    int v;
    if (idx < 8) {
        const uint32_t w0 = 0xBFAD9881u; // -127, -104, -83, -65
        const uint32_t w1 = 0xF6EADDCFu; // -49, -35, -22, -10
        v = (idx < 4) ? int(int8_t(w0 >> (idx * 8))) : int(int8_t(w1 >> ((idx - 4) * 8)));
    } else {
        const uint32_t w2 = 0x26190D01u; // 1, 13, 25, 38
        const uint32_t w3 = 0x71594535u; // 53, 69, 89, 113
        v = (idx < 12) ? int(int8_t(w2 >> ((idx - 8) * 8))) : int(int8_t(w3 >> ((idx - 12) * 8)));
    }
    return v;
}

__device__ __forceinline__ int iq4nl_pack4_shfl(int my_lut, uint32_t qv, int shift_base) {
    int a = __shfl_sync(0xFFFFFFFFu, my_lut, (qv >> (shift_base +  0)) & 0xF) & 0xFF;
    int b = __shfl_sync(0xFFFFFFFFu, my_lut, (qv >> (shift_base +  8)) & 0xF) & 0xFF;
    int c = __shfl_sync(0xFFFFFFFFu, my_lut, (qv >> (shift_base + 16)) & 0xF) & 0xFF;
    int d = __shfl_sync(0xFFFFFFFFu, my_lut, (qv >> (shift_base + 24)) & 0xF) & 0xFF;
    return a | (b << 8) | (c << 16) | (d << 24);
}

// Compute dot product of ONE IQ4_XS row (K=2048 -> 8 superblocks -> 64 sub-blocks of 32)
// against Q8_1 activation xqs[2048], xd[64] using a full 32-thread warp!
__device__ __forceinline__ float warp_dot_iq4_xs_k2048(
    const BlockIQ4_XS* __restrict__ w_row, // 8 superblocks
    const int8_t*      __restrict__ xqs,   // 2048 int8
    const float*       __restrict__ xd,    // 64 scales
    int lane
) {
    const int my_lut = init_iq4nl_reg(lane);
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int sub = lane + pass * 32; // 0..63
        const int sb  = sub >> 3;         // superblock 0..7
        const int ib  = sub & 7;          // sub-block 0..7

        const BlockIQ4_XS* blk = w_row + sb;
        const float d = __half2float(__ldg(reinterpret_cast<const half*>(&blk->d)));
        const int ls = ((__ldg(&blk->scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF)
                     | (((__ldg(&blk->scales_h) >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32) * __ldg(xd + sub);

        // BlockIQ4_XS is 136 bytes (8-byte aligned), qs is at offset 8 -> use 8B uint2 loads!
        const uint2 qa = __ldcs(reinterpret_cast<const uint2*>(blk->qs + ib * 16) + 0);
        const uint2 qb = __ldcs(reinterpret_cast<const uint2*>(blk->qs + ib * 16) + 1);
        const uint32_t qw[4] = {qa.x, qa.y, qb.x, qb.y};
        const int4 xa = __ldg(reinterpret_cast<const int4*>(xqs + sub * 32) + 0);
        const int4 xb = __ldg(reinterpret_cast<const int4*>(xqs + sub * 32) + 1);
        const int xlo[4] = {xa.x, xa.y, xa.z, xa.w};
        const int xhi[4] = {xb.x, xb.y, xb.z, xb.w};

        int idot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int lo_w = iq4nl_pack4_shfl(my_lut, qw[w], 0);
            int hi_w = iq4nl_pack4_shfl(my_lut, qw[w], 4);
            idot = __dp4a(lo_w, xlo[w], idot);
            idot = __dp4a(hi_w, xhi[w], idot);
        }
        acc = fmaf(dl, float(idot), acc);
    }
    return warp_sum(acc);
}

// Compute dot product of ONE Q4_K row (K=512 -> 2 superblocks -> 16 sub-blocks of 32)
// against Q8_1 activation xqs[512], xd[16] using a 16-thread half-warp (or 32-thread warp)!
// Each lane in 0..31 handles HALF of one sub-block (16 elems = 4 int32s):
//   sub = lane >> 1 (0..15), half = lane & 1 (0 -> first 16 elems, 1 -> last 16 elems)
__device__ __forceinline__ float warp_dot_q4_k_k512(
    const BlockQ4_K* __restrict__ w_row, // 2 superblocks
    const int8_t*    __restrict__ xqs,   // 512 int8
    const float*     __restrict__ xd,    // 16 scales
    int lane
) {
    const int sub  = lane >> 1;      // 0..15
    const int half_i = lane & 1;     // 0 or 1 (16 elems)
    const int sb   = sub >> 3;       // superblock 0 or 1
    const int ib   = sub & 7;        // sub-block 0..7
    const int chunk = ib >> 1;       // 64-elem chunk 0..3
    const int is_hi = ib & 1;        // 0 = low nibbles, 1 = high nibbles

    const BlockQ4_K* blk = w_row + sb;
    const float d    = __half2float(*reinterpret_cast<const half*>(&blk->d));
    const float dmin = __half2float(*reinterpret_cast<const half*>(&blk->dmin));
    uint8_t sc, mn;
    get_scale_min_k4(ib, blk->scales, sc, mn);

    const float dl = d * float(sc);
    const float ml = dmin * float(mn);
    const float xs = xd[sub];

    const uint32_t* q4 = reinterpret_cast<const uint32_t*>(blk->qs + chunk * 32 + half_i * 16);
    const int* x4 = reinterpret_cast<const int*>(xqs + sub * 32 + half_i * 16);

    int idot = 0;
    int xsum = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t qv = q4[w];
        int qw = is_hi ? int((qv >> 4) & 0x0F0F0F0Fu) : int(qv & 0x0F0F0F0Fu);
        int xv = x4[w];
        idot = __dp4a(qw, xv, idot);
        xsum = __dp4a(0x01010101, xv, xsum);
    }
    float val = xs * (dl * float(idot) - ml * float(xsum));
    return warp_sum(val);
}

// =============================================================================
// SM86 Native 4-Bit MoE Kernels (EP=1, ALL 256 Experts on 1x RTX 3090!)
// =============================================================================

// T=1 Fused MoE Gate+Up SiLU*Mul for IQ4_XS ([256, 1024, 2048] -> 8 superblocks/row)
// Layout: each expert e has gate[512, 8 sb] followed by up[512, 8 sb] -> 1024 rows/expert!
// Launch: grid = dim3(512 / 4, 8), block = 128 (4 warps = 4 gate+up row pairs)
static __global__ void k_moe_gate_up_silu_iq4_xs_t1(
    const BlockIQ4_XS* __restrict__ exps_gu, // [256, 1024, 8]
    const int8_t*      __restrict__ xqs,     // [2048]
    const float*       __restrict__ xd,      // [64]
    const int32_t*     __restrict__ top_e,   // [8]
    float*             __restrict__ hid_out  // [8, 512]
) {
    const int slot = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 512) return;

    const int e = top_e[slot];
    const BlockIQ4_XS* w_gate = exps_gu + (size_t(e) * 1024 + row) * 8;
    const BlockIQ4_XS* w_up   = w_gate + 512ULL * 8;

    float g = warp_dot_iq4_xs_k2048(w_gate, xqs, xd, lane);
    float u = warp_dot_iq4_xs_k2048(w_up,   xqs, xd, lane);
    if (lane == 0) {
        float silu_g = g / (1.0f + expf(-g));
        hid_out[slot * 512 + row] = silu_g * u;
    }
}

// T=1 MoE Down + Weighted Sum across ALL 8 experts for Q4_K ([256, 2048, 512] -> 2 superblocks/row)
// Launch: grid = 2048 / 4 = 512, block = 128 (4 warps = 4 output rows)
static __global__ void k_moe_down_reduce_q4_k_t1(
    const BlockQ4_K* __restrict__ exps_down, // [256, 2048, 2]
    const int8_t*    __restrict__ hid_qs,    // [8, 512]
    const float*     __restrict__ hid_d,     // [8, 16]
    const int32_t*   __restrict__ top_e,     // [8]
    const float*     __restrict__ top_w,     // [8]
    float*           __restrict__ out_f32    // [2048]
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 2048) return;

    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int e = top_e[s];
        float w = top_w[s];
        const BlockQ4_K* wr = exps_down + (size_t(e) * 2048 + row) * 2;
        float v = warp_dot_q4_k_k512(wr, hid_qs + s * 512, hid_d + s * 16, lane);
        sum = fmaf(w, v, sum);
    }
    if (lane == 0) out_f32[row] = sum;
}

// Batched Grouped MoE Gate+Up SiLU*Mul for IQ4_XS (weight-reuse across tokens sharing expert u!)
// Launch: grid = dim3(512 / 4, max_u), block = 128
static __global__ void k_moe_batch_gate_up_iq4_xs(
    const BlockIQ4_XS* __restrict__ exps_gu,   // [256, 1024, 8]
    const int8_t*      __restrict__ xqs_all,   // [T, 2048]
    const float*       __restrict__ xd_all,    // [T, 64]
    const int32_t*     __restrict__ uniq_e,    // [max_u]
    const int32_t*     __restrict__ uniq_off,  // [max_u + 1]
    const int32_t*     __restrict__ n_uniq_p,  // [1]
    const int32_t*     __restrict__ pair_tok,  // [T * 8]
    float*             __restrict__ pair_hid   // [T * 8, 512]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq_p) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 512) return;

    const int e  = uniq_e[u];
    const int p0 = uniq_off[u];
    const int p1 = uniq_off[u + 1];
    const int cnt = p1 - p0;
    if (cnt <= 0) return;

    const BlockIQ4_XS* w_gate = exps_gu + (size_t(e) * 1024 + row) * 8;
    const BlockIQ4_XS* w_up   = w_gate + 512ULL * 8;
    const int my_lut = init_iq4nl_reg(lane);

    // Process up to 4 tokens per weight load (amortizes IQ4_XS LUT decode & DRAM bandwidth 4x!)
    for (int base = p0; base < p1; base += 4) {
        const int nb = min(4, p1 - base);
        int toks[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) toks[k] = (k < nb) ? pair_tok[base + k] : pair_tok[base];

        float acc_g[4] = {0, 0, 0, 0};
        float acc_u[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sub = lane + pass * 32;
            const int sb  = sub >> 3;
            const int ib  = sub & 7;

            // Load gate sub-block ONCE for all nb tokens
            const BlockIQ4_XS* bg = w_gate + sb;
            const float dg = __half2float(__ldg(reinterpret_cast<const half*>(&bg->d)));
            const int lsg = ((__ldg(&bg->scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF)
                          | (((__ldg(&bg->scales_h) >> (2 * ib)) & 3) << 4);
            const float dlg = dg * float(lsg - 32);
            const uint32_t* qg4 = reinterpret_cast<const uint32_t*>(bg->qs + ib * 16);

            // Load up sub-block ONCE for all nb tokens
            const BlockIQ4_XS* bu = w_up + sb;
            const float du = __half2float(__ldg(reinterpret_cast<const half*>(&bu->d)));
            const int lsu = ((__ldg(&bu->scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF)
                          | (((__ldg(&bu->scales_h) >> (2 * ib)) & 3) << 4);
            const float dlu = du * float(lsu - 32);
            const uint32_t* qu4 = reinterpret_cast<const uint32_t*>(bu->qs + ib * 16);

            int g_lo[4], g_hi[4], u_lo[4], u_hi[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t qv = qg4[w];
                g_lo[w] = iq4nl_pack4_shfl(my_lut, qv, 0);
                g_hi[w] = iq4nl_pack4_shfl(my_lut, qv, 4);
                uint32_t uv = qu4[w];
                u_lo[w] = iq4nl_pack4_shfl(my_lut, uv, 0);
                u_hi[w] = iq4nl_pack4_shfl(my_lut, uv, 4);
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nb) break;
                const int* x4 = reinterpret_cast<const int*>(xqs_all + size_t(toks[k]) * 2048 + sub * 32);
                const float xs = xd_all[size_t(toks[k]) * 64 + sub];
                int ig = 0, iu = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    int xa = x4[w], xb = x4[w + 4];
                    ig = __dp4a(g_lo[w], xa, ig);
                    ig = __dp4a(g_hi[w], xb, ig);
                    iu = __dp4a(u_lo[w], xa, iu);
                    iu = __dp4a(u_hi[w], xb, iu);
                }
                acc_g[k] = fmaf(dlg * xs, float(ig), acc_g[k]);
                acc_u[k] = fmaf(dlu * xs, float(iu), acc_u[k]);
            }
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= nb) break;
            float g = warp_sum(acc_g[k]);
            float u = warp_sum(acc_u[k]);
            if (lane == 0) {
                float sg = g / (1.0f + expf(-g));
                pair_hid[size_t(base + k) * 512 + row] = sg * u;
            }
        }
    }
}

// Batched Grouped MoE Down for Q4_K (weight-reuse across up to 4 tokens per load!)
// Launch: grid = dim3(2048 / 4, max_u), block = 128
static __global__ void k_moe_batch_down_q4_k(
    const BlockQ4_K* __restrict__ exps_down, // [256, 2048, 2]
    const int8_t*    __restrict__ pair_qs,   // [T * 8, 512]
    const float*     __restrict__ pair_d,    // [T * 8, 16]
    const int32_t*   __restrict__ uniq_e,
    const int32_t*   __restrict__ uniq_off,
    const int32_t*   __restrict__ n_uniq_p,
    float*           __restrict__ pair_out   // [T * 8, 2048]
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq_p) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 2048) return;

    const int e  = uniq_e[u];
    const int p0 = uniq_off[u];
    const int p1 = uniq_off[u + 1];
    if (p0 >= p1) return;

    const int sub    = lane >> 1;
    const int half_i = lane & 1;
    const int sb     = sub >> 3;
    const int ib     = sub & 7;
    const int chunk  = ib >> 1;
    const int is_hi  = ib & 1;

    const BlockQ4_K* blk = exps_down + (size_t(e) * 2048 + row) * 2 + sb;
    const float d    = __half2float(*reinterpret_cast<const half*>(&blk->d));
    const float dmin = __half2float(*reinterpret_cast<const half*>(&blk->dmin));
    uint8_t sc, mn;
    get_scale_min_k4(ib, blk->scales, sc, mn);
    const float dl = d * float(sc);
    const float ml = dmin * float(mn);

    const uint32_t* q4 = reinterpret_cast<const uint32_t*>(blk->qs + chunk * 32 + half_i * 16);
    int qw[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t qv = q4[w];
        qw[w] = is_hi ? int((qv >> 4) & 0x0F0F0F0Fu) : int(qv & 0x0F0F0F0Fu);
    }

    for (int p = p0; p < p1; ++p) {
        const int* x4 = reinterpret_cast<const int*>(pair_qs + size_t(p) * 512 + sub * 32 + half_i * 16);
        const float xs = pair_d[size_t(p) * 16 + sub];
        int idot = 0, xsum = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int xv = x4[w];
            idot = __dp4a(qw[w], xv, idot);
            xsum = __dp4a(0x01010101, xv, xsum);
        }
        float v = warp_sum(xs * (dl * float(idot) - ml * float(xsum)));
        if (lane == 0) pair_out[size_t(p) * 2048 + row] = v;
    }
}

} // namespace q4
