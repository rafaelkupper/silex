#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4 {

#ifdef __CUDACC__
#define Q4_HOST_DEVICE __host__ __device__
#else
#define Q4_HOST_DEVICE
#endif

// =============================================================================
// Pure-Host GGML Block Definitions & Dequantizers (zero CUDA dependencies!)
// =============================================================================

// Exact GGML Q8_0 block (disk/GGUF format): 2-byte FP16 scale + 32 int8 weights = 34 bytes / 32 elems
struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d_bits; // IEEE-754 half
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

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

Q4_HOST_DEVICE inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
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
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Pure IEEE-754 float32 -> float16 (round-to-nearest-even, no CUDA dependency)
inline uint16_t f32_to_fp16_bits_host(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;

    if (exp == 255) {
        // Inf or NaN
        uint16_t h_mant = (mant != 0) ? uint16_t(0x0200u | (mant >> 13)) : 0;
        return uint16_t(sign | 0x7C00u | h_mant);
    }
    int32_t new_exp = int32_t(exp) - 127 + 15;
    if (new_exp >= 31) {
        return uint16_t(sign | 0x7C00u); // overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return uint16_t(sign); // underflow -> signed zero
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - new_exp);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t rounded = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (rounded & 1u))) {
            rounded += 1u;
        }
        return uint16_t(sign | rounded);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x400u) {
            half_mant = 0;
            new_exp += 1;
            if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(new_exp) << 10) | half_mant);
}

inline void dequant_q8_0_row(const BlockQ8_0* row, int n_blocks, float* dst) {
    for (int b = 0; b < n_blocks; ++b) {
        float d = fp16_bits_to_f32(row[b].d_bits);
        const int8_t* qs = row[b].qs;
        float* o = dst + b * 32;
        for (int i = 0; i < 32; ++i) o[i] = d * float(qs[i]);
    }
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

inline void unpack_q8_0_blocks_to_soa(
    const BlockQ8_0* src,
    size_t n_blocks,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    for (size_t b = 0; b < n_blocks; ++b) {
        dst_d[b] = src[b].d_bits;
        std::memcpy(dst_qs + b * 32, src[b].qs, 32);
    }
}

inline void quantize_f32_row_to_q8_soa(
    const float* src,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
        }
        float scale = amax * (1.0f / 127.0f);
        float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_d[b] = f32_to_fp16_bits_host(scale);
        int8_t* q = dst_qs + b * 32;
        for (int i = 0; i < 32; ++i) {
            int v = int(std::lrintf(x[i] * inv));
            q[i] = int8_t(std::clamp(v, -127, 127));
        }
    }
}

// Pure-host Q6_K -> SM86 SOA packer (identical layout to MatQ6_K_SOA):
//   dst_qs:      [K / 2] bytes (nibble-interleaved low 4 bits per 32-element sub-block)
//   dst_qh_pair: [K / 32 * 2] uint32_t (packed uint2 {qhx, qhy} high 2 bits per sub-block)
//   dst_d2:      [K / 32] uint32_t (packed half2 {d*sc0, d*sc1} per 32-element sub-block)
inline void pack_q6_k_row_soa_host(
    const BlockQ6_K* src,
    int K,
    uint8_t* dst_qs,
    uint32_t* dst_qh_pair,
    uint32_t* dst_d2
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
            const uint16_t u0 = f32_to_fp16_bits_host(s_all[ib * 2 + 0]);
            const uint16_t u1 = f32_to_fp16_bits_host(s_all[ib * 2 + 1]);
            dst_d2[b * 8 + ib] = uint32_t(u0) | (uint32_t(u1) << 16);

            const int8_t* q = q_all + ib * 32;
            uint8_t* dq = dst_qs + (b * 8 + ib) * 16;
            for (int j = 0; j < 16; ++j) {
                dq[j] = uint8_t((uint8_t(q[j]) & 0xF) | ((uint8_t(q[j + 16]) & 0xF) << 4));
            }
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
            dst_qh_pair[(b * 8 + ib) * 2 + 0] = qhx;
            dst_qh_pair[(b * 8 + ib) * 2 + 1] = qhy;
        }
    }
}

// Pure-host FP32 -> SM86 MatQ6_K_SOA quantizer (per-16 independent FP16 scale, signed 6-bit [-31, 31]).
// Matches dequant_q6_k_soa_row_host & GPU k_gemm_q6_k_soa_exact bit layout identically (28 B / 32 weights).
inline void quantize_f32_row_to_q6_k_soa_host(
    const float* src,
    int K,
    uint8_t* dst_qs,
    uint32_t* dst_qh_pair,
    uint32_t* dst_d2
) {
    const int nb32 = K / 32;
    for (int ib = 0; ib < nb32; ++ib) {
        const float* x = src + ib * 32;
        int8_t q[32];
        float scales[2];
        for (int h = 0; h < 2; ++h) {
            const float* xh = x + h * 16;
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(xh[j]));
            scales[h] = amax * (1.0f / 31.0f);
            const float inv = (amax > 0.0f) ? (31.0f / amax) : 0.0f;
            for (int j = 0; j < 16; ++j) {
                int v = int(std::lrintf(xh[j] * inv));
                q[h * 16 + j] = int8_t(std::clamp(v, -31, 31));
            }
        }
        const uint16_t u0 = f32_to_fp16_bits_host(scales[0]);
        const uint16_t u1 = f32_to_fp16_bits_host(scales[1]);
        dst_d2[ib] = uint32_t(u0) | (uint32_t(u1) << 16);

        uint8_t* dq = dst_qs + ib * 16;
        for (int j = 0; j < 16; ++j) {
            dq[j] = uint8_t((uint8_t(q[j]) & 0xF) | ((uint8_t(q[j + 16]) & 0xF) << 4));
        }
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
        dst_qh_pair[ib * 2 + 0] = qhx;
        dst_qh_pair[ib * 2 + 1] = qhy;
    }
}

// Host reference unpacker mirroring the GPU k_gemm_q6_k_soa_exact bit unpack + q6_sext4.
inline void dequant_q6_k_soa_row_host(
    const uint8_t* src_qs,
    const uint32_t* src_qh_pair,
    const uint32_t* src_d2,
    int K,
    float* dst
) {
    auto sext4 = [](uint32_t w) -> uint32_t {
        return w | ((w & 0x20202020u) * 6u);
    };
    const int nb32 = K / 32;
    for (int ib = 0; ib < nb32; ++ib) {
        const float s0 = fp16_bits_to_f32(uint16_t(src_d2[ib] & 0xFFFFu));
        const float s1 = fp16_bits_to_f32(uint16_t(src_d2[ib] >> 16));
        const uint32_t qhx = src_qh_pair[ib * 2 + 0];
        const uint32_t qhy = src_qh_pair[ib * 2 + 1];
        uint32_t w[4];
        std::memcpy(w, src_qs + ib * 16, 16);

        uint32_t lo_words[4] = {
            sext4((w[0] & 0x0F0F0F0Fu) | (qhx & 0x30303030u)),
            sext4((w[1] & 0x0F0F0F0Fu) | ((qhx >> 2) & 0x30303030u)),
            sext4((w[2] & 0x0F0F0F0Fu) | ((qhx << 4) & 0x30303030u)),
            sext4((w[3] & 0x0F0F0F0Fu) | ((qhx << 2) & 0x30303030u)),
        };
        uint32_t hi_words[4] = {
            sext4(((w[0] >> 4) & 0x0F0F0F0Fu) | (qhy & 0x30303030u)),
            sext4(((w[1] >> 4) & 0x0F0F0F0Fu) | ((qhy >> 2) & 0x30303030u)),
            sext4(((w[2] >> 4) & 0x0F0F0F0Fu) | ((qhy << 4) & 0x30303030u)),
            sext4(((w[3] >> 4) & 0x0F0F0F0Fu) | ((qhy << 2) & 0x30303030u)),
        };
        int8_t qlo[16], qhi[16];
        std::memcpy(qlo, lo_words, 16);
        std::memcpy(qhi, hi_words, 16);
        for (int j = 0; j < 16; ++j) {
            dst[ib * 32 + j]      = float(qlo[j]) * s0;
            dst[ib * 32 + 16 + j] = float(qhi[j]) * s1;
        }
    }
}

} // namespace q4
