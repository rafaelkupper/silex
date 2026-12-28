#pragma once

#include "../comm_pcie.cuh"
#include "../kernels_q8.cuh"
#include "glimmer_config.hpp"
#include "glimmer_nvfp4.cuh"
#include "glimmer_u4s8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace glimmer {

// =============================================================================
// Muse-Glimmer-1.5-30B Core Layer, Attention, KV Cache & Epilogue Kernels
// =============================================================================
// Ring size for the 39 local SWA-2048 layers:
//   4096 (power-of-2 bitmask `pos & 4095`) gives 2048 live window + 2048 cushion
//   so neither T<=64 speculative verify rollbacks nor T<=2048 prefill chunks can
//   ever overwrite a live token in [q_pos - 2047 .. q_pos].
static constexpr int kLocalRing     = 4096;
static constexpr int kLocalRingMask = kLocalRing - 1;

// CUDA-Graph-safe step / verify / prefill input packets
struct GlimmerStepPacket {
    int32_t pos;       // Token sequence position
    int32_t seq_len;   // Total attended length (= pos + 1)
    int32_t slot_id;   // Active slot index (selects local SWA ring slice)
    int32_t pad;
};

static constexpr int kMaxTreeT = 32;

struct GlimmerBatchPacket {
    int32_t  pos_base;      // First token position
    int32_t  T;             // Number of tokens in this batch (1..2048)
    int32_t  slot_id;       // Active slot index
    int32_t  is_tree;       // 0 = linear causal [pos_base+t], 1 = speculative tree (T <= 32)
    float    inv_t;         // 1.0f / max(temperature, 1e-5f) for graph-captured vocab stats
    int32_t  has_draft_ids; // 1 iff d_vs_draft_id is populated for linear stochastic verify
    int32_t  tree_depth[kMaxTreeT]; // RoPE position offset: rope_pos = pos_base + tree_depth[t]
    uint32_t tree_mask[kMaxTreeT];  // bit j (0..T-1) is 1 iff tree node j is an ancestor of t (incl. t)
};

static constexpr int kMaxRaggedB = 16;

struct GlimmerRaggedPacket {
    int32_t B;
    int32_t max_pages;
    int32_t slot_ids[kMaxRaggedB];
    int32_t pos[kMaxRaggedB];
};

// =============================================================================
// 0. GPU-Resident NVFP4 Embedding Lookup (Raw for DFlash-2, Normed for Target!)
// =============================================================================
__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t man  = b & 7u;
    float v = 0.0f;
    if (exp == 0u) v = ldexpf(float(man), -9);
    else if (exp < 15u || man < 7u) v = ldexpf(float(8u + man), int(exp) - 10);
    return sign ? -v : v;
}

__device__ __forceinline__ float e2m1_nib_to_f32_dev(uint32_t nib) {
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Launch: grid = T, block = 256 (H = 6656 = 416 groups of 16 -> max 2 groups/thread!)
static __global__ void k_glimmer_emb_lookup_raw(
    const int32_t* __restrict__ tok_ids, // [T]
    const uint8_t* __restrict__ emb_u8,  // [202048, 3328]
    const uint8_t* __restrict__ emb_sc,  // [202048, 416]
    float emb_s2,
    float* __restrict__ out_f32          // [T, 6656]
) {
    constexpr int H  = GlimmerConfig::kEmbd; // 6656
    constexpr int NG = H / 16;               // 416
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tok = tok_ids[t];
    float* ot = out_f32 + size_t(t) * H;
    const bool valid = (tok >= 0 && tok < GlimmerConfig::kVocab);
    const uint8_t* rp = valid ? (emb_u8 + size_t(tok) * size_t(H / 2)) : nullptr;
    const uint8_t* sp = valid ? (emb_sc + size_t(tok) * size_t(NG))    : nullptr;

    for (int g = tid; g < NG; g += 256) {
        if (valid) {
            const float sc = fp8_e4m3_to_f32_dev(__ldg(sp + g)) * emb_s2;
            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(rp + g * 8));
            const uint32_t w[2] = {pk.x, pk.y};
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                uint32_t word = w[wi];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    uint32_t byte = (word >> (bi * 8)) & 0xFFu;
                    ot[g * 16 + wi * 8 + bi * 2 + 0] = e2m1_nib_to_f32_dev(byte & 0xFu) * sc;
                    ot[g * 16 + wi * 8 + bi * 2 + 1] = e2m1_nib_to_f32_dev(byte >> 4)   * sc;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) ot[g * 16 + i] = 0.0f;
        }
    }
}

// Launch: grid = T, block = 256 (dequant NVFP4 + weightless RMSNorm eps=1e-5 -> d_residual[T, 6656]!)
static __global__ void k_glimmer_emb_lookup_normed(
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ emb_u8,
    const uint8_t* __restrict__ emb_sc,
    float emb_s2,
    float* __restrict__ out_f32
) {
    constexpr int H  = GlimmerConfig::kEmbd; // 6656
    constexpr int NG = H / 16;               // 416
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int32_t tok = tok_ids[t];
    float* ot = out_f32 + size_t(t) * H;
    const bool valid = (tok >= 0 && tok < GlimmerConfig::kVocab);
    const uint8_t* rp = valid ? (emb_u8 + size_t(tok) * size_t(H / 2)) : nullptr;
    const uint8_t* sp = valid ? (emb_sc + size_t(tok) * size_t(NG))    : nullptr;

    float vbuf[2][16];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = tid + it * 256;
        if (g < NG) {
            if (valid) {
                const float sc = fp8_e4m3_to_f32_dev(__ldg(sp + g)) * emb_s2;
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(rp + g * 8));
                const uint32_t w[2] = {pk.x, pk.y};
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t word = w[wi];
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        uint32_t byte = (word >> (bi * 8)) & 0xFFu;
                        float a = e2m1_nib_to_f32_dev(byte & 0xFu) * sc;
                        float b = e2m1_nib_to_f32_dev(byte >> 4)   * sc;
                        vbuf[it][wi * 8 + bi * 2 + 0] = a;
                        vbuf[it][wi * 8 + bi * 2 + 1] = b;
                        ss = fmaf(a, a, fmaf(b, b, ss));
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) vbuf[it][i] = 0.0f;
            }
        }
    }
    ss = q4::warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float s = inv_rms;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = tid + it * 256;
        if (g < NG) {
            #pragma unroll
            for (int i = 0; i < 16; i += 4) {
                *reinterpret_cast<float4*>(ot + g * 16 + i) = make_float4(
                    vbuf[it][i + 0] * s, vbuf[it][i + 1] * s, vbuf[it][i + 2] * s, vbuf[it][i + 3] * s);
            }
        }
    }
}

// =============================================================================
// 1. Norms & Fused Post-Norm + Residual + Next Pre-Norm (H = 6656)
// =============================================================================
// Note: For all 4 decoder layer CenteredRMSNorms, `(1.0f + w)` is pre-folded at
// model load time; for final `model.language_model.norm`, raw `w` is loaded.
// Therefore EVERY norm kernel computes `x * rsqrt(mean(x^2) + eps) * w`.

// Standalone RMSNorm [T, 6656] FP32 -> FP16 (used for layer 0 input_layernorm & final norm)
// Launch: grid = T, block = 256 (6656 / 256 = 26 elements/thread exact!)
static __global__ void k_glimmer_rmsnorm_f32_to_f16(
    const float* __restrict__ x,      // [T, 6656]
    const float* __restrict__ w,      // [6656]
    half*        __restrict__ out,    // [T, 6656]
    float eps
) {
    constexpr int H = GlimmerConfig::kEmbd; // 6656
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xt = x + size_t(t) * H;
    half*        ot = out + size_t(t) * H;

    float reg[26];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        float v = xt[k * 256 + tid];
        reg[k] = v;
        ss = fmaf(v, v, ss);
    }
    ss = q4::warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / float(H)) + eps);
    }
    __syncthreads();
    const float s = inv_rms;
    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        const int i = k * 256 + tid;
        ot[i] = __float2half(reg[k] * s * w[i]);
    }
}

// MEGA-FUSION: Post-Norm(delta, eps=1e-8) -> Residual Add -> Optional DFlash-2 Tap -> Next Pre-Norm(eps=1e-5) -> FP16!
// Launch: grid = T, block = 256
static __global__ void k_glimmer_post_res_prenorm(
    float*       __restrict__ residual,   // [T, 6656] updated in-place
    const float* __restrict__ delta,      // [T, 6656] o_proj or mlp_down output
    const float* __restrict__ post_w,     // [6656] pre-folded (1 + w)
    const float* __restrict__ next_pre_w, // [6656] pre-folded (1 + w) or final norm w
    half*        __restrict__ next_h_f16, // [T, 6656] FP16 input for next projection
    float*       __restrict__ tap_out,    // [T, 6656] or nullptr (DFlash-2 hidden tap!)
    int tap_stride,                       // stride between tokens in tap_out (e.g. 5*6656)
    int tap_offset                        // offset within token (e.g. tap_idx * 6656)
) {
    constexpr int H = GlimmerConfig::kEmbd; // 6656
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float*       rt = residual + size_t(t) * H;
    const float* dt = delta    + size_t(t) * H;
    half*        ot = next_h_f16 + size_t(t) * H;

    float d_reg[26];
    float ss_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        float v = dt[k * 256 + tid];
        d_reg[k] = v;
        ss_d = fmaf(v, v, ss_d);
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float r_reg[26];
    float ss_r = 0.0f;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + size_t(tap_offset)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        const int i = k * 256 + tid;
        float r = rt[i] + d_reg[k] * sd * post_w[i];
        r_reg[k] = r;
        rt[i] = r;
        if (tp) tp[i] = r;
        ss_r = fmaf(r, r, ss_r);
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;

    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        const int i = k * 256 + tid;
        ot[i] = __float2half(r_reg[k] * sr * next_pre_w[i]);
    }
}

// MEGA-FUSION -> DIRECT K-tile-packed NVFP4 X (eliminates d_h_f16 write + 104 k_pack_x launches for T=8,16,24,32!)
// Launch: grid = T, block = 256 (8 warps x 13 pairs of 2 = 26 elements/thread)
template <int NTILES>
static __global__ void k_glimmer_post_res_prenorm_xpk(
    float*       __restrict__ residual,   // [T, 6656] updated in-place
    const float* __restrict__ delta,      // [T, 6656]
    const float* __restrict__ post_w,     // [6656]
    const float* __restrict__ next_pre_w, // [6656]
    uint2*       __restrict__ next_xpk,   // K-tile-packed FP16 X for next NVFP4 projection
    float*       __restrict__ tap_out,    // [T, 6656] or nullptr
    int tap_stride,
    int tap_offset
) {
    constexpr int H = GlimmerConfig::kEmbd; // 6656 = 104 * 64
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float*       rt = residual + size_t(t) * H;
    const float* dt = delta    + size_t(t) * H;

    float d0[13], d1[13];
    float ss_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int i = (wid + k * 8) * 64 + lane * 2;
        const float2 dv = *reinterpret_cast<const float2*>(dt + i);
        d0[k] = dv.x; d1[k] = dv.y;
        ss_d = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, ss_d));
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float r0[13], r1[13];
    float ss_r = 0.0f;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + size_t(tap_offset)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int i = (wid + k * 8) * 64 + lane * 2;
        const float2 rv = *reinterpret_cast<const float2*>(rt + i);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + i);
        const float nr0 = rv.x + d0[k] * sd * pw.x;
        const float nr1 = rv.y + d1[k] * sd * pw.y;
        r0[k] = nr0; r1[k] = nr1;
        *reinterpret_cast<float2*>(rt + i) = make_float2(nr0, nr1);
        if (tp) *reinterpret_cast<float2*>(tp + i) = make_float2(nr0, nr1);
        ss_r = fmaf(nr0, nr0, fmaf(nr1, nr1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;

    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int i = (wid + k * 8) * 64 + lane * 2;
        const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + i);
        const half2 h2 = __floats2half2_rn(r0[k] * sr * nw.x, r1[k] * sr * nw.y);
        store_x_pk_h2<NTILES>(next_xpk, t, i, *reinterpret_cast<const uint32_t*>(&h2));
    }
}

// Warp-level quantize 64 floats (2 per lane) -> K-tile-packed uint4 qpk[K/64, NTILES, 32] + ActI8_G64 meta!
template <int NTILES>
__device__ __forceinline__ void warp_quant64_store_i8_kpk(
    float v0, float v1, uint4* __restrict__ qpk, float2* __restrict__ meta, int kg, int t, int lane
) {
    v0 = __half2float(__float2half(v0));
    v1 = __half2float(__float2half(v1));
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc  = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const uint32_t p2 = uint32_t(q0 & 0xFF) | (uint32_t(q1 & 0xFF) << 8);
    const uint32_t p2_hi = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
    if ((lane & 1) == 0) {
        const uint32_t p4 = p2 | (p2_hi << 16);
        const int ni       = t >> 3;
        const int gid      = t & 7;
        const int out_lane = (gid << 2) | ((lane >> 1) & 3);
        const int word     = lane >> 3; // 0..3 -> x, y, z, w
        reinterpret_cast<uint32_t*>(
            qpk + (size_t(kg) * size_t(NTILES) + size_t(ni)) * 32ULL + out_lane)[word] = p4;
    }
    int sum = q0 + q1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0 && t < ActI8_G64::kMetaMaxT) {
        const half sc_h = __float2half(sc);
        meta[size_t(kg) * ActI8_G64::kMetaMaxT + size_t(t)] = make_float2(__half2float(sc_h), float(sum * 8));
    }
}

// MEGA-FUSION -> DIRECT K-tile-packed ActI8_G64 (zero scatter in U4xS8 MLP Gate+Up for T=8,16,24!)
template <int NTILES>
static __global__ void k_glimmer_post_res_prenorm_i8_kpk(
    float*       __restrict__ residual,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    uint4*       __restrict__ next_qpk,
    float2*      __restrict__ next_meta,
    float*       __restrict__ tap_out,
    int tap_stride,
    int tap_offset
) {
    constexpr int H  = GlimmerConfig::kEmbd; // 6656 = 104 * 64
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float*       rt = residual + size_t(t) * H;
    const float* dt = delta    + size_t(t) * H;

    float d0[13], d1[13];
    float ss_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 dv = *reinterpret_cast<const float2*>(dt + d);
        d0[k] = dv.x; d1[k] = dv.y;
        ss_d = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, ss_d));
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float r0[13], r1[13];
    float ss_r = 0.0f;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + size_t(tap_offset)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 rv = *reinterpret_cast<const float2*>(rt + d);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + d);
        const float nr0 = rv.x + d0[k] * sd * pw.x;
        const float nr1 = rv.y + d1[k] * sd * pw.y;
        r0[k] = nr0; r1[k] = nr1;
        *reinterpret_cast<float2*>(rt + d) = make_float2(nr0, nr1);
        if (tp) *reinterpret_cast<float2*>(tp + d) = make_float2(nr0, nr1);
        ss_r = fmaf(nr0, nr0, fmaf(nr1, nr1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;

    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
        warp_quant64_store_i8_kpk<NTILES>(r0[k] * sr * nw.x, r1[k] * sr * nw.y, next_qpk, next_meta, kg, t, lane);
    }
}

// Warp-level quantize 64 floats (2 per lane) -> ActI8_G64 (coalesced 2-byte int8 store + half sc + bias8 + meta)
__device__ __forceinline__ void warp_quant64_store_i8(
    float v0, float v1, ActI8_G64 dst, size_t tok_elem_base, size_t tok_grp_base, int kg, int t, int lane
) {
    // Snap via FP16 so 1e-6 FP32 reduction order diffs never flip an int8 boundary between T=1 and T=16!
    v0 = __half2float(__float2half(v0));
    v1 = __half2float(__float2half(v1));
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc  = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    reinterpret_cast<uint16_t*>(dst.q + tok_elem_base + size_t(kg) * 64ULL)[lane] =
        uint16_t(q0 & 0xFF) | (uint16_t(q1 & 0xFF) << 8);
    int sum = q0 + q1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) {
        const size_t gidx = tok_grp_base + size_t(kg);
        const half sc_h   = __float2half(sc);
        dst.sc[gidx]      = sc_h;
        dst.bias8[gidx]   = sum * 8;
        if (dst.meta && t < ActI8_G64::kMetaMaxT) {
            dst.meta[size_t(kg) * ActI8_G64::kMetaMaxT + size_t(t)] = make_float2(__half2float(sc_h), float(sum * 8));
        }
    }
}

// Fused RMSNorm [T, 6656] FP32 -> DIRECT ActI8_G64 (eliminates d_h_f16 write + k_quant launch!)
// Launch: grid = T, block = 256 (8 warps x 13 groups of 64 = 104 groups = 6656!)
static __global__ void k_glimmer_rmsnorm_f32_to_i8_g64(
    const float* __restrict__ x,
    const float* __restrict__ w,
    ActI8_G64                 dst,
    float eps
) {
    constexpr int H  = GlimmerConfig::kEmbd; // 6656 = 104 * 64
    constexpr int NG = H / 64;               // 104 = 13 * 8
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xt = x + size_t(t) * H;
    float r0[13], r1[13];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 fv = *reinterpret_cast<const float2*>(xt + d);
        r0[k] = fv.x; r1[k] = fv.y;
        ss = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, ss));
    }
    ss = q4::warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / float(H)) + eps);
    }
    __syncthreads();
    const float s = inv_rms;
    const size_t ebase = size_t(t) * H;
    const size_t gbase = size_t(t) * NG;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 wv = *reinterpret_cast<const float2*>(w + d);
        warp_quant64_store_i8(r0[k] * s * wv.x, r1[k] * s * wv.y, dst, ebase, gbase, kg, t, lane);
    }
}

// Fused RMSNorm [T, 6656] FP32 -> DIRECT K-tile-packed ActI8_G64 (T = NTILES * 8!)
template <int NTILES>
static __global__ void k_glimmer_rmsnorm_f32_to_i8_kpk(
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint4*       __restrict__ next_qpk,
    float2*      __restrict__ next_meta,
    float eps
) {
    constexpr int H = GlimmerConfig::kEmbd; // 6656 = 104 * 64
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xt = x + size_t(t) * H;
    float r0[13], r1[13];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 fv = *reinterpret_cast<const float2*>(xt + d);
        r0[k] = fv.x; r1[k] = fv.y;
        ss = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, ss));
    }
    ss = q4::warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / float(H)) + eps);
    }
    __syncthreads();
    const float s = inv_rms;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 wv = *reinterpret_cast<const float2*>(w + d);
        warp_quant64_store_i8_kpk<NTILES>(r0[k] * s * wv.x, r1[k] * s * wv.y, next_qpk, next_meta, kg, t, lane);
    }
}

// MEGA-FUSION: Post-Norm(1e-8) + Residual + Optional Tap + Next Pre-Norm(1e-5) -> DIRECT ActI8_G64!
// Launch: grid = T, block = 256 (eliminates 104 d_h_f16 round-trips + 104 k_quant launches!)
static __global__ void k_glimmer_post_res_prenorm_i8_g64(
    float*       __restrict__ residual,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    ActI8_G64                 dst,
    float*       __restrict__ tap_out,
    int tap_stride,
    int tap_offset
) {
    constexpr int H  = GlimmerConfig::kEmbd;
    constexpr int NG = H / 64; // 104 = 13 * 8
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float*       rt = residual + size_t(t) * H;
    const float* dt = delta    + size_t(t) * H;

    float d0[13], d1[13];
    float ss_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 dv = *reinterpret_cast<const float2*>(dt + d);
        d0[k] = dv.x; d1[k] = dv.y;
        ss_d = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, ss_d));
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float r0[13], r1[13];
    float ss_r = 0.0f;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + size_t(tap_offset)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 rv = *reinterpret_cast<const float2*>(rt + d);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + d);
        const float nv0 = rv.x + d0[k] * sd * pw.x;
        const float nv1 = rv.y + d1[k] * sd * pw.y;
        r0[k] = nv0; r1[k] = nv1;
        *reinterpret_cast<float2*>(rt + d) = make_float2(nv0, nv1);
        if (tp) *reinterpret_cast<float2*>(tp + d) = make_float2(nv0, nv1);
        ss_r = fmaf(nv0, nv0, fmaf(nv1, nv1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;

    const size_t ebase = size_t(t) * H;
    const size_t gbase = size_t(t) * NG;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
        warp_quant64_store_i8(r0[k] * sr * nw.x, r1[k] * sr * nw.y, dst, ebase, gbase, kg, t, lane);
    }
}

// =============================================================================
// 2. QK Prep: Weightless QK-RMSNorm + qk_scale_factor + Local NeoX RoPE + KV Store
// =============================================================================
// Symmetric int8 quantize 32 floats across a warp -> int8[32] + half scale
__device__ __forceinline__ void warp_quant_kv_int8(
    float val, int8_t* __restrict__ dst_qs, half* __restrict__ dst_d, int lane
) {
    float amax = q4::warp_max_broadcast(fabsf(val));
    float d    = amax * (1.0f / 127.0f);
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    q = max(-127, min(127, q));
    dst_qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) *dst_d = __float2half(d);
}

// Unified QK Prep + KV Store for both Local (FP16 ring + RoPE) and Global (Paged int8 + NoPE)
// qkv_gate layout per token: [Q (H_q*128) | K (H_kv*128) | V (H_kv*128) | Gate (H_q*128)]
// Launch: grid = dim3(H_q + H_kv, T), block = 128
template <int TP, bool IS_LOCAL, typename PktT>
static __global__ void k_glimmer_qk_prep_store(
    const float* __restrict__ qkv_gate,    // [T, (2*H_q + 2*H_kv)*128]
    float*       __restrict__ q_out,       // [T, H_q, 128]
    // Local FP16 ring buffers (used when IS_LOCAL == true):
    //   [max_slots, kLocalRing, H_kv, 128]
    half*        __restrict__ local_k_ring,
    half*        __restrict__ local_v_ring,
    // Global paged int8 KV pools (used when IS_LOCAL == false):
    //   qs: [max_pages * 128, H_kv, 128], d: [max_pages * 128, H_kv, 4]
    int8_t*      __restrict__ glob_k_qs,
    half*        __restrict__ glob_k_d,
    int8_t*      __restrict__ glob_v_qs,
    half*        __restrict__ glob_v_d,
    const int32_t* __restrict__ page_tbl,
    const PktT*    __restrict__ pkt
) {
    constexpr int H_q    = GlimmerConfig::kNHead / TP;    // 32 (TP=1) or 16 (TP=2)
    constexpr int H_kv   = GlimmerConfig::kNKVHead / TP;  // 2  (TP=1) or 1  (TP=2)
    constexpr int Q_dim  = H_q * 128;
    constexpr int KV_dim = H_kv * 128;
    constexpr int Stride = 2 * Q_dim + 2 * KV_dim;

    const int blk  = blockIdx.x; // 0 .. H_q + H_kv - 1
    const int t    = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int wid  = d >> 5;      // 0..3
    const int lane = d & 31;

    int rope_pos = 0;
    int kv_pos   = 0;
    int slot_id  = 0;
    const int32_t* slot_ptbl = page_tbl;
    if constexpr (std::is_same_v<PktT, GlimmerStepPacket>) {
        rope_pos = kv_pos = pkt->pos;
        slot_id  = pkt->slot_id;
    } else if constexpr (std::is_same_v<PktT, GlimmerRaggedPacket>) {
        if (t >= pkt->B) return;
        rope_pos  = kv_pos = pkt->pos[t];
        slot_id   = pkt->slot_ids[t];
        slot_ptbl = page_tbl ? (page_tbl + size_t(slot_id) * size_t(pkt->max_pages)) : nullptr;
    } else {
        if (t >= pkt->T) return;
        kv_pos   = pkt->pos_base + t;
        rope_pos = (pkt->is_tree && t < kMaxTreeT) ? (pkt->pos_base + pkt->tree_depth[t]) : kv_pos;
        slot_id  = pkt->slot_id;
    }

    const bool is_q = (blk < H_q);
    const float* tok_src = qkv_gate + size_t(t) * Stride;
    const float* src = is_q ? (tok_src + blk * 128) : (tok_src + Q_dim + (blk - H_q) * 128);

    // Weightless per-head RMSNorm (eps = 1e-5)
    float x = src[d];
    float ss = q4::warp_sum(x * x);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_vec[128];
    __shared__ float inv_rms;
    if (d == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        inv_rms = rsqrtf(tot * (1.0f / 128.0f) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();

    float val = x * inv_rms;
    if (is_q) val *= GlimmerConfig::kQkScaleFactor;
    s_vec[d] = val;
    __syncthreads();

    float out_v = val;
    if constexpr (IS_LOCAL) {
        // NeoX rotate_half RoPE across all 128 head dims, theta = 500000.0
        const int j = (d < 64) ? d : (d - 64);
        const float inv_freq = exp2f(log2f(GlimmerConfig::kRopeTheta) * (-float(2 * j) / 128.0f));
        const float angle = float(rope_pos) * inv_freq;
        float s_a, c_a;
        sincosf(angle, &s_a, &c_a);
        const float x0 = s_vec[j];
        const float x1 = s_vec[j + 64];
        out_v = (d < 64) ? (x0 * c_a - x1 * s_a) : (x1 * c_a + x0 * s_a);
    }

    if (is_q) {
        q_out[(size_t(t) * H_q + blk) * 128 + d] = out_v;
    } else {
        const int kh = blk - H_q;
        const float v_val = tok_src[Q_dim + KV_dim + kh * 128 + d];
        if constexpr (IS_LOCAL) {
            const size_t ring_idx = ((size_t(slot_id) * kLocalRing + size_t(kv_pos & kLocalRingMask)) * H_kv + kh) * 128 + d;
            local_k_ring[ring_idx] = __float2half(out_v);
            local_v_ring[ring_idx] = __float2half(v_val);
        } else {
            const size_t phys_tok = size_t(slot_ptbl[kv_pos >> 7]) * GlimmerConfig::kKvPageSize + size_t(kv_pos & 127);
            const size_t head_base = phys_tok * H_kv + kh;
            warp_quant_kv_int8(out_v, glob_k_qs + head_base * 128 + wid * 32, glob_k_d + head_base * 4 + wid, lane);
            warp_quant_kv_int8(v_val, glob_v_qs + head_base * 128 + wid * 32, glob_v_d + head_base * 4 + wid, lane);
        }
    }
}

// =============================================================================
// 3. GQA 16:1 Split-K FlashDecoding + Fused Attention Output Gate -> FP16
// =============================================================================
// For Muse Glimmer 1.5, every KV head serves 16 Q heads!
// Each CTA handles 1 KV head x 8 Q heads (half of the 16 Q heads = 8 warps = 256 threads)
// for a single split-K chunk, reading K & V from global memory ONCE into shared memory
// and broadcasting across all 8 Q heads!
//   - 2 CTAs per KV head cover all 16 Q heads.
//   - Split-K = 8 (or 16 for long global context) gives high SM occupancy even at T=1!

static constexpr int kAttnMaxSplitK = 16;

// Stage 1: Split-K Online Softmax over Local FP16 Ring (IS_LOCAL=true) or Global Paged int8 (IS_LOCAL=false)
// Launch: grid = dim3(2 * H_kv, split_k, T), block = 256 (8 warps = 8 Q heads, 32 lanes = 4 dims/lane)
template <int TP, bool IS_LOCAL, typename PktT>
static __global__ void k_glimmer_attn_splitk(
    const float*   __restrict__ q_buf,       // [T, H_q, 128]
    // Local ring (IS_LOCAL=true):
    const half*    __restrict__ local_k_ring,
    const half*    __restrict__ local_v_ring,
    // Global paged int8 (IS_LOCAL=false):
    const int8_t*  __restrict__ glob_k_qs,
    const half*    __restrict__ glob_k_d,
    const int8_t*  __restrict__ glob_v_qs,
    const half*    __restrict__ glob_v_d,
    const int32_t* __restrict__ page_tbl,
    const PktT*    __restrict__ pkt,
    // Split outputs:
    float* __restrict__ split_o, // [T, H_q, split_k, 128]
    float* __restrict__ split_m, // [T, H_q, split_k]
    float* __restrict__ split_l, // [T, H_q, split_k]
    int split_k
) {
    constexpr int H_q  = GlimmerConfig::kNHead / TP;
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP;

    const int q_grp = blockIdx.x; // 0 .. 2*H_kv - 1 (each group = 8 Q heads sharing 1 KV head)
    const int sk    = blockIdx.y; // 0 .. split_k - 1
    const int t     = blockIdx.z; // 0 .. T - 1
    const int wid   = threadIdx.x >> 5; // 0..7 (Q head within group)
    const int lane  = threadIdx.x & 31; // 0..31 (holds 4 dims: d = lane*4 .. lane*4+3)

    const int kh = q_grp >> 1;
    const int qh = q_grp * 8 + wid;

    int q_pos = 0;
    int slot_id = 0;
    const int32_t* slot_ptbl = page_tbl;
    if constexpr (std::is_same_v<PktT, GlimmerStepPacket>) {
        q_pos   = pkt->pos;
        slot_id = pkt->slot_id;
    } else if constexpr (std::is_same_v<PktT, GlimmerRaggedPacket>) {
        if (t >= pkt->B) return;
        q_pos     = pkt->pos[t];
        slot_id   = pkt->slot_ids[t];
        slot_ptbl = page_tbl ? (page_tbl + size_t(slot_id) * size_t(pkt->max_pages)) : nullptr;
    } else {
        if (t >= pkt->T) return;
        q_pos   = pkt->pos_base + t;
        slot_id = pkt->slot_id;
    }

    const int kv_start = IS_LOCAL ? max(0, q_pos - (GlimmerConfig::kSlidingWindow - 1)) : 0;
    const int kv_end   = q_pos + 1; // inclusive of q_pos
    const int kv_len   = kv_end - kv_start;

    const int chunk = (kv_len + split_k - 1) / split_k;
    const int p0    = kv_start + sk * chunk;
    const int p1    = min(kv_end, p0 + chunk);

    const size_t ml_idx = (size_t(t) * H_q + qh) * split_k + sk;
    float* o_dst = split_o + ml_idx * 128ULL;

    if (p0 >= p1) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) o_dst[lane * 4 + e] = 0.0f;
        return;
    }

    // Load Q[t, qh, 0..127] (4 floats/lane) and pre-multiply by 1/sqrt(128)!
    const float* qp = q_buf + (size_t(t) * H_q + qh) * 128ULL + lane * 4;
    const float q0 = qp[0] * GlimmerConfig::kInvSqrtHead;
    const float q1 = qp[1] * GlimmerConfig::kInvSqrtHead;
    const float q2 = qp[2] * GlimmerConfig::kInvSqrtHead;
    const float q3 = qp[3] * GlimmerConfig::kInvSqrtHead;

    // Shared memory staging for 4 KV tokens at a time (4 * 128 * 2 * 4B = 4 KB)
    // All 256 threads cooperatively load 4 K + 4 V tokens once -> shared by all 8 Q heads!
    __shared__ float s_K[4][128];
    __shared__ float s_V[4][128];

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int tid = threadIdx.x; // 0..255
    const int ld_tok = tid >> 6; // 0..3 (which of the 4 tokens)
    const int ld_d   = (tid & 63) * 2; // 0, 2, ..., 126 (2 elements per thread)

    for (int base = p0; base < p1; base += 4) {
        const int nb = min(4, p1 - base);
        if (ld_tok < nb) {
            const int kv_p = base + ld_tok;
            if constexpr (IS_LOCAL) {
                const size_t ridx = ((size_t(slot_id) * kLocalRing + size_t(kv_p & kLocalRingMask)) * H_kv + kh) * 128ULL + ld_d;
                half2 kh2 = *reinterpret_cast<const half2*>(local_k_ring + ridx);
                half2 vh2 = *reinterpret_cast<const half2*>(local_v_ring + ridx);
                float2 kf = __half22float2(kh2);
                float2 vf = __half22float2(vh2);
                s_K[ld_tok][ld_d + 0] = kf.x; s_K[ld_tok][ld_d + 1] = kf.y;
                s_V[ld_tok][ld_d + 0] = vf.x; s_V[ld_tok][ld_d + 1] = vf.y;
            } else {
                const size_t phys_tok = size_t(slot_ptbl[kv_p >> 7]) * GlimmerConfig::kKvPageSize + size_t(kv_p & 127);
                const size_t hbase = phys_tok * H_kv + kh;
                const int blk32 = ld_d >> 5;
                const float kd = __half2float(glob_k_d[hbase * 4 + blk32]);
                const float vd = __half2float(glob_v_d[hbase * 4 + blk32]);
                s_K[ld_tok][ld_d + 0] = float(glob_k_qs[hbase * 128 + ld_d + 0]) * kd;
                s_K[ld_tok][ld_d + 1] = float(glob_k_qs[hbase * 128 + ld_d + 1]) * kd;
                s_V[ld_tok][ld_d + 0] = float(glob_v_qs[hbase * 128 + ld_d + 0]) * vd;
                s_V[ld_tok][ld_d + 1] = float(glob_v_qs[hbase * 128 + ld_d + 1]) * vd;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= nb) break;
            float dot = q0 * s_K[j][lane * 4 + 0]
                      + q1 * s_K[j][lane * 4 + 1]
                      + q2 * s_K[j][lane * 4 + 2]
                      + q3 * s_K[j][lane * 4 + 3];
            dot = __shfl_sync(0xFFFFFFFFu, q4::warp_sum(dot), 0);

            float m_new = fmaxf(m_run, dot);
            float alpha = expf(m_run - m_new);
            float p_val = expf(dot - m_new);
            l_run = l_run * alpha + p_val;
            o0 = o0 * alpha + p_val * s_V[j][lane * 4 + 0];
            o1 = o1 * alpha + p_val * s_V[j][lane * 4 + 1];
            o2 = o2 * alpha + p_val * s_V[j][lane * 4 + 2];
            o3 = o3 * alpha + p_val * s_V[j][lane * 4 + 3];
            m_run = m_new;
        }
        __syncthreads();
    }

    if (lane == 0) {
        split_m[ml_idx] = m_run;
        split_l[ml_idx] = l_run;
    }
    o_dst[lane * 4 + 0] = o0;
    o_dst[lane * 4 + 1] = o1;
    o_dst[lane * 4 + 2] = o2;
    o_dst[lane * 4 + 3] = o3;
}

// Stage 1b: 4-Token Q-Tiled Shared-KV Split-K FlashDecoding for Verify (T = 2..16)!
// Each CTA handles 8 Q heads x 4 consecutive verify tokens = 32 (qh, t) pairs sharing
// EVERY 8-token KV tile loaded into shared memory (4x less KV BW & 8x fewer __syncthreads()!).
// Launch: grid = dim3(2 * H_kv, split_k, (T + 3) / 4), block = 256
template <int TP, bool IS_LOCAL>
static __global__ __launch_bounds__(256, 2) void k_glimmer_attn_splitk_t4(
    const float*   __restrict__ q_buf,       // [T, H_q, 128]
    const half*    __restrict__ local_k_ring,
    const half*    __restrict__ local_v_ring,
    const int8_t*  __restrict__ glob_k_qs,
    const half*    __restrict__ glob_k_d,
    const int8_t*  __restrict__ glob_v_qs,
    const half*    __restrict__ glob_v_d,
    const int32_t* __restrict__ page_tbl,
    const GlimmerBatchPacket* __restrict__ pkt,
    float* __restrict__ split_o, // [T, H_q, split_k, 128]
    float* __restrict__ split_m, // [T, H_q, split_k]
    float* __restrict__ split_l, // [T, H_q, split_k]
    int split_k
) {
    constexpr int H_q  = GlimmerConfig::kNHead / TP;
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP;

    const int q_grp  = blockIdx.x;
    const int sk     = blockIdx.y;
    const int t_base = blockIdx.z * 4;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    const int T  = pkt->T;
    const int nt = min(4, T - t_base);
    if (nt <= 0) return;

    const int kh      = q_grp >> 1;
    const int qh      = q_grp * 8 + wid;
    const int q_pos0  = pkt->pos_base + t_base;
    const int slot_id = pkt->slot_id;

    const int kv_start = IS_LOCAL ? max(0, q_pos0 - (GlimmerConfig::kSlidingWindow - 1)) : 0;
    const int kv_end   = q_pos0 + nt; // inclusive of last token q_pos0 + nt - 1
    const int kv_len   = kv_end - kv_start;

    const int chunk = (kv_len + split_k - 1) / split_k;
    const int p0    = kv_start + sk * chunk;
    const int p1    = min(kv_end, p0 + chunk);

    if (p0 >= p1) {
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti < nt) {
                const size_t ml_idx = (size_t(t_base + ti) * H_q + qh) * split_k + sk;
                if (lane == 0) { split_m[ml_idx] = -1e30f; split_l[ml_idx] = 0.0f; }
                float* o_dst = split_o + ml_idx * 128ULL;
                o_dst[lane * 4 + 0] = 0.0f; o_dst[lane * 4 + 1] = 0.0f;
                o_dst[lane * 4 + 2] = 0.0f; o_dst[lane * 4 + 3] = 0.0f;
            }
        }
        return;
    }

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4], o1[4], o2[4], o3[4];
    float m_run[4], l_run[4];
    #pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        if (ti < nt) {
            const float* qp = q_buf + (size_t(t_base + ti) * H_q + qh) * 128ULL + lane * 4;
            q0[ti] = qp[0] * GlimmerConfig::kInvSqrtHead;
            q1[ti] = qp[1] * GlimmerConfig::kInvSqrtHead;
            q2[ti] = qp[2] * GlimmerConfig::kInvSqrtHead;
            q3[ti] = qp[3] * GlimmerConfig::kInvSqrtHead;
        } else {
            q0[ti] = q1[ti] = q2[ti] = q3[ti] = 0.0f;
        }
        o0[ti] = o1[ti] = o2[ti] = o3[ti] = 0.0f;
        m_run[ti] = -1e30f;
        l_run[ti] = 0.0f;
    }

    // Load 8 KV tokens per iteration (8 KB shared memory -> half as many __syncthreads()!)
    __shared__ float s_K[8][128];
    __shared__ float s_V[8][128];
    const int ld_tok = tid >> 5;       // 0..7
    const int ld_d   = (tid & 31) * 4; // 0, 4, ..., 124

    for (int base = p0; base < p1; base += 8) {
        const int nb = min(8, p1 - base);
        if (ld_tok < nb) {
            const int kv_p = base + ld_tok;
            if constexpr (IS_LOCAL) {
                const size_t ridx = ((size_t(slot_id) * kLocalRing + size_t(kv_p & kLocalRingMask)) * H_kv + kh) * 128ULL + ld_d;
                half2 ka = *reinterpret_cast<const half2*>(local_k_ring + ridx);
                half2 kb = *reinterpret_cast<const half2*>(local_k_ring + ridx + 2);
                half2 va = *reinterpret_cast<const half2*>(local_v_ring + ridx);
                half2 vb = *reinterpret_cast<const half2*>(local_v_ring + ridx + 2);
                float2 kfa = __half22float2(ka), kfb = __half22float2(kb);
                float2 vfa = __half22float2(va), vfb = __half22float2(vb);
                s_K[ld_tok][ld_d + 0] = kfa.x; s_K[ld_tok][ld_d + 1] = kfa.y;
                s_K[ld_tok][ld_d + 2] = kfb.x; s_K[ld_tok][ld_d + 3] = kfb.y;
                s_V[ld_tok][ld_d + 0] = vfa.x; s_V[ld_tok][ld_d + 1] = vfa.y;
                s_V[ld_tok][ld_d + 2] = vfb.x; s_V[ld_tok][ld_d + 3] = vfb.y;
            } else {
                const size_t phys_tok = size_t(page_tbl[kv_p >> 7]) * GlimmerConfig::kKvPageSize + size_t(kv_p & 127);
                const size_t hbase = phys_tok * H_kv + kh;
                const int blk32 = ld_d >> 5;
                const float kd = __half2float(glob_k_d[hbase * 4 + blk32]);
                const float vd = __half2float(glob_v_d[hbase * 4 + blk32]);
                const char4 kq = *reinterpret_cast<const char4*>(glob_k_qs + hbase * 128 + ld_d);
                const char4 vq = *reinterpret_cast<const char4*>(glob_v_qs + hbase * 128 + ld_d);
                s_K[ld_tok][ld_d + 0] = float(kq.x) * kd; s_K[ld_tok][ld_d + 1] = float(kq.y) * kd;
                s_K[ld_tok][ld_d + 2] = float(kq.z) * kd; s_K[ld_tok][ld_d + 3] = float(kq.w) * kd;
                s_V[ld_tok][ld_d + 0] = float(vq.x) * vd; s_V[ld_tok][ld_d + 1] = float(vq.y) * vd;
                s_V[ld_tok][ld_d + 2] = float(vq.z) * vd; s_V[ld_tok][ld_d + 3] = float(vq.w) * vd;
            }
        }
        __syncthreads();

        // Fast interior check: if entire 8-token tile is strictly inside every token's window
        const bool all_in = (base + nb - 1 <= q_pos0) &&
                            (!IS_LOCAL || base >= (q_pos0 + nt - 1) - (GlimmerConfig::kSlidingWindow - 1));

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= nb) break;
            const int kv_p = base + j;
            const float k0 = s_K[j][lane * 4 + 0], k1 = s_K[j][lane * 4 + 1];
            const float k2 = s_K[j][lane * 4 + 2], k3 = s_K[j][lane * 4 + 3];
            const float v0 = s_V[j][lane * 4 + 0], v1 = s_V[j][lane * 4 + 1];
            const float v2 = s_V[j][lane * 4 + 2], v3 = s_V[j][lane * 4 + 3];

            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                if (ti >= nt) break;
                if (all_in || (kv_p <= q_pos0 + ti && (!IS_LOCAL || kv_p >= q_pos0 + ti - (GlimmerConfig::kSlidingWindow - 1)))) {
                    float dot = q0[ti] * k0 + q1[ti] * k1 + q2[ti] * k2 + q3[ti] * k3;
                    dot = __shfl_sync(0xFFFFFFFFu, q4::warp_sum(dot), 0);
                    float m_new = fmaxf(m_run[ti], dot);
                    float alpha = expf(m_run[ti] - m_new);
                    float p_val = expf(dot - m_new);
                    l_run[ti] = l_run[ti] * alpha + p_val;
                    o0[ti] = o0[ti] * alpha + p_val * v0;
                    o1[ti] = o1[ti] * alpha + p_val * v1;
                    o2[ti] = o2[ti] * alpha + p_val * v2;
                    o3[ti] = o3[ti] * alpha + p_val * v3;
                    m_run[ti] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        if (ti < nt) {
            const size_t ml_idx = (size_t(t_base + ti) * H_q + qh) * split_k + sk;
            if (lane == 0) { split_m[ml_idx] = m_run[ti]; split_l[ml_idx] = l_run[ti]; }
            float* o_dst = split_o + ml_idx * 128ULL;
            o_dst[lane * 4 + 0] = o0[ti];
            o_dst[lane * 4 + 1] = o1[ti];
            o_dst[lane * 4 + 2] = o2[ti];
            o_dst[lane * 4 + 3] = o3[ti];
        }
    }
}

// Exploits Muse Glimmer's exact 16:1 GQA ratio (16 Q heads per 1 KV head = one M=16 MMA tile!):
//   - Each warp computes ALL 16 Q heads for 1 Q token against 16 KV tokens per tile using
//     mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (71 TFLOPS!).
//   - Q[16, 128] is loaded into registers ONCE before the KV loop.
//   - Output fragment of Q@K^T is ALREADY in the exact A-fragment layout of P@V (zero smem!).
// Launch: grid = dim3(H_kv, split_k, (T + WT - 1) / WT), block = WT * 32
template <int TP, bool IS_LOCAL, int WT, typename PktT>
static __global__ __launch_bounds__(WT * 32, WT == 8 ? 2 : (WT == 4 ? 3 : 4)) void k_glimmer_attn_tc_splitk(
    const float*   __restrict__ q_buf,        // [T, H_q, 128]
    const half*    __restrict__ local_k_ring,
    const half*    __restrict__ local_v_ring,
    const int8_t*  __restrict__ glob_k_qs,
    const half*    __restrict__ glob_k_d,
    const int8_t*  __restrict__ glob_v_qs,
    const half*    __restrict__ glob_v_d,
    const int32_t* __restrict__ page_tbl,
    const PktT*    __restrict__ pkt,
    float*         __restrict__ split_o,      // [T, H_q, split_k, 128]
    float*         __restrict__ split_m,      // [T, H_q, split_k]
    float*         __restrict__ split_l,      // [T, H_q, split_k]
    int split_k
) {
    constexpr int H_q  = GlimmerConfig::kNHead / TP;   // 32 (TP=1) or 16 (TP=2)
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP; // 2  (TP=1) or 1  (TP=2)

    const int kh   = blockIdx.x; // 0 .. H_kv - 1
    const int sk   = blockIdx.y; // 0 .. split_k - 1
    const int t0   = blockIdx.z * WT;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0 .. WT - 1 (1 warp = 1 Q token x all 16 Q heads!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;  // 0..7  (row gid and row gid+8 within the 16 Q heads)
    const int tid4 = lane & 3;   // 0..3  (cols tid4*2, tid4*2+1)

    const int t = t0 + wid;
    int T_max = 1, pos_base = 0, slot_id = 0;
    const int32_t* slot_ptbl = page_tbl;
    if constexpr (std::is_same_v<PktT, GlimmerStepPacket>) {
        T_max = 1; pos_base = pkt->pos; slot_id = pkt->slot_id;
    } else if constexpr (std::is_same_v<PktT, GlimmerBatchPacket>) {
        T_max = pkt->T; pos_base = pkt->pos_base; slot_id = pkt->slot_id;
    } else {
        // Ragged batch: always launched with WT == 1 (1 CTA per slot -> independent slot_id & pos!)
        T_max = pkt->B;
        if (t0 >= T_max) return;
        pos_base  = pkt->pos[t0] - t0;
        slot_id   = pkt->slot_ids[t0];
        slot_ptbl = page_tbl ? (page_tbl + size_t(slot_id) * size_t(pkt->max_pages)) : nullptr;
    }

    const int nt_cta = min(WT, max(0, T_max - t0));
    if (nt_cta <= 0) return;

    bool is_tree = false;
    uint32_t tmask = 0u;
    int q_pos = pos_base + t;
    if constexpr (std::is_same_v<PktT, GlimmerBatchPacket>) {
        is_tree = (pkt->is_tree != 0);
        if (is_tree && t < T_max && t < kMaxTreeT) {
            q_pos = pos_base + pkt->tree_depth[t];
            tmask = pkt->tree_mask[t];
        }
    }

    const int q_pos_min = is_tree ? pos_base : (pos_base + t0);
    const int q_pos_max = pos_base + t0 + nt_cta - 1;
    const int first_live = IS_LOCAL ? max(0, q_pos_min - (GlimmerConfig::kSlidingWindow - 1)) : 0;
    const int kv_start_cta = first_live & ~15;
    const int kv_end_cta   = q_pos_max + 1;
    const int kv_len_cta   = kv_end_cta - kv_start_cta;

    const int chunk = max(16, (((kv_len_cta + split_k - 1) / split_k) + 15) & ~15);
    const int p0    = kv_start_cta + sk * chunk;
    const int p1    = min(kv_end_cta, p0 + chunk);

    const bool active = (t < T_max);
    const int kv_lo   = IS_LOCAL ? max(0, q_pos - (GlimmerConfig::kSlidingWindow - 1)) : 0;

    if (p0 >= p1) {
        if (active) {
            const int qh_lo = kh * 16 + gid;
            const int qh_hi = qh_lo + 8;
            const size_t ml_lo = (size_t(t) * H_q + qh_lo) * split_k + sk;
            const size_t ml_hi = (size_t(t) * H_q + qh_hi) * split_k + sk;
            if (tid4 == 0) {
                split_m[ml_lo] = -1e30f; split_l[ml_lo] = 0.0f;
                split_m[ml_hi] = -1e30f; split_l[ml_hi] = 0.0f;
            }
            float* o_lo = split_o + ml_lo * 128ULL;
            float* o_hi = split_o + ml_hi * 128ULL;
            #pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                o_lo[nd * 8 + tid4 * 2 + 0] = 0.0f;
                o_lo[nd * 8 + tid4 * 2 + 1] = 0.0f;
                o_hi[nd * 8 + tid4 * 2 + 0] = 0.0f;
                o_hi[nd * 8 + tid4 * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // 1. Preload Q[16, 128] (scaled by 1/sqrt(128)) as FP16 mma.m16n8k16 A-fragments into registers!
    uint32_t qa[8][4];
    if (active) {
        const float* q_lo = q_buf + (size_t(t) * H_q + kh * 16 + gid)     * 128ULL;
        const float* q_hi = q_buf + (size_t(t) * H_q + kh * 16 + gid + 8) * 128ULL;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int c0 = kt * 16 + tid4 * 2;
            const float2 f0 = *reinterpret_cast<const float2*>(q_lo + c0);
            const float2 f1 = *reinterpret_cast<const float2*>(q_hi + c0);
            const float2 f2 = *reinterpret_cast<const float2*>(q_lo + c0 + 8);
            const float2 f3 = *reinterpret_cast<const float2*>(q_hi + c0 + 8);
            half2 h0 = __floats2half2_rn(f0.x * GlimmerConfig::kInvSqrtHead, f0.y * GlimmerConfig::kInvSqrtHead);
            half2 h1 = __floats2half2_rn(f1.x * GlimmerConfig::kInvSqrtHead, f1.y * GlimmerConfig::kInvSqrtHead);
            half2 h2 = __floats2half2_rn(f2.x * GlimmerConfig::kInvSqrtHead, f2.y * GlimmerConfig::kInvSqrtHead);
            half2 h3 = __floats2half2_rn(f3.x * GlimmerConfig::kInvSqrtHead, f3.y * GlimmerConfig::kInvSqrtHead);
            qa[kt][0] = *reinterpret_cast<const uint32_t*>(&h0);
            qa[kt][1] = *reinterpret_cast<const uint32_t*>(&h1);
            qa[kt][2] = *reinterpret_cast<const uint32_t*>(&h2);
            qa[kt][3] = *reinterpret_cast<const uint32_t*>(&h3);
        }
    }

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd) o_acc[nd][0] = o_acc[nd][1] = o_acc[nd][2] = o_acc[nd][3] = 0.0f;

    // Shared memory: s_K[16][136] (row-major FP16) + s_Vt[128][20] (transposed FP16) = 9.4 KB!
    __shared__ __align__(16) half s_K[16][136];
    __shared__ __align__(16) half s_Vt[128][20];

    constexpr int NTHREADS = WT * 32;

    for (int base = p0; base < p1; base += 16) {
        const int nb = min(16, p1 - base);
        // Cooperative load of up to 16 KV tokens x 128 dims -> s_K & s_Vt
        // Each work item = 1 (kv_tok, 4-elem chunk): 16 * 32 = 512 items -> 512 / NTHREADS per thread
        #pragma unroll
        for (int item = tid; item < 512; item += NTHREADS) {
            const int kv_j = item >> 5;       // 0..15
            const int d4   = (item & 31) * 4; // 0, 4, ..., 124
            if (kv_j < nb && (!IS_LOCAL || base + kv_j >= first_live)) {
                const int kv_p = base + kv_j;
                half kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3;
                if constexpr (IS_LOCAL) {
                    const size_t ridx = ((size_t(slot_id) * kLocalRing + size_t(kv_p & kLocalRingMask)) * H_kv + kh) * 128ULL + d4;
                    const uint2 kv_u = *reinterpret_cast<const uint2*>(local_k_ring + ridx);
                    const uint2 vv_u = *reinterpret_cast<const uint2*>(local_v_ring + ridx);
                    *reinterpret_cast<uint2*>(&s_K[kv_j][d4]) = kv_u;
                    const half* vp = reinterpret_cast<const half*>(&vv_u);
                    vh0 = vp[0]; vh1 = vp[1]; vh2 = vp[2]; vh3 = vp[3];
                } else {
                    const size_t phys_tok = size_t(slot_ptbl[kv_p >> 7]) * GlimmerConfig::kKvPageSize + size_t(kv_p & 127);
                    const size_t hbase = phys_tok * H_kv + kh;
                    const int blk32 = d4 >> 5;
                    const float kd = __half2float(glob_k_d[hbase * 4 + blk32]);
                    const float vd = __half2float(glob_v_d[hbase * 4 + blk32]);
                    const char4 kq = *reinterpret_cast<const char4*>(glob_k_qs + hbase * 128 + d4);
                    const char4 vq = *reinterpret_cast<const char4*>(glob_v_qs + hbase * 128 + d4);
                    kh0 = __float2half(float(kq.x) * kd); kh1 = __float2half(float(kq.y) * kd);
                    kh2 = __float2half(float(kq.z) * kd); kh3 = __float2half(float(kq.w) * kd);
                    s_K[kv_j][d4 + 0] = kh0; s_K[kv_j][d4 + 1] = kh1;
                    s_K[kv_j][d4 + 2] = kh2; s_K[kv_j][d4 + 3] = kh3;
                    vh0 = __float2half(float(vq.x) * vd); vh1 = __float2half(float(vq.y) * vd);
                    vh2 = __float2half(float(vq.z) * vd); vh3 = __float2half(float(vq.w) * vd);
                }
                s_Vt[d4 + 0][kv_j] = vh0;
                s_Vt[d4 + 1][kv_j] = vh1;
                s_Vt[d4 + 2][kv_j] = vh2;
                s_Vt[d4 + 3][kv_j] = vh3;
            } else {
                *reinterpret_cast<uint2*>(&s_K[kv_j][d4]) = make_uint2(0u, 0u);
                const half hz = __float2half(0.0f);
                s_Vt[d4 + 0][kv_j] = hz; s_Vt[d4 + 1][kv_j] = hz;
                s_Vt[d4 + 2][kv_j] = hz; s_Vt[d4 + 3][kv_j] = hz;
            }
        }
        __syncthreads();

        if (active) {
            // 2. Q[16, 128] @ K[16, 128]^T -> S[16, 16] (two 16x8 MMA tiles!)
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int k_sm = kt * 16 + tid4 * 2;
                const uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(&s_K[gid][k_sm]);
                const uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(&s_K[gid][k_sm + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0_0), "+f"(s0_1), "+f"(s0_2), "+f"(s0_3)
                    : "r"(qa[kt][0]), "r"(qa[kt][1]), "r"(qa[kt][2]), "r"(qa[kt][3]), "r"(kb0_0), "r"(kb0_1)
                );
                const uint32_t kb1_0 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][k_sm]);
                const uint32_t kb1_1 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][k_sm + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s1_0), "+f"(s1_1), "+f"(s1_2), "+f"(s1_3)
                    : "r"(qa[kt][0]), "r"(qa[kt][1]), "r"(qa[kt][2]), "r"(qa[kt][3]), "r"(kb1_0), "r"(kb1_1)
                );
            }

            // Causal / Tree + sliding-window + tile-end mask
            const int kp0 = base + tid4 * 2;
            const int kp1 = kp0 + 1;
            const int kp2 = kp0 + 8;
            const int kp3 = kp0 + 9;
            auto kv_ok = [&](int kp) -> bool {
                if (kp >= p1 || kp < kv_lo) return false;
                if (!is_tree) return kp <= q_pos;
                return (kp < pos_base) ? true : (((tmask >> (kp - pos_base)) & 1u) != 0u);
            };
            const bool v0 = kv_ok(kp0);
            const bool v1 = kv_ok(kp1);
            const bool v2 = kv_ok(kp2);
            const bool v3 = kv_ok(kp3);
            if (!v0) { s0_0 = -1e30f; s0_2 = -1e30f; }
            if (!v1) { s0_1 = -1e30f; s0_3 = -1e30f; }
            if (!v2) { s1_0 = -1e30f; s1_2 = -1e30f; }
            if (!v3) { s1_1 = -1e30f; s1_3 = -1e30f; }

            // 3. Online softmax across 4 lanes sharing row gid (and row gid+8)
            float mt_lo = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
            float mt_hi = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

            if (__any_sync(0xFFFFFFFFu, mt_lo > -1e29f || mt_hi > -1e29f)) {
                const bool ok_lo = (mt_lo > -1e29f);
                const bool ok_hi = (mt_hi > -1e29f);
                const float mn_lo = ok_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi = ok_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const float al_lo = (ok_lo && m_lo > -1e29f) ? expf(m_lo - mn_lo) : (ok_lo ? 0.0f : 1.0f);
                const float al_hi = (ok_hi && m_hi > -1e29f) ? expf(m_hi - mn_hi) : (ok_hi ? 0.0f : 1.0f);

                #pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    o_acc[nd][0] *= al_lo; o_acc[nd][1] *= al_lo;
                    o_acc[nd][2] *= al_hi; o_acc[nd][3] *= al_hi;
                }

                const float p0_0 = (ok_lo && v0) ? expf(s0_0 - mn_lo) : 0.0f;
                const float p0_1 = (ok_lo && v1) ? expf(s0_1 - mn_lo) : 0.0f;
                const float p1_0 = (ok_lo && v2) ? expf(s1_0 - mn_lo) : 0.0f;
                const float p1_1 = (ok_lo && v3) ? expf(s1_1 - mn_lo) : 0.0f;
                const float p0_2 = (ok_hi && v0) ? expf(s0_2 - mn_hi) : 0.0f;
                const float p0_3 = (ok_hi && v1) ? expf(s0_3 - mn_hi) : 0.0f;
                const float p1_2 = (ok_hi && v2) ? expf(s1_2 - mn_hi) : 0.0f;
                const float p1_3 = (ok_hi && v3) ? expf(s1_3 - mn_hi) : 0.0f;

                float ls_lo = (p0_0 + p0_1) + (p1_0 + p1_1);
                float ls_hi = (p0_2 + p0_3) + (p1_2 + p1_3);
                ls_lo += __shfl_xor_sync(0xFFFFFFFFu, ls_lo, 1);
                ls_lo += __shfl_xor_sync(0xFFFFFFFFu, ls_lo, 2);
                ls_hi += __shfl_xor_sync(0xFFFFFFFFu, ls_hi, 1);
                ls_hi += __shfl_xor_sync(0xFFFFFFFFu, ls_hi, 2);

                l_lo = l_lo * al_lo + ls_lo;
                l_hi = l_hi * al_hi + ls_hi;
                m_lo = mn_lo;
                m_hi = mn_hi;

                // Pack P[16, 16] directly into mma.m16n8k16 A-fragment (zero shuffles, zero smem!)
                half2 hp0 = __floats2half2_rn(p0_0, p0_1);
                half2 hp1 = __floats2half2_rn(p0_2, p0_3);
                half2 hp2 = __floats2half2_rn(p1_0, p1_1);
                half2 hp3 = __floats2half2_rn(p1_2, p1_3);
                const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
                const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
                const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);
                const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

                // 4. O[16, 128] += P[16, 16] @ V[16, 128] (16 mma.m16n8k16 instructions!)
                #pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&s_Vt[nd * 8 + gid][tid4 * 2]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&s_Vt[nd * 8 + gid][tid4 * 2 + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(o_acc[nd][0]), "+f"(o_acc[nd][1]), "+f"(o_acc[nd][2]), "+f"(o_acc[nd][3])
                        : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
                    );
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        const int qh_lo = kh * 16 + gid;
        const int qh_hi = qh_lo + 8;
        const size_t ml_lo = (size_t(t) * H_q + qh_lo) * split_k + sk;
        const size_t ml_hi = (size_t(t) * H_q + qh_hi) * split_k + sk;
        if (tid4 == 0) {
            split_m[ml_lo] = m_lo; split_l[ml_lo] = l_lo;
            split_m[ml_hi] = m_hi; split_l[ml_hi] = l_hi;
        }
        float* o_lo = split_o + ml_lo * 128ULL;
        float* o_hi = split_o + ml_hi * 128ULL;
        #pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            o_lo[nd * 8 + tid4 * 2 + 0] = o_acc[nd][0];
            o_lo[nd * 8 + tid4 * 2 + 1] = o_acc[nd][1];
            o_hi[nd * 8 + tid4 * 2 + 0] = o_acc[nd][2];
            o_hi[nd * 8 + tid4 * 2 + 1] = o_acc[nd][3];
        }
    }
}

// Stage 2: Merge Split-K + Fused Attention Output Sigmoid Gate -> FP16 (ready for o_proj!)
// Launch: grid = dim3(H_q, T), block = 128
template <int TP>
static __global__ void k_glimmer_attn_merge_gate_f16(
    const float* __restrict__ split_o,  // [T, H_q, split_k, 128]
    const float* __restrict__ split_m,  // [T, H_q, split_k]
    const float* __restrict__ split_l,  // [T, H_q, split_k]
    const float* __restrict__ qkv_gate, // [T, (2*H_q + 2*H_kv)*128] (reads Gate slice!)
    half*        __restrict__ out_f16,  // [T, H_q * 128]
    int split_k
) {
    constexpr int H_q    = GlimmerConfig::kNHead / TP;
    constexpr int H_kv   = GlimmerConfig::kNKVHead / TP;
    constexpr int Q_dim  = H_q * 128;
    constexpr int KV_dim = H_kv * 128;
    constexpr int Stride = 2 * Q_dim + 2 * KV_dim;
    constexpr int GateOff = Q_dim + 2 * KV_dim;

    const int qh = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x; // 0..127

    const size_t base_ml = (size_t(t) * H_q + qh) * size_t(split_k);
    float m_max = -1e30f;
    for (int sk = 0; sk < split_k; ++sk) {
        m_max = fmaxf(m_max, split_m[base_ml + sk]);
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float ls = split_l[base_ml + sk];
        if (ls > 0.0f) {
            const float w = expf(split_m[base_ml + sk] - m_max);
            l_sum += ls * w;
            acc   += split_o[(base_ml + sk) * 128ULL + d] * w;
        }
    }

    const float attn_v = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    const float g_val  = qkv_gate[size_t(t) * Stride + GateOff + qh * 128 + d];
    const float gated  = attn_v * (1.0f / (1.0f + expf(-g_val)));
    out_f16[size_t(t) * Q_dim + qh * 128 + d] = __float2half(gated);
}

// Stage 2 (Fused): Merge Split-K + Attention Output Sigmoid Gate -> DIRECT K-tile-packed NVFP4 X!
// Eliminates d_attn_f16 write + 52 k_pack_x_f16_nvfp4 launches when T == NTILES * 8!
// Launch: grid = dim3(H_q, T), block = 64 (2 dims/thread -> half2 -> store_x_pk_h2!)
template <int TP, int NTILES>
static __global__ void k_glimmer_attn_merge_gate_xpk(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ qkv_gate,
    uint2*       __restrict__ out_xpk,
    int split_k
) {
    constexpr int H_q     = GlimmerConfig::kNHead / TP;
    constexpr int H_kv    = GlimmerConfig::kNKVHead / TP;
    constexpr int Q_dim   = H_q * 128;
    constexpr int KV_dim  = H_kv * 128;
    constexpr int Stride  = 2 * Q_dim + 2 * KV_dim;
    constexpr int GateOff = Q_dim + 2 * KV_dim;

    const int qh = blockIdx.x;
    const int t  = blockIdx.y;
    const int d0 = threadIdx.x * 2; // 0, 2, ..., 126

    const size_t base_ml = (size_t(t) * H_q + qh) * size_t(split_k);
    float m_max = -1e30f;
    for (int sk = 0; sk < split_k; ++sk) m_max = fmaxf(m_max, split_m[base_ml + sk]);

    float l_sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float ls = split_l[base_ml + sk];
        if (ls > 0.0f) {
            const float w = expf(split_m[base_ml + sk] - m_max);
            l_sum += ls * w;
            const float2 ov = *reinterpret_cast<const float2*>(split_o + (base_ml + sk) * 128ULL + d0);
            acc0 += ov.x * w;
            acc1 += ov.y * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float2 gv = *reinterpret_cast<const float2*>(qkv_gate + size_t(t) * Stride + GateOff + qh * 128 + d0);
    const half2 h2 = __floats2half2_rn(
        (acc0 * inv_l) * (1.0f / (1.0f + expf(-gv.x))),
        (acc1 * inv_l) * (1.0f / (1.0f + expf(-gv.y))));
    store_x_pk_h2<NTILES>(out_xpk, t, qh * 128 + d0, *reinterpret_cast<const uint32_t*>(&h2));
}

// Stage 2 (Fused): Merge Split-K + Attention Output Sigmoid Gate -> DIRECT ActI8_G64!
// Each head (128 dims) = 2 warps (block=64, 2 dims/lane = 64 dims/warp = 1 exact quant group!).
// Zero __syncthreads(), zero shared memory, eliminates d_attn_f16 round-trip & 52 k_quant launches!
// Launch: grid = dim3(H_q, T), block = 64
template <int TP>
static __global__ void k_glimmer_attn_merge_gate_i8_g64(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ qkv_gate,
    ActI8_G64                 dst,
    int split_k
) {
    constexpr int H_q     = GlimmerConfig::kNHead / TP;
    constexpr int H_kv    = GlimmerConfig::kNKVHead / TP;
    constexpr int Q_dim   = H_q * 128;
    constexpr int Q_ng    = Q_dim / 64; // 2 * H_q
    constexpr int KV_dim  = H_kv * 128;
    constexpr int Stride  = 2 * Q_dim + 2 * KV_dim;
    constexpr int GateOff = Q_dim + 2 * KV_dim;

    const int qh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5; // 0 or 1 (which 64-elem half of 128-dim head)
    const int lane = threadIdx.x & 31;
    const int d0   = wid * 64 + lane * 2;

    const size_t base_ml = (size_t(t) * H_q + qh) * size_t(split_k);
    float m_max = -1e30f;
    for (int sk = 0; sk < split_k; ++sk) m_max = fmaxf(m_max, split_m[base_ml + sk]);

    float l_sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float ls = split_l[base_ml + sk];
        if (ls > 0.0f) {
            const float w = expf(split_m[base_ml + sk] - m_max);
            l_sum += ls * w;
            const float2 ov = *reinterpret_cast<const float2*>(split_o + (base_ml + sk) * 128ULL + d0);
            acc0 += ov.x * w;
            acc1 += ov.y * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float2 gv = *reinterpret_cast<const float2*>(qkv_gate + size_t(t) * Stride + GateOff + qh * 128 + d0);
    const float v0 = (acc0 * inv_l) * (1.0f / (1.0f + expf(-gv.x)));
    const float v1 = (acc1 * inv_l) * (1.0f / (1.0f + expf(-gv.y)));

    warp_quant64_store_i8(v0, v1, dst, size_t(t) * Q_dim, size_t(t) * Q_ng, qh * 2 + wid, t, lane);
}

// Stage 2 (Fused): Merge Split-K + Attention Output Sigmoid Gate -> DIRECT K-tile-packed ActI8_G64!
// Launch: grid = dim3(H_q, T), block = 64
template <int TP, int NTILES>
static __global__ void k_glimmer_attn_merge_gate_i8_kpk(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ qkv_gate,
    uint4*       __restrict__ out_qpk,
    float2*      __restrict__ out_meta,
    int split_k
) {
    constexpr int H_q     = GlimmerConfig::kNHead / TP;
    constexpr int H_kv    = GlimmerConfig::kNKVHead / TP;
    constexpr int Q_dim   = H_q * 128;
    constexpr int KV_dim  = H_kv * 128;
    constexpr int Stride  = 2 * Q_dim + 2 * KV_dim;
    constexpr int GateOff = Q_dim + 2 * KV_dim;

    const int qh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0   = wid * 64 + lane * 2;

    const size_t base_ml = (size_t(t) * H_q + qh) * size_t(split_k);
    float m_max = -1e30f;
    for (int sk = 0; sk < split_k; ++sk) m_max = fmaxf(m_max, split_m[base_ml + sk]);

    float l_sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float ls = split_l[base_ml + sk];
        if (ls > 0.0f) {
            const float w = expf(split_m[base_ml + sk] - m_max);
            l_sum += ls * w;
            const float2 ov = *reinterpret_cast<const float2*>(split_o + (base_ml + sk) * 128ULL + d0);
            acc0 += ov.x * w;
            acc1 += ov.y * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float2 gv = *reinterpret_cast<const float2*>(qkv_gate + size_t(t) * Stride + GateOff + qh * 128 + d0);
    const float v0 = (acc0 * inv_l) * (1.0f / (1.0f + expf(-gv.x)));
    const float v1 = (acc1 * inv_l) * (1.0f / (1.0f + expf(-gv.y)));

    warp_quant64_store_i8_kpk<NTILES>(v0, v1, out_qpk, out_meta, qh * 2 + wid, t, lane);
}

// =============================================================================
// 4. Batched Prefill FlashAttention (Single-Pass Causal + Gated Epilogue -> FP16)
// =============================================================================
// For prefill chunks (T = 17..2048): 1 CTA per (KV head, Q_tile=32 tokens) = 8 warps!
// Wait: each Q head has 16 Q heads per KV head; even simpler and super fast on SM86:
// 1 CTA per (q_grp = 8 Q heads, q_tok) or 1 CTA per (kh, t_tile=16):
// Here we launch grid = dim3(2 * H_kv, T), block = 256 (8 warps = 8 Q heads, shared KV load!).
// At T=512..2048, grid = (2..4) * 512 = 1024..2048 CTAs -> full GPU saturation,
// zero split_k scratch memory, fuses sigmoid gate directly into out_f16!
template <int TP, bool IS_LOCAL>
static __global__ void k_glimmer_attn_prefill_gated_f16(
    const float*   __restrict__ q_buf,        // [T, H_q, 128]
    const float*   __restrict__ qkv_gate,     // [T, Stride] (reads Gate slice!)
    const half*    __restrict__ local_k_ring,
    const half*    __restrict__ local_v_ring,
    const int8_t*  __restrict__ glob_k_qs,
    const half*    __restrict__ glob_k_d,
    const int8_t*  __restrict__ glob_v_qs,
    const half*    __restrict__ glob_v_d,
    const int32_t* __restrict__ page_tbl,
    int pos_base,
    int slot_id,
    half*          __restrict__ out_f16       // [T, H_q * 128]
) {
    constexpr int H_q     = GlimmerConfig::kNHead / TP;
    constexpr int H_kv    = GlimmerConfig::kNKVHead / TP;
    constexpr int Q_dim   = H_q * 128;
    constexpr int KV_dim  = H_kv * 128;
    constexpr int Stride  = 2 * Q_dim + 2 * KV_dim;
    constexpr int GateOff = Q_dim + 2 * KV_dim;

    const int q_grp = blockIdx.x; // 0 .. 2*H_kv - 1
    const int t     = blockIdx.y; // 0 .. T - 1
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;

    const int kh    = q_grp >> 1;
    const int qh    = q_grp * 8 + wid;
    const int q_pos = pos_base + t;

    const int kv_start = IS_LOCAL ? max(0, q_pos - (GlimmerConfig::kSlidingWindow - 1)) : 0;
    const int kv_end   = q_pos + 1;

    const float* qp = q_buf + (size_t(t) * H_q + qh) * 128ULL + lane * 4;
    const float q0 = qp[0] * GlimmerConfig::kInvSqrtHead;
    const float q1 = qp[1] * GlimmerConfig::kInvSqrtHead;
    const float q2 = qp[2] * GlimmerConfig::kInvSqrtHead;
    const float q3 = qp[3] * GlimmerConfig::kInvSqrtHead;

    __shared__ float s_K[8][128];
    __shared__ float s_V[8][128];

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // Cooperative load of 8 KV tokens per iteration (256 threads -> 4 elems/thread!)
    const int ld_tok = tid >> 5;       // 0..7
    const int ld_d   = (tid & 31) * 4; // 0, 4, ..., 124

    for (int base = kv_start; base < kv_end; base += 8) {
        const int nb = min(8, kv_end - base);
        if (ld_tok < nb) {
            const int kv_p = base + ld_tok;
            if constexpr (IS_LOCAL) {
                const size_t ridx = ((size_t(slot_id) * kLocalRing + size_t(kv_p & kLocalRingMask)) * H_kv + kh) * 128ULL + ld_d;
                half2 ka = *reinterpret_cast<const half2*>(local_k_ring + ridx);
                half2 kb = *reinterpret_cast<const half2*>(local_k_ring + ridx + 2);
                half2 va = *reinterpret_cast<const half2*>(local_v_ring + ridx);
                half2 vb = *reinterpret_cast<const half2*>(local_v_ring + ridx + 2);
                float2 kfa = __half22float2(ka), kfb = __half22float2(kb);
                float2 vfa = __half22float2(va), vfb = __half22float2(vb);
                s_K[ld_tok][ld_d + 0] = kfa.x; s_K[ld_tok][ld_d + 1] = kfa.y;
                s_K[ld_tok][ld_d + 2] = kfb.x; s_K[ld_tok][ld_d + 3] = kfb.y;
                s_V[ld_tok][ld_d + 0] = vfa.x; s_V[ld_tok][ld_d + 1] = vfa.y;
                s_V[ld_tok][ld_d + 2] = vfb.x; s_V[ld_tok][ld_d + 3] = vfb.y;
            } else {
                const size_t phys_tok = size_t(page_tbl[kv_p >> 7]) * GlimmerConfig::kKvPageSize + size_t(kv_p & 127);
                const size_t hbase = phys_tok * H_kv + kh;
                const int blk32 = ld_d >> 5;
                const float kd = __half2float(glob_k_d[hbase * 4 + blk32]);
                const float vd = __half2float(glob_v_d[hbase * 4 + blk32]);
                const char4 kq = *reinterpret_cast<const char4*>(glob_k_qs + hbase * 128 + ld_d);
                const char4 vq = *reinterpret_cast<const char4*>(glob_v_qs + hbase * 128 + ld_d);
                s_K[ld_tok][ld_d + 0] = float(kq.x) * kd; s_K[ld_tok][ld_d + 1] = float(kq.y) * kd;
                s_K[ld_tok][ld_d + 2] = float(kq.z) * kd; s_K[ld_tok][ld_d + 3] = float(kq.w) * kd;
                s_V[ld_tok][ld_d + 0] = float(vq.x) * vd; s_V[ld_tok][ld_d + 1] = float(vq.y) * vd;
                s_V[ld_tok][ld_d + 2] = float(vq.z) * vd; s_V[ld_tok][ld_d + 3] = float(vq.w) * vd;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= nb) break;
            float dot = q0 * s_K[j][lane * 4 + 0]
                      + q1 * s_K[j][lane * 4 + 1]
                      + q2 * s_K[j][lane * 4 + 2]
                      + q3 * s_K[j][lane * 4 + 3];
            dot = __shfl_sync(0xFFFFFFFFu, q4::warp_sum(dot), 0);

            float m_new = fmaxf(m_run, dot);
            float alpha = expf(m_run - m_new);
            float p_val = expf(dot - m_new);
            l_run = l_run * alpha + p_val;
            o0 = o0 * alpha + p_val * s_V[j][lane * 4 + 0];
            o1 = o1 * alpha + p_val * s_V[j][lane * 4 + 1];
            o2 = o2 * alpha + p_val * s_V[j][lane * 4 + 2];
            o3 = o3 * alpha + p_val * s_V[j][lane * 4 + 3];
            m_run = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    const float* gp = qkv_gate + size_t(t) * Stride + GateOff + qh * 128 + lane * 4;
    half* op = out_f16 + size_t(t) * Q_dim + qh * 128 + lane * 4;
    op[0] = __float2half((o0 * inv_l) * (1.0f / (1.0f + expf(-gp[0]))));
    op[1] = __float2half((o1 * inv_l) * (1.0f / (1.0f + expf(-gp[1]))));
    op[2] = __float2half((o2 * inv_l) * (1.0f / (1.0f + expf(-gp[2]))));
    op[3] = __float2half((o3 * inv_l) * (1.0f / (1.0f + expf(-gp[3]))));
}

// =============================================================================
// 5. Fast Argmax Over Vocab Slice (for T=1..16 Greedy Decode & Verify)
// =============================================================================
// Stage 1: grid = dim3(64, T), block = 256 -> block-level (val, idx)
static __global__ void k_glimmer_argmax_stage1(
    const float* __restrict__ logits, // [T, V_local]
    float*       __restrict__ blk_v,  // [T, 64]
    int32_t*     __restrict__ blk_i,  // [T, 64]
    int V_local,
    int row_offset
) {
    const int b   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* lt = logits + size_t(t) * size_t(V_local);
    float best_v = -1e30f;
    int32_t best_i = row_offset;

    for (int i = b * 256 + tid; i < V_local; i += gridDim.x * 256) {
        float v = lt[i];
        if (v > best_v) {
            best_v = v;
            best_i = row_offset + i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0]; int32_t bi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w]; bi = sm_i[w];
            }
        }
        blk_v[t * 64 + b] = bv;
        blk_i[t * 64 + b] = bi;
    }
}

// Stage 2: grid = T, block = 64 -> single argmax per token
static __global__ void k_glimmer_argmax_stage2(
    const float*   __restrict__ blk_v, // [T, 64]
    const int32_t* __restrict__ blk_i, // [T, 64]
    float*         __restrict__ out_v, // [T]
    int32_t*       __restrict__ out_i  // [T]
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sm_v[64];
    __shared__ int32_t sm_i[64];
    sm_v[tid] = blk_v[t * 64 + tid];
    sm_i[tid] = blk_i[t * 64 + tid];
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            if (sm_v[tid + s] > sm_v[tid] || (sm_v[tid + s] == sm_v[tid] && sm_i[tid + s] < sm_i[tid])) {
                sm_v[tid] = sm_v[tid + s];
                sm_i[tid] = sm_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_v[t] = sm_v[0];
        out_i[t] = sm_i[0];
    }
}

// =============================================================================
// 6. Lock-Free 64-Bit PCIe PHB AllReduce Kernels for TP=2 (Uses q4::PhbAllReduce2)
// =============================================================================

// Single-CTA T=1 MEGA-FUSION:
//   FP16-wire PHB AllReduce (13.3 KB) + Post-Norm(1e-8) + Residual + Optional Tap + Next Pre-Norm(1e-5) -> FP16!
// Launch: <<<1, 256>>> on comp_s (zero extra global memory round-trip for delta!).
static __global__ void k_glimmer_phb_ar_post_res_prenorm_t1(
    float*       __restrict__ residual,   // [6656] updated in-place
    const float* __restrict__ local_delta,// [6656] this GPU's partial sum
    const float* __restrict__ post_w,     // [6656] pre-folded (1 + w)
    const float* __restrict__ next_pre_w, // [6656] pre-folded (1 + w) or final norm w
    half*        __restrict__ next_h_f16, // [6656] FP16 output for next projection
    float*       __restrict__ tap_out,    // [5*6656] or nullptr
    int tap_offset,
    half*        __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t*    __restrict__ step_ptr,
    int rank
) {
    constexpr int H = GlimmerConfig::kEmbd; // 6656 = 832 * 8 halfs = 26 * 256 floats
    constexpr int nvec = H >> 3;            // 832 uint4 (8 halfs each)

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    // 1. Pack local FP32 partial -> FP16 uint4 into host-pinned PCIe staging buffer
    const float4* loc4 = reinterpret_cast<const float4*>(local_delta);
    for (int i = tid; i < nvec; i += 256) {
        float4 a = loc4[2 * i + 0];
        float4 b = loc4[2 * i + 1];
        uint4 h4;
        half2* hp = reinterpret_cast<half2*>(&h4);
        hp[0] = __floats2half2_rn(a.x, a.y);
        hp[1] = __floats2half2_rn(a.z, a.w);
        hp[2] = __floats2half2_rn(b.x, b.y);
        hp[3] = __floats2half2_rn(b.z, b.w);
        my_stage[i] = h4;
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
        *step_ptr = step;
    }
    __syncthreads();

    // 2. Read peer FP16, add to local FP32 in registers -> fused Post-Norm!
    const half* peer_h = reinterpret_cast<const half*>(peer_stage);
    float d_reg[26];
    float ss_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        const int i = k * 256 + tid;
        float v = local_delta[i] + __half2float(__ldcv(peer_h + i));
        d_reg[k] = v;
        ss_d = fmaf(v, v, ss_d);
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    // 3. Residual add + optional DFlash-2 tap + Next Pre-Norm -> FP16!
    float r_reg[26];
    float ss_r = 0.0f;
    float* tp = tap_out ? (tap_out + tap_offset) : nullptr;
    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        const int i = k * 256 + tid;
        float r = residual[i] + d_reg[k] * sd * post_w[i];
        r_reg[k] = r;
        residual[i] = r;
        if (tp) tp[i] = r;
        ss_r = fmaf(r, r, ss_r);
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;

    #pragma unroll
    for (int k = 0; k < 26; ++k) {
        const int i = k * 256 + tid;
        next_h_f16[i] = __float2half(r_reg[k] * sr * next_pre_w[i]);
    }
}

// Single-CTA T=1 MEGA-FUSION -> DIRECT ActI8_G64!
static __global__ void k_glimmer_phb_ar_post_res_prenorm_t1_i8_g64(
    float*       __restrict__ residual,
    const float* __restrict__ local_delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    ActI8_G64                 dst,
    float*       __restrict__ tap_out,
    int tap_offset,
    half*        __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t*    __restrict__ step_ptr,
    int rank
) {
    constexpr int H    = GlimmerConfig::kEmbd; // 6656 = 104 * 64 = 832 * 8
    constexpr int nvec = H >> 3;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    const float4* loc4 = reinterpret_cast<const float4*>(local_delta);
    for (int i = tid; i < nvec; i += 256) {
        float4 a = loc4[2 * i + 0];
        float4 b = loc4[2 * i + 1];
        uint4 h4;
        half2* hp = reinterpret_cast<half2*>(&h4);
        hp[0] = __floats2half2_rn(a.x, a.y);
        hp[1] = __floats2half2_rn(a.z, a.w);
        hp[2] = __floats2half2_rn(b.x, b.y);
        hp[3] = __floats2half2_rn(b.z, b.w);
        my_stage[i] = h4;
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
        *step_ptr = step;
    }
    __syncthreads();

    const half2* peer_h2 = reinterpret_cast<const half2*>(peer_stage);
    float d0[13], d1[13];
    float ss_d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 lv_raw = *reinterpret_cast<const float2*>(local_delta + d);
        const float2 lv = __half22float2(__floats2half2_rn(lv_raw.x, lv_raw.y));
        const float2 pv = __half22float2(__ldcv(peer_h2 + (d >> 1)));
        const float v0 = __fadd_rn(lv.x, pv.x), v1 = __fadd_rn(lv.y, pv.y);
        d0[k] = v0; d1[k] = v1;
        ss_d = fmaf(v0, v0, fmaf(v1, v1, ss_d));
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float r0[13], r1[13];
    float ss_r = 0.0f;
    float* tp = tap_out ? (tap_out + tap_offset) : nullptr;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 rv = *reinterpret_cast<const float2*>(residual + d);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + d);
        const float nv0 = rv.x + d0[k] * sd * pw.x;
        const float nv1 = rv.y + d1[k] * sd * pw.y;
        r0[k] = nv0; r1[k] = nv1;
        *reinterpret_cast<float2*>(residual + d) = make_float2(nv0, nv1);
        if (tp) *reinterpret_cast<float2*>(tp + d) = make_float2(nv0, nv1);
        ss_r = fmaf(nv0, nv0, fmaf(nv1, nv1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;

    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
        warp_quant64_store_i8(r0[k] * sr * nw.x, r1[k] * sr * nw.y, dst, 0, 0, kg, 0, lane);
    }
}

// Batched PHB AllReduce (FP32 in/out, FP16 on PCIe wire) for T = 2..512
// Launch: <<<1, 512>>> (count_f32 must be multiple of 8, <= PhbAllReduce2::kMaxElems)
static __global__ void k_glimmer_phb_allreduce_f32_via_fp16(
    float* __restrict__ buf, // [count_f32] in-place sum
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    int rank,
    int count_f32
) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int nvec = count_f32 >> 3; // 8 floats -> 8 halfs = 1 uint4
    float4* buf4 = reinterpret_cast<float4*>(buf);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec; i += nthreads) {
        float4 a = buf4[2 * i + 0];
        float4 b = buf4[2 * i + 1];
        uint4 h4;
        half2* hp = reinterpret_cast<half2*>(&h4);
        hp[0] = __floats2half2_rn(a.x, a.y);
        hp[1] = __floats2half2_rn(a.z, a.w);
        hp[2] = __floats2half2_rn(b.x, b.y);
        hp[3] = __floats2half2_rn(b.z, b.w);
        my_stage[i] = h4;
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 64);
        *step_ptr = step;
    }
    __syncthreads();

    for (int i = tid; i < nvec; i += nthreads) {
        uint4 pb = __ldcv(peer_stage + i);
        const half2* hp = reinterpret_cast<const half2*>(&pb);
        float2 p0 = __half22float2(hp[0]);
        float2 p1 = __half22float2(hp[1]);
        float2 p2 = __half22float2(hp[2]);
        float2 p3 = __half22float2(hp[3]);

        float4 a = buf4[2 * i + 0];
        float4 b = buf4[2 * i + 1];
        float2 l0 = __half22float2(__floats2half2_rn(a.x, a.y));
        float2 l1 = __half22float2(__floats2half2_rn(a.z, a.w));
        float2 l2 = __half22float2(__floats2half2_rn(b.x, b.y));
        float2 l3 = __half22float2(__floats2half2_rn(b.z, b.w));
        buf4[2 * i + 0] = make_float4(__fadd_rn(l0.x, p0.x), __fadd_rn(l0.y, p0.y), __fadd_rn(l1.x, p1.x), __fadd_rn(l1.y, p1.y));
        buf4[2 * i + 1] = make_float4(__fadd_rn(l2.x, p2.x), __fadd_rn(l2.y, p2.y), __fadd_rn(l3.x, p3.x), __fadd_rn(l3.y, p3.y));
    }
}

// =============================================================================
// 6b. Zero-Sync-In-Loop Per-16 Q8_0 uint4 PCIe PHB AllReduce (T = 2..512)
// =============================================================================
// Every thread quantizes 16 consecutive floats -> 1 uint4 (16 int8s) purely in
// registers, packs 8 adjacent half scales via warp shuffle -> 1 uint4, and streams
// 100% coalesced 16-byte uint4 PCIe bursts with ZERO __syncthreads() in either loop!
// Cuts PCIe payload by 44% (1.125 B/elem vs 2.0 B/elem FP16) with higher accuracy!
// Launch: <<<1, 512>>> (count_f32 must be multiple of 128; 6656 = 52 * 128 exact!)
__device__ __forceinline__ uint32_t pack4_i8_from_f4(float4 f, float inv) {
    int q0 = max(-127, min(127, __float2int_rn(f.x * inv))) & 0xFF;
    int q1 = max(-127, min(127, __float2int_rn(f.y * inv))) & 0xFF;
    int q2 = max(-127, min(127, __float2int_rn(f.z * inv))) & 0xFF;
    int q3 = max(-127, min(127, __float2int_rn(f.w * inv))) & 0xFF;
    return uint32_t(q0) | (uint32_t(q1) << 8) | (uint32_t(q2) << 16) | (uint32_t(q3) << 24);
}

__device__ __forceinline__ float4 dequant_i8x4_scaled(uint32_t q4, float sc) {
    int8_t b0 = int8_t(q4 & 0xFFu);
    int8_t b1 = int8_t((q4 >> 8) & 0xFFu);
    int8_t b2 = int8_t((q4 >> 16) & 0xFFu);
    int8_t b3 = int8_t((q4 >> 24) & 0xFFu);
    return make_float4(__fmul_rn(float(b0), sc), __fmul_rn(float(b1), sc),
                       __fmul_rn(float(b2), sc), __fmul_rn(float(b3), sc));
}

__device__ __forceinline__ float4 add_i8x4_scaled(float4 a, uint32_t q4, float sc) {
    float4 p = dequant_i8x4_scaled(q4, sc);
    return make_float4(__fadd_rn(a.x, p.x), __fadd_rn(a.y, p.y),
                       __fadd_rn(a.z, p.z), __fadd_rn(a.w, p.w));
}

static __global__ void k_glimmer_phb_allreduce_f32_via_q8(
    float* __restrict__ buf,
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    int rank,
    int count_f32
) {
    const int tid  = threadIdx.x; // 0..511 (multiple of 8!)
    const int lane = tid & 31;
    const int l8   = lane & 7;
    const int base8 = lane & ~7;

    const uint64_t step = *step_ptr + 1;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int n_grp16 = count_f32 >> 4; // multiple of 8 (6656/16 = 416 = 52*8)
    const size_t qs_bytes = (size_t(count_f32) + 255ULL) & ~255ULL;

    uint8_t* my_base = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint8_t* peer_base = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    uint4*       my_qs_u4   = reinterpret_cast<uint4*>(my_base);
    uint4*       my_sc_u4   = reinterpret_cast<uint4*>(my_base + qs_bytes);
    const uint4* peer_qs_u4 = reinterpret_cast<const uint4*>(peer_base);
    const uint4* peer_sc_u4 = reinterpret_cast<const uint4*>(peer_base + qs_bytes);
    float4*      buf4       = reinterpret_cast<float4*>(buf);

    // 1. Zero-sync streaming uint4 write loop
    for (int g = tid; g < n_grp16; g += 512) {
        const float4 f0 = buf4[4 * g + 0];
        const float4 f1 = buf4[4 * g + 1];
        const float4 f2 = buf4[4 * g + 2];
        const float4 f3 = buf4[4 * g + 3];
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));

        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint4 q4;
        q4.x = pack4_i8_from_f4(f0, inv);
        q4.y = pack4_i8_from_f4(f1, inv);
        q4.z = pack4_i8_from_f4(f2, inv);
        q4.w = pack4_i8_from_f4(f3, inv);
        my_qs_u4[g] = q4;

        // Pack 8 adjacent half scales across lanes [base8 .. base8+7] -> 1 uint4!
        uint32_t sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 127.0f))));
        const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
        buf4[4 * g + 0] = dequant_i8x4_scaled(q4.x, lsc);
        buf4[4 * g + 1] = dequant_i8x4_scaled(q4.y, lsc);
        buf4[4 * g + 2] = dequant_i8x4_scaled(q4.z, lsc);
        buf4[4 * g + 3] = dequant_i8x4_scaled(q4.w, lsc);
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0) {
            my_sc_u4[g >> 3] = make_uint4(
                s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
        q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
        *step_ptr = step;
    }
    __syncthreads();

    // 2. Zero-sync streaming uint4 read + dequant + add loop
    for (int g = tid; g < n_grp16; g += 512) {
        uint4 su4 = (l8 == 0) ? __ldcv(peer_sc_u4 + (g >> 3)) : make_uint4(0, 0, 0, 0);
        uint32_t wx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t wy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t wz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t ww = __shfl_sync(0xFFFFFFFFu, su4.w, base8);
        uint32_t pair = (l8 < 2) ? wx : ((l8 < 4) ? wy : ((l8 < 6) ? wz : ww));
        uint16_t sc16 = uint16_t((l8 & 1) ? (pair >> 16) : (pair & 0xFFFFu));
        const float psc = __half2float(__ushort_as_half(sc16));

        const uint4 pq = __ldcv(peer_qs_u4 + g);
        buf4[4 * g + 0] = add_i8x4_scaled(buf4[4 * g + 0], pq.x, psc);
        buf4[4 * g + 1] = add_i8x4_scaled(buf4[4 * g + 1], pq.y, psc);
        buf4[4 * g + 2] = add_i8x4_scaled(buf4[4 * g + 2], pq.z, psc);
        buf4[4 * g + 3] = add_i8x4_scaled(buf4[4 * g + 3], pq.w, psc);
    }
}

// =============================================================================
// 6c. 4-CTA Zero-Sync uint4 PCIe PHB AllReduce (Q8_0 & Per-16 Q4_0, Local Relay!)
// =============================================================================
// 4 CTAs x 256 threads = 1024 threads saturate Ampere's PCIe read/write MSHRs while
// only 1 arriving CTA touches the host-pinned PCIe flag (other 3 CTAs wait on local
// GPU L2 `d_peer_done[slot]` with zero PCIe polling contention!).
// Verified 4.58 ms (Q8_0) / ~3.2 ms (Q4_0) for 104 calls @ T=16 (vs 6.20 ms 1-CTA).
__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}
__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t pack8_q4_from_2f4(float4 a, float4 b, float inv) {
    uint32_t q0 = uint32_t(max(-7, min(7, __float2int_rn(a.x * inv))) + 8);
    uint32_t q1 = uint32_t(max(-7, min(7, __float2int_rn(a.y * inv))) + 8);
    uint32_t q2 = uint32_t(max(-7, min(7, __float2int_rn(a.z * inv))) + 8);
    uint32_t q3 = uint32_t(max(-7, min(7, __float2int_rn(a.w * inv))) + 8);
    uint32_t q4 = uint32_t(max(-7, min(7, __float2int_rn(b.x * inv))) + 8);
    uint32_t q5 = uint32_t(max(-7, min(7, __float2int_rn(b.y * inv))) + 8);
    uint32_t q6 = uint32_t(max(-7, min(7, __float2int_rn(b.z * inv))) + 8);
    uint32_t q7 = uint32_t(max(-7, min(7, __float2int_rn(b.w * inv))) + 8);
    return q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) | (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
}

__device__ __forceinline__ void dequant_q4x8_scaled(float4& a, float4& b, uint32_t pk, float sc) {
    a.x = __fmul_rn(float(int((pk >>  0) & 0xFu) - 8), sc);
    a.y = __fmul_rn(float(int((pk >>  4) & 0xFu) - 8), sc);
    a.z = __fmul_rn(float(int((pk >>  8) & 0xFu) - 8), sc);
    a.w = __fmul_rn(float(int((pk >> 12) & 0xFu) - 8), sc);
    b.x = __fmul_rn(float(int((pk >> 16) & 0xFu) - 8), sc);
    b.y = __fmul_rn(float(int((pk >> 20) & 0xFu) - 8), sc);
    b.z = __fmul_rn(float(int((pk >> 24) & 0xFu) - 8), sc);
    b.w = __fmul_rn(float(int((pk >> 28) & 0xFu) - 8), sc);
}

__device__ __forceinline__ void add_q4x8_scaled(float4& a, float4& b, uint32_t pk, float sc) {
    float4 pa, pb;
    dequant_q4x8_scaled(pa, pb, pk, sc);
    a = make_float4(__fadd_rn(a.x, pa.x), __fadd_rn(a.y, pa.y), __fadd_rn(a.z, pa.z), __fadd_rn(a.w, pa.w));
    b = make_float4(__fadd_rn(b.x, pb.x), __fadd_rn(b.y, pb.y), __fadd_rn(b.z, pb.z), __fadd_rn(b.w, pb.w));
}

// Launch: <<<4, 256>>> (count_f32 must be multiple of 128; 6656 = 52 * 128 exact!)
static __global__ void k_glimmer_phb_allreduce_mcta_q8(
    float* __restrict__ buf,
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    uint32_t* __restrict__ d_arr,
    uint64_t* __restrict__ d_peer_done,
    int rank,
    int count_f32
) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int l8   = lane & 7;
    const int base8 = lane & ~7;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int n_grp16 = count_f32 >> 4;
    const size_t qs_bytes = (size_t(count_f32) + 255ULL) & ~255ULL;

    uint8_t* my_base = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint8_t* peer_base = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    uint4*       my_qs_u4   = reinterpret_cast<uint4*>(my_base);
    uint4*       my_sc_u4   = reinterpret_cast<uint4*>(my_base + qs_bytes);
    const uint4* peer_qs_u4 = reinterpret_cast<const uint4*>(peer_base);
    const uint4* peer_sc_u4 = reinterpret_cast<const uint4*>(peer_base + qs_bytes);
    float4*      buf4       = reinterpret_cast<float4*>(buf);

    for (int g0 = blockIdx.x * 256; g0 < n_grp16; g0 += 1024) {
        const int g = g0 + tid;
        uint32_t sc16 = 0u;
        if (g < n_grp16) {
            const float4 f0 = buf4[4 * g + 0];
            const float4 f1 = buf4[4 * g + 1];
            const float4 f2 = buf4[4 * g + 2];
            const float4 f3 = buf4[4 * g + 3];
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));

            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint4 q4;
            q4.x = pack4_i8_from_f4(f0, inv);
            q4.y = pack4_i8_from_f4(f1, inv);
            q4.z = pack4_i8_from_f4(f2, inv);
            q4.w = pack4_i8_from_f4(f3, inv);
            my_qs_u4[g] = q4;
            sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 127.0f))));
            const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
            buf4[4 * g + 0] = dequant_i8x4_scaled(q4.x, lsc);
            buf4[4 * g + 1] = dequant_i8x4_scaled(q4.y, lsc);
            buf4[4 * g + 2] = dequant_i8x4_scaled(q4.z, lsc);
            buf4[4 * g + 3] = dequant_i8x4_scaled(q4.w, lsc);
        }

        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0 && g < n_grp16) {
            my_sc_u4[g >> 3] = make_uint4(
                s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == 3u) {
            d_arr[slot] = 0u;
            *step_ptr = step;
            q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
            q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
            st_release_gpu_u64(&d_peer_done[slot], step);
        } else {
            while (ld_acquire_gpu_u64(&d_peer_done[slot]) < step) {
                __nanosleep(16);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();

    for (int g0 = blockIdx.x * 256; g0 < n_grp16; g0 += 1024) {
        const int g = g0 + tid;
        uint4 su4 = (l8 == 0 && g < n_grp16) ? __ldcv(peer_sc_u4 + (g >> 3)) : make_uint4(0, 0, 0, 0);
        uint32_t wx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t wy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t wz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t ww = __shfl_sync(0xFFFFFFFFu, su4.w, base8);
        if (g < n_grp16) {
            uint32_t pair = (l8 < 2) ? wx : ((l8 < 4) ? wy : ((l8 < 6) ? wz : ww));
            uint16_t sc16 = uint16_t((l8 & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            const float psc = __half2float(__ushort_as_half(sc16));

            const uint4 pq = __ldcv(peer_qs_u4 + g);
            buf4[4 * g + 0] = add_i8x4_scaled(buf4[4 * g + 0], pq.x, psc);
            buf4[4 * g + 1] = add_i8x4_scaled(buf4[4 * g + 1], pq.y, psc);
            buf4[4 * g + 2] = add_i8x4_scaled(buf4[4 * g + 2], pq.z, psc);
            buf4[4 * g + 3] = add_i8x4_scaled(buf4[4 * g + 3], pq.w, psc);
        }
    }
}

// =============================================================================
// 6e. Independent-CTA Zero-Barrier Q8_0 & Q4_0 PHB AllReduce (Race-Free!)
// =============================================================================
// Each of the NCTA CTAs owns a contiguous slice and its own FlagLine (no cross-CTA
// barrier on the critical path!). The last CTA to finish increments *step_ptr.
template <int NCTA>
static __global__ void k_glimmer_phb_allreduce_indep_q8(
    float* __restrict__ buf,
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ indep_flags, // [kSlots][2][NCTA]
    uint64_t* __restrict__ step_ptr,
    uint32_t* __restrict__ d_arr,
    int rank,
    int count_f32
) {
    const int tid   = threadIdx.x;
    const int bid   = blockIdx.x;
    const int lane  = tid & 31;
    const int l8    = lane & 7;
    const int base8 = lane & ~7;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int n_grp16 = count_f32 >> 4;
    const size_t qs_bytes = (size_t(count_f32) + 255ULL) & ~255ULL;

    uint8_t* my_base = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint8_t* peer_base = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    uint4*       my_qs_u4   = reinterpret_cast<uint4*>(my_base);
    uint4*       my_sc_u4   = reinterpret_cast<uint4*>(my_base + qs_bytes);
    const uint4* peer_qs_u4 = reinterpret_cast<const uint4*>(peer_base);
    const uint4* peer_sc_u4 = reinterpret_cast<const uint4*>(peer_base + qs_bytes);
    float4*      buf4       = reinterpret_cast<float4*>(buf);

    const int total_g8 = (n_grp16 + 7) >> 3;
    const int g8_per   = (total_g8 + NCTA - 1) / NCTA;
    const int g_lo     = (bid * g8_per) << 3;
    const int g_hi     = min(n_grp16, ((bid + 1) * g8_per) << 3);

    for (int g0 = g_lo; g0 < g_hi; g0 += 256) {
        const int g = g0 + tid;
        uint32_t sc16 = 0u;
        if (g < g_hi) {
            const float4 f0 = buf4[4 * g + 0], f1 = buf4[4 * g + 1];
            const float4 f2 = buf4[4 * g + 2], f3 = buf4[4 * g + 3];
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint4 q4;
            q4.x = pack4_i8_from_f4(f0, inv);
            q4.y = pack4_i8_from_f4(f1, inv);
            q4.z = pack4_i8_from_f4(f2, inv);
            q4.w = pack4_i8_from_f4(f3, inv);
            my_qs_u4[g] = q4;
            sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 127.0f))));
            const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
            buf4[4 * g + 0] = dequant_i8x4_scaled(q4.x, lsc);
            buf4[4 * g + 1] = dequant_i8x4_scaled(q4.y, lsc);
            buf4[4 * g + 2] = dequant_i8x4_scaled(q4.z, lsc);
            buf4[4 * g + 3] = dequant_i8x4_scaled(q4.w, lsc);
        }
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0 && g < g_hi) {
            my_sc_u4[g >> 3] = make_uint4(
                s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        static_assert(NCTA <= kMaxTreeT, "NCTA must not exceed kMaxTreeT flag stride");
        q4::st_release_sys_u64(&indep_flags[(slot * 2 + rank) * kMaxTreeT + bid].seq, step);
        q4::phb_wait_peer_u64(&indep_flags[(slot * 2 + peer) * kMaxTreeT + bid].seq, step, 16);
    }
    __syncthreads();

    for (int g0 = g_lo; g0 < g_hi; g0 += 256) {
        const int g = g0 + tid;
        uint4 su4 = (l8 == 0 && g < g_hi) ? __ldcv(peer_sc_u4 + (g >> 3)) : make_uint4(0, 0, 0, 0);
        uint32_t wx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t wy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t wz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t ww = __shfl_sync(0xFFFFFFFFu, su4.w, base8);
        if (g < g_hi) {
            uint32_t pair = (l8 < 2) ? wx : ((l8 < 4) ? wy : ((l8 < 6) ? wz : ww));
            uint16_t sc16 = uint16_t((l8 & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            const float psc = __half2float(__ushort_as_half(sc16));
            const uint4 pq = __ldcv(peer_qs_u4 + g);
            buf4[4 * g + 0] = add_i8x4_scaled(buf4[4 * g + 0], pq.x, psc);
            buf4[4 * g + 1] = add_i8x4_scaled(buf4[4 * g + 1], pq.y, psc);
            buf4[4 * g + 2] = add_i8x4_scaled(buf4[4 * g + 2], pq.z, psc);
            buf4[4 * g + 3] = add_i8x4_scaled(buf4[4 * g + 3], pq.w, psc);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == uint32_t(NCTA - 1)) {
            d_arr[slot] = 0u;
            *step_ptr = step;
        }
    }
}

// =============================================================================
// 6f. In-Place Speculative Tree KV & Tap Compaction (only on non-trunk wins!)
// =============================================================================
// Since tree node indices satisfy 0 = win[0] < win[1] < ... < win[m-1] < T,
// win[k] >= k for all k -> forward loop k = 1..m-1 is 100% in-place safe!
struct GlimmerCompactPacket {
    int32_t pos_base;
    int32_t slot_id;
    int32_t m;
    int32_t pad;
    int32_t win_nodes[kMaxTreeT];
};

// Launch: grid = 52 (39 local + 13 global), block = 256
template <int TP>
static __global__ void k_glimmer_compact_tree_kv(
    half* const*   __restrict__ local_k_ptrs, // [39]
    half* const*   __restrict__ local_v_ptrs, // [39]
    int8_t* const* __restrict__ glob_k_qs_ptrs, // [13]
    half* const*   __restrict__ glob_k_d_ptrs,  // [13]
    int8_t* const* __restrict__ glob_v_qs_ptrs, // [13]
    half* const*   __restrict__ glob_v_d_ptrs,  // [13]
    const int32_t* __restrict__ page_tbl,
    const GlimmerCompactPacket* __restrict__ cpkt
) {
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP; // 2 (TP=1) or 1 (TP=2)
    const int il  = blockIdx.x; // 0..51
    const int tid = threadIdx.x;
    const int pos_base = cpkt->pos_base;
    const int slot_id  = cpkt->slot_id;
    const int m        = cpkt->m;

    if (il < GlimmerConfig::kLocalLayers) {
        half* lk = local_k_ptrs[il];
        half* lv = local_v_ptrs[il];
        const int elems = H_kv * 128; // 256 (TP=1) or 128 (TP=2)
        if (tid < elems) {
            for (int k = 1; k < m; ++k) {
                const int wn = cpkt->win_nodes[k];
                if (wn == k) continue;
                const size_t src_idx = (size_t(slot_id) * kLocalRing + size_t((pos_base + wn) & kLocalRingMask)) * elems + tid;
                const size_t dst_idx = (size_t(slot_id) * kLocalRing + size_t((pos_base + k)  & kLocalRingMask)) * elems + tid;
                lk[dst_idx] = lk[src_idx];
                lv[dst_idx] = lv[src_idx];
            }
        }
    } else {
        const int gi = il - GlimmerConfig::kLocalLayers;
        int8_t* gk_qs = glob_k_qs_ptrs[gi];
        half*   gk_d  = glob_k_d_ptrs[gi];
        int8_t* gv_qs = glob_v_qs_ptrs[gi];
        half*   gv_d  = glob_v_d_ptrs[gi];
        const int qs_elems = H_kv * 128;
        const int d_elems  = H_kv * 4;
        for (int k = 1; k < m; ++k) {
            const int wn = cpkt->win_nodes[k];
            if (wn == k) continue;
            const int sp = pos_base + wn;
            const int dp = pos_base + k;
            const size_t s_tok = size_t(page_tbl[sp >> 7]) * GlimmerConfig::kKvPageSize + size_t(sp & 127);
            const size_t d_tok = size_t(page_tbl[dp >> 7]) * GlimmerConfig::kKvPageSize + size_t(dp & 127);
            if (tid < qs_elems) {
                gk_qs[d_tok * qs_elems + tid] = gk_qs[s_tok * qs_elems + tid];
                gv_qs[d_tok * qs_elems + tid] = gv_qs[s_tok * qs_elems + tid];
            }
            if (tid < d_elems) {
                gk_d[d_tok * d_elems + tid] = gk_d[s_tok * d_elems + tid];
                gv_d[d_tok * d_elems + tid] = gv_d[s_tok * d_elems + tid];
            }
        }
    }
}

// Launch: grid = 26, block = 256 (each CTA owns 1280 floats of the 33,280-float tap row -> in-place safe!)
static __global__ void k_glimmer_compact_taps(
    float* __restrict__ d_taps,
    const GlimmerCompactPacket* __restrict__ cpkt
) {
    constexpr int RowF = GlimmerConfig::kDf2NumTaps * GlimmerConfig::kEmbd; // 33280 = 26 * 1280
    const int m   = cpkt->m;
    const int tid = threadIdx.x;
    const int c0  = blockIdx.x * 1280 + tid * 4; // 4 floats/thread (float4) -> 1024..1280 -> 5 float4s? 256*5=1280!
    (void)c0;
    const int base = blockIdx.x * 1280;
    for (int k = 1; k < m; ++k) {
        const int wn = cpkt->win_nodes[k];
        if (wn == k) continue;
        const float* src = d_taps + size_t(wn) * RowF + base;
        float*       dst = d_taps + size_t(k)  * RowF + base;
        #pragma unroll
        for (int j = 0; j < 5; ++j) dst[j * 256 + tid] = src[j * 256 + tid];
    }
}

// =============================================================================
// 6g. Token-Owned Fused Independent-CTA Q8_0 & Q6_0 AllReduce + PostNorm + Res + Tap + PreNorm!
// =============================================================================
// Launch: <<<T, 256>>> (T <= kMaxTreeT = 24; 1 CTA owns 1 complete token = 6656 floats!).
// Eliminates d_delta VRAM writeback+reread, 104 Post+Res+PreNorm launches, and cross-CTA barrier!
template <bool OUT_F16 = false>
static __global__ void k_glimmer_fused_tok_ar_prn_q8(
    float*       __restrict__ residual,
    const float* __restrict__ delta_in,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    ActI8_G64                 out_act,
    half*        __restrict__ out_f16,
    float*       __restrict__ tap_out,
    int tap_stride,
    int tap_col_off,
    half*        __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ indep_flags, // [kSlots][2][kMaxTreeT]
    uint64_t*    __restrict__ step_ptr,
    uint32_t*    __restrict__ d_arr,
    int rank,
    int T
) {
    constexpr int H    = GlimmerConfig::kEmbd; // 6656
    constexpr int NG16 = H / 16;               // 416
    constexpr int NG64 = H / 64;               // 104

    const int t     = blockIdx.x;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int l8    = lane & 7;
    const int base8 = lane & ~7;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    constexpr size_t kTokBytes = 7680ULL;
    constexpr size_t kTokQs    = 6656ULL;
    uint8_t* my_tok = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems) + size_t(t) * kTokBytes;
    const uint8_t* peer_tok = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems) + size_t(t) * kTokBytes;

    uint4*       my_qs_u4   = reinterpret_cast<uint4*>(my_tok);
    uint4*       my_sc_u4   = reinterpret_cast<uint4*>(my_tok + kTokQs);
    const uint4* peer_qs_u4 = reinterpret_cast<const uint4*>(peer_tok);
    const uint4* peer_sc_u4 = reinterpret_cast<const uint4*>(peer_tok + kTokQs);
    const float4* d4_in     = reinterpret_cast<const float4*>(delta_in + size_t(t) * H);

    float4 loc0[2], loc1[2], loc2[2], loc3[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 256 + tid;
        uint32_t sc16 = 0u;
        if (g < NG16) {
            loc0[it] = d4_in[4 * g + 0]; loc1[it] = d4_in[4 * g + 1];
            loc2[it] = d4_in[4 * g + 2]; loc3[it] = d4_in[4 * g + 3];
            float amax = fmaxf(fmaxf(fabsf(loc0[it].x), fabsf(loc0[it].y)), fmaxf(fabsf(loc0[it].z), fabsf(loc0[it].w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(loc1[it].x), fabsf(loc1[it].y)), fmaxf(fabsf(loc1[it].z), fabsf(loc1[it].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(loc2[it].x), fabsf(loc2[it].y)), fmaxf(fabsf(loc2[it].z), fabsf(loc2[it].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(loc3[it].x), fabsf(loc3[it].y)), fmaxf(fabsf(loc3[it].z), fabsf(loc3[it].w))));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint4 q4;
            q4.x = pack4_i8_from_f4(loc0[it], inv);
            q4.y = pack4_i8_from_f4(loc1[it], inv);
            q4.z = pack4_i8_from_f4(loc2[it], inv);
            q4.w = pack4_i8_from_f4(loc3[it], inv);
            my_qs_u4[g] = q4;
            sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 127.0f))));
            const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
            loc0[it] = dequant_i8x4_scaled(q4.x, lsc);
            loc1[it] = dequant_i8x4_scaled(q4.y, lsc);
            loc2[it] = dequant_i8x4_scaled(q4.z, lsc);
            loc3[it] = dequant_i8x4_scaled(q4.w, lsc);
        }
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0 && g < NG16) {
            my_sc_u4[g >> 3] = make_uint4(
                s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        q4::st_release_sys_u64(&indep_flags[(slot * 2 + rank) * kMaxTreeT + t].seq, step);
        q4::phb_wait_peer_u64(&indep_flags[(slot * 2 + peer) * kMaxTreeT + t].seq, step, 16);
    }
    __syncthreads();

    __shared__ __align__(16) float s_x[H];
    float ss_d = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 256 + tid;
        uint4 su4 = (l8 == 0 && g < NG16) ? __ldcv(peer_sc_u4 + (g >> 3)) : make_uint4(0, 0, 0, 0);
        uint32_t wx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t wy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t wz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t ww = __shfl_sync(0xFFFFFFFFu, su4.w, base8);
        if (g < NG16) {
            uint32_t pair = (l8 < 2) ? wx : ((l8 < 4) ? wy : ((l8 < 6) ? wz : ww));
            uint16_t sc16 = uint16_t((l8 & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            const float psc = __half2float(__ushort_as_half(sc16));
            const uint4 pq = __ldcv(peer_qs_u4 + g);
            float4 a0 = add_i8x4_scaled(loc0[it], pq.x, psc);
            float4 a1 = add_i8x4_scaled(loc1[it], pq.y, psc);
            float4 a2 = add_i8x4_scaled(loc2[it], pq.z, psc);
            float4 a3 = add_i8x4_scaled(loc3[it], pq.w, psc);
            ss_d = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss_d))));
            ss_d = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss_d))));
            ss_d = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, ss_d))));
            ss_d = fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, fmaf(a3.z, a3.z, fmaf(a3.w, a3.w, ss_d))));
            float4* sx4 = reinterpret_cast<float4*>(s_x);
            sx4[4 * g + 0] = a0; sx4[4 * g + 1] = a1;
            sx4[4 * g + 2] = a2; sx4[4 * g + 3] = a3;
        }
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float* rt = residual + size_t(t) * H;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + tap_col_off) : nullptr;
    float r0[13], r1[13];
    float ss_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 dv = *reinterpret_cast<const float2*>(s_x + d);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + d);
        const float2 rv = *reinterpret_cast<const float2*>(rt + d);
        const float nv0 = rv.x + dv.x * sd * pw.x;
        const float nv1 = rv.y + dv.y * sd * pw.y;
        *reinterpret_cast<float2*>(rt + d) = make_float2(nv0, nv1);
        if (tp) *reinterpret_cast<float2*>(tp + d) = make_float2(nv0, nv1);
        r0[k] = nv0; r1[k] = nv1;
        ss_r = fmaf(nv0, nv0, fmaf(nv1, nv1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;
    const size_t ebase = size_t(t) * H;
    if constexpr (OUT_F16) {
        (void)out_act;
        #pragma unroll
        for (int k = 0; k < 13; ++k) {
            const int kg = wid + k * 8;
            const int d  = kg * 64 + lane * 2;
            const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
            *reinterpret_cast<half2*>(out_f16 + ebase + d) =
                __floats2half2_rn(r0[k] * sr * nw.x, r1[k] * sr * nw.y);
        }
    } else {
        (void)out_f16;
        const size_t gbase = size_t(t) * NG64;
        #pragma unroll
        for (int k = 0; k < 13; ++k) {
            const int kg = wid + k * 8;
            const int d  = kg * 64 + lane * 2;
            const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
            warp_quant64_store_i8(r0[k] * sr * nw.x, r1[k] * sr * nw.y, out_act, ebase, gbase, kg, t, lane);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == uint32_t(T - 1)) {
            d_arr[slot] = 0u;
            *step_ptr = step;
        }
    }
}

static __device__ __forceinline__ void pack8_q6(float4 a, float4 b, float inv, uint32_t& lo4, uint32_t& hi2) {
    uint32_t q0 = uint32_t(max(-31, min(31, __float2int_rn(a.x * inv))) + 32);
    uint32_t q1 = uint32_t(max(-31, min(31, __float2int_rn(a.y * inv))) + 32);
    uint32_t q2 = uint32_t(max(-31, min(31, __float2int_rn(a.z * inv))) + 32);
    uint32_t q3 = uint32_t(max(-31, min(31, __float2int_rn(a.w * inv))) + 32);
    uint32_t q4 = uint32_t(max(-31, min(31, __float2int_rn(b.x * inv))) + 32);
    uint32_t q5 = uint32_t(max(-31, min(31, __float2int_rn(b.y * inv))) + 32);
    uint32_t q6 = uint32_t(max(-31, min(31, __float2int_rn(b.z * inv))) + 32);
    uint32_t q7 = uint32_t(max(-31, min(31, __float2int_rn(b.w * inv))) + 32);
    lo4 = (q0 & 0xFu) | ((q1 & 0xFu) << 4) | ((q2 & 0xFu) << 8) | ((q3 & 0xFu) << 12)
        | ((q4 & 0xFu) << 16) | ((q5 & 0xFu) << 20) | ((q6 & 0xFu) << 24) | ((q7 & 0xFu) << 28);
    hi2 = (q0 >> 4) | ((q1 >> 4) << 2) | ((q2 >> 4) << 4) | ((q3 >> 4) << 6)
        | ((q4 >> 4) << 8) | ((q5 >> 4) << 10) | ((q6 >> 4) << 12) | ((q7 >> 4) << 14);
}

static __device__ __forceinline__ void dequant_q6x8_scaled(float4& a, float4& b, uint32_t lo4, uint32_t hi2, float sc) {
    a.x = __fmul_rn(float(int(((lo4 >>  0) & 0xFu) | (((hi2 >>  0) & 3u) << 4)) - 32), sc);
    a.y = __fmul_rn(float(int(((lo4 >>  4) & 0xFu) | (((hi2 >>  2) & 3u) << 4)) - 32), sc);
    a.z = __fmul_rn(float(int(((lo4 >>  8) & 0xFu) | (((hi2 >>  4) & 3u) << 4)) - 32), sc);
    a.w = __fmul_rn(float(int(((lo4 >> 12) & 0xFu) | (((hi2 >>  6) & 3u) << 4)) - 32), sc);
    b.x = __fmul_rn(float(int(((lo4 >> 16) & 0xFu) | (((hi2 >>  8) & 3u) << 4)) - 32), sc);
    b.y = __fmul_rn(float(int(((lo4 >> 20) & 0xFu) | (((hi2 >> 10) & 3u) << 4)) - 32), sc);
    b.z = __fmul_rn(float(int(((lo4 >> 24) & 0xFu) | (((hi2 >> 12) & 3u) << 4)) - 32), sc);
    b.w = __fmul_rn(float(int(((lo4 >> 28) & 0xFu) | (((hi2 >> 14) & 3u) << 4)) - 32), sc);
}

static __device__ __forceinline__ void add_q6x8_scaled(float4& a, float4& b, uint32_t lo4, uint32_t hi2, float sc) {
    float4 pa, pb;
    dequant_q6x8_scaled(pa, pb, lo4, hi2, sc);
    a = make_float4(__fadd_rn(a.x, pa.x), __fadd_rn(a.y, pa.y), __fadd_rn(a.z, pa.z), __fadd_rn(a.w, pa.w));
    b = make_float4(__fadd_rn(b.x, pb.x), __fadd_rn(b.y, pb.y), __fadd_rn(b.z, pb.z), __fadd_rn(b.w, pb.w));
}

template <bool OUT_F16 = false>
static __global__ void k_glimmer_fused_tok_ar_prn_q6(
    float*       __restrict__ residual,
    const float* __restrict__ delta_in,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    ActI8_G64                 out_act,
    half*        __restrict__ out_f16,
    float*       __restrict__ tap_out,
    int tap_stride,
    int tap_col_off,
    half*        __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ indep_flags, // [kSlots][2][kMaxTreeT]
    uint64_t*    __restrict__ step_ptr,
    uint32_t*    __restrict__ d_arr,
    int rank,
    int T
) {
    constexpr int H    = GlimmerConfig::kEmbd; // 6656
    constexpr int NG64 = H / 64;               // 104

    const int t     = blockIdx.x;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int l4    = lane & 3;
    const int base4 = lane & ~3;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    constexpr size_t kPlane    = 1792ULL;
    constexpr size_t kTokBytes = 6144ULL;
    uint8_t* my_tok = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems) + size_t(t) * kTokBytes;
    const uint8_t* peer_tok = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems) + size_t(t) * kTokBytes;

    uint4*       my_lo_a  = reinterpret_cast<uint4*>(my_tok);
    uint4*       my_lo_b  = reinterpret_cast<uint4*>(my_tok + kPlane);
    uint4*       my_hi_ab = reinterpret_cast<uint4*>(my_tok + kPlane * 2);
    uint4*       my_sc    = reinterpret_cast<uint4*>(my_tok + kPlane * 3);
    const uint4* pr_lo_a  = reinterpret_cast<const uint4*>(peer_tok);
    const uint4* pr_lo_b  = reinterpret_cast<const uint4*>(peer_tok + kPlane);
    const uint4* pr_hi_ab = reinterpret_cast<const uint4*>(peer_tok + kPlane * 2);
    const uint4* pr_sc    = reinterpret_cast<const uint4*>(peer_tok + kPlane * 3);
    const float4* d4_in   = reinterpret_cast<const float4*>(delta_in + size_t(t) * H);

    float4 a[8], b[8];
    uint32_t sc32 = 0u;
    if (tid < NG64) {
        float ama = 0.0f, amb = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[k] = d4_in[16 * tid + k];
            ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a[k].x), fabsf(a[k].y)), fmaxf(fabsf(a[k].z), fabsf(a[k].w))));
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            b[k] = d4_in[16 * tid + 8 + k];
            amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b[k].x), fabsf(b[k].y)), fmaxf(fabsf(b[k].z), fabsf(b[k].w))));
        }
        const float inva = (ama > 0.0f) ? (31.0f / ama) : 0.0f;
        const float invb = (amb > 0.0f) ? (31.0f / amb) : 0.0f;
        uint4 la, lb; uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
        pack8_q6(a[0], a[1], inva, la.x, h0); pack8_q6(a[2], a[3], inva, la.y, h1);
        pack8_q6(a[4], a[5], inva, la.z, h2); pack8_q6(a[6], a[7], inva, la.w, h3);
        pack8_q6(b[0], b[1], invb, lb.x, h4); pack8_q6(b[2], b[3], invb, lb.y, h5);
        pack8_q6(b[4], b[5], invb, lb.z, h6); pack8_q6(b[6], b[7], invb, lb.w, h7);
        my_lo_a[tid]  = la;
        my_lo_b[tid]  = lb;
        my_hi_ab[tid] = make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6 | (h7 << 16));
        half2 h2s = __floats2half2_rn(ama * (1.0f / 31.0f), amb * (1.0f / 31.0f));
        sc32 = *reinterpret_cast<const uint32_t*>(&h2s);
        const float2 lsc = __half22float2(h2s);
        dequant_q6x8_scaled(a[0], a[1], la.x, h0, lsc.x);
        dequant_q6x8_scaled(a[2], a[3], la.y, h1, lsc.x);
        dequant_q6x8_scaled(a[4], a[5], la.z, h2, lsc.x);
        dequant_q6x8_scaled(a[6], a[7], la.w, h3, lsc.x);
        dequant_q6x8_scaled(b[0], b[1], lb.x, h4, lsc.y);
        dequant_q6x8_scaled(b[2], b[3], lb.y, h5, lsc.y);
        dequant_q6x8_scaled(b[4], b[5], lb.z, h6, lsc.y);
        dequant_q6x8_scaled(b[6], b[7], lb.w, h7, lsc.y);
    }
    uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 0);
    uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 1);
    uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 2);
    uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 3);
    if (l4 == 0 && tid < NG64) my_sc[tid >> 2] = make_uint4(s0, s1, s2, s3);

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        q4::st_release_sys_u64(&indep_flags[(slot * 2 + rank) * kMaxTreeT + t].seq, step);
        q4::phb_wait_peer_u64(&indep_flags[(slot * 2 + peer) * kMaxTreeT + t].seq, step, 16);
    }
    __syncthreads();

    __shared__ __align__(16) float s_x[H];
    float ss_d = 0.0f;
    uint4 su4 = (l4 == 0 && tid < NG64) ? __ldcv(pr_sc + (tid >> 2)) : make_uint4(0, 0, 0, 0);
    uint32_t w0 = __shfl_sync(0xFFFFFFFFu, su4.x, base4);
    uint32_t w1 = __shfl_sync(0xFFFFFFFFu, su4.y, base4);
    uint32_t w2 = __shfl_sync(0xFFFFFFFFu, su4.z, base4);
    uint32_t w3 = __shfl_sync(0xFFFFFFFFu, su4.w, base4);
    if (tid < NG64) {
        uint32_t psc32 = (l4 == 0) ? w0 : ((l4 == 1) ? w1 : ((l4 == 2) ? w2 : w3));
        const float2 psc = __half22float2(*reinterpret_cast<const half2*>(&psc32));
        const uint4 la = __ldcv(pr_lo_a  + tid);
        const uint4 lb = __ldcv(pr_lo_b  + tid);
        const uint4 hi = __ldcv(pr_hi_ab + tid);
        add_q6x8_scaled(a[0], a[1], la.x, hi.x & 0xFFFFu, psc.x);
        add_q6x8_scaled(a[2], a[3], la.y, hi.x >> 16,     psc.x);
        add_q6x8_scaled(a[4], a[5], la.z, hi.y & 0xFFFFu, psc.x);
        add_q6x8_scaled(a[6], a[7], la.w, hi.y >> 16,     psc.x);
        add_q6x8_scaled(b[0], b[1], lb.x, hi.z & 0xFFFFu, psc.y);
        add_q6x8_scaled(b[2], b[3], lb.y, hi.z >> 16,     psc.y);
        add_q6x8_scaled(b[4], b[5], lb.z, hi.w & 0xFFFFu, psc.y);
        add_q6x8_scaled(b[6], b[7], lb.w, hi.w >> 16,     psc.y);
        float4* sx4 = reinterpret_cast<float4*>(s_x);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sx4[16 * tid + k] = a[k];
            ss_d = fmaf(a[k].x, a[k].x, fmaf(a[k].y, a[k].y, fmaf(a[k].z, a[k].z, fmaf(a[k].w, a[k].w, ss_d))));
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sx4[16 * tid + 8 + k] = b[k];
            ss_d = fmaf(b[k].x, b[k].x, fmaf(b[k].y, b[k].y, fmaf(b[k].z, b[k].z, fmaf(b[k].w, b[k].w, ss_d))));
        }
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float* rt = residual + size_t(t) * H;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + tap_col_off) : nullptr;
    float r0[13], r1[13];
    float ss_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 dv = *reinterpret_cast<const float2*>(s_x + d);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + d);
        const float2 rv = *reinterpret_cast<const float2*>(rt + d);
        const float nv0 = rv.x + dv.x * sd * pw.x;
        const float nv1 = rv.y + dv.y * sd * pw.y;
        *reinterpret_cast<float2*>(rt + d) = make_float2(nv0, nv1);
        if (tp) *reinterpret_cast<float2*>(tp + d) = make_float2(nv0, nv1);
        r0[k] = nv0; r1[k] = nv1;
        ss_r = fmaf(nv0, nv0, fmaf(nv1, nv1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;
    const size_t ebase = size_t(t) * H;
    if constexpr (OUT_F16) {
        (void)out_act;
        #pragma unroll
        for (int k = 0; k < 13; ++k) {
            const int kg = wid + k * 8;
            const int d  = kg * 64 + lane * 2;
            const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
            *reinterpret_cast<half2*>(out_f16 + ebase + d) =
                __floats2half2_rn(r0[k] * sr * nw.x, r1[k] * sr * nw.y);
        }
    } else {
        (void)out_f16;
        const size_t gbase = size_t(t) * NG64;
        #pragma unroll
        for (int k = 0; k < 13; ++k) {
            const int kg = wid + k * 8;
            const int d  = kg * 64 + lane * 2;
            const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
            warp_quant64_store_i8(r0[k] * sr * nw.x, r1[k] * sr * nw.y, out_act, ebase, gbase, kg, t, lane);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == uint32_t(T - 1)) {
            d_arr[slot] = 0u;
            *step_ptr = step;
        }
    }
}

// Per-16 Q6_0 Token-Owned Fused AR + PostNorm + Res + Tap + PreNorm -> ActI8_G64 or FP16 (0.875 B/elem!)
// Half the group size of Per-32 Q6_0 (same 16-elem outlier isolation as Q8_0!), 22.2% less PCIe than Q8_0,
// 100% 16-byte uint4 coalesced PCIe bursts (lo=3328 B, hi=1664 B, sc=832 B -> kTokBytes=6144 B).
template <bool OUT_F16 = false>
static __global__ void k_glimmer_fused_tok_ar_prn_q6_g16(
    float*       __restrict__ residual,
    const float* __restrict__ delta_in,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    ActI8_G64                 out_act,
    half*        __restrict__ out_f16,
    float*       __restrict__ tap_out,
    int tap_stride,
    int tap_col_off,
    half*        __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ indep_flags,
    uint64_t*    __restrict__ step_ptr,
    uint32_t*    __restrict__ d_arr,
    int rank,
    int T
) {
    constexpr int H    = GlimmerConfig::kEmbd; // 6656
    constexpr int NG16 = H / 16;               // 416 = 52 * 8
    constexpr int NG64 = H / 64;               // 104

    const int t     = blockIdx.x;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int l2    = lane & 1, base2 = lane & ~1;
    const int l4    = lane & 3, base4 = lane & ~3;
    const int l8    = lane & 7, base8 = lane & ~7;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    constexpr size_t kHiOff    = 3328ULL; // 416 * 8 B (256-aligned)
    constexpr size_t kScOff    = 5120ULL; // 3328 + align256(1664)
    constexpr size_t kTokBytes = 6144ULL; // 5120 + align256(832)

    uint8_t* my_tok = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems) + size_t(t) * kTokBytes;
    const uint8_t* peer_tok = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems) + size_t(t) * kTokBytes;

    uint4*       my_lo_u4 = reinterpret_cast<uint4*>(my_tok);
    uint4*       my_hi_u4 = reinterpret_cast<uint4*>(my_tok + kHiOff);
    uint4*       my_sc_u4 = reinterpret_cast<uint4*>(my_tok + kScOff);
    const uint4* pr_lo_u4 = reinterpret_cast<const uint4*>(peer_tok);
    const uint4* pr_hi_u4 = reinterpret_cast<const uint4*>(peer_tok + kHiOff);
    const uint4* pr_sc_u4 = reinterpret_cast<const uint4*>(peer_tok + kScOff);
    const float4* d4_in   = reinterpret_cast<const float4*>(delta_in + size_t(t) * H);

    float4 loc0[2], loc1[2], loc2[2], loc3[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 256 + tid;
        uint32_t lo0 = 0u, lo1 = 0u, hi32 = 0u, sc16 = 0u;
        if (g < NG16) {
            loc0[it] = d4_in[4 * g + 0]; loc1[it] = d4_in[4 * g + 1];
            loc2[it] = d4_in[4 * g + 2]; loc3[it] = d4_in[4 * g + 3];
            float amax = fmaxf(fmaxf(fabsf(loc0[it].x), fabsf(loc0[it].y)), fmaxf(fabsf(loc0[it].z), fabsf(loc0[it].w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(loc1[it].x), fabsf(loc1[it].y)), fmaxf(fabsf(loc1[it].z), fabsf(loc1[it].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(loc2[it].x), fabsf(loc2[it].y)), fmaxf(fabsf(loc2[it].z), fabsf(loc2[it].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(loc3[it].x), fabsf(loc3[it].y)), fmaxf(fabsf(loc3[it].z), fabsf(loc3[it].w))));
            const float inv = (amax > 0.0f) ? (31.0f / amax) : 0.0f;
            uint32_t h0, h1;
            pack8_q6(loc0[it], loc1[it], inv, lo0, h0);
            pack8_q6(loc2[it], loc3[it], inv, lo1, h1);
            hi32 = h0 | (h1 << 16);
            sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 31.0f))));
            const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
            dequant_q6x8_scaled(loc0[it], loc1[it], lo0, h0, lsc);
            dequant_q6x8_scaled(loc2[it], loc3[it], lo1, h1, lsc);
        }
        uint32_t lo0_b = __shfl_sync(0xFFFFFFFFu, lo0, base2 + 1);
        uint32_t lo1_b = __shfl_sync(0xFFFFFFFFu, lo1, base2 + 1);
        if (l2 == 0 && g < NG16) {
            my_lo_u4[g >> 1] = make_uint4(lo0, lo1, lo0_b, lo1_b);
        }
        uint32_t h_0 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 0);
        uint32_t h_1 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 1);
        uint32_t h_2 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 2);
        uint32_t h_3 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 3);
        if (l4 == 0 && g < NG16) {
            my_hi_u4[g >> 2] = make_uint4(h_0, h_1, h_2, h_3);
        }
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0 && g < NG16) {
            my_sc_u4[g >> 3] = make_uint4(s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        q4::st_release_sys_u64(&indep_flags[(slot * 2 + rank) * kMaxTreeT + t].seq, step);
        q4::phb_wait_peer_u64(&indep_flags[(slot * 2 + peer) * kMaxTreeT + t].seq, step, 16);
    }
    __syncthreads();

    __shared__ __align__(16) float s_x[H];
    float ss_d = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 256 + tid;
        uint4 lu4 = (l2 == 0 && g < NG16) ? __ldcv(pr_lo_u4 + (g >> 1)) : make_uint4(0, 0, 0, 0);
        uint32_t lx = __shfl_sync(0xFFFFFFFFu, lu4.x, base2);
        uint32_t ly = __shfl_sync(0xFFFFFFFFu, lu4.y, base2);
        uint32_t lz = __shfl_sync(0xFFFFFFFFu, lu4.z, base2);
        uint32_t lw = __shfl_sync(0xFFFFFFFFu, lu4.w, base2);

        uint4 hu4 = (l4 == 0 && g < NG16) ? __ldcv(pr_hi_u4 + (g >> 2)) : make_uint4(0, 0, 0, 0);
        uint32_t hx = __shfl_sync(0xFFFFFFFFu, hu4.x, base4);
        uint32_t hy = __shfl_sync(0xFFFFFFFFu, hu4.y, base4);
        uint32_t hz = __shfl_sync(0xFFFFFFFFu, hu4.z, base4);
        uint32_t hw = __shfl_sync(0xFFFFFFFFu, hu4.w, base4);

        uint4 su4 = (l8 == 0 && g < NG16) ? __ldcv(pr_sc_u4 + (g >> 3)) : make_uint4(0, 0, 0, 0);
        uint32_t sx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t sy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t sz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t sw = __shfl_sync(0xFFFFFFFFu, su4.w, base8);

        if (g < NG16) {
            const uint32_t plo0 = (l2 == 0) ? lx : lz;
            const uint32_t plo1 = (l2 == 0) ? ly : lw;
            const uint32_t phi  = (l4 == 0) ? hx : ((l4 == 1) ? hy : ((l4 == 2) ? hz : hw));
            const uint32_t spair = (l8 < 2) ? sx : ((l8 < 4) ? sy : ((l8 < 6) ? sz : sw));
            const uint16_t sc16 = uint16_t((l8 & 1) ? (spair >> 16) : (spair & 0xFFFFu));
            const float psc = __half2float(__ushort_as_half(sc16));

            float4 a0 = loc0[it], a1 = loc1[it], a2 = loc2[it], a3 = loc3[it];
            add_q6x8_scaled(a0, a1, plo0, phi & 0xFFFFu, psc);
            add_q6x8_scaled(a2, a3, plo1, phi >> 16,     psc);
            ss_d = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss_d))));
            ss_d = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss_d))));
            ss_d = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, ss_d))));
            ss_d = fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, fmaf(a3.z, a3.z, fmaf(a3.w, a3.w, ss_d))));
            float4* sx4 = reinterpret_cast<float4*>(s_x);
            sx4[4 * g + 0] = a0; sx4[4 * g + 1] = a1;
            sx4[4 * g + 2] = a2; sx4[4 * g + 3] = a3;
        }
    }
    ss_d = q4::warp_sum(ss_d);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss_d;
    __syncthreads();
    __shared__ float inv_d;
    if (tid == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        inv_d = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kPostNormEps);
    }
    __syncthreads();
    const float sd = inv_d;

    float* rt = residual + size_t(t) * H;
    float* tp = tap_out ? (tap_out + size_t(t) * size_t(tap_stride) + tap_col_off) : nullptr;
    float r0[13], r1[13];
    float ss_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const float2 dv = *reinterpret_cast<const float2*>(s_x + d);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + d);
        const float2 rv = *reinterpret_cast<const float2*>(rt + d);
        const float nv0 = rv.x + dv.x * sd * pw.x;
        const float nv1 = rv.y + dv.y * sd * pw.y;
        *reinterpret_cast<float2*>(rt + d) = make_float2(nv0, nv1);
        if (tp) *reinterpret_cast<float2*>(tp + d) = make_float2(nv0, nv1);
        r0[k] = nv0; r1[k] = nv1;
        ss_r = fmaf(nv0, nv0, fmaf(nv1, nv1, ss_r));
    }
    ss_r = q4::warp_sum(ss_r);
    if (lane == 0) sm[wid] = ss_r;
    __syncthreads();
    __shared__ float inv_r;
    if (tid == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        inv_r = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float sr = inv_r;
    const size_t ebase = size_t(t) * H;
    if constexpr (OUT_F16) {
        (void)out_act;
        #pragma unroll
        for (int k = 0; k < 13; ++k) {
            const int kg = wid + k * 8;
            const int d  = kg * 64 + lane * 2;
            const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
            *reinterpret_cast<half2*>(out_f16 + ebase + d) =
                __floats2half2_rn(r0[k] * sr * nw.x, r1[k] * sr * nw.y);
        }
    } else {
        (void)out_f16;
        const size_t gbase = size_t(t) * NG64;
        #pragma unroll
        for (int k = 0; k < 13; ++k) {
            const int kg = wid + k * 8;
            const int d  = kg * 64 + lane * 2;
            const float2 nw = *reinterpret_cast<const float2*>(next_pre_w + d);
            warp_quant64_store_i8(r0[k] * sr * nw.x, r1[k] * sr * nw.y, out_act, ebase, gbase, kg, t, lane);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == uint32_t(T - 1)) {
            d_arr[slot] = 0u;
            *step_ptr = step;
        }
    }
}

// =============================================================================
// 6h. Pipelined Copy-Engine DMA Prefill AllReduce Pack / Unpack Kernels
// =============================================================================
// Used for TP=2 prefill over PCIe PHB without NVLink: dedicated hardware Copy
// Engines (D2H + H2D) achieve true full-duplex transfer and run concurrently
// with SM compute in Causal Microbatch Ping-Pong.
// Arithmetic is bit-identical to k_glimmer_phb_allreduce_indep_q8 (Q8),
// k_glimmer_phb_allreduce_mcta_q6 (Q6 per-32), and k_glimmer_fused_tok_ar_prn_q6_g16 (Q6 per-16).

// Q8 per-16 stage pack: 18 bytes/group = [qs: n_g*16 B | sc: n_g*2 B], n_g mult of 8.
static __global__ void k_glimmer_q8_pack_stage(
    float*   __restrict__ buf,
    uint8_t* __restrict__ dst_blob,
    int g_lo,
    int n_g
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l8    = lane & 7;
    const int base8 = lane & ~7;

    float4* buf4  = reinterpret_cast<float4*>(buf);
    uint4*  qs_u4 = reinterpret_cast<uint4*>(dst_blob);
    uint4*  sc_u4 = reinterpret_cast<uint4*>(dst_blob + size_t(n_g) * 16ULL);

    for (int i0 = blockIdx.x * 256; i0 < n_g; i0 += gridDim.x * 256) {
        const int i = i0 + tid;
        uint32_t sc16 = 0u;
        if (i < n_g) {
            const int g = g_lo + i;
            const float4 f0 = buf4[4 * g + 0], f1 = buf4[4 * g + 1];
            const float4 f2 = buf4[4 * g + 2], f3 = buf4[4 * g + 3];
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint4 q4;
            q4.x = pack4_i8_from_f4(f0, inv);
            q4.y = pack4_i8_from_f4(f1, inv);
            q4.z = pack4_i8_from_f4(f2, inv);
            q4.w = pack4_i8_from_f4(f3, inv);
            qs_u4[i] = q4;
            sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 127.0f))));
            const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
            buf4[4 * g + 0] = dequant_i8x4_scaled(q4.x, lsc);
            buf4[4 * g + 1] = dequant_i8x4_scaled(q4.y, lsc);
            buf4[4 * g + 2] = dequant_i8x4_scaled(q4.z, lsc);
            buf4[4 * g + 3] = dequant_i8x4_scaled(q4.w, lsc);
        }
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0 && i < n_g) {
            sc_u4[i >> 3] = make_uint4(
                s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
}

static __global__ void k_glimmer_q8_unpack_add_stage(
    float*         __restrict__ buf,
    const uint8_t* __restrict__ src_blob,
    int g_lo,
    int n_g
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l8    = lane & 7;
    const int base8 = lane & ~7;

    float4*      buf4  = reinterpret_cast<float4*>(buf);
    const uint4* qs_u4 = reinterpret_cast<const uint4*>(src_blob);
    const uint4* sc_u4 = reinterpret_cast<const uint4*>(src_blob + size_t(n_g) * 16ULL);

    for (int i0 = blockIdx.x * 256; i0 < n_g; i0 += gridDim.x * 256) {
        const int i = i0 + tid;
        uint4 su4 = (l8 == 0 && i < n_g) ? sc_u4[i >> 3] : make_uint4(0, 0, 0, 0);
        uint32_t wx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t wy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t wz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t ww = __shfl_sync(0xFFFFFFFFu, su4.w, base8);
        if (i < n_g) {
            const int g = g_lo + i;
            uint32_t pair = (l8 < 2) ? wx : ((l8 < 4) ? wy : ((l8 < 6) ? wz : ww));
            uint16_t sc16 = uint16_t((l8 & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            const float psc = __half2float(__ushort_as_half(sc16));
            const uint4 pq = qs_u4[i];
            buf4[4 * g + 0] = add_i8x4_scaled(buf4[4 * g + 0], pq.x, psc);
            buf4[4 * g + 1] = add_i8x4_scaled(buf4[4 * g + 1], pq.y, psc);
            buf4[4 * g + 2] = add_i8x4_scaled(buf4[4 * g + 2], pq.z, psc);
            buf4[4 * g + 3] = add_i8x4_scaled(buf4[4 * g + 3], pq.w, psc);
        }
    }
}

// Q6 per-32 stage pack: 52 bytes/64-elem group = [lo_a | lo_b | hi | sc], n_g64 mult of 4.
static __global__ void k_glimmer_q6_g32_pack_stage(
    float*   __restrict__ buf,
    uint8_t* __restrict__ dst_blob,
    int g64_lo,
    int n_g64
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l4    = lane & 3;
    const int base4 = lane & ~3;

    float4* buf4 = reinterpret_cast<float4*>(buf);
    const size_t plane = size_t(n_g64) * 16ULL;
    uint4* lo_a = reinterpret_cast<uint4*>(dst_blob);
    uint4* lo_b = reinterpret_cast<uint4*>(dst_blob + plane);
    uint4* hi_p = reinterpret_cast<uint4*>(dst_blob + plane * 2);
    uint4* sc_p = reinterpret_cast<uint4*>(dst_blob + plane * 3);

    for (int i0 = blockIdx.x * 256; i0 < n_g64; i0 += gridDim.x * 256) {
        const int i = i0 + tid;
        uint32_t sc32 = 0u;
        if (i < n_g64) {
            const int g = g64_lo + i;
            float4 a[8], b[8];
            float ama = 0.0f, amb = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[k] = buf4[16 * g + k];
                ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a[k].x), fabsf(a[k].y)), fmaxf(fabsf(a[k].z), fabsf(a[k].w))));
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                b[k] = buf4[16 * g + 8 + k];
                amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b[k].x), fabsf(b[k].y)), fmaxf(fabsf(b[k].z), fabsf(b[k].w))));
            }
            const float inva = (ama > 0.0f) ? (31.0f / ama) : 0.0f;
            const float invb = (amb > 0.0f) ? (31.0f / amb) : 0.0f;
            uint4 la, lb; uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            pack8_q6(a[0], a[1], inva, la.x, h0); pack8_q6(a[2], a[3], inva, la.y, h1);
            pack8_q6(a[4], a[5], inva, la.z, h2); pack8_q6(a[6], a[7], inva, la.w, h3);
            pack8_q6(b[0], b[1], invb, lb.x, h4); pack8_q6(b[2], b[3], invb, lb.y, h5);
            pack8_q6(b[4], b[5], invb, lb.z, h6); pack8_q6(b[6], b[7], invb, lb.w, h7);
            lo_a[i] = la;
            lo_b[i] = lb;
            hi_p[i] = make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6 | (h7 << 16));
            half2 h2s = __floats2half2_rn(ama * (1.0f / 31.0f), amb * (1.0f / 31.0f));
            sc32 = *reinterpret_cast<const uint32_t*>(&h2s);
            const float2 lsc = __half22float2(h2s);
            dequant_q6x8_scaled(a[0], a[1], la.x, h0, lsc.x);
            dequant_q6x8_scaled(a[2], a[3], la.y, h1, lsc.x);
            dequant_q6x8_scaled(a[4], a[5], la.z, h2, lsc.x);
            dequant_q6x8_scaled(a[6], a[7], la.w, h3, lsc.x);
            dequant_q6x8_scaled(b[0], b[1], lb.x, h4, lsc.y);
            dequant_q6x8_scaled(b[2], b[3], lb.y, h5, lsc.y);
            dequant_q6x8_scaled(b[4], b[5], lb.z, h6, lsc.y);
            dequant_q6x8_scaled(b[6], b[7], lb.w, h7, lsc.y);
            #pragma unroll
            for (int k = 0; k < 8; ++k) buf4[16 * g + k] = a[k];
            #pragma unroll
            for (int k = 0; k < 8; ++k) buf4[16 * g + 8 + k] = b[k];
        }
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 3);
        if (l4 == 0 && i < n_g64) sc_p[i >> 2] = make_uint4(s0, s1, s2, s3);
    }
}

static __global__ void k_glimmer_q6_g32_unpack_add_stage(
    float*         __restrict__ buf,
    const uint8_t* __restrict__ src_blob,
    int g64_lo,
    int n_g64
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l4    = lane & 3;
    const int base4 = lane & ~3;

    float4* buf4 = reinterpret_cast<float4*>(buf);
    const size_t plane = size_t(n_g64) * 16ULL;
    const uint4* pr_lo_a  = reinterpret_cast<const uint4*>(src_blob);
    const uint4* pr_lo_b  = reinterpret_cast<const uint4*>(src_blob + plane);
    const uint4* pr_hi_ab = reinterpret_cast<const uint4*>(src_blob + plane * 2);
    const uint4* pr_sc    = reinterpret_cast<const uint4*>(src_blob + plane * 3);

    for (int i0 = blockIdx.x * 256; i0 < n_g64; i0 += gridDim.x * 256) {
        const int i = i0 + tid;
        uint4 su4 = (l4 == 0 && i < n_g64) ? pr_sc[i >> 2] : make_uint4(0, 0, 0, 0);
        uint32_t w0 = __shfl_sync(0xFFFFFFFFu, su4.x, base4);
        uint32_t w1 = __shfl_sync(0xFFFFFFFFu, su4.y, base4);
        uint32_t w2 = __shfl_sync(0xFFFFFFFFu, su4.z, base4);
        uint32_t w3 = __shfl_sync(0xFFFFFFFFu, su4.w, base4);
        if (i < n_g64) {
            const int g = g64_lo + i;
            uint32_t sc32 = (l4 == 0) ? w0 : ((l4 == 1) ? w1 : ((l4 == 2) ? w2 : w3));
            const float2 psc = __half22float2(*reinterpret_cast<const half2*>(&sc32));
            const uint4 la = pr_lo_a[i];
            const uint4 lb = pr_lo_b[i];
            const uint4 hi = pr_hi_ab[i];
            float4 a0 = buf4[16 * g + 0], a1 = buf4[16 * g + 1]; add_q6x8_scaled(a0, a1, la.x, hi.x & 0xFFFFu, psc.x);
            buf4[16 * g + 0] = a0; buf4[16 * g + 1] = a1;
            float4 a2 = buf4[16 * g + 2], a3 = buf4[16 * g + 3]; add_q6x8_scaled(a2, a3, la.y, hi.x >> 16,     psc.x);
            buf4[16 * g + 2] = a2; buf4[16 * g + 3] = a3;
            float4 a4 = buf4[16 * g + 4], a5 = buf4[16 * g + 5]; add_q6x8_scaled(a4, a5, la.z, hi.y & 0xFFFFu, psc.x);
            buf4[16 * g + 4] = a4; buf4[16 * g + 5] = a5;
            float4 a6 = buf4[16 * g + 6], a7 = buf4[16 * g + 7]; add_q6x8_scaled(a6, a7, la.w, hi.y >> 16,     psc.x);
            buf4[16 * g + 6] = a6; buf4[16 * g + 7] = a7;

            float4 b0 = buf4[16 * g + 8],  b1 = buf4[16 * g + 9];  add_q6x8_scaled(b0, b1, lb.x, hi.z & 0xFFFFu, psc.y);
            buf4[16 * g + 8]  = b0; buf4[16 * g + 9]  = b1;
            float4 b2 = buf4[16 * g + 10], b3 = buf4[16 * g + 11]; add_q6x8_scaled(b2, b3, lb.y, hi.z >> 16,     psc.y);
            buf4[16 * g + 10] = b2; buf4[16 * g + 11] = b3;
            float4 b4 = buf4[16 * g + 12], b5 = buf4[16 * g + 13]; add_q6x8_scaled(b4, b5, lb.z, hi.w & 0xFFFFu, psc.y);
            buf4[16 * g + 12] = b4; buf4[16 * g + 13] = b5;
            float4 b6 = buf4[16 * g + 14], b7 = buf4[16 * g + 15]; add_q6x8_scaled(b6, b7, lb.w, hi.w >> 16,     psc.y);
            buf4[16 * g + 14] = b6; buf4[16 * g + 15] = b7;
        }
    }
}

// Q6 per-16 stage pack: 14 bytes/16-elem group = [lo: 8*n_g | hi: 4*n_g | sc: 2*n_g], n_g mult of 8.
static __global__ void k_glimmer_q6_g16_pack_stage(
    float*   __restrict__ buf,
    uint8_t* __restrict__ dst_blob,
    int g_lo,
    int n_g
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l2 = lane & 1, base2 = lane & ~1;
    const int l4 = lane & 3, base4 = lane & ~3;
    const int l8 = lane & 7, base8 = lane & ~7;

    float4* buf4  = reinterpret_cast<float4*>(buf);
    uint4*  lo_u4 = reinterpret_cast<uint4*>(dst_blob);
    uint4*  hi_u4 = reinterpret_cast<uint4*>(dst_blob + size_t(n_g) * 8ULL);
    uint4*  sc_u4 = reinterpret_cast<uint4*>(dst_blob + size_t(n_g) * 12ULL);

    for (int i0 = blockIdx.x * 256; i0 < n_g; i0 += gridDim.x * 256) {
        const int i = i0 + tid;
        uint32_t lo0 = 0u, lo1 = 0u, hi32 = 0u, sc16 = 0u;
        if (i < n_g) {
            const int g = g_lo + i;
            float4 f0 = buf4[4 * g + 0], f1 = buf4[4 * g + 1];
            float4 f2 = buf4[4 * g + 2], f3 = buf4[4 * g + 3];
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
            const float inv = (amax > 0.0f) ? (31.0f / amax) : 0.0f;
            uint32_t h0, h1;
            pack8_q6(f0, f1, inv, lo0, h0);
            pack8_q6(f2, f3, inv, lo1, h1);
            hi32 = h0 | (h1 << 16);
            sc16 = uint32_t(__half_as_ushort(__float2half(amax * (1.0f / 31.0f))));
            const float lsc = __half2float(__ushort_as_half(uint16_t(sc16)));
            dequant_q6x8_scaled(f0, f1, lo0, h0, lsc);
            dequant_q6x8_scaled(f2, f3, lo1, h1, lsc);
            buf4[4 * g + 0] = f0; buf4[4 * g + 1] = f1;
            buf4[4 * g + 2] = f2; buf4[4 * g + 3] = f3;
        }
        uint32_t lo0_b = __shfl_sync(0xFFFFFFFFu, lo0, base2 + 1);
        uint32_t lo1_b = __shfl_sync(0xFFFFFFFFu, lo1, base2 + 1);
        if (l2 == 0 && i < n_g) lo_u4[i >> 1] = make_uint4(lo0, lo1, lo0_b, lo1_b);
        uint32_t h_0 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 0);
        uint32_t h_1 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 1);
        uint32_t h_2 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 2);
        uint32_t h_3 = __shfl_sync(0xFFFFFFFFu, hi32, base4 + 3);
        if (l4 == 0 && i < n_g) hi_u4[i >> 2] = make_uint4(h_0, h_1, h_2, h_3);
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 3);
        uint32_t s4 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 4);
        uint32_t s5 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 5);
        uint32_t s6 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 6);
        uint32_t s7 = __shfl_sync(0xFFFFFFFFu, sc16, base8 + 7);
        if (l8 == 0 && i < n_g) {
            sc_u4[i >> 3] = make_uint4(s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
        }
    }
}

static __global__ void k_glimmer_q6_g16_unpack_add_stage(
    float*         __restrict__ buf,
    const uint8_t* __restrict__ src_blob,
    int g_lo,
    int n_g
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l2 = lane & 1, base2 = lane & ~1;
    const int l4 = lane & 3, base4 = lane & ~3;
    const int l8 = lane & 7, base8 = lane & ~7;

    float4*      buf4  = reinterpret_cast<float4*>(buf);
    const uint4* lo_u4 = reinterpret_cast<const uint4*>(src_blob);
    const uint4* hi_u4 = reinterpret_cast<const uint4*>(src_blob + size_t(n_g) * 8ULL);
    const uint4* sc_u4 = reinterpret_cast<const uint4*>(src_blob + size_t(n_g) * 12ULL);

    for (int i0 = blockIdx.x * 256; i0 < n_g; i0 += gridDim.x * 256) {
        const int i = i0 + tid;
        uint4 lu4 = (l2 == 0 && i < n_g) ? lo_u4[i >> 1] : make_uint4(0, 0, 0, 0);
        uint32_t lx = __shfl_sync(0xFFFFFFFFu, lu4.x, base2);
        uint32_t ly = __shfl_sync(0xFFFFFFFFu, lu4.y, base2);
        uint32_t lz = __shfl_sync(0xFFFFFFFFu, lu4.z, base2);
        uint32_t lw = __shfl_sync(0xFFFFFFFFu, lu4.w, base2);
        uint4 hu4 = (l4 == 0 && i < n_g) ? hi_u4[i >> 2] : make_uint4(0, 0, 0, 0);
        uint32_t hx = __shfl_sync(0xFFFFFFFFu, hu4.x, base4);
        uint32_t hy = __shfl_sync(0xFFFFFFFFu, hu4.y, base4);
        uint32_t hz = __shfl_sync(0xFFFFFFFFu, hu4.z, base4);
        uint32_t hw = __shfl_sync(0xFFFFFFFFu, hu4.w, base4);
        uint4 su4 = (l8 == 0 && i < n_g) ? sc_u4[i >> 3] : make_uint4(0, 0, 0, 0);
        uint32_t sx = __shfl_sync(0xFFFFFFFFu, su4.x, base8);
        uint32_t sy = __shfl_sync(0xFFFFFFFFu, su4.y, base8);
        uint32_t sz = __shfl_sync(0xFFFFFFFFu, su4.z, base8);
        uint32_t sw = __shfl_sync(0xFFFFFFFFu, su4.w, base8);
        if (i < n_g) {
            const int g = g_lo + i;
            const uint32_t plo0 = (l2 == 0) ? lx : lz;
            const uint32_t plo1 = (l2 == 0) ? ly : lw;
            const uint32_t phi  = (l4 == 0) ? hx : ((l4 == 1) ? hy : ((l4 == 2) ? hz : hw));
            const uint32_t spair = (l8 < 2) ? sx : ((l8 < 4) ? sy : ((l8 < 6) ? sz : sw));
            const uint16_t sc16 = uint16_t((l8 & 1) ? (spair >> 16) : (spair & 0xFFFFu));
            const float psc = __half2float(__ushort_as_half(sc16));
            float4 a0 = buf4[4 * g + 0], a1 = buf4[4 * g + 1];
            float4 a2 = buf4[4 * g + 2], a3 = buf4[4 * g + 3];
            add_q6x8_scaled(a0, a1, plo0, phi & 0xFFFFu, psc);
            add_q6x8_scaled(a2, a3, plo1, phi >> 16, psc);
            buf4[4 * g + 0] = a0; buf4[4 * g + 1] = a1;
            buf4[4 * g + 2] = a2; buf4[4 * g + 3] = a3;
        }
    }
}

// =============================================================================
// Fused 4-Warp No-SplitK MLP Gate+Up+SiLU -> DIRECT ActI8_G64 (TP=2 T<=16 win!)
// Eliminates d_mlp_mid VRAM round-trip & 52+5 quantize_f16_to_i8_g64 launches.
// =============================================================================
template <int NTILES>
static __global__ __launch_bounds__(128, 6) void k_mlp_gu_silu_i8_4w_nosk(
    const MatU4S8_MMA W_gate,
    const MatU4S8_MMA W_up,
    const ActI8_G64   X,
    ActI8_G64         Y,
    int T
) {
    const int kg_out = blockIdx.x;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int gid    = lane >> 2;
    const int tid4   = lane & 3;
    const int mt     = kg_out * 4 + wid;

    const int N      = W_gate.rows;
    const int K      = W_gate.cols;
    const int n_kg64 = K >> 6;
    const uint4* wg_base = W_gate.w_u4 + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* sg_base = reinterpret_cast<const half2*>(W_gate.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;
    const uint4* wu_base = W_up.w_u4   + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* su_base = reinterpret_cast<const half2*>(W_up.scales)   + size_t(mt) * size_t(n_kg64) * 8ULL;

    const int8_t* xq_ptr[NTILES];
    bool          xq_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        xq_ok[ni]  = (tok < T);
        xq_ptr[ni] = xq_ok[ni] ? (X.q + size_t(tok) * size_t(K) + tid4 * 4) : X.q;
    }

    float g0[NTILES], g1[NTILES], g2[NTILES], g3[NTILES];
    float u0[NTILES], u1[NTILES], u2[NTILES], u3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        g0[ni] = g1[ni] = g2[ni] = g3[ni] = 0.0f;
        u0[ni] = u1[ni] = u2[ni] = u3[ni] = 0.0f;
    }

    for (int kg = 0; kg < n_kg64; ++kg) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kg) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kg) * 32ULL + lane);
        const float2 sg = __half22float2(__ldg(sg_base + size_t(kg) * 8ULL + gid));
        const float2 su = __half22float2(__ldg(su_base + size_t(kg) * 8ULL + gid));

        const uint32_t ga0_0 = wg4.x & 0x0F0F0F0Fu, ga1_0 = (wg4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ga2_0 = wg4.y & 0x0F0F0F0Fu, ga3_0 = (wg4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ga0_1 = wg4.z & 0x0F0F0F0Fu, ga1_1 = (wg4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ga2_1 = wg4.w & 0x0F0F0F0Fu, ga3_1 = (wg4.w >> 4) & 0x0F0F0F0Fu;

        const uint32_t ua0_0 = wu4.x & 0x0F0F0F0Fu, ua1_0 = (wu4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ua2_0 = wu4.y & 0x0F0F0F0Fu, ua3_0 = (wu4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ua0_1 = wu4.z & 0x0F0F0F0Fu, ua1_1 = (wu4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ua2_1 = wu4.w & 0x0F0F0F0Fu, ua3_1 = (wu4.w >> 4) & 0x0F0F0F0Fu;

        const int koff = kg * 64;
        const float2* xm_kg = X.meta + size_t(kg) * ActI8_G64::kMetaMaxT;

        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            uint32_t xb0_0 = 0u, xb1_0 = 0u, xb0_1 = 0u, xb1_1 = 0u;
            if (xq_ok[ni]) {
                const int8_t* xp = xq_ptr[ni] + koff;
                xb0_0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 0));
                xb1_0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 16));
                xb0_1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 32));
                xb1_1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 48));
            }
            const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
            const float xs0 = m01.x, b80 = m01.y, xs1 = m01.z, b81 = m01.w;

            int32_t c0, c1, c2, c3;
            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ga0_0, ga1_0, ga2_0, ga3_0, xb0_0, xb1_0);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ga0_1, ga1_1, ga2_1, ga3_1, xb0_1, xb1_1);
            g0[ni] = fmaf(float(c0) - b80, sg.x * xs0, g0[ni]);
            g1[ni] = fmaf(float(c1) - b81, sg.x * xs1, g1[ni]);
            g2[ni] = fmaf(float(c2) - b80, sg.y * xs0, g2[ni]);
            g3[ni] = fmaf(float(c3) - b81, sg.y * xs1, g3[ni]);

            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ua0_0, ua1_0, ua2_0, ua3_0, xb0_0, xb1_0);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ua0_1, ua1_1, ua2_1, ua3_1, xb0_1, xb1_1);
            u0[ni] = fmaf(float(c0) - b80, su.x * xs0, u0[ni]);
            u1[ni] = fmaf(float(c1) - b81, su.x * xs1, u1[ni]);
            u2[ni] = fmaf(float(c2) - b80, su.y * xs0, u2[ni]);
            u3[ni] = fmaf(float(c3) - b81, su.y * xs1, u3[ni]);
        }
    }

    __shared__ float s_y[NTILES * 8][64];
    const float so_g = W_gate.s_out;
    const float so_u = W_up.s_out;
    auto silu_mul = [](float g, float u) -> float { return (g / (1.0f + expf(-g))) * u; };
    const int r_lo = wid * 16 + gid;
    const int r_hi = r_lo + 8;
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        s_y[c0    ][r_lo] = silu_mul(g0[ni] * so_g, u0[ni] * so_u);
        s_y[c0 + 1][r_lo] = silu_mul(g1[ni] * so_g, u1[ni] * so_u);
        s_y[c0    ][r_hi] = silu_mul(g2[ni] * so_g, u2[ni] * so_u);
        s_y[c0 + 1][r_hi] = silu_mul(g3[ni] * so_g, u3[ni] * so_u);
    }
    __syncthreads();

    const int n_groups = N >> 6;
    for (int t = wid; t < T; t += 4) {
        const float v0 = s_y[t][lane * 2 + 0];
        const float v1 = s_y[t][lane * 2 + 1];
        warp_quant64_store_i8(v0, v1, Y, size_t(t) * size_t(N), size_t(t) * size_t(n_groups), kg_out, t, lane);
    }
}

// Fused 4-Warp No-SplitK MLP Gate+Up+SiLU reading K-tile-packed x_qpk -> DIRECT K-tile-packed y_qpk!
// Eliminates 52 quantize_f16_to_i8_g64 launches, 50 MB d_mlp_mid DRAM round-trip, and 8-way X scatter at T=8/16/24!
template <int NTILES>
static __global__ __launch_bounds__(128, 4) void k_mlp_gu_silu_i8_4w_nosk_kpk(
    const MatU4S8_MMA W_gate,
    const MatU4S8_MMA W_up,
    const uint4*  __restrict__ x_qpk,
    const float2* __restrict__ x_meta,
    uint4*        __restrict__ y_qpk,
    float2*       __restrict__ y_meta,
    int T
) {
    const int kg_out = blockIdx.x;
    const int tid    = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid    = lane >> 2, tid4 = lane & 3;
    const int mt     = kg_out * 4 + wid;
    const int K      = W_gate.cols;
    const int n_kg64 = K >> 6;
    const uint4* wg_base = W_gate.w_u4 + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* sg_base = reinterpret_cast<const half2*>(W_gate.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;
    const uint4* wu_base = W_up.w_u4   + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* su_base = reinterpret_cast<const half2*>(W_up.scales)   + size_t(mt) * size_t(n_kg64) * 8ULL;

    float g0[NTILES], g1[NTILES], g2[NTILES], g3[NTILES];
    float u0[NTILES], u1[NTILES], u2[NTILES], u3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        g0[ni] = g1[ni] = g2[ni] = g3[ni] = 0.0f;
        u0[ni] = u1[ni] = u2[ni] = u3[ni] = 0.0f;
    }

    for (int kg = 0; kg < n_kg64; ++kg) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kg) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kg) * 32ULL + lane);
        const float2 sg = __half22float2(__ldg(sg_base + size_t(kg) * 8ULL + gid));
        const float2 su = __half22float2(__ldg(su_base + size_t(kg) * 8ULL + gid));

        const uint32_t ga0_0 = wg4.x & 0x0F0F0F0Fu, ga1_0 = (wg4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ga2_0 = wg4.y & 0x0F0F0F0Fu, ga3_0 = (wg4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ga0_1 = wg4.z & 0x0F0F0F0Fu, ga1_1 = (wg4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ga2_1 = wg4.w & 0x0F0F0F0Fu, ga3_1 = (wg4.w >> 4) & 0x0F0F0F0Fu;

        const uint32_t ua0_0 = wu4.x & 0x0F0F0F0Fu, ua1_0 = (wu4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ua2_0 = wu4.y & 0x0F0F0F0Fu, ua3_0 = (wu4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ua0_1 = wu4.z & 0x0F0F0F0Fu, ua1_1 = (wu4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ua2_1 = wu4.w & 0x0F0F0F0Fu, ua3_1 = (wu4.w >> 4) & 0x0F0F0F0Fu;

        const uint4*  xpk_kg = x_qpk  + size_t(kg) * size_t(NTILES) * 32ULL + lane;
        const float2* xm_kg  = x_meta + size_t(kg) * ActI8_G64::kMetaMaxT;

        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            const uint4  xb  = __ldg(xpk_kg + size_t(ni) * 32ULL);
            const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
            const float xs0 = m01.x, b80 = m01.y, xs1 = m01.z, b81 = m01.w;

            int32_t c0, c1, c2, c3;
            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ga0_0, ga1_0, ga2_0, ga3_0, xb.x, xb.y);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ga0_1, ga1_1, ga2_1, ga3_1, xb.z, xb.w);
            g0[ni] = fmaf(float(c0) - b80, sg.x * xs0, g0[ni]);
            g1[ni] = fmaf(float(c1) - b81, sg.x * xs1, g1[ni]);
            g2[ni] = fmaf(float(c2) - b80, sg.y * xs0, g2[ni]);
            g3[ni] = fmaf(float(c3) - b81, sg.y * xs1, g3[ni]);

            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ua0_0, ua1_0, ua2_0, ua3_0, xb.x, xb.y);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ua0_1, ua1_1, ua2_1, ua3_1, xb.z, xb.w);
            u0[ni] = fmaf(float(c0) - b80, su.x * xs0, u0[ni]);
            u1[ni] = fmaf(float(c1) - b81, su.x * xs1, u1[ni]);
            u2[ni] = fmaf(float(c2) - b80, su.y * xs0, u2[ni]);
            u3[ni] = fmaf(float(c3) - b81, su.y * xs1, u3[ni]);
        }
    }

    __shared__ float s_y[NTILES * 8][64];
    const float so_g = W_gate.s_out, so_u = W_up.s_out;
    auto silu_mul = [](float g, float u) -> float { return (g / (1.0f + expf(-g))) * u; };
    const int r_lo = wid * 16 + gid, r_hi = r_lo + 8;
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        s_y[c0    ][r_lo] = silu_mul(g0[ni] * so_g, u0[ni] * so_u);
        s_y[c0 + 1][r_lo] = silu_mul(g1[ni] * so_g, u1[ni] * so_u);
        s_y[c0    ][r_hi] = silu_mul(g2[ni] * so_g, u2[ni] * so_u);
        s_y[c0 + 1][r_hi] = silu_mul(g3[ni] * so_g, u3[ni] * so_u);
    }
    __syncthreads();

    __shared__ int8_t s_q[NTILES * 8][64];
    for (int t = wid; t < NTILES * 8; t += 4) {
        if (t < T) {
            const float v0 = __half2float(__float2half(s_y[t][lane * 2 + 0]));
            const float v1 = __half2float(__float2half(s_y[t][lane * 2 + 1]));
            float amax = fmaxf(fabsf(v0), fabsf(v1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc  = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
            s_q[t][lane * 2 + 0] = int8_t(q0);
            s_q[t][lane * 2 + 1] = int8_t(q1);
            int sum = q0 + q1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) {
                y_meta[size_t(kg_out) * ActI8_G64::kMetaMaxT + size_t(t)] =
                    make_float2(__half2float(__float2half(sc)), float(sum * 8));
            }
        } else {
            s_q[t][lane * 2 + 0] = 0;
            s_q[t][lane * 2 + 1] = 0;
            if (lane == 0) {
                y_meta[size_t(kg_out) * ActI8_G64::kMetaMaxT + size_t(t)] = make_float2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();
    if (wid < NTILES) {
        const int tok = wid * 8 + gid;
        const int8_t* sq = s_q[tok] + tid4 * 4;
        uint4 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(sq + 0);
        pk.y = *reinterpret_cast<const uint32_t*>(sq + 16);
        pk.z = *reinterpret_cast<const uint32_t*>(sq + 32);
        pk.w = *reinterpret_cast<const uint32_t*>(sq + 48);
        y_qpk[(size_t(kg_out) * size_t(NTILES) + size_t(wid)) * 32ULL + lane] = pk;
    }
}

// Fused 4-Warp 3-Bit MSE MLP Gate+Up+SiLU -> Direct K-tile-packed ActI8_G64 (ZERO d_mlp_mid DRAM traffic!)
template <int NTILES>
static __global__ __launch_bounds__(128, 4) void k_mlp_gu_silu_u3_4w_nosk_kpk(
    const MatU3S8_MMA W_gate,
    const MatU3S8_MMA W_up,
    const uint4*  __restrict__ x_qpk,
    const float2* __restrict__ x_meta,
    uint4*        __restrict__ y_qpk,
    float2*       __restrict__ y_meta,
    int T
) {
    const int kg_out  = blockIdx.x;
    const int tid     = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid     = lane >> 2, tid4 = lane & 3;
    const int mt      = kg_out * 4 + wid;
    const int K       = W_gate.cols;
    const int n_kg64  = K >> 6;
    const int n_kg128 = K >> 7;
    const uint4* glo_b = W_gate.w_lo2 + size_t(mt) * size_t(n_kg128) * 32ULL;
    const uint2* ghi_b = W_gate.w_hi1 + size_t(mt) * size_t(n_kg128) * 32ULL;
    const half2* sg_b  = reinterpret_cast<const half2*>(W_gate.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;
    const uint4* ulo_b = W_up.w_lo2   + size_t(mt) * size_t(n_kg128) * 32ULL;
    const uint2* uhi_b = W_up.w_hi1   + size_t(mt) * size_t(n_kg128) * 32ULL;
    const half2* su_b  = reinterpret_cast<const half2*>(W_up.scales)   + size_t(mt) * size_t(n_kg64) * 8ULL;

    float g0[NTILES], g1[NTILES], g2[NTILES], g3[NTILES];
    float u0[NTILES], u1[NTILES], u2[NTILES], u3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        g0[ni] = g1[ni] = g2[ni] = g3[ni] = 0.0f;
        u0[ni] = u1[ni] = u2[ni] = u3[ni] = 0.0f;
    }

    for (int k2 = 0; k2 < n_kg128; ++k2) {
        const uint4 glo = __ldcs(glo_b + size_t(k2) * 32ULL + lane);
        const uint2 ghi = __ldcs(ghi_b + size_t(k2) * 32ULL + lane);
        const uint4 ulo = __ldcs(ulo_b + size_t(k2) * 32ULL + lane);
        const uint2 uhi = __ldcs(uhi_b + size_t(k2) * 32ULL + lane);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kg = k2 * 2 + sub;
            const uint32_t glx = (sub == 0) ? glo.x : glo.z, gly = (sub == 0) ? glo.y : glo.w, ghz = (sub == 0) ? ghi.x : ghi.y;
            const uint32_t ulx = (sub == 0) ? ulo.x : ulo.z, uly = (sub == 0) ? ulo.y : ulo.w, uhz = (sub == 0) ? uhi.x : uhi.y;
            const uint32_t ga0_0 = ((glx >> 0) & 0x03030303u) | ((ghz << 2) & 0x04040404u);
            const uint32_t ga1_0 = ((glx >> 2) & 0x03030303u) | ((ghz << 1) & 0x04040404u);
            const uint32_t ga2_0 = ((glx >> 4) & 0x03030303u) | ((ghz >> 0) & 0x04040404u);
            const uint32_t ga3_0 = ((glx >> 6) & 0x03030303u) | ((ghz >> 1) & 0x04040404u);
            const uint32_t ga0_1 = ((gly >> 0) & 0x03030303u) | ((ghz >> 2) & 0x04040404u);
            const uint32_t ga1_1 = ((gly >> 2) & 0x03030303u) | ((ghz >> 3) & 0x04040404u);
            const uint32_t ga2_1 = ((gly >> 4) & 0x03030303u) | ((ghz >> 4) & 0x04040404u);
            const uint32_t ga3_1 = ((gly >> 6) & 0x03030303u) | ((ghz >> 5) & 0x04040404u);

            const uint32_t ua0_0 = ((ulx >> 0) & 0x03030303u) | ((uhz << 2) & 0x04040404u);
            const uint32_t ua1_0 = ((ulx >> 2) & 0x03030303u) | ((uhz << 1) & 0x04040404u);
            const uint32_t ua2_0 = ((ulx >> 4) & 0x03030303u) | ((uhz >> 0) & 0x04040404u);
            const uint32_t ua3_0 = ((ulx >> 6) & 0x03030303u) | ((uhz >> 1) & 0x04040404u);
            const uint32_t ua0_1 = ((uly >> 0) & 0x03030303u) | ((uhz >> 2) & 0x04040404u);
            const uint32_t ua1_1 = ((uly >> 2) & 0x03030303u) | ((uhz >> 3) & 0x04040404u);
            const uint32_t ua2_1 = ((uly >> 4) & 0x03030303u) | ((uhz >> 4) & 0x04040404u);
            const uint32_t ua3_1 = ((uly >> 6) & 0x03030303u) | ((uhz >> 5) & 0x04040404u);

            const float2 sg = __half22float2(__ldg(sg_b + size_t(kg) * 8ULL + gid));
            const float2 su = __half22float2(__ldg(su_b + size_t(kg) * 8ULL + gid));
            const uint4*  xpk_kg = x_qpk  + size_t(kg) * size_t(NTILES) * 32ULL + lane;
            const float2* xm_kg  = x_meta + size_t(kg) * ActI8_G64::kMetaMaxT;

            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint4  xb  = __ldg(xpk_kg + size_t(ni) * 32ULL);
                const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
                const float xs0 = m01.x, b35_0 = m01.y * 0.4375f;
                const float xs1 = m01.z, b35_1 = m01.w * 0.4375f;
                int32_t c0, c1, c2, c3;
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ga0_0, ga1_0, ga2_0, ga3_0, xb.x, xb.y);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ga0_1, ga1_1, ga2_1, ga3_1, xb.z, xb.w);
                g0[ni] = fmaf(float(c0) - b35_0, sg.x * xs0, g0[ni]);
                g1[ni] = fmaf(float(c1) - b35_1, sg.x * xs1, g1[ni]);
                g2[ni] = fmaf(float(c2) - b35_0, sg.y * xs0, g2[ni]);
                g3[ni] = fmaf(float(c3) - b35_1, sg.y * xs1, g3[ni]);

                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ua0_0, ua1_0, ua2_0, ua3_0, xb.x, xb.y);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ua0_1, ua1_1, ua2_1, ua3_1, xb.z, xb.w);
                u0[ni] = fmaf(float(c0) - b35_0, su.x * xs0, u0[ni]);
                u1[ni] = fmaf(float(c1) - b35_1, su.x * xs1, u1[ni]);
                u2[ni] = fmaf(float(c2) - b35_0, su.y * xs0, u2[ni]);
                u3[ni] = fmaf(float(c3) - b35_1, su.y * xs1, u3[ni]);
            }
        }
    }

    __shared__ float s_y[NTILES * 8][64];
    const float so_g = W_gate.s_out, so_u = W_up.s_out;
    auto silu_mul = [](float g, float u) -> float { return (g / (1.0f + expf(-g))) * u; };
    const int r_lo = wid * 16 + gid, r_hi = r_lo + 8;
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        s_y[c0    ][r_lo] = silu_mul(g0[ni] * so_g, u0[ni] * so_u);
        s_y[c0 + 1][r_lo] = silu_mul(g1[ni] * so_g, u1[ni] * so_u);
        s_y[c0    ][r_hi] = silu_mul(g2[ni] * so_g, u2[ni] * so_u);
        s_y[c0 + 1][r_hi] = silu_mul(g3[ni] * so_g, u3[ni] * so_u);
    }
    __syncthreads();

    __shared__ int8_t s_q[NTILES * 8][64];
    for (int t = wid; t < NTILES * 8; t += 4) {
        if (t < T) {
            const float v0 = __half2float(__float2half(s_y[t][lane * 2 + 0]));
            const float v1 = __half2float(__float2half(s_y[t][lane * 2 + 1]));
            float amax = fmaxf(fabsf(v0), fabsf(v1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc  = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
            s_q[t][lane * 2 + 0] = int8_t(q0);
            s_q[t][lane * 2 + 1] = int8_t(q1);
            int sum = q0 + q1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) {
                y_meta[size_t(kg_out) * ActI8_G64::kMetaMaxT + size_t(t)] =
                    make_float2(__half2float(__float2half(sc)), float(sum * 8));
            }
        } else {
            s_q[t][lane * 2 + 0] = 0;
            s_q[t][lane * 2 + 1] = 0;
            if (lane == 0) {
                y_meta[size_t(kg_out) * ActI8_G64::kMetaMaxT + size_t(t)] = make_float2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();
    if (wid < NTILES) {
        const int tok = wid * 8 + gid;
        const int8_t* sq = s_q[tok] + tid4 * 4;
        uint4 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(sq + 0);
        pk.y = *reinterpret_cast<const uint32_t*>(sq + 16);
        pk.z = *reinterpret_cast<const uint32_t*>(sq + 32);
        pk.w = *reinterpret_cast<const uint32_t*>(sq + 48);
        y_qpk[(size_t(kg_out) * size_t(NTILES) + size_t(wid)) * 32ULL + lane] = pk;
    }
}

inline void launch_mlp_gate_up_silu_to_i8_g64(
    const MatU4S8_MMA& W_gate,
    const MatU4S8_MMA& W_up,
    const ActI8_G64&   X,
    half*              mid_f16,
    const ActI8_G64&   Y_act,
    int                T,
    cudaStream_t       stream
) {
    if (T >= 2 && T <= 16 && W_gate.rows <= 10240 && (W_gate.rows & 63) == 0) {
        if (T <= 8) k_mlp_gu_silu_i8_4w_nosk<1><<<W_gate.rows / 64, 128, 0, stream>>>(W_gate, W_up, X, Y_act, T);
        else        k_mlp_gu_silu_i8_4w_nosk<2><<<W_gate.rows / 64, 128, 0, stream>>>(W_gate, W_up, X, Y_act, T);
        return;
    }
    launch_mlp_gate_up_silu_u4s8_mma(W_gate, W_up, X, mid_f16, T, stream);
    quantize_f16_to_i8_g64(mid_f16, Y_act, T, W_gate.rows, stream);
}

// Launch: <<<4, 256>>> (Per-16 symmetric Q4_0, 2 groups = 32 floats/thread -> 1 uint4 qs,
// 4 threads pack 8 half scales -> 1 uint4 sc! 0.625 B/elem, count_f32 multiple of 128!)
static __global__ void k_glimmer_phb_allreduce_mcta_q4(
    float* __restrict__ buf,
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    uint32_t* __restrict__ d_arr,
    uint64_t* __restrict__ d_peer_done,
    int rank,
    int count_f32
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l4    = lane & 3;
    const int base4 = lane & ~3;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int n_grp32 = count_f32 >> 5; // 6656/32 = 208 = 52 * 4 (always multiple of 4!)
    const size_t qs_bytes = (size_t(n_grp32) * 16ULL + 255ULL) & ~255ULL;

    uint8_t* my_base = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint8_t* peer_base = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    uint4*       my_qs_u4   = reinterpret_cast<uint4*>(my_base);
    uint4*       my_sc_u4   = reinterpret_cast<uint4*>(my_base + qs_bytes);
    const uint4* peer_qs_u4 = reinterpret_cast<const uint4*>(peer_base);
    const uint4* peer_sc_u4 = reinterpret_cast<const uint4*>(peer_base + qs_bytes);
    float4*      buf4       = reinterpret_cast<float4*>(buf);

    for (int g0 = blockIdx.x * 256; g0 < n_grp32; g0 += 1024) {
        const int g = g0 + tid;
        uint32_t sc32 = 0u;
        if (g < n_grp32) {
            const float4 a0 = buf4[8 * g + 0], a1 = buf4[8 * g + 1];
            const float4 a2 = buf4[8 * g + 2], a3 = buf4[8 * g + 3];
            float ama = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w)));
            ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
            ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
            ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a3.x), fabsf(a3.y)), fmaxf(fabsf(a3.z), fabsf(a3.w))));
            const float inva = (ama > 0.0f) ? (7.0f / ama) : 0.0f;

            const float4 b0 = buf4[8 * g + 4], b1 = buf4[8 * g + 5];
            const float4 b2 = buf4[8 * g + 6], b3 = buf4[8 * g + 7];
            float amb = fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w)));
            amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
            amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b2.z), fabsf(b2.w))));
            amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b3.x), fabsf(b3.y)), fmaxf(fabsf(b3.z), fabsf(b3.w))));
            const float invb = (amb > 0.0f) ? (7.0f / amb) : 0.0f;

            uint4 q4;
            q4.x = pack8_q4_from_2f4(a0, a1, inva);
            q4.y = pack8_q4_from_2f4(a2, a3, inva);
            q4.z = pack8_q4_from_2f4(b0, b1, invb);
            q4.w = pack8_q4_from_2f4(b2, b3, invb);
            my_qs_u4[g] = q4;

            half2 h2 = __floats2half2_rn(ama * (1.0f / 7.0f), amb * (1.0f / 7.0f));
            sc32 = *reinterpret_cast<const uint32_t*>(&h2);
            const float2 lsc = __half22float2(h2);
            float4 da0, da1, da2, da3, db0, db1, db2, db3;
            dequant_q4x8_scaled(da0, da1, q4.x, lsc.x);
            dequant_q4x8_scaled(da2, da3, q4.y, lsc.x);
            dequant_q4x8_scaled(db0, db1, q4.z, lsc.y);
            dequant_q4x8_scaled(db2, db3, q4.w, lsc.y);
            buf4[8 * g + 0] = da0; buf4[8 * g + 1] = da1;
            buf4[8 * g + 2] = da2; buf4[8 * g + 3] = da3;
            buf4[8 * g + 4] = db0; buf4[8 * g + 5] = db1;
            buf4[8 * g + 6] = db2; buf4[8 * g + 7] = db3;
        }

        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 3);
        if (l4 == 0 && g < n_grp32) {
            my_sc_u4[g >> 2] = make_uint4(s0, s1, s2, s3);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == 3u) {
            d_arr[slot] = 0u;
            *step_ptr = step;
            q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
            q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
            st_release_gpu_u64(&d_peer_done[slot], step);
        } else {
            while (ld_acquire_gpu_u64(&d_peer_done[slot]) < step) {
                __nanosleep(16);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();

    for (int g0 = blockIdx.x * 256; g0 < n_grp32; g0 += 1024) {
        const int g = g0 + tid;
        uint4 su4 = (l4 == 0 && g < n_grp32) ? __ldcv(peer_sc_u4 + (g >> 2)) : make_uint4(0, 0, 0, 0);
        uint32_t w0 = __shfl_sync(0xFFFFFFFFu, su4.x, base4);
        uint32_t w1 = __shfl_sync(0xFFFFFFFFu, su4.y, base4);
        uint32_t w2 = __shfl_sync(0xFFFFFFFFu, su4.z, base4);
        uint32_t w3 = __shfl_sync(0xFFFFFFFFu, su4.w, base4);
        if (g < n_grp32) {
            uint32_t sc32 = (l4 == 0) ? w0 : ((l4 == 1) ? w1 : ((l4 == 2) ? w2 : w3));
            const float2 psc = __half22float2(*reinterpret_cast<const half2*>(&sc32));

            const uint4 pq = __ldcv(peer_qs_u4 + g);
            float4 a0 = buf4[8 * g + 0], a1 = buf4[8 * g + 1];
            float4 a2 = buf4[8 * g + 2], a3 = buf4[8 * g + 3];
            add_q4x8_scaled(a0, a1, pq.x, psc.x);
            add_q4x8_scaled(a2, a3, pq.y, psc.x);
            buf4[8 * g + 0] = a0; buf4[8 * g + 1] = a1;
            buf4[8 * g + 2] = a2; buf4[8 * g + 3] = a3;

            float4 b0 = buf4[8 * g + 4], b1 = buf4[8 * g + 5];
            float4 b2 = buf4[8 * g + 6], b3 = buf4[8 * g + 7];
            add_q4x8_scaled(b0, b1, pq.z, psc.y);
            add_q4x8_scaled(b2, b3, pq.w, psc.y);
            buf4[8 * g + 4] = b0; buf4[8 * g + 5] = b1;
            buf4[8 * g + 6] = b2; buf4[8 * g + 7] = b3;
        }
    }
}

// =============================================================================
// 6d. 4-CTA Bitplane Q6_0 (0.8125 B/elem, 63 levels) & Q5_0 (0.6875 B/elem, 31 levels)
// =============================================================================
// (pack8_q6 and add_q6x8_scaled are defined above k_glimmer_fused_tok_ar_prn_q6.)

// Launch: <<<4, 256>>> (Per-32 Q6_0, 64 floats/thread -> 3 coalesced uint4 arrays + 1/4 uint4 scales = 0.8125 B/elem!)
static __global__ void k_glimmer_phb_allreduce_mcta_q6(
    float* __restrict__ buf,
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    uint32_t* __restrict__ d_arr,
    uint64_t* __restrict__ d_peer_done,
    int rank,
    int count_f32
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l4    = lane & 3;
    const int base4 = lane & ~3;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int n_grp64 = count_f32 >> 6; // 6656/64 = 104 = 26 * 4 (always multiple of 4!)
    const size_t plane_bytes = (size_t(n_grp64) * 16ULL + 255ULL) & ~255ULL;

    uint8_t* my_base = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint8_t* peer_base = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    uint4*       my_lo_a  = reinterpret_cast<uint4*>(my_base);
    uint4*       my_lo_b  = reinterpret_cast<uint4*>(my_base + plane_bytes);
    uint4*       my_hi_ab = reinterpret_cast<uint4*>(my_base + plane_bytes * 2);
    uint4*       my_sc    = reinterpret_cast<uint4*>(my_base + plane_bytes * 3);
    const uint4* pr_lo_a  = reinterpret_cast<const uint4*>(peer_base);
    const uint4* pr_lo_b  = reinterpret_cast<const uint4*>(peer_base + plane_bytes);
    const uint4* pr_hi_ab = reinterpret_cast<const uint4*>(peer_base + plane_bytes * 2);
    const uint4* pr_sc    = reinterpret_cast<const uint4*>(peer_base + plane_bytes * 3);
    float4*      buf4     = reinterpret_cast<float4*>(buf);

    for (int g0 = blockIdx.x * 256; g0 < n_grp64; g0 += 1024) {
        const int g = g0 + tid;
        uint32_t sc32 = 0u;
        if (g < n_grp64) {
            float4 a[8], b[8];
            float ama = 0.0f, amb = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[k] = buf4[16 * g + k];
                ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a[k].x), fabsf(a[k].y)), fmaxf(fabsf(a[k].z), fabsf(a[k].w))));
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                b[k] = buf4[16 * g + 8 + k];
                amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b[k].x), fabsf(b[k].y)), fmaxf(fabsf(b[k].z), fabsf(b[k].w))));
            }
            const float inva = (ama > 0.0f) ? (31.0f / ama) : 0.0f;
            const float invb = (amb > 0.0f) ? (31.0f / amb) : 0.0f;
            uint4 la, lb, hi;
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            pack8_q6(a[0], a[1], inva, la.x, h0); pack8_q6(a[2], a[3], inva, la.y, h1);
            pack8_q6(a[4], a[5], inva, la.z, h2); pack8_q6(a[6], a[7], inva, la.w, h3);
            pack8_q6(b[0], b[1], invb, lb.x, h4); pack8_q6(b[2], b[3], invb, lb.y, h5);
            pack8_q6(b[4], b[5], invb, lb.z, h6); pack8_q6(b[6], b[7], invb, lb.w, h7);
            hi = make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6 | (h7 << 16));
            my_lo_a[g]  = la;
            my_lo_b[g]  = lb;
            my_hi_ab[g] = hi;
            half2 h2s = __floats2half2_rn(ama * (1.0f / 31.0f), amb * (1.0f / 31.0f));
            sc32 = *reinterpret_cast<const uint32_t*>(&h2s);
            const float2 lsc = __half22float2(h2s);
            dequant_q6x8_scaled(a[0], a[1], la.x, h0, lsc.x);
            dequant_q6x8_scaled(a[2], a[3], la.y, h1, lsc.x);
            dequant_q6x8_scaled(a[4], a[5], la.z, h2, lsc.x);
            dequant_q6x8_scaled(a[6], a[7], la.w, h3, lsc.x);
            dequant_q6x8_scaled(b[0], b[1], lb.x, h4, lsc.y);
            dequant_q6x8_scaled(b[2], b[3], lb.y, h5, lsc.y);
            dequant_q6x8_scaled(b[4], b[5], lb.z, h6, lsc.y);
            dequant_q6x8_scaled(b[6], b[7], lb.w, h7, lsc.y);
            #pragma unroll
            for (int k = 0; k < 8; ++k) buf4[16 * g + k] = a[k];
            #pragma unroll
            for (int k = 0; k < 8; ++k) buf4[16 * g + 8 + k] = b[k];
        }
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 3);
        if (l4 == 0 && g < n_grp64) my_sc[g >> 2] = make_uint4(s0, s1, s2, s3);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == 3u) {
            d_arr[slot] = 0u;
            *step_ptr = step;
            q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
            q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
            st_release_gpu_u64(&d_peer_done[slot], step);
        } else {
            while (ld_acquire_gpu_u64(&d_peer_done[slot]) < step) {
                __nanosleep(16);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();

    for (int g0 = blockIdx.x * 256; g0 < n_grp64; g0 += 1024) {
        const int g = g0 + tid;
        uint4 su4 = (l4 == 0 && g < n_grp64) ? __ldcv(pr_sc + (g >> 2)) : make_uint4(0, 0, 0, 0);
        uint32_t w0 = __shfl_sync(0xFFFFFFFFu, su4.x, base4);
        uint32_t w1 = __shfl_sync(0xFFFFFFFFu, su4.y, base4);
        uint32_t w2 = __shfl_sync(0xFFFFFFFFu, su4.z, base4);
        uint32_t w3 = __shfl_sync(0xFFFFFFFFu, su4.w, base4);
        if (g < n_grp64) {
            uint32_t sc32 = (l4 == 0) ? w0 : ((l4 == 1) ? w1 : ((l4 == 2) ? w2 : w3));
            const float2 psc = __half22float2(*reinterpret_cast<const half2*>(&sc32));
            const uint4 la = __ldcv(pr_lo_a  + g);
            const uint4 lb = __ldcv(pr_lo_b  + g);
            const uint4 hi = __ldcv(pr_hi_ab + g);
            float4 a0 = buf4[16 * g + 0], a1 = buf4[16 * g + 1]; add_q6x8_scaled(a0, a1, la.x, hi.x & 0xFFFFu, psc.x);
            buf4[16 * g + 0] = a0; buf4[16 * g + 1] = a1;
            float4 a2 = buf4[16 * g + 2], a3 = buf4[16 * g + 3]; add_q6x8_scaled(a2, a3, la.y, hi.x >> 16,     psc.x);
            buf4[16 * g + 2] = a2; buf4[16 * g + 3] = a3;
            float4 a4 = buf4[16 * g + 4], a5 = buf4[16 * g + 5]; add_q6x8_scaled(a4, a5, la.z, hi.y & 0xFFFFu, psc.x);
            buf4[16 * g + 4] = a4; buf4[16 * g + 5] = a5;
            float4 a6 = buf4[16 * g + 6], a7 = buf4[16 * g + 7]; add_q6x8_scaled(a6, a7, la.w, hi.y >> 16,     psc.x);
            buf4[16 * g + 6] = a6; buf4[16 * g + 7] = a7;

            float4 b0 = buf4[16 * g + 8],  b1 = buf4[16 * g + 9];  add_q6x8_scaled(b0, b1, lb.x, hi.z & 0xFFFFu, psc.y);
            buf4[16 * g + 8]  = b0; buf4[16 * g + 9]  = b1;
            float4 b2 = buf4[16 * g + 10], b3 = buf4[16 * g + 11]; add_q6x8_scaled(b2, b3, lb.y, hi.z >> 16,     psc.y);
            buf4[16 * g + 10] = b2; buf4[16 * g + 11] = b3;
            float4 b4 = buf4[16 * g + 12], b5 = buf4[16 * g + 13]; add_q6x8_scaled(b4, b5, lb.z, hi.w & 0xFFFFu, psc.y);
            buf4[16 * g + 12] = b4; buf4[16 * g + 13] = b5;
            float4 b6 = buf4[16 * g + 14], b7 = buf4[16 * g + 15]; add_q6x8_scaled(b6, b7, lb.w, hi.w >> 16,     psc.y);
            buf4[16 * g + 14] = b6; buf4[16 * g + 15] = b7;
        }
    }
}

__device__ __forceinline__ void pack8_q5(float4 a, float4 b, float inv, uint32_t& lo4, uint32_t& hi1) {
    uint32_t q0 = uint32_t(max(-15, min(15, __float2int_rn(a.x * inv))) + 16);
    uint32_t q1 = uint32_t(max(-15, min(15, __float2int_rn(a.y * inv))) + 16);
    uint32_t q2 = uint32_t(max(-15, min(15, __float2int_rn(a.z * inv))) + 16);
    uint32_t q3 = uint32_t(max(-15, min(15, __float2int_rn(a.w * inv))) + 16);
    uint32_t q4 = uint32_t(max(-15, min(15, __float2int_rn(b.x * inv))) + 16);
    uint32_t q5 = uint32_t(max(-15, min(15, __float2int_rn(b.y * inv))) + 16);
    uint32_t q6 = uint32_t(max(-15, min(15, __float2int_rn(b.z * inv))) + 16);
    uint32_t q7 = uint32_t(max(-15, min(15, __float2int_rn(b.w * inv))) + 16);
    lo4 = (q0 & 0xFu) | ((q1 & 0xFu) << 4) | ((q2 & 0xFu) << 8) | ((q3 & 0xFu) << 12)
        | ((q4 & 0xFu) << 16) | ((q5 & 0xFu) << 20) | ((q6 & 0xFu) << 24) | ((q7 & 0xFu) << 28);
    hi1 = (q0 >> 4) | ((q1 >> 4) << 1) | ((q2 >> 4) << 2) | ((q3 >> 4) << 3)
        | ((q4 >> 4) << 4) | ((q5 >> 4) << 5) | ((q6 >> 4) << 6) | ((q7 >> 4) << 7);
}

__device__ __forceinline__ void dequant_q5x8_scaled(float4& a, float4& b, uint32_t lo4, uint32_t hi1, float sc) {
    a.x = __fmul_rn(float(int(((lo4 >>  0) & 0xFu) | (((hi1 >> 0) & 1u) << 4)) - 16), sc);
    a.y = __fmul_rn(float(int(((lo4 >>  4) & 0xFu) | (((hi1 >> 1) & 1u) << 4)) - 16), sc);
    a.z = __fmul_rn(float(int(((lo4 >>  8) & 0xFu) | (((hi1 >> 2) & 1u) << 4)) - 16), sc);
    a.w = __fmul_rn(float(int(((lo4 >> 12) & 0xFu) | (((hi1 >> 3) & 1u) << 4)) - 16), sc);
    b.x = __fmul_rn(float(int(((lo4 >> 16) & 0xFu) | (((hi1 >> 4) & 1u) << 4)) - 16), sc);
    b.y = __fmul_rn(float(int(((lo4 >> 20) & 0xFu) | (((hi1 >> 5) & 1u) << 4)) - 16), sc);
    b.z = __fmul_rn(float(int(((lo4 >> 24) & 0xFu) | (((hi1 >> 6) & 1u) << 4)) - 16), sc);
    b.w = __fmul_rn(float(int(((lo4 >> 28) & 0xFu) | (((hi1 >> 7) & 1u) << 4)) - 16), sc);
}

__device__ __forceinline__ void add_q5x8_scaled(float4& a, float4& b, uint32_t lo4, uint32_t hi1, float sc) {
    float4 pa, pb;
    dequant_q5x8_scaled(pa, pb, lo4, hi1, sc);
    a = make_float4(__fadd_rn(a.x, pa.x), __fadd_rn(a.y, pa.y), __fadd_rn(a.z, pa.z), __fadd_rn(a.w, pa.w));
    b = make_float4(__fadd_rn(b.x, pb.x), __fadd_rn(b.y, pb.y), __fadd_rn(b.z, pb.z), __fadd_rn(b.w, pb.w));
}

// Launch: <<<4, 256>>> (Per-32 Q5_0, 64 floats/thread -> 2.5 uint4 qs + 0.25 uint4 scales = 0.6875 B/elem!)
static __global__ void k_glimmer_phb_allreduce_mcta_q5(
    float* __restrict__ buf,
    half*  __restrict__ mapped_buf,
    q4::PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint64_t* __restrict__ step_ptr,
    uint32_t* __restrict__ d_arr,
    uint64_t* __restrict__ d_peer_done,
    int rank,
    int count_f32
) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int l2    = lane & 1;
    const int base2 = lane & ~1;
    const int l4    = lane & 3;
    const int base4 = lane & ~3;

    __shared__ uint64_t s_step;
    if (tid == 0) s_step = *step_ptr + 1;
    __syncthreads();
    const uint64_t step = s_step;
    const int slot = int(step % q4::PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int n_grp64 = count_f32 >> 6; // always multiple of 4!
    const size_t plane16 = (size_t(n_grp64) * 16ULL + 255ULL) & ~255ULL;
    const size_t plane8  = (size_t(n_grp64) * 8ULL  + 255ULL) & ~255ULL;

    uint8_t* my_base = reinterpret_cast<uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + rank) * q4::PhbAllReduce2::kMaxElems);
    const uint8_t* peer_base = reinterpret_cast<const uint8_t*>(
        mapped_buf + (size_t(slot) * 2 + peer) * q4::PhbAllReduce2::kMaxElems);

    uint4*       my_lo_a  = reinterpret_cast<uint4*>(my_base);
    uint4*       my_lo_b  = reinterpret_cast<uint4*>(my_base + plane16);
    uint4*       my_hi_ab = reinterpret_cast<uint4*>(my_base + plane16 * 2);
    uint4*       my_sc    = reinterpret_cast<uint4*>(my_base + plane16 * 2 + plane8);
    const uint4* pr_lo_a  = reinterpret_cast<const uint4*>(peer_base);
    const uint4* pr_lo_b  = reinterpret_cast<const uint4*>(peer_base + plane16);
    const uint4* pr_hi_ab = reinterpret_cast<const uint4*>(peer_base + plane16 * 2);
    const uint4* pr_sc    = reinterpret_cast<const uint4*>(peer_base + plane16 * 2 + plane8);
    float4*      buf4     = reinterpret_cast<float4*>(buf);

    for (int g0 = blockIdx.x * 256; g0 < n_grp64; g0 += 1024) {
        const int g = g0 + tid;
        uint32_t sc32 = 0u, h_lo = 0u, h_hi = 0u;
        if (g < n_grp64) {
            float4 a[8], b[8];
            float ama = 0.0f, amb = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[k] = buf4[16 * g + k];
                ama = fmaxf(ama, fmaxf(fmaxf(fabsf(a[k].x), fabsf(a[k].y)), fmaxf(fabsf(a[k].z), fabsf(a[k].w))));
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                b[k] = buf4[16 * g + 8 + k];
                amb = fmaxf(amb, fmaxf(fmaxf(fabsf(b[k].x), fabsf(b[k].y)), fmaxf(fabsf(b[k].z), fabsf(b[k].w))));
            }
            const float inva = (ama > 0.0f) ? (15.0f / ama) : 0.0f;
            const float invb = (amb > 0.0f) ? (15.0f / amb) : 0.0f;
            uint4 la, lb;
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            pack8_q5(a[0], a[1], inva, la.x, h0); pack8_q5(a[2], a[3], inva, la.y, h1);
            pack8_q5(a[4], a[5], inva, la.z, h2); pack8_q5(a[6], a[7], inva, la.w, h3);
            pack8_q5(b[0], b[1], invb, lb.x, h4); pack8_q5(b[2], b[3], invb, lb.y, h5);
            pack8_q5(b[4], b[5], invb, lb.z, h6); pack8_q5(b[6], b[7], invb, lb.w, h7);
            my_lo_a[g] = la;
            my_lo_b[g] = lb;
            h_lo = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
            h_hi = h4 | (h5 << 8) | (h6 << 16) | (h7 << 24);
            half2 h2s = __floats2half2_rn(ama * (1.0f / 15.0f), amb * (1.0f / 15.0f));
            sc32 = *reinterpret_cast<const uint32_t*>(&h2s);
            const float2 lsc = __half22float2(h2s);
            dequant_q5x8_scaled(a[0], a[1], la.x, h0, lsc.x);
            dequant_q5x8_scaled(a[2], a[3], la.y, h1, lsc.x);
            dequant_q5x8_scaled(a[4], a[5], la.z, h2, lsc.x);
            dequant_q5x8_scaled(a[6], a[7], la.w, h3, lsc.x);
            dequant_q5x8_scaled(b[0], b[1], lb.x, h4, lsc.y);
            dequant_q5x8_scaled(b[2], b[3], lb.y, h5, lsc.y);
            dequant_q5x8_scaled(b[4], b[5], lb.z, h6, lsc.y);
            dequant_q5x8_scaled(b[6], b[7], lb.w, h7, lsc.y);
            #pragma unroll
            for (int k = 0; k < 8; ++k) buf4[16 * g + k] = a[k];
            #pragma unroll
            for (int k = 0; k < 8; ++k) buf4[16 * g + 8 + k] = b[k];
        }
        uint32_t p0 = __shfl_sync(0xFFFFFFFFu, h_lo, base2 + 0);
        uint32_t p1 = __shfl_sync(0xFFFFFFFFu, h_hi, base2 + 0);
        uint32_t p2 = __shfl_sync(0xFFFFFFFFu, h_lo, base2 + 1);
        uint32_t p3 = __shfl_sync(0xFFFFFFFFu, h_hi, base2 + 1);
        if (l2 == 0 && g < n_grp64) my_hi_ab[g >> 1] = make_uint4(p0, p1, p2, p3);

        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 0);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 1);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 2);
        uint32_t s3 = __shfl_sync(0xFFFFFFFFu, sc32, base4 + 3);
        if (l4 == 0 && g < n_grp64) my_sc[g >> 2] = make_uint4(s0, s1, s2, s3);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        if (atomicAdd(&d_arr[slot], 1u) == 3u) {
            d_arr[slot] = 0u;
            *step_ptr = step;
            q4::st_release_sys_u64(&mapped_flags[slot * 2 + rank].seq, step);
            q4::phb_wait_peer_u64(&mapped_flags[slot * 2 + peer].seq, step, 32);
            st_release_gpu_u64(&d_peer_done[slot], step);
        } else {
            while (ld_acquire_gpu_u64(&d_peer_done[slot]) < step) {
                __nanosleep(16);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();

    for (int g0 = blockIdx.x * 256; g0 < n_grp64; g0 += 1024) {
        const int g = g0 + tid;
        uint4 hu4 = (l2 == 0 && g < n_grp64) ? __ldcv(pr_hi_ab + (g >> 1)) : make_uint4(0, 0, 0, 0);
        uint32_t hx = __shfl_sync(0xFFFFFFFFu, hu4.x, base2);
        uint32_t hy = __shfl_sync(0xFFFFFFFFu, hu4.y, base2);
        uint32_t hz = __shfl_sync(0xFFFFFFFFu, hu4.z, base2);
        uint32_t hw = __shfl_sync(0xFFFFFFFFu, hu4.w, base2);
        uint4 su4 = (l4 == 0 && g < n_grp64) ? __ldcv(pr_sc + (g >> 2)) : make_uint4(0, 0, 0, 0);
        uint32_t w0 = __shfl_sync(0xFFFFFFFFu, su4.x, base4);
        uint32_t w1 = __shfl_sync(0xFFFFFFFFu, su4.y, base4);
        uint32_t w2 = __shfl_sync(0xFFFFFFFFu, su4.z, base4);
        uint32_t w3 = __shfl_sync(0xFFFFFFFFu, su4.w, base4);
        if (g < n_grp64) {
            uint32_t sc32 = (l4 == 0) ? w0 : ((l4 == 1) ? w1 : ((l4 == 2) ? w2 : w3));
            const float2 psc = __half22float2(*reinterpret_cast<const half2*>(&sc32));
            const uint32_t h_a = (l2 == 0) ? hx : hz;
            const uint32_t h_b = (l2 == 0) ? hy : hw;
            const uint4 la = __ldcv(pr_lo_a + g);
            const uint4 lb = __ldcv(pr_lo_b + g);
            float4 a0 = buf4[16 * g + 0], a1 = buf4[16 * g + 1]; add_q5x8_scaled(a0, a1, la.x, (h_a >>  0) & 0xFFu, psc.x);
            buf4[16 * g + 0] = a0; buf4[16 * g + 1] = a1;
            float4 a2 = buf4[16 * g + 2], a3 = buf4[16 * g + 3]; add_q5x8_scaled(a2, a3, la.y, (h_a >>  8) & 0xFFu, psc.x);
            buf4[16 * g + 2] = a2; buf4[16 * g + 3] = a3;
            float4 a4 = buf4[16 * g + 4], a5 = buf4[16 * g + 5]; add_q5x8_scaled(a4, a5, la.z, (h_a >> 16) & 0xFFu, psc.x);
            buf4[16 * g + 4] = a4; buf4[16 * g + 5] = a5;
            float4 a6 = buf4[16 * g + 6], a7 = buf4[16 * g + 7]; add_q5x8_scaled(a6, a7, la.w, (h_a >> 24) & 0xFFu, psc.x);
            buf4[16 * g + 6] = a6; buf4[16 * g + 7] = a7;

            float4 b0 = buf4[16 * g + 8],  b1 = buf4[16 * g + 9];  add_q5x8_scaled(b0, b1, lb.x, (h_b >>  0) & 0xFFu, psc.y);
            buf4[16 * g + 8]  = b0; buf4[16 * g + 9]  = b1;
            float4 b2 = buf4[16 * g + 10], b3 = buf4[16 * g + 11]; add_q5x8_scaled(b2, b3, lb.y, (h_b >>  8) & 0xFFu, psc.y);
            buf4[16 * g + 10] = b2; buf4[16 * g + 11] = b3;
            float4 b4 = buf4[16 * g + 12], b5 = buf4[16 * g + 13]; add_q5x8_scaled(b4, b5, lb.z, (h_b >> 16) & 0xFFu, psc.y);
            buf4[16 * g + 12] = b4; buf4[16 * g + 13] = b5;
            float4 b6 = buf4[16 * g + 14], b7 = buf4[16 * g + 15]; add_q5x8_scaled(b6, b7, lb.w, (h_b >> 24) & 0xFFu, psc.y);
            buf4[16 * g + 14] = b6; buf4[16 * g + 15] = b7;
        }
    }
}

// =============================================================================
// 7. GPU Fast Exact Vocab Stats (Max + LogSumExp) + Top-128 Shortlist
// =============================================================================
// Replaces 12.9 MB full-vocab D2H in verify_stochastic / sample_from_current_logits
// with a 16 KB D2H while keeping exact global_max and global_sum_exp (0-KL exact!).
static constexpr int kVocabStatChunks = 64;
static constexpr int kVocabChunkTopK  = 8;   // 64 * 8 = 512 candidates into stage 2
static constexpr int kVocabFinalTopK  = 128; // top-128 per shard (256 merged across TP=2!)

// Stage 1 (Single-Pass Online Softmax + Warp-Reduced Top-8): grid = dim3(64, T), block = 256
// Reads logits from DRAM ONCE (halving DRAM traffic) and uses 9x fewer barriers!
static __global__ void k_glimmer_vocab_stats_topk_s1(
    const float* __restrict__ logits, // [T, V_local]
    int V_local, int row_off,
    const GlimmerBatchPacket* __restrict__ pkt,
    float*   __restrict__ blk_max,    // [T, 64]
    float*   __restrict__ blk_sum,    // [T, 64]
    float*   __restrict__ blk_v,      // [T, 64 * 8]
    int32_t* __restrict__ blk_i       // [T, 64 * 8]
) {
    const float inv_t = pkt->inv_t;
    const int chunk = blockIdx.x;
    const int t     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;

    const float* lt = logits + size_t(t) * size_t(V_local);
    const int per_chunk = (V_local + kVocabStatChunks - 1) / kVocabStatChunks;
    const int lo = chunk * per_chunk;
    const int hi = min(V_local, lo + per_chunk);

    // 1. Single-pass online softmax (m_loc, s_loc) + per-thread top-8
    float   tv[kVocabChunkTopK];
    int32_t ti[kVocabChunkTopK];
    #pragma unroll
    for (int k = 0; k < kVocabChunkTopK; ++k) { tv[k] = -1e30f; ti[k] = -1; }

    float m_loc = -1e30f;
    float s_loc = 0.0f;
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = lt[i];
        if (v > m_loc) {
            s_loc = (m_loc > -1e29f) ? (s_loc * expf((m_loc - v) * inv_t) + 1.0f) : 1.0f;
            m_loc = v;
        } else {
            s_loc += expf((v - m_loc) * inv_t);
        }
        if (v > tv[kVocabChunkTopK - 1]) {
            tv[kVocabChunkTopK - 1] = v;
            ti[kVocabChunkTopK - 1] = row_off + i;
            #pragma unroll
            for (int k = kVocabChunkTopK - 1; k > 0; --k) {
                if (tv[k] > tv[k - 1]) {
                    float fv = tv[k - 1]; tv[k - 1] = tv[k]; tv[k] = fv;
                    int32_t fi = ti[k - 1]; ti[k - 1] = ti[k]; ti[k] = fi;
                }
            }
        }
    }

    // Warp-level online softmax reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m_loc, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s_loc, off);
        if (om > -1e29f) {
            if (m_loc <= -1e29f) {
                m_loc = om; s_loc = os;
            } else {
                const float mn = fmaxf(m_loc, om);
                s_loc = s_loc * expf((m_loc - mn) * inv_t) + os * expf((om - mn) * inv_t);
                m_loc = mn;
            }
        }
    }
    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    if (lane == 0) { sm_m[wid] = m_loc; sm_s[wid] = s_loc; }
    __syncthreads();
    if (tid == 0) {
        float gm = -1e30f, gs = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float wm = sm_m[w], ws = sm_s[w];
            if (wm > -1e29f) {
                if (gm <= -1e29f) { gm = wm; gs = ws; }
                else {
                    const float mn = fmaxf(gm, wm);
                    gs = gs * expf((gm - mn) * inv_t) + ws * expf((wm - mn) * inv_t);
                    gm = mn;
                }
            }
        }
        blk_max[t * kVocabStatChunks + chunk] = gm;
        blk_sum[t * kVocabStatChunks + chunk] = gs;
    }

    // 2. Fast warp-reduced top-8 extraction across 8 warps (only 2 syncs/k -> 16 syncs total vs 72!)
    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int     sm_t[8];
    __shared__ int     s_win;
    int cur = 0;
    for (int out_k = 0; out_k < kVocabChunkTopK; ++out_k) {
        float   wv = (cur < kVocabChunkTopK) ? tv[cur] : -1e30f;
        int32_t wi = (cur < kVocabChunkTopK) ? ti[cur] : -1;
        int     wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const int     ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
        }
        if (lane == 0) { sm_v[wid] = wv; sm_i[wid] = wi; sm_t[wid] = wt; }
        __syncthreads();
        if (tid == 0) {
            float bv = sm_v[0]; int32_t bi = sm_i[0]; int bt = sm_t[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                    bv = sm_v[w]; bi = sm_i[w]; bt = sm_t[w];
                }
            }
            blk_v[(t * kVocabStatChunks + chunk) * kVocabChunkTopK + out_k] = bv;
            blk_i[(t * kVocabStatChunks + chunk) * kVocabChunkTopK + out_k] = bi;
            s_win = bt;
        }
        __syncthreads();
        if (tid == s_win) cur++;
    }
}

// Stage 2 (Bitonic-Sort Top-128): grid = T, block = 256 -> exact shard_max, exact shard_sum_exp, top-128
// 45 syncs via in-place 512-element bitonic sort vs 1,152 syncs previously!
static __global__ void k_glimmer_vocab_stats_topk_s2(
    const float*   __restrict__ logits,    // [T, V_local] (only for draft_id lookup!)
    int V_local, int row_off,
    const GlimmerBatchPacket* __restrict__ pkt,
    const int32_t* __restrict__ draft_ids, // [T] or nullptr
    const float*   __restrict__ blk_max,   // [T, 64]
    const float*   __restrict__ blk_sum,   // [T, 64]
    const float*   __restrict__ blk_v,     // [T, 512]
    const int32_t* __restrict__ blk_i,     // [T, 512]
    float*         __restrict__ out_max,   // [T]
    float*         __restrict__ out_sum,   // [T]
    float*         __restrict__ out_draft_l, // [T] (-1e30f if not in shard)
    float*         __restrict__ out_v,     // [T, 128]
    int32_t*       __restrict__ out_i      // [T, 128]
) {
    const float inv_t = pkt->inv_t;
    const bool use_dids = (draft_ids != nullptr && pkt->has_draft_ids != 0);
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    // 1. Reduce exact shard max & sum_exp across 64 chunks
    __shared__ float sm_m[64];
    __shared__ float sm_s[64];
    if (tid < 64) {
        sm_m[tid] = blk_max[t * 64 + tid];
        sm_s[tid] = blk_sum[t * 64 + tid];
    }
    // Load 512 candidates into shared memory in parallel
    __shared__ float   sv[512];
    __shared__ int32_t si[512];
    sv[tid]       = blk_v[t * 512 + tid];
    si[tid]       = blk_i[t * 512 + tid];
    sv[tid + 256] = blk_v[t * 512 + tid + 256];
    si[tid + 256] = blk_i[t * 512 + tid + 256];
    __syncthreads();

    if (tid == 0) {
        float gmax = sm_m[0];
        for (int c = 1; c < 64; ++c) gmax = fmaxf(gmax, sm_m[c]);
        float gsum = 0.0f;
        for (int c = 0; c < 64; ++c) gsum += sm_s[c] * expf((sm_m[c] - gmax) * inv_t);
        out_max[t] = gmax;
        out_sum[t] = gsum;
        float dl = -1e30f;
        if (use_dids) {
            int32_t did = draft_ids[t];
            if (did >= row_off && did < row_off + V_local) {
                dl = logits[size_t(t) * size_t(V_local) + size_t(did - row_off)];
            }
        }
        out_draft_l[t] = dl;
    }

    // 2. Full 512-element descending bitonic sort (tie-break smaller token ID first)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            const int ix = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const int iy = ix | j;
            const float   va = sv[ix], vb = sv[iy];
            const int32_t ia = si[ix], ib = si[iy];
            const bool desc = ((ix & k) == 0);
            const bool a_better = (va > vb) || (va == vb && ia < ib);
            if (desc ? (!a_better) : a_better) {
                sv[ix] = vb; si[ix] = ib;
                sv[iy] = va; si[iy] = ia;
            }
            __syncthreads();
        }
    }

    if (tid < kVocabFinalTopK) {
        out_v[t * kVocabFinalTopK + tid] = sv[tid];
        out_i[t * kVocabFinalTopK + tid] = si[tid];
    }
}

} // namespace glimmer
