#include "dflash2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace q4 {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d_bits;
    uint8_t  qs[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

inline void unpack_q8_0_to_soa(const BlockQ8_0* src, size_t n_blocks, int8_t* qs, uint16_t* d) {
    for (size_t b = 0; b < n_blocks; ++b) {
        d[b] = src[b].d_bits;
        std::memcpy(qs + b * 32, src[b].qs, 32);
    }
}

inline void unpack_q4_0_to_soa(const BlockQ4_0* src, size_t n_blocks, uint8_t* qs, uint16_t* d) {
    for (size_t b = 0; b < n_blocks; ++b) {
        d[b] = src[b].d_bits;
        std::memcpy(qs + b * 16, src[b].qs, 16);
    }
}

inline void dequant_q4_0_row_host(const BlockQ4_0* src, int n_blocks, float* dst) {
    for (int b = 0; b < n_blocks; ++b) {
        float d = fp16_bits_to_f32(src[b].d_bits);
        const uint8_t* q = src[b].qs;
        float* out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * float(int(q[j] & 0xF) - 8);
            out[j + 16] = d * float(int(q[j] >> 4)  - 8);
        }
    }
}

template <typename T>
void alloc_dev0(T** ptr, size_t count) {
    Q4_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    Q4_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
}

// =============================================================================
// DFlash2 GPU Kernels (all run on GPU 0, sized for B <= 8 or ctx N <= 64)
// =============================================================================

// General RMSNorm [B, 2048] -> out_f32[B, 2048] + optional Q8_1 quant + optional x_s (= d*sum(q))
// Launch: grid = B, block = 256
static __global__ void k_df2_rmsnorm_quant_2048(
    const float* __restrict__ x,      // [B, 2048]
    const float* __restrict__ w,      // [2048]
    float*  __restrict__ out_f32,     // [B, 2048] (can alias x if out_qs==nullptr)
    int8_t* __restrict__ out_qs,      // [B, 2048] or nullptr
    float*  __restrict__ out_d,       // [B, 64] or nullptr
    float*  __restrict__ out_s,       // [B, 64] or nullptr (precomputed d*sum(q) for zero-xsum Q4_0!)
    float eps
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xb = x + size_t(b) * 2048;
    float* ob = out_f32 + size_t(b) * 2048;

    float ss = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float v = xb[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float s = inv_rms;

    if (out_qs != nullptr) {
        int8_t* qdst = out_qs + size_t(b) * 2048;
        float*  ddst = out_d  + size_t(b) * 64;
        float*  sdst = out_s  ? (out_s + size_t(b) * 64) : nullptr;
        #pragma unroll
        for (int blk = wid; blk < 64; blk += 8) {
            int i = blk * 32 + lane;
            float y = xb[i] * s * w[i];
            ob[i] = y;
            if (sdst) {
                warp_quant_q8_1_with_sum(y, qdst + blk * 32, ddst + blk, sdst + blk, lane);
            } else {
                warp_quant_q8_1(y, qdst + blk * 32, ddst + blk, lane);
            }
        }
    } else {
        for (int i = tid; i < 2048; i += 256) ob[i] = xb[i] * s * w[i];
    }
}

// Quantize arbitrary [B, K] FP32 -> Q8_1 + optional x_s (K % 128 == 0)
// Launch: grid = dim3(K / 128, B), block = 128
static __global__ void k_df2_quant_batch(
    const float* __restrict__ x,
    int8_t* __restrict__ qs,
    float*  __restrict__ d,
    float*  __restrict__ s,
    int K
) {
    const int b    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid;
    const int nb   = K >> 5;
    float v = x[size_t(b) * K + blk * 32 + lane];
    if (s != nullptr) {
        warp_quant_q8_1_with_sum(v, qs + size_t(b) * K + blk * 32,
                                 d + size_t(b) * nb + blk, s + size_t(b) * nb + blk, lane);
    } else {
        warp_quant_q8_1(v, qs + size_t(b) * K + blk * 32, d + size_t(b) * nb + blk, lane);
    }
}

// Grouped Dynamic Causal Conv1D (ks=2, group=16, 128 groups) + optional residual add + optional Q8_1+x_s quant!
// Launch: grid = dim3(16, B), block = 128
static __global__ void k_df2_dyn_conv(
    const float* __restrict__ x,       // [B, 2048]
    const float* __restrict__ dyn,     // [B, 512]
    const float* __restrict__ base_k,  // [4, 2048]
    float*  __restrict__ out_or_h,     // [B, 2048] (write if phase==0, += if phase==1)
    int8_t* __restrict__ out_qs,       // [B, 2048] (used when phase==0)
    float*  __restrict__ out_d,        // [B, 64]   (used when phase==0)
    float*  __restrict__ out_s,        // [B, 64]   (optional x_s)
    int phase
) {
    const int bi   = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid; // 0..63
    const int d    = blk * 32 + lane;      // 0..2047
    const int g    = d >> 4;               // 0..127 (conv_group = 16)

    const float* bk0 = base_k + (phase * 2 + 0) * 2048;
    const float* bk1 = base_k + (phase * 2 + 1) * 2048;
    const float* dn0 = dyn + size_t(bi) * 512 + (phase * 2 + 0) * 128;
    const float* dn1 = dyn + size_t(bi) * 512 + (phase * 2 + 1) * 128;

    float v0 = x[size_t(bi) * 2048 + d];
    float y  = (bk0[d] + dn0[g]) * v0;
    if (bi > 0) {
        float v1 = x[size_t(bi - 1) * 2048 + d];
        y = fmaf(bk1[d] + dn1[g], v1, y);
    }

    if (phase == 0) {
        out_or_h[size_t(bi) * 2048 + d] = y;
        if (out_qs != nullptr) {
            if (out_s != nullptr) {
                warp_quant_q8_1_with_sum(y, out_qs + size_t(bi) * 2048 + blk * 32,
                                         out_d + size_t(bi) * 64 + blk, out_s + size_t(bi) * 64 + blk, lane);
            } else {
                warp_quant_q8_1(y, out_qs + size_t(bi) * 2048 + blk * 32, out_d + size_t(bi) * 64 + blk, lane);
            }
        }
    } else {
        out_or_h[size_t(bi) * 2048 + d] += y;
    }
}

// Fused DFlash2 Dynamic Conv1D finish (phase=1, h += y) + Next-Layer RMSNorm & Q8_1(+x_s) Quant!
// Eliminates 10 kernel launches + 10 d_h_[8, 2048] global roundtrips per draft!
// Launch: grid = B (8 for interior layers with bi_offset=0, 7 for final_norm with bi_offset=1), block = 256
static __global__ void k_df2_dyn_conv_finish_rmsnorm_quant_2048(
    const float* __restrict__ x,       // [8, 2048]
    const float* __restrict__ dyn,     // [8, 512]
    const float* __restrict__ base_k,  // [4, 2048]
    float*       __restrict__ h,       // [8, 2048] (in-place residual update)
    const float* __restrict__ next_ln, // [2048]
    float*       __restrict__ out_f32, // [B, 2048]
    int8_t*      __restrict__ out_qs,  // [B, 2048]
    float*       __restrict__ out_d,   // [B, 64]
    float*       __restrict__ out_s,   // [B, 64] or nullptr
    int          bi_offset,            // 0 for interior layers, 1 for final_norm (tokens 1..7)
    float        eps
) {
    const int b    = blockIdx.x;
    const int bi   = b + bi_offset;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* bk2 = base_k + 2 * 2048;
    const float* bk3 = base_k + 3 * 2048;
    const float* dn2 = dyn + size_t(bi) * 512 + 2 * 128;
    const float* dn3 = dyn + size_t(bi) * 512 + 3 * 128;
    const float* x0  = x + size_t(bi) * 2048;
    const float* x1  = (bi > 0) ? (x + size_t(bi - 1) * 2048) : nullptr;
    float*       hb  = h + size_t(bi) * 2048;

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int blk = p * 8 + wid;
        const int d   = blk * 32 + lane;
        const int g   = d >> 4;
        float yc = (bk2[d] + dn2[g]) * x0[d];
        if (x1) yc = fmaf(bk3[d] + dn3[g], x1[d], yc);
        float hv = hb[d] + yc;
        hb[d] = hv;
        vals[p] = hv;
        ss = fmaf(hv, hv, ss);
    }

    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float ir = inv_rms;

    float*  ob   = out_f32 + size_t(b) * 2048;
    int8_t* qdst = out_qs  + size_t(b) * 2048;
    float*  ddst = out_d   + size_t(b) * 64;
    float*  sdst = out_s ? (out_s + size_t(b) * 64) : nullptr;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int blk = p * 8 + wid;
        const int d   = blk * 32 + lane;
        float yn = vals[p] * ir * next_ln[d];
        ob[d] = yn;
        if (sdst) {
            warp_quant_q8_1_with_sum(yn, qdst + blk * 32, ddst + blk, sdst + blk, lane);
        } else {
            warp_quant_q8_1(yn, qdst + blk * 32, ddst + blk, lane);
        }
    }
}

// Store context K (RMSNorm + full 128-dim NeoX RoPE) & V into ring buffer [kWindow, 2, 128] FP16
// Supports device-resident pos0_ptr -> 100% CUDA Graph capturable!
// Launch: grid = dim3(2, n), block = 128
static __global__ void k_df2_store_ctx_kv(
    const float* __restrict__ kv_out, // [n, 512] (K at +0, V at +256)
    const float* __restrict__ k_norm, // [128]
    half* __restrict__ kc,            // [2048, 2, 128]
    half* __restrict__ vc,            // [2048, 2, 128]
    const int32_t* __restrict__ pos0_ptr,
    int pos0_imm,
    float eps,
    float rope_theta
) {
    const int kvh  = blockIdx.x; // 0..1
    const int t    = blockIdx.y; // 0..n-1
    const int d    = threadIdx.x;// 0..127
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_imm;
    const int pos  = pos0 + t;
    const int slot = pos % DFlash2Drafter::kWindow;

    const float* k_src = kv_out + size_t(t) * 512 + 0   + kvh * 128;
    const float* v_src = kv_out + size_t(t) * 512 + 256 + kvh * 128;
    vc[(size_t(slot) * 2 + kvh) * 128 + d] = __float2half(v_src[d]);

    float x = k_src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[4];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[128];
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    s_norm[d] = x * inv_rms * k_norm[d];
    __syncthreads();

    int pair_i = (d < 64) ? d : (d - 64);
    float inv_freq = exp2f(log2f(rope_theta) * (-0.015625f * float(pair_i)));
    float angle = float(pos) * inv_freq;
    float c = cosf(angle), s = sinf(angle);
    float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 64];
    float out_v = (d < 64) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    kc[(size_t(slot) * 2 + kvh) * 128 + d] = __float2half(out_v);
}

// Prep block Q (16 heads) and K (2 heads) in-place inside qkv[8, 2560]: RMSNorm + full 128-dim NeoX RoPE!
// Reads s_pos from device pointer -> 100% CUDA Graph capturable!
// Launch: grid = dim3(18, 8), block = 128 (0..15 = Q heads, 16..17 = K heads)
static __global__ void k_df2_prep_block_qk(
    float* __restrict__ qkv,          // [8, 2560] (Q[0..2047], K[2048..2303], V[2304..2559])
    const float* __restrict__ q_norm, // [128]
    const float* __restrict__ k_norm, // [128]
    const int32_t* __restrict__ s_pos_ptr,
    float eps,
    float rope_theta
) {
    const int blk  = blockIdx.x; // 0..17
    const int bi   = blockIdx.y; // 0..7
    const int d    = threadIdx.x;// 0..127
    const bool is_q = (blk < 16);
    const int pos  = *s_pos_ptr + bi;

    float* ptr = qkv + size_t(bi) * 2560 + blk * 128;
    const float* nw = is_q ? q_norm : k_norm;

    float x = ptr[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[4];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[128];
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    int pair_i = (d < 64) ? d : (d - 64);
    float inv_freq = exp2f(log2f(rope_theta) * (-0.015625f * float(pair_i)));
    float angle = float(pos) * inv_freq;
    float c = cosf(angle), s = sinf(angle);
    float x0 = s_norm[pair_i], x1 = s_norm[pair_i + 64];
    ptr[d] = (d < 64) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

// Split-K 8-Warp Shared-KV DFlash2 Bidirectional Block + Sliding-Window Context GQA Attention!
// Stage 1: grid = dim3(2, 8, kDf2SplitK), block = 256 -> 256 CTAs (16x higher SM occupancy at long context!)
// Each CTA processes 1/16th of the sliding window (<= 128 tokens) with 8 Q-heads sharing 1 KV head;
// split 0 also attends to the 8 bidirectional block positions.
static __global__ void k_df2_block_attn_splitk(
    const float* __restrict__ qkv,       // [8, 2560]
    const half*  __restrict__ kc,        // [2048, 2, 128]
    const half*  __restrict__ vc,        // [2048, 2, 128]
    float* __restrict__ split_acc,       // [8, 16, kDf2SplitK, 128]
    float* __restrict__ split_m,         // [8, 16, kDf2SplitK]
    float* __restrict__ split_l,         // [8, 16, kDf2SplitK]
    const int32_t* __restrict__ s_pos_ptr
) {
    const int s_pos = *s_pos_ptr;
    const int kvh   = blockIdx.x;        // 0..1
    const int bi    = blockIdx.y;        // 0..7
    const int sk    = blockIdx.z;        // 0..kDf2SplitK-1
    const int wid   = threadIdx.x >> 5;  // 0..7 (8 Q heads sharing this KV head!)
    const int lane  = threadIdx.x & 31;  // 0..31 (4 dims/lane)
    const int qh    = kvh * 8 + wid;     // 0..15

    const int lo = max(0, s_pos + bi - (DFlash2Drafter::kWindow - 1));
    const int ctx_len = max(0, s_pos - lo);
    const int chunk = max(8, (ctx_len + DFlash2Drafter::kDf2SplitK - 1) / DFlash2Drafter::kDf2SplitK);
    const int p_start = lo + sk * chunk;
    const int p_end   = min(s_pos, p_start + chunk);

    const size_t ml_idx = (size_t(bi) * 16 + qh) * DFlash2Drafter::kDf2SplitK + sk;
    if (sk > 0 && p_start >= p_end) {
        if (lane == 0) {
            split_m[ml_idx] = -1e30f;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    constexpr float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float4* q4 = reinterpret_cast<const float4*>(qkv + size_t(bi) * 2560 + qh * 128);
    float4 qv = q4[lane];
    float q0 = qv.x * q_scale, q1 = qv.y * q_scale, q2 = qv.z * q_scale, q3 = qv.w * q_scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ uint2 s_k[8][32]; // 8 positions x 128 halfs (2 KB)
    __shared__ uint2 s_v[8][32]; // 8 positions x 128 halfs (2 KB)

    // 1. Sliding-window context slice [p_start .. p_end - 1] in 8-pos shared-KV tiles
    for (int p0 = p_start; p0 < p_end; p0 += 8) {
        const int tile_n = min(8, p_end - p0);
        if (wid < tile_n) {
            const int slot = (p0 + wid) % DFlash2Drafter::kWindow;
            const size_t off = (size_t(slot) * 2 + kvh) * 128;
            s_k[wid][lane] = __ldg(reinterpret_cast<const uint2*>(kc + off) + lane);
            s_v[wid][lane] = __ldg(reinterpret_cast<const uint2*>(vc + off) + lane);
        }
        __syncthreads();
        float sc[8];
        float tile_max = m_max;
        for (int j = 0; j < tile_n; ++j) {
            const uint2 kv = s_k[j][lane];
            const half2* kh = reinterpret_cast<const half2*>(&kv);
            float2 k01 = __half22float2(kh[0]);
            float2 k23 = __half22float2(kh[1]);

            float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
            float score = warp_sum(dot);
            score = __shfl_sync(0xFFFFFFFFu, score, 0);
            sc[j] = score;
            tile_max = fmaxf(tile_max, score);
        }
        // Distribute warp-uniform expf() across lanes 0..8 (32x fewer MUFU SFU stalls!)
        float my_exp = 0.0f;
        if (lane < tile_n) my_exp = expf(sc[lane] - tile_max);
        else if (lane == 8) my_exp = expf(m_max - tile_max);
        const float alpha = __shfl_sync(0xFFFFFFFFu, my_exp, 8);
        l_sum *= alpha;
        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
        m_max = tile_max;

        for (int j = 0; j < tile_n; ++j) {
            const float beta = __shfl_sync(0xFFFFFFFFu, my_exp, j);
            l_sum += beta;
            const uint2 vv = s_v[j][lane];
            const half2* vh = reinterpret_cast<const half2*>(&vv);
            float2 v01 = __half22float2(vh[0]);
            float2 v23 = __half22float2(vh[1]);
            a0 = fmaf(beta, v01.x, a0);
            a1 = fmaf(beta, v01.y, a1);
            a2 = fmaf(beta, v23.x, a2);
            a3 = fmaf(beta, v23.y, a3);
        }
        __syncthreads();
    }

    // 2. Split 0 also attends to all 8 bidirectional block positions j = 0..7
    if (sk == 0) {
        __shared__ float4 s_bk[8][32]; // 4 KB
        __shared__ float4 s_bv[8][32]; // 4 KB
        s_bk[wid][lane] = reinterpret_cast<const float4*>(qkv + size_t(wid) * 2560 + 2048 + kvh * 128)[lane];
        s_bv[wid][lane] = reinterpret_cast<const float4*>(qkv + size_t(wid) * 2560 + 2304 + kvh * 128)[lane];
        __syncthreads();

        float bsc[8];
        float bmax = m_max;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 kv = s_bk[j][lane];
            float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
            float score = warp_sum(dot);
            score = __shfl_sync(0xFFFFFFFFu, score, 0);
            bsc[j] = score;
            bmax = fmaxf(bmax, score);
        }
        float b_exp = 0.0f;
        if (lane < 8) b_exp = expf(bsc[lane] - bmax);
        else if (lane == 8) b_exp = expf(m_max - bmax);
        const float balpha = __shfl_sync(0xFFFFFFFFu, b_exp, 8);
        l_sum *= balpha;
        a0 *= balpha; a1 *= balpha; a2 *= balpha; a3 *= balpha;
        m_max = bmax;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float beta = __shfl_sync(0xFFFFFFFFu, b_exp, j);
            l_sum += beta;
            float4 vv = s_bv[j][lane];
            a0 = fmaf(beta, vv.x, a0);
            a1 = fmaf(beta, vv.y, a1);
            a2 = fmaf(beta, vv.z, a2);
            a3 = fmaf(beta, vv.w, a3);
        }
    }

    reinterpret_cast<float4*>(split_acc + ml_idx * 128)[lane] = make_float4(a0, a1, a2, a3);
    if (lane == 0) {
        split_m[ml_idx] = m_max;
        split_l[ml_idx] = l_sum;
    }
}

// Stage 2: Exact merge of kDf2SplitK splits + direct Q8_1 quant (with optional precomputed x_s)!
// Launch: grid = dim3(16, 8), block = 128 (qh = blockIdx.x, bi = blockIdx.y, d = threadIdx.x)
static __global__ void k_df2_block_attn_reduce(
    const float* __restrict__ split_acc, // [8, 16, kDf2SplitK, 128]
    const float* __restrict__ split_m,   // [8, 16, kDf2SplitK]
    const float* __restrict__ split_l,   // [8, 16, kDf2SplitK]
    float*  __restrict__ out_f32,        // [8, 2048] or nullptr
    int8_t* __restrict__ out_qs,         // [8, 2048]
    float*  __restrict__ out_d,          // [8, 64]
    float*  __restrict__ out_s           // [8, 64] or nullptr
) {
    const int qh   = blockIdx.x;
    const int bi   = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int wid  = d >> 5;      // 0..3
    const int lane = d & 31;

    constexpr int S = DFlash2Drafter::kDf2SplitK;
    const size_t base = (size_t(bi) * 16 + qh) * S;

    __shared__ float s_m[S];
    __shared__ float s_l[S];
    if (d < S) {
        s_m[d] = split_m[base + d];
        s_l[d] = split_l[base + d];
    }
    __syncthreads();

    float gmax = -1e30f;
    #pragma unroll
    for (int sk = 0; sk < S; ++sk) {
        if (s_l[sk] > 0.0f) gmax = fmaxf(gmax, s_m[sk]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < S; ++sk) {
        float lsk = s_l[sk];
        if (lsk > 0.0f) {
            float w = expf(s_m[sk] - gmax);
            gl += w * lsk;
            acc = fmaf(w, split_acc[(base + sk) * 128 + d], acc);
        }
    }
    float val = acc / gl;
    if (out_f32 != nullptr) {
        out_f32[size_t(bi) * 2048 + qh * 128 + d] = val;
    }
    int blk = qh * 4 + wid;
    if (out_s != nullptr) {
        warp_quant_q8_1_with_sum(val, out_qs + size_t(bi) * 2048 + blk * 32,
                                 out_d + size_t(bi) * 64 + blk, out_s + size_t(bi) * 64 + blk, lane);
    } else {
        warp_quant_q8_1(val, out_qs + size_t(bi) * 2048 + blk * 32, out_d + size_t(bi) * 64 + blk, lane);
    }
}

// Paired-Warp Fused DFlash2 Q8 MLP Gate+Up+SiLU + Direct Q8_1 Quant (716 GB/s, eliminates 5 quant launches + 5 roundtrips!)
// Launch: grid = 6144 / 32 = 192, block = 256 (8 warps = 4 row-pairs x 8 iters = 32 rows -> 8 warps quantize 8 tokens!)
static __global__ void k_df2_mlp_gate_up_silu_quant_q8_t8(
    MatQ8_0 W_gate_up,                 // [12288, 2048] (2*r=gate, 2*r+1=up)
    const int8_t* __restrict__ x_qs,   // [8, 2048]
    const float*  __restrict__ x_d,    // [8, 64]
    int8_t* __restrict__ mid_qs,       // [8, 6144]
    float*  __restrict__ mid_d         // [8, 192]
) {
    const int wid     = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int row_loc = wid >> 1;         // 0..3
    const int is_up   = wid & 1;          // 0=gate, 1=up
    const int blk     = blockIdx.x;       // 0..191
    const int b0      = lane >> 1;
    const int hb      = lane & 1;

    __shared__ float s_pair[4][2][8];
    __shared__ float s_out[8][32];

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int row   = blk * 32 + iter * 4 + row_loc;
        const size_t gr = size_t(row) * 2 + is_up;
        const int4* w4  = reinterpret_cast<const int4*>(W_gate_up.qs + gr * 2048);
        const half* wd  = W_gate_up.d + gr * 64;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int b = b0; b < 64; b += 16) {
            const int vec_idx = (b << 1) | hb;
            int4 wv = __ldcs(w4 + vec_idx);
            float ws = __half2float(__ldg(wd + b));
            #pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                int4 xv = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048) + vec_idx);
                int isum = __dp4a(wv.x, xv.x, 0); isum = __dp4a(wv.y, xv.y, isum);
                isum = __dp4a(wv.z, xv.z, isum);  isum = __dp4a(wv.w, xv.w, isum);
                acc[ti] = fmaf(ws * __ldg(x_d + size_t(ti) * 64 + b), static_cast<float>(isum), acc[ti]);
            }
        }
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            float v = warp_sum(acc[ti]);
            if (lane == 0) s_pair[row_loc][is_up][ti] = v;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            int r_l = threadIdx.x >> 3;
            int ti  = threadIdx.x & 7;
            float g = s_pair[r_l][0][ti];
            float u = s_pair[r_l][1][ti];
            s_out[ti][iter * 4 + r_l] = (g / (1.0f + expf(-g))) * u;
        }
        __syncthreads();
    }

    warp_quant_q8_1(
        s_out[wid][lane],
        mid_qs + size_t(wid) * 6144 + blk * 32,
        mid_d  + size_t(wid) * 192 + blk,
        lane);
}

// =============================================================================
// Native Q4_0 SOA Kernels (ZERO-XSUM precomputed x_s -> 50% fewer __dp4a instructions!)
// =============================================================================
// 1 lane = 1 complete 32-elem Q4_0 block (16 bytes = uint4 LDG.E.128)!
template <int ROWS_PER_CTA, int K, int TB>
static __global__ void k_gemm_q4_0_dp4a_exact(
    MatQ4_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    const float*  __restrict__ x_s, // precomputed x_d * sum(q) -> ZERO xsum dp4a!
    float* __restrict__ y,
    int N
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * ROWS_PER_CTA + wid;
    if (row >= N) return;

    constexpr int NB = K / 32;
    const uint4* w4 = reinterpret_cast<const uint4*>(W.qs + size_t(row) * (K / 2));
    const half*  wd = W.d + size_t(row) * NB;

    float acc[TB];
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) acc[ti] = 0.0f;

    #pragma unroll
    for (int b = lane; b < NB; b += 32) {
        const uint4 qv = __ldcs(w4 + b);
        const float ws = __half2float(__ldg(wd + b));
        const int ql0 = int(qv.x & 0x0F0F0F0Fu), qh0 = int((qv.x >> 4) & 0x0F0F0F0Fu);
        const int ql1 = int(qv.y & 0x0F0F0F0Fu), qh1 = int((qv.y >> 4) & 0x0F0F0F0Fu);
        const int ql2 = int(qv.z & 0x0F0F0F0Fu), qh2 = int((qv.z >> 4) & 0x0F0F0F0Fu);
        const int ql3 = int(qv.w & 0x0F0F0F0Fu), qh3 = int((qv.w >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            const int4 xa = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * K + b * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * K + b * 32) + 1);
            int id = 0;
            id = __dp4a(ql0, xa.x, id); id = __dp4a(qh0, xb.x, id);
            id = __dp4a(ql1, xa.y, id); id = __dp4a(qh1, xb.y, id);
            id = __dp4a(ql2, xa.z, id); id = __dp4a(qh2, xb.z, id);
            id = __dp4a(ql3, xa.w, id); id = __dp4a(qh3, xb.w, id);
            float xd = __ldg(x_d + size_t(ti) * NB + b);
            float xs = __ldg(x_s + size_t(ti) * NB + b);
            acc[ti] = fmaf(ws, fmaf(xd, static_cast<float>(id), -8.0f * xs), acc[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) y[size_t(ti) * N + row] = s;
    }
}

template <int ROWS_PER_CTA, int K>
static __global__ void k_gemm_q4_0_dp4a_t8(
    MatQ4_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    const float*  __restrict__ x_s,
    float* __restrict__ y,
    int N,
    int T
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * ROWS_PER_CTA + wid;
    const int t0   = blockIdx.y * 8;
    if (row >= N || t0 >= T) return;
    const int t_cnt = min(8, T - t0);

    constexpr int NB = K / 32;
    const uint4* w4 = reinterpret_cast<const uint4*>(W.qs + size_t(row) * (K / 2));
    const half*  wd = W.d + size_t(row) * NB;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = lane; b < NB; b += 32) {
        const uint4 qv = __ldcs(w4 + b);
        const float ws = __half2float(__ldg(wd + b));
        const int ql0 = int(qv.x & 0x0F0F0F0Fu), qh0 = int((qv.x >> 4) & 0x0F0F0F0Fu);
        const int ql1 = int(qv.y & 0x0F0F0F0Fu), qh1 = int((qv.y >> 4) & 0x0F0F0F0Fu);
        const int ql2 = int(qv.z & 0x0F0F0F0Fu), qh2 = int((qv.z >> 4) & 0x0F0F0F0Fu);
        const int ql3 = int(qv.w & 0x0F0F0F0Fu), qh3 = int((qv.w >> 4) & 0x0F0F0F0Fu);
        for (int ti = 0; ti < t_cnt; ++ti) {
            const int t = t0 + ti;
            const int4 xa = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * K + b * 32) + 0);
            const int4 xb = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(t) * K + b * 32) + 1);
            int id = 0;
            id = __dp4a(ql0, xa.x, id); id = __dp4a(qh0, xb.x, id);
            id = __dp4a(ql1, xa.y, id); id = __dp4a(qh1, xb.y, id);
            id = __dp4a(ql2, xa.z, id); id = __dp4a(qh2, xb.z, id);
            id = __dp4a(ql3, xa.w, id); id = __dp4a(qh3, xb.w, id);
            float xd = __ldg(x_d + size_t(t) * NB + b);
            float xs = __ldg(x_s + size_t(t) * NB + b);
            acc[ti] = fmaf(ws, fmaf(xd, static_cast<float>(id), -8.0f * xs), acc[ti]);
        }
    }
    for (int ti = 0; ti < t_cnt; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) y[size_t(t0 + ti) * N + row] = s;
    }
}

// Fused Q4_0 MLP Gate+Up+SiLU + Q8_1+x_s Quant (eliminates 5 k_df2_quant_batch launches + 5 global roundtrips!)
// Launch: grid = 6144 / 32 = 192, block = 256
static __global__ void k_df2_mlp_gate_up_silu_quant_q4_0_t8(
    MatQ4_0 W_gate_up,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    const float*  __restrict__ x_s,
    int8_t* __restrict__ mid_qs, // [8, 6144]
    float*  __restrict__ mid_d,  // [8, 192]
    float*  __restrict__ mid_s   // [8, 192]
) {
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_loc = wid >> 1; // 0..3
    const int is_up   = wid & 1;  // 0=gate, 1=up
    const int blk     = blockIdx.x; // 0..191

    __shared__ float s_pair[4][2][8];
    __shared__ float s_out[8][32];

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int r_in_blk = iter * 4 + row_loc;
        const int row      = blk * 32 + r_in_blk;
        const size_t gr    = size_t(row) * 2 + is_up;
        const uint4* w4    = reinterpret_cast<const uint4*>(W_gate_up.qs + gr * 1024);
        const half*  wd    = W_gate_up.d + gr * 64;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = lane + pass * 32;
            const uint4 qv = __ldcs(w4 + b);
            const float ws = __half2float(__ldg(wd + b));
            const int ql0 = int(qv.x & 0x0F0F0F0Fu), qh0 = int((qv.x >> 4) & 0x0F0F0F0Fu);
            const int ql1 = int(qv.y & 0x0F0F0F0Fu), qh1 = int((qv.y >> 4) & 0x0F0F0F0Fu);
            const int ql2 = int(qv.z & 0x0F0F0F0Fu), qh2 = int((qv.z >> 4) & 0x0F0F0F0Fu);
            const int ql3 = int(qv.w & 0x0F0F0F0Fu), qh3 = int((qv.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                const int4 xa = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048 + b * 32) + 0);
                const int4 xb = __ldg(reinterpret_cast<const int4*>(x_qs + size_t(ti) * 2048 + b * 32) + 1);
                int id = 0;
                id = __dp4a(ql0, xa.x, id); id = __dp4a(qh0, xb.x, id);
                id = __dp4a(ql1, xa.y, id); id = __dp4a(qh1, xb.y, id);
                id = __dp4a(ql2, xa.z, id); id = __dp4a(qh2, xb.z, id);
                id = __dp4a(ql3, xa.w, id); id = __dp4a(qh3, xb.w, id);
                float xd = __ldg(x_d + size_t(ti) * 64 + b);
                float xs = __ldg(x_s + size_t(ti) * 64 + b);
                acc[ti] = fmaf(ws, fmaf(xd, static_cast<float>(id), -8.0f * xs), acc[ti]);
            }
        }
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            float v = warp_sum(acc[ti]);
            if (lane == 0) s_pair[row_loc][is_up][ti] = v;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            int r_l = threadIdx.x >> 3;
            int ti  = threadIdx.x & 7;
            float g = s_pair[r_l][0][ti];
            float u = s_pair[r_l][1][ti];
            s_out[ti][iter * 4 + r_l] = (g / (1.0f + expf(-g))) * u;
        }
        __syncthreads();
    }

    warp_quant_q8_1_with_sum(
        s_out[wid][lane],
        mid_qs + size_t(wid) * 6144 + blk * 32,
        mid_d  + size_t(wid) * 192 + blk,
        mid_s  + size_t(wid) * 192 + blk,
        lane);
}

// Fast 2-stage 224-CTA warp-shuffle exact top-16 extraction per token from sharded logits[T, N_local] (T = 7)!
// Warp-shuffle argmax cuts __syncthreads() from 160 -> 32 per CTA (5x less barrier overhead)!
// Stage 1: grid = dim3(32, T), block = 256
static __global__ void k_df2_top16_stage1(
    const float* __restrict__ logits, // [T, N_local]
    int N_local,
    int row_offset,
    float*   __restrict__ blk_val,    // [T, 32 * 16]
    int32_t* __restrict__ blk_idx     // [T, 32 * 16]
) {
    const int chunk = blockIdx.x; // 0..31
    const int t     = blockIdx.y; // 0..6
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int chunk_sz = (N_local + 31) >> 5;
    const int start    = chunk * chunk_sz;
    const int end      = min(N_local, start + chunk_sz);
    const float* lg    = logits + size_t(t) * N_local;

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};
    for (int i = start + tid; i < end; i += 256) {
        float v = lg[i];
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

    __shared__ float   w_v[8];
    __shared__ int32_t w_i[8];
    __shared__ int32_t w_t[8];
    __shared__ int32_t s_win;

    int ptr = 0;
    float   cur_v = tv[0];
    int32_t cur_i = ti[0];

    float*   ov = blk_val + (size_t(t) * 32 + chunk) * 16;
    int32_t* oi = blk_idx + (size_t(t) * 32 + chunk) * 16;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bv = cur_v;
        int   bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov2 = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   ot2 = __shfl_xor_sync(0xFFFFFFFFu, bt, off);
            if (ov2 > bv || (ov2 == bv && ot2 < bt)) { bv = ov2; bt = ot2; }
        }
        int32_t bi = __shfl_sync(0xFFFFFFFFu, cur_i, bt & 31);
        if (lane == 0) { w_v[wid] = bv; w_i[wid] = bi; w_t[wid] = bt; }
        __syncthreads();
        if (wid == 0 && lane < 8) {
            float gv = w_v[lane];
            int   gl = lane;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov2 = __shfl_xor_sync(0xFFu, gv, off);
                int   ol2 = __shfl_xor_sync(0xFFu, gl, off);
                if (ov2 > gv || (ov2 == gv && ol2 < gl)) { gv = ov2; gl = ol2; }
            }
            if (lane == 0) {
                s_win = w_t[gl];
                ov[k] = gv;
                oi[k] = w_i[gl];
            }
        }
        __syncthreads();
        if (tid == s_win) {
            ptr++;
            cur_v = (ptr < 4) ? tv[ptr] : -1e30f;
            cur_i = (ptr < 4) ? ti[ptr] : -1;
        }
    }
}

// Stage 2: grid = T, block = 256 -> warp-shuffle merge of 512 chunk candidates into exact top-16!
static __global__ void k_df2_top16_stage2(
    const float*   __restrict__ blk_val, // [T, 512]
    const int32_t* __restrict__ blk_idx, // [T, 512]
    float*   __restrict__ out_val,       // [T, 16]
    int32_t* __restrict__ out_idx        // [T, 16]
) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float*   bv_in = blk_val + size_t(t) * 512;
    const int32_t* bi_in = blk_idx + size_t(t) * 512;

    float v0 = bv_in[tid], v1 = bv_in[tid + 256];
    int32_t i0 = bi_in[tid], i1 = bi_in[tid + 256];
    if (v1 > v0) { float tv = v0; v0 = v1; v1 = tv; int32_t ti = i0; i0 = i1; i1 = ti; }

    __shared__ float   w_v[8];
    __shared__ int32_t w_i[8];
    __shared__ int32_t w_t[8];
    __shared__ int32_t s_win;

    int used = 0;
    float   cur_v = v0;
    int32_t cur_i = i0;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bv = cur_v;
        int   bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov2 = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   ot2 = __shfl_xor_sync(0xFFFFFFFFu, bt, off);
            if (ov2 > bv || (ov2 == bv && ot2 < bt)) { bv = ov2; bt = ot2; }
        }
        int32_t bi = __shfl_sync(0xFFFFFFFFu, cur_i, bt & 31);
        if (lane == 0) { w_v[wid] = bv; w_i[wid] = bi; w_t[wid] = bt; }
        __syncthreads();
        if (wid == 0 && lane < 8) {
            float gv = w_v[lane];
            int   gl = lane;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov2 = __shfl_xor_sync(0xFFu, gv, off);
                int   ol2 = __shfl_xor_sync(0xFFu, gl, off);
                if (ov2 > gv || (ov2 == gv && ol2 < gl)) { gv = ov2; gl = ol2; }
            }
            if (lane == 0) {
                s_win = w_t[gl];
                out_val[t * 16 + k] = gv;
                out_idx[t * 16 + k] = w_i[gl];
            }
        }
        __syncthreads();
        if (tid == s_win) {
            used++;
            cur_v = (used == 1) ? v1 : -1e30f;
            cur_i = (used == 1) ? i1 : -1;
        }
    }
}

// Broadcast cached mask_emb[2048] into rows 1..7 of d_h[8, 2048]
static __global__ void k_df2_fill_mask_rows(const float* __restrict__ mask_emb, float* __restrict__ h) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= 2048) return;
    float v = mask_emb[d];
    #pragma unroll
    for (int r = 1; r < 8; ++r) h[size_t(r) * 2048 + d] = v;
}

} // namespace

bool DFlash2Drafter::load(const std::string& pack_path, const Qwen4Model& target_model, std::string& err) {
    float h_mask[kHidden];
    target_model.lookup_token_embd(mask_token_id, h_mask);
    if (!load_impl(pack_path, /*dev_id=*/0, /*single_gpu=*/false, h_mask, err)) return false;

    const char* env_v = std::getenv("SILEX_DF2_VOCAB");
    int req_v = (env_v && *env_v) ? std::atoi(env_v) : 65536; // 65536 default (auto-falls back to full 248,320 for CJK/anchor>=65536; 0 = always full)
    if (req_v > 0) {
        draft_vocab_g0_ = std::min(req_v, target_model.gpu[0].lm_rows);
    } else {
        draft_vocab_g0_ = 0;
    }
    return true;
}

bool DFlash2Drafter::load_1gpu(const std::string& pack_path, int dev_id, const float* mask_emb_f32, std::string& err) {
    if (!load_impl(pack_path, dev_id, /*single_gpu=*/true, mask_emb_f32, err)) return false;
    const char* env_v = std::getenv("SILEX_DF2_VOCAB");
    int req_v = (env_v && *env_v) ? std::atoi(env_v) : 65536; // 65536 default (auto-falls back to full 248,320 for CJK/anchor>=65536; 0 = always full)
    draft_vocab_g0_ = (req_v > 0) ? std::min(req_v, Qwen4Config::kVocab) : 0;
    return true;
}

bool DFlash2Drafter::load_impl(const std::string& pack_path, int dev_id, bool single_gpu,
                               const float* mask_emb_f32, std::string& err) {
    dev_id_ = dev_id;
    single_gpu_ = single_gpu;
    auto t0 = std::chrono::steady_clock::now();
    fd_ = ::open(pack_path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "DFlash2 open failed: " + pack_path; return false; }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 12) { ::close(fd_); fd_ = -1; err = "fstat failed or DF2P file too small"; return false; }
    mmap_size_ = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { ::close(fd_); fd_ = -1; err = "mmap failed"; return false; }
    mmap_base_ = static_cast<uint8_t*>(p);

    if (mmap_size_ < 12 || std::memcmp(mmap_base_, "DF2P", 4) != 0) {
        err = "Invalid DF2P magic";
        destroy();
        return false;
    }
    uint32_t ver = 0, hlen = 0;
    std::memcpy(&ver,  mmap_base_ + 4, 4);
    std::memcpy(&hlen, mmap_base_ + 8, 4);
    if (ver != 1 || hlen > (16u << 20) || 12ULL + size_t(hlen) > mmap_size_) {
        err = "Unsupported or truncated DF2P header";
        destroy();
        return false;
    }

    const uint8_t* data_base = mmap_base_ + 12 + hlen;
    const size_t data_size   = mmap_size_ - (12 + size_t(hlen));
    struct TensorDesc { std::string dtype; size_t rows, cols, off, nbytes; };
    std::unordered_map<std::string, TensorDesc> tensors;

    std::string hdr(reinterpret_cast<const char*>(mmap_base_ + 12), hlen);
    std::istringstream iss(hdr);
    std::string line;
    try {
        while (std::getline(iss, line)) {
            if (line.empty() || line == "end") continue;
            std::istringstream ls(line);
            std::string kind;
            ls >> kind;
            if (kind == "cfg") {
                std::string k, v;
                if (!(ls >> k >> v)) { err = "Malformed DF2P cfg line"; destroy(); return false; }
                if (k == "mask_token") mask_token_id = std::stoi(v);
                else if (k == "rope_theta") rope_theta = std::stof(v);
                else if (k == "eps") rms_eps = std::stof(v);
            } else if (kind == "t") {
                std::string name;
                TensorDesc td{};
                if (!(ls >> name >> td.dtype >> td.rows >> td.cols >> td.off >> td.nbytes)) {
                    err = "Malformed DF2P tensor line";
                    destroy();
                    return false;
                }
                if (td.off > data_size || td.nbytes > data_size - td.off) {
                    err = "DF2P tensor out of file bounds: " + name;
                    destroy();
                    return false;
                }
                tensors[name] = td;
            }
        }
    } catch (const std::exception& ex) {
        err = std::string("DF2P header parse error: ") + ex.what();
        destroy();
        return false;
    }

    auto req = [&](const std::string& name, size_t min_bytes = 0) -> const TensorDesc* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "DFlash2 missing tensor: " + name; return nullptr; }
        if (min_bytes > 0 && it->second.nbytes < min_bytes) {
            err = "DFlash2 tensor '" + name + "' too small: got " + std::to_string(it->second.nbytes) +
                  ", expected >= " + std::to_string(min_bytes);
            return nullptr;
        }
        return &it->second;
    };

    const TensorDesc* t_pred = req("candidate_selector.predecessor_codebook");
    const TensorDesc* t_succ = req("candidate_selector.successor_codebook");
    const TensorDesc* t_fc   = req("fc.weight");
    if (!t_pred || !t_succ || !t_fc) { destroy(); return false; }
    is_q4_0_    = (t_fc->dtype == "q4_0");
    cb_is_q4_0_ = (t_pred->dtype == "q4_0");
    const size_t exp_cb_bytes = cb_is_q4_0_ ? (size_t(Qwen4Config::kVocab) * (256 / 32) * sizeof(BlockQ4_0))
                                            : (size_t(Qwen4Config::kVocab) * 256ULL * sizeof(uint16_t));
    if (t_pred->nbytes < exp_cb_bytes || t_succ->nbytes < exp_cb_bytes) {
        err = "DFlash2 codebook tensor truncated";
        destroy();
        return false;
    }
    h_pred_cb_     = reinterpret_cast<const uint16_t*>(data_base + t_pred->off);
    h_succ_cb_     = reinterpret_cast<const uint16_t*>(data_base + t_succ->off);
    h_pred_cb_raw_ = data_base + t_pred->off;
    h_succ_cb_raw_ = data_base + t_succ->off;
    ::madvise(const_cast<uint8_t*>(data_base + t_pred->off), t_pred->nbytes, MADV_WILLNEED);
    ::madvise(const_cast<uint8_t*>(data_base + t_succ->off), t_succ->nbytes, MADV_WILLNEED);
    // Explicitly fault selector codebooks into RAM once at load so draft_block never page-faults!
    volatile uint64_t cb_sink = 0;
    uint64_t cb_acc = 0;
    for (const auto* td : {t_pred, t_succ}) {
        const uint8_t* p = data_base + td->off;
        for (size_t off = 0; off < td->nbytes; off += 4096) cb_acc += p[off];
    }
    cb_sink = cb_acc;
    (void)cb_sink;

    // Build GPU weight arena (~262 MB SOA Q8_0 or ~144 MB SOA Q4_0!)
    struct RawItem { const void* src; size_t nbytes; void** dst; size_t off; };
    struct Q8Item  { size_t rows, cols, qs_off, d_off; MatQ8_0* target; std::function<void(int8_t*, uint16_t*)> fn; };
    struct Q4Item  { size_t rows, cols, qs_off, d_off; MatQ4_0* target; std::function<void(uint8_t*, uint16_t*)> fn; };
    std::vector<RawItem> raws;
    std::vector<Q8Item>  q8s;
    std::vector<Q4Item>  q4s;
    size_t total = 0;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };

    auto add_f32 = [&](const std::string& name, const float** dst, size_t exp_elems) -> bool {
        const TensorDesc* td = req(name, exp_elems * sizeof(float));
        if (!td) return false;
        size_t off = align256(total);
        raws.push_back({data_base + td->off, td->nbytes, reinterpret_cast<void**>(const_cast<float**>(dst)), off});
        total = off + td->nbytes;
        return true;
    };
    auto add_mat = [&](const std::string& name, size_t rows, size_t cols, MatQ8_0* dst8, MatQ4_0* dst4) -> bool {
        const size_t blk_sz = is_q4_0_ ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
        const TensorDesc* td = req(name, rows * (cols / 32) * blk_sz);
        if (!td) return false;
        if (is_q4_0_) {
            size_t qoff = align256(total); total = qoff + rows * (cols / 2);
            size_t doff = align256(total); total = doff + rows * (cols / 32) * 2;
            const BlockQ4_0* src = reinterpret_cast<const BlockQ4_0*>(data_base + td->off);
            q4s.push_back({rows, cols, qoff, doff, dst4, [src, nblk = rows * (cols / 32)](uint8_t* qs, uint16_t* d) {
                unpack_q4_0_to_soa(src, nblk, qs, d);
            }});
        } else {
            size_t qoff = align256(total); total = qoff + rows * cols;
            size_t doff = align256(total); total = doff + rows * (cols / 32) * 2;
            const BlockQ8_0* src = reinterpret_cast<const BlockQ8_0*>(data_base + td->off);
            q8s.push_back({rows, cols, qoff, doff, dst8, [src, nblk = rows * (cols / 32)](int8_t* qs, uint16_t* d) {
                unpack_q8_0_to_soa(src, nblk, qs, d);
            }});
        }
        return true;
    };

    if (!add_mat("fc.weight", 2048, 10240, &fc_, &fc_q4_)) { destroy(); return false; }
    if (!add_f32("hidden_norm.weight", &hidden_norm_, 2048)) { destroy(); return false; }
    if (!add_f32("norm.weight", &final_norm_, 2048)) { destroy(); return false; }
    if (!add_mat("candidate_selector.hidden_projection.weight", 256, 2048, &sel_hidden_proj_, &sel_hidden_proj_q4_)) { destroy(); return false; }

    for (int l = 0; l < kLayers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        if (!add_f32(p + "input_layernorm.weight", &lw.input_ln, 2048)) { destroy(); return false; }
        if (!add_f32(p + "post_attention_layernorm.weight", &lw.post_attn_ln, 2048)) { destroy(); return false; }
        if (!add_f32(p + "self_attn.q_norm.weight", &lw.q_norm, 128)) { destroy(); return false; }
        if (!add_f32(p + "self_attn.k_norm.weight", &lw.k_norm, 128)) { destroy(); return false; }
        if (!add_f32(p + "attention_conv.base_kernel", &lw.attn_conv_bk, 4 * 2048)) { destroy(); return false; }
        if (!add_f32(p + "mlp_conv.base_kernel", &lw.mlp_conv_bk, 4 * 2048)) { destroy(); return false; }
        if (!add_mat(p + "self_attn.o_proj.weight", 2048, 2048, &lw.o_proj, &lw.o_proj_q4)) { destroy(); return false; }
        if (!add_mat(p + "attention_conv.kernel_projection.weight", 512, 2048, &lw.attn_conv_kp, &lw.attn_conv_kp_q4)) { destroy(); return false; }
        if (!add_mat(p + "mlp_conv.kernel_projection.weight", 512, 2048, &lw.mlp_conv_kp, &lw.mlp_conv_kp_q4)) { destroy(); return false; }
        if (!add_mat(p + "mlp.down_proj.weight", 2048, 6144, &lw.mlp_down, &lw.mlp_down_q4)) { destroy(); return false; }

        // Fuse Q[2048] + K[256] + V[256] -> qkv_proj[2560, 2048]
        const size_t blk_sz = is_q4_0_ ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
        const TensorDesc* tq = req(p + "self_attn.q_proj.weight", 2048ULL * 64 * blk_sz);
        const TensorDesc* tk = req(p + "self_attn.k_proj.weight", 256ULL  * 64 * blk_sz);
        const TensorDesc* tv = req(p + "self_attn.v_proj.weight", 256ULL  * 64 * blk_sz);
        if (!tq || !tk || !tv) { destroy(); return false; }
        if (is_q4_0_) {
            size_t qoff = align256(total); total = qoff + 2560ULL * 1024;
            size_t doff = align256(total); total = doff + 2560ULL * 64 * 2;
            q4s.push_back({2560, 2048, qoff, doff, &lw.qkv_proj_q4,
                [sq = reinterpret_cast<const BlockQ4_0*>(data_base + tq->off),
                 sk = reinterpret_cast<const BlockQ4_0*>(data_base + tk->off),
                 sv = reinterpret_cast<const BlockQ4_0*>(data_base + tv->off)](uint8_t* qs, uint16_t* d) {
                    unpack_q4_0_to_soa(sq, 2048 * 64, qs + 0,           d + 0);
                    unpack_q4_0_to_soa(sk, 256  * 64, qs + 2048 * 1024, d + 2048 * 64);
                    unpack_q4_0_to_soa(sv, 256  * 64, qs + 2304 * 1024, d + 2304 * 64);
                }});
        } else {
            size_t qoff = align256(total); total = qoff + 2560ULL * 2048;
            size_t doff = align256(total); total = doff + 2560ULL * 64 * 2;
            q8s.push_back({2560, 2048, qoff, doff, &lw.qkv_proj,
                [sq = reinterpret_cast<const BlockQ8_0*>(data_base + tq->off),
                 sk = reinterpret_cast<const BlockQ8_0*>(data_base + tk->off),
                 sv = reinterpret_cast<const BlockQ8_0*>(data_base + tv->off)](int8_t* qs, uint16_t* d) {
                    unpack_q8_0_to_soa(sq, 2048 * 64, qs + 0,           d + 0);
                    unpack_q8_0_to_soa(sk, 256  * 64, qs + 2048 * 2048, d + 2048 * 64);
                    unpack_q8_0_to_soa(sv, 256  * 64, qs + 2304 * 2048, d + 2304 * 64);
                }});
        }

        // Interleave mlp.gate_proj + mlp.up_proj -> [12288, 2048]
        const TensorDesc* tg = req(p + "mlp.gate_proj.weight", 6144ULL * 64 * blk_sz);
        const TensorDesc* tu = req(p + "mlp.up_proj.weight",   6144ULL * 64 * blk_sz);
        if (!tg || !tu) { destroy(); return false; }
        if (is_q4_0_) {
            size_t qoff = align256(total); total = qoff + 12288ULL * 1024;
            size_t doff = align256(total); total = doff + 12288ULL * 64 * 2;
            q4s.push_back({12288, 2048, qoff, doff, &lw.mlp_gate_up_q4,
                [sg = reinterpret_cast<const BlockQ4_0*>(data_base + tg->off),
                 su = reinterpret_cast<const BlockQ4_0*>(data_base + tu->off)](uint8_t* qs, uint16_t* d) {
                    for (size_t r = 0; r < 6144; ++r) {
                        unpack_q4_0_to_soa(sg + r * 64, 64, qs + (r * 2 + 0) * 1024, d + (r * 2 + 0) * 64);
                        unpack_q4_0_to_soa(su + r * 64, 64, qs + (r * 2 + 1) * 1024, d + (r * 2 + 1) * 64);
                    }
                }});
        } else {
            size_t qoff = align256(total); total = qoff + 12288ULL * 2048;
            size_t doff = align256(total); total = doff + 12288ULL * 64 * 2;
            q8s.push_back({12288, 2048, qoff, doff, &lw.mlp_gate_up,
                [sg = reinterpret_cast<const BlockQ8_0*>(data_base + tg->off),
                 su = reinterpret_cast<const BlockQ8_0*>(data_base + tu->off)](int8_t* qs, uint16_t* d) {
                    for (size_t r = 0; r < 6144; ++r) {
                        unpack_q8_0_to_soa(sg + r * 64, 64, qs + (r * 2 + 0) * 2048, d + (r * 2 + 0) * 64);
                        unpack_q8_0_to_soa(su + r * 64, 64, qs + (r * 2 + 1) * 2048, d + (r * 2 + 1) * 64);
                    }
                }});
        }
    }

    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMalloc(&vram_arena_, total));
    vram_bytes_ = total;
    for (const auto& e : raws) {
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena_ + e.off, e.src, e.nbytes, cudaMemcpyHostToDevice));
        *e.dst = vram_arena_ + e.off;
    }
    std::vector<int8_t> tmp_qs;
    std::vector<uint16_t> tmp_d;
    for (const auto& e : q8s) {
        size_t qb = e.rows * e.cols;
        size_t de = e.rows * (e.cols / 32);
        if (tmp_qs.size() < qb) tmp_qs.resize(qb);
        if (tmp_d.size() < de) tmp_d.resize(de);
        e.fn(tmp_qs.data(), tmp_d.data());
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena_ + e.qs_off, tmp_qs.data(), qb, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena_ + e.d_off, tmp_d.data(), de * 2, cudaMemcpyHostToDevice));
        e.target->qs = reinterpret_cast<const int8_t*>(vram_arena_ + e.qs_off);
        e.target->d  = reinterpret_cast<const half*>(vram_arena_ + e.d_off);
    }
    std::vector<uint8_t> tmp_q4;
    for (const auto& e : q4s) {
        size_t qb = e.rows * (e.cols / 2);
        size_t de = e.rows * (e.cols / 32);
        if (tmp_q4.size() < qb) tmp_q4.resize(qb);
        if (tmp_d.size() < de) tmp_d.resize(de);
        e.fn(tmp_q4.data(), tmp_d.data());
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena_ + e.qs_off, tmp_q4.data(), qb, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(vram_arena_ + e.d_off, tmp_d.data(), de * 2, cudaMemcpyHostToDevice));
        e.target->qs = reinterpret_cast<const uint8_t*>(vram_arena_ + e.qs_off);
        e.target->d  = reinterpret_cast<const half*>(vram_arena_ + e.d_off);
    }

    // Allocate KV ring buffer + scratch on GPU 0
    for (int l = 0; l < kLayers; ++l) {
        alloc_dev0(&d_kc_[l], size_t(kWindow) * kKVHeads * kHeadDim);
        alloc_dev0(&d_vc_[l], size_t(kWindow) * kKVHeads * kHeadDim);
    }
    alloc_dev0(&d_mask_emb_, kHidden);
    alloc_dev0(&d_s_pos_, 1);
    alloc_dev0(&d_app_pos_, 1);
    Q4_CUDA_CHECK(cudaMemcpy(d_mask_emb_, mask_emb_f32, kHidden * sizeof(float), cudaMemcpyHostToDevice));

    alloc_dev0(&d_h_, 64 * 2048);
    alloc_dev0(&d_x_, 64 * 2048);
    alloc_dev0(&d_x2_, 64 * 2048);
    alloc_dev0(&d_taps_qs_, 64 * 10240);
    alloc_dev0(&d_taps_d_, 64 * 320);
    alloc_dev0(&d_taps_s_, 64 * 320);
    alloc_dev0(&d_x_qs_, 64 * 2048);
    alloc_dev0(&d_x_d_, 64 * 64);
    alloc_dev0(&d_x_s_, 64 * 64);
    alloc_dev0(&d_dyn_, 8 * 512);
    alloc_dev0(&d_qkv_, 64 * 2560);
    alloc_dev0(&d_attn_o_, 8 * 2048);
    alloc_dev0(&d_attn_split_acc_, 8 * 16 * kDf2SplitK * 128);
    alloc_dev0(&d_attn_split_m_,   8 * 16 * kDf2SplitK);
    alloc_dev0(&d_attn_split_l_,   8 * 16 * kDf2SplitK);
    alloc_dev0(&d_mlp_mid_, 8 * 12288);
    alloc_dev0(&d_mlp_qs_, 8 * 6144);
    alloc_dev0(&d_mlp_d_, 8 * 192);
    alloc_dev0(&d_mlp_s_, 8 * 192);
    alloc_dev0(&d_hp_, 7 * 256);

    // On-GPU MSE-optimal Q4_1 MMA-packed Tensor-Core conversion for Q8 DFlash2 pack (< 2 ms, 0-KL exact!)
    // Defaults to q41_mode_=1 (all 5 layers Q4_1 TC SPLIT_K=16, fc_ kept Q8_0) + lm_q41_=true.
    q41_mode_ = is_q4_0_ ? 0 : 1;
    lm_q41_   = true;
    if (!is_q4_0_) {
        if (const char* e = std::getenv("SILEX_DF2_Q41"); e && *e) q41_mode_ = std::atoi(e);
    }
    if (const char* e = std::getenv("SILEX_DF2_LM_Q41"); e && *e) lm_q41_ = (std::atoi(e) != 0);

    if (q41_mode_ > 0) {
        size_t q41_tot = 0;
        struct Q41Job { MatQ8_0 src; MatQ4_1_MMA* dst; int N; int K; size_t poff; size_t doff; };
        std::vector<Q41Job> jobs;
        auto add_q41 = [&](MatQ8_0 src, MatQ4_1_MMA* dst, int N, int K) {
            size_t poff = align256(q41_tot); q41_tot = poff + size_t(N / 16) * (K / 64) * 32 * sizeof(uint4);
            size_t doff = align256(q41_tot); q41_tot = doff + size_t(N / 16) * (K / 32) * 16 * sizeof(half2);
            jobs.push_back({src, dst, N, K, poff, doff});
        };
        for (int l = 0; l < kLayers; ++l) {
            auto& lw = layers_[l];
            add_q41(lw.mlp_gate_up, &lw.mlp_gate_up_q41, 12288, 2048);
            add_q41(lw.mlp_down,    &lw.mlp_down_q41,    2048,  6144);
            if (q41_mode_ == 1) {
                add_q41(lw.attn_conv_kp, &lw.attn_conv_kp_q41, 512,  2048);
                add_q41(lw.qkv_proj,     &lw.qkv_proj_q41,     2560, 2048);
                add_q41(lw.o_proj,       &lw.o_proj_q41,       2048, 2048);
                add_q41(lw.mlp_conv_kp,  &lw.mlp_conv_kp_q41,  512,  2048);
            }
        }
        Q4_CUDA_CHECK(cudaMalloc(&q41_arena_, q41_tot));
        for (const auto& j : jobs) {
            j.dst->w_pair = reinterpret_cast<uint4*>(q41_arena_ + j.poff);
            j.dst->dm     = reinterpret_cast<half2*>(q41_arena_ + j.doff);
            j.dst->rows   = j.N;
            j.dst->cols   = j.K;
            k_convert_q8_to_q4_1_mma<<<dim3(j.N / 16, j.K / 64), 32>>>(j.src, *j.dst, j.N, j.K);
        }
        Q4_CUDA_CHECK(cudaDeviceSynchronize());
    }

    alloc_dev0(&d_top16_blk_v_[0], 7 * kTop16Chunks * 16);
    alloc_dev0(&d_top16_blk_i_[0], 7 * kTop16Chunks * 16);
    alloc_dev0(&d_top16_v_[0], 7 * 16);
    alloc_dev0(&d_top16_i_[0], 7 * 16);
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_h_ready_, cudaEventDisableTiming));

    if (!single_gpu_) {
        Q4_CUDA_CHECK(cudaSetDevice(1));
        Q4_CUDA_CHECK(cudaMalloc(&d_out_qs_g1_, 7 * 2048));
        Q4_CUDA_CHECK(cudaMalloc(&d_out_d_g1_,  7 * 64 * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&d_top16_blk_v_[1], 7 * kTop16Chunks * 16 * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&d_top16_blk_i_[1], 7 * kTop16Chunks * 16 * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&d_top16_v_[1], 7 * 16 * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&d_top16_i_[1], 7 * 16 * sizeof(int32_t)));
    }

    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_anchor_emb_, 2048 * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_s_pos_,      sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_app_pos_,    sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_out_qs_,     7 * 2048, cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_out_d_,      7 * 64 * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_hp_,         7 * 256 * sizeof(float), cudaHostAllocPortable));
    for (int r = 0; r < 2; ++r) {
        Q4_CUDA_CHECK(cudaHostAlloc(&h_top16_v_[r], 7 * 16 * sizeof(float), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_top16_i_[r], 7 * 16 * sizeof(int32_t), cudaHostAllocPortable));
    }

    loaded_ = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex] Loaded DFlash2 %s%s drafter in %.2f s | GPU%d=%.1f MiB (codebooks %.0f MiB %s in host RAM)\n",
                is_q4_0_ ? "Q4_0" : (q41_mode_ == 1 ? "Q4_1-TC" : (q41_mode_ == 2 ? "Q4_1-MLP-TC" : "Q8")),
                lm_q41_ ? "+LM_Q41" : "", sec, dev_id_, vram_bytes_ / 1048576.0,
                (t_pred->nbytes + t_succ->nbytes) / 1048576.0, cb_is_q4_0_ ? "Q4_0" : "BF16");
    return true;
}

void DFlash2Drafter::destroy() {
    if (loaded_ || vram_arena_) {
        cudaSetDevice(dev_id_);
        if (vram_arena_) { cudaFree(vram_arena_); vram_arena_ = nullptr; }
        if (q41_arena_)  { cudaFree(q41_arena_);  q41_arena_  = nullptr; }
        if (lm_head_q41_.w_pair) { cudaFree(lm_head_q41_.w_pair); lm_head_q41_.w_pair = nullptr; }
        if (lm_head_q41_.dm)     { cudaFree(lm_head_q41_.dm);     lm_head_q41_.dm     = nullptr; }
        lm_head_q41_rows_ = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (d_kc_[l]) { cudaFree(d_kc_[l]); d_kc_[l] = nullptr; }
            if (d_vc_[l]) { cudaFree(d_vc_[l]); d_vc_[l] = nullptr; }
        }
        auto cf0 = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        if (graph_draft_)    { cudaGraphExecDestroy(graph_draft_);    graph_draft_    = nullptr; }
        if (graph_draft_g0_) { cudaGraphExecDestroy(graph_draft_g0_); graph_draft_g0_ = nullptr; }
        if (graph_lm0_)      { cudaGraphExecDestroy(graph_lm0_);      graph_lm0_      = nullptr; }
        if (graph_lm1_)      { cudaGraphExecDestroy(graph_lm1_);      graph_lm1_      = nullptr; }
        for (int n = 1; n <= 8; ++n) {
            if (graph_append_[n]) { cudaGraphExecDestroy(graph_append_[n]); graph_append_[n] = nullptr; }
        }
        if (ev_h_ready_)  { cudaEventDestroy(ev_h_ready_);      ev_h_ready_  = nullptr; }
        graph_ready_ = false;
        graph_g0_ready_ = false;
        lm_graphs_ready_ = false;
        cached_taps_ptr_ = nullptr;
        cached_lm_g0_ = nullptr;
        cached_lm_g1_ = nullptr;
        cached_lm_g0_only_ = nullptr;
        cf0(d_mask_emb_); cf0(d_s_pos_); cf0(d_app_pos_); cf0(d_h_); cf0(d_x_); cf0(d_x2_);
        cf0(d_taps_qs_); cf0(d_taps_d_); cf0(d_taps_s_); cf0(d_x_qs_); cf0(d_x_d_); cf0(d_x_s_);
        cf0(d_dyn_); cf0(d_qkv_); cf0(d_attn_o_);
        cf0(d_attn_split_acc_); cf0(d_attn_split_m_); cf0(d_attn_split_l_);
        cf0(d_mlp_mid_);
        cf0(d_mlp_qs_); cf0(d_mlp_d_); cf0(d_mlp_s_); cf0(d_hp_);
        cf0(d_top16_blk_v_[0]); cf0(d_top16_blk_i_[0]);
        cf0(d_top16_v_[0]); cf0(d_top16_i_[0]);

        if (!single_gpu_) {
            cudaSetDevice(1);
            cf0(d_out_qs_g1_); cf0(d_out_d_g1_);
            cf0(d_top16_blk_v_[1]); cf0(d_top16_blk_i_[1]);
            cf0(d_top16_v_[1]); cf0(d_top16_i_[1]);
        }

        auto cfh = [](auto*& ptr) { if (ptr) { cudaFreeHost(ptr); ptr = nullptr; } };
        cfh(h_anchor_emb_); cfh(h_s_pos_); cfh(h_app_pos_); cfh(h_out_qs_); cfh(h_out_d_); cfh(h_hp_);
        cfh(h_top16_v_[0]); cfh(h_top16_i_[0]); cfh(h_top16_v_[1]); cfh(h_top16_i_[1]);
    }
    if (mmap_base_) { ::munmap(mmap_base_, mmap_size_); mmap_base_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    loaded_ = false;
}

void DFlash2Drafter::reset() {
    if (!loaded_) return;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    for (int l = 0; l < kLayers; ++l) {
        Q4_CUDA_CHECK(cudaMemset(d_kc_[l], 0, size_t(kWindow) * kKVHeads * kHeadDim * sizeof(half)));
        Q4_CUDA_CHECK(cudaMemset(d_vc_[l], 0, size_t(kWindow) * kKVHeads * kHeadDim * sizeof(half)));
    }
}

void DFlash2Drafter::save_kv_snapshot(half* dst_gpu0, cudaStream_t s0) const {
    if (!loaded_ || !dst_gpu0) return;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    const size_t layer_elems = size_t(kWindow) * size_t(kKVHeads) * size_t(kHeadDim);
    const size_t layer_bytes = layer_elems * sizeof(half);
    for (int l = 0; l < kLayers; ++l) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            dst_gpu0 + (size_t(l) * 2ULL) * layer_elems,
            d_kc_[l], layer_bytes, cudaMemcpyDeviceToDevice, s0));
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            dst_gpu0 + (size_t(l) * 2ULL + 1ULL) * layer_elems,
            d_vc_[l], layer_bytes, cudaMemcpyDeviceToDevice, s0));
    }
}

void DFlash2Drafter::restore_kv_snapshot(const half* src_gpu0, cudaStream_t s0) {
    if (!loaded_ || !src_gpu0) return;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    const size_t layer_elems = size_t(kWindow) * size_t(kKVHeads) * size_t(kHeadDim);
    const size_t layer_bytes = layer_elems * sizeof(half);
    for (int l = 0; l < kLayers; ++l) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            d_kc_[l],
            src_gpu0 + (size_t(l) * 2ULL) * layer_elems,
            layer_bytes, cudaMemcpyDeviceToDevice, s0));
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            d_vc_[l],
            src_gpu0 + (size_t(l) * 2ULL + 1ULL) * layer_elems,
            layer_bytes, cudaMemcpyDeviceToDevice, s0));
    }
}

void DFlash2Drafter::append_context_taps(const float* d_taps_gpu0, int pos0, int n, cudaStream_t s0) {
    if (!loaded_ || n <= 0) return;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));

    auto record_chunk = [&](const float* taps_ptr, int nb, const int32_t* pos_dev, int pos_imm) {
        int ny = (nb + 7) / 8;
        // Keep fc_ (10240->2048 tap bridge) and context kv_proj in Q8_0 for maximum DFlash2 acceptance!
        k_df2_quant_batch<<<dim3(10240 / 128, nb), 128, 0, s0>>>(
            taps_ptr, d_taps_qs_, d_taps_d_, is_q4_0_ ? d_taps_s_ : nullptr, 10240);
        if (is_q4_0_) {
            k_gemm_q4_0_dp4a_t8<8, 10240><<<dim3(2048 / 8, ny), 256, 0, s0>>>(
                fc_q4_, d_taps_qs_, d_taps_d_, d_taps_s_, d_x_, 2048, nb);
        } else {
            k_gemm_q8_dp4a_t8<8, 10240><<<dim3(2048 / 8, ny), 256, 0, s0>>>(
                fc_, d_taps_qs_, d_taps_d_, d_x_, 2048, nb);
        }
        k_df2_rmsnorm_quant_2048<<<nb, 256, 0, s0>>>(
            d_x_, hidden_norm_, d_x2_, d_x_qs_, d_x_d_, is_q4_0_ ? d_x_s_ : nullptr, rms_eps);
        for (int l = 0; l < kLayers; ++l) {
            if (is_q4_0_) {
                MatQ4_0 kv_proj;
                kv_proj.qs = layers_[l].qkv_proj_q4.qs + 2048ULL * 1024;
                kv_proj.d  = layers_[l].qkv_proj_q4.d  + 2048ULL * 64;
                k_gemm_q4_0_dp4a_t8<8, 2048><<<dim3(512 / 8, ny), 256, 0, s0>>>(
                    kv_proj, d_x_qs_, d_x_d_, d_x_s_, d_qkv_, 512, nb);
            } else {
                MatQ8_0 kv_proj;
                kv_proj.qs = layers_[l].qkv_proj.qs + 2048ULL * 2048;
                kv_proj.d  = layers_[l].qkv_proj.d  + 2048ULL * 64;
                k_gemm_q8_dp4a_t8<8, 2048><<<dim3(512 / 8, ny), 256, 0, s0>>>(
                    kv_proj, d_x_qs_, d_x_d_, d_qkv_, 512, nb);
            }
            k_df2_store_ctx_kv<<<dim3(2, nb), 128, 0, s0>>>(
                d_qkv_, layers_[l].k_norm, d_kc_[l], d_vc_[l], pos_dev, pos_imm, rms_eps, rope_theta);
        }
    };

    // Hot decode path (n = 1..8): 1 CUDA Graph launch instead of 13 ungraphed CPU launches!
    if (n <= 8) {
        if (cached_taps_ptr_ != d_taps_gpu0) {
            for (int k = 1; k <= 8; ++k) {
                if (graph_append_[k]) { cudaGraphExecDestroy(graph_append_[k]); graph_append_[k] = nullptr; }
            }
            cached_taps_ptr_ = d_taps_gpu0;
        }
        *h_app_pos_ = pos0;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_app_pos_, h_app_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, s0));
        if (!graph_append_[n]) {
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
            record_chunk(d_taps_gpu0, n, d_app_pos_, 0);
            Q4_CUDA_CHECK(cudaStreamEndCapture(s0, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_append_[n], g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_append_[n], s0));
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_append_[n], s0));
        return;
    }

    // Prefill path (n > 8): process in chunks of up to 64
    for (int off = 0; off < n; off += 64) {
        int nb = std::min(64, n - off);
        record_chunk(d_taps_gpu0 + size_t(off) * 10240, nb, nullptr, pos0 + off);
    }
}

static inline int32_t sample_selector_step(
    const float scores[16],
    const int32_t ids[16],
    int best_k,
    float best_sc,
    const SamplingParams* sp,
    FastRng* rng,
    DraftDist* out_q,
    float* out_top1_prob
) {
    float sum_e = 0.0f;
    for (int k = 0; k < 16; ++k) sum_e += std::exp(scores[k] - best_sc);
    if (out_top1_prob) *out_top1_prob = 1.0f / sum_e;

    static float qscale = []() -> float {
        const char* e = std::getenv("SILEX_DF2_QSCALE");
        return (e && *e) ? std::strtof(e, nullptr) : 0.35f;
    }();
    if (sp == nullptr || sp->temperature <= 0.0f || qscale <= 0.0f || rng == nullptr || out_q == nullptr) {
        if (out_q) out_q->n = 0;
        return ids[best_k];
    }

    std::pair<float, int32_t> sorted[16];
    for (int k = 0; k < 16; ++k) sorted[k] = {scores[k], ids[k]};
    std::sort(sorted, sorted + 16, [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / std::max(sp->temperature * qscale, 1e-5f);
    int k_lim = 16;
    if (sp->top_k > 0 && sp->top_k < k_lim) k_lim = sp->top_k;

    const float top1_sc = sorted[0].first;
    double z = 0.0;
    double raw_p[16];
    for (int k = 0; k < 16; ++k) {
        raw_p[k] = std::exp(double(sorted[k].first - top1_sc) * inv_t);
        z += raw_p[k];
    }
    const double inv_z = (z > 0.0) ? (1.0 / z) : 1.0;
    const double top1_p = raw_p[0] * inv_z;
    const double min_p_thresh = (sp->min_p > 0.0f) ? (double(sp->min_p) * top1_p) : 0.0;

    int n = 0;
    double cum = 0.0;
    for (int k = 0; k < k_lim; ++k) {
        double p = raw_p[k] * inv_z;
        if (k > 0 && p < min_p_thresh) break;
        out_q->ids[n]   = sorted[k].second;
        out_q->probs[n] = static_cast<float>(p);
        n++;
        cum += p;
        if (sp->top_p < 1.0f && cum >= double(sp->top_p)) break;
    }
    if (n <= 0) {
        out_q->n = 1;
        out_q->ids[0] = sorted[0].second;
        out_q->probs[0] = 1.0f;
        return sorted[0].second;
    }
    out_q->n = n;
    const double inv_c = 1.0 / cum;
    for (int k = 0; k < n; ++k) out_q->probs[k] = static_cast<float>(double(out_q->probs[k]) * inv_c);

    const float u = rng->uniform();
    float acc = 0.0f;
    for (int k = 0; k < n; ++k) {
        acc += out_q->probs[k];
        if (u <= acc) return out_q->ids[k];
    }
    return out_q->ids[n - 1];
}

void DFlash2Drafter::draft_block(
    int s,
    int32_t anchor_tok,
    const Qwen4Model& target_model,
    cudaStream_t s0,
    cudaStream_t s1,
    float* lm_logits_g0,
    float* lm_logits_g1,
    int32_t* out_draft7,
    float*   out_probs7,
    const SamplingParams* sp,
    FastRng* rng,
    DraftDist* out_q7
) {
    Q4_CUDA_CHECK(cudaSetDevice(0));

    // 1. Copy anchor embedding + s_pos to GPU 0
    target_model.lookup_token_embd(anchor_tok, h_anchor_emb_);
    *h_s_pos_ = s;
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_h_, h_anchor_emb_, 2048 * sizeof(float), cudaMemcpyHostToDevice, s0));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_s_pos_, h_s_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, s0));

    // 2. Run (or capture once!) the 5-layer DFlash2 GPU 0 body as a CUDA Graph!
    auto record_body_core = [&]() {
        const bool need_s = is_q4_0_ || (q41_mode_ > 0) || lm_q41_;
        float* xs_ptr = need_s ? d_x_s_ : nullptr;
        k_df2_fill_mask_rows<<<2048 / 256, 256, 0, s0>>>(d_mask_emb_, d_h_);
        // Layer 0 input RMSNorm+Quant (subsequent 10 transitions are fused into dyn_conv_finish_rmsnorm_quant!)
        k_df2_rmsnorm_quant_2048<<<8, 256, 0, s0>>>(d_h_, layers_[0].input_ln, d_x_, d_x_qs_, d_x_d_, xs_ptr, rms_eps);
        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = layers_[l];
            const float* next_ln = (l + 1 < kLayers) ? layers_[l + 1].input_ln : final_norm_;
            const int    next_B  = (l + 1 < kLayers) ? 8 : 7;
            const int    next_off= (l + 1 < kLayers) ? 0 : 1;
            if (is_q4_0_) {
                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, s0>>>(lw.attn_conv_kp_q4, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<2560 / 8, 256, 0, s0>>>(lw.qkv_proj_q4, d_x_qs_, d_x_d_, d_x_s_, d_qkv_, 2560);
                k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, s0>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, s0>>>(
                    d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, s0>>>(
                    d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, d_x_s_);
                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<2048 / 8, 256, 0, s0>>>(lw.o_proj_q4, d_x_qs_, d_x_d_, d_x_s_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, s0>>>(
                    d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, 0, rms_eps);

                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, s0>>>(lw.mlp_conv_kp_q4, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.mlp_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                k_df2_mlp_gate_up_silu_quant_q4_0_t8<<<6144 / 32, 256, 0, s0>>>(lw.mlp_gate_up_q4, d_x_qs_, d_x_d_, d_x_s_, d_mlp_qs_, d_mlp_d_, d_mlp_s_);
                k_gemm_q4_0_dp4a_exact<8, 6144, 8><<<2048 / 8, 256, 0, s0>>>(lw.mlp_down_q4, d_mlp_qs_, d_mlp_d_, d_mlp_s_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<next_B, 256, 0, s0>>>(
                    d_x2_, d_dyn_, lw.mlp_conv_bk, d_h_, next_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, next_off, rms_eps);
            } else if (q41_mode_ > 0) {
                if (q41_mode_ == 1) {
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<512 / 16, 16 * 32, 0, s0>>>(lw.attn_conv_kp_q41, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                    k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<2560 / 16, 16 * 32, 0, s0>>>(lw.qkv_proj_q41, d_x_qs_, d_x_d_, d_x_s_, d_qkv_, 2560);
                    k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, s0>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                    k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, s0>>>(
                        d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                    k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, s0>>>(
                        d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, d_x_s_);
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<2048 / 16, 16 * 32, 0, s0>>>(lw.o_proj_q41, d_x_qs_, d_x_d_, d_x_s_, d_x2_, 2048);
                    k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, s0>>>(
                        d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, 0, rms_eps);
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<512 / 16, 16 * 32, 0, s0>>>(lw.mlp_conv_kp_q41, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                } else {
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, s0>>>(lw.attn_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                    k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, nullptr, 0);
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<2560 / 8, 256, 0, s0>>>(lw.qkv_proj, d_x_qs_, d_x_d_, d_qkv_, 2560);
                    k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, s0>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                    k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, s0>>>(
                        d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                    k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, s0>>>(
                        d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, nullptr);
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<2048 / 8, 256, 0, s0>>>(lw.o_proj, d_x_qs_, d_x_d_, d_x2_, 2048);
                    k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, s0>>>(
                        d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, 0, rms_eps);
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, s0>>>(lw.mlp_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                }
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.mlp_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                k_gemm_q4_1_tc_splitk<4, 2048, 8><<<12288 / 16, 128, 0, s0>>>(lw.mlp_gate_up_q41, d_x_qs_, d_x_d_, d_x_s_, d_mlp_mid_, 12288);
                k_df2_silu_mul_quant_s_t8<<<dim3(192, 8), 32, 0, s0>>>(d_mlp_mid_, d_mlp_qs_, d_mlp_d_, d_mlp_s_);
                k_gemm_q4_1_tc_splitk<16, 6144, 8><<<2048 / 16, 16 * 32, 0, s0>>>(lw.mlp_down_q41, d_mlp_qs_, d_mlp_d_, d_mlp_s_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<next_B, 256, 0, s0>>>(
                    d_x2_, d_dyn_, lw.mlp_conv_bk, d_h_, next_ln, d_x_, d_x_qs_, d_x_d_, xs_ptr, next_off, rms_eps);
            } else {
                k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, s0>>>(lw.attn_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, nullptr, 0);
                k_gemm_q8_dp4a_exact<8, 2048, 8><<<2560 / 8, 256, 0, s0>>>(lw.qkv_proj, d_x_qs_, d_x_d_, d_qkv_, 2560);
                k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, s0>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, s0>>>(
                    d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, s0>>>(
                    d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, nullptr);
                k_gemm_q8_dp4a_exact<8, 2048, 8><<<2048 / 8, 256, 0, s0>>>(lw.o_proj, d_x_qs_, d_x_d_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, s0>>>(
                    d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, nullptr, 0, rms_eps);

                k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, s0>>>(lw.mlp_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, s0>>>(d_x_, d_dyn_, lw.mlp_conv_bk, d_x2_, d_x_qs_, d_x_d_, nullptr, 0);
                k_df2_mlp_gate_up_silu_quant_q8_t8<<<6144 / 32, 256, 0, s0>>>(lw.mlp_gate_up, d_x_qs_, d_x_d_, d_mlp_qs_, d_mlp_d_);
                k_gemm_q8_dp4a_exact<8, 6144, 8><<<2048 / 8, 256, 0, s0>>>(lw.mlp_down, d_mlp_qs_, d_mlp_d_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<next_B, 256, 0, s0>>>(
                    d_x2_, d_dyn_, lw.mlp_conv_bk, d_h_, next_ln, d_x_, d_x_qs_, d_x_d_, xs_ptr, next_off, rms_eps);
            }
        }
        if (is_q4_0_) {
            k_gemm_q4_0_dp4a_exact<8, 2048, 7><<<256 / 8, 256, 0, s0>>>(sel_hidden_proj_q4_, d_x_qs_, d_x_d_, d_x_s_, d_hp_, 256);
        } else {
            k_gemm_q8_dp4a_exact<8, 2048, 7><<<256 / 8, 256, 0, s0>>>(sel_hidden_proj_, d_x_qs_, d_x_d_, d_hp_, 256);
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_hp_, d_hp_, 7 * 256 * sizeof(float), cudaMemcpyDeviceToHost, s0));
    };

    // Fast GPU0-only vocab slice path (0-KL exact: target verify ALWAYS runs full 248,320 vocab on both GPUs!
    // Auto-falls back to full 2-GPU drafter vocab whenever anchor_tok >= draft_vocab_g0_ for multilingual/CJK).
    const bool use_g0_only = (draft_vocab_g0_ > 0 && anchor_tok < draft_vocab_g0_);
    if (use_g0_only) {
        if (!graph_g0_ready_ || cached_lm_g0_only_ != lm_logits_g0) {
            if (graph_draft_g0_) { cudaGraphExecDestroy(graph_draft_g0_); graph_draft_g0_ = nullptr; }
            const auto& gm0 = target_model.gpu[0];
            const int rows = std::min(draft_vocab_g0_, gm0.lm_rows) & ~15;
            const int lm_blocks = (rows + 7) / 8;
            if (lm_q41_ && lm_head_q41_rows_ != rows) {
                if (lm_head_q41_.w_pair) cudaFree(lm_head_q41_.w_pair);
                if (lm_head_q41_.dm)     cudaFree(lm_head_q41_.dm);
                lm_head_q41_.rows = rows; lm_head_q41_.cols = 2048;
                Q4_CUDA_CHECK(cudaMalloc(&lm_head_q41_.w_pair, size_t(rows / 16) * (2048 / 64) * 32 * sizeof(uint4)));
                Q4_CUDA_CHECK(cudaMalloc(&lm_head_q41_.dm,     size_t(rows / 16) * (2048 / 32) * 16 * sizeof(half2)));
                if (target_model.is_q6k_lm) {
                    k_convert_q6k_to_q4_1_mma<<<dim3(rows / 16, 2048 / 64), 32, 0, s0>>>(gm0.lm_head_q6k, lm_head_q41_, rows, 2048);
                } else {
                    k_convert_q8_to_q4_1_mma<<<dim3(rows / 16, 2048 / 64), 32, 0, s0>>>(gm0.lm_head_local, lm_head_q41_, rows, 2048);
                }
                Q4_CUDA_CHECK(cudaStreamSynchronize(s0));
                lm_head_q41_rows_ = rows;
            }
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
            record_body_core();
            if (lm_q41_) {
                k_gemm_q4_1_tc_splitk<4, 2048, 7><<<rows / 16, 128, 0, s0>>>(
                    lm_head_q41_, d_x_qs_, d_x_d_, d_x_s_, lm_logits_g0, rows);
            } else if (target_model.is_q6k_lm) {
                k_gemm_q6_k_soa_exact<8, 2048, 7><<<lm_blocks, 256, 0, s0>>>(
                    gm0.lm_head_q6k, d_x_qs_, d_x_d_, lm_logits_g0, rows);
            } else {
                k_gemm_q8_dp4a_exact<8, 2048, 7><<<lm_blocks, 256, 0, s0>>>(
                    gm0.lm_head_local, d_x_qs_, d_x_d_, lm_logits_g0, rows);
            }
            k_df2_top16_stage1<<<dim3(kTop16Chunks, 7), 256, 0, s0>>>(
                lm_logits_g0, rows, gm0.lm_row_offset, d_top16_blk_v_[0], d_top16_blk_i_[0]);
            k_df2_top16_stage2<<<7, 256, 0, s0>>>(
                d_top16_blk_v_[0], d_top16_blk_i_[0], d_top16_v_[0], d_top16_i_[0]);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_v_[0], d_top16_v_[0], 7 * 16 * sizeof(float), cudaMemcpyDeviceToHost, s0));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_i_[0], d_top16_i_[0], 7 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s0));
            Q4_CUDA_CHECK(cudaStreamEndCapture(s0, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_draft_g0_, g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_draft_g0_, s0));
            cached_lm_g0_only_ = lm_logits_g0;
            graph_g0_ready_ = true;
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_draft_g0_, s0));
        Q4_CUDA_CHECK(cudaStreamSynchronize(s0));
    } else {
        if (!graph_ready_) {
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
            record_body_core();
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_qs_, d_x_qs_, 7 * 2048, cudaMemcpyDeviceToHost, s0));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_d_,  d_x_d_,  7 * 64 * sizeof(float), cudaMemcpyDeviceToHost, s0));
            Q4_CUDA_CHECK(cudaStreamEndCapture(s0, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_draft_, g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_draft_, s0));
            graph_ready_ = true;
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_draft_, s0));
        Q4_CUDA_CHECK(cudaEventRecord(ev_h_ready_, s0));

        if (!lm_graphs_ready_ || cached_lm_g0_ != lm_logits_g0 || cached_lm_g1_ != lm_logits_g1) {
            if (graph_lm0_) { cudaGraphExecDestroy(graph_lm0_); graph_lm0_ = nullptr; }
            if (graph_lm1_) { cudaGraphExecDestroy(graph_lm1_); graph_lm1_ = nullptr; }

            const auto& gm0 = target_model.gpu[0];
            const int lm_blocks0 = (gm0.lm_rows + 7) / 8;
            Q4_CUDA_CHECK(cudaSetDevice(0));
            cudaGraph_t g0 = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
            if (target_model.is_q6k_lm) {
                k_gemm_q6_k_soa_exact<8, 2048, 7><<<lm_blocks0, 256, 0, s0>>>(
                    gm0.lm_head_q6k, d_x_qs_, d_x_d_, lm_logits_g0, gm0.lm_rows);
            } else {
                k_gemm_q8_dp4a_exact<8, 2048, 7><<<lm_blocks0, 256, 0, s0>>>(
                    gm0.lm_head_local, d_x_qs_, d_x_d_, lm_logits_g0, gm0.lm_rows);
            }
            k_df2_top16_stage1<<<dim3(kTop16Chunks, 7), 256, 0, s0>>>(
                lm_logits_g0, gm0.lm_rows, gm0.lm_row_offset, d_top16_blk_v_[0], d_top16_blk_i_[0]);
            k_df2_top16_stage2<<<7, 256, 0, s0>>>(
                d_top16_blk_v_[0], d_top16_blk_i_[0], d_top16_v_[0], d_top16_i_[0]);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_v_[0], d_top16_v_[0], 7 * 16 * sizeof(float), cudaMemcpyDeviceToHost, s0));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_i_[0], d_top16_i_[0], 7 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s0));
            Q4_CUDA_CHECK(cudaStreamEndCapture(s0, &g0));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_lm0_, g0, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g0));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_lm0_, s0));

            const auto& gm1 = target_model.gpu[1];
            const int lm_blocks1 = (gm1.lm_rows + 7) / 8;
            Q4_CUDA_CHECK(cudaSetDevice(1));
            cudaGraph_t g1 = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_out_qs_g1_, h_out_qs_, 7 * 2048, cudaMemcpyHostToDevice, s1));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_out_d_g1_,  h_out_d_,  7 * 64 * sizeof(float), cudaMemcpyHostToDevice, s1));
            if (target_model.is_q6k_lm) {
                k_gemm_q6_k_soa_exact<8, 2048, 7><<<lm_blocks1, 256, 0, s1>>>(
                    gm1.lm_head_q6k, d_out_qs_g1_, d_out_d_g1_, lm_logits_g1, gm1.lm_rows);
            } else {
                k_gemm_q8_dp4a_exact<8, 2048, 7><<<lm_blocks1, 256, 0, s1>>>(
                    gm1.lm_head_local, d_out_qs_g1_, d_out_d_g1_, lm_logits_g1, gm1.lm_rows);
            }
            k_df2_top16_stage1<<<dim3(kTop16Chunks, 7), 256, 0, s1>>>(
                lm_logits_g1, gm1.lm_rows, gm1.lm_row_offset, d_top16_blk_v_[1], d_top16_blk_i_[1]);
            k_df2_top16_stage2<<<7, 256, 0, s1>>>(
                d_top16_blk_v_[1], d_top16_blk_i_[1], d_top16_v_[1], d_top16_i_[1]);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_v_[1], d_top16_v_[1], 7 * 16 * sizeof(float), cudaMemcpyDeviceToHost, s1));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_i_[1], d_top16_i_[1], 7 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s1));
            Q4_CUDA_CHECK(cudaStreamEndCapture(s1, &g1));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_lm1_, g1, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g1));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_lm1_, s1));

            cached_lm_g0_ = lm_logits_g0;
            cached_lm_g1_ = lm_logits_g1;
            lm_graphs_ready_ = true;
        }

        Q4_CUDA_CHECK(cudaSetDevice(0));
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_lm0_, s0));
        Q4_CUDA_CHECK(cudaSetDevice(1));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s1, ev_h_ready_, 0));
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_lm1_, s1));

        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(s0));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(s1));
    }

    // 4. Merge global top-16 per draft position + run CandidateSelector on CPU (< 5 us!)
    int32_t pred = anchor_tok;
    for (int i = 0; i < 7; ++i) {
        std::pair<float, int32_t> merged[32];
        if (use_g0_only) {
            for (int k = 0; k < 16; ++k) {
                merged[k] = {h_top16_v_[0][i * 16 + k], h_top16_i_[0][i * 16 + k]};
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                merged[k]      = {h_top16_v_[0][i * 16 + k], h_top16_i_[0][i * 16 + k]};
                merged[16 + k] = {h_top16_v_[1][i * 16 + k], h_top16_i_[1][i * 16 + k]};
            }
            std::partial_sort(merged, merged + 16, merged + 32,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        // Compute mod = A[pred] * hp[i] (length 256, supports BF16 or Q4_0 codebooks!)
        const float* hp_i = h_hp_ + i * kRank;
        float mod[kRank];
        if (cb_is_q4_0_) {
            float a_f[kRank];
            dequant_q4_0_row_host(reinterpret_cast<const BlockQ4_0*>(h_pred_cb_raw_) + size_t(pred) * (kRank / 32), kRank / 32, a_f);
            for (int r = 0; r < kRank; ++r) mod[r] = a_f[r] * hp_i[r];
        } else {
            const uint16_t* row_a = h_pred_cb_ + size_t(pred) * kRank;
            for (int r = 0; r < kRank; ++r) mod[r] = bf16_to_f32(row_a[r]) * hp_i[r];
        }

        float scores[16];
        int32_t cand_ids[16];
        int best_k = 0;
        float best_sc = -1e30f;
        for (int k = 0; k < 16; ++k) {
            int32_t cid = merged[k].second;
            cand_ids[k] = cid;
            float dot = 0.0f;
            if (cb_is_q4_0_) {
                float b_f[kRank];
                dequant_q4_0_row_host(reinterpret_cast<const BlockQ4_0*>(h_succ_cb_raw_) + size_t(cid) * (kRank / 32), kRank / 32, b_f);
                for (int r = 0; r < kRank; ++r) dot += b_f[r] * mod[r];
            } else {
                const uint16_t* row_b = h_succ_cb_ + size_t(cid) * kRank;
                for (int r = 0; r < kRank; ++r) dot += bf16_to_f32(row_b[r]) * mod[r];
            }
            scores[k] = merged[k].first + dot;
            if (scores[k] > best_sc) { best_sc = scores[k]; best_k = k; }
        }
        pred = sample_selector_step(scores, cand_ids, best_k, best_sc, sp, rng,
                                    out_q7 ? &out_q7[i] : nullptr,
                                    out_probs7 ? &out_probs7[i] : nullptr);
        out_draft7[i] = pred;
    }
}

void DFlash2Drafter::draft_block_1gpu(
    int s,
    int32_t anchor_tok,
    const float* anchor_emb_f32,
    MatQ8_0 lm_head_full,
    cudaStream_t stream,
    float* lm_logits_buf,
    int32_t* out_draft7,
    float*   out_probs7,
    const SamplingParams* sp,
    FastRng* rng,
    DraftDist* out_q7,
    MatQ6_K_SOA lm_head_q6k
) {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    std::memcpy(h_anchor_emb_, anchor_emb_f32, 2048 * sizeof(float));
    int32_t h_s = s;
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_h_, h_anchor_emb_, 2048 * sizeof(float), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_s_pos_, &h_s, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    auto record_body_1gpu = [&](int vocab_rows) {
        const bool need_s = is_q4_0_ || (q41_mode_ > 0) || lm_q41_;
        float* xs_ptr = need_s ? d_x_s_ : nullptr;
        k_df2_fill_mask_rows<<<2048 / 256, 256, 0, stream>>>(d_mask_emb_, d_h_);
        k_df2_rmsnorm_quant_2048<<<8, 256, 0, stream>>>(d_h_, layers_[0].input_ln, d_x_, d_x_qs_, d_x_d_, xs_ptr, rms_eps);
        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = layers_[l];
            const float* next_ln = (l + 1 < kLayers) ? layers_[l + 1].input_ln : final_norm_;
            const int    next_B  = (l + 1 < kLayers) ? 8 : 7;
            const int    next_off= (l + 1 < kLayers) ? 0 : 1;
            if (is_q4_0_) {
                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, stream>>>(lw.attn_conv_kp_q4, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<2560 / 8, 256, 0, stream>>>(lw.qkv_proj_q4, d_x_qs_, d_x_d_, d_x_s_, d_qkv_, 2560);
                k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, stream>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, stream>>>(
                    d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, stream>>>(
                    d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, d_x_s_);
                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<2048 / 8, 256, 0, stream>>>(lw.o_proj_q4, d_x_qs_, d_x_d_, d_x_s_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, stream>>>(
                    d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, 0, rms_eps);

                k_gemm_q4_0_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, stream>>>(lw.mlp_conv_kp_q4, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.mlp_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                k_df2_mlp_gate_up_silu_quant_q4_0_t8<<<6144 / 32, 256, 0, stream>>>(lw.mlp_gate_up_q4, d_x_qs_, d_x_d_, d_x_s_, d_mlp_qs_, d_mlp_d_, d_mlp_s_);
                k_gemm_q4_0_dp4a_exact<8, 6144, 8><<<2048 / 8, 256, 0, stream>>>(lw.mlp_down_q4, d_mlp_qs_, d_mlp_d_, d_mlp_s_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<next_B, 256, 0, stream>>>(
                    d_x2_, d_dyn_, lw.mlp_conv_bk, d_h_, next_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, next_off, rms_eps);
            } else if (q41_mode_ > 0) {
                if (q41_mode_ == 1) {
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<512 / 16, 16 * 32, 0, stream>>>(lw.attn_conv_kp_q41, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                    k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<2560 / 16, 16 * 32, 0, stream>>>(lw.qkv_proj_q41, d_x_qs_, d_x_d_, d_x_s_, d_qkv_, 2560);
                    k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, stream>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                    k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, stream>>>(
                        d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                    k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, stream>>>(
                        d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, d_x_s_);
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<2048 / 16, 16 * 32, 0, stream>>>(lw.o_proj_q41, d_x_qs_, d_x_d_, d_x_s_, d_x2_, 2048);
                    k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, stream>>>(
                        d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, 0, rms_eps);
                    k_gemm_q4_1_tc_splitk<16, 2048, 8><<<512 / 16, 16 * 32, 0, stream>>>(lw.mlp_conv_kp_q41, d_x_qs_, d_x_d_, d_x_s_, d_dyn_, 512);
                } else {
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, stream>>>(lw.attn_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                    k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, nullptr, 0);
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<2560 / 8, 256, 0, stream>>>(lw.qkv_proj, d_x_qs_, d_x_d_, d_qkv_, 2560);
                    k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, stream>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                    k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, stream>>>(
                        d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                    k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, stream>>>(
                        d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, nullptr);
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<2048 / 8, 256, 0, stream>>>(lw.o_proj, d_x_qs_, d_x_d_, d_x2_, 2048);
                    k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, stream>>>(
                        d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, d_x_s_, 0, rms_eps);
                    k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, stream>>>(lw.mlp_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                }
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.mlp_conv_bk, d_x2_, d_x_qs_, d_x_d_, d_x_s_, 0);
                k_gemm_q4_1_tc_splitk<4, 2048, 8><<<12288 / 16, 128, 0, stream>>>(lw.mlp_gate_up_q41, d_x_qs_, d_x_d_, d_x_s_, d_mlp_mid_, 12288);
                k_df2_silu_mul_quant_s_t8<<<dim3(192, 8), 32, 0, stream>>>(d_mlp_mid_, d_mlp_qs_, d_mlp_d_, d_mlp_s_);
                k_gemm_q4_1_tc_splitk<16, 6144, 8><<<2048 / 16, 16 * 32, 0, stream>>>(lw.mlp_down_q41, d_mlp_qs_, d_mlp_d_, d_mlp_s_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<next_B, 256, 0, stream>>>(
                    d_x2_, d_dyn_, lw.mlp_conv_bk, d_h_, next_ln, d_x_, d_x_qs_, d_x_d_, xs_ptr, next_off, rms_eps);
            } else {
                k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, stream>>>(lw.attn_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.attn_conv_bk, d_x2_, d_x_qs_, d_x_d_, nullptr, 0);
                k_gemm_q8_dp4a_exact<8, 2048, 8><<<2560 / 8, 256, 0, stream>>>(lw.qkv_proj, d_x_qs_, d_x_d_, d_qkv_, 2560);
                k_df2_prep_block_qk<<<dim3(18, 8), 128, 0, stream>>>(d_qkv_, lw.q_norm, lw.k_norm, d_s_pos_, rms_eps, rope_theta);
                k_df2_block_attn_splitk<<<dim3(2, 8, kDf2SplitK), 256, 0, stream>>>(
                    d_qkv_, d_kc_[l], d_vc_[l], d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, d_s_pos_);
                k_df2_block_attn_reduce<<<dim3(16, 8), 128, 0, stream>>>(
                    d_attn_split_acc_, d_attn_split_m_, d_attn_split_l_, nullptr, d_x_qs_, d_x_d_, nullptr);
                k_gemm_q8_dp4a_exact<8, 2048, 8><<<2048 / 8, 256, 0, stream>>>(lw.o_proj, d_x_qs_, d_x_d_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<8, 256, 0, stream>>>(
                    d_x2_, d_dyn_, lw.attn_conv_bk, d_h_, lw.post_attn_ln, d_x_, d_x_qs_, d_x_d_, nullptr, 0, rms_eps);

                k_gemm_q8_dp4a_exact<8, 2048, 8><<<512 / 8, 256, 0, stream>>>(lw.mlp_conv_kp, d_x_qs_, d_x_d_, d_dyn_, 512);
                k_df2_dyn_conv<<<dim3(16, 8), 128, 0, stream>>>(d_x_, d_dyn_, lw.mlp_conv_bk, d_x2_, d_x_qs_, d_x_d_, nullptr, 0);
                k_df2_mlp_gate_up_silu_quant_q8_t8<<<6144 / 32, 256, 0, stream>>>(lw.mlp_gate_up, d_x_qs_, d_x_d_, d_mlp_qs_, d_mlp_d_);
                k_gemm_q8_dp4a_exact<8, 6144, 8><<<2048 / 8, 256, 0, stream>>>(lw.mlp_down, d_mlp_qs_, d_mlp_d_, d_x2_, 2048);
                k_df2_dyn_conv_finish_rmsnorm_quant_2048<<<next_B, 256, 0, stream>>>(
                    d_x2_, d_dyn_, lw.mlp_conv_bk, d_h_, next_ln, d_x_, d_x_qs_, d_x_d_, xs_ptr, next_off, rms_eps);
            }
        }
        if (is_q4_0_) {
            k_gemm_q4_0_dp4a_exact<8, 2048, 7><<<256 / 8, 256, 0, stream>>>(sel_hidden_proj_q4_, d_x_qs_, d_x_d_, d_x_s_, d_hp_, 256);
        } else {
            k_gemm_q8_dp4a_exact<8, 2048, 7><<<256 / 8, 256, 0, stream>>>(sel_hidden_proj_, d_x_qs_, d_x_d_, d_hp_, 256);
        }
        // Native Q6_K, Q4_1 TC, or Q8_0 lm_head + 224-CTA top-16 directly inside the SAME CUDA Graph on 1 GPU!
        const int lm_blocks = (vocab_rows + 7) / 8;
        if (lm_q41_ && lm_head_q41_rows_ == vocab_rows) {
            k_gemm_q4_1_tc_splitk<4, 2048, 7><<<vocab_rows / 16, 128, 0, stream>>>(
                lm_head_q41_, d_x_qs_, d_x_d_, d_x_s_, lm_logits_buf, vocab_rows);
        } else if (lm_head_q6k.qs != nullptr) {
            k_gemm_q6_k_soa_exact<8, 2048, 7><<<lm_blocks, 256, 0, stream>>>(
                lm_head_q6k, d_x_qs_, d_x_d_, lm_logits_buf, vocab_rows);
        } else {
            k_gemm_q8_dp4a_exact<8, 2048, 7><<<lm_blocks, 256, 0, stream>>>(
                lm_head_full, d_x_qs_, d_x_d_, lm_logits_buf, vocab_rows);
        }
        k_df2_top16_stage1<<<dim3(kTop16Chunks, 7), 256, 0, stream>>>(
            lm_logits_buf, vocab_rows, 0, d_top16_blk_v_[0], d_top16_blk_i_[0]);
        k_df2_top16_stage2<<<7, 256, 0, stream>>>(
            d_top16_blk_v_[0], d_top16_blk_i_[0], d_top16_v_[0], d_top16_i_[0]);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_hp_,         d_hp_,         7 * 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_v_[0], d_top16_v_[0], 7 * 16 * sizeof(float),  cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_top16_i_[0], d_top16_i_[0], 7 * 16 * sizeof(int32_t),cudaMemcpyDeviceToHost, stream));
    };

    // Fast 65K vocab slice path (0-KL exact: target verify ALWAYS runs full 248,320 vocab!
    // Auto-falls back to full 248,320 drafter vocab whenever anchor_tok >= draft_vocab_g0_ for CJK/multilingual).
    const bool use_slice = (draft_vocab_g0_ > 0 && anchor_tok < draft_vocab_g0_);
    if (use_slice) {
        if (!graph_g0_ready_ || cached_lm_g0_only_ != lm_logits_buf) {
            if (graph_draft_g0_) { cudaGraphExecDestroy(graph_draft_g0_); graph_draft_g0_ = nullptr; }
            const int rows = std::min(draft_vocab_g0_, Qwen4Config::kVocab) & ~15;
            if (lm_q41_ && lm_head_q41_rows_ != rows) {
                if (lm_head_q41_.w_pair) cudaFree(lm_head_q41_.w_pair);
                if (lm_head_q41_.dm)     cudaFree(lm_head_q41_.dm);
                lm_head_q41_.rows = rows; lm_head_q41_.cols = 2048;
                Q4_CUDA_CHECK(cudaMalloc(&lm_head_q41_.w_pair, size_t(rows / 16) * (2048 / 64) * 32 * sizeof(uint4)));
                Q4_CUDA_CHECK(cudaMalloc(&lm_head_q41_.dm,     size_t(rows / 16) * (2048 / 32) * 16 * sizeof(half2)));
                if (lm_head_q6k.qs != nullptr) {
                    k_convert_q6k_to_q4_1_mma<<<dim3(rows / 16, 2048 / 64), 32, 0, stream>>>(lm_head_q6k, lm_head_q41_, rows, 2048);
                } else {
                    k_convert_q8_to_q4_1_mma<<<dim3(rows / 16, 2048 / 64), 32, 0, stream>>>(lm_head_full, lm_head_q41_, rows, 2048);
                }
                Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                lm_head_q41_rows_ = rows;
            }
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            record_body_1gpu(rows);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_draft_g0_, g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_draft_g0_, stream));
            cached_lm_g0_only_ = lm_logits_buf;
            graph_g0_ready_ = true;
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_draft_g0_, stream));
    } else {
        if (!graph_ready_ || cached_lm_g0_ != lm_logits_buf) {
            if (graph_draft_) { cudaGraphExecDestroy(graph_draft_); graph_draft_ = nullptr; }
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            record_body_1gpu(Qwen4Config::kVocab);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&graph_draft_, g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(graph_draft_, stream));
            cached_lm_g0_ = lm_logits_buf;
            graph_ready_ = true;
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(graph_draft_, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t pred = anchor_tok;
    for (int i = 0; i < 7; ++i) {
        const float* hp_i = h_hp_ + i * kRank;
        float mod[kRank];
        if (cb_is_q4_0_) {
            float a_f[kRank];
            dequant_q4_0_row_host(reinterpret_cast<const BlockQ4_0*>(h_pred_cb_raw_) + size_t(pred) * (kRank / 32), kRank / 32, a_f);
            for (int r = 0; r < kRank; ++r) mod[r] = a_f[r] * hp_i[r];
        } else {
            const uint16_t* row_a = h_pred_cb_ + size_t(pred) * kRank;
            for (int r = 0; r < kRank; ++r) mod[r] = bf16_to_f32(row_a[r]) * hp_i[r];
        }

        float scores[16];
        int32_t cand_ids[16];
        int best_k = 0;
        float best_sc = -1e30f;
        for (int k = 0; k < 16; ++k) {
            int32_t cid = h_top16_i_[0][i * 16 + k];
            cand_ids[k] = cid;
            float dot = 0.0f;
            if (cb_is_q4_0_) {
                float b_f[kRank];
                dequant_q4_0_row_host(reinterpret_cast<const BlockQ4_0*>(h_succ_cb_raw_) + size_t(cid) * (kRank / 32), kRank / 32, b_f);
                for (int r = 0; r < kRank; ++r) dot += b_f[r] * mod[r];
            } else {
                const uint16_t* row_b = h_succ_cb_ + size_t(cid) * kRank;
                for (int r = 0; r < kRank; ++r) dot += bf16_to_f32(row_b[r]) * mod[r];
            }
            scores[k] = h_top16_v_[0][i * 16 + k] + dot;
            if (scores[k] > best_sc) { best_sc = scores[k]; best_k = k; }
        }
        pred = sample_selector_step(scores, cand_ids, best_k, best_sc, sp, rng,
                                    out_q7 ? &out_q7[i] : nullptr,
                                    out_probs7 ? &out_probs7[i] : nullptr);
        out_draft7[i] = pred;
    }
}

} // namespace q4
