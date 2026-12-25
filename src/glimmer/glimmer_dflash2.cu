#include "glimmer_dflash2.hpp"

#include "../comm_pcie.cuh"
#include "../model_arena.cuh"
#include "../model_safetensors.cuh"
#include "glimmer_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <queue>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace glimmer {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void bf16_mul_f32_256_scalar(const uint16_t* a_bf16, const float* hp, float* out) {
    for (int r = 0; r < 256; ++r) out[r] = bf16_to_f32(a_bf16[r]) * hp[r];
}

inline float bf16_dot_f32_256_scalar(const uint16_t* b_bf16, const float* mod) {
    float dot = 0.0f;
    for (int r = 0; r < 256; ++r) dot += bf16_to_f32(b_bf16[r]) * mod[r];
    return dot;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
inline void bf16_mul_f32_256_avx2(const uint16_t* a_bf16, const float* hp, float* out) {
    for (int r = 0; r < 256; r += 8) {
        __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_bf16 + r));
        __m256  af  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16));
        __m256  hf  = _mm256_loadu_ps(hp + r);
        _mm256_storeu_ps(out + r, _mm256_mul_ps(af, hf));
    }
}

__attribute__((target("avx2,fma")))
inline float bf16_dot_f32_256_avx2(const uint16_t* b_bf16, const float* mod) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (int r = 0; r < 256; r += 32) {
        __m256 b0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + r +  0))), 16));
        __m256 b1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + r +  8))), 16));
        __m256 b2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + r + 16))), 16));
        __m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + r + 24))), 16));
        s0 = _mm256_fmadd_ps(b0, _mm256_loadu_ps(mod + r +  0), s0);
        s1 = _mm256_fmadd_ps(b1, _mm256_loadu_ps(mod + r +  8), s1);
        s2 = _mm256_fmadd_ps(b2, _mm256_loadu_ps(mod + r + 16), s2);
        s3 = _mm256_fmadd_ps(b3, _mm256_loadu_ps(mod + r + 24), s3);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo  = _mm256_castps256_ps128(sum);
    __m128 hi  = _mm256_extractf128_ps(sum, 1);
    __m128 s   = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline bool cpu_has_avx2_fma() {
    static const bool supported = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return supported;
}
#endif

inline void bf16_mul_f32_256(const uint16_t* a_bf16, const float* hp, float* out) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma()) { bf16_mul_f32_256_avx2(a_bf16, hp, out); return; }
#endif
    bf16_mul_f32_256_scalar(a_bf16, hp, out);
}

inline float bf16_dot_f32_256(const uint16_t* b_bf16, const float* mod) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma()) return bf16_dot_f32_256_avx2(b_bf16, mod);
#endif
    return bf16_dot_f32_256_scalar(b_bf16, mod);
}

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

template <typename T>
void alloc_dev(T** ptr, size_t count) {
    Q4_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    Q4_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
}

// Direct FP32 slice [T, src_stride] @ [col_off .. col_off + K_loc) -> ActI8_G64 [T, K_loc]
// Launch: grid = dim3((K_loc/64 + 7)/8, T), block = 256
static __global__ void k_df2_f32_slice_to_i8_g64(
    const float* __restrict__ src,
    ActI8_G64                 dst,
    int src_stride,
    int col_off,
    int K_loc
) {
    const int n_kg64 = K_loc >> 6;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int kg     = blockIdx.x * 8 + wid;
    const int t      = blockIdx.y;
    if (kg >= n_kg64) return;

    const float2 fv = *reinterpret_cast<const float2*>(
        src + size_t(t) * size_t(src_stride) + size_t(col_off) + size_t(kg) * 64ULL + lane * 2);
    warp_quant64_store_i8(fv.x, fv.y, dst, size_t(t) * size_t(K_loc), size_t(t) * size_t(n_kg64), kg, t, lane);
}

// Fill d_h_[1..15, 6656] with cached mask embedding [6656]
// Launch: grid = 15, block = 256
static __global__ void k_df2_fill_mask_emb(const float* __restrict__ mask_emb, float* __restrict__ d_h) {
    constexpr int H = GlimmerConfig::kEmbd; // 6656 = 26 * 256
    const int bi  = blockIdx.x + 1;
    const int tid = threadIdx.x;
    float* dst = d_h + size_t(bi) * H;
    #pragma unroll
    for (int k = 0; k < 26; ++k) dst[k * 256 + tid] = mask_emb[k * 256 + tid];
}

// Layer 0 RMSNorm -> BOTH FP16 (for 2-tap dyn_conv_prep) AND ActI8_G64 (for attn_conv_kp)!
// Launch: grid = 16, block = 256 (8 warps x 13 groups of 64 = 6656)
static __global__ void k_df2_rmsnorm_f32_to_f16_and_i8(
    const float* __restrict__ x,
    const float* __restrict__ w,
    half*        __restrict__ out_f16,
    ActI8_G64                 out_act
) {
    constexpr int H  = GlimmerDFlash2::kEmbd;
    constexpr int NG = H / 64;
    const int bi   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xt = x + size_t(bi) * H;
    float r0[13], r1[13];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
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
        inv_rms = rsqrtf(tot * (1.0f / float(H)) + GlimmerConfig::kRmsEps);
    }
    __syncthreads();
    const float s = inv_rms;
    half* ob = out_f16 + size_t(bi) * H;
    const size_t ebase = size_t(bi) * H;
    const size_t gbase = size_t(bi) * NG;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 wv = *reinterpret_cast<const float2*>(w + d);
        const float y0 = r0[k] * s * wv.x;
        const float y1 = r1[k] * s * wv.y;
        *reinterpret_cast<half2*>(ob + d) = __floats2half2_rn(y0, y1);
        warp_quant64_store_i8(y0, y1, out_act, ebase, gbase, kg, bi, lane);
    }
}

// Two-tap Dynamic Causal Conv1D Phase 0 (prepare) -> DIRECT ActI8_G64!
// Launch: grid = 16, block = 256 (8 warps x 13 groups of 64 = 6656)
static __global__ void k_df2_glimmer_dyn_conv_prep_i8_g64(
    const half*  __restrict__ x_in,   // [16, 6656]
    const float* __restrict__ dyn,    // [16, 1664] (4 * 416 groups)
    const float* __restrict__ base_k, // [4, 6656]
    ActI8_G64                 out_act // [16, 6656]
) {
    constexpr int H  = GlimmerDFlash2::kEmbd;      // 6656
    constexpr int NG = H / 64;                     // 104
    constexpr int G  = GlimmerDFlash2::kNumGroups; // 416
    const int bi   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* bk0 = base_k + 0 * H;
    const float* bk1 = base_k + 1 * H;
    const float* dn0 = dyn + size_t(bi) * (4 * G) + 0 * G;
    const float* dn1 = dyn + size_t(bi) * (4 * G) + 1 * G;
    const half*  x0  = x_in + size_t(bi) * H;
    const half*  x1  = (bi > 0) ? (x_in + size_t(bi - 1) * H) : nullptr;
    const size_t ebase = size_t(bi) * H;
    const size_t gbase = size_t(bi) * NG;

    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const int g  = d >> 4; // d and d+1 are always in the same conv_group=16!
        const float2 b0 = *reinterpret_cast<const float2*>(bk0 + d);
        const float2 h0 = __half22float2(*reinterpret_cast<const half2*>(x0 + d));
        const float  d0 = dn0[g];
        float y0 = (b0.x + d0) * h0.x;
        float y1 = (b0.y + d0) * h0.y;
        if (x1) {
            const float2 b1 = *reinterpret_cast<const float2*>(bk1 + d);
            const float2 h1 = __half22float2(*reinterpret_cast<const half2*>(x1 + d));
            const float  d1 = dn1[g];
            y0 = fmaf(b1.x + d1, h1.x, y0);
            y1 = fmaf(b1.y + d1, h1.y, y1);
        }
        warp_quant64_store_i8(y0, y1, out_act, ebase, gbase, kg, bi, lane);
    }
}

// Two-tap Dynamic Causal Conv1D Phase 0 (prepare) -> DIRECT K-tile-packed ActI8_G64 [16, 6656]!
// Launch: grid = 16, block = 256
template <int NTILES>
static __global__ void k_df2_glimmer_dyn_conv_prep_i8_kpk(
    const half*  __restrict__ x_in,    // [16, 6656]
    const float* __restrict__ dyn,     // [16, 1664]
    const float* __restrict__ base_k,  // [4, 6656]
    uint4*       __restrict__ out_qpk, // [104, NTILES, 32] uint4
    float2*      __restrict__ out_meta // [104, kMetaMaxT]
) {
    constexpr int H = GlimmerDFlash2::kEmbd;
    constexpr int G = GlimmerDFlash2::kNumGroups;
    const int bi   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* bk0 = base_k + 0 * H;
    const float* bk1 = base_k + 1 * H;
    const float* dn0 = dyn + size_t(bi) * (4 * G) + 0 * G;
    const float* dn1 = dyn + size_t(bi) * (4 * G) + 1 * G;
    const half*  x0  = x_in + size_t(bi) * H;
    const half*  x1  = (bi > 0) ? (x_in + size_t(bi - 1) * H) : nullptr;

    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const int g  = d >> 4;
        const float2 b0 = *reinterpret_cast<const float2*>(bk0 + d);
        const float2 h0 = __half22float2(*reinterpret_cast<const half2*>(x0 + d));
        const float  d0 = dn0[g];
        float y0 = (b0.x + d0) * h0.x;
        float y1 = (b0.y + d0) * h0.y;
        if (x1) {
            const float2 b1 = *reinterpret_cast<const float2*>(bk1 + d);
            const float2 h1 = __half22float2(*reinterpret_cast<const half2*>(x1 + d));
            const float  d1 = dn1[g];
            y0 = fmaf(b1.x + d1, h1.x, y0);
            y1 = fmaf(b1.y + d1, h1.y, y1);
        }
        warp_quant64_store_i8_kpk<NTILES>(y0, y1, out_qpk, out_meta, kg, bi, lane);
    }
}

// Fused Dynamic Causal Conv1D Phase 1 (finish: h += y) + Next-Layer RMSNorm -> ActI8_G64 (+ optional FP16 for next conv)!
// Launch: grid = B (16 for interior with bi_off=0, 15 for final_norm with bi_off=1), block = 256
static __global__ void k_df2_glimmer_dyn_conv_finish_rmsnorm_i8_g64(
    const float* __restrict__ sub_out, // [16, 6656]
    const float* __restrict__ dyn,     // [16, 1664]
    const float* __restrict__ base_k,  // [4, 6656]
    float*       __restrict__ h,       // [16, 6656] in-place residual update
    const float* __restrict__ next_ln, // [6656]
    half*        __restrict__ out_f16, // [B, 6656] or nullptr on final layer!
    ActI8_G64                 out_act, // [B, 6656]
    int bi_off,
    uint4*       __restrict__ out_qpk = nullptr // optional K-tile-packed [104, 2, 32] uint4
) {
    constexpr int H  = GlimmerDFlash2::kEmbd;
    constexpr int NG = H / 64;
    constexpr int G  = GlimmerDFlash2::kNumGroups;
    const int b    = blockIdx.x;
    const int bi   = b + bi_off;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* bk2 = base_k + 2 * H;
    const float* bk3 = base_k + 3 * H;
    const float* dn2 = dyn + size_t(bi) * (4 * G) + 2 * G;
    const float* dn3 = dyn + size_t(bi) * (4 * G) + 3 * G;
    const float* x0  = sub_out + size_t(bi) * H;
    const float* x1  = (bi > 0) ? (sub_out + size_t(bi - 1) * H) : nullptr;
    float*       hb  = h + size_t(bi) * H;

    float r0[13], r1[13];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int d = (wid + k * 8) * 64 + lane * 2;
        const int g = d >> 4;
        const float2 b2 = *reinterpret_cast<const float2*>(bk2 + d);
        const float2 v0 = *reinterpret_cast<const float2*>(x0 + d);
        const float  d2 = dn2[g];
        float yc0 = (b2.x + d2) * v0.x;
        float yc1 = (b2.y + d2) * v0.y;
        if (x1) {
            const float2 b3 = *reinterpret_cast<const float2*>(bk3 + d);
            const float2 v1 = *reinterpret_cast<const float2*>(x1 + d);
            const float  d3 = dn3[g];
            yc0 = fmaf(b3.x + d3, v1.x, yc0);
            yc1 = fmaf(b3.y + d3, v1.y, yc1);
        }
        const float2 hv = *reinterpret_cast<const float2*>(hb + d);
        const float nv0 = hv.x + yc0;
        const float nv1 = hv.y + yc1;
        *reinterpret_cast<float2*>(hb + d) = make_float2(nv0, nv1);
        r0[k] = nv0; r1[k] = nv1;
        ss = fmaf(nv0, nv0, fmaf(nv1, nv1, ss));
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
    const float ir = inv_rms;

    half* ob = out_f16 ? (out_f16 + size_t(b) * H) : nullptr;
    const size_t ebase = size_t(b) * H;
    const size_t gbase = size_t(b) * NG;
    #pragma unroll
    for (int k = 0; k < 13; ++k) {
        const int kg = wid + k * 8;
        const int d  = kg * 64 + lane * 2;
        const float2 lw = *reinterpret_cast<const float2*>(next_ln + d);
        const float y0 = r0[k] * ir * lw.x;
        const float y1 = r1[k] * ir * lw.y;
        if (ob) *reinterpret_cast<half2*>(ob + d) = __floats2half2_rn(y0, y1);
        warp_quant64_store_i8(y0, y1, out_act, ebase, gbase, kg, b, lane);
        if (out_qpk) warp_quant64_store_i8_kpk<2>(y0, y1, out_qpk, out_act.meta, kg, b, lane);
    }
}

// Store Context K (RMSNorm + NeoX RoPE theta=500k) & V from fused kv_in[n, 2048/TP] into ring [2048, 8/TP, 128] FP16
// Launch: grid = dim3(8/TP, n), block = 128
template <int TP>
static __global__ void k_df2_glimmer_store_ctx_kv(
    const float* __restrict__ kv_in,  // [n, (2*H_kv)*128] (K | V)
    const float* __restrict__ k_norm, // [128]
    half*        __restrict__ kc,     // [2048, H_kv, 128]
    half*        __restrict__ vc,     // [2048, H_kv, 128]
    const int32_t* __restrict__ pos0_ptr,
    int pos0_imm
) {
    constexpr int H_kv   = GlimmerDFlash2::kKVHeads / TP;
    constexpr int KV_dim = H_kv * 128;
    constexpr int Stride = 2 * KV_dim;

    const int kvh  = blockIdx.x; // 0..H_kv-1
    const int t    = blockIdx.y; // 0..n-1
    const int d    = threadIdx.x;// 0..127
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_imm;
    const int pos  = pos0 + t;
    const int slot = pos & (GlimmerDFlash2::kKvRing - 1);

    const float* ks = kv_in + size_t(t) * Stride + kvh * 128;
    const float* vs = kv_in + size_t(t) * Stride + KV_dim + kvh * 128;
    vc[(size_t(slot) * H_kv + kvh) * 128 + d] = __float2half(vs[d]);

    float x = ks[d];
    float ss = q4::warp_sum(x * x);
    __shared__ float sm[4];
    const int wid = d >> 5, lane = d & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[128];
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + GlimmerConfig::kRmsEps);
    __syncthreads();
    s_norm[d] = x * inv_rms * k_norm[d];
    __syncthreads();

    const int j = (d < 64) ? d : (d - 64);
    const float inv_freq = exp2f(log2f(GlimmerConfig::kRopeTheta) * (-float(2 * j) / 128.0f));
    const float angle = float(pos) * inv_freq;
    float sa, ca;
    sincosf(angle, &sa, &ca);
    const float x0 = s_norm[j], x1 = s_norm[j + 64];
    const float out_v = (d < 64) ? (x0 * ca - x1 * sa) : (x1 * ca + x0 * sa);
    kc[(size_t(slot) * H_kv + kvh) * 128 + d] = __float2half(out_v);
}

// Prep Block Q (H_q heads) and K (H_kv heads) in-place in fused qkv_buf[16, (H_q+2*H_kv)*128]: RMSNorm + NeoX RoPE
// Launch: grid = dim3(H_q + H_kv, 16), block = 128
template <int TP>
static __global__ void k_df2_glimmer_prep_block_qk(
    float*       __restrict__ qkv_buf,
    const float* __restrict__ q_norm,  // [128]
    const float* __restrict__ k_norm,  // [128]
    const int32_t* __restrict__ s_pos_ptr
) {
    constexpr int H_q    = GlimmerDFlash2::kHeads / TP;
    constexpr int H_kv   = GlimmerDFlash2::kKVHeads / TP;
    constexpr int Stride = (H_q + 2 * H_kv) * 128;

    const int blk  = blockIdx.x; // 0..H_q+H_kv-1
    const int bi   = blockIdx.y; // 0..15
    const int d    = threadIdx.x;// 0..127
    const bool is_q = (blk < H_q);
    const int pos  = *s_pos_ptr + bi;

    float* ptr = qkv_buf + size_t(bi) * Stride + size_t(blk) * 128;
    const float* nw = is_q ? q_norm : k_norm;

    float x = ptr[d];
    float ss = q4::warp_sum(x * x);
    __shared__ float sm[4];
    const int wid = d >> 5, lane = d & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[128];
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + GlimmerConfig::kRmsEps);
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    const int j = (d < 64) ? d : (d - 64);
    const float inv_freq = exp2f(log2f(GlimmerConfig::kRopeTheta) * (-float(2 * j) / 128.0f));
    const float angle = float(pos) * inv_freq;
    float sa, ca;
    sincosf(angle, &sa, &ca);
    const float x0 = s_norm[j], x1 = s_norm[j + 64];
    ptr[d] = (d < 64) ? (x0 * ca - x1 * sa) : (x1 * ca + x0 * sa);
}

// Tensor-Core SM86 (mma.m16n8k16) Split-K Bidirectional Block(16) + SWA(2048) GQA(4:1) Attention!
// M=16 = all 16 block tokens, 4 warps = 4 Q heads sharing 1 KV head in smem (64x KV reuse, 142 TFLOPS!)
// Launch: grid = dim3(H_kv, kSplitK), block = 128
template <int TP>
static __global__ __launch_bounds__(128, 4) void k_df2_glimmer_block_attn_tc_splitk(
    const float*   __restrict__ qkv_buf,
    const half*    __restrict__ kc,     // [2048, H_kv, 128]
    const half*    __restrict__ vc,     // [2048, H_kv, 128]
    float*         __restrict__ sp_acc, // [16, H_q, kSplitK, 128]
    float*         __restrict__ sp_m,   // [16, H_q, kSplitK]
    float*         __restrict__ sp_l,   // [16, H_q, kSplitK]
    const int32_t* __restrict__ s_pos_ptr
) {
    constexpr int SK     = GlimmerDFlash2::kSplitK;
    constexpr int H_q    = GlimmerDFlash2::kHeads / TP;
    constexpr int H_kv   = GlimmerDFlash2::kKVHeads / TP;
    constexpr int Stride = (H_q + 2 * H_kv) * 128;
    constexpr int K_off  = H_q * 128;
    constexpr int V_off  = (H_q + H_kv) * 128;

    const int s_pos = *s_pos_ptr;
    const int kvh   = blockIdx.x;       // 0..H_kv-1
    const int sk    = blockIdx.y;       // 0..SK-1
    const int tid   = threadIdx.x;      // 0..127
    const int wid   = tid >> 5;         // 0..3 (4 Q heads sharing kvh!)
    const int lane  = tid & 31;
    const int gid   = lane >> 2;        // 0..7 (block token bi_lo = gid, bi_hi = gid + 8)
    const int tid4  = lane & 3;
    const int qh    = kvh * 4 + wid;    // 0..H_q-1

    const int lo0     = max(0, s_pos - (GlimmerDFlash2::kWindow - 1));
    const int ctx_len = max(0, s_pos - lo0);
    const int chunk   = max(16, ((ctx_len + SK - 1) / SK + 15) & ~15);
    const int p_start = lo0 + sk * chunk;
    const int p_end   = min(s_pos, p_start + chunk);

    if (sk > 0 && p_start >= p_end) {
        if (tid4 == 0) {
            const size_t ml_lo = (size_t(gid)     * H_q + qh) * SK + sk;
            const size_t ml_hi = (size_t(gid + 8) * H_q + qh) * SK + sk;
            sp_m[ml_lo] = -1e30f; sp_l[ml_lo] = 0.0f;
            sp_m[ml_hi] = -1e30f; sp_l[ml_hi] = 0.0f;
        }
        return;
    }

    uint32_t qa[8][4];
    const float* q_lo = qkv_buf + size_t(gid)     * Stride + qh * 128;
    const float* q_hi = qkv_buf + size_t(gid + 8) * Stride + qh * 128;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int c0 = kt * 16 + tid4 * 2;
        const int c1 = c0 + 8;
        half2 h0 = __floats2half2_rn(q_lo[c0] * GlimmerConfig::kInvSqrtHead, q_lo[c0 + 1] * GlimmerConfig::kInvSqrtHead);
        half2 h1 = __floats2half2_rn(q_hi[c0] * GlimmerConfig::kInvSqrtHead, q_hi[c0 + 1] * GlimmerConfig::kInvSqrtHead);
        half2 h2 = __floats2half2_rn(q_lo[c1] * GlimmerConfig::kInvSqrtHead, q_lo[c1 + 1] * GlimmerConfig::kInvSqrtHead);
        half2 h3 = __floats2half2_rn(q_hi[c1] * GlimmerConfig::kInvSqrtHead, q_hi[c1 + 1] * GlimmerConfig::kInvSqrtHead);
        qa[kt][0] = *reinterpret_cast<const uint32_t*>(&h0);
        qa[kt][1] = *reinterpret_cast<const uint32_t*>(&h1);
        qa[kt][2] = *reinterpret_cast<const uint32_t*>(&h2);
        qa[kt][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }

    const int lo_lo = max(0, s_pos + gid     - (GlimmerDFlash2::kWindow - 1));
    const int lo_hi = max(0, s_pos + gid + 8 - (GlimmerDFlash2::kWindow - 1));

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd) o_acc[nd][0] = o_acc[nd][1] = o_acc[nd][2] = o_acc[nd][3] = 0.0f;

    __shared__ __align__(16) half s_K[16][136];
    __shared__ __align__(16) half s_Vt[128][20];

    auto run_mma_tile = [&](bool v0_lo, bool v1_lo, bool v2_lo, bool v3_lo,
                            bool v0_hi, bool v1_hi, bool v2_hi, bool v3_hi) {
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

        if (!v0_lo) s0_0 = -1e30f; if (!v1_lo) s0_1 = -1e30f;
        if (!v2_lo) s1_0 = -1e30f; if (!v3_lo) s1_1 = -1e30f;
        if (!v0_hi) s0_2 = -1e30f; if (!v1_hi) s0_3 = -1e30f;
        if (!v2_hi) s1_2 = -1e30f; if (!v3_hi) s1_3 = -1e30f;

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

            const float p0_0 = (ok_lo && v0_lo) ? expf(s0_0 - mn_lo) : 0.0f;
            const float p0_1 = (ok_lo && v1_lo) ? expf(s0_1 - mn_lo) : 0.0f;
            const float p1_0 = (ok_lo && v2_lo) ? expf(s1_0 - mn_lo) : 0.0f;
            const float p1_1 = (ok_lo && v3_lo) ? expf(s1_1 - mn_lo) : 0.0f;
            const float p0_2 = (ok_hi && v0_hi) ? expf(s0_2 - mn_hi) : 0.0f;
            const float p0_3 = (ok_hi && v1_hi) ? expf(s0_3 - mn_hi) : 0.0f;
            const float p1_2 = (ok_hi && v2_hi) ? expf(s1_2 - mn_hi) : 0.0f;
            const float p1_3 = (ok_hi && v3_hi) ? expf(s1_3 - mn_hi) : 0.0f;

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

            half2 hp0 = __floats2half2_rn(p0_0, p0_1);
            half2 hp1 = __floats2half2_rn(p0_2, p0_3);
            half2 hp2 = __floats2half2_rn(p1_0, p1_1);
            half2 hp3 = __floats2half2_rn(p1_2, p1_3);
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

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
    };

    for (int base = p_start; base < p_end; base += 16) {
        const int nb = min(16, p_end - base);
        #pragma unroll
        for (int item = tid; item < 512; item += 128) {
            const int kv_j = item >> 5;
            const int d4   = (item & 31) * 4;
            if (kv_j < nb) {
                const int slot = (base + kv_j) & (GlimmerDFlash2::kKvRing - 1);
                const size_t off = (size_t(slot) * H_kv + kvh) * 128 + d4;
                const uint2 kv_u = *reinterpret_cast<const uint2*>(kc + off);
                const uint2 vv_u = *reinterpret_cast<const uint2*>(vc + off);
                *reinterpret_cast<uint2*>(&s_K[kv_j][d4]) = kv_u;
                const half* vp = reinterpret_cast<const half*>(&vv_u);
                s_Vt[d4 + 0][kv_j] = vp[0]; s_Vt[d4 + 1][kv_j] = vp[1];
                s_Vt[d4 + 2][kv_j] = vp[2]; s_Vt[d4 + 3][kv_j] = vp[3];
            } else {
                *reinterpret_cast<uint2*>(&s_K[kv_j][d4]) = make_uint2(0u, 0u);
                const half hz = __float2half(0.0f);
                s_Vt[d4 + 0][kv_j] = hz; s_Vt[d4 + 1][kv_j] = hz;
                s_Vt[d4 + 2][kv_j] = hz; s_Vt[d4 + 3][kv_j] = hz;
            }
        }
        __syncthreads();

        const int kp0 = base + tid4 * 2;
        const int kp1 = kp0 + 1, kp2 = kp0 + 8, kp3 = kp0 + 9;
        run_mma_tile(kp0 < p_end && kp0 >= lo_lo, kp1 < p_end && kp1 >= lo_lo,
                     kp2 < p_end && kp2 >= lo_lo, kp3 < p_end && kp3 >= lo_lo,
                     kp0 < p_end && kp0 >= lo_hi, kp1 < p_end && kp1 >= lo_hi,
                     kp2 < p_end && kp2 >= lo_hi, kp3 < p_end && kp3 >= lo_hi);
        __syncthreads();
    }

    if (sk == 0) {
        #pragma unroll
        for (int item = tid; item < 512; item += 128) {
            const int kv_j = item >> 5;
            const int d4   = (item & 31) * 4;
            const float* row = qkv_buf + size_t(kv_j) * Stride;
            const float4 kf = *reinterpret_cast<const float4*>(row + K_off + kvh * 128 + d4);
            const float4 vf = *reinterpret_cast<const float4*>(row + V_off + kvh * 128 + d4);
            half2 k0 = __floats2half2_rn(kf.x, kf.y), k1 = __floats2half2_rn(kf.z, kf.w);
            *reinterpret_cast<half2*>(&s_K[kv_j][d4 + 0]) = k0;
            *reinterpret_cast<half2*>(&s_K[kv_j][d4 + 2]) = k1;
            s_Vt[d4 + 0][kv_j] = __float2half(vf.x);
            s_Vt[d4 + 1][kv_j] = __float2half(vf.y);
            s_Vt[d4 + 2][kv_j] = __float2half(vf.z);
            s_Vt[d4 + 3][kv_j] = __float2half(vf.w);
        }
        __syncthreads();
        run_mma_tile(true, true, true, true, true, true, true, true);
        __syncthreads();
    }

    const size_t ml_lo = (size_t(gid)     * H_q + qh) * SK + sk;
    const size_t ml_hi = (size_t(gid + 8) * H_q + qh) * SK + sk;
    if (tid4 == 0) {
        sp_m[ml_lo] = m_lo; sp_l[ml_lo] = l_lo;
        sp_m[ml_hi] = m_hi; sp_l[ml_hi] = l_hi;
    }
    float* o_lo = sp_acc + ml_lo * 128ULL;
    float* o_hi = sp_acc + ml_hi * 128ULL;
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd) {
        o_lo[nd * 8 + tid4 * 2 + 0] = o_acc[nd][0];
        o_lo[nd * 8 + tid4 * 2 + 1] = o_acc[nd][1];
        o_hi[nd * 8 + tid4 * 2 + 0] = o_acc[nd][2];
        o_hi[nd * 8 + tid4 * 2 + 1] = o_acc[nd][3];
    }
}

// Merge Split-K DFlash-2 Attention -> DIRECT ActI8_G64 [16, 4096/TP]!
// Launch: grid = dim3(H_q, 16), block = 64
template <int TP>
static __global__ void k_df2_glimmer_attn_merge_i8_g64(
    const float* __restrict__ sp_acc,
    const float* __restrict__ sp_m,
    const float* __restrict__ sp_l,
    ActI8_G64                 dst
) {
    constexpr int SK    = GlimmerDFlash2::kSplitK;
    constexpr int H_q   = GlimmerDFlash2::kHeads / TP;
    constexpr int Q_dim = H_q * 128;
    constexpr int Q_ng  = Q_dim / 64;

    const int qh   = blockIdx.x;
    const int bi   = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0   = wid * 64 + lane * 2;
    const size_t base = (size_t(bi) * H_q + qh) * SK;
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < SK; ++s) m_max = fmaxf(m_max, sp_m[base + s]);
    float l_sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < SK; ++s) {
        float ls = sp_l[base + s];
        if (ls > 0.0f) {
            float w = expf(sp_m[base + s] - m_max);
            l_sum += ls * w;
            const float2 ov = *reinterpret_cast<const float2*>(sp_acc + (base + s) * 128ULL + d0);
            acc0 += ov.x * w;
            acc1 += ov.y * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    warp_quant64_store_i8(acc0 * inv_l, acc1 * inv_l, dst, size_t(bi) * Q_dim, size_t(bi) * Q_ng, qh * 2 + wid, bi, lane);
}

// Fast Exact Warp-Reduced Top-16 over vocab slice for 15 draft positions!
// Stage 1: grid = dim3(64, 15), block = 256
static __global__ void k_df2_glimmer_top16_s1(
    const float* __restrict__ logits,
    int V_local, int row_off,
    float*   __restrict__ blk_v,
    int32_t* __restrict__ blk_i
) {
    const int chunk = blockIdx.x;
    const int pos   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const float* lt = logits + size_t(pos) * size_t(V_local);

    const int per_chunk = (V_local + gridDim.x - 1) / gridDim.x;
    const int lo = chunk * per_chunk;
    const int hi = min(V_local, lo + per_chunk);

    float   vals[14];
    int32_t idxs[14];
    int cnt = 0;
    float   my_v = -1e30f;
    int32_t my_i = -1;
    int     my_slot = -1;
    for (int i = lo + tid; i < hi; i += 256) {
        float v = lt[i];
        int32_t gi = row_off + i;
        vals[cnt] = v;
        idxs[cnt] = gi;
        if (v > my_v) { my_v = v; my_i = gi; my_slot = cnt; }
        cnt++;
    }

    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int     sm_t[8];
    __shared__ int     s_winner;

    for (int out_k = 0; out_k < 16; ++out_k) {
        float   wv = my_v;
        int32_t wi = my_i;
        int     wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int     ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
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
            blk_v[(pos * gridDim.x + chunk) * 16 + out_k] = bv;
            blk_i[(pos * gridDim.x + chunk) * 16 + out_k] = bi;
            s_winner = bt;
        }
        __syncthreads();
        if (tid == s_winner && my_slot >= 0) {
            vals[my_slot] = -1e30f;
            my_v = -1e30f; my_i = -1; my_slot = -1;
            for (int c = 0; c < cnt; ++c) {
                if (vals[c] > my_v) { my_v = vals[c]; my_i = idxs[c]; my_slot = c; }
            }
        }
    }
}

// Stage 2: grid = 15, block = 256 -> merge 64*16 = 1024 candidates into final top-16!
static __global__ void k_df2_glimmer_top16_s2(
    const float*   __restrict__ blk_v,
    const int32_t* __restrict__ blk_i,
    float*         __restrict__ out_v,
    int32_t*       __restrict__ out_i
) {
    const int pos  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float   vals[4];
    int32_t idxs[4];
    float   my_v = -1e30f;
    int32_t my_i = -1;
    int     my_slot = -1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx = pos * 1024 + c * 256 + tid;
        vals[c] = blk_v[idx];
        idxs[c] = blk_i[idx];
        if (vals[c] > my_v) { my_v = vals[c]; my_i = idxs[c]; my_slot = c; }
    }

    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int     sm_t[8];
    __shared__ int     s_winner;

    for (int k = 0; k < 16; ++k) {
        float   wv = my_v;
        int32_t wi = my_i;
        int     wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int     ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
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
            out_v[pos * 16 + k] = bv;
            out_i[pos * 16 + k] = bi;
            s_winner = bt;
        }
        __syncthreads();
        if (tid == s_winner && my_slot >= 0) {
            vals[my_slot] = -1e30f;
            my_v = -1e30f; my_i = -1; my_slot = -1;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (vals[c] > my_v) { my_v = vals[c]; my_i = idxs[c]; my_slot = c; }
            }
        }
    }
}

// Stage 2 (256-chunk fused variant): grid = 15, block = 256 -> merge 256*16 = 4096 candidates into final top-16!
static __global__ void k_df2_glimmer_top16_s2_256(
    const float*   __restrict__ blk_v,
    const int32_t* __restrict__ blk_i,
    float*         __restrict__ out_v,
    int32_t*       __restrict__ out_i
) {
    const int pos  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float   vals[16];
    int32_t idxs[16];
    float   my_v = -1e30f;
    int32_t my_i = -1;
    int     my_slot = -1;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int idx = pos * 4096 + c * 256 + tid;
        vals[c] = blk_v[idx];
        idxs[c] = blk_i[idx];
        if (vals[c] > my_v) { my_v = vals[c]; my_i = idxs[c]; my_slot = c; }
    }

    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int     sm_t[8];
    __shared__ int     s_winner;

    for (int k = 0; k < 16; ++k) {
        float   wv = my_v;
        int32_t wi = my_i;
        int     wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int     ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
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
            out_v[pos * 16 + k] = bv;
            out_i[pos * 16 + k] = bi;
            s_winner = bt;
        }
        __syncthreads();
        if (tid == s_winner && my_slot >= 0) {
            vals[my_slot] = -1e30f;
            my_v = -1e30f; my_i = -1; my_slot = -1;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (vals[c] > my_v) { my_v = vals[c]; my_i = idxs[c]; my_slot = c; }
            }
        }
    }
}

struct Df2Arena {
    struct Item {
        size_t off, bytes;
        std::function<void(uint8_t*)> fill;
        std::function<void(uint8_t*)> bind;
    };
    struct GpuU4Job {
        const uint8_t* w_src  = nullptr;
        const uint8_t* sc_src = nullptr;
        float          s2     = 1.0f;
        int            full_K = 0;
        size_t         row_start = 0;
        size_t         n_rows    = 0;
        int            col_start = 0;
        int            n_cols    = 0;
        size_t         dst_w_off = 0;
        size_t         dst_s_off = 0;
    };
    std::vector<Item> items;
    std::vector<GpuU4Job> gpu_u4_jobs;
    size_t cursor = 0;

    void add_f32(std::vector<float>&& v, const float** dst) {
        auto sp = std::make_shared<std::vector<float>>(std::move(v));
        size_t b = sp->size() * sizeof(float);
        size_t o = align256(cursor);
        items.push_back({o, b, [sp, b](uint8_t* p) { std::memcpy(p, sp->data(), b); },
                         [dst](uint8_t* d) { *dst = reinterpret_cast<const float*>(d); }});
        cursor = o + b;
    }
    static bool df2_use_mse() {
        static const bool v = []() {
            const char* e = std::getenv("SILEX_DF2_MSE");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        return v;
    }
    void add_u4s8_slice(size_t full_cols, size_t row_off, size_t rows_slice,
                        size_t col_off, size_t cols_slice, float s2, MatU4S8_MMA* target,
                        const uint8_t* w_u8, const uint8_t* sc_fp8) {
        const size_t wb = u4s8_mma_w_bytes(rows_slice, cols_slice);
        const size_t sb = u4s8_mma_s_bytes(rows_slice, cols_slice);
        const size_t s_off = align256(wb);
        const size_t tot = s_off + sb;
        size_t o = align256(cursor);
        target->rows = int(rows_slice); target->cols = int(cols_slice); target->s_out = 1.0f;
        items.push_back({o, tot, [](uint8_t*) {},
            [target, s_off](uint8_t* d) {
                target->w_u4   = reinterpret_cast<const uint4*>(d);
                target->scales = reinterpret_cast<const half*>(d + s_off);
            }});
        gpu_u4_jobs.push_back({
            w_u8, sc_fp8, s2, int(full_cols), row_off, rows_slice, int(col_off), int(cols_slice),
            o, o + s_off
        });
        cursor = o + tot;
    }
    void add_u4s8_qkv_shard(int r, int tp, size_t cols, MatU4S8_MMA* qkv_dst, MatU4S8_MMA* kv_dst,
                            const uint8_t* qw, const uint8_t* qs, float qs2,
                            const uint8_t* kw, const uint8_t* ks, float ks2,
                            const uint8_t* vw, const uint8_t* vs, float vs2) {
        const size_t Q_R = 4096 / size_t(tp), K_R = 1024 / size_t(tp), V_R = 1024 / size_t(tp);
        const size_t Q_OFF = size_t(r) * Q_R, K_OFF = size_t(r) * K_R, V_OFF = size_t(r) * V_R;
        const size_t TOT_R = Q_R + K_R + V_R;
        const size_t wb = u4s8_mma_w_bytes(TOT_R, cols);
        const size_t sb = u4s8_mma_s_bytes(TOT_R, cols);
        const size_t s_off = align256(wb);
        const size_t tot = s_off + sb;
        const size_t q_wb = u4s8_mma_w_bytes(Q_R, cols);
        const size_t k_wb = u4s8_mma_w_bytes(K_R, cols);
        const size_t q_sb = u4s8_mma_s_bytes(Q_R, cols);
        const size_t k_sb = u4s8_mma_s_bytes(K_R, cols);
        size_t o = align256(cursor);
        qkv_dst->rows = int(TOT_R); qkv_dst->cols = int(cols); qkv_dst->s_out = 1.0f;
        kv_dst->rows  = int(K_R + V_R); kv_dst->cols = int(cols); kv_dst->s_out = 1.0f;
        items.push_back({o, tot, [](uint8_t*) {},
            [qkv_dst, kv_dst, s_off, q_wb, q_sb](uint8_t* d) {
                qkv_dst->w_u4   = reinterpret_cast<const uint4*>(d);
                qkv_dst->scales = reinterpret_cast<const half*>(d + s_off);
                kv_dst->w_u4    = reinterpret_cast<const uint4*>(d + q_wb);
                kv_dst->scales  = reinterpret_cast<const half*>(d + s_off + q_sb);
            }});
        gpu_u4_jobs.push_back({qw, qs, qs2, int(cols), Q_OFF, Q_R, 0, int(cols), o, o + s_off});
        gpu_u4_jobs.push_back({kw, ks, ks2, int(cols), K_OFF, K_R, 0, int(cols), o + q_wb, o + s_off + q_sb});
        gpu_u4_jobs.push_back({vw, vs, vs2, int(cols), V_OFF, V_R, 0, int(cols), o + q_wb + k_wb, o + s_off + q_sb + k_sb});
        cursor = o + tot;
    }
    void add_f32_u4s8(std::vector<float>&& v, size_t rows, size_t cols, MatU4S8_MMA* target) {
        auto sp = std::make_shared<std::vector<float>>(std::move(v));
        const size_t wb = u4s8_mma_w_bytes(rows, cols);
        const size_t sb = u4s8_mma_s_bytes(rows, cols);
        const size_t s_off = align256(wb);
        const size_t tot = s_off + sb;
        size_t o = align256(cursor);
        target->rows = int(rows); target->cols = int(cols); target->s_out = 1.0f;
        items.push_back({o, tot,
            [sp, rows, cols, s_off](uint8_t* p) {
                pack_f32_to_u4s8_host(sp->data(), rows, int(cols),
                    reinterpret_cast<uint4*>(p), reinterpret_cast<half*>(p + s_off), 8);
            },
            [target, s_off](uint8_t* d) {
                target->w_u4   = reinterpret_cast<const uint4*>(d);
                target->scales = reinterpret_cast<const half*>(d + s_off);
            }});
        cursor = o + tot;
    }
    bool upload(int dev_id, uint8_t*& arena, size_t& bytes, std::string& err) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id));
        bytes = align256(cursor);
        cudaError_t ce = cudaMalloc(&arena, bytes);
        if (ce != cudaSuccess) {
            err = std::string("DFlash2 cudaMalloc failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (q4::vram_guard_enabled()) {
            uint32_t* d_err = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_err, sizeof(uint32_t)));
            uint32_t arena_errs = q4::test_vram_region_gpu(arena, bytes, d_err);
            Q4_CUDA_CHECK(cudaFree(d_err));
            if (arena_errs > 0) {
                if (!q4::allow_unverified_vram()) {
                    cudaFree(arena);
                    arena = nullptr;
                    err = "GPU" + std::to_string(dev_id) + " DFlash2 arena reported " + std::to_string(arena_errs) +
                          " VRAM bit errors after quarantine (set SILEX_ALLOW_UNVERIFIED_VRAM=1 to override)";
                    return false;
                }
                std::fprintf(stderr, "[silex] WARNING: GPU%d DFlash2 arena reported %u bit errors after quarantine "
                                     "(continuing because SILEX_ALLOW_UNVERIFIED_VRAM=1)\n",
                             dev_id, arena_errs);
            }
        }
        std::vector<uint8_t> h(bytes, 0);
        for (auto& it : items) {
            it.fill(h.data() + it.off);
            it.bind(arena + it.off);
        }
        Q4_CUDA_CHECK(cudaMemcpy(arena, h.data(), bytes, cudaMemcpyHostToDevice));
        if (!gpu_u4_jobs.empty()) {
            const bool use_mse = df2_use_mse();
            constexpr size_t kChunkRows = 4096;
            size_t max_w_b = 0, max_s_b = 0;
            for (const auto& jb : gpu_u4_jobs) {
                const size_t cr = std::min(jb.n_rows, kChunkRows);
                max_w_b = std::max(max_w_b, cr * size_t(jb.n_cols / 2));
                max_s_b = std::max(max_s_b, cr * size_t(jb.n_cols / 16));
            }
            uint8_t *d_wu8 = nullptr, *d_sc = nullptr;
            uint8_t *h_wu8 = nullptr, *h_sc = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_wu8, max_w_b));
            Q4_CUDA_CHECK(cudaMalloc(&d_sc,  max_s_b));
            Q4_CUDA_CHECK(cudaHostAlloc(&h_wu8, max_w_b, cudaHostAllocDefault));
            Q4_CUDA_CHECK(cudaHostAlloc(&h_sc,  max_s_b, cudaHostAllocDefault));
            for (const auto& jb : gpu_u4_jobs) {
                const size_t full_w_stride = size_t(jb.full_K / 2);
                const size_t full_s_stride = size_t(jb.full_K / 16);
                const size_t sub_w_stride  = size_t(jb.n_cols / 2);
                const size_t sub_s_stride  = size_t(jb.n_cols / 16);
                const bool contig = (jb.col_start == 0 && jb.n_cols == jb.full_K);
                for (size_t r0 = 0; r0 < jb.n_rows; r0 += kChunkRows) {
                    const size_t cr = std::min(kChunkRows, jb.n_rows - r0);
                    const size_t wb = cr * sub_w_stride;
                    const size_t sb = cr * sub_s_stride;
                    if (contig) {
                        std::memcpy(h_wu8, jb.w_src  + (jb.row_start + r0) * full_w_stride, wb);
                        std::memcpy(h_sc,  jb.sc_src + (jb.row_start + r0) * full_s_stride, sb);
                    } else {
                        for (size_t rr = 0; rr < cr; ++rr) {
                            const size_t gr = jb.row_start + r0 + rr;
                            std::memcpy(h_wu8 + rr * sub_w_stride, jb.w_src  + gr * full_w_stride + size_t(jb.col_start / 2),  sub_w_stride);
                            std::memcpy(h_sc  + rr * sub_s_stride, jb.sc_src + gr * full_s_stride + size_t(jb.col_start / 16), sub_s_stride);
                        }
                    }
                    Q4_CUDA_CHECK(cudaMemcpy(d_wu8, h_wu8, wb, cudaMemcpyHostToDevice));
                    Q4_CUDA_CHECK(cudaMemcpy(d_sc,  h_sc,  sb, cudaMemcpyHostToDevice));
                    uint4* dst_w = reinterpret_cast<uint4*>(arena + jb.dst_w_off + u4s8_mma_w_bytes(r0, size_t(jb.n_cols)));
                    half*  dst_s = reinterpret_cast<half*> (arena + jb.dst_s_off + u4s8_mma_s_bytes(r0, size_t(jb.n_cols)));
                    const uint32_t grid = uint32_t((cr / 16ULL) * size_t(jb.n_cols / 64));
                    k_convert_raw_nvfp4_to_u4s8_mse_mma<<<grid, 32>>>(
                        d_wu8, d_sc, jb.s2, int(cr), jb.n_cols, use_mse, dst_w, dst_s);
                }
            }
            Q4_CUDA_CHECK(cudaDeviceSynchronize());
            Q4_CUDA_CHECK(cudaFreeHost(h_wu8));
            Q4_CUDA_CHECK(cudaFreeHost(h_sc));
            Q4_CUDA_CHECK(cudaFree(d_wu8));
            Q4_CUDA_CHECK(cudaFree(d_sc));
        }
        return true;
    }
};

// GPU converter: MatNVFP4_MMA -> MatU3S8_MMA (1 CTA per (mt, k2) = 16 rows x 128 cols, block = 32!)
static __global__ void k_convert_nvfp4_to_u3_mma(
    const MatNVFP4_MMA src,
    uint4* __restrict__ dst_lo2,
    uint2* __restrict__ dst_hi1,
    half*  __restrict__ dst_scales
) {
    const int n_mt    = src.rows >> 4;
    const int n_kg64  = src.cols >> 6;
    const int n_kg128 = src.cols >> 7;
    const size_t blk  = size_t(blockIdx.x);
    if (blk >= size_t(n_mt) * size_t(n_kg128)) return;
    const size_t mt = blk / size_t(n_kg128);
    const size_t k2 = blk % size_t(n_kg128);
    const int lane  = threadIdx.x; // 0..31
    const int gid   = lane >> 2;
    const int tid4  = lane & 3;

    __shared__ uint8_t s_uq[2][16][64];
    __shared__ half    s_sc[2][16];

    {
        static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        auto e2m1_f32 = [](uint32_t nib) -> float {
            float v = kE2M1[nib & 7u];
            return (nib & 8u) ? -v : v;
        };
        const int sub = lane >> 4;   // 0 or 1
        const int r   = lane & 15;   // 0..15
        const size_t kg = k2 * 2 + size_t(sub);
        const uint4*    w_in = src.w_pair + (mt * size_t(n_kg64) + kg) * 32ULL;
        const uint32_t* s_in = src.scales + (mt * size_t(n_kg64) + kg) * 16ULL;
        const int rgid = r & 7;
        const bool rhi = (r >= 8);
        const uint32_t sc4 = s_in[r];

        float vals[64];
        float amax = 0.0f;
        for (int t4 = 0; t4 < 4; ++t4) {
            const uint4 w4 = w_in[rgid * 4 + t4];
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float sc_u = fast_fp8_e4m3_to_f32((sc4 >> (u * 8)) & 0xFFu);
                const uint32_t b0 = rhi ? ((words[u] >> 8) & 0xFFu) : (words[u] & 0xFFu);
                const uint32_t b1 = rhi ? ((words[u] >> 24) & 0xFFu) : ((words[u] >> 16) & 0xFFu);
                const float v0 = e2m1_f32(b0 & 0xFu) * sc_u;
                const float v1 = e2m1_f32(b0 >> 4)   * sc_u;
                const float v2 = e2m1_f32(b1 & 0xFu) * sc_u;
                const float v3 = e2m1_f32(b1 >> 4)   * sc_u;
                vals[u * 16 + t4 * 2 + 0]     = v0;
                vals[u * 16 + t4 * 2 + 1]     = v1;
                vals[u * 16 + 8 + t4 * 2 + 0] = v2;
                vals[u * 16 + 8 + t4 * 2 + 1] = v3;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        float best_step = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        if (amax > 0.0f) {
            float best_err = 1e30f;
            for (int gi = 5; gi <= 10; ++gi) {
                const float step = (amax * (0.1f * float(gi))) / 7.0f;
                const float inv  = 1.0f / step;
                float err = 0.0f;
                for (int k = 0; k < 64; ++k) {
                    int idx_o = __float2int_rn((vals[k] * inv - 1.0f) * 0.5f);
                    int q_o   = max(-7, min(7, 2 * idx_o + 1));
                    float d   = vals[k] - float(q_o) * step;
                    err = fmaf(d, d, err);
                }
                if (err < best_err) { best_err = err; best_step = step; }
            }
        }
        const float inv_s = (best_step > 0.0f) ? (1.0f / best_step) : 0.0f;
        s_sc[sub][r] = __float2half(2.0f * best_step);
        for (int k = 0; k < 64; ++k) {
            int idx_o = __float2int_rn((vals[k] * inv_s - 1.0f) * 0.5f);
            int q_o   = max(-7, min(7, 2 * idx_o + 1));
            s_uq[sub][r][k] = uint8_t((q_o + 7) >> 1);
        }
    }
    __syncwarp();

    if (lane < 8) {
        half* so0 = dst_scales + (mt * size_t(n_kg64) + k2 * 2) * 16ULL;
        half* so1 = so0 + 16;
        so0[lane * 2 + 0] = s_sc[0][lane]; so0[lane * 2 + 1] = s_sc[0][lane + 8];
        so1[lane * 2 + 0] = s_sc[1][lane]; so1[lane * 2 + 1] = s_sc[1][lane + 8];
    }

    auto pack_sub = [&](int sub, uint32_t& lx, uint32_t& ly, uint32_t& hz) {
        lx = 0u; ly = 0u; hz = 0u;
        const int c0 = tid4 * 4;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t u0 = s_uq[sub][gid    ][0  + c0 + b];
            uint32_t u1 = s_uq[sub][gid + 8][0  + c0 + b];
            uint32_t u2 = s_uq[sub][gid    ][16 + c0 + b];
            uint32_t u3 = s_uq[sub][gid + 8][16 + c0 + b];
            uint32_t u4 = s_uq[sub][gid    ][32 + c0 + b];
            uint32_t u5 = s_uq[sub][gid + 8][32 + c0 + b];
            uint32_t u6 = s_uq[sub][gid    ][48 + c0 + b];
            uint32_t u7 = s_uq[sub][gid + 8][48 + c0 + b];
            uint32_t bx = (u0 & 3u) | ((u1 & 3u) << 2) | ((u2 & 3u) << 4) | ((u3 & 3u) << 6);
            uint32_t by = (u4 & 3u) | ((u5 & 3u) << 2) | ((u6 & 3u) << 4) | ((u7 & 3u) << 6);
            uint32_t bh = ((u0 >> 2) << 0) | ((u1 >> 2) << 1) | ((u2 >> 2) << 2) | ((u3 >> 2) << 3)
                        | ((u4 >> 2) << 4) | ((u5 >> 2) << 5) | ((u6 >> 2) << 6) | ((u7 >> 2) << 7);
            lx |= bx << (b * 8);
            ly |= by << (b * 8);
            hz |= bh << (b * 8);
        }
    };
    uint4 lo; uint2 hi;
    pack_sub(0, lo.x, lo.y, hi.x);
    pack_sub(1, lo.z, lo.w, hi.y);
    const size_t out_off = (mt * size_t(n_kg128) + k2) * 32ULL + size_t(lane);
    dst_lo2[out_off] = lo;
    dst_hi1[out_off] = hi;
}

} // namespace

void GlimmerDFlash2::launch_ar_rank(int r, float* buf, int count_f32, cudaStream_t st) const {
    if (tp_ != 2 || !ar_) return;
    static const int df2_ar_mode = []() {
        const char* f16 = std::getenv("SILEX_F16_ALLREDUCE");
        if (f16 && *f16 && std::atoi(f16) != 0) return 2;
        const char* m = std::getenv("SILEX_DF2_AR_MODE");
        if (m && *m) {
            if (std::strcmp(m, "f16") == 0) return 2;
            if (std::strcmp(m, "q8")  == 0) return 1;
            if (std::strcmp(m, "q6")  == 0) return 4;
            if (std::strcmp(m, "q5")  == 0) return 3;
            if (std::strcmp(m, "q4")  == 0) return 0;
        }
        return 0; // Default 4-CTA Q4_0 for drafter (fastest; 0-KL target verify!)
    }();
    if (df2_ar_mode == 2) {
        k_glimmer_phb_allreduce_f32_via_fp16<<<1, 512, 0, st>>>(
            buf, ar_->d_buf[r], ar_->d_flags[r], ar_->d_step[r], r, count_f32);
    } else if (df2_ar_mode == 4) {
        k_glimmer_phb_allreduce_mcta_q6<<<4, 256, 0, st>>>(
            buf, ar_->d_buf[r], ar_->d_flags[r], ar_->d_step[r], d_ar_arr_[r], d_ar_peer_[r], r, count_f32);
    } else if (df2_ar_mode == 3) {
        k_glimmer_phb_allreduce_mcta_q5<<<4, 256, 0, st>>>(
            buf, ar_->d_buf[r], ar_->d_flags[r], ar_->d_step[r], d_ar_arr_[r], d_ar_peer_[r], r, count_f32);
    } else if (df2_ar_mode == 0) {
        k_glimmer_phb_allreduce_mcta_q4<<<4, 256, 0, st>>>(
            buf, ar_->d_buf[r], ar_->d_flags[r], ar_->d_step[r], d_ar_arr_[r], d_ar_peer_[r], r, count_f32);
    } else {
        k_glimmer_phb_allreduce_mcta_q8<<<4, 256, 0, st>>>(
            buf, ar_->d_buf[r], ar_->d_flags[r], ar_->d_step[r], d_ar_arr_[r], d_ar_peer_[r], r, count_f32);
    }
}

bool GlimmerDFlash2::load(
    const std::string& assistant_dir,
    const GlimmerModel& target_model,
    std::string& err,
    q4::PhbAllReduce2* ar,
    uint32_t* d_ar_arr0, uint64_t* d_ar_peer0,
    uint32_t* d_ar_arr1, uint64_t* d_ar_peer1
) {
    auto t0 = std::chrono::steady_clock::now();
    tp_            = target_model.tp;
    ar_            = ar;
    d_ar_arr_[0]   = d_ar_arr0;
    d_ar_peer_[0]  = d_ar_peer0;
    d_ar_arr_[1]   = d_ar_arr1;
    d_ar_peer_[1]  = d_ar_peer1;

    if (!st_.open(assistant_dir, err)) return false;

    // 1. Host-resident BF16 CandidateSelector codebooks (0 MiB VRAM!)
    const q4::StTensorView *t_pred = nullptr, *t_succ = nullptr;
    if (!q4::st_require(st_, "candidate_selector.predecessor_codebook", t_pred, err)) return false;
    if (!q4::st_require(st_, "candidate_selector.successor_codebook",   t_succ, err)) return false;
    const size_t exp_cb_bytes = size_t(GlimmerConfig::kVocab) * size_t(kRank) * sizeof(uint16_t);
    auto check_cb = [&](const q4::StTensorView* t, const char* nm) -> bool {
        if (t->dtype != q4::StDtype::BF16 || t->shape.size() != 2 ||
            int(t->shape[0]) != GlimmerConfig::kVocab || int(t->shape[1]) != kRank ||
            t->nbytes != exp_cb_bytes) {
            err = std::string("Unexpected DFlash2 codebook shape/dtype/size for ") + nm;
            return false;
        }
        return true;
    };
    if (!check_cb(t_pred, "predecessor_codebook") || !check_cb(t_succ, "successor_codebook")) return false;
    h_pred_cb_ = reinterpret_cast<const uint16_t*>(t_pred->data);
    h_succ_cb_ = reinterpret_cast<const uint16_t*>(t_succ->data);

    // Pre-cache UN-NORMED mask token embedding on host once
    std::vector<float> h_mask(kEmbd);
    target_model.lookup_token_embd_raw(GlimmerConfig::kDf2MaskId, h_mask.data());

    const int H_q    = kHeads / tp_;
    const int H_kv   = kKVHeads / tp_;
    const int interL = kInter / tp_;
    const int tapsL  = (kNumTaps * kEmbd) / tp_;

    auto fail_cleanup = [&]() -> bool {
        destroy();
        return false;
    };

    const bool alloc_u3_lm = []() {
        const char* e = std::getenv("SILEX_DF2_U3_LM");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    df2_vocab_lim_ = [&]() {
        if (tp_ != 1 || !alloc_u3_lm) return 0;
        const char* e = std::getenv("SILEX_DF2_VOCAB");
        int v = (e && *e) ? std::atoi(e) : 98304;
        if (v <= 0 || v >= GlimmerConfig::kVocab) return 0;
        v = std::max(16384, (v / 32) * 32);
        return v;
    }();
    extra_mt_seen_.assign(size_t(GlimmerConfig::kVocab / 16 + 1), 0);
    n_extra_mts_ = 0;
    uploaded_extra_ = 0;

    for (int r = 0; r < tp_; ++r) {
        RankState& rk = rk_[r];
        rk.dev_id = target_model.gpu[r].dev_id;

        Df2Arena ab;
        auto validate_nv = [&](const std::string& p, size_t full_rows, size_t full_cols,
                               const q4::StTensorView*& tw, const q4::StTensorView*& ts, float& s2) -> bool {
            const q4::StTensorView* ts2 = nullptr;
            if (!q4::st_require(st_, p + ".weight", tw, err)) return false;
            if (!q4::st_require(st_, p + ".weight_scale", ts, err)) return false;
            if (!q4::st_require(st_, p + ".weight_scale_2", ts2, err)) return false;
            if (tw->dtype != q4::StDtype::U8 || tw->shape.size() != 2 ||
                size_t(tw->shape[0]) != full_rows || size_t(tw->shape[1]) != full_cols / 2 ||
                tw->nbytes != full_rows * (full_cols / 2)) {
                err = "Unexpected DFlash2 NVFP4 weight shape/dtype/size for " + p;
                return false;
            }
            if (ts->dtype != q4::StDtype::F8_E4M3 || ts->shape.size() != 2 ||
                size_t(ts->shape[0]) != full_rows || size_t(ts->shape[1]) != full_cols / 16 ||
                ts->nbytes != full_rows * (full_cols / 16)) {
                err = "Unexpected DFlash2 NVFP4 weight_scale shape/dtype/size for " + p;
                return false;
            }
            return q4::read_st_scalar_f32(ts2, s2, err);
        };
        auto add_nv = [&](const std::string& p, size_t full_rows, size_t full_cols, size_t roff, size_t rsz,
                          size_t coff, size_t csz, MatU4S8_MMA* dst_u4) -> bool {
            if (roff + rsz > full_rows || coff + csz > full_cols) {
                err = "DFlash2 NVFP4 slice out of bounds for " + p;
                return false;
            }
            const q4::StTensorView *tw = nullptr, *ts = nullptr;
            float s2 = 1.0f;
            if (!validate_nv(p, full_rows, full_cols, tw, ts, s2)) return false;
            ab.add_u4s8_slice(full_cols, roff, rsz, coff, csz, s2, dst_u4, tw->data, ts->data);
            return true;
        };
        auto add_vec = [&](const std::string& name, size_t n, const float** dst) -> bool {
            const q4::StTensorView* t = nullptr;
            if (!q4::st_require(st_, name, t, err)) return false;
            std::vector<float> v(n);
            if (!q4::read_st_1d_f32(t, n, v.data(), err, 0.0f)) return false;
            ab.add_f32(std::move(v), dst);
            return true;
        };
        auto add_mat_excl = [&](const std::string& name, size_t rows, size_t cols, MatU4S8_MMA* dst_u4) -> bool {
            const q4::StTensorView* t = nullptr;
            if (!q4::st_require(st_, name, t, err)) return false;
            std::vector<float> f(rows * cols);
            if (!q4::read_st_1d_f32(t, rows * cols, f.data(), err, 0.0f)) return false;
            ab.add_f32_u4s8(std::move(f), rows, cols, dst_u4);
            return true;
        };

        // fc_ is K-split across ranks (tapsL = 33280 / tp_)!
        if (!add_nv("fc", kEmbd, size_t(kNumTaps) * kEmbd, 0, kEmbd, size_t(r) * size_t(tapsL), size_t(tapsL), &rk.fc)) return fail_cleanup();
        if (!add_vec("hidden_norm.weight", kEmbd, &rk.hidden_norm)) return fail_cleanup();
        if (!add_vec("norm.weight", kEmbd, &rk.final_norm)) return fail_cleanup();
        if (r == 0) {
            if (!add_mat_excl("candidate_selector.hidden_projection.weight", kRank, kEmbd, &rk.sel_hproj)) return fail_cleanup();
        }

        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& lw = rk.layers[l];
            if (!add_vec(p + "input_layernorm.weight", kEmbd, &lw.input_ln)) return fail_cleanup();
            if (!add_vec(p + "post_attention_layernorm.weight", kEmbd, &lw.post_attn_ln)) return fail_cleanup();
            if (!add_vec(p + "self_attn.q_norm.weight", kHeadDim, &lw.q_norm)) return fail_cleanup();
            if (!add_vec(p + "self_attn.k_norm.weight", kHeadDim, &lw.k_norm)) return fail_cleanup();
            {
                const q4::StTensorView *qw = nullptr, *qs = nullptr, *kw = nullptr, *ks = nullptr, *vw = nullptr, *vs = nullptr;
                float fs_q = 1.0f, fs_k = 1.0f, fs_v = 1.0f;
                if (!validate_nv(p + "self_attn.q_proj", size_t(kHeads) * kHeadDim, kEmbd, qw, qs, fs_q)) return fail_cleanup();
                if (!validate_nv(p + "self_attn.k_proj", size_t(kKVHeads) * kHeadDim, kEmbd, kw, ks, fs_k)) return fail_cleanup();
                if (!validate_nv(p + "self_attn.v_proj", size_t(kKVHeads) * kHeadDim, kEmbd, vw, vs, fs_v)) return fail_cleanup();
                ab.add_u4s8_qkv_shard(r, tp_, kEmbd, &lw.qkv_proj, &lw.kv_proj,
                                      qw->data, qs->data, fs_q, kw->data, ks->data, fs_k, vw->data, vs->data, fs_v);
            }
            const size_t q_dim_loc = size_t(H_q) * kHeadDim;
            if (!add_nv(p + "self_attn.o_proj", kEmbd, 4096, 0, kEmbd, size_t(r) * q_dim_loc, q_dim_loc, &lw.o_proj)) return fail_cleanup();
            if (!add_mat_excl(p + "attention_conv.kernel_projection.weight", kDynDim, kEmbd, &lw.attn_conv_kp)) return fail_cleanup();
            if (!add_vec(p + "attention_conv.base_kernel", 4ULL * kEmbd, &lw.attn_conv_bk)) return fail_cleanup();
            if (!add_mat_excl(p + "mlp_conv.kernel_projection.weight", kDynDim, kEmbd, &lw.mlp_conv_kp)) return fail_cleanup();
            if (!add_vec(p + "mlp_conv.base_kernel", 4ULL * kEmbd, &lw.mlp_conv_bk)) return fail_cleanup();
            if (!add_nv(p + "mlp.gate_proj", kInter, kEmbd, size_t(r) * size_t(interL), size_t(interL), 0, kEmbd, &lw.mlp_gate)) return fail_cleanup();
            if (!add_nv(p + "mlp.up_proj",   kInter, kEmbd, size_t(r) * size_t(interL), size_t(interL), 0, kEmbd, &lw.mlp_up)) return fail_cleanup();
            if (!add_nv(p + "mlp.down_proj", kEmbd, kInter, 0, kEmbd, size_t(r) * size_t(interL), size_t(interL), &lw.mlp_down)) return fail_cleanup();
        }

        rk.has_allocs = true;
        if (!ab.upload(rk.dev_id, rk.vram_arena, rk.vram_bytes, err)) return fail_cleanup();

        Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
        for (int l = 0; l < kLayers; ++l) {
            alloc_dev(&rk.d_kc[l], size_t(kKvRing) * size_t(H_kv) * kHeadDim);
            alloc_dev(&rk.d_vc[l], size_t(kKvRing) * size_t(H_kv) * kHeadDim);
        }
        alloc_dev(&rk.d_mask_emb, kEmbd);
        Q4_CUDA_CHECK(cudaMemcpy(rk.d_mask_emb, h_mask.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));

        alloc_dev(&rk.d_s_pos, 3); // [0] = s_pos, [1] = anchor_tok, [2] = n_extra_mts
        alloc_dev(&rk.d_app_pos, 1);
        Q4_CUDA_CHECK(cudaHostAlloc(&rk.h_s_pos, 3 * sizeof(int32_t), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&rk.h_app_pos, sizeof(int32_t), cudaHostAllocDefault));

        alloc_dev(&rk.d_h,        size_t(kBlock) * kEmbd);
        alloc_dev(&rk.d_x,        size_t(kAppendChunk) * kEmbd);
        alloc_dev(&rk.d_x_f16,    size_t(kAppendChunk) * kEmbd);
        alloc_dev(&rk.d_dyn,      size_t(kBlock) * kDynDim);
        alloc_dev(&rk.d_qkv,      size_t(kBlock) * size_t((H_q + 2 * H_kv) * kHeadDim));
        alloc_dev(&rk.d_kv,       size_t(kAppendChunk) * size_t(2 * H_kv * kHeadDim));
        alloc_dev(&rk.d_attn_acc, size_t(kBlock) * size_t(H_q) * kSplitK * kHeadDim);
        alloc_dev(&rk.d_attn_m,   size_t(kBlock) * size_t(H_q) * kSplitK);
        alloc_dev(&rk.d_attn_l,   size_t(kBlock) * size_t(H_q) * kSplitK);
        alloc_dev(&rk.d_mlp_mid,  size_t(kBlock) * size_t(interL));
        alloc_dev(&rk.d_sub_out,  size_t(kBlock) * kEmbd);
        if (r == 0) alloc_dev(&rk.d_hp, size_t(kDraftMax) * kRank);

        const size_t max_k_act = size_t(std::max(tapsL, std::max(kEmbd, interL)));
        const size_t max_el    = size_t(kAppendChunk) * max_k_act;
        alloc_dev(&rk.d_act.q,     max_el);
        alloc_dev(&rk.d_act.sc,    max_el / 64ULL);
        alloc_dev(&rk.d_act.bias8, max_el / 64ULL);
        alloc_dev(&rk.d_act.meta,  (max_k_act / 64ULL) * ActI8_G64::kMetaMaxT);
        alloc_dev(&rk.d_act_mlp.q,     size_t(kBlock) * size_t(interL));
        alloc_dev(&rk.d_act_mlp.sc,    size_t(kBlock) * size_t(interL / 64));
        alloc_dev(&rk.d_act_mlp.bias8, size_t(kBlock) * size_t(interL / 64));
        alloc_dev(&rk.d_act_mlp.meta,  size_t(interL / 64) * ActI8_G64::kMetaMaxT);
        alloc_dev(&rk.d_qpk,           size_t(kEmbd / 64) * 2ULL * 32ULL);

        alloc_dev(&rk.d_top16_blk_v, size_t(kDraftMax) * kTop16FusedTotal * 16);
        alloc_dev(&rk.d_top16_blk_i, size_t(kDraftMax) * kTop16FusedTotal * 16);
        alloc_dev(&rk.d_top16_v,     size_t(kDraftMax) * 16);
        alloc_dev(&rk.d_top16_i,     size_t(kDraftMax) * 16);
        Q4_CUDA_CHECK(cudaHostAlloc(&rk.h_top16_v, size_t(kDraftMax) * 16 * sizeof(float), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&rk.h_top16_i, size_t(kDraftMax) * 16 * sizeof(int32_t), cudaHostAllocDefault));
        alloc_dev(&rk.d_extra_mts, size_t(kMaxExtraMts));
        Q4_CUDA_CHECK(cudaHostAlloc(&rk.h_extra_mts, size_t(kMaxExtraMts) * sizeof(int32_t), cudaHostAllocDefault));

        // Build dedicated 3-bit MSE shadow LM head on GPU (~0.08 s, drafter only; target stays 4-bit!)
        if (alloc_u3_lm) {
            const bool src_is_nv = (target_model.gpu[r].lm_head_nv.w_pair != nullptr);
            const int lm_r = src_is_nv ? target_model.gpu[r].lm_head_nv.rows : target_model.gpu[r].lm_head.rows;
            const int lm_c = src_is_nv ? target_model.gpu[r].lm_head_nv.cols : target_model.gpu[r].lm_head.cols;
            const size_t n_mt    = size_t(lm_r / 16);
            const size_t n_kg64  = size_t(lm_c / 64);
            const size_t n_kg128 = size_t(lm_c / 128);
            Q4_CUDA_CHECK(cudaMalloc(&rk.d_lm_u3_lo2, n_mt * n_kg128 * 32ULL * sizeof(uint4)));
            Q4_CUDA_CHECK(cudaMalloc(&rk.d_lm_u3_hi1, n_mt * n_kg128 * 32ULL * sizeof(uint2)));
            Q4_CUDA_CHECK(cudaMalloc(&rk.d_lm_u3_sc,  n_mt * n_kg64  * 16ULL * sizeof(half)));
            if (src_is_nv) {
                k_convert_nvfp4_to_u3_mma<<<uint32_t(n_mt * n_kg128), 32>>>(
                    target_model.gpu[r].lm_head_nv, rk.d_lm_u3_lo2, rk.d_lm_u3_hi1, rk.d_lm_u3_sc);
            } else {
                k_convert_u4_to_u3_mma<<<uint32_t(n_mt * n_kg128), 32>>>(
                    target_model.gpu[r].lm_head, rk.d_lm_u3_lo2, rk.d_lm_u3_hi1, rk.d_lm_u3_sc);
            }
            Q4_CUDA_CHECK(cudaDeviceSynchronize());
            rk.df2_lm_u3.w_lo2  = rk.d_lm_u3_lo2;
            rk.df2_lm_u3.w_hi1  = rk.d_lm_u3_hi1;
            rk.df2_lm_u3.scales = rk.d_lm_u3_sc;
            rk.df2_lm_u3.s_out  = src_is_nv ? target_model.gpu[r].lm_head_nv.s2 : target_model.gpu[r].lm_head.s_out;
            rk.df2_lm_u3.rows   = lm_r;
            rk.df2_lm_u3.cols   = lm_c;
        }

        // Note: when use_u3_mlp_ is true, MLP layers were already packed directly from raw NVFP4 -> 11-pt MSE U3xS8
        // inside Df2Arena::upload (zero double-quantization and zero duplicate 4-bit MLP VRAM!).
    }

    Q4_CUDA_CHECK(cudaSetDevice(rk_[0].dev_id));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_anchor_emb_, kEmbd * sizeof(float), cudaHostAllocDefault));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_hp_,         size_t(kDraftMax) * kRank * sizeof(float), cudaHostAllocDefault));

    loaded_ = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[glimmer-df2] Loaded TP=%d U4xS8 INT8-TC DFlash-2 assistant (%.2f GiB VRAM/GPU, 0 MiB codebooks) in %.2f s\n",
                 tp_, rk_[0].vram_bytes / 1073741824.0, sec);
    return true;
}

void GlimmerDFlash2::destroy() {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    for (int r = 0; r < 2; ++r) {
        RankState& rk = rk_[r];
        if (!rk.has_allocs) continue;
        cudaSetDevice(rk.dev_id);
        if (rk.graph_draft) { cudaGraphExecDestroy(rk.graph_draft); rk.graph_draft = nullptr; }
        for (int k = 0; k <= kMaxCommit; ++k) {
            if (rk.graph_append[k]) { cudaGraphExecDestroy(rk.graph_append[k]); rk.graph_append[k] = nullptr; }
        }
        cf(rk.vram_arena);
        for (int l = 0; l < kLayers; ++l) { cf(rk.d_kc[l]); cf(rk.d_vc[l]); }
        cf(rk.d_mask_emb); cf(rk.d_s_pos); cf(rk.d_app_pos);
        cf(rk.d_h); cf(rk.d_x); cf(rk.d_x_f16); cf(rk.d_dyn);
        cf(rk.d_qkv); cf(rk.d_kv);
        cf(rk.d_attn_acc); cf(rk.d_attn_m); cf(rk.d_attn_l);
        cf(rk.d_mlp_mid); cf(rk.d_sub_out); cf(rk.d_hp);
        cf(rk.d_act.q); cf(rk.d_act.sc); cf(rk.d_act.bias8); cf(rk.d_act.meta);
        cf(rk.d_act_mlp.q); cf(rk.d_act_mlp.sc); cf(rk.d_act_mlp.bias8); cf(rk.d_act_mlp.meta);
        cf(rk.d_qpk);
        cf(rk.d_top16_blk_v); cf(rk.d_top16_blk_i); cf(rk.d_top16_v); cf(rk.d_top16_i);
        cf(rk.d_extra_mts); ch(rk.h_extra_mts);
        cf(rk.d_lm_u3_lo2); cf(rk.d_lm_u3_hi1); cf(rk.d_lm_u3_sc);
        rk.df2_lm_u3 = {};
        ch(rk.h_s_pos); ch(rk.h_app_pos); ch(rk.h_top16_v); ch(rk.h_top16_i);
        rk.has_allocs = false;
    }
    ch(h_anchor_emb_);
    ch(h_hp_);
    st_.close();
    loaded_ = false;
}

void GlimmerDFlash2::reset_high_ids() {
    if (extra_mt_seen_.empty()) return;
    std::fill(extra_mt_seen_.begin(), extra_mt_seen_.end(), 0);
    n_extra_mts_    = 0;
    uploaded_extra_ = 0;
}

void GlimmerDFlash2::register_high_ids(const int32_t* toks, int n) {
    if (!loaded_ || df2_vocab_lim_ <= 0 || !toks || n <= 0) return;
    const int min_mt = df2_vocab_lim_ >> 4;
    const int max_mt = GlimmerConfig::kVocab >> 4;
    for (int i = 0; i < n; ++i) {
        const int32_t t = toks[i];
        if (t < df2_vocab_lim_ || t >= GlimmerConfig::kVocab) continue;
        const int mt = t >> 4;
        if (mt >= min_mt && mt < max_mt && !extra_mt_seen_[size_t(mt)] && n_extra_mts_ < kMaxExtraMts) {
            extra_mt_seen_[size_t(mt)] = 1;
            rk_[0].h_extra_mts[n_extra_mts_++] = mt;
        }
    }
}

void GlimmerDFlash2::reset(cudaStream_t s0, cudaStream_t s1) {
    if (!loaded_) return;
    reset_high_ids();
    const int H_kv = kKVHeads / tp_;
    cudaStream_t streams[2] = {s0, s1};
    for (int r = 0; r < tp_; ++r) {
        RankState& rk = rk_[r];
        Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
        const size_t bytes = size_t(kKvRing) * size_t(H_kv) * kHeadDim * sizeof(half);
        for (int l = 0; l < kLayers; ++l) {
            if (streams[r]) {
                Q4_CUDA_CHECK(cudaMemsetAsync(rk.d_kc[l], 0, bytes, streams[r]));
                Q4_CUDA_CHECK(cudaMemsetAsync(rk.d_vc[l], 0, bytes, streams[r]));
            } else {
                Q4_CUDA_CHECK(cudaMemset(rk.d_kc[l], 0, bytes));
                Q4_CUDA_CHECK(cudaMemset(rk.d_vc[l], 0, bytes));
            }
        }
    }
}

size_t GlimmerDFlash2::kv_snapshot_bytes_per_rank() const {
    if (!loaded_) return 0;
    const int H_kv = kKVHeads / tp_;
    return size_t(kLayers) * 2ULL * size_t(kKvRing) * size_t(H_kv) * kHeadDim * sizeof(half);
}

void GlimmerDFlash2::save_kv_snapshot(
    half* dst_g0, half* dst_g1, int seq_len,
    cudaStream_t s0, cudaStream_t s1
) const {
    if (!loaded_ || seq_len <= 0) return;
    const int H_kv = kKVHeads / tp_;
    const size_t row_elems = size_t(H_kv) * kHeadDim;
    const size_t layer_elems = size_t(kKvRing) * row_elems;
    const int win = std::min(seq_len, kKvRing);
    const int start_ring = (seq_len - win) & (kKvRing - 1);
    const int n1 = std::min(win, kKvRing - start_ring);
    const int n2 = win - n1;
    half* dsts[2] = {dst_g0, dst_g1};
    cudaStream_t streams[2] = {s0, s1};
    for (int r = 0; r < tp_; ++r) {
        if (!dsts[r]) continue;
        const RankState& rk = rk_[r];
        Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
        for (int l = 0; l < kLayers; ++l) {
            half* dk = dsts[r] + (size_t(l) * 2ULL) * layer_elems;
            half* dv = dsts[r] + (size_t(l) * 2ULL + 1ULL) * layer_elems;
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                dk + size_t(start_ring) * row_elems,
                rk.d_kc[l] + size_t(start_ring) * row_elems,
                size_t(n1) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                dv + size_t(start_ring) * row_elems,
                rk.d_vc[l] + size_t(start_ring) * row_elems,
                size_t(n1) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
            if (n2 > 0) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    dk, rk.d_kc[l], size_t(n2) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    dv, rk.d_vc[l], size_t(n2) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
            }
        }
    }
}

void GlimmerDFlash2::restore_kv_snapshot(
    const half* src_g0, const half* src_g1, int seq_len,
    cudaStream_t s0, cudaStream_t s1
) {
    if (!loaded_ || seq_len <= 0) return;
    const int H_kv = kKVHeads / tp_;
    const size_t row_elems = size_t(H_kv) * kHeadDim;
    const size_t layer_elems = size_t(kKvRing) * row_elems;
    const int win = std::min(seq_len, kKvRing);
    const int start_ring = (seq_len - win) & (kKvRing - 1);
    const int n1 = std::min(win, kKvRing - start_ring);
    const int n2 = win - n1;
    const half* srcs[2] = {src_g0, src_g1};
    cudaStream_t streams[2] = {s0, s1};
    for (int r = 0; r < tp_; ++r) {
        if (!srcs[r]) continue;
        RankState& rk = rk_[r];
        Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
        for (int l = 0; l < kLayers; ++l) {
            const half* sk = srcs[r] + (size_t(l) * 2ULL) * layer_elems;
            const half* sv = srcs[r] + (size_t(l) * 2ULL + 1ULL) * layer_elems;
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                rk.d_kc[l] + size_t(start_ring) * row_elems,
                sk + size_t(start_ring) * row_elems,
                size_t(n1) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                rk.d_vc[l] + size_t(start_ring) * row_elems,
                sv + size_t(start_ring) * row_elems,
                size_t(n1) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
            if (n2 > 0) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    rk.d_kc[l], sk, size_t(n2) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    rk.d_vc[l], sv, size_t(n2) * row_elems * sizeof(half), cudaMemcpyDeviceToDevice, streams[r]));
            }
        }
    }
}

void GlimmerDFlash2::append_context_taps(
    const float* d_taps_g0, const float* d_taps_g1,
    int pos0, int n, cudaStream_t s0, cudaStream_t s1
) {
    if (!loaded_ || n <= 0) return;
    const float* taps_ptrs[2] = {d_taps_g0, d_taps_g1};
    cudaStream_t streams[2]   = {s0, s1};
    const int full_taps = kNumTaps * kEmbd;
    const int tapsL     = full_taps / tp_;
    const int H_kv      = kKVHeads / tp_;

    auto record_chunk = [&](int r, const float* taps_ptr, int nb, const int32_t* pos_dev, int pos_imm, cudaStream_t st) {
        RankState& rk = rk_[r];
        k_df2_f32_slice_to_i8_g64<<<dim3((tapsL / 64 + 7) / 8, nb), 256, 0, st>>>(
            taps_ptr, rk.d_act, full_taps, r * tapsL, tapsL);
        launch_gemm_u4s8_mma<0>(rk.fc, rk.d_act, rk.d_x, nb, st);
        if (tp_ == 2) launch_ar_rank(r, rk.d_x, nb * kEmbd, st);
        k_glimmer_rmsnorm_f32_to_i8_g64<<<nb, 256, 0, st>>>(rk.d_x, rk.hidden_norm, rk.d_act, GlimmerConfig::kRmsEps);
        for (int l = 0; l < kLayers; ++l) {
            launch_gemm_u4s8_mma<0>(rk.layers[l].kv_proj, rk.d_act, rk.d_kv, nb, st);
            if (tp_ == 1) {
                k_df2_glimmer_store_ctx_kv<1><<<dim3(H_kv, nb), 128, 0, st>>>(
                    rk.d_kv, rk.layers[l].k_norm, rk.d_kc[l], rk.d_vc[l], pos_dev, pos_imm);
            } else {
                k_df2_glimmer_store_ctx_kv<2><<<dim3(H_kv, nb), 128, 0, st>>>(
                    rk.d_kv, rk.layers[l].k_norm, rk.d_kc[l], rk.d_vc[l], pos_dev, pos_imm);
            }
        }
    };

    if (n <= kMaxCommit) {
        for (int r = 0; r < tp_; ++r) {
            RankState& rk = rk_[r];
            Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
            if (rk.cached_taps_ptr != taps_ptrs[r]) {
                for (int k = 1; k <= kMaxCommit; ++k) {
                    if (rk.graph_append[k]) { cudaGraphExecDestroy(rk.graph_append[k]); rk.graph_append[k] = nullptr; }
                }
                rk.cached_taps_ptr = taps_ptrs[r];
            }
            *rk.h_app_pos = pos0;
            Q4_CUDA_CHECK(cudaMemcpyAsync(rk.d_app_pos, rk.h_app_pos, sizeof(int32_t), cudaMemcpyHostToDevice, streams[r]));
            if (!rk.graph_append[n]) {
                cudaGraph_t g = nullptr;
                Q4_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeRelaxed));
                record_chunk(r, taps_ptrs[r], n, rk.d_app_pos, 0, streams[r]);
                Q4_CUDA_CHECK(cudaStreamEndCapture(streams[r], &g));
                Q4_CUDA_CHECK(cudaGraphInstantiate(&rk.graph_append[n], g, nullptr, nullptr, 0));
                Q4_CUDA_CHECK(cudaGraphDestroy(g));
                Q4_CUDA_CHECK(cudaGraphUpload(rk.graph_append[n], streams[r]));
            }
        }
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(rk_[r].dev_id));
            Q4_CUDA_CHECK(cudaGraphLaunch(rk_[r].graph_append[n], streams[r]));
        }
        return;
    }

    for (int off = 0; off < n; off += kAppendChunk) {
        const int nb = std::min(kAppendChunk, n - off);
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(rk_[r].dev_id));
            record_chunk(r, taps_ptrs[r] + size_t(off) * size_t(full_taps), nb, nullptr, pos0 + off, streams[r]);
        }
    }
}

void GlimmerDFlash2::run_draft_graph(
    int s,
    int32_t anchor_tok,
    const GlimmerModel& target_model,
    cudaStream_t s0,
    cudaStream_t s1,
    float* lm_logits_g0,
    float* lm_logits_g1
) {
    cudaStream_t streams[2] = {s0, s1};
    float* lm_ptrs[2]       = {lm_logits_g0, lm_logits_g1};

    // 1. Upload ONLY 12 bytes ([s_pos, anchor_tok, n_extra_mts]) per rank + any newly seen high-ID M-tiles!
    for (int r = 0; r < tp_; ++r) {
        RankState& rk = rk_[r];
        Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
        rk.h_s_pos[0] = s;
        rk.h_s_pos[1] = anchor_tok;
        rk.h_s_pos[2] = (r == 0) ? n_extra_mts_ : 0;
        Q4_CUDA_CHECK(cudaMemcpyAsync(rk.d_s_pos, rk.h_s_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, streams[r]));
        if (r == 0 && df2_vocab_lim_ > 0 && n_extra_mts_ > uploaded_extra_) {
            const int diff = n_extra_mts_ - uploaded_extra_;
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                rk.d_extra_mts + uploaded_extra_, rk.h_extra_mts + uploaded_extra_,
                size_t(diff) * sizeof(int32_t), cudaMemcpyHostToDevice, streams[r]));
            uploaded_extra_ = n_extra_mts_;
        }
    }

    // 2. Capture unified TP-sharded DFlash-2 body + shared LM Head + Top-16 CUDA Graph per rank!
    bool need_capture = false;
    for (int r = 0; r < tp_; ++r) {
        if (!rk_[r].graph_draft || rk_[r].cached_lm_ptr != lm_ptrs[r]) need_capture = true;
    }
    if (need_capture) {
        const bool df2_softcap = []() {
            const char* e = std::getenv("SILEX_DF2_SOFTCAP");
            return (e && *e) ? (std::atoi(e) != 0) : false;
        }();
        const float df2_lm_scale = q4::parse_env_float(
            "SILEX_DF2_LM_MULT", 1.0f / GlimmerConfig::kOutputMult, 1e-3f, 100.0f);
        const int H_q    = kHeads / tp_;
        const int H_kv   = kKVHeads / tp_;

        for (int r = 0; r < tp_; ++r) {
            RankState& rk = rk_[r];
            const auto& gm = target_model.gpu[r];
            cudaStream_t st = streams[r];
            Q4_CUDA_CHECK(cudaSetDevice(rk.dev_id));
            if (rk.graph_draft) { cudaGraphExecDestroy(rk.graph_draft); rk.graph_draft = nullptr; }

            MatU4S8_MMA lm = gm.lm_head;
            lm.s_out *= df2_lm_scale;

            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            k_glimmer_emb_lookup_raw<<<1, 256, 0, st>>>(rk.d_s_pos + 1, gm.d_emb_u8, gm.d_emb_sc, gm.d_emb_s2, rk.d_h);
            k_df2_fill_mask_emb<<<kDraftMax, 256, 0, st>>>(rk.d_mask_emb, rk.d_h);
            k_df2_rmsnorm_f32_to_f16_and_i8<<<kBlock, 256, 0, st>>>(rk.d_h, rk.layers[0].input_ln, rk.d_x_f16, rk.d_act);

            for (int l = 0; l < kLayers; ++l) {
                const auto& lw = rk.layers[l];
                // Attention sublayer (sharded across TP ranks!)
                launch_gemm_u4s8_mma<0>(lw.attn_conv_kp, rk.d_act, rk.d_dyn, kBlock, st);
                k_df2_glimmer_dyn_conv_prep_i8_kpk<2><<<kBlock, 256, 0, st>>>(rk.d_x_f16, rk.d_dyn, lw.attn_conv_bk, rk.d_qpk, rk.d_act.meta);
                k_gemm_u4s8_mma_2mt_sk4_kpk<2, 0><<<(lw.qkv_proj.rows + 31) / 32, 128, 0, st>>>(lw.qkv_proj, rk.d_qpk, rk.d_act.meta, rk.d_qkv, kBlock);
                if (tp_ == 1) {
                    k_df2_glimmer_prep_block_qk<1><<<dim3(H_q + H_kv, kBlock), 128, 0, st>>>(
                        rk.d_qkv, lw.q_norm, lw.k_norm, rk.d_s_pos);
                    k_df2_glimmer_block_attn_tc_splitk<1><<<dim3(H_kv, kSplitK), 128, 0, st>>>(
                        rk.d_qkv, rk.d_kc[l], rk.d_vc[l], rk.d_attn_acc, rk.d_attn_m, rk.d_attn_l, rk.d_s_pos);
                    k_df2_glimmer_attn_merge_i8_g64<1><<<dim3(H_q, kBlock), 64, 0, st>>>(
                        rk.d_attn_acc, rk.d_attn_m, rk.d_attn_l, rk.d_act);
                } else {
                    k_df2_glimmer_prep_block_qk<2><<<dim3(H_q + H_kv, kBlock), 128, 0, st>>>(
                        rk.d_qkv, lw.q_norm, lw.k_norm, rk.d_s_pos);
                    k_df2_glimmer_block_attn_tc_splitk<2><<<dim3(H_kv, kSplitK), 128, 0, st>>>(
                        rk.d_qkv, rk.d_kc[l], rk.d_vc[l], rk.d_attn_acc, rk.d_attn_m, rk.d_attn_l, rk.d_s_pos);
                    k_df2_glimmer_attn_merge_i8_g64<2><<<dim3(H_q, kBlock), 64, 0, st>>>(
                        rk.d_attn_acc, rk.d_attn_m, rk.d_attn_l, rk.d_act);
                }
                launch_gemm_u4s8_mma<0>(lw.o_proj, rk.d_act, rk.d_sub_out, kBlock, st);
                if (tp_ == 2) launch_ar_rank(r, rk.d_sub_out, kBlock * kEmbd, st);
                k_df2_glimmer_dyn_conv_finish_rmsnorm_i8_g64<<<kBlock, 256, 0, st>>>(
                    rk.d_sub_out, rk.d_dyn, lw.attn_conv_bk, rk.d_h, lw.post_attn_ln, rk.d_x_f16, rk.d_act, 0);

                // MLP sublayer (sharded across TP ranks!)
                launch_gemm_u4s8_mma<0>(lw.mlp_conv_kp, rk.d_act, rk.d_dyn, kBlock, st);
                k_df2_glimmer_dyn_conv_prep_i8_g64<<<kBlock, 256, 0, st>>>(rk.d_x_f16, rk.d_dyn, lw.mlp_conv_bk, rk.d_act);
                launch_mlp_gate_up_silu_to_i8_g64(lw.mlp_gate, lw.mlp_up, rk.d_act, rk.d_mlp_mid, rk.d_act_mlp, kBlock, st);
                launch_gemm_u4s8_mma<0>(lw.mlp_down, rk.d_act_mlp, rk.d_sub_out, kBlock, st);
                if (tp_ == 2) launch_ar_rank(r, rk.d_sub_out, kBlock * kEmbd, st);

                const bool is_last   = (l + 1 == kLayers);
                const float* next_ln = is_last ? rk.final_norm : rk.layers[l + 1].input_ln;
                const int next_B     = is_last ? kDraftMax : kBlock;
                const int next_off   = is_last ? 1 : 0;
                const bool need_last_f16 = (gm.lm_head_nv.w_pair != nullptr);
                k_df2_glimmer_dyn_conv_finish_rmsnorm_i8_g64<<<next_B, 256, 0, st>>>(
                    rk.d_sub_out, rk.d_dyn, lw.mlp_conv_bk, rk.d_h, next_ln,
                    (is_last && !need_last_f16) ? nullptr : rk.d_x_f16, rk.d_act, next_off,
                    is_last ? rk.d_qpk : nullptr);
            }

            // Rank 0 also projects CandidateSelector hidden [15, 256] directly!
            if (r == 0) {
                launch_gemm_u4s8_mma<0>(rk.sel_hproj, rk.d_act, rk.d_hp, kDraftMax, st);
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_hp_, rk.d_hp, size_t(kDraftMax) * kRank * sizeof(float), cudaMemcpyDeviceToHost, st));
            }

            // BOTH ranks already have identical final rk.d_act / rk.d_x_f16 -> run sharded LM Head + Top-16 directly!
            const bool use_u3_lm = []() {
                const char* e = std::getenv("SILEX_DF2_U3_LM");
                return (e && *e) ? (std::atoi(e) != 0) : true;
            }();
            const bool use_fused_u3_slice = (use_u3_lm && rk.df2_lm_u3.w_lo2 != nullptr &&
                                             tp_ == 1 && df2_vocab_lim_ > 0 && df2_vocab_lim_ < gm.lm_rows);
            if (use_fused_u3_slice) {
                MatU3S8_MMA lm3 = rk.df2_lm_u3;
                lm3.s_out *= df2_lm_scale;
                if (df2_softcap) {
                    k_gemm_u3s8_mma_top16_fused_kpk<2, 1><<<kTop16FusedMain, 128, 0, st>>>(
                        lm3, rk.d_qpk, rk.d_act.meta, df2_vocab_lim_, gm.lm_row_offset, kTop16FusedTotal,
                        rk.d_top16_blk_v, rk.d_top16_blk_i, kDraftMax);
                    k_gemm_u3s8_mma_extra_top16_kpk<2, 1><<<kTop16FusedExtra, 128, 0, st>>>(
                        lm3, rk.d_qpk, rk.d_act.meta, rk.d_extra_mts, rk.d_s_pos + 2, gm.lm_row_offset,
                        kTop16FusedMain, kTop16FusedTotal, rk.d_top16_blk_v, rk.d_top16_blk_i, kDraftMax);
                } else {
                    k_gemm_u3s8_mma_top16_fused_kpk<2, 0><<<kTop16FusedMain, 128, 0, st>>>(
                        lm3, rk.d_qpk, rk.d_act.meta, df2_vocab_lim_, gm.lm_row_offset, kTop16FusedTotal,
                        rk.d_top16_blk_v, rk.d_top16_blk_i, kDraftMax);
                    k_gemm_u3s8_mma_extra_top16_kpk<2, 0><<<kTop16FusedExtra, 128, 0, st>>>(
                        lm3, rk.d_qpk, rk.d_act.meta, rk.d_extra_mts, rk.d_s_pos + 2, gm.lm_row_offset,
                        kTop16FusedMain, kTop16FusedTotal, rk.d_top16_blk_v, rk.d_top16_blk_i, kDraftMax);
                }
                k_df2_glimmer_top16_s2_256<<<kDraftMax, 256, 0, st>>>(
                    rk.d_top16_blk_v, rk.d_top16_blk_i, rk.d_top16_v, rk.d_top16_i);
            } else {
                if (use_u3_lm && rk.df2_lm_u3.w_lo2 != nullptr) {
                    MatU3S8_MMA lm3 = rk.df2_lm_u3;
                    lm3.s_out *= df2_lm_scale;
                    if (df2_softcap) k_gemm_u3s8_mma_2mt_sk4<2, 1><<<(lm3.rows + 31) / 32, 128, 0, st>>>(lm3, rk.d_act, lm_ptrs[r], kDraftMax);
                    else             k_gemm_u3s8_mma_2mt_sk4<2, 0><<<(lm3.rows + 31) / 32, 128, 0, st>>>(lm3, rk.d_act, lm_ptrs[r], kDraftMax);
                } else if (gm.lm_head_nv.w_pair != nullptr) {
                    MatNVFP4_MMA lm_nv = gm.lm_head_nv;
                    lm_nv.s2 *= df2_lm_scale;
                    if (df2_softcap) launch_gemm_nvfp4_mma<1>(lm_nv, rk.d_x_f16, lm_ptrs[r], kDraftMax, st);
                    else             launch_gemm_nvfp4_mma<0>(lm_nv, rk.d_x_f16, lm_ptrs[r], kDraftMax, st);
                } else {
                    if (df2_softcap) launch_gemm_u4s8_mma<1>(lm, rk.d_act, lm_ptrs[r], kDraftMax, st);
                    else             launch_gemm_u4s8_mma<0>(lm, rk.d_act, lm_ptrs[r], kDraftMax, st);
                }
                k_df2_glimmer_top16_s1<<<dim3(kTop16Chunks, kDraftMax), 256, 0, st>>>(
                    lm_ptrs[r], gm.lm_rows, gm.lm_row_offset, rk.d_top16_blk_v, rk.d_top16_blk_i);
                k_df2_glimmer_top16_s2<<<kDraftMax, 256, 0, st>>>(
                    rk.d_top16_blk_v, rk.d_top16_blk_i, rk.d_top16_v, rk.d_top16_i);
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(rk.h_top16_v, rk.d_top16_v, size_t(kDraftMax) * 16 * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(rk.h_top16_i, rk.d_top16_i, size_t(kDraftMax) * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));

            Q4_CUDA_CHECK(cudaStreamEndCapture(st, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&rk.graph_draft, g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(rk.graph_draft, st));
            rk.cached_lm_ptr = lm_ptrs[r];
        }
    }

    // 3. Launch unified CUDA graphs in parallel on GPU 0 & GPU 1!
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(rk_[r].dev_id));
        Q4_CUDA_CHECK(cudaGraphLaunch(rk_[r].graph_draft, streams[r]));
    }
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(rk_[r].dev_id));
        Q4_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
    }
}

void GlimmerDFlash2::draft_block(
    int s,
    int32_t anchor_tok,
    const GlimmerModel& target_model,
    cudaStream_t s0,
    cudaStream_t s1,
    float* lm_logits_g0,
    float* lm_logits_g1,
    int32_t* out_draft15,
    float*   out_probs15,
    const q4::SamplingParams* sp,
    q4::FastRng* rng,
    q4::DraftDist* out_q15
) {
    run_draft_graph(s, anchor_tok, target_model, s0, s1, lm_logits_g0, lm_logits_g1);

    // 4. Host CandidateSelector pairwise path search over 15 draft positions (< 15 us!)
    auto sanitize_cand = [](float v, int32_t id) -> std::pair<float, int32_t> {
        if (!std::isfinite(v) || id < 0 || id >= GlimmerConfig::kVocab) return {-1e30f, 0};
        return {v, id};
    };
    int32_t pred = (anchor_tok >= 0 && anchor_tok < GlimmerConfig::kVocab) ? anchor_tok : 0;
    for (int i = 0; i < kDraftMax; ++i) {
        std::pair<float, int32_t> merged[32];
        if (tp_ == 1) {
            for (int k = 0; k < 16; ++k) merged[k] = sanitize_cand(rk_[0].h_top16_v[i * 16 + k], rk_[0].h_top16_i[i * 16 + k]);
        } else {
            for (int k = 0; k < 16; ++k) {
                merged[k]      = sanitize_cand(rk_[0].h_top16_v[i * 16 + k], rk_[0].h_top16_i[i * 16 + k]);
                merged[16 + k] = sanitize_cand(rk_[1].h_top16_v[i * 16 + k], rk_[1].h_top16_i[i * 16 + k]);
            }
            std::partial_sort(merged, merged + 16, merged + 32,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        const float* hp_i = h_hp_ + i * kRank;
        const uint16_t* row_a = h_pred_cb_ + size_t(pred) * kRank;
        alignas(32) float mod[kRank];
        bf16_mul_f32_256(row_a, hp_i, mod);

        float scores[16];
        int32_t cand_ids[16];
        int best_k = 0;
        float best_sc = -1e30f;
        for (int k = 0; k < 16; ++k) {
            const int32_t cid = merged[k].second;
            cand_ids[k] = cid;
            const uint16_t* row_b = h_succ_cb_ + size_t(cid) * kRank;
            float sc = merged[k].first + bf16_dot_f32_256(row_b, mod);
            if (!std::isfinite(sc)) sc = -1e30f;
            scores[k] = sc;
            if (scores[k] > best_sc) { best_sc = scores[k]; best_k = k; }
        }

        float sum_e = 0.0f;
        for (int k = 0; k < 16; ++k) sum_e += std::exp(scores[k] - best_sc);
        if (out_probs15) out_probs15[i] = 1.0f / sum_e;

        if (sp != nullptr && sp->temperature > 0.0f && rng != nullptr && out_q15 != nullptr) {
            std::pair<float, int32_t> sorted[16];
            for (int k = 0; k < 16; ++k) sorted[k] = {scores[k], cand_ids[k]};
            std::sort(sorted, sorted + 16, [](const auto& a, const auto& b) { return a.first > b.first; });
            const float inv_t = 1.0f / std::max(sp->temperature * 0.35f, 1e-5f);
            double z = 0.0, raw_p[16];
            for (int k = 0; k < 16; ++k) {
                raw_p[k] = std::exp(double(sorted[k].first - sorted[0].first) * inv_t);
                z += raw_p[k];
            }
            const double inv_z = 1.0 / std::max(z, 1e-30);
            int n = 0; double cum = 0.0;
            for (int k = 0; k < 16; ++k) {
                double p = raw_p[k] * inv_z;
                out_q15[i].ids[n]   = sorted[k].second;
                out_q15[i].probs[n] = float(p);
                n++; cum += p;
                if (sp->top_p < 1.0f && cum >= double(sp->top_p)) break;
            }
            out_q15[i].n = n;
            const double inv_c = 1.0 / std::max(cum, 1e-30);
            for (int k = 0; k < n; ++k) out_q15[i].probs[k] = float(double(out_q15[i].probs[k]) * inv_c);
            const float u = rng->uniform();
            float acc = 0.0f;
            pred = out_q15[i].ids[n - 1];
            for (int k = 0; k < n; ++k) {
                acc += out_q15[i].probs[k];
                if (u <= acc) { pred = out_q15[i].ids[k]; break; }
            }
        } else {
            if (out_q15) out_q15[i].n = 0;
            pred = cand_ids[best_k];
        }
        out_draft15[i] = pred;
    }
}

void GlimmerDFlash2::draft_tree(
    int s,
    int32_t anchor_tok,
    int max_T,
    const GlimmerModel& target_model,
    cudaStream_t s0,
    cudaStream_t s1,
    float* lm_logits_g0,
    float* lm_logits_g1,
    DraftTree& out_tree
) {
    max_T = std::clamp(max_T, 2, kMaxTreeT);
    run_draft_graph(s, anchor_tok, target_model, s0, s1, lm_logits_g0, lm_logits_g1);

    // 1. Merge top-16 candidates per draft position [0..14]
    auto sanitize_cand = [](float v, int32_t id) -> std::pair<float, int32_t> {
        if (!std::isfinite(v) || id < 0 || id >= GlimmerConfig::kVocab) return {-1e30f, 0};
        return {v, id};
    };
    std::pair<float, int32_t> top16[kDraftMax][16];
    for (int i = 0; i < kDraftMax; ++i) {
        std::pair<float, int32_t> merged[32];
        if (tp_ == 1) {
            for (int k = 0; k < 16; ++k) merged[k] = sanitize_cand(rk_[0].h_top16_v[i * 16 + k], rk_[0].h_top16_i[i * 16 + k]);
        } else {
            for (int k = 0; k < 16; ++k) {
                merged[k]      = sanitize_cand(rk_[0].h_top16_v[i * 16 + k], rk_[0].h_top16_i[i * 16 + k]);
                merged[16 + k] = sanitize_cand(rk_[1].h_top16_v[i * 16 + k], rk_[1].h_top16_i[i * 16 + k]);
            }
            std::partial_sort(merged, merged + 16, merged + 32,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        for (int k = 0; k < 16; ++k) top16[i][k] = merged[k];
    }

    static const float tree_beta = q4::parse_env_float("SILEX_TREE_BETA", 0.7f, 0.05f, 10.0f);
    auto score_children = [&](int pos_i, int32_t pred_tok, std::pair<float, int32_t> out_ch[4]) {
        const int32_t safe_pred = (pred_tok >= 0 && pred_tok < GlimmerConfig::kVocab) ? pred_tok : 0;
        const float* hp_i = h_hp_ + pos_i * kRank;
        const uint16_t* row_a = h_pred_cb_ + size_t(safe_pred) * kRank;
        alignas(32) float mod[kRank];
        bf16_mul_f32_256(row_a, hp_i, mod);

        float sc[16], mx = -1e30f;
        int32_t cids[16];
        for (int k = 0; k < 16; ++k) {
            const int32_t cid = top16[pos_i][k].second;
            cids[k] = cid;
            const uint16_t* row_b = h_succ_cb_ + size_t(cid) * kRank;
            float s_val = top16[pos_i][k].first + bf16_dot_f32_256(row_b, mod);
            if (!std::isfinite(s_val)) s_val = -1e30f;
            sc[k] = s_val;
            if (sc[k] > mx) mx = sc[k];
        }
        float z = 0.0f;
        std::pair<float, int32_t> all[16];
        for (int k = 0; k < 16; ++k) { sc[k] = std::exp((sc[k] - mx) * tree_beta); z += sc[k]; }
        const float inv_z = 1.0f / std::max(z, 1e-30f);
        for (int k = 0; k < 16; ++k) all[k] = {sc[k] * inv_z, cids[k]};
        std::partial_sort(all, all + 4, all + 16, [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < 4; ++k) out_ch[k] = all[k];
    };

    struct Cand {
        float prob;
        int   parent;
        int   depth;
        int32_t tok;
        bool operator<(const Cand& o) const { return prob < o.prob; }
    };

    out_tree.T           = 1;
    out_tree.tok[0]      = anchor_tok;
    out_tree.parent[0]   = -1;
    out_tree.depth[0]    = 0;
    out_tree.mask[0]     = 1u;
    out_tree.cum_prob[0] = 1.0f;

    static const float branch_min_p = q4::parse_env_float("SILEX_TREE_MIN_P", 0.05f, 0.0f, 1.0f);
    std::priority_queue<Cand> pq;
    auto push_children = [&](int node_idx, float node_prob) {
        const int d = out_tree.depth[node_idx];
        if (d >= kDraftMax) return;
        std::pair<float, int32_t> ch[4];
        score_children(d, out_tree.tok[node_idx], ch);
        for (int k = 0; k < 4; ++k) {
            if (k == 0 || ch[k].first >= branch_min_p) {
                pq.push({node_prob * ch[k].first, node_idx, d + 1, ch[k].second});
            }
        }
    };

    push_children(0, 1.0f);
    while (out_tree.T < max_T && !pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        const int idx = out_tree.T++;
        out_tree.tok[idx]      = c.tok;
        out_tree.parent[idx]   = c.parent;
        out_tree.depth[idx]    = c.depth;
        out_tree.mask[idx]     = out_tree.mask[c.parent] | (1u << idx);
        out_tree.cum_prob[idx] = c.prob;
        if (out_tree.T < max_T) push_children(idx, c.prob);
    }
}

void GlimmerDFlash2::draft_tree_stochastic(
    int s,
    int32_t anchor_tok,
    int max_T,
    const GlimmerModel& target_model,
    cudaStream_t s0,
    cudaStream_t s1,
    float* lm_logits_g0,
    float* lm_logits_g1,
    const q4::SamplingParams& sp,
    q4::FastRng& rng,
    DraftTree& out_tree,
    const q4::SuffixDrafter* suffix
) {
    max_T = std::clamp(max_T, 2, kMaxTreeT);
    run_draft_graph(s, anchor_tok, target_model, s0, s1, lm_logits_g0, lm_logits_g1);

    auto sanitize_cand = [](float v, int32_t id) -> std::pair<float, int32_t> {
        if (!std::isfinite(v) || id < 0 || id >= GlimmerConfig::kVocab) return {-1e30f, 0};
        return {v, id};
    };
    std::pair<float, int32_t> top16[kDraftMax][16];
    for (int i = 0; i < kDraftMax; ++i) {
        std::pair<float, int32_t> merged[32];
        if (tp_ == 1) {
            for (int k = 0; k < 16; ++k) merged[k] = sanitize_cand(rk_[0].h_top16_v[i * 16 + k], rk_[0].h_top16_i[i * 16 + k]);
        } else {
            for (int k = 0; k < 16; ++k) {
                merged[k]      = sanitize_cand(rk_[0].h_top16_v[i * 16 + k], rk_[0].h_top16_i[i * 16 + k]);
                merged[16 + k] = sanitize_cand(rk_[1].h_top16_v[i * 16 + k], rk_[1].h_top16_i[i * 16 + k]);
            }
            std::partial_sort(merged, merged + 16, merged + 32,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        for (int k = 0; k < 16; ++k) top16[i][k] = merged[k];
    }

    static const float stoch_q_scale      = q4::parse_env_float("SILEX_STOCH_Q_SCALE", 0.80f, 0.01f, 5.0f);
    static const float stoch_tree_beta    = q4::parse_env_float("SILEX_STOCH_TREE_BETA", 0.70f, 0.05f, 10.0f);
    static const float stoch_branch_min_p = q4::parse_env_float("SILEX_STOCH_TREE_MIN_P", 0.03f, 0.0f, 1.0f);
    static const float stoch_depth_decay  = q4::parse_env_float("SILEX_STOCH_TREE_DEPTH_DECAY", 0.95f, 0.50f, 1.05f);
    static const int max_branch = []() {
        const char* e = std::getenv("SILEX_STOCH_TREE_BRANCH");
        return (e && *e) ? std::clamp(std::atoi(e), 1, 8) : 4;
    }();
    static const bool use_suffix_ext = []() {
        const char* e = std::getenv("SILEX_STOCH_SUFFIX_EXT");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    static const bool use_suffix_inject = []() {
        const char* e = std::getenv("SILEX_STOCH_SUFFIX_INJECT");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    static const bool use_suffix_fuse = []() {
        const char* e = std::getenv("SILEX_STOCH_SUFFIX_FUSE");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    static const float suf_fuse_boost = q4::parse_env_float("SILEX_STOCH_SUFFIX_BOOST", 1.0f, 0.0f, 5.0f);
    static const float q_minp_frac    = q4::parse_env_float("SILEX_STOCH_Q_MINP", 0.5f, 0.0f, 2.0f);
    static const int suf_inject_min_m = []() {
        const char* e = std::getenv("SILEX_STOCH_SUFFIX_MIN_M");
        return (e && *e) ? std::clamp(std::atoi(e), 3, 12) : 4;
    }();
    static const bool fill_bucket = []() {
        const char* e = std::getenv("SILEX_STOCH_FILL_BUCKET");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    // Backup proposal mode (all 100% exact 0-KL under verify_stochastic_tree!):
    //   0 = calibrated stochastic without-replacement over all remaining top-16
    //   1 = hybrid: calibrated stochastic q^{(1)} for child 0, deterministic delta_{best_rem} for backups j>=1
    //   2 = deterministic top-K delta_{R_k} for all children (exact y ~ p coupling)
    static const int backup_mode = []() {
        const char* e = std::getenv("SILEX_STOCH_BACKUP_MODE");
        return (e && *e) ? std::clamp(std::atoi(e), 0, 2) : 1;
    }();
    static const bool q1_apply_topp = []() {
        const char* e = std::getenv("SILEX_STOCH_Q1_TOPP");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    const double inv_tq = 1.0 / double(std::max(sp.temperature * stoch_q_scale, 1e-5f));

    struct NodeState {
        int      n_cands      = 0;
        uint16_t avail_mask   = 0;
        int      n_children   = 0;
        float    reach_est    = 0.0f;
        float    rem_mass     = 0.0f; // probability mass still uncovered at node u after earlier children reject
        int32_t  ids[16]      = {};
        float    scores[16]   = {};
        float    pi[16]       = {};   // drafter rank weights softmax(score * stoch_tree_beta)
        int32_t  suf_tok      = -1;   // optional O(1) suffix prediction at node u (not yet placed as child!)
        int      suf_mlen     = 0;
        bool     suf_used     = false;
        bool     from_suffix  = false;
    };

    auto build_path_tail = [&](int node_idx, int32_t tail[32]) -> int {
        int32_t path[kMaxTreeT];
        int plen = 0;
        for (int cur = node_idx; cur >= 0 && plen < kMaxTreeT; cur = out_tree.parent[cur]) {
            path[plen++] = out_tree.tok[cur];
        }
        std::reverse(path, path + plen);
        int tlen = 0;
        const auto& hist = suffix->history();
        const int need_h = std::max(0, 16 - plen);
        if (need_h > 0 && hist.size() > 1) {
            const int avail_h = int(hist.size()) - 1; // exclude anchor (already path[0])
            const int take = std::min(need_h, avail_h);
            for (int i = avail_h - take; i < avail_h; ++i) tail[tlen++] = hist[size_t(i)];
        }
        for (int i = 0; i < plen && tlen < 32; ++i) tail[tlen++] = path[i];
        return tlen;
    };

    auto init_node = [&](int node_idx, int pos_i, int32_t pred_tok, NodeState& ns, float reach, bool is_from_suf) {
        ns.n_cands     = 0;
        ns.avail_mask  = 0;
        ns.n_children  = 0;
        ns.reach_est   = reach;
        ns.rem_mass    = reach;
        ns.suf_tok     = -1;
        ns.suf_mlen    = 0;
        ns.suf_used    = false;
        ns.from_suffix = is_from_suf;

        // O(1) root/interior/leaf suffix probe (0-KL exact: depends ONLY on committed history + sampled ancestors!)
        if (suffix && (use_suffix_inject || use_suffix_fuse || (pos_i >= kDraftMax && use_suffix_ext)) &&
            pos_i < kMaxTreeT - 1 && reach >= 0.10f) {
            int32_t tail[32];
            int tlen = build_path_tail(node_idx, tail);
            int mlen = 0;
            const int min_m = (pos_i >= kDraftMax) ? 4 : (use_suffix_fuse ? 3 : suf_inject_min_m);
            auto ext = suffix->probe_tail(tail, tlen, 1, min_m, &mlen);
            if (!ext.empty() && mlen >= min_m) {
                ns.suf_tok  = ext[0];
                ns.suf_mlen = mlen;
            }
        }
        if (pos_i < 0 || pos_i >= kDraftMax) return;
        const int32_t safe_pred = (pred_tok >= 0 && pred_tok < GlimmerConfig::kVocab) ? pred_tok : 0;
        const float* hp_i = h_hp_ + pos_i * kRank;
        const uint16_t* row_a = h_pred_cb_ + size_t(safe_pred) * kRank;
        alignas(32) float mod[kRank];
        bf16_mul_f32_256(row_a, hp_i, mod);

        std::pair<float, int32_t> scored[16];
        for (int k = 0; k < 16; ++k) {
            const int32_t cid = top16[pos_i][k].second;
            const uint16_t* row_b = h_succ_cb_ + size_t(cid) * kRank;
            float sc = top16[pos_i][k].first + bf16_dot_f32_256(row_b, mod);
            if (!std::isfinite(sc)) sc = -1e30f;
            scored[k] = {sc, cid};
        }
        std::sort(scored, scored + 16, [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });

        int nc = 0;
        for (int k = 0; k < 16; ++k) {
            bool dup = false;
            for (int j = 0; j < nc; ++j) {
                if (ns.ids[j] == scored[k].second) { dup = true; break; }
            }
            if (!dup) {
                ns.ids[nc]    = scored[k].second;
                ns.scores[nc] = scored[k].first;
                nc++;
            }
        }

        // Exact 0-KL Suffix-Into-DFlash-2 Logit Fusion: combine verbatim suffix memory directly into
        // candidate scores BEFORE building q^{(1)} so c_0 accepts on the first try!
        if (use_suffix_fuse && ns.suf_tok >= 0 && ns.suf_mlen >= 3 && nc > 0 && suf_fuse_boost > 0.0f) {
            int hit = -1;
            for (int k = 0; k < nc; ++k) {
                if (ns.ids[k] == ns.suf_tok) { hit = k; break; }
            }
            bool fused = false;
            if (hit >= 0) {
                const float bonus = (ns.suf_mlen >= 6) ? 3.5f
                                  : (ns.suf_mlen == 5) ? 2.5f
                                  : (ns.suf_mlen == 4) ? 1.6f : 0.7f;
                ns.scores[hit] += bonus * suf_fuse_boost;
                fused = true;
            } else if (ns.suf_mlen >= suf_inject_min_m) {
                const float rel = (ns.suf_mlen >= 6) ? 1.5f
                                : (ns.suf_mlen == 5) ? 0.2f : -0.6f;
                const float ins_sc = ns.scores[0] + rel * suf_fuse_boost;
                const int slot = (nc < 16) ? (nc++) : (nc - 1);
                ns.ids[slot]    = ns.suf_tok;
                ns.scores[slot] = ins_sc;
                fused = true;
            }
            if (fused) {
                // Re-sort descending by fused score
                for (int i = 1; i < nc; ++i) {
                    float sc = ns.scores[i];
                    int32_t id = ns.ids[i];
                    int j = i - 1;
                    while (j >= 0 && (ns.scores[j] < sc || (ns.scores[j] == sc && ns.ids[j] > id))) {
                        ns.scores[j + 1] = ns.scores[j];
                        ns.ids[j + 1]    = ns.ids[j];
                        --j;
                    }
                    ns.scores[j + 1] = sc;
                    ns.ids[j + 1]    = id;
                }
                ns.suf_used = true; // already integrated into ns.ids / q^{(1)} & backups!
            }
        }
        if (ns.suf_mlen < suf_inject_min_m) {
            ns.suf_tok = -1; // mlen==3 only fuses into top-16, never injects a standalone OOV delta!
        }

        ns.n_cands    = nc;
        ns.avail_mask = uint16_t((1u << nc) - 1u);

        float mx = ns.scores[0];
        double z_pi = 0.0;
        for (int k = 0; k < nc; ++k) {
            double e = std::exp(double(ns.scores[k] - mx) * double(stoch_tree_beta));
            ns.pi[k] = float(e);
            z_pi += e;
        }
        const float inv_z = float(1.0 / std::max(z_pi, 1e-30));
        for (int k = 0; k < nc; ++k) ns.pi[k] *= inv_z;
    };

    auto build_avail_q = [&](const NodeState& ns, bool clip_topp, q4::DraftDist& q_out, int idx_map[16]) {
        q_out.n = 0;
        float mx = -1e30f;
        int m = 0;
        for (int k = 0; k < ns.n_cands; ++k) {
            if (((ns.avail_mask >> k) & 1u) == 0u) continue;
            if (ns.scores[k] > mx) mx = ns.scores[k];
            idx_map[m++] = k;
        }
        if (m == 0) return;
        double z = 0.0, raw_p[16];
        for (int i = 0; i < m; ++i) {
            raw_p[i] = std::exp(double(ns.scores[idx_map[i]] - mx) * inv_tq);
            z += raw_p[i];
        }
        const double inv_z = 1.0 / std::max(z, 1e-30);
        const double minp_thr = (sp.min_p > 0.0f && q_minp_frac > 0.0f)
            ? (raw_p[0] * double(sp.min_p) * double(q_minp_frac))
            : 0.0;
        int n = 0;
        double cum = 0.0;
        for (int i = 0; i < m; ++i) {
            if (i > 0 && raw_p[i] < minp_thr) break;
            double p = raw_p[i] * inv_z;
            q_out.ids[n]   = ns.ids[idx_map[i]];
            q_out.probs[n] = float(p);
            n++;
            cum += p;
            if (clip_topp && sp.top_p < 1.0f && cum >= double(sp.top_p)) break;
        }
        q_out.n = n;
        const double inv_c = 1.0 / std::max(cum, 1e-30);
        for (int i = 0; i < n; ++i) q_out.probs[i] = float(double(q_out.probs[i]) * inv_c);
    };

    out_tree.T           = 1;
    out_tree.tok[0]      = anchor_tok;
    out_tree.parent[0]   = -1;
    out_tree.depth[0]    = 0;
    out_tree.mask[0]     = 1u;
    out_tree.cum_prob[0] = 1.0f;
    out_tree.node_q[0].n = 0;

    NodeState ns[kMaxTreeT];
    init_node(0, 0, anchor_tok, ns[0], 1.0f, false);

    // Best-first expansion using TRUE stochastic marginal expected token gain!
    // Every choice depends ONLY on drafter scores, suffix history & already-sampled state
    // BEFORE committing slot idx -> 100.000% 0-KL exact!
    auto expand_loop = [&](int limit_T, float min_branch_p) {
        while (out_tree.T < limit_T) {
            int   best_u    = -1;
            int   best_k    = -1;
            bool  best_suf  = false;
            float best_prio = -1.0f;
            for (int u = 0; u < out_tree.T; ++u) {
                if (out_tree.depth[u] >= kMaxTreeT - 1) continue;
                if (ns[u].n_children >= max_branch) continue;
                if (out_tree.depth[u] < kDraftMax) {
                    int k_top = -1;
                    for (int k = 0; k < ns[u].n_cands; ++k) {
                        if ((ns[u].avail_mask >> k) & 1u) { k_top = k; break; }
                    }
                    if (k_top >= 0 && (ns[u].n_children == 0 || ns[u].pi[k_top] >= min_branch_p)) {
                        const float prio = ns[u].reach_est * ns[u].pi[k_top];
                        if (prio > best_prio) {
                            best_prio = prio;
                            best_u    = u;
                            best_k    = k_top;
                            best_suf  = false;
                        }
                    }
                }

                // Consider injecting O(1) suffix token:
                // - at depth >= 15 (leaf extension beyond DFlash-2 window, primary child),
                // - along an active suffix branch (multi-token suffix continuation), or
                // - as an interior backup child (n_children >= 1) when distinct from existing children!
                const bool suf_allowed = (out_tree.depth[u] >= kDraftMax && use_suffix_ext && ns[u].n_children == 0) ||
                                         (use_suffix_inject && (ns[u].n_children >= 1 || ns[u].from_suffix));
                if (ns[u].suf_tok >= 0 && !ns[u].suf_used && suf_allowed) {
                    bool already_child = false;
                    for (int ci = u + 1; ci < out_tree.T; ++ci) {
                        if (out_tree.parent[ci] == u && out_tree.tok[ci] == ns[u].suf_tok) {
                            already_child = true;
                            break;
                        }
                    }
                    if (!already_child) {
                        const float suf_p = (out_tree.depth[u] >= kDraftMax || ns[u].from_suffix)
                            ? ((ns[u].suf_mlen >= 6) ? 0.74f : 0.58f)
                            : ((ns[u].suf_mlen >= 6) ? 0.58f : 0.42f);
                        const float prio  = ns[u].rem_mass * suf_p;
                        if (prio > best_prio) {
                            best_prio = prio;
                            best_u    = u;
                            best_k    = -1;
                            best_suf  = true;
                        }
                    } else {
                        ns[u].suf_used = true;
                    }
                }
            }
            if (best_u < 0 || best_prio <= 0.0f) break;

            // 1. Commit new child slot BEFORE sampling from node_q[idx] (guarantees exact 0-KL!)
            const int idx = out_tree.T++;
            auto& pu = ns[best_u];
            int32_t chosen_tok = 0;
            float child_reach = 0.0f;

            if (best_suf) {
                chosen_tok = pu.suf_tok;
                pu.suf_used = true;
                // Also clear from avail_mask if it happened to be in top-16 so no duplicate child can ever be added!
                for (int k = 0; k < pu.n_cands; ++k) {
                    if (pu.ids[k] == chosen_tok) { pu.avail_mask &= uint16_t(~(1u << k)); break; }
                }
                out_tree.node_q[idx].n        = 1;
                out_tree.node_q[idx].ids[0]   = chosen_tok;
                out_tree.node_q[idx].probs[0] = 1.0f;
                child_reach = best_prio * stoch_depth_decay;
                pu.rem_mass = std::max(0.0f, pu.rem_mass - best_prio);
            } else {
                int chosen_k = best_k;
                const bool use_delta = (backup_mode == 2) || (backup_mode == 1 && pu.n_children >= 1);

                if (use_delta) {
                    out_tree.node_q[idx].n        = 1;
                    out_tree.node_q[idx].ids[0]   = pu.ids[chosen_k];
                    out_tree.node_q[idx].probs[0] = 1.0f;
                } else {
                    int idx_map[16];
                    build_avail_q(pu, (pu.n_children == 0) && q1_apply_topp, out_tree.node_q[idx], idx_map);
                    const auto& qd = out_tree.node_q[idx];
                    const float u_rng = rng.uniform();
                    float acc = 0.0f;
                    int q_pick = qd.n - 1;
                    for (int i = 0; i < qd.n; ++i) {
                        acc += qd.probs[i];
                        if (u_rng <= acc) { q_pick = i; break; }
                    }
                    chosen_k = idx_map[q_pick];
                }

                chosen_tok = pu.ids[chosen_k];
                pu.avail_mask &= uint16_t(~(1u << chosen_k));
                if (pu.suf_tok == chosen_tok) pu.suf_used = true;

                const float child_pi = (!use_delta && pu.n_children == 0)
                    ? std::max(pu.pi[chosen_k], 0.5f * pu.pi[0])
                    : pu.pi[chosen_k];
                child_reach = pu.reach_est * child_pi * stoch_depth_decay;
            }

            out_tree.tok[idx]      = chosen_tok;
            out_tree.parent[idx]   = best_u;
            out_tree.depth[idx]    = out_tree.depth[best_u] + 1;
            out_tree.mask[idx]     = out_tree.mask[best_u] | (1u << idx);
            out_tree.cum_prob[idx] = child_reach;
            pu.n_children++;

            // 2. Initialize new node's own candidate state (including depth >= 15 suffix extension!)
            init_node(idx, out_tree.depth[idx], chosen_tok, ns[idx], child_reach, best_suf);
        }
    };

    expand_loop(max_T, stoch_branch_min_p);

    // 3. Exact 0-KL Suffix-Assisted Leaf Extension beyond depth 15 (deterministic delta chain!)
    if (suffix && use_suffix_ext && out_tree.T < max_T) {
        int best_leaf = -1;
        float best_r = -1.0f;
        for (int u = 1; u < out_tree.T; ++u) {
            if (out_tree.depth[u] == kDraftMax && ns[u].n_children == 0 && out_tree.cum_prob[u] > best_r) {
                best_r = out_tree.cum_prob[u];
                best_leaf = u;
            }
        }
        if (best_leaf >= 0) {
            int32_t tail[32];
            int tlen = build_path_tail(best_leaf, tail);
            int mlen = 0;
            auto ext = suffix->probe_tail(tail, tlen, max_T - out_tree.T, 4, &mlen);
            int cur_u = best_leaf;
            for (int32_t tok : ext) {
                if (out_tree.T >= max_T) break;
                const int idx = out_tree.T++;
                out_tree.tok[idx]             = tok;
                out_tree.parent[idx]          = cur_u;
                out_tree.depth[idx]           = out_tree.depth[cur_u] + 1;
                out_tree.mask[idx]            = out_tree.mask[cur_u] | (1u << idx);
                out_tree.cum_prob[idx]        = out_tree.cum_prob[cur_u] * 0.90f;
                out_tree.node_q[idx].n        = 1;
                out_tree.node_q[idx].ids[0]   = tok;
                out_tree.node_q[idx].probs[0] = 1.0f;
                cur_u = idx;
            }
        }
    }

    // 4. Fill any remaining free slots in the current NT*8 verify bucket (zero extra GEMM cost!)
    if (fill_bucket && out_tree.T < max_T && stoch_branch_min_p > 0.0f) {
        expand_loop(max_T, 0.0f);
    }
}

} // namespace glimmer
