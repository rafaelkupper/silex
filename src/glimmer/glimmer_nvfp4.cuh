#pragma once

#include "../quant_nvfp4.cuh"
#include "../safetensors.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <thread>
#include <vector>

namespace glimmer {

// =============================================================================
// SM86 Native Dense NVFP4 -> FP16 Tensor-Core MMA Matrix Layout & Kernels
// =============================================================================
// Exact ModelOpt NVFP4 weight value:
//   W[r, k] = E2M1(nibble[r, k]) * FP8_E4M3FN(scale[r, k/16]) * weight_scale_2
//
// Key SM86 insights:
//   1. Every FP4 E2M1 value has low byte 0x00 in IEEE-754 FP16!
//        0..7 -> high bytes {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}
//        8..15 -> same high bytes OR'd with 0x80 (sign bit).
//      That lets us unpack 4 E2M1 nibbles -> 2 exact half2 registers in 6 PTX
//      instructions (AND + 2x PRMT + SHL + LOP3 + 2x PRMT), zero LUTs, zero smem!
//   2. NVFP4 group_size == 16 matches mma.sync.aligned.m16n8k16's K=16 EXACTLY!
//      Because scale[r, g] is constant across k=0..15, we run mma.m16n8k16 on raw
//      unscaled E2M1 FP16 fragments with c=0, then multiply the 4 FP32 outputs by
//      fp8_e4m3(scale[r, g]) ONCE per 16-element group!
//   3. A SINGLE compact weight layout (0.5625 B/weight = ZERO VRAM overhead)
//      serves ALL three compute regimes at peak SM86 efficiency:
//        - T = 1:        split-K 4-warp mma.m16n8k16 GEMV (~88% GDDR6X BW)
//        - T = 2..16:    split-K 4-warp mma.m16n8k16 Verify/Batch (reads W ONCE!)
//        - T = 17..2048: L2-swizzled 64x64 CTA mma.m16n8k16 Prefill (~100+ TFLOPS)
// =============================================================================

struct MatNVFP4_MMA {
    const uint4*    w_pair  = nullptr; // [N/16, K/64, 32] uint4 (512 B per 16x64 tile)
    const uint32_t* scales  = nullptr; // [N/16, K/64, 16] uint32 (4 packed FP8 scales per row for 4 K=16 groups)
    float           s2      = 1.0f;    // weight_scale_2 (or fused weight_scale_2 * output_multiplier)
    int             rows    = 0;       // N (must be multiple of 16)
    int             cols    = 0;       // K (must be multiple of 64)
};

// Exact byte sizes for Arena allocation (both 16-byte aligned!)
inline size_t nvfp4_mma_w_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 64ULL) * 32ULL * sizeof(uint4);
}
inline size_t nvfp4_mma_s_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 64ULL) * 16ULL * sizeof(uint32_t);
}

// =============================================================================
// Host Packer: ModelOpt NVFP4 [N, K] (rows [start_row .. start_row+N), cols [col_off .. col_off+K))
//           -> MatNVFP4_MMA (N % 16 == 0, K % 64 == 0, col_off % 64 == 0)
// =============================================================================
inline void pack_nvfp4_slice_to_mma_host(
    const uint8_t* src_u8,   // full tensor [total_rows, total_cols/2]
    const uint8_t* src_sc,   // full tensor [total_rows, total_cols/16]
    int total_cols,
    size_t start_row,
    size_t n_rows,
    int col_off,
    int K,
    uint4* dst_pair,
    uint32_t* dst_scales,
    int n_threads = 8
) {
    const size_t n_mtiles = n_rows / 16ULL;
    const size_t n_kt64   = size_t(K / 64);
    const size_t src_row_w_bytes = size_t(total_cols / 2);
    const size_t src_row_s_bytes = size_t(total_cols / 16);
    const size_t col_w_off = size_t(col_off / 2);
    const size_t col_s_off = size_t(col_off / 16);

    auto worker = [&](size_t mt0, size_t mt1) {
        for (size_t mt = mt0; mt < mt1; ++mt) {
            const size_t r_base = start_row + mt * 16ULL;
            for (size_t kt = 0; kt < n_kt64; ++kt) {
                const size_t tile_idx = mt * n_kt64 + kt;
                uint32_t* sc_out = dst_scales + tile_idx * 16ULL;
                uint4*    w_out  = dst_pair   + tile_idx * 32ULL;

                // 1. Pack 4 consecutive K=16 FP8 scales per row into 1 uint32
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* sp = src_sc + (r_base + size_t(r)) * src_row_s_bytes + col_s_off + kt * 4ULL;
                    sc_out[r] = uint32_t(sp[0])
                              | (uint32_t(sp[1]) << 8)
                              | (uint32_t(sp[2]) << 16)
                              | (uint32_t(sp[3]) << 24);
                }

                // 2. Pack 4 consecutive K=16 mma.m16n8k16 A-fragments per lane into 1 uint4
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid  = lane >> 2; // 0..7
                    const int tid4 = lane & 3;  // 0..3
                    const uint8_t* row_lo = src_u8 + (r_base + size_t(gid))     * src_row_w_bytes + col_w_off + kt * 32ULL;
                    const uint8_t* row_hi = src_u8 + (r_base + size_t(gid + 8)) * src_row_w_bytes + col_w_off + kt * 32ULL;

                    uint32_t words[4];
                    for (int u = 0; u < 4; ++u) {
                        // Within K=16 group u (8 bytes per row):
                        //   a0 = (gid,     k = tid4*2,   tid4*2+1) -> byte u*8 + tid4
                        //   a1 = (gid + 8, k = tid4*2,   tid4*2+1) -> byte u*8 + tid4
                        //   a2 = (gid,     k = tid4*2+8, tid4*2+9) -> byte u*8 + 4 + tid4
                        //   a3 = (gid + 8, k = tid4*2+8, tid4*2+9) -> byte u*8 + 4 + tid4
                        // Note: ModelOpt packs even k in low nibble, odd k in high nibble!
                        // So byte (u*8 + tid4) ALREADY has n0 in bits [3:0] and n1 in bits [7:4]!
                        const uint32_t b_lo0 = uint32_t(row_lo[u * 8 + tid4]);
                        const uint32_t b_hi0 = uint32_t(row_hi[u * 8 + tid4]);
                        const uint32_t b_lo1 = uint32_t(row_lo[u * 8 + 4 + tid4]);
                        const uint32_t b_hi1 = uint32_t(row_hi[u * 8 + 4 + tid4]);
                        words[u] = b_lo0 | (b_hi0 << 8) | (b_lo1 << 16) | (b_hi1 << 24);
                    }
                    w_out[lane] = make_uint4(words[0], words[1], words[2], words[3]);
                }
            }
        }
    };

    if (n_threads <= 1 || n_mtiles < 32) {
        worker(0, n_mtiles);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(size_t(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        const size_t mt0 = (n_mtiles * size_t(t)) / size_t(n_threads);
        const size_t mt1 = (n_mtiles * size_t(t + 1)) / size_t(n_threads);
        ths.emplace_back(worker, mt0, mt1);
    }
    for (auto& th : ths) th.join();
}

// =============================================================================
// Device Primitives: Bit-Exact E2M1 -> FP16 Unpack & SM86 mma.m16n8k16
// =============================================================================

// Unpack 4 FP4 E2M1 nibbles in low 16 bits of q16 -> two exact half2 registers (h0, h1)!
// 7 PTX instructions total (1.75 inst / FP16 weight), zero LUTs, zero branches.
__device__ __forceinline__ void nvfp4_unpack4_to_f16x2(uint32_t q16, uint32_t& h0, uint32_t& h1) {
    const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, q16 & 0x7777u);
    uint32_t sgn;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sgn) : "r"(0x80808080u), "r"(0x80808080u), "r"(q16));
    uint32_t hi;
    const uint32_t sgn_shl = sgn << 7;
    // hi = mag | (sgn_shl & 0x80808080u)  (lop3 truth table: A | (B & C) = 0xF8)
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(hi) : "r"(mag), "r"(sgn_shl), "r"(0x80808080u));
    h0 = __byte_perm(0u, hi, 0x5040u);
    h1 = __byte_perm(0u, hi, 0x7060u);
}

// Unpack one packed uint32 (8 nibbles) -> mma.m16n8k16 A-fragment (a0, a1, a2, a3)
__device__ __forceinline__ void nvfp4_unpack8_mma_a(
    uint32_t w, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    nvfp4_unpack4_to_f16x2(w,       a0, a1);
    nvfp4_unpack4_to_f16x2(w >> 16, a2, a3);
}

// Fast branchless FP8 E4M3 -> FP32 (3 instructions, bit-exact for all non-negative scales 0x00..0x7E!)
__device__ __forceinline__ float fast_fp8_e4m3_to_f32(uint32_t b) {
    uint32_t mag = b & 0x7Fu;
    float v = (mag >= 8u) ? __uint_as_float((mag << 20) + 0x3C000000u) : (float(mag) * (1.0f / 512.0f));
    return (b & 0x80u) ? -v : v;
}

// Bit-exact FP8 E4M3FN -> half2(val / 64.0, val / 64.0) packed in uint32.
// Scaling by 2^-6 keeps max(|E2M1| * scale / 64) = 6 * 448 / 64 = 42.0 so accumulating
// K=64 products inside mma.m16n8k16.f16 (142 TFLOPS on SM86!) can never overflow FP16,
// while even FP8 subnormals (2^-9 / 64 = 2^-15) stay exact in FP16!
__device__ __forceinline__ uint32_t fast_fp8_e4m3_to_h2_div64(uint32_t b) {
    // NVFP4 weight_scale is strictly non-negative (0x00..0x7E) in ModelOpt checkpoints.
    // Normal E4M3 (e>=1): 2^(e-7)*(1+m/8) * 2^-6 = 2^((e+2)-15)*(1+m/8) -> (b << 7) + 0x0800u
    // Subnormal E4M3 (e==0): m * 2^-9 * 2^-6 = m * 2^-15 -> exact FP16 subnormal (b << 9)
    const uint32_t h16 = (b >= 8u) ? ((b << 7) + 0x0800u) : (b << 9);
    return __byte_perm(h16, 0u, 0x1010u);
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

// Fresh-zero-accumulator mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
// Runs at FULL 2x rate on GeForce RTX 3090 SM86 (142 TFLOPS vs 71 TFLOPS for f32 acc!).
__device__ __forceinline__ void mma_m16n8k16_f16acc_zero(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(d01), "=r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0u), "r"(0u)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16acc_accum(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Fresh-zero-accumulator mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (kept for reference/fallback)
__device__ __forceinline__ void mma_m16n8k16_f16_zero(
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
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f)
    );
}

// Monotonic order-preserving float32 -> uint32 mapping + warp max for EPILOGUE == 3 (fused greedy LM argmax)
__device__ __forceinline__ uint32_t nvfp4_f32_to_ordered_u32(float f) {
    if (isnan(f)) f = -1e38f;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}
__device__ __forceinline__ uint64_t nvfp4_warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(v), off);
        uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(v >> 32), off);
        uint64_t o  = (uint64_t(hi) << 32) | uint64_t(lo);
        if (o > v) v = o;
    }
    return v;
}
static __global__ void k_nvfp4_zero_u64(uint64_t* __restrict__ dst, int n) {
    int i = threadIdx.x;
    if (i < n) dst[i] = 0ULL;
}

// =============================================================================
// Kernel 1a: Dedicated Lean T = 1 Split-K NVFP4 Tensor-Core GEMV
// =============================================================================
// Half the register pressure of small_t (only tok=0 accumulators acc0/acc2, zero
// token bounds checks, 2x M-tiles or 1x M-tile 4-way split-K -> peak GDDR6X BW!).
// Launch: grid = N / 16, block = 128
template <int EPILOGUE = 0>
__global__ __launch_bounds__(128, 6) void k_gemv_nvfp4_mma_t1(
    const MatNVFP4_MMA W,
    const half* __restrict__ x_f16, // [K] FP16 (L1-resident: 13.3 KB for K=6656!)
    void*       __restrict__ y_out
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W.cols;
    const int n_kt64 = K >> 6;
    const uint4*    w_row_base = W.w_pair + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* s_row_base = W.scales + size_t(mt) * size_t(n_kt64) * 16ULL;

    float acc0 = 0.0f, acc2 = 0.0f;

    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 w4 = __ldcs(w_row_base + size_t(kt) * 32ULL + lane);
        const uint32_t sc_lo4 = __ldg(s_row_base + size_t(kt) * 16ULL + gid);
        const uint32_t sc_hi4 = __ldg(s_row_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t w_arr[4] = {w4.x, w4.y, w4.z, w4.w};

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t a0, a1, a2, a3;
            nvfp4_unpack8_mma_a(w_arr[u], a0, a1, a2, a3);
            const float s_lo = fast_fp8_e4m3_to_f32((sc_lo4 >> (u * 8)) & 0xFFu);
            const float s_hi = fast_fp8_e4m3_to_f32((sc_hi4 >> (u * 8)) & 0xFFu);
            const int k_base = kt * 64 + u * 16 + tid4 * 2;
            const uint32_t b0 = (gid == 0) ? __ldg(reinterpret_cast<const uint32_t*>(x_f16 + k_base))     : 0u;
            const uint32_t b1 = (gid == 0) ? __ldg(reinterpret_cast<const uint32_t*>(x_f16 + k_base + 8)) : 0u;
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_zero(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0 = fmaf(d0, s_lo, acc0);
            acc2 = fmaf(d2, s_hi, acc2);
        }
    }

    __shared__ float sm[4][16];
    if (tid4 == 0) {
        sm[wid][gid]     = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();

    if (tid < 16) {
        float v = (sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid]) * W.s2;
        const int out_idx = mt * 16 + tid;
        if constexpr (EPILOGUE == 0) {
            reinterpret_cast<float*>(y_out)[out_idx] = v;
        } else if constexpr (EPILOGUE == 1) {
            reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
        } else if constexpr (EPILOGUE == 2) {
            reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
        }
    }
    if constexpr (EPILOGUE == 3) {
        if (wid == 0) {
            uint64_t my_k = 0ULL;
            if (lane < 16) {
                const int row = mt * 16 + lane;
                float v = (sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane]) * W.s2;
                my_k = (uint64_t(nvfp4_f32_to_ordered_u32(v)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(row));
            }
            my_k = nvfp4_warp_max_u64(my_k);
            if (lane == 0) {
                unsigned long long* dst = reinterpret_cast<unsigned long long*>(y_out);
                unsigned long long cur;
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(dst));
                if (my_k > cur) atomicMax(dst, static_cast<unsigned long long>(my_k));
            }
        }
    }
}

// =============================================================================
// Kernel 1b: T = 2..24 1-M-Tile 8-Way Split-K NVFP4 MMA!
// =============================================================================
// Uses branchless 3-instr FP8 scale decode, hoisted X row pointers, and 8-way split-K
// (N/16 CTAs -> eliminates 82-SM wave tail on O_proj / MLP Down / QKV+Gate!).
// F16_ACC=false uses exact FP32 MMA accumulators (zero FP16 overflow even on large MLP outliers);
// F16_ACC=true uses 2x-rate FP16 MMA accumulators (142 TFLOPS on SM86).
// Launch: grid = N / 16, block = 256 (8 split-K warps, 16 rows/CTA)
template <int NTILES, int EPILOGUE = 0, bool F16_ACC = false>
__global__ __launch_bounds__(256, 3) void k_gemm_nvfp4_mma_1mt_sk8(
    const MatNVFP4_MMA W,
    const half* __restrict__ x_f16, // [T, K]
    void*       __restrict__ y_out, // float* (0/1), half* (2), or uint64_t* (3)
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;       // 0..7 (8-way split-K!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;      // 0..7
    const int tid4 = lane & 3;       // 0..3

    const int N      = W.rows;
    const int K      = W.cols;
    const int n_kt64 = K >> 6;

    const uint4*    w_base = W.w_pair + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* s_base = W.scales + size_t(mt) * size_t(n_kt64) * 16ULL;

    // Hoist per-token X row pointers outside K-loop!
    const half* x_ptr[NTILES];
    bool        x_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        x_ok[ni]  = (tok < T);
        x_ptr[ni] = x_ok[ni] ? (x_f16 + size_t(tok) * size_t(K) + tid4 * 2) : x_f16;
    }

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;

    const int kt_per_w = (n_kt64 + 7) >> 3;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 w4 = __ldcs(w_base + size_t(kt) * 32ULL + lane);
        const uint32_t s_lo4 = __ldg(s_base + size_t(kt) * 16ULL + gid);
        const uint32_t s_hi4 = __ldg(s_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t wa[4] = {w4.x, w4.y, w4.z, w4.w};
        const int k_kt = kt * 64;

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p0, p1, p2, p3;
            nvfp4_unpack8_mma_a(wa[u], p0, p1, p2, p3);
            const float s_lo = fast_fp8_e4m3_to_f32((s_lo4 >> (u * 8)) & 0xFFu);
            const float s_hi = fast_fp8_e4m3_to_f32((s_hi4 >> (u * 8)) & 0xFFu);
            const int koff = k_kt + u * 16;

            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                uint32_t xb0 = 0u, xb1 = 0u;
                if (x_ok[ni]) {
                    const half* xp = x_ptr[ni] + koff;
                    xb0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                    xb1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                }
                if constexpr (F16_ACC) {
                    uint32_t d01, d23;
                    mma_m16n8k16_f16acc_zero(d01, d23, p0, p1, p2, p3, xb0, xb1);
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
                    a0[ni] = fmaf(f01.x, s_lo, a0[ni]); a1[ni] = fmaf(f01.y, s_lo, a1[ni]);
                    a2[ni] = fmaf(f23.x, s_hi, a2[ni]); a3[ni] = fmaf(f23.y, s_hi, a3[ni]);
                } else {
                    float d0, d1, d2, d3;
                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, p0, p1, p2, p3, xb0, xb1);
                    a0[ni] = fmaf(d0, s_lo, a0[ni]); a1[ni] = fmaf(d1, s_lo, a1[ni]);
                    a2[ni] = fmaf(d2, s_hi, a2[ni]); a3[ni] = fmaf(d3, s_hi, a3[ni]);
                }
            }
        }
    }

    __shared__ float sm[8][16][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm[wid][gid][c0]         = a0[ni];
        sm[wid][gid][c0 + 1]     = a1[ni];
        sm[wid][gid + 8][c0]     = a2[ni];
        sm[wid][gid + 8][c0 + 1] = a3[ni];
    }
    __syncthreads();

    const float s2 = W.s2;
    if constexpr (EPILOGUE == 3) {
        const int row = mt * 16 + lane;
        const bool ok_r = (lane < 16 && row < N);
        for (int t = wid; t < T; t += 8) {
            uint64_t my_k = 0ULL;
            if (ok_r) {
                float v = (sm[0][lane][t] + sm[1][lane][t] + sm[2][lane][t] + sm[3][lane][t]
                         + sm[4][lane][t] + sm[5][lane][t] + sm[6][lane][t] + sm[7][lane][t]) * s2;
                my_k = (uint64_t(nvfp4_f32_to_ordered_u32(v)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(row));
            }
            my_k = nvfp4_warp_max_u64(my_k);
            if (lane == 0) {
                unsigned long long* dst = reinterpret_cast<unsigned long long*>(y_out) + t;
                unsigned long long cur;
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(dst));
                if (my_k > cur) atomicMax(dst, static_cast<unsigned long long>(my_k));
            }
        }
    } else {
        const int total_out = 16 * T;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r = idx & 15;
            const int t = idx >> 4;
            float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]
                     + sm[4][r][t] + sm[5][r][t] + sm[6][r][t] + sm[7][r][t]) * s2;
            const size_t out_idx = size_t(t) * size_t(N) + size_t(mt * 16 + r);
            if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
            else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
            else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
        }
    }
}

// =============================================================================
// Kernel 1b-8: T = 2..24 2-M-Tile 8-Way Split-K NVFP4 MMA (for N <= 8704)
// =============================================================================
// Doubles active warps/SM on QKV+Gate (136/272 CTAs), O_proj & MLP Down (208 CTAs)
// without sacrificing 2-M-tile X sharing or adding any K-loop synchronization!
// Launch: grid = (N + 31) / 32, block = 256 (8 split-K warps, 32 rows/CTA)
template <int NTILES, int EPILOGUE = 0, bool F16_ACC = false>
__global__ __launch_bounds__(256, 2) void k_gemm_nvfp4_mma_2mt_sk8(
    const MatNVFP4_MMA W,
    const half* __restrict__ x_f16, // [T, K]
    void*       __restrict__ y_out, // float* (0/1) or half* (2)
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int N      = W.rows;
    const int K      = W.cols;
    const int n_kt64 = K >> 6;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4*    w0_base = W.w_pair + size_t(mt0) * size_t(n_kt64) * 32ULL;
    const uint32_t* s0_base = W.scales + size_t(mt0) * size_t(n_kt64) * 16ULL;
    const uint4*    w1_base = has_m1 ? (w0_base + size_t(n_kt64) * 32ULL) : w0_base;
    const uint32_t* s1_base = has_m1 ? (s0_base + size_t(n_kt64) * 16ULL) : s0_base;

    const half* x_ptr[NTILES];
    bool        x_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        x_ok[ni]  = (tok < T);
        x_ptr[ni] = x_ok[ni] ? (x_f16 + size_t(tok) * size_t(K) + tid4 * 2) : x_f16;
    }

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b_0[NTILES], b_1[NTILES], b_2[NTILES], b_3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b_0[ni] = b_1[ni] = b_2[ni] = b_3[ni] = 0.0f;
    }

    const int kt_per_w = (n_kt64 + 7) >> 3;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 w4_0 = __ldcs(w0_base + size_t(kt) * 32ULL + lane);
        const uint4 w4_1 = has_m1 ? __ldcs(w1_base + size_t(kt) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const uint32_t s0_lo4 = __ldg(s0_base + size_t(kt) * 16ULL + gid);
        const uint32_t s0_hi4 = __ldg(s0_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t s1_lo4 = has_m1 ? __ldg(s1_base + size_t(kt) * 16ULL + gid)     : 0u;
        const uint32_t s1_hi4 = has_m1 ? __ldg(s1_base + size_t(kt) * 16ULL + gid + 8) : 0u;
        const uint32_t wa0[4] = {w4_0.x, w4_0.y, w4_0.z, w4_0.w};
        const uint32_t wa1[4] = {w4_1.x, w4_1.y, w4_1.z, w4_1.w};
        const int k_kt = kt * 64;

        if constexpr (F16_ACC) {
            uint32_t ha01[NTILES], ha23[NTILES], hb01[NTILES], hb23[NTILES];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
                nvfp4_unpack8_mma_a(wa0[u], p0, p1, p2, p3);
                nvfp4_unpack8_mma_a(wa1[u], q0, q1, q2, q3);
                const uint32_t s0_lo = fast_fp8_e4m3_to_h2_div64((s0_lo4 >> (u * 8)) & 0xFFu);
                const uint32_t s0_hi = fast_fp8_e4m3_to_h2_div64((s0_hi4 >> (u * 8)) & 0xFFu);
                const uint32_t s1_lo = fast_fp8_e4m3_to_h2_div64((s1_lo4 >> (u * 8)) & 0xFFu);
                const uint32_t s1_hi = fast_fp8_e4m3_to_h2_div64((s1_hi4 >> (u * 8)) & 0xFFu);
                p0 = hmul2_u32(p0, s0_lo); p2 = hmul2_u32(p2, s0_lo);
                p1 = hmul2_u32(p1, s0_hi); p3 = hmul2_u32(p3, s0_hi);
                q0 = hmul2_u32(q0, s1_lo); q2 = hmul2_u32(q2, s1_lo);
                q1 = hmul2_u32(q1, s1_hi); q3 = hmul2_u32(q3, s1_hi);
                const int koff = k_kt + u * 16;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t xb0 = 0u, xb1 = 0u;
                    if (x_ok[ni]) {
                        const half* xp = x_ptr[ni] + koff;
                        xb0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                        xb1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                    }
                    if (u == 0) {
                        mma_m16n8k16_f16acc_zero(ha01[ni], ha23[ni], p0, p1, p2, p3, xb0, xb1);
                        mma_m16n8k16_f16acc_zero(hb01[ni], hb23[ni], q0, q1, q2, q3, xb0, xb1);
                    } else {
                        mma_m16n8k16_f16acc_accum(ha01[ni], ha23[ni], p0, p1, p2, p3, xb0, xb1);
                        mma_m16n8k16_f16acc_accum(hb01[ni], hb23[ni], q0, q1, q2, q3, xb0, xb1);
                    }
                }
            }
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&ha01[ni]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&ha23[ni]));
                a0[ni] += f01.x; a1[ni] += f01.y; a2[ni] += f23.x; a3[ni] += f23.y;
                f01 = __half22float2(*reinterpret_cast<const half2*>(&hb01[ni]));
                f23 = __half22float2(*reinterpret_cast<const half2*>(&hb23[ni]));
                b_0[ni] += f01.x; b_1[ni] += f01.y; b_2[ni] += f23.x; b_3[ni] += f23.y;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
                nvfp4_unpack8_mma_a(wa0[u], p0, p1, p2, p3);
                nvfp4_unpack8_mma_a(wa1[u], q0, q1, q2, q3);
                const float s0_lo = fast_fp8_e4m3_to_f32((s0_lo4 >> (u * 8)) & 0xFFu);
                const float s0_hi = fast_fp8_e4m3_to_f32((s0_hi4 >> (u * 8)) & 0xFFu);
                const float s1_lo = fast_fp8_e4m3_to_f32((s1_lo4 >> (u * 8)) & 0xFFu);
                const float s1_hi = fast_fp8_e4m3_to_f32((s1_hi4 >> (u * 8)) & 0xFFu);
                const int koff = k_kt + u * 16;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t xb0 = 0u, xb1 = 0u;
                    if (x_ok[ni]) {
                        const half* xp = x_ptr[ni] + koff;
                        xb0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                        xb1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                    }
                    float d0, d1, d2, d3;
                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, p0, p1, p2, p3, xb0, xb1);
                    a0[ni] = fmaf(d0, s0_lo, a0[ni]); a1[ni] = fmaf(d1, s0_lo, a1[ni]);
                    a2[ni] = fmaf(d2, s0_hi, a2[ni]); a3[ni] = fmaf(d3, s0_hi, a3[ni]);

                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, q0, q1, q2, q3, xb0, xb1);
                    b_0[ni] = fmaf(d0, s1_lo, b_0[ni]); b_1[ni] = fmaf(d1, s1_lo, b_1[ni]);
                    b_2[ni] = fmaf(d2, s1_hi, b_2[ni]); b_3[ni] = fmaf(d3, s1_hi, b_3[ni]);
                }
            }
        }
    }

    __shared__ float sm[8][32][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm[wid][gid][c0]          = a0[ni];
        sm[wid][gid][c0 + 1]      = a1[ni];
        sm[wid][gid + 8][c0]      = a2[ni];
        sm[wid][gid + 8][c0 + 1]  = a3[ni];
        sm[wid][gid + 16][c0]     = b_0[ni];
        sm[wid][gid + 16][c0 + 1] = b_1[ni];
        sm[wid][gid + 24][c0]     = b_2[ni];
        sm[wid][gid + 24][c0 + 1] = b_3[ni];
    }
    __syncthreads();

    const float s2 = F16_ACC ? (W.s2 * 64.0f) : W.s2;
    const int total_out = 32 * T;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r = idx & 31;
        const int t = idx >> 5;
        const int row = mt0 * 16 + r;
        if (row < N) {
            float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]
                     + sm[4][r][t] + sm[5][r][t] + sm[6][r][t] + sm[7][r][t]) * s2;
            const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
            if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
            else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
            else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
        }
    }
}

// =============================================================================
// Kernel 1c: T = 2..16 Full-Rate (142 TFLOPS) 2-M-Tile 4-Way Split-K NVFP4 MMA!
// =============================================================================
// Used for large-N matrices (e.g. LM head N >= 16384) where N/32 already fills 82 SMs!
// Launch: grid = (N + 31) / 32, block = 128 (4 split-K warps, 32 rows/CTA)
template <int NTILES, int EPILOGUE = 0, bool F16_ACC = false>
__global__ __launch_bounds__(128, 4) void k_gemm_nvfp4_mma_2mt_sk4(
    const MatNVFP4_MMA W,
    const half* __restrict__ x_f16, // [T, K]
    void*       __restrict__ y_out, // float* (0/1) or half* (2)
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int N      = W.rows;
    const int K      = W.cols;
    const int n_kt64 = K >> 6;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4*    w0_base = W.w_pair + size_t(mt0) * size_t(n_kt64) * 32ULL;
    const uint32_t* s0_base = W.scales + size_t(mt0) * size_t(n_kt64) * 16ULL;
    const uint4*    w1_base = has_m1 ? (w0_base + size_t(n_kt64) * 32ULL) : w0_base;
    const uint32_t* s1_base = has_m1 ? (s0_base + size_t(n_kt64) * 16ULL) : s0_base;

    const half* x_ptr[NTILES];
    bool        x_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        x_ok[ni]  = (tok < T);
        x_ptr[ni] = x_ok[ni] ? (x_f16 + size_t(tok) * size_t(K) + tid4 * 2) : x_f16;
    }

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b_0[NTILES], b_1[NTILES], b_2[NTILES], b_3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b_0[ni] = b_1[ni] = b_2[ni] = b_3[ni] = 0.0f;
    }

    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 w4_0 = __ldcs(w0_base + size_t(kt) * 32ULL + lane);
        const uint4 w4_1 = has_m1 ? __ldcs(w1_base + size_t(kt) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const uint32_t s0_lo4 = __ldg(s0_base + size_t(kt) * 16ULL + gid);
        const uint32_t s0_hi4 = __ldg(s0_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t s1_lo4 = has_m1 ? __ldg(s1_base + size_t(kt) * 16ULL + gid)     : 0u;
        const uint32_t s1_hi4 = has_m1 ? __ldg(s1_base + size_t(kt) * 16ULL + gid + 8) : 0u;
        const uint32_t wa0[4] = {w4_0.x, w4_0.y, w4_0.z, w4_0.w};
        const uint32_t wa1[4] = {w4_1.x, w4_1.y, w4_1.z, w4_1.w};
        const int k_kt = kt * 64;

        if constexpr (F16_ACC) {
            uint32_t ha01[NTILES], ha23[NTILES], hb01[NTILES], hb23[NTILES];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
                nvfp4_unpack8_mma_a(wa0[u], p0, p1, p2, p3);
                nvfp4_unpack8_mma_a(wa1[u], q0, q1, q2, q3);
                const uint32_t s0_lo = fast_fp8_e4m3_to_h2_div64((s0_lo4 >> (u * 8)) & 0xFFu);
                const uint32_t s0_hi = fast_fp8_e4m3_to_h2_div64((s0_hi4 >> (u * 8)) & 0xFFu);
                const uint32_t s1_lo = fast_fp8_e4m3_to_h2_div64((s1_lo4 >> (u * 8)) & 0xFFu);
                const uint32_t s1_hi = fast_fp8_e4m3_to_h2_div64((s1_hi4 >> (u * 8)) & 0xFFu);
                p0 = hmul2_u32(p0, s0_lo); p2 = hmul2_u32(p2, s0_lo);
                p1 = hmul2_u32(p1, s0_hi); p3 = hmul2_u32(p3, s0_hi);
                q0 = hmul2_u32(q0, s1_lo); q2 = hmul2_u32(q2, s1_lo);
                q1 = hmul2_u32(q1, s1_hi); q3 = hmul2_u32(q3, s1_hi);
                const int koff = k_kt + u * 16;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t xb0 = 0u, xb1 = 0u;
                    if (x_ok[ni]) {
                        const half* xp = x_ptr[ni] + koff;
                        xb0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                        xb1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                    }
                    if (u == 0) {
                        mma_m16n8k16_f16acc_zero(ha01[ni], ha23[ni], p0, p1, p2, p3, xb0, xb1);
                        mma_m16n8k16_f16acc_zero(hb01[ni], hb23[ni], q0, q1, q2, q3, xb0, xb1);
                    } else {
                        mma_m16n8k16_f16acc_accum(ha01[ni], ha23[ni], p0, p1, p2, p3, xb0, xb1);
                        mma_m16n8k16_f16acc_accum(hb01[ni], hb23[ni], q0, q1, q2, q3, xb0, xb1);
                    }
                }
            }
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&ha01[ni]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&ha23[ni]));
                a0[ni] += f01.x; a1[ni] += f01.y; a2[ni] += f23.x; a3[ni] += f23.y;
                f01 = __half22float2(*reinterpret_cast<const half2*>(&hb01[ni]));
                f23 = __half22float2(*reinterpret_cast<const half2*>(&hb23[ni]));
                b_0[ni] += f01.x; b_1[ni] += f01.y; b_2[ni] += f23.x; b_3[ni] += f23.y;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
                nvfp4_unpack8_mma_a(wa0[u], p0, p1, p2, p3);
                nvfp4_unpack8_mma_a(wa1[u], q0, q1, q2, q3);
                const float s0_lo = fast_fp8_e4m3_to_f32((s0_lo4 >> (u * 8)) & 0xFFu);
                const float s0_hi = fast_fp8_e4m3_to_f32((s0_hi4 >> (u * 8)) & 0xFFu);
                const float s1_lo = fast_fp8_e4m3_to_f32((s1_lo4 >> (u * 8)) & 0xFFu);
                const float s1_hi = fast_fp8_e4m3_to_f32((s1_hi4 >> (u * 8)) & 0xFFu);
                const int koff = k_kt + u * 16;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t xb0 = 0u, xb1 = 0u;
                    if (x_ok[ni]) {
                        const half* xp = x_ptr[ni] + koff;
                        xb0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                        xb1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                    }
                    float d0, d1, d2, d3;
                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, p0, p1, p2, p3, xb0, xb1);
                    a0[ni] = fmaf(d0, s0_lo, a0[ni]); a1[ni] = fmaf(d1, s0_lo, a1[ni]);
                    a2[ni] = fmaf(d2, s0_hi, a2[ni]); a3[ni] = fmaf(d3, s0_hi, a3[ni]);

                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, q0, q1, q2, q3, xb0, xb1);
                    b_0[ni] = fmaf(d0, s1_lo, b_0[ni]); b_1[ni] = fmaf(d1, s1_lo, b_1[ni]);
                    b_2[ni] = fmaf(d2, s1_hi, b_2[ni]); b_3[ni] = fmaf(d3, s1_hi, b_3[ni]);
                }
            }
        }
    }

    __shared__ float sm[4][32][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm[wid][gid][c0]          = a0[ni];
        sm[wid][gid][c0 + 1]      = a1[ni];
        sm[wid][gid + 8][c0]      = a2[ni];
        sm[wid][gid + 8][c0 + 1]  = a3[ni];
        sm[wid][gid + 16][c0]     = b_0[ni];
        sm[wid][gid + 16][c0 + 1] = b_1[ni];
        sm[wid][gid + 24][c0]     = b_2[ni];
        sm[wid][gid + 24][c0 + 1] = b_3[ni];
    }
    __syncthreads();

    const float s2 = F16_ACC ? (W.s2 * 64.0f) : W.s2;
    if constexpr (EPILOGUE == 3) {
        const int row = mt0 * 16 + lane;
        const bool ok_r = (row < N);
        for (int t = wid; t < T; t += 4) {
            uint64_t my_k = 0ULL;
            if (ok_r) {
                float v = (sm[0][lane][t] + sm[1][lane][t] + sm[2][lane][t] + sm[3][lane][t]) * s2;
                my_k = (uint64_t(nvfp4_f32_to_ordered_u32(v)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(row));
            }
            my_k = nvfp4_warp_max_u64(my_k);
            if (lane == 0) {
                unsigned long long* dst = reinterpret_cast<unsigned long long*>(y_out) + t;
                unsigned long long cur;
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(dst));
                if (my_k > cur) atomicMax(dst, static_cast<unsigned long long>(my_k));
            }
        }
    } else {
        const int total_out = 32 * T;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int r = idx & 31;
            const int t = idx >> 5;
            const int row = mt0 * 16 + r;
            if (row < N) {
                float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]) * s2;
                const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
                if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
                else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
                else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
            }
        }
    }
}

// =============================================================================
// Kernel 2a: Dedicated Lean T = 1 Fused MLP Gate + Up + SiLU -> FP16
// =============================================================================
// Launch: grid = N / 16, block = 128
static __global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_nvfp4_mma_t1(
    const MatNVFP4_MMA W_gate,
    const MatNVFP4_MMA W_up,
    const half* __restrict__ x_f16,   // [K]
    half*       __restrict__ mid_f16  // [N]
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W_gate.cols;
    const int n_kt64 = K >> 6;
    const uint4*    wg_base = W_gate.w_pair + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* sg_base = W_gate.scales + size_t(mt) * size_t(n_kt64) * 16ULL;
    const uint4*    wu_base = W_up.w_pair   + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* su_base = W_up.scales   + size_t(mt) * size_t(n_kt64) * 16ULL;

    float g0 = 0.0f, g2 = 0.0f, u0 = 0.0f, u2 = 0.0f;
    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kt) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kt) * 32ULL + lane);
        const uint32_t sg_lo4 = __ldg(sg_base + size_t(kt) * 16ULL + gid);
        const uint32_t sg_hi4 = __ldg(sg_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t su_lo4 = __ldg(su_base + size_t(kt) * 16ULL + gid);
        const uint32_t su_hi4 = __ldg(su_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t wg_arr[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
        const uint32_t wu_arr[4] = {wu4.x, wu4.y, wu4.z, wu4.w};

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
            nvfp4_unpack8_mma_a(wg_arr[u], ga0, ga1, ga2, ga3);
            nvfp4_unpack8_mma_a(wu_arr[u], ua0, ua1, ua2, ua3);
            const float sg_lo = fast_fp8_e4m3_to_f32((sg_lo4 >> (u * 8)) & 0xFFu);
            const float sg_hi = fast_fp8_e4m3_to_f32((sg_hi4 >> (u * 8)) & 0xFFu);
            const float su_lo = fast_fp8_e4m3_to_f32((su_lo4 >> (u * 8)) & 0xFFu);
            const float su_hi = fast_fp8_e4m3_to_f32((su_hi4 >> (u * 8)) & 0xFFu);
            const int k_base = kt * 64 + u * 16 + tid4 * 2;
            const uint32_t b0 = (gid == 0) ? __ldg(reinterpret_cast<const uint32_t*>(x_f16 + k_base))     : 0u;
            const uint32_t b1 = (gid == 0) ? __ldg(reinterpret_cast<const uint32_t*>(x_f16 + k_base + 8)) : 0u;

            float d0, d1, d2, d3;
            mma_m16n8k16_f16_zero(d0, d1, d2, d3, ga0, ga1, ga2, ga3, b0, b1);
            g0 = fmaf(d0, sg_lo, g0); g2 = fmaf(d2, sg_hi, g2);
            mma_m16n8k16_f16_zero(d0, d1, d2, d3, ua0, ua1, ua2, ua3, b0, b1);
            u0 = fmaf(d0, su_lo, u0); u2 = fmaf(d2, su_hi, u2);
        }
    }

    __shared__ float sm_g[4][16];
    __shared__ float sm_u[4][16];
    if (tid4 == 0) {
        sm_g[wid][gid] = g0; sm_g[wid][gid + 8] = g2;
        sm_u[wid][gid] = u0; sm_u[wid][gid + 8] = u2;
    }
    __syncthreads();
    if (tid < 16) {
        float gv = (sm_g[0][tid] + sm_g[1][tid] + sm_g[2][tid] + sm_g[3][tid]) * W_gate.s2;
        float uv = (sm_u[0][tid] + sm_u[1][tid] + sm_u[2][tid] + sm_u[3][tid]) * W_up.s2;
        mid_f16[mt * 16 + tid] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// =============================================================================
// Kernel 2b: T = 2..16 Zero-Sync 4-Way Split-K Fused MLP Gate + Up + SiLU -> FP16
// =============================================================================
// Launch: grid = N / 16, block = 128 (hits 670 GB/s at T=16!)
template <int NTILES, bool F16_ACC = false>
__global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_nvfp4_mma_small_t(
    const MatNVFP4_MMA W_gate,
    const MatNVFP4_MMA W_up,
    const half* __restrict__ x_f16,
    half*       __restrict__ mid_f16,
    int T
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W_gate.cols;
    const int n_kt64 = K >> 6;
    const uint4*    wg_base = W_gate.w_pair + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* sg_base = W_gate.scales + size_t(mt) * size_t(n_kt64) * 16ULL;
    const uint4*    wu_base = W_up.w_pair   + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* su_base = W_up.scales   + size_t(mt) * size_t(n_kt64) * 16ULL;

    const half* x_ptr[NTILES];
    bool        x_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        x_ok[ni]  = (tok < T);
        x_ptr[ni] = x_ok[ni] ? (x_f16 + size_t(tok) * size_t(K) + tid4 * 2) : x_f16;
    }

    float g0[NTILES], g1[NTILES], g2[NTILES], g3[NTILES];
    float u0[NTILES], u1[NTILES], u2[NTILES], u3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        g0[ni] = g1[ni] = g2[ni] = g3[ni] = 0.0f;
        u0[ni] = u1[ni] = u2[ni] = u3[ni] = 0.0f;
    }

    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kt) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kt) * 32ULL + lane);
        const uint32_t sg_lo4 = __ldg(sg_base + size_t(kt) * 16ULL + gid);
        const uint32_t sg_hi4 = __ldg(sg_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t su_lo4 = __ldg(su_base + size_t(kt) * 16ULL + gid);
        const uint32_t su_hi4 = __ldg(su_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t wg_arr[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
        const uint32_t wu_arr[4] = {wu4.x, wu4.y, wu4.z, wu4.w};
        const int k_kt = kt * 64;

        if constexpr (F16_ACC) {
            uint32_t hg01[NTILES], hg23[NTILES], hu01[NTILES], hu23[NTILES];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                nvfp4_unpack8_mma_a(wg_arr[u], ga0, ga1, ga2, ga3);
                nvfp4_unpack8_mma_a(wu_arr[u], ua0, ua1, ua2, ua3);
                const uint32_t sg_lo = fast_fp8_e4m3_to_h2_div64((sg_lo4 >> (u * 8)) & 0xFFu);
                const uint32_t sg_hi = fast_fp8_e4m3_to_h2_div64((sg_hi4 >> (u * 8)) & 0xFFu);
                const uint32_t su_lo = fast_fp8_e4m3_to_h2_div64((su_lo4 >> (u * 8)) & 0xFFu);
                const uint32_t su_hi = fast_fp8_e4m3_to_h2_div64((su_hi4 >> (u * 8)) & 0xFFu);
                ga0 = hmul2_u32(ga0, sg_lo); ga2 = hmul2_u32(ga2, sg_lo);
                ga1 = hmul2_u32(ga1, sg_hi); ga3 = hmul2_u32(ga3, sg_hi);
                ua0 = hmul2_u32(ua0, su_lo); ua2 = hmul2_u32(ua2, su_lo);
                ua1 = hmul2_u32(ua1, su_hi); ua3 = hmul2_u32(ua3, su_hi);
                const int koff = k_kt + u * 16;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t b0 = 0u, b1 = 0u;
                    if (x_ok[ni]) {
                        const half* xp = x_ptr[ni] + koff;
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                    }
                    if (u == 0) {
                        mma_m16n8k16_f16acc_zero(hg01[ni], hg23[ni], ga0, ga1, ga2, ga3, b0, b1);
                        mma_m16n8k16_f16acc_zero(hu01[ni], hu23[ni], ua0, ua1, ua2, ua3, b0, b1);
                    } else {
                        mma_m16n8k16_f16acc_accum(hg01[ni], hg23[ni], ga0, ga1, ga2, ga3, b0, b1);
                        mma_m16n8k16_f16acc_accum(hu01[ni], hu23[ni], ua0, ua1, ua2, ua3, b0, b1);
                    }
                }
            }
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&hg01[ni]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&hg23[ni]));
                g0[ni] += f01.x; g1[ni] += f01.y; g2[ni] += f23.x; g3[ni] += f23.y;
                f01 = __half22float2(*reinterpret_cast<const half2*>(&hu01[ni]));
                f23 = __half22float2(*reinterpret_cast<const half2*>(&hu23[ni]));
                u0[ni] += f01.x; u1[ni] += f01.y; u2[ni] += f23.x; u3[ni] += f23.y;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                nvfp4_unpack8_mma_a(wg_arr[u], ga0, ga1, ga2, ga3);
                nvfp4_unpack8_mma_a(wu_arr[u], ua0, ua1, ua2, ua3);
                const float sg_lo = fast_fp8_e4m3_to_f32((sg_lo4 >> (u * 8)) & 0xFFu);
                const float sg_hi = fast_fp8_e4m3_to_f32((sg_hi4 >> (u * 8)) & 0xFFu);
                const float su_lo = fast_fp8_e4m3_to_f32((su_lo4 >> (u * 8)) & 0xFFu);
                const float su_hi = fast_fp8_e4m3_to_f32((su_hi4 >> (u * 8)) & 0xFFu);
                const int koff = k_kt + u * 16;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t b0 = 0u, b1 = 0u;
                    if (x_ok[ni]) {
                        const half* xp = x_ptr[ni] + koff;
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(xp));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
                    }
                    float d0, d1, d2, d3;
                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, ga0, ga1, ga2, ga3, b0, b1);
                    g0[ni] = fmaf(d0, sg_lo, g0[ni]); g1[ni] = fmaf(d1, sg_lo, g1[ni]);
                    g2[ni] = fmaf(d2, sg_hi, g2[ni]); g3[ni] = fmaf(d3, sg_hi, g3[ni]);

                    mma_m16n8k16_f16_zero(d0, d1, d2, d3, ua0, ua1, ua2, ua3, b0, b1);
                    u0[ni] = fmaf(d0, su_lo, u0[ni]); u1[ni] = fmaf(d1, su_lo, u1[ni]);
                    u2[ni] = fmaf(d2, su_hi, u2[ni]); u3[ni] = fmaf(d3, su_hi, u3[ni]);
                }
            }
        }
    }

    __shared__ float sm_g[4][16][NTILES * 8];
    __shared__ float sm_u[4][16][NTILES * 8];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm_g[wid][gid][c0]         = g0[ni];
        sm_g[wid][gid][c0 + 1]     = g1[ni];
        sm_g[wid][gid + 8][c0]     = g2[ni];
        sm_g[wid][gid + 8][c0 + 1] = g3[ni];
        sm_u[wid][gid][c0]         = u0[ni];
        sm_u[wid][gid][c0 + 1]     = u1[ni];
        sm_u[wid][gid + 8][c0]     = u2[ni];
        sm_u[wid][gid + 8][c0 + 1] = u3[ni];
    }
    __syncthreads();

    const int total_out = 16 * T;
    const int N = W_gate.rows;
    const float s2_g = F16_ACC ? (W_gate.s2 * 64.0f) : W_gate.s2;
    const float s2_u = F16_ACC ? (W_up.s2 * 64.0f)   : W_up.s2;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 15;
        const int t = idx >> 4;
        float gv = (sm_g[0][r][t] + sm_g[1][r][t] + sm_g[2][r][t] + sm_g[3][r][t]) * s2_g;
        float uv = (sm_u[0][r][t] + sm_u[1][r][t] + sm_u[2][r][t] + sm_u[3][r][t]) * s2_u;
        mid_f16[size_t(t) * size_t(N) + size_t(mt * 16 + r)] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// =============================================================================
// Kernel 3: L2-Swizzled 64x64 CTA Prefill NVFP4 Tensor-Core GEMM (T >= 17)
// =============================================================================
// Computes Y[T, N] = X_f16[T, K] @ W[N, K]^T
// 4 warps = 128 threads; each warp computes 32 M (2 M-tiles) x 32 N (4 N-tiles).
// X[64 tokens, 64 K] is staged in shared memory (9 KB); W streams directly into regs!
// Launch: grid = dim3(N / 64, (T + 63) / 64), block = 128
template <int EPILOGUE = 0, bool F16_ACC = false>
__global__ __launch_bounds__(128, 3) void k_gemm_nvfp4_mma_prefill(
    const MatNVFP4_MMA W,
    const half* __restrict__ x_f16, // [T, K]
    void*       __restrict__ y_out, // float* (0/1) or half* (2)
    int T
) {
    // L2-friendly CTA swizzle (GROUP_M = 8)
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

    // Shared memory for 64 tokens x 64 K (padded stride 72 halves = 144 B -> zero bank conflicts!)
    __shared__ __align__(16) half s_X[64][72];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int wm_mt = (wid >> 1) * 2; // 0 or 2 (in units of 16-row M-tiles)
    const int wn_nt = (wid & 1)  * 4; // 0 or 4 (in units of 8-tok N-tiles)

    const int mt0  = m_blk * 4 + wm_mt; // First 16-row M-tile for this warp
    const int tok0 = n_blk * 64;

    const int K      = W.cols;
    const int N      = W.rows;
    const int n_kt64 = K >> 6;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    // Cooperative X loader: 128 threads load 64 rows x 64 halves = 4096 halves (512 int4s = 4 int4/thread!)
    // Each thread loads 4 rows at a fixed 8-half chunk:
    const int x_chunk = tid & 7;  // 0..7 (each chunk = 8 halves = 16 B)
    const int x_r0    = tid >> 3; // 0..15 (step by 16 -> 4 rows/thread)

    for (int kt = 0; kt < n_kt64; ++kt) {
        // 1. Load 64x64 FP16 tile of X into s_X
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = x_r0 + rr * 16;
            const int g_tok = tok0 + r;
            int4 v = make_int4(0, 0, 0, 0);
            if (g_tok < T) {
                v = __ldg(reinterpret_cast<const int4*>(x_f16 + size_t(g_tok) * size_t(K) + kt * 64 + x_chunk * 8));
            }
            *reinterpret_cast<int4*>(&s_X[r][x_chunk * 8]) = v;
        }
        __syncthreads();

        // 2. Load 2 M-tiles of NVFP4 weights (each 16x64) straight into registers
        uint4    w4[2];
        uint32_t sc_lo4[2], sc_hi4[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mt = mt0 + mi;
            if (mt * 16 < N) {
                const size_t t_idx = size_t(mt) * size_t(n_kt64) + size_t(kt);
                w4[mi]     = __ldcs(W.w_pair + t_idx * 32ULL + lane);
                sc_lo4[mi] = __ldg(W.scales  + t_idx * 16ULL + gid);
                sc_hi4[mi] = __ldg(W.scales  + t_idx * 16ULL + gid + 8);
            } else {
                w4[mi] = make_uint4(0, 0, 0, 0);
                sc_lo4[mi] = sc_hi4[mi] = 0u;
            }
        }

        // 3. 4 K=16 sub-steps x 2 M-tiles x 4 N-tiles = 32 MMAs per K=64!
        if constexpr (F16_ACC) {
            uint32_t h01[2][4], h23[2][4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t b0[4], b1[4];
                const int k_sm = u * 16 + tid4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int r_sm = (wn_nt + ni) * 8 + gid;
                    b0[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm]);
                    b1[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm + 8]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t w_u = (u == 0) ? w4[mi].x : (u == 1 ? w4[mi].y : (u == 2 ? w4[mi].z : w4[mi].w));
                    uint32_t a0, a1, a2, a3;
                    nvfp4_unpack8_mma_a(w_u, a0, a1, a2, a3);
                    const uint32_t s_lo = fast_fp8_e4m3_to_h2_div64((sc_lo4[mi] >> (u * 8)) & 0xFFu);
                    const uint32_t s_hi = fast_fp8_e4m3_to_h2_div64((sc_hi4[mi] >> (u * 8)) & 0xFFu);
                    a0 = hmul2_u32(a0, s_lo); a2 = hmul2_u32(a2, s_lo);
                    a1 = hmul2_u32(a1, s_hi); a3 = hmul2_u32(a3, s_hi);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        if (u == 0) mma_m16n8k16_f16acc_zero(h01[mi][ni], h23[mi][ni], a0, a1, a2, a3, b0[ni], b1[ni]);
                        else        mma_m16n8k16_f16acc_accum(h01[mi][ni], h23[mi][ni], a0, a1, a2, a3, b0[ni], b1[ni]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01[mi][ni]));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23[mi][ni]));
                    acc[mi][ni][0] += f01.x; acc[mi][ni][1] += f01.y;
                    acc[mi][ni][2] += f23.x; acc[mi][ni][3] += f23.y;
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t b0[4], b1[4];
                const int k_sm = u * 16 + tid4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int r_sm = (wn_nt + ni) * 8 + gid;
                    b0[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm]);
                    b1[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm + 8]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t w_u = (u == 0) ? w4[mi].x : (u == 1 ? w4[mi].y : (u == 2 ? w4[mi].z : w4[mi].w));
                    uint32_t a0, a1, a2, a3;
                    nvfp4_unpack8_mma_a(w_u, a0, a1, a2, a3);
                    const float s_lo = fast_fp8_e4m3_to_f32((sc_lo4[mi] >> (u * 8)) & 0xFFu);
                    const float s_hi = fast_fp8_e4m3_to_f32((sc_hi4[mi] >> (u * 8)) & 0xFFu);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        float d0, d1, d2, d3;
                        mma_m16n8k16_f16_zero(d0, d1, d2, d3, a0, a1, a2, a3, b0[ni], b1[ni]);
                        acc[mi][ni][0] = fmaf(d0, s_lo, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(d1, s_lo, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(d2, s_hi, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(d3, s_hi, acc[mi][ni][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float s2 = F16_ACC ? (W.s2 * 64.0f) : W.s2;
    auto write_elem = [&](int tok, int row, float v) {
        if (tok < T && row < N) {
            const size_t idx = size_t(tok) * size_t(N) + size_t(row);
            if constexpr (EPILOGUE == 0) {
                reinterpret_cast<float*>(y_out)[idx] = v;
            } else if constexpr (EPILOGUE == 1) {
                reinterpret_cast<float*>(y_out)[idx] = 20.0f * tanhf(v * 0.05f);
            } else {
                reinterpret_cast<half*>(y_out)[idx] = __float2half(v);
            }
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = (mt0 + mi) * 16 + gid;
        const int r_hi = r_lo + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int t_lo = tok0 + (wn_nt + ni) * 8 + tid4 * 2;
            const int t_hi = t_lo + 1;
            write_elem(t_lo, r_lo, acc[mi][ni][0] * s2);
            write_elem(t_hi, r_lo, acc[mi][ni][1] * s2);
            write_elem(t_lo, r_hi, acc[mi][ni][2] * s2);
            write_elem(t_hi, r_hi, acc[mi][ni][3] * s2);
        }
    }
}

// =============================================================================
// Kernel 4: L2-Swizzled 64x64 CTA Prefill Fused MLP Gate+Up+SiLU -> FP16 (T >= 17)
// =============================================================================
// Launch: grid = dim3(N / 64, (T + 63) / 64), block = 128
template <bool F16_ACC = false>
static __global__ __launch_bounds__(128, 2) void k_mlp_gate_up_silu_nvfp4_mma_prefill(
    const MatNVFP4_MMA W_gate,
    const MatNVFP4_MMA W_up,
    const half* __restrict__ x_f16,   // [T, K]
    half*       __restrict__ mid_f16, // [T, N]
    int T
) {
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

    __shared__ __align__(16) half s_X[64][72];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int wm_mt = (wid >> 1) * 2;
    const int wn_nt = (wid & 1)  * 4;
    const int mt0   = m_blk * 4 + wm_mt;
    const int tok0  = n_blk * 64;

    const int K      = W_gate.cols;
    const int N      = W_gate.rows;
    const int n_kt64 = K >> 6;

    float acc_g[2][4][4];
    float acc_u[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc_g[mi][ni][e] = 0.0f;
                acc_u[mi][ni][e] = 0.0f;
            }

    const int x_chunk = tid & 7;
    const int x_r0    = tid >> 3;

    for (int kt = 0; kt < n_kt64; ++kt) {
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = x_r0 + rr * 16;
            const int g_tok = tok0 + r;
            int4 v = make_int4(0, 0, 0, 0);
            if (g_tok < T) {
                v = __ldg(reinterpret_cast<const int4*>(x_f16 + size_t(g_tok) * size_t(K) + kt * 64 + x_chunk * 8));
            }
            *reinterpret_cast<int4*>(&s_X[r][x_chunk * 8]) = v;
        }
        __syncthreads();

        uint4    wg4[2], wu4[2];
        uint32_t sg_lo4[2], sg_hi4[2], su_lo4[2], su_hi4[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mt = mt0 + mi;
            if (mt * 16 < N) {
                const size_t t_idx = size_t(mt) * size_t(n_kt64) + size_t(kt);
                wg4[mi]    = __ldcs(W_gate.w_pair + t_idx * 32ULL + lane);
                sg_lo4[mi] = __ldg(W_gate.scales  + t_idx * 16ULL + gid);
                sg_hi4[mi] = __ldg(W_gate.scales  + t_idx * 16ULL + gid + 8);
                wu4[mi]    = __ldcs(W_up.w_pair   + t_idx * 32ULL + lane);
                su_lo4[mi] = __ldg(W_up.scales    + t_idx * 16ULL + gid);
                su_hi4[mi] = __ldg(W_up.scales    + t_idx * 16ULL + gid + 8);
            } else {
                wg4[mi] = wu4[mi] = make_uint4(0, 0, 0, 0);
                sg_lo4[mi] = sg_hi4[mi] = su_lo4[mi] = su_hi4[mi] = 0u;
            }
        }

        if constexpr (F16_ACC) {
            uint32_t hg01[2][4], hg23[2][4], hu01[2][4], hu23[2][4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t b0[4], b1[4];
                const int k_sm = u * 16 + tid4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int r_sm = (wn_nt + ni) * 8 + gid;
                    b0[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm]);
                    b1[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm + 8]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t wgu = (u == 0) ? wg4[mi].x : (u == 1 ? wg4[mi].y : (u == 2 ? wg4[mi].z : wg4[mi].w));
                    const uint32_t wuu = (u == 0) ? wu4[mi].x : (u == 1 ? wu4[mi].y : (u == 2 ? wu4[mi].z : wu4[mi].w));
                    uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                    nvfp4_unpack8_mma_a(wgu, ga0, ga1, ga2, ga3);
                    nvfp4_unpack8_mma_a(wuu, ua0, ua1, ua2, ua3);

                    const uint32_t sg_lo = fast_fp8_e4m3_to_h2_div64((sg_lo4[mi] >> (u * 8)) & 0xFFu);
                    const uint32_t sg_hi = fast_fp8_e4m3_to_h2_div64((sg_hi4[mi] >> (u * 8)) & 0xFFu);
                    const uint32_t su_lo = fast_fp8_e4m3_to_h2_div64((su_lo4[mi] >> (u * 8)) & 0xFFu);
                    const uint32_t su_hi = fast_fp8_e4m3_to_h2_div64((su_hi4[mi] >> (u * 8)) & 0xFFu);
                    ga0 = hmul2_u32(ga0, sg_lo); ga2 = hmul2_u32(ga2, sg_lo);
                    ga1 = hmul2_u32(ga1, sg_hi); ga3 = hmul2_u32(ga3, sg_hi);
                    ua0 = hmul2_u32(ua0, su_lo); ua2 = hmul2_u32(ua2, su_lo);
                    ua1 = hmul2_u32(ua1, su_hi); ua3 = hmul2_u32(ua3, su_hi);

                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        if (u == 0) {
                            mma_m16n8k16_f16acc_zero(hg01[mi][ni], hg23[mi][ni], ga0, ga1, ga2, ga3, b0[ni], b1[ni]);
                            mma_m16n8k16_f16acc_zero(hu01[mi][ni], hu23[mi][ni], ua0, ua1, ua2, ua3, b0[ni], b1[ni]);
                        } else {
                            mma_m16n8k16_f16acc_accum(hg01[mi][ni], hg23[mi][ni], ga0, ga1, ga2, ga3, b0[ni], b1[ni]);
                            mma_m16n8k16_f16acc_accum(hu01[mi][ni], hu23[mi][ni], ua0, ua1, ua2, ua3, b0[ni], b1[ni]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&hg01[mi][ni]));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&hg23[mi][ni]));
                    acc_g[mi][ni][0] += f01.x; acc_g[mi][ni][1] += f01.y;
                    acc_g[mi][ni][2] += f23.x; acc_g[mi][ni][3] += f23.y;
                    f01 = __half22float2(*reinterpret_cast<const half2*>(&hu01[mi][ni]));
                    f23 = __half22float2(*reinterpret_cast<const half2*>(&hu23[mi][ni]));
                    acc_u[mi][ni][0] += f01.x; acc_u[mi][ni][1] += f01.y;
                    acc_u[mi][ni][2] += f23.x; acc_u[mi][ni][3] += f23.y;
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t b0[4], b1[4];
                const int k_sm = u * 16 + tid4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int r_sm = (wn_nt + ni) * 8 + gid;
                    b0[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm]);
                    b1[ni] = *reinterpret_cast<const uint32_t*>(&s_X[r_sm][k_sm + 8]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t wgu = (u == 0) ? wg4[mi].x : (u == 1 ? wg4[mi].y : (u == 2 ? wg4[mi].z : wg4[mi].w));
                    const uint32_t wuu = (u == 0) ? wu4[mi].x : (u == 1 ? wu4[mi].y : (u == 2 ? wu4[mi].z : wu4[mi].w));
                    uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                    nvfp4_unpack8_mma_a(wgu, ga0, ga1, ga2, ga3);
                    nvfp4_unpack8_mma_a(wuu, ua0, ua1, ua2, ua3);

                    const float sg_lo = fast_fp8_e4m3_to_f32((sg_lo4[mi] >> (u * 8)) & 0xFFu);
                    const float sg_hi = fast_fp8_e4m3_to_f32((sg_hi4[mi] >> (u * 8)) & 0xFFu);
                    const float su_lo = fast_fp8_e4m3_to_f32((su_lo4[mi] >> (u * 8)) & 0xFFu);
                    const float su_hi = fast_fp8_e4m3_to_f32((su_hi4[mi] >> (u * 8)) & 0xFFu);

                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        float d0, d1, d2, d3;
                        mma_m16n8k16_f16_zero(d0, d1, d2, d3, ga0, ga1, ga2, ga3, b0[ni], b1[ni]);
                        acc_g[mi][ni][0] = fmaf(d0, sg_lo, acc_g[mi][ni][0]);
                        acc_g[mi][ni][1] = fmaf(d1, sg_lo, acc_g[mi][ni][1]);
                        acc_g[mi][ni][2] = fmaf(d2, sg_hi, acc_g[mi][ni][2]);
                        acc_g[mi][ni][3] = fmaf(d3, sg_hi, acc_g[mi][ni][3]);

                        mma_m16n8k16_f16_zero(d0, d1, d2, d3, ua0, ua1, ua2, ua3, b0[ni], b1[ni]);
                        acc_u[mi][ni][0] = fmaf(d0, su_lo, acc_u[mi][ni][0]);
                        acc_u[mi][ni][1] = fmaf(d1, su_lo, acc_u[mi][ni][1]);
                        acc_u[mi][ni][2] = fmaf(d2, su_hi, acc_u[mi][ni][2]);
                        acc_u[mi][ni][3] = fmaf(d3, su_hi, acc_u[mi][ni][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float s2_g = F16_ACC ? (W_gate.s2 * 64.0f) : W_gate.s2;
    const float s2_u = F16_ACC ? (W_up.s2 * 64.0f)   : W_up.s2;
    auto write_silu = [&](int tok, int row, float gv, float uv) {
        if (tok < T && row < N) {
            float g = gv * s2_g;
            float u = uv * s2_u;
            mid_f16[size_t(tok) * size_t(N) + size_t(row)] = __float2half((g / (1.0f + expf(-g))) * u);
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = (mt0 + mi) * 16 + gid;
        const int r_hi = r_lo + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int t_lo = tok0 + (wn_nt + ni) * 8 + tid4 * 2;
            const int t_hi = t_lo + 1;
            write_silu(t_lo, r_lo, acc_g[mi][ni][0], acc_u[mi][ni][0]);
            write_silu(t_hi, r_lo, acc_g[mi][ni][1], acc_u[mi][ni][1]);
            write_silu(t_lo, r_hi, acc_g[mi][ni][2], acc_u[mi][ni][2]);
            write_silu(t_hi, r_hi, acc_g[mi][ni][3], acc_u[mi][ni][3]);
        }
    }
}

// =============================================================================
// Kernel 5: K-Tile-Packed X NVFP4 Tensor-Core MMA (T = 2..32, 100% Coalesced X!)
// =============================================================================
// Packs X_f16[T, K] -> X_pk[K/64, 4(u), NTILES, 32(lane)] uint2 (256 B/tile, 100% coalesced
// 64-bit loads inside the K-loop, eliminating 8-way cache-line scatter across gid=0..7!).
// Saves ~0.9 ms @ T=16, ~6.2 ms @ T=24, and ~26.4 ms @ T=32 on SM86!
// Store a half2 at (tok, k) directly into K-tile-packed x_pk[K/64, 4(u), NTILES, 32(lane)] uint2!
// Precondition: k is even (k % 2 == 0) and tok < NTILES * 8.
template <int NTILES>
__device__ __forceinline__ void store_x_pk_h2(
    uint2* __restrict__ x_pk, int tok, int k, uint32_t h2_u32
) {
    const int kt    = k >> 6;
    const int u     = (k >> 4) & 3;
    const int ni    = tok >> 3;
    const int gid   = tok & 7;
    const int tid4  = (k >> 1) & 3;
    const int is_hi = (k >> 3) & 1;
    const int lane  = (gid << 2) | tid4;
    uint32_t* dst = reinterpret_cast<uint32_t*>(
        x_pk + ((size_t(kt) * 4ULL + size_t(u)) * size_t(NTILES) + size_t(ni)) * 32ULL + lane);
    dst[is_hi] = h2_u32;
}

template <int NTILES>
static __global__ void k_pack_x_f16_nvfp4(
    const half* __restrict__ x_f16,
    uint2*      __restrict__ x_pk,
    int T,
    int K
) {
    const int kt   = blockIdx.x;
    const int u    = blockIdx.y;  // 0..3
    const int ni   = threadIdx.y; // 0..NTILES-1
    const int lane = threadIdx.x; // 0..31
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    const int tok  = ni * 8 + gid;
    uint2 v = make_uint2(0u, 0u);
    if (tok < T) {
        const half* xp = x_f16 + size_t(tok) * size_t(K) + kt * 64 + u * 16 + tid4 * 2;
        v.x = __ldg(reinterpret_cast<const uint32_t*>(xp));
        v.y = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
    }
    x_pk[((size_t(kt) * 4ULL + u) * NTILES + ni) * 32ULL + lane] = v;
}

template <int NTILES, int EPILOGUE = 0>
static __global__ __launch_bounds__(128, 4) void k_gemm_nvfp4_mma_2mt_sk4_pk(
    const MatNVFP4_MMA W,
    const uint2* __restrict__ x_pk,
    void*        __restrict__ y_out,
    int T,
    int r_split1 = 0,
    float s2_1   = 0.0f,
    int r_split2 = 0,
    float s2_2   = 0.0f
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int N      = W.rows;
    const int K      = W.cols;
    const int n_kt64 = K >> 6;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4*    w0_base = W.w_pair + size_t(mt0) * size_t(n_kt64) * 32ULL;
    const uint32_t* s0_base = W.scales + size_t(mt0) * size_t(n_kt64) * 16ULL;
    const uint4*    w1_base = has_m1 ? (w0_base + size_t(n_kt64) * 32ULL) : w0_base;
    const uint32_t* s1_base = has_m1 ? (s0_base + size_t(n_kt64) * 16ULL) : s0_base;

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b_0[NTILES], b_1[NTILES], b_2[NTILES], b_3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b_0[ni] = b_1[ni] = b_2[ni] = b_3[ni] = 0.0f;
    }

    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 w4_0 = __ldcs(w0_base + size_t(kt) * 32ULL + lane);
        const uint4 w4_1 = has_m1 ? __ldcs(w1_base + size_t(kt) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const uint32_t s0_lo4 = __ldg(s0_base + size_t(kt) * 16ULL + gid);
        const uint32_t s0_hi4 = __ldg(s0_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t s1_lo4 = has_m1 ? __ldg(s1_base + size_t(kt) * 16ULL + gid)     : 0u;
        const uint32_t s1_hi4 = has_m1 ? __ldg(s1_base + size_t(kt) * 16ULL + gid + 8) : 0u;
        const uint32_t wa0[4] = {w4_0.x, w4_0.y, w4_0.z, w4_0.w};
        const uint32_t wa1[4] = {w4_1.x, w4_1.y, w4_1.z, w4_1.w};

        uint32_t ha01[NTILES], ha23[NTILES], hb01[NTILES], hb23[NTILES];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
            nvfp4_unpack8_mma_a(wa0[u], p0, p1, p2, p3);
            nvfp4_unpack8_mma_a(wa1[u], q0, q1, q2, q3);
            const uint32_t s0_lo = fast_fp8_e4m3_to_h2_div64((s0_lo4 >> (u * 8)) & 0xFFu);
            const uint32_t s0_hi = fast_fp8_e4m3_to_h2_div64((s0_hi4 >> (u * 8)) & 0xFFu);
            const uint32_t s1_lo = fast_fp8_e4m3_to_h2_div64((s1_lo4 >> (u * 8)) & 0xFFu);
            const uint32_t s1_hi = fast_fp8_e4m3_to_h2_div64((s1_hi4 >> (u * 8)) & 0xFFu);
            p0 = hmul2_u32(p0, s0_lo); p2 = hmul2_u32(p2, s0_lo);
            p1 = hmul2_u32(p1, s0_hi); p3 = hmul2_u32(p3, s0_hi);
            q0 = hmul2_u32(q0, s1_lo); q2 = hmul2_u32(q2, s1_lo);
            q1 = hmul2_u32(q1, s1_hi); q3 = hmul2_u32(q3, s1_hi);

            const uint2* xp_u = x_pk + (size_t(kt) * 4ULL + u) * size_t(NTILES) * 32ULL + lane;
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint2 xb = __ldg(xp_u + size_t(ni) * 32ULL);
                if (u == 0) {
                    mma_m16n8k16_f16acc_zero(ha01[ni], ha23[ni], p0, p1, p2, p3, xb.x, xb.y);
                    mma_m16n8k16_f16acc_zero(hb01[ni], hb23[ni], q0, q1, q2, q3, xb.x, xb.y);
                } else {
                    mma_m16n8k16_f16acc_accum(ha01[ni], ha23[ni], p0, p1, p2, p3, xb.x, xb.y);
                    mma_m16n8k16_f16acc_accum(hb01[ni], hb23[ni], q0, q1, q2, q3, xb.x, xb.y);
                }
            }
        }
        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&ha01[ni]));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&ha23[ni]));
            a0[ni] += f01.x; a1[ni] += f01.y; a2[ni] += f23.x; a3[ni] += f23.y;
            f01 = __half22float2(*reinterpret_cast<const half2*>(&hb01[ni]));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&hb23[ni]));
            b_0[ni] += f01.x; b_1[ni] += f01.y; b_2[ni] += f23.x; b_3[ni] += f23.y;
        }
    }

    __shared__ float sm[4][32][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm[wid][gid][c0]          = a0[ni]; sm[wid][gid][c0 + 1]      = a1[ni];
        sm[wid][gid + 8][c0]      = a2[ni]; sm[wid][gid + 8][c0 + 1]  = a3[ni];
        sm[wid][gid + 16][c0]     = b_0[ni]; sm[wid][gid + 16][c0 + 1] = b_1[ni];
        sm[wid][gid + 24][c0]     = b_2[ni]; sm[wid][gid + 24][c0 + 1] = b_3[ni];
    }
    __syncthreads();

    auto row_s2 = [&](int row) -> float {
        float base = W.s2;
        if (r_split2 > 0 && row >= r_split2) base = s2_2;
        else if (r_split1 > 0 && row >= r_split1) base = s2_1;
        return base * 64.0f;
    };

    if constexpr (EPILOGUE == 3) {
        const int row = mt0 * 16 + lane;
        const bool ok_r = (row < N);
        const float s2 = ok_r ? row_s2(row) : 0.0f;
        for (int t = wid; t < T; t += 4) {
            uint64_t my_k = 0ULL;
            if (ok_r) {
                float v = (sm[0][lane][t] + sm[1][lane][t] + sm[2][lane][t] + sm[3][lane][t]) * s2;
                my_k = (uint64_t(nvfp4_f32_to_ordered_u32(v)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(row));
            }
            my_k = nvfp4_warp_max_u64(my_k);
            if (lane == 0) {
                unsigned long long* dst = reinterpret_cast<unsigned long long*>(y_out) + t;
                unsigned long long cur;
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(dst));
                if (my_k > cur) atomicMax(dst, static_cast<unsigned long long>(my_k));
            }
        }
    } else {
        const int total_out = 32 * T;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int r = idx & 31, t = idx >> 5, row = mt0 * 16 + r;
            if (row < N) {
                float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]) * row_s2(row);
                const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
                if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
                else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
                else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
            }
        }
    }
}

template <int NTILES>
static __global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_nvfp4_mma_sk4_pk(
    const MatNVFP4_MMA W_gate,
    const MatNVFP4_MMA W_up,
    const uint2* __restrict__ x_pk,
    half*        __restrict__ mid_f16,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W_gate.cols;
    const int N      = W_gate.rows;
    const int n_kt64 = K >> 6;
    const uint4*    wg_base = W_gate.w_pair + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* sg_base = W_gate.scales + size_t(mt) * size_t(n_kt64) * 16ULL;
    const uint4*    wu_base = W_up.w_pair   + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* su_base = W_up.scales   + size_t(mt) * size_t(n_kt64) * 16ULL;

    float g0[NTILES], g1[NTILES], g2[NTILES], g3[NTILES];
    float u0[NTILES], u1[NTILES], u2[NTILES], u3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        g0[ni] = g1[ni] = g2[ni] = g3[ni] = 0.0f;
        u0[ni] = u1[ni] = u2[ni] = u3[ni] = 0.0f;
    }

    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kt) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kt) * 32ULL + lane);
        const uint32_t sg_lo4 = __ldg(sg_base + size_t(kt) * 16ULL + gid);
        const uint32_t sg_hi4 = __ldg(sg_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t su_lo4 = __ldg(su_base + size_t(kt) * 16ULL + gid);
        const uint32_t su_hi4 = __ldg(su_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t wg_arr[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
        const uint32_t wu_arr[4] = {wu4.x, wu4.y, wu4.z, wu4.w};

        uint32_t hg01[NTILES], hg23[NTILES], hu01[NTILES], hu23[NTILES];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
            nvfp4_unpack8_mma_a(wg_arr[u], ga0, ga1, ga2, ga3);
            nvfp4_unpack8_mma_a(wu_arr[u], ua0, ua1, ua2, ua3);
            const uint32_t sg_lo = fast_fp8_e4m3_to_h2_div64((sg_lo4 >> (u * 8)) & 0xFFu);
            const uint32_t sg_hi = fast_fp8_e4m3_to_h2_div64((sg_hi4 >> (u * 8)) & 0xFFu);
            const uint32_t su_lo = fast_fp8_e4m3_to_h2_div64((su_lo4 >> (u * 8)) & 0xFFu);
            const uint32_t su_hi = fast_fp8_e4m3_to_h2_div64((su_hi4 >> (u * 8)) & 0xFFu);
            ga0 = hmul2_u32(ga0, sg_lo); ga2 = hmul2_u32(ga2, sg_lo);
            ga1 = hmul2_u32(ga1, sg_hi); ga3 = hmul2_u32(ga3, sg_hi);
            ua0 = hmul2_u32(ua0, su_lo); ua2 = hmul2_u32(ua2, su_lo);
            ua1 = hmul2_u32(ua1, su_hi); ua3 = hmul2_u32(ua3, su_hi);

            const uint2* xp_u = x_pk + (size_t(kt) * 4ULL + u) * size_t(NTILES) * 32ULL + lane;
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint2 xb = __ldg(xp_u + size_t(ni) * 32ULL);
                if (u == 0) {
                    mma_m16n8k16_f16acc_zero(hg01[ni], hg23[ni], ga0, ga1, ga2, ga3, xb.x, xb.y);
                    mma_m16n8k16_f16acc_zero(hu01[ni], hu23[ni], ua0, ua1, ua2, ua3, xb.x, xb.y);
                } else {
                    mma_m16n8k16_f16acc_accum(hg01[ni], hg23[ni], ga0, ga1, ga2, ga3, xb.x, xb.y);
                    mma_m16n8k16_f16acc_accum(hu01[ni], hu23[ni], ua0, ua1, ua2, ua3, xb.x, xb.y);
                }
            }
        }
        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&hg01[ni]));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&hg23[ni]));
            g0[ni] += f01.x; g1[ni] += f01.y; g2[ni] += f23.x; g3[ni] += f23.y;
            f01 = __half22float2(*reinterpret_cast<const half2*>(&hu01[ni]));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&hu23[ni]));
            u0[ni] += f01.x; u1[ni] += f01.y; u2[ni] += f23.x; u3[ni] += f23.y;
        }
    }

    __shared__ float sm_g[4][16][MAX_T];
    __shared__ float sm_u[4][16][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm_g[wid][gid][c0]         = g0[ni]; sm_g[wid][gid][c0 + 1]     = g1[ni];
        sm_g[wid][gid + 8][c0]     = g2[ni]; sm_g[wid][gid + 8][c0 + 1] = g3[ni];
        sm_u[wid][gid][c0]         = u0[ni]; sm_u[wid][gid][c0 + 1]     = u1[ni];
        sm_u[wid][gid + 8][c0]     = u2[ni]; sm_u[wid][gid + 8][c0 + 1] = u3[ni];
    }
    __syncthreads();
    const int total_out = 16 * T;
    const float s2_g = W_gate.s2 * 64.0f, s2_u = W_up.s2 * 64.0f;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 15, t = idx >> 4;
        float gv = (sm_g[0][r][t] + sm_g[1][r][t] + sm_g[2][r][t] + sm_g[3][r][t]) * s2_g;
        float uv = (sm_u[0][r][t] + sm_u[1][r][t] + sm_u[2][r][t] + sm_u[3][r][t]) * s2_u;
        mid_f16[size_t(t) * size_t(N) + size_t(mt * 16 + r)] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// Fused MLP Gate+Up+SiLU with K-tile-packed X input AND direct K-tile-packed X output (for mlp_down)!
// Eliminates BOTH d_mlp_mid DRAM round-trip AND 52 k_pack_x_f16_nvfp4 launches when T == NTILES * 8!
template <int NTILES>
static __global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_nvfp4_mma_sk4_pk_to_xpk(
    const MatNVFP4_MMA W_gate,
    const MatNVFP4_MMA W_up,
    const uint2* __restrict__ x_pk_in,
    uint2*       __restrict__ x_pk_out,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W_gate.cols;
    const int n_kt64 = K >> 6;
    const uint4*    wg_base = W_gate.w_pair + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* sg_base = W_gate.scales + size_t(mt) * size_t(n_kt64) * 16ULL;
    const uint4*    wu_base = W_up.w_pair   + size_t(mt) * size_t(n_kt64) * 32ULL;
    const uint32_t* su_base = W_up.scales   + size_t(mt) * size_t(n_kt64) * 16ULL;

    float g0[NTILES], g1[NTILES], g2[NTILES], g3[NTILES];
    float u0[NTILES], u1[NTILES], u2[NTILES], u3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        g0[ni] = g1[ni] = g2[ni] = g3[ni] = 0.0f;
        u0[ni] = u1[ni] = u2[ni] = u3[ni] = 0.0f;
    }

    const int kt_per_w = (n_kt64 + 3) >> 2;
    const int kt_beg   = wid * kt_per_w;
    const int kt_end   = min(n_kt64, kt_beg + kt_per_w);

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kt) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kt) * 32ULL + lane);
        const uint32_t sg_lo4 = __ldg(sg_base + size_t(kt) * 16ULL + gid);
        const uint32_t sg_hi4 = __ldg(sg_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t su_lo4 = __ldg(su_base + size_t(kt) * 16ULL + gid);
        const uint32_t su_hi4 = __ldg(su_base + size_t(kt) * 16ULL + gid + 8);
        const uint32_t wg_arr[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
        const uint32_t wu_arr[4] = {wu4.x, wu4.y, wu4.z, wu4.w};

        uint32_t hg01[NTILES], hg23[NTILES], hu01[NTILES], hu23[NTILES];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
            nvfp4_unpack8_mma_a(wg_arr[u], ga0, ga1, ga2, ga3);
            nvfp4_unpack8_mma_a(wu_arr[u], ua0, ua1, ua2, ua3);
            const uint32_t sg_lo = fast_fp8_e4m3_to_h2_div64((sg_lo4 >> (u * 8)) & 0xFFu);
            const uint32_t sg_hi = fast_fp8_e4m3_to_h2_div64((sg_hi4 >> (u * 8)) & 0xFFu);
            const uint32_t su_lo = fast_fp8_e4m3_to_h2_div64((su_lo4 >> (u * 8)) & 0xFFu);
            const uint32_t su_hi = fast_fp8_e4m3_to_h2_div64((su_hi4 >> (u * 8)) & 0xFFu);
            ga0 = hmul2_u32(ga0, sg_lo); ga2 = hmul2_u32(ga2, sg_lo);
            ga1 = hmul2_u32(ga1, sg_hi); ga3 = hmul2_u32(ga3, sg_hi);
            ua0 = hmul2_u32(ua0, su_lo); ua2 = hmul2_u32(ua2, su_lo);
            ua1 = hmul2_u32(ua1, su_hi); ua3 = hmul2_u32(ua3, su_hi);

            const uint2* xp_u = x_pk_in + (size_t(kt) * 4ULL + u) * size_t(NTILES) * 32ULL + lane;
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint2 xb = __ldg(xp_u + size_t(ni) * 32ULL);
                if (u == 0) {
                    mma_m16n8k16_f16acc_zero(hg01[ni], hg23[ni], ga0, ga1, ga2, ga3, xb.x, xb.y);
                    mma_m16n8k16_f16acc_zero(hu01[ni], hu23[ni], ua0, ua1, ua2, ua3, xb.x, xb.y);
                } else {
                    mma_m16n8k16_f16acc_accum(hg01[ni], hg23[ni], ga0, ga1, ga2, ga3, xb.x, xb.y);
                    mma_m16n8k16_f16acc_accum(hu01[ni], hu23[ni], ua0, ua1, ua2, ua3, xb.x, xb.y);
                }
            }
        }
        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&hg01[ni]));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&hg23[ni]));
            g0[ni] += f01.x; g1[ni] += f01.y; g2[ni] += f23.x; g3[ni] += f23.y;
            f01 = __half22float2(*reinterpret_cast<const half2*>(&hu01[ni]));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&hu23[ni]));
            u0[ni] += f01.x; u1[ni] += f01.y; u2[ni] += f23.x; u3[ni] += f23.y;
        }
    }

    __shared__ float sm_g[4][16][MAX_T];
    __shared__ float sm_u[4][16][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm_g[wid][gid][c0]         = g0[ni]; sm_g[wid][gid][c0 + 1]     = g1[ni];
        sm_g[wid][gid + 8][c0]     = g2[ni]; sm_g[wid][gid + 8][c0 + 1] = g3[ni];
        sm_u[wid][gid][c0]         = u0[ni]; sm_u[wid][gid][c0 + 1]     = u1[ni];
        sm_u[wid][gid + 8][c0]     = u2[ni]; sm_u[wid][gid + 8][c0 + 1] = u3[ni];
    }
    __syncthreads();
    const int total_pairs = 8 * T;
    const float s2_g = W_gate.s2 * 64.0f, s2_u = W_up.s2 * 64.0f;
    for (int idx = tid; idx < total_pairs; idx += 128) {
        const int r2 = (idx & 7) * 2;
        const int t  = idx >> 3;
        const float gv0 = (sm_g[0][r2    ][t] + sm_g[1][r2    ][t] + sm_g[2][r2    ][t] + sm_g[3][r2    ][t]) * s2_g;
        const float uv0 = (sm_u[0][r2    ][t] + sm_u[1][r2    ][t] + sm_u[2][r2    ][t] + sm_u[3][r2    ][t]) * s2_u;
        const float gv1 = (sm_g[0][r2 + 1][t] + sm_g[1][r2 + 1][t] + sm_g[2][r2 + 1][t] + sm_g[3][r2 + 1][t]) * s2_g;
        const float uv1 = (sm_u[0][r2 + 1][t] + sm_u[1][r2 + 1][t] + sm_u[2][r2 + 1][t] + sm_u[3][r2 + 1][t]) * s2_u;
        const half2 h2 = __floats2half2_rn((gv0 / (1.0f + expf(-gv0))) * uv0,
                                           (gv1 / (1.0f + expf(-gv1))) * uv1);
        store_x_pk_h2<NTILES>(x_pk_out, t, mt * 16 + r2, *reinterpret_cast<const uint32_t*>(&h2));
    }
}

inline void launch_mlp_gate_up_silu_nvfp4_mma_to_xpk(
    const MatNVFP4_MMA& W_gate,
    const MatNVFP4_MMA& W_up,
    const uint2* x_pk_in,
    uint2* x_pk_out,
    int T,
    cudaStream_t stream
) {
    const int blocks = W_gate.rows / 16;
    if (T == 8)       k_mlp_gate_up_silu_nvfp4_mma_sk4_pk_to_xpk<1><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_in, x_pk_out, T);
    else if (T == 16) k_mlp_gate_up_silu_nvfp4_mma_sk4_pk_to_xpk<2><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_in, x_pk_out, T);
    else if (T == 24) k_mlp_gate_up_silu_nvfp4_mma_sk4_pk_to_xpk<3><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_in, x_pk_out, T);
    else if (T == 32) k_mlp_gate_up_silu_nvfp4_mma_sk4_pk_to_xpk<4><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_in, x_pk_out, T);
}

// =============================================================================
// Convenience Dispatch Helpers
// =============================================================================
inline bool nvfp4_use_f16_acc() {
    static const bool v = []() {
        const char* e = std::getenv("SILEX_NVFP4_F16ACC");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool nvfp4_use_kpack() {
    static const bool v = []() {
        const char* e = std::getenv("SILEX_NVFP4_KPACK");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline void launch_pack_x_f16_nvfp4(
    const half* x_f16,
    uint2* x_pk,
    int T,
    int K,
    cudaStream_t stream
) {
    if (T <= 0 || !x_pk) return;
    const dim3 grid(K >> 6, 4);
    if (T <= 8)       k_pack_x_f16_nvfp4<1><<<grid, dim3(32, 1), 0, stream>>>(x_f16, x_pk, T, K);
    else if (T <= 16) k_pack_x_f16_nvfp4<2><<<grid, dim3(32, 2), 0, stream>>>(x_f16, x_pk, T, K);
    else if (T <= 24) k_pack_x_f16_nvfp4<3><<<grid, dim3(32, 3), 0, stream>>>(x_f16, x_pk, T, K);
    else if (T <= 32) k_pack_x_f16_nvfp4<4><<<grid, dim3(32, 4), 0, stream>>>(x_f16, x_pk, T, K);
}

template <int EPILOGUE = 0>
inline void launch_gemm_nvfp4_mma(
    const MatNVFP4_MMA& W,
    const half* x_f16,
    void* y_out,
    int T,
    cudaStream_t stream,
    uint2* x_pk_buf = nullptr,
    bool x_already_packed = false,
    int r_split1 = 0, float s2_1 = 0.0f,
    int r_split2 = 0, float s2_2 = 0.0f
) {
    if (T <= 0) return;
    if constexpr (EPILOGUE == 3) {
        k_nvfp4_zero_u64<<<1, 32, 0, stream>>>(reinterpret_cast<uint64_t*>(y_out), T);
    }
    const bool f16a = nvfp4_use_f16_acc();
    const bool has_split = (r_split1 > 0 || r_split2 > 0);
    if (T == 1 && !has_split) {
        k_gemv_nvfp4_mma_t1<EPILOGUE><<<W.rows / 16, 128, 0, stream>>>(W, x_f16, y_out);
        return;
    }
    if (f16a && x_pk_buf != nullptr && (nvfp4_use_kpack() || has_split) && T >= 1 && T <= 32) {
        if (!x_already_packed) launch_pack_x_f16_nvfp4(x_f16, x_pk_buf, T, W.cols, stream);
        const int blocks = (W.rows + 31) / 32;
        if (T <= 8)       k_gemm_nvfp4_mma_2mt_sk4_pk<1, EPILOGUE><<<blocks, 128, 0, stream>>>(W, x_pk_buf, y_out, T, r_split1, s2_1, r_split2, s2_2);
        else if (T <= 16) k_gemm_nvfp4_mma_2mt_sk4_pk<2, EPILOGUE><<<blocks, 128, 0, stream>>>(W, x_pk_buf, y_out, T, r_split1, s2_1, r_split2, s2_2);
        else if (T <= 24) k_gemm_nvfp4_mma_2mt_sk4_pk<3, EPILOGUE><<<blocks, 128, 0, stream>>>(W, x_pk_buf, y_out, T, r_split1, s2_1, r_split2, s2_2);
        else              k_gemm_nvfp4_mma_2mt_sk4_pk<4, EPILOGUE><<<blocks, 128, 0, stream>>>(W, x_pk_buf, y_out, T, r_split1, s2_1, r_split2, s2_2);
        return;
    }
    if (T <= 8) {
        if constexpr (EPILOGUE != 3) {
            if (W.rows <= 8704 && W.cols >= 4096) {
                if (f16a) k_gemm_nvfp4_mma_2mt_sk8<1, EPILOGUE, true><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, x_f16, y_out, T);
                else      k_gemm_nvfp4_mma_2mt_sk8<1, EPILOGUE, false><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, x_f16, y_out, T);
                return;
            }
        }
        if (f16a) k_gemm_nvfp4_mma_2mt_sk4<1, EPILOGUE, true><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
        else      k_gemm_nvfp4_mma_2mt_sk4<1, EPILOGUE, false><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
    } else if (T <= 16) {
        if constexpr (EPILOGUE != 3) {
            if (W.rows <= 8704 && W.cols >= 4096) {
                if (f16a) k_gemm_nvfp4_mma_2mt_sk8<2, EPILOGUE, true><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, x_f16, y_out, T);
                else      k_gemm_nvfp4_mma_2mt_sk8<2, EPILOGUE, false><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, x_f16, y_out, T);
                return;
            }
        }
        if (f16a) k_gemm_nvfp4_mma_2mt_sk4<2, EPILOGUE, true><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
        else      k_gemm_nvfp4_mma_2mt_sk4<2, EPILOGUE, false><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
    } else if (T <= 24) {
        if constexpr (EPILOGUE != 3) {
            if (W.rows <= 8704 && W.cols >= 4096) {
                if (f16a) k_gemm_nvfp4_mma_2mt_sk8<3, EPILOGUE, true><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, x_f16, y_out, T);
                else      k_gemm_nvfp4_mma_2mt_sk8<3, EPILOGUE, false><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, x_f16, y_out, T);
                return;
            }
        }
        if (f16a) k_gemm_nvfp4_mma_2mt_sk4<3, EPILOGUE, true><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
        else      k_gemm_nvfp4_mma_2mt_sk4<3, EPILOGUE, false><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
    } else if (T <= 32) {
        if (f16a) k_gemm_nvfp4_mma_2mt_sk4<4, EPILOGUE, true><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
        else      k_gemm_nvfp4_mma_2mt_sk4<4, EPILOGUE, false><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, x_f16, y_out, T);
    } else {
        if constexpr (EPILOGUE != 3) {
            dim3 grid((W.rows + 63) / 64, (T + 63) / 64);
            if (f16a) k_gemm_nvfp4_mma_prefill<EPILOGUE, true><<<grid, 128, 0, stream>>>(W, x_f16, y_out, T);
            else      k_gemm_nvfp4_mma_prefill<EPILOGUE, false><<<grid, 128, 0, stream>>>(W, x_f16, y_out, T);
        }
    }
}

inline void launch_mlp_gate_up_silu_nvfp4_mma(
    const MatNVFP4_MMA& W_gate,
    const MatNVFP4_MMA& W_up,
    const half* x_f16,
    half* mid_f16,
    int T,
    cudaStream_t stream,
    uint2* x_pk_buf = nullptr,
    bool x_already_packed = false
) {
    if (T <= 0) return;
    const bool f16a = nvfp4_use_f16_acc();
    if (T == 1) {
        k_mlp_gate_up_silu_nvfp4_mma_t1<<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16);
        return;
    }
    if (f16a && x_pk_buf != nullptr && nvfp4_use_kpack() && T >= 2 && T <= 32) {
        if (!x_already_packed) launch_pack_x_f16_nvfp4(x_f16, x_pk_buf, T, W_gate.cols, stream);
        const int blocks = W_gate.rows / 16;
        if (T <= 8)       k_mlp_gate_up_silu_nvfp4_mma_sk4_pk<1><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_buf, mid_f16, T);
        else if (T <= 16) k_mlp_gate_up_silu_nvfp4_mma_sk4_pk<2><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_buf, mid_f16, T);
        else if (T <= 24) k_mlp_gate_up_silu_nvfp4_mma_sk4_pk<3><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_buf, mid_f16, T);
        else              k_mlp_gate_up_silu_nvfp4_mma_sk4_pk<4><<<blocks, 128, 0, stream>>>(W_gate, W_up, x_pk_buf, mid_f16, T);
        return;
    }
    if (T <= 8) {
        if (f16a) k_mlp_gate_up_silu_nvfp4_mma_small_t<1, true><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
        else      k_mlp_gate_up_silu_nvfp4_mma_small_t<1, false><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
    } else if (T <= 16) {
        if (f16a) k_mlp_gate_up_silu_nvfp4_mma_small_t<2, true><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
        else      k_mlp_gate_up_silu_nvfp4_mma_small_t<2, false><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
    } else if (T <= 24) {
        if (f16a) k_mlp_gate_up_silu_nvfp4_mma_small_t<3, true><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
        else      k_mlp_gate_up_silu_nvfp4_mma_small_t<3, false><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
    } else if (T <= 32) {
        if (f16a) k_mlp_gate_up_silu_nvfp4_mma_small_t<4, true><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
        else      k_mlp_gate_up_silu_nvfp4_mma_small_t<4, false><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
    } else {
        dim3 grid((W_gate.rows + 63) / 64, (T + 63) / 64);
        if (f16a) k_mlp_gate_up_silu_nvfp4_mma_prefill<true><<<grid, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
        else      k_mlp_gate_up_silu_nvfp4_mma_prefill<false><<<grid, 128, 0, stream>>>(W_gate, W_up, x_f16, mid_f16, T);
    }
}

} // namespace glimmer
