#pragma once

#include "../quant_host.hpp"
#include "../quant_nvfp4.cuh"
#include "glimmer_config.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace glimmer {

// =============================================================================
// SM86 Native U4xS8 INT8-Tensor-Core MMA Kernels (284 TOPS on RTX 3090!)
// =============================================================================
// Exploits Ampere's native `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`:
//   - 284 TOPS on GeForce RTX 3090 (4x FP32-acc FP16 MMA, 2x FP16-acc MMA!)
//   - Group size = 64 (= 2 consecutive K=32 MMAs accumulated in int32!)
//   - Weights stored as biased unsigned 4-bit u = clamp(round(w/s), -7, +7) + 8
//     so unpacking 4 weights -> u8x4 is a SINGLE `w & 0x0F0F0F0Fu` instruction!
//   - Activations dynamically quantized per-token-per-64 to s8 + half scale +
//     pre-multiplied bias8 = 8 * sum(x_i8[0..63]) so bias correction is 1 int32 sub!
//   - 0.53125 B/weight (6% SMALLER VRAM than NVFP4's 0.5625 B/weight!).
// =============================================================================

struct MatU4S8_MMA {
    const uint4* w_u4   = nullptr; // [rows/16, cols/64, 32] uint4 (512 B per 16x64 tile)
    const half*  scales = nullptr; // [rows/16, cols/64, 16] half  (32 B per 16x64 tile)
    float        s_out  = 1.0f;    // Optional output multiplier (1.0f or kOutputMult for lm_head)
    int          rows   = 0;       // N (multiple of 16)
    int          cols   = 0;       // K (multiple of 64)
};

struct ActI8_G64 {
    static constexpr int kMetaMaxT = 32;
    int8_t*  q     = nullptr; // [T, K]
    half*    sc    = nullptr; // [T, K/64]
    int32_t* bias8 = nullptr; // [T, K/64] (= 8 * sum_{k=0..63} q[k])
    float2*  meta  = nullptr; // [K/64, 32] packed (sc, float(bias8)) for T<=24 single-float4 __ldg!
};

inline size_t u4s8_mma_w_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 64ULL) * 32ULL * sizeof(uint4);
}

inline size_t u4s8_mma_s_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 64ULL) * 16ULL * sizeof(half);
}

inline bool u4s8_use_mse_clip() {
    static const bool v = []() {
        const char* e = std::getenv("SILEX_U4S8_MSE");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    return v;
}

// Fast 16-level symmetric 4-bit quantization for 64 weights into q in [-8..7] (u = q + 8 in [0..15])!
// When SILEX_U4S8_MSE=1, runs an exact 7-point MSE clip search to avoid single-outlier quantization crush.
inline void quantize_group64_mse_u4(const float vals[64], half& out_sc, uint8_t out_uq[64], bool allow_mse = true) {
    float vmin = 0.0f, vmax = 0.0f;
    for (int k = 0; k < 64; ++k) {
        vmin = std::min(vmin, vals[k]);
        vmax = std::max(vmax, vals[k]);
    }
    const float sc_raw = std::max(-vmin * (1.0f / 8.0f), vmax * (1.0f / 7.0f));
    if (sc_raw <= 0.0f) {
        out_sc = __float2half(0.0f);
        for (int k = 0; k < 64; ++k) out_uq[k] = 8;
        return;
    }
    float best_sc = sc_raw;
    if (allow_mse && u4s8_use_mse_clip()) {
        static constexpr float kMults[7] = {0.70f, 0.76f, 0.82f, 0.88f, 0.93f, 0.97f, 1.00f};
        float best_err = 1e30f;
        for (int mi = 0; mi < 7; ++mi) {
            const float sc_try = sc_raw * kMults[mi];
            const float inv_t  = 1.0f / sc_try;
            float err = 0.0f;
            for (int k = 0; k < 64; ++k) {
                int q = int(std::nearbyint(vals[k] * inv_t));
                q = std::max(-8, std::min(7, q));
                const float d = vals[k] - float(q) * sc_try;
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_sc = sc_try; }
        }
    }
    out_sc = __float2half(best_sc);
    const float sc_h = __half2float(out_sc);
    const float inv  = (sc_h > 0.0f) ? (1.0f / sc_h) : 0.0f;
    for (int k = 0; k < 64; ++k) {
        int q = int(std::nearbyint(vals[k] * inv));
        q = std::max(-8, std::min(7, q));
        out_uq[k] = uint8_t(q + 8); // [0..15], exact bias = 8
    }
}

inline void pack_tile16x64_u4_mma(const uint8_t uq[16][64], uint4* wp) {
    for (int lane = 0; lane < 32; ++lane) {
        const int gid  = lane >> 2;
        const int tid4 = lane & 3;
        auto pack4 = [&](int k_off) -> uint32_t {
            uint32_t out = 0;
            for (int b = 0; b < 4; ++b) {
                uint8_t lo = uq[gid][k_off + b];
                uint8_t hi = uq[gid + 8][k_off + b];
                out |= uint32_t(lo | (hi << 4)) << (b * 8);
            }
            return out;
        };
        wp[lane] = make_uint4(
            pack4(0  + tid4 * 4),
            pack4(16 + tid4 * 4),
            pack4(32 + tid4 * 4),
            pack4(48 + tid4 * 4)
        );
    }
}

// =============================================================================
// Host Repacker: ModelOpt NVFP4 slice -> MatU4S8_MMA (group_size = 64, parallel)
// =============================================================================
inline void pack_nvfp4_slice_to_u4s8_host(
    const uint8_t* w_u8_base,
    const uint8_t* sc_fp8_base,
    float s2,
    int full_K,
    size_t row_start,
    size_t n_rows,
    int col_start,
    int n_cols,
    uint4* dst_w_u4,
    half*  dst_scales,
    int n_threads = 8,
    bool allow_mse = true
) {
    const auto& fp8_lut = q4::fp8_e4m3_lut();
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };

    const size_t n_mt   = n_rows / 16ULL;
    const int    n_kg64 = n_cols / 64;
    const size_t row_bytes_u8 = size_t(full_K) / 2ULL;
    const size_t row_bytes_sc = size_t(full_K) / 16ULL;

    auto worker = [&](size_t mt0, size_t mt1) {
        float   vals[64];
        uint8_t uq0[16][64];
        for (size_t mt = mt0; mt < mt1; ++mt) {
            for (int kg = 0; kg < n_kg64; ++kg) {
                const int k0 = col_start + kg * 64;
                half* sc_out = dst_scales + (mt * size_t(n_kg64) + size_t(kg)) * 16ULL;
                half  sc_tmp[16];

                for (int r = 0; r < 16; ++r) {
                    const size_t gr = row_start + mt * 16ULL + size_t(r);
                    const uint8_t* rp = w_u8_base + gr * row_bytes_u8 + size_t(k0 / 2);
                    const uint8_t* sp = sc_fp8_base + gr * row_bytes_sc + size_t(k0 / 16);

                    for (int g = 0; g < 4; ++g) {
                        const float gs = fp8_lut[sp[g]] * s2;
                        const uint8_t* gp = rp + g * 8;
                        for (int j = 0; j < 8; ++j) {
                            uint8_t b = gp[j];
                            vals[g * 16 + j * 2 + 0] = kE2M1[b & 0xFu] * gs;
                            vals[g * 16 + j * 2 + 1] = kE2M1[b >> 4]   * gs;
                        }
                    }
                    quantize_group64_mse_u4(vals, sc_tmp[r], uq0[r], allow_mse);
                }
                // Interleave (r, r+8) into contiguous half2 pairs for single-__ldg 32-bit scale loads!
                for (int r = 0; r < 8; ++r) {
                    sc_out[r * 2 + 0] = sc_tmp[r];
                    sc_out[r * 2 + 1] = sc_tmp[r + 8];
                }

                pack_tile16x64_u4_mma(uq0, dst_w_u4 + (mt * size_t(n_kg64) + size_t(kg)) * 32ULL);
            }
        }
    };

    if (n_threads <= 1 || n_mt < 16) {
        worker(0, n_mt);
    } else {
        std::vector<std::thread> ths;
        int nt = std::min<int>(n_threads, int(n_mt));
        ths.reserve(size_t(nt));
        for (int i = 0; i < nt; ++i) {
            size_t a = (n_mt * size_t(i)) / size_t(nt);
            size_t b = (n_mt * size_t(i + 1)) / size_t(nt);
            ths.emplace_back(worker, a, b);
        }
        for (auto& th : ths) th.join();
    }
}

// Host Packer: Dense FP32 [n_rows, n_cols] -> MatU4S8_MMA (for DFlash-2 conv_kp / selector projections)
inline void pack_f32_to_u4s8_host(
    const float* src_f32,
    size_t n_rows,
    int n_cols,
    uint4* dst_w_u4,
    half*  dst_scales,
    int n_threads = 8
) {
    const size_t n_mt   = n_rows / 16ULL;
    const int    n_kg64 = n_cols / 64;

    auto worker = [&](size_t mt0, size_t mt1) {
        uint8_t uq[16][64];
        for (size_t mt = mt0; mt < mt1; ++mt) {
            for (int kg = 0; kg < n_kg64; ++kg) {
                half* sc_out = dst_scales + (mt * size_t(n_kg64) + size_t(kg)) * 16ULL;
                half  sc_tmp[16];
                for (int r = 0; r < 16; ++r) {
                    const float* row = src_f32 + (mt * 16ULL + size_t(r)) * size_t(n_cols) + size_t(kg) * 64ULL;
                    quantize_group64_mse_u4(row, sc_tmp[r], uq[r]);
                }
                for (int r = 0; r < 8; ++r) {
                    sc_out[r * 2 + 0] = sc_tmp[r];
                    sc_out[r * 2 + 1] = sc_tmp[r + 8];
                }
                pack_tile16x64_u4_mma(uq, dst_w_u4 + (mt * size_t(n_kg64) + size_t(kg)) * 32ULL);
            }
        }
    };

    if (n_threads <= 1 || n_mt < 16) {
        worker(0, n_mt);
    } else {
        std::vector<std::thread> ths;
        int nt = std::min<int>(n_threads, int(n_mt));
        ths.reserve(size_t(nt));
        for (int i = 0; i < nt; ++i) {
            size_t a = (n_mt * size_t(i)) / size_t(nt);
            size_t b = (n_mt * size_t(i + 1)) / size_t(nt);
            ths.emplace_back(worker, a, b);
        }
        for (auto& th : ths) th.join();
    }
}

// =============================================================================
// Device Primitives: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32
// =============================================================================
__device__ __forceinline__ void mma_m16n8k32_u8s8_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
}

__device__ __forceinline__ void mma_m16n8k32_u8s8_acc(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// =============================================================================
// Ultra-Fast Dynamic Activation Quantizer: FP16 [T, K] -> ActI8_G64 (group=64)
// =============================================================================
// Launch: grid = dim3((K / 64 + 7) / 8, T), block = 256 (8 warps = 8 groups of 64!)
static __global__ void k_quant_f16_to_i8_g64(
    const half* __restrict__ x_f16,
    ActI8_G64   act,
    int K
) {
    const int n_kg64 = K >> 6;
    const int wid    = threadIdx.x >> 5; // 0..7
    const int lane   = threadIdx.x & 31; // 0..31 (2 elems/lane = 64 elems/warp!)
    const int kg     = blockIdx.x * 8 + wid;
    const int t      = blockIdx.y;
    if (kg >= n_kg64) return;

    const half2 h2 = __ldg(reinterpret_cast<const half2*>(x_f16 + size_t(t) * size_t(K) + size_t(kg) * 64ULL + lane * 2));
    const float2 fv = __half22float2(h2);
    float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const float sc  = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(fv.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(fv.y * inv)));

    int8_t* qdst = act.q + size_t(t) * size_t(K) + size_t(kg) * 64ULL;
    // Coalesced 2-byte write (int16)
    uint16_t pack2 = uint16_t(q0 & 0xFF) | (uint16_t(q1 & 0xFF) << 8);
    reinterpret_cast<uint16_t*>(qdst)[lane] = pack2;

    int sum = q0 + q1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) {
        const size_t gidx = size_t(t) * size_t(n_kg64) + size_t(kg);
        const half sc_h   = __float2half(sc);
        act.sc[gidx]      = sc_h;
        act.bias8[gidx]   = sum * 8;
        if (act.meta && t < ActI8_G64::kMetaMaxT) {
            act.meta[size_t(kg) * ActI8_G64::kMetaMaxT + size_t(t)] = make_float2(__half2float(sc_h), float(sum * 8));
        }
    }
}

inline void quantize_f16_to_i8_g64(const half* x_f16, ActI8_G64 act, int T, int K, cudaStream_t stream) {
    const int n_kg64 = K >> 6;
    k_quant_f16_to_i8_g64<<<dim3((n_kg64 + 7) / 8, T), 256, 0, stream>>>(x_f16, act, K);
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(val), off);
        uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(val >> 32), off);
        uint64_t o  = (uint64_t(hi) << 32) | uint64_t(lo);
        if (o > val) val = o;
    }
    return val;
}

static __global__ void k_u4s8_zero_u64(uint64_t* __restrict__ dst, int n) {
    int i = threadIdx.x;
    if (i < n) dst[i] = 0ULL;
}

// =============================================================================
// Kernel 1a: T = 1 Lean 4-Way Split-K U4xS8 INT8-TC GEMV
// =============================================================================
// Launch: grid = N / 16, block = 128
template <int EPILOGUE = 0>
__global__ __launch_bounds__(128, 6) void k_gemv_u4s8_mma_t1(
    const MatU4S8_MMA W,
    const ActI8_G64   X,
    void* __restrict__ y_out
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W.cols;
    const int n_kg64 = K >> 6;
    const uint4* w_base = W.w_u4 + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* s_base = reinterpret_cast<const half2*>(W.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;

    float acc0 = 0.0f, acc2 = 0.0f;
    const int kg_per_w = (n_kg64 + 3) >> 2;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
        const uint4 w4 = __ldcs(w_base + size_t(kg) * 32ULL + lane);
        const float2 sw = __half22float2(__ldg(s_base + size_t(kg) * 8ULL + gid));
        const float s_lo = sw.x, s_hi = sw.y;

        const uint32_t a0_0 = w4.x & 0x0F0F0F0Fu;
        const uint32_t a1_0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t a2_0 = w4.y & 0x0F0F0F0Fu;
        const uint32_t a3_0 = (w4.y >> 4) & 0x0F0F0F0Fu;

        const uint32_t a0_1 = w4.z & 0x0F0F0F0Fu;
        const uint32_t a1_1 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t a2_1 = w4.w & 0x0F0F0F0Fu;
        const uint32_t a3_1 = (w4.w >> 4) & 0x0F0F0F0Fu;

        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (gid == 0) {
            const int8_t* xp = X.q + size_t(kg) * 64ULL + tid4 * 4;
            b0_0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 0));
            b1_0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 16));
            b0_1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 32));
            b1_1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 48));
        }
        int32_t c0, c1, c2, c3;
        mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);

        if (tid4 == 0) {
            float xsc, b8f;
            if (X.meta) {
                const float2 xm = __ldg(X.meta + size_t(kg) * ActI8_G64::kMetaMaxT);
                xsc = xm.x; b8f = xm.y;
            } else {
                xsc = __half2float(__ldg(X.sc + kg));
                b8f = float(__ldg(X.bias8 + kg));
            }
            acc0 = fmaf(float(c0) - b8f, s_lo * xsc, acc0);
            acc2 = fmaf(float(c2) - b8f, s_hi * xsc, acc2);
        }
    }

    __shared__ float sm[4][16];
    if (tid4 == 0) {
        sm[wid][gid]     = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();

    if constexpr (EPILOGUE == 3) {
        if (wid == 0) {
            uint64_t my_k = 0ULL;
            if (lane < 16) {
                float v = (sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane]) * W.s_out;
                const uint32_t row = uint32_t(mt * 16 + lane);
                my_k = (uint64_t(f32_to_ordered_u32(v)) << 32) | uint64_t(0xFFFFFFFFu - row);
            }
            my_k = warp_max_u64(my_k);
            if (lane == 0) {
                unsigned long long* dst = reinterpret_cast<unsigned long long*>(y_out);
                unsigned long long cur;
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(dst));
                if (my_k > cur) atomicMax(dst, static_cast<unsigned long long>(my_k));
            }
        }
    } else if (tid < 16) {
        float v = (sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid]) * W.s_out;
        const int out_idx = mt * 16 + tid;
        if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
        else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
        else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
    }
}

// =============================================================================
// Kernel 1b: T = 2..16 Zero-Sync 2-M-Tile 4-Way Split-K U4xS8 INT8-TC GEMM!
// =============================================================================
// 284 TOPS INT8 Tensor Cores + 1-cycle u4 unpack + 1 scale FMA per K=64!
// Launch: grid = (N + 31) / 32, block = 128
template <int NTILES, int EPILOGUE = 0>
__global__ __launch_bounds__(128, 4) void k_gemm_u4s8_mma_2mt_sk4(
    const MatU4S8_MMA W,
    const ActI8_G64   X,
    void* __restrict__ y_out,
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
    const int n_kg64 = K >> 6;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4* w0_base = W.w_u4 + size_t(mt0) * size_t(n_kg64) * 32ULL;
    const half2* s0_base = reinterpret_cast<const half2*>(W.scales) + size_t(mt0) * size_t(n_kg64) * 8ULL;
    const uint4* w1_base = has_m1 ? (w0_base + size_t(n_kg64) * 32ULL) : w0_base;
    const half2* s1_base = has_m1 ? (s0_base + size_t(n_kg64) * 8ULL)  : s0_base;

    // Hoist per-token X.q pointers (for B-operand, indexed by gid)
    const int8_t* xq_ptr[NTILES];
    bool          xq_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        xq_ok[ni]  = (tok < T);
        xq_ptr[ni] = xq_ok[ni] ? (X.q + size_t(tok) * size_t(K) + tid4 * 4) : X.q;
    }

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b_0[NTILES], b_1[NTILES], b_2[NTILES], b_3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b_0[ni] = b_1[ni] = b_2[ni] = b_3[ni] = 0.0f;
    }

    const int kg_per_w = (n_kg64 + 3) >> 2;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
        const uint4 w4_0 = __ldcs(w0_base + size_t(kg) * 32ULL + lane);
        const uint4 w4_1 = has_m1 ? __ldcs(w1_base + size_t(kg) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const float2 s0  = __half22float2(__ldg(s0_base + size_t(kg) * 8ULL + gid));
        const float2 s1  = has_m1 ? __half22float2(__ldg(s1_base + size_t(kg) * 8ULL + gid)) : make_float2(0.0f, 0.0f);

        const uint32_t p0_0 = w4_0.x & 0x0F0F0F0Fu, p1_0 = (w4_0.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t p2_0 = w4_0.y & 0x0F0F0F0Fu, p3_0 = (w4_0.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t p0_1 = w4_0.z & 0x0F0F0F0Fu, p1_1 = (w4_0.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t p2_1 = w4_0.w & 0x0F0F0F0Fu, p3_1 = (w4_0.w >> 4) & 0x0F0F0F0Fu;

        const uint32_t q0_0 = w4_1.x & 0x0F0F0F0Fu, q1_0 = (w4_1.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t q2_0 = w4_1.y & 0x0F0F0F0Fu, q3_0 = (w4_1.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t q0_1 = w4_1.z & 0x0F0F0F0Fu, q1_1 = (w4_1.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t q2_1 = w4_1.w & 0x0F0F0F0Fu, q3_1 = (w4_1.w >> 4) & 0x0F0F0F0Fu;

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
            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb0_0, xb1_0);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb0_1, xb1_1);
            a0[ni] = fmaf(float(c0) - b80, s0.x * xs0, a0[ni]);
            a1[ni] = fmaf(float(c1) - b81, s0.x * xs1, a1[ni]);
            a2[ni] = fmaf(float(c2) - b80, s0.y * xs0, a2[ni]);
            a3[ni] = fmaf(float(c3) - b81, s0.y * xs1, a3[ni]);

            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb0_0, xb1_0);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb0_1, xb1_1);
            b_0[ni] = fmaf(float(c0) - b80, s1.x * xs0, b_0[ni]);
            b_1[ni] = fmaf(float(c1) - b81, s1.x * xs1, b_1[ni]);
            b_2[ni] = fmaf(float(c2) - b80, s1.y * xs0, b_2[ni]);
            b_3[ni] = fmaf(float(c3) - b81, s1.y * xs1, b_3[ni]);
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

    const float so = W.s_out;
    if constexpr (EPILOGUE == 3) {
        const int row = mt0 * 16 + lane;
        const bool ok_r = (row < N);
        for (int t = wid; t < T; t += 4) {
            uint64_t my_k = 0ULL;
            if (ok_r) {
                float v = (sm[0][lane][t] + sm[1][lane][t] + sm[2][lane][t] + sm[3][lane][t]) * so;
                my_k = (uint64_t(f32_to_ordered_u32(v)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(row));
            }
            my_k = warp_max_u64(my_k);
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
                float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]) * so;
                const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
                if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
                else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
                else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
            }
        }
    }
}

// =============================================================================
// Kernel 2a: T = 1 Fused MLP Gate + Up + SiLU (U4xS8 INT8-TC -> FP16)
// =============================================================================
static __global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_u4s8_mma_t1(
    const MatU4S8_MMA W_gate,
    const MatU4S8_MMA W_up,
    const ActI8_G64   X,
    half* __restrict__ mid_f16
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int K      = W_gate.cols;
    const int n_kg64 = K >> 6;
    const uint4* wg_base = W_gate.w_u4 + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* sg_base = reinterpret_cast<const half2*>(W_gate.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;
    const uint4* wu_base = W_up.w_u4   + size_t(mt) * size_t(n_kg64) * 32ULL;
    const half2* su_base = reinterpret_cast<const half2*>(W_up.scales)   + size_t(mt) * size_t(n_kg64) * 8ULL;

    float g0 = 0.0f, g2 = 0.0f, u0 = 0.0f, u2 = 0.0f;
    const int kg_per_w = (n_kg64 + 3) >> 2;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
        const uint4 wg4 = __ldcs(wg_base + size_t(kg) * 32ULL + lane);
        const uint4 wu4 = __ldcs(wu_base + size_t(kg) * 32ULL + lane);
        const float2 sg = __half22float2(__ldg(sg_base + size_t(kg) * 8ULL + gid));
        const float2 su = __half22float2(__ldg(su_base + size_t(kg) * 8ULL + gid));

        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (gid == 0) {
            const int8_t* xp = X.q + size_t(kg) * 64ULL + tid4 * 4;
            b0_0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 0));
            b1_0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 16));
            b0_1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 32));
            b1_1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 48));
        }

        const float2 xm = (tid4 == 0) ? __ldg(X.meta + size_t(kg) * ActI8_G64::kMetaMaxT) : make_float2(0.0f, 0.0f);
        int32_t c0, c1, c2, c3;
        mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, wg4.x & 0x0F0F0F0Fu, (wg4.x >> 4) & 0x0F0F0F0Fu,
                               wg4.y & 0x0F0F0F0Fu, (wg4.y >> 4) & 0x0F0F0F0Fu, b0_0, b1_0);
        mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, wg4.z & 0x0F0F0F0Fu, (wg4.z >> 4) & 0x0F0F0F0Fu,
                               wg4.w & 0x0F0F0F0Fu, (wg4.w >> 4) & 0x0F0F0F0Fu, b0_1, b1_1);
        if (tid4 == 0) {
            g0 = fmaf(float(c0) - xm.y, sg.x * xm.x, g0);
            g2 = fmaf(float(c2) - xm.y, sg.y * xm.x, g2);
        }

        mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, wu4.x & 0x0F0F0F0Fu, (wu4.x >> 4) & 0x0F0F0F0Fu,
                               wu4.y & 0x0F0F0F0Fu, (wu4.y >> 4) & 0x0F0F0F0Fu, b0_0, b1_0);
        mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, wu4.z & 0x0F0F0F0Fu, (wu4.z >> 4) & 0x0F0F0F0Fu,
                               wu4.w & 0x0F0F0F0Fu, (wu4.w >> 4) & 0x0F0F0F0Fu, b0_1, b1_1);
        if (tid4 == 0) {
            u0 = fmaf(float(c0) - xm.y, su.x * xm.x, u0);
            u2 = fmaf(float(c2) - xm.y, su.y * xm.x, u2);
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
        float gv = (sm_g[0][tid] + sm_g[1][tid] + sm_g[2][tid] + sm_g[3][tid]) * W_gate.s_out;
        float uv = (sm_u[0][tid] + sm_u[1][tid] + sm_u[2][tid] + sm_u[3][tid]) * W_up.s_out;
        mid_f16[mt * 16 + tid] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// =============================================================================
// Kernel 2b: T = 2..16 Fused MLP Gate + Up + SiLU (U4xS8 INT8-TC -> FP16)
// =============================================================================
template <int NTILES>
__global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_u4s8_mma_small_t(
    const MatU4S8_MMA W_gate,
    const MatU4S8_MMA W_up,
    const ActI8_G64   X,
    half* __restrict__ mid_f16,
    int T
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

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

    const int kg_per_w = (n_kg64 + 3) >> 2;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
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
    const float so_g = W_gate.s_out;
    const float so_u = W_up.s_out;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 15;
        const int t = idx >> 4;
        float gv = (sm_g[0][r][t] + sm_g[1][r][t] + sm_g[2][r][t] + sm_g[3][r][t]) * so_g;
        float uv = (sm_u[0][r][t] + sm_u[1][r][t] + sm_u[2][r][t] + sm_u[3][r][t]) * so_u;
        mid_f16[size_t(t) * size_t(N) + size_t(mt * 16 + r)] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// =============================================================================
// Kernel 1c / 2c: 8-Way Split-K Variants for High-Occupancy TP=2 Shapes!
// (N <= 10240, K = 6656 = 104 groups = 13 groups/warp exact; +9% BW on TP=2 MLP GU!)
// =============================================================================
template <int NTILES, int EPILOGUE = 0>
__global__ __launch_bounds__(256, 2) void k_gemm_u4s8_mma_2mt_sk8(
    const MatU4S8_MMA W,
    const ActI8_G64   X,
    void* __restrict__ y_out,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int N      = W.rows;
    const int K      = W.cols;
    const int n_kg64 = K >> 6;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4* w0_base = W.w_u4 + size_t(mt0) * size_t(n_kg64) * 32ULL;
    const half2* s0_base = reinterpret_cast<const half2*>(W.scales) + size_t(mt0) * size_t(n_kg64) * 8ULL;
    const uint4* w1_base = has_m1 ? (w0_base + size_t(n_kg64) * 32ULL) : w0_base;
    const half2* s1_base = has_m1 ? (s0_base + size_t(n_kg64) * 8ULL)  : s0_base;

    const int8_t* xq_ptr[NTILES];
    bool          xq_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        xq_ok[ni]  = (tok < T);
        xq_ptr[ni] = xq_ok[ni] ? (X.q + size_t(tok) * size_t(K) + tid4 * 4) : X.q;
    }

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b_0[NTILES], b_1[NTILES], b_2[NTILES], b_3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b_0[ni] = b_1[ni] = b_2[ni] = b_3[ni] = 0.0f;
    }

    const int kg_per_w = (n_kg64 + 7) >> 3;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
        const uint4 w4_0 = __ldcs(w0_base + size_t(kg) * 32ULL + lane);
        const uint4 w4_1 = has_m1 ? __ldcs(w1_base + size_t(kg) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const float2 s0  = __half22float2(__ldg(s0_base + size_t(kg) * 8ULL + gid));
        const float2 s1  = has_m1 ? __half22float2(__ldg(s1_base + size_t(kg) * 8ULL + gid)) : make_float2(0.0f, 0.0f);

        const uint32_t p0_0 = w4_0.x & 0x0F0F0F0Fu, p1_0 = (w4_0.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t p2_0 = w4_0.y & 0x0F0F0F0Fu, p3_0 = (w4_0.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t p0_1 = w4_0.z & 0x0F0F0F0Fu, p1_1 = (w4_0.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t p2_1 = w4_0.w & 0x0F0F0F0Fu, p3_1 = (w4_0.w >> 4) & 0x0F0F0F0Fu;

        const uint32_t q0_0 = w4_1.x & 0x0F0F0F0Fu, q1_0 = (w4_1.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t q2_0 = w4_1.y & 0x0F0F0F0Fu, q3_0 = (w4_1.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t q0_1 = w4_1.z & 0x0F0F0F0Fu, q1_1 = (w4_1.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t q2_1 = w4_1.w & 0x0F0F0F0Fu, q3_1 = (w4_1.w >> 4) & 0x0F0F0F0Fu;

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
            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb0_0, xb1_0);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb0_1, xb1_1);
            a0[ni] = fmaf(float(c0) - b80, s0.x * xs0, a0[ni]);
            a1[ni] = fmaf(float(c1) - b81, s0.x * xs1, a1[ni]);
            a2[ni] = fmaf(float(c2) - b80, s0.y * xs0, a2[ni]);
            a3[ni] = fmaf(float(c3) - b81, s0.y * xs1, a3[ni]);

            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb0_0, xb1_0);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb0_1, xb1_1);
            b_0[ni] = fmaf(float(c0) - b80, s1.x * xs0, b_0[ni]);
            b_1[ni] = fmaf(float(c1) - b81, s1.x * xs1, b_1[ni]);
            b_2[ni] = fmaf(float(c2) - b80, s1.y * xs0, b_2[ni]);
            b_3[ni] = fmaf(float(c3) - b81, s1.y * xs1, b_3[ni]);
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

    const float so = W.s_out;
    const int total_out = 32 * T;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r = idx & 31;
        const int t = idx >> 5;
        const int row = mt0 * 16 + r;
        if (row < N) {
            float v = ((sm[0][r][t] + sm[1][r][t]) + (sm[2][r][t] + sm[3][r][t])
                     + (sm[4][r][t] + sm[5][r][t]) + (sm[6][r][t] + sm[7][r][t])) * so;
            const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
            if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
            else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
            else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
        }
    }
}

template <int NTILES>
__global__ __launch_bounds__(256, 2) void k_mlp_gate_up_silu_u4s8_mma_sk8(
    const MatU4S8_MMA W_gate,
    const MatU4S8_MMA W_up,
    const ActI8_G64   X,
    half* __restrict__ mid_f16,
    int T
) {
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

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

    const int kg_per_w = (n_kg64 + 7) >> 3;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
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

    __shared__ float sm_g[8][16][NTILES * 8];
    __shared__ float sm_u[8][16][NTILES * 8];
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
    const float so_g = W_gate.s_out;
    const float so_u = W_up.s_out;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r = idx & 15;
        const int t = idx >> 4;
        float gv = ((sm_g[0][r][t] + sm_g[1][r][t]) + (sm_g[2][r][t] + sm_g[3][r][t])
                  + (sm_g[4][r][t] + sm_g[5][r][t]) + (sm_g[6][r][t] + sm_g[7][r][t])) * so_g;
        float uv = ((sm_u[0][r][t] + sm_u[1][r][t]) + (sm_u[2][r][t] + sm_u[3][r][t])
                  + (sm_u[4][r][t] + sm_u[5][r][t]) + (sm_u[6][r][t] + sm_u[7][r][t])) * so_u;
        mid_f16[size_t(t) * size_t(N) + size_t(mt * 16 + r)] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// =============================================================================
// Kernel 3: L2-Swizzled 64x64 CTA Prefill U4xS8 INT8-TC GEMM (T >= 17, 284 TOPS!)
// =============================================================================
template <int EPILOGUE = 0>
__global__ __launch_bounds__(128, 3) void k_gemm_u4s8_mma_prefill(
    const MatU4S8_MMA W,
    const ActI8_G64   X,
    void* __restrict__ y_out,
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

    // 64 tokens x 64 int8 = 4 KB shared memory (+ 64 half sc + 64 int32 bias8)
    __shared__ __align__(16) int8_t  s_Xq[64][80];
    __shared__ float   s_Xsc[64];
    __shared__ int32_t s_Xb8[64];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int wm_mt = (wid >> 1) * 2;
    const int wn_nt = (wid & 1)  * 4;
    const int mt0   = m_blk * 4 + wm_mt;
    const int tok0  = n_blk * 64;

    const int K      = W.cols;
    const int N      = W.rows;
    const int n_kg64 = K >> 6;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    // 128 threads load 64x64 bytes = 256 int4s -> 2 int4 per thread!
    const int x_chunk = tid & 3;  // 0..3 (each chunk = 16 bytes)
    const int x_r0    = tid >> 2; // 0..31 (step by 32 -> 2 rows/thread)

    for (int kg = 0; kg < n_kg64; ++kg) {
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = x_r0 + rr * 32;
            const int g_tok = tok0 + r;
            int4 v = make_int4(0, 0, 0, 0);
            if (g_tok < T) {
                v = __ldg(reinterpret_cast<const int4*>(X.q + size_t(g_tok) * size_t(K) + size_t(kg) * 64ULL + x_chunk * 16));
            }
            *reinterpret_cast<int4*>(&s_Xq[r][x_chunk * 16]) = v;
        }
        if (tid < 64) {
            const int g_tok = tok0 + tid;
            s_Xsc[tid] = (g_tok < T) ? __half2float(__ldg(X.sc + size_t(g_tok) * size_t(n_kg64) + kg)) : 0.0f;
            s_Xb8[tid] = (g_tok < T) ? __ldg(X.bias8 + size_t(g_tok) * size_t(n_kg64) + kg) : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mt = mt0 + mi;
            if (mt * 16 >= N) continue;
            const uint4 w4 = __ldcs(W.w_u4 + (size_t(mt) * size_t(n_kg64) + size_t(kg)) * 32ULL + lane);
            const float2 sw = __half22float2(__ldg(
                reinterpret_cast<const half2*>(W.scales) + (size_t(mt) * size_t(n_kg64) + size_t(kg)) * 8ULL + gid));
            const float s_lo = sw.x, s_hi = sw.y;

            const uint32_t a0_0 = w4.x & 0x0F0F0F0Fu, a1_0 = (w4.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a2_0 = w4.y & 0x0F0F0F0Fu, a3_0 = (w4.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t a0_1 = w4.z & 0x0F0F0F0Fu, a1_1 = (w4.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t a2_1 = w4.w & 0x0F0F0F0Fu, a3_1 = (w4.w >> 4) & 0x0F0F0F0Fu;

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int sr = (wn_nt + ni) * 8 + gid;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][0  + tid4 * 4]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][16 + tid4 * 4]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][32 + tid4 * 4]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][48 + tid4 * 4]);

                int32_t c0, c1, c2, c3;
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);

                const int ct0 = (wn_nt + ni) * 8 + tid4 * 2;
                const float   xs0 = s_Xsc[ct0],     xs1 = s_Xsc[ct0 + 1];
                const int32_t b80 = s_Xb8[ct0],     b81 = s_Xb8[ct0 + 1];
                acc[mi][ni][0] = fmaf(float(c0 - b80), s_lo * xs0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(float(c1 - b81), s_lo * xs1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(float(c2 - b80), s_hi * xs0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(float(c3 - b81), s_hi * xs1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    const float so = W.s_out;
    auto store = [&](int tok, int row, float v) {
        if (tok < T && row < N) {
            float val = v * so;
            const size_t idx = size_t(tok) * size_t(N) + size_t(row);
            if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[idx] = val;
            else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[idx] = 20.0f * tanhf(val * 0.05f);
            else reinterpret_cast<half*>(y_out)[idx] = __float2half(val);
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
            store(t_lo, r_lo, acc[mi][ni][0]);
            store(t_hi, r_lo, acc[mi][ni][1]);
            store(t_lo, r_hi, acc[mi][ni][2]);
            store(t_hi, r_hi, acc[mi][ni][3]);
        }
    }
}

// =============================================================================
// Kernel 4: L2-Swizzled 64x64 CTA Prefill Fused MLP Gate+Up+SiLU (U4xS8 INT8-TC)
// =============================================================================
static __global__ __launch_bounds__(128, 3) void k_mlp_gate_up_silu_u4s8_mma_prefill(
    const MatU4S8_MMA W_gate,
    const MatU4S8_MMA W_up,
    const ActI8_G64   X,
    half* __restrict__ mid_f16,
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

    __shared__ __align__(16) int8_t  s_Xq[64][80];
    __shared__ float   s_Xsc[64];
    __shared__ int32_t s_Xb8[64];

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
    const int n_kg64 = K >> 6;

    float acc_g[2][4][4], acc_u[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc_g[mi][ni][e] = acc_u[mi][ni][e] = 0.0f;

    const int x_chunk = tid & 3;
    const int x_r0    = tid >> 2;

    for (int kg = 0; kg < n_kg64; ++kg) {
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = x_r0 + rr * 32;
            const int g_tok = tok0 + r;
            int4 v = make_int4(0, 0, 0, 0);
            if (g_tok < T) {
                v = __ldg(reinterpret_cast<const int4*>(X.q + size_t(g_tok) * size_t(K) + size_t(kg) * 64ULL + x_chunk * 16));
            }
            *reinterpret_cast<int4*>(&s_Xq[r][x_chunk * 16]) = v;
        }
        if (tid < 64) {
            const int g_tok = tok0 + tid;
            s_Xsc[tid] = (g_tok < T) ? __half2float(__ldg(X.sc + size_t(g_tok) * size_t(n_kg64) + kg)) : 0.0f;
            s_Xb8[tid] = (g_tok < T) ? __ldg(X.bias8 + size_t(g_tok) * size_t(n_kg64) + kg) : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mt = mt0 + mi;
            if (mt * 16 >= N) continue;
            const size_t widx = (size_t(mt) * size_t(n_kg64) + size_t(kg)) * 32ULL + lane;
            const size_t sidx = (size_t(mt) * size_t(n_kg64) + size_t(kg)) * 8ULL + gid;
            const uint4 wg4 = __ldcs(W_gate.w_u4 + widx);
            const uint4 wu4 = __ldcs(W_up.w_u4   + widx);
            const float2 sg = __half22float2(__ldg(reinterpret_cast<const half2*>(W_gate.scales) + sidx));
            const float2 su = __half22float2(__ldg(reinterpret_cast<const half2*>(W_up.scales)   + sidx));
            const float sg_lo = sg.x, sg_hi = sg.y;
            const float su_lo = su.x, su_hi = su.y;

            const uint32_t ga0_0 = wg4.x & 0x0F0F0F0Fu, ga1_0 = (wg4.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t ga2_0 = wg4.y & 0x0F0F0F0Fu, ga3_0 = (wg4.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t ga0_1 = wg4.z & 0x0F0F0F0Fu, ga1_1 = (wg4.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t ga2_1 = wg4.w & 0x0F0F0F0Fu, ga3_1 = (wg4.w >> 4) & 0x0F0F0F0Fu;

            const uint32_t ua0_0 = wu4.x & 0x0F0F0F0Fu, ua1_0 = (wu4.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t ua2_0 = wu4.y & 0x0F0F0F0Fu, ua3_0 = (wu4.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t ua0_1 = wu4.z & 0x0F0F0F0Fu, ua1_1 = (wu4.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t ua2_1 = wu4.w & 0x0F0F0F0Fu, ua3_1 = (wu4.w >> 4) & 0x0F0F0F0Fu;

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int sr = (wn_nt + ni) * 8 + gid;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][0  + tid4 * 4]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][16 + tid4 * 4]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][32 + tid4 * 4]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][48 + tid4 * 4]);

                const int ct0 = (wn_nt + ni) * 8 + tid4 * 2;
                const float   xs0 = s_Xsc[ct0], xs1 = s_Xsc[ct0 + 1];
                const int32_t b80 = s_Xb8[ct0], b81 = s_Xb8[ct0 + 1];

                int32_t c0, c1, c2, c3;
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ga0_0, ga1_0, ga2_0, ga3_0, b0_0, b1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ga0_1, ga1_1, ga2_1, ga3_1, b0_1, b1_1);
                acc_g[mi][ni][0] = fmaf(float(c0 - b80), sg_lo * xs0, acc_g[mi][ni][0]);
                acc_g[mi][ni][1] = fmaf(float(c1 - b81), sg_lo * xs1, acc_g[mi][ni][1]);
                acc_g[mi][ni][2] = fmaf(float(c2 - b80), sg_hi * xs0, acc_g[mi][ni][2]);
                acc_g[mi][ni][3] = fmaf(float(c3 - b81), sg_hi * xs1, acc_g[mi][ni][3]);

                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, ua0_0, ua1_0, ua2_0, ua3_0, b0_0, b1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, ua0_1, ua1_1, ua2_1, ua3_1, b0_1, b1_1);
                acc_u[mi][ni][0] = fmaf(float(c0 - b80), su_lo * xs0, acc_u[mi][ni][0]);
                acc_u[mi][ni][1] = fmaf(float(c1 - b81), su_lo * xs1, acc_u[mi][ni][1]);
                acc_u[mi][ni][2] = fmaf(float(c2 - b80), su_hi * xs0, acc_u[mi][ni][2]);
                acc_u[mi][ni][3] = fmaf(float(c3 - b81), su_hi * xs1, acc_u[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    const float so_g = W_gate.s_out, so_u = W_up.s_out;
    auto write_silu = [&](int tok, int row, float gv, float uv) {
        if (tok < T && row < N) {
            float g = gv * so_g, u = uv * so_u;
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
// Convenience Dispatch Helpers
// =============================================================================
template <int EPILOGUE = 0>
inline void launch_gemm_u4s8_mma(
    const MatU4S8_MMA& W,
    const ActI8_G64&   X,
    void* y_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if constexpr (EPILOGUE == 3) {
        k_u4s8_zero_u64<<<1, 32, 0, stream>>>(reinterpret_cast<uint64_t*>(y_out), T);
    }
    if (T == 1) {
        k_gemv_u4s8_mma_t1<EPILOGUE><<<W.rows / 16, 128, 0, stream>>>(W, X, y_out);
    } else if (T <= 32) {
        if constexpr (EPILOGUE == 0) {
            const bool use_sk8 = (W.rows <= 6144 && W.cols == 6656);
            if (T <= 8) {
                if (use_sk8) k_gemm_u4s8_mma_2mt_sk8<1, 0><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, X, y_out, T);
                else         k_gemm_u4s8_mma_2mt_sk4<1, 0><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            } else if (T <= 16) {
                if (use_sk8) k_gemm_u4s8_mma_2mt_sk8<2, 0><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, X, y_out, T);
                else         k_gemm_u4s8_mma_2mt_sk4<2, 0><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            } else if (T <= 24) {
                if (use_sk8) k_gemm_u4s8_mma_2mt_sk8<3, 0><<<(W.rows + 31) / 32, 256, 0, stream>>>(W, X, y_out, T);
                else         k_gemm_u4s8_mma_2mt_sk4<3, 0><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            } else {
                k_gemm_u4s8_mma_2mt_sk4<4, 0><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            }
        } else {
            if (T <= 8)       k_gemm_u4s8_mma_2mt_sk4<1, EPILOGUE><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            else if (T <= 16) k_gemm_u4s8_mma_2mt_sk4<2, EPILOGUE><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            else if (T <= 24) k_gemm_u4s8_mma_2mt_sk4<3, EPILOGUE><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
            else              k_gemm_u4s8_mma_2mt_sk4<4, EPILOGUE><<<(W.rows + 31) / 32, 128, 0, stream>>>(W, X, y_out, T);
        }
    } else {
        if constexpr (EPILOGUE != 3) {
            dim3 grid((W.rows + 63) / 64, (T + 63) / 64);
            k_gemm_u4s8_mma_prefill<EPILOGUE><<<grid, 128, 0, stream>>>(W, X, y_out, T);
        }
    }
}

inline void launch_mlp_gate_up_silu_u4s8_mma(
    const MatU4S8_MMA& W_gate,
    const MatU4S8_MMA& W_up,
    const ActI8_G64&   X,
    half* mid_f16,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if (T == 1) {
        k_mlp_gate_up_silu_u4s8_mma_t1<<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, X, mid_f16);
    } else if (T <= 32) {
        const bool use_sk8 = (W_gate.rows <= 10240 && W_gate.cols == 6656);
        if (T <= 8) {
            if (use_sk8) k_mlp_gate_up_silu_u4s8_mma_sk8<1><<<W_gate.rows / 16, 256, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
            else         k_mlp_gate_up_silu_u4s8_mma_small_t<1><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
        } else if (T <= 16) {
            if (use_sk8) k_mlp_gate_up_silu_u4s8_mma_sk8<2><<<W_gate.rows / 16, 256, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
            else         k_mlp_gate_up_silu_u4s8_mma_small_t<2><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
        } else if (T <= 24) {
            if (use_sk8) k_mlp_gate_up_silu_u4s8_mma_sk8<3><<<W_gate.rows / 16, 256, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
            else         k_mlp_gate_up_silu_u4s8_mma_small_t<3><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
        } else {
            k_mlp_gate_up_silu_u4s8_mma_small_t<4><<<W_gate.rows / 16, 128, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
        }
    } else {
        dim3 grid((W_gate.rows + 63) / 64, (T + 63) / 64);
        k_mlp_gate_up_silu_u4s8_mma_prefill<<<grid, 128, 0, stream>>>(W_gate, W_up, X, mid_f16, T);
    }
}

// =============================================================================
// 3-Bit MSE U3xS8 INT8-TC Matrix & Kernel (Drafter LM Head ONLY! Target stays 4-bit!)
// =============================================================================
// Symmetric 8-level odd grid: w_hat = (2*u - 7)*step = (u - 3.5)*(2*step), u in [0..7].
// Packed per K=128 (2 groups of 64) for 100% coalesced uint4 (lo2) + uint2 (hi1) loads:
//   0.40625 B/weight (23.5% smaller than U4xS8 -> -0.19 ms TP1 / -0.10 ms TP2 on DF2 LM head!).
struct MatU3S8_MMA {
    const uint4* w_lo2  = nullptr; // [rows/16, cols/128, 32] uint4
    const uint2* w_hi1  = nullptr; // [rows/16, cols/128, 32] uint2
    const half*  scales = nullptr; // [rows/16, cols/64, 16] half (interleaved half2, stores 2*step!)
    float        s_out  = 1.0f;
    int          rows   = 0;       // multiple of 16
    int          cols   = 0;       // multiple of 128
};

inline size_t u3s8_mma_lo2_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 128ULL) * 32ULL * sizeof(uint4);
}
inline size_t u3s8_mma_hi1_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 128ULL) * 32ULL * sizeof(uint2);
}
inline size_t u3s8_mma_s_bytes(size_t rows, size_t cols) {
    return (rows / 16ULL) * (cols / 64ULL) * 16ULL * sizeof(half);
}

// GPU 11-Point MSE Converter: Raw ModelOpt NVFP4 slice -> MatU3S8_MMA (ZERO double quantization!)
// Launch: grid = (n_rows / 16) * (n_cols / 128), block = 32 (all 32 lanes active: 2x16 rows x 64 cols!)
static __global__ void k_convert_raw_nvfp4_to_u3_mse_mma(
    const uint8_t* __restrict__ src_u8,   // [n_rows, n_cols / 2]
    const uint8_t* __restrict__ src_sc,   // [n_rows, n_cols / 16]
    float s2,
    int n_rows,
    int n_cols,
    uint4* __restrict__ dst_lo2,
    uint2* __restrict__ dst_hi1,
    half*  __restrict__ dst_scales
) {
    const int n_mt    = n_rows >> 4;
    const int n_kg64  = n_cols >> 6;
    const int n_kg128 = n_cols >> 7;
    const size_t blk  = size_t(blockIdx.x);
    if (blk >= size_t(n_mt) * size_t(n_kg128)) return;
    const size_t mt = blk / size_t(n_kg128);
    const size_t k2 = blk % size_t(n_kg128);
    const int lane  = threadIdx.x;
    const int gid   = lane >> 2;
    const int tid4  = lane & 3;

    __shared__ uint8_t s_uq[2][16][64];
    __shared__ half    s_sc[2][16];

    {
        static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        auto e2m1 = [](uint32_t nib) -> float {
            float v = kE2M1[nib & 7u];
            return (nib & 8u) ? -v : v;
        };
        auto fp8_to_f32 = [](uint32_t b) -> float {
            uint32_t mag = b & 0x7Fu;
            float v = (mag >= 8u) ? __uint_as_float((mag << 20) + 0x3C000000u) : (float(mag) * (1.0f / 512.0f));
            return (b & 0x80u) ? -v : v;
        };
        const int sub = lane >> 4; // 0 or 1
        const int r   = lane & 15; // 0..15
        const size_t kg  = k2 * 2 + size_t(sub);
        const size_t row = mt * 16ULL + size_t(r);
        const uint8_t* rp = src_u8 + row * size_t(n_cols >> 1) + kg * 32ULL;
        const uint8_t* sp = src_sc + row * size_t(n_cols >> 4) + kg * 4ULL;

        float vals[64];
        float amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float gs = fp8_to_f32(sp[g]) * s2;
            const uint8_t* gp = rp + g * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = gp[j];
                const float v0 = e2m1(b & 0xFu) * gs;
                const float v1 = e2m1(b >> 4)   * gs;
                vals[g * 16 + j * 2 + 0] = v0;
                vals[g * 16 + j * 2 + 1] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        }
        float best_step = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        if (amax > 0.0f) {
            static constexpr float kMults[11] = {
                0.56f, 0.62f, 0.67f, 0.72f, 0.77f, 0.81f, 0.85f, 0.89f, 0.93f, 0.97f, 1.00f
            };
            float best_err = 1e30f;
            for (int mi = 0; mi < 11; ++mi) {
                const float step = (amax * kMults[mi]) / 7.0f;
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
        const half sc_h = __float2half(2.0f * best_step);
        s_sc[sub][r] = sc_h;
        const float step_q = 0.5f * __half2float(sc_h);
        const float inv_s  = (step_q > 0.0f) ? (1.0f / step_q) : 0.0f;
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

// GPU converter: MatU4S8_MMA -> MatU3S8_MMA (1 CTA per (mt, k2) = 16 rows x 128 cols, block = 32!)
// Runs in ~0.08 s at assistant load time (zero host memory / disk overhead!).
static __global__ void k_convert_u4_to_u3_mma(
    const MatU4S8_MMA src,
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

    // Step 1: 16 threads (0..15) quantize rows 0..15 for sub=0, threads 16..31 quantize rows 0..15 for sub=1!
    {
        const int sub = lane >> 4;   // 0 or 1
        const int r   = lane & 15;   // 0..15
        const size_t kg = k2 * 2 + size_t(sub);
        const uint4* w_in = src.w_u4 + (mt * size_t(n_kg64) + kg) * 32ULL;
        const half*  s_in = src.scales + (mt * size_t(n_kg64) + kg) * 16ULL;
        const int rgid = r & 7;
        const bool rhi = (r >= 8);
        const float sc = __half2float(s_in[rgid * 2 + (rhi ? 1 : 0)]);

        float vals[64];
        float amax = 0.0f;
        for (int t4 = 0; t4 < 4; ++t4) {
            const uint4 w4 = w_in[rgid * 4 + t4];
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t u = rhi ? ((words[p] >> 4) & 0x0F0F0F0Fu) : (words[p] & 0x0F0F0F0Fu);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float v = float(int((u >> (b * 8)) & 0xFu) - 8) * sc;
                    vals[p * 16 + t4 * 4 + b] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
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
            s_uq[sub][r][k] = uint8_t((q_o + 7) >> 1); // 0..7 exact!
        }
    }
    __syncwarp();

    // Step 2: Store interleaved half2 scales for both sub=0 and sub=1
    if (lane < 8) {
        half* so0 = dst_scales + (mt * size_t(n_kg64) + k2 * 2) * 16ULL;
        half* so1 = so0 + 16;
        so0[lane * 2 + 0] = s_sc[0][lane];     so0[lane * 2 + 1] = s_sc[0][lane + 8];
        so1[lane * 2 + 0] = s_sc[1][lane];     so1[lane * 2 + 1] = s_sc[1][lane + 8];
    }

    // Step 3: Pack lane's uint4 (lo2) + uint2 (hi1) covering sub=0 and sub=1!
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

template <int NTILES, int EPILOGUE = 0>
__global__ __launch_bounds__(128, 4) void k_gemm_u3s8_mma_2mt_sk4(
    const MatU3S8_MMA W,
    const ActI8_G64   X,
    float* __restrict__ y_out,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int N       = W.rows;
    const int K       = W.cols;
    const int n_kg64  = K >> 6;
    const int n_kg128 = K >> 7;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4* lo0_b = W.w_lo2 + size_t(mt0) * size_t(n_kg128) * 32ULL;
    const uint2* hi0_b = W.w_hi1 + size_t(mt0) * size_t(n_kg128) * 32ULL;
    const half2* s0_b  = reinterpret_cast<const half2*>(W.scales) + size_t(mt0) * size_t(n_kg64) * 8ULL;
    const uint4* lo1_b = has_m1 ? (lo0_b + size_t(n_kg128) * 32ULL) : lo0_b;
    const uint2* hi1_b = has_m1 ? (hi0_b + size_t(n_kg128) * 32ULL) : hi0_b;
    const half2* s1_b  = has_m1 ? (s0_b  + size_t(n_kg64)  * 8ULL)  : s0_b;

    const int8_t* xq_ptr[NTILES]; bool xq_ok[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int tok = ni * 8 + gid;
        xq_ok[ni]  = (tok < T);
        xq_ptr[ni] = xq_ok[ni] ? (X.q + size_t(tok) * size_t(K) + tid4 * 4) : X.q;
    }

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b0[NTILES], b1[NTILES], b2[NTILES], b3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b0[ni] = b1[ni] = b2[ni] = b3[ni] = 0.0f;
    }

    const int k2_per_w = (n_kg128 + 3) >> 2;
    const int k2_beg   = wid * k2_per_w;
    const int k2_end   = min(n_kg128, k2_beg + k2_per_w);

    for (int k2 = k2_beg; k2 < k2_end; ++k2) {
        const uint4 lo0 = __ldcs(lo0_b + size_t(k2) * 32ULL + lane);
        const uint2 hi0 = __ldcs(hi0_b + size_t(k2) * 32ULL + lane);
        const uint4 lo1 = has_m1 ? __ldcs(lo1_b + size_t(k2) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const uint2 hi1 = has_m1 ? __ldcs(hi1_b + size_t(k2) * 32ULL + lane) : make_uint2(0, 0);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kg = k2 * 2 + sub;
            const uint32_t lx0 = (sub == 0) ? lo0.x : lo0.z;
            const uint32_t ly0 = (sub == 0) ? lo0.y : lo0.w;
            const uint32_t hz0 = (sub == 0) ? hi0.x : hi0.y;
            const uint32_t lx1 = (sub == 0) ? lo1.x : lo1.z;
            const uint32_t ly1 = (sub == 0) ? lo1.y : lo1.w;
            const uint32_t hz1 = (sub == 0) ? hi1.x : hi1.y;

            const uint32_t p0_0 = ((lx0 >> 0) & 0x03030303u) | ((hz0 << 2) & 0x04040404u);
            const uint32_t p1_0 = ((lx0 >> 2) & 0x03030303u) | ((hz0 << 1) & 0x04040404u);
            const uint32_t p2_0 = ((lx0 >> 4) & 0x03030303u) | ((hz0 >> 0) & 0x04040404u);
            const uint32_t p3_0 = ((lx0 >> 6) & 0x03030303u) | ((hz0 >> 1) & 0x04040404u);
            const uint32_t p0_1 = ((ly0 >> 0) & 0x03030303u) | ((hz0 >> 2) & 0x04040404u);
            const uint32_t p1_1 = ((ly0 >> 2) & 0x03030303u) | ((hz0 >> 3) & 0x04040404u);
            const uint32_t p2_1 = ((ly0 >> 4) & 0x03030303u) | ((hz0 >> 4) & 0x04040404u);
            const uint32_t p3_1 = ((ly0 >> 6) & 0x03030303u) | ((hz0 >> 5) & 0x04040404u);

            const uint32_t q0_0 = ((lx1 >> 0) & 0x03030303u) | ((hz1 << 2) & 0x04040404u);
            const uint32_t q1_0 = ((lx1 >> 2) & 0x03030303u) | ((hz1 << 1) & 0x04040404u);
            const uint32_t q2_0 = ((lx1 >> 4) & 0x03030303u) | ((hz1 >> 0) & 0x04040404u);
            const uint32_t q3_0 = ((lx1 >> 6) & 0x03030303u) | ((hz1 >> 1) & 0x04040404u);
            const uint32_t q0_1 = ((ly1 >> 0) & 0x03030303u) | ((hz1 >> 2) & 0x04040404u);
            const uint32_t q1_1 = ((ly1 >> 2) & 0x03030303u) | ((hz1 >> 3) & 0x04040404u);
            const uint32_t q2_1 = ((ly1 >> 4) & 0x03030303u) | ((hz1 >> 4) & 0x04040404u);
            const uint32_t q3_1 = ((ly1 >> 6) & 0x03030303u) | ((hz1 >> 5) & 0x04040404u);

            const float2 s0 = __half22float2(__ldg(s0_b + size_t(kg) * 8ULL + gid));
            const float2 s1 = has_m1 ? __half22float2(__ldg(s1_b + size_t(kg) * 8ULL + gid)) : make_float2(0.0f, 0.0f);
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
                const float xs0 = m01.x, b35_0 = m01.y * 0.4375f;
                const float xs1 = m01.z, b35_1 = m01.w * 0.4375f;

                int32_t c0, c1, c2, c3;
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb0_0, xb1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb0_1, xb1_1);
                a0[ni] = fmaf(float(c0) - b35_0, s0.x * xs0, a0[ni]);
                a1[ni] = fmaf(float(c1) - b35_1, s0.x * xs1, a1[ni]);
                a2[ni] = fmaf(float(c2) - b35_0, s0.y * xs0, a2[ni]);
                a3[ni] = fmaf(float(c3) - b35_1, s0.y * xs1, a3[ni]);

                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb0_0, xb1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb0_1, xb1_1);
                b0[ni] = fmaf(float(c0) - b35_0, s1.x * xs0, b0[ni]);
                b1[ni] = fmaf(float(c1) - b35_1, s1.x * xs1, b1[ni]);
                b2[ni] = fmaf(float(c2) - b35_0, s1.y * xs0, b2[ni]);
                b3[ni] = fmaf(float(c3) - b35_1, s1.y * xs1, b3[ni]);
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
        sm[wid][gid + 16][c0]     = b0[ni];
        sm[wid][gid + 16][c0 + 1] = b1[ni];
        sm[wid][gid + 24][c0]     = b2[ni];
        sm[wid][gid + 24][c0 + 1] = b3[ni];
    }
    __syncthreads();

    const float so = W.s_out;
    const int total_out = 32 * T;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 31, t = idx >> 5, row = mt0 * 16 + r;
        if (row < N) {
            float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]) * so;
            if constexpr (EPILOGUE == 1) v = 20.0f * tanhf(v * 0.05f);
            y_out[size_t(t) * size_t(N) + size_t(row)] = v;
        }
    }
}

// Fused 3-Bit MSE MLP Gate+Up+SiLU -> FP16 (Drafter ONLY! 23.5% less DRAM than U4xS8, 0-KL target verify!)
// Launch: grid = N / 16, block = 128
template <int NTILES>
__global__ __launch_bounds__(128, 4) void k_mlp_gate_up_silu_u3s8_mma_sk4(
    const MatU3S8_MMA W_gate,
    const MatU3S8_MMA W_up,
    const ActI8_G64   X,
    half* __restrict__ mid_f16,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt   = blockIdx.x;
    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int N       = W_gate.rows;
    const int K       = W_gate.cols;
    const int n_kg64  = K >> 6;
    const int n_kg128 = K >> 7;

    const uint4* g_lo_b = W_gate.w_lo2 + size_t(mt) * size_t(n_kg128) * 32ULL;
    const uint2* g_hi_b = W_gate.w_hi1 + size_t(mt) * size_t(n_kg128) * 32ULL;
    const half2* g_s_b  = reinterpret_cast<const half2*>(W_gate.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;
    const uint4* u_lo_b = W_up.w_lo2   + size_t(mt) * size_t(n_kg128) * 32ULL;
    const uint2* u_hi_b = W_up.w_hi1   + size_t(mt) * size_t(n_kg128) * 32ULL;
    const half2* u_s_b  = reinterpret_cast<const half2*>(W_up.scales)   + size_t(mt) * size_t(n_kg64) * 8ULL;

    const int8_t* xq_ptr[NTILES]; bool xq_ok[NTILES];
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

    const int k2_per_w = (n_kg128 + 3) >> 2;
    const int k2_beg   = wid * k2_per_w;
    const int k2_end   = min(n_kg128, k2_beg + k2_per_w);

    for (int k2 = k2_beg; k2 < k2_end; ++k2) {
        const uint4 glo = __ldcs(g_lo_b + size_t(k2) * 32ULL + lane);
        const uint2 ghi = __ldcs(g_hi_b + size_t(k2) * 32ULL + lane);
        const uint4 ulo = __ldcs(u_lo_b + size_t(k2) * 32ULL + lane);
        const uint2 uhi = __ldcs(u_hi_b + size_t(k2) * 32ULL + lane);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kg = k2 * 2 + sub;
            const uint32_t glx = (sub == 0) ? glo.x : glo.z;
            const uint32_t gly = (sub == 0) ? glo.y : glo.w;
            const uint32_t ghz = (sub == 0) ? ghi.x : ghi.y;
            const uint32_t ulx = (sub == 0) ? ulo.x : ulo.z;
            const uint32_t uly = (sub == 0) ? ulo.y : ulo.w;
            const uint32_t uhz = (sub == 0) ? uhi.x : uhi.y;

            const uint32_t p0_0 = ((glx >> 0) & 0x03030303u) | ((ghz << 2) & 0x04040404u);
            const uint32_t p1_0 = ((glx >> 2) & 0x03030303u) | ((ghz << 1) & 0x04040404u);
            const uint32_t p2_0 = ((glx >> 4) & 0x03030303u) | ((ghz >> 0) & 0x04040404u);
            const uint32_t p3_0 = ((glx >> 6) & 0x03030303u) | ((ghz >> 1) & 0x04040404u);
            const uint32_t p0_1 = ((gly >> 0) & 0x03030303u) | ((ghz >> 2) & 0x04040404u);
            const uint32_t p1_1 = ((gly >> 2) & 0x03030303u) | ((ghz >> 3) & 0x04040404u);
            const uint32_t p2_1 = ((gly >> 4) & 0x03030303u) | ((ghz >> 4) & 0x04040404u);
            const uint32_t p3_1 = ((gly >> 6) & 0x03030303u) | ((ghz >> 5) & 0x04040404u);

            const uint32_t q0_0 = ((ulx >> 0) & 0x03030303u) | ((uhz << 2) & 0x04040404u);
            const uint32_t q1_0 = ((ulx >> 2) & 0x03030303u) | ((uhz << 1) & 0x04040404u);
            const uint32_t q2_0 = ((ulx >> 4) & 0x03030303u) | ((uhz >> 0) & 0x04040404u);
            const uint32_t q3_0 = ((ulx >> 6) & 0x03030303u) | ((uhz >> 1) & 0x04040404u);
            const uint32_t q0_1 = ((uly >> 0) & 0x03030303u) | ((uhz >> 2) & 0x04040404u);
            const uint32_t q1_1 = ((uly >> 2) & 0x03030303u) | ((uhz >> 3) & 0x04040404u);
            const uint32_t q2_1 = ((uly >> 4) & 0x03030303u) | ((uhz >> 4) & 0x04040404u);
            const uint32_t q3_1 = ((uly >> 6) & 0x03030303u) | ((uhz >> 5) & 0x04040404u);

            const float2 sg = __half22float2(__ldg(g_s_b + size_t(kg) * 8ULL + gid));
            const float2 su = __half22float2(__ldg(u_s_b + size_t(kg) * 8ULL + gid));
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
                const float xs0 = m01.x, b35_0 = m01.y * 0.4375f;
                const float xs1 = m01.z, b35_1 = m01.w * 0.4375f;

                int32_t c0, c1, c2, c3;
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb0_0, xb1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb0_1, xb1_1);
                g0[ni] = fmaf(float(c0) - b35_0, sg.x * xs0, g0[ni]);
                g1[ni] = fmaf(float(c1) - b35_1, sg.x * xs1, g1[ni]);
                g2[ni] = fmaf(float(c2) - b35_0, sg.y * xs0, g2[ni]);
                g3[ni] = fmaf(float(c3) - b35_1, sg.y * xs1, g3[ni]);

                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb0_0, xb1_0);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb0_1, xb1_1);
                u0[ni] = fmaf(float(c0) - b35_0, su.x * xs0, u0[ni]);
                u1[ni] = fmaf(float(c1) - b35_1, su.x * xs1, u1[ni]);
                u2[ni] = fmaf(float(c2) - b35_0, su.y * xs0, u2[ni]);
                u3[ni] = fmaf(float(c3) - b35_1, su.y * xs1, u3[ni]);
            }
        }
    }

    __shared__ float sm_g[4][16][MAX_T];
    __shared__ float sm_u[4][16][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm_g[wid][gid][c0]     = g0[ni]; sm_g[wid][gid][c0 + 1]     = g1[ni];
        sm_g[wid][gid + 8][c0] = g2[ni]; sm_g[wid][gid + 8][c0 + 1] = g3[ni];
        sm_u[wid][gid][c0]     = u0[ni]; sm_u[wid][gid][c0 + 1]     = u1[ni];
        sm_u[wid][gid + 8][c0] = u2[ni]; sm_u[wid][gid + 8][c0 + 1] = u3[ni];
    }
    __syncthreads();
    const float so_g = W_gate.s_out, so_u = W_up.s_out;
    const int total_out = 16 * T;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 15, t = idx >> 4;
        const float gv = (sm_g[0][r][t] + sm_g[1][r][t] + sm_g[2][r][t] + sm_g[3][r][t]) * so_g;
        const float uv = (sm_u[0][r][t] + sm_u[1][r][t] + sm_u[2][r][t] + sm_u[3][r][t]) * so_u;
        mid_f16[size_t(t) * size_t(N) + size_t(mt * 16 + r)] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// =============================================================================
// GPU 7-Point MSE Converter: Raw ModelOpt NVFP4 slice -> MatU4S8_MMA (< 1s for 52L!)
// =============================================================================
// Input: raw NVFP4 rows [n_rows, n_cols/2] u8 + [n_rows, n_cols/16] fp8_e4m3 (row-contiguous)
// Launch: grid = (n_rows / 16) * (n_cols / 64), block = 32 (1 warp per 16x64 MMA tile!)
static __global__ void k_convert_raw_nvfp4_to_u4s8_mse_mma(
    const uint8_t* __restrict__ src_u8,   // [n_rows, n_cols / 2]
    const uint8_t* __restrict__ src_sc,   // [n_rows, n_cols / 16]
    float s2,
    int n_rows,
    int n_cols,
    bool use_mse,
    uint4* __restrict__ dst_w_u4,         // [(n_rows/16) * (n_cols/64) * 32]
    half*  __restrict__ dst_scales        // [(n_rows/16) * (n_cols/64) * 16]
) {
    const int n_mt   = n_rows >> 4;
    const int n_kg64 = n_cols >> 6;
    const size_t blk = size_t(blockIdx.x);
    if (blk >= size_t(n_mt) * size_t(n_kg64)) return;
    const size_t mt = blk / size_t(n_kg64);
    const size_t kg = blk % size_t(n_kg64);
    const int lane  = threadIdx.x; // 0..31
    const int gid   = lane >> 2;
    const int tid4  = lane & 3;

    __shared__ uint8_t s_uq[16][64];
    __shared__ half    s_sc[16];

    if (lane < 16) {
        static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        auto e2m1 = [](uint32_t nib) -> float {
            float v = kE2M1[nib & 7u];
            return (nib & 8u) ? -v : v;
        };
        auto fp8_to_f32 = [](uint32_t b) -> float {
            uint32_t mag = b & 0x7Fu;
            float v = (mag >= 8u) ? __uint_as_float((mag << 20) + 0x3C000000u) : (float(mag) * (1.0f / 512.0f));
            return (b & 0x80u) ? -v : v;
        };
        const size_t row = mt * 16ULL + size_t(lane);
        const uint8_t* rp = src_u8 + row * size_t(n_cols >> 1) + kg * 32ULL;
        const uint8_t* sp = src_sc + row * size_t(n_cols >> 4) + kg * 4ULL;

        float vals[64];
        float vmin = 0.0f, vmax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float gs = fp8_to_f32(sp[g]) * s2;
            const uint8_t* gp = rp + g * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = gp[j];
                const float v0 = e2m1(b & 0xFu) * gs;
                const float v1 = e2m1(b >> 4)   * gs;
                vals[g * 16 + j * 2 + 0] = v0;
                vals[g * 16 + j * 2 + 1] = v1;
                vmin = fminf(vmin, fminf(v0, v1));
                vmax = fmaxf(vmax, fmaxf(v0, v1));
            }
        }
        const float sc_raw = fmaxf(-vmin * (1.0f / 8.0f), vmax * (1.0f / 7.0f));
        if (sc_raw <= 0.0f) {
            s_sc[lane] = __float2half(0.0f);
            for (int k = 0; k < 64; ++k) s_uq[lane][k] = 8;
        } else {
            float best_sc = sc_raw;
            if (use_mse) {
                static constexpr float kMults[7] = {0.70f, 0.76f, 0.82f, 0.88f, 0.93f, 0.97f, 1.00f};
                float best_err = 1e30f;
                for (int mi = 0; mi < 7; ++mi) {
                    const float sc_try = sc_raw * kMults[mi];
                    const float inv_t  = 1.0f / sc_try;
                    float err = 0.0f;
                    for (int k = 0; k < 64; ++k) {
                        int q = max(-8, min(7, __float2int_rn(vals[k] * inv_t)));
                        float d = vals[k] - float(q) * sc_try;
                        err = fmaf(d, d, err);
                    }
                    if (err < best_err) { best_err = err; best_sc = sc_try; }
                }
            }
            const half sc_h = __float2half(best_sc);
            s_sc[lane] = sc_h;
            const float sc_f = __half2float(sc_h);
            const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            for (int k = 0; k < 64; ++k) {
                int q = max(-8, min(7, __float2int_rn(vals[k] * inv)));
                s_uq[lane][k] = uint8_t(q + 8);
            }
        }
    }
    __syncwarp();

    if (lane < 8) {
        half* so = dst_scales + blk * 16ULL;
        so[lane * 2 + 0] = s_sc[lane];
        so[lane * 2 + 1] = s_sc[lane + 8];
    }

    auto pack4 = [&](int k_off) -> uint32_t {
        uint32_t out = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint8_t lo = s_uq[gid][k_off + b];
            uint8_t hi = s_uq[gid + 8][k_off + b];
            out |= uint32_t(lo | (hi << 4)) << (b * 8);
        }
        return out;
    };
    dst_w_u4[blk * 32ULL + size_t(lane)] = make_uint4(
        pack4(0  + tid4 * 4),
        pack4(16 + tid4 * 4),
        pack4(32 + tid4 * 4),
        pack4(48 + tid4 * 4));
}

// =============================================================================
// K-Tile-Packed ActI8_G64 U4xS8 INT8-TC GEMM (100% Coalesced uint4 X Loads!)
// =============================================================================
// x_qpk layout: [K/64, NTILES, 32(lane)] uint4 where lane = gid*4 + tid4 holds
// (k0..3, k16..19, k32..35, k48..51) for tok = ni*8 + gid.
template <int NTILES, int EPILOGUE = 0>
static __global__ __launch_bounds__(128, 4) void k_gemm_u4s8_mma_2mt_sk4_kpk(
    const MatU4S8_MMA W,
    const uint4*  __restrict__ x_qpk,
    const float2* __restrict__ x_meta,
    void*         __restrict__ y_out,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int N      = W.rows;
    const int K      = W.cols;
    const int n_kg64 = K >> 6;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4* w0_base = W.w_u4 + size_t(mt0) * size_t(n_kg64) * 32ULL;
    const half2* s0_base = reinterpret_cast<const half2*>(W.scales) + size_t(mt0) * size_t(n_kg64) * 8ULL;
    const uint4* w1_base = has_m1 ? (w0_base + size_t(n_kg64) * 32ULL) : w0_base;
    const half2* s1_base = has_m1 ? (s0_base + size_t(n_kg64) * 8ULL)  : s0_base;

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b0[NTILES], b1[NTILES], b2[NTILES], b3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b0[ni] = b1[ni] = b2[ni] = b3[ni] = 0.0f;
    }

    const int kg_per_w = (n_kg64 + 3) >> 2;
    const int kg_beg   = wid * kg_per_w;
    const int kg_end   = min(n_kg64, kg_beg + kg_per_w);

    for (int kg = kg_beg; kg < kg_end; ++kg) {
        const uint4 w4_0 = __ldcs(w0_base + size_t(kg) * 32ULL + lane);
        const uint4 w4_1 = has_m1 ? __ldcs(w1_base + size_t(kg) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const float2 s0  = __half22float2(__ldg(s0_base + size_t(kg) * 8ULL + gid));
        const float2 s1  = has_m1 ? __half22float2(__ldg(s1_base + size_t(kg) * 8ULL + gid)) : make_float2(0.0f, 0.0f);

        const uint32_t p0_0 = w4_0.x & 0x0F0F0F0Fu, p1_0 = (w4_0.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t p2_0 = w4_0.y & 0x0F0F0F0Fu, p3_0 = (w4_0.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t p0_1 = w4_0.z & 0x0F0F0F0Fu, p1_1 = (w4_0.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t p2_1 = w4_0.w & 0x0F0F0F0Fu, p3_1 = (w4_0.w >> 4) & 0x0F0F0F0Fu;

        const uint32_t q0_0 = w4_1.x & 0x0F0F0F0Fu, q1_0 = (w4_1.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t q2_0 = w4_1.y & 0x0F0F0F0Fu, q3_0 = (w4_1.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t q0_1 = w4_1.z & 0x0F0F0F0Fu, q1_1 = (w4_1.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t q2_1 = w4_1.w & 0x0F0F0F0Fu, q3_1 = (w4_1.w >> 4) & 0x0F0F0F0Fu;

        const uint4*  xpk_kg = x_qpk  + size_t(kg) * size_t(NTILES) * 32ULL + lane;
        const float2* xm_kg  = x_meta + size_t(kg) * ActI8_G64::kMetaMaxT;

        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            const uint4  xb  = __ldg(xpk_kg + size_t(ni) * 32ULL);
            const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
            const float xs0 = m01.x, b80 = m01.y, xs1 = m01.z, b81 = m01.w;

            int32_t c0, c1, c2, c3;
            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb.x, xb.y);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb.z, xb.w);
            a0[ni] = fmaf(float(c0) - b80, s0.x * xs0, a0[ni]);
            a1[ni] = fmaf(float(c1) - b81, s0.x * xs1, a1[ni]);
            a2[ni] = fmaf(float(c2) - b80, s0.y * xs0, a2[ni]);
            a3[ni] = fmaf(float(c3) - b81, s0.y * xs1, a3[ni]);

            mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb.x, xb.y);
            mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb.z, xb.w);
            b0[ni] = fmaf(float(c0) - b80, s1.x * xs0, b0[ni]);
            b1[ni] = fmaf(float(c1) - b81, s1.x * xs1, b1[ni]);
            b2[ni] = fmaf(float(c2) - b80, s1.y * xs0, b2[ni]);
            b3[ni] = fmaf(float(c3) - b81, s1.y * xs1, b3[ni]);
        }
    }

    __shared__ float sm[4][32][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm[wid][gid][c0]          = a0[ni]; sm[wid][gid][c0 + 1]      = a1[ni];
        sm[wid][gid + 8][c0]      = a2[ni]; sm[wid][gid + 8][c0 + 1]  = a3[ni];
        sm[wid][gid + 16][c0]     = b0[ni]; sm[wid][gid + 16][c0 + 1] = b1[ni];
        sm[wid][gid + 24][c0]     = b2[ni]; sm[wid][gid + 24][c0 + 1] = b3[ni];
    }
    __syncthreads();

    const float so = W.s_out;
    const int total_out = 32 * T;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 31, t = idx >> 5, row = mt0 * 16 + r;
        if (row < N) {
            float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]) * so;
            const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
            if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
            else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
            else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
        }
    }
}

// =============================================================================
// K-Tile-Packed Fused Grid-Stride U3xS8 Drafter LM Head + Per-CTA Top-16
// (ZERO 24 MB Logit Traffic + 100% Coalesced uint4 X Loads!)
// =============================================================================
template <int NTILES, int EPILOGUE = 0>
static __global__ __launch_bounds__(128, 4) void k_gemm_u3s8_mma_top16_fused_kpk(
    const MatU3S8_MMA W,
    const uint4*  __restrict__ x_qpk,
    const float2* __restrict__ x_meta,
    int V_limit,
    int row_off,
    int total_chunks,
    float*   __restrict__ blk_v,
    int32_t* __restrict__ blk_i,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int N       = min(W.rows, V_limit);
    const int K       = W.cols;
    const int n_kg64  = K >> 6;
    const int n_kg128 = K >> 7;
    const int n_2mt   = (N + 31) >> 5;

    __shared__ float   s_tv[16][16];
    __shared__ int32_t s_ti[16][16];
    __shared__ float   sm[4][32][MAX_T];

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        s_tv[idx >> 4][idx & 15] = -1e30f;
        s_ti[idx >> 4][idx & 15] = -1;
    }
    __syncthreads();

    const int k2_per_w = (n_kg128 + 3) >> 2;
    const int k2_beg   = wid * k2_per_w;
    const int k2_end   = min(n_kg128, k2_beg + k2_per_w);
    const float so     = W.s_out;

    for (int b = blockIdx.x; b < n_2mt; b += gridDim.x) {
        const int mt0 = b * 2;
        const bool has_m1 = ((mt0 + 1) * 16 < N);
        const uint4* lo0_b = W.w_lo2 + size_t(mt0) * size_t(n_kg128) * 32ULL;
        const uint2* hi0_b = W.w_hi1 + size_t(mt0) * size_t(n_kg128) * 32ULL;
        const half2* s0_b  = reinterpret_cast<const half2*>(W.scales) + size_t(mt0) * size_t(n_kg64) * 8ULL;
        const uint4* lo1_b = has_m1 ? (lo0_b + size_t(n_kg128) * 32ULL) : lo0_b;
        const uint2* hi1_b = has_m1 ? (hi0_b + size_t(n_kg128) * 32ULL) : hi0_b;
        const half2* s1_b  = has_m1 ? (s0_b  + size_t(n_kg64)  * 8ULL)  : s0_b;

        float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
        float b0[NTILES], b1[NTILES], b2[NTILES], b3[NTILES];
        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
            b0[ni] = b1[ni] = b2[ni] = b3[ni] = 0.0f;
        }

        for (int k2 = k2_beg; k2 < k2_end; ++k2) {
            const uint4 lo0 = __ldcs(lo0_b + size_t(k2) * 32ULL + lane);
            const uint2 hi0 = __ldcs(hi0_b + size_t(k2) * 32ULL + lane);
            const uint4 lo1 = has_m1 ? __ldcs(lo1_b + size_t(k2) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
            const uint2 hi1 = has_m1 ? __ldcs(hi1_b + size_t(k2) * 32ULL + lane) : make_uint2(0, 0);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kg = k2 * 2 + sub;
                const uint32_t lx0 = (sub == 0) ? lo0.x : lo0.z, ly0 = (sub == 0) ? lo0.y : lo0.w, hz0 = (sub == 0) ? hi0.x : hi0.y;
                const uint32_t lx1 = (sub == 0) ? lo1.x : lo1.z, ly1 = (sub == 0) ? lo1.y : lo1.w, hz1 = (sub == 0) ? hi1.x : hi1.y;
                const uint32_t p0_0 = ((lx0 >> 0) & 0x03030303u) | ((hz0 << 2) & 0x04040404u);
                const uint32_t p1_0 = ((lx0 >> 2) & 0x03030303u) | ((hz0 << 1) & 0x04040404u);
                const uint32_t p2_0 = ((lx0 >> 4) & 0x03030303u) | ((hz0 >> 0) & 0x04040404u);
                const uint32_t p3_0 = ((lx0 >> 6) & 0x03030303u) | ((hz0 >> 1) & 0x04040404u);
                const uint32_t p0_1 = ((ly0 >> 0) & 0x03030303u) | ((hz0 >> 2) & 0x04040404u);
                const uint32_t p1_1 = ((ly0 >> 2) & 0x03030303u) | ((hz0 >> 3) & 0x04040404u);
                const uint32_t p2_1 = ((ly0 >> 4) & 0x03030303u) | ((hz0 >> 4) & 0x04040404u);
                const uint32_t p3_1 = ((ly0 >> 6) & 0x03030303u) | ((hz0 >> 5) & 0x04040404u);

                const uint32_t q0_0 = ((lx1 >> 0) & 0x03030303u) | ((hz1 << 2) & 0x04040404u);
                const uint32_t q1_0 = ((lx1 >> 2) & 0x03030303u) | ((hz1 << 1) & 0x04040404u);
                const uint32_t q2_0 = ((lx1 >> 4) & 0x03030303u) | ((hz1 >> 0) & 0x04040404u);
                const uint32_t q3_0 = ((lx1 >> 6) & 0x03030303u) | ((hz1 >> 1) & 0x04040404u);
                const uint32_t q0_1 = ((ly1 >> 0) & 0x03030303u) | ((hz1 >> 2) & 0x04040404u);
                const uint32_t q1_1 = ((ly1 >> 2) & 0x03030303u) | ((hz1 >> 3) & 0x04040404u);
                const uint32_t q2_1 = ((ly1 >> 4) & 0x03030303u) | ((hz1 >> 4) & 0x04040404u);
                const uint32_t q3_1 = ((ly1 >> 6) & 0x03030303u) | ((hz1 >> 5) & 0x04040404u);

                const float2 s0 = __half22float2(__ldg(s0_b + size_t(kg) * 8ULL + gid));
                const float2 s1 = has_m1 ? __half22float2(__ldg(s1_b + size_t(kg) * 8ULL + gid)) : make_float2(0.0f, 0.0f);
                const uint4*  xpk_kg = x_qpk  + size_t(kg) * size_t(NTILES) * 32ULL + lane;
                const float2* xm_kg  = x_meta + size_t(kg) * ActI8_G64::kMetaMaxT;

                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    const uint4  xb  = __ldg(xpk_kg + size_t(ni) * 32ULL);
                    const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
                    const float xs0 = m01.x, b35_0 = m01.y * 0.4375f;
                    const float xs1 = m01.z, b35_1 = m01.w * 0.4375f;
                    int32_t c0, c1, c2, c3;
                    mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb.x, xb.y);
                    mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb.z, xb.w);
                    a0[ni] = fmaf(float(c0) - b35_0, s0.x * xs0, a0[ni]);
                    a1[ni] = fmaf(float(c1) - b35_1, s0.x * xs1, a1[ni]);
                    a2[ni] = fmaf(float(c2) - b35_0, s0.y * xs0, a2[ni]);
                    a3[ni] = fmaf(float(c3) - b35_1, s0.y * xs1, a3[ni]);
                    mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb.x, xb.y);
                    mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb.z, xb.w);
                    b0[ni] = fmaf(float(c0) - b35_0, s1.x * xs0, b0[ni]);
                    b1[ni] = fmaf(float(c1) - b35_1, s1.x * xs1, b1[ni]);
                    b2[ni] = fmaf(float(c2) - b35_0, s1.y * xs0, b2[ni]);
                    b3[ni] = fmaf(float(c3) - b35_1, s1.y * xs1, b3[ni]);
                }
            }
        }

        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            const int c0 = ni * 8 + tid4 * 2;
            sm[wid][gid][c0]          = a0[ni]; sm[wid][gid][c0 + 1]      = a1[ni];
            sm[wid][gid + 8][c0]      = a2[ni]; sm[wid][gid + 8][c0 + 1]  = a3[ni];
            sm[wid][gid + 16][c0]     = b0[ni]; sm[wid][gid + 16][c0 + 1] = b1[ni];
            sm[wid][gid + 24][c0]     = b2[ni]; sm[wid][gid + 24][c0 + 1] = b3[ni];
        }
        __syncthreads();

        const int row = mt0 * 16 + lane;
        const bool ok_r = (row < N);
        for (int t = wid; t < T; t += 4) {
            float v = ok_r ? ((sm[0][lane][t] + sm[1][lane][t] + sm[2][lane][t] + sm[3][lane][t]) * so) : -1e30f;
            if constexpr (EPILOGUE == 1) { if (ok_r) v = 20.0f * tanhf(v * 0.05f); }
            float thresh = s_tv[t][15];
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, v > thresh);
            while (mask) {
                int ln = __ffs(mask) - 1;
                mask &= mask - 1;
                float cand_v = __shfl_sync(0xFFFFFFFFu, v, ln);
                int32_t cand_i = row_off + mt0 * 16 + ln;
                if (lane == 0 && cand_v > s_tv[t][15]) {
                    s_tv[t][15] = cand_v;
                    s_ti[t][15] = cand_i;
                    for (int k = 15; k > 0; --k) {
                        if (s_tv[t][k] > s_tv[t][k - 1] || (s_tv[t][k] == s_tv[t][k - 1] && s_ti[t][k] < s_ti[t][k - 1])) {
                            float fv = s_tv[t][k - 1]; s_tv[t][k - 1] = s_tv[t][k]; s_tv[t][k] = fv;
                            int32_t fi = s_ti[t][k - 1]; s_ti[t][k - 1] = s_ti[t][k]; s_ti[t][k] = fi;
                        } else break;
                    }
                }
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < T * 16; idx += 128) {
        const int t = idx >> 4, k = idx & 15;
        blk_v[(t * total_chunks + int(blockIdx.x)) * 16 + k] = s_tv[t][k];
        blk_i[(t * total_chunks + int(blockIdx.x)) * 16 + k] = s_ti[t][k];
    }
}

template <int NTILES, int EPILOGUE = 0>
static __global__ __launch_bounds__(128, 4) void k_gemm_u3s8_mma_extra_top16_kpk(
    const MatU3S8_MMA W,
    const uint4*  __restrict__ x_qpk,
    const float2* __restrict__ x_meta,
    const int32_t* __restrict__ d_extra_mts,
    const int32_t* __restrict__ d_n_extra,
    int row_off,
    int chunk_offset,
    int total_chunks,
    float*   __restrict__ blk_v,
    int32_t* __restrict__ blk_i,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int n_extra = *d_n_extra;

    __shared__ float   s_tv[16][16];
    __shared__ int32_t s_ti[16][16];
    __shared__ float   sm[4][16][MAX_T];

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        s_tv[idx >> 4][idx & 15] = -1e30f;
        s_ti[idx >> 4][idx & 15] = -1;
    }
    __syncthreads();

    if (n_extra > int(blockIdx.x)) {
        const int K       = W.cols;
        const int n_kg64  = K >> 6;
        const int n_kg128 = K >> 7;
        const int k2_per_w = (n_kg128 + 3) >> 2;
        const int k2_beg   = wid * k2_per_w;
        const int k2_end   = min(n_kg128, k2_beg + k2_per_w);
        const float so     = W.s_out;

        for (int ei = int(blockIdx.x); ei < n_extra; ei += int(gridDim.x)) {
            const int mt = d_extra_mts[ei];
            if (mt < 0 || mt * 16 >= W.rows) continue;
            const uint4* lo0_b = W.w_lo2 + size_t(mt) * size_t(n_kg128) * 32ULL;
            const uint2* hi0_b = W.w_hi1 + size_t(mt) * size_t(n_kg128) * 32ULL;
            const half2* s0_b  = reinterpret_cast<const half2*>(W.scales) + size_t(mt) * size_t(n_kg64) * 8ULL;

            float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;

            for (int k2 = k2_beg; k2 < k2_end; ++k2) {
                const uint4 lo0 = __ldcs(lo0_b + size_t(k2) * 32ULL + lane);
                const uint2 hi0 = __ldcs(hi0_b + size_t(k2) * 32ULL + lane);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int kg = k2 * 2 + sub;
                    const uint32_t lx0 = (sub == 0) ? lo0.x : lo0.z, ly0 = (sub == 0) ? lo0.y : lo0.w, hz0 = (sub == 0) ? hi0.x : hi0.y;
                    const uint32_t p0_0 = ((lx0 >> 0) & 0x03030303u) | ((hz0 << 2) & 0x04040404u);
                    const uint32_t p1_0 = ((lx0 >> 2) & 0x03030303u) | ((hz0 << 1) & 0x04040404u);
                    const uint32_t p2_0 = ((lx0 >> 4) & 0x03030303u) | ((hz0 >> 0) & 0x04040404u);
                    const uint32_t p3_0 = ((lx0 >> 6) & 0x03030303u) | ((hz0 >> 1) & 0x04040404u);
                    const uint32_t p0_1 = ((ly0 >> 0) & 0x03030303u) | ((hz0 >> 2) & 0x04040404u);
                    const uint32_t p1_1 = ((ly0 >> 2) & 0x03030303u) | ((hz0 >> 3) & 0x04040404u);
                    const uint32_t p2_1 = ((ly0 >> 4) & 0x03030303u) | ((hz0 >> 4) & 0x04040404u);
                    const uint32_t p3_1 = ((ly0 >> 6) & 0x03030303u) | ((hz0 >> 5) & 0x04040404u);
                    const float2 s0 = __half22float2(__ldg(s0_b + size_t(kg) * 8ULL + gid));
                    const uint4*  xpk_kg = x_qpk  + size_t(kg) * size_t(NTILES) * 32ULL + lane;
                    const float2* xm_kg  = x_meta + size_t(kg) * ActI8_G64::kMetaMaxT;

                    #pragma unroll
                    for (int ni = 0; ni < NTILES; ++ni) {
                        const uint4  xb  = __ldg(xpk_kg + size_t(ni) * 32ULL);
                        const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
                        const float xs0 = m01.x, b35_0 = m01.y * 0.4375f;
                        const float xs1 = m01.z, b35_1 = m01.w * 0.4375f;
                        int32_t c0, c1, c2, c3;
                        mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb.x, xb.y);
                        mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb.z, xb.w);
                        a0[ni] = fmaf(float(c0) - b35_0, s0.x * xs0, a0[ni]);
                        a1[ni] = fmaf(float(c1) - b35_1, s0.x * xs1, a1[ni]);
                        a2[ni] = fmaf(float(c2) - b35_0, s0.y * xs0, a2[ni]);
                        a3[ni] = fmaf(float(c3) - b35_1, s0.y * xs1, a3[ni]);
                    }
                }
            }

            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const int c0 = ni * 8 + tid4 * 2;
                sm[wid][gid][c0]     = a0[ni]; sm[wid][gid][c0 + 1]     = a1[ni];
                sm[wid][gid + 8][c0] = a2[ni]; sm[wid][gid + 8][c0 + 1] = a3[ni];
            }
            __syncthreads();

            const int row = mt * 16 + lane;
            const bool ok_r = (lane < 16 && row < W.rows);
            for (int t = wid; t < T; t += 4) {
                float v = ok_r ? ((sm[0][lane][t] + sm[1][lane][t] + sm[2][lane][t] + sm[3][lane][t]) * so) : -1e30f;
                if constexpr (EPILOGUE == 1) { if (ok_r) v = 20.0f * tanhf(v * 0.05f); }
                float thresh = s_tv[t][15];
                uint32_t mask = __ballot_sync(0xFFFFFFFFu, v > thresh);
                while (mask) {
                    int ln = __ffs(mask) - 1;
                    mask &= mask - 1;
                    float cand_v = __shfl_sync(0xFFFFFFFFu, v, ln);
                    int32_t cand_i = row_off + mt * 16 + ln;
                    if (lane == 0 && cand_v > s_tv[t][15]) {
                        s_tv[t][15] = cand_v;
                        s_ti[t][15] = cand_i;
                        for (int k = 15; k > 0; --k) {
                            if (s_tv[t][k] > s_tv[t][k - 1] || (s_tv[t][k] == s_tv[t][k - 1] && s_ti[t][k] < s_ti[t][k - 1])) {
                                float fv = s_tv[t][k - 1]; s_tv[t][k - 1] = s_tv[t][k]; s_tv[t][k] = fv;
                                int32_t fi = s_ti[t][k - 1]; s_ti[t][k - 1] = s_ti[t][k]; s_ti[t][k] = fi;
                            } else break;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const int my_chunk = chunk_offset + int(blockIdx.x);
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int t = idx >> 4, k = idx & 15;
        blk_v[(t * total_chunks + my_chunk) * 16 + k] = s_tv[t][k];
        blk_i[(t * total_chunks + my_chunk) * 16 + k] = s_ti[t][k];
    }
}

// K-Tile-Packed MatU3S8_MMA GEMM (100% Coalesced uint4 X loads for 3-bit MSE MLP Down!)
template <int NTILES, int EPILOGUE = 0>
static __global__ __launch_bounds__(128, 4) void k_gemm_u3s8_mma_2mt_sk4_kpk(
    const MatU3S8_MMA W,
    const uint4*  __restrict__ x_qpk,
    const float2* __restrict__ x_meta,
    void*         __restrict__ y_out,
    int T
) {
    constexpr int MAX_T = NTILES * 8;
    const int mt0  = blockIdx.x * 2;
    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int N       = W.rows;
    const int K       = W.cols;
    const int n_kg64  = K >> 6;
    const int n_kg128 = K >> 7;
    const bool has_m1 = ((mt0 + 1) * 16 < N);

    const uint4* lo0_b = W.w_lo2 + size_t(mt0) * size_t(n_kg128) * 32ULL;
    const uint2* hi0_b = W.w_hi1 + size_t(mt0) * size_t(n_kg128) * 32ULL;
    const half2* s0_b  = reinterpret_cast<const half2*>(W.scales) + size_t(mt0) * size_t(n_kg64) * 8ULL;
    const uint4* lo1_b = has_m1 ? (lo0_b + size_t(n_kg128) * 32ULL) : lo0_b;
    const uint2* hi1_b = has_m1 ? (hi0_b + size_t(n_kg128) * 32ULL) : hi0_b;
    const half2* s1_b  = has_m1 ? (s0_b  + size_t(n_kg64)  * 8ULL)  : s0_b;

    float a0[NTILES], a1[NTILES], a2[NTILES], a3[NTILES];
    float b0[NTILES], b1[NTILES], b2[NTILES], b3[NTILES];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        a0[ni] = a1[ni] = a2[ni] = a3[ni] = 0.0f;
        b0[ni] = b1[ni] = b2[ni] = b3[ni] = 0.0f;
    }

    const int k2_per_w = (n_kg128 + 3) >> 2;
    const int k2_beg   = wid * k2_per_w;
    const int k2_end   = min(n_kg128, k2_beg + k2_per_w);

    for (int k2 = k2_beg; k2 < k2_end; ++k2) {
        const uint4 lo0 = __ldcs(lo0_b + size_t(k2) * 32ULL + lane);
        const uint2 hi0 = __ldcs(hi0_b + size_t(k2) * 32ULL + lane);
        const uint4 lo1 = has_m1 ? __ldcs(lo1_b + size_t(k2) * 32ULL + lane) : make_uint4(0, 0, 0, 0);
        const uint2 hi1 = has_m1 ? __ldcs(hi1_b + size_t(k2) * 32ULL + lane) : make_uint2(0, 0);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kg = k2 * 2 + sub;
            const uint32_t lx0 = (sub == 0) ? lo0.x : lo0.z, ly0 = (sub == 0) ? lo0.y : lo0.w, hz0 = (sub == 0) ? hi0.x : hi0.y;
            const uint32_t lx1 = (sub == 0) ? lo1.x : lo1.z, ly1 = (sub == 0) ? lo1.y : lo1.w, hz1 = (sub == 0) ? hi1.x : hi1.y;
            const uint32_t p0_0 = ((lx0 >> 0) & 0x03030303u) | ((hz0 << 2) & 0x04040404u);
            const uint32_t p1_0 = ((lx0 >> 2) & 0x03030303u) | ((hz0 << 1) & 0x04040404u);
            const uint32_t p2_0 = ((lx0 >> 4) & 0x03030303u) | ((hz0 >> 0) & 0x04040404u);
            const uint32_t p3_0 = ((lx0 >> 6) & 0x03030303u) | ((hz0 >> 1) & 0x04040404u);
            const uint32_t p0_1 = ((ly0 >> 0) & 0x03030303u) | ((hz0 >> 2) & 0x04040404u);
            const uint32_t p1_1 = ((ly0 >> 2) & 0x03030303u) | ((hz0 >> 3) & 0x04040404u);
            const uint32_t p2_1 = ((ly0 >> 4) & 0x03030303u) | ((hz0 >> 4) & 0x04040404u);
            const uint32_t p3_1 = ((ly0 >> 6) & 0x03030303u) | ((hz0 >> 5) & 0x04040404u);

            const uint32_t q0_0 = ((lx1 >> 0) & 0x03030303u) | ((hz1 << 2) & 0x04040404u);
            const uint32_t q1_0 = ((lx1 >> 2) & 0x03030303u) | ((hz1 << 1) & 0x04040404u);
            const uint32_t q2_0 = ((lx1 >> 4) & 0x03030303u) | ((hz1 >> 0) & 0x04040404u);
            const uint32_t q3_0 = ((lx1 >> 6) & 0x03030303u) | ((hz1 >> 1) & 0x04040404u);
            const uint32_t q0_1 = ((ly1 >> 0) & 0x03030303u) | ((hz1 >> 2) & 0x04040404u);
            const uint32_t q1_1 = ((ly1 >> 2) & 0x03030303u) | ((hz1 >> 3) & 0x04040404u);
            const uint32_t q2_1 = ((ly1 >> 4) & 0x03030303u) | ((hz1 >> 4) & 0x04040404u);
            const uint32_t q3_1 = ((ly1 >> 6) & 0x03030303u) | ((hz1 >> 5) & 0x04040404u);

            const float2 s0 = __half22float2(__ldg(s0_b + size_t(kg) * 8ULL + gid));
            const float2 s1 = has_m1 ? __half22float2(__ldg(s1_b + size_t(kg) * 8ULL + gid)) : make_float2(0.0f, 0.0f);
            const uint4*  xpk_kg = x_qpk  + size_t(kg) * size_t(NTILES) * 32ULL + lane;
            const float2* xm_kg  = x_meta + size_t(kg) * ActI8_G64::kMetaMaxT;

            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint4  xb  = __ldg(xpk_kg + size_t(ni) * 32ULL);
                const float4 m01 = __ldg(reinterpret_cast<const float4*>(xm_kg + ni * 8 + tid4 * 2));
                const float xs0 = m01.x, b35_0 = m01.y * 0.4375f;
                const float xs1 = m01.z, b35_1 = m01.w * 0.4375f;
                int32_t c0, c1, c2, c3;
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, xb.x, xb.y);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, xb.z, xb.w);
                a0[ni] = fmaf(float(c0) - b35_0, s0.x * xs0, a0[ni]);
                a1[ni] = fmaf(float(c1) - b35_1, s0.x * xs1, a1[ni]);
                a2[ni] = fmaf(float(c2) - b35_0, s0.y * xs0, a2[ni]);
                a3[ni] = fmaf(float(c3) - b35_1, s0.y * xs1, a3[ni]);
                mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, xb.x, xb.y);
                mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, xb.z, xb.w);
                b0[ni] = fmaf(float(c0) - b35_0, s1.x * xs0, b0[ni]);
                b1[ni] = fmaf(float(c1) - b35_1, s1.x * xs1, b1[ni]);
                b2[ni] = fmaf(float(c2) - b35_0, s1.y * xs0, b2[ni]);
                b3[ni] = fmaf(float(c3) - b35_1, s1.y * xs1, b3[ni]);
            }
        }
    }

    __shared__ float sm[4][32][MAX_T];
    #pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = ni * 8 + tid4 * 2;
        sm[wid][gid][c0]          = a0[ni]; sm[wid][gid][c0 + 1]      = a1[ni];
        sm[wid][gid + 8][c0]      = a2[ni]; sm[wid][gid + 8][c0 + 1]  = a3[ni];
        sm[wid][gid + 16][c0]     = b0[ni]; sm[wid][gid + 16][c0 + 1] = b1[ni];
        sm[wid][gid + 24][c0]     = b2[ni]; sm[wid][gid + 24][c0 + 1] = b3[ni];
    }
    __syncthreads();

    const float so = W.s_out;
    const int total_out = 32 * T;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx & 31, t = idx >> 5, row = mt0 * 16 + r;
        if (row < N) {
            float v = (sm[0][r][t] + sm[1][r][t] + sm[2][r][t] + sm[3][r][t]) * so;
            const size_t out_idx = size_t(t) * size_t(N) + size_t(row);
            if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[out_idx] = v;
            else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[out_idx] = 20.0f * tanhf(v * 0.05f);
            else reinterpret_cast<half*>(y_out)[out_idx] = __float2half(v);
        }
    }
}

// Prefill 64x64 CTA MatU3S8_MMA GEMM (handles arbitrary T <= 512 using X.sc / X.bias8!)
template <int EPILOGUE = 0>
static __global__ __launch_bounds__(128, 3) void k_gemm_u3s8_mma_prefill(
    const MatU3S8_MMA W,
    const ActI8_G64   X,
    void* __restrict__ y_out,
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

    __shared__ __align__(16) int8_t s_Xq[64][80];
    __shared__ float s_Xsc[64];
    __shared__ float s_Xb35[64];

    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid  = lane >> 2, tid4 = lane & 3;
    const int mt0  = m_blk * 4 + (wid >> 1) * 2;
    const int wn_nt = (wid & 1) * 4;
    const int tok0 = n_blk * 64;
    const int K = W.cols, N = W.rows, n_kg64 = K >> 6, n_kg128 = K >> 7;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    const int x_chunk = tid & 3, x_r0 = tid >> 2;
    for (int k2 = 0; k2 < n_kg128; ++k2) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kg = k2 * 2 + sub;
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = x_r0 + rr * 32, g_tok = tok0 + r;
                int4 v = make_int4(0, 0, 0, 0);
                if (g_tok < T) {
                    v = __ldg(reinterpret_cast<const int4*>(X.q + size_t(g_tok) * size_t(K) + size_t(kg) * 64ULL + x_chunk * 16));
                }
                *reinterpret_cast<int4*>(&s_Xq[r][x_chunk * 16]) = v;
            }
            if (tid < 64) {
                const int g_tok = tok0 + tid;
                s_Xsc[tid]  = (g_tok < T) ? __half2float(__ldg(X.sc + size_t(g_tok) * size_t(n_kg64) + kg)) : 0.0f;
                s_Xb35[tid] = (g_tok < T) ? (float(__ldg(X.bias8 + size_t(g_tok) * size_t(n_kg64) + kg)) * 0.4375f) : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mt = mt0 + mi;
                if (mt * 16 >= N) continue;
                const uint4 lo = __ldcs(W.w_lo2 + (size_t(mt) * size_t(n_kg128) + size_t(k2)) * 32ULL + lane);
                const uint2 hi = __ldcs(W.w_hi1 + (size_t(mt) * size_t(n_kg128) + size_t(k2)) * 32ULL + lane);
                const uint32_t lx = (sub == 0) ? lo.x : lo.z, ly = (sub == 0) ? lo.y : lo.w, hz = (sub == 0) ? hi.x : hi.y;
                const uint32_t a0_0 = ((lx >> 0) & 0x03030303u) | ((hz << 2) & 0x04040404u);
                const uint32_t a1_0 = ((lx >> 2) & 0x03030303u) | ((hz << 1) & 0x04040404u);
                const uint32_t a2_0 = ((lx >> 4) & 0x03030303u) | ((hz >> 0) & 0x04040404u);
                const uint32_t a3_0 = ((lx >> 6) & 0x03030303u) | ((hz >> 1) & 0x04040404u);
                const uint32_t a0_1 = ((ly >> 0) & 0x03030303u) | ((hz >> 2) & 0x04040404u);
                const uint32_t a1_1 = ((ly >> 2) & 0x03030303u) | ((hz >> 3) & 0x04040404u);
                const uint32_t a2_1 = ((ly >> 4) & 0x03030303u) | ((hz >> 4) & 0x04040404u);
                const uint32_t a3_1 = ((ly >> 6) & 0x03030303u) | ((hz >> 5) & 0x04040404u);
                const float2 sw = __half22float2(__ldg(
                    reinterpret_cast<const half2*>(W.scales) + (size_t(mt) * size_t(n_kg64) + size_t(kg)) * 8ULL + gid));

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int sr = (wn_nt + ni) * 8 + gid;
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][0  + tid4 * 4]);
                    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][16 + tid4 * 4]);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][32 + tid4 * 4]);
                    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][48 + tid4 * 4]);
                    int32_t c0, c1, c2, c3;
                    mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                    mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                    const int sc0 = (wn_nt + ni) * 8 + tid4 * 2;
                    const float xs0 = s_Xsc[sc0], b0 = s_Xb35[sc0];
                    const float xs1 = s_Xsc[sc0 + 1], b1 = s_Xb35[sc0 + 1];
                    acc[mi][ni][0] = fmaf(float(c0) - b0, sw.x * xs0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(c1) - b1, sw.x * xs1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(c2) - b0, sw.y * xs0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(c3) - b1, sw.y * xs1, acc[mi][ni][3]);
                }
            }
            __syncthreads();
        }
    }

    const float so = W.s_out;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = (mt0 + mi) * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int t0 = tok0 + (wn_nt + ni) * 8 + tid4 * 2;
            const int t1 = t0 + 1;
            auto store_v = [&](int r, int t, float val) {
                if (r < N && t < T) {
                    float v = val * so;
                    const size_t oi = size_t(t) * size_t(N) + size_t(r);
                    if constexpr (EPILOGUE == 0) reinterpret_cast<float*>(y_out)[oi] = v;
                    else if constexpr (EPILOGUE == 1) reinterpret_cast<float*>(y_out)[oi] = 20.0f * tanhf(v * 0.05f);
                    else reinterpret_cast<half*>(y_out)[oi] = __float2half(v);
                }
            };
            store_v(r0, t0, acc[mi][ni][0]); store_v(r0, t1, acc[mi][ni][1]);
            store_v(r1, t0, acc[mi][ni][2]); store_v(r1, t1, acc[mi][ni][3]);
        }
    }
}

// Prefill fused MLP Gate+Up+SiLU for MatU3S8_MMA (T <= 512)!
static __global__ __launch_bounds__(128, 3) void k_mlp_gate_up_silu_u3s8_mma_prefill(
    const MatU3S8_MMA W_gate,
    const MatU3S8_MMA W_up,
    const ActI8_G64   X,
    half* __restrict__ mid_f16,
    int T
) {
    constexpr int GROUP_M = 8;
    const int num_m   = gridDim.x, num_n = gridDim.y;
    const int lin     = blockIdx.y * num_m + blockIdx.x;
    const int grp_sz  = GROUP_M * num_n, grp_id = lin / grp_sz, rem = lin - grp_id * grp_sz;
    const int first_m = grp_id * GROUP_M, gm = min(GROUP_M, num_m - first_m);
    const int m_blk   = first_m + (rem % gm), n_blk = rem / gm;

    __shared__ __align__(16) int8_t s_Xq[64][80];
    __shared__ float s_Xsc[64], s_Xb35[64];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int mt0 = m_blk * 2 + (wid >> 1); // 2 M-tiles = 32 rows per CTA (2 warps in M, 2 in N)
    const int wn_nt = (wid & 1) * 4;
    const int tok0 = n_blk * 64;
    const int K = W_gate.cols, N = W_gate.rows, n_kg64 = K >> 6, n_kg128 = K >> 7;

    float gacc[4][4], uacc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int e = 0; e < 4; ++e) gacc[ni][e] = uacc[ni][e] = 0.0f;

    const int x_chunk = tid & 3, x_r0 = tid >> 2;
    for (int k2 = 0; k2 < n_kg128; ++k2) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kg = k2 * 2 + sub;
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = x_r0 + rr * 32, g_tok = tok0 + r;
                int4 v = (g_tok < T) ? __ldg(reinterpret_cast<const int4*>(X.q + size_t(g_tok) * size_t(K) + size_t(kg) * 64ULL + x_chunk * 16)) : make_int4(0,0,0,0);
                *reinterpret_cast<int4*>(&s_Xq[r][x_chunk * 16]) = v;
            }
            if (tid < 64) {
                const int g_tok = tok0 + tid;
                s_Xsc[tid]  = (g_tok < T) ? __half2float(__ldg(X.sc + size_t(g_tok) * size_t(n_kg64) + kg)) : 0.0f;
                s_Xb35[tid] = (g_tok < T) ? (float(__ldg(X.bias8 + size_t(g_tok) * size_t(n_kg64) + kg)) * 0.4375f) : 0.0f;
            }
            __syncthreads();

            if (mt0 * 16 < N) {
                const uint4 glo = __ldcs(W_gate.w_lo2 + (size_t(mt0) * size_t(n_kg128) + size_t(k2)) * 32ULL + lane);
                const uint2 ghi = __ldcs(W_gate.w_hi1 + (size_t(mt0) * size_t(n_kg128) + size_t(k2)) * 32ULL + lane);
                const uint4 ulo = __ldcs(W_up.w_lo2   + (size_t(mt0) * size_t(n_kg128) + size_t(k2)) * 32ULL + lane);
                const uint2 uhi = __ldcs(W_up.w_hi1   + (size_t(mt0) * size_t(n_kg128) + size_t(k2)) * 32ULL + lane);
                const uint32_t glx = (sub == 0) ? glo.x : glo.z, gly = (sub == 0) ? glo.y : glo.w, ghz = (sub == 0) ? ghi.x : ghi.y;
                const uint32_t ulx = (sub == 0) ? ulo.x : ulo.z, uly = (sub == 0) ? ulo.y : ulo.w, uhz = (sub == 0) ? uhi.x : uhi.y;
                const uint32_t p0_0 = ((glx >> 0) & 0x03030303u) | ((ghz << 2) & 0x04040404u);
                const uint32_t p1_0 = ((glx >> 2) & 0x03030303u) | ((ghz << 1) & 0x04040404u);
                const uint32_t p2_0 = ((glx >> 4) & 0x03030303u) | ((ghz >> 0) & 0x04040404u);
                const uint32_t p3_0 = ((glx >> 6) & 0x03030303u) | ((ghz >> 1) & 0x04040404u);
                const uint32_t p0_1 = ((gly >> 0) & 0x03030303u) | ((ghz >> 2) & 0x04040404u);
                const uint32_t p1_1 = ((gly >> 2) & 0x03030303u) | ((ghz >> 3) & 0x04040404u);
                const uint32_t p2_1 = ((gly >> 4) & 0x03030303u) | ((ghz >> 4) & 0x04040404u);
                const uint32_t p3_1 = ((gly >> 6) & 0x03030303u) | ((ghz >> 5) & 0x04040404u);
                const uint32_t q0_0 = ((ulx >> 0) & 0x03030303u) | ((uhz << 2) & 0x04040404u);
                const uint32_t q1_0 = ((ulx >> 2) & 0x03030303u) | ((uhz << 1) & 0x04040404u);
                const uint32_t q2_0 = ((ulx >> 4) & 0x03030303u) | ((uhz >> 0) & 0x04040404u);
                const uint32_t q3_0 = ((ulx >> 6) & 0x03030303u) | ((uhz >> 1) & 0x04040404u);
                const uint32_t q0_1 = ((uly >> 0) & 0x03030303u) | ((uhz >> 2) & 0x04040404u);
                const uint32_t q1_1 = ((uly >> 2) & 0x03030303u) | ((uhz >> 3) & 0x04040404u);
                const uint32_t q2_1 = ((uly >> 4) & 0x03030303u) | ((uhz >> 4) & 0x04040404u);
                const uint32_t q3_1 = ((uly >> 6) & 0x03030303u) | ((uhz >> 5) & 0x04040404u);
                const float2 sg = __half22float2(__ldg(reinterpret_cast<const half2*>(W_gate.scales) + (size_t(mt0) * size_t(n_kg64) + size_t(kg)) * 8ULL + gid));
                const float2 su = __half22float2(__ldg(reinterpret_cast<const half2*>(W_up.scales)   + (size_t(mt0) * size_t(n_kg64) + size_t(kg)) * 8ULL + gid));

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int sr = (wn_nt + ni) * 8 + gid;
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][0  + tid4 * 4]);
                    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][16 + tid4 * 4]);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][32 + tid4 * 4]);
                    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_Xq[sr][48 + tid4 * 4]);
                    const int sc0 = (wn_nt + ni) * 8 + tid4 * 2;
                    const float xs0 = s_Xsc[sc0], b0 = s_Xb35[sc0];
                    const float xs1 = s_Xsc[sc0 + 1], b1 = s_Xb35[sc0 + 1];
                    int32_t c0, c1, c2, c3;
                    mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, p0_0, p1_0, p2_0, p3_0, b0_0, b1_0);
                    mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, p0_1, p1_1, p2_1, p3_1, b0_1, b1_1);
                    gacc[ni][0] = fmaf(float(c0) - b0, sg.x * xs0, gacc[ni][0]);
                    gacc[ni][1] = fmaf(float(c1) - b1, sg.x * xs1, gacc[ni][1]);
                    gacc[ni][2] = fmaf(float(c2) - b0, sg.y * xs0, gacc[ni][2]);
                    gacc[ni][3] = fmaf(float(c3) - b1, sg.y * xs1, gacc[ni][3]);
                    mma_m16n8k32_u8s8_zero(c0, c1, c2, c3, q0_0, q1_0, q2_0, q3_0, b0_0, b1_0);
                    mma_m16n8k32_u8s8_acc (c0, c1, c2, c3, q0_1, q1_1, q2_1, q3_1, b0_1, b1_1);
                    uacc[ni][0] = fmaf(float(c0) - b0, su.x * xs0, uacc[ni][0]);
                    uacc[ni][1] = fmaf(float(c1) - b1, su.x * xs1, uacc[ni][1]);
                    uacc[ni][2] = fmaf(float(c2) - b0, su.y * xs0, uacc[ni][2]);
                    uacc[ni][3] = fmaf(float(c3) - b1, su.y * xs1, uacc[ni][3]);
                }
            }
            __syncthreads();
        }
    }

    const float so_g = W_gate.s_out, so_u = W_up.s_out;
    const int r0 = mt0 * 16 + gid, r1 = r0 + 8;
    auto put = [&](int r, int t, float gv, float uv) {
        if (r < N && t < T) {
            float g = gv * so_g, u = uv * so_u;
            mid_f16[size_t(t) * size_t(N) + size_t(r)] = __float2half((g / (1.0f + expf(-g))) * u);
        }
    };
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int t0 = tok0 + (wn_nt + ni) * 8 + tid4 * 2;
        put(r0, t0,     gacc[ni][0], uacc[ni][0]);
        put(r0, t0 + 1, gacc[ni][1], uacc[ni][1]);
        put(r1, t0,     gacc[ni][2], uacc[ni][2]);
        put(r1, t0 + 1, gacc[ni][3], uacc[ni][3]);
    }
}

} // namespace glimmer
