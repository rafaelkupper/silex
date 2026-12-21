#include "glimmer_vision.hpp"
#include "glimmer_nvfp4.cuh"
#include "../safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>

#if defined(__CUDACC__)
#pragma nv_diag_suppress 550
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "../third_party/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#if defined(__CUDACC__)
#pragma nv_diag_default 550
#endif

namespace glimmer {

// =============================================================================
// Host Image Preprocessing (Exact MuseGlimmerImageProcessor Port)
// =============================================================================

void glimmer_smart_resize(
    int height, int width, int patch_size, int max_tokens,
    int& out_h, int& out_w
) {
    const double ideal_h0 = double(height) / double(patch_size);
    const double ideal_w0 = double(width)  / double(patch_size);
    const double ratio = (ideal_h0 > 0.0) ? (ideal_w0 / ideal_h0) : 1.0;
    double ideal_h = ideal_h0;
    double ideal_w = ideal_w0;
    if (ideal_h * ideal_w > double(max_tokens)) {
        ideal_h = std::sqrt(double(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }

    const int h_cands[2] = { int(std::floor(ideal_h)), int(std::ceil(ideal_h)) };
    const int w_cands[2] = { int(std::floor(ideal_w)), int(std::ceil(ideal_w)) };
    const double target_ratio = (width > 0) ? (double(height) / double(width)) : 1.0;

    int best_h = 0, best_w = 0;
    double best_err = 1e30;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int ph = h_cands[i];
            int pw = w_cands[j];
            if (ph >= 1 && pw >= 1 && int64_t(ph) * int64_t(pw) <= int64_t(max_tokens)) {
                double err = std::fabs(double(ph) / double(pw) - target_ratio);
                if (err < best_err) {
                    best_err = err;
                    best_h = ph;
                    best_w = pw;
                }
            }
        }
    }
    if (best_h == 0 || best_w == 0) {
        best_h = std::max(1, int(std::llround(ideal_h)));
        best_w = std::max(1, int(std::llround(ideal_w)));
    }
    out_h = best_h * patch_size;
    out_w = best_w * patch_size;
}

namespace {

struct BilinearTap {
    int start = 0;
    int count = 0;
    int weight_offset = 0;
};

static inline double lanczos3_kernel(double x) {
    constexpr double kPi = 3.14159265358979323846;
    x = std::fabs(x);
    if (x < 1e-8) return 1.0;
    if (x >= 3.0) return 0.0;
    const double px = kPi * x;
    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
}

// Separable Lanczos-3 resampling (matching PIL.Image.Resampling.LANCZOS / resample=1)
static void build_lanczos3_taps(
    int src_len, int dst_len,
    std::vector<BilinearTap>& taps,
    std::vector<float>& weights
) {
    taps.resize(size_t(dst_len));
    weights.clear();
    const double scale = double(src_len) / double(dst_len);
    const double filterscale = (scale > 1.0) ? scale : 1.0;
    const double support = 3.0 * filterscale;
    const double inv_scale = 1.0 / filterscale;
    for (int j = 0; j < dst_len; ++j) {
        const double center = (double(j) + 0.5) * scale;
        int left  = std::max(0, int(std::floor(center - support)));
        int right = std::min(src_len, int(std::ceil(center + support)));
        if (left >= right) {
            left = std::clamp(int(std::floor(center)), 0, src_len - 1);
            right = left + 1;
        }
        BilinearTap t;
        t.start = left;
        t.count = right - left;
        t.weight_offset = int(weights.size());
        double sum = 0.0;
        for (int i = left; i < right; ++i) {
            double x = ((double(i) + 0.5) - center) * inv_scale;
            double w = lanczos3_kernel(x);
            weights.push_back(float(w));
            sum += w;
        }
        if (sum > 0.0) {
            const float inv = float(1.0 / sum);
            for (int k = 0; k < t.count; ++k) weights[size_t(t.weight_offset + k)] *= inv;
        } else {
            weights[size_t(t.weight_offset)] = 1.0f;
        }
        taps[size_t(j)] = t;
    }
}

static void resize_rgb_lanczos3(
    const uint8_t* src, int src_w, int src_h,
    int dst_w, int dst_h,
    std::vector<float>& dst_rgb_f32 // [dst_h, dst_w, 3], values in [0, 255]
) {
    std::vector<BilinearTap> tx, ty;
    std::vector<float> wx, wy;
    build_lanczos3_taps(src_w, dst_w, tx, wx);
    build_lanczos3_taps(src_h, dst_h, ty, wy);

    // Horizontal pass: [src_h, dst_w, 3]
    std::vector<float> tmp(size_t(src_h) * size_t(dst_w) * 3ULL, 0.0f);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + size_t(y) * size_t(src_w) * 3ULL;
        float* drow = tmp.data() + size_t(y) * size_t(dst_w) * 3ULL;
        for (int x = 0; x < dst_w; ++x) {
            const BilinearTap& t = tx[size_t(x)];
            const float* wptr = wx.data() + t.weight_offset;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < t.count; ++k) {
                const float w = wptr[k];
                const uint8_t* px = srow + size_t(t.start + k) * 3ULL;
                r += w * float(px[0]);
                g += w * float(px[1]);
                b += w * float(px[2]);
            }
            drow[size_t(x) * 3ULL + 0] = std::clamp(std::nearbyintf(r), 0.0f, 255.0f);
            drow[size_t(x) * 3ULL + 1] = std::clamp(std::nearbyintf(g), 0.0f, 255.0f);
            drow[size_t(x) * 3ULL + 2] = std::clamp(std::nearbyintf(b), 0.0f, 255.0f);
        }
    }

    // Vertical pass: [dst_h, dst_w, 3]
    dst_rgb_f32.resize(size_t(dst_h) * size_t(dst_w) * 3ULL);
    for (int y = 0; y < dst_h; ++y) {
        const BilinearTap& t = ty[size_t(y)];
        const float* wptr = wy.data() + t.weight_offset;
        float* drow = dst_rgb_f32.data() + size_t(y) * size_t(dst_w) * 3ULL;
        std::memset(drow, 0, size_t(dst_w) * 3ULL * sizeof(float));
        for (int k = 0; k < t.count; ++k) {
            const float w = wptr[k];
            const float* srow = tmp.data() + size_t(t.start + k) * size_t(dst_w) * 3ULL;
            const size_t n = size_t(dst_w) * 3ULL;
            for (size_t i = 0; i < n; ++i) drow[i] += w * srow[i];
        }
    }
}

} // namespace

bool glimmer_preprocess_rgb(
    const uint8_t* rgb, int width, int height,
    int max_image_tokens,
    VisionPreprocessResult& out,
    std::string& err
) {
    if (!rgb || width <= 0 || height <= 0) {
        err = "invalid image dimensions";
        return false;
    }
    if (max_image_tokens <= 0 || max_image_tokens > GlimmerVisionConfig::kMaxImageTokens) {
        max_image_tokens = GlimmerVisionConfig::kMaxImageTokens;
    }

    int target_h = 0, target_w = 0;
    const int merge_patch = GlimmerVisionConfig::kPatchSize * GlimmerVisionConfig::kMergeSize; // 28
    glimmer_smart_resize(height, width, merge_patch, max_image_tokens, target_h, target_w);

    std::vector<float> resized;
    if (target_h == height && target_w == width) {
        resized.resize(size_t(height) * size_t(width) * 3ULL);
        for (size_t i = 0; i < resized.size(); ++i) resized[i] = float(rgb[i]);
    } else {
        resize_rgb_lanczos3(rgb, width, height, target_w, target_h, resized);
    }

    // Clamp to [0, 255] like uint8 torchvision resize output, then normalize: (x / 255 - 0.5) / 0.5
    constexpr float kScale = 2.0f / 255.0f;
    for (float& v : resized) {
        float c = std::clamp(std::nearbyintf(v), 0.0f, 255.0f);
        v = c * kScale - 1.0f;
    }

    const int P = GlimmerVisionConfig::kPatchSize;      // 14
    const int T = GlimmerVisionConfig::kTemporalPatch;  // 2
    const int grid_h = target_h / P;
    const int grid_w = target_w / P;
    const int n_patches = grid_h * grid_w;
    const int patch_dim = GlimmerVisionConfig::kPatchDim; // 1176

    out.grid_t = 1;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.n_patches = n_patches;
    out.n_img_tokens = (grid_h / GlimmerVisionConfig::kMergeSize) * (grid_w / GlimmerVisionConfig::kMergeSize);
    out.pixel_values.resize(size_t(n_patches) * size_t(patch_dim));

    for (int gh = 0; gh < grid_h; ++gh) {
        for (int gw = 0; gw < grid_w; ++gw) {
            float* dst = out.pixel_values.data() + size_t(gh * grid_w + gw) * size_t(patch_dim);
            // Layout: (temporal=2, channel=3, ph=14, pw=14), with t=0 and t=1 identical for images.
            for (int c = 0; c < 3; ++c) {
                for (int ph = 0; ph < P; ++ph) {
                    const int py = gh * P + ph;
                    for (int pw = 0; pw < P; ++pw) {
                        const int px = gw * P + pw;
                        const float val = resized[(size_t(py) * size_t(target_w) + size_t(px)) * 3ULL + size_t(c)];
                        const size_t off0 = (size_t(c) * size_t(P) + size_t(ph)) * size_t(P) + size_t(pw);
                        dst[off0] = val;
                        if (T == 2) dst[size_t(3 * P * P) + off0] = val;
                    }
                }
            }
        }
    }
    return true;
}

bool glimmer_preprocess_image_file(
    const std::string& path,
    int max_image_tokens,
    VisionPreprocessResult& out,
    std::string& err
) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open image file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || sz > (64LL << 20)) {
        err = "invalid image file size";
        return false;
    }
    f.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        err = "failed reading image file";
        return false;
    }

    int w = 0, h = 0, comp = 0;
    stbi_uc* pixels = stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &comp, 3);
    if (!pixels) {
        const char* reason = stbi_failure_reason();
        err = std::string("image decode failed (PNG/JPEG/BMP/GIF supported): ") + (reason ? reason : "unknown");
        return false;
    }
    const bool ok = glimmer_preprocess_rgb(pixels, w, h, max_image_tokens, out, err);
    stbi_image_free(pixels);
    return ok;
}

bool glimmer_write_sve1(
    const std::string& path,
    const float* embeds,
    int n_tokens,
    int grid_x,
    int grid_y,
    int n_embd,
    std::string& err
) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot create SVE1 output file: " + path;
        return false;
    }
    const char magic[4] = { 'S', 'V', 'E', '1' };
    const uint32_t hdr[4] = {
        uint32_t(n_tokens), uint32_t(grid_x), uint32_t(grid_y), uint32_t(n_embd)
    };
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(hdr), 16);
    f.write(reinterpret_cast<const char*>(embeds), std::streamsize(size_t(n_tokens) * size_t(n_embd) * sizeof(float)));
    if (!f) {
        err = "failed writing SVE1 output file";
        return false;
    }
    return true;
}

// =============================================================================
// CUDA Kernels for Muse-Glimmer Vision Encoder
// =============================================================================

namespace {

#define VIS_CUDA_CHECK(call) do {                                            \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        err = std::string("CUDA error at ") + __FILE__ + ":" +               \
              std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);      \
        return false;                                                        \
    }                                                                        \
} while (0)

__device__ __forceinline__ float vis_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float val;
    if (e == 0u) {
        val = float(m) * (1.0f / 512.0f); // m * 2^-9
    } else {
        uint32_t f32_bits = ((e + 120u) << 23) | (m << 20);
        val = __uint_as_float(f32_bits);
    }
    return s ? -val : val;
}

__device__ __forceinline__ float vis_ue8m0_to_f32(uint8_t e8m0) {
    if (e8m0 == 255u) return 0.0f;
    if (e8m0 == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float(uint32_t(e8m0) << 23);
}

__device__ __forceinline__ float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// =============================================================================
// Unified 64x64 SM86 mma.m16n8k16.f32 GEMM (FP16 weights OR MXFP8 weights)
// Computes: Y[M, N] = Act(X[M, K] @ W[N, K]^T + bias[N]) + residual[M, N]
//   - MODE == 0: W is FP16 [N, K] (K can be any positive integer)
//   - MODE == 1: W is MXFP8 uint8 [N, K] + UE8M0 uint8 [N, K/32] (K % 32 == 0)
//   - ACT  == 0: none, ACT == 1: exact GELU
//   - ADD_RES == 0: overwrite Y, ADD_RES == 1: Y += output
// =============================================================================
template <int MODE, int ACT, int ADD_RES, typename OutT = half>
__global__ void __launch_bounds__(128)
k_vis_gemm_64x64(
    const half* __restrict__ X,         // [M, K]
    const void* __restrict__ W_raw,     // FP16 [N, K] or uint8 FP8 [N, K]
    const uint8_t* __restrict__ W_sc,   // MXFP8 UE8M0 [N, K/32] or nullptr
    const float* __restrict__ bias,     // [N] or nullptr
    OutT* __restrict__ Y,               // [M, N]
    int M, int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int STRIDE = 40; // multiple of 8 halfs, bank-conflict free

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0 or 32
    const int wn = (warp & 1)  * 32; // 0 or 32

    __shared__ half As[BM][STRIDE];
    __shared__ half Bs[BN][STRIDE];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const half*    W_f16 = (MODE == 0) ? reinterpret_cast<const half*>(W_raw) : nullptr;
    const uint8_t* W_fp8 = (MODE == 1) ? reinterpret_cast<const uint8_t*>(W_raw) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load X tile [64, 32]: 128 threads -> 16 elements per thread (2 threads per row)
        {
            const int r = tid >> 1;          // 0..63
            const int half_seg = tid & 1;    // 0 or 1 (k = 0..15 or 16..31)
            const int gm = m0 + r;
            const int gk = k0 + half_seg * 16;
            if (gm < M && gk + 16 <= K) {
                const uint4* src = reinterpret_cast<const uint4*>(X + size_t(gm) * size_t(K) + gk);
                uint4* dst = reinterpret_cast<uint4*>(&As[r][half_seg * 16]);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    As[r][half_seg * 16 + kk] = (gm < M && gk + kk < K)
                        ? X[size_t(gm) * size_t(K) + gk + kk]
                        : __float2half(0.0f);
                }
            }
        }

        // Load W tile [64, 32] into Bs[64][32]
        {
            const int r = tid >> 1;          // 0..63
            const int half_seg = tid & 1;    // 0 or 1
            const int gn = n0 + r;
            const int gk = k0 + half_seg * 16;
            if constexpr (MODE == 0) {
                if (gn < N && gk + 16 <= K) {
                    const uint4* src = reinterpret_cast<const uint4*>(W_f16 + size_t(gn) * size_t(K) + gk);
                    uint4* dst = reinterpret_cast<uint4*>(&Bs[r][half_seg * 16]);
                    dst[0] = src[0];
                    dst[1] = src[1];
                } else {
                    #pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        Bs[r][half_seg * 16 + kk] = (gn < N && gk + kk < K)
                            ? W_f16[size_t(gn) * size_t(K) + gk + kk]
                            : __float2half(0.0f);
                    }
                }
            } else {
                // MXFP8: 1 UE8M0 scale per 32 weights -> identical across k0..k0+31
                if (gn < N) {
                    const float sc = vis_ue8m0_to_f32(W_sc[size_t(gn) * size_t(K >> 5) + (k0 >> 5)]);
                    const uint4 raw = *reinterpret_cast<const uint4*>(W_fp8 + size_t(gn) * size_t(K) + gk);
                    const uint32_t words[4] = { raw.x, raw.y, raw.z, raw.w };
                    half* dst = &Bs[r][half_seg * 16];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t v = words[w];
                        dst[w * 4 + 0] = __float2half(vis_fp8_e4m3_to_f32(uint8_t(v & 0xFFu)) * sc);
                        dst[w * 4 + 1] = __float2half(vis_fp8_e4m3_to_f32(uint8_t((v >> 8) & 0xFFu)) * sc);
                        dst[w * 4 + 2] = __float2half(vis_fp8_e4m3_to_f32(uint8_t((v >> 16) & 0xFFu)) * sc);
                        dst[w * 4 + 3] = __float2half(vis_fp8_e4m3_to_f32(uint8_t((v >> 24) & 0xFFu)) * sc);
                    }
                } else {
                    #pragma unroll
                    for (int kk = 0; kk < 16; ++kk) Bs[r][half_seg * 16 + kk] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 2 K=16 MMA steps
        const int gid  = lane >> 2;
        const int tid4 = lane & 3;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = wm + mi * 16;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&As[rm + gid][koff + tid4 * 2]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&As[rm + gid + 8][koff + tid4 * 2]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&As[rm + gid][koff + 8 + tid4 * 2]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&As[rm + gid + 8][koff + 8 + tid4 * 2]);
            }
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rn = wn + ni * 8;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&Bs[rn + gid][koff + tid4 * 2]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&Bs[rn + gid][koff + 8 + tid4 * 2]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                          "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                          "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                    );
                }
            }
        }
        __syncthreads();
    }

    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm + mi * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n0 + wn + ni * 8 + tid4 * 2;
            const int c1 = c0 + 1;
            const float b0 = (bias && c0 < N) ? bias[c0] : 0.0f;
            const float b1 = (bias && c1 < N) ? bias[c1] : 0.0f;

            auto finalize = [&](int rr, int cc, float v, float bv) {
                if (rr < M && cc < N) {
                    v += bv;
                    if constexpr (ACT == 1) v = vis_gelu_exact(v);
                    OutT* p = Y + size_t(rr) * size_t(N) + cc;
                    if constexpr (std::is_same_v<OutT, float>) {
                        if constexpr (ADD_RES == 1) *p += v;
                        else *p = v;
                    } else {
                        if constexpr (ADD_RES == 1) v += __half2float(*p);
                        *p = __float2half(v);
                    }
                }
            };
            finalize(r0, c0, acc[mi][ni][0], b0);
            finalize(r0, c1, acc[mi][ni][1], b1);
            finalize(r1, c0, acc[mi][ni][2], b0);
            finalize(r1, c1, acc[mi][ni][3], b1);
        }
    }
}

// Convert host/device FP32 [M, K] -> FP16 [M, K]
__global__ void k_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Add bilinearly interpolated position embedding (align_corners=False, matching MuseGlimmer)
// to patch_embeds [n_patches, 1536] (FP32)
__global__ void k_add_bilinear_pos_embed(
    float* __restrict__ emb,           // [grid_h * grid_w, 1536]
    const float* __restrict__ table,   // [32 * 32, 1536]
    int grid_h, int grid_w
) {
    const int p = blockIdx.x;
    const int r = p / grid_w;
    const int c = p % grid_w;
    const int d = threadIdx.x;

    // Exact match to transformers.vision_utils._interpolation_axis_taps_weights(..., align_corners=False)
    const float src_r = (float(r) + 0.5f) * 32.0f / float(grid_h) - 0.5f;
    const float src_c = (float(c) + 0.5f) * 32.0f / float(grid_w) - 0.5f;
    const float fr = floorf(src_r);
    const float fc = floorf(src_c);
    const int r0 = min(max(int(fr),     0), 31);
    const int r1 = min(max(int(fr) + 1, 0), 31);
    const int c0 = min(max(int(fc),     0), 31);
    const int c1 = min(max(int(fc) + 1, 0), 31);
    const float wr0 = fmaxf(0.0f, 1.0f - fabsf(src_r - fr));
    const float wr1 = fmaxf(0.0f, 1.0f - fabsf(src_r - (fr + 1.0f)));
    const float wc0 = fmaxf(0.0f, 1.0f - fabsf(src_c - fc));
    const float wc1 = fmaxf(0.0f, 1.0f - fabsf(src_c - (fc + 1.0f)));

    const float w00 = wr0 * wc0;
    const float w01 = wr0 * wc1;
    const float w10 = wr1 * wc0;
    const float w11 = wr1 * wc1;

    const float* t00 = table + size_t(r0 * 32 + c0) * 1536ULL;
    const float* t01 = table + size_t(r0 * 32 + c1) * 1536ULL;
    const float* t10 = table + size_t(r1 * 32 + c0) * 1536ULL;
    const float* t11 = table + size_t(r1 * 32 + c1) * 1536ULL;
    float* row = emb + size_t(p) * 1536ULL;

    for (int i = d; i < 1536; i += blockDim.x) {
        row[i] += w00 * t00[i] + w01 * t01[i] + w10 * t10[i] + w11 * t11[i];
    }
}

// Standard LayerNorm (two-pass mean + centered variance, eps=1e-5)
// reading FP32 [M, 1536] -> writing FP16 [M, 1536]
__global__ void k_vis_layernorm_1536(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    half* __restrict__ y,
    int M, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + size_t(row) * 1536ULL;
    half* yr = y + size_t(row) * 1536ULL;

    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < 1536; i += blockDim.x) sum += xr[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0.0f;
        for (int wi = 0; wi < nw; ++wi) ts += sm[wi];
        sm[0] = ts * (1.0f / 1536.0f);
    }
    __syncthreads();
    const float mean = sm[0];

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < 1536; i += blockDim.x) {
        float d = xr[i] - mean;
        var_sum += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var_sum += __shfl_down_sync(0xFFFFFFFFu, var_sum, off);
    if (lane == 0) sm[warp] = var_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tv = 0.0f;
        for (int wi = 0; wi < nw; ++wi) tv += sm[wi];
        sm[0] = rsqrtf(tv * (1.0f / 1536.0f) + eps);
    }
    __syncthreads();
    const float inv_std = sm[0];

    for (int i = threadIdx.x; i < 1536; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std * w[i] + b[i];
        yr[i] = __float2half(v);
    }
}

// Gather rows: dst[i, :] = src[indices[i], :] (supports half->float or float->float)
template <typename SrcT>
__global__ void k_gather_rows_f32(
    const SrcT* __restrict__ src,
    const int* __restrict__ indices,
    float* __restrict__ dst,
    int M, int D
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int src_row = indices[row];
    const SrcT* sp = src + size_t(src_row) * size_t(D);
    float* dp = dst + size_t(row) * size_t(D);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        if constexpr (std::is_same_v<SrcT, half>) dp[i] = __half2float(sp[i]);
        else dp[i] = sp[i];
    }
}

// Apply 2D Vision RoPE in-place to Q and K ([M, 16, 96])
// cos_sin: [M, 48] float2 = (cos, sin), where [0..23] = freq_w, [24..47] = freq_h
__global__ void k_vis_rope_qk(
    half* __restrict__ Q,
    half* __restrict__ K,
    const float2* __restrict__ cos_sin,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int h = threadIdx.y; // 0..15
    const int j = threadIdx.x; // 0..47 (pairs j and j+48)
    const float2 cs = cos_sin[size_t(tok) * 48ULL + size_t(j)];
    const float c = cs.x;
    const float s = cs.y;

    const size_t base = (size_t(tok) * 16ULL + size_t(h)) * 96ULL;
    float q0 = __half2float(Q[base + j]);
    float q1 = __half2float(Q[base + j + 48]);
    Q[base + j]      = __float2half(q0 * c - q1 * s);
    Q[base + j + 48] = __float2half(q1 * c + q0 * s);

    float k0 = __half2float(K[base + j]);
    float k1 = __half2float(K[base + j + 48]);
    K[base + j]      = __float2half(k0 * c - k1 * s);
    K[base + j + 48] = __float2half(k1 * c + k0 * s);
}

// Non-causal Varlen FlashAttention for Vision:
// Q, K, V, O: [M, 16, 96] (stride between tokens = 1536)
// seg_id[tok] -> segment index, cu_seqlens[seg..seg+1] gives [k_start, k_end)
// Grid: (M, 16), Block: 32 threads (1 warp per (token, head)) -> each lane holds 3 dims (0..95)
__global__ void k_vis_varlen_attn(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    const int* __restrict__ seg_start, // [M]
    const int* __restrict__ seg_end,   // [M]
    int M
) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y; // 0..15
    if (tok >= M) return;
    const int lane = threadIdx.x; // 0..31

    const int ks = seg_start[tok];
    const int ke = seg_end[tok];
    constexpr float kScale = 0.10206207261596575409f; // 1 / sqrt(96)

    const half* qp = Q + (size_t(tok) * 16ULL + size_t(h)) * 96ULL;
    const float q0 = __half2float(qp[lane])      * kScale;
    const float q1 = __half2float(qp[lane + 32]) * kScale;
    const float q2 = __half2float(qp[lane + 64]) * kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int kv = ks; kv < ke; ++kv) {
        const half* kp = K + (size_t(kv) * 16ULL + size_t(h)) * 96ULL;
        float dot = q0 * __half2float(kp[lane])
                  + q1 * __half2float(kp[lane + 32])
                  + q2 * __half2float(kp[lane + 64]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p     = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;

        const half* vp = V + (size_t(kv) * 16ULL + size_t(h)) * 96ULL;
        o0 = o0 * alpha + p * __half2float(vp[lane]);
        o1 = o1 * alpha + p * __half2float(vp[lane + 32]);
        o2 = o2 * alpha + p * __half2float(vp[lane + 64]);
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    half* op = O + (size_t(tok) * 16ULL + size_t(h)) * 96ULL;
    op[lane]      = __float2half(o0 * inv_l);
    op[lane + 32] = __float2half(o1 * inv_l);
    op[lane + 64] = __float2half(o2 * inv_l);
}

// Add bias + exact GELU in-place on [M, N] (used after NVFP4 mlp.fc1)
__global__ void k_vis_bias_gelu_f16(
    half* __restrict__ X,
    const float* __restrict__ bias,
    int M, int N
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * size_t(N);
    if (idx >= total) return;
    const int col = int(idx % size_t(N));
    float v = __half2float(X[idx]) + bias[col];
    X[idx] = __float2half(vis_gelu_exact(v));
}

// Exact MuseGlimmer pixel_shuffle:
// [grid_h * grid_w, 1536] -> [(grid_h/2)*(grid_w/2), 6144]
// With permute(0, 2, 1): out[tok, d*4 + {0,1,2,3}] = {p0[d], p1[d], p2[d], p3[d]}
__global__ void k_vis_pixel_shuffle(
    const half* __restrict__ in,
    half* __restrict__ out,
    int grid_h, int grid_w
) {
    const int out_w = grid_w / 2;
    const int tok = blockIdx.x;
    const int bh = tok / out_w;
    const int bw = tok % out_w;

    const int p0 = (2 * bh)     * grid_w + (2 * bw);
    const int p1 = (2 * bh)     * grid_w + (2 * bw + 1);
    const int p2 = (2 * bh + 1) * grid_w + (2 * bw);
    const int p3 = (2 * bh + 1) * grid_w + (2 * bw + 1);

    const half* r0 = in + size_t(p0) * 1536ULL;
    const half* r1 = in + size_t(p1) * 1536ULL;
    const half* r2 = in + size_t(p2) * 1536ULL;
    const half* r3 = in + size_t(p3) * 1536ULL;
    half* dst = out + size_t(tok) * 6144ULL;

    for (int d = threadIdx.x; d < 1536; d += blockDim.x) {
        dst[d * 4 + 0] = r0[d];
        dst[d * 4 + 1] = r1[d];
        dst[d * 4 + 2] = r2[d];
        dst[d * 4 + 3] = r3[d];
    }
}

// Weightless RMSNorm on [M, 6656] (FP16 -> FP32)
__global__ void k_vis_perception_rmsnorm_f32(
    const half* __restrict__ in,
    float* __restrict__ out,
    int M, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const half* xr = in + size_t(row) * 6656ULL;
    float* yr = out + size_t(row) * 6656ULL;

    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < 6656; i += blockDim.x) {
        float v = __half2float(xr[i]);
        sum2 += v * v;
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum2 += __shfl_down_sync(0xFFFFFFFFu, sum2, off);
    if (lane == 0) sm[warp] = sum2;
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int wi = 0; wi < nw; ++wi) ts += sm[wi];
        sm[0] = rsqrtf(ts * (1.0f / 6656.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    for (int i = threadIdx.x; i < 6656; i += blockDim.x) {
        yr[i] = __half2float(xr[i]) * inv_rms;
    }
}

// Convert FP16 [N] -> FP32 [N] (for optional parity dumps)
__global__ void k_f16_to_f32(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// =============================================================================
// Weight Storage Structures
// =============================================================================

struct VisMXFP8Mat {
    uint8_t* w = nullptr;  // [N, K] FP8 E4M3FN
    uint8_t* sc = nullptr; // [N, K/32] UE8M0
    float*   b = nullptr;  // [N] FP32
    int N = 0, K = 0;
};

struct VisLayerWeights {
    float* norm1_w = nullptr;
    float* norm1_b = nullptr;
    float* norm2_w = nullptr;
    float* norm2_b = nullptr;

    VisMXFP8Mat q_proj;
    VisMXFP8Mat k_proj;
    VisMXFP8Mat v_proj;
    VisMXFP8Mat proj;

    MatNVFP4_MMA fc1;
    float*       fc1_b = nullptr;

    VisMXFP8Mat  fc2;
};

static bool load_tensor_to_f32_vec(
    q4::SafetensorsModel& st,
    const std::string& name,
    size_t expected_elems,
    std::vector<float>& out,
    std::string& err
) {
    const q4::StTensorView* t = st.find(name, err);
    if (!t) { err = "missing vision tensor: " + name; return false; }
    size_t elems = 1;
    for (int64_t d : t->shape) elems *= size_t(d);
    if (elems != expected_elems) {
        err = "unexpected element count for " + name + " (" + std::to_string(elems) + " != " + std::to_string(expected_elems) + ")";
        return false;
    }
    out.resize(elems);
    if (t->dtype == q4::StDtype::F32) {
        std::memcpy(out.data(), t->data, elems * sizeof(float));
    } else if (t->dtype == q4::StDtype::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
        for (size_t i = 0; i < elems; ++i) {
            uint32_t u = uint32_t(src[i]) << 16;
            std::memcpy(&out[i], &u, sizeof(float));
        }
    } else if (t->dtype == q4::StDtype::F16) {
        const __half* src = reinterpret_cast<const __half*>(t->data);
        for (size_t i = 0; i < elems; ++i) out[i] = __half2float(src[i]);
    } else {
        err = "unsupported float dtype for " + name;
        return false;
    }
    return true;
}

static bool load_tensor_to_f16_vec(
    q4::SafetensorsModel& st,
    const std::string& name,
    size_t expected_elems,
    std::vector<half>& out,
    std::string& err
) {
    std::vector<float> tmp;
    if (!load_tensor_to_f32_vec(st, name, expected_elems, tmp, err)) return false;
    out.resize(expected_elems);
    for (size_t i = 0; i < expected_elems; ++i) out[i] = __float2half(tmp[i]);
    return true;
}

} // namespace

struct GlimmerVisionEncoder::Impl {
    cudaStream_t stream = nullptr;
    void* arena_ptr = nullptr;
    size_t arena_bytes = 0;

    // Static weights (all point inside arena_ptr)
    half*  patch_emb_w = nullptr;   // [1536, 1176]
    float* pos_emb_tbl = nullptr;   // [1024, 1536]
    float* ln_pre_w    = nullptr;   // [1536]
    float* ln_pre_b    = nullptr;   // [1536]
    float* ln_post_w   = nullptr;   // [1536]
    float* ln_post_b   = nullptr;   // [1536]

    VisLayerWeights layers[GlimmerVisionConfig::kNumLayers];

    half* adapter_fc1_w = nullptr;  // [4096, 6144]
    half* adapter_fc2_w = nullptr;  // [4096, 4096]
    half* vision_proj_w = nullptr;  // [6656, 4096]

    // Dynamic activation workspace (reallocated only if a larger image arrives)
    int cap_patches = 0;
    float*  d_pv_f32     = nullptr; // [cap_patches, 1176]
    half*   d_pv_f16     = nullptr; // [cap_patches, 1176]
    float*  d_h0         = nullptr; // [cap_patches, 1536] FP32 residual stream (avoids L49 FP16 >65504 overflow!)
    float*  d_h1         = nullptr; // [cap_patches, 1536] FP32 scratch for unshuffle
    half*   d_norm       = nullptr; // [cap_patches, 1536]
    half*   d_q          = nullptr; // [cap_patches, 1536]
    half*   d_k          = nullptr; // [cap_patches, 1536]
    half*   d_v          = nullptr; // [cap_patches, 1536]
    half*   d_attn_out   = nullptr; // [cap_patches, 1536]
    half*   d_mlp_mid    = nullptr; // [cap_patches, 8960]
    int*    d_win_idx    = nullptr; // [cap_patches]
    int*    d_rev_idx    = nullptr; // [cap_patches]
    int*    d_win_start  = nullptr; // [cap_patches]
    int*    d_win_end    = nullptr; // [cap_patches]
    int*    d_full_start = nullptr; // [cap_patches]
    int*    d_full_end   = nullptr; // [cap_patches]
    float2* d_cos_sin    = nullptr; // [cap_patches, 48]

    // Post-shuffle buffers (sized for cap_tokens = cap_patches / 4)
    half*   d_shuffled   = nullptr; // [cap_tokens, 6144]
    half*   d_ad1        = nullptr; // [cap_tokens, 4096]
    half*   d_ad2        = nullptr; // [cap_tokens, 4096]
    half*   d_proj       = nullptr; // [cap_tokens, 6656]
    float*  d_final_f32  = nullptr; // [cap_tokens, 6656]

    void free_workspace() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pv_f32); cf(d_pv_f16); cf(d_h0); cf(d_h1); cf(d_norm);
        cf(d_q); cf(d_k); cf(d_v); cf(d_attn_out); cf(d_mlp_mid);
        cf(d_win_idx); cf(d_rev_idx);
        cf(d_win_start); cf(d_win_end); cf(d_full_start); cf(d_full_end);
        cf(d_cos_sin);
        cf(d_shuffled); cf(d_ad1); cf(d_ad2); cf(d_proj); cf(d_final_f32);
        cap_patches = 0;
    }

    bool ensure_workspace(int n_patches, std::string& err) {
        if (n_patches <= cap_patches) return true;
        free_workspace();
        const int cap = std::max(n_patches, 512);
        const int cap_tok = (cap + 3) / 4;
        auto alloc = [&](auto** ptr, size_t count) -> bool {
            using T = std::remove_pointer_t<std::remove_pointer_t<decltype(ptr)>>;
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T));
            if (e != cudaSuccess) {
                err = std::string("CUDA malloc vision workspace failed: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        };
        if (!alloc(&d_pv_f32,     size_t(cap) * 1176ULL) ||
            !alloc(&d_pv_f16,     size_t(cap) * 1176ULL) ||
            !alloc(&d_h0,         size_t(cap) * 1536ULL) ||
            !alloc(&d_h1,         size_t(cap) * 1536ULL) ||
            !alloc(&d_norm,       size_t(cap) * 1536ULL) ||
            !alloc(&d_q,          size_t(cap) * 1536ULL) ||
            !alloc(&d_k,          size_t(cap) * 1536ULL) ||
            !alloc(&d_v,          size_t(cap) * 1536ULL) ||
            !alloc(&d_attn_out,   size_t(cap) * 1536ULL) ||
            !alloc(&d_mlp_mid,    size_t(cap) * 8960ULL) ||
            !alloc(&d_win_idx,    size_t(cap)) ||
            !alloc(&d_rev_idx,    size_t(cap)) ||
            !alloc(&d_win_start,  size_t(cap)) ||
            !alloc(&d_win_end,    size_t(cap)) ||
            !alloc(&d_full_start, size_t(cap)) ||
            !alloc(&d_full_end,   size_t(cap)) ||
            !alloc(&d_cos_sin,    size_t(cap) * 48ULL) ||
            !alloc(&d_shuffled,   size_t(cap_tok) * 6144ULL) ||
            !alloc(&d_ad1,        size_t(cap_tok) * 4096ULL) ||
            !alloc(&d_ad2,        size_t(cap_tok) * 4096ULL) ||
            !alloc(&d_proj,       size_t(cap_tok) * 6656ULL) ||
            !alloc(&d_final_f32,  size_t(cap_tok) * 6656ULL)) {
            free_workspace();
            return false;
        }
        cap_patches = cap;
        return true;
    }
};

bool GlimmerVisionEncoder::load(const std::string& model_dir, int gpu_id, std::string& err) {
    destroy();
    const auto t0 = std::chrono::steady_clock::now();

    q4::SafetensorsModel st;
    if (!st.open(model_dir, err)) return false;

    if (!st.find("model.vision_tower.patch_embedder.patch_embedding.weight", err)) {
        err = "checkpoint does not contain Muse-Glimmer vision_tower tensors";
        return false;
    }

    VIS_CUDA_CHECK(cudaSetDevice(gpu_id));
    impl_ = new Impl();
    gpu_id_ = gpu_id;
    VIS_CUDA_CHECK(cudaStreamCreate(&impl_->stream));

    // Compute exact arena size (256-byte aligned blocks)
    auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
    struct ArenaStaging {
        std::vector<uint8_t> host;
        size_t reserve_block(size_t bytes) {
            size_t off = (host.size() + 255ULL) & ~255ULL;
            host.resize(off + bytes, 0);
            return off;
        }
    } stage;
    stage.host.reserve(1800ULL << 20); // ~1.72 GiB

    // Offsets recorded during staging, converted to device pointers after 1 single cudaMalloc + H2D!
    size_t off_patch_w = 0, off_pos_tbl = 0;
    size_t off_ln_pre_w = 0, off_ln_pre_b = 0, off_ln_post_w = 0, off_ln_post_b = 0;
    size_t off_ad1 = 0, off_ad2 = 0, off_proj = 0;

    struct LayerOffs {
        size_t n1w, n1b, n2w, n2b;
        size_t qw, qsc, qb, kw, ksc, kb, vw, vsc, vb, pw, psc, pb;
        size_t fc1_w, fc1_s, fc1_b;
        float  fc1_s2;
        size_t fc2_w, fc2_sc, fc2_b;
    } loffs[GlimmerVisionConfig::kNumLayers]{};

    auto stage_f32 = [&](const std::string& name, size_t elems, size_t& out_off) -> bool {
        std::vector<float> v;
        if (!load_tensor_to_f32_vec(st, name, elems, v, err)) return false;
        out_off = stage.reserve_block(elems * sizeof(float));
        std::memcpy(stage.host.data() + out_off, v.data(), elems * sizeof(float));
        return true;
    };
    auto stage_f16 = [&](const std::string& name, size_t elems, size_t& out_off) -> bool {
        std::vector<half> v;
        if (!load_tensor_to_f16_vec(st, name, elems, v, err)) return false;
        out_off = stage.reserve_block(elems * sizeof(half));
        std::memcpy(stage.host.data() + out_off, v.data(), elems * sizeof(half));
        return true;
    };
    auto stage_mxfp8 = [&](const std::string& pfx, int N, int K,
                           size_t& ow, size_t& osc, size_t& ob) -> bool {
        const q4::StTensorView* tw = st.find(pfx + ".weight", err);
        const q4::StTensorView* ts = st.find(pfx + ".weight_scale_inv", err);
        if (!tw || !ts) { err = "missing MXFP8 tensor: " + pfx; return false; }
        const size_t wb = size_t(N) * size_t(K);
        const size_t sb = size_t(N) * size_t(K / 32);
        if (tw->dtype != q4::StDtype::F8_E4M3 || tw->nbytes != wb) {
            err = "bad MXFP8 weight shape/dtype for " + pfx;
            return false;
        }
        if (ts->dtype != q4::StDtype::U8 || ts->nbytes != sb) {
            err = "bad MXFP8 scale shape/dtype for " + pfx;
            return false;
        }
        ow  = stage.reserve_block(wb);
        osc = stage.reserve_block(sb);
        std::memcpy(stage.host.data() + ow,  tw->data, wb);
        std::memcpy(stage.host.data() + osc, ts->data, sb);
        if (!stage_f32(pfx + ".bias", size_t(N), ob)) return false;
        return true;
    };

    if (!stage_f16("model.vision_tower.patch_embedder.patch_embedding.weight",
                   1536ULL * 1176ULL, off_patch_w)) { destroy(); return false; }
    if (!stage_f32("model.vision_tower.patch_embedder.position_embedding_table.weight",
                   1024ULL * 1536ULL, off_pos_tbl)) { destroy(); return false; }
    if (!stage_f32("model.vision_tower.ln_pre.weight",  1536, off_ln_pre_w) ||
        !stage_f32("model.vision_tower.ln_pre.bias",    1536, off_ln_pre_b) ||
        !stage_f32("model.vision_tower.ln_post.weight", 1536, off_ln_post_w) ||
        !stage_f32("model.vision_tower.ln_post.bias",   1536, off_ln_post_b)) {
        destroy(); return false;
    }

    for (int i = 0; i < GlimmerVisionConfig::kNumLayers; ++i) {
        const std::string lp = "model.vision_tower.layers." + std::to_string(i);
        auto& lo = loffs[i];
        if (!stage_f32(lp + ".norm1.weight", 1536, lo.n1w) ||
            !stage_f32(lp + ".norm1.bias",   1536, lo.n1b) ||
            !stage_f32(lp + ".norm2.weight", 1536, lo.n2w) ||
            !stage_f32(lp + ".norm2.bias",   1536, lo.n2b) ||
            !stage_mxfp8(lp + ".attn.q_proj", 1536, 1536, lo.qw, lo.qsc, lo.qb) ||
            !stage_mxfp8(lp + ".attn.k_proj", 1536, 1536, lo.kw, lo.ksc, lo.kb) ||
            !stage_mxfp8(lp + ".attn.v_proj", 1536, 1536, lo.vw, lo.vsc, lo.vb) ||
            !stage_mxfp8(lp + ".attn.proj",   1536, 1536, lo.pw, lo.psc, lo.pb) ||
            !stage_mxfp8(lp + ".mlp.fc2",     1536, 8960, lo.fc2_w, lo.fc2_sc, lo.fc2_b)) {
            destroy(); return false;
        }
        // NVFP4 mlp.fc1 [8960, 1536] -> pack directly into MatNVFP4_MMA!
        const std::string f1p = lp + ".mlp.fc1";
        const q4::StTensorView* fw  = st.find(f1p + ".weight", err);
        const q4::StTensorView* fs  = st.find(f1p + ".weight_scale", err);
        const q4::StTensorView* fs2 = st.find(f1p + ".weight_scale_2", err);
        if (!fw || !fs || !fs2) { err = "missing NVFP4 tensors for " + f1p; destroy(); return false; }
        if (fw->dtype != q4::StDtype::U8 || fw->nbytes != 8960ULL * 768ULL ||
            fs->dtype != q4::StDtype::F8_E4M3 || fs->nbytes != 8960ULL * 96ULL ||
            fs2->dtype != q4::StDtype::F32 || fs2->nbytes != 4ULL) {
            err = "bad NVFP4 shapes/dtypes for " + f1p;
            destroy(); return false;
        }
        std::memcpy(&lo.fc1_s2, fs2->data, sizeof(float));
        const size_t w_bytes = nvfp4_mma_w_bytes(8960, 1536);
        const size_t s_bytes = nvfp4_mma_s_bytes(8960, 1536);
        lo.fc1_w = stage.reserve_block(w_bytes);
        lo.fc1_s = stage.reserve_block(s_bytes);
        pack_nvfp4_slice_to_mma_host(
            reinterpret_cast<const uint8_t*>(fw->data),
            reinterpret_cast<const uint8_t*>(fs->data),
            1536, 0, 8960, 0, 1536,
            reinterpret_cast<uint4*>(stage.host.data() + lo.fc1_w),
            reinterpret_cast<uint32_t*>(stage.host.data() + lo.fc1_s),
            8
        );
        if (!stage_f32(f1p + ".bias", 8960, lo.fc1_b)) { destroy(); return false; }
    }

    if (!stage_f16("model.vision_adapter.fc1.weight", 4096ULL * 6144ULL, off_ad1) ||
        !stage_f16("model.vision_adapter.fc2.weight", 4096ULL * 4096ULL, off_ad2) ||
        !stage_f16("model.vision_projection.weight",  6656ULL * 4096ULL, off_proj)) {
        destroy(); return false;
    }

    const size_t total_bytes = align256(stage.host.size());
    stage.host.resize(total_bytes, 0);
    VIS_CUDA_CHECK(cudaMalloc(&impl_->arena_ptr, total_bytes));
    VIS_CUDA_CHECK(cudaMemcpy(impl_->arena_ptr, stage.host.data(), total_bytes, cudaMemcpyHostToDevice));
    impl_->arena_bytes = total_bytes;
    vram_bytes_ = total_bytes;

    uint8_t* base = reinterpret_cast<uint8_t*>(impl_->arena_ptr);
    auto ptr_f16 = [&](size_t o) { return reinterpret_cast<half*>(base + o); };
    auto ptr_f32 = [&](size_t o) { return reinterpret_cast<float*>(base + o); };
    auto ptr_u8  = [&](size_t o) { return reinterpret_cast<uint8_t*>(base + o); };

    impl_->patch_emb_w = ptr_f16(off_patch_w);
    impl_->pos_emb_tbl = ptr_f32(off_pos_tbl);
    impl_->ln_pre_w    = ptr_f32(off_ln_pre_w);
    impl_->ln_pre_b    = ptr_f32(off_ln_pre_b);
    impl_->ln_post_w   = ptr_f32(off_ln_post_w);
    impl_->ln_post_b   = ptr_f32(off_ln_post_b);
    impl_->adapter_fc1_w = ptr_f16(off_ad1);
    impl_->adapter_fc2_w = ptr_f16(off_ad2);
    impl_->vision_proj_w = ptr_f16(off_proj);

    for (int i = 0; i < GlimmerVisionConfig::kNumLayers; ++i) {
        auto& dst = impl_->layers[i];
        const auto& lo = loffs[i];
        dst.norm1_w = ptr_f32(lo.n1w); dst.norm1_b = ptr_f32(lo.n1b);
        dst.norm2_w = ptr_f32(lo.n2w); dst.norm2_b = ptr_f32(lo.n2b);
        dst.q_proj  = { ptr_u8(lo.qw), ptr_u8(lo.qsc), ptr_f32(lo.qb), 1536, 1536 };
        dst.k_proj  = { ptr_u8(lo.kw), ptr_u8(lo.ksc), ptr_f32(lo.kb), 1536, 1536 };
        dst.v_proj  = { ptr_u8(lo.vw), ptr_u8(lo.vsc), ptr_f32(lo.vb), 1536, 1536 };
        dst.proj    = { ptr_u8(lo.pw), ptr_u8(lo.psc), ptr_f32(lo.pb), 1536, 1536 };
        dst.fc1.w_pair = reinterpret_cast<const uint4*>(base + lo.fc1_w);
        dst.fc1.scales = reinterpret_cast<const uint32_t*>(base + lo.fc1_s);
        dst.fc1.s2     = lo.fc1_s2;
        dst.fc1.rows   = 8960;
        dst.fc1.cols   = 1536;
        dst.fc1_b      = ptr_f32(lo.fc1_b);
        dst.fc2        = { ptr_u8(lo.fc2_w), ptr_u8(lo.fc2_sc), ptr_f32(lo.fc2_b), 1536, 8960 };
    }

    loaded_ = true;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[glimmer-vision] GPU%d: loaded 50L ViT + adapter + projection (%.2f GiB VRAM) in %.2f s\n",
        gpu_id_, double(vram_bytes_) / double(1ULL << 30), secs);
    return true;
}

bool GlimmerVisionEncoder::encode_patches(
    const float* pixel_values_host,
    int grid_h,
    int grid_w,
    std::vector<float>& out_final_f32,
    std::string& err,
    std::vector<float>* out_patch_embeds_f32,
    std::vector<float>* out_vt_shuffled_f32
) {
    if (!loaded_ || !impl_) {
        err = "vision encoder not loaded";
        return false;
    }
    if (grid_h <= 0 || grid_w <= 0 || (grid_h & 1) != 0 || (grid_w & 1) != 0) {
        err = "invalid vision grid dimensions";
        return false;
    }
    const int n_patches = grid_h * grid_w;
    const int n_tokens  = (grid_h / 2) * (grid_w / 2);
    if (n_tokens > GlimmerVisionConfig::kMaxImageTokens) {
        err = "image exceeds max_image_tokens";
        return false;
    }

    VIS_CUDA_CHECK(cudaSetDevice(gpu_id_));
    if (!impl_->ensure_workspace(n_patches, err)) return false;

    // 1. Build window_index, reverse_index, per-token window/full segment bounds, and 2D RoPE cos/sin
    constexpr int W = GlimmerVisionConfig::kWindowGrid; // 32
    const int num_wh = (grid_h + W - 1) / W;
    const int num_ww = (grid_w + W - 1) / W;
    std::vector<int> win_idx;
    win_idx.reserve(size_t(n_patches));
    std::vector<int> win_start(static_cast<size_t>(n_patches));
    std::vector<int> win_end(static_cast<size_t>(n_patches));
    std::vector<int> full_start(static_cast<size_t>(n_patches), 0);
    std::vector<int> full_end(static_cast<size_t>(n_patches), n_patches);

    for (int wh = 0; wh < num_wh; ++wh) {
        for (int ww = 0; ww < num_ww; ++ww) {
            const int seg_s = int(win_idx.size());
            for (int ih = 0; ih < W; ++ih) {
                const int r = wh * W + ih;
                if (r >= grid_h) break;
                for (int iw = 0; iw < W; ++iw) {
                    const int c = ww * W + iw;
                    if (c >= grid_w) break;
                    win_idx.push_back(r * grid_w + c);
                }
            }
            const int seg_e = int(win_idx.size());
            for (int k = seg_s; k < seg_e; ++k) {
                win_start[size_t(k)] = seg_s;
                win_end[size_t(k)]   = seg_e;
            }
        }
    }
    std::vector<int> rev_idx(static_cast<size_t>(n_patches));
    for (int i = 0; i < n_patches; ++i) rev_idx[size_t(win_idx[size_t(i)])] = i;

    // 2D Vision RoPE: position_ids = flip(h, w) + 1 = (w + 1, h + 1)
    float inv_freq[24];
    for (int j = 0; j < 24; ++j) {
        inv_freq[j] = 1.0f / std::pow(GlimmerVisionConfig::kRopeTheta, float(2 * j) / 48.0f);
    }
    std::vector<float2> cos_sin(size_t(n_patches) * 48ULL);
    for (int pos = 0; pos < n_patches; ++pos) {
        const int orig = win_idx[size_t(pos)];
        const float h_id = float((orig / grid_w) + 1);
        const float w_id = float((orig % grid_w) + 1);
        float2* dst = cos_sin.data() + size_t(pos) * 48ULL;
        for (int j = 0; j < 24; ++j) {
            const float aw = w_id * inv_freq[j];
            const float ah = h_id * inv_freq[j];
            dst[j]      = make_float2(std::cos(aw), std::sin(aw));
            dst[j + 24] = make_float2(std::cos(ah), std::sin(ah));
        }
    }

    cudaStream_t s = impl_->stream;
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_pv_f32, pixel_values_host,
                                   size_t(n_patches) * 1176ULL * sizeof(float), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_win_idx, win_idx.data(),
                                   size_t(n_patches) * sizeof(int), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_rev_idx, rev_idx.data(),
                                   size_t(n_patches) * sizeof(int), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_win_start, win_start.data(),
                                   size_t(n_patches) * sizeof(int), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_win_end, win_end.data(),
                                   size_t(n_patches) * sizeof(int), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_full_start, full_start.data(),
                                   size_t(n_patches) * sizeof(int), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_full_end, full_end.data(),
                                   size_t(n_patches) * sizeof(int), cudaMemcpyHostToDevice, s));
    VIS_CUDA_CHECK(cudaMemcpyAsync(impl_->d_cos_sin, cos_sin.data(),
                                   size_t(n_patches) * 48ULL * sizeof(float2), cudaMemcpyHostToDevice, s));

    auto grid_gemm = [](int M, int N) -> dim3 {
        return dim3((N + 63) / 64, (M + 63) / 64);
    };

    // 2. Patch embedding: [n_patches, 1176] -> FP32 [n_patches, 1536] + bilinear pos embed
    {
        const size_t n_el = size_t(n_patches) * 1176ULL;
        k_f32_to_f16<<<int((n_el + 255) / 256), 256, 0, s>>>(impl_->d_pv_f32, impl_->d_pv_f16, n_el);
        k_vis_gemm_64x64<0, 0, 0, float><<<grid_gemm(n_patches, 1536), 128, 0, s>>>(
            impl_->d_pv_f16, impl_->patch_emb_w, nullptr, nullptr, impl_->d_h0, n_patches, 1536, 1176);
        k_add_bilinear_pos_embed<<<n_patches, 256, 0, s>>>(impl_->d_h0, impl_->pos_emb_tbl, grid_h, grid_w);
    }

    if (out_patch_embeds_f32) {
        const size_t n_el = size_t(n_patches) * 1536ULL;
        out_patch_embeds_f32->resize(n_el);
        VIS_CUDA_CHECK(cudaMemcpyAsync(out_patch_embeds_f32->data(), impl_->d_h0, n_el * sizeof(float), cudaMemcpyDeviceToHost, s));
        VIS_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    // 3. ln_pre + gather by window_index into FP32 residual stream d_h0
    k_vis_layernorm_1536<<<n_patches, 256, 0, s>>>(
        impl_->d_h0, impl_->ln_pre_w, impl_->ln_pre_b, impl_->d_norm, n_patches, GlimmerVisionConfig::kLayerNormEps);
    k_gather_rows_f32<half><<<n_patches, 256, 0, s>>>(impl_->d_norm, impl_->d_win_idx, impl_->d_h0, n_patches, 1536);

    // 4. 50 ViT encoder layers (FP32 residual stream d_h0, FP16 normalized activations)
    for (int l = 0; l < GlimmerVisionConfig::kNumLayers; ++l) {
        const auto& L = impl_->layers[l];
        k_vis_layernorm_1536<<<n_patches, 256, 0, s>>>(
            impl_->d_h0, L.norm1_w, L.norm1_b, impl_->d_norm, n_patches, GlimmerVisionConfig::kLayerNormEps);

        k_vis_gemm_64x64<1, 0, 0, half><<<grid_gemm(n_patches, 1536), 128, 0, s>>>(
            impl_->d_norm, L.q_proj.w, L.q_proj.sc, L.q_proj.b, impl_->d_q, n_patches, 1536, 1536);
        k_vis_gemm_64x64<1, 0, 0, half><<<grid_gemm(n_patches, 1536), 128, 0, s>>>(
            impl_->d_norm, L.k_proj.w, L.k_proj.sc, L.k_proj.b, impl_->d_k, n_patches, 1536, 1536);
        k_vis_gemm_64x64<1, 0, 0, half><<<grid_gemm(n_patches, 1536), 128, 0, s>>>(
            impl_->d_norm, L.v_proj.w, L.v_proj.sc, L.v_proj.b, impl_->d_v, n_patches, 1536, 1536);

        k_vis_rope_qk<<<n_patches, dim3(48, 16), 0, s>>>(impl_->d_q, impl_->d_k, impl_->d_cos_sin, n_patches);

        const bool is_full = GlimmerVisionConfig::is_full_attn(l);
        k_vis_varlen_attn<<<dim3(n_patches, 16), 32, 0, s>>>(
            impl_->d_q, impl_->d_k, impl_->d_v, impl_->d_attn_out,
            is_full ? impl_->d_full_start : impl_->d_win_start,
            is_full ? impl_->d_full_end   : impl_->d_win_end,
            n_patches);

        // Residual add into FP32 d_h0: d_h0 += proj(attn_out) + proj.b
        k_vis_gemm_64x64<1, 0, 1, float><<<grid_gemm(n_patches, 1536), 128, 0, s>>>(
            impl_->d_attn_out, L.proj.w, L.proj.sc, L.proj.b, impl_->d_h0, n_patches, 1536, 1536);

        // MLP: norm2 -> NVFP4 fc1 + bias + GELU -> MXFP8 fc2 + bias + FP32 residual
        k_vis_layernorm_1536<<<n_patches, 256, 0, s>>>(
            impl_->d_h0, L.norm2_w, L.norm2_b, impl_->d_norm, n_patches, GlimmerVisionConfig::kLayerNormEps);

        launch_gemm_nvfp4_mma<2>(L.fc1, impl_->d_norm, impl_->d_mlp_mid, n_patches, s);
        {
            const size_t n_el = size_t(n_patches) * 8960ULL;
            k_vis_bias_gelu_f16<<<int((n_el + 255) / 256), 256, 0, s>>>(impl_->d_mlp_mid, L.fc1_b, n_patches, 8960);
        }
        k_vis_gemm_64x64<1, 0, 1, float><<<grid_gemm(n_patches, 1536), 128, 0, s>>>(
            impl_->d_mlp_mid, L.fc2.w, L.fc2.sc, L.fc2.b, impl_->d_h0, n_patches, 1536, 8960);
    }

    // 5. Reverse window permutation (FP32) -> ln_post -> 2x2 pixel shuffle
    k_gather_rows_f32<float><<<n_patches, 256, 0, s>>>(impl_->d_h0, impl_->d_rev_idx, impl_->d_h1, n_patches, 1536);
    k_vis_layernorm_1536<<<n_patches, 256, 0, s>>>(
        impl_->d_h1, impl_->ln_post_w, impl_->ln_post_b, impl_->d_norm, n_patches, GlimmerVisionConfig::kLayerNormEps);
    k_vis_pixel_shuffle<<<n_tokens, 256, 0, s>>>(impl_->d_norm, impl_->d_shuffled, grid_h, grid_w);

    if (out_vt_shuffled_f32) {
        const size_t n_el = size_t(n_tokens) * 6144ULL;
        float* d_tmp = nullptr;
        VIS_CUDA_CHECK(cudaMalloc(&d_tmp, n_el * sizeof(float)));
        k_f16_to_f32<<<int((n_el + 255) / 256), 256, 0, s>>>(impl_->d_shuffled, d_tmp, n_el);
        out_vt_shuffled_f32->resize(n_el);
        VIS_CUDA_CHECK(cudaMemcpyAsync(out_vt_shuffled_f32->data(), d_tmp, n_el * sizeof(float), cudaMemcpyDeviceToHost, s));
        VIS_CUDA_CHECK(cudaStreamSynchronize(s));
        cudaFree(d_tmp);
    }

    // 6. vision_adapter (6144 -> 4096 GELU -> 4096 GELU) -> vision_projection (4096 -> 6656) -> perception_emb_norm
    k_vis_gemm_64x64<0, 1, 0><<<grid_gemm(n_tokens, 4096), 128, 0, s>>>(
        impl_->d_shuffled, impl_->adapter_fc1_w, nullptr, nullptr, impl_->d_ad1, n_tokens, 4096, 6144);
    k_vis_gemm_64x64<0, 1, 0><<<grid_gemm(n_tokens, 4096), 128, 0, s>>>(
        impl_->d_ad1, impl_->adapter_fc2_w, nullptr, nullptr, impl_->d_ad2, n_tokens, 4096, 4096);
    k_vis_gemm_64x64<0, 0, 0><<<grid_gemm(n_tokens, 6656), 128, 0, s>>>(
        impl_->d_ad2, impl_->vision_proj_w, nullptr, nullptr, impl_->d_proj, n_tokens, 6656, 4096);
    k_vis_perception_rmsnorm_f32<<<n_tokens, 256, 0, s>>>(
        impl_->d_proj, impl_->d_final_f32, n_tokens, GlimmerVisionConfig::kRmsNormEps);

    out_final_f32.resize(size_t(n_tokens) * 6656ULL);
    VIS_CUDA_CHECK(cudaMemcpyAsync(out_final_f32.data(), impl_->d_final_f32,
                                   out_final_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VIS_CUDA_CHECK(cudaStreamSynchronize(s));
    return true;
}

bool GlimmerVisionEncoder::encode_file_to_sve1(
    const std::string& img_path,
    const std::string& sve_path,
    int max_image_tokens,
    int& out_n_tokens,
    std::string& err
) {
    VisionPreprocessResult prep;
    if (!glimmer_preprocess_image_file(img_path, max_image_tokens, prep, err)) return false;
    std::vector<float> final_f32;
    if (!encode_patches(prep.pixel_values.data(), prep.grid_h, prep.grid_w, final_f32, err)) return false;
    out_n_tokens = prep.n_img_tokens;
    return glimmer_write_sve1(
        sve_path, final_f32.data(), prep.n_img_tokens,
        prep.grid_w / GlimmerVisionConfig::kMergeSize,
        prep.grid_h / GlimmerVisionConfig::kMergeSize,
        GlimmerVisionConfig::kTextHidden, err);
}

void GlimmerVisionEncoder::destroy() {
    if (impl_) {
        cudaSetDevice(gpu_id_);
        impl_->free_workspace();
        if (impl_->arena_ptr) { cudaFree(impl_->arena_ptr); impl_->arena_ptr = nullptr; }
        if (impl_->stream) { cudaStreamDestroy(impl_->stream); impl_->stream = nullptr; }
        delete impl_;
        impl_ = nullptr;
    }
    loaded_ = false;
    vram_bytes_ = 0;
}

} // namespace glimmer
