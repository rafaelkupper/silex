// Direct SM86 GPU kernel verification + roofline microbenchmark for Muse Glimmer 1.5
// Dense NVFP4 -> FP16 Tensor-Core MMA kernels (T=1, T=8, T=16, T=512).
#include "comm_pcie.cuh"
#include "glimmer/glimmer_config.hpp"
#include "glimmer/glimmer_nvfp4.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace glimmer;

static __global__ void k_test_e2m1_unpack(half* out16) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int g = 0; g < 4; ++g) {
        uint32_t q16 = uint32_t(g * 4 + 0)
                     | (uint32_t(g * 4 + 1) << 4)
                     | (uint32_t(g * 4 + 2) << 8)
                     | (uint32_t(g * 4 + 3) << 12);
        uint32_t h0 = 0, h1 = 0;
        nvfp4_unpack4_to_f16x2(q16, h0, h1);
        half2 a = *reinterpret_cast<half2*>(&h0);
        half2 b = *reinterpret_cast<half2*>(&h1);
        out16[g * 4 + 0] = __low2half(a);
        out16[g * 4 + 1] = __high2half(a);
        out16[g * 4 + 2] = __low2half(b);
        out16[g * 4 + 3] = __high2half(b);
    }
}

static bool test_e2m1_lut() {
    half* d_out = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&d_out, 16 * sizeof(half)));
    k_test_e2m1_unpack<<<1, 1>>>(d_out);
    Q4_CUDA_CHECK(cudaDeviceSynchronize());
    half h_out[16];
    Q4_CUDA_CHECK(cudaMemcpy(h_out, d_out, 16 * sizeof(half), cudaMemcpyDeviceToHost));
    Q4_CUDA_CHECK(cudaFree(d_out));

    bool ok = true;
    for (int i = 0; i < 16; ++i) {
        float got = __half2float(h_out[i]);
        float exp = q4::e2m1_nibble_to_f32(uint8_t(i));
        if (got != exp) {
            std::fprintf(stderr, "FAIL E2M1[%d]: got=%g exp=%g (bits=0x%04x)\n",
                         i, got, exp, *reinterpret_cast<uint16_t*>(&h_out[i]));
            ok = false;
        }
    }
    std::printf("[TEST 1] E2M1 16-value PTX unpack -> FP16: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_gemm_and_silu_accuracy(int N, int K, int T, bool test_silu) {
    std::mt19937 rng(12345u + uint32_t(N ^ (K << 3) ^ (T << 7) ^ (test_silu ? 999 : 0)));
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);

    std::vector<uint8_t> wg_u8(size_t(N) * size_t(K / 2));
    std::vector<uint8_t> wg_sc(size_t(N) * size_t(K / 16));
    std::vector<uint8_t> wu_u8(size_t(N) * size_t(K / 2));
    std::vector<uint8_t> wu_sc(size_t(N) * size_t(K / 16));
    for (auto& b : wg_u8) b = uint8_t(dist_u8(rng));
    for (auto& b : wu_u8) b = uint8_t(dist_u8(rng));
    // Valid positive FP8 E4M3FN scales (avoid NaN 0x7F/0xFF and huge exponents that overflow FP16)
    for (auto& s : wg_sc) s = uint8_t(0x18 + (dist_u8(rng) % 0x30)); // ~0.0625 .. 4.0
    for (auto& s : wu_sc) s = uint8_t(0x18 + (dist_u8(rng) % 0x30));

    const float s2_g = 0.0173f;
    const float s2_u = 0.0137f;

    std::vector<half> h_x(size_t(T) * size_t(K));
    for (auto& v : h_x) v = __float2half(dist_x(rng));

    // Pack to MatNVFP4_MMA
    std::vector<uint4>    h_wg_pair(nvfp4_mma_w_bytes(N, K) / sizeof(uint4));
    std::vector<uint32_t> h_wg_s(nvfp4_mma_s_bytes(N, K) / sizeof(uint32_t));
    pack_nvfp4_slice_to_mma_host(wg_u8.data(), wg_sc.data(), K, 0, N, 0, K, h_wg_pair.data(), h_wg_s.data(), 4);

    std::vector<uint4>    h_wu_pair;
    std::vector<uint32_t> h_wu_s;
    if (test_silu) {
        h_wu_pair.resize(nvfp4_mma_w_bytes(N, K) / sizeof(uint4));
        h_wu_s.resize(nvfp4_mma_s_bytes(N, K) / sizeof(uint32_t));
        pack_nvfp4_slice_to_mma_host(wu_u8.data(), wu_sc.data(), K, 0, N, 0, K, h_wu_pair.data(), h_wu_s.data(), 4);
    }

    uint4 *d_wg = nullptr, *d_wu = nullptr;
    uint32_t *d_sg = nullptr, *d_su = nullptr;
    half *d_x = nullptr, *d_mid = nullptr;
    float *d_y = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&d_wg, h_wg_pair.size() * sizeof(uint4)));
    Q4_CUDA_CHECK(cudaMalloc(&d_sg, h_wg_s.size() * sizeof(uint32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_x,  h_x.size() * sizeof(half)));
    Q4_CUDA_CHECK(cudaMemcpy(d_wg, h_wg_pair.data(), h_wg_pair.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_sg, h_wg_s.data(), h_wg_s.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_x,  h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

    MatNVFP4_MMA Wg{d_wg, d_sg, s2_g, N, K};
    MatNVFP4_MMA Wu{};

    if (!test_silu) {
        Q4_CUDA_CHECK(cudaMalloc(&d_y, size_t(T) * size_t(N) * sizeof(float)));
        launch_gemm_nvfp4_mma<0>(Wg, d_x, d_y, T, nullptr);
    } else {
        Q4_CUDA_CHECK(cudaMalloc(&d_wu, h_wu_pair.size() * sizeof(uint4)));
        Q4_CUDA_CHECK(cudaMalloc(&d_su, h_wu_s.size() * sizeof(uint32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&d_mid, size_t(T) * size_t(N) * sizeof(half)));
        Q4_CUDA_CHECK(cudaMemcpy(d_wu, h_wu_pair.data(), h_wu_pair.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(d_su, h_wu_s.data(), h_wu_s.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        Wu = {d_wu, d_su, s2_u, N, K};
        launch_mlp_gate_up_silu_nvfp4_mma(Wg, Wu, d_x, d_mid, T, nullptr);
    }
    Q4_CUDA_CHECK(cudaDeviceSynchronize());

    // FP64 CPU reference check
    const auto& fp8_lut = q4::fp8_e4m3_lut();
    auto ref_dot = [&](const uint8_t* u8, const uint8_t* sc, float s2, int r, int t) -> double {
        double acc = 0.0;
        const uint8_t* rp = u8 + size_t(r) * size_t(K / 2);
        const uint8_t* sp = sc + size_t(r) * size_t(K / 16);
        const half* xp = h_x.data() + size_t(t) * size_t(K);
        for (int g = 0; g < K / 16; ++g) {
            double gsum = 0.0;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = rp[g * 8 + (i >> 1)];
                uint8_t nib  = (i & 1) ? (byte >> 4) : (byte & 0xFu);
                double w = double(q4::e2m1_nibble_to_f32(nib));
                double x = double(__half2float(xp[g * 16 + i]));
                gsum += w * x;
            }
            acc += gsum * double(fp8_lut[sp[g]]);
        }
        return acc * double(s2);
    };

    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    if (!test_silu) {
        std::vector<float> h_y(size_t(T) * size_t(N));
        Q4_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double ref = ref_dot(wg_u8.data(), wg_sc.data(), s2_g, r, t);
                double got = double(h_y[size_t(t) * size_t(N) + size_t(r)]);
                double err = std::fabs(got - ref);
                if (err > max_abs) max_abs = err;
                sum_sq_err += err * err;
                sum_sq_ref += ref * ref;
            }
        }
    } else {
        std::vector<half> h_mid(size_t(T) * size_t(N));
        Q4_CUDA_CHECK(cudaMemcpy(h_mid.data(), d_mid, h_mid.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double g = ref_dot(wg_u8.data(), wg_sc.data(), s2_g, r, t);
                double u = ref_dot(wu_u8.data(), wu_sc.data(), s2_u, r, t);
                double ref = double(__half2float(__float2half(float((g / (1.0 + std::exp(-g))) * u))));
                double got = double(__half2float(h_mid[size_t(t) * size_t(N) + size_t(r)]));
                double err = std::fabs(got - ref);
                if (err > max_abs) max_abs = err;
                sum_sq_err += err * err;
                sum_sq_ref += ref * ref;
            }
        }
    }

    double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-30));
    const double tol = (test_silu || nvfp4_use_f16_acc()) ? 2e-3 : 1e-4;
    const bool ok = (rel_l2 < tol);
    std::printf("[TEST] %-12s N=%-4d K=%-4d T=%-3d : max_abs=%.3e rel_l2=%.3e -> %s\n",
                test_silu ? "GateUp+SiLU" : "DenseGEMM", N, K, T, max_abs, rel_l2, ok ? "PASS" : "FAIL");

    cudaFree(d_wg); cudaFree(d_sg); cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (d_wu) cudaFree(d_wu);
    if (d_su) cudaFree(d_su);
    if (d_mid) cudaFree(d_mid);
    return ok;
}

static void bench_shape(const char* name, int N, int K, int T, bool fused_gu) {
    uint4 *d_wg = nullptr, *d_wu = nullptr;
    uint32_t *d_sg = nullptr, *d_su = nullptr;
    half *d_x = nullptr, *d_mid = nullptr;
    float *d_y = nullptr;
    size_t w_b = nvfp4_mma_w_bytes(N, K);
    size_t s_b = nvfp4_mma_s_bytes(N, K);
    Q4_CUDA_CHECK(cudaMalloc(&d_wg, w_b)); Q4_CUDA_CHECK(cudaMemset(d_wg, 0x22, w_b));
    Q4_CUDA_CHECK(cudaMalloc(&d_sg, s_b)); Q4_CUDA_CHECK(cudaMemset(d_sg, 0x38, s_b));
    Q4_CUDA_CHECK(cudaMalloc(&d_x, size_t(T) * size_t(K) * sizeof(half)));
    Q4_CUDA_CHECK(cudaMemset(d_x, 0x3C, size_t(T) * size_t(K) * sizeof(half)));

    MatNVFP4_MMA Wg{d_wg, d_sg, 0.01f, N, K};
    MatNVFP4_MMA Wu{};
    if (fused_gu) {
        Q4_CUDA_CHECK(cudaMalloc(&d_wu, w_b)); Q4_CUDA_CHECK(cudaMemset(d_wu, 0x22, w_b));
        Q4_CUDA_CHECK(cudaMalloc(&d_su, s_b)); Q4_CUDA_CHECK(cudaMemset(d_su, 0x38, s_b));
        Q4_CUDA_CHECK(cudaMalloc(&d_mid, size_t(T) * size_t(N) * sizeof(half)));
        Wu = {d_wu, d_su, 0.01f, N, K};
    } else {
        Q4_CUDA_CHECK(cudaMalloc(&d_y, size_t(T) * size_t(N) * sizeof(float)));
    }

    auto run_once = [&]() {
        if (fused_gu) launch_mlp_gate_up_silu_nvfp4_mma(Wg, Wu, d_x, d_mid, T, nullptr);
        else          launch_gemm_nvfp4_mma<0>(Wg, d_x, d_y, T, nullptr);
    };

    for (int i = 0; i < 10; ++i) run_once();
    Q4_CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    Q4_CUDA_CHECK(cudaEventCreate(&ev0));
    Q4_CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = (T <= 16) ? 100 : 20;
    Q4_CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) run_once();
    Q4_CUDA_CHECK(cudaEventRecord(ev1));
    Q4_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    Q4_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    ms /= float(iters);

    const double weight_bytes = double(w_b + s_b) * (fused_gu ? 2.0 : 1.0);
    const double gb_s = (weight_bytes / 1e9) / (ms / 1e3);
    const double flops = 2.0 * double(T) * double(N) * double(K) * (fused_gu ? 2.0 : 1.0);
    const double tflops = (flops / 1e12) / (ms / 1e3);
    std::printf("  %-18s [N=%-6d K=%-5d T=%-4d] : %6.3f ms | %6.1f GB/s | %5.1f TFLOPS\n",
                name, N, K, T, ms, gb_s, tflops);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_wg); cudaFree(d_sg); cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (d_wu) cudaFree(d_wu);
    if (d_su) cudaFree(d_su);
    if (d_mid) cudaFree(d_mid);
}

int main() {
    int n_dev = 0;
    Q4_CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    const char* env_gpu = std::getenv("SILEX_GPU_ID");
    int dev = (env_gpu && *env_gpu) ? std::atoi(env_gpu) : 0;
    if (dev < 0 || dev >= n_dev) dev = 0;
    Q4_CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    Q4_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Glimmer Dense NVFP4 MMA Verification on GPU %d (%s, SM%d%d) ===\n",
                dev, prop.name, prop.major, prop.minor);

    bool ok = true;
    ok &= test_e2m1_lut();
    ok &= test_gemm_and_silu_accuracy(128, 256, 1,   false);
    ok &= test_gemm_and_silu_accuracy(128, 256, 7,   false);
    ok &= test_gemm_and_silu_accuracy(128, 256, 16,  false);
    ok &= test_gemm_and_silu_accuracy(256, 512, 65,  false);
    ok &= test_gemm_and_silu_accuracy(128, 256, 1,   true);
    ok &= test_gemm_and_silu_accuracy(128, 256, 16,  true);
    ok &= test_gemm_and_silu_accuracy(256, 512, 65,  true);

    if (!ok) {
        std::fprintf(stderr, "VERIFICATION FAILED!\n");
        return 1;
    }

    std::printf("\n=== RTX 3090 TP=2 Single-Layer & LM-Head Roofline Microbenchmark ===\n");
    for (int T : {1, 16, 512}) {
        std::printf("--- T = %d ---\n", T);
        bench_shape("QKV+Gate (TP=2)", 4352,  6656, T, false);
        bench_shape("O_proj   (TP=2)", 6656,  2048, T, false);
        bench_shape("MLP GU   (TP=2)", 9984,  6656, T, true);
        bench_shape("MLP Down (TP=2)", 6656,  9984, T, false);
        if (T <= 16) bench_shape("LM Head  (TP=2)", 101024, 6656, T, false);
    }
    return 0;
}
