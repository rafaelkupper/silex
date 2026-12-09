#include "kernels_batch.cuh"
#include "kernels_tc.cuh"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace q4;

int main() {
    constexpr int N = 4096;
    constexpr int K = 2048;
    constexpr int T = 256;
    constexpr int NB = K / 32;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.01f, 0.2f);

    std::vector<int8_t> h_wqs(size_t(N) * K), h_xqs(size_t(T) * K);
    std::vector<half>   h_wd(size_t(N) * NB);
    std::vector<float>  h_xd(size_t(T) * NB);
    for (auto& v : h_wqs) v = int8_t(idist(rng));
    for (auto& v : h_xqs) v = int8_t(idist(rng));
    for (auto& v : h_wd)  v = __float2half(fdist(rng));
    for (auto& v : h_xd)  v = fdist(rng);

    int8_t *d_wqs, *d_xqs;
    half *d_wd;
    float *d_xd, *d_y_ref, *d_y_tc;
    Q4_CUDA_CHECK(cudaMalloc(&d_wqs, h_wqs.size()));
    Q4_CUDA_CHECK(cudaMalloc(&d_wd,  h_wd.size() * sizeof(half)));
    Q4_CUDA_CHECK(cudaMalloc(&d_xqs, h_xqs.size()));
    Q4_CUDA_CHECK(cudaMalloc(&d_xd,  h_xd.size() * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_y_ref, size_t(T) * N * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_y_tc,  size_t(T) * N * sizeof(float)));
    Q4_CUDA_CHECK(cudaMemcpy(d_wqs, h_wqs.data(), h_wqs.size(), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_wd,  h_wd.data(),  h_wd.size() * sizeof(half), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_xqs, h_xqs.data(), h_xqs.size(), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_xd,  h_xd.data(),  h_xd.size() * sizeof(float), cudaMemcpyHostToDevice));

    MatQ8_0 W{d_wqs, d_wd};
    k_gemm_q8_dp4a_t8<4, K><<<dim3(N / 4, (T + 7) / 8), 128>>>(W, d_xqs, d_xd, d_y_ref, N, T);
    k_gemm_q8_tc_m16n8k32<K><<<dim3((N + 63) / 64, (T + 63) / 64), 128>>>(W, d_xqs, d_xd, d_y_tc, N, T);
    Q4_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y_ref(size_t(T) * N), y_tc(size_t(T) * N);
    Q4_CUDA_CHECK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    Q4_CUDA_CHECK(cudaMemcpy(y_tc.data(),  d_y_tc,  y_tc.size()  * sizeof(float), cudaMemcpyDeviceToHost));

    double max_diff = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        double d = std::fabs(double(y_ref[i]) - double(y_tc[i]));
        if (d > max_diff) max_diff = d;
        double r = d / std::max(1.0, std::fabs(double(y_ref[i])));
        if (r > max_rel) max_rel = r;
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto bench = [&](auto fn, const char* name) {
        for (int i = 0; i < 5; ++i) fn();
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < 50; ++i) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= 50.0f;
        double tops = (2.0 * double(T) * N * K) / (ms * 1e9);
        std::printf("%-22s : %.3f ms (%.1f TOPS)\n", name, ms, tops);
    };
    bench([&]{ k_gemm_q8_dp4a_t8<4, K><<<dim3(N / 4, (T + 7) / 8), 128>>>(W, d_xqs, d_xd, d_y_ref, N, T); }, "dp4a_t8 (T=256)");
    bench([&]{ k_gemm_q8_tc_m16n8k32<K><<<dim3((N + 63) / 64, (T + 63) / 64), 128>>>(W, d_xqs, d_xd, d_y_tc, N, T); }, "mma_m16n8k32 (T=256)");
    std::printf("TC vs dp4a parity: max_abs=%.6g max_rel=%.6g -> %s\n",
                max_diff, max_rel, (max_rel < 1e-5) ? "PASS" : "FAIL");
    return (max_rel < 1e-5) ? 0 : 1;
}
