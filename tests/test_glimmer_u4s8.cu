// Direct SM86 GPU Verification & Roofline Benchmark for U4xS8 INT8-TC (mma.m16n8k32)
#include "glimmer/glimmer_u4s8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace glimmer;

#define CHK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

static bool verify_gemm(int N, int K, int T, bool silu) {
    std::mt19937 rng(42 + N + K + T);
    std::uniform_int_distribution<int> d_u8(0, 255), d_sc(24, 72);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);

    std::vector<uint8_t> wg_u8(size_t(N) * size_t(K) / 2), wg_sc(size_t(N) * size_t(K) / 16);
    std::vector<uint8_t> wu_u8(size_t(N) * size_t(K) / 2), wu_sc(size_t(N) * size_t(K) / 16);
    for (auto& b : wg_u8) b = uint8_t(d_u8(rng));
    for (auto& b : wg_sc) b = uint8_t(d_sc(rng));
    for (auto& b : wu_u8) b = uint8_t(d_u8(rng));
    for (auto& b : wu_sc) b = uint8_t(d_sc(rng));

    std::vector<half> h_x(size_t(T) * size_t(K));
    for (auto& v : h_x) v = __float2half(dist_x(rng));

    std::vector<uint4> hw_g(u4s8_mma_w_bytes(N, K) / 16), hw_u(u4s8_mma_w_bytes(N, K) / 16);
    std::vector<half>  hs_g(u4s8_mma_s_bytes(N, K) / 2),  hs_u(u4s8_mma_s_bytes(N, K) / 2);
    pack_nvfp4_slice_to_u4s8_host(wg_u8.data(), wg_sc.data(), 0.25f, K, 0, N, 0, K, hw_g.data(), hs_g.data(), 4);
    if (silu) pack_nvfp4_slice_to_u4s8_host(wu_u8.data(), wu_sc.data(), 0.25f, K, 0, N, 0, K, hw_u.data(), hs_u.data(), 4);

    half* d_x = nullptr;
    CHK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CHK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    ActI8_G64 act{};
    CHK(cudaMalloc(&act.q, size_t(T) * size_t(K)));
    CHK(cudaMalloc(&act.sc, size_t(T) * size_t(K / 64) * sizeof(half)));
    CHK(cudaMalloc(&act.bias8, size_t(T) * size_t(K / 64) * sizeof(int32_t)));
    CHK(cudaMalloc(&act.meta, size_t(K / 64) * ActI8_G64::kMetaMaxT * sizeof(float2)));
    CHK(cudaMemset(act.meta, 0, size_t(K / 64) * ActI8_G64::kMetaMaxT * sizeof(float2)));
    quantize_f16_to_i8_g64(d_x, act, T, K, nullptr);

    uint4 *dwg = nullptr, *dwu = nullptr;
    half  *dsg = nullptr, *dsu = nullptr;
    CHK(cudaMalloc(&dwg, hw_g.size() * sizeof(uint4)));
    CHK(cudaMemcpy(dwg, hw_g.data(), hw_g.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&dsg, hs_g.size() * sizeof(half)));
    CHK(cudaMemcpy(dsg, hs_g.data(), hs_g.size() * sizeof(half), cudaMemcpyHostToDevice));
    MatU4S8_MMA Wg{dwg, dsg, 1.0f, N, K}, Wu{};
    float* d_y = nullptr;
    half*  d_mid = nullptr;
    if (!silu) {
        CHK(cudaMalloc(&d_y, size_t(T) * size_t(N) * sizeof(float)));
        launch_gemm_u4s8_mma<0>(Wg, act, d_y, T, nullptr);
    } else {
        CHK(cudaMalloc(&dwu, hw_u.size() * sizeof(uint4)));
        CHK(cudaMemcpy(dwu, hw_u.data(), hw_u.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CHK(cudaMalloc(&dsu, hs_u.size() * sizeof(half)));
        CHK(cudaMemcpy(dsu, hs_u.data(), hs_u.size() * sizeof(half), cudaMemcpyHostToDevice));
        Wu = {dwu, dsu, 1.0f, N, K};
        CHK(cudaMalloc(&d_mid, size_t(T) * size_t(N) * sizeof(half)));
        launch_mlp_gate_up_silu_u4s8_mma(Wg, Wu, act, d_mid, T, nullptr);
    }
    CHK(cudaDeviceSynchronize());

    std::vector<int8_t> hq(size_t(T) * size_t(K));
    std::vector<half>   hsc(size_t(T) * size_t(K / 64));
    CHK(cudaMemcpy(hq.data(), act.q, hq.size(), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hsc.data(), act.sc, hsc.size() * sizeof(half), cudaMemcpyDeviceToHost));

    auto unpack_w = [&](const std::vector<uint4>& hw, const std::vector<half>& hs, int r, int k) -> double {
        int mt = r / 16, rl = r % 16, kg = k / 64, kl = k % 64;
        int gid = rl & 7, is_hi = rl >> 3;
        int sub = kl >> 4, tid4 = (kl & 15) >> 2, b = kl & 3;
        int lane = gid * 4 + tid4;
        uint4 w4 = hw[(size_t(mt) * size_t(K / 64) + size_t(kg)) * 32ULL + size_t(lane)];
        uint32_t word = (sub == 0) ? w4.x : ((sub == 1) ? w4.y : ((sub == 2) ? w4.z : w4.w));
        uint8_t byte = (word >> (b * 8)) & 0xFFu;
        int u = is_hi ? (byte >> 4) : (byte & 0xFu);
        return double(u - 8) * double(__half2float(hs[(size_t(mt) * size_t(K / 64) + size_t(kg)) * 16ULL + size_t(gid * 2 + is_hi)]));
    };

    double max_abs = 0.0, sse = 0.0, ssr = 0.0;
    if (!silu) {
        std::vector<float> hy(size_t(T) * size_t(N));
        CHK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) for (int r = 0; r < N; ++r) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += unpack_w(hw_g, hs_g, r, k)
                     * double(hq[size_t(t) * K + k])
                     * double(__half2float(hsc[size_t(t) * (K / 64) + k / 64]));
            }
            double d = std::fabs(double(hy[size_t(t) * N + r]) - ref);
            max_abs = std::max(max_abs, d); sse += d * d; ssr += ref * ref;
        }
    } else {
        std::vector<half> hm(size_t(T) * size_t(N));
        CHK(cudaMemcpy(hm.data(), d_mid, hm.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) for (int r = 0; r < N; ++r) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < K; ++k) {
                double xv = double(hq[size_t(t) * K + k])
                          * double(__half2float(hsc[size_t(t) * (K / 64) + k / 64]));
                g += unpack_w(hw_g, hs_g, r, k) * xv;
                u += unpack_w(hw_u, hs_u, r, k) * xv;
            }
            double ref = double(__half2float(__float2half(float((g / (1.0 + std::exp(-g))) * u))));
            double d = std::fabs(double(__half2float(hm[size_t(t) * N + r])) - ref);
            max_abs = std::max(max_abs, d); sse += d * d; ssr += ref * ref;
        }
    }
    double rel = std::sqrt(sse / std::max(ssr, 1e-30));
    bool ok = rel < 1e-3;
    std::printf("[TEST] %-12s N=%-4d K=%-4d T=%-3d : max_abs=%.3e rel_l2=%.3e -> %s\n",
                silu ? "U4S8 GateUp" : "U4S8 GEMM", N, K, T, max_abs, rel, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    cudaFree(d_x); cudaFree(act.q); cudaFree(act.sc); cudaFree(act.bias8); cudaFree(act.meta);
    cudaFree(dwg); cudaFree(dsg); if (dwu) cudaFree(dwu); if (dsu) cudaFree(dsu);
    if (d_y) cudaFree(d_y); if (d_mid) cudaFree(d_mid);
    return ok;
}

static void bench(const char* name, int N, int K, int T, bool silu) {
    size_t wb = u4s8_mma_w_bytes(N, K), sb = u4s8_mma_s_bytes(N, K);
    uint4 *dwg = nullptr, *dwu = nullptr;
    half  *dsg = nullptr, *dsu = nullptr;
    CHK(cudaMalloc(&dwg, wb)); CHK(cudaMemset(dwg, 0x88, wb));
    CHK(cudaMalloc(&dsg, sb)); CHK(cudaMemset(dsg, 0x3c, sb));
    MatU4S8_MMA Wg{dwg, dsg, 1.0f, N, K}, Wu{};
    if (silu) {
        CHK(cudaMalloc(&dwu, wb)); CHK(cudaMemset(dwu, 0x88, wb));
        CHK(cudaMalloc(&dsu, sb)); CHK(cudaMemset(dsu, 0x3c, sb));
        Wu = {dwu, dsu, 1.0f, N, K};
    }
    half* dx = nullptr;
    CHK(cudaMalloc(&dx, size_t(T) * size_t(K) * sizeof(half)));
    CHK(cudaMemset(dx, 0x3c, size_t(T) * size_t(K) * sizeof(half)));
    ActI8_G64 act{};
    CHK(cudaMalloc(&act.q, size_t(T) * size_t(K)));
    CHK(cudaMalloc(&act.sc, size_t(T) * size_t(K / 64) * sizeof(half)));
    CHK(cudaMalloc(&act.bias8, size_t(T) * size_t(K / 64) * sizeof(int32_t)));
    CHK(cudaMalloc(&act.meta, size_t(K / 64) * ActI8_G64::kMetaMaxT * sizeof(float2)));
    CHK(cudaMemset(act.meta, 0, size_t(K / 64) * ActI8_G64::kMetaMaxT * sizeof(float2)));
    void* dy = nullptr;
    CHK(cudaMalloc(&dy, size_t(T) * size_t(N) * sizeof(float)));

    auto run = [&] {
        quantize_f16_to_i8_g64(dx, act, T, K, nullptr);
        if (!silu) launch_gemm_u4s8_mma<0>(Wg, act, dy, T, nullptr);
        else       launch_mlp_gate_up_silu_u4s8_mma(Wg, Wu, act, reinterpret_cast<half*>(dy), T, nullptr);
    };
    for (int i = 0; i < 5; ++i) run();
    CHK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    int it = (T >= 64) ? 20 : 60;
    cudaEventRecord(a);
    for (int i = 0; i < it; ++i) run();
    cudaEventRecord(b); CHK(cudaEventSynchronize(b));
    float ms = 0; cudaEventElapsedTime(&ms, a, b); ms /= it;
    double bytes = (silu ? 2.0 : 1.0) * double(wb + sb);
    double flops = (silu ? 2.0 : 1.0) * 2.0 * double(N) * double(K) * double(T);
    std::printf("  %-22s [N=%-6d K=%-5d T=%-3d] : %6.3f ms | %5.1f GB/s | %5.1f TOPS\n",
                name, N, K, T, ms, bytes / (ms * 1e6), flops / (ms * 1e9));
    std::fflush(stdout);
    cudaFree(dwg); cudaFree(dsg); if (dwu) cudaFree(dwu); if (dsu) cudaFree(dsu);
    cudaFree(dx); cudaFree(act.q); cudaFree(act.sc); cudaFree(act.bias8); cudaFree(act.meta); cudaFree(dy);
}

int main() {
    int n_dev = 0;
    CHK(cudaGetDeviceCount(&n_dev));
    const char* env_gpu = std::getenv("SILEX_GPU_ID");
    int dev = (env_gpu && *env_gpu) ? std::atoi(env_gpu) : 0;
    if (dev < 0 || dev >= n_dev) dev = 0;
    CHK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHK(cudaGetDeviceProperties(&prop, dev));
    bool ok = true;
    ok &= verify_gemm(128, 256, 1, false);
    ok &= verify_gemm(128, 256, 7, false);
    ok &= verify_gemm(128, 256, 16, false);
    ok &= verify_gemm(256, 512, 65, false);
    ok &= verify_gemm(128, 256, 1, true);
    ok &= verify_gemm(128, 256, 16, true);
    ok &= verify_gemm(256, 512, 65, true);
    if (!ok) return 1;

    std::printf("\n=== U4xS8 INT8-TC (mma.m16n8k32) %s (GPU %d) ===\n", prop.name, dev);
    for (int T : {1, 16, 512}) {
        std::printf("--- TP=1 Shapes T=%d ---\n", T);
        bench("QKV+Gate (TP=1)", 8704,   6656,  T, false);
        bench("O_proj   (TP=1)", 6656,   4096,  T, false);
        bench("MLP GU   (TP=1)", 19968,  6656,  T, true);
        bench("MLP Down (TP=1)", 6656,   19968, T, false);
        if (T <= 16) bench("LM Head  (TP=1)", 202048, 6656, T, false);
    }
    return 0;
}
