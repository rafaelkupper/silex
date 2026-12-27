#include "comm_pcie.cuh"
#include "glimmer/glimmer_config.hpp"
#include "glimmer/glimmer_kernels.cuh"
#include "glimmer/glimmer_u4s8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace glimmer;

namespace {

template <int TP>
bool run_case(int pos_base, int T, int slot_id, int max_slots, bool check_requant) {
    constexpr int H_q = GlimmerConfig::kNHead / TP;
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP;
    constexpr int Q_dim = H_q * GlimmerConfig::kHeadDim;
    constexpr int KV_dim = H_kv * GlimmerConfig::kHeadDim;
    constexpr int Stride = 2 * Q_dim + 2 * KV_dim;
    constexpr int kPrefillSplits = 1;
    constexpr int kWarps = 4;

    std::mt19937 rng(uint32_t(TP * 1000003 + pos_base * 917 + T * 31 + slot_id * 7));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const size_t ring_elems = size_t(max_slots) * size_t(kLocalRing) * size_t(H_kv) * 128ULL;
    std::vector<half> h_local_k(ring_elems, __float2half(NAN));
    std::vector<half> h_local_v(ring_elems, __float2half(INFINITY));

    const int live_lo = std::max(0, pos_base - (GlimmerConfig::kSlidingWindow - 1));
    for (int p = live_lo; p < pos_base; ++p) {
        const size_t base = ((size_t(slot_id) * size_t(kLocalRing) + size_t(p & kLocalRingMask)) * size_t(H_kv)) * 128ULL;
        for (int i = 0; i < KV_dim; ++i) {
            h_local_k[base + size_t(i)] = __float2half(dist(rng));
            h_local_v[base + size_t(i)] = __float2half(dist(rng));
        }
    }

    std::vector<float> h_qkv_gate(size_t(T) * size_t(Stride));
    for (float& v : h_qkv_gate) v = dist(rng);

    half *d_local_k = nullptr, *d_local_v = nullptr;
    float *d_qkv_gate = nullptr, *d_q_buf = nullptr;
    half *d_out_scalar = nullptr, *d_out_tc = nullptr;
    float *d_split_o = nullptr, *d_split_m = nullptr, *d_split_l = nullptr;
    GlimmerBatchPacket* d_pkt = nullptr;

    Q4_CUDA_CHECK(cudaMalloc(&d_local_k, ring_elems * sizeof(half)));
    Q4_CUDA_CHECK(cudaMalloc(&d_local_v, ring_elems * sizeof(half)));
    Q4_CUDA_CHECK(cudaMalloc(&d_qkv_gate, h_qkv_gate.size() * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_q_buf, size_t(T) * size_t(Q_dim) * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_out_scalar, size_t(T) * size_t(Q_dim) * sizeof(half)));
    Q4_CUDA_CHECK(cudaMalloc(&d_out_tc, size_t(T) * size_t(Q_dim) * sizeof(half)));
    const size_t split_count = size_t(T) * size_t(H_q) * size_t(kPrefillSplits);
    Q4_CUDA_CHECK(cudaMalloc(&d_split_o, split_count * 128ULL * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_split_m, split_count * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_split_l, split_count * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_pkt, sizeof(GlimmerBatchPacket)));

    GlimmerBatchPacket h_pkt{};
    h_pkt.pos_base = pos_base;
    h_pkt.T = T;
    h_pkt.slot_id = slot_id;
    h_pkt.is_tree = 0;

    Q4_CUDA_CHECK(cudaMemcpy(d_local_k, h_local_k.data(), ring_elems * sizeof(half), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_local_v, h_local_v.data(), ring_elems * sizeof(half), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_qkv_gate, h_qkv_gate.data(), h_qkv_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(d_pkt, &h_pkt, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice));

    k_glimmer_qk_prep_store<TP, true, GlimmerBatchPacket><<<dim3(H_q + H_kv, T), 128>>>(
        d_qkv_gate, d_q_buf, d_local_k, d_local_v,
        nullptr, nullptr, nullptr, nullptr, nullptr, d_pkt);

    k_glimmer_attn_prefill_gated_f16<TP, true><<<dim3(2 * H_kv, T), 256>>>(
        d_q_buf, d_qkv_gate, d_local_k, d_local_v,
        nullptr, nullptr, nullptr, nullptr, nullptr, pos_base, slot_id, d_out_scalar);

    Q4_CUDA_CHECK(cudaMemset(d_split_o, 0xFF, split_count * 128ULL * sizeof(float)));
    Q4_CUDA_CHECK(cudaMemset(d_split_m, 0xFF, split_count * sizeof(float)));
    Q4_CUDA_CHECK(cudaMemset(d_split_l, 0xFF, split_count * sizeof(float)));

    const dim3 tc_grid(H_kv, kPrefillSplits, (T + kWarps - 1) / kWarps);
    k_glimmer_attn_tc_splitk<TP, true, kWarps, GlimmerBatchPacket><<<tc_grid, kWarps * 32>>>(
        d_q_buf, d_local_k, d_local_v,
        nullptr, nullptr, nullptr, nullptr, nullptr, d_pkt,
        d_split_o, d_split_m, d_split_l, kPrefillSplits);
    k_glimmer_attn_merge_gate_f16<TP><<<dim3(H_q, T), 128>>>(
        d_split_o, d_split_m, d_split_l, d_qkv_gate, d_out_tc, kPrefillSplits);

    Q4_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_ref(size_t(T) * size_t(Q_dim));
    std::vector<half> h_got(size_t(T) * size_t(Q_dim));
    Q4_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_scalar, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
    Q4_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_tc, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_abs = 0.0, sse = 0.0, ssr = 0.0;
    bool finite_ok = true;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const float r = __half2float(h_ref[i]);
        const float g = __half2float(h_got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) {
            finite_ok = false;
            break;
        }
        const double d = std::fabs(double(g) - double(r));
        if (d > max_abs) max_abs = d;
        sse += d * d;
        ssr += double(r) * double(r);
    }
    const double rel_l2 = std::sqrt(sse / std::max(ssr, 1e-30));
    bool ok = finite_ok && rel_l2 < 5e-3 && max_abs < 5e-2;

    double req_rel_l2 = 0.0;
    if (ok && check_requant) {
        const size_t n_grp = size_t(T) * size_t(Q_dim / 64);
        auto alloc_act = [&](ActI8_G64& a) {
            Q4_CUDA_CHECK(cudaMalloc(&a.q, size_t(T) * size_t(Q_dim)));
            Q4_CUDA_CHECK(cudaMalloc(&a.sc, n_grp * sizeof(half)));
            Q4_CUDA_CHECK(cudaMalloc(&a.bias8, n_grp * sizeof(int32_t)));
            Q4_CUDA_CHECK(cudaMalloc(&a.meta, size_t(Q_dim / 64) * ActI8_G64::kMetaMaxT * sizeof(float2)));
            Q4_CUDA_CHECK(cudaMemset(a.meta, 0, size_t(Q_dim / 64) * ActI8_G64::kMetaMaxT * sizeof(float2)));
        };
        auto free_act = [](ActI8_G64& a) {
            cudaFree(a.q);
            cudaFree(a.sc);
            cudaFree(a.bias8);
            cudaFree(a.meta);
        };
        ActI8_G64 act_ref{}, act_tc{};
        alloc_act(act_ref);
        alloc_act(act_tc);
        quantize_f16_to_i8_g64(d_out_scalar, act_ref, T, Q_dim, nullptr);
        quantize_f16_to_i8_g64(d_out_tc, act_tc, T, Q_dim, nullptr);
        Q4_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int8_t> hq_ref(size_t(T) * size_t(Q_dim)), hq_tc(size_t(T) * size_t(Q_dim));
        std::vector<half> hs_ref(n_grp), hs_tc(n_grp);
        Q4_CUDA_CHECK(cudaMemcpy(hq_ref.data(), act_ref.q, hq_ref.size(), cudaMemcpyDeviceToHost));
        Q4_CUDA_CHECK(cudaMemcpy(hq_tc.data(), act_tc.q, hq_tc.size(), cudaMemcpyDeviceToHost));
        Q4_CUDA_CHECK(cudaMemcpy(hs_ref.data(), act_ref.sc, hs_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
        Q4_CUDA_CHECK(cudaMemcpy(hs_tc.data(), act_tc.sc, hs_tc.size() * sizeof(half), cudaMemcpyDeviceToHost));

        double rsse = 0.0, rssr = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < Q_dim; ++d) {
                const size_t ei = size_t(t) * size_t(Q_dim) + size_t(d);
                const size_t gi = size_t(t) * size_t(Q_dim / 64) + size_t(d >> 6);
                const double rv = double(hq_ref[ei]) * double(__half2float(hs_ref[gi]));
                const double gv = double(hq_tc[ei]) * double(__half2float(hs_tc[gi]));
                const double diff = gv - rv;
                rsse += diff * diff;
                rssr += rv * rv;
            }
        }
        req_rel_l2 = std::sqrt(rsse / std::max(rssr, 1e-30));
        ok &= (req_rel_l2 < 1.5e-2);
        free_act(act_ref);
        free_act(act_tc);
    }

    std::printf("[TP=%d] pos=%-4d T=%-3d slot=%d req=%d : finite=%d max_abs=%.4e rel_l2=%.4e req_rel_l2=%.4e -> %s\n",
                TP, pos_base, T, slot_id, check_requant ? 1 : 0,
                finite_ok ? 1 : 0, max_abs, rel_l2, req_rel_l2, ok ? "PASS" : "FAIL");

    cudaFree(d_local_k);
    cudaFree(d_local_v);
    cudaFree(d_qkv_gate);
    cudaFree(d_q_buf);
    cudaFree(d_out_scalar);
    cudaFree(d_out_tc);
    cudaFree(d_split_o);
    cudaFree(d_split_m);
    cudaFree(d_split_l);
    cudaFree(d_pkt);
    return ok;
}

template <int TP>
bool run_suite_for_tp() {
    bool ok = true;
    const int tail_shapes[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 511, 512};
    for (int T : tail_shapes) {
        ok &= run_case<TP>(0, T, 0, 2, T == 1 || T == 5 || T == 512);
    }
    const int offsets[] = {1, 15, 2047, 2048, 2049, 2200, 4095, 4096, 6145};
    for (int pos_base : offsets) {
        ok &= run_case<TP>(pos_base, 1, 0, 2, false);
        ok &= run_case<TP>(pos_base, 5, 0, 2, pos_base == 2049 || pos_base == 4096);
        ok &= run_case<TP>(pos_base, 65, 1, 2, pos_base == 2200);
    }
    ok &= run_case<TP>(2049, 512, 1, 2, true);
    return ok;
}

}

int main() {
    int n_dev = 0;
    Q4_CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    const char* env_gpu = std::getenv("SILEX_GPU_ID");
    const int dev = (env_gpu && *env_gpu) ? std::atoi(env_gpu) : 0;
    if (dev < 0 || dev >= n_dev) return 2;
    Q4_CUDA_CHECK(cudaSetDevice(dev));

    bool ok = true;
    ok &= run_suite_for_tp<1>();
    ok &= run_suite_for_tp<2>();
    std::printf("Glimmer local TC prefill kernel suite: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
