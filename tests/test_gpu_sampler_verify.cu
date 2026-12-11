#include "kernels_batch.cuh"
#include "kernels_q4_1_tc.cuh"
#include "kernels_tc.cuh"
#include "kv_cache.cuh"
#include "quant_host.hpp"
#include "quant_nvfp4.cuh"
#include "quant_soa.cuh"
#include "safetensors.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>
#include <numeric>
#include <vector>

using namespace q4;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            g_failures++;                                                             \
        }                                                                             \
    } while (0)

#define CUDA_OK(call)                                                                 \
    do {                                                                              \
        cudaError_t _e = (call);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(_e));                                     \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

struct CpuStatsRef {
    float global_max = -1e30f;
    double global_sum_exp = 0.0;
    float draft_logit = -1e30f;
    std::vector<std::pair<float, int32_t>> topk;
};

CpuStatsRef compute_cpu_ref(
    const float* logits,
    int N_local,
    int row_offset,
    float inv_temp,
    int32_t draft_id
) {
    CpuStatsRef ref;
    for (int i = 0; i < N_local; ++i) {
        if (logits[i] > ref.global_max) ref.global_max = logits[i];
    }
    double se = 0.0;
    for (int i = 0; i < N_local; ++i) {
        se += std::exp(double(logits[i] - ref.global_max) * double(inv_temp));
    }
    ref.global_sum_exp = se;
    if (draft_id >= row_offset && draft_id < row_offset + N_local) {
        ref.draft_logit = logits[draft_id - row_offset];
    }
    ref.topk.reserve(N_local);
    for (int i = 0; i < N_local; ++i) ref.topk.emplace_back(logits[i], row_offset + i);
    std::partial_sort(
        ref.topk.begin(), ref.topk.begin() + std::min(kSampleTopK, N_local), ref.topk.end(),
        [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    ref.topk.resize(std::min(kSampleTopK, N_local));
    return ref;
}

void run_gpu_stats(
    const std::vector<float>& h_logits,
    const std::vector<int32_t>& h_draft_ids,
    int T,
    int N_local,
    int row_offset,
    float inv_temp,
    const std::vector<float>* h_inv_temps,
    std::vector<float>& out_max,
    std::vector<float>& out_se,
    std::vector<float>& out_dl,
    std::vector<float>& out_tv,
    std::vector<int32_t>& out_ti
) {
    float *d_logits = nullptr, *d_cmax = nullptr, *d_cse = nullptr, *d_ctv = nullptr;
    float *d_omax = nullptr, *d_ose = nullptr, *d_odl = nullptr, *d_otv = nullptr;
    float *d_invt = nullptr;
    int32_t *d_draft = nullptr, *d_cti = nullptr, *d_oti = nullptr;

    CUDA_OK(cudaMalloc(&d_logits, size_t(T) * N_local * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_draft,  size_t(T) * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_cmax,   size_t(T) * kLogitsChunks * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_cse,    size_t(T) * kLogitsChunks * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ctv,    size_t(T) * kLogitsChunks * kLogitsChunkTopK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_cti,    size_t(T) * kLogitsChunks * kLogitsChunkTopK * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_omax,   size_t(T) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ose,    size_t(T) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_odl,    size_t(T) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_otv,    size_t(T) * kSampleTopK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_oti,    size_t(T) * kSampleTopK * sizeof(int32_t)));
    if (h_inv_temps) {
        CUDA_OK(cudaMalloc(&d_invt, size_t(T) * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_invt, h_inv_temps->data(), size_t(T) * sizeof(float), cudaMemcpyHostToDevice));
    }

    CUDA_OK(cudaMemcpy(d_logits, h_logits.data(), size_t(T) * N_local * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_draft,  h_draft_ids.data(), size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice));

    launch_logits_stats_and_topk(
        nullptr, T, d_logits, d_draft, N_local, row_offset, inv_temp,
        d_cmax, d_cse, d_ctv, d_cti,
        d_omax, d_ose, d_odl, d_otv, d_oti, d_invt);
    CUDA_OK(cudaDeviceSynchronize());

    out_max.resize(T);
    out_se.resize(T);
    out_dl.resize(T);
    out_tv.resize(size_t(T) * kSampleTopK);
    out_ti.resize(size_t(T) * kSampleTopK);
    CUDA_OK(cudaMemcpy(out_max.data(), d_omax, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out_se.data(),  d_ose,  size_t(T) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out_dl.data(),  d_odl,  size_t(T) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out_tv.data(),  d_otv,  size_t(T) * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out_ti.data(),  d_oti,  size_t(T) * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaFree(d_logits); cudaFree(d_draft); cudaFree(d_cmax); cudaFree(d_cse);
    cudaFree(d_ctv); cudaFree(d_cti); cudaFree(d_omax); cudaFree(d_ose);
    cudaFree(d_odl); cudaFree(d_otv); cudaFree(d_oti);
    if (d_invt) cudaFree(d_invt);
}

void test_full_vocab_uniform_temp() {
    constexpr int V = 248320;
    constexpr int T = 6;
    const float temp = 0.6f;
    const float inv_t = 1.0f / temp;
    FastRng rng(424242);

    std::vector<float> h_logits(size_t(T) * V);
    std::vector<int32_t> h_drafts = {0, 124159, 124160, 248319, 42, -1};

    for (int t = 0; t < T; ++t) {
        float* row = h_logits.data() + size_t(t) * V;
        for (int i = 0; i < V; ++i) {
            // Smooth background noise in [-8, +2]
            float u = rng.uniform();
            row[i] = -8.0f + 10.0f * u;
        }
        if (t == 0) {
            // Sharp peaked coding distribution scattered across chunks
            for (int k = 0; k < 40; ++k) row[(k * 6131) % V] = 22.0f - 0.35f * float(k);
        } else if (t == 1) {
            // Extreme dynamic range [-100, +85]
            for (int i = 0; i < V; ++i) row[i] = -100.0f + 50.0f * rng.uniform();
            for (int k = 0; k < 20; ++k) row[(k * 9973 + 17) % V] = 85.0f - 0.5f * float(k);
        } else if (t == 2) {
            // Adversarial single-chunk cluster: 24 equal winners inside chunk 0 (> kLogitsChunkTopK=16!)
            for (int k = 0; k < 24; ++k) row[100 + k] = 18.0f - 0.01f * float(k);
        } else if (t == 3) {
            // High-entropy flat tail
            for (int i = 0; i < V; ++i) row[i] = 1.0f + 0.25f * rng.uniform();
        } else {
            // Moderate spread across vocab
            for (int k = 0; k < 64; ++k) row[(k * 3797 + t * 13) % V] = 15.0f - 0.12f * float(k);
        }
    }

    std::vector<float> g_max, g_se, g_dl, g_tv;
    std::vector<int32_t> g_ti;
    run_gpu_stats(h_logits, h_drafts, T, V, 0, inv_t, nullptr, g_max, g_se, g_dl, g_tv, g_ti);

    SamplingParams sp;
    sp.temperature = temp;
    sp.top_p = 0.95f;
    sp.min_p = 0.05f;

    double worst_se_rel = 0.0;
    int certified_cnt = 0;
    for (int t = 0; t < T; ++t) {
        const float* row = h_logits.data() + size_t(t) * V;
        auto ref = compute_cpu_ref(row, V, 0, inv_t, h_drafts[t]);
        CHECK(g_max[t] == ref.global_max, "GPU global_max matches CPU exactly");
        const double rel_se = std::fabs(double(g_se[t]) - ref.global_sum_exp) / std::max(1e-12, ref.global_sum_exp);
        if (rel_se > worst_se_rel) worst_se_rel = rel_se;
        CHECK(rel_se < 5e-5, "GPU global_sum_exp matches FP64 CPU reference within 5e-5");
        CHECK(g_dl[t] == ref.draft_logit, "GPU draft_logit lookup matches CPU exactly");

        // Verify top-k shortlist order and values
        for (int k = 1; k < kSampleTopK; ++k) {
            CHECK(g_tv[t * kSampleTopK + k - 1] >= g_tv[t * kSampleTopK + k], "GPU top-K sorted descending");
        }
        // Build ShardedPosDist and test certification + exact target probabilities
        ShardedPosDist d;
        d.global_max = g_max[t];
        d.global_sum_exp = double(g_se[t]);
        d.draft_logit = g_dl[t];
        d.cands.resize(kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {g_tv[t * kSampleTopK + k], g_ti[t * kSampleTopK + k]};

        bool cert = SpeculativeSampler::shortlist_is_certified(d, sp);
        if (t == 2) {
            // Single-chunk cluster of 20 near-equal logits: chunked top-K drops >16 of them,
            // so missing mass MUST fail certification and trigger exact full-vocab fallback!
            CHECK(!cert, "adversarial single-chunk cluster MUST fail shortlist certification");
        } else if (t == 0 || t == 1) {
            CHECK(cert, "scattered peaked distribution passes shortlist certification");
            certified_cnt++;
            // Every certified top-20 token must match CPU exact top-20!
            for (int k = 0; k < 20; ++k) {
                CHECK(d.cands[k].second == ref.topk[k].second && d.cands[k].first == ref.topk[k].first,
                      "certified top-20 matches CPU ground truth bit-identically");
            }
        }
    }
    std::printf("[PASS] test_full_vocab_uniform_temp (T=%d, worst_se_rel=%.2e, certified=%d)\n",
                T, worst_se_rel, certified_cnt);
}

void test_sharded_2gpu_and_per_pos_inv_temp() {
    constexpr int V = 248320;
    constexpr int HALF = V / 2;
    constexpr int T = 4;
    std::vector<float> temps = {0.1f, 0.3f, 0.6f, 1.0f};
    std::vector<float> inv_temps(T);
    for (int t = 0; t < T; ++t) inv_temps[t] = 1.0f / temps[t];

    FastRng rng(777888);
    std::vector<float> full(size_t(T) * V);
    std::vector<float> s0(size_t(T) * HALF), s1(size_t(T) * HALF);
    std::vector<int32_t> drafts = {1234, HALF + 5678, HALF - 1, -1};

    for (int t = 0; t < T; ++t) {
        float* row = full.data() + size_t(t) * V;
        for (int i = 0; i < V; ++i) row[i] = -6.0f + 8.0f * rng.uniform();
        for (int k = 0; k < 30; ++k) row[(k * 8191 + t * 53) % V] = 19.0f - 0.25f * float(k);
        std::copy(row, row + HALF, s0.data() + size_t(t) * HALF);
        std::copy(row + HALF, row + V, s1.data() + size_t(t) * HALF);
    }

    std::vector<float> max0, se0, dl0, tv0, max1, se1, dl1, tv1;
    std::vector<int32_t> ti0, ti1;
    run_gpu_stats(s0, drafts, T, HALF, 0,    1.0f, &inv_temps, max0, se0, dl0, tv0, ti0);
    run_gpu_stats(s1, drafts, T, HALF, HALF, 1.0f, &inv_temps, max1, se1, dl1, tv1, ti1);

    double worst_rel = 0.0;
    for (int t = 0; t < T; ++t) {
        auto ref = compute_cpu_ref(full.data() + size_t(t) * V, V, 0, inv_temps[t], drafts[t]);
        // Merge shards identically to engine.cu::verify_batch_stochastic / decode_slots_ragged
        const float gm = std::max(max0[t], max1[t]);
        const double gse = double(se0[t]) * std::exp(double(max0[t] - gm) * double(inv_temps[t]))
                         + double(se1[t]) * std::exp(double(max1[t] - gm) * double(inv_temps[t]));
        const float gdl = (drafts[t] < 0) ? -1e30f : ((drafts[t] < HALF) ? dl0[t] : dl1[t]);

        CHECK(gm == ref.global_max, "merged 2-shard global_max matches CPU exactly");
        const double rel = std::fabs(gse - ref.global_sum_exp) / std::max(1e-12, ref.global_sum_exp);
        if (rel > worst_rel) worst_rel = rel;
        CHECK(rel < 5e-5, "merged 2-shard per-position inv_temp sum_exp matches FP64 CPU");
        CHECK(gdl == ref.draft_logit, "merged 2-shard draft_logit lookup matches CPU exactly");

        // Merge top-128 + top-128 -> check top-25 exact match against CPU
        std::vector<std::pair<float, int32_t>> merged;
        merged.reserve(2 * kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) {
            merged.emplace_back(tv0[t * kSampleTopK + k], ti0[t * kSampleTopK + k]);
            merged.emplace_back(tv1[t * kSampleTopK + k], ti1[t * kSampleTopK + k]);
        }
        std::sort(merged.begin(), merged.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (int k = 0; k < 25; ++k) {
            CHECK(merged[k].second == ref.topk[k].second && merged[k].first == ref.topk[k].first,
                  "merged 2-shard top-25 matches CPU ground truth bit-identically");
        }
    }
    std::printf("[PASS] test_sharded_2gpu_and_per_pos_inv_temp (T=%d, worst_se_rel=%.2e)\n", T, worst_rel);
}

// Verify the REAL CUDA k_gemm_q6_k_soa_exact kernel against CPU GGML dequant_q6_k_row
// using non-FP16-representable scales (exercising actual FP16 sub-block scale rounding!).
void test_q6k_soa_gpu_kernel_vs_cpu() {
    constexpr int N = 32;
    constexpr int K = 2048;
    constexpr int TB = 4;
    constexpr int NB256 = K / 256;
    constexpr int NB32  = K / 32;

    FastRng rng(1357911);
    std::vector<BlockQ6_K> blocks(size_t(N) * NB256);
    std::vector<float> w_ref(size_t(N) * K);

    // Non-FP16-representable base scales (0.0033333 * primes) so FP16 rounding is genuinely exercised
    const float weird_d[4] = {0.0033333f, -0.0071429f, 0.0111111f, -0.0017391f};
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < NB256; ++b) {
            auto& blk = blocks[size_t(r) * NB256 + b];
            blk.d = f32_to_fp16_bits_host(weird_d[(r + b) & 3]);
            for (int i = 0; i < 128; ++i) blk.ql[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (int i = 0; i < 64; ++i)  blk.qh[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (int i = 0; i < 16; ++i)  blk.scales[i] = static_cast<int8_t>(int(rng.next_u64() % 61) - 30);
        }
        dequant_q6_k_row(blocks.data() + size_t(r) * NB256, w_ref.data() + size_t(r) * K, K);
    }

    // Pack via host packer -> upload to GPU MatQ6_K_SOA
    std::vector<uint8_t>  h_qs(size_t(N) * (K / 2));
    std::vector<uint2>    h_qh(size_t(N) * NB32);
    std::vector<uint32_t> h_d2(size_t(N) * NB32);
    for (int r = 0; r < N; ++r) {
        pack_q6_k_row_soa(blocks.data() + size_t(r) * NB256, K,
                          h_qs.data() + size_t(r) * (K / 2),
                          h_qh.data() + size_t(r) * NB32,
                          h_d2.data() + size_t(r) * NB32);
    }

    // Quantized Q8_1 activations [TB, K]
    std::vector<int8_t> h_xqs(size_t(TB) * K);
    std::vector<float>  h_xd(size_t(TB) * NB32);
    std::vector<float>  h_xf(size_t(TB) * K);
    for (int t = 0; t < TB; ++t) {
        for (int b = 0; b < NB32; ++b) {
            float sc = 0.005f + 0.01f * rng.uniform();
            h_xd[size_t(t) * NB32 + b] = sc;
            for (int j = 0; j < 32; ++j) {
                int8_t q = static_cast<int8_t>(int(rng.next_u64() % 255) - 127);
                h_xqs[size_t(t) * K + b * 32 + j] = q;
                h_xf[size_t(t) * K + b * 32 + j]  = float(q) * sc;
            }
        }
    }

    uint8_t* d_qs = nullptr; uint2* d_qh = nullptr; half2* d_d2 = nullptr;
    int8_t* d_xqs = nullptr; float* d_xd = nullptr; float* d_y = nullptr;
    CUDA_OK(cudaMalloc(&d_qs,  h_qs.size()));
    CUDA_OK(cudaMalloc(&d_qh,  h_qh.size() * sizeof(uint2)));
    CUDA_OK(cudaMalloc(&d_d2,  h_d2.size() * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_xqs, h_xqs.size()));
    CUDA_OK(cudaMalloc(&d_xd,  h_xd.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y,   size_t(TB) * N * sizeof(float)));

    CUDA_OK(cudaMemcpy(d_qs,  h_qs.data(),  h_qs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_qh,  h_qh.data(),  h_qh.size() * sizeof(uint2), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_d2,  h_d2.data(),  h_d2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_xqs, h_xqs.data(), h_xqs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_xd,  h_xd.data(),  h_xd.size() * sizeof(float), cudaMemcpyHostToDevice));

    MatQ6_K_SOA W{d_qs, d_qh, d_d2, N, K};
    k_gemm_q6_k_soa_exact<8, K, TB><<<(N + 7) / 8, 256>>>(W, d_xqs, d_xd, d_y, N);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> h_y(size_t(TB) * N);
    CUDA_OK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Also compute CPU SOA-dequantized weights so we can verify:
    //   (a) GPU kernel bit-unpack + q6_sext4 + dp4a matches host SOA ref to pure FP32 precision (~1e-6), AND
    //   (b) FP16 sub-block scale rounding vs raw GGML dequant_q6_k_row is bounded (< 2e-4 of ||w||*||x||) and non-zero!
    std::vector<float> w_soa_ref(size_t(N) * K);
    for (int r = 0; r < N; ++r) {
        dequant_q6_k_soa_row_host(
            h_qs.data() + size_t(r) * (K / 2),
            reinterpret_cast<const uint32_t*>(h_qh.data() + size_t(r) * NB32),
            h_d2.data() + size_t(r) * NB32,
            K, w_soa_ref.data() + size_t(r) * K);
    }

    double max_soa_rel = 0.0, max_ggml_rel = 0.0, max_ggml_abs = 0.0;
    for (int t = 0; t < TB; ++t) {
        double x_norm2 = 0.0;
        for (int k = 0; k < K; ++k) x_norm2 += double(h_xf[size_t(t) * K + k]) * double(h_xf[size_t(t) * K + k]);
        const double x_norm = std::sqrt(x_norm2);
        for (int r = 0; r < N; ++r) {
            double ref_ggml = 0.0, ref_soa = 0.0, w_norm2 = 0.0;
            for (int k = 0; k < K; ++k) {
                double wg = double(w_ref[size_t(r) * K + k]);
                double ws = double(w_soa_ref[size_t(r) * K + k]);
                double xv = double(h_xf[size_t(t) * K + k]);
                ref_ggml += wg * xv;
                ref_soa  += ws * xv;
                w_norm2  += wg * wg;
            }
            const double norm_scale = std::max(1.0, std::sqrt(w_norm2) * x_norm);
            const double got = double(h_y[size_t(t) * N + r]);
            const double soa_rel  = std::fabs(got - ref_soa) / norm_scale;
            const double ggml_abs = std::fabs(got - ref_ggml);
            const double ggml_rel = ggml_abs / norm_scale;
            if (soa_rel  > max_soa_rel)  max_soa_rel  = soa_rel;
            if (ggml_abs > max_ggml_abs) max_ggml_abs = ggml_abs;
            if (ggml_rel > max_ggml_rel) max_ggml_rel = ggml_rel;
            CHECK(soa_rel < 1e-5,  "GPU k_gemm_q6_k_soa_exact matches host SOA unpack bit-unpacking to FP32 precision");
            CHECK(ggml_rel < 2e-4, "GPU k_gemm_q6_k_soa_exact matches raw GGML Q6_K within FP16 scale tolerance");
        }
    }
    CHECK(max_ggml_abs > 1e-4, "non-representable scales genuinely exercise FP16 sub-block rounding");

    cudaFree(d_qs); cudaFree(d_qh); cudaFree(d_d2);
    cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_y);
    std::printf("[PASS] test_q6k_soa_gpu_kernel_vs_cpu (N=%d, K=%d, TB=%d, soa_rel=%.2e, ggml_rel=%.2e, ggml_abs=%.3e)\n",
                N, K, TB, max_soa_rel, max_ggml_rel, max_ggml_abs);
}

struct TestRaggedSlot {
    int pos;
    const int32_t* page_table;
    float* idx_tail[1];
};
struct TestRaggedPkt {
    TestRaggedSlot slots[2];
};

// Direct GPU verification of 256-token prefill sparse top-512 block selection vs
// token-by-token 1-tok decode selection (must be 100% bit-identical across all 1,024 sparse queries!).
void test_prefill_vs_decode_top512_selection() {
    constexpr int SEQ = 3072; // 12 chunks of 256 tokens; sparse kicks in for pos >= 2048 (1,024 sparse queries)
    constexpr int CHUNK = 256;
    constexpr int MAX_PAGES = (SEQ + 127) / 128 + 2;
    constexpr int MAX_BLKS = MAX_PAGES * kIdxBlocksPerPg;

    FastRng rng(20261210);
    // Synthetic quantized indexer queries [SEQ, 4, 128] + scales [SEQ, 4, 4] and FP32 indexer keys [SEQ, 128]
    std::vector<int8_t> h_q_qs(size_t(SEQ) * 512);
    std::vector<float>  h_q_d(size_t(SEQ) * 16);
    std::vector<float>  h_k_f32(size_t(SEQ) * 128);
    for (int t = 0; t < SEQ; ++t) {
        for (int i = 0; i < 16; ++i) h_q_d[size_t(t) * 16 + i] = 0.01f + 0.02f * rng.uniform();
        for (int i = 0; i < 512; ++i) h_q_qs[size_t(t) * 512 + i] = static_cast<int8_t>(int(rng.next_u64() % 255) - 127);
        for (int i = 0; i < 128; ++i) h_k_f32[size_t(t) * 128 + i] = -1.5f + 3.0f * rng.uniform();
    }
    std::vector<int32_t> h_ptbl(MAX_PAGES);
    for (int i = 0; i < MAX_PAGES; ++i) h_ptbl[i] = i;

    int8_t *d_q_qs = nullptr, *d_kpool_qs = nullptr;
    float  *d_q_d = nullptr, *d_k_f32 = nullptr, *d_ktail = nullptr, *d_scores = nullptr;
    half   *d_kpool_d = nullptr;
    int32_t *d_ptbl = nullptr, *d_pos = nullptr, *d_sel = nullptr;

    CUDA_OK(cudaMalloc(&d_q_qs,     h_q_qs.size()));
    CUDA_OK(cudaMalloc(&d_q_d,      h_q_d.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_k_f32,    h_k_f32.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ktail,    4 * 128 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_kpool_qs, size_t(MAX_BLKS) * 128));
    CUDA_OK(cudaMalloc(&d_kpool_d,  size_t(MAX_BLKS) * 4 * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_ptbl,     MAX_PAGES * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_pos,      sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_scores,   size_t(64) * MAX_BLKS * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sel,      size_t(SEQ) * kIdxTopBlocks * sizeof(int32_t)));

    CUDA_OK(cudaMemcpy(d_q_qs,  h_q_qs.data(),  h_q_qs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_q_d,   h_q_d.data(),   h_q_d.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_k_f32, h_k_f32.data(), h_k_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ptbl,  h_ptbl.data(),  h_ptbl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    auto run_mode = [&](int chunk_sz, bool pre_commit, std::vector<int32_t>& out_sel) {
        CUDA_OK(cudaMemset(d_ktail,    0, 4 * 128 * sizeof(float)));
        CUDA_OK(cudaMemset(d_kpool_qs, 0, size_t(MAX_BLKS) * 128));
        CUDA_OK(cudaMemset(d_kpool_d,  0, size_t(MAX_BLKS) * 4 * sizeof(half)));
        CUDA_OK(cudaMemset(d_sel,      0, size_t(SEQ) * kIdxTopBlocks * sizeof(int32_t)));
        for (int pos0 = 0; pos0 < SEQ; pos0 += chunk_sz) {
            const int T = std::min(chunk_sz, SEQ - pos0);
            CUDA_OK(cudaMemcpy(d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
            if (pre_commit) {
                k_qsa_idx_commit_kpool<<<1, 128>>>(
                    d_k_f32 + size_t(pos0) * 128, d_ktail, d_kpool_qs, d_kpool_d, d_ptbl, d_pos, 0, T, true);
            }
            const int committed_add = pre_commit ? T : 0;
            for (int qoff = 0; qoff < T; qoff += 64) {
                const int nq = std::min(64, T - qoff);
                k_qsa_idx_score_blocks<<<dim3((MAX_BLKS + 255) / 256, (nq + 7) / 8), 256>>>(
                    d_q_qs + size_t(pos0 + qoff) * 512, d_q_d + size_t(pos0 + qoff) * 16,
                    d_kpool_qs, d_kpool_d, d_ptbl, d_pos, d_scores, MAX_BLKS, nq, qoff, committed_add);
                k_qsa_idx_select_top512<<<nq, 512>>>(
                    d_scores, d_pos, d_sel + size_t(pos0 + qoff) * kIdxTopBlocks, MAX_BLKS, qoff);
            }
            if (!pre_commit) {
                k_qsa_idx_commit_kpool<<<1, 128>>>(
                    d_k_f32 + size_t(pos0) * 128, d_ktail, d_kpool_qs, d_kpool_d, d_ptbl, d_pos, 0, T, true);
            }
        }
        CUDA_OK(cudaDeviceSynchronize());
        out_sel.resize(size_t(SEQ) * kIdxTopBlocks);
        CUDA_OK(cudaMemcpy(out_sel.data(), d_sel, out_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    };

    std::vector<int32_t> sel_decode, sel_prefill_fixed, sel_prefill_old, sel_ragged_b2;
    run_mode(1,     /*pre_commit=*/false, sel_decode);
    run_mode(CHUNK, /*pre_commit=*/true,  sel_prefill_fixed);
    run_mode(CHUNK, /*pre_commit=*/false, sel_prefill_old); // negative control (old bug)

    // Also verify the REAL ragged kernels (k_qsa_idx_score_blocks_ragged, k_qsa_idx_select_top512_ragged,
    // k_qsa_idx_commit_kpool_ragged) at B=2 with DIFFERENT positions AND interleaved page tables:
    //   slot 0 uses even pages [0, 2, 4, ...] at sequence position `pos` (0..SEQ-1)
    //   slot 1 uses odd  pages [1, 3, 5, ...] at a staggered independent position `peer_pos` (offset by 517)
    {
        const int rag_pages = MAX_PAGES * 2;
        const int rag_blks  = rag_pages * kIdxBlocksPerPg;
        std::vector<int32_t> pt0(MAX_PAGES), pt1(MAX_PAGES);
        for (int i = 0; i < MAX_PAGES; ++i) { pt0[i] = 2 * i; pt1[i] = 2 * i + 1; }

        int8_t  *dr_kpool_qs = nullptr, *dr_q_qs = nullptr;
        half    *dr_kpool_d  = nullptr;
        float   *dr_q_d = nullptr, *dr_k_f32 = nullptr, *dr_ktail0 = nullptr, *dr_ktail1 = nullptr, *dr_scores = nullptr;
        int32_t *dr_pt0 = nullptr, *dr_pt1 = nullptr, *dr_sel = nullptr;
        TestRaggedPkt *dr_pkt = nullptr;

        CUDA_OK(cudaMalloc(&dr_kpool_qs, size_t(rag_blks) * 128));
        CUDA_OK(cudaMalloc(&dr_kpool_d,  size_t(rag_blks) * 4 * sizeof(half)));
        CUDA_OK(cudaMalloc(&dr_q_qs,     2 * 512));
        CUDA_OK(cudaMalloc(&dr_q_d,      2 * 16 * sizeof(float)));
        CUDA_OK(cudaMalloc(&dr_k_f32,    2 * 128 * sizeof(float)));
        CUDA_OK(cudaMalloc(&dr_ktail0,   4 * 128 * sizeof(float)));
        CUDA_OK(cudaMalloc(&dr_ktail1,   4 * 128 * sizeof(float)));
        CUDA_OK(cudaMalloc(&dr_scores,   size_t(2) * rag_blks * sizeof(float)));
        CUDA_OK(cudaMalloc(&dr_pt0,      MAX_PAGES * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&dr_pt1,      MAX_PAGES * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&dr_sel,      size_t(2) * kIdxTopBlocks * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&dr_pkt,      sizeof(TestRaggedPkt)));

        CUDA_OK(cudaMemset(dr_kpool_qs, 0, size_t(rag_blks) * 128));
        CUDA_OK(cudaMemset(dr_kpool_d,  0, size_t(rag_blks) * 4 * sizeof(half)));
        CUDA_OK(cudaMemset(dr_ktail0,   0, 4 * 128 * sizeof(float)));
        CUDA_OK(cudaMemset(dr_ktail1,   0, 4 * 128 * sizeof(float)));
        CUDA_OK(cudaMemcpy(dr_pt0, pt0.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dr_pt1, pt1.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Pre-seed slot 1 with 517 tokens of its own sequence so slot 0 and slot 1 always run at
        // DIFFERENT ragged positions (slot 0 at `pos`, slot 1 at `(pos + 517) % (SEQ - 1)` when wrapped,
        // or monotonically `517 + pos` up to SEQ-1; here we start slot 1 at offset 0 while slot 0 starts
        // at 0, and advance slot 1 only for pos >= 517 so slot 1 lags slot 0 by 517 tokens!).
        sel_ragged_b2.assign(size_t(SEQ) * kIdxTopBlocks, 0);
        for (int pos = 0; pos < SEQ; ++pos) {
            const int peer_pos = (pos >= 517) ? (pos - 517) : 0;
            const int peer_src = (peer_pos * 7 + 13) % SEQ;
            TestRaggedPkt hpkt{};
            hpkt.slots[0] = {pos,      dr_pt0, {dr_ktail0}};
            hpkt.slots[1] = {peer_pos, dr_pt1, {dr_ktail1}};
            CUDA_OK(cudaMemcpy(dr_pkt, &hpkt, sizeof(TestRaggedPkt), cudaMemcpyHostToDevice));

            CUDA_OK(cudaMemcpy(dr_q_qs,       h_q_qs.data()  + size_t(pos)      * 512, 512, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dr_q_qs + 512, h_q_qs.data()  + size_t(peer_src) * 512, 512, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dr_q_d,        h_q_d.data()   + size_t(pos)      * 16,  16 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dr_q_d + 16,   h_q_d.data()   + size_t(peer_src) * 16,  16 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dr_k_f32,      h_k_f32.data() + size_t(pos)      * 128, 128 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dr_k_f32 + 128,h_k_f32.data() + size_t(peer_src) * 128, 128 * sizeof(float), cudaMemcpyHostToDevice));

            k_qsa_idx_score_blocks_ragged<<<dim3((rag_blks + 255) / 256, 2), 256>>>(
                dr_q_qs, dr_q_d, dr_kpool_qs, dr_kpool_d, dr_pkt, dr_scores, rag_blks);
            k_qsa_idx_select_top512_ragged<<<2, 512>>>(dr_scores, dr_pkt, dr_sel, rag_blks);
            k_qsa_idx_commit_kpool_ragged<<<2, 128>>>(dr_k_f32, dr_kpool_qs, dr_kpool_d, dr_pkt, 0);
            if (pos >= 2052) {
                CUDA_OK(cudaMemcpy(sel_ragged_b2.data() + size_t(pos) * kIdxTopBlocks,
                                   dr_sel, size_t(kIdxTopBlocks) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
        }
        CUDA_OK(cudaDeviceSynchronize());
        cudaFree(dr_kpool_qs); cudaFree(dr_kpool_d); cudaFree(dr_q_qs); cudaFree(dr_q_d);
        cudaFree(dr_k_f32); cudaFree(dr_ktail0); cudaFree(dr_ktail1); cudaFree(dr_scores);
        cudaFree(dr_pt0); cudaFree(dr_pt1); cudaFree(dr_sel); cudaFree(dr_pkt);
    }

    int mismatches_fixed  = 0;
    int mismatches_ragged = 0;
    int mismatches_old    = 0;
    // Sparse selection activates when (pos >> 2) > 512, i.e., pos >= 2052!
    for (int pos = 2052; pos < SEQ; ++pos) {
        const int32_t* ref = sel_decode.data() + size_t(pos) * kIdxTopBlocks;
        const int32_t* fix = sel_prefill_fixed.data() + size_t(pos) * kIdxTopBlocks;
        const int32_t* rag = sel_ragged_b2.data() + size_t(pos) * kIdxTopBlocks;
        const int32_t* old = sel_prefill_old.data() + size_t(pos) * kIdxTopBlocks;
        for (int k = 0; k < kIdxTopBlocks; ++k) {
            if (fix[k] != ref[k]) mismatches_fixed++;
            if (rag[k] != ref[k]) mismatches_ragged++;
            if (old[k] != ref[k]) mismatches_old++;
        }
    }
    CHECK(mismatches_fixed == 0,  "256-tok prefill top-512 block selection MUST be 100% bit-identical to 1-tok decode");
    CHECK(mismatches_ragged == 0, "ragged B=2 top-512 block selection MUST be 100% bit-identical to 1-tok decode");
    CHECK(mismatches_old > 1000,  "negative control: old post-score commit diverges on 256-tok prefill chunks");

    cudaFree(d_q_qs); cudaFree(d_q_d); cudaFree(d_k_f32); cudaFree(d_ktail);
    cudaFree(d_kpool_qs); cudaFree(d_kpool_d); cudaFree(d_ptbl);
    cudaFree(d_pos); cudaFree(d_scores); cudaFree(d_sel);
    std::printf("[PASS] test_prefill_vs_decode_top512_selection (prefill_mismatches=%d, ragged_b2_mismatches=%d / %d, old_bug_mismatches=%d)\n",
                mismatches_fixed, mismatches_ragged, (SEQ - 2052) * kIdxTopBlocks, mismatches_old);
}

// =============================================================================
// Direct Kernel Test 5: Chunkwise WY TF32 GDN Prefill vs FP32 Recurrent GDN
// Measures state & output error growth at T = 2048, 8192, and 32768 tokens!
// =============================================================================
void test_gdn_chunkwise_wy_tf32_vs_fp32_recurrent() {
    constexpr int kChunk = 2048;
    constexpr int kMaxT  = 32768;
    constexpr int kQkv   = 8192;
    constexpr int kIn    = 12352;
    constexpr int kOut   = 4096;
    constexpr int kStateElems = 32 * 128 * 128; // 524,288 floats

    CUDA_OK(cudaFuncSetAttribute(
        k_gdn_chunkwise_wy_prefill<1>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100));

    FastRng rng(20261211ULL);
    std::vector<float> h_a(32), h_dt(32);
    for (int h = 0; h < 32; ++h) {
        // Realistic Qwen4 GDN decay spectrum: mix of fast (0.5..2.0) and slow (0.01..0.2) heads
        h_a[h]  = -0.015f * std::pow(1.18f, float(h));
        h_dt[h] = -2.2f + 0.08f * float(h % 16);
    }

    std::vector<float> h_qkv(size_t(kChunk) * kQkv);
    std::vector<float> h_in(size_t(kChunk) * kIn, 0.0f);

    float *d_qkv = nullptr, *d_in = nullptr, *d_a = nullptr, *d_dt = nullptr;
    float *d_s_fp32 = nullptr, *d_s_tf32 = nullptr;
    float *d_o_fp32 = nullptr, *d_o_tf32 = nullptr;
    CUDA_OK(cudaMalloc(&d_qkv,    size_t(kChunk) * kQkv * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_in,     size_t(kChunk) * kIn  * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_a,      32 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_dt,     32 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_s_fp32, size_t(kStateElems) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_s_tf32, size_t(kStateElems) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_o_fp32, size_t(kChunk) * kOut * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_o_tf32, size_t(kChunk) * kOut * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_a,  h_a.data(),  32 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dt, h_dt.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_s_fp32, 0, size_t(kStateElems) * sizeof(float)));
    CUDA_OK(cudaMemset(d_s_tf32, 0, size_t(kStateElems) * sizeof(float)));

    std::vector<float> h_s_ref(kStateElems), h_s_wy(kStateElems);
    std::vector<float> h_o_ref(size_t(kChunk) * kOut), h_o_wy(size_t(kChunk) * kOut);

    auto measure_vec = [](const std::vector<float>& a, const std::vector<float>& b,
                          double& rel_l2, double& cos_sim, double& max_abs) {
        double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double va = double(a[i]), vb = double(b[i]);
            double diff = va - vb;
            dot += va * vb;
            na  += va * va;
            nb  += vb * vb;
            d2  += diff * diff;
            if (std::fabs(diff) > max_abs) max_abs = std::fabs(diff);
        }
        rel_l2  = std::sqrt(d2 / std::max(1e-30, na));
        cos_sim = dot / std::sqrt(std::max(1e-30, na * nb));
    };

    for (int done = 0; done < kMaxT; done += kChunk) {
        // Generate realistic unit-normed Q, K (per 128-dim head), V ~ N(0, 0.25), alpha/beta
        for (int t = 0; t < kChunk; ++t) {
            float* qr = h_qkv.data() + size_t(t) * kQkv;
            float* ir = h_in.data()  + size_t(t) * kIn;
            for (int h = 0; h < 16; ++h) {
                float qn = 0.0f, kn = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    float qv = (rng.uniform() - 0.5f) * 2.0f;
                    float kv = (rng.uniform() - 0.5f) * 2.0f;
                    qr[h * 128 + d]        = qv;
                    qr[2048 + h * 128 + d] = kv;
                    qn += qv * qv;
                    kn += kv * kv;
                }
                float iq = 1.0f / std::sqrt(qn + 1e-6f);
                float ik = 1.0f / std::sqrt(kn + 1e-6f);
                for (int d = 0; d < 128; ++d) {
                    qr[h * 128 + d]        *= iq;
                    qr[2048 + h * 128 + d] *= ik;
                }
            }
            for (int i = 4096; i < 8192; ++i) qr[i] = (rng.uniform() - 0.5f) * 0.5f;
            for (int h = 0; h < 32; ++h) {
                ir[12288 + h]      = (rng.uniform() - 0.5f) * 1.5f; // alpha raw
                ir[12288 + 32 + h] = -1.5f + rng.uniform() * 2.0f;  // beta raw -> sigmoid ~0.18..0.62
            }
        }
        CUDA_OK(cudaMemcpy(d_qkv, h_qkv.data(), size_t(kChunk) * kQkv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_in,  h_in.data(),  size_t(kChunk) * kIn  * sizeof(float), cudaMemcpyHostToDevice));

        k_gdn_recurrent_prefill_batch<1><<<dim3(32, 16), dim3(32, 8)>>>(
            d_qkv, d_in, d_a, d_dt, d_s_fp32, d_o_fp32, kChunk, /*write_state=*/true);
        k_gdn_chunkwise_wy_prefill<1><<<dim3(32, 4), 128>>>(
            d_qkv, d_in, d_a, d_dt, d_s_tf32, d_o_tf32, kChunk, /*write_state=*/true);
        CUDA_OK(cudaDeviceSynchronize());

        const int cur_T = done + kChunk;
        if (cur_T == 2048 || cur_T == 8192 || cur_T == 32768) {
            CUDA_OK(cudaMemcpy(h_s_ref.data(), d_s_fp32, size_t(kStateElems) * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_s_wy.data(),  d_s_tf32, size_t(kStateElems) * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_o_ref.data(), d_o_fp32, size_t(kChunk) * kOut * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_o_wy.data(),  d_o_tf32, size_t(kChunk) * kOut * sizeof(float), cudaMemcpyDeviceToHost));

            double s_rel = 0, s_cos = 0, s_max = 0;
            double o_rel = 0, o_cos = 0, o_max = 0;
            measure_vec(h_s_ref, h_s_wy, s_rel, s_cos, s_max);
            measure_vec(h_o_ref, h_o_wy, o_rel, o_cos, o_max);
            std::printf("       GDN TF32-WY vs FP32 @ T=%5d | state_rel_l2=%.6f state_cos=%.7f state_max=%.6f | out_rel_l2=%.6f out_cos=%.7f out_max=%.6f\n",
                        cur_T, s_rel, s_cos, s_max, o_rel, o_cos, o_max);
            CHECK(s_rel < 5e-3, "GDN TF32 WY state rel L2 < 5e-3 vs FP32 recurrent");
            CHECK(s_cos > 0.99999, "GDN TF32 WY state cosine > 0.99999");
            CHECK(o_rel < 5e-3, "GDN TF32 WY output rel L2 < 5e-3 vs FP32 recurrent");
            CHECK(o_cos > 0.99999, "GDN TF32 WY output cosine > 0.99999");
        }
    }

    cudaFree(d_qkv); cudaFree(d_in); cudaFree(d_a); cudaFree(d_dt);
    cudaFree(d_s_fp32); cudaFree(d_s_tf32); cudaFree(d_o_fp32); cudaFree(d_o_tf32);
    std::printf("[PASS] test_gdn_chunkwise_wy_tf32_vs_fp32_recurrent\n");
}

// =============================================================================
// Direct Kernel Test 6: NVFP4 (MatNVFP4_SOA) hw16 Gate+Up, HW16 Down, and INT8 TC Prefill vs CPU
// =============================================================================
void test_nvfp4_gpu_kernels_vs_cpu() {
    constexpr int E = 2;
    constexpr int T = 6;   // verify batch for hw16 & HW16 Down
    constexpr int TP = 32; // prefill batch for INT8 TC MoE
    FastRng rng(777888ULL);

    // Build E experts of NVFP4 Gate+Up [512, 2048] each & Down [2048, 512] each
    std::vector<uint8_t> raw_g_w(size_t(E) * 512 * 1024), raw_u_w(size_t(E) * 512 * 1024);
    std::vector<uint8_t> raw_g_s(size_t(E) * 512 * 128),  raw_u_s(size_t(E) * 512 * 128);
    std::vector<uint8_t> raw_d_w(size_t(E) * 2048 * 256), raw_d_s(size_t(E) * 2048 * 32);
    std::vector<float>   s2_gu(E * 2), s2_dn(E);

    auto rand_fp8_scale = [&]() -> uint8_t {
        // Valid non-NaN positive/negative E4M3 scales in ~[0.125, 2.0]
        static constexpr uint8_t kValid[] = {0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C, 0x40, 0xB0, 0xB8};
        return kValid[rng.next_u64() % (sizeof(kValid) / sizeof(kValid[0]))];
    };
    for (auto& b : raw_g_w) b = uint8_t(rng.next_u64() & 0xFFu);
    for (auto& b : raw_u_w) b = uint8_t(rng.next_u64() & 0xFFu);
    for (auto& b : raw_d_w) b = uint8_t(rng.next_u64() & 0xFFu);
    for (auto& b : raw_g_s) b = rand_fp8_scale();
    for (auto& b : raw_u_s) b = rand_fp8_scale();
    for (auto& b : raw_d_s) b = rand_fp8_scale();
    for (int e = 0; e < E; ++e) {
        s2_gu[e * 2 + 0] = 0.05f + 0.02f * float(e);
        s2_gu[e * 2 + 1] = 0.06f + 0.02f * float(e);
        s2_dn[e]         = 0.04f + 0.01f * float(e);
    }

    // Pack to MatNVFP4_SOA
    std::vector<uint8_t>  gu_qs(size_t(E) * 1024 * 1024), dn_qs(size_t(E) * 2048 * 256);
    std::vector<uint16_t> gu_ds(size_t(E) * 1024 * 64),   dn_ds(size_t(E) * 2048 * 16);
    std::vector<float>    gu_s2_half(E * 2), dn_s2_half(E);
    for (int e = 0; e < E; ++e) {
        gu_s2_half[e * 2 + 0] = 0.5f * s2_gu[e * 2 + 0];
        gu_s2_half[e * 2 + 1] = 0.5f * s2_gu[e * 2 + 1];
        dn_s2_half[e]         = 0.5f * s2_dn[e];
        for (int r = 0; r < 512; ++r) {
            pack_nvfp4_row_prmt(
                raw_g_w.data() + (size_t(e) * 512 + r) * 1024,
                raw_g_s.data() + (size_t(e) * 512 + r) * 128,
                2048,
                gu_qs.data() + (size_t(e) * 1024 + r * 2 + 0) * 1024,
                gu_ds.data() + (size_t(e) * 1024 + r * 2 + 0) * 64);
            pack_nvfp4_row_prmt(
                raw_u_w.data() + (size_t(e) * 512 + r) * 1024,
                raw_u_s.data() + (size_t(e) * 512 + r) * 128,
                2048,
                gu_qs.data() + (size_t(e) * 1024 + r * 2 + 1) * 1024,
                gu_ds.data() + (size_t(e) * 1024 + r * 2 + 1) * 64);
        }
        for (int r = 0; r < 2048; ++r) {
            pack_nvfp4_row_prmt(
                raw_d_w.data() + (size_t(e) * 2048 + r) * 256,
                raw_d_s.data() + (size_t(e) * 2048 + r) * 32,
                512,
                dn_qs.data() + (size_t(e) * 2048 + r) * 256,
                dn_ds.data() + (size_t(e) * 2048 + r) * 16);
        }
    }

    // Synthetic Q8_1 activations for TP tokens
    std::vector<int8_t> h_xqs(size_t(TP) * 2048);
    std::vector<float>  h_xd(size_t(TP) * 64);
    for (int t = 0; t < TP; ++t) {
        for (int b = 0; b < 64; ++b) {
            h_xd[t * 64 + b] = 0.008f + 0.004f * rng.uniform();
            for (int j = 0; j < 32; ++j) h_xqs[t * 2048 + b * 32 + j] = int8_t(int(rng.next_u64() % 255) - 127);
        }
    }

    // Upload NVFP4 matrices & activations
    uint8_t *d_gu_qs = nullptr, *d_dn_qs = nullptr;
    uint16_t *d_gu_ds = nullptr, *d_dn_ds = nullptr;
    float *d_gu_s2 = nullptr, *d_dn_s2 = nullptr;
    int8_t *d_xqs = nullptr, *d_pqs = nullptr;
    float *d_xd = nullptr, *d_pd = nullptr, *d_ps = nullptr, *d_phid = nullptr, *d_pout = nullptr;
    int32_t *d_ue = nullptr, *d_uoff = nullptr, *d_nu = nullptr, *d_ptok = nullptr;
    int32_t *d_te = nullptr, *d_tp0 = nullptr, *d_tnt = nullptr, *d_nt = nullptr;

    CUDA_OK(cudaMalloc(&d_gu_qs, gu_qs.size()));
    CUDA_OK(cudaMalloc(&d_gu_ds, gu_ds.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_gu_s2, gu_s2_half.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_dn_qs, dn_qs.size()));
    CUDA_OK(cudaMalloc(&d_dn_ds, dn_ds.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_dn_s2, dn_s2_half.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_gu_qs, gu_qs.data(), gu_qs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gu_ds, gu_ds.data(), gu_ds.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gu_s2, gu_s2_half.data(), gu_s2_half.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dn_qs, dn_qs.data(), dn_qs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dn_ds, dn_ds.data(), dn_ds.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dn_s2, dn_s2_half.data(), dn_s2_half.size() * sizeof(float), cudaMemcpyHostToDevice));

    MatNVFP4_SOA m_gu{d_gu_qs, d_gu_ds, d_gu_s2, E * 1024, 2048};
    MatNVFP4_SOA m_dn{d_dn_qs, d_dn_ds, d_dn_s2, E * 2048, 512};

    CUDA_OK(cudaMalloc(&d_xqs, h_xqs.size()));
    CUDA_OK(cudaMalloc(&d_xd,  h_xd.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_xqs, h_xqs.data(), h_xqs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_xd,  h_xd.data(),  h_xd.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_OK(cudaMalloc(&d_pqs,  size_t(TP) * 512));
    CUDA_OK(cudaMalloc(&d_pd,   size_t(TP) * 16 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ps,   size_t(TP) * 16 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_phid, size_t(TP) * 512 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_pout, size_t(TP) * 2048 * sizeof(float)));

    // Part A: hw16 Gate+Up (p0..p1: expert 0 gets 1 token [fast path], expert 1 gets 5 tokens [multi-tok path]) + HW16 Down!
    std::vector<int32_t> h_ue = {0, 1}, h_uoff = {0, 1, T}, h_ptok = {0, 1, 2, 3, 4, 5};
    int32_t h_nu = 2;
    CUDA_OK(cudaMalloc(&d_ue, 2 * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_uoff, 3 * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_nu, sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_ptok, size_t(TP) * sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_ue,   h_ue.data(),   2 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_uoff, h_uoff.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_nu,   &h_nu,         sizeof(int32_t),     cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ptok, h_ptok.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    k_moe_batch_gate_up_quant_nvfp4_hw16<<<dim3(16, 2), 512>>>(
        m_gu, d_xqs, d_xd, d_ue, d_uoff, d_nu, d_ptok, d_pqs, d_pd, d_ps);
    k_moe_batch_down_nvfp4_prmt<<<dim3(128, 2), 256>>>(
        m_dn, d_pqs, d_pd, d_ue, d_uoff, d_nu, d_pout);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int8_t> g_pqs(size_t(T) * 512);
    std::vector<float>  g_pd(size_t(T) * 16), g_pout(size_t(T) * 2048);
    CUDA_OK(cudaMemcpy(g_pqs.data(),  d_pqs,  g_pqs.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_pd.data(),   d_pd,   g_pd.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_pout.data(), d_pout, g_pout.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU reference check for hw16 Gate+Up (via dequantized pair_hid) and HW16 Down!
    std::vector<float> w_row(2048), w_row2(2048);
    double max_gu_qstep = 0.0, max_dn_err = 0.0;
    for (int p = 0; p < T; ++p) {
        int e = (p == 0) ? 0 : 1;
        int tk = h_ptok[p];
        // Verify Gate+Up -> SiLU*Up against CPU
        for (int r = 0; r < 512; ++r) {
            dequant_nvfp4_row_f32(raw_g_w.data() + (size_t(e) * 512 + r) * 1024,
                                  raw_g_s.data() + (size_t(e) * 512 + r) * 128, s2_gu[e * 2 + 0], 2048, w_row.data());
            dequant_nvfp4_row_f32(raw_u_w.data() + (size_t(e) * 512 + r) * 1024,
                                  raw_u_s.data() + (size_t(e) * 512 + r) * 128, s2_gu[e * 2 + 1], 2048, w_row2.data());
            double gd = 0.0, ud = 0.0;
            for (int c = 0; c < 2048; ++c) {
                double xv = double(h_xqs[tk * 2048 + c]) * double(h_xd[tk * 64 + (c >> 5)]);
                gd += double(w_row[c])  * xv;
                ud += double(w_row2[c]) * xv;
            }
            double ref_h = (gd / (1.0 + std::exp(-gd))) * ud;
            double gpu_h = double(g_pqs[p * 512 + r]) * double(g_pd[p * 16 + (r >> 5)]);
            // Quantization step size is d = amax / 127; check error within 0.65 quantization steps + 1e-4
            double dstep = double(g_pd[p * 16 + (r >> 5)]);
            double err_h = std::fabs(gpu_h - ref_h);
            double qstep = (dstep > 1e-9) ? (err_h / dstep) : 0.0;
            if (qstep > max_gu_qstep) max_gu_qstep = qstep;
            CHECK(err_h <= 0.65 * dstep + 1e-4, "NVFP4 hw16 Gate+Up matches CPU within 0.65 Q8_1 quantization step");
        }
        // Verify HW16 Down against CPU using the exact Q8_1 hidden activations
        for (int r = 0; r < 2048; r += 31) {
            dequant_nvfp4_row_f32(raw_d_w.data() + (size_t(e) * 2048 + r) * 256,
                                  raw_d_s.data() + (size_t(e) * 2048 + r) * 32, s2_dn[e], 512, w_row.data());
            double ref_o = 0.0;
            for (int c = 0; c < 512; ++c) {
                ref_o += double(w_row[c]) * double(g_pqs[p * 512 + c]) * double(g_pd[p * 16 + (c >> 5)]);
            }
            double err_o = std::fabs(double(g_pout[p * 2048 + r]) - ref_o);
            if (err_o > max_dn_err) max_dn_err = err_o;
            CHECK(err_o < 5e-4 * (1.0 + std::fabs(ref_o)), "NVFP4 HW16 Down matches CPU within 5e-4 rel");
        }
    }

    // Part B: SM86 INT8 Tensor-Core NVFP4 Prefill Gate+Up & Down vs CPU!
    std::vector<int32_t> h_ptok_tc(TP);
    std::iota(h_ptok_tc.begin(), h_ptok_tc.end(), 0);
    int32_t h_te = 0, h_tp0 = 0, h_tnt = TP, h_nt = 1;
    CUDA_OK(cudaMalloc(&d_te,  sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_tp0, sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_tnt, sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_nt,  sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_ptok, h_ptok_tc.data(), TP * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_te,  &h_te,  sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_tp0, &h_tp0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_tnt, &h_tnt, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_nt,  &h_nt,  sizeof(int32_t), cudaMemcpyHostToDevice));

    k_moe_prefill_tc_gate_up_nvfp4<<<dim3(512 / 32, 1), 256>>>(
        m_gu, d_xqs, d_xd, d_te, d_tp0, d_tnt, d_nt, d_ptok, d_phid);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> g_phid(size_t(TP) * 512);
    CUDA_OK(cudaMemcpy(g_phid.data(), d_phid, g_phid.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_tc_gu = 0.0;
    for (int t = 0; t < TP; t += 5) {
        for (int r = 0; r < 512; r += 17) {
            dequant_nvfp4_row_f32(raw_g_w.data() + size_t(r) * 1024, raw_g_s.data() + size_t(r) * 128, s2_gu[0], 2048, w_row.data());
            dequant_nvfp4_row_f32(raw_u_w.data() + size_t(r) * 1024, raw_u_s.data() + size_t(r) * 128, s2_gu[1], 2048, w_row2.data());
            double gd = 0.0, ud = 0.0;
            for (int c = 0; c < 2048; ++c) {
                double xv = double(h_xqs[t * 2048 + c]) * double(h_xd[t * 64 + (c >> 5)]);
                gd += double(w_row[c])  * xv;
                ud += double(w_row2[c]) * xv;
            }
            double ref_h = (gd / (1.0 + std::exp(-gd))) * ud;
            double err_h = std::fabs(double(g_phid[t * 512 + r]) - ref_h);
            if (err_h > max_tc_gu) max_tc_gu = err_h;
            CHECK(err_h < 1e-3 * (1.0 + std::fabs(ref_h)), "NVFP4 TC prefill Gate+Up matches CPU within 1e-3 rel");
        }
    }

    // Quantize phid -> Q8_1 on CPU & run TC Down
    std::vector<int8_t> h_pqs_tc(size_t(TP) * 512);
    std::vector<float>  h_pd_tc(size_t(TP) * 16);
    for (int t = 0; t < TP; ++t) {
        for (int b = 0; b < 16; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(g_phid[t * 512 + b * 32 + j]));
            float sc = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            h_pd_tc[t * 16 + b] = sc;
            for (int j = 0; j < 32; ++j) {
                h_pqs_tc[t * 512 + b * 32 + j] = int8_t(std::clamp(int(std::lrintf(g_phid[t * 512 + b * 32 + j] * inv)), -127, 127));
            }
        }
    }
    CUDA_OK(cudaMemcpy(d_pqs, h_pqs_tc.data(), h_pqs_tc.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_pd,  h_pd_tc.data(),  h_pd_tc.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_moe_prefill_tc_down_nvfp4<<<dim3(2048 / 64, 1), 256>>>(
        m_dn, d_pqs, d_pd, d_te, d_tp0, d_tnt, d_nt, d_pout);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> g_pout_tc(size_t(TP) * 2048);
    CUDA_OK(cudaMemcpy(g_pout_tc.data(), d_pout, g_pout_tc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_tc_dn = 0.0;
    for (int t = 0; t < TP; t += 5) {
        for (int r = 0; r < 2048; r += 31) {
            dequant_nvfp4_row_f32(raw_d_w.data() + size_t(r) * 256, raw_d_s.data() + size_t(r) * 32, s2_dn[0], 512, w_row.data());
            double ref_o = 0.0;
            for (int c = 0; c < 512; ++c) {
                ref_o += double(w_row[c]) * double(h_pqs_tc[t * 512 + c]) * double(h_pd_tc[t * 16 + (c >> 5)]);
            }
            double err_o = std::fabs(double(g_pout_tc[t * 2048 + r]) - ref_o);
            if (err_o > max_tc_dn) max_tc_dn = err_o;
            CHECK(err_o < 5e-4 * (1.0 + std::fabs(ref_o)), "NVFP4 TC prefill Down matches CPU within 5e-4 rel");
        }
    }

    cudaFree(d_gu_qs); cudaFree(d_gu_ds); cudaFree(d_gu_s2);
    cudaFree(d_dn_qs); cudaFree(d_dn_ds); cudaFree(d_dn_s2);
    cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_pqs); cudaFree(d_pd); cudaFree(d_ps);
    cudaFree(d_phid); cudaFree(d_pout); cudaFree(d_ue); cudaFree(d_uoff); cudaFree(d_nu); cudaFree(d_ptok);
    cudaFree(d_te); cudaFree(d_tp0); cudaFree(d_tnt); cudaFree(d_nt);
    std::printf("[PASS] test_nvfp4_gpu_kernels_vs_cpu (hw16_gu_max=%.3f qstep, hw16_dn_max=%.6f, tc_gu_max=%.6f, tc_dn_max=%.6f)\n",
                max_gu_qstep, max_dn_err, max_tc_gu, max_tc_dn);
}

// =============================================================================
// Direct Kernel Test 7: GPU MSE-Optimal MatQ4_1_MMA TC (splitk verify + prefill) vs FP32 Reference
// =============================================================================
void test_q4_1_mma_tc_vs_cpu() {
    constexpr int N = 256;
    constexpr int K = 2048;
    constexpr int TV = 8;
    constexpr int TP = 64;
    FastRng rng(991122ULL);

    std::vector<float> h_w(size_t(N) * K);
    for (auto& v : h_w) v = (rng.uniform() - 0.5f) * 0.4f;

    std::vector<int8_t> h_xqs(size_t(TP) * K);
    std::vector<float>  h_xd(size_t(TP) * (K / 32)), h_xs(size_t(TP) * (K / 32));
    for (int t = 0; t < TP; ++t) {
        for (int b = 0; b < K / 32; ++b) {
            float d = 0.01f + 0.005f * rng.uniform();
            h_xd[t * (K / 32) + b] = d;
            int sum_q = 0;
            for (int j = 0; j < 32; ++j) {
                int8_t q = int8_t(int(rng.next_u64() % 255) - 127);
                h_xqs[t * K + b * 32 + j] = q;
                sum_q += int(q);
            }
            h_xs[t * (K / 32) + b] = d * float(sum_q);
        }
    }

    float *d_w = nullptr, *d_xd = nullptr, *d_xs = nullptr, *d_yv = nullptr, *d_yp = nullptr;
    int8_t* d_xqs = nullptr;
    uint4*  d_pair = nullptr;
    half2*  d_dm = nullptr;
    const size_t pair_n = size_t(N / 16) * (K / 64) * 32;
    const size_t dm_n   = size_t(N / 16) * (K / 32) * 16;

    CUDA_OK(cudaMalloc(&d_w,    h_w.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_pair, pair_n * sizeof(uint4)));
    CUDA_OK(cudaMalloc(&d_dm,   dm_n   * sizeof(half2)));
    CUDA_OK(cudaMalloc(&d_xqs,  h_xqs.size()));
    CUDA_OK(cudaMalloc(&d_xd,   h_xd.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_xs,   h_xs.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yv,   size_t(TV) * N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yp,   size_t(TP) * N * sizeof(float)));

    CUDA_OK(cudaMemcpy(d_w,   h_w.data(),   h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_xqs, h_xqs.data(), h_xqs.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_xd,  h_xd.data(),  h_xd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_xs,  h_xs.data(),  h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

    MatQ4_1_MMA W41{d_pair, d_dm, N, K};
    k_convert_f32_to_q4_1_mma_mse<<<dim3(N / 16, K / 64), 32>>>(d_w, W41, N, K, 0);
    k_gemm_q4_1_tc_splitk<8, K, TV><<<N / 16, 8 * 32>>>(W41, d_xqs, d_xd, d_xs, d_yv, N);
    k_gemm_q4_1_tc_prefill<K><<<dim3((N + 63) / 64, (TP + 63) / 64), 128>>>(W41, d_xqs, d_xd, d_xs, d_yp, N, TP);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> h_yv(size_t(TV) * N), h_yp(size_t(TP) * N);
    CUDA_OK(cudaMemcpy(h_yv.data(), d_yv, h_yv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_yp.data(), d_yp, h_yp.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 1. Verify verify-vs-prefill kernel consistency on tokens 0..TV-1 (same quantized weights!)
    double max_vp_diff = 0.0;
    for (int t = 0; t < TV; ++t) {
        for (int n = 0; n < N; ++n) {
            double df = std::fabs(double(h_yv[t * N + n]) - double(h_yp[t * N + n]));
            if (df > max_vp_diff) max_vp_diff = df;
        }
    }
    CHECK(max_vp_diff < 5e-4, "Q4_1 splitk verify vs TC prefill agree within 5e-4");

    // 2. Verify Q4_1 quantized GEMM cosine against unquantized FP32 weight GEMM
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int t = 0; t < TP; t += 4) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            const float* wr = h_w.data() + size_t(n) * K;
            for (int c = 0; c < K; ++c) {
                ref += double(wr[c]) * double(h_xqs[t * K + c]) * double(h_xd[t * (K / 32) + (c >> 5)]);
            }
            double gv = double(h_yp[t * N + n]);
            dot += ref * gv;
            na  += ref * ref;
            nb  += gv * gv;
        }
    }
    double cos_sim = dot / std::sqrt(std::max(1e-30, na * nb));
    CHECK(cos_sim > 0.996, "Q4_1 MMA TC GEMM cosine > 0.996 vs unquantized FP32 weights");

    cudaFree(d_w); cudaFree(d_pair); cudaFree(d_dm);
    cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_xs); cudaFree(d_yv); cudaFree(d_yp);
    std::printf("[PASS] test_q4_1_mma_tc_vs_cpu (verify_vs_prefill_max_diff=%.6f, fp32_ref_cos=%.6f)\n",
                max_vp_diff, cos_sim);
}

} // namespace

int main() {
    int dev_count = 0;
    CUDA_OK(cudaGetDeviceCount(&dev_count));
    if (dev_count < 1) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    const int dev_id = (dev_count > 1) ? 1 : 0;
    CUDA_OK(cudaSetDevice(dev_id)); // run on clean GPU 1 when available
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev_id));
    std::time_t now = std::time(nullptr);
    std::tm utc_tm{};
    gmtime_r(&now, &utc_tm);
    char ts[32] = {};
    std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
#ifdef SILEX_GIT_COMMIT
    const char* git_commit = SILEX_GIT_COMMIT;
#else
    const char* git_commit = "unknown";
#endif
#ifdef SILEX_GIT_DIRTY
    const int git_dirty = SILEX_GIT_DIRTY;
#else
    const int git_dirty = 0;
#endif
    std::printf("# test_gpu_sampler_verify | git_commit=%s | git_dirty=%d | timestamp_utc=%s | gpu=%d (%s, sm_%d%d)\n",
                git_commit, git_dirty, ts, dev_id, prop.name, prop.major, prop.minor);
    test_full_vocab_uniform_temp();
    test_sharded_2gpu_and_per_pos_inv_temp();
    test_q6k_soa_gpu_kernel_vs_cpu();
    test_prefill_vs_decode_top512_selection();
    test_gdn_chunkwise_wy_tf32_vs_fp32_recurrent();
    test_nvfp4_gpu_kernels_vs_cpu();
    test_q4_1_mma_tc_vs_cpu();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL GPU SAMPLER KERNEL VERIFICATION TESTS PASSED!\n");
    return 0;
}
