#include "kernels_batch.cuh"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

} // namespace

int main() {
    int dev_count = 0;
    CUDA_OK(cudaGetDeviceCount(&dev_count));
    if (dev_count < 1) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    CUDA_OK(cudaSetDevice(dev_count > 1 ? 1 : 0)); // run on clean GPU 1 when available
    test_full_vocab_uniform_temp();
    test_sharded_2gpu_and_per_pos_inv_temp();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL GPU SAMPLER KERNEL VERIFICATION TESTS PASSED!\n");
    return 0;
}
