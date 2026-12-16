#pragma once

#include "kv_cache.cuh"
#include "model_common.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <numeric>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef SILEX_GIT_COMMIT
#define SILEX_GIT_COMMIT "unknown"
#endif
#ifndef SILEX_GIT_DIRTY
#define SILEX_GIT_DIRTY 1
#endif

namespace q4 {

// Friend-only test probe for reading QSA sparse indexer state without exposing
// debug hooks on the public Qwen4Engine / Qwen4Engine1GPU interfaces.
struct SparseParityProbe {
    template <typename EngT>
    static const auto& rank(const EngT& eng, int rank) {
        return eng.st_[rank];
    }

    template <typename EngT>
    static const auto& slot(const EngT& eng, int sid) {
        return eng.slots_[sid];
    }

    template <typename EngT>
    static void set_trace_sink(EngT& eng, LayerTraceSink* sink) {
        eng.trace_sink_ = sink;
    }

    template <typename EngT>
    static void read_last_qsa_sel_blocks(const EngT& eng, int idx, int32_t out_512[kIdxTopBlocks]) {
        if constexpr (requires { eng.st_[0].b_idx_sel_blocks; }) {
            if (idx < 0 || idx >= kMaxPrefillT || !eng.st_[0].b_idx_sel_blocks) return;
            Q4_CUDA_CHECK(cudaSetDevice(0));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.st_[0].comp_s));
            Q4_CUDA_CHECK(cudaMemcpy(
                out_512,
                eng.st_[0].b_idx_sel_blocks + size_t(idx) * kIdxTopBlocks,
                size_t(kIdxTopBlocks) * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
        } else {
            if (idx < 0 || idx >= EngT::kMaxChunkT || !eng.b_idx_sel_blocks_) return;
            Q4_CUDA_CHECK(cudaSetDevice(eng.dev_id_));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.stream_));
            Q4_CUDA_CHECK(cudaMemcpy(
                out_512,
                eng.b_idx_sel_blocks_ + size_t(idx) * kIdxTopBlocks,
                size_t(kIdxTopBlocks) * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
        }
    }

    template <typename EngT>
    static void read_last_qsa_scores(const EngT& eng, int score_row, int n_blocks, float* out_scores) {
        if constexpr (requires { eng.st_[0].b_idx_scores; }) {
            if (score_row < 0 || score_row >= 64 || n_blocks <= 0 || !eng.st_[0].b_idx_scores) return;
            const int nb = std::min(n_blocks, eng.st_[0].max_idx_blocks);
            Q4_CUDA_CHECK(cudaSetDevice(0));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.st_[0].comp_s));
            Q4_CUDA_CHECK(cudaMemcpy(
                out_scores,
                eng.st_[0].b_idx_scores + size_t(score_row) * eng.st_[0].max_idx_blocks,
                size_t(nb) * sizeof(float),
                cudaMemcpyDeviceToHost));
        } else {
            if (score_row < 0 || score_row >= EngT::kMaxChunkT || n_blocks <= 0 || !eng.b_idx_scores_) return;
            const int nb = std::min(n_blocks, eng.max_idx_blocks_);
            Q4_CUDA_CHECK(cudaSetDevice(eng.dev_id_));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.stream_));
            Q4_CUDA_CHECK(cudaMemcpy(
                out_scores,
                eng.b_idx_scores_ + size_t(score_row) * eng.max_idx_blocks_,
                size_t(nb) * sizeof(float),
                cudaMemcpyDeviceToHost));
        }
    }

    template <typename EngT>
    static void read_idx_k_pool(const EngT& eng, int qi, int n_blocks, float* out_k_f32) {
        if constexpr (requires { eng.st_[0].idx_k_pool_qs; }) {
            if (qi < 0 || qi >= 10 || n_blocks <= 0 || !eng.st_[0].idx_k_pool_qs[qi]) return;
            const int nb = std::min(n_blocks, eng.st_[0].max_idx_blocks);
            const int n_pg = std::min((nb + kIdxBlocksPerPg - 1) / kIdxBlocksPerPg, eng.st_[0].max_pages);
            std::vector<int32_t> h_ptbl(static_cast<size_t>(n_pg));
            std::vector<int8_t>  h_qs(static_cast<size_t>(eng.st_[0].max_idx_blocks) * 128);
            std::vector<uint16_t> h_d(static_cast<size_t>(eng.st_[0].max_idx_blocks) * 4);
            Q4_CUDA_CHECK(cudaSetDevice(0));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.st_[0].comp_s));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.st_[0].copy_s));
            Q4_CUDA_CHECK(cudaMemcpy(h_ptbl.data(), eng.st_[0].d_page_table, size_t(n_pg) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CUDA_CHECK(cudaMemcpy(h_qs.data(), eng.st_[0].idx_k_pool_qs[qi], h_qs.size(), cudaMemcpyDeviceToHost));
            Q4_CUDA_CHECK(cudaMemcpy(h_d.data(),  eng.st_[0].idx_k_pool_d[qi],  h_d.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (int b = 0; b < nb; ++b) {
                const size_t phys_blk = size_t(h_ptbl[b >> 5]) * kIdxBlocksPerPg + (b & 31);
                for (int g = 0; g < 4; ++g) {
                    const float sc = fp16_bits_to_f32(h_d[phys_blk * 4 + g]);
                    for (int i = 0; i < 32; ++i) {
                        out_k_f32[size_t(b) * 128 + g * 32 + i] = float(h_qs[phys_blk * 128 + g * 32 + i]) * sc;
                    }
                }
            }
        } else {
            if (qi < 0 || qi >= 10 || n_blocks <= 0 || !eng.idx_k_pool_qs_[qi]) return;
            const int nb = std::min(n_blocks, eng.max_idx_blocks_);
            const int n_pg = std::min((nb + kIdxBlocksPerPg - 1) / kIdxBlocksPerPg, eng.max_pages_);
            std::vector<int32_t> h_ptbl(static_cast<size_t>(n_pg));
            std::vector<int8_t>  h_qs(static_cast<size_t>(eng.max_idx_blocks_) * 128);
            std::vector<uint16_t> h_d(static_cast<size_t>(eng.max_idx_blocks_) * 4);
            Q4_CUDA_CHECK(cudaSetDevice(eng.dev_id_));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.stream_));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.copy_s_));
            Q4_CUDA_CHECK(cudaMemcpy(h_ptbl.data(), eng.d_page_table_, size_t(n_pg) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            Q4_CUDA_CHECK(cudaMemcpy(h_qs.data(), eng.idx_k_pool_qs_[qi], h_qs.size(), cudaMemcpyDeviceToHost));
            Q4_CUDA_CHECK(cudaMemcpy(h_d.data(),  eng.idx_k_pool_d_[qi],  h_d.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (int b = 0; b < nb; ++b) {
                const size_t phys_blk = size_t(h_ptbl[b >> 5]) * kIdxBlocksPerPg + (b & 31);
                for (int g = 0; g < 4; ++g) {
                    const float sc = fp16_bits_to_f32(h_d[phys_blk * 4 + g]);
                    for (int i = 0; i < 32; ++i) {
                        out_k_f32[size_t(b) * 128 + g * 32 + i] = float(h_qs[phys_blk * 128 + g * 32 + i]) * sc;
                    }
                }
            }
        }
    }

    // Run production graphed stochastic verify (T=2..8, commit=false) and read all T full-vocab logit rows.
    template <typename EngT>
    static void verify_and_read_logits(EngT& eng, const int32_t* toks, int T, std::vector<std::vector<float>>& out_logits) {
        out_logits.assign(static_cast<size_t>(T), std::vector<float>(Qwen4Config::kVocab, 0.0f));
        if constexpr (requires { eng.st_[0].b_lm_logits; }) {
            eng.run_batch_forward(toks, T, /*commit_immediately=*/false, /*compute_logits=*/true,
                                  /*need_sampling_stats=*/true, nullptr, 1.0f, /*capture_taps=*/false);
            constexpr int half_v = Qwen4Config::kVocab / 2;
            std::vector<float> tmp(static_cast<size_t>(T) * half_v);
            for (int r = 0; r < 2; ++r) {
                Q4_CUDA_CHECK(cudaSetDevice(r));
                Q4_CUDA_CHECK(cudaStreamSynchronize(eng.st_[r].comp_s));
                Q4_CUDA_CHECK(cudaMemcpy(tmp.data(), eng.st_[r].b_lm_logits,
                                         tmp.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    std::memcpy(out_logits[static_cast<size_t>(t)].data() + size_t(r) * half_v,
                                tmp.data() + size_t(t) * half_v, size_t(half_v) * sizeof(float));
                }
            }
        } else {
            eng.run_batch(toks, T, /*commit_immediately=*/false, /*compute_logits=*/true,
                          /*need_sampling_stats=*/true, nullptr, 1.0f, /*capture_taps=*/false);
            Q4_CUDA_CHECK(cudaSetDevice(eng.dev_id_));
            Q4_CUDA_CHECK(cudaStreamSynchronize(eng.stream_));
            std::vector<float> tmp(static_cast<size_t>(T) * Qwen4Config::kVocab);
            Q4_CUDA_CHECK(cudaMemcpy(tmp.data(), eng.b_lm_logits_,
                                     tmp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                std::memcpy(out_logits[static_cast<size_t>(t)].data(),
                            tmp.data() + size_t(t) * Qwen4Config::kVocab,
                            size_t(Qwen4Config::kVocab) * sizeof(float));
            }
        }
    }
};

struct NamedPrompt {
    std::string name;
    std::vector<int32_t> tokens;
};

inline std::vector<int32_t> read_i32_bin_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<int32_t> out(sz / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(int32_t)));
    return out;
}

inline std::vector<int32_t> make_synthetic_prompt(int len, int seed_mul = 131, int seed_add = 17) {
    std::vector<int32_t> out(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
        out[static_cast<size_t>(i)] = 100 + ((i * seed_mul + seed_add) % 3900);
    }
    return out;
}

// CPU exact top-512 reference matching idx_select_top512_det_cta:
// selects top 512 blocks by score (ties broken by smaller block index) and
// emits strict winners (score > cutoff) in ascending block index, followed by
// cutoff ties (score == cutoff) in ascending block index.
inline void cpu_select_top512_det(const float* scores, int n_blocks, int32_t out_512[kIdxTopBlocks]) {
    std::vector<int32_t> ord(static_cast<size_t>(n_blocks));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
        return scores[a] > scores[b];
    });
    const float cutoff = scores[ord[kIdxTopBlocks - 1]];
    int w = 0;
    for (int b = 0; b < n_blocks && w < kIdxTopBlocks; ++b) {
        if (scores[b] > cutoff) out_512[w++] = b;
    }
    for (int b = 0; b < n_blocks && w < kIdxTopBlocks; ++b) {
        if (scores[b] == cutoff) out_512[w++] = b;
    }
}

struct LogitGapInfo {
    int32_t top1_id = -1;
    int32_t top2_id = -1;
    float top1_val = -1e30f;
    float top2_val = -1e30f;
    float gap = 0.0f;
    float other_delta = 0.0f; // top1_val - logits[other_tok]
    int other_rank = 1;       // 1-based rank of other_tok in logits
};

inline LogitGapInfo inspect_logit_gap(const std::vector<float>& logits, int32_t other_tok) {
    LogitGapInfo info;
    const int n = static_cast<int>(logits.size());
    for (int i = 0; i < n; ++i) {
        const float v = logits[static_cast<size_t>(i)];
        if (v > info.top1_val) {
            info.top2_val = info.top1_val;
            info.top2_id  = info.top1_id;
            info.top1_val = v;
            info.top1_id  = i;
        } else if (v > info.top2_val) {
            info.top2_val = v;
            info.top2_id  = i;
        }
    }
    info.gap = info.top1_val - info.top2_val;
    if (other_tok >= 0 && other_tok < n) {
        const float ov = logits[static_cast<size_t>(other_tok)];
        info.other_delta = info.top1_val - ov;
        int higher = 0;
        for (int i = 0; i < n; ++i) {
            if (logits[static_cast<size_t>(i)] > ov) higher++;
        }
        info.other_rank = higher + 1;
    }
    return info;
}

struct LogitsDivReport {
    double kl_ab = 0.0; // KL(softmax(a) || softmax(b))
    double kl_ba = 0.0; // KL(softmax(b) || softmax(a))
    double js    = 0.0; // Jensen-Shannon divergence (nats)
    double max_abs_diff = 0.0;
};

inline LogitsDivReport compute_logits_kl_js(const std::vector<float>& la, const std::vector<float>& lb) {
    LogitsDivReport r;
    const size_t n = std::min(la.size(), lb.size());
    if (n == 0) return r;
    double ma = -1e300, mb = -1e300;
    for (size_t i = 0; i < n; ++i) {
        ma = std::max(ma, double(la[i]));
        mb = std::max(mb, double(lb[i]));
        r.max_abs_diff = std::max(r.max_abs_diff, std::abs(double(la[i]) - double(lb[i])));
    }
    double za = 0.0, zb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        za += std::exp(double(la[i]) - ma);
        zb += std::exp(double(lb[i]) - mb);
    }
    const double lza = std::log(za) + ma;
    const double lzb = std::log(zb) + mb;
    double kl_ab = 0.0, kl_ba = 0.0, js = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double lpa = double(la[i]) - lza;
        const double lpb = double(lb[i]) - lzb;
        const double pa = std::exp(lpa);
        const double pb = std::exp(lpb);
        if (pa > 1e-30) kl_ab += pa * (lpa - lpb);
        if (pb > 1e-30) kl_ba += pb * (lpb - lpa);
        const double m = 0.5 * (pa + pb);
        if (m > 1e-30) {
            const double lm = std::log(m);
            if (pa > 1e-30) js += 0.5 * pa * (lpa - lm);
            if (pb > 1e-30) js += 0.5 * pb * (lpb - lm);
        }
    }
    r.kl_ab = std::max(0.0, kl_ab);
    r.kl_ba = std::max(0.0, kl_ba);
    r.js    = std::max(0.0, js);
    return r;
}

struct ScoreDiffReport {
    int exact_ordered = 0;
    int set_overlap = 0;
    int n_disagree = 0;
    int gpu_sel_a_exact = 0;
    int gpu_sel_b_exact = 0;
    bool fixed_blocks_ok = true;
    double max_score_diff = 0.0;
    double rms_score_diff = 0.0;
    double score_span = 0.0;
    double max_rel_diff = 0.0;
    double rms_rel_diff = 0.0;
    bool selector_ok = true;
};

inline ScoreDiffReport analyze_sparse_pair(
    const char* label,
    const int32_t sel_a[kIdxTopBlocks],
    const float* scores_a,
    const int32_t sel_b[kIdxTopBlocks],
    const float* scores_b,
    int n_blocks
) {
    ScoreDiffReport r;

    // 1. Exact verification: GPU top-512 radix selector vs exact CPU reference on both modes.
    int32_t ref_a[kIdxTopBlocks] = {}, ref_b[kIdxTopBlocks] = {};
    cpu_select_top512_det(scores_a, n_blocks, ref_a);
    cpu_select_top512_det(scores_b, n_blocks, ref_b);
    for (int i = 0; i < kIdxTopBlocks; ++i) {
        if (sel_a[i] == ref_a[i]) r.gpu_sel_a_exact++;
        if (sel_b[i] == ref_b[i]) r.gpu_sel_b_exact++;
        if (sel_a[i] == sel_b[i]) r.exact_ordered++;
    }

    std::unordered_set<int32_t> sa(sel_a, sel_a + kIdxTopBlocks);
    std::unordered_set<int32_t> sb(sel_b, sel_b + kIdxTopBlocks);
    for (int i = 0; i < kIdxTopBlocks; ++i) {
        if (sa.count(sel_b[i])) r.set_overlap++;
    }

    // 2. Exact verification: all sink and local blocks are fixed 1e30f and always selected.
    for (int b = 0; b < n_blocks; ++b) {
        const bool is_fixed = (b < kIdxSinkBlocks) || (b >= n_blocks - kIdxLocalBlocks);
        if (is_fixed) {
            if (scores_a[b] < 1e29f || scores_b[b] < 1e29f || !sa.count(b) || !sb.count(b)) {
                r.fixed_blocks_ok = false;
            }
        }
    }

    // 3. Measure candidate score difference between modes.
    const int c_lo = kIdxSinkBlocks;
    const int c_hi = n_blocks - kIdxLocalBlocks;
    double sum_sq = 0.0;
    double min_a = 1e30, max_a = -1e30;
    int n_cand = 0;
    for (int b = c_lo; b < c_hi; ++b) {
        const double va = double(scores_a[b]);
        const double vb = double(scores_b[b]);
        if (va < min_a) min_a = va;
        if (va > max_a) max_a = va;
        const double d = std::abs(va - vb);
        if (d > r.max_score_diff) r.max_score_diff = d;
        sum_sq += d * d;
        n_cand++;
        if ((sa.count(b) != 0) != (sb.count(b) != 0)) r.n_disagree++;
    }
    r.rms_score_diff = (n_cand > 0) ? std::sqrt(sum_sq / double(n_cand)) : 0.0;
    r.score_span     = std::max(0.0, max_a - min_a);
    r.max_rel_diff   = (r.score_span > 1e-9) ? (r.max_score_diff / r.score_span) : 0.0;
    r.rms_rel_diff   = (r.score_span > 1e-9) ? (r.rms_score_diff / r.score_span) : 0.0;
    r.selector_ok    = (r.gpu_sel_a_exact == kIdxTopBlocks) &&
                       (r.gpu_sel_b_exact == kIdxTopBlocks) &&
                       r.fixed_blocks_ok;

    std::printf(
        "[SPARSE-PARITY] %-34s | exact=%3d/512 set=%3d/512 | "
        "max_d=%.4f (%.3fxspan) rms_d=%.4f (%.3fxspan) span=%.2f | "
        "cpu_sel=%d/%d fixed=%d -> %s\n",
        label, r.exact_ordered, r.set_overlap,
        r.max_score_diff, r.max_rel_diff, r.rms_score_diff, r.rms_rel_diff, r.score_span,
        r.gpu_sel_a_exact, r.gpu_sel_b_exact, int(r.fixed_blocks_ok),
        r.selector_ok ? "OK" : "FAIL");
    return r;
}

struct KPoolReport {
    int n_blocks = 0;
    int n_boundary = 0;
    double cos_mean = 0.0;
    double cos_min = 1.0;
    double boundary_cos_min = 1.0;
    double interior_cos_min = 1.0;
    double max_abs_diff = 0.0;
    int worst_block = -1;
};

inline KPoolReport compare_idx_k_pool(
    const char* tag,
    const std::vector<float>& k_pf,
    const std::vector<float>& k_t1,
    int n_blocks,
    int chunk_size
) {
    KPoolReport r;
    r.n_blocks = n_blocks;
    const int blk_per_chunk = std::max(1, chunk_size / kIdxBlockSize);
    double cos_sum = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int d = 0; d < kIdxDim; ++d) {
            const double a = double(k_pf[size_t(b) * kIdxDim + d]);
            const double v = double(k_t1[size_t(b) * kIdxDim + d]);
            dot += a * v;
            na += a * a;
            nb += v * v;
            const double ad = std::abs(a - v);
            if (ad > r.max_abs_diff) r.max_abs_diff = ad;
        }
        const double cs = dot / (std::sqrt(na * nb) + 1e-12);
        cos_sum += cs;
        if (cs < r.cos_min) { r.cos_min = cs; r.worst_block = b; }
        const int rem = b % blk_per_chunk;
        const bool is_boundary = (rem == 0) || (rem == blk_per_chunk - 1) || (b == n_blocks - 1);
        if (is_boundary) {
            r.n_boundary++;
            if (cs < r.boundary_cos_min) r.boundary_cos_min = cs;
        } else {
            if (cs < r.interior_cos_min) r.interior_cos_min = cs;
        }
    }
    r.cos_mean = (n_blocks > 0) ? (cos_sum / double(n_blocks)) : 1.0;
    std::printf(
        "[%-13s] blocks=%d (boundary=%d, chunk=%d) | cos_mean=%.6f cos_min=%.6f (blk=%d) | "
        "boundary_cos_min=%.6f interior_cos_min=%.6f | max_abs=%.4f\n",
        tag, r.n_blocks, r.n_boundary, chunk_size, r.cos_mean, r.cos_min, r.worst_block,
        r.boundary_cos_min, r.interior_cos_min, r.max_abs_diff);
    return r;
}

template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_sparse_parity_suite(
    EngineT& eng,
    const char* engine_label,
    const char* quant_label,
    const char* prefill_label,
    int gpu_id,
    int chunk_size,
    bool strict_det_repeat,
    const std::vector<NamedPrompt>& prompts,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    cudaDeviceProp prop{};
    cudaSetDevice(gpu_id);
    cudaGetDeviceProperties(&prop, gpu_id);
    std::time_t now = std::time(nullptr);
    char utc_buf[64] = {};
    std::strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::printf(
        "========================================================================\n"
        "[SPARSE-PARITY-HEADER] engine=%s quant=%s git_commit=%s git_dirty=%d utc=%s\n"
        "[SPARSE-PARITY-HEADER] gpu=%d (%s sm_%d%d) chunk_size=%d moe_hw16=%d f32_router=%d f32_allreduce=%d strict_det_repeat=%d prompts=%zu\n"
        "========================================================================\n",
        engine_label, quant_label, SILEX_GIT_COMMIT, SILEX_GIT_DIRTY, utc_buf,
        gpu_id, prop.name, prop.major, prop.minor, chunk_size,
        int(silex_moe_hw16()), int(silex_f32_router()), int(silex_f32_allreduce()), int(strict_det_repeat), prompts.size());

    constexpr int kRolloutSteps = 8;
    // Token-flip guardrail: only allow a greedy argmax flip when BOTH modes see a genuine
    // near-tie (min top-1/top-2 gap <= 0.50, max gap <= 1.00, and competing winner within 0.50
    // logits in the tighter mode). Confident (> 1.0 logit) flips fail loudly.
    constexpr float kMaxAllowedFlipMinGap   = 0.50f;
    constexpr float kMaxAllowedFlipMaxGap   = 1.00f;
    constexpr float kMaxAllowedFlipMinDelta = 0.50f;

    const std::vector<int32_t> peer_prompt = make_synthetic_prompt(256, 97, 5);
    std::vector<float> logits_pf(Qwen4Config::kVocab);
    std::vector<float> logits_t1(Qwen4Config::kVocab);
    std::vector<float> logits_c8(Qwen4Config::kVocab);
    std::vector<float> logits_pf_s0(Qwen4Config::kVocab);
    std::vector<float> logits_t1_s0(Qwen4Config::kVocab);
    bool all_pass = true;

    std::string lbl_pf_last = std::string(prefill_label) + " vs 1tok (last)";
    std::string lbl_c8_last = "chunk8_prefill vs 1tok (last)";

    for (const auto& np : prompts) {
        const int prompt_len = static_cast<int>(np.tokens.size());
        if (prompt_len < 2304) {
            std::fprintf(stderr, "FAIL: prompt '%s' too short (%d < 2304)\n", np.name.c_str(), prompt_len);
            return 4;
        }
        const int n_blocks_last = (prompt_len - 1) >> 2;
        const int n_blocks_next = prompt_len >> 2;
        const int last_sel_idx  = (prompt_len - 1) % chunk_size;
        const int last_sc_row   = (prompt_len - 1) % 64;

        std::printf("\n--- Prompt: %s (len=%d, n_blocks_last=%d, n_blocks_next=%d) ---\n",
                    np.name.c_str(), prompt_len, n_blocks_last, n_blocks_next);

        // 1. Default chunked prefill + 8-step greedy rollout
        int32_t sel_pf_last[kIdxTopBlocks] = {}, sel_pf_next[kIdxTopBlocks] = {};
        std::vector<float> sc_pf_last(static_cast<size_t>(n_blocks_last), 0.0f);
        std::vector<float> sc_pf_next(static_cast<size_t>(n_blocks_next), 0.0f);
        std::vector<float> kpool_pf(static_cast<size_t>(n_blocks_next) * kIdxDim, 0.0f);
        eng.reset_sequence();
        int32_t pf_anchor = do_prefill(np.tokens.data(), prompt_len, logits_pf.data());
        SparseParityProbe::read_last_qsa_sel_blocks(eng, last_sel_idx, sel_pf_last);
        SparseParityProbe::read_last_qsa_scores(eng, last_sc_row, n_blocks_last, sc_pf_last.data());
        SparseParityProbe::read_idx_k_pool(eng, 9, n_blocks_next, kpool_pf.data());

        std::vector<int32_t> pf_rollout(kRolloutSteps, -1);
        int32_t cur = pf_anchor;
        for (int s = 0; s < kRolloutSteps; ++s) {
            cur = do_step(cur, true, (s == 0) ? logits_pf_s0.data() : nullptr);
            pf_rollout[static_cast<size_t>(s)] = cur;
            if (s == 0) {
                SparseParityProbe::read_last_qsa_sel_blocks(eng, 0, sel_pf_next);
                SparseParityProbe::read_last_qsa_scores(eng, 0, n_blocks_next, sc_pf_next.data());
            }
        }

        // 2. Token-by-token 1-tok decode + 8-step greedy rollout
        int32_t sel_t1_last[kIdxTopBlocks] = {}, sel_t1_next[kIdxTopBlocks] = {};
        std::vector<float> sc_t1_last(static_cast<size_t>(n_blocks_last), 0.0f);
        std::vector<float> sc_t1_next(static_cast<size_t>(n_blocks_next), 0.0f);
        std::vector<float> kpool_t1(static_cast<size_t>(n_blocks_next) * kIdxDim, 0.0f);
        eng.reset_sequence();
        int32_t t1_anchor = -1;
        for (int i = 0; i < prompt_len; ++i) {
            const bool is_last = (i == prompt_len - 1);
            t1_anchor = do_step(np.tokens[static_cast<size_t>(i)], is_last, is_last ? logits_t1.data() : nullptr);
        }
        SparseParityProbe::read_last_qsa_sel_blocks(eng, 0, sel_t1_last);
        SparseParityProbe::read_last_qsa_scores(eng, 0, n_blocks_last, sc_t1_last.data());
        SparseParityProbe::read_idx_k_pool(eng, 9, n_blocks_next, kpool_t1.data());

        std::vector<int32_t> t1_rollout(kRolloutSteps, -1);
        cur = pf_anchor; // Identical step-0 probe token for apples-to-apples (+1) scoring
        for (int s = 0; s < kRolloutSteps; ++s) {
            cur = do_step(cur, true, (s == 0) ? logits_t1_s0.data() : nullptr);
            t1_rollout[static_cast<size_t>(s)] = cur;
            if (s == 0) {
                SparseParityProbe::read_last_qsa_sel_blocks(eng, 0, sel_t1_next);
                SparseParityProbe::read_last_qsa_scores(eng, 0, n_blocks_next, sc_t1_next.data());
            }
        }

        // 3. Ablation A: prefill in T <= 8 chunks (T<=8 batch kernels without T>8 chunking / TC)
        int32_t sel_c8_last[kIdxTopBlocks] = {};
        std::vector<float> sc_c8_last(static_cast<size_t>(n_blocks_last), 0.0f);
        std::vector<float> kpool_c8(static_cast<size_t>(n_blocks_next) * kIdxDim, 0.0f);
        eng.reset_sequence();
        int32_t c8_anchor = -1;
        int c8_last_nb = 1;
        for (int off = 0; off < prompt_len; off += 8) {
            const int nb = std::min(8, prompt_len - off);
            const bool is_last = (off + nb == prompt_len);
            c8_last_nb = nb;
            c8_anchor = do_prefill(np.tokens.data() + off, nb, is_last ? logits_c8.data() : nullptr);
        }
        SparseParityProbe::read_last_qsa_sel_blocks(eng, c8_last_nb - 1, sel_c8_last);
        SparseParityProbe::read_last_qsa_scores(eng, c8_last_nb - 1, n_blocks_last, sc_c8_last.data());
        SparseParityProbe::read_idx_k_pool(eng, 9, n_blocks_next, kpool_c8.data());

        // 4. Ragged B=2 twice (slot 0 = prompt, slot 1 = shorter peer_prompt of 256 tokens)
        int32_t sel_rag_next[kIdxTopBlocks] = {}, sel_rag_rep[kIdxTopBlocks] = {};
        std::vector<float> sc_rag_next(static_cast<size_t>(n_blocks_next), 0.0f);
        std::vector<float> sc_rag_rep(static_cast<size_t>(n_blocks_next), 0.0f);
        std::vector<int32_t> rag_rollout[2];
        int32_t rag_anchor[2] = {-1, -1};
        bool rag_ok = true;
        for (int rep = 0; rep < 2; ++rep) {
            rag_rollout[rep].assign(kRolloutSteps, -1);
            eng.reset_sequence();
            int s0 = eng.alloc_slot();
            int s1 = eng.alloc_slot();
            SamplingParams sp_g;
            sp_g.temperature = 0.0f;
            FastRng rng0(42), rng1(43);
            auto to_tok = [](const auto& v) -> int32_t {
                using V = std::decay_t<decltype(v)>;
                if constexpr (std::is_integral_v<V>) return static_cast<int32_t>(v);
                else return v.next_token;
            };
            int32_t a0 = to_tok(eng.prefill_slot(s0, np.tokens.data(), prompt_len, nullptr, 0, sp_g, rng0));
            int32_t a1 = to_tok(eng.prefill_slot(s1, peer_prompt.data(), static_cast<int>(peer_prompt.size()), nullptr, 0, sp_g, rng1));
            rag_anchor[rep] = a0;
            int sids[2] = {s0, s1};
            SamplingParams sps[2] = {sp_g, sp_g};
            FastRng rngs[2] = {rng0, rng1};
            int32_t cur_toks[2] = {pf_anchor, a1}; // Identical step-0 probe token for slot 0 apples-to-apples scoring
            for (int s = 0; s < kRolloutSteps; ++s) {
                int32_t out_tmp[2] = {-1, -1};
                rag_ok = rag_ok && eng.decode_slots_ragged(sids, cur_toks, 2, sps, rngs, out_tmp);
                rag_rollout[rep][static_cast<size_t>(s)] = out_tmp[0];
                cur_toks[0] = out_tmp[0];
                cur_toks[1] = out_tmp[1];
                if (s == 0) {
                    SparseParityProbe::read_last_qsa_sel_blocks(eng, 0, rep == 0 ? sel_rag_next : sel_rag_rep);
                    SparseParityProbe::read_last_qsa_scores(eng, 0, n_blocks_next,
                        rep == 0 ? sc_rag_next.data() : sc_rag_rep.data());
                }
            }
            eng.free_slot(s0);
            eng.free_slot(s1);
        }

        // Compare K-pool and score pairs (including Ablation A: chunk8 vs 1tok)
        auto kp    = compare_idx_k_pool("SPARSE-KPOOL",    kpool_pf, kpool_t1, n_blocks_next, chunk_size);
        auto kp_c8 = compare_idx_k_pool("ABLATE-C8-KPL",   kpool_c8, kpool_t1, n_blocks_next, 8);
        auto r_last = analyze_sparse_pair(lbl_pf_last.c_str(),            sel_pf_last,  sc_pf_last.data(),  sel_t1_last, sc_t1_last.data(), n_blocks_last);
        auto r_c8   = analyze_sparse_pair(lbl_c8_last.c_str(),            sel_c8_last,  sc_c8_last.data(),  sel_t1_last, sc_t1_last.data(), n_blocks_last);
        auto r_next = analyze_sparse_pair("post_prefill vs 1tok (+1)",    sel_pf_next,  sc_pf_next.data(),  sel_t1_next, sc_t1_next.data(), n_blocks_next);
        auto r_rag  = analyze_sparse_pair("ragged_B2 vs single (+1)",     sel_rag_next, sc_rag_next.data(), sel_pf_next, sc_pf_next.data(), n_blocks_next);
        auto r_rrep = analyze_sparse_pair("ragged_B2 repeat (+1)",        sel_rag_next, sc_rag_next.data(), sel_rag_rep, sc_rag_rep.data(), n_blocks_next);

        // Logit-gap diagnostic telemetry (cross-mode MoE drift is gated by the 20-prompt
        // KL sweep budget in run_longctx_kl_sweep; this suite gates exact kernel invariants).
        auto report_tok_pair = [&](const char* tag, int32_t ta, const std::vector<float>& la,
                                   int32_t tb, const std::vector<float>& lb) {
            auto ga = inspect_logit_gap(la, tb);
            auto gb = inspect_logit_gap(lb, ta);
            const bool match = (ta == tb);
            const float min_gap = std::min(ga.gap, gb.gap);
            const float max_gap = std::max(ga.gap, gb.gap);
            const float min_alt = std::min(ga.other_delta, gb.other_delta);
            const bool near_tie = !match && (min_gap <= kMaxAllowedFlipMinGap &&
                                             max_gap <= kMaxAllowedFlipMaxGap &&
                                             min_alt <= kMaxAllowedFlipMinDelta);
            std::printf(
                "[SPARSE-LOGITS] %-22s | tok=%d vs %d (%s) | "
                "gap_A=%.4f (top2=%d) alt_dA=%.4f (rank=%d) | gap_B=%.4f (top2=%d) alt_dB=%.4f (rank=%d) [DIAG]\n",
                tag, ta, tb, match ? "MATCH" : (near_tie ? "NEAR-TIE" : "DIFF"),
                ga.gap, ga.top2_id, ga.other_delta, ga.other_rank,
                gb.gap, gb.top2_id, gb.other_delta, gb.other_rank);
        };

        report_tok_pair("anchor pf vs t1",  pf_anchor, logits_pf, t1_anchor, logits_t1);
        auto div_pf_t1 = compute_logits_kl_js(logits_pf, logits_t1);
        auto div_c8_t1 = compute_logits_kl_js(logits_c8, logits_t1);
        std::printf("[SPARSE-KL    ] anchor pf vs t1        | KL(pf||t1)=%.6f KL(t1||pf)=%.6f JS=%.6f max_d=%.4f\n",
                    div_pf_t1.kl_ab, div_pf_t1.kl_ba, div_pf_t1.js, div_pf_t1.max_abs_diff);
        std::printf("[SPARSE-KL    ] anchor c8 vs t1        | KL(c8||t1)=%.6f KL(t1||c8)=%.6f JS=%.6f max_d=%.4f\n",
                    div_c8_t1.kl_ab, div_c8_t1.kl_ba, div_c8_t1.js, div_c8_t1.max_abs_diff);
        report_tok_pair("anchor c8 vs t1",  c8_anchor, logits_c8, t1_anchor, logits_t1);
        report_tok_pair("step0  pf vs t1",  pf_rollout[0], logits_pf_s0, t1_rollout[0], logits_t1_s0);
        if (rag_rollout[0][0] != pf_rollout[0]) {
            auto gp = inspect_logit_gap(logits_pf_s0, rag_rollout[0][0]);
            const bool near_tie_r = (gp.gap <= kMaxAllowedFlipMinGap && gp.other_delta <= kMaxAllowedFlipMinDelta);
            std::printf("[SPARSE-LOGITS] %-22s | tok=%d vs %d (%s) | gap_pf=%.4f alt_d=%.4f (rank=%d) [DIAG]\n",
                        "step0  rag vs pf", pf_rollout[0], rag_rollout[0][0],
                        near_tie_r ? "NEAR-TIE" : "DIFF", gp.gap, gp.other_delta, gp.other_rank);
        }

        auto count_match = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
            int m = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i] == b[i]) m++;
                else break;
            }
            return m;
        };
        const int pf_t1_m  = count_match(pf_rollout, t1_rollout);
        const int rag_pf_m = count_match(rag_rollout[0], pf_rollout);
        const int rag_rp_m = count_match(rag_rollout[0], rag_rollout[1]);
        std::printf(
            "[SPARSE-ROLLOUT] anchor: pf=%d c8=%d t1=%d rag0=%d rag1=%d | "
            "greedy_%dtok_prefix: pf_vs_t1=%d/%d rag_vs_pf=%d/%d rag_rep=%d/%d (rag_ok=%d)\n",
            pf_anchor, c8_anchor, t1_anchor, rag_anchor[0], rag_anchor[1],
            kRolloutSteps, pf_t1_m, kRolloutSteps, rag_pf_m, kRolloutSteps, rag_rp_m, kRolloutSteps, int(rag_ok));

        // Exact kernel & indexing invariants gated here (cross-ingest MoE distribution drift is gated
        // by explicit mean-KL / flip-rate budgets in run_longctx_kl_sweep across 20 frozen prompts):
        //  - GPU top-512 radix selector == exact CPU reference 512/512 on every check;
        //  - sink & local blocks are fixed 1e30f and always selected;
        //  - chunk-boundary indexer keys are never degraded relative to interior blocks;
        //  - idx_k_pool mean cosine >= 0.98 and score rms_rel_diff < 0.10;
        //  - strict deterministic ragged repeat (512/512, max_d == 0.0, 8/8 rollout) on Q8_0.
        bool prompt_ok = rag_ok &&
                         (kp.cos_mean >= 0.98) &&
                         (kp.boundary_cos_min >= kp.interior_cos_min - 0.05) &&
                         (kp_c8.cos_mean >= 0.98) &&
                         r_last.selector_ok && r_c8.selector_ok && r_next.selector_ok && r_rag.selector_ok && r_rrep.selector_ok &&
                         (r_last.rms_rel_diff < 0.10) && (r_c8.rms_rel_diff < 0.10) &&
                         (r_next.rms_rel_diff < 0.10) && (r_rag.rms_rel_diff < 0.10) &&
                         (r_rrep.rms_rel_diff < 0.10);
        if (strict_det_repeat) {
            if (r_rrep.exact_ordered != kIdxTopBlocks || r_rrep.max_score_diff > 0.0 || rag_rp_m != kRolloutSteps) {
                std::fflush(stdout);
                std::fprintf(stderr, "FAIL [%s]: strict deterministic repeat violated (exact=%d/512, max_d=%.6f, rollout=%d/%d)\n",
                             np.name.c_str(), r_rrep.exact_ordered, r_rrep.max_score_diff, rag_rp_m, kRolloutSteps);
                prompt_ok = false;
            }
        }
        if (!prompt_ok) all_pass = false;
    }

    if (!all_pass) {
        std::fflush(stdout);
        std::fprintf(stderr, "\n[FAIL] REAL-ENGINE SPARSE PARITY SUITE FAILED (%s / %s)\n", engine_label, quant_label);
        return 5;
    }
    std::printf("\n[PASS] REAL-ENGINE SPARSE PARITY SUITE PASSED (%s / %s, %zu prompts)!\n",
                engine_label, quant_label, prompts.size());
    return 0;
}

struct PinnedLayerTrace {
    LayerTraceSink sink;
    float* buf = nullptr;
    PinnedLayerTrace() = default;
    ~PinnedLayerTrace() { if (buf) cudaFreeHost(buf); }
    PinnedLayerTrace(const PinnedLayerTrace&) = delete;
    PinnedLayerTrace& operator=(const PinnedLayerTrace&) = delete;
    void init(int watch_t) {
        if (!buf) {
            constexpr size_t kPerLayer = 8192 + 256 + 8192;
            Q4_CUDA_CHECK(cudaHostAlloc(&buf, 40 * kPerLayer * sizeof(float), cudaHostAllocDefault));
            for (int il = 0; il < 40; ++il) {
                float* base = buf + size_t(il) * kPerLayer;
                sink.attn_res[il]  = base;
                sink.router_lg[il] = base + 8192;
                sink.moe_res[il]   = base + 8192 + 256;
            }
        }
        sink.watch_t = watch_t;
    }
};

inline void format_diff_val(double d, bool bit_eq, char out[16]) {
    if (bit_eq) {
        std::snprintf(out, 16, "0.000000");
    } else if (d < 1e-4) {
        std::snprintf(out, 16, "%8.2e", d);
    } else {
        std::snprintf(out, 16, "%8.5f", d);
    }
}

inline void print_layer_trace_diff(const char* title, const LayerTraceSink& a, const LayerTraceSink& b) {
    struct VecStat { double max_d; double cos; bool bit_eq; };
    auto vec_stats = [](const float* u, const float* v, size_t n) -> VecStat {
        double max_d = 0.0, dot = 0.0, nu = 0.0, nv = 0.0;
        bool bit_eq = true;
        for (size_t i = 0; i < n; ++i) {
            uint32_t bu = 0, bv = 0;
            std::memcpy(&bu, &u[i], sizeof(uint32_t));
            std::memcpy(&bv, &v[i], sizeof(uint32_t));
            if (bu != bv) bit_eq = false;
            double x = double(u[i]), y = double(v[i]);
            max_d = std::max(max_d, std::abs(x - y));
            dot += x * y; nu += x * x; nv += y * y;
        }
        return {max_d, dot / (std::sqrt(nu * nv) + 1e-12), bit_eq};
    };
    struct RouterStat { double max_d; int diff; bool bit_eq; };
    auto top8_diff = [](const float* la, const float* lb) -> RouterStat {
        double max_d = 0.0;
        bool bit_eq = true;
        for (size_t i = 0; i < 256; ++i) {
            uint32_t bu = 0, bv = 0;
            std::memcpy(&bu, &la[i], sizeof(uint32_t));
            std::memcpy(&bv, &lb[i], sizeof(uint32_t));
            if (bu != bv) bit_eq = false;
            max_d = std::max(max_d, std::abs(double(la[i]) - double(lb[i])));
        }
        std::vector<int> oa(256), ob(256);
        std::iota(oa.begin(), oa.end(), 0);
        std::iota(ob.begin(), ob.end(), 0);
        std::partial_sort(oa.begin(), oa.begin() + 8, oa.end(), [&](int i, int j) { return la[i] > la[j]; });
        std::partial_sort(ob.begin(), ob.begin() + 8, ob.end(), [&](int i, int j) { return lb[i] > lb[j]; });
        std::unordered_set<int> sa(oa.begin(), oa.begin() + 8);
        int diff = 0;
        for (int k = 0; k < 8; ++k) if (!sa.count(ob[k])) diff++;
        return {max_d, diff, bit_eq};
    };
    std::printf("\n=== LAYER BISECT: %s ===\n", title);
    int first_bit_diff = -1, first_gt_1e6 = -1, first_exp_flip = -1;
    for (int il = 0; il < 40; ++il) {
        auto as = vec_stats(a.attn_res[il], b.attn_res[il], 8192);
        auto rs = top8_diff(a.router_lg[il], b.router_lg[il]);
        auto ms = vec_stats(a.moe_res[il],  b.moe_res[il], 8192);
        if (first_bit_diff < 0 && (!as.bit_eq || !rs.bit_eq || !ms.bit_eq)) first_bit_diff = il;
        if (first_gt_1e6 < 0 && (as.max_d > 1e-6 || rs.max_d > 1e-6 || ms.max_d > 1e-6)) first_gt_1e6 = il;
        if (first_exp_flip < 0 && rs.diff > 0) first_exp_flip = il;
        char sa_buf[16], sr_buf[16], sm_buf[16];
        format_diff_val(as.max_d, as.bit_eq, sa_buf);
        format_diff_val(rs.max_d, rs.bit_eq, sr_buf);
        format_diff_val(ms.max_d, ms.bit_eq, sm_buf);
        std::printf("  L%02d (%s) | attn: max_d=%8s cos=%.6f | router: max_d=%8s exp_diff=%d/8 | moe: max_d=%8s cos=%.6f\n",
                    il, Qwen4Config::is_qsa(il) ? "QSA" : (il == 1 ? "PLE" : "GDN"),
                    sa_buf, as.cos, sr_buf, rs.diff, sm_buf, ms.cos);
    }
    std::printf("  SUMMARY: first_bit_diff_layer=%d | first_gt_1e6_layer=%d | first_expert_flip_layer=%d\n",
                first_bit_diff, first_gt_1e6, first_exp_flip);
}

template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_layer_bisect(
    EngineT& eng,
    const char* engine_label,
    const char* quant_label,
    int chunk_size,
    const std::vector<int32_t>& prompt,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    std::printf("========================================================================\n"
                "[LAYER-BISECT] engine=%s quant=%s git_commit=%s git_dirty=%d f32_router=%d f32_allreduce=%d moe_hw16=%d chunk_size=%d\n"
                "========================================================================\n",
                engine_label, quant_label, SILEX_GIT_COMMIT, SILEX_GIT_DIRTY,
                int(silex_f32_router()), int(silex_f32_allreduce()), int(silex_moe_hw16()), chunk_size);

    const int N = static_cast<int>(prompt.size());
    const int big_T = std::min(64, N);
    PinnedLayerTrace s_t1_0, s_t8_0, s_tb_0, s_rag_0;
    PinnedLayerTrace s_t1_7, s_t8_7, s_tb_7;
    PinnedLayerTrace s_t1_end, s_pf_end;
    s_t1_0.init(0); s_t8_0.init(0); s_tb_0.init(0); s_rag_0.init(0);
    s_t1_7.init(0); s_t8_7.init(7); s_tb_7.init(7);
    s_t1_end.init(0);

    // 1. T=1 step_token across entire prompt (capture pos=0, pos=7, and pos=N-1 + final logits)
    std::vector<float> logits_t1_end(Qwen4Config::kVocab);
    std::vector<float> logits_pf_end(Qwen4Config::kVocab);
    eng.reset_sequence();
    SparseParityProbe::set_trace_sink(eng, &s_t1_0.sink);
    do_step(prompt[0], true, nullptr);
    SparseParityProbe::set_trace_sink(eng, nullptr);
    for (int i = 1; i < 7; ++i) do_step(prompt[static_cast<size_t>(i)], false, nullptr);
    SparseParityProbe::set_trace_sink(eng, &s_t1_7.sink);
    do_step(prompt[7], true, nullptr);
    SparseParityProbe::set_trace_sink(eng, nullptr);
    for (int i = 8; i < N - 1; ++i) do_step(prompt[static_cast<size_t>(i)], false, nullptr);
    SparseParityProbe::set_trace_sink(eng, &s_t1_end.sink);
    int32_t t1_end_tok = do_step(prompt[static_cast<size_t>(N - 1)], true, logits_t1_end.data());
    SparseParityProbe::set_trace_sink(eng, nullptr);

    // 2. T=8 batch prefill (capture row 0 and row 7)
    eng.reset_sequence();
    SparseParityProbe::set_trace_sink(eng, &s_t8_0.sink);
    do_prefill(prompt.data(), 8, nullptr);
    eng.reset_sequence();
    SparseParityProbe::set_trace_sink(eng, &s_t8_7.sink);
    do_prefill(prompt.data(), 8, nullptr);
    SparseParityProbe::set_trace_sink(eng, nullptr);

    // 3. T=64 batch prefill (capture row 0 and row 7)
    eng.reset_sequence();
    SparseParityProbe::set_trace_sink(eng, &s_tb_0.sink);
    do_prefill(prompt.data(), big_T, nullptr);
    eng.reset_sequence();
    SparseParityProbe::set_trace_sink(eng, &s_tb_7.sink);
    do_prefill(prompt.data(), big_T, nullptr);
    SparseParityProbe::set_trace_sink(eng, nullptr);

    // 4. Full chunked prefill to pos=N-1 (trace ONLY the final chunk row at pos=N-1!)
    const int n_prefix = ((N - 1) / chunk_size) * chunk_size;
    const int tail_len = N - n_prefix;
    s_pf_end.init(tail_len - 1);
    eng.reset_sequence();
    if (n_prefix > 0) {
        do_prefill(prompt.data(), n_prefix, nullptr);
    }
    SparseParityProbe::set_trace_sink(eng, &s_pf_end.sink);
    int32_t pf_end_tok = do_prefill(prompt.data() + n_prefix, tail_len, logits_pf_end.data());
    SparseParityProbe::set_trace_sink(eng, nullptr);

    // 5. Ragged B=2 at pos=0 (slot 0 = prompt[0], slot 1 = prompt[1])
    eng.reset_sequence();
    int sl0 = eng.alloc_slot();
    int sl1 = eng.alloc_slot();
    eng.ensure_slot_pages(sl0, 128);
    eng.ensure_slot_pages(sl1, 128);
    SamplingParams sp_g; sp_g.temperature = 0.0f;
    FastRng rngs[2] = {FastRng(1), FastRng(2)};
    SamplingParams sps[2] = {sp_g, sp_g};
    int sids[2] = {sl0, sl1};
    int32_t rtoks[2] = {prompt[0], prompt[1]};
    int32_t rout[2] = {-1, -1};
    SparseParityProbe::set_trace_sink(eng, &s_rag_0.sink);
    eng.decode_slots_ragged(sids, rtoks, 2, sps, rngs, rout);
    SparseParityProbe::set_trace_sink(eng, nullptr);
    eng.free_slot(sl0);
    eng.free_slot(sl1);

    print_layer_trace_diff("pos=0: T=1 vs T=8 (row 0)", s_t1_0.sink, s_t8_0.sink);
    print_layer_trace_diff("pos=0: T=1 vs T=64 (row 0)", s_t1_0.sink, s_tb_0.sink);
    print_layer_trace_diff("pos=0: T=1 vs Ragged B=2 (slot 0)", s_t1_0.sink, s_rag_0.sink);
    print_layer_trace_diff("pos=7: T=1 vs T=8 (row 7)", s_t1_7.sink, s_t8_7.sink);
    print_layer_trace_diff("pos=7: T=1 vs T=64 (row 7)", s_t1_7.sink, s_tb_7.sink);
    char end_title[128];
    std::snprintf(end_title, sizeof(end_title), "pos=%d (sparse active): T=1 vs chunked prefill(%d) (tail row %d)",
                  N - 1, chunk_size, tail_len - 1);
    print_layer_trace_diff(end_title, s_t1_end.sink, s_pf_end.sink);
    auto div_end = compute_logits_kl_js(logits_pf_end, logits_t1_end);
    auto ga = inspect_logit_gap(logits_pf_end, t1_end_tok);
    auto gb = inspect_logit_gap(logits_t1_end, pf_end_tok);
    std::printf("  FINAL LOGITS @ pos=%d: pf_tok=%d vs t1_tok=%d (%s) | gap_pf=%.4f gap_t1=%.4f | KL(pf||t1)=%.6f KL(t1||pf)=%.6f JS=%.6f max_d=%.4f\n",
                N - 1, pf_end_tok, t1_end_tok, (pf_end_tok == t1_end_tok) ? "MATCH" : "FLIP",
                ga.gap, gb.gap, div_end.kl_ab, div_end.kl_ba, div_end.js, div_end.max_abs_diff);
    return 0;
}

// Long-context cross-ingest anchor KL & flip-rate sweep across N frozen prompts (no llama.cpp needed).
template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_longctx_kl_sweep(
    EngineT& eng,
    const char* engine_label,
    const char* quant_label,
    int chunk_size,
    const std::vector<NamedPrompt>& prompts,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    std::time_t now = std::time(nullptr);
    char utc_buf[64] = {};
    std::strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::printf(
        "========================================================================\n"
        "[KL-SWEEP-HEADER] engine=%s quant=%s git_commit=%s git_dirty=%d utc=%s\n"
        "[KL-SWEEP-HEADER] chunk_size=%d moe_hw16=%d f32_router=%d f32_allreduce=%d prompts=%zu\n"
        "========================================================================\n",
        engine_label, quant_label, SILEX_GIT_COMMIT, SILEX_GIT_DIRTY, utc_buf,
        chunk_size, int(silex_moe_hw16()), int(silex_f32_router()), int(silex_f32_allreduce()), prompts.size());

    std::vector<float> l_pf(Qwen4Config::kVocab);
    std::vector<float> l_t1(Qwen4Config::kVocab);
    std::vector<double> kls_ab, kls_ba, jss, max_ds;
    int matches = 0, near_ties = 0, confident_flips = 0;

    for (const auto& np : prompts) {
        const int plen = static_cast<int>(np.tokens.size());
        eng.reset_sequence();
        int32_t pf_tok = do_prefill(np.tokens.data(), plen, l_pf.data());

        eng.reset_sequence();
        int32_t t1_tok = -1;
        for (int i = 0; i < plen; ++i) {
            const bool is_last = (i == plen - 1);
            t1_tok = do_step(np.tokens[static_cast<size_t>(i)], is_last, is_last ? l_t1.data() : nullptr);
        }

        auto div = compute_logits_kl_js(l_pf, l_t1);
        auto ga = inspect_logit_gap(l_pf, t1_tok);
        auto gb = inspect_logit_gap(l_t1, pf_tok);
        const bool match = (pf_tok == t1_tok);
        const float min_gap = std::min(ga.gap, gb.gap);
        const float max_gap = std::max(ga.gap, gb.gap);
        const float min_alt = std::min(ga.other_delta, gb.other_delta);
        const bool near_tie = !match && (min_gap <= 0.50f && max_gap <= 1.00f && min_alt <= 0.50f);
        if (match) matches++;
        else if (near_tie) near_ties++;
        else confident_flips++;

        kls_ab.push_back(div.kl_ab);
        kls_ba.push_back(div.kl_ba);
        jss.push_back(div.js);
        max_ds.push_back(div.max_abs_diff);

        std::printf("[KL-ROW] %-22s len=%4d | tok=%6d vs %6d (%-8s) | gap_pf=%.4f gap_t1=%.4f alt_min=%.4f | KL_pf_t1=%.6f KL_t1_pf=%.6f JS=%.6f max_d=%.4f\n",
                    np.name.c_str(), plen, pf_tok, t1_tok,
                    match ? "MATCH" : (near_tie ? "NEAR-TIE" : "FLIP"),
                    ga.gap, gb.gap, min_alt, div.kl_ab, div.kl_ba, div.js, div.max_abs_diff);
        std::fflush(stdout);
    }

    auto summarize = [](const char* label, std::vector<double> v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        double mean = 0.0;
        for (double x : v) mean += x;
        mean /= double(v.size());
        double med = v[v.size() / 2];
        double p95 = v[std::min(v.size() - 1, size_t(std::floor(0.95 * double(v.size() - 1))))];
        double mx = v.back();
        std::printf("[KL-STAT] %-12s | mean=%.6f median=%.6f p95=%.6f max=%.6f\n", label, mean, med, p95, mx);
        return mean;
    };
    const int total = static_cast<int>(prompts.size());
    const double top1_pct = total > 0 ? (100.0 * matches / total) : 0.0;
    std::printf("\n=== KL SWEEP SUMMARY (%s / %s, f32_router=%d, f32_allreduce=%d, N=%d) ===\n",
                engine_label, quant_label, int(silex_f32_router()), int(silex_f32_allreduce()), total);
    std::printf("[KL-STAT] Top-1 match  | %d/%d (%.1f%%) | near_ties=%d | confident_flips=%d (%.1f%%)\n",
                matches, total, top1_pct,
                near_ties, confident_flips, total > 0 ? 100.0 * confident_flips / total : 0.0);
    const double mean_kl_ab = summarize("KL(pf||t1)", kls_ab);
    summarize("KL(t1||pf)", kls_ba);
    const double mean_js = summarize("JS(pf,t1)", jss);
    summarize("max_d_logit", max_ds);

    // Explicit cross-ingest sweep budget gate (frozen contract):
    //   Top-1 agreement >= 85.0%, mean KL(pf||t1) <= 0.30, mean JS <= 0.06.
    constexpr double kBudgetMinTop1Pct = 85.0;
    constexpr double kBudgetMaxMeanKL  = 0.30;
    constexpr double kBudgetMaxMeanJS  = 0.06;
    const bool budget_ok = (top1_pct >= kBudgetMinTop1Pct) &&
                           (mean_kl_ab <= kBudgetMaxMeanKL) &&
                           (mean_js <= kBudgetMaxMeanJS);
    std::printf("[KL-GATE] budget(top1>=%.0f%%, mean_KL<=%.2f, mean_JS<=%.2f) -> %s\n",
                kBudgetMinTop1Pct, kBudgetMaxMeanKL, kBudgetMaxMeanJS, budget_ok ? "PASS" : "FAIL");
    return budget_ok ? 0 : 5;
}

// Measure speculative verify (T=6 graphed stochastic verify) vs T=1 step_token starting from
// the EXACT SAME prefilled KV state — directly validating the 0-KL speculative decoding contract
// at long context (2.6K+ tokens, sparse QSA active).
template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_verify_vs_step_longctx(
    EngineT& eng,
    const char* engine_label,
    const char* quant_label,
    const std::vector<NamedPrompt>& prompts,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    constexpr int kVerifyT = 6;
    std::time_t now = std::time(nullptr);
    char utc_buf[64] = {};
    std::strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::printf(
        "========================================================================\n"
        "[VERIFY-VS-STEP] engine=%s quant=%s git_commit=%s git_dirty=%d utc=%s\n"
        "[VERIFY-VS-STEP] verify_T=%d moe_hw16=%d f32_router=%d f32_allreduce=%d prompts=%zu\n"
        "========================================================================\n",
        engine_label, quant_label, SILEX_GIT_COMMIT, SILEX_GIT_DIRTY, utc_buf,
        kVerifyT, int(silex_moe_hw16()), int(silex_f32_router()), int(silex_f32_allreduce()), prompts.size());

    int total_pos = 0, total_match = 0;
    double sum_kl_vt = 0.0, sum_kl_tv = 0.0, sum_js = 0.0, max_kl_vt = 0.0, max_js = 0.0;

    for (const auto& np : prompts) {
        const int plen = static_cast<int>(np.tokens.size());
        // 1. Prefill prefix once, then run kVerifyT sequential T=1 steps capturing full logits
        eng.reset_sequence();
        int32_t anchor = do_prefill(np.tokens.data(), plen, nullptr);
        int32_t seq_in[kVerifyT];
        int32_t t1_out[kVerifyT];
        std::vector<std::vector<float>> l_t1(kVerifyT, std::vector<float>(Qwen4Config::kVocab));
        int32_t cur = anchor;
        for (int k = 0; k < kVerifyT; ++k) {
            seq_in[k] = cur;
            cur = do_step(cur, true, l_t1[static_cast<size_t>(k)].data());
            t1_out[k] = cur;
        }

        // 2. Re-prefill identical prefix, then run graphed stochastic verify(T=6) on seq_in[0..5]
        eng.reset_sequence();
        int32_t anchor2 = do_prefill(np.tokens.data(), plen, nullptr);
        std::vector<std::vector<float>> l_ver;
        SparseParityProbe::verify_and_read_logits(eng, seq_in, kVerifyT, l_ver);

        std::printf("\n--- Prompt: %s (len=%d, anchor=%d/%d) ---\n", np.name.c_str(), plen, anchor, anchor2);
        for (int k = 0; k < kVerifyT; ++k) {
            auto gv = inspect_logit_gap(l_ver[static_cast<size_t>(k)], t1_out[k]);
            auto gt = inspect_logit_gap(l_t1[static_cast<size_t>(k)], gv.top1_id);
            auto div = compute_logits_kl_js(l_ver[static_cast<size_t>(k)], l_t1[static_cast<size_t>(k)]);
            const bool match = (gv.top1_id == t1_out[k]);
            total_pos++;
            if (match) total_match++;
            sum_kl_vt += div.kl_ab;
            sum_kl_tv += div.kl_ba;
            sum_js    += div.js;
            max_kl_vt  = std::max(max_kl_vt, div.kl_ab);
            max_js     = std::max(max_js, div.js);
            std::printf("  [V-vs-T1] pos=+%d | tok=%6d vs %6d (%-5s) | gap_v=%.4f gap_t=%.4f | KL(v||t1)=%.6f KL(t1||v)=%.6f JS=%.6f max_d=%.4f\n",
                        k, gv.top1_id, t1_out[k], match ? "MATCH" : "FLIP",
                        gv.gap, gt.gap, div.kl_ab, div.kl_ba, div.js, div.max_abs_diff);
        }
    }
    const double mean_kl = total_pos > 0 ? sum_kl_vt / total_pos : 0.0;
    const double mean_js = total_pos > 0 ? sum_js / total_pos : 0.0;
    std::printf("\n[VERIFY-VS-STEP-SUMMARY] %s / %s | Top-1=%d/%d (%.1f%%) | mean_KL(v||t1)=%.6f max_KL=%.6f | mean_JS=%.6f max_JS=%.6f\n",
                engine_label, quant_label, total_match, total_pos,
                total_pos > 0 ? 100.0 * total_match / total_pos : 0.0,
                mean_kl, max_kl_vt, mean_js, max_js);
    return 0;
}

// Context-length scaling scan (e.g. 2.6K, 8K, 16K, 32K): measures whether prefill-vs-1tok
// final-layer cosine and full-vocab KL saturate or grow with context length.
template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_length_scan(
    EngineT& eng,
    const char* engine_label,
    const char* quant_label,
    int chunk_size,
    const std::vector<NamedPrompt>& prompts,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    std::time_t now = std::time(nullptr);
    char utc_buf[64] = {};
    std::strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::printf(
        "========================================================================\n"
        "[LENGTH-SCAN] engine=%s quant=%s git_commit=%s git_dirty=%d utc=%s\n"
        "[LENGTH-SCAN] chunk_size=%d moe_hw16=%d f32_router=%d f32_allreduce=%d prompts=%zu\n"
        "========================================================================\n",
        engine_label, quant_label, SILEX_GIT_COMMIT, SILEX_GIT_DIRTY, utc_buf,
        chunk_size, int(silex_moe_hw16()), int(silex_f32_router()), int(silex_f32_allreduce()), prompts.size());

    PinnedLayerTrace tr_t1, tr_pf;
    tr_t1.init(0);
    std::vector<float> l_t1(Qwen4Config::kVocab);
    std::vector<float> l_pf(Qwen4Config::kVocab);

    for (const auto& np : prompts) {
        const int N = static_cast<int>(np.tokens.size());
        // 1. Chunked prefill tracing ONLY the final chunk's final token
        const int n_prefix = ((N - 1) / chunk_size) * chunk_size;
        const int tail_len = N - n_prefix;
        tr_pf.init(tail_len - 1);
        eng.reset_sequence();
        if (n_prefix > 0) do_prefill(np.tokens.data(), n_prefix, nullptr);
        SparseParityProbe::set_trace_sink(eng, &tr_pf.sink);
        int32_t pf_tok = do_prefill(np.tokens.data() + n_prefix, tail_len, l_pf.data());
        SparseParityProbe::set_trace_sink(eng, nullptr);

        // 2. Token-by-token step_token tracing ONLY the final token pos=N-1
        eng.reset_sequence();
        for (int i = 0; i < N - 1; ++i) do_step(np.tokens[static_cast<size_t>(i)], false, nullptr);
        SparseParityProbe::set_trace_sink(eng, &tr_t1.sink);
        int32_t t1_tok = do_step(np.tokens[static_cast<size_t>(N - 1)], true, l_t1.data());
        SparseParityProbe::set_trace_sink(eng, nullptr);

        // Compute L39 final residual cosine & max_d
        double dot = 0.0, nu = 0.0, nv = 0.0, r_max_d = 0.0;
        const float* u = tr_t1.sink.moe_res[39];
        const float* v = tr_pf.sink.moe_res[39];
        for (int i = 0; i < 8192; ++i) {
            double x = double(u[i]), y = double(v[i]);
            dot += x * y; nu += x * x; nv += y * y;
            r_max_d = std::max(r_max_d, std::abs(x - y));
        }
        const double l39_cos = dot / (std::sqrt(nu * nv) + 1e-12);
        auto div = compute_logits_kl_js(l_pf, l_t1);
        auto ga = inspect_logit_gap(l_pf, t1_tok);
        auto gb = inspect_logit_gap(l_t1, pf_tok);
        std::printf("[LEN-ROW] %-18s len=%5d | L39_cos=%.6f L39_maxd=%.4f | tok=%6d vs %6d (%-5s) | gap=%.4f/%.4f | KL(pf||t1)=%.6f KL(t1||pf)=%.6f JS=%.6f max_d=%.4f\n",
                    np.name.c_str(), N, l39_cos, r_max_d, pf_tok, t1_tok,
                    (pf_tok == t1_tok) ? "MATCH" : "FLIP",
                    ga.gap, gb.gap, div.kl_ab, div.kl_ba, div.js, div.max_abs_diff);
        std::fflush(stdout);
    }
    return 0;
}

// Export top-20 logprobs for BOTH prefill and step_token on long prompts (for external reference triangle).
template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_dump_top20(
    EngineT& eng,
    const std::vector<NamedPrompt>& prompts,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    std::vector<float> logits(Qwen4Config::kVocab);
    std::vector<int32_t> ord(Qwen4Config::kVocab);
    auto emit_top20 = [&](const char* tag, const std::string& name) {
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + 20, ord.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        double max_l = double(logits[ord[0]]);
        double z = 0.0;
        for (float v : logits) z += std::exp(double(v) - max_l);
        double lz = std::log(z) + max_l;
        std::printf("%s %s", tag, name.c_str());
        for (int k = 0; k < 20; ++k) {
            int32_t id = ord[k];
            std::printf(" %d:%.6f", id, double(logits[id]) - lz);
        }
        std::printf("\n");
        std::fflush(stdout);
    };
    for (const auto& np : prompts) {
        const int N = static_cast<int>(np.tokens.size());
        eng.reset_sequence();
        do_prefill(np.tokens.data(), N, logits.data());
        emit_top20("PF", np.name);

        eng.reset_sequence();
        for (int i = 0; i < N; ++i) {
            bool is_last = (i == N - 1);
            do_step(np.tokens[static_cast<size_t>(i)], is_last, is_last ? logits.data() : nullptr);
        }
        emit_top20("T1", np.name);
    }
    return 0;
}

} // namespace q4
