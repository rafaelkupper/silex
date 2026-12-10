#pragma once

#include "kv_cache.cuh"
#include "model_common.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

struct ScoreMarginReport {
    int exact_ordered = 0;
    int set_overlap = 0;
    int n_disagree = 0;
    int gpu_sel_a_exact = 0;
    int gpu_sel_b_exact = 0;
    bool fixed_blocks_ok = true;
    double max_score_diff = 0.0;
    double rms_score_diff = 0.0;
    double score_span = 0.0;
    double rms_rel_diff = 0.0;
    double cutoff_a = 0.0;
    double max_disagree_margin = 0.0;
    double margin_over_span = 0.0;
    double margin_over_2delta = 0.0;
    bool bound_ok = true;
};

inline ScoreMarginReport analyze_sparse_pair(
    const char* label,
    const int32_t sel_a[kIdxTopBlocks],
    const float* scores_a,
    const int32_t sel_b[kIdxTopBlocks],
    const float* scores_b,
    int n_blocks
) {
    ScoreMarginReport r;

    // 1. Verify GPU top-512 radix selector matches exact CPU reference on both modes.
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

    // 2. Verify all sink and local blocks are fixed 1e30f and present in both selections.
    for (int b = 0; b < n_blocks; ++b) {
        const bool is_fixed = (b < kIdxSinkBlocks) || (b >= n_blocks - kIdxLocalBlocks);
        if (is_fixed) {
            if (scores_a[b] < 1e29f || scores_b[b] < 1e29f || !sa.count(b) || !sb.count(b)) {
                r.fixed_blocks_ok = false;
            }
        }
    }

    // 3. Measure candidate score perturbation and exact Weyl rank-perturbation bound.
    const int c_lo = kIdxSinkBlocks;
    const int c_hi = n_blocks - kIdxLocalBlocks;
    const int k_cand = kIdxTopBlocks - kIdxSinkBlocks - kIdxLocalBlocks;
    std::vector<double> cand_a;
    cand_a.reserve(static_cast<size_t>(std::max(0, c_hi - c_lo)));
    double sum_sq = 0.0;
    double min_a = 1e30, max_a = -1e30;
    for (int b = c_lo; b < c_hi; ++b) {
        const double va = double(scores_a[b]);
        const double vb = double(scores_b[b]);
        cand_a.push_back(va);
        if (va < min_a) min_a = va;
        if (va > max_a) max_a = va;
        const double d = std::abs(va - vb);
        if (d > r.max_score_diff) r.max_score_diff = d;
        sum_sq += d * d;
    }
    const int n_cand = static_cast<int>(cand_a.size());
    r.rms_score_diff = (n_cand > 0) ? std::sqrt(sum_sq / double(n_cand)) : 0.0;
    r.score_span = std::max(0.0, max_a - min_a);
    r.rms_rel_diff = (r.score_span > 1e-9) ? (r.rms_score_diff / r.score_span) : 0.0;

    if (k_cand > 0 && k_cand <= n_cand) {
        std::nth_element(cand_a.begin(), cand_a.begin() + (k_cand - 1), cand_a.end(),
                         std::greater<double>());
        r.cutoff_a = cand_a[static_cast<size_t>(k_cand - 1)];
    }

    for (int b = c_lo; b < c_hi; ++b) {
        const bool in_a = sa.count(b) != 0;
        const bool in_b = sb.count(b) != 0;
        if (in_a != in_b) {
            r.n_disagree++;
            const double m = std::abs(double(scores_a[b]) - r.cutoff_a);
            if (m > r.max_disagree_margin) r.max_disagree_margin = m;
        }
    }
    const double two_delta = 2.0 * r.max_score_diff;
    r.margin_over_span   = (r.score_span > 1e-9) ? (r.max_disagree_margin / r.score_span) : 0.0;
    r.margin_over_2delta = (two_delta > 1e-12) ? (r.max_disagree_margin / two_delta) : 0.0;
    r.bound_ok = (r.max_disagree_margin <= two_delta + 1e-4) &&
                 (r.gpu_sel_a_exact == kIdxTopBlocks) &&
                 (r.gpu_sel_b_exact == kIdxTopBlocks) &&
                 r.fixed_blocks_ok;

    std::printf(
        "[SPARSE-PARITY] %-33s | exact=%3d/512 set=%3d/512 | "
        "max_d=%.4f rms_d=%.4f rms_rel=%.4f (span=%.2f) | "
        "disagree=%2d max_margin=%.4f (%.3fx2d, %.3fxspan) | cpu_sel=%d/%d fixed=%d -> %s\n",
        label, r.exact_ordered, r.set_overlap,
        r.max_score_diff, r.rms_score_diff, r.rms_rel_diff, r.score_span,
        r.n_disagree, r.max_disagree_margin, r.margin_over_2delta, r.margin_over_span,
        r.gpu_sel_a_exact, r.gpu_sel_b_exact, int(r.fixed_blocks_ok),
        r.bound_ok ? "OK" : "FAIL");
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
        "[SPARSE-KPOOL]  blocks=%d (boundary=%d, chunk=%d) | cos_mean=%.6f cos_min=%.6f (blk=%d) | "
        "boundary_cos_min=%.6f interior_cos_min=%.6f | max_abs=%.4f\n",
        r.n_blocks, r.n_boundary, chunk_size, r.cos_mean, r.cos_min, r.worst_block,
        r.boundary_cos_min, r.interior_cos_min, r.max_abs_diff);
    return r;
}

template <typename EngineT, typename PrefillFn, typename StepFn>
inline int run_sparse_parity_suite(
    EngineT& eng,
    const char* engine_label,
    const char* quant_label,
    int gpu_id,
    int chunk_size,
    bool strict_det_repeat,
    const std::vector<NamedPrompt>& prompts,
    PrefillFn&& do_prefill,
    StepFn&& do_step
) {
    // Print commit-stamped provenance header.
    cudaDeviceProp prop{};
    cudaSetDevice(gpu_id);
    cudaGetDeviceProperties(&prop, gpu_id);
    std::time_t now = std::time(nullptr);
    char utc_buf[64] = {};
    std::strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::printf(
        "========================================================================\n"
        "[SPARSE-PARITY-HEADER] engine=%s quant=%s git_commit=%s git_dirty=%d utc=%s\n"
        "[SPARSE-PARITY-HEADER] gpu=%d (%s sm_%d%d) chunk_size=%d moe_hw16=%d strict_det_repeat=%d prompts=%zu\n"
        "========================================================================\n",
        engine_label, quant_label, SILEX_GIT_COMMIT, SILEX_GIT_DIRTY, utc_buf,
        gpu_id, prop.name, prop.major, prop.minor, chunk_size,
        int(silex_moe_hw16()), int(strict_det_repeat), prompts.size());

    constexpr int kRolloutSteps = 8;
    const std::vector<int32_t> peer_prompt = make_synthetic_prompt(256, 97, 5);
    bool all_pass = true;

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

        // 1. Chunked prefill + 8-step greedy rollout
        int32_t sel_pf_last[kIdxTopBlocks] = {}, sel_pf_next[kIdxTopBlocks] = {};
        std::vector<float> sc_pf_last(static_cast<size_t>(n_blocks_last), 0.0f);
        std::vector<float> sc_pf_next(static_cast<size_t>(n_blocks_next), 0.0f);
        std::vector<float> kpool_pf(static_cast<size_t>(n_blocks_next) * kIdxDim, 0.0f);
        eng.reset_sequence();
        int32_t pf_anchor = do_prefill(np.tokens.data(), prompt_len);
        eng.debug_read_last_qsa_sel_blocks(last_sel_idx, sel_pf_last);
        eng.debug_read_last_qsa_scores(last_sc_row, n_blocks_last, sc_pf_last.data());
        eng.debug_read_idx_k_pool(9, n_blocks_next, kpool_pf.data());

        std::vector<int32_t> pf_rollout(kRolloutSteps, -1);
        int32_t cur = pf_anchor;
        for (int s = 0; s < kRolloutSteps; ++s) {
            cur = do_step(cur, true);
            pf_rollout[static_cast<size_t>(s)] = cur;
            if (s == 0) {
                eng.debug_read_last_qsa_sel_blocks(0, sel_pf_next);
                eng.debug_read_last_qsa_scores(0, n_blocks_next, sc_pf_next.data());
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
            t1_anchor = do_step(np.tokens[static_cast<size_t>(i)], i == prompt_len - 1);
        }
        eng.debug_read_last_qsa_sel_blocks(0, sel_t1_last);
        eng.debug_read_last_qsa_scores(0, n_blocks_last, sc_t1_last.data());
        eng.debug_read_idx_k_pool(9, n_blocks_next, kpool_t1.data());

        std::vector<int32_t> t1_rollout(kRolloutSteps, -1);
        cur = pf_anchor; // Use identical probe token at step 0 for apples-to-apples (+1) score comparison
        for (int s = 0; s < kRolloutSteps; ++s) {
            cur = do_step(cur, true);
            t1_rollout[static_cast<size_t>(s)] = cur;
            if (s == 0) {
                eng.debug_read_last_qsa_sel_blocks(0, sel_t1_next);
                eng.debug_read_last_qsa_scores(0, n_blocks_next, sc_t1_next.data());
            }
        }

        // 3. Ragged B=2 twice (slot 0 = prompt, slot 1 = shorter peer_prompt of 256 tokens!)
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
                    eng.debug_read_last_qsa_sel_blocks(0, rep == 0 ? sel_rag_next : sel_rag_rep);
                    eng.debug_read_last_qsa_scores(0, n_blocks_next,
                        rep == 0 ? sc_rag_next.data() : sc_rag_rep.data());
                }
            }
            eng.free_slot(s0);
            eng.free_slot(s1);
        }

        // Analyze K-pool and all 4 score/selection pairs.
        auto kp = compare_idx_k_pool(kpool_pf, kpool_t1, n_blocks_next, chunk_size);
        auto r_last = analyze_sparse_pair("TC_prefill vs 1tok_decode (last)", sel_pf_last, sc_pf_last.data(), sel_t1_last, sc_t1_last.data(), n_blocks_last);
        auto r_next = analyze_sparse_pair("post_prefill vs 1tok_decode (+1)", sel_pf_next, sc_pf_next.data(), sel_t1_next, sc_t1_next.data(), n_blocks_next);
        auto r_rag  = analyze_sparse_pair("ragged_B2 vs single_stream (+1)",  sel_rag_next, sc_rag_next.data(), sel_pf_next, sc_pf_next.data(), n_blocks_next);
        auto r_rrep = analyze_sparse_pair("ragged_B2 deterministic repeat",    sel_rag_next, sc_rag_next.data(), sel_rag_rep, sc_rag_rep.data(), n_blocks_next);

        auto count_match = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
            int m = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i] == b[i]) m++;
                else break;
            }
            return m;
        };
        const bool anchor_ok = (pf_anchor == t1_anchor) && (rag_anchor[0] == pf_anchor) && (rag_anchor[0] == rag_anchor[1]);
        const int pf_t1_m  = count_match(pf_rollout, t1_rollout);
        const int rag_pf_m = count_match(rag_rollout[0], pf_rollout);
        const int rag_rp_m = count_match(rag_rollout[0], rag_rollout[1]);
        std::printf(
            "[SPARSE-ROLLOUT] anchor: pf=%d t1=%d rag0=%d rag1=%d (%s) | "
            "greedy_%dtok_prefix: pf_vs_t1=%d/%d rag_vs_pf=%d/%d rag_rep=%d/%d (rag_ok=%d)\n",
            pf_anchor, t1_anchor, rag_anchor[0], rag_anchor[1], anchor_ok ? "MATCH" : "DIFF",
            kRolloutSteps, pf_t1_m, kRolloutSteps, rag_pf_m, kRolloutSteps, rag_rp_m, kRolloutSteps, int(rag_ok));

        // Principled assertions (zero post-hoc overlap-count fitting):
        //  1) Stored idx_k_pool cosine mean >= 0.98, no corrupted block (cos_min >= 0.80),
        //     and chunk-boundary blocks are no worse than interior blocks (within 0.05).
        //  2) GPU top-512 radix selector matches exact CPU reference 512/512 on every mode,
        //     all sink+local blocks are fixed 1e30f, and every disagreeing block satisfies
        //     Weyl's rank-perturbation bound |score - cutoff| <= 2 * max_score_diff.
        //  3) RMS score perturbation < 10% of score span and max disagree margin < 15% of span.
        bool prompt_ok = rag_ok &&
                         (kp.cos_mean >= 0.98) && (kp.cos_min >= 0.80) &&
                         (kp.boundary_cos_min >= kp.interior_cos_min - 0.05) &&
                         r_last.bound_ok && r_next.bound_ok && r_rag.bound_ok && r_rrep.bound_ok &&
                         (r_last.rms_rel_diff < 0.10) && (r_last.margin_over_span < 0.15) &&
                         (r_next.rms_rel_diff < 0.10) && (r_next.margin_over_span < 0.15) &&
                         (r_rag.rms_rel_diff  < 0.10) && (r_rag.margin_over_span  < 0.15) &&
                         (r_rrep.rms_rel_diff < 0.10) && (r_rrep.margin_over_span < 0.15);
        if (strict_det_repeat) {
            if (r_rrep.exact_ordered != kIdxTopBlocks || r_rrep.max_score_diff > 0.0 || rag_rp_m != kRolloutSteps) {
                std::fprintf(stderr, "FAIL [%s]: strict deterministic repeat violated (exact=%d/512, max_d=%.6f, rollout=%d/%d)\n",
                             np.name.c_str(), r_rrep.exact_ordered, r_rrep.max_score_diff, rag_rp_m, kRolloutSteps);
                prompt_ok = false;
            }
        }
        if (!prompt_ok) all_pass = false;
    }

    if (!all_pass) {
        std::fprintf(stderr, "[FAIL] REAL-ENGINE SPARSE PARITY SUITE FAILED (%s / %s)\n", engine_label, quant_label);
        return 5;
    }
    std::printf("\n[PASS] REAL-ENGINE SPARSE PARITY SUITE PASSED (%s / %s, %zu prompts)!\n",
                engine_label, quant_label, prompts.size());
    return 0;
}

} // namespace q4
