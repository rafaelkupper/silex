#pragma once

#include "sampler.hpp"
#include "spec_policy.hpp"
#include "suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace q4 {

struct SpecStats {
    int    prompt_tokens    = 0;
    int    generated_tokens = 0;
    int    verify_steps     = 0;
    int    dflash2_steps    = 0;
    int    suffix_steps     = 0;
    int    draft_proposed   = 0;
    int    draft_accepted   = 0;
    double prefill_ms       = 0.0;
    double decode_ms        = 0.0;
    double draft_ms         = 0.0;
    double verify_ms        = 0.0;
    double commit_ms        = 0.0;
};

struct SpecStepResult {
    std::vector<int32_t> tokens;
    int  n_commit = 0;
    bool used_t1_fast_path = false;
};

// Shared host KV page-pool growth helper used by both 2-GPU and 1-GPU engines.
// Returns true if `pages` now covers `needed_tokens` (setting `out_old_n` and `out_added`
// so the caller only H2D-copies newly appended page-table entries).
inline bool alloc_kv_slot_pages(
    std::vector<int32_t>& pages,
    std::vector<int32_t>& free_pages,
    int needed_tokens,
    int page_size,
    int& out_old_n,
    int& out_added
) {
    out_old_n = static_cast<int>(pages.size());
    out_added = 0;
    const int needed_pages = (std::max(1, needed_tokens) + page_size - 1) / page_size;
    if (out_old_n >= needed_pages) return true;
    const int add = needed_pages - out_old_n;
    if (static_cast<int>(free_pages.size()) < add) return false;
    for (int i = 0; i < add; ++i) {
        pages.push_back(free_pages.back());
        free_pages.pop_back();
    }
    out_added = add;
    return true;
}

// Re-sync SuffixDrafter from slot 0 history + current anchor token after ragged batching.
inline void resync_suffix_from_history(
    SuffixDrafter& suffix,
    const std::vector<int32_t>& history,
    int32_t anchor
) {
    suffix.reset();
    for (int32_t tok : history) suffix.append(tok);
    if (anchor >= 0) suffix.append(anchor);
}

// Incremental sync of slot0.history from engine history_ after committing `n_commit` tokens.
inline void sync_slot0_history(
    std::vector<int32_t>& slot_history,
    const std::vector<int32_t>& engine_history,
    int n_commit
) {
    if (n_commit > 0 && slot_history.size() + size_t(n_commit) == engine_history.size()) {
        const size_t base = engine_history.size() - size_t(n_commit);
        for (int i = 0; i < n_commit; ++i) {
            slot_history.push_back(engine_history[base + size_t(i)]);
        }
    } else {
        slot_history = engine_history;
    }
}

// Unified single speculative decode step shared by:
//   - Qwen4Engine::generate_speculative & Qwen4Engine::step_slot0_speculative (2-GPU)
//   - Qwen4Engine1GPU::generate_speculative & Qwen4Engine1GPU::step_slot0_speculative (1-GPU)
//
// `Ops` provides:
//   static constexpr int kMaxVerifyT;
//   bool dflash2_loaded() const;
//   bool allow_t1_greedy_fallback(bool use_dflash2) const;
//   void draft_dflash2(int32_t anchor, const SamplingParams* sp, FastRng* rng,
//                      int32_t d7[7], float p7[7], DraftDist* q7);
//   int32_t step_t1_greedy(int32_t anchor);
//   void verify_greedy(const int32_t* verify_buf, int T, int32_t* out_argmax);
//   void verify_stochastic(const int32_t* verify_buf, int T, const int32_t* draft_ids_stats,
//                          const SamplingParams& sp, std::vector<ShardedPosDist>& pos_dists);
//   void commit(int n_commit, bool sync);
template <typename Ops>
inline SpecStepResult run_speculative_step(
    Ops& ops,
    SuffixDrafter& suffix,
    SpecDraftPolicy& policy,
    int32_t anchor,
    int max_k,
    const SamplingParams& sp,
    FastRng& rng,
    bool use_dflash2,
    bool use_suffix,
    bool adaptive_dflash,
    bool sync_commit,
    SpecStats* stats
) {
    SpecStepResult out;
    max_k = std::clamp(max_k, 1, Ops::kMaxVerifyT - 1);
    const bool greedy = (sp.temperature <= 0.0f);
    const bool df2_ready = use_dflash2 && ops.dflash2_loaded();

    // --- A. Draft step (Wide-64 SuffixDrafter -> DFlash2 Q8 fallback) ---
    auto dr0 = std::chrono::steady_clock::now();
    std::vector<int32_t> draft_toks;
    bool used_dflash2 = false;
    if (use_suffix && max_k >= 2) {
        draft_toks = suffix.draft(max_k, policy.suffix_min_match(df2_ready));
        if (!draft_toks.empty() && stats) stats->suffix_steps++;
    }

    DraftDist q7[7];
    bool has_draft_q = false;
    if (draft_toks.empty() && df2_ready && max_k >= 2) {
        int32_t d7[7];
        float   p7[7];
        ops.draft_dflash2(anchor, greedy ? nullptr : &sp, greedy ? nullptr : &rng,
                          d7, p7, greedy ? nullptr : q7);
        has_draft_q = (!greedy && q7[0].n > 0);
        const int k = policy.choose_k(p7, max_k, greedy, adaptive_dflash, sp.explicit_seed);
        draft_toks.assign(d7, d7 + k);
        if (stats) stats->dflash2_steps++;
        used_dflash2 = true;
    }
    const double step_dr_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - dr0).count();
    if (stats) stats->draft_ms += step_dr_ms;

    // Fast CUDA-graphed T=1 fallback when no drafter produced tokens
    if (draft_toks.empty() && greedy && ops.allow_t1_greedy_fallback(use_dflash2)) {
        const int32_t nt = ops.step_t1_greedy(anchor);
        if (stats) stats->verify_steps++;
        out.tokens = {nt};
        out.n_commit = 1;
        out.used_t1_fast_path = true;
        return out;
    }

    const int K = static_cast<int>(draft_toks.size());
    const int T = 1 + K;
    int32_t verify_buf[Ops::kMaxVerifyT];
    verify_buf[0] = anchor;
    for (int i = 0; i < K; ++i) verify_buf[1 + i] = draft_toks[i];
    if (stats) {
        stats->verify_steps++;
        stats->draft_proposed += K;
    }

    // --- B. Batched Verify step ---
    auto vr0 = std::chrono::steady_clock::now();
    SpeculativeSampler::VerifyDecision dec;
    if (greedy) {
        int32_t target_argmax[Ops::kMaxVerifyT];
        ops.verify_greedy(verify_buf, T, target_argmax);
        dec = SpeculativeSampler::verify_greedy(target_argmax, draft_toks.data(), T);
    } else {
        int32_t draft_ids_stats[Ops::kMaxVerifyT];
        for (int i = 0; i < K; ++i) draft_ids_stats[i] = draft_toks[i];
        draft_ids_stats[K] = -1;
        static thread_local std::vector<ShardedPosDist> pos_dists;
        ops.verify_stochastic(verify_buf, T, draft_ids_stats, sp, pos_dists);
        dec = SpeculativeSampler::verify_stochastic(
            pos_dists, draft_toks.data(), nullptr, T, sp, rng, has_draft_q ? q7 : nullptr);
    }
    const double step_vr_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - vr0).count();
    if (stats) stats->verify_ms += step_vr_ms;
    if (used_dflash2) {
        policy.observe(T, static_cast<float>(step_dr_ms), static_cast<float>(step_vr_ms));
    }

    // --- C. Commit exact accepted positions ---
    auto cm0 = std::chrono::steady_clock::now();
    const int n_commit = dec.n_draft_accepted + 1;
    ops.commit(n_commit, sync_commit);
    if (stats) {
        stats->commit_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cm0).count();
        stats->draft_accepted += dec.n_draft_accepted;
    }

    out.tokens = std::move(dec.accepted_tokens);
    out.n_commit = n_commit;
    return out;
}

} // namespace q4
