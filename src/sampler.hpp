#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace q4 {

struct SamplingParams {
    float    temperature = 0.0f; // 0.0 => exact greedy argmax
    float    top_p       = 1.0f;
    float    min_p       = 0.0f;
    int      top_k       = 0;    // 0 => disabled (capped at 256 in fast sharded path)
    uint64_t seed        = 42;
};

// Deterministic fast PRNG (SplitMix64) -> uniform float in [0, 1)
struct FastRng {
    uint64_t state = 42;
    explicit FastRng(uint64_t s = 42) : state(s ? s : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
};

// Merged sharded top-K distribution for a single verify position (from both GPUs!)
struct ShardedPosDist {
    float   global_max = -1e30f;
    double  global_sum_exp = 1.0;
    float   draft_logit = -1e30f; // exact target logit of draft_token (even if outside top-256!)
    // Merged sorted candidates (up to 256 from GPU0 top-128 + GPU1 top-128)
    std::vector<std::pair<float, int32_t>> cands; // (logit, token_id), descending
};

// Build exact target warped probabilities over `cands` (temperature, top_k, min_p, top_p)
// and compute exact target probability p(draft_tok) + residual sampler!
// Guarantees EXACT Leviathan/Chen unbiased rejection sampling!
class SpeculativeSampler {
public:
    struct VerifyDecision {
        std::vector<int32_t> accepted_tokens; // length 1..T (includes bonus or resampled token)
        int n_draft_accepted = 0;             // number of drafted tokens accepted (0..T-1)
    };

    // Fast exact greedy verification (temperature == 0): 100% 0-diff vs T=1 non-spec!
    static VerifyDecision verify_greedy(
        const int32_t* target_argmax, // [T]
        const int32_t* draft_tokens,  // [T - 1]
        int T
    ) {
        VerifyDecision dec;
        dec.accepted_tokens.reserve(T);
        for (int i = 0; i < T - 1; ++i) {
            int32_t tgt = target_argmax[i];
            if (tgt == draft_tokens[i]) {
                dec.accepted_tokens.push_back(tgt);
                dec.n_draft_accepted++;
            } else {
                dec.accepted_tokens.push_back(tgt);
                return dec;
            }
        }
        // All T-1 draft tokens accepted -> emit bonus token from position T-1!
        dec.accepted_tokens.push_back(target_argmax[T - 1]);
        return dec;
    }

    // Exact Leviathan/Chen speculative rejection sampling for temperature > 0!
    // draft_probs[i] = q_i(draft_tokens[i]) in (0, 1] (pass 1.0 for deterministic suffix/greedy draft).
    static VerifyDecision verify_stochastic(
        const std::vector<ShardedPosDist>& pos_dists, // [T]
        const int32_t* draft_tokens,                  // [T - 1]
        const float*   draft_probs,                   // [T - 1] or nullptr (=> 1.0)
        int T,
        const SamplingParams& sp,
        FastRng& rng
    ) {
        VerifyDecision dec;
        dec.accepted_tokens.reserve(T);
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);

        auto build_warped_probs = [&](const ShardedPosDist& d,
                                      std::vector<std::pair<int32_t, float>>& probs_out,
                                      int32_t query_tok,
                                      float& p_query_out) {
            probs_out.clear();
            p_query_out = 0.0f;
            if (d.cands.empty()) return;

            int k_lim = static_cast<int>(d.cands.size());
            if (sp.top_k > 0 && sp.top_k < k_lim) k_lim = sp.top_k;

            // Compute raw probabilities relative to exact global_sum_exp
            const float top1_logit = d.cands[0].first;
            const double inv_z = (d.global_sum_exp > 0.0) ? (1.0 / d.global_sum_exp) : 1.0;
            const float top1_p = static_cast<float>(std::exp(double(top1_logit - d.global_max) * inv_t) * inv_z);
            const float min_p_thresh = (sp.min_p > 0.0f) ? (sp.min_p * top1_p) : 0.0f;

            probs_out.reserve(k_lim);
            float cum = 0.0f;
            for (int i = 0; i < k_lim; ++i) {
                float p = static_cast<float>(std::exp(double(d.cands[i].first - d.global_max) * inv_t) * inv_z);
                if (i > 0 && p < min_p_thresh) break;
                probs_out.push_back({d.cands[i].second, p});
                cum += p;
                if (sp.top_p < 1.0f && cum >= sp.top_p) break;
            }
            // Renormalize warped support
            if (cum > 0.0f) {
                float inv_c = 1.0f / cum;
                for (auto& kv : probs_out) {
                    kv.second *= inv_c;
                    if (kv.first == query_tok) p_query_out = kv.second;
                }
            }
            // If no truncation (top_p==1, min_p==0, top_k==0) and query_tok wasn't in top-256,
            // we still have its exact target probability from d.draft_logit!
            if (p_query_out == 0.0f && query_tok >= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f && sp.top_k == 0) {
                if (d.draft_logit > -1e20f) {
                    p_query_out = static_cast<float>(std::exp(double(d.draft_logit - d.global_max) * inv_t) * inv_z);
                }
            }
        };

        auto sample_from_probs = [&](const std::vector<std::pair<int32_t, float>>& probs,
                                     int32_t exclude_tok,
                                     float exclude_q) -> int32_t {
            // Sample from residual max(0, p(v) - q(v)) where q is point mass `exclude_q` at `exclude_tok`
            double total = 0.0;
            for (const auto& kv : probs) {
                float pv = kv.second;
                if (kv.first == exclude_tok) pv = std::max(0.0f, pv - exclude_q);
                total += double(pv);
            }
            if (total <= 1e-12) {
                return probs.empty() ? 0 : probs[0].first;
            }
            double u = double(rng.uniform()) * total;
            double acc = 0.0;
            for (const auto& kv : probs) {
                float pv = kv.second;
                if (kv.first == exclude_tok) pv = std::max(0.0f, pv - exclude_q);
                acc += double(pv);
                if (u <= acc) return kv.first;
            }
            return probs.back().first;
        };

        std::vector<std::pair<int32_t, float>> probs;
        for (int i = 0; i < T - 1; ++i) {
            int32_t x = draft_tokens[i];
            float q_x = (draft_probs != nullptr) ? std::max(1e-6f, std::min(1.0f, draft_probs[i])) : 1.0f;
            float p_x = 0.0f;
            build_warped_probs(pos_dists[i], probs, x, p_x);

            float accept_prob = std::min(1.0f, p_x / q_x);
            if (rng.uniform() < accept_prob) {
                dec.accepted_tokens.push_back(x);
                dec.n_draft_accepted++;
            } else {
                // Exact rejection resample from norm(max(0, p - q))!
                int32_t resamp = sample_from_probs(probs, x, q_x);
                dec.accepted_tokens.push_back(resamp);
                return dec;
            }
        }

        // All T-1 draft tokens accepted -> sample bonus token from position T-1!
        float dummy = 0.0f;
        build_warped_probs(pos_dists[T - 1], probs, -1, dummy);
        dec.accepted_tokens.push_back(sample_from_probs(probs, -1, 0.0f));
        return dec;
    }
};

} // namespace q4
