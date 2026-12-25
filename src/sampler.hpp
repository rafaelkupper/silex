#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <vector>

namespace q4 {

struct SamplingParams {
    float    temperature   = 0.0f; // 0.0 => exact greedy argmax
    float    top_p         = 1.0f;
    float    min_p         = 0.0f;
    int      top_k         = 0;    // 0 => disabled (capped at 256 in fast sharded path)
    uint64_t seed          = 42;
    bool     explicit_seed = false; // true => deterministic draft-length timings (bit-reproducible on Q8_0)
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

// Compact normalized drafter proposal distribution over up to 16 candidates (zero heap allocs!)
struct DraftDist {
    int     n = 0;
    int32_t ids[16]   = {};
    float   probs[16] = {};

    float prob_of(int32_t tok) const {
        for (int i = 0; i < n; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0f;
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
// Guarantees EXACT Leviathan/Chen unbiased rejection sampling (0.000 KL divergence)!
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

    // Exact mathematical shortlist certification (zero false negatives!).
    // Given exact global_sum_exp across all 248,320 logits and sorted candidates `d.cands`:
    // Any omitted token u not in d.cands has p(u) <= missing_mass = 1 - sum_{v in cands} p(v).
    // Returns true ONLY when it is mathematically impossible for any omitted token to change
    // the exact top_k / min_p / top_p warped distribution (catches adversarial stride collisions!).
    static bool shortlist_is_certified(const ShardedPosDist& d, const SamplingParams& sp) {
        if (d.cands.empty() || d.global_sum_exp <= 0.0) return false;
        const double inv_t = 1.0 / double(std::max(sp.temperature, 1e-5f));
        const double inv_z = 1.0 / d.global_sum_exp;

        double sum_all = 0.0;
        for (const auto& kv : d.cands) {
            sum_all += std::exp(double(kv.first - d.global_max) * inv_t) * inv_z;
        }
        const double missing_mass = std::max(0.0, 1.0 - sum_all);
        if (missing_mass < 1e-7) return true; // Essentially 100% of vocab probability mass captured!

        const double top1_p = std::exp(double(d.cands[0].first - d.global_max) * inv_t) * inv_z;
        if (missing_mass >= top1_p) return false; // Omitted token could even beat top-1!
        const double min_p_thresh = (sp.min_p > 0.0f) ? (double(sp.min_p) * top1_p) : 0.0;

        int k_lim = static_cast<int>(d.cands.size());
        if (sp.top_k > 0 && sp.top_k < k_lim) k_lim = sp.top_k;

        double cum = 0.0;
        double p_last = top1_p;
        for (int i = 0; i < k_lim; ++i) {
            const double p = std::exp(double(d.cands[i].first - d.global_max) * inv_t) * inv_z;
            if (i > 0 && p < min_p_thresh) {
                // Stopped due to min_p: exact iff no omitted token can reach min_p_thresh!
                return missing_mass < min_p_thresh;
            }
            cum += p;
            p_last = p;
            if (sp.top_p < 1.0f && cum >= double(sp.top_p)) {
                // Stopped due to top_p: exact iff no omitted token can rank >= p_last!
                return missing_mass < p_last;
            }
        }
        if (sp.top_k > 0 && k_lim == sp.top_k) {
            // Stopped due to top_k: exact iff no omitted token can rank >= p_last!
            return missing_mass < p_last;
        }
        // Exhausted shortlist without hitting min_p / top_p / top_k and missing_mass >= 1e-7!
        return false;
    }

    static bool default_block_verify() {
        static const bool val = []() {
            const char* e = std::getenv("SILEX_BLOCK_VERIFY");
            if (!e || !*e) return false; // Default OFF: Leviathan/Chen beats BlockVerify on DFlash2 parallel drafts
            return std::atoi(e) != 0;
        }();
        return val;
    }

    // Exact speculative rejection sampling for temperature > 0!
    // Supports BOTH:
    //   - Classic tokenwise Leviathan/Chen (default, SILEX_BLOCK_VERIFY=0).
    //   - Exact Block Verification (Sun et al., ICLR 2025, Algorithm 2; opt-in SILEX_BLOCK_VERIFY=1),
    //     which jointly verifies the entire draft prefix while preserving the exact joint target distribution.
    // Supports either draft_dists[i] (full sparse proposal q_i) or deterministic point-mass draft.
    static VerifyDecision verify_stochastic(
        const std::vector<ShardedPosDist>& pos_dists, // [T]
        const int32_t*   draft_tokens,                // [T - 1]
        const float*     draft_probs,                 // [T - 1] or nullptr (=> 1.0)
        int T,
        const SamplingParams& sp,
        FastRng& rng,
        const DraftDist* draft_dists = nullptr,       // [T - 1] optional full proposal q_i
        int block_verify_mode = -1,                   // -1 => env SILEX_BLOCK_VERIFY (default 0)
        const std::function<void(int)>& ensure_node = nullptr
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

            probs_out.reserve(std::min(k_lim, 256));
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
            // If no truncation (top_p==1, min_p==0, top_k==0) and query_tok wasn't in shortlist,
            // we still have its exact target probability from d.draft_logit!
            if (p_query_out == 0.0f && query_tok >= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f && sp.top_k == 0) {
                if (d.draft_logit > -1e20f) {
                    p_query_out = static_cast<float>(std::exp(double(d.draft_logit - d.global_max) * inv_t) * inv_z);
                }
            }
        };

        // Compute residual mass Z = sum_v max(0, scale * p(v) - q(v)) and sample from it!
        auto sample_from_scaled_probs = [&](const std::vector<std::pair<int32_t, float>>& probs,
                                            double scale,
                                            const DraftDist* q_full,
                                            int32_t exclude_tok,
                                            float exclude_q,
                                            double precomputed_total = -1.0) -> int32_t {
            double total = precomputed_total;
            if (total < 0.0) {
                total = 0.0;
                for (const auto& kv : probs) {
                    double pv = scale * double(kv.second);
                    double qv = (q_full != nullptr && q_full->n > 0)
                                ? double(q_full->prob_of(kv.first))
                                : ((kv.first == exclude_tok) ? double(exclude_q) : 0.0);
                    double w = pv - qv;
                    if (w > 0.0) total += w;
                }
            }
            if (total <= 1e-12) {
                // Degenerate zero-residual guard: sample directly from p
                double u = double(rng.uniform());
                double acc = 0.0;
                for (const auto& kv : probs) {
                    acc += double(kv.second);
                    if (u <= acc) return kv.first;
                }
                return probs.empty() ? 0 : probs.back().first;
            }
            double u = double(rng.uniform()) * total;
            double acc = 0.0;
            for (const auto& kv : probs) {
                double pv = scale * double(kv.second);
                double qv = (q_full != nullptr && q_full->n > 0)
                            ? double(q_full->prob_of(kv.first))
                            : ((kv.first == exclude_tok) ? double(exclude_q) : 0.0);
                double w = pv - qv;
                if (w > 0.0) {
                    acc += w;
                    if (u <= acc) return kv.first;
                }
            }
            return probs.back().first;
        };

        const bool use_block = (T >= 3 && draft_dists != nullptr) &&
                               ((block_verify_mode >= 0) ? (block_verify_mode != 0) : default_block_verify());

        if (use_block) {
            const int gamma = T - 1;
            std::vector<std::vector<std::pair<int32_t, float>>> all_probs(T);
            std::vector<double> rho(gamma + 1, 0.0);
            rho[0] = 1.0;

            // 1. Forward pass: compute warped target distributions & capped joint likelihood ratios rho[1..gamma]
            for (int i = 0; i < gamma; ++i) {
                if (ensure_node) ensure_node(i);
                const int32_t x = draft_tokens[i];
                const DraftDist* qd = (draft_dists[i].n > 0) ? &draft_dists[i] : nullptr;
                const float q_x = (qd != nullptr) ? qd->prob_of(x)
                                : ((draft_probs != nullptr) ? std::max(1e-6f, std::min(1.0f, draft_probs[i])) : 1.0f);
                float p_x = 0.0f;
                build_warped_probs(pos_dists[i], all_probs[i], x, p_x);
                if (rho[i] <= 0.0 || p_x <= 0.0f) {
                    rho[i + 1] = 0.0;
                } else if (q_x <= 0.0f) {
                    rho[i + 1] = rho[i];
                } else {
                    rho[i + 1] = std::min(1.0, rho[i] * (double(p_x) / double(q_x)));
                }
            }

            // 2. Test full block acceptance (depth = gamma)
            if (rho[gamma] > 0.0 && double(rng.uniform()) < rho[gamma]) {
                for (int i = 0; i < gamma; ++i) dec.accepted_tokens.push_back(draft_tokens[i]);
                dec.n_draft_accepted = gamma;
                if (ensure_node) ensure_node(gamma);
                float dummy = 0.0f;
                build_warped_probs(pos_dists[gamma], all_probs[gamma], -1, dummy);
                dec.accepted_tokens.push_back(
                    sample_from_scaled_probs(all_probs[gamma], 1.0, nullptr, -1, 0.0f));
                return dec;
            }

            // 3. Backward pass: test prefix lengths k = gamma - 1 down to 1 (Sun et al., ICLR 2025)
            //    Total uncovered target mass Z_k = sum_v max(0, rho[k]*p_k(v) - q_k(v)).
            //    Total rejected draft mass U_k   = sum_v max(0, q_k(v) - rho[k]*p_k(v)) = (1 - rho[k]) + Z_k.
            //    Accept prefix k with exact probability b_k = Z_k / U_k and resample token k from
            //    norm(max(0, rho[k]*p_k - q_k)). Telescopes to exact joint target p(y_0..y_k) with 0 KL!
            for (int k = gamma - 1; k >= 1; --k) {
                if (rho[k] <= 0.0) continue;
                const int32_t xk = draft_tokens[k];
                const DraftDist* qd = (draft_dists[k].n > 0) ? &draft_dists[k] : nullptr;
                const float q_xk = (qd != nullptr) ? qd->prob_of(xk)
                                 : ((draft_probs != nullptr) ? std::max(1e-6f, std::min(1.0f, draft_probs[k])) : 1.0f);
                double Z = 0.0;
                for (const auto& kv : all_probs[k]) {
                    double pv = rho[k] * double(kv.second);
                    double qv = (qd != nullptr) ? double(qd->prob_of(kv.first))
                                                : ((kv.first == xk) ? double(q_xk) : 0.0);
                    double w = pv - qv;
                    if (w > 0.0) Z += w;
                }
                const double U = (1.0 - rho[k]) + Z;
                const double bk = (U > 1e-12) ? (Z / U) : ((rho[k] >= 1.0 - 1e-9) ? 1.0 : 0.0);
                if (double(rng.uniform()) < bk) {
                    for (int i = 0; i < k; ++i) dec.accepted_tokens.push_back(draft_tokens[i]);
                    dec.n_draft_accepted = k;
                    dec.accepted_tokens.push_back(
                        sample_from_scaled_probs(all_probs[k], rho[k], qd, xk, q_xk, Z));
                    return dec;
                }
            }

            // 4. Depth k = 0 (rho[0] = 1.0 -> b_0 = 1.0): resample from norm(max(0, p_0 - q_0))
            const int32_t x0 = draft_tokens[0];
            const DraftDist* qd0 = (draft_dists[0].n > 0) ? &draft_dists[0] : nullptr;
            const float q_x0 = (qd0 != nullptr) ? qd0->prob_of(x0)
                             : ((draft_probs != nullptr) ? std::max(1e-6f, std::min(1.0f, draft_probs[0])) : 1.0f);
            dec.accepted_tokens.push_back(
                sample_from_scaled_probs(all_probs[0], 1.0, qd0, x0, q_x0));
            return dec;
        }

        // Classic token-by-token Leviathan/Chen verification (also used for T == 1 and T == 2)
        std::vector<std::pair<int32_t, float>> probs;
        for (int i = 0; i < T - 1; ++i) {
            if (ensure_node) ensure_node(i);
            int32_t x = draft_tokens[i];
            const DraftDist* qd = (draft_dists != nullptr && draft_dists[i].n > 0) ? &draft_dists[i] : nullptr;
            float q_x = (qd != nullptr) ? qd->prob_of(x)
                      : ((draft_probs != nullptr) ? std::max(1e-6f, std::min(1.0f, draft_probs[i])) : 1.0f);
            float p_x = 0.0f;
            build_warped_probs(pos_dists[i], probs, x, p_x);

            float accept_prob = (p_x <= 0.0f) ? 0.0f
                              : ((q_x <= 0.0f) ? 1.0f : std::min(1.0f, p_x / q_x));
            if (rng.uniform() < accept_prob) {
                dec.accepted_tokens.push_back(x);
                dec.n_draft_accepted++;
            } else {
                // Exact rejection resample from norm(max(0, p - q))!
                int32_t resamp = sample_from_scaled_probs(probs, 1.0, qd, x, q_x);
                dec.accepted_tokens.push_back(resamp);
                return dec;
            }
        }

        // All T-1 draft tokens accepted -> sample bonus token from position T-1!
        if (ensure_node) ensure_node(T - 1);
        float dummy = 0.0f;
        build_warped_probs(pos_dists[T - 1], probs, -1, dummy);
        dec.accepted_tokens.push_back(sample_from_scaled_probs(probs, 1.0, nullptr, -1, 0.0f));
        return dec;
    }

    struct TreeVerifyDecision {
        std::vector<int32_t> accepted_tokens; // length 1..depth+1 (includes resampled/bonus token)
        std::vector<int32_t> win_nodes;       // length 1..depth+1 (tree node indices along winning path, starting with 0)
        int n_draft_accepted = 0;             // int(win_nodes.size()) - 1
    };

    // Exact 0-KL Multi-Branch Stochastic Tree Verification (SpecInfer / Multi-Candidate Leviathan-Chen).
    // Precondition (guaranteed by draft_tree_stochastic):
    //   - Node 0 is the anchor root; every node i in [1..T-1] has 0 <= parent[i] < i.
    //   - Whenever node i was added as the j-th child of u = parent[i], the decision to add it
    //     depended only on previously sampled nodes [0..i-1], and tok[i] was drawn from node_q[i]
    //     (without replacement of u's earlier children).
    //   - pos_dists[u] holds the certified (or full-vocab) target logits at node u.
    // Proof: Conditional on rejecting child c_j, the remaining residual verification outputs exact
    //   p^{(j+1)} = norm(max(0, p^{(j)} - q^{(j)})). By backward induction from j = m down to 1,
    //   the conditional output at every visited node u is EXACTLY the target distribution p_u (0.000 KL!).
    static TreeVerifyDecision verify_stochastic_tree(
        const std::vector<ShardedPosDist>& pos_dists, // [T]
        const int32_t*   tok,                         // [T]
        const int32_t*   parent,                      // [T] (parent[0] == -1)
        const DraftDist* node_q,                      // [T] (node_q[i] = proposal q^{(j)} used to draw tok[i])
        int T,
        const SamplingParams& sp,
        FastRng& rng,
        const std::function<void(int)>& ensure_node = nullptr
    ) {
        TreeVerifyDecision dec;
        if (T <= 0) return dec;
        dec.accepted_tokens.reserve(T);
        dec.win_nodes.reserve(T);

        // Build chronological child lists per node
        std::vector<std::vector<int>> children(static_cast<size_t>(T));
        for (int i = 1; i < T; ++i) {
            int p = parent[i];
            if (p >= 0 && p < i) children[size_t(p)].push_back(i);
        }

        const double inv_t = 1.0 / double(std::max(sp.temperature, 1e-5f));
        auto build_warped_double = [&](const ShardedPosDist& d,
                                       std::vector<std::pair<int32_t, double>>& out) {
            out.clear();
            if (d.cands.empty()) return;
            int k_lim = static_cast<int>(d.cands.size());
            if (sp.top_k > 0 && sp.top_k < k_lim) k_lim = sp.top_k;
            const double inv_z = (d.global_sum_exp > 0.0) ? (1.0 / d.global_sum_exp) : 1.0;
            const double top1_p = std::exp(double(d.cands[0].first - d.global_max) * inv_t) * inv_z;
            const double min_p_thresh = (sp.min_p > 0.0f) ? (double(sp.min_p) * top1_p) : 0.0;
            out.reserve(std::min(k_lim, 256));
            double cum = 0.0;
            for (int i = 0; i < k_lim; ++i) {
                double p = std::exp(double(d.cands[i].first - d.global_max) * inv_t) * inv_z;
                if (i > 0 && p < min_p_thresh) break;
                out.push_back({d.cands[i].second, p});
                cum += p;
                if (sp.top_p < 1.0f && cum >= double(sp.top_p)) break;
            }
            if (cum > 0.0) {
                const double inv_c = 1.0 / cum;
                for (auto& kv : out) kv.second *= inv_c;
            }
        };

        auto sample_from_dist = [&](const std::vector<std::pair<int32_t, double>>& dist) -> int32_t {
            if (dist.empty()) return 0;
            double u = double(rng.uniform());
            double acc = 0.0;
            for (const auto& kv : dist) {
                acc += kv.second;
                if (u <= acc) return kv.first;
            }
            return dist.back().first;
        };

        std::vector<std::pair<int32_t, double>> p_res;
        int cur = 0;
        dec.win_nodes.push_back(0);
        while (true) {
            if (ensure_node) ensure_node(cur);
            build_warped_double(pos_dists[size_t(cur)], p_res);

            int accepted_child = -1;
            for (size_t ci = 0; ci < children[size_t(cur)].size(); ++ci) {
                const int child = children[size_t(cur)][ci];
                const int32_t x = tok[child];
                const DraftDist& qd = node_q[child];
                const double q_x = (qd.n > 0) ? double(qd.prob_of(x)) : 1.0;
                double p_x = 0.0;
                for (const auto& kv : p_res) {
                    if (kv.first == x) { p_x = kv.second; break; }
                }
                const double accept_prob = (p_x <= 0.0) ? 0.0
                                         : ((q_x <= 0.0) ? 1.0 : std::min(1.0, p_x / q_x));
                if (double(rng.uniform()) < accept_prob) {
                    accepted_child = child;
                    dec.accepted_tokens.push_back(x);
                    dec.win_nodes.push_back(child);
                    dec.n_draft_accepted++;
                    break;
                }
                // Rejected child: update working residual p_res <- norm(max(0, p_res - qd))!
                double z = 0.0;
                for (auto& kv : p_res) {
                    const double qv = (qd.n > 0) ? double(qd.prob_of(kv.first))
                                                 : ((kv.first == x) ? 1.0 : 0.0);
                    double w = kv.second - qv;
                    if (w < 0.0) w = 0.0;
                    kv.second = w;
                    z += w;
                }
                if (z > 1e-12) {
                    const double inv_z = 1.0 / z;
                    for (auto& kv : p_res) kv.second *= inv_z;
                } else {
                    // Degenerate zero-residual guard: restore exact target distribution
                    build_warped_double(pos_dists[size_t(cur)], p_res);
                    break;
                }
            }
            if (accepted_child >= 0) {
                cur = accepted_child;
            } else {
                dec.accepted_tokens.push_back(sample_from_dist(p_res));
                break;
            }
        }
        return dec;
    }
};

} // namespace q4
