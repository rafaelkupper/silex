#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

namespace q4 {

// =============================================================================
// Unified Speculative Draft-Length Policy (shared by 2-GPU & 1-GPU engines,
// server step_speculative & benchmark generate_speculative).
//
// Mathematical exactness (0-KL) guarantee for stochastic decoding:
//   DFlash2 produces top-1 confidence p7[j] from proposal q_j(· | anchor, d_0..d_{j-1})
//   BEFORE sampling d_j, so p7[j] is F_{j-1}-measurable (independent of d_j..d_6).
//   Using a stop-at-first-peak rule (breaking as soon as rate(kk) <= rate(kk-1)),
//   the event {K >= kk} depends ONLY on p7[0..kk-1] = f(anchor, d_0..d_{kk-2}),
//   which is strictly independent of d_{kk-1}..d_6 given accepted prefix d_0..d_{kk-2}.
//   By induction, every emitted token follows the exact target distribution p_t.
//
// Hardware portability:
//   Initialized from dimensionless relative scaling curves (not rig-specific timings)
//   and calibrated online via EMA from actual measured draft/verify wall times on
//   whatever GPU the engine runs on. Optional env overrides allow fixed profiles.
// =============================================================================
class SpecDraftPolicy {
public:
    struct Config {
        int   optk_override = -1;     // -1 = auto (ON for sampled, th3/th5 for greedy), 0 = off, 1 = on
        float gamma         = 1.35f;  // acceptance-decay exponent
        int   min_k         = 1;      // minimum draft length when OPTK is active
        float th3_override  = -1.0f;  // <0 = default
        float th5_override  = -1.0f;  // <0 = default
        int   suf_min_df2   = 8;      // min suffix match length when DFlash2 is loaded
        float dr_ms_override = -1.0f; // >0 disables online EMA for draft latency
        bool  vr_ms_fixed    = false; // true when SILEX_VR_MS is explicitly provided
        std::array<float, 9> vr_ms_override{};
    };

    explicit SpecDraftPolicy(bool single_gpu = false, bool is_q4_moe = true, int df2_vocab = 0)
        : single_gpu_(single_gpu), is_q4_moe_(is_q4_moe), df2_vocab_(df2_vocab) {
        load_env_config();
        reset_timings();
    }

    void configure(bool single_gpu, bool is_q4_moe, int df2_vocab = 0) {
        single_gpu_ = single_gpu;
        is_q4_moe_  = is_q4_moe;
        df2_vocab_  = df2_vocab;
        reset_timings();
    }

    int suffix_min_match(bool dflash2_loaded) const {
        return dflash2_loaded ? cfg_.suf_min_df2 : 4;
    }

    // Choose draft length k in [1 .. max_k] using p7[0..6].
    // Only p7[0..k-1] (or p7[0..k] at the stopping boundary) is inspected.
    // When deterministic=true (explicit caller seed), uses fixed wall-clock-independent
    // timings so same-seed runs consume the RNG identically.
    int choose_k(const float* p7, int max_k, bool greedy, bool adaptive = true, bool deterministic = false) const {
        int k_cap = std::min(7, max_k);
        if (!adaptive || k_cap < 7) return k_cap;

        const bool use_optk = (cfg_.optk_override >= 0)
            ? (cfg_.optk_override != 0)
            : (!greedy && cfg_.th3_override < 0.0f && cfg_.th5_override < 0.0f);

        if (!use_optk) {
            const float def_th3 = single_gpu_
                ? 0.12f
                : (greedy ? (is_q4_moe_ ? 0.08f : 0.20f) : 0.55f);
            const float def_th5 = single_gpu_
                ? 0.10f
                : (greedy ? (is_q4_moe_ ? 0.08f : 0.18f) : 0.45f);
            const float th3 = (cfg_.th3_override >= 0.0f) ? cfg_.th3_override : def_th3;
            const float th5 = (cfg_.th5_override >= 0.0f) ? cfg_.th5_override : def_th5;
            const float c3 = p7[0] * p7[1] * p7[2];
            if (c3 < th3) return 3;
            const float c5 = c3 * p7[3] * p7[4];
            if (c5 < th5) return 5;
            return 7;
        }

        // Strict stop-at-first-peak OPTK (0-KL exact filtration stopping time):
        const float active_dr = deterministic ? static_dr_ms_ : dr_ms_;
        const auto& active_vr = deterministic ? static_vr_ms_ : vr_ms_;
        const int min_k = std::clamp(cfg_.min_k, 1, k_cap);
        float surv = 1.0f;
        float etok = 1.0f;
        float prev_rate = -1.0f;
        int chosen_k = min_k;
        for (int kk = 1; kk <= k_cap; ++kk) {
            const float pi = std::clamp(p7[kk - 1], 0.0f, 1.0f);
            surv *= (cfg_.gamma == 1.0f) ? pi : std::pow(pi, cfg_.gamma);
            etok += surv;
            if (kk >= min_k) {
                const float denom = std::max(0.05f, active_dr + active_vr[kk + 1]);
                const float rate  = etok / denom;
                if (prev_rate >= 0.0f && rate <= prev_rate) {
                    break; // stop immediately at first peak
                }
                prev_rate = rate;
                chosen_k = kk;
            }
        }
        return chosen_k;
    }

    // Online EMA latency calibration with periodic stale-arm decay (prevents lockout
    // if an unvisited verify length T had a transient latency spike).
    void observe(int verify_T, float measured_dr_ms, float measured_vr_ms) {
        step_count_++;
        if (measured_dr_ms > 0.05f && measured_dr_ms < 200.0f && cfg_.dr_ms_override <= 0.0f) {
            if (!dr_seen_) {
                dr_ms_ = measured_dr_ms;
                dr_seen_ = true;
            } else {
                const float clamped = std::clamp(measured_dr_ms, dr_ms_ * 0.4f, dr_ms_ * 2.5f);
                dr_ms_ = 0.90f * dr_ms_ + 0.10f * clamped;
            }
        }
        if (verify_T >= 2 && verify_T <= 8 && measured_vr_ms > 0.1f && measured_vr_ms < 500.0f && !cfg_.vr_ms_fixed) {
            const float obs_scale = measured_vr_ms / std::max(0.1f, prior_ratio(verify_T));
            if (!any_vr_seen_) {
                base_scale_ema_ = obs_scale;
                for (int t = 1; t <= 8; ++t) vr_ms_[t] = base_scale_ema_ * prior_ratio(t);
                any_vr_seen_ = true;
                vr_seen_[verify_T] = true;
                vr_last_seen_[verify_T] = step_count_;
            } else {
                const float clamped_scale = std::clamp(obs_scale, base_scale_ema_ * 0.5f, base_scale_ema_ * 2.0f);
                base_scale_ema_ = 0.95f * base_scale_ema_ + 0.05f * clamped_scale;
                if (!vr_seen_[verify_T]) {
                    vr_ms_[verify_T] = 0.50f * vr_ms_[verify_T] + 0.50f * measured_vr_ms;
                    vr_seen_[verify_T] = true;
                } else {
                    const float clamped = std::clamp(measured_vr_ms, vr_ms_[verify_T] * 0.4f, vr_ms_[verify_T] * 2.5f);
                    vr_ms_[verify_T] = 0.92f * vr_ms_[verify_T] + 0.08f * clamped;
                }
                vr_last_seen_[verify_T] = step_count_;

                // Periodic stale-arm exploration: gently pull unvisited high estimates back
                // toward the hardware-anchored prior so no verify length T can starve forever.
                if ((step_count_ & 31ULL) == 0ULL) {
                    for (int t = 2; t <= 8; ++t) {
                        if (step_count_ - vr_last_seen_[t] >= 64ULL) {
                            const float anchored = base_scale_ema_ * prior_ratio(t);
                            if (vr_ms_[t] > anchored) {
                                vr_ms_[t] = 0.85f * vr_ms_[t] + 0.15f * anchored;
                            }
                        }
                    }
                }
            }
        }
    }

    const Config& config() const { return cfg_; }
    float dr_ms() const { return dr_ms_; }
    float static_dr_ms() const { return static_dr_ms_; }
    float vr_ms(int T) const { return (T >= 0 && T <= 8) ? vr_ms_[T] : 0.0f; }

private:
    bool single_gpu_ = false;
    bool is_q4_moe_  = true;
    int  df2_vocab_  = 0;
    Config cfg_{};

    float static_dr_ms_ = 1.70f;
    std::array<float, 9> static_vr_ms_{};
    float dr_ms_ = 1.70f;
    std::array<float, 9> vr_ms_{};
    float base_scale_ema_ = 5.5f;
    bool dr_seen_ = false;
    bool any_vr_seen_ = false;
    uint64_t step_count_ = 0;
    std::array<bool, 9> vr_seen_{};
    std::array<uint64_t, 9> vr_last_seen_{};

    // Dimensionless scaling ratios relative to T=1 verify latency (anchored on first step).
    float prior_ratio(int T) const {
        // 2-GPU EP=2 scales more gently with T than 1-GPU EP=1 because experts are split across 2 GPUs.
        static constexpr float kRatio2GPU[9] = {0.0f, 1.00f, 1.06f, 1.12f, 1.19f, 1.31f, 1.42f, 1.53f, 1.64f};
        static constexpr float kRatio1GPU[9] = {0.0f, 1.00f, 1.15f, 1.30f, 1.44f, 1.60f, 1.76f, 1.91f, 2.06f};
        return single_gpu_ ? kRatio1GPU[T] : kRatio2GPU[T];
    }

    void reset_timings() {
        dr_seen_ = false;
        any_vr_seen_ = false;
        step_count_ = 0;
        vr_seen_.fill(false);
        vr_last_seen_.fill(0);

        const float init_base_vr = is_q4_moe_ ? 5.0f : 7.5f;
        base_scale_ema_ = init_base_vr;
        // Full 248K vocab DFlash2 takes ~1.35 ms (Q4_1 TC); sliced vocab (<=65536) takes ~0.90 ms.
        const float default_dr_ms = (df2_vocab_ > 0 && df2_vocab_ <= 65536) ? 0.90f : 1.35f;
        static_dr_ms_ = (cfg_.dr_ms_override > 0.0f) ? cfg_.dr_ms_override : default_dr_ms;
        dr_ms_ = static_dr_ms_;
        if (cfg_.vr_ms_fixed) {
            static_vr_ms_ = cfg_.vr_ms_override;
        } else {
            static_vr_ms_[0] = 0.0f;
            for (int t = 1; t <= 8; ++t) static_vr_ms_[t] = init_base_vr * prior_ratio(t);
        }
        vr_ms_ = static_vr_ms_;
    }

    void load_env_config() {
        auto get_i = [](const char* k, int def) {
            const char* e = std::getenv(k);
            return (e && *e) ? std::atoi(e) : def;
        };
        auto get_f = [](const char* k, float def) {
            const char* e = std::getenv(k);
            return (e && *e) ? std::strtof(e, nullptr) : def;
        };
        cfg_.optk_override  = get_i("SILEX_OPTK", -1);
        cfg_.gamma          = get_f("SILEX_GAMMA", 1.35f);
        cfg_.min_k          = get_i("SILEX_MINK", 1);
        cfg_.th3_override   = get_f("SILEX_TH3", -1.0f);
        cfg_.th5_override   = get_f("SILEX_TH5", -1.0f);
        cfg_.suf_min_df2    = get_i("SILEX_SUF_MIN", 8);
        cfg_.dr_ms_override = get_f("SILEX_DR_MS", -1.0f);

        // Optional explicit verify-latency profile: SILEX_VR_MS="v2,v3,v4,v5,v6,v7,v8"
        if (const char* ev = std::getenv("SILEX_VR_MS"); ev && *ev) {
            std::array<float, 9> parsed{};
            std::stringstream ss(ev);
            std::string item;
            int idx = 2;
            while (idx <= 8 && std::getline(ss, item, ',')) {
                float v = std::strtof(item.c_str(), nullptr);
                if (v > 0.0f) parsed[idx++] = v;
            }
            if (idx == 9) {
                parsed[1] = parsed[2] * 0.94f;
                cfg_.vr_ms_override = parsed;
                cfg_.vr_ms_fixed = true;
            }
        }
    }
};

} // namespace q4
