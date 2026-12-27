#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace q4 {

static constexpr int kQwenPrefixPageSize       = 128;
static constexpr int kQwenThinkingSuffixTokens = 2;
static constexpr int kQwenPrefixMinCheckpoint = 256;
static constexpr int kQwenFusedQsaMinBatch     = 64;

struct QwenPrefixCacheConfig {
    bool enabled   = false;
    int  max_slots = 0;
};

inline QwenPrefixCacheConfig parse_qwen_prefix_cache_config(
    const char* env_enable,
    const char* env_slots
) {
    const bool enabled = env_enable && std::atoi(env_enable) != 0 &&
                         (!env_slots || !*env_slots || std::atoi(env_slots) > 0);
    return {enabled, enabled ? 1 : 0};
}

inline QwenPrefixCacheConfig parse_qwen_prefix_cache_config_from_env() {
    return parse_qwen_prefix_cache_config(
        std::getenv("SILEX_PREFIX_CACHE"),
        std::getenv("SILEX_PREFIX_CACHE_SLOTS"));
}

inline constexpr bool qwen_preserves_prefill_batch(int cut, int prompt_len, int max_chunk) {
    return cut % max_chunk == 0 || prompt_len - cut - 1 >= kQwenFusedQsaMinBatch;
}

inline constexpr int choose_qwen_checkpoint_cut(int prompt_len, int max_chunk) {
    if (prompt_len < kQwenPrefixMinCheckpoint + kQwenThinkingSuffixTokens) return 0;
    int cut = ((prompt_len - kQwenThinkingSuffixTokens) / kQwenPrefixPageSize) * kQwenPrefixPageSize;
    if (!qwen_preserves_prefill_batch(cut, prompt_len, max_chunk)) cut -= kQwenPrefixPageSize;
    return cut >= kQwenPrefixMinCheckpoint ? cut : 0;
}

inline constexpr int compute_qwen_tap_cutoff(int prompt_len, int save_cut, int df2_window) {
    const int anchor_len = (save_cut > 0 && save_cut < prompt_len) ? save_cut : prompt_len;
    return (anchor_len > df2_window) ? (anchor_len - df2_window) : 0;
}

inline constexpr int next_qwen_prefill_chunk(int off, int end_pos, int max_chunk, int save_cut) {
    if (!save_cut) return std::min(max_chunk, end_pos - off);
    const int end = off < save_cut ? std::min(end_pos, save_cut) : end_pos;
    return std::min(max_chunk - off % max_chunk, end - off);
}

template <int TP>
struct QwenCheckpointLayout {
    static_assert(TP == 1 || TP == 2, "QwenCheckpointLayout supports TP=1 or TP=2");

    static constexpr int kPleHistElems      = 9 * 8192;
    static constexpr int kGdnLayers         = 30;
    static constexpr int kGdnConvLayerElems = 3 * (8192 / TP);
    static constexpr int kGdnSsmLayerElems  = (32 / TP) * 128 * 128;
    static constexpr int kQsaLayers         = 10;
    static constexpr int kIdxTailLayerElems = 4 * 128;

    static constexpr size_t kPleHistOff = 0;
    static constexpr size_t kGdnConvOff = kPleHistOff + size_t(kPleHistElems);
    static constexpr size_t kGdnSsmOff  = kGdnConvOff + size_t(kGdnLayers) * size_t(kGdnConvLayerElems);
    static constexpr size_t kIdxTailOff = kGdnSsmOff  + size_t(kGdnLayers) * size_t(kGdnSsmLayerElems);
    static constexpr size_t kTotalElems = kIdxTailOff + size_t(kQsaLayers) * size_t(kIdxTailLayerElems);
    static constexpr size_t kTotalBytes = kTotalElems * sizeof(float);

    static inline float* ple_hist(float* base) { return base + kPleHistOff; }

    static inline float* gdn_conv(float* base, int gi) {
        return base + kGdnConvOff + size_t(gi) * size_t(kGdnConvLayerElems);
    }

    static inline float* gdn_ssm(float* base, int gi) {
        return base + kGdnSsmOff + size_t(gi) * size_t(kGdnSsmLayerElems);
    }

    static inline float* idx_tail(float* base, int qi) {
        return base + kIdxTailOff + size_t(qi) * size_t(kIdxTailLayerElems);
    }
};

struct QwenPrefillPlan {
    int restore_tokens = 0;
    int save_cut       = 0;
    int tap_cutoff     = 0;
};

class QwenPrefixCache {
public:
    void configure(QwenPrefixCacheConfig cfg, std::vector<int32_t>& free_pages) {
        clear(free_pages);
        enabled_ = cfg.enabled && cfg.max_slots > 0;
        evictions_ = 0;
    }

    void disable(std::vector<int32_t>& free_pages) {
        clear(free_pages);
        enabled_ = false;
    }

    bool enabled() const { return enabled_; }
    uint64_t evictions() const { return evictions_; }
    bool empty() const { return tokens_.empty(); }
    bool is_ready() const { return !parked_pages_.empty(); }
    bool is_staged() const { return !empty() && !is_ready(); }
    int pos() const { return int(tokens_.size()); }
    int last_hit_tokens() const { return last_hit_tokens_; }
    void reset_last_hit() { last_hit_tokens_ = 0; }
    int reclaimable_pages() const { return int(parked_pages_.size()); }
    const std::vector<int32_t>& parked_pages() const { return parked_pages_; }

    void discard_staged() {
        if (!is_staged()) return;
        tokens_.clear();
        has_dflash2_ = false;
    }

    void clear(std::vector<int32_t>& free_pages) {
        free_pages.insert(free_pages.end(), parked_pages_.begin(), parked_pages_.end());
        parked_pages_.clear();
        tokens_.clear();
        has_dflash2_ = false;
        reset_last_hit();
    }

    bool ensure_free_pages_for(int add_pages, std::vector<int32_t>& free_pages) {
        if (add_pages <= 0) return true;
        if (static_cast<int>(free_pages.size()) >= add_pages) return true;
        if (static_cast<int>(free_pages.size()) + reclaimable_pages() < add_pages) return false;
        ++evictions_;
        clear(free_pages);
        return true;
    }

    bool matches_strict_prefix(const int32_t* tokens, int n, bool require_dflash2) const {
        return is_ready() && tokens && pos() < n && (!require_dflash2 || has_dflash2_) &&
               std::equal(tokens_.begin(), tokens_.end(), tokens);
    }

    template <class Slot>
    QwenPrefillPlan prepare_prefill(Slot& slot, const int32_t* tokens, int n, bool eligible,
                                    bool dflash2_loaded, int df2_window, int max_chunk,
                                    std::vector<int32_t>& free_pages) {
        last_hit_tokens_ = 0;
        QwenPrefillPlan plan{};
        if (!enabled_ || !eligible || slot.pos != 0 || !slot.pages.empty()) {
            plan.tap_cutoff = compute_qwen_tap_cutoff(n, 0, df2_window);
            return plan;
        }

        if (qwen_preserves_prefill_batch(pos(), n, max_chunk) && matches_strict_prefix(tokens, n, dflash2_loaded)) {
            slot.pages.swap(parked_pages_);
            slot.history = tokens_;
            slot.pos = pos();
            plan.restore_tokens = last_hit_tokens_ = pos();
        } else {
            if (is_ready()) ++evictions_;
            clear(free_pages);
        }
        plan.save_cut = choose_qwen_checkpoint_cut(n, max_chunk);
        plan.tap_cutoff = compute_qwen_tap_cutoff(n, plan.save_cut, df2_window);
        return plan;
    }

    void mark_staged(const int32_t* tokens, int cut_len, bool has_dflash2) {
        if (!enabled_ || is_ready()) return;
        if (!tokens || cut_len <= 0 || (cut_len % kQwenPrefixPageSize) != 0) return;
        tokens_.assign(tokens, tokens + cut_len);
        has_dflash2_ = has_dflash2;
    }

    void release_slot_pages_on_free(
        int sid,
        int slot_pos,
        const std::vector<int32_t>& slot_history,
        std::vector<int32_t>& slot_pages,
        std::vector<int32_t>& free_pages
    ) {
        if (sid == 0 && is_staged()) {
            const size_t keep = tokens_.size() / kQwenPrefixPageSize;
            if (keep <= slot_pages.size() && slot_pos >= pos() && slot_history.size() >= tokens_.size() &&
                std::equal(tokens_.begin(), tokens_.end(), slot_history.begin())) {
                free_pages.insert(free_pages.end(), slot_pages.begin() + keep, slot_pages.end());
                slot_pages.resize(keep);
                parked_pages_.swap(slot_pages);
                return;
            }
            discard_staged();
        }
        free_pages.insert(free_pages.end(), slot_pages.begin(), slot_pages.end());
        slot_pages.clear();
    }

private:
    bool                 enabled_         = false;
    uint64_t             evictions_       = 0;
    bool                 has_dflash2_     = false;
    int                  last_hit_tokens_ = 0;
    std::vector<int32_t> tokens_;
    std::vector<int32_t> parked_pages_;
};

}
