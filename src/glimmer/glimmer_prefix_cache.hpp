#pragma once

#include "glimmer_config.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace glimmer {

struct GlimmerSlot {
    bool active     = false;
    bool has_images = false;
    bool df2_valid  = false;
    int  pos        = 0;
    std::vector<int32_t> pages;
    std::vector<int32_t> history;
};

inline void trim_after_turn_end(std::vector<int32_t>& emitted) {
    auto end = std::find_if(emitted.begin(), emitted.end(), [](int32_t tok) {
        return tok == GlimmerConfig::kEotId || tok == GlimmerConfig::kEosId;
    });
    if (end != emitted.end()) emitted.erase(end + 1, emitted.end());
}

struct PrefillCheckpoints {
    int sys_checkpoint  = -1;
    int turn_checkpoint = -1;
};

inline PrefillCheckpoints plan_prefill_checkpoints(
    const int32_t* toks,
    int n,
    int start_pos,
    int start_off,
    bool prefix_cache_enabled,
    bool turn_cache_enabled,
    bool has_images,
    int chunk_max = 512,
    int min_tokens = 64,
    int32_t eot_id = GlimmerConfig::kEotId
) {
    PrefillCheckpoints cp{};
    if (!prefix_cache_enabled || has_images || !toks || n <= 0 || chunk_max <= 0) {
        return cp;
    }
    const int base_pos = start_pos - start_off;
    if (base_pos + n <= min_tokens) {
        return cp;
    }

    if (start_pos == 0 && start_off == 0) {
        for (int i = min_tokens - 1; i < n - 1; ++i) {
            if (toks[i] == eot_id) {
                cp.sys_checkpoint = i + 1;
                break;
            }
        }
    }

    if (!turn_cache_enabled) {
        return cp;
    }

    const int base_off = (cp.sys_checkpoint > 0) ? cp.sys_checkpoint : start_off;
    int last_eot_end = -1;
    for (int i = n - 1; i >= base_off; --i) {
        if (toks[i] == eot_id) {
            last_eot_end = i + 1;
            break;
        }
    }
    if (last_eot_end <= base_off) {
        return cp;
    }

    const int limit_off = std::min(last_eot_end, n - 1);
    if (limit_off <= base_off) {
        return cp;
    }

    const int steps = (limit_off - base_off) / chunk_max;
    if (steps <= 0) {
        return cp;
    }

    const int turn_off = base_off + steps * chunk_max;
    const int turn_pos = base_pos + turn_off;
    if (turn_pos >= min_tokens && turn_off < n) {
        cp.turn_checkpoint = turn_pos;
    }
    return cp;
}

struct PrefixEntryMeta {
    bool valid      = false;
    bool has_df2    = false;
    int  win_len    = 0;
    uint64_t last_used = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> global_pages;
};

struct RestorePlan {
    bool    hit            = false;
    int     entry_idx      = -1;
    int     hit_tokens     = 0;
    int     win_len        = 0;
    int     rem_tokens     = 0;
    int32_t src_partial_pg = -1;
    int32_t dst_cow_pg     = -1;
    bool    restore_df2    = false;
};

enum class SnapshotPoint { DuringPrefill, OnRelease };

enum class SaveAction {
    Skip,
    RefreshOnly,
    ReplaceEntry,
};

struct SavePlan {
    SaveAction action      = SaveAction::Skip;
    int        entry_idx   = -1;
    int        seq_len     = 0;
    int        need_pages  = 0;
    int        rem_tokens  = 0;
    bool       want_df2    = false;
    bool       need_cow_pg = false;
};

struct GlimmerCacheConfig {
    int max_slots;
    int max_pages;
    int max_entries;
    bool turn_cache = false;
    bool prefix_cache = true;
};

class GlimmerCachePool {
public:
    static constexpr int kMinCacheTokens = 64;

    void init(GlimmerCacheConfig config) {
        max_slots_ = std::max(1, config.max_slots);
        max_pages_ = std::max(1, config.max_pages);
        max_prefix_entries_ = config.prefix_cache ? std::max(0, config.max_entries) : 0;
        prefix_cache_enabled_ = max_prefix_entries_ > 0;
        turn_cache_enabled_ = prefix_cache_enabled_ && config.turn_cache;

        free_pages_.resize(size_t(max_pages_));
        for (int i = 0; i < max_pages_; ++i) {
            free_pages_[size_t(i)] = max_pages_ - 1 - i;
        }
        page_refcnt_.assign(size_t(max_pages_), 0);
        page_active_cnt_.assign(size_t(max_pages_), 0);
        entries_.assign(size_t(max_prefix_entries_), PrefixEntryMeta{});
        evictions_ = 0;
        prefix_lru_clock_       = 0;
        last_prefix_hit_tokens_ = 0;
        prefix_cache_hits_      = 0;
        prefix_cache_tokens_    = 0;
    }

    int  max_slots() const { return max_slots_; }
    int  max_pages() const { return max_pages_; }
    int  max_prefix_entries() const { return max_prefix_entries_; }
    bool prefix_cache_enabled() const { return prefix_cache_enabled_; }
    bool turn_cache_enabled() const { return turn_cache_enabled_; }
    int  last_prefix_hit_tokens() const { return last_prefix_hit_tokens_; }
    uint64_t evictions() const { return evictions_; }
    uint64_t prefix_cache_hits() const { return prefix_cache_hits_; }
    uint64_t prefix_cache_tokens() const { return prefix_cache_tokens_; }

    int immediate_free_pages() const { return int(free_pages_.size()); }
    int32_t page_refcnt(int32_t pg) const { return page_refcnt_[size_t(pg)]; }
    int32_t page_active_cnt(int32_t pg) const { return page_active_cnt_[size_t(pg)]; }
    const std::vector<PrefixEntryMeta>& entries() const { return entries_; }

    int free_kv_pages() const {
        return count_obtainable_pages(nullptr);
    }

    void clear_prefix_cache() {
        for (auto& e : entries_) {
            if (!e.valid) continue;
            invalidate_entry(e);
        }
    }

    int alloc_slot(std::vector<GlimmerSlot>& slots, bool df2_loaded) const {
        const int lim = std::min(max_slots_, int(slots.size()));
        for (int i = 0; i < lim; ++i) {
            auto& sl = slots[size_t(i)];
            if (!sl.active) {
                sl.active     = true;
                sl.has_images = false;
                sl.df2_valid  = (i == 0 && df2_loaded);
                sl.pos        = 0;
                sl.pages.clear();
                sl.history.clear();
                return i;
            }
        }
        return -1;
    }

    void discard_slot(int sid, std::vector<GlimmerSlot>& slots) {
        if (sid < 0 || sid >= int(slots.size())) return;
        auto& sl = slots[size_t(sid)];
        for (int32_t pg : sl.pages) {
            if (pg >= 0 && pg < max_pages_ && page_active_cnt_[size_t(pg)] > 0) {
                page_active_cnt_[size_t(pg)]--;
            }
            release_page(pg);
        }
        sl.pages.clear();
        sl.history.clear();
        sl.pos        = 0;
        sl.has_images = false;
        sl.df2_valid  = false;
        sl.active     = false;
    }

    void on_dflash2_changed(std::vector<GlimmerSlot>& slots, bool loaded) {
        for (size_t i = 0; i < slots.size(); ++i) {
            slots[i].df2_valid = (loaded && i == 0 && slots[i].active && slots[i].pos == 0);
        }
        for (auto& e : entries_) {
            e.has_df2 = false;
        }
    }

    int count_obtainable_pages(const PrefixEntryMeta* protected_entry) const {
        int obtainable = int(free_pages_.size());
        if (!protected_entry) {
            for (int pg = 0; pg < max_pages_; ++pg) {
                if (page_refcnt_[size_t(pg)] > 0 && page_active_cnt_[size_t(pg)] == 0) {
                    ++obtainable;
                }
            }
            return obtainable;
        }

        std::vector<uint8_t> pinned = build_pinned_mask(protected_entry);
        for (int pg = 0; pg < max_pages_; ++pg) {
            if (page_refcnt_[size_t(pg)] > 0 && !pinned[size_t(pg)]) {
                ++obtainable;
            }
        }
        return obtainable;
    }

    bool can_alloc_pages(int need_pages, const PrefixEntryMeta* protected_entry = nullptr) const {
        if (need_pages <= 0) return true;
        if (int(free_pages_.size()) >= need_pages) return true;
        return count_obtainable_pages(protected_entry) >= need_pages;
    }

    bool ensure_slot_pages(int sid, std::vector<GlimmerSlot>& slots, int needed_tokens) {
        if (sid < 0 || sid >= int(slots.size()) || !slots[size_t(sid)].active) return false;
        auto& sl = slots[size_t(sid)];
        const int need_pages = (needed_tokens + GlimmerConfig::kKvPageSize - 1) / GlimmerConfig::kKvPageSize;
        if (need_pages <= int(sl.pages.size())) return true;
        const int to_add = need_pages - int(sl.pages.size());
        if (!can_alloc_pages(to_add)) {
            return false;
        }

        std::vector<int32_t> newly_alloc;
        newly_alloc.reserve(size_t(to_add));
        for (int i = 0; i < to_add; ++i) {
            int32_t pg = alloc_one_page();
            if (pg < 0) {
                for (int32_t rp : newly_alloc) {
                    page_active_cnt_[size_t(rp)]--;
                    release_page(rp);
                }
                return false;
            }
            page_active_cnt_[size_t(pg)]++;
            newly_alloc.push_back(pg);
        }
        for (int32_t pg : newly_alloc) {
            sl.pages.push_back(pg);
        }
        return true;
    }

    RestorePlan prepare_restore_prefix(
        int sid,
        std::vector<GlimmerSlot>& slots,
        const int32_t* toks,
        int n,
        bool has_images,
        bool need_df2
    ) {
        last_prefix_hit_tokens_ = 0;
        if (!prefix_cache_enabled_ || has_images || !toks || n <= kMinCacheTokens) return {};
        if (sid < 0 || sid >= int(slots.size())) return {};
        auto& sl = slots[size_t(sid)];
        if (!sl.active || sl.pos != 0 || !sl.pages.empty() || sl.has_images) return {};

        int best_idx = -1;
        int best_len = 0;
        for (int i = 0; i < int(entries_.size()); ++i) {
            const auto& e = entries_[size_t(i)];
            if (!e.valid) continue;
            if (need_df2 && !e.has_df2) continue;
            const int L = int(e.tokens.size());
            if (L <= best_len || L >= n) continue;
            if (std::memcmp(e.tokens.data(), toks, size_t(L) * sizeof(int32_t)) == 0) {
                best_len = L;
                best_idx = i;
            }
        }
        if (best_idx < 0) return {};

        const int L          = best_len;
        const int n_full     = L / GlimmerConfig::kKvPageSize;
        const int rem        = L % GlimmerConfig::kKvPageSize;
        auto& e = entries_[size_t(best_idx)];
        if (!has_capacity_for_restore(e, n, n_full)) return {};

        int32_t cow_pg = -1;
        int32_t src_partial_pg = -1;
        if (rem > 0) {
            src_partial_pg = e.global_pages[size_t(n_full)];
            cow_pg = alloc_one_page(&e);
            if (cow_pg < 0) return {};
        }

        sl.pages.reserve(size_t(n_full + (rem > 0 ? 1 : 0)));
        for (int p = 0; p < n_full; ++p) {
            const int32_t pg = e.global_pages[size_t(p)];
            sl.pages.push_back(pg);
            page_refcnt_[size_t(pg)]++;
            page_active_cnt_[size_t(pg)]++;
        }
        if (rem > 0) {
            sl.pages.push_back(cow_pg);
            page_active_cnt_[size_t(cow_pg)]++;
        }

        sl.pos       = L;
        sl.history.assign(toks, toks + L);
        sl.df2_valid = need_df2;

        e.last_used = ++prefix_lru_clock_;
        last_prefix_hit_tokens_ = L;
        prefix_cache_hits_++;
        prefix_cache_tokens_ += uint64_t(L);

        RestorePlan plan{};
        plan.hit            = true;
        plan.entry_idx      = best_idx;
        plan.hit_tokens     = L;
        plan.win_len        = e.win_len;
        plan.rem_tokens     = rem;
        plan.src_partial_pg = src_partial_pg;
        plan.dst_cow_pg     = cow_pg;
        plan.restore_df2    = need_df2;
        return plan;
    }

    SavePlan plan_save_snapshot(
        int sid,
        const std::vector<GlimmerSlot>& slots,
        SnapshotPoint point,
        bool df2_loaded
    ) const {
        if (!prefix_cache_enabled_) return {};
        if (sid < 0 || sid >= int(slots.size())) return {};
        const auto& sl = slots[size_t(sid)];
        const int L = sl.pos;
        if (!sl.active || sl.has_images || L < kMinCacheTokens || int(sl.history.size()) != L) return {};
        const int need_pages = (L + GlimmerConfig::kKvPageSize - 1) / GlimmerConfig::kKvPageSize;
        if (int(sl.pages.size()) < need_pages) return {};

        const bool want_df2 = (sid == 0 && sl.df2_valid && df2_loaded);

        int target_idx = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < int(entries_.size()); ++i) {
            const auto& e = entries_[size_t(i)];
            if (e.valid && e.tokens == sl.history) {
                if (!want_df2 || e.has_df2) return {SaveAction::RefreshOnly, i};
                target_idx = i;
                break;
            }
            if (!e.valid || e.last_used < oldest) {
                target_idx = i;
                oldest = e.valid ? e.last_used : 0;
            }
        }
        if (target_idx < 0) return {};

        const int rem = L % GlimmerConfig::kKvPageSize;
        const bool need_cow = (point == SnapshotPoint::DuringPrefill && rem > 0);
        if (need_cow && !can_alloc_pages(1)) {
            return {};
        }

        SavePlan plan{};
        plan.action      = SaveAction::ReplaceEntry;
        plan.entry_idx   = target_idx;
        plan.seq_len     = L;
        plan.need_pages  = need_pages;
        plan.rem_tokens  = rem;
        plan.want_df2    = want_df2;
        plan.need_cow_pg = need_cow;
        return plan;
    }

    void touch_entry(int entry_idx) {
        if (entry_idx < 0 || entry_idx >= int(entries_.size())) return;
        if (entries_[size_t(entry_idx)].valid) {
            entries_[size_t(entry_idx)].last_used = ++prefix_lru_clock_;
        }
    }

    bool commit_save_snapshot(
        int sid,
        const std::vector<GlimmerSlot>& slots,
        const SavePlan& plan,
        bool saved_df2,
        int32_t& out_src_tail_pg,
        int32_t& out_cow_tail_pg
    ) {
        out_src_tail_pg = -1;
        out_cow_tail_pg = -1;
        if (plan.action != SaveAction::ReplaceEntry) return false;
        if (plan.entry_idx < 0 || plan.entry_idx >= int(entries_.size())) return false;
        if (sid < 0 || sid >= int(slots.size())) return false;
        const auto& sl = slots[size_t(sid)];
        if (sl.has_images || sl.pos != plan.seq_len || int(sl.history.size()) != plan.seq_len) return false;
        if (int(sl.pages.size()) < plan.need_pages) return false;

        if (plan.need_cow_pg && !can_alloc_pages(1)) {
            return false;
        }

        auto& e = entries_[size_t(plan.entry_idx)];
        if (e.valid && plan.want_df2 && !saved_df2) return false;
        if (e.valid) {
            if (e.tokens != sl.history) ++evictions_;
            invalidate_entry(e);
        }

        int32_t cow_tail_pg = -1;
        if (plan.need_cow_pg) {
            cow_tail_pg = alloc_one_page();
            if (cow_tail_pg < 0) return false;
            out_src_tail_pg = sl.pages[size_t(plan.need_pages - 1)];
            out_cow_tail_pg = cow_tail_pg;
        }

        e.global_pages.resize(size_t(plan.need_pages));
        for (int p = 0; p < plan.need_pages; ++p) {
            if (p == plan.need_pages - 1 && cow_tail_pg >= 0) {
                e.global_pages[size_t(p)] = cow_tail_pg;
            } else {
                const int32_t pg = sl.pages[size_t(p)];
                e.global_pages[size_t(p)] = pg;
                page_refcnt_[size_t(pg)]++;
            }
        }

        e.tokens.assign(sl.history.begin(), sl.history.end());
        e.win_len   = std::min(plan.seq_len, GlimmerConfig::kSlidingWindow);
        e.has_df2   = saved_df2;
        e.last_used = ++prefix_lru_clock_;
        e.valid     = true;
        return true;
    }

private:
    bool has_capacity_for_restore(const PrefixEntryMeta& entry, int tokens, int full_pages) const {
        const int need = (tokens + GlimmerConfig::kKvPageSize - 1) / GlimmerConfig::kKvPageSize;
        int available = free_kv_pages();
        for (int p = 0; p < full_pages; ++p) {
            if (page_active_cnt_[size_t(entry.global_pages[size_t(p)])] > 0) ++available;
        }
        return available >= need;
    }

    void release_page(int32_t pg) {
        if (pg < 0 || pg >= max_pages_) return;
        int32_t& rc = page_refcnt_[size_t(pg)];
        if (rc > 0) --rc;
        if (rc == 0) free_pages_.push_back(pg);
    }

    void invalidate_entry(PrefixEntryMeta& e) {
        for (int32_t pg : e.global_pages) release_page(pg);
        e.global_pages.clear();
        e.tokens.clear();
        e.win_len   = 0;
        e.has_df2   = false;
        e.last_used = 0;
        e.valid     = false;
    }

    std::vector<uint8_t> build_pinned_mask(const PrefixEntryMeta* protected_entry) const {
        std::vector<uint8_t> pinned(size_t(max_pages_), 0);
        for (int pg = 0; pg < max_pages_; ++pg) {
            if (page_active_cnt_[size_t(pg)] > 0) pinned[size_t(pg)] = 1;
        }
        if (protected_entry) {
            for (int32_t pg : protected_entry->global_pages) {
                if (pg >= 0 && pg < max_pages_) pinned[size_t(pg)] = 1;
            }
        }
        return pinned;
    }

    bool evict_one_prefix_entry(const PrefixEntryMeta* protected_entry) {
        const std::vector<uint8_t> pinned = build_pinned_mask(protected_entry);
        int best_immediate = -1;
        uint64_t best_imm_ts = UINT64_MAX;
        int best_useful = -1;
        uint64_t best_use_ts = UINT64_MAX;

        for (int i = 0; i < int(entries_.size()); ++i) {
            const auto& e = entries_[size_t(i)];
            if (!e.valid || &e == protected_entry) continue;

            bool frees_now = false;
            bool has_unpinned = false;
            for (int32_t pg : e.global_pages) {
                if (pg < 0 || pg >= max_pages_ || pinned[size_t(pg)]) continue;
                has_unpinned = true;
                if (page_refcnt_[size_t(pg)] == 1) {
                    frees_now = true;
                    break;
                }
            }
            if (!has_unpinned) continue;

            if (frees_now && e.last_used < best_imm_ts) {
                best_imm_ts = e.last_used;
                best_immediate = i;
            }
            if (e.last_used < best_use_ts) {
                best_use_ts = e.last_used;
                best_useful = i;
            }
        }

        const int victim = (best_immediate >= 0) ? best_immediate : best_useful;
        if (victim < 0) return false;
        ++evictions_;
        invalidate_entry(entries_[size_t(victim)]);
        return true;
    }

    int32_t alloc_one_page(const PrefixEntryMeta* protected_entry = nullptr) {
        if (free_pages_.empty()) {
            if (!can_alloc_pages(1, protected_entry)) return -1;
            while (free_pages_.empty()) {
                if (!evict_one_prefix_entry(protected_entry)) return -1;
            }
        }
        const int32_t pg = free_pages_.back();
        free_pages_.pop_back();
        page_refcnt_[size_t(pg)] = 1;
        return pg;
    }

    uint64_t evictions_ = 0;
    int  max_slots_            = 8;
    int  max_pages_            = 512;
    bool prefix_cache_enabled_ = true;
    bool turn_cache_enabled_   = false;
    int  max_prefix_entries_   = 0;

    std::vector<int32_t> free_pages_;
    std::vector<int32_t> page_refcnt_;
    std::vector<int32_t> page_active_cnt_;

    uint64_t prefix_lru_clock_       = 0;
    int      last_prefix_hit_tokens_ = 0;
    uint64_t prefix_cache_hits_      = 0;
    uint64_t prefix_cache_tokens_    = 0;
    std::vector<PrefixEntryMeta> entries_;
};

}
