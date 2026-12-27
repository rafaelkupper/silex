#include "glimmer/glimmer_prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace glimmer;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_EQ(a, b)                                                                           \
    do {                                                                                         \
        auto _va = (a);                                                                          \
        auto _vb = (b);                                                                          \
        if (_va != _vb) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%lld) != %s (%lld)\n",                       \
                         __FILE__, __LINE__, #a, static_cast<long long>(_va),                    \
                         #b, static_cast<long long>(_vb));                                       \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

class MockGlimmerCacheHarness {
public:
    static constexpr int kChunkMax = 512;
    static constexpr int kPageSize = GlimmerConfig::kKvPageSize;
    static constexpr int kDf2Ring  = GlimmerConfig::kDf2Window;

    bool df2_loaded       = true;
    bool fail_local_alloc = false;
    bool fail_df2_alloc   = false;
    int  prefill_chunks_executed = 0;

    GlimmerCachePool pool;
    std::vector<GlimmerSlot> slots;
    std::vector<std::array<int32_t, kPageSize>> page_data;
    std::vector<bool> local_buf_alloc;
    std::vector<bool> df2_buf_alloc;
    std::vector<std::vector<int32_t>> df2_snaps;
    std::vector<int32_t> df2_ring;

    void init(GlimmerCacheConfig config, bool with_df2 = true) {
        df2_loaded = with_df2;
        fail_local_alloc = false;
        fail_df2_alloc = false;
        prefill_chunks_executed = 0;
        pool.init(config);
        slots.assign(size_t(config.max_slots), GlimmerSlot{});
        page_data.assign(size_t(config.max_pages), {});
        for (auto& pg : page_data) pg.fill(-1);
        local_buf_alloc.assign(size_t(pool.max_prefix_entries()), false);
        df2_buf_alloc.assign(size_t(pool.max_prefix_entries()), false);
        df2_snaps.assign(size_t(pool.max_prefix_entries()), std::vector<int32_t>(size_t(kDf2Ring), -1));
        df2_ring.assign(size_t(kDf2Ring), -1);
        assert_invariants();
    }

    int alloc_slot() {
        int sid = pool.alloc_slot(slots, df2_loaded);
        assert_invariants();
        return sid;
    }

    void discard_slot(int sid) {
        pool.discard_slot(sid, slots);
        assert_invariants();
    }

    void free_slot(int sid) {
        if (sid >= 0 && sid < int(slots.size())) {
            const auto& sl = slots[size_t(sid)];
            if (sl.active && sl.pos >= GlimmerCachePool::kMinCacheTokens && !sl.has_images) {
                save_snapshot(sid, SnapshotPoint::OnRelease);
            }
        }
        pool.discard_slot(sid, slots);
        assert_invariants();
    }

    void save_snapshot(int sid, SnapshotPoint point) {
        const SavePlan plan = pool.plan_save_snapshot(sid, slots, point, df2_loaded);
        if (plan.action == SaveAction::Skip) {
            assert_invariants();
            return;
        }
        if (plan.action == SaveAction::RefreshOnly) {
            pool.touch_entry(plan.entry_idx);
            assert_invariants();
            return;
        }
        if (!local_buf_alloc[size_t(plan.entry_idx)]) {
            if (fail_local_alloc) {
                assert_invariants();
                return;
            }
            local_buf_alloc[size_t(plan.entry_idx)] = true;
        }
        bool saved_df2 = false;
        if (plan.want_df2) {
            if (!df2_buf_alloc[size_t(plan.entry_idx)]) {
                if (!fail_df2_alloc) df2_buf_alloc[size_t(plan.entry_idx)] = true;
            }
            saved_df2 = df2_buf_alloc[size_t(plan.entry_idx)];
        }

        int32_t src_pg = -1, cow_pg = -1;
        if (!pool.commit_save_snapshot(sid, slots, plan, saved_df2, src_pg, cow_pg)) {
            assert_invariants();
            return;
        }
        if (cow_pg >= 0) {
            for (int t = 0; t < plan.rem_tokens; ++t) {
                page_data[size_t(cow_pg)][size_t(t)] = page_data[size_t(src_pg)][size_t(t)];
            }
            for (int t = plan.rem_tokens; t < kPageSize; ++t) {
                page_data[size_t(cow_pg)][size_t(t)] = -999;
            }
        }
        if (saved_df2) {
            save_df2_ring(plan.entry_idx, plan.seq_len);
        }
        assert_invariants();
    }

    bool prefill(int sid, const std::vector<int32_t>& toks, bool has_images = false) {
        auto& sl = slots[size_t(sid)];
        if (has_images) sl.has_images = true;
        const int n = int(toks.size());
        int off = 0;

        if (sl.pos == 0) {
            const bool need_df2 = (sid == 0 && df2_loaded);
            const RestorePlan rp = pool.prepare_restore_prefix(
                sid, slots, toks.data(), n, has_images, need_df2);
            if (rp.hit) {
                if (rp.rem_tokens > 0) {
                    for (int t = 0; t < rp.rem_tokens; ++t) {
                        page_data[size_t(rp.dst_cow_pg)][size_t(t)] =
                            page_data[size_t(rp.src_partial_pg)][size_t(t)];
                    }
                    for (int t = rp.rem_tokens; t < kPageSize; ++t) {
                        page_data[size_t(rp.dst_cow_pg)][size_t(t)] = -888;
                    }
                }
                if (rp.restore_df2) {
                    restore_df2_ring(rp.entry_idx, rp.hit_tokens);
                    verify_df2_ring(toks.data(), rp.hit_tokens);
                }
                verify_slot_kv(sid);
                off = rp.hit_tokens;
            } else if (sid == 0) {
                if (df2_loaded) std::fill(df2_ring.begin(), df2_ring.end(), -1);
                sl.df2_valid = df2_loaded;
            }
        }

        if (!pool.ensure_slot_pages(sid, slots, sl.pos + (n - off))) {
            assert_invariants();
            return false;
        }

        const PrefillCheckpoints cp = plan_prefill_checkpoints(
            toks.data(), n, sl.pos, off,
            pool.prefix_cache_enabled(), pool.turn_cache_enabled(),
            sl.has_images, kChunkMax);
        int sys_checkpoint  = cp.sys_checkpoint;
        int turn_checkpoint = cp.turn_checkpoint;

        prefill_chunks_executed = 0;
        while (off < n) {
            int chunk = std::min(kChunkMax, n - off);
            if (sys_checkpoint > off && off + chunk > sys_checkpoint) {
                chunk = sys_checkpoint - off;
            }
            for (int i = 0; i < chunk; ++i) {
                const int pos = sl.pos + i;
                const int32_t tok = toks[size_t(off + i)];
                const int32_t pg = sl.pages[size_t(pos / kPageSize)];
                page_data[size_t(pg)][size_t(pos % kPageSize)] = tok;
                if (sid == 0 && sl.df2_valid && df2_loaded) {
                    df2_ring[size_t(pos % kDf2Ring)] = tok;
                }
                sl.history.push_back(tok);
            }
            sl.pos += chunk;
            off += chunk;
            ++prefill_chunks_executed;

            if (sys_checkpoint > 0 && sl.pos == sys_checkpoint) {
                save_snapshot(sid, SnapshotPoint::DuringPrefill);
                sys_checkpoint = -1;
            }
            if (turn_checkpoint > 0 && sl.pos == turn_checkpoint) {
                save_snapshot(sid, SnapshotPoint::DuringPrefill);
                turn_checkpoint = -1;
            }
        }
        CHECK_EQ(sys_checkpoint, -1);
        CHECK_EQ(turn_checkpoint, -1);
        verify_slot_kv(sid);
        if (sid == 0 && sl.df2_valid && df2_loaded) {
            verify_df2_ring(sl.history.data(), sl.pos);
        }
        assert_invariants();
        return true;
    }

    bool step_single(int sid, int32_t tok) {
        auto& sl = slots[size_t(sid)];
        if (!pool.ensure_slot_pages(sid, slots, sl.pos + 1)) {
            assert_invariants();
            return false;
        }
        const int32_t pg = sl.pages[size_t(sl.pos / kPageSize)];
        page_data[size_t(pg)][size_t(sl.pos % kPageSize)] = tok;
        if (sid == 0 && sl.df2_valid && df2_loaded) {
            df2_ring[size_t(sl.pos % kDf2Ring)] = tok;
        }
        sl.pos += 1;
        sl.history.push_back(tok);
        verify_slot_kv(sid);
        assert_invariants();
        return true;
    }

    bool step_ragged(const std::vector<int>& sids, const std::vector<int32_t>& toks) {
        const int B = int(sids.size());
        if (B == 0) return true;
        if (B == 1) return step_single(sids[0], toks[0]);
        for (int i = 0; i < B; ++i) {
            auto& sl = slots[size_t(sids[size_t(i)])];
            if (!pool.ensure_slot_pages(sids[size_t(i)], slots, sl.pos + 1)) {
                assert_invariants();
                return false;
            }
        }
        for (int i = 0; i < B; ++i) {
            const int sid = sids[size_t(i)];
            auto& sl = slots[size_t(sid)];
            const int32_t pg = sl.pages[size_t(sl.pos / kPageSize)];
            page_data[size_t(pg)][size_t(sl.pos % kPageSize)] = toks[size_t(i)];
            sl.pos += 1;
            sl.history.push_back(toks[size_t(i)]);
            sl.df2_valid = false;
            verify_slot_kv(sid);
        }
        assert_invariants();
        return true;
    }

    int valid_entry_count() const {
        int c = 0;
        for (const auto& e : pool.entries()) {
            if (e.valid) ++c;
        }
        return c;
    }

    const PrefixEntryMeta* find_entry_by_len(int len) const {
        for (const auto& e : pool.entries()) {
            if (e.valid && int(e.tokens.size()) == len) return &e;
        }
        return nullptr;
    }

    void verify_slot_kv(int sid) const {
        const auto& sl = slots[size_t(sid)];
        CHECK_EQ(int(sl.history.size()), sl.pos);
        for (int p = 0; p < sl.pos; ++p) {
            const int32_t pg = sl.pages[size_t(p / kPageSize)];
            CHECK_EQ(page_data[size_t(pg)][size_t(p % kPageSize)], sl.history[size_t(p)]);
        }
    }

    void verify_all_cached_kv() const {
        for (size_t idx = 0; idx < pool.entries().size(); ++idx) {
            const auto& e = pool.entries()[idx];
            if (!e.valid) continue;
            const int L = int(e.tokens.size());
            for (int p = 0; p < L; ++p) {
                const int32_t pg = e.global_pages[size_t(p / kPageSize)];
                CHECK_EQ(page_data[size_t(pg)][size_t(p % kPageSize)], e.tokens[size_t(p)]);
            }
            if (e.has_df2) {
                const int win = std::min(L, kDf2Ring);
                for (int p = L - win; p < L; ++p) {
                    CHECK_EQ(df2_snaps[idx][size_t(p % kDf2Ring)], e.tokens[size_t(p)]);
                }
            }
        }
    }

    void assert_invariants() const {
        const int mp = pool.max_pages();
        std::vector<int> exp_active(size_t(mp), 0);
        std::vector<int> exp_cache(size_t(mp), 0);

        for (const auto& sl : slots) {
            if (!sl.active) {
                CHECK(sl.pages.empty());
                CHECK(sl.history.empty());
                CHECK_EQ(sl.pos, 0);
                CHECK(!sl.df2_valid);
                continue;
            }
            std::vector<uint8_t> seen(size_t(mp), 0);
            for (int32_t pg : sl.pages) {
                CHECK(pg >= 0 && pg < mp);
                if (pg >= 0 && pg < mp) {
                    CHECK(!seen[size_t(pg)]);
                    seen[size_t(pg)] = 1;
                    exp_active[size_t(pg)]++;
                }
            }
        }

        int valid_entries = 0;
        for (const auto& e : pool.entries()) {
            if (!e.valid) {
                CHECK(e.global_pages.empty());
                CHECK(e.tokens.empty());
                CHECK(!e.has_df2);
                continue;
            }
            ++valid_entries;
            const int L = int(e.tokens.size());
            CHECK(L >= GlimmerCachePool::kMinCacheTokens);
            const int exp_pages = (L + kPageSize - 1) / kPageSize;
            CHECK_EQ(int(e.global_pages.size()), exp_pages);
            std::vector<uint8_t> seen(size_t(mp), 0);
            for (int32_t pg : e.global_pages) {
                CHECK(pg >= 0 && pg < mp);
                if (pg >= 0 && pg < mp) {
                    CHECK(!seen[size_t(pg)]);
                    seen[size_t(pg)] = 1;
                    exp_cache[size_t(pg)]++;
                }
            }
        }
        CHECK(valid_entries <= pool.max_prefix_entries());

        int nonzero_rc = 0;
        int exp_free_kv = 0;
        for (int pg = 0; pg < mp; ++pg) {
            const int exp_rc = exp_active[size_t(pg)] + exp_cache[size_t(pg)];
            CHECK_EQ(pool.page_active_cnt(pg), exp_active[size_t(pg)]);
            CHECK_EQ(pool.page_refcnt(pg), exp_rc);
            if (exp_rc > 0) ++nonzero_rc;
            if (exp_active[size_t(pg)] == 0) ++exp_free_kv;
        }
        CHECK_EQ(pool.immediate_free_pages() + nonzero_rc, mp);
        CHECK_EQ(pool.free_kv_pages(), exp_free_kv);
    }

private:
    void save_df2_ring(int entry_idx, int seq_len) {
        const int win = std::min(seq_len, kDf2Ring);
        for (int p = seq_len - win; p < seq_len; ++p) {
            df2_snaps[size_t(entry_idx)][size_t(p % kDf2Ring)] = df2_ring[size_t(p % kDf2Ring)];
        }
    }

    void restore_df2_ring(int entry_idx, int seq_len) {
        const int win = std::min(seq_len, kDf2Ring);
        for (int p = seq_len - win; p < seq_len; ++p) {
            df2_ring[size_t(p % kDf2Ring)] = df2_snaps[size_t(entry_idx)][size_t(p % kDf2Ring)];
        }
    }

    void verify_df2_ring(const int32_t* toks, int seq_len) const {
        const int win = std::min(seq_len, kDf2Ring);
        for (int p = seq_len - win; p < seq_len; ++p) {
            CHECK_EQ(df2_ring[size_t(p % kDf2Ring)], toks[p]);
        }
    }
};

std::vector<int32_t> make_chat_prompt(int total_len, int sys_eot_end, int final_eot_end, int seed) {
    std::vector<int32_t> toks(static_cast<size_t>(total_len));
    toks[0] = GlimmerConfig::kBosId;
    for (int i = 1; i < total_len; ++i) {
        toks[size_t(i)] = 1000 + ((seed * 131 + i * 37) % 100000);
    }
    if (sys_eot_end > 0 && sys_eot_end <= total_len) {
        toks[size_t(sys_eot_end - 1)] = GlimmerConfig::kEotId;
    }
    if (final_eot_end > 0 && final_eot_end <= total_len) {
        toks[size_t(final_eot_end - 1)] = GlimmerConfig::kEotId;
    }
    return toks;
}

void test_speculative_turn_boundary() {
    for (auto stop : {GlimmerConfig::kEotId, GlimmerConfig::kEosId}) {
        for (int i = 0; i < 32; ++i) {
            std::vector<int32_t> emitted(32, 42);
            emitted[i] = stop;
            emitted.back() = stop;
            trim_after_turn_end(emitted);
            CHECK_EQ(emitted.size(), size_t(i + 1));
            CHECK_EQ(emitted.back(), stop);
            CHECK(std::all_of(emitted.begin(), emitted.end() - 1, [](int32_t t) { return t == 42; }));
        }
    }
    std::vector<int32_t> continuing{100, 101, 200007, 103}; // EOM can separate reasoning from the reply.
    trim_after_turn_end(continuing);
    CHECK_EQ(continuing.size(), 4u);
}

void test_cache_subordination() {
    GlimmerCachePool p;
    p.init({.max_slots = 4, .max_pages = 32, .max_entries = 8, .turn_cache = true, .prefix_cache = false});
    CHECK(!p.prefix_cache_enabled());
    CHECK(!p.turn_cache_enabled());
    CHECK_EQ(p.max_prefix_entries(), 0);
    p.init({.max_slots = 4, .max_pages = 32, .max_entries = 0, .turn_cache = true});
    CHECK(!p.prefix_cache_enabled());
    CHECK(!p.turn_cache_enabled());

    p.init({.max_slots = 4, .max_pages = 32, .max_entries = 4});
    CHECK(p.prefix_cache_enabled());
    CHECK(!p.turn_cache_enabled());
    p.init({.max_slots = 4, .max_pages = 32, .max_entries = 4, .turn_cache = true});
    CHECK(p.turn_cache_enabled());
}

void test_checkpoint_planner_cases() {
    {
        auto toks = make_chat_prompt(8192, 144, 8190, 1);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, 144);
        CHECK_EQ(cp.turn_checkpoint, 7824);

        auto cp_off = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, false, false, 512);
        CHECK_EQ(cp_off.sys_checkpoint, 144);
        CHECK_EQ(cp_off.turn_checkpoint, -1);

        auto cp_no_pfx = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, false, true, false, 512);
        CHECK_EQ(cp_no_pfx.sys_checkpoint, -1);
        CHECK_EQ(cp_no_pfx.turn_checkpoint, -1);

        auto cp_img = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, true, 512);
        CHECK_EQ(cp_img.sys_checkpoint, -1);
        CHECK_EQ(cp_img.turn_checkpoint, -1);
    }

    {
        auto toks = make_chat_prompt(8192, 2200, 8190, 2);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, 2200);
        CHECK_EQ(cp.turn_checkpoint, 2200 + 11 * 512);
    }

    {
        auto toks = make_chat_prompt(9244, 144, 9242, 3);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 7824, 7824, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, -1);
        CHECK_EQ(cp.turn_checkpoint, 8848);
    }

    {
        auto toks = make_chat_prompt(8300, 144, 8298, 4);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 7824, 7824, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, -1);
        CHECK_EQ(cp.turn_checkpoint, -1);
    }

    {
        auto toks = make_chat_prompt(7825, 144, 7824, 5);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, 144);
        CHECK_EQ(cp.turn_checkpoint, 7824);
    }

    {
        auto toks = make_chat_prompt(7824, 144, 7824, 6);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, 144);
        CHECK_EQ(cp.turn_checkpoint, 7312);
    }

    {
        auto toks = make_chat_prompt(2048, -1, -1, 7);
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, -1);
        CHECK_EQ(cp.turn_checkpoint, -1);
    }

    {
        auto toks = make_chat_prompt(8192, 144, 8190, 8);
        toks[1199] = GlimmerConfig::kEotId;
        toks[3499] = GlimmerConfig::kEotId;
        toks[6199] = GlimmerConfig::kEotId;
        auto cp = plan_prefill_checkpoints(toks.data(), int(toks.size()), 0, 0, true, true, false, 512);
        CHECK_EQ(cp.sys_checkpoint, 144);
        CHECK_EQ(cp.turn_checkpoint, 7824);
    }
}

void test_long_prompt_retry_changed_reply_and_full_hit() {
    MockGlimmerCacheHarness h;
    h.init({.max_slots = 4, .max_pages = 256, .max_entries = 4, .turn_cache = true});

    auto prompt1 = make_chat_prompt(8192, 144, 8190, 10);
    int sid = h.alloc_slot();
    CHECK_EQ(sid, 0);
    CHECK(h.prefill(sid, prompt1));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 0);
    CHECK_EQ(h.prefill_chunks_executed, 17);
    CHECK(h.find_entry_by_len(144) != nullptr);
    CHECK(h.find_entry_by_len(7824) != nullptr);
    CHECK(h.find_entry_by_len(144)->has_df2);
    CHECK(h.find_entry_by_len(7824)->has_df2);

    std::vector<int32_t> turn1_full = prompt1;
    for (int i = 0; i < 128; ++i) {
        int32_t gen_tok = 50000 + i;
        CHECK(h.step_single(sid, gen_tok));
        turn1_full.push_back(gen_tok);
    }
    h.free_slot(sid);
    CHECK_EQ(h.valid_entry_count(), 3);
    CHECK(h.find_entry_by_len(8320) != nullptr);
    CHECK(h.find_entry_by_len(8320)->has_df2);
    h.verify_all_cached_kv();

    sid = h.alloc_slot();
    CHECK(h.prefill(sid, prompt1));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 7824);
    CHECK_EQ(h.prefill_chunks_executed, 1);
    CHECK(h.slots[size_t(sid)].df2_valid);
    h.discard_slot(sid);

    std::vector<int32_t> turn2_changed(prompt1.begin(), prompt1.begin() + 8190);
    for (int i = 0; i < 60; ++i) turn2_changed.push_back(70000 + i);
    turn2_changed.push_back(GlimmerConfig::kEotId);
    for (int i = 0; i < 900; ++i) turn2_changed.push_back(80000 + i);
    turn2_changed.push_back(GlimmerConfig::kEotId);
    turn2_changed.push_back(200022);
    turn2_changed.push_back(1234);

    sid = h.alloc_slot();
    CHECK(h.prefill(sid, turn2_changed));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 7824);
    CHECK(h.slots[size_t(sid)].df2_valid);
    const int expected_turn2_cp = 7824 + ((int(turn2_changed.size()) - 2 - 7824) / 512) * 512;
    CHECK(h.find_entry_by_len(expected_turn2_cp) != nullptr);
    CHECK(h.find_entry_by_len(expected_turn2_cp)->has_df2);
    h.free_slot(sid);
    CHECK(h.valid_entry_count() <= 4);
    h.verify_all_cached_kv();

    std::vector<int32_t> turn2_exact = turn1_full;
    for (int i = 0; i < 40; ++i) turn2_exact.push_back(90000 + i);
    turn2_exact.push_back(GlimmerConfig::kEotId);
    turn2_exact.push_back(200022);
    sid = h.alloc_slot();
    CHECK(h.prefill(sid, turn2_exact));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 8320);
    CHECK(h.slots[size_t(sid)].df2_valid);
    h.free_slot(sid);
    CHECK(h.valid_entry_count() <= 4);
    h.verify_all_cached_kv();

    std::vector<int32_t> turn3_changed(turn2_changed.begin(), turn2_changed.end() - 2);
    for (int i = 0; i < 80; ++i) turn3_changed.push_back(95000 + i);
    turn3_changed.push_back(GlimmerConfig::kEotId);
    turn3_changed.push_back(200022);
    sid = h.alloc_slot();
    CHECK(h.prefill(sid, turn3_changed));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), expected_turn2_cp);
    h.discard_slot(sid);
    h.verify_all_cached_kv();

    MockGlimmerCacheHarness h_off;
    h_off.init({.max_slots = 4, .max_pages = 256, .max_entries = 4});
    sid = h_off.alloc_slot();
    CHECK(h_off.prefill(sid, prompt1));
    CHECK(h_off.find_entry_by_len(144) != nullptr);
    CHECK(h_off.find_entry_by_len(7824) == nullptr);
    for (int i = 0; i < 128; ++i) CHECK(h_off.step_single(sid, 50000 + i));
    h_off.free_slot(sid);
    sid = h_off.alloc_slot();
    CHECK(h_off.prefill(sid, turn2_changed));
    CHECK_EQ(h_off.pool.last_prefix_hit_tokens(), 144);
    h_off.discard_slot(sid);
    sid = h_off.alloc_slot();
    CHECK(h_off.prefill(sid, turn2_exact));
    CHECK_EQ(h_off.pool.last_prefix_hit_tokens(), 8320);
    h_off.free_slot(sid);
}

void test_discard_slot_and_no_image_policy() {
    MockGlimmerCacheHarness h;
    h.init({.max_slots = 4, .max_pages = 64, .max_entries = 4, .turn_cache = true});

    auto prompt = make_chat_prompt(1024, 144, 1020, 20);
    int sid = h.alloc_slot();
    CHECK(h.prefill(sid, prompt));
    CHECK(h.find_entry_by_len(144) != nullptr);
    CHECK(h.find_entry_by_len(656) != nullptr);
    for (int i = 0; i < 32; ++i) CHECK(h.step_single(sid, 40000 + i));
    h.discard_slot(sid);
    CHECK_EQ(h.pool.free_kv_pages(), 64);
    CHECK(h.find_entry_by_len(1056) == nullptr);
    CHECK(h.find_entry_by_len(144) != nullptr);
    CHECK(h.find_entry_by_len(656) != nullptr);
    h.discard_slot(sid);
    h.discard_slot(-1);
    h.discard_slot(99);

    h.pool.clear_prefix_cache();
    CHECK_EQ(h.valid_entry_count(), 0);
    auto img_prompt = make_chat_prompt(1024, 144, 1020, 21);
    img_prompt[200] = GlimmerConfig::kImageTokId;
    sid = h.alloc_slot();
    CHECK(h.prefill(sid, img_prompt, true));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 0);
    CHECK_EQ(h.valid_entry_count(), 0);
    h.free_slot(sid);
    CHECK_EQ(h.valid_entry_count(), 0);

    sid = h.alloc_slot();
    CHECK(h.prefill(sid, prompt, false));
    h.free_slot(sid);
    CHECK(h.valid_entry_count() >= 2);
    sid = h.alloc_slot();
    CHECK(h.prefill(sid, prompt, true));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 0);
    h.free_slot(sid);
    h.verify_all_cached_kv();
}

void test_self_eviction_and_preflight_safety() {
    {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 2, .max_pages = 8, .max_entries = 4});
        auto p1 = make_chat_prompt(1000, -1, -1, 30);
        int sid = h.alloc_slot();
        CHECK(h.prefill(sid, p1));
        h.free_slot(sid);
        CHECK_EQ(h.valid_entry_count(), 1);
        CHECK_EQ(h.pool.immediate_free_pages(), 0);
        CHECK_EQ(h.pool.free_kv_pages(), 8);

        std::vector<int32_t> p2 = p1;
        for (int i = 0; i < 20; ++i) p2.push_back(7700 + i);

        sid = h.alloc_slot();
        const RestorePlan rp = h.pool.prepare_restore_prefix(
            sid, h.slots, p2.data(), int(p2.size()), false, true);
        CHECK(!rp.hit);
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 0);
        CHECK_EQ(h.valid_entry_count(), 1);
        CHECK(h.find_entry_by_len(1000) != nullptr);
        h.verify_all_cached_kv();
        h.assert_invariants();

        CHECK(h.prefill(sid, p2));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 0);
        h.free_slot(sid);
        CHECK(h.find_entry_by_len(1020) != nullptr);
        h.verify_all_cached_kv();
    }

    {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 2, .max_pages = 10, .max_entries = 4});
        auto p_other = make_chat_prompt(200, -1, -1, 31);
        auto p_match = make_chat_prompt(1000, -1, -1, 32);
        int sid = h.alloc_slot();
        CHECK(h.prefill(sid, p_other));
        h.free_slot(sid);
        sid = h.alloc_slot();
        CHECK(h.prefill(sid, p_match));
        h.free_slot(sid);
        CHECK_EQ(h.valid_entry_count(), 2);
        CHECK_EQ(h.pool.immediate_free_pages(), 0);

        std::vector<int32_t> p2 = p_match;
        for (int i = 0; i < 20; ++i) p2.push_back(8800 + i);
        sid = h.alloc_slot();
        CHECK(h.prefill(sid, p2));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 1000);
        CHECK(h.find_entry_by_len(200) == nullptr);
        CHECK(h.find_entry_by_len(1000) != nullptr);
        h.verify_all_cached_kv();
        h.free_slot(sid);
    }

    {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 3, .max_pages = 11, .max_entries = 4}, false);
        auto p_pinned = make_chat_prompt(256, -1, -1, 33);
        auto p_match  = make_chat_prompt(1000, -1, -1, 34);

        int s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p_pinned));
        h.free_slot(s0);
        std::vector<int32_t> p_pin_ext = p_pinned;
        p_pin_ext.push_back(999);
        s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p_pin_ext));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 256);

        int s1 = h.alloc_slot();
        CHECK(h.prefill(s1, p_match));
        h.free_slot(s1);
        CHECK_EQ(h.pool.immediate_free_pages(), 0);
        CHECK_EQ(h.valid_entry_count(), 2);

        std::vector<int32_t> p_match_ext = p_match;
        for (int i = 0; i < 10; ++i) p_match_ext.push_back(5500 + i);
        int s2 = h.alloc_slot();
        const RestorePlan rp = h.pool.prepare_restore_prefix(
            s2, h.slots, p_match_ext.data(), int(p_match_ext.size()), false, false);
        CHECK(!rp.hit);
        CHECK_EQ(h.valid_entry_count(), 2);
        CHECK(h.find_entry_by_len(256) != nullptr);
        CHECK(h.find_entry_by_len(1000) != nullptr);

        CHECK(!h.pool.ensure_slot_pages(s2, h.slots, 9 * 128));
        CHECK_EQ(h.valid_entry_count(), 2);
        CHECK(h.find_entry_by_len(256) != nullptr);
        CHECK(h.find_entry_by_len(1000) != nullptr);

        std::vector<int32_t> p_huge = p_match;
        p_huge.resize(1152, 4242);
        const RestorePlan rp_huge = h.pool.prepare_restore_prefix(
            s2, h.slots, p_huge.data(), int(p_huge.size()), false, false);
        CHECK(!rp_huge.hit);
        CHECK_EQ(h.valid_entry_count(), 2);

        h.discard_slot(s2);
        h.discard_slot(s0);
        h.verify_all_cached_kv();
    }

    {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 3, .max_pages = 8, .max_entries = 4}, false);
        auto p_sys = make_chat_prompt(256, -1, -1, 40);
        int s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p_sys));
        h.free_slot(s0);

        std::vector<int32_t> p_long = p_sys;
        for (int i = 0; i < 256; ++i) p_long.push_back(6100 + i);
        s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p_long));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 256);
        h.free_slot(s0);

        auto p_act = make_chat_prompt(512, -1, -1, 41);
        int s1 = h.alloc_slot();
        CHECK(h.prefill(s1, p_act));
        CHECK_EQ(h.pool.immediate_free_pages(), 0);

        CHECK_EQ(h.pool.evictions(), 0ULL);
        CHECK(h.step_single(s1, 9999));
        CHECK_EQ(h.pool.evictions(), 1ULL);
        CHECK(h.find_entry_by_len(256) != nullptr);
        CHECK(h.find_entry_by_len(512) == nullptr);
        h.discard_slot(s1);
        h.verify_all_cached_kv();
    }

    {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 2, .max_pages = 4, .max_entries = 2});
        auto p0 = make_chat_prompt(128, -1, -1, 50);
        auto p1 = make_chat_prompt(128, -1, -1, 51);
        int s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p0));
        h.free_slot(s0);
        s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p1));
        h.free_slot(s0);
        CHECK_EQ(h.valid_entry_count(), 2);

        auto p0_ext = p0;
        p0_ext.resize(256, 7001);
        s0 = h.alloc_slot();
        CHECK(h.prefill(s0, p0_ext));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 128);

        auto p1_ext = p1;
        p1_ext.resize(200, 7002);
        int s1 = h.alloc_slot();
        CHECK(h.prefill(s1, p1_ext));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 128);
        CHECK_EQ(h.pool.free_kv_pages(), 0);

        h.save_snapshot(s1, SnapshotPoint::DuringPrefill);
        CHECK_EQ(h.valid_entry_count(), 2);
        CHECK(h.find_entry_by_len(128) != nullptr);

        h.discard_slot(s1);
        h.discard_slot(s0);

        MockGlimmerCacheHarness h2;
        h2.init({.max_slots = 2, .max_pages = 16, .max_entries = 2});
        s0 = h2.alloc_slot();
        CHECK(h2.prefill(s0, p0));
        h2.free_slot(s0);
        CHECK_EQ(h2.valid_entry_count(), 1);
        h2.fail_local_alloc = true;
        s0 = h2.alloc_slot();
        CHECK(h2.prefill(s0, p1));
        h2.free_slot(s0);
        CHECK_EQ(h2.valid_entry_count(), 1);
        h2.verify_all_cached_kv();
    }

    {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 2, .max_pages = 4, .max_entries = 4}, false);
        auto base = make_chat_prompt(256, -1, -1, 60);
        int s0 = h.alloc_slot();
        CHECK(h.prefill(s0, base));
        h.free_slot(s0);

        auto ext = base;
        ext.resize(384, 6060);
        s0 = h.alloc_slot();
        CHECK(h.prefill(s0, ext));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), 256);
        h.free_slot(s0);

        auto cold = make_chat_prompt(512, -1, -1, 61);
        s0 = h.alloc_slot();
        CHECK(h.prefill(s0, cold));
        CHECK_EQ(h.valid_entry_count(), 0);
        h.free_slot(s0);
        h.verify_all_cached_kv();
    }
}

void test_dflash2_ragged_invalidation_and_upgrade() {
    MockGlimmerCacheHarness h;
    h.init({.max_slots = 4, .max_pages = 64, .max_entries = 8, .turn_cache = true});

    auto p0 = make_chat_prompt(900, 144, 898, 70);
    int s0 = h.alloc_slot();
    CHECK_EQ(s0, 0);
    CHECK(h.prefill(s0, p0));
    CHECK(h.slots[0].df2_valid);
    CHECK(h.find_entry_by_len(144) != nullptr && h.find_entry_by_len(144)->has_df2);
    CHECK(h.find_entry_by_len(656) != nullptr && h.find_entry_by_len(656)->has_df2);

    CHECK(h.step_ragged({0}, {30001}));
    CHECK(h.slots[0].df2_valid);

    auto p1 = make_chat_prompt(300, 144, 298, 71);
    int s1 = h.alloc_slot();
    CHECK_EQ(s1, 1);
    CHECK(h.prefill(s1, p1));
    CHECK(!h.slots[1].df2_valid);

    CHECK(h.step_ragged({0, 1}, {30002, 31002}));
    CHECK(!h.slots[0].df2_valid);
    CHECK(h.step_ragged({0, 1}, {30003, 31003}));
    CHECK(!h.slots[0].df2_valid);

    CHECK(h.step_single(0, 30004));
    CHECK(!h.slots[0].df2_valid);

    std::vector<int32_t> ragged_final = h.slots[0].history;
    CHECK_EQ(int(ragged_final.size()), 904);
    h.free_slot(0);
    h.free_slot(1);

    const PrefixEntryMeta* e_final = h.find_entry_by_len(904);
    CHECK(e_final != nullptr);
    CHECK(!e_final->has_df2);
    h.verify_all_cached_kv();

    std::vector<int32_t> next_p = ragged_final;
    for (int i = 0; i < 40; ++i) next_p.push_back(44000 + i);
    next_p.push_back(GlimmerConfig::kEotId);
    next_p.push_back(200022);

    int s_again = h.alloc_slot();
    CHECK_EQ(s_again, 0);
    CHECK(h.prefill(s_again, next_p));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 656);
    CHECK(h.slots[0].df2_valid);
    h.discard_slot(s_again);

    int hold0 = h.alloc_slot();
    int s_other = h.alloc_slot();
    CHECK_EQ(s_other, 1);
    CHECK(h.prefill(s_other, next_p));
    CHECK_EQ(h.pool.last_prefix_hit_tokens(), 904);
    h.discard_slot(s_other);
    h.discard_slot(hold0);

    {
        MockGlimmerCacheHarness h_up;
        h_up.init({.max_slots = 2, .max_pages = 32, .max_entries = 4});
        auto p_up = make_chat_prompt(200, -1, -1, 75);
        int u0 = h_up.alloc_slot();
        int u1 = h_up.alloc_slot();
        CHECK(h_up.prefill(u1, p_up));
        h_up.free_slot(u1);
        CHECK_EQ(h_up.valid_entry_count(), 1);
        CHECK(!h_up.find_entry_by_len(200)->has_df2);

        const auto original_pages = h_up.find_entry_by_len(200)->global_pages;
        h_up.fail_df2_alloc = true;
        CHECK(h_up.prefill(u0, p_up));
        h_up.free_slot(u0);
        CHECK_EQ(h_up.valid_entry_count(), 1);
        CHECK(!h_up.find_entry_by_len(200)->has_df2);

        CHECK(h_up.find_entry_by_len(200)->global_pages == original_pages);
        h_up.fail_df2_alloc = false;
        u0 = h_up.alloc_slot();
        CHECK(h_up.prefill(u0, p_up));
        const auto new_pages = h_up.slots[0].pages;
        h_up.free_slot(u0);
        CHECK_EQ(h_up.valid_entry_count(), 1);
        CHECK(h_up.find_entry_by_len(200)->has_df2);
        CHECK(h_up.find_entry_by_len(200)->global_pages == new_pages);
        h_up.verify_all_cached_kv();

        u0 = h_up.alloc_slot();
        CHECK(h_up.step_single(u0, 123));
        h_up.pool.on_dflash2_changed(h_up.slots, true);
        CHECK(!h_up.slots[0].df2_valid);
        CHECK(!h_up.find_entry_by_len(200)->has_df2);
        h_up.discard_slot(u0);
    }
}

void test_decode_can_reclaim_the_last_checkpoint_page() {
    for (int input_pages : {46, 47}) {
        MockGlimmerCacheHarness h;
        h.init({.max_slots = 4, .max_pages = 48, .max_entries = 8, .turn_cache = true});
        const int n = input_pages * GlimmerConfig::kKvPageSize;
        auto prompt = make_chat_prompt(n, 186, n - 5, 76);
        const int checkpoint = 186 + 11 * h.kChunkMax;
        int sid = h.alloc_slot();
        CHECK(h.prefill(sid, prompt));
        CHECK(h.find_entry_by_len(checkpoint));
        CHECK(h.step_single(sid, 4100));
        CHECK((h.find_entry_by_len(checkpoint) != nullptr) == (input_pages == 46));
        h.free_slot(sid);
        CHECK_EQ(h.pool.free_kv_pages(), 48);

        prompt.insert(prompt.end(), {4101, 4102, GlimmerConfig::kEotId, 4103});
        sid = h.alloc_slot();
        CHECK(h.prefill(sid, prompt));
        CHECK_EQ(h.pool.last_prefix_hit_tokens(), input_pages == 46 ? checkpoint : 0);
        h.verify_slot_kv(sid);
        h.discard_slot(sid);
        h.pool.clear_prefix_cache();
        CHECK_EQ(h.pool.immediate_free_pages(), 48);
    }
}

void test_randomized_slot_pressure_stress() {
    MockGlimmerCacheHarness h;
    h.init({.max_slots = 4, .max_pages = 20, .max_entries = 4, .turn_cache = true});

    std::mt19937 rng(20261227u);
    std::vector<std::vector<int32_t>> corpus;
    for (int c = 0; c < 6; ++c) {
        corpus.push_back(make_chat_prompt(144 + 512 + 120 + c * 73, 144, 144 + 512 + 118 + c * 73, 100 + c));
    }

    for (int iter = 0; iter < 300; ++iter) {
        const int op = int(rng() % 10);
        if (op < 3) {
            int sid = h.alloc_slot();
            if (sid >= 0) {
                auto p = corpus[rng() % corpus.size()];
                if ((rng() % 3) == 0) {
                    for (int k = 0; k < 25; ++k) p.push_back(60000 + int(rng() % 1000));
                    p.push_back(GlimmerConfig::kEotId);
                    p.push_back(200022);
                }
                const bool has_img = ((rng() % 8) == 0);
                if (!h.prefill(sid, p, has_img)) {
                    h.discard_slot(sid);
                }
            }
        } else if (op < 6) {
            std::vector<int> act;
            for (int i = 0; i < 4; ++i) {
                if (h.slots[size_t(i)].active && h.slots[size_t(i)].pos > 0) act.push_back(i);
            }
            if (!act.empty()) {
                std::vector<int32_t> toks;
                for (size_t i = 0; i < act.size(); ++i) toks.push_back(80000 + iter * 10 + int(i));
                if (!h.step_ragged(act, toks)) {
                    h.discard_slot(act.back());
                }
            }
        } else if (op < 8) {
            std::vector<int> act;
            for (int i = 0; i < 4; ++i) {
                if (h.slots[size_t(i)].active) act.push_back(i);
            }
            if (!act.empty()) {
                int sid = act[rng() % act.size()];
                if ((rng() % 3) == 0) h.discard_slot(sid);
                else h.free_slot(sid);
            }
        } else if (op == 8) {
            h.verify_all_cached_kv();
        } else {
            if ((rng() % 4) == 0) h.pool.clear_prefix_cache();
        }
    }

    for (int i = 0; i < 4; ++i) {
        if (h.slots[size_t(i)].active) h.free_slot(i);
    }
    h.verify_all_cached_kv();
    h.pool.clear_prefix_cache();
    CHECK_EQ(h.pool.immediate_free_pages(), 20);
    CHECK_EQ(h.pool.free_kv_pages(), 20);
}

}

int main() {
    test_speculative_turn_boundary();
    test_cache_subordination();
    test_checkpoint_planner_cases();
    test_long_prompt_retry_changed_reply_and_full_hit();
    test_discard_slot_and_no_image_policy();
    test_self_eviction_and_preflight_safety();
    test_dflash2_ragged_invalidation_and_upgrade();
    test_decode_can_reclaim_the_last_checkpoint_page();
    test_randomized_slot_pressure_stress();

    if (g_failures == 0) {
        std::printf("ALL GLIMMER CACHE HOST UNIT TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "GLIMMER CACHE HOST UNIT TESTS FAILED: %d failure(s)\n", g_failures);
    return 1;
}
