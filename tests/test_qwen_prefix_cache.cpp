#include "qwen_prefix_cache.hpp"
#include "spec_driver.hpp"
#include "suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace q4;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            g_failures++;                                                             \
            return;                                                                   \
        }                                                                             \
    } while (0)

constexpr int kDf2Window = 2048;

void test_env_config_parsing() {
    {
        auto c = parse_qwen_prefix_cache_config(nullptr, nullptr);
        CHECK(!c.enabled && c.max_slots == 0, "default must be disabled");
    }
    {
        auto c = parse_qwen_prefix_cache_config("0", nullptr);
        CHECK(!c.enabled && c.max_slots == 0, "SILEX_PREFIX_CACHE=0 must disable");
    }
    {
        auto c = parse_qwen_prefix_cache_config("0", "4");
        CHECK(!c.enabled && c.max_slots == 0, "SILEX_PREFIX_CACHE=0 overrides SLOTS");
    }
    {
        auto c = parse_qwen_prefix_cache_config("", "1");
        CHECK(!c.enabled && c.max_slots == 0, "empty SILEX_PREFIX_CACHE must stay disabled");
    }
    {
        auto c = parse_qwen_prefix_cache_config("1", nullptr);
        CHECK(c.enabled && c.max_slots == 1, "SILEX_PREFIX_CACHE=1 enables 1 slot");
    }
    {
        auto c = parse_qwen_prefix_cache_config("1", "");
        CHECK(c.enabled && c.max_slots == 1, "SILEX_PREFIX_CACHE=1 with empty SLOTS enables 1 slot");
    }
    {
        auto c = parse_qwen_prefix_cache_config("1", "0");
        CHECK(!c.enabled && c.max_slots == 0, "SILEX_PREFIX_CACHE_SLOTS=0 must disable");
    }
    {
        auto c = parse_qwen_prefix_cache_config("1", "-2");
        CHECK(!c.enabled && c.max_slots == 0, "negative SILEX_PREFIX_CACHE_SLOTS must disable");
    }
    {
        auto c = parse_qwen_prefix_cache_config("1", "8");
        CHECK(c.enabled && c.max_slots == 1, "single-conversation scope caps max_slots to 1");
    }
    std::printf("[PASS] test_env_config_parsing\n");
}

void test_checkpoint_cut_and_layout() {
    for (int n : {0, 1, 2, 64, 127, 128, 129, 130, 200, 255, 256, 257, 258, 259, 320}) {
        CHECK(choose_qwen_checkpoint_cut(n, 2048) == 0, "short prompt should skip checkpoint");
    }
    struct CutCase { int n; int expected; };
    const CutCase cases[] = {
        {321,  256},
        {383,  256},
        {384,  256},
        {385,  256},
        {386,  256},
        {448,  256},
        {449,  384},
        {600,  512},
        {2048, 1920},
        {2049, 1920},
        {2050, 2048},
        {2560, 2432},
        {2585, 2432},
        {2624, 2432},
        {2625, 2560},
        {4096, 3968},
        {4098, 4096},
    };
    for (const auto& tc : cases) {
        const int cut = choose_qwen_checkpoint_cut(tc.n, 2048);
        CHECK(cut == tc.expected, "unexpected cut length");
        CHECK((cut % kQwenPrefixPageSize) == 0, "cut must be whole 128-token page");
        CHECK(cut <= tc.n - kQwenThinkingSuffixTokens, "cut must be at or before n - 2");
        CHECK(tc.n - cut >= kQwenThinkingSuffixTokens, "must leave >= 2 token suffix");
    }

    CHECK(next_qwen_prefill_chunk(2432, 2585, 2048, 2432) == 153, "keep the 25-token suffix in a fused batch");
    CHECK(next_qwen_prefill_chunk(1920, 2049, 2048, 1920) == 128, "preserve the original chunk boundary");
    CHECK(next_qwen_prefill_chunk(2048, 2049, 2048, 1920) == 1, "native one-token tail");
    CHECK(next_qwen_prefill_chunk(2432, 2561, 2048, 0) == 129, "cache-off chunking is unchanged");

    CHECK(QwenCheckpointLayout<1>::kTotalBytes == 66179072ULL, "TP=1 slab byte size");
    CHECK(QwenCheckpointLayout<2>::kTotalBytes == 33247232ULL, "TP=2 slab byte size");
    CHECK((QwenCheckpointLayout<1>::kGdnConvOff * sizeof(float)) % 256 == 0, "TP=1 GDN conv align");
    CHECK((QwenCheckpointLayout<1>::kGdnSsmOff * sizeof(float)) % 256 == 0, "TP=1 GDN SSM align");
    CHECK((QwenCheckpointLayout<1>::kIdxTailOff * sizeof(float)) % 256 == 0, "TP=1 idx tail align");
    CHECK((QwenCheckpointLayout<2>::kGdnConvOff * sizeof(float)) % 256 == 0, "TP=2 GDN conv align");
    CHECK((QwenCheckpointLayout<2>::kGdnSsmOff * sizeof(float)) % 256 == 0, "TP=2 GDN SSM align");
    CHECK((QwenCheckpointLayout<2>::kIdxTailOff * sizeof(float)) % 256 == 0, "TP=2 idx tail align");

    std::printf("[PASS] test_checkpoint_cut_and_layout\n");
}

void verify_df2_tap_ring_case(int n1, int n2, int max_chunk, bool sampled) {
    const int cut1 = choose_qwen_checkpoint_cut(n1, max_chunk);
    CHECK(cut1 > 0 && cut1 < n2, "case requires valid cut1 < n2");

    std::array<int, kDf2Window> live_ring{};
    live_ring.fill(-1);
    std::array<int, kDf2Window> ckpt_ring{};
    ckpt_ring.fill(-1);

    auto run_prefill_taps = [&](int start_off, int n, int save_cut, bool save_to_ckpt) {
        const int tap_cutoff = compute_qwen_tap_cutoff(n, save_cut, kDf2Window);
        const int loop_end = sampled ? (n - 1) : n;
        int prev_end = start_off;
        bool saved = false;
        for (int off = start_off; off < loop_end; ) {
            const int nb = next_qwen_prefill_chunk(off, loop_end, max_chunk, save_cut);
            CHECK(nb > 0 && nb <= max_chunk, "valid chunk size");
            CHECK(off == prev_end, "contiguous chunk progression");
            const bool need_taps = (off + nb > tap_cutoff);
            if (need_taps) {
                for (int p = off; p < off + nb; ++p) {
                    live_ring[size_t(p % kDf2Window)] = p;
                }
            }
            off += nb;
            prev_end = off;
            if (save_cut > 0 && off == save_cut) {
                if (save_to_ckpt) ckpt_ring = live_ring;
                saved = true;
            }
        }
        if (sampled) {
            CHECK(prev_end == n - 1, "sampled loop stops at n - 1");
            live_ring[size_t((n - 1) % kDf2Window)] = n - 1;
        } else {
            CHECK(prev_end == n, "greedy loop reaches n");
        }
        if (save_cut > 0) CHECK(saved, "save_cut must be reached exactly during prefill");
    };

    run_prefill_taps(0, n1, cut1, true);

    for (int p = std::max(0, cut1 - kDf2Window); p < cut1; ++p) {
        CHECK(ckpt_ring[size_t(p % kDf2Window)] == p, "checkpoint DFlash2 ring missing position at cut1");
    }

    for (int p = n1; p < n1 + 500; ++p) {
        live_ring[size_t(p % kDf2Window)] = p;
    }

    live_ring = ckpt_ring;
    const int target_cut2 = choose_qwen_checkpoint_cut(n2, max_chunk);
    const int save_cut2 = (target_cut2 > cut1) ? target_cut2 : 0;
    run_prefill_taps(cut1, n2, save_cut2, true);

    for (int p = std::max(0, n2 - (kDf2Window - 1)); p < n2; ++p) {
        CHECK(live_ring[size_t(p % kDf2Window)] == p, "restored+suffix DFlash2 ring missing position");
    }
    if (save_cut2 > 0) {
        for (int p = std::max(0, save_cut2 - kDf2Window); p < save_cut2; ++p) {
            CHECK(ckpt_ring[size_t(p % kDf2Window)] == p, "advanced checkpoint DFlash2 ring missing position");
        }
    }
}

void test_checkpoint_keeps_native_prefill_kernels() {
    for (int chunk : {1024, 2048}) {
        for (int n = 256; n <= 8192; ++n) {
            const int cut = choose_qwen_checkpoint_cut(n, chunk);
            for (int end : {n, n - 1}) {
                for (int start = 0; start < end; start += kQwenPrefixPageSize) {
                    if (start && !qwen_preserves_prefill_batch(start, n, chunk)) continue;
                    bool saved = start >= cut;
                    for (int off = start; off < end;) {
                        const int size = next_qwen_prefill_chunk(off, end, chunk, cut);
                        CHECK(size > 0 && size <= end - off, "prefill must advance within the prompt");
                        const int native_start = off - off % chunk;
                        const int native_size = std::min(chunk, end - native_start);
                        CHECK(off + size <= native_start + native_size, "must not cross a native batch boundary");
                        CHECK(size == native_size || size >= kQwenFusedQsaMinBatch,
                              "splitting for a checkpoint changed the prefill kernel");
                        off += size;
                        saved |= off == cut;
                    }
                    CHECK(saved, "missed the checkpoint while prefilling");
                }
            }
        }
    }
    std::printf("[PASS] test_checkpoint_keeps_native_prefill_kernels\n");
}

void test_df2_tap_cutoff_and_tiny_suffixes() {
    for (int max_chunk : {2048, 1024}) {
        for (bool sampled : {false, true}) {
            verify_df2_tap_ring_case(4096, 3969, max_chunk, sampled);
            verify_df2_tap_ring_case(4096, 3970, max_chunk, sampled);
            verify_df2_tap_ring_case(2050, 2049, max_chunk, sampled);
            verify_df2_tap_ring_case(2050, 2050, max_chunk, sampled);
            verify_df2_tap_ring_case(321, 323, max_chunk, sampled);
            verify_df2_tap_ring_case(321, 5000, max_chunk, sampled);
            verify_df2_tap_ring_case(5000, 4993, max_chunk, sampled);
            verify_df2_tap_ring_case(5000, 10000, max_chunk, sampled);
        }
    }
    std::printf("[PASS] test_df2_tap_cutoff_and_tiny_suffixes\n");
}

struct MockSlot {
    bool active = false;
    int  pos = 0;
    int  loop_passes = 1;
    std::vector<int32_t> history;
    std::vector<int32_t> pages;
};

struct MockEngine {
    static constexpr int kMaxVerifyT = 16;

    int max_seq = 0;
    int max_pages = 0;
    int max_slots = 4;
    bool dflash2_loaded = true;

    QwenPrefixCache cache;
    std::vector<MockSlot> slots;
    std::vector<int32_t> free_pages;
    std::vector<std::vector<int32_t>> dev_page_tbl;
    std::vector<std::array<int32_t, kQwenPrefixPageSize>> kv_page_tokens;
    std::vector<int> kv_page_writes;
    int ckpt_gpu_pos = 0;
    std::vector<int32_t> ckpt_gpu_tokens;
    std::vector<int> staged_page_writes_snapshot;
    SuffixDrafter suffix;
    int bound_slot = -1;
    int bound_pos = 0;

    void init(int max_seq_in, int max_slots_in, QwenPrefixCacheConfig cfg, bool df2, bool bufs_ok = true) {
        max_seq = max_seq_in;
        max_pages = (max_seq + kQwenPrefixPageSize - 1) / kQwenPrefixPageSize;
        max_slots = max_slots_in;
        dflash2_loaded = df2;
        slots.assign(size_t(max_slots), MockSlot{});
        dev_page_tbl.assign(size_t(max_slots), std::vector<int32_t>(size_t(max_pages), -1));
        kv_page_tokens.assign(size_t(max_pages), {});
        kv_page_writes.assign(size_t(max_pages), 0);
        cache.configure(cfg, free_pages);
        if (cfg.enabled && !bufs_ok) {
            cache.disable(free_pages);
        }
        reset_sequence();
    }

    int free_kv_pages() const {
        return static_cast<int>(free_pages.size()) + cache.reclaimable_pages();
    }

    int last_prefix_hit_tokens() const {
        return cache.last_hit_tokens();
    }

    void reset_sequence() {
        cache.clear(free_pages);
        ckpt_gpu_pos = 0;
        ckpt_gpu_tokens.clear();
        staged_page_writes_snapshot.clear();
        suffix.reset();
        for (int sid = 0; sid < max_slots; ++sid) slots[size_t(sid)] = MockSlot{};
        free_pages.resize(size_t(max_pages));
        for (int p = 0; p < max_pages; ++p) {
            free_pages[size_t(p)] = max_pages - 1 - p;
            dev_page_tbl[0][size_t(p)] = p;
        }
        bound_slot = 0;
        bound_pos = 0;
    }

    void assert_invariants(const char* ctx) const {
        std::vector<int> seen(size_t(max_pages), 0);
        int active_pages = 0;

        for (int32_t pg : free_pages) {
            if (pg < 0 || pg >= max_pages) {
                std::fprintf(stderr, "FAIL [%s]: invalid free page %d\n", ctx, pg);
                g_failures++;
                return;
            }
            seen[size_t(pg)]++;
        }
        for (int sid = 0; sid < max_slots; ++sid) {
            const auto& sl = slots[size_t(sid)];
            if (!sl.active && !sl.pages.empty()) {
                std::fprintf(stderr, "FAIL [%s]: inactive slot %d still holds pages\n", ctx, sid);
                g_failures++;
                return;
            }
            for (int32_t pg : sl.pages) {
                if (pg < 0 || pg >= max_pages) {
                    std::fprintf(stderr, "FAIL [%s]: invalid slot page %d\n", ctx, pg);
                    g_failures++;
                    return;
                }
                seen[size_t(pg)]++;
                active_pages++;
            }
        }
        if (cache.is_ready()) {
            for (int32_t pg : cache.parked_pages()) {
                if (pg < 0 || pg >= max_pages) {
                    std::fprintf(stderr, "FAIL [%s]: invalid parked page %d\n", ctx, pg);
                    g_failures++;
                    return;
                }
                seen[size_t(pg)]++;
            }
        } else if (!cache.parked_pages().empty()) {
            std::fprintf(stderr, "FAIL [%s]: non-Ready checkpoint owns parked pages\n", ctx);
            g_failures++;
            return;
        }

        for (int pg = 0; pg < max_pages; ++pg) {
            if (seen[size_t(pg)] != 1) {
                std::fprintf(stderr, "FAIL [%s]: page %d owned %d times (expected 1)\n", ctx, pg, seen[size_t(pg)]);
                g_failures++;
                return;
            }
        }
        if (free_kv_pages() != max_pages - active_pages) {
            std::fprintf(stderr, "FAIL [%s]: free_kv_pages=%d != max_pages-active=%d\n",
                         ctx, free_kv_pages(), max_pages - active_pages);
            g_failures++;
            return;
        }
    }

    int alloc_slot(int loop_passes = 1) {
        for (int sid = 0; sid < max_slots; ++sid) {
            if (!slots[size_t(sid)].active) {
                if (sid == 0) cache.discard_staged();
                slots[size_t(sid)] = MockSlot{};
                slots[size_t(sid)].active = true;
                slots[size_t(sid)].loop_passes = loop_passes;
                return sid;
            }
        }
        return -1;
    }

    bool ensure_slot_pages(int sid, int needed_tokens) {
        if (sid < 0 || sid >= max_slots || !slots[size_t(sid)].active) return false;
        const int cur = static_cast<int>(slots[size_t(sid)].pages.size());
        const int need = (std::max(1, needed_tokens) + kQwenPrefixPageSize - 1) / kQwenPrefixPageSize;
        if (need > cur) {
            if (!cache.ensure_free_pages_for(need - cur, free_pages)) return false;
        }
        int old_n = 0, add = 0;
        if (!alloc_kv_slot_pages(slots[size_t(sid)].pages, free_pages, needed_tokens, kQwenPrefixPageSize, old_n, add)) {
            return false;
        }
        for (int i = old_n; i < old_n + add; ++i) {
            dev_page_tbl[size_t(sid)][size_t(i)] = slots[size_t(sid)].pages[size_t(i)];
        }
        return true;
    }

    bool bind_slot_as_active(int sid) {
        const auto& pages = slots[size_t(sid)].pages;
        for (size_t i = 0; i < pages.size(); ++i) {
            if (dev_page_tbl[size_t(sid)][i] != pages[i]) {
                std::fprintf(stderr, "FAIL: device page table mismatch at entry %zu before bind!\n", i);
                g_failures++;
                return false;
            }
        }
        bound_slot = sid;
        bound_pos = slots[size_t(sid)].pos;
        return true;
    }

    bool prefill_slot(int sid, const std::vector<int32_t>& tokens, bool has_images, bool sampled) {
        cache.reset_last_hit();
        const int n = static_cast<int>(tokens.size());
        if (sid < 0 || sid >= max_slots || !slots[size_t(sid)].active || n <= 0) return false;
        if (n > max_seq - slots[size_t(sid)].pos) return false;

        const int needed_tokens = std::min(max_seq, slots[size_t(sid)].pos + n + kMaxVerifyT + 64);
        const int needed_pages = (std::max(1, needed_tokens) + kQwenPrefixPageSize - 1) / kQwenPrefixPageSize;
        const int cur_pages = static_cast<int>(slots[size_t(sid)].pages.size());
        const int add_pages = std::max(0, needed_pages - cur_pages);
        if (static_cast<int>(free_pages.size()) + cache.reclaimable_pages() < add_pages) {
            return false;
        }

        QwenPrefillPlan plan{};
        plan.tap_cutoff = compute_qwen_tap_cutoff(n, 0, kDf2Window);
        if (sid == 0 && cache.enabled()) {
            const bool eligible = !has_images && slots[0].loop_passes == 1;
            plan = cache.prepare_prefill(
                slots[0], tokens.data(), n, eligible, dflash2_loaded, kDf2Window, 2048, free_pages);
            if (plan.restore_tokens > 0) {
                const int hit_pages = plan.restore_tokens / kQwenPrefixPageSize;
                for (int p = 0; p < hit_pages; ++p) {
                    dev_page_tbl[0][size_t(p)] = slots[0].pages[size_t(p)];
                }
                if (ckpt_gpu_pos != plan.restore_tokens ||
                    static_cast<int>(ckpt_gpu_tokens.size()) != plan.restore_tokens) {
                    std::fprintf(stderr, "FAIL: GPU checkpoint state mismatch on restore!\n");
                    g_failures++;
                    return false;
                }
                for (int pos = 0; pos < plan.restore_tokens; ++pos) {
                    const int32_t pg = dev_page_tbl[0][size_t(pos >> 7)];
                    if (kv_page_tokens[size_t(pg)][size_t(pos & 127)] != tokens[size_t(pos)]) {
                        std::fprintf(stderr, "FAIL: restored KV page content mismatch at pos=%d!\n", pos);
                        g_failures++;
                        return false;
                    }
                }
                staged_page_writes_snapshot.resize(size_t(hit_pages));
                for (int p = 0; p < hit_pages; ++p) {
                    staged_page_writes_snapshot[size_t(p)] = kv_page_writes[size_t(slots[0].pages[size_t(p)])];
                }
            }
        }

        if (!ensure_slot_pages(sid, needed_tokens)) return false;
        if (!bind_slot_as_active(sid)) return false;

        if (sid == 0) {
            suffix.reset();
            if (plan.restore_tokens > 0) {
                suffix.append_batch(slots[0].history.data(), plan.restore_tokens);
            }
        }

        auto write_token = [&](int pos, int32_t tok) {
            const int32_t pg = dev_page_tbl[size_t(sid)][size_t(pos >> 7)];
            kv_page_tokens[size_t(pg)][size_t(pos & 127)] = tok;
            kv_page_writes[size_t(pg)]++;
            slots[size_t(sid)].history.push_back(tok);
            slots[size_t(sid)].pos++;
            if (sid == 0) suffix.append(tok);
        };

        const int loop_end = sampled ? (n - 1) : n;
        for (int off = plan.restore_tokens; off < loop_end; ) {
            const int nb = next_qwen_prefill_chunk(off, loop_end, 2048, plan.save_cut);
            for (int i = 0; i < nb; ++i) write_token(off + i, tokens[size_t(off + i)]);
            off += nb;
            if (plan.save_cut > 0 && off == plan.save_cut) {
                ckpt_gpu_pos = plan.save_cut;
                ckpt_gpu_tokens.assign(tokens.begin(), tokens.begin() + plan.save_cut);
                cache.mark_staged(tokens.data(), plan.save_cut, dflash2_loaded);
                const int keep_pages = plan.save_cut / kQwenPrefixPageSize;
                staged_page_writes_snapshot.resize(size_t(keep_pages));
                for (int p = 0; p < keep_pages; ++p) {
                    staged_page_writes_snapshot[size_t(p)] = kv_page_writes[size_t(slots[0].pages[size_t(p)])];
                }
            }
        }
        if (sampled) {
            write_token(n - 1, tokens[size_t(n - 1)]);
        }
        return true;
    }

    bool decode_one(int sid, int32_t tok) {
        if (sid < 0 || sid >= max_slots || !slots[size_t(sid)].active) return false;
        if (slots[size_t(sid)].pos >= max_seq) return false;
        if (!ensure_slot_pages(sid, std::min(max_seq, slots[size_t(sid)].pos + 8))) return false;
        const int pos = slots[size_t(sid)].pos;
        const int32_t pg = dev_page_tbl[size_t(sid)][size_t(pos >> 7)];
        kv_page_tokens[size_t(pg)][size_t(pos & 127)] = tok;
        kv_page_writes[size_t(pg)]++;
        slots[size_t(sid)].history.push_back(tok);
        slots[size_t(sid)].pos++;
        if (sid == 0) suffix.append(tok);
        return true;
    }

    void free_slot(int sid) {
        if (sid < 0 || sid >= max_slots || !slots[size_t(sid)].active) return;
        if (sid == 0 && cache.is_staged()) {
            const int keep_pages = cache.pos() / kQwenPrefixPageSize;
            for (int p = 0; p < keep_pages; ++p) {
                const int32_t pg = slots[0].pages[size_t(p)];
                if (kv_page_writes[size_t(pg)] != staged_page_writes_snapshot[size_t(p)]) {
                    std::fprintf(stderr, "FAIL: staged complete page %d mutated after cut!\n", p);
                    g_failures++;
                }
            }
        }
        cache.release_slot_pages_on_free(
            sid, slots[size_t(sid)].pos, slots[size_t(sid)].history, slots[size_t(sid)].pages, free_pages);
        slots[size_t(sid)] = MockSlot{};
    }

    void discard_slot(int sid) {
        if (sid < 0 || sid >= max_slots || !slots[size_t(sid)].active) return;
        if (sid == 0) cache.discard_staged();
        free_slot(sid);
    }
};

std::vector<int32_t> make_chat_turn(
    const std::vector<int32_t>& prev_prompt_without_think,
    int extra_tokens,
    int32_t seed_base,
    bool effort_off = false
) {
    constexpr int32_t kThinkOpen  = 248068;
    constexpr int32_t kThinkClose = 248069;
    constexpr int32_t kNewline    = 198;
    std::vector<int32_t> out = prev_prompt_without_think;
    for (int i = 0; i < extra_tokens; ++i) {
        out.push_back(1000 + ((seed_base + i * 31) % 20000));
    }
    out.push_back(kThinkOpen);
    out.push_back(effort_off ? kThinkClose : kNewline);
    return out;
}

void test_multiturn_chat_and_suffix_rebuild() {
    MockEngine eng;
    eng.init(4096, 4, parse_qwen_prefix_cache_config("1", nullptr), true);
    eng.assert_invariants("init");

    auto turn1 = make_chat_turn({}, 598, 1);
    CHECK(turn1.size() == 600, "turn1 len == 600");
    int s0 = eng.alloc_slot();
    CHECK(s0 == 0, "alloc slot 0");
    CHECK(eng.prefill_slot(s0, turn1, false, false), "turn1 prefill");
    CHECK(eng.last_prefix_hit_tokens() == 0, "turn1 cold miss");
    for (int i = 0; i < 40; ++i) CHECK(eng.decode_one(s0, 5000 + i), "turn1 decode");
    eng.free_slot(s0);
    eng.assert_invariants("after turn1 free");
    CHECK(eng.cache.is_ready() && eng.cache.pos() == 512, "checkpoint published at 512");
    CHECK(eng.free_kv_pages() == eng.max_pages, "reclaimable pages counted in free_kv_pages");

    std::vector<int32_t> t1_body(turn1.begin(), turn1.end() - 2);
    auto turn2 = make_chat_turn(t1_body, 1452, 2);
    CHECK(turn2.size() == 2052, "turn2 len == 2052");

    s0 = eng.alloc_slot();
    CHECK(eng.prefill_slot(s0, turn2, false, true), "turn2 sampled prefill");
    CHECK(eng.last_prefix_hit_tokens() == 512, "turn2 must hit 512-token checkpoint");
    CHECK(eng.suffix.history().size() == 2052, "suffix drafter rebuilt over full restored + suffix history");
    CHECK(std::memcmp(eng.suffix.history().data(), turn2.data(), turn2.size() * sizeof(int32_t)) == 0,
          "suffix history exact match");
    for (int i = 0; i < 20; ++i) CHECK(eng.decode_one(s0, 6000 + i), "turn2 decode");
    eng.free_slot(s0);
    eng.assert_invariants("after turn2 free");
    CHECK(eng.cache.is_ready() && eng.cache.pos() == 2048, "checkpoint advanced to 2048");

    std::vector<int32_t> turn3_short(turn2.begin(), turn2.begin() + 2050);
    s0 = eng.alloc_slot();
    CHECK(eng.prefill_slot(s0, turn3_short, false, false), "turn3_short prefill");
    CHECK(eng.last_prefix_hit_tokens() == 2048, "turn3_short hits 2048");
    eng.free_slot(s0);
    eng.assert_invariants("after turn3_short free");
    CHECK(eng.cache.is_ready() && eng.cache.pos() == 2048, "re-published at 2048 without extra save");

    std::vector<int32_t> turn4_tiny(turn2.begin(), turn2.begin() + 2049);
    s0 = eng.alloc_slot();
    CHECK(eng.prefill_slot(s0, turn4_tiny, false, true), "turn4_tiny sampled prefill");
    CHECK(eng.last_prefix_hit_tokens() == 2048, "turn4_tiny hits 2048 with 1-token suffix");
    eng.free_slot(s0);
    eng.assert_invariants("after turn4_tiny free");
    CHECK(eng.cache.is_ready() && eng.cache.pos() == 2048, "checkpoint preserved after tiny suffix");

    std::vector<int32_t> exact_len(turn2.begin(), turn2.begin() + 2048);
    s0 = eng.alloc_slot();
    CHECK(eng.prefill_slot(s0, exact_len, false, false), "exact_len prefill");
    CHECK(eng.last_prefix_hit_tokens() == 0, "exact length with zero suffix must miss");
    eng.free_slot(s0);
    eng.assert_invariants("after exact_len free");
    CHECK(eng.cache.is_ready() && eng.cache.pos() == 1920, "new cut at 1920 for 2048-token prompt");

    eng.cache.clear(eng.free_pages);
    s0 = eng.alloc_slot();
    CHECK(eng.prefill_slot(s0, turn1, false, false), "seed a non-native checkpoint");
    eng.free_slot(s0);
    CHECK(eng.cache.pos() == 512, "checkpoint at 512");
    turn1.resize(537);
    s0 = eng.alloc_slot();
    CHECK(eng.prefill_slot(s0, turn1, false, false), "truncated prefill");
    CHECK(eng.last_prefix_hit_tokens() == 0, "must not restore into a 25-token batch");
    eng.free_slot(s0);
    CHECK(eng.cache.pos() == 384, "previous page leaves a fused batch");
    eng.assert_invariants("after shortened prompt");

    std::printf("[PASS] test_multiturn_chat_and_suffix_rebuild\n");
}

void test_bypass_discard_pressure_and_disabled() {
    {
        MockEngine eng;
        eng.init(2048, 4, parse_qwen_prefix_cache_config(nullptr, nullptr), true);
        CHECK(!eng.cache.enabled(), "disabled by default");
        auto p = make_chat_turn({}, 600, 10);
        int s0 = eng.alloc_slot();
        CHECK(eng.prefill_slot(s0, p, false, false), "disabled prefill 1");
        eng.free_slot(s0);
        CHECK(eng.cache.empty(), "disabled never caches");
        s0 = eng.alloc_slot();
        CHECK(eng.prefill_slot(s0, p, false, false), "disabled prefill 2");
        CHECK(eng.last_prefix_hit_tokens() == 0, "disabled never hits");
        eng.free_slot(s0);
        eng.assert_invariants("disabled");
    }

    {
        MockEngine eng;
        eng.init(2048, 4, parse_qwen_prefix_cache_config("1", nullptr), true, false);
        CHECK(!eng.cache.enabled(), "allocation failure disables cache");
        auto p = make_chat_turn({}, 600, 11);
        int s0 = eng.alloc_slot();
        CHECK(eng.prefill_slot(s0, p, false, false), "prefill works after alloc failure");
        eng.free_slot(s0);
        CHECK(eng.cache.empty(), "no checkpoint when disabled");
        eng.assert_invariants("alloc_fail");
    }

    {
        MockEngine eng;
        eng.init(1024, 4, parse_qwen_prefix_cache_config("1", nullptr), true);
        auto p1 = make_chat_turn({}, 454, 20);
        int s0 = eng.alloc_slot(1);
        CHECK(eng.prefill_slot(s0, p1, false, false), "seed checkpoint");
        eng.free_slot(s0);
        CHECK(eng.cache.is_ready() && eng.cache.pos() == 384 && eng.cache.reclaimable_pages() == 3, "3 pages parked");
        CHECK(eng.free_kv_pages() == 8, "all 8 pages reported available");
        eng.assert_invariants("seeded");

        s0 = eng.alloc_slot(1);
        auto p_img = make_chat_turn(std::vector<int32_t>(p1.begin(), p1.end() - 2), 10, 21);
        CHECK(eng.prefill_slot(s0, p_img, true, false), "image prefill");
        CHECK(eng.last_prefix_hit_tokens() == 0, "images bypass restore");
        CHECK(eng.cache.is_ready() && eng.cache.pos() == 384, "images leave Ready checkpoint intact");
        eng.free_slot(s0);
        CHECK(eng.cache.is_ready() && eng.cache.pos() == 384, "images bypass save on free");
        eng.assert_invariants("after images");

        s0 = eng.alloc_slot(2);
        CHECK(eng.prefill_slot(s0, p_img, false, false), "loop2 prefill");
        CHECK(eng.last_prefix_hit_tokens() == 0, "loop2 bypasses restore");
        CHECK(eng.cache.is_ready() && eng.cache.pos() == 384, "loop2 leaves Ready checkpoint intact");
        eng.free_slot(s0);
        CHECK(eng.cache.is_ready() && eng.cache.pos() == 384, "loop2 bypasses save on free");
        eng.assert_invariants("after loop2");

        s0 = eng.alloc_slot(1);
        int s1 = eng.alloc_slot(1);
        CHECK(s0 == 0 && s1 == 1, "allocated slots 0 and 1");
        auto p_s1_small = make_chat_turn({}, 200, 22);
        CHECK(eng.prefill_slot(s1, p_s1_small, false, false), "slot 1 small prefill");
        CHECK(eng.last_prefix_hit_tokens() == 0, "slot 1 bypasses restore");
        CHECK(eng.cache.is_ready(), "slot 1 did not evict without pressure");
        eng.assert_invariants("slot 1 no pressure");

        const auto before = eng.cache.evictions();
        CHECK(eng.ensure_slot_pages(s1, 7 * 128), "slot 1 pressure evicts checkpoint");
        CHECK(eng.cache.evictions() == before + 1, "pressure must evict exactly one entry");
        CHECK(eng.cache.empty(), "checkpoint evicted under pressure");
        eng.free_slot(s1);
        eng.free_slot(s0);
        eng.assert_invariants("after pressure eviction");

        s0 = eng.alloc_slot(1);
        CHECK(eng.prefill_slot(s0, p1, false, false), "prefill before cancel");
        CHECK(eng.cache.is_staged(), "checkpoint staged mid-prefill");
        eng.discard_slot(s0);
        CHECK(eng.cache.empty(), "discard_slot discards staged checkpoint");
        CHECK(eng.free_kv_pages() == 8, "discard_slot returns all pages");
        eng.assert_invariants("after discard");

        s0 = eng.alloc_slot(1);
        CHECK(eng.prefill_slot(s0, p1, false, false), "re-seed");
        eng.free_slot(s0);
        CHECK(eng.cache.is_ready(), "re-seeded Ready");
        s0 = eng.alloc_slot(1);
        CHECK(eng.prefill_slot(s0, p_img, false, false), "hit before cancel");
        CHECK(eng.last_prefix_hit_tokens() == 384, "hit 384");
        eng.discard_slot(s0);
        CHECK(eng.cache.empty(), "discard after hit leaves cache Empty");
        CHECK(eng.free_kv_pages() == 8, "all pages returned after hit+discard");
        eng.assert_invariants("after hit+discard");

        s0 = eng.alloc_slot(1);
        CHECK(eng.prefill_slot(s0, p1, false, false), "seed before oom");
        eng.free_slot(s0);
        s0 = eng.alloc_slot(1);
        s1 = eng.alloc_slot(1);
        CHECK(eng.prefill_slot(s1, p_s1_small, false, false), "slot 1 holds 3 pages");
        auto p_huge = make_chat_turn({}, 750, 23);
        CHECK(!eng.prefill_slot(s0, p_huge, false, false), "oversized prefill must OOM");
        CHECK(eng.last_prefix_hit_tokens() == 0, "OOM reports 0 hit");
        CHECK(eng.cache.is_ready() && eng.cache.pos() == 384, "doomed OOM must not destroy Ready checkpoint");
        eng.discard_slot(s0);
        eng.free_slot(s1);
        eng.assert_invariants("after oom");
    }

    std::printf("[PASS] test_bypass_discard_pressure_and_disabled\n");
}

void test_randomized_multislot_fuzz() {
    MockEngine eng;
    eng.init(4096, 4, parse_qwen_prefix_cache_config("1", nullptr), true);
    std::mt19937 rng(20261227u);

    std::vector<int32_t> conv_body;
    int hit_count = 0;
    int evict_count = 0;

    auto pick_active_slot = [&]() -> int {
        int active_ids[4];
        int cnt = 0;
        for (int sid = 0; sid < eng.max_slots; ++sid) {
            if (eng.slots[size_t(sid)].active) active_ids[cnt++] = sid;
        }
        return (cnt > 0) ? active_ids[rng() % size_t(cnt)] : -1;
    };

    constexpr int steps = 12000;
    for (int step = 0; step < steps; ++step) {
        const int action = int(rng() % 100);
        if (action < 42) {
            const int lp = (rng() % 10 == 0) ? 2 : 1;
            const int sid = eng.alloc_slot(lp);
            if (sid >= 0) {
                const bool has_img = (rng() % 9 == 0);
                const bool sampled = (rng() % 2 == 0);
                std::vector<int32_t> prompt;
                if (sid == 0 && !conv_body.empty() && (rng() % 10) < 7) {
                    const int add = 1 + int(rng() % 200);
                    if (int(conv_body.size()) + add + 2 <= 3200) {
                        prompt = make_chat_turn(conv_body, add, step);
                    } else {
                        conv_body.clear();
                        prompt = make_chat_turn({}, 260 + int(rng() % 600), step);
                    }
                } else {
                    prompt = make_chat_turn({}, 40 + int(rng() % 700), step);
                }
                const bool was_ready = eng.cache.is_ready();
                const bool ok = eng.prefill_slot(sid, prompt, has_img, sampled);
                if (!ok) {
                    eng.discard_slot(sid);
                } else {
                    if (eng.last_prefix_hit_tokens() > 0) hit_count++;
                    if (was_ready && eng.cache.empty()) evict_count++;
                    if (sid == 0 && !has_img && lp == 1) {
                        conv_body.assign(prompt.begin(), prompt.end() - 2);
                    }
                }
            }
        } else if (action < 58) {
            const int sid = pick_active_slot();
            if (sid >= 0 && !eng.decode_one(sid, 10000 + step)) {
                eng.discard_slot(sid);
            }
        } else if (action < 88) {
            const int sid = pick_active_slot();
            if (sid >= 0) eng.free_slot(sid);
        } else if (action < 97) {
            const int sid = pick_active_slot();
            if (sid >= 0) eng.discard_slot(sid);
        } else if (action < 99) {
            eng.cache.clear(eng.free_pages);
        } else {
            eng.reset_sequence();
            conv_body.clear();
        }
        eng.assert_invariants("fuzz");
    }

    for (int sid = 0; sid < eng.max_slots; ++sid) {
        if (eng.slots[size_t(sid)].active) eng.free_slot(sid);
    }
    eng.assert_invariants("fuzz_drain");
    CHECK(eng.free_kv_pages() == eng.max_pages, "all pages accounted for after fuzz drain");
    CHECK(hit_count > 50, "fuzz must exercise repeated cache hits");
    CHECK(evict_count > 10, "fuzz must exercise evictions");
    std::printf("[PASS] test_randomized_multislot_fuzz (%d steps, hits=%d, evicts=%d)\n", steps, hit_count, evict_count);
}

}

int main() {
    test_env_config_parsing();
    test_checkpoint_cut_and_layout();
    test_checkpoint_keeps_native_prefill_kernels();
    test_df2_tap_cutoff_and_tiny_suffixes();
    test_multiturn_chat_and_suffix_rebuild();
    test_bypass_discard_pressure_and_disabled();
    test_randomized_multislot_fuzz();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL QWEN4 PREFIX CACHE HOST TESTS PASSED!\n");
    return 0;
}
