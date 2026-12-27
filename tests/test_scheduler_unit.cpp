#include "daemon_common.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <istream>
#include <mutex>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct ReadyLatch {
    std::mutex mtx;
    std::condition_variable cv;
    bool ready = false;
    void open() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            ready = true;
        }
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() { return ready; });
    }
};

// Deterministic line-by-line streambuf: feeds one line per underflow() so that when
// the reader thread requests the trailing "QUIT" line, every preceding SUBMIT line has
// already been parsed and pushed into run_daemon_loop's pending queue under q_mtx.
class LatchedLineStreamBuf : public std::streambuf {
public:
    LatchedLineStreamBuf(const std::string& script, ReadyLatch* latch, ReadyLatch* started = nullptr)
        : latch_(latch), started_(started) {
        size_t pos = 0;
        while (pos < script.size()) {
            size_t nl = script.find('\n', pos);
            if (nl == std::string::npos) {
                lines_.push_back(script.substr(pos));
                break;
            }
            lines_.push_back(script.substr(pos, nl - pos + 1));
            pos = nl + 1;
        }
    }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) return traits_type::to_int_type(*gptr());
        if (idx_ >= lines_.size()) {
            if (latch_) latch_->open();
            return traits_type::eof();
        }
        cur_ = lines_[idx_++];
        if (started_ && cur_.starts_with("CANCEL ")) started_->wait();
        // Opening the latch right before delivering "QUIT" guarantees all prior SUBMIT lines
        // have already been parsed and pushed to pending by the reader thread (zero sleeps!).
        if (latch_ && (cur_ == "QUIT\n" || cur_ == "QUIT")) {
            latch_->open();
        }
        setg(&cur_[0], &cur_[0], &cur_[0] + cur_.size());
        return traits_type::to_int_type(*gptr());
    }

private:
    std::vector<std::string> lines_;
    size_t idx_ = 0;
    std::string cur_;
    ReadyLatch* latch_ = nullptr;
    ReadyLatch* started_ = nullptr;
};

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

struct FakeStats {
    int    dflash2_steps  = 0;
    int    suffix_steps   = 0;
    int    draft_accepted = 0;
    int    draft_proposed = 0;
    int    verify_steps   = 0;
    double draft_ms       = 0.0;
    double verify_ms      = 0.0;
    double commit_ms      = 0.0;
};

struct FakeSlot {
    bool active = false;
    int  pos = 0;
    int  pages = 0;
    int  fail_at_pos = -1;
    std::vector<int32_t> history;
};

class FakeEngine {
public:
    int max_seq_val   = 1024;
    int max_slots_val = 4;
    int total_pages   = 8; // 8 * 128 = 1024 tokens
    int free_pages    = 8;
    bool dflash2_on   = true;
    bool loop_on      = false;

    std::vector<FakeSlot> slots;
    int prefill_calls = 0;
    int spec_calls = 0;
    int ragged_calls = 0;
    int resync_suffix_calls = 0;
    int free_slot_calls = 0;
    int discarded = 0;
    int last_hit = 0;
    int last_top_k = -1;
    bool last_spec_use_df2 = true;
    int fail_slot1_at_pos = -1;
    int slow_step_ms = 0;
    ReadyLatch* prefill_latch = nullptr;
    ReadyLatch* prefill_started = nullptr;

    explicit FakeEngine(int max_seq = 1024, int max_slots = 4, int pages = 8)
        : max_seq_val(max_seq), max_slots_val(max_slots), total_pages(pages), free_pages(pages),
          slots(max_slots) {}

    int max_seq() const { return max_seq_val; }
    int max_slots() const { return max_slots_val; }
    int free_kv_pages() const { return free_pages; }
    uint64_t prefix_cache_evictions() const { return 3; }
    int last_prefix_hit_tokens() const { return last_hit; }
    bool has_dflash2() const { return dflash2_on; }
    bool has_loop() const { return loop_on; }
    int slot_pos(int sid) const { return (sid >= 0 && sid < max_slots_val) ? slots[sid].pos : 0; }

    int active_slot_count() const {
        int c = 0;
        for (const auto& s : slots) if (s.active) c++;
        return c;
    }

    int alloc_slot(int /*loop_passes*/ = 1) {
        for (int sid = 0; sid < max_slots_val; ++sid) {
            if (!slots[sid].active) {
                slots[sid] = FakeSlot{};
                slots[sid].active = true;
                if (sid == 1 && fail_slot1_at_pos >= 0) slots[sid].fail_at_pos = fail_slot1_at_pos;
                return sid;
            }
        }
        return -1;
    }

    void free_slot(int sid) {
        if (sid < 0 || sid >= max_slots_val || !slots[sid].active) return;
        free_pages += slots[sid].pages;
        slots[sid] = FakeSlot{};
        free_slot_calls++;
    }

    void discard_slot(int sid) {
        discarded++;
        free_slot(sid);
    }

    bool ensure_slot_pages(int sid, int needed_tokens) {
        if (sid < 0 || sid >= max_slots_val || !slots[sid].active) return false;
        if (slots[sid].fail_at_pos >= 0 && slots[sid].pos >= slots[sid].fail_at_pos) {
            return false;
        }
        int needed = (std::max(1, needed_tokens) + 127) / 128;
        if (slots[sid].pages >= needed) return true;
        int add = needed - slots[sid].pages;
        if (free_pages < add) return false;
        free_pages -= add;
        slots[sid].pages += add;
        return true;
    }

    int32_t prefill_slot(
        int sid, const int32_t* toks, int n,
        const float* /*img*/, int /*n_img*/,
        const SamplingParams& sp, FastRng& /*rng*/, bool& out_of_kv
    ) {
        if (prefill_started) prefill_started->open();
        if (prefill_latch && prefill_calls == 0) prefill_latch->wait();
        prefill_calls++;
        last_hit = sid == 0 ? std::min(n - 1, 2) : 0;
        last_top_k = sp.top_k;
        out_of_kv = false;
        if (!ensure_slot_pages(sid, n + 80)) {
            out_of_kv = true;
            return -2;
        }
        slots[sid].pos = n;
        slots[sid].history.assign(toks, toks + n);
        return 100 + sid;
    }

    void resync_slot0_suffix(int32_t /*anchor*/) {
        resync_suffix_calls++;
    }

    std::vector<int32_t> step_slot0_speculative(
        int32_t anchor, int max_k,
        const SamplingParams& /*sp*/, FastRng& /*rng*/,
        bool use_dflash2, bool /*use_suffix*/,
        FakeStats* stats
    ) {
        if (slow_step_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow_step_ms));
        spec_calls++;
        last_spec_use_df2 = use_dflash2;
        if (!ensure_slot_pages(0, slots[0].pos + 16)) return {};
        slots[0].history.push_back(anchor);
        slots[0].pos += 1;
        if (stats) {
            if (use_dflash2) stats->dflash2_steps++;
            else stats->suffix_steps++;
        }
        (void)max_k;
        return {anchor + 1};
    }

    bool decode_slots_ragged(
        const int* sids, const int32_t* toks, int B,
        const SamplingParams* /*sps*/, FastRng* /*rngs*/,
        int32_t* out_next_toks
    ) {
        if (slow_step_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow_step_ms));
        ragged_calls++;
        for (int i = 0; i < B; ++i) {
            int sid = sids[i];
            if (!ensure_slot_pages(sid, slots[sid].pos + 8)) {
                out_next_toks[i] = -2;
                return false;
            }
            slots[sid].history.push_back(toks[i]);
            slots[sid].pos += 1;
            out_next_toks[i] = toks[i] + 1;
        }
        return true;
    }
};

struct FakeTraits {
    using Stats = FakeStats;
    static constexpr int kMaxVerifyT = 16;

    static bool has_loop(FakeEngine& e) { return e.has_loop(); }
    static int alloc_slot(FakeEngine& e, int lp) { return e.alloc_slot(lp); }
    static int32_t prefill_slot(
        FakeEngine& e, int sid, const int32_t* toks, int n,
        const float* img, int n_img, const SamplingParams& sp, FastRng& rng, bool& out_of_kv
    ) {
        return e.prefill_slot(sid, toks, n, img, n_img, sp, rng, out_of_kv);
    }
};

std::string write_prompt_file(const std::string& tag, const std::vector<int32_t>& ids) {
    std::string path = "/tmp/silex_sched_" + tag + ".bin";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
    return path;
}

std::string run_script_through_loop(FakeEngine& eng, const std::string& commands, bool wait_all_submits = false) {
    ReadyLatch latch;
    if (wait_all_submits) eng.prefill_latch = &latch;
    LatchedLineStreamBuf sbuf(commands, wait_all_submits ? &latch : nullptr, eng.prefill_started);
    std::istream in(&sbuf);
    FILE* out = std::tmpfile();
    run_daemon_loop<FakeEngine, FakeTraits>(eng, in, out);
    eng.prefill_latch = nullptr;
    std::rewind(out);
    std::string result;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), out)) > 0) {
        result.append(buf, n);
    }
    std::fclose(out);
    return result;
}

void test_submit_spec_and_top_k() {
    FakeEngine eng(1024, 4, 8);
    std::string p1 = write_prompt_file("t1", {1, 2, 3, 4});
    std::string cmds =
        "SUBMIT r1 4 0.6 0.95 0.05 42 1 248046 " + p1 + " - 40\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds);
    CHECK(out.find("TOK r1 100\n") != std::string::npos, "first token emitted");
    CHECK(out.find("DONE r1 ") != std::string::npos, "DONE emitted");
    CHECK(out.find("\"cache_evictions_total\":3") != std::string::npos, "DONE includes cumulative evictions");
    CHECK(out.find("\"seed\":42") != std::string::npos, "DONE emits drawn/configured seed for replay");
    CHECK(out.find("\"mode\":\"spec\"") != std::string::npos, "single stream used spec mode");
    CHECK(eng.last_top_k == 40, "top_k=40 parsed from SUBMIT");
    CHECK(eng.active_slot_count() == 0 && eng.free_kv_pages() == 8, "all slots and KV pages reclaimed");
    std::printf("[PASS] test_submit_spec_and_top_k\n");
}

void test_oversized_prompt_and_bad_token_id() {
    FakeEngine eng(256, 4, 2); // max_seq = 256
    std::vector<int32_t> big(200, 5); // 200 + 80 = 280 > 256 -> invalid prompt
    std::string p_big = write_prompt_file("big", big);
    std::string p_bad = write_prompt_file("badtok", {1, 2, 300000});
    std::string p_neg = write_prompt_file("negtok", {1, -7, 3});

    std::string cmds =
        "SUBMIT rbig 8 0.0 1.0 0.0 42 1 248046 " + p_big + " -\n"
        "SUBMIT rbad 8 0.0 1.0 0.0 42 1 248046 " + p_bad + " -\n"
        "SUBMIT rneg 8 0.0 1.0 0.0 42 1 248046 " + p_neg + " -\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds);
    CHECK(out.find("ERR rbig invalid prompt: exceeds max_seq") != std::string::npos, "oversized prompt rejected as invalid prompt");
    CHECK(out.find("ERR rbad invalid prompt: token id out of range") != std::string::npos, "high OOB token id rejected");
    CHECK(out.find("ERR rneg invalid prompt: token id out of range") != std::string::npos, "negative token id rejected");
    CHECK(eng.prefill_calls == 0, "invalid prompts never enter prefill");
    CHECK(eng.free_kv_pages() == 2, "KV pages untouched");
    std::printf("[PASS] test_oversized_prompt_and_bad_token_id\n");
}

void test_kv_admission_backpressure_and_drain() {
    // Pool has 4 pages (512 tokens). Req A needs 2 pages (prompt=130 -> 210 tok -> 2 pages);
    // Req B has prompt=130 + max_tokens=256 -> reserve_pages = ceil((130+256)/128) = 4 pages > 2 free pages!
    // So B MUST stay queued while A runs, then drain and succeed AFTER A finishes!
    FakeEngine eng(512, 4, 4);
    std::vector<int32_t> p130(130, 7);
    std::string pa = write_prompt_file("bpa", p130);
    std::string pb = write_prompt_file("bpb", p130);

    std::string cmds =
        "SUBMIT ra 5 0.0 1.0 0.0 42 1 248046 " + pa + " -\n"
        "SUBMIT rb 256 0.0 1.0 0.0 42 1 248046 " + pb + " -\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds);
    auto pos_done_a = out.find("DONE ra ");
    auto pos_tok_b  = out.find("TOK rb ");
    auto pos_done_b = out.find("DONE rb ");
    CHECK(pos_done_a != std::string::npos, "ra completed");
    CHECK(pos_tok_b  != std::string::npos, "rb admitted after ra drained");
    CHECK(pos_done_b != std::string::npos, "rb completed cleanly without KV OOM");
    CHECK(pos_done_a < pos_tok_b, "rb waited in pending until ra freed KV pages");
    CHECK(out.find("ERR ") == std::string::npos, "zero errors under KV backpressure");
    CHECK(eng.free_kv_pages() == 4 && eng.active_slot_count() == 0, "all KV pages reclaimed");
    std::printf("[PASS] test_kv_admission_backpressure_and_drain\n");
}

void test_kv_reservation_against_max_tokens() {
    // Pool has 16 pages (2048 tokens). Both ra and rb have tiny 4-token prompts,
    // but each requests max_tokens=1200 (~10 pages each -> 20 > 16 total pages).
    // Even though ra only allocated 1 page during prefill (leaving 15 physically free),
    // ra's reservation covers 10 pages, so rb MUST wait in pending rather than overcommitting!
    FakeEngine eng(2048, 4, 16);
    std::string pa = write_prompt_file("res_a", {1, 2, 3, 4});
    std::string pb = write_prompt_file("res_b", {5, 6, 7, 8});

    std::string cmds =
        "SUBMIT ra 1200 0.0 1.0 0.0 42 1 248046 " + pa + " -\n"
        "SUBMIT rb 1200 0.0 1.0 0.0 42 1 248046 " + pb + " -\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds);
    auto pos_done_a = out.find("DONE ra ");
    auto pos_tok_b  = out.find("TOK rb ");
    auto pos_done_b = out.find("DONE rb ");
    CHECK(pos_done_a != std::string::npos && pos_done_b != std::string::npos, "both large-max_tokens requests completed");
    CHECK(pos_done_a < pos_tok_b, "rb deferred until ra released its max_tokens KV reservation");
    CHECK(eng.ragged_calls == 0, "overcommitted pair never ran concurrently in ragged");
    CHECK(eng.free_kv_pages() == 16 && eng.active_slot_count() == 0, "all KV pages reclaimed");
    std::printf("[PASS] test_kv_reservation_against_max_tokens\n");
}

void test_kv_hol_bypass_for_small_requests() {
    // Pool has 16 pages (2048 tokens).
    // ra takes ~9 pages (max_tokens=1000).
    // rbig needs ~11 pages (max_tokens=1300) -> does NOT fit beside ra (7 pages left).
    // rsmall needs ~2 pages (max_tokens=16) -> DOES fit beside ra!
    // rsmall MUST bypass rbig and run concurrently with ra (no head-of-line blocking),
    // and then rbig runs cleanly once ra+rsmall drain.
    FakeEngine eng(2048, 4, 16);
    std::string pa = write_prompt_file("hol_a", {1, 2, 3, 4});
    std::string pb = write_prompt_file("hol_big", {5, 6, 7, 8});
    std::string ps = write_prompt_file("hol_small", {9, 10, 11, 12});

    std::string cmds =
        "SUBMIT ra 1000 0.0 1.0 0.0 42 1 248046 " + pa + " -\n"
        "SUBMIT rbig 1300 0.0 1.0 0.0 42 1 248046 " + pb + " -\n"
        "SUBMIT rsmall 16 0.0 1.0 0.0 42 1 248046 " + ps + " -\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds, /*wait_all_submits=*/true);
    auto pos_done_a = out.find("DONE ra ");
    auto pos_tok_s  = out.find("TOK rsmall ");
    auto pos_done_s = out.find("DONE rsmall ");
    auto pos_tok_b  = out.find("TOK rbig ");
    auto pos_done_b = out.find("DONE rbig ");
    CHECK(pos_done_a != std::string::npos && pos_done_s != std::string::npos && pos_done_b != std::string::npos,
          "all three requests completed");
    CHECK(pos_tok_s < pos_done_a, "rsmall bypassed rbig and ran concurrently with ra (no HoL blocking)");
    CHECK(pos_done_a < pos_tok_b, "rbig still waited for ra to release KV reservation");
    CHECK(eng.ragged_calls >= 1, "ra and rsmall executed together in ragged batch");
    CHECK(eng.free_kv_pages() == 16 && eng.active_slot_count() == 0, "all KV pages reclaimed");
    std::printf("[PASS] test_kv_hol_bypass_for_small_requests\n");
}

void test_kv_hol_anti_starvation_cap() {
    // Pool has 16 pages (2048 tokens), max_slots = 8 so a burst of 6 small requests COULD all fit
    // beside ra (9 pages reserved -> 7 pages left; each small req reserves 2 pages; 1-token max_tokens
    // finishes immediately at prefill so pages return immediately!).
    // With kMaxHolBypasses = 4:
    //   - rs1..rs4 bypass rbig (bypass_count reaches 4)
    //   - rs5 and rs6 MUST NOT bypass rbig (anti-starvation cap stops bypass even in the same burst!)
    //   - rbig runs immediately after ra drains, BEFORE rs5 and rs6!
    FakeEngine eng(2048, 8, 16);
    std::string pa = write_prompt_file("as_a", {1, 2, 3, 4});
    std::string pb = write_prompt_file("as_big", {5, 6, 7, 8});
    std::vector<std::string> ps;
    for (int i = 1; i <= 6; ++i) {
        ps.push_back(write_prompt_file("as_s" + std::to_string(i), {10 + i, 20 + i, 30 + i}));
    }

    std::string cmds =
        "SUBMIT ra 1000 0.0 1.0 0.0 42 1 248046 " + pa + " -\n"
        "SUBMIT rbig 1300 0.0 1.0 0.0 42 1 248046 " + pb + " -\n";
    for (int i = 0; i < 6; ++i) {
        // max_tokens=2 -> each small req takes 2 pages (fits in 7 remaining) and finishes in 1 ragged step!
        cmds += "SUBMIT rs" + std::to_string(i + 1) + " 2 0.0 1.0 0.0 42 1 248046 " + ps[i] + " -\n";
    }
    cmds += "QUIT\n";

    std::string out = run_script_through_loop(eng, cmds, /*wait_all_submits=*/true);
    auto pos_done_a  = out.find("DONE ra ");
    auto pos_tok_big = out.find("TOK rbig ");
    auto pos_done_big = out.find("DONE rbig ");
    CHECK(pos_done_a != std::string::npos && pos_tok_big != std::string::npos && pos_done_big != std::string::npos,
          "ra and rbig both completed");
    CHECK(pos_done_a < pos_tok_big, "rbig waited for ra to free pages");

    int bypassed_before_big = 0;
    for (int i = 1; i <= 6; ++i) {
        auto pt = out.find("TOK rs" + std::to_string(i) + " ");
        auto pd = out.find("DONE rs" + std::to_string(i) + " ");
        CHECK(pt != std::string::npos && pd != std::string::npos, "small req completed");
        if (pt < pos_tok_big) bypassed_before_big++;
    }
    CHECK(bypassed_before_big == 4, "anti-starvation cap MUST allow exactly 4 bypasses before blocking further bypasses");
    auto pos_tok_s5 = out.find("TOK rs5 ");
    auto pos_tok_s6 = out.find("TOK rs6 ");
    CHECK(pos_tok_big < pos_tok_s5 && pos_tok_big < pos_tok_s6,
          "rs5 and rs6 waited until rbig was admitted (no starvation)");
    CHECK(eng.free_kv_pages() == 16 && eng.active_slot_count() == 0, "all KV pages reclaimed");
    std::printf("[PASS] test_kv_hol_anti_starvation_cap (bypassed=%d/6)\n", bypassed_before_big);
}

void test_daemon_provenance_json() {
    DaemonRuntimeConfig cfg;
    cfg.ep_g1_wt       = 100;
    cfg.ep_shared      = 140;
    cfg.df2_vocab      = 65536;
    cfg.optk           = -1;
    cfg.gamma          = 1.35f;
    cfg.min_k          = 1;
    cfg.dr_ms_override = -1.0f;
    cfg.vr_ms_fixed    = false;
    cfg.block_verify   = false;
    cfg.moe_hw16       = true;
    cfg.f32_router     = true;
    cfg.f32_allreduce  = true;
    cfg.q6k_lm         = true;
    cfg.q6k_hc         = false;
    setenv("SILEX_F32_ROUTER", "1", 1);
    setenv("SILEX_F32_ALLREDUCE", "1", 1);
    std::string frag = format_daemon_provenance_json(cfg);
    unsetenv("SILEX_F32_ROUTER");
    CHECK(frag.find("\"git_commit\":\"") != std::string::npos, "provenance includes git_commit");
    CHECK(frag.find("\"git_dirty\":") != std::string::npos, "provenance includes git_dirty");
    CHECK(frag.find("\"df2_vocab\":65536") != std::string::npos, "provenance includes effective df2_vocab");
    CHECK(frag.find("\"ep_shared\":140") != std::string::npos, "provenance includes effective ep_shared");
    CHECK(frag.find("\"f32_router\":true") != std::string::npos, "provenance includes f32_router");
    CHECK(frag.find("\"f32_allreduce\":true") != std::string::npos, "provenance includes f32_allreduce");
    CHECK(frag.find("\"SILEX_F32_ROUTER\":\"1\"") != std::string::npos, "provenance whitelists SILEX_F32_ROUTER");
    CHECK(frag.find("\"SILEX_F32_ALLREDUCE\":\"1\"") != std::string::npos, "provenance whitelists SILEX_F32_ALLREDUCE");
    CHECK(frag.find("\"q6k_lm\":true") != std::string::npos, "provenance includes q6k_lm");
    CHECK(frag.find("\"q6k_hc\":false") != std::string::npos, "provenance includes q6k_hc");
    CHECK(frag.find("\"silex_env\":{") != std::string::npos, "provenance includes silex_env");
    std::printf("[PASS] test_daemon_provenance_json\n");
}

void test_ragged_concurrent_and_suffix_recovery() {
    FakeEngine eng(2048, 4, 16);
    std::string pa = write_prompt_file("rga", {10, 11, 12});
    std::string pb = write_prompt_file("rgb", {20, 21, 22});
    // ra generates 6 tokens, rb generates 2 tokens -> both enter ragged, rb finishes first,
    // then ra on slot 0 recovers to Wide-64 suffix speculation (use_dflash2=false, mode=spec_suffix)!
    std::string cmds =
        "SUBMIT ra 6 0.0 1.0 0.0 42 1 248046 " + pa + " -\n"
        "SUBMIT rb 2 0.0 1.0 0.0 42 1 248046 " + pb + " -\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds, /*wait_all_submits=*/true);
    CHECK(out.find("DONE rb ") != std::string::npos, "rb finished");
    CHECK(out.find("DONE ra ") != std::string::npos, "ra finished");
    auto done = [&](const char* id) {
        const auto start = out.find(std::string("DONE ") + id + " ");
        return out.substr(start, out.find('\n', start) - start);
    };
    CHECK(done("ra").find("\"cached_tokens\":2,\"prefilled_tokens\":1") != std::string::npos,
          "a later prefill cannot overwrite the first request's cached token count");
    CHECK(done("rb").find("\"cached_tokens\":0,\"prefilled_tokens\":3") != std::string::npos,
          "a cold request reports all prompt tokens as new");
    CHECK(eng.discarded == 0, "successful requests release normally");
    CHECK(eng.ragged_calls >= 1, "concurrent requests ran in ragged batch");
    CHECK(eng.resync_suffix_calls >= 1, "slot 0 resynced suffix drafter after ragged");
    CHECK(eng.spec_calls >= 1 && !eng.last_spec_use_df2, "slot 0 recovered to suffix-only spec (not stale DFlash2)");
    CHECK(out.find("\"mode\":\"spec_suffix\"") != std::string::npos, "ra reported spec_suffix mode");
    CHECK(eng.active_slot_count() == 0 && eng.free_kv_pages() == 16, "all slots & pages freed");
    std::printf("[PASS] test_ragged_concurrent_and_suffix_recovery\n");
}

void test_mid_decode_single_slot_oom_isolation() {
    FakeEngine eng(2048, 4, 16);
    eng.fail_slot1_at_pos = 5; // slot 1 will fail ensure_slot_pages mid-decode!
    std::string pa = write_prompt_file("ooma", {10, 11, 12, 13});
    std::string pb = write_prompt_file("oomb", {20, 21, 22, 23});

    std::string cmds =
        "SUBMIT ra 6 0.0 1.0 0.0 42 1 248046 " + pa + " -\n"
        "SUBMIT rb 6 0.0 1.0 0.0 42 1 248046 " + pb + " -\n"
        "QUIT\n";
    std::string out = run_script_through_loop(eng, cmds, /*wait_all_submits=*/true);
    CHECK(out.find("ERR rb KV cache pool exhausted during decode") != std::string::npos, "exhausted slot 1 fails cleanly with ERR");
    CHECK(out.find("DONE ra ") != std::string::npos, "healthy peer slot 0 finishes with DONE");
    CHECK(eng.discarded == 1, "only the failed request discards its checkpoint");
    CHECK(out.find("ERR ra ") == std::string::npos, "healthy peer slot 0 never receives ERR");
    CHECK(eng.active_slot_count() == 0 && eng.free_kv_pages() == 16, "all pages reclaimed after single-slot OOM");
    std::printf("[PASS] test_mid_decode_single_slot_oom_isolation\n");
}

void test_cancel_during_prefill() {
    FakeEngine eng;
    ReadyLatch started;
    eng.prefill_started = &started;
    auto path = write_prompt_file("cancel_prefill", {1, 2, 3});
    auto out = run_script_through_loop(eng,
        "SUBMIT rx 1 0.0 1.0 0.0 42 1 248046 " + path + " -\nCANCEL rx\nQUIT\n", true);
    CHECK(out.empty(), "a cancellation during prefill suppresses the first token and DONE");
    CHECK(eng.prefill_calls == 1 && eng.discarded == 1, "a cancelled prefill cannot publish a checkpoint");
    CHECK(eng.active_slot_count() == 0 && eng.free_kv_pages() == 8, "cancelled prefill released its pages");
    std::printf("[PASS] test_cancel_during_prefill\n");
}

void test_cancel_active_and_queued() {
    // Use an OS pipe so we can send CANCEL while ra is actively decoding!
    FakeEngine eng(2048, 1, 8); // max_slots = 1 so rb stays queued in pending while ra runs!
    eng.slow_step_ms = 20;
    std::string pa = write_prompt_file("cana", {1, 2, 3});
    std::string pb = write_prompt_file("canb", {4, 5, 6});

    int fds[2];
    CHECK(pipe(fds) == 0, "pipe created");
    FILE* out = std::tmpfile();

    // Wrap read fd in a small streambuf-backed istream via fdopen + thread
    std::thread writer([&]() {
        auto send = [&](const std::string& s) {
            ssize_t w = ::write(fds[1], s.data(), s.size());
            (void)w;
        };
        send("SUBMIT ra 50 0.0 1.0 0.0 42 1 248046 " + pa + " -\n");
        send("SUBMIT rb 50 0.0 1.0 0.0 42 1 248046 " + pb + " -\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(55));
        send("CANCEL rb\n");
        send("CANCEL ra\n");
        send("QUIT\n");
        ::close(fds[1]);
    });

    // Simple fd-backed streambuf
    struct FdBuf : std::streambuf {
        int fd;
        char c;
        explicit FdBuf(int f) : fd(f), c(0) {}
        int_type underflow() override {
            ssize_t n = ::read(fd, &c, 1);
            if (n <= 0) return traits_type::eof();
            setg(&c, &c, &c + 1);
            return traits_type::to_int_type(c);
        }
    };
    FdBuf fdbuf(fds[0]);
    std::istream in(&fdbuf);

    run_daemon_loop<FakeEngine, FakeTraits>(eng, in, out);
    writer.join();
    ::close(fds[0]);

    std::rewind(out);
    std::string res;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), out)) > 0) res.append(buf, n);
    std::fclose(out);

    CHECK(res.find("TOK ra ") != std::string::npos, "ra started before cancel");
    CHECK(res.find("DONE ra ") == std::string::npos, "cancelled active ra did not run to completion");
    CHECK(res.find("TOK rb ") == std::string::npos, "cancelled queued rb never started");
    CHECK(eng.prefill_calls == 1, "only ra was prefilled (rb cancelled in queue)");
    CHECK(eng.discarded == 1, "cancelling a request discards its checkpoint");
    CHECK(eng.free_slot_calls >= 1 && eng.active_slot_count() == 0 && eng.free_kv_pages() == 8,
          "cancelled active slot and KV pages freed cleanly");
    std::printf("[PASS] test_cancel_active_and_queued\n");
}

} // namespace

int main() {
    test_submit_spec_and_top_k();
    test_oversized_prompt_and_bad_token_id();
    test_kv_admission_backpressure_and_drain();
    test_kv_reservation_against_max_tokens();
    test_kv_hol_bypass_for_small_requests();
    test_kv_hol_anti_starvation_cap();
    test_daemon_provenance_json();
    test_ragged_concurrent_and_suffix_recovery();
    test_mid_decode_single_slot_oom_isolation();
    test_cancel_active_and_queued();
    test_cancel_during_prefill();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL SCHEDULER C++ UNIT TESTS PASSED!\n");
    return 0;
}
