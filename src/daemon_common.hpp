#pragma once

#include "sampler.hpp"
#include "spec_policy.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace q4 {

struct DaemonPendingReq {
    std::string rid;
    int max_tokens = 256;
    SamplingParams sp;
    int loop_passes = 1;
    int32_t eos_id = 248046;
    std::string ids_path;
    std::string sve_path;
    bool files_loaded = false;
    std::vector<int32_t> prompt_ids;
    std::vector<float> img_embs;
    int n_img = 0;
    int bypass_count = 0;
};

template <typename StatsT>
struct DaemonActiveReq {
    std::string rid;
    int sid = -1;
    int max_tokens = 256;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated = 0;
    int reserved_total_pages = 0;
    int loop_passes = 1;
    int32_t eos_id = 248046;
    int32_t anchor = -1;
    bool switched_to_ragged = false;
    bool suffix_dirty = false;
    bool errored = false;
    SamplingParams sp;
    FastRng rng{42};
    StatsT stats{};
    std::chrono::steady_clock::time_point t_decode0;
    double prefill_ms = 0.0;
};

inline bool read_ids_file(const std::string& path, std::vector<int32_t>& out, std::string& err, int32_t vocab_size = 248320) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open ids file"; return false; }
    std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0 || sz > (16LL << 20)) {
        err = "invalid prompt: invalid ids file size";
        std::remove(path.c_str());
        return false;
    }
    f.seekg(0);
    out.resize(static_cast<size_t>(sz / 4));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    bool ok = bool(f);
    std::remove(path.c_str());
    if (!ok) { err = "failed reading ids file"; return false; }
    for (int32_t tok : out) {
        if (tok < 0 || tok >= vocab_size) {
            err = "invalid prompt: token id out of range (" + std::to_string(tok) + ")";
            return false;
        }
    }
    return true;
}

inline bool read_sve1_file(const std::string& path, std::vector<float>& out, int& n_img, std::string& err, uint32_t expected_embd = 2048u) {
    n_img = 0;
    out.clear();
    if (path.empty() || path == "-") return true;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open sve file"; return false; }
    std::streamoff file_sz = f.tellg();
    if (file_sz < 20) {
        err = "invalid prompt: truncated SVE1 header";
        return false;
    }
    f.seekg(0);
    char magic[4] = {};
    uint32_t hdr[4] = {}; // n_tokens, grid_x, grid_y, n_embd
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), 16);
    if (!f || std::memcmp(magic, "SVE1", 4) != 0) {
        err = "invalid prompt: bad SVE1 magic";
        return false;
    }
    if (hdr[3] != expected_embd) {
        err = "invalid prompt: SVE1 n_embd mismatch: expected " + std::to_string(expected_embd);
        return false;
    }
    if (hdr[0] > 65536u) {
        err = "invalid prompt: SVE1 n_tokens exceeds limit";
        return false;
    }
    const size_t expected_payload = size_t(hdr[0]) * size_t(expected_embd) * sizeof(float);
    if (static_cast<size_t>(file_sz - 20) < expected_payload) {
        err = "invalid prompt: truncated SVE1 payload";
        return false;
    }
    n_img = static_cast<int>(hdr[0]);
    out.resize(size_t(n_img) * size_t(expected_embd));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_payload));
    if (!f) { err = "invalid prompt: truncated SVE1 payload"; return false; }
    return true;
}

inline std::string json_escape_str(const char* s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        if (*p == '"' || *p == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(*p)); }
        else if (*p == '\n') out += "\\n";
        else if (*p == '\r') out += "\\r";
        else if (*p == '\t') out += "\\t";
        else if (*p >= 0x20) out.push_back(static_cast<char>(*p));
    }
    return out;
}

inline const char* silex_build_git_commit() {
#ifdef SILEX_GIT_COMMIT
    return SILEX_GIT_COMMIT;
#else
    return "unknown";
#endif
}

inline bool silex_build_git_dirty() {
#ifdef SILEX_GIT_DIRTY
    return (SILEX_GIT_DIRTY) != 0;
#else
    return false;
#endif
}

// Snapshot of actual live runtime configuration pulled directly from engine / policy / sampler
// objects (single source of truth — zero duplicate env parsing or default literals).
struct DaemonRuntimeConfig {
    int   ep_g1_wt       = 100;
    int   ep_shared      = 0;
    int   df2_vocab      = 0;
    int   optk           = -1;
    float gamma          = 1.35f;
    int   min_k          = 1;
    float dr_ms_override = -1.0f;
    bool  vr_ms_fixed    = false;
    bool  block_verify   = false;
    bool  moe_hw16       = true;
    bool  f32_router     = false;
    bool  f32_allreduce  = false;
    bool  q6k_lm         = false;
    bool  q6k_hc         = false;
    int   dense_q41_mask = 0;
};

// Formats daemon build commit, live runtime config, and whitelisted tuning SILEX_* env vars
// (read from the daemon's own process environment — never host paths or secrets) as a JSON fragment
// appended into the READY {...} handshake and relayed by server.py /health.
inline std::string format_daemon_provenance_json(const DaemonRuntimeConfig& cfg) {
    static constexpr const char* kTuningKeys[] = {
        "SILEX_ADAPTIVE_K",
        "SILEX_ALLOW_UNVERIFIED_VRAM",
        "SILEX_AR_MODE",
        "SILEX_BLOCK_VERIFY",
        "SILEX_DENSE_Q41",
        "SILEX_DF2_AR_MODE",
        "SILEX_DF2_LM_Q41",
        "SILEX_DF2_MSE",
        "SILEX_DF2_Q41",
        "SILEX_DF2_QSCALE",
        "SILEX_DF2_U3_LM",
        "SILEX_DF2_VOCAB",
        "SILEX_DR_MS",
        "SILEX_EP_G1_WT",
        "SILEX_EP_RESERVE_GB",
        "SILEX_EP_SHARED",
        "SILEX_F32_ALLREDUCE",
        "SILEX_F32_ROUTER",
        "SILEX_GAMMA",
        "SILEX_GLIMMER_DF2_PREFILL_SKIP",
        "SILEX_GLIMMER_NVFP4",
        "SILEX_GLIMMER_PREFILL_AR_MODE",
        "SILEX_GLIMMER_PREFILL_AR_OVERLAP",
        "SILEX_GLIMMER_PREFILL_AR_PIPE",
        "SILEX_GLIMMER_TC_LOCAL_PREFILL",
        "SILEX_GLIMMER_TC_PREFILL",
        "SILEX_GLIMMER_TURN_CACHE",
        "SILEX_MINK",
        "SILEX_DETERMINISTIC_MOE",
        "SILEX_MOE_HW16",
        "SILEX_NO_Q6K",
        "SILEX_NVFP4_F16ACC",
        "SILEX_OPTK",
        "SILEX_PREFIX_CACHE",
        "SILEX_PREFIX_CACHE_SLOTS",
        "SILEX_Q6K_HC",
        "SILEX_STOCH_TREE",
        "SILEX_STOCH_TREE_BRANCH",
        "SILEX_STOCH_TREE_T",
        "SILEX_SUF_MIN",
        "SILEX_TH3",
        "SILEX_TH5",
        "SILEX_TREE_MAX_T",
        "SILEX_TREE_SPEC",
        "SILEX_U4S8_MSE",
        "SILEX_VR_MS",
        "SILEX_VRAM_GUARD",
    };

    std::ostringstream oss;
    oss << "\"git_commit\":\"" << json_escape_str(silex_build_git_commit()) << "\""
        << ",\"git_dirty\":" << (silex_build_git_dirty() ? "true" : "false")
        << ",\"config\":{"
        << "\"ep_g1_wt\":" << cfg.ep_g1_wt
        << ",\"ep_shared\":" << cfg.ep_shared
        << ",\"df2_vocab\":" << cfg.df2_vocab
        << ",\"optk\":" << cfg.optk
        << ",\"gamma\":" << cfg.gamma
        << ",\"min_k\":" << cfg.min_k
        << ",\"dr_ms_override\":" << cfg.dr_ms_override
        << ",\"vr_ms_fixed\":" << (cfg.vr_ms_fixed ? "true" : "false")
        << ",\"block_verify\":" << (cfg.block_verify ? "true" : "false")
        << ",\"moe_hw16\":" << (cfg.moe_hw16 ? "true" : "false")
        << ",\"f32_router\":" << (cfg.f32_router ? "true" : "false")
        << ",\"f32_allreduce\":" << (cfg.f32_allreduce ? "true" : "false")
        << ",\"q6k_lm\":" << (cfg.q6k_lm ? "true" : "false")
        << ",\"q6k_hc\":" << (cfg.q6k_hc ? "true" : "false")
        << ",\"dense_q41_mask\":" << cfg.dense_q41_mask
        << "},\"silex_env\":{";
    bool first = true;
    for (const char* k : kTuningKeys) {
        const char* v = std::getenv(k);
        if (v && *v) {
            if (!first) oss << ",";
            first = false;
            oss << "\"" << k << "\":\"" << json_escape_str(v) << "\"";
        }
    }
    oss << "}";
    return oss.str();
}

inline bool is_stop_tok(int32_t tok, int32_t eos_id) {
    return tok < 0 || tok == eos_id || tok == 248044 || tok == 248046;
}

template <typename T, typename = void>
struct HasCustomStopTok : std::false_type {};
template <typename T>
struct HasCustomStopTok<T, std::void_t<decltype(T::is_stop_tok(int32_t(0), int32_t(0)))>> : std::true_type {};

template <typename Traits>
inline bool trait_is_stop_tok(int32_t tok, int32_t eos_id) {
    if constexpr (HasCustomStopTok<Traits>::value) {
        return Traits::is_stop_tok(tok, eos_id);
    } else {
        return is_stop_tok(tok, eos_id);
    }
}

template <typename T, typename = void>
struct HasCustomVocabSize : std::false_type {};
template <typename T>
struct HasCustomVocabSize<T, std::void_t<decltype(T::kVocab)>> : std::true_type {};

template <typename Traits>
inline constexpr int32_t trait_vocab_size() {
    if constexpr (HasCustomVocabSize<Traits>::value) {
        return Traits::kVocab;
    } else {
        return 248320;
    }
}

template <typename T, typename = void>
struct HasCustomVisionEmbd : std::false_type {};
template <typename T>
struct HasCustomVisionEmbd<T, std::void_t<decltype(T::kVisionEmbd)>> : std::true_type {};

template <typename Traits>
inline constexpr uint32_t trait_vision_embd() {
    if constexpr (HasCustomVisionEmbd<Traits>::value) {
        return Traits::kVisionEmbd;
    } else {
        return 2048u;
    }
}

template <typename T, typename = void>
struct HasCustomVisionFlag : std::false_type {};
template <typename T>
struct HasCustomVisionFlag<T, std::void_t<decltype(T::kSupportsVision)>> : std::true_type {};

template <typename Traits>
inline constexpr bool trait_supports_vision() {
    if constexpr (HasCustomVisionFlag<Traits>::value) {
        return Traits::kSupportsVision;
    } else {
        return true;
    }
}

// Unified continuous-batching scheduler loop shared by 2-GPU silex-daemon and 1-GPU silex-1gpu-daemon.
// Traits must provide:
//   using Stats = ...;
//   static constexpr int kMaxVerifyT = ...;
//   static bool has_loop(Engine& e);
//   static int  alloc_slot(Engine& e, int loop_passes);
//   static int32_t prefill_slot(Engine& e, int sid, const int32_t* toks, int n,
//                               const float* img, int n_img, const SamplingParams& sp,
//                               FastRng& rng, bool& out_of_kv);
template <typename Engine, typename Traits>
void run_daemon_loop(Engine& engine, std::istream& in = std::cin, FILE* out = stdout) {
    using StatsT = typename Traits::Stats;
    using ActiveReq = DaemonActiveReq<StatsT>;

    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<DaemonPendingReq> pending;
    std::unordered_set<std::string> cancelled_rids;
    std::atomic<bool> quit{false};

    std::thread stdin_thread([&]() {
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (line == "QUIT") {
                quit.store(true);
                q_cv.notify_all();
                break;
            }
            if (line.rfind("CANCEL ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd, rid;
                iss >> cmd >> rid;
                if (!rid.empty()) {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    cancelled_rids.insert(rid);
                    for (auto it = pending.begin(); it != pending.end(); ) {
                        if (it->rid == rid) {
                            if (!it->files_loaded && !it->ids_path.empty()) std::remove(it->ids_path.c_str());
                            it = pending.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    q_cv.notify_one();
                }
                continue;
            }
            if (line.rfind("SUBMIT ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd;
                DaemonPendingReq req;
                iss >> cmd >> req.rid >> req.max_tokens
                    >> req.sp.temperature >> req.sp.top_p >> req.sp.min_p
                    >> req.sp.seed >> req.loop_passes >> req.eos_id
                    >> req.ids_path >> req.sve_path;
                int top_k = 0;
                if (iss >> top_k) req.sp.top_k = top_k;
                int explicit_seed = 0;
                if (iss >> explicit_seed) req.sp.explicit_seed = (explicit_seed != 0);
                if (!req.rid.empty()) {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    pending.push_back(std::move(req));
                    q_cv.notify_one();
                }
            }
        }
        quit.store(true);
        q_cv.notify_all();
    });

    std::vector<ActiveReq> active;

    auto take_cancel = [&](const std::string& rid) {
        std::lock_guard<std::mutex> lk(q_mtx);
        return cancelled_rids.erase(rid) != 0;
    };

    auto finish_req = [&](ActiveReq& r, const char* mode) {
        if (take_cancel(r.rid)) {
            engine.discard_slot(r.sid);
            return;
        }
        double dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - r.t_decode0).count();
        double tok_s = (r.generated > 0 && dec_ms > 0.0) ? (1000.0 * r.generated / dec_ms) : 0.0;
        auto release_start = std::chrono::steady_clock::now();
        engine.free_slot(r.sid);
        double release_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - release_start).count();
        std::fprintf(out,
            "DONE %s {\"prompt_tokens\":%d,\"generated_tokens\":%d,\"prefill_ms\":%.2f,"
            "\"cached_tokens\":%d,\"prefilled_tokens\":%d,\"release_ms\":%.2f,\"cache_evictions_total\":%llu,"
            "\"decode_ms\":%.2f,\"tok_s\":%.2f,\"loop_passes\":%d,\"mode\":\"%s\","
            "\"seed\":%llu,\"explicit_seed\":%s,"
            "\"dflash2_steps\":%d,\"suffix_steps\":%d,\"draft_accepted\":%d,\"draft_proposed\":%d,"
            "\"verify_steps\":%d,\"draft_ms\":%.2f,\"verify_ms\":%.2f,\"commit_ms\":%.2f}\n",
            r.rid.c_str(), r.prompt_tokens, r.generated, r.prefill_ms,
            r.cached_tokens, r.prompt_tokens - r.cached_tokens, release_ms,
            static_cast<unsigned long long>(engine.prefix_cache_evictions()), dec_ms, tok_s, r.loop_passes, mode,
            static_cast<unsigned long long>(r.sp.seed), r.sp.explicit_seed ? "true" : "false",
            r.stats.dflash2_steps, r.stats.suffix_steps, r.stats.draft_accepted, r.stats.draft_proposed,
            r.stats.verify_steps, r.stats.draft_ms, r.stats.verify_ms, r.stats.commit_ms);
        std::fflush(out);
    };

    auto fail_req = [&](ActiveReq& r, const char* msg) {
        std::fprintf(out, "ERR %s %s\n", r.rid.c_str(), msg);
        std::fflush(out);
        engine.discard_slot(r.sid);
    };

    auto reap_cancelled = [&]() {
        std::lock_guard<std::mutex> lk(q_mtx);
        if (cancelled_rids.empty()) return;
        for (auto it = active.begin(); it != active.end(); ) {
            auto cit = cancelled_rids.find(it->rid);
            if (cit != cancelled_rids.end()) {
                engine.discard_slot(it->sid);
                cancelled_rids.erase(cit);
                it = active.erase(it);
            } else {
                ++it;
            }
        }
        // Bound set growth for cancels that raced with normal completion
        if (active.empty() && pending.empty()) cancelled_rids.clear();
    };

    while (true) {
        reap_cancelled();

        // 1. Wait if idle
        {
            std::unique_lock<std::mutex> lk(q_mtx);
            if (active.empty() && pending.empty()) {
                if (quit.load()) break;
                q_cv.wait(lk, [&]() { return !pending.empty() || quit.load(); });
                if (quit.load() && pending.empty()) break;
            }
        }

        // 2. Admit queued requests into free slots (up to max_slots), with KV reservation backpressure
        //    and bounded head-of-line (HoL) bypass so smaller requests behind a large queued request
        //    can still batch without starving the large request.
        constexpr int kMaxHolBypasses = 4;
        std::vector<DaemonPendingReq> deferred;
        while (true) {
            reap_cancelled();
            if (static_cast<int>(active.size()) >= engine.max_slots()) break;
            if (!deferred.empty() && deferred.front().bypass_count >= kMaxHolBypasses) break;
            DaemonPendingReq pr;
            bool was_cancelled = false;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (pending.empty()) break;
                pr = std::move(pending.front());
                pending.pop_front();
                auto cit = cancelled_rids.find(pr.rid);
                if (cit != cancelled_rids.end()) {
                    cancelled_rids.erase(cit);
                    was_cancelled = true;
                }
            }
            if (was_cancelled) {
                if (!pr.files_loaded && !pr.ids_path.empty()) std::remove(pr.ids_path.c_str());
                continue;
            }

            if (!pr.files_loaded) {
                std::string rerr;
                if (!read_ids_file(pr.ids_path, pr.prompt_ids, rerr, trait_vocab_size<Traits>())) {
                    std::fprintf(out, "ERR %s %s\n", pr.rid.c_str(), rerr.c_str());
                    std::fflush(out);
                    continue;
                }
                if (!trait_supports_vision<Traits>() && !pr.sve_path.empty() && pr.sve_path != "-") {
                    std::remove(pr.sve_path.c_str());
                    std::fprintf(out, "ERR %s invalid prompt: vision embeddings are not supported by this model\n",
                                 pr.rid.c_str());
                    std::fflush(out);
                    continue;
                }
                if (!read_sve1_file(pr.sve_path, pr.img_embs, pr.n_img, rerr, trait_vision_embd<Traits>())) {
                    std::fprintf(out, "ERR %s %s\n", pr.rid.c_str(), rerr.c_str());
                    std::fflush(out);
                    continue;
                }
                pr.files_loaded = true;
            }

            // Hard reject prompts that can never fit max_seq (mapped to HTTP 400 by server.py)
            const int prompt_len = static_cast<int>(pr.prompt_ids.size());
            if (prompt_len <= 0 || prompt_len + Traits::kMaxVerifyT + 64 > engine.max_seq()) {
                std::fprintf(out, "ERR %s invalid prompt: exceeds max_seq (%d tokens, max_seq=%d)\n",
                             pr.rid.c_str(), prompt_len, engine.max_seq());
                std::fflush(out);
                continue;
            }

            // KV page admission reservation: account for BOTH this request's full max_tokens budget
            // AND the remaining unallocated reservation of all currently active requests so concurrent
            // high-max_tokens requests cannot overcommit and OOM mid-decode!
            const int prompt_pages    = (prompt_len + Traits::kMaxVerifyT + 64 + 127) / 128;
            const int effective_max   = std::clamp(pr.max_tokens, 1, std::max(1, engine.max_seq() - prompt_len));
            const int full_req_pages  = std::max(prompt_pages, (prompt_len + effective_max + Traits::kMaxVerifyT + 127) / 128);
            int active_reserved_rem = 0;
            for (const auto& a : active) {
                const int alloc_p = (a.prompt_tokens + a.generated + 127) / 128;
                if (a.reserved_total_pages > alloc_p) {
                    active_reserved_rem += (a.reserved_total_pages - alloc_p);
                }
            }
            const int avail_unreserved = engine.free_kv_pages() - active_reserved_rem;
            if (!active.empty() && avail_unreserved < full_req_pages) {
                const bool stop_bypass = deferred.empty() && (pr.bypass_count >= kMaxHolBypasses);
                deferred.push_back(std::move(pr));
                if (stop_bypass) break; // Anti-starvation: let pool drain for aged head request
                continue;
            }
            if (active.empty() && engine.free_kv_pages() < prompt_pages) {
                std::fprintf(out, "ERR %s KV cache pool exhausted during prefill\n", pr.rid.c_str());
                std::fflush(out);
                continue;
            }

            int sid = Traits::alloc_slot(engine, pr.loop_passes);
            if (sid < 0) {
                std::fprintf(out, "ERR %s no free slots available\n", pr.rid.c_str());
                std::fflush(out);
                continue;
            }
            if (!deferred.empty()) {
                deferred.front().bypass_count++;
            }

            ActiveReq ar;
            ar.rid = pr.rid;
            ar.sid = sid;
            ar.max_tokens = std::max(1, pr.max_tokens);
            ar.prompt_tokens = prompt_len;
            ar.reserved_total_pages = std::min(full_req_pages, (engine.max_seq() + 127) / 128);
            ar.loop_passes = (pr.loop_passes >= 2 && Traits::has_loop(engine)) ? 2 : 1;
            ar.eos_id = pr.eos_id;
            ar.sp = pr.sp;
            ar.rng = FastRng(pr.sp.seed);

            auto tp0 = std::chrono::steady_clock::now();
            bool out_of_kv = false;
            int32_t first_tok = Traits::prefill_slot(
                engine, sid, pr.prompt_ids.data(), prompt_len,
                pr.n_img > 0 ? pr.img_embs.data() : nullptr, pr.n_img,
                ar.sp, ar.rng, out_of_kv);
            ar.prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tp0).count();
            ar.t_decode0 = std::chrono::steady_clock::now();

            if (take_cancel(ar.rid)) {
                engine.discard_slot(ar.sid);
                continue;
            }
            if (out_of_kv || first_tok == -2) {
                fail_req(ar, "KV cache pool exhausted during prefill");
                continue;
            }
            ar.cached_tokens = engine.last_prefix_hit_tokens();
            if (trait_is_stop_tok<Traits>(first_tok, ar.eos_id)) {
                finish_req(ar, "prefill_stop");
                continue;
            }
            ar.anchor = first_tok;
            ar.generated = 1;
            std::fprintf(out, "TOK %s %d\n", ar.rid.c_str(), ar.anchor);
            std::fflush(out);
            if (ar.generated >= ar.max_tokens) {
                finish_req(ar, "single_tok");
                continue;
            }
            active.push_back(std::move(ar));
        }
        if (!deferred.empty()) {
            std::lock_guard<std::mutex> lk(q_mtx);
            for (auto it = deferred.rbegin(); it != deferred.rend(); ++it) {
                pending.push_front(std::move(*it));
            }
        }

        reap_cancelled();
        if (active.empty()) continue;

        // 3. Fast single-stream speculative path (Wide-64 Suffix + DFlash2 + CUDA Graphs)
        // Even after returning from ragged to B=1 on slot 0, recover Wide-64 suffix speculation!
        if (active.size() == 1 && active[0].sid == 0 && active[0].loop_passes == 1) {
            auto& req = active[0];
            if (req.suffix_dirty) {
                engine.resync_slot0_suffix(req.anchor);
                req.suffix_dirty = false;
            }
            const bool use_df2 = !req.switched_to_ragged && engine.has_dflash2();
            const char* mode_tag = req.switched_to_ragged ? "spec_suffix" : "spec";
            int rem = req.max_tokens - req.generated;
            int max_k = std::min(Traits::kMaxVerifyT - 1, rem);
            if (engine.slot_pos(0) + Traits::kMaxVerifyT >= engine.max_seq()) {
                finish_req(req, mode_tag);
                active.clear();
                continue;
            }
            if (!engine.ensure_slot_pages(0, engine.slot_pos(0) + Traits::kMaxVerifyT + 16)) {
                fail_req(req, "KV cache pool exhausted during decode");
                active.clear();
                continue;
            }
            auto emitted = engine.step_slot0_speculative(
                req.anchor, max_k, req.sp, req.rng, use_df2, /*use_suffix=*/true, &req.stats);
            if (emitted.empty()) {
                fail_req(req, "KV cache pool exhausted during speculative step");
                active.clear();
                continue;
            }
            bool done = false;
            for (int32_t tok : emitted) {
                if (trait_is_stop_tok<Traits>(tok, req.eos_id)) { done = true; break; }
                req.generated++;
                req.anchor = tok;
                std::fprintf(out, "TOK %s %d\n", req.rid.c_str(), tok);
                if (req.generated >= req.max_tokens) { done = true; break; }
            }
            std::fflush(out);
            if (done) {
                finish_req(req, mode_tag);
                active.clear();
            }
            continue;
        }

        // 4. Ragged continuous batching decode step (grouped by loop_passes = 1 vs 2)
        if (active.size() >= 2) {
            for (auto& r : active) {
                r.switched_to_ragged = true;
                r.suffix_dirty = true;
            }
        }
        const int max_lp = Traits::has_loop(engine) ? 2 : 1;
        for (int lp = 1; lp <= max_lp; ++lp) {
            std::vector<int> idxs;
            std::vector<int> sids;
            std::vector<int32_t> toks;
            std::vector<SamplingParams> sps;
            std::vector<FastRng> rngs;

            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i].errored || active[i].loop_passes != lp) continue;
                // Pre-check KV pages BEFORE entering the batch so one exhausted slot
                // fails cleanly with ERR instead of corrupting page 0 or stalling peers!
                if (!engine.ensure_slot_pages(active[i].sid, engine.slot_pos(active[i].sid) + 8)) {
                    active[i].errored = true;
                    continue;
                }
                idxs.push_back(static_cast<int>(i));
                sids.push_back(active[i].sid);
                toks.push_back(active[i].anchor);
                sps.push_back(active[i].sp);
                rngs.push_back(active[i].rng);
            }
            if (idxs.empty()) continue;

            const int B = static_cast<int>(idxs.size());
            std::vector<int32_t> next_toks(B, -1);
            bool ok = engine.decode_slots_ragged(sids.data(), toks.data(), B, sps.data(), rngs.data(), next_toks.data());
            if (!ok) {
                for (int k = 0; k < B; ++k) {
                    if (next_toks[k] == -2) active[idxs[k]].errored = true;
                }
                continue;
            }

            for (int k = 0; k < B; ++k) {
                auto& req = active[idxs[k]];
                req.rng = rngs[k];
                int32_t nt = next_toks[k];
                if (trait_is_stop_tok<Traits>(nt, req.eos_id) || engine.slot_pos(req.sid) + 2 >= engine.max_seq()) {
                    req.anchor = -1;
                } else {
                    req.anchor = nt;
                    req.generated++;
                    std::fprintf(out, "TOK %s %d\n", req.rid.c_str(), nt);
                }
            }
            std::fflush(out);
        }

        // 5. Reap errored & finished requests and free their KV pages immediately!
        for (auto it = active.begin(); it != active.end(); ) {
            if (it->errored) {
                fail_req(*it, "KV cache pool exhausted during decode");
                it = active.erase(it);
            } else if (it->anchor < 0 || it->generated >= it->max_tokens) {
                const char* mode = (it->loop_passes >= 2) ? "loop2" : "ragged";
                finish_req(*it, mode);
                it = active.erase(it);
            } else {
                ++it;
            }
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
}

} // namespace q4
