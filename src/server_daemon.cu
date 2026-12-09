#include "engine.hpp"
#include "model.hpp"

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
#include <vector>

using namespace q4;

namespace {

struct PendingReq {
    std::string rid;
    int max_tokens = 256;
    SamplingParams sp;
    int loop_passes = 1;
    int32_t eos_id = 248046;
    std::string ids_path;
    std::string sve_path;
};

struct ActiveReq {
    std::string rid;
    int sid = -1;
    int max_tokens = 256;
    int prompt_tokens = 0;
    int generated = 0;
    int loop_passes = 1;
    int32_t eos_id = 248046;
    int32_t anchor = -1;
    bool switched_to_ragged = false;
    SamplingParams sp;
    FastRng rng{42};
    SpecStats stats;
    std::chrono::steady_clock::time_point t_decode0;
    double prefill_ms = 0.0;
};

bool read_ids_file(const std::string& path, std::vector<int32_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open ids file: " + path; return false; }
    std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) { err = "invalid ids file size"; return false; }
    f.seekg(0);
    out.resize(static_cast<size_t>(sz / 4));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    std::remove(path.c_str());
    return true;
}

bool read_sve1_file(const std::string& path, std::vector<float>& out, int& n_img, std::string& err) {
    n_img = 0;
    out.clear();
    if (path.empty() || path == "-") return true;
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open sve file: " + path; return false; }
    char magic[4] = {};
    uint32_t hdr[4] = {}; // n_tokens, grid_x, grid_y, n_embd
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), 16);
    if (!f || std::memcmp(magic, "SVE1", 4) != 0) {
        err = "bad SVE1 magic in " + path;
        return false;
    }
    if (hdr[3] != Qwen4Config::kEmbd) {
        err = "SVE1 n_embd mismatch: expected 2048";
        return false;
    }
    n_img = static_cast<int>(hdr[0]);
    out.resize(size_t(n_img) * Qwen4Config::kEmbd);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    if (!f) { err = "truncated SVE1 payload"; return false; }
    return true;
}

inline bool is_stop_tok(int32_t tok, int32_t eos_id) {
    return tok < 0 || tok == eos_id || tok == 248044 || tok == 248046;
}

} // namespace

int main(int argc, char** argv) {
    std::string trunk_path;
    std::string ple_path;
    std::string dflash2_path = "-";
    std::string cvec_path = "-";
    float       cvec_alpha = 1.0f;
    std::string loop_path = "-";
    int         max_seq = 65536;
    int         max_slots = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") trunk_path = next();
        else if (a == "--ple") ple_path = next();
        else if (a == "--dflash2") dflash2_path = next();
        else if (a == "--control-vector") cvec_path = next();
        else if (a == "--cvec-alpha") cvec_alpha = std::strtof(next().c_str(), nullptr);
        else if (a == "--loop-adapter") loop_path = next();
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--max-slots") max_slots = std::atoi(next().c_str());
    }
    if (trunk_path.empty() || ple_path.empty()) {
        std::fprintf(stderr, "Usage: %s --trunk <gguf> --ple <gguf> [options]\n", argv[0]);
        return 1;
    }

    // Redirect startup logs to stderr so stdout stays 100% clean protocol lines!
    std::fprintf(stderr, "[silex-daemon] Loading Qwen4-35B-A3B (max_seq=%d, max_slots=%d)...\n", max_seq, max_slots);
    Qwen4Model model;
    std::string err;
    // Balance EP=2 experts (128/128 at <=64K/<=8 slots; 122/134 for >8 slots or 128K; 116/140 at 256K!)
    const int exp_gpu0 = (max_seq > 131072) ? 116 : ((max_seq > 65536 || max_slots > 8) ? 122 : 128);
    std::string cvec_arg = (cvec_path == "-") ? "" : cvec_path;
    if (!model.load(trunk_path, ple_path, cvec_arg, cvec_alpha, err, exp_gpu0)) {
        std::fprintf(stderr, "[daemon] Model load FAILED: %s\n", err.c_str());
        return 1;
    }
    const bool cvec_ok = model.has_cvec;

    Qwen4Engine engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true, max_slots)) {
        std::fprintf(stderr, "[daemon] Engine init FAILED\n");
        return 1;
    }
    bool df2_ok = false;
    if (!dflash2_path.empty() && dflash2_path != "-") {
        if (engine.init_dflash2(dflash2_path, err)) {
            df2_ok = true;
        } else {
            std::fprintf(stderr, "[daemon] DFlash2 load FAILED: %s\n", err.c_str());
        }
    }
    bool loop_ok = false;
    if (!loop_path.empty() && loop_path != "-") {
        if (engine.init_loop_adapter(loop_path, err)) {
            loop_ok = true;
        } else {
            std::fprintf(stderr, "[daemon] Loop adapter load FAILED: %s\n", err.c_str());
        }
    }

    size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
    cudaSetDevice(0); cudaMemGetInfo(&f0, &t0);
    cudaSetDevice(1); cudaMemGetInfo(&f1, &t1);
    std::printf(
        "READY {\"gpus\":2,\"quant\":\"%s\",\"max_seq\":%d,\"max_slots\":%d,\"dflash2\":%s,\"loop\":%s,\"cvec\":%s,"
        "\"free_mib_gpu0\":%.1f,\"free_mib_gpu1\":%.1f}\n",
        model.is_q4_moe ? "UD-IQ4_XS" : "Q8_0",
        max_seq, engine.max_slots(),
        df2_ok ? "true" : "false",
        loop_ok ? "true" : "false",
        cvec_ok ? "true" : "false",
        f0 / (1024.0 * 1024.0), f1 / (1024.0 * 1024.0));
    std::fflush(stdout);

    // Background stdin reader thread
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<PendingReq> pending;
    std::atomic<bool> quit{false};

    std::thread stdin_thread([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "QUIT") {
                quit.store(true);
                q_cv.notify_all();
                break;
            }
            if (line.rfind("SUBMIT ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd;
                PendingReq req;
                iss >> cmd >> req.rid >> req.max_tokens
                    >> req.sp.temperature >> req.sp.top_p >> req.sp.min_p
                    >> req.sp.seed >> req.loop_passes >> req.eos_id
                    >> req.ids_path >> req.sve_path;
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

    auto finish_req = [&](ActiveReq& r, const char* mode) {
        double dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - r.t_decode0).count();
        double tok_s = (r.generated > 0 && dec_ms > 0.0) ? (1000.0 * r.generated / dec_ms) : 0.0;
        std::printf(
            "DONE %s {\"prompt_tokens\":%d,\"generated_tokens\":%d,\"prefill_ms\":%.2f,"
            "\"decode_ms\":%.2f,\"tok_s\":%.2f,\"loop_passes\":%d,\"mode\":\"%s\","
            "\"dflash2_steps\":%d,\"suffix_steps\":%d,\"draft_accepted\":%d,\"draft_proposed\":%d}\n",
            r.rid.c_str(), r.prompt_tokens, r.generated, r.prefill_ms, dec_ms, tok_s,
            r.loop_passes, mode,
            r.stats.dflash2_steps, r.stats.suffix_steps, r.stats.draft_accepted, r.stats.draft_proposed);
        std::fflush(stdout);
        engine.free_slot(r.sid);
    };

    // Main continuous batching scheduler loop
    while (true) {
        // 1. Wait if idle
        {
            std::unique_lock<std::mutex> lk(q_mtx);
            if (active.empty() && pending.empty()) {
                if (quit.load()) break;
                q_cv.wait(lk, [&]() { return !pending.empty() || quit.load(); });
                if (quit.load() && pending.empty()) break;
            }
        }

        // 2. Admit queued requests into any free slots (up to max_slots)
        while (static_cast<int>(active.size()) < engine.max_slots()) {
            PendingReq pr;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (pending.empty()) break;
                pr = std::move(pending.front());
                pending.pop_front();
            }

            std::vector<int32_t> prompt_ids;
            std::vector<float> img_embs;
            int n_img = 0;
            std::string rerr;
            if (!read_ids_file(pr.ids_path, prompt_ids, rerr) ||
                !read_sve1_file(pr.sve_path, img_embs, n_img, rerr)) {
                std::printf("ERR %s %s\n", pr.rid.c_str(), rerr.c_str());
                std::fflush(stdout);
                continue;
            }

            int sid = engine.alloc_slot(pr.loop_passes);
            if (sid < 0) {
                std::lock_guard<std::mutex> lk(q_mtx);
                pending.push_front(std::move(pr));
                break;
            }

            ActiveReq ar;
            ar.rid = pr.rid;
            ar.sid = sid;
            ar.max_tokens = std::max(1, pr.max_tokens);
            ar.prompt_tokens = static_cast<int>(prompt_ids.size());
            ar.loop_passes = (pr.loop_passes >= 2 && engine.has_loop()) ? 2 : 1;
            ar.eos_id = pr.eos_id;
            ar.sp = pr.sp;
            ar.rng = FastRng(pr.sp.seed);

            auto tp0 = std::chrono::steady_clock::now();
            StepResult first = engine.prefill_slot(
                sid, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                n_img > 0 ? img_embs.data() : nullptr, n_img,
                ar.sp, ar.rng);
            ar.prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tp0).count();
            ar.t_decode0 = std::chrono::steady_clock::now();

            if (is_stop_tok(first.next_token, ar.eos_id)) {
                finish_req(ar, "prefill_stop");
                continue;
            }
            ar.anchor = first.next_token;
            ar.generated = 1;
            std::printf("TOK %s %d\n", ar.rid.c_str(), ar.anchor);
            std::fflush(stdout);
            if (ar.generated >= ar.max_tokens) {
                finish_req(ar, "single_tok");
                continue;
            }
            active.push_back(std::move(ar));
        }

        if (active.empty()) continue;

        // 3. Fast single-stream speculative path (Wide-64 Suffix + DFlash2 + CUDA Graphs = 230-544 tok/s!)
        if (active.size() == 1 && active[0].sid == 0 && active[0].loop_passes == 1 && !active[0].switched_to_ragged) {
            auto& req = active[0];
            int rem = req.max_tokens - req.generated;
            int max_k = std::min(kMaxVerifyT - 1, rem);
            if (engine.slot_pos(0) + kMaxVerifyT >= engine.max_seq()) {
                finish_req(req, "spec");
                active.clear();
                continue;
            }
            auto emitted = engine.step_slot0_speculative(
                req.anchor, max_k, req.sp, req.rng, engine.has_dflash2(), /*use_suffix=*/true, &req.stats);
            if (emitted.empty()) {
                finish_req(req, "spec");
                active.clear();
                continue;
            }
            bool done = false;
            for (int32_t tok : emitted) {
                if (is_stop_tok(tok, req.eos_id)) { done = true; break; }
                req.generated++;
                req.anchor = tok;
                std::printf("TOK %s %d\n", req.rid.c_str(), tok);
                if (req.generated >= req.max_tokens) { done = true; break; }
            }
            std::fflush(stdout);
            if (done) {
                finish_req(req, "spec");
                active.clear();
            }
            continue;
        }

        // 4. Ragged continuous batching decode step (groups by loop_passes = 1 vs 2)
        if (active.size() >= 2) {
            for (auto& r : active) r.switched_to_ragged = true;
        }
        for (int lp : {1, 2}) {
            std::vector<int> idxs;
            std::vector<int> sids;
            std::vector<int32_t> toks;
            std::vector<SamplingParams> sps;
            std::vector<FastRng> rngs;

            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i].loop_passes != lp) continue;
                idxs.push_back(static_cast<int>(i));
                sids.push_back(active[i].sid);
                toks.push_back(active[i].anchor);
                sps.push_back(active[i].sp);
                rngs.push_back(active[i].rng);
            }
            if (idxs.empty()) continue;

            const int B = static_cast<int>(idxs.size());
            std::vector<int32_t> next_toks(B, -1);
            engine.decode_slots_ragged(sids.data(), toks.data(), B, sps.data(), rngs.data(), next_toks.data());

            for (int k = 0; k < B; ++k) {
                auto& req = active[idxs[k]];
                req.rng = rngs[k];
                int32_t nt = next_toks[k];
                if (is_stop_tok(nt, req.eos_id) || engine.slot_pos(req.sid) + 2 >= engine.max_seq()) {
                    req.anchor = -1;
                } else {
                    req.anchor = nt;
                    req.generated++;
                    std::printf("TOK %s %d\n", req.rid.c_str(), nt);
                }
            }
            std::fflush(stdout);
        }

        // 5. Reap finished requests and free their KV pages immediately!
        for (auto it = active.begin(); it != active.end(); ) {
            if (it->anchor < 0 || it->generated >= it->max_tokens) {
                const char* mode = (it->loop_passes >= 2) ? "loop2" : "ragged";
                finish_req(*it, mode);
                it = active.erase(it);
            } else {
                ++it;
            }
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    engine.destroy();
    model.destroy();
    return 0;
}
