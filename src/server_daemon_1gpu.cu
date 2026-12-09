#include "engine_1gpu.hpp"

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
    int32_t eos_id = 248046;
    std::string ids_path;
    std::string sve_path;
};

struct ActiveReq {
    std::string rid;
    int sid = -1;
    int max_tokens = 256;
    int generated = 0;
    int prompt_tokens = 0;
    int32_t eos_id = 248046;
    int32_t anchor = -1;
    SamplingParams sp;
    FastRng rng;
    Spec1GPUStats stats;
    double prefill_ms = 0.0;
    std::chrono::steady_clock::time_point t_decode0;
    bool switched_to_ragged = false;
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
    uint32_t hdr[4] = {};
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), 16);
    if (!f || std::memcmp(magic, "SVE1", 4) != 0 || hdr[3] != Qwen4Config::kEmbd) {
        err = "bad SVE1 file: " + path;
        return false;
    }
    n_img = static_cast<int>(hdr[0]);
    out.resize(size_t(n_img) * Qwen4Config::kEmbd);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return bool(f);
}

inline bool is_stop_tok(int32_t tok, int32_t eos_id) {
    return tok < 0 || tok == eos_id || tok == 248044 || tok == 248046;
}

} // namespace

int main(int argc, char** argv) {
    std::string trunk_path, ple_path, dflash2_path = "-", cvec_path = "-";
    float cvec_alpha = 1.0f;
    int max_seq = 65536;
    int max_slots = 1;
    int gpu_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") trunk_path = next();
        else if (a == "--ple") ple_path = next();
        else if (a == "--dflash2") dflash2_path = next();
        else if (a == "--control-vector") cvec_path = next();
        else if (a == "--cvec-alpha") cvec_alpha = std::strtof(next().c_str(), nullptr);
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--max-slots") max_slots = std::atoi(next().c_str());
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--loop-adapter") { (void)next(); }
    }
    if (trunk_path.empty() || ple_path.empty()) {
        std::fprintf(stderr, "Usage: %s --trunk <iq4xs.gguf> --ple <ple.gguf> [--gpu-id 0] [--max-slots 16] [options]\n", argv[0]);
        return 1;
    }

    Qwen4Model1GPU model;
    std::string err;
    std::string cvec_arg = (cvec_path == "-") ? "" : cvec_path;
    if (!model.load(trunk_path, ple_path, cvec_arg, cvec_alpha, gpu_id, err)) {
        std::fprintf(stderr, "[daemon-1gpu] Model load FAILED: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine1GPU engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true, max_slots)) {
        std::fprintf(stderr, "[daemon-1gpu] Engine init FAILED\n");
        return 1;
    }
    bool df2_ok = false;
    if (!dflash2_path.empty() && dflash2_path != "-") {
        df2_ok = engine.init_dflash2(dflash2_path, err);
    }

    size_t fb = 0, tb = 0;
    cudaSetDevice(gpu_id);
    cudaMemGetInfo(&fb, &tb);
    std::printf("READY {\"gpus\":1,\"gpu_id\":%d,\"quant\":\"UD-IQ4_XS\",\"max_seq\":%d,\"max_slots\":%d,"
                "\"dflash2\":%s,\"loop\":false,\"cvec\":%s,\"free_mib\":%.1f}\n",
                gpu_id, max_seq, engine.max_slots(),
                df2_ok ? "true" : "false", model.has_cvec ? "true" : "false",
                fb / 1048576.0);
    std::fflush(stdout);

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
                int loop_passes = 1;
                PendingReq req;
                iss >> cmd >> req.rid >> req.max_tokens
                    >> req.sp.temperature >> req.sp.top_p >> req.sp.min_p
                    >> req.sp.seed >> loop_passes >> req.eos_id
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

    auto finish_req = [&](ActiveReq& r, const char* mode_tag) {
        double dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - r.t_decode0).count();
        double tok_s = (r.generated > 0 && dec_ms > 0.0) ? (1000.0 * r.generated / dec_ms) : 0.0;
        std::printf(
            "DONE %s {\"prompt_tokens\":%d,\"generated_tokens\":%d,\"prefill_ms\":%.2f,"
            "\"decode_ms\":%.2f,\"tok_s\":%.2f,\"mode\":\"%s\","
            "\"dflash2_steps\":%d,\"suffix_steps\":%d,\"draft_accepted\":%d,\"draft_proposed\":%d}\n",
            r.rid.c_str(), r.prompt_tokens, r.generated, r.prefill_ms, dec_ms, tok_s, mode_tag,
            r.stats.dflash2_steps, r.stats.suffix_steps, r.stats.draft_accepted, r.stats.draft_proposed);
        std::fflush(stdout);
        engine.free_slot(r.sid);
    };

    while (true) {
        if (active.empty()) {
            std::unique_lock<std::mutex> lk(q_mtx);
            q_cv.wait(lk, [&]() { return !pending.empty() || quit.load(); });
            if (pending.empty() && quit.load()) break;
        }

        while (static_cast<int>(active.size()) < engine.max_slots()) {
            PendingReq pr;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (pending.empty()) break;
                pr = std::move(pending.front());
                pending.pop_front();
            }
            int sid = engine.alloc_slot();
            if (sid < 0) {
                std::lock_guard<std::mutex> lk(q_mtx);
                pending.push_front(std::move(pr));
                break;
            }
            std::vector<int32_t> prompt_ids;
            std::vector<float> img_embs;
            int n_img = 0;
            std::string rerr;
            if (!read_ids_file(pr.ids_path, prompt_ids, rerr) ||
                !read_sve1_file(pr.sve_path, img_embs, n_img, rerr)) {
                engine.free_slot(sid);
                std::printf("ERR %s %s\n", pr.rid.c_str(), rerr.c_str());
                std::fflush(stdout);
                continue;
            }

            ActiveReq ar;
            ar.rid = pr.rid;
            ar.sid = sid;
            ar.max_tokens = std::max(1, pr.max_tokens);
            ar.prompt_tokens = static_cast<int>(prompt_ids.size());
            ar.eos_id = pr.eos_id;
            ar.sp = pr.sp;
            ar.rng = FastRng(pr.sp.seed);

            auto tp0 = std::chrono::steady_clock::now();
            int32_t first = engine.prefill_slot(
                sid, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                n_img > 0 ? img_embs.data() : nullptr, n_img,
                ar.sp, ar.rng);
            ar.prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tp0).count();
            ar.t_decode0 = std::chrono::steady_clock::now();

            if (is_stop_tok(first, ar.eos_id)) {
                finish_req(ar, "prefill_stop");
                continue;
            }
            ar.anchor = first;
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

        // Fast single-stream speculative path (380 tok/s fresh code, 596-696 copy-edit!)
        if (active.size() == 1 && active[0].sid == 0 && !active[0].switched_to_ragged) {
            auto& req = active[0];
            int rem = req.max_tokens - req.generated;
            int max_k = std::min(Qwen4Engine1GPU::kMaxVerifyT - 1, rem);
            if (engine.slot_pos(0) + Qwen4Engine1GPU::kMaxVerifyT >= engine.max_seq()) {
                finish_req(req, "spec_1gpu");
                active.clear();
                continue;
            }
            auto emitted = engine.step_slot0_speculative(
                req.anchor, max_k, req.sp, req.rng, engine.has_dflash2(), /*use_suffix=*/true, &req.stats);
            if (emitted.empty()) {
                finish_req(req, "spec_1gpu");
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
                finish_req(req, "spec_1gpu");
                active.clear();
            }
            continue;
        }

        // True 1-GPU ragged continuous batching (B = 2..16 concurrent requests, ZERO AllReduce!)
        if (active.size() >= 2) {
            for (auto& r : active) r.switched_to_ragged = true;
        }
        const int B = static_cast<int>(active.size());
        std::vector<int> sids(B);
        std::vector<int32_t> toks(B), next_toks(B, -1);
        std::vector<SamplingParams> sps(B);
        std::vector<FastRng> rngs(B);
        for (int k = 0; k < B; ++k) {
            sids[k] = active[k].sid;
            toks[k] = active[k].anchor;
            sps[k]  = active[k].sp;
            rngs[k] = active[k].rng;
        }
        engine.decode_slots_ragged(sids.data(), toks.data(), B, sps.data(), rngs.data(), next_toks.data());

        for (int k = 0; k < B; ++k) {
            auto& req = active[k];
            req.rng = rngs[k];
            int32_t nt = next_toks[k];
            if (is_stop_tok(nt, req.eos_id) || engine.slot_pos(req.sid) + 2 >= engine.max_seq()) {
                req.anchor = -1;
            } else {
                req.generated++;
                req.anchor = nt;
                std::printf("TOK %s %d\n", req.rid.c_str(), nt);
                if (req.generated >= req.max_tokens) req.anchor = -1;
            }
        }
        std::fflush(stdout);

        std::vector<ActiveReq> next_active;
        next_active.reserve(active.size());
        for (auto& req : active) {
            if (req.anchor < 0) finish_req(req, "ragged_1gpu");
            else next_active.push_back(std::move(req));
        }
        active = std::move(next_active);
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    engine.destroy();
    model.destroy();
    return 0;
}
