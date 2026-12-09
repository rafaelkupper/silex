#include "engine_1gpu.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace q4;

namespace {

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

} // namespace

int main(int argc, char** argv) {
    std::string trunk_path, ple_path, dflash2_path = "-", cvec_path = "-";
    float cvec_alpha = 1.0f;
    int max_seq = 65536;
    int gpu_id = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") trunk_path = next();
        else if (a == "--ple") ple_path = next();
        else if (a == "--dflash2") dflash2_path = next();
        else if (a == "--control-vector") cvec_path = next();
        else if (a == "--cvec-alpha") cvec_alpha = std::strtof(next().c_str(), nullptr);
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--loop-adapter" || a == "--max-slots") { (void)next(); }
    }
    if (trunk_path.empty() || ple_path.empty()) {
        std::fprintf(stderr, "Usage: %s --trunk <iq4xs.gguf> --ple <ple.gguf> [--gpu-id 1] [options]\n", argv[0]);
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
    if (!engine.init(&model, max_seq, /*use_graphs=*/true)) {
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
    std::printf("READY {\"gpus\":1,\"gpu_id\":%d,\"quant\":\"UD-IQ4_XS\",\"max_seq\":%d,\"max_slots\":1,"
                "\"dflash2\":%s,\"loop\":false,\"cvec\":%s,\"free_mib\":%.1f}\n",
                gpu_id, max_seq, df2_ok ? "true" : "false", model.has_cvec ? "true" : "false",
                fb / 1048576.0);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line.rfind("SUBMIT ", 0) == 0) {
            std::istringstream iss(line);
            std::string cmd, rid, ids_path, sve_path;
            int max_toks = 256, loop_passes = 1;
            int32_t eos_id = 248046;
            SamplingParams sp;
            iss >> cmd >> rid >> max_toks >> sp.temperature >> sp.top_p >> sp.min_p
                >> sp.seed >> loop_passes >> eos_id >> ids_path >> sve_path;

            std::vector<int32_t> prompt_ids;
            std::vector<float> img_embs;
            int n_img = 0;
            std::string rerr;
            if (!read_ids_file(ids_path, prompt_ids, rerr) ||
                !read_sve1_file(sve_path, img_embs, n_img, rerr)) {
                std::printf("ERR %s %s\n", rid.c_str(), rerr.c_str());
                std::fflush(stdout);
                continue;
            }

            Spec1GPUStats st;
            engine.generate_speculative(
                prompt_ids, std::max(1, max_toks), sp, df2_ok, /*use_suffix=*/true,
                eos_id, st, n_img > 0 ? img_embs.data() : nullptr, n_img,
                [&](int32_t tok) {
                    std::printf("TOK %s %d\n", rid.c_str(), tok);
                    std::fflush(stdout);
                });

            double tok_s = (st.generated_tokens > 0 && st.decode_ms > 0)
                         ? (1000.0 * st.generated_tokens / st.decode_ms) : 0.0;
            std::printf("DONE %s {\"prompt_tokens\":%d,\"generated_tokens\":%d,\"prefill_ms\":%.2f,"
                        "\"decode_ms\":%.2f,\"tok_s\":%.2f,\"mode\":\"spec_1gpu\","
                        "\"dflash2_steps\":%d,\"suffix_steps\":%d,\"draft_accepted\":%d,\"draft_proposed\":%d}\n",
                        rid.c_str(), st.prompt_tokens, st.generated_tokens, st.prefill_ms, st.decode_ms, tok_s,
                        st.dflash2_steps, st.suffix_steps, st.draft_accepted, st.draft_proposed);
            std::fflush(stdout);
        }
    }

    engine.destroy();
    model.destroy();
    return 0;
}
