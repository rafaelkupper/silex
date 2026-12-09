// Milestone 3: 256K Paged int8 KV Cache + QSA Lightning Indexer + Tensor-Core Chunked Prefill Test
// Usage:
//   test_m3_longctx <trunk.gguf> <ple.gguf> <dflash2.pack> <max_seq> --stdin
// Stdin commands:
//   RUN <id> <max_toks> <eos_id> <token_file_path>
//     (reads binary int32 prompt token IDs from <token_file_path>, prefills in T=256 TC chunks,
//      generates up to max_toks greedily with DFlash2+Suffix, prints timings + generated IDs!)

#include "engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> read_bin_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<int32_t> out(sz / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <trunk.gguf> <ple.gguf> <dflash2.pack> <max_seq> --stdin\n", argv[0]);
        return 1;
    }
    std::string trunk = argv[1];
    std::string ple   = argv[2];
    std::string df2   = argv[3];
    int max_seq       = std::stoi(argv[4]);

    q4::Qwen4Model model;
    std::string err;
    if (!model.load(trunk, ple, "", 1.0f, err)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 2;
    }

    q4::Qwen4Engine eng;
    eng.init(&model, max_seq, true);
    if (!df2.empty() && df2 != "-") {
        if (!eng.init_dflash2(df2, err)) {
            std::fprintf(stderr, "DFlash2 load failed: %s\n", err.c_str());
            return 3;
        }
    }

    // Print exact VRAM headroom on both GPUs after full 256K int8 KV + Indexer + DFlash2 allocation!
    for (int r = 0; r < 2; ++r) {
        size_t free_b = 0, total_b = 0;
        cudaSetDevice(r);
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("[silex] GPU%d VRAM @ max_seq=%d: free=%.2f GiB / total=%.2f GiB\n",
                    r, max_seq, free_b / 1073741824.0, total_b / 1073741824.0);
    }
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string op, id, path;
        int max_toks = 48;
        int32_t eos_id = 248045;
        iss >> op >> id >> max_toks >> eos_id >> path;
        if (op != "RUN") continue;

        auto prompt = read_bin_ids(path);
        if (prompt.empty()) {
            std::fprintf(stderr, "Failed to read prompt file: %s\n", path.c_str());
            continue;
        }

        q4::SamplingParams sp;
        sp.temperature = 0.0f;
        q4::SpecStats st;
        auto gen = eng.generate_speculative(prompt, max_toks, sp, true, true, eos_id, st, true);

        double pf_tps = (st.prefill_ms > 0.0) ? (double(st.prompt_tokens) * 1000.0 / st.prefill_ms) : 0.0;
        double dc_tps = (st.decode_ms > 0.0 && st.generated_tokens > 1)
            ? (double(st.generated_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
        double avg_acc = (st.verify_steps > 0) ? (double(st.generated_tokens - 1) / double(st.verify_steps)) : 0.0;

        std::printf("NEEDLE %-16s ctx=%6d | pf=%7.1f tok/s (%.2fs) | dec=%6.1f tok/s (acc=%.2f) | IDS:",
                    id.c_str(), st.prompt_tokens, pf_tps, st.prefill_ms / 1000.0, dc_tps, avg_acc);
        for (size_t i = 0; i < gen.size(); ++i) {
            std::printf("%s%d", i ? "," : "", gen[i]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    eng.destroy();
    model.destroy();
    return 0;
}
