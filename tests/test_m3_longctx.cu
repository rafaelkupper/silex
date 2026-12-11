// Milestone 3: 256K Paged int8 KV Cache + QSA Lightning Indexer + Tensor-Core Chunked Prefill Test
// Usage:
//   test_m3_longctx <trunk.gguf> <ple.gguf> <dflash2.pack> <max_seq> --stdin
// Stdin commands:
//   RUN <id> <max_toks> <eos_id> <token_file_path>
//     (reads binary int32 prompt token IDs from <token_file_path>, prefills in T=256 TC chunks,
//      generates up to max_toks greedily with DFlash2+Suffix, prints timings + generated IDs!)

#include "engine.hpp"
#include "sparse_parity_common.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static int run_sparse_parity(int argc, char** argv, int mode = 0) {
    // mode: 0 = --sparse-parity, 1 = --bisect-layers, 2 = --kl-sweep, 3 = --verify-vs-step, 4 = --length-scan, 5 = --dump-top20
    // Usage: test_m3_longctx (--sparse-parity | --bisect-layers | --kl-sweep | --verify-vs-step | --length-scan | --dump-top20) <trunk.gguf> <ple.gguf> [--prompt-file name:path.bin ...]
    std::string trunk = argv[2];
    std::string ple   = argv[3];
    int default_len = 2560;
    std::vector<q4::NamedPrompt> prompts;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt-file" && i + 1 < argc) {
            std::string spec = argv[++i];
            auto colon = spec.find(':');
            std::string name = (colon != std::string::npos) ? spec.substr(0, colon) : spec;
            std::string path = (colon != std::string::npos) ? spec.substr(colon + 1) : spec;
            auto toks = q4::read_i32_bin_file(path);
            if (toks.empty()) {
                std::fprintf(stderr, "Failed to read prompt file: %s\n", path.c_str());
                return 2;
            }
            prompts.push_back({name, std::move(toks)});
        } else if (a == "--prompt-len" && i + 1 < argc) {
            default_len = std::atoi(argv[++i]);
        } else if (i == 4 && a.rfind("--", 0) != 0) {
            default_len = std::atoi(a.c_str());
        }
    }
    if (prompts.empty()) {
        if (default_len < 2304) default_len = 2560;
        prompts.push_back({"synthetic_2560", q4::make_synthetic_prompt(default_len)});
    }
    int max_plen = 0;
    for (const auto& p : prompts) max_plen = std::max(max_plen, static_cast<int>(p.tokens.size()));
    const int n_slots = (mode == 0 || mode == 1) ? 2 : 1;
    const int max_seq = (mode == 0) ? std::max(8192, (max_plen + 512) * 2) : std::max(8192, max_plen + 1024);

    q4::Qwen4Model model;
    std::string err;
    if (!model.load(trunk, ple, "", 1.0f, err)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 2;
    }
    q4::Qwen4Engine eng;
    if (!eng.init(&model, max_seq, /*use_graphs=*/true, /*max_slots=*/n_slots)) {
        std::fprintf(stderr, "Engine init failed\n");
        return 3;
    }

    const bool is_q8 = !model.is_q4_moe && !model.is_nvfp4_moe;
    const char* qlabel = model.is_nvfp4_moe ? "NVFP4" : (model.is_q4_moe ? "UD-IQ4_XS" : "Q8_0");
    const bool strict_det = is_q8 || !q4::silex_moe_hw16();
    const int chunk_sz = q4::silex_f32_allreduce() ? (q4::kMaxPrefillT / 2) : q4::kMaxPrefillT;
    const char* pf_label = q4::silex_f32_allreduce() ? "TC_prefill(1024)" : "TC_prefill(2048)";

    int rc = 0;
    if (mode == 1) {
        rc = q4::run_layer_bisect(
            eng, "2gpu", qlabel, chunk_sz, prompts[0].tokens,
            [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                return eng.prefill_tokens(toks, n, /*compute_last_logits=*/true, out_logits).next_token;
            },
            [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                return eng.step_token(tok, compute_logits, out_logits).next_token;
            });
    } else if (mode == 2) {
        rc = q4::run_longctx_kl_sweep(
            eng, "2gpu", qlabel, chunk_sz, prompts,
            [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                return eng.prefill_tokens(toks, n, /*compute_last_logits=*/true, out_logits).next_token;
            },
            [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                return eng.step_token(tok, compute_logits, out_logits).next_token;
            });
    } else if (mode == 3) {
        rc = q4::run_verify_vs_step_longctx(
            eng, "2gpu", qlabel, prompts,
            [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                return eng.prefill_tokens(toks, n, /*compute_last_logits=*/true, out_logits).next_token;
            },
            [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                return eng.step_token(tok, compute_logits, out_logits).next_token;
            });
    } else if (mode == 4) {
        rc = q4::run_length_scan(
            eng, "2gpu", qlabel, chunk_sz, prompts,
            [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                return eng.prefill_tokens(toks, n, /*compute_last_logits=*/true, out_logits).next_token;
            },
            [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                return eng.step_token(tok, compute_logits, out_logits).next_token;
            });
    } else if (mode == 5) {
        rc = q4::run_dump_top20(
            eng, prompts,
            [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                return eng.prefill_tokens(toks, n, /*compute_last_logits=*/true, out_logits).next_token;
            },
            [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                return eng.step_token(tok, compute_logits, out_logits).next_token;
            });
    } else {
        rc = q4::run_sparse_parity_suite(
            eng, "2gpu", qlabel, pf_label, /*gpu_id=*/0, /*chunk_size=*/chunk_sz, strict_det, prompts,
            [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                return eng.prefill_tokens(toks, n, /*compute_last_logits=*/true, out_logits).next_token;
            },
            [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                return eng.step_token(tok, compute_logits, out_logits).next_token;
            });
    }

    eng.destroy();
    model.destroy();
    return rc;
}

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
    if (argc >= 4 && std::string(argv[1]) == "--sparse-parity") {
        return run_sparse_parity(argc, argv, 0);
    }
    if (argc >= 4 && std::string(argv[1]) == "--bisect-layers") {
        return run_sparse_parity(argc, argv, 1);
    }
    if (argc >= 4 && std::string(argv[1]) == "--kl-sweep") {
        return run_sparse_parity(argc, argv, 2);
    }
    if (argc >= 4 && std::string(argv[1]) == "--verify-vs-step") {
        return run_sparse_parity(argc, argv, 3);
    }
    if (argc >= 4 && std::string(argv[1]) == "--length-scan") {
        return run_sparse_parity(argc, argv, 4);
    }
    if (argc >= 4 && std::string(argv[1]) == "--dump-top20") {
        return run_sparse_parity(argc, argv, 5);
    }
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <trunk.gguf> <ple.gguf> <dflash2.pack> <max_seq> --stdin\n"
                             "   or: %s --sparse-parity <trunk.gguf> <ple.gguf> [prompt_len=2560]\n", argv[0], argv[0]);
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
