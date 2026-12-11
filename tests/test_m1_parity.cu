// Milestone 1: Exact Q8_0 EP=2 Forward Pass Parity & Raw T=1 Throughput Test
// Modes:
//   Single: test_m1_parity <trunk.gguf> <ple.gguf> <prompt_ids_csv> <gen_tokens>
//   Batch:  test_m1_parity <trunk.gguf> <ple.gguf> --stdin
//           Lines on stdin:
//             TF <id> <csv_ids>
//             GEN <id> <max_toks> <eos_id> <csv_ids>

#include "engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_csv(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

static void print_top_k_logprobs(const std::vector<float>& logits, int K, std::vector<int32_t>& order) {
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    float max_l = logits[order[0]];
    double z = 0.0;
    for (float v : logits) z += std::exp(double(v - max_l));
    double log_z = std::log(z) + double(max_l);
    for (int k = 0; k < K; ++k) {
        int32_t id = order[k];
        std::printf(" %d:%.6f", id, double(logits[id]) - log_z);
    }
    std::printf("\n");
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <trunk.gguf> <ple.gguf> (--stdin | <prompt_ids_csv> <gen_tokens>)\n", argv[0]);
        return 1;
    }
    std::string trunk = argv[1];
    std::string ple   = argv[2];

    q4::Qwen4Model model;
    std::string err;
    if (!model.load(trunk, ple, "", 1.0f, err)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 2;
    }

    q4::Qwen4Engine eng;
    eng.init(&model, 4096);

    std::vector<float> logits(q4::Qwen4Config::kVocab);
    std::vector<int32_t> order(logits.size());

    if (std::string(argv[3]) == "--stdin") {
        const bool ingest_prefill = (argc >= 5 && std::string(argv[4]) == "--ingest-prefill");
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string op, id;
            iss >> op >> id;
            if (op == "TF") {
                std::string csv;
                iss >> csv;
                auto prompt = parse_csv(csv);
                eng.reset_sequence();
                if (ingest_prefill) {
                    eng.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), true, logits.data());
                } else {
                    for (size_t i = 0; i < prompt.size(); ++i) {
                        bool need = (i + 1 == prompt.size());
                        eng.step_token(prompt[i], need, need ? logits.data() : nullptr);
                    }
                }
                std::printf("TF %s", id.c_str());
                print_top_k_logprobs(logits, 20, order);
            } else if (op == "GEN") {
                int max_toks = 160;
                int32_t eos_id = 248045;
                std::string csv;
                iss >> max_toks >> eos_id >> csv;
                auto prompt = parse_csv(csv);
                eng.reset_sequence();
                q4::StepResult last;
                if (ingest_prefill) {
                    last = eng.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), true, nullptr);
                } else {
                    for (size_t i = 0; i < prompt.size(); ++i) {
                        bool need = (i + 1 == prompt.size());
                        last = eng.step_token(prompt[i], need, nullptr);
                    }
                }
                std::vector<int32_t> gen;
                int32_t tok = last.next_token;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < max_toks; ++i) {
                    if (tok == eos_id || tok == 248044 || tok == 248046) break;
                    gen.push_back(tok);
                    if (i + 1 == max_toks) break;
                    tok = eng.step_token(tok, true, nullptr).next_token;
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tps = (gen.size() > 1 && sec > 0) ? double(gen.size() - 1) / sec : 0.0;
                std::printf("GEN %s %.2f ", id.c_str(), tps);
                for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
                std::printf("\n");
                std::fflush(stdout);
            }
        }
        eng.destroy();
        model.destroy();
        return 0;
    }

    auto prompt = parse_csv(argv[3]);
    int n_gen = (argc >= 5) ? std::atoi(argv[4]) : 64;

    auto tp0 = std::chrono::steady_clock::now();
    q4::StepResult last;
    for (size_t i = 0; i < prompt.size(); ++i) {
        bool need_logits = (i + 1 == prompt.size());
        last = eng.step_token(prompt[i], need_logits, need_logits ? logits.data() : nullptr);
    }
    double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    std::printf("\nPrompt (%zu toks, %.1f ms) -> Top-10:", prompt.size(), pf_ms);
    print_top_k_logprobs(logits, 10, order);

    std::vector<int32_t> gen;
    gen.reserve(n_gen);
    int32_t tok = last.next_token;
    gen.push_back(tok);
    auto td0 = std::chrono::steady_clock::now();
    for (int i = 1; i < n_gen; ++i) {
        tok = eng.step_token(tok, true, nullptr).next_token;
        gen.push_back(tok);
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    double tps = (n_gen > 1) ? double(n_gen - 1) / dec_s : 0.0;
    std::printf("Generated %d tokens | Raw T=1 EP=2 Q8_0 speed: %.2f tok/s (%.2f ms/tok)\n",
                n_gen, tps, (dec_s * 1000.0) / std::max(1, n_gen - 1));
    std::printf("GEN_IDS:");
    for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
    std::printf("\n");

    eng.destroy();
    model.destroy();
    return 0;
}
