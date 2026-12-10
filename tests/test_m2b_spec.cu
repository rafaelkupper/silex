// Milestone 2B: Batched Verify + DFlash2 + Wide-64 SuffixDrafter + Exact Rejection Sampling Test
// Usage:
//   test_m2b_spec <trunk.gguf> <ple.gguf> <dflash2.pack> --stdin
// Stdin commands:
//   PARITY <id> <max_toks> <eos_id> <csv_prompt_ids>   -> compares T=1 greedy vs DFlash2+Suffix greedy (0-diff gate!)
//   BENCH  <id> <max_toks> <eos_id> <use_df2> <use_suf> <temp> <seed> <csv_prompt_ids>

#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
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

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <trunk.gguf> <ple.gguf> <dflash2.pack> --stdin\n", argv[0]);
        return 1;
    }
    std::string trunk = argv[1];
    std::string ple   = argv[2];
    std::string df2   = argv[3];

    q4::Qwen4Model model;
    std::string err;
    if (!model.load(trunk, ple, "", 1.0f, err, /*exp_gpu0=*/128)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 2;
    }

    q4::Qwen4Engine eng;
    eng.init(&model, 4096, true);
    if (!df2.empty() && df2 != "-") {
        if (!eng.init_dflash2(df2, err)) {
            std::fprintf(stderr, "DFlash2 load failed: %s\n", err.c_str());
            return 3;
        }
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string op, id;
        iss >> op >> id;

        if (op == "PARITY") {
            int max_toks = 128;
            int32_t eos_id = 248045;
            std::string csv;
            iss >> max_toks >> eos_id >> csv;
            auto prompt = parse_csv(csv);

            // 1. Reference non-speculative greedy (exact same batched path, T=1, 0 speculation -> proves 0-diff spec!)
            q4::SamplingParams sp;
            sp.temperature = 0.0f;
            q4::SpecStats st_nospec;
            auto ref_gen = eng.generate_speculative(prompt, max_toks, sp, false, false, eos_id, st_nospec, false);

            // Also measure T=1 CUDA Graph decode speed
            eng.reset_sequence();
            q4::StepResult last;
            for (size_t i = 0; i < prompt.size(); ++i) {
                last = eng.step_token(prompt[i], i + 1 == prompt.size(), nullptr);
            }
            int32_t tok = last.next_token;
            int t1_n = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < max_toks; ++i) {
                if (tok == eos_id || tok == 248044 || tok == 248046) break;
                t1_n++;
                if (i + 1 == max_toks) break;
                tok = eng.step_token(tok, true, nullptr).next_token;
            }
            double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double ref_tps = (t1_n > 1) ? (double(t1_n - 1) * 1000.0 / ref_ms) : 0.0;

            // 2. Speculative greedy (DFlash2 + Wide-64 SuffixDrafter, adaptive T in {4,6,8})
            q4::SpecStats st;
            auto spec_gen = eng.generate_speculative(prompt, max_toks, sp, true, true, eos_id, st, true);

            // 3. Also run Fixed-T8 DFlash2 for A/B comparison
            q4::SpecStats st_fix;
            auto spec_fix = eng.generate_speculative(prompt, max_toks, sp, true, true, eos_id, st_fix, false);

            auto check_exact = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
                size_t mn = std::min(a.size(), b.size());
                for (size_t i = 0; i < mn; ++i) if (a[i] != b[i]) return int(i);
                return (a.size() == b.size()) ? -1 : int(mn);
            };
            int first_diff = check_exact(ref_gen, spec_gen);
            int fix_diff   = check_exact(ref_gen, spec_fix);
            bool exact = (first_diff < 0 && fix_diff < 0);

            double spec_tps = (st.decode_ms > 0.0 && st.generated_tokens > 1)
                ? (double(st.generated_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
            double fix_tps  = (st_fix.decode_ms > 0.0 && st_fix.generated_tokens > 1)
                ? (double(st_fix.generated_tokens - 1) * 1000.0 / st_fix.decode_ms) : 0.0;
            double avg_acc = (st.verify_steps > 0) ? (double(st.generated_tokens - 1) / double(st.verify_steps)) : 0.0;
            double pf_tps = (st.prefill_ms > 0.0) ? (double(st.prompt_tokens) * 1000.0 / st.prefill_ms) : 0.0;

            std::printf("PARITY %-16s exact=%s (n=%zu d=%d/%d) | T1=%.1f | ADAP=%.1f (%.2fx) | FIX8=%.1f (%.2fx) "
                        "| acc=%.2f (df2=%d suf=%d) | pf=%.0f | d=%.1f v=%.1f c=%.1fms\n",
                        id.c_str(), exact ? "PASS" : "FAIL", ref_gen.size(), first_diff, fix_diff,
                        ref_tps, spec_tps, ref_tps > 0 ? spec_tps / ref_tps : 0.0,
                        fix_tps, ref_tps > 0 ? fix_tps / ref_tps : 0.0,
                        avg_acc, st.dflash2_steps, st.suffix_steps, pf_tps,
                        st.draft_ms, st.verify_ms, st.commit_ms);
            std::fflush(stdout);
        } else if (op == "BENCH") {
            int max_toks = 160, use_df2 = 1, use_suf = 1;
            int32_t eos_id = 248045;
            float temp = 0.0f;
            uint64_t seed = 42;
            std::string csv;
            iss >> max_toks >> eos_id >> use_df2 >> use_suf >> temp >> seed >> csv;
            auto prompt = parse_csv(csv);

            q4::SamplingParams sp;
            sp.temperature = temp;
            sp.top_p = (temp > 0.0f) ? 0.90f : 1.0f;
            sp.min_p = (temp > 0.0f) ? 0.05f : 0.0f;
            sp.seed  = seed;
            sp.explicit_seed = true;
            q4::SpecStats st;
            auto gen = eng.generate_speculative(prompt, max_toks, sp, use_df2 != 0, use_suf != 0, eos_id, st);

            double spec_tps = (st.decode_ms > 0.0 && st.generated_tokens > 1)
                ? (double(st.generated_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
            double avg_acc = (st.verify_steps > 0) ? (double(st.generated_tokens - 1) / double(st.verify_steps)) : 0.0;
            double pf_tps = (st.prefill_ms > 0.0) ? (double(st.prompt_tokens) * 1000.0 / st.prefill_ms) : 0.0;

            std::printf("BENCH  %-18s temp=%.2f gen=%zu | SPEC=%.1f tok/s | avg_acc=%.2f (df2=%d suf=%d) "
                        "| pf=%.0f tok/s | draft=%.1fms ver=%.1fms com=%.1fms | IDS:",
                        id.c_str(), temp, gen.size(), spec_tps, avg_acc, st.dflash2_steps, st.suffix_steps,
                        pf_tps, st.draft_ms, st.verify_ms, st.commit_ms);
            for (size_t i = 0; i < std::min<size_t>(gen.size(), 16); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
            std::printf("\n");
            std::fflush(stdout);
        }
    }

    eng.destroy();
    model.destroy();
    return 0;
}
