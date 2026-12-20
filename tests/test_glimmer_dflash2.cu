// Muse-Glimmer-1.5-30B NVFP4 + Native NVFP4 DFlash-2 Speculative Decoding Test & Benchmark
// Verifies 100% greedy exactness (speculative == T=1) and measures draft/verify/commit ms & tok/s!
#include "glimmer/glimmer_dflash2.hpp"
#include "glimmer/glimmer_engine.hpp"
#include "glimmer/glimmer_model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace glimmer;

int main(int argc, char** argv) {
    const char* env_model = std::getenv("SILEX_GLIMMER_MODEL");
    const char* env_draft = std::getenv("SILEX_GLIMMER_DRAFT");
    std::string model_dir = (argc > 1) ? argv[1] : (env_model ? env_model : "");
    std::string df2_dir   = (argc > 2) ? argv[2] : (env_draft ? env_draft : "");
    if (model_dir.empty() || df2_dir.empty()) {
        std::fprintf(stderr,
            "Usage: %s <model_dir> <dflash2_dir> [tp=2] [max_gen=256] [prompt_ids...]\n"
            "  (or set SILEX_GLIMMER_MODEL and SILEX_GLIMMER_DRAFT)\n",
            argv[0]);
        return 1;
    }
    int tp = (argc > 3) ? std::atoi(argv[3]) : 2;
    int max_gen = (argc > 4) ? std::atoi(argv[4]) : 256;

    std::vector<int32_t> prompt;
    for (int i = 5; i < argc; ++i) prompt.push_back(std::atoi(argv[i]));
    if (prompt.empty()) {
        prompt = {200000, 954, 7963, 323, 11698, 373};
    }

    GlimmerModel model;
    std::string err;
    int n_dev = 0;
    Q4_CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    const char* env_gpu = std::getenv("SILEX_GPU_ID");
    int tp1_dev = (env_gpu && *env_gpu) ? std::atoi(env_gpu) : 0;
    if (tp1_dev < 0 || tp1_dev >= n_dev) tp1_dev = 0;
    int dev0 = (tp == 2) ? 0 : tp1_dev;
    int dev1 = (tp == 2) ? 1 : dev0;
    if (!model.load(model_dir, tp, dev0, dev1, err)) {
        std::fprintf(stderr, "Model load FAILED: %s\n", err.c_str());
        return 1;
    }

    GlimmerEngine engine;
    if (!engine.init(&model, /*max_seq=*/32768, /*use_graphs=*/true, /*max_slots=*/2)) {
        std::fprintf(stderr, "Engine init FAILED\n");
        return 1;
    }
    if (!engine.init_dflash2(df2_dir, err)) {
        std::fprintf(stderr, "DFlash2 load FAILED: %s\n", err.c_str());
        return 1;
    }

    int sid = engine.alloc_slot();
    q4::SamplingParams sp{};
    sp.temperature = 0.0f;
    q4::FastRng rng(42);

    // 1. Reference T=1 greedy rollout (first 64 tokens for exact parity check)
    const int ref_n = std::min(max_gen, 64);
    std::vector<int32_t> ref_toks;
    GlimmerStepResult pr = engine.prefill_slot(sid, prompt.data(), int(prompt.size()), sp, rng);
    int32_t cur = pr.next_token;
    ref_toks.push_back(cur);
    for (int i = 1; i < ref_n; ++i) {
        cur = engine.step_slot(sid, cur, sp, rng).next_token;
        ref_toks.push_back(cur);
    }

    // 2. DFlash-2 + Suffix speculative rollout (warmup 1 step to capture CUDA graphs, then time!)
    auto run_spec = [&](bool use_suffix, const char* label) {
        engine.reset_slot(sid);
        GlimmerStepResult p0 = engine.prefill_slot(sid, prompt.data(), int(prompt.size()), sp, rng);
        std::vector<int32_t> gen;
        gen.push_back(p0.next_token);
        int32_t anchor = p0.next_token;

        // Warmup 1 step so CUDA graphs are instantiated before timing
        auto w_toks = engine.step_speculative(sid, anchor, 15, sp, rng, true, use_suffix, nullptr);
        for (int32_t t : w_toks) gen.push_back(t);
        anchor = gen.back();

        q4::SpecStats st{};
        auto t0 = std::chrono::steady_clock::now();
        while (int(gen.size()) < max_gen) {
            auto step_toks = engine.step_speculative(sid, anchor, 15, sp, rng, true, use_suffix, &st);
            bool hit_eos = false;
            for (int32_t t : step_toks) {
                gen.push_back(t);
                if (t == GlimmerConfig::kEosId || t == GlimmerConfig::kEotId) { hit_eos = true; break; }
                if (int(gen.size()) >= max_gen) break;
            }
            anchor = gen.back();
            if (hit_eos) break;
        }
        double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int timed_toks = int(gen.size()) - (1 + int(w_toks.size()));

        int exact_match = 0;
        int chk_n = std::min(int(ref_toks.size()), int(gen.size()));
        for (int i = 0; i < chk_n; ++i) {
            if (gen[size_t(i)] == ref_toks[size_t(i)]) exact_match++;
            else break;
        }
        double avg_toks_per_step = st.verify_steps > 0 ? double(timed_toks) / st.verify_steps : 0.0;
        double acc_rate = st.draft_proposed > 0 ? 100.0 * double(st.draft_accepted) / st.draft_proposed : 0.0;
        std::printf("\n=== [%s | TP=%d] ===\n", label, tp);
        std::printf("  Exact prefix match vs T=1 : %d/%d\n", exact_match, chk_n);
        std::printf("  Timed tokens              : %d in %.1f ms -> %.2f tok/s\n",
                    timed_toks, total_ms, timed_toks * 1000.0 / std::max(total_ms, 0.001));
        std::printf("  Steps / avg tok/step      : %d steps (df2=%d, suf=%d) | %.2f tok/step (acc=%.1f%%, %d/%d)\n",
                    st.verify_steps, st.dflash2_steps, st.suffix_steps, avg_toks_per_step, acc_rate,
                    st.draft_accepted, st.draft_proposed);
        if (st.verify_steps > 0) {
            std::printf("  Per-step breakdown        : draft=%.2f ms | verify=%.2f ms | commit=%.2f ms\n",
                        st.draft_ms / st.verify_steps, st.verify_ms / st.verify_steps, st.commit_ms / st.verify_steps);
        }
        std::printf("  First 32 gen IDs:");
        for (int i = 0; i < std::min<int>(32, int(gen.size())); ++i) std::printf(" %d", gen[size_t(i)]);
        std::printf("\n");
        return exact_match == chk_n;
    };

    bool ok = true;
    ok &= run_spec(/*use_suffix=*/false, "DFlash-2 only");
    ok &= run_spec(/*use_suffix=*/true,  "DFlash-2 + Suffix");

    engine.destroy();
    model.destroy();
    return ok ? 0 : 1;
}
