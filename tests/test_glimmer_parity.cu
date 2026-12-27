// End-to-end Muse-Glimmer-1.5-30B-NVFP4 smoke, parity & throughput benchmark
// Tests TP=1 and TP=2, T=1 CUDA-graphed decode, T=16 graphed verify, and T=512 prefill.
#include "glimmer/glimmer_engine.hpp"
#include "glimmer/glimmer_model.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace glimmer;

static void print_top5(const char* label, const std::vector<float>& logits) {
    std::vector<std::pair<float, int32_t>> top(5, {-1e30f, -1});
    for (int i = 0; i < int(logits.size()); ++i) {
        float v = logits[size_t(i)];
        if (v > top[4].first) {
            top[4] = {v, i};
            for (int j = 4; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }
    std::printf("  %s top-5:", label);
    for (auto& p : top) std::printf(" %d(%.3f)", p.second, p.first);
    std::printf("\n");
}

static bool run_mode(const std::string& model_dir, int tp, int dev0, int dev1,
                     const std::vector<int32_t>& prompt, std::vector<float>& out_first_logits) {
    std::printf("\n==================== TP=%d (GPU %d%s) ====================\n",
                tp, dev0, tp == 2 ? (std::string(",") + std::to_string(dev1)).c_str() : "");

    GlimmerModel model;
    std::string err;
    if (!model.load(model_dir, tp, dev0, dev1, err)) {
        std::fprintf(stderr, "Model load FAILED: %s\n", err.c_str());
        std::exit(1);
    }

    GlimmerEngine engine;
    if (!engine.init(&model, /*max_seq=*/32768, /*use_graphs=*/true, /*max_slots=*/2)) {
        std::fprintf(stderr, "Engine init FAILED\n");
        std::exit(1);
    }
    std::printf("  Prefill flags: tc_prefill=%d tc_local_prefill=%d df2_prefill_skip=%d\n",
                engine.tc_prefill() ? 1 : 0,
                engine.tc_local_prefill() ? 1 : 0,
                engine.df2_prefill_skip() ? 1 : 0);

    int sid = engine.alloc_slot();
    q4::SamplingParams sp{};
    sp.temperature = 0.0f;
    q4::FastRng rng(42);

    // 1. Step-by-step T=1 prefill to get ground-truth logits at end of prompt
    std::vector<float> logits_t1;
    for (int i = 0; i < int(prompt.size()); ++i) {
        if (i + 1 == int(prompt.size())) {
            engine.forward_logits_single(sid, prompt[size_t(i)], logits_t1);
        } else {
            engine.step_slot(sid, prompt[size_t(i)], sp, rng);
        }
    }
    print_top5("T=1 step ", logits_t1);
    out_first_logits = logits_t1;

    // 2. Compare against batched prefill_slot on same prompt
    bool all_ok = true;
    for (float v : logits_t1) {
        if (!std::isfinite(v)) { all_ok = false; break; }
    }
    engine.reset_slot(sid);
    GlimmerStepResult pr = engine.prefill_slot(sid, prompt.data(), int(prompt.size()), sp, rng);
    const int t1_argmax = int(std::max_element(logits_t1.begin(), logits_t1.end()) - logits_t1.begin());
    const bool prefill_ok = (!pr.out_of_kv && pr.next_token == t1_argmax);
    all_ok &= prefill_ok;
    std::printf("  Prefill next_token=%d (T=1 argmax=%d) -> %s\n",
                pr.next_token, t1_argmax, prefill_ok ? "MATCH" : "DIFF");

    // 3. Generate 64 greedy tokens via CUDA-graphed T=1 and measure tok/s!
    std::vector<int32_t> gen;
    int32_t cur = pr.next_token;
    gen.push_back(cur);
    // Warmup 1 step (captures graph if not already captured)
    cur = engine.step_slot(sid, cur, sp, rng).next_token;
    gen.push_back(cur);

    auto t0 = std::chrono::steady_clock::now();
    constexpr int N_GEN = 64;
    for (int i = 0; i < N_GEN; ++i) {
        cur = engine.step_slot(sid, cur, sp, rng).next_token;
        gen.push_back(cur);
    }
    double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  T=1 CUDA-Graph Decode: %d tok in %.1f ms -> %.2f tok/s (%.2f ms/tok)\n",
                N_GEN, gen_ms, N_GEN * 1000.0 / gen_ms, gen_ms / N_GEN);

    std::printf("  Generated IDs:");
    for (int i = 0; i < std::min<int>(32, int(gen.size())); ++i) std::printf(" %d", gen[size_t(i)]);
    std::printf("\n");

    // 4. Verify T=16 parity & latency against the exact generated tokens!
    engine.reset_slot(sid);
    engine.prefill_slot(sid, prompt.data(), int(prompt.size()), sp, rng);
    int32_t ver_arg[16] = {};
    // Warmup capture for T=16
    bool ver_ok = engine.verify_greedy(sid, gen.data(), 16, ver_arg);
    int match16 = 0;
    for (int i = 0; i < 16; ++i) {
        if (ver_arg[i] == gen[size_t(i + 1)]) match16++;
    }
    all_ok &= (ver_ok && match16 == 16);
    auto vt0 = std::chrono::steady_clock::now();
    constexpr int V_ITERS = 20;
    for (int it = 0; it < V_ITERS; ++it) {
        ver_ok &= engine.verify_greedy(sid, gen.data(), 16, ver_arg);
    }
    all_ok &= ver_ok;
    double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vt0).count() / V_ITERS;
    std::printf("  T=16 CUDA-Graph Verify: %d/16 exact match vs T=1 | %.2f ms/step (if 7 acc -> %.0f tok/s!)\n",
                match16, v_ms, 7.0 * 1000.0 / v_ms);

    // 5. Prefill throughput benchmark (T=512 & T=2048)
    for (int plen : {kPrefillChunkMax, 2048}) {
        std::vector<int32_t> pbuf(static_cast<size_t>(plen));
        for (int i = 0; i < plen; ++i) pbuf[size_t(i)] = prompt[size_t(i % prompt.size())];
        engine.reset_slot(sid);
        engine.clear_prefix_cache();
        auto pt0 = std::chrono::steady_clock::now();
        const auto prefill = engine.prefill_slot(sid, pbuf.data(), plen, sp, rng);
        double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();
        if (prefill.out_of_kv) {
            std::fprintf(stderr, "Prefill ran out of KV space at %d tokens\n", plen);
            all_ok = false;
            break;
        }
        std::printf("  Prefill pp%d: %.1f ms -> %.1f tok/s\n", plen, p_ms, plen * 1000.0 / p_ms);
        if (engine.tc_prefill() || engine.tc_local_prefill()) {
            pbuf.push_back(prompt[size_t(plen) % prompt.size()]);
            const auto step = engine.step_slot(sid, pbuf.back(), sp, rng);
            engine.reset_slot(sid);
            engine.clear_prefix_cache();
            const auto full = engine.prefill_slot(sid, pbuf.data(), plen + 1, sp, rng);
            const bool match = !step.out_of_kv && !full.out_of_kv && full.next_token == step.next_token;
            std::printf("  Prefill %d vs %d + decode: %s\n", plen + 1, plen, match ? "MATCH" : "DIFF");
            all_ok &= match;
        }
    }

    engine.destroy();
    model.destroy();
    return all_ok;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("SILEX_GLIMMER_MODEL");
    std::string model_dir = (argc > 1) ? argv[1] : (env_model ? env_model : "");
    if (model_dir.empty()) {
        std::fprintf(stderr,
            "Usage: %s <model_dir> [only_tp=0|1|2] [prompt_ids...]\n"
            "  (or set SILEX_GLIMMER_MODEL)\n",
            argv[0]);
        return 1;
    }
    int only_tp = (argc > 2) ? std::atoi(argv[2]) : 0; // 0 = both TP=2 and TP=1

    int n_dev = 0;
    Q4_CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    const char* env_gpu = std::getenv("SILEX_GPU_ID");
    int tp1_dev = (env_gpu && *env_gpu) ? std::atoi(env_gpu) : 0;
    if (tp1_dev < 0 || tp1_dev >= n_dev) tp1_dev = 0;

    // Prompt tokens (pass via argv[3..] or default BOS + simple tokens)
    std::vector<int32_t> prompt;
    if (argc > 3) {
        for (int i = 3; i < argc; ++i) prompt.push_back(std::atoi(argv[i]));
    } else {
        prompt = {200000, 9906, 11, 1268, 527, 499, 30}; // placeholder if none given
    }

    bool ok = true;
    std::vector<float> logits_tp2, logits_tp1;
    if (only_tp == 0 || only_tp == 2) ok &= run_mode(model_dir, 2, 0, 1, prompt, logits_tp2);
    if (only_tp == 0 || only_tp == 1) ok &= run_mode(model_dir, 1, tp1_dev, tp1_dev, prompt, logits_tp1);

    if (!logits_tp2.empty() && !logits_tp1.empty()) {
        double max_abs = 0.0, sse = 0.0, ssr = 0.0;
        for (size_t i = 0; i < logits_tp1.size(); ++i) {
            double d = double(logits_tp2[i]) - double(logits_tp1[i]);
            max_abs = std::max(max_abs, std::fabs(d));
            sse += d * d;
            ssr += double(logits_tp1[i]) * double(logits_tp1[i]);
        }
        int a1 = int(std::max_element(logits_tp1.begin(), logits_tp1.end()) - logits_tp1.begin());
        int a2 = int(std::max_element(logits_tp2.begin(), logits_tp2.end()) - logits_tp2.begin());
        double rel_l2 = std::sqrt(sse / std::max(ssr, 1e-30));
        std::printf("\n=== TP=2 vs TP=1 Logits Parity ===\n");
        std::printf("  argmax: TP1=%d TP2=%d (%s) | max_abs=%.4f rel_l2=%.5f\n",
                    a1, a2, a1 == a2 ? "MATCH" : "MISMATCH", max_abs, rel_l2);
        if (a1 != a2 || !std::isfinite(rel_l2)) ok = false;
    }
    return ok ? 0 : 1;
}
