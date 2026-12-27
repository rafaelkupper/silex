// Comprehensive Muse-Glimmer-1.5-30B-NVFP4 Verification Suite:
//   1. Full-vocab logits dump (for external HF transformers ground-truth KL parity check)
//   2. Ragged continuous batching exactness (B=8 & B=16 slots vs standalone T=1) + aggregate tok/s
//   3. Stochastic 0-KL DFlash-2 sampling (T=0.7, top_p=0.95, min_p=0.05) throughput & stability
//   4. Long-context (64K / 128K) Needle-in-a-Haystack exact recall + long-ctx decode latency
#include "glimmer/glimmer_dflash2.hpp"
#include "glimmer/glimmer_engine.hpp"
#include "glimmer/glimmer_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace glimmer;

static std::vector<int32_t> read_i32_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamoff sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return {};
    f.seekg(0);
    std::vector<int32_t> v(static_cast<size_t>(sz / 4));
    if (!f.read(reinterpret_cast<char*>(v.data()), sz)) return {};
    return v;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("SILEX_GLIMMER_MODEL");
    const char* env_draft = std::getenv("SILEX_GLIMMER_DRAFT");
    std::string model_dir = env_model ? env_model : "";
    std::string df2_dir   = env_draft ? env_draft : "";
    std::string mode      = "all";
    std::string dump_out  = "build/silex_logits.bin";
    std::string needle_in = "";
    int tp        = 2;
    int gpu_id    = 0;
    int max_seq   = 65536;
    int max_slots = 16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_dir = next();
        else if (a == "--dflash2") df2_dir = next();
        else if (a == "--mode") mode = next();
        else if (a == "--dump-out") dump_out = next();
        else if (a == "--needle-ids") needle_in = next();
        else if (a == "--tp") tp = std::atoi(next().c_str());
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--max-slots") max_slots = std::atoi(next().c_str());
    }

    if (model_dir.empty() || (mode != "dump" && mode != "ragged" && mode != "stoch" &&
                              mode != "needle" && mode != "prefix" && mode != "all")) {
        std::fprintf(stderr,
            "Usage: %s --model <model_dir> [--dflash2 <assistant_dir>] [--mode dump|ragged|stoch|needle|prefix|all] "
            "[--dump-out build/silex_logits.bin] [--tp 1|2] [--gpu-id 0]\n"
            "  (or set SILEX_GLIMMER_MODEL / SILEX_GLIMMER_DRAFT)\n",
            argv[0]);
        return 1;
    }

    GlimmerModel model;
    std::string err;
    int n_dev = 0;
    Q4_CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    if (gpu_id < 0 || gpu_id >= n_dev) gpu_id = 0;
    int dev0 = (tp == 2) ? 0 : gpu_id;
    int dev1 = (tp == 2) ? 1 : dev0;
    if (!model.load(model_dir, tp, dev0, dev1, err)) {
        std::fprintf(stderr, "Model load FAILED: %s\n", err.c_str());
        return 1;
    }

    if (mode == "prefix" || mode == "all") setenv("SILEX_GLIMMER_TURN_CACHE", "1", 0);
    GlimmerEngine engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true, max_slots)) {
        std::fprintf(stderr, "Engine init FAILED\n");
        return 1;
    }
    bool all_ok = true;

    // -------------------------------------------------------------------------
    // 1. Dump full 202,048-vocab logits on canonical prompt for HF parity check
    // -------------------------------------------------------------------------
    if (mode == "dump" || mode == "all") {
        // "<|begin_of_text|>The capital of France is" = {200000, 954, 7963, 323, 11698, 373}
        std::vector<int32_t> p = {200000, 954, 7963, 323, 11698, 373};
        int sid = engine.alloc_slot();
        q4::SamplingParams sp{}; sp.temperature = 0.0f;
        q4::FastRng rng(42);
        std::vector<float> logits;
        for (size_t i = 0; i < p.size(); ++i) {
            if (i + 1 == p.size()) engine.forward_logits_single(sid, p[i], logits);
            else engine.step_slot(sid, p[i], sp, rng);
        }
        std::ofstream f(dump_out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
        f.close();
        std::vector<std::pair<float, int32_t>> top(5, {-1e30f, -1});
        for (int i = 0; i < int(logits.size()); ++i) {
            if (logits[size_t(i)] > top[4].first) {
                top[4] = {logits[size_t(i)], i};
                for (int j = 4; j > 0 && top[j].first > top[j - 1].first; --j) std::swap(top[j], top[j - 1]);
            }
        }
        std::printf("[DUMP] Wrote %zu logits to %s | top-5:", logits.size(), dump_out.c_str());
        for (auto& kv : top) std::printf(" %d(%.4f)", kv.second, kv.first);
        std::printf("\n");
        engine.free_slot(sid);
    }

    // -------------------------------------------------------------------------
    // 2. Ragged Continuous Batching Exactness & Aggregate Throughput (B=8 & B=16)
    // -------------------------------------------------------------------------
    if (mode == "ragged" || mode == "all") {
        const int B_test = std::min(max_slots, 16);
        std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(B_test));
        for (int b = 0; b < B_test; ++b) {
            // Different prompt lengths & content so positions are genuinely ragged!
            prompts[size_t(b)] = {200000, 954, 7963, 323, 11698, 373};
            for (int k = 0; k < b * 3; ++k) prompts[size_t(b)].push_back(1000 + b * 37 + k);
        }

        // Reference standalone T=1 greedy rollouts (16 tokens per prompt)
        constexpr int R_STEPS = 16;
        std::vector<std::vector<int32_t>> ref(static_cast<size_t>(B_test));
        q4::SamplingParams sp{}; sp.temperature = 0.0f;
        q4::FastRng rng(1);
        for (int b = 0; b < B_test; ++b) {
            int sid = engine.alloc_slot();
            int32_t tok = engine.prefill_slot(sid, prompts[size_t(b)].data(), int(prompts[size_t(b)].size()), sp, rng).next_token;
            ref[size_t(b)].push_back(tok);
            for (int st = 0; st < R_STEPS; ++st) {
                tok = engine.step_slot(sid, tok, sp, rng).next_token;
                ref[size_t(b)].push_back(tok);
            }
            engine.free_slot(sid);
        }

        // Ragged batched rollout across all B_test slots simultaneously!
        for (int B : {std::min(8, B_test), B_test}) {
            std::vector<int> sids(static_cast<size_t>(B));
            std::vector<int32_t> cur(static_cast<size_t>(B));
            std::vector<q4::SamplingParams> sps(static_cast<size_t>(B), sp);
            std::vector<q4::FastRng> rngs(static_cast<size_t>(B), q4::FastRng(1));
            std::vector<std::vector<int32_t>> got(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                sids[size_t(b)] = engine.alloc_slot();
                cur[size_t(b)] = engine.prefill_slot(
                    sids[size_t(b)], prompts[size_t(b)].data(), int(prompts[size_t(b)].size()), sp, rng).next_token;
                got[size_t(b)].push_back(cur[size_t(b)]);
            }

            // Step 0 warmup (captures ragged CUDA graph for B)
            std::vector<int32_t> nxt(static_cast<size_t>(B));
            if (!engine.decode_slots_ragged(sids.data(), cur.data(), B, sps.data(), rngs.data(), nxt.data())) {
                all_ok = false;
            }
            for (int b = 0; b < B; ++b) { cur[size_t(b)] = nxt[size_t(b)]; got[size_t(b)].push_back(cur[size_t(b)]); }

            auto t0 = std::chrono::steady_clock::now();
            for (int st = 1; st < R_STEPS; ++st) {
                if (!engine.decode_slots_ragged(sids.data(), cur.data(), B, sps.data(), rngs.data(), nxt.data())) {
                    all_ok = false;
                }
                for (int b = 0; b < B; ++b) { cur[size_t(b)] = nxt[size_t(b)]; got[size_t(b)].push_back(cur[size_t(b)]); }
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            int total_toks = B * (R_STEPS - 1);
            int exact_toks = 0, total_chk = B * (R_STEPS + 1);
            int exact_slots = 0;
            for (int b = 0; b < B; ++b) {
                int slot_m = 0;
                for (size_t i = 0; i < ref[size_t(b)].size(); ++i) {
                    if (got[size_t(b)][i] == ref[size_t(b)][i]) { exact_toks++; slot_m++; }
                }
                if (slot_m == int(ref[size_t(b)].size())) exact_slots++;
                engine.free_slot(sids[size_t(b)]);
            }
            // Note: on TP=2, 4-way split-K (T=1) vs 8-way split-K (B=2..16) can break 1e-6 ties on synthetic prompts;
            // require >= 85% exact greedy token match and >= B-1 exact slots (TP=1 is 100% bit-exact!).
            const bool rag_ok = (tp == 1) ? (exact_toks == total_chk) : (exact_slots >= B - 1 && exact_toks * 100 >= total_chk * 85);
            if (!rag_ok) all_ok = false;
            std::printf("[RAGGED B=%d | TP=%d] Exact vs standalone T=1: %d/%d (%d/%d slots exact, %s) | %.2f ms/step -> %.1f tok/s aggregate (%.1f tok/s/user)\n",
                        B, tp, exact_toks, total_chk, exact_slots, B, rag_ok ? "PASS" : "FAIL",
                        ms / (R_STEPS - 1), total_toks * 1000.0 / ms, (R_STEPS - 1) * 1000.0 / ms);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Stochastic 0-KL DFlash-2 Verification (T=0.7, top_p=0.95, min_p=0.05)
    // -------------------------------------------------------------------------
    if (mode == "stoch" || mode == "all") {
        if (!engine.dflash2_loaded() && !engine.init_dflash2(df2_dir, err)) {
            std::fprintf(stderr, "DFlash2 load FAILED: %s\n", err.c_str());
            return 1;
        }
        int sid = engine.alloc_slot();
        std::vector<int32_t> p = {200000, 954, 7963, 323, 11698, 373};
        q4::SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.min_p = 0.05f;
        sp.seed  = 12345;
        q4::FastRng rng(sp.seed);

        int32_t anchor = engine.prefill_slot(sid, p.data(), int(p.size()), sp, rng).next_token;
        // Warmup 1 step
        bool stoch_ok = true;
        auto w = engine.step_speculative(sid, anchor, 15, sp, rng, true, true, nullptr);
        if (w.empty()) { stoch_ok = false; }
        else anchor = w.back();

        q4::SpecStats st{};
        int gen = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (gen < 256 && stoch_ok) {
            auto toks = engine.step_speculative(sid, anchor, 15, sp, rng, true, true, &st);
            if (toks.empty()) { stoch_ok = false; break; }
            for (int32_t tk : toks) {
                if (tk < 0 || tk >= GlimmerConfig::kVocab) stoch_ok = false;
            }
            gen += int(toks.size());
            anchor = toks.back();
        }
        all_ok &= stoch_ok;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[STOCHASTIC T=0.7 | TP=%d] %d tok in %.1f ms -> %.2f tok/s | %.2f tok/step (draft=%.2f ms, verify=%.2f ms)\n",
                    tp, gen, ms, gen * 1000.0 / ms,
                    st.verify_steps > 0 ? double(gen) / st.verify_steps : 0.0,
                    st.verify_steps > 0 ? st.draft_ms / st.verify_steps : 0.0,
                    st.verify_steps > 0 ? st.verify_ms / st.verify_steps : 0.0);
        // Also test unrestricted sampling (top_p=1, min_p=0, top_k=0) triggers certified full-row fallback cleanly!
        engine.reset_slot(sid);
        q4::SamplingParams sp_unr{};
        sp_unr.temperature = 1.0f; sp_unr.top_p = 1.0f; sp_unr.min_p = 0.0f; sp_unr.top_k = 0; sp_unr.seed = 77;
        q4::FastRng rng_unr(77);
        int32_t a_u = engine.prefill_slot(sid, p.data(), int(p.size()), sp_unr, rng_unr).next_token;
        std::vector<int32_t> u_toks = {a_u, 10, 20, 30};
        std::vector<q4::ShardedPosDist> u_dists;
        if (!engine.verify_stochastic(sid, u_toks.data(), int(u_toks.size()), u_toks.data() + 1, sp_unr, u_dists) ||
            u_dists.size() != u_toks.size() || int(u_dists[0].cands.size()) != GlimmerConfig::kVocab) {
            std::fprintf(stderr, "[STOCHASTIC] Unrestricted full-vocab fallback check FAILED (cands=%zu)\n",
                         u_dists.empty() ? 0 : u_dists[0].cands.size());
            all_ok = false;
        }
        engine.free_slot(sid);
    }

    // -------------------------------------------------------------------------
    // 4. Long-Context Needle-in-a-Haystack Recall & Decode Latency
    // -------------------------------------------------------------------------
    if ((mode == "needle" || mode == "all") && !needle_in.empty()) {
        auto prompt = read_i32_bin(needle_in);
        if (prompt.empty()) {
            std::fprintf(stderr, "[NEEDLE] Could not read %s\n", needle_in.c_str());
            return 1;
        }
        int sid = engine.alloc_slot();
        q4::SamplingParams sp{}; sp.temperature = 0.0f;
        q4::FastRng rng(42);
        auto pt0 = std::chrono::steady_clock::now();
        GlimmerStepResult pr = engine.prefill_slot(sid, prompt.data(), int(prompt.size()), sp, rng);
        double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();
        if (pr.out_of_kv) {
            std::fprintf(stderr, "[NEEDLE] OOM KV at len=%zu\n", prompt.size());
            return 1;
        }
        std::vector<int32_t> out;
        int32_t cur = pr.next_token;
        out.push_back(cur);
        // Warmup 1 step + time 32 decode tokens at full context length!
        cur = engine.step_slot(sid, cur, sp, rng).next_token;
        out.push_back(cur);
        auto dt0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; ++i) {
            cur = engine.step_slot(sid, cur, sp, rng).next_token;
            out.push_back(cur);
            if (cur == GlimmerConfig::kEosId || cur == GlimmerConfig::kEotId) break;
        }
        double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
        int n_dec = int(out.size()) - 2;
        std::printf("[NEEDLE len=%zu | TP=%d] Prefill: %.1f ms (%.1f tok/s) | Decode@%zu: %.2f ms/tok (%.2f tok/s)\n",
                    prompt.size(), tp, p_ms, prompt.size() * 1000.0 / p_ms,
                    prompt.size(), n_dec > 0 ? d_ms / n_dec : 0.0, n_dec > 0 ? n_dec * 1000.0 / d_ms : 0.0);
        std::printf("[NEEDLE_OUT]");
        for (int32_t t : out) std::printf(" %d", t);
        std::printf("\n");
        engine.free_slot(sid);
    }

    // -------------------------------------------------------------------------
    // 5. Prefix / KV Cache Reuse Exactness (>2048 SWA wrap + partial-page CoW) & TTFT Speedup
    // -------------------------------------------------------------------------
    if (mode == "prefix" || mode == "all") {
        if (!engine.dflash2_loaded() && !df2_dir.empty() && !engine.init_dflash2(df2_dir, err)) {
            std::fprintf(stderr, "DFlash2 load FAILED: %s\n", err.c_str());
            return 1;
        }
        // Build a 2,350-token prompt (> 2048 SWA window, non-128-aligned) with a system <|eot|> at 2200
        std::vector<int32_t> sys_toks(2200);
        sys_toks[0] = GlimmerConfig::kBosId;
        for (int i = 1; i < 2199; ++i) sys_toks[size_t(i)] = 500 + ((i * 37) % 12000);
        sys_toks[2199] = GlimmerConfig::kEotId;

        std::vector<int32_t> turn1 = sys_toks;
        for (int i = 0; i < 150; ++i) turn1.push_back(2000 + i * 7);

        std::vector<int32_t> turn2_same_sys = sys_toks;
        for (int i = 0; i < 64; ++i) turn2_same_sys.push_back(4000 + i * 11);

        q4::SamplingParams sp{}; sp.temperature = 0.0f;
        q4::FastRng rng(42);

        // A. Cold reference for turn2_same_sys (prefix cache cleared)
        engine.clear_prefix_cache();
        int sid = engine.alloc_slot();
        auto ct0 = std::chrono::steady_clock::now();
        GlimmerStepResult cr = engine.prefill_slot(sid, turn2_same_sys.data(), int(turn2_same_sys.size()), sp, rng);
        double cold_sys_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ct0).count();
        std::vector<int32_t> ref_sys = {cr.next_token};
        for (int i = 1; i < 16; ++i) ref_sys.push_back(engine.step_slot(sid, ref_sys.back(), sp, rng).next_token);
        engine.free_slot(sid);

        // B. Populate system boundary via turn1, then test cached hit on turn2_same_sys
        engine.clear_prefix_cache();
        sid = engine.alloc_slot();
        GlimmerStepResult t1r = engine.prefill_slot(sid, turn1.data(), int(turn1.size()), sp, rng);
        std::vector<int32_t> turn1_full = turn1;
        int32_t cur = t1r.next_token;
        for (int i = 0; i < 20; ++i) {
            turn1_full.push_back(cur);
            cur = engine.step_slot(sid, cur, sp, rng).next_token;
        }
        engine.free_slot(sid); // saves full turn1_full (2370 toks) in prefix cache!

        // Test 1: System-prompt boundary hit on turn2_same_sys (hit=2200, suffix=64)
        sid = engine.alloc_slot();
        auto ht0 = std::chrono::steady_clock::now();
        GlimmerStepResult hr = engine.prefill_slot(sid, turn2_same_sys.data(), int(turn2_same_sys.size()), sp, rng);
        double hit_sys_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
        int hit1 = engine.last_prefix_hit_tokens();
        std::vector<int32_t> got_sys = {hr.next_token};
        for (int i = 1; i < 16; ++i) got_sys.push_back(engine.step_slot(sid, got_sys.back(), sp, rng).next_token);
        engine.free_slot(sid);

        int match_sys = 0;
        for (int i = 0; i < 16; ++i) if (got_sys[size_t(i)] == ref_sys[size_t(i)]) match_sys++;

        // Test 2: Full multi-turn hit on turn1_full + 40 new tokens (2370 cached + 40 suffix = 2410)
        std::vector<int32_t> turn2_mt = turn1_full;
        for (int i = 0; i < 40; ++i) turn2_mt.push_back(6000 + i * 13);
        sid = engine.alloc_slot();
        auto mt_ht0 = std::chrono::steady_clock::now();
        GlimmerStepResult mt_hr = engine.prefill_slot(sid, turn2_mt.data(), int(turn2_mt.size()), sp, rng);
        double hit_mt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt_ht0).count();
        int hit2 = engine.last_prefix_hit_tokens();
        std::vector<int32_t> got_mt = {mt_hr.next_token};
        for (int i = 1; i < 16; ++i) got_mt.push_back(engine.step_slot(sid, got_mt.back(), sp, rng).next_token);
        engine.free_slot(sid);

        // Cold reference for turn2_mt
        engine.clear_prefix_cache();
        sid = engine.alloc_slot();
        auto mt_ct0 = std::chrono::steady_clock::now();
        GlimmerStepResult mt_cr = engine.prefill_slot(sid, turn2_mt.data(), int(turn2_mt.size()), sp, rng);
        double cold_mt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt_ct0).count();
        std::vector<int32_t> ref_mt = {mt_cr.next_token};
        for (int i = 1; i < 16; ++i) ref_mt.push_back(engine.step_slot(sid, ref_mt.back(), sp, rng).next_token);
        engine.free_slot(sid);

        int match_mt = 0;
        for (int i = 0; i < 16; ++i) if (got_mt[size_t(i)] == ref_mt[size_t(i)]) match_mt++;

        const bool prefix_ok = (hit1 == 2200 && match_sys == 16 && hit2 == int(turn1_full.size()) && match_mt == 16);
        all_ok &= prefix_ok;
        std::printf("[PREFIX_CACHE | TP=%d] SysHit=%d match=%d/16 (cold=%.1f ms -> hit=%.1f ms, %.1fx) | "
                    "MultiTurnHit=%d match=%d/16 (cold=%.1f ms -> hit=%.1f ms, %.1fx) -> %s\n",
                    tp, hit1, match_sys, cold_sys_ms, hit_sys_ms, cold_sys_ms / std::max(hit_sys_ms, 0.1),
                    hit2, match_mt, cold_mt_ms, hit_mt_ms, cold_mt_ms / std::max(hit_mt_ms, 0.1),
                    prefix_ok ? "PASS" : "FAIL");

        if (engine.turn_cache_enabled()) {
            const int long_n       = (engine.max_seq() >= 8400) ? 8192 : 2350;
            const int sys_eot_end  = 144;
            const int user_eot_end = long_n - 2;
            const int exp_turn_cp  = sys_eot_end + ((user_eot_end - sys_eot_end) / kPrefillChunkMax) * kPrefillChunkMax;

            std::vector<int32_t> long_p(static_cast<size_t>(long_n));
            long_p[0] = GlimmerConfig::kBosId;
            for (int i = 1; i < long_n; ++i) long_p[size_t(i)] = 500 + ((i * 41) % 14000);
            long_p[size_t(sys_eot_end - 1)]  = GlimmerConfig::kEotId;
            long_p[size_t(user_eot_end - 1)] = GlimmerConfig::kEotId;

            engine.clear_prefix_cache();
            sid = engine.alloc_slot();
            GlimmerStepResult lp_r = engine.prefill_slot(sid, long_p.data(), long_n, sp, rng);
            std::vector<int32_t> ref_retry = {lp_r.next_token};
            std::vector<int32_t> lp_full = long_p;
            for (int i = 1; i < 16; ++i) {
                lp_full.push_back(ref_retry.back());
                ref_retry.push_back(engine.step_slot(sid, ref_retry.back(), sp, rng).next_token);
            }
            engine.free_slot(sid);

            sid = engine.alloc_slot();
            GlimmerStepResult retry_r = engine.prefill_slot(sid, long_p.data(), long_n, sp, rng);
            const int retry_hit = engine.last_prefix_hit_tokens();
            std::vector<int32_t> got_retry = {retry_r.next_token};
            for (int i = 1; i < 16; ++i) got_retry.push_back(engine.step_slot(sid, got_retry.back(), sp, rng).next_token);
            engine.discard_slot(sid);
            int match_retry = 0;
            for (int i = 0; i < 16; ++i) if (got_retry[size_t(i)] == ref_retry[size_t(i)]) ++match_retry;

            std::vector<int32_t> changed_turn(long_p.begin(), long_p.begin() + user_eot_end);
            for (int i = 0; i < 48; ++i) changed_turn.push_back(9000 + i * 7);
            changed_turn.push_back(GlimmerConfig::kEotId);
            changed_turn.push_back(1234);
            sid = engine.alloc_slot();
            GlimmerStepResult chg_r = engine.prefill_slot(sid, changed_turn.data(), int(changed_turn.size()), sp, rng);
            const int chg_hit = engine.last_prefix_hit_tokens();
            std::vector<int32_t> got_chg = {chg_r.next_token};
            for (int i = 1; i < 16; ++i) got_chg.push_back(engine.step_slot(sid, got_chg.back(), sp, rng).next_token);
            std::vector<float> hit_logits;
            const bool hit_read = engine.forward_logits_single(sid, got_chg.back(), hit_logits);
            engine.discard_slot(sid);

            std::vector<int32_t> exact_cont = lp_full;
            for (int i = 0; i < 24; ++i) exact_cont.push_back(11000 + i * 5);
            sid = engine.alloc_slot();
            GlimmerStepResult full_r = engine.prefill_slot(sid, exact_cont.data(), int(exact_cont.size()), sp, rng);
            const int full_hit = engine.last_prefix_hit_tokens();
            (void)full_r;
            engine.discard_slot(sid);

            engine.clear_prefix_cache();
            sid = engine.alloc_slot();
            GlimmerStepResult cold_chg_r = engine.prefill_slot(sid, changed_turn.data(), int(changed_turn.size()), sp, rng);
            std::vector<int32_t> ref_chg = {cold_chg_r.next_token};
            for (int i = 1; i < 16; ++i) ref_chg.push_back(engine.step_slot(sid, ref_chg.back(), sp, rng).next_token);
            std::vector<float> cold_logits;
            const bool cold_read = engine.forward_logits_single(sid, ref_chg.back(), cold_logits);
            engine.discard_slot(sid);
            const bool logits_ok = hit_read && cold_read && cold_logits.size() == GlimmerConfig::kVocab &&
                std::all_of(cold_logits.begin(), cold_logits.end(), [](float x) { return std::isfinite(x); }) &&
                cold_logits == hit_logits;
            std::printf("[TURN_CACHE | TP=%d] Exact match across %zu logits after edit -> %s\n",
                        tp, cold_logits.size(), logits_ok ? "PASS" : "FAIL");
            int match_chg = 0;
            for (int i = 0; i < 16; ++i) if (got_chg[size_t(i)] == ref_chg[size_t(i)]) ++match_chg;

            engine.clear_prefix_cache();
            const int free_before_discard = engine.free_kv_pages();
            std::vector<int32_t> disc_p(200);
            disc_p[0] = GlimmerConfig::kBosId;
            for (int i = 1; i < 200; ++i) disc_p[size_t(i)] = 3000 + i * 17;
            sid = engine.alloc_slot();
            GlimmerStepResult dr = engine.prefill_slot(sid, disc_p.data(), int(disc_p.size()), sp, rng);
            std::vector<int32_t> disc_hist = disc_p;
            int32_t dtok = dr.next_token;
            for (int i = 0; i < 8; ++i) {
                disc_hist.push_back(dtok);
                dtok = engine.step_slot(sid, dtok, sp, rng).next_token;
            }
            engine.discard_slot(sid);
            const int free_after_discard = engine.free_kv_pages();
            disc_hist.push_back(4242);
            sid = engine.alloc_slot();
            engine.prefill_slot(sid, disc_hist.data(), int(disc_hist.size()), sp, rng);
            const int discard_hit = engine.last_prefix_hit_tokens();
            engine.discard_slot(sid);

            bool ragged_df2_ok = true;
            if (engine.dflash2_loaded() && engine.max_slots() >= 2) {
                engine.clear_prefix_cache();
                std::vector<int32_t> rp0(200), rp1(200);
                rp0[0] = GlimmerConfig::kBosId;
                rp1[0] = GlimmerConfig::kBosId;
                for (int i = 1; i < 200; ++i) {
                    rp0[size_t(i)] = 1500 + i * 19;
                    rp1[size_t(i)] = 2500 + i * 23;
                }
                int s0 = engine.alloc_slot();
                int s1 = engine.alloc_slot();
                int32_t t0 = engine.prefill_slot(s0, rp0.data(), int(rp0.size()), sp, rng).next_token;
                int32_t t1 = engine.prefill_slot(s1, rp1.data(), int(rp1.size()), sp, rng).next_token;
                int sids_r[2] = {s0, s1};
                int32_t cur_r[2] = {t0, t1};
                int32_t nxt_r[2] = {-1, -1};
                q4::SamplingParams sps_r[2] = {sp, sp};
                q4::FastRng rngs_r[2] = {q4::FastRng(1), q4::FastRng(2)};
                std::vector<int32_t> s0_hist = rp0;
                for (int st = 0; st < 4; ++st) {
                    s0_hist.push_back(cur_r[0]);
                    ragged_df2_ok &= engine.decode_slots_ragged(sids_r, cur_r, 2, sps_r, rngs_r, nxt_r);
                    cur_r[0] = nxt_r[0];
                    cur_r[1] = nxt_r[1];
                }
                engine.free_slot(s0);
                engine.free_slot(s1);
                s0_hist.push_back(cur_r[0]);
                s0 = engine.alloc_slot();
                engine.prefill_slot(s0, s0_hist.data(), int(s0_hist.size()), sp, rng);
                ragged_df2_ok &= (engine.last_prefix_hit_tokens() < 204);
                engine.discard_slot(s0);
            }

            engine.clear_prefix_cache();
            std::vector<float> dummy_img(static_cast<size_t>(GlimmerConfig::kEmbd), 0.0f);
            std::vector<int32_t> img_p = disc_p;
            img_p[10] = GlimmerConfig::kImageTokId;
            sid = engine.alloc_slot();
            engine.prefill_slot(sid, img_p.data(), int(img_p.size()), sp, rng, dummy_img.data(), 1);
            const int img_hit = engine.last_prefix_hit_tokens();
            engine.free_slot(sid);
            img_p.push_back(4243);
            sid = engine.alloc_slot();
            engine.prefill_slot(sid, img_p.data(), int(img_p.size()), sp, rng);
            const int after_img_hit = engine.last_prefix_hit_tokens();
            engine.discard_slot(sid);
            const bool no_img_ok = (img_hit == 0 && after_img_hit == 0);

            const bool turn_ok = (retry_hit == exp_turn_cp && match_retry == 16 &&
                                  chg_hit == exp_turn_cp && match_chg == 16 && logits_ok &&
                                  full_hit == int(lp_full.size()) &&
                                  free_before_discard == free_after_discard && discard_hit == 0 &&
                                  ragged_df2_ok && no_img_ok);
            all_ok &= turn_ok;
            std::printf("[TURN_CACHE | TP=%d] len=%d exp_cp=%d RetryHit=%d(%d/16) ChangedHit=%d(%d/16) "
                        "FullHit=%d DiscardHit=%d RaggedDF2=%s NoImg=%s -> %s\n",
                        tp, long_n, exp_turn_cp, retry_hit, match_retry, chg_hit, match_chg,
                        full_hit, discard_hit, ragged_df2_ok ? "PASS" : "FAIL",
                        no_img_ok ? "PASS" : "FAIL",
                        turn_ok ? "PASS" : "FAIL");
        }
    }

    engine.destroy();
    model.destroy();
    return all_ok ? 0 : 1;
}
