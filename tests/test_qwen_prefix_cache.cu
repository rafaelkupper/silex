#if defined(QWEN_PREFIX_TEST_1GPU)
#include "engine_1gpu.hpp"
#else
#include "engine.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace q4;

namespace {

#if defined(QWEN_PREFIX_TEST_1GPU)
using Engine = Qwen4Engine1GPU;
using Model = Qwen4Model1GPU;
#else
using Engine = Qwen4Engine;
using Model = Qwen4Model;
#endif
using Tokens = std::vector<int32_t>;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

Tokens generate(Engine& engine, int sid, const Tokens& prompt, int length, const SamplingParams& sp) {
    require(sid >= 0 && (length == 1 || sid == 0), "invalid slot");
    FastRng rng(sp.seed);
#if defined(QWEN_PREFIX_TEST_1GPU)
    bool oom = false;
    int32_t first = engine.prefill_slot(sid, prompt.data(), prompt.size(), nullptr, 0, sp, rng, &oom);
    require(!oom && first >= 0, "single-GPU prefill failed");
#else
    auto result = engine.prefill_slot(sid, prompt.data(), prompt.size(), nullptr, 0, sp, rng);
    int32_t first = result.next_token;
    require(!result.out_of_kv && first >= 0, "two-GPU prefill failed");
#endif
    Tokens out{first};
    while (int(out.size()) < length) {
        int left = length - int(out.size());
        auto step = engine.step_slot0_speculative(out.back(), std::min(7, left), sp, rng,
                                                   engine.has_dflash2(), true, nullptr);
        require(!step.empty(), "speculative decode stopped early");
        out.insert(out.end(), step.begin(), step.begin() + std::min(left, int(step.size())));
    }
    return out;
}

bool run_suite(Engine& engine, bool loop) {
    const int capacity = engine.free_kv_pages();
    constexpr int checkpoint = 2560;
    constexpr int32_t think_open = 248068, newline = 198;
    Tokens first;
    for (int i = 0; i < 2624; ++i) first.push_back(500 + (i * 37 + 13) % 12000);
    Tokens next = first;
    first.insert(first.end(), {think_open, newline});
    for (int i = 0; i < 80; ++i) next.push_back(2000 + (i * 53 + 7) % 12000);
    next.insert(next.end(), {think_open, newline});

    SamplingParams greedy{};
    greedy.explicit_seed = true;
    SamplingParams sampled = greedy;
    sampled.temperature = 0.7f;
    sampled.top_p = 0.9f;
    sampled.min_p = 0.05f;
    sampled.seed = 424242;
    auto check_free = [&] {
        require(engine.free_kv_pages() == capacity, "pages lost at slot release");
    };
    auto seed = [&](const Tokens& prefix, const SamplingParams& sp) {
        int sid = engine.alloc_slot();
        generate(engine, sid, prefix, 8, sp);
        require(engine.last_prefix_hit_tokens() == 0, "unexpected cache hit on first request");
        engine.free_slot(sid);
        check_free();
    };
    bool ok = true;
    auto compare = [&](const char* name, const Tokens& prefix, const Tokens& prompt, int length,
                       const SamplingParams& sp, int expected) {
        engine.clear_prefix_cache();
        int sid = engine.alloc_slot();
        Tokens ref = generate(engine, sid, prompt, length, sp);
        require(engine.last_prefix_hit_tokens() == 0, "cold reference was cached");
        if (int(prompt.size()) == 2049 || int(prompt.size()) == 2561) {
            engine.free_slot(sid);
            sid = engine.alloc_slot();
            Tokens retry = generate(engine, sid, prompt, length, sp);
            require(engine.last_prefix_hit_tokens() == int(prompt.size()) - 1 - kKvPageSize && retry == ref,
                    "a retry at a one-token page boundary changed the output");
        }
        engine.discard_slot(sid);
        check_free();
        seed(prefix, sp);
        sid = engine.alloc_slot();
        Tokens hit = generate(engine, sid, prompt, length, sp);
        int reused = engine.last_prefix_hit_tokens();
        engine.free_slot(sid);
        check_free();
        int matches = 0;
        for (int i = 0; i < length; ++i) matches += hit[i] == ref[i];
        bool pass = reused == expected && hit == ref;
        std::printf("%s: hit=%d match=%d/%d -> %s\n", name, reused, matches, length, pass ? "PASS" : "FAIL");
        ok &= pass;
    };
    compare("Greedy multi-turn", first, next, 16, greedy, checkpoint);
    Tokens aligned(first.begin(), first.begin() + 2050);
    for (int n : {1, 2}) {
        Tokens tiny(first.begin(), first.begin() + 2048 + n);
        compare(n == 1 ? "One-token suffix" : "Two-token suffix", aligned, tiny, 12, greedy, 2048);
        Tokens shortened(first.begin(), first.begin() + checkpoint + n);
        compare("Truncated inside a prefill batch", first, shortened, 12, greedy, 0);
    }
    Tokens python_length(first.begin(), first.begin() + 2585);
    compare("Short prefill tail", python_length, python_length, 12, greedy, 2432);
    compare("Seeded multi-turn", first, next, 8, sampled, checkpoint);

    auto logits = [&](int expected_hit) {
        int sid = engine.alloc_slot();
        int32_t anchor = generate(engine, sid, next, 1, greedy).front();
        require(engine.last_prefix_hit_tokens() == expected_hit, "unexpected hit before logit check");
        std::vector<float> values(Qwen4Config::kVocab);
        engine.step_token(anchor, true, values.data());
        engine.discard_slot(sid);
        check_free();
        require(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
                "non-finite next-token logits");
        auto [lo, hi] = std::minmax_element(values.begin(), values.end());
        require(*hi > *lo, "empty logit range");
        return values;
    };
    engine.clear_prefix_cache();
    auto cold = logits(0);
    seed(first, greedy);
    require(logits(checkpoint) == cold, "restored next-token logits differ from cold prefill");
    std::printf("Matched all %zu next-token logits after restore\n", cold.size());

    engine.clear_prefix_cache();
    int sid = engine.alloc_slot();
    generate(engine, sid, first, 1, greedy);
    engine.discard_slot(sid);
    check_free();
    sid = engine.alloc_slot();
    generate(engine, sid, next, 1, greedy);
    require(engine.last_prefix_hit_tokens() == 0, "discard published a snapshot");
    engine.discard_slot(sid);
    check_free();

    seed(first, greedy);
    int held = engine.alloc_slot();
    sid = engine.alloc_slot();
    require(held == 0 && sid == 1, "expected two active slots");
    generate(engine, sid, next, 1, greedy);
    require(engine.last_prefix_hit_tokens() == 0, "slot 1 reused the slot 0 snapshot");
    engine.free_slot(sid);
    engine.free_slot(held);
    check_free();
#if defined(QWEN_PREFIX_TEST_2GPU)
    if (loop) {
        sid = engine.alloc_slot(2);
        generate(engine, sid, next, 1, greedy);
        require(engine.last_prefix_hit_tokens() == 0, "two-pass loop reused one-pass state");
        engine.free_slot(sid);
        check_free();
    }
#else
    (void)loop;
#endif
    sid = engine.alloc_slot();
    generate(engine, sid, next, 1, greedy);
    require(engine.last_prefix_hit_tokens() == checkpoint, "bypassed requests damaged the snapshot");
    engine.free_slot(sid);
    check_free();
    std::printf("Discard, slot isolation and page accounting passed (loop tested=%d)\n", int(loop));
    return ok;
}
}

int main(int argc, char** argv) {
    std::string trunk, ple, df2, error;
    int max_seq = 8192;
#if defined(QWEN_PREFIX_TEST_1GPU)
    int gpu = 0;
#else
    std::string adapter;
#endif
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) return 2;
        std::string arg(argv[i]), value(argv[i + 1]);
        if (arg == "--trunk") trunk = value;
        else if (arg == "--ple") ple = value;
        else if (arg == "--dflash2") df2 = value;
        else if (arg == "--max-seq") max_seq = std::stoi(value);
#if defined(QWEN_PREFIX_TEST_1GPU)
        else if (arg == "--gpu-id") gpu = std::stoi(value);
#else
        else if (arg == "--loop-adapter") adapter = value;
#endif
        else {
            std::fprintf(stderr, "Unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    require(!trunk.empty(), "pass --trunk <model> [--ple <path>] [--dflash2 <pack>]");
    setenv("SILEX_PREFIX_CACHE", "1", 0);
    setenv("SILEX_DETERMINISTIC_MOE", "1", 0);
    Model model;
    if (ple == "-") ple.clear();
#if defined(QWEN_PREFIX_TEST_1GPU)
    bool loaded = model.load(trunk, ple, "", 1.0f, gpu, error);
#else
    bool loaded = model.load(trunk, ple, "", 1.0f, error);
#endif
    require(loaded, error.c_str());
    Engine engine;
    require(engine.init(&model, max_seq, true, 2), "engine init failed");
    if (!df2.empty() && df2 != "-") {
        bool ready = engine.init_dflash2(df2, error);
        require(ready && engine.has_dflash2(), error.c_str());
    }
    bool loop = false;
#if defined(QWEN_PREFIX_TEST_2GPU)
    if (!adapter.empty() && adapter != "-") {
        loop = engine.init_loop_adapter(adapter, error);
        require(loop, error.c_str());
    }
#endif
    require(engine.prefix_cache_enabled(), "prefix cache disabled");
    bool ok = run_suite(engine, loop);
    engine.destroy();
    model.destroy();
    return ok ? 0 : 1;
}
