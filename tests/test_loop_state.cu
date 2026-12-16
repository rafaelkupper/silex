#include "engine.hpp"
#include "sparse_parity_common.hpp"

#include <array>
#include <stdexcept>

namespace {
using namespace q4;
using Floats = std::vector<float>;
using Tokens = std::vector<int32_t>;
using Config = Qwen4Config;
constexpr int kClose = 248069;
constexpr int kSteps = 5;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void append(Floats& dest, const float* src, int count) {
    if (!count) return;
    auto offset = dest.size();
    dest.resize(offset + count);
    Q4_CUDA_CHECK(cudaMemcpy(dest.data() + offset, src, count * sizeof(float), cudaMemcpyDeviceToHost));
}

struct Snapshot {
    Floats stock, repeat, logits;
};

Floats read_logits(const Qwen4Engine& engine, int row) {
    Floats result;
    for (int rank : {0, 1}) {
        const auto& gpu = SparseParityProbe::rank(engine, rank);
        Q4_CUDA_CHECK(cudaSetDevice(rank));
        constexpr int shard = Config::kVocab / 2;
        append(result, gpu.b_lm_logits + row * shard, shard);
    }
    return result;
}

Snapshot read_state(const Qwen4Engine& engine, int sid, int row, bool two_pass) {
    Snapshot result;
    if (row >= 0) result.logits = read_logits(engine, row);
    const auto& slot = SparseParityProbe::slot(engine, sid);
    int pos = slot.pos - 1;
    int phys = slot.pages.at(pos / kKvPageSize) * kKvPageSize + pos % kKvPageSize;
    for (int rank : {0, 1}) {
        const auto& gpu = SparseParityProbe::rank(engine, rank);
        Q4_CUDA_CHECK(cudaSetDevice(rank));
        for (int pass = 0; pass <= int(two_pass); ++pass) {
            auto& bank = pass ? result.repeat : result.stock;
            for (int g = 0; g < 12; ++g) {
                int index = (pass ? 30 : 9) + g;
                append(bank, gpu.slot_gdn_conv[sid][index], 3 * Config::kGdnLocalQKV);
                append(bank, gpu.slot_gdn_ssm[sid][index],
                       Config::kGdnLocalVHeads * Config::kSsmStateDim * Config::kSsmStateDim);
            }
            for (int q = 0; q < 4; ++q) {
                int index = (pass ? 10 : 3) + q;
                append(bank, gpu.slot_idx_tail[sid][index], (slot.pos % 4) * kIdxDim);
                std::array<int8_t, Config::kHeadDim> bytes;
                for (const auto* pool : {gpu.qsa_k_qs[index], gpu.qsa_v_qs[index]}) {
                    Q4_CUDA_CHECK(cudaMemcpy(bytes.data(), pool + phys * bytes.size(),
                                             bytes.size(), cudaMemcpyDeviceToHost));
                    bank.insert(bank.end(), bytes.begin(), bytes.end());
                }
            }
        }
    }
    return result;
}

void compare(const char* label, const Floats& actual, const Floats& expected) {
    require(!actual.empty() && actual.size() == expected.size(), "incomplete state");
    double norm = 0, diff = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        double delta = double(actual[i]) - expected[i];
        norm += double(expected[i]) * expected[i];
        diff += delta * delta;
    }
    auto error = std::sqrt(diff / norm);
    std::printf("%s relative_l2=%.9g\n", label, error);
    require(norm > 0 && std::isfinite(error) && error < 1e-4, label);
}

struct Request {
    Tokens prompt;
    std::array<int32_t, kSteps> forced;
    SamplingParams sampling;
};

void check_close(const Qwen4Engine& engine, int sid, int row, bool expected) {
    require(SparseParityProbe::slot(engine, sid).after_think == expected, "wrong per-slot closing state");
    for (int rank : {0, 1}) {
        Q4_CUDA_CHECK(cudaSetDevice(rank));
        uint8_t flag = 0;
        const auto* flags = SparseParityProbe::rank(engine, rank).loop_coda_rows;
        Q4_CUDA_CHECK(cudaMemcpy(&flag, flags + row, sizeof(flag), cudaMemcpyDeviceToHost));
        require(flag == expected, "wrong per-token coda scaling");
    }
}

int prefill(Qwen4Engine& engine, int passes, const Request& request, FastRng& rng) {
    int sid = engine.alloc_slot(passes);
    require(sid >= 0, "no slot");
    const auto& tokens = request.prompt;
    auto first = engine.prefill_slot(sid, tokens.data(), int(tokens.size()), nullptr, 0, request.sampling, rng);
    require(!first.out_of_kv && first.next_token >= 0 && engine.slot_pos(sid) == int(tokens.size()), "prefill");
    if (passes == 2) check_close(engine, sid, 0, tokens.back() == kClose);
    return sid;
}

struct FirstStep {
    Snapshot prefill;
    int32_t first;
    Tokens continuation;
};

FirstStep first_speculative_step(Qwen4Engine& engine, const Tokens& prompt) {
    SamplingParams sampling{0.6f, 0.95f, 0.05f, 0, 1215, true};
    FastRng rng(sampling.seed);
    int sid = engine.alloc_slot(1);
    require(sid == 0, "expected the draft slot");
    auto start = engine.prefill_slot(sid, prompt.data(), int(prompt.size()), nullptr, 0, sampling, rng);
    require(!start.out_of_kv && start.next_token >= 0, "sampled one-pass prefill");
    auto state = read_state(engine, sid, 0, false);
    SpecStats stats{};
    auto next = engine.step_slot0_speculative(start.next_token, 7, sampling, rng, true, false, &stats);
    require(!next.empty() && stats.dflash2_steps == 1, "draft step");
    engine.free_slot(sid);
    return {std::move(state), start.next_token, std::move(next)};
}

void check_mixed_passes(Qwen4Engine& engine, const Request (&cases)[2]) {
    Request rows[] = {cases[0], cases[1]};
    rows[0].prompt.resize(33);
    rows[1].prompt.resize(64);
    const int passes[] = {2, 1};
    const int32_t forced[] = {kClose, 42};
    const SamplingParams sampling[] = {rows[0].sampling, rows[1].sampling};
    FastRng seeds[] = {FastRng(119), FastRng(320)};
    FastRng rngs[] = {seeds[0], seeds[1]};
    int ids[2];
    int32_t outputs[2];
    for (int i : {1, 0}) ids[i] = prefill(engine, passes[i], rows[i], rngs[i]);
    require(engine.decode_slots_ragged(ids, forced, 2, sampling, rngs, outputs), "mixed-pass decode");
    check_close(engine, ids[0], 0, true);
    Snapshot mixed[2];
    for (int i : {0, 1}) {
        require(engine.slot_pos(ids[i]) == int(rows[i].prompt.size()) + 1, "mixed-pass position");
        mixed[i] = read_state(engine, ids[i], -1, passes[i] == 2);
        engine.free_slot(ids[i]);
    }
    for (int i : {0, 1}) {
        int sid = prefill(engine, passes[i], rows[i], seeds[i]);
        int32_t next;
        require(engine.decode_slots_ragged(&sid, forced + i, 1, sampling + i, seeds + i, &next), "solo decode");
        require(next >= 0 && next == outputs[i], "mixed-pass next token");
        auto solo = read_state(engine, sid, -1, passes[i] == 2);
        compare("mixed-pass stock state", mixed[i].stock, solo.stock);
        if (passes[i] == 2) compare("mixed-pass refinement state", mixed[i].repeat, solo.repeat);
        engine.free_slot(sid);
    }
}

void check(Qwen4Engine& engine, bool dynamic, const char* replay_path) {
    using Probe = SparseParityProbe;
    const auto& gpu = Probe::rank(engine, 0);
    require(std::size(gpu.slot_gdn_conv[0]) >= 42 && std::size(gpu.slot_gdn_ssm[0]) >= 42
            && std::size(gpu.slot_idx_tail[0]) >= 14 && std::size(gpu.qsa_k_qs) >= 14
            && std::size(gpu.qsa_v_qs) >= 14, "missing independent refinement state");
    int pages = engine.free_kv_pages();
    Request cases[2] = {
        {read_i32_bin_file("tests/fixtures/real_python_2601.bin"), {17, 82, 35, 95, 63}, {0.6f, 0.95f, 0.05f}},
        {read_i32_bin_file("tests/fixtures/real_cpp_2560.bin"), {42, kClose, 43, 61, 16}, {}},
    };
    for (int i : {0, 1}) {
        auto& tokens = cases[i].prompt;
        size_t length = i ? 258 : 2049;
        require(tokens.size() >= length, "missing token fixture");
        tokens.resize(length);
        require(std::find(tokens.begin(), tokens.end(), kClose) == tokens.end(), "unexpected closing token");
    }
    cases[0].prompt.back() = kClose;
    Tokens replay_input = replay_path ? read_i32_bin_file(replay_path)
                                      : Tokens(cases[0].prompt.begin(), cases[0].prompt.begin() + 230);
    require(!replay_input.empty(), "missing sampled prompt");
    auto before = first_speculative_step(engine, replay_input);

    int slots[2];
    FastRng rngs[] = {FastRng(119), FastRng(320)};
    SamplingParams params[] = {cases[0].sampling, cases[1].sampling};
    for (int i : {0, 1}) {
        FastRng stock_rng = rngs[i];
        int sid = prefill(engine, 1, cases[i], stock_rng);
        auto stock = read_state(engine, sid, -1, false);
        engine.free_slot(sid);
        slots[i] = prefill(engine, 2, cases[i], rngs[i]);
        const auto state = read_state(engine, slots[i], -1, true);
        compare("T=1 vs stock pass", state.stock, stock.stock);
        require(state.stock != state.repeat, "identical pass state");
    }

    std::array<Snapshot, 2> together;
    std::array<Floats, 2> first_logits;
    for (int step = 0; step < kSteps; ++step) {
        int32_t tokens[] = {cases[0].forced[step], cases[1].forced[step]};
        int32_t outputs[2];
        require(engine.decode_slots_ragged(slots, tokens, 2, params, rngs, outputs), "batched decode");
        for (int i : {0, 1}) {
            check_close(engine, slots[i], i, i == 0 || step >= 1);
            require(engine.slot_pos(slots[i]) == int(cases[i].prompt.size()) + step + 1 && outputs[i] >= 0,
                    "batched token position");
            if (step == 0) first_logits[i] = read_logits(engine, i);
            if (step == kSteps - 1) together[i] = read_state(engine, slots[i], i, true);
        }
    }
    for (int sid : slots) engine.free_slot(sid);
    require(engine.free_kv_pages() == pages, "page leak after batch");

    auto replay = [&](int start, int count) {
        int ids[2];
        FastRng replay_rng[] = {FastRng(119), FastRng(320)};
        for (int i = start + count - 1; i >= start; --i) {
            ids[i] = prefill(engine, 2, cases[i], replay_rng[i]);
        }
        for (int step = 0; step < kSteps; ++step) {
            int32_t tokens[] = {cases[0].forced[step], cases[1].forced[step]};
            int32_t outputs[2];
            require(engine.decode_slots_ragged(ids + start, tokens + start, count, params + start,
                                               replay_rng + start, outputs), "replay decode");
            for (int i = start; i < start + count; ++i) {
                require(outputs[i - start] >= 0, "missing replay output");
                check_close(engine, ids[i], i - start, i == 0 || step >= 1);
                if (step == 0) compare("first logits", read_logits(engine, i - start), first_logits[i]);
            }
        }
        for (int i = start; i < start + count; ++i) {
            auto single = read_state(engine, ids[i], i - start, true);
            compare("stock state", single.stock, together[i].stock);
            compare("refinement state", single.repeat, together[i].repeat);
            compare("final logits", single.logits, together[i].logits);
            engine.free_slot(ids[i]);
        }
        require(engine.free_kv_pages() == pages, "page leak after reuse");
    };

    if (dynamic) {
        std::puts("Batch replay with swapped slots, dynamic expert assignment");
        replay(0, 2);
    } else {
        std::puts("Individual replay, fixed expert assignment");
        replay(1, 1);
        replay(0, 1);
    }
    check_mixed_passes(engine, cases);
    auto after = first_speculative_step(engine, replay_input);
    compare("one-pass prefill after reuse", after.prefill.stock, before.prefill.stock);
    compare("one-pass logits after reuse", after.prefill.logits, before.prefill.logits);
    require(before.first == after.first && before.continuation == after.continuation, "draft after reuse");
    require(engine.free_kv_pages() == pages, "page leak after mixed-pass replay");
}
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "Usage: test_loop_state <trunk> <ple> <draft> <adapter> [prompt.i32]\n");
        return 2;
    }
    q4::Qwen4Model model;
    q4::Qwen4Engine engine;
    std::string error;
    if (!model.load(argv[1], argv[2], "", 1.f, error, 122) ||
        !engine.init(&model, 131072, true, 16) ||
        !engine.init_dflash2(argv[3], error) || !engine.init_loop_adapter(argv[4], error)) {
        std::fprintf(stderr, "Model initialization failed: %s\n", error.c_str());
        return 2;
    }
    int rc = 0;
    try {
        check(engine, model.gpu[0].ep_sh_lo < model.gpu[0].ep_sh_hi, argc == 6 ? argv[5] : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        rc = 1;
    }
    engine.destroy();
    model.destroy();
    if (!rc) std::puts("Loop state tests passed");
    return rc;
}
