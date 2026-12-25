#include "gguf.hpp"
#include "model_common.hpp"
#include "quant_host.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "spec_driver.hpp"
#include "spec_policy.hpp"
#include "suffix_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace q4;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            g_failures++;                                                             \
            return;                                                                   \
        }                                                                             \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                    \
    do {                                                                              \
        double _a = double(a), _b = double(b);                                        \
        if (std::fabs(_a - _b) > double(tol)) {                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.6f, expected %.6f)\n",      \
                         __FILE__, __LINE__, (msg), _a, _b);                          \
            g_failures++;                                                             \
            return;                                                                   \
        }                                                                             \
    } while (0)

void test_fp16_roundtrip() {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, 65504.0f, 1e-4f, -42.25f};
    for (float v : vals) {
        uint16_t h = f32_to_fp16_bits_host(v);
        float rt = fp16_bits_to_f32(h);
        CHECK_NEAR(rt, v, std::max(1e-3f, std::fabs(v) * 1e-3f), "fp16 roundtrip");
    }
    // Overflow clamps to Inf, underflow flushes to signed zero
    uint16_t inf_h = f32_to_fp16_bits_host(1e9f);
    CHECK(std::isinf(fp16_bits_to_f32(inf_h)), "fp16 overflow should produce Inf");
    uint16_t tiny_h = f32_to_fp16_bits_host(1e-20f);
    CHECK(fp16_bits_to_f32(tiny_h) == 0.0f, "fp16 underflow should produce 0");
    std::printf("[PASS] test_fp16_roundtrip\n");
}

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void test_gguf_synthetic_and_corrupt() {
    const std::string path = "/tmp/silex_unit_test.gguf";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write("GGUF", 4);
        write_u32(f, 3); // version 3
        write_u64(f, 1); // 1 tensor
        write_u64(f, 2); // 2 kv entries

        // KV 0: string general.name = "silex-unit"
        write_str(f, "general.name");
        write_u32(f, 8); // STRING
        write_str(f, "silex-unit");

        // KV 1: uint32 general.alignment = 32
        write_str(f, "general.alignment");
        write_u32(f, 4); // UINT32
        write_u32(f, 32);

        // Tensor 0: "test.w", dims = [32, 2], Q8_0, offset = 0
        write_str(f, "test.w");
        write_u32(f, 2);
        write_u64(f, 32);
        write_u64(f, 2);
        write_u32(f, uint32_t(GgmlType::Q8_0));
        write_u64(f, 0);

        // Align to 32 bytes
        size_t pos = static_cast<size_t>(f.tellp());
        size_t pad = (32 - (pos % 32)) % 32;
        for (size_t i = 0; i < pad; ++i) f.put(0);

        // Write 2 Q8_0 blocks (rows 0 and 1)
        BlockQ8_0 blks[2]{};
        blks[0].d_bits = f32_to_fp16_bits_host(0.5f);
        blks[1].d_bits = f32_to_fp16_bits_host(0.25f);
        for (int i = 0; i < 32; ++i) {
            blks[0].qs[i] = int8_t(i - 16);
            blks[1].qs[i] = int8_t(31 - i);
        }
        f.write(reinterpret_cast<const char*>(blks), sizeof(blks));
    }

    GgufFile gf;
    std::string err;
    CHECK(gf.open(path, err), ("failed to open valid synthetic GGUF: " + err).c_str());
    CHECK(gf.version() == 3, "version == 3");
    CHECK(gf.get_str("general.name") == "silex-unit", "kv string roundtrip");
    CHECK(gf.get_i64("general.alignment") == 32, "kv u32 roundtrip");

    const GgufTensor* t = require_gguf_tensor(gf, "test.w", err, 32, 2);
    CHECK(t != nullptr, "require_gguf_tensor valid dims");
    CHECK(require_gguf_tensor(gf, "test.w", err, 64, 2) == nullptr, "require_gguf_tensor rejects bad ne0");
    CHECK(require_gguf_tensor(gf, "missing", err) == nullptr, "require_gguf_tensor rejects missing tensor");

    int8_t qs[64]{};
    uint16_t ds[2]{};
    CHECK(unpack_gguf_rows_to_soa_q8_checked(t, 0, 2, 32, qs, ds, err), "unpack valid Q8_0 tensor");
    CHECK(ds[0] == f32_to_fp16_bits_host(0.5f), "row 0 scale preserved");
    CHECK(qs[0] == -16 && qs[32] == 31, "row 0 & 1 quants preserved");
    gf.close();
    std::remove(path.c_str());

    // Bad magic must fail cleanly
    const std::string bad_path = "/tmp/silex_unit_bad.gguf";
    {
        std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
        f.write("NOPE0123456789012345678901234567", 32);
    }
    GgufFile bad_gf;
    CHECK(!bad_gf.open(bad_path, err), "bad GGUF magic must fail");
    std::remove(bad_path.c_str());

    // Crafted GGUF with unreasonable tensor count must fail cleanly (no OOM)
    const std::string huge_cnt_path = "/tmp/silex_unit_huge_cnt.gguf";
    {
        std::ofstream f(huge_cnt_path, std::ios::binary | std::ios::trunc);
        f.write("GGUF", 4);
        write_u32(f, 3);
        write_u64(f, 1ULL << 50); // n_tensors
        write_u64(f, 0);          // n_kv
    }
    CHECK(!bad_gf.open(huge_cnt_path, err), "huge n_tensors must fail");
    std::remove(huge_cnt_path.c_str());

    // Crafted GGUF with nd > 8 must fail cleanly
    const std::string bad_nd_path = "/tmp/silex_unit_bad_nd.gguf";
    {
        std::ofstream f(bad_nd_path, std::ios::binary | std::ios::trunc);
        f.write("GGUF", 4);
        write_u32(f, 3);
        write_u64(f, 1);
        write_u64(f, 0);
        write_str(f, "t");
        write_u32(f, 9); // > kMaxGgufTensorDims (8)
        for (int i = 0; i < 9; ++i) write_u64(f, 1);
        write_u32(f, uint32_t(GgmlType::F32));
        write_u64(f, 0);
    }
    CHECK(!bad_gf.open(bad_nd_path, err), "nd > 8 must fail");
    std::remove(bad_nd_path.c_str());

    // Crafted GGUF with dimension multiplication overflow must fail cleanly
    const std::string ovf_dim_path = "/tmp/silex_unit_ovf_dim.gguf";
    {
        std::ofstream f(ovf_dim_path, std::ios::binary | std::ios::trunc);
        f.write("GGUF", 4);
        write_u32(f, 3);
        write_u64(f, 1);
        write_u64(f, 0);
        write_str(f, "ovf");
        write_u32(f, 2);
        write_u64(f, 1ULL << 40);
        write_u64(f, 1ULL << 40);
        write_u32(f, uint32_t(GgmlType::F32));
        write_u64(f, 0);
    }
    CHECK(!bad_gf.open(ovf_dim_path, err), "dim product overflow must fail");
    std::remove(ovf_dim_path.c_str());

    // Crafted GGUF with offset wraparound must fail cleanly
    const std::string wrap_off_path = "/tmp/silex_unit_wrap_off.gguf";
    {
        std::ofstream f(wrap_off_path, std::ios::binary | std::ios::trunc);
        f.write("GGUF", 4);
        write_u32(f, 3);
        write_u64(f, 1);
        write_u64(f, 0);
        write_str(f, "wrap");
        write_u32(f, 1);
        write_u64(f, 4);
        write_u32(f, uint32_t(GgmlType::F32));
        write_u64(f, UINT64_MAX - 8);
        for (int i = 0; i < 64; ++i) f.put(0);
    }
    CHECK(!bad_gf.open(wrap_off_path, err), "offset wraparound must fail");
    std::remove(wrap_off_path.c_str());

    // Crafted GGUF with non-power-of-two general.alignment must fail cleanly
    const std::string bad_align_path = "/tmp/silex_unit_bad_align.gguf";
    {
        std::ofstream f(bad_align_path, std::ios::binary | std::ios::trunc);
        f.write("GGUF", 4);
        write_u32(f, 3);
        write_u64(f, 0);
        write_u64(f, 1);
        write_str(f, "general.alignment");
        write_u32(f, 4);
        write_u32(f, 3); // not power of 2
        for (int i = 0; i < 32; ++i) f.put(0);
    }
    CHECK(!bad_gf.open(bad_align_path, err), "non-power-of-two alignment must fail");
    std::remove(bad_align_path.c_str());

    std::printf("[PASS] test_gguf_synthetic_and_corrupt\n");
}

void test_quant_dequant_and_unpack() {
    // 1. IQ4_XS deterministic check (256 elems = 1 superblock)
    BlockIQ4_XS iq{};
    iq.d = f32_to_fp16_bits_host(1.0f);
    iq.scales_h = 0;
    // Set sub-block 0 ls = 33 => dl = 1.0 * (33 - 32) = 1.0 (low nibble = 1, high bits = 2 => wait: 33 = 0b100001)
    iq.scales_l[0] = 0x01; // ls_lo = 1
    iq.scales_h    = 0x02; // ls_hi = 2 -> ls = (2 << 4) | 1 = 33 => dl = +1.0
    iq.qs[0] = (15u << 4) | 0u; // elem[0] = kHostIQ4NL[0] = -127, elem[16] = kHostIQ4NL[15] = +113
    float out_iq[256]{};
    dequant_iq4_xs_row(&iq, out_iq, 256);
    CHECK_NEAR(out_iq[0], -127.0f, 1e-4f, "IQ4_XS elem 0");
    CHECK_NEAR(out_iq[16], 113.0f, 1e-4f, "IQ4_XS elem 16");

    // 2. Q4_K deterministic check
    BlockQ4_K q4{};
    q4.d    = f32_to_fp16_bits_host(0.5f);
    q4.dmin = f32_to_fp16_bits_host(0.25f);
    q4.scales[0] = 2; // sc1 = 2 -> d1 = 1.0
    q4.scales[4] = 4; // m1  = 4 -> min1 = 1.0
    q4.qs[0] = (7u << 4) | 5u; // l=0 => 1.0 * 5 - 1.0 = 4.0
    float out_q4[256]{};
    dequant_q4_k_row(&q4, out_q4, 256);
    CHECK_NEAR(out_q4[0], 4.0f, 1e-4f, "Q4_K elem 0");

    // 3. Q5_K deterministic check (high bit adds +16)
    BlockQ5_K q5{};
    q5.d    = f32_to_fp16_bits_host(1.0f);
    q5.dmin = f32_to_fp16_bits_host(0.0f);
    q5.scales[0] = 1; // d1 = 1.0
    q5.qs[0] = 3u;
    q5.qh[0] = 1u; // u1 = 1 -> v1 = 3 + 16 = 19
    float out_q5[256]{};
    dequant_q5_k_row(&q5, out_q5, 256);
    CHECK_NEAR(out_q5[0], 19.0f, 1e-4f, "Q5_K elem 0 with qh bit");

    // 4. Q6_K deterministic check
    BlockQ6_K q6{};
    q6.d = f32_to_fp16_bits_host(0.5f);
    q6.scales[0] = 2; // d * sc = 1.0
    q6.ql[0] = 5u;    // low 4 bits = 5
    q6.qh[0] = 2u;    // high 2 bits = 2 -> (2 << 4) | 5 = 37; 37 - 32 = +5
    float out_q6[256]{};
    dequant_q6_k_row(&q6, out_q6, 256);
    CHECK_NEAR(out_q6[0], 5.0f, 1e-4f, "Q6_K elem 0");

    // 5. Unsupported GgmlType must fail loudly (NEVER silent zero-fill!)
    GgufTensor bad_t;
    bad_t.name = "bad.weight";
    bad_t.type = GgmlType::IQ1_S;
    uint8_t dummy[64]{};
    bad_t.data = dummy;
    int8_t dst_qs[32]{};
    uint16_t dst_d[1]{};
    std::string err;
    CHECK(!unpack_gguf_rows_to_soa_q8_checked(&bad_t, 0, 1, 32, dst_qs, dst_d, err),
          "unsupported GgmlType must return false");
    CHECK(err.find("Unsupported GgmlType") != std::string::npos, "error message explains unsupported type");

    // 6. Undersized tensor nbytes must fail cleanly instead of reading OOB
    GgufTensor short_t;
    short_t.name = "short.weight";
    short_t.type = GgmlType::Q8_0;
    short_t.data = dummy;
    short_t.nbytes = 16; // < 34 bytes needed for 1 row of 32 Q8_0
    CHECK(!unpack_gguf_rows_to_soa_q8_checked(&short_t, 0, 1, 32, dst_qs, dst_d, err),
          "undersized tensor nbytes must return false");
    CHECK(err.find("too small") != std::string::npos, "error message explains tensor too small");

    std::printf("[PASS] test_quant_dequant_and_unpack\n");
}

void test_embedding_range_checks() {
    // 4-token tiny vocab, dim=32, Q8_0
    BlockQ8_0 tbl[4]{};
    for (int t = 0; t < 4; ++t) {
        tbl[t].d_bits = f32_to_fp16_bits_host(1.0f);
        for (int i = 0; i < 32; ++i) tbl[t].qs[i] = int8_t(t + 1);
    }
    float out[32]{};
    CHECK(lookup_token_embd_host(reinterpret_cast<const uint8_t*>(tbl), GgmlType::Q8_0, 2, 4, 32, out),
          "valid token id lookup");
    CHECK_NEAR(out[0], 3.0f, 1e-4f, "valid token id value");

    out[0] = 99.0f;
    CHECK(!lookup_token_embd_host(reinterpret_cast<const uint8_t*>(tbl), GgmlType::Q8_0, -1, 4, 32, out),
          "negative token id rejected");
    CHECK(out[0] == 0.0f, "negative token id zero-fills safely");

    out[0] = 99.0f;
    CHECK(!lookup_token_embd_host(reinterpret_cast<const uint8_t*>(tbl), GgmlType::Q8_0, 4, 4, 32, out),
          "OOB token id rejected");
    CHECK(out[0] == 0.0f, "OOB token id zero-fills safely");

    std::printf("[PASS] test_embedding_range_checks\n");
}

void test_suffix_drafter() {
    SuffixDrafter sd;
    // Seed a 40-token pattern then repeat its first 16 tokens -> should draft remaining 24 verbatim!
    std::vector<int32_t> pattern;
    for (int i = 0; i < 40; ++i) pattern.push_back(1000 + i);
    sd.append_batch(pattern.data(), static_cast<int>(pattern.size()));
    sd.append_batch(pattern.data(), 16);

    auto draft = sd.draft(32, 8);
    CHECK(draft.size() == 32, "suffix drafter should propose full 32 continuation tokens");
    for (size_t i = 0; i < 24; ++i) {
        CHECK(draft[i] == pattern[16 + i], "suffix continuation matches verbatim");
    }

    sd.reset();
    CHECK(sd.draft(16, 4).empty(), "reset clears suffix history");
    std::printf("[PASS] test_suffix_drafter\n");
}

void test_speculative_sampler() {
    // 1. Greedy verification: partial accept + full accept bonus
    {
        int32_t tgt[4]   = {10, 20, 99, 40};
        int32_t draft[3] = {10, 20, 30};
        auto dec = SpeculativeSampler::verify_greedy(tgt, draft, 4);
        CHECK(dec.n_draft_accepted == 2, "greedy partial accept count == 2");
        CHECK(dec.accepted_tokens.size() == 3 && dec.accepted_tokens[2] == 99, "greedy correction token == 99");
    }
    {
        int32_t tgt[4]   = {10, 20, 30, 40};
        int32_t draft[3] = {10, 20, 30};
        auto dec = SpeculativeSampler::verify_greedy(tgt, draft, 4);
        CHECK(dec.n_draft_accepted == 3, "greedy full accept count == 3");
        CHECK(dec.accepted_tokens.size() == 4 && dec.accepted_tokens[3] == 40, "greedy bonus token == 40");
    }

    // 2. Stochastic unbiasedness check over 30,000 draws for deterministic draft!
    // Target logits over 3 tokens {0, 1, 2}: [2.0, 1.0, 0.0] at T=1.0
    double z = std::exp(0.0) + std::exp(-1.0) + std::exp(-2.0);
    double true_p[3] = {std::exp(0.0) / z, std::exp(-1.0) / z, std::exp(-2.0) / z};

    ShardedPosDist d0;
    d0.global_max = 2.0f;
    d0.global_sum_exp = z;
    d0.draft_logit = 1.0f; // draft token 1
    d0.cands = {{2.0f, 0}, {1.0f, 1}, {0.0f, 2}};

    ShardedPosDist d1 = d0;
    std::vector<ShardedPosDist> dists = {d0, d1};
    int32_t draft_tok = 1;
    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;

    FastRng rng(12345);
    int counts[3] = {0, 0, 0};
    constexpr int N = 30000;
    for (int i = 0; i < N; ++i) {
        auto dec = SpeculativeSampler::verify_stochastic(dists, &draft_tok, nullptr, 2, sp, rng);
        int32_t tok0 = dec.accepted_tokens[0];
        CHECK(tok0 >= 0 && tok0 < 3, "sampled token in support");
        counts[tok0]++;
    }
    for (int k = 0; k < 3; ++k) {
        double emp = double(counts[k]) / double(N);
        CHECK_NEAR(emp, true_p[k], 0.015, "rejection sampling first-token distribution must be unbiased");
    }

    // 3. Same seed produces identical draw sequence
    FastRng r1(777), r2(777);
    auto a = SpeculativeSampler::verify_stochastic(dists, &draft_tok, nullptr, 2, sp, r1);
    auto b = SpeculativeSampler::verify_stochastic(dists, &draft_tok, nullptr, 2, sp, r2);
    CHECK(a.accepted_tokens == b.accepted_tokens, "FastRng determinism");

    // 4. Full stochastic multi-token proposal q_i (Leviathan/Chen 0-KL proof over 200,000 trials!)
    // Deliberately mismatched 6-token target p (with temp=0.6, top_p=0.95, min_p=0.05) vs proposal q
    {
        SamplingParams sp_code;
        sp_code.temperature = 0.6f;
        sp_code.top_p = 0.95f;
        sp_code.min_p = 0.05f;
        const float inv_t = 1.0f / sp_code.temperature;

        // Target logits over 6 tokens [0..5]
        const float t_logits[6] = {10.0f, 9.7f, 9.2f, 8.7f, 8.1f, 5.0f};
        double sum_e = 0.0;
        for (int k = 0; k < 6; ++k) sum_e += std::exp(double(t_logits[k] - t_logits[0]) * inv_t);

        ShardedPosDist td;
        td.global_max = t_logits[0];
        td.global_sum_exp = sum_e;
        for (int k = 0; k < 6; ++k) td.cands.push_back({t_logits[k], k});

        // Compute exact expected warped target distribution p(0..5)
        double p_exact[6] = {};
        double top1_p = 1.0 / sum_e;
        double cum = 0.0;
        for (int k = 0; k < 6; ++k) {
            double pk = std::exp(double(t_logits[k] - t_logits[0]) * inv_t) / sum_e;
            if (k > 0 && pk < sp_code.min_p * top1_p) break;
            p_exact[k] = pk;
            cum += pk;
            if (cum >= sp_code.top_p) break;
        }
        for (int k = 0; k < 6; ++k) p_exact[k] /= cum;

        // Deliberately mismatched drafter proposal q (shifted mass, includes an out-of-support token 99!)
        DraftDist qd;
        qd.n = 6;
        qd.ids[0] = 1; qd.probs[0] = 0.36f;
        qd.ids[1] = 0; qd.probs[1] = 0.28f;
        qd.ids[2] = 2; qd.probs[2] = 0.16f;
        qd.ids[3] = 3; qd.probs[3] = 0.10f;
        qd.ids[4] = 4; qd.probs[4] = 0.05f;
        qd.ids[5] = 99; qd.probs[5] = 0.05f; // target p(99) == 0 -> must NEVER be accepted!

        double expected_acc = 0.0;
        for (int k = 0; k < 6; ++k) expected_acc += std::min(p_exact[k], double(qd.prob_of(k)));

        std::vector<ShardedPosDist> td2 = {td, td};
        FastRng drng(202601), vrng(202602);
        int emp_counts[6] = {};
        int accepted = 0;
        constexpr int M = 200000;
        for (int trial = 0; trial < M; ++trial) {
            // Sample x ~ q
            float u = drng.uniform();
            float c = 0.0f;
            int32_t x = qd.ids[qd.n - 1];
            for (int k = 0; k < qd.n; ++k) {
                c += qd.probs[k];
                if (u <= c) { x = qd.ids[k]; break; }
            }
            td2[0].draft_logit = (x >= 0 && x < 6) ? t_logits[x] : -1e30f;
            auto dec = SpeculativeSampler::verify_stochastic(td2, &x, nullptr, 2, sp_code, vrng, &qd);
            int32_t tok0 = dec.accepted_tokens[0];
            CHECK(tok0 >= 0 && tok0 < 6, "out-of-support draft token 99 must never be emitted");
            if (tok0 >= 0 && tok0 < 6) emp_counts[tok0]++;
            accepted += dec.n_draft_accepted;
        }
        double tv = 0.0;
        for (int k = 0; k < 6; ++k) {
            double emp = double(emp_counts[k]) / double(M);
            tv += 0.5 * std::fabs(emp - p_exact[k]);
            CHECK_NEAR(emp, p_exact[k], 0.005, "0-KL exact target probability per token");
        }
        CHECK(tv < 0.005, "Total Variation distance vs exact target distribution < 0.005");
        double emp_acc = double(accepted) / double(M);
        CHECK_NEAR(emp_acc, expected_acc, 0.005, "acceptance rate matches sum(min(p, q))");
    }

    // 5. Shortlist exactness certification (reproduces Astra 6.2 stride-8192 counterexample!)
    {
        SamplingParams sp_code;
        sp_code.temperature = 0.6f;
        sp_code.top_p = 0.95f;
        sp_code.min_p = 0.05f;
        const float inv_t = 1.0f / sp_code.temperature;
        const float l5[5] = {0.0f, -0.01f, -0.02f, -0.03f, -0.04f};
        double z5 = 0.0;
        for (int k = 0; k < 5; ++k) z5 += std::exp(double(l5[k]) * inv_t);

        // Incomplete 4-token shortlist (as if 5th token collided on stride 8192 and was dropped)
        ShardedPosDist inc;
        inc.global_max = 0.0f;
        inc.global_sum_exp = z5;
        for (int k = 0; k < 4; ++k) inc.cands.push_back({l5[k], k * 8192});
        CHECK(!SpeculativeSampler::shortlist_is_certified(inc, sp_code),
              "incomplete shortlist with 19.34% missing mass must FAIL certification");

        // Complete 5-token shortlist -> must PASS certification!
        ShardedPosDist full = inc;
        full.cands.push_back({l5[4], 4 * 8192});
        CHECK(SpeculativeSampler::shortlist_is_certified(full, sp_code),
              "complete 5-token shortlist must PASS certification");
    }

    // 6. Exact Block Verification (Sun et al., ICLR 2025) 3-token autoregressive 0-KL joint proof!
    // Autoregressive target p(y0, y1, y2) over 4^3 = 64 triples vs parallel non-autoregressive
    // drafter q(x0)*q(x1)*q(x2) (exactly like DFlash2!). Proves:
    //   (a) Joint TV distance across ALL 64 triples < 0.006 (EXACT 0-KL!), AND
    //   (b) Block Verification strictly beats Token Verification in expected accepted tokens!
    {
        SamplingParams sp1;
        sp1.temperature = 1.0f;
        sp1.top_p = 1.0f;
        sp1.min_p = 0.0f;

        // Autoregressive target logits (4-token vocab {0,1,2,3})
        // Position 0: p0
        const double p0_l[4] = {1.1, 0.7, 0.2, -0.3};
        // Position 1 given y0: sharp/confident target when y0 == 0 or 1!
        const double p1_l[4][4] = {
            {2.4, 0.1, -0.5, -1.0},
            {0.2, 2.2, -0.3, -0.8},
            {-0.4, 0.3, 1.9, 0.1},
            {-0.6, -0.2, 0.4, 1.8},
        };
        // Position 2 given y1:
        const double p2_l[4][4] = {
            {2.5, -0.2, -0.4, -0.9},
            {-0.3, 2.3, 0.0, -0.7},
            {0.1, -0.5, 2.1, -0.4},
            {-0.5, 0.2, -0.3, 2.0},
        };
        auto softmax4 = [](const double l[4], double p[4], ShardedPosDist& out) {
            double mx = l[0];
            for (int k = 1; k < 4; ++k) if (l[k] > mx) mx = l[k];
            double se = 0.0;
            for (int k = 0; k < 4; ++k) se += std::exp(l[k] - mx);
            out.global_max = static_cast<float>(mx);
            out.global_sum_exp = se;
            out.cands.clear();
            for (int k = 0; k < 4; ++k) {
                p[k] = std::exp(l[k] - mx) / se;
                out.cands.push_back({static_cast<float>(l[k]), k});
            }
            std::sort(out.cands.begin(), out.cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        };

        double p0[4], p1[4][4], p2[4][4];
        ShardedPosDist d_p0, d_p1[4], d_p2[4];
        softmax4(p0_l, p0, d_p0);
        for (int a = 0; a < 4; ++a) {
            softmax4(p1_l[a], p1[a], d_p1[a]);
            softmax4(p2_l[a], p2[a], d_p2[a]);
        }

        // Parallel drafter q0, q1, q2 (q0 slightly over-confident on tok 0 -> p0/q0 < 1,
        // while q1, q2 are slightly flatter -> p1/q1 > 1 and p2/q2 > 1 recharge rho!)
        DraftDist q3[3];
        const float q_arr[3][4] = {
            {0.62f, 0.18f, 0.12f, 0.08f},
            {0.42f, 0.30f, 0.16f, 0.12f},
            {0.40f, 0.30f, 0.18f, 0.12f},
        };
        for (int pos = 0; pos < 3; ++pos) {
            q3[pos].n = 4;
            for (int k = 0; k < 4; ++k) { q3[pos].ids[k] = k; q3[pos].probs[k] = q_arr[pos][k]; }
        }

        auto sample_q = [](const DraftDist& q, FastRng& r) -> int32_t {
            float u = r.uniform(), c = 0.0f;
            for (int k = 0; k < q.n; ++k) { c += q.probs[k]; if (u <= c) return q.ids[k]; }
            return q.ids[q.n - 1];
        };
        auto sample_p = [](const double p[4], FastRng& r) -> int32_t {
            double u = double(r.uniform()), c = 0.0;
            for (int k = 0; k < 4; ++k) { c += p[k]; if (u <= c) return k; }
            return 3;
        };

        // Run both Token Verification (mode=0) and Block Verification (mode=1) for 400,000 trials
        // completing every triple (y0, y1, y2) with exact autoregressive target continuation!
        constexpr int M = 400000;
        int counts_blk[64] = {};
        double acc_tok = 0.0, acc_blk = 0.0;
        FastRng rng_t(314159), rng_b(314159);
        for (int mode = 0; mode < 2; ++mode) {
            FastRng& rng_m = (mode == 0) ? rng_t : rng_b;
            for (int trial = 0; trial < M; ++trial) {
                int32_t x[3] = {sample_q(q3[0], rng_m), sample_q(q3[1], rng_m), sample_q(q3[2], rng_m)};
                std::vector<ShardedPosDist> pd(4);
                pd[0] = d_p0;
                pd[1] = d_p1[x[0]];
                pd[2] = d_p2[x[1]];
                pd[3] = d_p0; // dummy bonus dist (we inspect first 3 emitted tokens y0,y1,y2)
                auto dec = SpeculativeSampler::verify_stochastic(pd, x, nullptr, 4, sp1, rng_m, q3, mode);
                if (mode == 0) {
                    acc_tok += dec.n_draft_accepted;
                } else {
                    acc_blk += dec.n_draft_accepted;
                    // Complete the 3-token sequence using exact autoregressive target p
                    int y[3];
                    int have = static_cast<int>(dec.accepted_tokens.size());
                    for (int i = 0; i < std::min(3, have); ++i) y[i] = dec.accepted_tokens[i];
                    if (have < 2) y[1] = sample_p(p1[y[0]], rng_m);
                    if (have < 3) y[2] = sample_p(p2[y[1]], rng_m);
                    counts_blk[(y[0] * 4 + y[1]) * 4 + y[2]]++;
                }
            }
        }
        double tv_joint = 0.0;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                for (int c = 0; c < 4; ++c) {
                    double exact = p0[a] * p1[a][b] * p2[b][c];
                    double emp = double(counts_blk[(a * 4 + b) * 4 + c]) / double(M);
                    tv_joint += 0.5 * std::fabs(emp - exact);
                }
        double mean_tok = acc_tok / double(M);
        double mean_blk = acc_blk / double(M);
        std::printf("       BlockVerify 3-tok joint TV = %.5f | E[acc] tok=%.4f -> blk=%.4f (+%.1f%%)\n",
                    tv_joint, mean_tok, mean_blk, 100.0 * (mean_blk - mean_tok) / mean_tok);
        CHECK(tv_joint < 0.006, "Block Verification 3-token joint TV must be < 0.006 (exact 0-KL!)");
        CHECK(mean_blk > mean_tok + 0.03, "Block Verification must strictly increase expected accepted tokens");
    }

    std::printf("[PASS] test_speculative_sampler\n");
}

void test_q6k_soa_roundtrip_and_bounds() {
    // 1. Round-trip pack_q6_k_row_soa_host -> dequant_q6_k_soa_row_host vs GGML dequant_q6_k_row
    // Use non-FP16-representable base scales so FP16 sub-block scale rounding is genuinely exercised!
    constexpr int K = 512; // 2 Q6_K superblocks
    BlockQ6_K blocks[2]{};
    FastRng rng(987654);
    for (int b = 0; b < 2; ++b) {
        blocks[b].d = f32_to_fp16_bits_host(b == 0 ? 0.0033333f : -0.0071429f);
        for (int i = 0; i < 128; ++i) blocks[b].ql[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        for (int i = 0; i < 64; ++i)  blocks[b].qh[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        for (int i = 0; i < 16; ++i)  blocks[b].scales[i] = static_cast<int8_t>((int(rng.next_u64() % 61) - 30));
    }

    float ref[K]{};
    dequant_q6_k_row(blocks, ref, K);

    std::vector<uint8_t>  soa_qs(K / 2);
    std::vector<uint32_t> soa_qh((K / 32) * 2);
    std::vector<uint32_t> soa_d2(K / 32);
    pack_q6_k_row_soa_host(blocks, K, soa_qs.data(), soa_qh.data(), soa_d2.data());

    float got[K]{};
    dequant_q6_k_soa_row_host(soa_qs.data(), soa_qh.data(), soa_d2.data(), K, got);

    float max_abs = 0.0f;
    for (int i = 0; i < K; ++i) {
        float diff = std::fabs(got[i] - ref[i]);
        if (diff > max_abs) max_abs = diff;
        // FP16 scale rounding is <= 0.1% relative error
        CHECK(diff <= 2e-3f + 2e-3f * std::fabs(ref[i]), "Q6_K SOA roundtrip matches GGML ref");
    }
    CHECK(max_abs > 1e-6f, "non-representable Q6_K scales must actually exercise FP16 sub-block rounding");

    // Verify all 64 signed 6-bit values [-32..31] survive bit packing & sign-extension bit-identically
    BlockQ6_K exact_blk{};
    exact_blk.d = f32_to_fp16_bits_host(1.0f);
    for (int i = 0; i < 16; ++i) exact_blk.scales[i] = 1;
    for (int i = 0; i < 128; ++i) exact_blk.ql[i] = static_cast<uint8_t>((i & 0xF) | (((i + 7) & 0xF) << 4));
    for (int i = 0; i < 64; ++i)  exact_blk.qh[i] = static_cast<uint8_t>((i * 37) & 0xFF);
    float ref2[256]{}, got2[256]{};
    dequant_q6_k_row(&exact_blk, ref2, 256);
    pack_q6_k_row_soa_host(&exact_blk, 256, soa_qs.data(), soa_qh.data(), soa_d2.data());
    dequant_q6_k_soa_row_host(soa_qs.data(), soa_qh.data(), soa_d2.data(), 256, got2);
    for (int i = 0; i < 256; ++i) {
        CHECK(got2[i] == ref2[i], "Q6_K SOA bit-exact when scales are exact FP16 integers");
    }

    // 2. Bounds checker tests (check_gguf_q6k_rows)
    GgufTensor t{};
    t.name = "output.weight";
    t.type = GgmlType::Q6_K;
    t.data = reinterpret_cast<const uint8_t*>(blocks);
    t.nbytes = sizeof(blocks); // 2 blocks = 1 row of 512 or 2 rows of 256
    std::string err;
    CHECK(check_gguf_q6k_rows(&t, 0, 1, 512, err), "valid Q6_K tensor accepted");
    CHECK(check_gguf_q6k_rows(&t, 1, 1, 256, err), "valid Q6_K row slice accepted");
    CHECK(!check_gguf_q6k_rows(&t, 0, 2, 512, err), "truncated Q6_K tensor rejected");
    CHECK(!check_gguf_q6k_rows(&t, 0, 1, 128, err), "misaligned Q6_K cols rejected");
    t.type = GgmlType::Q8_0;
    CHECK(!check_gguf_q6k_rows(&t, 0, 1, 512, err), "non-Q6_K tensor rejected");

    std::printf("[PASS] test_q6k_soa_roundtrip_and_bounds (max_abs=%.6f)\n", max_abs);
}

void test_spec_policy_stopping_time_exactness() {
    // 1. Verify stop-at-first-peak property: changing p7[k] AFTER peak must NOT change chosen k!
    SpecDraftPolicy pol(/*single_gpu=*/false, /*is_q4_moe=*/true);
    // p7[0]=0.95, p7[1]=0.05 (peak at k=1 -> breaks at kk=2 before reading p7[2..6]!)
    float p_low[7]  = {0.95f, 0.05f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    float p_high[7] = {0.95f, 0.05f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    int k1 = pol.choose_k(p_low, 7, /*greedy=*/false, /*adaptive=*/true);
    int k2 = pol.choose_k(p_high, 7, /*greedy=*/false, /*adaptive=*/true);
    CHECK(k1 == 1 && k2 == 1, "stop-at-first-peak must ignore confidences after stopping boundary");

    // 2. Verify online EMA calibration, full-vs-sliced df2_vocab static_dr_ms prior,
    //    deterministic-seed isolation, AND stale-arm exploration
    SpecDraftPolicy pol_full(/*single_gpu=*/false, /*is_q4_moe=*/true, /*df2_vocab=*/0);
    SpecDraftPolicy pol_slice(/*single_gpu=*/false, /*is_q4_moe=*/true, /*df2_vocab=*/65536);
    CHECK_NEAR(pol_full.static_dr_ms(), 1.35f, 1e-4f, "full-vocab default static_dr_ms is 1.35ms");
    CHECK_NEAR(pol_slice.static_dr_ms(), 0.90f, 1e-4f, "sliced-vocab (65536) static_dr_ms is 0.90ms");

    SpecDraftPolicy pol2(/*single_gpu=*/false, /*is_q4_moe=*/true);
    float p_mid[7] = {0.85f, 0.75f, 0.70f, 0.65f, 0.60f, 0.55f, 0.50f};
    int k_det_before = pol2.choose_k(p_mid, 7, /*greedy=*/false, /*adaptive=*/true, /*deterministic=*/true);
    pol2.observe(4, 0.50f, 3.00f); // fast GPU: 3ms at T=4
    CHECK(pol2.dr_ms() < 0.60f && pol2.vr_ms(4) < 3.10f && pol2.vr_ms(8) < 5.0f,
          "EMA calibration anchors curve to observed GPU latency");
    // Spike T=8 to a huge transient outlier, then run 160 steps at T=4:
    pol2.observe(8, 0.50f, 25.0f);
    float spiked_v8 = pol2.vr_ms(8);
    CHECK(spiked_v8 > 8.0f, "transient T=8 spike raises estimate");
    for (int s = 0; s < 160; ++s) pol2.observe(4, 0.50f, 3.00f);
    CHECK(pol2.vr_ms(8) < spiked_v8 * 0.80f, "stale-arm exploration decays unvisited inflated T=8 estimate");
    int k_det_after = pol2.choose_k(p_mid, 7, /*greedy=*/false, /*adaptive=*/true, /*deterministic=*/true);
    CHECK(k_det_before == k_det_after, "deterministic=true ignores EMA timing jitter");

    // 3. 250,000-trial Monte Carlo exactness test for adaptive stopping-time K with
    //    state-dependent p7[j] = max_v q_j(v | d_0..d_{j-1})!
    //    Target p_0, p_1(.|y_0), p_2(.|y_1) over 3 tokens {0,1,2}.
    const double p0[3] = {0.50, 0.35, 0.15};
    const double p1[3][3] = {
        {0.70, 0.20, 0.10},
        {0.25, 0.55, 0.20},
        {0.30, 0.30, 0.40},
    };
    const double p2[3][3] = {
        {0.60, 0.25, 0.15},
        {0.20, 0.65, 0.15},
        {0.40, 0.20, 0.40},
    };
    // State-dependent proposals q_0, q_1(.|d_0), q_2(.|d_1):
    // Note q_1(.|0) has very high top-1 (0.92 -> extends K>=2), q_1(.|2) has low top-1 (0.36 -> stops at K=1)!
    const double q0_p[3] = {0.40, 0.40, 0.20};
    const double q1_p[3][3] = {
        {0.92, 0.05, 0.03},
        {0.35, 0.35, 0.30},
        {0.36, 0.32, 0.32},
    };
    const double q2_p[3][3] = {
        {0.85, 0.10, 0.05},
        {0.34, 0.33, 0.33},
        {0.50, 0.30, 0.20},
    };
    auto make_dist = [](const double probs[3]) {
        ShardedPosDist d;
        d.global_max = 0.0f;
        d.global_sum_exp = 1.0;
        for (int k = 0; k < 3; ++k) d.cands.push_back({float(std::log(probs[k])), k});
        std::sort(d.cands.begin(), d.cands.end(), [](auto& a, auto& b) { return a.first > b.first; });
        return d;
    };
    auto make_q = [](const double probs[3]) {
        DraftDist q{};
        q.n = 3;
        for (int k = 0; k < 3; ++k) { q.ids[k] = k; q.probs[k] = float(probs[k]); }
        return q;
    };
    auto sample_p = [](const double probs[3], FastRng& r) -> int {
        float u = r.uniform();
        double c = 0.0;
        for (int k = 0; k < 3; ++k) { c += probs[k]; if (u <= c) return k; }
        return 2;
    };

    ShardedPosDist d_p0 = make_dist(p0);
    ShardedPosDist d_p1[3] = {make_dist(p1[0]), make_dist(p1[1]), make_dist(p1[2])};
    ShardedPosDist d_p2[3] = {make_dist(p2[0]), make_dist(p2[1]), make_dist(p2[2])};
    SamplingParams sp1;
    sp1.temperature = 1.0f; sp1.top_p = 1.0f; sp1.min_p = 0.0f;

    SpecDraftPolicy pol_1g(/*single_gpu=*/true, /*is_q4_moe=*/true);
    constexpr int M = 250000;
    int counts[27] = {};
    int k_hist[4] = {};
    FastRng rng(271828);
    for (int t = 0; t < M; ++t) {
        int32_t d[3];
        DraftDist q[3];
        float p7[7] = {};
        q[0] = make_q(q0_p);
        p7[0] = float(std::max({q0_p[0], q0_p[1], q0_p[2]}));
        d[0] = sample_p(q0_p, rng);

        q[1] = make_q(q1_p[d[0]]);
        p7[1] = float(std::max({q1_p[d[0]][0], q1_p[d[0]][1], q1_p[d[0]][2]}));
        d[1] = sample_p(q1_p[d[0]], rng);

        q[2] = make_q(q2_p[d[1]]);
        p7[2] = float(std::max({q2_p[d[1]][0], q2_p[d[1]][1], q2_p[d[1]][2]}));
        d[2] = sample_p(q2_p[d[1]], rng);

        int K = std::min(3, pol_1g.choose_k(p7, 7, /*greedy=*/false, /*adaptive=*/true));
        if (K < 1) K = 1;
        k_hist[K]++;

        std::vector<ShardedPosDist> pd(K + 1);
        pd[0] = d_p0;
        if (K >= 1) pd[1] = d_p1[d[0]];
        if (K >= 2) pd[2] = d_p2[d[1]];
        if (K >= 3) pd[3] = d_p0; // bonus
        auto dec = SpeculativeSampler::verify_stochastic(pd, d, nullptr, K + 1, sp1, rng, q, /*block_verify=*/0);
        int y[3];
        int have = static_cast<int>(dec.accepted_tokens.size());
        for (int i = 0; i < std::min(3, have); ++i) y[i] = dec.accepted_tokens[i];
        if (have < 2) y[1] = sample_p(p1[y[0]], rng);
        if (have < 3) y[2] = sample_p(p2[y[1]], rng);
        counts[(y[0] * 3 + y[1]) * 3 + y[2]]++;
    }
    double tv = 0.0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            for (int c = 0; c < 3; ++c) {
                double exact = p0[a] * p1[a][b] * p2[b][c];
                double emp = double(counts[(a * 3 + b) * 3 + c]) / double(M);
                tv += 0.5 * std::fabs(emp - exact);
            }
    std::printf("       Adaptive stop-at-peak 3-tok joint TV = %.5f | K dist: [1]=%d [2]=%d [3]=%d\n",
                tv, k_hist[1], k_hist[2], k_hist[3]);
    CHECK(k_hist[1] > 0 && (k_hist[2] > 0 || k_hist[3] > 0), "adaptive K actually varies with state");
    CHECK(tv < 0.006, "adaptive stop-at-first-peak 3-token joint TV must be < 0.006 (exact 0-KL!)");

    // 4. Negative control: a BIASED rule that peeks at d[1] to decide K=2 vs K=1 MUST fail TV!
    {
        int counts_bad[27] = {};
        FastRng rng_bad(271828);
        for (int t = 0; t < M; ++t) {
            int32_t d[3];
            DraftDist q[3];
            q[0] = make_q(q0_p);      d[0] = sample_p(q0_p, rng_bad);
            q[1] = make_q(q1_p[d[0]]); d[1] = sample_p(q1_p[d[0]], rng_bad);
            q[2] = make_q(q2_p[d[1]]); d[2] = sample_p(q2_p[d[1]], rng_bad);
            // Deliberately invalid peeking rule: include d[1] ONLY when d[1] == 0!
            int K = (d[1] == 0) ? 2 : 1;
            std::vector<ShardedPosDist> pd(K + 1);
            pd[0] = d_p0;
            pd[1] = d_p1[d[0]];
            if (K >= 2) pd[2] = d_p2[d[1]];
            auto dec = SpeculativeSampler::verify_stochastic(pd, d, nullptr, K + 1, sp1, rng_bad, q, 0);
            int y[3];
            int have = static_cast<int>(dec.accepted_tokens.size());
            for (int i = 0; i < std::min(3, have); ++i) y[i] = dec.accepted_tokens[i];
            if (have < 2) y[1] = sample_p(p1[y[0]], rng_bad);
            if (have < 3) y[2] = sample_p(p2[y[1]], rng_bad);
            counts_bad[(y[0] * 3 + y[1]) * 3 + y[2]]++;
        }
        double tv_bad = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int c = 0; c < 3; ++c) {
                    double exact = p0[a] * p1[a][b] * p2[b][c];
                    double emp = double(counts_bad[(a * 3 + b) * 3 + c]) / double(M);
                    tv_bad += 0.5 * std::fabs(emp - exact);
                }
        std::printf("       Negative-control peeking rule joint TV = %.5f (expected > 0.03)\n", tv_bad);
        CHECK(tv_bad > 0.03, "negative control: peeking at d[1] to pick K must produce measurable bias");
    }
    std::printf("[PASS] test_spec_policy_stopping_time_exactness\n");
}

void test_spec_driver_and_kv_pages() {
    // 1. alloc_kv_slot_pages: growth, no-op when covered, clean false on exhaustion
    std::vector<int32_t> pages;
    std::vector<int32_t> free_pages = {3, 2, 1, 0};
    int old_n = -1, added = -1;
    CHECK(alloc_kv_slot_pages(pages, free_pages, 200, 128, old_n, added), "200 tok fits in 2 pages");
    CHECK(old_n == 0 && added == 2 && pages.size() == 2 && free_pages.size() == 2, "allocated 2 pages");
    CHECK(alloc_kv_slot_pages(pages, free_pages, 250, 128, old_n, added), "250 tok already covered");
    CHECK(old_n == 2 && added == 0 && pages.size() == 2, "no redundant allocation");
    CHECK(!alloc_kv_slot_pages(pages, free_pages, 600, 128, old_n, added), "600 tok (5 pages) fails cleanly");
    CHECK(pages.size() == 2 && free_pages.size() == 2, "failed allocation does not leak or mutate pool");

    // 2. run_speculative_step: verify suffix -> DFlash2 -> T=1 fast path & stats accounting
    struct MockOps {
        enum : int { kMaxVerifyT = 16 };
        bool df2_loaded = true;
        int  t1_calls = 0;
        int  verify_greedy_calls = 0;
        int  last_committed = 0;
        bool dflash2_loaded() const { return df2_loaded; }
        bool allow_t1_greedy_fallback(bool) const { return true; }
        void draft_dflash2(int32_t anc, const SamplingParams*, FastRng*,
                           int32_t d7[7], float p7[7], DraftDist*) {
            for (int i = 0; i < 7; ++i) { d7[i] = anc + i + 1; p7[i] = (i < 3) ? 0.95f : 0.10f; }
        }
        int32_t step_t1_greedy(int32_t anc) { t1_calls++; return anc + 10; }
        void verify_greedy(const int32_t* buf, int T, int32_t* out_argmax) {
            verify_greedy_calls++;
            // Accept first 2 drafts, reject 3rd
            for (int i = 0; i < T - 1; ++i) out_argmax[i] = (i < 2) ? buf[i + 1] : 999;
            out_argmax[T - 1] = 888;
        }
        void verify_stochastic(const int32_t*, int, const int32_t*, const SamplingParams&,
                               std::vector<ShardedPosDist>&) {}
        void commit(int n_commit, bool) { last_committed = n_commit; }
    };

    MockOps ops;
    SuffixDrafter suffix;
    SpecDraftPolicy policy(/*single_gpu=*/false, /*is_q4_moe=*/true);
    SamplingParams sp;
    sp.temperature = 0.0f;
    FastRng rng(42);
    SpecStats stats;

    auto res = run_speculative_step(ops, suffix, policy, /*anchor=*/10, /*max_k=*/7, sp, rng,
                                    /*use_dflash2=*/true, /*use_suffix=*/true, /*adaptive=*/true,
                                    /*sync_commit=*/false, &stats);
    CHECK(!res.used_t1_fast_path && ops.verify_greedy_calls == 1, "DFlash2 draft verified via greedy batch");
    CHECK(stats.dflash2_steps == 1 && stats.draft_accepted == 2 && res.n_commit == 3 && ops.last_committed == 3,
          "accepted 2 drafts + 1 correction = 3 committed");
    CHECK(res.tokens.size() == 3 && res.tokens[0] == 11 && res.tokens[1] == 12 && res.tokens[2] == 999,
          "emitted exact accepted prefix + correction token");

    // Disable DFlash2 -> no suffix match -> T=1 fast path
    auto res2 = run_speculative_step(ops, suffix, policy, /*anchor=*/50, /*max_k=*/7, sp, rng,
                                     /*use_dflash2=*/false, /*use_suffix=*/true, /*adaptive=*/true,
                                     /*sync_commit=*/false, &stats);
    CHECK(res2.used_t1_fast_path && ops.t1_calls == 1 && res2.tokens.size() == 1 && res2.tokens[0] == 60,
          "falls back to T=1 fast path when no drafter produces tokens");
    std::printf("[PASS] test_spec_driver_and_kv_pages\n");
}

void test_nvfp4_fp8_safetensors_and_q6k_quant() {
    // 1. OCP FP8 E4M3FN conversion checks
    CHECK(fp8_e4m3_to_f32(0x00) == 0.0f && fp8_e4m3_to_f32(0x80) == 0.0f, "FP8 +-0");
    CHECK_NEAR(fp8_e4m3_to_f32(0x01), 1.0f / 512.0f, 1e-7f, "FP8 min subnormal 2^-9");
    CHECK_NEAR(fp8_e4m3_to_f32(0x07), 7.0f / 512.0f, 1e-7f, "FP8 max subnormal 7*2^-9");
    CHECK_NEAR(fp8_e4m3_to_f32(0x38), 1.0f, 1e-6f, "FP8 1.0");
    CHECK_NEAR(fp8_e4m3_to_f32(0xB8), -1.0f, 1e-6f, "FP8 -1.0");
    CHECK_NEAR(fp8_e4m3_to_f32(0x7E), 448.0f, 1e-4f, "FP8 max finite 448.0");
    CHECK_NEAR(fp8_e4m3_to_f32(0xFE), -448.0f, 1e-4f, "FP8 min finite -448.0");
    CHECK(fp8_e4m3_to_f32(0x7F) == 0.0f && fp8_e4m3_to_f32(0xFF) == 0.0f, "FP8 NaN flushes to 0");

    // 2. E2M1 nibbles & pack_nvfp4_row_prmt exact bit-order roundtrip
    static constexpr int8_t k2xE2M1[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    for (int n = 0; n < 16; ++n) {
        CHECK_NEAR(e2m1_nibble_to_f32(uint8_t(n)) * 2.0f, float(k2xE2M1[n]), 1e-6f, "2*E2M1 exact int8");
    }
    constexpr int K_nv = 64;
    uint8_t raw_w[K_nv / 2];
    uint8_t raw_s[K_nv / 16] = {0x38, 0x40, 0x30, 0xB8}; // 1.0, 2.0, 0.5, -1.0
    for (int i = 0; i < K_nv / 2; ++i) {
        uint8_t lo = uint8_t((i * 3) & 0xF);
        uint8_t hi = uint8_t((i * 5 + 1) & 0xF);
        raw_w[i] = uint8_t(lo | (hi << 4));
    }
    uint8_t  prmt_qs[K_nv / 2];
    uint16_t prmt_ds[K_nv / 32];
    pack_nvfp4_row_prmt(raw_w, raw_s, K_nv, prmt_qs, prmt_ds);
    // Verify packed scales and PRMT byte-word layout match GPU nvfp4_pack4_prmt(qv4.{x,y,z,w})!
    for (int sub = 0; sub < K_nv / 32; ++sub) {
        CHECK((prmt_ds[sub] & 0xFFu) == raw_s[sub * 2 + 0] && (prmt_ds[sub] >> 8) == raw_s[sub * 2 + 1],
              "NVFP4 packed ds pair matches raw FP8 scales");
        uint32_t words[4];
        std::memcpy(words, prmt_qs + sub * 16, 16);
        for (int g = 0; g < 4; ++g) {
            uint16_t lo16 = uint16_t(words[g] & 0xFFFFu);
            uint16_t hi16 = uint16_t(words[g] >> 16);
            for (int lane = 0; lane < 4; ++lane) {
                int c_lo = sub * 32 + g * 4 + lane;
                int c_hi = sub * 32 + 16 + g * 4 + lane;
                uint8_t exp_lo = (c_lo & 1) ? (raw_w[c_lo >> 1] >> 4) : (raw_w[c_lo >> 1] & 0xF);
                uint8_t exp_hi = (c_hi & 1) ? (raw_w[c_hi >> 1] >> 4) : (raw_w[c_hi >> 1] & 0xF);
                CHECK(((lo16 >> (lane * 4)) & 0xFu) == exp_lo, "NVFP4 PRMT lo16 nibble order");
                CHECK(((hi16 >> (lane * 4)) & 0xFu) == exp_hi, "NVFP4 PRMT hi16 nibble order");
            }
        }
    }

    // 3. quantize_f32_row_to_q6_k_soa_host -> dequant_q6_k_soa_row_host roundtrip
    constexpr int K_q6 = 512;
    std::vector<float> orig(K_q6), rt(K_q6);
    for (int i = 0; i < K_q6; ++i) {
        orig[i] = std::sin(0.13f * float(i)) * 1.75f + std::cos(0.037f * float(i)) * 0.4f;
    }
    std::vector<uint8_t>  q6_qs(K_q6 / 2);
    std::vector<uint32_t> q6_qh((K_q6 / 32) * 2);
    std::vector<uint32_t> q6_d2(K_q6 / 32);
    quantize_f32_row_to_q6_k_soa_host(orig.data(), K_q6, q6_qs.data(), q6_qh.data(), q6_d2.data());
    dequant_q6_k_soa_row_host(q6_qs.data(), q6_qh.data(), q6_d2.data(), K_q6, rt.data());
    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    for (int i = 0; i < K_q6; ++i) {
        dot += double(orig[i]) * double(rt[i]);
        na  += double(orig[i]) * double(orig[i]);
        nb  += double(rt[i]) * double(rt[i]);
        max_err = std::max(max_err, std::fabs(double(orig[i]) - double(rt[i])));
    }
    double cos_sim = dot / std::sqrt(na * nb);
    CHECK(cos_sim > 0.9995, "Q6_K SOA quant->dequant cosine > 0.9995");
    CHECK(max_err < 0.05, "Q6_K SOA max absolute error < 0.05");

    // 4. Synthetic sharded SafetensorsModel open, find, BF16->F32 & Q8_0 unpack, and corrupt rejection
    const std::string st_dir = "/tmp/silex_unit_st_dir";
    std::error_code ec;
    std::filesystem::remove_all(st_dir, ec);
    std::filesystem::create_directories(st_dir, ec);
    {
        // Write 1 shard with a BF16 [2, 32] tensor and an F32 scalar
        std::vector<uint16_t> bf16_data(64);
        for (int i = 0; i < 64; ++i) {
            float v = (float(i) - 32.0f) * 0.125f;
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            bf16_data[i] = uint16_t(u >> 16);
        }
        float scalar_v = 2.5f;
        std::string hdr =
            "{\"w_bf16\":{\"dtype\":\"BF16\",\"shape\":[2,32],\"data_offsets\":[0,128]},"
            "\"s_f32\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[128,132]}}";
        std::ofstream sf(st_dir + "/model-00001-of-00001.safetensors", std::ios::binary);
        uint64_t hlen = hdr.size();
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write(hdr.data(), std::streamsize(hdr.size()));
        sf.write(reinterpret_cast<const char*>(bf16_data.data()), 128);
        sf.write(reinterpret_cast<const char*>(&scalar_v), 4);
        sf.close();

        std::ofstream idxf(st_dir + "/model.safetensors.index.json");
        idxf << "{\"weight_map\":{\"w_bf16\":\"model-00001-of-00001.safetensors\","
                "\"s_f32\":\"model-00001-of-00001.safetensors\"}}\n";
    }
    SafetensorsModel st;
    std::string err;
    CHECK(st.open(st_dir, err), "open synthetic sharded safetensors dir");
    const StTensorView* tw = st.find("w_bf16", err);
    const StTensorView* ts = st.find("s_f32", err);
    CHECK(tw != nullptr && ts != nullptr, "find both synthetic safetensors tensors");
    float sc_out = 0.0f;
    CHECK(read_st_scalar_f32(ts, sc_out, err) && std::fabs(sc_out - 2.5f) < 1e-6f, "read F32 scalar");
    std::vector<float> rows_f(64);
    CHECK(unpack_st_rows_to_f32_checked(tw, 0, 2, 32, rows_f.data(), err), "unpack BF16 rows to F32");
    CHECK_NEAR(rows_f[0], -4.0f, 1e-4f, "BF16 elem 0");
    CHECK_NEAR(rows_f[63], 3.875f, 1e-4f, "BF16 elem 63");
    std::vector<int8_t>   q8_qs(64);
    std::vector<uint16_t> q8_d(2);
    CHECK(unpack_st_rows_to_soa_q8_checked(tw, 0, 2, 32, q8_qs.data(), q8_d.data(), err), "BF16->Q8_0 SOA");
    CHECK_NEAR(float(q8_qs[0]) * fp16_bits_to_f32(q8_d[0]), -4.0f, 0.05f, "BF16->Q8_0 dequant elem 0");
    st.close();

    // 5. Corrupt safetensors & safety rejection tests (matching GGUF hardening!)
    auto write_raw_st = [](const std::string& p, uint64_t hlen, const std::string& hdr_str, size_t payload_bytes) {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr_str.data(), std::streamsize(hdr_str.size()));
        if (payload_bytes > 0) {
            std::vector<uint8_t> zeros(payload_bytes, 0);
            f.write(reinterpret_cast<const char*>(zeros.data()), std::streamsize(payload_bytes));
        }
    };
    {
        // 5a. Truncated (< 8 bytes)
        const std::string p_trunc = st_dir + "/trunc.safetensors";
        { std::ofstream f(p_trunc, std::ios::binary); f.write("abc", 3); }
        SafetensorsShard sh;
        CHECK(!sh.open(p_trunc, err), "reject truncated < 8B safetensors");

        // 5b. Absurd header length
        const std::string p_big = st_dir + "/bighdr.safetensors";
        write_raw_st(p_big, 999999999ULL, "{}", 0);
        CHECK(!sh.open(p_big, err), "reject absurd header length safetensors");

        // 5c. Out-of-bounds data_offsets
        const std::string p_oob = st_dir + "/oob.safetensors";
        std::string hdr_oob = "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,9999]}}";
        write_raw_st(p_oob, hdr_oob.size(), hdr_oob, 16);
        CHECK(!sh.open(p_oob, err), "reject out-of-range data_offsets");

        // 5d. Excessively nested JSON in __metadata__ (> kMaxJsonDepth=64)
        const std::string p_deep = st_dir + "/deep.safetensors";
        std::string deep_val;
        for (int i = 0; i < 80; ++i) deep_val += "[";
        deep_val += "1";
        for (int i = 0; i < 80; ++i) deep_val += "]";
        std::string hdr_deep = "{\"__metadata__\":" + deep_val + "}";
        write_raw_st(p_deep, hdr_deep.size(), hdr_deep, 0);
        CHECK(!sh.open(p_deep, err), "reject deeply nested JSON > depth limit");

        // 5e. Path-traversal shard filename in model.safetensors.index.json
        const std::string trav_dir = st_dir + "/trav";
        std::filesystem::create_directories(trav_dir, ec);
        for (const char* bad_shard : {"../etc/passwd", "/etc/passwd", "sub/model.safetensors", "..", ""}) {
            std::ofstream idxf(trav_dir + "/model.safetensors.index.json");
            idxf << "{\"weight_map\":{\"w\":\"" << bad_shard << "\"}}\n";
            idxf.close();
            SafetensorsModel sm;
            CHECK(!sm.open(trav_dir, err), "reject unsafe shard filename in index json");
        }
    }
    std::filesystem::remove_all(st_dir, ec);

    std::printf("[PASS] test_nvfp4_fp8_safetensors_and_q6k_quant\n");
}

void test_stochastic_tree_verify_zero_kl() {
    // 200,000-trial Monte Carlo exact 0-KL proof for SpeculativeSampler::verify_stochastic_tree
    // on a 2-level, 8-node multi-branch tree with mismatched drafter q vs target p!
    constexpr int V = 8;
    const double p0_logits[V] = {2.1, 1.8, 1.4, 1.0, 0.5, 0.1, -0.4, -1.0};
    // Deliberately mismatched drafter base distribution q0 (different rank order!)
    const double q0_base[V]   = {0.10, 0.35, 0.08, 0.22, 0.05, 0.12, 0.05, 0.03};
    // Level-2 target logits depend on chosen token y0!
    auto make_pos_dist = [&](const double* logits, float temp) -> ShardedPosDist {
        ShardedPosDist d;
        const double inv_t = 1.0 / double(temp);
        double gmax = -1e30;
        for (int i = 0; i < V; ++i) gmax = std::max(gmax, logits[i]);
        double gsum = 0.0;
        for (int i = 0; i < V; ++i) gsum += std::exp((logits[i] - gmax) * inv_t);
        d.global_max     = float(gmax);
        d.global_sum_exp = gsum;
        for (int i = 0; i < V; ++i) d.cands.push_back({float(logits[i]), i});
        std::sort(d.cands.begin(), d.cands.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        return d;
    };

    SamplingParams sp{};
    sp.temperature = 0.7f;
    sp.top_p       = 0.95f;
    sp.min_p       = 0.0f;
    sp.top_k       = 0;

    // Ground-truth warped p0
    const double inv_t = 1.0 / double(sp.temperature);
    ShardedPosDist d0 = make_pos_dist(p0_logits, sp.temperature);
    double p0_true[V] = {};
    {
        double cum = 0.0;
        for (const auto& kv : d0.cands) {
            double p = std::exp((double(kv.first) - d0.global_max) * inv_t) / d0.global_sum_exp;
            p0_true[kv.second] = p;
            cum += p;
            if (cum >= double(sp.top_p)) break;
        }
        for (int i = 0; i < V; ++i) p0_true[i] /= cum;
    }

    // Build level-2 target distributions p1(· | y0)
    double p1_logits[V][V];
    double p1_true[V][V] = {};
    ShardedPosDist d1[V];
    for (int y0 = 0; y0 < V; ++y0) {
        for (int v = 0; v < V; ++v) {
            p1_logits[y0][v] = 1.5 * std::cos(double(y0 * 3 + v * 2 + 1)) + 0.4 * double((v + y0) % 4);
        }
        d1[y0] = make_pos_dist(p1_logits[y0], sp.temperature);
        double cum = 0.0;
        for (const auto& kv : d1[y0].cands) {
            double p = std::exp((double(kv.first) - d1[y0].global_max) * inv_t) / d1[y0].global_sum_exp;
            p1_true[y0][kv.second] = p;
            cum += p;
            if (cum >= double(sp.top_p)) break;
        }
        for (int v = 0; v < V; ++v) p1_true[y0][v] /= cum;
    }

    auto make_draft_q = [&](const double* base_p) -> DraftDist {
        DraftDist q{};
        q.n = V;
        double sum = 0.0;
        for (int i = 0; i < V; ++i) { q.ids[i] = i; q.probs[i] = float(base_p[i]); sum += base_p[i]; }
        for (int i = 0; i < V; ++i) q.probs[i] = float(double(q.probs[i]) / sum);
        return q;
    };
    auto sample_and_remove = [&](DraftDist& rq, FastRng& rng, int32_t& out_tok) {
        float u = rng.uniform();
        float acc = 0.0f;
        int ck = rq.n - 1;
        for (int k = 0; k < rq.n; ++k) { acc += rq.probs[k]; if (u <= acc) { ck = k; break; } }
        out_tok = rq.ids[ck];
        double rem = 0.0;
        int nn = 0;
        for (int k = 0; k < rq.n; ++k) {
            if (k == ck) continue;
            rq.ids[nn] = rq.ids[k]; rq.probs[nn] = rq.probs[k]; rem += double(rq.probs[k]); nn++;
        }
        rq.n = (nn > 0 && rem > 1e-7) ? nn : 0;
        if (rq.n > 0) for (int k = 0; k < rq.n; ++k) rq.probs[k] = float(double(rq.probs[k]) / rem);
    };

    constexpr int TRIALS = 200000;
    FastRng rng(20261220ULL);
    int64_t cnt0[V] = {};
    int64_t cnt1[V][V] = {};
    int64_t cnt1_tot[V] = {};
    int64_t total_accepted_multi = 0;
    int64_t total_accepted_single = 0;

    for (int tr = 0; tr < TRIALS; ++tr) {
        // Tree of T=8 nodes: root 0 -> 3 children (nodes 1,2,3); node 1 -> 2 children (4,5); node 2 -> 2 children (6,7)
        constexpr int T = 8;
        int32_t   tok[T]    = {0};
        int32_t   parent[T] = {-1, 0, 0, 0, 1, 1, 2, 2};
        DraftDist node_q[T] = {};
        std::vector<ShardedPosDist> pd(T);
        pd[0] = d0;

        DraftDist rq0 = make_draft_q(q0_base);
        for (int c = 1; c <= 3; ++c) {
            node_q[c] = rq0;
            sample_and_remove(rq0, rng, tok[c]);
            pd[c] = d1[tok[c]];
        }
        // Children of node 1 & node 2 (mismatched uniform-ish proposal!)
        double q1_base[V] = {0.20, 0.15, 0.25, 0.10, 0.10, 0.08, 0.07, 0.05};
        DraftDist rq1 = make_draft_q(q1_base);
        for (int c = 4; c <= 5; ++c) {
            node_q[c] = rq1;
            sample_and_remove(rq1, rng, tok[c]);
            pd[c] = d0; // leaf bonus dist (not checked)
        }
        DraftDist rq2 = make_draft_q(q1_base);
        for (int c = 6; c <= 7; ++c) {
            node_q[c] = rq2;
            sample_and_remove(rq2, rng, tok[c]);
            pd[c] = d0;
        }

        auto dec = SpeculativeSampler::verify_stochastic_tree(pd, tok, parent, node_q, T, sp, rng);
        CHECK(!dec.accepted_tokens.empty(), "tree verify emitted >= 1 token");
        int y0 = dec.accepted_tokens[0];
        cnt0[y0]++;
        total_accepted_multi += dec.n_draft_accepted;
        if (dec.accepted_tokens.size() >= 2) {
            cnt1[y0][dec.accepted_tokens[1]]++;
            cnt1_tot[y0]++;
        }

        // Also compare single-branch acceptance on same root child 1 (for strict speedup verification)
        if (tr < 50000) {
            std::vector<ShardedPosDist> pd_s = {d0, d1[tok[1]]};
            int32_t dt_s[1] = {tok[1]};
            auto ds = SpeculativeSampler::verify_stochastic(pd_s, dt_s, nullptr, 2, sp, rng, &node_q[1], 0);
            total_accepted_single += ds.n_draft_accepted;
        }
    }

    double tvd0 = 0.0, kl0 = 0.0;
    for (int v = 0; v < V; ++v) {
        double emp = double(cnt0[v]) / double(TRIALS);
        tvd0 += 0.5 * std::fabs(emp - p0_true[v]);
        if (p0_true[v] > 0.0 && emp > 0.0) kl0 += p0_true[v] * std::log(p0_true[v] / emp);
    }
    CHECK(tvd0 < 0.005, "stochastic tree verify level-1 TVD < 0.005");
    CHECK(kl0  < 2e-4,  "stochastic tree verify level-1 KL < 2e-4");

    // Check level-2 conditional P(y1 | y0) on the top-2 most frequent y0 values
    for (int y0 : {0, 1}) {
        if (cnt1_tot[y0] > 5000) {
            double tvd1 = 0.0;
            for (int v = 0; v < V; ++v) {
                double emp = double(cnt1[y0][v]) / double(cnt1_tot[y0]);
                tvd1 += 0.5 * std::fabs(emp - p1_true[y0][v]);
            }
            CHECK(tvd1 < 0.015, "stochastic tree verify level-2 conditional TVD < 0.015");
        }
    }
    const double avg_multi  = double(total_accepted_multi) / double(TRIALS);
    const double avg_single = double(total_accepted_single) / 50000.0;
    CHECK(avg_multi > avg_single * 1.25, "multi-branch stochastic tree beats single-branch acceptance");
    std::printf("[PASS] test_stochastic_tree_verify_zero_kl (TVD0=%.5f KL0=%.2e acc_multi=%.3f vs single=%.3f)\n",
                tvd0, kl0, avg_multi, avg_single);

    // Also prove 0-KL exactness of Hybrid mode (stochastic child 0 + deterministic delta backups)
    // and Lazy ensure_node certification (only certifies visited nodes)!
    int64_t h_cnt0[V] = {}, h_cnt1[V][V] = {}, h_cnt1_tot[V] = {};
    int64_t h_acc = 0, lazy_calls = 0;
    for (int tr = 0; tr < TRIALS; ++tr) {
        constexpr int T = 8;
        int32_t   tok[T]    = {0};
        int32_t   parent[T] = {-1, 0, 0, 0, 1, 1, 2, 2};
        DraftDist node_q[T] = {};
        std::vector<ShardedPosDist> pd(T); // deliberately empty until ensure_node populates visited nodes!
        auto set_delta = [&](int idx, int32_t id) {
            node_q[idx].n = 1; node_q[idx].ids[0] = id; node_q[idx].probs[0] = 1.0f;
            tok[idx] = id;
        };
        // Root child 1: stochastic from q0_base; children 2,3: deterministic top remaining by q0_base
        DraftDist rq0 = make_draft_q(q0_base);
        node_q[1] = rq0;
        sample_and_remove(rq0, rng, tok[1]);
        // Pick deterministic best remaining for children 2 & 3
        auto pick_best_rem = [&](DraftDist& rq) -> int32_t {
            int bi = 0;
            for (int k = 1; k < rq.n; ++k) if (rq.probs[k] > rq.probs[bi]) bi = k;
            int32_t id = rq.ids[bi];
            int nn = 0;
            for (int k = 0; k < rq.n; ++k) if (k != bi) { rq.ids[nn] = rq.ids[k]; rq.probs[nn] = rq.probs[k]; nn++; }
            rq.n = nn;
            return id;
        };
        set_delta(2, pick_best_rem(rq0));
        set_delta(3, pick_best_rem(rq0));

        double q1_base[V] = {0.20, 0.15, 0.25, 0.10, 0.10, 0.08, 0.07, 0.05};
        DraftDist rq1 = make_draft_q(q1_base);
        node_q[4] = rq1; sample_and_remove(rq1, rng, tok[4]);
        set_delta(5, pick_best_rem(rq1));
        DraftDist rq2 = make_draft_q(q1_base);
        node_q[6] = rq2; sample_and_remove(rq2, rng, tok[6]);
        set_delta(7, pick_best_rem(rq2));

        auto ensure = [&](int u) {
            lazy_calls++;
            pd[size_t(u)] = (u == 0) ? d0 : ((u <= 3) ? d1[tok[u]] : d0);
        };
        auto dec = SpeculativeSampler::verify_stochastic_tree(pd, tok, parent, node_q, T, sp, rng, ensure);
        CHECK(!dec.accepted_tokens.empty(), "hybrid tree verify emitted >= 1 token");
        int y0 = dec.accepted_tokens[0];
        h_cnt0[y0]++;
        h_acc += dec.n_draft_accepted;
        if (dec.accepted_tokens.size() >= 2) {
            h_cnt1[y0][dec.accepted_tokens[1]]++;
            h_cnt1_tot[y0]++;
        }
    }
    double h_tvd0 = 0.0, h_kl0 = 0.0;
    for (int v = 0; v < V; ++v) {
        double emp = double(h_cnt0[v]) / double(TRIALS);
        h_tvd0 += 0.5 * std::fabs(emp - p0_true[v]);
        if (p0_true[v] > 0.0 && emp > 0.0) h_kl0 += p0_true[v] * std::log(p0_true[v] / emp);
    }
    CHECK(h_tvd0 < 0.005, "hybrid stochastic tree level-1 TVD < 0.005");
    CHECK(h_kl0  < 2e-4,  "hybrid stochastic tree level-1 KL < 2e-4");
    for (int y0 : {0, 1}) {
        if (h_cnt1_tot[y0] > 5000) {
            double tvd1 = 0.0;
            for (int v = 0; v < V; ++v) {
                double emp = double(h_cnt1[y0][v]) / double(h_cnt1_tot[y0]);
                tvd1 += 0.5 * std::fabs(emp - p1_true[y0][v]);
            }
            CHECK(tvd1 < 0.015, "hybrid stochastic tree level-2 conditional TVD < 0.015");
        }
    }
    CHECK(lazy_calls < int64_t(TRIALS) * 4, "lazy ensure_node only certified visited nodes");
    std::printf("[PASS] test_hybrid_stochastic_tree_zero_kl (TVD0=%.5f KL0=%.2e acc=%.3f lazy_avg=%.2f/8)\n",
                h_tvd0, h_kl0, double(h_acc) / TRIALS, double(lazy_calls) / TRIALS);
}

} // namespace

int main() {
    test_fp16_roundtrip();
    test_gguf_synthetic_and_corrupt();
    test_quant_dequant_and_unpack();
    test_embedding_range_checks();
    test_suffix_drafter();
    test_speculative_sampler();
    test_q6k_soa_roundtrip_and_bounds();
    test_spec_policy_stopping_time_exactness();
    test_spec_driver_and_kv_pages();
    test_nvfp4_fp8_safetensors_and_q6k_quant();
    test_stochastic_tree_verify_zero_kl();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL HOST C++ UNIT TESTS PASSED!\n");
    return 0;
}
