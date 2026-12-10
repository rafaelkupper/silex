#include "gguf.hpp"
#include "model_common.hpp"
#include "quant_host.hpp"
#include "sampler.hpp"
#include "suffix_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

    std::printf("[PASS] test_speculative_sampler\n");
}

} // namespace

int main() {
    test_fp16_roundtrip();
    test_gguf_synthetic_and_corrupt();
    test_quant_dequant_and_unpack();
    test_embedding_range_checks();
    test_suffix_drafter();
    test_speculative_sampler();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL HOST C++ UNIT TESTS PASSED!\n");
    return 0;
}
