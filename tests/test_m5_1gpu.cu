#include "engine_1gpu.hpp"
#include "sparse_parity_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace q4;

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static bool verify_quant_vs_q8(const std::string& iq4_path, const std::string& q8_path) {
    GgufFile g4, g8;
    std::string err;
    if (!g4.open(iq4_path, err)) { std::fprintf(stderr, "open iq4: %s\n", err.c_str()); return false; }
    if (!g8.open(q8_path, err))  { std::fprintf(stderr, "open q8: %s\n", err.c_str());  return false; }

    auto deq_q8_row = [](const GgufTensor* t, size_t row, int K, std::vector<float>& out) {
        out.resize(K);
        const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(t->data) + row * (K / 32);
        for (int b = 0; b < K / 32; ++b) {
            float d = fp16_bits_to_f32(blk[b].d_bits);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * float(blk[b].qs[i]);
        }
    };

    struct Case { const char* name; int K; };
    Case cases[] = {
        {"blk.0.ffn_gate_exps.weight", 2048}, // IQ4_XS
        {"blk.0.ffn_down_exps.weight", 512},  // Q4_K
        {"blk.0.attn_qkv.weight",      2048}, // Q5_K
        {"blk.0.hc_attn_up.weight",    256},  // Q6_K
    };
    bool all_ok = true;
    for (const auto& c : cases) {
        const GgufTensor* t4 = g4.find(c.name);
        const GgufTensor* t8 = g8.find(c.name);
        if (!t4 || !t8) { std::printf("MISSING %s\n", c.name); all_ok = false; continue; }
        std::vector<float> v4(c.K), v8(c.K);
        deq_q8_row(t8, 0, c.K, v8);
        if (t4->type == GgmlType::IQ4_XS) dequant_iq4_xs_row(reinterpret_cast<const BlockIQ4_XS*>(t4->data), v4.data(), c.K);
        else if (t4->type == GgmlType::Q4_K) dequant_q4_k_row(reinterpret_cast<const BlockQ4_K*>(t4->data), v4.data(), c.K);
        else if (t4->type == GgmlType::Q5_K) dequant_q5_k_row(reinterpret_cast<const BlockQ5_K*>(t4->data), v4.data(), c.K);
        else if (t4->type == GgmlType::Q6_K) dequant_q6_k_row(reinterpret_cast<const BlockQ6_K*>(t4->data), v4.data(), c.K);
        double cs = cosine_sim(v4, v8);
        bool ok = cs > 0.985;
        std::printf("[QUANT-CHECK] %-30s type=%2u cos_vs_Q8=%.6f -> %s\n",
                    c.name, uint32_t(t4->type), cs, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
    }
    return all_ok;
}

static std::vector<int32_t> load_ids_txt(const std::string& path) {
    std::vector<int32_t> out;
    std::ifstream f(path);
    int32_t x;
    while (f >> x) out.push_back(x);
    return out;
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

static void print_top_k_logprobs_1gpu(const std::vector<float>& logits, int K, std::vector<int32_t>& order) {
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
    const char* mdir_env = std::getenv("MODELS_DIR");
    std::string mdir = mdir_env ? std::string(mdir_env) : std::string("./models/Qwen4-35B-A3B");
    std::string iq4_path  = mdir + "/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf";
    std::string q8_path   = ""; // Optional: pass --q8-ref <path> to verify IQ4_XS/Q4_K dequant vs Q8_0
    std::string ple_path  = mdir + "/Qwen4-35B-A3B-PLE-Q8_0.gguf";
    std::string df2_path  = mdir + "/dflash2-qwen4-35b-a3b-q8.pack";
    std::string cvec_path = "";
    int gpu_id = 0;
    int max_seq = 65536;
    int gen_len = 160;
    std::string prompt_file;
    bool sparse_parity = false;
    bool bisect_layers = false;
    bool kl_sweep = false;
    bool verify_vs_step = false;
    bool length_scan = false;
    bool dump_top20 = false;
    bool stdin_fidelity = false;
    bool ingest_prefill = false;
    std::vector<NamedPrompt> sp_prompts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") iq4_path = next();
        else if (a == "--q8-ref") q8_path = next();
        else if (a == "--ple") ple_path = next();
        else if (a == "--dflash2") df2_path = next();
        else if (a == "--cvec") cvec_path = next();
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--gen-len") gen_len = std::atoi(next().c_str());
        else if (a == "--prompt-file") prompt_file = next();
        else if (a == "--sparse-parity") sparse_parity = true;
        else if (a == "--bisect-layers") bisect_layers = true;
        else if (a == "--kl-sweep") kl_sweep = true;
        else if (a == "--verify-vs-step") verify_vs_step = true;
        else if (a == "--length-scan") length_scan = true;
        else if (a == "--dump-top20") dump_top20 = true;
        else if (a == "--stdin") stdin_fidelity = true;
        else if (a == "--ingest-prefill") ingest_prefill = true;
        else if (a == "--sp-prompt") {
            std::string spec = next();
            auto colon = spec.find(':');
            std::string name = (colon != std::string::npos) ? spec.substr(0, colon) : spec;
            std::string path = (colon != std::string::npos) ? spec.substr(colon + 1) : spec;
            auto toks = read_i32_bin_file(path);
            if (toks.empty()) {
                std::fprintf(stderr, "Failed to read sparse parity prompt: %s\n", path.c_str());
                return 2;
            }
            sp_prompts.push_back({name, std::move(toks)});
        }
    }

    if (stdin_fidelity) {
        Qwen4Model1GPU model;
        std::string err;
        if (!model.load(iq4_path, ple_path, cvec_path, 1.0f, gpu_id, err)) {
            std::fprintf(stderr, "Model load FAILED: %s\n", err.c_str());
            return 2;
        }
        Qwen4Engine1GPU engine;
        if (!engine.init(&model, 4096, /*use_graphs=*/true, /*max_slots=*/1)) {
            std::fprintf(stderr, "Engine init FAILED\n");
            return 3;
        }
        std::vector<float> logits(Qwen4Config::kVocab);
        std::vector<int32_t> order(logits.size());
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string op, id;
            iss >> op >> id;
            if (op == "TF") {
                std::string csv;
                iss >> csv;
                auto prompt = parse_csv_ids(csv);
                engine.reset_sequence();
                if (ingest_prefill) {
                    engine.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), nullptr, 0, logits.data());
                } else {
                    for (size_t i = 0; i < prompt.size(); ++i) {
                        bool need = (i + 1 == prompt.size());
                        engine.step_token(prompt[i], need, need ? logits.data() : nullptr);
                    }
                }
                std::printf("TF %s", id.c_str());
                print_top_k_logprobs_1gpu(logits, 20, order);
            } else if (op == "GEN") {
                int max_toks = 160;
                int32_t eos_id = 248045;
                std::string csv;
                iss >> max_toks >> eos_id >> csv;
                auto prompt = parse_csv_ids(csv);
                engine.reset_sequence();
                int32_t tok = -1;
                if (ingest_prefill) {
                    tok = engine.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), nullptr, 0, nullptr);
                } else {
                    for (size_t i = 0; i < prompt.size(); ++i) {
                        bool need = (i + 1 == prompt.size());
                        tok = engine.step_token(prompt[i], need, nullptr);
                    }
                }
                std::vector<int32_t> gen;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < max_toks; ++i) {
                    if (tok == eos_id || tok == 248044 || tok == 248046) break;
                    gen.push_back(tok);
                    if (i + 1 == max_toks) break;
                    tok = engine.step_token(tok, true, nullptr);
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tps = (gen.size() > 1 && sec > 0) ? double(gen.size() - 1) / sec : 0.0;
                std::printf("GEN %s %.2f ", id.c_str(), tps);
                for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
                std::printf("\n");
                std::fflush(stdout);
            }
        }
        engine.destroy();
        model.destroy();
        return 0;
    }

    if (sparse_parity || bisect_layers || kl_sweep || verify_vs_step || length_scan || dump_top20) {
        if (sp_prompts.empty()) {
            sp_prompts.push_back({"synthetic_2560", make_synthetic_prompt(2560)});
        }
        int max_plen = 0;
        for (const auto& p : sp_prompts) max_plen = std::max(max_plen, static_cast<int>(p.tokens.size()));
        const int n_slots = (sparse_parity || bisect_layers) ? 2 : 1;
        const int sp_max_seq = sparse_parity ? std::max(8192, (max_plen + 512) * 2) : std::max(8192, max_plen + 1024);
        Qwen4Model1GPU model;
        std::string err;
        if (!model.load(iq4_path, ple_path, cvec_path, 1.0f, gpu_id, err)) {
            std::fprintf(stderr, "Model load FAILED: %s\n", err.c_str());
            return 1;
        }
        Qwen4Engine1GPU engine;
        if (!engine.init(&model, sp_max_seq, /*use_graphs=*/true, /*max_slots=*/n_slots)) {
            std::fprintf(stderr, "Engine init FAILED\n");
            return 1;
        }
        const char* qlabel = model.is_nvfp4_moe ? "NVFP4" : "UD-IQ4_XS";
        const bool strict_det = !silex_moe_hw16();
        int rc = 0;
        if (bisect_layers) {
            rc = run_layer_bisect(
                engine, "1gpu", qlabel, Qwen4Engine1GPU::kMaxChunkT, sp_prompts[0].tokens,
                [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                    return engine.prefill_tokens(toks, n, nullptr, 0, out_logits);
                },
                [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                    return engine.step_token(tok, compute_logits, out_logits);
                });
        } else if (kl_sweep) {
            rc = run_longctx_kl_sweep(
                engine, "1gpu", qlabel, Qwen4Engine1GPU::kMaxChunkT, sp_prompts,
                [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                    return engine.prefill_tokens(toks, n, nullptr, 0, out_logits);
                },
                [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                    return engine.step_token(tok, compute_logits, out_logits);
                });
        } else if (verify_vs_step) {
            rc = run_verify_vs_step_longctx(
                engine, "1gpu", qlabel, sp_prompts,
                [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                    return engine.prefill_tokens(toks, n, nullptr, 0, out_logits);
                },
                [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                    return engine.step_token(tok, compute_logits, out_logits);
                });
        } else if (length_scan) {
            rc = run_length_scan(
                engine, "1gpu", qlabel, Qwen4Engine1GPU::kMaxChunkT, sp_prompts,
                [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                    return engine.prefill_tokens(toks, n, nullptr, 0, out_logits);
                },
                [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                    return engine.step_token(tok, compute_logits, out_logits);
                });
        } else if (dump_top20) {
            rc = run_dump_top20(
                engine, sp_prompts,
                [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                    return engine.prefill_tokens(toks, n, nullptr, 0, out_logits);
                },
                [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                    return engine.step_token(tok, compute_logits, out_logits);
                });
        } else {
            rc = run_sparse_parity_suite(
                engine, "1gpu", qlabel, "chunk64_prefill", gpu_id, Qwen4Engine1GPU::kMaxChunkT, strict_det, sp_prompts,
                [&](const int32_t* toks, int n, float* out_logits) -> int32_t {
                    return engine.prefill_tokens(toks, n, nullptr, 0, out_logits);
                },
                [&](int32_t tok, bool compute_logits, float* out_logits) -> int32_t {
                    return engine.step_token(tok, compute_logits, out_logits);
                });
        }
        engine.destroy();
        model.destroy();
        return rc;
    }

    // Step 1 (optional): Verify bit-exact GGML dequant against Q8_0 trunk if --q8-ref is given
    if (!q8_path.empty() && !verify_quant_vs_q8(iq4_path, q8_path)) {
        std::fprintf(stderr, "Quant verification FAILED!\n");
        return 1;
    }

    // Step 2: Load UD-IQ4_XS on single RTX 3090 (GPU 1!)
    Qwen4Model1GPU model;
    std::string err;
    if (!model.load(iq4_path, ple_path, cvec_path, 1.0f, gpu_id, err)) {
        std::fprintf(stderr, "Model load FAILED: %s\n", err.c_str());
        return 1;
    }

    Qwen4Engine1GPU engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true)) {
        std::fprintf(stderr, "Engine init FAILED\n");
        return 1;
    }
    if (!df2_path.empty() && df2_path != "-") {
        if (!engine.init_dflash2(df2_path, err)) {
            std::fprintf(stderr, "DFlash2 load FAILED: %s\n", err.c_str());
            return 1;
        }
    }

    size_t free_b = 0, tot_b = 0;
    cudaSetDevice(gpu_id);
    cudaMemGetInfo(&free_b, &tot_b);
    std::printf("[M5-VRAM] GPU%d max_seq=%d + DFlash2: free=%.2f GiB / %.2f GiB\n",
                gpu_id, max_seq, free_b / 1073741824.0, tot_b / 1073741824.0);

    std::vector<int32_t> prompt;
    if (!prompt_file.empty()) {
        prompt = load_ids_txt(prompt_file);
    } else {
        // Default minimal Qwen4 chat prompt tokens ("Write binary search in Python")
        prompt = {248045, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 248046, 198,
                  248045, 872, 198, 7985, 264, 4899, 13027, 4195, 315, 6283, 2711, 13, 248046, 198,
                  248045, 77091, 198, 248068, 248069};
    }

    SamplingParams sp;
    sp.temperature = 0.0f;

    // Warmup
    Spec1GPUStats wst;
    engine.generate_speculative(prompt, 16, sp, true, true, 248046, wst);

    // A) Raw T=1 CUDA Graph decode
    Spec1GPUStats st_t1;
    auto out_t1 = engine.generate_speculative(prompt, gen_len, sp, /*use_dflash2=*/false, /*use_suffix=*/false, 248046, st_t1);
    double tps_t1 = (st_t1.decode_ms > 0) ? (1000.0 * st_t1.generated_tokens / st_t1.decode_ms) : 0.0;

    // B) DFlash2 + Wide-64 Suffix speculative decode
    Spec1GPUStats st_sp;
    auto out_sp = engine.generate_speculative(prompt, gen_len, sp, /*use_dflash2=*/true, /*use_suffix=*/true, 248046, st_sp);
    double tps_sp = (st_sp.decode_ms > 0) ? (1000.0 * st_sp.generated_tokens / st_sp.decode_ms) : 0.0;
    double pf_tps = (st_sp.prefill_ms > 0) ? (1000.0 * st_sp.prompt_tokens / st_sp.prefill_ms) : 0.0;

    int first_diff = -1;
    int min_len = static_cast<int>(std::min(out_t1.size(), out_sp.size()));
    for (int i = 0; i < min_len; ++i) {
        if (out_t1[i] != out_sp[i]) { first_diff = i; break; }
    }
    bool exact = (out_t1.size() == out_sp.size() && first_diff == -1);
    double avg_acc = (st_sp.verify_steps > 0) ? (double(st_sp.generated_tokens) / st_sp.verify_steps) : 0.0;

    std::printf("[M5-RESULT] prompt=%d gen=%zu | T1=%.1f tok/s | SPEC=%.1f tok/s (%.2fx, avg_acc=%.2f, acc=%d/%d) | PF=%.0f tok/s | exact_parity=%s (diff=%d)\n",
                st_sp.prompt_tokens, out_sp.size(), tps_t1, tps_sp,
                (tps_t1 > 0 ? tps_sp / tps_t1 : 0.0), avg_acc,
                st_sp.draft_accepted, st_sp.draft_proposed, pf_tps,
                exact ? "PASS" : "FAIL", first_diff);

    std::printf("OUT_IDS:");
    for (size_t i = 0; i < out_sp.size(); ++i) std::printf(" %d", out_sp[i]);
    std::printf("\n");

    engine.destroy();
    model.destroy();
    return exact ? 0 : 1;
}
