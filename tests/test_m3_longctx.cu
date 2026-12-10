// Milestone 3: 256K Paged int8 KV Cache + QSA Lightning Indexer + Tensor-Core Chunked Prefill Test
// Usage:
//   test_m3_longctx <trunk.gguf> <ple.gguf> <dflash2.pack> <max_seq> --stdin
// Stdin commands:
//   RUN <id> <max_toks> <eos_id> <token_file_path>
//     (reads binary int32 prompt token IDs from <token_file_path>, prefills in T=256 TC chunks,
//      generates up to max_toks greedily with DFlash2+Suffix, prints timings + generated IDs!)

#include "engine.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

static int run_sparse_parity(const std::string& trunk, const std::string& ple, int prompt_len) {
    if (prompt_len < 2304) prompt_len = 2560; // 10 chunks of 256 -> n_blocks = 640 > 512
    const int max_seq = std::max(8192, (prompt_len + 512) * 2);

    q4::Qwen4Model model;
    std::string err;
    if (!model.load(trunk, ple, "", 1.0f, err)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 2;
    }
    q4::Qwen4Engine eng;
    if (!eng.init(&model, max_seq, /*use_graphs=*/true, /*max_slots=*/2)) {
        std::fprintf(stderr, "Engine init failed\n");
        return 3;
    }

    // Deterministic synthetic-vocab prompt across common ASCII/code token IDs [100..4095]
    std::vector<int32_t> prompt(prompt_len);
    for (int i = 0; i < prompt_len; ++i) {
        prompt[i] = 100 + ((i * 131 + 17) % 3900);
    }
    const int32_t probe_tok = 777;
    std::vector<int32_t> peer_prompt(256);
    for (int i = 0; i < 256; ++i) peer_prompt[i] = 200 + ((i * 97 + 5) % 3000);

    auto compare_blocks = [](const char* label, const int32_t* a, const int32_t* b) -> std::pair<int, int> {
        int exact_pos = 0;
        std::unordered_set<int32_t> sa(a, a + q4::kIdxTopBlocks);
        int set_match = 0;
        for (int i = 0; i < q4::kIdxTopBlocks; ++i) {
            if (a[i] == b[i]) exact_pos++;
            if (sa.count(b[i])) set_match++;
        }
        std::printf("[REAL-SPARSE-PARITY] %-34s exact_ordered=%d/512 | set_overlap=%d/512\n",
                    label, exact_pos, set_match);
        return {exact_pos, set_match};
    };

    // 1. 256-token Tensor-Core prefill -> inspect last chunk token (pos = prompt_len - 1),
    //    then 1-tok decode at pos = prompt_len!
    int32_t sel_pf_last[q4::kIdxTopBlocks] = {};
    int32_t sel_pf_next[q4::kIdxTopBlocks] = {};
    eng.reset_sequence();
    auto pf_res = eng.prefill_tokens(prompt.data(), prompt_len, /*compute_last_logits=*/true);
    const int last_chunk_idx = (prompt_len - 1) % 256;
    eng.debug_read_last_qsa_sel_blocks(last_chunk_idx, sel_pf_last);
    auto pf_step = eng.step_token(probe_tok, /*compute_logits=*/true);
    eng.debug_read_last_qsa_sel_blocks(0, sel_pf_next);

    // 2. Token-by-token 1-tok decode across the entire prompt -> inspect pos = prompt_len - 1 and prompt_len!
    int32_t sel_t1_last[q4::kIdxTopBlocks] = {};
    int32_t sel_t1_next[q4::kIdxTopBlocks] = {};
    eng.reset_sequence();
    q4::StepResult t1_last{};
    for (int i = 0; i < prompt_len; ++i) {
        t1_last = eng.step_token(prompt[i], /*compute_logits=*/(i == prompt_len - 1));
    }
    eng.debug_read_last_qsa_sel_blocks(0, sel_t1_last);
    auto t1_step = eng.step_token(probe_tok, /*compute_logits=*/true);
    eng.debug_read_last_qsa_sel_blocks(0, sel_t1_next);

    // 3. Ragged B=2 twice on the exact same prefilled sequence (slot 0 = prompt, slot 1 = peer_prompt)
    int32_t sel_rag_next[q4::kIdxTopBlocks] = {};
    int32_t sel_rag_rep[q4::kIdxTopBlocks]  = {};
    int32_t rag_out[2] = {-1, -1};
    int32_t rag_rep[2] = {-1, -1};
    bool rag_ok = true;
    for (int rep = 0; rep < 2; ++rep) {
        eng.reset_sequence();
        int s0 = eng.alloc_slot(1);
        int s1 = eng.alloc_slot(1);
        q4::SamplingParams sp_g;
        sp_g.temperature = 0.0f;
        q4::FastRng rng0(42), rng1(43);
        eng.prefill_slot(s0, prompt.data(), prompt_len, nullptr, 0, sp_g, rng0);
        eng.prefill_slot(s1, peer_prompt.data(), static_cast<int>(peer_prompt.size()), nullptr, 0, sp_g, rng1);
        int sids[2] = {s0, s1};
        int32_t toks[2] = {probe_tok, 888};
        q4::SamplingParams sps[2] = {sp_g, sp_g};
        q4::FastRng rngs[2] = {rng0, rng1};
        int32_t out_tmp[2] = {-1, -1};
        rag_ok = rag_ok && eng.decode_slots_ragged(sids, toks, 2, sps, rngs, out_tmp);
        eng.debug_read_last_qsa_sel_blocks(0, rep == 0 ? sel_rag_next : sel_rag_rep);
        if (rep == 0) { rag_out[0] = out_tmp[0]; rag_out[1] = out_tmp[1]; }
        else          { rag_rep[0] = out_tmp[0]; rag_rep[1] = out_tmp[1]; }
        eng.free_slot(s0);
        eng.free_slot(s1);
    }

    auto p_last = compare_blocks("TC_prefill vs 1tok_decode (last)", sel_pf_last, sel_t1_last);
    auto p_next = compare_blocks("post_prefill vs 1tok_decode (+1)", sel_pf_next, sel_t1_next);
    auto p_rag  = compare_blocks("ragged_B2 vs single_stream (+1)",  sel_rag_next, sel_pf_next);
    auto p_rrep = compare_blocks("ragged_B2 deterministic repeat",    sel_rag_next, sel_rag_rep);
    std::printf("[REAL-SPARSE-PARITY] next_tok: pf_last=%d t1_last=%d | pf_next=%d t1_next=%d rag_next=%d rag_rep=%d (rag_ok=%d)\n",
                pf_res.next_token, t1_last.next_token, pf_step.next_token, t1_step.next_token, rag_out[0], rag_rep[0], int(rag_ok));

    eng.destroy();
    model.destroy();
    if (!rag_ok) return 4;
    if (p_rrep.first != q4::kIdxTopBlocks || rag_out[0] != rag_rep[0]) {
        std::fprintf(stderr, "FAIL: ragged_B2 deterministic repeat differed (%d/512)\n", p_rrep.first);
        return 5;
    }
    if (p_rag.second < 504 || p_last.second < 496 || p_next.second < 496) {
        std::fprintf(stderr, "FAIL: real-engine cross-mode sparse overlap too low (rag=%d, last=%d, next=%d / 512)\n",
                     p_rag.second, p_last.second, p_next.second);
        return 6;
    }
    if (pf_res.next_token != t1_last.next_token || pf_step.next_token != t1_step.next_token || rag_out[0] != pf_step.next_token) {
        std::fprintf(stderr, "FAIL: real-engine cross-mode greedy next_token diverged\n");
        return 7;
    }
    std::printf("[PASS] REAL-ENGINE SPARSE PARITY CHECK PASSED!\n");
    return 0;
}

static std::vector<int32_t> read_bin_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<int32_t> out(sz / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string(argv[1]) == "--sparse-parity") {
        int prompt_len = (argc >= 5) ? std::atoi(argv[4]) : 2560;
        return run_sparse_parity(argv[2], argv[3], prompt_len);
    }
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <trunk.gguf> <ple.gguf> <dflash2.pack> <max_seq> --stdin\n"
                             "   or: %s --sparse-parity <trunk.gguf> <ple.gguf> [prompt_len=2560]\n", argv[0], argv[0]);
        return 1;
    }
    std::string trunk = argv[1];
    std::string ple   = argv[2];
    std::string df2   = argv[3];
    int max_seq       = std::stoi(argv[4]);

    q4::Qwen4Model model;
    std::string err;
    if (!model.load(trunk, ple, "", 1.0f, err)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 2;
    }

    q4::Qwen4Engine eng;
    eng.init(&model, max_seq, true);
    if (!df2.empty() && df2 != "-") {
        if (!eng.init_dflash2(df2, err)) {
            std::fprintf(stderr, "DFlash2 load failed: %s\n", err.c_str());
            return 3;
        }
    }

    // Print exact VRAM headroom on both GPUs after full 256K int8 KV + Indexer + DFlash2 allocation!
    for (int r = 0; r < 2; ++r) {
        size_t free_b = 0, total_b = 0;
        cudaSetDevice(r);
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("[silex] GPU%d VRAM @ max_seq=%d: free=%.2f GiB / total=%.2f GiB\n",
                    r, max_seq, free_b / 1073741824.0, total_b / 1073741824.0);
    }
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string op, id, path;
        int max_toks = 48;
        int32_t eos_id = 248045;
        iss >> op >> id >> max_toks >> eos_id >> path;
        if (op != "RUN") continue;

        auto prompt = read_bin_ids(path);
        if (prompt.empty()) {
            std::fprintf(stderr, "Failed to read prompt file: %s\n", path.c_str());
            continue;
        }

        q4::SamplingParams sp;
        sp.temperature = 0.0f;
        q4::SpecStats st;
        auto gen = eng.generate_speculative(prompt, max_toks, sp, true, true, eos_id, st, true);

        double pf_tps = (st.prefill_ms > 0.0) ? (double(st.prompt_tokens) * 1000.0 / st.prefill_ms) : 0.0;
        double dc_tps = (st.decode_ms > 0.0 && st.generated_tokens > 1)
            ? (double(st.generated_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
        double avg_acc = (st.verify_steps > 0) ? (double(st.generated_tokens - 1) / double(st.verify_steps)) : 0.0;

        std::printf("NEEDLE %-16s ctx=%6d | pf=%7.1f tok/s (%.2fs) | dec=%6.1f tok/s (acc=%.2f) | IDS:",
                    id.c_str(), st.prompt_tokens, pf_tps, st.prefill_ms / 1000.0, dc_tps, avg_acc);
        for (size_t i = 0; i < gen.size(); ++i) {
            std::printf("%s%d", i ? "," : "", gen[i]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    eng.destroy();
    model.destroy();
    return 0;
}
