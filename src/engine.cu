#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <type_traits>

namespace q4 {

namespace {

template <typename T>
void alloc_dev(T** ptr, size_t count) {
    Q4_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    Q4_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
}

// (k_copy_tap_hc_mean_batch lives in kernels_batch.cuh)

inline int tap_index_for_layer(int il) {
    for (int i = 0; i < DFlash2Drafter::kNumTaps; ++i) {
        if (DFlash2Drafter::kTapLayers[i] == il) return i;
    }
    return -1;
}

} // namespace

bool Qwen4Engine::init(Qwen4Model* model, int max_seq, bool use_graphs, int max_slots) {
    model_ = model;
    max_seq_ = max_seq;
    max_slots_ = std::clamp(max_slots, 1, kMaxBatchSlots);
    pos_ = 0;
    loop_passes_ = 1;
    use_graphs_ = use_graphs;
    history_.clear();

    ar_.init(0, 1);

    Q4_CUDA_CHECK(cudaSetDevice(0));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_pkt_, sizeof(StepInputPacket), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bpkt_, sizeof(BatchInputPacket), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_best_val_, 2 * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_best_idx_, 2 * sizeof(int32_t), cudaHostAllocPortable));
    for (int r = 0; r < 2; ++r) {
        Q4_CUDA_CHECK(cudaHostAlloc(&h_rpkt_[r], sizeof(RaggedBatchPacket), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_b_best_v_[r], kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_b_best_i_[r], kMaxVerifyT * sizeof(int32_t), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_max_[r], kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_se_[r],  kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_dl_[r],  kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_tv_[r],  kMaxVerifyT * kSampleTopK * sizeof(float), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_ti_[r],  kMaxVerifyT * kSampleTopK * sizeof(int32_t), cudaHostAllocPortable));
    }
    alloc_dev(&d_taps_gpu0_, size_t(kMaxPrefillT) * DFlash2Drafter::kNumTaps * Qwen4Config::kEmbd);

    const int lm_blocks = (Qwen4Config::kVocab / 2 + 7) / 8; // 15,520
    const int n_pages = (max_seq + kKvPageSize - 1) / kKvPageSize;
    const int n_idx_blocks = n_pages * kIdxBlocksPerPg;
    std::vector<int32_t> h_ptbl(n_pages);
    for (int i = 0; i < n_pages; ++i) h_ptbl[i] = i;

    free_pages_.clear();
    free_pages_.reserve(n_pages);
    for (int i = n_pages - 1; i >= 0; --i) free_pages_.push_back(i);
    for (int sl = 0; sl < kMaxBatchSlots; ++sl) slots_[sl] = SlotMeta{};

    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        s.dev_id = r;
        s.max_pages = n_pages;
        s.max_idx_blocks = n_idx_blocks;
        s.max_slots = max_slots_;
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&s.comp_s, cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&s.copy_s, cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_fork, cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_push, cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_h2d, cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_commit, cudaEventDisableTiming));

        alloc_dev(&s.d_pkt, 1);
        alloc_dev(&s.d_bpkt, 1);
        alloc_dev(&s.d_rpkt, 1);
        alloc_dev(&s.d_page_table, n_pages);
        Q4_CUDA_CHECK(cudaMemcpy(s.d_page_table, h_ptbl.data(), size_t(n_pages) * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int g = 0; g < 30; ++g) {
            alloc_dev(&s.gdn_conv_hist[g], 3 * Qwen4Config::kGdnLocalQKV);
            alloc_dev(&s.gdn_ssm_state[g],
                      Qwen4Config::kGdnLocalVHeads * Qwen4Config::kSsmStateDim * Qwen4Config::kSsmStateDim);
        }
        alloc_dev(&s.ple_hist, Qwen4Config::kPleHistLen * Qwen4Config::kHCDim);
        const size_t kv_toks = size_t(n_pages) * kKvPageSize;
        for (int q = 0; q < 10; ++q) {
            alloc_dev(&s.qsa_k_qs[q], kv_toks * Qwen4Config::kHeadDim);
            alloc_dev(&s.qsa_k_d[q],  kv_toks * (Qwen4Config::kHeadDim / 32));
            alloc_dev(&s.qsa_v_qs[q], kv_toks * Qwen4Config::kHeadDim);
            alloc_dev(&s.qsa_v_d[q],  kv_toks * (Qwen4Config::kHeadDim / 32));
            alloc_dev(&s.idx_k_pool_qs[q], size_t(n_idx_blocks) * kIdxDim);
            alloc_dev(&s.idx_k_pool_d[q],  size_t(n_idx_blocks) * (kIdxDim / 32));
            alloc_dev(&s.idx_k_tail[q],    4 * kIdxDim);
        }

        // Bind slot 0 to primary buffers; allocate extra per-slot state for slots 1..max_slots-1 (~30.5 MiB/slot)
        s.slot_ple_hist[0] = s.ple_hist;
        s.slot_page_tbl[0] = s.d_page_table;
        for (int g = 0; g < 30; ++g) {
            s.slot_gdn_conv[0][g] = s.gdn_conv_hist[g];
            s.slot_gdn_ssm[0][g]  = s.gdn_ssm_state[g];
        }
        for (int q = 0; q < 10; ++q) s.slot_idx_tail[0][q] = s.idx_k_tail[q];

        for (int sid = 1; sid < max_slots_; ++sid) {
            alloc_dev(&s.slot_ple_hist[sid], Qwen4Config::kPleHistLen * Qwen4Config::kHCDim);
            alloc_dev(&s.slot_page_tbl[sid], n_pages);
            for (int g = 0; g < 30; ++g) {
                alloc_dev(&s.slot_gdn_conv[sid][g], 3 * Qwen4Config::kGdnLocalQKV);
                alloc_dev(&s.slot_gdn_ssm[sid][g],
                          Qwen4Config::kGdnLocalVHeads * Qwen4Config::kSsmStateDim * Qwen4Config::kSsmStateDim);
            }
            for (int q = 0; q < 10; ++q) alloc_dev(&s.slot_idx_tail[sid][q], 4 * kIdxDim);
        }

        // T=1 scratch
        alloc_dev(&s.res_hc, Qwen4Config::kHCDim);
        alloc_dev(&s.hc_xn, Qwen4Config::kHCDim);
        alloc_dev(&s.hc_xn_qs, Qwen4Config::kHCDim);
        alloc_dev(&s.hc_xn_d, Qwen4Config::kHCDim / 32);
        alloc_dev(&s.hc_lo_inj, Qwen4Config::kHCLowRank + Qwen4Config::kHC);
        alloc_dev(&s.cur, Qwen4Config::kEmbd);
        alloc_dev(&s.cur_qs, Qwen4Config::kEmbd);
        alloc_dev(&s.cur_d, Qwen4Config::kEmbd / 32);
        alloc_dev(&s.attn_partial, Qwen4Config::kEmbd);

        alloc_dev(&s.ple_emb_qs, Qwen4Config::kEmbd);
        alloc_dev(&s.ple_emb_d, Qwen4Config::kEmbd / 32);
        alloc_dev(&s.ple_kv_out, 10240);
        alloc_dev(&s.ple_kn, Qwen4Config::kHCDim);
        alloc_dev(&s.ple_qn, Qwen4Config::kHCDim);
        alloc_dev(&s.ple_gated, Qwen4Config::kHCDim);
        alloc_dev(&s.ple_normed, Qwen4Config::kHCDim);

        alloc_dev(&s.gdn_in_out, Qwen4Config::kGdnLocalInProj);
        alloc_dev(&s.gdn_qkv_out, Qwen4Config::kGdnLocalQKV);
        alloc_dev(&s.gdn_rec_out, Qwen4Config::kGdnLocalVHeads * Qwen4Config::kSsmStateDim);
        alloc_dev(&s.attn_out_qs, Qwen4Config::kEmbd);
        alloc_dev(&s.attn_out_d, Qwen4Config::kEmbd / 32);

        alloc_dev(&s.qsa_qkv_out, Qwen4Config::kQsaLocalQKV);
        alloc_dev(&s.qsa_q, Qwen4Config::kQsaLocalQHeads * Qwen4Config::kHeadDim);
        alloc_dev(&s.qsa_gate, Qwen4Config::kQsaLocalQHeads * Qwen4Config::kHeadDim);
        alloc_dev(&s.qsa_split_acc, kQsaSplitK * Qwen4Config::kQsaLocalQHeads * Qwen4Config::kHeadDim);
        alloc_dev(&s.qsa_split_m, kQsaSplitK * Qwen4Config::kQsaLocalQHeads);
        alloc_dev(&s.qsa_split_l, kQsaSplitK * Qwen4Config::kQsaLocalQHeads);

        alloc_dev(&s.moe_logits, Qwen4Config::kExperts);
        alloc_dev(&s.moe_local_e, Qwen4Config::kExpertsUsed);
        alloc_dev(&s.moe_local_w, Qwen4Config::kExpertsUsed);
        alloc_dev(&s.moe_n_local, 1);
        alloc_dev(&s.moe_hid_f32, Qwen4Config::kExpertsUsed * Qwen4Config::kExpFF);
        alloc_dev(&s.moe_hid_qs, Qwen4Config::kExpertsUsed * Qwen4Config::kExpFF);
        alloc_dev(&s.moe_hid_d, Qwen4Config::kExpertsUsed * (Qwen4Config::kExpFF / 32));
        alloc_dev(&s.moe_hid_s, Qwen4Config::kExpertsUsed * (Qwen4Config::kExpFF / 32));
        alloc_dev(&s.moe_partial_f, Qwen4Config::kEmbd);
        alloc_dev(&s.shexp_mid_f32, Qwen4Config::kExpFF);
        alloc_dev(&s.shexp_mid_qs, Qwen4Config::kExpFF);
        alloc_dev(&s.shexp_mid_d, Qwen4Config::kExpFF / 32);
        alloc_dev(&s.shexp_gate_s, 1);
        alloc_dev(&s.shexp_out_f, Qwen4Config::kEmbd);

        alloc_dev(&s.lm_logits, Qwen4Config::kVocab / 2);
        alloc_dev(&s.lm_blk_val, lm_blocks);
        alloc_dev(&s.lm_blk_idx, lm_blocks);
        alloc_dev(&s.lm_best_val, 1);
        alloc_dev(&s.lm_best_idx, 1);

        // Batched T=1..256 prefill & T=1..64 speculative verify scratch
        alloc_dev(&s.b_res_hc, kMaxPrefillT * Qwen4Config::kHCDim);
        alloc_dev(&s.b_hc_xn, kMaxPrefillT * Qwen4Config::kHCDim);
        alloc_dev(&s.b_hc_xn_qs, kMaxPrefillT * Qwen4Config::kHCDim);
        alloc_dev(&s.b_hc_xn_d, kMaxPrefillT * (Qwen4Config::kHCDim / 32));
        alloc_dev(&s.b_hc_lo_inj, kMaxPrefillT * 260);
        alloc_dev(&s.b_cur, kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_cur_qs, kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_cur_d, kMaxPrefillT * (Qwen4Config::kEmbd / 32));
        alloc_dev(&s.b_attn_partial, kMaxPrefillT * Qwen4Config::kEmbd);

        alloc_dev(&s.b_ple_emb_qs, kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_ple_emb_d, kMaxPrefillT * (Qwen4Config::kEmbd / 32));
        alloc_dev(&s.b_ple_kv_out, kMaxPrefillT * 10240);
        alloc_dev(&s.b_ple_kn, kMaxPrefillT * Qwen4Config::kHCDim);
        alloc_dev(&s.b_ple_qn, kMaxPrefillT * Qwen4Config::kHCDim);
        alloc_dev(&s.b_ple_gated, kMaxPrefillT * Qwen4Config::kHCDim);
        alloc_dev(&s.b_ple_normed, kMaxPrefillT * Qwen4Config::kHCDim);

        for (int g = 0; g < 30; ++g) {
            const size_t cap = (g == 0) ? kMaxPrefillT : kMaxVerifyT;
            alloc_dev(&s.b_gdn_in_out[g],  cap * Qwen4Config::kGdnLocalInProj);
            alloc_dev(&s.b_gdn_qkv_out[g], cap * Qwen4Config::kGdnLocalQKV);
        }
        alloc_dev(&s.b_gdn_rec_out, kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_attn_out_qs, kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_attn_out_d,  kMaxPrefillT * (Qwen4Config::kEmbd / 32));

        alloc_dev(&s.b_qsa_qkv_out,   kMaxPrefillT * Qwen4Config::kQsaLocalQKVIdx);
        alloc_dev(&s.b_qsa_q,         kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_qsa_gate,      kMaxPrefillT * Qwen4Config::kEmbd);
        alloc_dev(&s.b_qsa_split_acc, kMaxPrefillT * kQsaSplitK * Qwen4Config::kQsaLocalQHeads * Qwen4Config::kHeadDim);
        alloc_dev(&s.b_qsa_split_m,   kMaxPrefillT * kQsaSplitK * Qwen4Config::kQsaLocalQHeads);
        alloc_dev(&s.b_qsa_split_l,   kMaxPrefillT * kQsaSplitK * Qwen4Config::kQsaLocalQHeads);

        alloc_dev(&s.b_idx_qk_out,     kMaxPrefillT * Qwen4Config::kQsaIdxQK);
        alloc_dev(&s.b_idx_q_qs,       kMaxPrefillT * kIdxHeads * kIdxDim);
        alloc_dev(&s.b_idx_q_d,        kMaxPrefillT * kIdxHeads * (kIdxDim / 32));
        for (int q = 0; q < 10; ++q) {
            const size_t cap = (q == 0) ? kMaxPrefillT : kMaxVerifyT;
            alloc_dev(&s.b_idx_k_save[q], cap * kIdxDim);
        }
        alloc_dev(&s.b_idx_scores,     size_t(64) * n_idx_blocks);
        alloc_dev(&s.b_idx_sel_blocks, size_t(kMaxPrefillT) * kIdxTopBlocks);

        alloc_dev(&s.b_moe_logits,   kMaxPrefillT * Qwen4Config::kExperts);
        alloc_dev(&s.b_moe_local_e,  kMaxPrefillT * 8);
        alloc_dev(&s.b_moe_local_w,  kMaxPrefillT * 8);
        alloc_dev(&s.b_moe_n_local,  kMaxPrefillT);
        alloc_dev(&s.b_moe_uniq_e,   256);
        alloc_dev(&s.b_moe_uniq_off, 257);
        alloc_dev(&s.b_moe_n_uniq,   1);
        alloc_dev(&s.b_moe_pair_tok,  kMaxPrefillT * 8);
        alloc_dev(&s.b_moe_slot2pair, kMaxPrefillT * 8);
        alloc_dev(&s.b_moe_pair_hid,  kMaxPrefillT * 8 * Qwen4Config::kExpFF);
        alloc_dev(&s.b_moe_pair_qs,   kMaxPrefillT * 8 * Qwen4Config::kExpFF);
        alloc_dev(&s.b_moe_pair_d,    kMaxPrefillT * 8 * (Qwen4Config::kExpFF / 32));
        alloc_dev(&s.b_moe_pair_s,    kMaxPrefillT * 8 * (Qwen4Config::kExpFF / 32));
        alloc_dev(&s.b_moe_pair_out,  kMaxPrefillT * 8 * Qwen4Config::kEmbd);
        alloc_dev(&s.b_moe_partial_f, kMaxPrefillT * Qwen4Config::kEmbd);

        alloc_dev(&s.b_shexp_mid_f32, kMaxPrefillT * Qwen4Config::kExpFF);
        alloc_dev(&s.b_shexp_mid_qs,  kMaxPrefillT * Qwen4Config::kExpFF);
        alloc_dev(&s.b_shexp_mid_d,   kMaxPrefillT * (Qwen4Config::kExpFF / 32));
        alloc_dev(&s.b_shexp_gate_s,  kMaxPrefillT);
        alloc_dev(&s.b_shexp_out_f,   kMaxPrefillT * Qwen4Config::kEmbd);

        alloc_dev(&s.b_lm_logits,   size_t(kMaxVerifyT) * (Qwen4Config::kVocab / 2));
        alloc_dev(&s.b_lm_blk_val,  size_t(kMaxVerifyT) * lm_blocks);
        alloc_dev(&s.b_lm_blk_idx,  size_t(kMaxVerifyT) * lm_blocks);
        alloc_dev(&s.b_lm_best_val, kMaxVerifyT);
        alloc_dev(&s.b_lm_best_idx, kMaxVerifyT);

        alloc_dev(&s.b_draft_ids,   kMaxVerifyT);
        alloc_dev(&s.b_samp_max,    kMaxVerifyT);
        alloc_dev(&s.b_samp_se,     kMaxVerifyT);
        alloc_dev(&s.b_samp_dlogit, kMaxVerifyT);
        alloc_dev(&s.b_samp_topk_v, kMaxVerifyT * kSampleTopK);
        alloc_dev(&s.b_samp_topk_i, kMaxVerifyT * kSampleTopK);
        alloc_dev(&s.b_samp_c_max,  kMaxVerifyT * kLogitsChunks);
        alloc_dev(&s.b_samp_c_se,   kMaxVerifyT * kLogitsChunks);
        alloc_dev(&s.b_samp_c_tv,   kMaxVerifyT * kLogitsChunks * kLogitsChunkTopK);
        alloc_dev(&s.b_samp_c_ti,   kMaxVerifyT * kLogitsChunks * kLogitsChunkTopK);
    }

    reset_sequence();
    if (use_graphs_) {
        capture_graphs();
    }
    return true;
}

bool Qwen4Engine::init_dflash2(const std::string& pack_path, std::string& err) {
    if (!model_) { err = "init_dflash2 called before init()"; return false; }
    return dflash2_.load(pack_path, *model_, err);
}

bool Qwen4Engine::init_loop_adapter(const std::string& safetensors_path, std::string& err) {
    if (!model_) { err = "init_loop_adapter called before init()"; return false; }
    return loop_.load(safetensors_path, 2, err);
}

void Qwen4Engine::destroy() {
    dflash2_.destroy();
    loop_.destroy();
    cudaSetDevice(0);
    if (d_taps_gpu0_) { cudaFree(d_taps_gpu0_); d_taps_gpu0_ = nullptr; }

    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        cudaSetDevice(r);
        if (s.graph_prefill)  { cudaGraphExecDestroy(s.graph_prefill);  s.graph_prefill  = nullptr; }
        if (s.graph_decode)   { cudaGraphExecDestroy(s.graph_decode);   s.graph_decode   = nullptr; }
        for (int tv = 0; tv <= 8; ++tv) {
            if (s.graph_verify[tv])       { cudaGraphExecDestroy(s.graph_verify[tv]);       s.graph_verify[tv]       = nullptr; }
            if (s.graph_verify_stoch[tv]) { cudaGraphExecDestroy(s.graph_verify_stoch[tv]); s.graph_verify_stoch[tv] = nullptr; }
        }
        if (s.graph_verify16)      { cudaGraphExecDestroy(s.graph_verify16);      s.graph_verify16      = nullptr; }
        if (s.graph_prefill256) { cudaGraphExecDestroy(s.graph_prefill256); s.graph_prefill256 = nullptr; }
        for (int nc = 0; nc < 8; ++nc) {
            if (s.graph_commit[nc]) { cudaGraphExecDestroy(s.graph_commit[nc]); s.graph_commit[nc] = nullptr; }
        }
        for (int b = 0; b <= kMaxBatchSlots; ++b) {
            if (s.graph_ragged[b])       { cudaGraphExecDestroy(s.graph_ragged[b]);       s.graph_ragged[b]       = nullptr; }
            if (s.graph_ragged_stoch[b]) { cudaGraphExecDestroy(s.graph_ragged_stoch[b]); s.graph_ragged_stoch[b] = nullptr; }
        }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        s.ple_hist     = s.slot_ple_hist[0];
        s.d_page_table = s.slot_page_tbl[0];
        for (int g = 0; g < 30; ++g) {
            s.gdn_conv_hist[g] = s.slot_gdn_conv[0][g];
            s.gdn_ssm_state[g] = s.slot_gdn_ssm[0][g];
        }
        for (int q = 0; q < 10; ++q) s.idx_k_tail[q] = s.slot_idx_tail[0][q];
        for (int sid = 1; sid < s.max_slots; ++sid) {
            cf(s.slot_ple_hist[sid]);
            cf(s.slot_page_tbl[sid]);
            for (int g = 0; g < 30; ++g) { cf(s.slot_gdn_conv[sid][g]); cf(s.slot_gdn_ssm[sid][g]); }
            for (int q = 0; q < 10; ++q) cf(s.slot_idx_tail[sid][q]);
        }
        cf(s.d_pkt); cf(s.d_bpkt); cf(s.d_rpkt); cf(s.d_page_table);
        for (int g = 0; g < 30; ++g) {
            cf(s.gdn_conv_hist[g]); cf(s.gdn_ssm_state[g]);
            cf(s.b_gdn_in_out[g]); cf(s.b_gdn_qkv_out[g]);
        }
        cf(s.ple_hist);
        for (int q = 0; q < 10; ++q) {
            cf(s.qsa_k_qs[q]); cf(s.qsa_k_d[q]); cf(s.qsa_v_qs[q]); cf(s.qsa_v_d[q]);
            cf(s.idx_k_pool_qs[q]); cf(s.idx_k_pool_d[q]); cf(s.idx_k_tail[q]);
            cf(s.b_idx_k_save[q]);
        }
        cf(s.b_idx_qk_out); cf(s.b_idx_q_qs); cf(s.b_idx_q_d);
        cf(s.b_idx_scores); cf(s.b_idx_sel_blocks);
        cf(s.res_hc); cf(s.hc_xn); cf(s.hc_xn_qs); cf(s.hc_xn_d);
        cf(s.hc_lo_inj); cf(s.cur); cf(s.cur_qs); cf(s.cur_d); cf(s.attn_partial);
        cf(s.ple_emb_qs); cf(s.ple_emb_d); cf(s.ple_kv_out);
        cf(s.ple_kn); cf(s.ple_qn); cf(s.ple_gated); cf(s.ple_normed);
        cf(s.gdn_in_out); cf(s.gdn_qkv_out); cf(s.gdn_rec_out);
        cf(s.attn_out_qs); cf(s.attn_out_d);
        cf(s.qsa_qkv_out); cf(s.qsa_q); cf(s.qsa_gate);
        cf(s.qsa_split_acc); cf(s.qsa_split_m); cf(s.qsa_split_l);
        cf(s.moe_logits); cf(s.moe_local_e); cf(s.moe_local_w); cf(s.moe_n_local);
        cf(s.moe_hid_f32); cf(s.moe_hid_qs); cf(s.moe_hid_d); cf(s.moe_hid_s); cf(s.moe_partial_f);
        cf(s.shexp_mid_f32); cf(s.shexp_mid_qs); cf(s.shexp_mid_d);
        cf(s.shexp_gate_s); cf(s.shexp_out_f);
        cf(s.lm_logits); cf(s.lm_blk_val); cf(s.lm_blk_idx);
        cf(s.lm_best_val); cf(s.lm_best_idx);

        cf(s.b_res_hc); cf(s.b_hc_xn); cf(s.b_hc_xn_qs); cf(s.b_hc_xn_d);
        cf(s.b_hc_lo_inj); cf(s.b_cur); cf(s.b_cur_qs); cf(s.b_cur_d); cf(s.b_attn_partial);
        cf(s.b_ple_emb_qs); cf(s.b_ple_emb_d); cf(s.b_ple_kv_out);
        cf(s.b_ple_kn); cf(s.b_ple_qn); cf(s.b_ple_gated); cf(s.b_ple_normed);
        cf(s.b_gdn_rec_out); cf(s.b_attn_out_qs); cf(s.b_attn_out_d);
        cf(s.b_qsa_qkv_out); cf(s.b_qsa_q); cf(s.b_qsa_gate);
        cf(s.b_qsa_split_acc); cf(s.b_qsa_split_m); cf(s.b_qsa_split_l);
        cf(s.b_moe_logits); cf(s.b_moe_local_e); cf(s.b_moe_local_w); cf(s.b_moe_n_local);
        cf(s.b_moe_uniq_e); cf(s.b_moe_uniq_off); cf(s.b_moe_n_uniq);
        cf(s.b_moe_pair_tok); cf(s.b_moe_slot2pair); cf(s.b_moe_pair_hid);
        cf(s.b_moe_pair_qs); cf(s.b_moe_pair_d); cf(s.b_moe_pair_s); cf(s.b_moe_pair_out); cf(s.b_moe_partial_f);
        cf(s.b_shexp_mid_f32); cf(s.b_shexp_mid_qs); cf(s.b_shexp_mid_d);
        cf(s.b_shexp_gate_s); cf(s.b_shexp_out_f);
        cf(s.b_lm_logits); cf(s.b_lm_blk_val); cf(s.b_lm_blk_idx);
        cf(s.b_lm_best_val); cf(s.b_lm_best_idx);
        cf(s.b_draft_ids); cf(s.b_samp_max); cf(s.b_samp_se); cf(s.b_samp_dlogit);
        cf(s.b_samp_topk_v); cf(s.b_samp_topk_i);
        cf(s.b_samp_c_max); cf(s.b_samp_c_se); cf(s.b_samp_c_tv); cf(s.b_samp_c_ti);

        cudaEventDestroy(s.ev_fork); cudaEventDestroy(s.ev_push);
        cudaEventDestroy(s.ev_h2d);  cudaEventDestroy(s.ev_commit);
        cudaStreamDestroy(s.comp_s); cudaStreamDestroy(s.copy_s);
    }
    ar_.destroy();
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cfh(h_pkt_); cfh(h_bpkt_); cfh(h_best_val_); cfh(h_best_idx_);
    for (int r = 0; r < 2; ++r) {
        cfh(h_rpkt_[r]);
        cfh(h_b_best_v_[r]); cfh(h_b_best_i_[r]);
        cfh(h_samp_max_[r]); cfh(h_samp_se_[r]); cfh(h_samp_dl_[r]);
        cfh(h_samp_tv_[r]); cfh(h_samp_ti_[r]);
    }
}

void Qwen4Engine::reset_sequence() {
    if (commit_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].copy_s));
        }
        commit_pending_ = false;
    }
    pos_ = 0;
    h2d_pending_ = false;
    pending_T_ = 0;
    history_.clear();
    suffix_.reset();
    dflash2_.reset();
    ar_.reset_steps();
    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(r));
        for (int g = 0; g < 30; ++g) {
            Q4_CUDA_CHECK(cudaMemsetAsync(s.gdn_conv_hist[g], 0,
                3 * Qwen4Config::kGdnLocalQKV * sizeof(float), s.comp_s));
            Q4_CUDA_CHECK(cudaMemsetAsync(s.gdn_ssm_state[g], 0,
                Qwen4Config::kGdnLocalVHeads * Qwen4Config::kSsmStateDim * Qwen4Config::kSsmStateDim * sizeof(float),
                s.comp_s));
        }
        Q4_CUDA_CHECK(cudaMemsetAsync(s.ple_hist, 0, Qwen4Config::kPleHistLen * Qwen4Config::kHCDim * sizeof(float), s.comp_s));
        for (int q = 0; q < 10; ++q) {
            Q4_CUDA_CHECK(cudaMemsetAsync(s.idx_k_tail[q], 0, 4 * kIdxDim * sizeof(float), s.comp_s));
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(s.comp_s));
    }
}

// =============================================================================
// T=1 CUDA-Graph Forward Pass (M2A)
// =============================================================================

void Qwen4Engine::record_step_rank(int r, bool include_lm_head) {
    auto& s = st_[r];
    const auto& gm = model_->gpu[r];

    k_init_step_input<<<16, 128, 0, s.comp_s>>>(s.d_pkt, s.res_hc, s.ple_emb_qs, s.ple_emb_d);

    bool hc_norm_ready = false;
    auto launch_hc_mix = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                             MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k) {
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_4x2048<<<4, 256, 0, s.comp_s>>>(
                s.res_hc, w_norm, s.hc_xn, s.hc_xn_qs, s.hc_xn_d, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        k_hc_down_batch_splitk8_exact<1><<<down_rows, 256, 0, s.comp_s>>>(
            w_down_inj, s.hc_xn_qs, s.hc_xn_d, s.hc_lo_inj, down_rows);
        if (w_up_q6k.qs != nullptr) {
            k_hc_up_mix_quant_q6k_ts<1><<<dim3(64, 1), 512, 0, s.comp_s>>>(
                w_up_q6k, s.hc_lo_inj, down_rows, s.hc_xn, s.cur, s.cur_qs, s.cur_d, 1);
        } else {
            k_hc_up_mix_quant_dp4a<<<64, 256, 0, s.comp_s>>>(
                w_up_t, s.hc_lo_inj, s.hc_xn, s.cur, s.cur_qs, s.cur_d);
        }
    };

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const auto& lw = gm.layers[il];

        if (il == Qwen4Config::kPleLayer) {
            k_gemv_q8_dp4a<4, 2048><<<10240 / 4, 128, 0, s.comp_s>>>(
                lw.ple_key_val, s.ple_emb_qs, s.ple_emb_d, s.ple_kv_out, 10240);
            k_hc_rms_norm_4x2048<<<4, 256, 0, s.comp_s>>>(s.ple_kv_out, lw.ple_norm_key, s.ple_kn, Qwen4Config::kRmsEps);
            k_hc_rms_norm_4x2048<<<4, 256, 0, s.comp_s>>>(s.res_hc, lw.ple_norm_query, s.ple_qn, Qwen4Config::kRmsEps);
            k_ple_gate_value<<<4, 256, 0, s.comp_s>>>(s.ple_kn, s.ple_qn, s.ple_kv_out + 8192, s.ple_gated);
            k_hc_rms_norm_4x2048<<<4, 256, 0, s.comp_s>>>(s.ple_gated, lw.ple_norm_conv, s.ple_normed, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add<<<8192 / 256, 256, 0, s.comp_s>>>(
                s.res_hc, s.ple_gated, s.ple_normed, s.ple_hist, lw.ple_conv1d, s.d_pkt);
            hc_norm_ready = false;
        }

        launch_hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inj, 260, lw.hc_attn_up_t, lw.hc_attn_up_q6k);

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            k_gemv_q8_dp4a<4, 2048><<<Qwen4Config::kGdnLocalInProj / 4, 128, 0, s.comp_s>>>(
                lw.gdn_in_proj, s.cur_qs, s.cur_d, s.gdn_in_out, Qwen4Config::kGdnLocalInProj);
            k_gdn_conv1d_silu_l2_tp2<<<32, 128, 0, s.comp_s>>>(
                s.gdn_in_out, s.gdn_conv_hist[gi], lw.ssm_conv1d_local, s.gdn_qkv_out, Qwen4Config::kRmsEps);
            k_gdn_recurrent_step_tp2<<<dim3(16, 16), dim3(32, 8), 0, s.comp_s>>>(
                s.gdn_qkv_out, s.gdn_in_out + 6144, s.gdn_in_out + 6160,
                lw.ssm_a_local, lw.ssm_dt_local, s.gdn_ssm_state[gi], s.gdn_rec_out);
            k_gdn_norm_gated_sigmoid_quant_tp2<<<16, 128, 0, s.comp_s>>>(
                s.gdn_rec_out, lw.ssm_norm, s.gdn_in_out + 4096,
                s.attn_out_qs, s.attn_out_d, Qwen4Config::kRmsEps);
            k_gemv_q8_dp4a<4, 2048><<<2048 / 4, 128, 0, s.comp_s>>>(
                lw.ssm_out_local, s.attn_out_qs, s.attn_out_d, s.attn_partial, 2048);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            k_gemv_q8_dp4a<4, 2048><<<Qwen4Config::kQsaLocalQKV / 4, 128, 0, s.comp_s>>>(
                lw.qsa_qkv_proj, s.cur_qs, s.cur_d, s.qsa_qkv_out, Qwen4Config::kQsaLocalQKV);
            k_qsa_prep_qk_rope_paged_int8_t1<<<9, 256, 0, s.comp_s>>>(
                s.qsa_qkv_out, lw.attn_q_norm, lw.attn_k_norm,
                s.qsa_q, s.qsa_gate, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                s.d_page_table, s.d_pkt, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);

            // QSA Lightning Indexer (exits in 1 cycle when pos < 2048; O(2048) sparse up to 256K!)
            k_gemv_q8_dp4a<4, 2048><<<Qwen4Config::kQsaIdxQK / 4, 128, 0, s.comp_s>>>(
                lw.idx_qk_proj, s.cur_qs, s.cur_d, s.b_idx_qk_out, Qwen4Config::kQsaIdxQK);
            k_qsa_idx_prep_qk_batch<<<dim3(5, 1), 128, 0, s.comp_s>>>(
                s.b_idx_qk_out, lw.idx_q_norm, lw.idx_k_norm, s.b_idx_q_qs, s.b_idx_q_d,
                s.b_idx_k_save[0], &s.d_pkt->params.pos, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
            k_qsa_idx_score_blocks<<<dim3((s.max_idx_blocks + 255) / 256, 1), 256, 0, s.comp_s>>>(
                s.b_idx_q_qs, s.b_idx_q_d, s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                s.d_page_table, &s.d_pkt->params.pos, s.b_idx_scores, s.max_idx_blocks, 1);
            k_qsa_idx_select_top512<<<1, 512, 0, s.comp_s>>>(
                s.b_idx_scores, &s.d_pkt->params.pos, s.b_idx_sel_blocks, s.max_idx_blocks);

            k_qsa_flash_paged_int8_splitk_t1<<<kQsaSplitK, 256, 0, s.comp_s>>>(
                s.qsa_q, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                s.d_page_table, s.b_idx_sel_blocks,
                s.qsa_split_acc, s.qsa_split_m, s.qsa_split_l, s.d_pkt);
            k_qsa_flash_reduce_gated_quant_tp2<<<8, 256, 0, s.comp_s>>>(
                s.qsa_split_acc, s.qsa_split_m, s.qsa_split_l, s.qsa_gate,
                s.attn_out_qs, s.attn_out_d);
            k_qsa_idx_commit_kpool<<<1, 128, 0, s.comp_s>>>(
                s.b_idx_k_save[0], s.idx_k_tail[qi], s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                s.d_page_table, &s.d_pkt->params.pos, 0, 1);

            k_gemv_q8_dp4a<4, 2048><<<2048 / 4, 128, 0, s.comp_s>>>(
                lw.attn_output_local, s.attn_out_qs, s.attn_out_d, s.attn_partial, 2048);
        }

        k_phb_allreduce_hc_combine_f32<<<1, 256, 0, s.comp_s>>>(
            s.attn_partial, s.res_hc, s.hc_lo_inj + 256,
            lw.hc_ffn_norm, s.hc_xn, s.hc_xn_qs, s.hc_xn_d,
            reinterpret_cast<float*>(ar_.d_buf[r]), ar_.d_flags[r], ar_.d_step[r], r, Qwen4Config::kRmsEps);
        hc_norm_ready = true;

        launch_hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260, lw.hc_ffn_up_t, lw.hc_ffn_up_q6k);

        k_gemm_q8_router_zero_exact<1><<<256, 128, 0, s.comp_s>>>(
            lw.ffn_gate_inp_q8, s.cur_qs, s.cur_d, s.moe_logits, nullptr);
        k_moe_router_topk8_warp<<<1, 32, 0, s.comp_s>>>(
            s.moe_logits, s.moe_local_e, s.moe_local_w, s.moe_n_local,
            gm.exp_base, gm.exp_count, gm.exp_own_base, gm.exp_own_count);

        if (model_->is_q4_moe) {
            k_moe_gate_up_quant_iq4_xs_prmt_t1<<<dim3(16, 8), 256, 0, s.comp_s>>>(
                lw.ffn_gate_up_exps_iq4, s.cur_qs, s.cur_d, s.moe_local_e, s.moe_n_local,
                s.moe_hid_qs, s.moe_hid_d, s.moe_hid_s);
            k_moe_down_reduce_q4_k_hw16_t1<<<2048 / 16, 256, 0, s.comp_s>>>(
                lw.ffn_down_exps_q4k, s.moe_hid_qs, s.moe_hid_d, s.moe_hid_s,
                s.moe_local_e, s.moe_local_w, s.moe_n_local, s.moe_partial_f);
        } else {
            k_moe_ep2_gate_up_silu_f32_dp4a<<<dim3(512 / 16, 8), 128, 0, s.comp_s>>>(
                lw.ffn_gate_up_exps_local, s.cur_qs, s.cur_d, s.moe_local_e, s.moe_n_local, s.moe_hid_f32);
            k_quant_moe_hid_to_q8<<<8, 128, 0, s.comp_s>>>(
                s.moe_hid_f32, s.moe_n_local, s.moe_hid_qs, s.moe_hid_d);
            k_moe_ep2_down_dp4a<<<2048 / 4, 128, 0, s.comp_s>>>(
                lw.ffn_down_exps_local, s.moe_hid_qs, s.moe_hid_d,
                s.moe_local_e, s.moe_local_w, s.moe_n_local, s.moe_partial_f);
        }

        Q4_CUDA_CHECK(cudaEventRecord(s.ev_fork, s.comp_s));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.copy_s, s.ev_fork, 0));
        k_phb_push_f32<<<1, 256, 0, s.copy_s>>>(
            s.moe_partial_f, reinterpret_cast<float*>(ar_.d_buf[r]), ar_.d_flags[r], ar_.d_step[r], r, Qwen4Config::kEmbd);

        k_shexp_gu_f32_exact<1><<<128, 128, 0, s.comp_s>>>(
            lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, s.cur,
            s.cur_qs, s.cur_d, s.shexp_mid_f32, s.shexp_gate_s);
        k_shexp_down_direct_f32_exact<1><<<256, 128, 0, s.comp_s>>>(
            lw.ffn_down_shexp, s.shexp_mid_f32, s.shexp_gate_s, s.shexp_out_f);

        Q4_CUDA_CHECK(cudaEventRecord(s.ev_push, s.copy_s));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.comp_s, s.ev_push, 0));

        const float* next_norm = nullptr;
        if (lw.cvec_dir == nullptr) {
            if (il >= 1 && il < Qwen4Config::kLayers - 1) {
                next_norm = gm.layers[il + 1].hc_attn_norm;
            } else if (il == Qwen4Config::kLayers - 1 && include_lm_head) {
                next_norm = gm.out_hc_norm;
            }
        }

        k_phb_wait_add_shared_hc_combine_f32<<<1, 256, 0, s.comp_s>>>(
            s.moe_partial_f, s.shexp_out_f, s.res_hc, s.hc_lo_inj + 256,
            next_norm, s.hc_xn, s.hc_xn_qs, s.hc_xn_d,
            reinterpret_cast<const float*>(ar_.d_buf[r]), ar_.d_flags[r], ar_.d_step[r], r, Qwen4Config::kRmsEps);
        hc_norm_ready = (next_norm != nullptr);

        if (lw.cvec_dir != nullptr) {
            k_apply_cvec_project_4x2048<<<4, 256, 0, s.comp_s>>>(s.res_hc, lw.cvec_dir, model_->cvec_scale);
            hc_norm_ready = false;
        }
    }

    if (include_lm_head) {
        const int lm_rows = gm.lm_rows;
        const int lm_blocks = (lm_rows + 7) / 8;
        launch_hc_mix(gm.out_hc_norm, gm.out_hc_down, 256, gm.out_hc_up_t, gm.out_hc_up_q6k);
        if (model_->is_q6k_lm) {
            k_lmhead_q6_k_argmax_exact<1, true><<<lm_blocks, 256, 0, s.comp_s>>>(
                gm.lm_head_q6k, s.cur_qs, s.cur_d,
                s.lm_logits, s.lm_blk_val, s.lm_blk_idx, lm_rows, gm.lm_row_offset);
        } else {
            k_lmhead_q8_dp4a_logits_argmax<8><<<lm_blocks, 256, 0, s.comp_s>>>(
                gm.lm_head_local, s.cur_qs, s.cur_d,
                s.lm_logits, s.lm_blk_val, s.lm_blk_idx, lm_rows, gm.lm_row_offset);
        }
        k_reduce_argmax_stage2<<<1, 256, 0, s.comp_s>>>(
            s.lm_blk_val, s.lm_blk_idx, lm_blocks, s.lm_best_val, s.lm_best_idx);
        Q4_CUDA_CHECK(cudaMemcpyAsync(&h_best_val_[r], s.lm_best_val, sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
        Q4_CUDA_CHECK(cudaMemcpyAsync(&h_best_idx_[r], s.lm_best_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));
    }
}

void Qwen4Engine::capture_graphs() {
    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(r));

        auto capture_one = [&](bool include_lm_head, cudaGraphExec_t& exec_out) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s.comp_s, cudaStreamCaptureModeRelaxed));
            record_step_rank(r, include_lm_head);
            Q4_CUDA_CHECK(cudaStreamEndCapture(s.comp_s, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&exec_out, graph, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(graph));
        };

        capture_one(false, s.graph_prefill);
        capture_one(true,  s.graph_decode);

        // Capture T=2..8 (greedy + 100%-graphed stochastic verify) & T=16 verify graphs!
        auto capture_verify = [&](int Tv, cudaGraphExec_t& exec_out, bool stoch_graph = false) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s.comp_s, cudaStreamCaptureModeRelaxed));
            record_batch_rank(r, Tv, /*commit_immediately=*/false, /*compute_logits=*/true,
                              /*need_sampling_stats=*/stoch_graph, nullptr, 1.0f, /*capture_taps=*/true,
                              /*force_write_logits=*/stoch_graph);
            Q4_CUDA_CHECK(cudaStreamEndCapture(s.comp_s, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&exec_out, graph, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(graph));
            Q4_CUDA_CHECK(cudaGraphUpload(exec_out, s.comp_s));
        };
        for (int tv = 2; tv <= 8; ++tv) {
            capture_verify(tv, s.graph_verify[tv],       false);
            capture_verify(tv, s.graph_verify_stoch[tv], true);
        }
        capture_verify(16, s.graph_verify16, false);

        // Capture T=256 Tensor-Core prefill chunk graph (1 launch per 256 tokens -> zero pushbuffer deadlock!)
        {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s.comp_s, cudaStreamCaptureModeRelaxed));
            record_batch_rank(r, kMaxPrefillT, /*commit_immediately=*/true, /*compute_logits=*/false,
                              /*need_sampling_stats=*/false, nullptr, 1.0f, /*capture_taps=*/false);
            Q4_CUDA_CHECK(cudaStreamEndCapture(s.comp_s, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&s.graph_prefill256, graph, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(graph));
            Q4_CUDA_CHECK(cudaGraphUpload(s.graph_prefill256, s.comp_s));
        }

        // Capture per-GPU copy_s state-commit graphs for n_commit = 1..8 (1 launch instead of 71 -> 0.01 ms CPU!)
        for (int nc = 1; nc <= 8; ++nc) {
            cudaGraph_t cg = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s.copy_s, cudaStreamCaptureModeRelaxed));
            k_ple_commit_hist<<<32, 256, 0, s.copy_s>>>(s.b_ple_normed, s.ple_hist, s.d_bpkt, 0, nc);
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (!Qwen4Config::is_qsa(il)) {
                    const int gi = Qwen4Config::gdn_idx(il);
                    const auto& lw = model_->gpu[r].layers[il];
                    k_gdn_commit_conv_hist_tp2<<<16, 256, 0, s.copy_s>>>(s.b_gdn_in_out[gi], s.gdn_conv_hist[gi], nc);
                    k_gdn_recurrent_batch_tp2<<<dim3(16, 16), dim3(32, 8), 0, s.copy_s>>>(
                        s.b_gdn_qkv_out[gi], s.b_gdn_in_out[gi], lw.ssm_a_local, lw.ssm_dt_local,
                        s.gdn_ssm_state[gi], nullptr, nc, /*write_state=*/true);
                } else if (max_seq_ > 2048) {
                    const int qi = Qwen4Config::qsa_idx(il);
                    k_qsa_idx_commit_kpool<<<1, 128, 0, s.copy_s>>>(
                        s.b_idx_k_save[qi], s.idx_k_tail[qi], s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                        s.d_page_table, &s.d_bpkt->pos, 0, nc);
                }
            }
            Q4_CUDA_CHECK(cudaStreamEndCapture(s.copy_s, &cg));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&s.graph_commit[nc - 1], cg, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(cg));
            Q4_CUDA_CHECK(cudaGraphUpload(s.graph_commit[nc - 1], s.copy_s));
        }

        Q4_CUDA_CHECK(cudaGraphUpload(s.graph_prefill, s.comp_s));
        Q4_CUDA_CHECK(cudaGraphUpload(s.graph_decode,  s.comp_s));
        Q4_CUDA_CHECK(cudaStreamSynchronize(s.comp_s));
        Q4_CUDA_CHECK(cudaStreamSynchronize(s.copy_s));
    }
    std::printf("[silex] Captured per-GPU CUDA Graphs (T=1 + T=2..8/16 verify + T=256 TC prefill + commit[1..8], 40L)\n");
}

StepResult Qwen4Engine::step_token(int32_t token_id, bool compute_logits, float* out_logits_full) {
    const int cur_pos = pos_;
    const int32_t prev1 = (cur_pos >= 1) ? history_[cur_pos - 1] : -1;
    const int32_t prev2 = (cur_pos >= 2) ? history_[cur_pos - 2] : -1;
    history_.push_back(token_id);

    if (commit_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(st_[r].comp_s, st_[r].ev_commit, 0));
        }
        commit_pending_ = false;
    }
    if (h2d_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaEventSynchronize(st_[r].ev_h2d));
        }
        h2d_pending_ = false;
    }

    h_pkt_->params.pos = cur_pos;
    h_pkt_->params.seq_len = cur_pos + 1;
    model_->lookup_token_embd(token_id, h_pkt_->emb);
    model_->lookup_ple_embd(token_id, prev1, prev2, h_pkt_->ple);

    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_pkt, h_pkt_, sizeof(StepInputPacket), cudaMemcpyHostToDevice, s.comp_s));
        Q4_CUDA_CHECK(cudaEventRecord(s.ev_h2d, s.comp_s));

        if (use_graphs_) {
            Q4_CUDA_CHECK(cudaGraphLaunch(compute_logits ? s.graph_decode : s.graph_prefill, s.comp_s));
        } else {
            record_step_rank(r, compute_logits);
        }
    }
    h2d_pending_ = true;

    StepResult res;
    if (compute_logits) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].comp_s));
            if (out_logits_full != nullptr) {
                const auto& gm = model_->gpu[r];
                Q4_CUDA_CHECK(cudaMemcpy(out_logits_full + gm.lm_row_offset, st_[r].lm_logits,
                                         size_t(gm.lm_rows) * sizeof(float), cudaMemcpyDeviceToHost));
            }
        }
        h2d_pending_ = false;
        if (h_best_val_[0] >= h_best_val_[1]) {
            res.next_token = h_best_idx_[0];
            res.max_logit = h_best_val_[0];
        } else {
            res.next_token = h_best_idx_[1];
            res.max_logit = h_best_val_[1];
        }
    }

    pos_++;
    return res;
}

// =============================================================================
// Batched T=1..64 Forward Pass (Prefill & Speculative Verify with Exact Rollback!)
// =============================================================================

void Qwen4Engine::record_batch_rank(
    int r,
    int T,
    bool commit_immediately,
    bool compute_logits,
    bool need_sampling_stats,
    const int32_t* draft_ids_for_stats,
    float inv_temp,
    bool capture_taps,
    bool force_write_logits
) {
    auto& s = st_[r];
    const auto& gm = model_->gpu[r];
    const int ny = (T + 7) / 8;
    const int max_u = std::min(gm.exp_count, T * 8);
    const bool use_tc = (T >= 128); // SM86 INT8 Tensor Core mma.m16n8k32 for prefill chunks (T=256); dp4a for T<=64 verify!
    const bool is_exact_tb = (T >= 2 && T <= 8);

    auto dispatch_tb = [&](int t_val, auto&& fn) -> bool {
        switch (t_val) {
            case 2: fn(std::integral_constant<int, 2>{}); return true;
            case 3: fn(std::integral_constant<int, 3>{}); return true;
            case 4: fn(std::integral_constant<int, 4>{}); return true;
            case 5: fn(std::integral_constant<int, 5>{}); return true;
            case 6: fn(std::integral_constant<int, 6>{}); return true;
            case 7: fn(std::integral_constant<int, 7>{}); return true;
            case 8: fn(std::integral_constant<int, 8>{}); return true;
            default: return false;
        }
    };

    auto launch_q8_proj = [&](auto K_tag, MatQ8_0 W, const int8_t* xqs, const float* xd, float* y, int N) {
        constexpr int K = decltype(K_tag)::value;
        if (use_tc) {
            k_gemm_q8_tc_m16n8k32<K><<<dim3((N + 63) / 64, (T + 63) / 64), 128, 0, s.comp_s>>>(W, xqs, xd, y, N, T);
        } else if (!dispatch_tb(T, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_gemm_q8_dp4a_exact<8, K, TB><<<(N + 7) / 8, 256, 0, s.comp_s>>>(W, xqs, xd, y, N);
        })) {
            k_gemm_q8_dp4a_t8<4, K><<<dim3((N + 3) / 4, ny), 128, 0, s.comp_s>>>(W, xqs, xd, y, N, T);
        }
    };

    k_init_batch_input<<<dim3(16, T), 128, 0, s.comp_s>>>(s.d_bpkt, s.b_res_hc, s.b_ple_emb_qs, s.b_ple_emb_d);

    const int ep_g1_wt = []() {
        const char* e = std::getenv("SILEX_EP_G1_WT");
        return (e && *e) ? std::atoi(e) : 108; // 300W GPU0 vs 260W GPU1 speed ratio
    }();

    bool hc_norm_ready = false;
    auto launch_hc_mix_batch = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                                   MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k,
                                   const float* res_in, int T_cur,
                                   float* tap_dst = nullptr, int tap_idx = 0) {
        const int ny_c = (T_cur + 7) / 8;
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_batch<<<dim3(4, T_cur), 256, 0, s.comp_s>>>(
                res_in, w_norm, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        if (T_cur >= 32) {
            k_gemm_q8_tc_m16n8k32<8192><<<dim3((down_rows + 63) / 64, (T_cur + 63) / 64), 128, 0, s.comp_s>>>(
                w_down_inj, s.b_hc_xn_qs, s.b_hc_xn_d, s.b_hc_lo_inj, down_rows, T_cur);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (T_cur + 3) / 4), 256, 0, s.comp_s>>>(
                    w_up_q6k, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, T_cur,
                    tap_dst, tap_idx);
            } else {
                k_hc_up_mix_quant_batch_dp4a<<<dim3(64, ny_c), 256, 0, s.comp_s>>>(
                    w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, T_cur);
                if (tap_dst != nullptr) {
                    k_copy_tap_cur_batch<<<dim3(2048 / 256, T_cur), 256, 0, s.comp_s>>>(s.b_cur, tap_dst, tap_idx);
                }
            }
        } else if (dispatch_tb(T_cur, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_hc_down_batch_splitk8_exact<TB><<<down_rows, 256, 0, s.comp_s>>>(
                w_down_inj, s.b_hc_xn_qs, s.b_hc_xn_d, s.b_hc_lo_inj, down_rows);
            if (w_up_q6k.qs != nullptr) {
                // Single-pass 512-thread 1x-weight-read Q6_K HC_Up across ALL TB=2..8!
                k_hc_up_mix_quant_q6k_ts<TB><<<dim3(64, 1), 512, 0, s.comp_s>>>(
                    w_up_q6k, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, TB,
                    tap_dst, tap_idx);
            } else {
                if constexpr (TB <= 4) {
                    k_hc_up_mix_quant_ts<TB><<<64, 256, 0, s.comp_s>>>(
                        w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d);
                } else if constexpr (TB == 6) {
                    k_hc_up_mix_quant_ts<3><<<dim3(64, 2), 256, 0, s.comp_s>>>(
                        w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d);
                } else if constexpr (TB == 8) {
                    k_hc_up_mix_quant_ts<4><<<dim3(64, 2), 256, 0, s.comp_s>>>(
                        w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d);
                } else {
                    k_hc_up_mix_quant_batch_dp4a<<<dim3(64, 1), 256, 0, s.comp_s>>>(
                        w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, TB);
                }
                if (tap_dst != nullptr) {
                    k_copy_tap_cur_batch<<<dim3(2048 / 256, TB), 256, 0, s.comp_s>>>(s.b_cur, tap_dst, tap_idx);
                }
            }
        })) {
            // handled
        } else {
            k_hc_down_batch_splitk4_t8<<<dim3(down_rows, ny_c), 128, 0, s.comp_s>>>(
                w_down_inj, s.b_hc_xn_qs, s.b_hc_xn_d, s.b_hc_lo_inj, down_rows, T_cur);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (T_cur + 3) / 4), 256, 0, s.comp_s>>>(
                    w_up_q6k, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, T_cur,
                    tap_dst, tap_idx);
            } else {
                k_hc_up_mix_quant_batch_dp4a<<<dim3(64, ny_c), 256, 0, s.comp_s>>>(
                    w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, T_cur);
                if (tap_dst != nullptr) {
                    k_copy_tap_cur_batch<<<dim3(2048 / 256, T_cur), 256, 0, s.comp_s>>>(s.b_cur, tap_dst, tap_idx);
                }
            }
        }
    };

    const bool do_loop = (loop_passes_ >= 2 && loop_.is_loaded());

    auto run_one_layer = [&](int il, int loop_stage) {
        // loop_stage: 0 = standard T=1, 1 = Loop Pass 1 (12..27), 2 = Loop Pass 2 (12..27), 3 = Loop Coda (28..39)
        const auto& lw = gm.layers[il];
        const bool commit_state_now = commit_immediately && (loop_stage != 1);

        if (loop_stage == 2) {
            hc_norm_ready = false;
            loop_.apply_mixer(r, s.b_res_hc, il, T, s.comp_s);
        }

        if (il == Qwen4Config::kPleLayer && loop_stage == 0) {
            hc_norm_ready = false;
            MatQ8_0 w_pk = lw.ple_key_val;
            MatQ8_0 w_pv;
            w_pv.qs = lw.ple_key_val.qs + 8192ULL * 2048;
            w_pv.d  = lw.ple_key_val.d  + 8192ULL * 64;
            float* d_pk = s.b_ple_kv_out;
            float* d_pv = s.b_ple_kv_out + size_t(kMaxPrefillT) * 8192;
            launch_q8_proj(std::integral_constant<int, 2048>{}, w_pk, s.b_ple_emb_qs, s.b_ple_emb_d, d_pk, 8192);
            launch_q8_proj(std::integral_constant<int, 2048>{}, w_pv, s.b_ple_emb_qs, s.b_ple_emb_d, d_pv, 2048);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, s.comp_s>>>(
                d_pk, lw.ple_norm_key, s.b_ple_kn, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, s.comp_s>>>(
                s.b_res_hc, lw.ple_norm_query, s.b_ple_qn, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_gate_value_batch<<<dim3(4, T), 256, 0, s.comp_s>>>(
                s.b_ple_kn, s.b_ple_qn, d_pv, s.b_ple_gated);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, s.comp_s>>>(
                s.b_ple_gated, lw.ple_norm_conv, s.b_ple_normed, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add_batch<<<dim3(32, T), 256, 0, s.comp_s>>>(
                s.b_res_hc, s.b_ple_gated, s.b_ple_normed, s.ple_hist, lw.ple_conv1d, s.d_bpkt);
            if (commit_immediately) {
                k_ple_commit_hist<<<32, 256, 0, s.comp_s>>>(s.b_ple_normed, s.ple_hist, s.d_bpkt, 0, T);
            }
        }

        // Attention / GDN HC pre-mix (fuses DFlash2 tap capture at layers {20, 24, 28, 32, 36} for native Q6_K!)
        {
            int ti = (capture_taps && r == 0 && loop_stage != 1) ? tap_index_for_layer(il) : -1;
            launch_hc_mix_batch(lw.hc_attn_norm, lw.hc_attn_down_inj, 260,
                                lw.hc_attn_up_t, lw.hc_attn_up_q6k, s.b_res_hc, T,
                                (ti >= 0) ? d_taps_gpu0_ : nullptr, (ti >= 0) ? ti : 0);
        }

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            float* gdn_in  = commit_immediately ? s.b_gdn_in_out[0]  : s.b_gdn_in_out[gi];
            float* gdn_qkv = commit_immediately ? s.b_gdn_qkv_out[0] : s.b_gdn_qkv_out[gi];
            launch_q8_proj(std::integral_constant<int, 2048>{}, lw.gdn_in_proj,
                           s.b_cur_qs, s.b_cur_d, gdn_in, Qwen4Config::kGdnLocalInProj);
            k_gdn_conv1d_silu_l2_batch_tp2<<<dim3(32, T), 128, 0, s.comp_s>>>(
                gdn_in, s.gdn_conv_hist[gi], lw.ssm_conv1d_local, gdn_qkv, Qwen4Config::kRmsEps);
            k_gdn_recurrent_batch_tp2<<<dim3(16, 16), dim3(32, 8), 0, s.comp_s>>>(
                gdn_qkv, gdn_in, lw.ssm_a_local, lw.ssm_dt_local,
                s.gdn_ssm_state[gi], s.b_gdn_rec_out, T, commit_state_now);
            if (commit_state_now) {
                k_gdn_commit_conv_hist_tp2<<<16, 256, 0, s.comp_s>>>(gdn_in, s.gdn_conv_hist[gi], T);
            }
            k_gdn_norm_gated_sigmoid_quant_batch_tp2<<<dim3(16, T), 128, 0, s.comp_s>>>(
                s.b_gdn_rec_out, lw.ssm_norm, gdn_in, s.b_attn_out_qs, s.b_attn_out_d, Qwen4Config::kRmsEps);
            launch_q8_proj(std::integral_constant<int, 2048>{}, lw.ssm_out_local,
                           s.b_attn_out_qs, s.b_attn_out_d, s.b_attn_partial, 2048);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            float* idx_k_buf = commit_immediately ? s.b_idx_k_save[0] : s.b_idx_k_save[qi];
            if (max_seq_ > 2048 && T <= 8) {
                // Fused QSA QKV[4608] + Indexer QK[640] = 1 GEMM + 1 Prep kernel (-20 launches across 10L!)
                launch_q8_proj(std::integral_constant<int, 2048>{}, lw.qsa_qkv_idx_proj,
                               s.b_cur_qs, s.b_cur_d, s.b_qsa_qkv_out, Qwen4Config::kQsaLocalQKVIdx);
                k_qsa_prep_fused_batch<<<dim3(14, T), 256, 0, s.comp_s>>>(
                    s.b_qsa_qkv_out, lw.attn_q_norm, lw.attn_k_norm, lw.idx_q_norm, lw.idx_k_norm,
                    s.b_qsa_q, s.b_qsa_gate, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                    s.b_idx_q_qs, s.b_idx_q_d, idx_k_buf, s.d_page_table, s.d_bpkt,
                    Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                k_qsa_idx_score_blocks<<<dim3((s.max_idx_blocks + 255) / 256, 1), 256, 0, s.comp_s>>>(
                    s.b_idx_q_qs, s.b_idx_q_d, s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                    s.d_page_table, &s.d_bpkt->pos, s.b_idx_scores, s.max_idx_blocks, T, 0);
                k_qsa_idx_select_top512<<<T, 512, 0, s.comp_s>>>(
                    s.b_idx_scores, &s.d_bpkt->pos, s.b_idx_sel_blocks, s.max_idx_blocks, 0);
            } else {
                launch_q8_proj(std::integral_constant<int, 2048>{}, lw.qsa_qkv_proj,
                               s.b_cur_qs, s.b_cur_d, s.b_qsa_qkv_out, Qwen4Config::kQsaLocalQKV);
                k_qsa_prep_qk_rope_paged_int8_batch<<<dim3(9, T), 256, 0, s.comp_s>>>(
                    s.b_qsa_qkv_out, lw.attn_q_norm, lw.attn_k_norm,
                    s.b_qsa_q, s.b_qsa_gate, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                    s.d_page_table, s.d_bpkt, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);

                if (max_seq_ > 2048) {
                    launch_q8_proj(std::integral_constant<int, 2048>{}, lw.idx_qk_proj,
                                   s.b_cur_qs, s.b_cur_d, s.b_idx_qk_out, Qwen4Config::kQsaIdxQK);
                    k_qsa_idx_prep_qk_batch<<<dim3(5, T), 128, 0, s.comp_s>>>(
                        s.b_idx_qk_out, lw.idx_q_norm, lw.idx_k_norm, s.b_idx_q_qs, s.b_idx_q_d,
                        idx_k_buf, &s.d_bpkt->pos, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                    for (int qoff = 0; qoff < T; qoff += 64) {
                        int nq = std::min(64, T - qoff);
                        k_qsa_idx_score_blocks<<<dim3((s.max_idx_blocks + 255) / 256, (nq + 7) / 8), 256, 0, s.comp_s>>>(
                            s.b_idx_q_qs + size_t(qoff) * 512, s.b_idx_q_d + size_t(qoff) * 16,
                            s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi], s.d_page_table, &s.d_bpkt->pos,
                            s.b_idx_scores, s.max_idx_blocks, nq, qoff);
                        k_qsa_idx_select_top512<<<nq, 512, 0, s.comp_s>>>(
                            s.b_idx_scores, &s.d_bpkt->pos, s.b_idx_sel_blocks + size_t(qoff) * kIdxTopBlocks,
                            s.max_idx_blocks, qoff);
                    }
                }
            }

            if (T >= 4) {
                // Split-K=16 for T>=4 (64..128 CTAs fills 82 SMs, HALVES split_acc traffic & reduce iterations!)
                k_qsa_flash_paged_int8_splitk_batch<16><<<dim3(T, 16), 256, 0, s.comp_s>>>(
                    s.b_qsa_q, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                    s.d_page_table, s.b_idx_sel_blocks,
                    s.b_qsa_split_acc, s.b_qsa_split_m, s.b_qsa_split_l, s.d_bpkt);
                k_qsa_flash_reduce_gated_quant_batch_tp2<16><<<dim3(8, T), 256, 0, s.comp_s>>>(
                    s.b_qsa_split_acc, s.b_qsa_split_m, s.b_qsa_split_l, s.b_qsa_gate,
                    s.b_attn_out_qs, s.b_attn_out_d);
            } else {
                k_qsa_flash_paged_int8_splitk_batch<kQsaSplitK><<<dim3(T, kQsaSplitK), 256, 0, s.comp_s>>>(
                    s.b_qsa_q, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                    s.d_page_table, s.b_idx_sel_blocks,
                    s.b_qsa_split_acc, s.b_qsa_split_m, s.b_qsa_split_l, s.d_bpkt);
                k_qsa_flash_reduce_gated_quant_batch_tp2<kQsaSplitK><<<dim3(8, T), 256, 0, s.comp_s>>>(
                    s.b_qsa_split_acc, s.b_qsa_split_m, s.b_qsa_split_l, s.b_qsa_gate,
                    s.b_attn_out_qs, s.b_attn_out_d);
            }
            if (commit_state_now && max_seq_ > 2048) {
                k_qsa_idx_commit_kpool<<<1, 128, 0, s.comp_s>>>(
                    idx_k_buf, s.idx_k_tail[qi], s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                    s.d_page_table, &s.d_bpkt->pos, 0, T);
            }
            launch_q8_proj(std::integral_constant<int, 2048>{}, lw.attn_output_local,
                           s.b_attn_out_qs, s.b_attn_out_d, s.b_attn_partial, 2048);
        }

        // Optional Looped T=2 attention residual LoRA (applied on rank 0 only so AllReduce adds it ONCE!)
        if (loop_stage != 0 && r == 0) {
            const auto& lr = loop_.rank(0);
            if (loop_stage == 1) {
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.core_p1_attn[il - LoopAdapter::kCoreStart], T, 1.0f, s.comp_s);
            } else if (loop_stage == 2) {
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.core_p2_attn[il - LoopAdapter::kCoreStart], T, 1.0f, s.comp_s);
            } else if (loop_stage == 3) {
                int ci = il - LoopAdapter::kCodaStart;
                float om = lr.cd_omega[ci];
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.coda_compact_attn[ci], T, 1.0f - om, s.comp_s);
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.coda_univ_attn[ci],    T, om,        s.comp_s);
            }
        }

        // Batched TP=2 Attention PHB AllReduce -> FFN HC pre-mix!
        if (T <= 8) {
            k_phb_push_and_wait_reduce_f16<<<1, 512, 0, s.comp_s>>>(
                s.b_attn_partial, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, T);
            k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256, 0, s.comp_s>>>(
                s.b_attn_partial, nullptr, s.b_res_hc, s.b_hc_lo_inj,
                nullptr, 0.0f, lw.hc_ffn_norm, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
        } else {
            k_phb_stage_multi_f16<<<T, 256, 0, s.comp_s>>>(s.b_attn_partial, ar_.d_buf[r], ar_.d_step[r], r);
            k_phb_doorbell_signal<<<1, 1, 0, s.comp_s>>>(ar_.d_flags[r], ar_.d_step[r], r, true);
            k_hc_combine_and_norm_tok_f16<<<T, 256, 0, s.comp_s>>>(
                s.b_attn_partial, nullptr, s.b_res_hc, s.b_hc_lo_inj, ar_.d_buf[r], ar_.d_step[r], r,
                nullptr, 0.0f, lw.hc_ffn_norm, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = true;
        launch_hc_mix_batch(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260,
                            lw.hc_ffn_up_t, lw.hc_ffn_up_q6k, s.b_res_hc, T);

        // Batched MoE Router (Q8_0 dp4a + parallel zero of moe_out!) + Dynamic EP=2 Grouping!
        const bool use_q4_atomic = model_->is_q4_moe && (T >= 2 && T <= 8);
        float* q4_pw  = use_q4_atomic ? s.b_moe_pair_hid : nullptr;
        float* q4_zmo = use_q4_atomic ? s.b_moe_partial_f : nullptr;
        if (!dispatch_tb(T, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_gemm_q8_router_zero_exact<TB><<<256, 128, 0, s.comp_s>>>(
                lw.ffn_gate_inp_q8, s.b_cur_qs, s.b_cur_d, s.b_moe_logits, q4_zmo);
            k_moe_topk8_and_group_t8<<<1, 256, 0, s.comp_s>>>(
                s.b_moe_logits, TB, gm.exp_base, gm.exp_count,
                s.b_moe_local_e, s.b_moe_local_w, s.b_moe_n_local,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok, s.b_moe_slot2pair,
                q4_pw, nullptr, r, gm.ep_sh_lo, gm.ep_sh_hi, ep_g1_wt);
        })) {
            k_gemm_f32_router_batch<<<dim3(256, ny), 128, 0, s.comp_s>>>(lw.ffn_gate_inp, s.b_cur, s.b_moe_logits, T);
            k_moe_router_topk8_batch<<<T, 32, 0, s.comp_s>>>(
                s.b_moe_logits, s.b_moe_local_e, s.b_moe_local_w, s.b_moe_n_local,
                gm.exp_base, gm.exp_count, gm.exp_own_base, gm.exp_own_count);
            k_moe_group_experts_batch<<<1, 256, 0, s.comp_s>>>(
                s.b_moe_local_e, s.b_moe_n_local, T, gm.exp_count,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok, s.b_moe_slot2pair);
        }

        if (model_->is_q4_moe) {
            static const bool use_moe_hw16 = []() {
                const char* e = std::getenv("SILEX_MOE_HW16");
                return (e && *e) ? (std::atoi(e) != 0) : true;
            }();
            if (use_moe_hw16 && T <= 8) {
                k_moe_batch_gate_up_quant_iq4_xs_hw16<<<dim3(16, max_u), 512, 0, s.comp_s>>>(
                    lw.ffn_gate_up_exps_iq4, s.b_cur_qs, s.b_cur_d,
                    s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok,
                    s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s);
            } else {
                k_moe_batch_gate_up_quant_iq4_xs_prmt<<<dim3(16, max_u), 256, 0, s.comp_s>>>(
                    lw.ffn_gate_up_exps_iq4, s.b_cur_qs, s.b_cur_d,
                    s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok,
                    s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s);
            }
            if (use_q4_atomic) {
                k_moe_batch_down_q4_k_hw16_atomic<<<dim3(128, std::min(16, max_u)), 256, 0, s.comp_s>>>(
                    lw.ffn_down_exps_q4k, s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s,
                    s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq,
                    s.b_moe_pair_tok, q4_pw, s.b_moe_partial_f);
            } else {
                k_moe_batch_down_q4_k_hw16<<<dim3(128, max_u), 256, 0, s.comp_s>>>(
                    lw.ffn_down_exps_q4k, s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s,
                    s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_out);
                k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, s.comp_s>>>(
                    s.b_moe_pair_out, s.b_moe_slot2pair, s.b_moe_local_w, s.b_moe_n_local, s.b_moe_partial_f);
            }
        } else if (use_tc) {
            k_moe_prefill_tc_gate_up<<<dim3(512 / 32, max_u), 128, 0, s.comp_s>>>(
                lw.ffn_gate_up_exps_local, s.b_cur_qs, s.b_cur_d,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok, s.b_moe_pair_hid);
            k_quant_moe_pairs_to_q8<<<T * 8, 128, 0, s.comp_s>>>(
                s.b_moe_pair_hid, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_qs, s.b_moe_pair_d);
            k_moe_prefill_tc_down<<<dim3(2048 / 64, max_u), 128, 0, s.comp_s>>>(
                lw.ffn_down_exps_local, s.b_moe_pair_qs, s.b_moe_pair_d,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_out);
            k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, s.comp_s>>>(
                s.b_moe_pair_out, s.b_moe_slot2pair, s.b_moe_local_w, s.b_moe_n_local, s.b_moe_partial_f);
        } else {
            // Fused MoE Gate+Up+SiLU + Q8_1 Quant -> eliminates 40 k_quant_moe_pairs_to_q8 launches!
            k_moe_batch_gate_up_quant_dp4a<<<dim3(512 / 32, max_u), 256, 0, s.comp_s>>>(
                lw.ffn_gate_up_exps_local, s.b_cur_qs, s.b_cur_d,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok,
                s.b_moe_pair_qs, s.b_moe_pair_d);
            k_moe_batch_down_dp4a<<<dim3(2048 / 16, max_u), 128, 0, s.comp_s>>>(
                lw.ffn_down_exps_local, s.b_moe_pair_qs, s.b_moe_pair_d,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_out);
            k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, s.comp_s>>>(
                s.b_moe_pair_out, s.b_moe_slot2pair, s.b_moe_local_w, s.b_moe_n_local, s.b_moe_partial_f);
        }

        Q4_CUDA_CHECK(cudaEventRecord(s.ev_fork, s.comp_s));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.copy_s, s.ev_fork, 0));
        if (T <= 8) {
            k_phb_push_batch_f32<<<1, 512, 0, s.copy_s>>>(
                s.b_moe_partial_f, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, T);
        } else {
            k_phb_stage_multi_f16<<<T, 256, 0, s.copy_s>>>(s.b_moe_partial_f, ar_.d_buf[r], ar_.d_step[r], r);
            k_phb_doorbell_signal<<<1, 1, 0, s.copy_s>>>(ar_.d_flags[r], ar_.d_step[r], r, false);
        }

        if (use_tc) {
            k_gemm_q8_tc_m16n8k32<2048><<<dim3(1024 / 64, (T + 63) / 64), 128, 0, s.comp_s>>>(
                lw.ffn_gate_up_shexp, s.b_cur_qs, s.b_cur_d, s.b_qsa_qkv_out, 1024, T);
            k_shexp_silu_mul_quant_and_gate_tc<<<T, 512, 0, s.comp_s>>>(
                s.b_qsa_qkv_out, lw.ffn_gate_inp_shexp, s.b_cur, s.b_shexp_mid_qs, s.b_shexp_mid_d, s.b_shexp_gate_s);
            k_gemm_q8_tc_m16n8k32<512><<<dim3(2048 / 64, (T + 63) / 64), 128, 0, s.comp_s>>>(
                lw.ffn_down_shexp, s.b_shexp_mid_qs, s.b_shexp_mid_d, s.b_shexp_out_f, 2048, T);
            k_shexp_apply_scalar_gate<<<T, 256, 0, s.comp_s>>>(s.b_shexp_out_f, s.b_shexp_gate_s);
        } else {
            // 1x-W-Read 64x256 Shared Expert GU -> L2 mid_f32 (b_qsa_qkv_out) -> Direct F32 Down (-0.30 ms!)
            if (!dispatch_tb(T, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                k_shexp_gu_f32_exact<TB><<<128, 128, 0, s.comp_s>>>(
                    lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, s.b_cur, s.b_cur_qs, s.b_cur_d,
                    s.b_qsa_qkv_out, s.b_shexp_gate_s);
                k_shexp_down_direct_f32_exact<TB><<<256, 128, 0, s.comp_s>>>(
                    lw.ffn_down_shexp, s.b_qsa_qkv_out, s.b_shexp_gate_s, s.b_shexp_out_f);
            })) {
                k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, T), 256, 0, s.comp_s>>>(
                    lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, s.b_cur, s.b_cur_qs, s.b_cur_d,
                    s.b_shexp_mid_qs, s.b_shexp_mid_d, s.b_shexp_gate_s);
                k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, s.comp_s>>>(
                    lw.ffn_down_shexp, s.b_shexp_mid_qs, s.b_shexp_mid_d, s.b_shexp_gate_s, s.b_shexp_out_f, T);
            }
        }

        // Optional Looped T=2 MLP residual LoRA (applied into shared_out on BOTH GPUs identically!)
        if (loop_stage != 0) {
            const auto& lr = loop_.rank(r);
            if (loop_stage == 1) {
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.core_p1_mlp[il - LoopAdapter::kCoreStart], T, 1.0f, s.comp_s);
            } else if (loop_stage == 2) {
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.core_p2_mlp[il - LoopAdapter::kCoreStart], T, 1.0f, s.comp_s);
            } else if (loop_stage == 3) {
                int ci = il - LoopAdapter::kCodaStart;
                float om = lr.cd_omega[ci];
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.coda_compact_mlp[ci], T, 1.0f - om, s.comp_s);
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.coda_univ_mlp[ci],    T, om,        s.comp_s);
            }
        }

        Q4_CUDA_CHECK(cudaEventRecord(s.ev_push, s.copy_s));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.comp_s, s.ev_push, 0));
        // Fuse cvec + next layer's Attention HC norm (or L39 Output HC norm) into MoE combine!
        {
            const bool fuse_next_attn = (!do_loop && il >= 1 && il < Qwen4Config::kLayers - 1);
            const bool fuse_out_hc    = (!do_loop && il == Qwen4Config::kLayers - 1 &&
                                         compute_logits && !(commit_immediately && T > 1));
            const float* next_wn = fuse_next_attn ? gm.layers[il + 1].hc_attn_norm
                                 : (fuse_out_hc ? gm.out_hc_norm : nullptr);

            if (T <= 8) {
                k_phb_doorbell_wait_reduce_f16<<<1, 512, 0, s.comp_s>>>(
                    s.b_moe_partial_f, s.b_shexp_out_f, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, T);
                k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256, 0, s.comp_s>>>(
                    s.b_moe_partial_f, nullptr, s.b_res_hc, s.b_hc_lo_inj,
                    lw.cvec_dir, model_->cvec_scale, next_wn, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
            } else {
                k_phb_doorbell_wait_only<<<1, 1, 0, s.comp_s>>>(ar_.d_flags[r], ar_.d_step[r], r);
                k_hc_combine_and_norm_tok_f16<<<T, 256, 0, s.comp_s>>>(
                    s.b_moe_partial_f, s.b_shexp_out_f, s.b_res_hc, s.b_hc_lo_inj, ar_.d_buf[r], ar_.d_step[r], r,
                    lw.cvec_dir, model_->cvec_scale, next_wn, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
            }
            hc_norm_ready = (next_wn != nullptr);
        }
    };
    (void)is_exact_tb;

    if (!do_loop) {
        for (int il = 0; il < Qwen4Config::kLayers; ++il) run_one_layer(il, 0);
    } else {
        for (int il = 0; il < LoopAdapter::kCoreStart; ++il) run_one_layer(il, 0);
        for (int il = LoopAdapter::kCoreStart; il <= LoopAdapter::kCoreEnd; ++il) run_one_layer(il, 1);
        for (int il = LoopAdapter::kCoreStart; il <= LoopAdapter::kCoreEnd; ++il) run_one_layer(il, 2);
        for (int il = LoopAdapter::kCodaStart; il <= LoopAdapter::kCodaEnd; ++il) run_one_layer(il, 3);
    }

    if (compute_logits) {
        const int lm_rows = gm.lm_rows;
        const int lm_blocks = (lm_rows + 7) / 8;
        // During prefill (commit_immediately && T > 1), only compute lm_head for the final token (slot 0)!
        const bool last_only = (commit_immediately && T > 1);
        if (last_only) hc_norm_ready = false; // res_lm points to token T-1, not slot 0 of b_hc_xn!
        const int  T_lm      = last_only ? 1 : T;
        const int  ny_lm     = (T_lm + 7) / 8;
        const float* res_lm  = last_only ? (s.b_res_hc + size_t(T - 1) * 8192) : s.b_res_hc;

        const bool write_logits = need_sampling_stats || force_write_logits;
        launch_hc_mix_batch(gm.out_hc_norm, gm.out_hc_down, 256,
                            gm.out_hc_up_t, gm.out_hc_up_q6k, res_lm, T_lm);
        if (model_->is_q6k_lm) {
            if (!dispatch_tb(T_lm, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (write_logits) {
                    k_lmhead_q6_k_argmax_exact<TB, true><<<lm_blocks, 256, 0, s.comp_s>>>(
                        gm.lm_head_q6k, s.b_cur_qs, s.b_cur_d,
                        s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
                } else {
                    k_lmhead_q6_k_argmax_exact<TB, false><<<lm_blocks, 256, 0, s.comp_s>>>(
                        gm.lm_head_q6k, s.b_cur_qs, s.b_cur_d,
                        nullptr, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
                }
            })) {
                k_lmhead_q6_k_batch_argmax<<<dim3(lm_blocks, ny_lm), 256, 0, s.comp_s>>>(
                    gm.lm_head_q6k, s.b_cur_qs, s.b_cur_d,
                    s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset, T_lm);
            }
        } else {
            if (!dispatch_tb(T_lm, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (write_logits) {
                    k_lmhead_q8_dp4a_argmax_exact<TB, true><<<lm_blocks, 256, 0, s.comp_s>>>(
                        gm.lm_head_local, s.b_cur_qs, s.b_cur_d,
                        s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
                } else {
                    k_lmhead_q8_dp4a_argmax_exact<TB, false><<<lm_blocks, 256, 0, s.comp_s>>>(
                        gm.lm_head_local, s.b_cur_qs, s.b_cur_d,
                        nullptr, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
                }
            })) {
                k_lmhead_batch_dp4a_argmax<<<dim3(lm_blocks, ny_lm), 256, 0, s.comp_s>>>(
                    gm.lm_head_local, s.b_cur_qs, s.b_cur_d,
                    s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset, T_lm);
            }
        }
        if (!need_sampling_stats) {
            k_reduce_argmax_batch_stage2<<<T_lm, 256, 0, s.comp_s>>>(
                s.b_lm_blk_val, s.b_lm_blk_idx, lm_blocks, s.b_lm_best_val, s.b_lm_best_idx);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_b_best_v_[r], s.b_lm_best_val, T_lm * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_b_best_i_[r], s.b_lm_best_idx, T_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));
        } else {
            const int32_t* dev_draft_ids = nullptr;
            const float*   dev_inv_temps = nullptr;
            if (draft_ids_for_stats != nullptr) {
                std::memcpy(h_samp_ti_[r], draft_ids_for_stats, T_lm * sizeof(int32_t));
                Q4_CUDA_CHECK(cudaMemcpyAsync(s.b_draft_ids, h_samp_ti_[r], T_lm * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, s.comp_s));
                dev_draft_ids = s.b_draft_ids;
            } else if (force_write_logits && T_lm <= kMaxVerifyT) {
                // Inside CUDA Graph capture: read per-step draft_ids & inv_temps directly from d_bpkt!
                dev_draft_ids = s.d_bpkt->draft_ids;
                dev_inv_temps = s.d_bpkt->inv_temps;
            }
            launch_logits_stats_and_topk(
                s.comp_s, T_lm,
                s.b_lm_logits, dev_draft_ids,
                lm_rows, gm.lm_row_offset, inv_temp,
                s.b_samp_c_max, s.b_samp_c_se, s.b_samp_c_tv, s.b_samp_c_ti,
                s.b_samp_max, s.b_samp_se, s.b_samp_dlogit, s.b_samp_topk_v, s.b_samp_topk_i,
                dev_inv_temps);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_[r], s.b_samp_max, T_lm * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_[r],  s.b_samp_se,  T_lm * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_dl_[r],  s.b_samp_dlogit, T_lm * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_[r],  s.b_samp_topk_v, T_lm * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_[r],  s.b_samp_topk_i, T_lm * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));
        }
    }
}

void Qwen4Engine::run_batch_forward(
    const int32_t* tokens,
    int T,
    bool commit_immediately,
    bool compute_logits,
    bool need_sampling_stats,
    const int32_t* draft_ids_for_stats,
    float inv_temp,
    bool capture_taps,
    const float* img_embs,
    int n_img,
    int* img_cursor
) {
    if (commit_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(st_[r].comp_s, st_[r].ev_commit, 0));
        }
        commit_pending_ = false;
    }
    if (h2d_pending_) {
        for (int r = 0; r < 2; ++r) Q4_CUDA_CHECK(cudaEventSynchronize(st_[r].ev_h2d));
        h2d_pending_ = false;
    }

    const int pos0 = pos_;
    h_bpkt_->pos = pos0;
    h_bpkt_->T   = T;
    if (need_sampling_stats && T <= kMaxVerifyT) {
        for (int t = 0; t < T; ++t) {
            h_bpkt_->inv_temps[t] = inv_temp;
            h_bpkt_->draft_ids[t] = (draft_ids_for_stats != nullptr) ? draft_ids_for_stats[t] : -1;
        }
    }

    // 1. Host-side token embedding (+ CPU-encoded SVE1 vision substitution at <|image_pad|>=248056!) + PLE lookup
    constexpr int32_t kImagePadTok = 248056;
    for (int t = 0; t < T; ++t) {
        int32_t cur_tok = tokens[t];
        int32_t prev1 = (t >= 1) ? tokens[t - 1] : ((pos0 >= 1) ? history_[pos0 - 1] : -1);
        int32_t prev2 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? ((pos0 >= 1) ? history_[pos0 - 1] : -1)
                                                             : ((pos0 >= 2) ? history_[pos0 - 2] : -1));
        if (cur_tok == kImagePadTok && img_embs != nullptr && img_cursor != nullptr && *img_cursor < n_img) {
            std::memcpy(h_bpkt_->emb + size_t(t) * 2048, img_embs + size_t(*img_cursor) * 2048, 2048 * sizeof(float));
            (*img_cursor)++;
        } else {
            model_->lookup_token_embd(cur_tok, h_bpkt_->emb + size_t(t) * 2048);
        }
        model_->lookup_ple_embd(cur_tok, prev1, prev2, h_bpkt_->ple + size_t(t) * 2048);
    }

    const bool can_graph = use_graphs_ && (loop_passes_ <= 1 || !loop_.is_loaded()) &&
                           (st_[0].d_page_table == st_[0].slot_page_tbl[0]);
    const bool use_v_graph = (can_graph && !commit_immediately && compute_logits &&
                              ((T >= 2 && T <= 8) || T == 16));
    const bool use_p256_graph = (can_graph && commit_immediately && !compute_logits && !capture_taps &&
                                 T == kMaxPrefillT);

    // 2. Launch ALL 40 layers on GPU 0 and GPU 1!
    // For eager multi-layer batches, launch both ranks concurrently on 2 host threads so neither GPU
    // can ever fill CUDA's hardware pushbuffer waiting on the other GPU's PHB doorbell!
    auto launch_rank = [&](int r) {
        auto& s = st_[r];
        const auto& gm = model_->gpu[r];
        Q4_CUDA_CHECK(cudaSetDevice(r));
        if (commit_pending_) {
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.comp_s, s.ev_commit, 0));
        }

        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_bpkt, h_bpkt_, offsetof(BatchInputPacket, emb) + size_t(T) * 2048 * sizeof(float),
                                      cudaMemcpyHostToDevice, s.comp_s));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_bpkt->ple, h_bpkt_->ple, size_t(T) * 2048 * sizeof(float),
                                      cudaMemcpyHostToDevice, s.comp_s));

        if (use_p256_graph) {
            Q4_CUDA_CHECK(cudaGraphLaunch(s.graph_prefill256, s.comp_s));
        } else if (use_v_graph) {
            const bool graphed_stoch = (need_sampling_stats && T >= 2 && T <= 8);
            cudaGraphExec_t vg = (T >= 2 && T <= 8)
                               ? (need_sampling_stats ? s.graph_verify_stoch[T] : s.graph_verify[T])
                               : s.graph_verify16;
            Q4_CUDA_CHECK(cudaGraphLaunch(vg, s.comp_s));
            if (need_sampling_stats && !graphed_stoch) {
                if (draft_ids_for_stats != nullptr) {
                    std::memcpy(h_samp_ti_[r], draft_ids_for_stats, T * sizeof(int32_t));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(s.b_draft_ids, h_samp_ti_[r], T * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, s.comp_s));
                }
                launch_logits_stats_and_topk(
                    s.comp_s, T,
                    s.b_lm_logits, draft_ids_for_stats ? s.b_draft_ids : nullptr,
                    gm.lm_rows, gm.lm_row_offset, inv_temp,
                    s.b_samp_c_max, s.b_samp_c_se, s.b_samp_c_tv, s.b_samp_c_ti,
                    s.b_samp_max, s.b_samp_se, s.b_samp_dlogit, s.b_samp_topk_v, s.b_samp_topk_i);
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_[r], s.b_samp_max, T * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_[r],  s.b_samp_se,  T * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_dl_[r],  s.b_samp_dlogit, T * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_[r],  s.b_samp_topk_v, T * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_[r],  s.b_samp_topk_i, T * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));
            }
        } else {
            record_batch_rank(r, T, commit_immediately, compute_logits, need_sampling_stats,
                              draft_ids_for_stats, inv_temp, capture_taps);
        }
    };

    if (use_v_graph || use_p256_graph) {
        launch_rank(0);
        launch_rank(1);
    } else {
        std::thread th1([&] { launch_rank(1); });
        launch_rank(0);
        th1.join();
    }
    commit_pending_ = false;

    // 3. Synchronize both GPUs cleanly
    for (int r = 0; r < 2; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].comp_s));
    }

    if (commit_immediately) {
        if (capture_taps && dflash2_.is_loaded()) {
            dflash2_.append_context_taps(d_taps_gpu0_, pos0, T, st_[0].comp_s);
            Q4_CUDA_CHECK(cudaSetDevice(0));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[0].comp_s));
        }
        for (int t = 0; t < T; ++t) {
            history_.push_back(tokens[t]);
            suffix_.append(tokens[t]);
        }
        pos_ += T;
        pending_T_ = 0;
    } else {
        pending_pos0_ = pos0;
        pending_T_    = T;
        pending_has_taps_ = capture_taps;
        for (int t = 0; t < T; ++t) pending_tokens_[t] = tokens[t];
    }
}

StepResult Qwen4Engine::prefill_tokens(const int32_t* tokens, int n, bool compute_last_logits, float* out_logits_full) {
    return prefill_tokens_with_vision(tokens, n, nullptr, 0, compute_last_logits, out_logits_full);
}

StepResult Qwen4Engine::prefill_tokens_with_vision(
    const int32_t* tokens, int n, const float* img_embs, int n_img,
    bool compute_last_logits, float* out_logits_full
) {
    StepResult res;
    int img_cursor = 0;
    constexpr int kPrefillChunk = kMaxPrefillT; // T=256 SM86 INT8 Tensor-Core chunks!
    for (int off = 0; off < n; off += kPrefillChunk) {
        int nb = std::min(kPrefillChunk, n - off);
        bool is_last = (off + nb == n);
        bool need_lg = is_last && compute_last_logits;
        bool need_taps = dflash2_.is_loaded() && (off + nb > n - DFlash2Drafter::kWindow);
        run_batch_forward(tokens + off, nb, /*commit_immediately=*/true, need_lg,
                          /*need_sampling_stats=*/false, nullptr, 1.0f, need_taps,
                          img_embs, n_img, &img_cursor);
        if (need_lg) {
            // record_batch_rank writes last-token logits into slot 0 when commit_immediately && nb > 1 (or nb == 1)
            if (h_b_best_v_[0][0] >= h_b_best_v_[1][0]) {
                res.next_token = h_b_best_i_[0][0];
                res.max_logit  = h_b_best_v_[0][0];
            } else {
                res.next_token = h_b_best_i_[1][0];
                res.max_logit  = h_b_best_v_[1][0];
            }
            if (out_logits_full != nullptr) {
                for (int r = 0; r < 2; ++r) {
                    const auto& gm = model_->gpu[r];
                    Q4_CUDA_CHECK(cudaSetDevice(r));
                    Q4_CUDA_CHECK(cudaMemcpy(out_logits_full + gm.lm_row_offset,
                                             st_[r].b_lm_logits,
                                             size_t(gm.lm_rows) * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
        }
    }
    return res;
}

void Qwen4Engine::verify_batch_greedy(const int32_t* tokens, int T, int32_t* out_argmax_T, float* out_logits_last) {
    run_batch_forward(tokens, T, /*commit_immediately=*/false, /*compute_logits=*/true,
                      /*need_sampling_stats=*/false, nullptr, 1.0f, /*capture_taps=*/dflash2_.is_loaded());
    for (int t = 0; t < T; ++t) {
        out_argmax_T[t] = (h_b_best_v_[0][t] >= h_b_best_v_[1][t]) ? h_b_best_i_[0][t] : h_b_best_i_[1][t];
    }
    if (out_logits_last != nullptr) {
        for (int r = 0; r < 2; ++r) {
            const auto& gm = model_->gpu[r];
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaMemcpy(out_logits_last + gm.lm_row_offset,
                                     st_[r].b_lm_logits + size_t(T - 1) * gm.lm_rows,
                                     size_t(gm.lm_rows) * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
}

void Qwen4Engine::verify_batch_stochastic(
    const int32_t* tokens, int T, const int32_t* draft_ids_for_stats,
    float temperature, std::vector<ShardedPosDist>& out_dists,
    const SamplingParams* sp_cert
) {
    const float inv_t = 1.0f / std::max(temperature, 1e-5f);
    run_batch_forward(tokens, T, /*commit_immediately=*/false, /*compute_logits=*/true,
                      /*need_sampling_stats=*/true, draft_ids_for_stats, inv_t,
                      /*capture_taps=*/dflash2_.is_loaded());

    out_dists.resize(T);
    for (int t = 0; t < T; ++t) {
        auto& d = out_dists[t];
        float m0 = h_samp_max_[0][t], m1 = h_samp_max_[1][t];
        d.global_max = std::max(m0, m1);
        d.global_sum_exp = double(h_samp_se_[0][t]) * std::exp(double(m0 - d.global_max) * inv_t)
                         + double(h_samp_se_[1][t]) * std::exp(double(m1 - d.global_max) * inv_t);
        d.draft_logit = std::max(h_samp_dl_[0][t], h_samp_dl_[1][t]);
        // Both GPU0 and GPU1 top-K arrays are already sorted descending -> linear O(2K) merge!
        d.cands.resize(2 * kSampleTopK);
        const float*   v0 = h_samp_tv_[0] + t * kSampleTopK;
        const int32_t* i0 = h_samp_ti_[0] + t * kSampleTopK;
        const float*   v1 = h_samp_tv_[1] + t * kSampleTopK;
        const int32_t* i1 = h_samp_ti_[1] + t * kSampleTopK;
        int p0 = 0, p1 = 0, out_i = 0;
        while (p0 < kSampleTopK && p1 < kSampleTopK) {
            if (v0[p0] >= v1[p1]) { d.cands[out_i++] = {v0[p0], i0[p0]}; p0++; }
            else                  { d.cands[out_i++] = {v1[p1], i1[p1]}; p1++; }
        }
        while (p0 < kSampleTopK) { d.cands[out_i++] = {v0[p0], i0[p0]}; p0++; }
        while (p1 < kSampleTopK) { d.cands[out_i++] = {v1[p1], i1[p1]}; p1++; }

        // Exact mathematical fallback if shortlist cannot be certified against exact global_sum_exp
        // (guarantees 0.000 KL even on flat or adversarial stride-8192 distributions!).
        if (sp_cert != nullptr && !SpeculativeSampler::shortlist_is_certified(d, *sp_cert)) {
            std::vector<float> full_lg(Qwen4Config::kVocab);
            for (int r = 0; r < 2; ++r) {
                const auto& gm = model_->gpu[r];
                Q4_CUDA_CHECK(cudaSetDevice(r));
                Q4_CUDA_CHECK(cudaMemcpy(full_lg.data() + gm.lm_row_offset,
                                         st_[r].b_lm_logits + size_t(t) * gm.lm_rows,
                                         size_t(gm.lm_rows) * sizeof(float), cudaMemcpyDeviceToHost));
            }
            const double inv_z = (d.global_sum_exp > 0.0) ? (1.0 / d.global_sum_exp) : 1.0;
            const double top1_p = inv_z;
            const double min_p_thresh = (sp_cert->min_p > 0.0f) ? (double(sp_cert->min_p) * top1_p) : 0.0;
            // Filter to exact candidates above min_p_thresh (or all if min_p==0)
            const float logit_floor = (min_p_thresh > 0.0)
                ? (d.global_max + static_cast<float>(std::log(min_p_thresh * d.global_sum_exp) / double(inv_t)) - 1e-4f)
                : -1e30f;
            d.cands.clear();
            for (int v = 0; v < Qwen4Config::kVocab; ++v) {
                if (full_lg[v] >= logit_floor) d.cands.push_back({full_lg[v], v});
            }
            std::sort(d.cands.begin(), d.cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
    }
}

void Qwen4Engine::commit_batch(int n_commit, bool sync) {
    if (pending_T_ <= 0 || n_commit <= 0) return;
    n_commit = std::min(n_commit, pending_T_);

    // Start DFlash2 context tap append on GPU 0 comp_s IMMEDIATELY so GPU 0 begins working
    // while CPU queues the PLE/GDN/QSA state commit kernels onto copy_s on BOTH GPUs in parallel!
    if (pending_has_taps_ && dflash2_.is_loaded()) {
        dflash2_.append_context_taps(d_taps_gpu0_, pending_pos0_, n_commit, st_[0].comp_s);
    }

    const bool use_c_graph = use_graphs_ && (n_commit >= 1 && n_commit <= 8) &&
                             (st_[0].d_page_table == st_[0].slot_page_tbl[0]);
    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        const auto& gm = model_->gpu[r];
        Q4_CUDA_CHECK(cudaSetDevice(r));

        // Run state commit on copy_s via 1 CUDA Graph launch (0.01 ms CPU, 100% overlapped with DFlash2!)
        if (use_c_graph && s.graph_commit[n_commit - 1] != nullptr) {
            Q4_CUDA_CHECK(cudaGraphLaunch(s.graph_commit[n_commit - 1], s.copy_s));
        } else {
            k_ple_commit_hist<<<32, 256, 0, s.copy_s>>>(s.b_ple_normed, s.ple_hist, nullptr, pending_pos0_, n_commit);

            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (!Qwen4Config::is_qsa(il)) {
                    const int gi = Qwen4Config::gdn_idx(il);
                    const auto& lw = gm.layers[il];
                    k_gdn_commit_conv_hist_tp2<<<16, 256, 0, s.copy_s>>>(s.b_gdn_in_out[gi], s.gdn_conv_hist[gi], n_commit);
                    k_gdn_recurrent_batch_tp2<<<dim3(16, 16), dim3(32, 8), 0, s.copy_s>>>(
                        s.b_gdn_qkv_out[gi], s.b_gdn_in_out[gi], lw.ssm_a_local, lw.ssm_dt_local,
                        s.gdn_ssm_state[gi], nullptr, n_commit, /*write_state=*/true);
                } else if (max_seq_ > 2048) {
                    const int qi = Qwen4Config::qsa_idx(il);
                    k_qsa_idx_commit_kpool<<<1, 128, 0, s.copy_s>>>(
                        s.b_idx_k_save[qi], s.idx_k_tail[qi], s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                        s.d_page_table, nullptr, pending_pos0_, n_commit);
                }
            }
        }
        Q4_CUDA_CHECK(cudaEventRecord(s.ev_commit, s.copy_s));
    }

    if (sync) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].copy_s));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].comp_s));
        }
        commit_pending_ = false;
    } else {
        commit_pending_ = true;
    }

    for (int t = 0; t < n_commit; ++t) {
        history_.push_back(pending_tokens_[t]);
    }
    pos_ += n_commit;
    pending_T_ = 0;
}

std::vector<int32_t> Qwen4Engine::generate_speculative(
    const std::vector<int32_t>& prompt,
    int max_new_tokens,
    const SamplingParams& sp,
    bool use_dflash2,
    bool use_suffix,
    int32_t eos_id,
    SpecStats& stats,
    bool adaptive_dflash,
    const float* img_embs,
    int n_img
) {
    stats = SpecStats{};
    stats.prompt_tokens = static_cast<int>(prompt.size());
    std::vector<int32_t> gen;
    if (prompt.empty() || max_new_tokens <= 0) return gen;

    reset_sequence();
    FastRng rng(sp.seed);
    const bool greedy = (sp.temperature <= 0.0f);

    // 1. Batched Prefill (with optional CPU-encoded SVE1 vision embeddings!)
    auto tp0 = std::chrono::steady_clock::now();
    int32_t anchor = -1;
    if (greedy) {
        anchor = prefill_tokens_with_vision(prompt.data(), static_cast<int>(prompt.size()),
                                            img_embs, n_img, true, nullptr).next_token;
    } else {
        if (prompt.size() > 1) {
            prefill_tokens_with_vision(prompt.data(), static_cast<int>(prompt.size()) - 1,
                                       img_embs, n_img, false, nullptr);
        }
        std::vector<ShardedPosDist> d1;
        int32_t last_p = prompt.back();
        verify_batch_stochastic(&last_p, 1, nullptr, sp.temperature, d1, &sp);
        commit_batch(1);
        auto dec = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sp, rng);
        anchor = dec.accepted_tokens[0];
    }
    stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    auto is_stop = [&](int32_t tok) {
        return tok == eos_id || tok == 248044 || tok == 248046;
    };
    if (is_stop(anchor)) return gen;

    gen.push_back(anchor);
    suffix_.append(anchor);

    // 2. Speculative Decode Loop (Wide-64 SuffixDrafter + DFlash2 + Exact Rejection Sampling!)
    auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> verify_buf(kMaxVerifyT);
    std::vector<int32_t> target_argmax(kMaxVerifyT);
    std::vector<int32_t> draft_ids_stats(kMaxVerifyT);
    std::vector<ShardedPosDist> pos_dists;

    while (static_cast<int>(gen.size()) < max_new_tokens && pos_ + kMaxVerifyT < max_seq_) {
        const int rem = max_new_tokens - static_cast<int>(gen.size());
        const int max_k = std::min(kMaxVerifyT - 1, rem);

        // --- A. Draft step ---
        auto dr0 = std::chrono::steady_clock::now();
        std::vector<int32_t> draft_toks;
        if (use_suffix && max_k >= 2) {
            draft_toks = suffix_.draft(max_k, (use_dflash2 && dflash2_.is_loaded()) ? 8 : 4);
            if (!draft_toks.empty()) {
                stats.suffix_steps++;
            }
        }

        DraftDist q7[7];
        bool has_draft_q = false;
        if (draft_toks.empty() && use_dflash2 && dflash2_.is_loaded() && max_k >= 2) {
            int32_t d7[7];
            float   p7[7];
            dflash2_.draft_block(pos_, anchor, *model_, st_[0].comp_s, st_[1].comp_s,
                                 st_[0].b_lm_logits, st_[1].b_lm_logits, d7, p7,
                                 greedy ? nullptr : &sp, greedy ? nullptr : &rng, greedy ? nullptr : q7);
            has_draft_q = (!greedy && q7[0].n > 0);
            int k = std::min(7, max_k);
            if (adaptive_dflash && k == 7) {
                float c3 = p7[0] * p7[1] * p7[2];
                float c5 = c3 * p7[3] * p7[4];
                const float th3 = greedy ? (model_->is_q4_moe ? 0.08f : 0.20f) : 0.55f;
                const float th5 = greedy ? (model_->is_q4_moe ? 0.08f : 0.18f) : 0.45f;
                if (c3 < th3)      k = 3; // T=4 (graph_verify4)
                else if (c5 < th5) k = 5; // T=6 (graph_verify6)
                else               k = 7; // T=8 (graph_verify8)
            }
            draft_toks.assign(d7, d7 + k);
            stats.dflash2_steps++;
        }
        stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();

        const int K = static_cast<int>(draft_toks.size());
        const int T = 1 + K;
        verify_buf[0] = anchor;
        for (int i = 0; i < K; ++i) verify_buf[1 + i] = draft_toks[i];
        stats.verify_steps++;
        stats.draft_proposed += K;

        // --- B. Batched Verify step ---
        auto vr0 = std::chrono::steady_clock::now();
        SpeculativeSampler::VerifyDecision dec;
        if (greedy) {
            verify_batch_greedy(verify_buf.data(), T, target_argmax.data(), nullptr);
            dec = SpeculativeSampler::verify_greedy(target_argmax.data(), draft_toks.data(), T);
        } else {
            for (int i = 0; i < K; ++i) draft_ids_stats[i] = draft_toks[i];
            draft_ids_stats[K] = -1;
            verify_batch_stochastic(verify_buf.data(), T, draft_ids_stats.data(), sp.temperature, pos_dists, &sp);
            dec = SpeculativeSampler::verify_stochastic(pos_dists, draft_toks.data(), nullptr, T, sp, rng,
                                                        has_draft_q ? q7 : nullptr);
        }
        stats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();

        // --- C. Commit exact accepted positions (async overlapped with next DFlash2 draft_block!) ---
        auto cm0 = std::chrono::steady_clock::now();
        const int n_commit = dec.n_draft_accepted + 1; // anchor + n_draft_accepted draft tokens
        commit_batch(n_commit, /*sync=*/false);
        stats.commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
        stats.draft_accepted += dec.n_draft_accepted;

        // Emit accepted tokens (checking for EOS)
        bool hit_eos = false;
        for (int32_t tok : dec.accepted_tokens) {
            if (is_stop(tok)) { hit_eos = true; break; }
            gen.push_back(tok);
            suffix_.append(tok);
            if (static_cast<int>(gen.size()) >= max_new_tokens) break;
        }
        if (hit_eos) break;
        anchor = dec.accepted_tokens.back();
    }

    stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    stats.generated_tokens = static_cast<int>(gen.size());
    return gen;
}

// =============================================================================
// Multi-Slot Continuous Batching (B = 1..max_slots concurrent sequences!)
// =============================================================================

int Qwen4Engine::alloc_slot(int loop_passes) {
    if (commit_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].copy_s));
        }
        commit_pending_ = false;
    }
    for (int sid = 0; sid < max_slots_; ++sid) {
        if (!slots_[sid].active) {
            slots_[sid].active = true;
            slots_[sid].pos = 0;
            slots_[sid].loop_passes = (loop_passes >= 2 && loop_.is_loaded()) ? 2 : 1;
            slots_[sid].history.clear();
            slots_[sid].pages.clear();
            // Zero ONLY this slot's recurrent/conv/PLE/indexer tail state on both GPUs
            for (int r = 0; r < 2; ++r) {
                auto& s = st_[r];
                Q4_CUDA_CHECK(cudaSetDevice(r));
                for (int g = 0; g < 30; ++g) {
                    Q4_CUDA_CHECK(cudaMemsetAsync(s.slot_gdn_conv[sid][g], 0,
                        3 * Qwen4Config::kGdnLocalQKV * sizeof(float), s.comp_s));
                    Q4_CUDA_CHECK(cudaMemsetAsync(s.slot_gdn_ssm[sid][g], 0,
                        Qwen4Config::kGdnLocalVHeads * Qwen4Config::kSsmStateDim * Qwen4Config::kSsmStateDim * sizeof(float),
                        s.comp_s));
                }
                Q4_CUDA_CHECK(cudaMemsetAsync(s.slot_ple_hist[sid], 0,
                    Qwen4Config::kPleHistLen * Qwen4Config::kHCDim * sizeof(float), s.comp_s));
                for (int q = 0; q < 10; ++q) {
                    Q4_CUDA_CHECK(cudaMemsetAsync(s.slot_idx_tail[sid][q], 0, 4 * kIdxDim * sizeof(float), s.comp_s));
                }
                Q4_CUDA_CHECK(cudaStreamSynchronize(s.comp_s));
            }
            return sid;
        }
    }
    return -1;
}

void Qwen4Engine::free_slot(int sid) {
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active) return;
    if (commit_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].copy_s));
        }
        commit_pending_ = false;
    }
    for (int32_t pg : slots_[sid].pages) {
        free_pages_.push_back(pg);
    }
    slots_[sid].pages.clear();
    slots_[sid].history.clear();
    slots_[sid].pos = 0;
    slots_[sid].active = false;
}

bool Qwen4Engine::ensure_slot_pages(int sid, int needed_tokens) {
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active) return false;
    const int needed_pages = (std::max(1, needed_tokens) + kKvPageSize - 1) / kKvPageSize;
    auto& pages = slots_[sid].pages;
    if (static_cast<int>(pages.size()) >= needed_pages) return true;
    const int add = needed_pages - static_cast<int>(pages.size());
    if (static_cast<int>(free_pages_.size()) < add) return false;
    const int old_n = static_cast<int>(pages.size());
    for (int i = 0; i < add; ++i) {
        pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    for (int r = 0; r < 2; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            st_[r].slot_page_tbl[sid] + old_n,
            pages.data() + old_n,
            size_t(add) * sizeof(int32_t),
            cudaMemcpyHostToDevice,
            st_[r].comp_s));
        Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].comp_s));
    }
    return true;
}

void Qwen4Engine::bind_slot_as_active(int sid) {
    for (int r = 0; r < 2; ++r) {
        auto& s = st_[r];
        s.ple_hist     = s.slot_ple_hist[sid];
        s.d_page_table = s.slot_page_tbl[sid];
        for (int g = 0; g < 30; ++g) {
            s.gdn_conv_hist[g] = s.slot_gdn_conv[sid][g];
            s.gdn_ssm_state[g] = s.slot_gdn_ssm[sid][g];
        }
        for (int q = 0; q < 10; ++q) {
            s.idx_k_tail[q] = s.slot_idx_tail[sid][q];
        }
    }
    pos_ = slots_[sid].pos;
    history_ = slots_[sid].history;
    pending_T_ = 0;
    loop_passes_ = slots_[sid].loop_passes;
}

StepResult Qwen4Engine::prefill_slot(
    int sid, const int32_t* tokens, int n,
    const float* img_embs, int n_img,
    const SamplingParams& sp, FastRng& rng
) {
    StepResult res;
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active || n <= 0) return res;
    if (!ensure_slot_pages(sid, n + kMaxVerifyT + 64)) {
        res.out_of_kv = true;
        return res;
    }

    bind_slot_as_active(sid);
    if (sid == 0) {
        dflash2_.reset();
        suffix_.reset();
    }

    const bool greedy = (sp.temperature <= 0.0f);
    if (greedy) {
        res = prefill_tokens_with_vision(tokens, n, img_embs, n_img, true, nullptr);
    } else {
        int img_cursor = 0;
        if (n > 1) {
            // Prefill first n-1 tokens (with vision), then sample the final token stochastically
            constexpr int kPrefillChunk = kMaxPrefillT;
            for (int off = 0; off < n - 1; off += kPrefillChunk) {
                int nb = std::min(kPrefillChunk, (n - 1) - off);
                bool need_taps = (sid == 0) && dflash2_.is_loaded() && (off + nb > n - DFlash2Drafter::kWindow);
                run_batch_forward(tokens + off, nb, /*commit_immediately=*/true, /*compute_logits=*/false,
                                  false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
            }
        }
        std::vector<ShardedPosDist> d1;
        int32_t last_p = tokens[n - 1];
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        run_batch_forward(&last_p, 1, /*commit_immediately=*/false, /*compute_logits=*/true,
                          /*need_sampling_stats=*/true, nullptr, inv_t,
                          /*capture_taps=*/(sid == 0 && dflash2_.is_loaded()),
                          img_embs, n_img, &img_cursor);
        d1.resize(1);
        float m0 = h_samp_max_[0][0], m1 = h_samp_max_[1][0];
        d1[0].global_max = std::max(m0, m1);
        d1[0].global_sum_exp = double(h_samp_se_[0][0]) * std::exp(double(m0 - d1[0].global_max) * inv_t)
                             + double(h_samp_se_[1][0]) * std::exp(double(m1 - d1[0].global_max) * inv_t);
        d1[0].draft_logit = -1e30f;
        d1[0].cands.resize(2 * kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) {
            d1[0].cands[k]               = {h_samp_tv_[0][k], h_samp_ti_[0][k]};
            d1[0].cands[kSampleTopK + k] = {h_samp_tv_[1][k], h_samp_ti_[1][k]};
        }
        std::sort(d1[0].cands.begin(), d1[0].cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        commit_batch(1);
        auto dec = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sp, rng);
        res.next_token = dec.accepted_tokens[0];
        res.max_logit  = d1[0].global_max;
    }

    slots_[sid].pos = pos_;
    slots_[sid].history = history_;
    if (sid == 0 && res.next_token >= 0) {
        suffix_.append(res.next_token);
    }
    return res;
}

void Qwen4Engine::resync_slot0_suffix(int32_t anchor) {
    suffix_.reset();
    for (int32_t tok : slots_[0].history) suffix_.append(tok);
    if (anchor >= 0) suffix_.append(anchor);
}

std::vector<int32_t> Qwen4Engine::step_slot0_speculative(
    int32_t anchor, int max_k,
    const SamplingParams& sp, FastRng& rng,
    bool use_dflash2, bool use_suffix,
    SpecStats* stats
) {
    bind_slot_as_active(0);
    if (!ensure_slot_pages(0, pos_ + kMaxVerifyT + 16)) {
        return {};
    }
    max_k = std::clamp(max_k, 1, kMaxVerifyT - 1);

    auto dr0 = std::chrono::steady_clock::now();
    std::vector<int32_t> draft_toks;
    if (use_suffix && max_k >= 2) {
        static int suf_min_df2 = []() {
            const char* e = std::getenv("SILEX_SUF_MIN");
            return (e && *e) ? std::atoi(e) : 8;
        }();
        draft_toks = suffix_.draft(max_k, (use_dflash2 && dflash2_.is_loaded()) ? suf_min_df2 : 4);
        if (!draft_toks.empty() && stats) stats->suffix_steps++;
    }
    DraftDist q7[7];
    bool has_draft_q = false;
    const bool greedy = (sp.temperature <= 0.0f);
    if (draft_toks.empty() && use_dflash2 && dflash2_.is_loaded() && max_k >= 2) {
        int32_t d7[7];
        float   p7[7];
        dflash2_.draft_block(pos_, anchor, *model_, st_[0].comp_s, st_[1].comp_s,
                             st_[0].b_lm_logits, st_[1].b_lm_logits, d7, p7,
                             greedy ? nullptr : &sp, greedy ? nullptr : &rng, greedy ? nullptr : q7);
        has_draft_q = (!greedy && q7[0].n > 0);
        int k = std::min(7, max_k);
        if (k == 7) {
            static int   env_optk  = []() { const char* e = std::getenv("SILEX_OPTK");  return (e && *e) ? std::atoi(e) : -1; }();
            static float env_gamma = []() { const char* e = std::getenv("SILEX_GAMMA"); return (e && *e) ? std::strtof(e, nullptr) : 1.35f; }();
            static int   env_mink  = []() { const char* e = std::getenv("SILEX_MINK");  return (e && *e) ? std::atoi(e) : 1; }();
            static float env_th3   = []() { const char* e = std::getenv("SILEX_TH3");   return (e && *e) ? std::strtof(e, nullptr) : -1.0f; }();
            static float env_th5   = []() { const char* e = std::getenv("SILEX_TH5");   return (e && *e) ? std::strtof(e, nullptr) : -1.0f; }();
            // Default ON for sampled Q4 (continuous T=2..8 expected-tok/ms maximizer); th3/th5 for greedy (unless overridden)!
            const bool use_optk = (env_optk >= 0) ? (env_optk != 0) : (!greedy && env_th3 < 0.0f && env_th5 < 0.0f);
            if (!use_optk) {
                float c3 = p7[0] * p7[1] * p7[2];
                float c5 = c3 * p7[3] * p7[4];
                const float def_th3 = greedy ? (model_->is_q4_moe ? 0.08f : 0.20f) : 0.55f;
                const float def_th5 = greedy ? (model_->is_q4_moe ? 0.08f : 0.18f) : 0.45f;
                const float th3 = (env_th3 >= 0.0f) ? env_th3 : def_th3;
                const float th5 = (env_th5 >= 0.0f) ? env_th5 : def_th5;
                if (c3 < th3)      k = 3;
                else if (c5 < th5) k = 5;
                else               k = 7;
            } else {
                // Exact expected-tok/ms maximizer across T = 2..8 using calibrated Wave D/E verify latencies!
                static constexpr float kVrMsQ4[9] = {0.0f, 5.45f, 5.75f, 6.10f, 6.50f, 7.15f, 7.75f, 8.35f, 8.95f};
                static constexpr float kVrMsQ8[9] = {0.0f, 7.50f, 7.80f, 8.10f, 8.50f, 9.40f, 10.30f, 11.10f, 11.90f};
                const float* vr_ms = model_->is_q4_moe ? kVrMsQ4 : kVrMsQ8;
                static float dr_ms = []() { const char* e = std::getenv("SILEX_DR_MS"); return (e && *e) ? std::strtof(e, nullptr) : 1.09f; }();
                float best_rate = -1.0f;
                int best_k = 3;
                float surv = 1.0f;
                float etok = 1.0f;
                for (int kk = 1; kk <= 7; ++kk) {
                    float pi = std::clamp(p7[kk - 1], 0.0f, 1.0f);
                    surv *= (env_gamma == 1.0f) ? pi : std::pow(pi, env_gamma);
                    etok += surv;
                    if (kk >= env_mink) {
                        float rate = etok / (dr_ms + vr_ms[kk + 1]);
                        if (rate > best_rate) { best_rate = rate; best_k = kk; }
                    }
                }
                k = best_k;
            }
        }
        draft_toks.assign(d7, d7 + k);
        if (stats) stats->dflash2_steps++;
    }
    if (stats) stats->draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();

    // Fast CUDA-graphed T=1 fallback when no drafter produced tokens (e.g. post-ragged suffix miss)!
    if (draft_toks.empty() && greedy && !use_dflash2) {
        StepResult sr = step_token(anchor, true);
        if (stats) stats->verify_steps++;
        slots_[0].pos = pos_;
        slots_[0].history = history_;
        if (sr.next_token >= 0) suffix_.append(sr.next_token);
        return {sr.next_token};
    }

    const int K = static_cast<int>(draft_toks.size());
    const int T = 1 + K;
    int32_t verify_buf[kMaxVerifyT];
    verify_buf[0] = anchor;
    for (int i = 0; i < K; ++i) verify_buf[1 + i] = draft_toks[i];
    if (stats) {
        stats->verify_steps++;
        stats->draft_proposed += K;
    }

    auto vr0 = std::chrono::steady_clock::now();
    SpeculativeSampler::VerifyDecision dec;
    if (greedy) {
        int32_t target_argmax[kMaxVerifyT];
        verify_batch_greedy(verify_buf, T, target_argmax, nullptr);
        dec = SpeculativeSampler::verify_greedy(target_argmax, draft_toks.data(), T);
    } else {
        int32_t draft_ids_stats[kMaxVerifyT];
        for (int i = 0; i < K; ++i) draft_ids_stats[i] = draft_toks[i];
        draft_ids_stats[K] = -1;
        static thread_local std::vector<ShardedPosDist> pos_dists;
        verify_batch_stochastic(verify_buf, T, draft_ids_stats, sp.temperature, pos_dists, &sp);
        dec = SpeculativeSampler::verify_stochastic(pos_dists, draft_toks.data(), nullptr, T, sp, rng,
                                                    has_draft_q ? q7 : nullptr);
    }
    if (stats) stats->verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();

    auto cm0 = std::chrono::steady_clock::now();
    const int n_commit = dec.n_draft_accepted + 1;
    commit_batch(n_commit, /*sync=*/false);
    if (stats) {
        stats->commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
        stats->draft_accepted += dec.n_draft_accepted;
    }

    slots_[0].pos = pos_;
    if (slots_[0].history.size() + size_t(n_commit) == history_.size()) {
        for (int i = 0; i < n_commit; ++i) {
            slots_[0].history.push_back(history_[history_.size() - size_t(n_commit) + size_t(i)]);
        }
    } else {
        slots_[0].history = history_;
    }
    for (int32_t tok : dec.accepted_tokens) {
        suffix_.append(tok);
    }
    return dec.accepted_tokens;
}

void Qwen4Engine::record_ragged_rank(int r, int B, bool need_sampling_stats, float inv_temp, bool force_write_logits) {
    auto& s = st_[r];
    const auto& gm = model_->gpu[r];
    const int ny    = (B + 7) / 8;
    const int max_u = std::min(gm.exp_count, B * 8);

    k_init_ragged_input<<<dim3(16, B), 128, 0, s.comp_s>>>(s.d_rpkt, s.b_res_hc, s.b_ple_emb_qs, s.b_ple_emb_d);

    bool hc_norm_ready = false;
    auto launch_hc_mix_ragged = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                                    MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k) {
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(
                s.b_res_hc, w_norm, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        if (B == 8) {
            k_hc_down_batch_splitk8_exact<8><<<down_rows, 256, 0, s.comp_s>>>(
                w_down_inj, s.b_hc_xn_qs, s.b_hc_xn_d, s.b_hc_lo_inj, down_rows);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_ts<4><<<dim3(64, 2), 512, 0, s.comp_s>>>(
                    w_up_q6k, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, 8);
            } else {
                k_hc_up_mix_quant_ts<4><<<dim3(64, 2), 256, 0, s.comp_s>>>(
                    w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d);
            }
        } else {
            k_hc_down_batch_splitk4_t8<<<dim3(down_rows, ny), 128, 0, s.comp_s>>>(
                w_down_inj, s.b_hc_xn_qs, s.b_hc_xn_d, s.b_hc_lo_inj, down_rows, B);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (B + 3) / 4), 256, 0, s.comp_s>>>(
                    w_up_q6k, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, B);
            } else {
                k_hc_up_mix_quant_batch_dp4a<<<dim3(64, ny), 256, 0, s.comp_s>>>(
                    w_up_t, s.b_hc_lo_inj, down_rows, s.b_hc_xn, s.b_cur, s.b_cur_qs, s.b_cur_d, B);
            }
        }
    };

    const bool do_loop = (loop_passes_ >= 2 && loop_.is_loaded());

    auto run_one_layer = [&](int il, int loop_stage) {
        const auto& lw = gm.layers[il];
        const bool write_state = (loop_stage != 1);

        if (loop_stage == 2) {
            hc_norm_ready = false;
            loop_.apply_mixer(r, s.b_res_hc, il, B, s.comp_s);
        }

        if (il == Qwen4Config::kPleLayer && loop_stage == 0) {
            hc_norm_ready = false;
            MatQ8_0 w_pk = lw.ple_key_val;
            MatQ8_0 w_pv;
            w_pv.qs = lw.ple_key_val.qs + 8192ULL * 2048;
            w_pv.d  = lw.ple_key_val.d  + 8192ULL * 64;
            float* d_pk = s.b_ple_kv_out;
            float* d_pv = s.b_ple_kv_out + size_t(kMaxPrefillT) * 8192;
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(8192 / 4, ny), 128, 0, s.comp_s>>>(w_pk, s.b_ple_emb_qs, s.b_ple_emb_d, d_pk, 8192, B);
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(2048 / 4, ny), 128, 0, s.comp_s>>>(w_pv, s.b_ple_emb_qs, s.b_ple_emb_d, d_pv, 2048, B);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(d_pk, lw.ple_norm_key, s.b_ple_kn, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(s.b_res_hc, lw.ple_norm_query, s.b_ple_qn, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_gate_value_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(s.b_ple_kn, s.b_ple_qn, d_pv, s.b_ple_gated);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(s.b_ple_gated, lw.ple_norm_conv, s.b_ple_normed, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add_ragged<<<dim3(32, B), 256, 0, s.comp_s>>>(
                s.b_res_hc, s.b_ple_gated, s.b_ple_normed, lw.ple_conv1d, s.d_rpkt);
        }

        launch_hc_mix_ragged(lw.hc_attn_norm, lw.hc_attn_down_inj, 260, lw.hc_attn_up_t, lw.hc_attn_up_q6k);

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            float* gdn_in  = s.b_gdn_in_out[0];
            float* gdn_qkv = s.b_gdn_qkv_out[0];
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3((Qwen4Config::kGdnLocalInProj + 3) / 4, ny), 128, 0, s.comp_s>>>(
                lw.gdn_in_proj, s.b_cur_qs, s.b_cur_d, gdn_in, Qwen4Config::kGdnLocalInProj, B);
            k_gdn_conv1d_silu_l2_ragged_tp2<<<dim3(32, B), 128, 0, s.comp_s>>>(
                gdn_in, lw.ssm_conv1d_local, gdn_qkv, s.d_rpkt, gi, Qwen4Config::kRmsEps, write_state);
            k_gdn_recurrent_ragged_tp2<<<dim3(16, 16, B), dim3(32, 8), 0, s.comp_s>>>(
                gdn_qkv, gdn_in, lw.ssm_a_local, lw.ssm_dt_local, s.b_gdn_rec_out, s.d_rpkt, gi, write_state);
            k_gdn_norm_gated_sigmoid_quant_batch_tp2<<<dim3(16, B), 128, 0, s.comp_s>>>(
                s.b_gdn_rec_out, lw.ssm_norm, gdn_in, s.b_attn_out_qs, s.b_attn_out_d, Qwen4Config::kRmsEps);
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(2048 / 4, ny), 128, 0, s.comp_s>>>(
                lw.ssm_out_local, s.b_attn_out_qs, s.b_attn_out_d, s.b_attn_partial, 2048, B);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3((Qwen4Config::kQsaLocalQKV + 3) / 4, ny), 128, 0, s.comp_s>>>(
                lw.qsa_qkv_proj, s.b_cur_qs, s.b_cur_d, s.b_qsa_qkv_out, Qwen4Config::kQsaLocalQKV, B);
            k_qsa_prep_qk_rope_paged_int8_ragged<<<dim3(9, B), 256, 0, s.comp_s>>>(
                s.b_qsa_qkv_out, lw.attn_q_norm, lw.attn_k_norm,
                s.b_qsa_q, s.b_qsa_gate, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                s.d_rpkt, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
            if (max_seq_ > 2048) {
                k_gemm_q8_dp4a_t8<4, 2048><<<dim3((Qwen4Config::kQsaIdxQK + 3) / 4, ny), 128, 0, s.comp_s>>>(
                    lw.idx_qk_proj, s.b_cur_qs, s.b_cur_d, s.b_idx_qk_out, Qwen4Config::kQsaIdxQK, B);
                k_qsa_idx_prep_qk_ragged<<<dim3(5, B), 128, 0, s.comp_s>>>(
                    s.b_idx_qk_out, lw.idx_q_norm, lw.idx_k_norm,
                    s.b_idx_q_qs, s.b_idx_q_d, s.b_idx_k_save[0],
                    s.d_rpkt, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                k_qsa_idx_score_blocks_ragged<<<dim3((s.max_idx_blocks + 255) / 256, B), 256, 0, s.comp_s>>>(
                    s.b_idx_q_qs, s.b_idx_q_d, s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi],
                    s.d_rpkt, s.b_idx_scores, s.max_idx_blocks);
                k_qsa_idx_select_top512_ragged<<<B, 512, 0, s.comp_s>>>(
                    s.b_idx_scores, s.d_rpkt, s.b_idx_sel_blocks, s.max_idx_blocks);
            }
            k_qsa_flash_paged_int8_splitk_ragged<<<dim3(B, kQsaSplitK), 256, 0, s.comp_s>>>(
                s.b_qsa_q, s.qsa_k_qs[qi], s.qsa_k_d[qi], s.qsa_v_qs[qi], s.qsa_v_d[qi],
                (max_seq_ > 2048) ? s.b_idx_sel_blocks : nullptr,
                s.b_qsa_split_acc, s.b_qsa_split_m, s.b_qsa_split_l, s.d_rpkt);
            k_qsa_flash_reduce_gated_quant_batch_tp2<<<dim3(8, B), 256, 0, s.comp_s>>>(
                s.b_qsa_split_acc, s.b_qsa_split_m, s.b_qsa_split_l, s.b_qsa_gate,
                s.b_attn_out_qs, s.b_attn_out_d);
            if (write_state && max_seq_ > 2048) {
                k_qsa_idx_commit_kpool_ragged<<<B, 128, 0, s.comp_s>>>(
                    s.b_idx_k_save[0], s.idx_k_pool_qs[qi], s.idx_k_pool_d[qi], s.d_rpkt, qi);
            }
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(2048 / 4, ny), 128, 0, s.comp_s>>>(
                lw.attn_output_local, s.b_attn_out_qs, s.b_attn_out_d, s.b_attn_partial, 2048, B);
        }

        if (loop_stage != 0 && r == 0) {
            const auto& lr = loop_.rank(0);
            if (loop_stage == 1) {
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.core_p1_attn[il - LoopAdapter::kCoreStart], B, 1.0f, s.comp_s);
            } else if (loop_stage == 2) {
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.core_p2_attn[il - LoopAdapter::kCoreStart], B, 1.0f, s.comp_s);
            } else if (loop_stage == 3) {
                int ci = il - LoopAdapter::kCodaStart;
                float om = lr.cd_omega[ci];
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.coda_compact_attn[ci], B, 1.0f - om, s.comp_s);
                loop_.apply_lora(0, s.b_cur, s.b_attn_partial, lr.coda_univ_attn[ci],    B, om,        s.comp_s);
            }
        }

        // Fast 512-thread FP16 PHB pull + 4x-parallel dim3(4, B) HC combine+norm (saves ~3-4 ms vs 1-CTA!)
        k_phb_push_and_wait_reduce_f16<<<1, 512, 0, s.comp_s>>>(
            s.b_attn_partial, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, B);
        k_hc_combine_and_norm_stream_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(
            s.b_attn_partial, nullptr, s.b_res_hc, s.b_hc_lo_inj,
            nullptr, 0.0f, lw.hc_ffn_norm, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
        hc_norm_ready = true;

        launch_hc_mix_ragged(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260, lw.hc_ffn_up_t, lw.hc_ffn_up_q6k);

        k_gemm_q8_dp4a_t8<4, 2048><<<dim3(256 / 4, ny), 128, 0, s.comp_s>>>(
            lw.ffn_gate_inp_q8, s.b_cur_qs, s.b_cur_d, s.b_moe_logits, 256, B);
        if (B <= 8) {
            k_moe_topk8_and_group_t8<<<1, 256, 0, s.comp_s>>>(
                s.b_moe_logits, B, gm.exp_base, gm.exp_count,
                s.b_moe_local_e, s.b_moe_local_w, s.b_moe_n_local,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok, s.b_moe_slot2pair,
                nullptr, nullptr, r, gm.ep_sh_lo, gm.ep_sh_hi, 108);
        } else {
            k_moe_router_topk8_batch<<<B, 32, 0, s.comp_s>>>(
                s.b_moe_logits, s.b_moe_local_e, s.b_moe_local_w, s.b_moe_n_local,
                gm.exp_base, gm.exp_count, gm.exp_own_base, gm.exp_own_count);
            k_moe_group_experts_batch<<<1, 256, 0, s.comp_s>>>(
                s.b_moe_local_e, s.b_moe_n_local, B, gm.exp_count,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok, s.b_moe_slot2pair);
        }

        if (model_->is_q4_moe) {
            static const bool use_moe_hw16 = []() {
                const char* e = std::getenv("SILEX_MOE_HW16");
                return (e && *e) ? (std::atoi(e) != 0) : true;
            }();
            if (use_moe_hw16 && B <= 8) {
                k_moe_batch_gate_up_quant_iq4_xs_hw16<<<dim3(16, max_u), 512, 0, s.comp_s>>>(
                    lw.ffn_gate_up_exps_iq4, s.b_cur_qs, s.b_cur_d,
                    s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok,
                    s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s);
            } else {
                k_moe_batch_gate_up_quant_iq4_xs_prmt<<<dim3(16, max_u), 256, 0, s.comp_s>>>(
                    lw.ffn_gate_up_exps_iq4, s.b_cur_qs, s.b_cur_d,
                    s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok,
                    s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s);
            }
            k_moe_batch_down_q4_k_hw16<<<dim3(128, max_u), 256, 0, s.comp_s>>>(
                lw.ffn_down_exps_q4k, s.b_moe_pair_qs, s.b_moe_pair_d, s.b_moe_pair_s,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_out);
        } else {
            k_moe_batch_gate_up_quant_dp4a<<<dim3(512 / 32, max_u), 256, 0, s.comp_s>>>(
                lw.ffn_gate_up_exps_local, s.b_cur_qs, s.b_cur_d,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_tok,
                s.b_moe_pair_qs, s.b_moe_pair_d);
            k_moe_batch_down_dp4a<<<dim3(2048 / 16, max_u), 128, 0, s.comp_s>>>(
                lw.ffn_down_exps_local, s.b_moe_pair_qs, s.b_moe_pair_d,
                s.b_moe_uniq_e, s.b_moe_uniq_off, s.b_moe_n_uniq, s.b_moe_pair_out);
        }
        k_moe_reduce_det_batch<<<dim3(2048 / 256, B), 256, 0, s.comp_s>>>(
            s.b_moe_pair_out, s.b_moe_slot2pair, s.b_moe_local_w, s.b_moe_n_local, s.b_moe_partial_f);

        Q4_CUDA_CHECK(cudaEventRecord(s.ev_fork, s.comp_s));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.copy_s, s.ev_fork, 0));
        k_phb_push_batch_f32<<<1, 512, 0, s.copy_s>>>(
            s.b_moe_partial_f, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, B);

        if (B == 8) {
            k_shexp_gu_f32_exact<8><<<128, 128, 0, s.comp_s>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, s.b_cur, s.b_cur_qs, s.b_cur_d,
                s.b_qsa_qkv_out, s.b_shexp_gate_s);
            k_shexp_down_direct_f32_exact<8><<<256, 128, 0, s.comp_s>>>(
                lw.ffn_down_shexp, s.b_qsa_qkv_out, s.b_shexp_gate_s, s.b_shexp_out_f);
        } else {
            k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, B), 256, 0, s.comp_s>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, s.b_cur, s.b_cur_qs, s.b_cur_d,
                s.b_shexp_mid_qs, s.b_shexp_mid_d, s.b_shexp_gate_s);
            k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, s.comp_s>>>(
                lw.ffn_down_shexp, s.b_shexp_mid_qs, s.b_shexp_mid_d, s.b_shexp_gate_s, s.b_shexp_out_f, B);
        }

        if (loop_stage != 0) {
            const auto& lr = loop_.rank(r);
            if (loop_stage == 1) {
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.core_p1_mlp[il - LoopAdapter::kCoreStart], B, 1.0f, s.comp_s);
            } else if (loop_stage == 2) {
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.core_p2_mlp[il - LoopAdapter::kCoreStart], B, 1.0f, s.comp_s);
            } else if (loop_stage == 3) {
                int ci = il - LoopAdapter::kCodaStart;
                float om = lr.cd_omega[ci];
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.coda_compact_mlp[ci], B, 1.0f - om, s.comp_s);
                loop_.apply_lora(r, s.b_cur, s.b_shexp_out_f, lr.coda_univ_mlp[ci],    B, om,        s.comp_s);
            }
        }

        Q4_CUDA_CHECK(cudaEventRecord(s.ev_push, s.copy_s));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.comp_s, s.ev_push, 0));
        const float* next_wn = nullptr;
        if (!do_loop && il >= 1) {
            next_wn = (il < Qwen4Config::kLayers - 1) ? gm.layers[il + 1].hc_attn_norm : gm.out_hc_norm;
        }
        k_phb_doorbell_wait_reduce_f16<<<1, 512, 0, s.comp_s>>>(
            s.b_moe_partial_f, s.b_shexp_out_f, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, B);
        k_hc_combine_and_norm_stream_batch<<<dim3(4, B), 256, 0, s.comp_s>>>(
            s.b_moe_partial_f, nullptr, s.b_res_hc, s.b_hc_lo_inj,
            lw.cvec_dir, model_->cvec_scale, next_wn, s.b_hc_xn, s.b_hc_xn_qs, s.b_hc_xn_d, Qwen4Config::kRmsEps);
        hc_norm_ready = (next_wn != nullptr);
    };

    if (!do_loop) {
        for (int il = 0; il < Qwen4Config::kLayers; ++il) run_one_layer(il, 0);
    } else {
        for (int il = 0; il < LoopAdapter::kCoreStart; ++il) run_one_layer(il, 0);
        for (int il = LoopAdapter::kCoreStart; il <= LoopAdapter::kCoreEnd; ++il) run_one_layer(il, 1);
        for (int il = LoopAdapter::kCoreStart; il <= LoopAdapter::kCoreEnd; ++il) run_one_layer(il, 2);
        for (int il = LoopAdapter::kCodaStart; il <= LoopAdapter::kCodaEnd; ++il) run_one_layer(il, 3);
    }

    const int lm_rows = gm.lm_rows;
    const int lm_blocks = (lm_rows + 7) / 8;
    const bool write_logits = need_sampling_stats || force_write_logits;
    launch_hc_mix_ragged(gm.out_hc_norm, gm.out_hc_down, 256, gm.out_hc_up_t, gm.out_hc_up_q6k);
    if (model_->is_q6k_lm) {
        if (!write_logits && B == 8) {
            k_lmhead_q6_k_argmax_exact<8, false><<<lm_blocks, 256, 0, s.comp_s>>>(
                gm.lm_head_q6k, s.b_cur_qs, s.b_cur_d,
                nullptr, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
        } else if (write_logits && B == 8) {
            k_lmhead_q6_k_argmax_exact<8, true><<<lm_blocks, 256, 0, s.comp_s>>>(
                gm.lm_head_q6k, s.b_cur_qs, s.b_cur_d,
                s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
        } else {
            k_lmhead_q6_k_batch_argmax<<<dim3(lm_blocks, ny), 256, 0, s.comp_s>>>(
                gm.lm_head_q6k, s.b_cur_qs, s.b_cur_d,
                s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset, B);
        }
    } else if (!write_logits && B == 8) {
        k_lmhead_q8_dp4a_argmax_exact<8, false><<<lm_blocks, 256, 0, s.comp_s>>>(
            gm.lm_head_local, s.b_cur_qs, s.b_cur_d,
            nullptr, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
    } else if (write_logits && B == 8) {
        k_lmhead_q8_dp4a_argmax_exact<8, true><<<lm_blocks, 256, 0, s.comp_s>>>(
            gm.lm_head_local, s.b_cur_qs, s.b_cur_d,
            s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset);
    } else {
        k_lmhead_batch_dp4a_argmax<<<dim3(lm_blocks, ny), 256, 0, s.comp_s>>>(
            gm.lm_head_local, s.b_cur_qs, s.b_cur_d,
            s.b_lm_logits, s.b_lm_blk_val, s.b_lm_blk_idx, lm_rows, gm.lm_row_offset, B);
    }
    k_reduce_argmax_batch_stage2<<<B, 256, 0, s.comp_s>>>(
        s.b_lm_blk_val, s.b_lm_blk_idx, lm_blocks, s.b_lm_best_val, s.b_lm_best_idx);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_b_best_v_[r], s.b_lm_best_val, B * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_b_best_i_[r], s.b_lm_best_idx, B * sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));

    if (need_sampling_stats) {
        launch_logits_stats_and_topk(
            s.comp_s, B,
            s.b_lm_logits, nullptr, lm_rows, gm.lm_row_offset, inv_temp,
            s.b_samp_c_max, s.b_samp_c_se, s.b_samp_c_tv, s.b_samp_c_ti,
            s.b_samp_max, s.b_samp_se, s.b_samp_dlogit, s.b_samp_topk_v, s.b_samp_topk_i,
            s.d_rpkt->inv_temp);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_[r], s.b_samp_max, B * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_[r],  s.b_samp_se,  B * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_[r],  s.b_samp_topk_v, B * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_[r],  s.b_samp_topk_i, B * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));
    }
}

bool Qwen4Engine::decode_slots_ragged(
    const int* sids, const int32_t* toks, int B,
    const SamplingParams* sps, FastRng* rngs,
    int32_t* out_next_toks
) {
    if (B <= 0 || B > kMaxBatchSlots) return false;
    if (commit_pending_) {
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].copy_s));
        }
        commit_pending_ = false;
    }

    bool any_stoch = false;
    bool any_oom   = false;
    for (int i = 0; i < B; ++i) {
        int sid = sids[i];
        out_next_toks[i] = -1;
        if (!ensure_slot_pages(sid, slots_[sid].pos + 8)) {
            out_next_toks[i] = -2; // KV cache pool exhausted
            any_oom = true;
        }
        if (sps[i].temperature > 0.0f) {
            any_stoch = true;
        }
    }
    if (any_oom) return false;
    loop_passes_ = slots_[sids[0]].loop_passes;

    // Populate per-rank RaggedBatchPacket (device pointers differ per GPU; exact per-slot inv_temp!)
    for (int r = 0; r < 2; ++r) {
        auto* pkt = h_rpkt_[r];
        pkt->B = B;
        for (int i = 0; i < B; ++i) {
            const int sid = sids[i];
            pkt->inv_temp[i] = (sps[i].temperature > 0.0f) ? (1.0f / std::max(sps[i].temperature, 1e-5f)) : 1.0f;
            auto& desc = pkt->slots[i];
            desc.pos        = slots_[sid].pos;
            desc.ple_hist   = st_[r].slot_ple_hist[sid];
            desc.page_table = st_[r].slot_page_tbl[sid];
            for (int g = 0; g < 30; ++g) {
                desc.gdn_conv[g] = st_[r].slot_gdn_conv[sid][g];
                desc.gdn_ssm[g]  = st_[r].slot_gdn_ssm[sid][g];
            }
            for (int q = 0; q < 10; ++q) {
                desc.idx_tail[q] = st_[r].slot_idx_tail[sid][q];
            }
            if (r == 0) {
                const auto& hist = slots_[sid].history;
                int32_t p1 = (hist.size() >= 1) ? hist[hist.size() - 1] : -1;
                int32_t p2 = (hist.size() >= 2) ? hist[hist.size() - 2] : -1;
                model_->lookup_token_embd(toks[i], pkt->emb + size_t(i) * 2048);
                model_->lookup_ple_embd(toks[i], p1, p2, pkt->ple + size_t(i) * 2048);
            }
        }
    }
    std::memcpy(h_rpkt_[1]->emb, h_rpkt_[0]->emb, size_t(B) * 2048 * sizeof(float));
    std::memcpy(h_rpkt_[1]->ple, h_rpkt_[0]->ple, size_t(B) * 2048 * sizeof(float));

    // Lazy-capture per-GPU CUDA Graphs for BOTH greedy AND stochastic non-loop ragged B = 1..kMaxBatchSlots!
    const bool can_graph = use_graphs_ && (loop_passes_ == 1) && (B >= 1) && (B <= kMaxBatchSlots);
    if (can_graph && !any_stoch && !st_[0].graph_ragged[B]) {
        for (int r = 0; r < 2; ++r) {
            auto& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(r));
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s.comp_s, cudaStreamCaptureModeRelaxed));
            record_ragged_rank(r, B, false, 1.0f, false);
            Q4_CUDA_CHECK(cudaStreamEndCapture(s.comp_s, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&s.graph_ragged[B], g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(s.graph_ragged[B], s.comp_s));
        }
    } else if (can_graph && any_stoch && !st_[0].graph_ragged_stoch[B]) {
        for (int r = 0; r < 2; ++r) {
            auto& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(r));
            cudaGraph_t g = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(s.comp_s, cudaStreamCaptureModeRelaxed));
            record_ragged_rank(r, B, false, 1.0f, /*force_write_logits=*/true);
            Q4_CUDA_CHECK(cudaStreamEndCapture(s.comp_s, &g));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&s.graph_ragged_stoch[B], g, nullptr, nullptr, 0));
            Q4_CUDA_CHECK(cudaGraphDestroy(g));
            Q4_CUDA_CHECK(cudaGraphUpload(s.graph_ragged_stoch[B], s.comp_s));
        }
    }

    // Launch both GPUs concurrently so neither pushbuffer can stall waiting on PHB doorbell!
    auto launch_rank = [&](int r) {
        auto& s = st_[r];
        const auto& gm = model_->gpu[r];
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_rpkt, h_rpkt_[r], sizeof(RaggedBatchPacket),
                                      cudaMemcpyHostToDevice, s.comp_s));
        if (can_graph && !any_stoch && s.graph_ragged[B]) {
            Q4_CUDA_CHECK(cudaGraphLaunch(s.graph_ragged[B], s.comp_s));
        } else if (can_graph && any_stoch && s.graph_ragged_stoch[B]) {
            Q4_CUDA_CHECK(cudaGraphLaunch(s.graph_ragged_stoch[B], s.comp_s));
            launch_logits_stats_and_topk(
                s.comp_s, B,
                s.b_lm_logits, nullptr, gm.lm_rows, gm.lm_row_offset, 1.0f,
                s.b_samp_c_max, s.b_samp_c_se, s.b_samp_c_tv, s.b_samp_c_ti,
                s.b_samp_max, s.b_samp_se, s.b_samp_dlogit, s.b_samp_topk_v, s.b_samp_topk_i,
                s.d_rpkt->inv_temp);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_[r], s.b_samp_max, B * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_[r],  s.b_samp_se,  B * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_[r],  s.b_samp_topk_v, B * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, s.comp_s));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_[r],  s.b_samp_topk_i, B * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, s.comp_s));
        } else {
            record_ragged_rank(r, B, any_stoch, 1.0f, any_stoch);
        }
    };
    std::thread th1([&] { launch_rank(1); });
    launch_rank(0);
    th1.join();

    for (int r = 0; r < 2; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].comp_s));
    }

    for (int i = 0; i < B; ++i) {
        const int sid = sids[i];
        slots_[sid].history.push_back(toks[i]);
        slots_[sid].pos += 1;

        if (sps[i].temperature <= 0.0f) {
            out_next_toks[i] = (h_b_best_v_[0][i] >= h_b_best_v_[1][i]) ? h_b_best_i_[0][i] : h_b_best_i_[1][i];
        } else {
            ShardedPosDist d;
            float m0 = h_samp_max_[0][i], m1 = h_samp_max_[1][i];
            const float it_i = 1.0f / std::max(sps[i].temperature, 1e-5f);
            d.global_max = std::max(m0, m1);
            d.cands.resize(2 * kSampleTopK);
            for (int k = 0; k < kSampleTopK; ++k) {
                d.cands[k]               = {h_samp_tv_[0][i * kSampleTopK + k], h_samp_ti_[0][i * kSampleTopK + k]};
                d.cands[kSampleTopK + k] = {h_samp_tv_[1][i * kSampleTopK + k], h_samp_ti_[1][i * kSampleTopK + k]};
            }
            std::sort(d.cands.begin(), d.cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            // Exact full-vocab sum_exp computed at each slot's own inv_temp[i]!
            d.global_sum_exp = double(h_samp_se_[0][i]) * std::exp(double(m0 - d.global_max) * it_i)
                             + double(h_samp_se_[1][i]) * std::exp(double(m1 - d.global_max) * it_i);
            std::vector<ShardedPosDist> d1 = {d};
            auto dec = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sps[i], rngs[i]);
            out_next_toks[i] = dec.accepted_tokens[0];
        }
    }
    return true;
}

} // namespace q4
