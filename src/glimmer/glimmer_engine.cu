#include "glimmer_engine.hpp"
#include "glimmer_dflash2.hpp"
#include "../model_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace glimmer {

namespace {

constexpr int kPrefillSplits = 1;

template <typename T>
void alloc_dev(T** ptr, size_t count) {
    Q4_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    Q4_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
}

inline int tap_slot_for_layer(int il) {
    static const int shift = []() {
        const char* e = std::getenv("SILEX_GLIMMER_TAP_SHIFT");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    for (int i = 0; i < GlimmerConfig::kDf2NumTaps; ++i) {
        if (GlimmerConfig::kDf2TapLayers[i] + shift == il) return i;
    }
    return -1;
}

} // namespace

bool GlimmerEngine::init(const GlimmerModel* model, int max_seq, bool use_graphs, int max_slots) {
    if (!model) return false;
    model_      = model;
    tp_         = model->tp;
    max_seq_    = std::max(256, max_seq);
    max_slots_  = std::max(1, max_slots);
    use_graphs_ = use_graphs;
    const char* tc = std::getenv("SILEX_GLIMMER_TC_PREFILL");
    if (!tc || !*tc) {
        tc_prefill_ = tp_ == 1 && model->nvfp4_mask == kNvAll;
    } else if (std::strcmp(tc, "0") == 0) {
        tc_prefill_ = false;
    } else if (std::strcmp(tc, "1") == 0) {
        tc_prefill_ = true;
    } else {
        std::fprintf(stderr, "[glimmer] SILEX_GLIMMER_TC_PREFILL must be 0, 1, empty or unset\n");
        return false;
    }
    max_pages_  = (max_seq_ + GlimmerConfig::kKvPageSize - 1) / GlimmerConfig::kKvPageSize;
    // Centralized TP=2 AllReduce mode: 0=q4, 1=q8(default), 2=f16, 3=q5, 4=q6, 5=q6_16
    ar_mode_ = []() {
        const char* f16 = std::getenv("SILEX_F16_ALLREDUCE");
        if (f16 && *f16 && std::atoi(f16) != 0) return 2;
        const char* m = std::getenv("SILEX_AR_MODE");
        if (m && *m) {
            if (std::strcmp(m, "f16")   == 0) return 2;
            if (std::strcmp(m, "q8")    == 0) return 1;
            if (std::strcmp(m, "q6_16") == 0) return 5;
            if (std::strcmp(m, "q6")    == 0) return 4;
            if (std::strcmp(m, "q5")    == 0) return 3;
            if (std::strcmp(m, "q4")    == 0) return 0;
        }
        return 1;
    }();

    const int H_q       = GlimmerConfig::kNHead / tp_;
    const int H_kv      = GlimmerConfig::kNKVHead / tp_;
    const int Q_dim     = H_q * GlimmerConfig::kHeadDim;
    const int KV_dim    = H_kv * GlimmerConfig::kHeadDim;
    const int qkvg_dim  = 2 * Q_dim + 2 * KV_dim;
    const int inter_loc = GlimmerConfig::kInter / tp_;

    if (tp_ == 2) {
        ar_.init(model->gpu[0].dev_id, model->gpu[1].dev_id);
        ar_inited_ = true;
        const size_t iflag_bytes = size_t(q4::PhbAllReduce2::kSlots) * 2ULL * size_t(kIndepArCtas) * sizeof(q4::PhbAllReduce2::FlagLine);
        Q4_CUDA_CHECK(cudaSetDevice(model->gpu[0].dev_id));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_indep_flags_, iflag_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h_indep_flags_, 0, iflag_bytes);
        Q4_CUDA_CHECK(cudaHostGetDevicePointer(&d_indep_flags_[0], h_indep_flags_, 0));
        Q4_CUDA_CHECK(cudaSetDevice(model->gpu[1].dev_id));
        Q4_CUDA_CHECK(cudaHostGetDevicePointer(&d_indep_flags_[1], h_indep_flags_, 0));
    }

    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        s.dev_id = model->gpu[r].dev_id;
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));

        // 1. 39 Local SWA FP16 ring buffers
        const size_t local_ring_elems = size_t(max_slots_) * kLocalRing * size_t(H_kv) * 128ULL;
        for (int li = 0; li < GlimmerConfig::kLocalLayers; ++li) {
            alloc_dev(&s.d_local_k[li], local_ring_elems);
            alloc_dev(&s.d_local_v[li], local_ring_elems);
        }

        // 2. 13 Global NoPE Paged int8 KV pools
        const size_t glob_toks  = size_t(max_pages_) * GlimmerConfig::kKvPageSize;
        const size_t glob_qs_el = glob_toks * size_t(H_kv) * 128ULL;
        const size_t glob_d_el  = glob_toks * size_t(H_kv) * 4ULL;
        for (int gi = 0; gi < GlimmerConfig::kGlobalLayers; ++gi) {
            alloc_dev(&s.d_glob_k_qs[gi], glob_qs_el);
            alloc_dev(&s.d_glob_k_d[gi],  glob_d_el);
            alloc_dev(&s.d_glob_v_qs[gi], glob_qs_el);
            alloc_dev(&s.d_glob_v_d[gi],  glob_d_el);
        }

        // 3. Page tables + packets
        alloc_dev(&s.d_page_tbl, size_t(max_pages_));
        alloc_dev(&s.d_ragged_page_tbl, size_t(max_slots_) * size_t(max_pages_));
        s.ragged_uploaded_pages.assign(size_t(max_slots_), 0);
        alloc_dev(&s.d_step_pkt, 1);
        alloc_dev(&s.d_batch_pkt, 1);
        alloc_dev(&s.d_ragged_pkt, 1);
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_step_pkt, sizeof(GlimmerStepPacket), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_batch_pkt, sizeof(GlimmerBatchPacket), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_ragged_pkt, sizeof(GlimmerRaggedPacket), cudaHostAllocDefault));

        // 4. Activation scratch (sized for kPrefillChunkMax = 512)
        alloc_dev(&s.d_residual, size_t(kPrefillChunkMax) * GlimmerConfig::kEmbd);
        alloc_dev(&s.d_h_f16,    size_t(kPrefillChunkMax) * GlimmerConfig::kEmbd);
        alloc_dev(&s.d_delta,    size_t(kPrefillChunkMax) * GlimmerConfig::kEmbd);
        alloc_dev(&s.d_qkv_gate, size_t(kPrefillChunkMax) * size_t(qkvg_dim));
        alloc_dev(&s.d_q_buf,    size_t(kPrefillChunkMax) * size_t(Q_dim));
        alloc_dev(&s.d_attn_f16, size_t(kPrefillChunkMax) * size_t(Q_dim));
        alloc_dev(&s.d_mlp_mid,  size_t(kPrefillChunkMax) * size_t(inter_loc));
        alloc_dev(&s.d_xpk,      size_t(std::max(GlimmerConfig::kEmbd, inter_loc) / 16) * 4ULL * 32ULL);
        alloc_dev(&s.d_xpk_mlp,  size_t(inter_loc / 16) * 4ULL * 32ULL);
        alloc_dev(&s.d_qpk,      size_t(GlimmerConfig::kEmbd / 64) * 4ULL * 32ULL);
        alloc_dev(&s.d_qpk_mlp,  size_t(inter_loc / 64) * 4ULL * 32ULL);
        const size_t max_k_act = size_t(std::max(GlimmerConfig::kEmbd, inter_loc));
        alloc_dev(&s.d_act.q,     size_t(kPrefillChunkMax) * max_k_act);
        alloc_dev(&s.d_act.sc,    size_t(kPrefillChunkMax) * (max_k_act / 64ULL));
        alloc_dev(&s.d_act.bias8, size_t(kPrefillChunkMax) * (max_k_act / 64ULL));
        alloc_dev(&s.d_act.meta,  (max_k_act / 64ULL) * ActI8_G64::kMetaMaxT);
        alloc_dev(&s.d_act_mlp.q,     size_t(kPrefillChunkMax) * size_t(inter_loc));
        alloc_dev(&s.d_act_mlp.sc,    size_t(kPrefillChunkMax) * size_t(inter_loc / 64));
        alloc_dev(&s.d_act_mlp.bias8, size_t(kPrefillChunkMax) * size_t(inter_loc / 64));
        alloc_dev(&s.d_act_mlp.meta,  size_t(inter_loc / 64) * ActI8_G64::kMetaMaxT);
        alloc_dev(&s.d_ar_arr,  size_t(q4::PhbAllReduce2::kSlots));
        alloc_dev(&s.d_ar_peer, size_t(q4::PhbAllReduce2::kSlots));

        // 4b. Device pointer tables + packet for in-place speculative tree KV compaction
        alloc_dev(&s.d_local_k_ptrs,   GlimmerConfig::kLocalLayers);
        alloc_dev(&s.d_local_v_ptrs,   GlimmerConfig::kLocalLayers);
        alloc_dev(&s.d_glob_k_qs_ptrs, GlimmerConfig::kGlobalLayers);
        alloc_dev(&s.d_glob_k_d_ptrs,  GlimmerConfig::kGlobalLayers);
        alloc_dev(&s.d_glob_v_qs_ptrs, GlimmerConfig::kGlobalLayers);
        alloc_dev(&s.d_glob_v_d_ptrs,  GlimmerConfig::kGlobalLayers);
        Q4_CUDA_CHECK(cudaMemcpy(s.d_local_k_ptrs,   s.d_local_k,   sizeof(s.d_local_k),   cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(s.d_local_v_ptrs,   s.d_local_v,   sizeof(s.d_local_v),   cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(s.d_glob_k_qs_ptrs, s.d_glob_k_qs, sizeof(s.d_glob_k_qs), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(s.d_glob_k_d_ptrs,  s.d_glob_k_d,  sizeof(s.d_glob_k_d),  cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(s.d_glob_v_qs_ptrs, s.d_glob_v_qs, sizeof(s.d_glob_v_qs), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(s.d_glob_v_d_ptrs,  s.d_glob_v_d,  sizeof(s.d_glob_v_d),  cudaMemcpyHostToDevice));
        alloc_dev(&s.d_compact_pkt, 1);
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_compact_pkt, sizeof(GlimmerCompactPacket), cudaHostAllocDefault));

        constexpr int verify_rows = kMaxVerifyT * kAttnMaxSplitK;
        constexpr int prefill_rows = kPrefillChunkMax * kPrefillSplits;
        const size_t split_count = size_t(H_q) * std::max(verify_rows, tc_prefill_ ? prefill_rows : 0);
        alloc_dev(&s.d_split_o, split_count * GlimmerConfig::kHeadDim);
        alloc_dev(&s.d_split_m, split_count);
        alloc_dev(&s.d_split_l, split_count);

        // 6. Logits & argmax scratch (T <= kMaxVerifyT)
        const size_t lm_rows = size_t(model->gpu[r].lm_rows);
        alloc_dev(&s.d_logits,       size_t(kMaxVerifyT) * lm_rows);
        alloc_dev(&s.d_argmax_blk_v, size_t(kMaxVerifyT) * 64ULL);
        alloc_dev(&s.d_argmax_blk_i, size_t(kMaxVerifyT) * 64ULL);
        alloc_dev(&s.d_argmax_v,      size_t(kMaxVerifyT));
        alloc_dev(&s.d_argmax_i,      size_t(kMaxVerifyT));
        alloc_dev(&s.d_argmax_packed, size_t(kMaxVerifyT));
        alloc_dev(&s.d_tok_ids,       size_t(kMaxVerifyT));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_argmax_v,      size_t(kMaxVerifyT) * sizeof(float),    cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_argmax_i,      size_t(kMaxVerifyT) * sizeof(int32_t),  cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_argmax_packed, size_t(kMaxVerifyT) * sizeof(uint64_t), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_tok_ids,       size_t(kMaxVerifyT) * sizeof(int32_t),  cudaHostAllocDefault));

        // 6b. GPU Fast Exact Vocab Stats + Top-128 staging (T <= kMaxVerifyT)
        alloc_dev(&s.d_vs_blk_max,  size_t(kMaxVerifyT) * kVocabStatChunks);
        alloc_dev(&s.d_vs_blk_sum,  size_t(kMaxVerifyT) * kVocabStatChunks);
        alloc_dev(&s.d_vs_blk_v,    size_t(kMaxVerifyT) * kVocabStatChunks * kVocabChunkTopK);
        alloc_dev(&s.d_vs_blk_i,    size_t(kMaxVerifyT) * kVocabStatChunks * kVocabChunkTopK);
        alloc_dev(&s.d_vs_draft_id, size_t(kMaxVerifyT));
        alloc_dev(&s.d_vs_max,      size_t(kMaxVerifyT));
        alloc_dev(&s.d_vs_sum,      size_t(kMaxVerifyT));
        alloc_dev(&s.d_vs_draft_l,  size_t(kMaxVerifyT));
        alloc_dev(&s.d_vs_top_v,    size_t(kMaxVerifyT) * kVocabFinalTopK);
        alloc_dev(&s.d_vs_top_i,    size_t(kMaxVerifyT) * kVocabFinalTopK);
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_vs_draft_id, size_t(kMaxVerifyT) * sizeof(int32_t), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_vs_max,      size_t(kMaxVerifyT) * sizeof(float), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_vs_sum,      size_t(kMaxVerifyT) * sizeof(float), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_vs_draft_l,  size_t(kMaxVerifyT) * sizeof(float), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_vs_top_v,    size_t(kMaxVerifyT) * kVocabFinalTopK * sizeof(float), cudaHostAllocDefault));
        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_vs_top_i,    size_t(kMaxVerifyT) * kVocabFinalTopK * sizeof(int32_t), cudaHostAllocDefault));

        Q4_CUDA_CHECK(cudaHostAlloc(&s.h_emb_stage,
            size_t(kPrefillChunkMax) * GlimmerConfig::kEmbd * sizeof(float), cudaHostAllocDefault));

        alloc_dev(&s.d_taps, size_t(kPrefillChunkMax) * GlimmerConfig::kDf2NumTaps * GlimmerConfig::kEmbd);

        size_t free_b = 0, tot_b = 0;
        Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        std::fprintf(stderr, "[glimmer] GPU%d engine ready: max_seq=%d (%d pages), slots=%d, free=%.2f GiB\n",
                     s.dev_id, max_seq_, max_pages_, max_slots_, free_b / 1073741824.0);
    }

    slots_.assign(size_t(max_slots_), GlimmerSlot{});
    free_pages_.resize(size_t(max_pages_));
    for (int i = 0; i < max_pages_; ++i) free_pages_[size_t(i)] = max_pages_ - 1 - i;
    page_refcnt_.assign(size_t(max_pages_), 0);
    page_active_cnt_.assign(size_t(max_pages_), 0);
    h_logits_tmp_.resize(GlimmerConfig::kVocab);

    prefix_cache_enabled_ = []() {
        const char* e = std::getenv("SILEX_PREFIX_CACHE");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    max_prefix_entries_ = [&]() {
        if (!prefix_cache_enabled_) return 0;
        const char* e = std::getenv("SILEX_PREFIX_CACHE_SLOTS");
        if (e && *e) return std::clamp(std::atoi(e), 0, 16);
        return (tp_ == 2) ? 8 : 4;
    }();
    prefix_pool_.clear();
    prefix_pool_.resize(size_t(max_prefix_entries_));
    prefix_lru_clock_ = 0;
    last_prefix_hit_tokens_ = 0;
    prefix_cache_hits_ = 0;
    prefix_cache_tokens_ = 0;

    return true;
}

void GlimmerEngine::destroy() {
    clear_prefix_cache();
    for (auto& e : prefix_pool_) {
        for (int r = 0; r < tp_; ++r) {
            if (e.d_local_kv[r] || e.d_df2_kv[r]) {
                cudaSetDevice(st_[r].dev_id);
                if (e.d_local_kv[r]) { cudaFree(e.d_local_kv[r]); e.d_local_kv[r] = nullptr; }
                if (e.d_df2_kv[r])   { cudaFree(e.d_df2_kv[r]);   e.d_df2_kv[r]   = nullptr; }
            }
        }
    }
    prefix_pool_.clear();
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        if (!s.stream) continue;
        cudaSetDevice(s.dev_id);
        cudaStreamSynchronize(s.stream);
        if (s.graph_t1) { cudaGraphExecDestroy(s.graph_t1); s.graph_t1 = nullptr; }
        for (int t = 0; t <= kMaxVerifyT; ++t) {
            if (s.graph_verify_greedy[t]) { cudaGraphExecDestroy(s.graph_verify_greedy[t]); s.graph_verify_greedy[t] = nullptr; }
            if (s.graph_verify[t])        { cudaGraphExecDestroy(s.graph_verify[t]);        s.graph_verify[t]        = nullptr; }
        }
        for (int b = 0; b <= kMaxRaggedB; ++b) {
            if (s.graph_ragged[b]) { cudaGraphExecDestroy(s.graph_ragged[b]); s.graph_ragged[b] = nullptr; }
        }
        for (int li = 0; li < GlimmerConfig::kLocalLayers; ++li) {
            if (s.d_local_k[li]) cudaFree(s.d_local_k[li]);
            if (s.d_local_v[li]) cudaFree(s.d_local_v[li]);
            s.d_local_k[li] = s.d_local_v[li] = nullptr;
        }
        for (int gi = 0; gi < GlimmerConfig::kGlobalLayers; ++gi) {
            if (s.d_glob_k_qs[gi]) cudaFree(s.d_glob_k_qs[gi]);
            if (s.d_glob_k_d[gi])  cudaFree(s.d_glob_k_d[gi]);
            if (s.d_glob_v_qs[gi]) cudaFree(s.d_glob_v_qs[gi]);
            if (s.d_glob_v_d[gi])  cudaFree(s.d_glob_v_d[gi]);
            s.d_glob_k_qs[gi] = s.d_glob_v_qs[gi] = nullptr;
            s.d_glob_k_d[gi]  = s.d_glob_v_d[gi]  = nullptr;
        }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cf(s.d_page_tbl); cf(s.d_ragged_page_tbl); cf(s.d_step_pkt); cf(s.d_batch_pkt); cf(s.d_ragged_pkt);
        cf(s.d_residual); cf(s.d_h_f16); cf(s.d_delta); cf(s.d_qkv_gate);
        cf(s.d_q_buf); cf(s.d_attn_f16); cf(s.d_mlp_mid); cf(s.d_xpk); cf(s.d_xpk_mlp);
        cf(s.d_qpk); cf(s.d_qpk_mlp);
        cf(s.d_act.q); cf(s.d_act.sc); cf(s.d_act.bias8); cf(s.d_act.meta);
        cf(s.d_act_mlp.q); cf(s.d_act_mlp.sc); cf(s.d_act_mlp.bias8); cf(s.d_act_mlp.meta);
        cf(s.d_ar_arr); cf(s.d_ar_peer);
        cf(s.d_local_k_ptrs); cf(s.d_local_v_ptrs);
        cf(s.d_glob_k_qs_ptrs); cf(s.d_glob_k_d_ptrs); cf(s.d_glob_v_qs_ptrs); cf(s.d_glob_v_d_ptrs);
        cf(s.d_compact_pkt); ch(s.h_compact_pkt);
        cf(s.d_split_o); cf(s.d_split_m); cf(s.d_split_l);
        cf(s.d_logits); cf(s.d_argmax_blk_v); cf(s.d_argmax_blk_i);
        cf(s.d_argmax_v); cf(s.d_argmax_i); cf(s.d_argmax_packed); cf(s.d_tok_ids); cf(s.d_taps);
        cf(s.d_vs_blk_max); cf(s.d_vs_blk_sum); cf(s.d_vs_blk_v); cf(s.d_vs_blk_i);
        cf(s.d_vs_draft_id); cf(s.d_vs_max); cf(s.d_vs_sum); cf(s.d_vs_draft_l);
        cf(s.d_vs_top_v); cf(s.d_vs_top_i);
        ch(s.h_step_pkt); ch(s.h_batch_pkt); ch(s.h_ragged_pkt);
        ch(s.h_argmax_v); ch(s.h_argmax_i); ch(s.h_argmax_packed); ch(s.h_tok_ids); ch(s.h_emb_stage);
        ch(s.h_vs_draft_id); ch(s.h_vs_max); ch(s.h_vs_sum); ch(s.h_vs_draft_l);
        ch(s.h_vs_top_v); ch(s.h_vs_top_i);
        cudaStreamDestroy(s.stream);
        s.stream = nullptr;
    }
    if (df2_) {
        df2_->destroy();
        delete df2_;
        df2_ = nullptr;
    }
    if (h_indep_flags_) {
        cudaFreeHost(h_indep_flags_);
        h_indep_flags_ = nullptr;
        d_indep_flags_[0] = d_indep_flags_[1] = nullptr;
    }
    if (ar_inited_) {
        ar_.destroy();
        ar_inited_ = false;
    }
}

bool GlimmerEngine::init_dflash2(const std::string& assistant_dir, std::string& err) {
    if (df2_) {
        df2_->destroy();
        delete df2_;
        df2_ = nullptr;
    }
    auto* d = new GlimmerDFlash2();
    if (!d->load(assistant_dir, *model_, err,
                 tp_ == 2 ? &ar_ : nullptr,
                 st_[0].d_ar_arr, st_[0].d_ar_peer,
                 tp_ == 2 ? st_[1].d_ar_arr : nullptr,
                 tp_ == 2 ? st_[1].d_ar_peer : nullptr)) {
        delete d;
        return false;
    }
    df2_ = d;
    return true;
}

int GlimmerEngine::free_kv_pages() const {
    int n = int(free_pages_.size());
    for (int pg = 0; pg < max_pages_; ++pg) {
        if (page_refcnt_[size_t(pg)] > 0 && page_active_cnt_[size_t(pg)] == 0) {
            ++n;
        }
    }
    return n;
}

void GlimmerEngine::clear_prefix_cache() {
    for (auto& e : prefix_pool_) {
        if (!e.valid) continue;
        for (int32_t pg : e.global_pages) release_page(pg);
        e.global_pages.clear();
        e.tokens.clear();
        e.win_len = 0;
        e.has_df2 = false;
        e.last_used = 0;
        e.valid = false;
    }
}

void GlimmerEngine::release_page(int32_t pg) {
    if (pg < 0 || pg >= max_pages_) return;
    int32_t& rc = page_refcnt_[size_t(pg)];
    if (rc > 0) --rc;
    if (rc == 0) free_pages_.push_back(pg);
}

bool GlimmerEngine::evict_one_prefix_entry() {
    int victim = -1;
    uint64_t best_ts = UINT64_MAX;
    for (int i = 0; i < int(prefix_pool_.size()); ++i) {
        if (prefix_pool_[size_t(i)].valid && prefix_pool_[size_t(i)].last_used < best_ts) {
            best_ts = prefix_pool_[size_t(i)].last_used;
            victim = i;
        }
    }
    if (victim < 0) return false;
    auto& e = prefix_pool_[size_t(victim)];
    for (int32_t pg : e.global_pages) release_page(pg);
    e.global_pages.clear();
    e.tokens.clear();
    e.win_len = 0;
    e.has_df2 = false;
    e.last_used = 0;
    e.valid = false;
    return true;
}

int32_t GlimmerEngine::alloc_one_page() {
    while (free_pages_.empty()) {
        if (!evict_one_prefix_entry()) return -1;
    }
    int32_t pg = free_pages_.back();
    free_pages_.pop_back();
    page_refcnt_[size_t(pg)] = 1;
    return pg;
}

void GlimmerEngine::copy_global_partial_page(int32_t src_pg, int32_t dst_pg, int n_toks) {
    if (n_toks <= 0) return;
    const int H_kv = GlimmerConfig::kNKVHead / tp_;
    const size_t pg_qs_elems = size_t(GlimmerConfig::kKvPageSize) * size_t(H_kv) * 128ULL;
    const size_t pg_d_elems  = size_t(GlimmerConfig::kKvPageSize) * size_t(H_kv) * 4ULL;
    const size_t cp_qs_bytes = size_t(n_toks) * size_t(H_kv) * 128ULL * sizeof(int8_t);
    const size_t cp_d_bytes  = size_t(n_toks) * size_t(H_kv) * 4ULL   * sizeof(half);
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        for (int gi = 0; gi < GlimmerConfig::kGlobalLayers; ++gi) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                s.d_glob_k_qs[gi] + size_t(dst_pg) * pg_qs_elems,
                s.d_glob_k_qs[gi] + size_t(src_pg) * pg_qs_elems,
                cp_qs_bytes, cudaMemcpyDeviceToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                s.d_glob_k_d[gi] + size_t(dst_pg) * pg_d_elems,
                s.d_glob_k_d[gi] + size_t(src_pg) * pg_d_elems,
                cp_d_bytes, cudaMemcpyDeviceToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                s.d_glob_v_qs[gi] + size_t(dst_pg) * pg_qs_elems,
                s.d_glob_v_qs[gi] + size_t(src_pg) * pg_qs_elems,
                cp_qs_bytes, cudaMemcpyDeviceToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                s.d_glob_v_d[gi] + size_t(dst_pg) * pg_d_elems,
                s.d_glob_v_d[gi] + size_t(src_pg) * pg_d_elems,
                cp_d_bytes, cudaMemcpyDeviceToDevice, s.stream));
        }
    }
}

void GlimmerEngine::save_prefix_snapshot(int sid, bool mid_prefill) {
    if (!prefix_cache_enabled_ || max_prefix_entries_ <= 0 || prefix_pool_.empty()) return;
    if (sid < 0 || sid >= max_slots_) return;
    const auto& sl = slots_[size_t(sid)];
    const int L = sl.pos;
    if (sl.has_images || L < 64 || int(sl.history.size()) != L) return;
    const int need_pages = (L + GlimmerConfig::kKvPageSize - 1) / GlimmerConfig::kKvPageSize;
    if (int(sl.pages.size()) < need_pages) return;
    const bool want_df2 = (sid == 0 && df2_ && df2_->is_loaded());
    if (sid != 0 && df2_ && df2_->is_loaded()) {
        // Keep DFlash-2 KV exactness: only save non-slot0 snapshots if no exact-match entry exists
    }

    // Deduplicate: if exact same token sequence is already cached, just refresh LRU
    for (auto& e : prefix_pool_) {
        if (e.valid && int(e.tokens.size()) == L &&
            std::memcmp(e.tokens.data(), sl.history.data(), size_t(L) * sizeof(int32_t)) == 0) {
            if (!want_df2 || e.has_df2) {
                e.last_used = ++prefix_lru_clock_;
                return;
            }
        }
    }

    // Pick free slot or LRU victim
    int target_idx = -1;
    uint64_t best_ts = UINT64_MAX;
    for (int i = 0; i < int(prefix_pool_.size()); ++i) {
        if (!prefix_pool_[size_t(i)].valid) { target_idx = i; break; }
        if (prefix_pool_[size_t(i)].last_used < best_ts) {
            best_ts = prefix_pool_[size_t(i)].last_used;
            target_idx = i;
        }
    }
    if (target_idx < 0) return;

    auto& e = prefix_pool_[size_t(target_idx)];
    if (e.valid) {
        for (int32_t pg : e.global_pages) release_page(pg);
        e.global_pages.clear();
        e.tokens.clear();
        e.valid = false;
    }

    const int H_kv = GlimmerConfig::kNKVHead / tp_;
    const size_t local_row_elems   = size_t(H_kv) * 128ULL;
    const size_t local_layer_elems = size_t(GlimmerConfig::kSlidingWindow) * local_row_elems;
    const size_t local_total_bytes = size_t(GlimmerConfig::kLocalLayers) * 2ULL * local_layer_elems * sizeof(half);
    const size_t df2_total_bytes   = (df2_ && df2_->is_loaded()) ? df2_->kv_snapshot_bytes_per_rank() : 0;

    // Lazy-allocate GPU snapshot buffers once per pool slot (preserving >= 512 MiB VRAM headroom)
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
        if (!e.d_local_kv[r]) {
            size_t free_b = 0, tot_b = 0;
            Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
            if (free_b < local_total_bytes + df2_total_bytes + (512ULL << 20)) return;
            if (cudaMalloc(&e.d_local_kv[r], local_total_bytes) != cudaSuccess) {
                e.d_local_kv[r] = nullptr;
                return;
            }
        }
        if (want_df2 && df2_total_bytes > 0 && !e.d_df2_kv[r]) {
            size_t free_b = 0, tot_b = 0;
            Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
            if (free_b >= df2_total_bytes + (512ULL << 20)) {
                if (cudaMalloc(&e.d_df2_kv[r], df2_total_bytes) != cudaSuccess) {
                    e.d_df2_kv[r] = nullptr;
                }
            }
        }
    }

    // If saving mid-prefill at a non-page-aligned boundary, CoW-copy the partial tail page
    // so subsequent chunks writing to sl.pages[need_pages-1] never mutate the cached page.
    const int rem = L % GlimmerConfig::kKvPageSize;
    int32_t cow_tail_pg = -1;
    if (mid_prefill && rem > 0) {
        cow_tail_pg = alloc_one_page();
        if (cow_tail_pg < 0) return; // pool full -> skip mid-prefill cache save cleanly
        copy_global_partial_page(sl.pages[size_t(need_pages - 1)], cow_tail_pg, rem);
    }

    e.global_pages.resize(size_t(need_pages));
    for (int p = 0; p < need_pages; ++p) {
        if (p == need_pages - 1 && cow_tail_pg >= 0) {
            e.global_pages[size_t(p)] = cow_tail_pg; // already refcnt == 1 from alloc_one_page()
        } else {
            int32_t pg = sl.pages[size_t(p)];
            e.global_pages[size_t(p)] = pg;
            page_refcnt_[size_t(pg)]++;
        }
    }

    // Copy trailing <= 2048 active rows of all 39 local SWA ring buffers (in logical window order [0..win-1])
    const int win = std::min(L, GlimmerConfig::kSlidingWindow);
    const int start_ring = (L - win) & kLocalRingMask;
    const int n1 = std::min(win, kLocalRing - start_ring);
    const int n2 = win - n1;
    for (int r = 0; r < tp_; ++r) {
        const GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        const size_t slot_base = size_t(sid) * size_t(kLocalRing) * local_row_elems;
        for (int li = 0; li < GlimmerConfig::kLocalLayers; ++li) {
            half* dst_k = e.d_local_kv[r] + (size_t(li) * 2ULL) * local_layer_elems;
            half* dst_v = e.d_local_kv[r] + (size_t(li) * 2ULL + 1ULL) * local_layer_elems;
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                dst_k, s.d_local_k[li] + slot_base + size_t(start_ring) * local_row_elems,
                size_t(n1) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                dst_v, s.d_local_v[li] + slot_base + size_t(start_ring) * local_row_elems,
                size_t(n1) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
            if (n2 > 0) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    dst_k + size_t(n1) * local_row_elems, s.d_local_k[li] + slot_base,
                    size_t(n2) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    dst_v + size_t(n1) * local_row_elems, s.d_local_v[li] + slot_base,
                    size_t(n2) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
            }
        }
    }

    e.has_df2 = false;
    if (want_df2 && e.d_df2_kv[0] && (tp_ == 1 || e.d_df2_kv[1])) {
        df2_->save_kv_snapshot(e.d_df2_kv[0], tp_ == 2 ? e.d_df2_kv[1] : nullptr, L,
                               st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
        e.has_df2 = true;
    }

    e.tokens.assign(sl.history.begin(), sl.history.end());
    e.win_len   = win;
    e.last_used = ++prefix_lru_clock_;
    e.valid     = true;
}

int GlimmerEngine::try_restore_prefix(int sid, const int32_t* toks, int n, bool has_images) {
    last_prefix_hit_tokens_ = 0;
    if (!prefix_cache_enabled_ || has_images || n <= 64) return 0;
    auto& sl = slots_[size_t(sid)];
    if (sl.pos != 0 || !sl.pages.empty()) return 0;

    const bool need_df2 = (sid == 0 && df2_ && df2_->is_loaded());
    int best_idx = -1;
    int best_len = 0;
    for (int i = 0; i < int(prefix_pool_.size()); ++i) {
        const auto& e = prefix_pool_[size_t(i)];
        if (!e.valid) continue;
        if (need_df2 && !e.has_df2) continue;
        const int L = int(e.tokens.size());
        if (L <= best_len || L >= n) continue; // strict prefix: leave >= 1 token to score logits
        if (std::memcmp(e.tokens.data(), toks, size_t(L) * sizeof(int32_t)) == 0) {
            best_len = L;
            best_idx = i;
        }
    }
    if (best_idx < 0) return 0;

    auto& e = prefix_pool_[size_t(best_idx)];
    const int L      = best_len;
    const int n_full = L / GlimmerConfig::kKvPageSize;
    const int rem    = L % GlimmerConfig::kKvPageSize;

    // Allocate CoW page for partial tail (if any) BEFORE mutating slot state
    int32_t cow_pg = -1;
    if (rem > 0) {
        // Protect e from eviction while allocating 1 CoW page
        e.last_used = ++prefix_lru_clock_;
        cow_pg = alloc_one_page();
        if (cow_pg < 0) return 0;
        copy_global_partial_page(e.global_pages[size_t(n_full)], cow_pg, rem);
    }

    // Share all full global pages (zero-copy!) + attach CoW tail page
    sl.pages.reserve(size_t(n_full + (rem > 0 ? 1 : 0)));
    for (int p = 0; p < n_full; ++p) {
        int32_t pg = e.global_pages[size_t(p)];
        sl.pages.push_back(pg);
        page_refcnt_[size_t(pg)]++;
        page_active_cnt_[size_t(pg)]++;
    }
    if (rem > 0) {
        sl.pages.push_back(cow_pg);
        page_active_cnt_[size_t(cow_pg)]++;
    }

    // Restore trailing <= 2048 local SWA KV rows directly into exact (p & kLocalRingMask) positions
    const int H_kv = GlimmerConfig::kNKVHead / tp_;
    const size_t local_row_elems   = size_t(H_kv) * 128ULL;
    const size_t local_layer_elems = size_t(GlimmerConfig::kSlidingWindow) * local_row_elems;
    const int win = e.win_len;
    const int start_ring = (L - win) & kLocalRingMask;
    const int n1 = std::min(win, kLocalRing - start_ring);
    const int n2 = win - n1;
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        const size_t slot_base = size_t(sid) * size_t(kLocalRing) * local_row_elems;
        for (int li = 0; li < GlimmerConfig::kLocalLayers; ++li) {
            const half* src_k = e.d_local_kv[r] + (size_t(li) * 2ULL) * local_layer_elems;
            const half* src_v = e.d_local_kv[r] + (size_t(li) * 2ULL + 1ULL) * local_layer_elems;
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                s.d_local_k[li] + slot_base + size_t(start_ring) * local_row_elems, src_k,
                size_t(n1) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                s.d_local_v[li] + slot_base + size_t(start_ring) * local_row_elems, src_v,
                size_t(n1) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
            if (n2 > 0) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    s.d_local_k[li] + slot_base, src_k + size_t(n1) * local_row_elems,
                    size_t(n2) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    s.d_local_v[li] + slot_base, src_v + size_t(n1) * local_row_elems,
                    size_t(n2) * local_row_elems * sizeof(half), cudaMemcpyDeviceToDevice, s.stream));
            }
        }
        if (s.uploaded_slot == sid) { s.uploaded_slot = -1; s.uploaded_pages = 0; }
        if (sid < int(s.ragged_uploaded_pages.size())) s.ragged_uploaded_pages[size_t(sid)] = 0;
    }

    if (need_df2) {
        df2_->restore_kv_snapshot(e.d_df2_kv[0], tp_ == 2 ? e.d_df2_kv[1] : nullptr, L,
                                  st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
        df2_->reset_high_ids();
        df2_->register_high_ids(toks, L);
    }

    sl.pos = L;
    sl.history.assign(toks, toks + L);
    if (sid == 0) {
        suffix_.reset();
        for (int i = 0; i < L; ++i) suffix_.append(toks[i]);
    }
    e.last_used = ++prefix_lru_clock_;
    last_prefix_hit_tokens_ = L;
    prefix_cache_hits_++;
    prefix_cache_tokens_ += uint64_t(L);
    return L;
}

int GlimmerEngine::alloc_slot() {
    for (int i = 0; i < max_slots_; ++i) {
        if (!slots_[size_t(i)].active) {
            slots_[size_t(i)].active     = true;
            slots_[size_t(i)].has_images = false;
            slots_[size_t(i)].pos        = 0;
            slots_[size_t(i)].pages.clear();
            slots_[size_t(i)].history.clear();
            return i;
        }
    }
    return -1;
}

void GlimmerEngine::free_slot(int sid) {
    if (sid < 0 || sid >= max_slots_) return;
    auto& sl = slots_[size_t(sid)];
    if (sl.active && sl.pos >= 64 && !sl.has_images) {
        save_prefix_snapshot(sid, /*mid_prefill=*/false);
    }
    for (int32_t pg : sl.pages) {
        if (pg >= 0 && pg < max_pages_ && page_active_cnt_[size_t(pg)] > 0) {
            page_active_cnt_[size_t(pg)]--;
        }
        release_page(pg);
    }
    sl.pages.clear();
    sl.history.clear();
    sl.pos = 0;
    sl.has_images = false;
    sl.active = false;
    for (int r = 0; r < tp_; ++r) {
        if (st_[r].uploaded_slot == sid) {
            st_[r].uploaded_slot  = -1;
            st_[r].uploaded_pages = 0;
        }
        if (sid < int(st_[r].ragged_uploaded_pages.size())) {
            st_[r].ragged_uploaded_pages[size_t(sid)] = 0;
        }
    }
}

void GlimmerEngine::reset_slot(int sid) {
    if (sid < 0 || sid >= max_slots_) return;
    free_slot(sid);
    slots_[size_t(sid)].active = true;
}

bool GlimmerEngine::ensure_slot_pages(int sid, int needed_tokens) {
    auto& sl = slots_[size_t(sid)];
    const int need_pages = (needed_tokens + GlimmerConfig::kKvPageSize - 1) / GlimmerConfig::kKvPageSize;
    if (need_pages <= int(sl.pages.size())) return true;
    const int to_add = need_pages - int(sl.pages.size());
    std::vector<int32_t> newly_alloc;
    newly_alloc.reserve(size_t(to_add));
    for (int i = 0; i < to_add; ++i) {
        int32_t pg = alloc_one_page();
        if (pg < 0) {
            for (int32_t rp : newly_alloc) release_page(rp);
            return false;
        }
        newly_alloc.push_back(pg);
    }
    for (int32_t pg : newly_alloc) {
        page_active_cnt_[size_t(pg)]++;
        sl.pages.push_back(pg);
    }
    return true;
}

void GlimmerEngine::sync_page_table(int sid) {
    const auto& sl = slots_[size_t(sid)];
    const int n_pg = int(sl.pages.size());
    if (n_pg == 0) return;
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        if (s.uploaded_slot != sid) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_page_tbl, sl.pages.data(),
                size_t(n_pg) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
            s.uploaded_slot  = sid;
            s.uploaded_pages = n_pg;
        } else if (n_pg > s.uploaded_pages) {
            const int diff = n_pg - s.uploaded_pages;
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_page_tbl + s.uploaded_pages, sl.pages.data() + s.uploaded_pages,
                size_t(diff) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
            s.uploaded_pages = n_pg;
        }
    }
}

void GlimmerEngine::sync_ragged_page_table(int sid) {
    const auto& sl = slots_[size_t(sid)];
    const int n_pg = int(sl.pages.size());
    if (n_pg == 0) return;
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        const int prev = s.ragged_uploaded_pages[size_t(sid)];
        if (n_pg > prev) {
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            int32_t* dst = s.d_ragged_page_tbl + size_t(sid) * size_t(max_pages_) + prev;
            Q4_CUDA_CHECK(cudaMemcpyAsync(dst, sl.pages.data() + prev,
                size_t(n_pg - prev) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
            s.ragged_uploaded_pages[size_t(sid)] = n_pg;
        }
    }
}

void GlimmerEngine::enqueue_ar_and_prn(
    int r, int T, bool is_prefill,
    const float* post_w, const float* next_w,
    float* tap_ptr, int tap_stride, int tap_off,
    bool out_f16, bool out_xpk, bool out_i8_kpk
) {
    GlimmerRankState& s = st_[r];
    cudaStream_t st     = s.stream;
    if (tp_ == 2 && !is_prefill && T <= kMaxVerifyT && d_indep_flags_[r] &&
        (ar_mode_ == 1 || ar_mode_ == 4 || ar_mode_ == 5)) {
        if (ar_mode_ == 5) {
            if (out_f16) {
                k_glimmer_fused_tok_ar_prn_q6_g16<true><<<T, 256, 0, st>>>(
                    s.d_residual, s.d_delta, post_w, next_w, s.d_act, s.d_h_f16,
                    tap_ptr, tap_stride, tap_off,
                    ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, T);
            } else {
                k_glimmer_fused_tok_ar_prn_q6_g16<false><<<T, 256, 0, st>>>(
                    s.d_residual, s.d_delta, post_w, next_w, s.d_act, s.d_h_f16,
                    tap_ptr, tap_stride, tap_off,
                    ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, T);
            }
        } else if (ar_mode_ == 4) {
            if (out_f16) {
                k_glimmer_fused_tok_ar_prn_q6<true><<<T, 256, 0, st>>>(
                    s.d_residual, s.d_delta, post_w, next_w, s.d_act, s.d_h_f16,
                    tap_ptr, tap_stride, tap_off,
                    ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, T);
            } else {
                k_glimmer_fused_tok_ar_prn_q6<false><<<T, 256, 0, st>>>(
                    s.d_residual, s.d_delta, post_w, next_w, s.d_act, s.d_h_f16,
                    tap_ptr, tap_stride, tap_off,
                    ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, T);
            }
        } else {
            if (out_f16) {
                k_glimmer_fused_tok_ar_prn_q8<true><<<T, 256, 0, st>>>(
                    s.d_residual, s.d_delta, post_w, next_w, s.d_act, s.d_h_f16,
                    tap_ptr, tap_stride, tap_off,
                    ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, T);
            } else {
                k_glimmer_fused_tok_ar_prn_q8<false><<<T, 256, 0, st>>>(
                    s.d_residual, s.d_delta, post_w, next_w, s.d_act, s.d_h_f16,
                    tap_ptr, tap_stride, tap_off,
                    ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, T);
            }
        }
        return;
    }
    if (tp_ == 2 && !is_prefill && T == 1 && ar_mode_ == 2) {
        if (out_f16) {
            k_glimmer_phb_ar_post_res_prenorm_t1<<<1, 256, 0, st>>>(
                s.d_residual, s.d_delta, post_w, next_w, s.d_h_f16,
                tap_ptr, tap_off, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r);
        } else {
            k_glimmer_phb_ar_post_res_prenorm_t1_i8_g64<<<1, 256, 0, st>>>(
                s.d_residual, s.d_delta, post_w, next_w, s.d_act,
                tap_ptr, tap_off, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r);
        }
        return;
    }
    if (tp_ == 2) {
        const int cnt = T * GlimmerConfig::kEmbd;
        if (ar_mode_ == 2) {
            k_glimmer_phb_allreduce_f32_via_fp16<<<1, 512, 0, st>>>(
                s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, cnt);
        } else if (ar_mode_ == 1) {
            if (d_indep_flags_[r]) {
                k_glimmer_phb_allreduce_indep_q8<8><<<8, 256, 0, st>>>(
                    s.d_delta, ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, cnt);
            } else {
                k_glimmer_phb_allreduce_mcta_q8<<<4, 256, 0, st>>>(
                    s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], s.d_ar_arr, s.d_ar_peer, r, cnt);
            }
        } else if (ar_mode_ == 4 || ar_mode_ == 5) {
            k_glimmer_phb_allreduce_mcta_q6<<<4, 256, 0, st>>>(
                s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], s.d_ar_arr, s.d_ar_peer, r, cnt);
        } else if (ar_mode_ == 3) {
            k_glimmer_phb_allreduce_mcta_q5<<<4, 256, 0, st>>>(
                s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], s.d_ar_arr, s.d_ar_peer, r, cnt);
        } else {
            k_glimmer_phb_allreduce_mcta_q4<<<4, 256, 0, st>>>(
                s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], s.d_ar_arr, s.d_ar_peer, r, cnt);
        }
    }
    if (out_f16) {
        if (out_xpk && (T == 8 || T == 16 || T == 24 || T == 32)) {
            if (T == 8)       k_glimmer_post_res_prenorm_xpk<1><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_xpk, tap_ptr, tap_stride, tap_off);
            else if (T == 16) k_glimmer_post_res_prenorm_xpk<2><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_xpk, tap_ptr, tap_stride, tap_off);
            else if (T == 24) k_glimmer_post_res_prenorm_xpk<3><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_xpk, tap_ptr, tap_stride, tap_off);
            else              k_glimmer_post_res_prenorm_xpk<4><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_xpk, tap_ptr, tap_stride, tap_off);
        } else {
            k_glimmer_post_res_prenorm<<<T, 256, 0, st>>>(
                s.d_residual, s.d_delta, post_w, next_w, s.d_h_f16, tap_ptr, tap_stride, tap_off);
        }
    } else if (out_i8_kpk && (T == 8 || T == 16 || T == 24)) {
        if (T == 8)       k_glimmer_post_res_prenorm_i8_kpk<1><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_qpk, s.d_act.meta, tap_ptr, tap_stride, tap_off);
        else if (T == 16) k_glimmer_post_res_prenorm_i8_kpk<2><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_qpk, s.d_act.meta, tap_ptr, tap_stride, tap_off);
        else              k_glimmer_post_res_prenorm_i8_kpk<3><<<T, 256, 0, st>>>(s.d_residual, s.d_delta, post_w, next_w, s.d_qpk, s.d_act.meta, tap_ptr, tap_stride, tap_off);
    } else {
        k_glimmer_post_res_prenorm_i8_g64<<<T, 256, 0, st>>>(
            s.d_residual, s.d_delta, post_w, next_w, s.d_act, tap_ptr, tap_stride, tap_off);
    }
}

// =============================================================================
// Core Forward Pass Enqueue: T = 1 (CUDA-Graph capturable!)
// =============================================================================
void GlimmerEngine::enqueue_layers_t1(int r, bool record_taps) {
    const GlimmerRankGPU& gm = model_->gpu[r];
    GlimmerRankState& s      = st_[r];
    cudaStream_t st          = s.stream;
    const int H_q            = GlimmerConfig::kNHead / tp_;
    const int H_kv           = GlimmerConfig::kNKVHead / tp_;
    constexpr int split_k    = 12;

    const bool nv_qkv  = model_->use_nvfp4(kNvQkvGate);
    const bool nv_o    = model_->use_nvfp4(kNvOProj);
    const bool nv_gu   = model_->use_nvfp4(kNvMlpGU);
    const bool nv_down = model_->use_nvfp4(kNvMlpDown);
    const bool nv_lm   = model_->use_nvfp4(kNvLmHead);

    // GPU-resident NVFP4 emb lookup + Layer 0 input_layernorm -> FP16 or ActI8_G64!
    k_glimmer_emb_lookup_normed<<<1, 256, 0, st>>>(
        s.d_tok_ids, gm.d_emb_u8, gm.d_emb_sc, gm.d_emb_s2, s.d_residual);
    if (nv_qkv) {
        k_glimmer_rmsnorm_f32_to_f16<<<1, 256, 0, st>>>(
            s.d_residual, gm.layers[0].input_ln, s.d_h_f16, GlimmerConfig::kRmsEps);
    } else {
        k_glimmer_rmsnorm_f32_to_i8_g64<<<1, 256, 0, st>>>(
            s.d_residual, gm.layers[0].input_ln, s.d_act, GlimmerConfig::kRmsEps);
    }

    for (int il = 0; il < GlimmerConfig::kLayers; ++il) {
        const GlimmerLayerWeightsGPU& lw = gm.layers[il];
        const bool is_glob = GlimmerConfig::is_global(il);
        const int  li      = GlimmerConfig::local_idx(il);
        const int  gi      = GlimmerConfig::global_idx(il);

        // 1. Fused QKV + Gate projection
        if (nv_qkv) launch_gemm_nvfp4_mma<0>(lw.qkv_gate_nv, s.d_h_f16, s.d_qkv_gate, 1, st);
        else        launch_gemm_u4s8_mma<0>(lw.qkv_gate,     s.d_act,   s.d_qkv_gate, 1, st);

        // 2. QK weightless RMSNorm + 3.87 scale + Local RoPE + KV Store + Tensor-Core GQA-16:1 Attn
        if (tp_ == 1) {
            if (!is_glob) {
                k_glimmer_qk_prep_store<1, true, GlimmerStepPacket><<<dim3(H_q + H_kv, 1), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_step_pkt);
                k_glimmer_attn_tc_splitk<1, true, 1, GlimmerStepPacket><<<dim3(H_kv, split_k, 1), 32, 0, st>>>(
                    s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_step_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            } else {
                k_glimmer_qk_prep_store<1, false, GlimmerStepPacket><<<dim3(H_q + H_kv, 1), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, s.d_step_pkt);
                k_glimmer_attn_tc_splitk<1, false, 1, GlimmerStepPacket><<<dim3(H_kv, split_k, 1), 32, 0, st>>>(
                    s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, s.d_step_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            }
            if (nv_o) {
                k_glimmer_attn_merge_gate_f16<1><<<dim3(H_q, 1), 128, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
            } else {
                k_glimmer_attn_merge_gate_i8_g64<1><<<dim3(H_q, 1), 64, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
            }
        } else {
            if (!is_glob) {
                k_glimmer_qk_prep_store<2, true, GlimmerStepPacket><<<dim3(H_q + H_kv, 1), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_step_pkt);
                k_glimmer_attn_tc_splitk<2, true, 1, GlimmerStepPacket><<<dim3(H_kv, split_k, 1), 32, 0, st>>>(
                    s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_step_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            } else {
                k_glimmer_qk_prep_store<2, false, GlimmerStepPacket><<<dim3(H_q + H_kv, 1), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, s.d_step_pkt);
                k_glimmer_attn_tc_splitk<2, false, 1, GlimmerStepPacket><<<dim3(H_kv, split_k, 1), 32, 0, st>>>(
                    s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, s.d_step_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            }
            if (nv_o) {
                k_glimmer_attn_merge_gate_f16<2><<<dim3(H_q, 1), 128, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
            } else {
                k_glimmer_attn_merge_gate_i8_g64<2><<<dim3(H_q, 1), 64, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
            }
        }

        // 3. O_proj -> [TP=2 fused AllReduce] + Post-Attn-Norm + Residual + Pre-FFN-Norm
        if (nv_o) launch_gemm_nvfp4_mma<0>(lw.o_proj_nv, s.d_attn_f16, s.d_delta, 1, st);
        else      launch_gemm_u4s8_mma<0>(lw.o_proj,     s.d_act,      s.d_delta, 1, st);
        enqueue_ar_and_prn(r, 1, /*is_prefill=*/false, lw.post_attn_ln, lw.pre_ffn_ln, nullptr, 0, 0, nv_gu);

        // 4. Fused MLP Gate+Up+SiLU -> MLP Down
        if (lw.mlp_u3) {
            k_mlp_gate_up_silu_u3s8_mma_sk4<1><<<lw.mlp_gate_u3.rows / 16, 128, 0, st>>>(
                lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, 1);
            quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, 1, lw.mlp_down_u3.cols, st);
            k_gemm_u3s8_mma_2mt_sk4<1, 0><<<(lw.mlp_down_u3.rows + 31) / 32, 128, 0, st>>>(
                lw.mlp_down_u3, s.d_act_mlp, s.d_delta, 1);
        } else {
            if (nv_gu) launch_mlp_gate_up_silu_nvfp4_mma(lw.mlp_gate_nv, lw.mlp_up_nv, s.d_h_f16, s.d_mlp_mid, 1, st);
            else       launch_mlp_gate_up_silu_u4s8_mma(lw.mlp_gate,     lw.mlp_up,    s.d_act,   s.d_mlp_mid, 1, st);
            if (nv_down) {
                launch_gemm_nvfp4_mma<0>(lw.mlp_down_nv, s.d_mlp_mid, s.d_delta, 1, st);
            } else {
                quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, 1, lw.mlp_down.cols, st);
                launch_gemm_u4s8_mma<0>(lw.mlp_down, s.d_act_mlp, s.d_delta, 1, st);
            }
        }

        // 5. [TP=2 fused AllReduce] + Post-FFN-Norm + Residual + Optional Tap + Next Pre-Norm
        const bool next_f16 = (il + 1 < GlimmerConfig::kLayers) ? nv_qkv : nv_lm;
        const float* next_w = (il + 1 < GlimmerConfig::kLayers) ? gm.layers[il + 1].input_ln : gm.final_norm;
        const int tap_idx   = record_taps ? tap_slot_for_layer(il) : -1;
        float* tap_ptr      = (tap_idx >= 0) ? s.d_taps : nullptr;
        const int tap_off   = (tap_idx >= 0) ? (tap_idx * GlimmerConfig::kEmbd) : 0;

        enqueue_ar_and_prn(r, 1, /*is_prefill=*/false, lw.post_ffn_ln, next_w,
                           tap_ptr, GlimmerConfig::kDf2NumTaps * GlimmerConfig::kEmbd, tap_off, next_f16);
    }

    // 6. Sharded LM Head
    if (nv_lm) launch_gemm_nvfp4_mma<1>(gm.lm_head_nv, s.d_h_f16, s.d_logits, 1, st);
    else       launch_gemm_u4s8_mma<1>(gm.lm_head,     s.d_act,   s.d_logits, 1, st);

    // 7. Fast GPU argmax over local vocab shard
    k_glimmer_argmax_stage1<<<dim3(64, 1), 256, 0, st>>>(
        s.d_logits, s.d_argmax_blk_v, s.d_argmax_blk_i, gm.lm_rows, gm.lm_row_offset);
    k_glimmer_argmax_stage2<<<1, 64, 0, st>>>(
        s.d_argmax_blk_v, s.d_argmax_blk_i, s.d_argmax_v, s.d_argmax_i);
}

template <int TP>
static void prefill_global(GlimmerRankState& s, int gi, int T, int pos_base, int slot_id, bool tc) {
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP;
    constexpr int H_q = GlimmerConfig::kNHead / TP;
    if (!tc) {
        k_glimmer_attn_prefill_gated_f16<TP, false><<<dim3(2 * H_kv, T), 256, 0, s.stream>>>(
            s.d_q_buf, s.d_qkv_gate, nullptr, nullptr,
            s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
            s.d_page_tbl, pos_base, slot_id, s.d_attn_f16);
        return;
    }

    constexpr int warps = 4;
    const dim3 grid(H_kv, kPrefillSplits, (T + warps - 1) / warps);
    k_glimmer_attn_tc_splitk<TP, false, warps, GlimmerBatchPacket><<<grid, warps * 32, 0, s.stream>>>(
        s.d_q_buf, nullptr, nullptr,
        s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
        s.d_page_tbl, s.d_batch_pkt, s.d_split_o, s.d_split_m, s.d_split_l, kPrefillSplits);
    k_glimmer_attn_merge_gate_f16<TP><<<dim3(H_q, T), 128, 0, s.stream>>>(
        s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, kPrefillSplits);
}

// =============================================================================
// Core Forward Pass Enqueue: T = 2..24 (Verify, Graph-safe!) & T = 1..512 (Prefill)
// =============================================================================
void GlimmerEngine::enqueue_layers_batch(int r, int T, bool is_prefill, bool record_taps, int pos_base, int slot_id, bool fused_greedy_lm) {
    const GlimmerRankGPU& gm = model_->gpu[r];
    GlimmerRankState& s      = st_[r];
    cudaStream_t st          = s.stream;
    const int H_q            = GlimmerConfig::kNHead / tp_;
    const int H_kv           = GlimmerConfig::kNKVHead / tp_;
    constexpr int split_k    = 12;

    const bool nv_qkv  = model_->use_nvfp4(kNvQkvGate);
    const bool nv_o    = model_->use_nvfp4(kNvOProj);
    const bool nv_gu   = model_->use_nvfp4(kNvMlpGU);
    const bool nv_down = model_->use_nvfp4(kNvMlpDown);
    const bool nv_lm   = model_->use_nvfp4(kNvLmHead);

    const bool fused_xpk = (!is_prefill && tp_ == 1 && nvfp4_use_f16_acc() && nvfp4_use_kpack() &&
                            (T == 8 || T == 16 || T == 24 || T == 32));
    const bool can_i8_kpk = (!is_prefill && tp_ == 1 && (T == 8 || T == 16 || T == 24));
    const bool kpk_qkv    = can_i8_kpk && !nv_qkv;
    const bool kpk_o      = can_i8_kpk && !nv_o;
    const bool fused_i8_kpk = can_i8_kpk && !nv_gu && !nv_down;
    const bool kpk_lm     = can_i8_kpk && !nv_lm && !fused_greedy_lm;
    if (!is_prefill) {
        k_glimmer_emb_lookup_normed<<<T, 256, 0, st>>>(
            s.d_tok_ids, gm.d_emb_u8, gm.d_emb_sc, gm.d_emb_s2, s.d_residual);
    }
    if (nv_qkv) {
        k_glimmer_rmsnorm_f32_to_f16<<<T, 256, 0, st>>>(
            s.d_residual, gm.layers[0].input_ln, s.d_h_f16, GlimmerConfig::kRmsEps);
        if (fused_xpk) launch_pack_x_f16_nvfp4(s.d_h_f16, s.d_xpk, T, GlimmerConfig::kEmbd, st);
    } else if (kpk_qkv) {
        if (T == 8)       k_glimmer_rmsnorm_f32_to_i8_kpk<1><<<T, 256, 0, st>>>(s.d_residual, gm.layers[0].input_ln, s.d_qpk, s.d_act.meta, GlimmerConfig::kRmsEps);
        else if (T == 16) k_glimmer_rmsnorm_f32_to_i8_kpk<2><<<T, 256, 0, st>>>(s.d_residual, gm.layers[0].input_ln, s.d_qpk, s.d_act.meta, GlimmerConfig::kRmsEps);
        else              k_glimmer_rmsnorm_f32_to_i8_kpk<3><<<T, 256, 0, st>>>(s.d_residual, gm.layers[0].input_ln, s.d_qpk, s.d_act.meta, GlimmerConfig::kRmsEps);
    } else {
        k_glimmer_rmsnorm_f32_to_i8_g64<<<T, 256, 0, st>>>(
            s.d_residual, gm.layers[0].input_ln, s.d_act, GlimmerConfig::kRmsEps);
    }

    for (int il = 0; il < GlimmerConfig::kLayers; ++il) {
        const GlimmerLayerWeightsGPU& lw = gm.layers[il];
        const bool is_glob = GlimmerConfig::is_global(il);
        const int  li      = GlimmerConfig::local_idx(il);
        const int  gi      = GlimmerConfig::global_idx(il);

        // 1. Fused QKV + Gate
        uint2* xpk = (!is_prefill && T >= 2 && T <= kMaxVerifyT) ? s.d_xpk : nullptr;
        if (nv_qkv) {
            launch_gemm_nvfp4_mma<0>(lw.qkv_gate_nv, s.d_h_f16, s.d_qkv_gate, T, st, xpk, fused_xpk);
        } else if (kpk_qkv) {
            const int blocks = (lw.qkv_gate.rows + 31) / 32;
            if (T == 8)       k_gemm_u4s8_mma_2mt_sk4_kpk<1, 0><<<blocks, 128, 0, st>>>(lw.qkv_gate, s.d_qpk, s.d_act.meta, s.d_qkv_gate, T);
            else if (T == 16) k_gemm_u4s8_mma_2mt_sk4_kpk<2, 0><<<blocks, 128, 0, st>>>(lw.qkv_gate, s.d_qpk, s.d_act.meta, s.d_qkv_gate, T);
            else              k_gemm_u4s8_mma_2mt_sk4_kpk<3, 0><<<blocks, 128, 0, st>>>(lw.qkv_gate, s.d_qpk, s.d_act.meta, s.d_qkv_gate, T);
        } else {
            launch_gemm_u4s8_mma<0>(lw.qkv_gate, s.d_act, s.d_qkv_gate, T, st);
        }

        // 2. QK Prep + Store + Attention + Gated Epilogue
        if (tp_ == 1) {
            if (!is_glob) {
                k_glimmer_qk_prep_store<1, true, GlimmerBatchPacket><<<dim3(H_q + H_kv, T), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_batch_pkt);
                if (is_prefill) {
                    k_glimmer_attn_prefill_gated_f16<1, true><<<dim3(2 * H_kv, T), 256, 0, st>>>(
                        s.d_q_buf, s.d_qkv_gate, s.d_local_k[li], s.d_local_v[li],
                        nullptr, nullptr, nullptr, nullptr, nullptr, pos_base, slot_id, s.d_attn_f16);
                    if (!nv_o) quantize_f16_to_i8_g64(s.d_attn_f16, s.d_act, T, lw.o_proj.cols, st);
                } else {
                    if (T >= 4) {
                        k_glimmer_attn_tc_splitk<1, true, 4, GlimmerBatchPacket><<<dim3(H_kv, split_k, (T + 3) / 4), 128, 0, st>>>(
                            s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                            nullptr, nullptr, nullptr, nullptr, nullptr, s.d_batch_pkt,
                            s.d_split_o, s.d_split_m, s.d_split_l, split_k);
                    } else {
                        k_glimmer_attn_tc_splitk<1, true, 2, GlimmerBatchPacket><<<dim3(H_kv, split_k, (T + 1) / 2), 64, 0, st>>>(
                            s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                            nullptr, nullptr, nullptr, nullptr, nullptr, s.d_batch_pkt,
                            s.d_split_o, s.d_split_m, s.d_split_l, split_k);
                    }
                    if (nv_o) {
                        if (fused_xpk) {
                            if (T == 8)       k_glimmer_attn_merge_gate_xpk<1, 1><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                            else if (T == 16) k_glimmer_attn_merge_gate_xpk<1, 2><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                            else if (T == 24) k_glimmer_attn_merge_gate_xpk<1, 3><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                            else              k_glimmer_attn_merge_gate_xpk<1, 4><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                        } else {
                            k_glimmer_attn_merge_gate_f16<1><<<dim3(H_q, T), 128, 0, st>>>(
                                s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
                        }
                    } else if (kpk_o) {
                        if (T == 8)       k_glimmer_attn_merge_gate_i8_kpk<1, 1><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_qpk, s.d_act.meta, split_k);
                        else if (T == 16) k_glimmer_attn_merge_gate_i8_kpk<1, 2><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_qpk, s.d_act.meta, split_k);
                        else              k_glimmer_attn_merge_gate_i8_kpk<1, 3><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_qpk, s.d_act.meta, split_k);
                    } else {
                        k_glimmer_attn_merge_gate_i8_g64<1><<<dim3(H_q, T), 64, 0, st>>>(
                            s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
                    }
                }
            } else {
                k_glimmer_qk_prep_store<1, false, GlimmerBatchPacket><<<dim3(H_q + H_kv, T), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, s.d_batch_pkt);
                if (is_prefill) {
                    prefill_global<1>(s, gi, T, pos_base, slot_id, tc_prefill_);
                    if (!nv_o) quantize_f16_to_i8_g64(s.d_attn_f16, s.d_act, T, lw.o_proj.cols, st);
                } else {
                    if (T >= 4) {
                        k_glimmer_attn_tc_splitk<1, false, 4, GlimmerBatchPacket><<<dim3(H_kv, split_k, (T + 3) / 4), 128, 0, st>>>(
                            s.d_q_buf, nullptr, nullptr,
                            s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                            s.d_page_tbl, s.d_batch_pkt,
                            s.d_split_o, s.d_split_m, s.d_split_l, split_k);
                    } else {
                        k_glimmer_attn_tc_splitk<1, false, 2, GlimmerBatchPacket><<<dim3(H_kv, split_k, (T + 1) / 2), 64, 0, st>>>(
                            s.d_q_buf, nullptr, nullptr,
                            s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                            s.d_page_tbl, s.d_batch_pkt,
                            s.d_split_o, s.d_split_m, s.d_split_l, split_k);
                    }
                    if (nv_o) {
                        if (fused_xpk) {
                            if (T == 8)       k_glimmer_attn_merge_gate_xpk<1, 1><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                            else if (T == 16) k_glimmer_attn_merge_gate_xpk<1, 2><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                            else if (T == 24) k_glimmer_attn_merge_gate_xpk<1, 3><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                            else              k_glimmer_attn_merge_gate_xpk<1, 4><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_xpk, split_k);
                        } else {
                            k_glimmer_attn_merge_gate_f16<1><<<dim3(H_q, T), 128, 0, st>>>(
                                s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
                        }
                    } else if (kpk_o) {
                        if (T == 8)       k_glimmer_attn_merge_gate_i8_kpk<1, 1><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_qpk, s.d_act.meta, split_k);
                        else if (T == 16) k_glimmer_attn_merge_gate_i8_kpk<1, 2><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_qpk, s.d_act.meta, split_k);
                        else              k_glimmer_attn_merge_gate_i8_kpk<1, 3><<<dim3(H_q, T), 64, 0, st>>>(s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_qpk, s.d_act.meta, split_k);
                    } else {
                        k_glimmer_attn_merge_gate_i8_g64<1><<<dim3(H_q, T), 64, 0, st>>>(
                            s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
                    }
                }
            }
        } else {
            if (!is_glob) {
                k_glimmer_qk_prep_store<2, true, GlimmerBatchPacket><<<dim3(H_q + H_kv, T), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_batch_pkt);
                if (is_prefill) {
                    k_glimmer_attn_prefill_gated_f16<2, true><<<dim3(2 * H_kv, T), 256, 0, st>>>(
                        s.d_q_buf, s.d_qkv_gate, s.d_local_k[li], s.d_local_v[li],
                        nullptr, nullptr, nullptr, nullptr, nullptr, pos_base, slot_id, s.d_attn_f16);
                    if (!nv_o) quantize_f16_to_i8_g64(s.d_attn_f16, s.d_act, T, lw.o_proj.cols, st);
                } else {
                    k_glimmer_attn_tc_splitk<2, true, 2, GlimmerBatchPacket><<<dim3(H_kv, split_k, (T + 1) / 2), 64, 0, st>>>(
                        s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                        nullptr, nullptr, nullptr, nullptr, nullptr, s.d_batch_pkt,
                        s.d_split_o, s.d_split_m, s.d_split_l, split_k);
                    if (nv_o) {
                        k_glimmer_attn_merge_gate_f16<2><<<dim3(H_q, T), 128, 0, st>>>(
                            s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
                    } else {
                        k_glimmer_attn_merge_gate_i8_g64<2><<<dim3(H_q, T), 64, 0, st>>>(
                            s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
                    }
                }
            } else {
                k_glimmer_qk_prep_store<2, false, GlimmerBatchPacket><<<dim3(H_q + H_kv, T), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, s.d_batch_pkt);
                if (is_prefill) {
                    prefill_global<2>(s, gi, T, pos_base, slot_id, tc_prefill_);
                    if (!nv_o) quantize_f16_to_i8_g64(s.d_attn_f16, s.d_act, T, lw.o_proj.cols, st);
                } else {
                    k_glimmer_attn_tc_splitk<2, false, 2, GlimmerBatchPacket><<<dim3(H_kv, split_k, (T + 1) / 2), 64, 0, st>>>(
                        s.d_q_buf, nullptr, nullptr,
                        s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                        s.d_page_tbl, s.d_batch_pkt,
                        s.d_split_o, s.d_split_m, s.d_split_l, split_k);
                    if (nv_o) {
                        k_glimmer_attn_merge_gate_f16<2><<<dim3(H_q, T), 128, 0, st>>>(
                            s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
                    } else {
                        k_glimmer_attn_merge_gate_i8_g64<2><<<dim3(H_q, T), 64, 0, st>>>(
                            s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
                    }
                }
            }
        }

        // 3. O_proj + [TP=2 Fused AR+PostNorm+Res+PreNorm]
        if (nv_o) {
            launch_gemm_nvfp4_mma<0>(lw.o_proj_nv, s.d_attn_f16, s.d_delta, T, st, xpk, fused_xpk);
        } else if (kpk_o) {
            const int blocks = (lw.o_proj.rows + 31) / 32;
            if (T == 8)       k_gemm_u4s8_mma_2mt_sk4_kpk<1, 0><<<blocks, 128, 0, st>>>(lw.o_proj, s.d_qpk, s.d_act.meta, s.d_delta, T);
            else if (T == 16) k_gemm_u4s8_mma_2mt_sk4_kpk<2, 0><<<blocks, 128, 0, st>>>(lw.o_proj, s.d_qpk, s.d_act.meta, s.d_delta, T);
            else              k_gemm_u4s8_mma_2mt_sk4_kpk<3, 0><<<blocks, 128, 0, st>>>(lw.o_proj, s.d_qpk, s.d_act.meta, s.d_delta, T);
        } else {
            launch_gemm_u4s8_mma<0>(lw.o_proj, s.d_act, s.d_delta, T, st);
        }
        enqueue_ar_and_prn(r, T, is_prefill, lw.post_attn_ln, lw.pre_ffn_ln, nullptr, 0, 0, nv_gu, fused_xpk && nv_gu, fused_i8_kpk);

        // 4. Fused MLP Gate+Up+SiLU -> MLP Down + [TP=2 Fused AR+PostNorm+Res+Tap+PreNorm]
        const bool fused_mlp_xpk = (fused_xpk && nv_gu && nv_down);
        if (lw.mlp_u3) {
            if (fused_i8_kpk) {
                const int blocks_dn = (lw.mlp_down_u3.rows + 31) / 32;
                if (T == 8) {
                    k_mlp_gu_silu_u3_4w_nosk_kpk<1><<<lw.mlp_gate_u3.rows / 64, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_qpk, s.d_act.meta, s.d_qpk_mlp, s.d_act_mlp.meta, T);
                    k_gemm_u3s8_mma_2mt_sk4_kpk<1, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_qpk_mlp, s.d_act_mlp.meta, s.d_delta, T);
                } else if (T == 16) {
                    k_mlp_gu_silu_u3_4w_nosk_kpk<2><<<lw.mlp_gate_u3.rows / 64, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_qpk, s.d_act.meta, s.d_qpk_mlp, s.d_act_mlp.meta, T);
                    k_gemm_u3s8_mma_2mt_sk4_kpk<2, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_qpk_mlp, s.d_act_mlp.meta, s.d_delta, T);
                } else {
                    k_mlp_gu_silu_u3_4w_nosk_kpk<3><<<lw.mlp_gate_u3.rows / 64, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_qpk, s.d_act.meta, s.d_qpk_mlp, s.d_act_mlp.meta, T);
                    k_gemm_u3s8_mma_2mt_sk4_kpk<3, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_qpk_mlp, s.d_act_mlp.meta, s.d_delta, T);
                }
            } else if (!is_prefill && T <= 24) {
                const int blocks_dn = (lw.mlp_down_u3.rows + 31) / 32;
                if (T <= 8) {
                    k_mlp_gate_up_silu_u3s8_mma_sk4<1><<<lw.mlp_gate_u3.rows / 16, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, T);
                    quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T, lw.mlp_down_u3.cols, st);
                    k_gemm_u3s8_mma_2mt_sk4<1, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, s.d_delta, T);
                } else if (T <= 16) {
                    k_mlp_gate_up_silu_u3s8_mma_sk4<2><<<lw.mlp_gate_u3.rows / 16, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, T);
                    quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T, lw.mlp_down_u3.cols, st);
                    k_gemm_u3s8_mma_2mt_sk4<2, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, s.d_delta, T);
                } else {
                    k_mlp_gate_up_silu_u3s8_mma_sk4<3><<<lw.mlp_gate_u3.rows / 16, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, T);
                    quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T, lw.mlp_down_u3.cols, st);
                    k_gemm_u3s8_mma_2mt_sk4<3, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, s.d_delta, T);
                }
            } else {
                const dim3 grid_gu((lw.mlp_gate_u3.rows + 31) / 32, (T + 63) / 64);
                k_mlp_gate_up_silu_u3s8_mma_prefill<<<grid_gu, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, T);
                quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T, lw.mlp_down_u3.cols, st);
                const dim3 grid_dn((lw.mlp_down_u3.rows + 63) / 64, (T + 63) / 64);
                k_gemm_u3s8_mma_prefill<0><<<grid_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, s.d_delta, T);
            }
        } else {
            if (nv_gu) {
                if (fused_mlp_xpk) {
                    launch_mlp_gate_up_silu_nvfp4_mma_to_xpk(lw.mlp_gate_nv, lw.mlp_up_nv, s.d_xpk, s.d_xpk_mlp, T, st);
                } else {
                    launch_mlp_gate_up_silu_nvfp4_mma(lw.mlp_gate_nv, lw.mlp_up_nv, s.d_h_f16, s.d_mlp_mid, T, st, xpk, fused_xpk);
                    if (!nv_down) quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T, lw.mlp_down.cols, st);
                }
            } else if (fused_i8_kpk) {
                if (T == 8)       k_mlp_gu_silu_i8_4w_nosk_kpk<1><<<lw.mlp_gate.rows / 64, 128, 0, st>>>(lw.mlp_gate, lw.mlp_up, s.d_qpk, s.d_act.meta, s.d_qpk_mlp, s.d_act_mlp.meta, T);
                else if (T == 16) k_mlp_gu_silu_i8_4w_nosk_kpk<2><<<lw.mlp_gate.rows / 64, 128, 0, st>>>(lw.mlp_gate, lw.mlp_up, s.d_qpk, s.d_act.meta, s.d_qpk_mlp, s.d_act_mlp.meta, T);
                else              k_mlp_gu_silu_i8_4w_nosk_kpk<3><<<lw.mlp_gate.rows / 64, 128, 0, st>>>(lw.mlp_gate, lw.mlp_up, s.d_qpk, s.d_act.meta, s.d_qpk_mlp, s.d_act_mlp.meta, T);
            } else {
                if (!is_prefill && !nv_down) {
                    launch_mlp_gate_up_silu_to_i8_g64(lw.mlp_gate, lw.mlp_up, s.d_act, s.d_mlp_mid, s.d_act_mlp, T, st);
                } else {
                    launch_mlp_gate_up_silu_u4s8_mma(lw.mlp_gate, lw.mlp_up, s.d_act, s.d_mlp_mid, T, st);
                    if (!nv_down) quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T, lw.mlp_down.cols, st);
                }
            }
            if (nv_down) {
                launch_gemm_nvfp4_mma<0>(lw.mlp_down_nv, s.d_mlp_mid, s.d_delta, T, st, fused_mlp_xpk ? s.d_xpk_mlp : xpk, fused_mlp_xpk);
            } else if (fused_i8_kpk) {
                const int blocks = (lw.mlp_down.rows + 31) / 32;
                if (T == 8)       k_gemm_u4s8_mma_2mt_sk4_kpk<1, 0><<<blocks, 128, 0, st>>>(lw.mlp_down, s.d_qpk_mlp, s.d_act_mlp.meta, s.d_delta, T);
                else if (T == 16) k_gemm_u4s8_mma_2mt_sk4_kpk<2, 0><<<blocks, 128, 0, st>>>(lw.mlp_down, s.d_qpk_mlp, s.d_act_mlp.meta, s.d_delta, T);
                else              k_gemm_u4s8_mma_2mt_sk4_kpk<3, 0><<<blocks, 128, 0, st>>>(lw.mlp_down, s.d_qpk_mlp, s.d_act_mlp.meta, s.d_delta, T);
            } else {
                launch_gemm_u4s8_mma<0>(lw.mlp_down, s.d_act_mlp, s.d_delta, T, st);
            }
        }

        const bool next_f16    = (il + 1 < GlimmerConfig::kLayers) ? nv_qkv : nv_lm;
        const bool next_i8_kpk = (il + 1 < GlimmerConfig::kLayers) ? kpk_qkv : kpk_lm;
        const float* next_w = (il + 1 < GlimmerConfig::kLayers) ? gm.layers[il + 1].input_ln : gm.final_norm;
        const int tap_idx   = record_taps ? tap_slot_for_layer(il) : -1;
        float* tap_ptr      = (tap_idx >= 0) ? s.d_taps : nullptr;
        const int tap_off   = (tap_idx >= 0) ? (tap_idx * GlimmerConfig::kEmbd) : 0;
        enqueue_ar_and_prn(r, T, is_prefill, lw.post_ffn_ln, next_w,
                           tap_ptr, GlimmerConfig::kDf2NumTaps * GlimmerConfig::kEmbd, tap_off, next_f16, fused_xpk && next_f16, next_i8_kpk);
    }

    // For verify (T <= kMaxVerifyT): run fused greedy LM head argmax (ZERO d_logits/tanh!) or full logits for stochastic
    if (!is_prefill) {
        uint2* xpk_lm = (T >= 2 && T <= kMaxVerifyT) ? s.d_xpk : nullptr;
        if (fused_greedy_lm) {
            if (nv_lm) launch_gemm_nvfp4_mma<3>(gm.lm_head_nv, s.d_h_f16, s.d_argmax_packed, T, st, xpk_lm, fused_xpk);
            else       launch_gemm_u4s8_mma<3>(gm.lm_head,     s.d_act,   s.d_argmax_packed, T, st);
        } else {
            if (nv_lm) {
                launch_gemm_nvfp4_mma<1>(gm.lm_head_nv, s.d_h_f16, s.d_logits, T, st, xpk_lm, fused_xpk);
            } else if (kpk_lm) {
                const int blocks = (gm.lm_head.rows + 31) / 32;
                if (T == 8)       k_gemm_u4s8_mma_2mt_sk4_kpk<1, 1><<<blocks, 128, 0, st>>>(gm.lm_head, s.d_qpk, s.d_act.meta, s.d_logits, T);
                else if (T == 16) k_gemm_u4s8_mma_2mt_sk4_kpk<2, 1><<<blocks, 128, 0, st>>>(gm.lm_head, s.d_qpk, s.d_act.meta, s.d_logits, T);
                else              k_gemm_u4s8_mma_2mt_sk4_kpk<3, 1><<<blocks, 128, 0, st>>>(gm.lm_head, s.d_qpk, s.d_act.meta, s.d_logits, T);
            } else {
                launch_gemm_u4s8_mma<1>(gm.lm_head, s.d_act, s.d_logits, T, st);
            }
            // Graph-captured exact vocab stats (max + sum_exp + top-128) + tiny pinned D2H!
            k_glimmer_vocab_stats_topk_s1<<<dim3(kVocabStatChunks, T), 256, 0, st>>>(
                s.d_logits, gm.lm_rows, gm.lm_row_offset, s.d_batch_pkt,
                s.d_vs_blk_max, s.d_vs_blk_sum, s.d_vs_blk_v, s.d_vs_blk_i);
            k_glimmer_vocab_stats_topk_s2<<<T, 256, 0, st>>>(
                s.d_logits, gm.lm_rows, gm.lm_row_offset, s.d_batch_pkt, s.d_vs_draft_id,
                s.d_vs_blk_max, s.d_vs_blk_sum, s.d_vs_blk_v, s.d_vs_blk_i,
                s.d_vs_max, s.d_vs_sum, s.d_vs_draft_l, s.d_vs_top_v, s.d_vs_top_i);
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_vs_max, s.d_vs_max, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_vs_sum, s.d_vs_sum, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_vs_draft_l, s.d_vs_draft_l, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_vs_top_v, s.d_vs_top_v,
                size_t(T) * kVocabFinalTopK * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_vs_top_i, s.d_vs_top_i,
                size_t(T) * kVocabFinalTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        }
    }
}

void GlimmerEngine::capture_graph_t1() {
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed));
        enqueue_layers_t1(r, /*record_taps=*/true);
        cudaGraph_t graph = nullptr;
        Q4_CUDA_CHECK(cudaStreamEndCapture(s.stream, &graph));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&s.graph_t1, graph, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

void GlimmerEngine::capture_graph_verify(int T, bool fused_greedy_lm) {
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed));
        enqueue_layers_batch(r, T, /*is_prefill=*/false, /*record_taps=*/true, 0, 0, fused_greedy_lm);
        cudaGraph_t graph = nullptr;
        Q4_CUDA_CHECK(cudaStreamEndCapture(s.stream, &graph));
        cudaGraphExec_t& dst_g = fused_greedy_lm ? s.graph_verify_greedy[T] : s.graph_verify[T];
        Q4_CUDA_CHECK(cudaGraphInstantiate(&dst_g, graph, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

void GlimmerEngine::enqueue_layers_ragged(int r, int B) {
    const GlimmerRankGPU& gm = model_->gpu[r];
    GlimmerRankState& s      = st_[r];
    cudaStream_t st          = s.stream;
    const int H_q            = GlimmerConfig::kNHead / tp_;
    const int H_kv           = GlimmerConfig::kNKVHead / tp_;
    constexpr int split_k    = 12;

    const bool nv_qkv  = model_->use_nvfp4(kNvQkvGate);
    const bool nv_o    = model_->use_nvfp4(kNvOProj);
    const bool nv_gu   = model_->use_nvfp4(kNvMlpGU);
    const bool nv_down = model_->use_nvfp4(kNvMlpDown);
    const bool nv_lm   = model_->use_nvfp4(kNvLmHead);

    k_glimmer_emb_lookup_normed<<<B, 256, 0, st>>>(
        s.d_tok_ids, gm.d_emb_u8, gm.d_emb_sc, gm.d_emb_s2, s.d_residual);
    if (nv_qkv) {
        k_glimmer_rmsnorm_f32_to_f16<<<B, 256, 0, st>>>(
            s.d_residual, gm.layers[0].input_ln, s.d_h_f16, GlimmerConfig::kRmsEps);
    } else {
        k_glimmer_rmsnorm_f32_to_i8_g64<<<B, 256, 0, st>>>(
            s.d_residual, gm.layers[0].input_ln, s.d_act, GlimmerConfig::kRmsEps);
    }

    for (int il = 0; il < GlimmerConfig::kLayers; ++il) {
        const GlimmerLayerWeightsGPU& lw = gm.layers[il];
        const bool is_glob = GlimmerConfig::is_global(il);
        const int  li      = GlimmerConfig::local_idx(il);
        const int  gi      = GlimmerConfig::global_idx(il);

        if (nv_qkv) launch_gemm_nvfp4_mma<0>(lw.qkv_gate_nv, s.d_h_f16, s.d_qkv_gate, B, st);
        else        launch_gemm_u4s8_mma<0>(lw.qkv_gate,     s.d_act,   s.d_qkv_gate, B, st);

        if (tp_ == 1) {
            if (!is_glob) {
                k_glimmer_qk_prep_store<1, true, GlimmerRaggedPacket><<<dim3(H_q + H_kv, B), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_ragged_pkt);
                k_glimmer_attn_tc_splitk<1, true, 1, GlimmerRaggedPacket><<<dim3(H_kv, split_k, B), 32, 0, st>>>(
                    s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_ragged_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            } else {
                k_glimmer_qk_prep_store<1, false, GlimmerRaggedPacket><<<dim3(H_q + H_kv, B), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_ragged_page_tbl, s.d_ragged_pkt);
                k_glimmer_attn_tc_splitk<1, false, 1, GlimmerRaggedPacket><<<dim3(H_kv, split_k, B), 32, 0, st>>>(
                    s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_ragged_page_tbl, s.d_ragged_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            }
            if (nv_o) {
                k_glimmer_attn_merge_gate_f16<1><<<dim3(H_q, B), 128, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
            } else {
                k_glimmer_attn_merge_gate_i8_g64<1><<<dim3(H_q, B), 64, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
            }
        } else {
            if (!is_glob) {
                k_glimmer_qk_prep_store<2, true, GlimmerRaggedPacket><<<dim3(H_q + H_kv, B), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_ragged_pkt);
                k_glimmer_attn_tc_splitk<2, true, 1, GlimmerRaggedPacket><<<dim3(H_kv, split_k, B), 32, 0, st>>>(
                    s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, s.d_ragged_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            } else {
                k_glimmer_qk_prep_store<2, false, GlimmerRaggedPacket><<<dim3(H_q + H_kv, B), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_ragged_page_tbl, s.d_ragged_pkt);
                k_glimmer_attn_tc_splitk<2, false, 1, GlimmerRaggedPacket><<<dim3(H_kv, split_k, B), 32, 0, st>>>(
                    s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_ragged_page_tbl, s.d_ragged_pkt,
                    s.d_split_o, s.d_split_m, s.d_split_l, split_k);
            }
            if (nv_o) {
                k_glimmer_attn_merge_gate_f16<2><<<dim3(H_q, B), 128, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, split_k);
            } else {
                k_glimmer_attn_merge_gate_i8_g64<2><<<dim3(H_q, B), 64, 0, st>>>(
                    s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_act, split_k);
            }
        }

        if (nv_o) launch_gemm_nvfp4_mma<0>(lw.o_proj_nv, s.d_attn_f16, s.d_delta, B, st);
        else      launch_gemm_u4s8_mma<0>(lw.o_proj,     s.d_act,      s.d_delta, B, st);
        enqueue_ar_and_prn(r, B, /*is_prefill=*/false, lw.post_attn_ln, lw.pre_ffn_ln, nullptr, 0, 0, nv_gu);

        if (lw.mlp_u3) {
            const int blocks_dn = (lw.mlp_down_u3.rows + 31) / 32;
            if (B <= 8) {
                k_mlp_gate_up_silu_u3s8_mma_sk4<1><<<lw.mlp_gate_u3.rows / 16, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, B);
                quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, B, lw.mlp_down_u3.cols, st);
                k_gemm_u3s8_mma_2mt_sk4<1, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, s.d_delta, B);
            } else {
                k_mlp_gate_up_silu_u3s8_mma_sk4<2><<<lw.mlp_gate_u3.rows / 16, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, s.d_act, s.d_mlp_mid, B);
                quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, B, lw.mlp_down_u3.cols, st);
                k_gemm_u3s8_mma_2mt_sk4<2, 0><<<blocks_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, s.d_delta, B);
            }
        } else {
            if (nv_gu) launch_mlp_gate_up_silu_nvfp4_mma(lw.mlp_gate_nv, lw.mlp_up_nv, s.d_h_f16, s.d_mlp_mid, B, st);
            else       launch_mlp_gate_up_silu_u4s8_mma(lw.mlp_gate,     lw.mlp_up,    s.d_act,   s.d_mlp_mid, B, st);
            if (nv_down) {
                launch_gemm_nvfp4_mma<0>(lw.mlp_down_nv, s.d_mlp_mid, s.d_delta, B, st);
            } else {
                quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, B, lw.mlp_down.cols, st);
                launch_gemm_u4s8_mma<0>(lw.mlp_down, s.d_act_mlp, s.d_delta, B, st);
            }
        }
        const bool next_f16 = (il + 1 < GlimmerConfig::kLayers) ? nv_qkv : nv_lm;
        const float* next_w = (il + 1 < GlimmerConfig::kLayers) ? gm.layers[il + 1].input_ln : gm.final_norm;
        enqueue_ar_and_prn(r, B, /*is_prefill=*/false, lw.post_ffn_ln, next_w, nullptr, 0, 0, next_f16);
    }

    if (nv_lm) launch_gemm_nvfp4_mma<1>(gm.lm_head_nv, s.d_h_f16, s.d_logits, B, st);
    else       launch_gemm_u4s8_mma<1>(gm.lm_head,     s.d_act,   s.d_logits, B, st);
    k_glimmer_argmax_stage1<<<dim3(64, B), 256, 0, st>>>(
        s.d_logits, s.d_argmax_blk_v, s.d_argmax_blk_i, gm.lm_rows, gm.lm_row_offset);
    k_glimmer_argmax_stage2<<<B, 64, 0, st>>>(
        s.d_argmax_blk_v, s.d_argmax_blk_i, s.d_argmax_v, s.d_argmax_i);
}

void GlimmerEngine::capture_graph_ragged(int B) {
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed));
        enqueue_layers_ragged(r, B);
        cudaGraph_t graph = nullptr;
        Q4_CUDA_CHECK(cudaStreamEndCapture(s.stream, &graph));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&s.graph_ragged[B], graph, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

void GlimmerEngine::build_vocab_dists_from_host(
    int T, float temp, const int32_t* draft_ids_opt,
    std::vector<q4::ShardedPosDist>& out_dists
) {
    const float inv_t = 1.0f / std::max(temp, 1e-5f);
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
        Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].stream));
    }

    out_dists.resize(size_t(T));
    for (int t = 0; t < T; ++t) {
        auto& d = out_dists[size_t(t)];
        d.cands.clear();
        float gmax = st_[0].h_vs_max[t];
        if (tp_ == 2) gmax = std::max(gmax, st_[1].h_vs_max[t]);
        double gsum = double(st_[0].h_vs_sum[t]) * std::exp(double(st_[0].h_vs_max[t] - gmax) * double(inv_t));
        if (tp_ == 2) {
            gsum += double(st_[1].h_vs_sum[t]) * std::exp(double(st_[1].h_vs_max[t] - gmax) * double(inv_t));
        }
        d.global_max     = gmax;
        d.global_sum_exp = gsum;
        d.draft_logit    = -1e30f;
        d.cands.reserve(size_t(tp_ * kVocabFinalTopK));
        for (int r = 0; r < tp_; ++r) {
            const float*   tv = st_[r].h_vs_top_v + size_t(t) * kVocabFinalTopK;
            const int32_t* ti = st_[r].h_vs_top_i + size_t(t) * kVocabFinalTopK;
            for (int k = 0; k < kVocabFinalTopK; ++k) {
                if (ti[k] >= 0) d.cands.push_back({tv[k], ti[k]});
            }
        }
        std::sort(d.cands.begin(), d.cands.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        if (draft_ids_opt && draft_ids_opt[t] >= 0 && draft_ids_opt[t] < GlimmerConfig::kVocab) {
            float dl = st_[0].h_vs_draft_l[t];
            if (tp_ == 2 && st_[1].h_vs_draft_l[t] > dl) dl = st_[1].h_vs_draft_l[t];
            d.draft_logit = dl;
        }
    }
}

void GlimmerEngine::gather_logits_row(int t_idx, std::vector<float>& out_full) {
    out_full.resize(GlimmerConfig::kVocab);
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        const GlimmerRankGPU& gm = model_->gpu[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            out_full.data() + gm.lm_row_offset,
            s.d_logits + size_t(t_idx) * size_t(gm.lm_rows),
            size_t(gm.lm_rows) * sizeof(float),
            cudaMemcpyDeviceToHost, s.stream));
    }
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
        Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].stream));
    }
}

int32_t GlimmerEngine::sample_from_current_logits(int t_idx, const q4::SamplingParams& sp, q4::FastRng& rng) {
    if (sp.temperature <= 0.0f) {
        for (int r = 0; r < tp_; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_argmax_v + t_idx, s.d_argmax_v + t_idx, sizeof(float), cudaMemcpyDeviceToHost, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_argmax_i + t_idx, s.d_argmax_i + t_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, s.stream));
        }
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].stream));
        }
        if (tp_ == 1) return st_[0].h_argmax_i[t_idx];
        float v0 = st_[0].h_argmax_v[t_idx], v1 = st_[1].h_argmax_v[t_idx];
        int32_t i0 = st_[0].h_argmax_i[t_idx], i1 = st_[1].h_argmax_i[t_idx];
        return (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    }
    gather_logits_row(t_idx, h_logits_tmp_);
    // Exact temperature + top_k + min_p + top_p sampling over full vocab
    const int V = GlimmerConfig::kVocab;
    const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) max_l = std::max(max_l, h_logits_tmp_[size_t(i)]);

    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) sum_exp += std::exp(double(h_logits_tmp_[size_t(i)] - max_l) * double(inv_t));
    const double inv_z = 1.0 / std::max(sum_exp, 1e-30);

    // Keep candidates above min_p (or top-256)
    const double top1_p = inv_z;
    const double min_p_cut = (sp.min_p > 0.0f) ? (double(sp.min_p) * top1_p) : 0.0;
    const float  logit_cut = (min_p_cut > 0.0) ? (max_l + std::log(float(min_p_cut * sum_exp)) / inv_t) : -1e30f;

    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (h_logits_tmp_[size_t(i)] >= logit_cut) cands.push_back({h_logits_tmp_[size_t(i)], i});
    }
    auto cmp = [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    if (sp.top_k > 0 && int(cands.size()) > sp.top_k) {
        std::partial_sort(cands.begin(), cands.begin() + sp.top_k, cands.end(), cmp);
        cands.resize(size_t(sp.top_k));
    } else {
        std::sort(cands.begin(), cands.end(), cmp);
    }

    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < int(cands.size()); ++i) {
        double p = std::exp(double(cands[size_t(i)].first - max_l) * double(inv_t)) * inv_z;
        cum += p;
        keep = i + 1;
        if (sp.top_p < 1.0f && cum >= double(sp.top_p)) break;
    }
    double u = double(rng.uniform()) * cum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += std::exp(double(cands[size_t(i)].first - max_l) * double(inv_t)) * inv_z;
        if (acc >= u) return cands[size_t(i)].second;
    }
    return cands.empty() ? 0 : cands[size_t(keep - 1)].second;
}

// =============================================================================
// Public Inference Entry Points
// =============================================================================
GlimmerStepResult GlimmerEngine::step_slot(
    int sid, int32_t tok, const q4::SamplingParams& sp, q4::FastRng& rng
) {
    GlimmerStepResult res{};
    auto& sl = slots_[size_t(sid)];
    if (!ensure_slot_pages(sid, sl.pos + 1)) {
        res.out_of_kv = true;
        return res;
    }
    sync_page_table(sid);

    if (use_graphs_ && !st_[0].graph_t1) {
        capture_graph_t1();
    }

    // Upload 4-byte token ID + 16-byte step packet (GPU-resident emb lookup inside graph!)
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        s.h_step_pkt->pos     = sl.pos;
        s.h_step_pkt->seq_len = sl.pos + 1;
        s.h_step_pkt->slot_id = sid;
        s.h_step_pkt->pad     = 0;
        s.h_tok_ids[0]        = tok;
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_step_pkt, s.h_step_pkt, sizeof(GlimmerStepPacket), cudaMemcpyHostToDevice, s.stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_tok_ids,  s.h_tok_ids,  sizeof(int32_t),           cudaMemcpyHostToDevice, s.stream));
    }

    if (use_graphs_) {
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
            Q4_CUDA_CHECK(cudaGraphLaunch(st_[r].graph_t1, st_[r].stream));
        }
    } else if (tp_ == 1) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
        enqueue_layers_t1(0, true);
    } else {
        std::thread t1([&]() {
            Q4_CUDA_CHECK(cudaSetDevice(st_[1].dev_id));
            enqueue_layers_t1(1, true);
        });
        Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
        enqueue_layers_t1(0, true);
        t1.join();
    }

    res.next_token = sample_from_current_logits(0, sp, rng);
    if (sid == 0 && df2_) {
        df2_->append_context_taps(st_[0].d_taps, tp_ == 2 ? st_[1].d_taps : nullptr,
                                  sl.pos, 1, st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
        df2_->register_high_ids(&tok, 1);
        if (res.next_token >= 0) df2_->register_high_ids(&res.next_token, 1);
    }
    sl.pos += 1;
    sl.history.push_back(tok);
    return res;
}

bool GlimmerEngine::forward_logits_single(int sid, int32_t tok, std::vector<float>& out_logits) {
    q4::SamplingParams sp{};
    sp.temperature = 0.0f;
    q4::FastRng rng(1);
    GlimmerStepResult r = step_slot(sid, tok, sp, rng);
    if (r.out_of_kv) return false;
    gather_logits_row(0, out_logits);
    return true;
}

GlimmerStepResult GlimmerEngine::prefill_slot(
    int sid, const int32_t* toks, int n,
    const q4::SamplingParams& sp, q4::FastRng& rng,
    const float* img_embs, int n_img
) {
    GlimmerStepResult res{};
    if (n <= 0) return res;
    auto& sl = slots_[size_t(sid)];
    const bool has_images = (img_embs != nullptr && n_img > 0);
    if (has_images) sl.has_images = true;

    // Try exact prefix KV cache restore when starting a fresh slot (text-only)
    int off = 0;
    if (sl.pos == 0) {
        const int hit_len = try_restore_prefix(sid, toks, n, has_images);
        if (hit_len > 0) {
            off = hit_len;
        } else if (sid == 0) {
            if (df2_) df2_->reset(st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
            suffix_.reset();
        }
    }

    if (!ensure_slot_pages(sid, sl.pos + (n - off))) {
        res.out_of_kv = true;
        return res;
    }
    sync_page_table(sid);

    // Detect system-prompt boundary (first <|eot|> in prompt) so shared system+tools prompts
    // are cached cleanly on Turn 1 even before a multi-turn follow-up arrives.
    int sys_checkpoint = -1;
    if (prefix_cache_enabled_ && !has_images && sl.pos == 0) {
        for (int i = 63; i < n - 1; ++i) {
            if (toks[i] == GlimmerConfig::kEotId) {
                sys_checkpoint = i + 1;
                break;
            }
        }
    }

    int img_cursor = 0;
    std::vector<int> chunk_img_idx;
    while (off < n) {
        int chunk = std::min(kPrefillChunkMax, n - off);
        if (sys_checkpoint > off && off + chunk > sys_checkpoint) {
            chunk = sys_checkpoint - off;
        }
        const int pos_base = sl.pos;
        const bool is_last_chunk = (off + chunk == n);

        if (has_images) {
            chunk_img_idx.assign(size_t(chunk), -1);
            for (int i = 0; i < chunk; ++i) {
                if (toks[off + i] == GlimmerConfig::kImageTokId && img_cursor < n_img) {
                    chunk_img_idx[size_t(i)] = img_cursor++;
                }
            }
        }

        // Multi-threaded host NVFP4 embedding lookup + weightless RMSNorm (or scatter vision embeds)
        auto lookup_range = [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                float* dst = st_[0].h_emb_stage + size_t(i) * GlimmerConfig::kEmbd;
                if (has_images && chunk_img_idx[size_t(i)] >= 0) {
                    std::memcpy(dst, img_embs + size_t(chunk_img_idx[size_t(i)]) * GlimmerConfig::kEmbd,
                                size_t(GlimmerConfig::kEmbd) * sizeof(float));
                } else {
                    model_->lookup_token_embd_normed(toks[off + i], dst);
                }
            }
        };
        if (chunk >= 32) {
            std::thread ths[4];
            for (int ti = 0; ti < 4; ++ti) {
                int i0 = (chunk * ti) / 4;
                int i1 = (chunk * (ti + 1)) / 4;
                ths[ti] = std::thread(lookup_range, i0, i1);
            }
            for (auto& th : ths) th.join();
        } else {
            lookup_range(0, chunk);
        }

        for (int r = 0; r < tp_; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            s.h_batch_pkt->pos_base = pos_base;
            s.h_batch_pkt->T        = chunk;
            s.h_batch_pkt->slot_id  = sid;
            s.h_batch_pkt->is_tree  = 0;
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_batch_pkt, s.h_batch_pkt, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_residual, st_[0].h_emb_stage,
                size_t(chunk) * GlimmerConfig::kEmbd * sizeof(float), cudaMemcpyHostToDevice, s.stream));
        }

        auto run_rank = [&](int r) {
            GlimmerRankState& s = st_[r];
            const GlimmerRankGPU& gm = model_->gpu[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            enqueue_layers_batch(r, chunk, /*is_prefill=*/true, /*record_taps=*/true, pos_base, sid);
            if (is_last_chunk) {
                // Compute LM head ONLY on the last token of the final chunk!
                if (model_->use_nvfp4(kNvLmHead)) {
                    const half* last_h = s.d_h_f16 + size_t(chunk - 1) * GlimmerConfig::kEmbd;
                    launch_gemm_nvfp4_mma<1>(gm.lm_head_nv, last_h, s.d_logits, 1, s.stream);
                } else {
                    ActI8_G64 last_act;
                    last_act.q     = s.d_act.q     + size_t(chunk - 1) * GlimmerConfig::kEmbd;
                    last_act.sc    = s.d_act.sc    + size_t(chunk - 1) * (GlimmerConfig::kEmbd / 64);
                    last_act.bias8 = s.d_act.bias8 + size_t(chunk - 1) * (GlimmerConfig::kEmbd / 64);
                    launch_gemm_u4s8_mma<1>(gm.lm_head, last_act, s.d_logits, 1, s.stream);
                }
                k_glimmer_argmax_stage1<<<dim3(64, 1), 256, 0, s.stream>>>(
                    s.d_logits, s.d_argmax_blk_v, s.d_argmax_blk_i, gm.lm_rows, gm.lm_row_offset);
                k_glimmer_argmax_stage2<<<1, 64, 0, s.stream>>>(
                    s.d_argmax_blk_v, s.d_argmax_blk_i, s.d_argmax_v, s.d_argmax_i);
            }
        };

        if (tp_ == 1) {
            run_rank(0);
        } else {
            std::thread t1(run_rank, 1);
            run_rank(0);
            t1.join();
        }

        // Feed context taps to DFlash-2 on GPU 0 (and GPU 1 on TP=2) for slot 0!
        if (sid == 0 && df2_) {
            df2_->append_context_taps(st_[0].d_taps, tp_ == 2 ? st_[1].d_taps : nullptr,
                                      pos_base, chunk, st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
        }

        // Wait for chunk completion before next chunk reuses h_emb_stage
        if (!is_last_chunk) {
            for (int r = 0; r < tp_; ++r) {
                Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
                Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].stream));
            }
        }

        for (int i = 0; i < chunk; ++i) {
            sl.history.push_back(toks[off + i]);
            if (sid == 0) suffix_.append(toks[off + i]);
        }
        if (sid == 0 && df2_) df2_->register_high_ids(toks + off, chunk);
        sl.pos += chunk;
        off += chunk;

        if (sys_checkpoint > 0 && sl.pos == sys_checkpoint) {
            save_prefix_snapshot(sid, /*mid_prefill=*/true);
            sys_checkpoint = -1;
        }
    }

    res.next_token = sample_from_current_logits(0, sp, rng);
    if (sid == 0 && res.next_token >= 0) {
        suffix_.append(res.next_token);
        if (df2_) df2_->register_high_ids(&res.next_token, 1);
    }
    return res;
}

bool GlimmerEngine::verify_greedy_tree(
    int sid, const int32_t* toks, const int32_t* depth, const uint32_t* mask,
    int T, int32_t* out_argmax
) {
    if (sid < 0 || sid >= max_slots_ || !slots_[size_t(sid)].active ||
        T < 1 || T > kMaxVerifyT || !toks || !out_argmax) {
        return false;
    }
    auto& sl = slots_[size_t(sid)];
    if (sl.pos < 0 || sl.pos + T > max_seq_) return false;
    if (!ensure_slot_pages(sid, sl.pos + T)) return false;
    sync_page_table(sid);

    if (use_graphs_ && T >= 2 && T <= kMaxVerifyT && !st_[0].graph_verify_greedy[T]) {
        capture_graph_verify(T, /*fused_greedy_lm=*/true);
    }

    const bool is_tree = (depth != nullptr && mask != nullptr);
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        s.h_batch_pkt->pos_base = sl.pos;
        s.h_batch_pkt->T        = T;
        s.h_batch_pkt->slot_id  = sid;
        s.h_batch_pkt->is_tree  = is_tree ? 1 : 0;
        if (is_tree) {
            std::memcpy(s.h_batch_pkt->tree_depth, depth, size_t(T) * sizeof(int32_t));
            std::memcpy(s.h_batch_pkt->tree_mask,  mask,  size_t(T) * sizeof(uint32_t));
        }
        std::memcpy(s.h_tok_ids, toks, size_t(T) * sizeof(int32_t));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_batch_pkt, s.h_batch_pkt, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice, s.stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_tok_ids,   s.h_tok_ids,   size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
    }

    if (use_graphs_ && T >= 2 && T <= kMaxVerifyT) {
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
            Q4_CUDA_CHECK(cudaGraphLaunch(st_[r].graph_verify_greedy[T], st_[r].stream));
        }
    } else if (tp_ == 1) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
        enqueue_layers_batch(0, T, false, true, sl.pos, sid, /*fused_greedy_lm=*/true);
    } else {
        std::thread t1([&]() {
            Q4_CUDA_CHECK(cudaSetDevice(st_[1].dev_id));
            enqueue_layers_batch(1, T, false, true, sl.pos, sid, /*fused_greedy_lm=*/true);
        });
        Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
        enqueue_layers_batch(0, T, false, true, sl.pos, sid, /*fused_greedy_lm=*/true);
        t1.join();
    }

    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_argmax_packed, s.d_argmax_packed,
            size_t(T) * sizeof(uint64_t), cudaMemcpyDeviceToHost, s.stream));
    }
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
        Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].stream));
    }

    auto unpack_pk = [](uint64_t pk, int row_off) -> std::pair<uint32_t, int32_t> {
        return {uint32_t(pk >> 32), row_off + int32_t(0xFFFFFFFFu - uint32_t(pk & 0xFFFFFFFFu))};
    };
    for (int t = 0; t < T; ++t) {
        auto [v0, i0] = unpack_pk(st_[0].h_argmax_packed[t], model_->gpu[0].lm_row_offset);
        if (tp_ == 1) {
            out_argmax[t] = i0;
        } else {
            auto [v1, i1] = unpack_pk(st_[1].h_argmax_packed[t], model_->gpu[1].lm_row_offset);
            out_argmax[t] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
        }
    }
    return true;
}

bool GlimmerEngine::verify_greedy(int sid, const int32_t* toks, int T, int32_t* out_argmax) {
    return verify_greedy_tree(sid, toks, nullptr, nullptr, T, out_argmax);
}

void GlimmerEngine::compact_tree_kv(int sid, const int32_t* win_nodes, int m) {
    if (m <= 1) return;
    auto& sl = slots_[size_t(sid)];
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        s.h_compact_pkt->pos_base = sl.pos;
        s.h_compact_pkt->slot_id  = sid;
        s.h_compact_pkt->m        = m;
        s.h_compact_pkt->pad      = 0;
        std::memcpy(s.h_compact_pkt->win_nodes, win_nodes, size_t(m) * sizeof(int32_t));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_compact_pkt, s.h_compact_pkt,
            sizeof(GlimmerCompactPacket), cudaMemcpyHostToDevice, s.stream));
        if (tp_ == 1) {
            k_glimmer_compact_tree_kv<1><<<GlimmerConfig::kLayers, 256, 0, s.stream>>>(
                s.d_local_k_ptrs, s.d_local_v_ptrs,
                s.d_glob_k_qs_ptrs, s.d_glob_k_d_ptrs, s.d_glob_v_qs_ptrs, s.d_glob_v_d_ptrs,
                s.d_page_tbl, s.d_compact_pkt);
        } else {
            k_glimmer_compact_tree_kv<2><<<GlimmerConfig::kLayers, 256, 0, s.stream>>>(
                s.d_local_k_ptrs, s.d_local_v_ptrs,
                s.d_glob_k_qs_ptrs, s.d_glob_k_d_ptrs, s.d_glob_v_qs_ptrs, s.d_glob_v_d_ptrs,
                s.d_page_tbl, s.d_compact_pkt);
        }
        if (sid == 0 && df2_) {
            k_glimmer_compact_taps<<<26, 256, 0, s.stream>>>(s.d_taps, s.d_compact_pkt);
        }
    }
}

void GlimmerEngine::certify_pos_dist_row(
    int t_idx,
    const q4::SamplingParams& sp,
    const int32_t* draft_ids_for_stats,
    q4::ShardedPosDist& d
) {
    const bool unrestricted = (sp.top_p >= 1.0f && sp.min_p <= 0.0f && sp.top_k == 0);
    if (!unrestricted && q4::SpeculativeSampler::shortlist_is_certified(d, sp)) return;

    const double inv_t = 1.0 / double(std::max(sp.temperature, 1e-5f));
    const auto cmp_cand = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    gather_logits_row(t_idx, h_logits_tmp_);
    const int V = GlimmerConfig::kVocab;
    float gmax = -1e30f;
    for (int i = 0; i < V; ++i) gmax = std::max(gmax, h_logits_tmp_[size_t(i)]);
    double gsum = 0.0;
    for (int i = 0; i < V; ++i) gsum += std::exp(double(h_logits_tmp_[size_t(i)] - gmax) * inv_t);
    d.global_max     = gmax;
    d.global_sum_exp = gsum;
    d.draft_logit    = -1e30f;
    if (draft_ids_for_stats && draft_ids_for_stats[t_idx] >= 0 && draft_ids_for_stats[t_idx] < V) {
        d.draft_logit = h_logits_tmp_[size_t(draft_ids_for_stats[t_idx])];
    }
    d.cands.clear();
    if (sp.min_p > 0.0f) {
        const double top1_p = 1.0 / std::max(gsum, 1e-30);
        const double cut_p  = double(sp.min_p) * top1_p * 0.5;
        const float  cut_l  = gmax + float(std::log(std::max(cut_p * gsum, 1e-300)) / inv_t);
        d.cands.reserve(256);
        for (int i = 0; i < V; ++i) {
            if (h_logits_tmp_[size_t(i)] >= cut_l) d.cands.push_back({h_logits_tmp_[size_t(i)], i});
        }
        std::sort(d.cands.begin(), d.cands.end(), cmp_cand);
    } else {
        d.cands.resize(size_t(V));
        for (int i = 0; i < V; ++i) d.cands[size_t(i)] = {h_logits_tmp_[size_t(i)], i};
        if (sp.top_k > 0 && sp.top_k < V) {
            std::partial_sort(d.cands.begin(), d.cands.begin() + sp.top_k, d.cands.end(), cmp_cand);
            d.cands.resize(size_t(sp.top_k));
        } else {
            std::sort(d.cands.begin(), d.cands.end(), cmp_cand);
        }
    }
}

bool GlimmerEngine::verify_stochastic(
    int sid, const int32_t* toks, int T,
    const int32_t* draft_ids_for_stats,
    const q4::SamplingParams& sp,
    std::vector<q4::ShardedPosDist>& out_pos_dists,
    const int32_t* depth,
    const uint32_t* mask,
    bool lazy_certify
) {
    if (sid < 0 || sid >= max_slots_ || !slots_[size_t(sid)].active ||
        T < 1 || T > kMaxVerifyT || !toks) {
        return false;
    }
    // Run full-logits graphed T=2..24 forward pass (computes softcapped d_logits[T, lm_rows])
    auto& sl = slots_[size_t(sid)];
    if (sl.pos < 0 || sl.pos + T > max_seq_) return false;
    if (!ensure_slot_pages(sid, sl.pos + T)) return false;
    sync_page_table(sid);
    if (use_graphs_ && T >= 2 && T <= kMaxVerifyT && !st_[0].graph_verify[T]) {
        capture_graph_verify(T, /*fused_greedy_lm=*/false);
    }
    const bool is_tree = (depth != nullptr && mask != nullptr);
    const float inv_t  = 1.0f / std::max(sp.temperature, 1e-5f);
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        s.h_batch_pkt->pos_base      = sl.pos;
        s.h_batch_pkt->T             = T;
        s.h_batch_pkt->slot_id       = sid;
        s.h_batch_pkt->is_tree       = is_tree ? 1 : 0;
        s.h_batch_pkt->inv_t         = inv_t;
        s.h_batch_pkt->has_draft_ids = (draft_ids_for_stats != nullptr) ? 1 : 0;
        if (is_tree) {
            std::memcpy(s.h_batch_pkt->tree_depth, depth, size_t(T) * sizeof(int32_t));
            std::memcpy(s.h_batch_pkt->tree_mask,  mask,  size_t(T) * sizeof(uint32_t));
        }
        std::memcpy(s.h_tok_ids, toks, size_t(T) * sizeof(int32_t));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_batch_pkt, s.h_batch_pkt, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice, s.stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_tok_ids,   s.h_tok_ids,   size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
        if (draft_ids_for_stats) {
            std::memcpy(s.h_vs_draft_id, draft_ids_for_stats, size_t(T) * sizeof(int32_t));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_vs_draft_id, s.h_vs_draft_id,
                size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
        }
    }
    if (use_graphs_ && T >= 2 && T <= kMaxVerifyT) {
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
            Q4_CUDA_CHECK(cudaGraphLaunch(st_[r].graph_verify[T], st_[r].stream));
        }
    } else if (tp_ == 1) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
        enqueue_layers_batch(0, T, false, true, sl.pos, sid, /*fused_greedy_lm=*/false);
    } else {
        std::thread t1([&]() {
            Q4_CUDA_CHECK(cudaSetDevice(st_[1].dev_id));
            enqueue_layers_batch(1, T, false, true, sl.pos, sid, /*fused_greedy_lm=*/false);
        });
        Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
        enqueue_layers_batch(0, T, false, true, sl.pos, sid, /*fused_greedy_lm=*/false);
        t1.join();
    }

    // Vocab stats + top-128 + D2H were already captured inside graph_verify[T] -> sync & assemble!
    build_vocab_dists_from_host(T, sp.temperature, draft_ids_for_stats, out_pos_dists);

    // Mathematically certified 0-KL fallback: when lazy_certify==true, callers certify each
    // actually visited node on demand via certify_pos_dist_row() before sampling/verifying it,
    // avoiding wasted full-vocab D2H + sorts on unvisited/rejected tree branches!
    if (!lazy_certify) {
        for (int t = 0; t < T; ++t) {
            certify_pos_dist_row(t, sp, draft_ids_for_stats, out_pos_dists[size_t(t)]);
        }
    }
    return true;
}

void GlimmerEngine::resync_slot0_suffix(int32_t anchor) {
    suffix_.reset();
    if (slots_.empty()) return;
    for (int32_t t : slots_[0].history) suffix_.append(t);
    if (anchor >= 0) suffix_.append(anchor);
}

bool GlimmerEngine::decode_slots_ragged(
    const int* sids, const int32_t* toks, int B,
    const q4::SamplingParams* sps, q4::FastRng* rngs,
    int32_t* out_next_toks
) {
    if (B <= 0) return true;
    if (B == 1) {
        GlimmerStepResult r = step_slot(sids[0], toks[0], sps[0], rngs[0]);
        out_next_toks[0] = r.out_of_kv ? -2 : r.next_token;
        return !r.out_of_kv;
    }

    // Process in chunks of up to kMaxRaggedB = 16
    for (int off = 0; off < B; off += kMaxRaggedB) {
        const int nb = std::min(kMaxRaggedB, B - off);
        bool any_oom = false;
        for (int i = 0; i < nb; ++i) {
            const int sid = sids[off + i];
            auto& sl = slots_[size_t(sid)];
            if (!ensure_slot_pages(sid, sl.pos + 1)) {
                out_next_toks[off + i] = -2;
                any_oom = true;
            }
        }
        if (any_oom) return false;

        for (int i = 0; i < nb; ++i) {
            sync_ragged_page_table(sids[off + i]);
        }

        if (use_graphs_ && !st_[0].graph_ragged[nb]) {
            capture_graph_ragged(nb);
        }

        for (int r = 0; r < tp_; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            s.h_ragged_pkt->B         = nb;
            s.h_ragged_pkt->max_pages = max_pages_;
            for (int i = 0; i < nb; ++i) {
                s.h_ragged_pkt->slot_ids[i] = sids[off + i];
                s.h_ragged_pkt->pos[i]      = slots_[size_t(sids[off + i])].pos;
                s.h_tok_ids[i]              = toks[off + i];
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_ragged_pkt, s.h_ragged_pkt, sizeof(GlimmerRaggedPacket), cudaMemcpyHostToDevice, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_tok_ids,    s.h_tok_ids,    size_t(nb) * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
        }

        if (use_graphs_) {
            for (int r = 0; r < tp_; ++r) {
                Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
                Q4_CUDA_CHECK(cudaGraphLaunch(st_[r].graph_ragged[nb], st_[r].stream));
            }
        } else if (tp_ == 1) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
            enqueue_layers_ragged(0, nb);
        } else {
            std::thread t1([&]() {
                Q4_CUDA_CHECK(cudaSetDevice(st_[1].dev_id));
                enqueue_layers_ragged(1, nb);
            });
            Q4_CUDA_CHECK(cudaSetDevice(st_[0].dev_id));
            enqueue_layers_ragged(0, nb);
            t1.join();
        }

        // Pull argmax for all nb slots once, and sample stochastic rows as needed
        for (int r = 0; r < tp_; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_argmax_v, s.d_argmax_v, size_t(nb) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.h_argmax_i, s.d_argmax_i, size_t(nb) * sizeof(int32_t), cudaMemcpyDeviceToHost, s.stream));
        }
        for (int r = 0; r < tp_; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
            Q4_CUDA_CHECK(cudaStreamSynchronize(st_[r].stream));
        }

        for (int i = 0; i < nb; ++i) {
            const int sid = sids[off + i];
            auto& sl = slots_[size_t(sid)];
            if (sps[off + i].temperature <= 0.0f) {
                if (tp_ == 1) {
                    out_next_toks[off + i] = st_[0].h_argmax_i[i];
                } else {
                    float v0 = st_[0].h_argmax_v[i], v1 = st_[1].h_argmax_v[i];
                    int32_t i0 = st_[0].h_argmax_i[i], i1 = st_[1].h_argmax_i[i];
                    out_next_toks[off + i] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
                }
            } else {
                out_next_toks[off + i] = sample_from_current_logits(i, sps[off + i], rngs[off + i]);
            }
            sl.pos += 1;
            sl.history.push_back(toks[off + i]);
        }
    }
    return true;
}

void GlimmerEngine::commit_verify(int sid, int n_commit, const int32_t* committed_toks) {
    auto& sl = slots_[size_t(sid)];
    if (sid == 0 && df2_ && n_commit > 0) {
        df2_->append_context_taps(st_[0].d_taps, tp_ == 2 ? st_[1].d_taps : nullptr,
                                  sl.pos, n_commit, st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
        df2_->register_high_ids(committed_toks, n_commit);
    }
    for (int i = 0; i < n_commit; ++i) {
        sl.history.push_back(committed_toks[i]);
    }
    sl.pos += n_commit;
}

std::vector<int32_t> GlimmerEngine::step_speculative(
    int sid, int32_t anchor, int max_k,
    const q4::SamplingParams& sp, q4::FastRng& rng,
    bool use_dflash2, bool use_suffix,
    q4::SpecStats* stats
) {
    auto& sl = slots_[size_t(sid)];
    max_k = std::clamp(max_k, 1, kMaxVerifyT - 1);
    const bool greedy = (sp.temperature <= 0.0f);
    const bool df2_ready = (sid == 0 && use_dflash2 && df2_ && df2_->is_loaded());

    // A. Draft (SuffixDrafter -> NVFP4 DFlash-2 CandidateSelector Tree or Linear Block)
    auto dr0 = std::chrono::steady_clock::now();
    std::vector<int32_t> draft_toks;
    if (sid == 0 && use_suffix && max_k >= 2) {
        static const int suf_min_match = []() {
            const char* e = std::getenv("SILEX_SUFFIX_MIN_MATCH");
            return (e && *e) ? std::clamp(std::atoi(e), 3, 16) : 6;
        }();
        draft_toks = suffix_.draft(std::min(max_k, kMaxVerifyT - 1), df2_ready ? suf_min_match : 3);
        if (!draft_toks.empty() && stats) stats->suffix_steps++;
    }

    static const bool use_tree_spec = []() {
        const char* e = std::getenv("SILEX_TREE_SPEC");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    if (draft_toks.empty() && greedy && df2_ready && use_tree_spec && max_k >= 15) {
        const int max_tree_T = [&]() {
            const char* e = std::getenv("SILEX_TREE_MAX_T");
            if (e && *e) return std::clamp(std::atoi(e), 4, kMaxVerifyT);
            return (tp_ == 1 && model_->use_nvfp4(kNvMlpGU)) ? 16 : 24;
        }();
        if (use_graphs_ && !st_[0].graph_verify_greedy[4]) {
            for (int ct : {4, 8, 12, 16, 20, 24}) {
                if (ct <= max_tree_T && !st_[0].graph_verify_greedy[ct]) {
                    capture_graph_verify(ct, /*fused_greedy_lm=*/true);
                }
            }
        }
        GlimmerDFlash2::DraftTree tree;
        df2_->draft_tree(
            sl.pos, anchor, max_tree_T, *model_,
            st_[0].stream, (tp_ == 2) ? st_[1].stream : nullptr,
            st_[0].d_logits, (tp_ == 2) ? st_[1].d_logits : nullptr,
            tree);

        // 0-KL Bayesian Adaptive Tree Size T in {4, 8, 12, 16, 20, 24}!
        static const bool use_adaptive_k = []() {
            const char* e = std::getenv("SILEX_ADAPTIVE_K");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        int T = tree.T;
        if (use_adaptive_k && tree.T >= 4) {
            const bool is_q6 = (ar_mode_ == 4 || ar_mode_ == 5);
            const bool is_nv = model_->use_nvfp4(kNvMlpGU);
            const float draft_c = (tp_ == 2) ? 2.15f : 3.20f;
            const float ver_b   = (tp_ == 2) ? (is_nv ? 12.00f : (is_q6 ? 9.80f : 9.40f))
                                             : (is_nv ? 23.00f : 17.80f);
            const float ver_m = q4::parse_env_float(
                "SILEX_VER_M",
                (tp_ == 2) ? (is_q6 ? 0.25f : 0.32f) : (is_nv ? 0.30f : 0.16f),
                0.01f, 10.0f);
            float best_rate = -1.0f;
            int   best_T    = std::min(tree.T, (tree.T / 4) * 4);
            float e_tok     = 1.0f;
            int   next_c    = 4;
            for (int i = 1; i < tree.T; ++i) {
                e_tok += tree.cum_prob[i];
                const int cur_T = i + 1;
                if (cur_T == next_c) {
                    const float rate = e_tok / (draft_c + ver_b + ver_m * float(cur_T));
                    if (rate > best_rate) { best_rate = rate; best_T = cur_T; }
                    next_c += 4;
                }
            }
            T = best_T;
        }
        const double dr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();
        if (stats) {
            stats->draft_ms += dr_ms;
            stats->dflash2_steps++;
            stats->verify_steps++;
            stats->draft_proposed += (T - 1);
        }

        // B. Batched CUDA-graphed Tree Verify (100% 0-KL exact greedy!)
        auto vr0 = std::chrono::steady_clock::now();
        int32_t arg[kMaxVerifyT];
        if (!verify_greedy_tree(sid, tree.tok, tree.depth, tree.mask, T, arg)) {
            return {};
        }
        const double vr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();
        if (stats) stats->verify_ms += vr_ms;

        // Walk exact winning path from root (0)
        int32_t win_nodes[kMaxVerifyT];
        int32_t win_toks[kMaxVerifyT];
        std::vector<int32_t> accepted;
        accepted.reserve(GlimmerDFlash2::kBlock);
        int cur = 0;
        int m = 0;
        win_nodes[m] = 0;
        win_toks[m]  = tree.tok[0];
        m++;
        bool need_compact = false;
        while (true) {
            const int32_t next_tok = arg[cur];
            accepted.push_back(next_tok);
            int child = -1;
            for (int i = cur + 1; i < T; ++i) {
                if (tree.parent[i] == cur && tree.tok[i] == next_tok) {
                    child = i;
                    break;
                }
            }
            if (child < 0) break;
            if (child != m) need_compact = true;
            win_nodes[m] = child;
            win_toks[m]  = next_tok;
            m++;
            cur = child;
        }

        // C. Compact winning branch KV/taps in-place (skipped if main trunk won!) & commit
        auto cm0 = std::chrono::steady_clock::now();
        if (need_compact) compact_tree_kv(sid, win_nodes, m);
        commit_verify(sid, m, win_toks);
        if (sid == 0) {
            for (int32_t tok : accepted) suffix_.append(tok);
            if (df2_) df2_->register_high_ids(accepted.data(), int(accepted.size()));
        }
        const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
        if (stats) {
            stats->commit_ms += cm_ms;
            stats->draft_accepted += (m - 1);
        }
        return accepted;
    }

    // Exact 0-KL Multi-Branch Stochastic Tree Speculation (T > 0)!
    static const bool use_stoch_tree = []() {
        const char* e = std::getenv("SILEX_STOCH_TREE");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    if (draft_toks.empty() && !greedy && df2_ready && use_stoch_tree && max_k >= 15) {
        const int stoch_tree_T = [&]() {
            const char* e = std::getenv("SILEX_STOCH_TREE_T");
            if (e && *e) return std::clamp(std::atoi(e), 4, kMaxVerifyT);
            if (tp_ == 2) return 20;
            return (!model_->use_nvfp4(kNvMlpGU) && !model_->use_nvfp4(kNvMlpDown)) ? 24 : 16;
        }();
        GlimmerDFlash2::DraftTree tree;
        df2_->draft_tree_stochastic(
            sl.pos, anchor, stoch_tree_T, *model_,
            st_[0].stream, (tp_ == 2) ? st_[1].stream : nullptr,
            st_[0].d_logits, (tp_ == 2) ? st_[1].d_logits : nullptr,
            sp, rng, tree, (sid == 0 && use_suffix) ? &suffix_ : nullptr);
        const int T = tree.T;
        const double dr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();
        if (stats) {
            stats->draft_ms += dr_ms;
            stats->dflash2_steps++;
            stats->verify_steps++;
            stats->draft_proposed += (T - 1);
        }

        if (T <= 1) {
            GlimmerStepResult r = step_slot(sid, anchor, sp, rng);
            if (r.out_of_kv) return {};
            if (sid == 0 && r.next_token >= 0) suffix_.append(r.next_token);
            return {r.next_token};
        }

        auto vr0 = std::chrono::steady_clock::now();
        static thread_local std::vector<q4::ShardedPosDist> pos_dists;
        if (!verify_stochastic(sid, tree.tok, T, nullptr, sp, pos_dists, tree.depth, tree.mask, /*lazy_certify=*/true)) {
            return {};
        }
        auto ensure_tree_node = [&](int node_idx) {
            certify_pos_dist_row(node_idx, sp, nullptr, pos_dists[size_t(node_idx)]);
        };
        auto dec = q4::SpeculativeSampler::verify_stochastic_tree(
            pos_dists, tree.tok, tree.parent, tree.node_q, T, sp, rng, ensure_tree_node);
        const double vr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();
        if (stats) stats->verify_ms += vr_ms;

        auto cm0 = std::chrono::steady_clock::now();
        const int m = int(dec.win_nodes.size());
        int32_t win_toks[kMaxVerifyT];
        bool need_compact = false;
        for (int i = 0; i < m; ++i) {
            const int node = dec.win_nodes[size_t(i)];
            if (node != i) need_compact = true;
            win_toks[i] = tree.tok[node];
        }
        if (need_compact) compact_tree_kv(sid, dec.win_nodes.data(), m);
        commit_verify(sid, m, win_toks);
        if (sid == 0) {
            for (int32_t tok : dec.accepted_tokens) suffix_.append(tok);
            if (df2_) df2_->register_high_ids(dec.accepted_tokens.data(), int(dec.accepted_tokens.size()));
        }
        const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
        if (stats) {
            stats->commit_ms += cm_ms;
            stats->draft_accepted += dec.n_draft_accepted;
        }
        return dec.accepted_tokens;
    }

    q4::DraftDist q15[GlimmerDFlash2::kDraftMax];
    float   p15[GlimmerDFlash2::kDraftMax] = {};
    bool has_q = false;
    if (draft_toks.empty() && df2_ready && max_k >= 2) {
        int32_t d15[GlimmerDFlash2::kDraftMax];
        df2_->draft_block(
            sl.pos, anchor, *model_,
            st_[0].stream, (tp_ == 2) ? st_[1].stream : nullptr,
            st_[0].d_logits, (tp_ == 2) ? st_[1].d_logits : nullptr,
            d15, p15,
            greedy ? nullptr : &sp, greedy ? nullptr : &rng, greedy ? nullptr : q15);
        has_q = (!greedy && q15[0].n > 0);
        // 0-KL Bayesian Adaptive Verify Length K in {3, 7, 11, 15} (T in {4, 8, 12, 16})!
        static const bool use_adaptive_k = []() {
            const char* e = std::getenv("SILEX_ADAPTIVE_K");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        static const float kCal = q4::parse_env_float("SILEX_AK_CAL", 1.00f, 0.1f, 2.0f);
        int k = std::min(max_k, GlimmerDFlash2::kDraftMax);
        // Adaptive K depends on future CandidateSelector scores which condition on sampled
        // proposals: keep enabled for greedy (exact), disabled for stochastic (preserves 0-KL!).
        if (greedy && use_adaptive_k && k >= 15) {
            if (use_graphs_ && !st_[0].graph_verify_greedy[4]) {
                for (int ct : {4, 8, 12, 16}) {
                    if (!st_[0].graph_verify_greedy[ct]) capture_graph_verify(ct, true);
                }
            }
            float e_tok[16];
            e_tok[0] = 1.0f;
            float surv = 1.0f;
            for (int i = 0; i < 15; ++i) {
                surv *= std::clamp(p15[i] * kCal, 0.0f, 0.998f);
                e_tok[i + 1] = e_tok[i] + surv;
            }
            const float draft_c = (tp_ == 2) ? 2.40f : 3.45f;
            const float ver_b   = (tp_ == 2) ? 7.90f : 18.80f;
            const float ver_m   = (tp_ == 2) ? 0.42f : 0.06f;
            constexpr int kCands[4] = {3, 7, 11, 15};
            float best_rate = -1.0f;
            int best_k = 15;
            for (int ck : kCands) {
                if (ck > k) continue;
                const float rate = e_tok[ck] / (draft_c + ver_b + ver_m * float(ck + 1));
                if (rate > best_rate) { best_rate = rate; best_k = ck; }
            }
            k = best_k;
        }
        draft_toks.assign(d15, d15 + k);
        if (stats) stats->dflash2_steps++;
    }
    const double dr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dr0).count();
    if (stats) stats->draft_ms += dr_ms;

    if (draft_toks.empty()) {
        GlimmerStepResult r = step_slot(sid, anchor, sp, rng);
        if (r.out_of_kv) return {};
        if (stats) stats->verify_steps++;
        if (sid == 0 && r.next_token >= 0) suffix_.append(r.next_token);
        return {r.next_token};
    }

    const int K = int(draft_toks.size());
    const int T = 1 + K;
    int32_t vbuf[kMaxVerifyT];
    vbuf[0] = anchor;
    for (int i = 0; i < K; ++i) vbuf[1 + i] = draft_toks[size_t(i)];
    if (stats) {
        stats->verify_steps++;
        stats->draft_proposed += K;
    }

    // B. Batched CUDA-graphed verify (T = 2..kMaxVerifyT)
    auto vr0 = std::chrono::steady_clock::now();
    q4::SpeculativeSampler::VerifyDecision dec;
    if (greedy) {
        int32_t arg[kMaxVerifyT];
        if (!verify_greedy(sid, vbuf, T, arg)) return {};
        dec = q4::SpeculativeSampler::verify_greedy(arg, draft_toks.data(), T);
    } else {
        int32_t dids[kMaxVerifyT];
        for (int i = 0; i < K; ++i) dids[i] = draft_toks[size_t(i)];
        dids[K] = -1;
        static thread_local std::vector<q4::ShardedPosDist> pos_dists;
        if (!verify_stochastic(sid, vbuf, T, dids, sp, pos_dists, nullptr, nullptr, /*lazy_certify=*/true)) return {};
        auto ensure_lin_node = [&](int node_idx) {
            certify_pos_dist_row(node_idx, sp, dids, pos_dists[size_t(node_idx)]);
        };
        dec = q4::SpeculativeSampler::verify_stochastic(
            pos_dists, draft_toks.data(), nullptr, T, sp, rng, has_q ? q15 : nullptr, -1, ensure_lin_node);
    }
    const double vr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vr0).count();
    if (stats) stats->verify_ms += vr_ms;

    // C. Commit accepted tokens & append DFlash-2 context taps
    auto cm0 = std::chrono::steady_clock::now();
    const int n_commit = dec.n_draft_accepted + 1;
    commit_verify(sid, n_commit, vbuf);
    if (sid == 0) {
        for (int32_t tok : dec.accepted_tokens) suffix_.append(tok);
        if (df2_) df2_->register_high_ids(dec.accepted_tokens.data(), int(dec.accepted_tokens.size()));
    }
    const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cm0).count();
    if (stats) {
        stats->commit_ms += cm_ms;
        stats->draft_accepted += dec.n_draft_accepted;
    }
    return dec.accepted_tokens;
}

} // namespace glimmer
