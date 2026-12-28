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
    bool turn_cache_enabled;
    if (!read_prefill_flag("SILEX_GLIMMER_TURN_CACHE", false, turn_cache_enabled) ||
        !read_prefill_flag("SILEX_GLIMMER_TC_PREFILL", tp_ == 1 && model->nvfp4_mask == kNvAll, tc_prefill_) ||
        !read_prefill_flag("SILEX_GLIMMER_TC_LOCAL_PREFILL", false, tc_local_prefill_) ||
        !read_prefill_flag("SILEX_GLIMMER_DF2_PREFILL_SKIP", false, df2_prefill_skip_) ||
        !read_prefill_flag("SILEX_GLIMMER_PREFILL_AR_PIPE", false, prefill_ar_pipe_) ||
        !read_prefill_flag("SILEX_GLIMMER_PREFILL_AR_OVERLAP", false, prefill_ar_overlap_)) {
        return false;
    }
    const bool prefix_cache_enabled = []() {
        const char* e = std::getenv("SILEX_PREFIX_CACHE");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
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
    if (!read_prefill_ar_mode("SILEX_GLIMMER_PREFILL_AR_MODE", ar_mode_, prefill_ar_mode_)) {
        return false;
    }
    use_prefill_dma_ = (tp_ == 2) &&
        (prefill_ar_pipe_ || prefill_ar_overlap_ || prefill_ar_mode_ == 5) &&
        (prefill_ar_mode_ == 1 || prefill_ar_mode_ == 4 || prefill_ar_mode_ == 5);
    prefill_dma_step_ = 0;
    for (int sl = 0; sl < kPrefillDmaSlots; ++sl) prefill_dma_slot_used_[sl] = false;
    prefill_mb_tx_used_[0] = prefill_mb_tx_used_[1] = false;
    prefill_mb_rx_used_[0] = prefill_mb_rx_used_[1] = false;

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
        if (use_prefill_dma_) {
            const size_t dma_bytes = size_t(kPrefillChunkMax) * size_t(GlimmerConfig::kEmbd / 16) * 18ULL;
            Q4_CUDA_CHECK(cudaSetDevice(model->gpu[0].dev_id));
            for (int sl = 0; sl < kPrefillDmaSlots; ++sl) {
                for (int r = 0; r < 2; ++r) {
                    Q4_CUDA_CHECK(cudaHostAlloc(&h_prefill_dma_[sl][r], dma_bytes, cudaHostAllocPortable));
                }
            }
        }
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

        // 4. Activation scratch (sized for kPrefillChunkMax = 512, or 1024 when TP=2 overlap is enabled)
        const int prefill_cap = (use_prefill_dma_ && prefill_ar_overlap_) ? kPrefillMacroChunkMax : kPrefillChunkMax;
        alloc_dev(&s.d_residual, size_t(prefill_cap) * GlimmerConfig::kEmbd);
        alloc_dev(&s.d_h_f16,    size_t(prefill_cap) * GlimmerConfig::kEmbd);
        alloc_dev(&s.d_delta,    size_t(prefill_cap) * GlimmerConfig::kEmbd);
        alloc_dev(&s.d_qkv_gate, size_t(prefill_cap) * size_t(qkvg_dim));
        alloc_dev(&s.d_q_buf,    size_t(prefill_cap) * size_t(Q_dim));
        alloc_dev(&s.d_attn_f16, size_t(prefill_cap) * size_t(Q_dim));
        alloc_dev(&s.d_mlp_mid,  size_t(kPrefillChunkMax) * size_t(inter_loc));
        alloc_dev(&s.d_xpk,      size_t(std::max(GlimmerConfig::kEmbd, inter_loc) / 16) * 4ULL * 32ULL);
        alloc_dev(&s.d_xpk_mlp,  size_t(inter_loc / 16) * 4ULL * 32ULL);
        alloc_dev(&s.d_qpk,      size_t(GlimmerConfig::kEmbd / 64) * 4ULL * 32ULL);
        alloc_dev(&s.d_qpk_mlp,  size_t(inter_loc / 64) * 4ULL * 32ULL);
        const size_t max_k_act = size_t(std::max(GlimmerConfig::kEmbd, inter_loc));
        alloc_dev(&s.d_act.q,     size_t(prefill_cap) * max_k_act);
        alloc_dev(&s.d_act.sc,    size_t(prefill_cap) * (max_k_act / 64ULL));
        alloc_dev(&s.d_act.bias8, size_t(prefill_cap) * (max_k_act / 64ULL));
        alloc_dev(&s.d_act.meta,  (max_k_act / 64ULL) * ActI8_G64::kMetaMaxT);
        alloc_dev(&s.d_act_mlp.q,     size_t(kPrefillChunkMax) * size_t(inter_loc));
        alloc_dev(&s.d_act_mlp.sc,    size_t(kPrefillChunkMax) * size_t(inter_loc / 64));
        alloc_dev(&s.d_act_mlp.bias8, size_t(kPrefillChunkMax) * size_t(inter_loc / 64));
        alloc_dev(&s.d_act_mlp.meta,  size_t(inter_loc / 64) * ActI8_G64::kMetaMaxT);
        alloc_dev(&s.d_ar_arr,  size_t(q4::PhbAllReduce2::kSlots));
        alloc_dev(&s.d_ar_peer, size_t(q4::PhbAllReduce2::kSlots));

        if (use_prefill_dma_) {
            const size_t dma_bytes = size_t(prefill_cap) * size_t(GlimmerConfig::kEmbd / 16) * 18ULL;
            alloc_dev(&s.d_batch_pkt_a, 1);
            Q4_CUDA_CHECK(cudaHostAlloc(&s.h_batch_pkt_a, sizeof(GlimmerBatchPacket), cudaHostAllocDefault));
            alloc_dev(&s.d_batch_pkt_b, 1);
            Q4_CUDA_CHECK(cudaHostAlloc(&s.h_batch_pkt_b, sizeof(GlimmerBatchPacket), cudaHostAllocDefault));
            alloc_dev(&s.d_dma_my,   dma_bytes);
            alloc_dev(&s.d_dma_peer, dma_bytes);
            int lo_prio = 0, hi_prio = 0;
            Q4_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
            Q4_CUDA_CHECK(cudaStreamCreateWithPriority(&s.ar_pack_s,   cudaStreamNonBlocking, hi_prio));
            Q4_CUDA_CHECK(cudaStreamCreateWithPriority(&s.ar_tx_s,     cudaStreamNonBlocking, hi_prio));
            Q4_CUDA_CHECK(cudaStreamCreateWithPriority(&s.ar_rx_s,     cudaStreamNonBlocking, hi_prio));
            Q4_CUDA_CHECK(cudaStreamCreateWithPriority(&s.ar_unpack_s, cudaStreamNonBlocking, hi_prio));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_ar_start, cudaEventDisableTiming));
            for (int mb = 0; mb < 2; ++mb) {
                Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_ar_done[mb],    cudaEventDisableTiming));
                Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_ar_tx_done[mb], cudaEventDisableTiming));
                for (int stg = 0; stg < kPrefillDmaMaxStages; ++stg) {
                    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_ar_q[mb][stg],  cudaEventDisableTiming));
                    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_ar_tx[mb][stg], cudaEventDisableTiming));
                    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_ar_rx[mb][stg], cudaEventDisableTiming));
                }
            }
            for (int sl = 0; sl < kPrefillDmaSlots; ++sl) {
                Q4_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_dma_slot_rx_done[sl], cudaEventDisableTiming));
            }
        }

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
        const int prefill_rows = prefill_cap * kPrefillSplits;
        const size_t split_count = size_t(H_q) * std::max(verify_rows, prefill_rows);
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
            size_t(prefill_cap) * GlimmerConfig::kEmbd * sizeof(float), cudaHostAllocDefault));

        alloc_dev(&s.d_taps, size_t(prefill_cap) * GlimmerConfig::kDf2NumTaps * GlimmerConfig::kEmbd);

        size_t free_b = 0, tot_b = 0;
        Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        std::fprintf(stderr, "[glimmer] GPU%d engine ready: max_seq=%d (%d pages), slots=%d, free=%.2f GiB\n",
                     s.dev_id, max_seq_, max_pages_, max_slots_, free_b / 1073741824.0);
    }

    slots_.assign(size_t(max_slots_), GlimmerSlot{});
    h_logits_tmp_.resize(GlimmerConfig::kVocab);

    const int max_prefix_entries = [&]() {
        if (!prefix_cache_enabled) return 0;
        const char* e = std::getenv("SILEX_PREFIX_CACHE_SLOTS");
        if (e && *e) return std::clamp(std::atoi(e), 0, 16);
        return (tp_ == 2) ? 8 : 4;
    }();
    cache_.init({.max_slots = max_slots_, .max_pages = max_pages_, .max_entries = max_prefix_entries,
                 .turn_cache = turn_cache_enabled, .prefix_cache = prefix_cache_enabled});
    prefix_gpu_bufs_.assign(size_t(max_prefix_entries), GlimmerPrefixGpuBufs{});

    return true;
}

void GlimmerEngine::destroy() {
    clear_prefix_cache();
    for (auto& gbuf : prefix_gpu_bufs_) {
        for (int r = 0; r < tp_; ++r) {
            if (gbuf.d_local_kv[r] || gbuf.d_df2_kv[r]) {
                cudaSetDevice(st_[r].dev_id);
                if (gbuf.d_local_kv[r]) { cudaFree(gbuf.d_local_kv[r]); gbuf.d_local_kv[r] = nullptr; }
                if (gbuf.d_df2_kv[r])   { cudaFree(gbuf.d_df2_kv[r]);   gbuf.d_df2_kv[r]   = nullptr; }
            }
        }
    }
    prefix_gpu_bufs_.clear();
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        if (!s.stream) continue;
        cudaSetDevice(s.dev_id);
        cudaStreamSynchronize(s.stream);
        if (s.ar_pack_s)   cudaStreamSynchronize(s.ar_pack_s);
        if (s.ar_tx_s)     cudaStreamSynchronize(s.ar_tx_s);
        if (s.ar_rx_s)     cudaStreamSynchronize(s.ar_rx_s);
        if (s.ar_unpack_s) cudaStreamSynchronize(s.ar_unpack_s);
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
        cf(s.d_batch_pkt_a); ch(s.h_batch_pkt_a);
        cf(s.d_batch_pkt_b); ch(s.h_batch_pkt_b);
        cf(s.d_dma_my); cf(s.d_dma_peer);
        auto de = [](cudaEvent_t& e) { if (e) { cudaEventDestroy(e); e = nullptr; } };
        auto ds = [](cudaStream_t& st) { if (st) { cudaStreamDestroy(st); st = nullptr; } };
        de(s.ev_ar_start);
        for (int mb = 0; mb < 2; ++mb) {
            de(s.ev_ar_done[mb]);
            de(s.ev_ar_tx_done[mb]);
            for (int stg = 0; stg < kPrefillDmaMaxStages; ++stg) {
                de(s.ev_ar_q[mb][stg]);
                de(s.ev_ar_tx[mb][stg]);
                de(s.ev_ar_rx[mb][stg]);
            }
        }
        for (int sl = 0; sl < kPrefillDmaSlots; ++sl) de(s.ev_dma_slot_rx_done[sl]);
        ds(s.ar_pack_s); ds(s.ar_tx_s); ds(s.ar_rx_s); ds(s.ar_unpack_s);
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
    for (int sl = 0; sl < kPrefillDmaSlots; ++sl) {
        for (int r = 0; r < 2; ++r) {
            if (h_prefill_dma_[sl][r]) {
                cudaFreeHost(h_prefill_dma_[sl][r]);
                h_prefill_dma_[sl][r] = nullptr;
            }
        }
        prefill_dma_slot_used_[sl] = false;
    }
    prefill_mb_tx_used_[0] = prefill_mb_tx_used_[1] = false;
    prefill_mb_rx_used_[0] = prefill_mb_rx_used_[1] = false;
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
        cache_.on_dflash2_changed(slots_, false);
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
    cache_.on_dflash2_changed(slots_, true);
    return true;
}

int GlimmerEngine::free_kv_pages() const {
    return cache_.free_kv_pages();
}

void GlimmerEngine::clear_prefix_cache() {
    cache_.clear_prefix_cache();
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

bool GlimmerEngine::ensure_snapshot_buffers(half** buffers, size_t bytes) {
    if (buffers[0]) return true;
    for (int r = 0; r < tp_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(st_[r].dev_id));
        size_t available, total;
        Q4_CUDA_CHECK(cudaMemGetInfo(&available, &total));
        if (available >= bytes + (512ULL << 20)) {
            auto status = cudaMalloc(&buffers[r], bytes);
            if (status == cudaSuccess) continue;
            if (status != cudaErrorMemoryAllocation) Q4_CUDA_CHECK(status);
            (void)cudaGetLastError();
        }
        for (int allocated = 0; allocated < r; ++allocated) {
            Q4_CUDA_CHECK(cudaSetDevice(st_[allocated].dev_id));
            Q4_CUDA_CHECK(cudaFree(buffers[allocated]));
            buffers[allocated] = nullptr;
        }
        return false;
    }
    return true;
}

void GlimmerEngine::save_prefix_snapshot(int sid, SnapshotPoint point) {
    const bool df2_loaded = (df2_ != nullptr && df2_->is_loaded());
    const SavePlan plan = cache_.plan_save_snapshot(sid, slots_, point, df2_loaded);
    if (plan.action == SaveAction::Skip) return;
    if (plan.action == SaveAction::RefreshOnly) {
        cache_.touch_entry(plan.entry_idx);
        return;
    }

    auto& gbuf = prefix_gpu_bufs_[size_t(plan.entry_idx)];
    const int H_kv = GlimmerConfig::kNKVHead / tp_;
    const size_t local_row_elems   = size_t(H_kv) * 128ULL;
    const size_t local_layer_elems = size_t(GlimmerConfig::kSlidingWindow) * local_row_elems;
    const size_t local_total_bytes = size_t(GlimmerConfig::kLocalLayers) * 2ULL * local_layer_elems * sizeof(half);

    if (!ensure_snapshot_buffers(gbuf.d_local_kv, local_total_bytes)) return;
    const bool saved_df2 = plan.want_df2 &&
        ensure_snapshot_buffers(gbuf.d_df2_kv, df2_->kv_snapshot_bytes_per_rank());

    int32_t src_tail_pg = -1;
    int32_t cow_tail_pg = -1;
    if (!cache_.commit_save_snapshot(sid, slots_, plan, saved_df2, src_tail_pg, cow_tail_pg)) {
        return;
    }
    if (cow_tail_pg >= 0) {
        copy_global_partial_page(src_tail_pg, cow_tail_pg, plan.rem_tokens);
    }

    const int L = plan.seq_len;
    const int win = std::min(L, GlimmerConfig::kSlidingWindow);
    const int start_ring = (L - win) & kLocalRingMask;
    const int n1 = std::min(win, kLocalRing - start_ring);
    const int n2 = win - n1;
    for (int r = 0; r < tp_; ++r) {
        const GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        const size_t slot_base = size_t(sid) * size_t(kLocalRing) * local_row_elems;
        for (int li = 0; li < GlimmerConfig::kLocalLayers; ++li) {
            half* dst_k = gbuf.d_local_kv[r] + (size_t(li) * 2ULL) * local_layer_elems;
            half* dst_v = gbuf.d_local_kv[r] + (size_t(li) * 2ULL + 1ULL) * local_layer_elems;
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

    if (saved_df2) {
        df2_->save_kv_snapshot(gbuf.d_df2_kv[0], tp_ == 2 ? gbuf.d_df2_kv[1] : nullptr, L,
                               st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
    }
}

int GlimmerEngine::try_restore_prefix(int sid, const int32_t* toks, int n, bool has_images) {
    const bool need_df2 = (sid == 0 && df2_ != nullptr && df2_->is_loaded());
    const RestorePlan plan = cache_.prepare_restore_prefix(sid, slots_, toks, n, has_images, need_df2);
    if (!plan.hit) return 0;

    if (plan.rem_tokens > 0) {
        copy_global_partial_page(plan.src_partial_pg, plan.dst_cow_pg, plan.rem_tokens);
    }

    const auto& gbuf = prefix_gpu_bufs_[size_t(plan.entry_idx)];
    const int L = plan.hit_tokens;
    const int H_kv = GlimmerConfig::kNKVHead / tp_;
    const size_t local_row_elems   = size_t(H_kv) * 128ULL;
    const size_t local_layer_elems = size_t(GlimmerConfig::kSlidingWindow) * local_row_elems;
    const int win = plan.win_len;
    const int start_ring = (L - win) & kLocalRingMask;
    const int n1 = std::min(win, kLocalRing - start_ring);
    const int n2 = win - n1;
    for (int r = 0; r < tp_; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        const size_t slot_base = size_t(sid) * size_t(kLocalRing) * local_row_elems;
        for (int li = 0; li < GlimmerConfig::kLocalLayers; ++li) {
            const half* src_k = gbuf.d_local_kv[r] + (size_t(li) * 2ULL) * local_layer_elems;
            const half* src_v = gbuf.d_local_kv[r] + (size_t(li) * 2ULL + 1ULL) * local_layer_elems;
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

    if (plan.restore_df2) {
        df2_->restore_kv_snapshot(gbuf.d_df2_kv[0], tp_ == 2 ? gbuf.d_df2_kv[1] : nullptr, L,
                                  st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
        df2_->reset_high_ids();
        df2_->register_high_ids(toks, L);
    }

    if (sid == 0) {
        suffix_.reset();
        for (int i = 0; i < L; ++i) suffix_.append(toks[i]);
    }
    return L;
}

int GlimmerEngine::alloc_slot() {
    return cache_.alloc_slot(slots_, df2_ != nullptr && df2_->is_loaded());
}

void GlimmerEngine::discard_slot(int sid) {
    if (sid < 0 || sid >= max_slots_) return;
    cache_.discard_slot(sid, slots_);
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

void GlimmerEngine::free_slot(int sid) {
    if (sid < 0 || sid >= max_slots_) return;
    const auto& sl = slots_[size_t(sid)];
    if (sl.active && sl.pos >= GlimmerCachePool::kMinCacheTokens && !sl.has_images) {
        save_prefix_snapshot(sid, SnapshotPoint::OnRelease);
    }
    discard_slot(sid);
}

void GlimmerEngine::reset_slot(int sid) {
    if (sid < 0 || sid >= max_slots_) return;
    free_slot(sid);
    slots_[size_t(sid)].active = true;
    slots_[size_t(sid)].df2_valid = (sid == 0 && df2_ != nullptr && df2_->is_loaded());
}

bool GlimmerEngine::ensure_slot_pages(int sid, int needed_tokens) {
    return cache_.ensure_slot_pages(sid, slots_, needed_tokens);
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
        const int cnt  = T * GlimmerConfig::kEmbd;
        const int mode = is_prefill ? prefill_ar_mode_ : ar_mode_;
        if (mode == 2) {
            k_glimmer_phb_allreduce_f32_via_fp16<<<1, 512, 0, st>>>(
                s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], r, cnt);
        } else if (mode == 1) {
            if (d_indep_flags_[r]) {
                k_glimmer_phb_allreduce_indep_q8<8><<<8, 256, 0, st>>>(
                    s.d_delta, ar_.d_buf[r], d_indep_flags_[r], ar_.d_step[r], s.d_ar_arr, r, cnt);
            } else {
                k_glimmer_phb_allreduce_mcta_q8<<<4, 256, 0, st>>>(
                    s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], s.d_ar_arr, s.d_ar_peer, r, cnt);
            }
        } else if (mode == 4 || mode == 5) {
            k_glimmer_phb_allreduce_mcta_q6<<<4, 256, 0, st>>>(
                s.d_delta, ar_.d_buf[r], ar_.d_flags[r], ar_.d_step[r], s.d_ar_arr, s.d_ar_peer, r, cnt);
        } else if (mode == 3) {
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

template <int TP, bool IS_LOCAL>
static void prefill_attn(GlimmerRankState& s, int layer_idx, int T, int pos_base, int slot_id, bool tc,
                         const GlimmerBatchPacket* d_pkt = nullptr) {
    constexpr int H_kv = GlimmerConfig::kNKVHead / TP;
    constexpr int H_q = GlimmerConfig::kNHead / TP;
    const auto lk = IS_LOCAL ? s.d_local_k[layer_idx] : nullptr;
    const auto lv = IS_LOCAL ? s.d_local_v[layer_idx] : nullptr;
    const auto gkq = IS_LOCAL ? nullptr : s.d_glob_k_qs[layer_idx];
    const auto gkd = IS_LOCAL ? nullptr : s.d_glob_k_d[layer_idx];
    const auto gvq = IS_LOCAL ? nullptr : s.d_glob_v_qs[layer_idx];
    const auto gvd = IS_LOCAL ? nullptr : s.d_glob_v_d[layer_idx];
    const auto ptbl = IS_LOCAL ? nullptr : s.d_page_tbl;
    if (!tc) {
        k_glimmer_attn_prefill_gated_f16<TP, IS_LOCAL><<<dim3(2 * H_kv, T), 256, 0, s.stream>>>(
            s.d_q_buf, s.d_qkv_gate, lk, lv, gkq, gkd, gvq, gvd, ptbl, pos_base, slot_id, s.d_attn_f16);
        return;
    }

    constexpr int warps = 4;
    const dim3 grid(H_kv, kPrefillSplits, (T + warps - 1) / warps);
    k_glimmer_attn_tc_splitk<TP, IS_LOCAL, warps, GlimmerBatchPacket><<<grid, warps * 32, 0, s.stream>>>(
        s.d_q_buf, lk, lv, gkq, gkd, gvq, gvd, ptbl,
        d_pkt ? d_pkt : s.d_batch_pkt, s.d_split_o, s.d_split_m, s.d_split_l, kPrefillSplits);
    k_glimmer_attn_merge_gate_f16<TP><<<dim3(H_q, T), 128, 0, s.stream>>>(
        s.d_split_o, s.d_split_m, s.d_split_l, s.d_qkv_gate, s.d_attn_f16, kPrefillSplits);
}

void GlimmerEngine::enqueue_prefill_dma_ar(int mb, int tok_off, int T, int dev_tok_off, bool overlapped, int stages_override) {
    const int sl   = int((prefill_dma_step_++) % uint64_t(kPrefillDmaSlots));
    const int mode = prefill_ar_mode_;
    const int S    = (stages_override > 0)
        ? std::min(stages_override, kPrefillDmaMaxStages)
        : prefill_dma_stages(T, mode, prefill_ar_pipe_ || prefill_ar_overlap_);
    const int max_blocks = overlapped ? 12 : 64;
    const int cnt  = T * GlimmerConfig::kEmbd;
    const size_t buf_off_f = size_t(tok_off) * GlimmerConfig::kEmbd;
    const size_t bytes_per_tok = (mode == 1)
        ? (size_t(GlimmerConfig::kEmbd / 16) * 18ULL)
        : (mode == 4)
            ? (size_t(GlimmerConfig::kEmbd / 64) * 52ULL)
            : (size_t(GlimmerConfig::kEmbd / 16) * 14ULL);
    const size_t dev_base = size_t(dev_tok_off) * bytes_per_tok;

    for (int r = 0; r < 2; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaEventRecord(s.ev_ar_start, s.stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_pack_s, s.ev_ar_start, 0));
        if (prefill_mb_tx_used_[mb]) {
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_pack_s, s.ev_ar_tx_done[mb], 0));
        }
        if (prefill_dma_slot_used_[sl]) {
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_tx_s, st_[1 - r].ev_dma_slot_rx_done[sl], 0));
        }
        if (prefill_mb_rx_used_[mb]) {
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_rx_s, s.ev_ar_done[mb], 0));
        }
    }

    for (int stg = 0; stg < S; ++stg) {
        int g_lo = 0, n_g = 0;
        size_t off = 0, bytes = 0;
        if (mode == 1) {
            const int total_g8 = (cnt >> 4) >> 3;
            g_lo  = ((stg * total_g8) / S) << 3;
            n_g   = (((stg + 1) * total_g8) / S << 3) - g_lo;
            off   = size_t(g_lo) * 18ULL;
            bytes = size_t(n_g)  * 18ULL;
        } else if (mode == 4) {
            const int total_g4 = (cnt >> 6) >> 2;
            g_lo  = ((stg * total_g4) / S) << 2;
            n_g   = (((stg + 1) * total_g4) / S << 2) - g_lo;
            off   = size_t(g_lo) * 52ULL;
            bytes = size_t(n_g)  * 52ULL;
        } else {
            const int total_g8 = (cnt >> 4) >> 3;
            g_lo  = ((stg * total_g8) / S) << 3;
            n_g   = (((stg + 1) * total_g8) / S << 3) - g_lo;
            off   = size_t(g_lo) * 14ULL;
            bytes = size_t(n_g)  * 14ULL;
        }
        if (n_g <= 0) continue;
        const int blocks = std::min(max_blocks, (n_g + 255) / 256);

        for (int r = 0; r < 2; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            float* buf_ptr = s.d_delta + buf_off_f;
            uint8_t* d_tx  = s.d_dma_my + dev_base + off;
            if (mode == 1)      k_glimmer_q8_pack_stage<<<blocks, 256, 0, s.ar_pack_s>>>(buf_ptr, d_tx, g_lo, n_g);
            else if (mode == 4) k_glimmer_q6_g32_pack_stage<<<blocks, 256, 0, s.ar_pack_s>>>(buf_ptr, d_tx, g_lo, n_g);
            else                k_glimmer_q6_g16_pack_stage<<<blocks, 256, 0, s.ar_pack_s>>>(buf_ptr, d_tx, g_lo, n_g);
            Q4_CUDA_CHECK(cudaEventRecord(s.ev_ar_q[mb][stg], s.ar_pack_s));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_tx_s, s.ev_ar_q[mb][stg], 0));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_prefill_dma_[sl][r] + off, d_tx, bytes, cudaMemcpyDeviceToHost, s.ar_tx_s));
            Q4_CUDA_CHECK(cudaEventRecord(s.ev_ar_tx[mb][stg], s.ar_tx_s));
        }

        for (int r = 0; r < 2; ++r) {
            const int peer = 1 - r;
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            float* buf_ptr = s.d_delta + buf_off_f;
            uint8_t* d_rx  = s.d_dma_peer + dev_base + off;
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_rx_s, st_[peer].ev_ar_tx[mb][stg], 0));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_rx, h_prefill_dma_[sl][peer] + off, bytes, cudaMemcpyHostToDevice, s.ar_rx_s));
            Q4_CUDA_CHECK(cudaEventRecord(s.ev_ar_rx[mb][stg], s.ar_rx_s));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_unpack_s, s.ev_ar_rx[mb][stg], 0));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.ar_unpack_s, s.ev_ar_q[mb][stg], 0));
            if (mode == 1)      k_glimmer_q8_unpack_add_stage<<<blocks, 256, 0, s.ar_unpack_s>>>(buf_ptr, d_rx, g_lo, n_g);
            else if (mode == 4) k_glimmer_q6_g32_unpack_add_stage<<<blocks, 256, 0, s.ar_unpack_s>>>(buf_ptr, d_rx, g_lo, n_g);
            else                k_glimmer_q6_g16_unpack_add_stage<<<blocks, 256, 0, s.ar_unpack_s>>>(buf_ptr, d_rx, g_lo, n_g);
        }
    }

    for (int r = 0; r < 2; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        Q4_CUDA_CHECK(cudaEventRecord(s.ev_ar_tx_done[mb], s.ar_tx_s));
        Q4_CUDA_CHECK(cudaEventRecord(s.ev_dma_slot_rx_done[sl], s.ar_rx_s));
        Q4_CUDA_CHECK(cudaEventRecord(s.ev_ar_done[mb], s.ar_unpack_s));
    }
    prefill_dma_slot_used_[sl] = true;
    prefill_mb_tx_used_[mb]    = true;
    prefill_mb_rx_used_[mb]    = true;
}

void GlimmerEngine::enqueue_prefill_tp2(int chunk, bool record_taps, int pos_base, int slot_id) {
    constexpr int H        = GlimmerConfig::kEmbd;
    constexpr int NG64     = H / 64;
    constexpr int H_q      = GlimmerConfig::kNHead / 2;
    constexpr int H_kv     = GlimmerConfig::kNKVHead / 2;
    constexpr int Q_dim    = H_q * GlimmerConfig::kHeadDim;
    constexpr int KV_dim   = H_kv * GlimmerConfig::kHeadDim;
    constexpr int qkvg_dim = 2 * Q_dim + 2 * KV_dim;

    const bool nv_qkv  = model_->use_nvfp4(kNvQkvGate);
    const bool nv_o    = model_->use_nvfp4(kNvOProj);
    const bool nv_gu   = model_->use_nvfp4(kNvMlpGU);
    const bool nv_down = model_->use_nvfp4(kNvMlpDown);
    const bool nv_lm   = model_->use_nvfp4(kNvLmHead);

    int t_a = chunk, t_b = 0;
    const bool split = prefill_ar_overlap_ && plan_prefill_microbatches(chunk, t_a, t_b);

    auto make_act_view = [&](const GlimmerRankState& s, int tok_off) -> ActI8_G64 {
        if (!split) return s.d_act;
        return ActI8_G64{
            s.d_act.q     + size_t(tok_off) * H,
            s.d_act.sc    + size_t(tok_off) * NG64,
            s.d_act.bias8 + size_t(tok_off) * NG64,
            nullptr
        };
    };

    auto run_input_norm = [&](int mb, int tok_off, int T_mb) {
        (void)mb;
        for (int r = 0; r < 2; ++r) {
            const GlimmerRankGPU& gm = model_->gpu[r];
            GlimmerRankState& s      = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            const float* res_mb = s.d_residual + size_t(tok_off) * H;
            if (nv_qkv) {
                k_glimmer_rmsnorm_f32_to_f16<<<T_mb, 256, 0, s.stream>>>(
                    res_mb, gm.layers[0].input_ln, s.d_h_f16 + size_t(tok_off) * H, GlimmerConfig::kRmsEps);
            } else {
                k_glimmer_rmsnorm_f32_to_i8_g64<<<T_mb, 256, 0, s.stream>>>(
                    res_mb, gm.layers[0].input_ln, make_act_view(s, tok_off), GlimmerConfig::kRmsEps);
            }
        }
    };

    auto wait_ar_and_prn = [&](int mb, int tok_off, int T_mb, int il, bool is_ffn) {
        for (int r = 0; r < 2; ++r) {
            const GlimmerRankGPU& gm = model_->gpu[r];
            const GlimmerLayerWeightsGPU& lw = gm.layers[il];
            GlimmerRankState& s      = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.ev_ar_done[mb], 0));

            const float* post_w = is_ffn ? lw.post_ffn_ln : lw.post_attn_ln;
            const float* next_w = is_ffn
                ? ((il + 1 < GlimmerConfig::kLayers) ? gm.layers[il + 1].input_ln : gm.final_norm)
                : lw.pre_ffn_ln;
            const bool out_f16  = is_ffn
                ? ((il + 1 < GlimmerConfig::kLayers) ? nv_qkv : nv_lm)
                : nv_gu;
            const int tap_idx   = (is_ffn && record_taps) ? tap_slot_for_layer(il) : -1;
            float* tap_ptr      = (tap_idx >= 0)
                ? (s.d_taps + size_t(tok_off) * GlimmerConfig::kDf2NumTaps * H)
                : nullptr;
            const int tap_off   = (tap_idx >= 0) ? (tap_idx * H) : 0;

            float* res_mb = s.d_residual + size_t(tok_off) * H;
            const float* del_mb = s.d_delta + size_t(tok_off) * H;
            if (out_f16) {
                k_glimmer_post_res_prenorm<<<T_mb, 256, 0, s.stream>>>(
                    res_mb, del_mb, post_w, next_w, s.d_h_f16 + size_t(tok_off) * H,
                    tap_ptr, GlimmerConfig::kDf2NumTaps * H, tap_off);
            } else {
                k_glimmer_post_res_prenorm_i8_g64<<<T_mb, 256, 0, s.stream>>>(
                    res_mb, del_mb, post_w, next_w, make_act_view(s, tok_off),
                    tap_ptr, GlimmerConfig::kDf2NumTaps * H, tap_off);
            }
        }
    };

    auto run_attn_oproj = [&](int mb, int tok_off, int T_mb, int il) {
        const bool is_glob = GlimmerConfig::is_global(il);
        const int  li      = GlimmerConfig::local_idx(il);
        const int  gi      = GlimmerConfig::global_idx(il);
        const int  pos_mb  = pos_base + tok_off;
        for (int r = 0; r < 2; ++r) {
            const GlimmerRankGPU& gm = model_->gpu[r];
            const GlimmerLayerWeightsGPU& lw = gm.layers[il];
            GlimmerRankState& s      = st_[r];
            cudaStream_t st          = s.stream;
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));

            const GlimmerBatchPacket* d_pkt = !split ? s.d_batch_pkt : ((mb == 0) ? s.d_batch_pkt_a : s.d_batch_pkt_b);
            if (nv_qkv) {
                launch_gemm_nvfp4_mma<0>(lw.qkv_gate_nv, s.d_h_f16 + size_t(tok_off) * H, s.d_qkv_gate, T_mb, st);
            } else {
                launch_gemm_u4s8_mma<0>(lw.qkv_gate, make_act_view(s, tok_off), s.d_qkv_gate, T_mb, st);
            }

            ActI8_G64 o_act = split ? ActI8_G64{s.d_act_mlp.q, s.d_act_mlp.sc, s.d_act_mlp.bias8, nullptr} : s.d_act;
            if (!is_glob) {
                k_glimmer_qk_prep_store<2, true, GlimmerBatchPacket><<<dim3(H_q + H_kv, T_mb), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, s.d_local_k[li], s.d_local_v[li],
                    nullptr, nullptr, nullptr, nullptr, nullptr, d_pkt);
                prefill_attn<2, true>(s, li, T_mb, pos_mb, slot_id, tc_local_prefill_, d_pkt);
            } else {
                k_glimmer_qk_prep_store<2, false, GlimmerBatchPacket><<<dim3(H_q + H_kv, T_mb), 128, 0, st>>>(
                    s.d_qkv_gate, s.d_q_buf, nullptr, nullptr,
                    s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                    s.d_page_tbl, d_pkt);
                prefill_attn<2, false>(s, gi, T_mb, pos_mb, slot_id, tc_prefill_, d_pkt);
            }
            if (!nv_o) quantize_f16_to_i8_g64(s.d_attn_f16, o_act, T_mb, lw.o_proj.cols, st);

            float* del_mb = s.d_delta + size_t(tok_off) * H;
            if (nv_o) launch_gemm_nvfp4_mma<0>(lw.o_proj_nv, s.d_attn_f16, del_mb, T_mb, st);
            else      launch_gemm_u4s8_mma<0>(lw.o_proj, o_act, del_mb, T_mb, st);
        }
    };

    // For global layers in split mode: compute QKV+QK-prep per microbatch (so A overlaps
    // with prev layer's MLP B AllReduce!), run Global Attention ONCE over the full chunk
    // (avoiding 2x long-context KV cache reads!), then split O_proj + MLP back into A/B.
    auto run_glob_qkv_prep = [&](int mb, int tok_off, int T_mb, int il) {
        const int gi = GlimmerConfig::global_idx(il);
        for (int r = 0; r < 2; ++r) {
            const GlimmerRankGPU& gm = model_->gpu[r];
            const GlimmerLayerWeightsGPU& lw = gm.layers[il];
            GlimmerRankState& s      = st_[r];
            cudaStream_t st          = s.stream;
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));

            float* qkv_mb = s.d_qkv_gate + size_t(tok_off) * qkvg_dim;
            float* q_mb   = s.d_q_buf    + size_t(tok_off) * Q_dim;
            const GlimmerBatchPacket* d_pkt = (mb == 0) ? s.d_batch_pkt_a : s.d_batch_pkt_b;
            if (nv_qkv) {
                launch_gemm_nvfp4_mma<0>(lw.qkv_gate_nv, s.d_h_f16 + size_t(tok_off) * H, qkv_mb, T_mb, st);
            } else {
                launch_gemm_u4s8_mma<0>(lw.qkv_gate, make_act_view(s, tok_off), qkv_mb, T_mb, st);
            }
            k_glimmer_qk_prep_store<2, false, GlimmerBatchPacket><<<dim3(H_q + H_kv, T_mb), 128, 0, st>>>(
                qkv_mb, q_mb, nullptr, nullptr,
                s.d_glob_k_qs[gi], s.d_glob_k_d[gi], s.d_glob_v_qs[gi], s.d_glob_v_d[gi],
                s.d_page_tbl, d_pkt);
        }
    };

    auto run_glob_attn_full = [&](int il) {
        const int gi = GlimmerConfig::global_idx(il);
        for (int r = 0; r < 2; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            prefill_attn<2, false>(s, gi, chunk, pos_base, slot_id, tc_prefill_, s.d_batch_pkt);
        }
    };

    auto run_oproj_slice = [&](int tok_off, int T_mb, int il) {
        for (int r = 0; r < 2; ++r) {
            const GlimmerRankGPU& gm = model_->gpu[r];
            const GlimmerLayerWeightsGPU& lw = gm.layers[il];
            GlimmerRankState& s      = st_[r];
            cudaStream_t st          = s.stream;
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));

            const half* attn_mb = s.d_attn_f16 + size_t(tok_off) * Q_dim;
            float* del_mb       = s.d_delta + size_t(tok_off) * H;
            if (nv_o) {
                launch_gemm_nvfp4_mma<0>(lw.o_proj_nv, attn_mb, del_mb, T_mb, st);
            } else {
                ActI8_G64 o_act{s.d_act_mlp.q, s.d_act_mlp.sc, s.d_act_mlp.bias8, nullptr};
                quantize_f16_to_i8_g64(attn_mb, o_act, T_mb, lw.o_proj.cols, st);
                launch_gemm_u4s8_mma<0>(lw.o_proj, o_act, del_mb, T_mb, st);
            }
        }
    };

    auto run_mlp = [&](int mb, int tok_off, int T_mb, int il) {
        (void)mb;
        for (int r = 0; r < 2; ++r) {
            const GlimmerRankGPU& gm = model_->gpu[r];
            const GlimmerLayerWeightsGPU& lw = gm.layers[il];
            GlimmerRankState& s      = st_[r];
            cudaStream_t st          = s.stream;
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));

            float* del_mb = s.d_delta + size_t(tok_off) * H;
            ActI8_G64 x_act = make_act_view(s, tok_off);
            if (lw.mlp_u3) {
                const dim3 grid_gu((lw.mlp_gate_u3.rows + 31) / 32, (T_mb + 63) / 64);
                k_mlp_gate_up_silu_u3s8_mma_prefill<<<grid_gu, 128, 0, st>>>(lw.mlp_gate_u3, lw.mlp_up_u3, x_act, s.d_mlp_mid, T_mb);
                quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T_mb, lw.mlp_down_u3.cols, st);
                const dim3 grid_dn((lw.mlp_down_u3.rows + 63) / 64, (T_mb + 63) / 64);
                k_gemm_u3s8_mma_prefill<0><<<grid_dn, 128, 0, st>>>(lw.mlp_down_u3, s.d_act_mlp, del_mb, T_mb);
            } else {
                if (nv_gu) {
                    launch_mlp_gate_up_silu_nvfp4_mma(lw.mlp_gate_nv, lw.mlp_up_nv, s.d_h_f16 + size_t(tok_off) * H, s.d_mlp_mid, T_mb, st);
                } else {
                    launch_mlp_gate_up_silu_u4s8_mma(lw.mlp_gate, lw.mlp_up, x_act, s.d_mlp_mid, T_mb, st);
                }
                if (nv_down) {
                    launch_gemm_nvfp4_mma<0>(lw.mlp_down_nv, s.d_mlp_mid, del_mb, T_mb, st);
                } else {
                    quantize_f16_to_i8_g64(s.d_mlp_mid, s.d_act_mlp, T_mb, lw.mlp_down.cols, st);
                    launch_gemm_u4s8_mma<0>(lw.mlp_down, s.d_act_mlp, del_mb, T_mb, st);
                }
            }
        }
    };

    if (!split) {
        run_input_norm(0, 0, chunk);
        for (int il = 0; il < GlimmerConfig::kLayers; ++il) {
            run_attn_oproj(0, 0, chunk, il);
            enqueue_prefill_dma_ar(0, 0, chunk, 0, /*overlapped=*/false);
            wait_ar_and_prn(0, 0, chunk, il, /*is_ffn=*/false);

            run_mlp(0, 0, chunk, il);
            enqueue_prefill_dma_ar(0, 0, chunk, 0, /*overlapped=*/false);
            wait_ar_and_prn(0, 0, chunk, il, /*is_ffn=*/true);
        }
    } else {
        // Causal Microbatch Ping-Pong with unsplit Global Attention:
        //   - Local layers (39/52): overlap AR(A) || Attn(B), AR(B) || MLP(A), AR(A) || MLP(B), AR(B) || next Attn(A).
        //   - Global layers (13/52): keep single full-chunk Global Attention pass (avoids 2x long-ctx KV reads),
        //     then overlap O_proj(B) with AR(O A), MLP(A) with AR(O B), MLP(B) with AR(MLP A).
        const int s_tight = (t_a >= 384) ? ((prefill_ar_mode_ == 1) ? 8 : 6) : 4;
        const int s_wide  = (t_a >= 384) ? 4 : 2;
        for (int il = 0; il < GlimmerConfig::kLayers; ++il) {
            const bool is_glob = GlimmerConfig::is_global(il);
            if (!is_glob) {
                if (il == 0) run_input_norm(0, 0, t_a);
                else         wait_ar_and_prn(0, 0, t_a, il - 1, /*is_ffn=*/true);
                run_attn_oproj(0, 0, t_a, il);
                enqueue_prefill_dma_ar(0, 0, t_a, 0, /*overlapped=*/true, s_tight);

                if (il == 0) run_input_norm(1, t_a, t_b);
                else         wait_ar_and_prn(1, t_a, t_b, il - 1, /*is_ffn=*/true);
                run_attn_oproj(1, t_a, t_b, il);
                enqueue_prefill_dma_ar(1, t_a, t_b, t_a, /*overlapped=*/true, s_wide);
            } else {
                // Global layer: QKV+prep A overlaps prev layer's MLP B AR; full-chunk Global Attn reads KV ONCE!
                if (il == 0) run_input_norm(0, 0, t_a);
                else         wait_ar_and_prn(0, 0, t_a, il - 1, /*is_ffn=*/true);
                run_glob_qkv_prep(0, 0, t_a, il);

                if (il == 0) run_input_norm(1, t_a, t_b);
                else         wait_ar_and_prn(1, t_a, t_b, il - 1, /*is_ffn=*/true);
                run_glob_qkv_prep(1, t_a, t_b, il);

                run_glob_attn_full(il);

                run_oproj_slice(0, t_a, il);
                enqueue_prefill_dma_ar(0, 0, t_a, 0, /*overlapped=*/true, s_tight);

                run_oproj_slice(t_a, t_b, il);
                enqueue_prefill_dma_ar(1, t_a, t_b, t_a, /*overlapped=*/true, s_wide);
            }

            // MLP A (overlaps with Attn B AllReduce!)
            wait_ar_and_prn(0, 0, t_a, il, /*is_ffn=*/false);
            run_mlp(0, 0, t_a, il);
            enqueue_prefill_dma_ar(0, 0, t_a, 0, /*overlapped=*/true, s_wide);

            // MLP B (overlaps with MLP A AllReduce!)
            wait_ar_and_prn(1, t_a, t_b, il, /*is_ffn=*/false);
            run_mlp(1, t_a, t_b, il);
            enqueue_prefill_dma_ar(1, t_a, t_b, t_a, /*overlapped=*/true, s_tight);
        }
        // Final layer epilogue
        wait_ar_and_prn(0, 0, t_a, GlimmerConfig::kLayers - 1, /*is_ffn=*/true);
        wait_ar_and_prn(1, t_a, t_b, GlimmerConfig::kLayers - 1, /*is_ffn=*/true);
    }

    // Ensure synchronizing comp_stream also guarantees all DMA TX streams have drained
    for (int r = 0; r < 2; ++r) {
        GlimmerRankState& s = st_[r];
        Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
        if (prefill_mb_tx_used_[0]) Q4_CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.ev_ar_tx_done[0], 0));
        if (split && prefill_mb_tx_used_[1]) Q4_CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.ev_ar_tx_done[1], 0));
    }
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
                    prefill_attn<1, true>(s, li, T, pos_base, slot_id, tc_local_prefill_);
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
                    prefill_attn<1, false>(s, gi, T, pos_base, slot_id, tc_prefill_);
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
                    prefill_attn<2, true>(s, li, T, pos_base, slot_id, tc_local_prefill_);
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
                    prefill_attn<2, false>(s, gi, T, pos_base, slot_id, tc_prefill_);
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
    if (sid == 0 && sl.df2_valid && df2_) {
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
            sl.df2_valid = (df2_ != nullptr && df2_->is_loaded());
        }
    }

    if (!ensure_slot_pages(sid, sl.pos + (n - off))) {
        res.out_of_kv = true;
        return res;
    }
    sync_page_table(sid);

    const PrefillCheckpoints cp = plan_prefill_checkpoints(
        toks, n, sl.pos, off,
        cache_.prefix_cache_enabled(), cache_.turn_cache_enabled(),
        sl.has_images, kPrefillChunkMax);
    int sys_checkpoint  = cp.sys_checkpoint;
    int turn_checkpoint = cp.turn_checkpoint;

    const int final_pos = sl.pos + (n - off);
    const bool has_df2_slot = sl.df2_valid;

    const bool allow_macro = use_prefill_dma_ && prefill_ar_overlap_;
    int img_cursor = 0;
    std::vector<int> chunk_img_idx;
    while (off < n) {
        const int pos_base = sl.pos;
        int chunk = (allow_macro && (n - off) >= kPrefillMacroChunkMax)
            ? kPrefillMacroChunkMax
            : std::min(kPrefillChunkMax, n - off);
        if (sys_checkpoint > pos_base && pos_base + chunk > sys_checkpoint) {
            chunk = std::min(kPrefillChunkMax, sys_checkpoint - pos_base);
        }
        if (turn_checkpoint > pos_base && pos_base + chunk > turn_checkpoint) {
            chunk = std::min(kPrefillChunkMax, turn_checkpoint - pos_base);
        }
        if (df2_prefill_skip_ && has_df2_slot && chunk > kPrefillChunkMax &&
            !prefill_needs_taps(pos_base, kPrefillChunkMax, final_pos, sys_checkpoint, turn_checkpoint) &&
            prefill_needs_taps(pos_base, chunk, final_pos, sys_checkpoint, turn_checkpoint)) {
            chunk = kPrefillChunkMax;
        }
        const bool is_last_chunk = (off + chunk == n);
        const bool record_df2_taps = !df2_prefill_skip_ ||
            (has_df2_slot && prefill_needs_taps(pos_base, chunk, final_pos, sys_checkpoint, turn_checkpoint));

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

        int mb_a = chunk, mb_b = 0;
        const bool use_dma_split = use_prefill_dma_ && prefill_ar_overlap_ && plan_prefill_microbatches(chunk, mb_a, mb_b);
        for (int r = 0; r < tp_; ++r) {
            GlimmerRankState& s = st_[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
            s.h_batch_pkt->pos_base = pos_base;
            s.h_batch_pkt->T        = chunk;
            s.h_batch_pkt->slot_id  = sid;
            s.h_batch_pkt->is_tree  = 0;
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_batch_pkt, s.h_batch_pkt, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice, s.stream));
            if (use_dma_split) {
                s.h_batch_pkt_a->pos_base = pos_base;
                s.h_batch_pkt_a->T        = mb_a;
                s.h_batch_pkt_a->slot_id  = sid;
                s.h_batch_pkt_a->is_tree  = 0;
                Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_batch_pkt_a, s.h_batch_pkt_a, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice, s.stream));
                s.h_batch_pkt_b->pos_base = pos_base + mb_a;
                s.h_batch_pkt_b->T        = mb_b;
                s.h_batch_pkt_b->slot_id  = sid;
                s.h_batch_pkt_b->is_tree  = 0;
                Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_batch_pkt_b, s.h_batch_pkt_b, sizeof(GlimmerBatchPacket), cudaMemcpyHostToDevice, s.stream));
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(s.d_residual, st_[0].h_emb_stage,
                size_t(chunk) * GlimmerConfig::kEmbd * sizeof(float), cudaMemcpyHostToDevice, s.stream));
        }

        auto run_lm_head = [&](int r) {
            GlimmerRankState& s = st_[r];
            const GlimmerRankGPU& gm = model_->gpu[r];
            Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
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
        };

        if (use_prefill_dma_) {
            enqueue_prefill_tp2(chunk, record_df2_taps, pos_base, sid);
            if (is_last_chunk) {
                for (int r = 0; r < 2; ++r) run_lm_head(r);
            }
        } else {
            auto run_rank = [&](int r) {
                GlimmerRankState& s = st_[r];
                Q4_CUDA_CHECK(cudaSetDevice(s.dev_id));
                enqueue_layers_batch(r, chunk, /*is_prefill=*/true, record_df2_taps, pos_base, sid);
                if (is_last_chunk) run_lm_head(r);
            };
            if (tp_ == 1) {
                run_rank(0);
            } else {
                std::thread t1(run_rank, 1);
                run_rank(0);
                t1.join();
            }
        }

        if (has_df2_slot && record_df2_taps) {
            for (int tap_off_t = 0; tap_off_t < chunk; tap_off_t += kPrefillChunkMax) {
                const int tap_n = std::min(kPrefillChunkMax, chunk - tap_off_t);
                const size_t tap_f = size_t(tap_off_t) * GlimmerConfig::kDf2NumTaps * GlimmerConfig::kEmbd;
                df2_->append_context_taps(st_[0].d_taps + tap_f, tp_ == 2 ? (st_[1].d_taps + tap_f) : nullptr,
                                          pos_base + tap_off_t, tap_n, st_[0].stream, tp_ == 2 ? st_[1].stream : nullptr);
            }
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
            save_prefix_snapshot(sid, SnapshotPoint::DuringPrefill);
            sys_checkpoint = -1;
        }
        if (turn_checkpoint > 0 && sl.pos == turn_checkpoint) {
            save_prefix_snapshot(sid, SnapshotPoint::DuringPrefill);
            turn_checkpoint = -1;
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
            sl.df2_valid = false;
        }
    }
    return true;
}

void GlimmerEngine::commit_verify(int sid, int n_commit, const int32_t* committed_toks) {
    auto& sl = slots_[size_t(sid)];
    if (sid == 0 && sl.df2_valid && df2_ && n_commit > 0) {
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
    q4::SpecStats* stats, bool stop_at_turn_end
) {
    auto& sl = slots_[size_t(sid)];
    max_k = std::clamp(max_k, 1, kMaxVerifyT - 1);
    const bool greedy = (sp.temperature <= 0.0f);
    const bool df2_ready = (sid == 0 && sl.df2_valid && use_dflash2 && df2_ && df2_->is_loaded());

    // The verified inputs are the anchor plus all outputs except the last. Leave
    // the stop token for the daemon, but never feed it or later guesses into the
    // cached history or DFlash-2 ring. Truncating on release would be too late.
    auto commit = [&](const int32_t* inputs, std::vector<int32_t>& emitted) {
        const int n_draft = int(emitted.size()) - 1;
        if (stop_at_turn_end) trim_after_turn_end(emitted);
        const int count = int(emitted.size());
        commit_verify(sid, count, inputs);
        if (sid == 0) {
            for (int32_t tok : emitted) suffix_.append(tok);
            if (df2_) df2_->register_high_ids(emitted.data(), count);
        }
        if (stats) stats->draft_accepted += std::min(n_draft, count);
    };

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
        commit(win_toks, accepted);
        if (stats) stats->commit_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cm0).count();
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
        commit(win_toks, dec.accepted_tokens);
        if (stats) stats->commit_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cm0).count();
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
    commit(vbuf, dec.accepted_tokens);
    if (stats) stats->commit_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - cm0).count();
    return dec.accepted_tokens;
}

} // namespace glimmer
