#pragma once

#include "../comm_pcie.cuh"
#include "../sampler.hpp"
#include "../spec_driver.hpp"
#include "../spec_policy.hpp"
#include "../suffix_drafter.hpp"
#include "glimmer_config.hpp"
#include "glimmer_kernels.cuh"
#include "glimmer_model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {

static constexpr int kMaxVerifyT      = 32;   // Up to 32-node speculative tree (or linear suffix)
static constexpr int kPrefillChunkMax = 512;  // 512 * 6656 = 3.4M <= PhbAllReduce2::kMaxElems!

struct GlimmerSlot {
    bool active     = false;
    bool has_images = false;
    int  pos        = 0;
    std::vector<int32_t> pages;
    std::vector<int32_t> history;
};

struct GlimmerPrefixEntry {
    bool valid   = false;
    bool has_df2 = false;
    int  win_len = 0;
    uint64_t last_used = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> global_pages;
    // Contiguous GPU snapshots per rank:
    //   d_local_kv[r]: [39 layers][2 (K,V)][kSlidingWindow][H_kv][128] FP16
    //   d_df2_kv[r]:   [5 layers][2 (K,V)][kKvRing][df2_H_kv][128] FP16
    half* d_local_kv[2] = {nullptr, nullptr};
    half* d_df2_kv[2]   = {nullptr, nullptr};
};

struct GlimmerStepResult {
    int32_t next_token = -1;
    bool    out_of_kv  = false;
};

struct GlimmerRankState {
    int dev_id = 0;
    cudaStream_t stream = nullptr;

    // 39 Local SWA FP16 ring buffers: [39][max_slots * kLocalRing * H_kv * 128]
    half* d_local_k[GlimmerConfig::kLocalLayers] = {};
    half* d_local_v[GlimmerConfig::kLocalLayers] = {};

    // 13 Global NoPE Paged int8 KV pools: [13][max_pages * 128 * H_kv * 128]
    int8_t* d_glob_k_qs[GlimmerConfig::kGlobalLayers] = {};
    half*   d_glob_k_d[GlimmerConfig::kGlobalLayers]  = {};
    int8_t* d_glob_v_qs[GlimmerConfig::kGlobalLayers] = {};
    half*   d_glob_v_d[GlimmerConfig::kGlobalLayers]  = {};

    // Active slot page table on device: [max_pages] (single-slot graphs)
    int32_t* d_page_tbl = nullptr;
    int      uploaded_pages = 0;
    int      uploaded_slot  = -1;

    // All-slots contiguous page table for ragged continuous batching: [max_slots * max_pages]
    int32_t* d_ragged_page_tbl = nullptr;
    std::vector<int> ragged_uploaded_pages;

    // CUDA-Graph input packets (device + pinned host)
    GlimmerStepPacket*   d_step_pkt   = nullptr;
    GlimmerStepPacket*   h_step_pkt   = nullptr;
    GlimmerBatchPacket*  d_batch_pkt  = nullptr;
    GlimmerBatchPacket*  h_batch_pkt  = nullptr;
    GlimmerRaggedPacket* d_ragged_pkt = nullptr;
    GlimmerRaggedPacket* h_ragged_pkt = nullptr;

    // Activation scratch (sized for kPrefillChunkMax = 512 tokens)
    float* d_residual  = nullptr; // [512, 6656]
    half*  d_h_f16     = nullptr; // [512, 6656]
    float* d_delta     = nullptr; // [512, 6656] (o_proj & mlp_down output)
    float* d_qkv_gate  = nullptr; // [512, (2*H_q + 2*H_kv)*128]
    float* d_q_buf     = nullptr; // [512, H_q, 128]
    half*  d_attn_f16  = nullptr; // [512, H_q * 128]
    half*  d_mlp_mid   = nullptr; // [512, inter_loc]
    uint2* d_xpk       = nullptr; // K-tile-packed FP16 X scratch for NVFP4 verify (T <= 32, ~1.28 MB)
    uint2* d_xpk_mlp   = nullptr; // Non-aliasing K-tile-packed FP16 MLP intermediate scratch (~1.28 MB)
    uint4* d_qpk       = nullptr; // K-tile-packed ActI8_G64 X scratch for U4xS8 verify (T <= 24, ~0.16 MB)
    uint4* d_qpk_mlp   = nullptr; // Non-aliasing K-tile-packed ActI8_G64 MLP intermediate scratch (~0.48 MB)
    ActI8_G64 d_act    = {};      // Dynamic per-64 INT8 activation staging [512, max(H, inter_loc)]
    ActI8_G64 d_act_mlp = {};     // Non-aliasing MLP intermediate ActI8_G64 [512, inter_loc]

    float* d_split_o   = nullptr;
    float* d_split_m   = nullptr;
    float* d_split_l   = nullptr;

    // LM head logits & argmax staging (sized for T <= kMaxVerifyT = 24)
    float*    d_logits        = nullptr; // [24, lm_rows]
    float*    d_argmax_blk_v  = nullptr; // [24, 64]
    int32_t*  d_argmax_blk_i  = nullptr; // [24, 64]
    float*    d_argmax_v      = nullptr; // [24]
    int32_t*  d_argmax_i      = nullptr; // [24]
    float*    h_argmax_v      = nullptr; // pinned [24]
    int32_t*  h_argmax_i      = nullptr; // pinned [24]
    uint64_t* d_argmax_packed = nullptr; // [24] fused greedy LM head argmax
    uint64_t* h_argmax_packed = nullptr; // pinned [24]
    int32_t*  d_tok_ids       = nullptr; // [24] GPU-resident emb lookup token IDs
    int32_t*  h_tok_ids       = nullptr; // pinned [24]

    // GPU Fast Exact Vocab Stats (Max + LogSumExp) + Top-128 staging (T <= 24)
    float*   d_vs_blk_max  = nullptr; // [24, 64]
    float*   d_vs_blk_sum  = nullptr; // [24, 64]
    float*   d_vs_blk_v    = nullptr; // [24, 512]
    int32_t* d_vs_blk_i    = nullptr; // [24, 512]
    int32_t* d_vs_draft_id = nullptr; // [24]
    int32_t* h_vs_draft_id = nullptr; // pinned [24]
    float*   d_vs_max      = nullptr; // [24]
    float*   d_vs_sum      = nullptr; // [24]
    float*   d_vs_draft_l  = nullptr; // [24]
    float*   d_vs_top_v    = nullptr; // [24, 128]
    int32_t* d_vs_top_i    = nullptr; // [24, 128]
    float*   h_vs_max      = nullptr; // pinned [24]
    float*   h_vs_sum      = nullptr; // pinned [24]
    float*   h_vs_draft_l  = nullptr; // pinned [24]
    float*   h_vs_top_v    = nullptr; // pinned [24, 128]
    int32_t* h_vs_top_i    = nullptr; // pinned [24, 128]

    // Pinned host embedding staging [512, 6656]
    float* h_emb_stage = nullptr;

    // DFlash-2 hidden taps (rank 0 only): [512, 5 * 6656]
    float* d_taps = nullptr;

    // 4-CTA / 8-CTA PHB AllReduce local arrival/relay barriers [q4::PhbAllReduce2::kSlots]
    uint32_t* d_ar_arr  = nullptr;
    uint64_t* d_ar_peer = nullptr;

    // Device pointer tables & packet for in-place speculative tree KV/tap compaction
    half**   d_local_k_ptrs   = nullptr; // [39]
    half**   d_local_v_ptrs   = nullptr; // [39]
    int8_t** d_glob_k_qs_ptrs = nullptr; // [13]
    half**   d_glob_k_d_ptrs  = nullptr; // [13]
    int8_t** d_glob_v_qs_ptrs = nullptr; // [13]
    half**   d_glob_v_d_ptrs  = nullptr; // [13]
    GlimmerCompactPacket* d_compact_pkt = nullptr;
    GlimmerCompactPacket* h_compact_pkt = nullptr;

    // CUDA Graphs:
    //   graph_t1: T=1 step (logits + argmax + taps)
    //   graph_verify_greedy[T]: T=2..16 fused greedy verify (GPU emb + fused LM argmax + taps!)
    //   graph_verify[T]: T=2..16 full-logits verify (for stochastic verify!)
    //   graph_ragged[B]: B=2..16 ragged continuous batching step!
    cudaGraphExec_t graph_t1 = nullptr;
    cudaGraphExec_t graph_verify_greedy[kMaxVerifyT + 1] = {};
    cudaGraphExec_t graph_verify[kMaxVerifyT + 1] = {};
    cudaGraphExec_t graph_ragged[kMaxRaggedB + 1] = {};
};

class GlimmerDFlash2; // forward decl

class GlimmerEngine {
public:
    bool init(const GlimmerModel* model, int max_seq = 65536, bool use_graphs = true, int max_slots = 8);
    void destroy();

    bool init_dflash2(const std::string& assistant_dir, std::string& err);
    bool dflash2_loaded() const { return df2_ != nullptr; }
    bool has_dflash2() const { return df2_ != nullptr; }

    int max_seq() const { return max_seq_; }
    int max_slots() const { return max_slots_; }
    int max_pages() const { return max_pages_; }
    int free_pages() const { return free_kv_pages(); }
    int free_kv_pages() const;
    int tp() const { return tp_; }
    bool tc_prefill() const { return tc_prefill_; }
    int last_prefix_hit_tokens() const { return last_prefix_hit_tokens_; }
    uint64_t prefix_cache_hits() const { return prefix_cache_hits_; }
    uint64_t prefix_cache_tokens() const { return prefix_cache_tokens_; }
    void clear_prefix_cache();
    const GlimmerModel* model() const { return model_; }
    q4::SpecDraftPolicy& spec_policy() { return spec_policy_; }

    // Slot management (compatible with daemon_common.hpp!)
    int  alloc_slot();
    void free_slot(int sid);
    void reset_slot(int sid);
    int  slot_pos(int sid) const { return slots_[size_t(sid)].pos; }
    int  slot_pages(int sid) const { return int(slots_[size_t(sid)].pages.size()); }
    bool ensure_slot_pages(int sid, int needed_tokens);

    // Core inference APIs
    // 1. Full logits dump for a single token at current pos (for exact parity testing!)
    bool forward_logits_single(int sid, int32_t tok, std::vector<float>& out_logits);

    // 2. Prefill prompt tokens (chunked T<=512, optional [n_img, 6656] vision embeddings),
    //    reusing cached KV prefixes when available and returning sampled/greedy next token
    GlimmerStepResult prefill_slot(
        int sid, const int32_t* toks, int n,
        const q4::SamplingParams& sp, q4::FastRng& rng,
        const float* img_embs = nullptr, int n_img = 0
    );

    // 3. Fast T=1 decode step (CUDA-graphed when use_graphs_==true)
    GlimmerStepResult step_slot(
        int sid, int32_t tok,
        const q4::SamplingParams& sp, q4::FastRng& rng
    );

    // 4. Batched T=2..24 speculative verify (greedy linear, greedy tree & stochastic)
    bool verify_greedy(int sid, const int32_t* toks, int T, int32_t* out_argmax);
    bool verify_greedy_tree(
        int sid, const int32_t* toks, const int32_t* depth, const uint32_t* mask,
        int T, int32_t* out_argmax
    );
    void compact_tree_kv(int sid, const int32_t* win_nodes, int m);
    bool verify_stochastic(
        int sid, const int32_t* toks, int T,
        const int32_t* draft_ids_for_stats,
        const q4::SamplingParams& sp,
        std::vector<q4::ShardedPosDist>& out_pos_dists,
        const int32_t* depth = nullptr,
        const uint32_t* mask = nullptr,
        bool lazy_certify = false
    );
    void certify_pos_dist_row(
        int t_idx,
        const q4::SamplingParams& sp,
        const int32_t* draft_ids_for_stats,
        q4::ShardedPosDist& d
    );
    void commit_verify(int sid, int n_commit, const int32_t* committed_toks);

    // 5. Speculative single-stream step (SuffixDrafter + DFlash-2 + exact 0-KL verify!)
    std::vector<int32_t> step_speculative(
        int sid, int32_t anchor, int max_k,
        const q4::SamplingParams& sp, q4::FastRng& rng,
        bool use_dflash2, bool use_suffix,
        q4::SpecStats* stats = nullptr
    );

    // 6. Ragged continuous batching decode step (B = 1..16 concurrent slots, CUDA-graphed!)
    bool decode_slots_ragged(
        const int* sids, const int32_t* toks, int B,
        const q4::SamplingParams* sps, q4::FastRng* rngs,
        int32_t* out_next_toks
    );

    // 7. daemon_common.hpp slot-0 compatibility wrappers
    void resync_slot0_suffix(int32_t anchor);
    std::vector<int32_t> step_slot0_speculative(
        int32_t anchor, int max_k,
        const q4::SamplingParams& sp, q4::FastRng& rng,
        bool use_dflash2, bool use_suffix,
        q4::SpecStats* stats = nullptr
    ) {
        return step_speculative(0, anchor, max_k, sp, rng, use_dflash2, use_suffix, stats);
    }

private:
    void enqueue_ar_and_prn(
        int r, int T, bool is_prefill,
        const float* post_w, const float* next_w,
        float* tap_ptr, int tap_stride, int tap_off,
        bool out_f16, bool out_xpk = false, bool out_i8_kpk = false
    );
    void sync_page_table(int sid);
    void sync_ragged_page_table(int sid);
    void enqueue_layers_t1(int r, bool record_taps);
    void enqueue_layers_batch(int r, int T, bool is_prefill, bool record_taps, int pos_base, int slot_id, bool fused_greedy_lm = false);
    void enqueue_layers_ragged(int r, int B);
    void capture_graph_t1();
    void capture_graph_verify(int T, bool fused_greedy_lm);
    void capture_graph_ragged(int B);
    void build_vocab_dists_from_host(
        int T, float temp, const int32_t* draft_ids_opt,
        std::vector<q4::ShardedPosDist>& out_dists
    );
    int32_t sample_from_current_logits(int T_idx, const q4::SamplingParams& sp, q4::FastRng& rng);
    void gather_logits_row(int t_idx, std::vector<float>& out_full);

    // Refcounted paged KV pool + Prefix / KV cache reuse helpers
    int32_t alloc_one_page();
    void    release_page(int32_t pg);
    bool    evict_one_prefix_entry();
    void    copy_global_partial_page(int32_t src_pg, int32_t dst_pg, int n_toks);
    int     try_restore_prefix(int sid, const int32_t* toks, int n, bool has_images);
    void    save_prefix_snapshot(int sid, bool mid_prefill);

    const GlimmerModel* model_ = nullptr;
    int  tp_        = 2;
    int  max_seq_   = 65536;
    int  max_slots_ = 8;
    int  max_pages_ = 512;
    bool use_graphs_ = true;
    bool tc_prefill_ = false;
    int  ar_mode_   = 1; // 0=q4, 1=q8(default), 2=f16, 3=q5, 4=q6, 5=q6_16

    GlimmerRankState st_[2];
    q4::PhbAllReduce2 ar_;
    bool ar_inited_ = false;
    static constexpr int kIndepArCtas = kMaxVerifyT; // up to 24 token-owned CTAs (also covers 8-CTA prefill AR!)
    q4::PhbAllReduce2::FlagLine* h_indep_flags_    = nullptr;
    q4::PhbAllReduce2::FlagLine* d_indep_flags_[2] = {nullptr, nullptr};

    std::vector<GlimmerSlot> slots_;
    std::vector<int32_t>     free_pages_;
    std::vector<int32_t>     page_refcnt_;
    std::vector<int32_t>     page_active_cnt_;

    bool prefix_cache_enabled_ = true;
    int  max_prefix_entries_   = 0;
    uint64_t prefix_lru_clock_ = 0;
    int      last_prefix_hit_tokens_ = 0;
    uint64_t prefix_cache_hits_      = 0;
    uint64_t prefix_cache_tokens_    = 0;
    std::vector<GlimmerPrefixEntry> prefix_pool_;

    GlimmerDFlash2*     df2_ = nullptr;
    q4::SuffixDrafter   suffix_;
    q4::SpecDraftPolicy spec_policy_;

    // Reusable host buffers for sampling
    std::vector<float> h_logits_tmp_;
};

} // namespace glimmer
