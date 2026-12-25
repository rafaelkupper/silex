#pragma once

#include "../comm_pcie.cuh"
#include "../sampler.hpp"
#include "../safetensors.hpp"
#include "../suffix_drafter.hpp"
#include "glimmer_config.hpp"
#include "glimmer_model.hpp"
#include "glimmer_nvfp4.cuh"
#include "glimmer_u4s8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {

// =============================================================================
// Muse-Glimmer-1.5-30B Native U4xS8 INT8-TC DFlash-2 Speculative Drafter (TP=1 & TP=2!)
// =============================================================================
// Loads meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant directly (zero conversion!):
//   - 5 sliding-window layers (H=6656, inter=19968, 32Q/8KV, head_dim=128, w=2048)
//   - Block size = 16 (1 anchor + 15 parallel draft tokens!)
//   - Two-tap dynamic causal conv1d (conv_k=2, conv_group=16 -> 416 groups, kp [1664, 6656])
//   - Host-resident BF16 CandidateSelector codebooks ([202048, 256] pred & succ = 0 MiB VRAM!)
//   - TP=2 sharded across GPU 0 + GPU 1 (fc K-split, QKV/MLP-GU row-split, O/MLP-Down col-split):
//     ~0.70 GiB VRAM/GPU, 1 unified CUDA Graph per GPU (body + shared lm_head + top-16),
//     zero intermediate PCIe copy before lm_head!
// =============================================================================

struct GlimmerDf2LayerGPU {
    const float* input_ln     = nullptr; // [6656]
    const float* post_attn_ln = nullptr; // [6656]
    const float* q_norm       = nullptr; // [128]
    const float* k_norm       = nullptr; // [128]

    // Fused Q[4096/TP] + K[1024/TP] + V[1024/TP] = [6144/TP, 6656] (kv_proj = zero-copy sub-slice!)
    MatU4S8_MMA  qkv_proj;    // [6144/TP, 6656]
    MatU4S8_MMA  kv_proj;     // [2048/TP, 6656]
    MatU4S8_MMA  o_proj;      // [6656, 4096/TP]

    // Two-tap dynamic causal conv1d (replicated per rank)
    MatU4S8_MMA  attn_conv_kp;          // [1664, 6656]
    const float* attn_conv_bk = nullptr;// [4, 6656] FP32
    MatU4S8_MMA  mlp_conv_kp;           // [1664, 6656]
    const float* mlp_conv_bk  = nullptr;// [4, 6656] FP32

    MatU4S8_MMA  mlp_gate; // [19968/TP, 6656]
    MatU4S8_MMA  mlp_up;   // [19968/TP, 6656]
    MatU4S8_MMA  mlp_down; // [6656, 19968/TP]
};

class GlimmerDFlash2 {
public:
    static constexpr int kLayers    = GlimmerConfig::kDf2Layers;   // 5
    static constexpr int kEmbd      = GlimmerConfig::kDf2Embd;     // 6656
    static constexpr int kInter     = GlimmerConfig::kDf2Inter;    // 19968
    static constexpr int kHeads     = GlimmerConfig::kDf2Heads;    // 32
    static constexpr int kKVHeads   = GlimmerConfig::kDf2KVHeads;  // 8
    static constexpr int kHeadDim   = GlimmerConfig::kDf2HeadDim;  // 128
    static constexpr int kWindow    = GlimmerConfig::kDf2Window;   // 2048
    static constexpr int kKvRing    = 2048;                        // power-of-2 ring
    static constexpr int kBlock     = GlimmerConfig::kDf2Block;    // 16
    static constexpr int kMaxCommit = 32;                          // up to 32 committed tokens
    static constexpr int kDraftMax  = GlimmerConfig::kDf2DraftMax; // 15
    static constexpr int kMaxTreeT  = 32;                          // max speculative tree nodes (incl. anchor root)

    struct DraftTree {
        int      T = 1;
        int32_t  tok[kMaxTreeT]      = {};
        int32_t  parent[kMaxTreeT]   = {};
        int32_t  depth[kMaxTreeT]    = {};
        uint32_t mask[kMaxTreeT]     = {};
        float    cum_prob[kMaxTreeT] = {};
        q4::DraftDist node_q[kMaxTreeT] = {}; // exact proposal q^{(j)} used to draw tok[i] (stochastic tree)
    };
    static constexpr int kConvGrp   = GlimmerConfig::kDf2ConvGroup;// 16
    static constexpr int kNumGroups = kEmbd / kConvGrp;            // 416
    static constexpr int kDynDim    = 4 * kNumGroups;              // 1664
    static constexpr int kRank      = GlimmerConfig::kDf2Rank;     // 256
    static constexpr int kTopK      = GlimmerConfig::kDf2TopK;     // 16
    static constexpr int kNumTaps   = GlimmerConfig::kDf2NumTaps;  // 5
    static constexpr int kSplitK    = 12;

    ~GlimmerDFlash2() { destroy(); }

    bool load(
        const std::string& assistant_dir,
        const GlimmerModel& target_model,
        std::string& err,
        q4::PhbAllReduce2* ar = nullptr,
        uint32_t* d_ar_arr0 = nullptr, uint64_t* d_ar_peer0 = nullptr,
        uint32_t* d_ar_arr1 = nullptr, uint64_t* d_ar_peer1 = nullptr
    );
    void destroy();
    void reset(cudaStream_t s0 = nullptr, cudaStream_t s1 = nullptr);
    bool is_loaded() const { return loaded_; }

    // Dynamic High-ID Vocab Registration for Sliced Fused DF2 LM Head (0-KL exact target verify!)
    void reset_high_ids();
    void register_high_ids(const int32_t* toks, int n);

    // Prefix KV cache snapshot helpers (saves/restores trailing <= 2048 ring entries per rank)
    size_t kv_snapshot_bytes_per_rank() const;
    void save_kv_snapshot(
        half* dst_g0, half* dst_g1, int seq_len,
        cudaStream_t s0, cudaStream_t s1
    ) const;
    void restore_kv_snapshot(
        const half* src_g0, const half* src_g1, int seq_len,
        cudaStream_t s0, cudaStream_t s1
    );

    // Append `n` newly committed target positions [pos0 .. pos0 + n - 1]
    // d_taps_g0 / d_taps_g1: [n, 5 * 6656] FP32 resident on gpu[0] / gpu[1]
    void append_context_taps(
        const float* d_taps_g0, const float* d_taps_g1,
        int pos0, int n, cudaStream_t s0, cudaStream_t s1
    );

    // Draft 15 tokens starting from anchor at position `s` (attends to context [max(0, s-2047)..s-1])
    void draft_block(
        int s,
        int32_t anchor_tok,
        const GlimmerModel& target_model,
        cudaStream_t s0,
        cudaStream_t s1,          // nullptr when TP=1
        float* lm_logits_g0,      // scratch [15 * lm_rows_g0] on gpu[0]
        float* lm_logits_g1,      // scratch [15 * lm_rows_g1] on gpu[1] (nullptr when TP=1)
        int32_t* out_draft15,     // host [15]
        float*   out_probs15,     // host [15]
        const q4::SamplingParams* sp = nullptr,
        q4::FastRng* rng = nullptr,
        q4::DraftDist* out_q15 = nullptr
    );

    // Zero-extra-GPU-cost CandidateSelector Best-First Speculative Tree (up to max_T <= 24 nodes)!
    void draft_tree(
        int s,
        int32_t anchor_tok,
        int max_T,
        const GlimmerModel& target_model,
        cudaStream_t s0,
        cudaStream_t s1,
        float* lm_logits_g0,
        float* lm_logits_g1,
        DraftTree& out_tree
    );

    // Zero-extra-GPU-cost Exact 0-KL Multi-Branch Stochastic Speculative Tree (up to max_T <= 32 nodes)!
    // Commits each child slot BEFORE sampling without replacement from rem_q[u], guaranteeing exact 0-KL!
    void draft_tree_stochastic(
        int s,
        int32_t anchor_tok,
        int max_T,
        const GlimmerModel& target_model,
        cudaStream_t s0,
        cudaStream_t s1,
        float* lm_logits_g0,
        float* lm_logits_g1,
        const q4::SamplingParams& sp,
        q4::FastRng& rng,
        DraftTree& out_tree,
        const q4::SuffixDrafter* suffix = nullptr
    );

private:
    static constexpr int kAppendChunk      = 32;
    static constexpr int kTop16Chunks      = 64;
    static constexpr int kTop16FusedMain   = 240;
    static constexpr int kTop16FusedExtra  = 16;
    static constexpr int kTop16FusedTotal  = kTop16FusedMain + kTop16FusedExtra; // 256
    static constexpr int kMaxExtraMts      = 1024; // up to 16,384 dynamic high-ID tokens!

    struct RankState {
        int  dev_id = 0;
        bool has_allocs = false;

        // Bulk weight arena
        uint8_t* vram_arena = nullptr;
        size_t   vram_bytes = 0;

        MatU4S8_MMA  fc;                  // [6656, 33280/TP]
        const float* hidden_norm = nullptr; // [6656]
        const float* final_norm  = nullptr; // [6656]
        MatU4S8_MMA  sel_hproj;           // [256, 6656] (rank 0 only)
        GlimmerDf2LayerGPU layers[kLayers];

        // Sharded Context KV ring buffers: [5][2048, 8/TP, 128] FP16
        half* d_kc[kLayers] = {};
        half* d_vc[kLayers] = {};

        // Pre-cached UN-NORMED mask token embedding [6656] FP32
        float* d_mask_emb = nullptr;

        // Device pos & anchor_tok scalars for CUDA-Graph capture (packed [2]: s_pos, anchor_tok!)
        int32_t* d_s_pos   = nullptr;
        int32_t* h_s_pos   = nullptr;
        int32_t* d_app_pos = nullptr;
        int32_t* h_app_pos = nullptr;

        // Scratch buffers
        float* d_h          = nullptr; // [16, 6656]
        float* d_x          = nullptr; // [32, 6656]
        half*  d_x_f16      = nullptr; // [32, 6656]
        float* d_dyn        = nullptr; // [16, 1664]
        float* d_qkv      = nullptr; // [16, 6144/TP]
        float* d_kv       = nullptr; // [64, 2048/TP]
        float* d_attn_acc = nullptr; // [16, 32/TP, kSplitK, 128]
        float* d_attn_m   = nullptr; // [16, 32/TP, kSplitK]
        float* d_attn_l   = nullptr; // [16, 32/TP, kSplitK]
        half*  d_mlp_mid  = nullptr; // [16, 19968/TP]
        float* d_sub_out  = nullptr; // [16, 6656]
        float* d_hp       = nullptr; // [15, 256] (rank 0 only)
        ActI8_G64 d_act     = {};    // dynamic per-64 s8 scratch
        ActI8_G64 d_act_mlp = {};    // non-aliasing MLP intermediate ActI8_G64
        uint4*    d_qpk     = nullptr; // K-tile-packed ActI8_G64 [H/64, 2, 32] uint4

        // Top-16 reduction staging (sized for 256 fused chunks!)
        float*   d_top16_blk_v = nullptr; // [15, 256 * 16]
        int32_t* d_top16_blk_i = nullptr; // [15, 256 * 16]
        float*   d_top16_v     = nullptr; // [15, 16]
        int32_t* d_top16_i     = nullptr; // [15, 16]
        float*   h_top16_v     = nullptr; // pinned [15, 16]
        int32_t* h_top16_i     = nullptr; // pinned [15, 16]
        int32_t* d_extra_mts   = nullptr; // [kMaxExtraMts] dynamic high-ID 16-row tiles
        int32_t* h_extra_mts   = nullptr; // pinned [kMaxExtraMts]

        // Dedicated 3-bit MSE DFlash-2 Shadow LM Head (drafter only; target LM head stays 4-bit!)
        MatU3S8_MMA df2_lm_u3;
        uint4* d_lm_u3_lo2 = nullptr;
        uint2* d_lm_u3_hi1 = nullptr;
        half*  d_lm_u3_sc  = nullptr;

        // CUDA Graphs: unified draft (body + lm_head + top16 + D2H!) & append[1..32]
        cudaGraphExec_t graph_draft = nullptr;
        cudaGraphExec_t graph_append[kMaxCommit + 1] = {};
        const float*    cached_taps_ptr = nullptr;
        float*          cached_lm_ptr   = nullptr;
    };

    void launch_ar_rank(int r, float* buf, int count_f32, cudaStream_t st) const;
    void run_draft_graph(
        int s, int32_t anchor_tok, const GlimmerModel& target_model,
        cudaStream_t s0, cudaStream_t s1, float* lm_logits_g0, float* lm_logits_g1
    );

    bool loaded_         = false;
    int  tp_             = 2;
    int  df2_vocab_lim_  = 0; // 0 = full 202048; >0 = fused sliced U3 LM + dynamic prompt/output high-ID tiles!
    int  n_extra_mts_    = 0;
    int  uploaded_extra_ = 0;
    std::vector<uint8_t> extra_mt_seen_;

    q4::SafetensorsModel st_;

    // Host-resident BF16 CandidateSelector codebooks (0 MiB VRAM!)
    const uint16_t* h_pred_cb_ = nullptr; // [202048, 256] BF16
    const uint16_t* h_succ_cb_ = nullptr; // [202048, 256] BF16

    // Shared PHB AllReduce handles (owned by GlimmerEngine when tp_ == 2)
    q4::PhbAllReduce2* ar_ = nullptr;
    uint32_t* d_ar_arr_[2]  = {nullptr, nullptr};
    uint64_t* d_ar_peer_[2] = {nullptr, nullptr};

    RankState rk_[2];

    // Pinned host staging (shared across ranks for anchor broadcast & rank-0 hp)
    float* h_anchor_emb_ = nullptr; // [6656]
    float* h_hp_         = nullptr; // [15, 256]
};

} // namespace glimmer
