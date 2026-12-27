#pragma once

#include "kernels_batch.cuh"
#include "kernels_q4_1_tc.cuh"
#include "model.hpp"
#include "sampler.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

struct MatQ4_0 {
    const uint8_t* qs = nullptr; // [rows, cols / 2] (16-byte aligned per 32-elem block!)
    const half*    d  = nullptr; // [rows, cols / 32]
};

struct DFlash2LayerGPU {
    const float* input_ln     = nullptr; // [2048]
    const float* post_attn_ln = nullptr; // [2048]
    MatQ8_0      qkv_proj;               // [2560, 2048] (Q[2048] + K[256] + V[256])
    MatQ8_0      o_proj;                 // [2048, 2048]
    const float* q_norm       = nullptr; // [128]
    const float* k_norm       = nullptr; // [128]
    MatQ8_0      attn_conv_kp;           // [512, 2048]
    const float* attn_conv_bk = nullptr; // [4, 2048] ([0..1]=prepare, [2..3]=finish)
    MatQ8_0      mlp_conv_kp;            // [512, 2048]
    const float* mlp_conv_bk  = nullptr; // [4, 2048]
    MatQ8_0      mlp_gate_up;            // [12288, 2048] (interleaved 2*r=gate, 2*r+1=up)
    MatQ8_0      mlp_down;               // [2048, 6144]

    // Native Q4_0 SOA weights (populated when pack dtype == "q4_0")
    MatQ4_0      qkv_proj_q4;
    MatQ4_0      o_proj_q4;
    MatQ4_0      attn_conv_kp_q4;
    MatQ4_0      mlp_conv_kp_q4;
    MatQ4_0      mlp_gate_up_q4;
    MatQ4_0      mlp_down_q4;

    // Opt-in Q4_1 MMA-packed TC weights (populated when SILEX_DF2_Q41=1|2)
    MatQ4_1_MMA  qkv_proj_q41;
    MatQ4_1_MMA  o_proj_q41;
    MatQ4_1_MMA  attn_conv_kp_q41;
    MatQ4_1_MMA  mlp_conv_kp_q41;
    MatQ4_1_MMA  mlp_gate_up_q41;
    MatQ4_1_MMA  mlp_down_q41;
};

class DFlash2Drafter {
public:
    static constexpr int kLayers    = 5;
    static constexpr int kHidden    = 2048;
    static constexpr int kHeads     = 16;
    static constexpr int kKVHeads   = 2;
    static constexpr int kHeadDim   = 128;
    static constexpr int kInter     = 6144;
    static constexpr int kWindow    = 2048;
    static constexpr int kBlock     = 8;     // 1 anchor + 7 draft tokens
    static constexpr int kConvGroup = 16;
    static constexpr int kConvK     = 2;
    static constexpr int kRank      = 256;
    static constexpr int kTopK      = 16;
    static constexpr int kNumTaps   = 5;
    static constexpr int kDf2SplitK = 16;
    // Qwen4/RadixArk DFlash2 taps `attn_mix.cur` at layers {20, 24, 28, 32, 36} (+1 shifted from pack's {19,23,27,31,35}!)
    static constexpr int kTapLayers[kNumTaps] = {20, 24, 28, 32, 36};

    int32_t mask_token_id = 248077;
    float   rope_theta    = 10000000.0f;
    float   rms_eps       = 1e-6f;

    bool load(const std::string& pack_path, const Qwen4Model& target_model, std::string& err);
    bool load_1gpu(const std::string& pack_path, int dev_id, const float* mask_emb_f32, std::string& err);
    void destroy();
    void reset();

    bool is_loaded() const { return loaded_; }
    int  draft_vocab_g0() const { return draft_vocab_g0_; }

    static constexpr size_t kv_snapshot_bytes() {
        return size_t(kLayers) * 2ULL * size_t(kWindow) * size_t(kKVHeads) * size_t(kHeadDim) * sizeof(half);
    }
    void save_kv_snapshot(half* dst_gpu0, cudaStream_t s0) const;
    void restore_kv_snapshot(const half* src_gpu0, cudaStream_t s0);

    // Append `n` newly accepted target positions [pos0 .. pos0 + n - 1] with tapped features
    // d_taps_gpu0: [n, 5 * 2048] FP32 resident on GPU 0.
    void append_context_taps(const float* d_taps_gpu0, int pos0, int n, cudaStream_t s0);

    // Draft 7 tokens starting from anchor at position `s` (attends to context [max(0, s-2047)..s-1]).
    // Uses both GPUs' sharded target lm_head for exact top-16 candidates + host CandidateSelector!
    // When sp != nullptr && sp->temperature > 0 && rng != nullptr && out_q7 != nullptr,
    // samples each draft token from the warped top-16 proposal distribution q_i (0-KL exact!).
    void draft_block(
        int s,
        int32_t anchor_tok,
        const Qwen4Model& target_model,
        cudaStream_t s0,
        cudaStream_t s1,
        float* lm_logits_g0, // scratch [7 * 124160] on GPU 0
        float* lm_logits_g1, // scratch [7 * 124160] on GPU 1
        int32_t* out_draft7, // host [7]
        float*   out_probs7, // host [7]
        const SamplingParams* sp = nullptr,
        FastRng* rng = nullptr,
        DraftDist* out_q7 = nullptr
    );

    void draft_block_1gpu(
        int s,
        int32_t anchor_tok,
        const float* anchor_emb_f32,
        MatQ8_0 lm_head_full, // [248320, 2048] on dev_id_
        cudaStream_t stream,
        float* lm_logits_buf, // scratch [7 * 248320] on dev_id_
        int32_t* out_draft7,  // host [7]
        float*   out_probs7,  // host [7]
        const SamplingParams* sp = nullptr,
        FastRng* rng = nullptr,
        DraftDist* out_q7 = nullptr,
        MatQ6_K_SOA lm_head_q6k = {}
    );

private:
    bool load_impl(const std::string& pack_path, int dev_id, bool single_gpu,
                   const float* mask_emb_f32, std::string& err);

    bool loaded_ = false;
    int  dev_id_ = 0;
    bool single_gpu_ = false;
    int  fd_ = -1;
    uint8_t* mmap_base_ = nullptr;
    size_t   mmap_size_ = 0;

    // Host-resident candidate selector codebooks (0 MiB VRAM! BF16 or Q4_0)
    const uint16_t* h_pred_cb_     = nullptr; // [248320, 256] BF16
    const uint16_t* h_succ_cb_     = nullptr; // [248320, 256] BF16
    const uint8_t*  h_pred_cb_raw_ = nullptr; // raw pointer for Q4_0 codebooks
    const uint8_t*  h_succ_cb_raw_ = nullptr;
    bool            is_q4_0_       = false;
    bool            cb_is_q4_0_    = false;
    int             q41_mode_      = 0;    // 0=off(Q8), 1=full Q4_1 TC body, 2=Q4_1 TC MLP + Q8 attn
    bool            lm_q41_        = false;// SILEX_DF2_LM_Q41=1: compact Q4_1 TC draft LM-head slice!
    MatQ4_1_MMA     lm_head_q41_;
    int             lm_head_q41_rows_ = 0;

    // GPU 0 weight arena (~262 MB Q8_0 or ~144 MB Q4_0)
    uint8_t* vram_arena_ = nullptr;
    size_t   vram_bytes_ = 0;
    uint8_t* q41_arena_  = nullptr;

    MatQ8_0      fc_;
    MatQ4_0      fc_q4_;
    const float* hidden_norm_ = nullptr;
    const float* final_norm_  = nullptr;
    MatQ8_0      sel_hidden_proj_;
    MatQ4_0      sel_hidden_proj_q4_;
    DFlash2LayerGPU layers_[kLayers];

    // Context KV ring buffer on GPU 0: [kLayers][kWindow, kKVHeads, kHeadDim] FP16 (~5 MB total)
    half* d_kc_[kLayers] = {};
    half* d_vc_[kLayers] = {};

    // Pre-cached mask token embedding + CUDA Graph state on GPU 0 (and pipelined TP=2 lm_head graphs!)
    float*   d_mask_emb_  = nullptr; // [2048]
    int32_t* d_s_pos_     = nullptr; // [1] (anchor sequence pos s -> CUDA Graph capturable!)
    int32_t* d_app_pos_   = nullptr; // [1] (append_context_taps pos0 -> CUDA Graph capturable!)
    cudaGraphExec_t graph_draft_     = nullptr;
    cudaGraphExec_t graph_draft_g0_  = nullptr; // Single-GPU0 fused body + vocab-slice lm_head + top16!
    cudaGraphExec_t graph_lm0_       = nullptr;
    cudaGraphExec_t graph_lm1_       = nullptr;
    cudaGraphExec_t graph_append_[9] = {}; // CUDA-graphed append_context_taps for n = 1..8!
    cudaEvent_t     ev_h_ready_      = nullptr;
    bool     graph_ready_            = false;
    bool     graph_g0_ready_         = false;
    bool     lm_graphs_ready_        = false;
    int      draft_vocab_g0_         = 0;
    const float* cached_taps_ptr_    = nullptr;
    float*   cached_lm_g0_           = nullptr;
    float*   cached_lm_g1_           = nullptr;
    float*   cached_lm_g0_only_      = nullptr;

    // GPU 0 draft scratch buffers (sized for max(kBlock=8, kMaxVerifyT=64))
    float*  d_h_          = nullptr; // [64, 2048]
    float*  d_x_          = nullptr; // [64, 2048]
    float*  d_x2_         = nullptr; // [64, 2048]
    int8_t* d_taps_qs_    = nullptr; // [64, 10240]
    float*  d_taps_d_     = nullptr; // [64, 320]
    float*  d_taps_s_     = nullptr; // [64, 320] precomputed x_d * sum(q) -> ZERO xsum dp4a!
    int8_t* d_x_qs_       = nullptr; // [64, 2048]
    float*  d_x_d_        = nullptr; // [64, 64]
    float*  d_x_s_        = nullptr; // [64, 64]
    float*  d_dyn_        = nullptr; // [8, 512]
    float*  d_qkv_        = nullptr; // [64, 2560]
    float*  d_attn_o_     = nullptr; // [8, 2048]
    float*  d_attn_split_acc_ = nullptr; // [8 * 16 * kDf2SplitK * 128]
    float*  d_attn_split_m_   = nullptr; // [8 * 16 * kDf2SplitK]
    float*  d_attn_split_l_   = nullptr; // [8 * 16 * kDf2SplitK]
    float*  d_mlp_mid_    = nullptr; // [8, 6144]
    int8_t* d_mlp_qs_     = nullptr; // [8, 6144]
    float*  d_mlp_d_      = nullptr; // [8, 192]
    float*  d_mlp_s_      = nullptr; // [8, 192]
    float*  d_hp_         = nullptr; // [7, 256]

    // Cross-GPU top-16 staging for sharded target lm_head (GPU 0 + GPU 1)
    static constexpr int kTop16Chunks = 32;
    int8_t*  d_out_qs_g1_     = nullptr; // [7, 2048] on GPU 1
    float*   d_out_d_g1_      = nullptr; // [7, 64] on GPU 1
    float*   d_top16_blk_v_[2]= {};      // [7, 32 * 16] stage-1 chunk top-16
    int32_t* d_top16_blk_i_[2]= {};      // [7, 32 * 16]
    float*   d_top16_v_[2]    = {};      // [7, 16] on GPU 0 & GPU 1
    int32_t* d_top16_i_[2]    = {};      // [7, 16] on GPU 0 & GPU 1

    // Pinned host staging for fast draft I/O (< 20 KB total)
    float*   h_anchor_emb_  = nullptr; // [2048]
    int32_t* h_s_pos_       = nullptr; // [1] pinned async pos
    int32_t* h_app_pos_     = nullptr; // [1] pinned async append pos
    int8_t*  h_out_qs_      = nullptr; // [7, 2048]
    float*   h_out_d_       = nullptr; // [7, 64]
    float*   h_hp_          = nullptr; // [7, 256]
    float*   h_top16_v_[2]  = {};      // [7, 16]
    int32_t* h_top16_i_[2]  = {};      // [7, 16]
};

} // namespace q4
