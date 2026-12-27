#pragma once

#include "dflash2.hpp"
#include "gguf.hpp"
#include "kernels_batch.cuh"
#include "kernels_layers.cuh"
#include "kernels_q4_1_tc.cuh"
#include "kv_cache.cuh"
#include "quant_host.hpp"
#include "quant_nvfp4.cuh"
#include "quant_soa.cuh"
#include "qwen_checkpoint.cuh"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "spec_driver.hpp"
#include "spec_policy.hpp"
#include "suffix_drafter.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4 {

struct LayerTraceSink;
struct SparseParityProbe;

// =============================================================================
// Single-GPU (1x RTX 3090, EP=1 / TP=1) UD-IQ4_XS Qwen4-35B-A3B Engine
//   - MoE gate+up: native IQ4_XS (4.25 bpw, 11.40 GiB for all 256 experts)
//   - MoE down:    native Q4_K   (4.50 bpw,  6.04 GiB for all 256 experts)
//   - Dense/Attn/LM-Head: SOA MatQ8_0 (2.34 GiB, full TP=1, ZERO AllReduce!)
//   - Paged int8 QSA KV (2 KV heads) + DFlash2 + Wide-64 Suffix + CUDA Graphs!
// =============================================================================

struct Layer1GPU {
    // HC mixers
    const float* hc_attn_norm = nullptr;
    MatQ8_0      hc_attn_down_inj; // [260, 8192]
    MatQ8_0      hc_attn_up_t;     // [8192, 256]
    MatQ6_K_SOA  hc_attn_up_q6k;   // [8192, 256] native Q6_K SOA (when Q6_K in GGUF)

    const float* hc_ffn_norm = nullptr;
    MatQ8_0      hc_ffn_down_inj;  // [260, 8192]
    MatQ8_0      hc_ffn_up_t;      // [8192, 256]
    MatQ6_K_SOA  hc_ffn_up_q6k;    // [8192, 256] native Q6_K SOA (when Q6_K in GGUF)

    // Layer-1 PLE
    MatQ8_0      ple_key_val;      // [10240, 2048]
    const float* ple_norm_key   = nullptr;
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv  = nullptr;
    const half*  ple_conv1d     = nullptr; // [8192, 4] FP16

    // Full TP=1 GDN (30 layers: 16 K-heads, 32 V-heads)
    MatQ8_0      gdn_in_proj;      // [12352, 2048] = Q[2048]+K[2048]+V[4096]+Z[4096]+a[32]+b[32]
    MatQ4_1_MMA  gdn_in_proj_q41;  // Optional Q4_1 MMA-packed TC [12352, 2048] (SILEX_DENSE_Q41 & 1)
    const float* ssm_a     = nullptr; // [32]
    const float* ssm_dt    = nullptr; // [32]
    const float* ssm_conv  = nullptr; // [8192, 4]
    const float* ssm_norm  = nullptr; // [128]
    MatQ8_0      ssm_out;             // [2048, 4096]
    MatQ4_1_MMA  ssm_out_q41;         // Optional Q4_1 MMA-packed TC [2048, 4096] (SILEX_DENSE_Q41 & 2)

    // Full TP=1 QSA (10 layers: 16 Q-heads, 2 KV-heads + Lightning Indexer!)
    MatQ8_0      qsa_qkv_idx_proj; // [9856, 2048] = Q+Gate[8192] + K[512] + V[512] + idx_Q[512] + idx_K[128]
    MatQ8_0      qsa_qkv_proj;     // [9216, 2048] zero-copy view of qsa_qkv_idx_proj[0..9215]
    MatQ4_1_MMA  qsa_qkv_idx_proj_q41; // Optional Q4_1 MMA-packed TC [9856, 2048] (SILEX_DENSE_Q41 & 4)
    MatQ4_1_MMA  qsa_qkv_proj_q41;     // [9216, 2048] zero-copy view
    const float* attn_q_norm = nullptr; // [256]
    const float* attn_k_norm = nullptr; // [256]
    MatQ8_0      attn_output;      // [2048, 4096]
    MatQ4_1_MMA  attn_output_q41;  // Optional Q4_1 MMA-packed TC [2048, 4096] (SILEX_DENSE_Q41 & 8)
    MatQ8_0      idx_qk_proj;      // [640, 2048] zero-copy view of qsa_qkv_idx_proj[9216..9855]
    MatQ4_1_MMA  idx_qk_proj_q41;  // [640, 2048] zero-copy view of qsa_qkv_idx_proj_q41[9216..9855]
    const float* idx_q_norm  = nullptr; // [128]
    const float* idx_k_norm  = nullptr; // [128]

    // Full EP=1 4-bit MoE (ALL 256 experts on 1 GPU: IQ4_XS+Q4_K GGUF or native NVFP4!)
    const float*  ffn_gate_inp    = nullptr; // [256, 2048] F32 (fallback for T > 8)
    MatQ8_0       ffn_gate_inp_q8;           // [256, 2048] Q8_0 SOA (dp4a router for T=1,4,6,8!)
    MatIQ4_XS_SOA moe_gate_up_iq4;           // [256 * 1024, 2048] PRMT SOA (interleaved gate/up)
    MatQ4_K_SOA   moe_down_q4k;              // [256 * 2048, 512]  HW16 SOA
    MatNVFP4_SOA  moe_gate_up_nvfp4;         // [256 * 1024, 2048] Native NVFP4 PRMT SOA
    MatNVFP4_SOA  moe_down_nvfp4;            // [256 * 2048, 512]  Native NVFP4 PRMT SOA

    // Shared expert
    MatQ8_0      ffn_gate_up_shexp;     // [1024, 2048]
    MatQ4_1_MMA  ffn_gate_up_shexp_q41; // Optional Q4_1 MMA-packed TC [1024, 2048] (SILEX_DENSE_Q41 & 16)
    MatQ8_0      ffn_down_shexp;        // [2048, 512]
    const float* ffn_gate_inp_shexp = nullptr; // [2048]

    // Optional control vector direction
    const float* cvec_dir = nullptr;  // [2048]
};

struct Qwen4Model1GPU {
    int dev_id = 0; // Default GPU index (override via --gpu-id)
    GgufFile trunk_gguf;
    GgufFile ple_gguf;
    GgufFile cvec_gguf;
    SafetensorsModel trunk_st;
    Fp8PleTable      fp8_ple;

    // Host-resident embeddings (0 MiB VRAM)
    const uint8_t*   h_token_embd_raw  = nullptr;
    GgmlType         token_embd_type   = GgmlType::Q8_0;
    const BlockQ8_0* h_ple_table       = nullptr;
    bool             is_nvfp4_moe      = false;

    uint64_t ple_mult[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    uint64_t ple_head_offset[16] = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL, 40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL, 120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };
    uint64_t ple_head_vocab[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL, 10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL, 10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };

    bool  has_cvec   = false;
    float cvec_scale = 1.0f;

    uint8_t* vram_arena = nullptr;
    size_t   vram_bytes = 0;
    std::vector<void*> quarantined_slabs;

    const float* out_hc_norm = nullptr;
    MatQ8_0      out_hc_down;
    MatQ8_0      out_hc_up_t;
    MatQ6_K_SOA  out_hc_up_q6k;
    MatQ8_0      lm_head_full; // [248320, 2048]
    MatQ6_K_SOA  lm_head_q6k;  // [248320, 2048] native Q6_K SOA (when Q6_K in GGUF)
    bool         is_q6k_lm = false;
    bool         is_q6k_hc = false;
    int          dense_q41_mask = 0;
    Layer1GPU    layers[Qwen4Config::kLayers];

    bool load(const std::string& trunk_path, const std::string& ple_path,
              const std::string& cvec_path, float cvec_alpha, int gpu_id, std::string& err);
    bool load_safetensors(const std::string& st_path, const std::string& ple_path,
                          const std::string& cvec_path, float cvec_alpha, int gpu_id, std::string& err);
    void destroy();

    void lookup_token_embd(int32_t tok, float* out_f32) const;
    void lookup_ple_embd(int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2, float* out_f32) const;
};

static constexpr int kMaxChunkT1GPU = 2048;

struct alignas(16) Batch1GPUPacket {
    int32_t pos;
    int32_t T;
    int32_t pad[2];
    int32_t draft_ids[16];
    float   inv_temps[16];
    float emb[kMaxChunkT1GPU * 2048];
    float ple[kMaxChunkT1GPU * 2048];
};

static constexpr int kMaxBatchSlots1GPU = 16;

struct Ragged1GPUSlotDesc {
    int32_t  pos;
    int32_t  pad;
    float*   ple_hist;       // [9, 8192]
    int32_t* page_table;     // [max_pages]
    float*   gdn_conv[30];   // each [3, 8192]
    float*   gdn_ssm[30];    // each [32, 128, 128]
    float*   idx_tail[10];   // each [4, 128]
};

struct alignas(16) Ragged1GPUPacket {
    int32_t B;
    int32_t pad[3];
    float inv_temp[kMaxBatchSlots1GPU];
    Ragged1GPUSlotDesc slots[kMaxBatchSlots1GPU];
    float emb[kMaxBatchSlots1GPU * 2048];
    float ple[kMaxBatchSlots1GPU * 2048];
};

struct Slot1GPU {
    bool active = false;
    int  pos    = 0;
    std::vector<int32_t> history;
    std::vector<int32_t> pages;
};

using Spec1GPUStats = SpecStats;

class Qwen4Engine1GPU {
public:
    static constexpr int kMaxChunkT  = kMaxChunkT1GPU;
    static constexpr int kMaxVerifyT = 16;
    static_assert(kMaxChunkT <= kMaxPrefillT, "1-GPU prefill chunk must fit GDN shared-memory decay table");

    bool init(Qwen4Model1GPU* model, int max_seq = 65536, bool use_graphs = true, int max_slots = 1);
    bool init_dflash2(const std::string& pack_path, std::string& err);
    void destroy();
    void reset_sequence();

    int32_t step_token(int32_t token_id, bool compute_logits, float* out_logits_full = nullptr);
    int32_t prefill_tokens(const int32_t* tokens, int n, const float* img_embs = nullptr, int n_img = 0,
                           float* out_logits_full = nullptr);

    // Multi-slot continuous batching API (1..16 concurrent requests on 1x RTX 3090, ZERO AllReduce!)
    int  max_slots() const { return max_slots_; }
    int  slot_pos(int sid) const { return (sid >= 0 && sid < max_slots_) ? slots_[sid].pos : 0; }
    int  free_kv_pages() const { return static_cast<int>(free_pages_.size()) + prefix_cache_.reclaimable_pages(); }
    int  last_prefix_hit_tokens() const { return prefix_cache_.last_hit_tokens(); }
    uint64_t prefix_cache_evictions() const { return prefix_cache_.evictions(); }
    bool prefix_cache_enabled() const { return prefix_cache_.enabled(); }
    void clear_prefix_cache();
    int  alloc_slot();
    void free_slot(int sid);
    void discard_slot(int sid);
    bool ensure_slot_pages(int sid, int needed_tokens);
    int32_t prefill_slot(int sid, const int32_t* tokens, int n,
                         const float* img_embs, int n_img,
                         const SamplingParams& sp, FastRng& rng,
                         bool* out_of_kv = nullptr);
    std::vector<int32_t> step_slot0_speculative(
        int32_t anchor, int max_k,
        const SamplingParams& sp, FastRng& rng,
        bool use_dflash2, bool use_suffix,
        Spec1GPUStats* stats);
    bool decode_slots_ragged(
        const int* sids, const int32_t* toks, int B,
        const SamplingParams* sps, FastRng* rngs,
        int32_t* out_next_toks);
    void resync_slot0_suffix(int32_t anchor);

    std::vector<int32_t> generate_speculative(
        const std::vector<int32_t>& prompt,
        int max_new_tokens,
        const SamplingParams& sp,
        bool use_dflash2,
        bool use_suffix,
        int32_t eos_id,
        Spec1GPUStats& stats,
        const float* img_embs = nullptr,
        int n_img = 0,
        std::function<void(int32_t)> on_token = nullptr);

    int  seq_pos() const { return pos_; }
    int  max_seq() const { return max_seq_; }
    bool has_dflash2() const { return dflash2_.is_loaded(); }
    int  df2_vocab() const { return dflash2_.is_loaded() ? dflash2_.draft_vocab_g0() : 0; }
    const SpecDraftPolicy& spec_policy() const { return spec_policy_; }

private:
    friend struct SparseParityProbe;
    struct SpecOps;
    void record_batch(int T, bool commit_immediately, bool compute_logits,
                      bool need_sampling_stats, const int32_t* draft_ids_for_stats,
                      float inv_temp, bool capture_taps, bool force_write_logits = false);
    void run_batch(const int32_t* tokens, int T, bool commit_immediately,
                   bool compute_logits, bool need_sampling_stats,
                   const int32_t* draft_ids_for_stats, float inv_temp,
                   bool capture_taps, const float* img_embs = nullptr,
                   int n_img = 0, int* img_cursor = nullptr,
                   bool force_write_logits = false);
    void commit_batch(int n_commit, bool sync = true);
    void capture_graphs();
    void bind_slot_as_active(int sid);
    void record_ragged(int B, bool need_sampling_stats, float inv_temp, bool force_write_logits = false);
    void ensure_shortlist_certified_1gpu(int pos_t, ShardedPosDist& d, const SamplingParams* sp_cert);

    Qwen4Model1GPU* model_ = nullptr;
    int  dev_id_ = 1;
    int  max_seq_ = 0;
    int  max_pages_ = 0;
    int  max_idx_blocks_ = 0;
    int  max_slots_ = 1;
    int  pos_ = 0;
    bool use_graphs_ = true;
    LayerTraceSink* trace_sink_ = nullptr;
    std::vector<int32_t> history_;
    std::vector<Slot1GPU> slots_;
    std::vector<int32_t>  free_pages_;

    int     pending_pos0_ = 0;
    int     pending_T_    = 0;
    int32_t pending_tokens_[kMaxVerifyT] = {};
    bool    pending_has_taps_ = false;

    cudaStream_t    stream_ = nullptr;
    cudaStream_t    copy_s_ = nullptr;
    cudaEvent_t     ev_commit_ = nullptr;
    bool            commit_inflight_ = false;
    cudaGraphExec_t g_t1_decode_ = nullptr;
    cudaGraphExec_t g_v_[9]       = {}; // T=2..8 greedy verify graphs!
    cudaGraphExec_t g_v_stoch_[9] = {}; // T=2..8 100%-graphed stochastic verify graphs!
    cudaGraphExec_t g_v16_ = nullptr;
    cudaGraphExec_t g_pf_chunk_ = nullptr; // CUDA-graphed T=kMaxChunkT (512) TC prefill!
    cudaGraphExec_t g_commit_[9] = {}; // CUDA-graphed commit_batch for n_commit = 1..8!
    cudaGraphExec_t g_ragged_[kMaxBatchSlots1GPU + 1]       = {}; // lazy-captured B=1..16 greedy ragged graphs!
    cudaGraphExec_t g_ragged_stoch_[kMaxBatchSlots1GPU + 1] = {}; // lazy-captured B=1..16 stochastic ragged graphs!

    DFlash2Drafter dflash2_;
    SuffixDrafter  suffix_;
    SpecDraftPolicy spec_policy_;
    QwenPrefixCache prefix_cache_;
    QwenDeviceCheckpoint<1> checkpoint_;
    float*         d_taps_ = nullptr; // [64, 5 * 2048]

    // Packets
    Batch1GPUPacket*  h_pkt_  = nullptr;
    Batch1GPUPacket*  d_pkt_  = nullptr;
    Ragged1GPUPacket* h_rpkt_ = nullptr;
    Ragged1GPUPacket* d_rpkt_ = nullptr;

    // Multi-slot persistent state pool (slot 0 aliases primary buffers -> 0 extra VRAM when max_slots == 1!)
    float*   slot_ple_hist_[kMaxBatchSlots1GPU]     = {};
    int32_t* slot_page_tbl_[kMaxBatchSlots1GPU]     = {};
    float*   slot_gdn_conv_[kMaxBatchSlots1GPU][30] = {};
    float*   slot_gdn_ssm_[kMaxBatchSlots1GPU][30]  = {};
    float*   slot_idx_tail_[kMaxBatchSlots1GPU][10] = {};

    // Persistent sequence state (TP=1: 32 GDN V-heads, 2 QSA KV-heads + Lightning Indexer pool!)
    float*   ple_hist_ = nullptr;
    float*   gdn_conv_[30] = {};
    float*   gdn_ssm_[30]  = {};
    int32_t* d_page_table_ = nullptr;
    int8_t*  qsa_k_qs_[10] = {}; // [max_pages * 128, 2, 256]
    half*    qsa_k_d_[10]  = {}; // [max_pages * 128, 2, 8]
    int8_t*  qsa_v_qs_[10] = {};
    half*    qsa_v_d_[10]  = {};
    int8_t*  idx_k_pool_qs_[10] = {}; // [max_pages * 32, 128]
    half*    idx_k_pool_d_[10]  = {}; // [max_pages * 32, 4]
    float*   idx_k_tail_[10]    = {}; // [4, 128]

    // Batched scratch (sized for T <= 64, lm_head for T <= 16!)
    float*   b_res_hc_       = nullptr;
    float*   b_hc_xn_        = nullptr;
    int8_t*  b_hc_xn_qs_     = nullptr;
    float*   b_hc_xn_d_      = nullptr;
    float*   b_hc_lo_inj_    = nullptr;
    float*   b_cur_          = nullptr;
    int8_t*  b_cur_qs_       = nullptr;
    float*   b_cur_d_        = nullptr;
    float*   b_cur_s_        = nullptr;
    float*   b_attn_out_     = nullptr;

    int8_t*  b_ple_emb_qs_   = nullptr;
    float*   b_ple_emb_d_    = nullptr;
    float*   b_ple_kv_out_   = nullptr;
    float*   b_ple_kn_       = nullptr;
    float*   b_ple_qn_       = nullptr;
    float*   b_ple_gated_    = nullptr;
    float*   b_ple_normed_   = nullptr;

    float*   b_stage_pool_   = nullptr; // Aliased stage scratch for PLE / GDN-pf / QSA / MoE (~288 MiB @ T=2048!)
    float*   b_gdn_in_pf_    = nullptr; // alias inside b_stage_pool_
    float*   b_gdn_qkv_pf_   = nullptr; // alias inside b_stage_pool_
    float*   b_idx_k_save_pf_= nullptr; // alias inside b_stage_pool_

    float*   b_gdn_in_[30]   = {}; // [0..29]: [kMaxVerifyT, 12352]
    float*   b_gdn_qkv_[30]  = {}; // [0..29]: [kMaxVerifyT, 8192]
    float*   b_gdn_rec_      = nullptr; // [64, 4096]
    int8_t*  b_attn_in_qs_   = nullptr; // [64, 4096]
    float*   b_attn_in_d_    = nullptr; // [64, 128]
    float*   b_attn_in_s_    = nullptr; // [64, 128]

    float*   b_qsa_qkv_      = nullptr; // [64, 9216]
    float*   b_qsa_q_        = nullptr; // [64, 16, 256]
    float*   b_qsa_gate_     = nullptr; // [64, 16, 256]
    float*   b_qsa_split_acc_= nullptr; // [64, kQsaSplitK, 16, 256]
    float*   b_qsa_split_m_  = nullptr; // [64, kQsaSplitK, 16]
    float*   b_qsa_split_l_  = nullptr; // [64, kQsaSplitK, 16]

    // QSA Lightning Indexer scratch (identical sparse top-512 math to 2-GPU!)
    float*   b_idx_qk_out_     = nullptr; // [64, 640]
    int8_t*  b_idx_q_qs_       = nullptr; // [64, 4, 128]
    float*   b_idx_q_d_        = nullptr; // [64, 4, 4]
    float*   b_idx_k_save_[10] = {};      // [0]: [64, 128], [1..9]: [16, 128]
    float*   b_idx_scores_     = nullptr; // [64, max_idx_blocks]
    int32_t* b_idx_sel_blocks_ = nullptr; // [64, kIdxTopBlocks]

    float*   b_moe_logits_   = nullptr; // [64, 256]
    int32_t* b_moe_top_e_    = nullptr; // [64, 8]
    float*   b_moe_top_w_    = nullptr; // [64, 8]
    int32_t* b_moe_n_loc_    = nullptr; // [64]
    int32_t* b_moe_uniq_e_   = nullptr; // [256]
    int32_t* b_moe_uniq_off_ = nullptr; // [257]
    int32_t* b_moe_n_uniq_   = nullptr; // [1]
    int32_t* b_moe_tile_e_   = nullptr; // [512] parallel 64-tok tiles (zero MoE stragglers!)
    int32_t* b_moe_tile_p0_  = nullptr; // [512]
    int32_t* b_moe_tile_nt_  = nullptr; // [512]
    int32_t* b_moe_n_tiles_  = nullptr; // [1]
    int32_t* b_moe_pair_tok_ = nullptr; // [512]
    int32_t* b_moe_s2p_      = nullptr; // [512]
    float*   b_moe_pair_hid_ = nullptr; // [512, 512]
    int8_t*  b_moe_pair_qs_  = nullptr; // [512, 512]
    float*   b_moe_pair_d_   = nullptr; // [512, 16]
    float*   b_moe_pair_s_   = nullptr; // [512, 16]
    float*   b_moe_pair_out_ = nullptr; // [512, 2048]
    float*   b_moe_out_f_    = nullptr; // [64, 2048]

    float*   b_shexp_mid_f_  = nullptr; // [64, 512]
    int8_t*  b_shexp_mid_qs_ = nullptr; // [64, 512]
    float*   b_shexp_mid_d_  = nullptr; // [64, 16]
    float*   b_shexp_gate_s_ = nullptr; // [64]
    float*   b_shexp_out_f_  = nullptr; // [64, 2048]

    float*   b_lm_logits_    = nullptr; // [16, 248320] (~15.2 MiB)
    float*   b_lm_blk_val_   = nullptr; // [16, 31040]
    int32_t* b_lm_blk_idx_   = nullptr; // [16, 31040]
    float*   b_lm_best_val_  = nullptr; // [16]
    int32_t* b_lm_best_idx_  = nullptr; // [16]

    int32_t* b_draft_ids_    = nullptr; // [16]
    float*   b_samp_max_     = nullptr; // [16]
    float*   b_samp_se_      = nullptr; // [16]
    float*   b_samp_dl_      = nullptr; // [16]
    float*   b_samp_tv_      = nullptr; // [16 * kSampleTopK]
    int32_t* b_samp_ti_      = nullptr; // [16 * kSampleTopK]
    float*   b_samp_c_max_   = nullptr; // [16 * kLogitsChunks]
    float*   b_samp_c_se_    = nullptr; // [16 * kLogitsChunks]
    float*   b_samp_c_tv_    = nullptr; // [16 * kLogitsChunks * kLogitsChunkTopK]
    int32_t* b_samp_c_ti_    = nullptr; // [16 * kLogitsChunks * kLogitsChunkTopK]

    // Pinned host readback
    float*   h_best_v_  = nullptr; // [16]
    int32_t* h_best_i_  = nullptr; // [16]
    float*   h_samp_max_= nullptr;
    float*   h_samp_se_ = nullptr;
    float*   h_samp_dl_ = nullptr;
    float*   h_samp_tv_ = nullptr;
    int32_t* h_samp_ti_ = nullptr;
};

} // namespace q4
