#pragma once

#include "comm_pcie.cuh"
#include "dflash2.hpp"
#include "kernels_batch.cuh"
#include "kernels_layers.cuh"
#include "kernels_ragged.cuh"
#include "kernels_tc.cuh"
#include "kv_cache.cuh"
#include "loop_adapter.hpp"
#include "model.hpp"
#include "qwen_checkpoint.cuh"
#include "sampler.hpp"
#include "spec_driver.hpp"
#include "spec_policy.hpp"
#include "suffix_drafter.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

struct LayerTraceSink;
struct SparseParityProbe;

struct RankStateGPU {
    int dev_id = 0;
    cudaStream_t comp_s = nullptr;
    cudaStream_t copy_s = nullptr;
    cudaEvent_t  ev_fork   = nullptr;
    cudaEvent_t  ev_push   = nullptr;
    cudaEvent_t  ev_h2d    = nullptr;
    cudaEvent_t  ev_commit = nullptr;

    // Captured per-GPU CUDA Graphs (T=1 + T=2..8 & 16 verify + T=256 Tensor-Core prefill + commit[1..8]!)
    cudaGraphExec_t graph_prefill    = nullptr;
    cudaGraphExec_t graph_decode     = nullptr;
    cudaGraphExec_t graph_verify[9]       = {}; // T = 2..8 greedy verify graphs
    cudaGraphExec_t graph_verify_stoch[9] = {}; // T = 2..8 stochastic verify graphs (WRITE_LOGITS=true)
    cudaGraphExec_t graph_verify16        = nullptr;
    cudaGraphExec_t graph_prefill256 = nullptr;
    cudaGraphExec_t graph_commit[8]  = {}; // n_commit = 1..8 on copy_s (overlapped with DFlash2!)
    cudaGraphExec_t graph_ragged[kMaxBatchSlots + 1]       = {}; // lazy-captured B=1..16 greedy ragged CUDA Graphs!
    cudaGraphExec_t graph_ragged_stoch[kMaxBatchSlots + 1] = {}; // lazy-captured B=1..16 stochastic ragged (WRITE_LOGITS=true)!

    // Device copy of per-step input packet (T=1), batch packet (T=1..256), & ragged packet (B=1..8)
    StepInputPacket*   d_pkt   = nullptr;
    BatchInputPacket*  d_bpkt  = nullptr;
    RaggedBatchPacket* d_rpkt  = nullptr;

    // Multi-slot state pool (slot 0 aliases primary buffers -> 0 extra VRAM when max_slots == 1!)
    int      max_slots = 1;
    float*   slot_gdn_conv[kMaxBatchSlots][RaggedSlotDesc::kGdnStates] = {};
    float*   slot_gdn_ssm[kMaxBatchSlots][RaggedSlotDesc::kGdnStates]  = {};
    float*   slot_ple_hist[kMaxBatchSlots]     = {};
    float*   slot_idx_tail[kMaxBatchSlots][RaggedSlotDesc::kQsaStates] = {};
    int32_t* slot_page_tbl[kMaxBatchSlots]     = {};

    // Persistent sequence state (TP=2 sharded for GDN & Paged int8 QSA + QSA Indexer!)
    float*   gdn_conv_hist[30] = {};
    float*   gdn_ssm_state[30] = {};
    float*   ple_hist = nullptr;

    // Paged int8 QSA KV pool ([max_pages * 128, 256] int8 + [max_pages * 128, 8] half -> 1.33 GiB/GPU @ 256K!)
    int      max_pages = 0;
    int      max_idx_blocks = 0;
    int32_t* d_page_table = nullptr;   // [max_pages]
    int8_t*  qsa_k_qs[RaggedSlotDesc::kQsaStates] = {};
    half*    qsa_k_d[RaggedSlotDesc::kQsaStates]  = {};
    int8_t*  qsa_v_qs[RaggedSlotDesc::kQsaStates] = {};
    half*    qsa_v_d[RaggedSlotDesc::kQsaStates]  = {};

    // 4-token compressed int8 QSA Lightning Indexer pool ([max_pages * 32, 128] int8 -> 85 MiB/GPU @ 256K!)
    int8_t*  idx_k_pool_qs[RaggedSlotDesc::kQsaStates] = {};
    half*    idx_k_pool_d[RaggedSlotDesc::kQsaStates]  = {};
    float*   idx_k_tail[10]    = {};   // [4, 128] incomplete tail block per QSA layer

    float*   loop_anchor = nullptr;
    uint8_t* loop_coda_rows = nullptr;

    // T=1 per-step scratch
    float*  res_hc       = nullptr;
    float*  hc_xn        = nullptr;
    int8_t* hc_xn_qs     = nullptr;
    float*  hc_xn_d      = nullptr;
    float*  hc_lo_inj    = nullptr;
    float*  cur          = nullptr;
    int8_t* cur_qs       = nullptr;
    float*  cur_d        = nullptr;
    float*  cur_s        = nullptr;
    float*  attn_partial = nullptr;

    int8_t* ple_emb_qs   = nullptr;
    float*  ple_emb_d    = nullptr;
    float*  ple_kv_out   = nullptr;
    float*  ple_kn       = nullptr;
    float*  ple_qn       = nullptr;
    float*  ple_gated    = nullptr;
    float*  ple_normed   = nullptr;

    float*  gdn_in_out   = nullptr;
    float*  gdn_qkv_out  = nullptr;
    float*  gdn_rec_out  = nullptr;
    int8_t* attn_out_qs  = nullptr;
    float*  attn_out_d   = nullptr;
    float*  attn_out_s   = nullptr;

    float*  qsa_qkv_out   = nullptr;
    float*  qsa_q         = nullptr;
    float*  qsa_gate      = nullptr;
    float*  qsa_split_acc = nullptr;
    float*  qsa_split_m   = nullptr;
    float*  qsa_split_l   = nullptr;

    float*   moe_logits      = nullptr;
    int32_t* moe_local_e     = nullptr;
    float*   moe_local_w     = nullptr;
    int32_t* moe_n_local     = nullptr;
    float*   moe_hid_f32     = nullptr;
    int8_t*  moe_hid_qs      = nullptr;
    float*   moe_hid_d       = nullptr;
    float*   moe_hid_s       = nullptr;
    float*   moe_partial_f   = nullptr;
    float*   shexp_mid_f32   = nullptr;
    int8_t*  shexp_mid_qs    = nullptr;
    float*   shexp_mid_d     = nullptr;
    float*   shexp_gate_s    = nullptr;
    float*   shexp_out_f     = nullptr;

    float*   lm_logits       = nullptr;
    float*   lm_blk_val      = nullptr;
    int32_t* lm_blk_idx      = nullptr;
    float*   lm_best_val     = nullptr;
    int32_t* lm_best_idx     = nullptr;

    // Batched T=1..64 Verify / Prefill scratch (~128 MiB/GPU)
    float*   b_res_hc         = nullptr; // [64, 8192]
    float*   b_hc_xn          = nullptr; // [64, 8192]
    int8_t*  b_hc_xn_qs       = nullptr; // [64, 8192]
    float*   b_hc_xn_d        = nullptr; // [64, 256]
    float*   b_hc_lo_inj      = nullptr; // [64, 260]
    float*   b_cur            = nullptr; // [64, 2048]
    int8_t*  b_cur_qs         = nullptr; // [64, 2048]
    float*   b_cur_d          = nullptr; // [64, 64]
    float*   b_cur_s          = nullptr; // [64, 64] (Q4_1 TC sum(x) per 32-block)
    float*   b_attn_partial   = nullptr; // [64, 2048]

    int8_t*  b_ple_emb_qs     = nullptr; // [64, 2048]
    float*   b_ple_emb_d      = nullptr; // [64, 64]
    float*   b_ple_kv_out     = nullptr; // [64, 10240]
    float*   b_ple_kn         = nullptr; // [64, 8192]
    float*   b_ple_qn         = nullptr; // [64, 8192]
    float*   b_ple_gated      = nullptr; // [64, 8192]
    float*   b_ple_normed     = nullptr; // [64, 8192] (preserved for commit!)

    // Aliased stage scratch pool for mutually-exclusive PLE / GDN-pf / QSA / MoE (~288 MiB @ T=2048!)
    float*   b_stage_pool      = nullptr;
    float*   b_gdn_in_pf       = nullptr;
    float*   b_gdn_qkv_pf      = nullptr;
    float*   b_idx_k_save_pf   = nullptr;

    // Per-layer saved GDN inputs/qkv for exact rollback-safe commit!
    float*   b_gdn_in_out[30]  = {};     // each [kMaxVerifyT, 6176]
    float*   b_gdn_qkv_out[30] = {};     // each [kMaxVerifyT, 4096]
    float*   b_gdn_rec_out     = nullptr;// [64, 2048]
    int8_t*  b_attn_out_qs     = nullptr;// [64, 2048]
    float*   b_attn_out_d      = nullptr;// [64, 64]
    float*   b_attn_out_s      = nullptr;// [64, 64]

    float*   b_qsa_qkv_out    = nullptr; // [256, 4608]
    float*   b_qsa_q          = nullptr; // [256, 2048]
    float*   b_qsa_gate       = nullptr; // [256, 2048]
    float*   b_qsa_split_acc  = nullptr; // [256, kQsaSplitK, 8, 256]
    float*   b_qsa_split_m    = nullptr; // [256, kQsaSplitK, 8]
    float*   b_qsa_split_l    = nullptr; // [256, kQsaSplitK, 8]

    // QSA Lightning Indexer scratch (scores tiled by 64 queries -> only 16 MiB @ 256K!)
    float*   b_idx_qk_out     = nullptr; // [256, 640]
    int8_t*  b_idx_q_qs       = nullptr; // [256, 4, 128]
    float*   b_idx_q_d        = nullptr; // [256, 4, 4]
    float*   b_idx_k_save[10] = {};      // [0]: [256, 128]; [1..9]: [64, 128]
    float*   b_idx_scores     = nullptr; // [64, max_idx_blocks]
    int32_t* b_idx_sel_blocks = nullptr; // [256, kIdxTopBlocks]

    float*   b_moe_logits     = nullptr; // [64, 256]
    int32_t* b_moe_local_e    = nullptr; // [64, 8]
    float*   b_moe_local_w    = nullptr; // [64, 8]
    int32_t* b_moe_n_local    = nullptr; // [64]
    int32_t* b_moe_uniq_e     = nullptr; // [256]
    int32_t* b_moe_uniq_off   = nullptr; // [257]
    int32_t* b_moe_n_uniq     = nullptr; // [1]
    int32_t* b_moe_tile_e     = nullptr; // [512] parallel 64-tok tiles (zero MoE stragglers!)
    int32_t* b_moe_tile_p0    = nullptr; // [512]
    int32_t* b_moe_tile_nt    = nullptr; // [512]
    int32_t* b_moe_n_tiles    = nullptr; // [1]
    int32_t* b_moe_pair_tok   = nullptr; // [512]
    int32_t* b_moe_slot2pair  = nullptr; // [512]
    float*   b_moe_pair_hid   = nullptr; // [512, 512]
    int8_t*  b_moe_pair_qs    = nullptr; // [512, 512]
    float*   b_moe_pair_d     = nullptr; // [512, 16]
    float*   b_moe_pair_s     = nullptr; // [512, 16]
    float*   b_moe_pair_out   = nullptr; // [512, 2048]
    float*   b_moe_partial_f  = nullptr; // [64, 2048]

    float*   b_shexp_mid_f32  = nullptr; // [64, 512]
    int8_t*  b_shexp_mid_qs   = nullptr; // [64, 512]
    float*   b_shexp_mid_d    = nullptr; // [64, 16]
    float*   b_shexp_gate_s   = nullptr; // [64]
    float*   b_shexp_out_f    = nullptr; // [64, 2048]

    float*   b_lm_logits      = nullptr; // [64, 124160]
    float*   b_lm_blk_val     = nullptr; // [64, 15520]
    int32_t* b_lm_blk_idx     = nullptr; // [64, 15520]
    float*   b_lm_best_val    = nullptr; // [64]
    int32_t* b_lm_best_idx    = nullptr; // [64]

    // Sampling stats buffers for non-greedy exact rejection sampling
    int32_t* b_draft_ids      = nullptr; // [64]
    float*   b_samp_max       = nullptr; // [64]
    float*   b_samp_se        = nullptr; // [64]
    float*   b_samp_dlogit    = nullptr; // [64]
    float*   b_samp_topk_v    = nullptr; // [64, kSampleTopK]
    int32_t* b_samp_topk_i    = nullptr; // [64, kSampleTopK]
    float*   b_samp_c_max     = nullptr; // [64, kLogitsChunks]
    float*   b_samp_c_se      = nullptr; // [64, kLogitsChunks]
    float*   b_samp_c_tv      = nullptr; // [64, kLogitsChunks * kLogitsChunkTopK]
    int32_t* b_samp_c_ti      = nullptr; // [64, kLogitsChunks * kLogitsChunkTopK]
};

struct StepResult {
    int32_t next_token = -1;
    float   max_logit  = 0.0f;
    bool    out_of_kv  = false;
};

// SpecStats lives in spec_driver.hpp (shared with 1-GPU engine).

struct SlotMeta {
    bool active = false;
    int  pos = 0;
    int  loop_passes = 1;
    bool after_think = false;
    std::vector<int32_t> history;
    std::vector<int32_t> pages; // physical KV pages owned by this slot
};

class Qwen4Engine {
public:
    bool init(Qwen4Model* model, int max_seq = 4096, bool use_graphs = true, int max_slots = 1);
    bool init_dflash2(const std::string& pack_path, std::string& err);
    bool init_loop_adapter(const std::string& safetensors_path, std::string& err);
    void destroy();
    void reset_sequence();

    void set_loop_passes(int passes) { loop_passes_ = (passes >= 2 && loop_.is_loaded()) ? 2 : 1; }
    int  loop_passes() const { return loop_passes_; }

    // T=1 step (CUDA Graph accelerated)
    StepResult step_token(int32_t token_id, bool compute_logits, float* out_logits_full = nullptr);

    // Batched prefill (chunks of up to 256 tokens using SM86 INT8 Tensor Cores!)
    StepResult prefill_tokens(const int32_t* tokens, int n, bool compute_last_logits = true,
                              float* out_logits_full = nullptr);

    // Batched prefill with optional CPU-encoded SVE1 vision embeddings (0 MiB GPU VRAM for vision!)
    // Replaces token_embd lookup at token == 248056 (<|image_pad|>) with img_embs[cursor, 2048].
    StepResult prefill_tokens_with_vision(const int32_t* tokens, int n,
                                          const float* img_embs, int n_img,
                                          bool compute_last_logits = true,
                                          float* out_logits_full = nullptr);

    // Non-mutating batched verify for T tokens (1..64) at current pos_!
    // Must be followed by commit_batch(n_commit) for 1 <= n_commit <= T.
    void verify_batch_greedy(const int32_t* tokens, int T, int32_t* out_argmax_T,
                             float* out_logits_last = nullptr);

    void verify_batch_stochastic(const int32_t* tokens, int T, const int32_t* draft_ids_for_stats,
                                 float temperature, std::vector<ShardedPosDist>& out_dists,
                                 const SamplingParams* sp_cert = nullptr);

    // Commit the first `n_commit` tokens of the most recent verify_batch into PLE/GDN/pos/history/DFlash2!
    void commit_batch(int n_commit, bool sync = true);

    // Full end-to-end speculative generation (Wide-64 SuffixDrafter + DFlash2 + exact rejection sampling + optional vision!)
    std::vector<int32_t> generate_speculative(
        const std::vector<int32_t>& prompt,
        int max_new_tokens,
        const SamplingParams& sp,
        bool use_dflash2,
        bool use_suffix,
        int32_t eos_id,
        SpecStats& stats,
        bool adaptive_dflash = true,
        const float* img_embs = nullptr,
        int n_img = 0);

    // ---- Multi-Slot Continuous Batching API (B = 1..max_slots concurrent requests!) ----
    int  alloc_slot(int loop_passes = 1);
    void free_slot(int sid);
    void discard_slot(int sid);
    bool ensure_slot_pages(int sid, int needed_tokens);
    StepResult prefill_slot(int sid, const int32_t* tokens, int n,
                            const float* img_embs, int n_img,
                            const SamplingParams& sp, FastRng& rng);
    std::vector<int32_t> step_slot0_speculative(int32_t anchor, int max_k,
                                                const SamplingParams& sp, FastRng& rng,
                                                bool use_dflash2, bool use_suffix,
                                                SpecStats* stats = nullptr);
    bool decode_slots_ragged(const int* sids, const int32_t* toks, int B,
                             const SamplingParams* sps, FastRng* rngs,
                             int32_t* out_next_toks);
    void resync_slot0_suffix(int32_t anchor);

    int  seq_pos() const { return pos_; }
    int  slot_pos(int sid) const { return slots_[sid].pos; }
    int  max_seq() const { return max_seq_; }
    int  max_slots() const { return max_slots_; }
    int  free_kv_pages() const { return static_cast<int>(free_pages_.size()) + prefix_cache_.reclaimable_pages(); }
    int  last_prefix_hit_tokens() const { return prefix_cache_.last_hit_tokens(); }
    uint64_t prefix_cache_evictions() const { return prefix_cache_.evictions(); }
    bool prefix_cache_enabled() const { return prefix_cache_.enabled(); }
    void clear_prefix_cache();
    bool has_dflash2() const { return dflash2_.is_loaded(); }
    int  df2_vocab() const { return dflash2_.is_loaded() ? dflash2_.draft_vocab_g0() : 0; }
    const SpecDraftPolicy& spec_policy() const { return spec_policy_; }
    bool has_loop() const { return loop_.is_loaded(); }

private:
    friend struct SparseParityProbe;
    struct SpecOps;
    void record_step_rank(int r, bool include_lm_head);
    void record_batch_rank(int r, int T, bool commit_immediately, bool compute_logits,
                           bool need_sampling_stats, const int32_t* draft_ids_for_stats,
                           float inv_temp, bool capture_taps, bool force_write_logits = false);
    void record_ragged_rank(int r, int B, bool need_sampling_stats, float inv_temp,
                            bool force_write_logits = false, bool do_loop = false);
    void capture_graphs();

    // Internal batched forward pass (commit_immediately = true for prefill, false for speculative verify!)
    void run_batch_forward(const int32_t* tokens, int T, bool commit_immediately,
                           bool compute_logits, bool need_sampling_stats,
                           const int32_t* draft_ids_for_stats, float inv_temp,
                           bool capture_taps,
                           const float* img_embs = nullptr, int n_img = 0, int* img_cursor = nullptr,
                           bool force_write_logits = false);

    void bind_slot_as_active(int sid);
    void clear_slot_state(int sid, bool clear_refinement);
    void free_loop_state();
    void decode_ragged_group(const int* sids, const int32_t* toks, const int* rows, int B,
                             const SamplingParams* sps, FastRng* rngs, int32_t* out_next_toks,
                             bool do_loop);

    Qwen4Model* model_ = nullptr;
    int max_seq_ = 0;
    int max_slots_ = 1;
    int pos_ = 0;
    int loop_passes_ = 1;
    int active_slot_ = 0;
    bool after_think_ = false;
    bool use_graphs_ = true;
    LayerTraceSink* trace_sink_ = nullptr;
    std::vector<int32_t> history_;

    // Multi-slot continuous batching metadata & free KV page pool
    SlotMeta slots_[kMaxBatchSlots];
    std::vector<int32_t> free_pages_;

    // Pending uncommitted batch state (from last verify_batch)
    int pending_pos0_ = 0;
    int pending_T_    = 0;
    int32_t pending_tokens_[kMaxVerifyT] = {};
    bool pending_has_taps_ = false;

    PhbAllReduce2 ar_;
    RankStateGPU st_[2];

    // DFlash2 drafter (GPU 0) + tapped features buffer + Wide-64 SuffixDrafter + Looped T=2 adapter
    DFlash2Drafter  dflash2_;
    float*          d_taps_gpu0_ = nullptr;
    SuffixDrafter   suffix_;
    SpecDraftPolicy spec_policy_;
    LoopAdapter     loop_;
    QwenPrefixCache prefix_cache_;
    QwenDeviceCheckpoint<2> checkpoint_;

    // Pinned host staging
    bool               h2d_pending_    = false;
    bool               commit_pending_ = false;
    StepInputPacket*   h_pkt_       = nullptr;
    BatchInputPacket*  h_bpkt_      = nullptr;
    RaggedBatchPacket* h_rpkt_[2]   = {};
    float*            h_best_val_  = nullptr; // [2]
    int32_t*          h_best_idx_  = nullptr; // [2]
    float*            h_b_best_v_[2] = {};    // each [64]
    int32_t*          h_b_best_i_[2] = {};    // each [64]
    float*            h_samp_max_[2] = {};    // each [64]
    float*            h_samp_se_[2]  = {};    // each [64]
    float*            h_samp_dl_[2]  = {};    // each [64]
    float*            h_samp_tv_[2]  = {};    // each [64 * kSampleTopK]
    int32_t*          h_samp_ti_[2]  = {};    // each [64 * kSampleTopK]
};

} // namespace q4
