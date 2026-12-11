#pragma once

#include "gguf.hpp"
#include "kernels_q4_1_tc.cuh"
#include "kernels_q8.cuh"
#include "quant_nvfp4.cuh"
#include "quant_soa.cuh"
#include "safetensors.hpp"
#include <cuda_fp16.h>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

struct Qwen4Config {
    static constexpr int kLayers       = 40;
    static constexpr int kEmbd         = 2048;
    static constexpr int kHC           = 4;
    static constexpr int kHCDim        = 8192;
    static constexpr int kHCLowRank    = 256;
    static constexpr int kNHead        = 16;
    static constexpr int kNKVHead      = 2;
    static constexpr int kHeadDim      = 256;
    static constexpr int kRopeDim      = 64;
    static constexpr int kExperts      = 256;
    static constexpr int kExpertsUsed  = 8;
    static constexpr int kExpFF        = 512;
    static constexpr int kSsmKHeads    = 16;
    static constexpr int kSsmVHeads    = 32;
    static constexpr int kSsmStateDim  = 128;
    static constexpr int kSsmInner     = 4096;
    static constexpr int kSsmConvK     = 4;
    static constexpr int kVocab        = 248320;
    static constexpr int kPleLayer     = 1;
    static constexpr int kPleHeads     = 16;
    static constexpr int kPleHeadDim   = 128;
    static constexpr int kPleNgram     = 3;
    static constexpr int kPleConvK     = 4;
    static constexpr int kPleHistLen   = 9; // (4 - 1) * 3
    static constexpr int kPleEosId     = 248044;
    static constexpr float kRmsEps     = 1e-6f;
    static constexpr float kRopeBase   = 10000000.0f;

    // TP=2 per-GPU head counts
    static constexpr int kGdnLocalKHeads = 8;
    static constexpr int kGdnLocalVHeads = 16;
    static constexpr int kGdnLocalQKV    = 4096; // 8*128 + 8*128 + 16*128
    static constexpr int kGdnLocalInProj = 6176; // 4096 QKV + 2048 Z + 16 alpha + 16 beta
    static constexpr int kQsaLocalQHeads = 8;
    static constexpr int kQsaLocalKVHeads = 1;
    static constexpr int kQsaLocalQKV    = 4608; // 8*512 Q+gate + 256 K + 256 V
    static constexpr int kQsaIdxQK       = 640;  // 4*128 indexer Q + 128 indexer K
    static constexpr int kQsaLocalQKVIdx = 5248; // Fused QSA QKV[4608] + Indexer QK[640]!

    static constexpr bool is_qsa(int il) { return (il % 4) == 3; }
    static constexpr int qsa_idx(int il) { return il / 4; } // 0..9
    static constexpr int gdn_idx(int il) { return il - (il / 4); } // 0..29
};

struct LayerWeightsGPU {
    // 4-stream Hyper-Connections (replicated, fused down+inject & transposed up!)
    const float* hc_attn_norm     = nullptr; // F32 [8192]
    MatQ8_0      hc_attn_down_inj;           // Q8_0 SOA [260, 8192] (rows 0..255 down, 256..259 inject)
    MatQ8_0      hc_attn_up_t;               // Q8_0 SOA [2048*4, 256] (when GGUF is Q8_0)
    MatQ6_K_SOA  hc_attn_up_q6k;             // Native Q6_K SOA [2048*4, 256] (when GGUF is Q6_K!)

    const float* hc_ffn_norm      = nullptr; // F32 [8192]
    MatQ8_0      hc_ffn_down_inj;            // Q8_0 SOA [260, 8192]
    MatQ8_0      hc_ffn_up_t;                // Q8_0 SOA [2048*4, 256] (when GGUF is Q8_0)
    MatQ6_K_SOA  hc_ffn_up_q6k;              // Native Q6_K SOA [2048*4, 256] (when GGUF is Q6_K!)

    // Head-Parallel TP=2 GDN weights (valid when !is_qsa(il))
    MatQ8_0      gdn_in_proj;                // Q8_0 SOA [6176, 2048] (QKV[4096] + Z[2048] + alpha[16] + beta[16])
    MatQ4_1_MMA  gdn_in_proj_q41;            // Optional Q4_1 MMA-packed TC [6176, 2048] (SILEX_DENSE_Q41 & 1)
    const float* ssm_a_local      = nullptr; // F32 [16]
    const float* ssm_dt_local     = nullptr; // F32 [16]
    const float* ssm_conv1d_local = nullptr; // F32 [4096, 4]
    const float* ssm_norm         = nullptr; // F32 [128]
    MatQ8_0      ssm_out_local;              // Q8_0 SOA [2048, 2048] (col-sliced to 16 local V-heads!)
    MatQ4_1_MMA  ssm_out_local_q41;          // Optional Q4_1 MMA-packed TC [2048, 2048] (SILEX_DENSE_Q41 & 2)

    // Head-Parallel TP=2 QSA weights (valid when is_qsa(il))
    MatQ8_0      qsa_qkv_idx_proj;           // Q8_0 SOA [5248, 2048] (Q+gate[4096]+K[256]+V[256]+idxQK[640])
    MatQ8_0      qsa_qkv_proj;               // Zero-copy view [0..4607] of qsa_qkv_idx_proj
    MatQ4_1_MMA  qsa_qkv_idx_proj_q41;       // Optional Q4_1 MMA-packed TC [5248, 2048] (SILEX_DENSE_Q41 & 4)
    MatQ4_1_MMA  qsa_qkv_proj_q41;           // Zero-copy view [0..4607]
    const float* attn_q_norm      = nullptr; // F32 [256]
    const float* attn_k_norm      = nullptr; // F32 [256]
    MatQ8_0      attn_output_local;          // Q8_0 SOA [2048, 2048] (col-sliced to 8 local Q-heads!)
    MatQ4_1_MMA  attn_output_local_q41;      // Optional Q4_1 MMA-packed TC [2048, 2048] (SILEX_DENSE_Q41 & 8)
    MatQ8_0      idx_qk_proj;                // Zero-copy view [4608..5247] of qsa_qkv_idx_proj
    MatQ4_1_MMA  idx_qk_proj_q41;            // Zero-copy view [4608..5247] of qsa_qkv_idx_proj_q41
    const float* idx_q_norm       = nullptr; // F32 [128]
    const float* idx_k_norm       = nullptr; // F32 [128]

    // PLE weights (valid ONLY at il == 1, replicated)
    MatQ8_0      ple_key_val;                // Q8_0 SOA [10240, 2048] (key[8192] + val[2048])
    const float* ple_norm_key     = nullptr; // F32 [8192]
    const float* ple_norm_query   = nullptr; // F32 [8192]
    const float* ple_norm_conv    = nullptr; // F32 [8192]
    const half*  ple_conv1d       = nullptr; // F16 [8192, 4]

    // MoE Router + Shared Expert (replicated; gate & up interleaved [512, 2, 2048]!)
    const float* ffn_gate_inp       = nullptr; // F32 [256, 2048] (fallback for T > 8)
    MatQ8_0      ffn_gate_inp_q8;              // Q8_0 SOA [256, 2048] (dp4a router, -0.16 ms across 40L!)
    const float* ffn_gate_inp_shexp = nullptr; // F32 [2048]
    MatQ8_0      ffn_gate_up_shexp;            // Q8_0 SOA [1024, 2048] (row 2*r=gate, 2*r+1=up)
    MatQ4_1_MMA  ffn_gate_up_shexp_q41;        // Optional Q4_1 MMA-packed TC [1024, 2048] (SILEX_DENSE_Q41 & 16)
    MatQ8_0      ffn_down_shexp;               // Q8_0 SOA [2048, 512]

    // Asymmetric EP=2 Sharded Routed Experts ([exp_base, exp_base + exp_count))
    MatQ8_0       ffn_gate_up_exps_local;       // Q8_0 SOA [exp_count * 1024, 2048] (row 2*r=gate, 2*r+1=up)
    MatQ8_0       ffn_down_exps_local;          // Q8_0 SOA [exp_count * 2048, 512]
    MatIQ4_XS_SOA ffn_gate_up_exps_iq4;         // IQ4_XS PRMT SOA [exp_count * 1024, 2048] (when is_q4_moe && !is_nvfp4_moe)
    MatQ4_K_SOA   ffn_down_exps_q4k;            // Q4_K HW16 SOA [exp_count * 2048, 512] (when is_q4_moe && !is_nvfp4_moe)
    MatNVFP4_SOA  ffn_gate_up_exps_nvfp4;       // Native NVFP4 PRMT SOA [exp_count * 1024, 2048] (when is_nvfp4_moe)
    MatNVFP4_SOA  ffn_down_exps_nvfp4;          // Native NVFP4 PRMT SOA [exp_count * 2048, 512]  (when is_nvfp4_moe)

    // Optional control vector direction (F32 [2048], layers 1..39)
    const float* cvec_dir = nullptr;
};

struct RankModelGPU {
    int dev_id = 0;
    int exp_base = 0;      // First expert loaded in VRAM on this GPU (may overlap peer for dynamic EP=2!)
    int exp_count = 128;   // Total experts loaded in VRAM on this GPU
    int exp_own_base = 0;  // Non-overlapping default split start (used by T=1, T>8, ragged B>8)
    int exp_own_count = 128;
    int ep_sh_lo = 128;    // Shared expert overlap range [ep_sh_lo, ep_sh_hi) present on BOTH GPUs
    int ep_sh_hi = 128;
    int lm_row_offset = 0;
    int lm_rows = 124160;
    size_t clean_vram_bytes = 0;

    LayerWeightsGPU layers[Qwen4Config::kLayers];

    // Output HC mixer (replicated)
    const float* out_hc_norm = nullptr; // F32 [8192]
    MatQ8_0      out_hc_down;           // Q8_0 SOA [256, 8192]
    MatQ8_0      out_hc_up_t;           // Q8_0 SOA [2048*4, 256] (when GGUF is Q8_0)
    MatQ6_K_SOA  out_hc_up_q6k;         // Native Q6_K SOA [2048*4, 256] (when GGUF is Q6_K!)

    // Sharded LM head (124,160 rows per GPU)
    MatQ8_0      lm_head_local;         // Q8_0 SOA [124160, 2048] (when GGUF output.weight is Q8_0)
    MatQ6_K_SOA  lm_head_q6k;           // Native Q6_K SOA [124160, 2048] (when GGUF output.weight is Q6_K!)

    // Single bulk VRAM arena per GPU
    uint8_t* vram_arena = nullptr;
    size_t vram_bytes = 0;

    // Quarantined bad physical VRAM slabs (held until destroy() so CUDA never hands them out)
    std::vector<void*> quarantined_slabs;
};

struct Qwen4Model {
    GgufFile trunk_gguf;
    GgufFile ple_gguf;
    GgufFile cvec_gguf;
    SafetensorsModel trunk_st;
    Fp8PleTable      fp8_ple;

    // Host-resident tables (0 MiB VRAM!)
    const BlockQ8_0* h_token_embd     = nullptr; // [248320, 2048] (when Q8_0)
    const uint8_t*   h_token_embd_raw = nullptr; // raw pointer for Q8_0, Q5_K, or BF16
    GgmlType         token_embd_type  = GgmlType::Q8_0;
    const BlockQ8_0* h_ple_table      = nullptr; // [160003584, 128] (GGUF Q8_0 PLE)
    bool             is_q4_moe        = false;   // true when MoE experts are 4-bit (UD-IQ4_XS or NVFP4)
    bool             is_nvfp4_moe     = false;   // true when MoE experts are native NVFP4 (safetensors)
    bool             is_q6k_lm        = false;   // true when output.weight is native Q6_K SOA!
    bool             is_q6k_hc        = false;   // true when hc_*_up.weight is native Q6_K SOA!
    int              dense_q41_mask   = 0;       // SILEX_DENSE_Q41 bitmask (0=off, 1..31=Q4_1 dense TC)

    // PLE hash constants (exact from GGUF KV)
    uint64_t ple_mult[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    uint64_t ple_head_offset[16] = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL, 40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL, 120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };
    uint64_t ple_head_vocab[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL, 10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL, 10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };

    bool has_cvec = false;
    float cvec_scale = 1.0f;

    RankModelGPU gpu[2];

    // exp_gpu0 == 0 -> auto-balance by clean VRAM after bad-slab quarantine!
    bool load(const std::string& trunk_path,
              const std::string& ple_path,
              const std::string& cvec_path,
              float cvec_alpha,
              std::string& err,
              int exp_gpu0 = 0);
    bool load_safetensors(const std::string& st_path,
                          const std::string& ple_path,
                          const std::string& cvec_path,
                          float cvec_alpha,
                          std::string& err,
                          int exp_gpu0 = 0);
    void destroy();

    void lookup_token_embd(int32_t tok, float* out_f32) const;
    void lookup_ple_embd(int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2, float* out_f32) const;
};

} // namespace q4
