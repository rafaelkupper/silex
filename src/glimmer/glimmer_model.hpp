#pragma once

#include "../safetensors.hpp"
#include "glimmer_config.hpp"
#include "glimmer_nvfp4.cuh"
#include "glimmer_u4s8.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {

// Bitmask controlling which target projections use native lossless NVFP4 FP16-MMA
// instead of re-quantized U4xS8 INT8-TC (controlled via SILEX_GLIMMER_NVFP4).
enum GlimmerNvfp4Mask : uint32_t {
    kNvLmHead  = 1u << 0, // 1:  lm_head
    kNvOProj   = 1u << 1, // 2:  self_attn.o_proj
    kNvMlpDown = 1u << 2, // 4:  mlp.down_proj
    kNvQkvGate = 1u << 3, // 8:  fused self_attn.{q,k,v,gate}_proj
    kNvMlpGU   = 1u << 4, // 16: mlp.{gate,up}_proj
    kNvAll     = 31u,
};

struct GlimmerLayerWeightsGPU {
    // All 4 decoder layer norms have (1.0f + w) pre-folded at load time!
    const float* input_ln      = nullptr; // [6656]
    const float* post_attn_ln  = nullptr; // [6656]
    const float* pre_ffn_ln    = nullptr; // [6656]
    const float* post_ffn_ln   = nullptr; // [6656]

    // Fused [Q (H_q*128) | K (H_kv*128) | V (H_kv*128) | Gate (H_q*128)] x 6656
    MatU4S8_MMA  qkv_gate;
    MatNVFP4_MMA qkv_gate_nv;
    // Column-sliced O projection: [6656, H_q*128]
    MatU4S8_MMA  o_proj;
    MatNVFP4_MMA o_proj_nv;
    // Row-sliced MLP Gate & Up: [inter/TP, 6656] each
    MatU4S8_MMA  mlp_gate;
    MatNVFP4_MMA mlp_gate_nv;
    MatU4S8_MMA  mlp_up;
    MatNVFP4_MMA mlp_up_nv;
    // Column-sliced MLP Down: [6656, inter/TP]
    MatU4S8_MMA  mlp_down;
    MatNVFP4_MMA mlp_down_nv;
    // Optional 3-bit MSE MLP (opt-in via SILEX_GLIMMER_MLP_U3=<N>, 0 = OFF!)
    bool         mlp_u3 = false;
    MatU3S8_MMA  mlp_gate_u3;
    MatU3S8_MMA  mlp_up_u3;
    MatU3S8_MMA  mlp_down_u3;
};

struct GlimmerRankGPU {
    int    dev_id          = 0;
    int    lm_row_offset   = 0;
    int    lm_rows         = GlimmerConfig::kVocab;
    size_t clean_vram_bytes = 0;

    GlimmerLayerWeightsGPU layers[GlimmerConfig::kLayers];

    // Final model.language_model.norm.weight (NOT centered: raw w!)
    const float* final_norm = nullptr; // [6656]
    // Sharded LM head [lm_rows, 6656] with output_multiplier in s_out / s2!
    MatU4S8_MMA  lm_head;
    MatNVFP4_MMA lm_head_nv;

    // GPU-resident NVFP4 embed_tokens [202048, 6656] (~0.70 GiB VRAM; zero CPU lookup / H2D!)
    const uint8_t* d_emb_u8 = nullptr;
    const uint8_t* d_emb_sc = nullptr;
    float          d_emb_s2 = 1.0f;

    // Single bulk VRAM arena per GPU
    uint8_t* vram_arena = nullptr;
    size_t   vram_bytes = 0;

    // Quarantined bad physical VRAM slabs
    std::vector<void*> quarantined_slabs;
};

struct GlimmerModel {
    q4::SafetensorsModel st;

    // Host-resident NVFP4 embed_tokens (0 MiB VRAM!)
    const uint8_t* h_emb_u8  = nullptr; // [202048, 3328]
    const uint8_t* h_emb_sc  = nullptr; // [202048, 416]
    float          h_emb_s2  = 1.0f;

    int      tp         = 2; // 1 or 2
    uint32_t nvfp4_mask = kNvAll;
    GlimmerRankGPU gpu[2];

    bool use_nvfp4(uint32_t bit) const { return (nvfp4_mask & bit) != 0u; }

    // Load from HF ModelOpt NVFP4 safetensors directory.
    // For tp==1: uses dev0 (default GPU 0 or specified --gpu-id).
    // For tp==2: uses dev0 and dev1 (default 0, 1).
    bool load(const std::string& model_dir, int tp_size, int dev0, int dev1, std::string& err);
    void destroy();

    // Un-normed embedding lookup (used by DFlash-2 drafter!)
    void lookup_token_embd_raw(int32_t tok, float* out_f32) const;
    // Weightless RMSNorm (eps=1e-5) embedding lookup (used by target model!)
    void lookup_token_embd_normed(int32_t tok, float* out_f32) const;
};

} // namespace glimmer
