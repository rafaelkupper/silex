#pragma once

#include "comm_pcie.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <string>

namespace q4 {

// Native clean-room loader & GPU kernels for Qwen4-35B-A3B-Loop.safetensors
// (format: strata_dual_coda_loop_v1, core_layers=12..27, coda_layers=28..39,
//  r_lora=128, r_mix=56, bypass_effort_off=true -> loop_direct_t1=true!)

struct LoRA2048GPU {
    const __nv_bfloat16* a = nullptr; // [128, 2048]
    const __nv_bfloat16* b = nullptr; // [2048, 128]
};

struct LoopMixerGPU {
    const __nv_bfloat16* norm  = nullptr; // [8192]
    const __nv_bfloat16* mix_a = nullptr; // [56, 8192]
    const __nv_bfloat16* mix_b = nullptr; // [8192, 56]
    const __nv_bfloat16* gate  = nullptr; // [4, 2048]
};

struct LoopRankGPU {
    uint8_t* arena = nullptr;

    // Core layers 12..27 (indexed 0..15)
    LoRA2048GPU core_p1_attn[16];
    LoRA2048GPU core_p1_mlp[16];
    LoopMixerGPU mixers[16];

    // Coda layers 28..39 (indexed 0..11)
    LoRA2048GPU coda_univ_attn[12];
    LoRA2048GPU coda_univ_mlp[12];

    float cd_omega[12] = {};

    float* d_mid = nullptr;
};

class LoopAdapter {
public:
    static constexpr int kCoreStart = 12;
    static constexpr int kCoreEnd   = 27; // inclusive (16 layers)
    static constexpr int kCodaStart = 28;
    static constexpr int kCodaEnd   = 39; // inclusive (12 layers)
    static constexpr int kRankLora  = 128;
    static constexpr int kRankMix   = 56;

    enum class Stage { Stock, Refinement, Coda };
    enum class Target { Attention, Mlp };

    bool load(const std::string& safetensors_path, int n_gpus, int max_rows, std::string& err);
    void destroy();
    bool is_loaded() const { return loaded_; }

    void apply_lora(int r, Stage stage, Target target, int layer, const float* src, float* dst,
                    int rows, const uint8_t* coda_rows, cudaStream_t stream) const;

    void apply_mixer(int r, int layer, float* h, const float* previous, float* normed,
                     int rows, cudaStream_t stream) const;

private:
    bool loaded_ = false;
    int  n_gpus_ = 0;
    int  max_rows_ = 0;
    LoopRankGPU gpu_[2];
};

} // namespace q4
