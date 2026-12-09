#pragma once

#include "comm_pcie.cuh"
#include <cuda_fp16.h>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

// Native clean-room loader & GPU kernels for Qwen4-35B-A3B-Loop.safetensors
// (format: strata_dual_coda_loop_v1, core_layers=12..27, coda_layers=28..39,
//  r_lora=128, r_mix=56, bypass_effort_off=true -> loop_direct_t1=true!)

struct LoRA2048GPU {
    const half* a = nullptr; // [128, 2048] FP16
    const half* b = nullptr; // [2048, 128] FP16
};

struct LoopMixerGPU {
    const half* norm  = nullptr; // [8192] FP16
    const half* mix_a = nullptr; // [56, 8192] FP16
    const half* mix_b = nullptr; // [8192, 56] FP16
    const half* gate  = nullptr; // [4, 2048] FP16
};

struct LoopRankGPU {
    uint8_t* arena = nullptr;
    size_t   bytes = 0;

    // Core layers 12..27 (indexed 0..15)
    LoRA2048GPU core_p1_attn[16];
    LoRA2048GPU core_p1_mlp[16];
    LoRA2048GPU core_p2_attn[16];
    LoRA2048GPU core_p2_mlp[16];
    LoopMixerGPU mixers[16];

    // Coda layers 28..39 (indexed 0..11)
    LoRA2048GPU coda_compact_attn[12];
    LoRA2048GPU coda_compact_mlp[12];
    LoRA2048GPU coda_univ_attn[12];
    LoRA2048GPU coda_univ_mlp[12];

    float cd_omega[12] = {};

    // Tiny scratch [256, 128] for LoRA intermediate & [256, 56] for mixer
    float* d_lora_mid = nullptr;
    float* d_mix_mid  = nullptr;
};

class LoopAdapter {
public:
    static constexpr int kCoreStart = 12;
    static constexpr int kCoreEnd   = 27; // inclusive (16 layers)
    static constexpr int kCodaStart = 28;
    static constexpr int kCodaEnd   = 39; // inclusive (12 layers)
    static constexpr int kRankLora  = 128;
    static constexpr int kRankMix   = 56;

    bool bypass_effort_off = true; // loop_direct_t1 = true when thinking OFF

    bool load(const std::string& safetensors_path, int n_gpus, std::string& err);
    void destroy();
    bool is_loaded() const { return loaded_; }

    // Apply residual LoRA: dst[T, 2048] += scale * (B @ (A @ src[T, 2048]))
    void apply_lora(int r, const float* src, float* dst, const LoRA2048GPU& lora,
                    int T, float scale, cudaStream_t stream) const;

    // Apply Pass-2 HC residual mixer at core layer il (12..27) on res_hc[T, 4, 2048]
    void apply_mixer(int r, float* res_hc, int il, int T, cudaStream_t stream) const;

    const LoopRankGPU& rank(int r) const { return gpu_[r]; }

private:
    bool loaded_ = false;
    int  n_gpus_ = 0;
    LoopRankGPU gpu_[2];
};

} // namespace q4
