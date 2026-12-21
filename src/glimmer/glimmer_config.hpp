#pragma once

#include <cstdint>

namespace glimmer {

// =============================================================================
// Muse-Glimmer-1.5-30B Compile-Time Architecture Constants
// Verified against meta-models/Muse-Glimmer-1.5-30B-NVFP4/config.json,
// meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json,
// and transformers/models/muse_glimmer/modeling_muse_glimmer.py.
// =============================================================================
struct GlimmerConfig {
    static constexpr int   kLayers        = 52;
    static constexpr int   kEmbd          = 6656;   // 104 * 64, 26 * 256
    static constexpr int   kInter         = 19968;  // 312 * 64, 78 * 256 (TP=2: 9984 = 156 * 64)
    static constexpr int   kNHead         = 32;
    static constexpr int   kNKVHead       = 2;
    static constexpr int   kHeadDim       = 128;
    static constexpr int   kGqaRatio      = kNHead / kNKVHead; // 16
    static constexpr int   kQDim          = kNHead * kHeadDim;   // 4096
    static constexpr int   kKVDim         = kNKVHead * kHeadDim; // 256
    static constexpr int   kQKVGateDim    = kQDim + kKVDim + kKVDim + kQDim; // 8704
    static constexpr int   kVocab         = 202048; // TP=2: 101024 (divisible by 32 & 16)
    static constexpr int   kSlidingWindow = 2048;
    static constexpr int   kGlobalLayers  = 13;     // il % 4 == 3: {3, 7, 11, ..., 51}
    static constexpr int   kLocalLayers   = 39;     // il % 4 != 3

    static constexpr float kRmsEps        = 1e-5f;
    static constexpr float kPostNormEps   = 1e-8f;
    static constexpr float kRopeTheta     = 500000.0f;
    static constexpr float kQkScaleFactor = 3.87f;
    // Attention logit scale: qk_scale_factor / sqrt(head_dim)
    static constexpr float kInvSqrtHead   = 0.08838834764831845f; // 1 / sqrt(128)
    static constexpr float kAttnScale     = kQkScaleFactor * kInvSqrtHead;
    static constexpr float kOutputMult    = 0.19611613513818404f; // 1 / sqrt(26)
    static constexpr float kSoftcap       = 20.0f;
    static constexpr float kInvSoftcap    = 0.05f;

    static constexpr int32_t kBosId       = 200000;
    static constexpr int32_t kEosId       = 200001;
    static constexpr int32_t kEotId       = 200008;
    static constexpr int32_t kPadId       = 200018;
    static constexpr int32_t kVideoTokId  = 200091;
    static constexpr int32_t kImageTokId  = 200092;

    // Paged KV cache geometry for the 13 global NoPE layers
    static constexpr int kKvPageSize      = 128;
    static constexpr int kKvBlocksPerHead = kHeadDim / 32; // 4 int8 blocks per 128-dim head

    // DFlash-2 assistant (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
    static constexpr int   kDf2Layers     = 5;
    static constexpr int   kDf2Embd       = 6656;
    static constexpr int   kDf2Inter      = 19968;
    static constexpr int   kDf2Heads      = 32;
    static constexpr int   kDf2KVHeads    = 8;
    static constexpr int   kDf2HeadDim    = 128;
    static constexpr int   kDf2Window     = 2048;
    static constexpr int   kDf2Block      = 16;   // 1 anchor + 15 draft tokens
    static constexpr int   kDf2DraftMax   = 15;
    static constexpr int   kDf2ConvK      = 2;
    static constexpr int   kDf2ConvGroup  = 16;
    static constexpr int   kDf2Rank       = 256;
    static constexpr int   kDf2TopK       = 16;
    static constexpr int   kDf2NumTaps    = 5;
    static constexpr int32_t kDf2MaskId   = 201818;
    // Tap hidden state after these 0-indexed decoder layers (verified at parity stage)
    static constexpr int   kDf2TapLayers[kDf2NumTaps] = {1, 13, 25, 37, 49};

    static constexpr bool is_global(int il) { return (il & 3) == 3; }
    static constexpr int  global_idx(int il) { return il >> 2; }           // 0..12
    static constexpr int  local_idx(int il)  { return il - (il >> 2); }    // 0..38
};

} // namespace glimmer
