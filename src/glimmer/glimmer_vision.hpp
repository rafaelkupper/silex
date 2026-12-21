#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {

// =============================================================================
// Zero-Dependency C++20/CUDA Vision Encoder for Muse-Glimmer-1.5-30B-NVFP4
// =============================================================================
// Loads vision weights directly from the Hugging Face safetensors directory
// (model-00005-of-00005.safetensors / model.safetensors.index.json):
//   - 50-layer ViT (hidden=1536, intermediate=8960, 16 heads x head_dim=96,
//     32x32 bilinear pos embed, 2D Vision RoPE, windowed + full attention)
//   - Mixed precision weights kept native in VRAM (~1.68 GiB total):
//       * attn.{q,k,v,proj} & mlp.fc2 : MXFP8 (FP8 E4M3FN + UE8M0 per 32)
//       * mlp.fc1                     : W4A16 NVFP4 (E2M1 + FP8 E4M3 per 16)
//       * patch_embed, adapter, proj  : BF16 -> FP16
//   - 2x2 pixel shuffle -> vision_adapter (6144 -> 4096 -> 4096, GELU) ->
//     vision_projection (4096 -> 6656) -> weightless perception_emb_norm (FP32)
//   - Image decoding via single-header public-domain stb_image.h (PNG/JPEG/BMP/GIF)
// =============================================================================

struct GlimmerVisionConfig {
    static constexpr int kHidden          = 1536;
    static constexpr int kIntermediate    = 8960;
    static constexpr int kNumHeads        = 16;
    static constexpr int kHeadDim         = 96;
    static constexpr int kNumLayers       = 50;
    static constexpr int kPatchSize       = 14;
    static constexpr int kTemporalPatch   = 2;
    static constexpr int kMergeSize       = 2;
    static constexpr int kPatchDim        = kTemporalPatch * 3 * kPatchSize * kPatchSize; // 1176
    static constexpr int kPosGridSide     = 32;
    static constexpr int kWindowGrid      = 32; // window_size / patch_size = 448 / 14
    static constexpr int kMaxImageTokens  = 4096;
    static constexpr int kOutHidden       = 6144; // kHidden * 4
    static constexpr int kProjHidden      = 4096;
    static constexpr int kTextHidden      = 6656;
    static constexpr float kLayerNormEps  = 1e-5f;
    static constexpr float kRmsNormEps    = 1e-5f;
    static constexpr float kRopeTheta     = 10000.0f;

    static constexpr bool is_full_attn(int layer) {
        return ((layer % 4) == 3) || (layer == kNumLayers - 1);
    }
};

struct VisionPreprocessResult {
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int n_patches = 0;
    int n_img_tokens = 0;
    std::vector<float> pixel_values; // [n_patches, 1176]
};

// Pure-CPU exact port of MuseGlimmerImageProcessor (smart_resize + antialiased
// bilinear resize + rescale/normalize + temporal=2 patchify).
void glimmer_smart_resize(
    int height, int width, int patch_size, int max_tokens,
    int& out_h, int& out_w
);

bool glimmer_preprocess_rgb(
    const uint8_t* rgb, int width, int height,
    int max_image_tokens,
    VisionPreprocessResult& out,
    std::string& err
);

bool glimmer_preprocess_image_file(
    const std::string& path,
    int max_image_tokens,
    VisionPreprocessResult& out,
    std::string& err
);

bool glimmer_write_sve1(
    const std::string& path,
    const float* embeds,
    int n_tokens,
    int grid_x,
    int grid_y,
    int n_embd,
    std::string& err
);

class GlimmerVisionEncoder {
public:
    GlimmerVisionEncoder() = default;
    ~GlimmerVisionEncoder() { destroy(); }

    GlimmerVisionEncoder(const GlimmerVisionEncoder&) = delete;
    GlimmerVisionEncoder& operator=(const GlimmerVisionEncoder&) = delete;

    // Load vision weights from a Muse-Glimmer HF safetensors directory onto `gpu_id`.
    bool load(const std::string& model_dir, int gpu_id, std::string& err);
    bool is_loaded() const { return loaded_; }
    int  gpu_id()    const { return gpu_id_; }
    size_t vram_bytes() const { return vram_bytes_; }

    // Encode preprocessed pixel_values [grid_h * grid_w, 1176] into final
    // perception_emb_norm'd FP32 embeddings [n_img_tokens, 6656].
    // Optional diagnostic outputs (host FP32) may be passed for parity testing.
    bool encode_patches(
        const float* pixel_values_host,
        int grid_h,
        int grid_w,
        std::vector<float>& out_final_f32,
        std::string& err,
        std::vector<float>* out_patch_embeds_f32 = nullptr,
        std::vector<float>* out_vt_shuffled_f32  = nullptr
    );

    // Convenience: decode image file -> preprocess -> encode -> write SVE1 file.
    bool encode_file_to_sve1(
        const std::string& img_path,
        const std::string& sve_path,
        int max_image_tokens,
        int& out_n_tokens,
        std::string& err
    );

    void destroy();

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool loaded_ = false;
    int gpu_id_ = 0;
    size_t vram_bytes_ = 0;
};

} // namespace glimmer
