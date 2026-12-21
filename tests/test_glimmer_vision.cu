#include "glimmer_vision.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Metrics {
    double rel_l2 = 0.0;
    double cos_sim = 0.0;
    double max_abs = 0.0;
};

static Metrics compare_f32(const float* ref, const float* got, size_t n) {
    double num = 0.0, den = 0.0, dot = 0.0, nr = 0.0, ng = 0.0, max_a = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = double(ref[i]);
        double g = double(got[i]);
        double d = r - g;
        num += d * d;
        den += r * r;
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
        double ad = std::fabs(d);
        if (ad > max_a) max_a = ad;
    }
    Metrics m;
    m.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
    m.max_abs = max_a;
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = std::getenv("SILEX_GLIMMER_MODEL") ? std::getenv("SILEX_GLIMMER_MODEL") : "";
    std::string img_path;
    std::string ref_path;
    int gpu_id = std::getenv("SILEX_GPU_ID") ? std::atoi(std::getenv("SILEX_GPU_ID")) : 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_dir = next();
        else if (a == "--image") img_path = next();
        else if (a == "--ref") ref_path = next();
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --model <Muse-Glimmer-dir> [--gpu-id 0] [--image <png>] [--ref <hf_vis_ref.bin>]\n", argv[0]);
        return 1;
    }

    // 1. Unit check smart_resize
    {
        int th = 0, tw = 0;
        glimmer::glimmer_smart_resize(200, 300, 28, 4096, th, tw);
        if (th != 196 || tw != 308) {
            std::fprintf(stderr, "[FAIL] smart_resize(200,300) = (%d,%d), expected (196,308)\n", th, tw);
            return 1;
        }
        std::printf("[PASS] smart_resize(200, 300) -> (%d, %d) (grid 14x22, 77 tokens)\n", th, tw);
    }

    glimmer::GlimmerVisionEncoder enc;
    std::string err;
    if (!enc.load(model_dir, gpu_id, err)) {
        std::fprintf(stderr, "[FAIL] Vision load failed: %s\n", err.c_str());
        return 1;
    }

    if (!ref_path.empty()) {
        std::ifstream f(ref_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[FAIL] Cannot open ref file: %s\n", ref_path.c_str());
            return 1;
        }
        int32_t thw[3] = {};
        f.read(reinterpret_cast<char*>(thw), sizeof(thw));
        const int grid_h = thw[1], grid_w = thw[2];
        const int n_patches = grid_h * grid_w;
        const int n_tokens  = (grid_h / 2) * (grid_w / 2);

        std::vector<float> ref_pv(size_t(n_patches) * 1176ULL);
        std::vector<float> ref_pe(size_t(n_patches) * 1536ULL);
        std::vector<float> ref_vt(size_t(n_tokens)  * 6144ULL);
        std::vector<float> ref_fn(size_t(n_tokens)  * 6656ULL);
        f.read(reinterpret_cast<char*>(ref_pv.data()), std::streamsize(ref_pv.size() * 4));
        f.read(reinterpret_cast<char*>(ref_pe.data()), std::streamsize(ref_pe.size() * 4));
        f.read(reinterpret_cast<char*>(ref_vt.data()), std::streamsize(ref_vt.size() * 4));
        f.read(reinterpret_cast<char*>(ref_fn.data()), std::streamsize(ref_fn.size() * 4));
        if (!f) {
            std::fprintf(stderr, "[FAIL] Truncated ref file: %s\n", ref_path.c_str());
            return 1;
        }

        // A. Compare exact kernel math given identical HF pixel_values
        std::vector<float> got_pe, got_vt, got_fn;
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.encode_patches(ref_pv.data(), grid_h, grid_w, got_fn, err, &got_pe, &got_vt)) {
            std::fprintf(stderr, "[FAIL] encode_patches failed: %s\n", err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto m_pe = compare_f32(ref_pe.data(), got_pe.data(), ref_pe.size());
        const auto m_vt = compare_f32(ref_vt.data(), got_vt.data(), ref_vt.size());
        const auto m_fn = compare_f32(ref_fn.data(), got_fn.data(), ref_fn.size());
        std::printf("[HF_REF | exact pv] patch_emb rel_l2=%.5f cos=%.6f | vt_out rel_l2=%.5f cos=%.6f | final rel_l2=%.5f cos=%.6f (%.1f ms)\n",
                    m_pe.rel_l2, m_pe.cos_sim, m_vt.rel_l2, m_vt.cos_sim, m_fn.rel_l2, m_fn.cos_sim, ms);
        // Tolerance is strictly tighter than official HF native torch.bfloat16 vs FP32 (rel_l2=0.165, cos=0.986)
        if (m_fn.rel_l2 > 0.15 || m_fn.cos_sim < 0.99) {
            std::fprintf(stderr, "[FAIL] Final embedding parity exceeded tolerance!\n");
            return 1;
        }

        // B. Compare full end-to-end C++ image decode + bilinear resize + CUDA ViT vs HF
        if (!img_path.empty()) {
            glimmer::VisionPreprocessResult prep;
            if (!glimmer::glimmer_preprocess_image_file(img_path, 4096, prep, err)) {
                std::fprintf(stderr, "[FAIL] preprocess_image_file failed: %s\n", err.c_str());
                return 1;
            }
            if (prep.grid_h != grid_h || prep.grid_w != grid_w) {
                std::fprintf(stderr, "[FAIL] grid mismatch: (%d,%d) vs (%d,%d)\n",
                             prep.grid_h, prep.grid_w, grid_h, grid_w);
                return 1;
            }
            const auto m_pv = compare_f32(ref_pv.data(), prep.pixel_values.data(), ref_pv.size());
            std::vector<float> e2e_fn;
            const auto t1 = std::chrono::steady_clock::now();
            if (!enc.encode_patches(prep.pixel_values.data(), prep.grid_h, prep.grid_w, e2e_fn, err)) {
                std::fprintf(stderr, "[FAIL] e2e encode_patches failed: %s\n", err.c_str());
                return 1;
            }
            const double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            const auto m_e2e = compare_f32(ref_fn.data(), e2e_fn.data(), ref_fn.size());
            std::printf("[HF_REF | E2E PNG]  pixel_val rel_l2=%.5f cos=%.6f | final rel_l2=%.5f cos=%.6f (%.1f ms)\n",
                        m_pv.rel_l2, m_pv.cos_sim, m_e2e.rel_l2, m_e2e.cos_sim, ms2);
            if (m_pv.rel_l2 > 0.005 || m_e2e.cos_sim < 0.97) {
                std::fprintf(stderr, "[FAIL] E2E PNG parity exceeded tolerance!\n");
                return 1;
            }
        }
        std::printf("[PASS] test_glimmer_vision HF parity verified!\n");
    } else {
        // Standalone smoke check with a synthetic RGB image
        const int W = 256, H = 256;
        std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3ULL, 128);
        glimmer::VisionPreprocessResult prep;
        if (!glimmer::glimmer_preprocess_rgb(rgb.data(), W, H, 4096, prep, err)) {
            std::fprintf(stderr, "[FAIL] preprocess_rgb: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> out;
        if (!enc.encode_patches(prep.pixel_values.data(), prep.grid_h, prep.grid_w, out, err)) {
            std::fprintf(stderr, "[FAIL] encode_patches: %s\n", err.c_str());
            return 1;
        }
        double s2 = 0.0;
        for (float v : out) s2 += double(v) * double(v);
        double rms = std::sqrt(s2 / double(out.size()));
        std::printf("[PASS] test_glimmer_vision smoke: %d tokens x 6656, rms=%.4f\n", prep.n_img_tokens, rms);
    }

    enc.destroy();
    return 0;
}
