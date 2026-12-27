#pragma once

#include "gguf.hpp"
#include "quant_host.hpp"
#include "safetensors.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace q4 {

// =============================================================================
// Shared Host Loader Helpers (used by 2-GPU model.cu, 1-GPU engine_1gpu.cu,
// and pure-CPU unit tests with zero CUDA dependencies)
// =============================================================================

inline bool is_supported_q8_source_type(GgmlType t) {
    switch (t) {
        case GgmlType::Q8_0:
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

inline bool is_supported_embd_type(GgmlType t) {
    switch (t) {
        case GgmlType::Q8_0:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
            return true;
        default:
            return false;
    }
}

// Strict universal row converter -> SOA Q8_0. Returns false (never zero-fills!)
// if the tensor's GgmlType is unsupported or cols is misaligned.
inline bool unpack_gguf_rows_to_soa_q8_checked(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d,
    std::string& err
) {
    if (!t || !t->data) {
        err = "unpack_gguf_rows_to_soa_q8: null tensor";
        return false;
    }
    if (cols <= 0 || (cols % 32) != 0) {
        err = "unpack_gguf_rows_to_soa_q8: cols=" + std::to_string(cols) +
              " must be a positive multiple of 32 for tensor " + t->name;
        return false;
    }
    if (!is_supported_q8_source_type(t->type)) {
        auto info = ggml_type_info(t->type);
        err = "Unsupported GgmlType (" + std::string(info.name) + ", id=" +
              std::to_string(uint32_t(t->type)) + ") for tensor '" + t->name + "'";
        return false;
    }
    const auto tinfo = ggml_type_info(t->type);
    if (tinfo.block_size == 0 || (uint64_t(cols) % tinfo.block_size) != 0) {
        err = "unpack_gguf_rows_to_soa_q8: cols=" + std::to_string(cols) +
              " misaligned with block_size for tensor " + t->name;
        return false;
    }
    const uint64_t row_bytes = (uint64_t(cols) / tinfo.block_size) * uint64_t(tinfo.type_size);
    const uint64_t end_row   = uint64_t(start_row) + uint64_t(n_rows);
    if (end_row < uint64_t(start_row) || row_bytes == 0 || end_row > t->nbytes / row_bytes) {
        err = "unpack_gguf_rows_to_soa_q8: tensor '" + t->name + "' too small (" +
              std::to_string(t->nbytes) + " bytes) for rows [" + std::to_string(start_row) +
              ", " + std::to_string(end_row) + ") x " + std::to_string(cols);
        return false;
    }
    const size_t nb32 = size_t(cols / 32);
    if (t->type == GgmlType::Q8_0) {
        const BlockQ8_0* src = reinterpret_cast<const BlockQ8_0*>(t->data) + start_row * nb32;
        unpack_q8_0_blocks_to_soa(src, n_rows * nb32, dst_qs, dst_d);
        return true;
    }
    const bool is_kquant = (t->type == GgmlType::Q4_K || t->type == GgmlType::Q5_K ||
                            t->type == GgmlType::Q6_K || t->type == GgmlType::IQ4_XS);
    if (is_kquant && (cols % 256) != 0) {
        err = "K-quant tensor '" + t->name + "' cols=" + std::to_string(cols) + " not multiple of 256";
        return false;
    }

    std::vector<float> row_f(cols);
    const size_t nb256 = size_t(cols / 256);
    for (size_t r = 0; r < n_rows; ++r) {
        const size_t gr = start_row + r;
        switch (t->type) {
            case GgmlType::F32:
                std::memcpy(row_f.data(), reinterpret_cast<const float*>(t->data) + gr * cols, cols * sizeof(float));
                break;
            case GgmlType::F16: {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data) + gr * cols;
                for (int i = 0; i < cols; ++i) row_f[i] = fp16_bits_to_f32(s[i]);
                break;
            }
            case GgmlType::BF16: {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data) + gr * cols;
                for (int i = 0; i < cols; ++i) {
                    uint32_t u = uint32_t(s[i]) << 16;
                    std::memcpy(&row_f[i], &u, 4);
                }
                break;
            }
            case GgmlType::Q4_K:
                dequant_q4_k_row(reinterpret_cast<const BlockQ4_K*>(t->data) + gr * nb256, row_f.data(), cols);
                break;
            case GgmlType::Q5_K:
                dequant_q5_k_row(reinterpret_cast<const BlockQ5_K*>(t->data) + gr * nb256, row_f.data(), cols);
                break;
            case GgmlType::Q6_K:
                dequant_q6_k_row(reinterpret_cast<const BlockQ6_K*>(t->data) + gr * nb256, row_f.data(), cols);
                break;
            case GgmlType::IQ4_XS:
                dequant_iq4_xs_row(reinterpret_cast<const BlockIQ4_XS*>(t->data) + gr * nb256, row_f.data(), cols);
                break;
            default:
                err = "Internal error: unhandled GgmlType in unpack_gguf_rows_to_soa_q8_checked";
                return false;
        }
        quantize_f32_row_to_q8_soa(row_f.data(), cols, dst_qs + r * cols, dst_d + r * nb32);
    }
    return true;
}

// Bitmask for MSE-optimal Q4_1 MMA-packed dense projections:
//   bit 0 (1): gdn_in_proj  | bit 1 (2): ssm_out   | bit 2 (4): qsa_qkv_idx
//   bit 3 (8): attn_output  | bit 4 (16): ffn_shexp_gu
// Defaults to 21 (0x15: gdn_in + qsa_qkv_idx + shexp_gu, keeping ssm_out/attn_out Q8_0)
// on UD-IQ4_XS (44/48 Top-1 & 0.0984 Mean KL vs Q8_0 42/48 & 0.1005), and 0 on pure Q8_0.
inline int silex_dense_q41_mask(bool is_q4_moe = false) {
    const char* e = std::getenv("SILEX_DENSE_Q41");
    if (e && *e) return std::atoi(e);
    return is_q4_moe ? 21 : 0;
}

inline void dequant_gguf_rows_to_f32_fatal(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    float* dst_f32
) {
    const size_t nb32  = size_t(cols / 32);
    const size_t nb256 = size_t(cols / 256);
    for (size_t r = 0; r < n_rows; ++r) {
        const size_t gr = start_row + r;
        float* out = dst_f32 + r * size_t(cols);
        switch (t->type) {
            case GgmlType::F32:
                std::memcpy(out, reinterpret_cast<const float*>(t->data) + gr * size_t(cols), size_t(cols) * sizeof(float));
                break;
            case GgmlType::F16: {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data) + gr * size_t(cols);
                for (int i = 0; i < cols; ++i) out[i] = fp16_bits_to_f32(s[i]);
                break;
            }
            case GgmlType::BF16: {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data) + gr * size_t(cols);
                for (int i = 0; i < cols; ++i) {
                    uint32_t u = uint32_t(s[i]) << 16;
                    std::memcpy(&out[i], &u, 4);
                }
                break;
            }
            case GgmlType::Q8_0:
                dequant_q8_0_row(reinterpret_cast<const BlockQ8_0*>(t->data) + gr * nb32, int(nb32), out);
                break;
            case GgmlType::Q4_K:
                dequant_q4_k_row(reinterpret_cast<const BlockQ4_K*>(t->data) + gr * nb256, out, cols);
                break;
            case GgmlType::Q5_K:
                dequant_q5_k_row(reinterpret_cast<const BlockQ5_K*>(t->data) + gr * nb256, out, cols);
                break;
            case GgmlType::Q6_K:
                dequant_q6_k_row(reinterpret_cast<const BlockQ6_K*>(t->data) + gr * nb256, out, cols);
                break;
            case GgmlType::IQ4_XS:
                dequant_iq4_xs_row(reinterpret_cast<const BlockIQ4_XS*>(t->data) + gr * nb256, out, cols);
                break;
            default:
                std::fprintf(stderr, "[silex] FATAL unhandled GgmlType=%u in dequant_gguf_rows_to_f32_fatal\n",
                             unsigned(t->type));
                std::abort();
        }
    }
}

// Strict bounds + type check for direct Q6_K SOA packing (prevents OOB reads on corrupt GGUF).
inline bool check_gguf_q6k_rows(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    std::string& err
) {
    if (!t || !t->data) {
        err = "check_gguf_q6k_rows: null tensor";
        return false;
    }
    if (t->type != GgmlType::Q6_K) {
        err = "check_gguf_q6k_rows: tensor '" + t->name + "' is not Q6_K";
        return false;
    }
    if (cols <= 0 || (cols % 256) != 0) {
        err = "check_gguf_q6k_rows: cols=" + std::to_string(cols) +
              " not positive multiple of 256 for '" + t->name + "'";
        return false;
    }
    const uint64_t row_bytes = uint64_t(cols / 256) * uint64_t(sizeof(BlockQ6_K));
    const uint64_t end_row   = uint64_t(start_row) + uint64_t(n_rows);
    if (end_row < uint64_t(start_row) || row_bytes == 0 || end_row > t->nbytes / row_bytes) {
        err = "check_gguf_q6k_rows: tensor '" + t->name + "' too small (" +
              std::to_string(t->nbytes) + " bytes) for Q6_K rows [" + std::to_string(start_row) +
              ", " + std::to_string(end_row) + ") x " + std::to_string(cols);
        return false;
    }
    return true;
}

// Lookup a GGUF tensor and optionally validate its inner dimensions (ne0, ne1).
inline const GgufTensor* require_gguf_tensor(
    const GgufFile& f,
    const char* name,
    std::string& err,
    int64_t exp_ne0 = -1,
    int64_t exp_ne1 = -1
) {
    const GgufTensor* t = f.find(name);
    if (!t) {
        err = std::string("Missing required GGUF tensor: ") + name;
        return nullptr;
    }
    if (exp_ne0 >= 0 && (t->dims.empty() || int64_t(t->dims[0]) != exp_ne0)) {
        err = std::string("Tensor '") + name + "' ne0 mismatch: got " +
              (t->dims.empty() ? std::string("empty") : std::to_string(t->dims[0])) +
              ", expected " + std::to_string(exp_ne0);
        return nullptr;
    }
    if (exp_ne1 >= 0 && (t->dims.size() < 2 || int64_t(t->dims[1]) != exp_ne1)) {
        err = std::string("Tensor '") + name + "' ne1 mismatch: got " +
              (t->dims.size() < 2 ? std::string("1D") : std::to_string(t->dims[1])) +
              ", expected " + std::to_string(exp_ne1);
        return nullptr;
    }
    return t;
}

// Validate a raw GGUF tensor's byte size (and optional dtype) before memcpy/reinterpret_cast.
inline bool check_gguf_tensor_bytes(
    const GgufTensor* t,
    uint64_t expected_bytes,
    std::string& err,
    GgmlType* expected_type = nullptr
) {
    if (!t || !t->data) {
        err = "null GGUF tensor";
        return false;
    }
    if (expected_type && t->type != *expected_type) {
        err = "Tensor '" + t->name + "' dtype mismatch: got " +
              std::string(ggml_type_info(t->type).name) + ", expected " +
              std::string(ggml_type_info(*expected_type).name);
        return false;
    }
    if (t->nbytes < expected_bytes) {
        err = "Tensor '" + t->name + "' size too small: got " + std::to_string(t->nbytes) +
              " bytes, expected >= " + std::to_string(expected_bytes);
        return false;
    }
    return true;
}

// Range-checked host token embedding lookup (0 <= tok < vocab_size).
// Returns false and zeroes out_f32 if tok is out of range or type is unsupported.
inline bool lookup_token_embd_host(
    const uint8_t* raw,
    GgmlType type,
    int32_t tok,
    int vocab_size,
    int embd_dim,
    float* out_f32
) {
    if (!raw || tok < 0 || tok >= vocab_size) {
        std::memset(out_f32, 0, size_t(embd_dim) * sizeof(float));
        return false;
    }
    if (type == GgmlType::Q8_0) {
        const int n_blocks = embd_dim / 32;
        const BlockQ8_0* tbl = reinterpret_cast<const BlockQ8_0*>(raw);
        dequant_q8_0_row(tbl + size_t(tok) * n_blocks, n_blocks, out_f32);
        return true;
    }
    if (type == GgmlType::Q5_K) {
        const int nb256 = embd_dim / 256;
        dequant_q5_k_row(reinterpret_cast<const BlockQ5_K*>(raw) + size_t(tok) * nb256, out_f32, embd_dim);
        return true;
    }
    if (type == GgmlType::Q6_K) {
        const int nb256 = embd_dim / 256;
        dequant_q6_k_row(reinterpret_cast<const BlockQ6_K*>(raw) + size_t(tok) * nb256, out_f32, embd_dim);
        return true;
    }
    if (type == GgmlType::Q4_K) {
        const int nb256 = embd_dim / 256;
        dequant_q4_k_row(reinterpret_cast<const BlockQ4_K*>(raw) + size_t(tok) * nb256, out_f32, embd_dim);
        return true;
    }
    if (type == GgmlType::F32) {
        std::memcpy(out_f32, reinterpret_cast<const float*>(raw) + size_t(tok) * embd_dim, size_t(embd_dim) * sizeof(float));
        return true;
    }
    if (type == GgmlType::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(raw) + size_t(tok) * embd_dim;
        for (int i = 0; i < embd_dim; ++i) out_f32[i] = fp16_bits_to_f32(s[i]);
        return true;
    }
    if (type == GgmlType::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(raw) + size_t(tok) * embd_dim;
        for (int i = 0; i < embd_dim; ++i) {
            uint32_t u = uint32_t(s[i]) << 16;
            std::memcpy(&out_f32[i], &u, 4);
        }
        return true;
    }
    std::memset(out_f32, 0, size_t(embd_dim) * sizeof(float));
    return false;
}

// Range-checked host PLE (Per-Layer Embedding) n-gram hash table lookup.
inline void lookup_ple_embd_host(
    const BlockQ8_0* h_ple_table,
    const uint64_t ple_mult[3],
    const uint64_t ple_head_vocab[16],
    const uint64_t ple_head_offset[16],
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2,
    int vocab_size,
    int32_t ple_eos_id,
    int ple_head_dim,
    float* out_f32
) {
    if (!h_ple_table) {
        std::memset(out_f32, 0, size_t(16) * size_t(ple_head_dim) * sizeof(float));
        return;
    }
    auto sanitize = [&](int32_t t) -> int32_t {
        return (t < 0 || t >= vocab_size) ? ple_eos_id : t;
    };
    int64_t ctx[3];
    ctx[0] = sanitize(tok_cur);
    bool cut = (tok_prev1 < 0 || tok_prev1 >= vocab_size || tok_prev1 == ple_eos_id);
    ctx[1] = cut ? ple_eos_id : tok_prev1;
    cut = cut || (tok_prev2 < 0 || tok_prev2 >= vocab_size || tok_prev2 == ple_eos_id);
    ctx[2] = cut ? ple_eos_id : tok_prev2;

    const int head_blocks = ple_head_dim / 32; // 4 blocks = 128 elems
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = uint64_t(ctx[0]) * ple_mult[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= uint64_t(ctx[j]) * ple_mult[j];
        }
        const int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            const int h_i = base + g;
            const uint64_t row = (mixed % ple_head_vocab[h_i]) + ple_head_offset[h_i];
            dequant_q8_0_row(h_ple_table + row * head_blocks, head_blocks, out_f32 + h_i * ple_head_dim);
        }
    }
}

// Range-checked host PLE lookup from native FP8 (F8_E4M3) sharded safetensors table
inline void lookup_ple_embd_fp8_host(
    const Fp8PleTable& fp8_ple,
    const uint64_t ple_mult[3],
    const uint64_t ple_head_vocab[16],
    const uint64_t ple_head_offset[16],
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2,
    int vocab_size,
    int32_t ple_eos_id,
    int ple_head_dim,
    float* out_f32
) {
    if (!fp8_ple.valid) {
        std::memset(out_f32, 0, size_t(16) * size_t(ple_head_dim) * sizeof(float));
        return;
    }
    auto sanitize = [&](int32_t t) -> int32_t {
        return (t < 0 || t >= vocab_size) ? ple_eos_id : t;
    };
    int64_t ctx[3];
    ctx[0] = sanitize(tok_cur);
    bool cut = (tok_prev1 < 0 || tok_prev1 >= vocab_size || tok_prev1 == ple_eos_id);
    ctx[1] = cut ? ple_eos_id : tok_prev1;
    cut = cut || (tok_prev2 < 0 || tok_prev2 >= vocab_size || tok_prev2 == ple_eos_id);
    ctx[2] = cut ? ple_eos_id : tok_prev2;

    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = uint64_t(ctx[0]) * ple_mult[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= uint64_t(ctx[j]) * ple_mult[j];
        }
        const int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            const int h_i = base + g;
            const uint64_t row = (mixed % ple_head_vocab[h_i]) + ple_head_offset[h_i];
            fp8_ple.lookup_row(row, out_f32 + h_i * ple_head_dim);
        }
    }
}

// HF GDN V-head [16 k_heads, 2 v_per_k] -> GGUF/Silex [2, 16] permutation
inline constexpr int hf_v_head_for_gguf_v(int gv) {
    return (gv < 16) ? (gv * 2) : ((gv - 16) * 2 + 1);
}

inline bool allow_unverified_vram() {
    const char* env = std::getenv("SILEX_ALLOW_UNVERIFIED_VRAM");
    return env && env[0] == '1' && env[1] == '\0';
}

inline bool vram_guard_enabled() {
    const char* env = std::getenv("SILEX_VRAM_GUARD");
    return !(env && env[0] == '0' && env[1] == '\0');
}

inline float parse_env_float(const char* name, float def, float lo, float hi) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    char* end = nullptr;
    float v = std::strtof(e, &end);
    if (end == e || !std::isfinite(v)) return def;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// Single-source-of-truth runtime tuning helpers (used by both engines and daemon READY provenance)
inline int silex_ep_g1_wt() {
    static const int val = []() {
        const char* e = std::getenv("SILEX_EP_G1_WT");
        return (e && *e) ? std::atoi(e) : 100; // equal 50/50 split by default
    }();
    return val;
}

inline bool silex_moe_hw16() {
    static const bool val = []() {
        const char* e = std::getenv("SILEX_MOE_HW16");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    return val;
}

inline bool silex_moe_atomic(int tokens) {
    static const bool deterministic = [] {
        const char* value = std::getenv("SILEX_DETERMINISTIC_MOE");
        return value && std::atoi(value) != 0;
    }();
    return !deterministic && tokens >= 2 && tokens <= 8;
}

inline bool silex_f32_router() {
    static const bool val = []() {
        const char* e = std::getenv("SILEX_F32_ROUTER");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    return val;
}

inline bool silex_f32_allreduce() {
    static const bool val = []() {
        const char* e = std::getenv("SILEX_F32_ALLREDUCE");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    return val;
}

// Optional diagnostic sink used only by friend SparseParityProbe (null in production).
// Buffers are pinned host pointers managed by the test harness so cudaMemcpyAsync never blocks.
struct LayerTraceSink {
    int watch_t = 0; // batch row (0..T-1) to snapshot via cudaMemcpyAsync
    float* attn_res[40]  = {}; // [8192] res_hc after attention combine
    float* router_lg[40] = {}; // [256] MoE router logits
    float* moe_res[40]   = {}; // [8192] res_hc after MoE combine
};

} // namespace q4
