#pragma once

#include "model_arena.cuh"
#include "model_common.hpp"
#include "safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <string>
#include <thread>
#include <vector>

namespace q4 {

// =============================================================================
// Shared Hugging Face ModelOpt NVFP4+FP8 Safetensors Loader Helpers
// Used by both 2-GPU (model.cu) and 1-GPU (engine_1gpu.cu).
// =============================================================================

struct StExpertPtrs {
    const uint8_t* g_w = nullptr;
    const uint8_t* g_s = nullptr;
    float          g_s2 = 1.0f;
    const uint8_t* u_w = nullptr;
    const uint8_t* u_s = nullptr;
    float          u_s2 = 1.0f;
    const uint8_t* d_w = nullptr;
    const uint8_t* d_s = nullptr;
    float          d_s2 = 1.0f;
};

inline bool st_require(SafetensorsModel& st, const std::string& name, const StTensorView*& out, std::string& err) {
    std::string ferr;
    out = st.find(name, ferr);
    if (!out) {
        err = ferr.empty() ? ("missing safetensors tensor: " + name) : ferr;
        return false;
    }
    return true;
}

inline bool st_load_fp8_ple_table(SafetensorsModel& st, Fp8PleTable& out, std::string& err) {
    const std::string base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    const StTensorView* t_sc = nullptr;
    if (!st_require(st, base + "weight_scale", t_sc, err)) return false;
    if (!read_st_scalar_f32(t_sc, out.weight_scale, err)) return false;
    for (int i = 0; i < 128; ++i) {
        const StTensorView* ts = nullptr;
        if (!st_require(st, base + "shard_" + std::to_string(i) + ".weight", ts, err)) return false;
        if (ts->dtype != StDtype::F8_E4M3 || ts->shape.size() != 2 || ts->shape[1] != 128) {
            err = "unexpected FP8 PLE shard dtype/shape: " + ts->name;
            return false;
        }
        if (i == 0) out.rows_per_shard = size_t(ts->shape[0]);
        out.shard_data[size_t(i)] = ts->data;
        ::madvise(const_cast<uint8_t*>(ts->data), ts->nbytes, MADV_WILLNEED);
    }
    out.valid = true;
    return true;
}

inline bool st_add_f32_vec(
    ArenaBuilder& ab,
    SafetensorsModel& st,
    const std::string& name,
    size_t count,
    const float** dst,
    std::string& err,
    float add_offset = 0.0f
) {
    const StTensorView* t = nullptr;
    if (!st_require(st, name, t, err)) return false;
    std::vector<uint8_t> buf(count * sizeof(float));
    if (!read_st_1d_f32(t, count, reinterpret_cast<float*>(buf.data()), err, add_offset)) return false;
    ab.add_owned(std::move(buf), dst);
    return true;
}

inline bool st_add_f16_mat(
    ArenaBuilder& ab,
    SafetensorsModel& st,
    const std::string& name,
    size_t count,
    const half** dst,
    std::string& err
) {
    const StTensorView* t = nullptr;
    if (!st_require(st, name, t, err)) return false;
    std::vector<float> f32(count);
    if (!read_st_1d_f32(t, count, f32.data(), err, 0.0f)) return false;
    std::vector<uint8_t> buf(count * sizeof(uint16_t));
    half* h = reinterpret_cast<half*>(buf.data());
    for (size_t i = 0; i < count; ++i) h[i] = __float2half(f32[i]);
    ab.add_owned(std::move(buf), dst);
    return true;
}

inline bool st_resolve_layer_experts(
    SafetensorsModel& st,
    int il,
    int exp_base,
    int exp_count,
    std::vector<StExpertPtrs>& out,
    std::string& err
) {
    out.resize(size_t(exp_count));
    const std::string lpre = "model.language_model.layers." + std::to_string(il) + ".mlp.experts.";
    for (int le = 0; le < exp_count; ++le) {
        const std::string ep = lpre + std::to_string(exp_base + le) + ".";
        auto load_one = [&](const char* proj, size_t expected_w, size_t expected_s,
                            const uint8_t*& w_ptr, const uint8_t*& s_ptr, float& s2_out) -> bool {
            const StTensorView *tw = nullptr, *ts = nullptr, *ts2 = nullptr;
            if (!st_require(st, ep + proj + ".weight", tw, err)) return false;
            if (!st_require(st, ep + proj + ".weight_scale", ts, err)) return false;
            if (!st_require(st, ep + proj + ".weight_scale_2", ts2, err)) return false;
            if (tw->dtype != StDtype::U8 || tw->nbytes < expected_w ||
                ts->dtype != StDtype::F8_E4M3 || ts->nbytes < expected_s) {
                err = "invalid NVFP4 expert tensor dtype/size: " + tw->name;
                return false;
            }
            if (!read_st_scalar_f32(ts2, s2_out, err)) return false;
            w_ptr = tw->data;
            s_ptr = ts->data;
            return true;
        };
        auto& p = out[size_t(le)];
        if (!load_one("gate_proj", 512ULL * 1024, 512ULL * 128, p.g_w, p.g_s, p.g_s2)) return false;
        if (!load_one("up_proj",   512ULL * 1024, 512ULL * 128, p.u_w, p.u_s, p.u_s2)) return false;
        if (!load_one("down_proj", 2048ULL * 256, 2048ULL * 32, p.d_w, p.d_s, p.d_s2)) return false;
    }
    return true;
}

inline void st_add_nvfp4_experts(
    ArenaBuilder& ab,
    std::vector<StExpertPtrs>&& exps,
    MatNVFP4_SOA* gu_dst,
    MatNVFP4_SOA* dn_dst
) {
    const size_t ecnt = exps.size();
    auto shared_exps = std::make_shared<std::vector<StExpertPtrs>>(std::move(exps));

    ab.add_nvfp4_custom(ecnt * 1024ULL, 2048, ecnt * 2ULL, gu_dst,
        [shared_exps, ecnt](uint8_t* qs, uint16_t* ds, float* s2) {
            const int n_th = (ecnt >= 64) ? 8 : 4;
            std::vector<std::thread> workers;
            workers.reserve(size_t(n_th));
            for (int ti = 0; ti < n_th; ++ti) {
                workers.emplace_back([&, ti]() {
                    const size_t e0 = (ecnt * size_t(ti)) / size_t(n_th);
                    const size_t e1 = (ecnt * size_t(ti + 1)) / size_t(n_th);
                    for (size_t e = e0; e < e1; ++e) {
                        const auto& p = (*shared_exps)[e];
                        s2[e * 2 + 0] = 0.5f * p.g_s2;
                        s2[e * 2 + 1] = 0.5f * p.u_s2;
                        uint8_t*  dq = qs + e * 1024ULL * 1024ULL;
                        uint16_t* dd = ds + e * 1024ULL * 64ULL;
                        for (size_t r = 0; r < 512; ++r) {
                            pack_nvfp4_row_prmt(p.g_w + r * 1024, p.g_s + r * 128, 2048,
                                                dq + (r * 2 + 0) * 1024, dd + (r * 2 + 0) * 64);
                            pack_nvfp4_row_prmt(p.u_w + r * 1024, p.u_s + r * 128, 2048,
                                                dq + (r * 2 + 1) * 1024, dd + (r * 2 + 1) * 64);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
        });

    ab.add_nvfp4_custom(ecnt * 2048ULL, 512, ecnt, dn_dst,
        [shared_exps, ecnt](uint8_t* qs, uint16_t* ds, float* s2) {
            const int n_th = (ecnt >= 64) ? 8 : 4;
            std::vector<std::thread> workers;
            workers.reserve(size_t(n_th));
            for (int ti = 0; ti < n_th; ++ti) {
                workers.emplace_back([&, ti]() {
                    const size_t e0 = (ecnt * size_t(ti)) / size_t(n_th);
                    const size_t e1 = (ecnt * size_t(ti + 1)) / size_t(n_th);
                    for (size_t e = e0; e < e1; ++e) {
                        const auto& p = (*shared_exps)[e];
                        s2[e] = 0.5f * p.d_s2;
                        uint8_t*  dq = qs + e * 2048ULL * 256ULL;
                        uint16_t* dd = ds + e * 2048ULL * 16ULL;
                        for (size_t r = 0; r < 2048; ++r) {
                            pack_nvfp4_row_prmt(p.d_w + r * 256, p.d_s + r * 32, 512,
                                                dq + r * 256, dd + r * 16);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
        });
}

inline void st_add_q8_rows_mt(
    ArenaBuilder& ab,
    const StTensorView* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    MatQ8_0* target
) {
    const size_t nb32 = size_t(cols / 32);
    ab.add_q8_custom(n_rows, size_t(cols), target, [=](int8_t* qs, uint16_t* d) {
        std::thread workers[8];
        for (int tid = 0; tid < 8; ++tid) {
            workers[tid] = std::thread([&, tid]() {
                const size_t r0 = (n_rows * size_t(tid)) / 8;
                const size_t r1 = (n_rows * size_t(tid + 1)) / 8;
                std::string e;
                if (!unpack_st_rows_to_soa_q8_checked(t, start_row + r0, r1 - r0, cols,
                                                     qs + r0 * size_t(cols), d + r0 * nb32, e)) {
                    std::fprintf(stderr, "[silex] FATAL safetensors Q8 mt unpack: %s\n", e.c_str());
                    std::abort();
                }
            });
        }
        for (auto& w : workers) w.join();
    });
}

inline void st_add_q6k_rows_mt(
    ArenaBuilder& ab,
    const StTensorView* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    MatQ6_K_SOA* target
) {
    const size_t nb32 = size_t(cols / 32);
    ab.add_q6k_custom(n_rows, size_t(cols), target, [=](uint8_t* qs, uint2* qh, uint32_t* d2) {
        std::thread workers[8];
        for (int tid = 0; tid < 8; ++tid) {
            workers[tid] = std::thread([&, tid]() {
                const size_t r0 = (n_rows * size_t(tid)) / 8;
                const size_t r1 = (n_rows * size_t(tid + 1)) / 8;
                std::vector<float> row_f(static_cast<size_t>(cols));
                std::string e;
                for (size_t r = r0; r < r1; ++r) {
                    if (!unpack_st_rows_to_f32_checked(t, start_row + r, 1, cols, row_f.data(), e)) {
                        std::fprintf(stderr, "[silex] FATAL safetensors Q6_K mt unpack: %s\n", e.c_str());
                        std::abort();
                    }
                    quantize_f32_row_to_q6_k_soa_host(
                        row_f.data(), cols,
                        qs + r * size_t(cols / 2),
                        reinterpret_cast<uint32_t*>(qh + r * nb32),
                        d2 + r * nb32);
                }
            });
        }
        for (auto& w : workers) w.join();
    });
}

} // namespace q4
