#pragma once

#include "comm_pcie.cuh"
#include "gguf.hpp"
#include "kernels_q4_1_tc.cuh"
#include "kernels_q8.cuh"
#include "model_common.hpp"
#include "quant_nvfp4.cuh"
#include "quant_soa.cuh"
#include "safetensors.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace q4 {

static __global__ void k_vram_check_pattern_u64(
    const uint64_t* __restrict__ ptr,
    size_t n_u64,
    uint64_t expected,
    uint32_t* __restrict__ err_count
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t local_err = 0;
    for (size_t i = idx; i < n_u64; i += stride) {
        if (ptr[i] != expected) {
            local_err++;
            if (local_err >= 16) break;
        }
    }
    if (local_err) atomicAdd(err_count, local_err);
}

inline uint32_t test_vram_region_gpu(void* ptr, size_t nbytes, uint32_t* d_err) {
    const size_t n_u64 = nbytes / sizeof(uint64_t);
    const int blocks = 1024;
    const int threads = 256;
    uint32_t total = 0, h_err = 0;

    Q4_CUDA_CHECK(cudaMemset(ptr, 0x00, nbytes));
    Q4_CUDA_CHECK(cudaMemset(d_err, 0, sizeof(uint32_t)));
    k_vram_check_pattern_u64<<<blocks, threads>>>(
        reinterpret_cast<const uint64_t*>(ptr), n_u64, 0x0000000000000000ULL, d_err);
    Q4_CUDA_CHECK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    total += h_err;

    Q4_CUDA_CHECK(cudaMemset(ptr, 0xFF, nbytes));
    Q4_CUDA_CHECK(cudaMemset(d_err, 0, sizeof(uint32_t)));
    k_vram_check_pattern_u64<<<blocks, threads>>>(
        reinterpret_cast<const uint64_t*>(ptr), n_u64, 0xFFFFFFFFFFFFFFFFULL, d_err);
    Q4_CUDA_CHECK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    total += h_err;
    return total;
}

// Fast GPU-side bad-VRAM slab quarantine (~60 ms at 900 GB/s).
// Returns total clean VRAM bytes discovered. Set SILEX_VRAM_GUARD=0 to skip on shared GPUs.
inline size_t quarantine_bad_vram(int dev_id, std::vector<void*>& quarantined) {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id));
    size_t free_b = 0, total_b = 0;
    Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (!vram_guard_enabled()) return free_b;
    constexpr size_t kSlabBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr size_t kReserveBytes = 512ULL * 1024ULL * 1024ULL;
    if (free_b <= kReserveBytes + kSlabBytes) return free_b;

    uint32_t* d_err = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&d_err, sizeof(uint32_t)));

    const size_t n_slabs = (free_b - kReserveBytes) / kSlabBytes;
    std::vector<void*> clean;
    clean.reserve(n_slabs);

    for (size_t i = 0; i < n_slabs; ++i) {
        void* p = nullptr;
        if (cudaMalloc(&p, kSlabBytes) != cudaSuccess) break;
        if (test_vram_region_gpu(p, kSlabBytes, d_err) > 0) {
            quarantined.push_back(p);
        } else {
            clean.push_back(p);
        }
    }
    for (void* p : clean) {
        Q4_CUDA_CHECK(cudaFree(p));
    }
    Q4_CUDA_CHECK(cudaFree(d_err));

    const size_t clean_bytes = clean.size() * kSlabBytes;
    if (!quarantined.empty()) {
        std::printf("[silex] GPU%d VRAM guard: quarantined %zu bad 64 MiB slabs (%.2f GiB); %.2f GiB clean\n",
                    dev_id, quarantined.size(), (quarantined.size() * 64.0) / 1024.0, clean_bytes / 1073741824.0);
    }
    return clean_bytes;
}

inline void unpack_gguf_rows_to_soa_q8_fatal(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    std::string err;
    if (!unpack_gguf_rows_to_soa_q8_checked(t, start_row, n_rows, cols, dst_qs, dst_d, err)) {
        std::fprintf(stderr, "[silex] FATAL weight unpack error: %s\n", err.c_str());
        std::abort();
    }
}

inline void prefault_host_mmap_mt(const void* data, size_t nbytes, int n_threads = 4) {
    if (!data || nbytes == 0) return;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(data);
    std::vector<uint64_t> partials(static_cast<size_t>(n_threads), 0);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int ti = 0; ti < n_threads; ++ti) {
        workers.emplace_back([&, ti]() {
            uint64_t acc = 0;
            const size_t lo = (nbytes * size_t(ti)) / size_t(n_threads);
            const size_t hi = (nbytes * size_t(ti + 1)) / size_t(n_threads);
            for (size_t off = lo; off < hi; off += 4096) acc += bytes[off];
            partials[static_cast<size_t>(ti)] = acc;
        });
    }
    for (auto& w : workers) w.join();
    uint64_t total_acc = 0;
    for (uint64_t p : partials) total_acc += p;
    volatile uint64_t sink = total_acc;
    (void)sink;
}

// Unified GPU VRAM weight arena builder shared by 2-GPU Qwen4Model and 1-GPU Qwen4Model1GPU.
struct ArenaBuilder {
    struct RawEntry {
        const void* host_src;
        size_t nbytes;
        void** dst_ptr;
        size_t offset;
        std::vector<uint8_t> owned_buf;
    };
    struct Q8SoaEntry {
        size_t rows;
        size_t cols;
        size_t qs_offset;
        size_t d_offset;
        MatQ8_0* target;
        std::function<void(int8_t* qs_dst, uint16_t* d_dst)> fill_fn;
    };
    struct Iq4SoaEntry {
        size_t rows;
        size_t cols;
        size_t qs_offset;
        size_t dl_offset;
        MatIQ4_XS_SOA* target;
        std::function<void(uint8_t* qs_dst, uint16_t* dl_dst)> fill_fn;
    };
    struct Q4kSoaEntry {
        size_t rows;
        size_t cols;
        size_t qs_offset;
        size_t dm_offset;
        MatQ4_K_SOA* target;
        std::function<void(uint8_t* qs_dst, uint32_t* dm_dst)> fill_fn;
    };
    struct Q6kSoaEntry {
        size_t rows;
        size_t cols;
        size_t qs_offset;
        size_t qh_offset;
        size_t d2_offset;
        MatQ6_K_SOA* target;
        std::function<void(uint8_t* qs_dst, uint2* qh_dst, uint32_t* d2_dst)> fill_fn;
    };
    struct Q41MmaEntry {
        size_t rows;
        size_t cols;
        size_t pair_offset;
        size_t dm_offset;
        MatQ4_1_MMA* target;
        std::function<void(float* f32_dst)> fill_f32_fn;
    };
    struct Nvfp4SoaEntry {
        size_t rows;
        size_t cols;
        size_t n_s2;
        size_t qs_offset;
        size_t ds_offset;
        size_t s2_offset;
        MatNVFP4_SOA* target;
        std::function<void(uint8_t* qs_dst, uint16_t* ds_dst, float* s2_dst)> fill_fn;
    };

    std::vector<RawEntry>      raw_entries;
    std::vector<Q8SoaEntry>    q8_entries;
    std::vector<Iq4SoaEntry>   iq4_entries;
    std::vector<Q4kSoaEntry>   q4k_entries;
    std::vector<Q6kSoaEntry>   q6k_entries;
    std::vector<Q41MmaEntry>   q41_entries;
    std::vector<Nvfp4SoaEntry> nvfp4_entries;
    size_t total = 0;

    static size_t align256(size_t x) { return (x + 255ULL) & ~size_t(255); }

    template <typename T>
    void add_raw(const void* src, size_t nbytes, const T** target) {
        size_t off = align256(total);
        raw_entries.push_back({src, nbytes, reinterpret_cast<void**>(const_cast<T**>(target)), off, {}});
        total = off + nbytes;
    }

    template <typename T>
    void add_owned(std::vector<uint8_t>&& buf, const T** target) {
        size_t nbytes = buf.size();
        size_t off = align256(total);
        raw_entries.push_back({nullptr, nbytes, reinterpret_cast<void**>(const_cast<T**>(target)), off, std::move(buf)});
        total = off + nbytes;
    }

    void add_q8_custom(size_t rows, size_t cols, MatQ8_0* target,
                       std::function<void(int8_t* qs_dst, uint16_t* d_dst)> fill_fn) {
        size_t qs_bytes = rows * cols;
        size_t d_bytes  = rows * (cols / 32) * sizeof(uint16_t);
        size_t qs_off = align256(total); total = qs_off + qs_bytes;
        size_t d_off  = align256(total); total = d_off  + d_bytes;
        q8_entries.push_back({rows, cols, qs_off, d_off, target, std::move(fill_fn)});
    }

    void add_q8_tensor(const GgufTensor* t, size_t start_row, size_t rows, size_t cols, MatQ8_0* target) {
        add_q8_custom(rows, cols, target, [=](int8_t* qs, uint16_t* d) {
            unpack_gguf_rows_to_soa_q8_fatal(t, start_row, rows, int(cols), qs, d);
        });
    }

    void add_q8_contiguous(const BlockQ8_0* src, size_t rows, size_t cols, MatQ8_0* target) {
        const size_t n_blocks = rows * (cols / 32);
        add_q8_custom(rows, cols, target, [=](int8_t* qs, uint16_t* d) {
            unpack_q8_0_blocks_to_soa(src, n_blocks, qs, d);
        });
    }

    void add_iq4_custom(size_t rows, size_t cols, MatIQ4_XS_SOA* target,
                        std::function<void(uint8_t* qs_dst, uint16_t* dl_dst)> fill_fn) {
        size_t qs_bytes = rows * (cols / 2);
        size_t dl_bytes = rows * (cols / 32) * sizeof(uint16_t);
        size_t qs_off = align256(total); total = qs_off + qs_bytes;
        size_t dl_off = align256(total); total = dl_off + dl_bytes;
        iq4_entries.push_back({rows, cols, qs_off, dl_off, target, std::move(fill_fn)});
    }

    void add_q4k_custom(size_t rows, size_t cols, MatQ4_K_SOA* target,
                        std::function<void(uint8_t* qs_dst, uint32_t* dm_dst)> fill_fn) {
        size_t qs_bytes = rows * (cols / 2);
        size_t dm_bytes = rows * (cols / 32) * sizeof(uint32_t);
        size_t qs_off = align256(total); total = qs_off + qs_bytes;
        size_t dm_off = align256(total); total = dm_off + dm_bytes;
        q4k_entries.push_back({rows, cols, qs_off, dm_off, target, std::move(fill_fn)});
    }

    void add_q6k_custom(size_t rows, size_t cols, MatQ6_K_SOA* target,
                        std::function<void(uint8_t* qs_dst, uint2* qh_dst, uint32_t* d2_dst)> fill_fn) {
        size_t qs_bytes = rows * (cols / 2);
        size_t qh_bytes = rows * (cols / 32) * sizeof(uint2);
        size_t d2_bytes = rows * (cols / 32) * sizeof(uint32_t);
        size_t qs_off = align256(total); total = qs_off + qs_bytes;
        size_t qh_off = align256(total); total = qh_off + qh_bytes;
        size_t d2_off = align256(total); total = d2_off + d2_bytes;
        q6k_entries.push_back({rows, cols, qs_off, qh_off, d2_off, target, std::move(fill_fn)});
    }

    void add_q41_custom(size_t rows, size_t cols, MatQ4_1_MMA* target,
                        std::function<void(float* f32_dst)> fill_f32_fn) {
        const size_t pair_bytes = (rows / 16) * (cols / 64) * 32 * sizeof(uint4);
        const size_t dm_bytes   = (rows / 16) * (cols / 32) * 16 * sizeof(half2);
        const size_t p_off = align256(total); total = p_off + pair_bytes;
        const size_t d_off = align256(total); total = d_off + dm_bytes;
        q41_entries.push_back({rows, cols, p_off, d_off, target, std::move(fill_f32_fn)});
    }

    void add_q41_tensor(const GgufTensor* t, size_t start_row, size_t rows, size_t cols, MatQ4_1_MMA* target) {
        add_q41_custom(rows, cols, target, [=](float* dst_f32) {
            dequant_gguf_rows_to_f32_fatal(t, start_row, rows, int(cols), dst_f32);
        });
    }

    void add_nvfp4_custom(size_t rows, size_t cols, size_t n_s2, MatNVFP4_SOA* target,
                          std::function<void(uint8_t* qs_dst, uint16_t* ds_dst, float* s2_dst)> fill_fn) {
        const size_t qs_bytes = rows * (cols / 2);
        const size_t ds_bytes = rows * (cols / 32) * sizeof(uint16_t);
        const size_t s2_bytes = n_s2 * sizeof(float);
        const size_t qs_off = align256(total); total = qs_off + qs_bytes;
        const size_t ds_off = align256(total); total = ds_off + ds_bytes;
        const size_t s2_off = align256(total); total = s2_off + s2_bytes;
        nvfp4_entries.push_back({rows, cols, n_s2, qs_off, ds_off, s2_off, target, std::move(fill_fn)});
    }

    void add_st_q8_tensor(const StTensorView* t, size_t start_row, size_t rows, size_t cols,
                          MatQ8_0* target, float fp8_scale = 1.0f) {
        add_q8_custom(rows, cols, target, [=](int8_t* qs, uint16_t* d) {
            std::string e;
            if (!unpack_st_rows_to_soa_q8_checked(t, start_row, rows, int(cols), qs, d, e, fp8_scale)) {
                std::fprintf(stderr, "[silex] FATAL safetensors Q8 unpack: %s\n", e.c_str());
                std::abort();
            }
        });
    }

    void add_hc_up_transposed_st(const StTensorView* t_up, MatQ8_0* dst_q8, float fp8_scale = 1.0f) {
        add_q8_custom(8192, 256, dst_q8, [t_up, fp8_scale](int8_t* qs, uint16_t* d) {
            std::vector<int8_t>   tmp_q(8192 * 256);
            std::vector<uint16_t> tmp_d(8192 * 8);
            std::string e;
            if (!unpack_st_rows_to_soa_q8_checked(t_up, 0, 8192, 256, tmp_q.data(), tmp_d.data(), e, fp8_scale)) {
                std::fprintf(stderr, "[silex] FATAL safetensors HC_up unpack: %s\n", e.c_str());
                std::abort();
            }
            for (int dim = 0; dim < 2048; ++dim) {
                for (int c = 0; c < 4; ++c) {
                    const size_t sr = size_t(c) * 2048 + dim;
                    const size_t dr = size_t(dim) * 4 + c;
                    std::memcpy(qs + dr * 256, tmp_q.data() + sr * 256, 256);
                    std::memcpy(d  + dr * 8,   tmp_d.data() + sr * 8,   8 * sizeof(uint16_t));
                }
            }
        });
    }

    // Shared Hyper-Connections Up transposed packer [4, 2048, 256] -> [2048, 4, 256]
    // (supports native MatQ6_K_SOA when enabled, or MatQ8_0 DP4A default).
    bool add_hc_up_transposed(
        const GgufTensor* t_up,
        bool use_q6k_hc,
        MatQ8_0* dst_q8,
        MatQ6_K_SOA* dst_q6k,
        std::string& err
    ) {
        if (use_q6k_hc && t_up->type == GgmlType::Q6_K) {
            if (!check_gguf_q6k_rows(t_up, 0, 8192, 256, err)) return false;
            add_q6k_custom(8192, 256, dst_q6k, [t_up](uint8_t* qs, uint2* qh, uint32_t* d2) {
                const BlockQ6_K* src = reinterpret_cast<const BlockQ6_K*>(t_up->data);
                for (int dim = 0; dim < 2048; ++dim) {
                    for (int c = 0; c < 4; ++c) {
                        const size_t sr = size_t(c) * 2048 + dim;
                        const size_t dr = size_t(dim) * 4 + c;
                        pack_q6_k_row_soa(src + sr, 256, qs + dr * 128, qh + dr * 8, d2 + dr * 8);
                    }
                }
            });
        } else {
            add_q8_custom(8192, 256, dst_q8, [t_up](int8_t* qs, uint16_t* d) {
                std::vector<int8_t>   tmp_q(8192 * 256);
                std::vector<uint16_t> tmp_d(8192 * 8);
                unpack_gguf_rows_to_soa_q8_fatal(t_up, 0, 8192, 256, tmp_q.data(), tmp_d.data());
                for (int dim = 0; dim < 2048; ++dim) {
                    for (int c = 0; c < 4; ++c) {
                        const size_t sr = size_t(c) * 2048 + dim;
                        const size_t dr = size_t(dim) * 4 + c;
                        std::memcpy(qs + dr * 256, tmp_q.data() + sr * 256, 256);
                        std::memcpy(d  + dr * 8,   tmp_d.data() + sr * 8,   8 * sizeof(uint16_t));
                    }
                }
            });
        }
        return true;
    }

    // Shared 8-thread native Q6_K row-range packer (used by lm_head on both 1-GPU and 2-GPU).
    bool add_q6k_rows_mt(
        const GgufTensor* t,
        size_t start_row,
        size_t n_rows,
        int cols,
        MatQ6_K_SOA* target,
        std::string& err
    ) {
        if (!check_gguf_q6k_rows(t, start_row, n_rows, cols, err)) return false;
        const size_t bpr  = size_t(cols) / 256;
        const size_t nb32 = size_t(cols) / 32;
        add_q6k_custom(n_rows, size_t(cols), target, [=](uint8_t* qs, uint2* qh, uint32_t* d2) {
            const BlockQ6_K* src = reinterpret_cast<const BlockQ6_K*>(t->data) + start_row * bpr;
            std::thread workers[8];
            for (int tid = 0; tid < 8; ++tid) {
                workers[tid] = std::thread([&, tid]() {
                    const size_t r0 = (n_rows * size_t(tid)) / 8;
                    const size_t r1 = (n_rows * size_t(tid + 1)) / 8;
                    for (size_t i = r0; i < r1; ++i) {
                        pack_q6_k_row_soa(src + i * bpr, cols,
                                          qs + i * (size_t(cols) / 2),
                                          qh + i * nb32,
                                          d2 + i * nb32);
                    }
                });
            }
            for (auto& w : workers) w.join();
        });
        return true;
    }

    // Upload everything into a single verified VRAM arena (quarantine_bad_vram should run before!).
    bool upload(int dev_id, uint8_t** arena_out, size_t* bytes_out, std::string& err) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id));
        uint8_t* base = nullptr;
        cudaError_t alloc_err = cudaMalloc(&base, total);
        if (alloc_err != cudaSuccess) {
            err = "GPU" + std::to_string(dev_id) + " cudaMalloc(" + std::to_string(total) +
                  " B) failed: " + cudaGetErrorString(alloc_err);
            return false;
        }

        if (vram_guard_enabled()) {
            uint32_t* d_err = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_err, sizeof(uint32_t)));
            uint32_t arena_errs = test_vram_region_gpu(base, total, d_err);
            Q4_CUDA_CHECK(cudaFree(d_err));
            if (arena_errs > 0) {
                if (!allow_unverified_vram()) {
                    cudaFree(base);
                    err = "GPU" + std::to_string(dev_id) + " arena reported " + std::to_string(arena_errs) +
                          " VRAM bit errors after quarantine (refusing to serve corrupted weights; "
                          "set SILEX_ALLOW_UNVERIFIED_VRAM=1 to override)";
                    return false;
                }
                std::fprintf(stderr, "[silex] WARNING: GPU%d arena reported %u bit errors after quarantine "
                                     "(continuing because SILEX_ALLOW_UNVERIFIED_VRAM=1)\n",
                             dev_id, arena_errs);
            }
        }

        for (const auto& e : raw_entries) {
            const void* src = e.owned_buf.empty() ? e.host_src : e.owned_buf.data();
            Q4_CUDA_CHECK(cudaMemcpy(base + e.offset, src, e.nbytes, cudaMemcpyHostToDevice));
            *e.dst_ptr = base + e.offset;
        }

        std::vector<int8_t>   tmp_qs;
        std::vector<uint16_t> tmp_d;
        for (const auto& e : q8_entries) {
            const size_t qs_bytes = e.rows * e.cols;
            const size_t d_elems  = e.rows * (e.cols / 32);
            if (tmp_qs.size() < qs_bytes) tmp_qs.resize(qs_bytes);
            if (tmp_d.size() < d_elems) tmp_d.resize(d_elems);
            e.fill_fn(tmp_qs.data(), tmp_d.data());
            Q4_CUDA_CHECK(cudaMemcpy(base + e.qs_offset, tmp_qs.data(), qs_bytes, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.d_offset, tmp_d.data(), d_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            e.target->qs = reinterpret_cast<const int8_t*>(base + e.qs_offset);
            e.target->d  = reinterpret_cast<const half*>(base + e.d_offset);
        }

        std::vector<uint8_t>  tmp_q4;
        std::vector<uint16_t> tmp_dl;
        for (const auto& e : iq4_entries) {
            const size_t qs_bytes = e.rows * (e.cols / 2);
            const size_t dl_elems = e.rows * (e.cols / 32);
            if (tmp_q4.size() < qs_bytes) tmp_q4.resize(qs_bytes);
            if (tmp_dl.size() < dl_elems) tmp_dl.resize(dl_elems);
            e.fill_fn(tmp_q4.data(), tmp_dl.data());
            Q4_CUDA_CHECK(cudaMemcpy(base + e.qs_offset, tmp_q4.data(), qs_bytes, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.dl_offset, tmp_dl.data(), dl_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            e.target->qs   = reinterpret_cast<const uint8_t*>(base + e.qs_offset);
            e.target->dl   = reinterpret_cast<const half*>(base + e.dl_offset);
            e.target->rows = int(e.rows);
            e.target->cols = int(e.cols);
        }

        std::vector<uint32_t> tmp_dm;
        for (const auto& e : q4k_entries) {
            const size_t qs_bytes = e.rows * (e.cols / 2);
            const size_t dm_elems = e.rows * (e.cols / 32);
            if (tmp_q4.size() < qs_bytes) tmp_q4.resize(qs_bytes);
            if (tmp_dm.size() < dm_elems) tmp_dm.resize(dm_elems);
            e.fill_fn(tmp_q4.data(), tmp_dm.data());
            Q4_CUDA_CHECK(cudaMemcpy(base + e.qs_offset, tmp_q4.data(), qs_bytes, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.dm_offset, tmp_dm.data(), dm_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
            e.target->qs   = reinterpret_cast<const uint8_t*>(base + e.qs_offset);
            e.target->dm   = reinterpret_cast<const half2*>(base + e.dm_offset);
            e.target->rows = int(e.rows);
            e.target->cols = int(e.cols);
        }

        std::vector<uint2> tmp_q6h;
        for (const auto& e : q6k_entries) {
            const size_t qs_bytes = e.rows * (e.cols / 2);
            const size_t nb_elems = e.rows * (e.cols / 32);
            if (tmp_q4.size()  < qs_bytes) tmp_q4.resize(qs_bytes);
            if (tmp_q6h.size() < nb_elems) tmp_q6h.resize(nb_elems);
            if (tmp_dm.size()  < nb_elems) tmp_dm.resize(nb_elems);
            e.fill_fn(tmp_q4.data(), tmp_q6h.data(), tmp_dm.data());
            Q4_CUDA_CHECK(cudaMemcpy(base + e.qs_offset, tmp_q4.data(),  qs_bytes, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.qh_offset, tmp_q6h.data(), nb_elems * sizeof(uint2), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.d2_offset, tmp_dm.data(),  nb_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
            e.target->qs   = reinterpret_cast<const uint8_t*>(base + e.qs_offset);
            e.target->qh   = reinterpret_cast<const uint2*>(base + e.qh_offset);
            e.target->d2   = reinterpret_cast<const half2*>(base + e.d2_offset);
            e.target->rows = int(e.rows);
            e.target->cols = int(e.cols);
        }

        std::vector<float> tmp_s2;
        for (const auto& e : nvfp4_entries) {
            const size_t qs_bytes = e.rows * (e.cols / 2);
            const size_t ds_elems = e.rows * (e.cols / 32);
            if (tmp_q4.size() < qs_bytes) tmp_q4.resize(qs_bytes);
            if (tmp_dl.size() < ds_elems) tmp_dl.resize(ds_elems);
            if (tmp_s2.size() < e.n_s2)   tmp_s2.resize(e.n_s2);
            e.fill_fn(tmp_q4.data(), tmp_dl.data(), tmp_s2.data());
            Q4_CUDA_CHECK(cudaMemcpy(base + e.qs_offset, tmp_q4.data(), qs_bytes, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.ds_offset, tmp_dl.data(), ds_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(base + e.s2_offset, tmp_s2.data(), e.n_s2 * sizeof(float), cudaMemcpyHostToDevice));
            e.target->qs   = reinterpret_cast<const uint8_t*>(base + e.qs_offset);
            e.target->ds   = reinterpret_cast<const uint16_t*>(base + e.ds_offset);
            e.target->s2   = reinterpret_cast<const float*>(base + e.s2_offset);
            e.target->rows = int(e.rows);
            e.target->cols = int(e.cols);
        }

        if (!q41_entries.empty()) {
            // GPU-accelerated MSE-optimal Q4_1 MMA quantization in 16 MiB chunks (< 0.15s total vs ~35s CPU!)
            constexpr size_t kScratchFloats = 4ULL * 1024 * 1024; // 16 MiB
            float* d_tmp_f32 = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_tmp_f32, kScratchFloats * sizeof(float)));
            std::vector<float> tmp_f32;
            for (const auto& e : q41_entries) {
                const size_t f32_n = e.rows * e.cols;
                if (tmp_f32.size() < f32_n) tmp_f32.resize(f32_n);
                e.fill_f32_fn(tmp_f32.data());
                e.target->w_pair = reinterpret_cast<uint4*>(base + e.pair_offset);
                e.target->dm     = reinterpret_cast<half2*>(base + e.dm_offset);
                e.target->rows   = int(e.rows);
                e.target->cols   = int(e.cols);
                const size_t max_chunk_rows = std::max(size_t(16), (kScratchFloats / e.cols) & ~size_t(15));
                for (size_t r0 = 0; r0 < e.rows; r0 += max_chunk_rows) {
                    const size_t rc = std::min(max_chunk_rows, e.rows - r0);
                    Q4_CUDA_CHECK(cudaMemcpy(d_tmp_f32, tmp_f32.data() + r0 * e.cols,
                                             rc * e.cols * sizeof(float), cudaMemcpyHostToDevice));
                    k_convert_f32_to_q4_1_mma_mse<<<dim3(int(rc / 16), int(e.cols / 64)), 32>>>(
                        d_tmp_f32, *e.target, int(rc), int(e.cols), int(r0 / 16));
                }
            }
            Q4_CUDA_CHECK(cudaDeviceSynchronize());
            Q4_CUDA_CHECK(cudaFree(d_tmp_f32));
        }

        *arena_out = base;
        *bytes_out = total;
        return true;
    }
};

} // namespace q4
