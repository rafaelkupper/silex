#include "model.hpp"
#include "comm_pcie.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sys/mman.h>
#include <thread>

namespace q4 {

namespace {

inline float f16_bits_to_f32_host(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline void dequant_q8_0_row(const BlockQ8_0* row, int n_blocks, float* dst) {
    for (int b = 0; b < n_blocks; ++b) {
        float d = f16_bits_to_f32_host(row[b].d_bits);
        const int8_t* qs = row[b].qs;
        float* o = dst + b * 32;
        for (int i = 0; i < 32; ++i) o[i] = d * float(qs[i]);
    }
}

inline uint16_t f32_to_f16_bits_host(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline void quantize_tensor_to_soa(const GgufTensor* t, size_t rows, size_t cols, int8_t* qs, uint16_t* d) {
    const size_t n_blocks = rows * (cols / 32);
    if (t->type == GgmlType::Q8_0) {
        const BlockQ8_0* src = reinterpret_cast<const BlockQ8_0*>(t->data);
        for (size_t b = 0; b < n_blocks; ++b) {
            d[b] = src[b].d_bits;
            std::memcpy(qs + b * 32, src[b].qs, 32);
        }
        return;
    }
    auto read_f = [&](size_t idx) -> float {
        if (t->type == GgmlType::BF16) {
            uint16_t b = reinterpret_cast<const uint16_t*>(t->data)[idx];
            uint32_t u = uint32_t(b) << 16;
            float f; std::memcpy(&f, &u, 4);
            return f;
        } else if (t->type == GgmlType::F16) {
            return f16_bits_to_f32_host(reinterpret_cast<const uint16_t*>(t->data)[idx]);
        } else {
            return reinterpret_cast<const float*>(t->data)[idx];
        }
    };
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = read_f(blk * 32 + i);
            amax = std::max(amax, std::fabs(vals[i]));
        }
        float scale = amax * (1.0f / 127.0f);
        float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        d[blk] = f32_to_f16_bits_host(scale);
        for (int i = 0; i < 32; ++i) {
            int q = int(std::lrintf(vals[i] * inv));
            qs[blk * 32 + i] = int8_t(std::clamp(q, -127, 127));
        }
    }
}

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

static uint32_t test_vram_region_gpu(void* ptr, size_t nbytes, uint32_t* d_err) {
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
// Returns total clean VRAM bytes discovered.
static size_t quarantine_bad_vram(int dev_id, std::vector<void*>& quarantined) {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id));
    size_t free_b = 0, total_b = 0;
    Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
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

inline void unpack_q8_0_blocks_to_soa(
    const BlockQ8_0* src,
    size_t n_blocks,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    for (size_t b = 0; b < n_blocks; ++b) {
        dst_d[b] = src[b].d_bits;
        std::memcpy(dst_qs + b * 32, src[b].qs, 32);
    }
}

// Universal row converter: handles Q8_0 (zero-copy fast path), Q4_K, Q5_K, Q6_K, IQ4_XS, F32, BF16 -> SOA Q8_0!
inline void unpack_gguf_rows_to_soa_q8(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    const size_t nb32 = size_t(cols / 32);
    if (t->type == GgmlType::Q8_0) {
        const BlockQ8_0* src = reinterpret_cast<const BlockQ8_0*>(t->data) + start_row * nb32;
        unpack_q8_0_blocks_to_soa(src, n_rows * nb32, dst_qs, dst_d);
        return;
    }
    std::vector<float> row_f(cols);
    const size_t nb256 = size_t(cols / 256);
    for (size_t r = 0; r < n_rows; ++r) {
        const size_t gr = start_row + r;
        switch (t->type) {
            case GgmlType::F32:
                std::memcpy(row_f.data(), reinterpret_cast<const float*>(t->data) + gr * cols, cols * sizeof(float));
                break;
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
                std::memset(row_f.data(), 0, cols * sizeof(float));
                break;
        }
        for (size_t b = 0; b < nb32; ++b) {
            const float* x = row_f.data() + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            float scale = amax * (1.0f / 127.0f);
            float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_d[r * nb32 + b] = f32_to_f16_bits_host(scale);
            int8_t* q = dst_qs + r * cols + b * 32;
            for (int i = 0; i < 32; ++i) {
                int v = int(std::lrintf(x[i] * inv));
                q[i] = int8_t(std::clamp(v, -127, 127));
            }
        }
    }
}

struct ArenaBuilder {
    struct RawEntry {
        const void* host_src;
        size_t nbytes;
        void** dst_ptr;
        size_t offset;
        std::vector<uint8_t> owned_buf; // non-empty when host-transformed (e.g., TP-sliced F32)
    };
    struct Q8SoaEntry {
        size_t rows;
        size_t cols; // multiple of 32
        size_t qs_offset;
        size_t d_offset;
        MatQ8_0* target;
        std::function<void(int8_t* qs_dst, uint16_t* d_dst)> fill_fn;
    };
    struct Iq4SoaEntry {
        size_t rows;
        size_t cols; // multiple of 256
        size_t qs_offset;
        size_t dl_offset;
        MatIQ4_XS_SOA* target;
        std::function<void(uint8_t* qs_dst, uint16_t* dl_dst)> fill_fn;
    };
    struct Q4kSoaEntry {
        size_t rows;
        size_t cols; // multiple of 256
        size_t qs_offset;
        size_t dm_offset;
        MatQ4_K_SOA* target;
        std::function<void(uint8_t* qs_dst, uint32_t* dm_dst)> fill_fn;
    };

    std::vector<RawEntry> raw_entries;
    std::vector<Q8SoaEntry> q8_entries;
    std::vector<Iq4SoaEntry> iq4_entries;
    std::vector<Q4kSoaEntry> q4k_entries;
    size_t total = 0;

    static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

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
        size_t qs_off = align256(total);
        total = qs_off + qs_bytes;
        size_t d_off = align256(total);
        total = d_off + d_bytes;
        q8_entries.push_back({rows, cols, qs_off, d_off, target, std::move(fill_fn)});
    }

    void add_q8_tensor(const GgufTensor* t, size_t start_row, size_t rows, size_t cols, MatQ8_0* target) {
        add_q8_custom(rows, cols, target, [=](int8_t* qs, uint16_t* d) {
            unpack_gguf_rows_to_soa_q8(t, start_row, rows, int(cols), qs, d);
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
        size_t qs_off = align256(total);
        total = qs_off + qs_bytes;
        size_t dl_off = align256(total);
        total = dl_off + dl_bytes;
        iq4_entries.push_back({rows, cols, qs_off, dl_off, target, std::move(fill_fn)});
    }

    void add_q4k_custom(size_t rows, size_t cols, MatQ4_K_SOA* target,
                        std::function<void(uint8_t* qs_dst, uint32_t* dm_dst)> fill_fn) {
        size_t qs_bytes = rows * (cols / 2);
        size_t dm_bytes = rows * (cols / 32) * sizeof(uint32_t);
        size_t qs_off = align256(total);
        total = qs_off + qs_bytes;
        size_t dm_off = align256(total);
        total = dm_off + dm_bytes;
        q4k_entries.push_back({rows, cols, qs_off, dm_off, target, std::move(fill_fn)});
    }

    // Upload everything into a single clean VRAM arena (quarantine_bad_vram already ran before!).
    bool upload(int dev_id, uint8_t** arena_out, size_t* bytes_out) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id));
        uint8_t* base = nullptr;
        Q4_CUDA_CHECK(cudaMalloc(&base, total));

        uint32_t* d_err = nullptr;
        Q4_CUDA_CHECK(cudaMalloc(&d_err, sizeof(uint32_t)));
        uint32_t arena_errs = test_vram_region_gpu(base, total, d_err);
        Q4_CUDA_CHECK(cudaFree(d_err));
        if (arena_errs > 0) {
            std::fprintf(stderr, "[silex] WARNING: GPU%d arena reported %u bit errors after quarantine!\n",
                         dev_id, arena_errs);
        }

        for (const auto& e : raw_entries) {
            const void* src = e.owned_buf.empty() ? e.host_src : e.owned_buf.data();
            Q4_CUDA_CHECK(cudaMemcpy(base + e.offset, src, e.nbytes, cudaMemcpyHostToDevice));
            *e.dst_ptr = base + e.offset;
        }

        // Reusable host staging buffers for SOA repacking
        std::vector<int8_t> tmp_qs;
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

        *arena_out = base;
        *bytes_out = total;
        return true;
    }
};

} // namespace

bool Qwen4Model::load(const std::string& trunk_path,
                      const std::string& ple_path,
                      const std::string& cvec_path,
                      float cvec_alpha,
                      std::string& err,
                      int exp_gpu0) {
    auto t0 = std::chrono::steady_clock::now();
    if (!trunk_gguf.open(trunk_path, err)) return false;
    if (!ple_gguf.open(ple_path, err)) return false;

    has_cvec = false;
    cvec_scale = cvec_alpha;
    if (!cvec_path.empty()) {
        if (!cvec_gguf.open(cvec_path, err)) return false;
        has_cvec = true;
    }

    auto req = [&](const GgufFile& gf, const std::string& name) -> const GgufTensor* {
        const GgufTensor* t = gf.find(name);
        if (!t) err = "missing tensor: " + name;
        return t;
    };

    const GgufTensor* t_embd = req(trunk_gguf, "token_embd.weight");
    const GgufTensor* t_ple  = req(ple_gguf, "per_layer_token_embd.weight");
    const GgufTensor* t_out  = req(trunk_gguf, "output.weight");
    const GgufTensor* t_oh_n = req(trunk_gguf, "output_hc_norm.weight");
    const GgufTensor* t_oh_d = req(trunk_gguf, "output_hc_down.weight");
    const GgufTensor* t_oh_u = req(trunk_gguf, "output_hc_up.weight");
    if (!t_embd || !t_ple || !t_out || !t_oh_n || !t_oh_d || !t_oh_u) return false;
    if (t_ple->type != GgmlType::Q8_0) {
        err = "per_layer_token_embd.weight must be Q8_0 (pass the Q8_0 PLE shard, e.g. Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf)";
        return false;
    }

    h_token_embd     = reinterpret_cast<const BlockQ8_0*>(t_embd->data);
    h_token_embd_raw = t_embd->data;
    token_embd_type  = t_embd->type;
    h_ple_table      = reinterpret_cast<const BlockQ8_0*>(t_ple->data);

    // Auto-detect native 4-bit MoE (UD-IQ4_XS: IQ4_XS gate/up + Q4_K down) vs Q8_0!
    {
        const GgufTensor* t0_g = req(trunk_gguf, "blk.0.ffn_gate_exps.weight");
        const GgufTensor* t0_d = req(trunk_gguf, "blk.0.ffn_down_exps.weight");
        if (!t0_g || !t0_d) return false;
        is_q4_moe = (t0_g->type == GgmlType::IQ4_XS && t0_d->type == GgmlType::Q4_K);
    }

    // Advise OS kernel to asynchronously prefault host-resident token_embd & PLE table into RAM
    // (eliminates 2.56 ms/tok NVMe page faults during diverse-token decode!)
    ::madvise(const_cast<uint8_t*>(t_embd->data), t_embd->nbytes, MADV_WILLNEED);
    ::madvise(const_cast<uint8_t*>(t_ple->data),  t_ple->nbytes,  MADV_WILLNEED);

    // Step 1: Probe & quarantine bad physical VRAM slabs on both GPUs in parallel!
    {
        std::thread q0([&] { gpu[0].clean_vram_bytes = quarantine_bad_vram(0, gpu[0].quarantined_slabs); });
        std::thread q1([&] { gpu[1].clean_vram_bytes = quarantine_bad_vram(1, gpu[1].quarantined_slabs); });
        q0.join();
        q1.join();
    }

    // Step 2: Determine EP=2 expert split (for Q4 MoE, 128/128 fits cleanly on BOTH GPUs even @ 256K!)
    int n_exp0 = 128;
    if (!is_q4_moe) {
        if (exp_gpu0 > 0 && exp_gpu0 < Qwen4Config::kExperts) {
            n_exp0 = exp_gpu0;
        } else {
            const double c0 = double(gpu[0].clean_vram_bytes);
            const double c1 = double(gpu[1].clean_vram_bytes);
            if (std::fabs(c0 - c1) > 512.0 * 1024.0 * 1024.0) {
                constexpr double kExpBytesAll40 = 40.0 * 3.0 * 512.0 * (2048.0 / 32.0) * 34.0;
                double ideal = 128.0 + (c0 - c1) / (2.0 * kExpBytesAll40);
                n_exp0 = int(std::round(ideal / 4.0) * 4.0);
                n_exp0 = std::clamp(n_exp0, 96, 160);
            }
        }
    }
    const int n_exp1 = Qwen4Config::kExperts - n_exp0;

    // Step 3: Build per-GPU arenas (TP=2 GDN/QSA/LM-Head + Asymmetric EP=2 MoE + Fused/SOA Q8_0!)
    ArenaBuilder ab[2];
    for (int r = 0; r < 2; ++r) {
        gpu[r].dev_id = r;
        gpu[r].exp_base = (r == 0) ? 0 : n_exp0;
        gpu[r].exp_count = (r == 0) ? n_exp0 : n_exp1;
        gpu[r].lm_rows = Qwen4Config::kVocab / 2;
        gpu[r].lm_row_offset = r * gpu[r].lm_rows;

        // Output HC mixer (replicated)
        ab[r].add_raw(t_oh_n->data, t_oh_n->nbytes, &gpu[r].out_hc_norm);
        ab[r].add_q8_tensor(t_oh_d, 0, 256, 8192, &gpu[r].out_hc_down);
        ab[r].add_q8_custom(8192, 256, &gpu[r].out_hc_up_t, [t_oh_u](int8_t* qs, uint16_t* d) {
            std::vector<int8_t>  tmp_q(8192ULL * 256);
            std::vector<uint16_t> tmp_d(8192ULL * 8);
            unpack_gguf_rows_to_soa_q8(t_oh_u, 0, 8192, 256, tmp_q.data(), tmp_d.data());
            for (int dim = 0; dim < 2048; ++dim) {
                for (int c = 0; c < 4; ++c) {
                    const size_t src_row = size_t(c) * 2048 + dim;
                    const size_t dst_row = size_t(dim) * 4 + c;
                    std::memcpy(qs + dst_row * 256, tmp_q.data() + src_row * 256, 256);
                    std::memcpy(d  + dst_row * 8,   tmp_d.data() + src_row * 8,   8 * sizeof(uint16_t));
                }
            }
        });

        // Sharded LM head (TP=2: 124,160 rows per GPU — supports Q8_0 or Q6_K!)
        ab[r].add_q8_tensor(t_out, size_t(gpu[r].lm_row_offset), size_t(gpu[r].lm_rows), 2048, &gpu[r].lm_head_local);

        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            auto& lw = gpu[r].layers[il];

            auto add_raw_t = [&](const std::string& suf, auto** dst) -> bool {
                const GgufTensor* t = req(trunk_gguf, p + suf);
                if (!t) return false;
                ab[r].add_raw(t->data, t->nbytes, dst);
                return true;
            };

            auto add_hc_pair = [&](const std::string& kind,
                                   const float** norm_dst,
                                   MatQ8_0* down_inj_dst,
                                   MatQ8_0* up_t_dst) -> bool {
                const GgufTensor* tn = req(trunk_gguf, p + "hc_" + kind + "_norm.weight");
                const GgufTensor* td = req(trunk_gguf, p + "hc_" + kind + "_down.weight");
                const GgufTensor* ti = req(trunk_gguf, p + "hc_" + kind + "_inject.weight");
                const GgufTensor* tu = req(trunk_gguf, p + "hc_" + kind + "_up.weight");
                if (!tn || !td || !ti || !tu) return false;

                ab[r].add_raw(tn->data, tn->nbytes, norm_dst);
                // Fused [256 + 4, 8192]
                ab[r].add_q8_custom(260, 8192, down_inj_dst,
                    [td, ti](int8_t* qs, uint16_t* d) {
                        unpack_gguf_rows_to_soa_q8(td, 0, 256, 8192, qs, d);
                        unpack_gguf_rows_to_soa_q8(ti, 0, 4,   8192, qs + 256ULL * 8192, d + 256ULL * 256);
                    });
                // Transposed [4, 2048, 256] -> [2048, 4, 256] (supports Q8_0 or Q6_K!)
                ab[r].add_q8_custom(8192, 256, up_t_dst,
                    [tu](int8_t* qs, uint16_t* d) {
                        std::vector<int8_t>  tmp_q(8192ULL * 256);
                        std::vector<uint16_t> tmp_d(8192ULL * 8);
                        unpack_gguf_rows_to_soa_q8(tu, 0, 8192, 256, tmp_q.data(), tmp_d.data());
                        for (int dim = 0; dim < 2048; ++dim) {
                            for (int c = 0; c < 4; ++c) {
                                const size_t src_row = size_t(c) * 2048 + dim;
                                const size_t dst_row = size_t(dim) * 4 + c;
                                std::memcpy(qs + dst_row * 256, tmp_q.data() + src_row * 256, 256);
                                std::memcpy(d  + dst_row * 8,   tmp_d.data() + src_row * 8,   8 * sizeof(uint16_t));
                            }
                        }
                    });
                return true;
            };

            if (!add_hc_pair("attn", &lw.hc_attn_norm, &lw.hc_attn_down_inj, &lw.hc_attn_up_t)) return false;
            if (!add_hc_pair("ffn",  &lw.hc_ffn_norm,  &lw.hc_ffn_down_inj,  &lw.hc_ffn_up_t))  return false;

            if (!Qwen4Config::is_qsa(il)) {
                // Head-Parallel TP=2 GDN:
                // GPU r owns k_heads [r*8 .. r*8+7] and v_heads {[r*8..r*8+7], [16+r*8..16+r*8+7]}!
                const GgufTensor* t_qkv   = req(trunk_gguf, p + "attn_qkv.weight");
                const GgufTensor* t_gate  = req(trunk_gguf, p + "attn_gate.weight");
                const GgufTensor* t_alpha = req(trunk_gguf, p + "ssm_alpha.weight");
                const GgufTensor* t_beta  = req(trunk_gguf, p + "ssm_beta.weight");
                const GgufTensor* t_a     = req(trunk_gguf, p + "ssm_a");
                const GgufTensor* t_dt    = req(trunk_gguf, p + "ssm_dt.bias");
                const GgufTensor* t_conv  = req(trunk_gguf, p + "ssm_conv1d.weight");
                const GgufTensor* t_norm  = req(trunk_gguf, p + "ssm_norm.weight");
                const GgufTensor* t_sout  = req(trunk_gguf, p + "ssm_out.weight");
                if (!t_qkv || !t_gate || !t_alpha || !t_beta || !t_a || !t_dt || !t_conv || !t_norm || !t_sout) return false;

                // Fused gdn_in_proj [6176, 2048] (Q[1024] + K[1024] + V[2048] + Z[2048] + alpha[16] + beta[16])
                // Supports Q8_0 or Q5_K!
                ab[r].add_q8_custom(Qwen4Config::kGdnLocalInProj, 2048, &lw.gdn_in_proj,
                    [r, t_qkv, t_gate, t_alpha, t_beta](int8_t* qs, uint16_t* d) {
                        constexpr size_t B = 64;
                        size_t dst_row = 0;
                        auto copy_rows = [&](const GgufTensor* t, size_t start_row, size_t count) {
                            unpack_gguf_rows_to_soa_q8(t, start_row, count, 2048, qs + dst_row * 2048, d + dst_row * B);
                            dst_row += count;
                        };
                        copy_rows(t_qkv,  size_t(r) * 1024, 1024);
                        copy_rows(t_qkv,  2048 + size_t(r) * 1024, 1024);
                        copy_rows(t_qkv,  4096 + size_t(r) * 1024, 1024);
                        copy_rows(t_qkv,  4096 + 2048 + size_t(r) * 1024, 1024);
                        copy_rows(t_gate, size_t(r) * 1024, 1024);
                        copy_rows(t_gate, 2048 + size_t(r) * 1024, 1024);
                        copy_rows(t_alpha, size_t(r) * 8, 8);
                        copy_rows(t_alpha, 16 + size_t(r) * 8, 8);
                        copy_rows(t_beta,  size_t(r) * 8, 8);
                        copy_rows(t_beta,  16 + size_t(r) * 8, 8);
                    });

                // Slice ssm_a[32] and ssm_dt[32] -> 16 floats each
                auto slice_v16 = [&](const float* src, const float** dst) {
                    std::vector<uint8_t> buf(16 * sizeof(float));
                    float* out = reinterpret_cast<float*>(buf.data());
                    std::memcpy(out + 0, src + r * 8, 8 * sizeof(float));
                    std::memcpy(out + 8, src + 16 + r * 8, 8 * sizeof(float));
                    ab[r].add_owned(std::move(buf), dst);
                };
                slice_v16(reinterpret_cast<const float*>(t_a->data), &lw.ssm_a_local);
                slice_v16(reinterpret_cast<const float*>(t_dt->data), &lw.ssm_dt_local);

                // Slice ssm_conv1d [8192, 4] -> [4096, 4] matching local QKV channel order
                {
                    const float* sc = reinterpret_cast<const float*>(t_conv->data);
                    std::vector<uint8_t> buf(4096 * 4 * sizeof(float));
                    float* out = reinterpret_cast<float*>(buf.data());
                    std::memcpy(out + 0 * 4,    sc + (size_t(r) * 1024) * 4,                 1024 * 4 * sizeof(float));
                    std::memcpy(out + 1024 * 4, sc + (2048 + size_t(r) * 1024) * 4,          1024 * 4 * sizeof(float));
                    std::memcpy(out + 2048 * 4, sc + (4096 + size_t(r) * 1024) * 4,          1024 * 4 * sizeof(float));
                    std::memcpy(out + 3072 * 4, sc + (4096 + 2048 + size_t(r) * 1024) * 4,   1024 * 4 * sizeof(float));
                    ab[r].add_owned(std::move(buf), &lw.ssm_conv1d_local);
                }

                ab[r].add_raw(t_norm->data, t_norm->nbytes, &lw.ssm_norm);

                // Column-slice ssm_out [2048, 4096] -> [2048, 2048] (supports Q8_0 or Q5_K/Q6_K!)
                ab[r].add_q8_custom(2048, 2048, &lw.ssm_out_local,
                    [r, t_sout](int8_t* qs, uint16_t* d) {
                        std::vector<int8_t>  tmp_q(2048ULL * 4096);
                        std::vector<uint16_t> tmp_d(2048ULL * 128);
                        unpack_gguf_rows_to_soa_q8(t_sout, 0, 2048, 4096, tmp_q.data(), tmp_d.data());
                        for (size_t row = 0; row < 2048; ++row) {
                            const int8_t*   rq = tmp_q.data() + row * 4096;
                            const uint16_t* rd = tmp_d.data() + row * 128;
                            std::memcpy(qs + row * 2048 + 0,    rq + size_t(r) * 1024,        1024);
                            std::memcpy(qs + row * 2048 + 1024, rq + 2048 + size_t(r) * 1024, 1024);
                            std::memcpy(d  + row * 64 + 0,      rd + size_t(r) * 32,          32 * sizeof(uint16_t));
                            std::memcpy(d  + row * 64 + 32,     rd + 64 + size_t(r) * 32,     32 * sizeof(uint16_t));
                        }
                    });
            } else {
                // Head-Parallel TP=2 QSA:
                // GPU 0 owns Q heads 0..7 + KV head 0; GPU 1 owns Q heads 8..15 + KV head 1!
                const GgufTensor* t_q    = req(trunk_gguf, p + "attn_q.weight");
                const GgufTensor* t_k    = req(trunk_gguf, p + "attn_k.weight");
                const GgufTensor* t_v    = req(trunk_gguf, p + "attn_v.weight");
                const GgufTensor* t_qn   = req(trunk_gguf, p + "attn_q_norm.weight");
                const GgufTensor* t_kn   = req(trunk_gguf, p + "attn_k_norm.weight");
                const GgufTensor* t_aout = req(trunk_gguf, p + "attn_output.weight");
                if (!t_q || !t_k || !t_v || !t_qn || !t_kn || !t_aout) return false;

                // Fused qsa_qkv_proj [4608, 2048] (Q+gate[4096] + K[256] + V[256])
                ab[r].add_q8_custom(Qwen4Config::kQsaLocalQKV, 2048, &lw.qsa_qkv_proj,
                    [r, t_q, t_k, t_v](int8_t* qs, uint16_t* d) {
                        constexpr size_t B = 64;
                        unpack_gguf_rows_to_soa_q8(t_q, size_t(r) * 4096, 4096, 2048, qs + 0,           d + 0);
                        unpack_gguf_rows_to_soa_q8(t_k, size_t(r) * 256,  256,  2048, qs + 4096 * 2048, d + 4096 * B);
                        unpack_gguf_rows_to_soa_q8(t_v, size_t(r) * 256,  256,  2048, qs + 4352 * 2048, d + 4352 * B);
                    });

                ab[r].add_raw(t_qn->data, t_qn->nbytes, &lw.attn_q_norm);
                ab[r].add_raw(t_kn->data, t_kn->nbytes, &lw.attn_k_norm);

                // Column-slice attn_output [2048, 4096] -> [2048, 2048]
                ab[r].add_q8_custom(2048, 2048, &lw.attn_output_local,
                    [r, t_aout](int8_t* qs, uint16_t* d) {
                        std::vector<int8_t>  tmp_q(2048ULL * 4096);
                        std::vector<uint16_t> tmp_d(2048ULL * 128);
                        unpack_gguf_rows_to_soa_q8(t_aout, 0, 2048, 4096, tmp_q.data(), tmp_d.data());
                        for (size_t row = 0; row < 2048; ++row) {
                            std::memcpy(qs + row * 2048, tmp_q.data() + row * 4096 + size_t(r) * 2048, 2048);
                            std::memcpy(d  + row * 64,   tmp_d.data() + row * 128  + size_t(r) * 64,   64 * sizeof(uint16_t));
                        }
                    });

                // QSA Lightning Indexer (replicated, ~1.36 MiB/layer!)
                const GgufTensor* t_iq  = req(trunk_gguf, p + "indexer.q_proj.weight");
                const GgufTensor* t_ik  = req(trunk_gguf, p + "indexer.k_proj.weight");
                const GgufTensor* t_iqn = req(trunk_gguf, p + "indexer.q_norm.weight");
                const GgufTensor* t_ikn = req(trunk_gguf, p + "indexer.k_norm.weight");
                if (!t_iq || !t_ik || !t_iqn || !t_ikn) return false;
                ab[r].add_q8_custom(Qwen4Config::kQsaIdxQK, 2048, &lw.idx_qk_proj,
                    [t_iq, t_ik](int8_t* qs, uint16_t* d) {
                        quantize_tensor_to_soa(t_iq, 512, 2048, qs + 0,           d + 0);
                        quantize_tensor_to_soa(t_ik, 128, 2048, qs + 512ULL*2048, d + 512ULL*64);
                    });
                ab[r].add_raw(t_iqn->data, t_iqn->nbytes, &lw.idx_q_norm);
                ab[r].add_raw(t_ikn->data, t_ikn->nbytes, &lw.idx_k_norm);
            }

            if (il == Qwen4Config::kPleLayer) {
                const GgufTensor* t_pk = req(trunk_gguf, p + "ple_key.weight");
                const GgufTensor* t_pv = req(trunk_gguf, p + "ple_value.weight");
                if (!t_pk || !t_pv) return false;
                ab[r].add_q8_custom(10240, 2048, &lw.ple_key_val,
                    [t_pk, t_pv](int8_t* qs, uint16_t* d) {
                        unpack_gguf_rows_to_soa_q8(t_pk, 0, 8192, 2048, qs, d);
                        unpack_gguf_rows_to_soa_q8(t_pv, 0, 2048, 2048, qs + 8192ULL * 2048, d + 8192ULL * 64);
                    });
                if (!add_raw_t("ple_norm_key.weight", &lw.ple_norm_key)) return false;
                if (!add_raw_t("ple_norm_query.weight", &lw.ple_norm_query)) return false;
                if (!add_raw_t("ple_norm_conv.weight", &lw.ple_norm_conv)) return false;
                if (!add_raw_t("ple_conv1d.weight", &lw.ple_conv1d)) return false;
            }

            // MoE router + Shared expert (replicated; interleave gate & up rows [512, 2, 2048]!)
            if (!add_raw_t("ffn_gate_inp.weight", &lw.ffn_gate_inp)) return false;
            {
                const GgufTensor* t_gi = req(trunk_gguf, p + "ffn_gate_inp.weight");
                if (!t_gi) return false;
                ab[r].add_q8_tensor(t_gi, 0, 256, 2048, &lw.ffn_gate_inp_q8);
            }
            if (!add_raw_t("ffn_gate_inp_shexp.weight", &lw.ffn_gate_inp_shexp)) return false;
            {
                const GgufTensor* t_sg = req(trunk_gguf, p + "ffn_gate_shexp.weight");
                const GgufTensor* t_su = req(trunk_gguf, p + "ffn_up_shexp.weight");
                const GgufTensor* t_sd = req(trunk_gguf, p + "ffn_down_shexp.weight");
                if (!t_sg || !t_su || !t_sd) return false;
                ab[r].add_q8_custom(1024, 2048, &lw.ffn_gate_up_shexp,
                    [t_sg, t_su](int8_t* qs, uint16_t* d) {
                        std::vector<int8_t>  gq(512ULL * 2048), uq(512ULL * 2048);
                        std::vector<uint16_t> gd(512ULL * 64),  ud(512ULL * 64);
                        unpack_gguf_rows_to_soa_q8(t_sg, 0, 512, 2048, gq.data(), gd.data());
                        unpack_gguf_rows_to_soa_q8(t_su, 0, 512, 2048, uq.data(), ud.data());
                        for (size_t row = 0; row < 512; ++row) {
                            std::memcpy(qs + (row * 2 + 0) * 2048, gq.data() + row * 2048, 2048);
                            std::memcpy(d  + (row * 2 + 0) * 64,   gd.data() + row * 64,   64 * sizeof(uint16_t));
                            std::memcpy(qs + (row * 2 + 1) * 2048, uq.data() + row * 2048, 2048);
                            std::memcpy(d  + (row * 2 + 1) * 64,   ud.data() + row * 64,   64 * sizeof(uint16_t));
                        }
                    });
                ab[r].add_q8_tensor(t_sd, 0, 2048, 512, &lw.ffn_down_shexp);
            }

            // Asymmetric EP=2 Sharded Routed Experts ([exp_base, exp_base + exp_count))
            // Supports BOTH native 4-bit (IQ4_XS PRMT + Q4_K HW16) and Q8_0 SOA!
            {
                const GgufTensor* t_eg = req(trunk_gguf, p + "ffn_gate_exps.weight");
                const GgufTensor* t_eu = req(trunk_gguf, p + "ffn_up_exps.weight");
                const GgufTensor* t_ed = req(trunk_gguf, p + "ffn_down_exps.weight");
                if (!t_eg || !t_eu || !t_ed) return false;

                const size_t ebase = size_t(gpu[r].exp_base);
                const size_t ecnt  = size_t(gpu[r].exp_count);

                if (is_q4_moe) {
                    constexpr size_t gu_sb_per_exp = 512ULL * 8;  // [512, 2048/256] BlockIQ4_XS
                    constexpr size_t dn_sb_per_exp = 2048ULL * 2; // [2048, 512/256] BlockQ4_K
                    ab[r].add_iq4_custom(ecnt * 1024, 2048, &lw.ffn_gate_up_exps_iq4,
                        [sg = reinterpret_cast<const BlockIQ4_XS*>(t_eg->data) + ebase * gu_sb_per_exp,
                         su = reinterpret_cast<const BlockIQ4_XS*>(t_eu->data) + ebase * gu_sb_per_exp,
                         ecnt](uint8_t* qs, uint16_t* dl) {
                            for (size_t e = 0; e < ecnt; ++e) {
                                const BlockIQ4_XS* eg = sg + e * gu_sb_per_exp;
                                const BlockIQ4_XS* eu = su + e * gu_sb_per_exp;
                                uint8_t*  dq = qs + e * 1024ULL * 1024;
                                uint16_t* dd = dl + e * 1024ULL * 64;
                                for (size_t row = 0; row < 512; ++row) {
                                    pack_iq4_xs_row_prmt(eg + row * 8, 2048, dq + (row * 2 + 0) * 1024, dd + (row * 2 + 0) * 64);
                                    pack_iq4_xs_row_prmt(eu + row * 8, 2048, dq + (row * 2 + 1) * 1024, dd + (row * 2 + 1) * 64);
                                }
                            }
                        });
                    ab[r].add_q4k_custom(ecnt * 2048, 512, &lw.ffn_down_exps_q4k,
                        [sd = reinterpret_cast<const BlockQ4_K*>(t_ed->data) + ebase * dn_sb_per_exp,
                         ecnt](uint8_t* qs, uint32_t* dm) {
                            const size_t total_rows = ecnt * 2048ULL;
                            for (size_t row = 0; row < total_rows; ++row) {
                                pack_q4_k_row_hw16(sd + row * 2, 512, qs + row * 256, dm + row * 16);
                            }
                        });
                } else {
                    constexpr size_t gu_blocks_per_exp = 512ULL * 64; // [512, 2048]
                    constexpr size_t dn_blocks_per_exp = 2048ULL * 16; // [2048, 512]
                    ab[r].add_q8_custom(ecnt * 1024, 2048, &lw.ffn_gate_up_exps_local,
                        [sg = reinterpret_cast<const BlockQ8_0*>(t_eg->data) + ebase * gu_blocks_per_exp,
                         su = reinterpret_cast<const BlockQ8_0*>(t_eu->data) + ebase * gu_blocks_per_exp,
                         ecnt](int8_t* qs, uint16_t* d) {
                            for (size_t e = 0; e < ecnt; ++e) {
                                const BlockQ8_0* eg = sg + e * gu_blocks_per_exp;
                                const BlockQ8_0* eu = su + e * gu_blocks_per_exp;
                                int8_t*   dq = qs + e * 1024ULL * 2048;
                                uint16_t* dd = d  + e * 1024ULL * 64;
                                for (size_t row = 0; row < 512; ++row) {
                                    unpack_q8_0_blocks_to_soa(eg + row * 64, 64, dq + (row * 2 + 0) * 2048, dd + (row * 2 + 0) * 64);
                                    unpack_q8_0_blocks_to_soa(eu + row * 64, 64, dq + (row * 2 + 1) * 2048, dd + (row * 2 + 1) * 64);
                                }
                            }
                        });
                    ab[r].add_q8_contiguous(
                        reinterpret_cast<const BlockQ8_0*>(t_ed->data) + ebase * dn_blocks_per_exp,
                        ecnt * 2048, 512, &lw.ffn_down_exps_local);
                }
            }

            if (has_cvec && il >= 1 && il <= 39) {
                const GgufTensor* tc = cvec_gguf.find("direction." + std::to_string(il));
                if (tc) ab[r].add_raw(tc->data, tc->nbytes, &lw.cvec_dir);
            }
        }
    }

    // Step 4: Parallel SOA repack + upload to GPU 0 and GPU 1, overlapped with host PLE RAM prefault!
    // Prefaulting the 20.48 GiB PLE mmap in parallel with the 10s GPU upload adds ~0s startup latency
    // and eliminates 11+ ms/step NVMe page faults during speculative verify!
    std::atomic<uint64_t> prefault_sink{0};
    auto prefault_range = [&](const uint8_t* ptr, size_t nbytes, int tid, int nthreads) {
        size_t chunk = (nbytes + nthreads - 1) / nthreads;
        size_t start = size_t(tid) * chunk;
        size_t end   = std::min(nbytes, start + chunk);
        uint64_t acc = 0;
        for (size_t off = start; off < end; off += 4096) {
            acc += ptr[off];
        }
        prefault_sink.fetch_add(acc, std::memory_order_relaxed);
    };

    std::thread th0([&] { ab[0].upload(0, &gpu[0].vram_arena, &gpu[0].vram_bytes); });
    std::thread th1([&] { ab[1].upload(1, &gpu[1].vram_arena, &gpu[1].vram_bytes); });
    std::thread pf_emb([&] { prefault_range(t_embd->data, t_embd->nbytes, 0, 1); });
    std::thread pf_ple[4];
    for (int i = 0; i < 4; ++i) {
        pf_ple[i] = std::thread([&, i] { prefault_range(t_ple->data, t_ple->nbytes, i, 4); });
    }
    th0.join();
    th1.join();
    pf_emb.join();
    for (int i = 0; i < 4; ++i) pf_ple[i].join();
    (void)prefault_sink.load();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex] Loaded %s SOA TP=2/EP=2 (%d/%d experts) in %.2f s | "
                "GPU0=%.2f/%.2f GiB clean, GPU1=%.2f/%.2f GiB clean\n",
                is_q4_moe ? "UD-IQ4_XS" : "Q8_0",
                gpu[0].exp_count, gpu[1].exp_count, sec,
                gpu[0].vram_bytes / 1073741824.0, gpu[0].clean_vram_bytes / 1073741824.0,
                gpu[1].vram_bytes / 1073741824.0, gpu[1].clean_vram_bytes / 1073741824.0);
    return true;
}

void Qwen4Model::destroy() {
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(gpu[r].dev_id);
        if (gpu[r].vram_arena) {
            cudaFree(gpu[r].vram_arena);
            gpu[r].vram_arena = nullptr;
            gpu[r].vram_bytes = 0;
        }
        for (void* p : gpu[r].quarantined_slabs) cudaFree(p);
        gpu[r].quarantined_slabs.clear();
    }
    trunk_gguf.close();
    ple_gguf.close();
    cvec_gguf.close();
}

void Qwen4Model::lookup_token_embd(int32_t tok, float* out_f32) const {
    if (token_embd_type == GgmlType::Q8_0) {
        constexpr int n_blocks = Qwen4Config::kEmbd / 32; // 64
        dequant_q8_0_row(h_token_embd + size_t(tok) * n_blocks, n_blocks, out_f32);
    } else if (token_embd_type == GgmlType::Q5_K) {
        constexpr int nb256 = Qwen4Config::kEmbd / 256; // 8
        dequant_q5_k_row(reinterpret_cast<const BlockQ5_K*>(h_token_embd_raw) + size_t(tok) * nb256, out_f32, Qwen4Config::kEmbd);
    } else if (token_embd_type == GgmlType::Q6_K) {
        constexpr int nb256 = Qwen4Config::kEmbd / 256;
        dequant_q6_k_row(reinterpret_cast<const BlockQ6_K*>(h_token_embd_raw) + size_t(tok) * nb256, out_f32, Qwen4Config::kEmbd);
    } else if (token_embd_type == GgmlType::Q4_K) {
        constexpr int nb256 = Qwen4Config::kEmbd / 256;
        dequant_q4_k_row(reinterpret_cast<const BlockQ4_K*>(h_token_embd_raw) + size_t(tok) * nb256, out_f32, Qwen4Config::kEmbd);
    } else {
        std::memset(out_f32, 0, Qwen4Config::kEmbd * sizeof(float));
    }
}

void Qwen4Model::lookup_ple_embd(int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2, float* out_f32) const {
    constexpr int32_t eos = Qwen4Config::kPleEosId;
    int64_t ctx[3];
    ctx[0] = tok_cur;
    bool cut = (tok_prev1 < 0 || tok_prev1 == eos);
    ctx[1] = cut ? eos : tok_prev1;
    cut = cut || (tok_prev2 < 0 || tok_prev2 == eos);
    ctx[2] = cut ? eos : tok_prev2;

    constexpr int head_blocks = Qwen4Config::kPleHeadDim / 32; // 4 blocks = 128 elems
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = uint64_t(ctx[0]) * ple_mult[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= uint64_t(ctx[j]) * ple_mult[j];
        }
        const int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            const int h_i = base + g;
            const uint64_t row = (mixed % ple_head_vocab[h_i]) + ple_head_offset[h_i];
            dequant_q8_0_row(h_ple_table + row * head_blocks, head_blocks, out_f32 + h_i * Qwen4Config::kPleHeadDim);
        }
    }
}

} // namespace q4
