#include "loop_adapter.hpp"
#include "kernels_layers.cuh"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace q4 {

namespace {

struct StTensor {
    std::string dtype;
    size_t lo = 0, hi = 0;
};

// Minimal zero-dependency safetensors JSON header parser
bool parse_safetensors_header(const std::string& hdr, std::unordered_map<std::string, StTensor>& out) {
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) pos++;
    };
    auto read_str = [&](std::string& s) -> bool {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '"') return false;
        pos++;
        s.clear();
        while (pos < hdr.size() && hdr[pos] != '"') {
            if (hdr[pos] == '\\' && pos + 1 < hdr.size()) pos++;
            s.push_back(hdr[pos++]);
        }
        if (pos >= hdr.size()) return false;
        pos++;
        return true;
    };

    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '{') return false;
    pos++;
    while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == '}') break;
        std::string key;
        if (!read_str(key)) return false;
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != ':') return false;
        pos++;
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        size_t depth = 1;
        size_t obj_start = pos++;
        while (pos < hdr.size() && depth > 0) {
            if (hdr[pos] == '"') {
                pos++;
                while (pos < hdr.size() && hdr[pos] != '"') {
                    if (hdr[pos] == '\\' && pos + 1 < hdr.size()) pos++;
                    pos++;
                }
                if (pos >= hdr.size()) return false;
            } else if (hdr[pos] == '{') depth++;
            else if (hdr[pos] == '}') depth--;
            pos++;
        }
        if (depth != 0) return false;
        size_t obj_end = pos;
        if (key != "__metadata__") {
            std::string sub = hdr.substr(obj_start, obj_end - obj_start);
            StTensor t;
            auto dt_p = sub.find("\"dtype\"");
            if (dt_p != std::string::npos) {
                auto q1 = sub.find('"', dt_p + 7);
                auto q2 = (q1 != std::string::npos) ? sub.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) t.dtype = sub.substr(q1 + 1, q2 - q1 - 1);
            }
            auto off_p = sub.find("\"data_offsets\"");
            if (off_p == std::string::npos) return false;
            auto lb = sub.find('[', off_p);
            auto cm = (lb != std::string::npos) ? sub.find(',', lb) : std::string::npos;
            auto rb = (cm != std::string::npos) ? sub.find(']', cm) : std::string::npos;
            if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
            try {
                t.lo = std::stoull(sub.substr(lb + 1, cm - lb - 1));
                t.hi = std::stoull(sub.substr(cm + 1, rb - cm - 1));
            } catch (const std::exception&) {
                return false;
            }
            if (t.hi < t.lo) return false;
            out[key] = t;
        }
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == ',') pos++;
    }
    return true;
}

__device__ __forceinline__ float load_bf16(const __nv_bfloat16* p) {
    return __bfloat162float(__ldg(p));
}

__device__ __forceinline__ float sum_warps(float value) {
    __shared__ float sums[8];
    value = warp_sum(value);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = value;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i) value += sums[i];
    }
    return value;
}

static __global__ void k_loop_norm_delta(const float* h, const float* previous,
                                        const __nv_bfloat16* norm, float* normed) {
    constexpr int width = 8192;
    const size_t base = size_t(blockIdx.x) * width;
    float squared = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float delta = previous[base + i] - h[base + i];
        squared = fmaf(delta, delta, squared);
    }
    squared = sum_warps(squared);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(squared * (1.0f / width) + 1e-6f);
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float delta = previous[base + i] - h[base + i];
        normed[base + i] = delta * inv_rms * (1.0f + load_bf16(norm + i));
    }
}

template <bool Silu>
static __global__ void k_loop_down(const __nv_bfloat16* weights, const float* input,
                                  float* mid, int rank, int width) {
    const int column = blockIdx.x;
    const int row = blockIdx.y;
    const __nv_bfloat16* w = weights + size_t(column) * width;
    const float* x = input + size_t(row) * width;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        acc = fmaf(load_bf16(w + i), x[i], acc);
    }
    acc = sum_warps(acc);
    if (threadIdx.x == 0) {
        if constexpr (Silu) acc /= 1.0f + expf(-acc);
        mid[size_t(row) * rank + column] = acc;
    }
}

template <bool Mixer>
static __global__ void k_loop_up_add(const __nv_bfloat16* weights, const float* mid, float* dst,
                                    int width, int rank, const __nv_bfloat16* gate,
                                    const uint8_t* coda_rows, float omega) {
    const int column = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* w = weights + size_t(column) * rank;
    const float* x = mid + size_t(row) * rank;
    float acc = 0.0f;
    for (int i = lane; i < rank; i += 32) {
        acc = fmaf(load_bf16(w + i), x[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float scale;
        if constexpr (Mixer) {
            scale = 1.0f / (1.0f + expf(-load_bf16(gate + column)));
        } else {
            scale = 0.25f * ((coda_rows && coda_rows[row]) ? omega : 1.0f);
        }
        dst[size_t(row) * width + column] += scale * acc;
    }
}

} // namespace

bool LoopAdapter::load(const std::string& path, int n_gpus, int max_rows, std::string& err) {
    if (n_gpus < 1 || n_gpus > 2) { err = "LoopAdapter supports 1 or 2 GPUs"; return false; }
    if (max_rows <= 0 || max_rows > 65535) { err = "LoopAdapter row capacity is invalid"; return false; }
    if (loaded_) { err = "LoopAdapter is already loaded"; return false; }
    auto t0 = std::chrono::steady_clock::now();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "LoopAdapter open failed: " + path; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) { ::close(fd); err = "fstat failed or safetensors file too small"; return false; }
    size_t sz = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); err = "mmap failed"; return false; }
    auto unmap_and_close = [&]() { ::munmap(p, sz); ::close(fd); };
    const uint8_t* base = static_cast<const uint8_t*>(p);

    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen > (16ULL << 20) || 8ULL + hlen > sz) {
        unmap_and_close();
        err = "corrupt safetensors header";
        return false;
    }
    std::string hdr(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
    const uint8_t* data = base + 8 + hlen;
    const size_t data_size = sz - 8 - static_cast<size_t>(hlen);

    std::unordered_map<std::string, StTensor> tensors;
    if (!parse_safetensors_header(hdr, tensors)) {
        unmap_and_close();
        err = "failed parsing safetensors JSON";
        return false;
    }

    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    struct Item { const StTensor* st; const __nv_bfloat16** dst[2]; size_t off; size_t n_elems; };
    std::vector<Item> items;
    size_t total_bytes = 0;

    auto require_weight = [&](const std::string& name, size_t exp_elems, const __nv_bfloat16** dst0, const __nv_bfloat16** dst1) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "LoopAdapter missing tensor: " + name; return false; }
        if (it->second.lo > it->second.hi || it->second.hi > data_size) {
            err = "LoopAdapter tensor out of bounds: " + name;
            return false;
        }
        if (it->second.dtype != "BF16") {
            err = "LoopAdapter tensor '" + name + "' expected BF16, got " + it->second.dtype;
            return false;
        }
        size_t nbytes = it->second.hi - it->second.lo;
        if (nbytes != exp_elems * sizeof(__nv_bfloat16)) {
            err = "LoopAdapter tensor '" + name + "' size mismatch: got " + std::to_string(nbytes) +
                  ", expected " + std::to_string(exp_elems * sizeof(__nv_bfloat16));
            return false;
        }
        size_t off = align256(total_bytes);
        total_bytes = off + exp_elems * sizeof(__nv_bfloat16);
        items.push_back({&it->second, {dst0, dst1}, off, exp_elems});
        return true;
    };

    for (int i = 0; i < 16; ++i) {
        std::string ls = std::to_string(kCoreStart + i);
        if (!require_weight("core_lora.pass_1." + ls + ".attn_a.weight", kRankLora * 2048ULL, &gpu_[0].core_p1_attn[i].a, &gpu_[1].core_p1_attn[i].a)) { unmap_and_close(); return false; }
        if (!require_weight("core_lora.pass_1." + ls + ".attn_b.weight", 2048ULL * kRankLora, &gpu_[0].core_p1_attn[i].b, &gpu_[1].core_p1_attn[i].b)) { unmap_and_close(); return false; }
        if (!require_weight("core_lora.pass_1." + ls + ".mlp_a.weight",  kRankLora * 2048ULL, &gpu_[0].core_p1_mlp[i].a,  &gpu_[1].core_p1_mlp[i].a))  { unmap_and_close(); return false; }
        if (!require_weight("core_lora.pass_1." + ls + ".mlp_b.weight",  2048ULL * kRankLora, &gpu_[0].core_p1_mlp[i].b,  &gpu_[1].core_p1_mlp[i].b))  { unmap_and_close(); return false; }
        if (!require_weight("mixers." + ls + ".norm.weight",  8192ULL,           &gpu_[0].mixers[i].norm,  &gpu_[1].mixers[i].norm))  { unmap_and_close(); return false; }
        if (!require_weight("mixers." + ls + ".mix_a.weight", kRankMix * 8192ULL,&gpu_[0].mixers[i].mix_a, &gpu_[1].mixers[i].mix_a)) { unmap_and_close(); return false; }
        if (!require_weight("mixers." + ls + ".mix_b.weight", 8192ULL * kRankMix,&gpu_[0].mixers[i].mix_b, &gpu_[1].mixers[i].mix_b)) { unmap_and_close(); return false; }
        if (!require_weight("mixers." + ls + ".gate.weight",  8192ULL,           &gpu_[0].mixers[i].gate,  &gpu_[1].mixers[i].gate))  { unmap_and_close(); return false; }
    }
    for (int i = 0; i < 12; ++i) {
        std::string ls = std::to_string(kCodaStart + i);
        if (!require_weight("coda_lora.universal." + ls + ".attn_a.weight", kRankLora * 2048ULL, &gpu_[0].coda_univ_attn[i].a,    &gpu_[1].coda_univ_attn[i].a))    { unmap_and_close(); return false; }
        if (!require_weight("coda_lora.universal." + ls + ".attn_b.weight", 2048ULL * kRankLora, &gpu_[0].coda_univ_attn[i].b,    &gpu_[1].coda_univ_attn[i].b))    { unmap_and_close(); return false; }
        if (!require_weight("coda_lora.universal." + ls + ".mlp_a.weight",  kRankLora * 2048ULL, &gpu_[0].coda_univ_mlp[i].a,     &gpu_[1].coda_univ_mlp[i].a))     { unmap_and_close(); return false; }
        if (!require_weight("coda_lora.universal." + ls + ".mlp_b.weight",  2048ULL * kRankLora, &gpu_[0].coda_univ_mlp[i].b,     &gpu_[1].coda_univ_mlp[i].b))     { unmap_and_close(); return false; }
    }

    float omegas[12];
    auto oit = tensors.find("meta.cd_omega");
    if (oit == tensors.end() || oit->second.dtype != "BF16" || oit->second.hi > data_size ||
        oit->second.hi - oit->second.lo < std::size(omegas) * sizeof(__nv_bfloat16)) {
        unmap_and_close();
        err = "LoopAdapter meta.cd_omega is missing or invalid";
        return false;
    }
    for (int i = 0; i < 12; ++i) {
        __nv_bfloat16 value;
        std::memcpy(&value, data + oit->second.lo + i * sizeof(value), sizeof(value));
        omegas[i] = std::min(1.0f, std::max(0.0f, __bfloat162float(value)));
    }

    std::vector<uint8_t> host_arena(total_bytes);
    for (const auto& it : items) {
        std::memcpy(host_arena.data() + it.off, data + it.st->lo, it.n_elems * sizeof(__nv_bfloat16));
    }
    unmap_and_close();

    n_gpus_ = n_gpus;
    for (int r = 0; r < n_gpus_; ++r) {
        auto& rank = gpu_[r];
        cudaError_t status = cudaSetDevice(r);
        if (status == cudaSuccess) status = cudaMalloc(&rank.arena, total_bytes);
        if (status == cudaSuccess) {
            status = cudaMemcpy(rank.arena, host_arena.data(), total_bytes, cudaMemcpyHostToDevice);
        }
        if (status == cudaSuccess) {
            status = cudaMalloc(&rank.d_mid, size_t(max_rows) * kRankLora * sizeof(float));
        }
        if (status != cudaSuccess) {
            err = std::string("LoopAdapter GPU allocation/upload: ") + cudaGetErrorString(status);
            destroy();
            return false;
        }
        for (const auto& it : items) {
            *it.dst[r] = reinterpret_cast<const __nv_bfloat16*>(rank.arena + it.off);
        }
        std::memcpy(rank.cd_omega, omegas, sizeof(omegas));
    }

    max_rows_ = max_rows;
    loaded_ = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex] Loaded Looped T=2 adapter (%s) in %.2f s | %.1f MiB/GPU (loop_direct_t1=true)\n",
                path.c_str(), sec, total_bytes / 1048576.0);
    return true;
}

void LoopAdapter::destroy() {
    for (int r = 0; r < n_gpus_; ++r) {
        auto& rank = gpu_[r];
        if (rank.arena || rank.d_mid) {
            cudaSetDevice(r);
            if (rank.arena) cudaFree(rank.arena);
            if (rank.d_mid) cudaFree(rank.d_mid);
        }
        rank = {};
    }
    n_gpus_ = 0;
    max_rows_ = 0;
    loaded_ = false;
}

void LoopAdapter::apply_lora(int r, Stage stage, Target target, int layer, const float* src, float* dst,
                             int rows, const uint8_t* coda_rows, cudaStream_t stream) const {
    if (!loaded_ || rows == 0 || stage == Stage::Stock) return;
    assert(r >= 0 && r < n_gpus_ && rows > 0 && rows <= max_rows_);
    const auto& rank = gpu_[r];
    const bool attn = target == Target::Attention;
    const LoRA2048GPU* weights;
    float omega = 1.0f;
    if (stage == Stage::Refinement) {
        assert(layer >= kCoreStart && layer <= kCoreEnd);
        weights = &(attn ? rank.core_p1_attn : rank.core_p1_mlp)[layer - kCoreStart];
        coda_rows = nullptr;
    } else {
        assert(layer >= kCodaStart && layer <= kCodaEnd);
        const int index = layer - kCodaStart;
        weights = &(attn ? rank.coda_univ_attn : rank.coda_univ_mlp)[index];
        omega = rank.cd_omega[index];
    }
    k_loop_down<false><<<dim3(kRankLora, rows), 256, 0, stream>>>(weights->a, src, rank.d_mid, kRankLora, 2048);
    k_loop_up_add<false><<<dim3(2048 / 8, rows), 256, 0, stream>>>(
        weights->b, rank.d_mid, dst, 2048, kRankLora, nullptr, coda_rows, omega);
}

void LoopAdapter::apply_mixer(int r, int layer, float* h, const float* previous, float* normed,
                              int rows, cudaStream_t stream) const {
    if (!loaded_ || rows == 0) return;
    assert(r >= 0 && r < n_gpus_ && rows > 0 && rows <= max_rows_);
    assert(layer >= kCoreStart && layer <= kCoreEnd);
    const auto& rank = gpu_[r];
    const auto& weights = rank.mixers[layer - kCoreStart];
    k_loop_norm_delta<<<rows, 256, 0, stream>>>(h, previous, weights.norm, normed);
    k_loop_down<true><<<dim3(kRankMix, rows), 256, 0, stream>>>(weights.mix_a, normed, rank.d_mid, kRankMix, 8192);
    k_loop_up_add<true><<<dim3(8192 / 8, rows), 256, 0, stream>>>(
        weights.mix_b, rank.d_mid, h, 8192, kRankMix, weights.gate, nullptr, 1.0f);
}

} // namespace q4
