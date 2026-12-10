#include "loop_adapter.hpp"
#include "kernels_layers.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace q4 {

namespace {

inline float bf16_to_f32_h(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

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

// LoRA Stage 1: mid[T, R] = src[T, K] @ A[R, K]^T (FP16 A)
// Launch: grid = dim3(R, T), block = 256
static __global__ void k_lora_down_f16(
    const half*  __restrict__ A,   // [R, K]
    const float* __restrict__ src, // [T, K]
    float*       __restrict__ mid, // [T, R]
    int R,
    int K
) {
    const int r    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const half*  ar = A   + size_t(r) * K;
    const float* xs = src + size_t(t) * K;
    float acc = 0.0f;
    for (int i = tid; i < K; i += 256) {
        acc = fmaf(__half2float(__ldg(ar + i)), xs[i], acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += sm[i];
        mid[size_t(t) * R + r] = s;
    }
}

// LoRA Stage 2: dst[T, D] += scale * (mid[T, R] @ B[D, R]^T) (FP16 B)
// Launch: grid = dim3((D + 7) / 8, T), block = 256 (8 warps = 8 output rows)
static __global__ void k_lora_up_add_f16(
    const half*  __restrict__ B,   // [D, R]
    const float* __restrict__ mid, // [T, R]
    float*       __restrict__ dst, // [T, D]
    int D,
    int R,
    float scale
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    const int t    = blockIdx.y;
    if (row >= D) return;

    const half*  br = B   + size_t(row) * R;
    const float* ms = mid + size_t(t) * R;
    float acc = 0.0f;
    for (int r = lane; r < R; r += 32) {
        acc = fmaf(__half2float(__ldg(br + r)), ms[r], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) dst[size_t(t) * D + row] += scale * acc;
}

// Pass-2 HC residual mixer: res_hc[T, 4, 2048] += sigmoid(gate[4, 2048]) * (mix_b @ (mix_a @ rmsnorm(res_hc, norm)))
// Step 1: norm + mix_a -> mid[T, 56]
// Launch: grid = dim3(56, T), block = 256
static __global__ void k_loop_mixer_down(
    const float* __restrict__ res_hc, // [T, 8192]
    const half*  __restrict__ norm_w, // [8192]
    const half*  __restrict__ mix_a,  // [56, 8192]
    float*       __restrict__ mid     // [T, 56]
) {
    const int r    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* x = res_hc + size_t(t) * 8192;
    float ss = 0.0f;
    for (int i = tid; i < 8192; i += 256) { float v = x[i]; ss = fmaf(v, v, ss); }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / 8192.0f) + 1e-6f);
    }
    __syncthreads();
    float s = inv_rms;

    const half* ar = mix_a + size_t(r) * 8192;
    float acc = 0.0f;
    for (int i = tid; i < 8192; i += 256) {
        float xn = x[i] * s * (1.0f + __half2float(__ldg(norm_w + i)));
        acc = fmaf(__half2float(__ldg(ar + i)), xn, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        mid[size_t(t) * 56 + r] = tot;
    }
}

// Step 2: gated up projection into res_hc[T, 8192]
// Launch: grid = dim3(8192 / 8, T), block = 256
static __global__ void k_loop_mixer_up_add(
    const half*  __restrict__ mix_b,  // [8192, 56]
    const half*  __restrict__ gate_w, // [8192]
    const float* __restrict__ mid,    // [T, 56]
    float*       __restrict__ res_hc  // [T, 8192]
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    const int t    = blockIdx.y;
    const half*  br = mix_b + size_t(row) * 56;
    const float* ms = mid   + size_t(t) * 56;
    float acc = 0.0f;
    for (int r = lane; r < 56; r += 32) {
        acc = fmaf(__half2float(__ldg(br + r)), ms[r], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float g = __half2float(gate_w[row]);
        float sg = tanhf(g);
        res_hc[size_t(t) * 8192 + row] += sg * acc;
    }
}

} // namespace

bool LoopAdapter::load(const std::string& path, int n_gpus, std::string& err) {
    if (n_gpus < 1 || n_gpus > 2) { err = "LoopAdapter supports 1 or 2 GPUs"; return false; }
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
    struct Item { const StTensor* st; const half** dst[2]; size_t off; size_t n_elems; };
    std::vector<Item> items;
    size_t total_bytes = 0;

    auto req_h = [&](const std::string& name, size_t exp_elems, const half** dst0, const half** dst1) -> bool {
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
        if (nbytes != exp_elems * 2) {
            err = "LoopAdapter tensor '" + name + "' size mismatch: got " + std::to_string(nbytes) +
                  ", expected " + std::to_string(exp_elems * 2);
            return false;
        }
        size_t off = align256(total_bytes);
        total_bytes = off + exp_elems * sizeof(half);
        items.push_back({&it->second, {dst0, dst1}, off, exp_elems});
        return true;
    };

    for (int i = 0; i < 16; ++i) {
        std::string ls = std::to_string(kCoreStart + i);
        if (!req_h("core_lora.pass_1." + ls + ".attn_a.weight", kRankLora * 2048ULL, &gpu_[0].core_p1_attn[i].a, &gpu_[1].core_p1_attn[i].a)) { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_1." + ls + ".attn_b.weight", 2048ULL * kRankLora, &gpu_[0].core_p1_attn[i].b, &gpu_[1].core_p1_attn[i].b)) { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_1." + ls + ".mlp_a.weight",  kRankLora * 2048ULL, &gpu_[0].core_p1_mlp[i].a,  &gpu_[1].core_p1_mlp[i].a))  { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_1." + ls + ".mlp_b.weight",  2048ULL * kRankLora, &gpu_[0].core_p1_mlp[i].b,  &gpu_[1].core_p1_mlp[i].b))  { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_2." + ls + ".attn_a.weight", kRankLora * 2048ULL, &gpu_[0].core_p2_attn[i].a, &gpu_[1].core_p2_attn[i].a)) { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_2." + ls + ".attn_b.weight", 2048ULL * kRankLora, &gpu_[0].core_p2_attn[i].b, &gpu_[1].core_p2_attn[i].b)) { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_2." + ls + ".mlp_a.weight",  kRankLora * 2048ULL, &gpu_[0].core_p2_mlp[i].a,  &gpu_[1].core_p2_mlp[i].a))  { unmap_and_close(); return false; }
        if (!req_h("core_lora.pass_2." + ls + ".mlp_b.weight",  2048ULL * kRankLora, &gpu_[0].core_p2_mlp[i].b,  &gpu_[1].core_p2_mlp[i].b))  { unmap_and_close(); return false; }
        if (!req_h("mixers." + ls + ".norm.weight",  8192ULL,           &gpu_[0].mixers[i].norm,  &gpu_[1].mixers[i].norm))  { unmap_and_close(); return false; }
        if (!req_h("mixers." + ls + ".mix_a.weight", kRankMix * 8192ULL,&gpu_[0].mixers[i].mix_a, &gpu_[1].mixers[i].mix_a)) { unmap_and_close(); return false; }
        if (!req_h("mixers." + ls + ".mix_b.weight", 8192ULL * kRankMix,&gpu_[0].mixers[i].mix_b, &gpu_[1].mixers[i].mix_b)) { unmap_and_close(); return false; }
        if (!req_h("mixers." + ls + ".gate.weight",  8192ULL,           &gpu_[0].mixers[i].gate,  &gpu_[1].mixers[i].gate))  { unmap_and_close(); return false; }
    }
    for (int i = 0; i < 12; ++i) {
        std::string ls = std::to_string(kCodaStart + i);
        if (!req_h("coda_lora.compact."   + ls + ".attn_a.weight", kRankLora * 2048ULL, &gpu_[0].coda_compact_attn[i].a, &gpu_[1].coda_compact_attn[i].a)) { unmap_and_close(); return false; }
        if (!req_h("coda_lora.compact."   + ls + ".attn_b.weight", 2048ULL * kRankLora, &gpu_[0].coda_compact_attn[i].b, &gpu_[1].coda_compact_attn[i].b)) { unmap_and_close(); return false; }
        if (!req_h("coda_lora.compact."   + ls + ".mlp_a.weight",  kRankLora * 2048ULL, &gpu_[0].coda_compact_mlp[i].a,  &gpu_[1].coda_compact_mlp[i].a))  { unmap_and_close(); return false; }
        if (!req_h("coda_lora.compact."   + ls + ".mlp_b.weight",  2048ULL * kRankLora, &gpu_[0].coda_compact_mlp[i].b,  &gpu_[1].coda_compact_mlp[i].b))  { unmap_and_close(); return false; }
        if (!req_h("coda_lora.universal." + ls + ".attn_a.weight", kRankLora * 2048ULL, &gpu_[0].coda_univ_attn[i].a,    &gpu_[1].coda_univ_attn[i].a))    { unmap_and_close(); return false; }
        if (!req_h("coda_lora.universal." + ls + ".attn_b.weight", 2048ULL * kRankLora, &gpu_[0].coda_univ_attn[i].b,    &gpu_[1].coda_univ_attn[i].b))    { unmap_and_close(); return false; }
        if (!req_h("coda_lora.universal." + ls + ".mlp_a.weight",  kRankLora * 2048ULL, &gpu_[0].coda_univ_mlp[i].a,     &gpu_[1].coda_univ_mlp[i].a))     { unmap_and_close(); return false; }
        if (!req_h("coda_lora.universal." + ls + ".mlp_b.weight",  2048ULL * kRankLora, &gpu_[0].coda_univ_mlp[i].b,     &gpu_[1].coda_univ_mlp[i].b))     { unmap_and_close(); return false; }
    }

    float omegas[12] = {};
    auto oit = tensors.find("meta.cd_omega");
    if (oit != tensors.end()) {
        if (oit->second.lo > oit->second.hi || oit->second.hi > data_size || (oit->second.hi - oit->second.lo) < 12 * 2) {
            unmap_and_close();
            err = "LoopAdapter meta.cd_omega out of bounds";
            return false;
        }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data + oit->second.lo);
        for (int i = 0; i < 12; ++i) omegas[i] = bf16_to_f32_h(src[i]);
    }

    // Convert BF16 -> FP16 in a single host staging buffer, then upload once per GPU!
    std::vector<uint8_t> host_arena(total_bytes, 0);
    for (const auto& it : items) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data + it.st->lo);
        half* dst = reinterpret_cast<half*>(host_arena.data() + it.off);
        for (size_t k = 0; k < it.n_elems; ++k) {
            dst[k] = __float2half(bf16_to_f32_h(src[k]));
        }
    }

    n_gpus_ = n_gpus;
    for (int r = 0; r < n_gpus_; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaMalloc(&gpu_[r].arena, total_bytes));
        gpu_[r].bytes = total_bytes;
        Q4_CUDA_CHECK(cudaMemcpy(gpu_[r].arena, host_arena.data(), total_bytes, cudaMemcpyHostToDevice));
        for (const auto& it : items) {
            *it.dst[r] = reinterpret_cast<const half*>(gpu_[r].arena + it.off);
        }
        std::memcpy(gpu_[r].cd_omega, omegas, sizeof(omegas));
        Q4_CUDA_CHECK(cudaMalloc(&gpu_[r].d_lora_mid, 256 * kRankLora * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&gpu_[r].d_mix_mid,  256 * kRankMix  * sizeof(float)));
    }

    ::munmap(p, sz);
    ::close(fd);
    loaded_ = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex] Loaded Looped T=2 adapter (%s) in %.2f s | %.1f MiB/GPU (loop_direct_t1=true)\n",
                path.c_str(), sec, total_bytes / 1048576.0);
    return true;
}

void LoopAdapter::destroy() {
    for (int r = 0; r < n_gpus_; ++r) {
        cudaSetDevice(r);
        if (gpu_[r].arena)      { cudaFree(gpu_[r].arena);      gpu_[r].arena = nullptr; }
        if (gpu_[r].d_lora_mid) { cudaFree(gpu_[r].d_lora_mid); gpu_[r].d_lora_mid = nullptr; }
        if (gpu_[r].d_mix_mid)  { cudaFree(gpu_[r].d_mix_mid);  gpu_[r].d_mix_mid = nullptr; }
    }
    loaded_ = false;
}

void LoopAdapter::apply_lora(int r, const float* src, float* dst, const LoRA2048GPU& lora,
                             int T, float scale, cudaStream_t stream) const {
    if (!loaded_ || !lora.a || !lora.b || scale == 0.0f) return;
    k_lora_down_f16<<<dim3(kRankLora, T), 256, 0, stream>>>(lora.a, src, gpu_[r].d_lora_mid, kRankLora, 2048);
    k_lora_up_add_f16<<<dim3(2048 / 8, T), 256, 0, stream>>>(lora.b, gpu_[r].d_lora_mid, dst, 2048, kRankLora, scale);
}

void LoopAdapter::apply_mixer(int r, float* res_hc, int il, int T, cudaStream_t stream) const {
    if (!loaded_ || il < kCoreStart || il > kCoreEnd) return;
    const auto& m = gpu_[r].mixers[il - kCoreStart];
    k_loop_mixer_down<<<dim3(kRankMix, T), 256, 0, stream>>>(res_hc, m.norm, m.mix_a, gpu_[r].d_mix_mid);
    k_loop_mixer_up_add<<<dim3(8192 / 8, T), 256, 0, stream>>>(m.mix_b, m.gate, gpu_[r].d_mix_mid, res_hc);
}

} // namespace q4
