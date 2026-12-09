#pragma once

#include "kernels_q8.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace q4 {

#define Q4_CUDA_CHECK(call)                                                      \
    do {                                                                         \
        cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(_e));                                \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

// Zero-copy host-pinned PHB AllReduce for 2 GPUs (no NVLink / no CUDA P2P).
// Both GPUs write their FP16 partial sums [count] into symmetric mapped host-pinned
// buffers, signal a release-acquire doorbell in pinned host RAM via __threadfence_system(),
// then read the peer buffer and accumulate directly into dst.
//
// Properties:
//  - Zero CPU involvement during the step (100% CUDA Graph capturable per GPU!)
//  - Double-buffered slots (kSlots = 4) prevent ABA hazards across back-to-back layers
//    without needing an extra trailing barrier.
//  - Split-phase API (push_async + wait_add) allows overlapping the PCIe transfer with
//    local GPU compute (e.g. moe_shared_exp) on compute_stream!
struct PhbAllReduce2 {
    static constexpr int kSlots = 128; // > 80 allreduces/step (40 attn + 40 MoE): zero slot reuse within a forward pass!
    static constexpr int kMaxElems = 256 * 2048; // up to T=256 prefill chunks x 2048 hidden (1 MB FP16/slot in host RAM)

    // Pinned host-mapped memory visible to both GPUs (NUMA 0 PHB)
    // Layout: buf[slot][gpu][elem]
    half* h_buf = nullptr;
    half* d_buf[2] = {nullptr, nullptr};

    // Monotonic sequence counters per GPU per slot (cache-line padded to avoid false sharing)
    struct alignas(128) FlagLine {
        uint32_t seq;
        uint32_t pad[31];
    };
    FlagLine* h_flags = nullptr;
    FlagLine* d_flags[2] = {nullptr, nullptr};

    // Device-side step counter per GPU (incremented inside kernel so CUDA Graphs work!)
    uint32_t* d_step[2] = {nullptr, nullptr};

    int dev_ids[2] = {0, 1};

    void init(int gpu0 = 0, int gpu1 = 1) {
        dev_ids[0] = gpu0;
        dev_ids[1] = gpu1;

        const size_t buf_bytes = size_t(kSlots) * 2 * kMaxElems * sizeof(half);
        const size_t flag_bytes = size_t(kSlots) * 2 * sizeof(FlagLine);

        Q4_CUDA_CHECK(cudaSetDevice(gpu0));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_buf, buf_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_flags, flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h_buf, 0, buf_bytes);
        std::memset(h_flags, 0, flag_bytes);

        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(dev_ids[r]));
            Q4_CUDA_CHECK(cudaHostGetDevicePointer(&d_buf[r], h_buf, 0));
            Q4_CUDA_CHECK(cudaHostGetDevicePointer(&d_flags[r], h_flags, 0));
            Q4_CUDA_CHECK(cudaMalloc(&d_step[r], sizeof(uint32_t)));
            Q4_CUDA_CHECK(cudaMemset(d_step[r], 0, sizeof(uint32_t)));
        }
    }

    void reset_steps() {
        const size_t flag_bytes = size_t(kSlots) * 2 * sizeof(FlagLine);
        std::memset(h_flags, 0, flag_bytes);
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(dev_ids[r]));
            Q4_CUDA_CHECK(cudaMemset(d_step[r], 0, sizeof(uint32_t)));
        }
    }

    void destroy() {
        for (int r = 0; r < 2; ++r) {
            if (d_step[r]) {
                cudaSetDevice(dev_ids[r]);
                cudaFree(d_step[r]);
                d_step[r] = nullptr;
            }
        }
        if (h_buf) { cudaFreeHost(h_buf); h_buf = nullptr; }
        if (h_flags) { cudaFreeHost(h_flags); h_flags = nullptr; }
    }
};

// System-scope atomic/release-acquire helpers (SM86 PTX)
__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

// Single-kernel zero-copy PHB AllReduce (all-in-one: push + spin-wait + reduce).
// Uses single cooperative CTA (256 threads) so __syncthreads() is exact and launch overhead is minimal.
// Vectorized 16-byte (8 x FP16) stores/loads saturate PCIe 3.0 posted write combining!
static __global__ void k_phb_allreduce_fused_fp16(
    const half* __restrict__ src,
    half* __restrict__ dst,
    half* __restrict__ mapped_buf,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int count_half // must be multiple of 8
) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    const int nvec = count_half >> 3; // 8 halfs = 16 bytes = uint4
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);
    const uint4* peer_stage = reinterpret_cast<const uint4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);

    // 1. Write local partial sum to mapped pinned RAM (coalesced 16B posted PCIe writes)
    for (int i = tid; i < nvec; i += nthreads) {
        my_stage[i] = src4[i];
    }
    __syncthreads();

    // 2. System fence + publish sequence number for peer, then spin-wait for peer
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {
            // brief nanosleep reduces PCIe read polling pressure on PHB root complex
            asm volatile("nanosleep.u32 64;");
        }
        *step_ptr = step;
    }
    __syncthreads();

    // 3. Read peer partial sum from pinned RAM + accumulate in FP32/FP16x2 -> dst
    for (int i = tid; i < nvec; i += nthreads) {
        uint4 a = src4[i];
        uint4 b = __ldcv(peer_stage + i);
        uint4 c;
        half2* ca = reinterpret_cast<half2*>(&a);
        half2* cb = reinterpret_cast<half2*>(&b);
        half2* cc = reinterpret_cast<half2*>(&c);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            cc[k] = __hadd2(ca[k], cb[k]);
        }
        dst4[i] = c;
    }
}

// Split-phase Part 1 (Push): fire on copy_stream right after routed MoE finishes,
// while compute_stream concurrently executes moe_shared_exp!
static __global__ void k_phb_push_fp16(
    const half* __restrict__ src,
    half* __restrict__ mapped_buf,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int count_half
) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);

    const int nvec = count_half >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* my_stage = reinterpret_cast<uint4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * PhbAllReduce2::kMaxElems);

    for (int i = tid; i < nvec; i += nthreads) {
        my_stage[i] = src4[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        *step_ptr = step;
    }
}

// Split-phase Part 2 (Wait + Fused Reduce + Shared-Expert Epilogue):
// Runs on compute_stream AFTER moe_shared_exp finishes, hiding PCIe RTT behind compute!
static __global__ void k_phb_wait_add_shared_fp16(
    const half* __restrict__ routed_local,
    const half* __restrict__ shared_out,
    half* __restrict__ dst,
    const half* __restrict__ mapped_buf,
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    int count_half
) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    if (tid == 0) {
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();

    const int nvec = count_half >> 3;
    const uint4* loc4 = reinterpret_cast<const uint4*>(routed_local);
    const uint4* peer4 = reinterpret_cast<const uint4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * PhbAllReduce2::kMaxElems);
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared_out);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);

    for (int i = tid; i < nvec; i += nthreads) {
        uint4 a = loc4[i];
        uint4 b = __ldcv(peer4 + i);
        uint4 s = sh4[i];
        uint4 c;
        half2* ca = reinterpret_cast<half2*>(&a);
        half2* cb = reinterpret_cast<half2*>(&b);
        half2* cs = reinterpret_cast<half2*>(&s);
        half2* cc = reinterpret_cast<half2*>(&c);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            cc[k] = __hadd2(__hadd2(ca[k], cb[k]), cs[k]);
        }
        dst4[i] = c;
    }
}

// Split-phase FP32 PHB Push (8 KB at T=1 — eliminates FP16 rounding across 40 layers!)
static __global__ void k_phb_push_f32(
    const float* __restrict__ src,
    float* __restrict__ mapped_buf,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    int count_f32
) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);

    const int nvec = count_f32 >> 2; // 4 floats = 16 bytes
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* my_stage = reinterpret_cast<float4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec; i += nthreads) {
        my_stage[i] = src4[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        *step_ptr = step;
    }
}

static __global__ void k_phb_wait_add_shared_f32(
    const float* __restrict__ routed_local,
    const float* __restrict__ shared_out,
    float* __restrict__ dst,
    const float* __restrict__ mapped_buf,
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    int count_f32
) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    if (tid == 0) {
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();

    const int nvec = count_f32 >> 2;
    const float4* loc4 = reinterpret_cast<const float4*>(routed_local);
    const float4* peer4 = reinterpret_cast<const float4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * (PhbAllReduce2::kMaxElems / 2));
    const float4* sh4 = reinterpret_cast<const float4*>(shared_out);
    float4* dst4 = reinterpret_cast<float4*>(dst);

    for (int i = tid; i < nvec; i += nthreads) {
        float4 a = loc4[i], b = __ldcv(peer4 + i), s = sh4[i];
        dst4[i] = make_float4(a.x + b.x + s.x, a.y + b.y + s.y, a.z + b.z + s.z, a.w + b.w + s.w);
    }
}

// Helper device function: compute 4-stream HC RMSNorm + Q8_1 quant inside a 256-thread CTA
// right after res_hc[4, 2048] has been updated (res_hc is already L1-hot in this SM!).
__device__ __forceinline__ void cta256_hc_rms_norm_quant(
    const float* __restrict__ res_hc,       // [4, 2048]
    const float* __restrict__ w_norm,       // [4, 2048]
    float*  __restrict__ hc_xn,             // [4, 2048]
    int8_t* __restrict__ hc_xn_qs,          // [8192]
    float*  __restrict__ hc_xn_d,           // [256]
    float ss0, float ss1, float ss2, float ss3,
    float eps
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    ss0 = warp_sum(ss0);
    ss1 = warp_sum(ss1);
    ss2 = warp_sum(ss2);
    ss3 = warp_sum(ss3);

    __shared__ float sm[4][8];
    if (lane == 0) {
        sm[0][wid] = ss0;
        sm[1][wid] = ss1;
        sm[2][wid] = ss2;
        sm[3][wid] = ss3;
    }
    __syncthreads();

    __shared__ float inv_rms[4];
    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[tid][w];
        inv_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    // 8 warps handle 64 blocks of 32 elems per stream (8 blocks/warp per stream)
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float s = inv_rms[c];
        const float* xc = res_hc + c * 2048;
        const float* wc = w_norm + c * 2048;
        float* oc = hc_xn + c * 2048;
        #pragma unroll
        for (int blk = wid; blk < 64; blk += 8) {
            int i = blk * 32 + lane;
            float y = xc[i] * s * wc[i];
            oc[i] = y;
            warp_quant_q8_1(y, hc_xn_qs + c * 2048 + blk * 32, hc_xn_d + c * 64 + blk, lane);
        }
    }
}

// Single-kernel FP32 PHB AllReduce + Fused HC Combine + Optional Next HC RMSNorm+Quant!
// Launch: <<<1, 256>>> on comp_s (count_f32 == 2048).
static __global__ void k_phb_allreduce_hc_combine_f32(
    const float* __restrict__ local_partial, // [2048]
    float* __restrict__ res_hc,              // [4, 2048]
    const float* __restrict__ hc_inject,     // [4]
    const float* __restrict__ next_hc_norm,  // [4, 2048] or nullptr
    float*  __restrict__ next_hc_xn,         // [4, 2048]
    int8_t* __restrict__ next_hc_xn_qs,      // [8192]
    float*  __restrict__ next_hc_xn_d,       // [256]
    float* __restrict__ mapped_buf,
    PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    uint32_t* __restrict__ step_ptr,
    int rank,
    float eps
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr + 1;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    constexpr int nvec = 2048 >> 2; // 512 float4s
    const float4* loc4 = reinterpret_cast<const float4*>(local_partial);
    float4* my_stage = reinterpret_cast<float4*>(
        mapped_buf + (size_t(slot) * 2 + rank) * (PhbAllReduce2::kMaxElems / 2));
    const float4* peer_stage = reinterpret_cast<const float4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * (PhbAllReduce2::kMaxElems / 2));

    for (int i = tid; i < nvec; i += 256) {
        my_stage[i] = loc4[i];
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&mapped_flags[slot * 2 + rank].seq, step);
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {
            asm volatile("nanosleep.u32 32;");
        }
        *step_ptr = step;
    }
    __syncthreads();

    float w0 = 2.0f / (1.0f + expf(-hc_inject[0] * 0.25f));
    float w1 = 2.0f / (1.0f + expf(-hc_inject[1] * 0.25f));
    float w2 = 2.0f / (1.0f + expf(-hc_inject[2] * 0.25f));
    float w3 = 2.0f / (1.0f + expf(-hc_inject[3] * 0.25f));

    float4* hc0 = reinterpret_cast<float4*>(res_hc + 0 * 2048);
    float4* hc1 = reinterpret_cast<float4*>(res_hc + 1 * 2048);
    float4* hc2 = reinterpret_cast<float4*>(res_hc + 2 * 2048);
    float4* hc3 = reinterpret_cast<float4*>(res_hc + 3 * 2048);

    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (int i = tid; i < nvec; i += 256) {
        float4 a = loc4[i];
        float4 b = __ldcv(peer_stage + i);
        float4 bo = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);

        float4 r0 = hc0[i];
        r0 = make_float4(fmaf(w0, bo.x, r0.x), fmaf(w0, bo.y, r0.y), fmaf(w0, bo.z, r0.z), fmaf(w0, bo.w, r0.w));
        hc0[i] = r0;
        ss0 += r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w;

        float4 r1 = hc1[i];
        r1 = make_float4(fmaf(w1, bo.x, r1.x), fmaf(w1, bo.y, r1.y), fmaf(w1, bo.z, r1.z), fmaf(w1, bo.w, r1.w));
        hc1[i] = r1;
        ss1 += r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;

        float4 r2 = hc2[i];
        r2 = make_float4(fmaf(w2, bo.x, r2.x), fmaf(w2, bo.y, r2.y), fmaf(w2, bo.z, r2.z), fmaf(w2, bo.w, r2.w));
        hc2[i] = r2;
        ss2 += r2.x*r2.x + r2.y*r2.y + r2.z*r2.z + r2.w*r2.w;

        float4 r3 = hc3[i];
        r3 = make_float4(fmaf(w3, bo.x, r3.x), fmaf(w3, bo.y, r3.y), fmaf(w3, bo.z, r3.z), fmaf(w3, bo.w, r3.w));
        hc3[i] = r3;
        ss3 += r3.x*r3.x + r3.y*r3.y + r3.z*r3.z + r3.w*r3.w;
    }

    if (next_hc_norm != nullptr) {
        __syncthreads();
        cta256_hc_rms_norm_quant(res_hc, next_hc_norm, next_hc_xn, next_hc_xn_qs, next_hc_xn_d,
                                 ss0, ss1, ss2, ss3, eps);
    }
}

// Split-phase Part 2 FP32 PHB Wait + Shared-Expert Add + Fused HC Combine + Optional Next HC RMSNorm+Quant!
// Launch: <<<1, 256>>> on comp_s after shexp finishes and ev_push completes.
static __global__ void k_phb_wait_add_shared_hc_combine_f32(
    const float* __restrict__ routed_local, // [2048]
    const float* __restrict__ shared_out,   // [2048]
    float* __restrict__ res_hc,             // [4, 2048]
    const float* __restrict__ hc_inject,    // [4]
    const float* __restrict__ next_hc_norm, // [4, 2048] or nullptr
    float*  __restrict__ next_hc_xn,        // [4, 2048]
    int8_t* __restrict__ next_hc_xn_qs,     // [8192]
    float*  __restrict__ next_hc_xn_d,      // [256]
    const float* __restrict__ mapped_buf,
    const PhbAllReduce2::FlagLine* __restrict__ mapped_flags,
    const uint32_t* __restrict__ step_ptr,
    int rank,
    float eps
) {
    const int tid = threadIdx.x;
    const uint32_t step = *step_ptr;
    const int slot = int(step % PhbAllReduce2::kSlots);
    const int peer = 1 - rank;

    if (tid == 0) {
        const uint32_t* peer_flag = &mapped_flags[slot * 2 + peer].seq;
        while (ld_acquire_sys_u32(peer_flag) < step) {
            asm volatile("nanosleep.u32 32;");
        }
    }
    __syncthreads();

    float w0 = 2.0f / (1.0f + expf(-hc_inject[0] * 0.25f));
    float w1 = 2.0f / (1.0f + expf(-hc_inject[1] * 0.25f));
    float w2 = 2.0f / (1.0f + expf(-hc_inject[2] * 0.25f));
    float w3 = 2.0f / (1.0f + expf(-hc_inject[3] * 0.25f));

    constexpr int nvec = 2048 >> 2;
    const float4* loc4 = reinterpret_cast<const float4*>(routed_local);
    const float4* peer4 = reinterpret_cast<const float4*>(
        mapped_buf + (size_t(slot) * 2 + peer) * (PhbAllReduce2::kMaxElems / 2));
    const float4* sh4 = reinterpret_cast<const float4*>(shared_out);

    float4* hc0 = reinterpret_cast<float4*>(res_hc + 0 * 2048);
    float4* hc1 = reinterpret_cast<float4*>(res_hc + 1 * 2048);
    float4* hc2 = reinterpret_cast<float4*>(res_hc + 2 * 2048);
    float4* hc3 = reinterpret_cast<float4*>(res_hc + 3 * 2048);

    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (int i = tid; i < nvec; i += 256) {
        float4 a = loc4[i], b = __ldcv(peer4 + i), s = sh4[i];
        float4 bo = make_float4(a.x + b.x + s.x, a.y + b.y + s.y, a.z + b.z + s.z, a.w + b.w + s.w);

        float4 r0 = hc0[i];
        r0 = make_float4(fmaf(w0, bo.x, r0.x), fmaf(w0, bo.y, r0.y), fmaf(w0, bo.z, r0.z), fmaf(w0, bo.w, r0.w));
        hc0[i] = r0;
        ss0 += r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w;

        float4 r1 = hc1[i];
        r1 = make_float4(fmaf(w1, bo.x, r1.x), fmaf(w1, bo.y, r1.y), fmaf(w1, bo.z, r1.z), fmaf(w1, bo.w, r1.w));
        hc1[i] = r1;
        ss1 += r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;

        float4 r2 = hc2[i];
        r2 = make_float4(fmaf(w2, bo.x, r2.x), fmaf(w2, bo.y, r2.y), fmaf(w2, bo.z, r2.z), fmaf(w2, bo.w, r2.w));
        hc2[i] = r2;
        ss2 += r2.x*r2.x + r2.y*r2.y + r2.z*r2.z + r2.w*r2.w;

        float4 r3 = hc3[i];
        r3 = make_float4(fmaf(w3, bo.x, r3.x), fmaf(w3, bo.y, r3.y), fmaf(w3, bo.z, r3.z), fmaf(w3, bo.w, r3.w));
        hc3[i] = r3;
        ss3 += r3.x*r3.x + r3.y*r3.y + r3.z*r3.z + r3.w*r3.w;
    }

    if (next_hc_norm != nullptr) {
        __syncthreads();
        cta256_hc_rms_norm_quant(res_hc, next_hc_norm, next_hc_xn, next_hc_xn_qs, next_hc_xn_d,
                                 ss0, ss1, ss2, ss3, eps);
    }
}

} // namespace q4
