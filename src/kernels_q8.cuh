#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

// Exact GGML Q8_0 block (disk/GGUF format): 2-byte FP16 scale + 32 int8 weights = 34 bytes / 32 elems
struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d_bits; // IEEE-754 half
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// GPU-resident 16-byte-aligned SOA Q8_0 weight matrix (exact same VRAM footprint: 32 + 2 = 34 B / 32 elems!)
struct MatQ8_0 {
    const int8_t* qs = nullptr; // [N, K], 256-byte aligned
    const half*   d  = nullptr; // [N, K / 32], 256-byte aligned
};

// GPU-resident 16-byte-aligned SOA Q8_1 activation vector
struct VecQ8_1 {
    int8_t* qs = nullptr; // [K], 256-byte aligned
    float*  d  = nullptr; // [K / 32], 256-byte aligned
};

__device__ __forceinline__ float half_bits_to_float(uint16_t bits) {
    half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_max_broadcast(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Quantize 32 FP32 values held by 1 warp (1 value per lane) -> 1 Q8_1 block!
__device__ __forceinline__ void warp_quant_q8_1(
    float val,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_d,
    int lane
) {
    float amax = warp_max_broadcast(fabsf(val));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = max(-127, min(127, q));
    out_qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) *out_d = d;
}

// Standalone FP32 -> Q8_1 quantizer: 4 warps/CTA (128 elems/CTA), grid = K / 128, block = 128
static __global__ void k_quant_f32_to_q8_1(
    const float* __restrict__ x,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_d,
    int K
) {
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int idx = blk * 32 + lane;
    if (idx < K) {
        warp_quant_q8_1(x[idx], out_qs + blk * 32, out_d + blk, lane);
    }
}

// L1-direct SM86 __dp4a SOA Q8_0 x Q8_1 dot product for 1 warp over 1 row of K elements (K % 512 == 0).
// Uses __ldcs (streaming evict-first) for weights and __ldg (L1 cached broadcast) for x -> zero smem copy!
template <int K>
__device__ __forceinline__ float q8_soa_row_dot_warp_ldg(
    const int8_t* __restrict__ w_qs_row,
    const half*   __restrict__ w_d_row,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    int lane
) {
    constexpr int n_blocks = K >> 5;
    const int b0 = lane >> 1;   // 0..15
    const int hb = lane & 1;    // 0 or 1
    const int4* w4 = reinterpret_cast<const int4*>(w_qs_row);
    const int4* x4 = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    #pragma unroll
    for (int b = b0; b < n_blocks; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        int4 xv = __ldg(x4 + vec_idx);
        int isum = __dp4a(wv.x, xv.x, 0);
        isum = __dp4a(wv.y, xv.y, isum);
        isum = __dp4a(wv.z, xv.z, isum);
        isum = __dp4a(wv.w, xv.w, isum);
        float scale = __half2float(__ldg(w_d_row + b)) * __ldg(x_d + b);
        acc = fmaf(scale, static_cast<float>(isum), acc);
    }
    return warp_sum(acc);
}

// General SM86 __dp4a Q8_0 SOA GEMV (L1-direct, zero shared memory overhead!):
// Launch: grid = (N + WARPS_PER_CTA - 1) / WARPS_PER_CTA, block = WARPS_PER_CTA * 32
template <int WARPS_PER_CTA, int K>
__global__ void k_gemv_q8_dp4a(
    MatQ8_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float* __restrict__ y,
    int N
) {
    constexpr int n_blocks = K >> 5;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_CTA + wid;
    if (row >= N) return;

    float sum = q8_soa_row_dot_warp_ldg<K>(
        W.qs + size_t(row) * K,
        W.d  + size_t(row) * n_blocks,
        x_qs, x_d, lane);
    if (lane == 0) y[row] = sum;
}

// Split-K=4 1-CTA-per-row SM86 __dp4a GEMV for tall-skinny wide-K matrices like hc_down_inj [260, 8192]!
// 260 CTAs x 4 warps = 1040 warps -> saturates all 82 SMs at > 800 GB/s!
// Launch: grid = N, block = 128 (4 warps per row!)
template <int K>
__global__ void k_gemv_q8_dp4a_splitk4(
    MatQ8_0 W,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float* __restrict__ y
) {
    constexpr int n_blocks = K >> 5;         // 256 for K=8192
    constexpr int blk_per_w = n_blocks >> 2; // 64 blocks per warp
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;       // 0..3
    const int lane = threadIdx.x & 31;

    const int b_start = wid * blk_per_w;
    const int b_end   = b_start + blk_per_w;
    const int b0      = b_start + (lane >> 1);
    const int hb      = lane & 1;

    const int4* w4 = reinterpret_cast<const int4*>(W.qs + size_t(row) * K);
    const half* wd = W.d + size_t(row) * n_blocks;
    const int4* x4 = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    #pragma unroll
    for (int b = b0; b < b_end; b += 16) {
        const int vec_idx = (b << 1) | hb;
        int4 wv = __ldcs(w4 + vec_idx);
        int4 xv = __ldg(x4 + vec_idx);
        int isum = __dp4a(wv.x, xv.x, 0);
        isum = __dp4a(wv.y, xv.y, isum);
        isum = __dp4a(wv.z, xv.z, isum);
        isum = __dp4a(wv.w, xv.w, isum);
        float scale = __half2float(__ldg(wd + b)) * __ldg(x_d + b);
        acc = fmaf(scale, static_cast<float>(isum), acc);
    }
    acc = warp_sum(acc);

    __shared__ float sm[4];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        y[row] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

// Fused HC Up + Mix + Q8_1 Quantize (4-stream loads pipelined in parallel!)
// Launch: grid = 64 (32 dims per CTA = 1 exact Q8_1 block!), block = 256 (16 half-warps)
static __global__ void k_hc_up_mix_quant_dp4a(
    MatQ8_0 W_up_t,                    // [2048 * 4, 256] (rows ordered as d * 4 + c)
    const float* __restrict__ hc_lo,   // [256]
    const float* __restrict__ hc_xn,   // [4, 2048]
    float*  __restrict__ cur_out,      // [2048]
    int8_t* __restrict__ cur_qs,       // [2048]
    float*  __restrict__ cur_d         // [64]
) {
    __shared__ __align__(16) int8_t s_lo_qs[256];
    __shared__ float s_lo_d[8];
    __shared__ float s_cur[32];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    {
        float v = hc_lo[tid] * 0.25f;
        float sv = v / (1.0f + expf(-v));
        warp_quant_q8_1(sv, s_lo_qs + wid * 32, s_lo_d + wid, lane);
    }
    __syncthreads();

    const int hw = tid >> 4;  // 0..15
    const int hl = tid & 15;  // 0..15
    const int b  = hl >> 1;   // 0..7
    const int4 xv = reinterpret_cast<const int4*>(s_lo_qs)[hl];
    const float xd = s_lo_d[b];

    const int d_base = blockIdx.x * 32;
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int d_off = hw + rep * 16;
        const int d = d_base + d_off;
        const size_t row0 = size_t(d) * 4;

        // Issue all 4 stream weight loads in parallel to hide DRAM latency!
        const int4* w4_base = reinterpret_cast<const int4*>(W_up_t.qs + row0 * 256);
        int4 wv0 = __ldcs(w4_base + 0 * 16 + hl);
        int4 wv1 = __ldcs(w4_base + 1 * 16 + hl);
        int4 wv2 = __ldcs(w4_base + 2 * 16 + hl);
        int4 wv3 = __ldcs(w4_base + 3 * 16 + hl);

        const half* wd_base = W_up_t.d + row0 * 8;
        float d0 = __half2float(__ldg(wd_base + 0 * 8 + b)) * xd;
        float d1 = __half2float(__ldg(wd_base + 1 * 8 + b)) * xd;
        float d2 = __half2float(__ldg(wd_base + 2 * 8 + b)) * xd;
        float d3 = __half2float(__ldg(wd_base + 3 * 8 + b)) * xd;

        auto dot16 = [&](int4 wv, float sc) -> float {
            int s = __dp4a(wv.x, xv.x, 0);
            s = __dp4a(wv.y, xv.y, s);
            s = __dp4a(wv.z, xv.z, s);
            s = __dp4a(wv.w, xv.w, s);
            return half_warp_sum(sc * static_cast<float>(s));
        };

        float g0 = dot16(wv0, d0);
        float g1 = dot16(wv1, d1);
        float g2 = dot16(wv2, d2);
        float g3 = dot16(wv3, d3);

        if (hl == 0) {
            float mix_sum = 0.0f;
            mix_sum = fmaf(hc_xn[0 * 2048 + d], 1.0f / (1.0f + expf(-g0)), mix_sum);
            mix_sum = fmaf(hc_xn[1 * 2048 + d], 1.0f / (1.0f + expf(-g1)), mix_sum);
            mix_sum = fmaf(hc_xn[2 * 2048 + d], 1.0f / (1.0f + expf(-g2)), mix_sum);
            mix_sum = fmaf(hc_xn[3 * 2048 + d], 1.0f / (1.0f + expf(-g3)), mix_sum);
            s_cur[d_off] = mix_sum * 0.25f;
        }
    }
    __syncthreads();

    if (tid < 32) {
        float v = s_cur[tid];
        cur_out[d_base + tid] = v;
        warp_quant_q8_1(v, cur_qs + d_base, cur_d + blockIdx.x, tid);
    }
}

// Split-K=4 1-CTA-per-row F32 GEMV for MoE Router [256, 2048] -> saturates 82 SMs at > 800 GB/s!
// Launch: grid = 256, block = 128 (4 warps/row, K = 2048 = 512 float4s -> 128 float4s/warp = 4/thread!)
static __global__ void k_gemv_f32_splitk4_2048(
    const float* __restrict__ W, // [256, 2048]
    const float* __restrict__ x, // [2048]
    float* __restrict__ y        // [256]
) {
    const int row  = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;

    const float4* wr = reinterpret_cast<const float4*>(W + size_t(row) * 2048);
    const float4* xr = reinterpret_cast<const float4*>(x);

    const int base = wid * 128 + lane;
    float4 w0 = __ldcs(wr + base + 0);
    float4 w1 = __ldcs(wr + base + 32);
    float4 w2 = __ldcs(wr + base + 64);
    float4 w3 = __ldcs(wr + base + 96);

    float4 x0 = __ldg(xr + base + 0);
    float4 x1 = __ldg(xr + base + 32);
    float4 x2 = __ldg(xr + base + 64);
    float4 x3 = __ldg(xr + base + 96);

    float acc = 0.0f;
    acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc); acc = fmaf(w0.z, x0.z, acc); acc = fmaf(w0.w, x0.w, acc);
    acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc); acc = fmaf(w1.z, x1.z, acc); acc = fmaf(w1.w, x1.w, acc);
    acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc); acc = fmaf(w2.z, x2.z, acc); acc = fmaf(w2.w, x2.w, acc);
    acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc); acc = fmaf(w3.z, x3.z, acc); acc = fmaf(w3.w, x3.w, acc);

    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        y[row] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

// Single-Warp (32 threads, ZERO __syncthreads()!) MoE Router:
// Softmax over 256 logits -> top-8 -> filters & packs local experts owned by this GPU!
// Each lane holds 8 logits in registers -> ~0.8 us instead of ~7 us!
// Launch: grid = 1, block = 32
static __global__ void k_moe_router_topk8_warp(
    const float* __restrict__ logits, // [256]
    int32_t* __restrict__ local_e,    // [8] local expert indices [0..exp_count)
    float*   __restrict__ local_w,    // [8] corresponding normalized router weights
    int32_t* __restrict__ n_local_out,// [1] number of active experts owned by this GPU (0..8)
    int exp_base,
    int exp_count
) {
    const int lane = threadIdx.x; // 0..31
    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = logits[j * 32 + lane];
        lmax = fmaxf(lmax, v[j]);
    }
    float gmax = warp_max_broadcast(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = expf(v[j] - gmax);
        lsum += v[j];
    }
    float gsum = warp_sum(lsum);
    gsum = __shfl_sync(0xFFFFFFFFu, gsum, 0);
    float inv_sum = 1.0f / gsum;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sum;

    int32_t ids[8];
    float   ws[8];
    float w_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        // Local argmax across 8 registers in this lane (smaller idx wins ties)
        float bv = v[0];
        int32_t bi = lane;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            int32_t idx = j * 32 + lane;
            if (v[j] > bv || (v[j] == bv && idx < bi)) {
                bv = v[j];
                bi = idx;
            }
        }
        // Warp-wide argmax
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
        ids[k] = bi;
        ws[k]  = bv;
        w_sum += bv;
        // Clear winning entry in its owning lane
        if ((bi & 31) == lane) {
            int j_win = bi >> 5;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j == j_win) v[j] = -2.0f;
            }
        }
    }

    if (lane == 0) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        int n = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int le = ids[k] - exp_base;
            if (le >= 0 && le < exp_count) {
                local_e[n] = le;
                local_w[n] = ws[k] * inv_w;
                n++;
            }
        }
        *n_local_out = n;
    }
}

// High-Occupancy EP=2 MoE Gate + Up + SiLU on interleaved W_gate_up_local [exp_count, 512, 2, 2048]!
// Zero __syncthreads()! Each CTA has 4 warps (128 threads) processing 16 rows (4 rows/warp).
// 32 CTAs/expert x ~4 active experts = ~128 active CTAs (> 82 SMs), low register pressure!
// Launch: grid = dim3(512 / 16, 8) = dim3(32, 8), block = 128
static __global__ void k_moe_ep2_gate_up_silu_f32_dp4a(
    MatQ8_0 W_gate_up_local,              // [exp_count * 1024, 2048] (row 2*r = gate, 2*r+1 = up)
    const int8_t*  __restrict__ x_qs,     // [2048]
    const float*   __restrict__ x_d,      // [64]
    const int32_t* __restrict__ local_e,  // [8]
    const int32_t* __restrict__ n_local,  // [1]
    float* __restrict__ hid_f32           // [8, 512]
) {
    const int a = blockIdx.y;
    if (a >= *n_local) return;
    const int le = local_e[a];

    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 16 + wid * 4;
    const size_t exp_row_base = size_t(le) * 1024;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        const size_t gr = exp_row_base + size_t(row) * 2;
        float g = q8_soa_row_dot_warp_ldg<2048>(
            W_gate_up_local.qs + gr * 2048, W_gate_up_local.d + gr * 64, x_qs, x_d, lane);
        float u = q8_soa_row_dot_warp_ldg<2048>(
            W_gate_up_local.qs + (gr + 1) * 2048, W_gate_up_local.d + (gr + 1) * 64, x_qs, x_d, lane);
        if (lane == 0) {
            hid_f32[a * 512 + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// 1-Shot quantize active MoE hidden vectors [n_local, 512] FP32 -> Q8_1.
// Launch: grid = 8, block = 128 (4 warps/CTA = 16 blocks -> 4 blocks/warp)
static __global__ void k_quant_moe_hid_to_q8(
    const float*   __restrict__ hid_f32,  // [8, 512]
    const int32_t* __restrict__ n_local,  // [1]
    int8_t* __restrict__ hid_qs,          // [8, 512]
    float*  __restrict__ hid_d            // [8, 16]
) {
    const int a = blockIdx.x;
    if (a >= *n_local) return;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const float* src = hid_f32 + a * 512;
    #pragma unroll
    for (int blk = wid; blk < 16; blk += 4) {
        warp_quant_q8_1(src[blk * 32 + lane], hid_qs + a * 512 + blk * 32, hid_d + a * 16 + blk, lane);
    }
}

// Zero-Smem L1-Direct EP=2 MoE Down Projection with SINGLE warp_sum across all active experts!
// By linearity of dot product, each lane accumulates weighted partial sums across all active experts
// with ZERO inter-expert shuffle stalls (full memory-level parallelism across experts!).
// Launch: grid = 2048 / 4 = 512, block = 128 (4 warps/CTA)
static __global__ void k_moe_ep2_down_dp4a(
    MatQ8_0 W_down_local,                // [exp_count * 2048, 512]
    const int8_t*  __restrict__ hid_qs,  // [8, 512]
    const float*   __restrict__ hid_d,   // [8, 16]
    const int32_t* __restrict__ local_e, // [8]
    const float*   __restrict__ local_w, // [8]
    const int32_t* __restrict__ n_local, // [1]
    float* __restrict__ partial_out_f32  // [2048]
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int n_act = *n_local;

    const int b  = lane >> 1; // 0..15 (K = 512 has 16 blocks -> 1 block per pair of lanes!)
    const int hb = lane & 1;
    const int vec_idx = (b << 1) | hb;

    float lane_acc = 0.0f;
    for (int a = 0; a < n_act; ++a) {
        const int le = local_e[a];
        const size_t full_row = size_t(le) * 2048 + row;
        const int4* w4 = reinterpret_cast<const int4*>(W_down_local.qs + full_row * 512);
        const int4* x4 = reinterpret_cast<const int4*>(hid_qs + a * 512);

        int4 wv = __ldcs(w4 + vec_idx);
        int4 xv = __ldg(x4 + vec_idx);
        int isum = __dp4a(wv.x, xv.x, 0);
        isum = __dp4a(wv.y, xv.y, isum);
        isum = __dp4a(wv.z, xv.z, isum);
        isum = __dp4a(wv.w, xv.w, isum);

        float scale = local_w[a] * __half2float(__ldg(W_down_local.d + full_row * 16 + b)) * __ldg(hid_d + a * 16 + b);
        lane_acc = fmaf(scale, static_cast<float>(isum), lane_acc);
    }
    float total = warp_sum(lane_acc);
    if (lane == 0) partial_out_f32[row] = total;
}

// Paired-Warp Shared Expert Gate + Up + SiLU + Scalar Gate (CTA 0)!
// Launch: grid = 512 / 4 = 128, block = 256 (8 warps = 4 rows/CTA)
static __global__ void k_shexp_gate_up_silu_f32_dp4a(
    MatQ8_0 W_gate_up,                      // [1024, 2048] (row 2*r=gate, 2*r+1=up)
    const float*  __restrict__ w_shexp_gate,// [2048]
    const float*  __restrict__ x_f32,       // [2048]
    const int8_t* __restrict__ x_qs,        // [2048]
    const float*  __restrict__ x_d,         // [64]
    float* __restrict__ mid_f32,            // [512]
    float* __restrict__ out_scalar_gate     // [1]
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int pair = wid >> 1;
    const int is_up = wid & 1;
    const int row  = blockIdx.x * 4 + pair;

    const size_t full_row = size_t(row) * 2 + is_up;
    float val = q8_soa_row_dot_warp_ldg<2048>(
        W_gate_up.qs + full_row * 2048,
        W_gate_up.d  + full_row * 64,
        x_qs, x_d, lane);

    __shared__ float s_gu[8];
    if (lane == 0) s_gu[wid] = val;
    __syncthreads();

    if (tid < 4) {
        float g = s_gu[tid * 2 + 0];
        float u = s_gu[tid * 2 + 1];
        mid_f32[blockIdx.x * 4 + tid] = (g / (1.0f + expf(-g))) * u;
    }

    if (blockIdx.x == 0) {
        float acc = 0.0f;
        const float4* w4 = reinterpret_cast<const float4*>(w_shexp_gate);
        const float4* xf4 = reinterpret_cast<const float4*>(x_f32);
        for (int i = tid; i < 512; i += 256) {
            float4 wv = w4[i], xv = xf4[i];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
        acc = warp_sum(acc);
        __shared__ float sm[8];
        if (lane == 0) sm[wid] = acc;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s += sm[i];
            *out_scalar_gate = 1.0f / (1.0f + expf(-s));
        }
    }
}

// Zero-Smem L1-Direct Shared Expert Down Projection (1 warp/row!)
// Launch: grid = 2048 / 4 = 512, block = 128
static __global__ void k_shexp_down_gated_dp4a(
    MatQ8_0 W_down,
    const int8_t* __restrict__ mid_qs, // [512]
    const float*  __restrict__ mid_d,  // [16]
    const float*  __restrict__ scalar_gate,
    float* __restrict__ out_f32
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;

    float v = q8_soa_row_dot_warp_ldg<512>(
        W_down.qs + size_t(row) * 512,
        W_down.d  + size_t(row) * 16,
        mid_qs, mid_d, lane);
    if (lane == 0) out_f32[row] = v * (*scalar_gate);
}

// Sharded LM-Head SM86 __dp4a GEMV + local logits + block argmax (L1-direct, 872+ GB/s!)
template <int WARPS_PER_CTA = 8>
__global__ void k_lmhead_q8_dp4a_logits_argmax(
    MatQ8_0 W_shard,
    const int8_t* __restrict__ x_qs,
    const float*  __restrict__ x_d,
    float*   __restrict__ logits_out,
    float*   __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N_local,
    int row_offset
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * WARPS_PER_CTA + wid;

    float val = -1e30f;
    if (row < N_local) {
        val = q8_soa_row_dot_warp_ldg<2048>(
            W_shard.qs + size_t(row) * 2048, W_shard.d + size_t(row) * 64, x_qs, x_d, lane);
        if (lane == 0 && logits_out != nullptr) {
            logits_out[row] = val;
        }
    }

    __shared__ float s_v[WARPS_PER_CTA];
    __shared__ int32_t s_i[WARPS_PER_CTA];
    if (lane == 0) {
        s_v[wid] = val;
        s_i[wid] = row < N_local ? (row_offset + row) : -1;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (int w = 1; w < WARPS_PER_CTA; ++w) {
            if (s_v[w] > bv) { bv = s_v[w]; bi = s_i[w]; }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

static __global__ void k_reduce_argmax_stage2(
    const float* __restrict__ in_val,
    const int32_t* __restrict__ in_idx,
    int n,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx
) {
    float bv = -1e30f;
    int32_t bi = -1;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = in_val[i];
        if (v > bv) { bv = v; bi = in_idx[i]; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *out_val = sv[0];
        *out_idx = si[0];
    }
}

} // namespace q4
