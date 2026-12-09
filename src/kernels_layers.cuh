#pragma once

#include "kernels_q8.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace q4 {

// Device-resident step parameters so per-GPU CUDA Graphs never need re-capture across pos = 0..max_seq!
struct DeviceStepParams {
    int32_t pos;
    int32_t seq_len;
};

// Contiguous host->device step input packet (single 16.4 KB cudaMemcpyAsync per GPU!)
struct alignas(16) StepInputPacket {
    DeviceStepParams params;
    int32_t pad[2];
    float emb[2048];
    float ple[2048];
};

// Broadcast emb[2048] -> res_hc[4, 2048] AND quantize ple[2048] -> ple_q8 (64 blocks) in 1 launch!
// Launch: grid = 16, block = 128 (4 warps/CTA = 128 elems/CTA, 64 warps total)
static __global__ void k_init_step_input(
    const StepInputPacket* __restrict__ pkt,
    float*  __restrict__ res_hc,   // [4, 2048]
    int8_t* __restrict__ ple_qs,   // [2048]
    float*  __restrict__ ple_d     // [64]
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid; // 0..63
    const int idx  = blk * 32 + lane;      // 0..2047

    float e = pkt->emb[idx];
    res_hc[0 * 2048 + idx] = e;
    res_hc[1 * 2048 + idx] = e;
    res_hc[2 * 2048 + idx] = e;
    res_hc[3 * 2048 + idx] = e;

    float p = pkt->ple[idx];
    warp_quant_q8_1(p, ple_qs + blk * 32, ple_d + blk, lane);
}

// =============================================================================
// 1. 4-Stream Hyper-Connections (HC) + Optional cvec projection
// =============================================================================

// Grouped RMSNorm over 4 streams x 2048 dims (FP32 output only, used in PLE)
// grid = 4 (one CTA per stream c=0..3), block = 256
static __global__ void k_hc_rms_norm_4x2048(
    const float* __restrict__ x,      // [4, 2048]
    const float* __restrict__ w_norm, // [4, 2048]
    float* __restrict__ out,          // [4, 2048]
    float eps
) {
    const int c = blockIdx.x;
    const float* xc = x + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* oc = out + c * 2048;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        float v = xc[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sm[i];
        inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float s = inv_rms;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        oc[i] = xc[i] * s * wc[i];
    }
}

// Fused Grouped RMSNorm [4, 2048] + Q8_1 Quantize (256 blocks)!
// Writes BOTH out_f32[4, 2048] (for HC mix) AND out_qs/out_d (for hc_down_inject __dp4a GEMV)!
// Launch: grid = 4, block = 256 (8 warps/CTA)
static __global__ void k_hc_rms_norm_quant_4x2048(
    const float* __restrict__ x,      // [4, 2048]
    const float* __restrict__ w_norm, // [4, 2048]
    float*  __restrict__ out_f32,     // [4, 2048]
    int8_t* __restrict__ out_qs,      // [8192]
    float*  __restrict__ out_d,       // [256]
    float eps
) {
    const int c = blockIdx.x;
    const float* xc = x + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* oc = out_f32 + c * 2048;

    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float v = xc[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sm[i];
        inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float s = inv_rms;

    // 8 warps handle 64 blocks of 32 elems (8 blocks per warp)
    #pragma unroll
    for (int blk = wid; blk < 64; blk += 8) {
        int i = blk * 32 + lane;
        float y = xc[i] * s * wc[i];
        oc[i] = y;
        warp_quant_q8_1(y, out_qs + c * 2048 + blk * 32, out_d + c * 64 + blk, lane);
    }
}

// Optional refusal-projection control vector on res_hc[4, 2048]
static __global__ void k_apply_cvec_project_4x2048(
    float* __restrict__ res_hc,   // [4, 2048]
    const float* __restrict__ v,  // [2048]
    float scale
) {
    const int c = blockIdx.x;
    float* hc = res_hc + c * 2048;
    float dot = 0.0f, vv = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        dot = fmaf(hc[i], v[i], dot);
        vv = fmaf(v[i], v[i], vv);
    }
    dot = warp_sum(dot);
    vv = warp_sum(vv);
    __shared__ float sd[8], sv[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sd[wid] = dot; sv[wid] = vv; }
    __syncthreads();
    __shared__ float coeff;
    if (threadIdx.x == 0) {
        float td = 0.0f, tv = 0.0f;
        for (int i = 0; i < 8; ++i) { td += sd[i]; tv += sv[i]; }
        coeff = (tv > 1e-12f) ? (scale * td / tv) : 0.0f;
    }
    __syncthreads();
    float a = coeff;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        hc[i] -= a * v[i];
    }
}

// =============================================================================
// 2. Layer-1 PLE (Per-Layer N-Gram Embedding Gated Dilated Conv1D)
// =============================================================================

// Step A: compute per-stream gate[c] and gated[c, d] = val[d] * gate[c]
// grid = 4, block = 256
static __global__ void k_ple_gate_value(
    const float* __restrict__ key_norm,   // [4, 2048]
    const float* __restrict__ query_norm, // [4, 2048]
    const float* __restrict__ val,        // [2048]
    float* __restrict__ gated             // [4, 2048]
) {
    const int c = blockIdx.x;
    const float* kc = key_norm + c * 2048;
    const float* qc = query_norm + c * 2048;
    float* gc = gated + c * 2048;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        dot = fmaf(kc[i], qc[i], dot);
    }
    dot = warp_sum(dot);
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    __shared__ float g_val;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sm[i];
        s *= rsqrtf(2048.0f);
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        g_val = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
    __syncthreads();
    float g = g_val;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        gc[i] = val[i] * g;
    }
}

// Step B: Dilated causal conv1d (K=4, dilation=3, history=9 ring buffer) + SiLU + residual add
// Reads pos from device-resident StepInputPacket -> 100% CUDA Graph safe!
// grid = 32, block = 256 (8192 channels)
static __global__ void k_ple_dilated_conv_add(
    float* __restrict__ res_hc,              // [8192] (in/out)
    const float* __restrict__ gated,         // [8192]
    const float* __restrict__ normed,        // [8192]
    float* __restrict__ ple_hist,            // [9, 8192] ring buffer
    const half* __restrict__ ple_conv1d_f16, // [8192, 4]
    const StepInputPacket* __restrict__ pkt
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192) return;

    const int pos = pkt->params.pos;
    const half* wk = ple_conv1d_f16 + ch * 4;
    float x0 = normed[ch];

    float v0 = (pos >= 9) ? ple_hist[((pos - 9) % 9) * 8192 + ch] : 0.0f;
    float v1 = (pos >= 6) ? ple_hist[((pos - 6) % 9) * 8192 + ch] : 0.0f;
    float v2 = (pos >= 3) ? ple_hist[((pos - 3) % 9) * 8192 + ch] : 0.0f;

    float conv = __half2float(wk[0]) * v0
               + __half2float(wk[1]) * v1
               + __half2float(wk[2]) * v2
               + __half2float(wk[3]) * x0;

    ple_hist[(pos % 9) * 8192 + ch] = x0;

    float conv_silu = conv / (1.0f + expf(-conv));
    res_hc[ch] += gated[ch] + conv_silu;
}

// =============================================================================
// 3. Head-Parallel TP=2 Gated DeltaNet (GDN) — 16 V-heads / 8 K-heads per GPU!
// =============================================================================
// Local QKV layout (4096 channels total per GPU!):
//   [0..1023]    = Q (8 heads x 128)
//   [1024..2047] = K (8 heads x 128)
//   [2048..4095] = V (16 heads x 128: global {0..7, 16..23} on GPU0; {8..15, 24..31} on GPU1)
// Local gdn_in_proj output layout (6176 floats contiguous!):
//   [0..4095]    = QKV_in (4096)
//   [4096..6143] = Z (2048 = 16 V-heads x 128)
//   [6144..6159] = alpha (16)
//   [6160..6175] = beta (16)

// Fused Causal Conv1D (K=4, 4096 local channels) + SiLU + L2 Norm on Q (heads 0..7) & K (heads 8..15)!
// Eliminates separate k_gdn_l2_norm_qk_tp2 launch (30 launches saved per token!).
// Launch: grid = 32 (0..7 = Q, 8..15 = K, 16..31 = V), block = 128 (1 thread per head_dim!)
static __global__ void k_gdn_conv1d_silu_l2_tp2(
    const float* __restrict__ qkv_in,     // [4096]
    float* __restrict__ conv_hist,        // [3, 4096]
    const float* __restrict__ conv_w,     // [4096, 4]
    float* __restrict__ qkv_out,          // [4096]
    float eps
) {
    const int head = blockIdx.x;  // 0..31 (0..15 = Q/K, 16..31 = V)
    const int i    = threadIdx.x; // 0..127
    const int ch   = head * 128 + i;

    float h0 = conv_hist[0 * 4096 + ch];
    float h1 = conv_hist[1 * 4096 + ch];
    float h2 = conv_hist[2 * 4096 + ch];
    float x  = qkv_in[ch];

    const float4 w = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float c = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;

    conv_hist[0 * 4096 + ch] = h1;
    conv_hist[1 * 4096 + ch] = h2;
    conv_hist[2 * 4096 + ch] = x;

    float y = c / (1.0f + expf(-c));

    if (head < 16) {
        // L2-normalize Q (0..7) and K (8..15) right in registers!
        float ss = warp_sum(y * y);
        __shared__ float sm[4];
        int wid = i >> 5;
        int lane = i & 31;
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        __shared__ float inv_n;
        if (i == 0) {
            inv_n = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + eps);
        }
        __syncthreads();
        y *= inv_n;
    }

    qkv_out[ch] = y;
}

// Exact Gated DeltaNet 1-token recurrence across 16 local V-heads x (128 x 128) state!
// Both GPUs map local h_v in 0..15 -> local h_k = h_v & 7!
// Launch: grid = dim3(16, 16) (16 V-heads x 16 groups of 8 cols), block = dim3(32, 8) = 256 threads
static __global__ void k_gdn_recurrent_step_tp2(
    const float* __restrict__ qkv_normed, // Q[0..1023], K[1024..2047], V[2048..4095]
    const float* __restrict__ alpha,      // [16]
    const float* __restrict__ beta_raw,   // [16]
    const float* __restrict__ ssm_a,      // [16]
    const float* __restrict__ ssm_dt,     // [16]
    float* __restrict__ state,            // [16, 128, 128] (head, col, row)
    float* __restrict__ out               // [16, 128]
) {
    const int h_v  = blockIdx.x;                            // 0..15
    const int h_k  = h_v & 7;                               // 0..7 (exact for both GPU0 & GPU1!)
    const int col  = blockIdx.y * blockDim.y + threadIdx.y; // 0..127
    const int lane = threadIdx.x;                           // 0..31

    const float* q = qkv_normed + h_k * 128;
    const float* k = qkv_normed + 1024 + h_k * 128;
    const float* v = qkv_normed + 2048 + h_v * 128;

    float a_in = alpha[h_v] + ssm_dt[h_v];
    float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    float g_val = expf(ssm_a[h_v] * sp);
    float b_val = 1.0f / (1.0f + expf(-beta_raw[h_v]));
    constexpr float q_scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    float* s_row = state + (size_t(h_v) * 128 + col) * 128;

    float s_reg[4], k_reg[4], q_reg[4];
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = r * 32 + lane;
        s_reg[r] = s_row[i];
        k_reg[r] = k[i];
        q_reg[r] = q[i];
        kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
    }
    float kv_col = warp_sum(kv_part);
    kv_col = __shfl_sync(0xFFFFFFFFu, kv_col, 0);

    float delta_col = (v[col] - g_val * kv_col) * b_val;

    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = r * 32 + lane;
        float ns = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
        s_row[i] = ns;
        o_part = fmaf(ns, q_reg[r], o_part);
    }
    float o_col = warp_sum(o_part);
    if (lane == 0) {
        out[h_v * 128 + col] = o_col * q_scale;
    }
}

// Fused Gated RMSNorm for GDN output + Direct Q8_1 Quantization (16 heads x 128 = 2048 elems = 64 blocks)!
// Launch: grid = 16 (one CTA per local V-head), block = 128 (4 warps/CTA = 4 exact Q8_1 blocks/head!)
static __global__ void k_gdn_norm_gated_sigmoid_quant_tp2(
    const float* __restrict__ in_out,   // [16, 128]
    const float* __restrict__ ssm_norm, // [128]
    const float* __restrict__ z,        // [16, 128]
    int8_t* __restrict__ out_qs,        // [2048]
    float*  __restrict__ out_d,         // [64]
    float eps
) {
    const int h = blockIdx.x; // 0..15
    const int i = threadIdx.x; // 0..127
    const int wid = i >> 5;   // 0..3
    const int lane = i & 31;  // 0..31

    const float* oh = in_out + h * 128;
    const float* zh = z + h * 128;

    float v = oh[i];
    float ss = warp_sum(v * v);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (i == 0) {
        float s = sm[0] + sm[1] + sm[2] + sm[3];
        inv_rms = rsqrtf(s * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    float sig = 1.0f / (1.0f + expf(-zh[i]));
    float val = v * inv_rms * ssm_norm[i] * sig;

    int blk = h * 4 + wid;
    warp_quant_q8_1(val, out_qs + blk * 32, out_d + blk, lane);
}

// =============================================================================
// 4. Head-Parallel TP=2 Qwen Sparse Attention (QSA) — 8 Q heads / 1 KV head per GPU!
// =============================================================================
// Local qsa_qkv_proj output layout (4608 floats contiguous!):
//   [0..4095]    = Q_full (8 Q-heads x (256 Q + 256 gate))
//   [4096..4351] = K_raw (1 KV-head x 256)
//   [4352..4607] = V_raw (1 KV-head x 256)

// De-interleave Q/gate, RMSNorm Q and K, apply partial IMRoPE (dims 0..63), write K/V to FP16 KV cache.
// Reads pos from device-resident StepInputPacket -> 100% CUDA Graph safe!
// Launch: grid = 9 (0..7 = Q heads, 8 = single KV head), block = 256
static __global__ void k_qsa_prep_qk_rope_kv_tp2(
    const float* __restrict__ qkv_buf,  // [4608]
    const float* __restrict__ q_norm_w, // [256]
    const float* __restrict__ k_norm_w, // [256]
    float* __restrict__ q_out,          // [8, 256]
    float* __restrict__ gate_out,       // [8, 256]
    half*  __restrict__ k_cache,        // [max_seq, 256] (1 KV head per GPU!)
    half*  __restrict__ v_cache,        // [max_seq, 256]
    const StepInputPacket* __restrict__ pkt,
    float eps,
    float rope_base
) {
    const int blk = blockIdx.x; // 0..8
    const int d = threadIdx.x;  // 0..255
    const bool is_q = (blk < 8);
    const int pos = pkt->params.pos;

    const float* src = is_q ? (qkv_buf + blk * 512) : (qkv_buf + 4096);
    const float* nw  = is_q ? q_norm_w : k_norm_w;

    if (is_q) {
        gate_out[blk * 256 + d] = qkv_buf[blk * 512 + 256 + d];
    } else {
        v_cache[size_t(pos) * 256 + d] = __float2half(qkv_buf[4352 + d]);
    }

    float x = src[d];
    float ss = warp_sum(x * x);
    __shared__ float sm[8];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    __shared__ float s_norm[256];
    __shared__ float inv_rms;
    if (d == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sm[i];
        inv_rms = rsqrtf(total * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_norm[d] = x * inv_rms * nw[d];
    __syncthreads();

    float out_v = s_norm[d];
    if (d < 64) {
        int pair_i = (d < 32) ? d : (d - 32);
        float inv_freq = powf(rope_base, -2.0f * float(pair_i) / 64.0f);
        float angle = float(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = s_norm[pair_i];
        float x1 = s_norm[pair_i + 32];
        out_v = (d < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[blk * 256 + d] = out_v;
    } else {
        k_cache[size_t(pos) * 256 + d] = __float2half(out_v);
    }
}

// =============================================================================
// Split-K Warp-Cooperative FlashDecoding for TP=2 QSA (8 Q-heads share 1 KV-head!)
// =============================================================================
// Stage 1: SPLIT_K = 32 CTAs across seq_len; each CTA has 8 warps (1 warp per Q-head!).
//   - All 8 Q-heads share the exact same 1 KV head (broadcast via L1 -> 8x less KV BW!).
//   - ZERO __syncthreads() inside the token loop! Each lane holds 8 dims (uint4 = 8 halfs!).
// Launch: grid = 32, block = 256 (8 warps/CTA)
static constexpr int kQsaSplitK = 32;

static __global__ void k_qsa_flash_splitk_tp2(
    const float* __restrict__ q,       // [8, 256]
    const half*  __restrict__ k_cache, // [max_seq, 256]
    const half*  __restrict__ v_cache, // [max_seq, 256]
    float* __restrict__ split_acc,     // [32, 8, 256]
    float* __restrict__ split_m,       // [32, 8]
    float* __restrict__ split_l,       // [32, 8]
    const StepInputPacket* __restrict__ pkt
) {
    const int split = blockIdx.x;       // 0..31
    const int qh    = threadIdx.x >> 5; // 0..7
    const int lane  = threadIdx.x & 31; // 0..31 (each lane owns 8 dims: lane*8 .. lane*8+7)
    const int seq_len = pkt->params.seq_len;

    const int chunk = (seq_len + kQsaSplitK - 1) / kQsaSplitK;
    const int t0 = split * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    if (t0 >= t1) {
        if (lane == 0) {
            split_m[split * 8 + qh] = -1e30f;
            split_l[split * 8 + qh] = 0.0f;
        }
        return;
    }

    // Load 8 query dims for this lane into registers (pre-scaled by 1 / sqrt(256) = 0.0625f)
    const float4* q4 = reinterpret_cast<const float4*>(q + qh * 256);
    float4 qa = q4[lane * 2 + 0];
    float4 qb = q4[lane * 2 + 1];
    float q0 = qa.x * 0.0625f, q1 = qa.y * 0.0625f, q2 = qa.z * 0.0625f, q3 = qa.w * 0.0625f;
    float q4v = qb.x * 0.0625f, q5 = qb.y * 0.0625f, q6 = qb.z * 0.0625f, q7 = qb.w * 0.0625f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + size_t(t) * 256) + lane);
        const half2* kh = reinterpret_cast<const half2*>(&kv);
        float2 k01 = __half22float2(kh[0]);
        float2 k23 = __half22float2(kh[1]);
        float2 k45 = __half22float2(kh[2]);
        float2 k67 = __half22float2(kh[3]);

        float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y
                  + q4v * k45.x + q5 * k45.y + q6 * k67.x + q7 * k67.y;
        float score = warp_sum(dot);
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float beta  = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + size_t(t) * 256) + lane);
        const half2* vh = reinterpret_cast<const half2*>(&vv);
        float2 v01 = __half22float2(vh[0]);
        float2 v23 = __half22float2(vh[1]);
        float2 v45 = __half22float2(vh[2]);
        float2 v67 = __half22float2(vh[3]);

        a0 = fmaf(beta, v01.x, a0 * alpha);
        a1 = fmaf(beta, v01.y, a1 * alpha);
        a2 = fmaf(beta, v23.x, a2 * alpha);
        a3 = fmaf(beta, v23.y, a3 * alpha);
        a4 = fmaf(beta, v45.x, a4 * alpha);
        a5 = fmaf(beta, v45.y, a5 * alpha);
        a6 = fmaf(beta, v67.x, a6 * alpha);
        a7 = fmaf(beta, v67.y, a7 * alpha);
    }

    float4* dst4 = reinterpret_cast<float4*>(split_acc + (size_t(split) * 8 + qh) * 256);
    dst4[lane * 2 + 0] = make_float4(a0, a1, a2, a3);
    dst4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        split_m[split * 8 + qh] = m_max;
        split_l[split * 8 + qh] = l_sum;
    }
}

// Stage 2: Merge 32 splits per Q-head + output sigmoid gate + direct Q8_1 quantization!
// Launch: grid = 8 (1 CTA per Q-head), block = 256 (1 thread per dim, 8 warps = 8 exact Q8_1 blocks!)
static __global__ void k_qsa_flash_reduce_gated_quant_tp2(
    const float* __restrict__ split_acc, // [32, 8, 256]
    const float* __restrict__ split_m,   // [32, 8]
    const float* __restrict__ split_l,   // [32, 8]
    const float* __restrict__ gate,      // [8, 256]
    int8_t* __restrict__ out_qs,         // [2048]
    float*  __restrict__ out_d           // [64]
) {
    const int qh   = blockIdx.x;       // 0..7
    const int d    = threadIdx.x;      // 0..255
    const int wid  = d >> 5;           // 0..7
    const int lane = d & 31;           // 0..31

    __shared__ float s_w[kQsaSplitK];
    __shared__ float s_inv_l;

    // Warp 0 reduces all 32 splits' (m, l) in 1 warp!
    if (wid == 0) {
        float m = split_m[lane * 8 + qh];
        float l = split_l[lane * 8 + qh];
        float g_max = warp_max_broadcast(m);
        float w = (l > 0.0f) ? expf(m - g_max) : 0.0f;
        s_w[lane] = w;
        float g_l = warp_sum(l * w);
        if (lane == 0) s_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kQsaSplitK; ++s) {
        float w = s_w[s];
        if (w > 0.0f) {
            acc = fmaf(w, split_acc[(size_t(s) * 8 + qh) * 256 + d], acc);
        }
    }

    float sig = 1.0f / (1.0f + expf(-gate[qh * 256 + d]));
    float out_val = (acc * s_inv_l) * sig;

    int blk = qh * 8 + wid;
    warp_quant_q8_1(out_val, out_qs + blk * 32, out_d + blk, lane);
}

} // namespace q4
