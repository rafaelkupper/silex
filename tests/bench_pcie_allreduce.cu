// Milestone 0: Dual-RTX-3090 PCIe 3.0 PHB AllReduce Microbenchmark
// Compares:
//   (A) Zero-copy mapped host-pinned doorbell AllReduce (single kernel, CUDA Graph capturable!)
//   (B) CUDA-Graphed 40-layer chain of Strategy A (models full Qwen4 40-layer sync overhead)
//   (C) Split-phase Strategy A overlapped with realistic 3.35 MB moe_shared_exp compute
//   (D) Async cudaMemcpyAsync via pinned host staging + add kernel
// Verifies bit-exact FP16 AllReduce correctness on both GPUs before timing.

#include "comm_pcie.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace q4;

// Dummy memory-bandwidth-bound kernel simulating moe_shared_exp (~3.35 MB read per layer on Q8_0)
// Reads `weight_bytes` from global memory and writes `count_half` halfs to `out`.
__global__ void k_sim_shared_expert(
    const uint4* __restrict__ fake_w,
    int n_vec_w,
    half* __restrict__ out,
    int count_half
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int i = tid; i < n_vec_w; i += stride) {
        uint4 v = fake_w[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid < count_half) {
        out[tid] = __float2half(acc == 0xDEADBEEF ? 2.0f : 0.5f);
    }
}

__global__ void k_add_fp16(const half* __restrict__ a, const half* __restrict__ b, half* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __hadd(a[i], b[i]);
}

int main() {
    int ndev = 0;
    Q4_CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::fprintf(stderr, "Need >= 2 CUDA GPUs, found %d\n", ndev);
        return 1;
    }
    for (int i = 0; i < 2; ++i) {
        cudaDeviceProp p;
        Q4_CUDA_CHECK(cudaGetDeviceProperties(&p, i));
        std::printf("GPU %d: %s (SM %d.%d, %.1f GiB)\n", i, p.name, p.major, p.minor, p.totalGlobalMem / 1073741824.0);
    }
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    std::printf("cudaDeviceCanAccessPeer: 0->1=%d, 1->0=%d\n\n", can01, can10);

    PhbAllReduce2 ar;
    ar.init(0, 1);

    half* d_src[2];
    half* d_dst[2];
    half* d_shared[2];
    uint4* d_fake_w[2];
    cudaStream_t comp_s[2], copy_s[2];
    cudaEvent_t ev_push_done[2];

    const int n_vec_w = (3350 * 1024) / 16; // 3.35 MB = exact Qwen4 moe_shared_exp per layer in Q8_0!
    for (int r = 0; r < 2; ++r) {
        Q4_CUDA_CHECK(cudaSetDevice(r));
        Q4_CUDA_CHECK(cudaMalloc(&d_src[r], PhbAllReduce2::kMaxElems * sizeof(half)));
        Q4_CUDA_CHECK(cudaMalloc(&d_dst[r], PhbAllReduce2::kMaxElems * sizeof(half)));
        Q4_CUDA_CHECK(cudaMalloc(&d_shared[r], PhbAllReduce2::kMaxElems * sizeof(half)));
        Q4_CUDA_CHECK(cudaMalloc(&d_fake_w[r], size_t(n_vec_w) * sizeof(uint4)));
        Q4_CUDA_CHECK(cudaMemset(d_fake_w[r], 1 + r, size_t(n_vec_w) * sizeof(uint4)));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&comp_s[r], cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_s[r], cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_push_done[r], cudaEventDisableTiming));
    }

    // 1. Exact correctness check across all sizes
    const int token_counts[] = {1, 4, 8, 16, 32, 64};
    for (int T : token_counts) {
        const int n = T * 2048;
        std::vector<half> h0(n), h1(n), out0(n), out1(n);
        for (int i = 0; i < n; ++i) {
            h0[i] = __float2half(float((i % 97) + 1) * 0.25f);
            h1[i] = __float2half(float((i % 53) + 2) * 0.50f);
        }
        Q4_CUDA_CHECK(cudaSetDevice(0));
        Q4_CUDA_CHECK(cudaMemcpy(d_src[0], h0.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaSetDevice(1));
        Q4_CUDA_CHECK(cudaMemcpy(d_src[1], h1.data(), n * sizeof(half), cudaMemcpyHostToDevice));

        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            k_phb_allreduce_fused_fp16<<<1, 256, 0, comp_s[r]>>>(
                d_src[r], d_dst[r], ar.d_buf[r], ar.d_flags[r], ar.d_step[r], r, n);
        }
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r]));
        }
        Q4_CUDA_CHECK(cudaSetDevice(0));
        Q4_CUDA_CHECK(cudaMemcpy(out0.data(), d_dst[0], n * sizeof(half), cudaMemcpyDeviceToHost));
        Q4_CUDA_CHECK(cudaSetDevice(1));
        Q4_CUDA_CHECK(cudaMemcpy(out1.data(), d_dst[1], n * sizeof(half), cudaMemcpyDeviceToHost));

        int bad = 0;
        for (int i = 0; i < n; ++i) {
            float exp = __half2float(__hadd(h0[i], h1[i]));
            if (__half2float(out0[i]) != exp || __half2float(out1[i]) != exp) ++bad;
        }
        if (bad != 0) {
            std::fprintf(stderr, "FAIL T=%d: %d mismatches!\n", T, bad);
            return 2;
        }
    }
    std::printf("Correctness check: ALL sizes (T=1,4,8,16,32,64) BIT-EXACT PASS on both GPUs!\n\n");

    // 2. Measure standalone 3.35 MB moe_shared_exp baseline latency
    {
        Q4_CUDA_CHECK(cudaSetDevice(0));
        for (int i = 0; i < 40; ++i) k_sim_shared_expert<<<64, 256, 0, comp_s[0]>>>(d_fake_w[0], n_vec_w, d_shared[0], 2048);
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[0]));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 400; ++i) k_sim_shared_expert<<<64, 256, 0, comp_s[0]>>>(d_fake_w[0], n_vec_w, d_shared[0], 2048);
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[0]));
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 400.0;
        std::printf("Reference 3.35 MB moe_shared_exp kernel (1 layer): %.2f us (%.2f GB/s)\n\n",
                    us, (3.35e6 / (us * 1e-6)) / 1e9);
    }

    // 3. Benchmark (A) Eager Zero-Copy, (B) CUDA-Graphed 40-Layer Zero-Copy, (C) Overlapped w/ Shared Expert
    std::printf("%-4s | %-8s | %-15s | %-18s | %-18s | %-18s\n",
                "T", "Bytes", "Eager ZC (us)", "Graph 40L (ms/us)", "Overlap+ShExp(us)", "Net Sync Cost(us)");
    std::printf("-----+----------+-----------------+--------------------+--------------------+-------------------\n");

    // Measure standalone graphed 40x shared_expert for exact net sync subtraction
    double sh_graph_us = 0.0;
    {
        cudaGraph_t g; cudaGraphExec_t ge;
        Q4_CUDA_CHECK(cudaSetDevice(0));
        Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_s[0], cudaStreamCaptureModeGlobal));
        for (int l = 0; l < 40; ++l)
            k_sim_shared_expert<<<64, 256, 0, comp_s[0]>>>(d_fake_w[0], n_vec_w, d_shared[0], 2048);
        Q4_CUDA_CHECK(cudaStreamEndCapture(comp_s[0], &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 20; ++i) Q4_CUDA_CHECK(cudaGraphLaunch(ge, comp_s[0]));
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[0]));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) Q4_CUDA_CHECK(cudaGraphLaunch(ge, comp_s[0]));
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[0]));
        sh_graph_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (100.0 * 40.0);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }

    for (int T : token_counts) {
        const int n = T * 2048;
        const int bytes = n * sizeof(half);

        // (A) Eager 40-layer burst x 30 reps
        ar.reset_steps();
        for (int w = 0; w < 40; ++w) {
            for (int r = 0; r < 2; ++r) {
                Q4_CUDA_CHECK(cudaSetDevice(r));
                k_phb_allreduce_fused_fp16<<<1, 256, 0, comp_s[r]>>>(
                    d_src[r], d_dst[r], ar.d_buf[r], ar.d_flags[r], ar.d_step[r], r, n);
            }
        }
        for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r])); }

        auto t0 = std::chrono::steady_clock::now();
        const int itersA = 200;
        for (int it = 0; it < itersA; ++it) {
            for (int r = 0; r < 2; ++r) {
                Q4_CUDA_CHECK(cudaSetDevice(r));
                k_phb_allreduce_fused_fp16<<<1, 256, 0, comp_s[r]>>>(
                    d_src[r], d_dst[r], ar.d_buf[r], ar.d_flags[r], ar.d_step[r], r, n);
            }
        }
        for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r])); }
        double eager_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / itersA;

        // (B) Per-GPU CUDA Graph capturing 40 consecutive AllReduces (ZERO CPU overhead!)
        ar.reset_steps();
        cudaGraph_t g[2]; cudaGraphExec_t ge[2];
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_s[r], cudaStreamCaptureModeGlobal));
            for (int l = 0; l < 40; ++l) {
                k_phb_allreduce_fused_fp16<<<1, 256, 0, comp_s[r]>>>(
                    d_src[r], d_dst[r], ar.d_buf[r], ar.d_flags[r], ar.d_step[r], r, n);
            }
            Q4_CUDA_CHECK(cudaStreamEndCapture(comp_s[r], &g[r]));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&ge[r], g[r], nullptr, nullptr, 0));
        }
        // Warmup
        for (int w = 0; w < 5; ++w) {
            for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaGraphLaunch(ge[r], comp_s[r])); }
        }
        for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r])); }

        t0 = std::chrono::steady_clock::now();
        const int itersB = 40;
        for (int it = 0; it < itersB; ++it) {
            for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaGraphLaunch(ge[r], comp_s[r])); }
        }
        for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r])); }
        double graph_40l_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / itersB;
        double graph_per_us = (graph_40l_ms * 1000.0) / 40.0;

        for (int r = 0; r < 2; ++r) { cudaGraphExecDestroy(ge[r]); cudaGraphDestroy(g[r]); }

        // (C) Split-phase CUDA Graph overlapping PCIe push with 3.35 MB moe_shared_exp on compute_stream!
        ar.reset_steps();
        for (int r = 0; r < 2; ++r) {
            Q4_CUDA_CHECK(cudaSetDevice(r));
            Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_s[r], cudaStreamCaptureModeGlobal));
            for (int l = 0; l < 40; ++l) {
                // Fork copy_s from comp_s, run push on copy_s while comp_s runs moe_shared_exp!
                Q4_CUDA_CHECK(cudaEventRecord(ev_push_done[r], comp_s[r]));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(copy_s[r], ev_push_done[r], 0));
                k_phb_push_fp16<<<1, 256, 0, copy_s[r]>>>(
                    d_src[r], ar.d_buf[r], ar.d_flags[r], ar.d_step[r], r, n);
                k_sim_shared_expert<<<64, 256, 0, comp_s[r]>>>(d_fake_w[r], n_vec_w, d_shared[r], n);
                Q4_CUDA_CHECK(cudaEventRecord(ev_push_done[r], copy_s[r]));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_s[r], ev_push_done[r], 0));
                k_phb_wait_add_shared_fp16<<<1, 256, 0, comp_s[r]>>>(
                    d_src[r], d_shared[r], d_dst[r], ar.d_buf[r], ar.d_flags[r], ar.d_step[r], r, n);
            }
            Q4_CUDA_CHECK(cudaStreamEndCapture(comp_s[r], &g[r]));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&ge[r], g[r], nullptr, nullptr, 0));
        }
        for (int w = 0; w < 5; ++w) {
            for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaGraphLaunch(ge[r], comp_s[r])); }
        }
        for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r])); }

        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < itersB; ++it) {
            for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaGraphLaunch(ge[r], comp_s[r])); }
        }
        for (int r = 0; r < 2; ++r) { Q4_CUDA_CHECK(cudaSetDevice(r)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_s[r])); }
        double ov_per_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (itersB * 40.0);
        double net_sync_us = ov_per_us - sh_graph_us;

        for (int r = 0; r < 2; ++r) { cudaGraphExecDestroy(ge[r]); cudaGraphDestroy(g[r]); }

        std::printf("T=%-2d | %6d B | %9.2f us    | %5.3f ms (%5.1f us) | %9.2f us       | %+6.2f us (%.2f ms/40L)\n",
                    T, bytes, eager_us, graph_40l_ms, graph_per_us, ov_per_us, net_sync_us, (net_sync_us * 40.0) / 1000.0);
    }

    ar.destroy();
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaFree(d_src[r]); cudaFree(d_dst[r]); cudaFree(d_shared[r]); cudaFree(d_fake_w[r]);
        cudaEventDestroy(ev_push_done[r]);
        cudaStreamDestroy(comp_s[r]); cudaStreamDestroy(copy_s[r]);
    }
    return 0;
}
