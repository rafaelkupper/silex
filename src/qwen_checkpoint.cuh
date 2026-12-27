#pragma once

#include "comm_pcie.cuh"
#include "dflash2.hpp"
#include "qwen_prefix_cache.hpp"

#include <cstdio>
#include <utility>

namespace q4 {

template <int TP>
class QwenDeviceCheckpoint {
    using Layout = QwenCheckpointLayout<TP>;
    struct Rank {
        int device;
        cudaStream_t stream;
        int32_t* pages;
        float* ple;
        float* const* conv;
        float* const* ssm;
        float* const* tail;
        float* snapshot = nullptr;
    };
    Rank ranks_[TP]{};
    half* draft_ = nullptr;

    enum class Direction { Save, Restore };

    static void copy_state(Rank& rank, Direction direction) {
        auto copy = [&](float* saved, float* live, size_t count) {
            if (direction == Direction::Restore) std::swap(saved, live);
            Q4_CUDA_CHECK(cudaMemcpyAsync(saved, live, count * sizeof(float),
                                          cudaMemcpyDeviceToDevice, rank.stream));
        };
        float* base = rank.snapshot;
        copy(Layout::ple_hist(base), rank.ple, Layout::kPleHistElems);
        for (int i = 0; i < Layout::kGdnLayers; ++i) {
            copy(Layout::gdn_conv(base, i), rank.conv[i], Layout::kGdnConvLayerElems);
            copy(Layout::gdn_ssm(base, i), rank.ssm[i], Layout::kGdnSsmLayerElems);
        }
        for (int i = 0; i < Layout::kQsaLayers; ++i) {
            copy(Layout::idx_tail(base, i), rank.tail[i], Layout::kIdxTailLayerElems);
        }
    }

public:
    void bind_rank(int r, int device, cudaStream_t stream, int32_t* pages, float* ple,
                   float* const* conv, float* const* ssm, float* const* tail) {
        ranks_[r] = {device, stream, pages, ple, conv, ssm, tail};
    }

    void destroy() {
        for (auto& rank : ranks_) {
            if (!rank.snapshot) continue;
            cudaSetDevice(rank.device);
            cudaFree(rank.snapshot);
            rank.snapshot = nullptr;
        }
        if (draft_) {
            cudaSetDevice(ranks_[0].device);
            cudaFree(draft_);
            draft_ = nullptr;
        }
    }

    void allocate(QwenPrefixCache& cache, std::vector<int32_t>& free_pages, bool with_draft) {
        if (!cache.enabled()) return;
        cudaError_t err = cudaSuccess;
        for (auto& rank : ranks_) {
            if (rank.snapshot) continue;
            Q4_CUDA_CHECK(cudaSetDevice(rank.device));
            err = cudaMalloc(&rank.snapshot, Layout::kTotalBytes);
            if (err != cudaSuccess) break;
        }
        if (err == cudaSuccess && with_draft && !draft_) {
            Q4_CUDA_CHECK(cudaSetDevice(ranks_[0].device));
            err = cudaMalloc(&draft_, DFlash2Drafter::kv_snapshot_bytes());
        }
        if (err == cudaSuccess) return;
        if (err != cudaErrorMemoryAllocation) Q4_CUDA_CHECK(err);
        (void)cudaGetLastError();
        destroy();
        cache.disable(free_pages);
        std::fprintf(stderr, "[silex] Insufficient GPU memory for Qwen4 prefix cache, disabling reuse\n");
    }

    void save(QwenPrefixCache& cache, const std::vector<int32_t>& history, DFlash2Drafter& df2) {
        for (auto& rank : ranks_) {
            Q4_CUDA_CHECK(cudaSetDevice(rank.device));
            copy_state(rank, Direction::Save);
        }
        if (df2.is_loaded()) df2.save_kv_snapshot(draft_, ranks_[0].stream);
        cache.mark_staged(history.data(), static_cast<int>(history.size()), df2.is_loaded());
    }

    void restore(const std::vector<int32_t>& pages, DFlash2Drafter& df2) {
        for (auto& rank : ranks_) {
            Q4_CUDA_CHECK(cudaSetDevice(rank.device));
            Q4_CUDA_CHECK(cudaMemcpyAsync(rank.pages, pages.data(), pages.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, rank.stream));
            copy_state(rank, Direction::Restore);
        }
        if (df2.is_loaded()) df2.restore_kv_snapshot(draft_, ranks_[0].stream);
        for (auto& rank : ranks_) {
            Q4_CUDA_CHECK(cudaSetDevice(rank.device));
            Q4_CUDA_CHECK(cudaStreamSynchronize(rank.stream));
        }
    }
};

}
