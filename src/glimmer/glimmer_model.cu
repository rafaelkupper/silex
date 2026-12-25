#include "glimmer_model.hpp"

#include "../model_arena.cuh"
#include "../model_safetensors.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

namespace glimmer {

namespace {

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

struct GlimmerArenaBuilder {
    struct Item {
        size_t offset = 0;
        size_t bytes  = 0;
        std::function<void(uint8_t* host_dst)> fill;
        std::function<void(uint8_t* dev_ptr)>  bind;
    };
    std::vector<Item> items;
    size_t cursor = 0;

    size_t reserve(size_t bytes,
                   std::function<void(uint8_t*)> fill,
                   std::function<void(uint8_t*)> bind) {
        size_t off = align256(cursor);
        items.push_back({off, bytes, std::move(fill), std::move(bind)});
        cursor = off + bytes;
        return off;
    }

    void add_f32_vec(std::vector<float>&& vec, const float** dst_ptr) {
        auto sp = std::make_shared<std::vector<float>>(std::move(vec));
        const size_t bytes = sp->size() * sizeof(float);
        reserve(bytes,
                [sp, bytes](uint8_t* dst) { std::memcpy(dst, sp->data(), bytes); },
                [dst_ptr](uint8_t* dev) { *dst_ptr = reinterpret_cast<const float*>(dev); });
    }

    void add_raw_bytes(const uint8_t* src, size_t bytes, const uint8_t** dst_ptr) {
        reserve(bytes,
                [src, bytes](uint8_t* dst) { std::memcpy(dst, src, bytes); },
                [dst_ptr](uint8_t* dev) { *dst_ptr = dev; });
    }

    struct GpuU4Job {
        const uint8_t* w_src  = nullptr;
        const uint8_t* sc_src = nullptr;
        float          s2     = 1.0f;
        int            full_K = 0;
        size_t         row_start = 0;
        size_t         n_rows    = 0;
        int            col_start = 0;
        int            n_cols    = 0;
        size_t         dst_w_off   = 0; // byte offset in out_arena (u4: w_u4, u3: w_lo2)
        size_t         dst_hi1_off = 0; // u3 only: w_hi1 offset
        size_t         dst_s_off   = 0; // byte offset in out_arena
        bool           is_u3       = false;
    };
    std::vector<GpuU4Job> gpu_u4_jobs;

    void add_u4s8_mma(
        size_t rows, size_t cols, float s_out,
        MatU4S8_MMA* target,
        std::function<void(uint4* w_dst, half* s_dst)> packer
    ) {
        const size_t wb = u4s8_mma_w_bytes(rows, cols);
        const size_t sb = u4s8_mma_s_bytes(rows, cols);
        const size_t s_off = align256(wb);
        const size_t total = s_off + sb;
        target->rows  = int(rows);
        target->cols  = int(cols);
        target->s_out = s_out;
        reserve(total,
                [packer, s_off](uint8_t* dst) {
                    packer(reinterpret_cast<uint4*>(dst),
                           reinterpret_cast<half*>(dst + s_off));
                },
                [target, s_off](uint8_t* dev) {
                    target->w_u4   = reinterpret_cast<const uint4*>(dev);
                    target->scales = reinterpret_cast<const half*>(dev + s_off);
                });
    }

    size_t add_u4s8_mma_gpu_reserve(size_t rows, size_t cols, float s_out, MatU4S8_MMA* target) {
        const size_t wb = u4s8_mma_w_bytes(rows, cols);
        const size_t sb = u4s8_mma_s_bytes(rows, cols);
        const size_t s_off = align256(wb);
        const size_t total = s_off + sb;
        target->rows  = int(rows);
        target->cols  = int(cols);
        target->s_out = s_out;
        return reserve(total,
                [](uint8_t*) {},
                [target, s_off](uint8_t* dev) {
                    target->w_u4   = reinterpret_cast<const uint4*>(dev);
                    target->scales = reinterpret_cast<const half*>(dev + s_off);
                });
    }

    void queue_u4s8_gpu_slice(
        const uint8_t* w_src, const uint8_t* sc_src, float s2,
        int full_K, size_t row_start, size_t n_rows, int col_start, int n_cols,
        size_t arena_base_off, size_t total_rows_in_mat, size_t tile_row_offset
    ) {
        const size_t wb_total = u4s8_mma_w_bytes(total_rows_in_mat, size_t(n_cols));
        const size_t s_off    = align256(wb_total);
        const size_t w_sub    = u4s8_mma_w_bytes(tile_row_offset, size_t(n_cols));
        const size_t s_sub    = u4s8_mma_s_bytes(tile_row_offset, size_t(n_cols));
        gpu_u4_jobs.push_back({
            w_src, sc_src, s2, full_K, row_start, n_rows, col_start, n_cols,
            arena_base_off + w_sub, 0, arena_base_off + s_off + s_sub, false
        });
    }

    size_t add_u3s8_mma_gpu_reserve(size_t rows, size_t cols, float s_out, MatU3S8_MMA* target) {
        const size_t b_lo2 = u3s8_mma_lo2_bytes(rows, cols);
        const size_t b_hi1 = u3s8_mma_hi1_bytes(rows, cols);
        const size_t b_sc  = u3s8_mma_s_bytes(rows, cols);
        const size_t hi1_off = align256(b_lo2);
        const size_t s_off   = align256(hi1_off + b_hi1);
        const size_t total   = s_off + b_sc;
        target->rows  = int(rows);
        target->cols  = int(cols);
        target->s_out = s_out;
        return reserve(total,
                [](uint8_t*) {},
                [target, hi1_off, s_off](uint8_t* dev) {
                    target->w_lo2  = reinterpret_cast<const uint4*>(dev);
                    target->w_hi1  = reinterpret_cast<const uint2*>(dev + hi1_off);
                    target->scales = reinterpret_cast<const half*>(dev + s_off);
                });
    }

    void queue_u3s8_gpu_slice(
        const uint8_t* w_src, const uint8_t* sc_src, float s2,
        int full_K, size_t row_start, size_t n_rows, int col_start, int n_cols,
        size_t arena_base_off, size_t total_rows_in_mat
    ) {
        const size_t b_lo2   = u3s8_mma_lo2_bytes(total_rows_in_mat, size_t(n_cols));
        const size_t b_hi1   = u3s8_mma_hi1_bytes(total_rows_in_mat, size_t(n_cols));
        const size_t hi1_off = align256(b_lo2);
        const size_t s_off   = align256(hi1_off + b_hi1);
        gpu_u4_jobs.push_back({
            w_src, sc_src, s2, full_K, row_start, n_rows, col_start, n_cols,
            arena_base_off, arena_base_off + hi1_off, arena_base_off + s_off, true
        });
    }

    void add_nvfp4_mma(
        size_t rows, size_t cols, float s2,
        MatNVFP4_MMA* target,
        std::function<void(uint4* w_dst, uint32_t* s_dst)> packer
    ) {
        const size_t wb = nvfp4_mma_w_bytes(rows, cols);
        const size_t sb = nvfp4_mma_s_bytes(rows, cols);
        const size_t s_off = align256(wb);
        const size_t total = s_off + sb;
        target->rows = int(rows);
        target->cols = int(cols);
        target->s2   = s2;
        reserve(total,
                [packer, s_off](uint8_t* dst) {
                    packer(reinterpret_cast<uint4*>(dst),
                           reinterpret_cast<uint32_t*>(dst + s_off));
                },
                [target, s_off](uint8_t* dev) {
                    target->w_pair = reinterpret_cast<const uint4*>(dev);
                    target->scales = reinterpret_cast<const uint32_t*>(dev + s_off);
                });
    }

    bool upload(int dev_id, uint8_t*& out_arena, size_t& out_bytes, std::string& err) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id));
        const size_t total_bytes = align256(cursor);
        out_bytes = total_bytes;

        cudaError_t ce = cudaMalloc(&out_arena, total_bytes);
        if (ce != cudaSuccess) {
            err = "cudaMalloc(" + std::to_string(total_bytes) + ") failed on GPU " +
                  std::to_string(dev_id) + ": " + cudaGetErrorString(ce);
            return false;
        }

        if (q4::vram_guard_enabled()) {
            uint32_t* d_err = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_err, sizeof(uint32_t)));
            uint32_t arena_errs = q4::test_vram_region_gpu(out_arena, total_bytes, d_err);
            Q4_CUDA_CHECK(cudaFree(d_err));
            if (arena_errs > 0) {
                if (!q4::allow_unverified_vram()) {
                    cudaFree(out_arena);
                    out_arena = nullptr;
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

        // Chunked pinned staging upload (512 MiB window -> fast H2D DMA, modest host RAM!)
        constexpr size_t kStageMax = 512ULL << 20;
        size_t max_item = 0;
        for (const auto& it : items) max_item = std::max(max_item, align256(it.bytes));
        const size_t stage_bytes = std::max(kStageMax, max_item);

        uint8_t* h_stage = nullptr;
        Q4_CUDA_CHECK(cudaHostAlloc(&h_stage, stage_bytes, cudaHostAllocDefault));

        size_t idx = 0;
        while (idx < items.size()) {
            const size_t batch_start_off = items[idx].offset;
            size_t batch_end_off = batch_start_off;
            size_t j = idx;
            while (j < items.size()) {
                const size_t next_end = items[j].offset + items[j].bytes;
                if (next_end - batch_start_off > stage_bytes && j > idx) break;
                batch_end_off = next_end;
                ++j;
            }
            for (size_t k = idx; k < j; ++k) {
                items[k].fill(h_stage + (items[k].offset - batch_start_off));
                items[k].bind(out_arena + items[k].offset);
            }
            Q4_CUDA_CHECK(cudaMemcpy(out_arena + batch_start_off, h_stage,
                                     batch_end_off - batch_start_off, cudaMemcpyHostToDevice));
            idx = j;
        }

        Q4_CUDA_CHECK(cudaFreeHost(h_stage));

        // Fast GPU NVFP4 -> MatU4S8_MMA conversion (7-point MSE or absmax in ~1-2s instead of 108s on CPU!)
        if (!gpu_u4_jobs.empty()) {
            const bool use_mse = u4s8_use_mse_clip();
            constexpr size_t kChunkRows = 4096; // multiple of 16 -> max ~48 MiB GPU scratch
            size_t max_w_b = 0, max_s_b = 0;
            for (const auto& jb : gpu_u4_jobs) {
                const size_t cr = std::min(jb.n_rows, kChunkRows);
                max_w_b = std::max(max_w_b, cr * size_t(jb.n_cols / 2));
                max_s_b = std::max(max_s_b, cr * size_t(jb.n_cols / 16));
            }
            uint8_t *d_wu8 = nullptr, *d_sc = nullptr;
            uint8_t *h_wu8 = nullptr, *h_sc = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_wu8, max_w_b));
            Q4_CUDA_CHECK(cudaMalloc(&d_sc,  max_s_b));
            Q4_CUDA_CHECK(cudaHostAlloc(&h_wu8, max_w_b, cudaHostAllocDefault));
            Q4_CUDA_CHECK(cudaHostAlloc(&h_sc,  max_s_b, cudaHostAllocDefault));

            for (const auto& jb : gpu_u4_jobs) {
                const size_t full_w_stride = size_t(jb.full_K / 2);
                const size_t full_s_stride = size_t(jb.full_K / 16);
                const size_t sub_w_stride  = size_t(jb.n_cols / 2);
                const size_t sub_s_stride  = size_t(jb.n_cols / 16);
                const bool contig = (jb.col_start == 0 && jb.n_cols == jb.full_K);

                for (size_t r0 = 0; r0 < jb.n_rows; r0 += kChunkRows) {
                    const size_t cr = std::min(kChunkRows, jb.n_rows - r0);
                    const size_t wb = cr * sub_w_stride;
                    const size_t sb = cr * sub_s_stride;
                    if (contig) {
                        std::memcpy(h_wu8, jb.w_src  + (jb.row_start + r0) * full_w_stride, wb);
                        std::memcpy(h_sc,  jb.sc_src + (jb.row_start + r0) * full_s_stride, sb);
                    } else {
                        for (size_t rr = 0; rr < cr; ++rr) {
                            const size_t gr = jb.row_start + r0 + rr;
                            std::memcpy(h_wu8 + rr * sub_w_stride, jb.w_src  + gr * full_w_stride + size_t(jb.col_start / 2),  sub_w_stride);
                            std::memcpy(h_sc  + rr * sub_s_stride, jb.sc_src + gr * full_s_stride + size_t(jb.col_start / 16), sub_s_stride);
                        }
                    }
                    Q4_CUDA_CHECK(cudaMemcpy(d_wu8, h_wu8, wb, cudaMemcpyHostToDevice));
                    Q4_CUDA_CHECK(cudaMemcpy(d_sc,  h_sc,  sb, cudaMemcpyHostToDevice));
                    if (jb.is_u3) {
                        uint4* dst_lo2 = reinterpret_cast<uint4*>(out_arena + jb.dst_w_off   + u3s8_mma_lo2_bytes(r0, size_t(jb.n_cols)));
                        uint2* dst_hi1 = reinterpret_cast<uint2*>(out_arena + jb.dst_hi1_off + u3s8_mma_hi1_bytes(r0, size_t(jb.n_cols)));
                        half*  dst_s   = reinterpret_cast<half*> (out_arena + jb.dst_s_off   + u3s8_mma_s_bytes(r0, size_t(jb.n_cols)));
                        const uint32_t grid = uint32_t((cr / 16ULL) * size_t(jb.n_cols / 128));
                        k_convert_raw_nvfp4_to_u3_mse_mma<<<grid, 32>>>(
                            d_wu8, d_sc, jb.s2, int(cr), jb.n_cols, dst_lo2, dst_hi1, dst_s);
                    } else {
                        uint4* dst_w = reinterpret_cast<uint4*>(out_arena + jb.dst_w_off + u4s8_mma_w_bytes(r0, size_t(jb.n_cols)));
                        half*  dst_s = reinterpret_cast<half*> (out_arena + jb.dst_s_off + u4s8_mma_s_bytes(r0, size_t(jb.n_cols)));
                        const uint32_t grid = uint32_t((cr / 16ULL) * size_t(jb.n_cols / 64));
                        k_convert_raw_nvfp4_to_u4s8_mse_mma<<<grid, 32>>>(
                            d_wu8, d_sc, jb.s2, int(cr), jb.n_cols, use_mse, dst_w, dst_s);
                    }
                }
            }
            Q4_CUDA_CHECK(cudaDeviceSynchronize());
            Q4_CUDA_CHECK(cudaFreeHost(h_wu8));
            Q4_CUDA_CHECK(cudaFreeHost(h_sc));
            Q4_CUDA_CHECK(cudaFree(d_wu8));
            Q4_CUDA_CHECK(cudaFree(d_sc));
        }
        return true;
    }
};

struct Nvfp4TensorTriplet {
    const uint8_t* w  = nullptr;
    const uint8_t* sc = nullptr;
    float          s2 = 1.0f;
    int            rows = 0;
    int            cols = 0;
};

bool find_nvfp4_triplet(
    q4::SafetensorsModel& st,
    const std::string& prefix,
    int exp_rows,
    int exp_cols,
    Nvfp4TensorTriplet& out,
    std::string& err
) {
    const q4::StTensorView *tw = nullptr, *ts = nullptr, *ts2 = nullptr;
    if (!q4::st_require(st, prefix + ".weight", tw, err)) return false;
    if (!q4::st_require(st, prefix + ".weight_scale", ts, err)) return false;
    if (!q4::st_require(st, prefix + ".weight_scale_2", ts2, err)) return false;
    if (tw->dtype != q4::StDtype::U8 || tw->shape.size() != 2 ||
        int(tw->shape[0]) != exp_rows || int(tw->shape[1]) != exp_cols / 2 ||
        tw->nbytes != size_t(exp_rows) * size_t(exp_cols / 2)) {
        err = "Unexpected NVFP4 weight shape/dtype/size for " + prefix;
        return false;
    }
    if (ts->dtype != q4::StDtype::F8_E4M3 || ts->shape.size() != 2 ||
        int(ts->shape[0]) != exp_rows || int(ts->shape[1]) != exp_cols / 16 ||
        ts->nbytes != size_t(exp_rows) * size_t(exp_cols / 16)) {
        err = "Unexpected NVFP4 weight_scale shape/dtype/size for " + prefix;
        return false;
    }
    if (!q4::read_st_scalar_f32(ts2, out.s2, err)) return false;
    out.w    = tw->data;
    out.sc   = ts->data;
    out.rows = exp_rows;
    out.cols = exp_cols;
    return true;
}

bool read_norm_vec(
    q4::SafetensorsModel& st,
    const std::string& name,
    size_t count,
    float add_offset,
    std::vector<float>& out,
    std::string& err
) {
    const q4::StTensorView* t = nullptr;
    if (!q4::st_require(st, name, t, err)) return false;
    out.resize(count);
    return q4::read_st_1d_f32(t, count, out.data(), err, add_offset);
}

} // namespace

bool GlimmerModel::load(const std::string& model_dir, int tp_size, int dev0, int dev1, std::string& err) {
    if (tp_size != 1 && tp_size != 2) {
        err = "GlimmerModel supports tp_size=1 or 2";
        return false;
    }
    tp = tp_size;
    nvfp4_mask = []() -> uint32_t {
        const char* e = std::getenv("SILEX_GLIMMER_NVFP4");
        if (!e || !*e) return kNvAll;
        if (std::strcmp(e, "all") == 0 || std::strcmp(e, "full") == 0) return kNvAll;
        if (std::strcmp(e, "hybrid") == 0) return kNvLmHead | kNvOProj | kNvMlpDown | kNvQkvGate;
        if (std::strcmp(e, "off") == 0 || std::strcmp(e, "u4s8") == 0) return 0u;
        return uint32_t(std::strtoul(e, nullptr, 0)) & kNvAll;
    }();
    auto t0 = std::chrono::steady_clock::now();

    if (!st.open(model_dir, err)) return false;

    // 1. Host-resident NVFP4 embed_tokens (0 MiB VRAM!)
    Nvfp4TensorTriplet emb{};
    if (!find_nvfp4_triplet(st, "model.language_model.embed_tokens",
                            GlimmerConfig::kVocab, GlimmerConfig::kEmbd, emb, err)) {
        return false;
    }
    h_emb_u8 = emb.w;
    h_emb_sc = emb.sc;
    h_emb_s2 = emb.s2;

    // 2. Final norm & LM head
    std::vector<float> final_norm_w;
    if (!read_norm_vec(st, "model.language_model.norm.weight",
                       GlimmerConfig::kEmbd, /*add_offset=*/0.0f, final_norm_w, err)) {
        return false;
    }
    Nvfp4TensorTriplet lm_t{};
    if (!find_nvfp4_triplet(st, "lm_head", GlimmerConfig::kVocab, GlimmerConfig::kEmbd, lm_t, err)) {
        return false;
    }

    // 3. Quarantine bad VRAM slabs on each rank
    int devs[2] = {dev0, dev1};
    for (int r = 0; r < tp; ++r) {
        gpu[r].dev_id = devs[r];
        gpu[r].clean_vram_bytes = q4::quarantine_bad_vram(devs[r], gpu[r].quarantined_slabs);
    }

    // 4. Build & upload arena per GPU rank
    constexpr int H     = GlimmerConfig::kEmbd;  // 6656
    constexpr int INTER = GlimmerConfig::kInter; // 19968
    constexpr int QDIM  = GlimmerConfig::kQDim;  // 4096
    constexpr int KVDIM = GlimmerConfig::kKVDim; // 256

    const int q_loc     = QDIM / tp;   // 4096 or 2048
    const int kv_loc    = KVDIM / tp;  // 256 or 128
    const int inter_loc = INTER / tp;  // 19968 or 9984
    const int lm_rows   = GlimmerConfig::kVocab / tp; // 202048 or 101024

    for (int r = 0; r < tp; ++r) {
        GlimmerRankGPU& g = gpu[r];
        g.lm_row_offset = r * lm_rows;
        g.lm_rows       = lm_rows;

        GlimmerArenaBuilder ab;
        for (int il = 0; il < GlimmerConfig::kLayers; ++il) {
            const std::string p = "model.language_model.layers." + std::to_string(il) + ".";
            GlimmerLayerWeightsGPU& lw = g.layers[il];

            // All 4 decoder layer norms are CenteredRMSNorm -> pre-fold +1.0f!
            std::vector<float> v_in, v_pa, v_pf, v_pff;
            if (!read_norm_vec(st, p + "input_layernorm.weight",            H, 1.0f, v_in,  err)) return false;
            if (!read_norm_vec(st, p + "post_attention_layernorm.weight",   H, 1.0f, v_pa,  err)) return false;
            if (!read_norm_vec(st, p + "pre_feedforward_layernorm.weight",  H, 1.0f, v_pf,  err)) return false;
            if (!read_norm_vec(st, p + "post_feedforward_layernorm.weight", H, 1.0f, v_pff, err)) return false;
            ab.add_f32_vec(std::move(v_in),  &lw.input_ln);
            ab.add_f32_vec(std::move(v_pa),  &lw.post_attn_ln);
            ab.add_f32_vec(std::move(v_pf),  &lw.pre_ffn_ln);
            ab.add_f32_vec(std::move(v_pff), &lw.post_ffn_ln);

            // Attention Q, K, V, Gate (row-sliced per rank, fused into 1 MatNVFP4_MMA!)
            Nvfp4TensorTriplet tq, tk, tv, tg, to;
            if (!find_nvfp4_triplet(st, p + "self_attn.q_proj",    QDIM,  H,    tq, err)) return false;
            if (!find_nvfp4_triplet(st, p + "self_attn.k_proj",    KVDIM, H,    tk, err)) return false;
            if (!find_nvfp4_triplet(st, p + "self_attn.v_proj",    KVDIM, H,    tv, err)) return false;
            if (!find_nvfp4_triplet(st, p + "self_attn.gate_proj", QDIM,  H,    tg, err)) return false;
            if (!find_nvfp4_triplet(st, p + "self_attn.o_proj",    H,     QDIM, to, err)) return false;
            if (tq.s2 != tk.s2 || tq.s2 != tv.s2 || tq.s2 != tg.s2) {
                err = "Layer " + std::to_string(il) + " q/k/v/gate weight_scale_2 mismatch!";
                return false;
            }

            const size_t qkvg_rows = size_t(2 * q_loc + 2 * kv_loc);
            const size_t q_off     = size_t(r * q_loc);
            const size_t kv_off    = size_t(r * kv_loc);
            const size_t n_kg64_h  = size_t(H / 64);

            const bool gpu_u4_pack = []() {
                const char* e = std::getenv("SILEX_U4S8_GPU_PACK");
                return (e && *e) ? (std::atoi(e) != 0) : true;
            }();
            if (use_nvfp4(kNvQkvGate)) {
                ab.add_nvfp4_mma(qkvg_rows, H, tq.s2, &lw.qkv_gate_nv,
                    [tq, tk, tv, tg, q_off, kv_off, q_loc, kv_loc, n_kg64_h](uint4* w_dst, uint32_t* s_dst) {
                        size_t mt = 0;
                        auto pack_sub = [&](const Nvfp4TensorTriplet& t, size_t r0, size_t nr) {
                            pack_nvfp4_slice_to_mma_host(
                                t.w, t.sc, H, r0, nr, 0, H,
                                w_dst + mt * n_kg64_h * 32ULL,
                                s_dst + mt * n_kg64_h * 16ULL, 8);
                            mt += nr / 16ULL;
                        };
                        pack_sub(tq, q_off,  size_t(q_loc));
                        pack_sub(tk, kv_off, size_t(kv_loc));
                        pack_sub(tv, kv_off, size_t(kv_loc));
                        pack_sub(tg, q_off,  size_t(q_loc));
                    });
            } else if (gpu_u4_pack) {
                const size_t base = ab.add_u4s8_mma_gpu_reserve(qkvg_rows, H, 1.0f, &lw.qkv_gate);
                ab.queue_u4s8_gpu_slice(tq.w, tq.sc, tq.s2, H, q_off,  size_t(q_loc),  0, H, base, qkvg_rows, 0);
                ab.queue_u4s8_gpu_slice(tk.w, tk.sc, tk.s2, H, kv_off, size_t(kv_loc), 0, H, base, qkvg_rows, size_t(q_loc));
                ab.queue_u4s8_gpu_slice(tv.w, tv.sc, tv.s2, H, kv_off, size_t(kv_loc), 0, H, base, qkvg_rows, size_t(q_loc + kv_loc));
                ab.queue_u4s8_gpu_slice(tg.w, tg.sc, tg.s2, H, q_off,  size_t(q_loc),  0, H, base, qkvg_rows, size_t(q_loc + 2 * kv_loc));
            } else {
                ab.add_u4s8_mma(qkvg_rows, H, 1.0f, &lw.qkv_gate,
                    [tq, tk, tv, tg, q_off, kv_off, q_loc, kv_loc, n_kg64_h](uint4* w_dst, half* s_dst) {
                        size_t mt = 0;
                        auto pack_sub = [&](const Nvfp4TensorTriplet& t, size_t r0, size_t nr) {
                            pack_nvfp4_slice_to_u4s8_host(
                                t.w, t.sc, t.s2, H, r0, nr, 0, H,
                                w_dst + mt * n_kg64_h * 32ULL,
                                s_dst + mt * n_kg64_h * 16ULL, 8);
                            mt += nr / 16ULL;
                        };
                        pack_sub(tq, q_off,  size_t(q_loc));
                        pack_sub(tk, kv_off, size_t(kv_loc));
                        pack_sub(tv, kv_off, size_t(kv_loc));
                        pack_sub(tg, q_off,  size_t(q_loc));
                    });
            }

            // O_proj (column-sliced per rank!)
            const int o_col_off = r * q_loc;
            if (use_nvfp4(kNvOProj)) {
                ab.add_nvfp4_mma(H, q_loc, to.s2, &lw.o_proj_nv,
                    [to, o_col_off, q_loc](uint4* w_dst, uint32_t* s_dst) {
                        pack_nvfp4_slice_to_mma_host(to.w, to.sc, QDIM, 0, H, o_col_off, q_loc, w_dst, s_dst, 8);
                    });
            } else if (gpu_u4_pack) {
                const size_t base = ab.add_u4s8_mma_gpu_reserve(H, q_loc, 1.0f, &lw.o_proj);
                ab.queue_u4s8_gpu_slice(to.w, to.sc, to.s2, QDIM, 0, H, o_col_off, q_loc, base, H, 0);
            } else {
                ab.add_u4s8_mma(H, q_loc, 1.0f, &lw.o_proj,
                    [to, o_col_off, q_loc](uint4* w_dst, half* s_dst) {
                        pack_nvfp4_slice_to_u4s8_host(to.w, to.sc, to.s2, QDIM, 0, H, o_col_off, q_loc, w_dst, s_dst, 8);
                    });
            }

            // MLP Gate, Up (row-sliced per rank) & Down (column-sliced per rank)
            Nvfp4TensorTriplet mg, mu, md;
            if (!find_nvfp4_triplet(st, p + "mlp.gate_proj", INTER, H,     mg, err)) return false;
            if (!find_nvfp4_triplet(st, p + "mlp.up_proj",   INTER, H,     mu, err)) return false;
            if (!find_nvfp4_triplet(st, p + "mlp.down_proj", H,     INTER, md, err)) return false;

            const size_t m_off = size_t(r * inter_loc);
            static const int n_mlp_u3 = []() {
                const char* e = std::getenv("SILEX_GLIMMER_MLP_U3");
                return (e && *e) ? std::clamp(std::atoi(e), 0, GlimmerConfig::kLayers) : 0;
            }();
            const int u3_pad = (GlimmerConfig::kLayers - n_mlp_u3) / 2;
            const bool layer_u3 = (n_mlp_u3 > 0 && !use_nvfp4(kNvMlpGU) && !use_nvfp4(kNvMlpDown) &&
                                   (inter_loc % 128 == 0) && (H % 128 == 0) &&
                                   il >= u3_pad && il < u3_pad + n_mlp_u3);
            lw.mlp_u3 = layer_u3;
            if (layer_u3) {
                const size_t bg = ab.add_u3s8_mma_gpu_reserve(inter_loc, H, 1.0f, &lw.mlp_gate_u3);
                ab.queue_u3s8_gpu_slice(mg.w, mg.sc, mg.s2, H, m_off, inter_loc, 0, H, bg, inter_loc);
                const size_t bu = ab.add_u3s8_mma_gpu_reserve(inter_loc, H, 1.0f, &lw.mlp_up_u3);
                ab.queue_u3s8_gpu_slice(mu.w, mu.sc, mu.s2, H, m_off, inter_loc, 0, H, bu, inter_loc);
                const size_t bd = ab.add_u3s8_mma_gpu_reserve(H, inter_loc, 1.0f, &lw.mlp_down_u3);
                ab.queue_u3s8_gpu_slice(md.w, md.sc, md.s2, INTER, 0, H, int(m_off), inter_loc, bd, H);
            } else {
                if (use_nvfp4(kNvMlpGU)) {
                    ab.add_nvfp4_mma(inter_loc, H, mg.s2, &lw.mlp_gate_nv,
                        [mg, m_off, inter_loc](uint4* w_dst, uint32_t* s_dst) {
                            pack_nvfp4_slice_to_mma_host(mg.w, mg.sc, H, m_off, inter_loc, 0, H, w_dst, s_dst, 8);
                        });
                    ab.add_nvfp4_mma(inter_loc, H, mu.s2, &lw.mlp_up_nv,
                        [mu, m_off, inter_loc](uint4* w_dst, uint32_t* s_dst) {
                            pack_nvfp4_slice_to_mma_host(mu.w, mu.sc, H, m_off, inter_loc, 0, H, w_dst, s_dst, 8);
                        });
                } else if (gpu_u4_pack) {
                    const size_t bg = ab.add_u4s8_mma_gpu_reserve(inter_loc, H, 1.0f, &lw.mlp_gate);
                    ab.queue_u4s8_gpu_slice(mg.w, mg.sc, mg.s2, H, m_off, inter_loc, 0, H, bg, inter_loc, 0);
                    const size_t bu = ab.add_u4s8_mma_gpu_reserve(inter_loc, H, 1.0f, &lw.mlp_up);
                    ab.queue_u4s8_gpu_slice(mu.w, mu.sc, mu.s2, H, m_off, inter_loc, 0, H, bu, inter_loc, 0);
                } else {
                    ab.add_u4s8_mma(inter_loc, H, 1.0f, &lw.mlp_gate,
                        [mg, m_off, inter_loc](uint4* w_dst, half* s_dst) {
                            pack_nvfp4_slice_to_u4s8_host(mg.w, mg.sc, mg.s2, H, m_off, inter_loc, 0, H, w_dst, s_dst);
                        });
                    ab.add_u4s8_mma(inter_loc, H, 1.0f, &lw.mlp_up,
                        [mu, m_off, inter_loc](uint4* w_dst, half* s_dst) {
                            pack_nvfp4_slice_to_u4s8_host(mu.w, mu.sc, mu.s2, H, m_off, inter_loc, 0, H, w_dst, s_dst);
                        });
                }
                if (use_nvfp4(kNvMlpDown)) {
                    ab.add_nvfp4_mma(H, inter_loc, md.s2, &lw.mlp_down_nv,
                        [md, m_off, inter_loc](uint4* w_dst, uint32_t* s_dst) {
                            pack_nvfp4_slice_to_mma_host(md.w, md.sc, INTER, 0, H, int(m_off), inter_loc, w_dst, s_dst, 8);
                        });
                } else if (gpu_u4_pack) {
                    const size_t bd = ab.add_u4s8_mma_gpu_reserve(H, inter_loc, 1.0f, &lw.mlp_down);
                    ab.queue_u4s8_gpu_slice(md.w, md.sc, md.s2, INTER, 0, H, int(m_off), inter_loc, bd, H, 0);
                } else {
                    ab.add_u4s8_mma(H, inter_loc, 1.0f, &lw.mlp_down,
                        [md, m_off, inter_loc](uint4* w_dst, half* s_dst) {
                            pack_nvfp4_slice_to_u4s8_host(md.w, md.sc, md.s2, INTER, 0, H, int(m_off), inter_loc, w_dst, s_dst);
                        });
                }
            }
        }

        // Final norm (raw w, NOT centered) & Sharded LM head (output_multiplier folded into s_out / s2!)
        std::vector<float> fn_copy = final_norm_w;
        ab.add_f32_vec(std::move(fn_copy), &g.final_norm);

        const bool gpu_u4_pack_lm = []() {
            const char* e = std::getenv("SILEX_U4S8_GPU_PACK");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        const size_t lm_r0 = size_t(g.lm_row_offset);
        if (use_nvfp4(kNvLmHead)) {
            ab.add_nvfp4_mma(lm_rows, H, lm_t.s2 * GlimmerConfig::kOutputMult, &g.lm_head_nv,
                [lm_t, lm_r0, lm_rows](uint4* w_dst, uint32_t* s_dst) {
                    pack_nvfp4_slice_to_mma_host(lm_t.w, lm_t.sc, H, lm_r0, lm_rows, 0, H, w_dst, s_dst, 8);
                });
        } else if (gpu_u4_pack_lm) {
            const size_t blm = ab.add_u4s8_mma_gpu_reserve(lm_rows, H, GlimmerConfig::kOutputMult, &g.lm_head);
            ab.queue_u4s8_gpu_slice(lm_t.w, lm_t.sc, lm_t.s2, H, lm_r0, lm_rows, 0, H, blm, lm_rows, 0);
        } else {
            ab.add_u4s8_mma(lm_rows, H, GlimmerConfig::kOutputMult, &g.lm_head,
                [lm_t, lm_r0, lm_rows](uint4* w_dst, half* s_dst) {
                    pack_nvfp4_slice_to_u4s8_host(lm_t.w, lm_t.sc, lm_t.s2, H, lm_r0, lm_rows, 0, H, w_dst, s_dst, 8);
                });
        }

        // GPU-resident NVFP4 embed_tokens (~0.70 GiB) for zero-CPU graph-internal embedding lookup!
        g.d_emb_s2 = emb.s2;
        ab.add_raw_bytes(emb.w,  size_t(GlimmerConfig::kVocab) * size_t(H / 2),  &g.d_emb_u8);
        ab.add_raw_bytes(emb.sc, size_t(GlimmerConfig::kVocab) * size_t(H / 16), &g.d_emb_sc);

        if (!ab.upload(g.dev_id, g.vram_arena, g.vram_bytes, err)) {
            destroy();
            return false;
        }
        int n_u3_loaded = 0;
        for (int il = 0; il < GlimmerConfig::kLayers; ++il) n_u3_loaded += g.layers[il].mlp_u3 ? 1 : 0;
        const char* mode_str = (nvfp4_mask == kNvAll) ? "NVFP4 FP16-MMA"
                             : (nvfp4_mask == 0u)     ? "U4xS8 INT8-TC"
                                                      : "Hybrid NVFP4+U4xS8";
        std::fprintf(stderr, "[glimmer] GPU%d: uploaded %.2f GiB %s arena (mask=0x%x, mlp_u3=%d/52, 52L + LM head)\n",
                     g.dev_id, g.vram_bytes / 1073741824.0, mode_str, nvfp4_mask, n_u3_loaded);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[glimmer] Loaded Muse-Glimmer-1.5-30B-NVFP4 (TP=%d) in %.2f s\n", tp, sec);
    return true;
}

void GlimmerModel::destroy() {
    for (int r = 0; r < tp; ++r) {
        GlimmerRankGPU& g = gpu[r];
        if (g.vram_arena || !g.quarantined_slabs.empty()) {
            cudaSetDevice(g.dev_id);
        }
        if (g.vram_arena) {
            cudaFree(g.vram_arena);
            g.vram_arena = nullptr;
            g.vram_bytes = 0;
        }
        for (void* p : g.quarantined_slabs) cudaFree(p);
        g.quarantined_slabs.clear();
    }
    st.close();
}

void GlimmerModel::lookup_token_embd_raw(int32_t tok, float* out_f32) const {
    constexpr int H = GlimmerConfig::kEmbd;
    if (tok < 0 || tok >= GlimmerConfig::kVocab || !h_emb_u8) {
        std::memset(out_f32, 0, sizeof(float) * H);
        return;
    }
    const auto& fp8 = q4::fp8_e4m3_lut();
    const uint8_t* rp = h_emb_u8 + size_t(tok) * size_t(H / 2);
    const uint8_t* sp = h_emb_sc + size_t(tok) * size_t(H / 16);
    const float s2 = h_emb_s2;
    for (int g = 0; g < H / 16; ++g) {
        const float sc = fp8[sp[g]] * s2;
        const uint8_t* gp = rp + g * 8;
        float* op = out_f32 + g * 16;
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = gp[i];
            op[2 * i + 0] = q4::e2m1_nibble_to_f32(b & 0xFu) * sc;
            op[2 * i + 1] = q4::e2m1_nibble_to_f32(b >> 4)   * sc;
        }
    }
}

void GlimmerModel::lookup_token_embd_normed(int32_t tok, float* out_f32) const {
    constexpr int H = GlimmerConfig::kEmbd;
    lookup_token_embd_raw(tok, out_f32);
    double ss = 0.0;
    for (int i = 0; i < H; ++i) ss += double(out_f32[i]) * double(out_f32[i]);
    const float inv_rms = float(1.0 / std::sqrt(ss / double(H) + double(GlimmerConfig::kRmsEps)));
    for (int i = 0; i < H; ++i) out_f32[i] *= inv_rms;
}

} // namespace glimmer
