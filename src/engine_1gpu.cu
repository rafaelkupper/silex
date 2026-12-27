#include "engine_1gpu.hpp"
#include "kernels_ragged.cuh"
#include "kernels_tc.cuh"
#include "model_arena.cuh"
#include "model_common.hpp"
#include "model_safetensors.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <thread>

namespace q4 {

namespace {

inline void convert_gguf_rows_to_soa_q8(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    unpack_gguf_rows_to_soa_q8_fatal(t, start_row, n_rows, cols, dst_qs, dst_d);
}

template <typename T>
void alloc_dev(T** ptr, size_t count) {
    Q4_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    Q4_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
}

inline int tap_index_for_layer_1gpu(int il) {
    for (int i = 0; i < DFlash2Drafter::kNumTaps; ++i) {
        if (DFlash2Drafter::kTapLayers[i] == il) return i;
    }
    return -1;
}

static_assert(kQwenPrefixPageSize == kKvPageSize, "prefix page size must match KV page size");
static_assert(QwenCheckpointLayout<1>::kPleHistElems == Qwen4Config::kPleHistLen * Qwen4Config::kHCDim,
              "TP=1 PLE history layout mismatch");
static_assert(QwenCheckpointLayout<1>::kGdnConvLayerElems == 3 * 8192,
              "TP=1 GDN conv layout mismatch");
static_assert(QwenCheckpointLayout<1>::kGdnSsmLayerElems ==
                  Qwen4Config::kSsmVHeads * Qwen4Config::kSsmStateDim * Qwen4Config::kSsmStateDim,
              "TP=1 GDN SSM layout mismatch");
static_assert(QwenCheckpointLayout<1>::kIdxTailLayerElems == 4 * kIdxDim,
              "TP=1 indexer tail layout mismatch");

} // namespace

// =============================================================================
// Qwen4Model1GPU Loader (Native IQ4_XS + Q4_K MoE + Universal Q8_0 Dense!)
// =============================================================================

bool Qwen4Model1GPU::load(
    const std::string& trunk_path, const std::string& ple_path,
    const std::string& cvec_path, float cvec_alpha, int gpu_id, std::string& err
) {
    if (SafetensorsModel::is_safetensors_path(trunk_path)) {
        return load_safetensors(trunk_path, ple_path, cvec_path, cvec_alpha, gpu_id, err);
    }
    auto t0 = std::chrono::steady_clock::now();
    dev_id = gpu_id;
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

    const GgufTensor* t_embd = require_gguf_tensor(trunk_gguf, "token_embd.weight", err, Qwen4Config::kEmbd, Qwen4Config::kVocab);
    const GgufTensor* t_ple  = require_gguf_tensor(ple_gguf, "per_layer_token_embd.weight", err, Qwen4Config::kPleHeadDim);
    const GgufTensor* t_out  = require_gguf_tensor(trunk_gguf, "output.weight", err, Qwen4Config::kEmbd, Qwen4Config::kVocab);
    const GgufTensor* t_oh_n = req(trunk_gguf, "output_hc_norm.weight");
    const GgufTensor* t_oh_d = req(trunk_gguf, "output_hc_down.weight");
    const GgufTensor* t_oh_u = req(trunk_gguf, "output_hc_up.weight");
    if (!t_embd || !t_ple || !t_out || !t_oh_n || !t_oh_d || !t_oh_u) return false;
    if (!is_supported_embd_type(t_embd->type)) {
        err = std::string("Unsupported token_embd.weight type: ") + ggml_type_info(t_embd->type).name;
        return false;
    }
    if (t_ple->type != GgmlType::Q8_0) {
        err = "per_layer_token_embd.weight must be Q8_0 (pass the Q8_0 PLE shard, e.g. Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf)";
        return false;
    }
    const uint64_t ple_total_rows = ple_head_offset[15] + ple_head_vocab[15];
    if (!check_gguf_tensor_bytes(t_ple, ple_total_rows * (Qwen4Config::kPleHeadDim / 32) * sizeof(BlockQ8_0), err)) {
        return false;
    }
    if (!check_gguf_tensor_bytes(t_oh_n, 8192ULL * sizeof(float), err)) return false;

    h_token_embd_raw = t_embd->data;
    token_embd_type  = t_embd->type;
    h_ple_table      = reinterpret_cast<const BlockQ8_0*>(t_ple->data);

    ::madvise(const_cast<uint8_t*>(t_embd->data), t_embd->nbytes, MADV_WILLNEED);
    ::madvise(const_cast<uint8_t*>(t_ple->data),  t_ple->nbytes,  MADV_WILLNEED);

    // Unified VRAM arena builder (shared with model.cu via model_arena.cuh!)
    quarantine_bad_vram(dev_id, quarantined_slabs);
    ArenaBuilder ab;

    const bool env_no_q6k = []() {
        const char* e = std::getenv("SILEX_NO_Q6K");
        return (e && *e && std::atoi(e) != 0);
    }();
    const bool env_q6k_hc = []() {
        const char* e = std::getenv("SILEX_Q6K_HC");
        return (e && *e && std::atoi(e) != 0);
    }();
    const GgufTensor* t0_hcu = trunk_gguf.find("blk.0.hc_attn_up.weight");
    is_q6k_lm = (!env_no_q6k && t_out->type == GgmlType::Q6_K);
    is_q6k_hc = (!env_no_q6k && env_q6k_hc && t0_hcu && t0_hcu->type == GgmlType::Q6_K);
    dense_q41_mask = silex_dense_q41_mask(/*is_q4_moe=*/true);

    // Output HC + full LM head [248320, 2048] (native MatQ6_K_SOA when Q6_K: faster + saves ~188 MiB VRAM!)
    ab.add_raw(t_oh_n->data, t_oh_n->nbytes, &out_hc_norm);
    ab.add_q8_tensor(t_oh_d, 0, 256, 8192, &out_hc_down);
    if (!ab.add_hc_up_transposed(t_oh_u, is_q6k_hc, &out_hc_up_t, &out_hc_up_q6k, err)) return false;
    if (is_q6k_lm) {
        if (!ab.add_q6k_rows_mt(t_out, 0, Qwen4Config::kVocab, 2048, &lm_head_q6k, err)) return false;
    } else {
        ab.add_q8_tensor(t_out, 0, Qwen4Config::kVocab, 2048, &lm_head_full);
    }

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        auto& lw = layers[il];

        auto add_hc = [&](const std::string& kind, const float** norm_d, MatQ8_0* down_d,
                          MatQ8_0* up_d, MatQ6_K_SOA* up_q6k_d) -> bool {
            const GgufTensor* tn = req(trunk_gguf, p + "hc_" + kind + "_norm.weight");
            const GgufTensor* td = req(trunk_gguf, p + "hc_" + kind + "_down.weight");
            const GgufTensor* ti = req(trunk_gguf, p + "hc_" + kind + "_inject.weight");
            const GgufTensor* tu = req(trunk_gguf, p + "hc_" + kind + "_up.weight");
            if (!tn || !td || !ti || !tu) return false;
            if (!check_gguf_tensor_bytes(tn, 8192ULL * sizeof(float), err)) return false;
            ab.add_raw(tn->data, tn->nbytes, norm_d);
            ab.add_q8_custom(260, 8192, down_d, [td, ti](int8_t* qs, uint16_t* d) {
                convert_gguf_rows_to_soa_q8(td, 0, 256, 8192, qs, d);
                convert_gguf_rows_to_soa_q8(ti, 0, 4,   8192, qs + 256ULL * 8192, d + 256ULL * 256);
            });
            return ab.add_hc_up_transposed(tu, is_q6k_hc, up_d, up_q6k_d, err);
        };
        if (!add_hc("attn", &lw.hc_attn_norm, &lw.hc_attn_down_inj, &lw.hc_attn_up_t, &lw.hc_attn_up_q6k)) return false;
        if (!add_hc("ffn",  &lw.hc_ffn_norm,  &lw.hc_ffn_down_inj,  &lw.hc_ffn_up_t,  &lw.hc_ffn_up_q6k))  return false;

        if (il == Qwen4Config::kPleLayer) {
            const GgufTensor* tpk = req(trunk_gguf, p + "ple_key.weight");
            const GgufTensor* tpv = req(trunk_gguf, p + "ple_value.weight");
            const GgufTensor* tnk = req(trunk_gguf, p + "ple_norm_key.weight");
            const GgufTensor* tnq = req(trunk_gguf, p + "ple_norm_query.weight");
            const GgufTensor* tnc = req(trunk_gguf, p + "ple_norm_conv.weight");
            const GgufTensor* tcv = req(trunk_gguf, p + "ple_conv1d.weight");
            if (!tpk || !tpv || !tnk || !tnq || !tnc || !tcv) return false;
            if (!check_gguf_tensor_bytes(tnk, 8192ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tnq, 8192ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tnc, 8192ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tcv, 8192ULL * 4 * sizeof(uint16_t), err)) return false;
            ab.add_q8_custom(10240, 2048, &lw.ple_key_val, [tpk, tpv](int8_t* qs, uint16_t* d) {
                convert_gguf_rows_to_soa_q8(tpk, 0, 8192, 2048, qs, d);
                convert_gguf_rows_to_soa_q8(tpv, 0, 2048, 2048, qs + 8192ULL * 2048, d + 8192ULL * 64);
            });
            ab.add_raw(tnk->data, tnk->nbytes, &lw.ple_norm_key);
            ab.add_raw(tnq->data, tnq->nbytes, &lw.ple_norm_query);
            ab.add_raw(tnc->data, tnc->nbytes, &lw.ple_norm_conv);
            ab.add_raw(tcv->data, tcv->nbytes, &lw.ple_conv1d);
        }

        if (!Qwen4Config::is_qsa(il)) {
            const GgufTensor* tqkv = req(trunk_gguf, p + "attn_qkv.weight");
            const GgufTensor* tg   = req(trunk_gguf, p + "attn_gate.weight");
            const GgufTensor* ta   = req(trunk_gguf, p + "ssm_alpha.weight");
            const GgufTensor* tb   = req(trunk_gguf, p + "ssm_beta.weight");
            const GgufTensor* tsa  = req(trunk_gguf, p + "ssm_a");
            const GgufTensor* tsdt = req(trunk_gguf, p + "ssm_dt.bias");
            const GgufTensor* tsc  = req(trunk_gguf, p + "ssm_conv1d.weight");
            const GgufTensor* tsn  = req(trunk_gguf, p + "ssm_norm.weight");
            const GgufTensor* tso  = req(trunk_gguf, p + "ssm_out.weight");
            if (!tqkv || !tg || !ta || !tb || !tsa || !tsdt || !tsc || !tsn || !tso) return false;
            if (!check_gguf_tensor_bytes(tsa,  32ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tsdt, 32ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tsc,  8192ULL * 4 * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tsn,  128ULL * sizeof(float), err)) return false;

            if (dense_q41_mask & 1) {
                ab.add_q41_custom(12352, 2048, &lw.gdn_in_proj_q41, [tqkv, tg, ta, tb](float* dst) {
                    dequant_gguf_rows_to_f32_fatal(tqkv, 0, 8192, 2048, dst);
                    dequant_gguf_rows_to_f32_fatal(tg,   0, 4096, 2048, dst + 8192ULL * 2048);
                    dequant_gguf_rows_to_f32_fatal(ta,   0, 32,   2048, dst + 12288ULL * 2048);
                    dequant_gguf_rows_to_f32_fatal(tb,   0, 32,   2048, dst + 12320ULL * 2048);
                });
            } else {
                ab.add_q8_custom(12352, 2048, &lw.gdn_in_proj, [tqkv, tg, ta, tb](int8_t* qs, uint16_t* d) {
                    convert_gguf_rows_to_soa_q8(tqkv, 0, 8192, 2048, qs,                   d);
                    convert_gguf_rows_to_soa_q8(tg,   0, 4096, 2048, qs + 8192ULL * 2048,  d + 8192ULL * 64);
                    convert_gguf_rows_to_soa_q8(ta,   0, 32,   2048, qs + 12288ULL * 2048, d + 12288ULL * 64);
                    convert_gguf_rows_to_soa_q8(tb,   0, 32,   2048, qs + 12320ULL * 2048, d + 12320ULL * 64);
                });
            }
            ab.add_raw(tsa->data,  tsa->nbytes,  &lw.ssm_a);
            ab.add_raw(tsdt->data, tsdt->nbytes, &lw.ssm_dt);
            ab.add_raw(tsc->data,  tsc->nbytes,  &lw.ssm_conv);
            ab.add_raw(tsn->data,  tsn->nbytes,  &lw.ssm_norm);
            if (dense_q41_mask & 2) {
                ab.add_q41_tensor(tso, 0, 2048, 4096, &lw.ssm_out_q41);
            } else {
                ab.add_q8_tensor(tso, 0, 2048, 4096, &lw.ssm_out);
            }
        } else {
            const GgufTensor* tq  = req(trunk_gguf, p + "attn_q.weight");
            const GgufTensor* tk  = req(trunk_gguf, p + "attn_k.weight");
            const GgufTensor* tv  = req(trunk_gguf, p + "attn_v.weight");
            const GgufTensor* tqn = req(trunk_gguf, p + "attn_q_norm.weight");
            const GgufTensor* tkn = req(trunk_gguf, p + "attn_k_norm.weight");
            const GgufTensor* to  = req(trunk_gguf, p + "attn_output.weight");
            if (!tq || !tk || !tv || !tqn || !tkn || !to) return false;
            if (!check_gguf_tensor_bytes(tqn, 256ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(tkn, 256ULL * sizeof(float), err)) return false;

            const GgufTensor* t_iq  = req(trunk_gguf, p + "indexer.q_proj.weight");
            const GgufTensor* t_ik  = req(trunk_gguf, p + "indexer.k_proj.weight");
            const GgufTensor* t_iqn = req(trunk_gguf, p + "indexer.q_norm.weight");
            const GgufTensor* t_ikn = req(trunk_gguf, p + "indexer.k_norm.weight");
            if (!t_iq || !t_ik || !t_iqn || !t_ikn) return false;
            if (!check_gguf_tensor_bytes(t_iqn, 128ULL * sizeof(float), err) ||
                !check_gguf_tensor_bytes(t_ikn, 128ULL * sizeof(float), err)) return false;
            if (dense_q41_mask & 4) {
                ab.add_q41_custom(9856, 2048, &lw.qsa_qkv_idx_proj_q41, [tq, tk, tv, t_iq, t_ik](float* dst) {
                    dequant_gguf_rows_to_f32_fatal(tq,   0, 8192, 2048, dst);
                    dequant_gguf_rows_to_f32_fatal(tk,   0, 512,  2048, dst + 8192ULL * 2048);
                    dequant_gguf_rows_to_f32_fatal(tv,   0, 512,  2048, dst + 8704ULL * 2048);
                    dequant_gguf_rows_to_f32_fatal(t_iq, 0, 512,  2048, dst + 9216ULL * 2048);
                    dequant_gguf_rows_to_f32_fatal(t_ik, 0, 128,  2048, dst + 9728ULL * 2048);
                });
            } else {
                ab.add_q8_custom(9856, 2048, &lw.qsa_qkv_idx_proj, [tq, tk, tv, t_iq, t_ik](int8_t* qs, uint16_t* d) {
                    convert_gguf_rows_to_soa_q8(tq,   0, 8192, 2048, qs,                  d);
                    convert_gguf_rows_to_soa_q8(tk,   0, 512,  2048, qs + 8192ULL * 2048, d + 8192ULL * 64);
                    convert_gguf_rows_to_soa_q8(tv,   0, 512,  2048, qs + 8704ULL * 2048, d + 8704ULL * 64);
                    convert_gguf_rows_to_soa_q8(t_iq, 0, 512,  2048, qs + 9216ULL * 2048, d + 9216ULL * 64);
                    convert_gguf_rows_to_soa_q8(t_ik, 0, 128,  2048, qs + 9728ULL * 2048, d + 9728ULL * 64);
                });
            }
            ab.add_raw(tqn->data, tqn->nbytes, &lw.attn_q_norm);
            ab.add_raw(tkn->data, tkn->nbytes, &lw.attn_k_norm);
            if (dense_q41_mask & 8) {
                ab.add_q41_tensor(to, 0, 2048, 4096, &lw.attn_output_q41);
            } else {
                ab.add_q8_tensor(to, 0, 2048, 4096, &lw.attn_output);
            }
            ab.add_raw(t_iqn->data, t_iqn->nbytes, &lw.idx_q_norm);
            ab.add_raw(t_ikn->data, t_ikn->nbytes, &lw.idx_k_norm);
        }

        // MoE router + ALL 256 experts in native IQ4_XS (gate+up) and Q4_K (down)
        const GgufTensor* tgi = req(trunk_gguf, p + "ffn_gate_inp.weight");
        const GgufTensor* tge = req(trunk_gguf, p + "ffn_gate_exps.weight");
        const GgufTensor* tue = req(trunk_gguf, p + "ffn_up_exps.weight");
        const GgufTensor* tde = req(trunk_gguf, p + "ffn_down_exps.weight");
        if (!tgi || !tge || !tue || !tde) return false;
        if (tge->type != GgmlType::IQ4_XS || tue->type != GgmlType::IQ4_XS || tde->type != GgmlType::Q4_K) {
            err = "1-GPU UD-IQ4_XS mode requires IQ4_XS gate/up_exps and Q4_K down_exps";
            return false;
        }
        if (!check_gguf_tensor_bytes(tgi, 256ULL * 2048 * sizeof(float), err) ||
            !check_gguf_tensor_bytes(tge, 256ULL * 512 * 8 * sizeof(BlockIQ4_XS), err) ||
            !check_gguf_tensor_bytes(tue, 256ULL * 512 * 8 * sizeof(BlockIQ4_XS), err) ||
            !check_gguf_tensor_bytes(tde, 256ULL * 2048 * 2 * sizeof(BlockQ4_K), err)) return false;
        ab.add_raw(tgi->data, tgi->nbytes, &lw.ffn_gate_inp);
        ab.add_q8_tensor(tgi, 0, 256, 2048, &lw.ffn_gate_inp_q8);
        ab.add_iq4_custom(256ULL * 1024ULL, 2048, &lw.moe_gate_up_iq4,
            [tge, tue](uint8_t* qs, uint16_t* dl) {
                const BlockIQ4_XS* g_all = reinterpret_cast<const BlockIQ4_XS*>(tge->data);
                const BlockIQ4_XS* u_all = reinterpret_cast<const BlockIQ4_XS*>(tue->data);
                std::thread workers[8];
                for (int tid = 0; tid < 8; ++tid) {
                    workers[tid] = std::thread([&, tid]() {
                        for (int e = tid * 32; e < (tid + 1) * 32; ++e) {
                            const BlockIQ4_XS* eg = g_all + size_t(e) * 512ULL * 8ULL;
                            const BlockIQ4_XS* eu = u_all + size_t(e) * 512ULL * 8ULL;
                            uint8_t*  dq = qs + size_t(e) * 1024ULL * 1024ULL;
                            uint16_t* dd = dl + size_t(e) * 1024ULL * 64ULL;
                            for (int r = 0; r < 512; ++r) {
                                pack_iq4_xs_row_prmt(eg + r * 8, 2048, dq + (size_t(r) * 2 + 0) * 1024, dd + (size_t(r) * 2 + 0) * 64);
                                pack_iq4_xs_row_prmt(eu + r * 8, 2048, dq + (size_t(r) * 2 + 1) * 1024, dd + (size_t(r) * 2 + 1) * 64);
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();
            });
        ab.add_q4k_custom(256ULL * 2048ULL, 512, &lw.moe_down_q4k,
            [tde](uint8_t* qs, uint32_t* dm) {
                const BlockQ4_K* d_all = reinterpret_cast<const BlockQ4_K*>(tde->data);
                std::thread workers[8];
                for (int tid = 0; tid < 8; ++tid) {
                    workers[tid] = std::thread([&, tid]() {
                        const size_t r0 = size_t(tid) * 32ULL * 2048ULL;
                        const size_t r1 = size_t(tid + 1) * 32ULL * 2048ULL;
                        for (size_t row = r0; row < r1; ++row) {
                            pack_q4_k_row_hw16(d_all + row * 2, 512, qs + row * 256, dm + row * 16);
                        }
                    });
                }
                for (auto& w : workers) w.join();
            });

        // Shared expert
        const GgufTensor* tsg  = req(trunk_gguf, p + "ffn_gate_shexp.weight");
        const GgufTensor* tsu  = req(trunk_gguf, p + "ffn_up_shexp.weight");
        const GgufTensor* tsd  = req(trunk_gguf, p + "ffn_down_shexp.weight");
        const GgufTensor* tsgi = req(trunk_gguf, p + "ffn_gate_inp_shexp.weight");
        if (!tsg || !tsu || !tsd || !tsgi) return false;
        if (!check_gguf_tensor_bytes(tsgi, 2048ULL * sizeof(float), err)) return false;
        if (dense_q41_mask & 16) {
            ab.add_q41_custom(1024, 2048, &lw.ffn_gate_up_shexp_q41, [tsg, tsu](float* dst) {
                std::vector<float> gf(512ULL * 2048), uf(512ULL * 2048);
                dequant_gguf_rows_to_f32_fatal(tsg, 0, 512, 2048, gf.data());
                dequant_gguf_rows_to_f32_fatal(tsu, 0, 512, 2048, uf.data());
                for (int r = 0; r < 512; ++r) {
                    std::memcpy(dst + (size_t(r) * 2 + 0) * 2048, gf.data() + size_t(r) * 2048, 2048 * sizeof(float));
                    std::memcpy(dst + (size_t(r) * 2 + 1) * 2048, uf.data() + size_t(r) * 2048, 2048 * sizeof(float));
                }
            });
        } else {
            ab.add_q8_custom(1024, 2048, &lw.ffn_gate_up_shexp, [tsg, tsu](int8_t* qs, uint16_t* d) {
                std::vector<int8_t> gq(512 * 2048), uq(512 * 2048);
                std::vector<uint16_t> gd(512 * 64), ud(512 * 64);
                convert_gguf_rows_to_soa_q8(tsg, 0, 512, 2048, gq.data(), gd.data());
                convert_gguf_rows_to_soa_q8(tsu, 0, 512, 2048, uq.data(), ud.data());
                for (int r = 0; r < 512; ++r) {
                    std::memcpy(qs + (size_t(r) * 2 + 0) * 2048, gq.data() + size_t(r) * 2048, 2048);
                    std::memcpy(d  + (size_t(r) * 2 + 0) * 64,   gd.data() + size_t(r) * 64,   64 * 2);
                    std::memcpy(qs + (size_t(r) * 2 + 1) * 2048, uq.data() + size_t(r) * 2048, 2048);
                    std::memcpy(d  + (size_t(r) * 2 + 1) * 64,   ud.data() + size_t(r) * 64,   64 * 2);
                }
            });
        }
        ab.add_q8_tensor(tsd, 0, 2048, 512, &lw.ffn_down_shexp);
        ab.add_raw(tsgi->data, tsgi->nbytes, &lw.ffn_gate_inp_shexp);

        if (has_cvec) {
            const GgufTensor* tcv = cvec_gguf.find("direction." + std::to_string(il));
            if (tcv) ab.add_raw(tcv->data, tcv->nbytes, &lw.cvec_dir);
        }
    }

    // Parallel verified VRAM upload overlapped with 4-thread PLE RAM prefault
    bool upload_ok = false;
    std::string upload_err;
    std::thread th_up([&] { upload_ok = ab.upload(dev_id, &vram_arena, &vram_bytes, upload_err); });
    std::thread th_pf([&] { prefault_host_mmap_mt(t_ple->data, t_ple->nbytes, 4); });
    th_up.join();
    th_pf.join();
    if (!upload_ok) {
        err = upload_err;
        destroy();
        return false;
    }

    // Zero-copy sub-views of fused qsa_qkv_idx_proj [9856, 2048] -> qsa_qkv_proj [9216] + idx_qk_proj [640]
    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        if (Qwen4Config::is_qsa(il)) {
            auto& lw = layers[il];
            if (dense_q41_mask & 4) {
                lw.qsa_qkv_proj_q41 = lw.qsa_qkv_idx_proj_q41;
                lw.qsa_qkv_proj_q41.rows = 9216;
                lw.idx_qk_proj_q41.w_pair = lw.qsa_qkv_idx_proj_q41.w_pair + size_t(9216 / 16) * (2048 / 64) * 32;
                lw.idx_qk_proj_q41.dm     = lw.qsa_qkv_idx_proj_q41.dm     + size_t(9216 / 16) * (2048 / 32) * 16;
                lw.idx_qk_proj_q41.rows   = 640;
                lw.idx_qk_proj_q41.cols   = 2048;
            } else {
                lw.qsa_qkv_proj = lw.qsa_qkv_idx_proj;
                lw.idx_qk_proj.qs = lw.qsa_qkv_idx_proj.qs + 9216ULL * 2048;
                lw.idx_qk_proj.d  = lw.qsa_qkv_idx_proj.d  + 9216ULL * 64;
            }
        }
    }

    size_t free_b = 0, tot_b = 0;
    Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex-1gpu] Loaded UD-IQ4_XS EP=1/TP=1 on GPU%d (dense_q41=0x%x) in %.2f s | weights=%.2f GiB, free=%.2f GiB | q6k_lm=%d q6k_hc=%d\n",
                dev_id, dense_q41_mask, sec, vram_bytes / 1073741824.0, free_b / 1073741824.0, int(is_q6k_lm), int(is_q6k_hc));
    return true;
}

void Qwen4Model1GPU::destroy() {
    cudaSetDevice(dev_id);
    if (vram_arena) {
        cudaFree(vram_arena);
        vram_arena = nullptr;
        vram_bytes = 0;
    }
    for (void* p : quarantined_slabs) cudaFree(p);
    quarantined_slabs.clear();
    trunk_gguf.close();
    trunk_st.close();
    fp8_ple = {};
    ple_gguf.close();
    cvec_gguf.close();
}

bool Qwen4Model1GPU::load_safetensors(
    const std::string& st_path, const std::string& ple_path,
    const std::string& cvec_path, float cvec_alpha, int gpu_id, std::string& err
) {
    auto t0 = std::chrono::steady_clock::now();
    dev_id = gpu_id;
    if (!trunk_st.open(st_path, err)) return false;

    const bool use_gguf_ple = (!ple_path.empty() && !SafetensorsModel::is_safetensors_path(ple_path));
    const GgufTensor* t_ple_gguf = nullptr;
    if (use_gguf_ple) {
        if (!ple_gguf.open(ple_path, err)) return false;
        t_ple_gguf = require_gguf_tensor(ple_gguf, "per_layer_token_embd.weight", err, Qwen4Config::kPleHeadDim);
        if (!t_ple_gguf) return false;
        if (t_ple_gguf->type != GgmlType::Q8_0) {
            err = "per_layer_token_embd.weight must be Q8_0";
            return false;
        }
        const uint64_t ple_total_rows = ple_head_offset[15] + ple_head_vocab[15];
        if (!check_gguf_tensor_bytes(t_ple_gguf, ple_total_rows * (Qwen4Config::kPleHeadDim / 32) * sizeof(BlockQ8_0), err)) {
            return false;
        }
        h_ple_table = reinterpret_cast<const BlockQ8_0*>(t_ple_gguf->data);
        ::madvise(const_cast<uint8_t*>(t_ple_gguf->data), t_ple_gguf->nbytes, MADV_WILLNEED);
    } else {
        h_ple_table = nullptr;
        if (!st_load_fp8_ple_table(trunk_st, fp8_ple, err)) return false;
    }

    has_cvec = false;
    cvec_scale = cvec_alpha;
    if (!cvec_path.empty()) {
        if (!cvec_gguf.open(cvec_path, err)) return false;
        has_cvec = true;
    }

    const StTensorView *t_embd = nullptr, *t_out = nullptr, *t_oh_d = nullptr, *t_oh_u = nullptr;
    if (!st_require(trunk_st, "model.language_model.embed_tokens.weight", t_embd, err)) return false;
    if (!st_require(trunk_st, "lm_head.weight", t_out, err)) return false;
    if (!st_require(trunk_st, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", t_oh_d, err)) return false;
    if (!st_require(trunk_st, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", t_oh_u, err)) return false;

    h_token_embd_raw = t_embd->data;
    token_embd_type  = (t_embd->dtype == StDtype::BF16) ? GgmlType::BF16
                     : (t_embd->dtype == StDtype::F16)  ? GgmlType::F16
                     : GgmlType::F32;
    ::madvise(const_cast<uint8_t*>(t_embd->data), t_embd->nbytes, MADV_WILLNEED);

    quarantine_bad_vram(dev_id, quarantined_slabs);
    ArenaBuilder ab;

    const bool no_q6k_lm = []() {
        const char* e = std::getenv("SILEX_NO_Q6K");
        return (e && *e && std::atoi(e) != 0);
    }();
    is_nvfp4_moe   = true;
    is_q6k_lm      = !no_q6k_lm;
    is_q6k_hc      = false;
    dense_q41_mask = silex_dense_q41_mask(/*is_q4_moe=*/true);

    if (!st_add_f32_vec(ab, trunk_st, "model.language_model.hyper_connection_mixer.hc_norm.weight",
                        8192, &out_hc_norm, err, 1.0f)) return false;
    ab.add_st_q8_tensor(t_oh_d, 0, 256, 8192, &out_hc_down);
    ab.add_hc_up_transposed_st(t_oh_u, &out_hc_up_t);
    if (is_q6k_lm) {
        st_add_q6k_rows_mt(ab, t_out, 0, Qwen4Config::kVocab, 2048, &lm_head_q6k);
    } else {
        st_add_q8_rows_mt(ab, t_out, 0, Qwen4Config::kVocab, 2048, &lm_head_full);
    }

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const std::string lp = "model.language_model.layers." + std::to_string(il) + ".";
        auto& lw = layers[il];

        auto add_hc = [&](const std::string& hcp, const float** norm_d, MatQ8_0* down_d, MatQ8_0* up_d) -> bool {
            if (!st_add_f32_vec(ab, trunk_st, lp + hcp + ".hc_norm.weight", 8192, norm_d, err, 1.0f)) return false;
            const StTensorView *td = nullptr, *ti = nullptr, *tu = nullptr;
            if (!st_require(trunk_st, lp + hcp + ".input_mix_weight_down.weight", td, err)) return false;
            if (!st_require(trunk_st, lp + hcp + ".block_inject_weight.weight", ti, err)) return false;
            if (!st_require(trunk_st, lp + hcp + ".input_mix_weight_up.weight", tu, err)) return false;
            ab.add_q8_custom(260, 8192, down_d, [td, ti](int8_t* qs, uint16_t* d) {
                std::string e;
                if (!unpack_st_rows_to_soa_q8_checked(td, 0, 256, 8192, qs, d, e) ||
                    !unpack_st_rows_to_soa_q8_checked(ti, 0, 4,   8192, qs + 256ULL * 8192, d + 256ULL * 256, e)) {
                    std::abort();
                }
            });
            ab.add_hc_up_transposed_st(tu, up_d);
            return true;
        };
        if (!add_hc("attn_hyper_connection", &lw.hc_attn_norm, &lw.hc_attn_down_inj, &lw.hc_attn_up_t)) return false;
        if (!add_hc("mlp_hyper_connection",  &lw.hc_ffn_norm,  &lw.hc_ffn_down_inj,  &lw.hc_ffn_up_t))  return false;

        if (il == Qwen4Config::kPleLayer) {
            const StTensorView *tpk = nullptr, *tpv = nullptr;
            if (!st_require(trunk_st, lp + "ple.key_proj.weight",   tpk, err)) return false;
            if (!st_require(trunk_st, lp + "ple.value_proj.weight", tpv, err)) return false;
            ab.add_q8_custom(10240, 2048, &lw.ple_key_val, [tpk, tpv](int8_t* qs, uint16_t* d) {
                std::string e;
                if (!unpack_st_rows_to_soa_q8_checked(tpk, 0, 8192, 2048, qs,                 d,                e) ||
                    !unpack_st_rows_to_soa_q8_checked(tpv, 0, 2048, 2048, qs + 8192ULL * 2048, d + 8192ULL * 64, e)) {
                    std::abort();
                }
            });
            if (!st_add_f32_vec(ab, trunk_st, lp + "ple.norm_key.weight",   8192, &lw.ple_norm_key,   err, 1.0f)) return false;
            if (!st_add_f32_vec(ab, trunk_st, lp + "ple.norm_query.weight", 8192, &lw.ple_norm_query, err, 1.0f)) return false;
            if (!st_add_f32_vec(ab, trunk_st, lp + "ple.norm_conv.weight",  8192, &lw.ple_norm_conv,  err, 1.0f)) return false;
            if (!st_add_f16_mat(ab, trunk_st, lp + "ple.conv1d.weight",     8192ULL * 4, &lw.ple_conv1d, err)) return false;
        }

        if (!Qwen4Config::is_qsa(il)) {
            const StTensorView *tqkv = nullptr, *tz = nullptr, *ta = nullptr, *tb = nullptr;
            const StTensorView *talog = nullptr, *tdt = nullptr, *tconv = nullptr, *tso = nullptr;
            if (!st_require(trunk_st, lp + "linear_attn.in_proj_qkv.weight", tqkv,  err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.in_proj_z.weight",   tz,    err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.in_proj_a.weight",   ta,    err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.in_proj_b.weight",   tb,    err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.A_log",              talog, err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.dt_bias",            tdt,   err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.conv1d.weight",      tconv, err)) return false;
            if (!st_require(trunk_st, lp + "linear_attn.out_proj.weight",    tso,   err)) return false;

            auto fill_gdn_in_f32 = [tqkv, tz, ta, tb](float* dst) {
                std::string e;
                size_t dr = 0;
                auto cp = [&](const StTensorView* t, size_t sr, size_t cnt) {
                    if (!unpack_st_rows_to_f32_checked(t, sr, cnt, 2048, dst + dr * 2048, e)) { std::abort(); }
                    dr += cnt;
                };
                cp(tqkv, 0, 4096); // Q[2048] + K[2048]
                for (int gv = 0; gv < 32; ++gv) cp(tqkv, 4096 + size_t(hf_v_head_for_gguf_v(gv)) * 128, 128);
                for (int gv = 0; gv < 32; ++gv) cp(tz,   size_t(hf_v_head_for_gguf_v(gv)) * 128, 128);
                for (int gv = 0; gv < 32; ++gv) cp(ta,   size_t(hf_v_head_for_gguf_v(gv)), 1);
                for (int gv = 0; gv < 32; ++gv) cp(tb,   size_t(hf_v_head_for_gguf_v(gv)), 1);
            };
            if (dense_q41_mask & 1) {
                ab.add_q41_custom(12352, 2048, &lw.gdn_in_proj_q41, fill_gdn_in_f32);
            } else {
                ab.add_q8_custom(12352, 2048, &lw.gdn_in_proj, [fill_gdn_in_f32](int8_t* qs, uint16_t* d) {
                    std::vector<float> f32(12352ULL * 2048);
                    fill_gdn_in_f32(f32.data());
                    for (size_t row = 0; row < 12352; ++row)
                        quantize_f32_row_to_q8_soa(f32.data() + row * 2048, 2048, qs + row * 2048, d + row * 64);
                });
            }

            std::vector<float> alog_f(32), dt_f(32);
            if (!read_st_1d_f32(talog, 32, alog_f.data(), err) ||
                !read_st_1d_f32(tdt,   32, dt_f.data(),   err)) return false;
            {
                std::vector<uint8_t> ba(32 * sizeof(float)), bd(32 * sizeof(float));
                float* oa = reinterpret_cast<float*>(ba.data());
                float* od = reinterpret_cast<float*>(bd.data());
                for (int gv = 0; gv < 32; ++gv) {
                    const int hv = hf_v_head_for_gguf_v(gv);
                    oa[gv] = -std::exp(alog_f[size_t(hv)]);
                    od[gv] = dt_f[size_t(hv)];
                }
                ab.add_owned(std::move(ba), &lw.ssm_a);
                ab.add_owned(std::move(bd), &lw.ssm_dt);
            }
            {
                std::vector<float> cf(8192ULL * 4);
                if (!read_st_1d_f32(tconv, 8192ULL * 4, cf.data(), err)) return false;
                std::vector<uint8_t> buf(8192ULL * 4 * sizeof(float));
                float* out = reinterpret_cast<float*>(buf.data());
                std::memcpy(out, cf.data(), 4096ULL * 4 * sizeof(float));
                for (int gv = 0; gv < 32; ++gv) {
                    const int hv = hf_v_head_for_gguf_v(gv);
                    std::memcpy(out + (4096 + size_t(gv) * 128) * 4,
                                cf.data() + (4096 + size_t(hv) * 128) * 4,
                                128 * 4 * sizeof(float));
                }
                ab.add_owned(std::move(buf), &lw.ssm_conv);
            }
            if (!st_add_f32_vec(ab, trunk_st, lp + "linear_attn.norm.weight", 128, &lw.ssm_norm, err, 0.0f)) return false;

            auto fill_ssm_out_f32 = [tso](float* dst) {
                std::string e;
                std::vector<float> tmp(2048ULL * 4096);
                if (!unpack_st_rows_to_f32_checked(tso, 0, 2048, 4096, tmp.data(), e)) { std::abort(); }
                for (size_t row = 0; row < 2048; ++row) {
                    const float* rf = tmp.data() + row * 4096;
                    float* df = dst + row * 4096;
                    for (int gv = 0; gv < 32; ++gv) {
                        const int hv = hf_v_head_for_gguf_v(gv);
                        std::memcpy(df + size_t(gv) * 128, rf + size_t(hv) * 128, 128 * sizeof(float));
                    }
                }
            };
            if (dense_q41_mask & 2) {
                ab.add_q41_custom(2048, 4096, &lw.ssm_out_q41, fill_ssm_out_f32);
            } else {
                ab.add_q8_custom(2048, 4096, &lw.ssm_out, [fill_ssm_out_f32](int8_t* qs, uint16_t* d) {
                    std::vector<float> f32(2048ULL * 4096);
                    fill_ssm_out_f32(f32.data());
                    for (size_t row = 0; row < 2048; ++row)
                        quantize_f32_row_to_q8_soa(f32.data() + row * 4096, 4096, qs + row * 4096, d + row * 128);
                });
            }
        } else {
            const StTensorView *tq = nullptr, *tk = nullptr, *tv = nullptr, *tiqk = nullptr, *to = nullptr;
            if (!st_require(trunk_st, lp + "self_attn.q_proj.weight", tq, err)) return false;
            if (!st_require(trunk_st, lp + "self_attn.k_proj.weight", tk, err)) return false;
            if (!st_require(trunk_st, lp + "self_attn.v_proj.weight", tv, err)) return false;
            if (!st_require(trunk_st, lp + "self_attn.indexer.index_qk_proj.weight", tiqk, err)) return false;
            if (!st_require(trunk_st, lp + "self_attn.o_proj.weight", to, err)) return false;

            if (dense_q41_mask & 4) {
                ab.add_q41_custom(9856, 2048, &lw.qsa_qkv_idx_proj_q41, [tq, tk, tv, tiqk](float* dst) {
                    std::string e;
                    if (!unpack_st_rows_to_f32_checked(tq,   0, 8192, 2048, dst,                  e) ||
                        !unpack_st_rows_to_f32_checked(tk,   0, 512,  2048, dst + 8192ULL * 2048, e) ||
                        !unpack_st_rows_to_f32_checked(tv,   0, 512,  2048, dst + 8704ULL * 2048, e) ||
                        !unpack_st_rows_to_f32_checked(tiqk, 0, 640,  2048, dst + 9216ULL * 2048, e)) { std::abort(); }
                });
            } else {
                ab.add_q8_custom(9856, 2048, &lw.qsa_qkv_idx_proj, [tq, tk, tv, tiqk](int8_t* qs, uint16_t* d) {
                    std::string e;
                    if (!unpack_st_rows_to_soa_q8_checked(tq,   0, 8192, 2048, qs,                  d,                e) ||
                        !unpack_st_rows_to_soa_q8_checked(tk,   0, 512,  2048, qs + 8192ULL * 2048, d + 8192ULL * 64, e) ||
                        !unpack_st_rows_to_soa_q8_checked(tv,   0, 512,  2048, qs + 8704ULL * 2048, d + 8704ULL * 64, e) ||
                        !unpack_st_rows_to_soa_q8_checked(tiqk, 0, 640,  2048, qs + 9216ULL * 2048, d + 9216ULL * 64, e)) { std::abort(); }
                });
            }
            if (!st_add_f32_vec(ab, trunk_st, lp + "self_attn.q_norm.weight", 256, &lw.attn_q_norm, err, 1.0f)) return false;
            if (!st_add_f32_vec(ab, trunk_st, lp + "self_attn.k_norm.weight", 256, &lw.attn_k_norm, err, 1.0f)) return false;
            if (dense_q41_mask & 8) {
                ab.add_q41_custom(2048, 4096, &lw.attn_output_q41, [to](float* dst) {
                    std::string e;
                    if (!unpack_st_rows_to_f32_checked(to, 0, 2048, 4096, dst, e)) { std::abort(); }
                });
            } else {
                ab.add_st_q8_tensor(to, 0, 2048, 4096, &lw.attn_output);
            }
            if (!st_add_f32_vec(ab, trunk_st, lp + "self_attn.indexer.q_layernorm.weight", 128, &lw.idx_q_norm, err, 1.0f)) return false;
            if (!st_add_f32_vec(ab, trunk_st, lp + "self_attn.indexer.k_layernorm.weight", 128, &lw.idx_k_norm, err, 1.0f)) return false;
        }

        const StTensorView* tgi = nullptr;
        if (!st_require(trunk_st, lp + "mlp.gate.weight", tgi, err)) return false;
        if (!st_add_f32_vec(ab, trunk_st, lp + "mlp.gate.weight", 256ULL * 2048, &lw.ffn_gate_inp, err, 0.0f)) return false;
        ab.add_st_q8_tensor(tgi, 0, 256, 2048, &lw.ffn_gate_inp_q8);

        std::vector<StExpertPtrs> exps;
        if (!st_resolve_layer_experts(trunk_st, il, 0, 256, exps, err)) return false;
        st_add_nvfp4_experts(ab, std::move(exps), &lw.moe_gate_up_nvfp4, &lw.moe_down_nvfp4);

        const StTensorView *tsg = nullptr, *tsu = nullptr, *tsd = nullptr;
        if (!st_require(trunk_st, lp + "mlp.shared_expert.gate_proj.weight", tsg, err)) return false;
        if (!st_require(trunk_st, lp + "mlp.shared_expert.up_proj.weight",   tsu, err)) return false;
        if (!st_require(trunk_st, lp + "mlp.shared_expert.down_proj.weight", tsd, err)) return false;
        if (dense_q41_mask & 16) {
            ab.add_q41_custom(1024, 2048, &lw.ffn_gate_up_shexp_q41, [tsg, tsu](float* dst) {
                std::string e;
                std::vector<float> gf(512ULL * 2048), uf(512ULL * 2048);
                if (!unpack_st_rows_to_f32_checked(tsg, 0, 512, 2048, gf.data(), e) ||
                    !unpack_st_rows_to_f32_checked(tsu, 0, 512, 2048, uf.data(), e)) { std::abort(); }
                for (size_t row = 0; row < 512; ++row) {
                    std::memcpy(dst + (row * 2 + 0) * 2048, gf.data() + row * 2048, 2048 * sizeof(float));
                    std::memcpy(dst + (row * 2 + 1) * 2048, uf.data() + row * 2048, 2048 * sizeof(float));
                }
            });
        } else {
            ab.add_q8_custom(1024, 2048, &lw.ffn_gate_up_shexp, [tsg, tsu](int8_t* qs, uint16_t* d) {
                std::string e;
                std::vector<int8_t>   gq(512ULL * 2048), uq(512ULL * 2048);
                std::vector<uint16_t> gd(512ULL * 64),   ud(512ULL * 64);
                if (!unpack_st_rows_to_soa_q8_checked(tsg, 0, 512, 2048, gq.data(), gd.data(), e) ||
                    !unpack_st_rows_to_soa_q8_checked(tsu, 0, 512, 2048, uq.data(), ud.data(), e)) { std::abort(); }
                for (size_t row = 0; row < 512; ++row) {
                    std::memcpy(qs + (row * 2 + 0) * 2048, gq.data() + row * 2048, 2048);
                    std::memcpy(d  + (row * 2 + 0) * 64,   gd.data() + row * 64,   64 * sizeof(uint16_t));
                    std::memcpy(qs + (row * 2 + 1) * 2048, uq.data() + row * 2048, 2048);
                    std::memcpy(d  + (row * 2 + 1) * 64,   ud.data() + row * 64,   64 * sizeof(uint16_t));
                }
            });
        }
        ab.add_st_q8_tensor(tsd, 0, 2048, 512, &lw.ffn_down_shexp);
        if (!st_add_f32_vec(ab, trunk_st, lp + "mlp.shared_expert_gate.weight", 2048, &lw.ffn_gate_inp_shexp, err, 0.0f)) return false;

        if (has_cvec && il >= 1 && il <= 39) {
            const GgufTensor* tc = cvec_gguf.find("direction." + std::to_string(il));
            if (tc) ab.add_raw(tc->data, tc->nbytes, &lw.cvec_dir);
        }
    }

    bool ok_up = false;
    std::string up_err;
    std::thread th_up([&] { ok_up = ab.upload(dev_id, &vram_arena, &vram_bytes, up_err); });
    std::thread pf_emb([&] { prefault_host_mmap_mt(t_embd->data, t_embd->nbytes, 1); });
    std::thread pf_ple([&] {
        if (t_ple_gguf) prefault_host_mmap_mt(t_ple_gguf->data, t_ple_gguf->nbytes, 4);
    });
    th_up.join();
    pf_emb.join();
    pf_ple.join();
    if (!ok_up) {
        err = up_err;
        destroy();
        return false;
    }

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        if (!Qwen4Config::is_qsa(il)) continue;
        auto& lw = layers[il];
        if (dense_q41_mask & 4) {
            lw.qsa_qkv_proj_q41 = lw.qsa_qkv_idx_proj_q41;
            lw.qsa_qkv_proj_q41.rows = 9216;
            lw.idx_qk_proj_q41.w_pair = lw.qsa_qkv_idx_proj_q41.w_pair + size_t(9216 / 16) * (2048 / 64) * 32;
            lw.idx_qk_proj_q41.dm     = lw.qsa_qkv_idx_proj_q41.dm     + size_t(9216 / 16) * (2048 / 32) * 16;
            lw.idx_qk_proj_q41.rows   = 640;
            lw.idx_qk_proj_q41.cols   = 2048;
        } else {
            lw.qsa_qkv_proj = lw.qsa_qkv_idx_proj;
            lw.idx_qk_proj.qs = lw.qsa_qkv_idx_proj.qs + 9216ULL * 2048;
            lw.idx_qk_proj.d  = lw.qsa_qkv_idx_proj.d  + 9216ULL * 64;
        }
    }

    size_t free_b = 0, total_b = 0;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id));
    Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex-1gpu] Loaded NVFP4+FP8 EP=1/TP=1 on GPU%d (dense_q41=0x%x, q6k_lm=%d, ple=%s) in %.2f s | weights=%.2f GiB, free=%.2f GiB\n",
                dev_id, dense_q41_mask, is_q6k_lm ? 1 : 0, use_gguf_ple ? "Q8_0" : "FP8", sec,
                vram_bytes / 1073741824.0, free_b / 1073741824.0);
    return true;
}

void Qwen4Model1GPU::lookup_token_embd(int32_t tok, float* out_f32) const {
    if (!lookup_token_embd_host(h_token_embd_raw, token_embd_type, tok,
                                Qwen4Config::kVocab, Qwen4Config::kEmbd, out_f32)) {
        std::fprintf(stderr, "[silex-1gpu] WARNING: out-of-range token id %d (vocab=%d)\n", tok, Qwen4Config::kVocab);
    }
}

// EXACT Qwen4 PLE n-gram XOR + EOS-cut hash (shared with model.cu via model_common.hpp!)
void Qwen4Model1GPU::lookup_ple_embd(int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2, float* out_f32) const {
    if (fp8_ple.valid) {
        lookup_ple_embd_fp8_host(fp8_ple, ple_mult, ple_head_vocab, ple_head_offset,
                                 tok_cur, tok_prev1, tok_prev2,
                                 Qwen4Config::kVocab, Qwen4Config::kPleEosId, Qwen4Config::kPleHeadDim, out_f32);
    } else {
        lookup_ple_embd_host(h_ple_table, ple_mult, ple_head_vocab, ple_head_offset,
                             tok_cur, tok_prev1, tok_prev2,
                             Qwen4Config::kVocab, Qwen4Config::kPleEosId, Qwen4Config::kPleHeadDim, out_f32);
    }
}

// =============================================================================
// Qwen4Engine1GPU Implementation
// =============================================================================

bool Qwen4Engine1GPU::init(Qwen4Model1GPU* model, int max_seq, bool use_graphs, int max_slots) {
    model_ = model;
    spec_policy_.configure(/*single_gpu=*/true, /*is_q4_moe=*/true);
    dev_id_ = model->dev_id;
    max_seq_ = max_seq;
    max_pages_ = (max_seq + kKvPageSize - 1) / kKvPageSize;
    max_idx_blocks_ = max_pages_ * kIdxBlocksPerPg;
    max_slots_ = std::clamp(max_slots, 1, kMaxBatchSlots1GPU);
    pos_ = 0;
    use_graphs_ = use_graphs;
    slots_.assign(max_slots_, Slot1GPU{});
    free_pages_.clear();
    free_pages_.reserve(max_pages_);
    for (int p = max_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);

    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_s_, cudaStreamNonBlocking));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming));
    commit_inflight_ = false;

    Q4_CUDA_CHECK(cudaHostAlloc(&h_pkt_,      sizeof(Batch1GPUPacket), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_rpkt_,     sizeof(Ragged1GPUPacket), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_best_v_,   kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_best_i_,   kMaxVerifyT * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_max_, kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_se_,  kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_dl_,  kMaxVerifyT * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_tv_,  kMaxVerifyT * kSampleTopK * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_samp_ti_,  kMaxVerifyT * kSampleTopK * sizeof(int32_t), cudaHostAllocPortable));

    alloc_dev(&d_pkt_, 1);
    alloc_dev(&d_rpkt_, 1);
    alloc_dev(&d_taps_, size_t(kMaxChunkT) * DFlash2Drafter::kNumTaps * 2048);

    std::vector<int32_t> ptbl(max_pages_);
    for (int i = 0; i < max_pages_; ++i) ptbl[i] = i;
    alloc_dev(&d_page_table_, max_pages_);
    Q4_CUDA_CHECK(cudaMemcpy(d_page_table_, ptbl.data(), size_t(max_pages_) * sizeof(int32_t), cudaMemcpyHostToDevice));

    alloc_dev(&ple_hist_, 9 * 8192);
    for (int g = 0; g < 30; ++g) {
        alloc_dev(&gdn_conv_[g], 3 * 8192);
        alloc_dev(&gdn_ssm_[g],  32ULL * 128 * 128);
    }
    slot_ple_hist_[0] = ple_hist_;
    slot_page_tbl_[0] = d_page_table_;
    for (int g = 0; g < 30; ++g) {
        slot_gdn_conv_[0][g] = gdn_conv_[g];
        slot_gdn_ssm_[0][g]  = gdn_ssm_[g];
    }
    for (int sid = 1; sid < max_slots_; ++sid) {
        alloc_dev(&slot_ple_hist_[sid], 9 * 8192);
        alloc_dev(&slot_page_tbl_[sid], max_pages_);
        for (int g = 0; g < 30; ++g) {
            alloc_dev(&slot_gdn_conv_[sid][g], 3 * 8192);
            alloc_dev(&slot_gdn_ssm_[sid][g],  32ULL * 128 * 128);
        }
    }
    const size_t kv_toks = size_t(max_pages_) * kKvPageSize;
    for (int q = 0; q < 10; ++q) {
        alloc_dev(&qsa_k_qs_[q], kv_toks * 2 * 256);
        alloc_dev(&qsa_k_d_[q],  kv_toks * 2 * 8);
        alloc_dev(&qsa_v_qs_[q], kv_toks * 2 * 256);
        alloc_dev(&qsa_v_d_[q],  kv_toks * 2 * 8);
        alloc_dev(&idx_k_pool_qs_[q], size_t(max_idx_blocks_) * 128);
        alloc_dev(&idx_k_pool_d_[q],  size_t(max_idx_blocks_) * 4);
        alloc_dev(&idx_k_tail_[q],    4 * 128);
        slot_idx_tail_[0][q] = idx_k_tail_[q];
        for (int sid = 1; sid < max_slots_; ++sid) {
            alloc_dev(&slot_idx_tail_[sid][q], 4 * 128);
        }
        alloc_dev(&b_idx_k_save_[q], size_t(kMaxVerifyT) * 128);
    }
    alloc_dev(&b_idx_q_qs_,       size_t(kMaxChunkT) * 4 * 128);
    alloc_dev(&b_idx_q_d_,        size_t(kMaxChunkT) * 4 * 4);
    alloc_dev(&b_idx_scores_,     size_t(64) * max_idx_blocks_);
    alloc_dev(&b_idx_sel_blocks_, size_t(kMaxChunkT) * kIdxTopBlocks);

    alloc_dev(&b_res_hc_,    size_t(kMaxChunkT) * 8192);
    alloc_dev(&b_hc_xn_,     size_t(kMaxChunkT) * 8192);
    alloc_dev(&b_hc_xn_qs_,  size_t(kMaxChunkT) * 8192);
    alloc_dev(&b_hc_xn_d_,   size_t(kMaxChunkT) * 256);
    alloc_dev(&b_hc_lo_inj_, size_t(kMaxChunkT) * 260);
    alloc_dev(&b_cur_,       size_t(kMaxChunkT) * 2048);
    alloc_dev(&b_cur_qs_,    size_t(kMaxChunkT) * 2048);
    alloc_dev(&b_cur_d_,     size_t(kMaxChunkT) * 64);
    alloc_dev(&b_cur_s_,     size_t(kMaxChunkT) * 64);
    alloc_dev(&b_attn_out_,  size_t(kMaxChunkT) * 2048);

    alloc_dev(&b_ple_emb_qs_, size_t(kMaxChunkT) * 2048);
    alloc_dev(&b_ple_emb_d_,  size_t(kMaxChunkT) * 64);
    alloc_dev(&b_ple_normed_, size_t(kMaxVerifyT) * 8192); // verify-only persistence for commit_batch

    // Single aliased stage pool for mutually-exclusive PLE / GDN-prefill / QSA / MoE scratch (~288 MiB @ T=2048)
    alloc_dev(&b_stage_pool_, size_t(kMaxChunkT) * 36864);
    const size_t Tcap = size_t(kMaxChunkT);

    // Stage A: Layer-1 PLE (+ b_ple_kn_ used as HC_Up gate scratch before GDN/QSA/MoE)
    b_ple_kv_out_ = b_stage_pool_ + 0;
    b_ple_kn_     = b_stage_pool_ + Tcap * 10240;
    b_ple_qn_     = b_stage_pool_ + Tcap * 18432;
    b_ple_gated_  = b_stage_pool_ + Tcap * 26624;

    // Stage B: GDN prefill (commit_immediately==true) + tiny per-layer verify buffers
    for (int g = 0; g < 30; ++g) {
        alloc_dev(&b_gdn_in_[g],  size_t(kMaxVerifyT) * 12352);
        alloc_dev(&b_gdn_qkv_[g], size_t(kMaxVerifyT) * 8192);
    }
    b_gdn_in_pf_  = b_stage_pool_ + 0;
    b_gdn_qkv_pf_ = b_stage_pool_ + Tcap * 12352;
    b_gdn_rec_    = b_stage_pool_ + Tcap * 20544;
    alloc_dev(&b_attn_in_qs_, size_t(kMaxChunkT) * 4096);
    alloc_dev(&b_attn_in_d_,  size_t(kMaxChunkT) * 128);
    alloc_dev(&b_attn_in_s_,  size_t(kMaxChunkT) * 128);

    // Stage C: QSA + Indexer (T>=64 uses fused SPLIT_K=1, so split buffers only need kMaxVerifyT!)
    b_qsa_qkv_       = b_stage_pool_ + 0;
    b_qsa_q_         = b_stage_pool_ + Tcap * 9856;
    b_qsa_gate_      = b_stage_pool_ + Tcap * 13952;
    b_idx_qk_out_    = b_stage_pool_ + Tcap * 18048;
    b_idx_k_save_pf_ = b_stage_pool_ + Tcap * 18688;
    const size_t qsa_split_cap = std::max(size_t(kMaxVerifyT) * kQsaSplitK, size_t(64) * 16);
    alloc_dev(&b_qsa_split_acc_, qsa_split_cap * 16 * 256);
    alloc_dev(&b_qsa_split_m_,   qsa_split_cap * 16);
    alloc_dev(&b_qsa_split_l_,   qsa_split_cap * 16);

    // Stage D: MoE routed pairs (b_moe_out_f_ stays outside pool so shexp can reuse b_qsa_qkv_ safely!)
    alloc_dev(&b_moe_logits_,   size_t(kMaxChunkT) * 256);
    alloc_dev(&b_moe_top_e_,    size_t(kMaxChunkT) * 8);
    alloc_dev(&b_moe_top_w_,    size_t(kMaxChunkT) * 8);
    alloc_dev(&b_moe_n_loc_,    size_t(kMaxChunkT));
    alloc_dev(&b_moe_uniq_e_,   256);
    alloc_dev(&b_moe_uniq_off_, 257);
    alloc_dev(&b_moe_n_uniq_,   1);
    alloc_dev(&b_moe_tile_e_,   512);
    alloc_dev(&b_moe_tile_p0_,  512);
    alloc_dev(&b_moe_tile_nt_,  512);
    alloc_dev(&b_moe_n_tiles_,  1);
    alloc_dev(&b_moe_pair_tok_, size_t(kMaxChunkT) * 8);
    alloc_dev(&b_moe_s2p_,      size_t(kMaxChunkT) * 8);
    b_moe_pair_hid_ = b_stage_pool_ + 0;
    b_moe_pair_out_ = b_stage_pool_ + Tcap * 4096;
    b_moe_pair_qs_  = reinterpret_cast<int8_t*>(b_stage_pool_ + Tcap * 20480);
    b_moe_pair_d_   = b_stage_pool_ + Tcap * 21504;
    b_moe_pair_s_   = b_stage_pool_ + Tcap * 21632;
    alloc_dev(&b_moe_out_f_,    size_t(kMaxChunkT) * 2048);

    alloc_dev(&b_shexp_mid_f_,  size_t(kMaxChunkT) * 512);
    alloc_dev(&b_shexp_mid_qs_, size_t(kMaxChunkT) * 512);
    alloc_dev(&b_shexp_mid_d_,  size_t(kMaxChunkT) * 16);
    alloc_dev(&b_shexp_gate_s_, size_t(kMaxChunkT));
    alloc_dev(&b_shexp_out_f_,  size_t(kMaxChunkT) * 2048);

    const int lm_blocks = (Qwen4Config::kVocab + 7) / 8;
    alloc_dev(&b_lm_logits_,   size_t(kMaxVerifyT) * Qwen4Config::kVocab);
    alloc_dev(&b_lm_blk_val_,  size_t(kMaxVerifyT) * lm_blocks);
    alloc_dev(&b_lm_blk_idx_,  size_t(kMaxVerifyT) * lm_blocks);
    alloc_dev(&b_lm_best_val_, kMaxVerifyT);
    alloc_dev(&b_lm_best_idx_, kMaxVerifyT);

    alloc_dev(&b_draft_ids_, kMaxVerifyT);
    alloc_dev(&b_samp_max_,  kMaxVerifyT);
    alloc_dev(&b_samp_se_,   kMaxVerifyT);
    alloc_dev(&b_samp_dl_,   kMaxVerifyT);
    alloc_dev(&b_samp_tv_,   kMaxVerifyT * kSampleTopK);
    alloc_dev(&b_samp_ti_,   kMaxVerifyT * kSampleTopK);
    alloc_dev(&b_samp_c_max_, kMaxVerifyT * kLogitsChunks);
    alloc_dev(&b_samp_c_se_,  kMaxVerifyT * kLogitsChunks);
    alloc_dev(&b_samp_c_tv_,  kMaxVerifyT * kLogitsChunks * kLogitsChunkTopK);
    alloc_dev(&b_samp_c_ti_,  kMaxVerifyT * kLogitsChunks * kLogitsChunkTopK);

    // Unlock 100 KB SMEM/SM carveout on SM86 for 2-3 CTAs/SM occupancy in WY GDN & N_TILE=64 MoE TC!
    cudaFuncSetAttribute(k_gdn_chunkwise_wy_prefill<1>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k_moe_prefill_tc_gate_up_iq4_xs,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k_moe_prefill_tc_down_q4_k,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    prefix_cache_.configure(parse_qwen_prefix_cache_config_from_env(), free_pages_);
    checkpoint_.bind_rank(0, dev_id_, stream_, slot_page_tbl_[0], slot_ple_hist_[0],
                          slot_gdn_conv_[0], slot_gdn_ssm_[0], slot_idx_tail_[0]);
    checkpoint_.allocate(prefix_cache_, free_pages_, false);

    reset_sequence();
    if (use_graphs_) capture_graphs();
    return true;
}

bool Qwen4Engine1GPU::init_dflash2(const std::string& pack_path, std::string& err) {
    if (!model_) { err = "init_dflash2 called before init"; return false; }
    float h_mask[2048];
    model_->lookup_token_embd(dflash2_.mask_token_id, h_mask);
    if (!dflash2_.load_1gpu(pack_path, dev_id_, h_mask, err)) return false;
    spec_policy_.configure(/*single_gpu=*/true, /*is_q4_moe=*/true, dflash2_.draft_vocab_g0());
    clear_prefix_cache();
    checkpoint_.allocate(prefix_cache_, free_pages_, true);
    return true;
}

void Qwen4Engine1GPU::clear_prefix_cache() {
    prefix_cache_.clear(free_pages_);
}

void Qwen4Engine1GPU::destroy() {
    prefix_cache_.clear(free_pages_);
    checkpoint_.destroy();
    dflash2_.destroy();
    cudaSetDevice(dev_id_);
    if (g_t1_decode_) { cudaGraphExecDestroy(g_t1_decode_); g_t1_decode_ = nullptr; }
    for (int tv = 0; tv <= 8; ++tv) {
        if (g_v_[tv])       { cudaGraphExecDestroy(g_v_[tv]);       g_v_[tv]       = nullptr; }
        if (g_v_stoch_[tv]) { cudaGraphExecDestroy(g_v_stoch_[tv]); g_v_stoch_[tv] = nullptr; }
    }
    if (g_v16_) { cudaGraphExecDestroy(g_v16_); g_v16_ = nullptr; }
    if (g_pf_chunk_) { cudaGraphExecDestroy(g_pf_chunk_); g_pf_chunk_ = nullptr; }
    for (int nc = 1; nc <= 8; ++nc) {
        if (g_commit_[nc]) { cudaGraphExecDestroy(g_commit_[nc]); g_commit_[nc] = nullptr; }
    }
    for (int b = 0; b <= kMaxBatchSlots1GPU; ++b) {
        if (g_ragged_[b])       { cudaGraphExecDestroy(g_ragged_[b]);       g_ragged_[b]       = nullptr; }
        if (g_ragged_stoch_[b]) { cudaGraphExecDestroy(g_ragged_stoch_[b]); g_ragged_stoch_[b] = nullptr; }
    }
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    ple_hist_     = slot_ple_hist_[0];
    d_page_table_ = slot_page_tbl_[0];
    for (int g = 0; g < 30; ++g) { gdn_conv_[g] = slot_gdn_conv_[0][g]; gdn_ssm_[g] = slot_gdn_ssm_[0][g]; }
    for (int q = 0; q < 10; ++q) { idx_k_tail_[q] = slot_idx_tail_[0][q]; }
    for (int sid = 1; sid < max_slots_; ++sid) {
        cf(slot_ple_hist_[sid]);
        cf(slot_page_tbl_[sid]);
        for (int g = 0; g < 30; ++g) { cf(slot_gdn_conv_[sid][g]); cf(slot_gdn_ssm_[sid][g]); }
        for (int q = 0; q < 10; ++q) { cf(slot_idx_tail_[sid][q]); }
    }
    cf(d_pkt_); cf(d_rpkt_); cf(d_taps_); cf(d_page_table_); cf(ple_hist_);
    for (int g = 0; g < 30; ++g) { cf(gdn_conv_[g]); cf(gdn_ssm_[g]); cf(b_gdn_in_[g]); cf(b_gdn_qkv_[g]); }
    for (int q = 0; q < 10; ++q) {
        cf(qsa_k_qs_[q]); cf(qsa_k_d_[q]); cf(qsa_v_qs_[q]); cf(qsa_v_d_[q]);
        cf(idx_k_pool_qs_[q]); cf(idx_k_pool_d_[q]); cf(idx_k_tail_[q]); cf(b_idx_k_save_[q]);
    }
    cf(b_stage_pool_);
    b_ple_kv_out_ = b_ple_kn_ = b_ple_qn_ = b_ple_gated_ = nullptr;
    b_gdn_in_pf_ = b_gdn_qkv_pf_ = b_gdn_rec_ = nullptr;
    b_qsa_qkv_ = b_qsa_q_ = b_qsa_gate_ = b_idx_qk_out_ = b_idx_k_save_pf_ = nullptr;
    b_moe_pair_hid_ = b_moe_pair_out_ = b_moe_pair_d_ = b_moe_pair_s_ = nullptr;
    b_moe_pair_qs_ = nullptr;
    cf(b_idx_q_qs_); cf(b_idx_q_d_); cf(b_idx_scores_); cf(b_idx_sel_blocks_);
    cf(b_res_hc_); cf(b_hc_xn_); cf(b_hc_xn_qs_); cf(b_hc_xn_d_); cf(b_hc_lo_inj_);
    cf(b_cur_); cf(b_cur_qs_); cf(b_cur_d_); cf(b_cur_s_); cf(b_attn_out_);
    cf(b_ple_emb_qs_); cf(b_ple_emb_d_); cf(b_ple_normed_);
    cf(b_attn_in_qs_); cf(b_attn_in_d_); cf(b_attn_in_s_);
    cf(b_qsa_split_acc_); cf(b_qsa_split_m_); cf(b_qsa_split_l_);
    cf(b_moe_logits_); cf(b_moe_top_e_); cf(b_moe_top_w_); cf(b_moe_n_loc_);
    cf(b_moe_uniq_e_); cf(b_moe_uniq_off_); cf(b_moe_n_uniq_);
    cf(b_moe_tile_e_); cf(b_moe_tile_p0_); cf(b_moe_tile_nt_); cf(b_moe_n_tiles_);
    cf(b_moe_pair_tok_); cf(b_moe_s2p_);
    cf(b_moe_out_f_);
    cf(b_shexp_mid_f_); cf(b_shexp_mid_qs_); cf(b_shexp_mid_d_); cf(b_shexp_gate_s_); cf(b_shexp_out_f_);
    cf(b_lm_logits_); cf(b_lm_blk_val_); cf(b_lm_blk_idx_); cf(b_lm_best_val_); cf(b_lm_best_idx_);
    cf(b_draft_ids_); cf(b_samp_max_); cf(b_samp_se_); cf(b_samp_dl_); cf(b_samp_tv_); cf(b_samp_ti_);
    cf(b_samp_c_max_); cf(b_samp_c_se_); cf(b_samp_c_tv_); cf(b_samp_c_ti_);
    if (ev_commit_) { cudaEventDestroy(ev_commit_); ev_commit_ = nullptr; }
    if (copy_s_)    { cudaStreamDestroy(copy_s_);   copy_s_    = nullptr; }
    if (stream_)    { cudaStreamDestroy(stream_);   stream_    = nullptr; }
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cfh(h_pkt_); cfh(h_rpkt_); cfh(h_best_v_); cfh(h_best_i_); cfh(h_samp_max_); cfh(h_samp_se_); cfh(h_samp_dl_); cfh(h_samp_tv_); cfh(h_samp_ti_);
}

void Qwen4Engine1GPU::reset_sequence() {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }
    pos_ = 0;
    pending_T_ = 0;
    history_.clear();
    suffix_.reset();
    dflash2_.reset();
    prefix_cache_.clear(free_pages_);
    // Rebind slot 0 and restore identity page table + free page pool so single-stream
    // APIs remain safe even after multi-slot alloc_slot()/prefill_slot()/free_slot().
    for (int sid = 0; sid < max_slots_; ++sid) {
        slots_[sid].active = false;
        slots_[sid].pos = 0;
        slots_[sid].history.clear();
        slots_[sid].pages.clear();
    }
    free_pages_.resize(static_cast<size_t>(max_pages_));
    std::vector<int32_t> ident_pages(static_cast<size_t>(max_pages_));
    for (int p = 0; p < max_pages_; ++p) {
        ident_pages[static_cast<size_t>(p)] = p;
        free_pages_[static_cast<size_t>(p)] = max_pages_ - 1 - p;
    }
    bind_slot_as_active(0);
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(slot_page_tbl_[0], ident_pages.data(),
        static_cast<size_t>(max_pages_) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    Q4_CUDA_CHECK(cudaMemsetAsync(ple_hist_, 0, 9 * 8192 * sizeof(float), stream_));
    for (int g = 0; g < 30; ++g) {
        Q4_CUDA_CHECK(cudaMemsetAsync(gdn_conv_[g], 0, 3 * 8192 * sizeof(float), stream_));
        Q4_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_[g],  0, 32ULL * 128 * 128 * sizeof(float), stream_));
    }
    for (int q = 0; q < 10; ++q) {
        Q4_CUDA_CHECK(cudaMemsetAsync(idx_k_tail_[q], 0, 4 * 128 * sizeof(float), stream_));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Qwen4Engine1GPU::record_batch(
    int T, bool commit_immediately, bool compute_logits,
    bool need_sampling_stats, const int32_t* draft_ids_for_stats,
    float inv_temp, bool capture_taps, bool force_write_logits
) {
    const int ny  = (T + 7) / 8;
    const int max_u = std::min(256, T * 8);
    const bool use_tc = (T >= 32);

    auto dispatch_tb = [](int tc, auto&& fn) -> bool {
        switch (tc) {
            case 1: fn(std::integral_constant<int, 1>{}); return true;
            case 2: fn(std::integral_constant<int, 2>{}); return true;
            case 3: fn(std::integral_constant<int, 3>{}); return true;
            case 4: fn(std::integral_constant<int, 4>{}); return true;
            case 5: fn(std::integral_constant<int, 5>{}); return true;
            case 6: fn(std::integral_constant<int, 6>{}); return true;
            case 7: fn(std::integral_constant<int, 7>{}); return true;
            case 8: fn(std::integral_constant<int, 8>{}); return true;
            default: return false;
        }
    };

    k_init_batch_input<<<dim3(16, T), 128, 0, stream_>>>(d_pkt_, b_res_hc_, b_ple_emb_qs_, b_ple_emb_d_);

    const bool use_q41 = (model_->dense_q41_mask != 0);
    float* b_cur_s_ptr  = use_q41 ? b_cur_s_     : nullptr;
    float* b_attn_s_ptr = use_q41 ? b_attn_in_s_ : nullptr;

    auto launch_q8 = [&](auto K_tag, MatQ8_0 W, const int8_t* xqs, const float* xd, float* y, int N) {
        constexpr int K = decltype(K_tag)::value;
        if (use_tc) {
            k_gemm_q8_tc_m16n8k32<K><<<dim3((N + 63) / 64, (T + 63) / 64), 128, 0, stream_>>>(W, xqs, xd, y, N, T);
        } else if (T == 1) {
            k_gemv_q8_dp4a<4, K><<<(N + 3) / 4, 128, 0, stream_>>>(W, xqs, xd, y, N);
        } else if (!dispatch_tb(T, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_gemm_q8_dp4a_exact<8, K, TB><<<(N + 7) / 8, 256, 0, stream_>>>(W, xqs, xd, y, N);
        })) {
            k_gemm_q8_dp4a_t8<8, K><<<dim3((N + 7) / 8, ny), 256, 0, stream_>>>(W, xqs, xd, y, N, T);
        }
    };

    auto launch_proj = [&](auto K_tag, MatQ8_0 W8, MatQ4_1_MMA W41,
                           const int8_t* xqs, const float* xd, const float* xs, float* y, int N) {
        constexpr int K = decltype(K_tag)::value;
        if (W41.w_pair != nullptr) {
            if (use_tc) {
                k_gemm_q4_1_tc_prefill<K><<<dim3((N + 63) / 64, (T + 63) / 64), 128, 0, stream_>>>(W41, xqs, xd, xs, y, N, T);
            } else if (!dispatch_tb(T, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (N >= 9000) {
                    k_gemm_q4_1_tc_splitk<4, K, TB><<<N / 16, 4 * 32, 0, stream_>>>(W41, xqs, xd, xs, y, N);
                } else if (N >= 4096) {
                    k_gemm_q4_1_tc_splitk<8, K, TB><<<N / 16, 8 * 32, 0, stream_>>>(W41, xqs, xd, xs, y, N);
                } else {
                    k_gemm_q4_1_tc_splitk<16, K, TB><<<N / 16, 16 * 32, 0, stream_>>>(W41, xqs, xd, xs, y, N);
                }
            })) {
                k_gemm_q4_1_tc_any_t<8, K><<<dim3(N / 16, ny), 8 * 32, 0, stream_>>>(W41, xqs, xd, xs, y, N, T);
            }
        } else {
            launch_q8(K_tag, W8, xqs, xd, y, N);
        }
    };

    bool hc_norm_ready = false;
    auto hc_mix = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                      MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k,
                      const float* res_in, int Tc,
                      float* tap_dst = nullptr, int tap_idx = 0) {
        const int nyc = (Tc + 7) / 8;
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_batch<<<dim3(4, Tc), 256, 0, stream_>>>(
                res_in, w_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        if (Tc >= 32) {
            k_gemm_q8_tc_m16n8k32<8192><<<dim3((down_rows + 63) / 64, (Tc + 63) / 64), 128, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows, Tc);
            if (w_up_q6k.qs != nullptr) {
                // SM86 FP16 Tensor-Core Q6_K HC_Up (exact 16-elem half-block scales -> 4x faster @ T>=32!)
                k_hc_up_q6k_tc_prefill<<<dim3(8192 / 64, (Tc + 63) / 64), 128, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_ple_kn_, Tc);
                k_hc_mix_from_gates_quant_tc<<<dim3(64, Tc), 32, 0, stream_>>>(
                    b_ple_kn_, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, tap_dst, tap_idx, b_cur_s_ptr);
            } else {
                // SM86 INT8 Tensor-Core HC_Up (SiLU+Q8 -> TC GEMM [8192,256] -> mix+Q8, 4x faster @ T>=32!)
                k_hc_lo_silu_quant_tc<<<Tc, 256, 0, stream_>>>(
                    b_hc_lo_inj_, down_rows, b_shexp_mid_qs_, b_shexp_mid_d_);
                k_gemm_q8_tc_m16n8k32<256><<<dim3(8192 / 64, (Tc + 63) / 64), 128, 0, stream_>>>(
                    w_up_t, b_shexp_mid_qs_, b_shexp_mid_d_, b_ple_kn_, 8192, Tc);
                k_hc_mix_from_gates_quant_tc<<<dim3(64, Tc), 32, 0, stream_>>>(
                    b_ple_kn_, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, tap_dst, tap_idx, b_cur_s_ptr);
            }
        } else if (dispatch_tb(Tc, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_hc_down_batch_splitk8_exact<TB><<<down_rows, 256, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_ts<TB><<<dim3(64, 1), 512, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, TB,
                    tap_dst, tap_idx, b_cur_s_ptr);
            } else {
                if constexpr (TB == 1) {
                    k_hc_up_mix_quant_dp4a<<<64, 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, b_cur_s_ptr);
                } else if constexpr (TB <= 4) {
                    k_hc_up_mix_quant_ts<TB><<<64, 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, b_cur_s_ptr);
                } else if constexpr (TB == 6) {
                    k_hc_up_mix_quant_ts<3><<<dim3(64, 2), 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, b_cur_s_ptr);
                } else if constexpr (TB == 8) {
                    k_hc_up_mix_quant_ts<4><<<dim3(64, 2), 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, b_cur_s_ptr);
                } else {
                    k_hc_up_mix_quant_batch_dp4a<<<dim3(64, 1), 256, 0, stream_>>>(
                        w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, TB, b_cur_s_ptr);
                }
                if (tap_dst != nullptr) {
                    k_copy_tap_cur_batch<<<dim3(2048 / 256, TB), 256, 0, stream_>>>(b_cur_, tap_dst, tap_idx);
                }
            }
        })) {
            // handled
        } else {
            k_hc_down_batch_splitk4_t8<<<dim3(down_rows, nyc), 128, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows, Tc);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (Tc + 3) / 4), 256, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, Tc,
                    tap_dst, tap_idx, b_cur_s_ptr);
            } else {
                // SM86 INT8 Tensor-Core HC_Up (SiLU+Q8 -> TC GEMM [8192,256] -> mix+Q8, 4x faster @ T>=32!)
                k_hc_lo_silu_quant_tc<<<Tc, 256, 0, stream_>>>(
                    b_hc_lo_inj_, down_rows, b_shexp_mid_qs_, b_shexp_mid_d_);
                k_gemm_q8_tc_m16n8k32<256><<<dim3(8192 / 64, (Tc + 63) / 64), 128, 0, stream_>>>(
                    w_up_t, b_shexp_mid_qs_, b_shexp_mid_d_, b_ple_kn_, 8192, Tc);
                k_hc_mix_from_gates_quant_tc<<<dim3(64, Tc), 32, 0, stream_>>>(
                    b_ple_kn_, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, tap_dst, tap_idx, b_cur_s_ptr);
            }
        }
    };

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const auto& lw = model_->layers[il];

        if (il == Qwen4Config::kPleLayer) {
            hc_norm_ready = false; // PLE mutates res_hc before Layer-1 attn HC!
            MatQ8_0 w_pk = lw.ple_key_val;
            MatQ8_0 w_pv;
            w_pv.qs = lw.ple_key_val.qs + 8192ULL * 2048;
            w_pv.d  = lw.ple_key_val.d  + 8192ULL * 64;
            float* d_pk = b_ple_kv_out_;
            float* d_pv = b_ple_kv_out_ + size_t(kMaxChunkT) * 8192;
            launch_q8(std::integral_constant<int, 2048>{}, w_pk, b_ple_emb_qs_, b_ple_emb_d_, d_pk, 8192);
            launch_q8(std::integral_constant<int, 2048>{}, w_pv, b_ple_emb_qs_, b_ple_emb_d_, d_pv, 2048);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, stream_>>>(d_pk, lw.ple_norm_key, b_ple_kn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, stream_>>>(b_res_hc_, lw.ple_norm_query, b_ple_qn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_gate_value_batch<<<dim3(4, T), 256, 0, stream_>>>(b_ple_kn_, b_ple_qn_, d_pv, b_ple_gated_);
            float* ple_normed = commit_immediately ? b_ple_kn_ : b_ple_normed_;
            k_hc_rms_norm_quant_batch<<<dim3(4, T), 256, 0, stream_>>>(b_ple_gated_, lw.ple_norm_conv, ple_normed, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add_batch<<<dim3(32, T), 256, 0, stream_>>>(b_res_hc_, b_ple_gated_, ple_normed, ple_hist_, lw.ple_conv1d, d_pkt_);
            if (commit_immediately) {
                k_ple_commit_hist<<<32, 256, 0, stream_>>>(ple_normed, ple_hist_, d_pkt_, 0, T);
            }
        }

        {
            int ti = capture_taps ? tap_index_for_layer_1gpu(il) : -1;
            hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inj, 260, lw.hc_attn_up_t, lw.hc_attn_up_q6k,
                   b_res_hc_, T, (ti >= 0) ? d_taps_ : nullptr, (ti >= 0) ? ti : 0);
        }

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            float* gdn_in  = commit_immediately ? b_gdn_in_pf_  : b_gdn_in_[gi];
            float* gdn_qkv = commit_immediately ? b_gdn_qkv_pf_ : b_gdn_qkv_[gi];
            launch_proj(std::integral_constant<int, 2048>{}, lw.gdn_in_proj, lw.gdn_in_proj_q41,
                        b_cur_qs_, b_cur_d_, b_cur_s_ptr, gdn_in, 12352);
            k_gdn_conv1d_silu_l2_batch<1><<<dim3(64, T), 128, 0, stream_>>>(
                gdn_in, gdn_conv_[gi], lw.ssm_conv, gdn_qkv, Qwen4Config::kRmsEps);
            static const bool kGdnScalar = []() {
                const char* e = std::getenv("SILEX_GDN_SCALAR");
                return e && e[0] == '1';
            }();
            if (T >= 32 && !kGdnScalar) {
                k_gdn_chunkwise_wy_prefill<1><<<dim3(32, 4), 128, 0, stream_>>>(
                    gdn_qkv, gdn_in, lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], b_gdn_rec_, T, commit_immediately);
            } else if (T > 16) {
                k_gdn_recurrent_prefill_batch<1><<<dim3(32, 16), dim3(32, 8), 0, stream_>>>(
                    gdn_qkv, gdn_in, lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], b_gdn_rec_, T, commit_immediately);
            } else {
                k_gdn_recurrent_batch<1><<<dim3(32, 16), dim3(32, 8), 0, stream_>>>(
                    gdn_qkv, gdn_in, lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], b_gdn_rec_, T, commit_immediately);
            }
            if (commit_immediately) {
                k_gdn_commit_conv_hist<1><<<32, 256, 0, stream_>>>(gdn_in, gdn_conv_[gi], T);
            }
            k_gdn_norm_gated_sigmoid_quant_batch<1><<<dim3(32, T), 128, 0, stream_>>>(
                b_gdn_rec_, lw.ssm_norm, gdn_in, b_attn_in_qs_, b_attn_in_d_, Qwen4Config::kRmsEps, b_attn_s_ptr);
            launch_proj(std::integral_constant<int, 4096>{}, lw.ssm_out, lw.ssm_out_q41,
                        b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr, b_attn_out_, 2048);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            float* idx_k_buf = commit_immediately ? b_idx_k_save_pf_ : b_idx_k_save_[qi];
            if (max_seq_ > 2048 && T <= 8) {
                // Fused QSA QKV[9216] + Indexer QK[640] = 1 GEMM + 1 Prep kernel (-20 launches across 10L!)
                launch_proj(std::integral_constant<int, 2048>{}, lw.qsa_qkv_idx_proj, lw.qsa_qkv_idx_proj_q41,
                            b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 9856);
                k_qsa_prep_fused_batch<1><<<dim3(23, T), 256, 0, stream_>>>(
                    b_qsa_qkv_, lw.attn_q_norm, lw.attn_k_norm, lw.idx_q_norm, lw.idx_k_norm,
                    b_qsa_q_, b_qsa_gate_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    b_idx_q_qs_, b_idx_q_d_, idx_k_buf, d_page_table_, d_pkt_,
                    Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                k_qsa_idx_score_blocks<<<dim3((max_idx_blocks_ + 255) / 256, 1), 256, 0, stream_>>>(
                    b_idx_q_qs_, b_idx_q_d_, idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, &d_pkt_->pos, b_idx_scores_, max_idx_blocks_, T, 0);
                k_qsa_idx_select_top512<<<T, 512, 0, stream_>>>(
                    b_idx_scores_, &d_pkt_->pos, b_idx_sel_blocks_, max_idx_blocks_, 0);
            } else {
                launch_proj(std::integral_constant<int, 2048>{}, lw.qsa_qkv_proj, lw.qsa_qkv_proj_q41,
                            b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 9216);
                k_qsa_prep_qk_rope_paged_int8_batch<1><<<dim3(18, T), 256, 0, stream_>>>(
                    b_qsa_qkv_, lw.attn_q_norm, lw.attn_k_norm,
                    b_qsa_q_, b_qsa_gate_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, d_pkt_, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                if (max_seq_ > 2048) {
                    launch_proj(std::integral_constant<int, 2048>{}, lw.idx_qk_proj, lw.idx_qk_proj_q41,
                                b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_idx_qk_out_, Qwen4Config::kQsaIdxQK);
                    k_qsa_idx_prep_qk_batch<<<dim3(5, T), 128, 0, stream_>>>(
                        b_idx_qk_out_, lw.idx_q_norm, lw.idx_k_norm, b_idx_q_qs_, b_idx_q_d_,
                        idx_k_buf, &d_pkt_->pos, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                    if (commit_immediately) {
                        k_qsa_idx_commit_kpool<<<1, 128, 0, stream_>>>(
                            idx_k_buf, idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                            d_page_table_, &d_pkt_->pos, 0, T);
                    }
                    const int committed_add = commit_immediately ? T : 0;
                    for (int qoff = 0; qoff < T; qoff += 64) {
                        int nq = std::min(64, T - qoff);
                        k_qsa_idx_score_blocks<<<dim3((max_idx_blocks_ + 255) / 256, (nq + 7) / 8), 256, 0, stream_>>>(
                            b_idx_q_qs_ + size_t(qoff) * 512, b_idx_q_d_ + size_t(qoff) * 16,
                            idx_k_pool_qs_[qi], idx_k_pool_d_[qi], d_page_table_, &d_pkt_->pos,
                            b_idx_scores_, max_idx_blocks_, nq, qoff, committed_add);
                        k_qsa_idx_select_top512<<<nq, 512, 0, stream_>>>(
                            b_idx_scores_, &d_pkt_->pos, b_idx_sel_blocks_ + size_t(qoff) * kIdxTopBlocks,
                            max_idx_blocks_, qoff);
                    }
                }
            }
            if (T >= kQwenFusedQsaMinBatch) {
                k_qsa_flash_paged_int8_tc_fused_batch<1, Batch1GPUPacket><<<dim3(T, 2), 128, 0, stream_>>>(
                    b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                    b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr, d_pkt_);
            } else if (T >= 4) {
                k_qsa_flash_paged_int8_splitk_batch<16, 1><<<dim3(T * 2, 16), 256, 0, stream_>>>(
                    b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, d_pkt_);
                k_qsa_flash_reduce_gated_quant_batch<16, 1><<<dim3(16, T), 256, 0, stream_>>>(
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr);
            } else {
                k_qsa_flash_paged_int8_splitk_batch<kQsaSplitK, 1><<<dim3(T * 2, kQsaSplitK), 256, 0, stream_>>>(
                    b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                    d_page_table_, (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, d_pkt_);
                k_qsa_flash_reduce_gated_quant_batch<kQsaSplitK, 1><<<dim3(16, T), 256, 0, stream_>>>(
                    b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr);
            }
            if (commit_immediately && max_seq_ > 2048 && T <= 8) {
                k_qsa_idx_commit_kpool<<<1, 128, 0, stream_>>>(
                    idx_k_buf, idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, &d_pkt_->pos, 0, T);
            }
            launch_proj(std::integral_constant<int, 4096>{}, lw.attn_output, lw.attn_output_q41,
                        b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr, b_attn_out_, 2048);
        }

        // ZERO PHB AllReduce — 4x-parallel dim3(4, T) fused attention residual + FFN RMSNorm+Quant (-0.75 ms!)
        k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256, 0, stream_>>>(
            b_attn_out_, nullptr, b_res_hc_, b_hc_lo_inj_, nullptr, 0.0f,
            lw.hc_ffn_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = true;
        if (trace_sink_ && trace_sink_->watch_t >= 0 && trace_sink_->watch_t < T) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->attn_res[il],
                                          b_res_hc_ + size_t(trace_sink_->watch_t) * 8192,
                                          8192 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }

        hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260, lw.hc_ffn_up_t, lw.hc_ffn_up_q6k, b_res_hc_, T);

        // Full EP=1 4-bit MoE (512-thread HW16 PRMT IQ4_XS + HW16 Q4_K SOA, Q8_0 dp4a router + parallel zero!)
        if (T == 1) {
            if (silex_f32_router()) {
                k_gemm_f32_router_batch<<<dim3(256, 1), 128, 0, stream_>>>(
                    lw.ffn_gate_inp, b_cur_, b_moe_logits_, 1);
            } else {
                k_gemm_q8_router_zero_exact<1><<<256, 128, 0, stream_>>>(
                    lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, nullptr);
            }
            if (trace_sink_ && trace_sink_->watch_t == 0) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->router_lg[il], b_moe_logits_,
                                              256 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
            k_moe_router_topk8_batch<<<1, 32, 0, stream_>>>(
                b_moe_logits_, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, 0, 256);
            if (model_->is_nvfp4_moe) {
                k_moe_gate_up_quant_nvfp4_prmt_t1<<<dim3(16, 8), 256, 0, stream_>>>(
                    lw.moe_gate_up_nvfp4, b_cur_qs_, b_cur_d_, b_moe_top_e_, b_moe_n_loc_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                k_moe_down_reduce_nvfp4_prmt_t1<<<2048 / 16, 256, 0, stream_>>>(
                    lw.moe_down_nvfp4, b_moe_pair_qs_, b_moe_pair_d_,
                    b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
            } else {
                k_moe_gate_up_quant_iq4_xs_prmt_t1<<<dim3(16, 8), 256, 0, stream_>>>(
                    lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_, b_moe_top_e_, b_moe_n_loc_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                k_moe_down_reduce_q4_k_hw16_t1<<<2048 / 16, 256, 0, stream_>>>(
                    lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                    b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
            }
        } else {
            const bool use_atomic = silex_moe_atomic(T);
            float* pw_buf  = use_atomic ? b_moe_pair_hid_ : nullptr;
            float* zmo_buf = use_atomic ? b_moe_out_f_    : nullptr;
            if (!dispatch_tb(T, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (silex_f32_router()) {
                    k_gemm_f32_router_batch<<<dim3(256, ny), 128, 0, stream_>>>(
                        lw.ffn_gate_inp, b_cur_, b_moe_logits_, TB);
                    if (zmo_buf != nullptr) {
                        Q4_CUDA_CHECK(cudaMemsetAsync(zmo_buf, 0, size_t(TB) * Qwen4Config::kEmbd * sizeof(float), stream_));
                    }
                } else {
                    k_gemm_q8_router_zero_exact<TB><<<256, 128, 0, stream_>>>(
                        lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, zmo_buf);
                }
                k_moe_topk8_and_group_t8<<<1, 256, 0, stream_>>>(
                    b_moe_logits_, TB, 0, 256, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_,
                    pw_buf, nullptr);
            })) {
                if (silex_f32_router()) {
                    k_gemm_f32_router_batch<<<dim3(256, ny), 128, 0, stream_>>>(lw.ffn_gate_inp, b_cur_, b_moe_logits_, T);
                } else if (use_tc) {
                    k_gemm_q8_tc_m16n8k32<2048><<<dim3(256 / 64, (T + 63) / 64), 128, 0, stream_>>>(
                        lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, 256, T);
                } else {
                    k_gemm_q8_dp4a_t8<4, 2048><<<dim3(256 / 4, ny), 128, 0, stream_>>>(
                        lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, 256, T);
                }
                k_moe_router_topk8_batch<<<T, 32, 0, stream_>>>(
                    b_moe_logits_, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, 0, 256);
                k_moe_group_experts_batch<<<1, 256, 0, stream_>>>(
                    b_moe_top_e_, b_moe_n_loc_, T, 256,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_,
                    use_tc ? b_moe_tile_e_  : nullptr,
                    use_tc ? b_moe_tile_p0_ : nullptr,
                    use_tc ? b_moe_tile_nt_ : nullptr,
                    use_tc ? b_moe_n_tiles_ : nullptr);
            }
            if (trace_sink_ && trace_sink_->watch_t >= 0 && trace_sink_->watch_t < T) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->router_lg[il],
                                              b_moe_logits_ + size_t(trace_sink_->watch_t) * 256,
                                              256 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
            if (use_tc) {
                const int max_tiles = std::min(512, 256 + (T * 8 + 63) / 64);
                if (model_->is_nvfp4_moe) {
                    k_moe_prefill_tc_gate_up_nvfp4<<<dim3(512 / 32, max_tiles), 256, 0, stream_>>>(
                        lw.moe_gate_up_nvfp4, b_cur_qs_, b_cur_d_,
                        b_moe_tile_e_, b_moe_tile_p0_, b_moe_tile_nt_, b_moe_n_tiles_,
                        b_moe_pair_tok_, b_moe_pair_hid_);
                    k_quant_moe_pairs_to_q8<<<T * 8, 128, 0, stream_>>>(
                        b_moe_pair_hid_, b_moe_uniq_off_, b_moe_n_uniq_,
                        b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                    k_moe_prefill_tc_down_nvfp4<<<dim3(2048 / 64, max_tiles), 256, 0, stream_>>>(
                        lw.moe_down_nvfp4, b_moe_pair_qs_, b_moe_pair_d_,
                        b_moe_tile_e_, b_moe_tile_p0_, b_moe_tile_nt_, b_moe_n_tiles_, b_moe_pair_out_);
                } else {
                    k_moe_prefill_tc_gate_up_iq4_xs<<<dim3(512 / 32, max_tiles), 256, 0, stream_>>>(
                        lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                        b_moe_tile_e_, b_moe_tile_p0_, b_moe_tile_nt_, b_moe_n_tiles_,
                        b_moe_pair_tok_, b_moe_pair_hid_);
                    k_quant_moe_pairs_to_q8<<<T * 8, 128, 0, stream_>>>(
                        b_moe_pair_hid_, b_moe_uniq_off_, b_moe_n_uniq_,
                        b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                    k_moe_prefill_tc_down_q4_k<<<dim3(2048 / 64, max_tiles), 256, 0, stream_>>>(
                        lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                        b_moe_tile_e_, b_moe_tile_p0_, b_moe_tile_nt_, b_moe_n_tiles_, b_moe_pair_out_);
                }
                k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, stream_>>>(
                    b_moe_pair_out_, b_moe_s2p_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
            } else if (model_->is_nvfp4_moe) {
                const bool use_moe_hw16 = silex_moe_hw16();
                if (use_moe_hw16 && T <= 8) {
                    k_moe_batch_gate_up_quant_nvfp4_hw16<<<dim3(16, max_u), 512, 0, stream_>>>(
                        lw.moe_gate_up_nvfp4, b_cur_qs_, b_cur_d_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                        b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                } else {
                    k_moe_batch_gate_up_quant_nvfp4_prmt<<<dim3(16, max_u), 256, 0, stream_>>>(
                        lw.moe_gate_up_nvfp4, b_cur_qs_, b_cur_d_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                        b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                }
                if (use_atomic) {
                    k_moe_batch_down_nvfp4_prmt_atomic<<<dim3(128, std::min(48, max_u)), 256, 0, stream_>>>(
                        lw.moe_down_nvfp4, b_moe_pair_qs_, b_moe_pair_d_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_,
                        b_moe_pair_tok_, pw_buf, b_moe_out_f_);
                } else {
                    k_moe_batch_down_nvfp4_prmt<<<dim3(128, max_u), 256, 0, stream_>>>(
                        lw.moe_down_nvfp4, b_moe_pair_qs_, b_moe_pair_d_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_out_);
                    k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, stream_>>>(
                        b_moe_pair_out_, b_moe_s2p_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
                }
            } else {
                const bool use_moe_hw16 = silex_moe_hw16();
                if (use_moe_hw16 && T <= 8) {
                    k_moe_batch_gate_up_quant_iq4_xs_hw16<<<dim3(16, max_u), 512, 0, stream_>>>(
                        lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                        b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                } else {
                    k_moe_batch_gate_up_quant_iq4_xs_prmt<<<dim3(16, max_u), 256, 0, stream_>>>(
                        lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                        b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
                }
                if (use_atomic) {
                    k_moe_batch_down_q4_k_hw16_atomic<<<dim3(128, std::min(48, max_u)), 256, 0, stream_>>>(
                        lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_,
                        b_moe_pair_tok_, pw_buf, b_moe_out_f_);
                } else {
                    k_moe_batch_down_q4_k_hw16<<<dim3(128, max_u), 256, 0, stream_>>>(
                        lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                        b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_out_);
                    k_moe_reduce_det_batch<<<dim3(2048 / 256, T), 256, 0, stream_>>>(
                        b_moe_pair_out_, b_moe_s2p_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);
                }
            }
        }

        // 1x-W-Read 128x128 Shared Expert GU -> L2 mid_f32 -> 256-CTA Shared-Mem Q8_1 DP4A Down (or INT8 TC for prefill!)
        if (use_tc) {
            if (lw.ffn_gate_up_shexp_q41.w_pair != nullptr) {
                k_gemm_q4_1_tc_prefill<2048><<<dim3(1024 / 64, (T + 63) / 64), 128, 0, stream_>>>(
                    lw.ffn_gate_up_shexp_q41, b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 1024, T);
            } else {
                k_gemm_q8_tc_m16n8k32<2048><<<dim3(1024 / 64, (T + 63) / 64), 128, 0, stream_>>>(
                    lw.ffn_gate_up_shexp, b_cur_qs_, b_cur_d_, b_qsa_qkv_, 1024, T);
            }
            k_shexp_silu_mul_quant_and_gate_tc<<<T, 512, 0, stream_>>>(
                b_qsa_qkv_, lw.ffn_gate_inp_shexp, b_cur_, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
            k_gemm_q8_tc_m16n8k32<512><<<dim3(2048 / 64, (T + 63) / 64), 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_out_f_, 2048, T);
            k_shexp_apply_scalar_gate<<<T, 256, 0, stream_>>>(b_shexp_out_f_, b_shexp_gate_s_);
        } else if (lw.ffn_gate_up_shexp_q41.w_pair != nullptr) {
            if (!dispatch_tb(T, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                k_gemm_q4_1_tc_splitk<16, 2048, TB><<<1024 / 16, 16 * 32, 0, stream_>>>(
                    lw.ffn_gate_up_shexp_q41, b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 1024);
                k_shexp_silu_mul_f32_and_gate<<<TB, 512, 0, stream_>>>(
                    b_qsa_qkv_, lw.ffn_gate_inp_shexp, b_cur_, b_shexp_mid_f_, b_shexp_gate_s_);
                k_shexp_down_q8_dp4a<TB><<<256, 128, 0, stream_>>>(
                    lw.ffn_down_shexp, b_shexp_mid_f_, b_shexp_gate_s_, b_shexp_out_f_);
            })) {
                k_gemm_q4_1_tc_any_t<8, 2048><<<dim3(1024 / 16, ny), 8 * 32, 0, stream_>>>(
                    lw.ffn_gate_up_shexp_q41, b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 1024, T);
                k_shexp_silu_mul_quant_and_gate_tc<<<T, 512, 0, stream_>>>(
                    b_qsa_qkv_, lw.ffn_gate_inp_shexp, b_cur_, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
                k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, stream_>>>(
                    lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_, b_shexp_out_f_, T);
            }
        } else if (!dispatch_tb(T, [&](auto TB_tag) {
            constexpr int TB = decltype(TB_tag)::value;
            k_shexp_gu_f32_exact<TB><<<128, 128, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_qsa_qkv_, b_shexp_gate_s_);
            k_shexp_down_q8_dp4a<TB><<<256, 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_qsa_qkv_, b_shexp_gate_s_, b_shexp_out_f_);
        })) {
            k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, T), 256, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
            k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_, b_shexp_out_f_, T);
        }

        // Fuse MoE + SharedExpert + optional cvec + next-layer RMSNorm+Quant (4x-parallel dim3(4, T)!)
        const bool fuse_next = (il + 1 < Qwen4Config::kLayers && (il + 1) != Qwen4Config::kPleLayer);
        const float* next_nw = fuse_next ? model_->layers[il + 1].hc_attn_norm
                                         : ((il + 1 == Qwen4Config::kLayers && compute_logits && !(commit_immediately && T > 1))
                                                ? model_->out_hc_norm : nullptr);
        k_hc_combine_and_norm_stream_batch<<<dim3(4, T), 256, 0, stream_>>>(
            b_moe_out_f_, b_shexp_out_f_, b_res_hc_, b_hc_lo_inj_,
            lw.cvec_dir, model_->cvec_scale,
            next_nw, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = (next_nw != nullptr);
        if (trace_sink_ && trace_sink_->watch_t >= 0 && trace_sink_->watch_t < T) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->moe_res[il],
                                          b_res_hc_ + size_t(trace_sink_->watch_t) * 8192,
                                          8192 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
    }

    if (compute_logits) {
        const bool last_only = (commit_immediately && T > 1);
        if (last_only) hc_norm_ready = false; // res_lm points to token T-1, not slot 0 of b_hc_xn_!
        const int  T_lm      = last_only ? 1 : T;
        const int  ny_lm     = (T_lm + 7) / 8;
        const float* res_lm  = last_only ? (b_res_hc_ + size_t(T - 1) * 8192) : b_res_hc_;
        const int lm_blocks  = (Qwen4Config::kVocab + 7) / 8;

        hc_mix(model_->out_hc_norm, model_->out_hc_down, 256, model_->out_hc_up_t, model_->out_hc_up_q6k, res_lm, T_lm);
        const bool write_logits = need_sampling_stats || force_write_logits;
        if (model_->is_q6k_lm) {
            if (!dispatch_tb(T_lm, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (write_logits) {
                    k_lmhead_q6_k_argmax_exact<TB, true><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                        b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                } else {
                    k_lmhead_q6_k_argmax_exact<TB, false><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                        nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                }
            })) {
                k_lmhead_q6_k_batch_argmax<<<dim3(lm_blocks, ny_lm), 256, 0, stream_>>>(
                    model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                    b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, T_lm);
            }
        } else {
            if (!dispatch_tb(T_lm, [&](auto TB_tag) {
                constexpr int TB = decltype(TB_tag)::value;
                if (write_logits) {
                    k_lmhead_q8_dp4a_argmax_exact<TB, true><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_full, b_cur_qs_, b_cur_d_,
                        b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                } else {
                    k_lmhead_q8_dp4a_argmax_exact<TB, false><<<lm_blocks, 256, 0, stream_>>>(
                        model_->lm_head_full, b_cur_qs_, b_cur_d_,
                        nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
                }
            })) {
                k_lmhead_batch_dp4a_argmax<<<dim3(lm_blocks, ny_lm), 256, 0, stream_>>>(
                    model_->lm_head_full, b_cur_qs_, b_cur_d_,
                    b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, T_lm);
            }
        }

        if (!need_sampling_stats) {
            k_reduce_argmax_batch_stage2<<<T_lm, 256, 0, stream_>>>(
                b_lm_blk_val_, b_lm_blk_idx_, lm_blocks, b_lm_best_val_, b_lm_best_idx_);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_v_, b_lm_best_val_, T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_i_, b_lm_best_idx_, T_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        } else {
            const int32_t* dev_draft_ids = nullptr;
            const float*   dev_inv_temps = nullptr;
            if (draft_ids_for_stats != nullptr) {
                std::memcpy(h_samp_ti_, draft_ids_for_stats, T_lm * sizeof(int32_t));
                Q4_CUDA_CHECK(cudaMemcpyAsync(b_draft_ids_, h_samp_ti_, T_lm * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                dev_draft_ids = b_draft_ids_;
            } else if (force_write_logits && T_lm <= kMaxVerifyT) {
                // Inside 100%-graphed stochastic verify capture: read draft_ids & inv_temps directly from d_pkt_!
                dev_draft_ids = d_pkt_->draft_ids;
                dev_inv_temps = d_pkt_->inv_temps;
            }
            launch_logits_stats_and_topk(
                stream_, T_lm,
                b_lm_logits_, dev_draft_ids,
                Qwen4Config::kVocab, 0, inv_temp,
                b_samp_c_max_, b_samp_c_se_, b_samp_c_tv_, b_samp_c_ti_,
                b_samp_max_, b_samp_se_, b_samp_dl_, b_samp_tv_, b_samp_ti_,
                dev_inv_temps);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_, b_samp_max_, T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_,  b_samp_se_,  T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_dl_,  b_samp_dl_,  T_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_,  b_samp_tv_,  T_lm * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_,  b_samp_ti_,  T_lm * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
    }
}

void Qwen4Engine1GPU::capture_graphs() {
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    auto cap = [&](cudaGraphExec_t& exec, int T, bool commit_now, bool taps, bool stoch = false) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_batch(T, commit_now, /*compute_logits=*/true, stoch, nullptr, 1.0f, taps, stoch);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(exec, stream_));
    };
    cap(g_t1_decode_, 1, true,  false, false);
    for (int tv = 2; tv <= 8; ++tv) {
        cap(g_v_[tv],       tv, false, true, false);
        cap(g_v_stoch_[tv], tv, false, true, true);
    }
    cap(g_v16_, 16, false, true, false);
    {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_batch(kMaxChunkT, /*commit_immediately=*/true, /*compute_logits=*/false, false, nullptr, 1.0f, false, false);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_pf_chunk_, g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_pf_chunk_, stream_));
    }
    for (int nc = 1; nc <= 8; ++nc) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(copy_s_, cudaStreamCaptureModeRelaxed));
        k_ple_commit_hist<<<32, 256, 0, copy_s_>>>(b_ple_normed_, ple_hist_, d_pkt_, 0, nc);
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (!Qwen4Config::is_qsa(il)) {
                const int gi = Qwen4Config::gdn_idx(il);
                const auto& lw = model_->layers[il];
                k_gdn_commit_conv_hist<1><<<32, 256, 0, copy_s_>>>(b_gdn_in_[gi], gdn_conv_[gi], nc);
                k_gdn_recurrent_batch<1><<<dim3(32, 16), dim3(32, 8), 0, copy_s_>>>(
                    b_gdn_qkv_[gi], b_gdn_in_[gi], lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], nullptr, nc, true);
            } else if (max_seq_ > 2048) {
                const int qi = Qwen4Config::qsa_idx(il);
                k_qsa_idx_commit_kpool<<<1, 128, 0, copy_s_>>>(
                    b_idx_k_save_[qi], idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, &d_pkt_->pos, 0, nc);
            }
        }
        Q4_CUDA_CHECK(cudaStreamEndCapture(copy_s_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_commit_[nc], g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_commit_[nc], copy_s_));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
    Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
    std::printf("[silex-1gpu] Captured CUDA Graphs on GPU%d (T=1 + T=2..8 greedy/stoch + T=16 verify + commit[1..8], 40L, ZERO AllReduce!)\n", dev_id_);
}

void Qwen4Engine1GPU::run_batch(
    const int32_t* tokens, int T, bool commit_immediately,
    bool compute_logits, bool need_sampling_stats,
    const int32_t* draft_ids_for_stats, float inv_temp,
    bool capture_taps, const float* img_embs, int n_img, int* img_cursor,
    bool force_write_logits
) {
    const int pos0 = pos_;
    h_pkt_->pos = pos0;
    h_pkt_->T   = T;
    if (need_sampling_stats && T <= kMaxVerifyT) {
        for (int t = 0; t < T; ++t) {
            h_pkt_->draft_ids[t] = draft_ids_for_stats ? draft_ids_for_stats[t] : -1;
            h_pkt_->inv_temps[t] = inv_temp;
        }
    }
    constexpr int32_t kImagePadTok = 248056;
    for (int t = 0; t < T; ++t) {
        int32_t cur = tokens[t];
        int32_t p1 = (t >= 1) ? tokens[t - 1] : ((pos0 >= 1) ? history_[pos0 - 1] : -1);
        int32_t p2 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? ((pos0 >= 1) ? history_[pos0 - 1] : -1)
                                                          : ((pos0 >= 2) ? history_[pos0 - 2] : -1));
        if (cur == kImagePadTok && img_embs && img_cursor && *img_cursor < n_img) {
            std::memcpy(h_pkt_->emb + size_t(t) * 2048, img_embs + size_t(*img_cursor) * 2048, 2048 * sizeof(float));
            (*img_cursor)++;
        } else {
            model_->lookup_token_embd(cur, h_pkt_->emb + size_t(t) * 2048);
        }
        model_->lookup_ple_embd(cur, p1, p2, h_pkt_->ple + size_t(t) * 2048);
    }

    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_commit_, 0));
        commit_inflight_ = false;
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_pkt_, h_pkt_, offsetof(Batch1GPUPacket, emb) + size_t(T) * 2048 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_pkt_->ple, h_pkt_->ple, size_t(T) * 2048 * sizeof(float), cudaMemcpyHostToDevice, stream_));

    const bool is_slot0 = (d_page_table_ == slot_page_tbl_[0]);
    bool use_t1_g = use_graphs_ && is_slot0 && !trace_sink_ && commit_immediately && compute_logits && !capture_taps && !need_sampling_stats && !force_write_logits && (T == 1);
    bool use_pf_g = use_graphs_ && is_slot0 && !trace_sink_ && commit_immediately && !compute_logits && !capture_taps && !need_sampling_stats && !force_write_logits && (T == kMaxChunkT) && (g_pf_chunk_ != nullptr);
    bool use_v_g  = use_graphs_ && is_slot0 && !trace_sink_ && !commit_immediately && compute_logits && !force_write_logits &&
                    ((T >= 2 && T <= 8) || (!need_sampling_stats && T == 16));

    if (use_t1_g) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_t1_decode_, stream_));
    } else if (use_pf_g) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_pf_chunk_, stream_));
    } else if (use_v_g) {
        cudaGraphExec_t vg = (T >= 2 && T <= 8)
                           ? (need_sampling_stats ? g_v_stoch_[T] : g_v_[T])
                           : g_v16_;
        Q4_CUDA_CHECK(cudaGraphLaunch(vg, stream_));
    } else {
        record_batch(T, commit_immediately, compute_logits, need_sampling_stats, draft_ids_for_stats, inv_temp, capture_taps, force_write_logits);
    }

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (commit_immediately) {
        if (capture_taps && dflash2_.is_loaded()) {
            dflash2_.append_context_taps(d_taps_, pos0, T, stream_);
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        for (int t = 0; t < T; ++t) {
            history_.push_back(tokens[t]);
            suffix_.append(tokens[t]);
        }
        pos_ += T;
        pending_T_ = 0;
    } else {
        pending_pos0_ = pos0;
        pending_T_ = T;
        pending_has_taps_ = capture_taps;
        for (int t = 0; t < T; ++t) pending_tokens_[t] = tokens[t];
    }
}

void Qwen4Engine1GPU::commit_batch(int n_commit, bool sync) {
    if (pending_T_ <= 0 || n_commit <= 0) return;
    n_commit = std::min(n_commit, pending_T_);
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));

    // Launch CUDA-Graphed PLE + 30x GDN + 10x QSA-idx commit on copy_s_ (slot 0 only; sid>=1 uses eager pointers!)
    const bool is_slot0 = (d_page_table_ == slot_page_tbl_[0]);
    if (use_graphs_ && is_slot0 && n_commit >= 1 && n_commit <= 8 && g_commit_[n_commit]) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_commit_[n_commit], copy_s_));
    } else {
        k_ple_commit_hist<Batch1GPUPacket><<<32, 256, 0, copy_s_>>>(b_ple_normed_, ple_hist_, nullptr, pending_pos0_, n_commit);
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (!Qwen4Config::is_qsa(il)) {
                const int gi = Qwen4Config::gdn_idx(il);
                const auto& lw = model_->layers[il];
                k_gdn_commit_conv_hist<1><<<32, 256, 0, copy_s_>>>(b_gdn_in_[gi], gdn_conv_[gi], n_commit);
                if (n_commit > 16) {
                    k_gdn_recurrent_prefill_batch<1><<<dim3(32, 16), dim3(32, 8), 0, copy_s_>>>(
                        b_gdn_qkv_[gi], b_gdn_in_[gi], lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], nullptr, n_commit, true);
                } else {
                    k_gdn_recurrent_batch<1><<<dim3(32, 16), dim3(32, 8), 0, copy_s_>>>(
                        b_gdn_qkv_[gi], b_gdn_in_[gi], lw.ssm_a, lw.ssm_dt, gdn_ssm_[gi], nullptr, n_commit, true);
                }
            } else if (max_seq_ > 2048) {
                const int qi = Qwen4Config::qsa_idx(il);
                k_qsa_idx_commit_kpool<<<1, 128, 0, copy_s_>>>(
                    b_idx_k_save_[qi], idx_k_tail_[qi], idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_page_table_, nullptr, pending_pos0_, n_commit);
            }
        }
    }
    Q4_CUDA_CHECK(cudaEventRecord(ev_commit_, copy_s_));
    commit_inflight_ = true;

    // Append context taps on stream_ so the immediately-following draft_block_1gpu sees them!
    if (pending_has_taps_ && dflash2_.is_loaded()) {
        dflash2_.append_context_taps(d_taps_, pending_pos0_, n_commit, stream_);
    }
    if (sync) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        commit_inflight_ = false;
    }
    for (int t = 0; t < n_commit; ++t) history_.push_back(pending_tokens_[t]);
    pos_ += n_commit;
    pending_T_ = 0;
}

int32_t Qwen4Engine1GPU::step_token(int32_t token_id, bool compute_logits, float* out_logits_full) {
    const bool want_lg = compute_logits && (out_logits_full != nullptr);
    run_batch(&token_id, 1, /*commit_immediately=*/true, compute_logits, false, nullptr, 1.0f, false,
              nullptr, 0, nullptr, want_lg);
    if (want_lg) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
        Q4_CUDA_CHECK(cudaMemcpy(out_logits_full, b_lm_logits_,
                                 size_t(Qwen4Config::kVocab) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return compute_logits ? h_best_i_[0] : -1;
}

int32_t Qwen4Engine1GPU::prefill_tokens(const int32_t* tokens, int n, const float* img_embs, int n_img,
                                        float* out_logits_full) {
    int img_cursor = 0;
    for (int off = 0; off < n; off += kMaxChunkT) {
        int nb = std::min(kMaxChunkT, n - off);
        bool is_last = (off + nb == n);
        bool need_taps = dflash2_.is_loaded() && (off + nb > n - DFlash2Drafter::kWindow);
        bool want_lg = is_last && (out_logits_full != nullptr);
        run_batch(tokens + off, nb, true, is_last, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor, want_lg);
        if (want_lg) {
            Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
            Q4_CUDA_CHECK(cudaMemcpy(out_logits_full, b_lm_logits_,
                                     size_t(Qwen4Config::kVocab) * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    return h_best_i_[0];
}

void Qwen4Engine1GPU::ensure_shortlist_certified_1gpu(int pos_t, ShardedPosDist& d, const SamplingParams* sp_cert) {
    if (sp_cert == nullptr || SpeculativeSampler::shortlist_is_certified(d, *sp_cert)) return;
    std::vector<float> full_lg(Qwen4Config::kVocab);
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMemcpy(full_lg.data(),
                             b_lm_logits_ + size_t(pos_t) * Qwen4Config::kVocab,
                             size_t(Qwen4Config::kVocab) * sizeof(float), cudaMemcpyDeviceToHost));
    d.cands.resize(Qwen4Config::kVocab);
    for (int i = 0; i < Qwen4Config::kVocab; ++i) d.cands[i] = {full_lg[i], i};
    std::sort(d.cands.begin(), d.cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
}

struct Qwen4Engine1GPU::SpecOps {
    static constexpr int kMaxVerifyT = Qwen4Engine1GPU::kMaxVerifyT;
    Qwen4Engine1GPU& e;
    float anchor_emb[2048] = {};
    bool dflash2_loaded() const { return e.dflash2_.is_loaded(); }
    bool allow_t1_greedy_fallback(bool) const { return true; }
    void draft_dflash2(int32_t anc, const SamplingParams* sp_opt, FastRng* rng_opt,
                       int32_t d7[7], float p7[7], DraftDist* q7) {
        e.model_->lookup_token_embd(anc, anchor_emb);
        e.dflash2_.draft_block_1gpu(e.pos_, anc, anchor_emb, e.model_->lm_head_full,
                                    e.stream_, e.b_lm_logits_, d7, p7, sp_opt, rng_opt, q7,
                                    e.model_->lm_head_q6k);
    }
    int32_t step_t1_greedy(int32_t anc) { return e.step_token(anc, true); }
    void verify_greedy(const int32_t* buf, int T, int32_t* out_argmax) {
        e.run_batch(buf, T, false, true, false, nullptr, 1.0f, e.dflash2_.is_loaded());
        for (int t = 0; t < T; ++t) out_argmax[t] = e.h_best_i_[t];
    }
    void verify_stochastic(const int32_t* buf, int T, const int32_t* draft_ids_stats,
                           const SamplingParams& sp_in, std::vector<ShardedPosDist>& pos_dists) {
        const float inv_t = 1.0f / std::max(sp_in.temperature, 1e-5f);
        e.run_batch(buf, T, false, true, true, draft_ids_stats, inv_t, e.dflash2_.is_loaded());
        pos_dists.resize(T);
        for (int t = 0; t < T; ++t) {
            auto& d = pos_dists[t];
            d.global_max = e.h_samp_max_[t];
            d.global_sum_exp = double(e.h_samp_se_[t]);
            d.draft_logit = e.h_samp_dl_[t];
            d.cands.resize(kSampleTopK);
            for (int k = 0; k < kSampleTopK; ++k) {
                d.cands[k] = {e.h_samp_tv_[t * kSampleTopK + k], e.h_samp_ti_[t * kSampleTopK + k]};
            }
            e.ensure_shortlist_certified_1gpu(t, d, &sp_in);
        }
    }
    void commit(int n_commit, bool sync) { e.commit_batch(n_commit, sync); }
};

std::vector<int32_t> Qwen4Engine1GPU::generate_speculative(
    const std::vector<int32_t>& prompt, int max_new_tokens,
    const SamplingParams& sp, bool use_dflash2, bool use_suffix,
    int32_t eos_id, Spec1GPUStats& stats,
    const float* img_embs, int n_img, std::function<void(int32_t)> on_token
) {
    stats = Spec1GPUStats{};
    stats.prompt_tokens = static_cast<int>(prompt.size());
    std::vector<int32_t> gen;
    if (prompt.empty() || max_new_tokens <= 0) return gen;

    reset_sequence();
    FastRng rng(sp.seed);
    const bool greedy = (sp.temperature <= 0.0f);

    auto tp0 = std::chrono::steady_clock::now();
    int32_t anchor = -1;
    if (greedy) {
        anchor = prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), img_embs, n_img);
    } else {
        int img_cursor = 0;
        int n = static_cast<int>(prompt.size());
        if (n > 1) {
            for (int off = 0; off < n - 1; off += kMaxChunkT) {
                int nb = std::min(kMaxChunkT, (n - 1) - off);
                bool need_taps = dflash2_.is_loaded() && (off + nb > n - DFlash2Drafter::kWindow);
                run_batch(prompt.data() + off, nb, true, false, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
            }
        }
        int32_t last_p = prompt.back();
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        run_batch(&last_p, 1, false, true, true, nullptr, inv_t, dflash2_.is_loaded(), img_embs, n_img, &img_cursor);
        ShardedPosDist d;
        d.global_max = h_samp_max_[0];
        d.global_sum_exp = double(h_samp_se_[0]);
        d.draft_logit = -1e30f;
        d.cands.resize(kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[k], h_samp_ti_[k]};
        ensure_shortlist_certified_1gpu(0, d, &sp);
        commit_batch(1);
        std::vector<ShardedPosDist> d1 = {d};
        auto dec = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sp, rng);
        anchor = dec.accepted_tokens[0];
    }
    stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    auto is_stop = [&](int32_t tok) { return tok < 0 || tok == eos_id || tok == 248044 || tok == 248046; };
    if (is_stop(anchor)) return gen;
    gen.push_back(anchor);
    suffix_.append(anchor);
    if (on_token) on_token(anchor);

    auto td0 = std::chrono::steady_clock::now();
    SpecOps ops{*this};

    while (static_cast<int>(gen.size()) < max_new_tokens && pos_ + kMaxVerifyT < max_seq_) {
        const int rem = max_new_tokens - static_cast<int>(gen.size());
        const int max_k = std::min(kMaxVerifyT - 1, rem);
        SpecStepResult step = run_speculative_step(
            ops, suffix_, spec_policy_, anchor, max_k, sp, rng,
            use_dflash2, use_suffix, /*adaptive_dflash=*/true, /*sync_commit=*/false, &stats);

        bool hit_eos = false;
        for (int32_t tok : step.tokens) {
            if (is_stop(tok)) { hit_eos = true; break; }
            gen.push_back(tok);
            suffix_.append(tok);
            if (on_token) on_token(tok);
            if (static_cast<int>(gen.size()) >= max_new_tokens) break;
        }
        if (hit_eos) break;
        anchor = step.tokens.back();
    }
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }

    stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    stats.generated_tokens = static_cast<int>(gen.size());
    return gen;
}

// =============================================================================
// 1-GPU Multi-Slot Ragged Continuous Batching (B = 1..16 on 1x RTX 3090!)
// =============================================================================

int Qwen4Engine1GPU::alloc_slot() {
    for (int sid = 0; sid < max_slots_; ++sid) {
        if (!slots_[sid].active) {
            if (sid == 0) prefix_cache_.discard_staged();
            slots_[sid].active = true;
            slots_[sid].pos = 0;
            slots_[sid].history.clear();
            slots_[sid].pages.clear();
            Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
            if (commit_inflight_) {
                Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
                commit_inflight_ = false;
            }
            Q4_CUDA_CHECK(cudaMemsetAsync(slot_ple_hist_[sid], 0, 9 * 8192 * sizeof(float), stream_));
            for (int g = 0; g < 30; ++g) {
                Q4_CUDA_CHECK(cudaMemsetAsync(slot_gdn_conv_[sid][g], 0, 3 * 8192 * sizeof(float), stream_));
                Q4_CUDA_CHECK(cudaMemsetAsync(slot_gdn_ssm_[sid][g],  0, 32ULL * 128 * 128 * sizeof(float), stream_));
            }
            for (int q = 0; q < 10; ++q) {
                Q4_CUDA_CHECK(cudaMemsetAsync(slot_idx_tail_[sid][q], 0, 4 * 128 * sizeof(float), stream_));
            }
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            return sid;
        }
    }
    return -1;
}

void Qwen4Engine1GPU::free_slot(int sid) {
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active) return;
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }
    prefix_cache_.release_slot_pages_on_free(
        sid, slots_[sid].pos, slots_[sid].history, slots_[sid].pages, free_pages_);
    slots_[sid].history.clear();
    slots_[sid].pos = 0;
    slots_[sid].active = false;
}

void Qwen4Engine1GPU::discard_slot(int sid) {
    if (sid == 0) prefix_cache_.discard_staged();
    free_slot(sid);
}

bool Qwen4Engine1GPU::ensure_slot_pages(int sid, int needed_tokens) {
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active) return false;
    const int cur_pages = static_cast<int>(slots_[sid].pages.size());
    const int needed_pages = (std::max(1, needed_tokens) + kKvPageSize - 1) / kKvPageSize;
    if (needed_pages > cur_pages) {
        if (!prefix_cache_.ensure_free_pages_for(needed_pages - cur_pages, free_pages_)) {
            return false;
        }
    }
    int old_n = 0, add = 0;
    if (!alloc_kv_slot_pages(slots_[sid].pages, free_pages_, needed_tokens, kKvPageSize, old_n, add)) {
        return false;
    }
    if (add == 0) return true;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(
        slot_page_tbl_[sid] + old_n, slots_[sid].pages.data() + old_n,
        size_t(add) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return true;
}

void Qwen4Engine1GPU::bind_slot_as_active(int sid) {
    ple_hist_     = slot_ple_hist_[sid];
    d_page_table_ = slot_page_tbl_[sid];
    for (int g = 0; g < 30; ++g) {
        gdn_conv_[g] = slot_gdn_conv_[sid][g];
        gdn_ssm_[g]  = slot_gdn_ssm_[sid][g];
    }
    for (int q = 0; q < 10; ++q) {
        idx_k_tail_[q] = slot_idx_tail_[sid][q];
    }
    pos_ = slots_[sid].pos;
    history_ = slots_[sid].history;
    pending_T_ = 0;
}

int32_t Qwen4Engine1GPU::prefill_slot(
    int sid, const int32_t* tokens, int n,
    const float* img_embs, int n_img,
    const SamplingParams& sp, FastRng& rng,
    bool* out_of_kv
) {
    if (out_of_kv) *out_of_kv = false;
    prefix_cache_.reset_last_hit();
    if (sid < 0 || sid >= max_slots_ || !slots_[sid].active || n <= 0) return -1;
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }

    const int pos = slots_[sid].pos;
    if (n > max_seq_ - pos) {
        if (out_of_kv) *out_of_kv = true;
        return -2;
    }
    const int needed_tokens = std::min(max_seq_, pos + n + kMaxVerifyT + 64);
    const int needed_pages  = (std::max(1, needed_tokens) + kKvPageSize - 1) / kKvPageSize;
    const int cur_pages     = static_cast<int>(slots_[sid].pages.size());
    const int add_pages     = std::max(0, needed_pages - cur_pages);
    if (static_cast<int>(free_pages_.size()) + prefix_cache_.reclaimable_pages() < add_pages) {
        if (out_of_kv) *out_of_kv = true;
        return -2;
    }

    const bool eligible = sid == 0 && n_img == 0;
    const auto plan = prefix_cache_.prepare_prefill(
        slots_[sid], tokens, n, eligible, dflash2_.is_loaded(), DFlash2Drafter::kWindow, kMaxChunkT, free_pages_);
    if (plan.restore_tokens) checkpoint_.restore(slots_[sid].pages, dflash2_);
    if (!ensure_slot_pages(sid, needed_tokens)) {
        if (out_of_kv) *out_of_kv = true;
        return -2;
    }

    bind_slot_as_active(sid);
    if (sid == 0) {
        suffix_.reset();
        if (plan.restore_tokens) suffix_.append_batch(slots_[0].history.data(), plan.restore_tokens);
        else dflash2_.reset();
    }

    int32_t next_tok = -1;
    int img_cursor = 0;
    const bool greedy = (sp.temperature <= 0.0f);
    if (greedy) {
        for (int off = plan.restore_tokens; off < n; ) {
            const int nb = next_qwen_prefill_chunk(off, n, kMaxChunkT, plan.save_cut);
            const bool is_last = (off + nb == n);
            const bool need_taps = (sid == 0 && dflash2_.is_loaded() && (off + nb > plan.tap_cutoff));
            run_batch(tokens + off, nb, true, is_last, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
            off += nb;
            if (off == plan.save_cut) {
                checkpoint_.save(prefix_cache_, history_, dflash2_);
            }
        }
        next_tok = h_best_i_[0];
    } else {
        for (int off = plan.restore_tokens; off < n - 1; ) {
            const int nb = next_qwen_prefill_chunk(off, n - 1, kMaxChunkT, plan.save_cut);
            const bool need_taps = (sid == 0 && dflash2_.is_loaded() && (off + nb > plan.tap_cutoff));
            run_batch(tokens + off, nb, true, false, false, nullptr, 1.0f, need_taps, img_embs, n_img, &img_cursor);
            off += nb;
            if (off == plan.save_cut) {
                checkpoint_.save(prefix_cache_, history_, dflash2_);
            }
        }
        int32_t last_p = tokens[n - 1];
        const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        run_batch(&last_p, 1, false, true, true, nullptr, inv_t, sid == 0 && dflash2_.is_loaded(), img_embs, n_img, &img_cursor);
        ShardedPosDist d;
        d.global_max = h_samp_max_[0];
        d.global_sum_exp = double(h_samp_se_[0]);
        d.draft_logit = -1e30f;
        d.cands.resize(kSampleTopK);
        for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[k], h_samp_ti_[k]};
        ensure_shortlist_certified_1gpu(0, d, &sp);
        commit_batch(1, /*sync=*/true);
        std::vector<ShardedPosDist> d1 = {d};
        next_tok = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sp, rng).accepted_tokens[0];
    }

    slots_[sid].pos = pos_;
    slots_[sid].history = history_;
    if (sid == 0 && next_tok >= 0) suffix_.append(next_tok);
    return next_tok;
}

void Qwen4Engine1GPU::resync_slot0_suffix(int32_t anchor) {
    resync_suffix_from_history(suffix_, slots_[0].history, anchor);
}

std::vector<int32_t> Qwen4Engine1GPU::step_slot0_speculative(
    int32_t anchor, int max_k,
    const SamplingParams& sp, FastRng& rng,
    bool use_dflash2, bool use_suffix,
    Spec1GPUStats* stats
) {
    bind_slot_as_active(0);
    if (!ensure_slot_pages(0, pos_ + kMaxVerifyT + 16)) return {};

    SpecOps ops{*this};

    SpecStepResult step = run_speculative_step(
        ops, suffix_, spec_policy_, anchor, max_k, sp, rng,
        use_dflash2, use_suffix, /*adaptive_dflash=*/true, /*sync_commit=*/false, stats);

    slots_[0].pos = pos_;
    sync_slot0_history(slots_[0].history, history_, step.used_t1_fast_path ? 0 : step.n_commit);
    for (int32_t tok : step.tokens) {
        if (tok >= 0) suffix_.append(tok);
    }
    return step.tokens;
}

void Qwen4Engine1GPU::record_ragged(int B, bool need_sampling_stats, float inv_temp, bool force_write_logits) {
    const int ny    = (B + 7) / 8;
    const int max_u = std::min(256, B * 8);

    k_init_ragged_input<<<dim3(16, B), 128, 0, stream_>>>(d_rpkt_, b_res_hc_, b_ple_emb_qs_, b_ple_emb_d_);

    const bool use_q41 = (model_->dense_q41_mask != 0);
    float* b_cur_s_ptr  = use_q41 ? b_cur_s_     : nullptr;
    float* b_attn_s_ptr = use_q41 ? b_attn_in_s_ : nullptr;

    auto launch_proj_ragged = [&](auto K_tag, MatQ8_0 W8, MatQ4_1_MMA W41,
                                  const int8_t* xqs, const float* xd, const float* xs, float* y, int N) {
        constexpr int K = decltype(K_tag)::value;
        if (W41.w_pair != nullptr) {
            k_gemm_q4_1_tc_any_t<8, K><<<dim3(N / 16, ny), 8 * 32, 0, stream_>>>(W41, xqs, xd, xs, y, N, B);
        } else {
            k_gemm_q8_dp4a_t8<4, K><<<dim3((N + 3) / 4, ny), 128, 0, stream_>>>(W8, xqs, xd, y, N, B);
        }
    };

    bool hc_norm_ready = false;
    auto hc_mix = [&](const float* w_norm, MatQ8_0 w_down_inj, int down_rows,
                      MatQ8_0 w_up_t, MatQ6_K_SOA w_up_q6k) {
        if (!hc_norm_ready) {
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(
                b_res_hc_, w_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        }
        hc_norm_ready = false;
        if (B == 8) {
            k_hc_down_batch_splitk8_exact<8><<<down_rows, 256, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_ts<4><<<dim3(64, 2), 512, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, 8, nullptr, 0, b_cur_s_ptr);
            } else {
                k_hc_up_mix_quant_ts<4><<<dim3(64, 2), 256, 0, stream_>>>(
                    w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, b_cur_s_ptr);
            }
        } else {
            k_hc_down_batch_splitk4_t8<<<dim3(down_rows, ny), 128, 0, stream_>>>(
                w_down_inj, b_hc_xn_qs_, b_hc_xn_d_, b_hc_lo_inj_, down_rows, B);
            if (w_up_q6k.qs != nullptr) {
                k_hc_up_mix_quant_q6k_batch<<<dim3(64, (B + 3) / 4), 256, 0, stream_>>>(
                    w_up_q6k, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, B, nullptr, 0, b_cur_s_ptr);
            } else {
                k_hc_up_mix_quant_batch_dp4a<<<dim3(64, ny), 256, 0, stream_>>>(
                    w_up_t, b_hc_lo_inj_, down_rows, b_hc_xn_, b_cur_, b_cur_qs_, b_cur_d_, B, b_cur_s_ptr);
            }
        }
    };

    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const auto& lw = model_->layers[il];

        if (il == Qwen4Config::kPleLayer) {
            hc_norm_ready = false;
            MatQ8_0 w_pk = lw.ple_key_val;
            MatQ8_0 w_pv;
            w_pv.qs = lw.ple_key_val.qs + 8192ULL * 2048;
            w_pv.d  = lw.ple_key_val.d  + 8192ULL * 64;
            float* d_pk = b_ple_kv_out_;
            float* d_pv = b_ple_kv_out_ + size_t(kMaxChunkT) * 8192;
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(8192 / 4, ny), 128, 0, stream_>>>(w_pk, b_ple_emb_qs_, b_ple_emb_d_, d_pk, 8192, B);
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(2048 / 4, ny), 128, 0, stream_>>>(w_pv, b_ple_emb_qs_, b_ple_emb_d_, d_pv, 2048, B);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(d_pk, lw.ple_norm_key, b_ple_kn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(b_res_hc_, lw.ple_norm_query, b_ple_qn_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_gate_value_batch<<<dim3(4, B), 256, 0, stream_>>>(b_ple_kn_, b_ple_qn_, d_pv, b_ple_gated_);
            k_hc_rms_norm_quant_batch<<<dim3(4, B), 256, 0, stream_>>>(b_ple_gated_, lw.ple_norm_conv, b_ple_normed_, nullptr, nullptr, Qwen4Config::kRmsEps);
            k_ple_dilated_conv_add_ragged<<<dim3(32, B), 256, 0, stream_>>>(b_res_hc_, b_ple_gated_, b_ple_normed_, lw.ple_conv1d, d_rpkt_);
        }

        hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inj, 260, lw.hc_attn_up_t, lw.hc_attn_up_q6k);

        if (!Qwen4Config::is_qsa(il)) {
            const int gi = Qwen4Config::gdn_idx(il);
            float* gdn_in  = b_gdn_in_[0];
            float* gdn_qkv = b_gdn_qkv_[0];
            launch_proj_ragged(std::integral_constant<int, 2048>{}, lw.gdn_in_proj, lw.gdn_in_proj_q41,
                               b_cur_qs_, b_cur_d_, b_cur_s_ptr, gdn_in, 12352);
            k_gdn_conv1d_silu_l2_ragged<1><<<dim3(64, B), 128, 0, stream_>>>(gdn_in, lw.ssm_conv, gdn_qkv, d_rpkt_, gi, Qwen4Config::kRmsEps);
            k_gdn_recurrent_ragged<1><<<dim3(32, 16, B), dim3(32, 8), 0, stream_>>>(gdn_qkv, gdn_in, lw.ssm_a, lw.ssm_dt, b_gdn_rec_, d_rpkt_, gi);
            k_gdn_norm_gated_sigmoid_quant_batch<1><<<dim3(32, B), 128, 0, stream_>>>(b_gdn_rec_, lw.ssm_norm, gdn_in, b_attn_in_qs_, b_attn_in_d_, Qwen4Config::kRmsEps, b_attn_s_ptr);
            launch_proj_ragged(std::integral_constant<int, 4096>{}, lw.ssm_out, lw.ssm_out_q41,
                               b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr, b_attn_out_, 2048);
        } else {
            const int qi = Qwen4Config::qsa_idx(il);
            launch_proj_ragged(std::integral_constant<int, 2048>{}, lw.qsa_qkv_proj, lw.qsa_qkv_proj_q41,
                               b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 9216);
            k_qsa_prep_qk_rope_paged_int8_ragged<1><<<dim3(18, B), 256, 0, stream_>>>(
                b_qsa_qkv_, lw.attn_q_norm, lw.attn_k_norm, b_qsa_q_, b_qsa_gate_,
                qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                d_rpkt_, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
            if (max_seq_ > 2048) {
                launch_proj_ragged(std::integral_constant<int, 2048>{}, lw.idx_qk_proj, lw.idx_qk_proj_q41,
                                   b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_idx_qk_out_, Qwen4Config::kQsaIdxQK);
                k_qsa_idx_prep_qk_ragged<<<dim3(5, B), 128, 0, stream_>>>(
                    b_idx_qk_out_, lw.idx_q_norm, lw.idx_k_norm,
                    b_idx_q_qs_, b_idx_q_d_, b_idx_k_save_[0],
                    d_rpkt_, Qwen4Config::kRmsEps, Qwen4Config::kRopeBase);
                k_qsa_idx_score_blocks_ragged<<<dim3((max_idx_blocks_ + 255) / 256, B), 256, 0, stream_>>>(
                    b_idx_q_qs_, b_idx_q_d_, idx_k_pool_qs_[qi], idx_k_pool_d_[qi],
                    d_rpkt_, b_idx_scores_, max_idx_blocks_);
                k_qsa_idx_select_top512_ragged<<<B, 512, 0, stream_>>>(
                    b_idx_scores_, d_rpkt_, b_idx_sel_blocks_, max_idx_blocks_);
            }
            k_qsa_flash_paged_int8_splitk_ragged<1><<<dim3(B * 2, kQsaSplitK), 256, 0, stream_>>>(
                b_qsa_q_, qsa_k_qs_[qi], qsa_k_d_[qi], qsa_v_qs_[qi], qsa_v_d_[qi],
                (max_seq_ > 2048) ? b_idx_sel_blocks_ : nullptr,
                b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, d_rpkt_);
            k_qsa_flash_reduce_gated_quant_batch<kQsaSplitK, 1><<<dim3(16, B), 256, 0, stream_>>>(
                b_qsa_split_acc_, b_qsa_split_m_, b_qsa_split_l_, b_qsa_gate_, b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr);
            if (max_seq_ > 2048) {
                k_qsa_idx_commit_kpool_ragged<<<B, 128, 0, stream_>>>(
                    b_idx_k_save_[0], idx_k_pool_qs_[qi], idx_k_pool_d_[qi], d_rpkt_, qi);
            }
            launch_proj_ragged(std::integral_constant<int, 4096>{}, lw.attn_output, lw.attn_output_q41,
                               b_attn_in_qs_, b_attn_in_d_, b_attn_s_ptr, b_attn_out_, 2048);
        }

        k_hc_combine_and_norm_stream_batch<<<dim3(4, B), 256, 0, stream_>>>(
            b_attn_out_, nullptr, b_res_hc_, b_hc_lo_inj_, nullptr, 0.0f,
            lw.hc_ffn_norm, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = true;
        if (trace_sink_ && trace_sink_->watch_t >= 0 && trace_sink_->watch_t < B) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->attn_res[il],
                                          b_res_hc_ + size_t(trace_sink_->watch_t) * 8192,
                                          8192 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }

        hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inj, 260, lw.hc_ffn_up_t, lw.hc_ffn_up_q6k);

        if (silex_f32_router()) {
            k_gemm_f32_router_batch<<<dim3(256, ny), 128, 0, stream_>>>(
                lw.ffn_gate_inp, b_cur_, b_moe_logits_, B);
        } else {
            k_gemm_q8_dp4a_t8<4, 2048><<<dim3(256 / 4, ny), 128, 0, stream_>>>(
                lw.ffn_gate_inp_q8, b_cur_qs_, b_cur_d_, b_moe_logits_, 256, B);
        }
        if (trace_sink_ && trace_sink_->watch_t >= 0 && trace_sink_->watch_t < B) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->router_lg[il],
                                          b_moe_logits_ + size_t(trace_sink_->watch_t) * 256,
                                          256 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
        if (B <= 8) {
            k_moe_topk8_and_group_t8<<<1, 256, 0, stream_>>>(
                b_moe_logits_, B, 0, 256, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_);
        } else {
            k_moe_router_topk8_batch<<<B, 32, 0, stream_>>>(
                b_moe_logits_, b_moe_top_e_, b_moe_top_w_, b_moe_n_loc_, 0, 256);
            k_moe_group_experts_batch<<<1, 256, 0, stream_>>>(
                b_moe_top_e_, b_moe_n_loc_, B, 256,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_, b_moe_s2p_);
        }
        if (model_->is_nvfp4_moe) {
            const bool use_moe_hw16 = silex_moe_hw16();
            if (use_moe_hw16 && B <= 8) {
                k_moe_batch_gate_up_quant_nvfp4_hw16<<<dim3(16, max_u), 512, 0, stream_>>>(
                    lw.moe_gate_up_nvfp4, b_cur_qs_, b_cur_d_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            } else {
                k_moe_batch_gate_up_quant_nvfp4_prmt<<<dim3(16, max_u), 256, 0, stream_>>>(
                    lw.moe_gate_up_nvfp4, b_cur_qs_, b_cur_d_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            }
            k_moe_batch_down_nvfp4_prmt<<<dim3(128, max_u), 256, 0, stream_>>>(
                lw.moe_down_nvfp4, b_moe_pair_qs_, b_moe_pair_d_,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_out_);
        } else {
            const bool use_moe_hw16 = silex_moe_hw16();
            if (use_moe_hw16 && B <= 8) {
                k_moe_batch_gate_up_quant_iq4_xs_hw16<<<dim3(16, max_u), 512, 0, stream_>>>(
                    lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            } else {
                k_moe_batch_gate_up_quant_iq4_xs_prmt<<<dim3(16, max_u), 256, 0, stream_>>>(
                    lw.moe_gate_up_iq4, b_cur_qs_, b_cur_d_,
                    b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_tok_,
                    b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_);
            }
            k_moe_batch_down_q4_k_hw16<<<dim3(128, max_u), 256, 0, stream_>>>(
                lw.moe_down_q4k, b_moe_pair_qs_, b_moe_pair_d_, b_moe_pair_s_,
                b_moe_uniq_e_, b_moe_uniq_off_, b_moe_n_uniq_, b_moe_pair_out_);
        }
        k_moe_reduce_det_batch<<<dim3(2048 / 256, B), 256, 0, stream_>>>(
            b_moe_pair_out_, b_moe_s2p_, b_moe_top_w_, b_moe_n_loc_, b_moe_out_f_);

        if (lw.ffn_gate_up_shexp_q41.w_pair != nullptr) {
            if (B == 8) {
                k_gemm_q4_1_tc_splitk<16, 2048, 8><<<1024 / 16, 16 * 32, 0, stream_>>>(
                    lw.ffn_gate_up_shexp_q41, b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 1024);
                k_shexp_silu_mul_f32_and_gate<<<8, 512, 0, stream_>>>(
                    b_qsa_qkv_, lw.ffn_gate_inp_shexp, b_cur_, b_shexp_mid_f_, b_shexp_gate_s_);
                k_shexp_down_q8_dp4a<8><<<256, 128, 0, stream_>>>(
                    lw.ffn_down_shexp, b_shexp_mid_f_, b_shexp_gate_s_, b_shexp_out_f_);
            } else {
                k_gemm_q4_1_tc_any_t<8, 2048><<<dim3(1024 / 16, ny), 8 * 32, 0, stream_>>>(
                    lw.ffn_gate_up_shexp_q41, b_cur_qs_, b_cur_d_, b_cur_s_ptr, b_qsa_qkv_, 1024, B);
                k_shexp_silu_mul_quant_and_gate_tc<<<B, 512, 0, stream_>>>(
                    b_qsa_qkv_, lw.ffn_gate_inp_shexp, b_cur_, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
                k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, stream_>>>(
                    lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_, b_shexp_out_f_, B);
            }
        } else if (B == 8) {
            k_shexp_gu_f32_exact<8><<<128, 128, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_qsa_qkv_, b_shexp_gate_s_);
            k_shexp_down_q8_dp4a<8><<<256, 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_qsa_qkv_, b_shexp_gate_s_, b_shexp_out_f_);
        } else {
            k_shexp_batch_gate_up_quant_dp4a<<<dim3(16, B), 256, 0, stream_>>>(
                lw.ffn_gate_up_shexp, lw.ffn_gate_inp_shexp, b_cur_, b_cur_qs_, b_cur_d_,
                b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_);
            k_shexp_batch_down_dp4a<<<dim3(2048 / 16, ny), 128, 0, stream_>>>(
                lw.ffn_down_shexp, b_shexp_mid_qs_, b_shexp_mid_d_, b_shexp_gate_s_, b_shexp_out_f_, B);
        }

        const bool fuse_next = (il + 1 < Qwen4Config::kLayers && (il + 1) != Qwen4Config::kPleLayer);
        const float* next_nw = fuse_next ? model_->layers[il + 1].hc_attn_norm
                                         : ((il + 1 == Qwen4Config::kLayers) ? model_->out_hc_norm : nullptr);
        k_hc_combine_and_norm_stream_batch<<<dim3(4, B), 256, 0, stream_>>>(
            b_moe_out_f_, b_shexp_out_f_, b_res_hc_, b_hc_lo_inj_,
            lw.cvec_dir, model_->cvec_scale,
            next_nw, b_hc_xn_, b_hc_xn_qs_, b_hc_xn_d_, Qwen4Config::kRmsEps);
        hc_norm_ready = (next_nw != nullptr);
        if (trace_sink_ && trace_sink_->watch_t >= 0 && trace_sink_->watch_t < B) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(trace_sink_->moe_res[il],
                                          b_res_hc_ + size_t(trace_sink_->watch_t) * 8192,
                                          8192 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
    }

    const int lm_blocks = (Qwen4Config::kVocab + 7) / 8;
    const bool write_logits = need_sampling_stats || force_write_logits;
    hc_mix(model_->out_hc_norm, model_->out_hc_down, 256, model_->out_hc_up_t, model_->out_hc_up_q6k);
    if (model_->is_q6k_lm) {
        if (!write_logits && B == 8) {
            k_lmhead_q6_k_argmax_exact<8, false><<<lm_blocks, 256, 0, stream_>>>(
                model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
        } else if (write_logits && B == 8) {
            k_lmhead_q6_k_argmax_exact<8, true><<<lm_blocks, 256, 0, stream_>>>(
                model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
        } else {
            k_lmhead_q6_k_batch_argmax<<<dim3(lm_blocks, ny), 256, 0, stream_>>>(
                model_->lm_head_q6k, b_cur_qs_, b_cur_d_,
                b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, B);
        }
    } else if (!write_logits && B == 8) {
        k_lmhead_q8_dp4a_argmax_exact<8, false><<<lm_blocks, 256, 0, stream_>>>(
            model_->lm_head_full, b_cur_qs_, b_cur_d_,
            nullptr, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
    } else if (write_logits && B == 8) {
        k_lmhead_q8_dp4a_argmax_exact<8, true><<<lm_blocks, 256, 0, stream_>>>(
            model_->lm_head_full, b_cur_qs_, b_cur_d_,
            b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0);
    } else {
        k_lmhead_batch_dp4a_argmax<<<dim3(lm_blocks, ny), 256, 0, stream_>>>(
            model_->lm_head_full, b_cur_qs_, b_cur_d_,
            b_lm_logits_, b_lm_blk_val_, b_lm_blk_idx_, Qwen4Config::kVocab, 0, B);
    }
    k_reduce_argmax_batch_stage2<<<B, 256, 0, stream_>>>(
        b_lm_blk_val_, b_lm_blk_idx_, lm_blocks, b_lm_best_val_, b_lm_best_idx_);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_v_, b_lm_best_val_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_best_i_, b_lm_best_idx_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));

    if (need_sampling_stats) {
        launch_logits_stats_and_topk(
            stream_, B,
            b_lm_logits_, nullptr, Qwen4Config::kVocab, 0, inv_temp,
            b_samp_c_max_, b_samp_c_se_, b_samp_c_tv_, b_samp_c_ti_,
            b_samp_max_, b_samp_se_, b_samp_dl_, b_samp_tv_, b_samp_ti_,
            d_rpkt_->inv_temp);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_, b_samp_max_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_,  b_samp_se_,  B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_,  b_samp_tv_,  B * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_,  b_samp_ti_,  B * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
}

bool Qwen4Engine1GPU::decode_slots_ragged(
    const int* sids, const int32_t* toks, int B,
    const SamplingParams* sps, FastRng* rngs,
    int32_t* out_next_toks
) {
    if (B <= 0 || B > kMaxBatchSlots1GPU) return false;
    Q4_CUDA_CHECK(cudaSetDevice(dev_id_));
    if (commit_inflight_) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(copy_s_));
        commit_inflight_ = false;
    }

    bool any_stoch = false;
    bool any_oom   = false;
    for (int i = 0; i < B; ++i) {
        int sid = sids[i];
        out_next_toks[i] = -1;
        if (!ensure_slot_pages(sid, slots_[sid].pos + 8)) {
            out_next_toks[i] = -2;
            any_oom = true;
        }
        if (sps[i].temperature > 0.0f) {
            any_stoch = true;
        }
    }
    if (any_oom) return false;

    h_rpkt_->B = B;
    for (int i = 0; i < B; ++i) {
        const int sid = sids[i];
        h_rpkt_->inv_temp[i] = (sps[i].temperature > 0.0f) ? (1.0f / std::max(sps[i].temperature, 1e-5f)) : 1.0f;
        auto& desc = h_rpkt_->slots[i];
        desc.pos        = slots_[sid].pos;
        desc.ple_hist   = slot_ple_hist_[sid];
        desc.page_table = slot_page_tbl_[sid];
        for (int g = 0; g < 30; ++g) {
            desc.gdn_conv[g] = slot_gdn_conv_[sid][g];
            desc.gdn_ssm[g]  = slot_gdn_ssm_[sid][g];
        }
        for (int q = 0; q < 10; ++q) {
            desc.idx_tail[q] = slot_idx_tail_[sid][q];
        }
        const auto& hist = slots_[sid].history;
        int32_t p1 = (hist.size() >= 1) ? hist[hist.size() - 1] : -1;
        int32_t p2 = (hist.size() >= 2) ? hist[hist.size() - 2] : -1;
        model_->lookup_token_embd(toks[i], h_rpkt_->emb + size_t(i) * 2048);
        model_->lookup_ple_embd(toks[i], p1, p2, h_rpkt_->ple + size_t(i) * 2048);
    }

    const bool can_graph = use_graphs_ && !trace_sink_ && (B >= 1) && (B <= kMaxBatchSlots1GPU);
    if (can_graph && !any_stoch && !g_ragged_[B]) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_ragged(B, false, 1.0f, false);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_ragged_[B], g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_ragged_[B], stream_));
    } else if (can_graph && any_stoch && !g_ragged_stoch_[B]) {
        cudaGraph_t g = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        record_ragged(B, false, 1.0f, /*force_write_logits=*/true);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&g_ragged_stoch_[B], g, nullptr, nullptr, 0));
        Q4_CUDA_CHECK(cudaGraphDestroy(g));
        Q4_CUDA_CHECK(cudaGraphUpload(g_ragged_stoch_[B], stream_));
    }

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_rpkt_, h_rpkt_, sizeof(Ragged1GPUPacket), cudaMemcpyHostToDevice, stream_));
    if (can_graph && !any_stoch && g_ragged_[B]) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_ragged_[B], stream_));
    } else if (can_graph && any_stoch && g_ragged_stoch_[B]) {
        Q4_CUDA_CHECK(cudaGraphLaunch(g_ragged_stoch_[B], stream_));
        launch_logits_stats_and_topk(
            stream_, B,
            b_lm_logits_, nullptr, Qwen4Config::kVocab, 0, 1.0f,
            b_samp_c_max_, b_samp_c_se_, b_samp_c_tv_, b_samp_c_ti_,
            b_samp_max_, b_samp_se_, b_samp_dl_, b_samp_tv_, b_samp_ti_,
            d_rpkt_->inv_temp);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_max_, b_samp_max_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_se_,  b_samp_se_,  B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_tv_,  b_samp_tv_,  B * kSampleTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_samp_ti_,  b_samp_ti_,  B * kSampleTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    } else {
        record_ragged(B, any_stoch, 1.0f, any_stoch);
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int i = 0; i < B; ++i) {
        const int sid = sids[i];
        slots_[sid].history.push_back(toks[i]);
        slots_[sid].pos += 1;
        if (sps[i].temperature <= 0.0f) {
            out_next_toks[i] = h_best_i_[i];
        } else {
            ShardedPosDist d;
            d.global_max = h_samp_max_[i];
            d.global_sum_exp = double(h_samp_se_[i]);
            d.draft_logit = -1e30f;
            d.cands.resize(kSampleTopK);
            for (int k = 0; k < kSampleTopK; ++k) d.cands[k] = {h_samp_tv_[i * kSampleTopK + k], h_samp_ti_[i * kSampleTopK + k]};
            ensure_shortlist_certified_1gpu(i, d, &sps[i]);
            std::vector<ShardedPosDist> d1 = {d};
            out_next_toks[i] = SpeculativeSampler::verify_stochastic(d1, nullptr, nullptr, 1, sps[i], rngs[i]).accepted_tokens[0];
        }
    }
    return true;
}

} // namespace q4
