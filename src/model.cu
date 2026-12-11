#include "model.hpp"
#include "model_arena.cuh"
#include "model_common.hpp"
#include "model_safetensors.cuh"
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

inline void unpack_gguf_rows_to_soa_q8(
    const GgufTensor* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d
) {
    unpack_gguf_rows_to_soa_q8_fatal(t, start_row, n_rows, cols, dst_qs, dst_d);
}

} // namespace

bool Qwen4Model::load(const std::string& trunk_path,
                      const std::string& ple_path,
                      const std::string& cvec_path,
                      float cvec_alpha,
                      std::string& err,
                      int exp_gpu0) {
    if (SafetensorsModel::is_safetensors_path(trunk_path)) {
        return load_safetensors(trunk_path, ple_path, cvec_path, cvec_alpha, err, exp_gpu0);
    }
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
        const GgufTensor* t0_hcu = trunk_gguf.find("blk.0.hc_attn_up.weight");
        const bool env_q6k_hc = []() {
            const char* e = std::getenv("SILEX_Q6K_HC");
            return (e && *e && std::atoi(e) != 0);
        }();
        // L2-resident [8192,256] hc_up runs -0.25 ms/step faster in Q8_0 DP4A; keep native Q6_K opt-in via SILEX_Q6K_HC=1.
        is_q6k_hc = (env_q6k_hc && t0_hcu && t0_hcu->type == GgmlType::Q6_K);
        dense_q41_mask = silex_dense_q41_mask(is_q4_moe);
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

    // Step 2: Determine EP=2 expert split + optional Q4 shared-expert replication for dynamic load balancing!
    // In Q4 MoE, each expert across all 40 layers costs 73.40 MB (0.06836 GiB). Replicating experts in
    // free VRAM lets both GPUs dynamically balance active experts + 300W/260W skew per layer with 0 comm!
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

    int extra0 = 0, extra1 = 0;
    if (is_q4_moe) {
        // Reserve base weights + headroom for 64K-128K KV, SSM, scratch & DFlash2
        // (default 13.5 GiB -> ~212/256 shared experts on 2x3090 with >3.5 GiB clean headroom;
        // set SILEX_EP_RESERVE_GB=16.0 for 256K KV or 12.5 for 224 shared experts).
        double reserve_gb = 13.5;
        if (const char* er = std::getenv("SILEX_EP_RESERVE_GB"); er && *er) {
            double v = std::atof(er);
            if (v >= 11.5 && v <= 20.0) reserve_gb = v;
        }
        const double kBasePlusReserveBytes = reserve_gb * 1024.0 * 1024.0 * 1024.0;
        constexpr double kQ4ExpBytesAll40 = 40.0 * (1024.0 * 1152.0 + 2048.0 * 320.0); // 73.40 MB/exp
        int env_sh = -1;
        if (const char* e = std::getenv("SILEX_EP_SHARED"); e && *e) env_sh = std::atoi(e);
        if (env_sh != 0) {
            int max_e0 = std::max(0, int(std::floor((double(gpu[0].clean_vram_bytes) - kBasePlusReserveBytes) / kQ4ExpBytesAll40)));
            int max_e1 = std::max(0, int(std::floor((double(gpu[1].clean_vram_bytes) - kBasePlusReserveBytes) / kQ4ExpBytesAll40)));
            max_e0 = std::min(128, (max_e0 / 4) * 4);
            max_e1 = std::min(128, (max_e1 / 4) * 4);
            if (env_sh > 0) {
                int half_req = env_sh / 2;
                extra0 = std::min(max_e0, half_req);
                extra1 = std::min(max_e1, env_sh - extra0);
            } else {
                extra0 = max_e0;
                extra1 = max_e1;
            }
        }
    }
    const int ep_sh_lo = n_exp0 - extra1;
    const int ep_sh_hi = n_exp0 + extra0;

    // Step 3: Build per-GPU arenas (TP=2 GDN/QSA/LM-Head + Dynamic EP=2 MoE + Fused/SOA Q8_0!)
    ArenaBuilder ab[2];
    for (int r = 0; r < 2; ++r) {
        gpu[r].dev_id = r;
        gpu[r].exp_own_base  = (r == 0) ? 0 : n_exp0;
        gpu[r].exp_own_count = (r == 0) ? n_exp0 : n_exp1;
        gpu[r].exp_base      = (r == 0) ? 0 : ep_sh_lo;
        gpu[r].exp_count     = (r == 0) ? ep_sh_hi : (Qwen4Config::kExperts - ep_sh_lo);
        gpu[r].ep_sh_lo      = ep_sh_lo;
        gpu[r].ep_sh_hi      = ep_sh_hi;
        gpu[r].lm_rows = Qwen4Config::kVocab / 2;
        gpu[r].lm_row_offset = r * gpu[r].lm_rows;

        // Output HC mixer (replicated)
        ab[r].add_raw(t_oh_n->data, t_oh_n->nbytes, &gpu[r].out_hc_norm);
        ab[r].add_q8_tensor(t_oh_d, 0, 256, 8192, &gpu[r].out_hc_down);
        if (!ab[r].add_hc_up_transposed(t_oh_u, is_q6k_hc, &gpu[r].out_hc_up_t, &gpu[r].out_hc_up_q6k, err)) {
            return false;
        }

        // Sharded LM head (TP=2: 124,160 rows per GPU — supports Q8_0 or Q6_K!)
        is_q6k_lm = (t_out->type == GgmlType::Q6_K);
        if (is_q6k_lm) {
            if (!ab[r].add_q6k_rows_mt(t_out, size_t(gpu[r].lm_row_offset), size_t(gpu[r].lm_rows),
                                       2048, &gpu[r].lm_head_q6k, err)) {
                return false;
            }
        } else {
            ab[r].add_q8_tensor(t_out, size_t(gpu[r].lm_row_offset), size_t(gpu[r].lm_rows), 2048, &gpu[r].lm_head_local);
        }

        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            auto& lw = gpu[r].layers[il];

            auto add_raw_t = [&](const std::string& suf, size_t min_bytes, auto** dst) -> bool {
                const GgufTensor* t = req(trunk_gguf, p + suf);
                if (!t) return false;
                if (min_bytes > 0 && !check_gguf_tensor_bytes(t, min_bytes, err)) return false;
                ab[r].add_raw(t->data, t->nbytes, dst);
                return true;
            };

            auto add_hc_pair = [&](const std::string& kind,
                                   const float** norm_dst,
                                   MatQ8_0* down_inj_dst,
                                   MatQ8_0* up_t_dst,
                                   MatQ6_K_SOA* up_q6k_dst) -> bool {
                const GgufTensor* tn = req(trunk_gguf, p + "hc_" + kind + "_norm.weight");
                const GgufTensor* td = req(trunk_gguf, p + "hc_" + kind + "_down.weight");
                const GgufTensor* ti = req(trunk_gguf, p + "hc_" + kind + "_inject.weight");
                const GgufTensor* tu = req(trunk_gguf, p + "hc_" + kind + "_up.weight");
                if (!tn || !td || !ti || !tu) return false;
                if (!check_gguf_tensor_bytes(tn, 8192ULL * sizeof(float), err)) return false;

                ab[r].add_raw(tn->data, tn->nbytes, norm_dst);
                // Fused [256 + 4, 8192]
                ab[r].add_q8_custom(260, 8192, down_inj_dst,
                    [td, ti](int8_t* qs, uint16_t* d) {
                        unpack_gguf_rows_to_soa_q8(td, 0, 256, 8192, qs, d);
                        unpack_gguf_rows_to_soa_q8(ti, 0, 4,   8192, qs + 256ULL * 8192, d + 256ULL * 256);
                    });
                // Transposed [4, 2048, 256] -> [2048, 4, 256] (native Q6_K SOA when enabled, else Q8_0 DP4A)
                return ab[r].add_hc_up_transposed(tu, is_q6k_hc, up_t_dst, up_q6k_dst, err);
            };

            if (!add_hc_pair("attn", &lw.hc_attn_norm, &lw.hc_attn_down_inj, &lw.hc_attn_up_t, &lw.hc_attn_up_q6k)) return false;
            if (!add_hc_pair("ffn",  &lw.hc_ffn_norm,  &lw.hc_ffn_down_inj,  &lw.hc_ffn_up_t,  &lw.hc_ffn_up_q6k))  return false;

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
                if (!check_gguf_tensor_bytes(t_a,    32ULL * sizeof(float), err) ||
                    !check_gguf_tensor_bytes(t_dt,   32ULL * sizeof(float), err) ||
                    !check_gguf_tensor_bytes(t_conv, 8192ULL * 4 * sizeof(float), err) ||
                    !check_gguf_tensor_bytes(t_norm, 128ULL * sizeof(float), err)) return false;

                // Fused gdn_in_proj [6176, 2048] (Q[1024] + K[1024] + V[2048] + Z[2048] + alpha[16] + beta[16])
                if (dense_q41_mask & 1) {
                    ab[r].add_q41_custom(Qwen4Config::kGdnLocalInProj, 2048, &lw.gdn_in_proj_q41,
                        [r, t_qkv, t_gate, t_alpha, t_beta](float* dst) {
                            size_t dst_row = 0;
                            auto copy_f = [&](const GgufTensor* t, size_t sr, size_t cnt) {
                                dequant_gguf_rows_to_f32_fatal(t, sr, cnt, 2048, dst + dst_row * 2048);
                                dst_row += cnt;
                            };
                            copy_f(t_qkv,  size_t(r) * 1024, 1024);
                            copy_f(t_qkv,  2048 + size_t(r) * 1024, 1024);
                            copy_f(t_qkv,  4096 + size_t(r) * 1024, 1024);
                            copy_f(t_qkv,  4096 + 2048 + size_t(r) * 1024, 1024);
                            copy_f(t_gate, size_t(r) * 1024, 1024);
                            copy_f(t_gate, 2048 + size_t(r) * 1024, 1024);
                            copy_f(t_alpha, size_t(r) * 8, 8);
                            copy_f(t_alpha, 16 + size_t(r) * 8, 8);
                            copy_f(t_beta,  size_t(r) * 8, 8);
                            copy_f(t_beta,  16 + size_t(r) * 8, 8);
                        });
                } else {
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
                }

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

                // Column-slice ssm_out [2048, 4096] -> [2048, 2048]
                if (dense_q41_mask & 2) {
                    ab[r].add_q41_custom(2048, 2048, &lw.ssm_out_local_q41,
                        [r, t_sout](float* dst) {
                            std::vector<float> tmp(2048ULL * 4096);
                            dequant_gguf_rows_to_f32_fatal(t_sout, 0, 2048, 4096, tmp.data());
                            for (size_t row = 0; row < 2048; ++row) {
                                const float* rf = tmp.data() + row * 4096;
                                std::memcpy(dst + row * 2048 + 0,    rf + size_t(r) * 1024,        1024 * sizeof(float));
                                std::memcpy(dst + row * 2048 + 1024, rf + 2048 + size_t(r) * 1024, 1024 * sizeof(float));
                            }
                        });
                } else {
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
                }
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
                if (!check_gguf_tensor_bytes(t_qn, 256ULL * sizeof(float), err) ||
                    !check_gguf_tensor_bytes(t_kn, 256ULL * sizeof(float), err)) return false;

                // QSA Lightning Indexer tensors (fused directly after QSA QKV -> 1 GEMM instead of 2!)
                const GgufTensor* t_iq  = req(trunk_gguf, p + "indexer.q_proj.weight");
                const GgufTensor* t_ik  = req(trunk_gguf, p + "indexer.k_proj.weight");
                const GgufTensor* t_iqn = req(trunk_gguf, p + "indexer.q_norm.weight");
                const GgufTensor* t_ikn = req(trunk_gguf, p + "indexer.k_norm.weight");
                if (!t_iq || !t_ik || !t_iqn || !t_ikn) return false;
                if (!check_gguf_tensor_bytes(t_iqn, 128ULL * sizeof(float), err) ||
                    !check_gguf_tensor_bytes(t_ikn, 128ULL * sizeof(float), err)) return false;

                // Fused qsa_qkv_idx_proj [5248, 2048] (Q+gate[4096] + K[256] + V[256] + idx_Q[512] + idx_K[128])
                if (dense_q41_mask & 4) {
                    ab[r].add_q41_custom(Qwen4Config::kQsaLocalQKVIdx, 2048, &lw.qsa_qkv_idx_proj_q41,
                        [r, t_q, t_k, t_v, t_iq, t_ik](float* dst) {
                            dequant_gguf_rows_to_f32_fatal(t_q,  size_t(r) * 4096, 4096, 2048, dst + 0);
                            dequant_gguf_rows_to_f32_fatal(t_k,  size_t(r) * 256,  256,  2048, dst + 4096ULL * 2048);
                            dequant_gguf_rows_to_f32_fatal(t_v,  size_t(r) * 256,  256,  2048, dst + 4352ULL * 2048);
                            dequant_gguf_rows_to_f32_fatal(t_iq, 0,                512,  2048, dst + 4608ULL * 2048);
                            dequant_gguf_rows_to_f32_fatal(t_ik, 0,                128,  2048, dst + 5120ULL * 2048);
                        });
                } else {
                    ab[r].add_q8_custom(Qwen4Config::kQsaLocalQKVIdx, 2048, &lw.qsa_qkv_idx_proj,
                        [r, t_q, t_k, t_v, t_iq, t_ik](int8_t* qs, uint16_t* d) {
                            constexpr size_t B = 64;
                            unpack_gguf_rows_to_soa_q8(t_q,  size_t(r) * 4096, 4096, 2048, qs + 0,               d + 0);
                            unpack_gguf_rows_to_soa_q8(t_k,  size_t(r) * 256,  256,  2048, qs + 4096ULL * 2048,  d + 4096ULL * B);
                            unpack_gguf_rows_to_soa_q8(t_v,  size_t(r) * 256,  256,  2048, qs + 4352ULL * 2048,  d + 4352ULL * B);
                            unpack_gguf_rows_to_soa_q8(t_iq, 0,                512,  2048, qs + 4608ULL * 2048,  d + 4608ULL * B);
                            unpack_gguf_rows_to_soa_q8(t_ik, 0,                128,  2048, qs + 5120ULL * 2048,  d + 5120ULL * B);
                        });
                }

                ab[r].add_raw(t_qn->data, t_qn->nbytes, &lw.attn_q_norm);
                ab[r].add_raw(t_kn->data, t_kn->nbytes, &lw.attn_k_norm);

                // Column-slice attn_output [2048, 4096] -> [2048, 2048]
                if (dense_q41_mask & 8) {
                    ab[r].add_q41_custom(2048, 2048, &lw.attn_output_local_q41,
                        [r, t_aout](float* dst) {
                            std::vector<float> tmp(2048ULL * 4096);
                            dequant_gguf_rows_to_f32_fatal(t_aout, 0, 2048, 4096, tmp.data());
                            for (size_t row = 0; row < 2048; ++row) {
                                std::memcpy(dst + row * 2048, tmp.data() + row * 4096 + size_t(r) * 2048, 2048 * sizeof(float));
                            }
                        });
                } else {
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
                }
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
                if (!add_raw_t("ple_norm_key.weight",   8192ULL * sizeof(float),     &lw.ple_norm_key)) return false;
                if (!add_raw_t("ple_norm_query.weight", 8192ULL * sizeof(float),     &lw.ple_norm_query)) return false;
                if (!add_raw_t("ple_norm_conv.weight",  8192ULL * sizeof(float),     &lw.ple_norm_conv)) return false;
                if (!add_raw_t("ple_conv1d.weight",     8192ULL * 4 * sizeof(uint16_t), &lw.ple_conv1d)) return false;
            }

            // MoE router + Shared expert (replicated; interleave gate & up rows [512, 2, 2048]!)
            if (!add_raw_t("ffn_gate_inp.weight", 256ULL * 2048 * sizeof(float), &lw.ffn_gate_inp)) return false;
            {
                const GgufTensor* t_gi = req(trunk_gguf, p + "ffn_gate_inp.weight");
                if (!t_gi) return false;
                ab[r].add_q8_tensor(t_gi, 0, 256, 2048, &lw.ffn_gate_inp_q8);
            }
            if (!add_raw_t("ffn_gate_inp_shexp.weight", 2048ULL * sizeof(float), &lw.ffn_gate_inp_shexp)) return false;
            {
                const GgufTensor* t_sg = req(trunk_gguf, p + "ffn_gate_shexp.weight");
                const GgufTensor* t_su = req(trunk_gguf, p + "ffn_up_shexp.weight");
                const GgufTensor* t_sd = req(trunk_gguf, p + "ffn_down_shexp.weight");
                if (!t_sg || !t_su || !t_sd) return false;
                if (dense_q41_mask & 16) {
                    ab[r].add_q41_custom(1024, 2048, &lw.ffn_gate_up_shexp_q41,
                        [t_sg, t_su](float* dst) {
                            std::vector<float> gf(512ULL * 2048), uf(512ULL * 2048);
                            dequant_gguf_rows_to_f32_fatal(t_sg, 0, 512, 2048, gf.data());
                            dequant_gguf_rows_to_f32_fatal(t_su, 0, 512, 2048, uf.data());
                            for (size_t row = 0; row < 512; ++row) {
                                std::memcpy(dst + (row * 2 + 0) * 2048, gf.data() + row * 2048, 2048 * sizeof(float));
                                std::memcpy(dst + (row * 2 + 1) * 2048, uf.data() + row * 2048, 2048 * sizeof(float));
                            }
                        });
                } else {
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
                }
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
                    GgmlType exp_iq4 = GgmlType::IQ4_XS, exp_q4k = GgmlType::Q4_K;
                    if (!check_gguf_tensor_bytes(t_eg, 256ULL * 512 * 8 * sizeof(BlockIQ4_XS), err, &exp_iq4) ||
                        !check_gguf_tensor_bytes(t_eu, 256ULL * 512 * 8 * sizeof(BlockIQ4_XS), err, &exp_iq4) ||
                        !check_gguf_tensor_bytes(t_ed, 256ULL * 2048 * 2 * sizeof(BlockQ4_K),  err, &exp_q4k)) {
                        return false;
                    }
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
                    GgmlType exp_q8 = GgmlType::Q8_0;
                    if (!check_gguf_tensor_bytes(t_eg, 256ULL * 512 * 64 * sizeof(BlockQ8_0),  err, &exp_q8) ||
                        !check_gguf_tensor_bytes(t_eu, 256ULL * 512 * 64 * sizeof(BlockQ8_0),  err, &exp_q8) ||
                        !check_gguf_tensor_bytes(t_ed, 256ULL * 2048 * 16 * sizeof(BlockQ8_0), err, &exp_q8)) {
                        return false;
                    }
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
    bool ok0 = false, ok1 = false;
    std::string err0, err1;
    std::thread th0([&] { ok0 = ab[0].upload(0, &gpu[0].vram_arena, &gpu[0].vram_bytes, err0); });
    std::thread th1([&] { ok1 = ab[1].upload(1, &gpu[1].vram_arena, &gpu[1].vram_bytes, err1); });
    std::thread pf_emb([&] { prefault_host_mmap_mt(t_embd->data, t_embd->nbytes, 1); });
    std::thread pf_ple([&] { prefault_host_mmap_mt(t_ple->data,  t_ple->nbytes,  4); });
    th0.join();
    th1.join();
    pf_emb.join();
    pf_ple.join();
    if (!ok0 || !ok1) {
        err = !ok0 ? err0 : err1;
        destroy();
        return false;
    }

    // Zero-copy sub-views of fused qsa_qkv_idx_proj [5248, 2048] -> qsa_qkv_proj [4608] + idx_qk_proj [640]
    for (int r = 0; r < 2; ++r) {
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (!Qwen4Config::is_qsa(il)) continue;
            auto& lw = gpu[r].layers[il];
            if (dense_q41_mask & 4) {
                lw.qsa_qkv_proj_q41 = lw.qsa_qkv_idx_proj_q41;
                lw.qsa_qkv_proj_q41.rows = 4608;
                lw.idx_qk_proj_q41.w_pair = lw.qsa_qkv_idx_proj_q41.w_pair + size_t(4608 / 16) * (2048 / 64) * 32;
                lw.idx_qk_proj_q41.dm     = lw.qsa_qkv_idx_proj_q41.dm     + size_t(4608 / 16) * (2048 / 32) * 16;
                lw.idx_qk_proj_q41.rows   = 640;
                lw.idx_qk_proj_q41.cols   = 2048;
            } else {
                lw.qsa_qkv_proj = lw.qsa_qkv_idx_proj;
                lw.idx_qk_proj.qs = lw.qsa_qkv_idx_proj.qs + 4608ULL * 2048;
                lw.idx_qk_proj.d  = lw.qsa_qkv_idx_proj.d  + 4608ULL * 64;
            }
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex] Loaded %s SOA TP=2/EP=2 (dense_q41=0x%x, %d/%d experts, %d shared [%d..%d)) in %.2f s | "
                "GPU0=%.2f/%.2f GiB clean, GPU1=%.2f/%.2f GiB clean\n",
                is_q4_moe ? "UD-IQ4_XS" : "Q8_0", dense_q41_mask,
                gpu[0].exp_count, gpu[1].exp_count, std::max(0, ep_sh_hi - ep_sh_lo), ep_sh_lo, ep_sh_hi, sec,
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
    trunk_st.close();
    fp8_ple = {};
    ple_gguf.close();
    cvec_gguf.close();
}

bool Qwen4Model::load_safetensors(const std::string& st_path,
                                  const std::string& ple_path,
                                  const std::string& cvec_path,
                                  float cvec_alpha,
                                  std::string& err,
                                  int exp_gpu0) {
    auto t0 = std::chrono::steady_clock::now();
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

    h_token_embd     = nullptr;
    h_token_embd_raw = t_embd->data;
    token_embd_type  = (t_embd->dtype == StDtype::BF16) ? GgmlType::BF16
                     : (t_embd->dtype == StDtype::F16)  ? GgmlType::F16
                     : GgmlType::F32;
    ::madvise(const_cast<uint8_t*>(t_embd->data), t_embd->nbytes, MADV_WILLNEED);

    is_q4_moe      = true;
    is_nvfp4_moe   = true;
    is_q6k_lm      = false;
    is_q6k_hc      = false;
    dense_q41_mask = silex_dense_q41_mask(/*is_q4_moe=*/true);

    // Step 1: Probe & quarantine bad physical VRAM slabs on both GPUs in parallel
    {
        std::thread q0([&] { gpu[0].clean_vram_bytes = quarantine_bad_vram(0, gpu[0].quarantined_slabs); });
        std::thread q1([&] { gpu[1].clean_vram_bytes = quarantine_bad_vram(1, gpu[1].quarantined_slabs); });
        q0.join();
        q1.join();
    }

    // Step 2: Dynamic EP=2 shared-expert replication (NVFP4 expert across 40L = 70.78 MB!)
    // Always anchor the nominal split at 128/128 (matching GGUF is_q4_moe) so asymmetric VRAM
    // is handled cleanly by extra0/extra1 replication and ep_sh_lo/ep_sh_hi stay within [0..256].
    (void)exp_gpu0;
    const int n_exp0 = 128;
    const int n_exp1 = Qwen4Config::kExperts - n_exp0;
    int extra0 = 0, extra1 = 0;
    {
        double reserve_gb = 13.5;
        if (const char* er = std::getenv("SILEX_EP_RESERVE_GB"); er && *er) {
            double v = std::atof(er);
            if (v >= 11.5 && v <= 20.0) reserve_gb = v;
        }
        const double kBasePlusReserveBytes = reserve_gb * 1024.0 * 1024.0 * 1024.0;
        constexpr double kNvfp4ExpBytesAll40 = 40.0 * (1024.0 * 1152.0 + 2048.0 * 288.0); // 70.78 MB/exp
        int env_sh = -1;
        if (const char* e = std::getenv("SILEX_EP_SHARED"); e && *e) env_sh = std::atoi(e);
        if (env_sh != 0) {
            int max_e0 = std::max(0, int(std::floor((double(gpu[0].clean_vram_bytes) - kBasePlusReserveBytes) / kNvfp4ExpBytesAll40)));
            int max_e1 = std::max(0, int(std::floor((double(gpu[1].clean_vram_bytes) - kBasePlusReserveBytes) / kNvfp4ExpBytesAll40)));
            max_e0 = std::min(n_exp1, (max_e0 / 4) * 4);
            max_e1 = std::min(n_exp0, (max_e1 / 4) * 4);
            if (env_sh > 0) {
                int half_req = env_sh / 2;
                extra0 = std::min(max_e0, half_req);
                extra1 = std::min(max_e1, env_sh - extra0);
            } else {
                extra0 = max_e0;
                extra1 = max_e1;
            }
        }
    }
    const int ep_sh_lo = std::max(0, n_exp0 - extra1);
    const int ep_sh_hi = std::min(Qwen4Config::kExperts, n_exp0 + extra0);

    const bool no_q6k_lm = []() {
        const char* e = std::getenv("SILEX_NO_Q6K");
        return (e && *e && std::atoi(e) != 0);
    }();
    is_q6k_lm = !no_q6k_lm;

    // Step 3: Build per-GPU arenas from safetensors
    ArenaBuilder ab[2];
    for (int r = 0; r < 2; ++r) {
        gpu[r].dev_id = r;
        gpu[r].exp_own_base  = (r == 0) ? 0 : n_exp0;
        gpu[r].exp_own_count = (r == 0) ? n_exp0 : n_exp1;
        gpu[r].exp_base      = (r == 0) ? 0 : ep_sh_lo;
        gpu[r].exp_count     = (r == 0) ? ep_sh_hi : (Qwen4Config::kExperts - ep_sh_lo);
        gpu[r].ep_sh_lo      = ep_sh_lo;
        gpu[r].ep_sh_hi      = ep_sh_hi;
        gpu[r].lm_rows       = Qwen4Config::kVocab / 2;
        gpu[r].lm_row_offset = r * gpu[r].lm_rows;

        if (!st_add_f32_vec(ab[r], trunk_st, "model.language_model.hyper_connection_mixer.hc_norm.weight",
                            8192, &gpu[r].out_hc_norm, err, 1.0f)) return false;
        ab[r].add_st_q8_tensor(t_oh_d, 0, 256, 8192, &gpu[r].out_hc_down);
        ab[r].add_hc_up_transposed_st(t_oh_u, &gpu[r].out_hc_up_t);
        if (is_q6k_lm) {
            st_add_q6k_rows_mt(ab[r], t_out, size_t(gpu[r].lm_row_offset), size_t(gpu[r].lm_rows), 2048, &gpu[r].lm_head_q6k);
        } else {
            st_add_q8_rows_mt(ab[r], t_out, size_t(gpu[r].lm_row_offset), size_t(gpu[r].lm_rows), 2048, &gpu[r].lm_head_local);
        }

        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            const std::string lp = "model.language_model.layers." + std::to_string(il) + ".";
            auto& lw = gpu[r].layers[il];

            auto add_hc = [&](const std::string& hcp, const float** norm_dst, MatQ8_0* down_inj_dst, MatQ8_0* up_t_dst) -> bool {
                if (!st_add_f32_vec(ab[r], trunk_st, lp + hcp + ".hc_norm.weight", 8192, norm_dst, err, 1.0f)) return false;
                const StTensorView *td = nullptr, *ti = nullptr, *tu = nullptr;
                if (!st_require(trunk_st, lp + hcp + ".input_mix_weight_down.weight", td, err)) return false;
                if (!st_require(trunk_st, lp + hcp + ".block_inject_weight.weight", ti, err)) return false;
                if (!st_require(trunk_st, lp + hcp + ".input_mix_weight_up.weight", tu, err)) return false;
                ab[r].add_q8_custom(260, 8192, down_inj_dst, [td, ti](int8_t* qs, uint16_t* d) {
                    std::string e;
                    if (!unpack_st_rows_to_soa_q8_checked(td, 0, 256, 8192, qs, d, e) ||
                        !unpack_st_rows_to_soa_q8_checked(ti, 0, 4,   8192, qs + 256ULL * 8192, d + 256ULL * 256, e)) {
                        std::fprintf(stderr, "[silex] FATAL HC unpack: %s\n", e.c_str()); std::abort();
                    }
                });
                ab[r].add_hc_up_transposed_st(tu, up_t_dst);
                return true;
            };
            if (!add_hc("attn_hyper_connection", &lw.hc_attn_norm, &lw.hc_attn_down_inj, &lw.hc_attn_up_t)) return false;
            if (!add_hc("mlp_hyper_connection",  &lw.hc_ffn_norm,  &lw.hc_ffn_down_inj,  &lw.hc_ffn_up_t))  return false;

            if (!Qwen4Config::is_qsa(il)) {
                const StTensorView *t_qkv = nullptr, *t_z = nullptr, *t_a = nullptr, *t_b = nullptr;
                const StTensorView *t_alog = nullptr, *t_dt = nullptr, *t_conv = nullptr, *t_sout = nullptr;
                if (!st_require(trunk_st, lp + "linear_attn.in_proj_qkv.weight", t_qkv, err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.in_proj_z.weight",   t_z,   err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.in_proj_a.weight",   t_a,   err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.in_proj_b.weight",   t_b,   err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.A_log",              t_alog,err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.dt_bias",            t_dt,  err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.conv1d.weight",      t_conv,err)) return false;
                if (!st_require(trunk_st, lp + "linear_attn.out_proj.weight",    t_sout,err)) return false;

                // GDN V-head permutation: GPU r owns k_heads [r*8..r*8+7] and HF V-heads {2*(r*8+j), 2*(r*8+j)+1}!
                auto fill_gdn_in_f32 = [r, t_qkv, t_z, t_a, t_b](float* dst) {
                    std::string e;
                    size_t dr = 0;
                    auto cp = [&](const StTensorView* t, size_t sr, size_t cnt) {
                        if (!unpack_st_rows_to_f32_checked(t, sr, cnt, 2048, dst + dr * 2048, e)) {
                            std::fprintf(stderr, "[silex] FATAL GDN in unpack: %s\n", e.c_str()); std::abort();
                        }
                        dr += cnt;
                    };
                    cp(t_qkv, size_t(r) * 1024, 1024);        // Q[8 heads]
                    cp(t_qkv, 2048 + size_t(r) * 1024, 1024); // K[8 heads]
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int j = 0; j < 8; ++j) {
                            const int hv = 2 * (r * 8 + j) + pass;
                            cp(t_qkv, 4096 + size_t(hv) * 128, 128);
                        }
                    }
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int j = 0; j < 8; ++j) {
                            const int hv = 2 * (r * 8 + j) + pass;
                            cp(t_z, size_t(hv) * 128, 128);
                        }
                    }
                    for (int pass = 0; pass < 2; ++pass)
                        for (int j = 0; j < 8; ++j) cp(t_a, size_t(2 * (r * 8 + j) + pass), 1);
                    for (int pass = 0; pass < 2; ++pass)
                        for (int j = 0; j < 8; ++j) cp(t_b, size_t(2 * (r * 8 + j) + pass), 1);
                };
                if (dense_q41_mask & 1) {
                    ab[r].add_q41_custom(Qwen4Config::kGdnLocalInProj, 2048, &lw.gdn_in_proj_q41, fill_gdn_in_f32);
                } else {
                    ab[r].add_q8_custom(Qwen4Config::kGdnLocalInProj, 2048, &lw.gdn_in_proj,
                        [fill_gdn_in_f32](int8_t* qs, uint16_t* d) {
                            std::vector<float> f32(size_t(Qwen4Config::kGdnLocalInProj) * 2048);
                            fill_gdn_in_f32(f32.data());
                            for (size_t row = 0; row < Qwen4Config::kGdnLocalInProj; ++row) {
                                quantize_f32_row_to_q8_soa(f32.data() + row * 2048, 2048, qs + row * 2048, d + row * 64);
                            }
                        });
                }

                // A_log -> -exp(A_log) and dt_bias, sliced to local 16 V-heads
                std::vector<float> alog_f(32), dt_f(32);
                if (!read_st_1d_f32(t_alog, 32, alog_f.data(), err) ||
                    !read_st_1d_f32(t_dt,   32, dt_f.data(),   err)) return false;
                {
                    std::vector<uint8_t> ba(16 * sizeof(float)), bd(16 * sizeof(float));
                    float* oa = reinterpret_cast<float*>(ba.data());
                    float* od = reinterpret_cast<float*>(bd.data());
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int j = 0; j < 8; ++j) {
                            const int hv = 2 * (r * 8 + j) + pass;
                            oa[pass * 8 + j] = -std::exp(alog_f[size_t(hv)]);
                            od[pass * 8 + j] = dt_f[size_t(hv)];
                        }
                    }
                    ab[r].add_owned(std::move(ba), &lw.ssm_a_local);
                    ab[r].add_owned(std::move(bd), &lw.ssm_dt_local);
                }

                // conv1d [8192, 1, 4] -> local [4096, 4] with V-head permutation
                {
                    std::vector<float> cf(8192ULL * 4);
                    if (!read_st_1d_f32(t_conv, 8192ULL * 4, cf.data(), err)) return false;
                    std::vector<uint8_t> buf(4096ULL * 4 * sizeof(float));
                    float* out = reinterpret_cast<float*>(buf.data());
                    std::memcpy(out + 0 * 4,    cf.data() + (size_t(r) * 1024) * 4,        1024 * 4 * sizeof(float));
                    std::memcpy(out + 1024 * 4, cf.data() + (2048 + size_t(r) * 1024) * 4, 1024 * 4 * sizeof(float));
                    size_t dst_c = 2048;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int j = 0; j < 8; ++j) {
                            const int hv = 2 * (r * 8 + j) + pass;
                            std::memcpy(out + dst_c * 4, cf.data() + (4096 + size_t(hv) * 128) * 4, 128 * 4 * sizeof(float));
                            dst_c += 128;
                        }
                    }
                    ab[r].add_owned(std::move(buf), &lw.ssm_conv1d_local);
                }

                // linear_attn.norm.weight has NO +1 offset!
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "linear_attn.norm.weight", 128, &lw.ssm_norm, err, 0.0f)) return false;

                // out_proj [2048, 4096] -> column-slice local 16 V-heads
                auto fill_ssm_out_f32 = [r, t_sout](float* dst) {
                    std::string e;
                    std::vector<float> tmp(2048ULL * 4096);
                    if (!unpack_st_rows_to_f32_checked(t_sout, 0, 2048, 4096, tmp.data(), e)) {
                        std::fprintf(stderr, "[silex] FATAL ssm_out unpack: %s\n", e.c_str()); std::abort();
                    }
                    for (size_t row = 0; row < 2048; ++row) {
                        const float* rf = tmp.data() + row * 4096;
                        float* df = dst + row * 2048;
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int j = 0; j < 8; ++j) {
                                const int hv = 2 * (r * 8 + j) + pass;
                                std::memcpy(df + (pass * 8 + j) * 128, rf + size_t(hv) * 128, 128 * sizeof(float));
                            }
                        }
                    }
                };
                if (dense_q41_mask & 2) {
                    ab[r].add_q41_custom(2048, 2048, &lw.ssm_out_local_q41, fill_ssm_out_f32);
                } else {
                    ab[r].add_q8_custom(2048, 2048, &lw.ssm_out_local, [fill_ssm_out_f32](int8_t* qs, uint16_t* d) {
                        std::vector<float> f32(2048ULL * 2048);
                        fill_ssm_out_f32(f32.data());
                        for (size_t row = 0; row < 2048; ++row) {
                            quantize_f32_row_to_q8_soa(f32.data() + row * 2048, 2048, qs + row * 2048, d + row * 64);
                        }
                    });
                }
            } else {
                const StTensorView *t_q = nullptr, *t_k = nullptr, *t_v = nullptr, *t_iqk = nullptr, *t_o = nullptr;
                if (!st_require(trunk_st, lp + "self_attn.q_proj.weight", t_q, err)) return false;
                if (!st_require(trunk_st, lp + "self_attn.k_proj.weight", t_k, err)) return false;
                if (!st_require(trunk_st, lp + "self_attn.v_proj.weight", t_v, err)) return false;
                if (!st_require(trunk_st, lp + "self_attn.indexer.index_qk_proj.weight", t_iqk, err)) return false;
                if (!st_require(trunk_st, lp + "self_attn.o_proj.weight", t_o, err)) return false;

                if (dense_q41_mask & 4) {
                    ab[r].add_q41_custom(Qwen4Config::kQsaLocalQKVIdx, 2048, &lw.qsa_qkv_idx_proj_q41,
                        [r, t_q, t_k, t_v, t_iqk](float* dst) {
                            std::string e;
                            if (!unpack_st_rows_to_f32_checked(t_q,   size_t(r) * 4096, 4096, 2048, dst + 0,               e) ||
                                !unpack_st_rows_to_f32_checked(t_k,   size_t(r) * 256,  256,  2048, dst + 4096ULL * 2048,  e) ||
                                !unpack_st_rows_to_f32_checked(t_v,   size_t(r) * 256,  256,  2048, dst + 4352ULL * 2048,  e) ||
                                !unpack_st_rows_to_f32_checked(t_iqk, 0,                640,  2048, dst + 4608ULL * 2048,  e)) {
                                std::fprintf(stderr, "[silex] FATAL QSA QKV unpack: %s\n", e.c_str()); std::abort();
                            }
                        });
                } else {
                    ab[r].add_q8_custom(Qwen4Config::kQsaLocalQKVIdx, 2048, &lw.qsa_qkv_idx_proj,
                        [r, t_q, t_k, t_v, t_iqk](int8_t* qs, uint16_t* d) {
                            std::string e;
                            if (!unpack_st_rows_to_soa_q8_checked(t_q,   size_t(r) * 4096, 4096, 2048, qs + 0,              d + 0,            e) ||
                                !unpack_st_rows_to_soa_q8_checked(t_k,   size_t(r) * 256,  256,  2048, qs + 4096ULL * 2048, d + 4096ULL * 64, e) ||
                                !unpack_st_rows_to_soa_q8_checked(t_v,   size_t(r) * 256,  256,  2048, qs + 4352ULL * 2048, d + 4352ULL * 64, e) ||
                                !unpack_st_rows_to_soa_q8_checked(t_iqk, 0,                640,  2048, qs + 4608ULL * 2048, d + 4608ULL * 64, e)) {
                                std::fprintf(stderr, "[silex] FATAL QSA QKV Q8 unpack: %s\n", e.c_str()); std::abort();
                            }
                        });
                }
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "self_attn.q_norm.weight", 256, &lw.attn_q_norm, err, 1.0f)) return false;
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "self_attn.k_norm.weight", 256, &lw.attn_k_norm, err, 1.0f)) return false;

                if (dense_q41_mask & 8) {
                    ab[r].add_q41_custom(2048, 2048, &lw.attn_output_local_q41, [r, t_o](float* dst) {
                        std::string e;
                        std::vector<float> tmp(2048ULL * 4096);
                        if (!unpack_st_rows_to_f32_checked(t_o, 0, 2048, 4096, tmp.data(), e)) { std::abort(); }
                        for (size_t row = 0; row < 2048; ++row)
                            std::memcpy(dst + row * 2048, tmp.data() + row * 4096 + size_t(r) * 2048, 2048 * sizeof(float));
                    });
                } else {
                    ab[r].add_q8_custom(2048, 2048, &lw.attn_output_local, [r, t_o](int8_t* qs, uint16_t* d) {
                        std::string e;
                        std::vector<int8_t>   tmp_q(2048ULL * 4096);
                        std::vector<uint16_t> tmp_d(2048ULL * 128);
                        if (!unpack_st_rows_to_soa_q8_checked(t_o, 0, 2048, 4096, tmp_q.data(), tmp_d.data(), e)) { std::abort(); }
                        for (size_t row = 0; row < 2048; ++row) {
                            std::memcpy(qs + row * 2048, tmp_q.data() + row * 4096 + size_t(r) * 2048, 2048);
                            std::memcpy(d  + row * 64,   tmp_d.data() + row * 128  + size_t(r) * 64,   64 * sizeof(uint16_t));
                        }
                    });
                }
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "self_attn.indexer.q_layernorm.weight", 128, &lw.idx_q_norm, err, 1.0f)) return false;
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "self_attn.indexer.k_layernorm.weight", 128, &lw.idx_k_norm, err, 1.0f)) return false;
            }

            if (il == Qwen4Config::kPleLayer) {
                const StTensorView *t_pk = nullptr, *t_pv = nullptr;
                if (!st_require(trunk_st, lp + "ple.key_proj.weight",   t_pk, err)) return false;
                if (!st_require(trunk_st, lp + "ple.value_proj.weight", t_pv, err)) return false;
                ab[r].add_q8_custom(10240, 2048, &lw.ple_key_val, [t_pk, t_pv](int8_t* qs, uint16_t* d) {
                    std::string e;
                    if (!unpack_st_rows_to_soa_q8_checked(t_pk, 0, 8192, 2048, qs,                 d,                e) ||
                        !unpack_st_rows_to_soa_q8_checked(t_pv, 0, 2048, 2048, qs + 8192ULL * 2048, d + 8192ULL * 64, e)) {
                        std::abort();
                    }
                });
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "ple.norm_key.weight",   8192, &lw.ple_norm_key,   err, 1.0f)) return false;
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "ple.norm_query.weight", 8192, &lw.ple_norm_query, err, 1.0f)) return false;
                if (!st_add_f32_vec(ab[r], trunk_st, lp + "ple.norm_conv.weight",  8192, &lw.ple_norm_conv,  err, 1.0f)) return false;
                if (!st_add_f16_mat(ab[r], trunk_st, lp + "ple.conv1d.weight",     8192ULL * 4, &lw.ple_conv1d, err)) return false;
            }

            // Router + Shared expert
            const StTensorView* t_gi = nullptr;
            if (!st_require(trunk_st, lp + "mlp.gate.weight", t_gi, err)) return false;
            if (!st_add_f32_vec(ab[r], trunk_st, lp + "mlp.gate.weight", 256ULL * 2048, &lw.ffn_gate_inp, err, 0.0f)) return false;
            ab[r].add_st_q8_tensor(t_gi, 0, 256, 2048, &lw.ffn_gate_inp_q8);
            if (!st_add_f32_vec(ab[r], trunk_st, lp + "mlp.shared_expert_gate.weight", 2048, &lw.ffn_gate_inp_shexp, err, 0.0f)) return false;
            {
                const StTensorView *t_sg = nullptr, *t_su = nullptr, *t_sd = nullptr;
                if (!st_require(trunk_st, lp + "mlp.shared_expert.gate_proj.weight", t_sg, err)) return false;
                if (!st_require(trunk_st, lp + "mlp.shared_expert.up_proj.weight",   t_su, err)) return false;
                if (!st_require(trunk_st, lp + "mlp.shared_expert.down_proj.weight", t_sd, err)) return false;
                if (dense_q41_mask & 16) {
                    ab[r].add_q41_custom(1024, 2048, &lw.ffn_gate_up_shexp_q41, [t_sg, t_su](float* dst) {
                        std::string e;
                        std::vector<float> gf(512ULL * 2048), uf(512ULL * 2048);
                        if (!unpack_st_rows_to_f32_checked(t_sg, 0, 512, 2048, gf.data(), e) ||
                            !unpack_st_rows_to_f32_checked(t_su, 0, 512, 2048, uf.data(), e)) { std::abort(); }
                        for (size_t row = 0; row < 512; ++row) {
                            std::memcpy(dst + (row * 2 + 0) * 2048, gf.data() + row * 2048, 2048 * sizeof(float));
                            std::memcpy(dst + (row * 2 + 1) * 2048, uf.data() + row * 2048, 2048 * sizeof(float));
                        }
                    });
                } else {
                    ab[r].add_q8_custom(1024, 2048, &lw.ffn_gate_up_shexp, [t_sg, t_su](int8_t* qs, uint16_t* d) {
                        std::string e;
                        std::vector<int8_t>   gq(512ULL * 2048), uq(512ULL * 2048);
                        std::vector<uint16_t> gd(512ULL * 64),   ud(512ULL * 64);
                        if (!unpack_st_rows_to_soa_q8_checked(t_sg, 0, 512, 2048, gq.data(), gd.data(), e) ||
                            !unpack_st_rows_to_soa_q8_checked(t_su, 0, 512, 2048, uq.data(), ud.data(), e)) { std::abort(); }
                        for (size_t row = 0; row < 512; ++row) {
                            std::memcpy(qs + (row * 2 + 0) * 2048, gq.data() + row * 2048, 2048);
                            std::memcpy(d  + (row * 2 + 0) * 64,   gd.data() + row * 64,   64 * sizeof(uint16_t));
                            std::memcpy(qs + (row * 2 + 1) * 2048, uq.data() + row * 2048, 2048);
                            std::memcpy(d  + (row * 2 + 1) * 64,   ud.data() + row * 64,   64 * sizeof(uint16_t));
                        }
                    });
                }
                ab[r].add_st_q8_tensor(t_sd, 0, 2048, 512, &lw.ffn_down_shexp);
            }

            // Routed NVFP4 experts
            std::vector<StExpertPtrs> exps;
            if (!st_resolve_layer_experts(trunk_st, il, gpu[r].exp_base, gpu[r].exp_count, exps, err)) return false;
            st_add_nvfp4_experts(ab[r], std::move(exps), &lw.ffn_gate_up_exps_nvfp4, &lw.ffn_down_exps_nvfp4);

            if (has_cvec && il >= 1 && il <= 39) {
                const GgufTensor* tc = cvec_gguf.find("direction." + std::to_string(il));
                if (tc) ab[r].add_raw(tc->data, tc->nbytes, &lw.cvec_dir);
            }
        }
    }

    // Step 4: Parallel upload to GPU 0 and GPU 1 + host embd/PLE prefault
    bool ok0 = false, ok1 = false;
    std::string err0, err1;
    std::thread th0([&] { ok0 = ab[0].upload(0, &gpu[0].vram_arena, &gpu[0].vram_bytes, err0); });
    std::thread th1([&] { ok1 = ab[1].upload(1, &gpu[1].vram_arena, &gpu[1].vram_bytes, err1); });
    std::thread pf_emb([&] { prefault_host_mmap_mt(t_embd->data, t_embd->nbytes, 1); });
    std::thread pf_ple([&] {
        if (t_ple_gguf) prefault_host_mmap_mt(t_ple_gguf->data, t_ple_gguf->nbytes, 4);
    });
    th0.join();
    th1.join();
    pf_emb.join();
    pf_ple.join();
    if (!ok0 || !ok1) {
        err = !ok0 ? err0 : err1;
        destroy();
        return false;
    }

    for (int r = 0; r < 2; ++r) {
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (!Qwen4Config::is_qsa(il)) continue;
            auto& lw = gpu[r].layers[il];
            if (dense_q41_mask & 4) {
                lw.qsa_qkv_proj_q41 = lw.qsa_qkv_idx_proj_q41;
                lw.qsa_qkv_proj_q41.rows = 4608;
                lw.idx_qk_proj_q41.w_pair = lw.qsa_qkv_idx_proj_q41.w_pair + size_t(4608 / 16) * (2048 / 64) * 32;
                lw.idx_qk_proj_q41.dm     = lw.qsa_qkv_idx_proj_q41.dm     + size_t(4608 / 16) * (2048 / 32) * 16;
                lw.idx_qk_proj_q41.rows   = 640;
                lw.idx_qk_proj_q41.cols   = 2048;
            } else {
                lw.qsa_qkv_proj = lw.qsa_qkv_idx_proj;
                lw.idx_qk_proj.qs = lw.qsa_qkv_idx_proj.qs + 4608ULL * 2048;
                lw.idx_qk_proj.d  = lw.qsa_qkv_idx_proj.d  + 4608ULL * 64;
            }
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[silex] Loaded NVFP4+FP8 SOA TP=2/EP=2 (dense_q41=0x%x, q6k_lm=%d, ple=%s, %d/%d experts, %d shared [%d..%d)) in %.2f s | "
                "GPU0=%.2f/%.2f GiB clean, GPU1=%.2f/%.2f GiB clean\n",
                dense_q41_mask, is_q6k_lm ? 1 : 0, use_gguf_ple ? "Q8_0" : "FP8",
                gpu[0].exp_count, gpu[1].exp_count, std::max(0, ep_sh_hi - ep_sh_lo), ep_sh_lo, ep_sh_hi, sec,
                gpu[0].vram_bytes / 1073741824.0, gpu[0].clean_vram_bytes / 1073741824.0,
                gpu[1].vram_bytes / 1073741824.0, gpu[1].clean_vram_bytes / 1073741824.0);
    return true;
}

void Qwen4Model::lookup_token_embd(int32_t tok, float* out_f32) const {
    if (!lookup_token_embd_host(h_token_embd_raw, token_embd_type, tok,
                                Qwen4Config::kVocab, Qwen4Config::kEmbd, out_f32)) {
        std::fprintf(stderr, "[silex] WARNING: out-of-range token id %d (vocab=%d)\n", tok, Qwen4Config::kVocab);
    }
}

void Qwen4Model::lookup_ple_embd(int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2, float* out_f32) const {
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

} // namespace q4
