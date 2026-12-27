#include "daemon_common.hpp"
#include "engine_1gpu.hpp"
#include "model_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace q4;

namespace {

struct Engine1GPUTraits {
    using Stats = Spec1GPUStats;
    static constexpr int kMaxVerifyT = Qwen4Engine1GPU::kMaxVerifyT;

    static bool has_loop(Qwen4Engine1GPU&) { return false; }
    static int alloc_slot(Qwen4Engine1GPU& e, int /*loop_passes*/) { return e.alloc_slot(); }
    static int32_t prefill_slot(
        Qwen4Engine1GPU& e, int sid, const int32_t* toks, int n,
        const float* img, int n_img, const SamplingParams& sp, FastRng& rng, bool& out_of_kv
    ) {
        return e.prefill_slot(sid, toks, n, img, n_img, sp, rng, &out_of_kv);
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string trunk_path, ple_path, dflash2_path = "-", cvec_path = "-";
    float cvec_alpha = 1.0f;
    int max_seq = 65536;
    int max_slots = 1;
    int gpu_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") trunk_path = next();
        else if (a == "--ple") ple_path = next();
        else if (a == "--dflash2") dflash2_path = next();
        else if (a == "--control-vector") cvec_path = next();
        else if (a == "--cvec-alpha") cvec_alpha = std::strtof(next().c_str(), nullptr);
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--max-slots") max_slots = std::atoi(next().c_str());
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--loop-adapter") {
            std::string lp = next();
            if (!lp.empty() && lp != "-") {
                std::fprintf(stderr, "[daemon-1gpu] ERROR: --loop-adapter is only supported on 2-GPU silex-daemon (got '%s')\n", lp.c_str());
                return 1;
            }
        }
    }
    if (ple_path == "-") ple_path.clear();
    if (trunk_path.empty() || (ple_path.empty() && !SafetensorsModel::is_safetensors_path(trunk_path))) {
        std::fprintf(stderr, "Usage: %s --trunk <iq4xs.gguf|nvfp4_dir> [--ple <ple.gguf>] [--gpu-id 0] [--max-slots 16] [options]\n", argv[0]);
        return 1;
    }

    Qwen4Model1GPU model;
    std::string err;
    std::string cvec_arg = (cvec_path == "-") ? "" : cvec_path;
    if (!model.load(trunk_path, ple_path, cvec_arg, cvec_alpha, gpu_id, err)) {
        std::fprintf(stderr, "[daemon-1gpu] Model load FAILED: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine1GPU engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true, max_slots)) {
        std::fprintf(stderr, "[daemon-1gpu] Engine init FAILED\n");
        return 1;
    }
    bool df2_ok = false;
    if (!dflash2_path.empty() && dflash2_path != "-") {
        df2_ok = engine.init_dflash2(dflash2_path, err);
    }

    size_t fb = 0, tb = 0;
    cudaSetDevice(gpu_id);
    cudaMemGetInfo(&fb, &tb);
    const auto& pcfg = engine.spec_policy().config();
    DaemonRuntimeConfig rcfg;
    rcfg.ep_g1_wt       = 100;
    rcfg.ep_shared      = 0;
    rcfg.df2_vocab      = engine.df2_vocab();
    rcfg.optk           = pcfg.optk_override;
    rcfg.gamma          = pcfg.gamma;
    rcfg.min_k          = pcfg.min_k;
    rcfg.dr_ms_override = pcfg.dr_ms_override;
    rcfg.vr_ms_fixed    = pcfg.vr_ms_fixed;
    rcfg.block_verify   = SpeculativeSampler::default_block_verify();
    rcfg.moe_hw16       = silex_moe_hw16();
    rcfg.f32_router     = silex_f32_router();
    rcfg.f32_allreduce  = false;
    rcfg.q6k_lm         = (model.lm_head_q6k.qs != nullptr);
    rcfg.q6k_hc         = (model.layers[0].hc_attn_up_q6k.qs != nullptr);
    rcfg.dense_q41_mask = model.dense_q41_mask;
    const std::string prov = format_daemon_provenance_json(rcfg)
        + ",\"prefix_cache\":" + (engine.prefix_cache_enabled() ? "true" : "false");
    std::printf("READY {\"gpus\":1,\"gpu_id\":%d,\"quant\":\"%s\",\"max_seq\":%d,\"max_slots\":%d,"
                "\"dflash2\":%s,\"loop\":false,\"cvec\":%s,\"free_mib\":%.1f,%s}\n",
                gpu_id, model.is_nvfp4_moe ? "NVFP4" : "UD-IQ4_XS", max_seq, engine.max_slots(),
                df2_ok ? "true" : "false", model.has_cvec ? "true" : "false",
                fb / 1048576.0, prov.c_str());
    std::fflush(stdout);

    run_daemon_loop<Qwen4Engine1GPU, Engine1GPUTraits>(engine);

    engine.destroy();
    model.destroy();
    return 0;
}
