#include "daemon_common.hpp"
#include "engine.hpp"
#include "model.hpp"
#include "model_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace q4;

namespace {

struct Engine2GPUTraits {
    using Stats = SpecStats;
    static constexpr int kMaxVerifyT = q4::kMaxVerifyT;

    static bool has_loop(Qwen4Engine& e) { return e.has_loop(); }
    static int alloc_slot(Qwen4Engine& e, int loop_passes) { return e.alloc_slot(loop_passes); }
    static int32_t prefill_slot(
        Qwen4Engine& e, int sid, const int32_t* toks, int n,
        const float* img, int n_img, const SamplingParams& sp, FastRng& rng, bool& out_of_kv
    ) {
        StepResult res = e.prefill_slot(sid, toks, n, img, n_img, sp, rng);
        out_of_kv = res.out_of_kv;
        return res.next_token;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string trunk_path;
    std::string ple_path;
    std::string dflash2_path = "-";
    std::string cvec_path = "-";
    float       cvec_alpha = 1.0f;
    std::string loop_path = "-";
    int         max_seq = 65536;
    int         max_slots = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") trunk_path = next();
        else if (a == "--ple") ple_path = next();
        else if (a == "--dflash2") dflash2_path = next();
        else if (a == "--control-vector") cvec_path = next();
        else if (a == "--cvec-alpha") cvec_alpha = std::strtof(next().c_str(), nullptr);
        else if (a == "--loop-adapter") loop_path = next();
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--max-slots") max_slots = std::atoi(next().c_str());
    }
    if (ple_path == "-") ple_path.clear();
    if (trunk_path.empty() || (ple_path.empty() && !SafetensorsModel::is_safetensors_path(trunk_path))) {
        std::fprintf(stderr, "Usage: %s --trunk <gguf|nvfp4_dir> [--ple <gguf>] [options]\n", argv[0]);
        return 1;
    }

    std::fprintf(stderr, "[silex-daemon] Loading Qwen4-35B-A3B (max_seq=%d, max_slots=%d)...\n", max_seq, max_slots);
    Qwen4Model model;
    std::string err;
    const int exp_gpu0 = (max_seq > 131072) ? 116 : ((max_seq > 65536 || max_slots > 8) ? 122 : 128);
    std::string cvec_arg = (cvec_path == "-") ? "" : cvec_path;
    if (!model.load(trunk_path, ple_path, cvec_arg, cvec_alpha, err, exp_gpu0)) {
        std::fprintf(stderr, "[daemon] Model load FAILED: %s\n", err.c_str());
        return 1;
    }
    const bool cvec_ok = model.has_cvec;

    Qwen4Engine engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true, max_slots)) {
        std::fprintf(stderr, "[daemon] Engine init FAILED\n");
        return 1;
    }
    bool df2_ok = false;
    if (!dflash2_path.empty() && dflash2_path != "-") {
        if (engine.init_dflash2(dflash2_path, err)) df2_ok = true;
        else std::fprintf(stderr, "[daemon] DFlash2 load FAILED: %s\n", err.c_str());
    }
    bool loop_ok = false;
    if (!loop_path.empty() && loop_path != "-") {
        if (engine.init_loop_adapter(loop_path, err)) loop_ok = true;
        else std::fprintf(stderr, "[daemon] Loop adapter load FAILED: %s\n", err.c_str());
    }

    size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
    cudaSetDevice(0); cudaMemGetInfo(&f0, &t0);
    cudaSetDevice(1); cudaMemGetInfo(&f1, &t1);
    const auto& pcfg = engine.spec_policy().config();
    DaemonRuntimeConfig rcfg;
    rcfg.ep_g1_wt       = silex_ep_g1_wt();
    rcfg.ep_shared      = std::max(0, model.gpu[0].ep_sh_hi - model.gpu[0].ep_sh_lo);
    rcfg.df2_vocab      = engine.df2_vocab();
    rcfg.optk           = pcfg.optk_override;
    rcfg.gamma          = pcfg.gamma;
    rcfg.min_k          = pcfg.min_k;
    rcfg.dr_ms_override = pcfg.dr_ms_override;
    rcfg.vr_ms_fixed    = pcfg.vr_ms_fixed;
    rcfg.block_verify   = SpeculativeSampler::default_block_verify();
    rcfg.moe_hw16       = silex_moe_hw16();
    rcfg.f32_router     = silex_f32_router();
    rcfg.f32_allreduce  = silex_f32_allreduce();
    rcfg.q6k_lm         = (model.gpu[0].lm_head_q6k.qs != nullptr);
    rcfg.q6k_hc         = (model.gpu[0].layers[0].hc_attn_up_q6k.qs != nullptr);
    rcfg.dense_q41_mask = model.dense_q41_mask;
    const std::string prov = format_daemon_provenance_json(rcfg)
        + ",\"prefix_cache\":" + (engine.prefix_cache_enabled() ? "true" : "false");
    std::printf(
        "READY {\"gpus\":2,\"quant\":\"%s\",\"max_seq\":%d,\"max_slots\":%d,\"dflash2\":%s,\"loop\":%s,\"cvec\":%s,"
        "\"free_mib_gpu0\":%.1f,\"free_mib_gpu1\":%.1f,%s}\n",
        model.is_nvfp4_moe ? "NVFP4" : (model.is_q4_moe ? "UD-IQ4_XS" : "Q8_0"),
        max_seq, engine.max_slots(),
        df2_ok ? "true" : "false",
        loop_ok ? "true" : "false",
        cvec_ok ? "true" : "false",
        f0 / (1024.0 * 1024.0), f1 / (1024.0 * 1024.0),
        prov.c_str());
    std::fflush(stdout);

    run_daemon_loop<Qwen4Engine, Engine2GPUTraits>(engine);

    engine.destroy();
    model.destroy();
    return 0;
}
