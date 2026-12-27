// Silex Continuous-Batching Daemon for Muse-Glimmer-1.5-30B-NVFP4 (1-GPU & 2-GPU)
// Supports:
//   - Native ModelOpt NVFP4 MMA SM86 kernels (zero conversion)
//   - 1-GPU (--gpus 1 [--gpu-id 0]) or 2-GPU PCIe PHB AllReduce (--gpus 2)
//   - Native NVFP4 DFlash-2 assistant + SuffixDrafter exact 0-KL speculative decoding
//   - CUDA-graphed ragged continuous batching (up to 16 concurrent slots)
#include "../daemon_common.hpp"
#include "glimmer_config.hpp"
#include "glimmer_dflash2.hpp"
#include "glimmer_engine.hpp"
#include "glimmer_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace glimmer;

namespace {

struct GlimmerDaemonTraits {
    using Stats = q4::SpecStats;
    static constexpr int kMaxVerifyT = glimmer::kMaxVerifyT;
    static constexpr int32_t kVocab = GlimmerConfig::kVocab;
    static constexpr bool kSupportsVision = true;
    static constexpr uint32_t kVisionEmbd = GlimmerConfig::kEmbd;

    static bool is_stop_tok(int32_t tok, int32_t eos_id) {
        return tok < 0 || tok == eos_id ||
               tok == GlimmerConfig::kEosId || tok == GlimmerConfig::kEotId;
    }

    static bool has_loop(GlimmerEngine&) { return false; }
    static int alloc_slot(GlimmerEngine& e, int /*loop_passes*/) { return e.alloc_slot(); }
    static int32_t prefill_slot(
        GlimmerEngine& e, int sid, const int32_t* toks, int n,
        const float* img, int n_img,
        const q4::SamplingParams& sp, q4::FastRng& rng, bool& out_of_kv
    ) {
        GlimmerStepResult res = e.prefill_slot(sid, toks, n, sp, rng, img, n_img);
        out_of_kv = res.out_of_kv;
        return res.next_token;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string trunk_path;
    std::string dflash2_path = "-";
    int gpus      = 2;
    int gpu_id    = -1; // default: GPU 0+1 for TP=2, GPU 0 for TP=1
    int max_seq   = 65536;
    int max_slots = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trunk") trunk_path = next();
        else if (a == "--dflash2") dflash2_path = next();
        else if (a == "--gpus") gpus = std::atoi(next().c_str());
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--max-seq") max_seq = std::atoi(next().c_str());
        else if (a == "--max-slots") max_slots = std::atoi(next().c_str());
        // Accept and ignore Qwen4-only flags for drop-in server.py compatibility
        else if (a == "--ple" || a == "--control-vector" || a == "--cvec-alpha" || a == "--loop-adapter") {
            (void)next();
        } else {
            std::fprintf(stderr, "[glimmer-daemon] Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (trunk_path.empty()) {
        std::fprintf(stderr,
            "Usage: %s --trunk <Muse-Glimmer-1.5-30B-NVFP4-dir> [--dflash2 <assistant-dir>] "
            "[--gpus 1|2] [--gpu-id 0] [--max-seq 65536] [--max-slots 8]\n",
            argv[0]);
        return 1;
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "[glimmer-daemon] No CUDA GPUs detected\n");
        return 1;
    }
    if (gpu_id >= 0 && gpus != 1) gpus = 1;
    if (gpus > n_dev) gpus = n_dev;
    if (gpus != 1 && gpus != 2) {
        std::fprintf(stderr, "[glimmer-daemon] --gpus must be 1 or 2 (got %d)\n", gpus);
        return 1;
    }

    const int dev0 = (gpus == 2) ? 0 : ((gpu_id >= 0) ? gpu_id : 0);
    const int dev1 = (gpus == 2) ? 1 : dev0;
    if (dev0 < 0 || dev0 >= n_dev || dev1 < 0 || dev1 >= n_dev) {
        std::fprintf(stderr, "[glimmer-daemon] Invalid GPU id (%d) for %d detected GPU(s)\n", dev0, n_dev);
        return 1;
    }
    for (int d : (gpus == 2 ? std::vector<int>{dev0, dev1} : std::vector<int>{dev0})) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess || prop.major < 8) {
            std::fprintf(stderr,
                "[glimmer-daemon] GPU %d (%s, SM%d%d) is unsupported: Silex requires Ampere SM80/SM86+ (built for sm_86)\n",
                d, prop.name, prop.major, prop.minor);
            return 1;
        }
    }

    std::fprintf(stderr,
        "[glimmer-daemon] Loading Muse-Glimmer-1.5-30B-NVFP4 (TP=%d, max_seq=%d, max_slots=%d)...\n",
        gpus, max_seq, max_slots);

    GlimmerModel model;
    std::string err;
    if (!model.load(trunk_path, gpus, dev0, dev1, err)) {
        std::fprintf(stderr, "[glimmer-daemon] Model load FAILED: %s\n", err.c_str());
        return 1;
    }

    GlimmerEngine engine;
    if (!engine.init(&model, max_seq, /*use_graphs=*/true, max_slots)) {
        std::fprintf(stderr, "[glimmer-daemon] Engine init FAILED\n");
        return 1;
    }

    bool df2_ok = false;
    if (!dflash2_path.empty() && dflash2_path != "-") {
        if (engine.init_dflash2(dflash2_path, err)) df2_ok = true;
        else std::fprintf(stderr, "[glimmer-daemon] DFlash-2 load FAILED: %s\n", err.c_str());
    }

    size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
    cudaSetDevice(dev0); cudaMemGetInfo(&f0, &t0);
    if (gpus == 2) {
        cudaSetDevice(dev1); cudaMemGetInfo(&f1, &t1);
    }

    const auto& pcfg = engine.spec_policy().config();
    q4::DaemonRuntimeConfig rcfg;
    rcfg.optk           = pcfg.optk_override;
    rcfg.gamma          = pcfg.gamma;
    rcfg.min_k          = pcfg.min_k;
    rcfg.dr_ms_override = pcfg.dr_ms_override;
    rcfg.vr_ms_fixed    = pcfg.vr_ms_fixed;
    rcfg.block_verify   = q4::SpeculativeSampler::default_block_verify();
    const std::string prov = q4::format_daemon_provenance_json(rcfg)
        + ",\"prefix_cache\":" + (engine.prefix_cache_enabled() ? "true" : "false")
        + ",\"tc_local_prefill\":" + (engine.tc_local_prefill() ? "true" : "false")
        + ",\"df2_prefill_skip\":" + (engine.df2_prefill_skip() ? "true" : "false")
        + ",\"turn_cache\":" + (engine.turn_cache_enabled() ? "true" : "false");

    const char* active_quant = (model.nvfp4_mask == kNvAll) ? "NVFP4"
                             : (model.nvfp4_mask == 0u)     ? "U4S8"
                                                            : "NVFP4+U4S8";
    if (gpus == 2) {
        std::printf(
            "READY {\"arch\":\"muse_glimmer\",\"gpus\":2,\"checkpoint_quant\":\"NVFP4\",\"quant\":\"%s\",\"max_seq\":%d,\"max_slots\":%d,"
            "\"dflash2\":%s,\"tc_prefill\":%s,\"loop\":false,\"cvec\":false,"
            "\"free_mib_gpu0\":%.1f,\"free_mib_gpu1\":%.1f,%s}\n",
            active_quant, max_seq, engine.max_slots(), df2_ok ? "true" : "false",
            engine.tc_prefill() ? "true" : "false", f0 / 1048576.0, f1 / 1048576.0, prov.c_str());
    } else {
        std::printf(
            "READY {\"arch\":\"muse_glimmer\",\"gpus\":1,\"gpu_id\":%d,\"checkpoint_quant\":\"NVFP4\",\"quant\":\"%s\",\"max_seq\":%d,\"max_slots\":%d,"
            "\"dflash2\":%s,\"tc_prefill\":%s,\"loop\":false,\"cvec\":false,"
            "\"free_mib\":%.1f,%s}\n",
            dev0, active_quant, max_seq, engine.max_slots(), df2_ok ? "true" : "false",
            engine.tc_prefill() ? "true" : "false", f0 / 1048576.0, prov.c_str());
    }
    std::fflush(stdout);

    q4::run_daemon_loop<GlimmerEngine, GlimmerDaemonTraits>(engine);

    engine.destroy();
    model.destroy();
    return 0;
}
