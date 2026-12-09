#include "gguf.hpp"
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [ple.gguf] [cvec.gguf]\n", argv[0]);
        return 1;
    }
    for (int a = 1; a < argc; ++a) {
        q4::GgufFile f;
        std::string err;
        if (!f.open(argv[a], err)) {
            std::fprintf(stderr, "ERR opening %s: %s\n", argv[a], err.c_str());
            return 2;
        }
        std::printf("=== %s ===\n", argv[a]);
        std::printf("  ver=%u file=%.2f GiB data_offset=%llu tensors=%zu kv=%zu\n",
                    f.version(), f.file_size() / 1073741824.0,
                    (unsigned long long)f.data_offset(), f.tensors().size(), f.kv().size());
        std::printf("  arch=%s blocks=%lld embd=%lld nh=%lld nkv=%lld exps=%lld/%lld ple=%lld\n",
                    f.get_str("general.architecture", "?").c_str(),
                    (long long)f.get_i64("qwen4exp.block_count"),
                    (long long)f.get_i64("qwen4exp.embedding_length"),
                    (long long)f.get_i64("qwen4exp.attention.head_count"),
                    (long long)f.get_i64("qwen4exp.attention.head_count_kv"),
                    (long long)f.get_i64("qwen4exp.expert_count"),
                    (long long)f.get_i64("qwen4exp.expert_used_count"),
                    (long long)f.get_i64("qwen4exp.embedding_length_per_layer_input"));

        if (a == 1) {
            std::printf("  --- Non-block tensors ---\n");
            for (const auto& t : f.tensors()) {
                if (t.name.rfind("blk.", 0) != 0) {
                    auto info = q4::ggml_type_info(t.type);
                    std::printf("    %-38s %-7s [", t.name.c_str(), info.name);
                    for (size_t i = 0; i < t.dims.size(); ++i)
                        std::printf("%s%llu", i ? "," : "", (unsigned long long)t.dims[i]);
                    std::printf("]  %.2f MB\n", t.nbytes / 1e6);
                }
            }
            for (const char* prefix : {"blk.0.", "blk.3."}) {
                std::printf("  --- %s tensors ---\n", prefix);
                for (const auto& t : f.tensors()) {
                    if (t.name.rfind(prefix, 0) == 0) {
                        auto info = q4::ggml_type_info(t.type);
                        std::printf("    %-38s %-7s [", t.name.c_str(), info.name);
                        for (size_t i = 0; i < t.dims.size(); ++i)
                            std::printf("%s%llu", i ? "," : "", (unsigned long long)t.dims[i]);
                        std::printf("]  %.2f MB\n", t.nbytes / 1e6);
                    }
                }
            }
        } else {
            int shown = 0;
            for (const auto& t : f.tensors()) {
                if (shown++ < 8) {
                    auto info = q4::ggml_type_info(t.type);
                    std::printf("    %-38s %-7s [", t.name.c_str(), info.name);
                    for (size_t i = 0; i < t.dims.size(); ++i)
                        std::printf("%s%llu", i ? "," : "", (unsigned long long)t.dims[i]);
                    std::printf("]  %.2f MB\n", t.nbytes / 1e6);
                }
            }
        }
    }
    return 0;
}
