#pragma once

#include "glimmer_config.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace glimmer {

inline constexpr int kPrefillChunkMax      = 512;
inline constexpr int kPrefillMacroChunkMax = 1024;

inline bool read_prefill_flag(const char* name, bool fallback, bool& out) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        out = fallback;
    } else if ((value[0] == '0' || value[0] == '1') && !value[1]) {
        out = value[0] == '1';
    } else {
        std::fprintf(stderr, "[glimmer] %s must be 0, 1, empty or unset\n", name);
        return false;
    }
    return true;
}

inline bool read_prefill_ar_mode(const char* name, int fallback, int& out) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        out = fallback;
    } else if (std::strcmp(value, "q8") == 0) {
        out = 1;
    } else if (std::strcmp(value, "q6") == 0) {
        out = 4;
    } else if (std::strcmp(value, "q6_16") == 0) {
        out = 5;
    } else {
        std::fprintf(stderr, "[glimmer] %s must be q8, q6, q6_16, empty or unset\n", name);
        return false;
    }
    return true;
}

inline bool plan_prefill_microbatches(int T, int& t_a, int& t_b) {
    if (T < 128) {
        t_a = T;
        t_b = 0;
        return false;
    }
    if (T > kPrefillChunkMax) {
        t_a = (((T + 1) / 2 + 63) / 64) * 64;
        if (t_a > kPrefillChunkMax) t_a = kPrefillChunkMax;
        t_b = T - t_a;
        return true;
    }
    t_a = ((T / 2) / 64) * 64;
    if (t_a < 64) t_a = 64;
    t_b = T - t_a;
    return true;
}

inline int prefill_dma_stages(int T, int ar_mode, bool pipelined) {
    if (!pipelined) return 1;
    if (T >= 384) return (ar_mode == 1) ? 8 : 6;
    if (T >= 128) return 4;
    if (T >= 32)  return 2;
    return 1;
}

inline bool prefill_needs_taps(int pos, int count, int end, int system, int turn) {
    auto overlaps = [&](int boundary) {
        return pos < boundary && pos + count > boundary - GlimmerConfig::kDf2Window;
    };
    return overlaps(end) || overlaps(system) || overlaps(turn);
}

}
