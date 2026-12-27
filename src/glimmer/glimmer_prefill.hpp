#pragma once

#include "glimmer_config.hpp"

#include <cstdio>
#include <cstdlib>

namespace glimmer {

inline constexpr int kPrefillChunkMax = 512;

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

inline bool prefill_needs_taps(int pos, int count, int end, int system, int turn) {
    auto overlaps = [&](int boundary) {
        return pos < boundary && pos + count > boundary - GlimmerConfig::kDf2Window;
    };
    return overlaps(end) || overlaps(system) || overlaps(turn);
}

}
