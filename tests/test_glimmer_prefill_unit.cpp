#include "glimmer/glimmer_prefill.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace glimmer;

namespace {

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

void check_flags() {
    const char* name = "SILEX_TEST_PREFILL_FLAG";
    bool value = true;
    unsetenv(name);
    check(read_prefill_flag(name, false, value) && !value, "unset uses fallback");
    setenv(name, "", 1);
    check(read_prefill_flag(name, true, value) && value, "empty uses fallback");
    for (const char* flag : {"0", "1"}) {
        setenv(name, flag, 1);
        const bool enabled = *flag == '1';
        check(read_prefill_flag(name, !enabled, value) && value == enabled, "explicit flag");
    }
    for (const char* flag : {"2", "-1", "true", "false", "01", "1 ", " 0", "yes"}) {
        setenv(name, flag, 1);
        check(!read_prefill_flag(name, false, value), "invalid flag accepted");
    }
    unsetenv(name);
}

int check_windows(int begin, int end, int system = -1, int turn = -1) {
    constexpr int window = GlimmerConfig::kDf2Window;
    std::array<int, window> ring;
    ring.fill(-1);
    for (int i = std::max(0, begin - window); i < begin; ++i) ring[i % window] = i;
    int skipped = 0;
    for (int pos = begin; pos < end;) {
        int next = std::min(end, pos + kPrefillChunkMax);
        for (int boundary : {system, turn}) {
            if (boundary > pos) next = std::min(next, boundary);
        }
        if (prefill_needs_taps(pos, next - pos, end, system, turn)) {
            for (int i = pos; i < next; ++i) ring[i % window] = i;
        } else {
            ++skipped;
        }
        if (next == system || next == turn || next == end) {
            for (int i = std::max(0, next - window); i < next; ++i) {
                check(ring[i % window] == i, "checkpoint contains a stale DFlash-2 row");
            }
        }
        pos = next;
    }
    return skipped;
}

}

int main() {
    check_flags();
    for (int n : {1, 64, 512, 2047, 2048, 2049, 2560, 4095, 4096, 4097, 8192}) {
        check(check_windows(0, n) == std::max(0, n - 2048) / 512, "wrong number of expired chunks");
    }
    check(check_windows(0, 8192, 3000) == 7, "system checkpoint");
    check(check_windows(0, 6000, 500) > 0, "early system checkpoint");
    check(check_windows(0, 12000, 3000, 7000) == 9, "system and turn checkpoints");
    check(check_windows(0, 8000, 2600, 3200) > 0, "overlapping checkpoints");
    check(check_windows(0, 12000, 7000, 3000) == 9, "boundary order");
    for (int begin : {0, 1, 127, 512, 2048, 2200, 3000, 4097, 129000}) {
        for (int length : {1, 64, 1000, 2048, 2049, 4097, 6800, 8192}) {
            check_windows(begin, begin + length);
            check_windows(begin, begin + length, -1, begin + length / 2);
        }
    }
    check(check_windows(2200, 9000, -1, 5800) > 0, "long suffix after a cache hit");
    std::puts("[PASS] Glimmer prefill flags and DFlash-2 windows");
}
