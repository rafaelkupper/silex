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

    const char* ar_name = "SILEX_TEST_PREFILL_AR_MODE";
    int mode = -1;
    unsetenv(ar_name);
    check(read_prefill_ar_mode(ar_name, 1, mode) && mode == 1, "ar mode unset fallback");
    setenv(ar_name, "", 1);
    check(read_prefill_ar_mode(ar_name, 4, mode) && mode == 4, "ar mode empty fallback");
    setenv(ar_name, "q8", 1);
    check(read_prefill_ar_mode(ar_name, 4, mode) && mode == 1, "ar mode q8");
    setenv(ar_name, "q6", 1);
    check(read_prefill_ar_mode(ar_name, 1, mode) && mode == 4, "ar mode q6");
    setenv(ar_name, "q6_16", 1);
    check(read_prefill_ar_mode(ar_name, 1, mode) && mode == 5, "ar mode q6_16");
    for (const char* bad : {"q4", "f16", "q5", "Q8", "q6 ", "1"}) {
        setenv(ar_name, bad, 1);
        check(!read_prefill_ar_mode(ar_name, 1, mode), "invalid ar mode accepted");
    }
    unsetenv(ar_name);

    for (int T = 1; T <= kPrefillMacroChunkMax; ++T) {
        int t_a = 0, t_b = 0;
        const bool split = plan_prefill_microbatches(T, t_a, t_b);
        check(t_a + t_b == T, "microbatch sum mismatch");
        if (T < 128) {
            check(!split && t_a == T && t_b == 0, "small T should not split");
        } else {
            check(split && t_a >= 64 && t_a <= kPrefillChunkMax &&
                  t_b >= 64 && t_b <= kPrefillChunkMax && (t_a % 64) == 0,
                  "invalid microbatch split");
        }
        for (int ar_m : {1, 4, 5}) {
            const int s_off = prefill_dma_stages(T, ar_m, false);
            const int s_on  = prefill_dma_stages(T, ar_m, true);
            check(s_off == 1, "non-pipelined stage count must be 1");
            check(s_on >= 1 && s_on <= 8, "pipelined stage count out of range");
        }
    }
    int t_a = 0, t_b = 0;
    check(plan_prefill_microbatches(512, t_a, t_b) && t_a == 256 && t_b == 256, "512 splits 256+256");
    check(plan_prefill_microbatches(1024, t_a, t_b) && t_a == 512 && t_b == 512, "1024 splits 512+512");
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
