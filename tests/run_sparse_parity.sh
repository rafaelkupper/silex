#!/usr/bin/env bash
# Reproducible real-engine sparse-parity and layer-bisect suite.
# Uses the frozen tokenized prompt fixtures under tests/fixtures/ so doc edits
# never silently change prompt token IDs, captures both stdout and stderr
# (2>&1), records exact exit codes for every configuration, and exits non-zero
# if any configuration fails.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODELS_DIR="${MODELS_DIR:-./models/Qwen4-35B-A3B}"
TRUNK_Q8="${SILEX_TRUNK_Q8:-${MODELS_DIR}/qwen4-35b-a3b-Q8_0-trunk40.gguf}"
TRUNK_IQ4="${SILEX_TRUNK_IQ4:-${MODELS_DIR}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf}"
if [[ -n "${SILEX_TRUNK_NVFP4:-}" ]]; then
    TRUNK_NVFP4="$SILEX_TRUNK_NVFP4"
elif [[ -d "${MODELS_DIR}/Qwen4-35B-A3B-NVFP4" ]]; then
    TRUNK_NVFP4="${MODELS_DIR}/Qwen4-35B-A3B-NVFP4"
else
    TRUNK_NVFP4="$(dirname "$MODELS_DIR")/Qwen4-35B-A3B-NVFP4"
fi
PLE_PATH="${SILEX_PLE:-${MODELS_DIR}/Qwen4-35B-A3B-PLE-Q8_0.gguf}"
GPU1_ID="${SILEX_GPU1_ID:-1}"
if [[ "${SILEX_UPDATE_BENCHMARKS:-0}" == "1" ]]; then
    OUT_LOG="${SILEX_SPARSE_LOG:-benchmarks/real_sparse_parity.txt}"
    BISECT_LOG="${SILEX_BISECT_LOG:-benchmarks/layer_bisect.txt}"
else
    OUT_LOG="${SILEX_SPARSE_LOG:-build/real_sparse_parity.txt}"
    BISECT_LOG="${SILEX_BISECT_LOG:-build/layer_bisect.txt}"
fi
FIXTURE_DIR="${SILEX_FIXTURE_DIR:-tests/fixtures}"

P_CPP="real_cpp_2560:${FIXTURE_DIR}/real_cpp_2560.bin"
P_PROSE="real_prose_2563:${FIXTURE_DIR}/real_prose_2563.bin"
P_PY="real_python_2601:${FIXTURE_DIR}/real_python_2601.bin"

for f in "${FIXTURE_DIR}/real_cpp_2560.bin" "${FIXTURE_DIR}/real_prose_2563.bin" "${FIXTURE_DIR}/real_python_2601.bin"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing fixture $f" >&2
        exit 2
    fi
done

mkdir -p "$(dirname "$OUT_LOG")" "$(dirname "$BISECT_LOG")"
: > "$OUT_LOG"
: > "$BISECT_LOG"

declare -a NAMES=()
declare -a CODES=()
any_fail=0

run_case() {
    local name="$1"
    local log_file="$2"
    shift 2
    local cmd_str="$*"
    if [[ -n "${MODELS_DIR:-}" ]]; then
        cmd_str="${cmd_str//${MODELS_DIR}/\${MODELS_DIR}}"
    fi
    {
        echo ""
        echo "########################################################################"
        echo "# CASE: ${name}"
        echo "# CMD:  ${cmd_str}"
        echo "########################################################################"
    } | tee -a "$log_file"
    "$@" 2>&1 | tee -a "$log_file"
    local rc="${PIPESTATUS[0]}"
    echo "[EXIT=${rc}] ${name}" | tee -a "$log_file"
    NAMES+=("$name")
    CODES+=("$rc")
    if [[ "$rc" -ne 0 ]]; then
        any_fail=1
    fi
}

{
    echo "# Silex Sparse Parity Verification Suite"
    echo "# UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# Fixtures SHA-256:"
    sha256sum "${FIXTURE_DIR}/real_cpp_2560.bin" "${FIXTURE_DIR}/real_prose_2563.bin" "${FIXTURE_DIR}/real_python_2601.bin" | sed 's/^/#   /'
} | tee -a "$OUT_LOG"

run_case "2gpu_Q8_0_f32_router=0" "$OUT_LOG" \
    env SILEX_F32_ROUTER=0 ./build/test_m3_longctx --sparse-parity "$TRUNK_Q8" "$PLE_PATH" \
        --prompt-file "$P_CPP" --prompt-file "$P_PROSE" --prompt-file "$P_PY"

run_case "2gpu_Q8_0_f32_router=1" "$OUT_LOG" \
    env SILEX_F32_ROUTER=1 ./build/test_m3_longctx --sparse-parity "$TRUNK_Q8" "$PLE_PATH" \
        --prompt-file "$P_CPP" --prompt-file "$P_PROSE" --prompt-file "$P_PY"

run_case "2gpu_Q8_0_f32_router=0_f32_ar=1" "$OUT_LOG" \
    env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=1 ./build/test_m3_longctx --sparse-parity "$TRUNK_Q8" "$PLE_PATH" \
        --prompt-file "$P_CPP" --prompt-file "$P_PROSE" --prompt-file "$P_PY"

run_case "2gpu_UD-IQ4_XS_f32_router=0" "$OUT_LOG" \
    env SILEX_F32_ROUTER=0 ./build/test_m3_longctx --sparse-parity "$TRUNK_IQ4" "$PLE_PATH" \
        --prompt-file "$P_CPP" --prompt-file "$P_PROSE" --prompt-file "$P_PY"

run_case "2gpu_UD-IQ4_XS_f32_router=1" "$OUT_LOG" \
    env SILEX_F32_ROUTER=1 ./build/test_m3_longctx --sparse-parity "$TRUNK_IQ4" "$PLE_PATH" \
        --prompt-file "$P_CPP" --prompt-file "$P_PROSE" --prompt-file "$P_PY"

run_case "1gpu_UD-IQ4_XS_f32_router=0" "$OUT_LOG" \
    env SILEX_F32_ROUTER=0 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_IQ4" --ple "$PLE_PATH" \
        --sparse-parity --sp-prompt "$P_CPP" --sp-prompt "$P_PROSE" --sp-prompt "$P_PY"

run_case "1gpu_UD-IQ4_XS_f32_router=1" "$OUT_LOG" \
    env SILEX_F32_ROUTER=1 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_IQ4" --ple "$PLE_PATH" \
        --sparse-parity --sp-prompt "$P_CPP" --sp-prompt "$P_PROSE" --sp-prompt "$P_PY"

if [[ -d "$TRUNK_NVFP4" ]]; then
    run_case "2gpu_NVFP4_f32_router=0" "$OUT_LOG" \
        env SILEX_F32_ROUTER=0 ./build/test_m3_longctx --sparse-parity "$TRUNK_NVFP4" "$PLE_PATH" \
            --prompt-file "$P_CPP" --prompt-file "$P_PROSE" --prompt-file "$P_PY"
    run_case "1gpu_NVFP4_f32_router=0" "$OUT_LOG" \
        env SILEX_F32_ROUTER=0 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_NVFP4" --ple "$PLE_PATH" \
            --sparse-parity --sp-prompt "$P_CPP" --sp-prompt "$P_PROSE" --sp-prompt "$P_PY"
fi

{
    echo ""
    echo "========================================================================"
    echo "SPARSE PARITY SUMMARY"
    echo "========================================================================"
    for idx in "${!NAMES[@]}"; do
        st="PASS"
        if [[ "${CODES[$idx]}" -ne 0 ]]; then st="FAIL"; fi
        printf "  %-30s : %s (exit=%s)\n" "${NAMES[$idx]}" "$st" "${CODES[$idx]}"
    done
    echo "========================================================================"
} | tee -a "$OUT_LOG"

# Layer-by-layer first-divergence bisect (default router & F32 router)
{
    echo "# Silex Layer-by-Layer First-Divergence Bisect"
    echo "# UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# Prompt: ${P_PY}"
} | tee -a "$BISECT_LOG"

bisect_fail=0
run_bisect() {
    local name="$1"
    shift
    {
        echo ""
        echo "########################################################################"
        echo "# BISECT: ${name}"
        echo "########################################################################"
    } | tee -a "$BISECT_LOG"
    "$@" 2>&1 | tee -a "$BISECT_LOG"
    local rc="${PIPESTATUS[0]}"
    echo "[EXIT=${rc}] ${name}" | tee -a "$BISECT_LOG"
    if [[ "$rc" -ne 0 ]]; then bisect_fail=1; fi
}

run_bisect "2gpu_Q8_0_f32_router=0_f32_ar=0" \
    env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --bisect-layers "$TRUNK_Q8" "$PLE_PATH" --prompt-file "$P_PY"
run_bisect "2gpu_Q8_0_f32_router=0_f32_ar=1_COUNTERFACTUAL" \
    env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=1 ./build/test_m3_longctx --bisect-layers "$TRUNK_Q8" "$PLE_PATH" --prompt-file "$P_PY"
run_bisect "2gpu_Q8_0_f32_router=1_f32_ar=0" \
    env SILEX_F32_ROUTER=1 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --bisect-layers "$TRUNK_Q8" "$PLE_PATH" --prompt-file "$P_PY"
run_bisect "2gpu_Q8_0_f32_router=1_f32_ar=1_COUNTERFACTUAL" \
    env SILEX_F32_ROUTER=1 SILEX_F32_ALLREDUCE=1 ./build/test_m3_longctx --bisect-layers "$TRUNK_Q8" "$PLE_PATH" --prompt-file "$P_PY"
run_bisect "1gpu_UD-IQ4_XS_f32_router=0" \
    env SILEX_F32_ROUTER=0 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_IQ4" --ple "$PLE_PATH" --bisect-layers --sp-prompt "$P_PY"
run_bisect "1gpu_UD-IQ4_XS_f32_router=1" \
    env SILEX_F32_ROUTER=1 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_IQ4" --ple "$PLE_PATH" --bisect-layers --sp-prompt "$P_PY"

if [[ "$any_fail" -ne 0 || "$bisect_fail" -ne 0 ]]; then
    exit 1
fi
exit 0
