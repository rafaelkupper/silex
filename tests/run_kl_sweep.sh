#!/usr/bin/env bash
# 20-prompt long-context (2.5K-2.7K tokens, sparse QSA active) cross-ingest
# anchor KL & flip-rate sweep comparing chunked prefill vs 1-token ingest
# across both Q8_0 (default) and F32 routers (plus 2-GPU Q8_0 F32 AllReduce).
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
    OUT_LOG="${SILEX_KL_LOG:-benchmarks/longctx_kl_sweep.txt}"
else
    OUT_LOG="${SILEX_KL_LOG:-build/longctx_kl_sweep.txt}"
fi
FIXTURE_DIR="${SILEX_FIXTURE_DIR:-tests/fixtures}"

declare -a ARGS_2GPU=()
declare -a ARGS_1GPU=()
for f in $(LC_ALL=C ls "${FIXTURE_DIR}"/kl_*.bin "${FIXTURE_DIR}"/real_*.bin); do
    base="$(basename "$f" .bin)"
    ARGS_2GPU+=(--prompt-file "${base}:${f}")
    ARGS_1GPU+=(--sp-prompt "${base}:${f}")
done

mkdir -p "$(dirname "$OUT_LOG")"
: > "$OUT_LOG"

{
    echo "# Silex 20-Prompt Long-Context Cross-Ingest Anchor KL Sweep (2.5K-2.7K tok)"
    echo "# UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# Prompts: $((${#ARGS_2GPU[@]} / 2))"
} | tee -a "$OUT_LOG"

any_fail=0
run_sweep() {
    local name="$1"
    shift
    {
        echo ""
        echo "########################################################################"
        echo "# SWEEP: ${name}"
        echo "########################################################################"
    } | tee -a "$OUT_LOG"
    "$@" 2>&1 | tee -a "$OUT_LOG"
    local rc="${PIPESTATUS[0]}"
    echo "[EXIT=${rc}] ${name}" | tee -a "$OUT_LOG"
    if [[ "$rc" -ne 0 ]]; then any_fail=1; fi
}

run_sweep "2gpu_Q8_0_f32_router=0_f32_ar=0" \
    env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --kl-sweep "$TRUNK_Q8" "$PLE_PATH" "${ARGS_2GPU[@]}"
run_sweep "2gpu_Q8_0_f32_router=1_f32_ar=0" \
    env SILEX_F32_ROUTER=1 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --kl-sweep "$TRUNK_Q8" "$PLE_PATH" "${ARGS_2GPU[@]}"
run_sweep "2gpu_Q8_0_f32_router=0_f32_ar=1" \
    env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=1 ./build/test_m3_longctx --kl-sweep "$TRUNK_Q8" "$PLE_PATH" "${ARGS_2GPU[@]}"
run_sweep "2gpu_UD-IQ4_XS_f32_router=0" \
    env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --kl-sweep "$TRUNK_IQ4" "$PLE_PATH" "${ARGS_2GPU[@]}"
run_sweep "2gpu_UD-IQ4_XS_f32_router=1" \
    env SILEX_F32_ROUTER=1 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --kl-sweep "$TRUNK_IQ4" "$PLE_PATH" "${ARGS_2GPU[@]}"
run_sweep "1gpu_UD-IQ4_XS_f32_router=0" \
    env SILEX_F32_ROUTER=0 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_IQ4" --ple "$PLE_PATH" --kl-sweep "${ARGS_1GPU[@]}"
run_sweep "1gpu_UD-IQ4_XS_f32_router=1" \
    env SILEX_F32_ROUTER=1 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_IQ4" --ple "$PLE_PATH" --kl-sweep "${ARGS_1GPU[@]}"

if [[ -d "$TRUNK_NVFP4" ]]; then
    run_sweep "2gpu_NVFP4_f32_router=0" \
        env SILEX_F32_ROUTER=0 SILEX_F32_ALLREDUCE=0 ./build/test_m3_longctx --kl-sweep "$TRUNK_NVFP4" "$PLE_PATH" "${ARGS_2GPU[@]}"
    run_sweep "1gpu_NVFP4_f32_router=0" \
        env SILEX_F32_ROUTER=0 ./build/test_m5_1gpu --gpu-id "$GPU1_ID" --trunk "$TRUNK_NVFP4" --ple "$PLE_PATH" --kl-sweep "${ARGS_1GPU[@]}"
fi

exit "$any_fail"
