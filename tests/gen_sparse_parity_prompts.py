#!/usr/bin/env python3
"""Generate deterministic Qwen4-tokenized prompt fixtures for Silex sparse-parity tests.

Frozen prompt fixtures are committed under tests/fixtures/ (real_cpp_2560.bin,
real_prose_2563.bin, real_python_2601.bin) so edits to README.md or source files
never silently change the parity prompts. Use this script only to regenerate or
verify fixtures from a specific commit.

Usage:
    python3 tests/gen_sparse_parity_prompts.py --tokenizer /path/to/tokenizer.json --out-dir /tmp/silex_sp
"""
import argparse
import array
import hashlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))
from tokenizer_loader import load_qwen4_tokenizer  # noqa: E402


PROMPT_SPECS = [
    (
        "real_cpp_2560",
        2560,
        "Review this C++ speculative decoding engine code:",
        ["src/spec_driver.hpp", "src/sampler.hpp", "src/spec_policy.hpp"],
    ),
    (
        "real_prose_2563",
        2563,
        "Summarize this inference engine documentation and benchmark configuration:",
        ["README.md", "configs/llama-swap.example.yaml", "tests/bench_shootout.py"],
    ),
    (
        "real_python_2601",
        2601,
        "Audit the concurrency and HTTP streaming in this Python server:",
        ["server/server.py", "tests/test_server_unit.py"],
    ),
]

# 17 additional diverse 2.5K+ prompts (for a 20-prompt long-context anchor-KL sweep)
SWEEP_EXTRA_SPECS = [
    ("kl_01_pcie_2512",      2512, "Audit this lock-free PCIe doorbell AllReduce implementation:", ["src/comm_pcie.cuh", "tests/bench_pcie_allreduce.cu"]),
    ("kl_02_kvcache_2527",   2527, "Inspect the paged int8 KV cache and sparse indexer kernels:", ["src/kv_cache.cuh"]),
    ("kl_03_quantsoa_2541",  2541, "Review these SM86 packed IQ4_XS and Q4_K CUDA kernels:", ["src/quant_soa.cuh"]),
    ("kl_04_tc_gemm_2555",   2555, "Explain the PTX mma.m16n8k32 INT8 Tensor-Core GEMM layout:", ["src/kernels_tc.cuh", "src/kernels_q8.cuh"]),
    ("kl_05_ragged_2573",    2573, "Check bounds and memory coalescing in these ragged kernels:", ["src/kernels_ragged.cuh", "src/kernels_layers.cuh"]),
    ("kl_06_dflash2_2588",   2588, "Summarize the DFlash2 speculative drafter forward pass:", ["src/dflash2.cu"]),
    ("kl_07_loop_2604",      2604, "Review the Looped T=2 adapter weight loading and LoRA application:", ["src/loop_adapter.cu", "src/model_common.hpp"]),
    ("kl_08_arena_2619",     2619, "Audit VRAM quarantine and weight arena allocation logic:", ["src/model_arena.cuh", "src/model.cu"]),
    ("kl_09_sched_2633",     2633, "Check KV page reservation and anti-starvation scheduling:", ["src/daemon_common.hpp"]),
    ("kl_10_gguf_2647",      2647, "Verify GGUF parsing and host dequantization safety checks:", ["src/gguf.cpp", "src/quant_host.hpp"]),
    ("kl_11_eng2gpu_2661",   2661, "Analyze 2-GPU CUDA Graph capture and batch dispatch:", ["src/engine.cu"]),
    ("kl_12_eng1gpu_2675",   2675, "Compare 1-GPU engine execution and KV page management:", ["src/engine_1gpu.cu"]),
    ("kl_13_batch_2689",     2689, "Review the batched attention, GDN, and MoE kernel launches:", ["src/kernels_batch.cuh"]),
    ("kl_14_hosttest_2703",  2703, "Inspect the host C++20 unit tests and Monte Carlo sampler checks:", ["tests/test_host_unit.cpp"]),
    ("kl_15_gpuvfy_2717",    2717, "Review the GPU sampler and top-512 kernel verification tests:", ["tests/test_gpu_sampler_verify.cu"]),
    ("kl_16_pytests_2535",   2535, "Audit these Python benchmark and hardening test scripts:", ["tests/verify_gpu_hardening.py", "tests/verify_m1_parity.py", "tests/bench_aggregate.py"]),
    ("kl_17_json_2591",      2591, "Summarize the throughput and variance trends in this benchmark JSON:", ["benchmarks/dec10/2gpu_iq4_shootout.json", "benchmarks/dec10/2gpu_q8_shootout.json"]),
]

# Length-scaling fixtures (8K, 16K, 32K) built from tracked repo files (~120K+ tokens available)
LENGTH_SCAN_SPECS = [
    ("len_8192",  8192,  "Audit this CUDA inference engine implementation:", ["src/engine.cu", "src/kernels_batch.cuh", "src/kv_cache.cuh"]),
    ("len_16384", 16384, "Audit this CUDA inference engine implementation:", ["src/engine.cu", "src/kernels_batch.cuh", "src/kv_cache.cuh", "src/dflash2.cu"]),
    ("len_32768", 32768, "Audit this CUDA inference engine implementation:", ["src/engine.cu", "src/kernels_batch.cuh", "src/kv_cache.cuh", "src/dflash2.cu", "src/engine_1gpu.cu", "src/quant_soa.cuh"]),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mdir = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
    ap.add_argument("--tokenizer", default=os.environ.get("SILEX_TOKENIZER", f"{mdir}/tokenizer.json"))
    ap.add_argument("--out-dir", default="/tmp/silex_sp_prompts")
    ap.add_argument("--sweep-extra", action="store_true", help="Generate the 17 additional kl_*.bin fixtures (for 20-prompt KL sweep)")
    ap.add_argument("--length-scan", action="store_true", help="Generate 8K, 16K, 32K fixtures (len_*.bin) for length-scaling scan")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, _ = load_qwen4_tokenizer(args.tokenizer)
    suffix = tok.encode("\n\nGive a concise technical summary.<|im_end|>\n<|im_start|>assistant\n<think>\n")

    specs = LENGTH_SCAN_SPECS if args.length_scan else (SWEEP_EXTRA_SPECS if args.sweep_extra else PROMPT_SPECS)
    for name, target_len, header, rel_files in specs:
        body = "\n\n".join((REPO_ROOT / rf).read_text(encoding="utf-8") for rf in rel_files)
        text = f"<|im_start|>system\nYou are an expert systems engineer.<|im_end|>\n<|im_start|>user\n{header}\n\n{body}"
        ids = tok.encode(text)
        keep = target_len - len(suffix)
        if len(ids) < keep:
            raise RuntimeError(f"{name}: only {len(ids)} tokens from {rel_files}, need {keep}")
        final_ids = ids[:keep] + suffix
        assert len(final_ids) == target_len
        arr = array.array("i", final_ids)
        out_path = out_dir / f"{name}.bin"
        raw = arr.tobytes()
        out_path.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()[:16]
        print(f"{name}: len={len(final_ids)} sha256={sha} path={out_path}")


if __name__ == "__main__":
    main()
