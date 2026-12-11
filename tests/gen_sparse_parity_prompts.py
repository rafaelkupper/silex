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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mdir = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
    ap.add_argument("--tokenizer", default=os.environ.get("SILEX_TOKENIZER", f"{mdir}/tokenizer.json"))
    ap.add_argument("--out-dir", default="/tmp/silex_sp_prompts")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, _ = load_qwen4_tokenizer(args.tokenizer)
    suffix = tok.encode("\n\nGive a concise technical summary.<|im_end|>\n<|im_start|>assistant\n<think>\n")

    for name, target_len, header, rel_files in PROMPT_SPECS:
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
