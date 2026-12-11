#!/usr/bin/env python3
"""Milestone 3 Gate: 256K Paged int8 KV + QSA Lightning Indexer + Tensor-Core Chunked Prefill.
Tests:
  1. 64K Needle-in-a-Haystack (3/3: 10% beginning, 50% middle, 90% end)
  2. 256K (~245K) Needle-in-a-Haystack (3/3: 10% beginning, 50% middle, 90% end)
Reports prefill tok/s, decode tok/s at 64K & 256K, clean free VRAM, and exact passkey recall!
"""
import datetime
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from tokenizer_loader import load_qwen4_tokenizer

MODELS_DIR = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
TOKENIZER_PATH = os.environ.get("SILEX_TOKENIZER", f"{MODELS_DIR}/tokenizer.json")
TRUNK_PATH = os.environ.get("SILEX_TRUNK", f"{MODELS_DIR}/qwen4-35b-a3b-Q8_0-trunk40.gguf")
PLE_PATH = os.environ.get("SILEX_PLE", f"{MODELS_DIR}/Qwen4-35B-A3B-PLE-Q8_0.gguf")
DFLASH2_PATH = os.environ.get("SILEX_DFLASH2", f"{MODELS_DIR}/dflash2-qwen4-35b-a3b-q8.pack")

tok, vmap = load_qwen4_tokenizer(TOKENIZER_PATH)
IM_START = vmap["<|im_start|>"]
IM_END   = vmap["<|im_end|>"]
THINK_O  = vmap["<think>"]
THINK_C  = vmap["</think>"]
NL       = tok.encode("\n")
SYS      = [IM_START] + tok.encode("system\nReasoning effort is set to off.") + [IM_END] + NL

# Realistic non-degenerate technical filler paragraphs (varied sentences so GDN/QSA don't collapse)
PARAS = [
    "In distributed storage clusters, write amplification occurs when small random updates trigger full-block erasures and background compaction across flash translation layers. Engineers monitor tail latency percentiles alongside queue depths to prevent cascading backpressure.",
    "Modern GPU memory hierarchies pair wide high-bandwidth external DRAM buses with multi-megabyte on-chip L2 caches and per-SM shared memory banks. Achieving peak throughput requires aligning vector loads to 128-byte cache lines and avoiding shared-memory bank conflicts.",
    "During thermal validation of dual-slot workstations, chassis airflow impedance and fan curves determine steady-state junction temperatures under sustained multi-hundred-watt compute loads. Continuous telemetry helps detect throttling before latency degrades.",
    "Compiler register allocation balances instruction-level parallelism against warp occupancy on streaming multiprocessors. Excessive local register arrays spill into L1-backed local memory and can halve effective memory bandwidth on bandwidth-bound kernels.",
    "High-frequency network fabrics rely on lock-free ring buffers and release-acquire memory ordering to exchange completion flags across PCIe root complexes without involving operating-system interrupts or kernel-mode context switches.",
    "Observability pipelines aggregate structured JSON logs, distributed traces, and histogram metrics across microservices. Deterministic sampling and bounded ring buffers ensure diagnostic instrumentation stays within strict CPU and memory budgets.",
    "Numerical parity testing across hardware backends requires distinguishing true algorithmic bugs from floating-point associativity differences caused by parallel reductions, fused multiply-add instructions, and mixed-precision quantization scales.",
    "Sparse attention indexers compress historical key states into fixed-size pools so query tokens can score hundreds of thousands of context positions in microseconds and fetch only the highest-relevance memory blocks for full softmax evaluation.",
]
PARA_TOKS = [tok.encode(f"Log entry {i}: {p}\n") for i, p in enumerate(PARAS)]

def make_needle_prompt(target_tokens: int, depth_frac: float, passkey: str):
    head = SYS + [IM_START] + tok.encode(
        "user\nYou will read a long technical log containing one secret verification passkey. "
        "Find and return ONLY the exact 6-digit passkey.\n\n"
    )
    needle = tok.encode(f"\n[CRITICAL ARCHIVE RECORD] The secret verification passkey is {passkey}. Remember {passkey} exactly.\n\n")
    tail = tok.encode(
        "\nEnd of log. What is the exact 6-digit secret verification passkey mentioned in the log? "
        "Reply with just the 6-digit number."
    ) + [IM_END] + NL + [IM_START] + tok.encode("assistant\n") + [THINK_O, THINK_C]

    budget = target_tokens - len(head) - len(needle) - len(tail)
    before_budget = int(budget * depth_frac)

    ids = list(head)
    idx = 0
    while len(ids) - len(head) < before_budget:
        ids.extend(PARA_TOKS[idx % len(PARA_TOKS)])
        idx += 1
    ids.extend(needle)
    while len(ids) + len(tail) < target_tokens:
        ids.extend(PARA_TOKS[idx % len(PARA_TOKS)])
        idx += 1
    ids.extend(tail)
    return ids

os.makedirs("build/m3_prompts", exist_ok=True)
CASES = [
    ("64k_10pct",   64000,  0.10, "482917"),
    ("64k_50pct",   64000,  0.50, "739104"),
    ("64k_90pct",   64000,  0.90, "615283"),
    ("128k_10pct", 128000,  0.10, "841392"),
    ("128k_50pct", 128000,  0.50, "275648"),
    ("128k_90pct", 128000,  0.90, "693105"),
    ("256k_10pct", 245000,  0.10, "904721"),
    ("256k_50pct", 245000,  0.50, "318659"),
    ("256k_90pct", 245000,  0.90, "527490"),
]

# Optional subset filter from argv (e.g. "64k", "128k", "256k", or "all")
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
if mode == "64k":
    CASES = [c for c in CASES if c[0].startswith("64k")]
    max_seq = 65536
elif mode == "128k":
    CASES = [c for c in CASES if c[0].startswith("128k")]
    max_seq = 131072
elif mode == "256k":
    CASES = [c for c in CASES if c[0].startswith("256k")]
    max_seq = 262144
else:
    max_seq = 262144

git_commit = "unknown"
git_dirty = "1"
try:
    git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    git_dirty = "1" if subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip() else "0"
except Exception:
    pass
print(f"# Silex Needle-in-a-Haystack Verification | git_commit={git_commit} | git_dirty={git_dirty} | utc={datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}", flush=True)
print(f"# trunk={os.path.basename(TRUNK_PATH)} | mode={mode} | max_seq={max_seq}", flush=True)

stdin_lines = []
expected = {}
for cid, ntok, frac, key in CASES:
    ids = make_needle_prompt(ntok, frac, key)
    fpath = f"build/m3_prompts/{cid}.bin"
    with open(fpath, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    stdin_lines.append(f"RUN {cid} 32 {IM_END} {fpath}")
    expected[cid] = key

cmd = [
    "./build/test_m3_longctx",
    TRUNK_PATH,
    PLE_PATH,
    DFLASH2_PATH,
    str(max_seq),
    "--stdin",
]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
proc.stdin.write("\n".join(stdin_lines) + "\n")
proc.stdin.close()

passed_64, total_64 = 0, 0
passed_128, total_128 = 0, 0
passed_256, total_256 = 0, 0
for line in proc.stdout:
    line = line.rstrip("\n")
    if line.startswith("NEEDLE "):
        cid = line.split()[1]
        ids_str = line.split("IDS:")[-1].strip()
        gen_ids = [int(x) for x in ids_str.split(",") if x]
        text = tok.decode(gen_ids).strip()
        ok = expected[cid] in text
        if cid.startswith("64k"):
            total_64 += 1; passed_64 += int(ok)
        elif cid.startswith("128k"):
            total_128 += 1; passed_128 += int(ok)
        else:
            total_256 += 1; passed_256 += int(ok)
        prefix = line.split("| IDS:")[0]
        print(f"{prefix}| expect={expected[cid]} got={text!r} -> {'PASS' if ok else 'FAIL'}", flush=True)
    else:
        print(line, flush=True)

stderr_out = proc.stderr.read()
rc = proc.wait()
if stderr_out:
    print("STDERR:", stderr_out, file=sys.stderr)
print(f"\nSUMMARY: 64K={passed_64}/{total_64} | 128K={passed_128}/{total_128} | 256K={passed_256}/{total_256}", flush=True)
sys.exit(0 if (rc == 0 and passed_64 == total_64 and passed_128 == total_128 and passed_256 == total_256) else 1)
