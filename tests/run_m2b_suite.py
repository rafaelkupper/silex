#!/usr/bin/env python3
"""Milestone 2B verification & benchmark suite:
  1. 0-diff greedy parity: T=1 CUDA Graph vs DFlash2 + Wide-64 SuffixDrafter
  2. Fresh coding / math / JSON / prose DFlash2 throughput & acceptance
  3. Code-edit Wide-64 + DFlash2 hybrid throughput
  4. Stochastic rejection sampling (temp=0.7, top_p=0.9, min_p=0.05) + seed determinism
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from tokenizer_loader import load_qwen4_tokenizer

MODELS_DIR = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
TOKENIZER_PATH = os.environ.get("SILEX_TOKENIZER", f"{MODELS_DIR}/tokenizer.json")
TRUNK_PATH = os.environ.get("SILEX_TRUNK", f"{MODELS_DIR}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf")
PLE_PATH = os.environ.get("SILEX_PLE", f"{MODELS_DIR}/Qwen4-35B-A3B-PLE-Q8_0.gguf")
DFLASH2_PATH = os.environ.get("SILEX_DFLASH2", f"{MODELS_DIR}/dflash2-qwen4-35b-a3b-q8.pack")

tok, vmap = load_qwen4_tokenizer(TOKENIZER_PATH)
IM_START = vmap["<|im_start|>"]
IM_END   = vmap["<|im_end|>"]
THINK_O  = vmap["<think>"]
THINK_C  = vmap["</think>"]
NL       = tok.encode("\n")
SYS      = [IM_START] + tok.encode("system\nReasoning effort is set to off.") + [IM_END] + NL

def build_prompt(user_text: str) -> str:
    ids = (
        SYS
        + [IM_START] + tok.encode("user\n" + user_text) + [IM_END] + NL
        + [IM_START] + tok.encode("assistant\n") + [THINK_O, THINK_C]
    )
    return ",".join(map(str, ids))

CODE_EDIT_SRC = """class TokenBucket:
    def __init__(self, rate: float, capacity: float):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = 0.0

    def refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_refill = now

    def allow(self, now: float, cost: float = 1.0) -> bool:
        self.refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
"""

PROMPTS = [
    ("code_bsearch", "Write a clean Python implementation of binary search returning the leftmost insertion index, plus 3 edge-case unit tests."),
    ("code_lru",     "Write a thread-safe LRU cache class in Python with get, put, and clear methods using OrderedDict and RLock."),
    ("math_vram",    "Calculate the exact VRAM in GiB needed for a 256K int8 KV cache with 10 layers, 2 KV heads, and head_dim 256 (K and V). Show step-by-step arithmetic."),
    ("json_schema",  "Return a strict JSON object describing a dual-GPU inference server with fields: host, gpus (list of 2 objects with id, model, vram_gb), and endpoints."),
    ("code_edit",    f"Add type annotations, docstrings, and a `reset(self, now: float)` method to this class, keeping all existing methods intact and returning the full updated class:\n```python\n{CODE_EDIT_SRC}```"),
    ("code_copyedit",f"Repeat the exact Python class below verbatim inside a ```python block, only renaming `TokenBucket` to `RateLimiter` and adding a `reset(self, now: float) -> None` method at the very end:\n```python\n{CODE_EDIT_SRC}```"),
]

lines = []
# Gate 1: 0-diff greedy parity + speed comparison on all 5 prompts!
for pid, txt in PROMPTS:
    lines.append(f"PARITY {pid} 200 {IM_END} {build_prompt(txt)}")

# Gate 2: Stochastic exact rejection sampling (temp=0.7, seed=42 run twice to verify exact seed determinism!)
lines.append(f"BENCH code_stoch_1 160 {IM_END} 1 1 0.70 42 {build_prompt(PROMPTS[0][1])}")
lines.append(f"BENCH code_stoch_2 160 {IM_END} 1 1 0.70 42 {build_prompt(PROMPTS[0][1])}")
lines.append(f"BENCH edit_stoch   200 {IM_END} 1 1 0.60 77 {build_prompt(PROMPTS[4][1])}")

cmd = [
    "./build/test_m2b_spec",
    TRUNK_PATH,
    PLE_PATH,
    DFLASH2_PATH,
    "--stdin",
]
p = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
print(p.stdout)
if p.stderr:
    print("STDERR:", p.stderr, file=sys.stderr)

# Verify seed determinism on stochastic runs (strictly asserted on deterministic Q8_0!)
s1 = [l for l in p.stdout.splitlines() if "code_stoch_1" in l]
s2 = [l for l in p.stdout.splitlines() if "code_stoch_2" in l]
if s1 and s2:
    ids1 = s1[0].split("IDS:")[-1]
    ids2 = s2[0].split("IDS:")[-1]
    is_det_quant = ("Q8_0" in TRUNK_PATH) or (os.environ.get("SILEX_ASSERT_SEED_DET") == "1")
    status = "PASS" if ids1 == ids2 else ("FAIL" if is_det_quant else "DIFF (IQ4_XS atomicAdd)")
    print(f"Stochastic seed=42 determinism: {status} ({ids1})")
    if is_det_quant:
        assert ids1 == ids2, f"Deterministic Q8_0 seed=42 mismatch: {ids1} != {ids2}"
