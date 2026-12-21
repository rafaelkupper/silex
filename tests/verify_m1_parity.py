#!/usr/bin/env python3
"""Run 48 teacher-forced top-20 logprob checkpoints + 10 greedy rollouts through test_m1_parity
and compare directly against reference sim-llamacpp-q8-nospec.sim.json (exact Top-1, KL, JS, greedy match)."""

import datetime
import difflib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from tokenizer_loader import load_qwen4_tokenizer

# Exact passages & prompts from token_similarity_probe.py (matching sim-llamacpp-q8-nospec.sim.json)
PASSAGES = {
    "code": (
        "from collections import OrderedDict\n"
        "import threading\n"
        "import time\n\n"
        "class TTLCache:\n"
        "    def __init__(self, maxsize: int = 256, default_ttl: float = 60.0):\n"
        "        self._maxsize = maxsize\n"
        "        self._default_ttl = default_ttl\n"
        "        self._lock = threading.RLock()\n"
        "        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n"
        "    def get(self, key: str):\n"
        "        now = time.monotonic()\n"
        "        with self._lock:\n"
        "            item = self._store.get(key)\n"
        "            if item is None:\n"
        "                return None\n"
        "            value, expires_at = item\n"
        "            if now >= expires_at:\n"
        "                del self._store[key]\n"
        "                return None\n"
        "            self._store.move_to_end(key)\n"
        "            return value\n"
    ),
    "math": (
        "Problem: A dual-GPU workstation has two 24 GB graphics cards. "
        "GPU 0 has 1.5 GB occupied by background containers and GPU 1 has 0.8 GB occupied. "
        "A quantized mixture-of-experts model needs 21.4 GB of weights plus 12 KB per token of KV cache.\n"
        "Solution:\n"
        "1. Free VRAM on GPU 0 is 24.0 - 1.5 = 22.5 GB.\n"
        "2. Free VRAM on GPU 1 is 24.0 - 0.8 = 23.2 GB.\n"
        "3. Total available VRAM across both cards is 22.5 + 23.2 = 45.7 GB.\n"
        "4. After loading 21.4 GB of model weights, 45.7 - 21.4 = 24.3 GB remains for KV cache and activations.\n"
        "5. At 12 KB per token, 24.3 GB supports well over 262,144 context tokens without spilling to host RAM.\n"
    ),
    "prose": (
        "Hybrid sequence models combine linear recurrent layers such as Gated DeltaNet with periodic "
        "full or block-sparse attention layers to decouple memory bandwidth from context length. "
        "During autoregressive decoding, standard transformers must stream the entire key-value cache "
        "for every layer on every generated token, making memory bandwidth the primary bottleneck. "
        "By replacing three-quarters of attention layers with constant-state delta-rule recurrences "
        "and restricting the remaining attention layers to sparse top-k blocks, total KV traffic drops "
        "by more than an order of magnitude while preserving needle-in-a-haystack retrieval accuracy.\n"
    ),
    "json": (  # Fixed hardware-neutral benchmark fixture
        '{\n'
        '  "cluster": "dual-3090-workstation",\n'
        '  "gpus": [\n'
        '    {"index": 0, "model": "RTX 3090 GPU-0", "vram_gb": 24, "power_limit_w": 300, "pcie": "3.0 x8"},\n'
        '    {"index": 1, "model": "RTX 3090 GPU-1", "vram_gb": 24, "power_limit_w": 260, "pcie": "3.0 x16"}\n'
        '  ],\n'
        '  "architecture": {\n'
        '    "model": "Qwen4-35B-A3B",\n'
        '    "layers": 40,\n'
        '    "gdn_layers": 30,\n'
        '    "qsa_layers": 10,\n'
        '    "experts_total": 256,\n'
        '    "experts_active": 8\n'
        '  }\n'
        '}\n'
    ),
}

GREEDY_PROMPTS = [
    ("code_bsearch", "Fix the bug in this Python binary search and return ONLY a Python code block:\n```python\ndef bsearch(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid\n        else: hi = mid\n    return -1\n```"),
    ("code_lru", "Write a concise Python class `TTLLRUCache(capacity=128)` with `get(key)` and `put(key, value, ttl=60.0)` using `OrderedDict` and `time.monotonic()`. Output ONLY a Python code block."),
    ("code_sql", "Write a single PostgreSQL query to find the top 3 customers by total order amount in the last 30 days from tables `customers(id, name)` and `orders(id, customer_id, amount, created_at)`. Output ONLY a SQL code block."),
    ("math_vram", "A cluster has 14 nodes: 3 nodes have 4 GPUs of 16 GB each, and the rest have 2 GPUs of 24 GB each. If 12% of total VRAM is reserved for KV cache, how many GB remain for weights? Show brief steps and end with `ANSWER: <number>`."),
    ("math_throughput", "An inference server processes 62,540 prompt tokens at 8,810 tok/s, then generates 256 tokens at 200 tok/s. What is the total request latency in seconds, rounded to 2 decimal places? Show steps and end with `ANSWER: <number>`."),
    ("logic_engines", "Alice, Bob, and Carol each use a different engine: Strata, SGLang, or llama.cpp. Alice does not use SGLang. Carol does not use Strata or llama.cpp. Bob does not use Strata. Reply with ONLY: `Alice=<engine>, Bob=<engine>, Carol=<engine>`."),
    ("json_schema", "Output ONLY valid minified JSON (no markdown) with keys: model='Qwen4-35B-A3B', layers=40, gdn_layers=30, qsa_layers=10, experts={total:256, active:8, shared:1}."),
    ("prose_hybrid", "In exactly 3 concise sentences, explain why hybrid Gated DeltaNet + sparse attention models achieve higher long-context throughput than pure dense transformers."),
    ("prose_spec", "In exactly 3 concise sentences, explain how speculative decoding preserves the target model's output distribution while reducing decode latency."),
    ("factual_cuda", "List the exact compute capability (SM version) of NVIDIA RTX 3090, RTX 4090, and H100 as three bullet points (`- GPU: SMxx`) with no extra text."),
]


def load_tok():
    mdir = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
    return load_qwen4_tokenizer(os.environ.get("SILEX_TOKENIZER", f"{mdir}/tokenizer.json"))


def build_checkpoints():
    cps = []
    for domain, text in PASSAGES.items():
        matches = list(re.finditer(r"\S+\s*", text))
        n = len(matches)
        indices = sorted(set(int(round(0.20 * n + i * (0.72 * n) / 11.0)) for i in range(12)))
        for idx_i, tok_idx in enumerate(indices[:12]):
            cut = matches[tok_idx].start()
            cps.append({"id": f"{domain}_{idx_i:02d}", "prefix": text[:cut]})
    return cps


def norm_probs(lp):
    m = max(lp.values())
    ex = {k: math.exp(v - m) for k, v in lp.items()}
    s = sum(ex.values())
    return {k: v / s for k, v in ex.items()}


def kl_div(p_lp, q_lp, eps=1e-6):
    p, q = norm_probs(p_lp), norm_probs(q_lp)
    vocab = set(p) | set(q)
    ps = {k: p.get(k, eps) for k in vocab}
    qs = {k: q.get(k, eps) for k in vocab}
    sp, sq = sum(ps.values()), sum(qs.values())
    ps = {k: v / sp for k, v in ps.items()}
    qs = {k: v / sq for k, v in qs.items()}
    return sum(ps[k] * math.log(ps[k] / qs[k]) for k in vocab)


def main():
    ref_paths = []
    out_json = None
    engine_mode = "2gpu"
    ingest_mode = "step_token"
    gpu_id = 1
    git_commit_arg = None
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--out-json" and i + 1 < len(args):
            out_json = args[i + 1]; i += 2
        elif a == "--engine" and i + 1 < len(args):
            engine_mode = args[i + 1]; i += 2
        elif a == "--ingest" and i + 1 < len(args):
            ingest_mode = args[i + 1]; i += 2
        elif a == "--gpu-id" and i + 1 < len(args):
            gpu_id = int(args[i + 1]); i += 2
        elif a == "--git-commit" and i + 1 < len(args):
            git_commit_arg = args[i + 1]; i += 2
        elif not a.startswith("--"):
            ref_paths.append(a); i += 1
        else:
            i += 1
    if not ref_paths:
        print("Usage: verify_m1_parity.py <ref1.sim.json> [ref2.sim.json ...] [--engine 2gpu|1gpu] [--ingest step_token|prefill] [--gpu-id 1] [--out-json out.json]", file=sys.stderr)
        sys.exit(2)
    refs = [json.load(open(p)) for p in ref_paths]
    tok, vmap = load_tok()

    IM_START = vmap["<|im_start|>"]
    IM_END = vmap["<|im_end|>"]
    THINK_OPEN = vmap["<think>"]
    THINK_CLOSE = vmap["</think>"]
    NL = tok.encode("\n")
    NL2 = tok.encode("\n\n")

    lines = []
    for cp in build_checkpoints():
        ids = tok.encode(cp["prefix"])
        lines.append(f"TF {cp['id']} {','.join(map(str, ids))}")

    SYS = [IM_START] + tok.encode("system\nReasoning effort is set to off.") + [IM_END] + NL

    for pid, prompt in GREEDY_PROMPTS:
        # Exact Qwen4 chat template (enable_thinking=False):
        # <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n
        # <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
        ids = (
            SYS
            + [IM_START] + tok.encode("user\n" + prompt) + [IM_END] + NL
            + [IM_START] + tok.encode("assistant\n") + [THINK_OPEN, THINK_CLOSE]
        )
        lines.append(f"GEN {pid} 160 {IM_END} {','.join(map(str, ids))}")

    mdir = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
    trunk_path = os.environ.get("SILEX_TRUNK", f"{mdir}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf")
    ple_path   = os.environ.get("SILEX_PLE", f"{mdir}/Qwen4-35B-A3B-PLE-Q8_0.gguf")
    if engine_mode == "1gpu":
        cmd = [
            "./build/test_m5_1gpu",
            "--gpu-id", str(gpu_id),
            "--trunk", trunk_path,
            "--ple", ple_path,
            "--stdin",
        ]
        if ingest_mode == "prefill":
            cmd.append("--ingest-prefill")
    else:
        cmd = [
            "./build/test_m1_parity",
            trunk_path,
            ple_path,
            "--stdin",
        ]
        if ingest_mode == "prefill":
            cmd.append("--ingest-prefill")
    p = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    if p.stderr:
        print("STDERR:", p.stderr, file=sys.stderr)

    our_tf = {}
    our_gen = {}
    gen_tps = []
    for line in p.stdout.splitlines():
        if line.startswith("[silex"):
            print(line)
        elif line.startswith("TF "):
            parts = line.split()
            cid = parts[1]
            top_lp = {}
            top1 = None
            for kv in parts[2:]:
                tid_s, lp_s = kv.split(":")
                s_tok = tok.decode([int(tid_s)])
                if top1 is None:
                    top1 = s_tok
                top_lp[s_tok] = float(lp_s)
            our_tf[cid] = (top1, top_lp)
        elif line.startswith("GEN "):
            parts = line.split(None, 3)
            pid = parts[1]
            tps = float(parts[2])
            gids = [int(x) for x in parts[3].split(",") if x] if len(parts) > 3 else []
            our_gen[pid] = tok.decode(gids).strip()
            gen_tps.append(tps)

    git_commit = git_commit_arg or os.environ.get("GIT_COMMIT", "unknown")
    git_dirty = None
    if git_commit == "unknown":
        try:
            git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            pass
    try:
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
    except Exception:
        pass
    tuning_allowlist = {
        "SILEX_ADAPTIVE_K", "SILEX_ALLOW_UNVERIFIED_VRAM", "SILEX_AR_MODE",
        "SILEX_BLOCK_VERIFY", "SILEX_DENSE_Q41", "SILEX_DF2_AR_MODE",
        "SILEX_DF2_LM_Q41", "SILEX_DF2_Q41", "SILEX_DF2_QSCALE",
        "SILEX_DF2_U3_LM", "SILEX_DF2_VOCAB", "SILEX_DR_MS", "SILEX_EP_G1_WT",
        "SILEX_EP_RESERVE_GB", "SILEX_EP_SHARED", "SILEX_F32_ALLREDUCE",
        "SILEX_F32_ROUTER", "SILEX_GAMMA", "SILEX_GLIMMER_NVFP4", "SILEX_MINK",
        "SILEX_MOE_HW16", "SILEX_NO_Q6K", "SILEX_OPTK", "SILEX_Q6K_HC",
        "SILEX_STOCH_TREE", "SILEX_STOCH_TREE_BRANCH", "SILEX_STOCH_TREE_T",
        "SILEX_SUF_MIN", "SILEX_TH3", "SILEX_TH5", "SILEX_TREE_MAX_T",
        "SILEX_TREE_SPEC", "SILEX_VR_MS", "SILEX_VRAM_GUARD",
    }
    report = {
        "_meta": {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "engine": engine_mode,
            "ingest": ingest_mode,
            "gpu_id": gpu_id if engine_mode == "1gpu" else "0,1",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "silex_env": {k: v for k, v in sorted(os.environ.items()) if k in tuning_allowlist},
        },
        "trunk": os.path.basename(trunk_path),
        "mean_raw_t1_tok_s": round(sum(gen_tps) / len(gen_tps), 2) if gen_tps else 0.0,
        "raw_t1_per_prompt": [round(x, 2) for x in gen_tps],
        "comparisons": {},
    }

    for ref in refs:
        # Compare Part A (48 teacher-forced checkpoints)
        ref_tf = {x["id"]: x for x in ref["teacher_forced"]}
        hits = 0
        kls = []
        mismatches = []
        for cid, r in ref_tf.items():
            if cid not in our_tf:
                continue
            ctop1, clp = our_tf[cid]
            rtop1, rlp = r["top1_token"], r["top_logprobs"]
            if ctop1 == rtop1:
                hits += 1
            else:
                mismatches.append((cid, rtop1, ctop1, rlp.get(rtop1), clp.get(ctop1)))
            kls.append(kl_div(rlp, clp))

        mean_kl = sum(kls) / len(kls)
        med_kl = sorted(kls)[len(kls) // 2]
        max_kl = max(kls)
        print(f"\n=== M1 PARITY vs {ref['arm']} (48 Teacher-Forced Checkpoints) ===")
        print(f"Top-1 Agreement: {hits}/{len(kls)} ({100.0*hits/len(kls):.2f}%)")
        print(f"Mean KL:         {mean_kl:.6f}  |  Median KL: {med_kl:.6f}  |  Max KL: {max_kl:.6f}")
        if mismatches:
            print("Mismatches:", mismatches[:5])

        # Compare Part B (10 greedy rollouts)
        ref_ro = {x["id"]: x["text"].strip() for x in ref["rollouts"]}
        exact = 0
        sims = []
        per_prompt = {}
        print(f"\n=== M1 GREEDY ROLLOUTS vs {ref['arm']} (10 Prompts) ===")
        for pid, rtxt in ref_ro.items():
            ctxt = our_gen.get(pid, "")
            is_ex = (rtxt == ctxt)
            exact += int(is_ex)
            sim = difflib.SequenceMatcher(None, rtxt, ctxt).ratio()
            sims.append(sim)
            per_prompt[pid] = {"exact": is_ex, "char_sim": round(sim, 4)}
            print(f"  {pid:16s}: exact={str(is_ex):5s}  char_sim={sim:.4f}")
        mean_sim = sum(sims) / len(sims)
        print(f"Exact Match:     {exact}/{len(sims)}  |  Mean Char Sim: {mean_sim:.4f}")
        report["comparisons"][ref["arm"]] = {
            "top1_hits": hits,
            "top1_total": len(kls),
            "top1_pct": round(100.0 * hits / len(kls), 2),
            "mean_kl": round(mean_kl, 6),
            "median_kl": round(med_kl, 6),
            "max_kl": round(max_kl, 6),
            "greedy_exact": exact,
            "greedy_total": len(sims),
            "mean_char_sim": round(mean_sim, 4),
            "per_prompt": per_prompt,
        }

    print(f"\nMean Raw T=1:    {report['mean_raw_t1_tok_s']:.2f} tok/s (across {len(gen_tps)} rollouts)")
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved raw fidelity report -> {out_json}")


if __name__ == "__main__":
    main()
