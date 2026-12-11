#!/usr/bin/env python3
"""Long-context (2.6K & 8K) external reference triangle:
Compares Silex prefill and Silex step_token against an independent inference
engine (Strata Q8_0 and Strata UD-IQ4_XS) on the exact same GGUF weights and
frozen prompt fixtures, alongside the independent-engine quant floor
(Strata UD-IQ4_XS vs Strata Q8_0).

Usage:
    python3 tests/verify_longctx_reference.py \
        --strata-url http://127.0.0.1:18020 \
        --git-commit <sha> \
        --out-json benchmarks/longctx_ref_triangle.json
"""
import argparse
import array
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))
from tokenizer_loader import load_qwen4_tokenizer  # noqa: E402


DEFAULT_FIXTURES = [
    ("real_cpp_2560",    "tests/fixtures/real_cpp_2560.bin"),
    ("real_prose_2563",  "tests/fixtures/real_prose_2563.bin"),
    ("real_python_2601", "tests/fixtures/real_python_2601.bin"),
    ("kl_01_pcie_2512",  "tests/fixtures/kl_01_pcie_2512.bin"),
    ("kl_02_kvcache_2527", "tests/fixtures/kl_02_kvcache_2527.bin"),
    ("len_8192",         "tests/fixtures/len_8192.bin"),
]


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


def query_strata_top20(base_url: str, model: str, prompt_text: str, timeout: int = 300):
    payload = json.dumps({
        "model": model,
        "prompt": prompt_text,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 20,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    lp_obj = choice.get("logprobs") or {}
    top_list = lp_obj.get("top_logprobs") or []
    if not top_list or not isinstance(top_list[0], dict):
        raise RuntimeError(f"Strata {model} returned no top_logprobs: {choice}")
    top_lp = {str(k): float(v) for k, v in top_list[0].items()}
    top1 = max(top_lp.items(), key=lambda kv: kv[1])[0]
    usage = data.get("usage") or {}
    return {
        "top1": top1,
        "top_lp": top_lp,
        "prompt_tokens": int(usage.get("prompt_tokens", -1)),
        "text": choice.get("text", ""),
    }


def run_silex_dump(cmd, tok):
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = {"PF": {}, "T1": {}}
    for line in p.stdout.splitlines():
        if line.startswith("PF ") or line.startswith("T1 "):
            parts = line.split()
            tag, name = parts[0], parts[1]
            top_lp = {}
            top1 = None
            for kv in parts[2:]:
                tid_s, lp_s = kv.split(":")
                s_tok = tok.decode([int(tid_s)])
                if top1 is None:
                    top1 = s_tok
                top_lp[s_tok] = float(lp_s)
            out[tag][name] = {"top1": top1, "top_lp": top_lp}
    return out


def compare_sets(ref_map, cand_map, names):
    hits = 0
    kls = []
    per_prompt = {}
    for name in names:
        r = ref_map[name]
        c = cand_map[name]
        hit = (r["top1"] == c["top1"])
        kl = kl_div(r["top_lp"], c["top_lp"])
        hits += int(hit)
        kls.append(kl)
        per_prompt[name] = {
            "top1_match": hit,
            "ref_top1": r["top1"],
            "cand_top1": c["top1"],
            "kl": round(kl, 6),
        }
    kls_sorted = sorted(kls)
    return {
        "top1_hits": hits,
        "top1_total": len(names),
        "mean_kl": round(sum(kls) / len(kls), 6) if kls else 0.0,
        "median_kl": round(kls_sorted[len(kls_sorted) // 2], 6) if kls else 0.0,
        "max_kl": round(max(kls), 6) if kls else 0.0,
        "per_prompt": per_prompt,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mdir = os.environ.get("MODELS_DIR", "./models/Qwen4-35B-A3B")
    ap.add_argument("--strata-url", default="http://127.0.0.1:18020")
    ap.add_argument("--strata-q8-model", default="qwen4-35b-a3b-q8-2gpu")
    ap.add_argument("--strata-iq4-model", default="qwen4-35b-a3b")
    ap.add_argument("--tokenizer", default=os.environ.get("SILEX_TOKENIZER", f"{mdir}/tokenizer.json"))
    ap.add_argument("--trunk-q8", default=os.environ.get("SILEX_TRUNK_Q8", f"{mdir}/qwen4-35b-a3b-Q8_0-trunk40.gguf"))
    ap.add_argument("--trunk-iq4", default=os.environ.get("SILEX_TRUNK_IQ4", f"{mdir}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf"))
    ap.add_argument("--ple", default=os.environ.get("SILEX_PLE", f"{mdir}/Qwen4-35B-A3B-PLE-Q8_0.gguf"))
    ap.add_argument("--gpu1-id", type=int, default=1)
    ap.add_argument("--git-commit", default=os.environ.get("GIT_COMMIT", "unknown"))
    ap.add_argument("--out-json", default="build/longctx_ref_triangle.json")
    ap.add_argument("--strata-only-cache", default="", help="Optional cache JSON for Strata responses")
    args = ap.parse_args()

    tok, _ = load_qwen4_tokenizer(args.tokenizer)
    fixtures = []
    for name, rel in DEFAULT_FIXTURES:
        p = REPO_ROOT / rel
        raw = p.read_bytes()
        ids = array.array("i")
        ids.frombytes(raw)
        id_list = list(ids)
        text = tok.decode(id_list)
        re_ids = tok.encode(text)
        sha = hashlib.sha256(raw).hexdigest()[:16]
        fixtures.append({
            "name": name,
            "path": str(p),
            "len": len(id_list),
            "re_len": len(re_ids),
            "roundtrip_exact": (re_ids == id_list),
            "sha256_16": sha,
            "text": text,
        })
        print(f"[FIXTURE] {name:18s} len={len(id_list):5d} re_len={len(re_ids):5d} roundtrip={re_ids == id_list} sha={sha}")

    # 1. Query Strata references first (while Silex does not hold GPUs), then unload via llama-swap
    strata_q8 = {}
    strata_iq4 = {}
    cache_path = Path(args.strata_only_cache) if args.strata_only_cache else None
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        strata_q8 = cached["strata_q8"]
        strata_iq4 = cached["strata_iq4"]
        print(f"Loaded cached Strata references from {cache_path}")
    else:
        print(f"\n>>> Querying Strata Q8_0 ({args.strata_q8_model}) ...")
        for fx in fixtures:
            r = query_strata_top20(args.strata_url, args.strata_q8_model, fx["text"])
            strata_q8[fx["name"]] = r
            print(f"  strata_q8  {fx['name']:18s} prompt_tok={r['prompt_tokens']} top1={r['top1']!r}")
        print(f"\n>>> Querying Strata UD-IQ4_XS ({args.strata_iq4_model}) ...")
        for fx in fixtures:
            r = query_strata_top20(args.strata_url, args.strata_iq4_model, fx["text"])
            strata_iq4[fx["name"]] = r
            print(f"  strata_iq4 {fx['name']:18s} prompt_tok={r['prompt_tokens']} top1={r['top1']!r}")
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"strata_q8": strata_q8, "strata_iq4": strata_iq4}, indent=2))
        # Unload llama-swap models so Silex has full clean GPUs!
        try:
            urllib.request.urlopen(f"{args.strata_url.rstrip('/')}/unload", timeout=30).read()
        except Exception:
            pass

    # 2. Run Silex --dump-top20 on all 3 engines (both PF and T1)
    args_2gpu = []
    args_1gpu = []
    for fx in fixtures:
        args_2gpu += ["--prompt-file", f"{fx['name']}:{fx['path']}"]
        args_1gpu += ["--sp-prompt", f"{fx['name']}:{fx['path']}"]

    print("\n>>> Running Silex 2-GPU Q8_0 --dump-top20 ...")
    silex_q8 = run_silex_dump(["./build/test_m3_longctx", "--dump-top20", args.trunk_q8, args.ple] + args_2gpu, tok)
    print(">>> Running Silex 2-GPU UD-IQ4_XS --dump-top20 ...")
    silex_2g_iq4 = run_silex_dump(["./build/test_m3_longctx", "--dump-top20", args.trunk_iq4, args.ple] + args_2gpu, tok)
    print(">>> Running Silex 1-GPU UD-IQ4_XS --dump-top20 ...")
    silex_1g_iq4 = run_silex_dump(
        ["./build/test_m5_1gpu", "--gpu-id", str(args.gpu1_id), "--trunk", args.trunk_iq4, "--ple", args.ple, "--dump-top20"] + args_1gpu,
        tok,
    )

    all_names = [fx["name"] for fx in fixtures]
    names_2k = [n for n in all_names if not n.startswith("len_8192")]
    names_8k = [n for n in all_names if n.startswith("len_8192")]

    pairs = [
        ("strata_iq4_vs_strata_q8 (quant floor)", strata_q8, strata_iq4),
        ("silex_2gpu_q8_PF_vs_strata_q8",         strata_q8, silex_q8["PF"]),
        ("silex_2gpu_q8_T1_vs_strata_q8",         strata_q8, silex_q8["T1"]),
        ("silex_2gpu_q8_PF_vs_T1",                silex_q8["T1"], silex_q8["PF"]),
        ("silex_2gpu_iq4_PF_vs_strata_iq4",       strata_iq4, silex_2g_iq4["PF"]),
        ("silex_2gpu_iq4_T1_vs_strata_iq4",       strata_iq4, silex_2g_iq4["T1"]),
        ("silex_2gpu_iq4_PF_vs_strata_q8",        strata_q8,  silex_2g_iq4["PF"]),
        ("silex_2gpu_iq4_PF_vs_T1",               silex_2g_iq4["T1"], silex_2g_iq4["PF"]),
        ("silex_1gpu_iq4_PF_vs_strata_iq4",       strata_iq4, silex_1g_iq4["PF"]),
        ("silex_1gpu_iq4_T1_vs_strata_iq4",       strata_iq4, silex_1g_iq4["T1"]),
        ("silex_1gpu_iq4_PF_vs_T1",               silex_1g_iq4["T1"], silex_1g_iq4["PF"]),
    ]

    report = {
        "_meta": {
            "git_commit": args.git_commit,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reference_engine": "strata-qwen4-sm86",
            "strata_q8_model": args.strata_q8_model,
            "strata_iq4_model": args.strata_iq4_model,
            "fixtures": [{k: v for k, v in fx.items() if k != "text"} for fx in fixtures],
        },
        "comparisons_all": {},
        "comparisons_2k6": {},
        "comparisons_8k": {},
    }

    print("\n=== LONG-CONTEXT REFERENCE TRIANGLE (Top-20 KL, 2.5K-8K) ===")
    for label, ref_m, cand_m in pairs:
        c_all = compare_sets(ref_m, cand_m, all_names)
        c_2k  = compare_sets(ref_m, cand_m, names_2k)
        c_8k  = compare_sets(ref_m, cand_m, names_8k) if names_8k else {}
        report["comparisons_all"][label] = c_all
        report["comparisons_2k6"][label] = c_2k
        report["comparisons_8k"][label]  = c_8k
        k8_str = f"8K: {c_8k['top1_hits']}/{c_8k['top1_total']} KL={c_8k['mean_kl']:.4f}" if c_8k else ""
        print(f"  {label:40s} | ALL({c_all['top1_total']}): {c_all['top1_hits']}/{c_all['top1_total']} mean_KL={c_all['mean_kl']:.4f} med={c_all['median_kl']:.4f} | {k8_str}")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved long-context reference triangle -> {out_p}")


if __name__ == "__main__":
    main()
