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
import signal
import subprocess
import sys
import time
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


def wait_health(base_url: str, timeout_s: int = 180):
    t0 = time.time()
    url = f"{base_url.rstrip('/')}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for {url} after {timeout_s}s")


def stop_proc(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)
    time.sleep(2.0)


def query_strata_cli_top20(strata_bin: str, base_args: list, id_list: list, tmp_dir: Path, tag: str, tok):
    tok_file = tmp_dir / f"{tag}_tokens.txt"
    logits_file = tmp_dir / f"{tag}_logits.bin"
    if logits_file.exists():
        logits_file.unlink()
    tok_file.write_text(",".join(str(x) for x in id_list) + "\n", encoding="utf-8")
    env = os.environ.copy()
    if os.environ.get("STRATA_LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = os.environ["STRATA_LD_LIBRARY_PATH"]
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["STRATA_NO_ARENA_THP"] = "1"
    env["STRATA_DUMP_FIRST_LOGITS"] = str(logits_file)
    cmd = [strata_bin, "--tokens-file", str(tok_file), "--max-new", "1"] + base_args
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0 or not logits_file.exists():
        raise RuntimeError(f"Strata CLI failed rc={res.returncode} for {tag}: {res.stderr[-400:]}")
    raw = logits_file.read_bytes()
    logits = array.array("f")
    logits.frombytes(raw)
    vocab = len(logits)
    if vocab < 100000:
        raise RuntimeError(f"Unexpected logits len {vocab} in {logits_file}")
    # Compute exact full-vocab log_softmax and extract top-20 (identical semantics to Silex --dump-top20)
    m = max(logits)
    z = 0.0
    for v in logits:
        z += math.exp(float(v) - float(m))
    lse = float(m) + math.log(z)
    # Find top-20 indices efficiently
    import heapq
    top20 = heapq.nlargest(20, range(vocab), key=logits.__getitem__)
    top_lp = {}
    top1 = None
    for idx in top20:
        s_tok = tok.decode([idx])
        if top1 is None:
            top1 = s_tok
        top_lp[s_tok] = float(logits[idx]) - lse
    return {
        "top1": top1,
        "top1_id": int(top20[0]),
        "top_lp": top_lp,
        "prompt_tokens": len(id_list),
        "vocab": vocab,
    }


def query_strata_top20(base_url: str, model: str, prompt_text: str, timeout: int = 300, api_key: str = ""):
    payload = json.dumps({
        "model": model,
        "prompt": prompt_text,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 20,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=payload,
        headers=headers,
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
    ap.add_argument("--strata-cli", action="store_true", help="Invoke Strata binary directly with STRATA_DUMP_FIRST_LOGITS on exact token IDs")
    ap.add_argument("--strata-bin", default=os.environ.get("STRATA_BIN", "strata"))
    ap.add_argument("--strata-models-dir", default=os.environ.get("STRATA_MODELS_DIR", mdir))
    ap.add_argument("--strata-url", default="http://127.0.0.1:18020")
    ap.add_argument("--strata-q8-url", default="", help="Override URL for Strata Q8_0 server")
    ap.add_argument("--strata-iq4-url", default="", help="Override URL for Strata UD-IQ4_XS server")
    ap.add_argument("--strata-q8-cmd", default="", help="Optional command to launch Strata Q8_0 server temporarily")
    ap.add_argument("--strata-iq4-cmd", default="", help="Optional command to launch Strata UD-IQ4_XS server temporarily")
    ap.add_argument("--strata-q8-model", default="qwen4-35b-a3b-q8-2gpu")
    ap.add_argument("--strata-iq4-model", default="qwen4-35b-a3b")
    ap.add_argument("--tokenizer", default=os.environ.get("SILEX_TOKENIZER", f"{mdir}/tokenizer.json"))
    ap.add_argument("--trunk-q8", default=os.environ.get("SILEX_TRUNK_Q8", f"{mdir}/qwen4-35b-a3b-Q8_0-trunk40.gguf"))
    ap.add_argument("--trunk-iq4", default=os.environ.get("SILEX_TRUNK_IQ4", f"{mdir}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf"))
    ap.add_argument("--ple", default=os.environ.get("SILEX_PLE", f"{mdir}/Qwen4-35B-A3B-PLE-Q8_0.gguf"))
    ap.add_argument("--gpu1-id", type=int, default=0)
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
            "path": rel,
            "len": len(id_list),
            "re_len": len(re_ids),
            "roundtrip_exact": (re_ids == id_list),
            "sha256_16": sha,
            "ids": id_list,
            "text": text,
        })
        print(f"[FIXTURE] {name:18s} len={len(id_list):5d} re_len={len(re_ids):5d} roundtrip={re_ids == id_list} sha={sha}")

    # 1. Query Strata references first (while Silex does not hold GPUs), then unload via llama-swap
    strata_q8 = {}
    strata_iq4 = {}
    cache_path = Path(args.strata_only_cache) if args.strata_only_cache else None
    api_key = os.environ.get("STRATA_API_KEY", "").strip()
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        strata_q8 = cached["strata_q8"]
        strata_iq4 = cached["strata_iq4"]
        print(f"Loaded cached Strata references from {cache_path}")
    elif args.strata_cli:
        import tempfile
        b = args.strata_models_dir
        q8_args = [
            "--gpu", str(args.gpu1_id),
            "--pack", f"{b}/pack-Q8_0-trunk40",
            "--native", f"{b}/qwen4-35b-a3b-Q8_0-trunk40.gguf",
            "--native-dense-gguf", f"{b}/qwen4-35b-a3b-Q8_0-trunk40.gguf",
            "--ple-gguf", f"{b}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
            "--ple-io", "ram", "--expert-profile", f"{b}/expert-profile.bin", "--expert-cache", "auto",
            "--prefill", "2048", "--max-context", "16384", "--kv", "int8", "--vram-reserve-mib", "512", "--spec", "2",
        ]
        iq4_args = [
            "--gpu", str(args.gpu1_id),
            "--pack", f"{b}/pack-UD-IQ4_XS-trunk40",
            "--native", f"{b}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf",
            "--native-dense-gguf", f"{b}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf",
            "--ple-gguf", f"{b}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "--ple-io", "ram", "--expert-profile", f"{b}/expert-profile.bin", "--expert-cache", "auto",
            "--prefill", "2048", "--max-context", "16384", "--kv", "int8", "--vram-reserve-mib", "512", "--spec", "2",
        ]
        with tempfile.TemporaryDirectory(prefix="strata_ref_") as td:
            td_p = Path(td)
            print(f"\n>>> Querying Strata CLI Q8_0 (2-GPU) ...")
            for fx in fixtures:
                r = query_strata_cli_top20(args.strata_bin, q8_args, fx["ids"], td_p, f"q8_{fx['name']}", tok)
                strata_q8[fx["name"]] = r
                print(f"  strata_q8  {fx['name']:18s} len={r['prompt_tokens']} top1_id={r['top1_id']} top1={r['top1']!r}", flush=True)
            print(f"\n>>> Querying Strata CLI UD-IQ4_XS (1-GPU) ...")
            for fx in fixtures:
                r = query_strata_cli_top20(args.strata_bin, iq4_args, fx["ids"], td_p, f"iq4_{fx['name']}", tok)
                strata_iq4[fx["name"]] = r
                print(f"  strata_iq4 {fx['name']:18s} len={r['prompt_tokens']} top1_id={r['top1_id']} top1={r['top1']!r}", flush=True)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"strata_q8": strata_q8, "strata_iq4": strata_iq4}, indent=2))
    else:
        q8_url = args.strata_q8_url or args.strata_url
        iq4_url = args.strata_iq4_url or args.strata_url

        proc_q8 = None
        try:
            if args.strata_q8_cmd:
                print(f"\n>>> Starting Strata Q8_0 via {args.strata_q8_cmd} ...")
                proc_q8 = subprocess.Popen(
                    ["bash", "-lc", args.strata_q8_cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid,
                )
                wait_health(q8_url, timeout_s=240)
            print(f"\n>>> Querying Strata Q8_0 ({args.strata_q8_model}) @ {q8_url} ...")
            for fx in fixtures:
                r = query_strata_top20(q8_url, args.strata_q8_model, fx["text"], api_key=api_key)
                strata_q8[fx["name"]] = r
                print(f"  strata_q8  {fx['name']:18s} prompt_tok={r['prompt_tokens']} top1={r['top1']!r}")
        finally:
            stop_proc(proc_q8)

        proc_iq4 = None
        try:
            if args.strata_iq4_cmd:
                print(f"\n>>> Starting Strata UD-IQ4_XS via {args.strata_iq4_cmd} ...")
                proc_iq4 = subprocess.Popen(
                    ["bash", "-lc", args.strata_iq4_cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid,
                )
                wait_health(iq4_url, timeout_s=240)
            print(f"\n>>> Querying Strata UD-IQ4_XS ({args.strata_iq4_model}) @ {iq4_url} ...")
            for fx in fixtures:
                r = query_strata_top20(iq4_url, args.strata_iq4_model, fx["text"], api_key=api_key)
                strata_iq4[fx["name"]] = r
                print(f"  strata_iq4 {fx['name']:18s} prompt_tok={r['prompt_tokens']} top1={r['top1']!r}")
        finally:
            stop_proc(proc_iq4)

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"strata_q8": strata_q8, "strata_iq4": strata_iq4}, indent=2))
        if not args.strata_q8_cmd and not args.strata_iq4_cmd:
            try:
                u_hdr = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                u_req = urllib.request.Request(f"{args.strata_url.rstrip('/')}/unload", headers=u_hdr)
                urllib.request.urlopen(u_req, timeout=30).read()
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
            "fixtures": [{k: v for k, v in fx.items() if k not in ("text", "ids")} for fx in fixtures],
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
