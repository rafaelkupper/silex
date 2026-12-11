#!/usr/bin/env python3
"""Apples-to-apples head-to-head throughput benchmark vs Strata Q8_0 2x3090 baseline.
Measures Prose, Fresh Code, Thinking Math (T=1 pass), Wide-64 Copy-Edit, and Looped T=2.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import time
import urllib.request


def collect_provenance(base_url: str, model_id: str, seeds: list[int]) -> dict:
    client_commit = "unknown"
    client_dirty = None
    try:
        client_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        client_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
    except Exception:
        pass
    health = None
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
    except Exception:
        pass
    daemon_commit = health.get("git_commit") if isinstance(health, dict) else None
    daemon_dirty = health.get("git_dirty") if isinstance(health, dict) else None
    daemon_config = health.get("config") if isinstance(health, dict) else None
    daemon_env = health.get("silex_env") if isinstance(health, dict) else None
    return {
        "daemon_git_commit": daemon_commit,
        "daemon_git_dirty": daemon_dirty,
        "daemon_config": daemon_config,
        "daemon_silex_env": daemon_env,
        "client_git_commit": client_commit,
        "client_git_dirty": client_dirty,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": model_id,
        "seeded": bool(seeds),
        "seeds": seeds,
        "server_health": health,
    }


def run_case(base_url, model_id, name, msgs, max_tok=400, temp=0.0, effort="off", loop_p=1, top_p=0.95, min_p=None, seed=None):
    payload = {
        "model": model_id,
        "messages": msgs,
        "max_tokens": max_tok,
        "temperature": temp,
        "top_p": top_p,
        "reasoning_effort": effort,
        "chat_template_kwargs": {"enable_thinking": (effort != "off")},
        "loop_passes": loop_p,
        "stream": False,
    }
    if min_p is not None:
        payload["min_p"] = min_p
    if seed is not None and temp > 0.0:
        payload["seed"] = seed
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    u = res.get("usage", {})
    t = res.get("timings", {})
    ct = u.get("completion_tokens", 0)
    tps = t.get("tok_s", ct / dt if dt > 0 else 0.0)
    da = t.get("draft_accepted", 0)
    dp = t.get("draft_proposed", 0)
    vs = t.get("verify_steps", 0)
    dr = t.get("draft_ms", 0.0)
    vr = t.get("verify_ms", 0.0)
    cm = t.get("commit_ms", 0.0)
    mode = t.get("mode", "?")
    pct = (100.0 * da / dp) if dp > 0 else 0.0
    extra = ""
    if vs > 0 and vr > 0:
        extra = f" | dr={dr/vs:.2f} vr={vr/vs:.2f} cm={cm/vs:.2f}ms"
    print(f"{name:<26} | mode={mode:<6} | tok={ct:4d} | dec={tps:6.1f} tok/s | wall={ct/dt:6.1f} tok/s | acc={da}/{dp} ({pct:.1f}%){extra}", flush=True)
    msg = (res.get("choices") or [{}])[0].get("message") or {}
    out_text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    out_sha = hashlib.sha256(out_text.encode("utf-8")).hexdigest()[:16]
    return {
        "name": name,
        "mode": mode,
        "tokens": ct,
        "decode_tok_s": round(tps, 2),
        "wall_tok_s": round(ct / dt, 2),
        "draft_acc": da,
        "draft_prop": dp,
        "verify_steps": vs,
        "draft_ms": round(dr, 2),
        "verify_ms": round(vr, 2),
        "commit_ms": round(cm, 2),
        "seed": t.get("seed", seed) if temp > 0.0 else None,
        "explicit_seed": bool(t.get("explicit_seed", seed is not None)) if temp > 0.0 else False,
        "output_sha256": out_sha,
        "output_preview": out_text[:256],
    }


def wait_cool(max_temp_c: float) -> None:
    if max_temp_c <= 0.0:
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < 90.0:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=5,
            )
            temps = [float(x.strip()) for x in out.splitlines() if x.strip()]
            if not temps or max(temps) <= max_temp_c:
                return
        except Exception:
            return
        time.sleep(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18089")
    ap.add_argument("--model-id", default="silex-iq4xs-2gpu")
    ap.add_argument("--test-loop", action="store_true")
    ap.add_argument("--repeats", type=int, default=1, help="Number of measured runs per prompt (averaged)")
    ap.add_argument("--seeds", default="", help="Optional comma-separated seeds for deterministic sampled runs (default empty = unseeded production online-EMA path)")
    ap.add_argument("--only", default="", help="Optional comma-separated subset of prompt names to run")
    ap.add_argument("--cool-below", type=float, default=0.0, help="Optional max GPU temp (C) to wait for between runs (0 = disabled)")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON results")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    # Warmup
    run_case(base, args.model_id, "warmup", [{"role": "user", "content": "Say hi."}], max_tok=16)

    prose_p = "Write a detailed 350-word essay explaining how submarine fiber-optic cables cross the ocean floor, including repeaters, ship repairs, and redundancy."
    py_p = "Write a complete, production-ready Python implementation of an async HTTP connection pool with per-host limits, idle timeouts, exponential backoff retries, health checks, and unit tests."
    cpp_p = "Write a complete C++20 lock-free MPSC ring buffer with cache-line padding, memory orderings, batch pop, and a multi-threaded benchmark."
    math1 = "Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. Show your full derivation and verify every solution."
    math2 = "Prove that for all positive reals a, b, c with abc = 1, (a + b + c) >= 3 and then find the minimum of a/(b+c) + b/(c+a) + c/(a+b) with proof."
    src_code = (
        "class TokenBucket:\n"
        "    def __init__(self, rate: float, capacity: float):\n"
        "        self.rate = rate\n"
        "        self.capacity = capacity\n"
        "        self.tokens = capacity\n"
        "        self.last_ts = 0.0\n\n"
        "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
        "        self.last_ts = now\n"
        "        if self.tokens >= cost:\n"
        "            self.tokens -= cost\n"
        "            return True\n"
        "        return False\n\n"
        "    def time_until(self, now: float, cost: float = 1.0) -> float:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        avail = min(self.capacity, self.tokens + elapsed * self.rate)\n"
        "        if avail >= cost:\n"
        "            return 0.0\n"
        "        return (cost - avail) / self.rate\n"
    )
    edit_p = f"Return this exact Python class unchanged except add a reset(self, now: float) method at the end:\n```python\n{src_code}```"
    s_py = "Write a Python function that reads a web server log file, parses the timestamps (ISO-8601) and returns the five busiest one-minute windows with their request counts. Include a small test with pytest."
    s_cpp = "Implement an LRU cache in C++17 with O(1) get and put using std::list and std::unordered_map. Show the class and a short main() that exercises it."
    s_math = "A train leaves city A at 9:00 traveling at 80 km/h. A second train leaves city B, 450 km away, at 10:30 traveling toward A at 95 km/h. At what time do they meet, and how far from city A? Work it out step by step and check the result."
    real_coding_p = (
        "Write a thread-safe O(1) Python LRU cache from scratch (using a doubly linked list "
        "and hash map, no OrderedDict) with clean type annotations and a comprehensive pytest test suite."
    )

    cases = [
        ("prose_greedy_400",         [{"role": "user", "content": prose_p}],       dict(max_tok=400,  temp=0.0, effort="off")),
        ("prose_stoch_400",          [{"role": "user", "content": prose_p}],       dict(max_tok=400,  temp=0.6, top_p=0.95, min_p=0.05, effort="off")),
        ("fresh_code_py_512",        [{"role": "user", "content": py_p}],          dict(max_tok=512,  temp=0.0, effort="off")),
        ("fresh_code_cpp_512",       [{"role": "user", "content": cpp_p}],         dict(max_tok=512,  temp=0.0, effort="off")),
        ("fresh_code_stoch_512",     [{"role": "user", "content": py_p}],          dict(max_tok=512,  temp=0.6, top_p=0.95, min_p=0.05, effort="off")),
        ("think_math_512",           [{"role": "user", "content": math1}],         dict(max_tok=512,  temp=0.0, effort="medium", loop_p=1)),
        ("think_math_hard_512",      [{"role": "user", "content": math2}],         dict(max_tok=512,  temp=0.0, effort="medium", loop_p=1)),
        ("code_copyedit_wide64",     [{"role": "user", "content": edit_p}],        dict(max_tok=300,  temp=0.0, effort="off")),
        ("strata_code_py_512",       [{"role": "user", "content": s_py}],          dict(max_tok=512,  temp=0.0, effort="off")),
        ("strata_code_cpp_512",      [{"role": "user", "content": s_cpp}],         dict(max_tok=512,  temp=0.0, effort="off")),
        ("strata_math_think_512",    [{"role": "user", "content": s_math}],        dict(max_tok=512,  temp=0.0, effort="medium", loop_p=1)),
        ("real_coding_low_samp_t1",  [{"role": "user", "content": real_coding_p}], dict(max_tok=4096, temp=0.6, top_p=0.95, min_p=0.05, effort="low",    loop_p=1)),
        ("real_coding_med_samp_t1",  [{"role": "user", "content": real_coding_p}], dict(max_tok=4096, temp=0.6, top_p=0.95, min_p=0.05, effort="medium", loop_p=1)),
        ("real_coding_high_samp_t1", [{"role": "user", "content": real_coding_p}], dict(max_tok=4096, temp=0.6, top_p=0.95, min_p=0.05, effort="high",   loop_p=1)),
    ]
    if args.test_loop:
        cases.extend([
            ("looped_t2_think_256",     [{"role": "user", "content": math1}],         dict(max_tok=256,  temp=0.0, effort="medium", loop_p=2)),
            ("real_coding_med_samp_t2", [{"role": "user", "content": real_coding_p}], dict(max_tok=4096, temp=0.6, top_p=0.95, min_p=0.05, effort="medium", loop_p=2)),
        ])

    summary = {}
    for name, msgs, kw in cases:
        if only and name not in only:
            continue
        runs = []
        for r_idx in range(args.repeats):
            wait_cool(args.cool_below)
            seed = seeds[r_idx % len(seeds)] if (seeds and kw.get("temp", 0.0) > 0.0) else None
            label = f"{name}#{r_idx+1}" if args.repeats > 1 else name
            runs.append(run_case(base, args.model_id, label, msgs, seed=seed, **kw))
        dec_vals = [r["decode_tok_s"] for r in runs]
        wall_vals = [r["wall_tok_s"] for r in runs]
        mean_dec = sum(dec_vals) / len(dec_vals)
        mean_wall = sum(wall_vals) / len(wall_vals)
        summary[name] = {
            "repeats": len(runs),
            "mean_decode_tok_s": round(mean_dec, 2),
            "min_decode_tok_s": round(min(dec_vals), 2),
            "max_decode_tok_s": round(max(dec_vals), 2),
            "mean_wall_tok_s": round(mean_wall, 2),
            "runs": runs,
        }
        if args.repeats > 1:
            print(f"  ==> {name:<24} MEAN({len(runs)}): dec={mean_dec:6.1f} tok/s (min={min(dec_vals):.1f}, max={max(dec_vals):.1f}) | wall={mean_wall:6.1f} tok/s", flush=True)

    if args.json_out:
        payload_out = {"_meta": collect_provenance(base, args.model_id, seeds), **summary}
        with open(args.json_out, "w") as f:
            json.dump(payload_out, f, indent=2)


if __name__ == "__main__":
    main()
