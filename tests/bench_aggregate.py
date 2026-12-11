#!/usr/bin/env python3
"""Concurrent aggregate throughput benchmark for Silex (B=1, 8, 16).

Sends N distinct coding/technical prompts concurrently to an OpenAI-compatible
Silex server (/v1/chat/completions), verifies every response is distinct and
coherent, and reports:
  - End-to-End Wall Aggregate tok/s (includes all N prefills + HTTP overhead)
  - Decode-Window Aggregate tok/s (total tokens / (wall - sum(prefill_ms)))
  - Per-User Average & Min/Max tok/s
  - Daemon execution modes (e.g. spec / ragged / spec_1gpu / ragged_1gpu)
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import subprocess
import sys
import time
import urllib.request


def collect_provenance(base_url: str, model_id: str, seed: int | None) -> dict:
    client_commit = "unknown"
    client_dirty = None
    try:
        client_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        client_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
    except Exception:
        pass
    health = None
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=5) as r:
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
        "seeded": seed is not None,
        "seed": seed,
        "server_health": health,
    }


PROMPTS = [
    ("Write a clean Python function `quicksort(arr)` that sorts a list of integers in ascending order, followed by 3 concise bullet points explaining its time and space complexity.", ["quicksort", "def "]),
    ("Write a clean C++17 lock-free single-producer single-consumer ring buffer class `SpscRing<T, N>` using `std::atomic`, followed by a brief explanation of memory ordering.", ["atomic", "SpscRing", "memory_order"]),
    ("Write a Python class `LRUCache` implementing O(1) `get(key)` and `put(key, value)` using `collections.OrderedDict`, plus 3 usage examples.", ["OrderedDict", "LRUCache", "LRU"]),
    ("Explain how B-trees differ from LSM-trees in database storage engines. Include a markdown comparison table covering write amplification, read amplification, and compaction.", ["LSM", "B-tree"]),
    ("Write a Rust function `merge_intervals(intervals: Vec<(i32, i32)>) -> Vec<(i32, i32)>` that merges overlapping intervals, with unit tests.", ["merge_intervals", "Vec", "rust"]),
    ("Write a concise TypeScript generic `Result<T, E>` discriminated union type with `map`, `flatMap`, and `unwrapOr` helper functions.", ["Result", "unwrapOr"]),
    ("Explain TCP congestion control covering Slow Start, Congestion Avoidance, Fast Retransmit, and Fast Recovery with concrete cwnd/ssthresh examples.", ["TCP", "Slow Start", "cwnd"]),
    ("Write a Python async worker pool using `asyncio.Queue` that limits concurrency to `max_workers` and collects results preserving order.", ["asyncio", "Queue"]),
    ("Write a CUDA C++ kernel that computes row-wise softmax over an `[M, N]` float matrix using warp shuffle reductions (`__shfl_down_sync`).", ["__global__", "softmax", "__shfl_down_sync"]),
    ("Write a SQL query (PostgreSQL) using a window function and CTE to find the top 3 highest-paid employees per department.", ["WITH", "OVER", "PARTITION"]),
    ("Write a Go HTTP middleware `RateLimiter` implementing a token bucket per client IP using `sync.Mutex` and `time.Time`.", ["RateLimiter", "Mutex", "http"]),
    ("Explain how Raft consensus achieves leader election and log replication, including term numbers, RequestVote, and AppendEntries RPCs.", ["Raft", "RequestVote", "leader"]),
    ("Write a Python implementation of Dijkstra's shortest-path algorithm using `heapq` that returns both distances and predecessor map.", ["heapq", "dijkstra"]),
    ("Write a C function `crc32_compute(const uint8_t *data, size_t len)` using the standard IEEE 802.3 polynomial `0xEDB88320`, with a brief explanation.", ["crc32", "0xEDB88320", "uint32_t"]),
    ("Explain the differences between POSIX threads, Linux epoll event loops, and io_uring for high-concurrency network servers.", ["epoll", "io_uring", "POSIX"]),
    ("Write a Python topological sort function using Kahn's algorithm that detects cycles and raises `ValueError` if a cycle exists.", ["deque", "ValueError", "Kahn", "topological"]),
]


def send_one(
    url: str,
    model: str,
    idx: int,
    prompt: str,
    expect: list[str],
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_p: float = 0.05,
    seed: int | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "off",
        "stream": False,
    }
    if temperature > 0.0:
        payload["top_p"] = top_p
        payload["min_p"] = min_p
        if seed is not None:
            payload["seed"] = seed
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    ok = len(text.strip()) >= 40 and any(k.lower() in text.lower() for k in expect)
    return {
        "idx": idx,
        "ok": ok,
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_tokens", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("generated_tokens", 0)),
        "prefill_ms": float(timings.get("prefill_ms", 0.0)),
        "decode_ms": float(timings.get("decode_ms", 0.0)),
        "tok_s": float(timings.get("tok_s", 0.0)),
        "mode": timings.get("mode", "unknown"),
        "seed": timings.get("seed", seed) if temperature > 0.0 else None,
        "client_ms": elapsed_ms,
        "prefix": text[:60].replace("\n", " "),
    }


def run_batch(
    url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    warmup: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_p: float = 0.05,
    seed_base: int | None = None,
) -> dict:
    batch = [PROMPTS[i % len(PROMPTS)] for i in range(concurrency)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(
                send_one, url, model, i, p, exp, max_tokens,
                temperature, top_p, min_p,
                (seed_base + i) if seed_base is not None else None,
            )
            for i, (p, exp) in enumerate(batch)
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0

    tot_gen = sum(r["completion_tokens"] for r in results)
    tot_prefill_s = sum(r["prefill_ms"] for r in results) / 1000.0
    decode_win_s = max(wall_s - tot_prefill_s, 1e-6)
    wall_agg = tot_gen / wall_s
    dec_agg = tot_gen / decode_win_s
    per_user_avg = wall_agg / concurrency
    per_user_dec_avg = dec_agg / concurrency
    n_ok = sum(1 for r in results if r["ok"])
    distinct = len({r["prefix"] for r in results})
    modes = sorted({r["mode"] for r in results})

    tag = "[WARMUP]" if warmup else f"[B={concurrency:2d}]"
    print(
        f"{tag} ok={n_ok}/{concurrency} distinct={distinct}/{concurrency} "
        f"gen={tot_gen} tok wall={wall_s:.3f}s (prefill_sum={tot_prefill_s:.3f}s) "
        f"WALL_AGG={wall_agg:.1f} tok/s ({per_user_avg:.1f}/user) "
        f"DECODE_AGG={dec_agg:.1f} tok/s ({per_user_dec_avg:.1f}/user) "
        f"modes={modes}",
        flush=True,
    )
    if n_ok < concurrency:
        for r in results:
            if not r["ok"]:
                print(f"  [WARN] req#{r['idx']} failed keyword check: {r['prefix']!r}", flush=True)
    return {
        "concurrency": concurrency,
        "ok": n_ok,
        "distinct": distinct,
        "total_tokens": tot_gen,
        "wall_s": round(wall_s, 4),
        "prefill_sum_s": round(tot_prefill_s, 4),
        "wall_agg_tok_s": round(wall_agg, 2),
        "per_user_wall_tok_s": round(per_user_avg, 2),
        "decode_agg_tok_s": round(dec_agg, 2),
        "per_user_decode_tok_s": round(per_user_dec_avg, 2),
        "modes": modes,
    }


def main():
    ap = argparse.ArgumentParser(description="Silex concurrent aggregate throughput benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--model", default="silex-qwen4-35b-a3b")
    ap.add_argument("--concurrencies", default="8,16", help="Comma-separated concurrency levels")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warmup-tokens", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=2, help="Measured repeats per concurrency (reports mean & best)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=None, help="Optional base seed for deterministic sampled runs (default unset = production unseeded path)")
    ap.add_argument("--cool-below", type=float, default=0.0, help="Optional max GPU temp (C) to wait for between batches (0 = disabled)")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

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

    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    summary = {}
    failed = False
    for c in concs:
        wait_cool(args.cool_below)
        # Warmup to capture the CUDA Graph for this exact concurrency level B
        run_batch(
            args.url, args.model, c, args.warmup_tokens, warmup=True,
            temperature=args.temperature, top_p=args.top_p, min_p=args.min_p,
            seed_base=(args.seed if (args.seed is not None and args.temperature > 0.0) else None),
        )
        runs = []
        for r_idx in range(args.repeats):
            wait_cool(args.cool_below)
            runs.append(run_batch(
                args.url, args.model, c, args.max_tokens, warmup=False,
                temperature=args.temperature, top_p=args.top_p, min_p=args.min_p,
                seed_base=(args.seed + r_idx * 1000 if (args.seed is not None and args.temperature > 0.0) else None),
            ))
        best = max(runs, key=lambda r: r["wall_agg_tok_s"])
        mean = {
            "concurrency": c,
            "repeats": len(runs),
            "temperature": args.temperature,
            "wall_agg_tok_s": round(sum(r["wall_agg_tok_s"] for r in runs) / len(runs), 2),
            "per_user_wall_tok_s": round(sum(r["per_user_wall_tok_s"] for r in runs) / len(runs), 2),
            "decode_agg_tok_s": round(sum(r["decode_agg_tok_s"] for r in runs) / len(runs), 2),
            "per_user_decode_tok_s": round(sum(r["per_user_decode_tok_s"] for r in runs) / len(runs), 2),
        }
        summary[f"B{c}"] = {"mean": mean, "best": best, "runs": runs}
        if any(r["ok"] < c for r in runs):
            failed = True

    if args.json_out:
        payload_out = {"_meta": collect_provenance(args.url, args.model, args.seed), **summary}
        with open(args.json_out, "w") as f:
            json.dump(payload_out, f, indent=2)
    print("\nSUMMARY (mean):", json.dumps({k: v["mean"] for k, v in summary.items()}, indent=2), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
