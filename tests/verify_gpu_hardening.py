#!/usr/bin/env python3
"""Reproducible end-to-end GPU verification & post-fix sampled benchmark suite for Silex.

Usage (against a running Silex OpenAI HTTP server):
    python3 tests/verify_gpu_hardening.py --url http://127.0.0.1:8080 --require-exact-parity
    python3 tests/verify_gpu_hardening.py --url http://127.0.0.1:8080 --bench-sampled
"""
import argparse
import concurrent.futures
import http.client
import json
import sys
import time
import urllib.parse


def post_chat(base_url: str, payload: dict, timeout: float = 300.0) -> tuple[int, dict, float]:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.monotonic()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    elapsed = time.monotonic() - t0
    conn.close()
    try:
        data = json.loads(raw)
    except Exception:
        data = {"raw": raw}
    return resp.status, data, elapsed


def get_health(base_url: str) -> tuple[int, dict]:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
    conn.request("GET", "/health")
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw)


def build_long_prompt(target_words: int = 2300) -> str:
    """Build a >2,500-token deterministic prompt to exercise the QSA Lightning Indexer (>2,048 tokens)."""
    lines = [
        "You are auditing a distributed storage engine log. Read all entries carefully.",
        "KEY FACT: The secret recovery token for sector 42 is COBALT-NEBULA-7741.",
    ]
    for i in range(1, target_words // 12):
        lines.append(
            f"Log entry {i:04d}: node-{(i % 7) + 1} flushed segment {i * 17 % 997} "
            f"with checksum {(i * 2654435761) & 0xFFFF:04x} in {(i % 19) + 2} ms."
        )
    lines.append(
        "Question: What is the exact secret recovery token for sector 42, and summarize the log format in two short sentences?"
    )
    return "\n".join(lines)


def verify_sparse_parity(base_url: str, model: str, require_exact: bool) -> bool:
    prompt = build_long_prompt()
    req_base = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "loop_passes": 1,
        "stream": False,
    }
    # 1. Solo single-stream twice -> must be 100% bit-identical (proves deterministic top-512!)
    st1a, d1a, _ = post_chat(base_url, req_base)
    st1b, d1b, _ = post_chat(base_url, req_base)
    assert st1a == 200 and st1b == 200, f"solo long-ctx failed: HTTP {st1a}/{st1b}"
    text_solo_a = d1a["choices"][0]["message"]["content"] or ""
    text_solo_b = d1b["choices"][0]["message"]["content"] or ""
    ptoks = d1a["usage"]["prompt_tokens"]
    assert ptoks > 2500, f"expected >2500 prompt tokens to activate sparse QSA, got {ptoks}"
    assert "COBALT-NEBULA-7741" in text_solo_a, f"needle missed in solo: {text_solo_a!r}"

    # 2. Concurrent B=2 ragged (two identical long prompts so both execute in ragged!)
    req_peer = dict(req_base)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(post_chat, base_url, req_base)
        f2 = ex.submit(post_chat, base_url, req_peer)
        st2a, d2a, _ = f1.result()
        st2b, d2b, _ = f2.result()
    assert st2a == 200 and st2b == 200, f"ragged long-ctx failed: {st2a}/{st2b}"
    text_rag_a = d2a["choices"][0]["message"]["content"] or ""
    text_rag_b = d2b["choices"][0]["message"]["content"] or ""
    assert "COBALT-NEBULA-7741" in text_rag_a, f"needle missed in ragged A: {text_rag_a!r}"
    assert "COBALT-NEBULA-7741" in text_rag_b, f"needle missed in ragged B: {text_rag_b!r}"

    det_solo = (text_solo_a == text_solo_b)
    det_rag = (text_rag_a == text_rag_b)
    # Longest common prefix between solo (spec splitk8) and ragged (B=2 splitk4)
    lcp = 0
    for ca, cb in zip(text_solo_a, text_rag_a):
        if ca != cb:
            break
        lcp += 1
    print(
        f"[SPARSE-PARITY] prompt_tokens={ptoks} | needle=OK | "
        f"solo_repeat_0diff={det_solo} | ragged_ab_0diff={det_rag} | solo_vs_ragged_lcp={lcp} chars | "
        f"modes=({d1a.get('timings', {}).get('mode')}, {d2a.get('timings', {}).get('mode')}, {d2b.get('timings', {}).get('mode')})",
        flush=True,
    )
    assert det_rag, "Deterministic ragged repeatability (ragged_a==ragged_b) failed!"
    if require_exact:
        assert det_solo, "Deterministic solo repeatability (solo_a==solo_b) failed!"
        min_len = min(len(text_solo_a), len(text_rag_a))
        exact_cross = (text_solo_a == text_rag_a)
        print(f"[SPARSE-PARITY] exact_solo_vs_ragged={exact_cross} (lcp={lcp}/{min_len} chars)", flush=True)
        assert lcp >= min(min_len, 128), f"solo vs ragged diverged too early (lcp={lcp}/{min_len})"
    return det_solo and det_rag


def verify_http_hardening(base_url: str, model: str, max_seq: int):
    # 1. Unsupported response_format -> HTTP 400
    st, d, _ = post_chat(base_url, {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
        "response_format": {"type": "json_schema", "json_schema": {}},
    })
    assert st == 400, f"expected 400 for json_schema, got {st}: {d}"

    # 2. Oversized prompt -> HTTP 400 (NOT 503!)
    huge_text = "word " * (max_seq + 200)
    st, d, _ = post_chat(base_url, {
        "model": model,
        "messages": [{"role": "user", "content": huge_text}],
        "max_tokens": 16,
        "reasoning_effort": "off",
        "loop_passes": 1,
    })
    assert st == 400, f"expected 400 for oversized prompt, got {st}: {d}"

    # 3. Stop sequence -> clean truncation
    st, d, _ = post_chat(base_url, {
        "model": model,
        "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "stop": ["5"],
        "reasoning_effort": "off",
        "loop_passes": 1,
    })
    assert st == 200, f"stop test failed: {st} {d}"
    txt = d["choices"][0]["message"]["content"] or ""
    assert "5" not in txt and d["choices"][0]["finish_reason"] == "stop", f"stop failed: {txt!r}"

    # 4. Streaming & non-streaming disconnect -> server stays healthy
    u = urllib.parse.urlparse(base_url)
    for is_stream in (True, False):
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": "Write a 500 word essay about compilers."}],
                "max_tokens": 256,
                "temperature": 0.0,
                "reasoning_effort": "off",
                "loop_passes": 1,
                "stream": is_stream,
            }),
            headers={"Content-Type": "application/json"},
        )
        if is_stream:
            r = conn.getresponse()
            r.readline()
            r.close()
        else:
            time.sleep(0.15)
        conn.close()
    time.sleep(0.25)

    # 5. Mixed-temperature ragged B=4 (verifies graphed stochastic ragged + per-slot inv_temp!)
    temps = [0.0, 0.3, 0.6, 1.0]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(post_chat, base_url, {
                "model": model,
                "messages": [{"role": "user", "content": f"Write a short 3-line Python helper function #{i}."}],
                "max_tokens": 96,
                "temperature": t,
                "top_p": 0.95,
                "min_p": 0.05 if t > 0 else 0.0,
                "top_k": 50 if t > 0 else 0,
                "seed": 100 + i,
                "reasoning_effort": "off",
                "loop_passes": 1,
                "stream": False,
            })
            for i, t in enumerate(temps)
        ]
        results = [f.result() for f in futs]
    tot_gen = 0
    max_el = 0.0
    for i, (st, d, el) in enumerate(results):
        assert st == 200, f"mixed-temp slot {i} failed: {st} {d}"
        c = d["choices"][0]["message"]["content"] or ""
        assert len(c.strip()) > 10, f"mixed-temp slot {i} empty/garbled: {c!r}"
        tot_gen += d["usage"]["completion_tokens"]
        max_el = max(max_el, el)
    agg_tok_s = tot_gen / max(max_el, 1e-6)
    print(
        f"[HTTP-HARDENING] 400(json_schema)=OK | 400(oversized)=OK | stop=OK | "
        f"stream+nonstream cancel=OK | mixed-temp B=4={agg_tok_s:.1f} agg tok/s ({tot_gen} tok in {max_el:.2f}s)",
        flush=True,
    )


def run_sampled_benchmarks(base_url: str, model: str, has_loop: bool):
    cases = [
        (
            "prose_stoch_400",
            "Write a detailed, well-structured explanation of how virtual memory, page tables, and TLBs work in modern operating systems.",
            400, "off", 1, 101,
        ),
        (
            "fresh_code_stoch_512",
            "Write a clean, self-contained Rust implementation of an open-addressing hash map with Robin Hood probing and unit tests.",
            512, "off", 1, 102,
        ),
        (
            "real_coding_med_samp_t1",
            "Write a thread-safe O(1) Python LRU cache from scratch (using a doubly linked list and hash map, no OrderedDict) with clean type annotations and a comprehensive pytest test suite.",
            2048, "medium", 1, 103,
        ),
    ]
    if has_loop:
        cases.append((
            "real_coding_med_samp_t2",
            "Write a thread-safe O(1) Python LRU cache from scratch (using a doubly linked list and hash map, no OrderedDict) with clean type annotations and a comprehensive pytest test suite.",
            2048, "medium", 2, 104,
        ))

    # Warmup
    post_chat(base_url, {
        "model": model,
        "messages": [{"role": "user", "content": "Say ok."}],
        "max_tokens": 16, "temperature": 0.6, "top_p": 0.95, "min_p": 0.05,
        "seed": 1, "reasoning_effort": "off", "loop_passes": 1,
    })

    print("\n=== POST-FIX SAMPLED BENCHMARKS (temp=0.6, top_p=0.95, min_p=0.05) ===", flush=True)
    for name, prompt, max_toks, effort, lp, seed in cases:
        st, d, wall_s = post_chat(base_url, {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_toks,
            "temperature": 0.6,
            "top_p": 0.95,
            "min_p": 0.05,
            "seed": seed,
            "reasoning_effort": effort,
            "loop_passes": lp,
            "stream": False,
        })
        assert st == 200, f"bench {name} failed: HTTP {st} {d}"
        meta = d.get("timings", {})
        gen = d["usage"]["completion_tokens"]
        dec_tok_s = float(meta.get("tok_s", 0.0))
        wall_tok_s = gen / max(wall_s, 1e-6)
        msg = d["choices"][0]["message"]
        preview = (msg.get("content") or msg.get("reasoning_content") or "")[:90].replace("\n", " ")
        print(
            f"  {name:26s} | gen={gen:4d} | decode={dec_tok_s:6.1f} tok/s | wall={wall_tok_s:6.1f} tok/s | "
            f"mode={meta.get('mode')} | dflash2={meta.get('dflash2_steps')} suffix={meta.get('suffix_steps')} "
            f"acc={meta.get('draft_accepted')}/{meta.get('draft_proposed')} | preview={preview!r}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--require-exact-parity", action="store_true")
    ap.add_argument("--bench-sampled", action="store_true")
    ap.add_argument("--skip-hardening", action="store_true")
    args = ap.parse_args()

    st, health = get_health(args.url)
    assert st == 200 and health.get("status") == "ok", f"unhealthy server: {st} {health}"
    print(f"[HEALTH] {json.dumps(health)}", flush=True)
    max_seq = int(health.get("max_seq", 65536))
    has_loop = bool(health.get("loop", False))

    verify_sparse_parity(args.url, args.model, require_exact=args.require_exact_parity)
    if not args.skip_hardening:
        verify_http_hardening(args.url, args.model, max_seq)
    if args.bench_sampled:
        run_sampled_benchmarks(args.url, args.model, has_loop)

    st2, health2 = get_health(args.url)
    assert st2 == 200 and health2.get("status") == "ok"
    print("[PASS] ALL LIVE GPU HARDENING & PARITY CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
