#!/usr/bin/env python3
"""End-to-end live HTTP/SSE verification for Silex Muse-Glimmer-1.5-30B-NVFP4 server.

Tests against a running `server/server.py` backed by `build/silex-glimmer-daemon`:
  1. GET /health & GET /v1/models
  2. Non-streaming chat completion with reasoning_effort="low" (verifies reasoning_content + content split)
  3. Streaming SSE chat completion with T=0.6 stochastic DFlash-2 (verifies zero special-token leakage)
  4. Native <atem:function_calls> OpenAI tool calling (verifies tool_calls & finish_reason="tool_calls")
  5. Concurrent multi-slot ragged batching (4 parallel requests)
"""
import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import zlib


def req_json(url: str, body: dict | None = None, timeout: int = 120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def req_sse(url: str, body: dict, timeout: int = 120):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    r_parts, c_parts, tc_parts = [], [], []
    last_chunk = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            last_chunk = chunk
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("reasoning_content"):
                r_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                c_parts.append(delta["content"])
            if delta.get("tool_calls"):
                tc_parts.extend(delta["tool_calls"])
    return "".join(r_parts), "".join(c_parts), tc_parts, last_chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b-nvfp4")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    # 1. Health & models
    st, health = req_json(f"{base}/health")
    assert st == 200 and health.get("status") == "ok", f"bad health: {health}"
    assert health.get("arch") == "muse_glimmer", f"expected arch=muse_glimmer, got {health}"
    print(f"[PASS] /health: gpus={health.get('gpus')} dflash2={health.get('dflash2')} max_seq={health.get('max_seq')} max_slots={health.get('max_slots')}")

    st, models = req_json(f"{base}/v1/models")
    assert st == 200 and models["data"][0]["id"] == args.model
    print(f"[PASS] /v1/models: {models['data'][0]['id']}")

    # 2. Non-streaming chat completion (reasoning_effort="low", T=0)
    t0 = time.monotonic()
    st, r2 = req_json(f"{base}/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 128,
        "stream": False,
    })
    dt2 = (time.monotonic() - t0) * 1000
    msg2 = r2["choices"][0]["message"]
    content2 = msg2.get("content") or ""
    reason2 = msg2.get("reasoning_content") or ""
    assert "Paris" in content2, f"expected Paris in content: {msg2}"
    for bad in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"):
        assert bad not in content2 and bad not in reason2, f"special token leaked: {msg2}"
    print(f"[PASS] Non-streaming (low, T=0): {dt2:.0f} ms | reason={reason2[:60]!r} | content={content2!r} | timings={r2.get('timings')}")

    # 3. Streaming SSE with T=0.6 stochastic DFlash-2
    t0 = time.monotonic()
    r_txt, c_txt, _, last_c = req_sse(f"{base}/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Write a 5-line Python function to compute Fibonacci numbers iteratively."}],
        "reasoning_effort": "low",
        "temperature": 0.6,
        "top_p": 0.95,
        "min_p": 0.05,
        "seed": 42,
        "max_tokens": 256,
        "stream": True,
    })
    dt3 = (time.monotonic() - t0) * 1000
    assert "def " in c_txt, f"expected Python def in streamed content: {c_txt!r}"
    for bad in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"):
        assert bad not in c_txt and bad not in r_txt, f"special token leaked in SSE: {r_txt!r} / {c_txt!r}"
    tim3 = (last_c or {}).get("timings", {})
    print(f"[PASS] Streaming SSE (T=0.6): {dt3:.0f} ms | {tim3.get('predicted_per_second')} tok/s | len(reason)={len(r_txt)} len(content)={len(c_txt)}")

    # 4. Native <atem:function_calls> OpenAI tool calling
    st, r4 = req_json(f"{base}/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Check the current weather in Tokyo in celsius."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": False,
    })
    ch4 = r4["choices"][0]
    tcs4 = ch4["message"].get("tool_calls") or []
    assert ch4["finish_reason"] == "tool_calls" and len(tcs4) >= 1, f"expected tool_calls, got: {ch4}"
    assert tcs4[0]["function"]["name"] == "get_weather", f"wrong tool name: {tcs4}"
    args4 = json.loads(tcs4[0]["function"]["arguments"])
    assert "tokyo" in str(args4.get("city", "")).lower(), f"wrong tool args: {args4}"
    print(f"[PASS] Tool calling (<atem:function_calls>): {tcs4[0]['function']}")

    # 5. Concurrent multi-slot ragged batching (4 simultaneous requests)
    prompts = [
        "List 3 primary colors.",
        "What is 17 * 23? Show only the number.",
        "Name the largest planet in our solar system.",
        "Write one haiku about GPUs.",
    ]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(req_json, f"{base}/v1/chat/completions", {
                "model": args.model,
                "messages": [{"role": "user", "content": p}],
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 64,
                "stream": False,
            })
            for p in prompts
        ]
        results = [f.result() for f in futs]
    dt5 = (time.monotonic() - t0) * 1000
    tot_tok = sum(r[1]["usage"]["completion_tokens"] for r in results)
    for idx, (s, r) in enumerate(results):
        assert s == 200 and (r["choices"][0]["message"].get("content") or "").strip(), f"bad concurrent resp {idx}: {r}"
    print(f"[PASS] Concurrent B=4 ragged batch: {tot_tok} tok in {dt5:.0f} ms -> {tot_tok*1000.0/dt5:.1f} agg tok/s")

    # 6. Multi-turn Prefix/KV Cache reuse
    sys_msg = (
        "You are a concise technical assistant. Remember these rules:\n"
        + "\n".join(f"Rule {i}: Always verify edge cases and invariants carefully." for i in range(1, 140))
    )
    t0 = time.monotonic()
    s, r_cold = req_json(f"{base}/v1/chat/completions", {
        "model": args.model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "What is 6 * 7? Answer with only the number."},
        ],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": False,
    })
    assert s == 200 and "42" in (r_cold["choices"][0]["message"].get("content") or ""), f"cold prefix failed: {r_cold}"
    t_cold = (r_cold.get("timings") or {}).get("prefill_ms", (time.monotonic() - t0) * 1000)

    t0 = time.monotonic()
    s, r_hit = req_json(f"{base}/v1/chat/completions", {
        "model": args.model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "What is 8 * 9? Answer with only the number."},
        ],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": False,
    })
    assert s == 200 and "72" in (r_hit["choices"][0]["message"].get("content") or ""), f"hit prefix failed: {r_hit}"
    t_hit = (r_hit.get("timings") or {}).get("prefill_ms", (time.monotonic() - t0) * 1000)
    cached = r_hit["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= 1000, f"expected the shared system prompt to be cached, got {cached}"
    assert r_hit["timings"]["prefilled_tokens"] == r_hit["usage"]["prompt_tokens"] - cached
    print(f"[PASS] Prefix/KV cache reuse: cold prefill={t_cold:.1f} ms -> hit prefill={t_hit:.1f} ms ({t_cold/max(t_hit,0.1):.1f}x)")

    # 7. Native Zero-Dependency Vision (pure-Python PNG -> data: URI -> silex-glimmer-vision -> GlimmerEngine)
    def make_split_png(w: int = 168, h: int = 112) -> bytes:
        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        rows = bytearray()
        for _y in range(h):
            rows.append(0)
            for x in range(w):
                if x < w // 2:
                    rows.extend((235, 25, 25))   # vivid red left half
                else:
                    rows.extend((25, 65, 235))   # vivid blue right half
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(rows), 6))
            + chunk(b"IEND", b"")
        )

    b64_png = base64.b64encode(make_split_png()).decode("ascii")
    s, r_vis = req_json(f"{base}/v1/chat/completions", {
        "model": args.model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                {"type": "text", "text": "What two colors are shown on the left and right halves of this image? Reply briefly."},
            ],
        }],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 48,
        "stream": False,
    })
    assert s == 200, f"vision request failed ({s}): {r_vis}"
    v_txt = (r_vis["choices"][0]["message"].get("content") or "").strip()
    assert "red" in v_txt.lower() and "blue" in v_txt.lower(), f"unexpected vision description: {v_txt!r}"
    print(f"[PASS] Multimodal Vision: {v_txt!r}")
    print("\nALL LIVE HTTP/SSE GLIMMER TESTS PASSED!")


if __name__ == "__main__":
    main()
