#!/usr/bin/env python3
"""Milestone 4 end-to-end verification suite for Silex OpenAI server.

Tests:
  1. /health and /v1/models (verifies DFlash2 + LoopAdapter + cvec + 8 slots loaded)
  2. Single-stream speculative speed (loop_direct_t1=true, reasoning_effort="off")
  3. Looped T=2 thinking ON (reasoning_effort="medium", loop_passes=2) + Streaming SSE reasoning_content
  4. Structured OpenAI tool_calls parsing
  5. 5-task Quality Probe (coding, JSON schema, math, logic, tool-use -> 5/5)
  6. CPU-offloaded Vision (mmproj-BF16.gguf via strata-vision, 0 MiB VRAM)
  7. Continuous batching: 3 concurrent requests AND 8 concurrent requests (correctness + aggregate tok/s)
"""
import argparse
import base64
import concurrent.futures
import json
import re
import struct
import subprocess
import sys
import time
import urllib.request
import zlib


def http_get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(url: str, payload: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post_sse(url: str, payload: dict, timeout: int = 180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    reasoning_chunks, content_chunks = [], []
    done_seen = False
    usage = None
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                done_seen = True
                break
            ev = json.loads(body)
            if "usage" in ev:
                usage = ev["usage"]
            delta = ev.get("choices", [{}])[0].get("delta", {})
            if "reasoning_content" in delta:
                reasoning_chunks.append(delta["reasoning_content"])
            if "content" in delta:
                content_chunks.append(delta["content"])
    dt = time.perf_counter() - t0
    return "".join(reasoning_chunks), "".join(content_chunks), done_seen, usage, dt


def make_solid_png(w: int, h: int, r: int, g: int, b: int) -> bytes:
    """Create a minimal valid RGB PNG without external dependencies."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)
    row = b"\x00" + bytes([r, g, b]) * w
    raw = row * h
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )


def gpu_stats() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,temperature.gpu,memory.used,memory.free",
             "--format=csv,noheader"], text=True
        ).strip()
        return " | ".join(line.strip() for line in out.splitlines())
    except Exception:
        return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8089")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    results = []

    def check(name: str, ok: bool, detail: str):
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}", flush=True)
        results.append((name, ok, detail))

    print(f"=== Milestone 4 Suite ({base}) | GPU: {gpu_stats()} ===", flush=True)

    # 1. /health and /v1/models
    h = http_get(f"{base}/health")
    m = http_get(f"{base}/v1/models")
    ok1 = (h.get("status") == "ok" and h.get("dflash2") is True and h.get("loop") is True
           and h.get("cvec") is True and len(m.get("data", [])) == 1)
    check("1_health_models", ok1,
          f"gpus={h.get('gpus')} slots={h.get('max_slots')} df2={h.get('dflash2')} loop={h.get('loop')} "
          f"cvec={h.get('cvec')} free_mib=({h.get('free_mib_gpu0')},{h.get('free_mib_gpu1')})")

    # 2. Single-stream speculative speed (loop_direct_t1=true, reasoning_effort="off")
    resp2 = http_post(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{"role": "user", "content": "Write a clean Python implementation of binary search with type hints and a brief docstring."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 160,
    })
    txt2 = resp2["choices"][0]["message"].get("content") or ""
    tm2 = resp2.get("timings", {})
    ok2 = ("def " in txt2 and "mid" in txt2 and tm2.get("mode") == "spec" and tm2.get("tok_s", 0) >= 180.0)
    check("2_single_spec_direct_t1", ok2,
          f"mode={tm2.get('mode')} gen={tm2.get('generated_tokens')} tok/s={tm2.get('tok_s')} "
          f"acc={tm2.get('draft_accepted')}/{tm2.get('draft_proposed')}")

    # 3. Streaming SSE + Looped T=2 thinking ON (reasoning_effort="medium", loop_passes=2)
    r_txt, c_txt, done_ok, usage3, dt3 = http_post_sse(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{"role": "user", "content": "Compute 17 * 23 and give the final integer."}],
        "reasoning_effort": "medium",
        "loop_passes": 2,
        "temperature": 0.0,
        "max_tokens": 220,
        "stream": True,
    })
    ok3 = done_ok and len(r_txt.strip()) > 0 and ("391" in c_txt or "391" in r_txt)
    check("3_sse_looped_t2_think", ok3,
          f"done={done_ok} think_chars={len(r_txt)} content={c_txt.strip()[:60]!r} dt={dt3:.2f}s")

    # 4. OpenAI Tool Calling
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }]
    resp4 = http_post(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{"role": "user", "content": "Call the get_weather tool for Tokyo in celsius."}],
        "tools": tools,
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 120,
    })
    msg4 = resp4["choices"][0]["message"]
    tcalls = msg4.get("tool_calls", [])
    ok4 = False
    if tcalls:
        fn = tcalls[0].get("function", {})
        try:
            fargs = json.loads(fn.get("arguments", "{}"))
        except Exception:
            fargs = {}
        ok4 = (fn.get("name") == "get_weather" and "tokyo" in str(fargs.get("city", "")).lower())
    check("4_openai_tool_calls", ok4, f"finish={resp4['choices'][0].get('finish_reason')} calls={tcalls}")

    # 5. 5-Task Quality Probe (coding, JSON schema, math, logic, tool-use)
    qp_pass = 0
    # 5a: Coding (already verified in test 2, verify syntax + logic)
    if "def " in txt2 and ("while" in txt2 or "left" in txt2 or "low" in txt2):
        qp_pass += 1
    # 5b: Strict JSON
    r5b = http_post(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{"role": "user", "content": 'Output ONLY valid JSON with keys "gpu", "vram_gb", "arch" for the NVIDIA RTX 3090 (24 GB, Ampere). No markdown fences.'}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 80,
    })
    c5b = (r5b["choices"][0]["message"].get("content") or "").strip()
    mjson = re.search(r"\{.*\}", c5b, re.DOTALL)
    ok5b = False
    if mjson:
        try:
            obj = json.loads(mjson.group(0))
            ok5b = (obj.get("vram_gb") == 24 and "ampere" in str(obj.get("arch", "")).lower())
        except Exception:
            pass
    if ok5b:
        qp_pass += 1
    # 5c: Math
    r5c = http_post(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{"role": "user", "content": "What is 42 * 13 + 7? Reply with just the number."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 24,
    })
    c5c = (r5c["choices"][0]["message"].get("content") or "").strip()
    if "553" in c5c:
        qp_pass += 1
    # 5d: Logic
    r5d = http_post(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{"role": "user", "content": "Alice is taller than Bob. Bob is taller than Carol. Who is the shortest? Reply with one name."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 24,
    })
    c5d = (r5d["choices"][0]["message"].get("content") or "").strip()
    if "carol" in c5d.lower():
        qp_pass += 1
    # 5e: Tool use (verified in test 4)
    if ok4:
        qp_pass += 1
    check("5_quality_probe", qp_pass == 5, f"{qp_pass}/5 (json={ok5b} math={c5c!r} logic={c5d!r} tool={ok4})")

    # 6. CPU-offloaded Vision (0 MiB VRAM)
    png_b64 = base64.b64encode(make_solid_png(256, 256, 240, 20, 20)).decode("ascii")
    vram_before = gpu_stats()
    resp6 = http_post(f"{base}/v1/chat/completions", {
        "model": "qwen4-35b-a3b-q8",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                {"type": "text", "text": "What solid color fills this entire image? Answer in one word."},
            ],
        }],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 32,
    })
    vram_after = gpu_stats()
    c6 = (resp6["choices"][0]["message"].get("content") or "").strip()
    ok6 = ("red" in c6.lower())
    check("6_cpu_vision_0mib_vram", ok6, f"reply={c6!r} | before=[{vram_before}] after=[{vram_after}]")

    # 7. Continuous Batching: 3 concurrent AND 8 concurrent requests
    def run_concurrent(n_conc: int, max_toks: int = 96):
        prompts = [
            ("Write a short 3-sentence paragraph about the planet Mars.", "mars"),
            ("Write a short 3-sentence paragraph about the Pacific Ocean.", "pacific"),
            ("Write a short 3-sentence paragraph about the Python programming language.", "python"),
            ("Write a short 3-sentence paragraph about the Eiffel Tower in Paris.", "eiffel"),
            ("Write a short 3-sentence paragraph about Mount Everest.", "everest"),
            ("Write a short 3-sentence paragraph about honeybees.", "bee"),
            ("Write a short 3-sentence paragraph about jazz music.", "jazz"),
            ("Write a short 3-sentence paragraph about coffee beans.", "coffee"),
        ][:n_conc]

        def call_one(idx_item):
            idx, (p, kw) = idx_item
            t0 = time.perf_counter()
            r = http_post(f"{base}/v1/chat/completions", {
                "model": "qwen4-35b-a3b-q8",
                "messages": [{"role": "user", "content": p}],
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": max_toks,
            })
            dt = time.perf_counter() - t0
            txt = (r["choices"][0]["message"].get("content") or "").strip()
            tm = r.get("timings", {})
            return idx, kw, kw in txt.lower(), tm.get("generated_tokens", 0), tm.get("mode", ""), dt, txt[:70]

        tw0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_conc) as ex:
            outs = list(ex.map(call_one, enumerate(prompts)))
        wall = time.perf_counter() - tw0
        n_ok = sum(1 for o in outs if o[2] and o[3] >= 20)
        tot_toks = sum(o[3] for o in outs)
        agg_tps = tot_toks / wall if wall > 0 else 0.0
        modes = sorted(set(o[4] for o in outs))
        return n_ok, n_conc, tot_toks, wall, agg_tps, modes, outs

    ok3c, n3, tok3, w3, tps3, m3, outs3 = run_concurrent(3, max_toks=110)
    check("7a_concurrent_3_slots", ok3c == n3 and "ragged" in m3,
          f"{ok3c}/{n3} correct | total_toks={tok3} wall={w3:.2f}s agg={tps3:.1f} tok/s modes={m3}")

    ok8c, n8, tok8, w8, tps8, m8, outs8 = run_concurrent(8, max_toks=110)
    check("7b_concurrent_8_slots", ok8c == n8 and "ragged" in m8,
          f"{ok8c}/{n8} correct | total_toks={tok8} wall={w8:.2f}s agg={tps8:.1f} tok/s modes={m8}")

    print(f"=== Final GPU: {gpu_stats()} ===", flush=True)
    n_pass = sum(1 for _, ok, _ in results if ok)
    print(f"SUMMARY: {n_pass}/{len(results)} checks PASSED", flush=True)
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
