#!/usr/bin/env python3
"""Milestone 5 end-to-end verification for 1x RTX 3090 (GPU 1) UD-IQ4_XS OpenAI server."""
import argparse
import base64
import json
import re
import struct
import subprocess
import sys
import urllib.request
import zlib


def http_get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(url: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def make_solid_png(w: int, h: int, r: int, g: int, b: int) -> bytes:
    def ck(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = (b"\x00" + bytes([r, g, b]) * w) * h
    return b"\x89PNG\r\n\x1a\n" + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ck(b"IDAT", zlib.compress(raw)) + ck(b"IEND", b"")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8090")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    h = http_get(f"{base}/health")
    print("[1] health:", h, flush=True)
    assert h["gpus"] == 1 and h["gpu_id"] == 1 and h["dflash2"] is True and h["cvec"] is True

    # 2. Wide-64 Suffix + DFlash2 copy-edit on 1x RTX 3090
    code_src = (
        "class RingBuffer:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.buf = [None] * cap\n"
        "        self.head = 0\n"
        "        self.tail = 0\n"
        "        self.size = 0\n"
        "    def push(self, item):\n"
        "        self.buf[self.tail] = item\n"
        "        self.tail = (self.tail + 1) % self.cap\n"
        "        if self.size < self.cap: self.size += 1\n"
        "        else: self.head = (self.head + 1) % self.cap\n"
        "    def pop(self):\n"
        "        if self.size == 0: return None\n"
        "        val = self.buf[self.head]\n"
        "        self.head = (self.head + 1) % self.cap\n"
        "        self.size -= 1\n"
        "        return val\n"
    )
    r_ce = http_post(f"{base}/v1/chat/completions", {
        "model": "silex-iq4xs-1gpu",
        "messages": [{"role": "user", "content": f"Reprint the exact Python class below unchanged, only adding a __len__(self) method returning self.size at the end:\n\n{code_src}"}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 220,
    })
    print("[2] copyedit_1gpu:", r_ce["timings"], flush=True)
    assert "__len__" in (r_ce["choices"][0]["message"].get("content") or "")

    # 3. 5/5 Quality Probe on 1x RTX 3090
    r_j = http_post(f"{base}/v1/chat/completions", {
        "model": "silex-iq4xs-1gpu",
        "messages": [{"role": "user", "content": 'Output ONLY valid JSON with keys "gpu", "vram_gb", "arch" for NVIDIA RTX 3090 (24 GB, Ampere).'}],
        "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 64,
    })
    obj = json.loads(re.search(r"\{.*\}", r_j["choices"][0]["message"]["content"], re.DOTALL).group(0))
    assert obj["vram_gb"] == 24

    r_m = http_post(f"{base}/v1/chat/completions", {
        "model": "silex-iq4xs-1gpu",
        "messages": [{"role": "user", "content": "What is 42 * 13 + 7? Reply with just the number."}],
        "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 16,
    })
    assert "553" in r_m["choices"][0]["message"]["content"]

    r_l = http_post(f"{base}/v1/chat/completions", {
        "model": "silex-iq4xs-1gpu",
        "messages": [{"role": "user", "content": "Alice is taller than Bob. Bob is taller than Carol. Who is the shortest? Reply with one name."}],
        "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 16,
    })
    assert "carol" in r_l["choices"][0]["message"]["content"].lower()

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    r_t = http_post(f"{base}/v1/chat/completions", {
        "model": "silex-iq4xs-1gpu",
        "messages": [{"role": "user", "content": "Call the get_weather tool for Tokyo."}],
        "tools": tools, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 64,
    })
    assert r_t["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    print("[3] quality_probe_1gpu: 5/5 PASS (code_copyedit, json, math=553, logic=Carol, tool=get_weather)", flush=True)

    # 4. CPU Vision (0 MiB VRAM) on bright green image
    b64 = base64.b64encode(make_solid_png(256, 256, 20, 220, 40)).decode("ascii")
    r_v = http_post(f"{base}/v1/chat/completions", {
        "model": "silex-iq4xs-1gpu",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "What solid color fills this entire image? Answer in one word."},
        ]}],
        "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 16,
    })
    vc = r_v["choices"][0]["message"]["content"].strip()
    print("[4] cpu_vision_1gpu:", repr(vc), flush=True)
    assert "green" in vc.lower()

    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()
    print("[5] live_nvidia_smi:", " | ".join(smi.splitlines()), flush=True)
    print("M5_HTTP_SUITE: ALL PASSED!", flush=True)


if __name__ == "__main__":
    main()
