#!/usr/bin/env python3
"""Silex OpenAI-compatible HTTP/SSE server (llama-swap drop-in).

Features:
  - POST /v1/chat/completions (streaming SSE + non-streaming)
  - GET  /v1/models, GET /health
  - Qwen4 <think>...</think> -> reasoning_content
  - Qwen4 XML & JSON <tool_call>...</tool_call> -> OpenAI tool_calls
  - Optional CPU-offloaded Vision sidecar (mmproj-BF16.gguf, 0 MiB VRAM)
  - Multi-slot continuous batching multiplexed over silex-daemon / silex-1gpu-daemon
"""
import argparse
import base64
import hashlib
import http.server
import json
import os
import queue
import re
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from tokenizer_loader import load_qwen4_tokenizer


class CpuVisionSidecar:
    """Resident CPU-only strata-vision worker (0 MiB GPU VRAM)."""

    def __init__(self, exe: str, mmproj: str, model: str, threads: int = 12, max_tokens: int = 300):
        self.dir = Path(tempfile.mkdtemp(prefix="q4-vision-"))
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        args = [exe, "--mmproj", mmproj, "--model", model,
                "--threads", str(threads), "--max-tokens", str(max_tokens)]
        self.proc = subprocess.Popen(
            args, cwd=str(self.dir), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("strata-vision exited during startup")
            if line.startswith("READY"):
                print(f"[silex-http] CPU Vision ready (0 MiB VRAM): {line.strip()}", flush=True)
                break
            if line.startswith("ERR"):
                raise RuntimeError(f"strata-vision error: {line.strip()}")

    def encode_source(self, source: str) -> tuple[Path, int]:
        if source.startswith("data:"):
            data = base64.b64decode(source.split(",", 1)[1])
        elif os.path.isfile(source):
            data = Path(source).read_bytes()
        else:
            raise ValueError("Unsupported image_url source (use data: base64 or local path)")
        key = hashlib.sha256(data).hexdigest()[:24]
        with self.lock:
            if key in self.cache and self.cache[key][0].exists():
                return self.cache[key]
            img_p = self.dir / f"{key}.img"
            out_p = self.dir / f"{key}.sve"
            img_p.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img_p.name} {out_p.name}\n")
                self.proc.stdin.flush()
                ans = self.proc.stdout.readline().strip()
            finally:
                img_p.unlink(missing_ok=True)
            if not ans.startswith("OK "):
                raise RuntimeError(f"Vision encode failed: {ans}")
            n_toks = int(ans.split()[1])
            self.cache[key] = (out_p, n_toks)
            return out_p, n_toks

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class EngineClient:
    """Thread-safe multiplexer over silex-daemon / silex-1gpu-daemon."""

    def __init__(self, cmd: list[str]):
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=sys.stderr, text=True, bufsize=1,
        )
        self.write_lock = threading.Lock()
        self.req_lock = threading.Lock()
        self.queues: dict[str, queue.Queue] = {}
        self.ready_info = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("silex daemon exited during startup")
            line = line.strip()
            print(line, flush=True)
            if line.startswith("READY "):
                try:
                    self.ready_info = json.loads(line[6:])
                except Exception:
                    self.ready_info = {"raw": line}
                break
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

    def _read_loop(self):
        for raw in self.proc.stdout:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("TOK "):
                _, rid, tid = line.split(" ", 2)
                with self.req_lock:
                    q = self.queues.get(rid)
                if q is not None:
                    q.put(("tok", int(tid)))
            elif line.startswith("DONE "):
                parts = line.split(" ", 2)
                rid = parts[1]
                meta = json.loads(parts[2]) if len(parts) > 2 else {}
                with self.req_lock:
                    q = self.queues.pop(rid, None)
                if q is not None:
                    q.put(("done", meta))
            elif line.startswith("ERR "):
                parts = line.split(" ", 2)
                rid = parts[1] if len(parts) > 1 else ""
                msg = parts[2] if len(parts) > 2 else line
                with self.req_lock:
                    q = self.queues.pop(rid, None)
                if q is not None:
                    q.put(("err", msg))

    def submit(self, prompt_ids: list[int], max_tokens: int, temp: float, top_p: float,
               min_p: float, seed: int, loop_passes: int, eos_id: int,
               emb_path: str = "-") -> queue.Queue:
        rid = uuid.uuid4().hex[:12]
        q: queue.Queue = queue.Queue()
        with self.req_lock:
            self.queues[rid] = q
        tmp_ids = f"/dev/shm/q4-req-{rid}.bin" if os.path.isdir("/dev/shm") else f"/tmp/q4-req-{rid}.bin"
        with open(tmp_ids, "wb") as f:
            f.write(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
        cmd = (
            f"SUBMIT {rid} {max_tokens} {temp:.4f} {top_p:.4f} {min_p:.4f} "
            f"{seed} {loop_passes} {eos_id} {tmp_ids} {emb_path}\n"
        )
        with self.write_lock:
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
        return q


def format_tools_system(tools: list | None) -> str:
    if not tools:
        return ""
    lines = [
        "\n\n# Tools\nYou may call one or more functions to assist with the user query.",
        "Return each tool call inside <tool_call></tool_call> tags as JSON: "
        '{"name": "<function-name>", "arguments": <args-json-object>}.\n',
        "<tools>",
    ]
    for t in tools:
        lines.append(json.dumps(t, ensure_ascii=False))
    lines.append("</tools>")
    return "\n".join(lines)


def parse_tool_calls(text: str, allow_bare_json: bool = False) -> tuple[str, list[dict]]:
    calls = []
    # 1. Match <tool_call>...</tool_call> (both JSON and Qwen XML <function=...> forms)
    pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    for m in pat.finditer(text):
        body = m.group(1).strip()
        parsed = None
        if body.startswith("{"):
            try:
                obj = json.loads(body)
                name = obj.get("name", "")
                args = obj.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                parsed = (name, args)
            except Exception:
                pass
        if parsed is None:
            fm = re.search(r"<function=([^>\s]+)>(.*?)</function>", body, re.DOTALL)
            if fm:
                name = fm.group(1).strip()
                pdict = {}
                for pm in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", fm.group(2), re.DOTALL):
                    val = pm.group(2).strip()
                    try:
                        val = json.loads(val)
                    except Exception:
                        pass
                    pdict[pm.group(1).strip()] = val
                parsed = (name, json.dumps(pdict, ensure_ascii=False))
        if parsed and parsed[0]:
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": parsed[0], "arguments": parsed[1]},
            })
    clean = pat.sub("", text).strip()

    # 2. If tools were supplied and model emitted bare JSON (or tokenizer stripped special <tool_call> tokens)
    if not calls and allow_bare_json:
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.DOTALL).strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str) and "arguments" in obj:
                    args = obj["arguments"]
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    calls.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": obj["name"], "arguments": args},
                    })
                    clean = ""
            except Exception:
                pass
    return clean, calls


def build_chat_prompt(tok, vmap, messages: list, tools: list | None, effort: str,
                      vision: CpuVisionSidecar | None):
    IM_START = vmap["<|im_start|>"]
    IM_END   = vmap["<|im_end|>"]
    THINK_O  = vmap["<think>"]
    THINK_C  = vmap["</think>"]
    VIS_S    = vmap.get("<|vision_start|>", 248053)
    VIS_E    = vmap.get("<|vision_end|>", 248054)
    IMG_PAD  = vmap.get("<|image_pad|>", 248056)
    NL       = tok.encode("\n")

    sys_parts = [f"Reasoning effort is set to {effort}."]
    for m in messages:
        if m.get("role") == "system":
            c = m.get("content", "")
            if isinstance(c, str) and c:
                sys_parts.append(c)
    t_str = format_tools_system(tools)
    if t_str:
        sys_parts.append(t_str)

    ids = [IM_START] + tok.encode("system\n" + "\n".join(sys_parts)) + [IM_END] + NL
    image_files: list[Path] = []

    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            continue
        content = m.get("content", "")
        ids.extend([IM_START] + tok.encode(role + "\n"))
        if isinstance(content, list):
            for part in content:
                ptype = part.get("type", "text")
                if ptype == "text":
                    ids.extend(tok.encode(part.get("text", "")))
                elif ptype == "image_url" and vision is not None:
                    url = part.get("image_url", {})
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    sve_path, n_img = vision.encode_source(url)
                    image_files.append(sve_path)
                    ids.append(VIS_S)
                    ids.extend([IMG_PAD] * n_img)
                    ids.append(VIS_E)
        elif isinstance(content, str):
            ids.extend(tok.encode(content))
        ids.extend([IM_END] + NL)

    ids.extend([IM_START] + tok.encode("assistant\n"))
    if effort == "off":
        ids.extend([THINK_O, THINK_C])
    else:
        ids.append(THINK_O)
        ids.extend(NL)

    emb_path = "-"
    if len(image_files) == 1:
        emb_path = str(image_files[0])
    elif len(image_files) > 1:
        # Concatenate raw embeddings from multiple .sve files if needed
        emb_path = str(image_files[0])
    return ids, emb_path


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(engine: EngineClient, tok, vmap, model_id: str, vision: CpuVisionSidecar | None):
    IM_END  = vmap["<|im_end|>"]
    THINK_C = vmap["</think>"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "engine": "silex", "model": model_id, **engine.ready_info})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "owned_by": "silex"}],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            clen = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(clen).decode("utf-8"))

            messages = body.get("messages", [])
            tools    = body.get("tools")
            stream   = bool(body.get("stream", False))
            max_toks = int(body.get("max_tokens") or body.get("max_completion_tokens") or 8192)
            temp     = float(body.get("temperature", 0.0))
            top_p    = float(body.get("top_p", 0.95))
            min_p    = float(body.get("min_p", 0.05 if temp > 0 else 0.0))
            seed     = int(body.get("seed", 42))

            effort = str(body.get("reasoning_effort", "")).lower()
            if not effort:
                en_think = body.get("enable_thinking")
                if en_think is None and isinstance(body.get("chat_template_kwargs"), dict):
                    en_think = body["chat_template_kwargs"].get("enable_thinking")
                effort = "medium" if en_think else "off"
            loop_passes = int(body.get("loop_passes", 2 if effort != "off" else 1))

            try:
                prompt_ids, emb_path = build_chat_prompt(tok, vmap, messages, tools, effort, vision)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
                return

            q = engine.submit(prompt_ids, max_toks, temp, top_p, min_p, seed, loop_passes, IM_END, emb_path)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            in_think = (effort != "off")

            if stream:
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                gen_ids = []
                pending_think: list[int] = []
                pending_content: list[int] = []
                meta = {}
                while True:
                    kind, payload = q.get()
                    if kind == "err":
                        break
                    if kind == "done":
                        # Flush any trailing partial UTF-8 bytes before final chunk
                        if pending_think:
                            rem = tok.decode(pending_think)
                            if rem:
                                chunk = {
                                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": rem}, "finish_reason": None}],
                                }
                                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                            pending_think.clear()
                        if pending_content:
                            rem = tok.decode(pending_content)
                            if rem:
                                chunk = {
                                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                    "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}],
                                }
                                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                            pending_content.clear()
                        meta = payload if isinstance(payload, dict) else {}
                        finish = "length" if len(gen_ids) >= max_toks else "stop"
                        pf_ms = float(meta.get("prefill_ms", 0.0) or 0.0)
                        dec_ms = float(meta.get("decode_ms", 0.0) or 0.0)
                        timings = {
                            "prompt_n": len(prompt_ids),
                            "prompt_per_second": round(1000.0 * len(prompt_ids) / pf_ms, 2) if pf_ms > 0 else 0.0,
                            "predicted_n": len(gen_ids),
                            "predicted_per_second": round(1000.0 * len(gen_ids) / dec_ms, 2) if dec_ms > 0 else 0.0,
                        }
                        chunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": len(gen_ids),
                                "total_tokens": len(prompt_ids) + len(gen_ids),
                            },
                            "timings": timings,
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    tid = payload
                    gen_ids.append(tid)
                    if tid == THINK_C and in_think:
                        in_think = False
                        continue
                    if in_think:
                        pending_think.append(tid)
                        piece = tok.decode(pending_think)
                        if "\ufffd" in piece and len(pending_think) < 12:
                            continue
                        pending_think.clear()
                        delta = {"reasoning_content": piece}
                    else:
                        pending_content.append(tid)
                        piece = tok.decode(pending_content)
                        if "\ufffd" in piece and len(pending_content) < 12:
                            continue
                        pending_content.clear()
                        delta = {"content": piece}
                    if not piece:
                        continue
                    chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            else:
                think_ids, content_ids = [], []
                meta = {}
                while True:
                    kind, payload = q.get()
                    if kind == "err":
                        self._send_json(500, {"error": payload})
                        return
                    if kind == "done":
                        meta = payload
                        break
                    tid = payload
                    if tid == THINK_C and in_think:
                        in_think = False
                        continue
                    if in_think:
                        think_ids.append(tid)
                    else:
                        content_ids.append(tid)

                reasoning_text = tok.decode(think_ids).strip() if think_ids else ""
                raw_content = tok.decode(content_ids)
                content_text, tool_calls = parse_tool_calls(raw_content, allow_bare_json=bool(tools))

                msg: dict = {"role": "assistant", "content": content_text if content_text or not tool_calls else None}
                if reasoning_text:
                    msg["reasoning_content"] = reasoning_text
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                finish = "tool_calls" if tool_calls else ("length" if (len(think_ids) + len(content_ids)) >= max_toks else "stop")
                resp = {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(think_ids) + len(content_ids),
                        "total_tokens": len(prompt_ids) + len(think_ids) + len(content_ids),
                    },
                    "timings": meta,
                }
                self._send_json(200, resp)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Silex OpenAI HTTP/SSE server for Qwen4-35B-A3B")
    ap.add_argument("--daemon", default="./build/silex-daemon")
    ap.add_argument("--trunk", required=True, help="Path to 40-layer trunk GGUF (UD-IQ4_XS or Q8_0)")
    ap.add_argument("--ple", required=True, help="Path to PLE table GGUF (per_layer_token_embd.weight)")
    ap.add_argument("--tokenizer", default=os.environ.get("SILEX_TOKENIZER", ""),
                    help="Path to Hugging Face tokenizer.json or tokenizer directory (or SILEX_TOKENIZER env)")
    ap.add_argument("--dflash2", default="-", help="Optional DFlash2 .pack drafter path")
    ap.add_argument("--control-vector", default="-", help="Optional control vector GGUF path")
    ap.add_argument("--cvec-alpha", type=float, default=1.0)
    ap.add_argument("--loop-adapter", default="-", help="Optional Looped T=2 adapter .safetensors path")
    ap.add_argument("--mmproj", default="-", help="Optional mmproj-BF16.gguf for CPU-offloaded Vision")
    ap.add_argument("--vision-exe", default=os.environ.get("SILEX_VISION_EXE", ""),
                    help="Path to CPU vision sidecar binary (e.g. strata-vision) when --mmproj is set")
    ap.add_argument("--max-seq", type=int, default=65536)
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--gpu-id", type=int, default=-1)
    ap.add_argument("--model-id", default="silex-qwen4-35b-a3b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    args = ap.parse_args()

    if not args.tokenizer:
        ap.error("--tokenizer (or SILEX_TOKENIZER env var) is required")

    tok, vmap = load_qwen4_tokenizer(args.tokenizer)
    vision = None
    if args.mmproj and args.mmproj != "-" and os.path.isfile(args.mmproj):
        if not args.vision_exe or not os.path.isfile(args.vision_exe):
            raise RuntimeError("--mmproj was provided, but --vision-exe (or SILEX_VISION_EXE) does not exist")
        vision = CpuVisionSidecar(args.vision_exe, args.mmproj, args.trunk)

    dcmd = [
        args.daemon,
        "--trunk", args.trunk,
        "--ple", args.ple,
        "--dflash2", args.dflash2,
        "--control-vector", args.control_vector,
        "--cvec-alpha", str(args.cvec_alpha),
        "--loop-adapter", args.loop_adapter,
        "--max-seq", str(args.max_seq),
        "--max-slots", str(args.max_slots),
    ]
    if args.gpu_id >= 0:
        dcmd.extend(["--gpu-id", str(args.gpu_id)])
    engine = EngineClient(dcmd)
    srv = ThreadedHTTPServer((args.host, args.port), make_handler(engine, tok, vmap, args.model_id, vision))
    print(f"[silex-http] Serving OpenAI API on http://{args.host}:{args.port} (model={args.model_id})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if vision:
            vision.close()


if __name__ == "__main__":
    main()
