#!/usr/bin/env python3
"""Silex OpenAI-compatible HTTP/SSE server (llama-swap drop-in).

Features:
  - POST /v1/chat/completions (streaming SSE + non-streaming)
  - GET  /v1/models, GET /health (returns HTTP 503 if daemon exits)
  - Qwen4 <think>...</think> -> reasoning_content
  - Qwen4 XML & JSON <tool_call>...</tool_call> -> OpenAI tool_calls (streaming + non-streaming)
  - Multi-turn assistant tool_calls & role=="tool" history preservation
  - Optional CPU-offloaded Vision sidecar (mmproj-BF16.gguf, 0 MiB VRAM), single & multi-image SVE1
  - Multi-slot continuous batching multiplexed over silex-daemon / silex-1gpu-daemon with CANCEL on disconnect
"""
import argparse
import base64
import hashlib
import hmac
import http.server
import json
import os
import queue
import re
import secrets
import select
import signal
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
from glimmer_chat import (
    GlimmerStreamRouter,
    build_glimmer_chat_prompt,
    build_glimmer_multimodal_prompt,
    normalize_glimmer_effort,
)


MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap on HTTP JSON bodies
MAX_IMAGE_BYTES = 16 * 1024 * 1024         # 16 MiB cap on decoded image payloads
MAX_VISION_CACHE_ENTRIES = 64


class CpuVisionSidecar:
    """Resident CPU-only vision sidecar worker (0 MiB GPU VRAM)."""

    def __init__(self, exe: str, mmproj: str, model: str, threads: int = 12, max_tokens: int = 300):
        self.dir = Path(tempfile.mkdtemp(prefix="q4-vision-"))
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        args = [str(Path(exe).resolve()), "--mmproj", str(Path(mmproj).resolve()),
                "--model", str(Path(model).resolve()),
                "--threads", str(threads), "--max-tokens", str(max_tokens)]
        self.proc = subprocess.Popen(
            args, cwd=str(self.dir), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("vision sidecar exited during startup")
            if line.startswith("READY"):
                print(f"[silex-http] CPU Vision ready (0 MiB VRAM): {line.strip()}", flush=True)
                break
            if line.startswith("ERR"):
                raise RuntimeError(f"vision sidecar error: {line.strip()}")

    def encode_source(self, source: str) -> tuple[Path, int]:
        if source.startswith("data:"):
            comma = source.find(",")
            if comma < 0:
                raise ValueError("Malformed data: image_url URI")
            b64_part = source[comma + 1:]
            if len(b64_part) > (MAX_IMAGE_BYTES * 4) // 3 + 16:
                raise ValueError("Image payload exceeds maximum allowed size")
            data = base64.b64decode(b64_part)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError("Image payload exceeds maximum allowed size")
        elif os.environ.get("SILEX_ALLOW_LOCAL_IMAGE_PATHS") == "1" and os.path.isfile(source):
            p = Path(source).resolve()
            root = os.environ.get("SILEX_LOCAL_IMAGE_ROOT", "").strip()
            if root:
                root_p = Path(root).resolve()
                try:
                    p.relative_to(root_p)
                except ValueError:
                    raise ValueError("Local image path is outside SILEX_LOCAL_IMAGE_ROOT")
            if p.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Image file exceeds maximum allowed size")
            data = p.read_bytes()
        else:
            raise ValueError(
                "Unsupported image_url source (only data: base64 URIs are allowed by default; "
                "set SILEX_ALLOW_LOCAL_IMAGE_PATHS=1 to allow local file paths)"
            )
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
            while len(self.cache) >= MAX_VISION_CACHE_ENTRIES:
                old_k, (old_p, _) = next(iter(self.cache.items()))
                self.cache.pop(old_k, None)
                old_p.unlink(missing_ok=True)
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


class GlimmerVisionSidecar(CpuVisionSidecar):
    """Zero-dependency CUDA vision sidecar for Muse-Glimmer-1.5-30B-NVFP4 (lazy VRAM load)."""

    def __init__(self, exe: str, model_dir: str, gpu_id: int = 0, max_tokens: int = 4096, lazy: bool = True):
        self.dir = Path(tempfile.mkdtemp(prefix="glimmer-vision-"))
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        args = [str(Path(exe).resolve()), "--model", str(Path(model_dir).resolve()),
                "--gpu-id", str(gpu_id), "--max-tokens", str(max_tokens)]
        if lazy:
            args.append("--lazy")
        self.proc = subprocess.Popen(
            args, cwd=str(self.dir), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, bufsize=1,
        )
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("glimmer vision sidecar exited during startup")
            if line.startswith("READY"):
                print(f"[silex-http] Glimmer Vision ready: {line.strip()}", flush=True)
                break
            if line.startswith("ERR"):
                raise RuntimeError(f"glimmer vision sidecar error: {line.strip()}")


def concat_sve_files(paths: list[Path], out_dir: Path) -> Path:
    """Concatenate multiple SVE1 binary vision embedding files into a single SVE1 file."""
    if not paths:
        raise ValueError("concat_sve_files requires at least one SVE1 path")
    total_tokens = 0
    n_embd = 0
    payloads: list[bytes] = []
    for p in paths:
        raw = p.read_bytes()
        if len(raw) < 20 or raw[:4] != b"SVE1":
            raise ValueError(f"Invalid SVE1 header in {p}")
        n_tok, _gx, _gy, embd = struct.unpack("<4I", raw[4:20])
        if n_embd == 0:
            n_embd = embd
        elif embd != n_embd:
            raise ValueError(f"SVE1 n_embd mismatch in {p}: {embd} vs {n_embd}")
        expected_bytes = n_tok * embd * 4
        body = raw[20:]
        if len(body) != expected_bytes:
            raise ValueError(f"Truncated SVE1 payload in {p}: {len(body)} != {expected_bytes}")
        total_tokens += n_tok
        payloads.append(body)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"multi-{uuid.uuid4().hex[:12]}.sve"
    header = b"SVE1" + struct.pack("<4I", total_tokens, total_tokens, 1, n_embd)
    out_path.write_bytes(header + b"".join(payloads))
    return out_path


def resolve_seed(body: dict) -> int:
    """Use caller-supplied seed when present; otherwise draw a fresh cryptographic seed."""
    raw = body.get("seed")
    if raw is not None:
        return int(raw)
    return secrets.randbelow(2**31 - 1) + 1


def error_http_status(msg: str) -> int:
    low = msg.lower()
    if any(k in low for k in (
        "invalid prompt", "invalid token", "exceeds max_seq",
        "bad sve1", "n_embd mismatch", "truncated sve1", "not supported",
    )):
        return 400
    if any(k in low for k in (
        "kv cache", "exhausted", "exited", "not running", "busy", "unavailable", "no free slots",
    )):
        return 503
    return 500


def _client_disconnected(sock) -> bool:
    """Non-blocking EOF check on a client TCP socket (detects disconnects during non-streaming or prefill)."""
    if sock is None:
        return False
    try:
        r, _, _ = select.select([sock], [], [], 0.0)
        if not r:
            return False
        peek = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        return peek == b""
    except BlockingIOError:
        return False
    except OSError:
        return True


def parse_stop_sequences(raw_stop) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list) and all(isinstance(s, str) for s in raw_stop):
        return [s for s in raw_stop if s]
    raise ValueError("stop must be a string or list of strings")


class StopSequenceFilter:
    """Incremental stop-sequence detector with minimal holdback buffer for SSE streaming."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self._max_hold = max((len(s) - 1 for s in self.stops), default=0)
        self._buf = ""
        self.triggered = False

    def feed(self, piece: str) -> tuple[str, bool]:
        if not piece or not self.stops:
            return piece, False
        self._buf += piece
        earliest = -1
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (earliest == -1 or idx < earliest):
                earliest = idx
        if earliest != -1:
            out = self._buf[:earliest]
            self._buf = ""
            self.triggered = True
            return out, True
        if self._max_hold == 0:
            out = self._buf
            self._buf = ""
            return out, False
        if len(self._buf) > self._max_hold:
            emit_len = len(self._buf) - self._max_hold
            out = self._buf[:emit_len]
            self._buf = self._buf[emit_len:]
            return out, False
        return "", False

    def flush(self) -> str:
        out = self._buf
        self._buf = ""
        return out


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
        self._alive = True
        self._exit_reason = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self._alive = False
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

    def is_alive(self) -> bool:
        return self._alive and (self.proc.poll() is None)

    def _wake_all_on_exit(self, reason: str):
        self._alive = False
        self._exit_reason = reason
        with self.req_lock:
            pending = list(self.queues.values())
            self.queues.clear()
        for q in pending:
            q.put(("err", reason))

    def _read_loop(self):
        try:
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
        except Exception as e:
            self._wake_all_on_exit(f"silex daemon reader error: {e}")
            return

        rc = self.proc.poll()
        if rc is None:
            try:
                rc = self.proc.wait(timeout=1.0)
            except Exception:
                rc = -1
        self._wake_all_on_exit(f"silex daemon exited unexpectedly (code={rc})")

    def submit(self, prompt_ids: list[int], max_tokens: int, temp: float, top_p: float,
               min_p: float, seed: int, loop_passes: int, eos_id: int,
               emb_path: str = "-", top_k: int = 0, explicit_seed: bool = False) -> tuple[str, queue.Queue]:
        rid = uuid.uuid4().hex[:12]
        q: queue.Queue = queue.Queue()
        if not self.is_alive():
            q.put(("err", self._exit_reason or "silex daemon is not running"))
            return rid, q

        with self.req_lock:
            self.queues[rid] = q
        tmp_ids = f"/dev/shm/q4-req-{rid}.bin" if os.path.isdir("/dev/shm") else f"/tmp/q4-req-{rid}.bin"
        with open(tmp_ids, "wb") as f:
            f.write(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
        cmd = (
            f"SUBMIT {rid} {max_tokens} {temp:.4f} {top_p:.4f} {min_p:.4f} "
            f"{seed} {loop_passes} {eos_id} {tmp_ids} {emb_path} {int(top_k)} {1 if explicit_seed else 0}\n"
        )
        try:
            with self.write_lock:
                self.proc.stdin.write(cmd)
                self.proc.stdin.flush()
        except OSError as e:
            try:
                os.unlink(tmp_ids)
            except OSError:
                pass
            with self.req_lock:
                self.queues.pop(rid, None)
            q.put(("err", f"silex daemon write failed (daemon exited): {e}"))
        return rid, q

    def cancel(self, rid: str):
        with self.req_lock:
            self.queues.pop(rid, None)
        if not self.is_alive():
            return
        try:
            with self.write_lock:
                self.proc.stdin.write(f"CANCEL {rid}\n")
                self.proc.stdin.flush()
        except OSError:
            pass

    def close(self):
        try:
            with self.write_lock:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def format_tools_system(tools: list | None, tool_choice=None) -> str:
    if not tools or tool_choice == "none":
        return ""
    lines = [
        "\n\n# Tools\nYou may call one or more functions to assist with the user query.",
        "Return each tool call inside <tool_call></tool_call> tags as JSON: "
        '{"name": "<function-name>", "arguments": <args-json-object>}.\n',
    ]
    if tool_choice == "required":
        lines.append("You MUST invoke at least one tool from the list below before answering.")
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn_name = (tool_choice.get("function") or {}).get("name", "")
        if fn_name:
            lines.append(f'You MUST call the function "{fn_name}" inside <tool_call></tool_call>.')
    lines.append("<tools>")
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


class StreamToolCallParser:
    """Incrementally extracts <tool_call>...</tool_call> blocks during SSE streaming."""

    OPEN_TAG = "<tool_call>"
    CLOSE_TAG = "</tool_call>"

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._buf = ""
        self._in_tag = False
        self.emitted_count = 0

    @staticmethod
    def _trailing_prefix_len(text: str, tag: str) -> int:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(tag[:k]):
                return k
        return 0

    def feed(self, piece: str) -> tuple[str, list[dict]]:
        if not piece:
            return "", []
        if not self.enabled:
            return piece, []

        self._buf += piece
        content_out = []
        tool_deltas = []

        while self._buf:
            if not self._in_tag:
                idx = self._buf.find(self.OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        content_out.append(self._buf[:idx])
                    self._buf = self._buf[idx:]
                    self._in_tag = True
                    continue
                hold = self._trailing_prefix_len(self._buf, self.OPEN_TAG)
                if hold > 0:
                    if len(self._buf) > hold:
                        content_out.append(self._buf[:-hold])
                    self._buf = self._buf[-hold:]
                else:
                    content_out.append(self._buf)
                    self._buf = ""
                break
            else:
                end_idx = self._buf.find(self.CLOSE_TAG)
                if end_idx == -1:
                    break
                block_end = end_idx + len(self.CLOSE_TAG)
                block = self._buf[:block_end]
                self._buf = self._buf[block_end:]
                self._in_tag = False
                _, calls = parse_tool_calls(block, allow_bare_json=False)
                if calls:
                    for tc in calls:
                        delta_tc = {
                            "index": self.emitted_count,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                        self.emitted_count += 1
                        tool_deltas.append(delta_tc)
                else:
                    # Malformed tag: fall back to emitting raw text so nothing is lost
                    content_out.append(block)

        return "".join(content_out), tool_deltas

    def flush(self) -> tuple[str, list[dict]]:
        if not self._buf:
            return "", []
        rem = self._buf
        self._buf = ""
        self._in_tag = False
        return rem, []


def _format_assistant_tool_calls(tool_calls: list) -> str:
    parts = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", {}) if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name", "")
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = raw_args
        else:
            args_obj = raw_args
        payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(parts)


def build_chat_prompt(tok, vmap, messages: list, tools: list | None, effort: str,
                      vision: CpuVisionSidecar | None,
                      sve_tmp_dir: Path | None = None,
                      tool_choice=None) -> tuple[list[int], str, Path | None]:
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
    t_str = format_tools_system(tools, tool_choice=tool_choice)
    if t_str:
        sys_parts.append(t_str)

    ids = [IM_START] + tok.encode("system\n" + "\n".join(sys_parts)) + [IM_END] + NL
    image_files: list[Path] = []

    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            continue
        content = m.get("content", "")

        if role == "tool":
            tool_body = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            ids.extend([IM_START] + tok.encode(f"user\n<tool_response>\n{tool_body}\n</tool_response>") + [IM_END] + NL)
            continue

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
        elif isinstance(content, str) and content:
            ids.extend(tok.encode(content))

        if role == "assistant" and m.get("tool_calls"):
            tc_block = _format_assistant_tool_calls(m["tool_calls"])
            if tc_block:
                if isinstance(content, str) and content:
                    ids.extend(NL)
                ids.extend(tok.encode(tc_block))

        ids.extend([IM_END] + NL)

    ids.extend([IM_START] + tok.encode("assistant\n"))
    if effort == "off":
        ids.extend([THINK_O, THINK_C])
    else:
        ids.append(THINK_O)
        ids.extend(NL)

    emb_path = "-"
    cleanup_path: Path | None = None
    if len(image_files) == 1:
        emb_path = str(image_files[0])
    elif len(image_files) > 1:
        out_dir = sve_tmp_dir or (vision.dir if vision is not None else Path(tempfile.gettempdir()))
        merged = concat_sve_files(image_files, out_dir)
        emb_path = str(merged)
        cleanup_path = merged
    return ids, emb_path, cleanup_path


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(engine: EngineClient, tok, vmap, model_id: str, vision: CpuVisionSidecar | None,
                 arch: str = "auto", api_key: str = ""):
    is_glimmer = (arch == "glimmer") or (arch == "auto" and engine.ready_info.get("arch") == "muse_glimmer")
    IM_END  = vmap.get("<|eot|>", 200008) if is_glimmer else vmap["<|im_end|>"]
    THINK_C = -1 if is_glimmer else vmap["</think>"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr.startswith("Bearer ") and hmac.compare_digest(hdr[7:], api_key):
                return True
            self._send_json(401, {"error": {"message": "unauthorized", "type": "authentication_error"}})
            return False

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                if not engine.is_alive():
                    self._send_json(503, {
                        "status": "error",
                        "engine": "silex",
                        "model": model_id,
                        "error": engine._exit_reason or "silex daemon exited",
                    })
                    return
                self._send_json(200, {"status": "ok", "engine": "silex", "model": model_id, **engine.ready_info})
            elif self.path in ("/v1/models", "/models"):
                if not self._check_auth():
                    return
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
            if not self._check_auth():
                return
            raw_clen = self.headers.get("Content-Length", "0")
            try:
                clen = int(raw_clen)
            except ValueError:
                self._send_json(400, {"error": {"message": "invalid Content-Length header", "type": "invalid_request_error"}})
                return
            if clen < 0:
                self._send_json(400, {"error": {"message": "invalid Content-Length header", "type": "invalid_request_error"}})
                return
            if clen > MAX_REQUEST_BODY_BYTES:
                self._send_json(413, {"error": {"message": f"request body exceeds {MAX_REQUEST_BODY_BYTES} byte limit", "type": "invalid_request_error"}})
                return
            try:
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": {"message": "invalid JSON body", "type": "invalid_request_error"}})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": {"message": "request body must be a JSON object", "type": "invalid_request_error"}})
                return

            messages = body.get("messages", [])
            tools    = body.get("tools")
            tool_choice = body.get("tool_choice")
            if tool_choice is not None:
                valid_tc = (
                    tool_choice in ("none", "auto", "required")
                    or (isinstance(tool_choice, dict) and tool_choice.get("type") == "function"
                        and isinstance(tool_choice.get("function"), dict)
                        and isinstance(tool_choice["function"].get("name"), str))
                )
                if not valid_tc:
                    self._send_json(400, {"error": {"message": f"invalid tool_choice: {tool_choice!r}", "type": "invalid_request_error"}})
                    return
                if tool_choice == "none":
                    tools = None

            resp_fmt = body.get("response_format")
            if resp_fmt is not None:
                rf_type = resp_fmt.get("type") if isinstance(resp_fmt, dict) else None
                if rf_type != "text":
                    self._send_json(400, {
                        "error": {
                            "message": f"response_format type {rf_type!r} is not supported by Silex (only 'text' is supported)",
                            "type": "invalid_request_error",
                        }
                    })
                    return

            try:
                stop_seqs = parse_stop_sequences(body.get("stop"))
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return

            stream = bool(body.get("stream", False))
            try:
                raw_max = body.get("max_tokens")
                if raw_max is None:
                    raw_max = body.get("max_completion_tokens")
                if isinstance(raw_max, bool):
                    raise ValueError("max_tokens must be an integer")
                # Default 4096 balances output length with KV page reservation (128 tok/page, +16 verify headroom):
                # short prompts reserve 33 pages (15 concurrent slots on a 64K/512-page pool, 16 on 128K/1024-page);
                # longer prompts scale concurrency proportionally; callers needing longer outputs pass max_tokens explicitly.
                max_toks = int(raw_max) if raw_max is not None else 4096
                if max_toks < 1:
                    raise ValueError("max_tokens must be >= 1")

                raw_temp = body.get("temperature", 0.0)
                if isinstance(raw_temp, bool):
                    raise ValueError("temperature must be a number")
                temp = float(raw_temp)
                if not (0.0 <= temp < 100.0):
                    raise ValueError("temperature must be finite and >= 0")

                raw_top_p = body.get("top_p", 0.95)
                if isinstance(raw_top_p, bool):
                    raise ValueError("top_p must be a number")
                top_p = float(raw_top_p)
                if not (0.0 < top_p <= 1.0):
                    raise ValueError("top_p must be in (0, 1]")

                raw_min_p = body.get("min_p", 0.05 if temp > 0 else 0.0)
                if isinstance(raw_min_p, bool):
                    raise ValueError("min_p must be a number")
                min_p = float(raw_min_p)
                if not (0.0 <= min_p <= 1.0):
                    raise ValueError("min_p must be in [0, 1]")

                raw_top_k = body.get("top_k", 0)
                if isinstance(raw_top_k, bool):
                    raise ValueError("top_k must be an integer")
                top_k = int(raw_top_k or 0)
                if top_k < 0:
                    raise ValueError("top_k must be >= 0")

                if isinstance(body.get("seed"), bool):
                    raise ValueError("seed must be an integer")
                explicit_seed = (body.get("seed") is not None)
                seed = resolve_seed(body)

                effort = str(body.get("reasoning_effort", "")).lower()
                ct_kwargs = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
                if not effort and is_glimmer and ct_kwargs.get("reasoning_effort"):
                    effort = str(ct_kwargs.get("reasoning_effort", "")).lower()
                if not effort:
                    en_think = body.get("enable_thinking")
                    if en_think is None:
                        en_think = ct_kwargs.get("enable_thinking")
                    if is_glimmer:
                        effort = "off" if (en_think is False) else "medium"
                    else:
                        effort = "medium" if en_think else "off"
                if is_glimmer:
                    effort = normalize_glimmer_effort(effort)

                raw_lp = body.get("loop_passes", 1 if is_glimmer else (2 if effort != "off" else 1))
                if isinstance(raw_lp, bool):
                    raise ValueError("loop_passes must be an integer")
                loop_passes = int(raw_lp)
                if loop_passes < 1:
                    raise ValueError("loop_passes must be >= 1")
            except (TypeError, ValueError) as e:
                self._send_json(400, {"error": {"message": f"invalid request parameter: {e}", "type": "invalid_request_error"}})
                return

            cleanup_path: Path | None = None
            eos_tok = IM_END
            try:
                if is_glimmer:
                    prompt_ids, eos_tok, emb_path, cleanup_path = build_glimmer_multimodal_prompt(
                        tok, vmap, messages, tools, effort, vision=vision, tool_choice=tool_choice,
                        concat_sve_fn=concat_sve_files,
                    )
                else:
                    prompt_ids, emb_path, cleanup_path = build_chat_prompt(
                        tok, vmap, messages, tools, effort, vision, tool_choice=tool_choice
                    )
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return

            rid, q = engine.submit(
                prompt_ids, max_toks, temp, top_p, min_p, seed, loop_passes, eos_tok, emb_path,
                top_k=top_k, explicit_seed=explicit_seed,
            )
            glimmer_direct_user = (effort == "off" and not (bool(tools) and tool_choice != "none"))
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            in_think = (effort != "off")
            stop_filter = StopSequenceFilter(stop_seqs)

            def usage(completion_tokens: int, meta: dict) -> dict:
                counts = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": completion_tokens,
                    "total_tokens": len(prompt_ids) + completion_tokens,
                }
                if "cached_tokens" in meta:
                    counts["prompt_tokens_details"] = {"cached_tokens": meta["cached_tokens"]}
                return counts

            def get_next_event():
                """Poll queue while detecting client TCP disconnects during prefill or non-streaming."""
                while True:
                    try:
                        return q.get(timeout=0.1)
                    except queue.Empty:
                        if _client_disconnected(self.connection):
                            engine.cancel(rid)
                            return ("client_closed", None)

            try:
                if stream:
                    # Wait for the first daemon event BEFORE committing HTTP 200 headers so
                    # immediate invalid-prompt / KV-exhaustion errors return proper HTTP 400 / 503.
                    first_kind, first_payload = get_next_event()
                    if first_kind == "client_closed":
                        return
                    if first_kind == "err":
                        msg = str(first_payload)
                        code = error_http_status(msg)
                        etype = "invalid_request_error" if code == 400 else "server_error"
                        self._send_json(code, {"error": {"message": msg, "type": etype}})
                        return

                    try:
                        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def emit_chunk(delta: dict, finish_reason=None, extra: dict | None = None):
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                        }
                        if extra:
                            chunk.update(extra)
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                    def emit_content_piece(piece: str) -> bool:
                        """Feed content piece through StopSequenceFilter + StreamToolCallParser. Returns True if stopped."""
                        safe_piece, hit_stop = stop_filter.feed(piece)
                        if safe_piece:
                            c_out, t_deltas = tc_parser.feed(safe_piece)
                            if c_out:
                                emit_chunk({"content": c_out})
                            for td in t_deltas:
                                emit_chunk({"tool_calls": [td]})
                        return hit_stop

                    def finish_stream(meta: dict, stopped_by_seq: bool = False):
                        if not stopped_by_seq:
                            rem_stop = stop_filter.flush()
                            if rem_stop:
                                c_out, t_deltas = tc_parser.feed(rem_stop)
                                if c_out:
                                    emit_chunk({"content": c_out})
                                for td in t_deltas:
                                    emit_chunk({"tool_calls": [td]})
                        tail_c, tail_t = tc_parser.flush()
                        if tail_c:
                            emit_chunk({"content": tail_c})
                        for td in tail_t:
                            emit_chunk({"tool_calls": [td]})

                        emitted_tools = glimmer_router.emitted_tool_calls if glimmer_router is not None else tc_parser.emitted_count
                        finish = (
                            "tool_calls" if emitted_tools > 0
                            else ("stop" if stopped_by_seq else ("length" if len(gen_ids) >= max_toks else "stop"))
                        )
                        pf_ms = float(meta.get("prefill_ms", 0.0) or 0.0)
                        dec_ms = float(meta.get("decode_ms", 0.0) or 0.0)
                        fresh = len(prompt_ids) - meta.get("cached_tokens", 0)
                        timings = {
                            "prompt_n": len(prompt_ids),
                            "prompt_per_second": round(1000.0 * fresh / pf_ms, 2) if pf_ms > 0 else 0.0,
                            "predicted_n": len(gen_ids),
                            "predicted_per_second": round(1000.0 * len(gen_ids) / dec_ms, 2) if dec_ms > 0 else 0.0,
                            "seed": meta.get("seed", seed),
                        }
                        if "prefill_ms" in meta:
                            timings["prefill_ms"] = pf_ms
                        if "cached_tokens" in meta:
                            timings["prefilled_tokens"] = fresh
                        emit_chunk({}, finish_reason=finish, extra={
                            "usage": usage(len(gen_ids), meta),
                            "timings": timings,
                        })
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()

                    gen_ids: list[int] = []
                    pending_think: list[int] = []
                    pending_content: list[int] = []
                    tc_parser = StreamToolCallParser(enabled=bool(tools) and not is_glimmer)
                    glimmer_router = GlimmerStreamRouter(
                        tok, vmap, direct_user=glimmer_direct_user, tools=tools, tool_choice=tool_choice
                    ) if is_glimmer else None
                    event: tuple | None = (first_kind, first_payload)

                    try:
                        while True:
                            kind, payload = event if event is not None else get_next_event()
                            event = None
                            if kind == "client_closed":
                                break
                            if kind == "err":
                                err_chunk = {"error": {"message": str(payload), "type": "server_error"}}
                                self.wfile.write(f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                                break
                            if kind == "done":
                                hit_stop = False
                                if glimmer_router is not None:
                                    r_rem, c_rem, t_rem = glimmer_router.flush()
                                    if r_rem:
                                        emit_chunk({"reasoning_content": r_rem})
                                    if c_rem:
                                        hit_stop = emit_content_piece(c_rem)
                                    for td in t_rem:
                                        emit_chunk({"tool_calls": [td]})
                                else:
                                    if pending_think:
                                        rem = tok.decode(pending_think)
                                        if rem:
                                            emit_chunk({"reasoning_content": rem})
                                        pending_think.clear()
                                    if pending_content:
                                        rem = tok.decode(pending_content)
                                        pending_content.clear()
                                        if rem:
                                            hit_stop = emit_content_piece(rem)
                                meta = payload if isinstance(payload, dict) else {}
                                finish_stream(meta, stopped_by_seq=hit_stop)
                                break

                            tid = payload
                            gen_ids.append(tid)
                            if glimmer_router is not None:
                                r_out, c_out, t_out = glimmer_router.feed_token(tid)
                                if r_out:
                                    emit_chunk({"reasoning_content": r_out})
                                if c_out and emit_content_piece(c_out):
                                    engine.cancel(rid)
                                    finish_stream({}, stopped_by_seq=True)
                                    break
                                for td in t_out:
                                    emit_chunk({"tool_calls": [td]})
                                continue
                            if tid == THINK_C and in_think:
                                if pending_think:
                                    rem = tok.decode(pending_think)
                                    if rem:
                                        emit_chunk({"reasoning_content": rem})
                                    pending_think.clear()
                                in_think = False
                                continue
                            if in_think:
                                pending_think.append(tid)
                                piece = tok.decode(pending_think)
                                if "\ufffd" in piece and len(pending_think) < 12:
                                    continue
                                pending_think.clear()
                                if piece:
                                    emit_chunk({"reasoning_content": piece})
                            else:
                                pending_content.append(tid)
                                piece = tok.decode(pending_content)
                                if "\ufffd" in piece and len(pending_content) < 12:
                                    continue
                                pending_content.clear()
                                if not piece:
                                    continue
                                if emit_content_piece(piece):
                                    engine.cancel(rid)
                                    finish_stream({}, stopped_by_seq=True)
                                    break
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        engine.cancel(rid)
                else:
                    think_ids, content_ids = [], []
                    reasoning_parts: list[str] = []
                    content_parts: list[str] = []
                    glimmer_tool_calls: list[dict] = []
                    pending_content: list[int] = []
                    glimmer_router = GlimmerStreamRouter(
                        tok, vmap, direct_user=glimmer_direct_user, tools=tools, tool_choice=tool_choice
                    ) if is_glimmer else None
                    meta = {}
                    stopped_by_seq = False
                    tok_count = 0
                    while True:
                        kind, payload = get_next_event()
                        if kind == "client_closed":
                            return
                        if kind == "err":
                            msg = str(payload)
                            code = error_http_status(msg)
                            etype = "invalid_request_error" if code == 400 else "server_error"
                            self._send_json(code, {"error": {"message": msg, "type": etype}})
                            return
                        if kind == "done":
                            if glimmer_router is not None:
                                r_rem, c_rem, t_rem = glimmer_router.flush()
                                if r_rem:
                                    reasoning_parts.append(r_rem)
                                if c_rem:
                                    safe_p, hit_stop = stop_filter.feed(c_rem)
                                    if safe_p:
                                        content_parts.append(safe_p)
                                    if hit_stop:
                                        stopped_by_seq = True
                                for td in t_rem:
                                    glimmer_tool_calls.append({
                                        "id": td["id"], "type": td["type"], "function": td["function"]
                                    })
                            elif pending_content:
                                piece = tok.decode(pending_content)
                                pending_content.clear()
                                if piece:
                                    safe_p, hit_stop = stop_filter.feed(piece)
                                    if safe_p:
                                        content_parts.append(safe_p)
                                    if hit_stop:
                                        stopped_by_seq = True
                            if not stopped_by_seq:
                                rem_stop = stop_filter.flush()
                                if rem_stop:
                                    content_parts.append(rem_stop)
                            meta = payload
                            break
                        tid = payload
                        tok_count += 1
                        if (tok_count & 15) == 0 and _client_disconnected(self.connection):
                            engine.cancel(rid)
                            return
                        if glimmer_router is not None:
                            r_out, c_out, t_out = glimmer_router.feed_token(tid)
                            if r_out:
                                reasoning_parts.append(r_out)
                            if c_out:
                                safe_p, hit_stop = stop_filter.feed(c_out)
                                if safe_p:
                                    content_parts.append(safe_p)
                                if hit_stop:
                                    stopped_by_seq = True
                                    engine.cancel(rid)
                                    break
                            for td in t_out:
                                glimmer_tool_calls.append({
                                    "id": td["id"], "type": td["type"], "function": td["function"]
                                })
                            continue
                        if tid == THINK_C and in_think:
                            in_think = False
                            continue
                        if in_think:
                            think_ids.append(tid)
                        else:
                            content_ids.append(tid)
                            if stop_seqs:
                                pending_content.append(tid)
                                piece = tok.decode(pending_content)
                                if "\ufffd" in piece and len(pending_content) < 12:
                                    continue
                                pending_content.clear()
                                if piece:
                                    safe_p, hit_stop = stop_filter.feed(piece)
                                    if safe_p:
                                        content_parts.append(safe_p)
                                    if hit_stop:
                                        stopped_by_seq = True
                                        engine.cancel(rid)
                                        break

                    if glimmer_router is not None:
                        reasoning_text = "".join(reasoning_parts).strip()
                        content_text = "".join(content_parts)
                        tool_calls = glimmer_tool_calls
                        comp_toks = tok_count
                    else:
                        reasoning_text = tok.decode(think_ids).strip() if think_ids else ""
                        raw_content = "".join(content_parts) if stop_seqs else tok.decode(content_ids)
                        content_text, tool_calls = parse_tool_calls(raw_content, allow_bare_json=bool(tools))
                        comp_toks = len(think_ids) + len(content_ids)

                    msg_obj: dict = {"role": "assistant", "content": content_text if content_text or not tool_calls else None}
                    if reasoning_text:
                        msg_obj["reasoning_content"] = reasoning_text
                    if tool_calls:
                        msg_obj["tool_calls"] = tool_calls

                    finish = (
                        "tool_calls" if tool_calls
                        else ("stop" if stopped_by_seq else ("length" if comp_toks >= max_toks else "stop"))
                    )
                    resp = {
                        "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish}],
                        "usage": usage(comp_toks, meta),
                        "timings": meta,
                    }
                    try:
                        self._send_json(200, resp)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
            finally:
                if cleanup_path is not None:
                    cleanup_path.unlink(missing_ok=True)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Silex OpenAI HTTP/SSE server for Qwen4-35B-A3B & Muse-Glimmer-1.5-30B")
    ap.add_argument("--daemon", default="")
    ap.add_argument("--trunk", required=True, help="Path to 40-layer trunk GGUF (UD-IQ4_XS/Q8_0) or NVFP4+FP8 safetensors dir")
    ap.add_argument("--ple", default="-", help="Path to PLE table GGUF (optional for NVFP4+FP8 safetensors dirs with native FP8 PLE)")
    ap.add_argument("--tokenizer", default=os.environ.get("SILEX_TOKENIZER", ""),
                    help="Path to Hugging Face tokenizer.json or tokenizer directory (defaults to --trunk if it contains tokenizer.json)")
    ap.add_argument("--dflash2", default="-", help="Optional DFlash2 .pack or NVFP4 assistant dir path")
    ap.add_argument("--control-vector", default="-", help="Optional control vector GGUF path")
    ap.add_argument("--cvec-alpha", type=float, default=1.0)
    ap.add_argument("--loop-adapter", default="-", help="Optional Looped T=2 adapter .safetensors path")
    ap.add_argument("--mmproj", default="-", help="Optional mmproj-BF16.gguf for CPU-offloaded Vision (Qwen4)")
    ap.add_argument("--vision-exe", default=os.environ.get("SILEX_VISION_EXE", ""),
                    help="Path to optional vision sidecar binary (auto-detects build/silex-glimmer-vision for Glimmer)")
    ap.add_argument("--vision-gpu-id", type=int, default=-1,
                    help="GPU id for Muse-Glimmer vision sidecar (default: GPU 1 on TP=2, else --gpu-id / GPU 0)")
    ap.add_argument("--no-vision", action="store_true",
                    help="Disable automatic Muse-Glimmer native vision sidecar")
    ap.add_argument("--max-seq", type=int, default=65536)
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--gpus", type=int, default=0, help="Optional GPU count for multi-mode daemons (e.g. silex-glimmer-daemon)")
    ap.add_argument("--gpu-id", type=int, default=-1)
    ap.add_argument("--arch", choices=("auto", "qwen4", "glimmer"), default="auto")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--api-key", default=os.environ.get("SILEX_API_KEY", ""),
                    help="Optional Bearer API key required on /v1/models and /v1/chat/completions")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    args = ap.parse_args()

    if not args.tokenizer and os.path.isdir(args.trunk) and os.path.isfile(os.path.join(args.trunk, "tokenizer.json")):
        args.tokenizer = args.trunk
    if not args.tokenizer:
        ap.error("--tokenizer (or SILEX_TOKENIZER env var) is required")

    resolved_arch = args.arch
    if resolved_arch == "auto" and os.path.isdir(args.trunk):
        cfg_p = os.path.join(args.trunk, "config.json")
        if os.path.isfile(cfg_p):
            try:
                cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
                mtype = str(cfg.get("model_type", "")).lower()
                archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
                if "glimmer" in mtype or "glimmer" in archs:
                    resolved_arch = "glimmer"
            except Exception:
                pass
    if not args.daemon:
        bin_name = "silex-glimmer-daemon" if resolved_arch == "glimmer" else "silex-daemon"
        rel_bin = Path("build") / bin_name
        repo_bin = Path(__file__).resolve().parent.parent / "build" / bin_name
        args.daemon = str(rel_bin if rel_bin.is_file() else repo_bin)
    if not args.model_id:
        args.model_id = "muse-glimmer-1.5-30b-nvfp4" if resolved_arch == "glimmer" else "silex-qwen4-35b-a3b"

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.api_key:
        print(
            f"[silex-http] WARNING: binding to non-loopback host {args.host} without --api-key / SILEX_API_KEY",
            file=sys.stderr, flush=True,
        )

    tok, vmap = load_qwen4_tokenizer(args.tokenizer)
    vision = None
    if resolved_arch == "glimmer":
        if not args.no_vision and os.path.isdir(args.trunk):
            has_vcfg = False
            cfg_p = os.path.join(args.trunk, "config.json")
            if os.path.isfile(cfg_p):
                try:
                    has_vcfg = "vision_config" in json.loads(Path(cfg_p).read_text(encoding="utf-8"))
                except Exception:
                    pass
            vexe = args.vision_exe
            if not vexe:
                rel_v = Path("build") / "silex-glimmer-vision"
                repo_v = Path(__file__).resolve().parent.parent / "build" / "silex-glimmer-vision"
                if rel_v.is_file():
                    vexe = str(rel_v)
                elif repo_v.is_file():
                    vexe = str(repo_v)
            if has_vcfg and vexe and os.path.isfile(vexe):
                vgpu = args.vision_gpu_id if args.vision_gpu_id >= 0 else (
                    1 if (args.gpus == 2 or (args.gpus == 0 and args.gpu_id < 0)) else max(0, args.gpu_id)
                )
                vision = GlimmerVisionSidecar(vexe, args.trunk, gpu_id=vgpu, lazy=True)
    elif args.mmproj and args.mmproj != "-" and os.path.isfile(args.mmproj):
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
    if args.gpus > 0:
        dcmd.extend(["--gpus", str(args.gpus)])
    if args.gpu_id >= 0:
        dcmd.extend(["--gpu-id", str(args.gpu_id)])
    engine = EngineClient(dcmd)
    srv = ThreadedHTTPServer(
        (args.host, args.port),
        make_handler(engine, tok, vmap, args.model_id, vision, arch=args.arch, api_key=args.api_key),
    )
    def _handle_sigterm(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _handle_sigterm)
    print(f"[silex-http] Serving OpenAI API on http://{args.host}:{args.port} (model={args.model_id})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        if vision:
            vision.close()


if __name__ == "__main__":
    main()
