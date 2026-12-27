import http.client
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

import server  # noqa: E402


class FakeTokenizer:
    """Minimal byte-level tokenizer for unit testing server.py without HF files."""

    def encode(self, text: str) -> list[int]:
        return [b + 10 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        raw = bytes((i - 10) & 0xFF for i in ids if 10 <= i < 266)
        return raw.decode("utf-8", errors="replace")


VMAP = {
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<think>": 248068,
    "</think>": 248069,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|image_pad|>": 248056,
}


class ServerUnitTests(unittest.TestCase):
    def test_parse_tool_calls_json_xml_and_bare(self):
        clean, calls = server.parse_tool_calls(
            'Calling tool now.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'
        )
        self.assertEqual(clean, "Calling tool now.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "NYC"})

        clean2, calls2 = server.parse_tool_calls(
            "<tool_call><function=search><parameter=q>silex</parameter><parameter=limit>5</parameter></function></tool_call>"
        )
        self.assertEqual(clean2, "")
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0]["function"]["name"], "search")
        self.assertEqual(json.loads(calls2[0]["function"]["arguments"]), {"q": "silex", "limit": 5})

        clean3, calls3 = server.parse_tool_calls('{"name": "ping", "arguments": {}}', allow_bare_json=True)
        self.assertEqual(clean3, "")
        self.assertEqual(len(calls3), 1)
        self.assertEqual(calls3[0]["function"]["name"], "ping")

    def test_stream_tool_call_parser_chunk_boundaries(self):
        full = (
            'Hello! <tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
            ' mid <tool_call>{"name": "b", "arguments": {"y": 2}}</tool_call> tail'
        )
        for step in (1, 3, 7, 15):
            parser = server.StreamToolCallParser(enabled=True)
            content_parts = []
            tool_deltas = []
            for i in range(0, len(full), step):
                c, tds = parser.feed(full[i : i + step])
                if c:
                    content_parts.append(c)
                tool_deltas.extend(tds)
            c_tail, t_tail = parser.flush()
            if c_tail:
                content_parts.append(c_tail)
            tool_deltas.extend(t_tail)

            self.assertEqual("".join(content_parts), "Hello!  mid  tail")
            self.assertEqual(len(tool_deltas), 2)
            self.assertEqual(tool_deltas[0]["index"], 0)
            self.assertEqual(tool_deltas[0]["function"]["name"], "a")
            self.assertEqual(tool_deltas[1]["index"], 1)
            self.assertEqual(tool_deltas[1]["function"]["name"], "b")

    def test_build_chat_prompt_multiturn_tools(self):
        tok = FakeTokenizer()
        messages = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "Let me calculate.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calc", "arguments": '{"expr": "2+2"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "4"},
        ]
        ids, emb_path, cleanup = server.build_chat_prompt(tok, VMAP, messages, tools=None, effort="off", vision=None)
        self.assertEqual(emb_path, "-")
        self.assertIsNone(cleanup)
        decoded = tok.decode(ids)
        self.assertIn("<tool_call>", decoded)
        self.assertIn('"name": "calc"', decoded)
        self.assertIn("<tool_response>\n4\n</tool_response>", decoded)

    def test_concat_sve_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "img1.sve"
            p2 = d / "img2.sve"
            e1 = [1.5] * (2 * 2048)
            e2 = [-2.25] * (3 * 2048)
            p1.write_bytes(b"SVE1" + struct.pack("<4I", 2, 2, 1, 2048) + struct.pack(f"<{len(e1)}f", *e1))
            p2.write_bytes(b"SVE1" + struct.pack("<4I", 3, 3, 1, 2048) + struct.pack(f"<{len(e2)}f", *e2))

            merged = server.concat_sve_files([p1, p2], d)
            raw = merged.read_bytes()
            self.assertEqual(raw[:4], b"SVE1")
            n_tok, _gx, _gy, n_embd = struct.unpack("<4I", raw[4:20])
            self.assertEqual(n_tok, 5)
            self.assertEqual(n_embd, 2048)
            floats = struct.unpack(f"<{5 * 2048}f", raw[20:])
            self.assertEqual(floats[0], 1.5)
            self.assertEqual(floats[2 * 2048 - 1], 1.5)
            self.assertEqual(floats[2 * 2048], -2.25)
            self.assertEqual(floats[-1], -2.25)

    def test_resolve_seed(self):
        self.assertEqual(server.resolve_seed({"seed": 123}), 123)
        self.assertEqual(server.resolve_seed({"seed": 0}), 0)
        seeds = {server.resolve_seed({}) for _ in range(16)}
        self.assertGreater(len(seeds), 10)
        self.assertTrue(all(s >= 1 for s in seeds))

    def test_stop_sequence_filter_and_image_guard(self):
        # 1. Incremental StopSequenceFilter across arbitrary chunk sizes
        text = "alpha beta STOP_HERE gamma"
        for step in (1, 2, 5, 11):
            flt = server.StopSequenceFilter(["STOP_HERE", "END"])
            out = []
            hit = False
            for i in range(0, len(text), step):
                p, h = flt.feed(text[i : i + step])
                if p:
                    out.append(p)
                if h:
                    hit = True
                    break
            if not hit:
                out.append(flt.flush())
            self.assertTrue(hit)
            self.assertEqual("".join(out), "alpha beta ")

        # 2. Local image_url paths are blocked by default
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "secret.png"
            f.write_bytes(b"not-a-real-png")
            sidecar = object.__new__(server.CpuVisionSidecar)
            with self.assertRaises(ValueError) as ctx:
                sidecar.encode_source(str(f))
            self.assertIn("data:", str(ctx.exception))

    def test_engine_client_http_400_503_stop_cancel_and_daemon_exit(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "daemon_events.log"
            mock_script = r"""
import os, sys, threading, time
log_path = sys.argv[1]
def log(msg):
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(msg + "\n")
        lf.flush()

print('READY {"gpus":1,"max_slots":4,"git_commit":"deadbeef","git_dirty":false,"config":{"ep_g1_wt":100,"df2_vocab":0},"silex_env":{"SILEX_EP_G1_WT":"100"}}', flush=True)
cancelled = set()
lock = threading.Lock()

def emit_slow(rid, text):
    for ch in text:
        time.sleep(0.03)
        with lock:
            if rid in cancelled:
                return
        print(f"TOK {rid} {10 + ord(ch)}", flush=True)
    with lock:
        if rid in cancelled:
            return
    print(f'DONE {rid} {{"prefill_ms":1.0,"decode_ms":2.0}}', flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if line.startswith("CANCEL "):
        rid = line.split()[1]
        with lock:
            cancelled.add(rid)
        log(f"CANCEL {rid}")
        continue
    if line.startswith("SUBMIT "):
        parts = line.split()
        rid = parts[1]
        max_toks = int(parts[2])
        ids_path = parts[9]
        top_k = int(parts[11]) if len(parts) > 11 else 0
        log(f"SUBMIT {rid} max={max_toks} top_k={top_k}")
        try:
            os.unlink(ids_path)
        except OSError:
            pass
        if max_toks == 9991:
            print(f"ERR {rid} KV cache pool exhausted during prefill", flush=True)
        elif max_toks == 9993:
            print(f"ERR {rid} invalid prompt: exceeds max_seq (99999 tokens)", flush=True)
        elif max_toks == 9994:
            # Slow stream to test real client disconnect -> CANCEL!
            threading.Thread(target=emit_slow, args=(rid, "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 4), daemon=True).start()
        elif max_toks == 9995:
            # Emit text containing a stop sequence slowly so stop triggers CANCEL!
            threading.Thread(target=emit_slow, args=(rid, "hello###world###extra"), daemon=True).start()
        elif max_toks == 9992:
            sys.exit(17)
        else:
            print(f"TOK {rid} {10 + ord('o')}", flush=True)
            print(f"TOK {rid} {10 + ord('k')}", flush=True)
            print(f'DONE {rid} {{"prefill_ms":1.0,"decode_ms":2.0,"cached_tokens":7}}', flush=True)
"""
            engine = server.EngineClient([sys.executable, "-u", "-c", mock_script, str(log_path)])
            tok = FakeTokenizer()
            httpd = server.ThreadedHTTPServer(("127.0.0.1", 0), server.make_handler(engine, tok, VMAP, "test-model", None))
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()

            def read_log():
                return log_path.read_text(encoding="utf-8") if log_path.exists() else ""

            def wait_for_cancel_count(expected: int, timeout: float = 2.0) -> int:
                t0 = time.monotonic()
                while time.monotonic() - t0 < timeout:
                    cnt = sum(1 for ln in read_log().splitlines() if ln.startswith("CANCEL "))
                    if cnt >= expected:
                        return cnt
                    time.sleep(0.02)
                return sum(1 for ln in read_log().splitlines() if ln.startswith("CANCEL "))

            try:
                # 1. /health returns 200 while alive and relays daemon provenance
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/health")
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                hbody = json.loads(r.read().decode("utf-8"))
                self.assertEqual(hbody.get("git_commit"), "deadbeef")
                self.assertEqual(hbody.get("git_dirty"), False)
                self.assertEqual(hbody.get("config", {}).get("ep_g1_wt"), 100)
                self.assertEqual(hbody.get("silex_env", {}).get("SILEX_EP_G1_WT"), "100")

                # 2. Unsupported response_format returns HTTP 400
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "response_format": {"type": "json_schema", "json_schema": {}},
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                self.assertEqual(r.status, 400)
                self.assertIn("not supported", r.read().decode("utf-8"))

                # 2b. Non-numeric / out-of-range numeric parameters return HTTP 400 cleanly
                for bad_payload in (
                    {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": "abc"},
                    {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "temperature": "hot"},
                    {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "top_p": 1.5},
                    {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
                ):
                    conn.request(
                        "POST", "/v1/chat/completions",
                        body=json.dumps(bad_payload),
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    self.assertEqual(r.status, 400, f"expected 400 for {bad_payload}")
                    self.assertIn("invalid request parameter", r.read().decode("utf-8"))

                # 3. Invalid prompt (exceeds max_seq) returns HTTP 400 (NOT 503!)
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9993,
                        "stream": True,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                self.assertEqual(r.status, 400)
                self.assertIn("max_seq", r.read().decode("utf-8"))

                # 4. Streaming KV exhaustion returns HTTP 503 (NOT empty 200!)
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9991,
                        "stream": True,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 503)
                self.assertIn("KV cache", data["error"]["message"])

                # 5. Normal streaming request succeeds and forwards top_k=40
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                        "top_k": 40,
                        "response_format": {"type": "text"},
                        "stream": True,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                raw_sse = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn('"content": "o"', raw_sse)
                self.assertIn('"content": "k"', raw_sse)
                self.assertIn("data: [DONE]", raw_sse)
                self.assertIn("top_k=40", read_log())
                final = next(json.loads(line[6:]) for line in raw_sse.splitlines()
                             if line.startswith("data: ") and '"usage"' in line)
                usage = final["usage"]
                self.assertEqual(usage["prompt_tokens_details"], {"cached_tokens": 7})
                self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + 2)
                fresh = usage["prompt_tokens"] - 7
                self.assertEqual(final["timings"]["prefilled_tokens"], fresh)
                self.assertEqual(final["timings"]["prompt_per_second"], fresh * 1000)

                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "hi"}],
                                     "max_tokens": 16, "stream": False}),
                    headers={"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["usage"], usage)

                # 6. Stop sequence trims output AND sends CANCEL to daemon (streaming + non-streaming)
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9995,
                        "stop": "###",
                        "stream": False,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                res_stop = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 200)
                self.assertEqual(res_stop["choices"][0]["message"]["content"], "hello")
                self.assertEqual(res_stop["choices"][0]["finish_reason"], "stop")
                self.assertNotIn("prompt_tokens_details", res_stop["usage"])
                self.assertNotIn("prefilled_tokens", res_stop["timings"])
                self.assertGreaterEqual(wait_for_cancel_count(1), 1)

                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9995,
                        "stop": ["###"],
                        "stream": True,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                sse_stop = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                pieces = []
                for ln in sse_stop.splitlines():
                    if ln.startswith("data: ") and ln != "data: [DONE]":
                        ch = json.loads(ln[6:])["choices"][0]
                        if ch["delta"].get("content"):
                            pieces.append(ch["delta"]["content"])
                self.assertEqual("".join(pieces), "hello")
                stopped = next(json.loads(line[6:]) for line in sse_stop.splitlines()
                               if line.startswith("data: ") and '"usage"' in line)
                self.assertNotIn("prompt_tokens_details", stopped["usage"])
                self.assertNotIn("prefilled_tokens", stopped["timings"])
                self.assertNotIn("prefill_ms", stopped["timings"])
                self.assertGreaterEqual(wait_for_cancel_count(2), 2)

                # 7. Real streaming disconnect actually delivers CANCEL to daemon!
                c_stream = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c_stream.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9994,
                        "stream": True,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                rs = c_stream.getresponse()
                self.assertEqual(rs.status, 200)
                rs.readline()  # read first SSE chunk
                rs.close()
                c_stream.close()
                self.assertGreaterEqual(wait_for_cancel_count(3), 3, "streaming disconnect must send CANCEL to daemon")

                # 8. Real non-streaming disconnect actually delivers CANCEL to daemon!
                c_nonstream = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c_nonstream.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9994,
                        "stream": False,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                time.sleep(0.12)  # let server submit to daemon and start receiving tokens
                c_nonstream.close()
                self.assertGreaterEqual(wait_for_cancel_count(4), 4, "non-streaming disconnect must send CANCEL to daemon")

                # 9. Daemon crash wakes up pending request with HTTP 503 AND flips /health to 503!
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 9992,
                        "stream": False,
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                err_body = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 503)
                self.assertIn("exited", err_body["error"]["message"])

                time.sleep(0.05)
                conn.request("GET", "/health")
                r = conn.getresponse()
                self.assertEqual(r.status, 503)
                r.read()
                conn.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                engine.close()

    def test_glimmer_chat_prompt_and_stream_router(self):
        import glimmer_chat

        tok = FakeTokenizer()
        gvmap = {
            "<|begin_of_text|>": 200000,
            "<|end_of_text|>": 200001,
            "<|eom|>": 200007,
            "<|eot|>": 200008,
            "<|start|>": 200022,
            "<|message|>": 200023,
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get city weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Weather in Tokyo?"},
        ]
        ids, eot = glimmer_chat.build_glimmer_chat_prompt(tok, gvmap, messages, tools, effort="low")
        self.assertEqual(eot, 200008)
        self.assertEqual(ids[0], 200000)
        decoded = tok.decode(ids)
        self.assertIn("Reasoning strength: 8.", decoded)
        self.assertIn("<atem:function_calls>", decoded)
        self.assertIn('"get_weather"', decoded)
        self.assertIn("# Valid recipients:", decoded)

        # Simulate streaming tokens: to=self -> reasoning_content, to=get_weather -> tool_calls, to=user -> content
        tools_typed = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "zip": {"type": "string"},
                        },
                    },
                },
            }
        ]
        router = glimmer_chat.GlimmerStreamRouter(tok, gvmap, direct_user=False, tools=tools_typed)
        stream_ids = (
            tok.encode(" to=self") + [200023] + tok.encode("Need weather.") + [200007, 200022]
            + tok.encode("assistant to=get_weather") + [200023]
            + tok.encode('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                         '<atem:parameter name="city">Tokyo</atem:parameter>\n'
                         '<atem:parameter name="days">3</atem:parameter>\n'
                         '<atem:parameter name="zip">00713</atem:parameter>\n'
                         '</atem:invoke>\n</atem:function_calls>')
            + [200007, 200022]
            + tok.encode("assistant to=user") + [200023] + tok.encode("Checking now.") + [200008]
        )
        r_acc, c_acc, t_acc = [], [], []
        for tid in stream_ids:
            r, c, t = router.feed_token(tid)
            if r:
                r_acc.append(r)
            if c:
                c_acc.append(c)
            t_acc.extend(t)
        r, c, t = router.flush()
        if r:
            r_acc.append(r)
        if c:
            c_acc.append(c)
        t_acc.extend(t)

        self.assertEqual("".join(r_acc), "Need weather.")
        self.assertEqual("".join(c_acc), "Checking now.")
        self.assertEqual(len(t_acc), 1)
        self.assertEqual(t_acc[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(t_acc[0]["function"]["arguments"]), {"city": "Tokyo", "days": 3, "zip": "00713"})

    def test_glimmer_tool_policy_coercion_and_edge_cases(self):
        import glimmer_chat

        tok = FakeTokenizer()
        gvmap = {
            "<|begin_of_text|>": 200000,
            "<|end_of_text|>": 200001,
            "<|eom|>": 200007,
            "<|eot|>": 200008,
            "<|start|>": 200022,
            "<|message|>": 200023,
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "count": {"type": "integer"},
                            "a&b": {"type": "string"},
                            "x": {"type": "number"},
                            "untyped_ref": {"$ref": "#/$defs/Id"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "other_fn",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

        # 1. Thinking off + active tools must NOT force to=user<|message|>
        ids, _ = glimmer_chat.build_glimmer_chat_prompt(
            tok, gvmap, [{"role": "user", "content": "code: a <|> b"}], tools, effort="off"
        )
        tail_assistant = [200022] + tok.encode("assistant")
        self.assertEqual(ids[-len(tail_assistant):], tail_assistant)
        # User code containing <|> must be preserved intact
        self.assertIn("code: a <|> b", tok.decode(ids))

        # 2. Effort aliases none -> off, minimal -> low
        self.assertEqual(glimmer_chat.normalize_glimmer_effort("none"), "off")
        self.assertEqual(glimmer_chat.normalize_glimmer_effort("minimal"), "low")

        # 3. Media parts must raise ValueError (HTTP 400 in server.py)
        with self.assertRaises(ValueError):
            glimmer_chat.build_glimmer_chat_prompt(
                tok, gvmap,
                [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
                None, effort="low",
            )

        # 4. Unknown tool_call_id without name must raise ValueError
        with self.assertRaises(ValueError):
            glimmer_chat.build_glimmer_chat_prompt(
                tok, gvmap,
                [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "unknown_123", "content": "ok"}],
                None, effort="low",
            )

        # 5. Reasoning-only assistant history does not emit spurious empty to=user turn
        ids_r, _ = glimmer_chat.build_glimmer_chat_prompt(
            tok, gvmap,
            [{"role": "user", "content": "hi"}, {"role": "assistant", "reasoning_content": "thinking..."}],
            None, effort="low",
        )
        dec_r = tok.decode(ids_r)
        self.assertIn("assistant to=self", dec_r)
        self.assertIn("thinking...", dec_r)
        self.assertNotIn("assistant to=user", dec_r)

        # 6. Schema coercion: anyOf Optional[str], integer rejecting float, HTML-unescaped attr name, 1e999 finite check, $ref
        block = (
            '<atem:function_calls>\n'
            '<atem:invoke name="lookup">\n'
            '<atem:parameter name="order_id">12345</atem:parameter>\n'
            '<atem:parameter name="count">3.0</atem:parameter>\n'
            '<atem:parameter name="a&amp;b">123</atem:parameter>\n'
            '<atem:parameter name="x">1e999</atem:parameter>\n'
            '<atem:parameter name="untyped_ref">999</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        _, calls = glimmer_chat.parse_atem_tool_calls(block, tools=tools)
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["order_id"], "12345")
        self.assertEqual(args["count"], "3.0")
        self.assertEqual(args["a&b"], "123")
        self.assertEqual(args["x"], "1e999")
        self.assertEqual(args["untyped_ref"], "999")

        # 7. Router enforces tool_choice="none", forced function, strips truncated ATEM blocks, drops non-assistant turns
        def run_router(sids, **kwargs):
            r = glimmer_chat.GlimmerStreamRouter(tok, gvmap, **kwargs)
            ra, ca, ta = [], [], []
            for t in sids:
                ro, co, to = r.feed_token(t)
                if ro: ra.append(ro)
                if co: ca.append(co)
                ta.extend(to)
            ro, co, to = r.flush()
            if ro: ra.append(ro)
            if co: ca.append(co)
            ta.extend(to)
            return "".join(ra), "".join(ca), ta

        call_stream = (
            tok.encode(" to=lookup") + [200023]
            + tok.encode('<atem:function_calls><atem:invoke name="lookup"></atem:invoke></atem:function_calls>')
            + [200008]
        )
        _, _, t_none = run_router(call_stream, direct_user=False, tools=None, tool_choice="none")
        self.assertEqual(t_none, [])

        _, _, t_wrong = run_router(
            call_stream, direct_user=False, tools=tools,
            tool_choice={"type": "function", "function": {"name": "other_fn"}},
        )
        self.assertEqual(t_wrong, [])

        trunc_stream = (
            tok.encode(" to=lookup") + [200023]
            + tok.encode('<atem:function_calls><atem:invoke name="lookup"><atem:parameter name="x">1')
        )
        _, c_trunc, t_trunc = run_router(trunc_stream, direct_user=False, tools=tools)
        self.assertEqual(c_trunc, "")
        self.assertEqual(t_trunc, [])

        halluc_stream = (
            tok.encode(" to=user") + [200023] + tok.encode("Hi.") + [200007, 200022]
            + tok.encode("tool lookup") + [200023] + tok.encode("SECRET") + [200008]
        )
        _, c_hal, _ = run_router(halluc_stream, direct_user=False, tools=tools)
        self.assertEqual(c_hal, "Hi.")

    def test_http_body_limit_and_api_key_auth(self):
        class StubEngine:
            ready_info = {"arch": "qwen4"}
            _exit_reason = None

            def is_alive(self):
                return True

        tok = FakeTokenizer()
        vmap = dict(VMAP)
        handler_cls = server.make_handler(StubEngine(), tok, vmap, "test-model", None, api_key="secret-tok")
        httpd = server.ThreadedHTTPServer(("127.0.0.1", 0), handler_cls)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # /health stays accessible without auth
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            # Missing / wrong bearer token -> 401
            conn.request("GET", "/v1/models")
            r = conn.getresponse()
            self.assertEqual(r.status, 401)
            r.read()

            # Valid bearer token -> 200
            conn.request("GET", "/v1/models", headers={"Authorization": "Bearer secret-tok"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            # Oversized Content-Length -> 413 without reading body
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Authorization", "Bearer secret-tok")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(server.MAX_REQUEST_BODY_BYTES + 1))
            conn.endheaders()
            r = conn.getresponse()
            self.assertEqual(r.status, 413)
            r.read()
            conn.close()

            # Malformed Content-Length -> 400
            conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn2.putrequest("POST", "/v1/chat/completions")
            conn2.putheader("Authorization", "Bearer secret-tok")
            conn2.putheader("Content-Length", "not-a-number")
            conn2.endheaders()
            r = conn2.getresponse()
            self.assertEqual(r.status, 400)
            r.read()
            conn2.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_glimmer_multimodal_prompt_expansion(self):
        import glimmer_chat
        tok = FakeTokenizer()
        gvmap = {
            "<|begin_of_text|>": 200000,
            "<|eom|>": 200007,
            "<|eot|>": 200008,
            "<|start|>": 200022,
            "<|message|>": 200023,
            "<|image_start|>": 200080,
            "<|image_end|>": 200081,
            "<|patch|>": 200092,
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s1 = td_p / "img1.sve"
            s2 = td_p / "img2.sve"
            s1.write_bytes(b"SVE1" + struct.pack("<4I", 3, 3, 1, 6656) + b"\x00" * (3 * 6656 * 4))
            s2.write_bytes(b"SVE1" + struct.pack("<4I", 2, 2, 1, 6656) + b"\x00" * (2 * 6656 * 4))

            class StubVision:
                dir = td_p
                def encode_source(self, src):
                    return (s1, 3) if "one" in src else (s2, 2)

            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,one"}},
                    {"type": "text", "text": " vs "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,two"}},
                ],
            }]
            ids, eot, emb_p, cleanup = glimmer_chat.build_glimmer_multimodal_prompt(
                tok, gvmap, msgs, None, effort="off", vision=StubVision(),
                concat_sve_fn=server.concat_sve_files,
            )
            self.assertEqual(eot, 200008)
            self.assertEqual(ids.count(200080), 2)
            self.assertEqual(ids.count(200081), 2)
            self.assertEqual(ids.count(200092), 5)
            self.assertIsNotNone(cleanup)
            self.assertTrue(Path(emb_p).is_file())
            raw = Path(emb_p).read_bytes()
            self.assertEqual(raw[:4], b"SVE1")
            n_tok, _, _, n_embd = struct.unpack("<4I", raw[4:20])
            self.assertEqual((n_tok, n_embd), (5, 6656))
            cleanup.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
