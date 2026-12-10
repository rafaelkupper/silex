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

    def test_engine_client_http_503_cancel_and_daemon_exit(self):
        mock_script = r"""
import os, sys, time
print('READY {"gpus":1,"max_slots":4}', flush=True)
cancelled = []
for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if line.startswith("CANCEL "):
        cancelled.append(line.split()[1])
        continue
    if line.startswith("SUBMIT "):
        parts = line.split()
        rid = parts[1]
        max_toks = int(parts[2])
        ids_path = parts[9]
        try:
            os.unlink(ids_path)
        except OSError:
            pass
        if max_toks == 9991:
            print(f"ERR {rid} KV cache pool exhausted during prefill", flush=True)
        elif max_toks == 9992:
            # Crash daemon abruptly while request is in flight!
            sys.exit(17)
        else:
            # Emit "ok" bytes (10 + ord('o'), 10 + ord('k'))
            print(f"TOK {rid} {10 + ord('o')}", flush=True)
            print(f"TOK {rid} {10 + ord('k')}", flush=True)
            print(f'DONE {rid} {{"prefill_ms":1.0,"decode_ms":2.0}}', flush=True)
"""
        engine = server.EngineClient([sys.executable, "-u", "-c", mock_script])
        tok = FakeTokenizer()
        httpd = server.ThreadedHTTPServer(("127.0.0.1", 0), server.make_handler(engine, tok, VMAP, "test-model", None))
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # 1. /health returns 200 while alive
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            # 2. Streaming KV exhaustion returns HTTP 503 (NOT empty 200!)
            body = json.dumps({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 9991,
                "stream": True,
            })
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            data = json.loads(r.read().decode("utf-8"))
            self.assertEqual(r.status, 503)
            self.assertIn("KV cache", data["error"]["message"])

            # 3. Normal streaming request succeeds with "ok"
            body_ok = json.dumps({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "stream": True,
            })
            conn.request("POST", "/v1/chat/completions", body=body_ok, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            raw_sse = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn('"content": "o"', raw_sse)
            self.assertIn('"content": "k"', raw_sse)
            self.assertIn("data: [DONE]", raw_sse)

            # 4. Daemon crash wakes up pending request with HTTP 503 AND flips /health to 503!
            body_crash = json.dumps({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 9992,
                "stream": False,
            })
            conn.request("POST", "/v1/chat/completions", body=body_crash, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            err_body = json.loads(r.read().decode("utf-8"))
            self.assertEqual(r.status, 503)
            self.assertIn("exited", err_body["error"]["message"])

            # Give reader thread a moment to settle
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


if __name__ == "__main__":
    unittest.main()
