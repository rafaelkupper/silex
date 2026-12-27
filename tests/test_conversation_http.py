#!/usr/bin/env python3
"""Exercise conversation reuse through an isolated Silex HTTP server and real daemon."""

import argparse
import contextlib
import sys
import threading
from pathlib import Path

from test_glimmer_http import req_json, req_sse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from server import EngineClient, ThreadedHTTPServer, load_qwen4_tokenizer, make_handler


def check_conversation(url, glimmer):
    system = (
        "Please answer each question with exactly the requested code. Use the record in the user "
        "message as the only authoritative data. Return digits alone, without a label, quote marks, "
        "units, punctuation, a lead-in or any other comments. The reports refer to unrelated "
        "inspections and do not change codes."
    )
    document = ("Birch code is 326894.\n" + "Routine daily inspection completed without delay.\n" * 410
                + "Violet code is 945113.\nWhat is the Birch code? Answer with digits only.")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": document}]

    def request(expected, *, stream, reuse=(0, 0), temperature=0):
        body = dict(model="test", messages=messages, stream=stream, max_tokens=24,
                    temperature=temperature, seed=832, reasoning_effort="off")
        if stream:
            _, answer, _, result = req_sse(url, body)
        else:
            status, result = req_json(url, body)
            assert status == 200, result
            answer = result["choices"][0]["message"]["content"]
        assert answer.strip() == expected, (answer, expected)
        usage, timings = result["usage"], result["timings"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        total = usage["prompt_tokens"]
        assert reuse[0] <= cached <= reuse[1] and cached < total, usage
        assert usage["total_tokens"] == total + usage["completion_tokens"]
        assert timings["prefilled_tokens"] == total - cached
        if stream:
            assert timings["prompt_per_second"] == round(1000 * (total - cached) / timings["prefill_ms"], 2)
        else:
            assert timings["cached_tokens"] == cached and timings["prompt_tokens"] == total
        print(f"[PASS] stream={stream} answer={expected} reused={cached}/{total}", flush=True)
        return usage

    first = request("326894", stream=False)
    messages.extend([
        {"role": "assistant", "content": "326894"},
        {"role": "user", "content": "What is the Violet code? Answer with digits only."},
    ])
    if glimmer:
        # A speculative tree can match tokens past EOT. Only the visible reply belongs in the cache.
        full = first["total_tokens"]
        request("945113", stream=True, reuse=(full, full))
    messages[2]["content"] = "Birch: 326894"
    request("945113", stream=True, reuse=(2000, 4096))
    request("945113", stream=False, reuse=(2000, 4096))
    messages[1]["content"] = document.replace("326894", "706162").replace("945113", "251391")
    request("251391", stream=False, reuse=(0, 256))
    messages[0]["content"] = "Different dataset. " + system
    messages[1]["content"] = document.replace("945113", "132711")
    request("132711", stream=True)
    request("132711", stream=True, reuse=(2000, 4096), temperature=0.1)
    _, text, _, stopped = req_sse(url, dict(model="test", messages=messages, stream=True,
                                          max_tokens=24, temperature=0, seed=832,
                                          reasoning_effort="off", stop="71"))
    assert text.strip() == "132" and stopped["choices"][0]["finish_reason"] == "stop", stopped
    if "prompt_tokens_details" not in stopped["usage"]:
        assert "prefilled_tokens" not in stopped["timings"], stopped
    print("[PASS] stop string", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("daemon", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if len(args.daemon) < 2 or args.daemon[0] != "--":
        parser.error("pass the daemon command after --")
    tok, vocab = load_qwen4_tokenizer(args.tokenizer)
    with contextlib.closing(EngineClient(args.daemon[1:])) as engine:
        assert engine.ready_info["prefix_cache"], "enable SILEX_PREFIX_CACHE"
        glimmer = engine.ready_info.get("arch") == "muse_glimmer"
        if glimmer:
            assert engine.ready_info["turn_cache"], "enable SILEX_GLIMMER_TURN_CACHE"
        handler = make_handler(engine, tok, vocab, "test", None, "auto")
        with ThreadedHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                check_conversation(f"http://127.0.0.1:{server.server_port}/v1/chat/completions", glimmer)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
