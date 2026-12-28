#!/usr/bin/env python3
"""Exercise conversation reuse through an isolated Silex HTTP server and real daemon."""

import argparse
import contextlib
import json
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


def check_glimmer_history_edits(url):
    records = "".join(f"Archive {i} checked.\n" for i in range(280))
    prefix = "Ignore the following records. Answer the question below them.\n" + records

    system = {"role": "system", "content": (
        "The user is checking an archive. Ignore record identifiers and routine status lines. "
        "Give a short, direct answer to the question at the end of the records."
    )}

    def complete(messages, tools=None, previous=None):
        status, result = req_json(url, dict(
            model="test", messages=[system, *messages], tools=tools, temperature=0, max_tokens=384,
            reasoning_effort="low" if tools is None else "off", seed=743, stream=False))
        assert status == 200, status
        usage = result["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if previous is None:
            assert cached == 0, usage
        else:
            # Neither a system-only hit nor a replay of the original assistant turn is valid.
            assert previous - 550 <= cached < previous, (previous, usage)
        assert cached + result["timings"]["prefilled_tokens"] == usage["prompt_tokens"]
        return result["choices"][0]["message"], usage["prompt_tokens"], cached

    chat = [{"role": "user", "content": prefix + "What is the capital of France? Answer in one sentence."}]
    answer, length, _ = complete(chat)
    assert answer.pop("reasoning_content", ""), "expected a reasoning channel to remove"
    assert "Paris" in answer["content"]
    chat.extend([answer, {"role": "user", "content": "And the capital of Portugal?"}])
    follow, _, reused = complete(chat, previous=length)
    assert "Lisbon" in follow["content"]
    print(f"[PASS] removed reasoning, reused={reused}/{length}", flush=True)

    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        }, "required": ["city", "units"]},
    }}]
    question = prefix + "Check the current weather in Tokyo in celsius."
    chat = [{"role": "user", "content": question}]
    answer, length, _ = complete(chat, tools)
    call, = answer["tool_calls"]
    fn = call["function"]
    args = json.loads(fn["arguments"])
    assert fn["name"] == "get_weather" and "tokyo" in args["city"].lower() and args["units"] == "celsius"
    fn["arguments"] = json.dumps(dict(reversed(args.items())), indent=2)
    chat.extend([answer, {"role": "tool", "tool_call_id": call["id"], "content": '{"temperature_c": 17}'}])
    follow, _, reused = complete(chat, tools, length)
    assert "17" in follow["content"]
    print(f"[PASS] reordered tool arguments, reused={reused}/{length}", flush=True)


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
                url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
                check_conversation(url, glimmer)
                if glimmer:
                    check_glimmer_history_edits(url)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
