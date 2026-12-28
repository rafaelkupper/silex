#!/usr/bin/env python3
"""Measure cold prefill, exact retries and follow-ups with the Silex daemon.

Run once per configuration with the daemon and its arguments after --.
Output is JSON Lines. Timing excludes startup, tokenization and warm-up.
"""

import argparse
import contextlib
import hashlib
import itertools
import json
import random
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from server import EngineClient, build_chat_prompt, build_glimmer_chat_prompt, load_qwen4_tokenizer


def fingerprint(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def fixture(tok, vocab, arch, length, seed, case):
    rng = random.Random(seed)
    codes = rng.sample(range(100000, 1000000), 2)
    marker = "STATIONLOG"
    system = (
        f"Archive {seed}. Read station logs and answer questions about them. "
        "When asked for a code, respond with the six decimal digits of the code only. "
        "Do not include labels, punctuation, explanations, or units. "
        "A routine inspection does not change any code."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{marker}\nWhat is the code for Cedar?"},
    ]

    def render():
        if arch == "glimmer":
            ids, eos = build_glimmer_chat_prompt(tok, vocab, messages, None, "off")
        else:
            ids, _, _ = build_chat_prompt(tok, vocab, messages, None, "off", None)
            eos = vocab["<|im_end|>"]
        return ids, eos

    first, eos = render()
    needle = tok.encode(marker)
    (offset,) = [i for i in range(len(first)) if first[i:i + len(needle)] == needle]
    facts = [tok.encode(f"\nThe code for {name} is {n}.\n")
             for name, n in zip(("Cedar", "Quartz"), codes)]
    room = length - len(first) + len(needle) - sum(map(len, facts))
    if room < 32:
        raise ValueError(f"{length} tokens cannot fit the fixture")
    filler = []
    while len(filler) < room:
        filler.extend(tok.encode("".join(
            f"Inspection {rng.randrange(10000)}: station {rng.randrange(500)} "
            f"recorded {rng.randrange(9999)} units.\n" for _ in range(64)
        )))
    document = filler[:room]
    for depth, fact in zip((80, 20), facts):
        index = room * depth // 100
        document[index:index] = fact
    first[offset:offset + len(needle)] = document
    if case == "cold":
        return [(first, eos, codes[0])]
    if case == "retry":
        return [(first, eos, codes[0])] * 2

    def next_turn(code):
        ids, _ = render()
        (start,) = [i for i in range(len(ids)) if ids[i:i + len(needle)] == needle]
        ids[start:start + len(needle)] = document
        return ids, eos, code

    if case == "dialogue":
        turns = [(first, eos, codes[0])]
        names = ("Cedar", "Quartz")
        for turn, edit in enumerate(("exact", "space", "label", "exact", "label", "space", "exact")):
            previous = turn % 2
            current = 1 - previous
            prefix = {"exact": "", "space": " ", "label": names[previous] + ": "}[edit]
            messages.append({"role": "assistant", "content": prefix + str(codes[previous])})
            extra = "".join(f"Inspection {10000 + 8 * turn + i}: station {rng.randrange(500)} "
                            f"recorded {rng.randrange(9999)} units.\n" for i in range(8))
            question = extra + f"What is the code for {names[current]}? Digits only."
            messages.append({"role": "user", "content": question})
            turns.append(next_turn(codes[current]))
        return turns

    if case == "miss":
        messages[0]["content"] = "Revised " + system
    if case == "tool":
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "status", "type": "function",
                 "function": {"name": "read_status", "arguments": "{}"}},
            ]},
            {"role": "tool", "name": "read_status", "tool_call_id": "status", "content": "OK"},
        ])
    else:
        answer = str(codes[0]) if case == "follow" else f"Cedar: {codes[0]}"
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": "What is the code for Quartz? Digits only."})
    return [(first, eos, codes[0]), next_turn(codes[1])]


def measure(engine, tok, prompt, seed, temperature):
    ids, eos, expected = prompt
    start = time.perf_counter()
    _, events = engine.submit(ids, 24, temperature, 1, 0, seed, 1, eos, explicit_seed=True)
    output = []
    while True:
        event, payload = events.get(timeout=300)
        if event == "err":
            raise RuntimeError(payload)
        if event == "done":
            end = time.perf_counter()
            break
        if not output:
            first = time.perf_counter()
        output.append(payload)
    if not output or payload["prompt_tokens"] != len(ids) or payload["generated_tokens"] != len(output):
        raise RuntimeError(f"wrong token counts or empty response: {payload}")
    if "cached_tokens" in payload and not (
        0 <= payload["cached_tokens"] < len(ids)
        and payload["prefilled_tokens"] + payload["cached_tokens"] == len(ids)
    ):
        raise RuntimeError(f"inconsistent cache accounting: {payload}")
    answer = tok.decode(output).strip()
    return dict(payload, expected=str(expected), answer=answer, exact=answer == str(expected),
                prompt_sha256=fingerprint(ids), output_sha256=fingerprint(output),
                ttft_ms=round((first - start) * 1000, 3), wall_ms=round((end - start) * 1000, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("glimmer", "qwen4"), required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192])
    parser.add_argument("--case", choices=("cold", "retry", "follow", "rewrite", "tool", "miss", "dialogue"),
                        nargs="+", default=["rewrite"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("daemon", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.daemon[:1] != ["--"] or len(args.daemon) < 2 or args.repeats < 1 or min(args.lengths) < 256:
        parser.error("supply positive repeats, lengths >= 256, and -- followed by the daemon command")
    tok, vocab = load_qwen4_tokenizer(args.tokenizer)
    with contextlib.redirect_stdout(sys.stderr):
        engine = EngineClient(args.daemon[1:])
    with contextlib.closing(engine):
        ready = engine.ready_info
        if "--dflash2" in args.daemon and not ready["dflash2"]:
            raise RuntimeError("DFlash-2 failed to load")
        print(json.dumps({"ready": ready, "temperature": args.temperature}), flush=True)
        warmup_case = "cold" if args.case[0] == "dialogue" else args.case[0]
        warmup = fixture(tok, vocab, args.arch, 1024, args.seed - 1, warmup_case)
        evictions = 0
        for prompt in warmup:
            row = measure(engine, tok, prompt, args.seed - 1, args.temperature)
            evictions = row.get("cache_evictions_total", 0)
        seed = args.seed
        for trial in range(args.repeats):
            for case, length in itertools.product(args.case, args.lengths):
                prompts = fixture(tok, vocab, args.arch, length, seed, case)
                for turn, prompt in enumerate(prompts, 1):
                    row = measure(engine, tok, prompt, seed, args.temperature)
                    if (turn == 1 or case == "miss") and row.get("cached_tokens", 0):
                        raise RuntimeError(f"unexpected hit on cold turn: {row}")
                    if "cache_evictions_total" in row:
                        row["evictions"] = row["cache_evictions_total"] - evictions
                        evictions = row["cache_evictions_total"]
                    print(json.dumps(dict(row, trial=trial, case=case, length=length, turn=turn)), flush=True)
                seed += 1


if __name__ == "__main__":
    main()
