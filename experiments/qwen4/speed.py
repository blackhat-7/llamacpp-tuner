#!/usr/bin/env python3
"""Decode, prompt-read and recall speed of a llama-server, one request or several at once.

build: a code-dump prompt of N tokens (the server's /tokenize) with three "deploy key" facts at 10/50/90% depth,
       from a llama.cpp source tree (--src).
run:   after that prompt, ask for code, prose or the three facts at the sampling clients get (temperature 1,
       top-p 0.95, top-k 20, thinking off); print the server's timings. --parallel N sends N copies at once, each
       with its own cache-busting first line, and adds their decode speeds.
Results are appended to $LCT_HOME/experiments/qwen4/results.jsonl.
"""

import argparse
import json
import os
import pathlib
import threading
import time
import urllib.request

NEEDLES = [("Lark", "amber-falcon-7319"), ("Moss", "quiet-harbor-2264"), ("Fern", "copper-lantern-5081")]
QUESTIONS = {
    "code": "Ignore the dump above for this task. Write a self-contained C++17 program: an LRU cache "
    "class template with get/put/erase and a capacity, plus a main() that tests it with asserts. "
    "Output only the code.",
    "prose": "Ignore the dump above for this task. In plain English, write about 400 words on how the "
    "printing press changed Europe. No headings, no lists.",
    "recall": "Somewhere in the dump above are three comments of the form 'NOTE: the deploy key for "
    "project X is Y.' List each project and its key, one per line as 'X: Y'. Output nothing else.",
}
MAX_TOKENS = {"code": 700, "prose": 700, "recall": 80}
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
LCT_HOME = pathlib.Path(os.environ.get("LCT_HOME", pathlib.Path(__file__).resolve().parents[2] / "tmp"))
RESULTS = LCT_HOME / "experiments" / "qwen4" / "results.jsonl"


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def n_tokens(server: str, text: str) -> int:
    return len(post(f"{server}/tokenize", {"content": text})["tokens"])


def build(args: argparse.Namespace) -> None:
    src = pathlib.Path(args.src)
    files = sorted(p for d in ("src", "ggml/src", "common", "tools") for p in (src / d).rglob("*")
                   if p.suffix in {".cpp", ".c", ".h"} and p.is_file())
    parts, chars = [], 0
    for p in files:
        parts.append(f"// FILE: {p.relative_to(src)}\n{p.read_text(errors='replace')}\n")
        chars += len(parts[-1])
        if chars > args.tokens * 4.5:
            break
    text = "".join(parts)
    lo, hi = 0, len(text)  # longest prefix (cut at a newline) within the token budget
    while hi - lo > 2000:
        mid = text.rfind("\n", 0, (lo + hi) // 2) + 1
        if n_tokens(args.server, text[:mid]) <= args.tokens - 200:
            lo = mid
        else:
            hi = mid
    text = text[:lo]
    for frac, (proj, key) in zip((0.9, 0.5, 0.1), reversed(NEEDLES)):
        at = text.find("\n", int(len(text) * frac)) + 1
        text = text[:at] + f"// NOTE: the deploy key for project {proj} is {key}.\n" + text[at:]
    pathlib.Path(args.out).write_text(text)
    print(f"{args.out}: {n_tokens(args.server, text)} tokens, {len(text)} chars")


def ask(server: str, context: str, kind: str, extra: dict) -> dict:
    body = {
        "messages": [{"role": "user", "content": f"{context}\n\n{QUESTIONS[kind]}"}],
        "max_tokens": MAX_TOKENS[kind],
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **SAMPLING,
        **extra,
    }
    req = urllib.request.Request(f"{server}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    usage, timings, out = {}, {}, []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            obj = json.loads(line[5:])
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings
            for ch in obj.get("choices", []):
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    last = time.time()
                    first = first or last
                    out.append(piece)
    text = "".join(out)
    res = {
        "kind": kind,
        "prompt_tokens": usage.get("prompt_tokens"),
        "ttft_s": round((first or time.time()) - t0, 2),
        "gen_tokens": usage.get("completion_tokens", 0),
        "wall_s": round((last or time.time()) - t0, 2),
    }
    if timings:
        res["decode_tps"] = round(timings.get("predicted_per_second", 0), 1)
        res["prompt_tps"] = round(timings.get("prompt_per_second", 0), 1)
        res["prompt_n"] = timings.get("prompt_n")
        if timings.get("draft_n"):
            res["draft_accept"] = round(timings["draft_n_accepted"] / timings["draft_n"], 2)
    if kind == "recall":
        res["recall"] = sum(key in text for _, key in NEEDLES)
    return res


def run(args: argparse.Namespace) -> None:
    context = pathlib.Path(args.prompt).read_text() if args.prompt else ""
    extra = json.loads(args.extra) if args.extra else {}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds.split(","):
        results: list[dict] = [{} for _ in range(args.parallel)]

        def one(i: int) -> None:
            # a distinct first line per request, so parallel copies share no cached prefix
            results[i] = ask(args.server, f"[request {i} {time.time()}]\n{context}", kind, extra)

        t0 = time.time()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(args.parallel)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        res = {"label": args.label, "prompt_file": args.prompt, "parallel": args.parallel, **results[0]}
        if args.parallel > 1:
            res["each_tps"] = [r.get("decode_tps") for r in results]
            res["sum_tps"] = round(sum(r.get("gen_tokens", 0) for r in results) / (time.time() - t0), 1)
        print(json.dumps(res), flush=True)
        with open(RESULTS, "a") as f:
            f.write(json.dumps(res) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--server", required=True)
    b.add_argument("--src", required=True, help="a llama.cpp source tree to dump")
    b.add_argument("--tokens", type=int, required=True)
    b.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--server", required=True)
    r.add_argument("--prompt", default="", help="context file; empty for a short prompt")
    r.add_argument("--label", required=True)
    r.add_argument("--kinds", default="code,prose,recall")
    r.add_argument("--parallel", type=int, default=1)
    r.add_argument("--extra", default="", help="JSON merged into each request body")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
