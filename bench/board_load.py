"""Grade two long code requests, starting the second during the first stream."""

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from experiments.benchmarks import agent


def trial(
    url: str, model: str, index: int, seed: int, size: int, ready: threading.Event
) -> dict:
    suite = agent.cases(seed, False, size)
    name, case, expected = suite[index]
    prefix = suite[-2][1]["messages"][0]["content"].split("\nEnd of dump.")[0]
    question = case["messages"][0]["content"]
    body = {
        "messages": [
            agent.user(
                prefix + "\nEnd of dump. Now solve this separate task.\n" + question
            )
        ],
        "model": model,
        "temperature": 1,
        "top_k": 0,
        "top_p": 1,
        "min_p": 0.005,
        "reasoning_effort": "high",
        "seed": seed,
        "cache_prompt": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )

    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as response:
        row = agent.stream(response, started, ready if index == 0 else None)
    passed = row["finish"] == "stop" and agent.grade(
        name, row["text"], row["calls"], expected
    )
    return {
        "case": name,
        "passed": passed,
        "start": started,
        "end": started + row["wall_s"],
        **{
            k: row[k]
            for k in (
                "prompt",
                "cached",
                "read",
                "finish",
                "wall_s",
                "ttft_s",
                "visible_s",
                "generated",
                "decode_tps",
                "max_gap_s",
            )
        },
    }


def measure(url: str, model: str, seed: int, size: int) -> dict:
    ready = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(trial, url, model, 0, seed, size, ready)
        while not ready.wait(0.1):
            if first.done():
                first.result()
                raise RuntimeError("The first request did not stream content.")
        second = pool.submit(trial, url, model, 1, seed + 1, size, ready)
        rows = [first.result(), second.result()]
    start = rows[0]["start"]
    for r in rows:
        r["start"] -= start
        r["end"] -= start
    elapsed = max(r["end"] for r in rows)
    passed = sum(r["passed"] for r in rows)
    rates = [r["decode_tps"] for r in rows]
    return {
        "overlapped_requests": rows[1]["start"] < rows[0]["end"],
        "overlapped_streams": rows[1]["start"] + rows[1]["ttft_s"] < rows[0]["end"],
        "elapsed_s": elapsed,
        "passed": passed,
        "correct_per_hour": passed * 3600 / elapsed,
        "slowest_tps": min(rates) if None not in rates else None,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6868")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument(
        "--chars", type=int, help="Override source length for another tokenizer"
    )
    parser.add_argument(
        "--long",
        action="store_true",
        help="Require two 200K+ inputs, a fresh second read and 60 tokens/s per reply",
    )
    args = parser.parse_args()
    size = args.chars if args.chars is not None else (922000 if args.long else 146000)
    result = measure(args.url.rstrip("/"), args.model, args.seed, size)
    print(json.dumps(result, indent=2))
    if result["passed"] != 2:
        raise SystemExit("One or both answers failed grading")
    if args.long:
        first, second = result["rows"]
        if not result["overlapped_requests"]:
            raise SystemExit("The second request missed the first reply")
        if min(first["prompt"], second["prompt"], second["read"] or 0) < 200000:
            raise SystemExit(
                "Expected 200K+ context and a second read of 200K+ fresh tokens"
            )
        if result["slowest_tps"] is None or result["slowest_tps"] < 60:
            raise SystemExit("Both replies must measure at least 60 tokens/s")


if __name__ == "__main__":
    main()
