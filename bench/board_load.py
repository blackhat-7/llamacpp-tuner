"""Grade two long code requests, starting the second during the first stream."""

import argparse
import json
import threading
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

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

    def events(response: Any) -> Iterator[bytes]:
        for line in response:
            if (
                index == 0
                and not ready.is_set()
                and line.startswith(b"data: ")
                and line.strip() != b"data: [DONE]"
            ):
                for choice in json.loads(line[6:]).get("choices", []):
                    delta = choice.get("delta", {})
                    if any(
                        delta.get(k)
                        for k in ("content", "reasoning", "reasoning_content")
                    ):
                        ready.set()
            yield line

    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as response:
        row = agent.stream(events(response), started)
    passed = row["finish"] == "stop" and agent.grade(
        name, row["text"], row["calls"], expected
    )
    return {
        "case": name,
        "passed": passed,
        "start": started,
        "end": time.monotonic(),
        **{
            k: row[k]
            for k in (
                "prompt",
                "cached",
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
    return {
        "overlapped_requests": rows[1]["start"] < rows[0]["end"],
        "overlapped_streams": rows[1]["start"] + rows[1]["ttft_s"] < rows[0]["end"],
        "elapsed_s": max(r["end"] for r in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6868")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument(
        "--chars",
        type=int,
        default=146000,
        help="Use 922000 for roughly 200K tokens on Muse.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            measure(args.url.rstrip("/"), args.model, args.seed, args.chars), indent=2
        )
    )
