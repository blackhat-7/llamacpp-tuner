"""Measure cold Glimmer reads and a cached follow-up on the same token IDs."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def post(url: str, body: dict) -> dict:
    request = Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("lengths", nargs="+", type=int)
    parser.add_argument("--url", default="http://127.0.0.1:6878")
    args = parser.parse_args()
    tokens = post(
        args.url + "/tokenize",
        {
            "content": args.source.read_text(),
            "add_special": True,
            "parse_special": True,
        },
    )["tokens"]
    for length in args.lengths:
        if not 1 <= length < len(tokens):
            parser.error(f"need at least {length + 1} tokens in the source")
        for reuse in (False, True):
            prompt = tokens[: length + int(reuse)]
            start = time.monotonic()
            result = post(
                args.url + "/completion",
                {
                    "prompt": prompt,
                    "cache_prompt": reuse,
                    "n_predict": 1,
                    "temperature": 1,
                    "top_p": 0.95,
                    "top_k": 64,
                    "min_p": 0,
                    "seed": 42,
                    "stream": False,
                },
            )
            elapsed = time.monotonic() - start
            timing = result["timings"]
            cached = timing["cache_n"]
            print(
                json.dumps(
                    {
                        "tokens": len(prompt),
                        "cached": cached,
                        "processed": timing["prompt_n"],
                        "prompt_ms": timing["prompt_ms"],
                        "rate": timing["prompt_per_second"],
                        "wall_s": elapsed,
                    }
                ),
                flush=True,
            )
            if result.get("truncated") or (
                not reuse and (cached or timing["prompt_n"] != length)
            ):
                raise RuntimeError("cold read was truncated or reused tokens")
            if reuse and cached < length - 4:
                raise RuntimeError("lost the prompt on the follow-up")


if __name__ == "__main__":
    main()
