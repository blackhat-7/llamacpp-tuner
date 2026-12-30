"""Measure fresh or growing Glimmer prompts and their one-token follow-ups."""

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
    parser.add_argument(
        "--append", action="store_true", help="Keep each previous prefix in the slot"
    )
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
    previous = 0
    for length in args.lengths:
        if not 1 <= length < len(tokens):
            parser.error(f"need at least {length + 1} tokens in the source")
        if args.append and length <= previous:
            parser.error("each length must exceed the previous follow-up length")
        for end in (length, length + 1):
            prompt = tokens[:end]
            start = time.monotonic()
            result = post(
                args.url + "/completion",
                {
                    "prompt": prompt,
                    "cache_prompt": previous > 0,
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
            if result.get("truncated") or cached + timing["prompt_n"] != end:
                raise RuntimeError("incomplete prompt")
            if not previous - 4 <= cached <= previous:
                raise RuntimeError(f"expected {previous} cached tokens, got {cached}")
            previous = end
        if not args.append:
            previous = 0


if __name__ == "__main__":
    main()
