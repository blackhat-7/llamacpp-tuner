"""Replay three alternating Glimmer chats with fixed histories at temperature 1."""

import argparse
import json
import time
import urllib.request
from pathlib import Path


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="32K-token C++ source dump")
    parser.add_argument("--url", default="http://127.0.0.1:6878")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="include high reasoning via the streaming chat API",
    )
    args = parser.parse_args()
    source = args.source.read_text()
    shared = source[: int(len(source) * 0.28)]
    size = int(len(source) * 0.185)
    questions = ["What was my workspace?", "Repeat the name again."]
    settings = {
        "model": "muse-glimmer15",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0,
        "seed": 42,
        "reasoning_effort": "high",
    }
    read = 0
    correct = 0
    exact = 0
    start = time.monotonic()
    for turn in range(3):
        for i, name in enumerate(("AMBER", "BLUE", "GREEN")):
            part = source[5000 * i : 5000 * i + size]
            text = (
                f"{shared}\nWorkspace {name}\n{part}\n"
                "Ignore the dump. Write the workspace name in uppercase only."
            )
            messages = [{"role": "user", "content": text}]
            # Fixed history keeps the next input identical even if a response differs.
            for question in questions[:turn]:
                messages.append({"role": "assistant", "content": name})
                messages.append({"role": "user", "content": question})
            if args.chat:
                body = dict(
                    settings,
                    messages=messages,
                    cache_prompt=True,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                request = urllib.request.Request(
                    args.url + "/v1/chat/completions",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                timing = {}
                answer = ""
                with urllib.request.urlopen(request, timeout=180) as response:
                    for line in response:
                        if line.startswith(b"data: {"):
                            event = json.loads(line[6:])
                            timing = event.get("timings") or timing
                            for choice in event.get("choices", []):
                                answer += choice["delta"].get("content") or ""
            else:
                rendered = post(
                    args.url + "/apply-template", dict(settings, messages=messages)
                )
                prompt = rendered["prompt"] + " to=user<|message|>"
                result = post(
                    args.url + "/completion",
                    dict(
                        settings,
                        prompt=prompt,
                        n_predict=64,
                        cache_prompt=True,
                        stream=False,
                    ),
                )
                timing = result["timings"]
                answer = result["content"]
            read += timing["prompt_n"]
            answer = answer.strip()
            correct += name in answer.split()
            exact += answer == name
            print(
                turn,
                name,
                timing["cache_n"],
                timing["prompt_n"],
                repr(answer),
                flush=True,
            )
    print(
        f"{time.monotonic() - start:.2f}s, {read} tokens read, {correct}/9 names, {exact}/9 exact"
    )
    if correct != 9:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
