"""Measure reuse when only the question at the end of a Nano prompt changes."""

import argparse
import json

from agent import check_nano, context, grade, run, user


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6879")
    parser.add_argument("--long", action="store_true", help="Include the 208K document")
    parser.add_argument(
        "--nano-experts",
        type=int,
        help="Check idle one-slot Nano and this resident expert count",
    )
    parser.add_argument(
        "--require-checkpoint",
        action="store_true",
        help="Stop if a changed question rereads more than the last checkpoint interval",
    )
    args = parser.parse_args()
    url = args.url.rstrip("/")
    if args.nano_experts is not None:
        check_nano(url, args.nano_experts)
    sizes = [54000, 240000]
    if args.long:
        sizes.append(922000)
    questions = (
        ("current", (0, 1, 2)),
        ("retired", (3, 4, 5)),
        ("current", (1, 2, 0)),
    )
    for size in sizes:
        prompt, _, keys = context(42, size)
        base = prompt["content"].rsplit("End of dump.", 1)[0]
        for turn, (field, indices) in enumerate(questions):
            order = ", ".join(("west", "north", "east")[i % 3] for i in indices)
            query = (
                "End of dump. Find the three DEPLOY records. "
                f"Return only a JSON array of {field} IDs in order {order}."
            )
            row = run(
                url,
                {
                    "model": "mistral-nano",
                    "messages": [user(base + query)],
                    "temperature": 1,
                    "top_p": 1,
                    "top_k": 0,
                    "min_p": 0.005,
                    "reasoning_effort": "high",
                    "seed": 42,
                    "cache_prompt": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            row["pass"] = row["finish"] == "stop" and grade(
                "recall", row["text"], row["calls"], [keys[i] for i in indices]
            )
            print(json.dumps(row), flush=True)
            if not row["pass"]:
                raise SystemExit("A branch returned an incomplete or incorrect answer")
            if size == 922000 and not 200000 <= row["prompt"] < 260000:
                raise SystemExit(
                    f"Expected 200K to 260K tokens, measured {row['prompt']}"
                )
            # The first read can share a prefix with an earlier document. Only
            # changed questions should hit the last 2048-token state before the 64-token tail.
            if args.require_checkpoint and turn > 0:
                cached = row["cached"]
                if cached is None or cached <= 0 or not 0 < row["read"] <= 2048 + 64:
                    raise SystemExit(
                        "Expected a near-end checkpoint on the changed question"
                    )


if __name__ == "__main__":
    main()
