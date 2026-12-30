"""Measure reuse when only the question at the end of a Nano prompt changes."""

import argparse
import json

from agent import context, grade, run, user


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6879")
    parser.add_argument("--long", action="store_true", help="Include the 208K document")
    args = parser.parse_args()
    sizes = [54000, 240000]
    if args.long:
        sizes.append(922000)
    passed = True
    for size in sizes:
        prompt, _, keys = context(42, size)
        base = prompt["content"].rsplit("End of dump.", 1)[0]
        for field, indices in (
            ("current", (0, 1, 2)),
            ("retired", (3, 4, 5)),
            ("current", (1, 2, 0)),
        ):
            order = ", ".join(("west", "north", "east")[i % 3] for i in indices)
            query = (
                "End of dump. Find the three DEPLOY records. "
                f"Return only a JSON array of {field} IDs in order {order}."
            )
            row = run(
                args.url.rstrip("/"),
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
            passed &= row["pass"]
            print(json.dumps(row), flush=True)
    if not passed:
        raise SystemExit("A branch returned an incomplete or incorrect answer")


if __name__ == "__main__":
    main()
