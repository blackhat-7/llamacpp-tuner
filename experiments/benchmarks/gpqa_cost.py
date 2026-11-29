"""Where do GPQA tokens go, and what would a 15-minute run have said? Two gpqa.py runs.

    python3 -I gpqa_cost.py flash.jsonl inkling.jsonl
"""

import json
import random
import statistics as st
import sys

F, I = ({r["idx"]: r for r in map(json.loads, open(f))} for f in sys.argv[1:3])
common = sorted(set(F) & set(I))
groups = {}
for i in common:
    groups.setdefault((F[i]["correct"], I[i]["correct"]), []).append(i)
for (fa, ia), v in sorted(groups.items(), reverse=True):
    ft = [F[i]["completion_tokens"] for i in v]
    print(
        f"A right {fa!s:5} B right {ia!s:5}: {len(v):3} items, A median {st.median(ft):6.0f} tok, "
        f"B median {st.median(I[i]['completion_tokens'] for i in v):6.0f} tok"
    )
both = groups.get((True, True), [])
share = sum(F[i]["completion_tokens"] for i in both) / sum(F[i]["completion_tokens"] for i in common)
print(f"share of A's tokens on items both got right: {share:.0%}")

rng = random.Random(1)
scores, flips, n = {"A": [], "B": []}, 0, 4000
for _ in range(n):
    order = common[:]
    rng.shuffle(order)
    res = {}
    for name, R in (("A", F), ("B", I)):
        t = k = m = 0
        for i in order:
            if t + R[i]["seconds"] > 900:
                break
            t += R[i]["seconds"]
            m += 1
            k += R[i]["correct"]
        res[name] = k / m
        scores[name].append(k / m)
    flips += res["A"] < res["B"]
for name, s in scores.items():
    s.sort()
    print(f"15-min run, {name}: score 5th-95th percentile {s[n // 20]:.2f}-{s[-n // 20]:.2f}")
print(f"15-min runs that rank B above A: {flips / n:.0%}")
