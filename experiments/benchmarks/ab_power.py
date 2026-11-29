"""How many questions does an A/B need? Same-model setting changes in public results.

For each pair (A -> B) with 2 samples per item: items needed for 80% power at the
observed gap when (1) both arms run fresh, one sample each; (2) A's per-item rate is
known from an earlier run and only B runs; (3) as (2), but only on items A failed in
its first sample (A's second sample estimates A there, so selection does not bias it).

    uv run --no-project --with numpy python -I ab_power.py smallmath.csv
"""

import csv
import sys

import numpy as np

by = {}
for r in csv.DictReader(open(sys.argv[1])):
    by.setdefault(r["model_name"], {}).setdefault(int(r["item"]), []).append(
        (int(r["ok"]), int(r["tok"]))
    )
PAIRS = [
    ("GPT-6 Luna (low)", "GPT-6 Luna (medium)"),
    ("GPT-6.1 Terra (low)", "GPT-6.1 Terra (medium)"),
    ("GPT-6.1 Sol (low)", "GPT-6.1 Sol (high)"),
    ("Gemma 4 31B (off)", "Gemma 4 26B A4B (off)"),
    ("Claude-Sonnet-5.5 (low)", "Inkling 2 Mini (minimal)"),
]
Z = 7.85  # (1.96 + 0.84)^2: two-sided 5% test, 80% power
for a, b in PAIRS:
    items = sorted(set(by[a]) & set(by[b]))
    A = np.array([[o for o, _ in by[a][i]] for i in items], float)
    B = np.array([[o for o, _ in by[b][i]] for i in items], float)
    tb = np.array([np.mean([t for _, t in by[b][i]]) for i in items])
    gap = B.mean() - A.mean()
    n_fresh = Z * (B[:, 0] - A[:, 0]).var() / gap**2
    n_prior = Z * (B[:, 1] - A.mean(1)).var() / gap**2
    m = A[:, 0] < 1
    gap_m = B[m, 0].mean() - A[m, 1].mean()
    n_focus = Z * (B[m, 0] - A[m, 1]).var() / gap_m**2 if gap_m > 0 else float("inf")
    print(
        f"{a} -> {b}: gap {100 * gap:+.1f} | items needed: fresh {n_fresh:.0f}, B only {n_prior:.0f}, "
        f"B on A's misses {n_focus:.0f} ({100 * m.mean():.0f}% of items, gap there {100 * gap_m:+.1f}, "
        f"~{n_focus * tb[m].mean() / 130 / 60:.0f} min at 130 t/s)"
    )
