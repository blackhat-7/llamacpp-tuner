"""How well do k questions recover a model's full score? Leave-one-model-out on public results.

For each model: fit a Rasch model (one difficulty per item) on the other models, then
test the held-out model with k items, one sample each (as a real run would), and
estimate its full-set score as seen answers + IRT predictions for the unseen items.
Strategies: random items; random items from levels 4-6 ("hard"); adaptive (most informative at the current ability estimate);
adaptive per predicted token. Reports mean / 90th-percentile absolute error in points
and the tokens spent, in units of the model's own median item.

    uv run --no-project --with numpy python -I cat_sim.py smallmath.csv [LO HI]

LO HI: test only held-out models whose full score is in [LO, HI] (others still calibrate).
"""

import csv
import sys

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
models = sorted({r["model_name"] for r in rows})
items = sorted({int(r["item"]) for r in rows})
mi = {m: j for j, m in enumerate(models)}
ii = {it: j for j, it in enumerate(items)}
M, N = len(models), len(items)
samples = [[[] for _ in range(N)] for _ in range(M)]  # (ok, tokens) per model, item
for r in rows:
    samples[mi[r["model_name"]]][ii[int(r["item"])]].append((int(r["ok"]), int(r["tok"])))
Y = np.array([[sum(o for o, _ in s) for s in row] for row in samples], float)
K = np.array([[len(s) for s in row] for row in samples], float)
T = np.array([[np.mean([t for _, t in s]) for s in row] for row in samples])
level = {}
for r in rows:
    level[ii[int(r["item"])]] = int(r["level"] or 0)
HARD = np.array([level[j] >= 4 for j in range(N)])
truth = Y.sum(1) / K.sum(1)
KS = (10, 20, 30, 50, 80)


def sig(x):
    return 1 / (1 + np.exp(-x))


def fit_rasch(Y, K, iters=300, prior=3.0):
    th, b = np.zeros(Y.shape[0]), np.zeros(Y.shape[1])
    for _ in range(iters):
        # Damped Newton steps: undamped ones diverge on items every model solves or fails.
        p = sig(th[:, None] - b[None, :])
        w = K * p * (1 - p)
        th += np.clip(((Y - K * p).sum(1) - th / prior**2) / (w.sum(1) + 1 / prior**2), -1, 1)
        p = sig(th[:, None] - b[None, :])
        w = K * p * (1 - p)
        b -= np.clip(((Y - K * p).sum(0) + b / prior**2) / (w.sum(0) + 1 / prior**2), -1, 1)
    return th, b


def map_theta(b_obs, y_obs, mu, sd):
    th = mu
    for _ in range(60):
        p = sig(th - b_obs)
        g = (y_obs - p).sum() - (th - mu) / sd**2
        th += float(np.clip(g / ((p * (1 - p)).sum() + 1 / sd**2), -1, 1))
    return th


def run(h, strategy, rng, th_cal, b, cost):
    mu, sd = th_cal.mean(), th_cal.std() + 0.3
    used, y, tok, out = [], [], 0.0, {}
    free = np.ones(N, bool)
    # "hard": a fixed random list drawn from levels 4-6 only (same list for every model).
    order = rng.permutation(np.flatnonzero(HARD)) if strategy == "hard" else rng.permutation(N)
    th = mu
    for k in range(1, max(KS) + 1):
        if strategy in ("random", "hard"):
            j = order[k - 1]
        else:
            p = sig(th - b)
            score = p * (1 - p) / (cost if strategy == "cat/token" else 1)
            # Pick among the 5 best so one item set does not repeat every run.
            j = int(rng.choice(np.argsort(np.where(free, score, -1))[-5:]))
        free[j] = False
        ok, t = samples[h][j][rng.integers(len(samples[h][j]))]
        used.append(j)
        y.append(ok)
        tok += t
        th = map_theta(b[used], np.array(y, float), mu, sd)
        if k in KS:
            out[k] = (np.mean(y), (sum(y) + sig(th - b[free]).sum()) / N, tok)
    return out


rng = np.random.default_rng(0)
res = {s: {k: [] for k in KS} for s in ("random", "hard", "cat", "cat/token")}
lo, hi = (float(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0.0, 1.0)
for h in (h for h in range(M) if lo <= truth[h] <= hi):
    keep = np.arange(M) != h
    th_cal, b = fit_rasch(Y[keep], K[keep])
    cost = np.median(T[keep] / np.median(T[keep], axis=1, keepdims=True), axis=0)
    for s in res:
        for _ in range(40):
            o = run(h, s, rng, th_cal, b, cost)
            for k in KS:
                raw, irt, tok = o[k]
                res[s][k].append((abs(raw - truth[h]), abs(irt - truth[h]), tok / np.median(T[h])))
tested = sum(lo <= t <= hi for t in truth)
print(f"{M} models x {N} items; full scores {truth.min():.2f}-{truth.max():.2f}; {tested} tested")
print("strategy     k  MAE raw  MAE IRT  P90 IRT  tokens (x model's median item)")
for s in res:
    for k in KS:
        a = np.array(res[s][k])
        print(
            f"{s:10} {k:3}  {100 * a[:, 0].mean():6.1f}  {100 * a[:, 1].mean():6.1f}  "
            f"{100 * np.percentile(a[:, 1], 90):6.1f}  {a[:, 2].mean():7.1f}"
        )
