"""Compare teacher-forced next-token predictions from two raw FP32 logit files."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate, targets):
    """Row i predicts targets[i]. KL uses the reference as its first argument."""
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("Expected matching [tokens, vocabulary] matrices")
    rows, vocab = reference.shape
    if (
        not rows
        or targets.shape != (rows,)
        or np.any((targets < 0) | (targets >= vocab))
    ):
        raise ValueError("Each row needs one in-vocabulary target")
    losses = np.empty((rows, 2))
    kl = np.empty(rows)
    agreement = 0
    for i, (a, b, token) in enumerate(zip(reference, candidate, targets, strict=True)):
        logits = np.stack([a, b]).astype(np.float64)
        if not np.all(np.isfinite(logits)):
            raise ValueError(f"Non-finite logits at row {i}")
        logits -= logits.max(axis=1, keepdims=True)
        logits -= np.log(np.exp(logits).sum(axis=1, keepdims=True))
        p, q = logits
        kl[i] = (np.exp(p) * (p - q)).sum()
        losses[i] = -logits[:, token]
        agreement += int(p.argmax() == q.argmax())
    base, trial = losses.mean(axis=0)
    return {
        "rows": rows,
        "mean_kl_nats": float(kl.mean()),
        "p95_kl_nats": float(np.percentile(kl, 95)),
        "top1_agreement": agreement / rows,
        "reference_nll": float(base),
        "candidate_nll": float(trial),
        "perplexity_ratio": float(np.exp(trial - base)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--ids", type=Path, required=True, help="Same token IDs fed to both engines"
    )
    parser.add_argument(
        "--start",
        type=int,
        required=True,
        help="Zero-based input position of the first logit row",
    )
    parser.add_argument("--vocab", type=int, required=True)
    args = parser.parse_args()
    ids = np.array([int(i) for i in args.ids.read_text().replace(",", " ").split()])
    count = len(ids) - args.start
    if args.start < 0 or count < 2 or args.vocab < 2:
        parser.error("Need at least two input positions and vocabulary entries")

    def read(path):
        if path.stat().st_size != count * args.vocab * 4:
            parser.error(f"Expected {count} rows of {args.vocab} FP32 logits in {path}")
        # The final row predicts a token beyond the supplied sequence.
        return np.memmap(path, mode="r", dtype="<f4", shape=(count, args.vocab))[:-1]

    result = compare(read(args.reference), read(args.candidate), ids[args.start + 1 :])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
