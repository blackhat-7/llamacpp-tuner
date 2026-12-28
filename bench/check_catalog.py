"""Audit the board's pinned model files without credentials or weight downloads.

Run `uv run python bench/check_catalog.py` from a checkout. A changed file
on main needs a new recipe review. Never move a measurement to a new hash.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from httpx import TransportError
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

MANIFEST = Path(__file__).resolve().parents[1] / "llamacpp_tuner/boards/weights.json"


def artifacts(groups: dict) -> dict[tuple[str, str], dict[str, tuple[int, str]]]:
    expected = defaultdict(dict)
    for repo, group in groups.items():
        for files in group["weights"].values():
            for f in files:
                expected[repo, group["revision"]][f["file"]] = (f["bytes"], f["sha256"])
        for kind in ("draft", "projector"):
            if f := group.get(kind):
                expected[f["repo"], f["revision"]][f["file"]] = (
                    f["bytes"],
                    f["sha256"],
                )
    return expected


def audit(
    api: HfApi, repo: str, revision: str, expected: dict[str, tuple[int, str]]
) -> list[str]:
    problems = []
    for ref in (revision, "main"):
        label = f"{repo}@{ref[:12]}"
        try:
            info = api.model_info(repo, revision=ref, files_metadata=True, timeout=20)
        except (HfHubHTTPError, TransportError) as exc:
            problems.append(
                f"{label}: metadata unavailable ({type(exc).__name__}). Check the repository and retry."
            )
            continue
        if ref == revision and info.sha != revision:
            problems.append(f"{label}: Hub returned a different revision ({info.sha}).")
            continue
        indexed = {
            f.rfilename: (f.size, f.lfs.sha256 if f.lfs else None)
            for f in info.siblings or []
        }
        for path, pinned in expected.items():
            actual = indexed.get(path)
            if actual != pinned:
                reason = (
                    "missing"
                    if actual is None
                    else f"expected {pinned}, found {actual}"
                )
                problems.append(
                    f"{label}/{path}: {reason}. Review https://huggingface.co/{repo}/tree/{info.sha}"
                )
    return problems


def main() -> int:
    api = HfApi(token=False)
    pins = artifacts(json.loads(MANIFEST.read_text(encoding="utf-8")))
    count = 0
    for (repo, revision), files in pins.items():
        problems = audit(api, repo, revision, files)
        for issue in problems:
            print(issue)
        count += len(problems)
    print(
        f"{sum(map(len, pins.values()))} files across {len(pins)} pins. {count} issues."
    )
    return int(bool(count))


if __name__ == "__main__":
    raise SystemExit(main())
