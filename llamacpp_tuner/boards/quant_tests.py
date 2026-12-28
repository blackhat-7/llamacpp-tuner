"""Select published OpenEvals Terminal-Bench 2.1 Pi references for reviewed builds.

https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard
The source identifies a repository, quant label and engine. It does not
establish identical files, runtime settings, context usage or local speed.
"""

from __future__ import annotations

import json
import re
from http.client import HTTPException, HTTPSConnection

_PATH = "/spaces/OpenEvals/local-llm-leaderboard/raw/{}/tb21.json"
_LIMIT = 2**20
_EFFORT = ("default", "low", "medium", "high", "xhigh", "max")
_SHA = re.compile(r"[0-9a-f]{40}")


def _candidates(recipes: list[dict]) -> dict[tuple[str, str], str]:
    """Do not match an ambiguous label or cross a publisher/engine boundary."""
    indexed = {}
    for recipe in recipes:
        if recipe["engine"] != "llama.cpp":
            continue
        repo, quant = recipe["repo"], recipe["quant"]
        names = [quant]
        if recipe.get("method") == "GSQ-RCO" and "-GSQ-RCO-" in repo:
            names.append("GSQ-RCO " + quant)
        for name in names:
            key = repo, name
            indexed[key] = recipe["id"] if key not in indexed else None
    return {k: v for k, v in indexed.items() if v is not None}


def validate(report: dict, recipes: list[dict]) -> None:
    """Reject unknown recipes, protocol fields, invalid intervals or a moving source."""
    if not isinstance(report, dict) or report.keys() != {
        "revision",
        "source",
        "scores",
    }:
        raise ValueError("Invalid OpenEvals report.")
    revision = report["revision"]
    if (
        not isinstance(revision, str)
        or not _SHA.fullmatch(revision)
        or report["source"] != "https://huggingface.co" + _PATH.format(revision)
    ):
        raise ValueError("Expected a pinned OpenEvals source.")
    valid_ids = set(_candidates(recipes).values())
    scores = report["scores"]
    if not isinstance(scores, dict) or not scores.keys() <= valid_ids:
        raise ValueError("Unknown OpenEvals build.")
    for score in scores.values():
        if not (
            isinstance(score, dict)
            and score.keys() == {"low", "high", "score", "effort", "provisional"}
            and score["effort"] in _EFFORT
            and type(score["provisional"]) is bool
            and all(type(score[k]) in (int, float) for k in ("low", "score", "high"))
            and 0 <= score["low"] <= score["score"] <= score["high"] <= 100
        ):
            raise ValueError("Invalid OpenEvals score or interval.")


def _select(rows: list[dict], recipes: list[dict]) -> dict:
    candidates = _candidates(recipes)
    scores: dict[str, dict] = {}
    conflicts = set()
    for row in rows:
        if not (
            isinstance(row, dict)
            and row.get("engine") == "llama.cpp"
            and row.get("harness") == "Pi"
            and row.get("tb21_status") == "done"
            and row.get("tb21_graded_tasks")
            == row.get("tb21_scored")
            == row.get("tb21_total")
            == 88
            and row.get("tb21_unscored_tasks") == row.get("tb21_infra_errors") == 0
            and isinstance(row.get("repo"), str)
            and isinstance(row.get("quant"), str)
        ):
            continue
        repo = row["repo"]
        ident = candidates.get((repo, row["quant"]))
        if not ident or row.get("org") != repo.split("/")[0]:
            continue
        effort = row.get("reasoning_effort")
        top = row.get("effort_top") or effort
        if (
            effort not in _EFFORT
            or top not in _EFFORT
            or _EFFORT.index(effort) > _EFFORT.index(top)
        ):
            continue
        score = {
            "score": row.get("tb21_score"),
            "low": row.get("tb21_ci_low"),
            "high": row.get("tb21_ci_high"),
            "effort": effort,
            "provisional": top != effort,
        }
        # Prefer the highest completed effort regardless of the resulting grade.
        old = scores.get(ident)
        if old and old["effort"] == effort and old != score:
            conflicts.add((ident, effort))
        if not old or _EFFORT.index(old["effort"]) < _EFFORT.index(effort):
            scores[ident] = score
    return {k: v for k, v in scores.items() if (k, v["effort"]) not in conflicts}


def collect(recipes: list[dict], revision: str | None = None) -> dict:
    """Read only the public JSON file on an explicit refresh, without credentials or redirects."""
    if revision is not None and not _SHA.fullmatch(revision):
        raise ValueError("Expected a full Space commit.")
    conn = HTTPSConnection("huggingface.co", timeout=15)
    try:
        conn.request("GET", _PATH.format(revision or "main"))
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"OpenEvals returned HTTP {response.status}.")
            sha = response.getheader("X-Repo-Commit", "")
            if not _SHA.fullmatch(sha) or (revision is not None and revision != sha):
                raise ValueError("OpenEvals returned an unexpected revision.")
            payload = response.read(_LIMIT + 1)
    except (OSError, HTTPException) as exc:
        raise RuntimeError("Cannot read the public OpenEvals report.") from exc
    finally:
        conn.close()
    if len(payload) > _LIMIT:
        raise ValueError("OpenEvals report exceeds 1 MiB.")
    data = json.loads(payload)
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("Missing OpenEvals rows.")
    report = {
        "revision": sha,
        "source": "https://huggingface.co" + _PATH.format(sha),
        "scores": _select(data["rows"], recipes),
    }
    validate(report, recipes)
    return report
