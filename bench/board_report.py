"""Export an agent.py check for review. This command never uploads anything."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from llamacpp_tuner.boards.catalog import load_catalog
from llamacpp_tuner.boards.reports import CASES, validate_report


def _case(raw: dict) -> dict:
    """Allowlist the numeric fields. Never pass model text or server counters through."""
    if raw["pass"] and raw["finish"] not in ("stop", "tool_calls"):
        raise ValueError("An incomplete answer cannot pass.")
    tps = raw["decode_tps"]
    start = raw["ttft_s"]
    end = raw["wall_s"]
    visible = raw["visible_s"]
    if not (0 <= start <= end and (visible is None or start <= visible <= end)):
        raise ValueError("Inconsistent stream timings.")
    if tps is not None and (
        end <= start or not math.isclose(tps, (raw["generated"] - 1) / (end - start))
    ):
        raise ValueError("Reported decode rate disagrees with the stream duration.")
    return {
        "passed": raw["pass"],
        "context": raw["prompt"],
        "cached": raw["cached"],
        "generated": raw["generated"],
        "wall_s": end,
        "first_s": visible,
        "tps": tps,
    }


def export(raw: dict, recipe: str, hardware: str, catalog: dict) -> dict:
    """Read a complete one-stream regression screen. The recipe is user-attested."""
    try:
        sampling = raw["sampling"]
        if (
            sampling["temperature"] != 1
            or sampling["top_k"] != 0
            or sampling["top_p"] != 1
            or sampling["min_p"] != 0.005
            or sampling["reasoning_effort"] not in ("low", "high", "max")
        ):
            raise ValueError("Use the standard temperature-1 agent.py sampler.")
        if set(raw["cases"]) != set(CASES):
            raise ValueError("Include all seven agent.py cases, including failures.")
        report = {
            "recipe_id": recipe,
            "hardware": hardware,
            "task": "coding",
            "protocol": raw["fingerprint"],
            "temperature": sampling["temperature"],
            "agents": 1,
            "cases": {key: _case(raw["cases"][key]) for key in CASES},
        }
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Expected a complete agent.py result.") from exc
    validate_report(report, catalog)
    return report


def summarize(report: dict, baseline: dict | None = None) -> dict:
    """Show the measured screen locally. Never report a delta across unmatched runs."""
    cases = report["cases"]
    rates = [r["tps"] for r in cases.values() if r["tps"] is not None]
    result = {
        "passed": sum(r["passed"] for r in cases.values()),
        "wall_s": sum(r["wall_s"] for r in cases.values()),
        "slowest_tps": min(rates) if rates else None,
        "timed_cases": len(rates),
        "recall_context": cases["recall"]["context"],
        "recall_cached": cases["recall"]["cached"],
        "follow_cached": cases["follow"]["cached"],
    }
    if baseline is not None:
        if baseline["protocol"] != report["protocol"]:
            raise ValueError("Baseline inputs or sampling differ.")
        before = baseline["cases"]
        result["regressions"] = [
            name
            for name, row in cases.items()
            if before[name]["passed"] and not row["passed"]
        ]
        if all(
            row["cached"] is not None
            and row["cached"] == before[name]["cached"]
            and row["context"] == before[name]["context"]
            for name, row in cases.items()
        ):
            result["wall_delta_s"] = result["wall_s"] - sum(
                r["wall_s"] for r in before.values()
            )
        else:
            result["warning"] = (
                "Cache counts or prompt lengths differ or are missing. No time comparison."
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="Local JSON result from experiments/benchmarks/agent.py",
    )
    parser.add_argument(
        "--recipe", required=True, help="Exact catalog ID of the tested recipe"
    )
    parser.add_argument(
        "--hardware", default="unknown", help="Public device names, e.g. RX 7900 XTX"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional local agent.py JSON with matching inputs",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New path for the shareable report"
    )
    args = parser.parse_args()
    try:
        catalog = load_catalog()
        raw = json.loads(args.input.read_bytes())
        report = export(raw, args.recipe, args.hardware, catalog)
        baseline = None
        if args.baseline:
            old = json.loads(args.baseline.read_bytes())
            baseline = export(old, args.recipe, args.hardware, catalog)
            if not raw.get("model") or raw["model"] != old.get("model"):
                raise ValueError("Baseline model ID differs.")
        summary = summarize(report, baseline)
        output = json.dumps(report, allow_nan=False, indent=2) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, allow_nan=False, indent=2))
    print(
        "One-stream local screen. Review the file before uploading. Nothing was sent."
    )


if __name__ == "__main__":
    main()
