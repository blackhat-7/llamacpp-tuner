"""Scrubbed agent checks go to a review inbox, never straight into the rankings."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from .storage import database

CASES = ("trace", "repair", "plan", "tool", "result", "recall", "follow")
_REPORT_KEYS = {
    "recipe_id",
    "hardware",
    "protocol",
    "task",
    "temperature",
    "agents",
    "cases",
}
_CASE_KEYS = {"passed", "context", "cached", "generated", "wall_s", "first_s", "tps"}

# Model labels only. Do not accept arbitrary descriptions, paths or machine IDs.
_DEVICE = re.compile(
    r"(?:NVIDIA )?(?:GeForce )?(?:RTX|GTX) ?[0-9]{3,4}(?: Ti)?(?: Super)?(?: Laptop GPU)?"
    r"|(?:AMD )?(?:Radeon )?RX ?[0-9]{3,4}(?: XT| XTX| GRE)?"
    r"|(?:NVIDIA )?[AHBL][0-9]{2,3}(?: SXM| PCIe)?"
    r"|(?:AMD )?(?:Instinct )?MI[0-9]{2,3}[AX]?"
    r"|(?:Intel )?Arc [AB][0-9]{3}"
    r"|(?:Apple )?M[0-9](?: Pro| Max| Ultra)?|CPU",
    re.IGNORECASE | re.ASCII,
)


def _number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and 0 <= value < 1e12
    )


def validate_report(data: dict, catalog: dict) -> None:
    """Check the upload schema and basic consistency, without certifying a run."""
    if not isinstance(data, dict) or data.keys() != _REPORT_KEYS:
        raise ValueError("Submit only the fields exported by bench/board_report.py.")
    recipe = next((r for r in catalog["recipes"] if r["id"] == data["recipe_id"]), None)
    if not recipe:
        raise ValueError("Unknown recipe ID. Choose the exact build from lct board.")
    label = data["hardware"]
    if (
        not isinstance(label, str)
        or len(label) > 128
        or (
            label != "unknown"
            and not all(_DEVICE.fullmatch(part) for part in label.split(" + "))
        )
    ):
        raise ValueError("Use device models separated by ' + ' or the label 'unknown'.")
    if not isinstance(data["protocol"], str) or not re.fullmatch(
        "[a-f0-9]{64}", data["protocol"]
    ):
        raise ValueError("Expected a benchmark fingerprint.")
    if (
        data["task"] != "coding"
        or not _number(data["temperature"])
        or data["temperature"] != 1
        or type(data["agents"]) is not int
        or data["agents"] != 1
    ):
        raise ValueError("Expected a temperature-1 single-stream coding check.")
    cases = data["cases"]
    if not isinstance(cases, dict) or set(cases) != set(CASES):
        raise ValueError("Expected all seven benchmark cases.")
    for name, row in cases.items():
        if (
            not isinstance(row, dict)
            or row.keys() != _CASE_KEYS
            or type(row["passed"]) is not bool
        ):
            raise ValueError(f"Unexpected fields or result for {name}.")
        prompt, cached, count = row["context"], row["cached"], row["generated"]
        if (
            type(prompt) is not int
            or not 0 < prompt <= recipe["context"]
            or type(count) is not int
            or not 0 <= count < 2**31
            or (
                cached is not None
                and (type(cached) is not int or not 0 <= cached <= prompt)
            )
        ):
            raise ValueError(f"Invalid token counts for {name}.")
        wall, first, tps = row["wall_s"], row["first_s"], row["tps"]
        if (
            not _number(wall)
            or not wall
            or (first is not None and (not _number(first) or first > wall))
            or (row["passed"] and (not count or first is None))
        ):
            raise ValueError(
                f"Inconsistent duration or missing visible output for {name}."
            )
        # First visible output can follow many reasoning tokens. It is not TTFT.
        if tps is not None and (
            not _number(tps) or count < 2 or wall * tps + 1e-6 < count - 1
        ):
            raise ValueError(f"Invalid client decode rate for {name}.")


def submit_report(db_path: str | Path, data: dict, catalog: dict) -> str:
    """Save each distinct report once. Nothing in this inbox grants verified status."""
    validate_report(data, catalog)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    ident = hashlib.sha256(payload.encode()).hexdigest()
    with database(db_path, create=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS pending_runs (
            id TEXT PRIMARY KEY, snapshot TEXT, received BIGINT NOT NULL, report TEXT NOT NULL
        )""")
        db.execute(
            "INSERT INTO pending_runs VALUES (?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
            ident,
            catalog.get("snapshot"),
            int(time.time()),
            payload,
        )
    return ident
