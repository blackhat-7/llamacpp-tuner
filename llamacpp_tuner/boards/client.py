"""One versioned query contract for scripts, the terminal and the web."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from ..cache import board_quant_tests
from . import quant_tests
from .catalog import load_catalog, validate_catalog
from .ranking import recommend as rank

RULES = "3"
TASKS = {
    "coding": "Coding agents",
    "chat": "Chat",
    "documents": "Long documents",
    "writing": "Writing",
}


def machine() -> dict:
    """Detect locally, without reading private profiles or contacting a server."""
    import psutil

    from ..servers import gpus

    ram = psutil.virtual_memory().total / 2**30
    cards = [
        {"name": card.name, "vram": round(card.total / 2**30, 2)} for card in gpus()
    ]
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        name = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
        )
        cards = [{"name": name.strip(), "vram": round(ram, 2)}]
    return {"ram": round(ram, 2), "gpus": cards}


def snapshot(path: Path | None = None) -> dict:
    """Load bundled measurements or a trusted export from /v1/catalog."""
    if path is None:
        data = load_catalog()
        cache = board_quant_tests()
        if cache.is_file():
            try:
                refreshed = json.loads(cache.read_bytes())
                quant_tests.validate(refreshed, data["recipes"])
                if refreshed["scores"]:
                    data["quant_tests"] = refreshed
            except (OSError, ValueError):
                # An incomplete or obsolete cache cannot replace bundled evidence.
                pass
    else:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or data.get("rules") != RULES:
            raise ValueError(
                "Incompatible catalog. Update lct or use the bundled data."
            )
        validate_catalog(data)
    payload = {k: v for k, v in data.items() if k not in ("rules", "snapshot")}
    encoded = json.dumps(
        payload, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    digest = hashlib.sha256(encoded.encode()).hexdigest()[:20]
    if path is not None and data.get("snapshot") != digest:
        raise ValueError("Catalog content changed. Download a fresh copy.")
    return dict(payload, snapshot=digest, rules=RULES)


def recommend(query: dict, *, catalog: dict | None = None) -> dict:
    """Return a decision plus all eligible and excluded rows."""
    data = snapshot() if catalog is None else catalog
    if data.get("rules") != RULES:
        raise ValueError("Unsupported ranking rules.")
    outcome = rank(data, query)
    stale = (date.today() - date.fromisoformat(data["date"])).days > 30
    return dict(
        outcome, snapshot=data["snapshot"], rules=RULES, date=data["date"], stale=stale
    )


def results(
    query: dict,
    *,
    catalog: dict | None = None,
    search: str = "",
    engine: str = "",
    evidence: str = "",
    offset: int = 0,
    limit: int | None = None,
) -> dict:
    """Apply display filters after ranking. A filter never crowns a new winner."""
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid page range.")
    data = snapshot() if catalog is None else catalog
    answer = recommend(query, catalog=data)
    recipes = {r["id"]: r for r in data["recipes"]}
    terms = search.casefold().split()
    rows = []
    for row in answer["rows"]:
        recipe = recipes[row["id"]]
        if engine and recipe["engine"].casefold() != engine.casefold():
            continue
        if evidence and row["evidence"] != evidence:
            continue
        if terms:
            haystack = " ".join(
                str(recipe.get(k, ""))
                for k in (
                    "id",
                    "model",
                    "repo",
                    "quant",
                    "method",
                    "engine",
                    "backend",
                    "tags",
                    "files",
                    "sha256",
                )
            ).casefold()
            if not all(word in haystack for word in terms):
                continue
        rows.append(dict(row, recipe=recipe))
    return dict(
        answer,
        total=len(rows),
        offset=offset,
        rows=rows[offset : None if limit is None else offset + limit],
    )


def refresh_quant_tests(catalog: dict) -> int:
    """Refresh only advisory quant scores. Catalog identities stay under review."""
    report = quant_tests.collect(catalog["recipes"])
    if not report["scores"]:
        raise ValueError("No matched quant tests. Keeping previous scores.")
    path = board_quant_tests()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        pending.write_text(
            json.dumps(report, sort_keys=True, allow_nan=False), encoding="utf8"
        )
        pending.replace(path)
    return len(report["scores"])
