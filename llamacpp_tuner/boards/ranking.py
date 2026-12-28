"""Rank a catalog for one workload. Pure Python, no hardware reads or network calls.

A sizing calculation can suggest a test. A switch needs paired, independently
repeated runs. Reported speeds never enter either a verdict or an estimate.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from statistics import median

_GIB = 1 << 30
_TASKS = {
    "coding": ("code", "tools"),
    "chat": ("chat",),
    "documents": ("long",),
    "writing": ("writing",),
}
_DEFAULTS = {"task": "coding", "context": 8192, "agents": 1, "min_tps": 0}
_METHOD = (
    "Verified task quality and completed work come first. Untested builds are a trial list "
    "ordered by memory fit, task tags, placement, estimates, Q4 or higher when possible, specialization, "
    "parameter count and bits per weight. Leave 10% space when buffers are unknown. "
    "Size cannot prove accuracy."
)


def _number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and 0 <= value < 1e15
    )


def _name(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 256


def _query(query: dict) -> dict:
    if not isinstance(query, dict):
        raise ValueError("Expected an object with board filters.")
    extra = (
        query.keys()
        - _DEFAULTS.keys()
        - {"current", "gpus", "ram", "max_queue_s", "tags", "bandwidth_gbs"}
    )
    if extra:
        raise ValueError(f"Unknown board filter: {next(iter(extra))}")
    q = {**_DEFAULTS, "tags": [], **query}
    if not isinstance(q["task"], str) or q["task"] not in _TASKS:
        raise ValueError("Choose coding, chat, documents or writing.")
    for key in ("context", "agents"):
        if type(q[key]) is not int or not 0 < q[key] < 2**31:
            raise ValueError(f"{key} must be a positive integer below 2^31.")
    for key in ("min_tps", "max_queue_s"):
        if key in q and not _number(q[key]):
            raise ValueError(f"{key} must be a nonnegative number.")
    if "ram" in q and (not _number(q["ram"]) or not q["ram"]):
        raise ValueError("ram must be a positive GiB capacity.")
    if "current" in q and not _name(q["current"]):
        raise ValueError("current must be a recipe ID.")
    if not isinstance(q["tags"], list) or not all(map(_name, q["tags"])):
        raise ValueError("tags must be a list of capability names.")
    if "bandwidth_gbs" in q and not _positive(q["bandwidth_gbs"]):
        raise ValueError("bandwidth_gbs must be a positive decimal GB/s rate.")
    gpus = q.get("gpus", [])
    if not isinstance(gpus, list) or len(gpus) > 64:
        raise ValueError("gpus must be an array with at most 64 devices.")
    for gpu in gpus:
        if not (
            isinstance(gpu, dict)
            and gpu.keys() == {"name", "vram"}
            and _name(gpu["name"])
            and _number(gpu["vram"])
            and gpu["vram"]
        ):
            raise ValueError(
                "Each GPU needs a name and a positive vram capacity in GiB."
            )
    return q


def _device(name: str) -> str:
    """Normalize vendor branding without conflating XT with XTX or a laptop with a desktop."""
    return re.sub(
        r"^(amd |nvidia )?(radeon |geforce )?", "", " ".join(name.lower().split())
    )


def _hardware(name: str) -> tuple[str, ...]:
    return tuple(_device(item) for item in name.split("+"))


def _layout(recipe: dict, q: dict) -> dict:
    """Budget one device at a time. Missing overhead makes the sum a lower bound."""
    reasons = []
    excluded = []
    missing = set(q["tags"]) - set(recipe["tags"])
    if missing:
        excluded.append(
            "Missing required capabilities: " + ", ".join(sorted(missing)) + "."
        )
    if recipe.get("pruned"):
        excluded.append("Pruned weights are outside the full-model board.")
    if recipe.get("context") and recipe["context"] < q["context"]:
        excluded.append(f"Model limit is {recipe['context']:,} tokens.")

    mode = recipe.get("placement", "gpu")
    cards = q.get("gpus")
    ram = q.get("ram")
    kv = recipe.get("kv_bytes_per_token")
    if kv is not None:
        kv = kv * q["context"] * q["agents"] / _GIB
    else:
        reasons.append("KV memory per token is unknown.")
    overhead = recipe.get("overhead_gib")
    weight = recipe.get("size_gib")
    # A measured overhead already includes the draft model.
    known = (weight or 0) + max(overhead or 0, recipe.get("draft_gib") or 0)
    total = known + (kv or 0)
    automatic = mode == "auto"
    fixed = recipe.get("gpu_gib")
    host = recipe.get("ram_gib")
    targets = recipe.get("devices") or []
    if cards is not None:
        if automatic:
            if not cards:
                mode = "cpu"
            elif any("apple" in gpu["name"].lower() for gpu in cards):
                mode = "unified"
            else:
                mode = "gpu"
        if mode == "gpu" and not targets:
            # A portable single-device run may use any compatible card.
            backend = recipe["backend"].lower()
            if backend in ("cuda", "hip", "rocm", "metal"):
                match = {
                    "cuda": "nvidia|geforce|rtx|gtx|tesla",
                    "hip": "radeon|amd|rx |mi[0-9]",
                    "rocm": "radeon|amd|rx |mi[0-9]",
                    "metal": "apple",
                }[backend]
                cards = [g for g in cards if re.search(match, g["name"], re.I)]
            cards = sorted(cards, key=lambda g: -g["vram"])[:1]
        if targets:
            remaining = list(cards)
            cards = []
            for name in targets:
                match = next(
                    (g for g in remaining if _device(g["name"]) == _device(name)), None
                )
                if match is None:
                    excluded.append(f"Requires {name}.")
                    break
                cards.append(match)
                remaining.remove(match)
        elif mode not in ("cpu", "unified") and not cards:
            excluded.append(f"Needs a compatible {recipe['backend']} GPU.")

    per_device: list[dict] = []

    def budget(name: str, need: float, capacity: float | None) -> None:
        remaining = None if capacity is None else capacity - need
        if remaining is not None and remaining < 0:
            excluded.append(f"{name} is short by at least {abs(remaining):.2f} GiB.")
        per_device.append(
            {
                "name": name,
                "required_gib": round(need, 3),
                "headroom_gib": None if remaining is None else round(remaining, 3),
            }
        )

    uncertain = (
        not recipe.get("context") or weight is None or kv is None or cards is None
    )
    if recipe.get("experimental"):
        uncertain = True
        reasons.append("Experimental build. Check installation and task quality first.")
    if recipe.get("max_active") and q["agents"] > recipe["max_active"]:
        uncertain = True
        reasons.append(
            f"Only {recipe['max_active']} active slots. Test queued arrivals."
        )
    if weight is None:
        reasons.append("File size is unconfirmed.")
    if mode in ("cpu", "unified"):
        capacity = ram
        if mode == "unified" and cards:
            capacity = min(ram or math.inf, cards[0]["vram"])
        budget("Shared memory" if mode == "unified" else "RAM", total, capacity)
    elif mode in ("offload", "split"):
        if fixed:
            for i, need in enumerate(fixed):
                gpu = cards[i] if cards and i < len(cards) else None
                budget(
                    gpu["name"] if gpu else f"GPU {i + 1}",
                    need + ((kv or 0) if not i else 0),
                    gpu["vram"] if gpu else None,
                )
            if cards is not None and len(fixed) > len(cards):
                excluded.append(f"Requires {len(fixed)} GPUs.")
        else:
            uncertain = True
            reasons.append("Per-device placement needs a measurement.")
        if host is not None:
            budget("RAM", host, ram)
        elif mode == "offload":
            uncertain = True
            reasons.append("Offload RAM is unknown.")
    else:
        gpu = cards[0] if cards else None
        if automatic and gpu and total > gpu["vram"]:
            # Estimate a feasible *minimum* host allocation, never pool GPU VRAM.
            mode = "offload"
            uncertain = True
            reasons.append(
                "Requires CPU offload or a measured layer split. Check transfer speed."
            )
            if len(q["gpus"]) > 1:
                reasons.append("No measured split for these cards.")
            else:
                budget("RAM", total - gpu["vram"], ram)
            budget(gpu["name"], gpu["vram"], gpu["vram"])
        else:
            budget(
                gpu["name"] if gpu else "Single device",
                total,
                gpu["vram"] if gpu else None,
            )
        if host is not None:
            budget("RAM", host, ram)
    if overhead is None and not fixed:
        reasons.append("Allow extra space for runtime buffers.")
        # A trial heuristic only. Measured peaks take precedence.
        tight = any(
            0 <= d["headroom_gib"] < d["required_gib"] / 9
            for d in per_device
            if d["headroom_gib"] is not None
        )
        if tight and not uncertain:
            uncertain = True
            reasons.append(
                "Tight fit. The sizing heuristic reserves 10% for unknown buffers."
            )
    remaining = [d["headroom_gib"] for d in per_device if d["headroom_gib"] is not None]
    if len(remaining) < len(per_device):
        uncertain = True
    return {
        "id": recipe["id"],
        "placement": mode,
        "per_device": per_device,
        "headroom_gib": min(remaining) if remaining else None,
        "kv_gib": None if kv is None else round(kv, 3),
        "fit": "excluded" if excluded else "unknown" if uncertain else "likely",
        "reasons": excluded + reasons,
    }


def _positive(value: object) -> bool:
    return _number(value) and bool(value)


def _bandwidth(recipe: dict, row: dict, q: dict) -> dict | None:
    """One-pass traffic scenario, separate from inferred or measured rates."""
    if (
        q["agents"] != 1
        or len(q.get("gpus", [])) > 1
        or row["placement"] not in ("cpu", "gpu", "unified")
        or row["fit"] not in ("likely", "fits")
        or recipe.get("bandwidth_model") is not True
        or recipe.get("draft")
        or recipe.get("draft_gib")
        or not recipe.get("kv_bytes_per_token")
    ):
        return None
    # Input is sustained *decimal* GB/s, while the UI reports memory in GiB.
    read = recipe["size_gib"] * _GIB + recipe["kv_bytes_per_token"] * q["context"]
    gbs = q.get("bandwidth_gbs")
    return {
        "read_gib": read / _GIB,
        "min_gbs": read * q["min_tps"] / 1e9 if q["min_tps"] else None,
        "gbs": gbs,
        "tok_s": gbs * 1e9 / read if gbs else None,
        "note": (
            "Single-stream scenario assuming one read of the dense file and occupied KV "
            "per generated token. Compute, actual kernel traffic and cache reuse can change the rate."
        ),
    }


def _strict(run: dict, q: dict) -> bool:
    """The trusted catalog attests effective target settings, not request flags."""
    cases = run.get("cases")
    peaks = run.get("peaks_gib")
    top_k = run.get("active_top_k", 0)
    return bool(
        run.get("evidence") == "verified"
        and _name(run.get("recipe_id"))
        and _name(run.get("hardware"))
        and run.get("placement") in ("gpu", "split", "offload", "unified")
        and type(top_k) is int
        and top_k >= 0
        and top_k != 1
        and run.get("task") == q["task"]
        and run.get("context") == q["context"]
        and run.get("agents") == q["agents"]
        and _number(run.get("temperature"))
        and run.get("temperature") == 1
        and run.get("sampler") == "sampled"
        and run.get("exact") is True
        and run.get("complete") is True
        and run.get("capped") is False
        and _name(run.get("machine"))
        and _name(run.get("protocol"))
        and _positive(run.get("wall_s"))
        and _positive(run.get("tps"))
        and _number(run.get("queue_s"))
        and (
            q["task"] != "chat"
            or (_positive(run.get("first_s")) and run["first_s"] <= run["wall_s"])
        )
        and isinstance(peaks, list)
        and all(map(_positive, peaks))
        and len(peaks) == len(_hardware(run["hardware"]))
        and isinstance(cases, dict)
        and cases
        and all(_name(k) and isinstance(v, bool) for k, v in cases.items())
        and len(cases) == run.get("total")
        and sum(cases.values()) == run.get("passed")
    )


def _cohorts(runs: list[dict], q: dict) -> dict:
    """Keep graders, context depths, load schedules and placement separate."""
    groups = defaultdict(list)
    for run in runs:
        if _strict(run, q):
            key = (
                run["recipe_id"],
                tuple(sorted(_hardware(run["hardware"]))),
                run["protocol"],
                run["placement"],
            )
            groups[key].append(run)
    return groups


def _machine_count(records: list[dict]) -> int:
    return len({r["machine"] for r in records})


def _rates(records: list[dict]) -> dict:
    """Each host contributes one measurement. Failures consume real time."""
    by_machine = defaultdict(list)
    for run in records:
        by_machine[run["machine"]].append(run)
    rates = {}
    for host, sessions in by_machine.items():
        passed = sum(s["passed"] for s in sessions)
        total = sum(s["total"] for s in sessions)
        elapsed = sum(s["wall_s"] for s in sessions)
        rates[host] = (passed / total, 3600 * passed / elapsed)
    return rates


def _transfer(
    recipe: dict, hardware: tuple, cohorts: dict, recipes: dict
) -> dict | None:
    """Transfer decode rates only between devices with replicated crossover tests.

    Controls must run in the same engine, model family, quant method and device
    regime. Holding one out tests how well the others predict its actual rate.
    The resulting span describes observed variation, not a guaranteed floor.
    """
    if (
        len(hardware) != 1
        or recipe.get("draft")
        or recipe.get("draft_gib")
        or not recipe.get("bits")
        or not recipe.get("kv")
    ):
        return None

    def comparable(r: dict) -> bool:
        architecture = "family" if recipe.get("family") else "model"
        return (
            not r.get("pruned")
            and not r.get("draft")
            and not r.get("draft_gib")
            and all(
                r.get(k) == recipe.get(k)
                for k in (
                    architecture,
                    "method",
                    "quant",
                    "bits",
                    "engine",
                    "build",
                    "backend",
                    "kv",
                )
            )
        )

    def typical_speed(runs: list[dict]) -> float:
        by_host = defaultdict(list)
        for run in runs:
            by_host[run["machine"]].append(run["tps"])
        return median(median(values) for values in by_host.values())

    for (identifier, source, protocol, placement), records in cohorts.items():
        if (
            identifier != recipe["id"]
            or source == hardware
            or len(source) != 1
            or placement != "gpu"
        ):
            continue
        anchors = []
        ratios = []
        seen = set()
        for (other, gpu, suite, mode), before in cohorts.items():
            if (
                gpu != source
                or protocol != suite
                or mode != "gpu"
                or not comparable(recipes[other])
            ):
                continue
            after = cohorts.get((other, hardware, suite, mode))
            if not after:
                continue
            files = tuple(recipes[other].get("sha256") or [])
            if not files or files in seen or files == tuple(recipe.get("sha256") or []):
                continue
            seen.add(files)
            ratios.append(typical_speed(after) / typical_speed(before))
            anchors.extend(r["id"] for r in before + after)
        if len(ratios) < 3:
            continue
        errors = [
            abs(median(ratios[:i] + ratios[i + 1 :]) / value - 1)
            for i, value in enumerate(ratios)
        ]
        rates = [r["tps"] for r in records]
        return {
            "tps": [min(rates) * min(ratios), max(rates) * max(ratios)],
            "run_ids": [r["id"] for r in records] + anchors,
            "controls": len(ratios),
            "median_error": median(errors),
            "source": records[0]["hardware"],
        }
    return None


def _apply_peaks(row: dict, q: dict, runs: list[dict], failures: list[str]) -> None:
    """Peak measurements are ordered by the run's GPUs, independent of query order."""
    peaks = [
        sorted(
            zip(_hardware(r["hardware"]), r["peaks_gib"], strict=True),
            key=lambda p: p[0],
        )
        for r in runs
    ]
    devices = list(row["per_device"])
    for i, gpu in enumerate(sorted(q["gpus"], key=lambda g: _device(g["name"]))):
        name = gpu["name"]
        capacity = gpu["vram"]
        if row["placement"] == "unified":
            name = "Shared memory"
            capacity = min(capacity, q.get("ram", math.inf))
        peak = max(p[i][1] for p in peaks)
        if peak > capacity:
            failures.append(f"Observed peak exceeds {name} memory.")
        device = next((d for d in devices if d["name"] == name), None)
        if device is None:
            device = {"name": name, "required_gib": 0}
            row["per_device"].append(device)
        else:
            devices.remove(device)
        need = max(peak, device["required_gib"])
        device.update(
            required_gib=round(need, 3), headroom_gib=round(capacity - need, 3)
        )
    row["headroom_gib"] = min(
        d["headroom_gib"] for d in row["per_device"] if d["headroom_gib"] is not None
    )


def _evidence(
    row: dict,
    q: dict,
    protocols: dict[str, list[dict]],
    history: list[dict],
) -> None:
    row.update(
        quality=None,
        tasks_per_hour=None,
        observed_min_tps=None,
        machines=0,
        first_s=None,
        queue_s=None,
        tps=None,
        eligible=False,
        estimate=None,
        run_ids=[r["id"] for r in history],
        evidence="unverified",
    )
    records = max(protocols.values(), key=_machine_count, default=[])
    if _machine_count(records) < 2:
        levels = {r.get("evidence") for r in history}
        if "submitted" in levels or "verified" in levels:
            row["evidence"] = "submitted"
        elif "reported" in levels:
            row["evidence"] = "reported"
        if row["fit"] != "excluded":
            row["reasons"].append(
                "No independently repeated run matches this workload and hardware."
            )
        return

    rates = _rates(records)
    # The largest repeated protocol supplies comparable task scores. No matching
    # protocol may hide a missed speed, queue or memory limit in another one.
    observations = [run for runs in protocols.values() for run in runs]
    speeds = [r["tps"] for r in observations]
    first = [r["first_s"] for r in records if _positive(r.get("first_s"))]
    row.update(
        evidence="verified",
        machines=len(rates),
        quality=median(v[0] for v in rates.values()),
        tasks_per_hour=median(v[1] for v in rates.values()),
        observed_min_tps=min(speeds),
        tps=[min(speeds), max(speeds)],
        queue_s=max(r["queue_s"] for r in observations),
        first_s=median(first) if first else None,
        run_ids=[r["id"] for r in observations],
    )
    failures = []
    if not row["quality"]:
        failures.append("No successful tasks in the typical run.")
    if min(speeds) < q["min_tps"]:
        failures.append(
            f"Slowest stream was {min(speeds):g} tok/s, below the requested minimum."
        )
    if row["queue_s"] > q.get("max_queue_s", math.inf):
        failures.append("Queue wait exceeded the requested limit.")
    _apply_peaks(row, q, observations, failures)
    if failures:
        row["fit"] = "excluded"
        row["reasons"][:0] = failures
    elif row["fit"] == "likely":
        row["fit"] = "fits"
        row["eligible"] = True


def _wins(winner: list[dict], other: list[dict], task: str, comparisons: int) -> bool:
    """Conservative paired decision. Require a consistent gain across hosts.

    Repeating a seed on one machine cannot manufacture significance. With n
    independent machines, unanimity has two-sided sign probability 2 / 2**n.
    Correct for the number of possible pairwise comparisons on this board.
    """

    def trials(records: list[dict]) -> dict:
        return {
            (r["machine"], r["protocol"], case): outcome
            for r in records
            for case, outcome in r["cases"].items()
        }

    a, b = trials(winner), trials(other)
    if (
        a.keys() != b.keys()
        or len(a) != sum(r["total"] for r in winner)
        or len(b) != sum(r["total"] for r in other)
    ):
        return False
    if any(b[k] and not a[k] for k in a):
        return False
    rates_a, rates_b = _rates(winner), _rates(other)
    if len(rates_a) < math.ceil(math.log2(40 * comparisons)):
        return False
    if task == "chat":
        return all(
            median(r["first_s"] for r in winner if r["machine"] == host)
            < median(r["first_s"] for r in other if r["machine"] == host)
            and rates_a[host][1] >= rates_b[host][1]
            for host in rates_a
        )
    if task == "writing":
        return all(rates_a[h][0] > rates_b[h][0] for h in rates_a)
    return all(rates_a[h][1] > rates_b[h][1] for h in rates_a)


def _wins_all_protocols(
    winner: dict[str, list[dict]],
    other: dict[str, list[dict]],
    task: str,
    comparisons: int,
) -> bool:
    return winner.keys() == other.keys() and all(
        _wins(runs, other[suite], task, comparisons) for suite, runs in winner.items()
    )


def _order(row: dict, recipe: dict, q: dict) -> tuple:
    """A test shortlist is ordered by feasibility and task coverage, never a proxy IQ."""
    task = q["task"]
    tags = set(recipe["tags"])
    relevance = len(set(_TASKS[task]) & tags)
    # For unknown quality this is explicitly a test order. Start from Q4+
    # when available, then vary capacity and precision at the chosen context.
    bits = recipe.get("bits") or 0
    capacity = recipe.get("params_b") or 0
    return (
        {"fits": 0, "likely": 1, "unknown": 2, "excluded": 3}[row["fit"]],
        -(row["quality"] or 0),
        (row["first_s"] or math.inf)
        if task == "chat"
        else -(row["tasks_per_hour"] or 0),
        -relevance,
        row["placement"] == "offload",
        not row["estimate"],
        bits < 4,
        recipe.get("focus") != task,
        -capacity,
        -(recipe.get("bpw") or bits),
        recipe["id"],
    )


def recommend(catalog: dict, query: dict) -> dict:
    """Evaluate a validated catalog against a board query without changing either."""
    q = _query(query)
    recipes = {r["id"]: r for r in catalog["recipes"]}
    current = q.get("current")
    if current is not None and current not in recipes:
        raise ValueError("Unknown current recipe ID.")
    history = defaultdict(list)
    for run in catalog["runs"]:
        history[run["recipe_id"]].append(run)
    layouts = {i: _layout(recipe, q) for i, recipe in recipes.items()}
    hardware = tuple(sorted(_device(g["name"]) for g in q.get("gpus", [])))
    options = defaultdict(dict)
    replicated = {}
    for key, records in sorted(_cohorts(catalog["runs"], q).items()):
        identifier, devices, protocol, placement = key
        if devices == hardware and placement == layouts[identifier]["placement"]:
            options[identifier][protocol] = records
        if _machine_count(records) >= 2:
            replicated[key] = records
    for identifier, row in layouts.items():
        recipe = recipes[identifier]
        _evidence(row, q, options[identifier], history[identifier])
        row["bandwidth_scenario"] = _bandwidth(recipe, row, q)
        if row["evidence"] == "verified":
            continue
        if row["fit"] in ("likely", "unknown"):
            row["reasons"].append(
                "Trial order uses capability tags, Q4+ when available, model size and precision. Quality is untested."
            )
        if row["fit"] == "likely" and row["placement"] == "gpu":
            transfer = _transfer(recipe, hardware, replicated, recipes)
            if transfer:
                row.update(evidence="estimated", tps=transfer["tps"], estimate=transfer)
                row["reasons"].append(
                    "Decode range from paired GPUs. The speed floor is unverified."
                )
    rows = sorted(layouts.values(), key=lambda row: _order(row, recipes[row["id"]], q))

    candidates = [r for r in rows if r["fit"] in ("fits", "likely")]
    eligible = [r for r in rows if r["eligible"]]
    shortlist = []
    seen = set()
    for row in candidates:
        model = recipes[row["id"]]["model"]
        if model not in seen:
            shortlist.append(row["id"])
            seen.add(model)
        if len(shortlist) == 3:
            break
    alternative = None
    if current and "gpus" in q:
        reference = recipes[current]
        alternative = next(
            (
                r["id"]
                for r in rows
                if r["id"] != current
                and r["fit"] != "excluded"
                and reference.get("sha256")
                and reference.get("kv")
                and reference.get("kv") == recipes[r["id"]].get("kv")
                and recipes[r["id"]].get("sha256") == reference["sha256"]
            ),
            None,
        )
    result = {
        "query": q,
        "method": _METHOD,
        "rows": rows,
        "shortlist": shortlist,
        "tuning_candidate": alternative,
        "pick": None,
    }
    load = (
        " Add a cold request during generation and include queue delays."
        if q["agents"] > 1
        else " Compare cold and cached turns."
    )
    next_test = f"Repeat graded {q['task']} tasks at {q['context']:,} occupied tokens and temperature 1.{load}"
    if alternative:
        next_test = f"Test {alternative} against {current} with the same weights and KV precision. Check peak memory. {next_test}"
    if "gpus" not in q:
        return dict(
            result,
            verdict="browse",
            reason="Choose hardware to check fit and compare runs.",
            next_test="Select your GPUs and available RAM.",
        )
    if not shortlist:
        return dict(
            result,
            verdict="insufficient",
            reason="No confirmed memory budget matches these requirements.",
            next_test="Check the excluded rows and measure per-device memory at the requested depth.",
        )
    result["pick"] = shortlist[0]
    if len(eligible) >= 2:
        n = len(eligible)
        first = eligible[0]["id"]
        if all(
            _wins_all_protocols(
                options[first],
                options[r["id"]],
                q["task"],
                n * (n - 1) // 2,
            )
            for r in eligible[1:]
        ) and current in {r["id"] for r in eligible}:
            if first == current:
                return dict(
                    result,
                    verdict="keep",
                    reason="The current setup leads on paired tasks.",
                    next_test=next_test,
                )
            if (
                recipes[first]["model"] != recipes[current]["model"]
                or first == alternative
            ):
                return dict(
                    result,
                    verdict="switch",
                    reason="Paired trials consistently improved without losing a solved task.",
                    next_test=next_test,
                )
    if current and any(r["id"] == current for r in eligible):
        result["pick"] = current
        return dict(
            result,
            verdict="keep",
            reason="No verified improvement over the current setup.",
            next_test=next_test,
        )
    if eligible:
        reason = "Meets the measured constraints. No decisive paired comparison."
    else:
        reason = "No verified winner. Shortlist by memory and task support only."
    return dict(result, verdict="try", reason=reason, next_test=next_test)
