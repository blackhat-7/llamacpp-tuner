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
DEFAULT_REPLY_TOKENS = 4096
_DEFAULTS = {
    "task": "coding",
    "context": 8192,
    "reply_tokens": DEFAULT_REPLY_TOKENS,
    "agents": 1,
    "min_tps": 0,
}
_METHOD = (
    "Verified matches come first. For trials, we count how many fitting peers a model "
    "beat minus how many it lost to in shared studies. Each peer counts once. Conflicting "
    "results stay mixed. We use recent models to break ties and explore gaps. "
    "These tests cannot establish local quality or speed."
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
    for key in ("context", "reply_tokens", "agents"):
        if type(q[key]) is not int or not 0 < q[key] < 2**31:
            raise ValueError(f"{key} must be a positive integer below 2^31.")
    if (q["context"] + q["reply_tokens"]) * q["agents"] >= 2**31:
        raise ValueError(
            "Combined input and reply windows exceed the server token limit."
        )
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
    name = " ".join(name.lower().split())
    if re.fullmatch(r"m\d+(?: pro| max| ultra)?", name):
        return "apple " + name
    return re.sub(r"^(amd |nvidia )?(radeon |geforce )?", "", name)


def _hardware(name: str) -> tuple[str, ...]:
    return tuple(_device(item) for item in name.split("+"))


def _matched_hardware(row: dict, q: dict) -> tuple[str, ...]:
    """Match evidence to devices the recipe would use, excluding idle cards."""
    cards = q.get("gpus")
    if not cards or row["fit"] == "excluded" or row["placement"] == "cpu":
        return ()
    if row["placement"] == "unified":
        return (_device(cards[0]["name"]),) if len(cards) == 1 else ()
    return tuple(
        sorted(_device(d["name"]) for d in row["per_device"] if d["name"] != "RAM")
    )


def _layout(recipe: dict, q: dict) -> dict:
    """Budget one device at a time. Missing overhead makes the sum a lower bound."""
    reasons = []
    excluded = []
    missing = (set(q["tags"]) | set(_TASKS[q["task"]])) - set(recipe["tags"])
    if missing:
        excluded.append(
            "Missing required capabilities: " + ", ".join(sorted(missing)) + "."
        )
    if recipe.get("pruned"):
        excluded.append("Pruned weights are outside the full-model board.")
    window = q["context"] + q["reply_tokens"]
    if recipe.get("context") and recipe["context"] < window:
        excluded.append(
            f"Needs {window:,} tokens per agent including the reply. "
            f"Model limit is {recipe['context']:,} tokens."
        )

    mode = recipe.get("placement", "gpu")
    cards = q.get("gpus")
    ram = q.get("ram")
    kv = recipe.get("kv_bytes_per_token")
    if kv is not None:
        kv = kv * window * q["agents"] / _GIB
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
        # Backend compatibility comes before placement, including auto and split.
        backend = recipe["backend"].lower()
        family = {
            "cuda": r"^(?:nvidia|geforce|rtx|gtx|tesla|[ahbl]\d{2,3})",
            "hip": r"^(?:radeon|amd|rx\s?\d|mi\d)",
            "rocm": r"^(?:radeon|amd|rx\s?\d|mi\d)",
            "metal": r"^apple ",
        }.get(backend)
        if family:
            cards = [
                g
                for g in cards
                if re.search(family, g["name"].lower().strip())
                or re.search(family, _device(g["name"]))
            ]
        if mode in ("gpu", "auto"):
            cards = sorted(cards, key=lambda g: -g["vram"])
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
        if automatic:
            if (backend == "cpu" or (not cards and backend == "auto")) and not targets:
                mode = "cpu"
            elif len(cards) == 1 and _device(cards[0]["name"]).startswith("apple "):
                mode = "unified"
            else:
                mode = "gpu"
        if (not targets and mode != "cpu" and not cards) or (mode == "cpu" and family):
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
        if mode == "cpu":
            reasons.append("CPU sizing only. RAM capacity cannot identify a processor.")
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
        # Dedicated GPUs leave some input tables on the host. Unified and CPU
        # budgets above already include those bytes as part of the full file.
        if gpu and (host_weights := recipe.get("host_weights_gib")):
            total -= host_weights
            reasons.append(
                f"{host_weights:.2f} GiB of lookup weights are memory-mapped on the host. "
                "Disk space is required. Resident RAM varies with paging. Test latency under load."
            )
        if automatic and gpu and total > gpu["vram"]:
            # Estimate a feasible *minimum* host allocation, never pool GPU VRAM.
            mode = "offload"
            uncertain = True
            reasons.append(
                "Requires CPU offload or a measured layer split. Check transfer speed."
            )
            if cards and len(cards) > 1:
                reasons.append("No measured split for these cards.")
            else:
                host = (host or 0) + total - gpu["vram"]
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
    """Repetition requires the same graded tasks and seeds, not just two host IDs."""
    batches: dict[str, set[str]] = defaultdict(set)
    for record in records:
        batches[record["machine"]].update(record["cases"])
    if len({frozenset(cases) for cases in batches.values()}) > 1:
        return 0
    return len(batches)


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
    """Apply observed peaks only on the devices selected by the layout."""
    peaks: dict[str, float] = {}
    for run in runs:
        for name, peak in zip(
            _hardware(run["hardware"]), run["peaks_gib"], strict=True
        ):
            # Identically named cards cannot be distinguished by physical ID.
            peaks[name] = max(peak, peaks.get(name, 0))
    available = list(q["gpus"])
    if row["placement"] == "gpu":
        available.sort(key=lambda g: -g["vram"])
    for device in row["per_device"]:
        name = device["name"]
        if name == "RAM":
            continue
        if row["placement"] == "unified":
            gpu = q["gpus"][0]
            capacity = min(gpu["vram"], q.get("ram", math.inf))
            peak = peaks[_device(gpu["name"])]
        else:
            gpu = next(g for g in available if g["name"] == name)
            available.remove(gpu)
            capacity = gpu["vram"]
            peak = peaks[_device(name)]
        if peak > capacity:
            failures.append(f"Observed peak exceeds {name} memory.")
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
        if not records:
            return
    else:
        # Use the largest replicated protocol for scores, never pool task suites.
        rates = _rates(records)
        speeds = [r["tps"] for r in records]
        first = [r["first_s"] for r in records if _positive(r.get("first_s"))]
        row.update(
            evidence="verified",
            machines=len(rates),
            quality=median(v[0] for v in rates.values()),
            tasks_per_hour=median(v[1] for v in rates.values()),
            tps=[min(speeds), max(speeds)],
            first_s=median(first) if first else None,
        )

    # One matching strict failure can veto a claim before independent replication.
    observations = [run for runs in protocols.values() for run in runs]
    slowest = min(r["tps"] for r in observations)
    row.update(
        observed_min_tps=slowest,
        queue_s=max(r["queue_s"] for r in observations),
        run_ids=[r["id"] for r in observations],
    )
    failures = []
    if row["quality"] == 0 or any(
        not any(r["passed"] for r in runs) for runs in protocols.values()
    ):
        failures.append("No successful tasks in a matching workload.")
    if slowest < q["min_tps"]:
        failures.append(
            f"Slowest stream was {slowest:g} tok/s, below the requested minimum."
        )
    if row["queue_s"] > q.get("max_queue_s", math.inf):
        failures.append("Queue wait exceeded the requested limit.")
    _apply_peaks(row, q, observations, failures)
    if failures:
        row["fit"] = "excluded"
        row["reasons"][:0] = failures
    elif row["evidence"] == "verified" and row["fit"] == "likely":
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


def _target(row: dict, q: dict) -> str:
    """Meeting a requested limit needs replicated evidence. One observed miss is useful."""
    rate, wait = q["min_tps"], q.get("max_queue_s")
    if not rate and wait is None:
        return "not_requested"
    if row["observed_min_tps"] is not None and row["observed_min_tps"] < rate:
        return "missed"
    if wait is not None and row["queue_s"] is not None and row["queue_s"] > wait:
        return "missed"
    return "met" if row["eligible"] else "unknown"


def _traffic(row: dict, recipe: dict, q: dict, bandwidth: dict) -> dict | None:
    """A one-read comparison at the requested rate. Never convert peak bandwidth into a speed."""
    if (
        not q["min_tps"]
        or row["fit"] not in ("likely", "fits")
        or row["placement"] not in ("gpu", "cpu", "unified")
        or recipe.get("draft")
        or recipe.get("draft_gib")
        or not recipe.get("kv_bytes_per_token")
    ):
        return None
    # Exact dense-file read model where supported. Otherwise show only the
    # full attention component and avoid guessing active MoE weight traffic.
    dense = row["bandwidth_scenario"]
    demand = (
        dense["min_gbs"]
        if dense
        else recipe["kv_bytes_per_token"]
        * q["context"]
        * q["agents"]
        * q["min_tps"]
        / 1e9
    )
    result = {
        "gbs": demand,
        "scope": "weights_and_cache" if dense else "cache",
        "limit": None,
        "source": None,
    }
    if q.get("bandwidth_gbs") and len(q.get("gpus", [])) <= 1:
        result["limit"] = q["bandwidth_gbs"]
    elif row["placement"] != "cpu":
        name = (
            row["per_device"][0]["name"]
            if row["placement"] == "gpu"
            else q["gpus"][0]["name"]
        )
        spec = bandwidth.get(_device(name))
        capacity = max(g["vram"] for g in q["gpus"] if g["name"] == name)
        if spec and abs(spec.get("vram", capacity) - capacity) < 0.5:
            result.update(limit=spec["gbs"], source=spec["source"])
    return result


def _speed_hint(row: dict, minimum: float) -> str | None:
    """Use forecasts to prioritize tests, never as a measured pass or failure."""
    if not minimum or row["target"] != "unknown" or row["fit"] != "likely":
        return None
    if row["estimate"]:
        low, high = row["estimate"]["tps"]
        if high < minimum:
            return "below"
        return "overlap" if low < minimum else "above"
    traffic = row["traffic"]
    if traffic and traffic["limit"]:
        if traffic["gbs"] > traffic["limit"]:
            return "below"
        if not traffic["source"] and traffic["scope"] == "weights_and_cache":
            return "above"
    return None


def _comparisons(models: set[str], studies: list[dict]) -> dict[str, dict]:
    """Only compare within a shared test. Count a peer once even after repeat publications."""
    records = {}
    for model in models:
        peers: dict[str, set[int]] = defaultdict(set)
        tests = 0
        for study in studies:
            scores = study["scores"]
            if model not in scores:
                continue
            tests += 1
            for other in models.intersection(scores) - {model}:
                diff = scores[model] - scores[other]
                if study.get("lower_is_better"):
                    diff = -diff
                peers[other].add((diff > 0) - (diff < 0))
        ahead_of = sorted(
            other for other, signs in peers.items() if 1 in signs and -1 not in signs
        )
        leads = len(ahead_of)
        trails = sum(-1 in signs and 1 not in signs for signs in peers.values())
        records[model] = {
            "tests": tests,
            "peers": len(peers),
            "leads": leads,
            "ahead_of": ahead_of,
            "trails": trails,
            "mixed": len(peers) - leads - trails,
        }
    return records


def _order(row: dict, recipe: dict, q: dict) -> tuple:
    """Verified decisions depend on measurements. References order experiments only."""
    task = q["task"]
    measured = row["eligible"]
    quality = row["model_comparison"]
    # Equal weight per shared peer. Never compare raw scores across suites.
    balance = quality["leads"] - quality["trails"]
    bits = recipe.get("bits") or 0
    return (
        {"fits": 0, "likely": 1, "unknown": 2, "excluded": 3}[row["fit"]],
        -(row["quality"] or 0),
        (row["first_s"] or math.inf)
        if task == "chat"
        else -(row["tasks_per_hour"] or 0),
        row["speed_hint"] == "below",
        not measured and bits < 3 and row["quant_test"] is None,
        not measured and not (quality["peers"] or row["quant_test"]),
        not measured and not quality["tests"],
        0 if measured else -balance,
        not row["estimate"],
        recipe.get("focus") != task,
        row["placement"] == "offload",
        -int((recipe.get("base_created") or "0").replace("-", "")),
        recipe["model"],
        # Keep low-bit variants visible but don't assume model-level scores survive.
        row["quant_risk"],
        bits < 4,
        row["quant_test"] is None,
        abs(bits - 4) if bits else math.inf,
        row["fidelity"] if row["fidelity"] is not None else math.inf,
        recipe.get("size_gib") or math.inf,
        recipe["id"],
    )


def _prioritize(
    layouts: dict, recipes: dict, studies: list[dict], reports: dict, q: dict
) -> tuple[list[dict], list[str]]:
    """Separate task quality from hardware and from the choice of quantization."""
    feasible = [
        r
        for r in layouts.values()
        if (
            r["fit"] in ("likely", "fits")
            or ("gpus" not in q and r["fit"] != "excluded")
        )
        and r["speed_hint"] != "below"
    ]
    peers = {recipes[r["id"]]["model"] for r in feasible}
    records = _comparisons(peers, studies)
    best_lower: dict[tuple, float] = {}
    for row in feasible:
        report = reports.get(row["id"])
        if report:
            key = (recipes[row["id"]]["model"], report["effort"])
            best_lower[key] = max(best_lower.get(key, 0), report["low"])
    for row in layouts.values():
        recipe = recipes[row["id"]]
        model = recipe["model"]
        row["model_comparison"] = records.get(model) or {
            "tests": sum(model in t["scores"] for t in studies),
            "peers": 0,
            "leads": 0,
            "ahead_of": [],
            "trails": 0,
            "mixed": 0,
        }
        report = reports.get(row["id"])
        row["quant_test"] = report
        row["quant_risk"] = bool(
            report and report["high"] < best_lower.get((model, report["effort"]), 0)
        )
        if row["quant_risk"]:
            row["reasons"].append(
                "A comparable quant of this model had a higher non-overlapping reported score interval."
            )
    rows = sorted(layouts.values(), key=lambda r: _order(r, recipes[r["id"]], q))
    if "gpus" not in q:
        return rows, []
    choices = {}
    for row in rows:
        if row["fit"] in ("likely", "fits") and row["speed_hint"] != "below":
            choices.setdefault(recipes[row["id"]]["model"], row)
    selected = list(choices.values())[:3]

    def created(row: dict) -> str:
        return recipes[row["id"]].get("base_created") or ""

    # A larger study may give an older model more opponents. Reserve the
    # last trial for a newer direct challenger before exploring untested releases.
    challenger = None
    if len(choices) > 3 and not selected[-1]["eligible"]:
        last = selected[-1]
        incumbent = recipes[last["id"]]["model"]
        newest = max(map(created, selected))
        for candidate in list(choices.values())[3:]:
            if candidate["quant_risk"] or (
                recipes[candidate["id"]].get("bits", 0) < 3
                and not candidate["quant_test"]
            ):
                continue
            record = candidate["model_comparison"]
            if created(candidate) > created(last) and incumbent in record["ahead_of"]:
                selected[-1] = candidate
                challenger = incumbent
                break
            if not record["peers"] and created(candidate) > newest:
                selected[-1] = candidate
                newest = created(candidate)
    for row in selected:
        recipe = recipes[row["id"]]
        record = row["model_comparison"]
        if row["eligible"]:
            reason = "Repeated measurements on matching hardware."
        elif challenger and row is selected[-1]:
            reason = f"Newer model ahead of {challenger} in shared tests."
        elif record["peers"]:
            reason = f"Model vs {record['peers']} peers · {record['leads']} ahead, {record['mixed']} mixed, {record['trails']} behind."
        elif row["quant_test"]:
            reason = "Published test for this quant label. File hash unconfirmed."
        elif row["estimate"]:
            reason = "Estimated speed from paired controls."
        elif record["tests"]:
            reason = "Published task test. No fitting peer in the same study."
        elif recipe.get("focus") == q["task"]:
            reason = f"Specialized for {q['task']}. No comparable task grade."
        else:
            reason = "No task comparison. Test locally."
        row["trial_reason"] = reason
    return rows, [r["id"] for r in selected]


def _smaller_input(recipes: dict, q: dict, bandwidth: dict) -> int | None:
    """Offer a shorter input only when the same workload has a plausible memory fit."""
    best = 0
    for r in recipes.values():
        room = (r.get("context") or 0) - q["reply_tokens"]
        if not best < room < q["context"]:
            continue
        shorter = dict(q, context=room)
        row = _layout(r, shorter)
        if row["fit"] != "likely":
            continue
        row["bandwidth_scenario"] = _bandwidth(r, row, shorter)
        traffic = _traffic(row, r, shorter, bandwidth)
        if (
            not traffic
            or traffic["limit"] is None
            or traffic["gbs"] <= traffic["limit"]
        ):
            best = room
    return best or None


def _next_test(q: dict, alternative: str | None) -> str:
    load = (
        " Add a cold request during generation and include queue delays."
        if q["agents"] > 1
        else " Compare cold and cached turns."
    )
    test = {
        "coding": "Grade completed code changes, including tool calls and failures.",
        "chat": "Measure first visible text and full answer time on the same conversations.",
        "documents": "Check retrieval and citations at different positions in the document.",
        "writing": "Compare blind writing samples in the same language and genre.",
    }[q["task"]]
    next_test = f"{test} Use {q['context']:,} input tokens and temperature 1.{load}"
    if alternative:
        next_test = f"Test {alternative} against {q['current']} with the same weights and KV precision. Check peak memory. {next_test}"
    return next_test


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
    hardware = {i: _matched_hardware(row, q) for i, row in layouts.items()}
    options = defaultdict(dict)
    replicated = {}
    for key, records in sorted(_cohorts(catalog["runs"], q).items()):
        identifier, devices, protocol, placement = key
        if (
            devices == hardware[identifier]
            and placement == layouts[identifier]["placement"]
        ):
            options[identifier][protocol] = records
        if _machine_count(records) >= 2:
            replicated[key] = records
    for identifier, row in layouts.items():
        recipe = recipes[identifier]
        _evidence(row, q, options[identifier], history[identifier])
        row["bandwidth_scenario"] = _bandwidth(recipe, row, q)
        row["target"] = _target(row, q)
        row["trial_reason"] = None
        # KL is a fidelity diagnostic for variants of this same model, never a task grade.
        row["fidelity"] = next(
            (
                r["mean_kl"]
                for r in history[identifier]
                if r["id"].startswith("kl-") and "mean_kl" in r
            ),
            None,
        )
        if not row["eligible"] and row["fit"] == "likely":
            row["reasons"].append(
                "Trial order uses task comparisons where available. Local quality is unverified."
            )
            if row["observed_min_tps"] is None:
                transfer = (
                    _transfer(recipe, hardware[identifier], replicated, recipes)
                    if row["placement"] == "gpu"
                    else None
                )
                if transfer:
                    row.update(
                        evidence="estimated", tps=transfer["tps"], estimate=transfer
                    )
                    row["reasons"].append(
                        "Decode range from paired GPUs, subject to measurement error."
                    )
        row["traffic"] = _traffic(row, recipe, q, catalog.get("bandwidth", {}))
        row["speed_hint"] = _speed_hint(row, q["min_tps"])
        if row["speed_hint"] == "below":
            risk = f"The estimated range falls below {q['min_tps']:g} tok/s."
            if not row["estimate"] and (traffic := row["traffic"]):
                risk = f"At {q['min_tps']:g} tok/s the one-read scenario needs {traffic['gbs']:.1f} GB/s, above {traffic['limit']:g} GB/s."
            row["reasons"].insert(
                0, risk + " Test actual speed before relying on this setup."
            )
    references = [
        test
        for test in catalog.get("model_tests", [])
        if test["task"] == q["task"]
        and ("requires_tag" not in test or test["requires_tag"] in q["tags"])
    ]
    quant_study = catalog.get("quant_tests", {}) if q["task"] == "coding" else {}
    rows, shortlist = _prioritize(
        layouts, recipes, references, quant_study.get("scores", {}), q
    )
    eligible = [r for r in rows if r["eligible"]]
    trial_order = {name: i for i, name in enumerate(shortlist)}
    rows.sort(key=lambda r: (not r["eligible"], trial_order.get(r["id"], 3)))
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
        "model_tests": references,
        "quant_source": quant_study.get("source"),
        "window": q["context"] + q["reply_tokens"],
        "suggested_context": None,
        "rows": rows,
        "shortlist": shortlist,
        "tuning_candidate": alternative,
        "pick": None,
    }
    next_test = _next_test(q, alternative)
    if "gpus" not in q:
        return dict(
            result,
            verdict="browse",
            reason="Choose hardware to check fit and compare runs.",
            next_test="Select your GPUs and available RAM.",
        )
    requirements = []
    if q["min_tps"]:
        requirements.append(f"{q['min_tps']:g} tok/s per agent")
    if "max_queue_s" in q:
        requirements.append(f"queue ≤ {q['max_queue_s']:g} s")
    target = " and ".join(requirements)
    if not shortlist:
        window = result["window"]
        limit = max((r.get("context") or 0 for r in recipes.values()), default=0)
        if limit and window > limit:
            result["suggested_context"] = _smaller_input(
                recipes, q, catalog.get("bandwidth", {})
            )
            return dict(
                result,
                verdict="insufficient",
                reason=f"Each agent needs {window:,} tokens ({q['context']:,} input + {q['reply_tokens']:,} reply). The largest catalog window is {limit:,}.",
                next_test=(
                    f"Test {target} after reducing the input."
                    if target
                    else "Reduce the input or reserve a smaller reply."
                ),
            )
        if any(r["fit"] == "likely" and r["speed_hint"] == "below" for r in rows):
            return dict(
                result,
                verdict="insufficient",
                reason=f"No verified winner. All potential fits show a risk at {q['min_tps']:g} tok/s.",
                next_test="Check a lighter build or test the speed assumption locally.",
            )
        if any(r["target"] == "missed" for r in rows):
            return dict(
                result,
                verdict="insufficient",
                reason=f"No verified winner. Measured runs missed the target ({target}).",
                next_test=next_test,
            )
        return dict(
            result,
            verdict="insufficient",
            reason="No build clears all workload and hardware checks.",
            next_test="Inspect the reasons for each build before changing your constraints.",
        )
    if len(eligible) == 1:
        result["pick"] = eligible[0]["id"]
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
        ):
            if current is None:
                return dict(
                    result,
                    pick=first,
                    verdict="match",
                    reason="Leads the measured builds on paired tasks.",
                    next_test=next_test,
                )
            if first == current:
                result["pick"] = current
                return dict(
                    result,
                    verdict="keep",
                    reason="The current setup leads on paired tasks.",
                    next_test=next_test,
                )
            if current in {r["id"] for r in eligible} and (
                recipes[first]["model"] != recipes[current]["model"]
                or first == alternative
            ):
                result["pick"] = first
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
    if len(eligible) == 1:
        return dict(
            result,
            verdict="match",
            reason="One measured match. No evidence of superiority over other builds.",
            next_test=next_test,
        )
    if eligible:
        reason = (
            "No verified winner. Multiple measured matches need a paired comparison."
        )
    else:
        reason = "No verified winner. " + (
            f"Target unverified at {target}."
            if target
            else "Task quality is unverified."
        )
    return dict(result, verdict="try", reason=reason, next_test=next_test)
