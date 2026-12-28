"""Offline board inputs. Weight metadata comes from pinned Hub revisions.

weights.json groups reviewed files by repository. Sizes and digests are Hub
LFS metadata, not estimates based on nominal bits. Cache rates cover full
attention layers: FP16 K and V × head size × KV heads × full layers,
plus indexer keys where documented. Looped models count each pass.
The remaining state and workspace depend on the backend and are not assumed.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from . import quant_tests

_ROOT = Path(__file__).parent
_GIB = 2**30
_XTX = "RX 7900 XTX"
_SCHEMA = "1"


def _recipes(repo: str, group: dict, quant: str, files: list[dict]) -> list[dict]:
    model = group["model"]
    size = sum(f["bytes"] for f in files)
    params = group["params"]
    owner = repo.split("/")[0]
    method = "GGUF"
    if quant.startswith("UD-"):
        method = "Unsloth Dynamic"
    elif "GSQ-RCO" in repo:
        method = "GSQ-RCO"
    elif quant.startswith("QAD-"):
        method = "QAD"
    variant = f"{method}-{quant}" if method == "GSQ-RCO" else quant
    slug = re.sub(r"[^a-z0-9]+", "-", f"{model}-{owner}-{variant}".lower())
    recipe = {
        "id": slug,
        "model": model,
        "base_repo": group["base_repo"],
        "base_created": group["base_created"],
        "params_b": round(params / 1e9, 3),
        "method": method,
        "quant": quant,
        "bits": int(re.findall(r"\d+", quant)[0]),
        "bpw": round(size * 8 / params, 3),
        "repo": repo,
        "revision": group["revision"],
        "license": group["license"],
        "files": [f["file"] for f in files],
        "sha256": [f["sha256"] for f in files],
        "bytes": size,
        "size_gib": size / _GIB,
        "engine": "llama.cpp",
        "backend": "Auto",
        "placement": "auto",
        "kv": "F16",
        "kv_bytes_per_token": group["kv_bytes_per_token"],
        "context": group["context"],
        "tags": group["tags"],
        "notes": group["notes"],
        "source": f"https://huggingface.co/{repo}/tree/{group['revision']}",
    }
    for key in ("focus", "family", "bandwidth_model"):
        if key in group:
            recipe[key] = group[key]
    if group.get("ngram_shard"):
        # llama.cpp maps the PLE lookup table as an input tensor on the host.
        # It ships alone in the last shard of these specific pinned builds.
        recipe["host_weights_gib"] = files[-1]["bytes"] / _GIB
        if group.get("shared_ngram"):
            recipe["shared_ngram"] = True
    if "draft" not in group:
        return [recipe]
    draft = group["draft"]
    if "projector" in group:
        # The hardware-specific Strata build only exists for this target.
        portable = dict(recipe, tags=[t for t in recipe["tags"] if t != "vision"])
        if quant != "UD-Q6_K_XL":
            return [portable]
        recipe.pop("host_weights_gib", None)
        return [
            portable,
            dict(
                recipe,
                id="qwen4-strata",
                engine="Strata",
                build="0.2.26 + lct",
                backend="HIP + CUDA",
                draft=draft,
                draft_gib=draft["bytes"] / _GIB,
                projector=group["projector"],
                context=262144,
                kv_bytes_per_token=20480,
                placement="split",
                devices=[_XTX, "RTX 4070"],
                experimental=True,
                max_active=2,
                notes="Requires Strata pack conversion, a separate draft and CPU vision projector. Expert placement depends on available memory.",
            ),
        ]
    recipe.update(
        draft=draft,
        draft_gib=draft["bytes"] / _GIB,
        context=262144,
        devices=[_XTX],
        max_active=1,
    )
    if quant == "MXFP4_MOE":
        return [
            dict(
                recipe,
                id="mistral-nano-pyroclast",
                method="MXFP4 experts",
                engine="Pyroclast",
                build="0.6.1 + lct",
                backend="HIP",
                placement="offload",
                ram_gib=64,
                notes=group["notes"]
                + " One active slot, 20 GiB parked cache. Noncommercial engine license.",
            )
        ]
    recipe["method"] = "Official INT4"
    return [
        dict(
            recipe,
            id="muse-glimmer15",
            engine="Glimmer Turbo",
            build="llama.cpp + lct next",
            backend="HIP + CUDA",
            placement="split",
            devices=[_XTX, "RTX 4070"],
            notes=group["notes"]
            + " The helper handles cold prompts from 16K. Its layer split depends on free memory.",
        ),
        dict(
            recipe,
            id="muse-pyroclast",
            experimental=True,
            engine="Pyroclast",
            build="0.5.4",
            backend="HIP",
            placement="gpu",
            notes=group["notes"]
            + " Requires the Muse build. Noncommercial engine license.",
        ),
        dict(
            recipe,
            id="muse-citri",
            experimental=True,
            engine="Citri",
            build="ac5aaf9",
            backend="Vulkan",
            placement="gpu",
            kv="Compressed global",
            kv_bytes_per_token=None,
            notes="External Vulkan engine with compressed global cache. Evaluate quality separately.",
        ),
    ]


def load_catalog() -> dict:
    """Read a fresh copy so callers can add private measurements without leaking them."""
    groups = json.loads((_ROOT / "weights.json").read_text(encoding="utf-8"))
    recipes = [
        recipe
        for repo, group in groups.items()
        for quant, files in group["weights"].items()
        for recipe in _recipes(repo, group, quant, files)
    ]
    data = {
        "version": _SCHEMA,
        "date": "2026-12-29",
        "bandwidth": json.loads((_ROOT / "bandwidth.json").read_text(encoding="utf-8")),
        "quant_tests": json.loads(
            (_ROOT / "quant_references.json").read_text(encoding="utf-8")
        ),
        "model_tests": json.loads(
            (_ROOT / "model_tests.json").read_text(encoding="utf-8")
        ),
        "recipes": recipes,
        "runs": json.loads((_ROOT / "measurements.json").read_text(encoding="utf-8")),
    }
    validate_catalog(data)
    return data


def _require(value: bool, message: str) -> None:
    if not value:
        raise ValueError("Invalid board catalog: " + message)


def _text(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 4096 and value.isprintable()


def _positive(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value < 1e18
    )


def _list(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(_text(x) for x in value)


def _source(row: dict) -> None:
    _require(_text(row.get("source")), "missing source")
    url = urlsplit(row["source"])
    _require(
        url.scheme == "https" and bool(url.hostname), "source must be an HTTPS URL"
    )


def validate_catalog(data: dict) -> None:
    """Check the shape and links of a snapshot. This does not authenticate its publisher."""
    _require(
        isinstance(data, dict) and data.get("version") == _SCHEMA, "unsupported schema"
    )
    _require(_text(data.get("date")), "missing catalog date")
    date.fromisoformat(data["date"])
    recipes = set()
    for key, ids in (("recipes", recipes), ("runs", set())):
        _require(isinstance(data.get(key), list), f"missing {key}")
        for row in data[key]:
            _require(
                isinstance(row, dict) and _text(row.get("id")), f"invalid {key} row"
            )
            name = row["id"]
            _require(
                bool(re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)) and name not in ids,
                f"bad or duplicate {key} id",
            )
            ids.add(name)
            if key == "recipes" or row.get("source") != "board-validation.txt":
                _source(row)
            if key == "recipes":
                _validate_recipe(row)
            else:
                _validate_run(row, recipes)
    _require(bool(recipes), "no recipes")
    if "quant_tests" in data:
        quant_tests.validate(data["quant_tests"], data["recipes"])
    bandwidth = data.get("bandwidth", {})
    _require(isinstance(bandwidth, dict), "bad bandwidth table")
    for key, device in bandwidth.items():
        _require(
            _text(key) and isinstance(device, dict) and _positive(device.get("gbs")),
            "bad device bandwidth",
        )
        if "vram" in device:
            _require(_positive(device["vram"]), "bad device capacity")
        _source(device)
    models = {r["model"] for r in data["recipes"]}
    tests = data.get("model_tests", [])
    _require(isinstance(tests, list), "bad model tests")
    for test in tests:
        _require(
            isinstance(test, dict)
            and all(_text(test.get(k)) for k in ("benchmark", "task", "scope")),
            "bad model test",
        )
        _source(test)
        if "requires_tag" in test:
            _require(_text(test["requires_tag"]), "invalid test capability")
        _require(
            type(test.get("lower_is_better", False)) is bool, "invalid test direction"
        )
        scores = test.get("scores")
        _require(
            isinstance(scores, dict)
            and bool(scores)
            and scores.keys() <= models
            and all(type(n) in (float, int) and 0 <= n <= 100 for n in scores.values()),
            "bad model test scores",
        )


def _artifact(meta: dict, files: list, hashes: list) -> None:
    repo, rev = meta.get("repo"), meta.get("revision")
    _require(
        isinstance(repo, str)
        and bool(re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", repo))
        and ".." not in repo,
        "bad Hub repository",
    )
    _require(
        isinstance(rev, str) and bool(re.fullmatch(r"[a-f0-9]{40}", rev)),
        "bad revision",
    )
    _require(
        _list(files)
        and all(
            re.fullmatch(r"[\w./-]+\.gguf", f)
            and not f.startswith("/")
            and ".." not in f
            for f in files
        ),
        "invalid weight path",
    )
    _require(
        _list(hashes)
        and len(hashes) == len(files)
        and all(re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes),
        "bad file hashes",
    )
    if meta.get("shared_ngram"):
        _require(
            len(files) == 2
            and files[0].endswith("-00001-of-00002.gguf")
            and files[1] == "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
            and meta["repo"] == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
            and _positive(meta.get("host_weights_gib")),
            "invalid shared n-gram shard",
        )
        return
    split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", files[0])
    if split or len(files) > 1 or re.search(r"-\d{5}-of-\d{5}\.gguf$", files[0]):
        _require(
            split is not None
            and int(split[2]) == len(files)
            and all(
                f == f"{split[1]}-{i:05d}-of-{split[2]}.gguf"
                for i, f in enumerate(files, 1)
            ),
            "incomplete shard set",
        )


def _validate_recipe(row: dict) -> None:
    for key in ("model", "method", "engine", "backend", "quant", "notes"):
        _require(_text(row.get(key)), f"bad {key}")
    _require(_list(row.get("tags")), "missing tags")
    if "base_repo" in row or "base_created" in row:
        _require(
            _text(row.get("base_repo"))
            and re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", row["base_repo"])
            is not None
            and ".." not in row["base_repo"],
            "bad upstream repository",
        )
        _require(_text(row.get("base_created")), "bad upstream creation date")
        date.fromisoformat(row["base_created"])
    _artifact(row, row.get("files", []), row.get("sha256", []))
    for key in ("draft", "projector"):
        if key in row:
            side = row[key]
            _require(
                isinstance(side, dict) and _positive(side.get("bytes")),
                f"invalid {key}",
            )
            _artifact(side, [side.get("file")], [side.get("sha256")])
    if row.get("draft"):
        _require(
            row.get("draft_gib") == row["draft"]["bytes"] / _GIB,
            "inconsistent draft size",
        )
    if "bytes" in row:
        _require(
            _positive(row["bytes"]) and row.get("size_gib") == row["bytes"] / _GIB,
            "inconsistent file size",
        )
    _require(
        _positive(row.get("size_gib"))
        and _positive(row.get("context"))
        and type(row["context"]) is int,
        "bad size or context",
    )
    for key in ("family", "focus", "kv", "license", "build"):
        if row.get(key) is not None:
            _require(_text(row[key]), f"bad {key}")
    if "host_weights_gib" in row:
        _require(
            _positive(row["host_weights_gib"])
            and row["host_weights_gib"] < row["size_gib"]
            and len(row["files"]) >= 2,
            "bad host weights",
        )
    for key in ("pruned", "bandwidth_model", "experimental", "shared_ngram"):
        if key in row:
            _require(type(row[key]) is bool, f"bad {key}")
    if "max_active" in row:
        _require(
            type(row["max_active"]) is int and _positive(row["max_active"]),
            "invalid slot count",
        )
    if "bits" in row:
        _require(
            type(row["bits"]) is int and 0 < row["bits"] <= 64, "invalid bit width"
        )
    for key in (
        "params_b",
        "kv_bytes_per_token",
        "bpw",
        "draft_gib",
        "overhead_gib",
        "ram_gib",
    ):
        if row.get(key) is not None:
            _require(_positive(row[key]), f"bad {key}")
    _require(
        row.get("placement") in ("auto", "gpu", "cpu", "split", "offload", "unified"),
        "bad placement",
    )
    if row.get("devices") is not None:
        _require(_list(row["devices"]), "bad devices")
    if row.get("gpu_gib") is not None:
        _require(
            isinstance(row["gpu_gib"], list)
            and all(_positive(g) for g in row["gpu_gib"]),
            "bad GPU memory",
        )


def _validate_run(row: dict, recipes: set[str]) -> None:
    for key in ("hardware", "date", "task", "notes"):
        _require(_text(row.get(key)), f"bad run {key}")
    date.fromisoformat(row["date"])
    recipe = row.get("recipe_id")
    _require(
        "recipe_id" in row
        and (recipe is None or (_text(recipe) and recipe in recipes)),
        "unknown recipe",
    )
    _require(
        row.get("evidence") in ("unverified", "reported", "submitted", "verified"),
        "unknown evidence",
    )
    for key in (
        "context",
        "agents",
        "tps",
        "wall_s",
        "first_s",
        "total",
        "temperature",
        "passed",
        "queue_s",
    ):
        v = row.get(key)
        if v is not None:
            _require(
                type(v) in (int, float) and 0 <= v < 1e18,
                f"bad {key}",
            )
    if row.get("passed") is not None:
        _require(
            _positive(row.get("total")) and row["passed"] <= row["total"],
            "impossible pass count",
        )
