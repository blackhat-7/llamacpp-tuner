"""Board provenance and release checks, without a live Hub or local weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bench.check_catalog import audit
from llamacpp_tuner.boards.catalog import load_catalog, validate_catalog


def test_catalog_keeps_competing_artifacts_and_engines_separate():
    data = load_catalog()
    recipes = data["recipes"]
    qwen = [r for r in recipes if r["model"] == "Qwen3.8 27B"]
    assert {r["method"] for r in qwen if r["bits"] == 3} >= {
        "GGUF",
        "GSQ-RCO",
        "Unsloth Dynamic",
    }
    # Two publishers use the very same basename for different weights.
    same_name = [r for r in qwen if r["method"] == "GSQ-RCO" and r["quant"] == "IQ3_S"]
    assert len({r["repo"] for r in same_name}) >= 2
    assert len({r["sha256"][0] for r in same_name}) == len(same_name)
    assert len({r["id"] for r in same_name}) == len(same_name)
    muse = [r for r in recipes if r["model"] == "Muse Glimmer 1.5 30B"]
    assert len({r["sha256"][0] for r in muse}) == 1
    assert len({r["engine"] for r in muse}) >= 2
    assert all(r["draft_gib"] > 0 for r in muse)


def test_catalog_retains_evidence_limitations():
    runs = load_catalog()["runs"]
    timing = [
        r for r in runs if r["id"].startswith("muse-") and r.get("generated") == 512
    ]
    assert len(timing) >= 12
    assert all(
        r.get("capped") and not r.get("complete") and "passed" not in r for r in timing
    )
    assert all(r["evidence"] != "verified" for r in runs if r["recipe_id"] is None)
    assert all("mean_kl" not in r or "passed" not in r for r in runs)


@pytest.mark.parametrize(
    ("kind", "bad"),
    [
        ("recipes", {"files": ["../other.gguf"]}),
        ("recipes", {"revision": "main"}),
        ("recipes", {"sha256": [None]}),
        ("recipes", {"size_gib": float("nan")}),
        ("recipes", {"source": "javascript:alert(1)"}),
        ("recipes", {"draft": {"file": "draft.gguf"}}),
        ("recipes", {"bits": True}),
        ("runs", {"recipe_id": "x-no-such-recipe"}),
        ("runs", {"total": 1, "passed": 3}),
        ("runs", {"tps": float("inf")}),
    ],
)
def test_bad_snapshot_rejected(kind, bad):
    data = load_catalog()
    data[kind][0].update(bad)
    with pytest.raises(ValueError):
        validate_catalog(data)


def test_incomplete_shards_rejected_even_with_matching_hash_count():
    data = load_catalog()
    split = next(r for r in data["recipes"] if len(r["files"]) > 1)
    split["files"].pop()
    split["sha256"].pop()
    with pytest.raises(ValueError, match="incomplete shard set"):
        validate_catalog(data)


def test_hub_audit_checks_pinned_and_latest_files():
    api = Mock()
    file = SimpleNamespace(
        rfilename="a.gguf", size=100, lfs=SimpleNamespace(sha256="old")
    )
    api.model_info.side_effect = [
        SimpleNamespace(sha="abc", siblings=[file]),
        SimpleNamespace(sha="def", siblings=[]),
    ]
    problems = audit(api, "owner/model", "abc", {"a.gguf": (100, "new")})
    assert len(problems) == 2
    assert "@abc/a.gguf" in problems[0] and "old" in problems[0]
    assert "@main/a.gguf" in problems[1] and "missing" in problems[1]
