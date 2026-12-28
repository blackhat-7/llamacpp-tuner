"""Board provenance and release checks, without a live Hub or local weights."""

from datetime import date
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
    official = [r for r in muse if r["repo"].startswith("meta-models/")]
    assert {r["id"] for r in official} == {
        "muse-glimmer15",
        "muse-pyroclast",
        "muse-citri",
    }
    assert len({r["sha256"][0] for r in official}) == 1
    assert len({r["engine"] for r in official}) == 3
    assert all(r["draft_gib"] > 0 for r in official)
    assert {r["method"] for r in muse if r["engine"] == "llama.cpp"} >= {
        "GSQ-RCO",
        "Unsloth Dynamic",
    }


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


def test_portable_models_keep_upstream_dates_and_per_file_identity():
    data = load_catalog()
    upstream = {}
    portable = set()
    for r in data["recipes"]:
        assert date.fromisoformat(r["base_created"]) <= date.fromisoformat(data["date"])
        assert upstream.setdefault(r["model"], (r["base_repo"], r["base_created"])) == (
            r["base_repo"],
            r["base_created"],
        )
        if r["engine"] == "llama.cpp":
            assert r["placement"] == "auto"
            assert (
                not r.get("devices") and not r.get("draft") and not r.get("projector")
            )
            portable.add(r["model"])
    assert {
        "Qwen4 35B A3B",
        "Muse Glimmer 1.5 30B",
        "NemoChonk Nano 95B A7B",
        "Qwen3.8 Flash Next",
        "Inkling 2 Mini",
        "LFM3 1.7B",
        "Flint v1.1",
        "Nanbeige4.3 3B",
    } <= portable


def test_qwen4_portable_and_strata_share_only_the_intended_target():
    data = load_catalog()
    builds = [r for r in data["recipes"] if r["model"] == "Qwen4 35B A3B"]
    [strata] = [r for r in builds if r["engine"] == "Strata"]
    assert strata["id"] == "qwen4-strata" and strata["context"] == 262144
    assert strata["quant"] == "UD-Q6_K_XL" and "vision" in strata["tags"]
    assert strata["devices"] == ["RX 7900 XTX", "RTX 4070"]
    assert "host_weights_gib" not in strata
    portable = [r for r in builds if r["engine"] == "llama.cpp"]
    assert len([r for r in portable if r["sha256"] == strata["sha256"]]) == 1
    for r in portable:
        assert r["context"] == 1048576 and "vision" not in r["tags"]
        assert 0 < r["host_weights_gib"] < r["size_gib"]
        assert r["base_repo"] == "Qwen/Qwen4-35B-A3B"
        assert r["kv_bytes_per_token"] == 10 * (2 * 2 * 256 + 128) * 2
    assert {"Q4_K_S", "Q3_K_XL", "IQ3_S"} <= {
        r["quant"] for r in portable if r["method"] == "GSQ-RCO"
    }
    assert {"UD-Q4_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS"} <= {
        r["quant"] for r in portable if r["method"] == "Unsloth Dynamic"
    }
    [ud] = [r for r in portable if r["quant"] == "UD-Q4_K_XL"]
    assert ud["bytes"] == 25096552544 + 11520258240
    assert ud["host_weights_gib"] == 11520258240 / (2**30)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("host_weights_gib", -1),
        ("host_weights_gib", 10**6),
        ("base_repo", "../run"),
        ("base_created", "2026-02-31"),
        ("shared_ngram", False),
        ("files", ["test-00001-of-00002.gguf", "missing.gguf"]),
    ],
)
def test_incomplete_or_mislabelled_shared_table_rejected(field, bad):
    data = load_catalog()
    recipe = next(r for r in data["recipes"] if r.get("shared_ngram"))
    recipe[field] = bad
    with pytest.raises(ValueError):
        validate_catalog(data)
