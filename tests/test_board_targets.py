"""The board must stay useful and honest even without any calibrated runs."""

from collections import Counter

import pytest

from llamacpp_tuner.boards import client

MACHINES = [
    {"ram": 64, "gpus": [{"name": "RTX 5090", "vram": 32}]},
    {"ram": 64, "gpus": [{"name": "RTX 4090", "vram": 24}]},
    {"ram": 96, "gpus": [{"name": "RX 7900 XTX", "vram": 24}]},
    {"ram": 48, "gpus": [{"name": "Apple M4 Pro", "vram": 48}]},
    {"ram": 64, "gpus": []},
    {
        "ram": 96,
        "gpus": [{"name": "RX 7900 XTX", "vram": 24}, {"name": "RTX 4070", "vram": 12}],
    },
    {"ram": 32, "gpus": [{"name": "Unknown", "vram": 16}]},
]


@pytest.fixture(scope="module")
def sparse():
    return dict(client.snapshot(), runs=[])


@pytest.mark.parametrize("hardware", MACHINES)
@pytest.mark.parametrize("task", client.TASKS)
def test_no_memory_only_winners(sparse, hardware, task):
    occupied = max(r["context"] for r in sparse["recipes"])
    query = dict(hardware, task=task, context=occupied, agents=1, min_tps=60)
    result = client.recommend(query, catalog=sparse)
    assert result["verdict"] == "insufficient"
    assert result["pick"] is None and result["shortlist"] == []
    assert all(r["fit"] == "excluded" for r in result["rows"])
    assert result["suggested_context"] <= occupied - 4096
    for rate in (0, 60, 1000):
        trials = client.recommend(
            dict(query, context=result["suggested_context"], min_tps=rate),
            catalog=sparse,
        )
        assert trials["pick"] is None
        known_gpu = hardware["gpus"] and hardware["gpus"][0]["name"] != "Unknown"
        if known_gpu and rate == 1000:
            assert not trials["shortlist"] and trials["verdict"] == "insufficient"
            assert all(
                r["speed_hint"] == "below"
                for r in trials["rows"]
                if r["fit"] == "likely"
            )
        else:
            assert trials["shortlist"]
        assert not any(r["eligible"] for r in trials["rows"])
        if rate:
            assert f"{rate:g} tok/s" in trials["reason"]
        for row in trials["rows"]:
            if row["id"] in trials["shortlist"]:
                assert row["target"] == ("unknown" if rate else "not_requested")
                assert row["trial_reason"] and row["fit"] == "likely"
    queued = client.recommend(
        dict(query, context=8192, min_tps=0, max_queue_s=0), catalog=sparse
    )
    assert queued["pick"] is None and "queue" in queued["reason"].lower()
    assert all(r["target"] == "unknown" for r in queued["rows"])


def test_actual_screenshot_request_and_output_boundary():
    request = {**MACHINES[0], "context": 262144, "min_tps": 60}
    full = client.recommend(request)
    assert full["window"] == 266240
    assert full["pick"] is None
    assert full["suggested_context"] is None and full["shortlist"]
    by_id = {r["id"]: r for r in full["rows"]}
    assert by_id["qwen3-6-35b-a3b-unsloth-ud-q4-k-xl"]["fit"] == "excluded"
    assert all(by_id[key]["target"] == "unknown" for key in full["shortlist"])
    assert all("qwen3-6" not in key for key in full["shortlist"])
    assert by_id["qwen4-35b-a3b-unsloth-ud-q4-k-m"]["fit"] == "likely"
    assert by_id["qwen4-strata"]["fit"] == "excluded"
    short = client.recommend(dict(request, context=258048))
    build = "qwen3-6-35b-a3b-unsloth-ud-q4-k-xl"
    row = next(r for r in short["rows"] if r["id"] == build)
    assert row["fit"] == "likely" and row["kv_gib"] == 5
    assert row["target"] == "unknown" and row["tps"] is None
    assert short["pick"] is None
    assert len(Counter(r["id"] for r in short["rows"])) == len(short["rows"])


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, 2**31])
def test_invalid_reserve(bad):
    with pytest.raises(ValueError):
        client.recommend({"reply_tokens": bad})


def test_model_studies_give_trials_context_but_never_grade_a_quant(sparse):
    for task in client.TASKS:
        d = client.recommend(
            dict(MACHINES[0], task=task, context=16384, min_tps=60), catalog=sparse
        )
        assert d["model_tests"] and all(t["task"] == task for t in d["model_tests"])
        assert all(r["quality"] is None and r["tps"] is None for r in d["rows"])
        assert d["pick"] is None
        assert [r["id"] for r in d["rows"][: len(d["shortlist"])]] == d["shortlist"]
        assert len({r["id"] for r in d["rows"] if r["trial_reason"]}) == len(
            d["shortlist"]
        )
    codes = client.recommend(
        dict(MACHINES[0], context=258048, min_tps=60), catalog=sparse
    )
    assert {x["benchmark"] for x in codes["model_tests"]} >= {
        "Terminal-Bench 2.0",
        "SWE-bench Verified",
        "Aider Polyglot · 225",
        "Agent-eval · repository fixes",
    }
    assert len({model for t in codes["model_tests"] for model in t["scores"]}) >= 16
    assert all(
        codes["rows"][i]["model_comparison"]["peers"]
        and "peers" in codes["rows"][i]["trial_reason"]
        for i in (0, 1)
    )
    assert all(x["evidence"] == "unverified" for x in codes["rows"])


def test_unknown_model_and_invalid_scores_do_not_enter_a_snapshot():
    from llamacpp_tuner.boards.catalog import validate_catalog

    for scores in [
        {"unknown": 5},
        {"Qwen3.5 27B": float("nan")},
        {"Gemma 4 31B": True},
    ]:
        data = client.snapshot()
        data["model_tests"][0]["scores"] = scores
        with pytest.raises(ValueError, match="model test"):
            validate_catalog(data)


def test_named_device_scenarios_are_not_generic_gpu_performance():
    q = {**MACHINES[0], "context": 258048, "min_tps": 60}

    def demand(name="RTX 5090", vram=32, **others):
        a = client.recommend(dict(q, gpus=[{"name": name, "vram": vram}], **others))
        return next(
            row["traffic"]
            for row in a["rows"]
            if row["id"] == "qwen3-6-35b-a3b-unsloth-ud-q4-k-xl"
        )

    assert demand()["limit"] == 1792
    assert demand()["scope"] == "cache"
    assert demand()["gbs"] == pytest.approx(317.0893824)
    assert demand("RTX 5090 Laptop GPU")["limit"] is None
    assert demand("Unknown")["limit"] is None
    assert demand(vram=48)["limit"] is None
    assert demand(bandwidth_gbs=100)["limit"] == 100
    assert demand(bandwidth_gbs=100)["source"] is None
