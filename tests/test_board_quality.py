"""Quality signals guide trials without certifying a device, file or speed."""

from copy import deepcopy

import pytest
from test_board_ranking import GPU, recipe, runs

from llamacpp_tuner.boards import client
from llamacpp_tuner.boards.ranking import recommend


def test_order_uses_direct_quality_and_is_independent_of_file_order():
    old = recipe("old", focus="coding", base_created="2024-10-01")
    recent = recipe("recent", base_created="2026-01-01")
    third = recipe("third", base_created="2026-06-01")
    grades = [
        {"task": "coding", "scores": {"old": 70, "recent": 85, "third": 80}},
        {
            "task": "coding",
            "scores": {"recent": 10, "third": 6},
            "lower_is_better": True,
        },
        {"task": "chat", "scores": {"old": 99, "recent": 32}},
    ]
    catalog = {"recipes": [third, old, recent], "model_tests": grades, "runs": []}
    for task in ("coding", "chat"):
        query = {"gpus": [GPU], "task": task}
        answer = recommend(catalog, query)
        assert answer["pick"] is None
        other = recommend(
            dict(
                catalog,
                recipes=list(reversed(catalog["recipes"])),
                model_tests=list(reversed(grades)) + grades,
            ),
            query,
        )
        assert answer["shortlist"] == other["shortlist"]
        if task == "coding":
            assert answer["shortlist"] == ["third", "recent", "old"]
            score = answer["rows"][0]["model_comparison"]
            assert score == {
                "tests": 2,
                "leads": 1,
                "ahead_of": ["old"],
                "mixed": 1,
                "trails": 0,
                "peers": 2,
            }
        else:
            assert answer["shortlist"][0] == "old"
            assert answer["rows"][0]["model_comparison"]["leads"] == 1


def test_references_do_not_displace_a_measured_match():
    records = runs("old")
    catalog = {
        "recipes": [recipe("old"), recipe("new", base_created="2026-12-28")],
        "runs": records,
        "model_tests": [{"task": "coding", "scores": {"new": 99, "old": 5}}],
    }
    answer = recommend(
        catalog, {"gpus": [GPU], "context": 204800, "agents": 2, "min_tps": 60}
    )
    assert answer["pick"] == "old"
    assert answer["rows"][0]["quality"] == 0.5
    assert answer["rows"][1]["quality"] is None


def test_new_untested_release_can_be_explored_without_a_fabricated_grade():
    models = [recipe(name, base_created="2026-02-02") for name in ("a", "b", "c")]
    models.append(recipe("latest", base_created="2026-12-20"))
    catalog = {
        "recipes": models,
        "runs": [],
        "model_tests": [{"task": "coding", "scores": {"a": 95, "b": 85, "c": 65}}],
    }
    result = recommend(catalog, {"gpus": [GPU]})
    assert result["shortlist"] == ["a", "b", "latest"]
    row = next(x for x in result["rows"] if x["id"] == "latest")
    assert row["quality"] is None and row["model_comparison"]["tests"] == 0
    assert row["model_comparison"]["trails"] == 0 and "No task" in row["trial_reason"]
    models[-1]["size_gib"] = 99
    assert "latest" not in recommend(catalog, {"gpus": [GPU]})["shortlist"]


def test_quant_comparisons_stay_within_model_engine_effort_and_workload():
    catalog = {
        "recipes": [recipe("a"), recipe("b", model="a"), recipe("c")],
        "runs": [],
        "quant_tests": {
            "scores": {
                "a": {"score": 20, "high": 30, "low": 10, "effort": "high"},
                "b": {"score": 50, "high": 65, "low": 40, "effort": "high"},
                "c": {"score": 99, "high": 100, "low": 90, "effort": "high"},
            }
        },
    }
    query = {"gpus": [GPU]}

    def by_id(**filters):
        answer = recommend(catalog, dict(query, **filters))
        assert answer["pick"] is None and all(
            r["quality"] is None for r in answer["rows"]
        )
        return {r["id"]: r for r in answer["rows"]}

    rows = by_id()
    assert rows["a"]["quant_risk"] and not rows["b"]["quant_risk"]
    assert rows["a"]["trial_reason"] is None and rows["b"]["trial_reason"]
    assert all(not r["quant_test"] for r in by_id(task="writing").values())
    catalog["quant_tests"]["scores"]["b"]["effort"] = "low"
    assert not by_id()["a"]["quant_risk"]


def test_tool_only_tests_require_explicit_workload():
    normal = client.recommend({"task": "chat"})
    tools = client.recommend({"task": "chat", "tags": ["tools"]})
    assert not any(t.get("requires_tag") for t in normal["model_tests"])
    assert any(t.get("requires_tag") == "tools" for t in tools["model_tests"])


def test_mapped_weights_are_not_charged_to_dedicated_vram():
    setup = recipe("a", size_gib=45, host_weights_gib=35)
    catalog = {"recipes": [setup], "runs": []}
    dedicated = recommend(catalog, {"gpus": [GPU], "ram": 32})["rows"][0]
    assert dedicated["fit"] == "likely"
    assert dedicated["per_device"][0]["required_gib"] == 11.188
    assert "memory-mapped" in " ".join(dedicated["reasons"])
    for cards in ([], [{"name": "Apple M4", "vram": 32}]):
        assert (
            recommend(catalog, {"gpus": cards, "ram": 32})["rows"][0]["fit"]
            == "excluded"
        )


def test_score_cache_only_changes_references_and_survives_a_failed_check(monkeypatch):
    from llamacpp_tuner.boards import quant_tests

    original = client.snapshot()
    update = deepcopy(original["quant_tests"])
    update["scores"].pop(next(iter(update["scores"])))
    monkeypatch.setattr(quant_tests, "collect", lambda recipes: update)
    assert client.refresh_quant_tests(original) == len(update["scores"])
    after = client.snapshot()
    assert after["quant_tests"] == update and after["snapshot"] != original["snapshot"]
    assert after["recipes"] == original["recipes"] and after["runs"] == original["runs"]
    monkeypatch.setattr(quant_tests, "collect", lambda recipes: dict(update, scores={}))
    with pytest.raises(ValueError, match="previous"):
        client.refresh_quant_tests(after)
    assert client.snapshot() == after


def test_direct_challenge_is_not_lost_to_the_size_of_an_older_study():
    # The older model beat many weak opponents in one study, then lost to a
    # newer one in the only test where both participated.
    base = [recipe(name, base_created="2025-01-01") for name in "abcdef"]
    base.append(recipe("new", base_created="2026-01-01"))
    studies = [
        {
            "task": "coding",
            "scores": dict(zip("abcdef", [6, 5, 4, 3, 2, 1], strict=True)),
        },
        {"task": "coding", "scores": {"new": 30, "c": 20}},
    ]
    catalog = {"recipes": base, "runs": [], "model_tests": studies}
    answer = recommend(catalog, {"gpus": [GPU]})
    assert answer["shortlist"] == ["a", "b", "new"]
    assert answer["pick"] is None
    studies.append({"task": "coding", "scores": {"new": 50, "c": 70}})
    after = recommend(catalog, {"gpus": [GPU]})
    assert after["shortlist"] == ["a", "b", "c"]
    assert (
        next(r for r in after["rows"] if r["id"] == "new")["model_comparison"]["mixed"]
        == 1
    )


def test_low_precision_without_support_cannot_replace_an_untested_slot():
    catalog = {
        "recipes": [recipe(name, base_created="2025-01-01") for name in "abcd"],
        "runs": [],
        "model_tests": [{"task": "coding", "scores": {"a": 98, "b": 95, "c": 90}}],
    }
    catalog["recipes"][-1].update(bits=1, base_created="2026-12-29")
    result = recommend(catalog, {"gpus": [GPU]})
    assert "d" not in result["shortlist"]
    assert not result["pick"]
