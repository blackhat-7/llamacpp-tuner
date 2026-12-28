"""Small, synthetic catalogs keep ranking tests independent of published results."""

import json
from copy import deepcopy

import pytest

from llamacpp_tuner.boards.ranking import recommend

GPU = {"name": "AMD Radeon RX 7900 XTX", "vram": 24}
HELPER = {"name": "NVIDIA GeForce RTX 4070", "vram": 12}
QUERY = {"gpus": [GPU], "ram": 96, "context": 204800, "agents": 2, "min_tps": 60}


def recipe(name="a", **kwargs):
    return {
        "id": name,
        "model": name,
        "quant": "Q4",
        "method": "Mixed",
        "family": "test",
        "engine": "llama.cpp",
        "backend": "Auto",
        "placement": "auto",
        "kv": "F16",
        "context": 262144,
        "size_gib": 12,
        "kv_bytes_per_token": 16384,
        "overhead_gib": 1,
        "tags": ["code", "tools", "chat"],
        "sha256": [name],
        "bits": 4,
        **kwargs,
    }


def runs(name, n=2, **kwargs):
    return [
        {
            "id": f"{name}-{i}",
            "recipe_id": name,
            "machine": f"host{i}",
            "task": "coding",
            "context": 204800,
            "agents": 2,
            "protocol": "code-1",
            "hardware": "RX 7900 XTX",
            "tps": 90,
            "wall_s": 360,
            "first_s": 0.7,
            "temperature": 1,
            "sampler": "sampled",
            "exact": True,
            "complete": True,
            "capped": False,
            "evidence": "verified",
            "peaks_gib": [21],
            "queue_s": 2,
            "placement": "gpu",
            "cases": {"task-a/1": True, "task-b/1": False},
            "total": 2,
            "passed": 1,
            **kwargs,
        }
        for i in range(n)
    ]


def rank(*recipes, records=(), **kwargs):
    return recommend(
        {"recipes": list(recipes), "runs": list(records)}, {**QUERY, **kwargs}
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"gpus": ["rtx"]},
        {"gpus": [{"name": "card", "vram": True}]},
        {"gpus": None},
        {"agents": 1.5},
        {"context": 0},
        {"min_tps": float("nan")},
        {"max_queue_s": -1},
        {"ram": float("inf")},
        {"current": "missing"},
        {"tags": [2]},
        {"task": []},
        {"foo": "bar"},
    ],
)
def test_invalid_request(bad):
    with pytest.raises(ValueError):
        rank(recipe(), **bad)


def test_browse_never_makes_a_personal_claim_or_changes_input():
    catalog = {"recipes": [recipe()], "runs": runs("a")}
    old = deepcopy(catalog)
    answer = recommend(catalog, {})
    assert answer["verdict"] == "browse" and answer["pick"] is None
    assert answer["rows"][0]["fit"] == "unknown"
    assert answer["rows"][0]["tps"] is None
    assert catalog == old
    json.dumps(answer, allow_nan=False)


def test_context_load_and_typed_capabilities():
    valid = recipe("a")
    other = recipe("b", tags=["long", "tools"])
    row, excluded = rank(other, valid, tags=["code"])["rows"]
    assert row["id"] == "a"
    assert row["kv_gib"] == (204800 + 4096) * 2 * 16384 / 2**30 == 6.375
    assert row["headroom_gib"] == 4.625
    assert row["fit"] == "likely" and not row["eligible"]
    assert excluded["fit"] == "excluded"
    assert rank(valid, agents=4)["rows"][0]["placement"] == "offload"
    assert rank(valid, context=262145)["rows"][0]["fit"] == "excluded"
    assert rank(valid, task="documents")["rows"][0]["id"] == "a"
    assert rank(valid, other, task="documents")["rows"][0]["id"] == "b"


def test_device_assignment_respects_order_and_separate_bank_limits():
    split = recipe(
        placement="split", gpu_gib=[10, 13], devices=["RX 7900 XTX", "RTX 4070"]
    )
    row = rank(split, gpus=[HELPER, GPU])["rows"][0]
    assert row["fit"] == "excluded" and row["headroom_gib"] == -1
    assert row["per_device"][0]["headroom_gib"] == 7.625
    assert rank(split)["rows"][0]["fit"] == "excluded"
    assert rank(recipe(placement="gpu", backend="CUDA"))["rows"][0]["fit"] == "excluded"


def test_shared_memory_and_cpu_offload_do_not_double_count_capacity():
    full = recipe()
    assert (
        rank(full, gpus=[{"name": "Apple M4 Pro", "vram": 20}], ram=16)["rows"][0][
            "fit"
        ]
        == "excluded"
    )
    assert rank(full, gpus=[], ram=64)["rows"][0]["placement"] == "cpu"
    assert rank(full, gpus=[HELPER], ram=6)["rows"][0]["fit"] == "excluded"
    assert rank(full, gpus=[HELPER], ram=96)["rows"][0]["fit"] == "unknown"


def test_unconfirmed_cache_or_placement_does_not_certify_fit():
    for option in [
        recipe(kv_bytes_per_token=None),
        recipe(placement="split"),
        recipe(placement="offload"),
    ]:
        result = rank(option)
        assert result["rows"][0]["fit"] == "unknown" and not result["pick"]
    assert rank(recipe(pruned=True))["rows"][0]["fit"] == "excluded"


@pytest.mark.parametrize(
    "change",
    [
        {"evidence": "reported"},
        {"evidence": "submitted"},
        {"temperature": 0},
        {"sampler": "greedy"},
        {"sampler": None},
        {"exact": False},
        {"capped": True},
        {"context": 2048},
        {"agents": 1},
        {"complete": False},
        {"passed": 2},
        {"machine": "same-host"},
        {"peaks_gib": None},
        {"hardware": "RX 7900 XT"},
    ],
)
def test_no_promotion_without_matched_and_reproduced_evidence(change):
    result = rank(recipe(), records=runs("a", **change))
    row = result["rows"][0]
    assert not row["eligible"] and row["tps"] is None
    assert result["verdict"] == "try" and "No verified winner" in result["reason"]


def test_unmatched_protocol_and_hardware_do_not_make_two_reproductions():
    records = runs("a")
    records[1]["protocol"] = "different-grader"
    assert not rank(recipe(), records=records)["rows"][0]["eligible"]


def test_aggregate_counts_failures_and_honors_slowest_stream_and_queue():
    records = runs("a")
    records[1]["tps"] = 32.5
    answer = rank(recipe(), records=records)
    row = answer["rows"][0]
    assert not row["eligible"] and answer["pick"] is None
    assert row["observed_min_tps"] == 32.5 and row["quality"] == 0.5
    assert row["tasks_per_hour"] == 10
    assert not rank(recipe(), records=records, min_tps=30, max_queue_s=1)["pick"]
    assert rank(recipe(), records=records, min_tps=30, max_queue_s=2)["rows"][0][
        "eligible"
    ]


def test_the_same_machine_cannot_outvote_independent_hosts():
    records = runs("a", n=3)
    records += [{**records[0], "wall_s": 1, "id": f"other{i}"} for i in range(10)]
    row = rank(recipe(), records=records)["rows"][0]
    assert row["tasks_per_hour"] == 10 and row["machines"] == 3


def test_every_matching_protocol_must_meet_limits_without_mixing_scores():
    primary = runs("a", 6) + runs("b", 6, wall_s=200)
    cold = runs(
        "b", 2, protocol="cold", tps=32.5, queue_s=21, wall_s=120, peaks_gib=[23.9]
    )
    for r in cold:
        r["id"] += "-cold"
    result = rank(
        recipe(), recipe("b"), current="a", records=primary + cold, max_queue_s=20
    )
    assert result["verdict"] == "keep"
    row = next(r for r in result["rows"] if r["id"] == "b")
    assert row["fit"] == "excluded" and row["observed_min_tps"] == 32.5
    assert row["tasks_per_hour"] == 18 and row["machines"] == 6
    assert row["queue_s"] == 21 and row["headroom_gib"] == 0.1
    assert row["per_device"][0]["required_gib"] == 23.9
    assert cold[0]["id"] in row["run_ids"]
    # A single trusted failed observation can rule a setup out. It cannot verify one.
    result = rank(recipe(), recipe("b"), current="a", records=primary + cold[:1])
    assert result["verdict"] == "keep" and not result["rows"][1]["eligible"]
    # Relaxing the limits cannot create missing task pairs.
    result = rank(
        recipe(), recipe("b"), current="a", records=primary + cold, min_tps=30
    )
    assert all(r["eligible"] for r in result["rows"])
    assert result["verdict"] == "keep"
    for r in cold:
        r["evidence"] = "submitted"
    result = rank(
        recipe(), recipe("b"), current="a", records=primary + cold, max_queue_s=20
    )
    assert result["verdict"] == "switch"


def test_measured_peaks_follow_each_gpu_across_input_orders():
    split = recipe(
        placement="split", gpu_gib=[10, 7], devices=["RX 7900 XTX", "RTX 4070"]
    )
    records = runs(
        "a", placement="split", hardware="RX 7900 XTX + RTX 4070", peaks_gib=[22, 10]
    )
    for cards in ([GPU, HELPER], [HELPER, GPU]):
        row = rank(split, gpus=cards, records=records)["rows"][0]
        assert row["eligible"]
        assert [d["headroom_gib"] for d in row["per_device"]] == [2, 2]
    records[1]["peaks_gib"] = [22, 13]
    row = rank(split, gpus=[HELPER, GPU], records=records)["rows"][0]
    assert row["fit"] == "excluded" and row["headroom_gib"] == -1


def test_unified_peak_is_limited_by_both_available_ram_and_the_gpu_budget():
    apple = {"name": "Apple M4", "vram": 32}
    records = runs("a", placement="unified", hardware="Apple M4", peaks_gib=[21])
    row = rank(recipe(), gpus=[apple], ram=20, records=records)["rows"][0]
    assert row["fit"] == "excluded" and row["headroom_gib"] == -1


def test_coding_switch_requires_more_successful_work_per_hour():
    slower = runs(
        "b", 6, wall_s=36000, cases={"task-a/1": True, "task-b/1": True}, passed=2
    )
    result = rank(recipe(), recipe("b"), current="a", records=runs("a", 6) + slower)
    assert result["pick"] == "a" and result["verdict"] == "keep"


def test_paired_switch_requires_consistent_gain_and_preserved_quality():
    a, b = recipe("a"), recipe("b")
    records = runs("a", 6) + runs("b", 6, wall_s=200)
    assert rank(a, b, records=records, current="a")["verdict"] == "switch"
    # An identical aggregate pass rate can hide a regression on a specific task.
    records[-1]["cases"] = {"task-a/1": False, "task-b/1": True}
    assert rank(a, b, records=records, current="a")["verdict"] == "keep"
    assert rank(a, b, records=records[:-1], current="a")["verdict"] == "keep"
    tied = runs("a", 6) + runs("b", 6)
    assert rank(a, b, records=tied, current="b")["pick"] == "b"


def test_speed_alone_cannot_replace_the_installed_quant():
    records = runs("a", 6) + runs("b", 6, wall_s=200)
    a = recipe("a")
    b = recipe("b", model="a", quant="Q3")
    assert rank(a, b, records=records, current="a")["verdict"] == "keep"
    b.update(sha256=["a"], quant="Q4", engine="alternative")
    result = rank(a, b, records=records, current="a")
    assert result["tuning_candidate"] == "b" and result["verdict"] == "switch"


def test_same_file_experiment_can_be_tested_without_claiming_fit_or_quality():
    a = recipe()
    b = recipe("b", model="a", sha256=["a"], engine="alternative", experimental=True)
    result = rank(a, b, current="a")
    assert result["tuning_candidate"] == "b" and result["pick"] is None
    assert result["verdict"] == "try" and result["shortlist"] == ["a"]
    assert result["rows"][1]["fit"] == "unknown"
    assert rank(a, dict(b, kv="Q4"), current="a")["tuning_candidate"] is None
    assert rank(a, dict(b, pruned=True), current="a")["tuning_candidate"] is None
    assert (
        rank(dict(a, kv=None), dict(b, kv=None), current="a")["tuning_candidate"]
        is None
    )


def test_inference_uses_only_repeated_overlapping_controls():
    options = [recipe(c) for c in "abcd"]
    records = runs("a", hardware="RX 7900 XT", tps=40)
    for c in "bcd":
        records += runs(c, hardware="RX 7900 XT", tps=50)
        records += runs(c, tps=100)

    def first():
        return next(
            r for r in rank(*options, records=records)["rows"] if r["id"] == "a"
        )

    row = first()
    assert row["evidence"] == "estimated" and not row["eligible"]
    assert row["tps"] == [80, 80] and row["estimate"]["controls"] == 3
    assert row["estimate"]["median_error"] == 0
    options[-1]["bits"] = 3
    assert first()["tps"] is None
    options[-1]["bits"] = 4
    records[-1]["placement"] = "offload"
    assert first()["tps"] is None


def test_transfer_ratios_give_each_machine_one_vote():
    options = [recipe(c) for c in "abcd"]
    records = runs("a", hardware="RX 7900 XT", tps=40)
    for c in "bcd":
        records += runs(c, hardware="RX 7900 XT", tps=50)
        records += runs(c, n=3, tps=100)
    for i in range(10):
        records.append(dict(records[-1], id=f"repeat-{i}", tps=900))
    rows = rank(*options, records=records)["rows"]
    assert next(r for r in rows if r["id"] == "a")["tps"] == [80, 80]


def test_trial_order_preserves_capabilities_and_thins_duplicates():
    q3 = recipe("a", model="Larger", bits=3, params_b=32)
    q4 = recipe("b", model="Larger", bits=4, params_b=32)
    coder = recipe("c", focus="coding", params_b=12)
    chat = recipe("d", tags=["chat"], focus="chat")
    options = [q3, q4, coder, chat]
    answer = rank(*options)
    assert answer["shortlist"] == ["c", "b"] and answer["pick"] is None
    assert answer["rows"][-1]["id"] == "d" and answer["rows"][-1]["fit"] == "excluded"
    assert "tools" in answer["rows"][-1]["reasons"][0]
    assert answer["verdict"] == "try" and "No verified winner" in answer["reason"]
    assert all(
        "Trial order" in " ".join(row["reasons"])
        for row in answer["rows"]
        if row["fit"] == "likely"
    )
    chat_answer = rank(*options, task="chat")
    assert chat_answer["shortlist"][0] == "d" and chat_answer["pick"] is None
    only_q3 = rank(q3, dict(q4, size_gib=22))
    assert only_q3["shortlist"] == ["a"] and only_q3["pick"] is None


def test_tight_budget_without_runtime_buffers_is_not_confirmed():
    row = rank(recipe(overhead_gib=None, size_gib=16))["rows"][0]
    assert row["fit"] == "unknown" and "10%" in " ".join(row["reasons"])
    assert rank(recipe(size_gib=16))["rows"][0]["fit"] == "likely"


def test_bandwidth_is_optional_and_cannot_create_evidence():
    candidate = recipe(bandwidth_model=True)
    result = rank(candidate, agents=1, bandwidth_gbs=512)
    row = result["rows"][0]
    scenario = row["bandwidth_scenario"]
    assert scenario["read_gib"] == 15.125
    assert scenario["tok_s"] == pytest.approx(512e9 / (15.125 * 2**30))
    assert scenario["min_gbs"] == pytest.approx(60 * 15.125 * 2**30 / 1e9)
    assert row["tps"] is None and row["quality"] is None and not row["eligible"]
    assert rank(candidate, agents=1)["rows"][0]["bandwidth_scenario"]["tok_s"] is None
    for item in (
        recipe(),
        dict(candidate, draft_gib=1),
        dict(candidate, kv_bytes_per_token=None),
    ):
        assert (
            rank(item, agents=1, bandwidth_gbs=512)["rows"][0]["bandwidth_scenario"]
            is None
        )
    assert rank(candidate, bandwidth_gbs=512)["rows"][0]["bandwidth_scenario"] is None
    assert (
        rank(candidate, agents=1, bandwidth_gbs=512, gpus=[GPU, HELPER])["rows"][0][
            "bandwidth_scenario"
        ]
        is None
    )
    with pytest.raises(ValueError):
        rank(candidate, bandwidth_gbs=-1)


def test_first_visible_wait_is_required_on_chat_board():
    records = runs("a", task="chat", first_s=None)
    assert not rank(recipe(), task="chat", records=records)["rows"][0]["eligible"]
    a, b = recipe("a"), recipe("b")
    records = runs("a", 6, task="chat") + runs(
        "b", 6, task="chat", first_s=0.1, wall_s=300
    )
    assert rank(a, b, task="chat", records=records, current="a")["verdict"] == "switch"


def test_unknown_target_chain_and_wrong_mode_do_not_rank():
    assert not rank(recipe(), records=runs("a", active_top_k=1))["rows"][0]["eligible"]
    assert not rank(recipe(), records=runs("a", placement="offload"))["rows"][0][
        "eligible"
    ]
    assert not rank(recipe(), records=runs("a", peaks_gib=[26]))["rows"][0]["eligible"]


def test_experimental_or_single_slot_stays_distinct_from_portable_trials():
    assert rank(recipe(experimental=True))["pick"] is None
    assert rank(recipe(max_active=1))["pick"] is None
    single = rank(recipe(max_active=1), agents=1)
    assert single["shortlist"] == ["a"] and single["pick"] is None


def test_memory_constraints_are_exact_at_the_context_boundary():
    fits = rank(recipe(), context=258048)
    assert fits["window"] == 262144
    row = fits["rows"][0]
    assert row["kv_gib"] == 8 and row["headroom_gib"] == 3
    over = rank(recipe(), context=258049)
    assert over["rows"][0]["fit"] == "excluded" and not over["shortlist"]
    assert over["suggested_context"] == 258048
    assert rank(recipe(), context=258049, reply_tokens=4095)["shortlist"] == ["a"]


def test_limit_changes_measured_match_and_keeps_unknown_as_trial():
    a, b = recipe(), recipe("b")
    measured = runs("a", n=2, tps=61)
    optimistic = rank(a, b, records=measured, min_tps=60)
    assert optimistic["verdict"] == "match" and optimistic["pick"] == "a"
    assert optimistic["rows"][0]["target"] == "met"
    strict = rank(a, b, records=measured, min_tps=62)
    assert strict["pick"] is None and strict["shortlist"] == ["b"]
    assert {r["id"]: r["target"] for r in strict["rows"]} == {
        "a": "missed",
        "b": "unknown",
    }
    missed = rank(a, records=measured, max_queue_s=1)
    assert missed["verdict"] == "insufficient" and "queue" in missed["reason"]


def test_even_replicated_incomparable_builds_cannot_win_by_size_or_grade():
    a, b = recipe(), recipe("b", params_b=1000)
    records = runs("a", n=6) + runs("b", n=6, protocol="other-grader", wall_s=10)
    ambiguous = rank(a, b, records=records)
    assert ambiguous["verdict"] == "try" and ambiguous["pick"] is None
    paired = rank(a, b, records=runs("a", n=6) + runs("b", n=6, wall_s=200))
    assert paired["pick"] == "b" and paired["verdict"] == "match"


def test_estimate_changes_experiments_only():
    options = [recipe(c) for c in "abcd"]
    records = runs("a", hardware="RX 7900 XT", tps=40)
    for c, t in zip("bcd", (80, 100, 120), strict=True):
        records += runs(c, hardware="RX 7900 XT", tps=50)
        records += runs(c, tps=t)
    for minimum, hint in [(60, "above"), (70, "overlap"), (100, "below")]:
        result = rank(*options, records=records, min_tps=minimum)
        item = next(r for r in result["rows"] if r["id"] == "a")
        assert item["target"] == "unknown" and item["speed_hint"] == hint
        assert item["tps"] == [64, 96] and not item["eligible"]
        assert result["pick"] != "a"
        if hint == "below":
            assert "a" not in result["shortlist"]


@pytest.mark.parametrize("gpus", [[GPU], [{"name": "Apple M4", "vram": 24}], []])
def test_traffic_scenario_is_never_a_speed_guarantee(gpus):
    default = {"agents": 1, "bandwidth_gbs": 512, "ram": 24, "gpus": gpus}
    big = recipe(bandwidth_model=True)
    small = recipe("b", bandwidth_model=True, size_gib=3)
    result = rank(big, small, **default)
    assert result["shortlist"] == ["b"] and not result["pick"]
    by_id = {r["id"]: r for r in result["rows"]}
    assert by_id["a"]["speed_hint"] == "below" and by_id["b"]["speed_hint"] == "above"
    assert all(r["target"] == "unknown" and r["tps"] is None for r in result["rows"])
    assert rank(big, small, **default, min_tps=1000)["shortlist"] == []
    # Mixture weights cannot be assumed fully read each step. KV-only pressure is useful.
    moe = rank(recipe(), **default, min_tps=1000)
    assert moe["rows"][0]["traffic"]["gbs"] == pytest.approx(
        204800 * 16384 * 1000 / 1e9
    )
    assert moe["rows"][0]["speed_hint"] == "below" and not moe["shortlist"]
    assert not rank(recipe(), **default)["pick"]


def test_repetition_requires_the_same_cases_on_independent_machines():
    records = runs("a")
    records[1]["cases"] = {"other/1": True, "other/2": False}
    result = rank(recipe(), records=records)
    assert result["pick"] is None
    assert result["rows"][0]["quality"] is None
    assert result["rows"][0]["target"] == "unknown"


def test_failed_tasks_do_not_become_a_memory_shortage():
    records = runs("a", passed=0, cases={"a": False, "b": False})
    result = rank(recipe(), records=records)
    assert not result["pick"] and "memory" not in result["reason"]
    assert "successful" in result["rows"][0]["reasons"][0]
