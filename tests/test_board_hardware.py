"""Regression cases for device selection and single-host safety evidence."""

import pytest
from test_board_ranking import GPU, HELPER, rank, recipe, runs

APPLE = {"name": "Apple M4 Pro", "vram": 32}


@pytest.mark.parametrize(
    ("backend", "cards"),
    [
        ("CUDA", []),
        ("CUDA", [APPLE]),
        ("Metal", [GPU]),
        ("HIP", [HELPER]),
        ("ROCm", [APPLE]),
    ],
)
def test_auto_placement_respects_required_backend(backend, cards):
    result = rank(recipe(backend=backend), gpus=cards)
    assert result["rows"][0]["fit"] == "excluded"
    assert not result["pick"]


def test_explicit_device_does_not_override_backend_or_missing_hardware():
    bad = recipe(backend="CUDA", devices=["RX 7900 XTX"])
    assert rank(bad)["rows"][0]["fit"] == "excluded"
    assert rank(recipe(placement="unified"), gpus=[])["rows"][0]["fit"] == "excluded"
    assert rank(recipe(placement="gpu"), gpus=[])["rows"][0]["fit"] == "excluded"


def test_cpu_only_is_a_memory_check_without_processor_identity():
    records = runs("a", hardware="Ryzen", placement="cpu")
    row = rank(recipe(), records=records, gpus=[])["rows"][0]
    assert row["placement"] == "cpu" and row["fit"] == "likely"
    assert not row["eligible"] and row["quality"] is None
    assert "CPU" in " ".join(row["reasons"])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"tps": 32.5}, "32.5"),
        ({"peaks_gib": [26]}, "peak"),
        ({"queue_s": 21}, "queue"),
        ({"passed": 0, "cases": {"task-a/1": False, "task-b/1": False}}, "successful"),
    ],
)
def test_single_strict_run_can_rule_out_but_never_verify(change, reason):
    records = runs("a", 1, **change)
    result = rank(recipe(), records=records, max_queue_s=20)
    row = result["rows"][0]
    assert row["fit"] == "excluded" and not result["pick"]
    assert reason in " ".join(row["reasons"]).lower()
    assert row["evidence"] != "verified" and not row["eligible"]
    assert row["quality"] is None and row["tps"] is None
    for record in records:
        record["evidence"] = "submitted"
    other = rank(recipe(), records=records, max_queue_s=20)["rows"][0]
    assert other["fit"] == "likely" and not other["eligible"]


def test_first_observed_peak_limits_room_without_granting_a_win():
    result = rank(recipe(), records=runs("a", 1, peaks_gib=[23.5]))
    row = result["rows"][0]
    assert row["headroom_gib"] == 0.5
    assert not row["eligible"] and row["tps"] is None


@pytest.mark.parametrize("cards", [[GPU, HELPER], [HELPER, GPU]])
def test_unused_card_cannot_erase_an_active_devices_evidence(cards):
    records = runs("a", peaks_gib=[23.5])
    row = rank(recipe(), gpus=cards, records=records)["rows"][0]
    assert row["eligible"] and row["headroom_gib"] == 0.5
    assert len(row["per_device"]) == 1
    assert row["per_device"][0]["name"] == GPU["name"]
    wrong = rank(recipe(), gpus=cards, records=runs("a", hardware="RTX 4070"))["rows"][
        0
    ]
    assert not wrong["eligible"]


def test_selected_device_controls_both_memory_and_measurement():
    nvidia = {"name": "RTX 4090", "vram": 24}
    amd = {"name": "RX 7900 XTX", "vram": 32}
    records = runs("a", hardware="NVIDIA GeForce RTX 4090", peaks_gib=[25])
    for candidate in (recipe(backend="CUDA"), recipe(devices=["RTX 4090"])):
        row = rank(candidate, gpus=[amd, nvidia], records=records)["rows"][0]
        assert row["fit"] == "excluded" and row["headroom_gib"] == -1


def test_single_observation_checks_unified_and_offloaded_peaks():
    unified = runs("a", 1, placement="unified", hardware="Apple M4 Pro", peaks_gib=[21])
    row = rank(recipe(), gpus=[APPLE], ram=20, records=unified)["rows"][0]
    assert row["fit"] == "excluded" and row["headroom_gib"] == -1
    offload = recipe(placement="offload", gpu_gib=[5], ram_gib=20, devices=["RTX 4070"])
    records = runs("a", 1, placement="offload", hardware="RTX 4070", peaks_gib=[13])
    row = rank(offload, gpus=[GPU, HELPER], ram=32, records=records)["rows"][0]
    assert row["fit"] == "excluded" and row["headroom_gib"] == -1
    assert row["per_device"][-1]["name"] == "RAM"


def test_apple_uses_one_shared_budget_regardless_of_vendor_prefix():
    cards = [{"name": "M4 Pro", "vram": 32}]
    row = rank(recipe(), gpus=cards, ram=16)["rows"][0]
    assert row["placement"] == "unified" and row["fit"] == "excluded"


def test_offload_cannot_use_an_incompatible_extra_card_to_avoid_ram_budget():
    result = rank(recipe(backend="CUDA"), gpus=[GPU, HELPER], ram=2)
    assert result["rows"][0]["fit"] == "excluded"


def test_no_fake_extra_capacity_between_same_named_cards():
    low = {"name": "RTX 4060 Ti", "vram": 8}
    high = {"name": "RTX 4060 Ti", "vram": 16}
    split = recipe(placement="split", gpu_gib=[1, 10])
    row = rank(
        split,
        gpus=[low, high],
        records=runs(
            "a",
            placement="split",
            hardware="RTX 4060 Ti + RTX 4060 Ti",
            peaks_gib=[10, 10],
        ),
    )["rows"][0]
    assert row["fit"] == "excluded"
