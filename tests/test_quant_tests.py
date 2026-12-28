"""Synthetic public scorecards. Never contact the Hub in tests."""

import json
from unittest.mock import MagicMock

import pytest

from llamacpp_tuner.boards import quant_tests

REV = "b" * 40
RECIPE = {
    "id": "example",
    "repo": "studio/model-GGUF",
    "quant": "Q4_K_M",
    "method": "GGUF",
    "engine": "llama.cpp",
}
ROW = {
    "org": "studio",
    "repo": "studio/model-GGUF",
    "quant": "Q4_K_M",
    "engine": "llama.cpp",
    "harness": "Pi",
    "reasoning_effort": "high",
    "effort_top": "xhigh",
    "tb21_status": "done",
    "tb21_graded_tasks": 88,
    "tb21_scored": 88,
    "tb21_total": 88,
    "tb21_unscored_tasks": 0,
    "tb21_infra_errors": 0,
    "tb21_agent_timeouts": 3,
    "tb21_score": 60,
    "tb21_ci_low": 51,
    "tb21_ci_high": 69,
}


@pytest.fixture
def connection(monkeypatch):
    create = MagicMock()
    monkeypatch.setattr(quant_tests, "HTTPSConnection", create)
    response = create.return_value.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.getheader.return_value = REV
    return create, response


def test_pinned_open_source_subset_ignores_timeout_count_and_private_details(
    connection,
):
    create, response = connection
    report_row = {**ROW, "tb21_runs": ["private"], "url": "https://attacker.invalid/"}
    response.read.return_value = json.dumps({"rows": [report_row]}).encode()
    data = quant_tests.collect([RECIPE])
    assert data == {
        "revision": REV,
        "source": f"https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/raw/{REV}/tb21.json",
        "scores": {
            "example": {
                "score": 60,
                "low": 51,
                "high": 69,
                "effort": "high",
                "provisional": True,
            }
        },
    }
    create.assert_called_once_with("huggingface.co", timeout=15)
    create.return_value.request.assert_called_once_with(
        "GET", "/spaces/OpenEvals/local-llm-leaderboard/raw/main/tb21.json"
    )
    assert response.read.call_args.args == (2**20 + 1,)
    create.return_value.close.assert_called_once()
    quant_tests.collect([RECIPE], REV)
    assert REV in create.return_value.request.call_args.args[1]


@pytest.mark.parametrize(
    "override",
    [
        {"repo": "studio/other-GGUF"},
        {"repo": "other/model-GGUF"},
        {"org": "other"},
        {"engine": "vLLM"},
        {"harness": "Other"},
        {"quant": "UD-Q4_K_M"},
        {"quant": "q4_k_m"},
        {"tb21_status": "running"},
        {"tb21_graded_tasks": 87},
        {"tb21_scored": 87},
        {"tb21_unscored_tasks": 1},
        {"tb21_total": 89},
        {"tb21_infra_errors": 1},
        {"reasoning_effort": "unspecified"},
    ],
)
def test_mismatched_identity_or_missing_coverage(override):
    assert not quant_tests._select([{**ROW, **override}], [RECIPE])


def test_gsq_rco_prefix_requires_both_method_and_exact_repository():
    repo = "studio/model-GSQ-RCO-GGUF"
    gsq = dict(RECIPE, repo=repo, method="GSQ-RCO")
    badge = dict(ROW, repo=repo, quant="GSQ-RCO Q4_K_M")
    assert list(quant_tests._select([badge], [gsq])) == ["example"]
    assert not quant_tests._select([badge], [dict(gsq, method="GGUF")])
    assert not quant_tests._select(
        [dict(badge, repo=RECIPE["repo"])], [dict(RECIPE, method="GSQ-RCO")]
    )
    assert not quant_tests._select([badge, dict(ROW, repo=repo, tb21_score=55)], [gsq])


def test_same_quant_conflicts_and_competing_builds_are_rejected():
    assert not quant_tests._select([ROW, dict(ROW, tb21_score=59)], [RECIPE])
    assert not quant_tests._select([ROW], [RECIPE, dict(RECIPE, id="duplicate")])
    assert not quant_tests._select([ROW], [dict(RECIPE, engine="Strata")])
    assert list(quant_tests._select([ROW, ROW], [RECIPE])) == ["example"]


def test_use_highest_completed_effort_even_when_it_scored_lower():
    high = dict(ROW, reasoning_effort="xhigh", tb21_score=53)
    for rows in ([high, ROW], [ROW, high]):
        score = quant_tests._select(rows, [RECIPE])["example"]
        assert (
            score["score"] == 53
            and score["effort"] == "xhigh"
            and not score["provisional"]
        )
    assert quant_tests._select([ROW, dict(high, tb21_graded_tasks=87)], [RECIPE])[
        "example"
    ]["provisional"]


@pytest.mark.parametrize(
    "broken",
    [
        {"score": True},
        {"score": float("nan")},
        {"score": float("inf")},
        {"low": 61},
        {"high": 59},
        {"high": 101},
        {"provisional": "yes"},
        {"effort": "invalid"},
        {"extra": "unexpected"},
    ],
)
def test_score_validation_rejects_malformed_intervals_and_extra_fields(
    connection, broken
):
    _, response = connection
    response.read.return_value = json.dumps({"rows": [ROW]}).encode()
    data = quant_tests.collect([RECIPE], REV)
    data["scores"]["example"].update(broken)
    with pytest.raises(ValueError, match="score"):
        quant_tests.validate(data, [RECIPE])


def test_source_must_be_the_exact_pin_and_recipe_must_be_present(connection):
    _, response = connection
    response.read.return_value = json.dumps({"rows": [ROW]}).encode()
    data = quant_tests.collect([RECIPE], REV)
    for bad in (
        dict(data, revision="main"),
        dict(data, source="https://example.net/tb21.json"),
        dict(data, endpoint="private"),
    ):
        with pytest.raises(ValueError):
            quant_tests.validate(bad, [RECIPE])
    with pytest.raises(ValueError, match="build"):
        quant_tests.validate(data, [])


def test_bounded_fetch_must_be_a_pinned_commit_with_the_expected_json(connection):
    create, response = connection
    with pytest.raises(ValueError):
        quant_tests.collect([RECIPE], "main")
    create.assert_not_called()
    response.status = 302
    with pytest.raises(RuntimeError, match="302"):
        quant_tests.collect([RECIPE])
    response.status = 200
    with pytest.raises(ValueError, match="revision"):
        quant_tests.collect([RECIPE], "a" * 40)
    for body in (b"x" * (2**20 + 1), b"{}", b"not JSON", b"[]"):
        response.read.return_value = body
        with pytest.raises(ValueError):
            quant_tests.collect([RECIPE], REV)
    response.read.side_effect = TimeoutError()
    with pytest.raises(RuntimeError):
        quant_tests.collect([RECIPE])
