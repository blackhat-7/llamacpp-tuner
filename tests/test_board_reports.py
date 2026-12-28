import json
import sys
from copy import deepcopy

import pytest

from bench import board_report
from llamacpp_tuner.boards.reports import CASES, submit_report, validate_report
from llamacpp_tuner.boards.storage import database

CATALOG = {"recipes": [{"id": "example", "context": 8192}], "snapshot": "test"}


@pytest.fixture
def raw():
    return {
        "model": "private alias",
        "sampling": {
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1,
            "min_p": 0.005,
            "seed": 42,
            "reasoning_effort": "high",
        },
        "fingerprint": "a" * 64,
        "cases": {
            key: {
                "pass": key != "repair",
                "finish": "stop",
                "prompt": 256,
                "cached": 0,
                "generated": 101,
                "ttft_s": 1.0,
                "visible_s": 2.0,
                "wall_s": 3.0,
                "decode_tps": 50,
                "text": "private",
                "calls": {"location": "private"},
                "timing": {"host": "private"},
                "expected": "private",
            }
            for key in CASES
        },
        "summary": {"private": "private"},
    }


@pytest.fixture
def report(raw):
    return board_report.export(raw, "example", "RX 7900 XTX + RTX 4070", CATALOG)


def test_export_scrubs_private_fields_and_preserves_failures(report):
    assert "private" not in json.dumps(report)
    assert list(report["cases"]) == list(CASES)
    assert report["cases"]["repair"] == {
        "passed": False,
        "first_s": 2,
        "wall_s": 3,
        "tps": 50,
        "context": 256,
        "cached": 0,
        "generated": 101,
    }
    assert board_report.summarize(report)["passed"] == 6


def test_no_decode_rate_for_buffered_call(raw):
    raw["cases"]["tool"].update(decode_tps=None)
    report = board_report.export(raw, "example", "unknown", CATALOG)
    assert report["cases"]["tool"]["tps"] is None
    assert board_report.summarize(report)["timed_cases"] == 6


@pytest.mark.parametrize(
    "field,value",
    [
        ("fingerprint", "abc"),
        ("sampling", {}),
        ("cases", None),
        ("sampling.top_k", 1),
        ("sampling.temperature", 0),
        ("cases.trace.finish", "length"),
        ("cases.tool.visible_s", 4),
        ("cases.follow.ttft_s", 2.5),
        ("cases.plan.decode_tps", 51),
    ],
)
def test_bad_agent_input(raw, field, value):
    group = raw
    *keys, key = field.split(".")
    for name in keys:
        group = group[name]
    group[key] = value
    with pytest.raises(ValueError):
        board_report.export(raw, "example", "unknown", CATALOG)


def test_baseline_requires_matching_test_and_cache(report):
    before = deepcopy(report)
    before["cases"]["repair"].update(passed=True, wall_s=4)
    summary = board_report.summarize(report, before)
    assert summary["regressions"] == ["repair"]
    assert summary["wall_delta_s"] == -1
    before["cases"]["recall"]["cached"] = 123
    summary = board_report.summarize(report, before)
    assert "wall_delta_s" not in summary and "warning" in summary
    before["protocol"] = "b" * 64
    with pytest.raises(ValueError, match="inputs"):
        board_report.summarize(report, before)


@pytest.mark.parametrize(
    "change",
    [
        {"recipe_id": "missing"},
        {"task": "chat"},
        {"agents": True},
        {"agents": 2},
        {"hardware": "user@example.com"},
        {"hardware": "host name"},
        {"temperature": 0},
        {"protocol": "a" * 63},
        {"cases": {}},
        {"extra": "private"},
        {"verified": True},
    ],
)
def test_reject_invalid_submission_before_opening_database(tmp_path, report, change):
    path = tmp_path / "unused"
    with pytest.raises(ValueError):
        submit_report(path, {**report, **change}, CATALOG)
    assert not path.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"text": "private"},
        {"tps": 0},
        {"wall_s": float("inf")},
        {"tps": float("nan")},
        {"wall_s": 0},
        {"first_s": 5},
        {"first_s": None},
        {"passed": 1},
        {"context": 8193},
        {"cached": 257},
        {"generated": -1},
        {"generated": 1024},
    ],
)
def test_reject_invalid_case(report, change):
    report["cases"]["trace"].update(change)
    with pytest.raises(ValueError):
        validate_report(report, CATALOG)


def test_duplicate_submission_and_database_error(tmp_path, report):
    path = tmp_path / "test" / "inbox.db"
    ident = submit_report(path, report, CATALOG)
    assert submit_report(path, dict(reversed(list(report.items()))), CATALOG) == ident
    with database(path) as db:
        assert db.execute("SELECT count(*) FROM pending_runs").fetchone()[0] == 1
        snapshot, body = db.execute(
            "SELECT snapshot, report FROM pending_runs"
        ).fetchone()
        assert snapshot == "test" and json.loads(body) == report
    with pytest.raises(RuntimeError, match="storage"):
        submit_report(tmp_path, report, CATALOG)


def test_command_writes_only_new_report(tmp_path, monkeypatch, raw, capsys):
    source = tmp_path / "raw.json"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "report.json"
    source.write_text(json.dumps(raw))
    baseline.write_text(json.dumps(raw))
    monkeypatch.setattr(board_report, "load_catalog", lambda: CATALOG)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "board_report",
            str(source),
            "--recipe",
            "example",
            "--output",
            str(output),
            "--baseline",
            str(baseline),
        ],
    )
    board_report.main()
    local = capsys.readouterr().out
    assert "wall_delta_s" in local and "private" not in local
    content = output.read_text()
    assert "private" not in content
    assert json.loads(content)["hardware"] == "unknown"
    with pytest.raises(SystemExit):
        board_report.main()
    assert output.read_text() == content
