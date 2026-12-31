import json
import runpy
import sys
from pathlib import Path

import pytest

from experiments.benchmarks import agent


def test_long_case_reuses_history_and_requires_unseen_ids():
    questions = {
        name: (case["messages"], answer) for name, case, answer in agent.cases(42, True)
    }
    prompt, ids = questions["recall"]
    follow, (north, total) = questions["follow"]
    assert follow[0] == prompt[0]
    assert json.loads(follow[1]["content"]) == ids
    records = [
        line.split()
        for line in prompt[0]["content"].splitlines()
        if line.startswith("# DEPLOY ")
    ]
    assert [int(record[4].split("=")[1]) for record in records] == ids
    retired = [int(record[3].split("=")[1]) for record in records]
    assert (north, total) == (retired[1], sum(retired))


def test_grade_final_answer_and_duplicate_tool_calls():
    assert agent.grade(
        "plan", 'Explanation\n```json\n[28, "E", 23]\n```', {}, [28, "E", 23]
    )
    assert not agent.grade("plan", '[28, "E", 23]\n[29, "D", 26]', {}, [28, "E", 23])
    call = {"name": "read_build", "arguments": '{"build":184}'}
    assert not agent.grade(
        "tool", "", {0: call, 1: call}, ["read_build", {"build": 184}]
    )
    assert not agent.grade("tool", "", {0: call}, ["read_build", {"build": 183}])


def test_stream_counts_reasoning_and_reassembles_tool_arguments(monkeypatch):
    ticks = iter([1.0, 1.5, 1.9, 2.0])
    monkeypatch.setattr(agent.time, "monotonic", lambda: next(ticks))
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"reasoning_content": "abc"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "read_build",
                                    "arguments": '{"build":',
                                }
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "184}"}}]}}]},
        {
            "choices": [{"finish_reason": "tool_calls"}],
            "timings": {"draft_n": 8, "draft_n_accepted": 4},
        },
        {
            "usage": {
                "completion_tokens": 11,
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 85},
            }
        },
    ]
    row = agent.stream(
        [b"data: " + json.dumps(event).encode() for event in events], 0.0
    )
    assert row["ttft_s"] == 1
    assert row["visible_s"] == 1.5
    assert row["max_gap_s"] == 0.5
    assert row["decode_tps"] == 10
    assert row["acceptance"] == 0.5
    assert row["read"] == 15
    assert agent.grade("tool", "", row["calls"], ["read_build", {"build": 184}])


def test_stream_rejects_missing_usage_and_engine_errors():
    with pytest.raises(ValueError, match="Incomplete"):
        agent.stream([b'data: {"choices":[{"delta":{"content":"prefix"}}]}'], 0)
    with pytest.raises(RuntimeError, match="model error"):
        agent.stream([b'data: {"error":{"message":"model error"}}'], 0)


def test_summary_excludes_reused_prompts_from_cold_prefill_and_wall_comparisons():
    row = {
        "prompt": 13125,
        "pass": True,
        "generated": 21,
        "wall_s": 4.0,
        "ttft_s": 2.0,
        "decode_tps": 10.0,
        "cached": 0,
        "prefill_tps": 9000,
        "max_gap_s": 0.1,
        "acceptance": None,
    }
    before = {"recall": row, "follow": {**row, "cached": 13000}}
    after = {
        "recall": {**row, "cached": 12500, "pass": False},
        "follow": before["follow"],
    }
    summary = agent.summarize(
        after, {"cases": before, "summary": agent.summarize(before, None)}
    )
    assert summary["regressions"] == ["recall"]
    assert summary["cold_prefill_tps"] is None
    assert "wall_change_pct" not in summary
    assert summary["decode_change_pct"] == 0

    before["trace"] = row
    base = {"cases": before, "summary": agent.summarize(before, None)}
    assert agent.summarize(before, base)["wall_change_pct"] == 0
    for change in ({"prompt": 13126}, {"cached": 1}, {"cached": None}):
        changed = {**before, "trace": {**row, **change}}
        assert "wall_change_pct" not in agent.summarize(changed, base)


def test_failed_screen_writes_all_cases_and_exits_nonzero(monkeypatch, tmp_path):
    path = tmp_path / "trial.json"
    monkeypatch.setattr(
        sys, "argv", ["agent.py", "--model", "test", "--output", str(path)]
    )
    monkeypatch.setattr(
        agent,
        "run",
        lambda *_: agent.stream(
            [
                b'data: {"choices":[{"delta":{"content":"[]"},"finish_reason":"length"}],"usage":{"completion_tokens":1,"prompt_tokens":100}}'
            ],
            0,
        ),
    )
    with pytest.raises(SystemExit, match="Agent checks failed"):
        agent.main()
    result = json.loads(path.read_text())
    assert len(result["cases"]) == 7
    assert result["summary"]["passed"] == 0


def test_nano_preflight_checks_final_allocation_and_busy_server(monkeypatch):
    health = {
        "status": "ok",
        "engine": "pyroclast",
        "arch": "nemochonk",
        "max_ctx": 262144,
        "vram_experts": 4922,
    }
    stats = {"slots": 1, "active": 0, "queued": 0, "decoding": 0}
    model = {"id": "mistral-nano", "meta": {"n_ctx": 262144}}
    endpoints = {"/health": health, "/v1/models": {"data": [model]}, "/stats": stats}
    monkeypatch.setattr(agent, "get_json", endpoints.__getitem__)
    agent.check_nano("", 4922)
    for obj, key, value in (
        (health, "status", "loading"),
        (health, "vram_experts", 73),
        (health, "max_ctx", 122880),
        (model, "id", "other"),
        (stats, "slots", 2),
        (stats, "active", 1),
        (stats, "queued", 1),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(obj, key, value)
            with pytest.raises(SystemExit, match="Expected"):
                agent.check_nano("", 4922)


@pytest.mark.parametrize("cached", [None, 0, 11012, 11013, 12288, 13125, 13126])
def test_checkpoint_reuse_checked_before_larger_documents(monkeypatch, cached):
    script = Path(agent.__file__).with_name("branch.py")
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setattr(sys, "argv", [str(script), "--long", "--require-checkpoint"])
    monkeypatch.setattr(agent, "grade", lambda *_: True)
    calls = 0

    def reply(*_):
        nonlocal calls
        calls += 1
        prompt = (13125, 56555, 208566)[(calls - 1) // 3]
        n = cached if calls == 2 else (0 if calls % 3 == 1 else prompt - 837)
        return {
            "finish": "stop",
            "text": "",
            "calls": {},
            "prompt": prompt,
            "cached": n,
            "read": None if n is None else prompt - n,
        }

    monkeypatch.setattr(agent, "run", reply)
    if cached in (11013, 12288):
        runpy.run_path(str(script), run_name="__main__")
        assert calls == 9
    else:
        with pytest.raises(SystemExit, match="near-end checkpoint"):
            runpy.run_path(str(script), run_name="__main__")
        assert calls == 2


def test_longer_fast_reply_cannot_mask_a_slowdown_in_the_fixed_mix():
    common = {
        "ttft_s": 1.0,
        "cached": 0,
        "prefill_tps": 1000,
        "max_gap_s": 0.1,
        "acceptance": None,
    }

    def row(count, rate):
        return {
            **common,
            "pass": True,
            "generated": count + 1,
            "decode_tps": rate,
            "wall_s": 1 + count / rate,
        }

    before = {"recall": row(100, 10), "follow": row(100, 100)}
    after = {"recall": row(100, 9), "follow": row(1000, 90)}
    result = agent.summarize(
        after, {"cases": before, "summary": agent.summarize(before, None)}
    )
    assert result["decode_change_pct"] > 0
    assert result["fixed_mix_decode_change_pct"] == pytest.approx(-10)


def test_radeon_metrics_use_seconds_and_microwatts(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="sensor"):
        agent.sensors(tmp_path)
    hwmon = tmp_path / "hwmon" / "hwmon0"
    hwmon.mkdir(parents=True)
    (hwmon / "power1_average").write_text("220000000")
    (tmp_path / "mem_info_vram_used").write_text("7654321")
    ticks = iter([10.0, 10.4])
    monkeypatch.setattr(agent.time, "monotonic", lambda: next(ticks))
    stop = agent.threading.Event()
    stop.set()
    result = agent.monitor(*agent.sensors(tmp_path), stop)
    assert result["gpu_mean_w"] == pytest.approx(220)
    assert result["gpu_joules"] == pytest.approx(88)
    assert result["peak_vram_bytes"] == 7654321


def test_repair_checks_the_returned_function_as_well_as_the_summary():
    lines = ["if a[mid] < x:", "return lo"]
    suffix = "\n" + json.dumps(lines)
    wrong = agent.BROKEN_SEARCH
    fixed = wrong.replace("<=", "<").replace("return mid", "return lo")
    assert not agent.grade("repair", wrong + suffix, {}, lines)
    assert not agent.grade("repair", suffix, {}, lines)
    assert agent.grade("repair", f"```python\n{fixed}\n```{suffix}", {}, lines)
