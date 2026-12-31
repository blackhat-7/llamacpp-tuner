import json
import sys
from unittest.mock import patch

import pytest

from bench import board_load


def test_second_request_stays_distinct_from_first():
    starts = []

    class Response:
        def __init__(self, seed):
            self.seed = seed

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
            yield b'data:{"choices":[{"delta":{"reasoning_content":"working"}}]}\n'
            yield b'data:{"choices":[{"delta":{"content":"[]"},"finish_reason":"stop"}],"usage":{"prompt_tokens":200000,"completion_tokens":10}}\n'

    def request(req, timeout):
        body = json.loads(req.data)
        assert body["stream"] and body["temperature"] == 1
        assert "max_tokens" not in body
        starts.append(body["seed"])
        return Response(body["seed"])

    with patch("urllib.request.urlopen", request):
        result = board_load.measure("http://127.0.0.1", "test", 71, 10000)
    assert starts == [71, 72]
    assert [row["case"] for row in result["rows"]] == ["trace", "repair"]
    assert not any(row["passed"] for row in result["rows"])
    assert result["correct_per_hour"] == 0
    assert all(row["prompt"] == 200000 for row in result["rows"])
    assert "working" not in json.dumps(result)


@pytest.mark.parametrize(
    ("rate", "read", "arrival", "error"),
    [
        (None, 209000, 1, "60 tokens/s"),
        (32.5, 209000, 1, "60 tokens/s"),
        (60.0, 199999, 1, "fresh tokens"),
        (60.0, 209000, 11, "missed"),
        (60.0, 200000, 1, None),
    ],
)
def test_long_load_checks_both_streams_and_allows_queueing(
    monkeypatch, capsys, rate, read, arrival, error
):
    def trial(url, model, index, seed, size, ready):
        assert size == 922000
        ready.set()
        return {
            "start": arrival if index else 0,
            "end": 10 + 10 * index,
            "ttft_s": 12 - arrival if index else 0.5,
            "prompt": 209000,
            "read": read if index else 209000,
            "passed": True,
            "decode_tps": rate if index else 125.0,
        }

    monkeypatch.setattr(board_load, "trial", trial)
    monkeypatch.setattr(sys, "argv", ["board_load", "--model", "test", "--long"])
    if error is None:
        board_load.main()
    else:
        with pytest.raises(SystemExit, match=error):
            board_load.main()
    result = json.loads(capsys.readouterr().out)
    assert result["overlapped_requests"] == (arrival < 10)
    assert not result["overlapped_streams"]
    assert result["slowest_tps"] == rate
    assert result["correct_per_hour"] == 360
