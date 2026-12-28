import json
from unittest.mock import patch

from bench.board_load import measure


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
            yield b'data: {"choices":[{"delta":{"reasoning_content":"working"}}]}\n'
            yield b'data: {"choices":[{"delta":{"content":"[]"},"finish_reason":"stop"}],"usage":{"prompt_tokens":200000,"completion_tokens":10}}\n'

    def request(req, timeout):
        body = json.loads(req.data)
        assert body["stream"] and body["temperature"] == 1
        assert "max_tokens" not in body
        starts.append(body["seed"])
        return Response(body["seed"])

    with patch("urllib.request.urlopen", request):
        result = measure("http://127.0.0.1", "test", 71, 10000)
    assert starts == [71, 72]
    assert [row["case"] for row in result["rows"]] == ["trace", "repair"]
    assert not any(row["passed"] for row in result["rows"])
    assert all(row["prompt"] == 200000 for row in result["rows"])
    assert "working" not in json.dumps(result)
