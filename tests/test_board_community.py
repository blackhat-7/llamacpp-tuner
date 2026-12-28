"""Offline, including the worker's OAuth boundary and optional model review."""

import io
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from llamacpp_tuner.boards import claims, community
from llamacpp_tuner.boards.storage import database

CLAIM = "Qwen3.8 27B on RX 7900 XTX llama.cpp IQ3_S, temp=1, actual context=200K, decode 71 tok/s"
NOW = 1_800_000_000


def parse(text: str, *others: claims.Source, partial: bool = False) -> list[dict]:
    sources = [claims.Source("t3_abc", "", "test", text, NOW), *others]
    return claims.thread_reports("LocalLLM", "t3_abc", sources, partial=partial)


@pytest.mark.parametrize(
    ("suffix", "reason"),
    [
        (" target greedy", "greedy"),
        (" do_sample=False", "greedy"),
        (" affiliate link", "Promotional"),
        (" total throughput", "Aggregate"),
        (" from llama-bench", "Synthetic"),
        (" with expert skipping", "Changed"),
        (" correction", "Correction"),
    ],
)
def test_problematic_observations_kept_out_of_results(suffix, reason):
    [r] = parse(CLAIM + suffix)
    assert r["status"] == "excluded"
    assert reason in " ".join(r["reasons"])


def test_sampling_rule_distinguishes_draft_target_and_unknown():
    [r] = parse(CLAIM + " with greedy draft")
    assert r["status"] == "reported"
    assert r["fields"] == {
        "gpu": "RX 7900 XTX",
        "engine": "llama.cpp",
        "model": "Qwen3.8 27B",
        "quant": "IQ3_S",
        "temperature": "1",
        "context": "200K",
        "decode_tps": "71",
    }
    assert parse(CLAIM.replace("temp=1", "--temp 0"))[0]["status"] == "excluded"
    assert parse(CLAIM + " top_k=1")[0]["status"] == "incomplete"
    [r] = parse(CLAIM.replace("actual context=200K", "--ctx-size 256K"))
    assert r["status"] == "incomplete"
    assert "context" not in r["fields"]


def test_distinct_runs_are_never_assembled_or_double_counted():
    replies = [
        claims.Source("t1_a", "t3_abc", "a", "RTX 4090 and 5090", NOW),
        claims.Source("t1_b", "t3_abc", "b", "I use MLX on M4 ultra", NOW),
        claims.Source("t1_c", "t1_a", "c", "> I get 115 tok/s\n decode 117 t/s", NOW),
    ]
    [r] = parse("engine vLLM", *replies)
    assert r["fields"] == {"decode_tps": "117"}
    assert r["parent"] == "t1_a"
    assert r["url"] == "https://www.reddit.com/r/LocalLLM/comments/abc/_/c/"
    [r] = parse(
        CLAIM, claims.Source("t1_abc", "t3_abc", "other", CLAIM, NOW), partial=True
    )
    assert r["status"] == "incomplete"
    assert r["reasons"] == ["Incomplete thread"]
    # A sibling clarification by the author should also trigger review.
    [r] = parse(
        CLAIM, claims.Source("t1_abc", "t1_other", "test", "My mistake, was 7.1", NOW)
    )
    assert r["status"] == "incomplete"
    assert "correction" in r["reasons"][0]


def test_terminal_counter_anomaly_and_source_scope():
    [r] = parse(
        "llama_perf_context_print: eval time = 1000 ms / 40 runs (400 tokens per second)"
    )
    assert r["status"] == "excluded"
    assert "Rate conflicts with timing counters" in r["reasons"]
    assert parse(CLAIM + " api_key=do-not-copy") == []
    [r] = parse(
        CLAIM, claims.Source("t1_x", "t1_other", "test", "I used --temp 0", NOW)
    )
    assert r["status"] == "incomplete"
    [r] = parse(CLAIM.replace("IQ3_S", "Xylolabs GSQ-RCO IQ3_S"))
    assert r["fields"]["publisher"] == "Xylolabs" and r["fields"]["method"] == "GSQ-RCO"


def test_table_and_engine_log_keep_phase_units():
    table = """GPU | model | quant | tg128 t/s | pp512 t/s
    --|--|--|--|--
    RTX 4090 | Qwen3 | Q4_K_M | 42 | 1100
    RX 7900 XTX | Qwen3 | Q3_K_L | 38 | 872"""
    a, b = parse(table)
    assert a["fields"]["decode_tps"] == "42"
    assert a["fields"]["prefill_tps"] == "1100"
    assert b["fields"]["quant"] == "Q3_K_L"
    [r] = parse(
        "llama_perf_context_print: prompt eval time = 3800 ms / 210 tokens (55.26 tokens per second)"
    )
    assert r["fields"] == {"prefill_tps": "55.26"}
    assert not parse("The RTX 4090 is my gaming card. 2048 tokens.")
    assert not parse("RTX 4090 decode 42 t/s and RTX 3090 decode 37 t/s")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/v1/chat/completions",
        "http://127.0.0.1:6868/admin",
        "http://127.0.0.1:6868@elsewhere/v1/chat/completions",
        "http://localhost:6868/v1/chat/completions",
    ],
)
def test_local_review_only(url):
    with pytest.raises(ValueError):
        claims.validate_endpoint(url)


def test_untrusted_model_can_only_add_grounded_warnings(monkeypatch):
    fake = [
        {"i": 0, "label": "promotion", "quote": "made up quote"},
        {"i": 0, "label": "verified", "quote": "Qwen3.8 27B"},
        {"i": 0, "label": "quote", "quote": "Qwen3.8 27B", "decode_tps": 4200},
    ]

    def review(request, timeout):
        body = json.loads(request.data)
        assert body["stream"] is False and "tools" not in body
        assert len(body["messages"]) == 2 and timeout
        answer = json.dumps({"warnings": fake})
        reply = {"choices": [{"message": {"content": answer}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(
        claims.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=review)
    )
    reports = parse(CLAIM)
    claims.screen_reports(
        "http://127.0.0.1:6868/v1/chat/completions",
        reports,
        [claims.Source("t3_abc", "", "test", CLAIM, NOW)],
    )
    [r] = reports
    assert r["status"] == "incomplete"
    assert r["fields"]["decode_tps"] == "71"
    assert r["reasons"] == ["Possible second-hand result"]


class FakeReddit:
    def __init__(self):
        self.reply = SimpleNamespace(
            name="t1_abc",
            parent_id="t3_xyz",
            link_id="t3_xyz",
            author="sample_user",
            body=CLAIM,
            created_utc=NOW,
            edited=False,
        )
        self.post = SimpleNamespace(
            name="t3_xyz",
            author="other_user",
            selftext="Thread",
            title="GPU benchmarks",
            subreddit="LocalLLM",
            created_utc=NOW,
            edited=False,
            comments=SimpleNamespace(
                replace_more=lambda limit: [], list=lambda: [self.reply]
            ),
        )

    def subreddit(self, name):
        return self

    def __str__(self):
        return "LocalLLM"

    def new(self, limit):
        return [self.post]

    def comments(self, limit):
        return [self.reply]

    def submission(self, id):
        assert id == "xyz"
        return self.post


@pytest.fixture
def worker(tmp_path, monkeypatch):
    client = FakeReddit()
    db = tmp_path / "store" / "board.sqlite"
    monkeypatch.setenv("REDDIT_CLIENT_ID", "fake-id")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "test-secret")
    monkeypatch.setattr(community, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(
        community,
        "importlib",
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(Reddit=lambda **kwargs: client)
        ),
    )
    return db, client


def poll(db):
    community.run_worker(db, once=True, subreddits=("LocalLLM",))


def test_edit_delete_stale_recheck_and_backlog(worker, monkeypatch):
    db, client = worker
    assert not community.feed(db)
    poll(db)
    assert community.worker_status(db) == {"last_poll": NOW, "pending": 0, "reports": 1}
    [report] = community.feed(db)
    assert "sample_user" not in json.dumps(report)
    assert report["fields"]["decode_tps"] == "71"
    client.reply.edited = NOW + 1
    client.reply.body = CLAIM.replace("71 tok", "72 tok")
    poll(db)
    [updated] = community.feed(db)
    assert updated["id"] != report["id"]
    assert updated["fields"]["decode_tps"] == "72"
    client.reply.body = "[deleted]"
    monkeypatch.setattr(community.time, "time", lambda: NOW + community._REFRESH + 1)
    poll(db)
    assert not community.feed(db)
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT count(*) FROM reddit_threads").fetchone() == (0,)


def test_late_job_does_not_resurrect_old_data(worker, monkeypatch):
    db, client = worker
    poll(db)
    old = community.feed(db)
    claim = community._claim(db, "t3_xyz", NOW + community._REFRESH)
    assert claim and not community.feed(db)
    client.reply.body = CLAIM.replace("71 tok", "90 tok")
    poll(db)
    community._finish(db, "t3_xyz", claim, old, NOW)
    [r] = community.feed(db)
    assert r["fields"]["decode_tps"] == "90"
    monkeypatch.setattr(community.time, "time", lambda: NOW + community._TTL)
    assert not community.feed(db)


def test_no_sensitive_errors_and_unavailable_storage(worker, caplog):
    db, client = worker

    def offline(**kwargs):
        raise RuntimeError("network offline! test-secret")

    client.submission = offline
    with pytest.raises(RuntimeError, match="Reddit fetches failed") as error:
        poll(db)
    assert "test-secret" not in caplog.text + str(error.value)
    assert not community.feed(db)
    assert community.worker_status(db)["pending"] == 1
    with pytest.raises(RuntimeError, match="board storage"):
        community.feed(db.parent)


def test_shared_storage_without_worker_is_empty(tmp_path: Path, monkeypatch):
    db = tmp_path / "board.sqlite"
    with database(db, create=True) as conn:
        conn.execute("CREATE TABLE submissions (id TEXT)")
    assert not community.feed(db)
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    with pytest.raises(ValueError, match="REDDIT_CLIENT_ID"):
        poll(db)
    with pytest.raises(ValueError, match="subreddit"):
        community.run_worker(db, subreddits=("../bad",))
    with pytest.raises(ValueError, match="community limit"):
        community.feed(db, 0)


def test_worker_retires_deleted_reply_immediately(worker):
    db, client = worker
    poll(db)
    assert community.feed(db)
    client.post.created_utc = NOW - 1200
    client.reply.body = "[deleted]"
    poll(db)
    assert not community.feed(db)


def test_disappeared_thread_leaves_no_pending_or_visible_claim(worker):
    db, client = worker
    poll(db)
    assert community.feed(db)

    class RemovedError(Exception):
        response = SimpleNamespace(status_code=404)

    def gone(**kwargs):
        raise RemovedError

    client.submission = gone
    poll(db)
    assert not community.feed(db)
    assert community.worker_status(db)["pending"] == 0


@pytest.mark.parametrize("source", [CLAIM + "\n--temp 0", "temperature: .7\n" + CLAIM])
def test_conflicting_sampling_across_same_source_blocks_claim(source):
    [report] = parse(source)
    assert report["status"] == "excluded"
    assert "temperature" not in report["fields"]
    assert "Conflicting temperatures in source" in report["reasons"]


@pytest.mark.parametrize(
    "expression",
    [
        "71 ± 2",
        "71 +/- 2",
        "70 – 100",
        "70 — 100",
        "70 to 100",
        "70–100",
        "71.25 ± .54",
    ],
)
def test_rate_ranges_never_become_scalar_measurements(expression):
    [report] = parse(CLAIM.replace("71", expression))
    assert report["status"] == "incomplete"
    assert not any(k.endswith("_tps") for k in report["fields"])


@pytest.mark.parametrize(
    "label",
    [
        "prompt=256K allocated",
        "prompt=256K tokens allocated",
        "reserved prompt length=256K",
        "prompt=256K (reserved)",
    ],
)
def test_context_reservation_is_not_occupied_depth(label):
    [r] = parse(CLAIM.replace("actual context=200K", label))
    assert "context" not in r["fields"] and r["status"] == "incomplete"
    [r] = parse(CLAIM + "; --ctx-size 256K allocated")
    assert r["fields"]["context"] == "200K"


@pytest.mark.parametrize(
    "gpu",
    [
        "2x RTX 4090",
        "2 × RTX 4090",
        "RTX 4090 Laptop GPU",
        "RTX 4090 x2",
        "RTX 4070 Ti SUPER",
        "Dual RX 7900 XTX",
    ],
)
def test_gpu_topology_and_mobile_suffix_retained(gpu):
    [r] = parse(CLAIM.replace("RX 7900 XTX", gpu))
    assert r["fields"]["gpu"] == gpu


def test_adjacent_metadata_search_hints_do_not_fill_fields_or_include_private_context():
    body = """Qwen3.8 27B, on RTX 4090 Laptop GPU
    > quoted RTX 3090
    engine llama.cpp IQ3_S
    decode: 44 tok/s
    API_KEY=secret RX 7900 XTX
    Another test with Citri 75 t/s"""
    r, _ = parse(body, claims.Source("t1_x", "t3_abc", "another", "GSQ-RCO", NOW))
    assert r["fields"] == {"decode_tps": "44"}
    assert r["hints"] == {
        "model": "Qwen3.8 27B",
        "gpu": "RTX 4090 Laptop GPU",
        "engine": "llama.cpp",
        "quant": "IQ3_S",
    }
    assert r["status"] == "incomplete"
    assert r["source_id"] == "t3_abc" and r["line"] == 4
    assert "secret" not in json.dumps(r)
    [ambiguous] = parse("RTX 4090\nRTX 3090\ndecode 50 tok/s")
    assert not ambiguous["hints"]
