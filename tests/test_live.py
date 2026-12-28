"""Tests for reading llama-server and Strata log lines into requests."""

from collections import Counter

import pytest

from llamacpp_tuner.live import Live, Monitor, Pool, Request

# Lines copied from the servers' own logs in tmp/servers, request by request.
STRATA_TOOL_CALL_REQUEST = [
    "[strata] reading the prompt: 21,996 of 21,997 tokens, 1 s so far",
    "[strata] thinking: 54 of max 32768 tokens, 54.5 tok/s, 2 s",
    "[strata] thinking: 129 of max 32768 tokens, 64.0 tok/s, 3 s",
    "[strata] thinking: 193 of max 32768 tokens, 63.8 tok/s, 4 s",
    "[strata] thinking: 248 of max 32768 tokens, 61.3 tok/s, 5 s",
    "[strata] thinking: 309 of max 32768 tokens, 61.1 tok/s, 6 s",
    "[strata] writing a tool call: bash: 376 of max 32768 tokens, 61.7 tok/s, 7 s",
    "[strata] writing a tool call: bash: 437 of max 32768 tokens, 61.4 tok/s, 8 s",
    "[strata] done: 444 tokens in 8 s (61.7 tok/s) (stop, cancel=False), expert cache 86.5% hit",
]
STRATA_CACHED_PROMPT_REQUEST = [
    "[strata] thinking: 24 of budget 16384 (max 32000) tokens, 96.0 tok/s, 1 s",
    "[strata] writing a tool call: Bash: 177 of max 32000 tokens, 153.6 tok/s, 2 s",
    "[strata] done: 312 tokens in 3 s (155.8 tok/s) (stop, cancel=False), expert cache 93.1% hit (+1.8% of the routed experts over PCIe)",
]
STRATA_BARE_DONE = "[strata] done: 60 tokens in 3 s (72.7 tok/s) (stop, cancel=False), expert cache 91.1% hit"
STRATA_DISCONNECT_DONE = "[strata] done: 157 tokens in 4 s (58.3 tok/s) (disconnect, cancel=True), expert cache 88.3% hit"
STRATA_THINKING = "[strata] thinking: 36 of max 32768 tokens, 69.4 tok/s, 1 s"
PYROCLAST_READY = "Pyroclast listening at http://100.64.0.1:6868"
PYROCLAST_REQUEST = (
    "18:16:06Z read 25251 of 25251 tokens in 9.14 s | wrote 650 at 142.7 tok/s, "
    "1.80 per pass, 85% of experts in VRAM | tool_calls"
)
PYROCLAST_RESTORED = (
    "18:17:39Z read 2847 of 52559 tokens in 1.57 s (conversation restored) | "
    "wrote 1774 at 140.6 tok/s, 1.76 per pass, 82% of experts in VRAM | stop"
)
STRATA_ENGINE_STOPPED = "[strata] the engine stopped unexpectedly (exit code -6). The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a smaller model (Q2_0 / IQ2_XS). The next request starts the engine again. Its log: /home/illusion/Documents/projects/Strata/strata-iq3_s.log"

SIDE_SLOTS = "0.41.478.032 I srv    load_model: initializing, n_slots = 2, n_ctx_slot = 32768, kv_unified = 'false'"
SIDE_SLOT_LINES = [
    "29.41.622.768 I slot get_availabl: id  1 | task -1 | selected slot by LRU, t_last = -1",
    "29.41.625.785 I slot launch_slot_: id  1 | task 0 | processing task, is_child = 0",
    "30.05.578.598 I slot get_availabl: id  0 | task -1 | selected slot by LRU, t_last = -1",
    "30.05.578.649 I slot launch_slot_: id  0 | task 3 | processing task, is_child = 0",
]
SIDE_PROMPT_PROGRESS = "30.05.578.688 I slot print_timing: id  1 | task 0 | prompt processing, n_tokens =   2098, progress = 0.24, t =  23.95 s / 87.59 tokens per second"
SWARM_REQUEST_TIMINGS = [
    "0.25.924.510 I slot launch_slot_: id  0 | task 2 | processing task, is_child = 0",
    "0.28.453.148 I slot print_timing: id  0 | task 2 | prompt eval time =    1164.00 ms /   372 tokens (    3.13 ms per token,   319.59 tokens per second)",
    "0.28.453.150 I slot print_timing: id  0 | task 2 |        eval time =    1364.54 ms /    50 tokens (   27.85 ms per token,    35.91 tokens per second)",
    "0.28.453.150 I slot print_timing: id  0 | task 2 |       total time =    2528.55 ms /   422 tokens",
    "0.28.453.150 I slot print_timing: id  0 | task 2 |    graphs reused =          9",
    "0.28.453.152 I slot print_timing: id  0 | task 2 | draft acceptance = 0.92308 (   36 accepted /    39 generated), mean len =  3.77",
    "0.28.453.191 I slot      release: id  0 | task 2 | stop processing: n_tokens = 421, truncated = 0",
]
NON_MODEL_LINE = "(null): No such file or directory"  # jeeves.log: logs no requests
# Strata's GET /metrics, cut to what the pool reads.
STRATA_METRICS = {
    "engine": {"context": 262144, "batch_slots": 2},
    "live": {
        "slots": [
            {
                "slot": 0,
                "state": "decoding",
                "prompt_tokens": 100747,
                "prompt_read": None,
                "generated": 1253,
            },
            {"slot": 1, "state": "idle", "held_tokens": 98422},
        ]
    },
    "conversation_cache": {
        "budget_mib": 16384,
        "parked": 3,
        "bytes": 14388382168,
        "evictions": 1,
    },
}
# A run of Strata's engine log (strata-qwen4.log) with its SSD tier.
STRATA_ENGINE_LOG = [
    "[strata] 2026-12-05 18:25:49 engine started: /home/u/strata-qwen4-gfx1100 --serve --pack /data/qwen4/pack-q6kxl",
    "strata serve: conversation cache: SSD tier in /data/conversation-spill/1718437-869fcb1f3bd236fe, up to 32768 MiB",
    "strata serve: conversation cache: spilled 130888 tokens to the SSD tier (evicted from RAM, written in the background) in 5558.3 ms; on SSD 1, 3416 MiB",
    "strata serve: conversation cache: spilled 66503 tokens to the SSD tier (evicted from RAM, written in the background) in 1699.7 ms; on SSD 2, 5369 MiB",
    "strata serve: conversation cache: read 130888 tokens back from the SSD tier in 2358.3 ms (this prompt starts with 130888 of them); on SSD 1, 1953 MiB",
    "strata serve: conversation cache: could not read 135513 tokens back from the SSD tier (session file: not enough RAM to read it (3539 MiB plus a floor of 2560 MiB needed, 5209 MiB available, source meminfo)); the prompt is read again",
]
STRATA_NO_SSD_EVICTION = "strata serve: conversation cache: evicted 1 parked conversation to admit this snapshot (2584 MiB plus 2560 MiB floor)"


def feed(monitor: Monitor, *lines: str) -> None:
    """Feed a monitor its log lines, one a second apart."""
    for offset, line in enumerate(lines, start=1):
        monitor.feed(line, float(offset))


def one_done(monitor: Monitor) -> Request:
    (request,) = monitor.done
    assert monitor.active == {}
    return request


def test_strata_request_with_repeated_tool_call_lines():
    monitor = Monitor("swift-flash-next-iq3s")
    feed(monitor, *STRATA_TOOL_CALL_REQUEST)

    request = one_done(monitor)
    assert request.server == "swift-flash-next-iq3s" and request.lane == 0
    assert request.prompt == 21997 and request.read == 21996
    assert request.tokens == 444
    assert (request.rate, request.seconds) == pytest.approx((61.7, 8.0))
    assert request.end == "stop" and request.hit == pytest.approx(86.5)
    assert request.steps == [("prompt", ""), ("thinking", ""), ("tool", "bash")]
    assert monitor.served == 1 and monitor.prompt_tokens == 21997
    assert monitor.generated == 444 and monitor.ends == Counter({"stop": 1})
    # The tool call is printed once a second: it counts as one call.
    assert monitor.tools == Counter({"bash": 1})


def test_strata_cached_prompt_starts_on_its_first_thinking_line():
    monitor = Monitor("swift-flash-next")
    feed(monitor, *STRATA_CACHED_PROMPT_REQUEST)

    request = one_done(monitor)
    # A cached prompt logs no reading line: its length stays unknown.
    assert request.prompt == 0 and request.read == 0
    assert request.tokens == 312 and request.hit == pytest.approx(93.1)
    assert request.steps == [("thinking", ""), ("tool", "Bash")]
    assert monitor.tools == Counter({"Bash": 1})

    short = Monitor("swift-flash-next-iq3s")
    feed(short, STRATA_BARE_DONE)  # too short for a progress line
    assert one_done(short).steps == [("answering", "")]


def test_strata_disconnect_end_is_recorded():
    monitor = Monitor("swift-flash-next")
    feed(monitor, STRATA_DISCONNECT_DONE)

    assert one_done(monitor).end == "disconnect"
    assert monitor.ends == Counter({"disconnect": 1})


def test_pyroclast_summary_populates_live_request():
    monitor = Monitor("mistral-nano-pyroclast")
    feed(monitor, PYROCLAST_READY, PYROCLAST_REQUEST)

    assert monitor.backend == "pyroclast"
    request = one_done(monitor)
    assert request.prompt == 25251 and request.read == 25251
    assert request.tokens == 650 and request.rate == pytest.approx(142.7)
    assert request.hit == pytest.approx(85)
    assert request.end == "tool_calls"
    assert request.steps == [("prompt", ""), ("tool", "")]
    assert request.seconds == pytest.approx(9.14 + 649 / 142.7)
    assert monitor.served == 1 and monitor.ends == Counter({"tool_calls": 1})


def test_pyroclast_stats_show_live_rate_and_summary_finishes_request():
    monitor = Monitor("mistral-nano-pyroclast")
    monitor.pyroclast_stats({"decoding": 1, "tokens_total": 500}, 1.0)
    monitor.pyroclast_stats({"decoding": 1, "tokens_total": 540}, 2.0)

    request = monitor.active[0]
    assert request.phase == "answering"
    assert request.tokens == 40 and request.rate == pytest.approx(40)

    feed(monitor, PYROCLAST_RESTORED)
    request = one_done(monitor)
    assert request.prompt == 52559 and request.read == 2847
    assert request.tokens == 1774 and request.rate == pytest.approx(140.6)
    assert request.end == "stop"


def test_pyroclast_idle_stats_drop_a_lane_before_its_summary():
    monitor = Monitor("mistral-nano-pyroclast")
    monitor.pyroclast_stats({"decoding": 1, "tokens_total": 500}, 1.0)
    monitor.pyroclast_stats({"decoding": 0, "tokens_total": 540}, 2.0)

    assert monitor.active == {} and list(monitor.done) == []

    feed(monitor, PYROCLAST_RESTORED)
    request = one_done(monitor)
    assert request.tokens == 1774 and request.rate == pytest.approx(140.6)
    assert monitor.served == 1


def test_strata_engine_stop_clears_active_requests():
    monitor = Monitor("swift-flash-next")
    feed(monitor, STRATA_THINKING, STRATA_ENGINE_STOPPED)

    assert monitor.active == {}
    assert list(monitor.done) == []
    assert monitor.served == 0


def test_llama_server_slots_set_lanes_and_run_concurrently():
    monitor = Monitor("side")
    feed(monitor, SIDE_SLOTS, *SIDE_SLOT_LINES)

    assert monitor.backend == "llama.cpp"
    assert monitor.lanes == 2
    assert sorted(monitor.active) == [0, 1]
    assert all(request.phase == "busy" for request in monitor.active.values())


def test_llama_server_timing_and_release_finish_one_slot():
    monitor = Monitor("swarm")
    feed(monitor, *SWARM_REQUEST_TIMINGS)

    request = one_done(monitor)
    assert request.lane == 0
    assert request.prompt == 372 and request.read == 372
    assert request.tokens == 50 and request.rate == pytest.approx(50 / 1.36454)
    assert request.seconds == pytest.approx(2.52855)
    assert request.hit == pytest.approx(92.308)  # draft acceptance as a percentage
    assert request.steps == [("prompt", ""), ("answering", "")]
    assert monitor.served == 1 and monitor.ends == Counter({"stop": 1})


def test_llama_server_prompt_progress_estimates_the_prompt_length():
    monitor = Monitor("side")
    feed(monitor, SIDE_SLOT_LINES[1], SIDE_PROMPT_PROGRESS)

    request = monitor.active[1]
    assert request.read == 2098
    # The log gives no prompt length, only how far reading it has got: 2098 / 0.24.
    assert request.prompt == round(2098 / 0.24)
    assert request.phase == "prompt"


def test_llama_server_dual_gpu_prefill_shows_prompt_progress():
    monitor = Monitor("muse-glimmer15")
    feed(
        monitor,
        SWARM_REQUEST_TIMINGS[0],
        "0.18.756.905 I slot parallel_pre: id  0 | task 2 | dual GPU prefill: 8192/196555 tokens submitted",
    )

    request = monitor.active[0]
    assert request.phase == "prompt"
    assert request.read == 8192 and request.prompt == 196555


def test_llama_server_generation_progress_shows_the_rate_before_the_end():
    monitor = Monitor("ornith")
    feed(
        monitor,
        SWARM_REQUEST_TIMINGS[0],
        "1.22.726.101 I slot print_timing: id  0 | task 2 | n_gen =    208, tg =  68.72 t/s, tg_3s =  69.06 t/s",
    )

    request = monitor.active[0]
    assert request.tokens == 208 and request.rate == pytest.approx(68.72)
    assert request.phase == "answering"


def test_llama_server_progress_lines_record_each_phase_once():
    monitor = Monitor("side")
    feed(
        monitor,
        SIDE_SLOT_LINES[1],
        SIDE_PROMPT_PROGRESS,
        "1.22.726.101 I slot print_timing: id  1 | task 0 | n_gen =    208, tg =  68.72 t/s, tg_3s =  69.06 t/s",
        "1.25.000.000 I slot      release: id  1 | task 0 | stop processing: n_tokens = 9000, truncated = 0",
    )

    assert one_done(monitor).steps == [("prompt", ""), ("answering", "")]


def test_live_samples_history_and_ranks_finished_requests_newest_first():
    server = Live()
    server.feed("side", SIDE_SLOTS)
    server.feed("side", SIDE_SLOT_LINES[1])  # lane 1 reads its prompt: no speed yet
    server.feed("swift-qwen", STRATA_THINKING)
    server.feed("video", NON_MODEL_LINE)

    # A ComfyUI-style server logs no requests, so it is not serving a model.
    assert [m.name for m in server.serving] == ["side", "swift-qwen"]

    server.sample()
    total, phase = server.speed[-1]
    assert total == pytest.approx(69.4) and phase == "thinking"
    assert server.busy[-1] == 2 and server.peak == pytest.approx(69.4)
    assert server.monitors["side"].trail[1][-1] == "busy"
    assert server.monitors["swift-qwen"].trail[0][-1] == "thinking"

    server.feed("swift-qwen", STRATA_BARE_DONE)
    server.feed("qwen-cpu", STRATA_DISCONNECT_DONE)
    recent = server.recent(5)
    assert [request.tokens for request in recent] == [157, 60]
    orders = [request.order for request in recent]
    assert orders == sorted(orders, reverse=True)  # newest first, across servers


def test_strata_pool_takes_slots_and_ram_from_metrics():
    pool = Pool()
    pool.status(STRATA_METRICS)

    assert pool.context == 262144
    assert pool.sessions == [("slot 0", "decoding", 102000), ("slot 1", "idle", 98422)]
    assert (pool.ram, pool.ram_cap, pool.ram_chats) == (13721, 16384, 3)


def test_strata_pool_shows_a_request_alone_on_the_solo_path():
    live = {
        "state": "generating",
        "prompt_tokens": 195987,
        "generated": 807,
        "running": 1,
        "outside_slots": 1,
        "waiting": 0,
        "admitting": 0,
        "slots": [
            {"slot": 0, "state": "idle", "held_tokens": 97003},
            {"slot": 1, "state": "idle", "held_tokens": 200840},
        ],
    }
    pool = Pool()
    pool.status({**STRATA_METRICS, "live": live})

    assert pool.sessions == [
        ("solo", "generating", 196794),
        ("slot 0", "idle", 97003),
        ("slot 1", "idle", 200840),
    ]

    # The top of "live" may then describe a request waiting for a slot instead.
    pool.status({**STRATA_METRICS, "live": {**live, "waiting": 1}})

    assert [name for name, _, _ in pool.sessions] == ["slot 0", "slot 1"]


def test_strata_pool_follows_the_ssd_tier_and_counts_lost_chats_per_run():
    pool = Pool()
    for line in STRATA_ENGINE_LOG:
        pool.feed(line)

    assert (pool.ssd, pool.ssd_cap, pool.ssd_chats) == (1953, 32768, 1)
    assert pool.lost == 1  # the read back that failed, not the one that worked

    pool.feed(STRATA_ENGINE_LOG[0])  # the next run starts empty
    assert (pool.ssd, pool.ssd_cap, pool.ssd_chats, pool.lost) == (0, 0, 0, 0)


def test_strata_pool_counts_an_eviction_as_lost_only_without_an_ssd_tier():
    without = Pool()
    without.feed(STRATA_NO_SSD_EVICTION)
    with_ssd = Pool()
    for line in (*STRATA_ENGINE_LOG[:2], STRATA_NO_SSD_EVICTION):
        with_ssd.feed(line)

    assert without.lost == 1
    assert with_ssd.lost == 0


def test_pyroclast_tracks_concurrent_slots_independently():
    monitor = Monitor("nano")
    agents = [
        {"slot": 0, "state": "reading", "prompt": 900, "read": 300, "written": 0},
        {"slot": 1, "state": "writing", "prompt": 35, "read": 35, "written": 12},
        {"slot": 2, "state": "idle"},
        {"slot": 3, "state": "writing", "prompt": 34, "read": 34, "written": 20},
    ]
    monitor.pyroclast_stats({"agents": agents}, 1.0)
    agents[1]["written"] = 52
    agents[3]["written"] = 55
    monitor.pyroclast_stats({"agents": agents}, 1.5)
    assert monitor.lanes == 4
    assert monitor.active[0].phase == "prompt" and monitor.active[0].read == 300
    assert monitor.active[1].rate == 80 and monitor.active[3].rate == 70
    feed(
        monitor,
        "13:47:06Z [1] read 35 of 35 tokens in 0.10 s | wrote 512 at 77.6 tok/s, 1.06 per pass, 85% of experts in VRAM | length",
    )
    assert monitor.done[-1].lane == 1 and monitor.generated == 512
    assert set(monitor.active) == {0, 3}
    agents[0]["state"] = agents[1]["state"] = "idle"
    agents[3]["written"] = 92
    monitor.pyroclast_stats({"agents": agents}, 2.0)
    assert set(monitor.active) == {3} and monitor.active[3].rate == 74


def test_pyroclast_single_slot_prefill_and_queue_then_decode():
    monitor = Monitor("nano")
    # A single slot has no agent detail. Last and read describe earlier work.
    stats = {
        "active": 3,
        "queued": 2,
        "slots": 1,
        "agents": [],
        "decoding": 0,
        "tokens_total": 500,
        "read": [20000, 5100.0],
        "last": {"prompt_n": 1000},
    }
    monitor.pyroclast_stats(stats, 1.0)
    assert monitor.queued == 2
    assert monitor.lanes == 1 and list(monitor.active) == [0]
    request = monitor.active[0]
    assert request.phase == "prompt" and request.prompt == request.read == 0

    monitor.pyroclast_stats(stats | {"decoding": 1, "tokens_total": 510}, 2.0)
    assert monitor.active[0] is request and request.phase == "answering"
    assert request.tokens == 10 and request.rate == 0
    monitor.pyroclast_stats(stats | {"decoding": 1, "tokens_total": 550}, 2.5)
    assert request.tokens == 50 and request.rate == 80
    monitor.pyroclast_stats(
        stats | {"active": 1, "queued": 0, "tokens_total": 555}, 3.0
    )
    assert monitor.queued == 0 and monitor.active[0].phase == "prompt"
    assert monitor.active[0].tokens == 0 and monitor.active[0].started == 3.0


def test_pyroclast_paused_slot_is_distinct_from_queue():
    monitor = Monitor("nano")
    agents = [
        {"slot": 0, "state": "writing", "prompt": 100, "read": 100, "written": 20},
        {"slot": 1, "state": "idle"},
    ]
    monitor.pyroclast_stats({"agents": agents, "queued": 1}, 1.0)
    agents[0].update(state="waiting", written=32)
    monitor.pyroclast_stats({"agents": agents, "queued": 1}, 2.0)
    assert monitor.queued == 1 and len(monitor.active) == 1
    assert monitor.active[0].phase == "waiting" and monitor.active[0].rate == 0


def test_pyroclast_read_time_excludes_queued_multi_slot_reports():
    monitor = Monitor("nano")
    feed(monitor, PYROCLAST_RESTORED)
    assert monitor.done[-1].read_seconds == 1.57
    feed(monitor, PYROCLAST_RESTORED.replace("Z read", "Z [0] read"))
    assert monitor.done[-1].read_seconds is None
    assert monitor.done[-1].seconds == monitor.done[-2].seconds
