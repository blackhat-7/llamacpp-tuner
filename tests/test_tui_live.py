"""Live dashboard measurements come from the engine's own log fields."""

from io import StringIO

from rich.console import Console, RenderableType

from llamacpp_tuner.live import Live
from llamacpp_tuner.tui_live import (
    Pulse,
    lanes_view,
    prompt_reuse,
    recent_view,
    request_summary,
    serve_activity,
    tiles,
    tools_view,
)


def rendered(view: RenderableType, width: int = 90) -> str:
    stream = StringIO()
    Console(file=stream, width=width).print(view)
    return stream.getvalue()


def test_summary_uses_last_hundred_and_nearest_rank_p95() -> None:
    live = Live()
    for second in range(101):
        end = {0: "error", 1: "disconnect", 2: "length"}.get(second, "stop")
        live.feed(
            "chat",
            f"[strata] done: 10 tokens in {second} s (10 tok/s) ({end}, cancel=False)",
        )
    assert request_summary(live).plain == (
        "Last 100   median 50.5s   p95 95.0s   length 1   disconnect 1"
    )


def test_history_marks_estimates_and_excludes_unknown_times() -> None:
    live = Live()
    for rate in (10, 0):
        live.feed(
            "nano",
            f"18:16:06Z read 10 of 10 tokens in 1.00 s | wrote 20 at {rate} tok/s, "
            "1.00 per pass, 85% of experts in VRAM | tool_calls",
        )
    live.feed("gguf", "slot launch_slot_: id 0 | task 1 | loading")
    live.feed("gguf", "slot release: id 0 | task 1 | released")
    assert request_summary(live).plain == "Last 3   1 timed   median ~2.9s"
    shown = rendered(recent_view(live, 3))
    assert "experts in VRAM" in shown and "~2.9s" in shown
    assert "0.0s" not in shown and "1.0s" not in shown
    assert "released 1" in rendered(tools_view(live))


def test_mixed_backends_label_each_percentage() -> None:
    live = Live()
    live.feed(
        "nano",
        "18:16:06Z read 10 of 10 tokens in 1.00 s | wrote 20 at 10 tok/s, "
        "1.00 per pass, 85% of experts in VRAM | stop",
    )
    live.feed("gguf", "slot launch_slot_: id 0 | task 1 | loading")
    live.feed("gguf", "slot print_timing: id 0 | task 1 | draft acceptance = 0.62")
    live.feed("gguf", "slot release: id 0 | task 1 | released")
    live.feed(
        "chat",
        "[strata] done: 10 tokens in 1 s (10 tok/s) (stop, cancel=False), expert cache 91% hit",
    )
    shown = rendered(recent_view(live, 3))
    assert "VRAM 85%" in shown and "draft 62%" in shown and "cache 91%" in shown


def test_paused_and_unknown_prompt_do_not_show_generation_speed() -> None:
    live = Live()
    agent = {"slot": 0, "state": "waiting", "prompt": 0, "read": 0, "written": 0}
    live.pyroclast("nano", {"agents": [agent], "queued": 2})
    live.sample()
    assert "waiting" in rendered(Pulse(live, 3))
    shown = rendered(lanes_view(live, 1, 80))
    assert "waiting" in shown and "2 queued" in shown
    assert tiles(live, 1)["decode"].value == "-"
    live.pyroclast("nano", {"agents": [agent | {"state": "reading"}], "queued": 0})
    shown = rendered(lanes_view(live, 2, 80))
    assert "reading" in shown and "0/0" not in shown and "queued" not in shown


def test_serve_separates_read_rate_last_reply_and_live_queue() -> None:
    live = Live()
    live.feed(
        "nano",
        "18:16:06Z read 120 of 1000 tokens in 0.50 s | wrote 20 at 10 tok/s, "
        "1.00 per pass, 85% of experts in VRAM | stop",
    )

    def panel(expanded: bool) -> str:
        return serve_activity(
            live,
            {"nano": "http://127.0.0.1:9"},
            {"nano": 123},
            88,
            expanded,
            {"nano": 3672},
            chart=False,
        ).plain

    idle = panel(True)
    assert "PID 123" in idle and "up 1h 01m" in idle
    assert "120 tokens in 0.50s   240 t/s" in idle
    assert "Last speed" in idle and "10.0 t/s" in idle
    assert "Queued" not in idle
    live.pyroclast("nano", {"active": 3, "queued": 2, "decoding": False})
    busy = panel(True)
    assert "reading" in busy and "Queued" in busy and "1 / 1" in busy
    assert "10.0 t/s" not in busy
    assert "2 queued" in panel(False)


def test_stats_outage_clears_live_values_and_resets_sample_baseline() -> None:
    live = Live()
    live.pyroclast("nano", {"decoding": True, "tokens_total": 12, "queued": 4})
    live.pyroclast("nano", None)
    assert not live.active
    assert live.monitors["nano"].queued is None
    assert "Stats unavailable" in rendered(lanes_view(live, 1, 80))
    panel = serve_activity(
        live, {"nano": "http://localhost:9"}, {"nano": 11}, 80, True, {}, chart=False
    )
    assert "Stats unavailable" in panel.plain and "Idle" not in panel.plain
    live.pyroclast("nano", {"decoding": True, "tokens_total": 400})
    assert live.active[0].rate == 0
    assert not live.monitors["nano"].stats_unavailable


def test_prompt_reuse_uses_last_completed_pyroclast_counts_and_read_time() -> None:
    live = Live()
    live.feed(
        "nano",
        "18:16:06Z read 120 of 1000 tokens in 0.50 s (conversation restored) | "
        "wrote 20 at 10 tok/s, 1.00 per pass, 85% of experts in VRAM | stop",
    )
    live.pyroclast(
        "nano",
        {
            "agents": [
                {
                    "slot": 0,
                    "state": "reading",
                    "prompt": 5500,
                    "read": 900,
                    "written": 0,
                }
            ]
        },
    )
    view = prompt_reuse(live, 108)
    assert view
    title, bar = view.plain.splitlines()
    assert "1,000 tokens" in title and "nano" in title and "240 t/s" in title
    assert "Reused  880  88.0%" in bar and "Fresh  120  12.0%" in bar
    assert len(bar) == 108
    assert bar.count("⣿") == round((bar.count("⣿") + bar.count("⣶")) * 0.88)


def test_prompt_reuse_skips_unavailable_metrics_and_queued_read_time() -> None:
    live = Live()
    live.feed("chat", "[strata] done: 10 tokens in 1 s (10 tok/s) (stop, cancel=False)")
    assert prompt_reuse(live, 120) is None
    for read, total in [(0, 0), (10, 5), (1, 100000)]:
        live.feed(
            "nano",
            f"18:16:06Z [0] read {read} of {total} tokens in 0.50 s | "
            "wrote 20 at 10 tok/s, 1.00 per pass, 85% of experts in VRAM | stop",
        )
        view = prompt_reuse(live, 120)
        if total <= 5:
            assert view is None
        else:
            assert view and "t/s" not in view.plain
            assert ">99.9%" in view.plain and "<0.1%" in view.plain


def test_overview_distinguishes_near_complete_reuse_from_full_reuse() -> None:
    live = Live()
    for i in range(4):
        live.feed(
            "nano",
            f"18:16:06Z read 10 of 29700 tokens in 0.09 s | wrote 20 at {120 + i} tok/s, 1.00 per pass, 93% of experts in VRAM | stop",
        )
    view = serve_activity(
        live, {"nano": "http://localhost:9"}, {"nano": 11}, 110, True, {}, chart=True
    )
    assert ">99%" in view.plain and "100%" not in view.plain
    assert "93%" in view.plain and "Last 4 replies" in view.plain
    assert max(map(len, view.plain.splitlines())) <= 110
