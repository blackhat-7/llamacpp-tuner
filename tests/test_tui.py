"""Tests for the terminal UI."""

import asyncio
import contextlib
import io
import json
import os
import signal
import sys

import pytest
from huggingface_hub import ModelInfo
from rich.console import Console
from textual.widgets import Input, OptionList, RichLog, Static

from llamacpp_tuner.live import Live, Pool
from llamacpp_tuner.profiles import load_profiles, write_profiles
from llamacpp_tuner.servers import LCT
from llamacpp_tuner.tui import (
    LctApp,
    bench_row,
    card_summary,
    pool_view,
    profile,
    recent_view,
    tiles,
    tools_view,
    video_command,
)

FAKE_SERVER = """
import time
print("main: server is listening on http://127.0.0.1:9", flush=True)
try:
    time.sleep(30)
except KeyboardInterrupt:
    pass
"""


async def until(pilot, condition) -> None:
    for _ in range(200):
        if condition():
            return
        await pilot.pause(0.05)
    raise AssertionError("condition never became true")


def text(app: LctApp, selector: str) -> str:
    console = Console(width=200, record=True, file=io.StringIO())
    console.print(app.query_one(selector, Static).content)
    return console.export_text()


def row(app: LctApp, selector: str, option_id: str) -> str:
    return str(app.query_one(selector, OptionList).get_option(option_id).prompt)


async def edit(pilot, app: LctApp, key: str, value: str) -> None:
    """Open a setting with enter, type a new value and press enter."""
    settings = app.query_one("#settings", OptionList)
    settings.focus()
    settings.highlighted = settings.get_option_index(key)
    await pilot.press("enter")
    app.query_one("#editor-input", Input).value = value
    await pilot.press("enter")
    await pilot.pause()


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    model = tmp_path / "model-Q4_K_M.gguf"
    model.write_bytes(b"x")
    monkeypatch.setenv("LCT_HOME", str(tmp_path))
    monkeypatch.setattr("llamacpp_tuner.tui.list_downloaded_models", lambda: [model])
    monkeypatch.setattr(
        "llamacpp_tuner.profiles.get_profiles_path", lambda: tmp_path / "aliases.toml"
    )
    yield model
    # Servers outlive the UI by design; do not let a failed test leak one.
    for state in (tmp_path / "servers").glob("*.json"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(json.loads(state.read_text())["pid"], signal.SIGKILL)


@pytest.mark.parametrize("width", [40, 80, 120])
def test_renders_every_page_at_common_widths(width, workspace):
    write_profiles({"mine": f"{workspace} --ctx 4096", "gone": "owner/repo --quant Q4"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(width, 40)) as pilot:
            assert "4096" in row(app, "#settings", "ctx")
            for key in "23451":
                await pilot.press(key)
                await pilot.pause()
            assert "model missing" in row(app, "#profiles", "gone")

    asyncio.run(run())


def test_profile_row_shows_parallel_slots(workspace):
    write_profiles(
        {
            "swarm": f"{workspace} --ctx 131072 --extra-args '-ngl all -np 5'",
            "solo": f"{workspace} --ctx 4096",
        }
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)):
            assert "128k ctx  5 slots" in row(app, "#profiles", "swarm")
            assert "slots" not in row(app, "#profiles", "solo")
            app.usage["swarm"] = (0.0, 0.0, 2**30, 2**30)
            app.render_profiles()
            assert "vram  1.0G  5 slots" in row(app, "#profiles", "swarm")

    asyncio.run(run())


def test_profile_list_fills_the_panel(workspace):
    write_profiles({f"p{i}": f"{workspace} --ctx 4096" for i in range(40)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 50)):
            panel = app.query_one("#profiles-column")
            assert app.query_one("#profiles").size.height == panel.content_size.height

    asyncio.run(run())


def test_tab_moves_between_panes_and_pages_switch_after_search(workspace):
    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("tab")
            assert app.focused is app.query_one("#settings")
            await pilot.press("tab")
            assert app.focused is app.query_one("#profiles")

            await pilot.press("2", "slash", "3")
            assert app.query_one("#repo", Input).value == "3"
            await pilot.press("escape", "3")
            assert app.page == "bench"

    asyncio.run(run())


def test_a_click_only_highlights_and_a_double_click_starts(monkeypatch, workspace):
    write_profiles({"a": str(workspace), "b": str(workspace)})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.click("#profiles", offset=(4, 1))
            await pilot.pause(0.3)
            assert app.selected_profile() == "b"
            assert not app.servers
            await pilot.click("#profiles", offset=(4, 1), times=2)
            await until(pilot, lambda: "b" in app.urls)
            await pilot.press("enter")
            await until(pilot, lambda: not app.servers)

    asyncio.run(run())


def test_enter_starts_and_stops_the_highlighted_profile(monkeypatch, workspace):
    write_profiles({"mine": str(workspace)})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("enter")
            await until(pilot, lambda: "mine" in app.urls)
            assert "● mine :9" in text(app, "#state")
            await pilot.press("enter")
            await until(pilot, lambda: "idle" in text(app, "#state"))
            assert not app.servers

    asyncio.run(run())


def test_ctrl_c_quits_even_from_a_text_field(workspace):
    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("2", "slash")
            assert isinstance(app.focused, Input)
            await pilot.press("ctrl+c")
            await until(pilot, lambda: not app.is_running)

    asyncio.run(run())


def test_quitting_leaves_the_server_and_a_new_ui_stops_it(monkeypatch, workspace):
    write_profiles({"mine": str(workspace)})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("enter")
            await until(pilot, lambda: "mine" in app.urls)
            pid = app.servers["mine"]
            await pilot.press("q")
        os.kill(pid, 0)  # still running

        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await until(pilot, lambda: "mine" in app.urls)
            assert "● mine :9" in text(app, "#state")
            await pilot.press("enter")
            await until(pilot, lambda: not app.servers)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    asyncio.run(run())


def test_switching_pages_from_settings_does_not_crash(workspace):
    write_profiles({"mine": str(workspace)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("tab", "2", "1", "tab", "3", "tab", "2")
            assert app.page == "download"

    asyncio.run(run())


def test_settings_edit_in_place_and_reject_unknown_models(workspace):
    write_profiles({"mine": f"{workspace} --ctx 4096"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await edit(pilot, app, "ctx", "8192")
            assert load_profiles() == {"mine": f"{workspace} --ctx 8192"}

            await edit(pilot, app, "name", "renamed")
            assert list(load_profiles()) == ["renamed"]

            await edit(pilot, app, "model", "nope.gguf")
            assert load_profiles() == {"renamed": f"{workspace} --ctx 8192"}
            assert app.edit_target is not None
            await pilot.press("escape")
            assert app.edit_target is None
            assert app.focused is app.query_one("#settings")

    asyncio.run(run())


def test_new_copies_the_profile_and_delete_needs_y(workspace):
    write_profiles({"mine": f"{workspace} --ctx 4096"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("n")
            await pilot.pause()
            assert load_profiles()["profile-1"] == f"{workspace} --ctx 4096"
            assert app.focused is app.query_one("#editor-input")

            await pilot.press("escape", "shift+tab", "d", "x")
            assert "profile-1" in load_profiles()
            await pilot.press("d", "y")
            assert list(load_profiles()) == ["mine"]

    asyncio.run(run())


def test_missing_model_is_kept_when_other_settings_change(workspace):
    write_profiles({"swift": "owner/repo --file m.gguf --ctx 4096"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await edit(pilot, app, "ctx", "8192")
            assert load_profiles() == {"swift": "owner/repo --file m.gguf --ctx 8192"}

    asyncio.run(run())


def test_search_shows_repo_details_and_downloads(monkeypatch, workspace):
    info = ModelInfo(
        id="owner/repo-GGUF",
        downloads=176256,
        likes=12,
        gguf={
            "architecture": "qwen35",
            "total": 27_000_000_000,
            "context_length": 262144,
        },
        siblings=[
            {"rfilename": "m-Q4_K_M.gguf", "size": 16 * 1024**3},
            {"rfilename": "mmproj-F16.gguf", "size": 1},
        ],
    )
    card = "# Title\n\nThis model is a small and fast fine-tune that answers questions well."
    monkeypatch.setattr("llamacpp_tuner.tui.search_repos", lambda query: [info])
    monkeypatch.setattr("llamacpp_tuner.tui.repo_details", lambda repo: (info, card))
    monkeypatch.setattr(
        "llamacpp_tuner.tui.LCT",
        [sys.executable, "-c", "import sys; print('pulled', *sys.argv[1:])"],
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("2", "slash", *"qwen")
            files = app.query_one("#files", OptionList)
            await until(pilot, lambda: files.option_count == 1)
            details = text(app, "#repo-info") + text(app, "#repo-summary")
            assert "176k downloads" in details and "qwen35 · 27B params" in details
            assert "small and fast fine-tune" in details

            await pilot.press("enter", "enter", "p", "enter")
            assert "press y to download m-Q4_K_M.gguf (16.0 GiB)" in text(app, "#hints")
            assert "download" not in app.procs
            await pilot.press("y")
            log = app.query_one("#log", RichLog)
            await until(pilot, lambda: any("pulled" in ln.text for ln in log.lines))
            output = "\n".join(line.text for line in log.lines)
            assert "pull owner/repo-GGUF --file m-Q4_K_M.gguf --no-mmproj" in output

    asyncio.run(run())


def test_card_summary_skips_html_headings_and_images():
    card = '<div align="center"><img src="x.png"/></div>\n\n# Name\n\n![b](c.png)\n\n'
    card += "**Name** is a [derivative](https://x) that uses fewer thinking tokens than its base."
    assert card_summary(card) == (
        "Name is a derivative that uses fewer thinking tokens than its base."
    )


def test_bench_row_names_prompt_generation_and_depth():
    result = {"model_filename": "/m/a.gguf", "n_depth": 0, "avg_ts": 911.04}
    result["stddev_ts"] = 2.3

    assert bench_row({**result, "n_prompt": 512, "n_gen": 0}) == (
        "a.gguf",
        "pp512",
        "911.0",
        "± 2.3",
    )
    depth = {**result, "n_prompt": 0, "n_gen": 128, "n_depth": 4096}
    assert bench_row(depth)[1] == "tg128 @ d4096"


def test_benchmark_settings_edit_and_results_stream(monkeypatch, workspace, tmp_path):
    fake = tmp_path / "llama-bench"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print('args', *sys.argv[1:], flush=True)\n"
        "print(json.dumps({'model_filename': 'm.gguf', 'n_prompt': 1024, 'n_gen': 0,"
        " 'n_depth': 0, 'avg_ts': 900.0, 'stddev_ts': 1.0}))\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr("llamacpp_tuner.tui.get_llama_binary", lambda name: fake)

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("3", "tab", "enter")
            app.query_one("#editor-input", Input).value = "1024"
            await pilot.press("enter", "shift+tab", "enter")
            await until(pilot, lambda: app.results and "bench" not in app.procs)
            assert app.results == [("m.gguf", "pp1024", "900.0", "± 1.0")]
            log = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "-p 1024" in log

    asyncio.run(run())


def test_enter_on_a_stack_starts_and_stops_all_of_it(monkeypatch, workspace):
    write_profiles({"a": str(workspace), "b": str(workspace)})
    (workspace.parent / "aliases.toml").write_text(
        (workspace.parent / "aliases.toml").read_text()
        + '[stacks]\nboth = ["a", "b"]\n'
    )
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 40)) as pilot:
            assert app.selected_profile() == "stack:both"
            await pilot.press("enter")
            await until(pilot, lambda: {"a", "b"} <= set(app.urls))
            assert "● 2 serving" in text(app, "#state")
            await pilot.press("enter")
            await until(pilot, lambda: not app.servers)

    asyncio.run(run())


def test_dragging_the_output_rule_resizes_the_log(workspace):
    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            log = app.query_one("#log")
            before = log.region.height
            await pilot.mouse_down("#splitter")
            await pilot.hover("#splitter", offset=(5, -10))
            await pilot.mouse_up("#splitter", offset=(5, -10))
            await pilot.pause()
            assert log.region.height > before + 5

    asyncio.run(run())


def test_running_servers_show_live_usage(monkeypatch, workspace):
    write_profiles({"mine": str(workspace)})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("enter")
            await until(pilot, lambda: "mine" in app.urls)
            app.measure()
            await pilot.pause()
            assert "cpu" in row(app, "#profiles", "mine")
            assert "ram" in text(app, "#meters")

    asyncio.run(run())


FAKE_STRATA = """
import time
print("ready: http://127.0.0.1:9/v1", flush=True)
print("[strata] reading the prompt: 9,000 of 12,000 tokens, 1 s so far", flush=True)
print("[strata] thinking: 120 of budget 16384 (max 32000) tokens, 61.5 tok/s, 3 s", flush=True)
time.sleep(1.5)
print("[strata] writing a tool call: bash: 300 of max 32768 tokens, 60.0 tok/s, 5 s", flush=True)
print("[strata] done: 320 tokens in 6 s (60.2 tok/s) (stop, cancel=False), expert cache 91.0% hit", flush=True)
try:
    time.sleep(30)
except KeyboardInterrupt:
    pass
"""


def test_live_page_shows_a_request_in_flight_then_served(monkeypatch, workspace):
    write_profiles({"mine": str(workspace)})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_STRATA]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("enter")
            await until(pilot, lambda: app.live.active)
            await pilot.press("5")
            app.live.sample()
            app.draw_live()
            assert "thinking" in text(app, "#lanes")
            assert "61.5" in text(app, "#lanes")
            assert not app.query_one("#log").display  # the page fills the screen
            await until(pilot, lambda: not app.live.active)
            app.draw_live()
            recent = text(app, "#recent")
            assert "read › think › bash" in recent and "91%" in recent
            assert "bash" in text(app, "#tools")
            assert "idle" in text(app, "#lanes")

    asyncio.run(run())


FAKE_PYROCLAST = """
import time
print("Pyroclast listening at http://127.0.0.1:9", flush=True)
try:
    time.sleep(30)
except KeyboardInterrupt:
    pass
"""


def test_pyroclast_decode_tile_keeps_last_tps_when_idle():
    live = Live()
    live.feed(
        "nano",
        "18:16:06Z read 10 of 10 tokens in 1.00 s | wrote 20 at 10.0 tok/s, "
        "1.00 per pass, 85% of experts in VRAM | stop",
    )

    tile = tiles(live, 0.0)["decode"]
    assert tile.title == "tok/s · last"
    assert tile.value == "10"


def test_pyroclast_tool_finish_is_not_an_error():
    live = Live()
    live.feed(
        "nano",
        "18:16:06Z read 10 of 10 tokens in 1.00 s | wrote 20 at 10.0 tok/s, "
        "1.00 per pass, 85% of experts in VRAM | tool_calls",
    )
    console = Console(width=120, record=True, file=io.StringIO())
    console.print(recent_view(live, 1))
    console.print(tools_view(live))

    shown = console.export_text()
    assert "read › tool" in shown and "tool_calls" in shown
    assert "✕" not in shown


def test_live_page_polls_pyroclast_stats(monkeypatch, workspace):
    write_profiles({"nano": f"{workspace} --backend pyroclast"})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_PYROCLAST]
    )
    calls = 0

    def status(url):
        nonlocal calls
        calls += 1
        return {"decoding": 1, "tokens_total": calls * 100}

    monkeypatch.setattr("llamacpp_tuner.tui.pyroclast.status", status)

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("1", "enter")
            await until(pilot, lambda: any(r.rate for r in app.live.active))
            await pilot.press("5")
            app.live.sample()
            app.draw_live()
            lanes = text(app, "#lanes")
            assert "nano" in lanes and "answering" in lanes
            assert "t/s" in lanes
            assert "No model server is running" not in lanes

    asyncio.run(run())


# Strata's /metrics, cut to what the context panel reads, and its engine's log lines.
STRATA_METRICS = {
    "engine": {"context": 262144},
    "live": {
        "slots": [
            {"state": "decoding", "prompt_tokens": 100747, "generated": 1253},
            {"state": "idle", "held_tokens": 98422},
        ]
    },
    "conversation_cache": {"budget_mib": 16384, "parked": 3, "bytes": 14388382168},
}
STRATA_ENGINE_LOG = """\
[strata] 2026-12-05 18:25:49 engine started: /data/strata-qwen4-gfx1100 --serve
strata serve: conversation cache: SSD tier in /data/conversation-spill/1-8f, up to 32768 MiB
strata serve: conversation cache: spilled 130888 tokens to the SSD tier (evicted from RAM, written in the background) in 5558.3 ms; on SSD 1, 1953 MiB
strata serve: conversation cache: could not read 135513 tokens back from the SSD tier (session file: not enough RAM to read it); the prompt is read again
"""


def test_live_page_shows_a_strata_servers_slots_and_kept_chats(
    monkeypatch, workspace, tmp_path
):
    log = tmp_path / "strata-qwen4.log"
    log.write_text(STRATA_ENGINE_LOG)
    config = tmp_path / "strata-qwen4.json"
    config.write_text(json.dumps({"log": str(log)}))
    write_profiles({"qwen4": f"{config} --backend strata"})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_STRATA]
    )
    asked = []
    monkeypatch.setattr(
        "llamacpp_tuner.backends.strata.status",
        lambda url: asked.append(url) or STRATA_METRICS,
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("5")
            app.draw_live()
            assert "A Strata server shows" in text(app, "#pool")
            await pilot.press("1", "enter")
            await until(pilot, lambda: "qwen4" in app.live.pools and asked)
            await pilot.press("5")
            app.draw_live()
            pool = text(app, "#pool")
            assert asked[0] == "http://127.0.0.1:9"
            assert "slot 0 writing" in pool and "102k of 262k tok" in pool
            assert "slot 1 idle" in pool and "98.4k of 262k tok" in pool
            assert "kept in RAM" in pool and "13.4 of 16 GiB · 3 chats" in pool
            assert "kept on SSD" in pool and "1.9 of 32 GiB · 1 chat" in pool
            assert "lost" in pool and "1 chats read again in full" in pool

    asyncio.run(run())


def test_the_context_panel_names_a_chat_on_the_solo_path():
    live = Live()
    live.pools["qwen4"] = Pool(
        context=262144, sessions=[("solo", "generating", 196794)]
    )
    console = Console(width=120, record=True, file=io.StringIO())
    console.print(pool_view(live))
    shown = console.export_text()

    assert "solo writing" in shown and "197k of 262k tok" in shown


def test_stack_members_are_nested_once_and_start_alone(monkeypatch, workspace):
    write_profiles({"a": str(workspace), "b": str(workspace), "solo": str(workspace)})
    (workspace.parent / "aliases.toml").write_text(
        (workspace.parent / "aliases.toml").read_text()
        + '[stacks]\nboth = ["a", "b"]\n'
    )
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 40)) as pilot:
            options = app.query_one("#profiles", OptionList)
            ids = [
                str(options.get_option_at_index(i).id)
                for i in range(options.option_count)
            ]
            assert "stack:both/a" in ids and "stack:both/b" in ids and "solo" in ids
            assert "a" not in ids  # only under its stack
            assert "└─" in row(app, "#profiles", "stack:both/b")

            await pilot.press("down")
            assert app.selected_profile() == "a"
            assert "Model" in row(app, "#settings", "model")
            await pilot.press("enter")
            await until(pilot, lambda: "a" in app.urls)
            assert "b" not in app.servers
            await pilot.press("enter")
            await until(pilot, lambda: not app.servers)

    asyncio.run(run())


def test_editing_a_profile_keeps_its_env_and_keep_awake_opt_out(workspace):
    write_profiles({"mine": f"{workspace} --ctx 4096 --env A=1 --no-keep-awake"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await edit(pilot, app, "ctx", "8192")
            assert load_profiles() == {
                "mine": f"{workspace} --ctx 8192 --env A=1 --no-keep-awake"
            }

    asyncio.run(run())


def test_video_command_follows_the_mode(tmp_path):
    values = {
        "mode": "make",
        "prompt": "a cat",
        "source": "",
        "photos": "a.png, b.png",
        "seconds": "8",
        "quality": "draft",
        "aspect": "9:16",
        "seed": "",
    }
    make = video_command(values)
    assert make[len(LCT) :] == ["video", "make", "a cat", "--quality", "draft"] + [
        "--photo",
        "a.png",
        "--photo",
        "b.png",
        "--seconds",
        "8",
        "--aspect",
        "9:16",
    ]
    edit = video_command(
        values | {"mode": "edit", "source": "s.mp4", "prompt": "@p.txt", "seed": "5"}
    )
    assert edit[edit.index("edit") :][:4] == ["edit", "s.mp4", "--prompt-file", "p.txt"]
    assert "--seconds" not in edit and edit[-2:] == ["--seed", "5"]
    upscale = video_command(
        values | {"mode": "upscale", "source": "s.mp4", "prompt": ""}
    )
    assert upscale[upscale.index("upscale") :] == ["upscale", "s.mp4"]
    with pytest.raises(ValueError, match="Pick a clip"):
        video_command(values | {"mode": "extend"})
    with pytest.raises(ValueError, match="prompt"):
        video_command(values | {"prompt": " "})


def test_video_page_makes_a_clip_and_lists_it(monkeypatch, workspace, tmp_path):
    library = tmp_path / "comfyui" / "data" / "output" / "video"
    fake = tmp_path / "fake_video.py"
    fake.write_text(
        "import pathlib, sys\n"
        f"out = pathlib.Path({str(library)!r}) / 'make_00001_.mp4'\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_bytes(b'mp4')\n"
        "print('Making a 5 s draft clip, seed 1…', flush=True)\n"
        "print('  step 2/4 (00:03)', flush=True)\n"
        "print(f'Saved: {out} (832x480, 5.2 s)', flush=True)\n"
    )
    commands = []

    def fake_command(values):
        commands.append(video_command(values))
        return [sys.executable, str(fake)]

    monkeypatch.setattr("llamacpp_tuner.tui.video_command", fake_command)
    monkeypatch.setattr("llamacpp_tuner.tui.probe", lambda path: (832, 480, 5.2))

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("4")
            assert "No clips yet" in str(
                app.query_one("#clips", OptionList).get_option_at_index(0).prompt
            )
            await pilot.press("tab")  # Make settings: open Quality and pick draft
            settings = app.query_one("#video-settings", OptionList)
            settings.highlighted = settings.get_option_index("quality")
            await pilot.press("enter")
            app.query_one("#editor-input", Input).value = "best"
            await pilot.press("enter")
            assert app.video["quality"] == "standard"  # rejected: not a quality
            app.query_one("#editor-input", Input).value = "draft"
            await pilot.press("enter")
            settings.highlighted = settings.get_option_index("prompt")
            await pilot.press("enter")
            app.query_one("#editor-input", Input).value = "a cat selling RAM"
            await pilot.press("enter")
            settings.highlighted = settings.get_option_index("run")
            await pilot.press("enter")
            await until(pilot, lambda: app.clips and "video" not in app.procs)
            assert app.clips[0].name == "make_00001_.mp4"
            assert "saved make_00001_.mp4" in text(app, "#video-status")
            assert commands[0][-6:] == [
                "--quality",
                "draft",
                "--seconds",
                "5",
                "--aspect",
                "16:9",
            ]
            # x on the new clip sets up an extension of it.
            await pilot.press("shift+tab", "x")
            assert app.video["mode"] == "extend" and app.video["source"].endswith(
                "make_00001_.mp4"
            )

    asyncio.run(run())


def test_profile_keeps_a_server_and_projector_that_are_missing_here():
    # A fresh clone has no builds yet; editing a profile must not drop them.
    details = profile(
        "model.gguf --server /not/built/llama-server --mmproj /not/here/mm.gguf"
    )

    assert details["model_tokens"][-2:] == ["--server", "/not/built/llama-server"]
    assert details["mmproj_tokens"][:2] == ["--mmproj", "/not/here/mm.gguf"]
