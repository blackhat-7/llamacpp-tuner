"""Tests for the terminal UI."""

import asyncio
import contextlib
import io
import json
import os
import signal
import sys

import pytest
from rich.color import ColorSystem
from rich.console import Console
from textual.widgets import Input, OptionList, Static, Tab

from llamacpp_tuner.boards import client
from llamacpp_tuner.live import Live, Pool
from llamacpp_tuner.profiles import load_profiles, write_profiles
from llamacpp_tuner.servers import GPU
from llamacpp_tuner.tui import THEME, LctApp, profile
from llamacpp_tuner.tui_live import pool_view, recent_view, tiles, tools_view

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


def rendered(app: LctApp, selector: str) -> str:
    """Read the visible rows after Textual wraps and clips the widget."""
    widget = app.query_one(selector)
    assert widget.display
    lines = widget.render_lines(widget.outer_size.region)
    return "\n".join(line.text for line in lines)


def row(app: LctApp, selector: str, option_id: str) -> str:
    return str(app.query_one(selector, OptionList).get_option(option_id).prompt)


async def edit(pilot, app: LctApp, key: str, value: str) -> None:
    """Open a setting with enter, type a new value and press enter."""
    settings = app.query_one("#settings", OptionList)
    if app.focused is not settings:
        await pilot.press("tab")
    assert app.focused is settings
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


def test_terminal_background_and_safe_highlight_in_256_colors(monkeypatch, workspace):
    monkeypatch.delenv("NO_COLOR", raising=False)
    write_profiles({"one": str(workspace), "two": str(workspace)})
    assert THEME.ansi
    assert THEME.background == THEME.surface == THEME.panel == "ansi_default"

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            area = app.query_one("#profiles").content_region
            for x, y in [(0, 0), (area.x, area.bottom - 1)]:
                color = app.screen.get_style_at(x, y).bgcolor
                assert color is not None and color.is_default
            # Kitty's Kanagawa Dragon maps these near-black slots to tan.
            await pilot.hover("#profiles", offset=(4, 1))
            await pilot.pause()
            for y in (area.y, area.y + 1):
                highlight = app.screen.get_style_at(area.x, y).bgcolor
                assert highlight is not None and not highlight.is_default
                assert highlight.downgrade(ColorSystem.EIGHT_BIT).number not in (16, 17)

    asyncio.run(run())


@pytest.mark.parametrize("width", [40, 80, 120])
def test_renders_every_page_at_common_widths(width, workspace):
    write_profiles({"mine": f"{workspace} --ctx 4096", "gone": "owner/repo --quant Q4"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(width, 40)) as pilot:
            assert [tab.id for tab in app.query(Tab)] == ["serve", "live", "boards"]
            assert app.query_one("#catalog").display
            assert not app.query_one("#inspector").display
            assert not app.query_one("#log").display
            await pilot.press("tab")
            assert app.query_one("#inspector").display
            assert "4096" in row(app, "#settings", "ctx")
            assert app.focused is app.query_one("#settings")
            await pilot.press("2")
            assert app.page == "live"
            await pilot.press("1")
            assert app.page == "serve"
            assert app.query_one("#catalog").display
            assert "model missing" in row(app, "#profiles", "gone")

    asyncio.run(run())


@pytest.fixture
def board_machine(monkeypatch, workspace):
    cards = [
        GPU("RX 7900 XTX", 87, 69, 19 << 30, 24 << 30),
        GPU("RTX 4070", 43, 56, 8 << 30, 12 << 30),
    ]
    hardware = {
        "gpus": [{"name": card.name, "vram": card.total / 2**30} for card in cards],
        "ram": 96,
    }
    monkeypatch.setattr("llamacpp_tuner.servers.gpus", lambda: cards)
    monkeypatch.setattr(client, "machine", lambda: hardware)
    return hardware


def test_board_resize_and_comparison_keep_the_selected_recipe(board_machine):
    answer = client.results(board_machine)
    second = answer["rows"][1]

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.press("3")
            rows = app.query_one("#board-rows", OptionList)
            await until(pilot, lambda: rows.option_count == answer["total"])
            assert app.focused is rows
            assert "Publisher" in rendered(app, "#board-columns")
            await pilot.press("j", "p")
            assert f"vs {second['id']}" in text(app, "#board-decision")
            for width in (80, 40):
                await pilot.resize_terminal(width, 24)
                await pilot.pause()
                assert rows.highlighted == 1
                header = rendered(app, "#board-columns")
                body = rendered(app, "#board-rows")
                selected = next(
                    line
                    for line in body.splitlines()
                    if second["recipe"]["quant"] in line
                )
                assert header.index("Fit") == selected.index(second["fit"])
                assert "p compare" in rendered(app, "#hints")
                if width == 80:
                    assert second["recipe"]["engine"] in selected
                    assert second["evidence"] in selected
                else:
                    assert len(rendered(app, "#meters").splitlines()) == 6
            await pilot.press("p")
            assert "vs " not in text(app, "#board-decision")
            assert rows.highlighted == 1
            await pilot.press("1")
            assert app.focused is app.query_one("#profiles")

    asyncio.run(run())


def test_board_search_and_scrollable_evidence(board_machine):
    answer = client.results(board_machine, search="muse")
    recipe = next(r["recipe"] for r in answer["rows"] if r["id"] == "muse-glimmer15")

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(40, 24)) as pilot:
            await pilot.press("3")
            rows = app.query_one("#board-rows", OptionList)
            await until(pilot, lambda: rows.option_count > 0)
            await pilot.press("slash", *"muse", "enter")
            assert [option.id for option in rows.options] == [
                r["id"] for r in answer["rows"]
            ]
            assert answer["pick"] is None and answer["shortlist"]
            decision = text(app, "#board-decision")
            assert answer["reason"] in decision
            assert "◆" not in decision and "Trials" in decision
            rows.highlighted = rows.get_option_index(recipe["id"])
            await pilot.press("enter")
            info = app.query_one("#board-info")
            assert app.focused is info
            report = text(app, "#board-report")
            assert recipe["source"] in report and recipe["draft"]["file"] in report
            assert "submitted" in report and "Capped" in report
            assert answer["next_test"] in report
            await pilot.press("end")
            await until(pilot, lambda: info.scroll_y > 0)
            await pilot.press("escape")
            assert app.focused is rows and rows.option_count == answer["total"]
            await pilot.press("escape", "slash", "q", "3", "m", "p", "enter")
            assert app.page == "boards"
            assert "No matches" in rendered(app, "#board-rows")
            assert not text(app, "#board-detail").strip()
            await pilot.press("escape")
            assert rows.option_count == client.results(board_machine)["total"]

    asyncio.run(run())


def test_board_filters_match_the_shared_ranking(board_machine):
    query = {
        "task": "chat",
        "context": 32768,
        "reply_tokens": 8192,
        "agents": 2,
        "min_tps": 15,
        "tags": ["chat"],
    }

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("3")
            rows = app.query_one("#board-rows", OptionList)
            await until(pilot, lambda: rows.option_count > 0)
            await pilot.press("t", "x", "b", "g", "v", "f")
            filters = rendered(app, "#board-filters")
            assert "32,768" in filters and "≥15" in filters and "f chat" in filters
            assert "8,192 reply" in filters
            assert "Target" in rendered(app, "#board-columns")
            assert "unknown" in rendered(app, "#board-rows")
            await pilot.press("enter")
            report = text(app, "#board-report")
            assert "32,768 input + 8,192 reply = 40,960 tokens" in report
            assert "Performance target   unknown" in report
            await pilot.press("escape")
            for hardware in (board_machine, {}):
                answer = client.results({**query, **hardware})
                assert rows.highlighted == 0
                assert [o.id for o in rows.options] == [r["id"] for r in answer["rows"]]
                assert answer["reason"] in text(app, "#board-decision")
                await pilot.press("m")

    asyncio.run(run())


def test_board_hardware_error_still_allows_browsing(board_machine):
    board_machine["gpus"][0]["vram"] = 0

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("3")
            await until(pilot, lambda: "Press m" in text(app, "#board-decision"))
            rows = app.query_one("#board-rows", OptionList)
            assert not rows.option_count
            await pilot.press("m")
            assert "BROWSE" in text(app, "#board-decision")
            assert rows.option_count

    asyncio.run(run())


def test_board_shorter_input_keeps_reply_reserve_and_speed(board_machine):
    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("3")
            rows = app.query_one("#board-rows", OptionList)
            await until(pilot, lambda: rows.option_count > 0)
            await pilot.press("b", "v", *("x",) * 6)
            filters = rendered(app, "#board-filters")
            assert "262,144 in" in filters and "8,192 reply" in filters
            assert "No verified winner" in text(app, "#board-decision")
            await pilot.press("x", "x")
            assert "1,048,576 in" in rendered(app, "#board-filters")
            decision = rendered(app, "#board-decision")
            assert (
                "INSUFFICIENT" in decision and "u Use 253,952 input tokens" in decision
            )
            await pilot.press("u")
            filters = rendered(app, "#board-filters")
            assert (
                "253,952 in" in filters
                and "8,192 reply" in filters
                and "≥15" in filters
            )
            assert "◆" not in rendered(app, "#board-rows")
            assert "No verified winner" in rendered(app, "#board-decision")
            await pilot.press("x")
            assert "258,048 in" in rendered(app, "#board-filters")

    asyncio.run(run())


@pytest.mark.parametrize("size", [(80, 24), (140, 45)])
def test_both_pages_show_both_gpus(size, monkeypatch, workspace):
    cards = [
        GPU("RX 7900 XTX", 87, 69, 19 << 30, 24 << 30),
        GPU("RTX 4070", 43, 56, 8 << 30, 12 << 30),
    ]
    monkeypatch.setattr("llamacpp_tuner.servers.gpus", lambda: cards)

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=size) as pilot:
            await until(pilot, lambda: app.gpus == cards)
            for key in ("1", "2"):
                await pilot.press(key)
                meters = rendered(app, "#meters")
                assert "RX 7900 XTX" in meters and "87%" in meters and "69°C" in meters
                assert "RTX 4070" in meters and "43%" in meters and "56°C" in meters
                assert "19.0 / 24.0 GiB" in meters and "8.0 / 12.0 GiB" in meters

    asyncio.run(run())


def test_comfyui_profiles_are_hidden_and_preserved_on_save(workspace):
    video = "path/to/data --backend comfyui --port 8188"
    write_profiles({"studio": video, "mine": str(workspace)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            profiles = app.query_one("#profiles", OptionList)
            assert [o.id for o in profiles.options if o.id] == ["mine"]
            await edit(pilot, app, "ctx", "8192")
            assert load_profiles() == {
                "studio": video,
                "mine": f"{workspace} --ctx 8192",
            }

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
        async with app.run_test(size=(100, 50)) as pilot:
            panel = app.query_one("#profiles-column")
            profiles = app.query_one("#profiles", OptionList)
            assert profiles.size.height == panel.content_size.height
            await pilot.press("end")
            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            assert app.selected_profile() == "p39"
            assert profiles.scroll_y == profiles.max_scroll_y > 0

    asyncio.run(run())


def test_compact_navigation_and_filter(workspace):
    write_profiles({"alpha": str(workspace), "q2": f"{workspace} --ctx 8192"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(80, 24)) as pilot:
            profiles = app.query_one("#profiles", OptionList)
            assert app.selected_profile() == "alpha"
            await pilot.press("s")
            assert [o.id for o in profiles.options if o.id] == ["alpha", "q2"]
            await pilot.press("j")
            assert app.selected_profile() == "q2"
            assert "8192" in row(app, "#settings", "ctx")
            await pilot.press("k")
            assert app.selected_profile() == "alpha"
            await pilot.press("tab")
            assert app.focused is app.query_one("#settings")
            await pilot.press("tab")
            assert app.focused is app.query_one("#profiles")

            await pilot.press("slash", "q", "2")
            assert app.page == "serve"
            assert app.query_one("#filter", Input).value == "q2"
            assert [o.id for o in profiles.options if o.id] == ["q2"]
            assert app.selected_profile() == "q2"
            await pilot.press("x")
            assert not app.selected_profile()
            assert "No matches" in str(profiles.get_option_at_index(0).prompt)
            await pilot.press("escape")
            assert app.focused is profiles
            assert [o.id for o in profiles.options if o.id] == ["alpha", "q2"]
            await pilot.press("2")
            assert app.page == "live"

    asyncio.run(run())


def test_exact_search_prefers_profile_and_stack_names_over_partial_matches(workspace):
    write_profiles({"Nano": str(workspace), "embed": str(workspace)})
    path = workspace.parent / "aliases.toml"
    path.write_text(
        path.read_text()
        + '[stacks]\nlocal-chat = ["Nano", "embed"]\nlocal = ["embed"]\n'
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            assert app.selected_profile() == "stack:local-chat"
            await pilot.press("slash", *"nano", "enter", "w")
            assert app.selected_profile() == "Nano"
            assert app.clipboard == "lct up Nano"
            await pilot.press("up")
            assert app.selected_profile() == "stack:local-chat"
            await pilot.press("escape", "slash", *"local", "enter")
            assert app.selected_profile() == "stack:local"

    asyncio.run(run())


@pytest.mark.parametrize("width", [40, 80])
def test_compact_preview_shows_the_port_conflict(width, workspace):
    write_profiles(
        {"mistral-nano-pyroclast": str(workspace), "muse-glimmer15": str(workspace)}
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(width, 24)) as pilot:
            app.servers["mistral-nano-pyroclast"] = os.getpid()
            await pilot.press("down")
            assert "Same port as mistral-nano-pyroclast" in rendered(app, "#preview")

    asyncio.run(run())


def test_local_only_filters_whole_stacks_and_preserves_selection(workspace):
    write_profiles({"local": str(workspace), "missing": "owner/repo --quant Q4"})
    path = workspace.parent / "aliases.toml"
    path.write_text(path.read_text() + '[stacks]\ncombo = ["local","missing"]\n')

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(140, 48)) as pilot:
            profiles = app.query_one("#profiles", OptionList)
            await pilot.press("w")
            assert app.clipboard == "lct up combo"
            assert "Missing model" in text(app, "#preview")
            await pilot.press("a")
            assert [o.id for o in profiles.options] == ["local"]
            await pilot.click("#preview")
            assert app.clipboard == "lct up local"
            await pilot.press("escape")
            assert app.selected_profile() == "local"
            assert profiles.option_count == 3
            assert not app.servers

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
            await pilot.press("w")
            assert app.clipboard == "lct down mine"
            await pilot.press("c")
            assert app.clipboard == "http://127.0.0.1:9"
            await pilot.press("enter")
            await until(pilot, lambda: "idle" in text(app, "#state"))
            assert not app.servers

    asyncio.run(run())


def test_ctrl_c_quits_even_from_a_text_field(workspace):
    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("slash")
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
            await pilot.press("tab", "2", "1", "tab", "2")
            assert app.page == "live"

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


def test_profile_actions_keep_changes_from_another_session(workspace):
    write_profiles({"mine": "original.gguf"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            write_profiles({"mine": "updated.gguf"})
            await edit(pilot, app, "port", "8000")
            assert load_profiles() == {"mine": "updated.gguf"}
            assert app.profiles["mine"]["model"] == "updated.gguf"
            await pilot.press("escape", "d")
            assert app.pending
            write_profiles({"mine": "latest.gguf"})
            await pilot.press("y")
            assert load_profiles() == {"mine": "latest.gguf"}
            write_profiles({"mine": "video --backend comfyui", "other": "alt.gguf"})
            await pilot.press("n")
            assert app.edit_target is None
            assert load_profiles() == {
                "mine": "video --backend comfyui",
                "other": "alt.gguf",
            }

    asyncio.run(run())


def test_refresh_during_an_edit_cannot_change_a_different_profile(workspace):
    write_profiles({"mine": "original.gguf", "other": "other.gguf"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            app.open_editor("port", "Port", "8000")
            write_profiles({"other": "other.gguf"})
            app.refresh_profiles()
            await pilot.press("enter")
            assert load_profiles() == {"other": "other.gguf"}

    asyncio.run(run())


def test_external_start_prevents_rename_and_delete(workspace, monkeypatch):
    write_profiles({"mine": str(workspace)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            await pilot.press("d")
            monkeypatch.setattr("llamacpp_tuner.servers.running", lambda: {"mine": 12})
            await pilot.press("y")
            assert load_profiles() == {"mine": str(workspace)}
            assert not app.save_setting("name", "renamed")

    asyncio.run(run())


def test_changing_projectors_keeps_the_offload_setting(workspace):
    first, second = [workspace.parent / f"mmproj-{i}.gguf" for i in range(2)]
    first.touch()
    second.touch()
    write_profiles({"mine": f"{workspace} --mmproj {first} --no-mmproj-offload"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test():
            app.projectors[second.name] = second
            assert app.save_setting("mmproj", second.name)
            assert load_profiles() == {
                "mine": f"{workspace} --mmproj {second} --no-mmproj-offload"
            }
            assert app.save_setting("mmproj", "none")
            assert load_profiles() == {"mine": f"{workspace} --no-mmproj"}

    asyncio.run(run())


def test_missing_model_is_kept_when_other_settings_change(workspace):
    write_profiles({"swift": "owner/repo --file m.gguf --ctx 4096"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await edit(pilot, app, "ctx", "8192")
            assert load_profiles() == {"swift": "owner/repo --file m.gguf --ctx 8192"}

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
            assert not log.display
            await pilot.press("o")
            assert log.display
            before = log.region.height
            await pilot.mouse_down("#splitter")
            await pilot.hover("#splitter", offset=(5, -10))
            await pilot.mouse_up("#splitter", offset=(5, -10))
            await pilot.pause()
            assert log.region.height > before + 5
            await pilot.press("o")
            assert not log.display
            await pilot.press("o")
            assert log.display

    asyncio.run(run())


def test_running_servers_show_live_usage(monkeypatch, workspace):
    write_profiles({"mine": str(workspace), "other": str(workspace)})
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(120, 40)) as pilot:
            assert "No servers running" in text(app, "#activity")
            await pilot.press("enter")
            await until(pilot, lambda: "http://127.0.0.1:9" in text(app, "#activity"))
            assert "mine" in app.urls
            app.measure()
            await pilot.pause()
            assert "cpu" in row(app, "#profiles", "mine")
            assert "ram" in text(app, "#meters")
            await pilot.press("down")
            assert app.selected_profile() == "other"
            await pilot.click("#activity")
            assert app.selected_profile() == "mine"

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
            await pilot.press("2")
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
            await pilot.press("2")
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
            await pilot.press("2")
            app.draw_live()
            assert not app.query_one("#pool").display
            assert "Waiting for server activity" in text(app, "#lanes")
            await pilot.press("1", "enter")
            await until(pilot, lambda: "qwen4" in app.live.pools and asked)
            await pilot.press("2")
            app.draw_live()
            assert app.query_one("#pool").display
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


def test_stack_and_profile_views_and_starting_a_single_member(monkeypatch, workspace):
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

            def ids():
                return [o.id for o in options.options if o.id]

            assert ids() == ["stack:both", "a", "b", "solo"]
            await pilot.press("s")
            assert ids() == ["a", "b", "solo"]
            await pilot.press("s")
            assert ids() == ["stack:both"]
            await pilot.press("s")
            assert ids() == ["stack:both", "a", "b", "solo"]
            await pilot.click("#stacks-scope")
            assert ids() == ["stack:both"]
            await pilot.press("escape")
            assert ids() == ["stack:both", "a", "b", "solo"]
            await pilot.press("tab")
            members = app.query_one("#settings", OptionList)
            assert [o.id for o in members.options if o.id] == ["a", "b"]
            await pilot.press("down", "enter")
            assert app.selected_profile() == "b"
            assert app.focused is options
            assert not app.servers
            await pilot.press("up")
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


def test_profile_keeps_a_server_and_projector_that_are_missing_here():
    # A fresh clone has no builds yet; editing a profile must not drop them.
    details = profile(
        "model.gguf --server /not/built/llama-server --mmproj /not/here/mm.gguf"
    )

    assert details["model_tokens"][-2:] == ["--server", "/not/built/llama-server"]
    assert details["mmproj_tokens"][:2] == ["--mmproj", "/not/here/mm.gguf"]


def test_wide_overview_can_collapse_without_changing_the_target(workspace):
    write_profiles({"nano": str(workspace), "other": str(workspace)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test(size=(132, 44)) as pilot:
            app.servers["nano"] = os.getpid()
            app.urls["nano"] = "http://127.0.0.1:9"
            for i in range(8):
                app.live.feed(
                    "nano",
                    f"18:16:06Z read 120 of 1000 tokens in 0.50 s | wrote 20 at {100 + i} tok/s, 1.00 per pass, 85% of experts in VRAM | stop",
                )
            app.draw_live()
            await pilot.pause()
            full = rendered(app, "#activity")
            assert "Last 8 replies" in full and "Peak 107 t/s" in full
            assert "88%" in full and "85%" in full
            profiles = app.query_one("#profiles")
            height = profiles.size.height
            await pilot.press("down", "space")
            assert app.selected_profile() == "other"
            assert profiles.size.height > height
            assert "Last 8 replies" not in rendered(app, "#activity")
            await pilot.press("space")
            assert "Last 8 replies" in rendered(app, "#activity")
            assert app.selected_profile() == "other"

    asyncio.run(run())


def test_duplicate_names_and_backend_survive_model_change(tmp_path):
    for owner in ("one", "two"):
        folder = tmp_path / "models" / owner
        folder.mkdir(parents=True)
        (folder / "m.gguf").touch()
    write_profiles({"chat": "one --file m.gguf --backend pyroclast --port 8081"})

    async def run() -> None:
        app = LctApp()
        async with app.run_test():
            assert list(app.models) == ["one/m.gguf", "two/m.gguf"]
            assert app.profiles["chat"]["model"] == "one/m.gguf"
            assert app.save_setting("model", "two/m.gguf")
            assert app.profiles["chat"]["model"] == "two/m.gguf"
            assert (
                load_profiles()["chat"]
                == f"{tmp_path}/models/two/m.gguf --backend pyroclast --port 8081"
            )

    asyncio.run(run())


def test_broken_profile_does_not_hide_valid_neighbor(workspace):
    write_profiles({"bad": "broken --unknown", "good": str(workspace)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test():
            assert app.selected_profile() == "good"
            assert not app.save_setting("port", "65536")
            assert load_profiles() == {
                "bad": "broken --unknown",
                "good": str(workspace),
            }

    asyncio.run(run())


def test_refresh_loads_external_edits_models_and_running_profiles(
    tmp_path, monkeypatch
):
    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            assert not app.profiles
            model = tmp_path / "models/m.gguf"
            model.touch()
            write_profiles({"chat": str(model)})
            monkeypatch.setattr("llamacpp_tuner.servers.running", lambda: {"chat": 123})
            followed = []
            monkeypatch.setattr(
                app, "follow_server", lambda name, pid: followed.append((name, pid))
            )
            await pilot.press("f5")
            assert followed == [("chat", 123)]
            assert app.models == {"m.gguf": model}
            assert not app.profiles["chat"]["missing"]

    asyncio.run(run())


def test_pyroclast_profile_ignores_unselected_repository_projectors(tmp_path):
    repo = tmp_path / "models/org%2Fm"
    repo.mkdir(parents=True)
    for name in ["m-Q8.gguf", "mmproj-F16.gguf", "mmproj-Q8.gguf"]:
        (repo / name).touch()
    details = profile("org/m -q Q8 --backend pyroclast")
    assert not details["missing"] and details["mmproj"] == "none"


def test_launch_requires_review_after_a_profile_changes(workspace, monkeypatch):
    write_profiles({"chat": str(workspace)})
    starts = []
    monkeypatch.setattr(LctApp, "start_server", lambda app, name: starts.append(name))

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            write_profiles({"chat": "changed.gguf"})
            await pilot.press("enter")
            assert not starts
            assert app.profiles["chat"]["model"] == "changed.gguf"
            await pilot.press("enter")
            assert starts == ["chat"]

    asyncio.run(run())
