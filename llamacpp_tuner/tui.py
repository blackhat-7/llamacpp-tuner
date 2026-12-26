"""Terminal UI for serving models and monitoring requests."""

import asyncio
import contextlib
import json
import os
import re
import shlex
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.suggester import SuggestFromList
from textual.theme import Theme
from textual.widgets import (
    ContentSwitcher,
    Input,
    Label,
    OptionList,
    RichLog,
    Static,
    Tab,
    Tabs,
)
from textual.widgets.option_list import Option

from llamacpp_tuner import servers
from llamacpp_tuner.backends import pyroclast, strata
from llamacpp_tuner.backends.llama import pick_projector
from llamacpp_tuner.cache import get_profiles_path
from llamacpp_tuner.cli import serve
from llamacpp_tuner.downloader import (
    list_downloaded_models,
    resolve_model,
    resolve_repository,
)
from llamacpp_tuner.live import Live, Pool
from llamacpp_tuner.profiles import (
    ProfileError,
    load_profiles,
    load_stacks,
    write_profiles,
)
from llamacpp_tuner.servers import interrupt
from llamacpp_tuner.tui_live import (
    ACCENT,
    BAD,
    EDGE,
    GOOD,
    LIVE_CSS,
    MEDIA,
    MUTED,
    NUMBER,
    SOFT,
    WARN,
    draw_live,
    live_page,
    recent_view,
    serve_activity,
    tools_view,
)

CAP = "#2c2926"
THEME = Theme(
    name="lct",
    primary=ACCENT,
    accent=ACCENT,
    foreground=SOFT,
    ansi=True,
    background="ansi_default",
    surface="ansi_default",
    panel="ansi_default",
    variables={
        "ansi-background": "ansi_default",
        "ansi-foreground": SOFT,
        "edge": EDGE,
        "muted": MUTED,
        "number": NUMBER,
        "media": MEDIA,
        "raised": CAP,
        "selected": "#423c32",
    },
    success=GOOD,
    warning=WARN,
    error=BAD,
    dark=True,
)

CSS = (
    LIVE_CSS
    + """
Screen { padding: 0 1; }
* { scrollbar-size-vertical: 1; scrollbar-background: transparent; scrollbar-color: $edge; }
#top { height: 3; align-vertical: middle; }
#title { width: 11; height: 1; }
#logo { display: none; }
.-wide #top { height: 5; padding: 1 1; }
.-wide Tabs, .-wide #state { margin-top: 1; }
.-wide #preview { padding: 0 2; max-height: 5; margin-bottom: 1; }
.-wide #library { border-bottom: solid $edge; height: 2; }
.-wide #columns { color: $muted; }
.-wide #title { display: none; }
.-wide #logo { display: block; width: 22; height: 3; }
.-wide #meters { height: 2; }

.-wide #activity { padding: 0 2; }
.-wide #state { padding-right: 1; }

.-wide #hints { margin-bottom: 1; }

#state { width: 1fr; text-align: right; height: 1; text-overflow: ellipsis; text-wrap: nowrap; }
Tabs { height: 1; width: 25; }
Tabs Underline { display: none; }
Tabs Tab { padding: 0 2; color: $muted; }
Tabs Tab.-active { background: $raised; color: $accent; text-style: bold; }
#meters { height: 1; padding: 0 1; margin-bottom: 1; text-wrap: nowrap; }
ContentSwitcher { height: 1fr; }
#activity { height: auto; padding: 0 1; border-left: thick $success; margin-bottom: 1; }
#activity:hover { border-left: thick $accent; }
#library { height: 1; padding-left: 1; margin-bottom: 1; }
.scope { width: auto; padding: 0 1; color: $muted; margin-right: 1; }
.scope:hover { color: $accent; }
.scope.-chosen { background: $raised; color: $accent; text-style: bold; }
#scope-help { width: 1fr; text-align: right; color: $muted; padding-right: 1; }
#columns { color: $muted; height: 1; padding: 0 1; text-wrap: nowrap; }
#preview { height: auto; max-height: 3; padding: 0 1; border-left: thick $accent; margin-top: 1; }
#history { height: 9; margin-top: 1; display: none; }
#history.-available { display: block; }
#history Static { border-top: solid $edge; border-title-color: $accent; padding: 0 1; }
#last-requests { width: 2fr; margin-right: 2; }
#finishes { width: 1fr; }
#inspector { display: none; width: 45%; margin-left: 1; border-left: thick $accent; }
.-details #inspector { display: block; }
.-details #preview { display: none; }
.-short #activity, .-short #library, .-short #preview { margin: 0; }
.-short #preview { max-height: 1; }
.-narrow #scope-help, .-narrow #available { display: none; }
.-narrow #inspector { width: 100%; margin: 0; }
.-narrow .scope { margin: 0; }

.heading { height: 1; background: $raised; padding: 0 1; color: $muted; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis; }
#catalog:focus-within .heading, #inspector:focus-within .heading { color: $accent; }
#summary { height: auto; max-height: 4; padding: 1 1 0 1; }
#settings { margin-top: 1; }
#resources { height: auto; margin: 0 1 1 1; }
.-short #resources { margin: 0 1; }
#settings { text-wrap: wrap; }
OptionList, OptionList:focus { border: none; background: transparent; padding: 0 1; height: 1fr; text-wrap: nowrap; text-overflow: ellipsis; background-tint: transparent; }
OptionList > .option-list--option-highlighted { background: #2c2926; text-style: none; }
OptionList:focus > .option-list--option-highlighted { background: $selected; color: $foreground; text-style: bold; }
OptionList > .option-list--option-hover { background: #2c2926; }
Input, Input:focus { border: none; height: 1; padding: 0 1; background: $selected; width: 1fr; }
#filter, #editor { display: none; }
#filter.-open, #editor.-open { display: block; }
#editor { height: 3; padding: 1; background: $panel; }
#editor Label { width: auto; color: $accent; text-style: bold; padding-right: 2; }
#log { height: 10; max-height: 45%; background: $surface; padding: 0 1; }

#splitter { height: 1; margin-top: 1; color: $muted; background: $raised; padding: 0 1; }
#splitter:hover { color: $accent; }
#hints { height: 1; margin-top: 1; text-wrap: nowrap; }
.-live #log, .-live #splitter, .-hidden-log #log, .-hidden-log #splitter { display: none; }
.-short #log { height: 3; }
.-short #meters, .-short #profiles-column, .-short #settings, .-short #splitter, .-short #hints { margin: 0; }
.-short #summary { padding: 0 1; max-height: 2; }
.-short #top { height: 1; }
.-short #editor { height: 1; padding: 0; }
.-narrow #catalog { margin: 0; }
.-narrow.-details #catalog { display: none; }

.-narrow #title { width: 7; }
.-narrow #meters { padding: 0; }
"""
)
SETTINGS = {
    "name": "Name",
    "model": "Model",
    "mmproj": "Projector",
    "ctx": "Context",
    "host": "Host",
    "port": "Port",
    "extra": "Extra args",
}
DEFAULTS = {"ctx": "model default", "host": "127.0.0.1", "port": "8080"}


def tokens(count: int | None) -> str:
    return (
        f"{count // 1024}k" if count and count % 1024 == 0 else str(count or "default")
    )


def hint_line(keys: str) -> Text:
    """Render 'enter start  e edit' as key caps followed by what they do."""
    text = Text()
    for part in keys.split("  "):
        key, _, label = part.partition(" ")
        text.append(f" {key} ", style=f"bold {ACCENT} on {CAP}")
        text.append(f" {label} ", style=MUTED)
    return text


def hardware_meters(system: dict[str, int], cpu: float, width: int, wide: bool) -> Text:
    """Use a shared scale for each resource and show memory in GiB."""
    labels = Text()
    bars = Text()
    devices = ["cpu", "ram"]
    if "vram_total" in system:
        devices.extend(["gpu", "vram"])
    cell = (width + 3) // len(devices) - 3
    for name, colour in zip(
        devices, (ACCENT, NUMBER, "#96c6be", "#91b6cb"), strict=False
    ):
        if name in ("cpu", "gpu"):
            percent = cpu if name == "cpu" else system["gpu_busy"]
            temp = system.get(name + "_temp")
            detail = f"{temp}°C" if temp is not None else ""
            if temp is not None and temp >= (90 if name == "cpu" else 100):
                colour = BAD
        else:
            used, total = system[name + "_used"], system[name + "_total"]
            percent = 100 * used / total
            detail = f"{used / 2**30:.1f} / {total / 2**30:.1f} GiB"
        value = f"{percent:.0f}%"
        if labels:
            labels.append("   " if cell >= 10 else " ")
            bars.append("   ")
        if cell < 10:
            labels.append(name + " ", style=MUTED).append(value, style=colour)
            continue
        block = Text.assemble((name + " ", f"bold {colour}"), (value, f"bold {SOFT}"))
        if wide:
            if block.cell_len + len(detail) < cell:
                block.pad_right(cell - block.cell_len - len(detail))
                block.append(detail, style=MUTED)
            length = cell
        else:
            length = cell - block.cell_len - 1
        fill = min(length, max(0, round(percent * length / 100)))
        gauge = Text.assemble(("▰" * fill, colour), ("▱" * (length - fill), EDGE))
        if wide:
            bars.append_text(gauge)
        else:
            block.append(" ").append_text(gauge)
        block.truncate(cell, pad=True)
        labels.append_text(block)
    if wide:
        labels.append("\n").append_text(bars)
    return labels


def setting_row(label: str, value: Text | str) -> Text:
    return Text.assemble((label.ljust(12), MUTED), value)


def typed(tokens: list[str], flag: str) -> str | None:
    """The last value given for FLAG, as Click would take it."""
    value = None
    for i, token in enumerate(tokens):
        if token == flag and i + 1 < len(tokens):
            value = tokens[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value


def profile(args: str) -> dict:
    """Parse a saved profile into setting values plus the tokens behind them."""
    tokens = shlex.split(args)
    # A copy: Click consumes the list it parses.
    ctx = serve.make_context("serve", list(tokens), resilient_parsing=True)
    p = ctx.params
    try:
        if p["backend"] == "jeeves":
            model, mmproj = resolve_repository(p["model"]), None
        elif p["backend"] == "strata":
            model = Path(p["model"]).expanduser()
            model, mmproj = (model if model.is_file() else None), None
        elif p["backend"] in ("comfyui", "loom"):
            model = Path(p["model"]).expanduser()
            model, mmproj = (model if model.is_dir() else None), None
        else:
            model = resolve_model(p["model"], quant=p["quant"], filename=p["filename"])
            mmproj = pick_projector(p["model"], p["mmproj"], p["no_mmproj"])
    except (FileNotFoundError, ValueError):
        model = mmproj = None
    selector = p["filename"] or p["quant"]
    model_tokens = [p["model"]]
    model_tokens += ["--backend", p["backend"]] if p["backend"] != "llama" else []
    model_tokens += ["--file", p["filename"]] if p["filename"] else []
    model_tokens += ["--quant", p["quant"]] if p["quant"] else []
    # Parsing turns a --server or --mmproj path that is missing here into None;
    # saving must still keep it, e.g. before the build exists on a fresh clone.
    server, projector = typed(tokens, "--server"), typed(tokens, "--mmproj")
    model_tokens += ["--server", server] if server else []
    mmproj_tokens = ["--mmproj", projector] if projector else []
    mmproj_tokens += ["--no-mmproj"] if p["no_mmproj"] else []
    mmproj_tokens += ["--no-mmproj-offload"] if p["no_mmproj_offload"] else []
    # Kept as-is on every edit: the settings page does not show them.
    run_tokens = [token for item in p["env"] for token in ("--env", item)]
    run_tokens += ["--no-keep-awake"] if p["keep_awake"] is False else []
    extra = (p["extra_args"] or "").split()
    slots = next(
        (v for flag, v in pairwise(extra) if flag in ("-np", "--parallel", "--slots")),
        "1",
    )
    return {
        "backend": p["backend"],
        "missing": model is None,
        "model": model.name
        if model and model.is_file()
        else f"{p['model']} {selector or ''}".strip(),
        "mmproj": Path(mmproj).name if mmproj else "none",
        "ctx": str(p["ctx"] or ""),
        "host": p["host"] or "",
        "port": str(p["port"] or ""),
        "extra": p["extra_args"] or "",
        "slots": slots,
        "model_tokens": model_tokens,
        "mmproj_tokens": mmproj_tokens,
        "run_tokens": run_tokens,
    }


class Splitter(Static):
    """A grip above the log; drag it to resize the log."""

    dragging = False

    def render(self) -> Text:
        return Text("OUTPUT    ⠿  drag to resize")

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self.dragging = True
        self.capture_mouse()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        self.dragging = False
        self.release_mouse()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self.dragging:
            log = self.app.query_one("#log")
            height = log.region.bottom - event.screen_y - 1
            log.styles.height = max(2, min(height, int(self.screen.size.height * 0.45)))


class PickList(OptionList):
    """An OptionList where a click only highlights; enter or a double-click acts."""

    def on_resize(self) -> None:
        if self.id == "profiles" and isinstance(self.app, LctApp):
            self.app.redraw_rows()
        self.call_after_refresh(self.scroll_to_highlight)

    async def _on_click(self, event: events.Click) -> None:
        event.prevent_default()  # Textual would also run OptionList's click-selects.
        index = event.style.meta.get("option")
        if index is None or self.get_option_at_index(index).disabled:
            return
        self.highlighted = index
        if event.chain > 1:
            self.action_select()


class LctApp(App[None]):
    TITLE = "lct"
    CSS = CSS
    BINDINGS = [
        Binding("1", "page('serve')"),
        Binding("2", "page('live')"),
        Binding("tab,shift+tab", "pane", priority=True),
        Binding("left,right", "pane"),
        Binding("j", "move(1)"),
        Binding("k", "move(-1)"),
        Binding("o", "output"),
        Binding("s", "scope"),
        Binding("r", "running"),
        Binding("c", "copy_url"),
        Binding("w", "copy_command"),
        Binding("a", "available"),
        Binding("n", "new"),
        Binding("d", "delete"),
        Binding("y", "confirm"),
        Binding("slash", "search"),
        Binding("escape", "leave"),
        Binding("q", "quit"),
        Binding("ctrl+c", "quit", priority=True),
        Binding("ctrl+l", "clear_log"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.register_theme(THEME)
        self.theme = "lct"
        self.profiles: dict[str, dict] = {}
        self.stacks: dict[str, list[str]] = {}
        self.name_width = 16
        # Running servers by profile: pid, address once listening, and live usage
        # (CPU % of the machine, GPU %, RAM, VRAM) from the last two samples.
        self.servers: dict[str, int] = {}
        self.urls: dict[str, str] = {}
        self.usage: dict[str, tuple[float, float, int, int]] = {}
        self.samples: dict[str, tuple[float, servers.Usage]] = {}
        self.system_sample: dict[str, int] = {}
        self.cpu_percent = 0.0
        self.stopping: set[str] = set()
        self.scope = "all"
        self.available_only = False
        self.models: dict[str, Path] = {}
        self.projectors: dict[str, Path] = {}
        self.editing = ""
        self.edit_target: str | None = None
        # A question awaiting y, and what y does.
        self.pending: tuple[str, Callable[[], object]] | None = None

        self.live = Live()

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static(Text(" ▞ lct", style=f"bold {ACCENT}"), id="title")
            yield Static(
                Text(
                    "██     █▀▀▀▀ ▀▀██▀▀\n██     ██      ██\n▀▀▀▀▀  ▀▀▀▀▀   ▀▀",
                    style=ACCENT,
                ),
                id="logo",
            )
            yield Tabs(Tab("1 Serve", id="serve"), Tab("2 Live", id="live"))
            yield Static(id="state")
        yield Static(id="meters")
        yield Static(id="activity")
        with ContentSwitcher(initial="serve-page"):
            with Horizontal(id="serve-page"):
                with Vertical(id="catalog"):
                    with Horizontal(id="library"):
                        for scope in ("all", "profiles", "stacks"):
                            yield Static(id=scope + "-scope", classes="scope")
                        yield Static("a  Local only", id="available", classes="scope")
                        yield Static("s cycle   / filter", id="scope-help")
                    yield Input(placeholder="Filter by name or engine", id="filter")
                    yield Static(id="columns")
                    with Vertical(id="profiles-column"):
                        yield PickList(id="profiles")
                    yield Static(id="preview")
                    with Horizontal(id="history"):
                        recent = Static(id="last-requests")
                        recent.border_title = "Recent requests"
                        yield recent
                        finishes = Static(id="finishes")
                        finishes.border_title = "Tools & finishes"
                        yield finishes
                with Vertical(id="inspector"):
                    yield Static(id="detail-title", classes="heading")
                    yield Static(id="summary")
                    yield PickList(id="settings")
                    yield Static(id="resources")
            yield live_page()
        with Horizontal(id="editor"):
            yield Label("", id="editor-label")
            yield Input(id="editor-input")
        yield Splitter(id="splitter")
        yield RichLog(id="log", wrap=True, min_width=1, max_lines=5000)
        yield Static(id="hints")

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(
            event.size.width >= 100 and event.size.height >= 38, "-wide"
        )
        self.screen.set_class(event.size.width < 74, "-narrow")
        self.screen.set_class(event.size.height < 31, "-short")
        self.call_after_refresh(self.resize_layout)

    def resize_layout(self) -> None:
        self.update_hints()
        self.draw_live()
        if self.system_sample:
            self.show_meters()

    def on_mount(self) -> None:
        self.screen.add_class("-hidden-log")
        self.refresh_models()
        running = servers.running()
        self.refresh_profiles(select=next(iter(running), ""))
        self.query_one("#profiles").focus()
        for name, pid in running.items():
            if name in self.profiles:
                self.follow_server(name, pid)
        self.measure()
        self.set_interval(2, self.measure)
        self.set_interval(1, self.sample_live)
        self.set_interval(0.25, self.draw_live)

    @property
    def page(self) -> str:
        return str(self.query_one(Tabs).active)

    def fail(self, message: str) -> None:
        self.notify(message, severity="error", timeout=8)

    def update_state(self, text: str = "", style: str = "") -> None:
        """Set the top-right status and redraw the key hints."""
        state = Text(text, style=style)
        if not text:
            # Loading servers by name; ready ones as a count, since each profile row
            # already shows its own state.
            for name in self.servers:
                if name not in self.urls:
                    state.append(f"◌ {name}  ", style=WARN)
            if ready := [n for n in self.servers if n in self.urls]:
                port = (
                    self.urls[ready[0]]
                    .split("://")[-1]
                    .split("/")[0]
                    .rsplit(":", 1)[-1]
                )
                summary = (
                    f"{ready[0]} :{port}"
                    if len(ready) == 1
                    and (self.page == "live" or self.size.width < 120)
                    else f"{len(ready)} serving"
                )
                state.append(f"● {summary}", style=GOOD)
            state.rstrip()
            if not state:
                state = Text("○ idle", style=MUTED)
        self.query_one("#state", Static).update(state)
        self.query_one("#scope-help", Static).update(
            ("r running    " if self.servers else "")
            + ("s cycle    " if self.stacks else "")
            + "/ filter"
        )

        self.update_hints()

    def update_hints(self) -> None:
        if self.edit_target:
            keys = "enter save  esc cancel"
        elif self.page == "live":
            keys = "↑↓ scroll  1 serve  q quit"
        elif self.focused is self.query_one("#filter"):
            keys = "enter results  esc clear"
        elif self.focused is self.query_one("#settings"):
            keys = (
                "enter open  tab back"
                if self.editing.startswith("stack:")
                else "enter edit  tab profiles  q quit"
            )
        elif self.focused is self.query_one("#log"):
            keys = "↑↓ scroll  ctrl+l clear  esc profiles"
        else:
            selected = self.selected_profile()
            members = self.selected_members()
            action = (
                "stop"
                if members and all(n in self.servers for n in members)
                else "start"
            )
            keys = f"enter {action}  / filter  tab settings  n new  d delete  o log  q quit"
            if selected in self.urls:
                keys = "enter stop  / filter  tab settings  c copy URL  o log  q quit"
            if self.screen.has_class("-narrow"):
                keys = f"enter {action}  / find  tab edit"
            if not selected:
                keys = "esc clear  n new  q quit" if self.profiles else "n new  q quit"
            elif selected.startswith("stack:"):
                keys = (
                    f"enter {action} stack  tab members  / find  o log  q quit"
                    if self.size.width >= 74
                    else f"enter {action}  tab members  / find"
                )
        hints = Text(self.pending[0], style=WARN) if self.pending else hint_line(keys)
        self.query_one("#hints", Static).update(hints)

    def on_descendant_focus(self) -> None:
        self.update_hints()

    def on_key(self, event) -> None:
        # Only y confirms a pending question; any other key abandons it.
        if self.pending and event.key != "y":
            self.pending = None
            self.update_hints()

    def ask(self, question: str, action: Callable[[], object]) -> None:
        self.pending = (question, action)
        self.update_hints()

    def action_confirm(self) -> None:
        if self.pending:
            action = self.pending[1]
            self.pending = None
            self.update_hints()
            action()

    def action_page(self, page: str) -> None:
        self.query_one(Tabs).active = page

    @on(Tabs.TabActivated)
    def show_page(self, event: Tabs.TabActivated) -> None:
        page = str(event.tab.id)
        self.close_editor()
        self.query_one(ContentSwitcher).current = f"{page}-page"
        # The live page fills the screen, for watching it from across the room.
        self.screen.set_class(page == "live", "-live")
        self.query_one("#activity").display = page == "serve"

        self.screen.remove_class("-details")
        self.query_one("#live-page" if page == "live" else "#profiles").focus()
        self.update_state()
        self.draw_live()

    def focus_pane(self, settings: bool = False) -> None:
        self.screen.set_class(settings, "-details")
        self.query_one("#settings" if settings else "#profiles").focus()

    def action_pane(self) -> None:
        if self.page == "serve" and not self.edit_target:
            self.focus_pane(self.focused is self.query_one("#profiles"))

    def action_move(self, step: int) -> None:
        if isinstance(self.focused, OptionList):
            if step > 0:
                self.focused.action_cursor_down()
            else:
                self.focused.action_cursor_up()
        elif isinstance(self.focused, VerticalScroll):
            self.focused.scroll_relative(y=step, animate=False)

    def action_copy_url(self) -> None:
        if self.page == "serve" and (url := self.urls.get(self.selected_profile())):
            self.copy_to_clipboard(url)
            self.notify(f"Copied {url}", timeout=2)

    def action_output(self) -> None:
        if self.page == "serve":
            self.screen.toggle_class("-hidden-log")
            self.call_after_refresh(self.resize_layout)
            self.focus_pane()

    def selected_members(self) -> list[str]:
        selected = self.selected_profile()
        if selected.startswith("stack:"):
            return self.stacks.get(selected[6:], [])
        return [selected] if selected else []

    def selection_command(self) -> str:
        names = self.selected_members()
        if not names:
            return ""
        verb = "down" if all(n in self.servers for n in names) else "up"
        target = self.selected_profile().removeprefix("stack:")
        return shlex.join(
            ["lct", verb, *(["--"] if target.startswith("-") else []), target]
        )

    @on(events.Click, "#preview")
    def action_copy_command(self) -> None:
        if self.page == "serve" and (command := self.selection_command()):
            self.copy_to_clipboard(command)
            self.notify("Copied " + command, timeout=2)

    def action_available(self) -> None:
        if self.page == "serve" and not self.edit_target:
            self.available_only = not self.available_only
            self.render_profiles()
            self.focus_pane()

    @on(events.Click, ".scope")
    def choose_scope(self, event: events.Click) -> None:
        if event.widget and event.widget.id:
            if event.widget.id == "available":
                self.action_available()
            else:
                self.action_scope(event.widget.id.removesuffix("-scope"))

    def action_scope(self, scope: str = "") -> None:
        if self.page != "serve" or self.edit_target:
            return
        scopes = ("all", "profiles", "stacks")
        self.scope = (
            (scope or scopes[(scopes.index(self.scope) + 1) % 3])
            if self.stacks
            else "all"
        )
        self.render_profiles()
        self.focus_pane()

    @on(events.Click, "#activity")
    def action_running(self) -> None:
        if self.page != "serve" or not self.servers or self.edit_target:
            return
        names = list(self.servers)
        current = self.selected_profile()
        index = names.index(current) + 1 if current in names else 0
        self.clear_filter()
        self.render_profiles(names[index % len(names)])
        self.focus_pane()

    def action_search(self) -> None:
        if self.page == "serve" and not self.edit_target:
            self.screen.remove_class("-details")
            field = self.query_one("#filter", Input)
            field.add_class("-open")
            field.focus()

    @on(Input.Changed, "#filter")
    def filter_profiles(self) -> None:
        self.render_profiles()

    @on(Input.Submitted, "#filter")
    def accept_filter(self) -> None:
        if not self.query_one("#filter", Input).value:
            self.query_one("#filter").remove_class("-open")
        self.focus_pane()

    def clear_filter(self) -> None:
        field = self.query_one("#filter", Input)
        self.scope = "all"
        self.available_only = False
        field.value = ""
        field.remove_class("-open")

    def action_leave(self) -> None:
        if self.edit_target:
            self.close_editor()
        elif self.page == "serve":
            if not self.screen.has_class("-details"):
                self.clear_filter()
                self.render_profiles()
                self.screen.add_class("-hidden-log")
            self.focus_pane()

    def open_editor(self, target: str, label: str, value: str) -> None:
        self.query_one("#serve-page").disabled = True
        self.edit_target = target
        self.query_one("#editor-label", Label).update(label)
        editor = self.query_one("#editor-input", Input)
        choices = {"model": self.models, "mmproj": self.projectors}.get(target)
        suggestions = ["none", *choices] if choices is not None else []
        editor.suggester = SuggestFromList(suggestions, case_sensitive=False)
        editor.value = value
        self.query_one("#editor").add_class("-open")
        editor.focus()

    def close_editor(self) -> None:
        if not self.edit_target:
            return

        self.query_one("#serve-page").disabled = False
        self.edit_target = None
        self.query_one("#editor").remove_class("-open")
        self.focus_pane(True)

    @on(Input.Submitted, "#editor-input")
    def apply_edit(self, event: Input.Submitted) -> None:
        if self.edit_target and self.save_setting(
            self.edit_target, event.value.strip()
        ):
            self.close_editor()

    def action_clear_log(self) -> None:
        self.query_one("#log", RichLog).clear()

    def refresh_models(self) -> None:
        files = list_downloaded_models()
        self.models = {p.name: p for p in files if "mmproj" not in p.name.lower()}
        self.projectors = {p.name: p for p in files if "mmproj" in p.name.lower()}

    def selected_profile(self) -> str:
        options = self.query_one("#profiles", OptionList)
        if options.highlighted is None:
            return ""
        return str(options.get_option_at_index(options.highlighted).id)

    def refresh_profiles(self, select: str = "") -> None:
        try:
            aliases, self.stacks = load_profiles(), load_stacks()
        except ProfileError as error:
            self.fail(str(error))
            aliases, self.stacks = {}, {}
        self.profiles = {
            name: details
            for name, args in aliases.items()
            if (details := profile(args))["backend"] != "comfyui"
        }
        self.stacks = {
            name: members
            for name, members in self.stacks.items()
            if members and all(m in self.profiles for m in members)
        }
        self.name_width = max([16, *map(len, self.profiles), *map(len, self.stacks)])
        self.render_profiles(select)

    def server_mark(self, name: str) -> tuple[str, str]:
        if name in self.urls:
            return "● ", GOOD
        return ("◌ ", WARN) if name in self.servers else ("○ ", MUTED)

    def render_profiles(self, select: str = "") -> None:
        options = self.query_one("#profiles", OptionList)
        current = select or self.selected_profile()
        query = self.query_one("#filter", Input).value.strip().casefold()
        self.query_one("#available").set_class(self.available_only, "-chosen")
        available = {
            name
            for name, d in self.profiles.items()
            if not self.available_only or not d["missing"] or name in self.servers
        }
        stacks = [
            name
            for name, members in self.stacks.items()
            if available.issuperset(members)
            if query in " ".join([name, *members]).casefold()
        ]
        profiles = [
            name
            for name, d in self.profiles.items()
            if name in available
            and query in f"{name} {d['backend']} {d['model']}".casefold()
        ]
        for scope, count in (
            ("all", len(stacks) + len(profiles)),
            ("profiles", len(profiles)),
            ("stacks", len(stacks)),
        ):
            button = self.query_one("#" + scope + "-scope", Static)
            button.update(f"{scope.title()} {count}")
            button.display = bool(self.stacks) or scope == "all"
            button.set_class(self.scope == scope, "-chosen")
        items = []
        if self.scope != "profiles":
            items.extend(
                Option(self.stack_label(name), f"stack:{name}") for name in stacks
            )
        if self.scope != "stacks":
            items.extend(Option(self.profile_label(name), name) for name in profiles)
        self.show_columns()
        if not items:
            message = (
                "No matches · Esc clears filter"
                if query or self.profiles
                else "Press n to create a profile"
            )
            items.append(Option(Text(message, style=MUTED), disabled=True))
        # Show the final selection once, without queuing intermediate highlights.
        with options.prevent(OptionList.OptionHighlighted):
            options.set_options(items)
            if not items[0].disabled:
                options.highlighted = next(
                    (i for i, opt in enumerate(items) if opt.id == current),
                    0,
                )
        self.call_after_refresh(options.scroll_to_highlight)
        self.show_settings()

    def row_prefix(
        self, name: str, engine: str, port: str, style: str, mark: str
    ) -> Text:
        width = self.query_one("#profiles").size.width or self.size.width
        label = Text.assemble((mark, style))
        title = Text(name, style=style)
        title.truncate(
            min(
                self.name_width,
                30 if width >= 86 else 25 if width >= 56 else max(12, width - 17),
            ),
            overflow="ellipsis",
            pad=True,
        )
        label.append_text(title)
        label.append("  ")
        if width >= 56:
            label.append(engine.ljust(12), style=MEDIA if engine == "stack" else MUTED)
        if width >= 70:
            label.append(port.ljust(9), style=MUTED)
        return label

    def show_columns(self) -> None:
        title = self.row_prefix("NAME", "ENGINE", "PORT", MUTED, "  ")
        title.append("DETAILS", style=MUTED)
        if self.query_one("#profiles").size.width >= 125:
            title.pad_right(85 - title.cell_len)
            title.append("MODEL  /  MEMBERS", style=MUTED)
        self.query_one("#columns", Static).update(title)

    def redraw_rows(self) -> None:
        self.show_columns()
        options = self.query_one("#profiles", OptionList)
        for item in options.options:
            if item.id:
                label = (
                    self.profile_label(item.id)
                    if item.id in self.profiles
                    else self.stack_label(item.id.removeprefix("stack:"))
                )
                options.replace_option_prompt(item.id, label)

    def stack_label(self, stack: str) -> Text:
        members = self.stacks[stack]
        count = sum(m in self.servers for m in members)
        label = self.row_prefix(stack, "stack", "—", f"bold {ACCENT}", "◇ ")
        label.append(f"{count}/{len(members)} up   ", style=GOOD if count else MUTED)
        if self.query_one("#profiles").size.width >= 125:
            label.pad_right(85 - label.cell_len)
        label.append("  +  ".join(members), style=SOFT)
        return label

    def profile_label(self, name: str) -> Text:
        details = self.profiles[name]
        mark, style = self.server_mark(name)
        label = self.row_prefix(
            name,
            details["backend"],
            details["port"] or DEFAULTS["port"],
            style if name in self.servers else SOFT,
            mark,
        )
        width = self.query_one("#profiles").size.width
        if name in self.usage:
            cpu, gpu, ram, vram = self.usage[name]
            for unit, value in (
                ("cpu", f"{cpu:3.0f}%"),
                ("gpu", f"{gpu:3.0f}%" if vram else "   –"),
                ("ram", f"{ram / 1024**3:4.1f}G"),
                ("vram", f"{vram / 1024**3:4.1f}G" if vram else "    –"),
            ):
                if width and label.cell_len + len(value) + len(unit) + 1 > width - 1:
                    break
                label.append(unit + " ", style=MUTED).append(value + "  ", style=NUMBER)
        elif details["missing"]:
            label.append("model missing  ", style=WARN)
        else:
            label.append(f"{tokens(int(details['ctx'] or 0))} ctx  ", style=NUMBER)
        if details["slots"] != "1":
            label.append(f"{details['slots']} slots  ", style=NUMBER)
        if details["mmproj"] != "none":
            label.append("images", style=MEDIA)
        if width >= 125 and label.cell_len <= 83:
            label.pad_right(85 - label.cell_len)
            label.append(
                Path(details["model_tokens"][0]).name
                if details["missing"]
                else Path(details["model"]).name,
                style=MUTED,
            )
        return label

    def measure(self) -> None:
        """Sample each server and the machine; CPU % comes from the change since the last sample."""
        if not self.is_running:
            return
        now, cpus = time.monotonic(), os.cpu_count() or 1
        options = self.query_one("#profiles", OptionList)
        for name, pid in self.servers.items():
            used = servers.usage(pid)
            then, before = self.samples.get(name, (now, used))
            elapsed = now - then or 1.0
            cpu = (used.cpu_seconds - before.cpu_seconds) / elapsed / cpus * 100
            # Engines can overlap (compute and graphics), so cap at 100.
            gpu = min((used.gpu_seconds - before.gpu_seconds) / elapsed * 100, 100.0)
            self.samples[name] = (now, used)
            self.usage[name] = (cpu, gpu, used.ram, used.vram)
            if name in self.profiles and any(
                item.id == name for item in options.options
            ):
                options.replace_option_prompt(name, self.profile_label(name))
        self.show_resources()
        system, before = servers.system(), self.system_sample
        self.system_sample = system
        if before and system["cpu_total"] > before["cpu_total"]:
            busy = system["cpu_busy"] - before["cpu_busy"]
            self.cpu_percent = busy / (system["cpu_total"] - before["cpu_total"]) * 100
        self.show_meters()

    def show_resources(self) -> None:
        panel = self.query_one("#resources", Static)
        panel.display = self.editing in self.usage
        if panel.display:
            cpu, gpu, ram, vram = self.usage[self.editing]
            panel.update(
                Text.assemble(
                    ("cpu ", MUTED),
                    (f"{cpu:.0f}%  ", NUMBER),
                    ("ram ", MUTED),
                    (f"{ram / 1024**3:.1f}G", NUMBER),
                    ("\ngpu ", MUTED),
                    (f"{gpu:.0f}%  ", NUMBER),
                    ("vram ", MUTED),
                    (f"{vram / 1024**3:.1f}G", NUMBER),
                )
            )

    def show_meters(self) -> None:
        widget = self.query_one("#meters", Static)
        widget.update(
            hardware_meters(
                self.system_sample,
                self.cpu_percent,
                self.size.width - 4,
                self.screen.has_class("-wide"),
            )
        )

    @on(OptionList.OptionHighlighted, "#profiles")
    def show_settings(self) -> None:
        self.update_hints()
        self.editing = self.selected_profile()
        self.show_resources()
        details = self.profiles.get(self.editing)
        preview = self.query_one("#preview", Static)
        members = self.selected_members()
        info = Text()
        if members:
            info.append(self.selection_command(), style=f"bold {ACCENT}").append(
                "    w copy command", style=MUTED
            )
            ports = {self.profiles[n]["port"] or DEFAULTS["port"] for n in members}
            peers = [
                n
                for n in self.servers
                if n not in members
                and n in self.profiles
                and (self.profiles[n]["port"] or DEFAULTS["port"]) in ports
            ]
            missing = [
                n
                for n in members
                if self.profiles[n]["missing"] and n not in self.servers
            ]
            if missing:
                info.append("    Missing model · " + ", ".join(missing), style=WARN)
            elif peers:
                info.append(
                    "    Same port as " + ", ".join(peers) + "   ·   r running",
                    style=WARN,
                )
            if details:
                info.append("\n" + details["model"], style=SOFT)
            else:
                info.append("\n" + "   +   ".join(members), style=SOFT)
        preview.update(info)
        options = self.query_one("#settings", OptionList)
        title = self.query_one("#detail-title", Static)
        summary = self.query_one("#summary", Static)
        title.update("SETTINGS")
        summary.update("")
        highlighted = options.highlighted
        options.clear_options()
        if self.editing.startswith("stack:"):
            stack = self.editing.removeprefix("stack:")
            title.update("STACK")
            summary.update(Text(stack, style=f"bold {NUMBER}"))
            for member in self.stacks[stack]:
                mark, style = self.server_mark(member)
                backend = self.profiles[member]["backend"]
                options.add_option(
                    Option(
                        Text.assemble(
                            (mark, style), member, ("  ·  " + backend, MUTED)
                        ),
                        member,
                    )
                )
            options.add_option(
                Option(
                    Text(f"Edit stacks in {get_profiles_path().name}", style=MUTED),
                    disabled=True,
                )
            )
            options.highlighted = 0
            return
        if not details:
            empty = Text("No profile selected", style=MUTED)
            options.add_option(Option(empty, disabled=True))
            return
        title.update(Text.assemble("SETTINGS    ", (details["backend"], NUMBER)))
        status = self.urls.get(self.editing)
        if status:
            summary.update(Text("● " + status, style=GOOD))
        elif self.editing in self.servers:
            summary.update(Text("◌ Starting server…", style=WARN))
        elif details["missing"]:
            summary.update(Text("Model missing", style=WARN))
        else:
            summary.update(
                Text(
                    f"○ Stopped   ·   {details['host'] or DEFAULTS['host']}:{details['port'] or DEFAULTS['port']}",
                    style=MUTED,
                )
            )
        for key, label in SETTINGS.items():
            value = self.editing if key == "name" else details[key]
            if not value:
                shown = Text(DEFAULTS.get(key, "none"), style=MUTED)
            elif key == "model":
                shown = Text(value, style=WARN if details["missing"] else "bold")
            elif key == "mmproj":
                shown = Text(value, style=MUTED if value == "none" else MEDIA)
            elif key in ("ctx", "port"):
                shown = Text(value, style=NUMBER)
            else:
                shown = Text(value, style=SOFT if key == "extra" else "")
            options.add_option(Option(setting_row(label, shown), key))
        options.highlighted = highlighted or 0

    @on(OptionList.OptionSelected, "#settings")
    def edit_setting(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if self.editing.startswith("stack:"):
            self.clear_filter()
            self.render_profiles(key)
            self.focus_pane()
            return
        details = self.profiles[self.editing]
        value = self.editing if key == "name" else details[key]
        self.open_editor(key, SETTINGS[key], value)

    def profile_args(self, details: dict, values: dict[str, str]) -> list[str]:
        """Build serve args, keeping an unchanged model or projector's tokens."""
        if values["model"] == details["model"]:
            args = list(details["model_tokens"])
        elif values["model"] in self.models:
            args = [str(self.models[values["model"]])]
        else:
            raise ValueError(f"{values['model']} is not a downloaded model.")
        if values["mmproj"] == details["mmproj"]:
            args += details["mmproj_tokens"]
        elif values["mmproj"] in self.projectors:
            args += ["--mmproj", str(self.projectors[values["mmproj"]])]
        elif values["mmproj"] in ("", "none"):
            args += [] if args[0].endswith(".gguf") else ["--no-mmproj"]
        else:
            raise ValueError(f"{values['mmproj']} is not a downloaded projector.")
        for flag, key in (("--ctx", "ctx"), ("--host", "host"), ("--port", "port")):
            args += [flag, values[key]] if values[key] else []
        args += details["run_tokens"]
        return args + (["--extra-args", values["extra"]] if values["extra"] else [])

    def save_setting(self, key: str, value: str) -> bool:
        old = self.editing
        details = self.profiles[old]
        values = {k: (old if k == "name" else details[k]) for k in SETTINGS}
        values[key] = value
        name = values["name"]
        aliases = load_profiles()
        try:
            if not name:
                raise ValueError("A profile needs a name.")
            if name != old and any(
                old in members for members in load_stacks().values()
            ):
                raise ValueError(
                    f"Rename this profile and its stack entries in {get_profiles_path().name}."
                )
            if name != old and old in self.servers:
                raise ValueError("Stop the server before renaming its profile.")
            if name != old and name in aliases:
                raise ValueError(f"A profile named {name} already exists.")
            if key in ("ctx", "port") and value and not value.isdigit():
                raise ValueError(f"{SETTINGS[key]} must be a number.")
            args = shlex.join(self.profile_args(details, values))
        except ValueError as error:
            self.fail(str(error))
            return False
        write_profiles(
            {
                (name if k == old else k): (args if k == old else v)
                for k, v in aliases.items()
            }
        )
        self.clear_filter()
        self.refresh_profiles(select=name)
        note = " · Restart to apply" if name in self.servers else ""
        self.notify(f"Saved {name}{note}", timeout=3)
        return True

    def action_new(self) -> None:
        if self.page != "serve" or self.edit_target:
            return
        aliases = load_profiles()
        base = aliases.get(self.editing)
        if base is None and not self.models:
            self.fail("Download a model first.")
            return
        name = next(
            f"profile-{i}" for i in range(1, 1000) if f"profile-{i}" not in aliases
        )
        first_model = shlex.quote(str(next(iter(self.models.values()), "")))
        write_profiles({**aliases, name: base or first_model})
        self.clear_filter()
        self.refresh_profiles(select=name)
        self.open_editor("name", SETTINGS["name"], name)

    def action_delete(self) -> None:
        name = self.editing
        if self.page == "serve" and name in self.profiles and not self.edit_target:
            if name in self.servers:
                self.fail("Stop the server before deleting its profile.")
                return
            if any(name in members for members in load_stacks().values()):
                self.fail(
                    f"Remove {name} from its stacks in {get_profiles_path().name} first."
                )
                return
            question = f"y delete {name}   Esc cancel"
            self.ask(question, lambda: self.delete_profile(name))

    def delete_profile(self, name: str) -> None:
        write_profiles({k: v for k, v in load_profiles().items() if k != name})
        self.refresh_profiles()
        self.notify(f"Deleted {name}", timeout=2)

    @on(OptionList.OptionSelected, "#profiles")
    def toggle_server(self) -> None:
        """Enter on a profile starts or stops it; on a stack, all of its profiles."""
        names = self.selected_members()
        if not names:
            return
        if all(name in self.servers for name in names):
            for name in names:
                self.stopping.add(name)
                interrupt(self.servers[name])
            self.update_state("◌ stopping", WARN)
            return
        for name in names:
            if name not in self.servers and name in self.profiles:
                self.start_server(name)

    def start_server(self, name: str) -> None:
        try:
            pid = servers.start(name)
        except (OSError, RuntimeError) as error:
            self.fail(str(error))
            return
        self.follow_server(name, pid)

    @work(group="server")
    async def follow_server(self, name: str, pid: int) -> None:
        """Show one server's log, prefixed with its name, until it exits."""
        self.servers[name] = pid
        details = self.profiles.get(name, {})
        if details.get("backend") == "strata":
            # A Strata profile's model is its run config.
            self.follow_pool(name, pid, Path(details["model_tokens"][0]).expanduser())
        elif details.get("backend") == "pyroclast":
            self.follow_pyroclast(name, pid)
        self.render_profiles()
        self.update_state()
        log = self.query_one("#log", RichLog)
        with servers.log_path(name).open(errors="replace") as file:
            partial = ""
            last_yield = time.monotonic()
            while True:
                if time.monotonic() - last_yield > 0.02:
                    await asyncio.sleep(0)
                    last_yield = time.monotonic()
                # Check before reading, so lines written just before exit still show.
                running = servers.alive(pid)
                if chunk := file.readline():
                    partial += chunk
                    if not partial.endswith("\n"):
                        continue
                    # Progress bars redraw with \r; show only their latest state.
                    line = partial.rstrip().rsplit("\r", 1)[-1]
                    line, partial = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line), ""
                    if (found := servers.address(line)) and found != self.urls.get(
                        name
                    ):
                        self.urls[name] = found
                        self.render_profiles()
                        self.update_state()
                    self.live.feed(name, line)
                    style = ACCENT if line.startswith("$ ") else ""
                    log.write(Text.assemble((f"{name} ", MUTED), (line, style)))
                elif running:
                    await asyncio.sleep(0.2)
                else:
                    break
        if name not in self.stopping:
            self.fail(f"{name} stopped. Press o on Serve to inspect the log.")
        self.stopping.discard(name)
        for state in (self.servers, self.urls, self.usage, self.samples):
            state.pop(name, None)
        self.live.forget(name)
        self.refresh_profiles()
        self.update_state()

    @work(group="pool")
    async def follow_pool(self, name: str, pid: int, config: Path) -> None:
        """Follow a Strata server's context until it exits: the slots and RAM from its
        /metrics, the SSD tier from its engine's log."""
        pool = self.live.pools[name] = Pool()
        try:
            log = Path(json.loads(config.read_text())["log"])
        except (OSError, ValueError, KeyError):
            log = None
        # Without a log, or before a new config's first run makes it, no SSD tier shows.
        with (log if log and log.is_file() else Path(os.devnull)).open(
            errors="replace"
        ) as file:
            partial = ""
            while servers.alive(pid):
                # The first read takes in all earlier runs, which can be large.
                *lines, partial = (partial + await asyncio.to_thread(file.read)).split(
                    "\n"
                )
                for line in lines:
                    pool.feed(line)
                if url := self.urls.get(name):
                    # Busy starting or stopping: keep the last numbers.
                    with contextlib.suppress(OSError, ValueError):
                        pool.status(await asyncio.to_thread(strata.status, url))
                await asyncio.sleep(2)

    @work(group="pyroclast")
    async def follow_pyroclast(self, name: str, pid: int) -> None:
        """Poll Pyroclast's read-only counters; its log has only final summaries."""
        while servers.alive(pid):
            if name in self.servers and (url := self.urls.get(name)):
                try:
                    stats = await asyncio.to_thread(pyroclast.status, url)
                except (OSError, ValueError):
                    pass
                else:
                    if name in self.servers:
                        self.live.pyroclast(name, stats)
            await asyncio.sleep(1)

    def sample_live(self) -> None:
        if not self.is_running:
            return
        self.live.sample()
        if self.page != "serve":
            return
        history = self.query_one("#history")
        room = (
            self.size.width >= 104
            and self.size.height >= 44
            and self.screen.has_class("-hidden-log")
            and not self.screen.has_class("-details")
            and self.query_one("#profiles", OptionList).option_count
            <= self.size.height - 34
        )
        history.set_class(room and bool(self.live.recent(1)), "-available")
        if history.display:
            self.query_one("#last-requests", Static).update(recent_view(self.live, 7))
            self.query_one("#finishes", Static).update(tools_view(self.live))

    def draw_live(self) -> None:
        if not self.is_running:
            return
        if self.page == "live":
            draw_live(self.query_one("#live-page", VerticalScroll), self.live)
        else:
            activity = self.query_one("#activity", Static)
            activity.update(
                serve_activity(
                    self.live,
                    self.urls,
                    self.servers,
                    activity.size.width,
                    self.profiles,
                )
            )
