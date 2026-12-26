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
    PANEL,
    SOFT,
    WARN,
    draw_live,
    live_page,
)

CAP = "#303030"
THEME = Theme(
    name="lct",
    primary=ACCENT,
    accent=ACCENT,
    foreground=SOFT,
    background="#181616",
    surface="#181616",
    panel=PANEL,
    variables={
        "edge": EDGE,
        "muted": MUTED,
        "number": NUMBER,
        "media": MEDIA,
        "raised": CAP,
        "selected": "#2d4f67",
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
#state { width: 1fr; text-align: right; height: 1; text-overflow: ellipsis; text-wrap: nowrap; }
Tabs { height: 1; width: 25; }
Tabs Underline { display: none; }
Tabs Tab { padding: 0 2; color: $muted; }
Tabs Tab.-active { background: $raised; color: $accent; text-style: bold; }
#meters { height: 1; padding: 0 1; margin-bottom: 1; text-wrap: nowrap; }
ContentSwitcher { height: 1fr; }
#catalog { width: 3fr; margin-right: 1; }
#inspector { width: 2fr; }
#catalog, #inspector { background: $panel; border-left: thick $edge; }
#catalog:focus-within, #inspector:focus-within { border-left: thick $accent; }
.heading { height: 1; background: $raised; padding: 0 1; color: $muted; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis; }
#catalog:focus-within .heading, #inspector:focus-within .heading { color: $accent; }
#summary { height: auto; max-height: 4; padding: 1 1 0 1; }
#profiles-column, #settings { margin-top: 1; }
#resources { height: auto; margin: 0 1 1 1; }
.-short #resources { margin: 0 1; }
#settings { text-wrap: wrap; }
OptionList, OptionList:focus { border: none; background: transparent; padding: 0 1; height: 1fr; text-wrap: nowrap; text-overflow: ellipsis; background-tint: transparent; }
OptionList > .option-list--option-highlighted { background: #393836; text-style: none; }
OptionList:focus > .option-list--option-highlighted { background: $selected; color: $foreground; text-style: bold; }
OptionList > .option-list--option-hover { background: #393836; }
Input, Input:focus { border: none; height: 1; padding: 0 1; background: $selected; width: 1fr; }
#filter, #editor { display: none; }
#filter.-open, #editor.-open { display: block; }
#editor { height: 3; padding: 1; background: $panel; }
#editor Label { width: auto; color: $accent; text-style: bold; padding-right: 2; }
#log { height: 6; max-height: 45%; background: $surface; padding: 0 1; }
#log.-empty { height: 1; }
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
.-narrow #inspector, .-narrow.-details #catalog { display: none; }
.-narrow.-details #inspector { display: block; }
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


def meter(
    label: str,
    percent: float,
    detail: str = "",
    temp: int | None = None,
    hot: int = 85,
    width: int = 8,
) -> Text:
    """A labelled bar such as 'gpu ▕████▌   ▏ 58% 71°', coloured by load and heat."""
    percent = max(0.0, min(percent, 100.0))
    if width == 0:
        return Text.assemble(
            (label + " ", MUTED), (f"{percent:.0f}% ", NUMBER if percent < 85 else WARN)
        )
    eighths = round(percent / 100 * width * 8)
    bar = "█" * (eighths // 8) + (" ▏▎▍▌▋▊▉"[eighths % 8] if eighths % 8 else "")
    colour = GOOD if percent < 60 else WARN if percent < 85 else BAD
    return Text.assemble(
        (f"{label} ", MUTED),
        (bar, colour),
        ("━" * (width - len(bar)), EDGE),
        (f"{percent:3.0f}%", NUMBER),
        (f" {detail}" if detail else "", SOFT),
        (
            f" {temp}°" if temp is not None else "",
            GOOD if temp is None or temp < hot - 15 else WARN if temp < hot else BAD,
        ),
        "   ",
    )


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
        (v for flag, v in pairwise(extra) if flag in ("-np", "--parallel")), "1"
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
        Binding("c", "copy_url"),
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
        # Running servers by profile: pid, address once listening, and live usage
        # (CPU % of the machine, GPU %, RAM, VRAM) from the last two samples.
        self.servers: dict[str, int] = {}
        self.urls: dict[str, str] = {}
        self.usage: dict[str, tuple[float, float, int, int]] = {}
        self.samples: dict[str, tuple[float, servers.Usage]] = {}
        self.system_sample: dict[str, int] = {}
        self.cpu_percent = 0.0
        self.stopping: set[str] = set()
        # Profile-list row ids per profile and the tree branch each draws, so live
        # usage can redraw rows in place.
        self.rows: dict[str, list[tuple[str, str]]] = {}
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
            yield Tabs(Tab("1 Serve", id="serve"), Tab("2 Live", id="live"))
            yield Static(id="state")
        yield Static(id="meters")
        with ContentSwitcher(initial="serve-page"):
            with Horizontal(id="serve-page"):
                with Vertical(id="catalog"):
                    yield Static(id="catalog-title", classes="heading")
                    yield Input(placeholder="Filter by name or engine", id="filter")
                    with Vertical(id="profiles-column"):
                        yield PickList(id="profiles")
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
        yield RichLog(
            id="log", wrap=True, min_width=1, max_lines=5000, classes="-empty"
        )
        yield Static(id="hints")

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 74, "-narrow")
        self.screen.set_class(event.size.height < 31, "-short")
        self.call_after_refresh(self.resize_layout)

    def resize_layout(self) -> None:
        self.update_hints()
        if self.system_sample:
            self.show_meters()

    def on_mount(self) -> None:
        self.refresh_models()
        running = servers.running()
        self.refresh_profiles(select=next(iter(running), ""))
        self.query_one("#profiles").focus()
        for name, pid in running.items():
            if name in self.profiles:
                self.follow_server(name, pid)
        self.measure()
        self.set_interval(2, self.measure)
        self.set_interval(1, self.live.sample)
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
                port = self.urls[ready[0]].rsplit(":", 1)[-1]
                summary = (
                    f"{ready[0]} :{port}"
                    if len(ready) == 1
                    else f"{len(ready)} serving"
                )
                state.append(f"● {summary}", style=GOOD)
            state.rstrip()
            if not state:
                state = Text("○ idle", style=MUTED)
        self.query_one("#state", Static).update(state)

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
            members = (
                self.stacks.get(selected.removeprefix("stack:"), [])
                if selected.startswith("stack:")
                else [selected]
            )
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
        field.value = ""
        field.remove_class("-open")

    def action_leave(self) -> None:
        if self.edit_target:
            self.close_editor()
        elif self.page == "serve":
            self.clear_filter()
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

    def selected_row(self) -> str:
        options = self.query_one("#profiles", OptionList)
        if options.highlighted is None:
            return ""
        return str(options.get_option_at_index(options.highlighted).id)

    def selected_profile(self) -> str:
        """The highlighted profile, or 'stack:<name>' on a stack's own row."""
        row = self.selected_row()
        return row.split("/", 1)[1] if row.startswith("stack:") and "/" in row else row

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
        self.render_profiles(select)

    def server_mark(self, name: str) -> tuple[str, str]:
        if name in self.urls:
            return "● ", GOOD
        return ("◌ ", WARN) if name in self.servers else ("○ ", MUTED)

    def render_profiles(self, select: str = "") -> None:
        """Stacks with their profiles nested under them, then the other profiles."""
        options = self.query_one("#profiles", OptionList)
        current = select or self.selected_row()
        items: list[Option] = []
        self.rows = {}
        query = self.query_one("#filter", Input).value.strip().casefold()
        grouped = {member for members in self.stacks.values() for member in members}
        stacks = [name for name in self.stacks if query in name.casefold()]
        others = [
            name
            for name, details in self.profiles.items()
            if (
                query in f"{name} {details['backend']}".casefold()
                if query
                else name not in grouped
            )
        ]
        title = (
            f"{len(stacks) + len(others)} results"
            if query
            else f"{len(self.profiles)} profiles   ·   {len(stacks)} stacks"
        )
        self.query_one("#catalog-title", Static).update(Text("SERVERS    " + title))

        def add_profile(name: str, row: str, branch: str = "") -> None:
            self.rows.setdefault(name, []).append((row, branch))
            items.append(Option(self.profile_label(name, branch), row))

        for stack in stacks:
            items.append(Option(self.stack_label(stack), f"stack:{stack}"))
            if not query:
                members = self.stacks[stack]
                for i, member in enumerate(members):
                    add_profile(
                        member,
                        f"stack:{stack}/{member}",
                        "└─ " if i == len(members) - 1 else "├─ ",
                    )
        if stacks and others:
            items.append(Option(Text("  PROFILES", style=MUTED), disabled=True))
        for name in others:
            add_profile(name, name)
        if not items:
            message = (
                "No matches · Esc clears filter"
                if query
                else "Press n to create a profile"
            )
            items.append(Option(Text(message, style=MUTED), disabled=True))
        # Show the final selection once, without queuing intermediate highlights.
        with options.prevent(OptionList.OptionHighlighted):
            options.set_options(items)
            if not items[0].disabled:
                options.highlighted = next(
                    (
                        i
                        for i, opt in enumerate(items)
                        if opt.id
                        and (opt.id == current or opt.id.endswith(f"/{current}"))
                    ),
                    0,
                )
        self.call_after_refresh(options.scroll_to_highlight)
        self.show_settings()

    def name_width(self) -> int:
        """Pad names so the numbers after them line up, nested rows included."""
        widths = [len(name) for name in [*self.stacks, *self.profiles]]
        nested = [len(m) + 4 for members in self.stacks.values() for m in members]
        return min(max([*widths, *nested], default=0), 26) + 2

    def stack_label(self, stack: str) -> Text:
        members = self.stacks[stack]
        up = [m for m in members if m in self.servers]
        mark = "● " if up and len(up) == len(members) else "◐ " if up else "○ "
        label = Text.assemble(
            (mark, GOOD if up else MUTED),
            (stack.ljust(self.name_width()), "bold"),
            (f"{len(up)}/{len(members)} up  ", GOOD if up else MUTED),
        )
        if up:
            ram = sum(self.usage.get(m, (0, 0, 0, 0))[2] for m in up)
            vram = sum(self.usage.get(m, (0, 0, 0, 0))[3] for m in up)
            label.append("ram ", style=MUTED).append(
                f"{ram / 1024**3:.1f}G  ", style=NUMBER
            )
            label.append("vram ", style=MUTED).append(
                f"{vram / 1024**3:.1f}G", style=NUMBER
            )
        return label

    def profile_label(self, name: str, branch: str = "") -> Text:
        details = self.profiles[name]
        mark, style = self.server_mark(name)
        indent = " " + branch if branch else ""
        label = Text.assemble(
            (indent, MUTED),
            (mark, style),
            (
                name.ljust(self.name_width() - len(indent)),
                style if name in self.servers else SOFT,
            ),
        )
        if name in self.usage:
            cpu, gpu, ram, vram = self.usage[name]
            for unit, value in (
                ("cpu", f"{cpu:3.0f}%"),
                ("gpu", f"{gpu:3.0f}%" if vram else "   –"),
                ("ram", f"{ram / 1024**3:4.1f}G"),
                ("vram", f"{vram / 1024**3:4.1f}G" if vram else "    –"),
            ):
                label.append(f"{unit} ", style=MUTED).append(f"{value}  ", style=NUMBER)
            if details["slots"] != "1":
                label.append(f"{details['slots']} slots", style=NUMBER)
        elif details["missing"]:
            label.append("model missing", style=WARN)
        else:
            label.append(f"{tokens(int(details['ctx'] or 0))} ctx  ", style=NUMBER)
            if details["slots"] != "1":
                label.append(f"{details['slots']} slots  ", style=NUMBER)
            if details["mmproj"] != "none":
                label.append("images", style=MEDIA)
        return label

    def measure(self) -> None:
        """Sample each server and the machine; CPU % comes from the change since the last sample."""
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
            if name in self.profiles:
                # In place, so the highlight and scroll position stay put.
                for row, branch in self.rows.get(name, []):
                    options.replace_option_prompt(row, self.profile_label(name, branch))
        for option in options.options:
            if option.id and option.id.startswith("stack:") and "/" not in option.id:
                options.replace_option_prompt(
                    option.id, self.stack_label(option.id[6:])
                )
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
        system = self.system_sample
        width = 8 if self.size.width >= 110 else 4 if self.size.width >= 74 else 0
        show_detail = self.size.width >= 96
        ram = system["ram_used"] / system["ram_total"] * 100
        line = Text.assemble(
            # Intel's limit is 100 °C; the 7900 XTX hotspot's is 110 °C.
            meter(
                "cpu",
                self.cpu_percent,
                temp=system.get("cpu_temp") if show_detail else None,
                hot=90,
                width=width,
            ),
            meter(
                "ram",
                ram,
                f"{system['ram_used'] / 1024**3:.0f}G" if show_detail else "",
                width=width,
            ),
        )
        if "vram_total" in system:
            vram = system["vram_used"] / system["vram_total"] * 100
            line.append_text(
                meter(
                    "gpu",
                    system["gpu_busy"],
                    temp=system.get("gpu_temp") if show_detail else None,
                    hot=100,
                    width=width,
                )
            )
            line.append_text(
                meter(
                    "vram",
                    vram,
                    f"{system['vram_used'] / 1024**3:.1f}G" if show_detail else "",
                    width=width,
                )
            )
        self.query_one("#meters", Static).update(line)

    @on(OptionList.OptionHighlighted, "#profiles")
    def show_settings(self) -> None:
        self.update_hints()
        self.editing = self.selected_profile()
        self.show_resources()
        details = self.profiles.get(self.editing)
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
            if key == "extra" and len(value) > 65:
                shown = Text(value[:64] + "…", style=MUTED)
            options.add_option(Option(setting_row(label, shown), key))
        options.highlighted = highlighted or 0

    @on(OptionList.OptionSelected, "#settings")
    def edit_setting(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if self.editing.startswith("stack:"):
            self.clear_filter()
            self.render_profiles(f"{self.editing}/{key}")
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
        selected = self.selected_profile()
        stack = self.stacks.get(selected.removeprefix("stack:"))
        names = stack if selected.startswith("stack:") and stack else [selected]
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
        self.query_one("#log").remove_class("-empty")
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
            self.fail(f"{name} stopped. See the output log.")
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

    def draw_live(self) -> None:
        if self.page == "live":
            draw_live(self.query_one("#live-page", VerticalScroll), self.live)
