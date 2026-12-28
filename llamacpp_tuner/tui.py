"""Terminal UI for serving models and monitoring requests."""

import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import time
from collections import Counter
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
from llamacpp_tuner.boards.terminal import BoardPane
from llamacpp_tuner.cache import get_models_dir, get_profiles_path
from llamacpp_tuner.downloader import (
    list_downloaded_models,
    resolve_model,
    resolve_repository,
)
from llamacpp_tuner.live import Live, Pool
from llamacpp_tuner.profiles import (
    ProfileError,
    edit_profiles,
    expand_names,
    load_config,
    load_stacks,
)
from llamacpp_tuner.serve import parse_profile
from llamacpp_tuner.servers import interrupt
from llamacpp_tuner.tui_live import (
    ACCENT,
    BAD,
    EDGE,
    GOOD,
    INFO,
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
)

CAP = "#29292c"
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
        "selected": "#333a2d",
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
#top { height: 3; align-vertical: middle; padding: 0 1; }
#title { width: 11; height: 1; }
#state { width: 1fr; text-align: right; height: 1; text-overflow: ellipsis; text-wrap: nowrap; }
Tabs { height: 1; width: 35; }
.-narrow Tabs { width: 29; }
.-narrow Tabs Tab { padding: 0 1; }
Tabs Underline { display: none; }
Tabs Tab { padding: 0 2; color: $muted; }
Tabs Tab.-active { background: $accent; color: #181616; text-style: bold; }
#meters { height: auto; padding: 0 1; margin-top: 1; text-wrap: nowrap; }
.-wide { padding: 0 3; }
.-wide #meters { padding: 1 1 0 1; border-top: solid $edge; }
.-wide #hints { margin: 1 0; }
ContentSwitcher { height: 1fr; }
#side { height: auto; }
#activity, #preview { height: auto; padding: 0 1; text-wrap: nowrap; text-overflow: ellipsis; }
#preview { max-height: 2; margin-top: 1; }
#activity { margin-top: 1; }
#activity:hover, #preview:hover { color: $accent; }
#history { display: none; height: auto; }
.-wide #serve-page { layout: horizontal; }
.-wide #catalog { width: 43; border-top: blank $edge; border-title-color: $muted; }
.-wide #catalog:focus-within { border-title-color: $foreground; border-title-style: bold; }
.-wide.-details #catalog { display: block; }
.-wide #inspector { width: 1fr; margin-left: 2; }
.-wide #side { width: 1fr; height: 100%; margin-left: 2; }
.-wide #activity { dock: top; margin: 0 0 1 0; padding: 1 1; border-top: solid $edge; border-bottom: solid $edge; }
.-details #activity { display: none; }
.-wide.-dense #activity { padding: 0 1; margin: 0; }
.-wide.-dense #library { margin: 0; }
.-wide #activity:hover { border-top: solid $success; }
.-wide.-compact-activity #activity { padding: 0 1; border: none; }
.-wide #library { margin: 1 0; }
.-wide #preview, .-wide #history { margin-top: 0; border-top: blank $edge; border-title-color: $foreground; border-title-style: bold; padding: 0 1; }
.-wide #preview { max-height: 14; }
.-wide #history.-available { display: block; margin-top: 1; }
#library { height: 1; padding-left: 1; margin-bottom: 1; }
.-wide .scope { margin: 0; }
.-wide #available, .-wide #scope-help, .-wide #columns { display: none; }
.-wide #filter { margin-bottom: 1; }
.-wide #profiles { padding: 0 1; }
.-wide #browse { display: block; height: 1; padding: 0 1; margin: 0; color: $muted; }
#browse { display: none; }
.scope { width: auto; padding: 0 1; color: $muted; margin-right: 1; }
.scope:hover { color: $accent; }
.scope.-chosen { color: $accent; text-style: bold underline; }
#scope-help { width: 1fr; text-align: right; color: $muted; padding-right: 1; text-wrap: nowrap; }
#columns { color: $muted; height: 1; padding: 0 1; text-wrap: nowrap; }
#inspector { display: none; width: 100%; border-left: solid $edge; }
.-details #inspector { display: block; }
.-details #side { display: none; }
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
OptionList > .option-list--option-highlighted { background: $raised; text-style: none; }
OptionList:focus > .option-list--option-highlighted { background: $selected; color: $foreground; text-style: none; }
OptionList > .option-list--separator { color: $edge; }
OptionList > .option-list--option-hover { background: $raised; }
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
.-details #catalog { display: none; }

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
# These engines take a native path or identifier instead of a GGUF selection.
NATIVE_INPUTS = {
    "command": "Executable",
    "strata": "Config",
    "loom": "Package",
    "jeeves": "Directory",
}
DEFAULTS = {"ctx": "model default", "host": "127.0.0.1", "port": "8080"}


def tokens(count: int | None) -> str:
    return (
        f"{count // 1024}k" if count and count % 1024 == 0 else str(count or "default")
    )


def hint_line(keys: str) -> Text:
    text = Text()
    for part in keys.split("  "):
        key, _, label = part.partition(" ")
        text.append(f" {key}", style=f"bold {ACCENT}")
        text.append(f" {label} ", style=MUTED)
    return text


def hardware_meters(
    system: dict[str, int], cpu: float, gpus: list[servers.GPU], width: int
) -> Text:
    """Keep each device and its memory on the same scale, even in a narrow SSH pane."""
    devices = [
        ("CPU", cpu, system.get("cpu_temp"), system["ram_used"], system["ram_total"]),
        *((gpu.name, gpu.busy, gpu.temp, gpu.used, gpu.total) for gpu in gpus),
    ]
    stacked = width + 4 < len(devices) * 36
    columns = 1 if stacked else len(devices)
    cell = (width + 4) // columns - 4
    rows: list[Text] = []
    for index, (name, load, temp, used, total) in enumerate(devices):
        inline = stacked and width >= 55
        if index % columns == 0:
            rows.append(Text())
            if not inline:
                rows.append(Text())
        first, second = rows[-1] if inline else rows[-2], rows[-1]
        if index % columns:
            first.append("    ")
            second.append("    ")
        status = Text(
            "—" if load is None else f"{load:.0f}%",
            style=SOFT,
        )
        if temp is not None:
            status.append(
                f"   {temp}°C", style=BAD if temp >= (100 if index else 90) else MUTED
            )
        title = Text(name, style=f"bold {SOFT}")
        title.truncate(
            max(1, (28 if inline else cell) - status.cell_len - 1),
            overflow="ellipsis",
            pad=True,
        )
        first.append_text(title).append(" ").append_text(status)
        if inline:
            first.append("    ")
        label = "vram" if index else "ram"
        size = f"{used / 2**30:.1f} / {total / 2**30:.1f} GiB"
        length = max(0, cell - (39 if inline else 7) - len(size))
        fill = min(length, round(length * used / total)) if total else 0
        second.append(f"{label:<6}", style=MUTED).append(
            "━" * fill, style=WARN if used >= total * 0.9 else INFO
        ).append("─" * (length - fill), style=EDGE).append(" " + size, style=MUTED)
    return Text("\n").join(rows)


def setting_row(label: str, value: Text | str) -> Text:
    return Text.assemble((label.ljust(12), MUTED), value)


def profile(args: str, name: str = "", labels: dict[Path, str] | None = None) -> dict:
    """Parse a saved profile into setting values plus the tokens behind them."""
    p = parse_profile(args, name)
    selector = p["filename"] or p["quant"]
    try:
        if p["backend"] == "command":
            env = dict(item.split("=", 1) for item in p["env"])
            program = shutil.which(os.path.expanduser(p["model"]), path=env.get("PATH"))
            model, mmproj = (Path(program) if program else None), None
        elif p["backend"] == "jeeves":
            model, mmproj = resolve_repository(p["model"]), None
        elif p["backend"] == "strata":
            model = Path(p["model"]).expanduser()
            model, mmproj = (model if model.is_file() else None), None
        elif p["backend"] in ("comfyui", "loom"):
            model = Path(p["model"]).expanduser()
            model, mmproj = (model if model.is_dir() else None), None
        else:
            model = resolve_model(p["model"], quant=p["quant"], filename=p["filename"])
            repo = p["model"] if selector and p["backend"] == "llama" else None
            mmproj = pick_projector(repo, p["mmproj"], p["no_mmproj"])
    except (FileNotFoundError, ValueError):
        model = mmproj = None
    labels = labels or {}
    settings = SETTINGS.copy()
    if native := NATIVE_INPUTS.get(p["backend"]):
        settings["model"] = native
        del settings["mmproj"]
        if p["backend"] != "jeeves":
            del settings["ctx"]
    model_tokens = [p["model"]]
    model_tokens += ["--backend", p["backend"]] if p["backend"] != "llama" else []

    server, projector = p["server"], p["mmproj"]
    model_tokens += ["--server", str(server)] if server else []
    model_options = model_tokens[1:]
    model_tokens += ["--file", p["filename"]] if p["filename"] else []
    model_tokens += ["--quant", p["quant"]] if p["quant"] else []
    mmproj_tokens = ["--mmproj", str(projector)] if projector else []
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
        "args": args,
        "backend": p["backend"],
        "settings": settings,
        "missing": model is None
        or any(path and not path.is_file() for path in (server, projector)),
        "missing_label": "command missing"
        if p["backend"] == "command"
        else "model missing",
        "model": labels.get(model, model.name)
        if model and not native
        else f"{p['model']} {selector or ''}".strip(),
        "mmproj": labels.get(mmproj, mmproj.name) if mmproj else "none",
        "ctx": str(p["ctx"] or ""),
        "host": p["host"] or "",
        "port": str(p["port"] or ""),
        "extra": p["extra_args"] or "",
        "slots": "" if p["backend"] == "command" else slots,
        "model_tokens": model_tokens,
        "model_options": model_options,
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
        Binding("3", "page('boards')"),
        Binding("tab,shift+tab", "pane", priority=True),
        Binding("left,right", "pane"),
        Binding("j", "move(1)"),
        Binding("k", "move(-1)"),
        Binding("o", "output"),
        Binding("space", "overview"),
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
        Binding("f5", "reload"),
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
        self.uptimes: dict[str, int] = {}
        self.usage: dict[str, tuple[float, float, int, int]] = {}
        self.samples: dict[str, tuple[float, servers.Usage]] = {}
        self.system_sample: dict[str, int] = {}
        self.cpu_percent = 0.0
        self.gpus: list[servers.GPU] = []
        self.stopping: set[str] = set()
        self.scope = "all"
        self.compact_activity = False
        self.available_only = False
        self.labels: dict[Path, str] = {}
        self.models: dict[str, Path] = {}
        self.projectors: dict[str, Path] = {}
        self.editing = ""
        self.edit_target: str | None = None
        self.editor_profile: tuple[str, dict] | None = None
        # A question awaiting y, and what y does.
        self.pending: tuple[str, Callable[[], object]] | None = None

        self.live = Live()

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static(
                Text.assemble(("◢◤ ", ACCENT), ("lct", f"bold {SOFT}")), id="title"
            )
            yield Tabs(
                Tab("1 Serve", id="serve"),
                Tab("2 Live", id="live"),
                Tab("3 Boards", id="boards"),
            )
            yield Static(id="state")
        with ContentSwitcher(initial="serve-page"):
            with Vertical(id="serve-page"):
                yield Static(id="activity")
                with Vertical(id="catalog") as catalog:
                    catalog.border_title = " Library "
                    with Horizontal(id="library"):
                        for scope in ("all", "profiles", "stacks"):
                            yield Static(id=scope + "-scope", classes="scope")
                        yield Static("a  Local only", id="available", classes="scope")
                        yield Static("s cycle   / search", id="scope-help")
                    yield Input(placeholder="Filter by name or engine", id="filter")
                    yield Static(id="columns")
                    with Vertical(id="profiles-column"):
                        yield PickList(id="profiles")
                    with Horizontal(id="browse"):
                        yield Static("s cycle", id="cycle", classes="scope")
                        yield Static(id="local", classes="scope")
                        yield Static("/ search", id="search", classes="scope")
                with VerticalScroll(id="side", can_focus=False):
                    preview = Static(id="preview")
                    preview.border_title = "Selection"
                    yield preview
                    history = Static(id="history")
                    history.border_title = "Latest requests"
                    yield history
                with Vertical(id="inspector"):
                    yield Static(id="detail-title", classes="heading")
                    yield Static(id="summary")
                    yield PickList(id="settings")
                    yield Static(id="resources")
            yield live_page()
            yield BoardPane()
        with Horizontal(id="editor"):
            yield Label("", id="editor-label")
            yield Input(id="editor-input")
        yield Splitter(id="splitter")
        yield RichLog(id="log", wrap=True, min_width=1, max_lines=5000)
        yield Static(id="meters")
        yield Static(id="hints")

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(
            event.size.width >= 112 and event.size.height >= 32, "-wide"
        )
        self.screen.set_class(event.size.width < 74, "-narrow")
        self.screen.set_class(event.size.height < 31, "-short")
        self.screen.set_class(event.size.height < 43, "-dense")
        self.call_after_refresh(self.resize_layout)

    def resize_layout(self) -> None:
        self.update_state()
        self.show_preview()
        self.draw_live()
        if self.system_sample:
            self.show_meters()

    async def on_mount(self) -> None:
        self.screen.add_class("-hidden-log")
        self.action_reload()
        self.query_one("#profiles").focus()
        self.gpus = await asyncio.to_thread(servers.gpus)
        self.measure()
        self.set_interval(2, self.poll_gpus)
        self.set_interval(2, self.measure)
        self.set_interval(1, self.sample_live)
        self.set_interval(0.25, self.draw_live)

    def action_reload(self) -> None:
        """Pick up downloads, profile edits and servers from other sessions."""
        if self.edit_target or self.pending:
            return
        self.refresh_models()
        running = servers.running()
        self.refresh_profiles(select=self.selected_profile() or next(iter(running), ""))
        for name, pid in running.items():
            if name in self.profiles and name not in self.servers:
                self.follow_server(name, pid)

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
        if self.size.width < 58 and not text:
            state = Text(
                f"● {len(self.servers)}" if self.servers else "○",
                style=GOOD if self.servers else MUTED,
            )
        self.query_one("#state", Static).update(state)
        self.query_one("#scope-help", Static).update(
            "s cycle"
            if self.stacks and self.query_one("#catalog").size.width >= 62
            else ""
        )
        self.update_hints()

    def update_hints(self) -> None:
        if self.edit_target:
            keys = "enter save  esc cancel"
        elif self.page == "boards":
            if self.focused is self.query_one("#board-search"):
                keys = "enter results  esc clear"
            elif self.focused is self.query_one("#board-info"):
                keys = "↑↓ scroll  p compare  esc back"
            elif self.screen.has_class("-narrow"):
                keys = "/ find  enter evidence  p compare"
            else:
                keys = "/ search  enter evidence  p compare  esc clear  1 serve  q quit"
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
            keys = f"enter {action}  / search  tab settings  n new  d delete  o log  q quit"
            if selected in self.urls:
                keys = "enter stop  / search  tab settings  c copy URL  o log  q quit"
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
        if (
            self.servers
            and self.screen.has_class("-wide")
            and self.focused is self.query_one("#profiles")
        ):
            toggle = ""
            if self.screen.has_class("-hidden-log"):
                toggle = (
                    "  space expand" if self.compact_activity else "  space collapse"
                )
            keys = keys.replace("  / search", "").replace(
                "  o log", toggle + "  r running  o log"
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
        self.screen.set_class(page in ("live", "boards"), "-live")

        self.screen.remove_class("-details")
        if page == "boards":
            self.query_one(BoardPane).load()
        else:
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

    def action_overview(self) -> None:
        if (
            self.focused is self.query_one("#profiles")
            and self.screen.has_class("-wide")
            and self.screen.has_class("-hidden-log")
        ):
            self.compact_activity = not self.compact_activity
            self.draw_live()
            self.update_hints()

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
            if event.widget.id == "cycle":
                self.action_scope()
            elif event.widget.id == "search":
                self.action_search()
            elif event.widget.id in ("available", "local"):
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
        # A server exit can refresh the list and move the selection during an edit.
        self.editor_profile = (self.editing, self.profiles[self.editing])
        self.query_one("#editor-label", Label).update(label)
        editor = self.query_one("#editor-input", Input)
        choices = {"model": self.models, "mmproj": self.projectors}.get(target)
        if (
            target == "model"
            and self.profiles[self.editing]["backend"] in NATIVE_INPUTS
        ):
            choices = None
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
        self.editor_profile = None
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
        counts = Counter(p.name for p in files)
        self.labels = {
            p: str(p.relative_to(get_models_dir())) if counts[p.name] > 1 else p.name
            for p in files
        }
        self.models = {}
        self.projectors = {}
        for path, label in self.labels.items():
            choices = self.projectors if "mmproj" in path.name.lower() else self.models
            choices[label] = path

    def selected_profile(self) -> str:
        options = self.query_one("#profiles", OptionList)
        if options.highlighted is None:
            return ""
        return str(options.get_option_at_index(options.highlighted).id)

    def refresh_profiles(self, select: str = "") -> None:
        try:
            aliases, self.stacks = load_config()
        except ProfileError as error:
            self.fail(str(error))
            aliases, self.stacks = {}, {}
        self.profiles = {}
        for name, args in aliases.items():
            try:
                details = profile(args, name, self.labels)
            except ProfileError as error:
                self.fail(str(error))
                continue
            if details["backend"] != "comfyui":
                self.profiles[name] = details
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
        self.query_one("#cycle").display = bool(self.stacks)
        self.query_one("#local", Static).update(
            "a Local only ✓" if self.available_only else "a Local only"
        )
        self.query_one("#local").set_class(self.available_only, "-chosen")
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
        # A stack also matches each member's name. Prefer the exact launch target.
        if query and not select and self.focused is self.query_one("#filter"):
            for item in items:
                if item.id and item.id.removeprefix("stack:").casefold() == query:
                    current = item.id
                    break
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
            if stacks and profiles and self.scope == "all":
                options.set_options(
                    [*items[: len(stacks)], None, *items[len(stacks) :]]
                )
            else:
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
        if self.screen.has_class("-wide"):
            title = Text(name, style=SOFT)
            title.truncate(22, overflow="ellipsis", pad=True)
            return Text(mark, style=style).append_text(title).append(" ")
        label = Text(mark, style=style)
        title = Text(name, style=MUTED if engine == "Engine" else SOFT)
        title.truncate(
            min(width - (39 if width >= 62 else 31), max(20, self.name_width), 32)
            if width >= 54
            else min(24, max(12, width - 19)),
            overflow="ellipsis",
            pad=True,
        )
        label.append_text(title).append("   ")
        if width >= 54:
            label.append(engine.ljust(12), style=MUTED)
        if width >= 62:
            label.append(port.ljust(8), style=MUTED)
        return label

    def show_columns(self) -> None:
        title = self.row_prefix("Name", "Engine", "Port", MUTED, "  ")
        title.append("Status", style=MUTED)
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
        label = self.row_prefix(stack, "stack", "—", GOOD if count else MUTED, "◇ ")
        label.append(f"{count}/{len(members)} running", style=GOOD if count else MUTED)
        return label

    def profile_label(self, name: str) -> Text:
        details = self.profiles[name]
        mark, style = self.server_mark(name)
        label = self.row_prefix(
            name, details["backend"], details["port"] or DEFAULTS["port"], style, mark
        )
        if self.screen.has_class("-wide"):
            if name in self.usage:
                label.append(f"cpu {self.usage[name][0]:.0f}%", style=GOOD)
            elif name in self.servers:
                label.append("Ready" if name in self.urls else "Starting", style=style)
            elif details["missing"]:
                label.append(details["missing_label"], style=WARN)
            else:
                label.append(details["backend"], style=MUTED)
            return label
        if name in self.usage and self.query_one("#profiles").size.width >= 87:
            cpu, _, _, vram = self.usage[name]
            label.append(
                f"Running  cpu {cpu:.0f}%  vram {vram / 2**30:4.1f}G", style=style
            )
        elif name in self.servers:
            label.append("Running" if name in self.urls else "Starting", style=style)
            if name in self.usage and not self.screen.has_class("-narrow"):
                label.append(f"  cpu {self.usage[name][0]:.0f}%", style=MUTED)
        elif details["missing"]:
            label.append(details["missing_label"], style=WARN)
        elif details["backend"] == "command":
            label.append(details["model"], style=MUTED)
        else:
            ctx = details["ctx"]
            label.append(
                f"{tokens(int(ctx))} ctx" if ctx else "Default ctx", style=MUTED
            )
        if details["slots"] not in ("", "1") and not self.screen.has_class("-narrow"):
            label.append(f"  {details['slots']} slots", style=MUTED)
        return label

    def show_preview(self) -> None:
        preview = self.query_one("#preview", Static)
        members = self.selected_members()
        if not members:
            preview.border_title = ""
            preview.update("")
            return
        details = self.profiles.get(self.editing)
        missing = [
            n for n in members if self.profiles[n]["missing"] and n not in self.servers
        ]
        ports = {self.profiles[n]["port"] or DEFAULTS["port"] for n in members}
        peers = [
            n
            for n in self.servers
            if n not in members
            and n in self.profiles
            and (self.profiles[n]["port"] or DEFAULTS["port"]) in ports
        ]
        rows = []
        if missing:
            kind = (
                "model"
                if all(self.profiles[n]["backend"] != "command" for n in missing)
                else "files"
            )
            rows.append(Text(f"Missing {kind} · " + ", ".join(missing), style=WARN))
        elif peers:
            rows.append(Text("Same port as " + ", ".join(peers), style=WARN))
        if self.screen.has_class("-wide"):
            name = self.editing.removeprefix("stack:")
            preview.border_title = Text.assemble(
                ("Selected   ", MUTED), (name, f"bold {ACCENT}")
            )
            if details:
                rows.append(Text(details["model"], style=SOFT))
                ctx = tokens(int(details["ctx"] or 0))
                slots = details["slots"]
                parts = [
                    details["backend"],
                    "port " + (details["port"] or DEFAULTS["port"]),
                ]
                if slots:
                    parts.extend(
                        [
                            f"{ctx} context",
                            f"{slots} slot" + ("s" if slots != "1" else ""),
                        ]
                    )
                if details["mmproj"] != "none":
                    parts.append("vision")
                rows.append(Text("   ·   ".join(parts), style=MUTED))
                if self.editing in self.usage:
                    cpu, gpu, ram, vram = self.usage[self.editing]
                    load = f"CPU {cpu:.0f}%    RAM {ram / 2**30:.1f} GiB"
                    if vram:
                        load += f"    GPU {gpu:.0f}%    VRAM {vram / 2**30:.1f} GiB"
                    rows.append(Text(load, style=MUTED))
            else:
                for member in members:
                    mark, style = self.server_mark(member)
                    rows.append(
                        Text.assemble(
                            (mark, style),
                            (member, SOFT),
                            ("   " + self.profiles[member]["backend"], MUTED),
                        )
                    )
        command = Text(self.selection_command(), style=INFO)
        if command.cell_len + 10 <= preview.size.width:
            command.append("    w copy", style=MUTED)
        rows.append(command)
        if not self.screen.has_class("-wide"):
            rows.append(
                Text(details["model"] if details else " + ".join(members), style=MUTED)
            )
        preview.update(Text("\n", no_wrap=True, overflow="ellipsis").join(rows))

    def measure(self) -> None:
        """Sample each server and the machine; CPU % comes from the change since the last sample."""
        if not self.is_running:
            return
        now, cpus = time.monotonic(), os.cpu_count() or 1
        options = self.query_one("#profiles", OptionList)
        for name, pid in self.servers.items():
            used = servers.usage(pid)
            if (seconds := servers.uptime(pid)) is not None:
                self.uptimes[name] = seconds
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
        self.show_preview()
        system, before = servers.system(include_gpu=False), self.system_sample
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

    async def poll_gpus(self) -> None:
        self.gpus = await asyncio.to_thread(servers.gpus)
        if self.is_running:
            self.show_meters()

    def show_meters(self) -> None:
        widget = self.query_one("#meters", Static)
        # During a resize the widget can still report its previous width.
        width = (
            self.size.width
            - self.screen.styles.gutter.width
            - widget.styles.gutter.width
        )
        widget.update(
            hardware_meters(
                self.system_sample,
                self.cpu_percent,
                self.gpus,
                width,
            )
        )

    @on(OptionList.OptionHighlighted, "#profiles")
    def show_settings(self) -> None:
        self.update_hints()
        self.editing = self.selected_profile()
        self.query_one("#side", VerticalScroll).scroll_home(animate=False)
        self.show_resources()
        details = self.profiles.get(self.editing)
        self.show_preview()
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
            summary.update(Text(details["missing_label"].capitalize(), style=WARN))
        else:
            summary.update(
                Text(
                    f"○ Stopped   ·   {details['host'] or DEFAULTS['host']}:{details['port'] or DEFAULTS['port']}",
                    style=MUTED,
                )
            )
        for key, label in details["settings"].items():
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
        self.open_editor(key, details["settings"][key], value)

    def profile_args(self, details: dict, values: dict[str, str]) -> list[str]:
        """Build serve args, keeping an unchanged model or projector's tokens."""
        if values["model"] == details["model"]:
            args = list(details["model_tokens"])
        elif details["backend"] in NATIVE_INPUTS:
            if not values["model"]:
                raise ValueError("Enter a path or identifier.")
            args = [values["model"], *details["model_options"]]
        elif values["model"] in self.models:
            args = [str(self.models[values["model"]]), *details["model_options"]]
        else:
            raise ValueError(f"{values['model']} is not a downloaded model.")
        if values["mmproj"] == details["mmproj"]:
            args += details["mmproj_tokens"]
        elif values["mmproj"] in self.projectors:
            args += ["--mmproj", str(self.projectors[values["mmproj"]])]
            if "--no-mmproj-offload" in details["mmproj_tokens"]:
                args.append("--no-mmproj-offload")
        elif values["mmproj"] in ("", "none"):
            args += ["--no-mmproj"]
        else:
            raise ValueError(f"{values['mmproj']} is not a downloaded projector.")
        for flag, key in (("--ctx", "ctx"), ("--host", "host"), ("--port", "port")):
            args += [flag, values[key]] if values[key] else []
        args += details["run_tokens"]
        return args + (["--extra-args", values["extra"]] if values["extra"] else [])

    def _check_unchanged(self, aliases: dict[str, str], name: str, args: str) -> None:
        if aliases.get(name) != args:
            self.close_editor()
            self.refresh_profiles(select=name)
            raise ProfileError(
                f"Profile {name} changed. Review the updated list and try again."
            )

    def save_setting(self, key: str, value: str) -> bool:
        old, details = self.editor_profile or (
            self.editing,
            self.profiles[self.editing],
        )
        values = {k: (old if k == "name" else details[k]) for k in SETTINGS}
        values[key] = value
        name = values["name"]
        try:
            if not name:
                raise ValueError("A profile needs a name.")
            args = shlex.join(self.profile_args(details, values))
            parse_profile(args, name)
            with edit_profiles() as aliases:
                self._check_unchanged(aliases, old, details["args"])
                if name != old:
                    if old in self.servers or old in servers.running():
                        raise ValueError("Stop the server before renaming its profile.")
                    if name in aliases:
                        raise ValueError(f"A profile named {name} already exists.")
                    if any(old in members for members in load_stacks().values()):
                        raise ValueError(
                            f"Rename this profile and its stack entries in {get_profiles_path().name}."
                        )
                    del aliases[old]
                aliases[name] = args
        except (ValueError, ProfileError) as error:
            self.fail(str(error))
            return False
        self.clear_filter()
        self.refresh_profiles(select=name)
        note = " · Restart to apply" if name in self.servers else ""
        self.notify(f"Saved {name}{note}", timeout=3)
        return True

    def action_new(self) -> None:
        if self.page != "serve" or self.edit_target:
            return
        try:
            with edit_profiles() as aliases:
                if current := self.profiles.get(self.editing):
                    self._check_unchanged(aliases, self.editing, current["args"])
                base = aliases.get(self.editing)
                if base is None and not self.models:
                    self.fail("Download a model first.")
                    return
                taken = aliases.keys() | load_stacks().keys()
                name = next(
                    f"profile-{i}"
                    for i in range(1, len(taken) + 2)
                    if f"profile-{i}" not in taken
                )
                aliases[name] = base or shlex.quote(
                    str(next(iter(self.models.values())))
                )
        except ProfileError as error:
            self.fail(str(error))
            return
        self.clear_filter()
        self.refresh_profiles(select=name)
        self.open_editor("name", SETTINGS["name"], name)

    def action_delete(self) -> None:
        name = self.editing
        if self.page == "serve" and name in self.profiles and not self.edit_target:
            if name in self.servers:
                self.fail("Stop the server before deleting its profile.")
                return
            if any(name in members for members in self.stacks.values()):
                self.fail(
                    f"Remove {name} from its stacks in {get_profiles_path().name} first."
                )
                return
            question = f"y delete {name}   Esc cancel"
            args = self.profiles[name]["args"]
            self.ask(question, lambda: self.delete_profile(name, args))

    def delete_profile(self, name: str, args: str) -> None:
        try:
            with edit_profiles() as aliases:
                self._check_unchanged(aliases, name, args)
                if name in servers.running():
                    raise ProfileError("Stop the server before deleting its profile.")
                del aliases[name]
        except ProfileError as error:
            self.fail(str(error))
            return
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
        target = self.selected_profile().removeprefix("stack:")
        try:
            selected = expand_names((target,))
            if list(selected) != names or any(
                self.profiles[name]["args"] != selected[name] for name in names
            ):
                raise ProfileError(
                    f"{target} changed. Review the updated settings first."
                )
        except ProfileError as error:
            self.action_reload()
            self.fail(str(error))
            return
        for name in names:
            if name not in self.servers and name in self.profiles:
                self.start_server(name)

    def start_server(self, name: str) -> None:
        try:
            pid = servers.start(name, self.profiles[name]["args"])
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
            ready = servers.Readiness()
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
                    if (found := ready.feed(line)) and found != self.urls.get(name):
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
        for state in (self.servers, self.urls, self.usage, self.samples, self.uptimes):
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
                    stats = None
                if self.servers.get(name) == pid:
                    self.live.pyroclast(name, stats)
            await asyncio.sleep(1)

    def sample_live(self) -> None:
        if not self.is_running:
            return
        self.live.sample()

        history = self.query_one("#history", Static)
        room = self.size.height >= 38 and self.screen.has_class("-hidden-log")
        history.set_class(room and bool(self.live.recent(1)), "-available")
        if history.display and self.page == "serve":
            history.update(
                recent_view(
                    self.live,
                    max(3, min(9, self.size.height - 39)),
                    slim=history.size.width < 64,
                )
            )

    def draw_live(self) -> None:
        if not self.is_running:
            return
        if self.page == "live":
            draw_live(self.query_one("#live-page", VerticalScroll), self.live)
        else:
            activity = self.query_one("#activity", Static)
            compact = self.compact_activity or not self.screen.has_class("-hidden-log")
            self.screen.set_class(compact, "-compact-activity")
            content = serve_activity(
                self.live,
                self.urls,
                self.servers,
                activity.size.width,
                self.screen.has_class("-wide") and not compact,
                self.uptimes,
                chart=self.size.height >= 38,
            )
            if activity.content != content:
                activity.update(content)
