"""Terminal UI for serving, downloading and benchmarking models."""

import asyncio
import contextlib
import html
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

from huggingface_hub import ModelInfo
from rich.color import Color, blend_rgb
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.style import Style
from rich.table import Table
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
from llamacpp_tuner.backends.llama import get_llama_binary, pick_projector
from llamacpp_tuner.cache import get_profiles_path
from llamacpp_tuner.cli import VIDEO_PROFILE, serve
from llamacpp_tuner.downloader import (
    list_downloaded_models,
    model_files,
    repo_details,
    resolve_model,
    resolve_repository,
    search_repos,
)
from llamacpp_tuner.live import Live, Pool, Request
from llamacpp_tuner.profiles import (
    ProfileError,
    load_profiles,
    load_stacks,
    write_profiles,
)
from llamacpp_tuner.servers import LCT, child_env, interrupt
from llamacpp_tuner.video import (
    ASPECTS,
    MAX_SECONDS,
    MIN_SECONDS,
    QUALITIES,
    output_dir,
    probe,
)

# Kanagawa Dragon (rebelot/kanagawa.nvim), to match the user's editor and terminal.
ACCENT, MUTED, GOOD, WARN = "#8ba4b0", "#737c73", "#87a987", "#e6c384"
NUMBER, MEDIA, SOFT = "#b6927b", "#a292a3", "#9e9b93"
BAD, EDGE, CAP = "#c4746e", "#393836", "#2d4f67"

THEME = Theme(
    name="lct",
    primary=ACCENT,
    accent=ACCENT,
    foreground="#c5c9c5",
    background="#181616",
    surface="#181616",
    panel="#282727",
    success=GOOD,
    warning=WARN,
    error="#c4746e",
    dark=True,
)

CSS = (
    """
Screen { padding: 1 2 0 2; }
* { scrollbar-size-vertical: 1; scrollbar-background: $background; scrollbar-color: $panel; }
#top { height: 1; margin-bottom: 1; }
#title { width: auto; padding-right: 3; }
#meters { width: 1fr; }
#state { width: auto; }
Tabs { height: 2; margin-bottom: 1; }
Tabs Tab { padding: 0 3 0 0; color: $text-muted; }
Tabs Tab.-active { color: $accent; text-style: bold; }
ContentSwitcher { height: 1fr; }
.page { height: 1fr; }
.column { width: 1fr; height: 1fr; }
.panel { border: round """
    + EDGE
    + """; border-title-color: $text-muted; border-title-style: bold; padding: 0 1; margin-right: 1; }
.panel:focus-within { border: round $accent; border-title-color: $accent; }
#profiles-column { width: 3fr; }
.heading { color: $accent; text-style: bold; margin-bottom: 1; }
.gap { margin-top: 1; }
OptionList { border: none; background: transparent; padding: 0; height: auto; max-height: 16; text-wrap: nowrap; text-overflow: ellipsis; }
#profiles, #settings { max-height: 100%; }
OptionList:focus { border: none; background-tint: transparent; }
OptionList > .option-list--option-highlighted { background: transparent; text-style: none; }
OptionList:focus > .option-list--option-highlighted { background: $selection; color: $foreground; }
Input { border: none; height: 1; padding: 0 1; background: $panel; width: 1fr; }
Input:focus { background: $selection; }
#search-row { height: 1; margin-bottom: 1; }
#search-row Label { width: 12; color: $text-muted; }
#editor { height: 1; margin-top: 1; display: none; }
#editor.-open { display: block; }
#editor Label { width: auto; color: $accent; text-style: bold; padding-right: 2; }
#log { height: 8; background: transparent; border: round """
    + EDGE
    + """; border-title-color: $text-muted; border-title-style: bold; padding: 0 1; }
#splitter { height: 1; content-align: center middle; color: $text-muted; }
#splitter:hover { color: $accent; }
#hints { height: 1; margin-top: 1; }
.-live #log, .-live #splitter { display: none; }
#tiles { height: 7; }
.tile { width: 1fr; height: 7; border: round """
    + EDGE
    + """; padding: 0 1; margin-right: 1; }
#lanes, #pool, #pulse { height: auto; }
#live-bottom { height: auto; min-height: 12; }
#recent { width: 3fr; height: auto; }
#tools { width: 1fr; height: auto; }
"""
)

HINTS = {
    "serve": "enter start/stop  tab settings  n new  d delete",
    "serve-settings": "enter edit  tab profiles",
    "download": "/ search  tab files  enter download  p projector",
    "downloading": "c cancel-download  / search  p projector",
    "bench": "enter run/stop  tab settings",
    "bench-settings": "enter edit  tab models",
    "video": "enter play  e edit  x extend  u upscale  tab settings",
    "video-settings": "enter edit/run  tab library",
    "live": "↑↓ scroll",
    "editor": "enter save  esc cancel",
    "search": "enter results  esc done",
}
PANES = {
    "serve": ["#profiles", "#settings"],
    "download": ["#results", "#files"],
    "bench": ["#bench-model", "#bench-settings"],
    "video": ["#clips", "#video-settings"],
    "live": ["#live-page"],
}
# Video page settings: label, default, and the choices offered while editing.
VIDEO_MODES = ("make", "edit", "extend", "upscale")
VIDEO_SETTINGS = {
    "mode": ("Mode", "make", VIDEO_MODES),
    "prompt": ("Prompt", "", ()),
    "source": ("Source", "", ()),
    "photos": ("Photos", "", ()),
    "seconds": ("Seconds", "5", ()),
    "quality": ("Quality", "standard", QUALITIES),
    "aspect": ("Aspect", "16:9", tuple(ASPECTS)),
    "seed": ("Seed", "", ()),
}
# Settings each mode uses; the others are shown muted.
VIDEO_USES = {
    "make": {"prompt", "photos", "seconds", "quality", "aspect", "seed"},
    "edit": {"prompt", "source", "photos", "quality", "seed"},
    "extend": {"prompt", "source", "photos", "seconds", "quality", "seed"},
    "upscale": {"source", "seed"},
}
SETTINGS = {
    "name": "Name",
    "model": "Model",
    "mmproj": "Projector",
    "ctx": "Context",
    "host": "Host",
    "port": "Port",
    "extra": "Extra args",
}
BENCH_SETTINGS = {
    "pp": ("Prompt", "-p", "512"),
    "tg": ("Generate", "-n", "128"),
    "depth": ("Depth", "-d", "0"),
    "reps": ("Repeats", "-r", "3"),
    "extra": ("Extra args", "", "-fa on -ctk q8_0 -ctv q8_0"),
}
DEFAULTS = {"ctx": "model default", "host": "127.0.0.1", "port": "8080"}


async def spawn(cmd: list[str]) -> asyncio.subprocess.Process:
    # A new session lets one SIGINT reach lct and llama-server, like Ctrl-C does.
    return await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=child_env(),
        start_new_session=True,
        limit=2**20,
    )


def gib(num_bytes: int) -> str:
    return f"{num_bytes / 1024**3:.1f} GiB"


def tokens(count: int | None) -> str:
    return (
        f"{count // 1024}k" if count and count % 1024 == 0 else str(count or "default")
    )


def compact(count: int | None) -> str:
    count = count or 0
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if count >= size:
            return f"{count / size:.3g}{suffix}"
    return str(count)


def hint_line(keys: str) -> Text:
    """Render 'enter start  e edit' as key caps followed by what they do."""
    text = Text()
    for part in keys.split("  "):
        key, _, label = part.partition(" ")
        text.append(f" {key} ", style=f"bold {ACCENT} on {CAP}")
        text.append(f" {label}   ", style=MUTED)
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
    eighths = round(percent / 100 * width * 8)
    bar = "█" * (eighths // 8) + (" ▏▎▍▌▋▊▉"[eighths % 8] if eighths % 8 else "")
    colour = GOOD if percent < 60 else WARN if percent < 85 else BAD
    return Text.assemble(
        (f"{label} ", MUTED),
        ("▕", EDGE),
        (bar.ljust(width), colour),
        ("▏", EDGE),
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


def sized_row(size: int, name: str, mark: str = "") -> Text:
    """A file row with its size first, so long names never run into it."""
    row = Text.assemble((gib(size).rjust(9) + "   ", NUMBER), name)
    return row.append(f"  {mark}", style=GOOD) if mark else row


def card_summary(card: str, limit: int = 420) -> str:
    """First prose paragraph of a model card, without HTML or markdown clutter."""
    text = html.unescape(re.sub(r"<[^>]+>|!\[[^\]]*\]\([^)]*\)", "", card))
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(line.strip() for line in block.splitlines()).strip()
        if len(block) > 60 and not block.startswith(("#", "|", ">", "`", "- ", "* ")):
            block = re.sub(r"[*_`]", "", block)
            return block[:limit] + ("…" if len(block) > limit else "")
    return ""


def bench_row(result: dict) -> tuple[str, str, str, str]:
    """Turn one llama-bench jsonl result into a table row."""
    test = f"pp{result['n_prompt']}" if result["n_prompt"] else f"tg{result['n_gen']}"
    if result["n_depth"]:
        test += f" @ d{result['n_depth']}"
    name = os.path.basename(result["model_filename"])
    return name, test, f"{result['avg_ts']:.1f}", f"± {result['stddev_ts']:.1f}"


def video_command(values: dict[str, str]) -> list[str]:
    """The 'lct video' command for the Video page's settings.

    A prompt starting with @ is a file to read it from, for long prompts.
    """
    mode = values["mode"]
    command = [*LCT, "video", mode]
    if mode != "make":
        if not values["source"]:
            raise ValueError("Pick a clip in the library and press e, x or u.")
        command.append(values["source"])
    if mode != "upscale":
        prompt = values["prompt"].strip()
        if not prompt:
            raise ValueError("Write a prompt first.")
        command += ["--prompt-file", prompt[1:]] if prompt.startswith("@") else [prompt]
        command += ["--quality", values["quality"]]
        for photo in filter(None, (p.strip() for p in values["photos"].split(","))):
            command += ["--photo", photo]
    if mode in ("make", "extend"):
        command += ["--seconds", values["seconds"]]
    if mode == "make":
        command += ["--aspect", values["aspect"]]
    return command + (["--seed", values["seed"]] if values["seed"] else [])


def clip_row(path: Path) -> Text:
    """A library row: when it was made, its size and its name."""
    stat = path.stat()
    made = time.strftime("%b %d %H:%M", time.localtime(stat.st_mtime))
    return Text.assemble(
        (made + "   ", SOFT),
        (f"{stat.st_size / 1024**2:5.1f} MB   ", NUMBER),
        path.name,
    )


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


def grid(rows: list[tuple[str, Text | str]]) -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_column(style=MUTED, no_wrap=True)
    table.add_column()
    for label, value in rows:
        table.add_row(label, value)
    return table


def repo_view(info: ModelInfo) -> Group:
    data = info.card_data.to_dict() if info.card_data else {}
    gguf = info.gguf or {}
    model = " · ".join(
        part
        for part in (
            gguf.get("architecture"),
            gguf.get("total") and f"{compact(gguf['total'])} params",
            gguf.get("context_length") and f"{tokens(gguf['context_length'])} ctx",
        )
        if part
    )
    base = data.get("base_model")
    license = str(data.get("license_name") or data.get("license") or "unknown")
    open_license = license in ("apache-2.0", "mit") or license.startswith(
        ("llama", "gemma")
    )
    popularity = Text.assemble(
        (f"{compact(info.downloads)} ", NUMBER),
        "downloads · ",
        (f"{info.likes or 0} ", MEDIA),
        "likes",
    )
    updated = str(info.last_modified or info.created_at or "—")[:10]
    rows: list[tuple[str, Text | str]] = [
        ("Popularity", popularity),
        ("License", Text(license, style=GOOD if open_license else WARN)),
        ("Base", ", ".join(base) if isinstance(base, list) else str(base or "—")),
        ("Model", Text(model or "—", style=NUMBER)),
        ("Updated", Text(updated, style=SOFT)),
    ]
    return Group(Text(info.id, style="bold"), Text(""), grid(rows))


# Live page: requests drawn from the server logs (live.py parses them)

AQUA = "#8ea4a2"
PHASES = {  # phase: colour, word
    "prompt": (ACCENT, "reading"),
    "thinking": (MEDIA, "thinking"),
    "answering": (GOOD, "answering"),
    "tool": (WARN, "tool"),
    "busy": (AQUA, "busy"),
}
# A 3-wide, 3-row font of half blocks for the headline numbers.
FONT = {
    "0": ("█▀█", "█ █", "█▄█"),
    "1": ("▄█ ", " █ ", "▄█▄"),
    "2": ("▀▀█", "█▀▀", "█▄▄"),
    "3": ("▀▀█", "▀▀█", "▄▄█"),
    "4": ("█ █", "▀▀█", "  █"),
    "5": ("█▀▀", "▀▀█", "▄▄█"),
    "6": ("█▀▀", "█▀█", "█▄█"),
    "7": ("▀▀█", "  █", "  █"),
    "8": ("█▀█", "█▀█", "█▄█"),
    "9": ("█▀█", "▀▀█", "▄▄█"),
    ".": (" ", " ", "▄"),
    "k": ("█  ", "█▄▀", "█ █"),
    "M": ("█▄█", "█ █", "█ █"),
    "/": ("  █", " █ ", "█  "),
    "-": ("   ", "▄▄▄", "   "),
}


def shade(colour: str, toward: str, amount: float) -> Style:
    """colour moved part of the way toward another, for fading tails and gradients."""
    rgb = blend_rgb(
        Color.parse(colour).get_truecolor(), Color.parse(toward).get_truecolor(), amount
    )
    return Style(color=Color.from_triplet(rgb))


class Tile:
    """A headline number in the 3-row font, or in plain text where that does not fit."""

    def __init__(self, title: str, value: str, colour: str, note: str) -> None:
        self.title, self.value, self.colour, self.note = title, value, colour, note

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield Text(self.title.upper(), style=f"bold {MUTED}", no_wrap=True)
        rows = [
            " ".join(FONT[c][row] for c in self.value if c in FONT) for row in range(3)
        ]
        if len(rows[0]) <= options.max_width:
            for line in rows:
                yield Text(line, style=f"bold {self.colour}")
        else:
            yield Text("")
            yield Text(self.value, style=f"bold {self.colour}")
            yield Text("")
        yield Text(self.note, style=SOFT, overflow="ellipsis", no_wrap=True)


def steps(request: Request) -> Text:
    """'read › think › bash › answer' in each phase's colour."""
    text = Text(no_wrap=True, overflow="ellipsis")
    for index, (phase, tool) in enumerate(request.steps):
        if index:
            text.append(" › ", style=EDGE)
        colour, word = PHASES[phase]
        text.append(
            tool or word.removesuffix("ing") if phase != "prompt" else "read",
            style=colour,
        )
    return text


class Stream:
    """A lane's bar: prompt progress while reading, else a comet as fast as the tokens."""

    def __init__(self, request: Request | None, now: float) -> None:
        self.request, self.now = request, now

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        width, request = max(options.max_width, 4), self.request
        if request is None:
            yield Text("╌" * width, style=EDGE)
            return
        colour = PHASES[request.phase][0]
        if request.phase == "prompt" and request.prompt:
            done = round(width * min(request.read / request.prompt, 1.0))
            yield Text.assemble(
                ("━" * done, colour), (("╺" + "─" * width)[: width - done], EDGE)
            )
            return
        # The comet runs at a speed set by the request's tokens per second.
        tail = min(12, width // 2)
        head = int(self.now * max(request.rate, 15) / 4) % (width + tail)
        bar = Text(no_wrap=True)
        for x in range(width):
            back = head - x
            if 0 <= back < tail:
                bar.append(
                    "●" if back == 0 else "━", style=shade(colour, EDGE, back / tail)
                )
            else:
                bar.append("─", style=EDGE)
        yield bar


def lanes_view(live: Live, now: float) -> RenderableType:
    monitors = live.serving
    if not monitors:
        return Text(
            "No model server is running. Start one on the Serve page (press 1).",
            style=MUTED,
        )
    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(no_wrap=True, max_width=14)  # server and slot
    table.add_column(no_wrap=True, width=12)  # phase
    table.add_column(ratio=1)  # bar
    table.add_column(no_wrap=True, justify="right", width=28)  # numbers
    for monitor in monitors:
        for lane in range(monitor.lanes):
            request = monitor.active.get(lane)
            name = Text.assemble(
                (monitor.name if lane == 0 else "", SOFT), (f" ·{lane}", EDGE)
            )
            if request is None:
                table.add_row(name, Text("○ idle", style=MUTED), Stream(None, now), "")
                continue
            colour, word = PHASES[request.phase]
            pulse = "●" if int(now * 2) % 2 else "◉"
            state = Text.assemble(
                (f"{pulse} ", colour), (request.tool or word, f"bold {colour}")
            )
            elapsed = f"{monitor.elapsed(request, now):.0f} s"
            if request.phase == "prompt":
                numbers = Text.assemble(
                    (f"{compact(request.read)}/{compact(request.prompt)}", NUMBER),
                    (" tok  ", MUTED),
                    elapsed,
                )
            elif request.rate:
                numbers = Text.assemble(
                    (f"{request.tokens:,}", NUMBER),
                    (" tok  ", MUTED),
                    (f"{request.rate:.1f}", NUMBER),
                    (" t/s  ", MUTED),
                    elapsed,
                )
            else:
                numbers = Text(elapsed)
            table.add_row(name, state, Stream(request, now), numbers)
    return table


class Pulse:
    """Generation speed over time, coloured by what was running, above each lane's history."""

    HEIGHT = 5

    def __init__(self, live: Live) -> None:
        self.live = live

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        label = 12
        width = max(options.max_width - label, 10)
        speed = list(self.live.speed)[-width:]
        speed = [(0.0, "")] * (width - len(speed)) + speed
        top = max((s for s, _ in speed), default=0.0) or 1.0
        for row in range(self.HEIGHT, 0, -1):
            line = Text(no_wrap=True)
            axis = f"{top:.0f} t/s" if row == self.HEIGHT else "0" if row == 1 else ""
            line.append(
                axis.rjust(label - 2) + " ┤" if axis else " " * (label - 1) + "│",
                style=MUTED if axis else EDGE,
            )
            for value, phase in speed:
                eighths = round(value / top * self.HEIGHT * 8) - (row - 1) * 8
                colour = PHASES.get(phase, (AQUA, ""))[0]
                if eighths >= 8:
                    line.append(
                        "█",
                        style=shade(colour, "#181616", 0.45 * (1 - row / self.HEIGHT)),
                    )
                elif eighths > 0:
                    line.append(" ▁▂▃▄▅▆▇"[eighths], style=colour)
                else:
                    line.append("·" if row == 1 else " ", style=EDGE)
            yield line
        yield Text("")
        for monitor in self.live.serving:
            for lane in range(monitor.lanes):
                trail = list(monitor.trail.get(lane, ()))[-width:]
                trail = [""] * (width - len(trail)) + trail
                line = Text(
                    f"{monitor.name[: label - 4]} ·{lane}".ljust(label)[:label],
                    style=SOFT,
                    no_wrap=True,
                )
                for phase in trail:
                    line.append(*(("▆", PHASES[phase][0]) if phase else ("▁", EDGE)))
                yield line
        axis = Text(" " * label + " " * width, style=MUTED, no_wrap=True)
        for minute in range(1, width // 60 + 1):
            mark = f"-{minute}m"
            x = label + width - 1 - minute * 60
            axis = axis[:x] + Text("╵" + mark, style=MUTED) + axis[x + len(mark) + 1 :]
        yield axis[: label + width - 3] + Text("now", style=MUTED)
        legend = Text(" " * label)
        for phase in ("prompt", "thinking", "tool", "answering", "busy"):
            colour, word = PHASES[phase]
            legend.append("▆ ", style=colour).append(f"{word}   ", style=MUTED)
        yield legend


def recent_view(live: Live, limit: int) -> RenderableType:
    done = live.recent(limit)
    if not done:
        return Text("Finished requests appear here.", style=MUTED)
    several = len(live.serving) > 1
    fastest = max((r.rate for r in done), default=1.0) or 1.0
    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        header_style=f"bold {MUTED}",
        show_edge=False,
    )
    if several:
        table.add_column("server", style=SOFT, no_wrap=True, max_width=10)
    table.add_column("flow", ratio=1, no_wrap=True, min_width=18)
    table.add_column("in", justify="right", style=NUMBER)
    table.add_column("out", justify="right", style=NUMBER)
    table.add_column("time", justify="right", style=SOFT)
    table.add_column("speed", no_wrap=True)
    table.add_column("hit", justify="right", style=SOFT)
    for request in done:
        filled = round(request.rate / fastest * 4)
        speed = Text.assemble(
            (f"{request.rate:5.1f} ", NUMBER),
            ("▮" * filled, GOOD),
            ("▯" * (4 - filled), EDGE),
        )
        cut = request.end not in ("", "stop", "tool_calls")
        flow = steps(request)
        if cut:
            flow.append(f"  ✕ {request.end}", style=BAD)
        row = [
            flow,
            compact(request.prompt) if request.prompt else "—",
            compact(request.tokens),
            f"{request.seconds:.0f}s",
            speed,
            f"{request.hit:.0f}%" if request.hit is not None else "—",
        ]
        table.add_row(*([request.server] if several else []), *row)
    return table


def tools_view(live: Live) -> RenderableType:
    tools: Counter[str] = Counter()
    ends: Counter[str] = Counter()
    for monitor in live.serving:
        tools.update(monitor.tools)
        ends.update(monitor.ends)
    if not tools and not ends:
        return Text("Tool calls are counted here.", style=MUTED)
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column(no_wrap=True, style=SOFT, max_width=14)
    table.add_column(ratio=1)
    table.add_column(justify="right", style=NUMBER)
    most = max(tools.values(), default=1)
    for index, (tool, calls) in enumerate(tools.most_common(8)):
        table.add_row(
            tool, Bar(calls / most, shade(WARN, MEDIA, index / 8)), str(calls)
        )
    ending = Text("\n")
    for end, times in ends.most_common():
        ending.append(f"{end} ", style=MUTED).append(
            f"{times}   ", style=GOOD if end in ("stop", "tool_calls") else BAD
        )
    return Group(table, ending)


class Bar:
    """A bar filling a share of its column, in eighths; a track style draws the rest."""

    def __init__(self, share: float, style: Style | str, track: str = "") -> None:
        self.share, self.style, self.track = min(share, 1.0), style, track

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        eighths = round(self.share * options.max_width * 8)
        bar = Text(
            "█" * (eighths // 8) + (" ▏▎▍▌▋▊▉"[eighths % 8] if eighths % 8 else ""),
            style=self.style,
            no_wrap=True,
        )
        if self.track:
            bar.append("─" * (options.max_width - bar.cell_len), style=self.track)
        yield bar


SESSION_STATES = {"decoding": "writing", "generating": "writing"}  # in the lanes' words


def pool_view(live: Live) -> RenderableType:
    """Each Strata server's context: its sessions, then the chats it keeps in RAM and on the SSD."""
    if not live.pools:
        return Text("A Strata server shows its slots and kept chats here.", style=MUTED)
    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(no_wrap=True, style=SOFT)  # server
    table.add_column(no_wrap=True, style=MUTED)  # part
    table.add_column(ratio=1)  # how full
    table.add_column(no_wrap=True, justify="right", style=NUMBER)  # numbers
    for name, pool in live.pools.items():
        rows = [
            (
                f"{session} {SESSION_STATES.get(state, state)}",
                used / pool.context if pool.context else 0.0,
                f"{compact(used)} of {compact(pool.context)} tok",
            )
            for session, state, used in pool.sessions
        ]
        kept = [("in RAM", pool.ram, pool.ram_cap, pool.ram_chats)]
        kept += (
            [("on SSD", pool.ssd, pool.ssd_cap, pool.ssd_chats)] if pool.ssd_cap else []
        )
        rows += [
            (
                f"kept {where}",
                used / cap if cap else 0.0,
                f"{used / 1024:.1f} of {cap / 1024:.0f} GiB · {chats} chat"
                + ("" if chats == 1 else "s"),
            )
            for where, used, cap, chats in kept
        ]
        for index, (part, share, numbers) in enumerate(rows):
            colour = GOOD if share < 0.6 else WARN if share < 0.85 else BAD
            table.add_row(
                name if index == 0 else "", part, Bar(share, colour, EDGE), numbers
            )
        if pool.lost:
            table.add_row(
                "",
                "lost",
                "",
                Text(f"{pool.lost} chats read again in full", style=BAD),
            )
    return table


def tiles(live: Live, now: float) -> dict[str, Tile]:
    active = live.active
    done = live.recent(200)
    speed = sum(r.rate for r in active if r.phase != "prompt")
    pyroclast_rates = [
        r.rate
        for r in done
        if r.rate and live.monitors[r.server].backend == "pyroclast"
    ]
    decode_title = "tok/s"
    peak = live.peak
    if not active and pyroclast_rates:
        # Pyroclast's final summaries are its only TPS while no request is active.
        speed = pyroclast_rates[0]
        decode_title = "tok/s · last"
        peak = max([live.peak, *pyroclast_rates])
    timed = [r for r in done if r.rate]
    average = sum(r.tokens for r in timed) / (
        sum(r.tokens / r.rate for r in timed) or 1
    )
    # Speed would mislead here: most of a long prompt is usually cached.
    latest = next((r for r in active + done if r.prompt), None)
    largest = max((r.prompt for r in done + active), default=0)
    lanes = sum(m.lanes for m in live.serving)
    busy = sum(1 for b in live.busy if b) / len(live.busy) * 100 if live.busy else 0.0
    served = sum(m.served for m in live.serving)
    took = sum(m.prompt_tokens for m in live.serving)
    made = sum(m.generated for m in live.serving)
    hit = next((r for r in done if r.hit is not None), None)
    hit_title = "cache hit %"
    hit_kind = "draft tokens accepted"
    if hit:
        backend = live.monitors[hit.server].backend
        if backend == "strata":
            hit_kind = "expert cache hits"
        elif backend == "pyroclast":
            hit_title = "experts in VRAM %"
            hit_kind = "of the last request"

    def value(number: float) -> str:
        return f"{number:.0f}" if number else "-"

    return {
        "decode": Tile(
            decode_title,
            value(speed),
            GOOD if speed else MUTED,
            f"peak {peak:.0f} · avg {average:.0f}",
        ),
        "prompt": Tile(
            "context tok",
            compact(latest.prompt) if latest else "-",
            ACCENT if latest in active else MUTED,
            f"largest {compact(largest)}",
        ),
        "flight": Tile(
            "in flight",
            f"{len(active)}/{lanes}",
            (WARN if len(active) == lanes else MEDIA) if active else MUTED,
            f"busy {busy:.0f}% · last {len(live.busy) // 60 + 1} min",
        ),
        "served": Tile(
            "requests",
            compact(served) if served else "-",
            NUMBER if served else MUTED,
            f"{compact(took)} in · {compact(made)} out",
        ),
        "hit": Tile(
            hit_title,
            value(hit.hit) if hit and hit.hit else "-",
            WARN if hit else MUTED,
            hit_kind if hit else "of the last request",
        ),
    }


class Splitter(Static):
    """A grip above the log; drag it to resize the log."""

    dragging = False

    def render(self) -> Text:
        return Text("╌╌╌  ⠿ drag  ╌╌╌")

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
            log.styles.height = max(3, min(height, self.screen.size.height - 8))


class PickList(OptionList):
    """An OptionList where a click only highlights; enter or a double-click acts."""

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
        Binding("2", "page('download')"),
        Binding("3", "page('bench')"),
        Binding("4", "page('video')"),
        Binding("5", "page('live')"),
        Binding("e", "video_from_clip('edit')"),
        Binding("x", "video_from_clip('extend')"),
        Binding("u", "video_from_clip('upscale')"),
        Binding("tab", "pane(1)", priority=True),
        Binding("shift+tab", "pane(-1)", priority=True),
        Binding("right", "pane(1)"),
        Binding("left", "pane(-1)"),
        Binding("n", "new"),
        Binding("d", "delete"),
        Binding("y", "confirm"),
        Binding("c", "cancel_download"),
        Binding("p", "projector"),
        Binding("slash", "search"),
        Binding("escape", "leave"),
        Binding("q", "quit"),
        # Textual reserves ctrl+c for copy and only hints at ctrl+q; quit like any terminal app.
        Binding("ctrl+c", "quit", priority=True),
        Binding("ctrl+l", "clear_log"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.procs: dict[str, asyncio.subprocess.Process] = {}
        self.profiles: dict[str, dict] = {}
        self.stacks: dict[str, list[str]] = {}
        # Running servers by profile: pid, address once listening, and live usage
        # (CPU % of the machine, GPU %, RAM, VRAM) from the last two samples.
        self.servers: dict[str, int] = {}
        self.urls: dict[str, str] = {}
        self.usage: dict[str, tuple[float, float, int, int]] = {}
        self.samples: dict[str, tuple[float, servers.Usage]] = {}
        self.system_sample: dict[str, int] = {}
        self.stopping: set[str] = set()
        # Profile-list row ids per profile and the tree branch each draws, so live
        # usage can redraw rows in place.
        self.rows: dict[str, list[tuple[str, str]]] = {}
        self.models: dict[str, Path] = {}
        self.projectors: dict[str, Path] = {}
        self.editing = ""
        self.edit_target: tuple[str, str] | None = None
        # A question awaiting y, and what y does.
        self.pending: tuple[str, Callable[[], object]] | None = None
        self.with_projector = True
        self.repo = ""
        self.repos: dict[str, tuple[ModelInfo, str]] = {}
        self.bench = {key: default for key, (_, _, default) in BENCH_SETTINGS.items()}
        self.results: list[tuple[str, str, str, str]] = []
        self.video = {key: default for key, (_, default, _) in VIDEO_SETTINGS.items()}
        self.clips: list[Path] = []
        self.live = Live()

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static(Text.assemble(("◆ ", ACCENT), ("lct", "bold")), id="title")
            yield Static("", id="meters")
            yield Static("", id="state")
        yield Tabs(
            Tab("Serve", id="serve"),
            Tab("Download", id="download"),
            Tab("Benchmark", id="bench"),
            Tab("Video", id="video"),
            Tab("Live", id="live"),
        )
        with ContentSwitcher(initial="serve-page"):
            with Horizontal(id="serve-page", classes="page"):
                with Vertical(classes="column panel", id="profiles-column") as panel:
                    panel.border_title = "Profiles"
                    yield PickList(id="profiles")
                with Vertical(classes="column panel") as panel:
                    panel.border_title = "Settings"
                    yield PickList(id="settings")
            with Vertical(id="download-page", classes="page"):
                with Horizontal(id="search-row"):
                    yield Label("Search")
                    yield Input(id="repo")
                with Horizontal():
                    with Vertical(classes="column panel") as panel:
                        panel.border_title = "Repositories"
                        yield Label("", id="results-heading", classes="heading")
                        yield PickList(id="results")
                    with VerticalScroll(classes="column panel") as panel:
                        panel.border_title = "Details"
                        yield Static(id="repo-info")
                        yield Label("", id="files-heading", classes="heading gap")
                        yield PickList(id="files")
                        yield Static(id="repo-summary", classes="gap")
            with Horizontal(id="bench-page", classes="page"):
                with Vertical(classes="column panel") as panel:
                    panel.border_title = "Model"
                    yield PickList(id="bench-model")
                with Vertical(classes="column panel") as panel:
                    panel.border_title = "Settings"
                    yield PickList(id="bench-settings")
                    yield Static(id="results-table", classes="gap")
            with Horizontal(id="video-page", classes="page"):
                with Vertical(classes="column panel") as panel:
                    panel.border_title = "Library"
                    yield PickList(id="clips")
                    yield Static(id="clip-info", classes="gap")
                with Vertical(classes="column panel") as panel:
                    panel.border_title = "Make"
                    yield PickList(id="video-settings")
                    yield Static(id="video-status", classes="gap")
            with VerticalScroll(id="live-page", classes="page"):
                with Horizontal(id="tiles"):
                    for key in ("decode", "prompt", "flight", "served", "hit"):
                        yield Static(id=f"tile-{key}", classes="tile")
                for key, title in (
                    ("lanes", "Lanes"),
                    ("pool", "Context · slots and kept chats"),
                    ("pulse", "Pulse · one column a second"),
                ):
                    panel = Static(id=key, classes="panel")
                    panel.border_title = title
                    yield panel
                with Horizontal(id="live-bottom"):
                    for key, title in (
                        ("recent", "Recent requests"),
                        ("tools", "Tools"),
                    ):
                        panel = Static(id=key, classes="panel")
                        panel.border_title = title
                        yield panel
        with Horizontal(id="editor"):
            yield Label("", id="editor-label")
            yield Input(id="editor-input")
        yield Splitter(id="splitter")
        log = RichLog(id="log", wrap=True, highlight=True, max_lines=5000)
        log.border_title = "Output"
        yield log
        yield Static(id="hints")

    def get_theme_variable_defaults(self) -> dict[str, str]:
        # Kanagawa's own selection colour; a tint of the accent reads as grey.
        return {"selection": "#2d4f67"}

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = "lct"
        self.query_one("#repo", Input).placeholder = "press / and type a model name"
        self.refresh_models()
        self.refresh_profiles()
        self.show_bench_settings()
        self.refresh_clips()
        self.show_video_settings()
        self.query_one("#profiles").focus()
        for name, pid in servers.running().items():
            self.follow_server(name, pid)
        self.set_interval(2, self.measure)
        self.set_interval(1, self.live.sample)
        self.set_interval(0.25, self.draw_live)

    def stop_children(self) -> None:
        """Stop downloads and benchmarks; servers are left running on purpose."""
        for proc in self.procs.values():
            interrupt(proc.pid)

    async def action_quit(self) -> None:
        self.stop_children()
        self.exit()

    # Shared plumbing: pages, panes, the edit line, status and hints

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
        if "video" not in self.procs:  # a running job shows its own progress there
            self.query_one("#video-status", Static).update(self.video_server_state())
        self.update_hints()

    def video_server_state(self) -> Text:
        if VIDEO_PROFILE in self.urls:
            return Text(f"● ComfyUI ready at {self.urls[VIDEO_PROFILE]}", style=GOOD)
        if VIDEO_PROFILE in self.servers:
            return Text("◌ ComfyUI loading", style=WARN)
        return Text("○ ComfyUI stopped · the first job starts it", style=MUTED)

    def update_hints(self) -> None:
        focused = self.focused
        context = self.page
        if self.edit_target:
            context = "editor"
        elif focused is self.query_one("#repo"):
            context = "search"
        elif (
            self.page != "download"
            and focused is not None
            and f"#{focused.id}" in PANES[self.page][1:]
        ):
            context = f"{self.page}-settings"
        if context == "download" and "download" in self.procs:
            context = "downloading"
        keys = HINTS[context]
        if context in ("download", "downloading"):
            state = "on" if self.with_projector else "off"
            keys = keys.replace("p projector", f"p projector-{state}")
        hints = hint_line(keys)
        if context not in ("editor", "search"):
            hints.append_text(hint_line("1-5 pages  q quit"))
        if self.pending:
            hints = Text(self.pending[0], style=WARN)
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
        self.query_one(PANES[page][0]).focus()
        self.update_state()

    def action_pane(self, step: int) -> None:
        """Move between the two panes of a page, never through every widget."""
        if self.edit_target:
            return
        panes = PANES[self.page]
        current = self.focused.id if self.focused else None
        index = next((i for i, p in enumerate(panes) if p == f"#{current}"), -1)
        self.query_one(panes[(index + step) % len(panes)]).focus()

    def action_leave(self) -> None:
        if self.edit_target:
            self.close_editor()
        elif self.focused is self.query_one("#repo"):
            self.query_one("#results").focus()

    def open_editor(self, target: tuple[str, str], label: str, value: str) -> None:
        self.edit_target = target
        self.query_one("#editor-label", Label).update(label)
        editor = self.query_one("#editor-input", Input)
        choices = {"model": self.models, "mmproj": self.projectors}.get(target[1])
        suggestions = ["none", *choices] if choices is not None else []
        if target[0] == "video":
            suggestions = list(VIDEO_SETTINGS[target[1]][2])
        editor.suggester = SuggestFromList(suggestions, case_sensitive=False)
        editor.value = value
        self.query_one("#editor").add_class("-open")
        editor.focus()

    def close_editor(self) -> None:
        if not self.edit_target:
            return
        page = self.edit_target[0]
        self.edit_target = None
        self.query_one("#editor").remove_class("-open")
        if page == self.page:
            self.query_one(PANES[page][1]).focus()
        self.update_hints()

    @on(Input.Submitted, "#editor-input")
    def apply_edit(self, event: Input.Submitted) -> None:
        if not self.edit_target:
            return
        page, key = self.edit_target
        value = event.value.strip()
        if page == "bench":
            self.bench[key] = value
            self.show_bench_settings()
        elif page == "video":
            if not self.save_video_setting(key, value):
                return
        elif not self.save_setting(key, value):
            return
        self.close_editor()

    def action_clear_log(self) -> None:
        self.query_one("#log", RichLog).clear()

    async def stream(
        self, name: str, cmd: list[str], on_line: Callable[[str], bool] | None = None
    ) -> int:
        """Stream a child's output to the log; on_line returns True to hide a line."""
        log = self.query_one("#log", RichLog)
        log.write(Text(f"$ {shlex.join(cmd)}", style=ACCENT))
        proc = self.procs[name] = await spawn(cmd)
        try:
            assert proc.stdout
            async for raw in proc.stdout:
                line = raw.decode(errors="replace").rstrip()
                if not (on_line and on_line(line)):
                    log.write(line)
            return await proc.wait()
        except asyncio.CancelledError:
            # Textual cancels workers when the app exits or crashes; the child
            # must not outlive it.
            interrupt(proc.pid)
            raise
        finally:
            del self.procs[name]

    def refresh_models(self) -> None:
        files = list_downloaded_models()
        self.models = {p.name: p for p in files if "mmproj" not in p.name.lower()}
        self.projectors = {p.name: p for p in files if "mmproj" in p.name.lower()}
        options = self.query_one("#bench-model", OptionList)
        options.clear_options()
        for name, path in self.models.items():
            options.add_option(Option(sized_row(path.stat().st_size, name), str(path)))
        if options.option_count:
            options.highlighted = 0

    # Serve page: profiles on the left, the highlighted profile's settings on the right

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
        self.profiles = {name: profile(args) for name, args in aliases.items()}
        self.render_profiles(select)

    def server_mark(self, name: str) -> tuple[str, str]:
        if name in self.urls:
            return "● ", GOOD
        return ("◌ ", WARN) if name in self.servers else ("○ ", MUTED)

    def render_profiles(self, select: str = "") -> None:
        """Stacks with their profiles nested under them, then the other profiles."""
        options = self.query_one("#profiles", OptionList)
        current = select or self.selected_row()
        options.clear_options()
        self.rows = {}
        grouped = {member for members in self.stacks.values() for member in members}

        def heading(title: str) -> None:
            options.add_option(
                Option(Text(title, style=f"bold {MUTED}"), disabled=True)
            )

        if self.stacks:
            heading("STACKS")
        for stack, members in self.stacks.items():
            options.add_option(Option(self.stack_label(stack), f"stack:{stack}"))
            for i, member in enumerate(members):
                branch = "└─ " if i == len(members) - 1 else "├─ "
                row = f"stack:{stack}/{member}"
                self.rows.setdefault(member, []).append((row, branch))
                if member in self.profiles:
                    options.add_option(Option(self.profile_label(member, branch), row))
        others = [name for name in self.profiles if name not in grouped]
        if self.stacks and others:
            options.add_option(Option(Text(""), disabled=True))
            heading("PROFILES")
        for name in others:
            self.rows[name] = [(name, "")]
            options.add_option(Option(self.profile_label(name), name))
        ids = [
            str(options.get_option_at_index(i).id) for i in range(options.option_count)
        ]
        # A renamed or newly saved profile is asked for by name; find its row.
        match = next(
            (
                i
                for i, row in enumerate(ids)
                if row == current or row.endswith(f"/{current}")
            ),
            None,
        )
        enabled = [
            i
            for i in range(options.option_count)
            if not options.get_option_at_index(i).disabled
        ]
        if enabled:
            options.highlighted = match if match is not None else enabled[0]
        self.show_settings()

    def name_width(self) -> int:
        """Pad names so the numbers after them line up, nested rows included."""
        widths = [len(name) for name in [*self.stacks, *self.profiles]]
        nested = [len(m) + 5 for members in self.stacks.values() for m in members]
        return min(max([*widths, *nested], default=0), 26) + 2

    def stack_label(self, stack: str) -> Text:
        members = self.stacks[stack]
        up = [m for m in members if m in self.servers]
        mark = "● " if up and len(up) == len(members) else "◐ " if up else "○ "
        label = Text.assemble(
            (mark, GOOD if up else MUTED),
            (stack[:21].ljust(self.name_width()), "bold"),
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
        indent = "   " + branch if branch else ""
        label = Text.assemble(
            (indent, MUTED),
            (mark, style),
            (name[:21].ljust(self.name_width() - len(indent)), style),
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
        elif details["backend"] == "comfyui":
            label.append("video · ComfyUI", style=MEDIA)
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
        for stack in self.stacks:
            options.replace_option_prompt(f"stack:{stack}", self.stack_label(stack))
        system, before = servers.system(), self.system_sample
        self.system_sample = system
        cpu = 0.0
        if before and system["cpu_total"] > before["cpu_total"]:
            busy = system["cpu_busy"] - before["cpu_busy"]
            cpu = busy / (system["cpu_total"] - before["cpu_total"]) * 100
        ram = system["ram_used"] / system["ram_total"] * 100
        line = Text.assemble(
            # Intel's limit is 100 °C; the 7900 XTX hotspot's is 110 °C.
            meter("cpu", cpu, temp=system.get("cpu_temp"), hot=90),
            meter("ram", ram, f"{system['ram_used'] / 1024**3:.0f}G"),
        )
        if "vram_total" in system:
            vram = system["vram_used"] / system["vram_total"] * 100
            line.append_text(
                meter("gpu", system["gpu_busy"], temp=system.get("gpu_temp"), hot=100)
            )
            line.append_text(
                meter("vram", vram, f"{system['vram_used'] / 1024**3:.1f}G")
            )
        self.query_one("#meters", Static).update(line)

    @on(OptionList.OptionHighlighted, "#profiles")
    def show_settings(self) -> None:
        self.editing = self.selected_profile()
        details = self.profiles.get(self.editing)
        options = self.query_one("#settings", OptionList)
        highlighted = options.highlighted
        options.clear_options()
        if self.editing.startswith("stack:"):
            stack = self.editing.removeprefix("stack:")
            rows = [("Stack", Text(stack, style="bold"))]
            for member in self.stacks[stack]:
                mark, style = self.server_mark(member)
                rows.append(("Profile", Text(mark + member, style=style)))
            rows.append(
                ("", Text(f"edit [stacks] in {get_profiles_path().name}", style=MUTED))
            )
            for label, value in rows:
                options.add_option(Option(setting_row(label, value), disabled=True))
            return
        if not details:
            empty = Text("No profiles yet. Press n to create one.", style=MUTED)
            options.add_option(Option(empty, disabled=True))
            return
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
        details = self.profiles[self.editing]
        value = self.editing if key == "name" else details[key]
        self.open_editor(("serve", key), SETTINGS[key], value)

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
        self.refresh_profiles(select=name)
        self.notify(f"Saved {name}", timeout=2)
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
        self.refresh_profiles(select=name)
        self.open_editor(("serve", "name"), SETTINGS["name"], name)

    def action_delete(self) -> None:
        name = self.editing
        if self.page == "serve" and name in self.profiles and not self.edit_target:
            question = f"press y to delete {name}, any other key keeps it"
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
            while True:
                # Check before reading, so lines written just before exit still show.
                running = servers.alive(pid)
                if chunk := file.readline():
                    partial += chunk
                    if not partial.endswith("\n"):
                        continue
                    # Progress bars redraw with \r; show only their latest state.
                    # Colour codes (ComfyUI logs) would print as raw escapes.
                    line = partial.rstrip().rsplit("\r", 1)[-1]
                    line, partial = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line), ""
                    if found := servers.address(line):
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

    # Live page

    def draw_live(self) -> None:
        if self.page != "live":
            return
        now = time.monotonic()
        for key, renderable in tiles(self.live, now).items():
            self.query_one(f"#tile-{key}", Static).update(renderable)
        self.query_one("#lanes", Static).update(lanes_view(self.live, now))
        self.query_one("#pool", Static).update(pool_view(self.live))
        self.query_one("#pulse", Static).update(Pulse(self.live))
        self.query_one("#recent", Static).update(recent_view(self.live, 12))
        self.query_one("#tools", Static).update(tools_view(self.live))

    # Download page: search as you type, details of the highlighted repository

    def action_search(self) -> None:
        if self.page == "download" and not self.edit_target:
            self.query_one("#repo", Input).focus()

    def action_projector(self) -> None:
        if self.page == "download":
            self.with_projector = not self.with_projector
            self.update_hints()

    @on(Input.Changed, "#repo")
    @work(exclusive=True, group="search")
    async def search(self) -> None:
        query = self.query_one("#repo", Input).value.strip()
        await asyncio.sleep(0.3)  # Wait for typing to pause before querying.
        heading = self.query_one("#results-heading", Label)
        results = self.query_one("#results", OptionList)
        if len(query) < 2:
            heading.update("")
            results.clear_options()
            return
        heading.update(f"Searching {query}…")
        try:
            found = await asyncio.to_thread(search_repos, query)
        except Exception as error:
            heading.update("")
            self.fail(f"Search failed: {error}")
            return
        results.clear_options()
        for info in found:
            popularity = (f"{compact(info.downloads)} ↓".rjust(7) + "   ", NUMBER)
            results.add_option(Option(Text.assemble(popularity, info.id), info.id))
        count = f"{len(found)} GGUF repositories" if found else "No GGUF repositories"
        heading.update(count)
        if found:
            results.highlighted = 0

    @on(Input.Submitted, "#repo")
    def open_results(self) -> None:
        self.query_one("#results").focus()

    @on(OptionList.OptionHighlighted, "#results")
    @work(exclusive=True, group="details")
    async def show_repo(self, event: OptionList.OptionHighlighted) -> None:
        repo = str(event.option.id)
        await asyncio.sleep(0.2)  # Skip repositories the cursor only passes over.
        if repo not in self.repos:
            loading = Text(f"Loading {repo}…", style=MUTED)
            self.query_one("#repo-info", Static).update(loading)
            try:
                self.repos[repo] = await asyncio.to_thread(repo_details, repo)
            except Exception as error:
                self.fail(f"Cannot load {repo}: {error}")
                return
        self.repo = repo
        info, card = self.repos[repo]
        self.query_one("#repo-info", Static).update(repo_view(info))
        summary = Text(card_summary(card), style=SOFT)
        self.query_one("#repo-summary", Static).update(summary)
        self.show_files(info)

    def show_files(self, info: ModelInfo) -> None:
        files = self.query_one("#files", OptionList)
        found = model_files(info)
        names = [
            Path(re.sub(r"-00001-of-0*(\d+)", r" (\1 parts)", n)).name for n, _ in found
        ]
        # Files share a long model-name prefix; drop it so the quant stays visible.
        prefix = os.path.commonprefix(names) if len(names) > 1 else ""
        prefix = prefix[: max(prefix.rfind("-"), prefix.rfind("_")) + 1]
        heading = f"{len(found)} model files" + (f" · {prefix}…" if prefix else "")
        self.query_one("#files-heading", Label).update(heading)
        files.clear_options()
        for (name, size), label in zip(found, names, strict=True):
            mark = "downloaded" if Path(name).name in self.models else ""
            files.add_option(
                Option(sized_row(size, label.removeprefix(prefix), mark), name)
            )
        if found:
            files.highlighted = 0

    @on(OptionList.OptionSelected, "#results")
    def open_repo(self) -> None:
        self.query_one("#files").focus()

    @on(OptionList.OptionSelected, "#files")
    def confirm_download(self, event: OptionList.OptionSelected) -> None:
        if "download" in self.procs:
            self.fail("A download is already running. Press c to cancel it.")
            return
        name, repo = str(event.option.id), self.repo
        size = dict(model_files(self.repos[repo][0])).get(name, 0)
        extra = " plus its projector" if self.with_projector else ""
        question = f"press y to download {Path(name).name} ({gib(size)}){extra}, any other key cancels"
        self.ask(question, lambda: self.download(repo, name))

    def action_cancel_download(self) -> None:
        if download := self.procs.get("download"):
            interrupt(download.pid)
            self.notify("Cancelling download", timeout=2)

    @work(group="download")
    async def download(self, repo: str, name: str) -> None:
        cmd = [*LCT, "pull", repo, "--file", name]
        if not self.with_projector:
            cmd.append("--no-mmproj")
        self.notify(f"Downloading {name}")
        self.update_hints()
        code = await self.stream("download", cmd)
        self.update_hints()
        if code:
            self.fail(f"Download of {name} stopped. See the output log.")
            return
        self.notify(f"Downloaded {name}")
        self.refresh_models()
        self.refresh_profiles()
        self.show_files(self.repos[repo][0])

    # Benchmark page

    def show_bench_settings(self) -> None:
        options = self.query_one("#bench-settings", OptionList)
        highlighted = options.highlighted
        options.clear_options()
        for key, (label, _, _) in BENCH_SETTINGS.items():
            value = self.bench[key]
            style = SOFT if key == "extra" else NUMBER
            shown = Text(value or "none", style=style if value else MUTED)
            options.add_option(Option(setting_row(label, shown), key))
        options.highlighted = highlighted or 0

    @on(OptionList.OptionSelected, "#bench-settings")
    def edit_bench_setting(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        self.open_editor(("bench", key), BENCH_SETTINGS[key][0], self.bench[key])

    @on(OptionList.OptionSelected, "#bench-model")
    def toggle_bench(self) -> None:
        if bench := self.procs.get("bench"):
            interrupt(bench.pid)
        else:
            self.run_bench()

    def show_results(self, note: str = "") -> None:
        table = Table(box=None, padding=(0, 3, 0, 0), header_style=MUTED)
        for column in ("Test", "t/s", ""):
            table.add_column(column)
        for _, test, speed, spread in self.results:
            table.add_row(
                Text(test, style=NUMBER),
                Text(speed, style=f"bold {GOOD}"),
                Text(spread, style=MUTED),
            )
        view = self.query_one("#results-table", Static)
        view.update(table if self.results else Text(note, style=MUTED))

    @work(group="bench")
    async def run_bench(self) -> None:
        options = self.query_one("#bench-model", OptionList)
        binary = get_llama_binary("llama-bench")
        if options.highlighted is None:
            self.fail("Download a model first.")
            return
        if not binary:
            self.fail("llama-bench not found. Run 'lct setup'.")
            return
        model = str(options.get_option_at_index(options.highlighted).id)
        cmd = [str(binary), "-m", model, "-o", "jsonl"]
        for key, (_, flag, _) in BENCH_SETTINGS.items():
            if flag and self.bench[key]:
                cmd += [flag, self.bench[key]]
        try:
            cmd += shlex.split(self.bench["extra"])
        except ValueError as error:
            self.fail(f"Extra args: {error}")
            return

        def collect(line: str) -> bool:
            if not line.startswith("{"):
                return False
            try:
                self.results.append(bench_row(json.loads(line)))
            except (json.JSONDecodeError, KeyError):
                return False
            self.show_results()
            return True

        self.results = []
        self.show_results(f"running {Path(model).name} · enter stops")
        self.update_state("◌ benchmarking", WARN)
        code = await self.stream("bench", cmd, collect)
        self.update_state()
        if code > 0:
            self.fail(f"llama-bench exited with code {code}. See the output log.")
        self.show_results("stopped")

    # Video page: the clip library on the left, what to make next on the right

    def refresh_clips(self, select: Path | None = None) -> None:
        folder = output_dir()
        found = folder.glob("*.mp4") if folder.is_dir() else []
        self.clips = sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
        options = self.query_one("#clips", OptionList)
        options.clear_options()
        for path in self.clips:
            options.add_option(Option(clip_row(path), str(path)))
        if not self.clips:
            empty = "No clips yet. Press tab, write a prompt and run ▶ make."
            options.add_option(Option(Text(empty, style=MUTED), disabled=True))
            self.query_one("#clip-info", Static).update("")
            return
        options.highlighted = self.clips.index(select) if select in self.clips else 0

    @on(OptionList.OptionHighlighted, "#clips")
    @work(exclusive=True, group="clip-info")
    async def show_clip(self, event: OptionList.OptionHighlighted) -> None:
        path = Path(str(event.option.id))
        info = self.query_one("#clip-info", Static)
        try:
            width, height, seconds = await asyncio.to_thread(probe, path)
        except (OSError, RuntimeError, ValueError, KeyError, IndexError):
            info.update(Text(f"Cannot read {path.name}", style=WARN))
            return
        rows: list[tuple[str, Text | str]] = [
            ("Size", Text(f"{width}×{height}", style=NUMBER)),
            ("Length", Text(f"{seconds:.1f} s", style=NUMBER)),
            ("File", Text(str(path), style=SOFT)),
        ]
        info.update(grid(rows))

    @on(OptionList.OptionSelected, "#clips")
    def play_clip(self, event: OptionList.OptionSelected) -> None:
        opener = shutil.which("xdg-open") or shutil.which("open")
        if not opener:
            self.fail("No xdg-open to play clips with.")
            return
        subprocess.Popen(
            [opener, str(event.option.id)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def action_video_from_clip(self, mode: str) -> None:
        """e, x or u on a library clip: edit, extend or upscale it next."""
        if self.page != "video" or self.edit_target or "video" in self.procs:
            return
        options = self.query_one("#clips", OptionList)
        if not self.clips or options.highlighted is None:
            self.fail("Make a clip first.")
            return
        source = str(options.get_option_at_index(options.highlighted).id)
        self.video |= {"mode": mode, "source": source}
        self.show_video_settings()
        settings = self.query_one("#video-settings", OptionList)
        settings.focus()
        settings.highlighted = settings.get_option_index(
            "run" if mode == "upscale" else "prompt"
        )

    def show_video_settings(self) -> None:
        options = self.query_one("#video-settings", OptionList)
        highlighted = options.highlighted
        options.clear_options()
        mode = self.video["mode"]
        empty = {"prompt": "describe the clip, or @file.txt", "seed": "random"}
        for key, (label, _, _) in VIDEO_SETTINGS.items():
            value = self.video[key]
            if key == "mode":
                shown = Text(value, style=f"bold {ACCENT}")
            elif key not in VIDEO_USES[mode]:
                shown = Text("–", style=MUTED)
            elif key == "source":
                shown = (
                    Text(Path(value).name, style=MEDIA)
                    if value
                    else Text(
                        "highlight a clip in the library, press e, x or u", style=MUTED
                    )
                )
            elif not value:
                shown = Text(empty.get(key, "none"), style=MUTED)
            else:
                shown = Text(value, style="" if key in ("prompt", "photos") else NUMBER)
            options.add_option(Option(setting_row(label, shown), key))
        options.add_option(Option(Text(""), disabled=True))
        running = "video" in self.procs
        action = Text(
            "■ stop" if running else f"▶ {mode}",
            style=f"bold {WARN if running else GOOD}",
        )
        options.add_option(Option(action, "run"))
        options.highlighted = highlighted or 0

    @on(OptionList.OptionSelected, "#video-settings")
    def edit_video_setting(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if key == "run":
            self.toggle_video()
        else:
            self.open_editor(("video", key), VIDEO_SETTINGS[key][0], self.video[key])

    def save_video_setting(self, key: str, value: str) -> bool:
        label, _, choices = VIDEO_SETTINGS[key]
        try:
            if choices and value not in choices:
                raise ValueError(f"{label} is one of: {', '.join(choices)}.")
            if key == "seconds":
                try:
                    seconds = float(value)
                except ValueError:
                    seconds = -1.0
                if not MIN_SECONDS <= seconds <= MAX_SECONDS:
                    raise ValueError(f"Seconds go from {MIN_SECONDS} to {MAX_SECONDS}.")
            if key == "seed" and value and not value.isdigit():
                raise ValueError(
                    "The seed is a whole number, or empty for a random one."
                )
            if key in ("source", "photos"):
                paths = [p.strip() for p in value.split(",") if p.strip()]
                if missing := [p for p in paths if not Path(p).expanduser().is_file()]:
                    raise ValueError(f"No such file: {', '.join(missing)}")
                value = ", ".join(str(Path(p).expanduser()) for p in paths)
        except ValueError as error:
            self.fail(str(error))
            return False
        self.video[key] = value
        self.show_video_settings()
        return True

    def toggle_video(self) -> None:
        if job := self.procs.get("video"):
            interrupt(job.pid)
            return
        try:
            command = video_command(self.video)
        except ValueError as error:
            self.fail(str(error))
            return
        self.run_video(command)

    def adopt_video_server(self) -> None:
        """Show the ComfyUI server a job started, like any server started here."""
        pid = servers.running().get(VIDEO_PROFILE)
        if pid and VIDEO_PROFILE not in self.servers:
            self.follow_server(VIDEO_PROFILE, pid)

    @work(group="video")
    async def run_video(self, command: list[str]) -> None:
        status = self.query_one("#video-status", Static)
        saved: list[Path] = []
        shown_stop = False

        def follow(line: str) -> bool:
            nonlocal shown_stop
            if not shown_stop:  # the job is running now, so ▶ becomes ■ stop
                shown_stop = True
                self.show_video_settings()
            text = line.strip()
            if text.startswith("Saved: "):
                saved.append(Path(text.removeprefix("Saved: ").rsplit(" (", 1)[0]))
            elif text.startswith("step ") or text.endswith("…"):
                status.update(Text(f"◌ {text}", style=WARN))
                if text.startswith("Starting ComfyUI"):
                    self.set_timer(2, self.adopt_video_server)
            return False

        status.update(Text("◌ starting…", style=WARN))
        self.update_state(f"◌ video {self.video['mode']}", WARN)
        code = await self.stream("video", command, follow)
        self.update_state()
        self.show_video_settings()
        self.adopt_video_server()
        if code == 0 and saved:
            status.update(Text(f"● saved {saved[-1].name}", style=GOOD))
            self.refresh_clips(select=saved[-1])
            self.notify(f"Saved {saved[-1].name}")
        else:
            status.update(Text("✕ stopped; see the output log", style=BAD))
            if code > 0:
                self.fail("The video job failed. See the output log.")
