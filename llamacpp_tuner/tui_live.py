"""Live request dashboard for the terminal UI."""

import time
from collections import Counter
from dataclasses import dataclass

from rich.color import Color, blend_rgb
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Static

from llamacpp_tuner.live import Live, Request

# Sumi inks from Hopus. The terminal supplies the background.
ACCENT, GOOD = "#e7c384", "#abc698"
MUTED, SOFT, EDGE = "#bab4a5", "#e1daca", "#5b554d"
NUMBER, MEDIA, WARN, BAD = "#d9a385", "#c8aac0", "#efba74", "#e68a7d"

LIVE_CSS = """
#tiles, #live-bottom { height: auto; }
.tile {
    width: 1fr; height: 3; padding: 0 1;
    margin-right: 1; border-left: thick $edge;
}
#tile-decode { border-left: thick $success; }
#tile-flight { border-left: thick $media; }
#tile-prompt { border-left: thick $number; }
#tile-hit { border-left: thick $warning; margin-right: 0; }
#live-page .section {
    height: auto; padding: 0 1;
    border-top: solid $edge; border-title-color: $accent;
    border-title-style: bold; margin-top: 1;
}
#recent { width: 3fr; }
#tools { width: 1fr; margin-left: 1; }
#live-page.-narrow #live-bottom { layout: vertical; }
#live-page.-narrow #recent, #live-page.-narrow #tools { width: 100%; margin-left: 0; }
#live-page.-narrow .tile { border-left: none; }
#live-page.-compact .tile { height: 2; }
#live-page.-large .tile { height: 5; }
#live-page.-slim #tiles { layout: vertical; }
#live-page.-slim .tile { width: 100%; height: 1; margin: 0; }
#live-page.-compact .section { padding-bottom: 0; margin-top: 0; }
#live-page.-waiting #tiles, #live-page.-waiting #pulse { display: none; }
#live-page.-waiting #lanes { height: 100%; content-align: center middle; text-align: center; border: none; margin: 0; }
"""


def live_page() -> VerticalScroll:
    def section(key: str, title: str) -> Static:
        panel = Static(id=key, classes="section")
        panel.border_title = title
        return panel

    return VerticalScroll(
        Horizontal(
            *(
                Static(id=f"tile-{key}", classes="tile")
                for key in ("decode", "flight", "prompt", "served", "hit")
            ),
            id="tiles",
        ),
        section("lanes", "Server slots"),
        section("pulse", "Generation · 1 second per column"),
        section("pool", "Context & saved chats"),
        Horizontal(
            section("recent", "Recent requests"),
            section("tools", "Tools & finishes"),
            id="live-bottom",
        ),
        id="live-page",
        classes="page",
    )


def draw_live(page: VerticalScroll, live: Live) -> None:
    now = time.monotonic()
    slim = page.size.width < 58
    large = page.app.size.width >= 120 and page.app.size.height >= 32
    page.set_class(large, "-large")
    compact_layout = page.size.height < 24 or slim
    waiting = not live.serving and not live.pools
    page.set_class(slim, "-slim")
    page.set_class(waiting, "-waiting")
    page.set_class(compact_layout, "-compact")
    page.set_class(page.size.width < 100, "-narrow")
    pool = page.query_one("#pool", Static)
    pool.display = bool(live.pools)
    if live.pools:
        pool.update(pool_view(live))
    page.query_one("#lanes", Static).update(lanes_view(live, now, page.size.width))
    page.query_one("#live-bottom").display = any(m.served for m in live.serving)
    if waiting:
        return
    for key, tile in tiles(live, now).items():
        tile.large = large
        page.query_one(f"#tile-{key}", Static).update(tile.line() if slim else tile)
    page.query_one("#pulse", Static).update(Pulse(live, 3 if compact_layout else 5))
    page.query_one("#recent", Static).update(recent_view(live, 12, slim))
    page.query_one("#tools", Static).update(tools_view(live))


def compact(count: int | None) -> str:
    count = count or 0
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if count >= size:
            return f"{count / size:.3g}{suffix}"
    return str(count)


PHASES = {  # phase: colour, word
    "prompt": (NUMBER, "reading"),
    "thinking": (MEDIA, "thinking"),
    "answering": (GOOD, "answering"),
    "tool": (WARN, "tool"),
    "busy": (MUTED, "busy"),
}


def shade(colour: str, toward: str, amount: float) -> Style:
    """colour moved part of the way toward another, for fading tails and gradients."""
    rgb = blend_rgb(
        Color.parse(colour).get_truecolor(), Color.parse(toward).get_truecolor(), amount
    )
    return Style(color=Color.from_triplet(rgb))


# Six half-rows keep five characters legible in a 19-column tile.
DIGITS = {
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
    "/": ("  █", " █ ", "█  "),
    "%": ("▄ ▄", " ▞ ", "▀ ▀"),
    "k": ("█  ", "█▄▀", "█ █"),
    "M": ("█▄█", "█▀█", "█ █"),
    "B": ("█▀▄", "█▀▄", "█▄▀"),
    "-": ("   ", "━━━", "   "),
}


@dataclass
class Tile:
    title: str
    value: str
    colour: str
    note: str
    large: bool = False

    def line(self) -> Text:
        return Text.assemble(
            (self.title.upper().ljust(13), MUTED),
            (self.value.ljust(7), f"bold {self.colour}"),
            (self.note.partition(" · ")[0], MUTED),
            no_wrap=True,
            overflow="ellipsis",
        )

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        title = (
            self.title
            if len(self.title) <= options.max_width
            else self.title.replace("tok/s · last", "last t/s")
        )
        yield Text(
            title.upper(), style=f"bold {SOFT}", no_wrap=True, overflow="ellipsis"
        )
        if self.large and all(c in DIGITS for c in self.value):
            for row in range(3):
                line = " ".join(DIGITS[c][row] for c in self.value)
                if len(line) > options.max_width:
                    line = self.value if row == 1 else ""
                yield Text(line, style=shade(self.colour, EDGE, row * 0.10))
        else:
            yield Text(self.value, style=f"bold {self.colour}", no_wrap=True)
        note = (
            self.note
            if len(self.note) <= options.max_width
            else self.note.partition(" · ")[0]
        )
        yield Text(note, style=MUTED, no_wrap=True, overflow="ellipsis")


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


def lanes_view(live: Live, now: float, width: int) -> RenderableType:
    monitors = live.serving
    if not monitors:
        return Text.assemble(
            ("╶────  ◇  ────╴", ACCENT),
            ("\n\nWaiting for server activity\n", f"bold {SOFT}"),
            ("Press ", MUTED),
            ("1", f"bold {ACCENT}"),
            (" to choose a profile, then ", MUTED),
            ("Enter", f"bold {ACCENT}"),
            (" to start.", MUTED),
            justify="center",
        )
    table = Table.grid(padding=(0, 1), expand=True)
    slim = width < 58
    if slim:
        table.add_column(no_wrap=True)
    else:
        table.add_column(no_wrap=True, max_width=min(32, width - 50))
        table.add_column(no_wrap=True, max_width=16)
        table.add_column(ratio=1)
        table.add_column(no_wrap=True, justify="right")
    for monitor in monitors:
        for lane, request in sorted(monitor.active.items()):
            name = Text.assemble((f"#{lane}  ", MUTED), (monitor.name, SOFT))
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
            if slim:
                table.add_row(Text.assemble(state, "  ", name))
                table.add_row(numbers)
            else:
                table.add_row(name, state, Stream(request, now), numbers)
        idle = monitor.lanes - len(monitor.active)
        if idle > 0 and slim:
            table.add_row(Text.assemble((f"○ {idle} idle  ", MUTED), monitor.name))
        elif idle > 0:
            table.add_row(
                Text(monitor.name, style=SOFT),
                Text(f"○ {idle} idle", style=MUTED),
                Stream(None, now),
                Text(monitor.backend, style=MUTED),
            )
    return table


class Pulse:
    """Generation speed over time, coloured by what was running, above each lane's history."""

    def __init__(self, live: Live, height: int) -> None:
        self.live = live
        self.height = height

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        label = 12
        width = max(options.max_width - label, 10)
        speed = list(self.live.speed)[-width:]
        top = max((rate for rate, _ in speed), default=0)
        if not top:
            if any(r.phase == "prompt" for r in self.live.active):
                yield Text(
                    "Reading the prompt. The chart starts with the first generated tokens.",
                    style=MUTED,
                )
            elif not self.live.active and not any(m.served for m in self.live.serving):
                yield Text("Waiting for the first request.", style=MUTED)
                return
            else:
                yield Text("Waiting for a generation speed sample.", style=MUTED)
        speed = [(0.0, "")] * (width - len(speed)) + speed
        for row in range(self.height if top else 0, 0, -1):
            line = Text(no_wrap=True)
            axis = f"{top:.0f} t/s" if row == self.height else "0" if row == 1 else ""
            line.append(
                axis.rjust(label - 2) + " ┤" if axis else " " * (label - 1) + "│",
                style=MUTED if axis else EDGE,
            )
            for value, phase in speed:
                eighths = round(value / top * self.height * 8) - (row - 1) * 8
                colour = PHASES.get(phase, (MUTED, ""))[0]
                if eighths >= 8:
                    line.append(
                        "█",
                        style=shade(colour, EDGE, 0.45 * (1 - row / self.height)),
                    )
                elif eighths > 0:
                    line.append(" ▁▂▃▄▅▆▇"[eighths], style=colour)
                else:
                    line.append("·" if row == 1 else " ", style=EDGE)
            yield line
        has_trail = False
        for monitor in self.live.serving:
            for lane in range(monitor.lanes):
                trail = list(monitor.trail.get(lane, ()))[-width:]
                if not any(trail):
                    continue
                has_trail = True
                trail = [""] * (width - len(trail)) + trail
                line = Text(
                    (
                        f"slot {lane}"
                        if len(self.live.serving) == 1
                        else f"#{lane} {monitor.name}"
                    ).ljust(label - 1)[: label - 1]
                    + " ",
                    style=SOFT,
                    no_wrap=True,
                )
                for phase in trail:
                    line.append(*(("▆", PHASES[phase][0]) if phase else ("▁", EDGE)))
                yield line
        if not top and not has_trail:
            return
        axis = Text(" " * label + " " * width, style=MUTED, no_wrap=True)
        for minute in range(1, (width - 1) // 60 + 1):
            mark = f"-{minute}m"
            x = label + width - 1 - minute * 60
            axis = axis[:x] + Text("╵" + mark, style=MUTED) + axis[x + len(mark) + 1 :]
        yield axis[: label + width - 3] + Text("now", style=MUTED)
        legend = Text(" " * label if width >= 54 else "")
        for phase in ("prompt", "thinking", "tool", "answering", "busy"):
            colour, word = PHASES[phase]
            legend.append("▆ ", style=colour).append(f"{word}   ", style=MUTED)
            if phase == "tool" and options.max_width < 54:
                legend.append("\n")
        yield legend


def recent_view(live: Live, limit: int, slim: bool = False) -> RenderableType:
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
    table.add_column("flow", ratio=1, no_wrap=True)
    if not slim:
        table.add_column("in", justify="right", style=NUMBER)
        table.add_column("out", justify="right", style=NUMBER)
        table.add_column("time", justify="right", style=SOFT)
    table.add_column("tok/s", no_wrap=True)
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
        totals = (
            []
            if slim
            else [
                compact(request.prompt) if request.prompt else "—",
                compact(request.tokens),
                f"{request.seconds:.0f}s",
            ]
        )
        hit = f"{request.hit:.0f}%" if request.hit is not None else "—"
        table.add_row(*([request.server] if several else []), flow, *totals, speed, hit)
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
    ending = Text("\n" if tools else "")
    for end, times in ends.most_common():
        ending.append(f"{end} ", style=MUTED).append(
            f"{times}   ", style=GOOD if end in ("stop", "tool_calls") else BAD
        )
    return Group(table, ending)


class Bar:
    """A thin bar with an optional track."""

    def __init__(self, share: float, style: Style | str, track: str = "") -> None:
        self.share, self.style, self.track = min(share, 1.0), style, track

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        filled = round(self.share * options.max_width)
        bar = Text(
            "━" * filled,
            style=self.style,
            no_wrap=True,
        )
        if self.track:
            bar.append("─" * (options.max_width - bar.cell_len), style=self.track)
        yield bar


SESSION_STATES = {"decoding": "writing", "generating": "writing"}  # in the lanes' words


def pool_view(live: Live) -> RenderableType:
    """Each Strata server's context: its sessions, then the chats it keeps in RAM and on the SSD."""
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
    hit_title = "accepted"
    hit_kind = "draft tokens"
    if hit:
        backend = live.monitors[hit.server].backend
        if backend == "strata":
            hit_title = "cache hit"
            hit_kind = "expert cache"
        elif backend == "pyroclast":
            hit_title = "experts"
            hit_kind = "in VRAM"

    def value(number: float) -> str:
        return f"{number:.0f}" if number else "-"

    return {
        "decode": Tile(
            decode_title,
            value(speed),
            GOOD if speed else MUTED,
            f"peak {peak:.0f} · avg {average:.0f}"
            if peak or average
            else "generation speed",
        ),
        "prompt": Tile(
            "prompt",
            compact(latest.prompt) if latest else "-",
            NUMBER if latest in active else MUTED,
            f"max {compact(largest)}" if largest else "input tokens",
        ),
        "flight": Tile(
            "in flight",
            f"{len(active)}/{lanes}",
            (WARN if len(active) == lanes else MEDIA) if active else MUTED,
            f"busy {busy:.0f}% · {len(live.busy)}s",
        ),
        "served": Tile(
            "requests",
            compact(served),
            SOFT,
            f"{compact(took)} in · {compact(made)} out",
        ),
        "hit": Tile(
            hit_title if hit else "hit rate",
            f"{hit.hit:.0f}%" if hit and hit.hit is not None else "-",
            WARN if hit else MUTED,
            hit_kind if hit else "no data",
        ),
    }


def serve_activity(
    live: Live,
    urls: dict[str, str],
    servers: dict[str, int],
    width: int,
    profiles: dict[str, dict],
) -> Text:
    """Show the busiest server first and the combined generation history below it."""
    if not servers:
        empty = Text("○  No servers running", MUTED)
        if width >= 37:
            empty.append("    Enter", style=f"bold {ACCENT}").append(
                " starts", style=SOFT
            )
            if width >= 67:
                empty.append(" the selected profile or stack", style=SOFT)
        empty.truncate(max(width, 1), overflow="ellipsis")
        return empty

    active = Counter(r.server for r in live.active)
    names = sorted(servers, key=lambda n: (active[n], n in urls), reverse=True)
    rows = []
    shown = names[:2] if len(names) > 3 else names
    for index, name in enumerate(shown):
        url = urls.get(name, "")
        monitor = live.monitors.get(name)
        requests = list(monitor.active.values()) if monitor else []
        last = monitor.done[-1] if monitor and monitor.done else None
        speed = sum(r.rate for r in requests if r.phase != "prompt")
        if len(requests) > 1:
            colour, state = GOOD, f"{len(requests)} active"
        elif requests:
            colour, state = PHASES[requests[0].phase]
            state = requests[0].tool or state
        elif not url:
            colour, state = WARN, "Starting"
        else:
            colour, state = MUTED, "Idle" if monitor and monitor.backend else "Ready"

        status = Text(state, style=f"bold {colour}")
        if speed:
            status.append(f"  {speed:.1f} t/s", style=f"bold {GOOD}")
        elif not requests and last and last.rate:
            status.append(f"  {last.rate:.1f} t/s last", style=NUMBER)

        address = url if width >= 60 else url.removeprefix("http://")
        heading = Text("●  ", GOOD) if url else Text("◌  ", WARN)
        heading.append(name, style=f"bold {SOFT}")
        if not index and (profile := profiles.get(name)):
            engine = profile["backend"]
            context = profile["ctx"]
            description = f"   ·   {engine}"
            if context:
                description += f"   ·   {int(context):,} context"
            if heading.cell_len + len(description) + len(address) + 4 <= width:
                heading.append(description, style=MUTED)
        if index:
            heading.truncate(
                max(8, width - status.cell_len - len(address) - 4), overflow="ellipsis"
            )
            heading.append("  ").append_text(status)
        heading.truncate(max(8, width - len(address) - 2), overflow="ellipsis")
        if address:
            heading.pad_right(max(2, width - heading.cell_len - len(address)))
            heading.append(address, style=NUMBER)
        rows.append(heading)
        if index:
            continue

        details = Text("   ").append_text(status)
        pool = live.pools.get(name)
        request = requests[0] if requests else last
        if pool and pool.sessions and pool.context:
            used = max(used for _, _, used in pool.sessions)
            details.append(
                f"  {compact(used)}/{compact(pool.context)} ctx", style=NUMBER
            )
        elif request and request.prompt and len(requests) <= 1:
            if requests and request.phase == "prompt":
                details.append(
                    f"  {compact(request.read)}/{compact(request.prompt)} read",
                    style=NUMBER,
                )
            else:
                details.append(f"  {compact(request.prompt)} prompt", style=NUMBER)
        tokens = (
            sum(r.tokens for r in requests) if requests else last.tokens if last else 0
        )
        if tokens and details.cell_len + 12 <= width:
            details.append(f"   {compact(tokens)} out", style=SOFT)
        if monitor and monitor.served and details.cell_len + 16 <= width:
            details.append(f"   {monitor.served:,} served", style=MUTED)
        rows.append(details)

    if len(names) > len(shown):
        rows.append(Text(f"   +{len(names) - len(shown)} more servers", style=ACCENT))
    history = list(live.speed)[-max(1, width - 26) :]
    peak = max((rate for rate, _ in history), default=0)
    if peak:
        chart = Text(f"   {len(history)}s  ", style=MUTED)
        for rate, phase in history:
            bar = "▁▂▃▄▅▆▇█"[round(7 * rate / peak)]
            chart.append(bar, style=PHASES[phase][0] if rate else EDGE)
        chart.append(f"  peak {peak:.0f} t/s", style=MUTED)
        rows.append(chart)
    for row in rows:
        row.truncate(max(width, 1), overflow="ellipsis")
    return Text("\n", no_wrap=True).join(rows)
