"""Live request dashboard for the terminal UI."""

import math
import time
from collections import Counter
from dataclasses import dataclass
from statistics import median

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.table import Table
from rich.text import Text
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Static

from llamacpp_tuner.live import Live, Request

# Keep text neutral and distinguish telemetry from status on the terminal background.
INFO = "#a4c3ed"
ACCENT, GOOD = "#cefc72", "#7de6c3"
MUTED, SOFT, EDGE = "#9c9fa5", "#f1f1f3", "#48484b"
NUMBER, MEDIA, WARN, BAD = "#d9a385", "#b19bff", "#efba74", "#e68a7d"

LIVE_CSS = """
#tiles, #live-bottom { height: auto; }
.tile { width: 1fr; height: 3; padding: 0 1; }
#live-page .section {
    height: auto; padding: 0 1; margin-top: 1;
    border-top: blank $edge; border-title-color: $foreground; border-title-style: bold;
}
#recent { width: 3fr; }
#reuse, #latency { height: auto; padding: 0 1; margin-top: 1; }
#live-page.-compact #latency { margin-top: 0; }
#tools { width: 1fr; margin-left: 1; }
.-wide #tiles { border: round $edge; padding: 0 1; }
.-wide #live-page #pulse { border: round $edge; padding: 0 1; }
.-wide #live-page #latency { border-top: solid $edge; padding-top: 1; }
#live-page.-narrow #live-bottom { layout: vertical; }
#live-page.-narrow #recent, #live-page.-narrow #tools { width: 100%; margin-left: 0; }
#live-page.-compact .tile { height: 2; }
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
        Static(id="reuse"),
        section("lanes", "Server slots"),
        section("pulse", "Generation · 1 second per column"),
        section("pool", "Context & saved chats"),
        Static(id="latency"),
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
    compact_layout = page.size.height < 24 or slim
    waiting = not live.serving and not live.pools
    page.set_class(slim, "-slim")
    page.set_class(waiting, "-waiting")
    page.set_class(compact_layout, "-compact")
    page.set_class(page.size.width < 100, "-narrow")
    reuse = page.query_one("#reuse", Static)
    breakdown = (
        prompt_reuse(live, page.scrollable_content_region.width - 2)
        if page.screen.has_class("-wide")
        else None
    )
    reuse.display = breakdown is not None
    if breakdown:
        reuse.update(breakdown)
    pool = page.query_one("#pool", Static)
    pool.display = bool(live.pools)
    if live.pools:
        pool.update(pool_view(live))
    page.query_one("#lanes", Static).update(lanes_view(live, now, page.size.width))
    latency = page.query_one("#latency", Static)
    latency.display = page.query_one("#live-bottom").display = any(
        m.served for m in live.serving
    )
    if latency.display:
        latency.update(request_summary(live))
    if waiting:
        return
    for key, tile in tiles(live, now).items():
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
    "waiting": (WARN, "waiting"),
    "prompt": (NUMBER, "reading"),
    "thinking": (MEDIA, "thinking"),
    "answering": (GOOD, "answering"),
    "tool": (WARN, "tool"),
    "busy": (MUTED, "busy"),
}


@dataclass
class Tile:
    title: str
    value: str
    colour: str
    note: str

    def line(self) -> Text:
        return Text.assemble(
            (self.title.ljust(13), ACCENT),
            (self.value.rjust(7), f"bold {self.colour}"),
            ("   " + self.note.partition(" · ")[0], MUTED),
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
        yield Text(title, style=MUTED, no_wrap=True, overflow="ellipsis")
        yield Text(self.value, style=f"bold {self.colour}", no_wrap=True)
        note = (
            self.note
            if len(self.note) <= options.max_width
            else self.note.partition(" · ")[0]
        )
        yield Text(note, style=MUTED, no_wrap=True, overflow="ellipsis")


def steps(request: Request) -> Text:
    text = Text(no_wrap=True, overflow="ellipsis")
    for index, (phase, tool) in enumerate(request.steps):
        if index:
            text.append(" › ", style=MUTED)
        word = "read" if phase == "prompt" else PHASES[phase][1].removesuffix("ing")
        text.append(tool or word, style=MEDIA if tool else SOFT)
    return text


def lanes_view(live: Live, now: float, width: int) -> RenderableType:
    monitors = live.serving
    if not monitors:
        return Text.assemble(
            ("Waiting for server activity\n", f"bold {ACCENT}"),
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
        if monitor.stats_unavailable:
            warning = Text("Stats unavailable", style=WARN)
            if slim:
                table.add_row(Text.assemble(warning, "  ", monitor.name))
            else:
                table.add_row(monitor.name, "", "", warning)
            continue
        for lane, request in sorted(monitor.active.items()):
            name = Text.assemble((f"#{lane}  ", MUTED), (monitor.name, SOFT))
            state = Text.assemble(
                ("◌ ", WARN) if request.phase == "waiting" else ("● ", GOOD),
                (request.tool or PHASES[request.phase][1], SOFT),
            )
            progress = (
                Bar(request.read / request.prompt, ACCENT, EDGE)
                if request.phase == "prompt" and request.prompt
                else ""
            )
            elapsed = f"{monitor.elapsed(request, now):.0f} s"
            if request.phase == "prompt" and request.prompt:
                numbers = Text.assemble(
                    (f"{compact(request.read)}/{compact(request.prompt)}", SOFT),
                    (" tok  ", MUTED),
                    elapsed,
                )
            elif request.phase not in ("prompt", "waiting") and request.rate:
                numbers = Text.assemble(
                    (f"{request.tokens:,}", SOFT),
                    (" tok  ", MUTED),
                    (f"{request.rate:.1f}", GOOD),
                    (" t/s  ", MUTED),
                    elapsed,
                )
            else:
                numbers = Text(elapsed)
            if slim:
                table.add_row(Text.assemble(state, "  ", name))
                table.add_row(numbers)
            else:
                table.add_row(name, state, progress, numbers)
        idle = monitor.lanes - len(monitor.active)
        if idle > 0 and slim:
            table.add_row(Text.assemble((f"○ {idle} idle  ", MUTED), monitor.name))
        elif idle > 0:
            table.add_row(
                Text(monitor.name, style=SOFT),
                Text(f"○ {idle} idle", style=MUTED),
                "",
                Text(monitor.backend, style=MUTED),
            )
        if monitor.queued:
            queued = Text(f"{monitor.queued} queued", style=WARN)
            if slim:
                table.add_row(Text.assemble(queued, "  ", monitor.name))
            else:
                table.add_row(Text(monitor.name, style=SOFT), queued, "", "")
    return table


# Distinct strokes keep the slot timeline readable without relying on colour.
PHASE_MARKS = {
    "waiting": ("╌", WARN),
    "prompt": ("┄", INFO),
    "thinking": ("─", SOFT),
    "tool": ("═", MEDIA),
    "answering": ("━", GOOD),
    "busy": ("┈", MUTED),
}


def trace(rates: list[float], top: float, height: int) -> list[str]:
    """One second per cell, with four vertical samples per row using Braille dots."""
    rows = [[" "] * len(rates) for _ in range(height)]
    # Left and right dot masks from top to bottom in a Braille cell.
    left, right = (1, 2, 4, 64), (8, 16, 32, 128)
    previous = None
    for x, rate in enumerate(rates):
        if not rate:
            previous = None
            continue
        y = round((1 - rate / top) * (4 * height - 1))
        start = previous if previous is not None else y
        first, last = min(start, y), max(start, y)
        for row in range(first // 4, last // 4 + 1):
            dots = right[y % 4] if row == y // 4 else 0
            for i, mask in enumerate(left):
                if first <= row * 4 + i <= last:
                    dots |= mask
            rows[row][x] = chr(0x2800 + dots)
        previous = y
    return ["".join(row) for row in rows]


class Pulse:
    """Aggregate generation speed and each slot's activity on a shared time axis."""

    def __init__(self, live: Live, height: int) -> None:
        self.live = live
        self.height = height

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        label = 12
        width = max(options.max_width - label, 10)
        speed = [rate for rate, _ in list(self.live.speed)[-width:]]
        top = max(speed, default=0)
        if not top:
            if self.live.active and all(r.phase == "waiting" for r in self.live.active):
                yield Text("Waiting for a generation slot.", style=MUTED)
            elif any(r.phase == "prompt" for r in self.live.active):
                yield Text(
                    "Reading the prompt. The chart starts with the first generated tokens.",
                    style=MUTED,
                )
            elif not self.live.active and not any(m.served for m in self.live.serving):
                yield Text("Waiting for the first request.", style=MUTED)
                return
            else:
                yield Text("Waiting for a generation speed sample.", style=MUTED)
        else:
            for row, dots in enumerate(trace(speed, top, self.height)):
                axis = (
                    f"{top:.0f} t/s"
                    if row == 0
                    else "0"
                    if row == self.height - 1
                    else ""
                )
                line = Text.assemble(
                    (axis.rjust(label - 2), MUTED),
                    (" ┤" if axis else " │", EDGE),
                    " " * (width - len(dots)),
                    no_wrap=True,
                )
                for ch, rate in zip(dots, speed, strict=True):
                    if ch != " ":
                        line.append(ch, style=ACCENT)
                    elif rate / top > 1 - row / self.height:
                        line.append("⡱", style="#555f38" if row < 3 else "#3d422c")
                    else:
                        line.append(" ")
                yield line
        seen = set()
        for monitor in self.live.serving:
            for lane in range(monitor.lanes):
                trail = list(monitor.trail.get(lane, ()))[-width:]
                if not any(trail):
                    continue
                seen.update(phase for phase in trail if phase)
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
                    line.append(*PHASE_MARKS.get(phase, ("·", EDGE)))
                yield line
        if not top and not seen:
            return
        axis = Text(" " * label + " " * width, style=MUTED, no_wrap=True)
        step = 60 if width >= 120 else 30 if width >= 60 else 10
        for seconds in range(step, width, step):
            mark = f"-{seconds // 60}m" if seconds % 60 == 0 else f"-{seconds}s"
            x = label + width - 1 - seconds
            axis = axis[:x] + Text("╵" + mark, style=MUTED) + axis[x + len(mark) + 1 :]
        yield axis[: label + width - 3] + Text("now", style=MUTED)
        if seen:
            legend = Text(" " * label if width >= 54 else "")
            for phase, (mark, colour) in PHASE_MARKS.items():
                if phase in seen:
                    legend.append(mark * 2, style=colour).append(
                        f" {PHASES[phase][1]}   ", style=MUTED
                    )
            yield legend


def duration(seconds: float, estimated: bool) -> str:
    if not seconds:
        return "—"
    if seconds < 0.001:
        return "<1ms"
    value = f"{seconds * 1000:.0f}ms" if seconds < 1 else f"{seconds:.1f}s"
    return ("~" if estimated else "") + value


def elapsed_seconds(live: Live, request: Request) -> float:
    # Pyroclast estimates write time from its rounded rate. Without a rate
    # the summary includes only read time, which would understate the duration.
    if (
        live.monitors[request.server].backend == "pyroclast"
        and request.tokens > 1
        and not request.rate
    ):
        return 0
    return request.seconds


def prompt_reuse(live: Live, width: int) -> Text | None:
    """Only Pyroclast summaries distinguish newly read tokens from the full prompt."""
    last = max(
        (m.done[-1] for m in live.serving if m.backend == "pyroclast" and m.done),
        key=lambda request: request.order,
        default=None,
    )
    if not last or not last.prompt or last.read > last.prompt:
        return None

    def percent(count: int) -> str:
        share = count / last.prompt
        if 0 < share < 0.001:
            return "<0.1%"
        if 0.999 < share < 1:
            return ">99.9%"
        return f"{share:.1%}"

    # Only completed logs use "read" to mean fresh tokens. Live slot progress
    # also counts the prefix that was already cached.
    cached = last.prompt - last.read
    reused = Text(f"Reused  {cached:,}  {percent(cached)}   ", style=NUMBER)
    fresh = Text(f"   Fresh  {last.read:,}  {percent(last.read)}", style=INFO)
    cells = width - reused.cell_len - fresh.cell_len
    if cells < 1:
        return None
    split = round(cells * cached / last.prompt)
    heading = Text.assemble(
        ("Last prompt   ", f"bold {SOFT}"),
        (f"{last.prompt:,} tokens   ", SOFT),
        (last.server, MUTED),
    )
    timing = ""
    if last.read and last.read_seconds:
        timing = f"   Read in {last.read_seconds:.2f}s   {last.read / last.read_seconds:,.0f} t/s"
    heading.truncate(width - len(timing), overflow="ellipsis", pad=True)
    heading.append(timing, style=INFO)
    return Text.assemble(
        heading,
        "\n",
        reused,
        ("⣿" * split, NUMBER),
        ("⣶" * (cells - split), INFO),
        fresh,
        no_wrap=True,
    )


def request_summary(live: Live) -> Text:
    done = live.recent(100)
    summary = Text(f"Last {len(done)}", style=ACCENT)
    timed = [r for r in done if elapsed_seconds(live, r)]
    times = sorted(r.seconds for r in timed)
    if len(times) != len(done):
        summary.append(f"   {len(times)} timed", style=MUTED)
    if times:
        estimated = any(live.monitors[r.server].backend == "pyroclast" for r in timed)
        summary.append("   median ", style=MUTED).append(
            duration(median(times), estimated), style=SOFT
        )
        if len(times) > 1:
            # Nearest rank. With fewer than 20 samples this would just be the maximum.
            label = "p95" if len(times) >= 20 else "max"
            tail = times[-1 - len(times) // 20]
            summary.append(f"   {label} ", style=MUTED).append(
                duration(tail, estimated), style=SOFT
            )
    outcomes = Counter(r.end for r in done if r.end not in ("", "stop", "tool_calls"))
    for end, count in outcomes.most_common():
        summary.append(f"   {end} {count}", style=WARN if end == "length" else BAD)
    return summary


HIT_LABELS = {
    "llama.cpp": ("draft accepted", "draft"),
    "strata": ("expert cache hit", "cache"),
    "pyroclast": ("experts in VRAM", "VRAM"),
}


def recent_view(live: Live, limit: int, slim: bool = False) -> RenderableType:
    done = live.recent(limit)
    if not done:
        return Text("Finished requests appear here.", style=MUTED)
    several = len(live.serving) > 1
    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        header_style=MUTED,
        show_edge=False,
    )
    if several:
        table.add_column("server", style=SOFT, no_wrap=True, max_width=10)
    table.add_column("flow", ratio=1, no_wrap=True)
    if not slim:
        table.add_column("in", justify="right", style=SOFT)
        table.add_column("out", justify="right", style=SOFT)
        table.add_column("time", justify="right", style=SOFT)
    table.add_column("tok/s", no_wrap=True, justify="right", style=INFO)
    metrics = {live.monitors[r.server].backend for r in done if r.hit is not None}
    if metrics:
        header = "metric"
        if len(metrics) == 1:
            full, short = HIT_LABELS[next(iter(metrics))]
            header = short if slim else full
        table.add_column(header, justify="right", style=SOFT, no_wrap=True)
    for request in done:
        backend = live.monitors[request.server].backend
        speed = f"{request.rate:.1f}" if request.rate else "—"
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
                duration(elapsed_seconds(live, request), backend == "pyroclast"),
            ]
        )
        hit = "—"
        if request.hit is not None:
            label = HIT_LABELS[backend][1] + " " if len(metrics) > 1 else ""
            hit = f"{label}{request.hit:.0f}%"
        table.add_row(
            *([request.server] if several else []),
            flow,
            *totals,
            speed,
            *([hit] if metrics else []),
        )
    return table


def tools_view(live: Live) -> RenderableType:
    tools: Counter[str] = Counter()
    ends: Counter[str] = Counter()
    for monitor in live.serving:
        tools.update(monitor.tools)
        # llama.cpp logs a slot release without a finish reason.
        if monitor.backend == "llama.cpp":
            if monitor.served:
                ends["released"] += monitor.served
        else:
            ends.update(monitor.ends)
    if not tools and not ends:
        return Text("Tool calls are counted here.", style=MUTED)
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column(no_wrap=True, style=SOFT, max_width=14)
    table.add_column(ratio=1)
    table.add_column(justify="right", style=SOFT)
    most = max(tools.values(), default=1)
    for tool, calls in tools.most_common(8):
        table.add_row(tool, Bar(calls / most, MUTED), str(calls))
    ending = Text("\n" if tools else "")
    for end, times in ends.most_common():
        ending.append(f"{end} ", style=MUTED).append(
            f"{times}   ",
            style=SOFT if end in ("stop", "tool_calls", "released") else BAD,
        )
    return Group(table, ending)


class Bar:
    """A thin bar with an optional track."""

    def __init__(self, share: float, style: str, track: str = "") -> None:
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
    table.add_column(no_wrap=True, justify="right", style=SOFT)  # numbers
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
            colour = MUTED if share < 0.6 else WARN if share < 0.85 else BAD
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
    speed = sum(r.rate for r in active if r.phase not in ("prompt", "waiting"))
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
    latest = next((r for r in active or done if r.prompt), None)
    largest = max((r.prompt for r in done + active), default=0)
    lanes = sum(m.lanes for m in live.serving if not m.stats_unavailable)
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
            SOFT if latest else MUTED,
            f"max {compact(largest)}" if largest else "input tokens",
        ),
        "flight": Tile(
            "in flight",
            f"{len(active)}/{lanes}" if lanes else "—",
            SOFT if active else MUTED,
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
            SOFT if hit else MUTED,
            hit_kind if hit else "no data",
        ),
    }


# A 16 by 7 cell ring uses the terminal's 2 by 4 Braille dots. Precompute the
# shape so a live update only recolours the arc and changes its centre label.
def _dial_shape() -> list[list[tuple[str, float]]]:
    shape = []
    for row in range(7):
        cells = []
        for col in range(16):
            bits = 0
            for dx, masks in enumerate(((1, 2, 4, 64), (8, 16, 32, 128))):
                for dy, mask in enumerate(masks):
                    radius = math.hypot(
                        (2 * col + dx - 15.5) * 0.875, 4 * row + dy - 13.5
                    )
                    if 10.5 <= radius <= 14:
                        bits |= mask
            angle = math.atan2((col - 7.5) * 1.75, 3 - row) % math.tau
            cells.append((chr(0x2800 + bits) if bits else " ", angle / math.tau))
        shape.append(cells)
    return shape


_DIAL = _dial_shape()


def _gauge(share: float, caption: str, color: str) -> list[Text]:
    rows = []
    value = f"{share:.0%}"
    if 0 < share < 0.01:
        value = "<1%"
    elif 0.99 < share < 1:
        value = ">99%"
    for y, cells in enumerate(_DIAL):
        row = Text()
        for x, (dot, angle) in enumerate(cells):
            if y == 3 and 4 <= x < 12:
                if x == 4:
                    row.append(value.center(8), style=f"bold {SOFT}")
                continue
            row.append(dot, style=color if angle < share else EDGE)
        rows.append(row)
    rows.append(Text(caption.center(16), style=MUTED))
    return rows


def _reply_chart(live: Live, name: str, width: int) -> list[Text]:
    """Each bar is a completed reply from the server named above the chart."""
    monitor = live.monitors[name]
    last = monitor.done[-1]
    gauges = []
    pool = live.pools.get(name)
    if pool and pool.context and pool.sessions:
        used = max(used for _, _, used in pool.sessions)
        gauges.append(_gauge(used / pool.context, "Max context", MEDIA))
    elif monitor.backend == "pyroclast" and last.prompt and last.read <= last.prompt:
        gauges.append(_gauge(1 - last.read / last.prompt, "Last reuse", MEDIA))
    if last.hit is not None:
        gauges.append(_gauge(last.hit / 100, HIT_LABELS[monitor.backend][0], ACCENT))

    span = width - 21 * len(gauges)
    replies = list(monitor.done)[-(span // 3) :]
    peak = max((r.rate for r in replies), default=0)
    if not peak:
        return []
    rows = [Text() for _ in range(7)]
    for request in replies:
        tool = request.end == "tool_calls" or any(
            step == "tool" for step, _ in request.steps
        )
        colors = (
            ("#574a83", "#655699", "#7361af", "#816dc6", "#907bdc", "#a18cec", MEDIA)
            if tool
            else (
                "#4d6031",
                "#627c3c",
                "#789748",
                "#8eb452",
                "#a5d15c",
                "#bbe96a",
                ACCENT,
            )
        )
        height = 7 * request.rate / peak
        for y, row in enumerate(reversed(rows)):
            part = min(8, max(0, round((height - y) * 8)))
            glyph = " ▁▂▃▄▅▆▇█"[part]
            row.append(
                glyph * 2, style=colors[min(6, round(6 * (y + 1) / max(1, height)))]
            ).append(" ")
    legend = Text(f"Last {len(replies)} replies   ", style=MUTED)
    legend.append("● ", style=ACCENT).append("Text   ", style=MUTED)
    legend.append("● ", style=MEDIA).append("Tool   ", style=MUTED)
    legend.append(f"Peak {peak:.0f} t/s", style=SOFT)
    rows.append(legend)
    for y, row in enumerate(rows):
        row.truncate(span, pad=True, overflow="ellipsis")
        for gauge in gauges:
            row.append("     ").append_text(gauge[y])
    return rows


def serve_activity(
    live: Live,
    urls: dict[str, str],
    servers: dict[str, int],
    width: int,
    expanded: bool,
    uptimes: dict[str, int],
    *,
    chart: bool,
) -> Text:
    """Lead with the busiest server. Keep last-request data distinct from live counters."""
    if not servers:
        empty = Text("○  No servers running", MUTED)
        if expanded:
            empty.append(
                "\n\nChoose a profile or stack and press Enter to start.", style=SOFT
            )
        return empty

    active = Counter(r.server for r in live.active)
    names = sorted(servers, key=lambda n: (active[n], n in urls), reverse=True)
    rows: list[Text] = []
    shown = names[:2] if len(names) > 3 else names
    for index, name in enumerate(shown):
        url = urls.get(name, "")
        monitor = live.monitors.get(name)
        requests = list(monitor.active.values()) if monitor else []
        last = monitor.done[-1] if monitor and monitor.done else None
        speed = sum(r.rate for r in requests if r.phase not in ("prompt", "waiting"))
        if monitor and monitor.stats_unavailable:
            colour, state = WARN, "Stats unavailable"
        elif len(requests) > 1:
            colour, state = GOOD, f"{len(requests)} active"
        elif requests:
            colour, state = PHASES[requests[0].phase]
            state = requests[0].tool or state
        elif not url:
            colour, state = WARN, "Starting"
        else:
            colour, state = MUTED, "Idle" if monitor and monitor.backend else "Ready"

        heading = (
            Text("●  ", GOOD)
            if url and not (monitor and monitor.stats_unavailable)
            else Text("◌  ", WARN)
        )
        heading.append(name, style=f"bold {SOFT}")
        address = (
            url if len(name) + len(url) + 5 <= width else url.removeprefix("http://")
        )
        if expanded or index:
            if heading.cell_len + len(state) + len(address) + 5 > width:
                address = address.removeprefix("http://")
            heading.truncate(
                max(8, width - len(address) - len(state) - 5), overflow="ellipsis"
            )
            heading.append("   " + state, style=colour)
        heading.truncate(max(8, width - len(address) - 2), overflow="ellipsis")
        if address:
            heading.pad_right(max(2, width - heading.cell_len - len(address)))
            heading.append(address, style=MUTED)
        rows.append(heading)
        if index:
            continue

        request = requests[0] if requests else last
        rate = speed if requests else last.rate if last else 0
        output = (
            sum(r.tokens for r in requests) if requests else last.tokens if last else 0
        )
        queue = monitor.queued if monitor else None
        if not expanded:
            status = Text("   " + state, style=f"bold {colour}")
            if rate:
                status.append(
                    f"  {rate:.1f} t/s" + ("" if requests else " last"),
                    style=INFO if requests else SOFT,
                )
            if queue:
                status.append(f"   {queue} queued", style=WARN)
            if output:
                status.append(f"   {compact(output)} out", style=SOFT)
            if request and request.prompt:
                status.append(f"   {compact(request.prompt)} prompt", style=MUTED)
            rows.append(status)
            continue

        meta = Text(f"   PID {servers[name]}", style=MUTED)
        if name in uptimes:
            minutes = uptimes[name] // 60
            age = (
                f"{minutes // 60}h {minutes % 60:02}m"
                if minutes
                else f"{uptimes[name]}s"
            )
            meta.append("   up " + age)
        if monitor and monitor.backend:
            meta.append(f"   {monitor.backend}   {monitor.served:,} served")
        rows.append(meta)
        if not monitor or not monitor.backend or monitor.stats_unavailable:
            continue

        fields = [
            (
                "Generation" if requests else "Last speed",
                f"{rate:.1f} t/s" if rate else "—",
                GOOD if requests and rate else SOFT,
            ),
            ("Slots", f"{len(requests)} / {monitor.lanes}", SOFT),
        ]
        if queue is not None:
            fields.append(("Queued", str(queue), WARN if queue else SOFT))
        if request and request.prompt and len(requests) <= 1:
            fields.append(
                ("Prompt" if requests else "Last prompt", compact(request.prompt), SOFT)
            )
        fields.append(
            (
                "Output" if requests else "Last output",
                compact(output) if request else "—",
                SOFT,
            )
        )
        length = max(10, width // len(fields))
        titles, values = Text(), Text()
        for label, value, style in fields:
            titles.append(
                (
                    label.removeprefix("Last ").capitalize()
                    if len(label) >= length
                    else label
                ).ljust(length),
                style=MUTED,
            )
            values.append(value.ljust(length), style=f"bold {style}")
        rows.extend([Text(), titles, values])

        if last and last.read_seconds and last.read:
            read = Text("Last read    ", style=MUTED)
            read.append(f"{last.read:,} tokens in {last.read_seconds:.2f}s", style=SOFT)
            read.append(f"   {last.read / last.read_seconds:,.0f} t/s", style=ACCENT)
            rows.append(read)
        if chart and width >= 96 and len(monitor.done) >= 4:
            rows.append(Text())
            rows.extend(_reply_chart(live, name, width))
        pool = live.pools.get(name)
        if pool and pool.sessions and pool.context:
            used = max(used for _, _, used in pool.sessions)
            rows.append(
                Text(
                    f"Context      {compact(used)} / {compact(pool.context)}   ·   busiest slot",
                    style=MUTED,
                )
            )

    if len(names) > len(shown):
        rows.append(Text(f"   +{len(names) - len(shown)} more servers", style=ACCENT))
    for row in rows:
        row.truncate(max(width, 1), overflow="ellipsis")
    return Text("\n", no_wrap=True).join(rows)
