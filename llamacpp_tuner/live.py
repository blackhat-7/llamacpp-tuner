"""Requests in flight and served, read from server logs and Pyroclast stats, and
the context a Strata server holds."""

import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count

HISTORY = 900  # samples kept, one a second: the last 15 minutes

# Strata prints one progress line a second per request, and no slot ids.
READ = re.compile(r"reading the prompt: (?:([\d,]+) of )?([\d,]+) tokens, ([\d.]+) s")
GENERATE = re.compile(
    r"(thinking|answering|writing a tool call: (.+?)|tool call complete): "
    # "of max 32768 tokens" or, since v0.2.9, "of budget 16384 (max 32000) tokens"
    r"([\d,]+) of [^,]*tokens, ([\d.]+) tok/s, ([\d.]+) s"
)
DONE = re.compile(
    r"done: ([\d,]+) tokens in ([\d.]+) s \(([\d.]+) tok/s\) \((\w+), cancel=\w+\)"
    r"(?:, expert cache ([\d.]+)% hit)?"
)
# llama-server logs a slot's start and end, generation speed every few seconds, and
# exact timings at the end.
SLOTS = re.compile(r"n_slots = (\d+)")
SLOT = re.compile(r"slot +(\w+): id +(\d+) \| task -?\d+ \| (.*)")
PROGRESS = re.compile(r"prompt processing, n_tokens = +(\d+), progress = ([\d.]+)")
# Our Muse prefill patch (engines/llama.cpp/muse-turbo/prefill.patch) reads a long cold
# prompt's prefix on two GPUs first, logging only these lines until it finishes.
PREFILL = re.compile(r"dual GPU prefill: (\d+)/(\d+) tokens submitted")
GENERATING = re.compile(r"n_gen = +(\d+), tg = +([\d.]+) t/s")
TIMING = re.compile(r"\s*(prompt eval|eval|total) time = +([\d.]+) ms / +(\d+) tokens")
DRAFT = re.compile(r"draft acceptance = ([\d.]+)")
# Pyroclast prints one summary when a request finishes. Its /stats endpoint supplies
# the in-flight token counter; the summary supplies the exact final measurements.
PYROCLAST = re.compile(
    r"^\d{2}:\d{2}:\d{2}Z (?:\[(\d+)\] )?read ([\d,]+) of ([\d,]+) tokens in ([\d.]+) s"
    r"(?: \(conversation restored\))? \| wrote ([\d,]+) at ([\d.]+) tok/s, "
    r"[\d.]+ per pass, ([\d.]+)% of experts in VRAM"
    r"(?: \| \d+ picture\(s\))?(?: \| JSON, [\d,]+ tokens redrawn)? \| (\w+)$"
)
# Strata's engine log (its run config's "log"): the SSD tier, where the conversation cache
# keeps the chats RAM cannot, and kept chats lost. Each run starts with "engine started".
ENGINE_STARTED = re.compile(r"^\[strata\] .*engine started: ")
SSD_TIER = re.compile(r"conversation cache: SSD tier in .*, up to (\d+) MiB")
ON_SSD = re.compile(r"conversation cache: .*; on SSD (\d+), (\d+) MiB$")
LOST = re.compile(r"conversation cache: could not (?:read \d+ tokens back|spill)")
EVICTED = re.compile(r"conversation cache: evicted (\d+) parked")

_finished = count()


def number(text: str) -> int:
    return int(text.replace(",", ""))


@dataclass
class Request:
    server: str
    lane: int
    started: float
    phase: str = "busy"  # prompt, thinking, answering, tool, waiting, or unknown
    tool: str = ""
    prompt: int = 0  # prompt tokens; 0 when unknown, such as a fully cached prompt
    read: int = 0  # prompt tokens read so far
    tokens: int = 0
    rate: float = 0.0  # generated tokens per second
    seconds: float = 0.0
    read_seconds: float | None = None
    end: str = ""  # why it stopped: stop, length, disconnect
    hit: float | None = None  # cache hit %, draft acceptance %, or experts in VRAM %
    steps: list[tuple[str, str]] = field(default_factory=list)  # (phase, tool) in order
    order: int = 0  # finishing order across all servers

    def enter(self, phase: str, tool: str = "") -> None:
        self.phase, self.tool = phase, tool
        if not self.steps or self.steps[-1] != (phase, tool):
            self.steps.append((phase, tool))


@dataclass
class Pool:
    """A Strata server's context: the chats in its sessions (the solo path and the slots),
    and the chats it keeps for their next turn, in RAM and then on the SSD. Sizes in MiB."""

    context: int = 0  # the most tokens a session holds
    # (name, state, tokens): the solo path while it runs, then each slot
    sessions: list[tuple[str, str, int]] = field(default_factory=list)
    ram: int = 0
    ram_cap: int = 0
    ram_chats: int = 0
    ssd: int = 0
    ssd_cap: int = 0  # 0: no SSD tier
    ssd_chats: int = 0
    lost: int = 0  # kept chats dropped: each is read again in full

    def status(self, metrics: dict) -> None:
        """Take the sessions and the RAM tier from the server's /metrics."""
        live = metrics.get("live", {})
        slots = live.get("slots", [])
        cache = metrics.get("conversation_cache", {})
        self.context = metrics.get("engine", {}).get("context") or 0
        self.sessions = [
            (
                f"slot {index}",
                slot.get("state", ""),
                slot.get("held_tokens")
                or (slot.get("prompt_tokens") or 0) + (slot.get("generated") or 0),
            )
            for index, slot in enumerate(slots)
        ]
        # A request alone runs on the solo path, a session of its own beside the slots.
        # /metrics shows it only at the top of "live", and only while it runs.
        if (
            live.get("prompt_tokens")
            and not (live.get("waiting") or live.get("admitting"))
            and all(slot.get("state") == "idle" for slot in slots)
        ):
            solo = live["prompt_tokens"] + (live.get("generated") or 0)
            self.sessions.insert(0, ("solo", live.get("state", ""), solo))
        self.ram = (cache.get("bytes") or 0) >> 20
        self.ram_cap = cache.get("budget_mib") or 0
        self.ram_chats = cache.get("parked") or 0

    def feed(self, line: str) -> None:
        """Take the SSD tier and lost chats from a line of the engine's log."""
        if ENGINE_STARTED.match(line):
            self.ssd = self.ssd_cap = self.ssd_chats = self.lost = 0
        elif found := SSD_TIER.search(line):
            self.ssd_cap = int(found[1])
        elif found := ON_SSD.search(line):
            self.ssd_chats, self.ssd = int(found[1]), int(found[2])
        elif LOST.search(line):
            self.lost += 1
        # With an SSD tier, a chat evicted from RAM goes there instead.
        elif (found := EVICTED.search(line)) and not self.ssd_cap:
            self.lost += int(found[1])


class Monitor:
    """One server's lanes (parallel slots), fed its log line by line."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.backend = (
            ""  # "strata", "llama.cpp", or "pyroclast" once a line shows which
        )
        self.lanes = 1
        self.queued: int | None = None
        self.stats_unavailable = False
        self.active: dict[int, Request] = {}
        self.done: deque[Request] = deque(maxlen=200)
        self.served = self.prompt_tokens = self.generated = 0
        self.tools: Counter[str] = Counter()
        self.ends: Counter[str] = Counter()
        self.trail: dict[int, deque[str]] = {}  # each lane's phase, one per sample
        # Pyroclast's /stats counters are cumulative; deltas give the live rate.
        self.pyroclast_total = 0
        self.pyroclast_sample: float | None = None

    def feed(self, line: str, now: float) -> None:
        if line.startswith("[strata] "):
            self.backend = "strata"
            self.strata(line.removeprefix("[strata] "), now)
        elif line.startswith("Pyroclast listening at "):
            self.backend = "pyroclast"
        elif found := PYROCLAST.search(line):
            self.backend = "pyroclast"
            self.pyroclast_done(found, now)
        elif found := SLOT.search(line):
            self.backend = "llama.cpp"
            self.llama(found[1], int(found[2]), found[3], now)
        elif found := SLOTS.search(line):
            self.lanes = int(found[1])

    def open(self, lane: int, now: float) -> Request:
        if lane not in self.active:
            self.active[lane] = Request(self.name, lane, now)
        return self.active[lane]

    def close(self, lane: int) -> None:
        request = self.active.pop(lane)
        request.order = next(_finished)
        self.done.append(request)
        self.served += 1
        self.prompt_tokens += request.prompt
        self.generated += request.tokens
        self.ends[request.end or "stop"] += 1

    def strata(self, text: str, now: float) -> None:
        if text.startswith("the engine stopped"):
            self.active.clear()
        elif found := READ.match(text):
            request = self.open(0, now)
            request.enter("prompt")
            request.prompt = number(found[2])
            request.read = number(found[1] or found[2])
            request.seconds = float(found[3])
        elif found := GENERATE.match(text):
            request = self.open(0, now)
            phase = found[1] if found[1] in ("thinking", "answering") else "tool"
            # "tool call complete" names no tool: it ends the one being written.
            tool = found[2] or (request.tool if phase == "tool" else "")
            if (
                phase == "tool"
                and tool
                and (request.phase, request.tool) != ("tool", tool)
            ):
                self.tools[tool] += 1
            request.enter(phase, tool)
            request.tokens, request.rate = number(found[3]), float(found[4])
            request.seconds = float(found[5])
        elif found := DONE.match(text):
            request = self.open(0, now)
            request.tokens, request.seconds = number(found[1]), float(found[2])
            request.rate, request.end = float(found[3]), found[4]
            request.hit = float(found[5]) if found[5] else None
            if not request.steps:  # too short for a progress line
                request.enter("answering")
            self.close(0)

    def pyroclast_done(self, found: re.Match[str], now: float) -> None:
        lane = int(found[1] or 0)
        request = self.open(lane, now)
        request.prompt = number(found[3])
        request.read = number(found[2])
        request.tokens = number(found[5])
        request.rate = float(found[6])
        request.hit = float(found[7])
        request.end = found[8]
        read_seconds = float(found[4])
        # The summary has read time and a rounded rate, not total request time.
        write_seconds = (
            max(request.tokens - 1, 0) / request.rate if request.rate else 0.0
        )
        request.seconds = read_seconds + write_seconds
        phase = "tool" if request.end == "tool_calls" else "answering"
        request.steps = [("prompt", ""), (phase, "")]
        # Only the single-slot timer excludes time waiting in the queue.
        if found[1] is None:
            request.read_seconds = read_seconds or None
            self.pyroclast_sample = None
        self.close(lane)

    def pyroclast_stats(self, stats: dict | None, now: float) -> None:
        self.backend = "pyroclast"
        self.stats_unavailable = stats is None
        if stats is None:
            self.active.clear()
            self.queued = None
            self.pyroclast_sample = None
            return
        self.queued = stats.get("queued")
        if agents := stats.get("agents"):
            self.lanes = len(agents)
            for agent in agents:
                lane = agent["slot"]
                state = agent["state"]
                if state == "idle":
                    self.active.pop(lane, None)
                    continue
                request = self.open(lane, now)
                request.prompt = agent["prompt"]
                request.read = agent["read"]
                request.enter(
                    {
                        "reading": "prompt",
                        "writing": "answering",
                        "waiting": "waiting",
                    }.get(state, "busy")
                )
                if state != "writing":
                    request.rate = 0.0
                elif (
                    self.pyroclast_sample is not None
                    and now > self.pyroclast_sample
                    and request.started < now
                ):
                    request.rate = max(0, agent["written"] - request.tokens) / (
                        now - self.pyroclast_sample
                    )
                request.tokens = agent["written"]
            self.pyroclast_sample = now
            return
        total = int(stats.get("tokens_total") or 0)
        # With one slot, /stats omits agents. Active includes requests in the
        # queue, and the read counters are cumulative, not this prompt's size.
        request = self.active.get(0)
        if stats.get("decoding"):
            request = self.open(0, now)
            if self.pyroclast_sample is not None:
                written = max(total - self.pyroclast_total, 0)
                request.tokens += written
                if request.phase == "answering" and now > self.pyroclast_sample:
                    request.rate = written / (now - self.pyroclast_sample)
            request.enter("answering")
        elif (stats.get("active") or 0) > (self.queued or 0):
            if request and request.phase == "answering":
                self.active.pop(0)
            self.open(0, now).enter("prompt")
        else:
            # The summary will add the exact finished request.
            self.active.pop(0, None)
        self.pyroclast_total = total
        self.pyroclast_sample = now

    def llama(self, event: str, lane: int, text: str, now: float) -> None:
        if event == "launch_slot_":
            self.active[lane] = Request(self.name, lane, now)
            return
        request = self.active.get(lane)
        if request is None:
            return
        if event == "release":
            # Short requests finish before any progress line names their phases.
            if request.prompt and not request.steps:
                request.enter("prompt")
            if request.tokens:
                request.enter("answering")
            if not request.steps:  # embeddings and other prompt-only work
                request.enter("busy")
            self.close(lane)
        elif found := PREFILL.match(text):
            request.enter("prompt")
            # Only a lower bound: the rest of the prompt is read after this prefix.
            request.read, request.prompt = int(found[1]), int(found[2])
        elif found := PROGRESS.match(text):
            request.enter("prompt")
            request.read, progress = int(found[1]), float(found[2])
            request.prompt = round(request.read / progress) if progress else 0
        elif found := GENERATING.match(text):
            # llama-server does not say whether it is thinking or answering.
            request.enter("answering")
            request.tokens, request.rate = int(found[1]), float(found[2])
        elif found := TIMING.match(text):
            seconds, tokens = float(found[2]) / 1000, int(found[3])
            if found[1] == "prompt eval":
                request.prompt = request.read = tokens
            elif found[1] == "eval":
                request.tokens = tokens
                request.rate = tokens / seconds if seconds else 0.0
            else:
                request.seconds = seconds
        elif found := DRAFT.search(text):
            request.hit = float(found[1]) * 100

    def elapsed(self, request: Request, now: float) -> float:
        # Strata's lines carry the request's own clock; llama-server's do not.
        return request.seconds if self.backend == "strata" else now - request.started

    def sample(self) -> None:
        for lane in range(self.lanes):
            request = self.active.get(lane)
            trail = self.trail.setdefault(lane, deque(maxlen=HISTORY))
            trail.append(request.phase if request else "")


class Live:
    """Every running server's monitor, plus once-a-second history across them."""

    def __init__(self) -> None:
        self.monitors: dict[str, Monitor] = {}
        self.pools: dict[str, Pool] = {}  # Strata servers only
        # Total generation speed and what the fastest request was doing, per sample.
        self.speed: deque[tuple[float, str]] = deque(maxlen=HISTORY)
        self.busy: deque[int] = deque(maxlen=HISTORY)
        self.peak = 0.0

    def feed(self, server: str, line: str) -> None:
        if server not in self.monitors:
            self.monitors[server] = Monitor(server)
        self.monitors[server].feed(line, time.monotonic())

    def pyroclast(self, server: str, stats: dict | None) -> None:
        if server not in self.monitors:
            self.monitors[server] = Monitor(server)
        self.monitors[server].pyroclast_stats(stats, time.monotonic())

    def forget(self, server: str) -> None:
        self.monitors.pop(server, None)
        self.pools.pop(server, None)

    @property
    def serving(self) -> list[Monitor]:
        """Monitors of model servers; others (ComfyUI, Jeeves) log no requests."""
        return [m for m in self.monitors.values() if m.backend]

    @property
    def active(self) -> list[Request]:
        return [r for m in self.serving for r in m.active.values()]

    def sample(self) -> None:
        for monitor in self.serving:
            monitor.sample()
        # Prompt reading has no generation speed yet, so it adds nothing.
        generating = [r for r in self.active if r.phase not in ("prompt", "waiting")]
        fastest = max(generating, key=lambda r: r.rate, default=None)
        total = sum(r.rate for r in generating)
        self.peak = max(self.peak, total)
        self.speed.append((total, fastest.phase if fastest else ""))
        self.busy.append(len(self.active))

    def recent(self, limit: int) -> list[Request]:
        done = [r for m in self.serving for r in m.done]
        return sorted(done, key=lambda r: r.order)[-limit:][::-1]
