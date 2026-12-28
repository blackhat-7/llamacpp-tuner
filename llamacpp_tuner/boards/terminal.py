"""Browse and compare the bundled leaderboard without contacting a server."""

from __future__ import annotations

import asyncio
from subprocess import SubprocessError

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from ..tui_live import ACCENT, GOOD, MUTED, NUMBER, SOFT, WARN
from . import client
from .ranking import DEFAULT_REPLY_TOKENS


def _table_line(
    width: int, show_target: bool, row: dict | None = None, marker: str = " "
) -> Text:
    """Reserve room for the fit result even in a narrow SSH pane."""
    recipe = row["recipe"] if row else {}
    fields = [("Quant", 10, recipe.get("quant"), ACCENT)]
    if width >= 54:
        fields.append(("Engine", 13, recipe.get("engine"), SOFT))
    if width >= 100:
        owner = recipe.get("repo", "").split("/")[0]
        fields.append(("Publisher", 13, owner, MUTED))
    if width >= 117:
        fields.append(("Method", 15, recipe.get("method"), MUTED))
    if width >= 82:
        size = f"{recipe['size_gib']:5.1f}" if row else ""
        fields.append(("  GiB", 5, size, NUMBER))
    fit = row["fit"] if row else ""
    fields.append(("Fit", 8, fit, WARN if fit == "excluded" else SOFT))
    if show_target and width >= 71:
        target = row["target"] if row else ""
        fields.append(
            (
                "Target",
                7,
                target,
                GOOD if target == "met" else WARN if target == "missed" else SOFT,
            )
        )
    if width >= 65:
        fields.append(("Evidence", 10, row["evidence"] if row else "", MUTED))
    model_width = width - 2 - sum(length + 1 for _, length, _, _ in fields)
    fields.insert(0, ("Model", max(1, model_width), recipe.get("model"), SOFT))
    line = Text(marker, style=ACCENT)
    for heading, length, value, color in fields:
        cell = Text(value or heading, style=color if row else MUTED)
        cell.truncate(length, overflow="ellipsis", pad=True)
        line.append(" ").append_text(cell)
    return line


def _report(row: dict, answer: dict, runs: list[dict]) -> Text:
    recipe = row["recipe"]
    text = Text().append(recipe["id"], style=f"bold {ACCENT}")
    text.append(f"  ·  {row['fit']}  ·  {row['evidence']}\n", style=SOFT)
    text.append(
        f"{recipe['model']}  ·  {recipe['quant']}  ·  {recipe['method']}\n", style=SOFT
    )
    text.append(
        f"{recipe['engine']} {recipe.get('build', '')}  ·  {recipe['backend']}  ·  {row['placement']}\n",
        style=MUTED,
    )
    text.append("Tags   " + ", ".join(recipe["tags"]) + "\n", style=MUTED)
    if recipe.get("base_created"):
        text.append(
            f"Hub   {recipe['base_created']} · {recipe['base_repo']}\n", style=MUTED
        )
    if score := row["quant_test"]:
        text.append(
            f"OpenEvals TB 2.1   {score['score']:g}% ({score['low']:g}–{score['high']:g}%), {score['effort']} effort{' (provisional)' if score['provisional'] else ''}. Label only. Hash unconfirmed.\n{answer['quant_source']}\n",
            style=SOFT,
        )
    if row["trial_reason"]:
        text.append("Why test   " + row["trial_reason"] + "\n", style=SOFT)
    if row["target"] != "not_requested":
        text.append("Performance target   " + row["target"] + "\n", style=SOFT)
    q = answer["query"]
    text.append(
        f"Per agent   {q['context']:,} input + {q['reply_tokens']:,} reply = {answer['window']:,} tokens\n",
        style=SOFT,
    )
    text.append(
        f"Weights   {recipe['size_gib']:.2f} GiB  ·  KV {recipe.get('kv', 'unknown')}",
        style=NUMBER,
    )
    if row["kv_gib"] is not None:
        text.append(f"  ·  {row['kv_gib']:.2f} GiB estimated cache", style=NUMBER)
    for device in row["per_device"]:
        text.append(
            f"\n{device['name']}   ≥{device['required_gib']:.2f} GiB required",
            style=SOFT,
        )
        if (free := device["headroom_gib"]) is not None:
            text.append(f"  ·  ≤{free:.2f} GiB left", style=WARN if free < 0 else SOFT)
    if row["tps"]:
        low, high = row["tps"]
        text.append(
            f"\n{row['evidence'].title()}   {low:g}–{high:g} tok/s", style=NUMBER
        )
    if row["quality"] is not None:
        text.append(
            f"  ·  {row['quality']:.0%} passed  ·  {row['tasks_per_hour']:.1f} tasks/hour",
            style=NUMBER,
        )
    if traffic := row["traffic"]:
        scope = (
            "weights and KV" if traffic["scope"] == "weights_and_cache" else "KV only"
        )
        text.append(
            f"\nOne read at this target   {traffic['gbs']:.1f} GB/s ({scope})",
            style=MUTED,
        )
        if traffic["source"]:
            text.append(
                f"\nReference peak   {traffic['limit']:g} GB/s · {traffic['source']}",
                style=MUTED,
            )
    for study in answer["model_tests"]:
        if recipe["model"] in study["scores"]:
            text.append(
                f"\nBase model   {study['benchmark']} {study['scores'][recipe['model']]:g} · {study['scope']}\n{study['source']}",
                style=MUTED,
            )
    for reason in row["reasons"]:
        text.append("\n" + reason, style=SOFT)
    text.append("\n\nNext test   ", style=ACCENT).append(
        answer["next_test"], style=SOFT
    )
    text.append("\n\n" + recipe["notes"] + "\n", style=SOFT)
    text.append(recipe["source"] + "\n" + "\n".join(recipe["files"]), style=MUTED)
    for key in ("draft", "projector"):
        if part := recipe.get(key):
            text.append(
                f"\n{key.title()}   {part['repo']} / {part['file']}", style=MUTED
            )
    text.append(f"\n\nCatalog   {answer['date']}  ·  {answer['snapshot']}", style=MUTED)
    for run in runs:
        if run["id"] not in row["run_ids"]:
            continue
        text.append(
            f"\n\n{run['evidence'].title()}   {run['date']}  ·  {run['hardware']}  ·  {run['task']}",
            style=ACCENT,
        )
        if run.get("context"):
            text.append(f"  ·  {run['context']:,} tokens", style=MUTED)
        if run.get("temperature") == 1:
            text.append("\nTemperature 1", style=MUTED)
            if run.get("wall_s"):
                text.append(f"  ·  {run['wall_s']:.2f} s elapsed", style=NUMBER)
            if run.get("tps"):
                text.append(f"  ·  {run['tps']:g} tok/s", style=NUMBER)
        text.append("\n" + run["notes"], style=SOFT).append(
            "\n" + run["source"], style=MUTED
        )
    return text


class BoardPane(Vertical):
    BINDINGS = [
        ("m", "cycle('mine')", "Machine"),
        ("t", "cycle('task')", "Workload"),
        ("x", "cycle('context')", "Context"),
        ("b", "cycle('reply_tokens')", "Reply budget"),
        ("u", "shorter_input", "Use shorter input"),
        ("g", "cycle('agents')", "Agents"),
        ("v", "cycle('min_tps')", "Min rate"),
        ("f", "cycle('tag')", "Required tag"),
        ("p", "baseline", "Compare"),
        ("slash", "find", "Search"),
        ("escape", "back", "Back"),
    ]
    DEFAULT_CSS = """
    #board-filters, #board-decision, #board-columns {height:auto; padding:0 1;}
    #board-decision {margin-bottom:1;}
    #board-search, #board-info {display:none;}
    #board-search.-open, BoardPane.-expanded #board-info {display:block;}
    #board-columns, #board-detail {text-wrap:nowrap; text-overflow:ellipsis;}
    #board-detail {height:4; border-top:solid $edge; padding:0 1;}
    #board-info {padding:0 1; border-top:solid $edge;}
    BoardPane.-compact #board-decision {margin-bottom:0;}
    BoardPane.-compact #board-detail {height:3;}
    BoardPane.-expanded #board-list {display:none;}
    """

    def __init__(self) -> None:
        super().__init__(id="boards-page")
        self.choices: dict[str, tuple] = {
            "mine": (True, False),
            "task": tuple(client.TASKS),
            "context": (
                8192,
                32768,
                65536,
                131072,
                200000,
                262144 - DEFAULT_REPLY_TOKENS,
                262144,
                524288,
                1048576,
                2048,
            ),
            "reply_tokens": (DEFAULT_REPLY_TOKENS, 8192, 16384, 32768, 1024),
            "agents": (1, 2, 4, 8),
            "min_tps": (0, 15, 30, 60, 90),
            "tag": ("",),
        }
        self.filters = {name: values[0] for name, values in self.choices.items()}
        self.catalog: dict = {}
        self.hardware: dict = {}
        self.answer: dict = {}
        self.current = ""

    def compose(self) -> ComposeResult:
        yield Static(id="board-filters")
        yield Static("Loading local catalog…", id="board-decision")
        with Vertical(id="board-list"):
            yield Input(
                placeholder="Find model, quant, engine or tag", id="board-search"
            )
            yield Static(id="board-columns")
            yield OptionList(id="board-rows")
            yield Static(id="board-detail")
        with VerticalScroll(id="board-info"):
            yield Static(id="board-report")

    @work(exclusive=True)
    async def load(self) -> None:
        self.show_list()
        if self.catalog:
            return
        try:
            self.catalog, self.hardware = await asyncio.gather(
                asyncio.to_thread(client.snapshot), asyncio.to_thread(client.machine)
            )
        except (OSError, ValueError, SubprocessError) as exc:
            self.query_one("#board-decision", Static).update(
                Text(f"{exc} Reopen Boards to retry.", style=WARN)
            )
            return
        tags = {tag for recipe in self.catalog["recipes"] for tag in recipe["tags"]}
        self.choices["tag"] = ("", *sorted(tags))
        self.redraw()

    def action_cycle(self, key: str) -> None:
        values = self.choices[key]
        if key == "context" and self.filters[key] not in values:
            # A suggested input need not coincide with one of the preset depths.
            values = tuple(sorted((*values, self.filters[key])))
        self.filters[key] = values[(values.index(self.filters[key]) + 1) % len(values)]
        if not self.filters["mine"]:
            self.current = ""
        if not self.has_class("-expanded"):
            self.query_one(OptionList).highlighted = None
        self.redraw()

    def action_shorter_input(self) -> None:
        if context := self.answer.get("suggested_context"):
            self.filters["context"] = context
            if not self.has_class("-expanded"):
                self.query_one(OptionList).highlighted = None
            self.redraw()

    def action_baseline(self) -> None:
        option = self.query_one(OptionList).highlighted_option
        if option and option.id:
            self.current = option.id if option.id != self.current else ""
            self.filters["mine"] = True
            self.redraw()

    def action_find(self) -> None:
        self.show_list()
        field = self.query_one(Input)
        field.add_class("-open")
        field.focus()

    @on(Input.Submitted)
    def show_list(self) -> None:
        self.remove_class("-expanded")
        field = self.query_one(Input)
        field.set_class(bool(field.value), "-open")
        self.query_one(OptionList).focus()

    def action_back(self) -> None:
        if not self.has_class("-expanded"):
            self.query_one(Input).value = ""
        self.show_list()

    @on(Input.Changed)
    def redraw(self) -> None:
        if not self.catalog:
            return
        query = self.filters.copy()
        if tag := query.pop("tag"):
            query["tags"] = [tag]
        if query.pop("mine"):
            query.update(self.hardware)
            if self.current:
                query["current"] = self.current
        try:
            self.answer = client.results(
                query, catalog=self.catalog, search=self.query_one(Input).value
            )
        except ValueError as exc:
            self.answer = {}
            self.show_list()
            self.query_one(OptionList).clear_options()
            self.query_one("#board-detail", Static).update("")
            self.query_one("#board-decision", Static).update(
                Text(f"{exc} Press m for all hardware.", style=WARN)
            )
            return
        self.render_table()

    def on_resize(self) -> None:
        self.set_class(self.size.height < 24, "-compact")
        if self.answer:
            self.render_table()

    def show_decision(self, width: int) -> None:
        answer = self.answer
        q = answer["query"]
        scope = "all"
        if "gpus" in q:
            cards = " + ".join(g["name"] for g in q["gpus"]) or "CPU"
            scope = cards if len(cards) + 85 <= width else "mine"
        title = Text()
        parts = (
            ("m", scope),
            ("t", q["task"]),
            ("f", self.filters["tag"] or "any tag"),
            ("x", f"{q['context']:,} in"),
            ("b", f"{q['reply_tokens']:,} reply"),
            ("g", f"{q['agents']} active"),
            ("v", f"≥{q['min_tps']} t/s"),
        )
        for key, value in parts:
            if title:
                title.append("\n" if key in ("x", "g") and width < 71 else "  ")
            title.append(key, style=f"bold {ACCENT}").append(" " + value, style=SOFT)
        self.query_one("#board-filters", Static).update(title)
        summary = Text().append(
            answer["verdict"].upper() + "  ", style=f"bold {ACCENT}"
        )
        summary.append(answer["reason"], style=MUTED)
        if answer["pick"]:
            summary.append("\n◆ " + answer["pick"], style=SOFT)
        elif answer["shortlist"]:
            summary.append(f"\n◇ Trials · {len(answer['shortlist'])}", style=SOFT)
        if shorter := answer["suggested_context"]:
            summary.append("\nu ", style=f"bold {ACCENT}").append(
                f"Use {shorter:,} input tokens", style=SOFT
            )
        if q.get("current"):
            summary.append("  vs " + q["current"], style=NUMBER)
            if answer["tuning_candidate"]:
                summary.append(
                    "  ·  Same weights   " + answer["tuning_candidate"], style=GOOD
                )
        if not self.has_class("-compact") and width >= 75:
            summary.append("\nNext   ", style=ACCENT).append(
                answer["next_test"], style=SOFT
            )
        if answer["stale"]:
            summary.append("  ·  Stale catalog " + answer["date"], style=WARN)
        self.query_one("#board-decision", Static).update(summary)

    def render_table(self) -> None:
        width = self.size.width - 3  # Left and right padding and one scrollbar.
        self.show_decision(width)
        answer = self.answer
        q = answer["query"]
        show_target = bool(q["min_tps"]) or "max_queue_s" in q
        self.query_one("#board-columns", Static).update(_table_line(width, show_target))
        listing = self.query_one(OptionList)
        previous = listing.highlighted_option
        options = []
        selected = 0
        for index, row in enumerate(answer["rows"]):
            if previous and row["id"] == previous.id:
                selected = index
            marker = (
                "◆"
                if row["id"] == answer["pick"]
                else "◇"
                if row["id"] in answer["shortlist"]
                else " "
            )
            options.append(
                Option(_table_line(width, show_target, row, marker), id=row["id"])
            )
        listing.clear_options().add_options(options)
        if options:
            listing.highlighted = selected
            self.call_after_refresh(listing.scroll_to_highlight)
        else:
            listing.add_option(Option("No matches · Esc clears search", disabled=True))
        self.detail()

    @on(OptionList.OptionHighlighted)
    def detail(self) -> None:
        idx = self.query_one(OptionList).highlighted
        panel = self.query_one("#board-detail", Static)
        if idx is None or not self.answer.get("rows"):
            panel.update("")
            return
        row = self.answer["rows"][idx]
        recipe = row["recipe"]
        text = Text(
            f"{idx + 1}/{self.answer['total']}  {recipe['model']}", style=ACCENT
        )
        if self.size.width >= 57:
            text.append("  ·  " + recipe["repo"].split("/")[0], style=MUTED)
        target = "" if row["target"] == "not_requested" else f"  target {row['target']}"
        text.append(
            f"\n{recipe['engine']}  {recipe['size_gib']:.1f} GiB{target}  {row['evidence']}",
            style=SOFT,
        )
        if self.size.width >= 57:
            text.append(
                f"  ·  {recipe['method']}  ·  {', '.join(recipe['tags'])}", style=MUTED
            )
        if row["trial_reason"]:
            text.append("\n" + row["trial_reason"], style=MUTED)
        elif row["reasons"]:
            text.append("\n" + row["reasons"][0], style=MUTED)
        panel.update(text)
        if self.has_class("-expanded"):
            self.query_one("#board-report", Static).update(
                _report(row, self.answer, self.catalog["runs"])
            )

    @on(OptionList.OptionSelected)
    def inspect_recipe(self) -> None:
        self.add_class("-expanded")
        info = self.query_one("#board-info", VerticalScroll)
        info.focus()
        info.scroll_home(animate=False)
        self.detail()
