"""Terminal access to built-in boards, trusted snapshots and the optional service."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote, urlsplit

import click

from ..cache import board_database
from .install import install
from .ranking import DEFAULT_REPLY_TOKENS


def _gpu(
    ctx: click.Context, param: click.Parameter, values: tuple[str, ...]
) -> list[dict]:
    cards = []
    for value in values:
        name, _, capacity = value.rpartition(":")
        try:
            vram = float(capacity)
        except ValueError as exc:
            raise click.BadParameter("Use NAME:VRAM_GiB, e.g. 'RTX 4090:24'.") from exc
        if not name.strip():
            raise click.BadParameter("Missing GPU name.")
        cards.append({"name": name.strip(), "vram": vram})
    return cards


def _display(answer: dict) -> None:
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    console = Console(highlight=False, markup=False)
    q = answer["query"]
    console.print(
        f"{answer['verdict'].upper()}   {answer['reason']}",
        style="bold green" if answer["pick"] else "bold",
    )
    if answer["suggested_context"]:
        console.print(
            f"Retry with --context {answer['suggested_context']} to keep the reply budget."
        )
    else:
        console.print(
            f"Per agent · {q['context']:,} input + {q['reply_tokens']:,} reply"
            f" = {answer['window']:,} tokens"
        )
    if answer["pick"]:
        console.print("Build · " + answer["pick"], style="bold")
    elif answer["shortlist"]:
        trials = {
            row["id"]: row["trial_reason"]
            for row in answer["rows"]
            if row["trial_reason"]
        }
        console.print("Trials · " + str(len(answer["shortlist"])))
        for build in answer["shortlist"]:
            console.print(
                "  " + build + (" · " + trials[build] if build in trials else "")
            )
    if answer["next_test"]:
        console.print(answer["next_test"])
    table = Table(
        box=None, header_style="bold cyan", expand=True, padding=(0, 1), pad_edge=False
    )
    show_target = bool(q["min_tps"]) or "max_queue_s" in q
    labels = ["Model", "Quant", "Engine", "GiB¹", "Fit", "Evidence"]
    if show_target:
        labels.append("Target")
    for label in labels:
        table.add_column(label, overflow="fold")
    for row in answer["rows"]:
        recipe = row["recipe"]
        size = recipe.get("size_gib")
        table.add_row(
            Text(recipe["model"] + "\n" + recipe["repo"].split("/")[0], style="bold"),
            Text(recipe["quant"] + "\n" + recipe["method"]),
            Text(recipe["engine"]),
            f"{size:.1f}" if size else "—",
            row["fit"],
            row["evidence"],
            *([row["target"]] if show_target else []),
        )
    if answer["rows"]:
        console.print(table)
    console.print(
        f"¹ Weights only   ·   {answer['total']} results   ·   {answer['date']}"
        + ("   ·   stale" if answer["stale"] else "")
    )
    if len(answer["rows"]) == 1:
        row = answer["rows"][0]
        recipe = row["recipe"]
        console.print("Build · " + row["id"])
        console.print(*row["reasons"], sep="\n")
        if recipe.get("base_created"):
            console.print(
                "Base repository created", recipe["base_created"], recipe["base_repo"]
            )
        if score := row["quant_test"]:
            console.print(
                f"OpenEvals TB 2.1 · {score['score']:g}% ({score['low']:g}–{score['high']:g}%), {score['effort']} effort{' (provisional)' if score['provisional'] else ''}. Label only. Hash unconfirmed.",
                answer["quant_source"],
            )
        if traffic := row["traffic"]:
            scope = (
                "weights and KV"
                if traffic["scope"] == "weights_and_cache"
                else "KV only"
            )
            console.print(
                f"One read at this target · {traffic['gbs']:.1f} GB/s ({scope})"
            )
            if traffic["source"]:
                console.print(
                    f"Reference peak · {traffic['limit']:g} GB/s", traffic["source"]
                )
        for study in answer["model_tests"]:
            if recipe["model"] in study["scores"]:
                console.print(
                    f"Base model · {study['benchmark']} {study['scores'][recipe['model']]:g}",
                    study["scope"],
                    study["source"],
                )
        console.print(recipe["repo"], recipe.get("revision") or "revision unknown")
        console.print(*recipe["files"], sep="\n")
        console.print(recipe["source"])


@click.group(invoke_without_command=True)
@click.option(
    "--mine",
    is_flag=True,
    help="Detect local GPU(s) and RAM without uploading anything.",
)
@click.option(
    "--gpu",
    multiple=True,
    callback=_gpu,
    help="Simulate NAME:VRAM_GiB. Repeat for more cards.",
)
@click.option("--ram", type=float, help="Host memory in GiB. Alone selects CPU.")
@click.option(
    "--task",
    type=click.Choice(["coding", "chat", "documents", "writing"]),
    default="coding",
)
@click.option(
    "--context",
    type=int,
    default=8192,
    show_default=True,
    help="Occupied input tokens per agent.",
)
@click.option(
    "--reply-tokens",
    type=click.IntRange(1),
    default=DEFAULT_REPLY_TOKENS,
    show_default=True,
    help="Reserve this many tokens per reply when checking fit.",
)
@click.option("--agents", type=int, default=1, show_default=True)
@click.option(
    "--min-tps", type=float, default=0, help="Minimum tokens/s for each active agent."
)
@click.option("--max-queue-s", type=float)
@click.option(
    "--bandwidth-gbs",
    type=float,
    help="Measured sustained GB/s for single-device traffic checks.",
)
@click.option("--tag", multiple=True, help="Require a capability. Repeat for more.")
@click.option("--current", help="Exact catalog recipe ID used for comparison.")
@click.option("--engine", default="")
@click.option("--evidence", default="")
@click.option(
    "--search", default="", help="Filter displayed recipes by name, ID or method."
)
@click.option("--limit", type=click.IntRange(1))
@click.option(
    "--catalog",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Trusted JSON snapshot from /v1/catalog.",
)
@click.option(
    "--link",
    metavar="URL",
    help="Print a dashboard link with these settings. Does not contact the URL.",
)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def board(
    ctx: click.Context,
    mine: bool,
    gpu: list[dict],
    ram: float | None,
    task: str,
    context: int,
    reply_tokens: int,
    agents: int,
    min_tps: float,
    max_queue_s: float | None,
    bandwidth_gbs: float | None,
    tag: tuple[str, ...],
    current: str | None,
    engine: str,
    evidence: str,
    search: str,
    limit: int | None,
    catalog: Path | None,
    as_json: bool,
    link: str | None,
) -> None:
    """Compare models and engine builds. Run without a subcommand to list results."""
    if ctx.invoked_subcommand:
        if any(
            ctx.get_parameter_source(name) == click.core.ParameterSource.COMMANDLINE
            for name in ctx.params
        ):
            raise click.UsageError(
                f"Put subcommand options after 'lct board {ctx.invoked_subcommand}'. Board filters apply only to the list."
            )
        return
    from .client import machine, results, snapshot

    if mine and (gpu or ram is not None):
        raise click.UsageError("Choose --mine or explicit hardware.")
    query = machine() if mine else {}
    if gpu or ram is not None:
        query["gpus"] = gpu
    for key, val in (
        ("ram", ram),
        ("bandwidth_gbs", bandwidth_gbs),
        ("max_queue_s", max_queue_s),
        ("current", current),
    ):
        if val is not None:
            query[key] = val
    query.update(
        task=task,
        context=context,
        reply_tokens=reply_tokens,
        agents=agents,
        min_tps=min_tps,
        tags=list(tag),
    )
    try:
        answer = results(
            query,
            catalog=snapshot(catalog),
            engine=engine,
            search=search,
            evidence=evidence,
            limit=limit,
        )
    except (ValueError, OverflowError) as exc:
        raise click.ClickException(str(exc)) from exc
    if link:
        url = urlsplit(link)
        if (
            as_json
            or url.scheme not in {"http", "https"}
            or not url.hostname
            or url.query
            or url.fragment
        ):
            raise click.UsageError(
                "Use --link with a dashboard URL and without --json."
            )
        state = {
            "q": answer["query"],
            "filter": {
                k: v for k, v in (("engine", engine), ("evidence", evidence)) if v
            },
            "pins": [],
            "search": search,
            "sort": "default",
            "full": False,
            "screen": "boards",
        }
        click.echo(
            link.rstrip("/")
            + "/#"
            + quote(json.dumps(state, separators=(",", ":")), safe="")
        )
    elif as_json:
        click.echo(json.dumps(answer, allow_nan=False))
    else:
        _display(answer)


board.add_command(install)


@board.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), default=7878, show_default=True)
@click.option("--catalog", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def web(host: str, port: int, catalog: Path | None) -> None:
    """Start the dashboard and API. Requires the boards extra."""
    try:
        import uvicorn

        from .web import create_app
    except ImportError as exc:
        raise click.ClickException(
            "Install the boards extra or use uv run --extra boards lct board web."
        ) from exc
    try:
        app = create_app(catalog)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    uvicorn.run(app, host=host, port=port, access_log=False, limit_concurrency=256)


@board.command()
@click.option("--once", is_flag=True, help="Poll once and exit.")
@click.option(
    "--interval", type=click.IntRange(30, 3600), default=180, show_default=True
)
@click.option("--model-url", help="Optional local chat completions URL.")
@click.option("--subreddit", multiple=True)
def watch(
    once: bool, interval: int, model_url: str | None, subreddit: tuple[str, ...]
) -> None:
    """Collect reports with approved Reddit OAuth credentials on the server."""
    from .community import DEFAULT_SUBREDDITS, run_worker

    try:
        run_worker(
            board_database(),
            once=once,
            interval=interval,
            subreddits=subreddit or DEFAULT_SUBREDDITS,
            model_url=model_url,
        )
    except (RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@board.command()
def refresh() -> None:
    """Check Hub releases and refresh advisory quant scores. Never download weights."""
    from ..cache import board_discovery
    from . import client, discovery

    data = client.snapshot()
    failures = []
    try:
        count = client.refresh_quant_tests(data)
        click.echo(f"Matched {count} OpenEvals quant labels.")
    except (OSError, ValueError, RuntimeError) as exc:
        failures.append(str(exc))
    try:
        report = discovery.refresh(board_discovery(), data)
        click.echo(
            f"{len(report['items'])} repositories to review. See lct board releases."
        )
        failures.extend(report["errors"])
    except (OSError, ValueError, RuntimeError) as exc:
        failures.append(str(exc))
    if failures:
        raise click.ClickException("\n".join(failures))


@board.command()
@click.option("--json", "as_json", is_flag=True)
def releases(as_json: bool) -> None:
    """Show the last Hub metadata check, including unreviewed files."""
    from ..cache import board_discovery
    from .discovery import read

    try:
        report = read(board_discovery())
    except ValueError as exc:
        raise click.ClickException(
            "Invalid release report. Run lct board refresh."
        ) from exc
    if as_json:
        click.echo(json.dumps(report))
        return
    if not report["checked_at"]:
        click.echo("No release check yet. Run lct board refresh.")
        return
    click.echo(f"Checked {report['checked_at']} · discovery only, no verified builds")
    for item in report["items"]:
        label = "Unreviewed" if item["kind"] == "new" else "Changed"
        click.echo(
            f"{label} · {item['repo']} · {len(item['files'])} files\n{item['source']}"
        )
    for error in report["errors"]:
        click.echo(error, err=True)
