"""Command-line interface for lct."""

import json
import shlex
import signal
import sqlite3
import subprocess
import time
from pathlib import Path

import click

from llamacpp_tuner import __version__, servers
from llamacpp_tuner.backends import BACKENDS
from llamacpp_tuner.backends.base import UnsupportedOptionError
from llamacpp_tuner.boards.commands import board
from llamacpp_tuner.cache import get_models_dir, get_profiles_path
from llamacpp_tuner.downloader import (
    download_mmproj,
    download_model,
    download_repository,
    list_downloaded_models,
    resolve_repository,
)
from llamacpp_tuner.logs import SOURCES
from llamacpp_tuner.lora import adapter_base, import_lora
from llamacpp_tuner.profiles import (
    ProfileError,
    edit_profiles,
    expand_names,
    load_config,
    load_profiles,
    validate_name,
)
from llamacpp_tuner.serve import BACKEND, parse_profile, serve, split_profile
from llamacpp_tuner.video_cli import check_video_profile, setup_video, video


class _ProfileGroup(click.Group):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # Expand before parsing so options typed after a profile override its own.
        try:
            if (
                len(args) > 1
                and args[0] == "serve"
                and not args[1].startswith("-")
                and (saved := load_profiles().get(args[1])) is not None
            ):
                args = ["serve", *split_profile(saved, args[1]), *args[2:]]
        except ProfileError as error:
            raise click.ClickException(str(error)) from error
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context) -> object:
        try:
            return super().invoke(ctx)
        except (ProfileError, OSError) as error:
            raise click.ClickException(str(error)) from error


@click.group(cls=_ProfileGroup)
@click.version_option(version=__version__)
def main() -> None:
    """Download models and run local servers."""


main.add_command(board)


@main.command()
@BACKEND
@click.option("--force", is_flag=True, help="Reinstall the backend")
@click.option(
    "--cmake-arg",
    multiple=True,
    help="Additional CMake argument; use --cmake-arg=-DNAME=VALUE",
)
@click.option(
    "--torch-index",
    help="PyTorch wheel index for Jeeves or ComfyUI, such as "
    "https://download.pytorch.org/whl/rocm7.2; default is PyPI (CUDA)",
)
def setup(
    backend: str, force: bool, cmake_arg: tuple[str, ...], torch_index: str | None
) -> None:
    """Find or download llama-server for this GPU (--cmake-arg builds it), build
    Strata, Pyroclast or Loom from engines/, or install Jeeves or ComfyUI."""
    try:
        if backend == "comfyui":
            check_video_profile(load_profiles())
        click.echo(BACKENDS[backend].setup(force, cmake_arg, torch_index))
        if backend == "comfyui":
            setup_video()
    except UnsupportedOptionError as error:
        raise click.UsageError(str(error)) from error
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise click.ClickException(str(error)) from error


@main.command()
@click.argument("repo_id")
@click.option("--quant", "-q", help="Exact quant name, such as Q6_K")
@click.option("--file", "filename", help="Exact GGUF filename instead of --quant")
@click.option("--force", "-f", is_flag=True, help="Re-download existing files")
@click.option("--no-mmproj", is_flag=True, help="Do not download a vision projector")
@click.option("--mmproj-file", help="Exact projector filename")
@click.option(
    "--all", "whole", is_flag=True, help="Every file, for non-GGUF models (Jeeves)"
)
def pull(
    repo_id: str,
    quant: str | None,
    filename: str | None,
    force: bool,
    no_mmproj: bool,
    mmproj_file: str | None,
    whole: bool,
) -> None:
    """Download an exact GGUF artifact, or a whole repository, from Hugging Face."""
    if whole:
        if quant or filename or mmproj_file:
            raise click.UsageError("--all cannot be combined with a file choice.")
        try:
            click.echo(f"Model: {download_repository(repo_id, force=force)}")
        except Exception as error:
            raise click.ClickException(str(error)) from error
        return
    if bool(quant) == bool(filename):
        raise click.UsageError("Provide exactly one of --quant, --file or --all.")
    if no_mmproj and mmproj_file:
        raise click.UsageError("--no-mmproj and --mmproj-file cannot be combined.")

    try:
        model_path = download_model(
            repo_id, quant=quant, filename=filename, force=force
        )
        if not model_path:
            selector = filename or quant
            raise click.ClickException(f"No {selector} GGUF found in {repo_id}.")
        click.echo(f"Model: {model_path}")

        if not no_mmproj:
            mmproj = download_mmproj(repo_id, filename=mmproj_file, force=force)
            if mmproj_file and not mmproj:
                raise click.ClickException(
                    f"Projector not found in {repo_id}: {mmproj_file}"
                )
            if mmproj:
                click.echo(f"Projector: {mmproj}")
    except click.ClickException:
        raise
    except Exception as error:
        raise click.ClickException(str(error)) from error


main.add_command(serve)


@main.command(name="_serve", hidden=True)
@click.argument("name")
def detached_serve(name: str) -> None:
    """Read the profile checked by the caller without exposing it in argv."""
    args = click.get_binary_stream("stdin").read().decode()
    serve.main(args=split_profile(args, name), prog_name="lct serve")


JSON_OUTPUT = click.option("--json", "as_json", is_flag=True, help="Print JSON.")


@main.command(name="profiles")
@JSON_OUTPUT
def list_profiles(as_json: bool) -> None:
    """Show the profile file, names and stacks without exposing server arguments."""
    profiles, stacks = load_config()
    path = get_profiles_path()
    if as_json:
        click.echo(
            json.dumps(
                {"path": str(path), "profiles": list(profiles), "stacks": stacks}
            )
        )
        return
    click.echo(f"Profiles in {path}")
    if not profiles:
        click.echo("No profiles. Use 'lct save --help' to create one.")
    for name in profiles:
        click.echo(f"  {name}")
    for name, members in stacks.items():
        click.echo(f"  {name} = {', '.join(members)}")


@main.command(context_settings={"allow_interspersed_args": False})
@click.option("--force", "-f", is_flag=True, help="Replace an existing profile")
@click.argument("name")
@click.argument("args", nargs=-1, required=True, type=click.UNPROCESSED)
def save(name: str, args: tuple[str, ...], force: bool) -> None:
    """Save MODEL and its 'lct serve' options as NAME without starting a server.

    Example: lct save chat /models/chat.gguf --port 8080
    """
    validate_name(name)
    value = shlex.join(args)
    parse_profile(value, name)
    with edit_profiles() as profiles:
        if name in profiles and not force:
            raise click.ClickException(
                f"{name} already exists. Use 'lct save --force' to replace it."
            )
        profiles[name] = value
    click.echo(f"Saved {name} in {get_profiles_path()}")


@main.command(name="models")
@JSON_OUTPUT
def list_models(as_json: bool) -> None:
    """List locally downloaded GGUF files."""
    models = list_downloaded_models()
    if as_json:
        rows = [
            {
                "path": str(model),
                "size_bytes": model.stat().st_size,
                "projector": "mmproj" in model.name.lower(),
            }
            for model in models
        ]
        click.echo(json.dumps(rows))
        return
    if not models:
        click.echo("No downloaded models.")
        return

    root = get_models_dir()
    for model in models:
        size_gib = model.stat().st_size / (1024**3)
        tag = " [projector]" if "mmproj" in model.name.lower() else ""
        click.echo(f"{model.relative_to(root)} ({size_gib:.2f} GiB){tag}")


@main.command(name="import")
@click.argument(
    "adapter", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("--name", required=True, help="Profile to save the model as")
@click.option(
    "--quant", "-q", required=True, help="llama-quantize type, such as Q4_K_M"
)
@click.option(
    "--base",
    help="Base model directory or downloaded repository; "
    "default: the adapter's base_model_name_or_path",
)
@click.option("--force", "-f", is_flag=True, help="Replace the model and profile")
def import_adapter(
    adapter: Path, name: str, quant: str, base: str | None, force: bool
) -> None:
    """Merge a PEFT LoRA ADAPTER into its base model, quantize it, save a profile.

    The base model's Hugging Face weights must be local: lct pull REPO --all.
    """
    validate_name(name)
    if not quant or "/" in quant or "\\" in quant:
        raise click.UsageError("Give a quantization name without a path.")
    profiles, stacks = load_config()
    if name in stacks:
        raise click.UsageError(f"{name} already names a stack.")
    out = get_models_dir() / "imported" / f"{name}-{quant}.gguf"
    if not force and (name in profiles or out.exists()):
        raise click.ClickException(f"{name} already exists; --force replaces it.")
    try:
        base_dir = resolve_repository(base or adapter_base(adapter))
        model = import_lora(adapter, base_dir, quant, out, force=force)
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    except subprocess.CalledProcessError as error:
        raise click.ClickException(
            f"Exit code {error.returncode} from: {shlex.join(error.cmd)}"
        ) from error
    with edit_profiles() as profiles:
        if name in profiles and not force:
            raise click.ClickException(
                f"Saved {model}, but profile {name} already exists."
            )
        profiles[name] = shlex.join([str(model)])
    click.echo(f"Model: {model}\nProfile: {name} (lct serve {name})")


@main.command()
@click.argument("names", nargs=-1, required=True)
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    help="Seconds to wait. Leaves servers running.",
)
def up(names: tuple[str, ...], timeout: int | None) -> None:
    """Start profiles or stacks in the background and wait until they listen.

    Servers keep running after this exits; stop them with 'lct down'.
    """
    selected = expand_names(names)
    for name, args in selected.items():
        parse_profile(args, name)
    pending = {}
    active = servers.running(expected=selected)
    try:
        for name, args in selected.items():
            pending[name] = active.get(name) or servers.start(name, args)
    except RuntimeError as error:
        raise click.ClickException(str(error)) from error
    deadline = time.monotonic() + timeout if timeout else None
    failed = []
    try:
        while pending:
            for name, pid in list(pending.items()):
                if not servers.alive(pid):
                    failed.append(name)
                    click.echo(
                        f"{name}: exited, see {servers.log_path(name)}", err=True
                    )
                elif address := servers.url(name):
                    click.echo(f"{name}: {address}")
                else:
                    continue
                del pending[name]
            if pending and deadline and time.monotonic() >= deadline:
                raise click.ClickException(
                    f"Timed out waiting for {', '.join(pending)}. Still running. Check 'lct ps' and server logs."
                )
            if pending:
                time.sleep(0.5)
    except KeyboardInterrupt:
        click.echo(f"Still loading in the background: {', '.join(pending)}")
        return
    if failed:
        raise click.ClickException(f"Failed to start: {', '.join(failed)}")


@main.command()
@click.argument("names", nargs=-1)
def down(names: tuple[str, ...]) -> None:
    """Stop running profiles or stacks; with no names, stop every server."""
    active = servers.running()
    # A running profile can outlive its entry in the file.
    if all(name in active for name in names):
        targets = list(dict.fromkeys(names)) if names else list(active)
    else:
        targets = [n for n in expand_names(names) if n in active]
    for name in targets:
        servers.interrupt(active[name])
    deadline = time.monotonic() + 60
    while (
        any(servers.alive(active[n]) for n in targets) and time.monotonic() < deadline
    ):
        time.sleep(0.2)
    waiting = [name for name in targets if servers.alive(active[name])]
    for name in targets:
        if name not in waiting:
            click.echo(f"{name}: stopped")
    if waiting:
        raise click.ClickException(f"Still stopping: {', '.join(waiting)}")


@main.command()
@JSON_OUTPUT
def ps(as_json: bool) -> None:
    """List running servers with their address, RAM and VRAM."""
    active = servers.running()
    if not active and not as_json:
        click.echo("No servers running.")
    rows = []
    for name, pid in active.items():
        address = servers.url(name)
        used = servers.usage(pid)
        if as_json:
            rows.append(
                {
                    "name": name,
                    "pid": pid,
                    "url": address or None,
                    "ram_bytes": used.ram,
                    "vram_bytes": used.vram,
                }
            )
        else:
            click.echo(
                f"{name:<20} {address or 'loading':<28} {used.ram / 1024**3:5.1f} GiB RAM"
                f" {used.vram / 1024**3:5.1f} GiB VRAM  pid {pid}"
            )
    if as_json:
        click.echo(json.dumps(rows))


@main.group()
def logs() -> None:
    """Read local coding-agent logs (Claude Code, Pi, opencode, Codex)."""


@logs.command(name="export")
def export_logs() -> None:
    """Print human prompts and subagent briefs as JSONL, one row per message."""
    for name, read in SOURCES.items():
        # One unreadable store must not hide the others.
        try:
            for row in read(Path.home()):
                click.echo(json.dumps(row))
        except (OSError, sqlite3.Error, ValueError) as error:
            click.echo(f"Skipped the rest of {name}'s logs: {error}", err=True)


main.add_command(video)


@main.command()
def tui() -> None:
    """Open the terminal UI."""
    # Imported here so plain CLI commands do not pay for loading Textual.
    from llamacpp_tuner.tui import LctApp

    app = LctApp()
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.exit())
    app.run()


if __name__ == "__main__":
    main()
