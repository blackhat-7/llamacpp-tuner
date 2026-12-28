"""A single Click command for foreground, saved and detached launches."""

import shlex
import subprocess
from dataclasses import fields
from pathlib import Path

import click

from llamacpp_tuner import servers
from llamacpp_tuner.backends import BACKENDS
from llamacpp_tuner.backends.base import ServeOptions, UnsupportedOptionError
from llamacpp_tuner.profiles import ProfileError

BACKEND = click.option(
    "--backend",
    type=click.Choice(list(BACKENDS)),
    default="llama",
    show_default=True,
    help="Use command to run an executable you installed.",
)


@click.command()
@click.argument("model")
@click.option("--quant", "-q", help="Exact quant for a downloaded repository")
@click.option("--file", "filename", help="Exact GGUF filename for a repository")
@click.option("--ctx", "-c", type=click.IntRange(min=1))
@click.option("--host", "-h")
@click.option("--port", "-p", type=click.IntRange(min=1, max=65535))
@click.option(
    "--mmproj",
    type=click.Path(path_type=Path),
    help="Explicit multimodal projector for a local model",
)
@click.option("--no-mmproj", is_flag=True, help="Disable multimodal support")
@click.option("--no-mmproj-offload", is_flag=True, help="Keep the projector off GPU")
@click.option(
    "--extra-args",
    "-e",
    default="",
    help="Quoted server arguments, split without a shell",
)
@click.option(
    "--env",
    "env",
    multiple=True,
    help="NAME=VALUE added to the server's environment; repeatable",
)
@click.option(
    "--server",
    type=click.Path(path_type=Path),
    help="llama-server binary to run instead of the installed one",
)
@click.option(
    "--keep-awake/--no-keep-awake",
    default=True,
    help="Keep AMD GPUs powered while the server runs (default); an idle card "
    "with no display otherwise suspends and moves a Vulkan server's model to RAM",
)
@BACKEND
def serve(
    model: str,
    quant: str | None,
    filename: str | None,
    ctx: int | None,
    host: str | None,
    port: int | None,
    mmproj: Path | None,
    no_mmproj: bool,
    no_mmproj_offload: bool,
    extra_args: str,
    env: tuple[str, ...],
    server: Path | None,
    keep_awake: bool,
    backend: str,
) -> None:
    """Run a server, overriding only explicitly supplied settings.

    MODEL is a GGUF path, a downloaded repository, or a profile name.
    With --backend jeeves, --ctx is Jeeves's --max-len and --extra-args go to
    its server. With --backend strata, MODEL is the strata-<model>.json its setup
    wrote; context and files live in that config. With --backend loom, MODEL is a
    Loom model package directory; its preset (--extra-args '--preset=NAME') sets
    context and drafting. With --backend comfyui, MODEL is ComfyUI's base
    directory (models, input, output). Pyroclast takes a GGUF target and native server flags.

    With --backend command, MODEL is an executable. Supply --port for the TCP
    readiness check. Use {host} and {port} in --extra-args to pass the address
    to the executable. The default host is 127.0.0.1.

    lct serve python --backend command --port 8000 -e '-m http.server {port} --bind {host}'
    """
    options = ServeOptions(
        quant=quant,
        filename=filename,
        ctx=ctx,
        host=host,
        port=port,
        mmproj=mmproj,
        no_mmproj=no_mmproj,
        no_mmproj_offload=no_mmproj_offload,
        extra_args=extra_args,
        server=server,
    )
    _check_options(model, backend, env, options)
    for flag, path in (("--server", server), ("--mmproj", mmproj)):
        if path and not path.is_file():
            raise click.UsageError(f"{flag} needs an existing file: {path}")

    environment = dict(item.split("=", 1) for item in env)
    if keep_awake:
        # A server that cannot keep its GPU awake still runs; it only slows after idle gaps.
        try:
            if held := servers.keep_awake():
                gpus = "GPU" if held == 1 else "GPUs"
                click.echo(
                    f"Keeping {held} AMD {gpus} powered while the server runs.",
                    err=True,
                )
        except RuntimeError as error:
            click.echo(f"Warning: {error}", err=True)

    try:
        BACKENDS[backend].serve(model, options, environment)
    except UnsupportedOptionError as error:
        raise click.UsageError(str(error)) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    except subprocess.CalledProcessError as error:
        raise click.ClickException(
            f"The server exited with code {error.returncode}."
        ) from error


def _check_options(
    model: str, backend: str, env: tuple[str, ...], options: ServeOptions
) -> None:
    for flag, value in (
        ("MODEL", model),
        ("--quant", options.quant),
        ("--file", options.filename),
        ("--host", options.host),
    ):
        if value is not None and not value.strip():
            raise click.UsageError(f"{flag} cannot be empty.")
    if options.quant and options.filename:
        raise click.UsageError("--quant and --file cannot be combined.")
    if options.mmproj and options.no_mmproj:
        raise click.UsageError("--mmproj and --no-mmproj cannot be combined.")
    if any("=" not in item or item.startswith("=") for item in env):
        raise click.UsageError("--env needs NAME=VALUE.")
    if options.server and backend != "llama":
        raise click.UsageError(
            "--server picks a llama-server binary; use it with llama.cpp."
        )


def split_profile(args: str, name: str) -> list[str]:
    try:
        return shlex.split(args)
    except ValueError as error:
        raise ProfileError(f"Invalid profile {name!r}: {error}") from error


def parse_profile(args: str, name: str = "") -> dict:
    """Use the same options as serve, without running it or requiring local files."""
    tokens = split_profile(args, name)
    try:
        with serve.make_context("serve", tokens, help_option_names=[]) as ctx:
            params = ctx.params
            options = ServeOptions(
                **{f.name: params[f.name] for f in fields(ServeOptions)}
            )
            _check_options(params["model"], params["backend"], params["env"], options)
            BACKENDS[params["backend"]].validate(options)
            shlex.split(options.extra_args)
            return params
    except (click.UsageError, UnsupportedOptionError, ValueError) as error:
        raise ProfileError(f"Invalid profile {name!r}: {error}") from error
