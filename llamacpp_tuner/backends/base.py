"""What every backend shares: the serve options, the usage error, the engine
build script runner and the foreground process runner."""

import contextlib
import os
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import psutil

from llamacpp_tuner.cache import get_cache_dir, get_checkout_dir


@dataclass(frozen=True)
class ServeOptions:
    """The 'lct serve' options that backends map onto their own server's flags."""

    quant: str | None = None
    filename: str | None = None
    ctx: int | None = None
    host: str | None = None
    port: int | None = None
    mmproj: Path | None = None
    no_mmproj: bool = False
    no_mmproj_offload: bool = False
    extra_args: str = ""
    server: Path | None = None

    @property
    def picks_gguf(self) -> bool:
        """Whether a GGUF file, context or projector was given; engines with their
        own model format set those themselves."""
        return any(
            (
                self.quant,
                self.filename,
                self.ctx,
                self.mmproj,
                self.no_mmproj,
                self.no_mmproj_offload,
            )
        )


class Backend(Protocol):
    """What every module in BACKENDS provides; pyright checks each one."""

    def validate(self, options: ServeOptions) -> object:
        """Check backend options offline. Only the backend uses any parsed result."""
        ...

    def serve(self, model: str, options: ServeOptions, env: dict[str, str]) -> None: ...

    def setup(
        self, force: bool, cmake_args: tuple[str, ...], torch_index: str | None
    ) -> str: ...

    def address(self, line: str) -> str: ...


class UnsupportedOptionError(Exception):
    """An option this engine cannot take; the CLI shows it as a usage error."""


def installed_python(root: Path) -> Path | None:
    """uv creates Python before it finishes installing an engine's dependencies."""
    python = root / "venv/bin/python"
    return python if python.is_file() and not (root / ".installing").exists() else None


def build_engine(name: str, force: bool) -> str:
    """Run the repository's engines/<name>/build.sh, which rebuilds the engine
    with our changes under the cache dir."""
    checkout = get_checkout_dir()
    if checkout is None:
        raise RuntimeError(
            f"{name} builds from the lct repository: clone it and run "
            f"engines/{name}/build.sh there."
        )
    script = checkout / "engines" / name / "build.sh"
    if not script.is_file():
        raise FileNotFoundError(f"No build script at {script}.")
    # The script installs under LCT_HOME; pass lct's own choice so both agree.
    subprocess.run(
        ["bash", str(script), *(["--force"] if force else [])],
        env={**os.environ, "LCT_HOME": str(get_cache_dir())},
        check=True,
    )
    return f"{name}: built by {script}"


def _abort_start(server: subprocess.Popen[bytes]) -> None:
    # The server can share a process group with the caller, so target its tree.
    if server.poll() is not None:
        return
    with contextlib.suppress(psutil.Error):
        for child in psutil.Process(server.pid).children(recursive=True):
            with contextlib.suppress(psutil.Error):
                child.kill()
    server.kill()


def run_process(
    command: list[str],
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    on_start: Callable[[subprocess.Popen[bytes]], None] | None = None,
) -> None:
    """Run a server in the foreground until it exits or lct is stopped."""
    # Ctrl+C and lct down signal the entire group. A caught signal resets on
    # exec, so even a background shell's ignored SIGINT reaches the child once.
    previous = {signal.SIGINT: signal.signal(signal.SIGINT, lambda *_: None)}
    try:
        with subprocess.Popen(
            command, env={**os.environ, **env} if env else None, cwd=cwd
        ) as server:
            # SIGTERM may target only the wrapper.
            previous[signal.SIGTERM] = signal.signal(
                signal.SIGTERM, lambda *_: server.terminate()
            )
            if on_start:
                try:
                    on_start(server)
                except BaseException:
                    # Popen waits on context exit, even for failed readiness checks.
                    _abort_start(server)
                    raise
            code = server.wait()
    finally:
        for sig, handler in previous.items():
            if handler is not None:
                signal.signal(sig, handler)

    if code < 0 and -code not in (signal.SIGINT, signal.SIGTERM):
        raise RuntimeError(
            f"Server stopped by signal {-code} ({signal.strsignal(-code)})."
        )
    if code > 0:
        raise subprocess.CalledProcessError(code, command)
