"""Run an installed server with its native arguments and a TCP readiness check."""

import ipaddress
import os
import shlex
import signal
import socket
import subprocess
import time

from llamacpp_tuner.backends.base import (
    ServeOptions,
    UnsupportedOptionError,
    run_process,
)

STARTING = "lct: starting command"
READY = "lct: command at "


def setup(force: bool, cmake_args: tuple[str, ...], torch_index: str | None) -> str:
    raise UnsupportedOptionError(
        "Install the executable yourself, then use 'lct serve PROGRAM --backend command --port PORT'."
    )


def validate(
    options: ServeOptions,
) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, int]:
    if options.picks_gguf:
        raise UnsupportedOptionError(
            "Pass model, context and projector arguments to the command with --extra-args."
        )
    if not options.port:
        raise UnsupportedOptionError(
            "The command backend needs --port to check readiness."
        )
    host = options.host or "127.0.0.1"
    if host == "localhost":
        host = "127.0.0.1"
    try:
        return ipaddress.ip_address(host), options.port
    except ValueError as error:
        raise UnsupportedOptionError(
            "Use a local IP address or localhost for --host."
        ) from error


def serve(model: str, options: ServeOptions, env: dict[str, str]) -> None:
    ip, port = validate(options)
    host = str(ip)
    # An existing listener would otherwise pass the readiness check.
    with socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as error:
            raise RuntimeError(f"Cannot bind {host} port {port}: {error}") from error

    def announce(server: subprocess.Popen[bytes]) -> None:
        # Ctrl+C and lct down interrupt the whole group. A second signal
        # from the wrapper could kill the engine during its cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        target = host
        if ip.is_unspecified:
            target = "::1" if ip.version == 6 else "127.0.0.1"
        while server.poll() is None:
            try:
                with socket.create_connection((target, port), timeout=0.25):
                    url_host = f"[{target}]" if ip.version == 6 else target
                    print(f"\n{READY}http://{url_host}:{port}", flush=True)
                    return
            except OSError:
                time.sleep(0.25)

    args = [
        arg.replace("{host}", host).replace("{port}", str(port))
        for arg in shlex.split(options.extra_args)
    ]
    print(STARTING, flush=True)
    run_process([os.path.expanduser(model), *args], env=env, on_start=announce)


def address(line: str) -> str:
    return line.removeprefix(READY).strip() if line.startswith(READY) else ""
