"""Run the pinned Pyroclast Linux inference engine."""

import ipaddress
import json
import os
import shlex
import urllib.request

from llamacpp_tuner.backends.base import (
    ServeOptions,
    UnsupportedOptionError,
    build_engine,
    run_process,
)
from llamacpp_tuner.cache import get_cache_dir
from llamacpp_tuner.downloader import resolve_model


def validate(options: ServeOptions) -> str:
    if options.no_mmproj_offload:
        raise UnsupportedOptionError(
            "Pyroclast does not support CPU projector offload."
        )
    host = options.host or "127.0.0.1"
    if host == "localhost":
        host = "127.0.0.1"
    try:
        if ipaddress.IPv4Address(host).is_unspecified:
            raise ValueError
    except ValueError as error:
        raise UnsupportedOptionError(
            "Pyroclast needs a specific IPv4 address for --host."
        ) from error
    return host


def serve(model: str, options: ServeOptions, env: dict[str, str]) -> None:
    host = validate(options)
    cache = get_cache_dir()
    binary = cache / "pyroclast" / "pyroclast"
    if not binary.is_file():
        raise FileNotFoundError(
            "Pyroclast is missing. Run 'lct setup --backend pyroclast'."
        )
    target = resolve_model(model, options.quant, options.filename)
    sdk = cache / "rocm-10.2" / "lib/python3.12/site-packages"
    core = sdk / "_rocm_sdk_core" / "lib"
    libraries = sdk / "_rocm_sdk_libraries" / "lib"
    devel = sdk / "_rocm_sdk_devel"
    runtime = {
        "PYROCLAST_ROCM": str(devel),
        "PYROCLAST_HIP": str(core / "libamdhip64.so.7"),
        "LD_LIBRARY_PATH": os.pathsep.join(
            map(str, (core, libraries, devel / "lib", "/usr/lib"))
        ),
        **env,
    }
    command = [
        str(binary),
        "serve",
        "--model",
        str(target),
        "--host",
        host,
        "--port",
        str(options.port or 8080),
    ]
    if options.ctx is not None:
        command += ["--ctx", str(options.ctx)]
    if options.no_mmproj:
        command += ["--eyes", "off"]
    elif options.mmproj:
        command += ["--eyes", str(options.mmproj)]
    run_process(command + shlex.split(options.extra_args), env=runtime)


def setup(force: bool, cmake_args: tuple[str, ...], torch_index: str | None) -> str:
    return build_engine("pyroclast", force)


def status(url: str) -> dict:
    """The server's /stats: live decode counters and the last request's timings."""
    with urllib.request.urlopen(f"{url}/stats", timeout=2) as response:
        return json.load(response)


def address(line: str) -> str:
    return (
        line.removeprefix("Pyroclast listening at ").strip()
        if line.startswith("Pyroclast listening at ")
        else ""
    )
