"""Build and run llama.cpp."""

import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from llamacpp_tuner.backends.base import (
    ServeOptions,
    UnsupportedOptionError,
    run_process,
)
from llamacpp_tuner.cache import get_llama_dir
from llamacpp_tuner.downloader import get_mmproj_path, resolve_model

LLAMA_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
# Every llama.cpp build is published as a prerelease, so "latest" finds none.
RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"


def _managed_binary(source_dir: Path, name: str = "llama-server") -> Path | None:
    if platform.system() == "Windows":
        name += ".exe"
    bin_dir = source_dir / "build" / "bin"
    candidates = [bin_dir / name, bin_dir / "Release" / name]
    return next((path for path in candidates if path.is_file()), None)


def get_llama_binary(name: str = "llama-server") -> Path | None:
    """Find a llama.cpp tool such as llama-server or llama-bench."""
    if system_binary := shutil.which(name):
        return Path(system_binary)
    return _managed_binary(get_llama_dir(), name)


def _clone_source(source_dir: Path) -> None:
    # A prebuilt installation or local files can already share this directory.
    with tempfile.TemporaryDirectory(dir=source_dir) as scratch:
        subprocess.run(
            ["git", "clone", "--depth", "1", LLAMA_REPO_URL, scratch], check=True
        )
        entries = list(Path(scratch).iterdir())
        for entry in entries:
            target = source_dir / entry.name
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Cannot install llama.cpp over {target}.")
        for entry in entries:
            entry.rename(source_dir / entry.name)


def build_from_source(
    force: bool = False, extra_cmake_args: Sequence[str] = ()
) -> Path:
    """Build llama.cpp with an available CUDA or Vulkan backend."""
    source_dir = get_llama_dir()
    build_dir = source_dir / "build"

    if (binary := _managed_binary(source_dir)) and not force:
        return binary
    if not (source_dir / ".git").exists():
        _clone_source(source_dir)

    configure = ["cmake", "-S", str(source_dir), "-B", str(build_dir)]
    nvcc = shutil.which("nvcc")
    if nvcc:
        configure.extend(["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={nvcc}"])
    elif shutil.which("vulkaninfo"):
        configure.append("-DGGML_VULKAN=ON")
    configure.extend(extra_cmake_args)
    jobs = min(os.cpu_count() or 4, 4) if nvcc else os.cpu_count() or 4
    build = ["cmake", "--build", str(build_dir), "--config", "Release", "-j", str(jobs)]

    # CMake embeds absolute paths, so build in place and move the old build aside.
    with tempfile.TemporaryDirectory(dir=source_dir) as scratch:
        previous = Path(scratch) / "previous"
        had_build = os.path.lexists(build_dir)
        if force and had_build:
            build_dir.rename(previous)
        try:
            subprocess.run(configure, check=True)
            subprocess.run(build, check=True)
            if not (binary := _managed_binary(source_dir)):
                raise RuntimeError("Build succeeded but llama-server was not created.")
            return binary
        except BaseException:
            if (force or not had_build) and build_dir.exists():
                build_dir.rename(Path(scratch) / "failed")
            if force and had_build:
                previous.rename(build_dir)
            raise


def _release_assets() -> list[tuple[str, str]]:
    """(prefix, suffix) of each release asset for this machine's GPU.

    NVIDIA gets CUDA plus its runtime libraries, everything else Vulkan, macOS Metal.
    """
    system = platform.system()
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    if system == "Darwin":
        return [("llama-", f"-bin-macos-{arch}.tar.gz")]
    # nvidia-smi ships with NVIDIA's driver, which is all CUDA 12 needs once
    # the runtime libraries come from the release; no toolkit or compiler.
    cuda = {"Linux": "ubuntu-cuda-12.8-x64.tar.gz", "Windows": "win-cuda-12.4-x64.zip"}
    if shutil.which("nvidia-smi") and arch == "x64" and system in cuda:
        build = f"-bin-{cuda[system]}"
        return [("llama-", build), ("cudart-llama-", build)]
    vulkan = {
        "Linux": f"ubuntu-vulkan-{arch}.tar.gz",
        "Windows": f"win-vulkan-{arch}.zip",
    }
    return [("llama-", f"-bin-{vulkan[system]}")] if system in vulkan else []


def _asset_urls(wanted: list[tuple[str, str]]) -> list[str]:
    """Download URLs of the newest release that has every wanted asset."""
    with urllib.request.urlopen(RELEASES_URL, timeout=30) as response:
        releases = json.load(response)
    for release in releases:
        urls = [
            next(
                (
                    asset["browser_download_url"]
                    for asset in release["assets"]
                    if asset["name"].startswith(prefix)
                    and asset["name"].endswith(suffix)
                ),
                None,
            )
            for prefix, suffix in wanted
        ]
        if wanted and all(urls):
            return [url for url in urls if url]
    raise RuntimeError(
        f"No prebuilt llama.cpp for {platform.system()} {platform.machine()}. "
        "Build it: lct setup --cmake-arg=-DGGML_VULKAN=ON"
    )


def download_release() -> Path:
    """Install the newest prebuilt llama.cpp for this machine and check it runs."""
    urls = _asset_urls(_release_assets())
    source_dir = get_llama_dir()
    bin_dir = source_dir / "build" / "bin"
    with tempfile.TemporaryDirectory(dir=source_dir) as scratch:
        staged = Path(scratch) / "build" / "bin"
        for i, url in enumerate(urls):
            print(f"Downloading {url}", flush=True)
            archive = Path(scratch) / url.rsplit("/", 1)[-1]
            urllib.request.urlretrieve(url, archive)
            unpacked = Path(scratch) / str(i)
            if archive.suffix == ".zip":
                shutil.unpack_archive(archive, unpacked)
            else:
                shutil.unpack_archive(archive, unpacked, filter="data")
            # Tarballs wrap everything in one folder; zips do not. The CUDA
            # runtime lands beside llama.cpp, which loads libraries from its
            # own folder.
            entries = list(unpacked.iterdir())
            root = entries[0] if len(entries) == 1 and entries[0].is_dir() else unpacked
            shutil.copytree(root, staged, symlinks=True, dirs_exist_ok=True)
        binary = _managed_binary(Path(scratch))
        if not binary:
            raise RuntimeError(f"{urls[0]} has no llama-server.")
        check = subprocess.run(
            [str(binary), "--version"], capture_output=True, text=True, check=False
        )
        if check.returncode != 0:
            raise RuntimeError(
                f"The prebuilt llama-server does not run here:\n{check.stderr.strip()}\n"
                "Install your GPU driver, or build from source: "
                "lct setup --cmake-arg=-DGGML_VULKAN=ON"
            )

        # Keep the previous install until the new binaries and libraries work together.
        bin_dir.parent.mkdir(parents=True, exist_ok=True)
        previous = Path(scratch) / "previous"
        if bin_dir.exists():
            bin_dir.rename(previous)
        try:
            staged.rename(bin_dir)
        except OSError:
            if previous.exists():
                previous.rename(bin_dir)
            raise
        return bin_dir / binary.relative_to(staged)


def list_devices(binary: Path) -> str:
    """llama.cpp's own list of the GPUs it can use, '(none)' when it finds none."""
    result = subprocess.run(
        [str(binary), "--list-devices"], capture_output=True, text=True, check=False
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"{binary} --list-devices exited with code {result.returncode}. {detail}"
        )
    return (result.stdout or result.stderr).strip()


def install_llama(force: bool = False, extra_cmake_args: Sequence[str] = ()) -> Path:
    """Find llama-server, else download a prebuilt one; CMake arguments build it."""
    existing = get_llama_binary()
    if existing and not force:
        return existing
    if extra_cmake_args:
        return build_from_source(force=force, extra_cmake_args=extra_cmake_args)
    return download_release()


def run_server(
    args: list[str], env: dict[str, str] | None = None, binary: Path | None = None
) -> None:
    """Run llama-server in the foreground; env adds variables to its environment."""
    # A Path strips "./", which would let the shell search path win instead.
    binary = binary.absolute() if binary else get_llama_binary()
    if not binary:
        raise FileNotFoundError(
            "llama-server not found. Install it or run 'lct setup'."
        )
    run_process([str(binary), *args], env=env)


def pick_projector(
    repo: str | None, mmproj: Path | None, no_mmproj: bool
) -> Path | None:
    """Use an explicit projector, else a repository's downloaded one."""
    if mmproj or no_mmproj or not repo:
        return mmproj
    return get_mmproj_path(repo)


def validate(options: ServeOptions) -> None:
    if options.no_mmproj and options.no_mmproj_offload:
        raise UnsupportedOptionError("--no-mmproj-offload requires a projector.")


def serve(model: str, options: ServeOptions, env: dict[str, str]) -> None:
    """Run llama-server for a GGUF path or a downloaded repository."""
    validate(options)
    model_path = resolve_model(model, quant=options.quant, filename=options.filename)
    repo = model if options.quant or options.filename else None
    mmproj = pick_projector(repo, options.mmproj, options.no_mmproj)
    if options.no_mmproj_offload and not mmproj:
        raise UnsupportedOptionError(
            "--no-mmproj-offload requires --mmproj or a downloaded repository projector."
        )
    args = ["-m", str(model_path)]
    for flag, value in (
        ("-c", options.ctx),
        ("--host", options.host),
        ("--port", options.port),
    ):
        if value is not None:
            args.extend([flag, str(value)])
    if mmproj:
        args.extend(["--mmproj", str(mmproj)])
        if options.no_mmproj_offload:
            args.append("--no-mmproj-offload")
    args.extend(shlex.split(options.extra_args))
    run_server(args, env=env, binary=options.server)


def setup(force: bool, cmake_args: tuple[str, ...], torch_index: str | None) -> str:
    """Find or download llama-server; CMake arguments build it instead."""
    binary = install_llama(force=force, extra_cmake_args=cmake_args)
    devices = list_devices(binary)
    if "(none)" in devices:
        print(
            "No GPU found: install your GPU driver (NVIDIA, or Vulkan for "
            "AMD/Intel), then run 'lct setup --force'.",
            file=sys.stderr,
        )
    return f"llama-server: {binary}\n{devices}"


def address(line: str) -> str:
    prefix, _, url = line.partition("listening on ")
    if prefix.endswith((": ", "server is ")) and url.startswith(
        ("http://", "https://")
    ):
        return url.split()[0]
    return ""
