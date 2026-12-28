"""Detached llama-server processes, one per profile, shared by the CLI and the TUI."""

import contextlib
import ctypes
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

from llamacpp_tuner.backends import BACKENDS
from llamacpp_tuner.cache import get_servers_dir

LCT = [sys.executable, "-m", "llamacpp_tuner.cli"]
DRM = Path("/sys/class/drm")
AMDGPU_IDS = Path("/usr/share/libdrm/amdgpu.ids")


def log_path(name: str) -> Path:
    return get_servers_dir() / f"{name}.log"


def _state_path(name: str) -> Path:
    return get_servers_dir() / f"{name}.json"


def child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}


def alive(pid: int) -> bool:
    # Reap a server this process started, or a finished one lingers as a zombie.
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    # Only its parent can reap a zombie, and the TUI may not poll for a while; until
    # then `lct up` from another process must not take the stopped server for running.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def uptime(pid: int) -> int | None:
    """Whole seconds since launch, including suspend, or None if unavailable."""
    try:
        # Field 22 counts ticks since boot. The process name may contain ')'.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        if fields[0] == b"Z":
            return None
        started = int(fields[19]) / os.sysconf("SC_CLK_TCK")
        return int(time.clock_gettime(time.CLOCK_BOOTTIME) - started)
    except (OSError, IndexError, ValueError):
        return None


def interrupt(pid: int) -> None:
    """SIGINT the process group, like Ctrl-C; llama-server ignores a plain SIGTERM."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGINT)


def running() -> dict[str, int]:
    """Profile name to pid for every server still alive; stale state is removed."""
    found = {}
    for path in sorted(get_servers_dir().glob("*.json")):
        pid = json.loads(path.read_text())["pid"]
        if alive(pid):
            found[path.stem] = pid
        else:
            path.unlink(missing_ok=True)
    return found


def start(name: str) -> int:
    """Start `lct serve NAME` in its own session so it outlives the caller."""
    if name in running():
        raise RuntimeError(f"{name} is already running.")
    cmd = [*LCT, "serve", name]
    # In the caller's cgroup a server shares the caller's fate: restarting the caller's
    # unit kills it, and when the kernel OOM-kills the server, a unit with OOMPolicy=stop
    # (Paseo) stops every agent in it. A scope of its own keeps the two apart.
    if shutil.which("systemd-run"):
        cmd = ["systemd-run", "--user", "--scope", "--collect", "--", *cmd]
    with log_path(name).open("w") as log:
        # A multiline argument must never look like a server readiness message.
        command = shlex.join(cmd).replace("\n", r"\n")
        log.write(f"$ {command}\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=child_env(),
            start_new_session=True,
        )
    _state_path(name).write_text(json.dumps({"pid": proc.pid}))
    return proc.pid


def address(line: str) -> str:
    """The address a server announces in a log line, if this is that line."""
    if line.startswith("$ "):
        return ""
    return next(
        (found for backend in BACKENDS.values() if (found := backend.address(line))),
        "",
    )


def url(name: str) -> str:
    """The server's announced address, empty while loading."""
    with (
        contextlib.suppress(FileNotFoundError),
        log_path(name).open(errors="replace") as log,
    ):
        for line in log:
            if found := address(line):
                return found
    return ""


class Usage(NamedTuple):
    cpu_seconds: float
    gpu_seconds: float
    ram: int
    vram: int


def _tree(pid: int) -> list[int]:
    """A server's process and its descendants (lct, then llama-server)."""
    found, pending = [], [pid]
    while pending:
        current = pending.pop()
        found.append(current)
        with contextlib.suppress(OSError):
            children = Path(f"/proc/{current}/task/{current}/children").read_text()
            pending += [int(child) for child in children.split()]
    return found


def usage(pid: int) -> Usage:
    """CPU and GPU time used so far, resident RAM and VRAM of a server's processes."""
    cpu = gpu = ram = vram = 0.0
    for current in _tree(pid):
        with contextlib.suppress(OSError):
            # Fields after the ')' that ends the command name; utime and stime are 12, 13.
            stat = Path(f"/proc/{current}/stat").read_text().rsplit(")", 1)[1].split()
            cpu += (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK")
            for line in Path(f"/proc/{current}/status").read_text().splitlines():
                if line.startswith("VmRSS"):  # absent for zombies
                    ram += int(line.split()[1]) * 1024
            # amdgpu reports each client's VRAM and busy time per engine (ns) in fdinfo;
            # several fds can share a client.
            clients: dict[str, tuple[int, int]] = {}
            for fdinfo in Path(f"/proc/{current}/fdinfo").iterdir():
                with contextlib.suppress(OSError):
                    info = dict(
                        line.split(":", 1)
                        for line in fdinfo.read_text().splitlines()
                        if ":" in line
                    )
                    if "drm-memory-vram" in info:
                        size = int(info["drm-memory-vram"].split()[0]) * 1024
                        busy = sum(
                            int(value.split()[0])
                            for key, value in info.items()
                            if key.startswith("drm-engine-")
                        )
                        clients[info.get("drm-client-id", fdinfo.name)] = (size, busy)
            vram += sum(size for size, _ in clients.values())
            gpu += sum(busy for _, busy in clients.values()) / 1e9
    return Usage(cpu, gpu, int(ram), int(vram))


def _temperature(hwmon: Path, label: str) -> int | None:
    """°C of the hwmon sensor with this label, if present."""
    for sensor in hwmon.glob("temp*_label"):
        with contextlib.suppress(OSError, ValueError):
            if sensor.read_text().strip() == label:
                return (
                    int(
                        sensor.with_name(
                            sensor.name.replace("label", "input")
                        ).read_text()
                    )
                    // 1000
                )
    return None


def keep_awake() -> int:
    """Hold every AMD GPU that ROCm HIP sees out of runtime suspend until this
    process exits, and return how many. Without ROCm there is nothing to hold.

    An idle AMD card with no display suspends after ~5 s and moves a Vulkan
    server's model to system RAM. ROCm keeps a card powered while any process
    holds memory on it, so one byte per card is enough.
    """
    try:
        hip = ctypes.CDLL("libamdhip64.so")
    except OSError:
        return 0
    count = ctypes.c_int()
    if hip.hipInit(0) or hip.hipGetDeviceCount(ctypes.byref(count)):
        return 0
    for device in range(count.value):
        memory = ctypes.c_void_p()
        if hip.hipSetDevice(device) or hip.hipMalloc(
            ctypes.byref(memory), ctypes.c_size_t(1)
        ):
            raise RuntimeError(f"Could not keep HIP device {device} awake.")
    return count.value


@dataclass(frozen=True)
class GPU:
    """One GPU's load (%), temperature (°C), and VRAM counters (bytes)."""

    name: str
    busy: int | None
    temp: int | None
    used: int
    total: int


@cache
def _amd_name(device: Path) -> str:
    # Several Radeon models share a PCI ID. libdrm distinguishes them by revision.
    with contextlib.suppress(OSError, ValueError):
        chip = int((device / "device").read_text(), 16)
        revision = int((device / "revision").read_text(), 16)
        prefix = f"{chip:04X},\t{revision:02X},\t"
        for line in AMDGPU_IDS.read_text().splitlines():
            if line.startswith(prefix):
                return line[len(prefix) :].strip().removeprefix("AMD Radeon ")
    return f"AMD {device.parent.name}"


def _amd_gpus() -> Iterator[GPU]:
    for device in sorted(DRM.glob("card[0-9]*/device")):
        try:
            used = int((device / "mem_info_vram_used").read_text())
            total = int((device / "mem_info_vram_total").read_text())
        except (OSError, ValueError):
            continue
        if total <= 0:
            continue
        # A runtime-suspended GPU refuses these reads (EBUSY); asleep means idle.
        busy, temp = 0, None
        with contextlib.suppress(OSError, ValueError):
            busy = int((device / "gpu_busy_percent").read_text())
            # The hotspot (junction) is what throttles, not the edge sensor.
            for hwmon in device.glob("hwmon/hwmon*"):
                if (temp := _temperature(hwmon, "junction")) is not None:
                    break
        yield GPU(_amd_name(device), busy, temp, used, total)


def _nvidia_sensor(value: str) -> int | None:
    # New drivers report fractional degrees. Unsupported sensors return N/A.
    try:
        return round(float(value))
    except (ValueError, OverflowError):
        return None


def gpus() -> list[GPU]:
    """Sample AMD and NVIDIA cards with dedicated memory."""
    cards = list(_amd_gpus())
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1,
        )
    except (OSError, subprocess.SubprocessError):
        return cards
    for row in output.splitlines():
        try:
            model, busy, temp, used, total = row.rsplit(",", 4)
            used_bytes, total_bytes = int(used) << 20, int(total) << 20
        except ValueError:
            continue
        if total_bytes > 0:
            name = model.strip().removeprefix("NVIDIA ").removeprefix("GeForce ")
            cards.append(
                GPU(
                    name,
                    _nvidia_sensor(busy),
                    _nvidia_sensor(temp),
                    used_bytes,
                    total_bytes,
                )
            )
    return cards


def system(*, include_gpu: bool = True) -> dict[str, int]:
    """CPU ticks, RAM and temperature, plus the first AMD GPU for video checks."""
    cpu = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]
    meminfo = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
    }
    found = {
        "cpu_busy": sum(map(int, cpu))
        - int(cpu[3])
        - int(cpu[4]),  # minus idle, iowait
        "cpu_total": sum(map(int, cpu)),
        "ram_used": meminfo["MemTotal"] - meminfo["MemAvailable"],
        "ram_total": meminfo["MemTotal"],
    }
    if include_gpu and (card := next(_amd_gpus(), None)):
        found["vram_used"], found["vram_total"] = card.used, card.total
        found["gpu_busy"] = card.busy or 0
        if card.temp is not None:
            found["gpu_temp"] = card.temp
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        with contextlib.suppress(OSError):
            is_cpu = (hwmon / "name").read_text().strip() == "coretemp"
            if is_cpu and (celsius := _temperature(hwmon, "Package id 0")) is not None:
                found["cpu_temp"] = celsius
    return found
