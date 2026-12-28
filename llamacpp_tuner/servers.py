"""Detached server processes, one per profile, shared by the CLI and the TUI."""

import contextlib
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import psutil

from llamacpp_tuner.backends import BACKENDS, command
from llamacpp_tuner.cache import get_servers_dir
from llamacpp_tuner.profiles import ProfileError, validate_name

LCT = [sys.executable, "-m", "llamacpp_tuner.cli"]
DRM = Path("/sys/class/drm")
AMDGPU_IDS = Path("/usr/share/libdrm/amdgpu.ids")


def log_path(name: str) -> Path:
    validate_name(name)
    return get_servers_dir() / f"{name}.log"


def _state_path(name: str) -> Path:
    return get_servers_dir() / f"{name}.json"


def child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}


def alive(pid: int) -> bool:
    # Reap a server this process started, or a finished one lingers as a zombie.
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    # A server started in another process can be a zombie until its parent polls.
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def uptime(pid: int) -> int | None:
    """Whole seconds since launch, including suspend, or None if unavailable."""
    if sys.platform != "linux":
        with contextlib.suppress(psutil.Error):
            return int(time.time() - psutil.Process(pid).create_time())
        return None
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
    # A TUI can stay open across a server restart and PID reuse.
    if pid in running().values():
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGINT)


def _profile_id(args: str) -> str:
    # Compare launch settings without copying environment values into server state.
    return hashlib.sha256(shlex.join(shlex.split(args)).encode()).hexdigest()


def running(*, expected: dict[str, str] | None = None) -> dict[str, int]:
    """Read without deleting state. Another client may be replacing a dead server."""
    found = {}
    for path in sorted(get_servers_dir().glob("*.json")):
        try:
            state = json.loads(path.read_text())
            pid = state["pid"]
            if (
                type(pid) is not int
                or pid <= 1
                or not alive(pid)
                or os.getpgid(pid) != pid
            ):
                continue
            process = psutil.Process(pid)
            # Older releases recorded only the PID. Verify the actual wrapper
            # before adopting one, so an unrelated job never receives SIGINT.
            if "created" in state:
                if process.create_time() != state["created"]:
                    continue
            elif process.cmdline()[1:] != [*LCT[1:], "serve", path.stem]:
                continue
            if (
                expected
                and path.stem in expected
                and "profile" in state
                and _profile_id(expected[path.stem]) != state["profile"]
            ):
                raise ProfileError(
                    f"{path.stem} is running with different settings. "
                    f"Check 'lct ps'. To apply the changes, run lct down {shlex.quote(path.stem)} "
                    f"then lct up {shlex.quote(path.stem)}."
                )
            found[path.stem] = pid
        except (OSError, psutil.Error, ValueError, KeyError, TypeError, OverflowError):
            continue
    return found


def _user_systemd() -> bool:
    # Many containers have systemd-run installed but no user manager.
    if not shutil.which("systemd-run"):
        return False
    try:
        probe = subprocess.run(
            ["systemctl", "--user", "show", "--property=Version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def start(name: str, args: str) -> int:
    """Start the profile the caller validated, even if the file changes."""
    logfile = log_path(name)
    profile_id = _profile_id(args)
    # Keep Python from importing another checkout from the caller's working directory.
    cmd = [LCT[0], "-P", *LCT[1:], "_serve", name]
    # Isolate the server from shutdown and OOM kills in an agent's cgroup.
    if _user_systemd():
        cmd = ["systemd-run", "--user", "--scope", "--collect", "--", *cmd]
    with (get_servers_dir() / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if name in running():
            raise RuntimeError(f"{name} is already running.")
        with logfile.open("w") as log, tempfile.TemporaryFile() as profile:
            profile.write(args.encode())
            profile.seek(0)
            # A multiline argument must never look like a server readiness message.
            command = shlex.join(cmd).replace("\n", r"\n")
            log.write(f"$ {command}\n")
            log.flush()
            proc = subprocess.Popen(
                cmd,
                stdin=profile,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env(),
                start_new_session=True,
            )
        try:
            created = psutil.Process(proc.pid).create_time()
            with tempfile.TemporaryDirectory(dir=get_servers_dir()) as tmp:
                state = Path(tmp) / "state"
                state.write_text(
                    json.dumps(
                        {"pid": proc.pid, "created": created, "profile": profile_id}
                    )
                )
                state.replace(_state_path(name))
        except BaseException:
            # A launch without a state file cannot be stopped with lct down.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        return proc.pid


def address(line: str) -> str:
    """The address a server announces in a log line, if this is that line."""
    if line.startswith("$ "):
        return ""
    return next(
        (found for backend in BACKENDS.values() if (found := backend.address(line))),
        "",
    )


class Readiness:
    """An external command may print another engine's ready line before binding."""

    def __init__(self, expected: str | None = None) -> None:
        self.external = False
        self.expected = expected

    def feed(self, line: str) -> str:
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)
        if line.rstrip() == command.STARTING:
            self.external = True
        found = command.address(line) if self.external else address(line)
        if found and self.expected and BACKENDS[self.expected].address(line) != found:
            raise ProfileError(
                f"The running server does not match the {self.expected} profile. "
                "Check 'lct ps' before restarting it."
            )
        return found


def url(name: str, expected: str | None = None) -> str:
    """The server's announced address, empty while loading."""
    with (
        contextlib.suppress(FileNotFoundError),
        log_path(name).open(errors="replace") as log,
    ):
        ready = Readiness(expected)
        for line in log:
            if found := ready.feed(line):
                return found
    return ""


class Usage(NamedTuple):
    cpu_seconds: float
    gpu_seconds: float
    ram: int
    vram: int


def usage(pid: int) -> Usage:
    """CPU and GPU time used so far, resident RAM and VRAM of a server's processes."""
    cpu = gpu = ram = vram = 0.0
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return Usage(0, 0, 0, 0)
    for process in processes:
        with contextlib.suppress(psutil.Error, OSError):
            times = process.cpu_times()
            cpu += times.user + times.system
            ram += process.memory_info().rss
            # amdgpu reports each client's VRAM and busy time per engine (ns) in fdinfo;
            # several fds can share a client.
            clients: dict[str, tuple[int, int]] = {}
            for fdinfo in Path(f"/proc/{process.pid}/fdinfo").iterdir():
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
    """CPU milliseconds, RAM and temperature, plus the first AMD GPU for video checks."""
    cpu = psutil.cpu_times()
    # Linux already counts guest time in user and nice.
    total = sum(cpu) - getattr(cpu, "guest", 0) - getattr(cpu, "guest_nice", 0)
    mem = psutil.virtual_memory()
    found = {
        "cpu_busy": int((total - cpu.idle - getattr(cpu, "iowait", 0)) * 1000),
        "cpu_total": int(total * 1000),
        "ram_used": mem.total - mem.available,
        "ram_total": mem.total,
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
