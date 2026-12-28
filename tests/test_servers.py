"""Process and GPU telemetry shared by the TUI and CLI."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import psutil
import pytest

from llamacpp_tuner import servers
from llamacpp_tuner.servers import GPU


@pytest.mark.skipif(sys.platform != "linux", reason="Linux boot clock")
def test_uptime_uses_process_start_ticks_and_the_boot_clock():
    stat = b"123 (model ) worker) S " + b"0 " * 18 + b"1250 0"
    with (
        patch("pathlib.Path.read_bytes", return_value=stat),
        patch("os.sysconf", return_value=250),
        patch("time.clock_gettime", return_value=72.8) as clock,
    ):
        assert servers.uptime(123) == 67
        clock.assert_called_once_with(time.CLOCK_BOOTTIME)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs")
def test_uptime_is_unknown_when_a_server_exits():
    zombie = b"123 (server) Z " + b"0 " * 18 + b"1250 0"
    with patch("pathlib.Path.read_bytes", return_value=zombie):
        assert servers.uptime(123) is None
    with patch("pathlib.Path.read_bytes", side_effect=FileNotFoundError):
        assert servers.uptime(123) is None


def test_uptime_without_procfs(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert servers.uptime(os.getpid()) is not None
    with patch("psutil.Process", side_effect=psutil.NoSuchProcess(123)):
        assert servers.uptime(123) is None


def test_only_one_start_per_profile_with_no_user_bus(monkeypatch):
    # Use a real child, including when systemd-run exists in a container.
    monkeypatch.setattr(
        servers, "LCT", [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    monkeypatch.setattr(servers.shutil, "which", lambda _: "/bin/systemd-run")
    with (
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1)),
        ThreadPoolExecutor(2) as pool,
    ):
        starts = [pool.submit(servers.start, "a", "m.gguf") for _ in range(2)]
        errors = [str(s.exception()) for s in starts if s.exception()]
        children = [s.result() for s in starts if not s.exception()]
        try:
            assert errors == ["a is already running."]
            assert len(children) == 1
            assert servers.running() == {"a": children[0]}
            assert "systemd-run" not in servers.log_path("a").read_text()
        finally:
            for pid in children:
                psutil.Process(pid).kill()
                os.waitpid(pid, 0)


def test_state_write_failure_stops_the_untracked_child(monkeypatch):
    monkeypatch.setattr(servers, "_user_systemd", lambda: False)
    monkeypatch.setattr(
        servers, "LCT", [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    (servers.get_servers_dir() / "a.json").mkdir()
    with patch("os.killpg", wraps=os.killpg) as stop, pytest.raises(OSError):
        servers.start("a", "m.gguf")
    stop.assert_called_once()
    assert not servers.alive(stop.call_args.args[0])


def test_corrupt_and_reused_pids_never_signal_another_process():
    directory = servers.get_servers_dir()
    (directory / "broken.json").write_text("{")
    (directory / "zero.json").write_text('{"pid": 0}')
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as proc:
        try:
            path = directory / "other.json"
            for state in ({"pid": proc.pid}, {"pid": proc.pid, "created": 0}):
                path.write_text(json.dumps(state))
                assert servers.running() == {}
                with patch("os.killpg") as kill:
                    servers.interrupt(proc.pid)
                    kill.assert_not_called()
        finally:
            proc.terminate()


def test_existing_pid_only_server_requires_the_right_profile(monkeypatch):
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    monkeypatch.setattr(servers, "LCT", command)
    with subprocess.Popen([*command, "serve", "a"], start_new_session=True) as proc:
        try:
            for name in ("a", "b"):
                (servers.get_servers_dir() / f"{name}.json").write_text(
                    json.dumps({"pid": proc.pid})
                )
            assert servers.running() == {"a": proc.pid}
        finally:
            proc.terminate()


def test_gpus_combines_amd_and_nvidia_and_keeps_video_on_the_first_amd(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(servers, "DRM", tmp_path)
    ids = tmp_path / "amdgpu.ids"
    ids.write_text(
        "744C,\tCC,\tAMD Radeon RX 7900 XT\n744C,\tC8,\tAMD Radeon RX 7900 XTX\n"
    )
    monkeypatch.setattr(servers, "AMDGPU_IDS", ids)
    (tmp_path / "card0/device").mkdir(parents=True)
    for index, revision in [(1, "c8"), (2, "cc")]:
        device = tmp_path / f"card{index}/device"
        device.mkdir(parents=True)
        (device / "device").write_text("0x744c")
        (device / "revision").write_text(f"0x{revision}")
        (device / "mem_info_vram_used").write_text(str(1024 * index))
        (device / "mem_info_vram_total").write_text(str(4096 * index))
    first = tmp_path / "card1/device"
    (first / "gpu_busy_percent").write_text("58")
    hwmon = first / "hwmon/hwmon0"
    hwmon.mkdir(parents=True)
    (hwmon / "temp2_label").write_text("junction")
    (hwmon / "temp2_input").write_text("72000")
    output = "NVIDIA GeForce RTX 4070, 15, 37.74, 210, 12282\n"
    with patch("subprocess.check_output", return_value=output) as query:
        assert servers.gpus() == [
            GPU("RX 7900 XTX", 58, 72, 1024, 4096),
            GPU("RX 7900 XT", 0, None, 2048, 8192),
            GPU("RTX 4070", 15, 38, 210 << 20, 12282 << 20),
        ]
        system = servers.system()
        assert system["vram_used"] == 1024 and system["vram_total"] == 4096
        assert "vram_used" not in servers.system(include_gpu=False)
        query.assert_called_once()


def test_unavailable_nvidia_sensors_or_bad_row_do_not_hide_other_cards(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(servers, "DRM", tmp_path)
    output = "Unknown, 0, 1, N/A, N/A\nNVIDIA A100, [N/A], [N/A], 1, 40960\n"
    with patch("subprocess.check_output", return_value=output):
        assert servers.gpus() == [GPU("A100", None, None, 1 << 20, 40960 << 20)]


@pytest.mark.parametrize(
    "failure", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 1)]
)
def test_unavailable_nvidia_driver_keeps_amd_visible(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(servers, "DRM", tmp_path)
    device = tmp_path / "card1/device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_used").write_text("1")
    (device / "mem_info_vram_total").write_text("2")
    with patch("subprocess.check_output", side_effect=failure):
        assert servers.gpus() == [GPU("AMD card1", 0, None, 1, 2)]
