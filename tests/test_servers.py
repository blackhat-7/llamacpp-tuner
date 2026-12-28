"""Process and GPU telemetry shared by the TUI and CLI."""

import subprocess
import time
from unittest.mock import patch

import pytest

from llamacpp_tuner import servers
from llamacpp_tuner.servers import GPU


def test_uptime_uses_process_start_ticks_and_the_boot_clock():
    stat = b"123 (model ) worker) S " + b"0 " * 18 + b"1250 0"
    with (
        patch("pathlib.Path.read_bytes", return_value=stat),
        patch("os.sysconf", return_value=250),
        patch("time.clock_gettime", return_value=72.8) as clock,
    ):
        assert servers.uptime(123) == 67
        clock.assert_called_once_with(time.CLOCK_BOOTTIME)


def test_uptime_is_unknown_when_a_server_exits():
    zombie = b"123 (server) Z " + b"0 " * 18 + b"1250 0"
    with patch("pathlib.Path.read_bytes", return_value=zombie):
        assert servers.uptime(123) is None
    with patch("pathlib.Path.read_bytes", side_effect=FileNotFoundError):
        assert servers.uptime(123) is None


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
