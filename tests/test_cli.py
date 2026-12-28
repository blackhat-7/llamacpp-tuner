"""Tests for the lct CLI."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import psutil
import pytest
from click.testing import CliRunner

from llamacpp_tuner import servers
from llamacpp_tuner.backends import strata
from llamacpp_tuner.cli import main
from llamacpp_tuner.profiles import load_profiles, load_stacks, write_profiles

REAL_KEEP_AWAKE = servers.keep_awake  # conftest stubs the module's copy for every test


def test_setup_reports_binary_and_devices():
    with (
        patch(
            "llamacpp_tuner.backends.llama.install_llama",
            return_value=Path("/bin/llama-server"),
        ),
        patch(
            "llamacpp_tuner.backends.llama.list_devices",
            return_value="  Vulkan0: AMD GPU",
        ),
    ):
        result = CliRunner().invoke(main, ["setup"])

    assert result.exit_code == 0
    assert "/bin/llama-server" in result.output and "Vulkan0: AMD GPU" in result.output
    assert "No GPU found" not in result.output


def test_setup_says_how_to_fix_a_missing_gpu():
    with (
        patch(
            "llamacpp_tuner.backends.llama.install_llama",
            return_value=Path("/bin/llama-server"),
        ),
        patch(
            "llamacpp_tuner.backends.llama.list_devices",
            return_value="Available devices:\n  (none)",
        ),
    ):
        result = CliRunner().invoke(main, ["setup"])

    assert result.exit_code == 0 and "No GPU found" in result.stderr
    assert "No GPU found" not in result.stdout


def test_pull_requires_quant_or_file():
    result = CliRunner().invoke(main, ["pull", "owner/repo"])

    assert result.exit_code != 0
    assert "exactly one" in result.output


def test_pull_accepts_any_quant():
    with (
        patch(
            "llamacpp_tuner.cli.download_model",
            return_value=Path("models/owner/repo/model-Q6_K.gguf"),
        ) as download,
        patch("llamacpp_tuner.cli.download_mmproj", return_value=None),
    ):
        result = CliRunner().invoke(main, ["pull", "owner/repo", "--quant", "Q6_K"])

    assert result.exit_code == 0
    download.assert_called_once_with(
        "owner/repo", quant="Q6_K", filename=None, force=False
    )


def test_serve_preserves_llama_defaults():
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model",
            return_value=Path("models/model-Q6_K.gguf"),
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(
            main,
            [
                "serve",
                "model-Q6_K.gguf",
                "--extra-args",
                '-ngl all -ot "blk.*=CUDA0"',
            ],
        )

    assert result.exit_code == 0
    assert run_server.call_args.args[0] == [
        "-m",
        "models/model-Q6_K.gguf",
        "-ngl",
        "all",
        "-ot",
        "blk.*=CUDA0",
    ]


def test_serve_runs_the_named_server_binary(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model", return_value=Path("m.gguf")
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(main, ["serve", "m.gguf", "--server", str(binary)])
        rejected = CliRunner().invoke(
            main, ["serve", "c.json", "--backend", "strata", "--server", str(binary)]
        )

    assert result.exit_code == 0
    assert run_server.call_args.kwargs["binary"] == binary
    assert rejected.exit_code != 0


def test_serve_adds_only_explicit_common_args():
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model",
            return_value=Path("models/model.gguf"),
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(
            main,
            [
                "serve",
                "model.gguf",
                "--ctx",
                "32768",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
            ],
        )

    assert result.exit_code == 0
    assert run_server.call_args.args[0] == [
        "-m",
        "models/model.gguf",
        "-c",
        "32768",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]


def test_serve_supports_explicit_projector(tmp_path):
    projector = tmp_path / "mmproj.gguf"
    projector.touch()

    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model",
            return_value=Path("models/model.gguf"),
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(
            main,
            [
                "serve",
                "model.gguf",
                "--mmproj",
                str(projector),
                "--no-mmproj-offload",
            ],
        )

    assert result.exit_code == 0
    args = run_server.call_args.args[0]
    assert args[args.index("--mmproj") + 1] == str(projector)
    assert "--no-mmproj-offload" in args


def test_serve_expands_alias_and_later_options_override(monkeypatch, tmp_path):
    aliases = tmp_path / "aliases.toml"
    aliases.write_text(
        "qwen = \"owner/repo --file model.gguf --ctx 4096 --extra-args '-ngl all -fa on'\"\n"
    )
    monkeypatch.setattr("llamacpp_tuner.profiles.get_profiles_path", lambda: aliases)

    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model",
            return_value=Path("models/model.gguf"),
        ) as resolve,
        patch("llamacpp_tuner.backends.llama.get_mmproj_path", return_value=None),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(main, ["serve", "qwen", "--ctx", "8192"])

    assert result.exit_code == 0
    resolve.assert_called_once_with("owner/repo", quant=None, filename="model.gguf")
    assert run_server.call_args.args[0] == [
        "-m",
        "models/model.gguf",
        "-c",
        "8192",
        "-ngl",
        "all",
        "-fa",
        "on",
    ]


def test_invalid_alias_file_is_a_user_error(monkeypatch, tmp_path):
    aliases = tmp_path / "aliases.toml"
    aliases.write_text("qwen = [\n")
    monkeypatch.setattr("llamacpp_tuner.profiles.get_profiles_path", lambda: aliases)

    result = CliRunner().invoke(main, ["serve", "qwen"])

    assert result.exit_code != 0
    assert "Invalid" in result.output


def test_models_lists_namespaced_path(monkeypatch, tmp_path):
    root = tmp_path / "models"
    model = root / "owner" / "repo" / "model.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x" * 1024)
    monkeypatch.setattr("llamacpp_tuner.cli.get_models_dir", lambda: root)
    monkeypatch.setattr("llamacpp_tuner.cli.list_downloaded_models", lambda: [model])

    result = CliRunner().invoke(main, ["models"])

    assert result.exit_code == 0
    assert "owner/repo/model.gguf" in result.output


FAKE_SERVER = """
import time
print("main: server is listening on http://127.0.0.1:9", flush=True)
try:
    time.sleep(30)
except KeyboardInterrupt:
    pass
"""


def test_up_starts_a_stack_waits_and_down_stops_it(monkeypatch, tmp_path):
    aliases = tmp_path / "aliases.toml"
    aliases.write_text('a = "m.gguf"\nb = "m.gguf"\n\n[stacks]\nboth = ["a", "b"]\n')
    monkeypatch.setenv("LCT_HOME", str(tmp_path))
    monkeypatch.setattr("llamacpp_tuner.profiles.get_profiles_path", lambda: aliases)
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )
    try:
        result = CliRunner().invoke(main, ["up", "both"])
        assert result.exit_code == 0, result.output
        assert "a: http://127.0.0.1:9" in result.output
        assert set(servers.running()) == {"a", "b"}
        assert "b " in CliRunner().invoke(main, ["ps"]).output
        active = servers.running()
        assert CliRunner().invoke(main, ["up", "both", "--timeout", "5"]).exit_code == 0
        assert servers.running() == active

        result = CliRunner().invoke(main, ["down"])
        assert "a: stopped" in result.output and "b: stopped" in result.output
        assert servers.running() == {}
    finally:
        for pid in servers.running().values():
            servers.interrupt(pid)


@pytest.mark.skipif(not shutil.which("systemd-run"), reason="needs systemd")
def test_a_server_leaves_the_callers_cgroup(monkeypatch):
    if subprocess.run(
        ["systemctl", "--user", "show-environment"], stdout=subprocess.DEVNULL
    ).returncode:
        pytest.skip("needs a running user systemd manager")
    # In it, an agent host's restart or OOM stop (Paseo) would take the server down too.
    monkeypatch.setattr(
        "llamacpp_tuner.servers.LCT", [sys.executable, "-c", FAKE_SERVER]
    )
    ours = Path("/proc/self/cgroup").read_text()
    pid = servers.start("a", "m.gguf")
    cgroup = Path(f"/proc/{pid}/cgroup")
    try:
        deadline = time.monotonic() + 10
        while cgroup.read_text() == ours and time.monotonic() < deadline:
            time.sleep(0.1)
        assert cgroup.read_text() != ours
        assert servers.alive(pid)
    finally:
        servers.interrupt(pid)


def test_a_server_another_process_has_not_reaped_is_dead():
    # The TUI starts servers, so a stopped one stays its zombie until it polls;
    # `lct up` from a shell must still see the server as gone.
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, time; p = subprocess.Popen(['true']);"
            " print(p.pid, flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert parent.stdout
        pid = int(parent.stdout.readline())
        child = psutil.Process(pid)
        deadline = time.monotonic() + 10
        while child.status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.status() == psutil.STATUS_ZOMBIE
        assert not servers.alive(pid)
    finally:
        parent.kill()
        parent.wait()


def test_up_rejects_unknown_names(monkeypatch, tmp_path):
    aliases = tmp_path / "aliases.toml"
    aliases.write_text('a = "m.gguf"\n[stacks]\nbad = ["a", "nope"]\n')
    monkeypatch.setattr("llamacpp_tuner.profiles.get_profiles_path", lambda: aliases)

    result = CliRunner().invoke(main, ["up", "bad"])

    assert result.exit_code != 0
    assert "Unknown profile or stack: nope" in result.output


def test_writing_aliases_keeps_stacks(monkeypatch, tmp_path):
    aliases = tmp_path / "aliases.toml"
    aliases.write_text('a = "m.gguf"\n[stacks]\nall = ["a"]\n')
    monkeypatch.setattr("llamacpp_tuner.profiles.get_profiles_path", lambda: aliases)

    write_profiles({"a": "m.gguf", "b": "n.gguf"})

    assert load_profiles() == {"a": "m.gguf", "b": "n.gguf"}
    assert load_stacks() == {"all": ["a"]}


def test_usage_and_system_read_live_numbers():
    import os

    used = servers.usage(os.getpid())
    assert used.cpu_seconds > 0 and used.ram > 0
    system = servers.system()
    assert 0 < system["ram_used"] < system["ram_total"]
    assert system["cpu_busy"] <= system["cpu_total"]


def test_system_reads_a_sleeping_gpu_as_idle(monkeypatch, tmp_path):
    (tmp_path / "card0" / "device").mkdir(parents=True)  # a GPU with no VRAM counters
    device = tmp_path / "card1" / "device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_used").write_text("1024\n")
    (device / "mem_info_vram_total").write_text("4096\n")
    # A runtime-suspended amdgpu card refuses this read; a directory fails the same way.
    (device / "gpu_busy_percent").mkdir()
    monkeypatch.setattr(servers, "DRM", tmp_path)

    system = servers.system()
    assert (system["vram_used"], system["vram_total"], system["gpu_busy"]) == (
        1024,
        4096,
        0,
    )


def test_serve_passes_env_to_llama_server(monkeypatch):
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model", return_value=Path("m.gguf")
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(
            main, ["serve", "m.gguf", "--env", "A=1", "--env", "B=x=y"]
        )
        bad = CliRunner().invoke(main, ["serve", "m.gguf", "--env", "A"])

    assert result.exit_code == 0
    assert run_server.call_args.kwargs["env"] == {"A": "1", "B": "x=y"}
    assert bad.exit_code != 0 and "NAME=VALUE" in bad.output


class FakeHip:
    """Stands in for libamdhip64, whose C function names the methods mirror."""

    def __init__(self, devices: int) -> None:
        self.devices, self.device, self.held = devices, -1, []

    def hipInit(self, flags: int) -> int:  # noqa: N802
        return 0

    def hipGetDeviceCount(self, count) -> int:  # noqa: N802
        count._obj.value = self.devices
        return 0

    def hipSetDevice(self, device: int) -> int:  # noqa: N802
        self.device = device
        return 0

    def hipMalloc(self, pointer, size) -> int:  # noqa: N802
        self.held.append((self.device, size.value))
        return 0


def test_keep_awake_holds_a_byte_on_every_amd_gpu(monkeypatch):
    hip = FakeHip(devices=2)
    monkeypatch.setattr(servers.ctypes, "CDLL", lambda name: hip)

    assert REAL_KEEP_AWAKE() == 2
    assert hip.held == [(0, 1), (1, 1)]


def test_keep_awake_does_nothing_without_rocm(monkeypatch):
    def missing(name: str):
        raise OSError(name)

    monkeypatch.setattr(servers.ctypes, "CDLL", missing)
    assert REAL_KEEP_AWAKE() == 0


def test_serve_keeps_the_gpu_awake_unless_told_not_to(monkeypatch):
    calls = []

    def hold() -> int:
        calls.append("awake")
        return 1

    monkeypatch.setattr(servers, "keep_awake", hold)
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model", return_value=Path("m.gguf")
        ),
        patch(
            "llamacpp_tuner.backends.llama.run_server",
            lambda *a, **k: calls.append("server"),
        ),
    ):
        default = CliRunner().invoke(main, ["serve", "m.gguf"])
        assert calls == ["awake", "server"]
        calls.clear()
        off = CliRunner().invoke(main, ["serve", "m.gguf", "--no-keep-awake"])

    assert default.exit_code == 0 and "Keeping 1 AMD GPU powered" in default.output
    assert off.exit_code == 0 and calls == ["server"]


def test_serve_still_runs_when_the_gpu_cannot_be_kept_awake(monkeypatch):
    def fail() -> int:
        raise RuntimeError("Could not keep HIP device 0 awake.")

    monkeypatch.setattr(servers, "keep_awake", fail)
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model", return_value=Path("m.gguf")
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(main, ["serve", "m.gguf"])

    assert result.exit_code == 0 and "Warning: Could not keep" in result.output
    run_server.assert_called_once()


def test_serve_jeeves_maps_common_args(tmp_path):
    with patch("llamacpp_tuner.backends.jeeves.run_jeeves") as run_jeeves:
        result = CliRunner().invoke(
            main,
            ["serve", str(tmp_path), "--backend", "jeeves", "--ctx", "2048"]
            + ["--port", "6871", "--no-mmproj", "--extra-args", "--max-rows 2"],
        )
        bad = CliRunner().invoke(
            main, ["serve", str(tmp_path), "--backend", "jeeves", "-q", "Q4_K_M"]
        )

    assert result.exit_code == 0, result.output
    assert run_jeeves.call_args.args[0] == [
        "--model",
        str(tmp_path),
        "--drafter",
        str(tmp_path / "drafter_k4.safetensors"),
        "--max-len",
        "2048",
        "--port",
        "6871",
        "--max-rows",
        "2",
    ]
    assert bad.exit_code != 0 and "whole model directory" in bad.output


def test_serve_strata_runs_its_config(tmp_path):
    config = tmp_path / "strata-iq3_s.json"
    with patch("llamacpp_tuner.backends.strata.run_strata") as run_strata:
        result = CliRunner().invoke(
            main,
            ["serve", str(config), "--backend", "strata", "--host", "100.64.0.1"]
            + ["--port", "6868", "--extra-args", "--api-key k"],
        )
        bad = CliRunner().invoke(
            main, ["serve", str(config), "--backend", "strata", "--ctx", "8192"]
        )

    assert result.exit_code == 0, result.output
    assert run_strata.call_args.args == (
        config,
        ["--host", "100.64.0.1", "--port", "6868", "--api-key", "k"],
    )
    assert bad.exit_code != 0 and "run config" in bad.output


def test_serve_loom_runs_its_package(tmp_path):
    with patch("llamacpp_tuner.backends.loom.run_loom") as run_loom:
        result = CliRunner().invoke(
            main,
            ["serve", str(tmp_path), "--backend", "loom", "--host", "0.0.0.0"]
            + ["--port", "6868", "--extra-args", "--preset=xtx --pool_backing=fixed"],
        )
        port_only = CliRunner().invoke(
            main, ["serve", str(tmp_path), "--backend", "loom", "--port", "6900"]
        )
        bad = CliRunner().invoke(
            main, ["serve", str(tmp_path), "--backend", "loom", "--ctx", "8192"]
        )

    assert result.exit_code == 0, result.output
    assert port_only.exit_code == 0, port_only.output
    first, second = run_loom.call_args_list
    assert first.args == (tmp_path, ["--preset=xtx", "--pool_backing=fixed"])
    assert (first.kwargs["host"], first.kwargs["port"]) == ("0.0.0.0", 6868)
    assert (second.kwargs["host"], second.kwargs["port"]) == ("127.0.0.1", 6900)
    assert bad.exit_code != 0 and "preset" in bad.output


def test_serve_pyroclast_uses_gguf_and_explicit_address(monkeypatch, tmp_path):
    monkeypatch.setenv("LCT_HOME", str(tmp_path))
    binary = tmp_path / "pyroclast" / "pyroclast"
    binary.parent.mkdir()
    binary.touch()
    model = tmp_path / "nano.gguf"
    model.touch()
    with patch("llamacpp_tuner.backends.pyroclast.run_process") as run:
        result = CliRunner().invoke(
            main,
            [
                "serve",
                str(model),
                "--backend",
                "pyroclast",
                "--ctx",
                "262144",
                "--host",
                "100.64.0.1",
                "--port",
                "6868",
                "--no-mmproj",
                "--extra-args",
                "--draft mtp.gguf",
            ],
        )
        wildcard = CliRunner().invoke(
            main, ["serve", str(model), "--backend", "pyroclast", "--host", "0.0.0.0"]
        )
    assert result.exit_code == 0, result.output
    assert wildcard.exit_code != 0 and "specific IPv4 address" in wildcard.output
    run.assert_called_once()
    assert run.call_args.args[0] == [
        str(binary),
        "serve",
        "--model",
        str(model),
        "--host",
        "100.64.0.1",
        "--port",
        "6868",
        "--ctx",
        "262144",
        "--eyes",
        "off",
        "--draft",
        "mtp.gguf",
    ]
    assert run.call_args.kwargs["env"]["PYROCLAST_HIP"].endswith("libamdhip64.so.7")


@pytest.mark.parametrize("engine", ["strata", "loom", "pyroclast"])
def test_setup_runs_the_engines_build_script(monkeypatch, tmp_path, engine):
    script = tmp_path / "engines" / engine / "build.sh"
    script.parent.mkdir(parents=True)
    script.write_text("")
    monkeypatch.setattr(
        "llamacpp_tuner.backends.base.get_checkout_dir", lambda: tmp_path
    )
    with patch("llamacpp_tuner.backends.base.subprocess.run") as run:
        result = CliRunner().invoke(main, ["setup", "--backend", engine, "--force"])

    assert result.exit_code == 0, result.output
    assert run.call_args.args[0] == ["bash", str(script), "--force"]
    assert run.call_args.kwargs["env"]["LCT_HOME"] == str(tmp_path)


def test_setup_outside_a_checkout_says_to_clone_the_repository(monkeypatch):
    monkeypatch.setattr("llamacpp_tuner.backends.base.get_checkout_dir", lambda: None)
    with patch("llamacpp_tuner.backends.base.subprocess.run") as run:
        result = CliRunner().invoke(main, ["setup", "--backend", "loom"])

    assert result.exit_code == 1 and "engines/loom/build.sh" in result.output
    assert "clone" in result.output
    run.assert_not_called()


def test_strata_needs_a_run_config(tmp_path):
    missing = CliRunner().invoke(
        main, ["serve", str(tmp_path / "none.json"), "--backend", "strata"]
    )

    assert missing.exit_code != 0 and "No Strata run config" in missing.output


def test_strata_runs_from_the_configs_cwd(tmp_path):
    checkout = tmp_path / "Strata"
    (checkout / ".venv" / "bin").mkdir(parents=True)
    (checkout / ".venv" / "bin" / "python").write_text("")
    config = tmp_path / "configs" / "strata-x.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"cwd": str(checkout)}))
    with patch("llamacpp_tuner.backends.strata.run_process") as run_process:
        strata.run_strata(config, ["--port", "6868"])

    assert run_process.call_args.args[0][:2] == [
        str(checkout / ".venv" / "bin" / "python"),
        str(checkout / "serve" / "server.py"),
    ]
    assert run_process.call_args.kwargs["cwd"] == checkout


def test_pull_all_downloads_the_whole_repository():
    with patch(
        "llamacpp_tuner.cli.download_repository", return_value=Path("models/o%2Fr")
    ) as download:
        result = CliRunner().invoke(main, ["pull", "o/r", "--all"])

    assert result.exit_code == 0
    download.assert_called_once_with("o/r", force=False)


def test_address_reads_each_backends_ready_line():
    assert servers.address("main: server is listening on http://h:1") == "http://h:1"
    assert servers.address('{"serving": "http://h:2", "block": 4}') == "http://h:2"
    strata = (
        "ready: http://h:3/v1  (OpenAI: /v1/chat/completions, context 131072 tokens)"
    )
    assert servers.address(strata) == "http://h:3"
    loom = "lct: Loom at 127.0.0.1:41000; listening on http://0.0.0.0:6868"
    assert servers.address(loom) == "http://0.0.0.0:6868"
    assert servers.address("loading model") == ""


def test_strata_gets_the_file_a_symlinked_config_points_at(tmp_path):
    # Strata saves Settings edits over --config; a link must not become a copy.
    checkout = tmp_path / "Strata"
    (checkout / ".venv" / "bin").mkdir(parents=True)
    (checkout / ".venv" / "bin" / "python").write_text("")
    real = checkout / "strata-x.json"
    real.write_text(json.dumps({"cwd": str(checkout)}))
    link = tmp_path / "configs" / "strata-x.json"
    link.parent.mkdir()
    link.symlink_to(real)
    with patch("llamacpp_tuner.backends.strata.run_process") as run_process:
        strata.run_strata(link, [])

    command = run_process.call_args.args[0]
    assert command[command.index("--config") + 1] == str(real)


def test_json_reports_empty_home_and_file_sizes(tmp_path):
    runner = CliRunner()
    for command in ("ps", "models"):
        assert json.loads(runner.invoke(main, [command, "--json"]).output) == []
    path = tmp_path / "models/mmproj.gguf"
    path.write_bytes(b"123")
    assert json.loads(runner.invoke(main, ["models", "--json"]).output) == [
        {"path": str(path), "size_bytes": 3, "projector": True}
    ]


def test_wait_timeout_keeps_loading_server_visible_and_stoppable(tmp_path):
    write_profiles({"chat": "model.gguf"})
    runner = CliRunner()
    with (
        patch.object(servers, "running", return_value={"chat": 123}),
        patch.object(servers, "alive", return_value=True),
        patch.object(servers, "usage", return_value=servers.Usage(0, 0, 3000, 4000)),
        patch.object(servers, "interrupt") as stop,
        patch("time.monotonic", side_effect=[0, 2]),
    ):
        result = runner.invoke(main, ["up", "chat", "--timeout", "1"])
        assert result.exit_code != 0 and "Timed out" in result.output
        stop.assert_not_called()
        assert json.loads(runner.invoke(main, ["ps", "--json"]).output) == [
            {
                "name": "chat",
                "pid": 123,
                "url": None,
                "ram_bytes": 3000,
                "vram_bytes": 4000,
            }
        ]
    (tmp_path / "aliases.toml").unlink()
    with (
        patch.object(servers, "running", return_value={"chat": 123}),
        patch.object(servers, "alive", return_value=False),
        patch.object(servers, "interrupt") as stop,
    ):
        assert runner.invoke(main, ["down", "chat"]).exit_code == 0
        stop.assert_called_once_with(123)


def test_explicit_server_and_repository_win_over_other_files(
    monkeypatch, tmp_path, capfd
):
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "models/org%2Fm.gguf"
    repo.mkdir(parents=True)
    model, projector = repo / "m-Q8_0.gguf", repo / "mmproj.gguf"
    model.touch()
    projector.touch()
    Path("org").mkdir()
    Path("org/m.gguf").touch()
    Path("demo").write_text('#!/bin/sh\necho "selected $@"\n')
    Path("demo").chmod(0o755)
    other = tmp_path / "bin/demo"
    other.parent.mkdir()
    other.write_text("#!/bin/sh\necho wrong\n")
    other.chmod(0o755)
    monkeypatch.setenv("PATH", str(other.parent))

    args = ["serve", "org/m.gguf", "-q", "Q8_0", "--server", "./demo"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert capfd.readouterr().out.strip() == f"selected -m {model} --mmproj {projector}"


@pytest.mark.parametrize("flag", ["--file", "--quant"])
def test_no_fallback_to_local_file_for_missing_repository_selection(tmp_path, flag):
    model = tmp_path / "local-Q4_K_M.gguf"
    model.touch()
    with patch("llamacpp_tuner.backends.llama.run_server") as run:
        result = CliRunner().invoke(main, ["serve", str(model), flag, "absent"])
    assert result.exit_code != 0 and "Error:" in result.output
    run.assert_not_called()


@pytest.mark.parametrize("backend", ["jeeves", "comfyui", "loom"])
def test_model_paths_still_work_after_backend_changes_directory(
    monkeypatch, tmp_path, backend
):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "relative/model"
    model.mkdir(parents=True)
    with patch(f"llamacpp_tuner.backends.{backend}.run_{backend}") as launch:
        result = CliRunner().invoke(
            main, ["serve", "relative/model", "--backend", backend]
        )
    assert result.exit_code == 0, result.output
    args = launch.call_args.args[0]
    assert args[1] == str(model) if backend == "jeeves" else args == model


def test_strata_resolves_a_relative_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    python = tmp_path / "engine/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    config = tmp_path / "config.json"
    config.write_text('{"cwd": "engine"}')
    with patch.object(strata, "run_process") as run:
        strata.run_strata(config, [])
    assert run.call_args.args[0][0] == str(python)


@pytest.mark.parametrize("bad", ["[]", '{"cwd":4}'])
def test_invalid_strata_config_is_a_cli_error(tmp_path, bad):
    config = tmp_path / "config.json"
    config.write_text(bad)
    result = CliRunner().invoke(main, ["serve", str(config), "--backend", "strata"])
    assert result.exit_code == 1 and str(config) in result.output


def test_readiness_requires_a_real_announcement_and_strips_color():
    ready = servers.Readiness()
    assert not ready.feed("worker is not listening on 8080 yet")
    assert not ready.feed("worker is not listening on http://localhost:9")
    assert (
        ready.feed("srv  llama_server: listening on \x1b[32mhttp://h:5\x1b[0m")
        == "http://h:5"
    )
    assert ready.feed("srv  server_on_li: listening on https://h:6") == "https://h:6"


def test_up_uses_the_validated_profile_even_if_concurrently_replaced(
    tmp_path, monkeypatch
):
    path = tmp_path / "aliases.toml"
    monkeypatch.setenv("LCT_PROFILES", str(path))
    model = tmp_path / "m.gguf"
    model.touch()
    binary = tmp_path / "engine"
    binary.write_text(
        '#!/bin/sh\necho "main: server is listening on http://h:7"\nexec sleep 15\n'
    )
    binary.chmod(0o755)
    write_profiles(
        {"chat": f"{model} --server {binary} --env X=private --no-keep-awake"}
    )
    start = servers.start

    def race(*args, **kwargs):
        write_profiles({"chat": "other.gguf --server /does/not/exist --no-keep-awake"})
        return start(*args, **kwargs)

    monkeypatch.setattr(servers, "start", race)
    runner = CliRunner()
    try:
        result = runner.invoke(main, ["up", "--timeout", "5", "chat"])
        assert result.exit_code == 0 and "http://h:7" in result.output, result.output
        assert "private" not in servers.log_path("chat").read_text()
        assert "private" not in (tmp_path / "servers/chat.json").read_text()
        again = runner.invoke(main, ["up", "--timeout", "5", "chat"])
        assert again.exit_code == 1 and "lct down" in again.output
        assert "chat" in servers.running()
    finally:
        runner.invoke(main, ["down", "chat"])
