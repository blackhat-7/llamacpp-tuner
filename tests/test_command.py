"""An installed server can be managed without an engine-specific adapter."""

import asyncio
import shlex
import signal
import socket
import sys
from unittest.mock import Mock, patch

import psutil
import pytest
from click.testing import CliRunner
from textual.widgets import OptionList

from llamacpp_tuner import servers
from llamacpp_tuner.backends import base, command
from llamacpp_tuner.cli import main
from llamacpp_tuner.profiles import load_profiles, write_profiles
from llamacpp_tuner.tui import LctApp, profile


@pytest.fixture
def port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("worker", [False, True])
def test_command_profile_lifecycle(monkeypatch, tmp_path, port, worker):
    monkeypatch.setenv("LCT_PROFILES", str(tmp_path / "profiles.toml"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "llamacpp_tuner.py").write_text("raise RuntimeError('shadowed lct')")
    script = tmp_path / "custom engine.py"
    script.write_text("""
import signal, socket, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
print("main: server is listening on http://example.invalid", flush=True)
with socket.create_server((sys.argv[1], int(sys.argv[2]))):
    try:
        time.sleep(30)
    except KeyboardInterrupt:
        time.sleep(0.1)
        print("Clean shutdown")
""")
    runner = CliRunner()
    args = [
        "save",
        "demo",
        sys.executable,
        "--backend",
        "command",
        "--port",
        str(port),
        "--no-keep-awake",
    ]
    extra = shlex.join([str(script), "{host}", "{port}"])
    if worker:
        launcher = tmp_path / "launcher.py"
        launcher.write_text("""
import signal, subprocess, sys
signal.signal(signal.SIGINT, lambda *_: None)
subprocess.run([sys.executable, *sys.argv[1:]], check=True)
""")
        extra = f"{shlex.quote(str(launcher))} {extra}"
    result = runner.invoke(main, [*args, "-e", extra])
    assert result.exit_code == 0, result.output
    try:
        result = runner.invoke(main, ["up", "--timeout", "10", "demo"])
        assert result.exit_code == 0, result.output
        assert f"demo: http://127.0.0.1:{port}" in result.output
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
    finally:
        result = runner.invoke(main, ["down", "demo"])
    assert result.exit_code == 0, result.output
    assert "demo: stopped" in result.output and not servers.running()
    assert "Clean shutdown" in servers.log_path("demo").read_text()


def test_command_keeps_quoted_arguments_and_env(port):
    args = [
        "serve",
        "engine",
        "--backend",
        "command",
        "--host",
        "localhost",
        "--port",
        str(port),
        "--env",
        "A=B=C",
    ]
    with patch.object(command, "run_process") as run:
        result = CliRunner().invoke(
            main,
            [*args, "-e", 'serve "two words" --listen={host}:{port} "$HOME" "{other}"'],
        )
    assert result.exit_code == 0, result.output
    assert run.call_args.args[0] == [
        "engine",
        "serve",
        "two words",
        f"--listen=127.0.0.1:{port}",
        "$HOME",
        "{other}",
    ]
    assert run.call_args.kwargs["env"] == {"A": "B=C"}


def test_command_ignores_other_ready_lines():
    ready = servers.Readiness()
    assert ready.feed(command.STARTING + "\n") == ""
    assert ready.feed("main: server is listening on http://localhost:1") == ""
    assert ready.feed(command.READY + "http://localhost:2\n") == "http://localhost:2"
    assert not servers.address('{"serving": ')
    assert not servers.address('{"serving": 42}')


def test_command_rejects_occupied_port():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        result = CliRunner().invoke(
            main, ["serve", "engine", "--backend", "command", "--port", str(port)]
        )
    assert result.exit_code == 1
    assert "Cannot bind" in result.output and str(port) in result.output


def test_command_rejects_a_listener_that_wins_the_startup_race(port):
    connect = socket.create_connection
    with socket.socket() as other:

        def steal_port(address, timeout):
            other.bind(address)
            other.listen()
            return connect(address, timeout=timeout)

        with patch.object(socket, "create_connection", steal_port):
            result = CliRunner().invoke(
                main,
                [
                    "serve",
                    sys.executable,
                    "--backend",
                    "command",
                    "--port",
                    str(port),
                    "-e",
                    "-c 'import time; time.sleep(2)'",
                ],
            )
    assert result.exit_code == 1, result.output
    assert "another process" in result.output and str(port) in result.output
    assert command.READY not in result.output


def test_listener_access_denied_fails_with_a_useful_error():
    with (
        patch.object(
            psutil.Process, "net_connections", side_effect=psutil.AccessDenied
        ),
        pytest.raises(RuntimeError, match="Cannot verify the listener"),
    ):
        command._check_listener(psutil.Process().pid, "127.0.0.1", 9999)


def test_server_can_receive_sigint_even_when_background_shell_ignores_it():
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        base.run_process(
            [
                sys.executable,
                "-c",
                "import signal; assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN",
            ]
        )
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)


def test_startup_failure_stops_the_child():
    fail = Mock(side_effect=RuntimeError("failed check"))
    with pytest.raises(RuntimeError, match="failed check"):
        base.run_process(
            [sys.executable, "-c", "import time; time.sleep(2)"], on_start=fail
        )
    assert fail.call_args.args[0].returncode < 0


@pytest.mark.parametrize(
    ("args", "hint"),
    [
        (["setup"], "Install"),
        (["serve", "engine"], "--port"),
        (["serve", "engine", "--ctx", "4000", "--port", "80"], "--extra-args"),
        (["serve", "engine", "--host", "remote", "--port", "80"], "--host"),
    ],
)
def test_command_usage_errors(args, hint):
    result = CliRunner().invoke(main, [*args, "--backend", "command"])
    assert result.exit_code == 2
    assert hint in result.output


def test_edit_and_copy_command_preserves_arguments(tmp_path):
    args = [
        sys.executable,
        "--backend",
        "command",
        "--port",
        "8081",
        "--env",
        "A=B",
        "-e",
        "serve {port}",
    ]
    assert not profile(shlex.join(args))["missing"]
    args[0] = str(tmp_path / "missing executable")
    write_profiles({"demo": shlex.join(args)})

    async def run() -> None:
        app = LctApp()
        async with app.run_test() as pilot:
            assert app.profiles["demo"]["missing"]
            await pilot.press("tab")
            settings = app.query_one("#settings", OptionList)
            assert [option.id for option in settings.options] == [
                "name",
                "model",
                "host",
                "port",
                "extra",
            ]
            assert app.save_setting("model", sys.executable)
            assert not app.profiles["demo"]["missing"]
            await pilot.press("n")
            assert app.edit_target == "name"
            assert app.editing == "profile-1"

    asyncio.run(run())
    args[0] = sys.executable
    profiles = load_profiles()
    assert shlex.split(profiles["demo"]) == [*args[:-2], "--extra-args", args[-1]]
    assert profiles["demo"] == profiles["profile-1"]


def test_unexpected_signal_is_a_failed_server(tmp_path, port):
    script = tmp_path / "fail.py"
    script.write_text("import os, signal\nos.kill(os.getpid(), signal.SIGUSR1)\n")
    result = CliRunner().invoke(
        main,
        [
            "serve",
            sys.executable,
            "--backend",
            "command",
            "--port",
            str(port),
            "-e",
            shlex.quote(str(script)),
        ],
    )
    assert result.exit_code == 1
    assert "signal" in result.output
