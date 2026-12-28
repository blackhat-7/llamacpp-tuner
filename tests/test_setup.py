"""Retry interrupted Python engine installs without downloading real packages."""

import subprocess
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from llamacpp_tuner.cli import main


@pytest.mark.parametrize("backend", ["jeeves", "comfyui"])
def test_setup_retries_after_dependency_failure(backend, tmp_path):
    root = tmp_path / backend
    (root / "src/.git").mkdir(parents=True)
    (root / "src/requirements.txt").write_text("example\n")
    python = root / "venv/bin/python"
    installs = 0

    def uv(command, **kwargs):
        nonlocal installs
        if command[1] == "venv":
            python.parent.mkdir(parents=True, exist_ok=True)
            python.touch()
        elif "-r" in command:
            installs += 1
            if installs == 1:
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout="")

    runner = CliRunner()
    args = ["setup", "--backend", backend]
    with (
        patch("shutil.which", return_value="uv"),
        patch("subprocess.run", side_effect=uv),
        patch("llamacpp_tuner.cli.setup_video") as video,
    ):
        assert runner.invoke(main, args).exit_code == 1
        video.assert_not_called()
        if backend == "comfyui":
            assert "not installed" in runner.invoke(main, ["video", "status"]).output
        attempt = runner.invoke(main, ["serve", str(tmp_path), "--backend", backend])
        assert attempt.exit_code == 1 and "lct setup" in attempt.output
        assert runner.invoke(main, args).exit_code == 0
        assert installs == 2
        assert runner.invoke(main, args).exit_code == 0
        assert installs == 2
