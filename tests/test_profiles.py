"""Tests for profiles: ${LCT_HOME} in the file, the cache dir in memory."""

import json
import shlex
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from llamacpp_tuner.cli import main
from llamacpp_tuner.profiles import (
    ProfileError,
    load_profiles,
    load_stacks,
    write_profiles,
)

# conftest sets LCT_HOME to tmp_path, so profiles live in tmp_path/aliases.toml.


def test_reading_expands_lct_home(tmp_path):
    (tmp_path / "aliases.toml").write_text(
        '"a" = "${LCT_HOME}/models/m.gguf --ctx 8"\n\n[stacks]\n"s" = ["a"]\n'
    )

    assert load_profiles() == {"a": f"{tmp_path}/models/m.gguf --ctx 8"}
    assert load_stacks() == {"s": ["a"]}


def test_writing_collapses_paths_under_the_cache_dir(tmp_path):
    write_profiles(
        {
            "draft": f"{tmp_path}/models/t.gguf --extra-args "
            f"'-ngl 99 -md {tmp_path}/models/x.gguf'",
            "video": f"{tmp_path} --backend comfyui",
            "other": f"{tmp_path}2/models/m.gguf",
        }
    )

    assert (tmp_path / "aliases.toml").read_text() == (
        '"draft" = "${LCT_HOME}/models/t.gguf --extra-args '
        "'-ngl 99 -md ${LCT_HOME}/models/x.gguf'\"\n"
        '"video" = "${LCT_HOME} --backend comfyui"\n'
        f'"other" = "{tmp_path}2/models/m.gguf"\n'
    )


def test_a_round_trip_keeps_the_file_unchanged(tmp_path):
    text = (
        '"a" = "${LCT_HOME}/models/m.gguf --extra-args \'-md ${LCT_HOME}/d.gguf\'"\n'
        '"b" = "/elsewhere/m.gguf"\n'
        "\n[stacks]\n"
        '"both" = ["a", "b"]\n'
    )
    (tmp_path / "aliases.toml").write_text(text)

    write_profiles(load_profiles())

    assert (tmp_path / "aliases.toml").read_text() == text


def test_serve_gets_the_expanded_arguments(tmp_path):
    (tmp_path / "aliases.toml").write_text(
        '"draft" = "${LCT_HOME}/models/t.gguf --extra-args \'-md ${LCT_HOME}/x.gguf\'"\n'
    )
    with (
        patch(
            "llamacpp_tuner.backends.llama.resolve_model",
            side_effect=lambda model, **_: Path(model),
        ),
        patch("llamacpp_tuner.backends.llama.run_server") as run_server,
    ):
        result = CliRunner().invoke(main, ["serve", "draft"])

    assert result.exit_code == 0, result.output
    assert run_server.call_args.args[0] == [
        "-m",
        f"{tmp_path}/models/t.gguf",
        "-md",
        f"{tmp_path}/x.gguf",
    ]


def test_writing_leaves_paths_that_only_end_like_the_cache_dir(tmp_path):
    write_profiles(
        {
            "mounted": f"/mnt{tmp_path}/m.gguf --env LIBS={tmp_path}/lib:/opt/lib",
        }
    )

    assert (tmp_path / "aliases.toml").read_text() == (
        f'"mounted" = "/mnt{tmp_path}/m.gguf --env LIBS=${{LCT_HOME}}/lib:/opt/lib"\n'
    )


def test_a_cache_dir_that_needs_quoting_is_refused_for_lct_home(tmp_path, monkeypatch):
    home = tmp_path / "with space"
    home.mkdir()
    monkeypatch.setenv("LCT_HOME", str(home))
    (home / "aliases.toml").write_text('"a" = "${LCT_HOME}/m.gguf"\n')

    with pytest.raises(ProfileError, match="Set LCT_HOME"):
        load_profiles()
    # Such a path is never written back as ${LCT_HOME}, so it stays readable.
    write_profiles({"b": f"'{home}/m.gguf'"})
    assert "${LCT_HOME}" not in (home / "aliases.toml").read_text()
    result = CliRunner().invoke(main, ["save", "new", "${LCT_HOME}/m.gguf"])
    assert result.exit_code != 0
    assert load_profiles() == {"b": f"'{home}/m.gguf'"}


def test_save_keeps_control_characters_readable():
    args = ["model.gguf", "--env", "X=a\x7fb"]
    result = CliRunner().invoke(main, ["save", "chat", *args])
    assert result.exit_code == 0
    assert shlex.split(load_profiles()["chat"]) == args


def test_save_uses_private_file_and_preserves_stack_and_quoted_args(
    monkeypatch, tmp_path
):
    path = tmp_path / "my settings" / "profiles.toml"
    monkeypatch.setenv("LCT_PROFILES", str(path))
    model = tmp_path / "models" / "two words.gguf"
    runner = CliRunner()
    args = [str(model), "--env", "TOKEN=private value", "-e", '--alias "two words"']
    result = runner.invoke(main, ["save", "chat", *args])
    assert result.exit_code == 0, result.output
    assert path.stat().st_mode & 0o077 == 0
    assert shlex.split(load_profiles()["chat"]) == args
    path.write_text(path.read_text() + '[stacks]\nlocal = ["chat"]\n')
    result = runner.invoke(main, ["profiles", "--json"])
    assert json.loads(result.output) == {
        "path": str(path),
        "profiles": ["chat"],
        "stacks": {"local": ["chat"]},
    }
    assert "private value" not in runner.invoke(main, ["profiles"]).output
    assert runner.invoke(main, ["save", "chat", "other"]).exit_code != 0
    assert shlex.split(load_profiles()["chat"]) == args
    result = runner.invoke(main, ["save", "--force", "chat", "other.gguf"])
    assert result.exit_code == 0, result.output
    assert load_stacks() == {"local": ["chat"]}
    assert load_profiles() == {"chat": "other.gguf"}


@pytest.mark.parametrize(
    "args",
    [
        ["../other", "model"],
        ["stacks", "model"],
        ["chat", "", "--backend", "command", "--port", "8000"],
        ["chat", "model", "--quant", ""],
        ["chat", "model", "--file", ""],
        ["chat", "model", "--host", ""],
        ["chat", "model", "--ctx", "0"],
        ["chat", "model", "--env", "=broken"],
        ["chat", "program", "--backend", "command"],
        ["chat", "model", "--file", "x.gguf", "-q", "Q6"],
        ["chat", "model", "-e", "'oops"],
        ["chat", "model", "--help"],
    ],
)
def test_invalid_save_keeps_existing_file(tmp_path, args):
    write_profiles({"chat": "old.gguf"})
    path = tmp_path / "aliases.toml"
    before = path.read_bytes()
    result = CliRunner().invoke(main, ["save", "--force", *args])
    assert result.exit_code != 0 and "Error:" in result.output
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "bad",
    [
        "stacks = 1",
        'bad = "a --unknown"',
        'bad = "a \'oops"',
        '"../bad" = "b"',
        '[stacks]\na = ["a"]',
        "[stacks]\ns = []",
        '[stacks]\ns = ["missing"]',
        '[stacks]\ns = ["a", "a"]',
    ],
)
def test_malformed_stack_fails_before_start(tmp_path, bad):
    path = tmp_path / "aliases.toml"
    path.write_text('a = "one.gguf"\n' + bad + "\n")
    with patch("llamacpp_tuner.servers.start") as start:
        names = ["a", "bad"] if bad.startswith("bad") else ["a"]
        result = CliRunner().invoke(main, ["up", *names])
        assert result.exit_code != 0 and "Error:" in result.output
        start.assert_not_called()


def test_reference_profiles_are_valid_and_local(monkeypatch):
    from llamacpp_tuner.cli import parse_profile

    path = Path(__file__).parents[1] / "examples" / "7900-xtx.toml"
    monkeypatch.setenv("LCT_PROFILES", str(path))
    profiles = load_profiles()
    assert profiles and load_stacks()
    for name, args in profiles.items():
        assert parse_profile(args, name)["host"] in (None, "127.0.0.1")


def test_failed_save_does_not_truncate_file():
    write_profiles({"original": "model.gguf"})
    with (
        patch("pathlib.Path.replace", side_effect=PermissionError("read only")),
        pytest.raises(ProfileError, match="read only"),
    ):
        write_profiles({"new": "other.gguf"})
    assert load_profiles() == {"original": "model.gguf"}


def test_concurrent_edits_keep_every_profile():
    from concurrent.futures import ThreadPoolExecutor

    from llamacpp_tuner.profiles import edit_profiles

    def add(name):
        with edit_profiles() as profiles:
            profiles[name] = "model.gguf"

    names = [f"agent-{i}" for i in range(16)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(add, names))
    assert set(load_profiles()) == set(names)
