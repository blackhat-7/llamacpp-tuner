"""Pinned board artifacts, without network calls or real launch profiles."""

import hashlib
from pathlib import Path

import pytest
from click.testing import CliRunner

from llamacpp_tuner.boards import client, install
from llamacpp_tuner.cache import board_revision
from llamacpp_tuner.cli import main
from llamacpp_tuner.profiles import load_profiles, write_profiles
from llamacpp_tuner.serve import parse_profile


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


@pytest.fixture
def downloads(monkeypatch):
    files = ["quant/model-00001-of-00002.gguf", "quant/model-00002-of-00002.gguf"]
    recipe = {
        "id": "example",
        "model": "Example",
        "repo": "test/model",
        "revision": "a" * 40,
        "engine": "llama.cpp",
        "placement": "auto",
        "kv": "F16",
        "quant": "Q4_K_M",
        "files": files,
        "sha256": [digest(f) for f in files],
        "size_gib": 1,
        "context": 16384,
    }
    calls = []

    def download(*, repo_id, revision, filename, local_dir):
        calls.append((repo_id, revision, filename))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(filename)
        return str(path)

    monkeypatch.setattr(
        client, "snapshot", lambda: {"recipes": [recipe], "snapshot": "a" * 20}
    )
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    return recipe, calls


def test_decline_leaves_no_files_or_profile(downloads, tmp_path):
    recipe, calls = downloads
    r = CliRunner().invoke(install.install, ["example", "--save", "trial"], input="n\n")
    assert r.exit_code == 1
    assert recipe["revision"] in r.output and all(
        f in r.output for f in recipe["files"]
    )
    assert "lct serve" in r.output
    assert not calls and not list(tmp_path.iterdir())


def test_pinned_split_profile_and_verified_reuse(downloads, tmp_path, monkeypatch):
    recipe, calls = downloads
    monkeypatch.setenv("LCT_HOME", str(tmp_path / "a cache ' path"))
    write_profiles({"other": "keep"})
    r = CliRunner().invoke(
        main,
        [
            "board",
            "install",
            "example",
            "--snapshot",
            "a" * 20,
            "--save",
            "two words",
            "--context",
            "16384",
            "--agents",
            "2",
            "--yes",
        ],
    )
    assert r.exit_code == 0, r.output
    assert calls == [(recipe["repo"], recipe["revision"], f) for f in recipe["files"]]
    assert load_profiles()["other"] == "keep"
    args = parse_profile(load_profiles()["two words"])
    assert args["host"] == "127.0.0.1" and args["port"] == 8080
    assert args["ctx"] == 32768 and args["no_mmproj"]
    assert args["extra_args"] == "-np 2 -ctk f16 -ctv f16 --temp 1"
    assert "lct up 'two words'" in r.output
    root = board_revision(recipe["repo"], recipe["revision"])
    assert Path(args["model"]) == root / recipe["files"][0]
    assert all((root / f).read_text() == f for f in recipe["files"])
    again = CliRunner().invoke(install.install, ["example"], input="y\n")
    assert again.exit_code == 0 and len(calls) == 2


def test_bad_second_shard_cannot_publish_profile(downloads):
    recipe, _ = downloads
    recipe["sha256"][1] = "f" * 64
    r = CliRunner().invoke(install.install, ["example", "--save", "trial", "--yes"])
    assert r.exit_code == 1 and "SHA-256 mismatch" in r.output
    root = board_revision(recipe["repo"], recipe["revision"])
    assert not (root / recipe["files"][1]).exists() and not load_profiles()


def test_existing_bad_artifact_is_not_overwritten(downloads):
    recipe, calls = downloads
    target = board_revision(recipe["repo"], recipe["revision"]) / recipe["files"][0]
    target.parent.mkdir(parents=True)
    target.write_text("keep")
    r = CliRunner().invoke(install.install, ["example", "--yes"])
    assert r.exit_code == 1 and "SHA-256 mismatch" in r.output
    assert not calls and target.read_text() == "keep"


def test_specialized_engine_requires_manual_setup_and_verifies_side_files(downloads):
    recipe, calls = downloads
    recipe["engine"] = "Strata"
    for role in ("draft", "projector"):
        filename = role + ".gguf"
        recipe[role] = {
            "file": filename,
            "repo": "test/side",
            "revision": "b" * 40,
            "sha256": digest(filename),
            "bytes": 2**29,
        }
    runner = CliRunner()
    failed = runner.invoke(install.install, ["example", "--save", "trial", "--yes"])
    assert failed.exit_code == 2 and not calls
    r = runner.invoke(install.install, ["example", "--yes"])
    assert (
        r.exit_code == 0
        and "2.00 GiB" in r.output
        and "examples/7900-xtx.toml" in r.output
    )
    assert calls[-2:] == [
        ("test/side", "b" * 40, name) for name in ("draft.gguf", "projector.gguf")
    ]
    assert not load_profiles()
    recipe["projector"]["sha256"] = "f" * 64
    r = runner.invoke(install.install, ["example", "--yes"])
    assert r.exit_code == 1 and "SHA-256 mismatch" in r.output


@pytest.mark.parametrize(
    "args",
    [
        ["other"],
        ["example", "--snapshot", "c" * 20],
        ["example", "--save", "used"],
        ["example", "--save", "new", "--context", "16385"],
        ["example", "--agents", "0"],
    ],
)
def test_invalid_requests_stop_before_download(downloads, args):
    _, calls = downloads
    write_profiles({"used": "existing"})
    r = CliRunner().invoke(main, ["board", "install", *args, "--yes"])
    assert r.exit_code == 2 and not calls and load_profiles() == {"used": "existing"}


def test_concurrent_profile_creation_wins(downloads, monkeypatch):
    from huggingface_hub import hf_hub_download

    def raced_download(**kwargs):
        write_profiles({"trial": "concurrent"})
        return hf_hub_download(**kwargs)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", raced_download)
    r = CliRunner().invoke(install.install, ["example", "--save", "trial", "--yes"])
    assert r.exit_code == 1 and load_profiles() == {"trial": "concurrent"}


@pytest.mark.parametrize("conflict", [False, True])
def test_qwen4_shared_table_is_linked_as_verified_shard_two(downloads, conflict):
    recipe, calls = downloads
    remote = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
    root = board_revision(recipe["repo"], recipe["revision"])
    second = root / recipe["files"][1]
    recipe["shared_ngram"] = True
    recipe["files"][1] = remote
    recipe["sha256"][1] = digest(remote)
    if conflict:
        second.parent.mkdir(parents=True)
        second.write_text("unrelated")
    runner = CliRunner()
    result = runner.invoke(install.install, ["example", "--yes", "--save", "local"])
    assert calls[-1][-1] == remote
    if conflict:
        assert result.exit_code == 1 and "mismatch" in result.output
        assert second.read_text() == "unrelated" and "local" not in load_profiles()
    else:
        assert result.exit_code == 0
        assert second.samefile(root / remote)
        assert (
            Path(parse_profile(load_profiles()["local"])["model"])
            == root / recipe["files"][0]
        )
        assert runner.invoke(install.install, ["example", "--yes"]).exit_code == 0
        assert len(calls) == 2
