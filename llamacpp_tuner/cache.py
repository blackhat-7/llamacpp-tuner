"""Writable paths managed by lct."""

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent


def get_checkout_dir() -> Path | None:
    """The lct repository this code runs from; None for an installed lct."""
    return _PROJECT_ROOT if (_PROJECT_ROOT / "pyproject.toml").is_file() else None


def get_cache_dir() -> Path:
    if home := os.environ.get("LCT_HOME"):
        return Path(home).expanduser().absolute()
    if checkout := get_checkout_dir():
        return checkout / "tmp"
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "lct"


def get_profiles_path() -> Path:
    """Each checkout owns its profiles even when it shares a model cache."""
    if path := os.environ.get("LCT_PROFILES"):
        return Path(path).expanduser().absolute()
    if checkout := get_checkout_dir():
        return checkout / "profiles.toml"
    return get_cache_dir() / "aliases.toml"


def get_models_dir() -> Path:
    path = get_cache_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_llama_dir() -> Path:
    path = get_cache_dir() / "llama.cpp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_servers_dir() -> Path:
    """Per-profile pid and log files of servers started with `lct up` or the TUI."""
    path = get_cache_dir() / "servers"
    path.mkdir(parents=True, exist_ok=True)
    return path


def board_database() -> Path | str:
    """One database shared by the collector and read API."""
    if dsn := os.environ.get("LCT_BOARD_DATABASE"):
        return dsn
    return get_cache_dir() / "board.sqlite3"


def board_revision(repo: str, revision: str) -> Path:
    """Keep pinned board artifacts away from ordinary, unversioned Hub downloads."""
    return get_cache_dir() / "models" / ".board" / repo / revision


def board_discovery() -> Path:
    return get_cache_dir() / "boards" / "discovery.json"


def board_quant_tests() -> Path:
    return get_cache_dir() / "boards" / "quant-tests.json"
