"""Profiles: names for 'lct serve' arguments, and stacks of profiles started together.

Paths under the cache dir are stored as ${LCT_HOME}/..., so the file works on any
machine and in any checkout.
"""

import fcntl
import json
import os
import re
import shlex
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from llamacpp_tuner.cache import get_cache_dir, get_profiles_path

VARIABLE = "${LCT_HOME}"


class ProfileError(Exception):
    """The profiles file is invalid, or a name is not in it."""


def _plain_cache_dir() -> str | None:
    """The cache dir if it can stand unquoted in a profile's arguments."""
    cache = str(get_cache_dir())
    return cache if shlex.quote(cache) == cache else None


def _expand(text: str) -> str:
    if VARIABLE not in text:
        return text
    if not (cache := _plain_cache_dir()):
        raise ProfileError(
            f"{VARIABLE} in {get_profiles_path()} needs a cache dir without spaces "
            f"or quotes, not {get_cache_dir()}. Set LCT_HOME to such a path."
        )
    return text.replace(VARIABLE, cache)


def _collapse(text: str) -> str:
    if not (cache := _plain_cache_dir()):
        return text
    # Whole paths only: starting a value or after a space, quote, '=' or ':'
    # (--opt=PATH, VAR=PATH, PATH:PATH), and ending at a path boundary.
    pattern = r"(?<![^\s'\"=:])" + re.escape(cache) + r"(?=[/'\"\s:]|$)"
    return re.sub(pattern, VARIABLE, text)


def validate_name(name: str) -> None:
    """Names double as filenames, CLI arguments and TUI selection IDs."""
    if (
        not name.strip()
        or not name.isprintable()
        or name in {".", "..", "stacks"}
        or name.startswith(("-", "stack:"))
        or "/" in name
        or "\\" in name
    ):
        raise ProfileError(f"Invalid profile or stack name: {name!r}")


def _validate(profiles: dict, stacks: dict) -> None:
    if not isinstance(stacks, dict):
        raise ProfileError("Use a [stacks] table for groups of profiles.")
    for name, value in profiles.items():
        validate_name(name)
        if not isinstance(value, str) or not value.strip():
            raise ProfileError(f"Profile '{name}' needs a string of serve arguments.")
    for name, members in stacks.items():
        validate_name(name)
        if name in profiles:
            raise ProfileError(f"'{name}' names both a stack and a profile.")
        if not isinstance(members, list) or not members:
            raise ProfileError(
                f"Stack '{name}' needs a nonempty list of profile names."
            )
        for member in members:
            if not isinstance(member, str) or member not in profiles:
                raise ProfileError(f"Unknown profile or stack: {member} (in '{name}')")
        if len(set(members)) != len(members):
            raise ProfileError(f"Stack '{name}' lists the same profile more than once.")


def _read() -> tuple[dict[str, str], dict[str, list[str]]]:
    path = get_profiles_path()
    try:
        with path.open("rb") as file:
            profiles = tomllib.load(file)
        stacks = profiles.pop("stacks", {})
        _validate(profiles, stacks)
        return profiles, stacks
    except FileNotFoundError:
        return {}, {}
    except (OSError, ValueError, ProfileError) as error:
        raise ProfileError(f"Invalid {path}: {error}") from error


def load_config() -> tuple[dict[str, str], dict[str, list[str]]]:
    """Load both sections from the same version of the file."""
    profiles, stacks = _read()
    return {name: _expand(value) for name, value in profiles.items()}, stacks


def load_profiles() -> dict[str, str]:
    return load_config()[0]


def load_stacks() -> dict[str, list[str]]:
    return _read()[1]


@contextmanager
def edit_profiles() -> Iterator[dict[str, str]]:
    """Serialize read-modify-write across concurrent CLI and TUI sessions."""
    try:
        directory = get_profiles_path().resolve().parent
        directory.mkdir(parents=True, exist_ok=True)
        # The file itself is replaced on save. Its directory stays in place.
        fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            original = load_profiles()
            profiles = original.copy()
            yield profiles
            if profiles != original:
                write_profiles(profiles)
        finally:
            os.close(fd)
    except OSError as error:
        raise ProfileError(f"Cannot edit {get_profiles_path()}: {error}") from error


def _toml(value: str | list[str]) -> str:
    # TOML forbids a literal DEL even though JSON permits it.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", r"\u007f")


def write_profiles(profiles: dict[str, str]) -> None:
    """Replace every profile, keeping stacks. Rewriting drops comments."""
    stacks = load_stacks()
    _validate(profiles, stacks)
    lines = [
        f"{_toml(key)} = {_toml(_collapse(_expand(value)))}\n"
        for key, value in profiles.items()
    ]
    if stacks:
        lines.append("\n[stacks]\n")
        lines += [
            f"{_toml(key)} = {_toml(members)}\n" for key, members in stacks.items()
        ]
    try:
        path = get_profiles_path().resolve()
        path.parent.mkdir(exist_ok=True, parents=True)
        # Readers, including detached servers, must never see a partial file.
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "profiles.toml"
            staged.touch(mode=0o600)
            staged.write_text("".join(lines), encoding="utf-8")
            staged.replace(path)
    except OSError as error:
        raise ProfileError(f"Cannot save {get_profiles_path()}: {error}") from error


def expand_names(names: tuple[str, ...]) -> dict[str, str]:
    """Select profiles by name or stack, in order, without repeats."""
    profiles, stacks = load_config()
    found = {}
    for name in names:
        for profile in stacks.get(name, [name]):
            if profile not in profiles:
                raise ProfileError(f"Unknown profile or stack: {profile}")
            found[profile] = profiles[profile]
    return found
