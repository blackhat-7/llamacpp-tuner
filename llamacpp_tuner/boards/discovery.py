"""Read-only Hub discovery. Nothing from this feed can become an install or a grade."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from httpx import TransportError
from huggingface_hub import HfApi, ModelInfo
from huggingface_hub.errors import HfHubHTTPError

from ..downloader import _complete_artifact, _shard_info

_SIDECAR = re.compile(
    r"(?:^|[/_.-])(?:mmproj|projector|adapter|lora|mtp|dflash[0-9]*|dfly|dspark|engram|imatrix|draft|tokenizer|vocab)(?:$|[/_.-])",
    re.I,
)
_REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", re.ASCII)
_TASKS = {None, "text-generation", "image-text-to-text", "any-to-any"}


def _weight(path: str) -> bool:
    return (
        path.lower().endswith(".gguf")
        and path.isprintable()
        and not path.startswith("/")
        and ".." not in path
        and len(path) <= 512
        and not _SIDECAR.search(path)
    )


def _files(info: ModelInfo) -> dict[str, tuple[int, tuple[str, ...]]]:
    """Keep only full LFS weight files, summing the bytes across all shards."""
    parts = {
        f.rfilename: (f.size, f.lfs.sha256)
        for f in info.siblings or []
        if _weight(f.rfilename)
        and f.size
        and f.size > 0
        and f.lfs
        and re.fullmatch("[0-9a-f]{64}", f.lfs.sha256)
    }
    files = {}
    for name in parts:
        shard = _shard_info(name)
        if shard and (shard[2] != 1 or shard[3] > len(parts)):
            continue
        try:
            paths = _complete_artifact(list(parts), name)
        except ValueError:
            continue
        files[name] = (
            sum(parts[path][0] for path in paths),
            tuple(parts[path][1] for path in paths),
        )
    return files


def _timestamp(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat(timespec="seconds") if value else None


def _inspect(api: HfApi, repo: str, pin: str | None) -> dict | None:
    info = api.model_info(repo, files_metadata=True, timeout=15)
    if info.private or info.disabled or info.pipeline_tag not in _TASKS:
        return None
    if info.id != repo or not re.fullmatch("[0-9a-f]{40}", info.sha or ""):
        raise ValueError("Unexpected Hub identity")
    if info.sha == pin:
        return None
    if info.siblings is None:
        raise ValueError("Missing Hub files")
    current = _files(info)
    old = {}
    if pin:
        previous = api.model_info(repo, revision=pin, files_metadata=True, timeout=15)
        if previous.id != repo or previous.sha != pin or previous.siblings is None:
            raise ValueError("Unexpected Hub revision")
        old = _files(previous)
    # Comparing the whole old tree avoids advertising old, unlisted quantizations
    # whenever the publisher updates a README.
    changed = sorted(
        (name for name in current if current[name] != old.get(name)),
        key=lambda n: (
            not re.search("Q4", n, re.I),
            not re.search("Q3", n, re.I),
            current[n][0],
            n,
        ),
    )
    removed = sorted(old.keys() - {f.rfilename for f in info.siblings})
    if not changed and not removed:
        return None
    return {
        "repo": repo,
        "publisher": repo.split("/")[0],
        "kind": "updated" if pin else "new",
        "revision": info.sha,
        "source": f"https://huggingface.co/{repo}/tree/{info.sha}",
        "created_at": _timestamp(info.created_at),
        "updated_at": _timestamp(info.last_modified),
        "files": changed,
        "sizes": [current[n][0] for n in changed],
        "removed": removed,
    }


def refresh(path: Path, catalog: dict) -> dict:
    """Inspect reviewed repositories and a bounded sample of each publisher's GGUFs."""
    api = HfApi(endpoint="https://huggingface.co", token=False)
    pins = {row["repo"]: row["revision"] for row in catalog["recipes"]}
    repos = set(pins)
    errors = []
    for owner in sorted({repo.split("/")[0] for repo in pins}):
        for sort in ("created_at", "trending_score"):
            try:
                for model in api.list_models(
                    author=owner, filter="gguf", sort=sort, limit=8, full=True
                ):
                    if (
                        model.id.startswith(owner + "/")
                        and _REPO.fullmatch(model.id)
                        and not model.private
                        and not model.disabled
                        and model.pipeline_tag in _TASKS
                        and any(_weight(f.rfilename) for f in model.siblings or [])
                    ):
                        repos.add(model.id)
            except (HfHubHTTPError, TransportError, ValueError):
                errors.append(f"Could not list {owner} by {sort}.")
    items = []
    checked = 0
    for repo in sorted(repos):
        try:
            item = _inspect(api, repo, pins.get(repo))
        except (HfHubHTTPError, TransportError, ValueError):
            errors.append(f"Could not check {repo}.")
            continue
        if item:
            items.append(item)
        checked += 1
    if not checked:
        raise RuntimeError(
            "No Hub repositories could be checked. Previous report retained."
        )
    items.sort(key=lambda r: r["updated_at"] or "", reverse=True)
    report = {
        "checked_at": _timestamp(datetime.now(UTC)),
        "items": items,
        "errors": errors,
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "discovery.json"
        staged.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
        staged.replace(path)
    return report


def read(path: Path) -> dict:
    """Return a local report without initiating network traffic."""
    if not path.exists():
        return {"checked_at": None, "items": [], "errors": []}
    return json.loads(path.read_text(encoding="utf8"))
