"""Discover and download GGUF files from Hugging Face."""

import os
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote

# Models are tens of GB, so use every connection and core hf_xet can, unless the user chose otherwise;
# it changes nothing on a line that one default download already fills.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import (  # noqa: E402  (hf_xet reads the variable above when it starts)
    HfApi,
    ModelCard,
    ModelInfo,
    hf_hub_download,
    list_repo_files,
    snapshot_download,
)
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

from llamacpp_tuner.cache import get_models_dir

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _repository_dir(repo_id: str) -> Path:
    parts = repo_id.split("/")
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Invalid Hugging Face repository ID: {repo_id}")
    return get_models_dir() / quote(repo_id, safe="")


def _repo_files(repo_id: str) -> list[str]:
    return list_repo_files(repo_id)


def _ggufs(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.[gG][gG][uU][fF]") if path.is_file())


def _local_repo_files(repo_id: str) -> list[str]:
    repo_dir = _repository_dir(repo_id)
    if not repo_dir.exists():
        return []
    return [path.relative_to(repo_dir).as_posix() for path in _ggufs(repo_dir)]


def _shard_info(filename: str) -> tuple[str, str, int, int] | None:
    path = PurePosixPath(filename)
    match = _SHARD_RE.match(path.name)
    if not match:
        return None
    prefix, index, total = match.groups()
    return path.parent.as_posix(), prefix, int(index), int(total)


def _without_shard(filename: str) -> str:
    name = PurePosixPath(filename).name
    match = _SHARD_RE.match(name)
    return match.group(1) if match else PurePosixPath(name).stem


def _matches_quant(filename: str, quant: str) -> bool:
    stem = _without_shard(filename).lower()
    quant = quant.lower()
    return stem == quant or stem.endswith((f"-{quant}", f"_{quant}", f".{quant}"))


def _artifact_key(filename: str) -> tuple[str, ...]:
    if shard := _shard_info(filename):
        parent, prefix, _, total = shard
        return "sharded", parent, prefix, str(total)
    return "single", filename


def _complete_artifact(files: list[str], selected: str) -> list[str]:
    shard = _shard_info(selected)
    if not shard:
        return [selected]

    parent, prefix, _, total = shard
    shards = sorted(
        (info[2], filename)
        for filename in files
        if (info := _shard_info(filename))
        and info[0] == parent
        and info[1] == prefix
        and info[3] == total
    )
    if [index for index, _ in shards] != list(range(1, total + 1)):
        raise ValueError(f"Incomplete GGUF shard set for {selected}")
    return [filename for _, filename in shards]


def _select_model(
    files: list[str], quant: str | None = None, filename: str | None = None
) -> list[str]:
    models = [
        item
        for item in files
        if item.lower().endswith(".gguf")
        and "mmproj" not in PurePosixPath(item).name.lower()
    ]

    if filename:
        if filename not in models:
            return []
        return _complete_artifact(models, filename)
    if not quant:
        return []

    matches = [item for item in models if _matches_quant(item, quant)]
    artifacts = {_artifact_key(item): item for item in matches}
    if len(artifacts) > 1:
        choices = "\n  - ".join(sorted(artifacts.values()))
        raise ValueError(
            f"Multiple {quant} artifacts found. Choose one with --file:\n  - {choices}"
        )
    if not artifacts:
        return []
    return _complete_artifact(models, next(iter(artifacts.values())))


def _select_projector(files: list[str], filename: str | None = None) -> str | None:
    projectors = [
        item
        for item in files
        if item.lower().endswith(".gguf")
        and "mmproj" in PurePosixPath(item).name.lower()
    ]
    if filename:
        return filename if filename in projectors else None
    if len(projectors) <= 1:
        return projectors[0] if projectors else None

    choices = "\n  - ".join(sorted(projectors))
    raise ValueError(
        f"Multiple projectors found. Choose one with --mmproj-file:\n  - {choices}"
    )


def find_gguf_files(
    repo_id: str, quant: str | None = None, filename: str | None = None
) -> list[str]:
    """Return one exact artifact or its complete shard set."""
    return _select_model(_repo_files(repo_id), quant=quant, filename=filename)


def search_repos(query: str, limit: int = 30) -> list[ModelInfo]:
    """Return GGUF repositories matching a query, most downloaded first."""
    api = HfApi()
    return list(
        api.list_models(search=query, filter="gguf", sort="downloads", limit=limit)
    )


def repo_details(repo_id: str) -> tuple[ModelInfo, str]:
    """Return repository metadata with file sizes, and the model card that
    describes the model: the base model's card when there is one, since
    quantizer cards mostly describe quantization."""
    info = HfApi().model_info(repo_id, files_metadata=True)
    base = (info.card_data or {}).get("base_model")
    bases = [base] if isinstance(base, str) else base or []
    for source in [*bases[:1], repo_id]:
        try:
            return info, ModelCard.load(source).text
        except (EntryNotFoundError, HfHubHTTPError):
            continue
    return info, ""


def model_files(info: ModelInfo) -> list[tuple[str, int]]:
    """Return each model GGUF artifact with its size in bytes, smallest first.

    A split model appears once, under its first shard, with the total size.
    """
    artifacts: dict[tuple[str, ...], list[tuple[str, int]]] = {}
    for item in info.siblings or []:
        name = item.rfilename
        if name.lower().endswith(".gguf") and "mmproj" not in name.lower():
            artifacts.setdefault(_artifact_key(name), []).append((name, item.size or 0))
    found = [
        (min(files)[0], sum(size for _, size in files)) for files in artifacts.values()
    ]
    return sorted(found, key=lambda item: item[1])


def find_mmproj_file(repo_id: str, filename: str | None = None) -> str | None:
    return _select_projector(_repo_files(repo_id), filename=filename)


def _download(repo_id: str, filename: str, force: bool) -> Path:
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=_repository_dir(repo_id),
            force_download=force,
        )
    )


def download_model(
    repo_id: str,
    quant: str | None = None,
    filename: str | None = None,
    force: bool = False,
) -> Path | None:
    files = find_gguf_files(repo_id, quant=quant, filename=filename)
    paths = [_download(repo_id, item, force) for item in files]
    return paths[0] if paths else None


def download_mmproj(
    repo_id: str, filename: str | None = None, force: bool = False
) -> Path | None:
    selected = find_mmproj_file(repo_id, filename=filename)
    return _download(repo_id, selected, force) if selected else None


def get_model_path(
    repo_id: str, quant: str | None = None, filename: str | None = None
) -> Path | None:
    repo_dir = _repository_dir(repo_id)
    files = _select_model(_local_repo_files(repo_id), quant=quant, filename=filename)
    paths = [repo_dir / item for item in files]
    return paths[0] if paths and all(path.is_file() for path in paths) else None


def get_mmproj_path(repo_id: str, filename: str | None = None) -> Path | None:
    selected = _select_projector(_local_repo_files(repo_id), filename=filename)
    if not selected:
        return None
    path = _repository_dir(repo_id) / selected
    return path if path.is_file() else None


def resolve_model(
    model: str, quant: str | None = None, filename: str | None = None
) -> Path:
    """Resolve a local path, downloaded filename, or repository ID offline."""
    supplied = Path(model).expanduser()
    if quant or filename:
        if path := get_model_path(model, quant=quant, filename=filename):
            return path
    elif supplied.is_file():
        return supplied
    elif model.lower().endswith(".gguf") and supplied.parent == Path("."):
        matches = [path for path in list_downloaded_models() if path.name == model]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            choices = "\n  - ".join(str(path) for path in matches)
            raise ValueError(f"Multiple local files match {model}:\n  - {choices}")
    elif not model.lower().endswith(".gguf"):
        raise ValueError("Repository models require --quant or --file.")

    selector = filename or quant or model
    raise FileNotFoundError(
        f"Model not found: {model} ({selector}). Download it with 'lct pull'."
    )


def download_repository(repo_id: str, force: bool = False) -> Path:
    """Download every file of a repository, for models that are not GGUF files."""
    return Path(
        snapshot_download(
            repo_id, local_dir=_repository_dir(repo_id), force_download=force
        )
    )


def resolve_repository(model: str) -> Path:
    """Resolve a local directory or a fully downloaded repository offline."""
    supplied = Path(model).expanduser()
    if supplied.is_dir():
        return supplied
    path = _repository_dir(model)
    if (path / "config.json").is_file():
        return path
    raise FileNotFoundError(
        f"Model not found: {model}. Download it with 'lct pull {model} --all'."
    )


def list_downloaded_models() -> list[Path]:
    # is_file() follows links, so a link to a deleted shard is left out, not listed.
    return _ggufs(get_models_dir())
