"""Install pinned Hub files from the bundled, reviewed catalog only."""

import hashlib
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from ..cache import board_revision
from ..profiles import edit_profiles, load_config, validate_name
from ..serve import parse_profile


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(
                f"SHA-256 mismatch for {path}. Check the file before retrying."
            )


def _fetch(repo: str, revision: str, filename: str, digest: str) -> Path:
    from huggingface_hub import hf_hub_download

    root = board_revision(repo, revision)
    target = root / filename
    if target.exists():
        _verify(target, digest)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish only verified bytes. A concurrent install must never replace a file.
    with TemporaryDirectory(dir=root) as staging:
        hf_hub_download(
            repo_id=repo, revision=revision, filename=filename, local_dir=staging
        )
        downloaded = Path(staging) / filename
        _verify(downloaded, digest)
        try:
            target.hardlink_to(downloaded.resolve())
        except FileExistsError:
            _verify(target, digest)
    return target


def _profile(recipe: dict, name: str, context: int, agents: int) -> str:
    validate_name(name)
    if (
        recipe["engine"] != "llama.cpp"
        or recipe["placement"] != "auto"
        or recipe.get("kv") != "F16"
        or recipe.get("draft")
        or recipe.get("projector")
    ):
        raise click.UsageError(
            "Only portable llama.cpp text builds support --save. "
            "Omit --save to fetch the files and inspect examples/7900-xtx.toml."
        )
    if context > recipe["context"] or context * agents > 2**31 - 1:
        raise click.UsageError("Requested context exceeds the model or server limit.")
    profiles, stacks = load_config()
    if name in profiles or name in stacks:
        raise click.UsageError(f"{name!r} already exists. Choose a new profile name.")
    model = board_revision(recipe["repo"], recipe["revision"]) / recipe["files"][0]
    args = shlex.join(
        [
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--no-mmproj",
            "--ctx",
            str(context * agents),
            "--extra-args",
            f"-np {agents} -ctk f16 -ctv f16 --temp 1",
        ]
    )
    parse_profile(args, name)
    return args


@click.command()
@click.argument("recipe_id", metavar="ID")
@click.option("--snapshot", "snapshot_id", help="Require this exact board snapshot ID.")
@click.option("--save", metavar="NAME", help="Create a new portable llama.cpp profile.")
@click.option(
    "--context",
    default=8192,
    show_default=True,
    type=click.IntRange(1),
    help="Tokens per slot with --save.",
)
@click.option(
    "--agents",
    default=1,
    show_default=True,
    type=click.IntRange(1, 128),
    help="Slots with --save.",
)
@click.option("--yes", is_flag=True, help="Accept the preview without prompting.")
def install(
    recipe_id: str,
    snapshot_id: str | None,
    save: str | None,
    context: int,
    agents: int,
    yes: bool,
) -> None:
    """Preview and download exact files. Never start or install an engine."""
    from .client import snapshot

    catalog = snapshot()
    if snapshot_id is not None and catalog["snapshot"] != snapshot_id:
        raise click.UsageError(
            "Snapshot mismatch. Check the build in your local catalog before installing."
        )
    recipe = next((r for r in catalog["recipes"] if r["id"] == recipe_id), None)
    if recipe is None:
        raise click.UsageError("Unknown bundled recipe ID. See lct board --json.")
    args = _profile(recipe, save, context, agents) if save is not None else None
    files = [
        (recipe["repo"], recipe["revision"], filename, digest)
        for filename, digest in zip(recipe["files"], recipe["sha256"], strict=True)
    ]
    size = recipe["size_gib"]
    for key in ("draft", "projector"):
        if side := recipe.get(key):
            files.append((side["repo"], side["revision"], side["file"], side["sha256"]))
            size += side["bytes"] / 2**30

    click.echo(
        f"{recipe['model']} · {recipe['quant']} · {recipe['engine']} · {size:.2f} GiB"
    )
    for repo, commit, filename, _ in files:
        click.echo(f"  {repo}@{commit} / {filename}")
    if recipe.get("shared_ngram"):
        click.echo("  Link the shared n-gram table as the matching second shard.")
    if args:
        click.echo(f"New local profile {save!r}\n  lct serve {args}")
    else:
        click.echo("Files only. Check the engine requirements before launch.")
        if recipe["engine"] != "llama.cpp":
            click.echo("See examples/7900-xtx.toml for hardware-specific profiles.")
    if not yes:
        click.confirm("Proceed with this install?", abort=True)

    for repo, commit, filename, digest in files:
        try:
            path = _fetch(repo, commit, filename, digest)
            if recipe.get("shared_ngram") and filename == recipe["files"][1]:
                # llama.cpp discovers the n-gram table by its local shard name.
                first = recipe["files"][0]
                alias = board_revision(repo, commit) / first.replace(
                    "-00001-of-00002.gguf", "-00002-of-00002.gguf"
                )
                try:
                    alias.hardlink_to(path)
                except FileExistsError:
                    _verify(alias, digest)
        except Exception as error:
            raise click.ClickException(f"Cannot install {filename}. {error}") from error
        click.echo(f"Verified {path}")
    if save is not None and args:
        with edit_profiles() as profiles:
            if save in profiles:
                raise click.ClickException(
                    f"{save!r} already exists. Choose a new name."
                )
            profiles[save] = args
        click.echo(f"Saved. Start with {shlex.join(['lct', 'up', save])}")
