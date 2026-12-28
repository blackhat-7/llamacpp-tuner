"""Make and edit MiniMax H3 video clips with ComfyUI."""

import functools
import random
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import click

from llamacpp_tuner import servers
from llamacpp_tuner.backends.base import installed_python
from llamacpp_tuner.backends.comfyui import comfyui_dir, data_dir
from llamacpp_tuner.cache import get_profiles_path
from llamacpp_tuner.profiles import (
    ProfileError,
    edit_profiles,
    load_profiles,
    load_stacks,
)
from llamacpp_tuner.serve import parse_profile
from llamacpp_tuner.video import (
    ASPECTS,
    FILES,
    GUIDE_FRAMES,
    MAX_SECONDS,
    MIN_SECONDS,
    QUALITIES,
    STEPS,
    UPSCALE_SHORT_SIDE,
    cancel,
    canvas,
    download_files,
    frame_count,
    h3_graph,
    has_audio,
    join,
    missing_files,
    missing_for,
    model_path,
    output_dir,
    probe,
    stage,
    stage_tail,
    stage_video,
    submit,
    upscale_graph,
    wait,
)

VIDEO_PROFILE = "video"
# Free VRAM needed to start ComfyUI; its int8 model is 21 GB and partly offloads.
VIDEO_VRAM = 18 * 1024**3
INPUT_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
PROMPT_FILE = click.option(
    "--prompt-file",
    type=INPUT_FILE,
    help="Read the prompt from a file; easier for long, multi-line prompts",
)
QUALITY = click.option(
    "--quality",
    type=click.Choice(QUALITIES),
    default="standard",
    show_default=True,
    help="draft: ~480p, 4 steps, a quick preview; standard: 768p, 8 steps; "
    "high: standard, then upscaled to 1080p",
)
PHOTOS = click.option(
    "--photo",
    "photos",
    multiple=True,
    type=INPUT_FILE,
    help="Reference image of a person, object, place or style; repeat for up to 9. "
    "The prompt calls them <Picture 1>, <Picture 2>, … in this order",
)
AUDIOS = click.option(
    "--audio",
    "audios",
    multiple=True,
    type=INPUT_FILE,
    help="Reference audio, such as a voice or music to reuse; repeat for up to 3. "
    "The prompt calls them <Audio N> after any source video's sound",
)
SEED = click.option(
    "--seed", type=int, help="Seed; the same seed and inputs repeat a clip"
)
OUT = click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also save the result here; every result stays in the video library",
)


def check_video_profile(profiles: dict[str, str]) -> str | None:
    """Video jobs stage files under the managed ComfyUI data directory."""
    args = profiles.get(VIDEO_PROFILE)
    if args is None:
        if VIDEO_PROFILE in load_stacks():
            raise ProfileError("Rename the 'video' stack before setting up ComfyUI.")
        return None
    params = parse_profile(args, VIDEO_PROFILE)
    if (
        params["backend"] != "comfyui"
        or Path(params["model"]).expanduser().resolve() != data_dir().resolve()
    ):
        raise ProfileError(
            f"The 'video' profile must run {data_dir()} --backend comfyui. "
            f"Rename the existing profile in {get_profiles_path()} or choose another LCT_PROFILES file."
        )
    return args


def setup_video() -> None:
    """Add the default ComfyUI profile and download missing video models."""
    with edit_profiles() as profiles:
        if not check_video_profile(profiles):
            args = [str(data_dir()), "--backend", "comfyui", "--port", "8188"]
            profiles[VIDEO_PROFILE] = shlex.join(args)
            click.echo(f"Added profile '{VIDEO_PROFILE}' to {get_profiles_path()}")
    data_dir().mkdir(parents=True, exist_ok=True)
    if missing := missing_files():
        click.echo(f"Downloading {len(missing)} model files…")
        download_files(missing)
    click.echo("Ready: lct video make 'a description'")


def _prompt_text(prompt: str | None, prompt_file: Path | None) -> str:
    if bool(prompt) == bool(prompt_file):
        raise click.UsageError(
            "Give the prompt as text or with --prompt-file, not both."
        )
    text = prompt_file.read_text() if prompt_file else str(prompt)
    if not text.strip():
        raise click.UsageError("The prompt is empty.")
    return text.strip()


def _check_references(
    photos: tuple[Path, ...], audios: tuple[Path, ...], videos: int
) -> None:
    # MiniMax H3's own limits for Ref2VA.
    if (
        len(photos) > 9
        or len(audios) + videos > 3
        or len(photos) + len(audios) + videos > 12
    ):
        raise click.UsageError(
            "H3 takes up to 9 photos, 3 audio clips and 12 files in all."
        )


def _labels(
    photos: tuple[Path, ...], source: Path | None, audios: tuple[Path, ...]
) -> str:
    """How the prompt refers to each input: photos, then the source video with its
    sound labelled just before it, then the other audio."""
    labels = [f"<Picture {i}> {p.name}" for i, p in enumerate(photos, 1)]
    sounds = 0
    if source:
        if has_audio(source):
            sounds += 1
            labels.append(f"<Audio {sounds}> sound of {source.name}")
        labels.append(f"<Video 1> {source.name}")
    labels += [f"<Audio {sounds + i}> {a.name}" for i, a in enumerate(audios, 1)]
    return ", ".join(labels)


def video_server() -> str:
    """The video profile's address; starts it first when it is not running."""
    if not (args := check_video_profile(load_profiles())):
        raise click.ClickException(
            f"No '{VIDEO_PROFILE}' profile. Run 'lct setup --backend comfyui' first."
        )
    active = servers.running(expected={VIDEO_PROFILE: args})
    if VIDEO_PROFILE in active:
        pid = active[VIDEO_PROFILE]
    else:
        gpu = servers.system()
        free = gpu.get("vram_total", 0) - gpu.get("vram_used", 0)
        if "vram_total" in gpu and free < VIDEO_VRAM:
            users = ", ".join(active) or "other programs"
            raise click.ClickException(
                f"The GPU has {free / 1024**3:.1f} GiB free; video needs about "
                f"{VIDEO_VRAM / 1024**3:.0f} GiB. In use by: {users}. "
                "Stop servers with 'lct down NAME'."
            )
        click.echo(f"Starting ComfyUI ('lct down {VIDEO_PROFILE}' stops it)…")
        pid = servers.start(VIDEO_PROFILE, args)
    while not (address := servers.url(VIDEO_PROFILE, expected="comfyui")):
        if not servers.alive(pid):
            raise click.ClickException(
                f"ComfyUI exited; see {servers.log_path(VIDEO_PROFILE)}"
            )
        time.sleep(1)
    return address


def _render(graph: dict, what: str) -> Path:
    """Run a workflow on the video server and return the clip it saved."""
    if missing := missing_for(graph):
        raise click.ClickException(
            f"Missing model files ({', '.join(missing)}). "
            "Run 'lct setup --backend comfyui' to download them."
        )
    started = time.monotonic()
    url = video_server()
    prompt_id = submit(url, graph)
    click.echo(f"{what}…")
    try:
        clip = wait(
            url,
            prompt_id,
            servers.log_path(VIDEO_PROFILE),
            lambda message: click.echo(f"  {message}"),
        )
    except KeyboardInterrupt:
        cancel(url, prompt_id)
        raise click.ClickException("Stopped; ComfyUI dropped the job.") from None
    except OSError as error:  # the server stopped answering
        if VIDEO_PROFILE not in servers.running():
            raise click.ClickException(
                f"ComfyUI crashed during the job; see {servers.log_path(VIDEO_PROFILE)}"
            ) from error
        raise
    minutes, seconds = divmod(round(time.monotonic() - started), 60)
    click.echo(f"  done in {minutes}m {seconds:02d}s: {clip}")
    return clip


def _finish(clip: Path, quality: str, out: Path | None, seed: int) -> None:
    """Upscale a 'high' clip, copy the result to --out and print where it is."""
    if quality == "high":
        clip = _render(
            upscale_graph(stage(clip), UPSCALE_SHORT_SIDE, seed, "upscale"),
            "Upscaling to 1080p",
        )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clip, out)
        clip = out
    width, height, seconds = probe(clip)
    click.echo(f"Saved: {clip} ({width}x{height}, {seconds:.1f} s)")


def _video_errors(command: Callable[..., None]) -> Callable[..., None]:
    """Turn library errors into actionable messages, like every other command."""

    @functools.wraps(command)
    def wrapper(*args: object, **kwargs: object) -> None:
        try:
            command(*args, **kwargs)
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.CalledProcessError,
        ) as error:
            raise click.ClickException(str(error)) from error

    return wrapper


@click.group()
def video() -> None:
    """Make and edit video clips with sound (MiniMax H3 on ComfyUI).

    Clips are 4-15 s at 24 fps; join or extend them for longer videos.
    The first command starts ComfyUI as the 'video' profile; 'lct down video'
    frees the GPU afterwards.
    """


@video.command()
@click.argument("prompt", required=False)
@PROMPT_FILE
@click.option(
    "--seconds",
    type=click.FloatRange(MIN_SECONDS, MAX_SECONDS),
    default=5.0,
    show_default=True,
)
@QUALITY
@click.option(
    "--aspect", type=click.Choice(list(ASPECTS)), default="16:9", show_default=True
)
@PHOTOS
@AUDIOS
@click.option("--first-frame", type=INPUT_FILE, help="Image the clip starts from")
@click.option("--last-frame", type=INPUT_FILE, help="Image the clip ends on")
@SEED
@OUT
@_video_errors
def make(
    prompt: str | None,
    prompt_file: Path | None,
    seconds: float,
    quality: str,
    aspect: str,
    photos: tuple[Path, ...],
    audios: tuple[Path, ...],
    first_frame: Path | None,
    last_frame: Path | None,
    seed: int | None,
    out: Path | None,
) -> None:
    """Make a clip with sound from a description (PROMPT).

    With --photo or --audio, H3 copies who or what is in them (Ref2VA);
    otherwise it works from the text and any first or last frame.
    """
    text = _prompt_text(prompt, prompt_file)
    _check_references(photos, audios, 0)
    seed = random.randrange(2**32) if seed is None else seed
    if photos or audios:
        click.echo(f"References: {_labels(photos, None, audios)}")
    graph = h3_graph(
        text,
        canvas(ASPECTS[aspect], quality),
        frame_count(seconds),
        STEPS[quality],
        seed,
        "make",
        photos=tuple(stage(p) for p in photos),
        audios=tuple(stage(a) for a in audios),
        first_frame=stage(first_frame) if first_frame else None,
        last_frame=stage(last_frame) if last_frame else None,
    )
    _finish(
        _render(graph, f"Making a {seconds:g} s {quality} clip, seed {seed}"),
        quality,
        out,
        seed,
    )


@video.command()
@click.argument("source", type=INPUT_FILE)
@click.argument("prompt", required=False)
@PROMPT_FILE
@QUALITY
@PHOTOS
@AUDIOS
@SEED
@OUT
@_video_errors
def edit(
    source: Path,
    prompt: str | None,
    prompt_file: Path | None,
    quality: str,
    photos: tuple[Path, ...],
    audios: tuple[Path, ...],
    seed: int | None,
    out: Path | None,
) -> None:
    """Remake SOURCE as PROMPT says: new dialogue, a swapped person or object,
    another style or setting. The prompt calls SOURCE <Video 1>.

    Labels: photos are <Picture 1>…; SOURCE's own sound is <Audio 1> and
    --audio files follow it. The command prints them. Only the first 15 s of
    SOURCE are used.
    """
    text = _prompt_text(prompt, prompt_file)
    _check_references(photos, audios, 1)
    width, height, duration = probe(source)
    seed = random.randrange(2**32) if seed is None else seed
    click.echo(f"References: {_labels(photos, source, audios)}")
    graph = h3_graph(
        text,
        canvas(width / height, quality),
        frame_count(min(duration, MAX_SECONDS)),
        STEPS[quality],
        seed,
        "edit",
        photos=tuple(stage(p) for p in photos),
        videos=(stage_video(source),),
        audios=tuple(stage(a) for a in audios),
    )
    _finish(_render(graph, f"Editing {source.name}, seed {seed}"), quality, out, seed)


@video.command()
@click.argument("source", type=INPUT_FILE)
@click.argument("prompt", required=False)
@PROMPT_FILE
@click.option(
    "--seconds",
    type=click.FloatRange(MIN_SECONDS, MAX_SECONDS - 1),
    default=5.0,
    show_default=True,
    help="Length of the new part",
)
@QUALITY
@PHOTOS
@AUDIOS
@SEED
@OUT
@_video_errors
def extend(
    source: Path,
    prompt: str | None,
    prompt_file: Path | None,
    seconds: float,
    quality: str,
    photos: tuple[Path, ...],
    audios: tuple[Path, ...],
    seed: int | None,
    out: Path | None,
) -> None:
    """Continue SOURCE: a new part starts from its last second, so motion and
    sound carry on, and is joined to it. PROMPT describes only what happens next.

    Pass the same --photo files as before to keep people looking the same.
    """
    text = _prompt_text(prompt, prompt_file)
    _check_references(photos, audios, 0)
    width, height, _ = probe(source)
    seed = random.randrange(2**32) if seed is None else seed
    if photos or audios:
        click.echo(f"References: {_labels(photos, None, audios)}")
    graph = h3_graph(
        text,
        canvas(width / height, quality),
        frame_count(seconds + GUIDE_FRAMES / 24),
        STEPS[quality],
        seed,
        "extend-part",
        photos=tuple(stage(p) for p in photos),
        audios=tuple(stage(a) for a in audios),
        guide=stage_tail(source),
    )
    part = _render(
        graph, f"Making the next {seconds:g} s of {source.name}, seed {seed}"
    )
    joined = join(
        [source, part],
        output_dir() / f"extend-{time.strftime('%Y%m%d-%H%M%S')}.mp4",
        skip=GUIDE_FRAMES,
    )
    _finish(joined, quality, out, seed)


@video.command()
@click.argument("source", type=INPUT_FILE)
@click.option(
    "--short-side",
    type=click.IntRange(256, 2160),
    default=UPSCALE_SHORT_SIDE,
    show_default=True,
    help="Pixels on the short side: 1080 for 1080p, 2160 for 4K",
)
@SEED
@OUT
@_video_errors
def upscale(source: Path, short_side: int, seed: int | None, out: Path | None) -> None:
    """Enlarge SOURCE and restore its detail with SeedVR2; the sound is kept."""
    seed = random.randrange(2**32) if seed is None else seed
    graph = upscale_graph(stage(source), short_side, seed, "upscale")
    _finish(
        _render(graph, f"Upscaling {source.name} to {short_side}p"),
        "standard",
        out,
        seed,
    )


@video.command(name="join")
@click.argument("clips", nargs=-1, required=True, type=INPUT_FILE)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@_video_errors
def join_clips(clips: tuple[Path, ...], out: Path) -> None:
    """Join CLIPS end to end with hard cuts, at the first clip's size."""
    join(list(clips), out)
    width, height, seconds = probe(out)
    click.echo(f"Saved: {out} ({width}x{height}, {seconds:.1f} s)")


@video.command()
@click.option("--ref", is_flag=True, help="The guide for --photo, --audio and edit")
def guide(ref: bool) -> None:
    """Print MiniMax's official H3 prompt-writing guide."""
    path = model_path("guide_ref" if ref else "guide")
    if not path.is_file():
        raise click.ClickException("Run 'lct setup --backend comfyui' to download it.")
    click.echo(path.read_text())


@video.command(name="status")
def video_status() -> None:
    """Show whether ComfyUI, its model files and the video server are ready."""
    installed = installed_python(comfyui_dir())
    click.echo(f"ComfyUI    {'installed' if installed else 'not installed'}")
    profile = check_video_profile(load_profiles())
    click.echo(f"Profile    {VIDEO_PROFILE if profile else 'missing'}")
    missing = missing_files()
    click.echo(
        f"Models     {len(FILES) - len(missing)}/{len(FILES)} files"
        + (f", missing: {', '.join(missing)}" if missing else "")
    )
    pid = servers.running().get(VIDEO_PROFILE)
    address = servers.url(VIDEO_PROFILE, expected="comfyui") if pid else ""
    click.echo(f"Server     {address or ('loading' if pid else 'stopped')}")
    gpu = servers.system()
    if "vram_total" in gpu:
        free = (gpu["vram_total"] - gpu["vram_used"]) / 1024**3
        click.echo(f"GPU        {free:.1f} GiB VRAM free")
    click.echo(f"Library    {output_dir()}")
    if not (installed and profile and not missing):
        click.echo("Run 'lct setup --backend comfyui' to finish setting up.")
