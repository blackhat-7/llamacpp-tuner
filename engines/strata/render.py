"""Render the Strata run configs: the *.json templates in a folder (default configs/) with ${NAME} filled in, into
$LCT_HOME/strata/configs/.

The names come from the environment (the build scripts set them): LCT_HOME, STRATA_SRC, STRATA_DATA, ENGINE, VISION,
NVHELPER, KMIRROR, ROCM_PATH (default /opt/rocm), ALLOWED_HOST (default localhost: an extra Host name the server
answers to).
A template needs only the names it uses. A file that exists and differs is kept unless --force. A symlink is always
kept and never written through.

usage: python3 -I render.py [--force] [TEMPLATE_DIR]
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
NAMES = (
    "LCT_HOME",
    "STRATA_SRC",
    "STRATA_DATA",
    "ENGINE",
    "VISION",
    "NVHELPER",
    "KMIRROR",
)


def fill(value: object, names: dict[str, str]) -> object:
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, names) for v in value]
    if isinstance(value, str):
        return Template(value).substitute(names)
    return value


def write(path: Path, text: str, force: bool) -> str:
    # a link points at a config someone keeps elsewhere (this machine's live ones): never replace or write through it
    if path.is_symlink():
        return f"kept (a link to {os.readlink(path)}; remove it to render here)"
    if path.exists():
        if path.read_text() == text:
            return "same"
        if not force:
            return "kept (differs; --force replaces it)"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    os.chmod(tmp.name, 0o644)
    os.replace(tmp.name, path)
    return "made"


def main() -> None:
    args = sys.argv[1:]
    force = "--force" in args
    dirs = [a for a in args if a != "--force"]
    if len(dirs) > 1 or any(a.startswith("-") for a in dirs):
        sys.exit(__doc__)
    templates = Path(dirs[0]) if dirs else HERE / "configs"
    if not os.environ.get("LCT_HOME"):
        sys.exit("render.py: set LCT_HOME (build.sh does)")
    names = {n: os.environ[n] for n in NAMES if os.environ.get(n)}
    names["ROCM_PATH"] = os.environ.get("ROCM_PATH", "/opt/rocm")
    names["ALLOWED_HOST"] = os.environ.get("ALLOWED_HOST", "localhost")

    out = Path(names["LCT_HOME"]) / "strata" / "configs"
    out.mkdir(parents=True, exist_ok=True)
    for template in sorted(templates.glob("*.json")):
        try:
            config = fill(json.loads(template.read_text()), names)
        except KeyError as e:
            sys.exit(
                f"render.py: {template.name} needs ${e.args[0]} (build.sh sets it)"
            )
        text = json.dumps(config, indent=2) + "\n"
        path = out / template.name
        print(f"{write(path, text, force)}: {path}")


if __name__ == "__main__":
    main()
