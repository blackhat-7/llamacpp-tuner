"""Export the public edition from reviewed package assets, never the live database."""

import argparse
import json
import shutil
from pathlib import Path

from llamacpp_tuner.boards import client

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / "llamacpp_tuner/boards"


def export(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(
            "Use an empty output directory to avoid publishing unrelated files."
        )
    data = client.snapshot()
    assets = BOARD / "site"
    for filename in (
        "app.js",
        "style.css",
        "dm-sans.woff2",
        "newsreader.woff2",
        "dm-sans-LICENSE.txt",
        "newsreader-LICENSE.txt",
        "board-validation.txt",
    ):
        shutil.copyfile(assets / filename, out / filename)
    markup = (assets / "index.html").read_text(encoding="utf8")
    markup = markup.replace('<html lang="en">', '<html lang="en" data-static>')
    markup = markup.replace('href="/v1/catalog"', 'href="catalog.json"')
    markup = markup.replace('href="/v1/boards"', 'href="boards.txt"')
    shutil.copyfile(ROOT / "docs/boards.md", out / "boards.txt")
    (out / "index.html").write_text(markup, encoding="utf8")
    shutil.copyfile(BOARD / "ranking.py", out / "ranking.txt")
    shutil.copyfile(ROOT / "bench/board_worker.js", out / "board_worker.js")
    # Instant cold start for the main boards, while custom queries use the same Python in WASM.
    defaults = {
        task: client.recommend({"task": task}, catalog=data) for task in client.TASKS
    }
    for name, payload in (("catalog", data), ("defaults", defaults)):
        (out / f"{name}.json").write_text(
            json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
