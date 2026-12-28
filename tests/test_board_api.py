"""Exercise the installed interfaces together without any model or Reddit access."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from llamacpp_tuner.boards import client
from llamacpp_tuner.boards.web import create_app
from llamacpp_tuner.cli import main
from llamacpp_tuner.servers import GPU

HARDWARE = {
    "gpus": [{"name": "RX 7900 XTX", "vram": 24}, {"name": "RTX 4070", "vram": 12}],
    "ram": 96,
}
TARGET = {
    **HARDWARE,
    "context": 200000,
    "agents": 2,
    "min_tps": 60,
    "task": "coding",
    "tags": [],
}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.delenv("LCT_BOARD_DATABASE", raising=False)
    monkeypatch.delenv("LCT_BOARD_UPLOAD_TOKEN", raising=False)
    return create_app()


def fetch(api, path, method="GET", **kwargs):
    async def call():
        transport = httpx.ASGITransport(app=api)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as session:
            return await session.request(method, path, **kwargs)

    return asyncio.run(call())


def test_offline_api_and_cli_identical(tmp_path, api, monkeypatch):
    data = fetch(api, "/v1/catalog")
    assert data.status_code == 200
    assert (
        fetch(
            api, "/v1/catalog", headers={"if-none-match": data.headers["etag"]}
        ).status_code
        == 304
    )
    path = tmp_path / "board.json"
    path.write_bytes(data.content)
    archive = client.snapshot(path)
    assert archive == client.snapshot()
    expected = client.recommend(TARGET, catalog=archive)
    live = fetch(api, "/v1/recommend", "POST", json=TARGET)
    assert live.status_code == 200
    assert live.json() == expected
    assert expected["verdict"] in {"try", "insufficient"}
    assert expected["pick"] is None
    assert expected["window"] == TARGET["context"] + 4096
    assert not any(row["eligible"] for row in expected["rows"])
    monkeypatch.setattr(client, "machine", lambda: HARDWARE.copy())
    cli = CliRunner().invoke(
        main,
        [
            "board",
            "--catalog",
            str(path),
            "--mine",
            "--context",
            "200000",
            "--agents",
            "2",
            "--min-tps",
            "60",
            "--json",
        ],
    )
    assert cli.exit_code == 0, cli.output
    result = json.loads(cli.output)
    assert result == client.results(TARGET)
    for row in result["rows"]:
        assert row.pop("recipe")["id"] == row["id"]
    for k in ("offset", "total"):
        result.pop(k)
    assert result == expected


def test_reject_damaged_or_incompatible_snapshot(tmp_path: Path, api):
    archive = fetch(api, "/v1/catalog").json()
    path = tmp_path / "board.json"
    for key, value in (("rules", "0"), ("date", "2025-01-01"), ("runs", None)):
        path.write_text(json.dumps({**archive, key: value}))
        run = CliRunner().invoke(main, ["board", "--catalog", str(path)])
        assert run.exit_code == 1 and "Error:" in run.output


def test_local_gpu_detection(monkeypatch):
    monkeypatch.setattr(client.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        "llamacpp_tuner.servers.gpus",
        lambda: [GPU("RTX 4070", None, None, 0, 12 << 30)],
    )
    assert client.machine()["gpus"] == HARDWARE["gpus"][1:]
    monkeypatch.setattr(client.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(client.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        client.subprocess, "check_output", lambda *a, **k: "Apple M4 Pro\n"
    )
    machine = client.machine()
    assert machine["gpus"] == [{"name": "Apple M4 Pro", "vram": machine["ram"]}]


def test_assets_and_discovery(api):
    home = fetch(api, "/")
    assert "frame-ancestors 'none'" in home.headers["content-security-policy"]
    assert "Leaderboards" in home.text
    assert "Staggered coding requests" in fetch(api, "/board-validation.txt").text
    for asset, mime in [
        ("style.css", "text/css"),
        ("app.js", "text/javascript"),
        ("newsreader.woff2", "font/woff2"),
    ]:
        r = fetch(api, "/" + asset)
        assert r.status_code == 200 and r.headers["content-type"].startswith(mime)
    for path in (
        "/profiles.toml",
        "/web.py",
        "/v1/recipes/nope",
        "/v1/boards/nope/results",
        "/%2E%2E%2Fprofiles.toml",
    ):
        assert fetch(api, path).status_code == 404
    assert set(fetch(api, "/v1/boards").json()["boards"]) == set(client.TASKS)
    feed = fetch(api, "/v1/community")
    assert feed.json()["items"] == [] and feed.headers["cache-control"] == "no-store"


def test_filter_and_paginate_without_promoting(api):
    params = {
        "gpus": json.dumps(HARDWARE["gpus"]),
        "ram": 96,
        "context": 200000,
        "agents": 2,
        "min_tps": 60,
        "tags": "chat",
        "search": "GSQ-RCO",
        "engine": "llama.cpp",
        "limit": 2,
    }
    response = fetch(api, "/v1/boards/coding/results", params=params)
    assert response.status_code == 200
    a = response.json()
    b = fetch(api, "/v1/boards/coding/results", params=dict(params, offset=2)).json()
    assert a["total"] > 2 and not {r["id"] for r in a["rows"]}.intersection(
        r["id"] for r in b["rows"]
    )
    assert a["pick"] == b["pick"] == client.results(dict(TARGET, tags=["chat"]))["pick"]
    for row in a["rows"] + b["rows"]:
        detail = fetch(api, "/v1/recipes/" + row["id"]).json()
        assert row["recipe"] == detail["recipe"]
        assert row["recipe"]["method"] == "GSQ-RCO"
        assert all(run["recipe_id"] == row["id"] for run in detail["runs"])


@pytest.mark.parametrize(
    "args",
    [
        "?foo=1",
        "?gpus=bad",
        "?gpus=null",
        "?offset=-1",
        "?limit=201",
        "?context=n",
        "?reply_tokens=0",
        "?reply_tokens=1.5",
        "?min_tps=NaN",
    ],
)
def test_bad_parameters(api, args):
    assert fetch(api, "/v1/boards/coding/results" + args).status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        b"null",
        b"{",
        b"[" * 1024,
        b" " * 66000,
        b'{"ram":Infinity}',
        b'{"reply_tokens":true}',
        b'{"reply_tokens":-1}',
        b'{"gpus":[{}]}',
        b'{"task":"bad"}',
        b'{"unknown":1}',
    ],
)
def test_bad_body(api, payload):
    assert (
        fetch(
            api,
            "/v1/recommend",
            "POST",
            content=payload,
            headers={"content-type": "application/json"},
        ).status_code
        == 400
    )


def test_writes_are_private_and_cannot_promote_runs(api, monkeypatch):
    from llamacpp_tuner.boards.reports import CASES

    assert fetch(api, "/v1/runs", "POST", json={}).status_code == 403
    monkeypatch.setenv("LCT_BOARD_UPLOAD_TOKEN", "example-only")
    secured = create_app()
    assert fetch(secured, "/v1/runs", "POST", json={}).status_code == 401
    headers = {"Authorization": "Bearer example-only"}
    case = {
        "passed": True,
        "context": 100,
        "cached": 0,
        "generated": 100,
        "wall_s": 2,
        "first_s": 0.2,
        "tps": 60,
    }
    data = {
        "recipe_id": "muse-glimmer15",
        "hardware": "RX 7900 XTX + RTX 4070",
        "task": "coding",
        "temperature": 1,
        "agents": 1,
        "protocol": "f" * 64,
        "cases": dict.fromkeys(CASES, case),
    }
    assert (
        fetch(
            secured,
            "/v1/runs",
            "POST",
            headers=headers,
            json=dict(data, text="private"),
        ).status_code
        == 400
    )
    r = fetch(secured, "/v1/runs", "POST", headers=headers, json=data)
    assert r.status_code == 202 and r.json()["status"] == "pending"
    assert fetch(secured, "/v1/catalog").json() == client.snapshot()
    assert fetch(secured, "/v1/community").json()["items"] == []


def test_cli_no_partial_match():
    run = CliRunner().invoke(main, ["board", "--gpu", "4090", "--mine"])
    assert run.exit_code == 2
    result = CliRunner().invoke(
        main,
        [
            "board",
            "--gpu",
            "RTX 4090:24",
            "--ram",
            "64",
            "--task",
            "chat",
            "--bandwidth-gbs",
            "600",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert any(row["bandwidth_scenario"] for row in json.loads(result.output)["rows"])


def test_dashboard_link_and_filter_scope():
    from urllib.parse import unquote, urlsplit

    flags = [
        "board",
        "--context",
        "200000",
        "--reply-tokens",
        "8192",
        "--gpu",
        "RTX 4090:24",
        "--agents",
        "2",
    ]
    link = CliRunner().invoke(main, [*flags, "--link", "http://localhost:7878"])
    assert link.exit_code == 0, link.output
    state = json.loads(unquote(urlsplit(link.output.strip()).fragment))
    assert state["q"]["gpus"] == [{"name": "RTX 4090", "vram": 24}]
    assert state["q"]["context"] == 200000 and state["q"]["agents"] == 2
    assert state["q"]["reply_tokens"] == 8192
    wrong = CliRunner().invoke(main, [*flags, "install", "muse-glimmer15"])
    assert wrong.exit_code == 2 and "after" in wrong.output


@pytest.mark.parametrize(
    "device", ["RTX 5090", "RX 7900 XTX", "Apple M4 Pro", "Unseen GPU", None]
)
def test_unmeasured_workload_keeps_performance_unknown_across_clients(api, device):
    gpus = [{"name": device, "vram": 32}] if device else []
    params = {
        "gpus": json.dumps(gpus),
        "ram": 64,
        "context": 32768,
        "reply_tokens": 8192,
        "agents": 1,
        "min_tps": 60,
    }
    url = "/v1/boards/coding/results"
    expected = client.results(dict(params, gpus=gpus, task="coding"), limit=5)
    observed = fetch(api, url, params=dict(params, limit=5))
    assert observed.status_code == 200
    assert observed.json() == expected
    assert expected["window"] == 40960
    assert expected["pick"] is None and expected["shortlist"]
    assert all(row["target"] == "unknown" for row in expected["rows"])
    args = [
        "board",
        "--ram",
        "64",
        "--context",
        "32768",
        "--reply-tokens",
        "8192",
        "--min-tps",
        "60",
        "--limit",
        "5",
    ]
    if device:
        args.extend(["--gpu", device + ":32"])
    cli = CliRunner().invoke(main, [*args, "--json"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.output) == expected
    output = CliRunner().invoke(main, args, terminal_width=150)
    assert output.exit_code == 0
    assert "32,768 input + 8,192 reply = 40,960 tokens" in output.output
    assert "Target" in output.output and "unknown" in output.output
    assert "Candidate ·" not in output.output
    assert "Trials ·" in output.output


def test_full_occupied_window_rejects_even_one_more_token(api):
    params = {
        "gpus": json.dumps([{"name": "RTX 5090", "vram": 32}]),
        "ram": 64,
        "context": 1048576,
        "min_tps": 60,
    }
    response = fetch(api, "/v1/boards/coding/results", params=params)
    assert response.status_code == 200
    result = response.json()
    assert result["pick"] is None and not result["shortlist"]
    assert result["window"] == 1052672
    assert result["suggested_context"] == 1044480
    assert all(r["fit"] == "excluded" for r in result["rows"])
    trial = CliRunner().invoke(
        main,
        [
            "board",
            "--context",
            "1048576",
            "--gpu",
            "RTX 5090:32",
            "--min-tps",
            "60",
            "--limit",
            "2",
        ],
    )
    assert trial.exit_code == 0
    assert "--context 1044480" in trial.output
    assert "Candidate" not in trial.output and "Trials" not in trial.output
    cli = CliRunner().invoke(
        main,
        [
            "board",
            "--ram",
            "64",
            "--context",
            "1048576",
            "--min-tps",
            "60",
            "--gpu",
            "RTX 5090:32",
            "--reply-tokens",
            "1",
            "--json",
        ],
    )
    assert cli.exit_code == 0, cli.output
    result = json.loads(cli.output)
    assert result["window"] == 1048577
    assert not result["pick"] and all(r["fit"] == "excluded" for r in result["rows"])


def test_public_export_is_self_contained_except_runtime(tmp_path, monkeypatch):
    from bench.export_board import export

    private = tmp_path / "live.db"
    private.write_text("PRIVATE_TEST_VALUE")
    monkeypatch.setenv("LCT_BOARD_DATABASE", str(private))
    folder = tmp_path / "bundle"
    export(folder)
    for p in folder.iterdir():
        assert b"PRIVATE_TEST_VALUE" not in p.read_bytes()
    catalog = client.snapshot(folder / "catalog.json")
    assert "data-static" in (folder / "index.html").read_text()
    assert "Staggered coding requests" in (folder / "board-validation.txt").read_text()
    assert "GET /v1/catalog" in (folder / "boards.txt").read_text()
    assert (folder / "ranking.txt").read_text() == Path(
        client.rank.__code__.co_filename
    ).read_text()
    defaults = json.loads((folder / "defaults.json").read_bytes())
    for task in client.TASKS:
        assert defaults[task] == client.recommend({"task": task}, catalog=catalog)
    with pytest.raises(ValueError, match="empty"):
        export(folder)


def test_feed_search_reaches_beyond_first_page(api, monkeypatch):
    sample: list[dict[str, object]] = [
        {"text": "unrelated", "status": "incomplete"} for _ in range(100)
    ]
    sample.append(
        {"text": "new draft", "status": "reported", "hints": {"gpu": "RX 7900 XTX"}}
    )
    monkeypatch.setattr(
        "llamacpp_tuner.boards.community.feed_snapshot",
        lambda db: (sample, {"reports": 101}),
    )
    page = fetch(api, "/v1/community?offset=100").json()
    assert len(page["items"]) == 1 and page["total"] == 101
    found = fetch(api, "/v1/community?search=7900+draft&status=reported").json()
    assert found["items"] == sample[-1:] and found["total"] == 1
    assert fetch(api, "/v1/community?offset=-5").status_code == 400
    assert fetch(api, "/v1/community?status=verified").status_code == 400


def test_live_refresh_changes_quality_references_not_installed_recipes(
    api, monkeypatch
):
    from llamacpp_tuner.boards import discovery, quant_tests

    before = fetch(api, "/v1/catalog")
    update = before.json()["quant_tests"]
    update["scores"].pop(next(iter(update["scores"])))
    monkeypatch.setattr(quant_tests, "collect", lambda recipes: update)

    def refresh(path, catalog):
        report = {"items": [], "checked_at": "2026-12-29T00:00:00+00:00", "errors": []}
        path.write_text(json.dumps(report))
        return report

    monkeypatch.setattr(discovery, "refresh", refresh)
    runner = CliRunner()
    assert runner.invoke(main, ["board", "refresh"]).exit_code == 0
    release = fetch(api, "/v1/releases")
    assert release.headers["cache-control"] == "no-store"
    assert release.json() == json.loads(
        runner.invoke(main, ["board", "releases", "--json"]).output
    )
    after = fetch(api, "/v1/catalog", headers={"if-none-match": before.headers["etag"]})
    assert after.status_code == 200 and after.headers["etag"] != before.headers["etag"]
    assert after.json()["recipes"] == before.json()["recipes"]
    assert after.json()["quant_tests"] == update
    assert client.snapshot() == after.json()
