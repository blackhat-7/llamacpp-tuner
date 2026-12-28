"""Read-only comparison API and same-origin dashboard, with opt-in submissions."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..cache import board_database, board_quant_tests
from . import client

ASSETS = Path(__file__).with_name("site")
MAX_BODY = 65536


class Headers:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def respond(event: Message) -> None:
            if event["type"] == "http.response.start":
                event["headers"].extend(
                    [
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (
                            b"content-security-policy",
                            b"default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; style-src 'self' 'unsafe-inline'",
                        ),
                    ]
                )
            await send(event)

        await self.app(scope, receive, respond)


async def body(request: Request) -> dict:
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
    ):
        raise ValueError("Send application/json.")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_BODY:
            raise ValueError("Request exceeds 64 KiB.")
        raw.extend(chunk)
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Malformed JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data


def board_query(request: Request) -> dict:
    params = dict(request.query_params)

    def number(name: str, default: str) -> int:
        try:
            return int(params.pop(name, default))
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer.") from exc

    page: dict = {"offset": number("offset", "0"), "limit": number("limit", "50")}
    if page["limit"] > 200:
        raise ValueError("Maximum page size is 200.")
    for k in ("engine", "evidence", "search"):
        page[k] = params.pop(k, "")
    query: dict = {"task": request.path_params["task"]}
    for k, v in params.items():
        if k in ("context", "reply_tokens", "agents"):
            query[k] = int(v)
        elif k in ("ram", "min_tps", "max_queue_s", "bandwidth_gbs"):
            query[k] = float(v)
        elif k == "gpus":
            try:
                query[k] = json.loads(v)
            except (ValueError, RecursionError) as exc:
                raise ValueError("gpus must be a JSON array.") from exc
        elif k == "tags":
            query[k] = v.split(",")
        elif k == "current":
            query[k] = v
        else:
            raise ValueError("Unknown filter.")
    return {"query": query, **page}


def create_app(path: Path | None = None) -> Starlette:
    cache = board_quant_tests()

    def stamp() -> int | None:
        if path is None:
            try:
                return cache.stat().st_mtime_ns
            except FileNotFoundError:
                return None
        return None

    modified = stamp()
    data = client.snapshot(path)
    recipes = {item["id"]: item for item in data["recipes"]}
    payload = JSONResponse(data).body
    etag = f'W/"{data["snapshot"]}-{client.RULES}"'
    database = board_database()
    token = os.environ.get("LCT_BOARD_UPLOAD_TOKEN", "")
    assets = {
        name: (ASSETS / name).read_bytes()
        for name in (
            "index.html",
            "app.js",
            "style.css",
            "newsreader.woff2",
            "dm-sans.woff2",
            "newsreader-LICENSE.txt",
            "board-validation.txt",
            "dm-sans-LICENSE.txt",
        )
    }

    def refresh_scores() -> None:
        nonlocal modified, data, payload, etag
        current = stamp()
        if current != modified:
            data = client.snapshot(path)
            payload = JSONResponse(data).body
            etag = f'W/"{data["snapshot"]}-{client.RULES}"'
            modified = current

    async def static(request: Request) -> Response:
        name = request.path_params.get("asset", "index.html")
        if name not in assets:
            return Response(status_code=404)
        mime = {
            "index.html": "text/html",
            "app.js": "text/javascript",
            "style.css": "text/css",
        }.get(name, "font/woff2" if name.endswith(".woff2") else "text/plain")
        return Response(
            assets[name], media_type=mime, headers={"Cache-Control": "no-cache"}
        )

    async def info(request: Request) -> Response:
        refresh_scores()
        return JSONResponse(
            {
                "boards": client.TASKS,
                "snapshot": data["snapshot"],
                "rules": client.RULES,
                "date": data["date"],
                "recipes": len(recipes),
                "runs": len(data["runs"]),
                "models": len({r["model"] for r in data["recipes"]}),
                "studies": len(data.get("model_tests", [])),
                "quant_references": len(data.get("quant_tests", {}).get("scores", {})),
            }
        )

    async def catalog(request: Request) -> Response:
        refresh_scores()
        headers = {
            "ETag": etag,
            "Cache-Control": "public, max-age=300, must-revalidate",
        }
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(bytes(payload), media_type="application/json", headers=headers)

    async def recipe(request: Request) -> Response:
        refresh_scores()
        ident = request.path_params["ident"]
        if ident not in recipes:
            return JSONResponse({"error": "Unknown recipe."}, status_code=404)
        return JSONResponse(
            {
                "recipe": recipes[ident],
                "runs": [r for r in data["runs"] if r["recipe_id"] == ident],
                "snapshot": data["snapshot"],
            }
        )

    async def compare(request: Request) -> Response:
        refresh_scores()
        try:
            if request.method == "POST":
                query = await body(request)
                answer = client.recommend(query, catalog=data)
            else:
                if request.path_params["task"] not in client.TASKS:
                    return JSONResponse({"error": "Unknown board."}, status_code=404)
                answer = client.results(catalog=data, **board_query(request))
            return JSONResponse(answer, headers={"Cache-Control": "no-store"})
        except (ValueError, OverflowError) as exc:
            return JSONResponse({"error": str(exc)[:220]}, status_code=400)

    async def releases(request: Request) -> Response:
        from ..cache import board_discovery
        from .discovery import read

        try:
            report = await run_in_threadpool(read, board_discovery())
        except (OSError, ValueError):
            return JSONResponse(
                {"error": "Release report unavailable."}, status_code=503
            )
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    async def community(request: Request) -> Response:
        from .community import feed_snapshot

        params = request.query_params
        kind = params.get("status", "")
        if kind not in {"", "incomplete", "reported", "excluded"}:
            return JSONResponse({"error": "Unknown report status."}, status_code=400)
        words = params.get("search", "")[:128].casefold().split()

        def find_reports() -> tuple[list[dict], dict]:
            items, status = feed_snapshot(database)
            if kind:
                items = [i for i in items if i["status"] == kind]
            if words:

                def matches(item: dict) -> bool:
                    line = " ".join(
                        str(item.get(k, ""))
                        for k in ("text", "fields", "hints", "reasons", "subreddit")
                    ).casefold()
                    return all(word in line for word in words)

                items = [item for item in items if matches(item)]
            return items, status

        try:
            offset = int(params.get("offset", "0"))
            if offset < 0:
                raise ValueError
        except ValueError:
            return JSONResponse({"error": "Invalid offset."}, status_code=400)
        try:
            items, status = await run_in_threadpool(find_reports)
        except (RuntimeError, ValueError):
            return JSONResponse(
                {"error": "Community feed unavailable."}, status_code=503
            )
        return JSONResponse(
            {
                "items": items[offset : offset + 100],
                "status": status,
                "total": len(items),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def submit(request: Request) -> Response:
        if not token:
            return JSONResponse(
                {"error": "Submissions disabled on this server."}, status_code=403
            )
        if not secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            f"Bearer {token}".encode(),
        ):
            return JSONResponse({"error": "Invalid upload token."}, status_code=401)
        from .reports import submit_report

        try:
            ident = await run_in_threadpool(
                submit_report, database, await body(request), data
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)[:220]}, status_code=400)
        except RuntimeError:
            return JSONResponse(
                {"error": "Submission storage unavailable."}, status_code=503
            )
        return JSONResponse({"id": ident, "status": "pending"}, status_code=202)

    return Starlette(
        routes=[
            Route("/", static),
            Route("/v1/boards", info),
            Route("/v1/catalog", catalog),
            Route("/v1/recipes/{ident}", recipe),
            Route("/v1/boards/{task}/results", compare),
            Route("/v1/recommend", compare, methods=["POST"]),
            Route("/v1/community", community),
            Route("/v1/releases", releases),
            Route("/v1/runs", submit, methods=["POST"]),
            Route("/{asset}", static),
        ],
        middleware=[
            Middleware(Headers),
            Middleware(GZipMiddleware, minimum_size=1000, compresslevel=4),
        ],
    )
