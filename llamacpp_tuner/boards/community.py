"""Live Reddit discovery. Server-side only, deliberately independent of rankings."""

import importlib
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .claims import (
    Source,
    interesting,
    screen_reports,
    thread_reports,
    validate_endpoint,
)
from .storage import DB, _postgres
from .storage import database as _database

_LOG = logging.getLogger(__name__)
DEFAULT_SUBREDDITS = ("LocalLLaMA", "LocalLLM", "ROCm")
_REFRESH = 6 * 3600
_TTL = 24 * 3600
_MAX_THREADS = 240
_BATCH = 8
_SUBREDDIT = re.compile(r"[A-Za-z0-9_]{2,21}")


def feed_snapshot(database: str | Path) -> tuple[list[dict], dict]:
    now = int(time.time())
    status: dict = {"last_poll": None, "pending": 0, "reports": 0}
    if not _postgres(database) and not Path(database).exists():
        return [], status
    reports = []
    seen = set()
    with _database(database) as db:
        exists = db.execute(
            "SELECT to_regclass('reddit_threads')"
            if db.postgres
            else "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='reddit_threads'"
        )
        if not exists.fetchone()[0]:
            return [], status
        row = db.execute(
            "SELECT stamp FROM reddit_checkpoints WHERE listing='*'"
        ).fetchone()
        if row:
            status["last_poll"] = row[0]
        rows = db.execute(
            "SELECT checked, reports FROM reddit_threads ORDER BY updated DESC, root"
        )
        for checked, payload in rows:
            if not checked:
                status["pending"] += 1
            elif checked > now - _TTL:
                for report in json.loads(payload):
                    digest = report["fingerprint"]
                    if digest not in seen:
                        reports.append(report)
                        seen.add(digest)
    status["reports"] = len(reports)
    return sorted(reports, key=lambda r: r["updated"], reverse=True), status


def feed(database: str | Path, limit: int = 100) -> list[dict]:
    """Read recent, non-stale community claims. Serve live with no-store."""
    if not 1 <= limit <= 500:
        raise ValueError("Use a community limit from 1 to 500.")
    return feed_snapshot(database)[0][:limit]


def worker_status(database: str | Path) -> dict:
    """Last complete listing pass and current feed size, with no credentials."""
    return feed_snapshot(database)[1]


def _source(obj: Any) -> Source | None:
    name = obj.name
    if not re.fullmatch(r"t[13]_[a-z0-9]+", name):
        return None
    if name.startswith("t3_"):
        text = obj.selftext
        parent = ""
        if getattr(obj, "removed_by_category", None):
            return None
    else:
        text = obj.body
        parent = obj.parent_id
    author = str(obj.author or "")
    if (
        not author
        or author in {"[deleted]", "AutoModerator"}
        or text.strip() in {"[deleted]", "[removed]"}
    ):
        return None
    if name.startswith("t3_"):
        text = obj.title + "\n" + text
    return Source(name, parent, author, text, int(obj.edited or obj.created_utc))


def _read_thread(reddit: Any, root: str, model_url: str | None) -> list[dict]:
    post = reddit.submission(id=root[3:])
    post.comment_sort = "new"
    post.comment_limit = 300
    source = _source(post)
    sub = str(post.subreddit)
    if not source or not _SUBREDDIT.fullmatch(sub):
        return []
    remaining = post.comments.replace_more(limit=3)
    sources = [source]
    for comment in post.comments.list():
        if reply := _source(comment):
            sources.append(reply)
    reports = thread_reports(sub, root, sources, partial=bool(remaining))
    if model_url:
        screen_reports(model_url, reports, sources)
    return reports


def _mark(db: DB, listing: str, stamp: int) -> None:
    db.execute(
        """INSERT INTO reddit_checkpoints (listing, stamp) VALUES (?, ?)
        ON CONFLICT(listing) DO UPDATE SET stamp=excluded.stamp""",
        listing,
        stamp,
    )


def _discover(database: str | Path, sub: Any, listing: str, now: int) -> None:
    key = f"{sub}/{listing}"
    with _database(database) as db:
        checkpoint = db.execute(
            "SELECT stamp FROM reddit_checkpoints WHERE listing=?", key
        ).fetchone()
        previous = checkpoint[0] if checkpoint else 0
        watched = {r[0] for r in db.execute("SELECT root FROM reddit_threads")}
    roots: set[str] = set()
    # Overlap pages on restarts. Re-read recent edits and corrections on quiet threads separately.
    items = getattr(sub, listing)(limit=500 if previous else 100)
    for obj in items:
        created = int(obj.created_utc)
        if created < previous - 60:
            break
        root = obj.name if listing == "new" else obj.link_id
        if not re.fullmatch(r"t3_[a-z0-9]+", root):
            continue
        # A deletion can arrive without a body. Invalidate this thread immediately.
        if root in watched or (source := _source(obj)) and interesting(source.body):
            roots.add(root)
    with _database(database) as db:
        for root in roots:
            # Invalidate old payloads and revoke pending jobs before extracting replacements.
            db.execute(
                """INSERT INTO reddit_threads VALUES (?, ?, 0, '', ?, '[]')
                ON CONFLICT(root) DO UPDATE SET checked=0, due=excluded.due, updated=excluded.updated, lease='', reports='[]'""",
                root,
                now,
                now,
            )
        _mark(db, key, now)


def _claim(database: str | Path, root: str, now: int) -> str | None:
    lease = uuid.uuid4().hex
    with _database(database) as db:
        changed = db.execute(
            """UPDATE reddit_threads SET lease=?, due=?, reports='[]', checked=0
            WHERE root=? AND due<=?""",
            lease,
            now + 900,
            root,
            now,
        ).rowcount
    return lease if changed else None


def _finish(
    database: str | Path, root: str, lease: str, reports: list[dict], now: int
) -> None:
    with _database(database) as db:
        if not reports:
            db.execute(
                "DELETE FROM reddit_threads WHERE root=? AND lease=?", root, lease
            )
        else:
            latest = max(r["updated"] for r in reports)
            db.execute(
                """UPDATE reddit_threads SET due=?,checked=?,updated=?,reports=?, lease=''
                WHERE root=? AND lease=?""",
                now + _REFRESH,
                now,
                latest,
                json.dumps(reports),
                root,
                lease,
            )


def _poll(
    database: str | Path, reddit: Any, subs: tuple[str, ...], model_url: str | None
) -> None:
    now = int(time.time())
    with _database(database, create=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS reddit_threads (
                    root TEXT PRIMARY KEY, due BIGINT NOT NULL, checked BIGINT NOT NULL,
                    lease TEXT NOT NULL, updated BIGINT NOT NULL, reports TEXT NOT NULL
                )""")
        db.execute("""CREATE TABLE IF NOT EXISTS reddit_checkpoints (
                    listing TEXT PRIMARY KEY, stamp BIGINT NOT NULL
                )""")
        db.execute(
            "DELETE FROM reddit_threads WHERE (checked>0 AND checked<=?) OR (checked=0 AND updated<=?)",
            now - _TTL,
            now - _TTL,
        )
    errors = 0
    for name in subs:
        for kind in ("new", "comments"):
            try:
                _discover(database, reddit.subreddit(name), kind, now)
            except Exception as exc:
                errors += 1
                _LOG.warning(
                    "Listing unavailable for r/%s %s (%s)",
                    name,
                    kind,
                    type(exc).__name__,
                )
    with _database(database) as db:
        if not errors:
            _mark(db, "*", now)
        # Keep rechecks ahead of new discoveries. Bound storage, even under spam.
        db.execute(
            """DELETE FROM reddit_threads WHERE root NOT IN (
            SELECT root FROM reddit_threads ORDER BY updated DESC, due DESC, root LIMIT ?
        )""",
            _MAX_THREADS,
        )
        roots = db.execute(
            """SELECT root FROM reddit_threads WHERE due<=?
            ORDER BY CASE WHEN checked>0 THEN 0 ELSE 1 END, due, root LIMIT ?""",
            now,
            _BATCH,
        ).fetchall()
    for (root,) in roots:
        if not (lease := _claim(database, root, now)):
            continue
        try:
            rows = _read_thread(reddit, root, model_url)
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) in {
                403,
                404,
                410,
            }:
                _finish(database, root, lease, [], now)
                continue
            errors += 1
            _LOG.warning("Thread unavailable (%s)", type(exc).__name__)
            continue
        _finish(database, root, lease, rows, now)
    if errors:
        raise RuntimeError(
            f"{errors} Reddit fetches failed. Check the logs, app scope and connection."
        )


def run_worker(
    database: str | Path,
    *,
    once: bool = False,
    interval: int = 180,
    subreddits: tuple[str, ...] = DEFAULT_SUBREDDITS,
    model_url: str | None = None,
) -> None:
    """Poll with read-only application OAuth, backing off after failures."""
    if not 30 <= interval <= 3600:
        raise ValueError("Use a polling interval from 30 to 3600 seconds.")
    if (
        not subreddits
        or len(subreddits) > 12
        or not all(_SUBREDDIT.fullmatch(name) for name in subreddits)
    ):
        raise ValueError("Choose 1 to 12 subreddit names without the r/ prefix.")
    if model_url:
        validate_endpoint(model_url)
    client = os.getenv("REDDIT_CLIENT_ID")
    secret = os.getenv("REDDIT_CLIENT_SECRET")
    if not client or not secret:
        raise ValueError(
            "Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET for the Reddit worker."
        )
    try:
        praw = importlib.import_module("praw")
    except ImportError:
        raise RuntimeError(
            "Install the boards extra to run the Reddit worker."
        ) from None
    try:
        reddit = praw.Reddit(
            client_id=client,
            client_secret=secret,
            user_agent=os.getenv(
                "REDDIT_USER_AGENT",
                "lct:local-model-board:0.1 (github.com/blackhat-7/llamacpp-tuner)",
            ),
            check_for_updates=False,
        )
        reddit.read_only = True
    except Exception:
        raise RuntimeError("Cannot initialize the read-only Reddit client.") from None
    delay = interval
    while True:
        try:
            _poll(database, reddit, subreddits, model_url)
            delay = interval
        except RuntimeError as exc:
            if once:
                raise
            _LOG.warning("%s Retrying later.", exc)
            delay = min(3600, delay * 2)
        if once:
            return
        time.sleep(delay)
