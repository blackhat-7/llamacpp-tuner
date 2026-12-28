"""Short transactions shared by community discovery and benchmark submissions."""

import importlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _postgres(database: str | Path) -> bool:
    return str(database).startswith(("postgres://", "postgresql://"))


class DB:
    """Short transactions. Neither network calls nor inference hold a write lock."""

    def __init__(self, database: str | Path) -> None:
        self.postgres = _postgres(database)
        self.conn: Any
        if self.postgres:
            try:
                driver = importlib.import_module("psycopg")
            except ImportError:
                raise RuntimeError(
                    "Install the boards extra to use PostgreSQL."
                ) from None
            self.conn = driver.connect(str(database), connect_timeout=5)
        else:
            self.conn = sqlite3.connect(database, timeout=5)

    def execute(self, sql: str, *values: Any) -> Any:
        if self.postgres:
            sql = sql.replace("?", "%s")
        return self.conn.execute(sql, values)


@contextmanager
def database(database: str | Path, *, create: bool = False) -> Iterator[DB]:
    try:
        if create and not _postgres(database):
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        db = DB(database)
        try:
            yield db
            db.conn.commit()
        finally:
            db.conn.close()
    except (RuntimeError, ValueError):
        raise
    except Exception:
        # Connection errors may include passwords. The only public diagnostic is generic.
        raise RuntimeError(
            "Cannot access board storage. Check the database settings."
        ) from None
