"""Connection to the claims database.  Use it like this:

    from src.db.connection import claims_db
    with claims_db() as con:
        con.execute("INSERT ...", (...))      # saved when the block ends, undone if it fails

The tables are created automatically the first time it is used.  The file is test/frauddex.db (see DB_PATH in src/config.py).
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ..config import DB_PATH

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_READY = set()          # database files whose tables were already checked in this run


def ensure_schema(path=None):
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        con.commit()
    finally:
        con.close()
    _READY.add(str(path))


@contextmanager
def claims_db():
    path = Path(DB_PATH)
    if str(path) not in _READY:
        ensure_schema(path)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def table_names():
    with claims_db() as con:
        return [r["name"] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]