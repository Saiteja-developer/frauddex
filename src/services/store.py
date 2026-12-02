"""Small SQLite file for logins and the audit log.  Kept apart from the Phase 2 claims database.
The file (test/frauddex_users.db) is git-ignored because *.db is in .gitignore."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from ..config import USERS_DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL COLLATE NOCASE,
  full_name TEXT NOT NULL DEFAULT '',
  role TEXT NOT NULL CHECK(role IN ('analyst','admin')),
  pw_hash TEXT NOT NULL,
  must_change INTEGER NOT NULL DEFAULT 1,
  active INTEGER NOT NULL DEFAULT 1,
  failed_logins INTEGER NOT NULL DEFAULT 0,
  locked_until TEXT,
  created_at TEXT NOT NULL,
  last_login TEXT
);
CREATE TABLE IF NOT EXISTS audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  username TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT ''
);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def db():
    USERS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(USERS_DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()