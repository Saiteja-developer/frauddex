"""Audit log: who did what and when.  Never write passwords or patient data here."""
from .store import db, now


def log(username, action, detail=""):
    with db() as con:
        con.execute("INSERT INTO audit(ts, username, action, detail) VALUES (?,?,?,?)", (now(), username or "?", action, detail))


def recent(limit=500):
    with db() as con:
        rows = con.execute("SELECT ts, username, action, detail FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]