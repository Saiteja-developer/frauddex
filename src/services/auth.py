"""Accounts, passwords and roles.  Every function that changes something checks the role itself,
so the rules hold even if someone reaches a page they should not see."""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta

from ..config import SETTINGS
from . import audit
from .store import db, now

ROLES = ("analyst", "admin")
ROLE_LABEL = {"analyst": "Analyst", "admin": "Administrator"}

_APP = SETTINGS.get("app", {})
MAX_FAILS = _APP.get("max_failed_logins", 5)
LOCK_MINUTES = _APP.get("lockout_minutes", 15)
MIN_LEN = _APP.get("min_password_length", 8)
_ITER = 200_000
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")


# ---------------------------------------------------------------- passwords
def hash_password(pw):
    salt = os.urandom(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, _ITER)
    return f"pbkdf2_sha256${_ITER}${salt.hex()}${h.hex()}"


def verify_password(pw, stored):
    try:
        _, it, salt, h = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), bytes.fromhex(salt), int(it))
        return hmac.compare_digest(calc.hex(), h)
    except Exception:
        return False


_DUMMY = hash_password("placeholder-so-unknown-users-take-the-same-time")


def _check_password(pw, username=""):
    if len(pw) < MIN_LEN:
        raise ValueError(f"Password must be at least {MIN_LEN} characters.")
    if not (any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw)):
        raise ValueError("Password must contain letters and at least one number.")
    if username and pw.lower() == username.lower():
        raise ValueError("Password must not be the same as the username.")


# ---------------------------------------------------------------- reading
def _clean(r):
    d = dict(r)
    d.pop("pw_hash", None)
    d["active"] = bool(d["active"])
    d["must_change"] = bool(d["must_change"])
    return d


def get_user(username):
    with db() as con:
        r = con.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    return _clean(r) if r else None


def has_users():
    with db() as con:
        return con.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0


def _need_admin(actor):
    """Re-reads the actor from the database, so a disabled or demoted Administrator loses power at once."""
    fresh = get_user((actor or {}).get("username", ""))
    if not fresh or not fresh["active"] or fresh["role"] != "admin":
        raise PermissionError("Administrator access is required.")
    return fresh


def list_users(actor):
    _need_admin(actor)
    with db() as con:
        return [_clean(r) for r in con.execute("SELECT * FROM users ORDER BY role, username")]


def _active_admins(con):
    return con.execute("SELECT COUNT(*) FROM users WHERE role='admin' AND active=1").fetchone()[0]


# ---------------------------------------------------------------- creating
def _insert(username, full_name, role, password, must_change):
    username = (username or "").strip()
    if not _USERNAME.match(username):
        raise ValueError("Username must be 3 to 30 characters: letters, numbers, dot, dash or underscore.")
    if role not in ROLES:
        raise ValueError("Role must be Analyst or Administrator.")
    _check_password(password, username)
    try:
        with db() as con:
            con.execute("INSERT INTO users(username, full_name, role, pw_hash, must_change, created_at) VALUES (?,?,?,?,?,?)",
                        (username, (full_name or "").strip(), role, hash_password(password), int(must_change), now()))
    except sqlite3.IntegrityError:
        raise ValueError("That username already exists.")
    return username


def create_first_admin(username, full_name, password):
    """Only works while there are no users at all (first run)."""
    if has_users():
        raise PermissionError("Setup is already done.")
    u = _insert(username, full_name, "admin", password, must_change=False)
    audit.log(u, "first_admin_created")


def create_user(actor, username, full_name, role, temp_password):
    admin = _need_admin(actor)
    u = _insert(username, full_name, role, temp_password, must_change=True)
    audit.log(admin["username"], "user_created", f"{u} as {role}")


# ---------------------------------------------------------------- login
def login(username, password):
    """Returns (user, None) on success or (None, message) on failure."""
    username = (username or "").strip()
    with db() as con:
        r = con.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    generic = "Wrong username or password."
    if r is None:
        verify_password(password or "", _DUMMY)
        audit.log(username, "login_failed", "unknown user")
        return None, generic
    if r["locked_until"] and datetime.fromisoformat(r["locked_until"]) > datetime.now():
        until = datetime.fromisoformat(r["locked_until"]).strftime("%H:%M")
        return None, f"Too many failed attempts. Try again after {until}."
    if not verify_password(password or "", r["pw_hash"]):
        fails = r["failed_logins"] + 1
        lock = None
        if fails >= MAX_FAILS:
            lock = (datetime.now() + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds")
            fails = 0
        with db() as con:
            con.execute("UPDATE users SET failed_logins=?, locked_until=? WHERE id=?", (fails, lock, r["id"]))
        audit.log(username, "login_failed", "account locked" if lock else "wrong password")
        return None, (f"Too many failed attempts. The account is locked for {LOCK_MINUTES} minutes." if lock else generic)
    if not r["active"]:
        return None, "This account is disabled. Ask an Administrator."
    with db() as con:
        con.execute("UPDATE users SET failed_logins=0, locked_until=NULL, last_login=? WHERE id=?", (now(), r["id"]))
    audit.log(username, "login")
    return get_user(username), None


def change_password(username, old, new):
    with db() as con:
        r = con.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if r is None or not verify_password(old or "", r["pw_hash"]):
        raise ValueError("The current password is wrong.")
    if new == old:
        raise ValueError("The new password must be different from the current one.")
    _check_password(new, username)
    with db() as con:
        con.execute("UPDATE users SET pw_hash=?, must_change=0 WHERE id=?", (hash_password(new), r["id"]))
    audit.log(username, "password_changed")


# ---------------------------------------------------------------- Administrator actions
def reset_password(actor, target, temp_password):
    admin = _need_admin(actor)
    _check_password(temp_password, target)
    with db() as con:
        n = con.execute("UPDATE users SET pw_hash=?, must_change=1, failed_logins=0, locked_until=NULL WHERE username=?",
                        (hash_password(temp_password), target)).rowcount
    if not n:
        raise ValueError("User not found.")
    audit.log(admin["username"], "password_reset", target)


def set_active(actor, target, active):
    admin = _need_admin(actor)
    if target.lower() == admin["username"].lower():
        raise ValueError("You cannot disable your own account.")
    with db() as con:
        t = con.execute("SELECT * FROM users WHERE username=?", (target,)).fetchone()
        if t is None:
            raise ValueError("User not found.")
        if t["role"] == "admin" and t["active"] and not active and _active_admins(con) <= 1:
            raise ValueError("At least one active Administrator must remain.")
        con.execute("UPDATE users SET active=? WHERE id=?", (int(active), t["id"]))
    audit.log(admin["username"], "user_enabled" if active else "user_disabled", target)


def set_role(actor, target, role):
    admin = _need_admin(actor)
    if role not in ROLES:
        raise ValueError("Role must be Analyst or Administrator.")
    if target.lower() == admin["username"].lower():
        raise ValueError("You cannot change your own role.")
    with db() as con:
        t = con.execute("SELECT * FROM users WHERE username=?", (target,)).fetchone()
        if t is None:
            raise ValueError("User not found.")
        if t["role"] == "admin" and t["active"] and role != "admin" and _active_admins(con) <= 1:
            raise ValueError("At least one active Administrator must remain.")
        con.execute("UPDATE users SET role=? WHERE id=?", (role, t["id"]))
    audit.log(admin["username"], "role_changed", f"{target} -> {role}")


    

# ---------------------------------------------------------------- more Administrator helpers
def require_admin(actor):
    """Other services call this first.  Returns the Administrator's fresh record or raises PermissionError."""
    return _need_admin(actor)


def generate_password():
    """A random temporary password that passes the password rules."""
    while True:
        pw = secrets.token_urlsafe(9)
        try:
            _check_password(pw)
            return pw
        except ValueError:
            continue


def unlock(actor, target):
    admin = _need_admin(actor)
    with db() as con:
        n = con.execute("UPDATE users SET failed_logins=0, locked_until=NULL WHERE username=?", (target,)).rowcount
    if not n:
        raise ValueError("User not found.")
    audit.log(admin["username"], "account_unlocked", target)


def list_audit(actor, limit=1000):
    _need_admin(actor)
    return audit.recent(limit)