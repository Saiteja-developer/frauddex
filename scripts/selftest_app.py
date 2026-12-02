"""Checks logins, roles and lockout on a throw-away database.   python scripts/selftest_app.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["FRAUDDEX_USERS_DB"] = str(Path(tempfile.mkdtemp()) / "t.db")

from src.services import audit, auth  # noqa: E402


def expect(label, fn, exc):
    try:
        fn()
    except exc as e:
        print(f"  ok   {label}: {e}")
        return
    raise SystemExit(f"FAILED: {label} should have raised {exc.__name__}")


assert not auth.has_users()
auth.create_first_admin("boss", "Main Admin", "Strong123")
expect("second first-run setup is refused", lambda: auth.create_first_admin("x1x", "", "Strong123"), PermissionError)
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")
print("  ok   accounts created")
expect("analyst cannot create users", lambda: auth.create_user(analyst, "bob", "", "analyst", "Temp12345"), PermissionError)
expect("analyst cannot list users", lambda: auth.list_users(analyst), PermissionError)
expect("weak password refused", lambda: auth.create_user(admin, "bob", "", "analyst", "short"), ValueError)
expect("duplicate username refused", lambda: auth.create_user(admin, "ASHA", "", "analyst", "Temp12345"), ValueError)
expect("admin cannot disable self", lambda: auth.set_active(admin, "boss", False), ValueError)
expect("admin cannot demote self", lambda: auth.set_role(admin, "boss", "analyst"), ValueError)
u, err = auth.login("asha", "Temp12345")
assert u and u["must_change"] and u["role"] == "analyst", err
auth.change_password("asha", "Temp12345", "NewPass456")
assert not auth.get_user("asha")["must_change"]
print("  ok   login and forced password change")
assert auth.login("asha", "wrong")[0] is None and auth.login("nobody", "x")[0] is None
for _ in range(auth.MAX_FAILS):
    auth.login("asha", "wrong")
u, err = auth.login("asha", "NewPass456")
assert u is None and ("Try again" in err or "locked" in err), err
print("  ok   lockout:", err)
auth.reset_password(admin, "asha", "Fresh7890")
assert auth.login("asha", "Fresh7890")[0] is not None
auth.set_role(admin, "asha", "admin")
auth.set_role(auth.get_user("boss"), "asha", "analyst")
auth.set_active(admin, "asha", False)
u, err = auth.login("asha", "Fresh7890")
assert u is None and "disabled" in err
other = auth.get_user("boss")
auth.create_user(other, "ravi", "Ravi", "admin", "Temp12345")
auth.set_active(other, "ravi", False)
print("  ok   role changes, disable, reset")
print("  last audit entries:", [a["action"] for a in audit.recent(5)])
print("ALL APP CHECKS PASSED")