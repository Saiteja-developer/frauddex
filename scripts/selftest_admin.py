"""Checks the Administrator tools (rule editing, backups, model choice) on throw-away files.   python scripts/selftest_admin.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
tmp = Path(tempfile.mkdtemp())
os.environ["FRAUDDEX_USERS_DB"] = str(tmp / "t.db")

from src.rules import engine as RE  # noqa: E402
from src.services import auth, ruleedit  # noqa: E402

RE.CONFIGS = tmp                              # rules are written to a temp folder, not to your config/
ruleedit.BACKUP_DIR = tmp / "rule_backups"
ruleedit.features_for = lambda level: None    # no trained model needed for this test


def expect(label, fn, exc):
    try:
        fn()
    except exc as e:
        print(f"  ok   {label}: {str(e)[:90]}")
        return
    raise SystemExit(f"FAILED: {label} should have raised {exc.__name__}")


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")

df = ruleedit.current_table("claim")
assert len(df) == 12
expect("analyst cannot save rules", lambda: ruleedit.save(analyst, "claim", df), PermissionError)
expect("analyst cannot reset rules", lambda: ruleedit.reset(analyst, "claim"), PermissionError)
expect("no changes", lambda: ruleedit.save(admin, "claim", df), ValueError)

bad = df.copy(); bad.loc[0, "condition"] = "amt >>> 5"
rules, problems, _ = ruleedit.check("claim", bad); assert problems; print("  ok   bad condition found:", problems[0][:70])
bad = df.copy(); bad.loc[1, "id"] = df.loc[0, "id"]
assert any("duplicate" in p for p in ruleedit.check("claim", bad)[1]); print("  ok   duplicate id found")
bad = df.copy(); bad.loc[2, "severity"] = 9
assert any("severity" in p for p in ruleedit.check("claim", bad)[1]); print("  ok   severity range checked")

good = df.copy()
good.loc[0, "severity"] = 2.5
good.loc[1, "enabled"] = False
good.loc[len(good)] = [True, "C99", "Test rule", "Timing", 1.0, False, "lag_days < 2 AND amt > p90", "A test rule"]
d = ruleedit.save(admin, "claim", good)
print("  ok   saved:", d["Change"].tolist())
assert len(RE.load_rules("claim")) == 13 and RE.load_rules("claim")[0]["severity"] == 2.5
assert len(ruleedit.list_backups("claim")) == 1
ruleedit.reset(admin, "claim"); assert len(RE.load_rules("claim")) == 12
assert len(ruleedit.list_backups("claim")) == 2
newest, oldest = ruleedit.list_backups("claim")[0][0], ruleedit.list_backups("claim")[-1][0]
ruleedit.restore(admin, "claim", newest); assert len(RE.load_rules("claim")) == 13
ruleedit.restore(admin, "claim", oldest); assert len(RE.load_rules("claim")) == 12
print("  ok   reset and restore both ways")
expect("restore rejects odd file names", lambda: ruleedit.restore(admin, "claim", "..\\..\\x.json"), ValueError)
pw = auth.generate_password(); auth._check_password(pw); print("  ok   generated password passes the rules")
print("ALL ADMIN CHECKS PASSED")