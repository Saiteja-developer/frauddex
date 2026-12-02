"""Checks editing the History rules (an Administrator task) on throw-away files.   python scripts/selftest_history_rules.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
tmp = Path(tempfile.mkdtemp())
os.environ["FRAUDDEX_USERS_DB"] = str(tmp / "t.db")

from src.rules import engine as RE  # noqa: E402
from src.services import auth, history, rulebook, ruleedit  # noqa: E402

RE.CONFIGS = tmp                              # rules are written to a temp folder, not to your config/
ruleedit.BACKUP_DIR = tmp / "rule_backups"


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

# ---- the rule set exists and its shipped rules are valid as they are
assert rulebook.RULE_SETS == ("provider", "claim", "history") and rulebook.LABEL["history"] == "History rules"
df = ruleedit.current_table("history")
assert len(df) == 12 and set(df["id"]) == {f"H{i:02d}" for i in range(1, 13)}
rules, problems, _ = ruleedit.check("history", df)
assert not problems, problems
assert ruleedit.impact("history", rules) is None
print("  ok   the 12 shipped history rules pass the editor's checks, and no held-out test is offered for them")

# ---- the same checks as for other rule sets
bad = df.copy(); bad.loc[0, "condition"] = "made_up_feature >= 1"
assert any("unknown feature" in p for p in ruleedit.check("history", bad)[1])
bad = df.copy(); bad.loc[1, "id"] = "H01"
assert any("duplicate" in p for p in ruleedit.check("history", bad)[1])
clash = df.copy(); clash.loc[2, "id"] = "C01"                          # C01 belongs to the claim rules, which are scored together with these
assert any("already used in the claim rules" in p for p in ruleedit.check("history", clash)[1])
claim_df = ruleedit.current_table("claim"); claim_df.loc[0, "id"] = "H01"
assert any("already used in the history rules" in p for p in ruleedit.check("claim", claim_df)[1])
print("  ok   unknown feature names, duplicate IDs and IDs that clash with the claim rules are caught")

# ---- only an Administrator may change them, and only known rule sets
good = df.copy(); good.loc[good["id"] == "H02", "severity"] = 0.75
expect("analyst cannot save history rules", lambda: ruleedit.save(analyst, "history", good), PermissionError)
expect("analyst cannot reset history rules", lambda: ruleedit.reset(analyst, "history"), PermissionError)
expect("unknown rule set (save)", lambda: ruleedit.save(admin, "../x", good), ValueError)
expect("unknown rule set (reset)", lambda: ruleedit.reset(admin, "nope"), ValueError)
expect("unknown rule set (restore)", lambda: ruleedit.restore(admin, "nope", "nope_20260101_000000_000000.json"), ValueError)

# ---- save, back up, reset, restore
d = ruleedit.save(admin, "history", good)
assert list(d["ID"]) == ["H02"] and "0.5 -> 0.75" in d.iloc[0]["Details"], d
assert next(r for r in RE.load_rules("history") if r["id"] == "H02")["severity"] == 0.75
assert len(ruleedit.list_backups("history")) == 1 and not ruleedit.list_backups("claim")
ruleedit.reset(admin, "history")
assert next(r for r in RE.load_rules("history") if r["id"] == "H02")["severity"] == 0.5
newest = ruleedit.list_backups("history")[0][0]
ruleedit.restore(admin, "history", newest)
assert next(r for r in RE.load_rules("history") if r["id"] == "H02")["severity"] == 0.75
print("  ok   an Administrator can change a history rule; a backup is kept; reset and restore work")

# ---- a change reaches the scoring step: switching H01 off stops it firing
dup = history.frame({**history.neutral(), "duplicate_claim": 1.0})
assert "H01" in RE.evaluate(RE.load_rules("history"), dup, {}).columns and RE.evaluate(RE.load_rules("history"), dup, {})["H01"].iloc[0] == 1
off = ruleedit.current_table("history"); off.loc[off["id"] == "H01", "enabled"] = False
ruleedit.save(admin, "history", off)
assert "H01" not in RE.evaluate(RE.load_rules("history"), dup, {}).columns
print("  ok   a duplicate claim fires H01; once an Administrator switches H01 off it no longer does")

print("\nALL HISTORY RULE CHECKS PASSED")