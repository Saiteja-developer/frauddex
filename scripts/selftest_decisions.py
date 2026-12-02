"""Checks analyst decisions and the waiting-for-review list, on throw-away databases.   python scripts/selftest_decisions.py"""
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
tmp = Path(tempfile.mkdtemp())
os.environ["FRAUDDEX_USERS_DB"] = str(tmp / "users.db")
os.environ["FRAUDDEX_DB"] = str(tmp / "claims.db")

from src.db.connection import claims_db  # noqa: E402
from src.services import audit, auth, records  # noqa: E402


def expect(label, fn, exc):
    try:
        fn()
    except exc as e:
        print(f"  ok   {label}: {e}")
        return
    raise SystemExit(f"FAILED: {label} should have raised {exc.__name__}")


class FakeModel:
    threshold = 0.59

    def explain(self, row, k=6):
        return pd.DataFrame({"feature": ["amt"], "value": [5000.0], "effect": [0.21]})


RULES = [{"id": "C09", "name": "Rushed and expensive"}]
X = pd.DataFrame([{"amt": 5000.0}])


def result(flagged, risk):
    r = pd.DataFrame([{"ml_probability": 0.8, "rule_score": 1.0, "final_risk": risk, "flagged": int(flagged), "hard_stop": 0, "rules_fired": ""}])
    r.attrs["flags"] = pd.DataFrame([{"C09": int(flagged)}])
    return r


def save(actor, pid, name, pol, flagged, risk):
    form = {"Claim_Amount": 1000.0, "Claim_Submission_Date": date(2026, 12, 1)}
    return records.save_scored_claim(actor, {"patient_id": pid, "name": name, "policy_number": pol}, "", "", form,
                                     X, result(flagged, risk), RULES, FakeModel(), "claim_default@test")["claim_id"]


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")

hi = save(analyst, "P001", "Meera Iyer", "POL-1001", True, 0.91)
lo = save(analyst, "P002", "Ravi Kumar", "POL-1002", True, 0.62)
ok = save(analyst, "P003", "Sana Khan", "POL-1003", False, 0.10)

waiting = records.pending_review(analyst)
assert [w["claim_id"] for w in waiting] == [hi, lo], waiting          # only flagged claims, highest risk first
print("  ok   2 flagged claims wait for a decision, highest risk first; the unflagged one is not listed")

records.record_decision(analyst, hi, "Fraud confirmed", "  Amount does not match the hospital bill.  ")
assert [w["claim_id"] for w in records.pending_review(analyst)] == [lo]
h = records.decisions_for(analyst, hi)
assert len(h) == 1 and h[0]["decision"] == "Fraud confirmed" and h[0]["username"] == "asha" and h[0]["remarks"].startswith("Amount does not")
print("  ok   after a decision the claim leaves the waiting list, and the decision shows with who and why")

records.record_decision(admin, hi, "Escalate for review", "Needs a second opinion from the audit team.")
h = records.decisions_for(analyst, hi)
assert [x["decision"] for x in h] == ["Escalate for review", "Fraud confirmed"] and h[0]["username"] == "boss"
assert records.latest_decisions(analyst, "P001") == {hi: "Escalate for review"}
assert records.latest_decisions(analyst, "P003") == {ok: None}
print("  ok   a second decision (by an Administrator) is added; the newest counts and the old one stays in the history")

records.record_decision(analyst, ok, "Not fraud", "Model flagged nothing and the papers are in order.")
assert records.decisions_for(analyst, ok)[0]["decision"] == "Not fraud"
print("  ok   an unflagged claim can also get a decision")

expect("unknown decision label", lambda: records.record_decision(analyst, lo, "Maybe", "some reason here"), ValueError)
expect("reason too short", lambda: records.record_decision(analyst, lo, "Not fraud", "ok"), ValueError)
expect("reason empty", lambda: records.record_decision(analyst, lo, "Not fraud", "   "), ValueError)
expect("reason too long", lambda: records.record_decision(analyst, lo, "Not fraud", "x" * 501), ValueError)
expect("claim that does not exist", lambda: records.record_decision(analyst, "NOPE", "Not fraud", "some reason here"), ValueError)
with claims_db() as con:
    con.execute("INSERT INTO claims(claim_id, patient_id, input_json) VALUES ('C-NOSCORE', 'P001', '{}')")
expect("claim with no score", lambda: records.record_decision(analyst, "C-NOSCORE", "Not fraud", "some reason here"), ValueError)
with claims_db() as con:
    assert con.execute("SELECT COUNT(*) FROM analyst_actions").fetchone()[0] == 3
print("  ok   refused decisions leave nothing behind")

with claims_db() as con:                                   # the claim is scored again: the new score has no decision yet
    con.execute("INSERT INTO predictions(claim_id, model_version, ml_probability, rule_score, final_risk, threshold, flagged) "
                "VALUES (?, 'claim_default@v2', 0.9, 1.0, 0.95, 0.59, 1)", (hi,))
assert hi in [w["claim_id"] for w in records.pending_review(analyst)] and records.decisions_for(analyst, hi) == []
print("  ok   if a claim is scored again, the new score waits for its own decision")

details = " ".join(a["detail"] for a in audit.recent(50))
assert "claim_decision" in " ".join(a["action"] for a in audit.recent(50))
assert "hospital bill" not in details and "second opinion" not in details and "Meera" not in details
print("  ok   audit log records the decision but never the reason text or patient name")

auth.set_active(admin, "asha", False)
expect("disabled user cannot decide", lambda: records.record_decision(analyst, lo, "Not fraud", "some reason here"), PermissionError)
expect("disabled user cannot see the waiting list", lambda: records.pending_review(analyst), PermissionError)
print("ALL DECISION CHECKS PASSED")