"""Checks the CSV and claim report downloads, on throw-away databases.   python scripts/selftest_reports.py"""
import csv
import io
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

from src.rules import engine as RE  # noqa: E402
from src.services import audit, auth, records, reports  # noqa: E402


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


RULE = next(r for r in RE.load_rules("claim") if r["id"] == "C09")
RULES = [{"id": RULE["id"], "name": RULE["name"]}]
X = pd.DataFrame([{"amt": 5000.0}])


def result(flagged, risk):
    r = pd.DataFrame([{"ml_probability": 0.8, "rule_score": 1.0, "final_risk": risk, "flagged": int(flagged), "hard_stop": 0, "rules_fired": ""}])
    r.attrs["flags"] = pd.DataFrame([{RULE["id"]: int(flagged)}])
    return r


def save(actor, pid, name, pol, flagged, risk):
    form = {"Claim_Amount": 1000.0, "Claim_Submission_Date": date(2026, 12, 1), "Diagnosis_Code": "I25.10", "Procedure_Code": 99213}
    return records.save_scored_claim(actor, {"patient_id": pid, "name": name, "policy_number": pol}, "", "PRV1", form,
                                     X, result(flagged, risk), RULES, FakeModel(), "claim_default@test")["claim_id"]


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")

# ---- the cell guard
for bad in ("=1+1", "+1", "-1", "@SUM(A1)", "\tx"):
    assert reports._cell(bad) == "'" + bad, bad
assert reports._cell("Meera") == "Meera" and reports._cell(12.5) == 12.5 and reports._cell(None) == "" and reports._cell(-3) == -3
print("  ok   text starting with = + - @ gets a quote in front; normal text and numbers are left alone")

# ---- data with hostile typed text
evil_name = "=HYPERLINK(\"http://x\",\"hi\")"
nasty_name = "<script>alert(1)</script>"
a = save(analyst, "P001", evil_name, "POL-1", True, 0.91)
b = save(analyst, "P001", evil_name, "POL-1", False, 0.10)
n = save(analyst, "P002", nasty_name, "POL-2", True, 0.80)
records.record_decision(analyst, a, "Fraud confirmed", "Looks wrong <img src=x onerror=alert(1)> & more")
records.record_decision(admin, a, "Escalate for review", "Second opinion needed.")

# ---- patient CSV
fname, data = reports.patient_csv(analyst, "P001")
assert fname == "patient_P001_claims.csv", fname
text = data.decode("utf-8-sig")
assert data.startswith(b"\xef\xbb\xbf")
rows = list(csv.reader(io.StringIO(text)))
assert rows[0] == reports.CSV_HEAD and len(rows) == 3, rows
by = {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}
assert set(by) == {a, b}
assert by[a]["Patient name"].startswith("'="), by[a]["Patient name"]            # the formula cannot run
assert by[a]["Result"] == "Flagged" and by[b]["Result"] == "Not flagged"
assert by[a]["Decision"] == "Escalate for review" and by[b]["Decision"] == ""
assert by[a]["Rules fired"] == "1" and by[a]["Provider"] == "PRV1" and by[a]["Amount"] == "1000.0"
print("  ok   CSV has one row per claim, the right columns, the newest decision, and a formula-looking name is made safe")

expect("unknown patient", lambda: reports.patient_csv(analyst, "NOPE"), ValueError)

# ---- claim report
fname, data = reports.claim_report_html(analyst, a)
assert fname == f"claim_{a}_report.html", fname
page = data.decode("utf-8")
assert page.startswith("<!DOCTYPE html>") and f"Claim report: {a}" in page
assert "Flagged for analyst review" in page and "0.910" in page and "POL-1" in page
assert RULE["id"] in page and RULE["name"] in page and RULE["description"][:30].replace("&", "&amp;") in page
assert "Escalate for review" in page and "Fraud confirmed" in page and "Second opinion needed." in page
assert page.index("Escalate for review") < page.index("Fraud confirmed")          # newest first
print("  ok   the report shows patient, claim, result, fired rule with its description, and both decisions newest first")

assert "<img" not in page and "onerror=alert(1)>" not in page and "&lt;img src=x onerror=alert(1)&gt; &amp; more" in page
assert "<script" not in page
_, data2 = reports.claim_report_html(analyst, n)
page2 = data2.decode("utf-8")
assert "<script" not in page2 and "&lt;script&gt;alert(1)&lt;/script&gt;" in page2
print("  ok   typed text (reasons, names) is escaped, so it cannot add tags or scripts to the report")

_, data3 = reports.claim_report_html(admin, b)
assert "Not flagged" in data3.decode("utf-8") and "No decision has been recorded" in data3.decode("utf-8")
print("  ok   an unflagged claim with no decision also works, and the Administrator can download too")

expect("unknown claim", lambda: reports.claim_report_html(analyst, "CLM-NOPE"), ValueError)

# ---- audit and permissions
reports.log_download(analyst, "claim_report", a)
reports.log_download(analyst, "patient_csv", "P001")
rec = [r for r in audit.recent() if r["action"] == "report_downloaded"]
assert {r["detail"] for r in rec} == {f"claim_report {a}", "patient_csv P001"} and all(r["username"] == "asha" for r in rec), rec
dump = " ".join(f"{r['username']} {r['action']} {r['detail']}" for r in audit.recent())
assert "Meera" not in dump and "Second opinion" not in dump and "HYPERLINK" not in dump
print("  ok   downloads are logged with the ID only; no names or reasons reach the audit log")

auth.set_active(admin, "asha", False)
expect("disabled user builds a report", lambda: reports.claim_report_html(analyst, a), PermissionError)
expect("disabled user builds a CSV", lambda: reports.patient_csv(analyst, "P001"), PermissionError)
before = len(audit.recent())
reports.log_download(analyst, "claim_report", a)
assert len(audit.recent()) == before
print("  ok   a disabled account cannot build reports and writes no audit entries")

print("\nALL REPORT CHECKS PASSED")