"""Checks saving a scored claim, on throw-away databases.   python scripts/selftest_records.py"""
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
        return pd.DataFrame({"feature": ["amt", "lag_days"], "value": [5000.0, 2.0], "effect": [0.21, 0.08]})


RULES = [{"id": "C09", "name": "Rushed and expensive"}, {"id": "C01", "name": "Weekend claim"}]
flags = pd.DataFrame([{"C09": 1, "C01": 0}])
res = pd.DataFrame([{"ml_probability": 0.8, "rule_score": 1.2, "final_risk": 0.74, "flagged": 1, "hard_stop": 0,
                     "rules_fired": "C09 Rushed and expensive"}])
res.attrs["flags"] = flags
X = pd.DataFrame([{"amt": 5000.0, "lag_days": 2.0}])
FORM = {"Patient_Age": 44, "Claim_Amount": 5000.0, "Claim_Submission_Date": date(2026, 12, 1), "Diagnosis_Code": "D10",
        "Procedure_Code": "P20", "Provider_Specialty": "Cardiology"}
MODEL = FakeModel()


def save(actor, pid="P001", name="Meera Iyer", pol="POL-1001", claim="", prov="", form=FORM):
    return records.save_scored_claim(actor, {"patient_id": pid, "name": name, "policy_number": pol}, claim, prov, form,
                                     X, res, RULES, MODEL, "claim_default@test")


def count(table):
    with claims_db() as con:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")

out = save(analyst, prov="PR-7")
assert out["claim_id"].startswith("CLM-") and out["prediction_id"] == 1, out
assert (count("patients"), count("claims"), count("predictions"), count("providers")) == (1, 1, 1, 1)
assert count("rule_flags") == 1 and count("feature_effects") == 2          # only the rule that fired is kept
with claims_db() as con:
    c = con.execute("SELECT * FROM claims").fetchone()
assert c["submitted_by"] == "asha" and c["claim_amount"] == 5000.0 and c["submission_date"] == "2026-12-01" and "Cardiology" in c["input_json"]
print("  ok   patient, claim, prediction, fired rule and reasons saved:", out["claim_id"])

out2 = save(analyst, name="  meera   IYER ")
assert out2["claim_id"] != out["claim_id"] and count("patients") == 1 and count("claims") == 2
print("  ok   same patient reused (spacing and capital letters ignored), new claim ID made")

expect("same patient ID, different name", lambda: save(analyst, name="Someone Else"), ValueError)
expect("policy number of another patient", lambda: save(analyst, pid="P002", pol="POL-1001"), ValueError)
assert count("claims") == 2 and count("patients") == 1
save(analyst, claim="C-DUP")
expect("claim ID already used", lambda: save(analyst, pid="P002", name="New Person", pol="POL-2002", claim="C-DUP"), ValueError)
assert count("patients") == 1 and count("claims") == 3
print("  ok   a refused save leaves nothing behind (no half-saved patient)")
expect("missing patient name", lambda: save(analyst, name=""), ValueError)
expect("bad characters in an ID", lambda: save(analyst, pid="P 3;DROP"), ValueError)

auth.set_active(admin, "asha", False)
expect("disabled user cannot save", lambda: save(analyst, pid="P009", name="Zed Zed", pol="POL-9"), PermissionError)
assert count("claims") == 3

details = " ".join(a["detail"] for a in audit.recent(50))
assert "claim_saved" in " ".join(a["action"] for a in audit.recent(50)) and "Meera" not in details and "POL-1001" not in details
print("  ok   audit log has the claim ID but no patient name or policy number")
print("ALL RECORD CHECKS PASSED")