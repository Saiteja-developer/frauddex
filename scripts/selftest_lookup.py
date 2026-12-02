"""Checks searching patients and reading their claims, on throw-away databases.   python scripts/selftest_lookup.py"""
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

from src.db.connection import claims_db, table_names  # noqa: E402
from src.services import auth, records  # noqa: E402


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


RULES = [{"id": "C09", "name": "Rushed and expensive"}]
X = pd.DataFrame([{"amt": 5000.0, "lag_days": 2.0}])


def result(flagged):
    r = pd.DataFrame([{"ml_probability": 0.8 if flagged else 0.1, "rule_score": 1.2 if flagged else 0.0,
                       "final_risk": 0.74 if flagged else 0.12, "flagged": int(flagged), "hard_stop": 0,
                       "rules_fired": "C09 Rushed and expensive" if flagged else ""}])
    r.attrs["flags"] = pd.DataFrame([{"C09": int(flagged)}])
    return r


def save(actor, pid, name, pol, amount, flagged):
    form = {"Claim_Amount": amount, "Claim_Submission_Date": date(2026, 12, 1), "Diagnosis_Code": "D10", "Procedure_Code": "P20"}
    return records.save_scored_claim(actor, {"patient_id": pid, "name": name, "policy_number": pol}, "", "", form,
                                     X, result(flagged), RULES, FakeModel(), "claim_default@test")


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")

c1 = save(analyst, "P001", "Meera Iyer", "POL-1001", 5000.0, True)["claim_id"]
c2 = save(analyst, "P001", "Meera Iyer", "POL-1001", 700.0, False)["claim_id"]
save(analyst, "P002", "Ravi Kumar", "POL-1002", 900.0, False)

assert {r["patient_id"] for r in records.search_patients(analyst, "")} == {"P001", "P002"}
r = records.search_patients(analyst, "P001")
assert len(r) == 1 and r[0]["claims"] == 2 and r[0]["flagged"] == 1, r
assert [x["patient_id"] for x in records.search_patients(analyst, "meera")] == ["P001"]
assert [x["patient_id"] for x in records.search_patients(analyst, "  IYER ")] == ["P001"]
assert [x["patient_id"] for x in records.search_patients(analyst, "1002")] == ["P002"]
print("  ok   found by patient ID, part of a name (any capitals) and part of a policy number")

assert records.search_patients(analyst, "%") == [] and records.search_patients(analyst, "_") == []
assert records.search_patients(analyst, "x' OR '1'='1") == [] and len(table_names()) == 11
print("  ok   %, _ and SQL tricks are treated as plain text")

s = records.patient_summary(analyst, "P001")
assert s["n_claims"] == 2 and s["n_flagged"] == 1 and s["total_amount"] == 5700.0 and s["avg_amount"] == 2850.0, s
assert records.patient_summary(analyst, "NOPE") is None
print("  ok   patient totals: 2 claims, 1 flagged, total 5700, average 2850")

cl = records.patient_claims(analyst, "P001")
assert len(cl) == 2 and {x["claim_id"] for x in cl} == {c1, c2}
by = {x["claim_id"]: x for x in cl}
assert by[c1]["flagged"] == 1 and by[c1]["rules_fired"] == 1 and by[c2]["flagged"] == 0 and by[c2]["rules_fired"] == 0
print("  ok   past claims listed with result and number of rules fired")

d = records.claim_detail(analyst, c1)
assert d["claim"]["patient_name"] == "Meera Iyer" and d["inputs"]["Claim_Amount"] == 5000.0 and "input_json" not in d["claim"]
assert [x["rule_id"] for x in d["rules"]] == ["C09"] and [x["feature_name"] for x in d["effects"]] == ["amt", "lag_days"]
assert d["prediction"]["final_risk"] == 0.74 and d["prediction"]["model_version"] == "claim_default@test"
assert records.claim_detail(analyst, c2)["rules"] == [] and records.claim_detail(analyst, "NOPE") is None
print("  ok   claim detail: values entered, result, fired rule and model reasons")

with claims_db() as con:                                   # a claim saved without a score must still open
    con.execute("INSERT INTO claims(claim_id, patient_id, input_json) VALUES ('C-NOSCORE', 'P002', '{}')")
assert records.claim_detail(analyst, "C-NOSCORE")["prediction"] is None
assert any(x["claim_id"] == "C-NOSCORE" and x["final_risk"] is None for x in records.patient_claims(analyst, "P002"))
print("  ok   a claim with no score opens without error")

auth.set_active(admin, "asha", False)
expect("disabled user cannot search", lambda: records.search_patients(analyst, "P001"), PermissionError)
expect("disabled user cannot open a claim", lambda: records.claim_detail(analyst, c1), PermissionError)
print("ALL LOOKUP CHECKS PASSED")