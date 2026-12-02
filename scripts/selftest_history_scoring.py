"""Checks that history rules reach the score, are saved with the claim, and never change the ML part.
Uses a small stand-in model on made-up data, and throw-away databases.   python scripts/selftest_history_scoring.py"""
import os
import re
import sys
import tempfile
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")          # the stand-in model does not need to converge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
tmp = Path(tempfile.mkdtemp())
os.environ["FRAUDDEX_USERS_DB"] = str(tmp / "users.db")
os.environ["FRAUDDEX_DB"] = str(tmp / "claims.db")

from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.db.connection import claims_db  # noqa: E402
from src.features.claim_features import CAT_COLS, ClaimPrep  # noqa: E402
from src.modeling.pipeline import FeaturePipeline, FraudModel  # noqa: E402
from src.rules import engine as RE  # noqa: E402
from src.services import auth, history, records, scoring  # noqa: E402


def expect(label, fn, exc):
    try:
        fn()
    except exc as e:
        print(f"  ok   {label}: {e}")
        return
    raise SystemExit(f"FAILED: {label} should have raised {exc.__name__}")


# ---- a small stand-in model built the same way as the real one (same feature builder, same FraudModel class)
rng = np.random.default_rng(1)
n = 400
train = pd.DataFrame({
    "Patient_Age": rng.integers(18, 90, n), "Patient_Gender": rng.choice(["Female", "Male"], n), "Claim_Amount": rng.gamma(3, 300, n),
    "Days_Between_Service_and_Claim": rng.integers(0, 30, n), "Number_of_Claims_Per_Provider_Monthly": rng.integers(40, 100, n),
    "Length_of_Stay": rng.integers(0, 6, n), "Chronic_Condition_Flag": rng.integers(0, 2, n), "Prior_Visits_12m": rng.integers(0, 8, n),
    "Claim_Submission_Date": pd.date_range("2025-01-01", periods=n).astype(str),
    "Diagnosis_Code": rng.choice(["I25.10", "E11.9"], n), "Procedure_Code": rng.choice(["99213", "93000"], n),
    "Insurance_Type": rng.choice(["Medicaid", "Self-Pay"], n), "Provider_Specialty": rng.choice(["Cardiology", "General Practice"], n),
    "Patient_State": rng.choice(["NY", "IL"], n), "Visit_Type": rng.choice(["Inpatient", "Outpatient"], n)})
prep = ClaimPrep().fit(train)
Xt = prep.transform(train)
y = (Xt["amt"] > Xt["amt"].median()).astype(int)
lr = LogisticRegression(max_iter=500).fit(Xt, y)
pipe = FeaturePipeline(list(Xt.columns), RE.make_ref_quantiles(Xt), Xt.median().to_dict(), [], False, None)
model = FraudModel("standin", "claim", pipe, {"lr": lr}, ["lr"], None, 0.1, 0.59, 4.0, {"prep": prep, "rules": []}, {})

claim_rules = RE.load_rules("claim")
hist_rules = RE.load_rules("history")
RULES = claim_rules + hist_rules
assert not next(r for r in hist_rules if r["id"] == "H12")["enabled"]
assert next(r for r in hist_rules if r["id"] == "H10")["conditions"][0]["value"] == 0.2


def raw_claim(day, amount=1000.0, lag=5, proc="99213"):
    return pd.DataFrame([{"Patient_Age": 50, "Patient_Gender": "Female", "Claim_Amount": amount, "Days_Between_Service_and_Claim": lag,
                          "Number_of_Claims_Per_Provider_Monthly": 60, "Length_of_Stay": 1, "Chronic_Condition_Flag": 0, "Prior_Visits_12m": 3,
                          "Claim_Submission_Date": day, "Diagnosis_Code": "I25.10", "Procedure_Code": proc, "Insurance_Type": "Medicaid",
                          "Provider_Specialty": "Cardiology", "Patient_State": "NY", "Visit_Type": "Outpatient"}])


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")
TODAY = date(2026, 12, 1)


def run(raw, pid, prov, save=True, rules=RULES, use_history=True):
    """Does what the Score a claim page does for one claim."""
    extra = hv = None
    if use_history and (pid or prov):
        hv = history.features(analyst, pid, f"POL-{pid}", prov, raw.iloc[0].to_dict())
        extra = history.frame(hv)
    X, res, _ = scoring.score(model, raw, rules, extra)
    saved = None
    if save:
        saved = records.save_scored_claim(analyst, {"patient_id": pid, "name": f"Patient {pid}", "policy_number": f"POL-{pid}"}, "", prov,
                                          raw.iloc[0].to_dict(), X, res, rules, model, "standin@test")
    return X, res, saved


# ---- 1. no history yet: the result is exactly what the claim rules alone give
raw = raw_claim(TODAY)
_, base, _ = run(raw, "", "", save=False, rules=claim_rules, use_history=False)
_, withh, _ = run(raw, "P1", "PRV1", save=False)
assert (base[["ml_probability", "rule_score", "final_risk", "flagged"]].to_numpy() == withh[["ml_probability", "rule_score", "final_risk", "flagged"]].to_numpy()).all()
assert not re.search(r"\bH\d\d\b", str(withh.iloc[0]["rules_fired"]))
print("  ok   a patient with no saved history scores exactly the same as before history rules existed")

# ---- 2. save one claim, then the same claim again: H01 and H02 fire, the ML probability does not move
_, first, s1 = run(raw, "P1", "PRV1")
X2, second, s2 = run(raw, "P1", "PRV1")
assert first.iloc[0]["ml_probability"] == second.iloc[0]["ml_probability"]                       # the model never sees history
assert "H01 Duplicate claim" in second.iloc[0]["rules_fired"] and "H02" in second.iloc[0]["rules_fired"]
assert second.iloc[0]["rule_score"] > first.iloc[0]["rule_score"] and second.iloc[0]["final_risk"] > first.iloc[0]["final_risk"]
assert "H01" not in first.iloc[0]["rules_fired"]
print("  ok   saving a claim and entering it again fires H01 and H02, raises the rule score, and leaves the ML probability unchanged")

# ---- 3. the fired history rules are stored with the saved claim
with claims_db() as con:
    stored = {r["rule_id"] for r in con.execute(
        "SELECT rule_id FROM rule_flags WHERE prediction_id = (SELECT MAX(prediction_id) FROM predictions WHERE claim_id = ?)", (s2["claim_id"],))}
assert {"H01", "H02"} <= stored, stored
det = records.claim_detail(analyst, s2["claim_id"])
assert {"H01", "H02"} <= {r["rule_id"] for r in det["rules"]}
print("  ok   the history rules that fired are saved with the claim and show up when it is opened again")

# ---- 4. provider history reaches the rules: a claim far above the provider's usual amount fires H08
for i in range(12):
    run(raw_claim(TODAY - timedelta(days=3 + i), amount=100.0, lag=0), f"Z{i}", "PRVB")
_, big, _ = run(raw_claim(TODAY, amount=500.0, lag=0), "ZNEW", "PRVB", save=False)
assert "H08" in big.iloc[0]["rules_fired"], big.iloc[0]["rules_fired"]
_, normal, _ = run(raw_claim(TODAY, amount=110.0, lag=0), "ZNEW", "PRVB", save=False)
assert "H08" not in normal.iloc[0]["rules_fired"]
print("  ok   a claim 5 times the provider's usual amount fires H08; a normal one does not")

# ---- 5. a switched-off rule stays off, and an uploaded file (no history) is unaffected
assert "H12" not in big.iloc[0]["rules_fired"]
file_raw = pd.concat([raw_claim(TODAY), raw_claim(TODAY, amount=9000.0)], ignore_index=True)
_, filed, _ = scoring.score(model, file_raw, RULES)
_, filed_claim_only, _ = scoring.score(model, file_raw, claim_rules)
assert (filed[["rule_score", "final_risk"]].to_numpy() == filed_claim_only[["rule_score", "final_risk"]].to_numpy()).all()
print("  ok   uploaded files (no patient history) score the same with or without the history rules")

# ---- 6. the extra table may not change the model's own inputs, and must match the number of claims
bad = history.frame(history.neutral())
bad["amt"] = 12345.0                                                 # same name as a model feature: ignored, not used by the model
_, same, _ = run(raw, "", "", save=False, use_history=False)
Xc, _, _ = scoring.score(model, raw, claim_rules)
with_amt = model.score(Xc, rules=RULES, extra=bad)
assert with_amt.iloc[0]["ml_probability"] == same.iloc[0]["ml_probability"]
expect("wrong number of history rows", lambda: model.score(Xc, rules=RULES, extra=pd.concat([bad, bad], ignore_index=True)), ValueError)

print("\nALL HISTORY SCORING CHECKS PASSED")