"""Checks the history values (what saved claims say about a patient, policy and provider), on throw-away databases.
python scripts/selftest_history.py"""
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
tmp = Path(tempfile.mkdtemp())
os.environ["FRAUDDEX_USERS_DB"] = str(tmp / "users.db")
os.environ["FRAUDDEX_DB"] = str(tmp / "claims.db")

from src.services import auth, history, records  # noqa: E402

S = date(2026, 12, 1)                    # the service date of the claim being scored in most checks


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
        return pd.DataFrame({"feature": ["amt"], "value": [1.0], "effect": [0.1]})


def result(flagged):
    r = pd.DataFrame([{"ml_probability": 0.8, "rule_score": 1.0, "final_risk": 0.9 if flagged else 0.1, "flagged": int(flagged),
                       "hard_stop": 0, "rules_fired": ""}])
    r.attrs["flags"] = pd.DataFrame([{"C09": int(flagged)}])
    return r


auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")
auth.create_user(admin, "asha", "Asha", "analyst", "Temp12345")
analyst = auth.get_user("asha")
n_pat = {}


def add(pid, prov, days_ago, amount=1000.0, proc=99213, flagged=False, lag=0):
    """Saves a claim whose SERVICE date is `days_ago` days before S (the form date is later by `lag` days)."""
    form = {"Claim_Amount": amount, "Claim_Submission_Date": S - timedelta(days=days_ago) + timedelta(days=lag),
            "Days_Between_Service_and_Claim": lag, "Procedure_Code": proc, "Diagnosis_Code": "I25.10"}
    records.save_scored_claim(analyst, {"patient_id": pid, "name": f"Patient {pid}", "policy_number": f"POL-{pid}"}, "", prov or "", form,
                              pd.DataFrame([{"amt": 1.0}]), result(flagged), [{"id": "C09", "name": "x"}], FakeModel(), "t")


def feats(pid, prov="", amount=1000.0, proc=99213, lag=0, when=S):
    form = {"Claim_Amount": amount, "Claim_Submission_Date": when + timedelta(days=lag), "Days_Between_Service_and_Claim": lag, "Procedure_Code": proc}
    return history.features(analyst, pid, f"POL-{pid}", prov, form)


# ---- 1. nothing saved: no rule can fire
f = feats("NEW1")
assert set(f) == set(history.HISTORY_FEATURES)
assert f["patient_claims_30d"] == 1 and f["policy_claims_90d"] == 1 and f["patient_distinct_providers_90d"] == 0
assert all(v == 0 for k, v in f.items() if k not in ("patient_claims_30d", "policy_claims_90d")), f
assert feats("NEW1", "PRVX")["patient_distinct_providers_90d"] == 1
print("  ok   a new patient and an unknown provider give no history (counts that include this claim are 1)")

# ---- 2. windows, distinct providers, average amount
add("P1", "A", 5, 1000); add("P1", "B", 20, 1000); add("P1", "C", 40, 1000); add("P1", "D", 100, 2000); add("P1", "A", 400, 99999)
f = feats("P1", "E", amount=5000)
assert f["patient_claims_30d"] == 3, f                              # 5 and 20 days ago, plus this claim
assert f["patient_distinct_providers_90d"] == 4, f                  # A, B, C and this claim's E  (D is 100 days ago)
assert f["patient_claims_365d"] == 4 and f["amount_vs_patient_avg"] == 4.0, f    # average of 1000, 1000, 1000, 2000 = 1250; the 400-day claim is out
assert f["policy_claims_90d"] == 4, f
assert feats("P1", "A")["patient_distinct_providers_90d"] == 3      # this claim's provider is already counted once
print("  ok   30, 90 and 365 day windows, distinct providers, amount against the patient's average and policy counts are right")

# ---- 3. window edges
add("P2", "A", 30); add("P2", "A", 31)
assert feats("P2")["patient_claims_30d"] == 2                       # exactly 30 days ago counts, 31 days ago does not
print("  ok   a claim exactly 30 days earlier counts and one 31 days earlier does not")

# ---- 4. duplicates and same-day claims
add("P3", "PRV1", 0, proc=99213)
f = feats("P3", "PRV1", proc=99213)
assert f["duplicate_claim"] == 1 and f["patient_same_day_claims"] == 1, f
f = feats("P3", "PRV1", proc=93000)
assert f["duplicate_claim"] == 0 and f["patient_same_day_claims"] == 1, f
f = feats("P3", "PRV2", proc=99213)
assert f["duplicate_claim"] == 0 and f["patient_same_day_claims"] == 1, f
assert feats("P3", "", proc=99213)["duplicate_claim"] == 0
f = feats("P3", "PRV1", proc=99213, when=S + timedelta(days=1))
assert f["duplicate_claim"] == 0 and f["patient_same_day_claims"] == 0, f
print("  ok   duplicate needs the same provider, procedure and day; a different procedure or provider is only a same-day claim")

# ---- 5. service date comes from the delay, not the form date
add("P4", "PRV1", 5, lag=0)                                         # serviced 5 days ago
f = feats("P4", "PRV1", lag=0)                                      # serviced today
assert f["patient_same_day_claims"] == 0, f
f = feats("P4", "PRV1", lag=5, when=S - timedelta(days=5))         # serviced 5 days ago, filed today
assert f["patient_same_day_claims"] == 1 and f["duplicate_claim"] == 1, f
print("  ok   the service date is the form date minus the delay")

# ---- 6. later claims and other patients do not count
add("P5", "PRV1", -10)                                              # service date 10 days AFTER S
assert feats("P5")["patient_claims_30d"] == 1
assert feats("P6")["patient_claims_30d"] == 1 and feats("P6")["patient_claims_365d"] == 0
print("  ok   claims dated after this one and other patients' claims are not counted")

# ---- 7. provider history
for d in range(5, 17):
    add(f"Q{d}", "PRVF", d, amount=100.0, flagged=d in (5, 6, 7))      # 12 earlier claims of 100 each, 3 of them flagged
f = feats("NEWQ", "PRVF", amount=350.0)
assert f["provider_claims_total"] == 12 and f["amount_vs_provider_avg"] == 3.5 and f["provider_flag_rate"] == 0.25, f
assert f["provider_claims_30d"] == 12 and f["provider_surge_ratio"] == 0, f      # no claims before the last 30 days, so no baseline
print("  ok   provider totals, amount against the provider's average and the share flagged before are right")

for d in (210, 180, 150, 120, 90, 60):
    add(f"R{d}", "PRVS", d)
for d in range(1, 13):
    add(f"T{d}", "PRVS", d)
f = feats("NEWS", "PRVS")
assert f["provider_claims_total"] == 18 and f["provider_claims_30d"] == 12 and f["provider_surge_ratio"] == 12.0, f   # 6 claims over 6 months = 1 a month
print("  ok   a provider that usually has 1 claim a month and suddenly has 12 shows a surge ratio of 12")

# ---- 8. safety
bad = history.features(analyst, "P1", "POL-P1", "A", {"Claim_Amount": 10, "Claim_Submission_Date": "not a date"})
assert bad == history.neutral()
assert history.features(analyst, "", "", "", {"Claim_Amount": 10, "Claim_Submission_Date": S})["patient_claims_30d"] == 1
fr = history.frame(f)
assert list(fr.columns) == list(history.HISTORY_FEATURES) and len(fr) == 1
print("  ok   an unreadable date or empty IDs give neutral values and no error; frame() gives one row in the right order")

# ---- 8b. the rule library and this module use the same names
from src.rules import engine as RE  # noqa: E402
used = {c["feature"] for r in RE.load_rules("history") for c in r["conditions"]}
assert used - set(history.HISTORY_FEATURES) == {"policy_age_days", "submission_before_service"}, used - set(history.HISTORY_FEATURES)
print("  ok   every history rule uses a value this module produces, except policy_age_days (H04, H05) and submission_before_service (H12)")

# ---- 9. a saved claim counts afterwards, and a disabled user is refused
add("P7", "PRV1", 0)
assert feats("P7", "PRV1")["duplicate_claim"] == 1
before = feats("P8", "PRV1")
add("P8", "PRV1", 0)
assert before["duplicate_claim"] == 0 and feats("P8", "PRV1")["duplicate_claim"] == 1
print("  ok   scoring never counts itself, but once saved the same claim is a duplicate next time")

auth.set_active(admin, "asha", False)
expect("disabled user", lambda: feats("P1"), PermissionError)

print("\nALL HISTORY CHECKS PASSED")