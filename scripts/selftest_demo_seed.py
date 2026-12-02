"""Checks the demo-data script for the history rules (add, show what fired, remove) with a stand-in model on throw-away databases.
Your real data and your real model are not touched.   python scripts/selftest_demo_seed.py"""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp())
os.environ["FRAUDDEX_USERS_DB"] = str(tmp / "users.db")
os.environ["FRAUDDEX_DB"] = str(tmp / "claims.db")

from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.db.connection import claims_db  # noqa: E402
from src.features.claim_features import ClaimPrep  # noqa: E402
from src.modeling.pipeline import FeaturePipeline, FraudModel  # noqa: E402
from src.rules import engine as RE  # noqa: E402
from src.services import audit, auth, catalog, history, records, scoring  # noqa: E402

spec = importlib.util.spec_from_file_location("seed_demo_history", ROOT / "scripts" / "seed_demo_history.py")
seed_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed_mod)


def expect_exit(label, fn, text):
    try:
        fn()
    except SystemExit as e:
        assert text in str(e), (text, str(e))
        print(f"  ok   {label}: {str(e)[:80]}")
        return
    raise AssertionError(f"FAILED: {label} should have stopped with a message")


# ---- a small stand-in model (same classes as the real one)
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
y = (Xt["amt"] > Xt["amt"].quantile(0.8)).astype(int)
model = FraudModel("standin", "claim", FeaturePipeline(list(Xt.columns), RE.make_ref_quantiles(Xt), Xt.median().to_dict(), [], False, None),
                   {"lr": LogisticRegression(max_iter=500).fit(Xt, y)}, ["lr"], None, 0.1, 0.5, 4.0, {"prep": prep, "rules": []}, {})
scoring.claim_model = lambda: ("standin", model)
catalog.meta = lambda name: {"created": "t"}

auth.create_first_admin("boss", "Admin", "Strong123")
admin = auth.get_user("boss")


def counts():
    with claims_db() as con:
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("patients", "providers", "claims", "predictions", "rule_flags")}


# ---- real records that must survive (one has an ID that only LOOKS like a demo ID, in lower case)
form = {"Claim_Amount": 1000.0, "Claim_Submission_Date": date.today(), "Days_Between_Service_and_Claim": 3, "Procedure_Code": "99213"}
res = pd.DataFrame([{"ml_probability": 0.2, "rule_score": 0.0, "final_risk": 0.2, "flagged": 0, "hard_stop": 0, "rules_fired": ""}])
res.attrs["flags"] = pd.DataFrame([{"C09": 0}])
for pid, prov in (("P100", "REALPRV"), ("demo-1", "demo-prv")):
    records.save_scored_claim(admin, {"patient_id": pid, "name": f"Real {pid}", "policy_number": f"POL-{pid}"}, "", prov, form,
                              pd.DataFrame([{"amt": 1.0}]), res, [{"id": "C09", "name": "x"}], model, "t")
before = counts()
assert before["patients"] == 2 and before["claims"] == 2

# ---- add
out = io.StringIO()
with contextlib.redirect_stdout(out):
    seed_mod.main(["--user", "boss"])
text = out.getvalue()
assert "MISSING" not in text, text
assert text.count("OK ") == 6, text
after = counts()
with claims_db() as con:
    names = {r[0] for r in con.execute("SELECT name FROM patients WHERE substr(patient_id, 1, 5) = 'DEMO-'")}
    flagged = con.execute("SELECT COUNT(*) FROM claims c JOIN predictions d ON d.claim_id = c.claim_id WHERE c.provider_id = 'DEMO-PRV-C' AND d.flagged = 1").fetchone()[0]
assert after["claims"] > 50 and all(x.startswith("DEMO Patient") for x in names), (after, names)
assert flagged >= 3
print(f"  ok   {after['claims'] - before['claims']} demo claims added; all 6 scenarios fired the history rules they are meant to show")

# ---- a second run stops, an unknown user stops
expect_exit("adding twice", lambda: seed_mod.main(["--user", "boss"]), "already there")
expect_exit("unknown user", lambda: seed_mod.main(["--user", "nobody"]), "not found")

# ---- remove: only demo rows go
out = io.StringIO()
with contextlib.redirect_stdout(out):
    seed_mod.main(["--user", "boss", "--remove"])
assert counts() == before, (counts(), before)
with claims_db() as con:
    left = {r[0] for r in con.execute("SELECT patient_id FROM patients")}
assert left == {"P100", "demo-1"}, left
print("  ok   removing deletes every demo row and nothing else (a real patient with an ID like demo-1 is kept)")

# ---- the audit log
log = audit.recent()
acts = {r["action"] for r in log}
assert {"demo_seeded", "demo_removed"} <= acts
assert not any("DEMO Patient" in f"{r['detail']}" for r in log)
print("  ok   adding and removing are logged without any patient names")

print("\nALL DEMO SEED CHECKS PASSED")