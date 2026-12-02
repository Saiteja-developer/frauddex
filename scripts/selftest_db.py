"""Checks the claims database on a throw-away file.   python scripts/selftest_db.py"""
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["FRAUDDEX_DB"] = str(Path(tempfile.mkdtemp()) / "t.db")

from src.db.connection import claims_db, table_names  # noqa: E402

EXPECTED = ["analyst_actions", "claims", "explanations", "feature_effects", "image_findings", "patients",
            "predictions", "providers", "rule_flags", "rules", "uploaded_files"]


def expect(label, fn, exc):
    try:
        fn()
    except exc as e:
        print(f"  ok   {label}: {e}")
        return
    raise SystemExit(f"FAILED: {label} should have raised {exc.__name__}")


names = table_names()
assert names == EXPECTED, names
print(f"  ok   {len(names)} tables created")

with claims_db() as con:
    con.execute("INSERT INTO patients(patient_id, name, policy_number) VALUES ('P001', 'Asha Rao', 'POL-1001')")
    con.execute("INSERT INTO claims(claim_id, patient_id, claim_amount, input_json, submitted_by) VALUES ('C001', 'P001', 5000, '{}', 'asha')")
    cur = con.execute("INSERT INTO predictions(claim_id, model_version, ml_probability, rule_score, final_risk, threshold, flagged) "
                      "VALUES ('C001', 'claim_default', 0.8, 1.2, 0.74, 0.59, 1)")
    pid = cur.lastrowid
    con.execute("INSERT INTO rule_flags(prediction_id, rule_id, rule_name) VALUES (?, 'C09', 'Rushed and expensive')", (pid,))
    con.execute("INSERT INTO feature_effects(prediction_id, feature_name, feature_value, effect) VALUES (?, 'amt', 5000, 0.21)", (pid,))
    con.execute("INSERT INTO analyst_actions(prediction_id, username, decision, remarks) VALUES (?, 'asha', 'Escalated', 'check provider')", (pid,))
print("  ok   a claim, its prediction, rule flag, explanation and analyst action saved")

with claims_db() as con:
    row = con.execute("SELECT p.name, c.claim_amount, d.final_risk, a.decision FROM patients p JOIN claims c USING(patient_id) "
                      "JOIN predictions d USING(claim_id) JOIN analyst_actions a USING(prediction_id) WHERE p.policy_number = 'POL-1001'").fetchone()
assert tuple(row) == ("Asha Rao", 5000, 0.74, "Escalated")
print("  ok   found by policy number and joined across tables")

def bad_claim():
    with claims_db() as con:
        con.execute("INSERT INTO patients(patient_id, name, policy_number) VALUES ('P003', 'Half saved', 'POL-3003')")
        con.execute("INSERT INTO claims(claim_id, patient_id, input_json) VALUES ('C002', 'NOPE', '{}')")
expect("claim for an unknown patient is refused", bad_claim, sqlite3.IntegrityError)

def dup_policy():
    with claims_db() as con:
        con.execute("INSERT INTO patients(patient_id, name, policy_number) VALUES ('P002', 'Other', 'POL-1001')")
expect("duplicate policy number is refused", dup_policy, sqlite3.IntegrityError)

with claims_db() as con:
    assert con.execute("SELECT COUNT(*) FROM patients").fetchone()[0] == 1
print("  ok   a save that fails half-way is undone completely")
print("ALL DATABASE CHECKS PASSED")