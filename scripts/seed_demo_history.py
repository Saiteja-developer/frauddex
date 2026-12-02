"""Demo data for the history rules.  Adds clearly labelled DEMO patients and claims to the TEST database (test/frauddex.db),
scores every claim with your real model and the real history rules, and shows which rules fired.  Nothing from training data is used.

    python scripts/seed_demo_history.py --user YOUR_USERNAME            add the demo data
    python scripts/seed_demo_history.py --user YOUR_USERNAME --remove   delete it again (only rows whose patient ID starts with DEMO-)

Every demo patient ID, provider ID and policy number starts with DEMO-, and names start with 'DEMO'.  Do not use real people here."""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db.connection import claims_db, ensure_schema  # noqa: E402
from src.rules import engine as RE  # noqa: E402
from src.services import audit, auth, catalog, history, records, scoring  # noqa: E402


def _actor(username):
    u = auth.get_user(username or "")
    if not u or not u["active"]:
        raise SystemExit(f"User '{username}' was not found or is disabled. Use the username you sign in with.")
    return u


def _count(con, sql):
    return con.execute(sql).fetchone()[0]


def remove(actor):
    mine = "SELECT claim_id FROM claims WHERE substr(patient_id, 1, 5) = 'DEMO-'"          # case-sensitive: a real ID such as demo-1 is never matched
    preds = f"SELECT prediction_id FROM predictions WHERE claim_id IN ({mine})"
    with claims_db() as con:
        n_claims, n_patients = _count(con, f"SELECT COUNT(*) FROM ({mine})"), _count(con, "SELECT COUNT(*) FROM patients WHERE substr(patient_id, 1, 5) = 'DEMO-'")
        con.execute(f"DELETE FROM image_findings WHERE file_id IN (SELECT file_id FROM uploaded_files WHERE claim_id IN ({mine}))")
        con.execute(f"DELETE FROM uploaded_files WHERE claim_id IN ({mine})")
        for table in ("rule_flags", "feature_effects", "explanations", "analyst_actions"):
            con.execute(f"DELETE FROM {table} WHERE prediction_id IN ({preds})")
        con.execute(f"DELETE FROM predictions WHERE claim_id IN ({mine})")
        con.execute("DELETE FROM claims WHERE substr(patient_id, 1, 5) = 'DEMO-'")
        con.execute("DELETE FROM providers WHERE substr(provider_id, 1, 5) = 'DEMO-' AND provider_id NOT IN (SELECT provider_id FROM claims WHERE provider_id IS NOT NULL)")
        con.execute("DELETE FROM patients WHERE substr(patient_id, 1, 5) = 'DEMO-'")
    audit.log(actor["username"], "demo_removed", f"{n_claims} claim(s), {n_patients} patient(s)")
    print(f"Removed {n_claims} demo claim(s) and {n_patients} demo patient(s). Other records were not touched.")


def seed(actor, name, model, today=None):
    today = today or date.today()
    rules = RE.load_rules("claim") + RE.load_rules("history")
    opt = scoring.options(model)
    nm, mode = opt["num_med"], opt["cat_mode"]
    base = float(nm.get("Claim_Amount", 1000.0))
    lag = int(round(nm.get("Days_Between_Service_and_Claim", 10)))
    version = f"{name}@{catalog.meta(name).get('created', '')}"
    results = []                                   # (scenario, what we expect, claim id, rule ids that fired, expected rule ids)

    def raw_for(ago, amount, over=None):
        row = {"Patient_Age": int(nm.get("Patient_Age", 50)), "Patient_Gender": "Female", "Claim_Amount": round(amount, 2),
               "Days_Between_Service_and_Claim": lag, "Number_of_Claims_Per_Provider_Monthly": int(nm.get("Number_of_Claims_Per_Provider_Monthly", 20)),
               "Length_of_Stay": int(nm.get("Length_of_Stay", 0)), "Chronic_Condition_Flag": 0,
               "Prior_Visits_12m": int(nm.get("Prior_Visits_12m", 3)), "Claim_Submission_Date": today - timedelta(days=ago), **mode}
        if over:
            row.update(over)                       # over: a full set of values found by find_flagged(); it replaces the typical ones, amount included
        return pd.DataFrame([row])

    def find_flagged():
        """Your model flags a claim only for some combinations of values, not just for a big amount.  This tries 3000 varied claims in one go
        (always the same ones) and returns the values of the claim your model is surest about, or None if it flags none.
        (A claim only just over the line could stop being flagged when its date changes, so the surest one is used.)"""
        rng = np.random.default_rng(7)
        cats = opt["cats"]
        rows = []
        for _ in range(3000):
            rows.append({"Patient_Age": int(rng.integers(18, 90)), "Patient_Gender": str(rng.choice(["Female", "Male"])),
                         "Claim_Amount": round(float(base * np.exp(rng.uniform(np.log(0.5), np.log(60)))), 2),
                         "Days_Between_Service_and_Claim": int(rng.integers(0, 31)), "Number_of_Claims_Per_Provider_Monthly": int(rng.integers(1, 200)),
                         "Length_of_Stay": int(rng.integers(0, 15)), "Chronic_Condition_Flag": int(rng.integers(0, 2)), "Prior_Visits_12m": int(rng.integers(0, 15)),
                         "Claim_Submission_Date": today - timedelta(days=1), **{c: str(rng.choice(v)) for c, v in cats.items()}})
        raw = pd.DataFrame(rows)
        _, res, _ = scoring.score(model, raw, RE.load_rules("claim"))
        is_flagged = res["flagged"].astype(bool).to_numpy()
        if not is_flagged.any():
            return None
        best = raw[is_flagged].iloc[int(np.argmax(res["final_risk"].to_numpy()[is_flagged]))].to_dict()
        best.pop("Claim_Submission_Date")
        return best

    def add(code, provider, ago, amount, over=None):
        """Scores and saves one demo claim.  over: other values to use instead of the typical ones."""
        pid, pol = f"DEMO-{code}", f"DEMO-POL-{code}"
        raw = raw_for(ago, amount, over)
        hv = history.features(actor, pid, pol, provider, raw.iloc[0].to_dict())
        X, res, _ = scoring.score(model, raw, rules, history.frame(hv))
        saved = records.save_scored_claim(actor, {"patient_id": pid, "name": f"DEMO Patient {code}", "policy_number": pol}, "", provider,
                                          raw.iloc[0].to_dict(), X, res, rules, model, version)
        return saved["claim_id"], [i for i, _ in records._fired(res, rules)], bool(res.iloc[0]["flagged"])

    def expect(scenario, what, found, want):
        results.append((scenario, what, found[0], found[1], want))

    # 1. one provider suddenly bills about five times its usual amount  ->  H08
    for k in range(14):
        add(f"A{k + 1:02d}", "DEMO-PRV-A", 100 - 6 * k, base * (0.9, 1.0, 1.1)[k % 3])
    expect("Provider bills far above its usual", "claim at 5x the provider's average", add("A15", "DEMO-PRV-A", 1, base * 5), ["H08"])

    # 2. one provider that usually has 1 claim a month suddenly has 12 in a month  ->  H09
    for k, ago in enumerate((210, 180, 150, 120, 90, 60)):
        add(f"B{k + 1:02d}", "DEMO-PRV-B", ago, base)
    for k in range(12):
        add(f"B{k + 7:02d}", "DEMO-PRV-B", 29 - 2 * k, base)
    expect("Provider volume surge", "13th claim in 30 days", add("B19", "DEMO-PRV-B", 1, base), ["H09"])

    # 3. a provider whose earlier claims were often flagged  ->  H10  (the first claims use values your model flags on its own)
    over = find_flagged()
    flagged = 0
    for k in range(14):
        _, _, f = add(f"C{k + 1:02d}", "DEMO-PRV-C", 100 - 6 * k, base, over if k < 4 else None)
        flagged += int(f)
    found = add("C15", "DEMO-PRV-C", 1, base)
    note = "" if over else " (your model flagged none of 3000 varied test claims, so this scenario cannot be shown with this model)"
    expect("Provider often flagged before", f"{flagged} of 14 earlier claims were flagged by your model (needs 20%){note}", found, ["H10"])

    # 4. the same claim entered twice  ->  H01 and H02
    add("D01", "DEMO-PRV-D", 3, base * 1.3)
    expect("Duplicate claim", "identical claim the same day", add("D01", "DEMO-PRV-D", 3, base * 1.3), ["H01", "H02"])

    # 5. a patient with many claims at many providers in a short time  ->  H03 and H06
    for k in range(3):
        add("E01", f"DEMO-PRV-E{k + 1}", 12 - 3 * k, base)
    expect("Frequent claimant", "4th claim in 30 days, 4th provider", add("E01", "DEMO-PRV-E4", 3, base), ["H03", "H06"])
    add("E01", "DEMO-PRV-E5", 1, base)

    # 6. a patient whose claim is far above their own usual amount  ->  H07
    for k, ago in enumerate((200, 150, 100, 50)):
        add("F01", "DEMO-PRV-F", ago, base)
    expect("Amount far above the patient's own history", "claim at 4x the patient's average", add("F01", "DEMO-PRV-F", 1, base * 4), ["H07"])
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add or remove DEMO data for the history rules (test database only).")
    ap.add_argument("--user", required=True, help="the username you sign in with")
    ap.add_argument("--remove", action="store_true", help="delete the demo data instead of adding it")
    a = ap.parse_args(argv)
    ensure_schema()
    actor = _actor(a.user)
    if a.remove:
        return remove(actor)
    with claims_db() as con:
        if _count(con, "SELECT COUNT(*) FROM patients WHERE substr(patient_id, 1, 5) = 'DEMO-'"):
            raise SystemExit("Demo data is already there. Run with --remove first if you want to add it again.")
    try:
        name, model = scoring.claim_model()
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    print("Adding demo claims (each one is scored with your model and the history rules). This can take a minute...")
    results = seed(actor, name, model)
    audit.log(actor["username"], "demo_seeded", "history demo data")
    with claims_db() as con:
        n = _count(con, "SELECT COUNT(*) FROM claims WHERE substr(patient_id, 1, 5) = 'DEMO-'")
    print(f"\nAdded {n} demo claims. What the history rules did on the claim each scenario is about:\n")
    for scenario, what, cid, fired, want in results:
        ok = all(w in fired for w in want)
        print(f"  {'OK     ' if ok else 'MISSING'}  {scenario}: {what}\n           expected {', '.join(want)}; fired {', '.join(i for i in fired if i.startswith('H')) or 'no history rule'}  ({cid})")
    print("\nOpen Patient records and search DEMO to see them. Remove them later with:  python scripts\\seed_demo_history.py --user "
          f"{a.user} --remove")


if __name__ == "__main__":
    sys.exit(main())