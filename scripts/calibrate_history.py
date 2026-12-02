"""Evidence for the history rules (Phase 2).  Reads your training CSVs, prints how well each rule idea separates fraud, and saves a small table.
It writes NOTHING to the database and changes no rule.   python scripts/calibrate_history.py

How to read it:  'lift' = how much more often the rule fires on fraud than on a typical claim.
   lift 1.0 = no better than chance, 1.2 to 2 = modest, above 2 = strong.
Two data sources are used (each has a limit):
   A. data/claims/healthcare_fraud_detection.csv  : claim-level fraud label, has Provider_ID, but NO patient ID  -> provider rules
   B. data/provider/*.csv (Kaggle Train_*)         : has patient ID (BeneID), but the fraud label belongs to the PROVIDER  -> patient rules (rough proxy)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test" / "outputs" / "history_calibration.csv"
rows = []


def report(source, rule, idea, fires, base, hit, n):
    """fires = how many claims the idea fires on; hit = how many of those are 'fraud' (by that source's label)."""
    share = hit / fires if fires else float("nan")
    lift = share / base if fires else float("nan")
    verdict = "too few" if fires < 30 else ("strong" if lift >= 2 else "modest" if lift >= 1.2 else "weak")
    rows.append({"source": source, "rule": rule, "idea": idea, "fires_on": f"{fires / n:.2%}", "claims": int(fires),
                 "fraud_share_when_fired": f"{share:.1%}" if fires else "-", "overall_fraud_share": f"{base:.1%}",
                 "lift": round(lift, 2) if fires else np.nan, "reading": verdict})


# ------------------------------------------------------------------ A. claim file: provider rules
def part_a():
    f = ROOT / "data" / "claims" / "healthcare_fraud_detection.csv"
    if not f.exists():
        print(f"  skipped A: {f} not found")
        return
    d = pd.read_csv(f, usecols=["Provider_ID", "Claim_Amount", "Claim_Submission_Date", "Is_Fraud"])
    d["dt"] = pd.to_datetime(d["Claim_Submission_Date"], errors="coerce")
    d = d.sort_values(["Provider_ID", "dt"], kind="stable").reset_index(drop=True)
    g = d.groupby("Provider_ID")
    prior = g.cumcount()                                                       # earlier claims of the same provider (as the live system will see)
    prior_amt = g.Claim_Amount.cumsum() - d.Claim_Amount
    prior_fraud = g.Is_Fraud.cumsum() - d.Is_Fraud
    avg = prior_amt / prior.replace(0, np.nan)
    rate = prior_fraud / prior.replace(0, np.nan)
    base, n = d.Is_Fraud.mean(), len(d)
    for t in (2, 3, 4):
        m = (d.Claim_Amount / avg >= t) & (prior >= 10)
        report("A claims", "H08", f"amount >= {t}x the provider's earlier average (10+ earlier claims)", int(m.sum()), base, int(d.Is_Fraud[m].sum()), n)
    for t in (0.1, 0.2, 0.3, 0.4):
        m = (rate >= t) & (prior >= 10)
        report("A claims", "H10", f"{t:.0%}+ of the provider's earlier claims were fraud (10+ earlier)", int(m.sum()), base, int(d.Is_Fraud[m].sum()), n)


# ------------------------------------------------------------------ B. Kaggle provider files: patient rules (proxy label)
def part_b():
    folder = ROOT / "data" / "provider"
    lab = next(iter(sorted(folder.glob("Train-*.csv"))), None)
    ip = next(iter(sorted(folder.glob("Train_Inpatientdata*.csv"))), None)
    op = next(iter(sorted(folder.glob("Train_Outpatientdata*.csv"))), None)
    if not (lab and ip and op):
        print(f"  skipped B: Train-*.csv, Train_Inpatientdata*.csv and Train_Outpatientdata*.csv are needed in {folder}")
        return
    cols = ["BeneID", "ClaimID", "ClaimStartDt", "Provider", "InscClaimAmtReimbursed"]
    d = pd.concat([pd.read_csv(ip, usecols=cols), pd.read_csv(op, usecols=cols)], ignore_index=True)
    d = d.merge(pd.read_csv(lab), on="Provider", how="left")
    d["y"] = (d["PotentialFraud"] == "Yes").astype(int)                        # label of the claim's PROVIDER (a rough proxy)
    d["day"] = (pd.to_datetime(d["ClaimStartDt"], errors="coerce") - pd.Timestamp("1970-01-01")).dt.days
    d = d.dropna(subset=["day"]).copy()
    d["day"] = d["day"].astype("int64")
    d["b"] = d["BeneID"].astype("category").cat.codes.astype("int64")
    d["p"] = d["Provider"].astype("category").cat.codes.astype("int64")
    d = d.sort_values(["b", "day"], kind="stable").reset_index(drop=True)
    base, n = d.y.mean(), len(d)
    key = d.b.to_numpy() * 100000 + d.day.to_numpy()
    hi, lo0 = np.searchsorted(key, key, "right"), np.searchsorted(key, key, "left")
    lo30 = np.searchsorted(key, key - 30, "left")
    same_day = hi - lo0 - 1                                                   # other claims of this patient on the same day
    in30 = hi - lo30 - 1                                                      # other claims in the 30 days up to this one
    g = d.groupby("b")
    prior = g.cumcount()
    avg = (g.InscClaimAmtReimbursed.cumsum() - d.InscClaimAmtReimbursed) / prior.replace(0, np.nan)
    dup = d.duplicated(["BeneID", "Provider", "ClaimStartDt"], keep="first")

    y = d.y.to_numpy()

    def add(rule, idea, mask):
        report("B provider files", rule, idea, int(mask.sum()), base, int(y[np.asarray(mask)].sum()), n)

    add("H01", "same patient, provider and date as an earlier claim", dup.to_numpy())
    add("H02", "patient already has another claim on the same day", same_day >= 1)
    for k in (4, 6):
        add("H03", f"patient has {k}+ claims in 30 days", in30 >= k - 1)
    for t in (2, 3, 5):
        add("H07", f"amount >= {t}x the patient's earlier average (3+ earlier claims)", ((d.InscClaimAmtReimbursed / avg) >= t).to_numpy() & (prior >= 3).to_numpy())
    # H06: distinct providers in the last 90 days (only patients with 4+ claims can qualify)
    cnt = d.groupby("b").size()
    starts = np.concatenate([[0], np.cumsum(cnt.to_numpy())[:-1]])
    days, provs = d.day.to_numpy(), d.p.to_numpy()
    distinct = np.zeros(len(d), dtype=int)
    for s, c in zip(starts, cnt.to_numpy()):
        if c < 4:
            continue
        dd, pp = days[s:s + c], provs[s:s + c]
        for i in range(c):
            j = np.searchsorted(dd, dd[i] - 90, "left")
            distinct[s + i] = len(set(pp[j:i + 1]))
    for k in (4, 6):
        add("H06", f"patient used {k}+ different providers in 90 days", distinct >= k)


def main():
    print("Calibration for the history rules (reads CSVs only; changes nothing)\n")
    part_a()
    part_b()
    if not rows:
        raise SystemExit("No data found. Put the training files under data/ first (see data/README.md).")
    t = pd.DataFrame(rows)
    show = t[["rule", "idea", "fires_on", "fraud_share_when_fired", "overall_fraud_share", "lift", "reading"]]
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        for src, part in t.groupby("source", sort=True):
            print(f"--- {src} ---")
            print(show.loc[part.index].to_string(index=False))
            print()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    print(f"Saved: {OUT.relative_to(ROOT)}")
    print("Not testable here: H04/H05 (no policy start date), H09 (needs live monthly counts), H11 (needs a policy shared by patients), H12 (cannot happen).")


if __name__ == "__main__":
    sys.exit(main())