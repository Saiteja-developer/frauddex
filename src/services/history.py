"""History values for the history rules (Phase 2): what the saved claims say about this patient, policy and provider.
Used while a claim is being scored, BEFORE it is saved, so a claim never counts itself.  Both roles.  Nothing here writes to the database.

Dates: every window uses the SERVICE date  (submission date minus 'days between service and claim').
Counts that include this claim are marked below; every other value uses only EARLIER saved claims (service date on or before this one)."""
import json
from datetime import date, timedelta

import pandas as pd

from ..db.connection import claims_db
from .records import _need_user

# Names the history rules use.  H04/H05 (policy_age_days) and H12 (submission_before_service) are not produced yet.
HISTORY_FEATURES = (
    "duplicate_claim",                  # 1 if an earlier claim has the same patient, provider, procedure and service date
    "patient_same_day_claims",          # earlier claims of this patient on the same service date
    "patient_claims_30d",               # claims of this patient in the 30 days up to this one, INCLUDING this claim
    "patient_distinct_providers_90d",   # different providers in the last 90 days, INCLUDING this claim's provider
    "patient_claims_365d",              # earlier claims of this patient in the last 365 days
    "amount_vs_patient_avg",            # this amount divided by the patient's average over those earlier claims (0 if none)
    "policy_claims_90d",                # claims on this policy in the 90 days up to this one, INCLUDING this claim
    "provider_claims_total",            # all earlier claims of this provider
    "amount_vs_provider_avg",           # this amount divided by the provider's average earlier amount (0 if none)
    "provider_claims_30d",              # earlier claims of this provider in the last 30 days
    "provider_surge_ratio",             # claims in the last 30 days divided by the provider's usual monthly count before that (0 if no earlier base)
    "provider_flag_rate",               # share of the provider's earlier claims that were flagged
)


def _day(v):
    try:
        return date.fromisoformat(str(v).strip()[:10])
    except ValueError:
        return None


def _lag(inputs):
    try:
        return max(int(float(inputs.get("Days_Between_Service_and_Claim") or 0)), 0)
    except (TypeError, ValueError):
        return 0


def _service_date(submitted, inputs):
    d = _day(submitted)
    return None if d is None else d - timedelta(days=_lag(inputs))


def _rows(con, sql, args):
    """[(service date, amount, procedure, provider, flagged)] for the saved claims the query returns; claims with unreadable dates are skipped."""
    out = []
    for r in con.execute(sql, args):
        try:
            inputs = json.loads(r["input_json"] or "{}")
        except ValueError:
            inputs = {}
        svc = _service_date(r["submission_date"], inputs)
        if svc is not None:
            out.append((svc, float(r["claim_amount"] or 0), str(r["procedure_code"]), r["provider_id"], r["flagged"]))
    return out


_COLS = ("SELECT c.submission_date, c.claim_amount, c.procedure_code, c.provider_id, c.input_json, "
         "(SELECT flagged FROM predictions WHERE prediction_id = (SELECT MAX(prediction_id) FROM predictions WHERE claim_id = c.claim_id)) AS flagged "
         "FROM claims c ")


def neutral():
    """Values that make no history rule fire (used when there is nothing to look up)."""
    return {k: 0.0 for k in HISTORY_FEATURES}


def features(actor, patient_id, policy_number, provider_id, form):
    """History values for the claim being scored.  patient_id, policy_number and provider_id are what was typed (provider may be empty);
    form is the dict of entered values (needs Claim_Submission_Date, Claim_Amount, Procedure_Code, Days_Between_Service_and_Claim).
    Returns a dict with every name in HISTORY_FEATURES.  An unknown patient or an unreadable date gives neutral values, never an error."""
    _need_user(actor)
    f = neutral()
    pid = (patient_id or "").strip()
    pol = (policy_number or "").strip()
    prov = (provider_id or "").strip() or None
    S = _service_date((form or {}).get("Claim_Submission_Date"), form or {})
    if S is None:
        return f
    try:
        amount = float(form.get("Claim_Amount") or 0)
    except (TypeError, ValueError):
        amount = 0.0
    proc = str(form.get("Procedure_Code"))
    on_or_before = lambda rows: [r for r in rows if r[0] <= S]
    within = lambda rows, days: [r for r in rows if S - timedelta(days=days) <= r[0] <= S]

    with claims_db() as con:
        mine = on_or_before(_rows(con, _COLS + "WHERE c.patient_id = ?", (pid,))) if pid else []
        policy = on_or_before(_rows(con, _COLS + "JOIN patients p ON p.patient_id = c.patient_id WHERE p.policy_number = ?", (pol,))) if pol else []
        theirs = on_or_before(_rows(con, _COLS + "WHERE c.provider_id = ?", (prov,))) if prov else []

    # ---- the patient
    f["duplicate_claim"] = float(any(r[0] == S and r[2] == proc and r[3] == prov for r in mine))
    f["patient_same_day_claims"] = float(sum(r[0] == S for r in mine))
    f["patient_claims_30d"] = 1.0 + len(within(mine, 30))
    f["patient_distinct_providers_90d"] = float(len({r[3] for r in within(mine, 90) if r[3]} | ({prov} if prov else set())))
    year = within(mine, 365)
    f["patient_claims_365d"] = float(len(year))
    if year and sum(r[1] for r in year) > 0:
        f["amount_vs_patient_avg"] = amount / (sum(r[1] for r in year) / len(year))
    f["policy_claims_90d"] = 1.0 + len(within(policy, 90))

    # ---- the provider
    if theirs:
        f["provider_claims_total"] = float(len(theirs))
        avg = sum(r[1] for r in theirs) / len(theirs)
        f["amount_vs_provider_avg"] = amount / avg if avg > 0 else 0.0
        recent = within(theirs, 30)
        f["provider_claims_30d"] = float(len(recent))
        older = [r for r in theirs if r[0] < S - timedelta(days=30)]
        if older:
            span = (S - timedelta(days=30) - min(r[0] for r in older)).days
            f["provider_surge_ratio"] = len(recent) / (len(older) / max(span / 30, 1.0))
        f["provider_flag_rate"] = sum(1 for r in theirs if r[4]) / len(theirs)
    return {k: round(float(v), 4) for k, v in f.items()}


def frame(values):
    """One-row table of the history values, ready to hand to the scoring step."""
    return pd.DataFrame([{k: values.get(k, 0.0) for k in HISTORY_FEATURES}])