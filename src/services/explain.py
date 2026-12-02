"""Turns the model's explanation table into plain sentences an analyst can read."""
import numpy as np

LABELS = {
    "age": "Patient age", "male": "Male patient", "amt": "Claim amount", "lag_days": "Days between service and claim",
    "lag_le3": "Claimed within 3 days of service", "prov_monthly": "Provider's claims this month", "los": "Length of stay",
    "chronic": "Chronic condition", "prior_visits": "Prior visits (12 months)", "month": "Submission month", "dow": "Submission weekday",
    "amt_vs_proc": "Amount compared with the usual amount for this procedure", "amt_vs_dx": "Amount compared with the usual amount for this diagnosis",
    "amt_per_stay_day": "Amount per day of stay",
}
YES_NO = {"male", "chronic", "lag_le3"}


def reasons(model, row, k=6):
    """Sentences for the inputs that pushed the fraud probability UP the most.  row = one-row feature table."""
    d = model.explain(row.iloc[[0]], k=k)
    cats = {}
    prep = model.info.get("prep")
    if model.info.get("builder") == "claim" and prep is not None:
        cats = prep.ref["cats"]
    out = []
    for r in d.itertuples():
        if r.effect <= 0.001:
            continue
        label = LABELS.get(r.feature, r.feature)
        if r.feature in cats:
            i = int(r.value)
            val = cats[r.feature][i] if 0 <= i < len(cats[r.feature]) else "unknown"
            out.append(f"{label} = {val} raised the fraud probability by {r.effect:.2f}.")
            continue
        if r.feature in YES_NO:
            out.append(f"{label} = {'Yes' if r.value >= 0.5 else 'No'} raised the fraud probability by {r.effect:.2f}.")
            continue
        side = ""
        if not np.isnan(r.percentile):
            side = f" is higher than {r.percentile:.0f}% of training cases" if r.percentile >= 50 else f" is lower than {100 - r.percentile:.0f}% of training cases"
        out.append(f"{label} = {r.value:.4g}{side} (typical {r.typical:.4g}); it raised the fraud probability by {r.effect:.2f}.")
    return out or ["No single input stood out; the risk comes from the combination of many small signals."]