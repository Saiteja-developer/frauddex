"""Scoring claims typed in or uploaded.  Uses the claim model and the LIVE rules.  Nothing is stored."""
import pandas as pd

from ..features.claim_features import CAT_COLS, DROP_LEAKAGE, NUMERIC, REQUIRED
from . import catalog

MAX_ROWS = 5000
FORM_GENDERS = ["Female", "Male"]


def claim_model():
    name = catalog.active_name("claim")
    if name is None:
        raise FileNotFoundError("No claim model is trained yet. An Administrator must train first:  python run.py train")
    return name, catalog.load(name)


def options(model):
    """What the form needs: the category lists and typical values learned in training."""
    ref = model.info["prep"].ref
    return {"cats": ref["cats"], "num_med": ref["num_med"], "cat_mode": ref["cat_mode"]}


def validate(raw):
    """Returns (clean table, warnings).  Raises ValueError with a plain message when the input cannot be scored."""
    if len(raw) == 0:
        raise ValueError("The file has no rows.")
    if len(raw) > MAX_ROWS:
        raise ValueError(f"Too many rows ({len(raw):,}). The limit is {MAX_ROWS:,} claims at a time.")
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("These required columns are missing: " + ", ".join(missing))
    df = raw.copy()
    warnings = []
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].isna() & raw[c].notna()
        if bad.any() or (df[c].isna().any() and c != "Prior_Visits_12m"):
            raise ValueError(f"Column {c} has missing or non-numeric values (first problem in row {int(df[c].isna().idxmax()) + 1}).")
        if (df[c] < 0).any():
            raise ValueError(f"Column {c} must not be negative.")
    if (df["Patient_Age"] > 120).any():
        raise ValueError("Patient_Age must be 120 or less.")
    if not df["Chronic_Condition_Flag"].isin([0, 1]).all():
        raise ValueError("Chronic_Condition_Flag must be 0 or 1.")
    if not df["Patient_Gender"].isin(FORM_GENDERS).all():
        raise ValueError("Patient_Gender must be Male or Female.")
    if pd.to_datetime(df["Claim_Submission_Date"], errors="coerce").isna().any():
        raise ValueError("Claim_Submission_Date has values that are not dates.")
    ignored = [c for c in DROP_LEAKAGE if c in raw.columns]
    if ignored:
        warnings.append("Ignored " + ", ".join(ignored) + ": these are decided after review and would leak the answer.")
    return df, warnings


def score(model, raw, rules, extra=None):
    """Returns (feature table, result table, warnings).  Result columns: ml_probability, rule_score, final_risk, flagged, hard_stop, rules_fired."""
    df, warnings = validate(raw)
    prep = model.info["prep"]
    X = prep.transform(df)
    unseen = [c for c in CAT_COLS if (~df[c].astype(str).isin(prep.ref["cats"][c])).any()]
    if unseen:
        warnings.append("Some values were not seen in training (treated as unknown): " + ", ".join(unseen))
    missing = model.missing_features(X)
    if missing:
        raise ValueError(f"The model needs features this file cannot provide: {missing[:5]}")
    return X, model.score(X, rules=rules, extra=extra), warnings

