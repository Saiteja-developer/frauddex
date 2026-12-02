"""The rule library as a table, joined with how each rule performed when the model was trained."""
import pandas as pd

from ..rules import engine as RE
from . import catalog


RULE_SETS = ("provider", "claim", "history")
LABEL = {"provider": "Provider rules", "claim": "Claim rules", "history": "History rules"}


def table(level, model_name=None):
    df = RE.rules_table(RE.load_rules(level))
    st = catalog.rule_stats(model_name) if model_name else pd.DataFrame()
    if not st.empty:
        st = st[["rule", "fired", "fired_rate", "precision", "lift", "recall"]].rename(columns={"rule": "id"})
        df = df.merge(st, on="id", how="left")
    return df


def descriptions(level):
    """{'C09 Rushed and expensive': 'text', ...} keyed the same way as the 'rules fired' text."""
    return {f"{r['id']} {r['name']}": r.get("description", "") for r in RE.load_rules(level)}