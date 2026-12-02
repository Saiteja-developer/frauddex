"""Rules: read every rule and how well it performed.  Both roles (view only; editing is in the Rule editor, Administrators)."""
import streamlit as st

from src.services import catalog, rulebook
from ui import session, styles

user = session.require()

head = st.container()                      # the title is drawn here, above the rule-set switch
level = styles.choice("Rule set", list(rulebook.RULE_SETS), format_func=rulebook.LABEL.get,
                      key="rv_level", label_visibility="collapsed")
with head:
    styles.page_header("Rules",
                       "Each rule looks for one known fraud pattern and can be read and explained on its own. Fired rules "
                       "add to a case's rule score."
                       + ("" if user["role"] == "admin" else " You can view the rules; only an Administrator can change them."),
                       eyebrow="Review", meta=[("Rule set", rulebook.LABEL[level].replace(" rules", ""))])
name = catalog.active_name(level)
df = rulebook.table(level, name)

c1, c2, c3 = st.columns(3)
c1.metric("Rules", len(df))
c2.metric("Switched on", int(df["enabled"].sum()))
c3.metric("Hard-stop rules", int(df["hard_stop"].sum()), help="A hard-stop rule flags the case by itself, whatever the model says.")

styles.section("Filter")
f1, f2 = st.columns([2, 1], vertical_alignment="bottom")
cats = sorted(df["category"].dropna().unique())
chosen = f1.multiselect("Category", cats, default=cats)
text = f2.text_input("Search")
view = df[df["category"].isin(chosen)]
if text.strip():
    t = text.strip().lower()
    view = view[view.apply(lambda r: t in f"{r['id']} {r['name']} {r['description']} {r['condition']}".lower(), axis=1)]

cols = {"enabled": "On", "id": "ID", "name": "Rule", "category": "Category", "severity": "Severity", "hard_stop": "Hard stop",
        "condition": "Condition", "fired": "Times fired", "precision": "Precision", "lift": "Lift", "description": "What it looks for"}
show = view[[c for c in cols if c in view.columns]].rename(columns=cols).round(3)
st.dataframe(show, hide_index=True)
if level == "history":
    st.caption(f"Showing {len(view)} of {len(df)} rules. History rules read the claims already saved, so there are no 'Times fired' figures from training. "
               "Their weights come from tests on public data (see scripts\\calibrate_history.py).")
else:
    st.caption(f"Showing {len(view)} of {len(df)} rules. 'Times fired', 'Precision' and 'Lift' were measured when the model was trained and update after retraining.")
st.download_button("Download this table (CSV)", show.to_csv(index=False).encode("utf-8"), file_name=f"{level}_rules.csv", mime="text/csv")

with st.expander("How to read this table"):
    st.markdown(
        "- **Condition**: the test the rule applies. `amt_sum > p95` means the total amount is above the 95th percentile, "
        "which is higher than 95% of the training cases. A plain number is used as it is.\n"
        "- **Severity**: how much the rule adds to the rule score. Several fired rules add up.\n"
        "- **Hard stop**: the case is always flagged when this rule fires.\n"
        "- **Precision**: of the cases where the rule fired, the share that were really fraud.\n"
        "- **Lift**: how many times more likely a case is fraud when the rule fires, compared with a typical case.")
styles.disclaimer()