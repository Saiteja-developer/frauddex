"""Case explorer: open held-out cases and see why each was or was not flagged.  Both roles."""
import json

import streamlit as st

from src.rules import engine as RE
from src.services import cases, catalog, rulebook
from ui import session, styles

session.require()

levels = catalog.available_levels()
if not levels:
    styles.page_header("Case explorer", eyebrow="Review")
    st.warning("No trained model yet. An Administrator must train first (python run.py train).")
    st.stop()

head = st.container()                      # the title is drawn here, above the model switch
level = styles.choice("Model", levels, format_func=lambda x: catalog.LEVEL_LABEL[x], key="ce_level", label_visibility="collapsed")
with head:
    styles.page_header("Case explorer",
                       "Examples the model never saw in training, so you can check how it behaves. They are scored with "
                       "the current rules. Cases are numbered in file order and carry no personal details.",
                       eyebrow="Review", meta=[("Model", catalog.active_name(level))])
name = catalog.active_name(level)
rules = RE.load_rules(level)


@st.cache_data(show_spinner="Scoring held-out cases...")
def _scored(model_name, rules_json, stamp):
    return cases.score(model_name, json.loads(rules_json))


try:
    df = _scored(name, json.dumps(rules, sort_keys=True), catalog.stamp(name))
except (FileNotFoundError, ValueError) as e:
    st.error(str(e))
    st.stop()

n = df["outcome"].value_counts()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Cases", len(df))
c2.metric("Flagged", int(df["flagged"].sum()))
c3.metric("Caught fraud", int(n.get("Caught fraud", 0)))
c4.metric("Missed fraud", int(n.get("Missed fraud", 0)))
c5.metric("False alarms", int(n.get("False alarm", 0)))

styles.section("Filter")
f1, f2, f3 = st.columns([1.2, 1.2, 1.6], vertical_alignment="bottom")
show = f1.selectbox("Show", ["All cases", "Flagged only", "Caught fraud", "Missed fraud", "False alarm", "Correctly cleared"])
low = f2.slider("Minimum final risk", 0.0, 1.0, 0.0, 0.05)
text = f3.text_input("Rule contains", placeholder="for example: weekend")

view = df[df["final_risk"] >= low]
if show == "Flagged only":
    view = view[view["flagged"] == 1]
elif show != "All cases":
    view = view[view["outcome"] == show]
if text.strip():
    view = view[view["rules_fired"].str.contains(text.strip(), case=False, na=False)]
view = view.sort_values("final_risk", ascending=False)

LIMIT = 500
cols = {"case": "Case", "outcome": "Outcome", "final_risk": "Final risk", "ml_probability": "Model probability", "rule_score": "Rule score",
        "hard_stop": "Hard stop", "n_rules": "Rules fired", "rules_fired": "Which rules"}
st.dataframe(view.head(LIMIT)[list(cols)].rename(columns=cols), hide_index=True)
st.caption(f"Showing {min(len(view), LIMIT)} of {len(view)} matching cases, highest risk first.")

if view.empty:
    st.info("No cases match these filters.")
    st.stop()

styles.section("Open a case")
pick = st.selectbox("Case", view.head(LIMIT)["case"].tolist(), label_visibility="collapsed")
row = df[df["case"] == pick].iloc[0]
pos = int(pick[1:]) - 1
thr = catalog.meta(name)["threshold"]

if row["flagged"]:
    st.markdown(styles.pill("Flagged for analyst review" + (" — hard-stop rule fired" if row["hard_stop"] else ""), "bad"),
                unsafe_allow_html=True)
else:
    st.markdown(styles.pill("Not flagged", "ok"), unsafe_allow_html=True)
st.write("")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Final risk", f"{row['final_risk']:.3f}", help=f"A case is flagged at {thr:.2f} or higher.")
m2.metric("Model probability", f"{row['ml_probability']:.3f}")
m3.metric("Rule score", f"{row['rule_score']:.3f}")
m4.metric("What really happened", "Fraud" if row["actual_fraud"] else "Not fraud")
st.write(f"Outcome: **{row['outcome']}**")

styles.section("Rules that fired")
desc = rulebook.descriptions(level)
fired = [k for k in desc if row["rules_fired"] and k in row["rules_fired"]]
if fired:
    for k in fired:
        st.write(f"- **{k}**: {desc[k]}")
else:
    st.write("No rule fired for this case.")

styles.section("What pushed the model's risk up")
try:
    values, reasons = cases.detail(name, pos, rules)
    for r in reasons:
        st.write(f"- {r}")
    with st.expander("All feature values for this case"):
        st.dataframe(values.T.rename(columns={values.index[0]: "Value"}))
except (FileNotFoundError, ValueError) as e:
    st.error(str(e))
styles.disclaimer()