"""Overview: what FraudDex is and how the active models did on cases they never saw.  Both roles."""
import streamlit as st

from src.modeling import registry
from src.services import catalog
from ui import session, styles

user = session.require()

styles.hero("FraudDex",
            "Editable rules and a contest of machine-learning models work together to flag health-insurance claims and "
            "providers that look suspicious. Every result comes with a plain-language reason.",
            chips=("Decision support, never auto-reject", "Explainable", "Rules + machine learning"))

a, b, c = st.columns(3)
with a:
    styles.tile("rules", "1. Rules", "Each rule looks for one known fraud pattern. Administrators can edit them and every change is backed up.")
with b:
    styles.tile("models", "2. Models", "Many models compete on cases they never saw. The best are blended into one champion.")
with c:
    styles.tile("analyst", "3. Analyst", "The risk score and reasons help an analyst decide. The analyst always makes the final call.")

models = registry.list_models()
if models.empty:
    styles.section("Active models")
    st.warning("No trained model yet. An Administrator must train first (python run.py train).")
    st.stop()

styles.section("Active models", "Measured on held-out cases the models never saw during training.")
for level in ("provider", "claim"):
    name = catalog.active_name(level)
    if name is None:
        continue
    row = models[models["name"] == name].iloc[0]
    with st.container(border=True):
        h1, h2 = st.columns([3, 1], vertical_alignment="center")
        h1.markdown(f"**{catalog.LEVEL_LABEL[level]}**  ·  `{name}`")
        h1.caption(f"Champion: {row['champion']}")
        h2.markdown(f'<div style="text-align:right">{styles.pill("Active", "ok")}</div>', unsafe_allow_html=True)
        styles.kpi_row([
            ("Precision", f"{row['precision']:.3f}", "Of the cases flagged, the share that were really fraud."),
            ("Recall", f"{row['recall']:.3f}", "Of all real fraud cases, the share that were caught."),
            ("F2 score", f"{row['f2']:.3f}", "Balances precision and recall, giving recall more weight."),
            ("AUC", f"{row['auc']:.3f}", "How well the model ranks fraud above normal cases (1.0 is perfect)."),
        ])

st.info("Precision is around 0.4 to 0.5, so an analyst still reviews every flagged case. "
        + ("Use Case explorer to see why a case was flagged." if user["role"] == "analyst"
           else "Retrain from Models & training after changing rules."))
styles.disclaimer()