"""Model results: the contest between all models, charts, feature importance and the report download.  Both roles."""
import streamlit as st

from src.services import catalog
from ui import session, styles

session.require()

levels = catalog.available_levels()
if not levels:
    styles.page_header("Model results", eyebrow="Review")
    st.warning("No trained model yet. An Administrator must train first (python run.py train).")
    st.stop()

head = st.container()                      # the title is drawn here, above the model switch
level = styles.choice("Model", levels, format_func=lambda x: catalog.LEVEL_LABEL[x], key="mr_level", label_visibility="collapsed")
name = catalog.active_name(level)
meta = catalog.meta(name)
m = meta["metrics"]
with head:
    styles.page_header("Model results",
                       "How each model did on held-out cases it never saw during training, and how the final FraudDex "
                       "blend compares with rules alone.",
                       eyebrow="Review",
                       meta=[("Model", name), ("Trained", str(meta["created"])[:16]), ("Threshold", f"{meta['threshold']:.2f}")])
st.caption(f"Champion: {m['champion']}")

CHARTS = {
    "01_leaderboard": "Model contest: how every model scored on cases it never saw.",
    "02_curves": "Precision-recall and ROC curves: how well each approach ranks fraud above normal cases.",
    "03_confusion": "Confusion matrix: caught fraud, missed fraud, false alarms and correctly cleared cases.",
    "04_threshold": "Threshold curve: how precision and recall change as the flagging threshold moves.",
    "05_score_distribution": "Score distribution: how the risk scores of fraud and normal cases separate.",
    "06_calibration": "Calibration: whether the predicted probabilities match the real fraud rates.",
    "07_importance": "Feature importance: which inputs drive the model's decisions.",
    "08_rule_lift": "Rule lift: how much more likely a case is fraud when a rule fires.",
}

t_sum, t_lb, t_imp, t_fig, t_rep = st.tabs(["Summary", "Model contest", "Feature importance", "Charts", "Report"])

with t_sum:
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{m['precision']:.3f}", help="Of the cases flagged, the share that were really fraud.")
    c2.metric("Recall", f"{m['recall']:.3f}", help="Of all real fraud cases, the share that were caught.")
    c3.metric("F2 score", f"{m['f2']:.3f}", delta=f"{m['f2'] - m['rules_only_f2']:+.3f} vs rules only",
              help="Balances precision and recall, giving recall more weight. The change shown is against using the rules alone.")
    c4.metric("AUC", f"{m['auc']:.3f}", help="How well the model ranks fraud above normal cases (1.0 is perfect).")
    st.write(f"- Held-out test cases: **{m['n_test']:,}**, training cases: **{m['n_train']:,}**.")
    st.write(f"- Share of fraud in the data: **{m['fraud_rate']:.1%}**.")
    st.write(f"- A case is flagged when its final risk reaches **{meta['threshold']:.2f}**; rules carry **{meta['rule_weight']:.0%}** of the final score.")
    st.write(f"- Training took **{m['train_seconds'] / 60:.1f} minutes**.")

with t_lb:
    lb = catalog.leaderboard(name)
    cols = {"model": "Model", "family": "Family", "test_precision": "Precision", "test_recall": "Recall", "test_f2": "F2",
            "test_auc": "AUC", "test_ap": "Average precision", "test_fpr": "False-positive rate", "seconds": "Train seconds"}
    show = lb[[c for c in cols if c in lb.columns]].sort_values("test_ap", ascending=False).rename(columns=cols).round(3)
    st.dataframe(show, hide_index=True)
    st.caption("All numbers are on held-out cases. The rows FraudDex hybrid, ML only and Rules only show what each ingredient contributes.")

with t_imp:
    imp = catalog.importance(name)
    if imp.empty:
        st.info("No feature importance was saved for this model.")
    else:
        st.bar_chart(imp.head(15).set_index("feature")["importance"])
        st.caption("Each feature is shuffled in turn. If the model gets much worse, that feature matters. Bigger bar = more important.")
        st.dataframe(imp.round(4), hide_index=True)

with t_fig:
    figs = catalog.figures(name)
    if not figs:
        st.info("No charts were saved for this model.")
    for p in figs:
        st.image(str(p), caption=CHARTS.get(p.stem, p.stem))

with t_rep:
    rp = catalog.report_path(name)
    if rp is None:
        st.info("No report file was saved for this model.")
    else:
        st.write("One file with every table and chart for this model. Open it in any browser.")
        st.download_button("Download full report (HTML)", rp.read_bytes(), file_name=f"{name}_report.html", mime="text/html")

styles.disclaimer()