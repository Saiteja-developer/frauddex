"""Score a claim: type one in or upload a CSV and get the risk score with reasons.  Both roles.  A single claim is saved to the patient records."""
from datetime import date

import pandas as pd
import streamlit as st

from src.features.claim_features import CAT_COLS, REQUIRED
from src.rules import engine as RE
from src.services import catalog, explain, history, records, rulebook, scoring
from ui import session, styles

user = session.require()

st.title("Score a claim")
st.write("Get a fraud risk score and the reasons behind it for one claim, or for a whole file of claims. "
         "A single claim is saved to the patient records unless you untick the box. Uploaded files are never saved. "
         "It uses the claim model and the current rules.")

try:
    name, model = scoring.claim_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

rules = RE.load_rules("claim") + RE.load_rules("history")
opt = scoring.options(model)
nm, cats, mode = opt["num_med"], opt["cats"], opt["cat_mode"]
desc = {**rulebook.descriptions("claim"), **rulebook.descriptions("history")}


HISTORY_LABELS = {
    "duplicate_claim": "Same claim already saved (1 = yes)",
    "patient_same_day_claims": "Other claims by this patient on the same service day",
    "patient_claims_30d": "Claims by this patient in 30 days (including this one)",
    "patient_distinct_providers_90d": "Different providers in 90 days (including this one)",
    "patient_claims_365d": "Earlier claims by this patient in 365 days",
    "amount_vs_patient_avg": "This amount compared with the patient's usual (times)",
    "policy_claims_90d": "Claims on this policy in 90 days (including this one)",
    "provider_claims_total": "Earlier claims by this provider",
    "amount_vs_provider_avg": "This amount compared with the provider's usual (times)",
    "provider_claims_30d": "Provider's earlier claims in the last 30 days",
    "provider_surge_ratio": "Provider's last 30 days compared with its usual month (times)",
    "provider_flag_rate": "Share of the provider's earlier claims that were flagged",
}


def show_history(hv):
    with st.expander("History used by the history rules"):
        st.dataframe(pd.DataFrame({"What was checked": [HISTORY_LABELS[k] for k in history.HISTORY_FEATURES],
                                   "Value": [hv[k] for k in history.HISTORY_FEATURES]}), hide_index=True)
        st.caption("Taken from the claims already saved. The history rules only add to the rule score; the model itself does not use them.")


def show_result(X, res):
    r = res.iloc[0]
    if r["flagged"]:
        st.error("🚩 Flagged for analyst review" + (" (a hard-stop rule fired)" if r["hard_stop"] else ""))
    else:
        st.success("✅ Not flagged")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final risk", f"{r['final_risk']:.3f}")
    c2.metric("Flag threshold", f"{model.threshold:.2f}", help="A claim is flagged when its final risk reaches this value.")
    c3.metric("Model probability", f"{r['ml_probability']:.3f}")
    c4.metric("Rule score", f"{r['rule_score']:.3f}")
    st.progress(float(min(max(r["final_risk"], 0.0), 1.0)), text=f"Risk {r['final_risk']:.2f} against the flag threshold {model.threshold:.2f}")
    st.markdown("**Rules that fired**")
    fired = [k for k in desc if r["rules_fired"] and k in r["rules_fired"]]
    if fired:
        for k in fired:
            st.write(f"- **{k}**: {desc[k]}")
    else:
        st.write("No rule fired.")
    st.markdown("**What pushed the model's risk up**")
    for line in explain.reasons(model, X):
        st.write(f"- {line}")


tab1, tab2 = st.tabs(["One claim", "Upload a CSV"])

with tab1:
    with st.form("one_claim"):
        st.markdown("**Patient and claim details**")
        save_it = st.checkbox("Save this claim to the patient records", value=True)
        p1, p2, p3 = st.columns(3)
        patient_id = p1.text_input("Patient ID")
        patient_name = p2.text_input("Patient name")
        policy_no = p3.text_input("Policy number")
        q1, q2, _ = st.columns(3)
        claim_id = q1.text_input("Claim ID (optional)", help="Leave empty to get one automatically.")
        provider_id = q2.text_input("Provider ID (optional)")
        st.markdown("**Claim values**")
        a, b, c = st.columns(3)
        age = a.number_input("Patient age", 0, 120, int(nm.get("Patient_Age", 50)))
        gender = a.selectbox("Patient gender", scoring.FORM_GENDERS)
        amount = a.number_input("Claim amount", min_value=0.0, value=float(nm.get("Claim_Amount", 1000.0)), step=100.0)
        lag = b.number_input("Days between service and claim", 0, 3650, int(nm.get("Days_Between_Service_and_Claim", 10)))
        monthly = b.number_input("Provider's claims this month", 0, 100000, int(nm.get("Number_of_Claims_Per_Provider_Monthly", 20)))
        stay = b.number_input("Length of stay (days)", 0, 365, int(nm.get("Length_of_Stay", 0)))
        chronic = c.selectbox("Chronic condition", ["No", "Yes"], index=int(nm.get("Chronic_Condition_Flag", 0) >= 0.5))
        prior = c.number_input("Prior visits (12 months)", 0, 1000, int(nm.get("Prior_Visits_12m", 3)))
        when = c.date_input("Claim submission date", value=date.today())
        st.markdown("**Codes and type**")
        picks = {}
        cols = st.columns(3)
        for i, col in enumerate(CAT_COLS):
            options = cats[col]
            idx = options.index(mode[col]) if mode.get(col) in options else 0
            picks[col] = cols[i % 3].selectbox(col.replace("_", " "), options, index=idx)
        go = st.form_submit_button("Score this claim")
    if go:
        raw = pd.DataFrame([{"Patient_Age": age, "Patient_Gender": gender, "Claim_Amount": amount, "Days_Between_Service_and_Claim": lag,
                             "Number_of_Claims_Per_Provider_Monthly": monthly, "Length_of_Stay": stay,
                             "Chronic_Condition_Flag": int(chronic == "Yes"), "Prior_Visits_12m": prior, "Claim_Submission_Date": when, **picks}])
        extra = hv = None
        if patient_id.strip() or provider_id.strip():
            try:
                hv = history.features(user, patient_id, policy_no, provider_id, raw.iloc[0].to_dict())
                extra = history.frame(hv)
            except PermissionError as e:
                st.error(str(e))
        try:
            X, res, warns = scoring.score(model, raw, rules, extra)
        except ValueError as e:
            st.error(str(e))
        else:
            for w in warns:
                st.warning(w)
            show_result(X, res)
            if hv is not None:
                show_history(hv)
            else:
                st.caption("No patient or provider ID was entered, so the history rules were not checked.")
            if save_it:
                try:
                    saved = records.save_scored_claim(
                        user, {"patient_id": patient_id, "name": patient_name, "policy_number": policy_no},
                        claim_id, provider_id, raw.iloc[0].to_dict(), X, res, rules, model,
                        f"{name}@{catalog.meta(name).get('created', '')}")
                except ValueError as e:
                    st.error(f"Scored, but not saved: {e}")
                else:
                    st.success(f"Saved: claim {saved['claim_id']} for patient {saved['patient_id']}.")
                    hist = records.patient_summary(user, saved["patient_id"])
                    if hist["n_claims"] > 1:
                        st.info(f"This patient has {hist['n_claims']} claims on record, {int(hist['n_flagged'])} of them flagged. "
                                "See Patient records for the history.")

with tab2:
    st.write("Upload a CSV with one claim per row. Up to " + f"{scoring.MAX_ROWS:,}" + " claims at a time.")
    st.caption("Required columns: " + ", ".join(REQUIRED))
    st.download_button("Download a blank template (CSV)", pd.DataFrame(columns=REQUIRED).to_csv(index=False).encode("utf-8"),
                       file_name="claims_template.csv", mime="text/csv")
    up = st.file_uploader("Claims file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
            X, res, warns = scoring.score(model, raw, rules)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as e:
            st.error(str(e))
        else:
            for w in warns:
                st.warning(w)
            out = raw.reset_index(drop=True).join(res.reset_index(drop=True))
            out.insert(0, "row", range(1, len(out) + 1))
            c1, c2 = st.columns(2)
            c1.metric("Claims scored", len(out))
            c2.metric("Flagged for review", int(out["flagged"].sum()))
            table = out[["row", "final_risk", "flagged", "hard_stop", "ml_probability", "rule_score", "rules_fired"]].sort_values("final_risk", ascending=False)
            st.dataframe(table.head(500), hide_index=True)
            st.caption("Highest risk first (up to 500 rows shown). The download has every row.")
            st.download_button("Download scored claims (CSV)", out.to_csv(index=False).encode("utf-8"), file_name="scored_claims.csv", mime="text/csv")

st.info("Provider-level scoring needs the full provider claim files, so it is not done here. Provider results are in Model results and Case explorer.")
styles.disclaimer()