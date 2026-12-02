"""Patient records: find a patient by ID, name or policy number, see their past claims and open one.  Both roles."""
import pandas as pd
import streamlit as st

from src.services import explain, records, reports, rulebook
from ui import session, styles

user = session.require()

styles.page_header("Patient records",
                   "Find a patient by ID, name or policy number, look through their past claims, and open any claim to see why it "
                   "was or was not flagged.",
                   eyebrow="Review")
st.caption("This page shows patient details. Use it only for reviewing claims.")

LIMIT = 50
pending = records.pending_review(user)
if pending:
    st.warning(f"{len(pending)} flagged claim(s) are waiting for a decision.")
    with st.expander("Show them (highest risk first)"):
        st.dataframe(pd.DataFrame([{"Claim": r["claim_id"], "Patient ID": r["patient_id"], "Name": r["name"], "Amount": r["claim_amount"],
                                    "Final risk": r["final_risk"], "Scored": r["created_at"]} for r in pending]), hide_index=True)
else:
    st.success("No flagged claims are waiting for a decision.")

text = st.text_input("Search", placeholder="Patient ID, name or policy number",
                     help="Part of a name or number is enough. Leave empty to list the patients with the most recent claims.")
only_waiting = st.checkbox("Only patients with a flagged claim waiting for a decision")
found = records.search_patients(user, text, limit=500 if only_waiting else LIMIT)
if only_waiting:
    waiting_ids = {r["patient_id"] for r in pending}
    found = [r for r in found if r["patient_id"] in waiting_ids]
if not found:
    st.info("No patient matches this search." if (text.strip() or only_waiting)
            else "No claims have been saved yet. Score a claim with the save box ticked to start.")
    styles.disclaimer()
    st.stop()

table = pd.DataFrame(found).rename(columns={"patient_id": "Patient ID", "name": "Name", "policy_number": "Policy number",
                                            "claims": "Claims", "flagged": "Flagged", "last_saved": "Last saved"})
st.dataframe(table, hide_index=True)
st.caption(f"{len(found)} patient(s) shown" + (f" (the first {LIMIT}; narrow the search to see others)." if len(found) >= LIMIT else "."))

names = {r["patient_id"]: r["name"] for r in found}
pid = st.selectbox("Open a patient", list(names), format_func=lambda x: f"{x}  ·  {names[x]}")
summ = records.patient_summary(user, pid)

styles.section(f"{summ['name']}", f"Patient ID {summ['patient_id']}  ·  Policy {summ['policy_number']}")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Claims", summ["n_claims"])
m2.metric("Flagged", int(summ["n_flagged"]))
m3.metric("Total claimed", f"{summ['total_amount']:,.2f}")
m4.metric("Average claim", f"{(summ['avg_amount'] or 0):,.2f}")
m5.metric("Latest claim date", summ["last_claim_date"] or "-")

claims = records.patient_claims(user, pid)
decided = records.latest_decisions(user, pid)
if not claims:
    st.info("This patient has no claims saved yet.")
    styles.disclaimer()
    st.stop()


def _flag(r):
    if r["prediction_id"] is None:
        return "Not scored"
    return "Flagged" + (" (hard stop)" if r["hard_stop"] else "") if r["flagged"] else "Not flagged"


styles.section("Past claims", "Newest first. Each shows the result of its latest scoring.")
view = pd.DataFrame([{"Claim": r["claim_id"], "Submitted": r["submission_date"], "Amount": r["claim_amount"],
                      "Diagnosis": r["diagnosis_code"], "Procedure": r["procedure_code"], "Provider": r["provider_id"] or "-",
                      "Final risk": r["final_risk"], "Result": _flag(r), "Decision": decided.get(r["claim_id"]) or "-", "Rules fired": r["rules_fired"], "Saved by": r["submitted_by"]}
                     for r in claims])
st.dataframe(view, hide_index=True)
try:
    csv_name, csv_data = reports.patient_csv(user, pid)
    st.download_button("Download this patient's claims (CSV)", csv_data, file_name=csv_name, mime="text/csv",
                       on_click=reports.log_download, args=(user, "patient_csv", pid), key=f"csv_{pid}")
except (ValueError, PermissionError) as e:
    st.error(str(e))

styles.section("Open a claim")
cid = st.selectbox("Claim", [r["claim_id"] for r in claims], label_visibility="collapsed")
det = records.claim_detail(user, cid)
pred = det["prediction"]
try:
    rep_name, rep_data = reports.claim_report_html(user, cid)
    st.download_button("Download claim report (open it, press Ctrl+P, choose Save as PDF)", rep_data, file_name=rep_name, mime="text/html",
                       on_click=reports.log_download, args=(user, "claim_report", cid), key=f"rep_{cid}")
except (ValueError, PermissionError) as e:
    st.error(str(e))
if pred is None:
    st.info("This claim was saved without a score.")
    styles.disclaimer()
    st.stop()

if pred["flagged"]:
    st.markdown(styles.pill("Flagged for analyst review" + (" — hard-stop rule fired" if pred["hard_stop"] else ""), "bad"), unsafe_allow_html=True)
else:
    st.markdown(styles.pill("Not flagged", "ok"), unsafe_allow_html=True)
st.write("")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Final risk", f"{pred['final_risk']:.3f}", help=f"A claim is flagged at {pred['threshold']:.2f} or higher.")
c2.metric("Flag threshold", f"{pred['threshold']:.2f}")
c3.metric("Model probability", f"{pred['ml_probability']:.3f}")
c4.metric("Rule score", f"{pred['rule_score']:.3f}")
st.caption(f"Scored {pred['created_at']} by {pred['created_by']} with model {pred['model_version']}.")

styles.section("Rules that fired", "Shown as they were when the claim was scored.")
desc = {**rulebook.descriptions("claim"), **rulebook.descriptions("history")}
if det["rules"]:
    for r in det["rules"]:
        extra = desc.get(f"{r['rule_id']} {r['rule_name']}", "")
        st.write(f"- **{r['rule_id']} {r['rule_name']}**" + (f": {extra}" if extra else ""))
else:
    st.write("No rule fired for this claim.")

styles.section("What pushed the model's risk up", "The inputs with the biggest effect. A positive effect raised the fraud probability.")
eff = pd.DataFrame([{"Input": explain.LABELS.get(e["feature_name"], e["feature_name"]), "Value": e["feature_value"], "Effect": round(e["effect"], 3)}
                    for e in det["effects"]])
st.dataframe(eff, hide_index=True)
st.caption("Values for codes such as diagnosis or procedure are the model's internal numbers.")

with st.expander("Values entered for this claim"):
    st.dataframe(pd.DataFrame({"Field": list(det["inputs"]), "Value": [str(v) for v in det["inputs"].values()]}), hide_index=True)

styles.section("Analyst decision", "Record what you decided and why. Earlier decisions stay in the history and the newest one counts. "
                                   "You can decide on any scored claim, flagged or not.")
flash = st.session_state.pop("decision_flash", None)
if flash:
    st.success(flash)
past = records.decisions_for(user, cid)
if past:
    st.dataframe(pd.DataFrame([{"When": a["action_date"], "By": a["username"], "Decision": a["decision"], "Remarks": a["remarks"]}
                               for a in past]), hide_index=True)
else:
    st.write("No decision has been recorded for this claim yet.")
with st.form(f"decision_{cid}", clear_on_submit=True):
    choice = st.radio("Decision", records.DECISIONS, horizontal=True)
    why = st.text_area("Reason", max_chars=records.MAX_REMARKS,
                       placeholder="For example: the amount matches the hospital bill and the provider confirmed the dates.")
    go = st.form_submit_button("Save decision")
if go:
    try:
        records.record_decision(user, cid, choice, why)
    except (ValueError, PermissionError) as e:
        st.error(str(e))
    else:
        st.session_state["decision_flash"] = f"Decision saved for claim {cid}: {choice}."
        st.rerun()
styles.disclaimer()