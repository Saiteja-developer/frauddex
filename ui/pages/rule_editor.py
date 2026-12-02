"""Rule editor: change, enable, disable, add, delete, reset or restore rules.  Administrators only."""
import streamlit as st

from src.rules import engine as RE
from src.services import rulebook, ruleedit
from ui import session, styles

user = session.require("admin")

st.title("Rule editor")
st.write("Edit the rules in the table, then click **Review changes**. You will see any problems, exactly what changed and how the change "
         "would have performed on held-out cases. Nothing is saved until you press **Save these rules**.")
st.info("Saving changes the rule score and hard stops straight away. The ML part of each model keeps the rules it was trained with, "
        "so retrain in Models & training to let the models learn from new rules. Every save keeps a backup you can restore.")

level = st.radio("Rule set", list(rulebook.RULE_SETS), format_func=rulebook.LABEL.get, horizontal=True)
if level == "history":
    st.info("History rules read the claims already saved. They apply when a claim is scored with a patient or provider ID, they only add to the rule "
            "score, and the model does not use them, so no retraining is needed.")
gen = st.session_state.setdefault("rule_editor_gen", 0)
if st.session_state.get("rule_review", {}).get("level") != level:
    st.session_state.pop("rule_review", None)

table = ruleedit.current_table(level)
edited = st.data_editor(
    table, num_rows="dynamic", hide_index=True, key=f"rules_{level}_{gen}",
    column_config={
        "enabled": st.column_config.CheckboxColumn("On"),
        "id": st.column_config.TextColumn("ID", help="Short and unique, for example P01 or C12."),
        "name": st.column_config.TextColumn("Rule"),
        "category": st.column_config.TextColumn("Category"),
        "severity": st.column_config.NumberColumn("Severity", min_value=0.0, max_value=5.0, step=0.25, help="How much the rule adds to the rule score (0 to 5)."),
        "hard_stop": st.column_config.CheckboxColumn("Hard stop", help="Flags the case by itself, whatever the model says."),
        "condition": st.column_config.TextColumn("Condition", help="For example: amt_sum > p95 AND n_claims > 30"),
        "description": st.column_config.TextColumn("What it looks for"),
    })

feats = ruleedit.features_for(level)
with st.expander("How to write a condition"):
    st.markdown("A condition is `feature  operator  value`. Operators: `>  >=  <  <=  ==  !=`. "
                "A plain number is used as it is. `p95` means the 95th percentile of the training cases (higher than 95% of them). "
                "Join several tests with `AND`. Example: `amt_sum > p95 AND n_claims > 30`.")
    if feats:
        st.write("Feature names you can use:")
        st.code(", ".join(sorted(feats)))
    else:
        st.caption("The list of feature names appears here when a trained model file is available.")

if st.button("Review changes"):
    rules, problems, warns = ruleedit.check(level, edited)
    d = ruleedit.diff(RE.load_rules(level), rules)
    imp = ruleedit.impact(level, rules) if not problems and not d.empty else None
    st.session_state["rule_review"] = {"level": level, "problems": problems, "warnings": warns, "diff": d, "impact": imp,
                                       "hard": [r["id"] for r in rules if r["hard_stop"] and r["id"] in set(d["ID"])]}

rev = st.session_state.get("rule_review")
if rev and rev["level"] == level:
    for w in rev["warnings"]:
        st.warning(w)
    if rev["problems"]:
        st.error("Fix these before saving:")
        for p in rev["problems"]:
            st.write(f"- {p}")
    elif rev["diff"].empty:
        st.info("There are no changes to save.")
    else:
        st.success("The rules are valid. Here is what would change:")
        st.dataframe(rev["diff"], hide_index=True)
        if rev["impact"] is not None:
            st.markdown("**Effect on held-out cases**")
            st.dataframe(rev["impact"])
            st.caption("Held-out cases are examples the model never saw in training. Use this to check that the change helps before you save.")
        elif level == "history":
            st.caption("History rules read saved claims, so they cannot be tested on held-out training cases. The evidence behind the defaults comes from "
                       "scripts\\calibrate_history.py.")
        else:
            st.caption("The effect on held-out cases could not be shown because no model file is available here.")
        ok = True
        if rev["hard"]:
            ok = st.checkbox("I understand that hard-stop rules (" + ", ".join(rev["hard"]) + ") flag a case on their own.")
        if st.button("Save these rules", disabled=not ok):
            try:
                ruleedit.save(user, level, edited)
            except (ValueError, PermissionError) as e:
                st.error(str(e))
            else:
                st.session_state.pop("rule_review", None)
                st.session_state["rule_editor_gen"] = gen + 1
                st.session_state["rule_saved"] = True
                st.rerun()

if st.session_state.pop("rule_saved", False):
    st.success("Rules saved. A backup of the previous version was kept.")

st.divider()
c1, c2 = st.columns(2)
with c1:
    with st.expander("Reset to the original rules"):
        st.write("Replaces this rule set with the original rules that shipped with FraudDex. The current rules are backed up first.")
        sure = st.checkbox("Yes, reset this rule set", key=f"reset_ok_{level}")
        if st.button("Reset rules", disabled=not sure):
            try:
                ruleedit.reset(user, level)
            except PermissionError as e:
                st.error(str(e))
            else:
                st.session_state["rule_editor_gen"] = gen + 1
                st.session_state["rule_saved"] = True
                st.rerun()
with c2:
    with st.expander("Restore an earlier version"):
        backups = ruleedit.list_backups(level)
        if not backups:
            st.write("No backups yet. One is created every time you save or reset.")
        else:
            labels = {f: t for f, t in backups}
            pick = st.selectbox("Backup", list(labels), format_func=lambda f: labels[f])
            sure2 = st.checkbox("Yes, restore this version", key=f"restore_ok_{level}")
            if st.button("Restore", disabled=not sure2):
                try:
                    ruleedit.restore(user, level, pick)
                except (ValueError, PermissionError) as e:
                    st.error(str(e))
                else:
                    st.session_state["rule_editor_gen"] = gen + 1
                    st.session_state["rule_saved"] = True
                    st.rerun()
styles.disclaimer()