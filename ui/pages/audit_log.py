"""Audit log: who signed in and who changed what, and when.  Administrators only."""
import pandas as pd
import streamlit as st

from src.services import auth
from ui import session, styles

user = session.require("admin")

st.title("Audit log")
st.write("A record of sign-ins and every change to rules, models and accounts. Passwords and patient data are never written here.")

rows = auth.list_audit(user, 2000)
if not rows:
    st.info("Nothing has been recorded yet.")
    st.stop()
df = pd.DataFrame(rows).rename(columns={"ts": "When", "username": "User", "action": "Action", "detail": "Details"})

c1, c2, c3 = st.columns(3)
who = c1.multiselect("User", sorted(df["User"].unique()))
what = c2.multiselect("Action", sorted(df["Action"].unique()))
text = c3.text_input("Details contain")
if who:
    df = df[df["User"].isin(who)]
if what:
    df = df[df["Action"].isin(what)]
if text.strip():
    df = df[df["Details"].str.contains(text.strip(), case=False, na=False)]

st.dataframe(df.head(500), hide_index=True)
st.caption(f"Showing {min(len(df), 500)} of {len(df)} entries, newest first (the most recent 2,000 are loaded).")
st.download_button("Download this view (CSV)", df.to_csv(index=False).encode("utf-8"), file_name="audit_log.csv", mime="text/csv")
styles.disclaimer()