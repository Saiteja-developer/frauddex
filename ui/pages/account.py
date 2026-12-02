"""My account: change your own password.  Both roles."""
import streamlit as st

from src.services import auth
from ui import session

user = session.require()

st.title("My account")
st.write(f"**Name:** {user['full_name'] or '-'}")
st.write(f"**Username:** {user['username']}")
st.write(f"**Role:** {auth.ROLE_LABEL[user['role']]}")
st.write(f"**Last sign-in:** {user['last_login'] or '-'}")

st.subheader("Change password")
with st.form("change_pw"):
    old = st.text_input("Current password", type="password")
    p1 = st.text_input("New password", type="password")
    p2 = st.text_input("Repeat new password", type="password")
    go = st.form_submit_button("Change password")
if go:
    if p1 != p2:
        st.error("The two new passwords do not match.")
    else:
        try:
            auth.change_password(user["username"], old, p1)
            st.success("Password changed.")
        except ValueError as e:
            st.error(str(e))