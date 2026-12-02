"""Users: create accounts, change roles, disable, unlock and reset passwords.  Administrators only."""
from datetime import datetime

import pandas as pd
import streamlit as st

from src.services import auth
from ui import session, styles

user = session.require("admin")

st.title("Users")
st.write("Only Administrators can create accounts. Each account has one role. New and reset passwords are temporary: "
         "the person must choose their own at first sign-in.")

if "temp_pw" in st.session_state:
    who, pw = st.session_state.pop("temp_pw")
    st.success(f"Temporary password for **{who}** (shown once; share it privately):")
    st.code(pw)

users = auth.list_users(user)
now = datetime.now()


def state(u):
    if not u["active"]:
        return "Disabled"
    if u["locked_until"] and datetime.fromisoformat(u["locked_until"]) > now:
        return "Locked"
    return "Must set password" if u["must_change"] else "Active"


st.dataframe(pd.DataFrame([{"Username": u["username"], "Name": u["full_name"], "Role": auth.ROLE_LABEL[u["role"]], "Status": state(u),
                            "Last sign-in": u["last_login"] or "-", "Created": u["created_at"]} for u in users]), hide_index=True)

st.subheader("Create an account")
with st.form("new_user", clear_on_submit=True):
    c1, c2, c3 = st.columns(3)
    username = c1.text_input("Username")
    full = c2.text_input("Full name")
    role = c3.selectbox("Role", auth.ROLES, format_func=lambda r: auth.ROLE_LABEL[r])
    go = st.form_submit_button("Create account")
if go:
    pw = auth.generate_password()
    try:
        auth.create_user(user, username, full, role, pw)
    except (ValueError, PermissionError) as e:
        st.error(str(e))
    else:
        st.session_state["temp_pw"] = (username.strip(), pw)
        st.rerun()

st.subheader("Manage an account")
others = [u["username"] for u in users if u["username"].lower() != user["username"].lower()]
if not others:
    st.info("There are no other accounts yet.")
else:
    target = st.selectbox("Account", others)
    t = next(u for u in users if u["username"] == target)
    st.write(f"Role: **{auth.ROLE_LABEL[t['role']]}**, status: **{state(t)}**")
    a, b, c, d = st.columns(4)
    new_role = a.selectbox("Role", auth.ROLES, index=auth.ROLES.index(t["role"]), format_func=lambda r: auth.ROLE_LABEL[r], key="mgr_role")
    if a.button("Change role", disabled=new_role == t["role"]):
        try:
            auth.set_role(user, target, new_role)
        except (ValueError, PermissionError) as e:
            st.error(str(e))
        else:
            st.rerun()
    if b.button("Enable" if not t["active"] else "Disable"):
        try:
            auth.set_active(user, target, not t["active"])
        except (ValueError, PermissionError) as e:
            st.error(str(e))
        else:
            st.rerun()
    if c.button("Reset password"):
        pw = auth.generate_password()
        try:
            auth.reset_password(user, target, pw)
        except (ValueError, PermissionError) as e:
            st.error(str(e))
        else:
            st.session_state["temp_pw"] = (target, pw)
            st.rerun()
    if d.button("Unlock", disabled=state(t) != "Locked"):
        try:
            auth.unlock(user, target)
        except (ValueError, PermissionError) as e:
            st.error(str(e))
        else:
            st.rerun()
st.caption("You cannot disable or change the role of your own account, and at least one active Administrator always remains.")
styles.disclaimer()