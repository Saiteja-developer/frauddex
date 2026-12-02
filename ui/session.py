"""Login, session timeout and role checks for the web app."""
import time

import streamlit as st

from src.config import SETTINGS
from src.services import audit, auth
from ui import styles

TIMEOUT_SECONDS = SETTINGS.get("app", {}).get("session_minutes", 30) * 60


def _sign_out(notice=None):
    for k in ("user", "last_seen"):
        st.session_state.pop(k, None)
    if notice:
        st.session_state["notice"] = notice


def current_user():
    """The signed-in user, or None.  Re-read from the database on every click, so a disabled or demoted account loses access at once."""
    u = st.session_state.get("user")
    if not u:
        return None
    now = time.time()
    if now - st.session_state.get("last_seen", now) > TIMEOUT_SECONDS:
        audit.log(u["username"], "session_timeout")
        _sign_out("You were signed out after a period of inactivity.")
        return None
    fresh = auth.get_user(u["username"])
    if fresh is None or not fresh["active"]:
        _sign_out("Your account is no longer active.")
        return None
    st.session_state["user"] = fresh
    st.session_state["last_seen"] = now
    return fresh


def require(role=None):
    """Call at the top of every page.  Stops the page if nobody is signed in or the role is not allowed."""
    u = current_user()
    if u is None:
        st.warning("Please sign in.")
        st.stop()
    if role == "admin" and u["role"] != "admin":
        st.error("This page is for Administrators only.")
        st.stop()
    return u


def _start(user):
    st.session_state["user"] = user
    st.session_state["last_seen"] = time.time()
    st.rerun()


def login_screen():
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        styles.hero("FraudDex", "Healthcare insurance fraud detection. Decision support for analysts.",
                    chips=("Rules + machine learning", "Explainable results"))
        note = st.session_state.pop("notice", None)
        if note:
            st.info(note)
        if auth.has_users():
            _login_form()
        else:
            _first_run_form()


def _login_form():
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        go = st.form_submit_button("Sign in")
    if go:
        user, err = auth.login(username, password)
        if err:
            st.error(err)
        else:
            _start(user)
    st.caption("No account? Ask your Administrator to create one for you.")


def _first_run_form():
    st.subheader("First-time setup")
    st.write("No accounts exist yet. Create the Administrator account. This screen disappears once it is done.")
    with st.form("first_admin"):
        username = st.text_input("Administrator username")
        full_name = st.text_input("Full name")
        p1 = st.text_input("Password", type="password")
        p2 = st.text_input("Repeat password", type="password")
        go = st.form_submit_button("Create Administrator")
    if go:
        if p1 != p2:
            st.error("The two passwords do not match.")
            return
        try:
            auth.create_first_admin(username, full_name, p1)
        except (ValueError, PermissionError) as e:
            st.error(str(e))
            return
        user, _ = auth.login(username, p1)
        _start(user)


def force_password_change(user):
    """Shown before anything else when an Administrator has given the user a temporary password."""
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        styles.page_header("Set your own password", eyebrow="Security",
        subtitle=f"Hello {user['full_name'] or user['username']}. Your password was set by an Administrator, "
                            "so choose your own before continuing.")
        with st.form("force_pw"):
            old = st.text_input("Temporary password", type="password")
            p1 = st.text_input("New password", type="password")
            p2 = st.text_input("Repeat new password", type="password")
            go = st.form_submit_button("Save password")
        if go:
            if p1 != p2:
                st.error("The two new passwords do not match.")
                return
            try:
                auth.change_password(user["username"], old, p1)
            except ValueError as e:
                st.error(str(e))
                return
            st.session_state["user"] = auth.get_user(user["username"])
            st.rerun()


def sidebar_box(user):
    with st.sidebar:
        st.markdown(styles.user_card(user["full_name"] or user["username"], user["username"], user["role"], auth.ROLE_LABEL[user["role"]]),
                    unsafe_allow_html=True)
        if st.button("Sign out"):
            audit.log(user["username"], "logout")
            _sign_out("You have been signed out.")
            st.rerun()