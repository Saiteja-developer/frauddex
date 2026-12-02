"""FraudDex web app.   Start it with:   python run.py app      (or:  python -m streamlit run app.py)"""
from pathlib import Path
import streamlit as st

from src.config import ensure_dirs
from ui import nav, session, styles

st.set_page_config(page_title="FraudDex", page_icon="🛡️", layout="wide")
styles.apply()
ensure_dirs()

LOGO = Path(__file__).parent / "ui" / "assets" / "logo.svg"
if LOGO.exists():
    st.logo(str(LOGO), size="large")

user = session.current_user()
if user is None:
    session.login_screen()
    st.stop()
if user["must_change"]:
    session.force_password_change(user)
    st.stop()

page = st.navigation(nav.build(user["role"]))
session.sidebar_box(user)
page.run()