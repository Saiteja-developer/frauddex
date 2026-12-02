"""The menu.  To add a page: save the file in ui/pages/ and add ONE line to PAGES.
A page is shown only if the signed-in role is listed AND the file exists, so planned pages can stay in the list."""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("analyst", "admin")
ADMIN = ("admin",)

# (file, menu title, icon, menu section, roles allowed)
PAGES = [
    ("ui/pages/overview.py",        "Overview",          ":material/space_dashboard:", "Review",         BOTH),
    ("ui/pages/model_results.py",   "Model results",     ":material/insights:", "Review",         BOTH),
    ("ui/pages/rules_view.py",      "Rules",             ":material/gavel:", "Review",         BOTH),
    ("ui/pages/case_explorer.py",   "Case explorer",     ":material/manage_search:", "Review",         BOTH),
    ("ui/pages/score_claim.py",     "Score a claim",     ":material/calculate:", "Review",         BOTH),
    ("ui/pages/patient_records.py", "Patient records",   ":material/person_search:", "Review",         BOTH),
    ("ui/pages/rule_editor.py",     "Rule editor",       ":material/edit_note:", "Administration", ADMIN),
    ("ui/pages/models_training.py", "Models & training", ":material/model_training:", "Administration", ADMIN),
    ("ui/pages/users.py",           "Users",             ":material/group:", "Administration", ADMIN),
    ("ui/pages/audit_log.py",       "Audit log",         ":material/receipt_long:", "Administration", ADMIN),
    ("ui/pages/account.py",         "My account",        ":material/account_circle:", "Account",        BOTH),
]


def build(role):
    sections = {}
    for path, title, icon, section, roles in PAGES:
        if role in roles and (ROOT / path).exists():
            sections.setdefault(section, []).append(st.Page(path, title=title, icon=icon))
    return sections