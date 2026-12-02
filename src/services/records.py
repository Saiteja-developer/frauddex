"""Saving patients, claims and results to the claims database (Phase 2).
Both roles may save.  Each save is one all-or-nothing step: if anything fails, nothing is stored."""
import json
import re
import sqlite3
from datetime import datetime

from ..db.connection import claims_db
from . import audit, auth

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,39}$")
EFFECTS_SAVED = 6          # how many of the model's top reasons are kept with each prediction


def _need_user(actor):
    """Re-reads the user from the database, so a disabled account cannot save."""
    fresh = auth.get_user((actor or {}).get("username", ""))
    if not fresh or not fresh["active"]:
        raise PermissionError("Please sign in again.")
    return fresh


def _plain(v):
    if hasattr(v, "item"):
        v = v.item()
    return v if isinstance(v, (int, float, str, bool)) or v is None else str(v)


def _clean_ids(patient, claim_id, provider_id):
    pid = (patient.get("patient_id") or "").strip()
    name = " ".join((patient.get("name") or "").split())
    pol = (patient.get("policy_number") or "").strip()
    cid = (claim_id or "").strip()
    prov = (provider_id or "").strip()
    if not pid or not name or not pol:
        raise ValueError("Enter the patient ID, patient name and policy number (or untick the save box).")
    for label, v in (("Patient ID", pid), ("Policy number", pol), ("Claim ID", cid), ("Provider ID", prov)):
        if v and not _ID.match(v):
            raise ValueError(f"{label} may use letters, numbers, dot, dash, slash and underscore only (up to 40 characters).")
    if not 2 <= len(name) <= 80:
        raise ValueError("Patient name must be 2 to 80 characters.")
    return pid, name, pol, cid, prov


def _new_claim_id(con):
    day = datetime.now().strftime("%Y%m%d")
    n = con.execute("SELECT COUNT(*) FROM claims WHERE claim_id LIKE ?", (f"CLM-{day}-%",)).fetchone()[0] + 1
    while con.execute("SELECT 1 FROM claims WHERE claim_id=?", (f"CLM-{day}-{n:04d}",)).fetchone():
        n += 1
    return f"CLM-{day}-{n:04d}"


def _fired(res, rules):
    """(rule id, rule name) for every rule that fired on the first row of the result."""
    names = {r["id"]: r["name"] for r in rules}
    flags = res.attrs.get("flags")
    if flags is not None and len(flags):
        return [(i, names.get(i, "")) for i, v in flags.iloc[0].items() if v]
    text = str(res.iloc[0].get("rules_fired") or "")
    return [(r["id"], r["name"]) for r in rules if f"{r['id']} {r['name']}" in text]


def save_scored_claim(actor, patient, claim_id, provider_id, form, X, res, rules, model, model_version):
    """Stores one scored claim: patient (created or reused), claim, prediction, fired rules and the model's top reasons.
    patient = {"patient_id", "name", "policy_number"}.  form = the values typed in.  X, res = what scoring.score returned.
    Returns {"claim_id", "patient_id", "prediction_id"}.  Raises ValueError with a plain message when it cannot save."""
    user = _need_user(actor)
    pid, name, pol, cid, prov = _clean_ids(patient, claim_id, provider_id)
    r = res.iloc[0]
    effects = model.explain(X.iloc[[0]], k=EFFECTS_SAVED)
    fired = _fired(res, rules)
    try:
        with claims_db() as con:
            row = con.execute("SELECT name, policy_number FROM patients WHERE patient_id=?", (pid,)).fetchone()
            if row:
                if row["policy_number"] != pol or " ".join(row["name"].split()).casefold() != name.casefold():
                    raise ValueError(f"Patient ID {pid} is already registered with a different name or policy number.")
            else:
                if con.execute("SELECT 1 FROM patients WHERE policy_number=?", (pol,)).fetchone():
                    raise ValueError("That policy number is already registered to a different patient ID.")
                con.execute("INSERT INTO patients(patient_id, name, policy_number, created_by) VALUES (?,?,?,?)",
                            (pid, name, pol, user["username"]))
            if prov:
                con.execute("INSERT OR IGNORE INTO providers(provider_id, specialty) VALUES (?,?)",
                            (prov, _plain(form.get("Provider_Specialty"))))
            cid = cid or _new_claim_id(con)
            con.execute("INSERT INTO claims(claim_id, patient_id, provider_id, submission_date, claim_amount, diagnosis_code, "
                        "procedure_code, input_json, submitted_by) VALUES (?,?,?,?,?,?,?,?,?)",
                        (cid, pid, prov or None, _plain(form.get("Claim_Submission_Date")), _plain(form.get("Claim_Amount")),
                         _plain(form.get("Diagnosis_Code")), _plain(form.get("Procedure_Code")),
                         json.dumps({k: _plain(v) for k, v in form.items()}), user["username"]))
            cur = con.execute("INSERT INTO predictions(claim_id, model_version, ml_probability, rule_score, final_risk, threshold, "
                              "flagged, hard_stop, created_by) VALUES (?,?,?,?,?,?,?,?,?)",
                              (cid, model_version, float(r["ml_probability"]), float(r["rule_score"]), float(r["final_risk"]),
                               float(model.threshold), int(r["flagged"]), int(r["hard_stop"]), user["username"]))
            pred = cur.lastrowid
            con.executemany("INSERT INTO rule_flags(prediction_id, rule_id, rule_name) VALUES (?,?,?)",
                            [(pred, i, n) for i, n in fired])
            con.executemany("INSERT INTO feature_effects(prediction_id, feature_name, feature_value, effect) VALUES (?,?,?,?)",
                            [(pred, str(e.feature), float(e.value), float(e.effect)) for e in effects.itertuples()])
    except sqlite3.IntegrityError as e:
        if "claims.claim_id" in str(e):
            raise ValueError(f"Claim ID {cid} is already saved. Use a different one, or leave it empty to get one automatically.")
        raise ValueError("The claim could not be saved because of a data conflict: " + str(e))
    audit.log(user["username"], "claim_saved", f"claim {cid}")        # claim ID only, never patient details
    return {"claim_id": cid, "patient_id": pid, "prediction_id": pred}


# ---------------------------------------------------------------- reading (both roles)
_LATEST = "(SELECT MAX(prediction_id) FROM predictions WHERE claim_id = c.claim_id)"      # the newest prediction of a claim


def _like(text):
    t = text.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{t}%"


def search_patients(actor, text="", limit=50):
    """Patients whose ID, name or policy number contains the text (capital letters ignored).
    Empty text lists the patients with the most recent claims.  Each row: patient_id, name, policy_number, claims, flagged, last_saved."""
    _need_user(actor)
    t = (text or "").strip()
    like = _like(t)
    sql = ("SELECT p.patient_id, p.name, p.policy_number, COUNT(c.claim_id) AS claims, COALESCE(SUM(d.flagged), 0) AS flagged, "
           "MAX(c.created_at) AS last_saved "
           "FROM patients p LEFT JOIN claims c ON c.patient_id = p.patient_id "
           f"LEFT JOIN predictions d ON d.prediction_id = {_LATEST} "
           "WHERE (? = '' OR p.patient_id LIKE ? ESCAPE '\\' OR p.name LIKE ? ESCAPE '\\' OR p.policy_number LIKE ? ESCAPE '\\') "
           "GROUP BY p.patient_id ORDER BY MAX(c.created_at) DESC, p.name LIMIT ?")
    with claims_db() as con:
        return [dict(r) for r in con.execute(sql, (t, like, like, like, int(limit)))]


def patient_summary(actor, patient_id):
    """Totals for one patient, or None when the patient is unknown."""
    _need_user(actor)
    sql = ("SELECT p.patient_id, p.name, p.policy_number, COUNT(c.claim_id) AS n_claims, COALESCE(SUM(d.flagged), 0) AS n_flagged, "
           "COALESCE(SUM(c.claim_amount), 0) AS total_amount, AVG(c.claim_amount) AS avg_amount, MAX(c.submission_date) AS last_claim_date "
           "FROM patients p LEFT JOIN claims c ON c.patient_id = p.patient_id "
           f"LEFT JOIN predictions d ON d.prediction_id = {_LATEST} "
           "WHERE p.patient_id = ? GROUP BY p.patient_id")
    with claims_db() as con:
        r = con.execute(sql, (patient_id,)).fetchone()
    return dict(r) if r else None


def patient_claims(actor, patient_id):
    """A patient's claims, newest first, each with the result of its latest scoring."""
    _need_user(actor)
    sql = ("SELECT c.claim_id, c.submission_date, c.claim_amount, c.diagnosis_code, c.procedure_code, c.provider_id, c.submitted_by, "
           "c.created_at, d.prediction_id, d.final_risk, d.flagged, d.hard_stop, d.model_version, "
           "(SELECT COUNT(*) FROM rule_flags WHERE prediction_id = d.prediction_id) AS rules_fired "
           f"FROM claims c LEFT JOIN predictions d ON d.prediction_id = {_LATEST} "
           "WHERE c.patient_id = ? ORDER BY c.created_at DESC, c.claim_id DESC")
    with claims_db() as con:
        return [dict(r) for r in con.execute(sql, (patient_id,))]


def claim_detail(actor, claim_id):
    """Everything saved for one claim: values entered, the latest result, rules that fired and the model's top reasons.  None if unknown."""
    _need_user(actor)
    with claims_db() as con:
        c = con.execute("SELECT c.*, p.name AS patient_name, p.policy_number FROM claims c JOIN patients p USING(patient_id) "
                        "WHERE c.claim_id = ?", (claim_id,)).fetchone()
        if c is None:
            return None
        d = con.execute("SELECT * FROM predictions WHERE claim_id = ? ORDER BY prediction_id DESC LIMIT 1", (claim_id,)).fetchone()
        rules = effects = []
        if d is not None:
            rules = [dict(r) for r in con.execute("SELECT rule_id, rule_name FROM rule_flags WHERE prediction_id = ? ORDER BY rule_id",
                                                  (d["prediction_id"],))]
            effects = [dict(r) for r in con.execute("SELECT feature_name, feature_value, effect FROM feature_effects "
                                                    "WHERE prediction_id = ? ORDER BY effect DESC", (d["prediction_id"],))]
    claim = dict(c)
    return {"claim": claim, "inputs": json.loads(claim.pop("input_json") or "{}"),
            "prediction": dict(d) if d is not None else None, "rules": rules, "effects": effects}


# ---------------------------------------------------------------- analyst decisions (both roles)
DECISIONS = ("Fraud confirmed", "Not fraud", "Escalate for review")
MIN_REMARKS, MAX_REMARKS = 5, 500


def record_decision(actor, claim_id, decision, remarks):
    """Adds an analyst decision to the latest scoring of a claim.  Earlier decisions stay in the history; the newest one counts."""
    user = _need_user(actor)
    if decision not in DECISIONS:
        raise ValueError("Choose one of the decisions.")
    remarks = (remarks or "").strip()
    if len(remarks) < MIN_REMARKS:
        raise ValueError(f"Write a short reason (at least {MIN_REMARKS} characters).")
    if len(remarks) > MAX_REMARKS:
        raise ValueError(f"The reason is too long (limit {MAX_REMARKS} characters).")
    with claims_db() as con:
        d = con.execute("SELECT MAX(prediction_id) AS pid FROM predictions WHERE claim_id = ?", (claim_id,)).fetchone()
        if d["pid"] is None:
            raise ValueError("This claim has no score to decide on.")
        con.execute("INSERT INTO analyst_actions(prediction_id, username, decision, remarks) VALUES (?,?,?,?)",
                    (d["pid"], user["username"], decision, remarks))
    audit.log(user["username"], "claim_decision", f"claim {claim_id}: {decision}")      # the reason text is never written here


def decisions_for(actor, claim_id):
    """Decisions on the latest scoring of a claim, newest first: action_id, username, decision, remarks, action_date."""
    _need_user(actor)
    with claims_db() as con:
        return [dict(r) for r in con.execute(
            "SELECT action_id, username, decision, remarks, action_date FROM analyst_actions "
            "WHERE prediction_id = (SELECT MAX(prediction_id) FROM predictions WHERE claim_id = ?) ORDER BY action_id DESC", (claim_id,))]


def latest_decisions(actor, patient_id):
    """{claim_id: newest decision or None} for every claim of a patient."""
    _need_user(actor)
    sql = ("SELECT c.claim_id, (SELECT decision FROM analyst_actions WHERE prediction_id = d.prediction_id "
           "ORDER BY action_id DESC LIMIT 1) AS decision "
           f"FROM claims c LEFT JOIN predictions d ON d.prediction_id = {_LATEST} WHERE c.patient_id = ?")
    with claims_db() as con:
        return {r["claim_id"]: r["decision"] for r in con.execute(sql, (patient_id,))}


def pending_review(actor, limit=500):
    """Flagged claims (by their latest scoring) that have no decision yet, highest risk first."""
    _need_user(actor)
    sql = ("SELECT c.claim_id, c.patient_id, p.name, c.claim_amount, d.final_risk, d.created_at "
           "FROM claims c JOIN patients p ON p.patient_id = c.patient_id "
           f"JOIN predictions d ON d.prediction_id = {_LATEST} "
           "WHERE d.flagged = 1 AND NOT EXISTS (SELECT 1 FROM analyst_actions a WHERE a.prediction_id = d.prediction_id) "
           "ORDER BY d.final_risk DESC, d.created_at LIMIT ?")
    with claims_db() as con:
        return [dict(r) for r in con.execute(sql, (int(limit),))]