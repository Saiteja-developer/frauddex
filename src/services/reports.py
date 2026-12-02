"""Downloadable reports built from saved claims (Phase 2).  Both roles may download.
Nothing here writes to the database.  Typed text (names, reasons) is escaped, so it cannot change the page, and spreadsheet cells
that could run as formulas are neutralised."""
import csv
import io
import re
from datetime import datetime
from html import escape

from . import audit, auth, explain, records, rulebook

CSV_HEAD = ["Claim ID", "Patient ID", "Patient name", "Policy number", "Submitted", "Amount", "Diagnosis", "Procedure", "Provider",
            "Final risk", "Result", "Rules fired", "Decision", "Saved by", "Saved at"]


def _cell(v):
    """A text cell that starts with = + - @ (or a tab / line break) can run as a formula when opened in Excel: put a quote in front."""
    if v is None:
        return ""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r", "\n"):
        return "'" + v
    return v


def _safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))[:60]


def _result(r):
    if r.get("prediction_id") is None:
        return "Not scored"
    if not r["flagged"]:
        return "Not flagged"
    return "Flagged (hard stop)" if r["hard_stop"] else "Flagged"


def patient_csv(actor, patient_id):
    """All claims of one patient as a CSV file that opens in Excel.  Returns (file name, bytes).  Raises ValueError if the patient is unknown."""
    summ = records.patient_summary(actor, patient_id)
    if summ is None:
        raise ValueError("Patient not found.")
    claims = records.patient_claims(actor, patient_id)
    decided = records.latest_decisions(actor, patient_id)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(CSV_HEAD)
    for r in claims:
        w.writerow([_cell(x) for x in (
            r["claim_id"], summ["patient_id"], summ["name"], summ["policy_number"], r["submission_date"], r["claim_amount"],
            r["diagnosis_code"], r["procedure_code"], r["provider_id"], r["final_risk"], _result(r), r["rules_fired"],
            decided.get(r["claim_id"]), r["submitted_by"], r["created_at"])])
    return f"patient_{_safe_name(patient_id)}_claims.csv", ("\ufeff" + out.getvalue()).encode("utf-8")     # BOM: Excel reads it as UTF-8


# ---------------------------------------------------------------- one-claim report
_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;color:#1d2433;max-width:820px;margin:24px auto;padding:0 18px;line-height:1.45}
h1{font-size:22px;margin:0 0 2px} h2{font-size:15px;margin:22px 0 6px;padding-bottom:3px;border-bottom:1px solid #cfd6e4}
.sub{color:#5b6679;font-size:12px;margin-bottom:14px}
table{border-collapse:collapse;width:100%;font-size:13px} th,td{border:1px solid #d9dfeb;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f1f4fa;width:34%} .grid th{width:auto}
.pill{display:inline-block;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:600}
.bad{background:#fde8e8;color:#9b1c1c} .ok{background:#e3f6ea;color:#17613a}
.note{color:#5b6679;font-size:11px;margin-top:26px;border-top:1px solid #cfd6e4;padding-top:8px}
@media print{body{margin:0;max-width:none}}
"""


def _e(v):
    return escape("" if v is None else str(v), quote=True)


def _rows(pairs):
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in pairs) + "</table>"


def _descriptions():
    d = {}
    for level in ("claim", "history"):
        try:
            d.update(rulebook.descriptions(level))
        except Exception:                  # a missing or unreadable rule file must not stop the report
            pass
    return d


def claim_report_html(actor, claim_id):
    """A printable report for one claim (open it, press Ctrl+P and choose Save as PDF).  Returns (file name, bytes).
    Raises ValueError if the claim is unknown."""
    det = records.claim_detail(actor, claim_id)
    if det is None:
        raise ValueError("Claim not found.")
    c, p, inputs = det["claim"], det["prediction"], det["inputs"]
    history = records.decisions_for(actor, claim_id)
    desc = _descriptions()
    parts = [f"<h1>Claim report: {_e(claim_id)}</h1>",
             f"<div class='sub'>Created {datetime.now():%Y-%m-%d %H:%M} by {_e((actor or {}).get('username'))}. FraudDex decision support.</div>",
             "<h2>Patient</h2>", _rows([("Patient ID", c["patient_id"]), ("Name", c["patient_name"]), ("Policy number", c["policy_number"])]),
             "<h2>Claim</h2>",
             _rows([("Submission date", c["submission_date"]), ("Claim amount", c["claim_amount"]), ("Diagnosis code", c["diagnosis_code"]),
                    ("Procedure code", c["procedure_code"]), ("Provider", c["provider_id"] or "-"), ("Saved by", c["submitted_by"]),
                    ("Saved at", c["created_at"])])]
    if p is None:
        parts.append("<h2>Result</h2><p>This claim was saved without a score.</p>")
    else:
        flag = ("Flagged for analyst review" + (" (hard-stop rule fired)" if p["hard_stop"] else "")) if p["flagged"] else "Not flagged"
        parts += ["<h2>Result</h2>", f"<p><span class='pill {'bad' if p['flagged'] else 'ok'}'>{_e(flag)}</span></p>",
                  _rows([("Final risk", f"{p['final_risk']:.3f}"), ("Flag threshold", f"{p['threshold']:.2f}"),
                         ("Model probability", f"{p['ml_probability']:.3f}"), ("Rule score", f"{p['rule_score']:.3f}"),
                         ("Scored", f"{p['created_at']} by {p['created_by']}"), ("Model", p["model_version"])])]
        parts.append("<h2>Rules that fired</h2>")
        if det["rules"]:
            parts.append("<table class='grid'><tr><th>Rule</th><th>What it looks for</th></tr>" + "".join(
                f"<tr><td>{_e(r['rule_id'])} {_e(r['rule_name'])}</td><td>{_e(desc.get(r['rule_id'] + ' ' + r['rule_name'], ''))}</td></tr>"
                for r in det["rules"]) + "</table>")
        else:
            parts.append("<p>No rule fired for this claim.</p>")
        parts.append("<h2>What pushed the model's risk up</h2>")
        parts.append("<table class='grid'><tr><th>Input</th><th>Value</th><th>Effect</th></tr>" + "".join(
            f"<tr><td>{_e(explain.LABELS.get(e['feature_name'], e['feature_name']))}</td><td>{_e(round(e['feature_value'], 3))}</td>"
            f"<td>{_e(round(e['effect'], 3))}</td></tr>" for e in det["effects"]) + "</table>")
        parts.append("<p class='sub'>A positive effect raised the fraud probability. Values for codes are the model's internal numbers.</p>")
    parts.append("<h2>Analyst decisions</h2>")
    if history:
        parts.append("<table class='grid'><tr><th>When</th><th>By</th><th>Decision</th><th>Reason</th></tr>" + "".join(
            f"<tr><td>{_e(a['action_date'])}</td><td>{_e(a['username'])}</td><td>{_e(a['decision'])}</td><td>{_e(a['remarks'])}</td></tr>"
            for a in history) + "</table><p class='sub'>Newest first. The newest decision counts.</p>")
    else:
        parts.append("<p>No decision has been recorded for this claim yet.</p>")
    parts.append("<h2>Values entered</h2>" + _rows(list(inputs.items())))
    parts.append("<div class='note'>FraudDex is decision support: a flag is not proof of fraud, and an analyst reviews every flagged case. "
                 "This report contains patient details. Share it only with people who are allowed to see them.</div>")
    page = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Claim report " + _e(claim_id) + "</title><style>"
            + _CSS + "</style></head><body>" + "".join(parts) + "</body></html>")
    return f"claim_{_safe_name(claim_id)}_report.html", page.encode("utf-8")


def log_download(actor, what, ref):
    """Writes who downloaded what to the audit log.  Call it when the download button is clicked, not when the file is built.
    what = 'claim_report' or 'patient_csv'; ref = the claim ID or patient ID.  Names and reasons are never written."""
    fresh = auth.get_user((actor or {}).get("username", ""))
    if not fresh or not fresh["active"]:
        return
    audit.log(fresh["username"], "report_downloaded", f"{what} {ref}")