"""Rule editing for Administrators: check, compare, preview the effect, back up, save and restore."""
import json
import re
from datetime import datetime

import pandas as pd

from ..config import CONFIGS
from ..rules import engine as RE
from . import audit, auth, cases, catalog, history, rulebook

BACKUP_DIR = CONFIGS / "rule_backups"
KEEP_BACKUPS = 30
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,9}$")


def current_table(level):
    return RE.rules_table(RE.load_rules(level))


def features_for(level):
    """Feature names a rule may use (from the trained model), or None when no model file is on this computer."""
    if level == "history":
        return set(history.HISTORY_FEATURES) | {"policy_age_days", "submission_before_service"}     # the last two are not produced yet
    name = catalog.active_name(level)
    if name is None:
        return None
    try:
        return set(catalog.load(name).features)
    except FileNotFoundError:
        return None


def _s(v):
    return "" if pd.isna(v) else str(v).strip()


def _rows_to_rules(df):
    rules, problems = [], []
    for i, row in df.reset_index(drop=True).iterrows():
        rid = _s(row.get("id"))
        if not rid:
            if any(_s(row.get(c)) for c in ("name", "condition", "description")):
                problems.append(f"Row {i + 1}: a rule needs an ID.")
            continue
        one = pd.DataFrame([{"enabled": True if pd.isna(row.get("enabled")) else bool(row["enabled"]), "id": rid, "name": _s(row.get("name")),
                             "category": _s(row.get("category")), "description": _s(row.get("description")),
                             "severity": 1.0 if pd.isna(row.get("severity")) else float(row["severity"]),
                             "hard_stop": False if pd.isna(row.get("hard_stop")) else bool(row["hard_stop"]),
                             "condition": _s(row.get("condition"))}])
        try:
            r = RE.rules_from_table(one)[0]
        except ValueError as e:
            problems.append(f"{rid}: {e}")
            continue
        if not _ID.match(rid):
            problems.append(f"{rid}: the ID must start with a letter and use at most 10 letters, numbers, dash or underscore.")
        if not r["name"]:
            problems.append(f"{rid}: give the rule a name.")
        if not 0 <= r["severity"] <= 5:
            problems.append(f"{rid}: severity must be between 0 and 5.")
        rules.append(r)
    return rules, problems


def check(level, df):
    """Returns (rules, problems, warnings).  Save is allowed only when problems is empty."""
    rules, problems = _rows_to_rules(df)
    feats = features_for(level)
    warnings = []
    if feats is None:
        warnings.append("Feature names could not be checked because no trained model file is on this computer.")
        feats = {c["feature"] for r in rules for c in r["conditions"]}
    problems += RE.validate(rules, feats)
    other = {"claim": "history", "history": "claim"}.get(level)         # these two sets are scored together, so their IDs must not clash
    if other:
        taken = {r["id"] for r in RE.load_rules(other)}
        problems += [f"{r['id']}: this ID is already used in the {rulebook.LABEL[other].lower()}." for r in rules if r["id"] in taken]
    return rules, problems, warnings


def _norm(r):
    return {"name": r.get("name", ""), "category": r.get("category", ""), "description": r.get("description", ""),
            "severity": float(r.get("severity", 1.0)), "enabled": bool(r.get("enabled", True)),
            "hard_stop": bool(r.get("hard_stop", False)), "condition": RE.rule_text(r)}


def diff(old, new):
    o, n = {r["id"]: _norm(r) for r in old}, {r["id"]: _norm(r) for r in new}
    rows = []
    for i in n:
        if i not in o:
            rows.append((i, n[i]["name"], "Added", n[i]["condition"]))
    for i in o:
        if i not in n:
            rows.append((i, o[i]["name"], "Removed", ""))
    for i in n:
        if i in o:
            ch = [f"{f}: {o[i][f]} -> {n[i][f]}" for f in n[i] if o[i][f] != n[i][f]]
            if ch:
                rows.append((i, n[i]["name"], "Changed", "; ".join(ch)))
    return pd.DataFrame(rows, columns=["ID", "Rule", "Change", "Details"])


def _summ(df):
    o = df["outcome"].value_counts()
    tp, fn, fp = int(o.get("Caught fraud", 0)), int(o.get("Missed fraud", 0)), int(o.get("False alarm", 0))
    return {"Cases flagged": str(int(df["flagged"].sum())), "Fraud caught": str(tp), "Fraud missed": str(fn), "False alarms": str(fp),
            "Precision": f"{tp / max(tp + fp, 1):.3f}", "Recall": f"{tp / max(tp + fn, 1):.3f}"}


def impact(level, new_rules):
    """Effect of the proposed rules on held-out cases next to the current rules, or None when no model or cases are available.
    History rules read saved claims, so there are no held-out cases to test them on."""
    if level == "history":
        return None
    name = catalog.active_name(level)
    if name is None:
        return None
    try:
        now = _summ(cases.score(name, RE.load_rules(level)))
        after = _summ(cases.score(name, new_rules))
    except FileNotFoundError:
        return None
    return pd.DataFrame({"Now": now, "After your change": after})


# ---------------------------------------------------------------- backups, save, reset, restore
def _backup(level, rules):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    (BACKUP_DIR / f"{level}_{datetime.now():%Y%m%d_%H%M%S_%f}.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    for p in sorted(BACKUP_DIR.glob(f"{level}_*.json"))[:-KEEP_BACKUPS]:
        p.unlink()


def list_backups(level):
    """[(file name, readable time)] newest first."""
    out = []
    for p in sorted(BACKUP_DIR.glob(f"{level}_*.json"), reverse=True) if BACKUP_DIR.exists() else []:
        t = datetime.strptime(p.stem[len(level) + 1:], "%Y%m%d_%H%M%S_%f")
        out.append((p.name, t.strftime("%Y-%m-%d %H:%M:%S")))
    return out


def _need_level(level):
    if level not in rulebook.RULE_SETS:
        raise ValueError("Unknown rule set.")


def save(actor, level, df):
    admin = auth.require_admin(actor)
    _need_level(level)
    rules, problems, _ = check(level, df)
    if problems:
        raise ValueError("Fix these first: " + " | ".join(problems))
    old = RE.load_rules(level)
    d = diff(old, rules)
    if d.empty:
        raise ValueError("There are no changes to save.")
    _backup(level, old)
    RE.save_rules(level, rules)
    audit.log(admin["username"], "rules_saved", f"{level}: {len(d)} change(s): " + ", ".join(d["ID"] + " " + d["Change"].str.lower()))
    return d


def reset(actor, level):
    admin = auth.require_admin(actor)
    _need_level(level)
    _backup(level, RE.load_rules(level))
    RE.reset_rules(level)
    audit.log(admin["username"], "rules_reset", level)


def restore(actor, level, file_name):
    admin = auth.require_admin(actor)
    _need_level(level)
    if not re.fullmatch(rf"{re.escape(level)}_\d{{8}}_\d{{6}}_\d{{6}}\.json", file_name or ""):
        raise ValueError("That is not a backup file for this rule set.")
    src = BACKUP_DIR / file_name
    if not src.exists():
        raise ValueError("That backup no longer exists.")
    rules = json.loads(src.read_text(encoding="utf-8"))
    problems = RE.validate(rules, {c["feature"] for r in rules for c in r.get("conditions", [])})
    if problems:
        raise ValueError("The backup is not usable: " + " | ".join(problems))
    _backup(level, RE.load_rules(level))
    RE.save_rules(level, rules)
    audit.log(admin["username"], "rules_restored", f"{level} from {file_name}")