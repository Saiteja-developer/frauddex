"""Read-only access to trained models for the web app: what exists, how it did, and the loaded model."""
import json
from functools import lru_cache

import pandas as pd

from ..modeling import registry

LEVELS = ("provider", "claim")
LEVEL_LABEL = {"provider": "Provider model", "claim": "Claim model"}


def active_name(level):
    """Name of the model in use for this level, or None when nothing is trained."""
    t = registry.list_models()
    if t.empty:
        return None
    t = t[t["level"] == level]
    if t.empty:
        return None
    chosen = registry.active().get(level)
    return chosen if chosen in set(t["name"]) else t.iloc[0]["name"]


def available_levels():
    return [lv for lv in LEVELS if active_name(lv)]


def meta(name):
    return json.loads((registry.path(name) / "meta.json").read_text(encoding="utf-8"))


def leaderboard(name):
    return registry.leaderboard(name)


def _csv(name, file):
    p = registry.path(name) / file
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def importance(name):
    return _csv(name, "feature_importance.csv")


def rule_stats(name):
    return _csv(name, "rule_stats.csv")


def figures(name):
    d = registry.path(name) / "figures"
    return sorted(d.glob("*.png")) if d.exists() else []


def report_path(name):
    p = registry.path(name) / "report.html"
    return p if p.exists() else None


@lru_cache(maxsize=4)
def _load(name, stamp):
    return registry.load(name)


def stamp(name):
    """Changes whenever the model file is replaced (used to refresh cached results after retraining)."""
    f = registry.path(name) / "model.joblib"
    return f.stat().st_mtime if f.exists() else 0


def load(name):
    """The trained model object.  Reloaded automatically if the model file changes (for example after retraining)."""
    f = registry.path(name) / "model.joblib"
    if not f.exists():
        raise FileNotFoundError("The model file is not on this computer (model files are not stored in Git). Train again with:  python run.py train")
    return _load(name, f.stat().st_mtime)