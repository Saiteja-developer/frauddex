"""Held-out cases: examples the model never saw in training, re-scored with the LIVE rules so an analyst can see why each was flagged."""
import numpy as np

from ..modeling import registry
from . import catalog, explain


def _held_out(name):
    smp = registry.discovery_sample(name)
    if smp is None:
        raise FileNotFoundError("No held-out cases are saved for this model. Train again with:  python run.py train")
    te = smp[smp["_test"] == 1].reset_index(drop=True)
    if te.empty:
        raise FileNotFoundError("No held-out cases are saved for this model. Train again with:  python run.py train")
    return te


def score(name, rules):
    te = _held_out(name)
    model = catalog.load(name)
    missing = [f for f in model.features if f not in te.columns]
    if missing:
        raise ValueError(f"Saved cases are missing features {missing[:5]}. Train again with:  python run.py train")
    out = model.score(te[model.features], rules=rules)
    y = te["_y"].astype(int).to_numpy()
    f = out["flagged"].to_numpy()
    out.insert(0, "actual_fraud", y)
    out["outcome"] = np.select([(f == 1) & (y == 1), (f == 0) & (y == 1), (f == 1) & (y == 0)],
                               ["Caught fraud", "Missed fraud", "False alarm"], "Correctly cleared")
    out.insert(0, "case", [f"#{i + 1}" for i in range(len(out))])
    return out.reset_index(drop=True)


def detail(name, position, rules):
    """Feature values and plain-language reasons for one held-out case (position = row number)."""
    te = _held_out(name)
    model = catalog.load(name)
    row = te[model.features].iloc[[position]]
    return row, explain.reasons(model, row)