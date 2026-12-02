"""Starts a training run in the background and reports on it, so the web page never freezes."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ..config import OUTPUTS_DIR
from ..training import datasets
from . import audit, auth

ROOT = Path(__file__).resolve().parents[2]
JOB = OUTPUTS_DIR / "train_job.json"
LOG = OUTPUTS_DIR / "train_log.txt"
TRAINABLE = ("provider", "claim", "custom")
STALE_SECONDS = 90        # no heartbeat for this long = the run stopped unexpectedly


def sources():
    """What the data folder holds: a list of Source objects (kind, name, files, label, note)."""
    return datasets.scan_data()


def status():
    d = {}
    if JOB.exists():
        try:
            d = json.loads(JOB.read_text(encoding="utf-8"))
        except Exception:
            d = {}
    state = d.get("state", "idle")
    if state == "running" and time.time() - d.get("heartbeat", 0) > STALE_SECONDS:
        state = "stalled"
    d["state"] = state
    return d


def log_tail(lines=30):
    if not LOG.exists():
        return ""
    return "\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def start(actor, quick):
    admin = auth.require_admin(actor)
    if status()["state"] == "running":
        raise ValueError("Training is already running.")
    if not any(s.kind in TRAINABLE for s in sources()):
        raise ValueError("Nothing to train: the data folder has no usable training files.")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    JOB.write_text(json.dumps({"state": "running", "started": datetime.now().isoformat(timespec="seconds"), "heartbeat": time.time(),
                               "quick": bool(quick), "by": admin["username"]}), encoding="utf-8")
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "train_job.py")] + (["--quick"] if quick else [])
    with open(LOG, "w", encoding="utf-8") as lf:
        subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    audit.log(admin["username"], "training_started", "quick" if quick else "full")