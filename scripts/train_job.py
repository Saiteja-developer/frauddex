"""Training run started from the web app.  Same work as  python run.py train [--quick]  but it reports its state in
test/outputs/train_job.json so the page can show progress.  You normally never run this file yourself."""
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import OUTPUTS_DIR, ensure_dirs  # noqa: E402

JOB = OUTPUTS_DIR / "train_job.json"
_lock = threading.Lock()


def update(**kw):
    with _lock:
        for _ in range(5):
            try:
                try:
                    d = json.loads(JOB.read_text(encoding="utf-8"))
                except Exception:
                    d = {}
                d.update(kw)
                tmp = JOB.with_suffix(".tmp")
                tmp.write_text(json.dumps(d), encoding="utf-8")
                os.replace(tmp, JOB)
                return
            except OSError:
                time.sleep(0.3)


stop = threading.Event()


def beat():
    while not stop.wait(10):
        update(heartbeat=time.time())


threading.Thread(target=beat, daemon=True).start()
try:
    ensure_dirs()
    from src.training.datasets import train_all
    done = train_all(quick="--quick" in sys.argv)
    stop.set()
    update(state="finished", ended=datetime.now().isoformat(timespec="seconds"), trained=[s.name for s in done], heartbeat=time.time())
except BaseException:
    traceback.print_exc()
    stop.set()
    update(state="failed", ended=datetime.now().isoformat(timespec="seconds"), heartbeat=time.time())
    sys.exit(1)