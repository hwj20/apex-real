"""E1 recording (plan §6): one launch per call, robot still. The Pi records raw head colour + depth at the camera's
rate (record.py on the Pi); the ground-truth camera, if given, records here on the workstation clock; afterwards the
Pi's recording is copied into the trial.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/e1_record.py --object "wooden block" --speed mid --rep 3 \\
        [--seconds 8] [--gt 2]

Start it, then release the object on the ramp when it says GO. -> ~/pglpa_trials/trial_<id>/ with meta.json,
d415/ (the raw recording), gt_cam/ (frames named by workstation time). outcome.json is labelled afterwards from
gt_cam (e1_label.py).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import d415, scene_config                     # noqa: E402
from pglpa.trial_log import Trial                         # noqa: E402

API = "http://127.0.0.1:8766"


def clock_offset(k: int = 7) -> dict:
    """Pi minus workstation clock (s), from the ssh round trip with the smallest delay."""
    best = None
    for _ in range(k):
        t0 = time.time()
        out = subprocess.run(["ssh", *d415.SSH, d415.PI, "date +%s.%N"], capture_output=True, text=True, timeout=10,
                             stdin=subprocess.DEVNULL)
        t1 = time.time()
        if out.returncode == 0 and (best is None or t1 - t0 < best[0]):
            best = (t1 - t0, float(out.stdout) - (t0 + t1) / 2)
    return {"clock_offset": best[1], "clock_offset_rtt": best[0]}


def gt_capture(index: int, trial: Trial, stop: threading.Event, stats: dict) -> None:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FPS, 60)
    n, t0 = 0, time.time()
    while not stop.is_set():
        ok, img = cap.read()
        if ok:
            trial.gt_frame(img, time.time())
            n += 1
    cap.release()
    stats.update(gt_frames=n, gt_hz=n / max(1e-6, time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    ap.add_argument("--speed", choices=("short", "mid", "long"), required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--gt", type=int, default=None, help="the ground-truth camera's /dev/video index")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    trial = Trial(None, scenario="E1", object=a.object, speed=a.speed, rep=a.rep, backend="raw",
                  setup=scene_config.describe(), note=a.note, **clock_offset())
    stop, stats = threading.Event(), {}
    gt = None
    if a.gt is not None:
        gt = threading.Thread(target=gt_capture, args=(a.gt, trial, stop, stats), daemon=True)
        gt.start()
    r = requests.post(f"{API}/record/start", json={"name": trial.id, "seconds": a.seconds}, timeout=10)
    r.raise_for_status()
    time.sleep(1.5)                                        # the colour stream's warm-up (11/27: ~1.5 s)
    print("GO", flush=True)
    subprocess.run([str(Path.home() / "xlr" / "say.sh"), "go"], capture_output=True)
    time.sleep(max(0.0, a.seconds - 1.5))
    for _ in range(50):
        st = requests.get(f"{API}/record", timeout=10).json()
        if not st.get("recording"):
            break
        time.sleep(0.2)
    stop.set()
    if gt is not None:
        gt.join(5)
    d415.fetch(trial.id, trial.dir / "d415")
    trial.meta.update(record=st, **stats)
    trial.write("meta.json", trial.meta)
    trial.close()
    print(trial.dir, st, stats)


if __name__ == "__main__":
    main()
