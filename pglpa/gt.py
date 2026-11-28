"""Ground truth for E1 from the overhead camera (plan §6: '真值：俯视相机逐帧标出离开桌沿 / 首次接触的时刻与位置').

The overhead camera sees the same corner tags, so its frames get the same table frame W; the objects' tags give
their unfiltered positions frame by frame (60 Hz). Events use the simulator's own definitions, so prediction and
truth are measured alike: a fall = the centre leaves the support polygon; a contact = centre distance minus the
proxies' radii below rollout.CONTACT_EPS. Times are the workstation clock of each frame's arrival minus GT_LAG.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .perception.apriltag import AprilTagPerception
from .sim.rollout import CONTACT_EPS

GT_LAG = 0.0          # s from exposure to arrival: MEASURE for the chosen camera (a phone stopwatch filmed by it)
CAL = Path.home() / ".config" / "pglpa" / "gt_cam.json"


def tracks(gt_dir, objects, table, cal: dict | None = None) -> tuple[np.ndarray, dict, AprilTagPerception]:
    """(times, {object id: (T, 3) positions, NaN where unseen}, the perception with the table) over the frames."""
    cal = cal or json.loads(CAL.read_text())
    K, dist = np.array(cal["K"], float), np.array(cal["dist"], float)
    per = AprilTagPerception(objects, table, dist=dist)
    files = sorted(Path(gt_dir).glob("*.jpg"), key=lambda p: float(p.stem))
    T = np.array([float(p.stem) - GT_LAG for p in files])
    bid = lambda i: i if isinstance(i, str) else f"tag{i}"      # noqa: E731
    P = {bid(i): np.full((len(files), 3), np.nan) for i in objects}
    for k, f in enumerate(files):
        per.update({"bgr": cv2.imread(str(f)), "K": K, "t": T[k]})
        for i, M in per.raw.items():
            P[bid(i)][k] = M[:3, 3]
    return T, P, per


def label(times: np.ndarray, P: dict, obj: str, support, radius: dict) -> dict:
    """outcome.json for the launched object obj: the first of its fall or contact, else none."""
    p = P[obj]
    seen = ~np.isnan(p[:, 0])
    on = np.zeros(len(p), bool)
    on[seen] = support.contains(p[seen, :2])
    events = []
    k_on = np.flatnonzero(seen & on)
    if len(k_on):
        last = k_on[-1]
        after = np.flatnonzero(seen[last + 1:])
        # it left: the next sighting after its last one on the table is off it, or it is never seen again while
        # the recording goes on for at least half a second
        if (len(after) and not on[last + 1 + after[0]]) or (not len(after) and times[-1] - times[last] > 0.5):
            if len(after):
                j = last + 1 + after[0]
                w = 0.5
                t = times[last] + w * (times[j] - times[last]); pos = p[last] + w * (p[j] - p[last])
            else:
                t, pos = times[last], p[last]
            events.append({"event": "fall", "t": float(t), "pos": pos.tolist()})
    for o2, q in P.items():
        if o2 == obj:
            continue
        both = seen & ~np.isnan(q[:, 0])
        gap = np.linalg.norm(p[:, :2] - q[:, :2], axis=1) - radius[obj] - radius[o2]
        hit = np.flatnonzero(both & (gap < CONTACT_EPS))
        if len(hit):
            k = hit[0]
            events.append({"event": f"contact:{o2}", "t": float(times[k]), "pos": p[k].tolist()})
    if not events:
        return {"event": "none", "t": None, "pos": None, "source": "gt_cam_auto"}
    return {**min(events, key=lambda e: e["t"]), "source": "gt_cam_auto", "all": events}
