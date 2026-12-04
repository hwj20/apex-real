"""The launched object's path from the ground-truth camera's 30 fps frames (12/2): for a red can on the wooden table.

    python scripts/real_tracks.py <trial dir> [...] --out ~/pglpa_trials/tracks_1202

The can is the red blob inside the kept table region; its centroid's ray meets the plane z = the can's radius. The
camera's pose comes from the table's corner tags, as for everything else. Writes <out>/<trial>.npz (t, x, y) and
prints the launch (peak speed), the free roll's deceleration and where it ended.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import gt, scene_config                                   # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("trials", nargs="+", type=Path)
ap.add_argument("--out", type=Path, default=Path.home() / "pglpa_trials" / "tracks_1202")
ap.add_argument("--radius", type=float, default=0.031)
a = ap.parse_args()
cal = json.loads(gt.CAL.read_text())
K, dist = np.array(cal["K"], float), np.array(cal["dist"], float)
a.out.mkdir(parents=True, exist_ok=True)
for d in a.trials:
    files = sorted((d / "gt_cam").glob("*.jpg"), key=lambda p: float(p.stem))
    per = AprilTagPerception({}, scene_config.TABLE, dist=dist)
    for f in files[::15]:
        per.update({"bgr": cv2.imread(str(f)), "K": K, "t": 0.0})
        if per.T_WC is not None:
            break
    if per.T_WC is None:
        print(d.name, "no table frame"); continue
    R, c = per.T_WC[:3, :3], per.T_WC[:3, 3]
    rows = []
    for f in files:
        img = cv2.imread(str(f))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 130) & (hsv[..., 2] > 70)).astype(np.uint8)
        red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(red)
        if n < 2:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[k, cv2.CC_STAT_AREA] < 150:
            continue
        uv = cv2.undistortPoints(np.array([[cen[k]]], np.float32), K, dist).ravel()
        ray = R @ np.array([uv[0], uv[1], 1.0])
        s = (a.radius - c[2]) / ray[2]
        p = c + s * ray
        rows.append((float(f.stem), p[0], p[1], st[k, cv2.CC_STAT_AREA]))
    T = np.array(rows)
    if len(T) < 30:
        print(d.name, "can seen in", len(T), "frames"); continue
    t = T[:, 0] - T[0, 0]
    np.savez(a.out / f"{d.name}.npz", t=t, x=T[:, 1], y=T[:, 2], area=T[:, 3], t0=T[0, 0])
    # speed along the path over 0.2 s
    k = 6
    tm = (t[k:] + t[:-k]) / 2
    v = np.hypot(T[k:, 1] - T[:-k, 1], T[k:, 2] - T[:-k, 2]) / (t[k:] - t[:-k])
    ipk = int(np.argmax(v))
    print(f"{d.name}: seen {len(T)} frames over {t[-1]:.1f} s; start ({T[0,1]:.2f},{T[0,2]:.2f}) end ({T[-1,1]:.2f},{T[-1,2]:.2f}); "
          f"peak {v[ipk]:.2f} m/s at t={tm[ipk]:.2f}")
    print("   speed every 0.2 s from 0.6 s before the peak: " + " ".join(f"{x:.2f}" for x in v[max(0, ipk - 18)::6][:30]))
