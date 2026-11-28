"""Intrinsics of the ground-truth camera from the ChArUco sheet (print/charuco_gt_calib.pdf), M0.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/calib_cam.py --dev 2 [--square 0.025] [--views 25]

Hold the sheet in front of the camera and move it around (tilted, near, far, in the corners); a view is kept
every 0.7 s when at least 30 corners are seen. -> ~/.config/pglpa/gt_cam.json {K, dist, size, rms}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa.calib import charuco                          # noqa: E402

OUT = Path.home() / ".config" / "pglpa" / "gt_cam.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, required=True)
    ap.add_argument("--square", type=float, default=charuco.SQUARE)
    ap.add_argument("--views", type=int, default=25)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    b = charuco.board(a.square)
    det = cv2.aruco.CharucoDetector(b)
    cap = cv2.VideoCapture(a.dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_FPS, 60)
    obj, img, last, size = [], [], 0.0, None
    t0, n = time.time(), 0
    while len(obj) < a.views:
        ok, f = cap.read()
        if not ok:
            continue
        n += 1
        size = f.shape[1::-1]
        if time.time() - last < 0.7:
            continue
        cc, ci, _, _ = det.detectBoard(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if ci is None or len(ci) < 30:
            continue
        o, i = b.matchImagePoints(cc, ci)
        obj.append(o); img.append(i); last = time.time()
        print(f"view {len(obj)}/{a.views}: {len(ci)} corners", flush=True)
    fps = n / (time.time() - t0)
    cap.release()
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"K": K.tolist(), "dist": dist.ravel().tolist(), "size": list(size), "rms": rms,
                               "fps_seen": fps, "dev": a.dev, "square": a.square, "when": time.time()}, indent=1))
    print(f"rms {rms:.3f} px, fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}, {fps:.0f} fps -> {OUT}")


if __name__ == "__main__":
    main()
