"""gaussian v1 on real D415 frames of a resting table (11/27 night). No corner tags yet, so the table frame W comes
from a RANSAC plane fit on the depth (z = the plane's normal, origin and x from the first frame's camera); every
thing else is the backend as written: build the scene model from the first NB frames, then track the rest.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/gaussian_real_plane.py frames.pkl --boxes   (frames: a pickled
    list of client.rgbdt(1280) dicts of the resting table from one head pose; outputs go next to the frames file)
Reports per object: primitive and size, tracked fraction, pose jitter (std) and speed (should be 0), ICP rms, and
the update time; draws the models into the last frame (overlay.jpg).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from pglpa.perception import gaussian
from pglpa.perception.apriltag import TableSpec
from pglpa.perception.depth_cluster import DepthClusterPerception
from pglpa.types import SupportSurface



def cam_points(depth, K, roi=None):
    v, u = np.nonzero(depth > 0)
    if roi is not None:
        r0, r1, c0, c1 = roi
        m = (v >= r0) & (v < r1) & (u >= c0) & (u < c1)
        v, u = v[m], u[m]
    z = depth[v, u]
    return np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])


def ransac_plane(P, it=400, tol=0.006, rng=np.random.default_rng(0)):
    best = (0, None)
    for _ in range(it):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[1]) < np.cos(np.radians(45)):        # a near-horizontal plane: its normal near the camera's -y
            continue
        k = (np.abs((P - a) @ n) < tol).sum()
        if k > best[0]:
            best = (k, (n, a))
    n, a = best[1]
    inl = P[np.abs((P - a) @ n) < tol]
    c = inl.mean(0)                                    # refine: least squares on the inliers
    n = np.linalg.svd(inl - c)[2][-1]
    if n[1] > 0:                                       # up = toward the camera's -y
        n = -n
    return n, c


class PlaneFrame:
    """Stands in for AprilTagPerception's table frame: T_WC and support from the plane, update() a no-op."""

    def __init__(self, f0, roi):
        K = np.asarray(f0["K"], float)
        P = cam_points(f0["depth"], K, roi)
        n, c = ransac_plane(P[:: max(1, len(P) // 20000)])
        ex = np.array([1.0, 0, 0]) - n[0] * n; ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        R = np.vstack([ex, ey, n])                     # rows: W axes in the camera frame
        self.T_WC = np.eye(4); self.T_WC[:3, :3] = R; self.T_WC[:3, 3] = -R @ c
        Pall = cam_points(f0["depth"], K) @ R.T + self.T_WC[:3, 3]
        top = Pall[np.abs(Pall[:, 2]) < 0.006][:, :2]   # the table top (and anything else at its height)
        ij = np.floor((top - top.min(0)) / 0.02).astype(int)
        g = np.zeros(ij.max(0) + 1, np.uint8); g[ij[:, 0], ij[:, 1]] = 1
        n_, lab = cv2.connectedComponents(g)
        big = np.bincount(lab[ij[:, 0], ij[:, 1]])[1:].argmax() + 1   # the biggest connected piece = the table
        hull = cv2.convexHull(top[lab[ij[:, 0], ij[:, 1]] == big].astype(np.float32))[:, 0]
        self.support = SupportSurface("table", hull.astype(float))
        self.height = float(-c @ n)                    # camera height above the plane

    def update(self, frame):
        pass


def patched_dc(pf):
    def make(table, dist=None):
        dc = DepthClusterPerception(table, dist)
        dc.tags = pf
        return dc
    return make


def project(T_WC, K, P):
    Pc = (P - T_WC[:3, 3]) @ T_WC[:3, :3]
    return (Pc[:, :2] / Pc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("--nb", type=int, default=10, help="frames to build from")
    ap.add_argument("--roi", default="140,420,120,880", help="rows0,rows1,cols0,cols1 of the table top (1280x720)")
    ap.add_argument("--label", action="store_true", help="name by crops (only without --boxes)")
    ap.add_argument("--boxes", action="store_true", help="objects from the VLM's boxes in the first frame")
    a = ap.parse_args()
    HERE = a.frames.parent
    frames = pickle.load(open(a.frames, "rb"))
    roi = tuple(map(int, a.roi.split(",")))
    pf = PlaneFrame(frames[0], roi)
    print(f"plane: camera {pf.height:.3f} m above it, table polygon {len(pf.support.polygon)} pts, "
          f"area {cv2.contourArea(pf.support.polygon.astype(np.float32)):.2f} m^2")
    gaussian.DepthClusterPerception = patched_dc(pf)
    table = TableSpec(0.08, 0.06, {})

    t0 = time.perf_counter()
    boxes = None
    if a.boxes:
        boxes = gaussian.vlm_boxes(frames[0])
        print(f"VLM: {len(boxes)} boxes in {time.perf_counter() - t0:.1f} s:", [b[0] for b in boxes])
        t0 = time.perf_counter()
    model = gaussian.SceneModel.build(frames[: a.nb], table, boxes=boxes)
    print(f"build: {len(model.objects)} objects in {time.perf_counter() - t0:.1f} s")
    if a.label and not a.boxes:
        model.label(frames[0], pf.T_WC)
    model.save(HERE / "scene_model")

    per = gaussian.GaussianPerception(model, table)
    track = {k: [] for k in model.objects}
    secs, rms = [], {k: [] for k in model.objects}
    rest = frames[a.nb:]
    for f in rest:
        f = {**f, "depth_dt": 0.0}
        t0 = time.perf_counter()
        b = per.update(f)
        secs.append(time.perf_counter() - t0)
        for o in b.objects:
            track[o.id].append((o.T_WO[:3, 3].copy(), o.v[:3].copy()))
            rms[o.id].append(per.rms[o.id])

    print(f"update: median {np.median(secs[1:]) * 1000:.0f} ms, p90 {np.percentile(secs[1:], 90) * 1000:.0f} ms "
          f"({1 / np.median(secs[1:]):.0f} Hz) over {len(rest)} frames")
    print("| id | label | proxy | size (mm) | at (W, mm) | fit rms (mm) | tracked | pos std (mm) | |v| med (mm/s) | icp rms (mm) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, o in model.objects.items():
        tr = track[k]
        if tr:
            p = np.array([x[0] for x in tr]); v = np.array([x[1] for x in tr])
            sd = f"{np.linalg.norm(p.std(0)) * 1000:.1f}"
            vm = f"{np.median(np.linalg.norm(v, axis=1)) * 1000:.0f}"
            rr = f"{np.median(rms[k]) * 1000:.1f}"
        else:
            sd = vm = rr = "-"
        best = min(o.fit_rms, key=o.fit_rms.get) if o.fit_rms else ""
        print(f"| {k} | {o.label} | {o.geom.kind} | {[round(s * 1000) for s in o.geom.size]} | "
              f"{(o.T_rest[:3, 3] * 1000).round().astype(int).tolist()} | {o.fit_rms.get(best, 0) * 1000:.1f} | "
              f"{len(tr)}/{len(rest)} | {sd} | {vm} | {rr} |")

    img = frames[-1]["bgr"].copy()
    K = np.asarray(frames[-1]["K"], float)
    rng = np.random.default_rng(1)
    for k, o in model.objects.items():
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        T = o.T_rest
        mu = o.mu @ T[:3, :3].T + T[:3, 3]
        for u, v in project(pf.T_WC, K, mu[:: max(1, len(mu) // 400)]).astype(int):
            cv2.circle(img, (u, v), 2, col, -1)
        u, v = project(pf.T_WC, K, T[:3, 3][None])[0].astype(int)
        cv2.putText(img, f"{k} {o.label}", (u - 40, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    col, 2)
    hull = project(pf.T_WC, K, np.c_[pf.support.polygon, np.zeros(len(pf.support.polygon))]).astype(np.int32)
    cv2.polylines(img, [hull], True, (0, 255, 255), 2)
    out = HERE / ("overlay_boxes.jpg" if a.boxes else "overlay.jpg")
    cv2.imwrite(str(out), img)
    print("overlay:", out)


if __name__ == "__main__":
    sys.exit(main())
