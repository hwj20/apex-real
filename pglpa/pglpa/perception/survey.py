"""The table's tag map and outline from the cameras, no tape (11/29: there is no tape in the lab).

Corner tags: their printed size is known, so every view of them is metric. One least-squares fit over all views
solves each corner tag's centre and yaw in the table plane together with each view's camera pose, by the
reprojection error of all tag corners (16 points per view with 4 tags). This uses the tags' plane jointly; one small
tag's PnP distance alone is ~3 % off in scale (11/27 synthetic). W: origin tag 0's centre, x toward tag 1, z up.

Outline: the table top seen in depth (points within PLANE_TOL of z = 0 in W), its biggest connected piece, convex
hull: the support polygon as it is (round, square, any), not a tag-to-edge offset.
"""
from __future__ import annotations

import cv2
import numpy as np

TABLE_IDS = (0, 1, 2, 3)
PLANE_TOL = 0.006          # m: depth points this near the table plane are the table top
CELL = 0.01                # m: the outline's grid


def _yaw(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _square(size: float) -> np.ndarray:
    h = size / 2                                     # the tag frame of apriltag._tag_pose: x right, y up, z out
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def corners(views: list[dict], size: float, it: int = 30) -> dict:
    """views: [{'K', 'pix': {tag id: (4, 2) pixel corners}}] -> {'tags': {id: (x, y, yaw rad)}, 'T_WC': [4x4 per
    view], 'rms_px', 'n_views'}. Every view needs tag 0 and one more corner tag."""
    views = [v for v in views if 0 in v["pix"] and len([i for i in v["pix"] if i in TABLE_IDS]) >= 2]
    if not views:
        raise ValueError("no view sees tag 0 and another corner tag")
    sq = _square(size)
    ids = sorted({i for v in views for i in v["pix"] if i in TABLE_IDS and i != 0})

    def pnp(c, K):
        ok, rv, tv = cv2.solvePnP(sq.astype(np.float32), c.astype(np.float32), K, None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
        T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv.ravel()
        return T

    # start: W = tag 0's frame; each tag's pose relative to tag 0, averaged over the views; each view's PnP on tag 0
    rel = {i: [] for i in ids}
    cams = []
    for v in views:
        K = np.asarray(v["K"], float)
        T0 = pnp(v["pix"][0], K)
        cams.append(np.r_[cv2.Rodrigues(T0[:3, :3])[0].ravel(), T0[:3, 3]])
        for i in ids:
            if i in v["pix"]:
                T = np.linalg.inv(T0) @ pnp(v["pix"][i], K)
                rel[i].append((T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])))
    tags0 = np.array([np.median(np.array(rel[i]), 0) for i in ids])
    x = np.r_[tags0.ravel(), np.concatenate(cams)]

    def residual(x):
        tg = {0: (0.0, 0.0, 0.0), **{i: x[3 * k:3 * k + 3] for k, i in enumerate(ids)}}
        out = []
        for j, v in enumerate(views):
            c = x[3 * len(ids) + 6 * j:3 * len(ids) + 6 * j + 6]
            for i, px in v["pix"].items():
                if i not in tg:
                    continue
                tx, ty, a = tg[i]
                P = sq @ _yaw(a).T + [tx, ty, 0.0]
                uv = cv2.projectPoints(P, c[:3], c[3:], np.asarray(v["K"], float), None)[0].reshape(-1, 2)
                out.append((uv - px).ravel())
        return np.concatenate(out)

    lam = 1e-3                                       # Levenberg-Marquardt, numeric Jacobian (no scipy here)
    r = residual(x)
    for _ in range(it):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            d = np.zeros(len(x)); d[k] = 1e-6
            J[:, k] = (residual(x + d) - r) / 1e-6
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            r2 = residual(x + step)
            if r2 @ r2 < r @ r:
                x, r, lam = x + step, r2, lam / 3
                break
            lam *= 10
            if lam > 1e8:
                break
        if lam > 1e8 or np.abs(step).max() < 1e-9:
            break
    tg = {0: np.zeros(3), **{i: x[3 * k:3 * k + 3] for k, i in enumerate(ids)}}
    # W: x along tag 0 -> tag 1 (tag 1 must be among them)
    th = np.arctan2(tg[1][1], tg[1][0]) if 1 in tg else 0.0
    Rz = _yaw(-th)
    tags = {i: (*(Rz[:2, :2] @ t[:2]), float(t[2] - th)) for i, t in tg.items()}
    T_WC = []
    M = np.eye(4); M[:3, :3] = Rz                    # W from tag-0 frame
    for j in range(len(views)):
        c = x[3 * len(ids) + 6 * j:3 * len(ids) + 6 * j + 6]
        T_CT0 = np.eye(4); T_CT0[:3, :3] = cv2.Rodrigues(c[:3])[0]; T_CT0[:3, 3] = c[3:]
        T_WC.append(M @ np.linalg.inv(T_CT0))
    return {"tags": {i: tuple(float(v) for v in t) for i, t in tags.items()}, "T_WC": T_WC,
            "rms_px": float(np.sqrt(np.mean(r ** 2))), "n_views": len(views)}


def outline(frames: list[dict], T_WC: list[np.ndarray]) -> np.ndarray:
    """The table top's outline in W (convex hull, (n, 2)) from the frames' depth at their camera poses."""
    pts = []
    for f, T in zip(frames, T_WC):
        d = f.get("depth")
        if d is None:
            continue
        K = np.asarray(f["K"], float)
        sx, sy = d.shape[1] / f["bgr"].shape[1], d.shape[0] / f["bgr"].shape[0]
        v, u = np.nonzero(d > 0)
        z = d[v, u]
        Pc = np.column_stack([(u / sx - K[0, 2]) / K[0, 0] * z, (v / sy - K[1, 2]) / K[1, 1] * z, z])
        Pw = Pc @ T[:3, :3].T + T[:3, 3]
        pts.append(Pw[np.abs(Pw[:, 2]) < PLANE_TOL, :2])
    if not pts:
        raise ValueError("no depth")
    top = np.vstack(pts)
    ij = np.floor((top - top.min(0)) / CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, np.uint8); g[ij[:, 0], ij[:, 1]] = 1
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # the dot-grid depth leaves gaps
    _, lab = cv2.connectedComponents(g)
    k = lab[ij[:, 0], ij[:, 1]]
    big = np.bincount(k[k > 0]).argmax()
    return cv2.convexHull(top[k == big].astype(np.float32))[:, 0].astype(float)
