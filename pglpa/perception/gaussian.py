"""gaussian: the paper's perception backend (plan §4.3), v1.1 (11/27 night, after the first real table).

Offline (build): the head looks at the resting scene from a few views; each view's depth goes into W through the
camera pose from the corner tags; everything above the table is fused. Objects: with the VLM's boxes (vlm_boxes, one
call on the first view: names and boxes), each fused point goes to the smallest box it projects into, then to that
box's biggest 3D-connected piece; without boxes, separate 3D clusters (fine on a sparse table, merges touching
objects on a real one). Each object becomes a set of Gaussians in its own frame (a 5 mm voxel's mean = the centre,
its mean colour, its spread = the scale, the views that saw it = the opacity) plus a collision proxy: the primitive
(sphere, box, upright or lying cylinder) fitted to the points' distances to its surface AND to how far its surface
sits in space the cameras saw through (free space: a partial view otherwise lets a primitive swell into the unseen).
The VLM's name gives the language model's mass and friction ranges (cached).

Online (update): per depth frame, the points above the table with their colours. Each tracked object registers its
Gaussians to the observed points within 2 cm of its surface at its predicted pose (ICP, observed -> model nearest
neighbour in position and colour; a ball around the centre would take touching neighbours' points), all tracked
objects in parallel; the pose feeds the constant-velocity filter, the ICP residual its measurement noise. A lost
object is looked for first where it was last seen (the rest pose to start), then (one lost object per frame) by the
best ICP fit over the clusters of points no tracked object explains, accepted only if its camera-facing surface is
seen (identity, shape and semantics come from the model, not per frame).

Deviations from the plan, to report (§9): no trained 3DGS yet (v1 uses the Gaussians' centres and colours, so the
fused voxels stand in; training needs the GPU, which the Qwen server holds); the online mask is geometric (near the
predicted surface) instead of a 2D segmenter (no GPU for one at 15 Hz); the collision proxy is the best primitive,
not a convex decomposition (the rollouts' rolling contact is defined for round primitives); rotation comes from ICP
but angular velocity is not filtered (the rollouts derive spin from v for rolling shapes).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..types import CollisionProxy, ObjectBelief, SceneBelief
from .apriltag import AprilTagPerception, CVFilter, TableSpec
from .depth_cluster import DepthClusterPerception

VOX = 0.005             # m, Gaussian spacing in the model
OBS_MAX = 300           # observed points per object per frame
ICP_IT = 12
ACCEPT = 0.006          # m, ICP RMS for a fit to count
NOISE_MIN = 0.002       # m, floor of the position measurement noise
LOST_S = 1.0
COVER_R = 0.012         # m
COVER_MIN = 0.6         # share of the camera-facing model seen, to (re)acquire an object
W_RGB = 0.02            # m per unit of colour distance (0-1 RGB) in the registration's nearest neighbour
MAX_PTS = 200000        # depth points per frame (as depth_cluster)


@dataclass
class GaussianObject:
    id: str
    mu: np.ndarray                  # (M, 3) centres in the object frame
    rgb: np.ndarray                 # (M, 3) 0-1
    scale: np.ndarray               # (M,) m
    alpha: np.ndarray               # (M,)
    geom: CollisionProxy
    T_rest: np.ndarray              # 4x4, the pose at build time (in W)
    label: str = "object"
    mass_range: tuple = (0.02, 0.5)
    friction_range: tuple = (0.2, 0.8)
    protected: bool = False
    fit_rms: dict = field(default_factory=dict)

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.mu, axis=1).max())


# ---------------------------------------------------------------- primitive fit
def _sdf(kind: str, size, Q: np.ndarray) -> np.ndarray:
    """Signed distance of points Q (object frame) to the proxy's surface."""
    if kind == "sphere":
        return np.linalg.norm(Q, axis=1) - size[0]
    if kind == "box":
        d = np.abs(Q) - np.asarray(size)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    r, hh = size
    d = np.c_[np.hypot(Q[:, 0], Q[:, 1]) - r, np.abs(Q[:, 2]) - hh]
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _nelder_mead(f, x0, step, iters: int = 300) -> np.ndarray:
    n = len(x0)
    X = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    F = [f(x) for x in X]
    for _ in range(iters):
        o = np.argsort(F); X = [X[i] for i in o]; F = [F[i] for i in o]
        c = np.mean(X[:-1], 0)
        xr = c + (c - X[-1]); fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - X[-1]); fe = f(xe)
            X[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            X[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (X[-1] - c); fc = f(xc)
            if fc < F[-1]:
                X[-1], F[-1] = xc, fc
            else:
                X = [X[0]] + [X[0] + 0.5 * (x - X[0]) for x in X[1:]]; F = [F[0]] + [f(x) for x in X[1:]]
    return X[int(np.argmin(F))]


def _frame(kind: str, q: np.ndarray):
    """A candidate's parameters -> (proxy size, R, centre). Every candidate rests on z = 0."""
    up = np.array([0, 0, 1.0])
    if kind == "sphere":
        cx, cy, r = q
        return (abs(r),), np.eye(3), np.array([cx, cy, abs(r)])
    if kind == "box":
        cx, cy, yaw, hx, hy, hz = q
        return (abs(hx), abs(hy), abs(hz)), _rz(yaw), np.array([cx, cy, abs(hz)])
    if kind == "cylinder":
        cx, cy, r, hh = q
        return (abs(r), abs(hh)), np.eye(3), np.array([cx, cy, abs(hh)])
    cx, cy, yaw, r, hh = q                                              # lying cylinder, axis along yaw
    ax = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return (abs(r), abs(hh)), np.column_stack([up, np.cross(ax, up), ax]), np.array([cx, cy, abs(r)])


def _unit_surface(kind: str, n: int = 400) -> np.ndarray:
    """Fixed samples on the unit primitive's surface (sphere r 1; box half-sizes 1; cylinder r 1, half height 1)."""
    rng = np.random.default_rng(0)
    if kind == "sphere":
        d = rng.normal(size=(n, 3))
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    if kind == "box":
        q = rng.uniform(-1, 1, (n, 3))
        ax = rng.integers(0, 3, n)
        q[np.arange(n), ax] = np.sign(rng.uniform(-1, 1, n))
        return q
    a = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(-1, 1, n)
    cap = rng.uniform(0, 1, n) < 0.3
    r = np.where(cap, np.sqrt(rng.uniform(0, 1, n)), 1.0)
    z = np.where(cap, np.sign(z), z)
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def _scale(kind: str, size) -> np.ndarray:
    if kind == "sphere":
        return np.full(3, size[0])
    if kind == "box":
        return np.asarray(size, float)
    return np.array([size[0], size[0], size[1]])


def _seen_through(views, X: np.ndarray, tol: float = 0.015) -> np.ndarray:
    """How far (m) past each point X (W) some view's depth saw, i.e. how deep X sits in space a camera saw to be
    empty (0 where every view saw X's surface, saw in front of it, or saw nothing there)."""
    worst = np.zeros(len(X))
    for T_WC, K, D in views:
        Xc = (X - T_WC[:3, 3]) @ T_WC[:3, :3]
        z = Xc[:, 2]
        ok = z > 0.05
        u = np.round(Xc[:, 0] / np.where(ok, z, 1) * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(Xc[:, 1] / np.where(ok, z, 1) * K[1, 1] + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < D.shape[1]) & (v >= 0) & (v < D.shape[0])
        d = np.zeros(len(X))
        d[ok] = D[v[ok], u[ok]]
        worst = np.maximum(worst, np.where(ok & (d > 0), np.maximum(d - z - tol, 0), 0))
    return worst


def dense_depth(depth: np.ndarray, k: int = 5) -> np.ndarray:
    """The D415's registered depth fills a dot grid (~1/3 of the colour pixels): each empty pixel takes the mean
    of the valid ones within k x k (0 where there are none), for looking depth up at arbitrary pixels."""
    m = (depth > 0).astype(np.float32)
    s = cv2.blur(depth.astype(np.float32), (k, k))
    c = cv2.blur(m, (k, k))
    return np.where(depth > 0, depth, np.where(c > 0, s / np.maximum(c, 1e-6), 0)).astype(np.float32)


TIE = 0.0015         # m: proxies whose fits differ by less than this are a tie the geometry cannot settle


def fit_proxy(P: np.ndarray, views: list | None = None, shape: str | None = None
              ) -> tuple[CollisionProxy, np.ndarray, dict]:
    """The primitive whose surface best explains points P (W, an object resting on z = 0) -> (proxy, T_WO of its
    frame, {kind: rms}). Each candidate's parameters are least-squares fits of: the points' distances to its surface,
    and (views: [(T_WC, K, dense depth)]) how deep its surface sits in space the cameras saw through. Without the
    second term a view from one side lets a primitive swell into the unseen space behind (11/27 night, real table:
    a 16 m sphere through a flat object's visible face). The bounding rectangle and the top only start the fit.
    shape: the kind the object's name says ('cylinder' for a bottle, llm.shape_of): it wins a tie, never a clear fit
    (12/1: a glass bottle fit a box 7.4 mm, a cylinder 7.6 mm; glass edges are noisy in depth)."""
    Q = P if len(P) <= 800 else P[np.random.default_rng(0).choice(len(P), 800, replace=False)]
    top = float(np.percentile(P[:, 2], 98))
    (cx, cy), (a, b), ang = cv2.minAreaRect(P[:, :2].astype(np.float32))
    yaw = np.radians(ang) if a >= b else np.radians(ang + 90)          # along the long side
    L, S = max(a, b), min(a, b)
    starts = {"sphere": [cx, cy, top / 2], "box": [cx, cy, yaw, L / 2, S / 2, top / 2],
              "cylinder": [cx, cy, (L + S) / 4, top / 2], "cylinder_lying": [cx, cy, yaw, top / 2, L / 2]}
    fits, rms = {}, {}
    for name, q0 in starts.items():
        kind = name.split("_")[0]

        U = _unit_surface(kind)

        def cost(q, kind=kind, name=name, U=U):
            size, R, c = _frame(name, q)
            e = float(np.mean(_sdf(kind, size, (Q - c) @ R) ** 2))
            if views:
                X = (U * _scale(kind, size)) @ R.T + c
                e += float(np.mean(np.minimum(_seen_through(views, X), 0.05) ** 2))
            return e
        step = [0.005 if i != 2 or name in ("sphere", "cylinder") else 0.2 for i in range(len(q0))]
        q = _nelder_mead(cost, q0, step)
        e = float(np.sqrt(cost(q)))
        rms[name] = e
        fits[name] = (e, kind, *_frame(name, q))
    best = min(fits.values(), key=lambda f: f[0])
    tied = [f for f in fits.values() if f[0] <= best[0] + TIE and f[1] == shape]
    _, kind, size, R, c = min(tied, key=lambda f: f[0]) if tied else best
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = c
    return CollisionProxy(kind, tuple(float(s) for s in size)), T, rms


def _gaussians(P: np.ndarray, C: np.ndarray, views: np.ndarray, n_views: int):
    """Voxel-grid Gaussians of points P (object frame) with colours C and the view index of each point."""
    key = np.floor(P / VOX).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    n = len(cnt)
    mu = np.zeros((n, 3)); np.add.at(mu, inv, P); mu /= cnt[:, None]
    rgb = np.zeros((n, 3)); np.add.at(rgb, inv, C); rgb /= cnt[:, None]
    sq = np.zeros(n); np.add.at(sq, inv, ((P - mu[inv]) ** 2).sum(1))
    scale = np.maximum(np.sqrt(sq / cnt / 3), VOX / 4)
    seen = np.zeros((n, n_views), bool); seen[inv, views] = True
    return mu, rgb, scale, seen.sum(1) / n_views


# ---------------------------------------------------------------- the model
def _parabola(h, r_pos):
    """Sightings [(t, xy)] -> a quadratic in time per axis: (position, velocity, acceleration at the last
    sighting, the 3x3 covariance of the coefficients (the same for x and y), residual variance)."""
    T = np.array([t for t, _ in h]) - h[-1][0]
    P = np.array([p for _, p in h])
    X = np.c_[np.ones(len(T)), T, T ** 2]
    c = np.linalg.lstsq(X, P, rcond=None)[0]
    s2 = float(((X @ c - P) ** 2).sum()) / (2 * (len(h) - 3)) if len(h) > 3 else 0.0
    return c[0], c[1], 2 * c[2], max(s2, r_pos ** 2) * np.linalg.inv(X.T @ X)


REST_S = 0.8            # s a body has to stay within the position noise of one place to count as at rest
FRESH = 4               # sightings the motion is fitted to while there is no stretch of free motion to fit


def motion_of_track(track, t: float | None = None, r_pos: float = 0.004):
    """How a body is moving, from its sightings [(t, position)] -> dict: position p and velocity v (xy) at time t
    (default: the last sighting), their 4x4 covariance (x, y, vx, vy), decel = how fast it is slowing along its
    path (mean, std; m/s^2; (nan, inf) = not known), driven = the speed it may still gain (m/s; 0 unless it is
    being sped up). None with fewer than 3 sightings.

    A body on the table rests, is driven (a hand, a stick) and then let go; from then on its motion is predictable:
    - all sightings of the last REST_S or more within the position noise of one place: at rest;
    - the stretch since it was fastest, once that is 5 sightings and 0.5 s long, is free motion: one parabola
      through it gives position, velocity and the deceleration (12/2 sim: fitted across the end of the push, the
      deceleration swung from -0.16 through +0.05 to the true 0.025 over a second);
    - before that, a parabola through the last FRESH sightings: it follows a speed that is changing. If it shows
      the body speeding up (by two standard deviations), something is driving it and its speed at release is not
      known: `driven` is that acceleration times the fit's own span - the drive may stop now or go on for as long
      again as has been seen of it, and rollouts draw from that (rollout.run).
    12/3 (held-out seed 4): the velocity used to come from a constant-velocity filter, which lags through a push.
    Decisions taken as the push ended started their rollouts 20-40 % below the released speed (0.14 for 0.23 m/s),
    every candidate read 'in place in time', and the hand came 0.3-0.5 s after the can."""
    h = [(tt, np.asarray(p, float)[:2]) for tt, p in track if track[-1][0] - tt <= DECEL_WINDOW]
    if len(h) < 3:
        return None
    P_ = np.array([p for _, p in h])
    # at rest: it has not left its place for REST_S. Rest is a statement about a stretch of time: three sightings
    # of a body that has just started to move are also within the noise of one place (12/3 dev: read as rest,
    # a launch was taken up one frame later, and the hand was late)
    if h[-1][0] - h[0][0] >= REST_S and np.linalg.norm(P_ - P_.mean(0), axis=1).max() < 3 * r_pos:
        T = np.array([tt for tt, _ in h]) - h[-1][0]
        X = np.c_[np.ones(len(T)), T]
        C = r_pos ** 2 * np.linalg.inv(X.T @ X)                     # of a straight line through the sightings
        return dict(p=P_.mean(0), v=np.zeros(2), cov=np.kron(C, np.eye(2)), decel=(float("nan"), float("inf")),
                    driven=0.0)
    free = h
    if len(h) >= 4:                                   # speeds between sightings, each smoothed with its neighbours
        t_ = np.array([tt for tt, _ in h]); P_ = np.array([p for _, p in h])
        u = np.linalg.norm(np.diff(P_, axis=0), axis=1) / np.maximum(np.diff(t_), 1e-3)
        u = np.convolve(np.pad(u, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        free = h[int(np.argmax(u)):]
    is_free = len(free) >= 5 and free[-1][0] - free[0][0] >= 0.5 and np.linalg.norm(free[-1][1] - free[0][1]) >= 0.03
    p, v, acc, C = _parabola(free if is_free else h[-FRESH:], r_pos)
    dt = 0.0 if t is None else max(0.0, t - h[-1][0])
    J = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt]]) @ np.diag([1, 1, 2])
    p, v = p + v * dt + acc * dt ** 2 / 2, v + acc * dt
    cov = np.kron(J @ C @ J.T, np.eye(2))                        # (x, y, vx, vy)
    speed = float(np.linalg.norm(v))
    along, sd_a = (float(acc @ v) / speed if speed > 1e-6 else 0.0), float(2 * np.sqrt(C[2, 2]))
    out = dict(p=p, v=v, cov=cov, decel=(float("nan"), float("inf")), driven=0.0)
    if is_free:
        out["decel"] = (-along, sd_a)
    elif along > 2 * sd_a:
        out["driven"] = along * (h[-1][0] - h[-FRESH:][0][0])
    return out


def believed(o_id, label, T, cov_rot, motion, kf, geom, mass_range, friction_range, protected) -> ObjectBelief:
    """The belief of one body: its pose T, and its motion from motion_of_track (kf = (x, P) of the constant-velocity
    filter stands in while there are fewer than 3 sightings)."""
    cov = np.zeros((12, 12))
    cov[3:6, 3:6] = cov_rot
    cov[9:, 9:] = np.eye(3) * 0.5 ** 2
    if motion is None:
        x, P = kf
        cov[:3, :3], cov[6:9, 6:9], cov[:3, 6:9], cov[6:9, :3] = P[:3, :3], P[3:, 3:], P[:3, 3:], P[3:, :3]
        return ObjectBelief(o_id, label, T, np.r_[x[3:], 0, 0, 0], cov, geom, mass_range, friction_range, protected)
    T = T.copy()
    T[:2, 3] = motion["p"]
    M = motion["cov"]
    cov[:2, :2], cov[6:8, 6:8], cov[:2, 6:8], cov[6:8, :2] = M[:2, :2], M[2:, 2:], M[:2, 2:], M[2:, :2]
    return ObjectBelief(o_id, label, T, np.r_[motion["v"], 0, 0, 0, 0], cov, geom, mass_range, friction_range,
                        protected, decel=motion["decel"], driven=motion["driven"])


class SceneModel:
    def __init__(self, objects: list[GaussianObject]):
        self.objects = {o.id: o for o in objects}

    @classmethod
    def build(cls, frames: list[dict], table: TableSpec, dist=None, stride: int = 2,
              boxes: list | None = None, box_view: int = 0) -> "SceneModel":
        """frames: static views of the resting scene ({'bgr', 'K', 'depth'}), each seeing some corner tags.
        boxes: [(name, (x0, y0, x1, y1) pixels in frames[box_view])], the VLM's objects (vlm_boxes): each fused point
        goes to the smallest box it projects into in that view, then to that box's biggest 3D-connected piece (a box
        also covers what is behind and beside its object). Without boxes, objects are the separate clusters on the
        table (11/27 night, real table: touching objects merge, so clutter needs the boxes)."""
        dc = DepthClusterPerception(table, dist)
        P, C, V = [], [], []
        T0 = K0 = None
        views = []
        pick = set(np.linspace(0, len(frames) - 1, min(4, len(frames))).round().astype(int))
        for k, f in enumerate(frames):
            dc.tags.update({**f, "t": float(k)})
            if dc.T_WC is None or f.get("depth") is None:
                continue
            if k == box_view:
                T0, K0 = dc.T_WC.copy(), np.asarray(f["K"], float)
            if k in pick:
                views.append((dc.T_WC.copy(), np.asarray(f["K"], float), dense_depth(f["depth"])))
            Pk, Ck = _points_with_colour(dc, f, stride)
            P.append(Pk); C.append(Ck); V.append(np.full(len(Pk), k))
        if not P:
            raise RuntimeError("no view saw the corner tags (with depth): no table frame to build in")
        P, C, V = np.vstack(P), np.vstack(C), np.concatenate(V)
        if boxes:
            if T0 is None:
                raise RuntimeError("the boxes' view has no table frame or no depth")
            Pc = (P - T0[:3, 3]) @ T0[:3, :3]
            uv = (Pc[:, :2] / Pc[:, 2:]) * [K0[0, 0], K0[1, 1]] + [K0[0, 2], K0[1, 2]]
            area = np.full(len(P), np.inf)
            idx = np.zeros(len(P), int)
            for b, (_, (x0, y0, x1, y1)) in enumerate(boxes):
                inside = (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
                smaller = inside & ((x1 - x0) * (y1 - y0) < area)
                idx[smaller], area[smaller] = b + 1, (x1 - x0) * (y1 - y0)
            groups = [(boxes[b - 1][0], np.flatnonzero(idx == b)) for b in range(1, len(boxes) + 1)]
            groups = [(name, g[_biggest_piece(P[g])]) for name, g in groups if len(g)]
        else:
            lo = P[:, :2].min(0)
            ij = np.floor((P[:, :2] - lo) / 0.01).astype(int)
            grid = np.zeros(ij.max(0) + 1, np.uint8); grid[ij[:, 0], ij[:, 1]] = 1
            n, lab = cv2.connectedComponents(grid, connectivity=8)
            idx = lab[ij[:, 0], ij[:, 1]]
            groups = [("object", np.flatnonzero(idx == k)) for k in range(1, n)]
        objs = []
        for name, g in groups:
            if len(g) < 100 or np.percentile(P[g, 2], 95) < 0.015:      # flat things (paper, tags) are the table's
                continue
            from .. import llm
            try:
                shape = llm.shape_of(name) if name != "object" else None
            except Exception:                               # noqa: BLE001 - no VLM: the geometry alone decides
                shape = None
            geom, T, rms = fit_proxy(P[g], views, shape)
            Q = (P[g] - T[:3, 3]) @ T[:3, :3]
            mu, rgb, scale, alpha = _gaussians(Q, C[g], V[g], len(frames))
            objs.append(GaussianObject(f"g{len(objs)}", mu, rgb, scale, alpha, geom, T, label=name, fit_rms=rms))
        return cls(objs)

    def save(self, path: Path) -> None:
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        meta = []
        for o in self.objects.values():
            np.savez(path / f"{o.id}.npz", mu=o.mu, rgb=o.rgb, scale=o.scale, alpha=o.alpha, T_rest=o.T_rest)
            meta.append({"id": o.id, "label": o.label, "geom": [o.geom.kind, list(o.geom.size)],
                         "mass_range": list(o.mass_range), "friction_range": list(o.friction_range),
                         "protected": o.protected, "fit_rms": o.fit_rms})
        (path / "objects.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, path: Path) -> "SceneModel":
        path = Path(path)
        objs = []
        for m in json.loads((path / "objects.json").read_text()):
            z = np.load(path / f"{m['id']}.npz")
            objs.append(GaussianObject(m["id"], z["mu"], z["rgb"], z["scale"], z["alpha"],
                                       CollisionProxy(m["geom"][0], tuple(m["geom"][1])), z["T_rest"], m["label"],
                                       tuple(m["mass_range"]), tuple(m["friction_range"]), m["protected"],
                                       m.get("fit_rms", {})))
        return cls(objs)

    def label(self, frame: dict, T_WC: np.ndarray) -> None:
        """Name each object with the VLM from a crop of one frame, then ask for its physics ranges."""
        from .. import llm
        import base64  # noqa: F401  (chat_json encodes)
        K = np.asarray(frame["K"], float)
        for o in self.objects.values():
            P = o.mu @ o.T_rest[:3, :3].T + o.T_rest[:3, 3]
            Pc = (P - T_WC[:3, 3]) @ T_WC[:3, :3]
            uv = (Pc @ K.T)[:, :2] / Pc[:, 2:]
            pad = 0.3 * (uv.max(0) - uv.min(0)).max() + 10          # some surroundings, in proportion to its size
            x0, y0 = np.maximum(uv.min(0) - pad, 0).astype(int)
            x1, y1 = np.minimum(uv.max(0) + pad, frame["bgr"].shape[1::-1]).astype(int)
            crop = frame["bgr"][y0:y1, x0:x1]
            # a small thing is a small crop, and the model named a 50-pixel rubber duck a 'glass yellow bead'
            # (12/2): it is shown at least 336 pixels across
            if max(crop.shape[:2]) < 336:
                f = 336 / max(crop.shape[:2])
                crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            ok, jpg = cv2.imencode(".jpg", crop)
            ans, _, _ = llm.chat_json("Name the object in this image in two or three words, and say what it is made "
                                      "of (e.g. glass, 'jar'; fabric, 'plush toy').",
                                      {"type": "object", "properties": {
                                          "material": {"enum": ["glass", "ceramic", "metal", "plastic", "paper",
                                                                "wood", "fabric", "rubber", "food", "other"]},
                                          "name": {"type": "string", "maxLength": 40}},
                                       "required": ["material", "name"]}, max_tokens=30, image_jpg=jpg.tobytes())
            # the material is what a fall or a knock costs (12/1: 'coffee bottle' bumped 0.2, 'glass ...' 0.8)
            name = ans["name"].strip().lower()
            if ans["material"] != "other" and ans["material"] not in name:
                name = f"{ans['material']} {name}"
            ans["name"] = name
            o.label = ans["name"].strip().lower()
            ph = llm.physics_ranges(o.label)
            o.mass_range, o.friction_range = tuple(ph["mass"]), tuple(ph["friction"])


def _biggest_piece(P: np.ndarray, cell: float = 0.01) -> np.ndarray:
    """Mask of the biggest 26-connected piece of points P on a cell grid."""
    key = np.floor(P / cell).astype(np.int64)
    vox, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    lookup = {tuple(v): i for i, v in enumerate(vox)}
    lab = np.full(len(vox), -1)
    nb = [np.array(d) for d in np.ndindex(3, 3, 3)]
    n = 0
    for s0 in range(len(vox)):
        if lab[s0] >= 0:
            continue
        lab[s0], stack = n, [s0]
        while stack:
            i = stack.pop()
            for d in nb:
                j = lookup.get(tuple(vox[i] + d - 1))
                if j is not None and lab[j] < 0:
                    lab[j] = n; stack.append(j)
        n += 1
    sizes = np.bincount(lab[inv], minlength=n)
    return lab[inv] == sizes.argmax()


def vlm_boxes(frame: dict, timeout: float = 60.0) -> list:
    """The VLM's separate objects on the table top in one colour image -> [(name, (x0, y0, x1, y1) pixels)]
    (Qwen-VL grounding: coordinates 0-1000 of the image)."""
    from .. import llm
    img = frame["bgr"]
    ok, jpg = cv2.imencode(".jpg", img)
    schema = {"type": "object", "properties": {"objects": {"type": "array", "items": {
        "type": "object", "properties": {"name": {"type": "string", "maxLength": 40},
                                         "bbox_2d": {"type": "array", "items": {"type": "integer"},
                                                     "minItems": 4, "maxItems": 4}},
        "required": ["name", "bbox_2d"]}}}, "required": ["objects"]}
    ans, _, _ = llm.chat_json("List every separate object standing or lying on the table top (not the table, not "
                              "things beside or behind it). The square black-and-white QR-like markers stuck flat on "
                              "the table, papers and cables are part of the table: do not list them. For each give a short name that says "
                              "what it is made of when that matters (glass, plastic, metal...) and its bounding box "
                              "bbox_2d = [x1, y1, x2, y2] in the image, coordinates scaled 0-1000.", schema,
                              max_tokens=1200, timeout=timeout, image_jpg=jpg.tobytes())
    H, W = img.shape[:2]
    return [(o["name"].strip().lower(), (o["bbox_2d"][0] * W / 1000, o["bbox_2d"][1] * H / 1000,
                                         o["bbox_2d"][2] * W / 1000, o["bbox_2d"][3] * H / 1000))
            for o in ans["objects"]]


def _points_with_colour(dc: DepthClusterPerception, f: dict, stride: int):
    """Every valid depth pixel (see DepthClusterPerception.points), with its colour, above the table in W."""
    depth, K = f["depth"], np.asarray(f["K"], float)
    v, u = np.nonzero(depth > 0)
    stride = stride or max(1, -(-len(v) // MAX_PTS))
    v, u = v[::stride], u[::stride]
    z = depth[v, u]
    Pc = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    P = Pc @ dc.T_WC[:3, :3].T + dc.T_WC[:3, 3]
    C = f["bgr"][v, u][:, ::-1] / 255.0
    keep = (P[:, 2] > 0.008) & (P[:, 2] < 0.30)
    P, C = P[keep], C[keep]
    keep = dc.support.contains(P[:, :2])
    return P[keep], C[keep]


# ---------------------------------------------------------------- registration
class ModelTree:
    """Nearest-neighbour search over one object's Gaussian centres. The model is fixed in its own frame, so the
    tree is built once and the observed points are moved into the object frame per query."""

    def __init__(self, mu: np.ndarray, rgb: np.ndarray | None = None):
        self.mu = np.ascontiguousarray(mu, np.float32)
        self.index = cv2.flann_Index(self.mu, {"algorithm": 1, "trees": 1})     # one tree: ~3x faster than 4
        self.cindex = None if rgb is None else cv2.flann_Index(
            np.ascontiguousarray(np.hstack([self.mu, W_RGB * np.asarray(rgb, np.float32)]), np.float32),
            {"algorithm": 1, "trees": 1})
        j, _ = self.index.knnSearch(self.mu, 12, params={"checks": 64})   # outward normals: local plane, away
        N = self.mu[j] - self.mu[j].mean(1, keepdims=True)                 # from the centre (round, convex-ish)
        n = np.linalg.svd(N.astype(float))[2][:, 2]
        self.normal = n * np.sign((n * self.mu).sum(1, keepdims=True) + 1e-12)

    def nearest(self, Q: np.ndarray, Qc: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Nearest model point to each Q (object frame) in position and, with the model's and Q's colours, colour
        (W_RGB m per colour unit) -> (index, the combined distance)."""
        if self.cindex is not None and Qc is not None:
            index, F = self.cindex, np.hstack([Q, W_RGB * Qc])
        else:
            index, F = self.index, Q
        j, d2 = index.knnSearch(np.ascontiguousarray(F, np.float32), 1, params={"checks": 32})
        return j.ravel(), np.sqrt(np.maximum(d2.ravel(), 0))


def icp(model: ModelTree, obs: np.ndarray, T0: np.ndarray, it: int = ICP_IT,
        obs_rgb: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Pose T (object -> W) moving the model's centres onto the observed points (W): each observed point is paired
    with its nearest model point in position and colour (a partial view matches part of the model; colour keeps a
    thin or symmetric object from sliding along a surface of another colour), pairs beyond 2.5x the median distance
    are dropped, Kabsch. -> (T, geometric RMS of the kept pairs)."""
    T = T0.copy()
    rms = np.inf
    for _ in range(it):
        Ql = (obs - T[:3, 3]) @ T[:3, :3]                        # observed points in the object frame
        j, d = model.nearest(Ql, obs_rgb)
        keep = d <= max(2.5 * np.median(d), 0.003)
        A, B = model.mu[j[keep]].astype(float) @ T[:3, :3].T + T[:3, 3], obs[keep]
        rms = float(np.sqrt(np.mean(((A - B) ** 2).sum(1))))
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        dR = Vt.T @ Dg @ U.T
        dT = np.eye(4); dT[:3, :3] = dR; dT[:3, 3] = cb - dR @ ca
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < 2e-4 and abs(np.trace(dR) - 3) < 1e-6:      # 0.2 mm, ~0.06 deg
            break
    return T, rms


def coverage(model: ModelTree, T: np.ndarray, obs: np.ndarray, cam: np.ndarray, r: float = COVER_R) -> float:
    """Share of the model's camera-facing Gaussians (at pose T) with an observed point within r: an object placed
    where it is not predicts surface where the camera sees past it (a big model fits a small cluster's points with a
    low residual, 11/27, so the residual alone cannot tell identity)."""
    M = model.mu.astype(float) @ T[:3, :3].T + T[:3, 3]
    n = model.normal @ T[:3, :3].T
    face = (n * (cam - M)).sum(1) > 0.3 * np.linalg.norm(cam - M, axis=1)
    if not face.any():
        return 0.0
    D = ((M[face][:, None, :] - obs[None, :, :]) ** 2).sum(-1).min(1)
    return float(np.mean(D < r * r))


def _sub(n: int, *A):
    """The same ~n evenly spaced rows of each array in A (all of them if there are fewer)."""
    if len(A[0]) <= n:
        return A
    i = np.linspace(0, len(A[0]) - 1, n).astype(int)
    return tuple(a[i] for a in A)


# The motion model's acceleration noise. 12/1, a can pushed on the real table rolled at a steady ~0.1 m/s, but with
# the tag filter's 2 m/s^2 its velocity's sd came out 0.09-0.14 m/s, larger than the speed: rollouts sampled from it
# saw harm in 12-25 % of futures and PGLPA never acted. A released object rolls or slides with |a| well under
# 0.3 m/s^2; the push itself (the hand) is over before a prediction matters.
Q_ACC = 0.3
DECEL_WINDOW = 1.5     # s of sightings the deceleration is fitted to


REST_DZ, REST_UP = 0.015, float(np.cos(np.radians(20)))   # a body found again rests on the table: centre height, tilt


class GaussianPerception:
    needs_depth = True

    def __init__(self, model: SceneModel, table: TableSpec, dist=None):
        self.model = model
        self.dc = DepthClusterPerception(table, dist)            # table frame, camera pose, foreground points
        self.filters: dict[str, CVFilter] = {}
        self.R: dict[str, np.ndarray] = {}
        self.rms: dict[str, float] = {}
        self.last = {k: o.T_rest.copy() for k, o in model.objects.items()}   # last known pose: the rest pose first
        self.last_depth_t = None
        self.search_i = 0
        self.track = {}                                          # per object: its recent sightings (t, position)
        self.pool = ThreadPoolExecutor(8)                        # tracked objects register in parallel
        self.reg = {k: ModelTree(o.mu, o.rgb) for k, o in model.objects.items()}

    @property
    def support(self):
        return self.dc.support

    @property
    def T_WC(self):
        return self.dc.T_WC

    def update(self, frame: dict) -> SceneBelief:
        t = frame["t"]
        if frame.get("T_WC") is not None:                        # a frame that knows its camera pose (simulation):
            self.dc.tags.T_WC = np.asarray(frame["T_WC"], float)     # no corner tags to find
            if self.dc.tags.support is None:
                self.dc.tags.support = frame["support"]
        else:
            self.dc.tags.update(frame)
        depth, dt = frame.get("depth"), frame.get("depth_dt")
        t_d = t - (dt or 0.0)
        if self.T_WC is not None and depth is not None and t_d != self.last_depth_t:
            self.last_depth_t = t_d
            self._track(*_points_with_colour(self.dc, frame, None), t_d)
        return self.belief(t)

    def _accept(self, k, T, rms, t):
        f = self.filters.setdefault(k, CVFilter(q_acc=Q_ACC))
        f.r_pos = max(rms, NOISE_MIN)
        f.update(T[:3, 3], T[:3, :3], t)
        self.R[k], self.rms[k], self.last[k] = T[:3, :3], rms, T
        self.track[k] = [(tt, p) for tt, p in self.track.get(k, []) if t - tt <= 2 * DECEL_WINDOW] + [(t, T[:3, 3].copy())]

    def _fit(self, k, P, C, T0, gate, surface=True):
        """ICP of object k from T0 on the observed points near it -> (T, rms) or None. surface: the points within
        gate of the model's surface at T0 (the points this object can explain; a ball around its centre also takes
        its neighbours' points when objects touch, and they pull it off, 11/27 night); else within its radius."""
        near = np.linalg.norm(P - T0[:3, 3], axis=1) < self.model.objects[k].radius + gate
        if surface and near.any():
            _, d = self.reg[k].nearest((P[near] - T0[:3, 3]) @ T0[:3, :3])
            near[near] = d < gate
        if near.sum() < 20:
            return None
        Ps, Cs = _sub(OBS_MAX, P[near], C[near])
        return icp(self.reg[k], Ps, T0, obs_rgb=Cs)

    def _track(self, P: np.ndarray, C: np.ndarray, t: float) -> None:
        free = np.ones(len(P), bool)
        cam = self.T_WC[:3, 3]

        def claim(k, T):                                         # the points this object explains (near its surface)
            near = free & (np.linalg.norm(P - T[:3, 3], axis=1) < self.model.objects[k].radius + 0.01)
            _, d = self.reg[k].nearest((P[near] - T[:3, 3]) @ T[:3, :3])
            free[np.flatnonzero(near)[d < 0.01]] = False

        live = [k for k, f in self.filters.items() if f.t is not None and t - f.t <= LOST_S]

        def track(k):                                            # tracked: register at the predicted pose (each
            x, _ = self.filters[k].predict_to(t)                 # takes only points near its own surface, so the
            T0 = np.eye(4); T0[:3, :3] = self.R[k]; T0[:3, 3] = x[:3]   # tracked objects are independent)
            return self._fit(k, P, C, T0, 0.02)
        kept = []
        for k, r in zip(live, self.pool.map(track, live)):
            if r is not None and r[1] < ACCEPT:
                self._accept(k, *r, t)
                kept.append((k, r[0]))
        idle = [k for k in self.model.objects if k not in dict(kept)]
        if not idle:
            return
        for k, T in kept:                                        # what the tracked explain is not for the lost
            claim(k, T)
        for k in list(idle):                                     # not tracked: first where it was last seen
            r = self._fit(k, P[free], C[free], self.last[k], 0.02)
            if r is not None and r[1] < ACCEPT and coverage(self.reg[k], r[0], P[free], cam) >= COVER_MIN:
                self._accept(k, *r, t)
                claim(k, r[0])
                idle.remove(k)
        if not idle or free.sum() < 25:
            return
        self.search_i += 1                                       # the table-wide search: one lost object per frame
        idle = [idle[self.search_i % len(idle)]]
        # then: untracked clusters -> the idle model, at the cluster that fits it best. A body lost on the table is
        # resting on the table: a fit that floats above it or stands tilted is not this body, however well a
        # piece of clutter matches its surface (12/3, real: the dark coffee can's model fitted the monitor's foot,
        # 4 cm above where a lying can's centre is; the first cluster that passed was taken, and the track jumped
        # between the foot and the can at 1 m/s).
        best = None
        for c, _ in self.dc.clusters(P[free]):
            m = np.linalg.norm(P[free][:, :2] - c[:2], axis=1) < 0.15
            Q, QC = P[free][m], C[free][m]
            for k in idle:
                o = self.model.objects[k]
                for yaw in np.radians(np.arange(0, 180, 45)):
                    T0 = o.T_rest.copy()
                    T0[:3, :3] = _rz(yaw) @ o.T_rest[:3, :3]
                    T0[:2, 3] = c[:2]
                    r = self._fit(k, Q, QC, T0, 0.01, surface=False)
                    if r is None or r[1] >= ACCEPT or coverage(self.reg[k], r[0], Q, cam) < COVER_MIN:
                        continue
                    up = (r[0][:3, :3] @ o.T_rest[:3, :3].T)[2, 2]              # its rest pose's up axis, now
                    if abs(r[0][2, 3] - o.T_rest[2, 3]) > REST_DZ or up < REST_UP:
                        continue
                    if best is None or r[1] < best[2]:
                        best = (k, *r)
        if best is not None:
            self._accept(*best, t)

    def belief(self, t: float) -> SceneBelief:
        objs = []
        for k, f in self.filters.items():
            if f.t is None or t - f.t > LOST_S:
                continue
            o = self.model.objects[k]
            x, P = f.predict_to(t)
            T = np.eye(4); T[:3, :3] = self.R[k]; T[:3, 3] = x[:3]
            objs.append(believed(k, o.label, T, np.eye(3) * np.radians(3) ** 2,
                                 motion_of_track(self.track.get(k, []), t, max(self.rms.get(k, 0.0), NOISE_MIN)),
                                 (x, P), o.geom, o.mass_range, o.friction_range, o.protected))
        return SceneBelief(stamp=t, objects=objs, supports=[self.support] if self.support else [])
