"""gaussian: the paper's perception backend (plan §4.3), v1.

Offline (build): the head looks at the resting scene from a few views; each view's depth goes into W through the
camera pose from the corner tags; everything above the table is fused. Separate objects are separate 3D clusters
(objects rest apart on the table, so this is the multi-view grouping: every view's points vote by where they land in
W). Each object becomes a set of Gaussians in its own frame (a 5 mm voxel's mean = the centre, its spread = the
scale, the views that saw it = the opacity) plus a collision proxy: the primitive (sphere, box, upright or lying
cylinder) whose surface best explains the Gaussian centres seen from all sides. label(): the VLM names each object
from a crop, the language model gives its mass and friction ranges (cached).

Online (update): per depth frame, the points above the table (the same as depth_cluster). Each tracked object takes
the points within its bounding radius of its predicted pose and registers its Gaussian centres to them (ICP,
observed -> model nearest neighbour, so a partial view is fine); the pose feeds the constant-velocity filter, the
ICP residual its measurement noise. Points no track claims are clustered and matched to the objects not currently
tracked by the best ICP fit over a few yaws (identity, shape and semantics come from the model, not per frame).

Deviations from the plan, to report (§9): no trained 3DGS yet (v1 uses only the Gaussians' centres, so the fused
voxels stand in; training needs the GPU, which the Qwen server holds); the online mask is geometric (above the table,
gated by the predicted pose) instead of a 2D segmenter (no GPU for one at 15 Hz); the collision proxy is the best
primitive, not a convex decomposition (the rollouts' rolling contact is defined for round primitives); rotation comes
from ICP but angular velocity is not filtered (the rollouts derive spin from v for rolling shapes).
"""
from __future__ import annotations

import json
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


def fit_proxy(P: np.ndarray) -> tuple[CollisionProxy, np.ndarray, dict]:
    """The primitive whose surface best explains points P (W, an object resting on z = 0, seen from around) ->
    (proxy, T_WO of its frame, {kind: rms}). Each candidate's parameters are least-squares fits of the points'
    distances to its surface (the bounding rectangle and the top only start it: depth noise pushes extremes out)."""
    Q = P if len(P) <= 800 else P[np.random.default_rng(0).choice(len(P), 800, replace=False)]
    top = float(np.percentile(P[:, 2], 98))
    (cx, cy), (a, b), ang = cv2.minAreaRect(P[:, :2].astype(np.float32))
    yaw = np.radians(ang) if a >= b else np.radians(ang + 90)          # along the long side
    L, S = max(a, b), min(a, b)
    starts = {"sphere": [cx, cy, top / 2], "box": [cx, cy, yaw, L / 2, S / 2, top / 2],
              "cylinder": [cx, cy, (L + S) / 4, top / 2], "cylinder_lying": [cx, cy, yaw, top / 2, L / 2]}
    best, rms = None, {}
    for name, q0 in starts.items():
        kind = name.split("_")[0]

        def cost(q, kind=kind, name=name):
            size, R, c = _frame(name, q)
            return float(np.mean(_sdf(kind, size, (Q - c) @ R) ** 2))
        step = [0.005 if i != 2 or name in ("sphere", "cylinder") else 0.2 for i in range(len(q0))]
        q = _nelder_mead(cost, q0, step)
        e = float(np.sqrt(cost(q)))
        rms[name] = e
        if best is None or e < best[0]:
            best = (e, kind, *_frame(name, q))
    _, kind, size, R, c = best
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
class SceneModel:
    def __init__(self, objects: list[GaussianObject]):
        self.objects = {o.id: o for o in objects}

    @classmethod
    def build(cls, frames: list[dict], table: TableSpec, dist=None, stride: int = 2) -> "SceneModel":
        """frames: static views of the resting scene ({'bgr', 'K', 'depth'}), each seeing some corner tags."""
        dc = DepthClusterPerception(table, dist)
        P, C, V = [], [], []
        for k, f in enumerate(frames):
            dc.tags.update({**f, "t": float(k)})
            if dc.T_WC is None or f.get("depth") is None:
                continue
            Pk, Ck = _points_with_colour(dc, f, stride)
            P.append(Pk); C.append(Ck); V.append(np.full(len(Pk), k))
        if not P:
            raise RuntimeError("no view saw the corner tags (with depth): no table frame to build in")
        P, C, V = np.vstack(P), np.vstack(C), np.concatenate(V)
        lo = P[:, :2].min(0)
        ij = np.floor((P[:, :2] - lo) / 0.01).astype(int)
        grid = np.zeros(ij.max(0) + 1, np.uint8); grid[ij[:, 0], ij[:, 1]] = 1
        n, lab = cv2.connectedComponents(grid, connectivity=8)
        idx = lab[ij[:, 0], ij[:, 1]]
        objs = []
        for k in range(1, n):
            m = idx == k
            if m.sum() < 100:
                continue
            geom, T, rms = fit_proxy(P[m])
            Q = (P[m] - T[:3, 3]) @ T[:3, :3]
            mu, rgb, scale, alpha = _gaussians(Q, C[m], V[m], len(frames))
            objs.append(GaussianObject(f"g{len(objs)}", mu, rgb, scale, alpha, geom, T, fit_rms=rms))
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
            x0, y0 = np.maximum(uv.min(0) - 20, 0).astype(int)
            x1, y1 = np.minimum(uv.max(0) + 20, frame["bgr"].shape[1::-1]).astype(int)
            ok, jpg = cv2.imencode(".jpg", frame["bgr"][y0:y1, x0:x1])
            ans, _, _ = llm.chat_json("Name the object in this image in two or three words (e.g. 'glass jar', "
                                      "'tennis ball', 'plush toy').",
                                      {"type": "object", "properties": {"name": {"type": "string", "maxLength": 40}},
                                       "required": ["name"]}, max_tokens=20, image_jpg=jpg.tobytes())
            o.label = ans["name"].strip().lower()
            ph = llm.physics_ranges(o.label)
            o.mass_range, o.friction_range = tuple(ph["mass"]), tuple(ph["friction"])


def _points_with_colour(dc: DepthClusterPerception, f: dict, stride: int):
    """Every valid depth pixel (see DepthClusterPerception.points), with its colour, above the table in W."""
    depth, K = f["depth"], np.asarray(f["K"], float)
    v, u = np.nonzero(depth > 0)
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

    def __init__(self, mu: np.ndarray):
        self.mu = np.ascontiguousarray(mu, np.float32)
        self.index = cv2.flann_Index(self.mu, {"algorithm": 1, "trees": 4})
        j, _ = self.index.knnSearch(self.mu, 12, params={"checks": 64})   # outward normals: local plane, away
        N = self.mu[j] - self.mu[j].mean(1, keepdims=True)                 # from the centre (round, convex-ish)
        n = np.linalg.svd(N.astype(float))[2][:, 2]
        self.normal = n * np.sign((n * self.mu).sum(1, keepdims=True) + 1e-12)

    def nearest(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        j, d2 = self.index.knnSearch(np.ascontiguousarray(Q, np.float32), 1, params={"checks": 64})
        return j.ravel(), np.sqrt(np.maximum(d2.ravel(), 0))


def icp(model: ModelTree, obs: np.ndarray, T0: np.ndarray, it: int = ICP_IT) -> tuple[np.ndarray, float]:
    """Pose T (object -> W) moving the model's centres onto the observed points (W): each observed point is paired
    with its nearest model point (a partial view matches part of the model), pairs beyond 2.5x the median distance
    are dropped, Kabsch. -> (T, RMS of the kept pairs)."""
    T = T0.copy()
    rms = np.inf
    for _ in range(it):
        Ql = (obs - T[:3, 3]) @ T[:3, :3]                        # observed points in the object frame
        j, d = model.nearest(Ql)
        keep = d <= max(2.5 * np.median(d), 0.003)
        A, B = model.mu[j[keep]].astype(float) @ T[:3, :3].T + T[:3, 3], obs[keep]
        rms = float(np.sqrt(np.mean(d[keep] ** 2)))
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        dR = Vt.T @ Dg @ U.T
        dT = np.eye(4); dT[:3, :3] = dR; dT[:3, 3] = cb - dR @ ca
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < 1e-4 and abs(np.trace(dR) - 3) < 1e-7:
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


def _sub(P: np.ndarray, n: int, rng) -> np.ndarray:
    return P if len(P) <= n else P[rng.choice(len(P), n, replace=False)]


class GaussianPerception:
    needs_depth = True

    def __init__(self, model: SceneModel, table: TableSpec, dist=None):
        self.model = model
        self.dc = DepthClusterPerception(table, dist)            # table frame, camera pose, foreground points
        self.filters: dict[str, CVFilter] = {}
        self.R: dict[str, np.ndarray] = {}
        self.rms: dict[str, float] = {}
        self.last_depth_t = None
        self.rng = np.random.default_rng(0)
        self.reg = {k: ModelTree(o.mu) for k, o in model.objects.items()}

    @property
    def support(self):
        return self.dc.support

    @property
    def T_WC(self):
        return self.dc.T_WC

    def update(self, frame: dict) -> SceneBelief:
        t = frame["t"]
        self.dc.tags.update(frame)
        depth, dt = frame.get("depth"), frame.get("depth_dt")
        t_d = t - (dt or 0.0)
        if self.T_WC is not None and depth is not None and t_d != self.last_depth_t:
            self.last_depth_t = t_d
            self._track(self.dc.points(depth, np.asarray(frame["K"], float)), t_d)
        return self.belief(t)

    def _accept(self, k, T, rms, t):
        f = self.filters.setdefault(k, CVFilter())
        f.r_pos = max(rms, NOISE_MIN)
        f.update(T[:3, 3], T[:3, :3], t)
        self.R[k], self.rms[k] = T[:3, :3], rms

    def _track(self, P: np.ndarray, t: float) -> None:
        free = np.ones(len(P), bool)
        live = [k for k, f in self.filters.items() if f.t is not None and t - f.t <= LOST_S]
        for k in live:                                           # tracked: register at the predicted pose
            o = self.model.objects[k]
            x, _ = self.filters[k].predict_to(t)
            near = free & (np.linalg.norm(P - x[:3], axis=1) < o.radius + 0.015)
            if near.sum() < 20:
                continue
            T0 = np.eye(4); T0[:3, :3] = self.R[k]; T0[:3, 3] = x[:3]
            T, rms = icp(self.reg[k], _sub(P[near], OBS_MAX, self.rng), T0)
            if rms < ACCEPT:
                self._accept(k, T, rms, t)
                free &= np.linalg.norm(P - T[:3, 3], axis=1) >= o.radius + 0.01
        idle = [k for k in self.model.objects if k not in live]
        if not idle or free.sum() < 25:
            return
        for c, _ in self.dc.clusters(P[free]):                   # untracked clusters -> the best-fitting idle model
            Q = P[free][np.linalg.norm(P[free][:, :2] - c[:2], axis=1) < 0.15]
            Qs = _sub(Q, OBS_MAX, self.rng)
            best = None
            for k in idle:
                o = self.model.objects[k]
                for yaw in np.radians(np.arange(0, 180, 45)):
                    T0 = o.T_rest.copy()
                    T0[:3, :3] = _rz(yaw) @ o.T_rest[:3, :3]
                    T0[:2, 3] = c[:2]
                    near = np.linalg.norm(Qs - T0[:3, 3], axis=1) < o.radius + 0.01
                    if near.sum() < 20:
                        continue
                    T, rms = icp(self.reg[k], Qs[near], T0)
                    if rms < ACCEPT and coverage(self.reg[k], T, Q, self.T_WC[:3, 3]) >= COVER_MIN and \
                            (best is None or rms < best[2]):
                        best = (k, T, rms)
            if best is not None:
                self._accept(*best, t)
                idle.remove(best[0])
                if not idle:
                    return

    def belief(self, t: float) -> SceneBelief:
        objs = []
        for k, f in self.filters.items():
            if f.t is None or t - f.t > LOST_S:
                continue
            o = self.model.objects[k]
            x, P = f.predict_to(t)
            T = np.eye(4); T[:3, :3] = self.R[k]; T[:3, 3] = x[:3]
            cov = np.zeros((12, 12))
            cov[:3, :3], cov[6:9, 6:9], cov[:3, 6:9], cov[6:9, :3] = P[:3, :3], P[3:, 3:], P[:3, 3:], P[3:, :3]
            cov[3:6, 3:6] = np.eye(3) * np.radians(3) ** 2
            cov[9:, 9:] = np.eye(3) * 0.5 ** 2
            objs.append(ObjectBelief(k, o.label, T, np.r_[x[3:], 0, 0, 0], cov, o.geom, o.mass_range,
                                     o.friction_range, o.protected))
        return SceneBelief(stamp=t, objects=objs, supports=[self.support] if self.support else [])
