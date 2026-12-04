"""depth_cluster: the naive baseline backend (plan §4.2, a Table III row). D415 depth above the table plane,
clustered, one primitive per cluster, centroids tracked with the same constant-velocity filter as the tag backend.

W and the camera pose come from the corner tags exactly as in the apriltag backend (every backend shares the table
frame); the objects' tags are not used. Per depth frame:
  points: valid depth pixels (thinned to MAX_PTS) -> W; keep 8 mm < z < 30 cm inside the table polygon;
  clusters: 8-connected components of a 1 cm occupancy grid, at least MIN_PTS points;
  primitive: a sphere (r = height / 2, centre fitted to the points with that radius) if the points lie on it
             (RMS residual below SPHERE_FIT r); else a box (the footprint's min-area rectangle, height = the top); the box's xy from its top
             surface's points (the side faces only show the near half, which pulls a centroid toward the camera);
  tracks: nearest neighbour within GATE to the predicted positions, else a new track; unseen 1 s -> dropped.
No labels: every cluster is 'object' with wide mass and friction ranges (a baseline without semantics).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..types import CollisionProxy, ObjectBelief, SceneBelief
from .apriltag import AprilTagPerception, CVFilter, TableSpec

MAX_PTS = 200000        # depth points per frame
Z_MIN, Z_MAX = 0.008, 0.30
CELL = 0.01
MIN_PTS = 25
GATE = 0.10
MASS, FRICTION = (0.02, 0.5), (0.2, 0.8)
SPHERE_FIT = 0.12      # a cluster is a sphere if its points' RMS distance from the fitted sphere is below this x r
NOISE = 0.004          # m, or the D415's depth noise at ~1 m, whichever is larger


class DepthClusterPerception:
    needs_depth = True

    def __init__(self, table: TableSpec, dist=None):
        self.tags = AprilTagPerception({}, table, dist)       # the table frame and the camera pose only
        self.filters: dict[str, CVFilter] = {}
        self.geom: dict[str, CollisionProxy] = {}
        self.n, self.last_depth_t = 0, None

    @property
    def support(self):
        return self.tags.support

    @property
    def T_WC(self):
        return self.tags.T_WC

    def points(self, depth: np.ndarray, K: np.ndarray) -> np.ndarray:
        """Every valid depth pixel (thinned evenly to MAX_PTS) -> W, kept if above the table and inside it. The
        depth is registered to the colour pixels by forward projection: 848x480 depth on 1280x720 colour fills only
        ~1/3 of the pixels in a dot grid (11/27, real D415), so a pixel stride would alias with the grid."""
        v, u = np.nonzero(depth > 0)
        if len(v) > MAX_PTS:
            k = -(-len(v) // MAX_PTS)
            v, u = v[::k], u[::k]
        z = depth[v, u]
        Pc = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
        P = Pc @ self.T_WC[:3, :3].T + self.T_WC[:3, 3]
        keep = (P[:, 2] > Z_MIN) & (P[:, 2] < Z_MAX)
        P = P[keep]
        return P[self.support.contains(P[:, :2])] if len(P) else P

    def clusters(self, P: np.ndarray) -> list[tuple[np.ndarray, CollisionProxy]]:
        if len(P) < MIN_PTS:
            return []
        lo = P[:, :2].min(0)
        ij = np.floor((P[:, :2] - lo) / CELL).astype(int)
        grid = np.zeros(ij.max(0) + 1, np.uint8)
        grid[ij[:, 0], ij[:, 1]] = 1
        n, lab = cv2.connectedComponents(grid, connectivity=8)
        idx = lab[ij[:, 0], ij[:, 1]]
        out = []
        for k in range(1, n):
            Q = P[idx == k]
            if len(Q) < MIN_PTS:
                continue
            top = float(np.percentile(Q[:, 2], 95))
            (cx, cy), (a, b), ang = cv2.minAreaRect(Q[:, :2].astype(np.float32))
            r = top / 2
            c = self._sphere_centre(Q, r)
            rms = float(np.sqrt(np.mean((np.linalg.norm(Q - c, axis=1) - r) ** 2)))
            if rms < max(SPHERE_FIT * r, NOISE):          # the points lie on a sphere (only its near half is seen)
                out.append((c, CollisionProxy("sphere", (r,))))
            else:
                T = Q[Q[:, 2] > 0.8 * top]
                c = np.r_[T[:, :2].mean(0), top / 2]
                out.append((c, CollisionProxy("box", (max(a, 0.01) / 2, max(b, 0.01) / 2, top / 2))))
        return out

    @staticmethod
    def _sphere_centre(Q: np.ndarray, r: float) -> np.ndarray:
        """Centre with a known radius and z = r: a few Gauss-Newton steps on |q - c| = r over xy."""
        c = np.r_[Q[:, :2].mean(0), r]
        for _ in range(10):
            d = Q - c
            n = np.linalg.norm(d, axis=1) + 1e-9
            J = -(d[:, :2] / n[:, None])
            res = n - r
            c[:2] -= np.linalg.lstsq(J, res, rcond=None)[0]
        return c

    def update(self, frame: dict) -> SceneBelief:
        t = frame["t"]
        self.tags.update(frame)                               # the table frame and the camera pose
        depth, dt = frame.get("depth"), frame.get("depth_dt")
        t_d = t - (dt or 0.0)
        if self.T_WC is not None and depth is not None and t_d != self.last_depth_t:
            self.last_depth_t = t_d
            dets = self.clusters(self.points(depth, np.asarray(frame["K"], float)))
            self._associate(dets, t_d)
        return self.belief(t)

    def _associate(self, dets, t):
        free = dict(self.filters)
        for c, g in sorted(dets, key=lambda d: d[0][0]):
            best, bd = None, GATE
            for k, f in free.items():
                p, _ = f.predict_to(t)
                d = float(np.linalg.norm(p[:2] - c[:2]))
                if d < bd:
                    best, bd = k, d
            if best is None:
                best = f"obj{self.n}"; self.n += 1
                self.filters[best] = CVFilter()
            else:
                free.pop(best)
            self.filters[best].update(c, np.eye(3), t)
            self.geom[best] = g

    def belief(self, t: float) -> SceneBelief:
        objs = []
        for k, f in self.filters.items():
            if f.t is None or t - f.t > 1.0:
                continue
            x, P = f.predict_to(t)
            T = np.eye(4); T[:3, 3] = x[:3]
            cov = np.zeros((12, 12))
            cov[:3, :3], cov[6:9, 6:9], cov[:3, 6:9], cov[6:9, :3] = P[:3, :3], P[3:, 3:], P[:3, 3:], P[3:, :3]
            cov[3:6, 3:6] = np.eye(3) * np.radians(5) ** 2
            cov[9:, 9:] = np.eye(3) * 0.5 ** 2
            objs.append(ObjectBelief(k, "object", T, np.r_[x[3:], 0, 0, 0], cov, self.geom[k], MASS, FRICTION))
        return SceneBelief(stamp=t, objects=objs, supports=[self.support] if self.support else [])
