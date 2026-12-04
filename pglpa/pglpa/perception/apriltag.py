"""The fiducial ("oracle") perception backend (plan §4.1): AprilTag 36h11 tags give poses directly.

The table frame W: four corner tags (ids TABLE_IDS, flat on the table top, their centres at known offsets inside
the corners). W's origin is the centre of corner tag 0, x toward corner tag 1, z up out of the table, so the table
top is z = 0. The support polygon is the table's outline: the corner tags' centres pushed out by `edge_offset`.
The camera's pose in W comes from whichever corner tags it sees in each frame (the head turns, so it is not fixed).

Objects carry one tag each (ids from ObjectSpec), its centre `tag_offset` above/away from the object's origin.
A constant-velocity Kalman filter per object gives the twist and the 12x12 covariance the rollouts sample from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..types import CollisionProxy, ObjectBelief, SceneBelief, SupportSurface

DICT = cv2.aruco.DICT_APRILTAG_36h11
TABLE_IDS = (0, 1, 2, 3)          # corners, counter-clockwise from the origin corner


@dataclass
class ObjectSpec:
    label: str
    geom: CollisionProxy
    tag_size: float                             # m, the black square's side
    tag_offset: tuple = (0.0, 0.0, 0.0)         # object origin -> tag centre, in the object frame
    mass_range: tuple = (0.05, 0.2)
    friction_range: tuple = (0.3, 0.8)
    protected: bool = False
    # the tag lies flat on the object's top and the object stands on the table: its pose is the tag's pixel corners
    # cast onto the plane z = tag height, with the camera pose from all corner tags. A 40 mm tag's own PnP is
    # 2-5 cm off in range at 1 m (11/27 synthetic); the plane leaves only the camera pose's error.
    tag_on_top: bool = True
    # a tag on a vertical face (a rolling jar's end cap): the height of its centre above the table when the object
    # rests (the jar's radius). Position = the centre's ray at that height; orientation from the tag's own PnP.
    tag_height: float | None = None


def _centre(c: np.ndarray) -> np.ndarray:
    """The image of a square's centre: where its diagonals cross (the corners' mean is off under perspective)."""
    a, b = np.cross(np.r_[c[0], 1.0], np.r_[c[2], 1.0]), np.cross(np.r_[c[1], 1.0], np.r_[c[3], 1.0])
    x = np.cross(a, b)
    return x[:2] / x[2]


@dataclass
class ColorSpec:
    """An object without a tag (a ball: plan §4 '球体没法贴 tag'), found as the largest blob of its colour; its centre
    is the blob centroid's ray cast onto the plane z = its proxy's bottom (a sphere's centre height)."""
    label: str
    geom: CollisionProxy
    hsv_lo: tuple                               # OpenCV HSV (H 0-180)
    hsv_hi: tuple
    min_area: int = 30                          # px
    mass_range: tuple = (0.05, 0.2)
    friction_range: tuple = (0.3, 0.8)
    protected: bool = False


def refine(gray: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A tag's 4 corners from its black square's edges: along each edge, the sub-pixel step of the intensity across
    it, a line through those, the corners where adjacent lines meet. 11/29: SUBPIX corners on a 52 px tag left a scale
    bias (tag 0 -> 1 at 1.1 m read 11.7 mm long); the inner cells sit within its window. The profile stays inside
    the border cell (a tag36h11 square is 8 cells wide). (4, 2) -> (4, 2); q unchanged where an edge has no clear
    step."""
    q = np.asarray(q, float)
    side = np.mean(np.linalg.norm(q - np.roll(q, -1, 0), axis=1))
    half = float(np.clip(0.45 * side / 8, 1.0, 3.0))
    o = np.arange(-half, half + 1e-9, 0.25)
    centre, lines = q.mean(0), []
    img = gray.astype(np.float32)
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if n @ ((a + b) / 2 - centre) < 0:
            n = -n                                         # outward: black inside, white outside
        pts = []
        for t in np.linspace(0.15, 0.85, 15):
            p = a + t * (b - a)
            xy = (p[None] + o[:, None] * n).astype(np.float32)
            prof = cv2.remap(img, xy[:, 0:1], xy[:, 1:2], cv2.INTER_LINEAR).ravel()
            g = np.diff(prof)                                # rises from black to white
            j = int(np.argmax(g))
            if g[j] <= 0 or j == 0 or j == len(g) - 1:
                continue
            den = g[j - 1] - 2 * g[j] + g[j + 1]
            sub = 0.5 * (g[j - 1] - g[j + 1]) / den if den != 0 else 0.0
            pts.append(p + (o[j] + 0.125 + 0.25 * sub) * n)   # the step between samples j and j+1
        if len(pts) < 5:
            return q
        vx, vy, x0, y0 = cv2.fitLine(np.array(pts, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for k in range(4):                                     # corner k = edge k-1 meets edge k
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-6:
            return q
        s_ = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s_[0] * d1)
    out = np.array(out)
    return out if np.abs(out - q).max() < 2.0 else q        # a step elsewhere (glare, a neighbour): keep q


@dataclass
class TableSpec:
    tag_size: float = 0.08                       # m
    edge_offset: float = 0.06                    # m from a corner tag's centre out to each table edge
    # the corner tags' centres in W, measured once with a tape (x along tag 0 -> tag 1). With them W is as good as
    # the tape and every frame's camera pose is one PnP over all visible corners; without them W is estimated
    # from the first frame's tag centres, about 3 % off in scale (single-tag PnP distances, 11/27 synthetic test).
    corners_W: dict | None = None                # {0: (0, 0), 1: (L, 0), 2: (L, D), 3: (0, D)}; (x, y, yaw deg) from
    #                                              scripts/table_survey.py (11/29: the cameras measure them, no tape)
    support_W: list | None = None                # the table top's outline in W [(x, y), ...] (survey); else the
    #                                              corner tags pushed out by edge_offset


@dataclass
class CVFilter:
    """Constant velocity on position (and a heading angle), state (p, v) in W."""
    q_acc: float = 2.0                           # m/s^2 white-noise acceleration (rolling, sliding, bumping)
    r_pos: float = 0.004                         # m, one tag pose's position noise
    x: np.ndarray = field(default_factory=lambda: np.zeros(6))
    P: np.ndarray = field(default_factory=lambda: np.eye(6))
    t: float | None = None
    R: np.ndarray = field(default_factory=lambda: np.eye(3))

    def update(self, p: np.ndarray, R: np.ndarray, t: float) -> None:
        if self.t is None:
            self.x = np.r_[p, 0, 0, 0]
            self.P = np.diag([self.r_pos ** 2] * 3 + [0.5 ** 2] * 3)
        else:
            dt = max(1e-3, t - self.t)
            F = np.eye(6); F[:3, 3:] = np.eye(3) * dt
            G = np.r_[np.eye(3) * dt ** 2 / 2, np.eye(3) * dt]
            Q = G @ G.T * self.q_acc ** 2
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            H = np.c_[np.eye(3), np.zeros((3, 3))]
            S = H @ self.P @ H.T + np.eye(3) * self.r_pos ** 2
            Kg = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + Kg @ (p - H @ self.x)
            self.P = (np.eye(6) - Kg @ H) @ self.P
        self.t, self.R = t, R

    def predict_to(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(x, P) extrapolated to time t (the belief's stamp)."""
        dt = max(0.0, t - self.t)
        F = np.eye(6); F[:3, 3:] = np.eye(3) * dt
        G = np.r_[np.eye(3) * dt ** 2 / 2, np.eye(3) * dt]
        return F @ self.x, F @ self.P @ F.T + G @ G.T * self.q_acc ** 2


class AprilTagPerception:
    """update(frame) -> SceneBelief. frame: {'bgr', 'K', 't'} (client.rgbdt or trial_log.load_frame)."""

    def __init__(self, objects: dict[int, ObjectSpec], table: TableSpec = TableSpec(), dist=None):
        self.objects, self.table = objects, table
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # detection; corners then by edge lines (refine)
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), prm)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self.filters: dict[int, CVFilter] = {}
        self.T_WC: np.ndarray | None = None          # the camera in W, from the corner tags
        self.corner_W: dict[int, np.ndarray] = {}    # corner tag centres in W, fixed once the frame is set
        self.R_WT: dict[int, np.ndarray] = {}        # each corner tag's orientation in W (a yaw in the table plane)
        self.support: SupportSurface | None = None
        self.last_t = None

    # ---------------------------------------------------------------- tags
    def _tag_pose(self, corners: np.ndarray, size: float, K: np.ndarray) -> np.ndarray:
        """4x4 camera-from-tag. The tag frame: x right, y up on the printed square, z out of the paper."""
        h = size / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
        ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float32), K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = tvec.ravel()
        return T

    def detect(self, bgr: np.ndarray, K: np.ndarray, pix: dict | None = None) -> dict[int, np.ndarray]:
        """{tag id: 4x4 camera-from-tag} for every known tag in the image; pix (optional) gets each tag's 4 pixel
        corners."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = {}
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            i = int(i)
            c = np.asarray([refine(gray, c[0])])
            if i in TABLE_IDS:
                out[i] = self._tag_pose(c[0], self.table.tag_size, K)
            elif i in self.objects:
                out[i] = self._tag_pose(c[0], self.objects[i].tag_size, K)
            else:
                continue
            if pix is not None:
                pix[i] = c[0]
        return out

    def _set_table(self, tags: dict[int, np.ndarray]) -> None:
        """W from the corner tags' CENTRES seen in one frame (PnP's translations are far better than one small tag's
        orientation: from tag 0's axes alone, tag 1 at 0.9 m came out at 0.99, 11/27): origin = tag 0's centre,
        x toward tag 1's, z the normal of the plane through the centres (toward the camera). Needs tags 0, 1 and one
        more. Fixed after the first time (the table does not move); later frames only locate the camera."""
        if self.table.corners_W is not None:            # measured: W is the tape's
            for i in TABLE_IDS:
                c = self.table.corners_W[i]
                self.corner_W[i] = np.array([c[0], c[1], 0.0])
                a = np.radians(c[2]) if len(c) > 2 else 0.0   # surveyed yaw; a taped map assumes square to the edges
                self.R_WT[i] = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            if self.table.support_W is not None:
                self.support = SupportSurface("table", np.asarray(self.table.support_W, float), 0.0)
            else:
                Cw = np.array([self.table.corners_W[i][:2] for i in TABLE_IDS], float)
                centre = Cw.mean(0)
                self.support = SupportSurface("table", Cw + self.table.edge_offset * np.sign(Cw - centre), 0.0)
            return
        if not (0 in tags and 1 in tags and len([i for i in TABLE_IDS if i in tags]) >= 3):
            return
        C = {i: tags[i][:3, 3] for i in TABLE_IDS if i in tags}
        P = np.array(list(C.values()))
        n = np.linalg.svd(P - P.mean(0))[2][2]
        if n @ (-P.mean(0)) < 0:                            # the camera (at the origin) is above the table
            n = -n
        x = C[1] - C[0]; x = x - n * (x @ n); x /= np.linalg.norm(x)
        R_CW = np.column_stack([x, np.cross(n, x), n])
        T_CW = np.eye(4); T_CW[:3, :3] = R_CW; T_CW[:3, 3] = C[0]
        T_WC = np.linalg.inv(T_CW)
        # each corner tag's yaw in the table plane (tags are laid square to the edges; this absorbs the rest)
        self.R_WT = {}
        for i, c in C.items():
            self.corner_W[i] = np.array([*(T_WC @ np.r_[c, 1.0])[:2], 0.0])
            xt = (T_WC[:3, :3] @ tags[i][:3, 0])
            yaw = np.arctan2(xt[1], xt[0])
            self.R_WT[i] = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        if len(self.corner_W) >= 3:
            Cw = np.array([self.corner_W[i][:2] for i in TABLE_IDS if i in self.corner_W])
            if len(Cw) == 3:                                # the fourth corner of the parallelogram
                Cw = np.vstack([Cw, Cw[0] + Cw[2] - Cw[1]])
            centre = Cw.mean(0)
            out = Cw + self.table.edge_offset * np.sign(Cw - centre)   # pushed out to the table's edges
            order = np.argsort(np.arctan2(*(out - centre).T[::-1]))
            self.support = SupportSurface("table", out[order], 0.0)

    def _camera_in_W(self, tags: dict[int, np.ndarray], K: np.ndarray, pix: dict) -> np.ndarray | None:
        """T_WC from every corner tag this frame sees, in one PnP over all their corners (16 points for four tags)."""
        obj, img = [], []
        h = self.table.tag_size / 2
        sq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        for i in tags:
            if i not in TABLE_IDS or i not in self.corner_W:
                continue
            obj.append(sq @ self.R_WT[i].T + self.corner_W[i])
            img.append(pix[i])
        if not obj:
            return None
        obj, img = np.vstack(obj).astype(np.float32), np.vstack(img).astype(np.float32)
        flag = cv2.SOLVEPNP_ITERATIVE if len(obj) >= 8 else cv2.SOLVEPNP_IPPE
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, self.dist, flags=flag)
        if not ok:
            return None
        T_CW = np.eye(4); T_CW[:3, :3] = cv2.Rodrigues(rvec)[0]; T_CW[:3, 3] = tvec.ravel()
        return np.linalg.inv(T_CW)

    @staticmethod
    def _blob(hsv: np.ndarray, spec: ColorSpec):
        m = cv2.inRange(hsv, np.array(spec.hsv_lo, np.uint8), np.array(spec.hsv_hi, np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return None
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        return cen[k] if st[k, cv2.CC_STAT_AREA] >= spec.min_area else None

    def _cast(self, uv, h: float, K: np.ndarray) -> np.ndarray:
        """The pixel's ray from the camera, met with the plane z = h in W."""
        u = cv2.undistortPoints(np.array([[uv]], np.float64), K, self.dist).reshape(2)
        d = self.T_WC[:3, :3] @ np.r_[u, 1.0]
        o = self.T_WC[:3, 3]
        return o + d * (h - o[2]) / d[2]

    def _on_plane(self, px: np.ndarray, spec: ObjectSpec, K: np.ndarray) -> np.ndarray:
        """T_WT of a tag lying flat on top of an upright object: its corner rays meet the plane z = h in W, h = the
        object's centre height (its proxy's bottom) + the tag's offset above the centre."""
        h = spec.geom.bottom() + float(spec.tag_offset[2])
        uv = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), K, self.dist).reshape(-1, 2)
        R, o = self.T_WC[:3, :3], self.T_WC[:3, 3]
        d = np.c_[uv, np.ones(len(uv))] @ R.T                     # ray directions in W
        P = o + d * ((h - o[2]) / d[:, 2])[:, None]               # corners on the plane (TL, TR, BR, BL)
        x = (P[1] - P[0]) + (P[2] - P[3]); x[2] = 0; x /= np.linalg.norm(x)
        T = np.eye(4); T[:3, :3] = np.column_stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]]); T[:3, 3] = P.mean(0)
        return T

    # ---------------------------------------------------------------- the belief
    def update(self, frame: dict) -> SceneBelief:
        t, K = frame["t"], np.asarray(frame["K"], float)
        pix = {}
        tags = self.detect(frame["bgr"], K, pix)
        if self.support is None:
            self._set_table(tags)
        if self.corner_W:
            T = self._camera_in_W(tags, K, pix)
            if T is not None:
                self.T_WC = T
        self.raw = {}                                    # this frame's unfiltered object poses (ground truth uses them)
        if self.T_WC is not None:
            for i, T_CT in tags.items():
                if i in TABLE_IDS:
                    continue
                spec = self.objects[i]
                if spec.tag_height is not None:
                    T_WT = self.T_WC @ T_CT
                    T_WT[:3, 3] = self._cast(_centre(pix[i]), spec.tag_height, K)
                elif spec.tag_on_top:
                    T_WT = self._on_plane(pix[i], spec, K)
                else:
                    T_WT = self.T_WC @ T_CT
                T_TO = np.eye(4); T_TO[:3, 3] = -np.asarray(spec.tag_offset, float)
                T_WO = T_WT @ T_TO
                self.raw[i] = T_WO
                self.filters.setdefault(i, CVFilter()).update(T_WO[:3, 3], T_WO[:3, :3], t)
            hsv = None
            for name, spec in self.objects.items():
                if not isinstance(spec, ColorSpec):
                    continue
                hsv = cv2.cvtColor(frame["bgr"], cv2.COLOR_BGR2HSV) if hsv is None else hsv
                c = self._blob(hsv, spec)
                if c is None:
                    continue
                T_WO = np.eye(4); T_WO[:3, 3] = self._cast(c, spec.geom.bottom(), K)
                self.raw[name] = T_WO
                self.filters.setdefault(name, CVFilter()).update(T_WO[:3, 3], T_WO[:3, :3], t)
        self.last_t = t
        return self.belief(t)

    def belief(self, t: float) -> SceneBelief:
        objs = []
        for i, f in self.filters.items():
            if f.t is None or t - f.t > 1.0:             # not seen for a second: dropped
                continue
            x, P = f.predict_to(t)
            spec = self.objects[i]
            T = np.eye(4); T[:3, :3] = f.R; T[:3, 3] = x[:3]
            cov = np.zeros((12, 12))
            cov[:3, :3], cov[6:9, 6:9], cov[:3, 6:9], cov[6:9, :3] = P[:3, :3], P[3:, 3:], P[:3, 3:], P[3:, :3]
            cov[3:6, 3:6] = np.eye(3) * np.radians(3) ** 2
            cov[9:, 9:] = np.eye(3) * 0.5 ** 2
            objs.append(ObjectBelief(id=i if isinstance(i, str) else f"tag{i}", label=spec.label, T_WO=T, twist_W=np.r_[x[3:], 0, 0, 0], cov=cov,
                                     geom=spec.geom, mass_range=spec.mass_range, friction_range=spec.friction_range,
                                     protected=spec.protected))
        return SceneBelief(stamp=t, objects=objs, supports=[self.support] if self.support else [])
