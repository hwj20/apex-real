"""The data every PGLPA module passes to the next (plan §3; paper Sec. III-IV).

Frames: W is the table frame defined by the four corner AprilTags (origin at the table's corner tag 0, x along the
near edge, z up, the table top at z = 0). Poses are 4x4 homogeneous matrices T_WO (object in W). Twists are
(v_x, v_y, v_z, w_x, w_y, w_z) in W, m/s and rad/s. Times are seconds on the workstation clock (timing.now()).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal

import numpy as np


@dataclass
class CollisionProxy:
    """A primitive the simulator can use. kind: 'sphere' (size = (r,)), 'box' (half extents (hx, hy, hz)),
    'cylinder' (radius, half height). The proxy's frame is the object's frame."""
    kind: Literal["sphere", "box", "cylinder"]
    size: tuple

    def bottom(self) -> float:
        """Distance from the object's origin down to its lowest point when upright."""
        return {"sphere": lambda s: s[0], "box": lambda s: s[2], "cylinder": lambda s: s[1]}[self.kind](self.size)

    def radius_xy(self) -> float:
        """A bounding radius in the table plane (for separations in the risk graph)."""
        s = self.size
        return float(np.hypot(s[0], s[1])) if self.kind == "box" else float(s[0])


@dataclass
class ObjectBelief:
    id: str
    label: str                                   # semantic label, e.g. "ball", "knife", "plush toy"
    T_WO: np.ndarray                             # 4x4 pose in W
    twist_W: np.ndarray                          # 6, velocity in W
    cov: np.ndarray                              # 12x12: pose (x y z rx ry rz) + twist covariance
    geom: CollisionProxy
    mass_range: tuple[float, float] = (0.05, 0.2)
    friction_range: tuple[float, float] = (0.3, 0.8)
    protected: bool = False                      # a body to keep from harm (cup of water, plush toy)
    # how fast it is slowing along its path, m/s^2 (mean, std), from its own track; (nan, inf) = not observed yet.
    # 12/2, the robot: rollouts that took only position and velocity and a fixed rolling resistance let an empty can
    # roll on to the edge that in fact stopped within 15 cm (deceleration 0.13-0.2 m/s^2 against the model's 0.002)
    decel: tuple = (float("nan"), float("inf"))
    # s it has been speeding up for (something is driving it: a hand, a stick); 0 = it is not. While it is driven
    # its speed at release is not known: rollouts let the drive go on for an unknown while (rollout.run)
    driven: float = 0.0

    @property
    def p(self) -> np.ndarray:
        return self.T_WO[:3, 3]

    @property
    def v(self) -> np.ndarray:
        return self.twist_W[:3]


@dataclass
class SupportSurface:
    """A horizontal support (the table top) as a polygon in W at height z."""
    name: str
    polygon: np.ndarray                          # (k, 2) x, y in W, counter-clockwise
    z: float = 0.0

    def contains(self, xy) -> np.ndarray:
        """Points (n, 2) inside the polygon (crossing number)."""
        xy = np.atleast_2d(xy)
        P = self.polygon
        inside = np.zeros(len(xy), bool)
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            cond = (a[1] > xy[:, 1]) != (b[1] > xy[:, 1])
            x_cross = (b[0] - a[0]) * (xy[:, 1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0]
            inside ^= cond & (xy[:, 0] < x_cross)
        return inside

    def exit_time(self, p, v, horizon: float = 10.0) -> float:
        """When a point at p (x, y) moving at constant v (x, y) leaves the polygon (inf if it does not)."""
        p, v = np.asarray(p, float)[:2], np.asarray(v, float)[:2]
        if not self.contains(p)[0]:
            return 0.0
        best = np.inf
        P = self.polygon
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            e = b - a
            M = np.array([[v[0], -e[0]], [v[1], -e[1]]])
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            t, s = np.linalg.solve(M, a - p)
            if 0 <= s <= 1 and t > 0:
                best = min(best, t)
        return float(best) if best <= horizon else np.inf


@dataclass
class SceneBelief:
    stamp: float                                 # the camera frame's capture time, not when processing finished
    objects: list[ObjectBelief]
    supports: list[SupportSurface]
    robot_q: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def by_id(self, oid: str) -> ObjectBelief:
        return next(o for o in self.objects if o.id == oid)


@dataclass
class OutcomeDescriptor:                         # paper Eq. (4)
    p_harm: float                                # residual harm probability
    time_margin: float                           # tau - t_exec (s)
    min_clearance: float                         # m, to non-target bodies
    peak_torque_ratio: float                     # of the arm's limit, over the motion
    side_effects: list[str] = field(default_factory=list)


@dataclass
class Predicate:
    """One checkable constraint from a fixed vocabulary (paper Sec. IV-D): the language model picks these, it never
    produces numbers for the controller. kind in PREDICATES."""
    kind: str
    args: dict = field(default_factory=dict)


PREDICATES = {
    "no_contact": "no contact between the robot and the named object - an object other than the endangered one, "
                  "which any intervention has to touch (args: object)",
    "stay_upright": "the named object ends upright (args: object)",
    "max_contact_speed": "the robot touches the named object (the endangered one, say) no faster than a bound from "
                         "the fixed set {0.1, 0.3} m/s (args: object, bound)",
    "keep_on_support": "the named object stays on the table (args: object)",
}


@dataclass
class Action:
    skill: str                                   # BLOCK | PUSH | CATCH | RELOCATE | REPOSITION | NOOP
    params: dict
    t_exec: float                                # its estimated execution time (s)
    arm: str = "right"


@dataclass
class Decision:
    intervene: bool
    reason: str
    candidate_idx: int | None
    constraints: list[Predicate] = field(default_factory=list)
    path: Literal["full", "reflex", "dismiss_graph", "dismiss_stage1", "dismiss_llm"] = "full"


def to_jsonable(x):
    """Dataclasses / numpy into plain JSON values (for the trial logs)."""
    if hasattr(x, "__dataclass_fields__"):
        return {k: to_jsonable(v) for k, v in asdict(x).items()}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x
