"""Counterfactual rollouts in MuJoCo (paper Sec. IV-C; plan §3 sim/).

A scene is built from the belief at the moment of the rollout: the table (a box whose top is z = 0, sized by the
support polygon), the floor table_height below, the subgraph's bodies as free rigid bodies and every other object as
static geometry. N samples draw pose and twist from each body's covariance and mass and friction from its ranges
(one compiled model per sample, so the C++ thread pool runs them all at once: mujoco.rollout).
The robot enters as kinematic (mocap) bodies following a skill's nominal motion (skills.py): a paddle for BLOCK and
PUSH. Events are read off the state trajectories: a body leaving the support (and dropping), and contacts between
bodies with the relative speed at contact.
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
from mujoco import rollout as mjrollout

from ..types import ObjectBelief, SceneBelief

DT = 0.002                 # s, physics step. Euler + pyramidal cones at 2 ms: the only setting of five tried where a
                           # rolling ball meeting the arm stops instead of being shot off (implicitfast blew up, 11/27)
TABLE_H = 0.75             # m, table top above the floor
CONTACT_EPS = 0.006        # m: surfaces this close count as touching
N_THREADS = max(1, (os.cpu_count() or 2) - 2)


@dataclass
class RobotBody:
    """A kinematic body the robot moves (an arm's hand or forearm): a box of half extents `half` turned by `yaw`
    (rad, about z), its centre over time `path(t) -> (x, y, z)` in W."""
    name: str
    half: tuple
    path: callable
    yaw: float = 0.0

    @property
    def quat(self) -> tuple:
        return (math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2))


@dataclass
class Event:
    kind: str                  # 'fall' (left the support) | 'contact'
    a: str
    b: str | None
    t: float
    pos: tuple
    speed: float = 0.0         # relative speed at contact, m/s


@dataclass
class Rollouts:
    """N samples' events and body tracks. tracks[id] = (N, T, 3) positions."""
    times: np.ndarray
    events: list[list[Event]]
    tracks: dict[str, np.ndarray] = field(default_factory=dict)
    quats: dict[str, np.ndarray] = field(default_factory=dict)      # (N, T, 4) orientations (w, x, y, z)


# Objects' geoms have priority 1: MuJoCo mixes two geoms' friction by max, so against the table's 0.5 a sampled
# friction below 0.5 never acted (11/27); with priority the object's own sampled value defines its contacts.
def _geom_xml(o: ObjectBelief, name: str) -> str:
    g = o.geom
    rgba = 'rgba="0.8 0.3 0.2 1"'
    if g.kind == "sphere":
        return f'<geom name="{name}" type="sphere" size="{g.size[0]}" condim="6" priority="1" {rgba}/>'
    if g.kind == "box":
        return f'<geom name="{name}" type="box" size="{g.size[0]} {g.size[1]} {g.size[2]}" condim="4" priority="1" {rgba}/>'
    return f'<geom name="{name}" type="cylinder" size="{g.size[0]} {g.size[1]}" condim="6" priority="1" {rgba}/>'


PARK = (0.0, 0.0, 50.0)     # where a variant's unused robot bodies wait, far from everything


# Rolling resistance (MuJoCo's third friction, a length): 12/1, a can pushed on the lab table kept ~0.1 m/s over 0.17 m
# for 2 s (deceleration < 0.02 m/s^2, so under 6e-5 m at r 3 cm). The 2e-4 used before stopped the same can in 8 cm
# in every rollout, and a slow can heading off the edge read as harmless (harm in 12-25 % of futures).
ROLL = 3e-5


def build_xml(belief: SceneBelief, dynamic: list[str], robot: list[RobotBody] = ()) -> str:
    """robot: every distinct robot body any variant uses (by name); they start parked."""
    s = belief.supports[0]
    lo, hi = s.polygon.min(0), s.polygon.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    th = 0.015
    parts = [f'<mujoco model="pglpa"><option timestep="{DT}" integrator="Euler" cone="pyramidal"/>',
             '<default><geom friction="0.5 0.005 {ROLL}" solref="0.01 1"/></default><worldbody>'.format(ROLL=ROLL),
             f'<geom name="floor" type="plane" pos="0 0 {-TABLE_H}" size="20 20 0.1"/>',
             f'<geom name="table" type="box" pos="{c[0]} {c[1]} {-th}" size="{h[0]} {h[1]} {th}" friction="0.5 0.005 {ROLL}"/>']
    for o in belief.objects:
        p = o.p
        q = _quat(o.T_WO[:3, :3])
        if o.id in dynamic:
            parts.append(f'<body name="{o.id}" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">'
                         f'<freejoint/>{_geom_xml(o, "g_" + o.id)}</body>')
        else:
            parts.append(f'<body name="{o.id}" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">'
                         f'{_geom_xml(o, "g_" + o.id)}</body>')
    for r in robot:
        parts.append(f'<body name="{r.name}" mocap="true" pos="{PARK[0]} {PARK[1]} {PARK[2]}">'
                     f'<geom name="g_{r.name}" type="box" size="{r.half[0]} {r.half[1]} {r.half[2]}" priority="2" condim="3" '
                     f'friction="0.4 0 0" rgba="0.2 0.4 0.9 1"/></body>')   # the arm's contacts: plain sliding friction (a
        # ball's rolling-friction contact against the arm turned its spin into a 2 m/s rebound, 11/27); priority 2:
        # the arm's own contact parameters win over the object's
    parts.append("</worldbody></mujoco>")
    return "".join(parts)


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _sample_rot(R: np.ndarray, sig: np.ndarray, rng) -> np.ndarray:
    w = rng.normal(0, 1, 3) * sig
    th = np.linalg.norm(w)
    if th < 1e-9:
        return R
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx) @ R


def run(belief: SceneBelief, dynamic: list[str], n: int = 16, horizon: float = 3.0, robot: list[RobotBody] = (),
        seed: int = 0, nominal: bool = False, variants: list[list[RobotBody]] | None = None):
    """N sampled rollouts for `horizon` s. nominal=True: every sample at the belief's mean (a check / a test).
    variants: several robot motions (each a list of RobotBody, [] = do nothing), every one rolled out on the same N
    belief samples, all in one batched call -> a list of Rollouts, one per variant. Without it: robot is the one
    variant and one Rollouts comes back."""
    # one rollout is the belief's mean, not one random draw (12/1 sim: with the fixed seed the N=1 ablation rolled
    # the same off-mean draw every tick and saw no knock in any of 30 S2 trials)
    nominal = nominal or n == 1
    single = variants is None
    variants = [list(robot)] if single else [list(v) for v in variants]
    rng = np.random.default_rng(seed)
    allbodies = {}
    for v in variants:
        for r in v:
            if r.name in allbodies and tuple(allbodies[r.name].half) != tuple(r.half):
                raise ValueError(f"robot body {r.name} has two sizes across variants")
            allbodies.setdefault(r.name, r)
    mocap = list(allbodies)
    base = mujoco.MjModel.from_xml_string(build_xml(belief, dynamic, list(allbodies.values())))
    nstep = int(round(horizon / DT))
    bodies = {o.id: o for o in belief.objects if o.id in dynamic}
    bid = {k: mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, k) for k in bodies}
    gid = {k: mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, "g_" + k) for k in bodies}
    models, states = [], []
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    d, scratch = mujoco.MjData(base), mujoco.MjData(base)
    for i in range(n):
        m = copy.copy(base)
        mujoco.mj_resetData(m, d)
        for k, o in bodies.items():
            mass = np.mean(o.mass_range) if nominal else rng.uniform(*o.mass_range)
            mu = np.mean(o.friction_range) if nominal else rng.uniform(*o.friction_range)
            m.body_inertia[bid[k]] *= mass / max(m.body_mass[bid[k]], 1e-9)
            m.body_mass[bid[k]] = mass
            m.geom_friction[gid[k], 0] = mu
        # the solver's inverse weights are computed at compile time from the compiled masses: without this a 20 g
        # block kept the contact of its 125 g default-density self and slid 4x too far, bouncing (11/27)
        mujoco.mj_setConst(m, scratch)
        mujoco.mj_resetData(m, d)
        for k, o in bodies.items():
            jadr = m.jnt_qposadr[m.body_jntadr[bid[k]]]
            vadr = m.jnt_dofadr[m.body_jntadr[bid[k]]]
            if nominal:
                dp, dv, R = np.zeros(3), np.zeros(3), o.T_WO[:3, :3]
            else:
                C = o.cov
                dp = rng.multivariate_normal(np.zeros(3), C[:3, :3] + np.eye(3) * 1e-12)
                dv = rng.multivariate_normal(np.zeros(3), C[6:9, 6:9] + np.eye(3) * 1e-12)
                R = _sample_rot(o.T_WO[:3, :3], np.sqrt(np.diag(C[3:6, 3:6])), rng)
            dp[2] = 0.0                                   # it sits on the table: height is not uncertain
            dv[2] = 0.0
            d.qpos[jadr:jadr + 3] = o.p + dp
            d.qpos[jadr + 3:jadr + 7] = _quat(R)
            v = o.v + dv
            d.qvel[vadr:vadr + 3] = v
            # rolling without slip: spin up x v / r (world frame). A free joint's angular velocity is in the BODY
            # frame, hence R^T (11/27: a lying jar spun about the wrong axis and veered off sideways)
            if o.geom.kind == "sphere":
                w = np.array([-v[1], v[0], 0.0]) / o.geom.size[0]
                d.qvel[vadr + 3:vadr + 6] = R.T @ w
            elif o.geom.kind == "cylinder" and abs(R[2, 2]) < 0.5:   # lying on its side: it rolls about its axis
                a = R[:, 2]
                w = np.array([-v[1], v[0], 0.0]) / o.geom.size[0]
                d.qvel[vadr + 3:vadr + 6] = R.T @ ((w @ a) * a)
        mujoco.mj_forward(m, d)
        st = np.zeros(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, st, spec)
        models.append(m)
        states.append(st)
    times = np.arange(1, nstep + 1) * DT
    # every variant on every sample: models and initial states repeat per variant; the robot's motion is the control
    ctrl, cspec = None, mujoco.mjtState.mjSTATE_CTRL
    robot_tracks = []
    if mocap:
        cspec = mujoco.mjtState.mjSTATE_MOCAP_POS | mujoco.mjtState.mjSTATE_MOCAP_QUAT
        per = []
        for v in variants:
            mine = {r.name: r for r in v}
            P = np.empty((nstep, 3 * len(mocap))); Q = np.empty((nstep, 4 * len(mocap)))
            rt = {}
            for j, name in enumerate(mocap):
                if name in mine:
                    path = np.array([mine[name].path(t) for t in times])
                    P[:, 3 * j:3 * j + 3] = path
                    Q[:, 4 * j:4 * j + 4] = mine[name].quat
                    rt[name] = path
                else:
                    P[:, 3 * j:3 * j + 3] = PARK
                    Q[:, 4 * j:4 * j + 4] = (1.0, 0.0, 0.0, 0.0)
            per.append(np.concatenate([P, Q], axis=1))
            robot_tracks.append(rt)
        ctrl = np.concatenate([np.repeat(c[None], n, axis=0) for c in per], axis=0)
    else:
        robot_tracks = [{} for _ in variants]
    V = len(variants)
    datas = [mujoco.MjData(base) for _ in range(min(N_THREADS, n * V))]
    state, _ = mjrollout.rollout(models * V, datas, np.array(states * V), ctrl, control_spec=cspec, nstep=nstep)
    out = []
    for k, v in enumerate(variants):
        S = state[k * n:(k + 1) * n]
        tracks, quats = {}, {}
        for b in bodies:
            jadr = base.jnt_qposadr[base.body_jntadr[bid[b]]]
            tracks[b] = S[:, :, 1 + jadr:1 + jadr + 3]    # state = [time, qpos, ...]
            quats[b] = S[:, :, 1 + jadr + 3:1 + jadr + 7]
        events = [_events(belief, bodies, tracks, v, robot_tracks[k], i, times) for i in range(n)]
        out.append(Rollouts(times=times, events=events, tracks=tracks, quats=quats))
    return out[0] if single else out


def _events(belief, bodies, tracks, robot, robot_tracks, i, times) -> list[Event]:
    s = belief.supports[0]
    ev = []
    for k, o in bodies.items():
        P = tracks[k][i]
        bottom = o.geom.bottom()
        off = ~s.contains(P[:, :2])
        dropped = P[:, 2] < bottom - 0.05
        if dropped.any():
            j = int(np.argmax(off)) if off.any() else int(np.argmax(dropped))
            ev.append(Event("fall", k, s.name, float(times[j]), tuple(P[j])))
    # contacts: dynamic bodies against every other object and the robot's paddles
    others = {o.id: o for o in belief.objects}
    for k, o in bodies.items():
        P = tracks[k][i]
        V = np.gradient(P, times, axis=0)
        for k2, o2 in others.items():
            if k2 == k or (k2 in bodies and k2 < k):
                continue
            Q = tracks[k2][i] if k2 in bodies else np.repeat(o2.p[None], len(P), 0)
            # side by side in the table plane, overlapping in height: the 3-D centre distance counted a lying can
            # (centre 3 cm up) meeting a standing bottle (centre 9 cm up) as 6 cm apart, so no knock was ever
            # seen (12/1 sim, S2: harm in 0 % of futures while every rollout drove the can into the bottle)
            gap = np.linalg.norm((P - Q)[:, :2], axis=1) - o.geom.radius_xy() - o2.geom.radius_xy()
            hit = (gap < CONTACT_EPS) & (np.abs(P[:, 2] - Q[:, 2]) < o.geom.bottom() + o2.geom.bottom())
            if hit.any():
                j = int(np.argmax(hit))
                V2 = np.gradient(Q, times, axis=0) if k2 in bodies else np.zeros_like(V)
                ev.append(Event("contact", k, k2, float(times[j]), tuple(P[j]), float(np.linalg.norm(V[j] - V2[j]))))
        for r in robot:
            Q = robot_tracks[r.name]
            d = _box_gap(P, Q, r.half, r.yaw) - o.geom.radius_xy()
            hit = d < CONTACT_EPS
            if hit.any():
                j = int(np.argmax(hit))
                ev.append(Event("contact", k, r.name, float(times[j]), tuple(P[j]), float(np.linalg.norm(V[j]))))
    return ev


def _box_gap(P, C, half, yaw: float = 0.0) -> np.ndarray:
    """Distance from points P to a box of half extents `half` centred at C (both (T, 3)), turned by yaw about z."""
    D = P - C
    c, s = math.cos(yaw), math.sin(yaw)
    D = np.c_[c * D[:, 0] + s * D[:, 1], -s * D[:, 0] + c * D[:, 1], D[:, 2]]     # into the box's frame
    q = np.abs(D) - np.asarray(half)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)
