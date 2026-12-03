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
GAP_CUTOFF = 0.05          # m: the gap sensors report nothing wider
N_THREADS = max(1, (os.cpu_count() or 2) - 2)
UNSTABLE = 0              # rollouts in which the physics blew up (MuJoCo's warnings), counted over the process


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
        # a box does not roll: its contacts are plain sliding friction and, by priority 2, they stay so against a
        # roller, as the arm's do (12/2: a can rolling into a standing block at 6 cm/s came back faster than it
        # went and crossed the whole table - the rolling-friction contact turning its spin into a rebound, the
        # artifact the arm's bodies were cured of on 11/27)
        return f'<geom name="{name}" type="box" size="{g.size[0]} {g.size[1]} {g.size[2]}" condim="3" priority="2" {rgba}/>'
    return f'<geom name="{name}" type="cylinder" size="{g.size[0]} {g.size[1]}" condim="6" priority="1" {rgba}/>'


PARK = (0.0, 0.0, 50.0)     # where a variant's unused robot bodies wait, far from everything


# Rolling resistance. A rolling body's deceleration is not known beforehand: the same can rolled on at 0.008 m/s^2
# after a clean push and stopped at 0.13-0.2 after a shove (12/2). So it is a quantity of the belief
# (ObjectBelief.decel, estimated from the track) and every sampled future draws its own value: from this range when
# nothing has been observed, narrowed by the observation as it comes in.
# Each free roll in the 12/2 recordings fits ONE constant deceleration to 2-8 mm, so that is what a rolling body gets
# here: a dry friction torque on its roll axis (set_decel), which slows it at exactly the given rate until it stands.
# (Until 12/2 night the value was turned into MuJoCo's rolling friction of the contact, a soft constraint: a can set
# to 0.012 m/s^2 lost 0.008 at first and 0.004 later and crept on for a minute, 3.0 m instead of 1.7; the futures
# and the simulated world shared the error.) The contact's own rolling friction is left negligible.
ROLL = 1e-6
DECEL_RANGE = (0.003, 0.3)     # m/s^2, log-uniform: from 'rolls across the table' to 'stops within a hand's width'


def rolls(o: ObjectBelief) -> bool:
    return o.geom.kind == "sphere" or (o.geom.kind == "cylinder" and abs(o.T_WO[2, 2]) < 0.5)


def set_decel(m, body: int, o: ObjectBelief, a: float):
    """Give the rolling body `body` of model m the constant deceleration a (m/s^2): the torque on its roll axis that
    does it, tau = a (I + m r^2) / r, as the joint's dry friction (a cylinder: its own axis, body z; a ball: all
    three). Call after the body's mass has been set."""
    r, dof = o.geom.size[0], m.jnt_dofadr[m.body_jntadr[body]]
    axes = (3, 4, 5) if o.geom.kind == "sphere" else (5,)
    for k in axes:
        m.dof_frictionloss[dof + k] = a * (m.body_inertia[body][k - 3] + m.body_mass[body] * r * r) / r


def sample_decel(decel: tuple, rng, nominal: bool = False, least: bool = False) -> float:
    """One deceleration for one future: the prior range weighted by how well each value agrees with the observed
    (mean, std). least: the least the observation allows instead (two standard deviations below its mean; the
    range's lower end while nothing is observed) - for asking whether harm can be ruled out, not how likely it is."""
    lo, hi = DECEL_RANGE
    mean, std = decel
    seen = np.isfinite(mean) and np.isfinite(std)
    if least:
        return float(np.clip(mean - 2 * std, lo, hi)) if seen else lo
    if nominal:
        return float(np.clip(mean, lo, hi)) if seen else float(np.sqrt(lo * hi))
    a = np.exp(rng.uniform(np.log(lo), np.log(hi), 64))
    if not seen:
        return float(a[0])
    w = np.exp(-0.5 * ((a - mean) / max(std, 1e-4)) ** 2) + 1e-300
    return float(rng.choice(a, p=w / w.sum()))


def build_xml(belief: SceneBelief, dynamic: list[str], robot: list[RobotBody] = ()) -> str:
    """robot: every distinct robot body any variant uses (by name); they start parked."""
    s = belief.supports[0]
    lo, hi = s.polygon.min(0), s.polygon.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    th = 0.015
    # The table top is a plane, and a body has left the table when its centre is past the support's outline
    # (_events here, World.step_to in the simulated world). 12/2: as a box, the table made a rolling cylinder's
    # speed jump by a fifth with nothing touching it, and a can stopped by a block came back three times faster
    # than it bounced (cylinder-on-box contacts; on a plane the same can keeps its speed to a percent). The box was
    # also the outline's bounding box, so along a slanted edge a can rolled on over table that is not there.
    parts = [f'<mujoco model="pglpa"><option timestep="{DT}" integrator="Euler" cone="pyramidal"/>',
             '<default><geom friction="0.5 0.005 {ROLL}" solref="0.01 1"/></default><worldbody>'.format(ROLL=ROLL),
             f'<geom name="floor" type="plane" pos="0 0 {-TABLE_H}" size="20 20 0.1" contype="0" conaffinity="0"/>',
             f'<geom name="table" type="plane" pos="{c[0]} {c[1]} 0" size="{h[0]} {h[1]} 0.1" friction="0.5 0.005 {ROLL}"/>']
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
    parts.append("</worldbody><sensor>")
    for a, b in gap_pairs(belief, dynamic, robot):
        parts.append(f'<distance name="d_{a}_{b}" geom1="g_{a}" geom2="g_{b}" cutoff="{GAP_CUTOFF}"/>')
    parts.append("</sensor></mujoco>")
    return "".join(parts)


def gap_pairs(belief: SceneBelief, dynamic: list[str], robot: list[RobotBody] = ()) -> list[tuple[str, str]]:
    """The pairs whose surface gap the physics reports every step: each moving object against every other object
    and every robot body. The gap is between the true shapes as they lie (12/2: read off the centres with one
    radius per body, a lying can was a disc of its own radius, 3 cm, though it is 12 cm long across its path, and
    every can passing 4.5-7.3 cm beside the bottle read as a miss while it clipped the bottle)."""
    out = []
    for o in belief.objects:
        out += [(o.id, r.name) for r in robot]          # the robot's body against everything, standing things too
        if o.id not in dynamic:
            continue
        out += [(o.id, o2.id) for o2 in belief.objects if o2.id != o.id and not (o2.id in dynamic and o2.id < o.id)]
    return out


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
        seed: int = 0, nominal: bool = False, variants: list[list[RobotBody]] | None = None,
        least_decel: bool = False):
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
            if rolls(o):                                  # this future's rolling resistance (see DECEL_RANGE)
                set_decel(m, bid[k], o, sample_decel(o.decel, rng, nominal, least_decel))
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
            if o.driven > 0:                              # something is still speeding it up: in this future the
                sp = float(np.linalg.norm(o.v[:2]))       # drive stops somewhere between now and as long again
                v[:2] += o.v[:2] / max(sp, 1e-6) * o.driven * (0.5 if nominal else rng.uniform(0, 1))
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
    state, gaps = mjrollout.rollout(models * V, datas, np.array(states * V), ctrl, control_spec=cspec, nstep=nstep)
    global UNSTABLE
    UNSTABLE += int(sum(w.number for dd in datas for w in dd.warning))
    pairs = gap_pairs(belief, dynamic, list(allbodies.values()))
    out = []
    for k, v in enumerate(variants):
        S = state[k * n:(k + 1) * n]
        tracks, quats = {}, {}
        for b in bodies:
            jadr = base.jnt_qposadr[base.body_jntadr[bid[b]]]
            tracks[b] = S[:, :, 1 + jadr:1 + jadr + 3]    # state = [time, qpos, ...]
            quats[b] = S[:, :, 1 + jadr + 3:1 + jadr + 7]
        G = gaps[k * n:(k + 1) * n]
        events = [_events(belief, bodies, tracks, {pr: G[i, :, j] for j, pr in enumerate(pairs)}, i, times)
                  for i in range(n)]
        out.append(Rollouts(times=times, events=events, tracks=tracks, quats=quats))
    return out[0] if single else out


def _events(belief, bodies, tracks, gaps, i, times) -> list[Event]:
    """gaps[(a, b)] = (T,) surface gap of the pair in this rollout, from the physics. A body falls when its centre
    passes the support's outline; what it touches after that does not count (the plane goes on under it)."""
    s = belief.supports[0]
    ev, gone = [], {}
    for k, o in bodies.items():
        P = tracks[k][i]
        off = ~s.contains(P[:, :2])
        if off.any():
            j = int(np.argmax(off))
            gone[k] = float(times[j])
            ev.append(Event("fall", k, s.name, float(times[j]), tuple(P[j])))
    V = {k: np.gradient(tracks[k][i], times, axis=0) for k in bodies}
    for (k, k2), gap in gaps.items():
        hit = gap < CONTACT_EPS
        if hit.any():
            j = int(np.argmax(hit))
            if times[j] >= min(gone.get(k, np.inf), gone.get(k2, np.inf)):
                continue
            if k not in bodies:                             # the robot's body met a thing that stands still
                ev.append(Event("contact", k, k2, float(times[j]), tuple(belief.by_id(k).p), 0.0))
                continue
            v2 = V[k2][j] if k2 in bodies else 0.0          # a resting object or the robot's body: the object's own speed
            ev.append(Event("contact", k, k2, float(times[j]), tuple(tracks[k][i][j]),
                            float(np.linalg.norm(V[k][j] - v2))))
    return ev
