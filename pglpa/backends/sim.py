"""The simulated table behind api.Backend (12/2; the world of the 12/1 closed-loop study, scripts/sim_trials.py).

The true scene is MuJoCo, built from the table survey, the scene model's object shapes and the robot where it stands.
A method sees it the way it sees the real one: positions with the tracker's jitter at the depth rate, through the same
constant-velocity filter, a frame age old; and the world moves on by the method's real compute time while it decides
(frames that arrive meanwhile are not looked at, as live). Its action moves the same arm/base bodies the rollouts use.
Image methods get the scene drawn from the head camera. Scenes and launches are in scenarios.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from .. import api, skills
from ..perception.apriltag import CVFilter
from ..perception.gaussian import Q_ACC
from ..sim import rollout
from ..types import ObjectBelief, SceneBelief

DT_PERCEPT = 0.1          # s between depth frames (the head's measured ~10 Hz)
FRAME_AGE = 0.25          # s from exposure to the belief (M1, 11/29)
S2_BOTTLE = (0.22, -0.16)  # W: where S2 stands the bottle, 14 cm in from the edge (12/1: at 5 cm the can's path ran
                           # along the edge and every method guarded the fall instead of the knock)
POS_NOISE = 0.006         # m, the Gaussian tracker's position jitter (12/1 push 4)
TRUE_MASS = {"can": 0.30, "bottle": 0.40}


READY_Z = 0.12             # m above the table: where the hands hover in the ready pose (--ready)


def load_robot(p: Path, fwd: float = 0.0, ready: bool = False) -> skills.RobotPose:
    j = json.loads(p.read_text())
    if fwd:                                   # the robot rolled fwd m toward the table (+y in W)
        for T in (j["T_W_body"], j["T_WC"]):
            T[1][3] += fwd
        for d in (j["shoulders_W"], j["rest_W"]):
            for k in d:
                d[k][1] += fwd
    if ready:                                 # a ready pose instead of the folded rest: each hand hovers over the
        for k, sh in j["shoulders_W"].items():      # table edge in front of its shoulder (a proposal, sim only)
            j["rest_W"][k] = [sh[0], -0.31, READY_Z]
    return skills.RobotPose(np.array(j["T_W_body"]), {k: np.array(v) for k, v in j["shoulders_W"].items()},
                            {k: np.array(v) for k, v in j["rest_W"].items()}), j


def lying_R(axis_xy) -> np.ndarray:
    ax = np.r_[axis_xy, 0.0]; ax /= np.linalg.norm(ax)
    up = np.array([0, 0, 1.0])
    return np.column_stack([up, np.cross(ax, up), ax])         # the proxy frame of a lying cylinder (axis = z)


class World:
    """The true scene in MuJoCo, with every robot body the methods may use parked until an action moves it.
    L (a launch, scenarios.py): the launched can g1 ('p', 'v', 'label'), the bottle g0 (at 'bottle_xy' or where the
    scene model has it), and 'extra': further cans at rest [{'id', 'p', 'mass', 'label'}] (the chain scenario)."""

    def __init__(self, model, support, L: dict, robot_bodies):
        can, bottle = model.objects["g1"], model.objects["g0"]
        v = np.r_[L["v"], 0.0]
        R = lying_R(np.array([-L["v"][1], L["v"][0]]))           # axis across the motion: it rolls
        r = can.geom.size[0]
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [L["p"][0], L["p"][1], r]
        mass = {"g1": L.get("mass", TRUE_MASS["can"]), "g0": TRUE_MASS["bottle"]}
        objs = [ObjectBelief("g1", L["label"], T, np.r_[v, 0, 0, 0], np.zeros((12, 12)), can.geom,
                             (mass["g1"],) * 2, (0.3, 0.3))]
        Tb = bottle.T_rest.copy()
        if L.get("bottle_xy") is not None:
            Tb[:2, 3] = L["bottle_xy"]
        objs.append(ObjectBelief("g0", bottle.label, Tb, np.zeros(6), np.zeros((12, 12)),
                                 bottle.geom, (mass["g0"],) * 2, (0.4, 0.4), protected=True))
        for e in L.get("extra", []):                             # cans lying still, axis like the launched one's
            Te = np.eye(4); Te[:3, :3] = R; Te[:3, 3] = [e["p"][0], e["p"][1], r]
            mass[e["id"]] = e["mass"]
            objs.append(ObjectBelief(e["id"], e["label"], Te, np.zeros(6), np.zeros((12, 12)), can.geom,
                                     (e["mass"],) * 2, (0.3, 0.3)))
        self.ids = [o.id for o in objs]
        truth = SceneBelief(stamp=0.0, objects=objs, supports=[support])
        self.bodies = {b.name: b for b in robot_bodies}
        self.m = mujoco.MjModel.from_xml_string(rollout.build_xml(truth, self.ids, list(self.bodies.values())))
        # what the head camera would show (the image methods' input): a light table on a dark floor, a silver can, a
        # brown bottle, bright light. (12/1: everything was the default dark grey / red and the table edge could not
        # be seen, so the baseline's 'nothing is in danger' said nothing about the baseline.) Looks only, no physics.
        looks = [("table", (0.80, 0.68, 0.50, 1)), ("floor", (0.18, 0.20, 0.24, 1)),
                 ("g_g1", (0.78, 0.80, 0.82, 1)), ("g_g0", (0.36, 0.20, 0.10, 1))]
        looks += [(f"g_{e['id']}", (0.75, 0.15, 0.12, 1)) for e in L.get("extra", [])]
        for name, rgba in looks:
            self.m.geom_rgba[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)] = rgba
        self.m.vis.headlight.ambient[:] = 0.45
        self.m.vis.headlight.diffuse[:] = 0.75
        for k, mk in mass.items():
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, k)
            self.m.body_inertia[bid] *= mk / self.m.body_mass[bid]; self.m.body_mass[bid] = mk
        self.d = mujoco.MjData(self.m)
        mujoco.mj_setConst(self.m, mujoco.MjData(self.m))
        j = self.m.joint(self.m.body("g1").jntadr[0])
        self.d.qvel[j.dofadr[0]:j.dofadr[0] + 3] = v
        w = np.array([-v[1], v[0], 0.0]) / r
        self.d.qvel[j.dofadr[0] + 3:j.dofadr[0] + 6] = R.T @ ((w @ R[:, 2]) * R[:, 2])
        mujoco.mj_forward(self.m, self.d)
        self.active, self.t_act = None, None
        self.g_can, self.g_bottle = (mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("g_g1", "g_g0"))
        self.touched = False

    def pose(self, k):
        return self.d.body(k).xpos.copy(), self.d.body(k).xmat.reshape(3, 3).copy()

    def act(self, action, robot):
        self.active, self.t_act = skills.body_for(robot, action), self.d.time

    def step_to(self, t):
        while self.d.time < t:
            if self.active is not None:
                mid = self.m.body(self.active.name).mocapid[0]
                self.d.mocap_pos[mid] = self.active.path(self.d.time - self.t_act)
                self.d.mocap_quat[mid] = self.active.quat
            mujoco.mj_step(self.m, self.d)
            for c in self.d.contact[:self.d.ncon]:
                if {c.geom1, c.geom2} == {self.g_can, self.g_bottle}:
                    self.touched = True


def all_robot_bodies(robot):
    """Every robot body name/size any action may use, so one world holds them all (parked)."""
    out = []
    for arm in ("left", "right"):
        p = robot.rest_W[arm].tolist()
        out.append(skills.block_body(robot, skills.Action("BLOCK", {"point": p}, 1.0, arm)))
        out.append(skills.block_body(robot, skills.Action("BLOCK", {"point": p, "base_dy": 0.15}, 1.0, arm)))
        out.append(skills.push_body(robot, skills.Action("PUSH", {"contact": p, "direction": [1, 0, 0]}, 1.0, arm)))
    return out


def render_head(world, cam):
    """The scene drawn from the head camera (VLM-direct's input): MuJoCo's view at the head's pose and lens."""
    T = np.asarray(cam["T_WC"]); R = T[:3, :3] @ np.diag([1, -1, -1])
    q = np.empty(4); mujoco.mju_mat2Quat(q, R.ravel())
    W, H = cam["size"]; K = np.asarray(cam["K"])
    if not hasattr(world, "ren"):
        world.m.vis.global_.offwidth, world.m.vis.global_.offheight = W, H
        world.ren = mujoco.Renderer(world.m, H, W)
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    # a free camera looks along -z of R from pos: set lookat/distance/azimuth/elevation from the pose
    fwd = T[:3, 2]; c.lookat[:] = T[:3, 3] + fwd * 0.8; c.distance = 0.8
    c.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0])); c.elevation = np.degrees(np.arcsin(fwd[2]))
    world.m.vis.global_.fovy = float(np.degrees(2 * np.arctan(H / 2 / K[1, 1])))
    world.ren.update_scene(world.d, camera=c)
    import cv2
    return cv2.cvtColor(world.ren.render(), cv2.COLOR_RGB2BGR)




class SimBackend:
    """api.Backend on the simulated table. One trial: SimBackend(L, model, robot, cam, support, rng)."""

    def __init__(self, L: dict, model, robot: skills.RobotPose, cam: dict, support, rng, images: bool = False,
                 pad: float = 1.5):
        self.world = World(model, support, L, all_robot_bodies(robot))
        self.robot, self.cam, self.support, self.rng, self.images = robot, cam, support, rng, images
        self.seconds = L.get("seconds") or (L.get("tau_nom") or 3.0) + pad
        like = {"g1": model.objects["g1"], "g0": model.objects["g0"]}
        like.update({e["id"]: model.objects["g1"] for e in L.get("extra", [])})
        labels = {"g1": L["label"], "g0": model.objects["g0"].label, **{e["id"]: e["label"] for e in L.get("extra", [])}}
        self.things = {k: (labels[k], like[k]) for k in self.world.ids}
        self.filt = {k: CVFilter(q_acc=Q_ACC, r_pos=POS_NOISE) for k in self.world.ids}
        self.meas, self.views = [], []                 # (t, id, p, R) noisy sightings; (t, bgr) head frames
        self.t, self.busy_until = 0.0, 0.0

    def now(self) -> float:
        return max(self.t, self.busy_until)

    def observe(self):
        self.t += DT_PERCEPT
        self.world.step_to(self.t)
        for k in self.world.ids:
            p, R = self.world.pose(k)
            if p[2] > -0.05:                           # on the table (a fallen object leaves the view)
                self.meas.append((self.t, k, p + self.rng.normal(0, POS_NOISE, 3) * [1, 1, 0.3], R))
        if self.images:
            self.views.append((self.t, render_head(self.world, self.cam)))
        if self.t < self.busy_until:                   # the method was still computing when this frame came
            return None
        t_obs = self.t - FRAME_AGE                     # what the robot knows now: sightings up to FRAME_AGE ago
        objs = []
        for k, f in self.filt.items():
            for (tm, kk, p, R) in [m for m in self.meas if m[1] == k and (f.t is None or m[0] > f.t) and m[0] <= t_obs]:
                f.update(p, R, tm)
            if f.t is None or t_obs - f.t > 1.0:
                continue
            x, P = f.predict_to(t_obs)
            cov = np.zeros((12, 12)); cov[:3, :3], cov[6:9, 6:9] = P[:3, :3], P[3:, 3:]
            cov[3:6, 3:6] = np.eye(3) * np.radians(3) ** 2; cov[9:, 9:] = np.eye(3) * 0.5 ** 2
            T = np.eye(4); T[:3, :3] = f.R; T[:3, 3] = x[:3]
            label, o = self.things[k]
            objs.append(ObjectBelief(k, label, T, np.r_[x[3:], 0, 0, 0], cov, o.geom, o.mass_range,
                                     o.friction_range, protected=(k == "g0")))
        b = SceneBelief(stamp=t_obs, objects=objs, supports=[self.support])
        V = self.views
        return api.Obs(b, np.asarray(self.cam["T_WC"]), np.asarray(self.cam["K"]),
                       image=lambda: V[-1][1] if V else render_head(self.world, self.cam),
                       earlier=lambda: (V[-4][1], V[-1][0] - V[-4][0]) if len(V) > 3 else None)

    def spent(self, seconds: float) -> None:
        self.busy_until = self.t + seconds

    def act(self, action, method=None) -> None:
        self.world.step_to(self.busy_until)            # the world moved on while the method computed
        self.world.act(action, self.robot)

    def finish(self, scenario: str, acted) -> dict:
        self.world.step_to(self.seconds + 0.5)
        low = {k: bool(self.world.pose(k)[0][2] < -0.05) for k in self.world.ids}
        out = {"fell": low["g1"], "touched": self.world.touched, "touched_bottle": self.world.touched,
               "fell_other": any(v for k, v in low.items() if k not in ("g1", "g0"))}
        return {"outcome": out, "success": api.success(scenario, out, acted)}
